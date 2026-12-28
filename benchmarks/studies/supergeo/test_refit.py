"""Tests of the study of ``refit_design`` and ``att_trend`` (refit.py)."""
import json

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import refit as study


@pytest.fixture(scope="module")
def row():
    return study.one(("walk", 3))


@pytest.mark.parametrize("cell", list(study.CELLS))
def test_nothing_is_treated_and_the_last_weeks_are_the_test(cell):
    d = study.panel(cell, 5)
    weeks = 112 if cell == "stores" else 60
    assert d.groupby("unit").size().tolist() == [weeks] * study.MARKETS
    assert d.groupby("unit")["post"].sum().eq(study.X).all()
    assert d.loc[d["post"].eq(1), "time"].min() > d.loc[d["post"].eq(0), "time"].max()
    assert np.isfinite(d["sales"]).all()


def test_a_store_panel_is_a_stretch_of_the_public_file_without_its_smallest_store():
    raw = np.log(study.pd.read_csv(study.ROOT / "basedata/walmart_weekly_sales.csv")
                 .pivot(index="store", columns="week", values="sales").to_numpy(float)) * 100
    small, start = np.exp(raw / 100).mean(axis=1).argmin(), study.store_start(5)
    drawn = study.panel("stores", 5).pivot(index="unit", columns="time", values="sales").to_numpy()
    at = [int(np.flatnonzero((np.abs(raw[:, start:start + 112] - z) < 1e-9).all(axis=1))[0]) for z in drawn]
    assert len(set(at)) == study.MARKETS and small not in at


def test_every_start_leaves_the_weeks_a_store_panel_needs():
    starts = {study.store_start(s) for s in range(400)}
    assert min(starts) == 0 and max(starts) == 143 - 112


def test_a_row_has_the_four_fits_and_the_trend_leaves_the_time_based_test_alone(row):
    assert set(row) == {"cell", "seed", *study.SETTINGS}
    for part in ("first", "every"):
        a, b = row[part], row[part + "+trend"]
        assert a["att"] != b["att"]
        assert {k: a[k] for k in ("did", "time_p", "time_se", "own_se", "found", "pairs")} == \
               {k: b[k] for k in ("did", "time_p", "time_se", "own_se", "found", "pairs")}


def test_the_noise_is_the_judged_designs_in_both_and_the_returned_ones_own_only_in_the_column_that_says_so(row):
    assert row["first"]["time_se"] == row["every"]["time_se"]            # one judged design behind both
    assert row["first"]["own_se"] == pytest.approx(row["first"]["time_se"], rel=1e-7)     # it is the one returned
    assert row["every"]["own_se"] != row["every"]["time_se"]
    assert row["first"]["mde_se"] == row["every"]["mde_se"]


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(2, 60), scale=st.floats(0.01, 100))
def test_the_ratio_is_of_root_mean_squares_and_scales_with_its_top(seed, n, scale):
    a, b = np.random.default_rng(seed).normal(size=(2, n))
    value, lo, hi = study.ratio(a, b, np.arange(n), draws=200)
    assert value == pytest.approx(np.sqrt((a ** 2).mean() / (b ** 2).mean()))
    assert lo <= hi
    assert np.allclose(study.ratio(scale * a, b, np.arange(n), draws=200), scale * np.array([value, lo, hi]))


def test_the_bootstrap_draws_whole_clusters():
    a, b = np.random.default_rng(0).normal(size=(2, 200))
    alone = study.ratio(a, b, np.arange(200))
    wide = study.ratio(np.tile(a[:10], 20), np.tile(b[:10], 20), np.tile(np.arange(10), 20))
    assert wide[2] - wide[1] > 2 * (alone[2] - alone[1])                  # 200 rows, ten independent


def test_the_chosen_trend_is_the_setting_with_the_smaller_reported_effect():
    fit = lambda att, se: dict(att=att, mde_se=se)
    rows = [dict(cell="walk", seed=s, **{"first": fit(1.0, 1.0), "first+trend": fit(1.0, 1.0),
                                         "every": fit(3.0, 1.0 + s), "every+trend": fit(4.0, 2.0)}) for s in range(3)]
    t = study.ratios(rows).set_index("ratio")["value"]                    # s = 2 alone prefers the trend
    assert t["trend chosen / no trend, every week"] == pytest.approx(np.sqrt((9 + 9 + 16) / 27))
    assert t["trend chosen / trend, every week"] == pytest.approx(np.sqrt((9 + 9 + 16) / 48))


def test_the_tables_print_from_the_file_the_run_writes(tmp_path, capsys, row):
    out = tmp_path / "rows.jsonl"
    out.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, seed=4)) + "\n")
    study.main(["read", "--out", str(out)])
    text = capsys.readouterr().out
    assert "rmse_att" in text and "defaults now / before" in text


def test_the_recorded_run_holds_every_panel_once():
    rows = [json.loads(line) for line in open(study.RESULTS)]
    assert sorted((r["cell"], r["seed"]) for r in rows) == sorted((c, s) for c in study.CELLS for s in range(400))


def test_importing_the_study_leaves_the_thread_variables_alone():
    """One thread per runtime is for a run of the study. The suite imports this file into every pytest worker, and there a
    NUMBA_NUM_THREADS that differs from the count numba's threads started with makes each later compile raise."""
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); from benchmarks.studies.supergeo import refit; "
            "print(sorted(k for k in os.environ if k.endswith('_NUM_THREADS')))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(study.ROOT)], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
