"""Tests of the A/A study (aa_study.py)."""
import itertools
import json

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from benchmarks.studies.supergeo import aa_study as aa


@pytest.mark.parametrize("source", ["geolift", "walmart"])
def test_a_data_study_is_n_markets_over_one_window_and_is_seeded(source):
    Y = aa.load(source)
    TD, TP = aa.WINDOWS[source]
    a, b = aa.study_panel(source, 3, data=Y), aa.study_panel(source, 3, data=Y)
    assert a.shape == (aa.N_MARKETS, TD + TP) and np.array_equal(a, b)
    assert not np.array_equal(a, aa.study_panel(source, 4, data=Y))
    assert np.isfinite(a).all()


def test_an_unknown_source_is_refused():
    with pytest.raises(ValueError, match="source"):
        aa.load("zillow")


def test_the_simulated_study_is_the_planted_harness_panel():
    from benchmarks.studies.supergeo import strata_planted as sp
    YD, YH, _ = sp.panel(aa.N_MARKETS, 5, 1.0, 2.0)
    Y = aa.study_panel("sim", 5)
    assert np.array_equal(Y[:, :sp.TD], YD) and np.array_equal(Y[:, sp.TD:], YH[:, :sp.TP])


def test_records_swap_halves_with_the_coin_and_weigh_market_counts():
    Y = np.arange(4 * 6, dtype=float).reshape(4, 6)
    groups = [((0,), (1, 2))]
    r1 = aa.records(Y, groups, np.array([True]), 4)[0]
    r0 = aa.records(Y, groups, np.array([False]), 4)[0]
    assert np.array_equal(r1["YT_post"], r0["YC_post"]) and r1["weight"] == r0["weight"] == 3.0


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 1000))
def test_the_flip_tests_reject_at_most_alpha_over_every_coin_outcome(seed):
    """Fixed groups, every coin outcome, no effect: the two sign-flip tests are exact at their level."""
    rng = np.random.default_rng(seed)
    Y = np.cumsum(rng.normal(size=(12, 30)), axis=1) + rng.normal(size=(12, 1)) * 5
    groups = [((2 * i,), (2 * i + 1,)) for i in range(6)]
    alpha = 0.125
    rej = {k: 0 for k in aa.TESTS}
    outcomes = list(itertools.product((False, True), repeat=6))
    for c in outcomes:
        for k, v in aa.rejections(aa.records(Y, groups, np.array(c), 22), alpha=alpha).items():
            rej[k] += bool(v)
    assert rej["flip"] / len(outcomes) <= alpha + 1e-12
    assert rej["adid_flip"] / len(outcomes) <= alpha + 1e-12


def test_a_study_reports_a_rate_per_test():
    r = aa.run_study("walmart", 0, 5)
    assert r["runs"] == 5 and r["pairs"] >= 2
    assert all(0.0 <= r[k] <= 1.0 and abs(r[k] * 5 - round(r[k] * 5)) < 1e-9 for k in aa.TESTS)


def test_the_summary_gives_median_quartiles_and_mean_per_source():
    rows = [dict(source="s", study=i, pairs=8, runs=10, **{k: i / 10 for k in aa.TESTS}) for i in range(5)]
    out = aa.summarize(rows)["s"]
    assert out["studies"] == 5 and out["flip"] == pytest.approx((0.2, 0.1, 0.3, 0.2))


def _walk(seed, n=10, T=30):
    """A small panel of random walks around market levels: a design solves in well under a second."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(size=(n, T)), axis=1) + rng.normal(size=(n, 1)) * 3


def test_the_default_design_is_the_exact_design_with_no_noise_reported():
    Y = _walk(0)
    groups, rep = aa.design_report(Y, 24)
    assert groups == aa.design(Y, 24)
    assert rep["noise_block"] is None and rep["noise_se"] is None and rep["noise_gap"] is None
    assert rep["search"] == "proved" and rep["design_seconds"] > 0.0
    assert np.isfinite(rep["objective_value"]) and rep["search_nodes"] >= 1


def test_the_stop_passes_its_block_and_reports_two_noises_as_its_gap():
    """Twenty markets whose exact proof needs 3.2 times the group visits POPMUSIC took: the proof run first on those
    visits (the probe) runs out, the restarts find far designs, and the gap is two noises."""
    from mlsynth.utils.pangeo_helpers import noise
    Y = _walk(60, n=20)
    groups, rep = aa.design_report(Y, 24, noise_block=3)
    assert rep["noise_block"] == 3 and np.isfinite(rep["noise_se"]) and rep["noise_se"] > 0.0
    assert rep["noise_gap"] == pytest.approx(noise.NOISE_SES * rep["noise_se"])
    assert sorted(u for a, b in groups for u in a + b) == list(range(Y.shape[0]))


def test_a_design_the_probe_proves_is_the_exact_design_with_its_block_and_no_noise():
    """Twenty markets whose exact proof needs 0.40 times the group visits POPMUSIC took: the probe proves the design
    before any restart, so the design is the exact one, the noise is not measured and the gap is the exact one."""
    Y = _walk(2, n=20)
    groups, rep = aa.design_report(Y, 24, noise_block=3)
    assert rep["noise_block"] == 3 and np.isnan(rep["noise_se"]) and rep["noise_gap"] == 0.0
    assert groups == aa.design(Y, 24)


def test_a_design_the_quick_search_proves_reports_its_block_and_no_noise():
    """Ten markets: the quick search proves the design before any proof, so no restart runs, the noise is not
    measured and the gap is the exact one."""
    groups, rep = aa.design_report(_walk(1), 24, noise_block=3)
    assert rep["noise_block"] == 3 and np.isnan(rep["noise_se"]) and rep["noise_gap"] == 0.0
    assert sorted(u for a, b in groups for u in a + b) == list(range(10))


def test_a_one_group_panel_has_no_noise_estimate_and_closes_the_exact_gap():
    groups, rep = aa.design_report(_walk(2, n=4), 24, noise_block=3)
    assert len(groups) == 1 and np.isnan(rep["noise_se"]) and rep["noise_gap"] == 0.0


def test_a_block_that_leaves_one_block_of_the_window_is_refused():
    from mlsynth.exceptions import MlsynthDataError
    with pytest.raises(MlsynthDataError, match="block"):
        aa.design_report(_walk(3), 24, noise_block=13)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(5, 12), block=st.integers(1, 4))
def test_the_stopped_design_covers_every_market_once_within_its_gap_of_the_optimum(seed, n, block):
    Y = _walk(seed, n=n)
    groups, rep = aa.design_report(Y, 24, noise_block=block)
    _, exact = aa.design_report(Y, 24)
    assert sorted(u for a, b in groups for u in a + b) == list(range(n))
    tol = 1e-9 * max(1.0, abs(exact["objective_value"]))
    assert exact["objective_value"] <= rep["objective_value"] + tol
    assert rep["objective_value"] <= exact["objective_value"] + rep["noise_gap"] + tol


def test_each_source_has_a_block_its_design_window_splits_into_two_or_more():
    from mlsynth.utils.pangeo_helpers import noise
    assert set(aa.NOISE_BLOCKS) == set(aa.WINDOWS)
    assert aa.NOISE_BLOCKS["geolift"] == 7      # daily data: a week, so each block holds every weekday once
    for source, (TD, _) in aa.WINDOWS.items():
        assert noise.check_block(aa.NOISE_BLOCKS[source], TD, "ss_res") == aa.NOISE_BLOCKS[source]


def test_a_study_records_its_design_solve():
    """Walmart study 18, whose exact proof needs 1.46 times POPMUSIC's group visits: the probe runs out, so the
    stopped study records a noise and a gap of two noises."""
    Y = aa.load("walmart")
    stopped = aa.run_study("walmart", 18, 2, data=Y, noise_block=1)
    exact = aa.run_study("walmart", 18, 2, data=Y)
    assert stopped["noise_block"] == 1 and stopped["noise_gap"] > 0.0 and exact["noise_block"] is None
    for r in (stopped, exact):
        assert r["design_seconds"] > 0.0 and r["search"] in ("proved", "certified")
        assert set(aa.DESIGN_REPORT) <= set(r) and json.loads(json.dumps(r)) == r     # one JSON line per study
    assert stopped["objective_value"] <= exact["objective_value"] + stopped["noise_gap"] * (1 + 1e-12)


def test_a_study_whose_probe_proves_its_design_records_the_exact_study_and_no_noise():
    """Walmart study 0, whose exact proof needs 0.42 times POPMUSIC's group visits: the probe proves the design, so
    the stopped study is the exact study, rates included, with the noise not measured, and its record, NaN and all,
    is one JSON line."""
    Y = aa.load("walmart")
    stopped = aa.run_study("walmart", 0, 2, data=Y, noise_block=1)
    exact = aa.run_study("walmart", 0, 2, data=Y)
    assert stopped["noise_block"] == 1 and np.isnan(stopped["noise_se"]) and stopped["noise_gap"] == 0.0
    assert all(stopped[k] == exact[k] for k in ("objective_value", "search_nodes", "pairs", *aa.TESTS))
    line = json.dumps(stopped)
    assert json.dumps(json.loads(line)) == line                                   # NaN reads back as NaN


def test_the_summary_reports_the_design_time_tail_when_the_rows_carry_it():
    rows = [dict(source="s", study=i, pairs=8, runs=10, design_seconds=float(i), **{k: 0.0 for k in aa.TESTS})
            for i in range(1, 101)]
    out = aa.summarize(rows)["s"]
    assert out["design_seconds"] == pytest.approx((50.5, np.quantile(np.arange(1, 101), 0.99), 100.0, 5050.0))
    old = [{k: v for k, v in r.items() if k != "design_seconds"} for r in rows]
    assert "design_seconds" not in aa.summarize(old)["s"]
