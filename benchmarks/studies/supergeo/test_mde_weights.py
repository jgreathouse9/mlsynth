import csv

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import mlsynth.utils.pangeo_helpers.columns as col
from benchmarks.studies.supergeo import mde_weights as mw

ARMS = ["pairs only", "today, cheapest", "today, automatic", "today's cost, held-out K",
        "squared weight, held-out K", "today's cost, in-sample K", "squared weight, in-sample K",
        "today's cost, oracle K", "squared weight, oracle K", "squared weight, cheapest"]


@pytest.fixture(scope="module")
def panels():
    """Two structures at two seeds, 12 markets, market weights tied to the noise."""
    return {(name, seed): mw.job((name, 12, 2, seed, "size")) for name in ("twins", "unequal noise")
            for seed in (0, 1)}


def test_groups_lists_every_split_once():
    gs = mw.groups(4, 2)
    assert len(gs) == 6 + 4 * 3 + 3                  # pairs, 1 v 2 on each triple, 2 v 2 on the four
    assert all(bin(m).count("1") == len(a) + len(b) and len(a) <= len(b) <= 2 for m, a, b in gs)
    assert len({(m, frozenset(a)) for m, a, b in gs}) == len(gs)


def test_the_exact_path_equals_the_dynamic_program_under_both_costs_and_weights():
    assert mw.check(N=10, panels=1) >= 4             # at least one floor per cost and kind of weight


def test_the_squared_weight_scorer_is_put_back_after_a_failure():
    original = col.score_columns
    with pytest.raises(RuntimeError, match="inside"):
        with mw.squared_weight_cost(np.ones(4)):
            assert col.score_columns is not original
            raise RuntimeError("inside")
    assert col.score_columns is original
    mw.exact_path(8, 2, np.random.default_rng(0).normal(size=(8, 12)), np.arange(1.0, 9.0), True)
    assert col.score_columns is original


def test_the_squared_weight_cost_is_todays_cost_times_the_squared_group_weight():
    rng = np.random.default_rng(3)
    N, Q = 8, 2
    Y = rng.normal(size=(N, 20))
    u = np.exp(0.8 * rng.normal(size=N))
    designs, stats = mw.exact_path(N, Q, Y, u, True)
    assert [s[2] for s in stats] == [1] * len(stats) and [s[4] for s in stats] == list(designs)
    mult = u / u.sum() * N
    for ch in designs.values():
        for c in ch:
            a, b = list(c["side_a"]), list(c["side_b"])
            gap = u[a] @ Y[a] / u[a].sum() - u[b] @ Y[b] / u[b].sum()
            want = ((gap - gap.mean()) ** 2).sum() * (mult[a].sum() + mult[b].sum()) ** 2
            assert c["score"] == pytest.approx(want, rel=1e-9)


def test_market_weights_by_mode():
    rng = np.random.default_rng(0)
    assert mw.market_weights("equal", 5, rng).tolist() == [1.0] * 5
    w = mw.market_weights("indep", 500, rng)
    assert (w > 0).all() and np.log(w).std() == pytest.approx(0.8, rel=0.15)
    with pytest.raises(ValueError, match="weights must be one of"):
        mw.market_weights("population", 5, rng)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 1000), K=st.sampled_from([4, 5, 6, 8, 12]), scale=st.floats(0.1, 50.0))
def test_true_mde_scales_with_the_errors_and_is_infinite_below_six_groups(seed, K, scale):
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(K))
    E = rng.normal(size=(60, K))
    se, mde = mw.true_mde(w, E, np.random.default_rng(seed))
    se2, mde2 = mw.true_mde(w, scale * E, np.random.default_rng(seed))
    assert se == pytest.approx(np.sqrt((w ** 2 * (E ** 2).mean(0)).sum())) and se2 == pytest.approx(scale * se)
    if K < 6:
        assert mde == np.inf and mde2 == np.inf
    else:
        assert 0 < mde < 40 * se and mde2 == pytest.approx(scale * mde, rel=1e-6)


def test_job_rows(panels):
    for (name, seed), (rows, stats) in panels.items():
        now = [r for r in rows if r["arm"] == "path now"]
        var = [r for r in rows if r["arm"] == "path var"]
        assert [r["arm"] for r in rows[len(now) + len(var):]] == ARMS
        assert [r["K"] for r in now] == sorted({r["K"] for r in now}) and now[-1]["K"] == 6
        assert len(stats) == len(now) + len(var)
        for r in rows:
            assert (r["sc"], r["N"], r["Q"], r["seed"], r["weights"]) == (name, 12, 2, seed, "size")
            assert r["se"] > 0 and r["se_in"] > 0 and r["se_ho"] > 0 and r["w_max"] >= 1.0 - 1e-12
            weekly = np.array([float(x) for x in r["vt"].split("|")])
            assert len(weekly) == mw.T0 - mw.TD and np.sqrt(weekly.mean()) == pytest.approx(r["se_ho"], rel=1e-4)
            assert np.isfinite(r["mde"]) == (r["K"] >= 6)
        by_arm = {r["arm"]: r for r in rows}
        assert by_arm["pairs only"]["K"] == 6
        assert by_arm["today, cheapest"]["cost"] == min(r["cost"] for r in now)
        assert by_arm["today's cost, oracle K"]["mde"] == min(r["mde"] for r in now)
        assert by_arm["squared weight, oracle K"]["mde"] == min(r["mde"] for r in var)
        # more groups never cost less: the path's cost rises with its floor
        assert all(a["cost"] <= b["cost"] + 1e-9 for a, b in zip(now, now[1:]))


def test_tables(panels, tmp_path):
    out = tmp_path / "rows.csv"
    rows = [r for panel_rows, _ in panels.values() for r in panel_rows]
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    text = mw.tables([str(out)])
    for title in ("STEP 2.", "STEP 3.", "STEP 4.", "The two paths at the same number of groups"):
        assert title in text
    import pandas as pd
    df = pd.read_csv(out)
    d3, d4 = mw.steps34(df)
    assert len(d3) == len(d4) == 4
    assert np.allclose(d3.fixed, 0.0)                # a row chosen in advance is not flattered by either half
    assert (d3.same <= 1e-12).all()                  # the least of several scores sits at or below its other half
    assert (d4.oracle <= d4.mde_min + 1e-12).all() and (d4.oracle <= 1e-12).all()
    # the plain sweep's choice is one of its two rows, and each cautious rule returns its default or the least score
    auto = df[df.arm == "today, automatic"].set_index(mw.KEY).mde
    pairs = df[df.arm == "pairs only"].set_index(mw.KEY).mde
    assert np.allclose(d4.automatic, np.log(auto / pairs).reindex(pd.MultiIndex.from_frame(d4[mw.KEY])).to_numpy())
    assert all(np.isclose(k, a) or np.isclose(k, m) for k, a, m in zip(d4.keep_auto, d4.automatic, d4.mde_min))
    assert all(np.isclose(k, 0.0) or np.isclose(k, m) for k, m in zip(d4.keep_pairs, d4.mde_min))
    assert "keep_auto" in text and "automatic" in text
    by, total = mw.step2(df)
    assert set(by.sc) == {"twins", "unequal noise"} and list(total.weights) == ["size"]
    both = mw.both_paths(df)
    assert len(both) == 4 and set(both.arm) == {"both paths, held-out K"}
    for key, g in df[df.arm.isin(["path now", "path var"])].groupby(mw.KEY):
        mine = both.set_index(mw.KEY).loc[key]
        assert mine.mde_ho == g.mde_ho.min()         # no row of either path has a lower held-out score
    assert "both_over_today" in by.columns and "both_over_today" in total.columns
    n, bad = mw.cross_check(df)
    assert n > 0 and bad == 0 and f"{n} comparisons, 0 violations" in text
    worse = df.copy()                                # a squared-weight path that is not the cheapest is counted
    worse.loc[worse.arm == "path var", "var_in"] *= 3.0
    assert mw.cross_check(worse)[1] > 0


def test_panels_by_weights():
    for mode in mw.WEIGHTS:
        Y, fut, u, _ = mw.sim("unequal noise", 10, 0, mode)
        assert Y.shape == (10, mw.T0) and fut.shape == (400, 10) and u.shape == (10,) and (u > 0).all()
        assert (u == 1).all() == (mode == "equal")
        Y, fut, u, _ = mw.store_sales(10, 0, mode)
        assert Y.shape == (10, mw.T0) and fut.shape[1] == 10 and len(fut) > 50 and np.isfinite(Y).all()
        assert (u == 1).all() == (mode == "equal") and (u > 0).all()
    # tied to size, a market's noise falls as its weight rises; independent weights leave the panel as it was
    base = mw.sim("mostly noise", 40, 1, "equal")[0]
    tied, _, u, _ = mw.sim("mostly noise", 40, 1, "size")
    assert np.array_equal(mw.sim("mostly noise", 40, 1, "indep")[0], base)
    spread = lambda Y: np.diff(Y, axis=1).std(axis=1)
    assert np.corrcoef(np.log(u), np.log(spread(tied) / spread(base)))[0, 1] < -0.9


def test_main_refuses_a_malformed_command():
    with pytest.raises(SystemExit):
        mw.main(["run", "40"])
