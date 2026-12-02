"""Tests of the A/A study (aa_study.py)."""
import itertools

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
