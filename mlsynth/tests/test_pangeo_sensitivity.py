"""How large the estimate is beside the largest gap that opened when nothing was treated (``effects.sensitivity``).

Every run of X consecutive held-out periods is a test with no treatment, and the assignment the held-out weeks judged
gives each a difference-in-differences contrast. The largest of them in absolute size is the scale; the report is the
estimate over it, and the range the effect lies in if the sides drift no further than that during the test.
"""
from __future__ import annotations

import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthDataError
from mlsynth.utils.pangeo_helpers.sensitivity import DriftSensitivity, drift_sensitivity
from mlsynth.utils.pangeo_helpers.time_based import run_errors, window_noise


def _panel(n=8, T0=40, n_post=4, lift=0.0, seed=0, arms=1):
    rng = np.random.default_rng(seed)
    T = T0 + n_post
    common = 100 + np.cumsum(rng.normal(size=T))
    return pd.DataFrame([
        {"unit": f"u{u:02d}", "time": t, "y": y, "arm": f"a{u % arms}", "post": int(t >= T0), "w": 1.0 + u}
        for u in range(n) for t, y in enumerate(common + 3 * u + rng.normal(size=T))])


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "y", "unitid": "unit", "time": "time", "arm": "arm", "max_supergeo_size": 1,
           "display_graphs": False, "post_col": "post", **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _largest(res, df, X, weights=None):
    """The definition, one run at a time, from the panel and the judged design's own groups."""
    wide = df[df["post"] == 0].pivot(index="unit", columns="time", values="y")
    T0, n_B = wide.shape[1], (res.validation.n_holdout if res.validation else res.metadata["n_holdout"])
    pairs = [p for d in res.held_out_designs.values() for p in d.pairs]
    w = np.ones(len(wide)) if weights is None else weights
    w = pd.Series(w, index=wide.index)
    side = lambda s: np.average(wide.loc[s], axis=0, weights=w[s])
    sides = lambda p: np.mean([side(c) for c in (p.controls or [p.control])], axis=0)
    g = [side(p.treatment) - sides(p) for p in pairs]
    share = np.array([w[p.treatment].sum() + w[p.control].sum() for p in pairs])
    share = share / share.sum()
    return max(abs(sum(s * (x[t:t + X].mean() - x[:t].mean()) for s, x in zip(share, g)))
               for t in range(T0 - n_B, T0 - X + 1))


# --- smoke -------------------------------------------------------------------------------------------------------

def test_smoke_every_level_has_its_number():
    res = _fit(_panel(16, arms=2))
    assert set(res.effects.sensitivity) == {"program", "a0", "a1"}
    for level, s in res.effects.sensitivity.items():
        assert isinstance(s, DriftSensitivity) and s.level == level and s.windows == 12 - 4 + 1
        assert s.largest_gap > 0 and math.isfinite(s.times_largest_gap)
    table = res.effects.sensitivity_summary()
    assert list(table.index) == ["program", "a0", "a1"] and "times_largest_gap" in table


def test_an_effect_is_a_multiple_of_the_drift_and_no_effect_is_not():
    """Over twenty panels: without an effect the estimate is mostly inside the largest gap seen, and a lift of five
    times the noise of one market is far outside."""
    def med(lift):
        out = []
        for seed in range(20):
            d = _panel(seed=seed)
            design = _fit(d)
            d.loc[(d["post"] == 1) & d["unit"].isin(design.selected_units), "y"] += lift
            out.append(_fit(d).effects.sensitivity["program"].times_largest_gap)
        return np.median(out)
    assert med(0.0) < 1.2 and med(5.0) > 4.0


# --- what the number is ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [{}, {"refit_design": False}, {"supergeos_per_group": 3}],
                         ids=["the_judged_design", "one_design", "groups_of_three"])
def test_the_largest_gap_is_the_judged_assignments_own(extra):
    d = _panel(12)
    res = _fit(d, **extra)
    s = res.effects.sensitivity["program"]
    assert s.largest_gap == pytest.approx(_largest(res, d, 4), rel=1e-9)
    assert s.att == res.effects.time_based["program"].att == res.effects.randomization["program"].att
    assert s.times_largest_gap == pytest.approx(abs(s.att) / s.largest_gap, rel=1e-12)
    assert (s.windows, s.independent_windows) == (9, 3)


def test_the_range_is_the_estimate_and_the_drift_allowed():
    s = drift_sensitivity("program", 6.0, _RUN, np.ones(1), 4, 2)
    assert s.largest_gap == 3.0 and s.times_largest_gap == 2.0
    assert s.bounds() == (3.0, 9.0) and s.bounds(0) == (6.0, 6.0) and s.bounds(0.5) == (4.5, 7.5)
    low, high = s.bounds(s.times_largest_gap)            # the drift at which no effect is first inside the range
    assert low == 0.0 and high == 12.0


_RUN = np.array([[0.0, 0, 0, 0, 0, 0, 3, 3]])            # flat, then a run of two weeks 3 above every week before


def test_opposite_gaps_cancel_across_pairs_as_they_do_in_the_estimate():
    """The program's gap is the pairs' weighted sum, not the largest pair's: two pairs that drift apart by the same
    amount in opposite directions leave the program where it was."""
    G = np.vstack([_RUN, -_RUN])
    assert drift_sensitivity("p", 1.0, G, np.ones(2), 4, 2).largest_gap == 0.0
    assert drift_sensitivity("p", 1.0, G, np.array([3.0, 1.0]), 4, 2).largest_gap == pytest.approx(1.5)


def test_covariate_adjustment_reads_the_adjusted_gaps():
    d = _panel(12)
    rng = np.random.default_rng(5)
    d["x"] = rng.normal(size=len(d))
    d["y"] += 4.0 * d["x"]
    plain, adjusted = (_fit(d, **kw).effects.sensitivity["program"] for kw in ({}, {"adjust_covariates": ["x"]}))
    assert adjusted.largest_gap < 0.8 * plain.largest_gap


def test_weights_count_as_they_do_in_the_estimate():
    d = _panel(12)
    res = _fit(d, weight_col="w")
    assert res.effects.sensitivity["program"].largest_gap == pytest.approx(
        _largest(res, d, 4, np.arange(1.0, 13.0)), rel=1e-9)


def test_a_launched_design_stands_beside_the_same_drift():
    """Reading the launched groups changes neither the judged design nor, on the weeks the design run had, the
    estimate."""
    d = _panel(12)
    made = _fit(d)
    a, b = (r.effects.sensitivity["program"] for r in (made, _fit(d, launched_design=made)))
    assert b.largest_gap == pytest.approx(a.largest_gap, rel=1e-9)
    assert b.times_largest_gap == pytest.approx(a.times_largest_gap, rel=1e-9)


def test_nothing_else_moves():
    """The standard error of the time-based test is built from the same runs and is what it was."""
    G, w = np.random.default_rng(0).normal(size=(4, 30)).cumsum(axis=1), np.arange(1.0, 5.0)
    e = np.array([[g[s:s + 3].mean() - g[:s].mean() for s in range(20, 28)] for g in G])
    np.testing.assert_allclose(run_errors(G, w, 10, 3), e, rtol=1e-11)
    noise = window_noise(G, w, 10, 3)
    assert noise.se == pytest.approx(math.sqrt(np.sum((w / w.sum()) ** 2 * (e ** 2).mean(axis=1))), rel=1e-11)


# --- invariants --------------------------------------------------------------------------------------------------

gaps = st.tuples(st.integers(1, 6), st.integers(8, 30), st.integers(0, 10_000))


@settings(max_examples=80, deadline=None)
@given(gaps, st.integers(1, 6), st.integers(0, 6), st.floats(-20, 20), st.floats(0.01, 100), st.floats(-1e3, 1e3))
def test_property_units_levels_signs_and_order_do_not_matter(shape, X, more, att, scale, level):
    K, T0, seed = shape
    rng = np.random.default_rng(seed)
    G, w, n_B = rng.normal(size=(K, T0)).cumsum(axis=1), rng.uniform(0.5, 2, size=K), min(X + more, T0 - 1)
    a = drift_sensitivity("p", att, G, w, n_B, X)
    p = rng.permutation(K)
    b = drift_sensitivity("p", -scale * att, -scale * G[p] + level, 3.0 * w[p], n_B, X)
    assert a.windows == n_B - X + 1 and b.windows == a.windows
    assert b.largest_gap == pytest.approx(scale * a.largest_gap, rel=1e-6)
    assert b.times_largest_gap == pytest.approx(a.times_largest_gap, rel=1e-6)
    low, high = a.bounds()
    assert low <= att <= high and (low <= 0.0 <= high) == (a.times_largest_gap <= 1.0)


@settings(max_examples=60, deadline=None)
@given(gaps, st.integers(1, 4), st.integers(0, 8))
def test_property_more_held_out_weeks_never_shrink_the_largest_gap(shape, X, more):
    K, T0, seed = shape
    G = np.random.default_rng(seed).normal(size=(K, T0)).cumsum(axis=1)
    few, many = min(X + more, T0 - 1), min(X + more + 2, T0 - 1)
    one, two = (drift_sensitivity("p", 1.0, G, np.ones(K), n, X).largest_gap for n in (few, many))
    assert two >= one * (1 - 1e-12)


def test_a_large_level_costs_no_digits():
    G = 1e9 + np.random.default_rng(3).integers(-4, 5, size=(2, 12)).astype(float)
    exact = max(abs(sum(sum(map(Fraction, g[s:s + 3])) / 3 - sum(map(Fraction, g[:s])) / s for g in G)) / 2
                for s in range(6, 10))
    assert drift_sensitivity("p", 1.0, G, np.ones(2), 6, 3).largest_gap == pytest.approx(float(exact), rel=1e-12)


# --- edges and refusals ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_B, X", [(0, 2), (3, 4), (8, 2)], ids=["none_held_out", "shorter_than_the_test", "all_held"])
def test_no_untouched_run_means_no_number(n_B, X):
    s = drift_sensitivity("p", 2.0, _RUN, np.ones(1), n_B, X)
    assert s.windows == s.independent_windows == 0 and s.att == 2.0
    assert np.isnan([s.largest_gap, s.times_largest_gap, *s.bounds()]).all()


@pytest.mark.parametrize("att, times", [(2.0, math.inf), (-2.0, math.inf), (0.0, math.nan)])
def test_sides_that_never_moved_apart(att, times):
    s = drift_sensitivity("p", att, np.zeros((2, 10)), np.ones(2), 5, 2)
    assert s.largest_gap == 0.0 and s.times_largest_gap == pytest.approx(times, nan_ok=True) and s.bounds() == (att, att)


def test_a_panel_too_short_to_hold_weeks_out_reports_no_number():
    s = _fit(_panel(4, T0=5, n_post=2)).effects.sensitivity["program"]
    assert s.windows == 0 and np.isnan(s.times_largest_gap)


@pytest.mark.parametrize("times", [-1.0, math.nan, math.inf])
def test_a_drift_that_is_not_a_size_is_refused(times):
    s = drift_sensitivity("p", 2.0, _RUN, np.ones(1), 4, 2)
    with pytest.raises(MlsynthDataError, match="times must be a finite number of at least 0"):
        s.bounds(times)


@pytest.mark.parametrize("G, w, n_B", [(np.zeros(5), np.ones(1), 2), (np.zeros((2, 5)), np.ones(3), 2),
                                       (np.full((1, 5), np.nan), np.ones(1), 2), (np.zeros((1, 5)), np.ones(1), 6)])
def test_malformed_gaps_are_refused(G, w, n_B):
    with pytest.raises(MlsynthDataError):
        drift_sensitivity("p", 1.0, G, w, n_B, 2)
