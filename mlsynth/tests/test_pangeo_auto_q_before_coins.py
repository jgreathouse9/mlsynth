"""PANGEO's automatic choice of the group size scores each design before its coins are drawn.

The sign-flip test the effects report has its nominal size "for any design fixed before the coins"
(``effects._adid_flip_inference``). The automatic choice compares the designs of the group sizes by their held-out
program MDE. It used to read each pair's noise as the residual of the augmented DiD fit of the half the coin
treats on the other half, and its baseline as that half's level. Both depend on which half the coin picked, so the
design returned depended on ``assignment_seed``: on the 14-market panel below, seeds 0 to 5 returned sizes 2, 2, 1,
2, 2, 1. These tests pin the score that replaces it:

* ``power.mde_before_coins``: each pair's noise variance is the mean of its two orientations', its baseline the mean
  of its two halves' levels, and the serial correlation is pooled over both orientations; the result is the same,
  to the last bit, whichever orientation of a pair is listed first;
* the sweep's rows and the design the automatic choice returns do not depend on the seed, while the labels still do;
* with plain DiD, where one orientation's residual is the other's negated, the score's absolute MDE is the reported
  program MDE.
"""

from __future__ import annotations

import math
import types

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import pipeline, power


def _panel(seed: int, n: int, T: int = 24) -> np.ndarray:
    r = np.random.default_rng(seed)
    F = np.cumsum(r.normal(size=(2, T)), 1) * 0.3 + r.normal(size=(2, T))
    return 100 + 10 * r.normal(size=(n, 1)) + r.normal(size=(n, 2)) @ F + r.normal(size=(n, T))


def _long(Y: np.ndarray, weights=None) -> pd.DataFrame:
    n, T = Y.shape
    df = pd.DataFrame({"unit": np.repeat([f"u{i:02d}" for i in range(n)], T), "time": np.tile(np.arange(T), n),
                       "sales": Y.ravel(), "arm": "A"})
    if weights is not None:
        df["pop"] = np.repeat(np.asarray(weights, dtype=float), T)
    return df


def _fit(Y, weights=None, **kw):
    cfg = {"df": _long(Y, weights), "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
           "display_graphs": False, **kw}
    if weights is not None:
        cfg["weight_col"] = "pop"
    return PANGEO(cfg).fit()


def _groups(res):
    return tuple(sorted(tuple(sorted(p.treatment + p.control)) for p in res.arm_designs["A"].pairs))


def _treated(res):
    return tuple(sorted(u for p in res.arm_designs["A"].pairs for u in p.treatment))


def _rows(K=8, seed=3, T0=30, n=12):
    """K pairs with different noise in their two orientations, unequal weights and levels."""
    rng = np.random.default_rng(seed)
    return [dict(resid=(rng.normal(0, 1 + k, n), rng.normal(0, 3 - 0.2 * k, n)), weight=float(rng.uniform(1, 3)),
                 baseline=(float(rng.uniform(50, 150)), float(rng.uniform(50, 150))), T0=T0) for k in range(K)]


def _swapped(row):
    return dict(row, resid=row["resid"][::-1], baseline=row["baseline"][::-1])


# --- smoke ---------------------------------------------------------------------------------------------------------

def test_smoke_the_automatic_choice_returns_a_design_and_a_finite_score(monkeypatch):
    """Smoke: an automatic fit returns a design, and the row of the size it chose holds a finite positive MDE."""
    monkeypatch.setattr(pipeline, "_AUTO_Q_CAP", 2)
    res = _fit(_panel(0, 14), min_pairs=6)
    row = next(r for r in res.metadata["q_sweep"] if r["q"] == res.metadata["q_selected"])
    assert row["feasible"] and math.isfinite(row["mean_program_mde_pct"]) and row["mean_program_mde_pct"] > 0
    assert math.isfinite(row["mde_se"]) and row["mde_se"] > 0


# --- the reproduction ----------------------------------------------------------------------------------------------

def test_the_automatic_choice_does_not_depend_on_the_seed(monkeypatch):
    """Reproduction: 14 markets, 24 periods, at least 6 pairs, sizes 1 and 2. Scored at the coins drawn, seeds 0 to
    5 returned sizes 2, 2, 1, 2, 2, 1. Scored before them, every seed returns one design and one sweep, and the
    seeds still label it differently."""
    monkeypatch.setattr(pipeline, "_AUTO_Q_CAP", 2)
    Y = _panel(1, 14)
    fits = [_fit(Y, min_pairs=6, assignment_seed=s) for s in range(6)]
    assert len({f.metadata["q_selected"] for f in fits}) == 1
    assert len({_groups(f) for f in fits}) == 1
    assert all(f.metadata["q_sweep"] == fits[0].metadata["q_sweep"] for f in fits[1:])
    assert len({_treated(f) for f in fits}) > 1


def test_the_sweeps_rows_do_not_depend_on_the_seed_with_market_weights():
    """Unit: with unequal market weights the diagnostic sweep of a fixed size is the same, to the last bit, under two
    seeds (a pair's weight is summed without regard to which half comes first)."""
    Y = _panel(4, 12)
    w = np.random.default_rng(8).uniform(0.3, 2.7, 12)
    a = _fit(Y, w, max_supergeo_size=1, compute_q_sweep=True, assignment_seed=0)
    b = _fit(Y, w, max_supergeo_size=1, compute_q_sweep=True, assignment_seed=5)
    assert _treated(a) != _treated(b)
    assert a.metadata["q_sweep"] == b.metadata["q_sweep"]
    assert any(r["feasible"] and math.isfinite(r["mean_program_mde_pct"]) for r in a.metadata["q_sweep"])


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10 ** 6), n=st.sampled_from([12, 14]), T=st.integers(12, 20),
       s1=st.integers(0, 2 ** 31), s2=st.integers(0, 2 ** 31), weighted=st.booleans(),
       augment=st.booleans(), trend=st.booleans())
def test_property_the_sweep_is_a_function_of_the_panel_alone(seed, n, T, s1, s2, weighted, augment, trend):
    """Property: over panels, seeds, market weights and the effect's model, the sweep's rows are the same under any
    two seeds."""
    Y = _panel(seed, n, T)
    w = np.random.default_rng(seed).uniform(0.5, 2.0, n) if weighted else None
    kw = dict(max_supergeo_size=1, compute_q_sweep=True, att_augment=augment, att_trend=trend,
              power_post_periods=[2, 4])
    a = _fit(Y, w, assignment_seed=s1, **kw)
    b = _fit(Y, w, assignment_seed=s2, **kw)
    assert a.metadata["q_sweep"] == b.metadata["q_sweep"]


# --- the score -----------------------------------------------------------------------------------------------------

def test_the_score_is_the_mde_at_each_pairs_noise_averaged_over_its_two_orientations():
    """Unit: against the formula written out. Variance: the mean of the two orientations'. Serial correlation:
    pooled over both. Baseline: the mean of the two halves' levels. Weights: shares of the total."""
    rows = _rows()
    K = len(rows)
    w = np.array([r["weight"] for r in rows])
    w = w / w.sum()
    s2 = np.array([(a @ a / (a.size - 1) + b @ b / (b.size - 1)) / 2 for a, b in (r["resid"] for r in rows)])
    rho = power._pooled_ar1_rho([x for r in rows for x in r["resid"]])
    base = float(w @ np.array([sum(r["baseline"]) / 2 for r in rows]))
    got = power.mde_before_coins(rows, post_periods=[2, 4, 9], alpha=0.05, power_target=0.8)
    assert len(got) == 3
    for X, (mde, pct) in zip([2, 4, 9], got):
        var = s2 * (power._variance_inflation(X, rho) + power._variance_inflation(30, rho))
        se = math.sqrt(float(np.sum(w ** 2 * var)))
        want = power._flip_multiplier(K, 0.05, 0.8, np.sqrt(var), se) * se
        assert mde == pytest.approx(want, rel=1e-12) and mde > 0
        assert pct == pytest.approx(100 * want / base, rel=1e-12)


def test_the_score_falls_between_the_two_one_sided_scores():
    """Unit: with every pair noisier in its second orientation, the score lies strictly between the MDE with every
    first half treated and the MDE with every second half treated."""
    rng = np.random.default_rng(0)
    rows = [dict(resid=(rng.normal(0, 1, 16), rng.normal(0, 3, 16)), weight=1.0, baseline=(100.0, 100.0), T0=20)
            for _ in range(9)]
    one = lambda i: power.mde_before_coins([dict(r, resid=(r["resid"][i], r["resid"][i])) for r in rows],
                                           post_periods=[4], alpha=0.05, power_target=0.8)[0][0]
    both = power.mde_before_coins(rows, post_periods=[4], alpha=0.05, power_target=0.8)[0][0]
    assert one(0) < both < one(1)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), K=st.integers(1, 16), flips=st.integers(0, 2 ** 16 - 1),
       n=st.integers(2, 20), T0=st.integers(1, 60), X=st.integers(1, 12))
def test_property_the_score_does_not_depend_on_which_orientation_is_listed_first(seed, K, flips, n, T0, X):
    """Property: listing any subset of the pairs with their two orientations exchanged returns the same floats.
    A choice between two designs with equal scores then cannot turn on the coins."""
    rows = _rows(K, seed, T0, n)
    other = [_swapped(r) if flips >> k & 1 else r for k, r in enumerate(rows)]
    a = power.mde_before_coins(rows, post_periods=[X], alpha=0.05, power_target=0.8)
    b = power.mde_before_coins(other, post_periods=[X], alpha=0.05, power_target=0.8)
    assert repr(a) == repr(b)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), K=st.integers(7, 14), scale=st.floats(1e-3, 1e3))
def test_property_the_score_scales_with_the_noise_and_its_percent_does_not(seed, K, scale):
    """Property: multiplying the outcome by c multiplies every residual and level by c, the absolute MDE by c, and
    leaves the percent MDE where it was."""
    rows = _rows(K, seed)
    big = [dict(r, resid=tuple(scale * x for x in r["resid"]), baseline=tuple(scale * b for b in r["baseline"]))
           for r in rows]
    (m0, p0), = power.mde_before_coins(rows, post_periods=[4], alpha=0.05, power_target=0.8)
    (m1, p1), = power.mde_before_coins(big, post_periods=[4], alpha=0.05, power_target=0.8)
    assert m1 == pytest.approx(scale * m0, rel=1e-9) and p1 == pytest.approx(p0, rel=1e-9)


def test_plain_did_scores_a_design_at_its_reported_absolute_mde():
    """Unit: under plain DiD one orientation's residual is the other's negated, so both have one variance and one
    serial correlation, and the score's absolute MDE is the reported program MDE at every horizon."""
    res = _fit(_panel(2, 16), max_supergeo_size=1, att_augment=False, att_trend=False, power_post_periods=[2, 4, 8])
    got = power.mde_before_coins(pipeline._rows_before_coins(res, None), post_periods=[2, 4, 8], alpha=0.05,
                                 power_target=0.8)
    want = [pt.mde_absolute for pt in res.power.program.points]
    assert [m for m, _ in got] == pytest.approx(want, rel=1e-12)


def test_the_augmented_fit_gives_a_pair_two_different_noises():
    """Unit: the reason the score averages. Under the augmented DiD the residual of half A regressed on half B is
    not the residual of B on A, so a pair's stored held-out residual is one of the two the score reads. The score is
    taken on the design that was judged, which ``refit_design=False`` returns."""
    res = _fit(_panel(2, 16), max_supergeo_size=1, power_post_periods=[4], refit_design=False)
    rows = pipeline._rows_before_coins(res, None)
    pairs = res.arm_designs["A"].pairs
    assert len(rows) == len(pairs) == 8
    differ = 0
    for row, p in zip(rows, pairs):
        a, b = row["resid"]
        assert any(np.array_equal(np.asarray(p.holdout_resid), x) for x in (a, b))
        differ += not np.allclose(a @ a, b @ b, rtol=1e-6)
        assert row["weight"] == 2.0 and row["T0"] == 24
        assert sorted(row["baseline"]) == pytest.approx(sorted([float(np.mean(p.treatment_mean)),
                                                                float(np.mean(p.control_mean))]), rel=1e-12)
    assert differ == len(pairs)


def test_the_sweep_row_is_the_score_and_the_reported_mde_moves_with_the_seed():
    """Unit: the row of the fitted size is ``_design_mde`` of the fitted design under either seed, while the mean
    program MDE reported at the coins drawn differs between the seeds. ``refit_design=False`` returns the judged design,
    the one scored."""
    Y = _panel(6, 14)
    a = _fit(Y, max_supergeo_size=1, compute_q_sweep=True, assignment_seed=0, refit_design=False)
    b = _fit(Y, max_supergeo_size=1, compute_q_sweep=True, assignment_seed=29, refit_design=False)
    row = next(r for r in a.metadata["q_sweep"] if r["q"] == 1)
    assert row["mean_program_mde_pct"] == pipeline._design_mde(a, None) == pipeline._design_mde(b, None)
    assert row["mde_se"] == pytest.approx(row["mean_program_mde_pct"] / math.sqrt(2.0 * (a.metadata["n_holdout"] - 1)))
    assert pipeline._mean_program_mde(a) != pytest.approx(pipeline._mean_program_mde(b), rel=1e-9)


@pytest.mark.parametrize("lead, first, second", [
    (np.ones(20), np.array([2.0 ** -49, 1.0]), np.array([2.0 ** -48, 1.0])),
    (np.ones(40), np.array([2.0 ** -24, 0.0]), np.array([2.0 ** -24, 2.0 ** -24])),
], ids=["cross products", "squares"])
def test_a_pairs_two_orientations_are_summed_before_they_join_the_other_pairs(lead, first, second):
    """Unit: the serial correlation's two sums take a pair's two terms as one sum. Added to the running sum one at a
    time, the result would turn on which is listed first. First case, the lag cross products: the running sum is
    19, whose spacing is 2^-48, and the pair's two terms are 2^-49 and 2^-48; (19 + 2^-49) + 2^-48 is 19 + 2^-48
    and (19 + 2^-48) + 2^-49 is 19 + 2^-47, while 19 + (2^-49 + 2^-48) is 19 + 2^-47 in either order. Second case,
    the sums of squares: 40, with terms 2^-48 and 2^-47."""
    quiet = np.zeros(2)
    rows = [dict(resid=(lead, np.zeros(lead.size)), weight=1.0, baseline=(100.0, 100.0), T0=60),
            dict(resid=(first, second), weight=1.0, baseline=(100.0, 100.0), T0=60)]
    rows += [dict(resid=(quiet, quiet), weight=1.0, baseline=(100.0, 100.0), T0=60) for _ in range(6)]
    kw = dict(post_periods=[50], alpha=0.05, power_target=0.8)
    a = power.mde_before_coins(rows, **kw)
    b = power.mde_before_coins([rows[0], _swapped(rows[1])] + rows[2:], **kw)
    assert repr(a) == repr(b) and math.isfinite(a[0][0]) and a[0][0] > 0


@pytest.mark.parametrize("heavy, total", [((1.0, 0.5), 1.5 + 2.0 ** -52), ((2.0 ** 53, 1.0), 2.0 ** 53 + 2.0)],
                         ids=["plain addition", "compensated addition"])
def test_a_pairs_weight_does_not_depend_on_which_half_is_listed_first(heavy, total):
    """Unit: a pair's weight is the correctly rounded sum of its units' weights (``math.fsum``), so it is the same
    whichever half is listed first. One half's units weigh 2^-53 each. With the other half's at 1 and 0.5, adding
    in the order listed gives 1.5 + 2^-52 with the light half first and 1.5 with it second; the exact sum is
    1.5 + 2^-52. With the other half's at 2^53 and 1, the built-in ``sum`` (compensated from Python 3.12) gives
    2^53 + 2 with the light half first and 2^53 with it second, and plain addition gives 2^53 in both; the exact
    sum, 2^53 + 1 + 2^-52, rounds to 2^53 + 2. The rows of the two orientations are each other's, with the
    residuals and the levels exchanged."""
    t = np.arange(24.0)
    hi, lo = 100 + np.sin(t), 90 + np.cos(t)
    md = {"frac_E": 0.7, "att_augment": True, "att_trend": True}

    def result(treated, control):
        pair = types.SimpleNamespace(treatment=treated[0], control=control[0], treatment_mean=treated[1],
                                     control_mean=control[1])
        return types.SimpleNamespace(metadata=md, arm_designs={"A": types.SimpleNamespace(pairs=[pair])})

    uw = {"a": 2.0 ** -53, "b": 2.0 ** -53, "c": heavy[0], "d": heavy[1]}
    small, large = (("a", "b"), hi), (("c", "d"), lo)
    (one,), (other,) = (pipeline._rows_before_coins(result(small, large), uw),
                        pipeline._rows_before_coins(result(large, small), uw))
    assert one["weight"] == other["weight"] == total
    assert one["baseline"] == other["baseline"][::-1] and one["T0"] == other["T0"] == 24
    assert all(np.array_equal(x, y) for x, y in zip(one["resid"], other["resid"][::-1]))
    kw = dict(post_periods=[4], alpha=0.05, power_target=0.8)
    assert repr(power.mde_before_coins([one] * 8, **kw)) == repr(power.mde_before_coins([other] * 8, **kw))


def test_the_score_reads_the_fits_level_power_and_horizons():
    """Unit: the score is computed at the fit's own alpha, power target and horizons, not at the defaults."""
    Y = _panel(6, 16)
    res = _fit(Y, max_supergeo_size=1, power_alpha=0.1, power_target=0.9, power_post_periods=[2, 9])
    rows = pipeline._rows_before_coins(res, None)
    want = power.mde_before_coins(rows, post_periods=[2, 9], alpha=0.1, power_target=0.9)
    assert pipeline._design_mde(res, None) == pytest.approx(np.mean([pct for _, pct in want]), rel=1e-12)
    for other in (dict(post_periods=[2, 9], alpha=0.05, power_target=0.9),
                  dict(post_periods=[2, 9], alpha=0.1, power_target=0.8),
                  dict(post_periods=[4], alpha=0.1, power_target=0.9)):
        got = np.mean([pct for _, pct in power.mde_before_coins(rows, **other)])
        assert pipeline._design_mde(res, None) != pytest.approx(got, rel=1e-6)


def test_the_serial_correlation_is_kept_within_its_bounds():
    """Unit: a pooled lag-1 autocorrelation past +-0.99 is cut to it (a constant residual's is (n - 1) / n), and
    series with no variance give 0."""
    assert power._pooled_ar1_rho([np.ones(400)]) == 0.99
    assert power._ar1_rho(-5.0, 1.0) == -0.99 and power._ar1_rho(0.3, 1.0) == 0.3
    assert power._ar1_rho(0.0, 0.0) == 0.0


# --- edges ---------------------------------------------------------------------------------------------------------

def test_one_period_residuals_carry_no_serial_correlation():
    """Edge: a residual of one period has no lag: it adds nothing to the pooled autocorrelation, which is then 0,
    and its noise is its square."""
    assert power._ar1_sums(np.array([3.0])) == (0.0, 0.0)
    rng = np.random.default_rng(5)
    rows = [dict(resid=(rng.normal(size=1), rng.normal(size=1)), weight=1.0, baseline=(10.0, 10.0), T0=9)
            for _ in range(8)]
    (mde, _), = power.mde_before_coins(rows, post_periods=[3], alpha=0.05, power_target=0.8)
    s2 = np.array([(float(a[0]) ** 2 + float(b[0]) ** 2) / 2 for a, b in (r["resid"] for r in rows)])
    var = s2 * (1 / 3 + 1 / 9)
    se = math.sqrt(float(np.sum(var)) / 64)
    assert mde == pytest.approx(power._flip_multiplier(8, 0.05, 0.8, np.sqrt(var), se) * se, rel=1e-12)



@pytest.mark.parametrize("K", [1, 2, 5])
def test_too_few_pairs_to_reject_scores_infinite(K):
    """Edge: with five or fewer pairs at alpha 0.05 the sign-flip test cannot reject; the MDE is infinite."""
    (mde, pct), = power.mde_before_coins(_rows(K), post_periods=[4], alpha=0.05, power_target=0.8)
    assert mde == math.inf and pct == math.inf


def test_no_pairs_scores_nothing():
    """Edge: a level with no pairs has no MDE: nan at every horizon."""
    got = power.mde_before_coins([], post_periods=[2, 4], alpha=0.05, power_target=0.8)
    assert len(got) == 2 and all(math.isnan(m) and math.isnan(p) for m, p in got)


def test_pairs_without_noise_score_zero():
    """Edge: halves that track each other exactly leave zero residuals; the MDE is 0, not nan."""
    rows = [dict(resid=(np.zeros(8), np.zeros(8)), weight=2.0, baseline=(10.0, 12.0), T0=20) for _ in range(8)]
    assert power.mde_before_coins(rows, post_periods=[4], alpha=0.05, power_target=0.8) == [(0.0, 0.0)]


def test_a_zero_baseline_leaves_the_percent_undefined():
    """Edge: halves whose levels average to zero give an absolute MDE and no percent."""
    rows = [dict(r, baseline=(5.0, -5.0)) for r in _rows()]
    (mde, pct), = power.mde_before_coins(rows, post_periods=[4], alpha=0.05, power_target=0.8)
    assert math.isfinite(mde) and mde > 0 and math.isnan(pct)


def test_a_single_held_out_period_falls_back_on_the_centred_gap():
    """Edge: a residual of fewer than two periods carries no variance; the pair's noise is read from its gap over
    the whole pre-period, centred, as the reported power does, and the gap's two orientations are each other's
    negation."""
    res = _fit(_panel(2, 16), max_supergeo_size=1, power_post_periods=[4])
    pair = res.arm_designs["A"].pairs[0]
    a, b = pipeline._both_resids(pair, np.arange(17), np.array([23]), True, True)
    gap = np.asarray(pair.treatment_mean) - np.asarray(pair.control_mean)
    assert a.size == 24 and np.array_equal(a, gap - gap.mean()) and np.array_equal(b, -(gap - gap.mean()))
    two, _ = pipeline._both_resids(pair, np.arange(17), np.array([22, 23]), True, True)
    assert two.size == 2


def test_a_design_without_a_power_analysis_scores_infinite():
    """Edge: no power analysis, no score."""
    res = _fit(_panel(2, 12), max_supergeo_size=1, compute_power=False)
    assert res.power is None and pipeline._design_mde(res, None) == math.inf


def test_a_design_with_no_finite_percent_scores_infinite(monkeypatch):
    """Edge: when no horizon has a finite percent MDE the score is infinite, so the size is chosen only when every
    size is."""
    res = _fit(_panel(2, 12), max_supergeo_size=1, power_post_periods=[4])
    monkeypatch.setattr(power, "mde_before_coins", lambda *a, **k: [(1.0, math.nan), (math.inf, math.inf)])
    assert pipeline._design_mde(res, None) == math.inf


# --- failures ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, value", [("alpha", 0.0), ("alpha", 1.0), ("power_target", 0.0),
                                         ("power_target", 1.5), ("alpha", float("nan"))])
def test_a_level_or_power_outside_the_unit_interval_raises(name, value):
    """Failure: alpha and power_target lie strictly between 0 and 1."""
    kw = dict(post_periods=[4], alpha=0.05, power_target=0.8)
    kw[name] = value
    with pytest.raises(MlsynthConfigError, match=name):
        power.mde_before_coins(_rows(), **kw)


@pytest.mark.parametrize("weight", [0.0, -1.0, float("inf"), float("nan")])
def test_a_pair_weight_that_is_not_finite_and_positive_raises(weight):
    """Failure: a pair's weight is finite and positive."""
    rows = _rows()
    rows[3] = dict(rows[3], weight=weight)
    with pytest.raises(MlsynthDataError, match="weight"):
        power.mde_before_coins(rows, post_periods=[4], alpha=0.05, power_target=0.8)


def test_a_unit_without_a_weight_raises():
    """Failure: with market weights, a unit of the design missing from them is reported, not weighted 0."""
    res = _fit(_panel(2, 12), max_supergeo_size=1, power_post_periods=[4])
    weights = {u: 1.0 for p in res.arm_designs["A"].pairs for u in p.treatment + p.control}
    weights.pop(next(iter(weights)))
    with pytest.raises(MlsynthDataError, match="no aggregation weight"):
        pipeline._rows_before_coins(res, weights)
