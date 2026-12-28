"""The minimum detectable return on spend takes its noise from the ratio's own contrast.

The reported return divides the pairs' plain difference-in-differences contrasts of the outcome (mean post minus
mean over every pre period, ``effects._pair_did_contrasts``) by those of spend, whatever ATT model the fit uses
(``att_augment``, ``att_trend``). Its minimum detectable value is the MDE of that contrast over the spend contrast,
so each pair's noise is the plain difference-in-differences residual, fit on the estimation window E and evaluated
on the held-out blank window B (``SupergeoPair.ratio_resid``), with the serial correlation pooled from those
residuals (``PangeoPower.ratio_serial_correlation``). The ATT's MDE keeps the ATT model's residuals.

``benchmarks/cases/pangeo_power.py`` measured the difference on google/trimmed_match's design data: with the ATT's
noise, single windows' predicted spreads of the return differed from the ratio's by up to a factor of 2.5.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import types
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy.stats import t as tdist

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.pipeline import _build_pair, _windows
from mlsynth.utils.pangeo_helpers.power import compute_pangeo_power, power_with_budget
from mlsynth.utils.pangeo_helpers.structures import SupergeoPair

_BUDGET = 25_000.0
_MODELS = [(True, True), (True, False), (False, True), (False, False)]


@functools.lru_cache(maxsize=None)
def _fit(augment: bool = True, trend: bool = True, budget: float | None = _BUDGET):
    # 26 markets per arm give 7 pairs per arm and 14 in the program. With 5 pairs or fewer the sign-flip test cannot
    # reject at alpha 0.05 and every MDE is infinite, so an equality between two MDEs would compare infinity with
    # infinity.
    df = make_seasonal_sales_panel(units_per_arm=26, arms=("A", "B"), T=60, seed=0, covariates=True)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2,
               display_graphs=False, att_augment=augment, att_trend=trend)
    if budget is not None:
        cfg["power_budget"] = budget
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _pairs(res):
    """The pairs of the design ``res.power`` describes, the one judged on held-out weeks."""
    return [p for d in res.held_out_designs.values() for p in d.pairs]


def _curves(power):
    return [("program", power.program)] + list(power.arms.items())


def _design_key(res):
    return [(tuple(p.treatment), tuple(p.control)) for p in _pairs(res)]


def _f(n, rho):
    """Variance factor of the mean of n AR(1) periods, written out independently of the library."""
    if n == 1 or rho == 0.0:
        return 1.0 / n
    return (1.0 + 2.0 * sum((1.0 - k / n) * rho ** k for k in range(1, n))) / n


def _pooled_rho(series):
    num = sum(float(r[:-1] @ r[1:]) for r in series if r.size >= 2)
    den = sum(float(r @ r) for r in series if r.size >= 2)
    return 0.0 if den <= 1e-12 else float(np.clip(num / den, -0.99, 0.99))


def _expected_ratio_se(pairs, X, weights=None):
    """The ratio's standard error from the documented formula: plain DiD residuals on B, pooled AR(1)."""
    series = []
    for p in pairs:
        r = np.asarray(p.ratio_resid, dtype=float)
        if r.size < 2:
            gap = np.asarray(p.treatment_mean) - np.asarray(p.control_mean)
            r = gap - gap.mean()
        series.append(r)
    rho = _pooled_rho(series)
    w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float) if weights is None else weights
    w = w / w.sum()
    s2 = np.array([float(r @ r) / max(r.size - 1, 1) for r in series])
    T0 = [np.asarray(p.treatment_mean).size for p in pairs]
    var = sum(wi ** 2 * si * (_f(X, rho) + _f(t, rho)) for wi, si, t in zip(w, s2, T0))
    return float(np.sqrt(var)), rho


# --- smoke -----------------------------------------------------------------------------------------------------------

def test_smoke_a_default_fit_reports_the_ratios_noise():
    res = _fit()
    assert -0.99 <= res.power.ratio_serial_correlation <= 0.99
    for _, curve in _curves(res.power):
        for pt in curve.points:
            assert np.isfinite(pt.ratio_se) and pt.ratio_se > 0.0
            assert np.isfinite(pt.ratio_mde_absolute) and pt.ratio_mde_absolute > 0.0
            assert np.isfinite(pt.mde_iroas) and pt.mde_iroas > 0.0
    for p in _pairs(res):
        assert p.ratio_resid.size >= 2 and np.all(np.isfinite(p.ratio_resid))


# --- unit ------------------------------------------------------------------------------------------------------------

def test_each_pairs_ratio_residual_is_plain_did_fit_on_e_and_evaluated_on_b():
    res = _fit()
    T0 = _pairs(res)[0].treatment_mean.size
    e_idx, b_idx, holdout = _windows(T0, 0.7)
    assert holdout
    for p in _pairs(res):
        gap = p.treatment_mean - p.control_mean
        np.testing.assert_allclose(p.ratio_resid, gap[b_idx] - gap[e_idx].mean(), rtol=1e-12, atol=1e-9)


def test_the_fixture_tells_the_att_models_apart():
    """The invariance below has power only if the ATT's noise moves with its model."""
    a, b = _fit(True, True), _fit(False, False)
    assert _design_key(a) == _design_key(b)
    assert abs(a.power.program.points[2].se / b.power.program.points[2].se - 1.0) > 0.05


@pytest.mark.parametrize("augment,trend", _MODELS[1:])
def test_the_minimum_detectable_return_does_not_move_with_the_att_model(augment, trend):
    base, other = _fit(True, True), _fit(augment, trend)
    assert _design_key(base) == _design_key(other)
    assert other.power.ratio_serial_correlation == pytest.approx(base.power.ratio_serial_correlation, rel=1e-12)
    for (_, ca), (_, cb) in zip(_curves(base.power), _curves(other.power)):
        for pa, pb in zip(ca.points, cb.points):
            assert pb.ratio_se == pytest.approx(pa.ratio_se, rel=1e-12)
            assert pb.ratio_mde_absolute == pytest.approx(pa.ratio_mde_absolute, rel=1e-12)
            assert pb.mde_iroas == pytest.approx(pa.mde_iroas, rel=1e-12)


def test_under_plain_did_without_a_trend_the_ratios_noise_is_the_atts():
    res = _fit(False, False)
    assert res.power.ratio_serial_correlation == res.power.serial_correlation
    for _, curve in _curves(res.power):
        for pt in curve.points:
            assert pt.ratio_se == pt.se
            assert pt.ratio_mde_absolute == pt.mde_absolute


def test_the_ratios_standard_error_is_the_documented_formula():
    res = _fit()
    pairs = _pairs(res)
    for X in (1, 4, 12):
        out = compute_pangeo_power(res.held_out_designs, post_periods=[X])
        expected, rho = _expected_ratio_se(pairs, X)
        assert out.ratio_serial_correlation == pytest.approx(rho, rel=1e-12)
        assert out.program.points[0].ratio_se == pytest.approx(expected, rel=1e-10)
        for arm, d in res.held_out_designs.items():         # each arm at the program's pooled correlation
            assert out.arms[arm].points[0].ratio_se == pytest.approx(_arm_se(d.pairs, X, rho), rel=1e-10)


def _arm_se(pairs, X, rho):
    """An arm's ratio standard error at the program's pooled correlation."""
    w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float)
    w = w / w.sum()
    s2 = np.array([float(p.ratio_resid @ p.ratio_resid) / (p.ratio_resid.size - 1) for p in pairs])
    T0 = [p.treatment_mean.size for p in pairs]
    return float(np.sqrt(sum(wi ** 2 * si * (_f(X, rho) + _f(t, rho)) for wi, si, t in zip(w, s2, T0))))


def test_the_ratios_mde_is_the_multiplier_times_its_standard_error():
    """Every level of the fixture has 7 or more pairs, where the sign-flip test's multiplier is t's with K - 1
    degrees of freedom."""
    res = _fit()
    alpha, power = res.power.alpha, res.power.power_target
    for _, curve in _curves(res.power):
        assert curve.power_model == "t" and curve.n_pairs >= 7
        mult = tdist.ppf(1.0 - alpha / 2.0, curve.n_pairs - 1) + tdist.ppf(power, curve.n_pairs - 1)
        for pt in curve.points:
            assert pt.ratio_multiplier == pytest.approx(mult, rel=1e-12)
            assert pt.ratio_mde_absolute == pytest.approx(mult * pt.ratio_se, rel=1e-12)


def test_the_minimum_detectable_return_is_the_ratios_mde_over_the_denominator():
    res = _fit()
    for _, curve in _curves(res.power):
        for pt in curve.points:
            C = _BUDGET * curve.spend_per_budget / pt.post_periods
            assert pt.mde_iroas == pytest.approx(pt.ratio_mde_absolute / C, rel=1e-12)


def test_the_default_fixture_tells_the_ratios_mde_from_the_atts():
    """With the default ATT model the two MDEs differ, so the test above has power to fail."""
    pt = _fit().power.program.points[2]
    assert abs(pt.ratio_mde_absolute / pt.mde_absolute - 1.0) > 0.05


def test_the_budget_for_a_return_uses_the_ratios_mde():
    res = _fit(budget=None)
    for level, curve in _curves(res.power):
        for pt in curve.points:
            expected = pt.ratio_mde_absolute * pt.post_periods / (0.5 * curve.spend_per_budget)
            assert res.power.budget_for_iroas(0.5, pt.post_periods, level=level) == pytest.approx(expected,
                                                                                                    rel=1e-12)


def test_the_att_power_is_unchanged_by_the_ratios_noise():
    """The ATT's MDE still comes from the ATT model's residuals."""
    res = _fit()
    out = compute_pangeo_power(res.held_out_designs)
    swapped = {a: dataclasses.replace(d, pairs=[dataclasses.replace(p, ratio_resid=p.ratio_resid * 3.0)
                                                for p in d.pairs]) for a, d in res.held_out_designs.items()}
    other = compute_pangeo_power(swapped)
    assert other.serial_correlation == out.serial_correlation
    for (_, ca), (_, cb) in zip(_curves(out), _curves(other)):
        assert [p.se for p in ca.points] == [p.se for p in cb.points]
        assert [p.mde_absolute for p in ca.points] == [p.mde_absolute for p in cb.points]
        for pa, pb in zip(ca.points, cb.points):
            assert pb.ratio_se == pytest.approx(3.0 * pa.ratio_se, rel=1e-12)


# --- edge ------------------------------------------------------------------------------------------------------------

def test_a_pair_without_a_ratio_residual_falls_back_to_its_full_pre_gap():
    res = _fit()
    designs = {a: dataclasses.replace(d, pairs=[dataclasses.replace(p, ratio_resid=np.empty(0)) for p in d.pairs])
               for a, d in res.held_out_designs.items()}
    out = compute_pangeo_power(designs, post_periods=[4])
    expected, rho = _expected_ratio_se(_pairs(types.SimpleNamespace(held_out_designs=designs)), 4)
    assert out.ratio_serial_correlation == pytest.approx(rho, rel=1e-12)
    assert out.program.points[0].ratio_se == pytest.approx(expected, rel=1e-10)


def test_each_residual_falls_back_on_its_own():
    """A missing ATT residual does not take the ratio's with it, and a missing ratio residual leaves the ATT's."""
    res = _fit()
    base = compute_pangeo_power(res.held_out_designs, post_periods=[4])
    no_att = {a: dataclasses.replace(d, pairs=[dataclasses.replace(p, holdout_resid=np.empty(0)) for p in d.pairs])
              for a, d in res.held_out_designs.items()}
    no_ratio = {a: dataclasses.replace(d, pairs=[dataclasses.replace(p, ratio_resid=np.empty(0)) for p in d.pairs])
                for a, d in res.held_out_designs.items()}
    a = compute_pangeo_power(no_att, post_periods=[4])
    b = compute_pangeo_power(no_ratio, post_periods=[4])
    assert a.program.points[0].ratio_se == base.program.points[0].ratio_se
    assert a.program.points[0].se != base.program.points[0].se
    assert b.program.points[0].se == base.program.points[0].se
    assert b.program.points[0].ratio_se != base.program.points[0].ratio_se


def test_a_single_period_ratio_residual_falls_back():
    res = _fit()
    designs = {a: dataclasses.replace(d, pairs=[dataclasses.replace(p, ratio_resid=p.ratio_resid[:1])
                                                for p in d.pairs]) for a, d in res.held_out_designs.items()}
    out = compute_pangeo_power(designs, post_periods=[4])
    expected, _ = _expected_ratio_se(_pairs(types.SimpleNamespace(held_out_designs=designs)), 4)
    assert out.program.points[0].ratio_se == pytest.approx(expected, rel=1e-10)


def test_zero_ratio_residuals_give_a_zero_minimum_detectable_return():
    res = _fit()
    designs = {a: dataclasses.replace(d, pairs=[dataclasses.replace(p, ratio_resid=np.zeros(p.ratio_resid.size))
                                                for p in d.pairs]) for a, d in res.held_out_designs.items()}
    out = compute_pangeo_power(designs, budget=_BUDGET)
    assert out.ratio_serial_correlation == 0.0
    for _, curve in _curves(out):
        for pt in curve.points:
            assert pt.ratio_se == 0.0 and pt.mde_iroas == 0.0
            assert pt.se > 0.0


def test_an_arm_with_no_pairs_has_no_ratio_noise():
    res = _fit()
    designs = dict(res.held_out_designs)
    designs["empty"] = types.SimpleNamespace(pairs=[])
    out = compute_pangeo_power(designs, budget=_BUDGET)
    assert all(math.isnan(pt.ratio_se) and math.isnan(pt.ratio_mde_absolute) for pt in out.arms["empty"].points)
    assert np.isfinite(out.program.points[0].ratio_se)


def test_a_panel_too_short_to_hold_out_uses_the_full_pre_window():
    """Without a blank window E and B are the whole pre-period, and the ratio's residual is the centred gap."""
    rng = np.random.default_rng(0)
    T0 = 3
    Y = rng.normal(size=(2, T0)) + np.array([[10.0], [7.0]])
    e_idx, b_idx, holdout = _windows(T0, 0.7)
    assert not holdout
    p = _build_pair({"side_a": [0], "side_b": [1]}, Y, ["a", "b"], T0, e_idx=e_idx, b_idx=b_idx)
    gap = Y[0] - Y[1]
    np.testing.assert_allclose(p.ratio_resid, gap - gap.mean(), atol=1e-12)


# --- failure ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("iroas", [0.0, -1.0, math.inf, math.nan])
def test_the_budget_for_a_return_still_refuses_a_bad_return(iroas):
    with pytest.raises(MlsynthConfigError, match="iroas must be finite and positive"):
        _fit(budget=None).power.budget_for_iroas(iroas, 4)


@pytest.mark.parametrize("budget", [0.0, -1.0, math.inf, math.nan])
def test_the_ratios_return_still_refuses_a_bad_budget(budget):
    with pytest.raises(MlsynthConfigError, match="budget must be finite and positive"):
        power_with_budget(_fit(budget=None).power, budget)


# --- properties ------------------------------------------------------------------------------------------------------

def _random_designs(seed, n_pairs, T0, n_b):
    rng = np.random.default_rng(seed)
    pairs = []
    for k in range(n_pairs):
        yt = rng.normal(100.0, 5.0, T0).cumsum() / 10.0
        yc = yt + rng.normal(0.0, 1.0 + k, T0)
        pairs.append(SupergeoPair(
            treatment=[f"t{k}"], control=[f"c{k}"], gap_variance=1.0, parallelism_r2=0.5,
            treatment_mean=yt, control_mean=yc,
            holdout_resid=rng.normal(0.0, 2.0, n_b), ratio_resid=rng.normal(0.0, 1.0 + k, n_b)))
    half = max(1, n_pairs // 2)
    return {"A": types.SimpleNamespace(pairs=pairs[:half]), "B": types.SimpleNamespace(pairs=pairs[half:])}


# Up to 16 pairs, so the program and the arms reach the counts where the sign-flip test can reject (6 or more at
# alpha 0.05); below them every MDE is infinite and a comparison of two MDEs compares infinity with infinity.
_DESIGNS = dict(seed=st.integers(0, 10_000), n_pairs=st.integers(2, 16), T0=st.integers(6, 40),
                n_b=st.integers(2, 12), X=st.integers(1, 26))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**_DESIGNS, other=st.integers(0, 10_000))
def test_property_the_ratios_noise_reads_only_the_ratios_residuals(seed, n_pairs, T0, n_b, X, other):
    designs = _random_designs(seed, n_pairs, T0, n_b)
    rng = np.random.default_rng(other)
    swapped = {a: types.SimpleNamespace(pairs=[dataclasses.replace(p, holdout_resid=rng.normal(0.0, 9.0, n_b))
                                               for p in d.pairs]) for a, d in designs.items()}
    a = compute_pangeo_power(designs, post_periods=[X], budget=_BUDGET)
    b = compute_pangeo_power(swapped, post_periods=[X], budget=_BUDGET)
    assert b.ratio_serial_correlation == a.ratio_serial_correlation
    for (_, ca), (_, cb) in zip(_curves(a), _curves(b)):
        assert cb.points[0].ratio_se == ca.points[0].ratio_se
        assert cb.points[0].mde_iroas == ca.points[0].mde_iroas
    expected, rho = _expected_ratio_se([p for d in designs.values() for p in d.pairs], X)
    assert a.ratio_serial_correlation == pytest.approx(rho, rel=1e-9, abs=1e-12)
    assert a.program.points[0].ratio_se == pytest.approx(expected, rel=1e-9)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**_DESIGNS, scale=st.floats(min_value=1e-3, max_value=1e3))
def test_property_the_return_scales_with_the_ratios_residuals_and_equals_the_atts_when_they_agree(
        seed, n_pairs, T0, n_b, X, scale):
    designs = _random_designs(seed, n_pairs, T0, n_b)
    scaled = {a: types.SimpleNamespace(pairs=[dataclasses.replace(p, ratio_resid=p.ratio_resid * scale)
                                              for p in d.pairs]) for a, d in designs.items()}
    same = {a: types.SimpleNamespace(pairs=[dataclasses.replace(p, ratio_resid=p.holdout_resid.copy())
                                            for p in d.pairs]) for a, d in designs.items()}
    a = compute_pangeo_power(designs, post_periods=[X], budget=_BUDGET)
    s = compute_pangeo_power(scaled, post_periods=[X], budget=_BUDGET)
    e = compute_pangeo_power(same, post_periods=[X], budget=_BUDGET)
    assert math.isfinite(a.program.points[0].mde_iroas) is (n_pairs >= 6)
    for (_, ca), (_, cs), (_, ce) in zip(_curves(a), _curves(s), _curves(e)):
        assert cs.points[0].mde_iroas == pytest.approx(scale * ca.points[0].mde_iroas, rel=1e-9)
        assert ce.points[0].ratio_se == ce.points[0].se
        assert ce.points[0].mde_iroas == pytest.approx(
            ce.points[0].mde_absolute * X / (_BUDGET * ce.spend_per_budget), rel=1e-12)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), T0=st.integers(4, 60), frac=st.floats(min_value=0.2, max_value=0.9),
       augment=st.booleans(), trend=st.booleans(), level=st.floats(min_value=-1e6, max_value=1e6))
def test_property_the_ratio_residual_is_plain_did_whatever_the_att_model(seed, T0, frac, augment, trend, level):
    rng = np.random.default_rng(seed)
    Y = level + rng.normal(0.0, 1.0, (4, T0)).cumsum(axis=1)
    e_idx, b_idx, _ = _windows(T0, frac)
    p = _build_pair({"side_a": [0, 1], "side_b": [2, 3]}, Y, list("abcd"), T0, e_idx=e_idx, b_idx=b_idx,
                    att_augment=augment, att_trend=trend)
    gap = Y[:2].mean(axis=0) - Y[2:].mean(axis=0)
    np.testing.assert_allclose(p.ratio_resid, gap[b_idx] - gap[e_idx].mean(),
                               atol=1e-9 * (1.0 + abs(level)))
