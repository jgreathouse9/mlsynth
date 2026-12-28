"""PANGEO's minimum detectable return on ad spend from a budget (PANGEO_ROADMAP.md, phase 5).

The reported return is ``sum_k w_k dY_k / sum_k w_k dS_k`` (``effects._ratio_inference``): each pair's outcome and
spend contrasts are weighted means over its halves' markets, and ``w_k`` is the pair's share of the level's weight.
A fixed budget ``B``, spent over ``X`` post periods on the treated markets in proportion to their aggregation weight
(equally without ``weight_col``), makes the denominator a constant of the frozen design,

    C = B g / X,   g = sum_k w_k (sum_{m in T_k} omega_m^2 / sum_{m in T_k} omega_m) / sum_{m in T} omega_m,

with ``T`` every treated market of the program, so each arm is charged its share of the one budget. A common return
``theta`` moves every pair's outcome contrast by ``theta`` times its spend contrast, so the estimate's error is the
numerator's noise over ``C``, and the minimum detectable return is the numerator's minimum detectable effect over
``C`` (``MDEPoint.ratio_mde_absolute``, from plain difference-in-differences residuals; see
``test_pangeo_iroas_ratio_noise.py``). ``g`` is ``spend_per_budget`` on each curve.
"""
from __future__ import annotations

import functools
import math
import types
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import effects, make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.power import compute_pangeo_power, power_with_budget

_BUDGET = 25_000.0


def _cfg(**kw):
    df = make_seasonal_sales_panel(units_per_arm=6, arms=("A", "B"), T=60, seed=0, covariates=True)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2,
               display_graphs=False, weight_col="population")
    cfg.update(kw)
    return cfg


@functools.lru_cache(maxsize=None)
def _fit(weighted: bool = True, budget: float | None = None, Q: int = 2, units_per_arm: int = 26):
    # 26 markets per arm give 7 pairs per arm and 14 in the program at Q = 2. With 5 pairs or fewer the sign-flip
    # test cannot reject at alpha 0.05 and every MDE is infinite, so an equality between two MDEs would compare
    # infinity with infinity.
    df = make_seasonal_sales_panel(units_per_arm=units_per_arm, arms=("A", "B"), T=60, seed=0, covariates=True)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=Q,
               display_graphs=False)
    if weighted:
        cfg["weight_col"] = "population"
    if budget is not None:
        cfg["power_budget"] = budget
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = PANGEO(cfg).fit()
    # The pipeline's unit weight is the mean of the weight column over the unit's rows (setup.py).
    pop = df.groupby("unit")["population"].mean().to_dict()
    return res, pop


def _pairs(res):
    """The pairs of the design ``res.power`` describes, the one judged on held-out weeks."""
    return [p for d in res.held_out_designs.values() for p in d.pairs]


def _expected_g(all_pairs, level_pairs, w):
    """The documented spend per unit of budget: the level's weighted mean of each pair's treated-half share, over
    the program's total treated weight."""
    omega_t = sum(w[u] for p in all_pairs for u in p.treatment)
    pw = np.array([sum(w[u] for u in p.treatment + p.control) for p in level_pairs], dtype=float)
    pw = pw / pw.sum()
    share = np.array([sum(w[u] ** 2 for u in p.treatment) / sum(w[u] for u in p.treatment)
                      for p in level_pairs])
    return float(pw @ share) / omega_t


def _reported_denominator(res, w, budget, X, weighted=True):
    """``sum_k w_k dS_k`` at every level, computed by the effects' own code on a spend panel in which ``budget`` is
    spread over ``X`` post periods on the treated markets in proportion to ``w``."""
    names = sorted({u for p in _pairs(res) for u in p.treatment + p.control})
    pos = {u: i for i, u in enumerate(names)}
    weights = np.array([w[u] for u in names], dtype=float) if weighted else None
    treated = [u for p in _pairs(res) for u in p.treatment]
    omega_t = sum(w[u] for u in treated)
    S_pre = np.zeros((len(names), 5))
    S_post = np.zeros((len(names), X))
    for u in treated:
        S_post[pos[u]] = budget / X * w[u] / omega_t
    out, all_dS, all_w = {}, [], []
    for arm, design in res.held_out_designs.items():
        dS = effects._spend_contrasts(design, pos, S_pre, S_post, weights)
        recs = effects._pair_records(design, pos, np.zeros((len(names), X)), weights)
        pw = np.array([r["weight"] for r in recs])
        out[arm] = float((pw / pw.sum()) @ dS)
        all_dS.append(dS)
        all_w.append(pw)
    dS, pw = np.concatenate(all_dS), np.concatenate(all_w)
    out["program"] = float((pw / pw.sum()) @ dS)
    return out


def _curves(power):
    return [("program", power.program)] + list(power.arms.items())


# --- smoke -----------------------------------------------------------------------------------------------------------

def test_smoke_a_fit_with_a_budget_reports_a_finite_minimum_detectable_return():
    res, _ = _fit(budget=_BUDGET)
    assert res.power.budget == _BUDGET
    for _, curve in _curves(res.power):
        assert all(np.isfinite(pt.mde_iroas) and pt.mde_iroas > 0 for pt in curve.points)


# --- unit: the denominator is the reported return's ----------------------------------------------------------------

def test_unweighted_spend_per_budget_is_one_over_the_treated_count():
    """Equal spend per treated market makes every pair's spend contrast the same, at every level."""
    res, _ = _fit(weighted=False)
    n_t = sum(len(p.treatment) for p in _pairs(res))
    for _, curve in _curves(res.power):
        assert curve.spend_per_budget == pytest.approx(1.0 / n_t, rel=1e-12)


def test_weighted_spend_per_budget_is_the_documented_formula():
    res, pop = _fit()
    all_pairs = _pairs(res)
    assert res.power.program.spend_per_budget == pytest.approx(_expected_g(all_pairs, all_pairs, pop), rel=1e-12)
    for arm, design in res.held_out_designs.items():
        assert res.power.arms[arm].spend_per_budget == pytest.approx(
            _expected_g(all_pairs, design.pairs, pop), rel=1e-12)


@pytest.mark.parametrize("weighted", [True, False])
def test_the_denominator_is_the_effects_spend_contrast(weighted):
    res, pop = _fit(weighted=weighted)
    w = pop if weighted else {u: 1.0 for u in pop}
    for X in (2, 7):
        C = _reported_denominator(res, w, _BUDGET, X, weighted=weighted)
        assert res.power.program.spend_per_budget * _BUDGET / X == pytest.approx(C["program"], rel=1e-10)
        for arm in res.held_out_designs:
            assert res.power.arms[arm].spend_per_budget * _BUDGET / X == pytest.approx(C[arm], rel=1e-10)


def test_the_fixture_tells_the_program_total_from_an_arms_total():
    """Each arm's spend per unit of budget is over the program's treated weight, not its own: here they differ."""
    res, pop = _fit()
    for arm, design in res.held_out_designs.items():
        own = sum(pop[u] for p in design.pairs for u in p.treatment)
        prog = sum(pop[u] for p in _pairs(res) for u in p.treatment)
        assert abs(own - prog) > 1e-6 * prog


def test_the_fixture_tells_weighted_from_equal_allocation():
    res, pop = _fit()
    n_t = sum(len(p.treatment) for p in _pairs(res))
    assert abs(res.power.program.spend_per_budget - 1.0 / n_t) > 1e-6 / n_t


def test_the_minimum_detectable_return_is_the_numerators_mde_over_the_denominator():
    res, _ = _fit(budget=_BUDGET)
    for _, curve in _curves(res.power):
        for pt in curve.points:
            C = _BUDGET * curve.spend_per_budget / pt.post_periods
            assert pt.mde_iroas == pytest.approx(pt.ratio_mde_absolute / C, rel=1e-12)


def test_the_budget_for_a_return_inverts_the_minimum_detectable_return():
    res, _ = _fit(budget=_BUDGET)
    for level, curve in _curves(res.power):
        for pt in curve.points:
            assert res.power.budget_for_iroas(pt.mde_iroas, pt.post_periods, level=level) == pytest.approx(
                _BUDGET, rel=1e-12)


def test_the_estimator_passes_the_budget_and_the_weights():
    res, pop = _fit(budget=_BUDGET)
    direct = compute_pangeo_power(res.held_out_designs, unit_weights=pop, budget=_BUDGET)
    for (_, a), (_, b) in zip(_curves(direct), _curves(res.power)):
        assert a.spend_per_budget == pytest.approx(b.spend_per_budget, rel=1e-12)
        for pa, pb in zip(a.points, b.points):
            assert pa.mde_iroas == pytest.approx(pb.mde_iroas, rel=1e-12)


def test_power_with_budget_matches_compute_with_budget():
    res, pop = _fit()
    a = power_with_budget(res.power, _BUDGET)
    b = compute_pangeo_power(res.held_out_designs, unit_weights=pop, budget=_BUDGET)
    assert a.budget == b.budget == _BUDGET
    for (_, ca), (_, cb) in zip(_curves(a), _curves(b)):
        for pa, pb in zip(ca.points, cb.points):
            assert pa.mde_iroas == pytest.approx(pb.mde_iroas, rel=1e-12)


def test_the_budget_leaves_the_att_power_unchanged():
    res, _ = _fit()
    with_b, _ = _fit(budget=_BUDGET)
    for (_, a), (_, b) in zip(_curves(res.power), _curves(with_b.power)):
        assert [p.mde_absolute for p in a.points] == [p.mde_absolute for p in b.points]
        assert [p.se for p in a.points] == [p.se for p in b.points]


def test_summary_carries_the_return_with_a_budget():
    res, _ = _fit(budget=_BUDGET)
    s = res.power.summary()
    assert list(s["program_mde_iroas"]) == [pt.mde_iroas for pt in res.power.program.points]
    for arm, curve in res.power.arms.items():
        assert list(s[f"arm_{arm}_mde_iroas"]) == [pt.mde_iroas for pt in curve.points]


# --- edge ------------------------------------------------------------------------------------------------------------

def test_without_a_budget_the_return_is_not_reported():
    res, _ = _fit()
    assert res.power.budget is None
    for _, curve in _curves(res.power):
        assert all(math.isnan(pt.mde_iroas) for pt in curve.points)
    assert not any(c.endswith("_mde_iroas") for c in res.power.summary().columns)


def test_without_a_budget_the_budget_for_a_return_is_still_reported():
    res, _ = _fit()
    pt = res.power.program.points[3]
    expected = pt.ratio_mde_absolute * pt.post_periods / (0.5 * res.power.program.spend_per_budget)
    assert res.power.budget_for_iroas(0.5, pt.post_periods) == pytest.approx(expected, rel=1e-12)


def test_a_horizon_not_evaluated_has_no_budget():
    res, _ = _fit()
    assert math.isnan(res.power.budget_for_iroas(1.0, 999))


def test_an_arm_with_no_pairs_has_no_spend_per_budget():
    res, pop = _fit()
    designs = dict(res.held_out_designs)
    designs["empty"] = types.SimpleNamespace(pairs=[])
    out = compute_pangeo_power(designs, unit_weights=pop, budget=_BUDGET)
    assert math.isnan(out.arms["empty"].spend_per_budget)
    assert all(math.isnan(pt.mde_iroas) for pt in out.arms["empty"].points)
    assert math.isnan(out.budget_for_iroas(1.0, out.post_periods[0], level="empty"))
    assert np.isfinite(out.program.spend_per_budget)


def test_one_pair_per_arm():
    res, pop = _fit(Q=1, units_per_arm=2)
    for arm, design in res.held_out_designs.items():
        assert len(design.pairs) == 1
        assert res.power.arms[arm].spend_per_budget == pytest.approx(
            _expected_g(_pairs(res), design.pairs, pop), rel=1e-12)


# --- failure ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("budget", [0.0, -1.0, math.inf, math.nan])
def test_a_budget_that_is_not_positive_and_finite_is_refused(budget):
    res, pop = _fit()
    with pytest.raises(MlsynthConfigError, match="budget must be finite and positive"):
        compute_pangeo_power(res.held_out_designs, unit_weights=pop, budget=budget)
    with pytest.raises(MlsynthConfigError, match="budget must be finite and positive"):
        power_with_budget(res.power, budget)


@pytest.mark.parametrize("iroas", [0.0, -2.0, math.inf, math.nan])
def test_a_return_that_is_not_positive_and_finite_is_refused(iroas):
    res, _ = _fit()
    with pytest.raises(MlsynthConfigError, match="iroas must be finite and positive"):
        res.power.budget_for_iroas(iroas, res.power.post_periods[0])


@pytest.mark.parametrize("budget", [0.0, -5.0, math.inf])
def test_the_config_refuses_a_budget_that_is_not_positive_and_finite(budget):
    with pytest.raises(MlsynthConfigError, match="power_budget"):
        PANGEO(_cfg(power_budget=budget))


def test_the_config_refuses_a_budget_without_the_power_analysis():
    with pytest.raises(MlsynthConfigError, match="power_budget needs compute_power"):
        PANGEO(_cfg(power_budget=_BUDGET, compute_power=False))


# --- properties ------------------------------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(budget=st.floats(min_value=1e-3, max_value=1e9), iroas=st.floats(min_value=1e-3, max_value=1e3))
def test_property_the_return_scales_as_one_over_the_budget_and_inverts(budget, iroas):
    res, _ = _fit()
    out = power_with_budget(res.power, budget)
    for level, curve in _curves(out):
        for pt in curve.points:
            assert pt.mde_iroas * budget == pytest.approx(
                pt.ratio_mde_absolute * pt.post_periods / curve.spend_per_budget, rel=1e-9)
            assert out.budget_for_iroas(pt.mde_iroas, pt.post_periods, level=level) == pytest.approx(
                budget, rel=1e-9)
            assert out.budget_for_iroas(iroas, pt.post_periods, level=level) * iroas == pytest.approx(
                pt.ratio_mde_absolute * pt.post_periods / curve.spend_per_budget, rel=1e-9)


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), budget=st.floats(min_value=1.0, max_value=1e8), X=st.integers(1, 26))
def test_property_the_denominator_is_the_effects_spend_contrast_for_any_weights(seed, budget, X):
    res, pop = _fit()
    rng = np.random.default_rng(seed)
    w = {u: float(rng.lognormal(0.0, 1.5)) for u in pop}
    out = compute_pangeo_power(res.held_out_designs, unit_weights=w)
    C = _reported_denominator(res, w, budget, X)
    for level, curve in _curves(out):
        assert curve.spend_per_budget * budget / X == pytest.approx(C[level], rel=1e-9)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(scale=st.floats(min_value=1e-6, max_value=1e6), seed=st.integers(0, 10_000))
def test_property_spend_per_budget_is_invariant_to_rescaling_the_weights(scale, seed):
    res, pop = _fit()
    rng = np.random.default_rng(seed)
    w = {u: float(rng.uniform(0.1, 10.0)) for u in pop}
    a = compute_pangeo_power(res.held_out_designs, unit_weights=w)
    b = compute_pangeo_power(res.held_out_designs, unit_weights={u: v * scale for u, v in w.items()})
    for (_, ca), (_, cb) in zip(_curves(a), _curves(b)):
        assert cb.spend_per_budget == pytest.approx(ca.spend_per_budget, rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(c=st.floats(min_value=1e-6, max_value=1e6))
def test_property_constant_weights_are_equal_allocation(c):
    res, pop = _fit()
    n_t = sum(len(p.treatment) for p in _pairs(res))
    out = compute_pangeo_power(res.held_out_designs, unit_weights={u: c for u in pop})
    for _, curve in _curves(out):
        assert curve.spend_per_budget == pytest.approx(1.0 / n_t, rel=1e-9)
