"""PANGEO's power analysis weights pairs as the ATT does.

The program and arm effects (``effects._pair_records``) weight each supergeo pair by the total ``weight_col`` value
of its markets, both halves, or by its market count without one (docs/pangeo.rst, "Power and the minimum detectable
effect": ``w_p = sum_{i in G_p} omega_i / sum_q sum_{i in G_q} omega_i``), a weight fixed before the pair's coin.
The power analysis has to weight the same way, or its MDE is the MDE of a different estimator from the one reported.
"""
from __future__ import annotations

import functools
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthDataError
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.power import _variance_inflation, compute_pangeo_power


@functools.lru_cache(maxsize=None)
def _fit(weighted: bool = True, Q: int = 2, units_per_arm: int = 6):
    df = make_seasonal_sales_panel(units_per_arm=units_per_arm, arms=("A", "B"), T=60, seed=0, covariates=True)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=Q,
               display_graphs=False)
    if weighted:
        cfg["weight_col"] = "population"
    # The pipeline's unit weight is the mean of the weight column over the unit's rows (setup.py); the mean of a
    # constant column can differ from its value in the last bit, so the expected weights are formed the same way.
    pop = df.groupby("unit")["population"].mean().to_dict()
    return PANGEO(cfg).fit(), pop


def _pairs(res):
    """The pairs the power analysis reads: those of the design that was judged on the held-out periods."""
    return [p for d in res.held_out_designs.values() for p in d.pairs]


def _expected_se(pairs, pop, rho, X):
    """The documented program variance, sum_p w_p^2 sigma_p^2 [f(X, rho) + f(T0, rho)], with population w_p over
    each pair's markets."""
    w = np.array([sum(pop[u] for u in p.treatment + p.control) for p in pairs], dtype=float)
    w = w / w.sum()
    var = 0.0
    for wp, p in zip(w, pairs):
        r = np.asarray(p.holdout_resid, dtype=float)
        sigma2 = float(r @ r) / max(r.size - 1, 1)
        T0 = int(np.asarray(p.treatment_mean).size)
        var += wp ** 2 * sigma2 * (_variance_inflation(X, rho) + _variance_inflation(T0, rho))
    return math.sqrt(var)


# --- smoke -----------------------------------------------------------------------------------------------------------

def test_smoke_a_population_weighted_fit_reports_finite_power():
    # 7 pairs per arm, 14 in the program: with 5 or fewer the sign-flip test cannot reject at alpha 0.05 and the MDE
    # is infinite.
    res, _ = _fit(units_per_arm=26)
    pts = res.power.program.points
    assert pts and all(np.isfinite(pt.mde_absolute) and pt.mde_absolute > 0 for pt in pts)


# --- unit: the weights are the ATT's ---------------------------------------------------------------------------------

def test_the_program_se_is_the_documented_population_weighted_variance():
    res, pop = _fit()
    rho = res.power.serial_correlation
    for pt in res.power.program.points:
        assert pt.se == pytest.approx(_expected_se(_pairs(res), pop, rho, pt.post_periods), rel=1e-12)


def test_each_arm_se_is_its_own_population_weighted_variance():
    res, pop = _fit()
    rho = res.power.serial_correlation
    for arm, design in res.held_out_designs.items():
        for pt in res.power.arms[arm].points:
            assert pt.se == pytest.approx(_expected_se(design.pairs, pop, rho, pt.post_periods), rel=1e-12)


def test_the_fixture_has_power_to_tell_the_two_weightings_apart():
    """Count weights and population weights give different SEs here, so the tests above can fail."""
    res, pop = _fit()
    pairs = _pairs(res)
    counts = {u: 1.0 for p in pairs for u in p.treatment + p.control}
    rho = res.power.serial_correlation
    X = res.power.program.points[0].post_periods
    assert abs(_expected_se(pairs, pop, rho, X) - _expected_se(pairs, counts, rho, X)) > 1e-6


def test_the_pipeline_passes_the_weight_column():
    res, pop = _fit()
    direct = compute_pangeo_power(res.held_out_designs, unit_weights=pop)
    for a, b in zip(direct.program.points, res.power.program.points):
        assert a.se == pytest.approx(b.se, rel=1e-12)


def test_without_a_weight_column_pairs_are_weighted_by_their_market_count():
    res, _ = _fit(weighted=False)
    counts = {u: 1.0 for p in _pairs(res) for u in p.treatment + p.control}
    rho = res.power.serial_correlation
    for pt in res.power.program.points:
        assert pt.se == pytest.approx(_expected_se(_pairs(res), counts, rho, pt.post_periods), rel=1e-12)


def test_n_treated_stays_the_count_of_treated_units():
    res, _ = _fit()
    assert res.power.program.n_treated == sum(len(p.treatment) for p in _pairs(res))


def test_a_dominant_pair_carries_the_program_se():
    res, pop = _fit()
    pairs = _pairs(res)
    big = pairs[0]
    heavy = {u: (v * 1e12 if u in big.treatment + big.control else v) for u, v in pop.items()}
    out = compute_pangeo_power(res.held_out_designs, unit_weights=heavy)
    rho = out.serial_correlation
    for pt in out.program.points:
        assert pt.se == pytest.approx(_expected_se([big], heavy, rho, pt.post_periods), rel=1e-6)


# --- property: scale and constant weights ----------------------------------------------------------------------------

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(scale=st.floats(min_value=1e-6, max_value=1e6), seed=st.integers(0, 10_000))
def test_property_power_is_invariant_to_rescaling_the_weights(scale, seed):
    res, pop = _fit()
    rng = np.random.default_rng(seed)
    w = {u: float(rng.uniform(0.1, 10.0)) for u in pop}
    a = compute_pangeo_power(res.held_out_designs, unit_weights=w)
    b = compute_pangeo_power(res.held_out_designs, unit_weights={u: v * scale for u, v in w.items()})
    for pa, pb in zip(a.program.points, b.program.points):
        assert pb.se == pytest.approx(pa.se, rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(c=st.floats(min_value=1e-6, max_value=1e6))
def test_property_constant_weights_are_the_unweighted_power(c):
    res, pop = _fit()
    a = compute_pangeo_power(res.held_out_designs)
    b = compute_pangeo_power(res.held_out_designs, unit_weights={u: c for u in pop})
    for pa, pb in zip(a.program.points, b.program.points):
        assert pb.se == pytest.approx(pa.se, rel=1e-9)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000))
def test_property_the_se_is_the_documented_variance_for_any_positive_weights(seed):
    res, pop = _fit()
    rng = np.random.default_rng(seed)
    w = {u: float(rng.lognormal(0.0, 2.0)) for u in pop}
    out = compute_pangeo_power(res.held_out_designs, unit_weights=w)
    for pt in out.program.points:
        assert pt.se == pytest.approx(_expected_se(_pairs(res), w, out.serial_correlation, pt.post_periods),
                                      rel=1e-9)


# --- edge ------------------------------------------------------------------------------------------------------------

def test_pairs_q1_with_weights():
    res, pop = _fit(Q=1)
    rho = res.power.serial_correlation
    for pt in res.power.program.points:
        assert pt.se == pytest.approx(_expected_se(_pairs(res), pop, rho, pt.post_periods), rel=1e-12)


def test_an_arm_of_one_pair_has_that_pairs_se():
    res, pop = _fit(Q=1, units_per_arm=2)
    for arm, design in res.held_out_designs.items():
        assert len(design.pairs) == 1
        for pt in res.power.arms[arm].points:
            assert pt.se == pytest.approx(
                _expected_se(design.pairs, pop, res.power.serial_correlation, pt.post_periods), rel=1e-12)


# --- failure ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("half", ["treatment", "control"])
def test_a_unit_without_a_weight_is_refused_by_name(half):
    res, pop = _fit()
    missing = getattr(_pairs(res)[0], half)[0]
    w = {u: v for u, v in pop.items() if u != missing}
    with pytest.raises(MlsynthDataError, match=str(missing)):
        compute_pangeo_power(res.held_out_designs, unit_weights=w)


@pytest.mark.parametrize("half", ["treatment", "control"])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_a_non_positive_or_non_finite_weight_is_refused(bad, half):
    res, pop = _fit()
    u0 = getattr(_pairs(res)[0], half)[0]
    w = dict(pop)
    w[u0] = bad
    with pytest.raises(MlsynthDataError, match="weight") as err:
        compute_pangeo_power(res.held_out_designs, unit_weights=w)
    # The refusal is the market's own: a later check on the pair's total also says "weight", and names no market.
    assert f"unit {u0!r} has aggregation weight" in str(err.value)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data(),
       bad=st.one_of(st.just(0.0), st.just(float("nan")), st.just(float("inf")), st.just(float("-inf")),
                     st.floats(max_value=0.0, allow_nan=False, allow_infinity=False)))
def test_a_bad_weight_on_any_market_is_refused_by_that_markets_name(data, bad):
    # Over every market of every pair, in either half, and every weight that is not finite and positive: the
    # error names that market. An infinite weight passes a bare ``v > 0`` test, and the pair's total is then
    # refused further on without saying which market it came from.
    res, pop = _fit()
    pair = data.draw(st.sampled_from(_pairs(res)))
    unit = data.draw(st.sampled_from(list(pair.treatment) + list(pair.control)))
    w = dict(pop)
    w[unit] = bad
    with pytest.raises(MlsynthDataError) as err:
        compute_pangeo_power(res.held_out_designs, unit_weights=w)
    assert f"unit {unit!r} has aggregation weight" in str(err.value)
