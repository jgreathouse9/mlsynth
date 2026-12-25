"""PANGEO's minimum detectable effect is that of the sign-flip test it reports, at any number of pairs.

The power analysis stated the MDE as (z_{1-alpha/2} + z_power) standard errors: the effect a z test with a known
variance detects. After the experiment PANGEO reports the sign-flip test of no effect and the interval from inverting
it (``effects._randomization_inference``). With K pairs and every coin pattern enumerated, that test's p-value is at
least 2 / 2^K: the observed assignment and its mirror always count. So (``power._flip_regime``):

- alpha 2^K < 2 ("undetectable"): the test never rejects; no effect is detectable and the MDE is infinite.
- 2 <= alpha 2^K < 4 ("same_sign"): it rejects exactly when every pair's contrast has one sign, so on independent
  Gaussian contrasts with standard deviations sd_k its power at tau is prod Phi(tau / sd_k) + prod Phi(-tau / sd_k).
- otherwise ("t"): t_{K-1, 1-alpha/2} + t_{K-1, power} standard errors.

The third is an approximation, measured within 5% of the test's multiplier from K = 7 on Gaussian contrasts and on
held-out windows of a real design (benchmarks/studies/supergeo/power_flip.py; PANGEO_ROADMAP.md, phase 5). The two
closed forms are exact; here each is checked against the library's own test on simulated contrasts.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy.stats import norm, t as tdist

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import effects as ef
from mlsynth.utils.pangeo_helpers import power as pw
from mlsynth.utils.pangeo_helpers.pipeline import _mean_program_mde, _select_q


def _normal(alpha=0.05, power=0.8):
    return float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power))


def _t(K, alpha=0.05, power=0.8):
    return float(tdist.ppf(1.0 - alpha / 2.0, K - 1) + tdist.ppf(power, K - 1))


def _rejects(d, wn, alpha, rng):
    """The library's test of no effect on contrasts d: 0 outside the interval from inverting the sign-flip test."""
    signs, _ = ef._patterns_with_identity(d.size, rng=rng)
    lo, hi = ef._inverted_interval(np.asarray(d, float), np.asarray(wn, float), signs, alpha)
    return not (lo <= 0.0 <= hi)


def _simulated_power(tau, sd, alpha, *, draws, seed, weights=None):
    """Share of Gaussian draws d_k = tau + N(0, sd_k^2) on which the library's test rejects."""
    rng = np.random.default_rng(seed)
    sd = np.asarray(sd, float)
    wn = np.full(sd.size, 1.0 / sd.size) if weights is None else np.asarray(weights, float) / np.sum(weights)
    signs, _ = ef._patterns_with_identity(sd.size, rng=rng)
    hits = 0
    for _ in range(draws):
        d = tau + rng.normal(size=sd.size) * sd
        lo, hi = ef._inverted_interval(d, wn, signs, alpha)
        hits += not (lo <= 0.0 <= hi)
    return hits / draws


def _design(sds, *, ratio_scale=None, arms=1, T0=20, B=12, seed=0, sizes=None):
    """Arm designs whose pairs' held-out residuals have sample standard deviation sds[k] exactly (and the ratio's
    sds[k] * ratio_scale[k]), split evenly over ``arms`` arms; the attributes compute_pangeo_power reads."""
    rng = np.random.default_rng(seed)
    ratio_scale = np.ones(len(sds)) if ratio_scale is None else np.asarray(ratio_scale, float)
    designs = {}
    for k, s in enumerate(sds):
        n = 1 if sizes is None else sizes[k]
        r = rng.normal(size=B)
        r = (r - r.mean()) / r.std(ddof=1)
        pair = types.SimpleNamespace(
            treatment=[f"t{k}_{i}" for i in range(n)], control=[f"c{k}_{i}" for i in range(n)],
            treatment_mean=np.full(T0, 10.0 + k), control_mean=np.full(T0, 9.0 + k),
            holdout_resid=s * r, ratio_resid=s * ratio_scale[k] * r)
        designs.setdefault(f"arm{k % arms}", types.SimpleNamespace(pairs=[])).pairs.append(pair)
    return designs


# --- which test the MDE is the MDE of -------------------------------------------------------------------------------


@pytest.mark.parametrize("K, alpha, regime", [
    (1, 0.05, "undetectable"), (5, 0.05, "undetectable"), (6, 0.05, "same_sign"), (7, 0.05, "t"),
    (5, 0.0625, "same_sign"),          # alpha 2^K = 2: the floor 2 / 2^K equals alpha, and p <= alpha rejects
    (6, 0.0625, "t"),                  # alpha 2^K = 4
    (4, 0.1, "undetectable"), (5, 0.1, "same_sign"), (7, 0.01, "undetectable"), (8, 0.01, "same_sign"),
    (14, 1.2e-4, "undetectable"), (14, 1.5e-4, "same_sign"), (14, 2.5e-4, "t"),   # the last K enumerated
    # past it the library tests on the observed assignment and 19,999 drawn patterns, so its p-value is at least
    # 1 / 20000: below that alpha it never rejects
    (15, 1e-6, "undetectable"), (40, 4.9e-5, "undetectable"), (15, 5.1e-5, "t"), (15, 1e-4, "t"), (40, 0.05, "t"),
])
def test_the_regime_follows_the_p_value_floor(K, alpha, regime):
    assert pw._flip_regime(K, alpha) == regime


@settings(max_examples=80, deadline=None)
@given(K=st.integers(1, 9), alpha=st.floats(0.004, 0.5), seed=st.integers(0, 10_000),
       signs=st.lists(st.sampled_from([-1.0, 1.0]), min_size=9, max_size=9))
def test_the_regime_says_when_the_librarys_test_can_reject(K, alpha, seed, signs):
    """Undetectable: the library's test rejects no draw, even one whose contrasts all have one sign. Same sign: it
    rejects exactly when every contrast has one sign. The contrasts are drawn with the given signs."""
    rng = np.random.default_rng(seed)
    d = np.asarray(signs[:K]) * rng.uniform(0.1, 3.0, size=K)
    one_sign = bool(np.all(d > 0) or np.all(d < 0))
    regime = pw._flip_regime(K, alpha)
    rejects = _rejects(d, np.full(K, 1.0 / K), alpha, rng)
    if regime == "undetectable":
        assert not rejects
        assert not _rejects(np.abs(d), np.full(K, 1.0 / K), alpha, rng)
    elif regime == "same_sign":
        assert rejects == one_sign
    else:
        assert _rejects(np.abs(d), np.full(K, 1.0 / K), alpha, rng)


@settings(max_examples=25, deadline=None)
@given(K=st.integers(40, 48), alpha=st.floats(1e-6, 2e-4), seed=st.integers(0, 10_000))
def test_past_the_enumeration_limit_the_regime_says_when_the_librarys_test_can_reject(K, alpha, seed):
    """With drawn patterns the count is at least 1 of ``effects.DRAWN_SIGN_PATTERNS``. At 40 pairs or more, contrasts
    of one sign and equal size are reached by no drawn pattern but the observed assignment (a draw reaches them
    with probability 2^-(K-1), under 4e-8 over the 19,999 draws), so the library's test rejects them exactly when
    the regime is not undetectable."""
    rng = np.random.default_rng(seed)
    rejects = _rejects(np.ones(K), np.full(K, 1.0 / K), alpha, rng)
    assert rejects == (pw._flip_regime(K, alpha) != "undetectable")
    assert (pw._flip_regime(K, alpha) == "undetectable") == (np.floor(alpha * ef.DRAWN_SIGN_PATTERNS) < 1)


def test_an_undetectable_drawn_level_has_no_power_and_no_mde():
    assert pw._flip_multiplier(20, 1e-6, 0.8, np.ones(20), 1.0 / np.sqrt(20)) == math.inf
    assert pw._flip_power(1e6, 20, 1e-6, np.ones(20), 1.0 / np.sqrt(20)) == 0.0


# --- the multiplier --------------------------------------------------------------------------------------------------


def test_with_too_few_pairs_no_effect_is_detectable():
    assert pw._flip_multiplier(5, 0.05, 0.8, np.ones(5), 1.0 / np.sqrt(5)) == math.inf
    assert pw._flip_power(1e6, 5, 0.05, np.ones(5), 1.0 / np.sqrt(5)) == 0.0


def test_past_the_closed_forms_the_multiplier_is_the_t_quantiles():
    for K in (7, 12, 40):
        assert pw._flip_multiplier(K, 0.05, 0.8, np.ones(K), 1.0 / np.sqrt(K)) == pytest.approx(_t(K), rel=1e-12)


def test_the_same_sign_power_is_the_product_of_the_pairs_chances():
    sd = np.array([0.5, 1.0, 2.0, 4.0, 1.5, 3.0])
    tau = 1.3
    expected = np.prod(norm.cdf(tau / sd)) + np.prod(norm.cdf(-tau / sd))
    assert pw._same_sign_power(tau, sd) == pytest.approx(expected, rel=1e-12)
    assert pw._same_sign_power(0.0, sd) == pytest.approx(2.0 / 2 ** 6, rel=1e-12)


def test_a_pair_without_noise_counts_with_the_effects_sign():
    """sd_k = 0: the pair's contrast is tau itself, positive at any tau > 0, and zero at tau = 0, where flipping that
    pair leaves every statistic as it was and the test cannot reject."""
    sd = np.array([0.0, 1.0, 2.0, 1.0, 1.0, 1.0])
    assert pw._same_sign_power(0.7, sd) == pytest.approx(np.prod(norm.cdf(0.7 / sd[1:])), rel=1e-12)
    assert pw._same_sign_power(-0.7, sd) == pytest.approx(np.prod(norm.cdf(0.7 / sd[1:])), rel=1e-12)
    assert pw._same_sign_power(0.0, sd) == 0.0
    d = np.array([0.0, 0.3, 1.2, 0.8, 2.0, 0.5])
    assert not _rejects(d, np.full(6, 1.0 / 6), 0.05, np.random.default_rng(0))


def test_a_target_the_tests_size_already_reaches_needs_no_effect():
    """With six pairs the test rejects on 2 / 64 of the coins at no effect, so a power target at or below that is
    met at zero."""
    sd = np.array([0.5, 1.0, 1.0, 2.0, 3.0, 1.5])
    assert pw._flip_multiplier(6, 0.05, 0.02, sd, 1.0) == 0.0
    assert pw._flip_multiplier(6, 0.05, 2.0 / 64, sd, 1.0) == 0.0
    assert pw._flip_multiplier(6, 0.05, 0.04, sd, 1.0) > 0.0


@settings(max_examples=60, deadline=None)
@given(sd=st.lists(st.floats(0.05, 20.0), min_size=6, max_size=6), power=st.floats(0.1, 0.99),
       scale=st.floats(1e-3, 1e3))
def test_the_same_sign_multiplier_reaches_the_power_exactly_and_is_scale_free(sd, power, scale):
    sd = np.asarray(sd)
    se = float(np.sqrt(np.sum(sd ** 2))) / 6
    m = pw._flip_multiplier(6, 0.05, power, sd, se)
    if pw._same_sign_power(0.0, sd) >= power:
        assert m == 0.0
        return
    assert pw._same_sign_power(m * se, sd) == pytest.approx(power, abs=1e-9)
    assert pw._same_sign_power(m * se * (1 - 1e-6), sd) < power
    assert pw._flip_multiplier(6, 0.05, power, sd * scale, se * scale) == pytest.approx(m, rel=1e-7)


@settings(max_examples=60, deadline=None)
@given(K=st.integers(7, 200), alpha=st.floats(0.001, 0.5), power=st.floats(0.5, 0.99))
def test_in_the_t_regime_the_multiplier_exceeds_the_normal_one_and_falls_with_more_pairs(K, alpha, power):
    if pw._flip_regime(K, alpha) != "t":
        return
    m = pw._flip_multiplier(K, alpha, power, np.ones(K), 1.0)
    assert m > _normal(alpha, power)
    assert pw._flip_multiplier(K + 1, alpha, power, np.ones(K + 1), 1.0) < m


def test_the_same_sign_closed_form_is_the_librarys_test_on_gaussian_contrasts():
    """At the closed form's multiplier the library's own test rejects on the target share of Gaussian draws."""
    sd = np.array([0.5, 1.0, 1.0, 2.0, 3.0, 1.5])
    se = float(np.sqrt(np.sum(sd ** 2))) / 6
    m = pw._flip_multiplier(6, 0.05, 0.8, sd, se)
    assert _simulated_power(m * se, sd, 0.05, draws=4000, seed=1) == pytest.approx(0.8, abs=0.02)


@pytest.mark.parametrize("K", [8, 10])
def test_the_t_multiplier_is_near_the_librarys_test(K):
    """The t approximation: the library's test reaches 0.80 +- 0.05 power at it (power_flip.py measures the
    multiplier within 3% at K = 8 and 1% from K = 10, equal weights)."""
    se = 1.0 / np.sqrt(K)
    m = pw._flip_multiplier(K, 0.05, 0.8, np.ones(K), se)
    assert _simulated_power(m * se, np.ones(K), 0.05, draws=2000, seed=K) == pytest.approx(0.8, abs=0.05)


def test_the_power_at_the_multiplier_is_the_target_in_every_regime():
    for K, sd in ((6, np.array([1.0, 2.0, 0.5, 1.0, 3.0, 1.0])), (9, np.ones(9)), (30, np.ones(30))):
        se = float(np.sqrt(np.sum(sd ** 2))) / K
        m = pw._flip_multiplier(K, 0.05, 0.8, sd, se)
        assert pw._flip_power(m * se, K, 0.05, sd, se) == pytest.approx(0.8, abs=2e-3)
        assert pw._flip_power(0.5 * m * se, K, 0.05, sd, se) < 0.8


@settings(max_examples=40, deadline=None)
@given(K=st.integers(1, 30), tau=st.floats(0.0, 50.0), more=st.floats(0.0, 50.0))
def test_power_rises_with_the_effect(K, tau, more):
    sd = np.linspace(0.5, 2.0, K)
    se = float(np.sqrt(np.sum(sd ** 2))) / K
    p, q = pw._flip_power(tau, K, 0.05, sd, se), pw._flip_power(tau + more, K, 0.05, sd, se)
    assert 0.0 <= p <= q + 1e-12 <= 1.0 + 1e-12


# --- the power analysis ----------------------------------------------------------------------------------------------


def test_a_level_with_five_pairs_has_no_detectable_effect():
    power = pw.compute_pangeo_power(_design([1.0, 2.0, 1.5, 0.5, 1.0]), post_periods=[2, 4], budget=1e4)
    for curve in (power.program, power.arms["arm0"]):
        assert curve.power_model == "undetectable"
        for pt in curve.points:
            assert np.isfinite(pt.se) and pt.se > 0
            assert pt.multiplier == math.inf and pt.ratio_multiplier == math.inf
            assert pt.mde_absolute == math.inf and pt.mde_pct == math.inf
            assert pt.ratio_mde_absolute == math.inf and pt.mde_iroas == math.inf
        assert power.power_for_effect(1e6, 2) == 0.0


def test_six_pairs_take_the_same_sign_closed_form_at_their_own_noise():
    sds = [0.5, 1.0, 1.0, 2.0, 3.0, 1.5]
    ratio_scale = [3.0, 1.0, 1.0, 1.0, 0.2, 1.0]
    power = pw.compute_pangeo_power(_design(sds, ratio_scale=ratio_scale), post_periods=[3])
    curve = power.program
    assert curve.power_model == "same_sign"
    (pt,) = curve.points
    sd = np.asarray(pt.pair_sd)
    np.testing.assert_allclose(sd / sd[0], np.asarray(sds) / sds[0], rtol=1e-9)
    assert pt.se == pytest.approx(float(np.sqrt(np.sum(sd ** 2))) / 6, rel=1e-12)
    assert pt.multiplier == pytest.approx(pw._flip_multiplier(6, 0.05, 0.8, sd, pt.se), rel=1e-12)
    assert pt.mde_absolute == pytest.approx(pt.multiplier * pt.se, rel=1e-12)
    assert pt.ratio_mde_absolute == pytest.approx(pt.ratio_multiplier * pt.ratio_se, rel=1e-12)
    assert abs(pt.ratio_multiplier / pt.multiplier - 1.0) > 0.01      # the ratio's own noise, not the ATT's
    assert power.power_for_effect(pt.mde_pct, 3) == pytest.approx(0.8, abs=2e-3)


def test_the_ratios_closed_form_weighs_each_pair_by_its_share_of_the_spend():
    """Under a common return, pair k's outcome contrast moves by the return times its spend contrast, which under the
    planned spend is proportional to its treated half's spend share s_k (module docstring). So the numerator
    N = sum_k w_k dY_k reaches pair k as N s_k / sum_j w_j s_j, and at the reported ratio MDE the library's ratio
    test rejects on the target share of draws."""
    om_t = np.array([1.0, 2.0, 3.0, 1.0, 5.0, 2.0])
    weights = {f"t{k}_0": om_t[k] for k in range(6)} | {f"c{k}_0": 1.0 for k in range(6)}
    power = pw.compute_pangeo_power(_design([1.0, 2.0, 0.5, 1.5, 1.0, 2.5]), post_periods=[3], unit_weights=weights)
    (pt,) = power.program.points
    sd = np.asarray(pt.pair_sd)                       # ratio_scale 1: the ratio's residuals are the ATT's
    w = (om_t + 1.0) / np.sum(om_t + 1.0)
    r = om_t / (w @ om_t)
    assert pt.ratio_se == pytest.approx(pt.se, rel=1e-12)
    assert pt.ratio_multiplier == pytest.approx(pw._flip_multiplier(6, 0.05, 0.8, sd / r, pt.ratio_se), rel=1e-12)
    assert abs(pt.ratio_multiplier / pt.multiplier - 1.0) > 0.01
    rng = np.random.default_rng(3)
    signs, _ = ef._sign_patterns(6, rng=rng)
    hits = sum(ef._ratio_inference("program", pt.ratio_mde_absolute * r + sd * rng.normal(size=6), r, w, signs,
                                   0.05).p_value <= 0.05 for _ in range(4000))
    assert hits / 4000 == pytest.approx(0.8, abs=0.02)


def test_past_six_pairs_every_level_takes_the_t_quantiles():
    power = pw.compute_pangeo_power(_design(list(np.linspace(0.5, 2.0, 14)), arms=2), post_periods=[2, 6])
    assert power.program.power_model == "t" and power.arms["arm0"].power_model == "t"
    for curve, K in ((power.program, 14), (power.arms["arm0"], 7), (power.arms["arm1"], 7)):
        for pt in curve.points:
            assert pt.multiplier == pytest.approx(_t(K), rel=1e-12)
            assert pt.ratio_multiplier == pt.multiplier
            assert pt.mde_absolute == pytest.approx(pt.multiplier * pt.se, rel=1e-12)
            assert pt.ratio_mde_absolute == pytest.approx(pt.multiplier * pt.ratio_se, rel=1e-12)


@pytest.mark.parametrize("K, mde", [(5, math.inf), (6, 0.0), (8, 0.0)])
def test_a_level_without_noise_detects_any_effect_its_test_can(K, mde):
    """Held-out residuals that are all zero: no standard error, so any effect is detected where the test can reject
    at all, and none where it cannot."""
    power = pw.compute_pangeo_power(_design([0.0] * K), post_periods=[2, 4])
    for pt in power.program.points:
        assert pt.se == 0.0 and pt.ratio_se == 0.0
        assert pt.mde_absolute == mde and pt.ratio_mde_absolute == mde
        assert math.isnan(power.power_for_effect(5.0, pt.post_periods))


def test_arms_too_small_alone_can_pool_into_a_detectable_program():
    power = pw.compute_pangeo_power(_design([1.0] * 6, arms=2), post_periods=[4])
    assert [power.arms[a].power_model for a in ("arm0", "arm1")] == ["undetectable", "undetectable"]
    assert power.program.power_model == "same_sign" and np.isfinite(power.program.points[0].mde_absolute)


def test_the_normal_multiplier_stays_for_trimmed_match():
    power = pw.compute_pangeo_power(_design([1.0] * 8), post_periods=[4])
    assert power.metadata["multiplier"] == pytest.approx(_normal(), rel=1e-12)


@pytest.mark.parametrize("K", [2, 7, 25])
def test_the_t_power_curve_is_the_shifted_t(K):
    power = pw.compute_pangeo_power(_design([1.0] * K), post_periods=[4])
    pt = power.program.points[0]
    effect = 2.5 * pt.se
    pct = 100.0 * effect / power.program.baseline
    if K == 2:
        assert power.power_for_effect(pct, 4) == 0.0
        return
    q = tdist.ppf(0.975, K - 1)
    expected = tdist.cdf(2.5 - q, K - 1) + tdist.cdf(-2.5 - q, K - 1)
    assert power.power_for_effect(pct, 4) == pytest.approx(expected, rel=1e-9)


@settings(max_examples=25, deadline=None)
@given(K=st.integers(1, 20), seed=st.integers(0, 1000), alpha=st.sampled_from([0.01, 0.05, 0.1, 0.2]),
       arms=st.integers(1, 3))
def test_every_mde_is_its_levels_multiplier_times_its_standard_error(K, seed, alpha, arms):
    rng = np.random.default_rng(seed)
    designs = _design(list(rng.uniform(0.2, 3.0, size=K)), ratio_scale=list(rng.uniform(0.5, 2.0, size=K)),
                      arms=arms, seed=seed)
    power = pw.compute_pangeo_power(designs, post_periods=[2, 5], alpha=alpha)
    for curve in (power.program, *power.arms.values()):
        assert curve.power_model == pw._flip_regime(curve.n_pairs, alpha)
        for pt in curve.points:
            assert len(pt.pair_sd) == curve.n_pairs
            if curve.power_model == "undetectable":
                assert pt.mde_absolute == math.inf and pt.ratio_mde_absolute == math.inf
            else:
                assert pt.mde_absolute == pytest.approx(pt.multiplier * pt.se, rel=1e-12)
                assert pt.ratio_mde_absolute == pytest.approx(pt.ratio_multiplier * pt.ratio_se, rel=1e-12)
                assert pt.multiplier > _normal(alpha) - 1e-9 or curve.power_model == "same_sign"


@pytest.mark.parametrize("kw", [{"alpha": 0.0}, {"alpha": 1.0}, {"alpha": float("nan")}, {"power_target": 0.0},
                                {"power_target": 1.0}, {"power_target": float("inf")}])
def test_a_level_or_power_outside_zero_one_is_refused(kw):
    with pytest.raises(MlsynthConfigError, match="alpha|power_target"):
        pw.compute_pangeo_power(_design([1.0] * 8), post_periods=[4], **kw)


# --- the choice of Q -------------------------------------------------------------------------------------------------


def test_a_design_with_no_detectable_effect_scores_infinite_and_is_not_chosen():
    small = types.SimpleNamespace(power=pw.compute_pangeo_power(_design([0.1] * 4), post_periods=[2, 4]))
    big = types.SimpleNamespace(power=pw.compute_pangeo_power(_design([5.0] * 8), post_periods=[2, 4]))
    assert _mean_program_mde(small) == math.inf and np.isfinite(_mean_program_mde(big))
    sweep = [{"q": 1, "feasible": True, "n_program_pairs": 8, "mean_program_mde_pct": _mean_program_mde(big)},
             {"q": 2, "feasible": True, "n_program_pairs": 4, "mean_program_mde_pct": _mean_program_mde(small)}]
    assert _select_q(sweep, method="mde_min") == 1
