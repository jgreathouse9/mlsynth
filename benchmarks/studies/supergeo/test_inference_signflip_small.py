"""Tests of the few-pairs, size-linked study of the inverted sign-flip interval (inference_signflip_small.py).

`exact_coverage` computes, over every coin outcome and every flip, the share of coin outcomes whose test does not
reject the weighted average effect. It is checked against inference_signflip.py's brute-force p-values, which were
themselves tested there, and against the test's exactness under a constant effect.
"""
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from benchmarks.studies.supergeo import inference_signflip as isf
from benchmarks.studies.supergeo import inference_signflip_small as sfs


def _case(seed, K, het):
    rng = np.random.default_rng(seed)
    w = rng.gamma(0.7, 1.0, K) + 1e-3
    return w / w.sum(), 1.0 + het * rng.lognormal(0.0, 1.0, K), rng.normal(size=K) * 2.0


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(2, 6), het=st.sampled_from((0.0, 1.0)),
       stat=st.sampled_from(isf.STATISTICS), alpha=st.sampled_from((0.05, 0.2, 0.5)))
def test_exact_coverage_matches_the_brute_force_pvalues(seed, K, het, stat, alpha):
    """The closed-form statistics over all coins and flips reproduce isf._pvalues coin by coin."""
    w, tau, h = _case(seed, K, het)
    signs = isf.all_signs(K)
    target = float(w @ tau)
    D = tau + signs * h
    brute = float(np.mean(isf._pvalues(w, D, target, stat, signs) > alpha))
    assert sfs.exact_coverage(w, tau, h, stat, alpha) == pytest.approx(brute, abs=1e-12)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 8), stat=st.sampled_from(isf.STATISTICS),
       alpha=st.sampled_from((0.05, 0.1, 0.25)))
def test_a_constant_effect_is_covered_at_least_at_the_nominal_level(seed, K, stat, alpha):
    """The sharp null holds, so the test's size is at most alpha over the coins: coverage >= 1 - alpha."""
    w, _, h = _case(seed, K, 0.0)
    assert sfs.exact_coverage(w, np.full(K, 0.7), h, stat, alpha) >= 1 - alpha - 1e-12


def test_coverage_is_a_share_of_the_coin_outcomes():
    w, tau, h = _case(3, 5, 1.0)
    c = sfs.exact_coverage(w, tau, h, "mean", 0.05)
    assert 0.0 <= c <= 1.0
    assert (c * 2 ** 5) == pytest.approx(round(c * 2 ** 5), abs=1e-9)


def test_a_single_pair_has_one_flip_besides_the_observed_one():
    """K = 1: the p-value is 1 at every coin, so the interval always covers."""
    assert sfs.exact_coverage(np.ones(1), np.array([2.0]), np.array([1.0]), "mean", 0.05) == 1.0


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 12), sx=st.sampled_from((0.5, 1.0)),
       pattern=st.sampled_from(sfs.PATTERNS), weights=st.sampled_from(sfs.WEIGHTS))
def test_panels_have_normalised_weights_and_effects_in_proportion_to_size(seed, K, sx, pattern, weights):
    w, tau, h, x = sfs.panel(K, sx, pattern, weights, np.random.default_rng(seed))
    assert w.shape == tau.shape == h.shape == x.shape == (K,)
    assert np.all(w > 0) and w.sum() == pytest.approx(1.0)
    assert np.all(x > 0)
    if weights == "size":
        assert np.allclose(w, x / x.sum())
    else:
        assert np.allclose(w, 1.0 / K)
    lift = tau / x
    if pattern in ("constant", "lift"):
        assert np.ptp(lift if pattern == "lift" else tau) == pytest.approx(0.0, abs=1e-12)
    else:
        assert np.all(lift > 0) and np.ptp(lift) > 0
    if pattern == "lift_size":
        assert np.all(np.diff(lift[np.argsort(x)]) > 0)


def test_unknown_inputs_are_refused():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="pattern"):
        sfs.panel(4, 1.0, "nope", "equal", rng)
    with pytest.raises(ValueError, match="weights"):
        sfs.panel(4, 1.0, "lift", "nope", rng)
    with pytest.raises(ValueError, match="statistic"):
        sfs.exact_coverage(np.full(3, 1 / 3), np.ones(3), np.ones(3), "nope", 0.05)
    with pytest.raises(ValueError, match="K"):
        sfs.exact_coverage(np.full(20, 1 / 20), np.ones(20), np.ones(20), "mean", 0.05)


def _lift_case(seed, K, het):
    rng = np.random.default_rng(seed)
    w = rng.gamma(0.7, 1.0, K) + 1e-3
    x = rng.lognormal(0.0, 1.0, K)
    L = 0.05 * (1.0 + het * rng.lognormal(0.0, 1.0, K))
    return w / w.sum(), x, L, 0.1 * rng.normal(size=K), 0.1 * rng.normal(size=K)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(2, 6), het=st.sampled_from((0.0, 1.0)),
       stat=st.sampled_from(isf.STATISTICS), alpha=st.sampled_from((0.05, 0.25)))
def test_lift_coverage_matches_a_coin_by_coin_loop(seed, K, het, stat, alpha):
    """Half A is treated on s = +1: d = (1 + L) Y_A - Y_B and c = Y_B (pre levels equal), and the reverse."""
    w, x, L, ea, eb = _lift_case(seed, K, het)
    YA, YB = x * (1 + ea), x * (1 + eb)
    target = float(w @ (x * L) / (w @ x))
    signs = isf.all_signs(K)
    covered = 0
    for s in signs:
        yt, yc = np.where(s > 0, YA, YB), np.where(s > 0, YB, YA)
        d, c = (1 + L) * yt - yc, yc
        covered += isf.pvalue(w, d - target * c, 0.0, stat, signs) > alpha
    assert sfs.lift_coverage(w, x, L, ea, eb, stat, alpha) == pytest.approx(covered / len(signs), abs=1e-12)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 8), stat=st.sampled_from(isf.STATISTICS),
       alpha=st.sampled_from((0.05, 0.1, 0.25)), lift=st.floats(-0.5, 0.5))
def test_a_constant_lift_is_covered_at_least_at_the_nominal_level(seed, K, stat, alpha, lift):
    """d - lift c = (1 + lift)(Y_T - Y_C), which the coin negates: the sharp null of the lift test."""
    w, x, _, ea, eb = _lift_case(seed, K, 0.0)
    assert sfs.lift_coverage(w, x, np.full(K, lift), ea, eb, stat, alpha) >= 1 - alpha - 1e-12


def test_lift_coverage_refuses_too_many_pairs():
    with pytest.raises(ValueError, match="K"):
        sfs.lift_coverage(np.full(20, 0.05), np.ones(20), np.ones(20), np.zeros(20), np.zeros(20), "mean", 0.05)
