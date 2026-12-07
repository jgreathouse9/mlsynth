"""Tests of Bai, Romano and Shaikh's adjusted matched-pairs inference (inference_brs.py).

Equation, theorem and page numbers are those of the version read: cemmap working paper CWP19/19, April 23, 2019
(SOURCES.md, ``bai2019matched``).
"""
import itertools
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from benchmarks.studies.supergeo import inference_brs as brs

_INTS = st.lists(st.integers(-50, 50), min_size=2, max_size=12)


def _exact(d):
    """(Delta_hat, tau2, lambda2, nu2) of eqs. (7), (20)-(22) in rational arithmetic, from the paper's sums."""
    d = [Fraction(x) for x in d]
    n = len(d)
    delta = sum(d) / n
    tau2 = sum(x * x for x in d) / n
    lam2 = Fraction(2, n) * sum(d[2 * j] * d[2 * j + 1] for j in range(n // 2))
    return delta, tau2, lam2, tau2 - (lam2 + delta * delta) / 2


@settings(max_examples=60, deadline=None)
@given(d=_INTS)
def test_the_statistics_are_equations_20_to_22(d):
    delta, tau2, lam2, nu2 = brs.pair_statistics(np.array(d, float))
    want = [float(x) for x in _exact(d)]
    assert [float(delta), float(tau2), float(lam2), float(nu2)] == pytest.approx(want, rel=1e-12, abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(d=_INTS.filter(lambda v: len(v) % 2 == 0))
def test_with_an_even_count_nu2_averages_the_paired_and_adjacent_pair_variances(d):
    """nu2 = (1/2) mean_j (d_j - Delta_hat)^2 + (1/(2n)) sum_j (d_{2j-1} - d_{2j})^2, exactly."""
    n = len(d)
    q = [Fraction(x) for x in d]
    m = sum(q) / n
    paired = sum((x - m) ** 2 for x in q) / n
    adjacent = sum((q[2 * j] - q[2 * j + 1]) ** 2 for j in range(n // 2)) / n
    assert _exact(d)[3] == (paired + adjacent) / 2


@settings(max_examples=40, deadline=None)
@given(data=st.data(), half=st.integers(1, 3))
def test_over_the_coins_nu2_has_the_stated_expectation(data, half):
    """With d_k = tau_k + s_k h_k and fair independent signs s_k (PANGEO's design-based model, module docstring),
    E nu2 = mean h^2 (1 - 1/(2K)) + (1/2) var(tau) + (1/(2K)) sum_j (tau_{2j-1} - tau_{2j})^2, exactly over every
    sign vector."""
    K = 2 * half
    tau = [Fraction(v) for v in data.draw(st.lists(st.integers(-9, 9), min_size=K, max_size=K))]
    h = [Fraction(v) for v in data.draw(st.lists(st.integers(-9, 9), min_size=K, max_size=K))]
    signs = list(itertools.product((1, -1), repeat=K))
    mean_nu2 = sum(_exact([t + s * x for t, s, x in zip(tau, sv, h)])[3] for sv in signs) / len(signs)
    tbar = sum(tau) / K
    want = (sum(x * x for x in h) / K) * (1 - Fraction(1, 2 * K)) + sum((t - tbar) ** 2 for t in tau) / (2 * K) \
        + sum((tau[2 * j] - tau[2 * j + 1]) ** 2 for j in range(half)) / (2 * K)
    assert mean_nu2 == want


@settings(max_examples=80, deadline=None)
@given(d=st.lists(st.floats(-1e3, 1e3), min_size=2, max_size=15))
def test_nu2_is_never_negative(d):
    """lambda2 <= tau2 (2ab <= a^2 + b^2) and Delta_hat^2 <= tau2, so nu2 >= 0."""
    nu2 = brs.pair_statistics(np.array(d, float))[3]
    assert nu2 >= -1e-9 * max(1.0, float(np.mean(np.square(d))))


@settings(max_examples=40, deadline=None)
@given(d=_INTS.filter(lambda v: len(v) % 2 == 0), shift=st.integers(-1000, 1000), scale=st.integers(1, 30))
def test_with_an_even_count_nu2_ignores_location_and_scales_with_the_square(d, shift, scale):
    nu2 = _exact(d)[3]
    assert _exact([scale * x + shift for x in d])[3] == scale * scale * nu2


def test_the_adjacent_variance_differences_neighbouring_pairs():
    """(1/n) sum_j (d_{2j-1} - d_{2j})^2, and a pair left over at odd n enters as d_n^2 (inference_se.se2_pairs)."""
    assert float(brs.adjacent_variance(np.array([1.0, 4.0, 2.0, 7.0]))) == pytest.approx((9 + 25) / 4)
    assert float(brs.adjacent_variance(np.array([1.0, 4.0, 3.0]))) == pytest.approx((9 + 9) / 3)


def test_a_swap_flips_the_contrasts_and_leaves_tau2():
    rng = np.random.default_rng(3)
    d = rng.normal(size=8)
    s = np.array([1, -1, -1, 1, 1, 1, -1, 1], float)
    one = brs.pair_statistics(s * d)
    many = brs.pair_statistics(s[None, :] * d[None, :])
    assert np.allclose([float(x) for x in one], [float(x[0]) for x in many])
    assert float(one[1]) == pytest.approx(float(np.mean(d ** 2)))


def test_the_critical_value_is_the_ceil_b_one_minus_alpha_order_statistic():
    """R_hat^{-1}(1 - alpha) = inf{t : R_hat(t) >= 1 - alpha} (eq. (29), p. 9) is the ceil(B(1 - alpha))-th
    smallest of the B values."""
    T = np.arange(1, 21, dtype=float)[None, :]          # B = 20 values 1..20
    assert brs.critical_value(T, 0.05)[0] == 19.0       # ceil(19) = 19th smallest
    assert brs.critical_value(T, 0.10)[0] == 18.0
    assert brs.critical_value(T, 0.12)[0] == 18.0       # ceil(17.6) = 18


def test_the_test_rejects_only_above_the_critical_value():
    T = np.array([[5.0, 1.0, 2.0, 3.0, 4.0], [4.0, 1.0, 2.0, 3.0, 5.0]])
    # B = 5, alpha = 0.2: ceil(4) = 4th smallest. Row 0: 4 -> 5 > 4 rejects; row 1: 5th... 4th smallest is 4, 4 > 4 no.
    assert brs.reject(T, 0.2).tolist() == [True, False]


@pytest.mark.parametrize("stat", brs.FLIP_STATISTICS)
@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(2, 7), theta=st.floats(-3, 3))
def test_a_randomization_test_is_exact_when_every_pair_has_the_effect_theta(stat, seed, n, theta):
    """Theorem 3.4 (p. 10): over every coin outcome, with every swap as the reference, P(reject) <= alpha."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=n) * 2.0
    signs = brs.all_signs(n)
    alpha = 0.25
    D = theta + signs * h                                  # every coin outcome
    T = brs.flip_statistic(D - theta, stat, signs)         # (2^n, 2^n)
    assert brs.reject(T, alpha).mean() <= alpha + 1e-12


@pytest.mark.parametrize("model", brs.MODELS)
def test_each_model_has_average_effect_delta(model):
    rng = np.random.default_rng(model)
    x = rng.random(400_000)
    y0, y1 = brs.potential_outcomes(model, x, rng.normal(size=x.size), rng.normal(size=x.size), 0.25)
    diff = y1 - y0
    assert abs(diff.mean() - 0.25) < 5 * diff.std() / np.sqrt(x.size)


@pytest.mark.parametrize("model", (5,))
def test_model_5_has_no_level_in_x(model):
    """m_1 + m_0 = 0 in Model 5, so (12) holds and the two-sample t-test is not conservative (p. 13)."""
    x = np.linspace(0, 1, 11)
    zero = np.zeros_like(x)
    y0, y1 = brs.potential_outcomes(model, x, zero, zero, 0.0)
    assert np.allclose(y0 + y1, 0.0)


def test_units_are_paired_as_neighbours_in_sorted_order():
    rng = np.random.default_rng(0)
    draw = brs.draw_pairs(rng, reps=3, n=5, model=1, delta=0.0)
    xs = draw["x"]                                          # (reps, n, 2): pair j's two covariates
    flat = xs.reshape(3, -1)
    assert np.all(np.diff(flat, axis=1) >= 0)


def test_a_simulation_reports_every_test():
    out = brs.rejection_rates(1, n=6, delta=0.0, reps=40, B=64, seed=1)
    assert set(out) == set(brs.TESTS)
    assert all(0.0 <= v <= 1.0 for v in out.values())
