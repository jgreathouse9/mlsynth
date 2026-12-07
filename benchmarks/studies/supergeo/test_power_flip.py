"""Tests of the sign-flip test's power at few pairs (power_flip.py)."""
import itertools

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy.stats import norm, t as tdist

from benchmarks.studies.supergeo import power_flip as pf
from mlsynth.utils.pangeo_helpers import effects as ef

_RAW = st.lists(st.floats(0.05, 5.0), min_size=2, max_size=7)


def _signs(K):
    return np.array(list(itertools.product((-1.0, 1.0), repeat=K)))


def _weights(raw):
    w = np.array(raw, float)
    return w / w.sum()


@settings(max_examples=60, deadline=None)
@given(raw=_RAW, seed=st.integers(0, 10_000), alpha=st.sampled_from([0.05, 0.1, 0.2, 0.3]))
def test_the_batched_interval_is_the_librarys(raw, seed, alpha):
    """flip_intervals is effects._inverted_interval on every row."""
    wn = _weights(raw)
    X = np.random.default_rng(seed).normal(size=(6, wn.size)) * 3.0
    signs = _signs(wn.size)
    lo, hi = pf.flip_intervals(X, wn, signs, alpha)
    for r, x in enumerate(X):
        want_lo, want_hi = ef._inverted_interval(x, wn, signs, alpha)
        assert lo[r] == pytest.approx(want_lo, rel=1e-9, abs=1e-9)
        assert hi[r] == pytest.approx(want_hi, rel=1e-9, abs=1e-9)


def test_the_batched_interval_is_the_librarys_across_chunks():
    """Rows past one chunk land in their own places."""
    wn = _weights([1.0, 2.0, 3.0])
    X = np.random.default_rng(2).normal(size=(37, 3))
    signs = _signs(3)
    lo, hi = pf.flip_intervals(X, wn, signs, 0.3, chunk=5)
    want = np.array([ef._inverted_interval(x, wn, signs, 0.3) for x in X])
    assert np.allclose(lo, want[:, 0]) and np.allclose(hi, want[:, 1])


@settings(max_examples=60, deadline=None)
@given(raw=_RAW, seed=st.integers(0, 10_000), alpha=st.sampled_from([0.05, 0.1]))
def test_the_t_interval_is_the_librarys(raw, seed, alpha):
    """att -+ t(K - 1) times the leave-one-out standard error: ci_lower, ci_upper of _randomization_inference."""
    wn = _weights(raw)
    K = wn.size
    X = np.random.default_rng(seed).normal(size=(6, K))
    lo, hi = pf.t_intervals(X, wn, alpha)
    tc = tdist.ppf(1 - alpha / 2, K - 1)
    for r, x in enumerate(X):
        att, se = float(wn @ x), float(np.sqrt(ef._loo_variance(x, wn)))
        assert lo[r] == pytest.approx(att - tc * se, rel=1e-12, abs=1e-12)
        assert hi[r] == pytest.approx(att + tc * se, rel=1e-12, abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(raw=_RAW, seed=st.integers(0, 10_000), tau=st.floats(-5, 5), alpha=st.sampled_from([0.05, 0.2]))
def test_an_effect_on_every_pair_moves_both_intervals_by_it(raw, seed, tau, alpha):
    """CI(tau + x) = tau + CI(x), the identity the power computation rests on (module docstring)."""
    wn = _weights(raw)
    X = np.random.default_rng(seed).normal(size=(5, wn.size))
    signs = _signs(wn.size)
    for make in (lambda Z: pf.flip_intervals(Z, wn, signs, alpha), lambda Z: pf.t_intervals(Z, wn, alpha)):
        lo0, hi0 = make(X)
        lo1, hi1 = make(X + tau)
        assert np.allclose(lo1, lo0 + tau, rtol=1e-9, atol=1e-6)
        assert np.allclose(hi1, hi0 + tau, rtol=1e-9, atol=1e-6)


@settings(max_examples=40, deadline=None)
@given(raw=_RAW, seed=st.integers(0, 10_000), tau=st.floats(0.0, 4.0), alpha=st.sampled_from([0.1, 0.25]))
def test_power_is_the_share_of_draws_whose_test_rejects(raw, seed, tau, alpha):
    """power_at counts, from the intervals of the noise alone, the draws whose sign-flip p-value of no effect is at
    most alpha once every pair carries tau, the p-value computed as effects._randomization_inference does."""
    wn = _weights(raw)
    X = np.random.default_rng(seed).normal(size=(40, wn.size))
    signs = _signs(wn.size)
    lo, hi = pf.flip_intervals(X, wn, signs, alpha)
    rejects = []
    for x in X:
        coef = wn * (tau + x)
        p = np.mean(np.abs(signs @ coef) >= abs(coef.sum()) - 1e-12)
        rejects.append(p <= alpha)
    assert pf.power_at(lo, hi, tau) == pytest.approx(float(np.mean(rejects)))


@settings(max_examples=60, deadline=None)
@given(rows=st.lists(st.tuples(st.integers(-20, 20), st.integers(0, 20), st.booleans()), min_size=1, max_size=40),
       power=st.floats(0.05, 0.95))
def test_the_multiplier_is_the_infimum_of_the_effects_reaching_the_power(rows, power):
    """The ends sit on a grid of 0.25, so no end lies within the 1e-9 the check steps either side."""
    centre = np.array([c / 4 for c, _, _ in rows])
    half = np.array([np.inf if whole else h / 4 for _, h, whole in rows])
    lo, hi = centre - half, centre + half
    se = 2.0
    m = pf.required_multiplier(lo, hi, se, power)
    if np.isinf(m):
        assert pf.power_at(lo, hi, 1e300) < power
        return
    tau = m * se
    assert tau >= 0
    assert pf.power_at(lo, hi, tau + 1e-9 * max(1.0, tau)) >= power
    if tau > 0:
        assert pf.power_at(lo, hi, tau - 1e-9 * max(1.0, tau)) < power


def test_an_effect_at_the_end_of_an_interval_is_not_rejected():
    """The library's inverted interval accepts both ends, so -tau equal to an end does not reject."""
    assert pf.power_at([-1.0], [1.0], 1.0) == 0.0
    assert pf.power_at([-1.0], [-0.5], 0.5) == 0.0
    assert pf.power_at([-1.0], [1.0], 1.5) == 1.0


def test_a_z_interval_with_the_true_variance_needs_the_normal_multiplier():
    """The z test of power.py, on its own model, needs z_{1-alpha/2} + z_power: the multiplier is measured right."""
    rng = np.random.default_rng(5)
    se, z = 1.7, norm.ppf(0.975)
    att = rng.normal(scale=se, size=200_000)
    m = pf.required_multiplier(att - z * se, att + z * se, se, 0.8)
    assert m == pytest.approx(pf.normal_multiplier(0.05, 0.8), abs=0.02)
    assert pf.normal_multiplier(0.05, 0.8) == pytest.approx(norm.ppf(0.975) + norm.ppf(0.8))


@pytest.mark.parametrize("K, alpha", [(1, 0.05), (4, 0.1), (5, 0.05), (5, 0.06), (8, 0.0075)])
def test_below_two_over_two_to_the_k_no_effect_is_detectable(K, alpha):
    """The p-value is at least 2 / 2^K: with alpha 2^K < 2 the test never rejects, in closed form and simulated."""
    assert alpha * 2 ** K < 2
    assert np.isinf(pf.gaussian(K, alpha, 0.8, R=300, seed=0)["flip"])
    assert np.isinf(pf.gaussian(K, alpha, 0.8, R=300, seed=0, closed_form=False)["flip"])


@settings(max_examples=40, deadline=None)
@given(raw=st.lists(st.floats(0.05, 5.0), min_size=6, max_size=6), seed=st.integers(0, 10_000),
       tau=st.floats(-3, 3))
def test_at_two_to_four_over_two_to_the_k_the_test_rejects_only_when_every_contrast_has_one_sign(raw, seed, tau):
    """0.05 * 2^6 = 3.2: the test rejects exactly when every w_k d_k has the same sign (module docstring)."""
    wn = _weights(raw)
    X = np.random.default_rng(seed).normal(size=(50, 6))
    lo, hi = pf.flip_intervals(X, wn, _signs(6), 0.05)
    rejects = (lo > -tau) | (hi < -tau)
    d = tau + X
    assert np.array_equal(rejects, np.all(d > 0, axis=1) | np.all(d < 0, axis=1))


def test_the_same_sign_power_is_the_simulations():
    """The closed form at 2 <= alpha 2^K < 4 against the simulation, on unequal weights and noise."""
    wn = _weights([1.0, 3.0, 2.0, 0.5, 1.0, 2.5])
    sd = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 3.0])
    X = np.random.default_rng(11).normal(size=(40_000, 6)) * sd
    lo, hi = pf.flip_intervals(X, wn, _signs(6), 0.05)
    for tau in (0.5, 1.5, 3.0):
        p = pf.same_sign_power(tau, sd)
        assert pf.power_at(lo, hi, tau) == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / 40_000) + 1e-3)
    closed = pf.gaussian(6, 0.05, 0.8, R=40_000, seed=11, weights=wn, sd=sd)["flip"]
    simulated = pf.gaussian(6, 0.05, 0.8, R=40_000, seed=11, weights=wn, sd=sd, closed_form=False)["flip"]
    assert simulated == pytest.approx(closed, rel=0.02)


@pytest.mark.parametrize("K, alpha", [(5, 0.0625), (6, 0.0625), (6, 0.04)])
def test_the_closed_forms_meet_the_simulation_at_their_thresholds(K, alpha):
    """alpha 2^K = 2 is the first same-sign case, 4 the first past it, and 2.56 sits inside: closed form and
    simulation agree at each."""
    closed = pf.gaussian(K, alpha, 0.8, R=40_000, seed=7)["flip"]
    simulated = pf.gaussian(K, alpha, 0.8, R=40_000, seed=7, closed_form=False)["flip"]
    assert np.isfinite(closed) and simulated == pytest.approx(closed, rel=0.02)


def test_the_same_sign_power_at_no_effect_is_the_floor():
    assert pf.same_sign_power(0.0, np.ones(6)) == pytest.approx(2.0 / 64)


def test_a_simulation_reports_both_tests_and_the_normal_multiplier():
    out = pf.gaussian(8, 0.05, 0.8, R=2000, seed=1)
    assert set(out) == {"K", "n_eff", "flip", "t", "normal", "t_approx", "exact", "draws"}
    assert out["exact"] and out["draws"] == 2000 and out["K"] == 8
    assert out["n_eff"] == pytest.approx(8.0)
    assert np.isfinite(out["flip"]) and np.isfinite(out["t"])
    assert out["normal"] == pytest.approx(pf.normal_multiplier(0.05, 0.8))
    assert out["t_approx"] == pytest.approx(tdist.ppf(0.975, 7) + tdist.ppf(0.8, 7))


def test_with_eight_pairs_the_flip_test_needs_more_than_the_normal_multiplier():
    """The measured direction at K = 8 (about 1.2 times the normal multiplier), well clear of the draws' noise."""
    out = pf.gaussian(8, 0.05, 0.8, R=4000, seed=2)
    assert out["flip"] > 1.1 * out["normal"] and out["t"] > 1.1 * out["normal"]


def test_past_the_exact_limit_the_simulation_draws_the_librarys_patterns():
    out = pf.gaussian(15, 0.05, 0.8, R=200, seed=3)
    assert not out["exact"] and np.isfinite(out["flip"])


def test_the_windows_are_the_means_of_consecutive_periods():
    D = np.arange(12.0).reshape(2, 6)
    W = pf.window_contrasts(D, 3)
    assert W.shape == (4, 2)
    assert np.allclose(W[:, 0], [1, 2, 3, 4]) and np.allclose(W[:, 1], [7, 8, 9, 10])


def test_held_out_windows_give_a_multiplier_per_subset():
    rng = np.random.default_rng(4)
    D = rng.normal(size=(12, 30)) * rng.uniform(0.5, 3.0, size=(12, 1))
    rows = pf.held_out(D, X=4, sizes=(6, 12), subsets=3, coins=64, alpha=0.05, power=0.8, seed=0)
    assert [r["K"] for r in rows] == [6, 6, 6, 12, 12, 12]
    for r in rows:
        assert r["windows"] == 27 and r["draws"] == 27 * 64
        assert r["se"] > 0 and r["flip"] > 0 and 0 <= r["power_at_normal"] <= 1


def test_on_held_out_windows_the_standard_error_is_the_estimates_spread_over_every_coin():
    """With every coin pattern, sqrt(mean_j sum_k w_k^2 h_kj^2) is the root mean square of sum_k w_k s_k h_kj over
    the windows and patterns, exactly: the cross terms cancel over the patterns."""
    rng = np.random.default_rng(8)
    D = rng.normal(size=(6, 20)) * rng.uniform(0.5, 3.0, size=(6, 1))
    (r,) = pf.held_out(D, X=3, sizes=(6,), subsets=1, coins=64, alpha=0.05, power=0.8, seed=1)
    H = pf.window_contrasts(D, 3)
    coins = _signs(6)
    att = (H[:, None, :] * coins[None, :, :]).reshape(-1, 6) @ np.full(6, 1 / 6)
    assert r["se"] == pytest.approx(float(np.sqrt(np.mean(att ** 2))), rel=1e-12)


@pytest.mark.parametrize("power", [0.0, 1.0, -0.1, float("nan")])
def test_a_power_outside_zero_one_is_refused(power):
    with pytest.raises(ValueError, match="power"):
        pf.required_multiplier(np.zeros(3), np.ones(3), 1.0, power)


@pytest.mark.parametrize("se", [0.0, -1.0, float("inf"), float("nan")])
def test_a_standard_error_that_is_not_positive_and_finite_is_refused(se):
    with pytest.raises(ValueError, match="standard error"):
        pf.required_multiplier(np.zeros(3), np.ones(3), se, 0.8)


def test_intervals_of_different_lengths_are_refused():
    with pytest.raises(ValueError, match="same length"):
        pf.required_multiplier(np.zeros(3), np.ones(4), 1.0, 0.8)


def test_the_t_interval_needs_two_pairs():
    with pytest.raises(ValueError, match="two pairs"):
        pf.t_intervals(np.zeros((3, 1)), np.ones(1), 0.05)


@pytest.mark.parametrize("X", [0, 7])
def test_a_window_longer_than_the_held_out_periods_is_refused(X):
    with pytest.raises(ValueError, match="window"):
        pf.window_contrasts(np.zeros((2, 6)), X)


def test_no_pairs_is_refused():
    with pytest.raises(ValueError, match="pair"):
        pf.gaussian(0, 0.05, 0.8, R=10, seed=0)


def test_a_subset_larger_than_the_pairs_is_refused():
    with pytest.raises(ValueError, match="pairs"):
        pf.held_out(np.zeros((4, 10)), X=2, sizes=(6,), subsets=1, coins=8, alpha=0.05, power=0.8, seed=0)
