"""Tests of the rerandomization study (rerand_signflip.py).

`accepted` keeps the coin outcomes whose pre-period imbalance is smallest; `assess` reports, over the accepted coin
outcomes, the estimate's error and the coverage and power of the sign-flip test run two ways: over every flip (the
test PANGEO reports) and over the accepted set only (the test that matches the rerandomized assignment).
"""
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from benchmarks.studies.supergeo import inference_signflip as isf
from benchmarks.studies.supergeo import rerand_signflip as rr


def _case(seed, K, rho=0.5):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0.0, 0.5, K)
    w = x / x.sum()
    zg, ze = rng.normal(size=K), rng.normal(size=K)
    g = x * zg
    h = x * (rho * zg + np.sqrt(1 - rho ** 2) * ze)
    return w, g, h


# smoke

def test_assess_returns_finite_metrics_on_a_small_panel():
    w, g, h = _case(0, 6)
    A = rr.accepted(w, g, 0.5)
    m = rr.assess(w, np.full(6, 0.3), h, A, 0.3, alpha=0.1)
    assert set(m) == set(rr.METRICS)
    assert all(np.isfinite(v) for v in m.values())


# unit

def test_every_coin_outcome_is_accepted_at_share_one():
    w, g, _ = _case(1, 5)
    assert rr.accepted(w, g, 1.0).all()


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 10), share=st.floats(0.01, 1.0))
def test_the_accepted_set_is_symmetric_large_enough_and_the_most_balanced(seed, K, share):
    """s and -s have the same imbalance, so both or neither are kept; at least share * 2^K are kept; and no
    rejected outcome is better balanced than a kept one."""
    w, g, _ = _case(seed, K)
    A = rr.accepted(w, g, share)
    signs = isf.all_signs(K)
    imb = np.abs(signs @ (w * g))
    flipped = {tuple(s) for s in -signs[A]}
    assert flipped == {tuple(s) for s in signs[A]}
    assert A.sum() >= share * 2 ** K - 1e-9
    if (~A).any():
        assert imb[~A].min() > imb[A].max()


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9), a=st.floats(0.01, 1.0), b=st.floats(0.01, 1.0))
def test_a_smaller_share_keeps_a_subset(seed, K, a, b):
    w, g, _ = _case(seed, K)
    lo, hi = sorted((a, b))
    assert not (rr.accepted(w, g, lo) & ~rr.accepted(w, g, hi)).any()


def test_the_two_tests_agree_when_every_outcome_is_accepted():
    w, g, h = _case(2, 7)
    A = rr.accepted(w, g, 1.0)
    m = rr.assess(w, np.full(7, 0.4), h, A, 0.4, alpha=0.1)
    assert m["cover_all_flips"] == pytest.approx(m["cover_accepted_flips"], abs=1e-12)
    assert m["power_all_flips"] == pytest.approx(m["power_accepted_flips"], abs=1e-12)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9))
def test_the_error_at_share_one_is_the_randomization_standard_deviation(seed, K):
    """Over all 2^K coins the estimate sum w (tau + s h) has mean sum w tau and variance sum w^2 h^2."""
    w, g, h = _case(seed, K)
    m = rr.assess(w, np.full(K, 0.2), h, rr.accepted(w, g, 1.0), 0.2, alpha=0.1)
    assert m["rmse"] == pytest.approx(float(np.sqrt(np.sum(w ** 2 * h ** 2))), rel=1e-9)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 9), share=st.floats(0.05, 1.0))
def test_rerandomizing_on_the_post_imbalance_itself_never_raises_the_error(seed, K, share):
    """With h = g the accepted outcomes are those of smallest |sum w s h|, so the error is at most the full one."""
    w, g, _ = _case(seed, K)
    tau = np.full(K, 0.1)
    full = rr.assess(w, tau, g, rr.accepted(w, g, 1.0), 0.1, alpha=0.1)["rmse"]
    part = rr.assess(w, tau, g, rr.accepted(w, g, share), 0.1, alpha=0.1)["rmse"]
    assert part <= full + 1e-12


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9), share=st.floats(0.05, 1.0),
       alpha=st.sampled_from((0.05, 0.1, 0.25)), rho=st.sampled_from((0.0, 0.5, 0.95)))
def test_the_accepted_flip_test_is_exact_for_a_constant_effect(seed, K, share, alpha, rho):
    """The assignment is uniform on the accepted set, so the test over that set rejects a true constant effect on
    at most alpha of the accepted coin outcomes."""
    w, g, h = _case(seed, K, rho)
    m = rr.assess(w, np.full(K, 0.7), h, rr.accepted(w, g, share), 0.7, alpha=alpha)
    assert m["cover_accepted_flips"] >= 1 - alpha - 1e-12


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 8), alpha=st.sampled_from((0.05, 0.1)))
def test_the_accepted_flip_test_cannot_reject_when_its_floor_is_above_alpha(seed, K, alpha):
    """Its smallest p-value is 2/|A| (an outcome and its negative), so with 2/|A| > alpha it never rejects."""
    w, g, h = _case(seed, K)
    A = rr.accepted(w, g, 1.5 / 2 ** K)   # two outcomes kept
    assert A.sum() == 2 and 2 / A.sum() > alpha
    m = rr.assess(w, np.full(K, 50.0), h, A, 50.0, alpha=alpha)
    assert m["power_accepted_flips"] == 0.0
    assert m["p_floor_accepted"] == pytest.approx(1.0)


def test_a_sample_of_coins_is_drawn_from_the_accepted_set():
    w, g, h = _case(3, 10)
    A = rr.accepted(w, g, 0.5)
    m = rr.assess(w, np.full(10, 0.2), h, A, 0.2, alpha=0.1, max_coins=40, rng=np.random.default_rng(0))
    full = rr.assess(w, np.full(10, 0.2), h, A, 0.2, alpha=0.1)
    assert m["p_floor_accepted"] == full["p_floor_accepted"]
    assert abs(m["rmse"] - full["rmse"]) < 0.5 * full["rmse"]


# edge

def test_one_pair():
    w, g, h = np.array([1.0]), np.array([0.5]), np.array([0.3])
    A = rr.accepted(w, g, 0.5)
    assert A.all()          # s and -s tie, so both are kept
    m = rr.assess(w, np.array([0.1]), h, A, 0.1, alpha=0.1)
    assert m["cover_accepted_flips"] == 1.0


def test_no_pre_period_imbalance_accepts_everything():
    w, _, h = _case(4, 6)
    assert rr.accepted(w, np.zeros(6), 0.1).all()


# failure

@pytest.mark.parametrize("share", [0.0, -0.1, 1.5, float("nan")])
def test_a_share_outside_zero_one_is_refused(share):
    w, g, _ = _case(5, 4)
    with pytest.raises(ValueError, match="share"):
        rr.accepted(w, g, share)


def test_too_many_pairs_are_refused():
    K = rr.MAX_K + 1
    with pytest.raises(ValueError, match="pairs"):
        rr.accepted(np.full(K, 1 / K), np.ones(K), 0.5)


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError, match="length"):
        rr.accepted(np.full(3, 1 / 3), np.ones(4), 0.5)
    w, g, h = _case(6, 4)
    with pytest.raises(ValueError, match="length"):
        rr.assess(w, np.ones(3), h, rr.accepted(w, g, 1.0), 1.0, alpha=0.1)


def test_an_empty_or_misshapen_accepted_set_is_refused():
    w, g, h = _case(7, 4)
    with pytest.raises(ValueError, match="accepted"):
        rr.assess(w, np.ones(4), h, np.zeros(16, bool), 1.0, alpha=0.1)
    with pytest.raises(ValueError, match="accepted"):
        rr.assess(w, np.ones(4), h, np.ones(8, bool), 1.0, alpha=0.1)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_large_effect_of_either_sign_is_rejected_against_zero(sign):
    """Power is against zero, and the statistic is two-sided: a large effect up or down is found on every coin."""
    w, g, h = _case(8, 8)
    tau = np.full(8, sign * 50.0)
    m = rr.assess(w, tau, h, rr.accepted(w, g, 1.0), sign * 50.0, alpha=0.1)
    assert m["power_all_flips"] == 1.0 and m["power_accepted_flips"] == 1.0
    assert m["cover_all_flips"] >= 0.9


def test_sampled_coins_come_from_the_accepted_set():
    """With h = g every kept outcome's error is at most the cut, so a sample of kept outcomes is too."""
    w, g, _ = _case(9, 12)
    A = rr.accepted(w, g, 0.05)
    cut = float(np.abs(isf.all_signs(12)[A] @ (w * g)).max())
    m = rr.assess(w, np.zeros(12), g, A, 0.0, alpha=0.1, max_coins=50, rng=np.random.default_rng(1))
    assert m["rmse"] <= cut + 1e-12
