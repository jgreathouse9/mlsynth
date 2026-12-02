"""Tests of the variance estimators compared in inference_se.py.

The design: K groups, each a contrast d_k = tau_k + s_k h_k with an independent fair sign s_k, weights w_k fixed
before the signs. The expectations below are over the 2^K signs, computed exactly by enumeration, and checked
against the closed forms the study states.
"""
import itertools

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import inference_se as ise


def _exact_mean(fn, w, tau, h, *args):
    K = w.size
    vals = [fn(w, tau + np.array(s) * h, *args) for s in itertools.product((-1.0, 1.0), repeat=K)]
    return float(np.mean(vals))


def _case(seed, K):
    rng = np.random.default_rng(seed)
    w = rng.gamma(0.7, 1.0, K) + 1e-3
    w = w / w.sum()
    return w, rng.normal(size=K), rng.normal(size=K) * 2.0


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9))
def test_the_true_variance_is_the_weighted_sum_of_squared_imbalances(seed, K):
    w, tau, h = _case(seed, K)
    est = [float(w @ (tau + np.array(s) * h)) for s in itertools.product((-1.0, 1.0), repeat=K)]
    assert np.var(est) == pytest.approx(ise.true_variance(w, h), rel=1e-10)
    assert np.mean(est) == pytest.approx(float(w @ tau), rel=1e-10, abs=1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9))
def test_the_paired_estimator_has_the_stated_expectation(seed, K):
    w, tau, h = _case(seed, K)
    assert _exact_mean(ise.se2_paired, w, tau, h) == pytest.approx(ise.expected_paired(w, tau, h), rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9))
def test_leave_one_out_has_the_stated_expectation_and_never_falls_below_the_variance(seed, K):
    w, tau, h = _case(seed, K)
    e = _exact_mean(ise.se2_loo, w, tau, h)
    assert e == pytest.approx(ise.expected_loo(w, tau, h), rel=1e-9)
    assert e >= ise.true_variance(w, h) * (1 - 1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9))
def test_pairs_of_groups_has_the_stated_expectation_and_never_falls_below_the_variance(seed, K):
    w, tau, h = _case(seed, K)
    order = np.argsort(w)
    e = _exact_mean(ise.se2_pairs, w, tau, h, order)
    assert e == pytest.approx(ise.expected_pairs(w, tau, h, order), rel=1e-9)
    assert e >= ise.true_variance(w, h) * (1 - 1e-12)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9))
def test_at_equal_weights_the_paired_estimator_never_falls_below_the_variance(seed, K):
    _, tau, h = _case(seed, K)
    w = np.full(K, 1.0 / K)
    assert ise.expected_paired(w, tau, h) >= ise.true_variance(w, h) * (1 - 1e-12)


def test_one_dominant_weight_makes_the_paired_estimator_fall_far_below_the_variance():
    w = np.array([0.7, 0.1, 0.1, 0.1])
    tau, h = np.zeros(4), np.ones(4)
    assert ise.expected_paired(w, tau, h) == pytest.approx(0.131, abs=5e-4)     # 0.0984 * 4/3
    assert ise.true_variance(w, h) == pytest.approx(0.52)


def test_the_effective_number_of_groups():
    assert ise.effective_groups(np.full(8, 1 / 8)) == pytest.approx(8.0)
    assert ise.effective_groups(np.array([0.7, 0.1, 0.1, 0.1])) == pytest.approx(1 / 0.52)


def test_coverage_is_a_share_and_equal_weights_cover_near_nominal():
    out = ise.coverage(12, None, 0.0, panels=3, coins=4000, seed=0)
    for k in ("paired", "loo", "pairs"):
        assert all(0.0 <= c <= 1.0 for c in out[k])
    assert 0.92 <= np.median(out["paired"]) <= 0.98


@pytest.mark.parametrize("fn", [ise.se2_paired, ise.se2_loo])
def test_mismatched_lengths_are_refused(fn):
    with pytest.raises(ValueError, match="weights"):
        fn(np.array([0.5, 0.5]), np.array([1.0, 2.0, 3.0]))


def test_weights_must_be_positive_and_sum_to_one():
    with pytest.raises(ValueError, match="weights"):
        ise.se2_loo(np.array([0.5, 0.6]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="weights"):
        ise.se2_loo(np.array([1.0, 0.0]), np.array([1.0, 2.0]))


def test_pairs_need_a_permutation_of_the_groups():
    with pytest.raises(ValueError, match="order"):
        ise.se2_pairs(np.array([0.5, 0.5]), np.array([1.0, 2.0]), np.array([0, 0]))
