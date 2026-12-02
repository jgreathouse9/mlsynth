"""Tests of the sign-flip test and its inversion (inference_signflip.py).

The design is inference_se.py's: d_k = tau_k + s_k h_k with an independent fair sign s_k per group and weights fixed
before the signs. Under the hypothesis that every group's effect is theta, d_k - theta = s_k h_k is symmetric about
zero group by group, so the test that compares a statistic of (d - theta) with its values under every sign flip is
exact for any statistic (Ritzwoller, Romano and Shaikh, Theorem 2.1; SOURCES.md).
"""
import itertools

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from benchmarks.studies.supergeo import inference_signflip as isf

STATS = isf.STATISTICS


def _case(seed, K):
    rng = np.random.default_rng(seed)
    w = rng.gamma(0.8, 1.0, K) + 1e-3
    return w / w.sum(), rng.normal(size=K) * 2.0


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(3, 7), theta=st.floats(-3, 3), stat=st.sampled_from(STATS))
def test_the_test_is_exact_under_a_constant_effect(seed, K, theta, stat):
    """Over every coin outcome, with the reference over every flip, P(p <= alpha) <= alpha."""
    w, h = _case(seed, K)
    signs = isf.all_signs(K)
    alpha = 0.2
    rejected = 0
    for s in signs:
        d = theta + s * h
        rejected += isf.pvalue(w, d, theta, stat, signs) <= alpha
    assert rejected / len(signs) <= alpha + 1e-12


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 8), c=st.floats(0.01, 100.0), shift=st.floats(-5, 5))
def test_the_studentized_statistics_do_not_depend_on_scale_or_location(seed, K, c, shift):
    w, h = _case(seed, K)
    d = 0.3 + h
    signs = isf.all_signs(K)
    for stat in ("t_paired", "t_loo"):
        a = isf.pvalue(w, d, 0.3, stat, signs)
        b = isf.pvalue(w, c * d + shift, c * 0.3 + shift, stat, signs)
        assert a == pytest.approx(b, abs=1e-12)


def test_the_pvalue_counts_the_observed_statistic():
    w, h = _case(1, 5)
    signs = isf.all_signs(5)
    p = isf.pvalue(w, 1.0 + h, 1.0, "mean", signs)
    assert 1.0 / len(signs) <= p <= 1.0


def test_identical_statistics_give_a_pvalue_of_one():
    w = np.full(4, 0.25)
    assert isf.pvalue(w, np.full(4, 2.0), 2.0, "mean", isf.all_signs(4)) == 1.0


def test_all_signs_holds_every_flip_once_with_the_identity_first():
    s = isf.all_signs(4)
    assert s.shape == (16, 4) and np.all(s[0] == 1.0)
    assert len({tuple(r) for r in s}) == 16


def test_drawn_signs_keep_the_identity_first():
    s = isf.draw_signs(30, 99, np.random.default_rng(0))
    assert s.shape == (100, 30) and np.all(s[0] == 1.0)


@pytest.mark.parametrize("stat", STATS)
def test_the_interval_holds_the_estimate_and_its_ends_are_where_the_test_rejects(stat):
    w, h = _case(5, 8)
    d = 1.0 + h * np.random.default_rng(1).choice((-1.0, 1.0), 8)
    signs = isf.all_signs(8)
    lo, hi = isf.interval(w, d, stat, signs, alpha=0.1)
    att = float(w @ d)
    assert lo < att < hi
    assert isf.pvalue(w, d, att, stat, signs) > 0.1
    for end, out in ((lo, lo - 1e-3 * (hi - lo)), (hi, hi + 1e-3 * (hi - lo))):
        assert isf.pvalue(w, d, out, stat, signs) <= 0.1


def test_an_unknown_statistic_is_refused():
    w, h = _case(1, 4)
    with pytest.raises(ValueError, match="statistic"):
        isf.pvalue(w, h, 0.0, "median", isf.all_signs(4))


def test_signs_must_match_the_groups():
    w, h = _case(1, 4)
    with pytest.raises(ValueError, match="signs"):
        isf.pvalue(w, h, 0.0, "mean", isf.all_signs(5))


def test_coverage_returns_a_share_per_arm():
    out = isf.coverage(8, None, 0.0, panels=2, coins=200, flips=None, seed=0)
    for k in isf.ARMS:
        assert all(0.0 <= c <= 1.0 for c in out[k])
    assert min(out["flip_mean"]) >= 0.95 - 3 * np.sqrt(0.05 * 0.95 / 200)   # exact under a constant effect


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 9))
def test_each_statistic_is_its_mean_over_its_own_standard_error(seed, K):
    from benchmarks.studies.supergeo import inference_se as ise
    w, h = _case(seed, K)
    x = h + 0.5
    m = abs(float(w @ x))
    assert isf._stat(w, x, "mean") == pytest.approx(m)
    assert isf._stat(w, x, "t_paired") == pytest.approx(m / np.sqrt(ise.se2_paired(w, x)))
    assert isf._stat(w, x, "t_loo") == pytest.approx(m / np.sqrt(ise.se2_loo(w, x)))


def test_a_zero_standard_error_gives_zero_or_infinity():
    w = np.full(3, 1 / 3)
    assert isf._stat(w, np.zeros(3), "t_loo") == 0.0
    assert isf._stat(w, np.full(3, 2.0), "t_loo") == np.inf
