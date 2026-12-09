"""The ladder of rca_signflip_small.py as tests.

The inverted sign-flip interval under-covers the weighted average effect when one or two pairs carry the estimate's
variance and the effect of those pairs departs from the weighted average by about their own imbalance. These tests
pin each rung: the toy's two dials (rung 2), the invariants the cause rests on (rung 3), and the quantities that
measure it.
"""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import inference_signflip as isf
from benchmarks.studies.supergeo import rca_signflip_small as rca


def _case(seed, K):
    rng = np.random.default_rng(seed)
    w = rng.gamma(0.7, 1.0, K) + 1e-3
    return w / w.sum(), rng.normal(size=K) * rng.lognormal(0, 1, K), rng.normal(size=K) + 0.1


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9))
def test_the_flip_variance_is_the_estimates_plus_the_heterogeneity_on_average(seed, K):
    """Over the coins, mean r_s = 1 + rho exactly: the argument that the test is conservative in expectation, which
    cannot see coins where r_s < 1."""
    w, tau, h = _case(seed, K)
    r = rca.variance_ratio(w, tau, h, isf.all_signs(K))
    assert r.mean() == pytest.approx(1.0 + rca.hetero_ratio(w, tau, h), rel=1e-10)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 7), alpha=st.sampled_from((0.05, 0.2)))
def test_the_mean_statistic_sees_only_the_contributions(seed, K, alpha):
    """Rejections of |sum g w (m + s h)| depend on (w, tau, h) only through w m and w |h|: reweighting pairs while
    holding those fixed changes nothing. So the effective number of pairs that matters counts contributions w h,
    not weights."""
    w, tau, h = _case(seed, K)
    c = np.random.default_rng(seed + 1).lognormal(0, 1, K)
    m = tau - w @ tau
    w2 = c * w / np.sum(c * w)
    scale = np.sum(c * w)
    h2 = h * scale / c
    tau2 = 3.0 + m * scale / c
    assert np.allclose(w2 * (tau2 - w2 @ tau2), w * m)
    assert np.array_equal(rca.rejections(w, tau, h, "mean", alpha), rca.rejections(w2, tau2, h2, "mean", alpha))


def test_the_toy_sets_its_dials():
    w, tau, h = rca.toy(8, 0.7, 0.5)
    assert w.sum() == pytest.approx(1.0) and w[0] == 0.7 and np.allclose(w[1:], 0.3 / 7)
    assert (tau - w @ tau)[0] == pytest.approx(0.5)
    assert np.all(h == 1.0)


def test_equal_contributions_cover_at_every_heterogeneity():
    """Rung 2, first dial off: with eight pairs at equal weight and imbalance, no heterogeneity drops the cover."""
    for r in (0, 0.25, 0.5, 1, 1.5, 3):
        w, tau, h = rca.toy(8, 1 / 8, r)
        assert 1 - rca.rejections(w, tau, h, "mean").mean() >= 0.95


def test_a_dominant_pair_off_the_average_by_its_imbalance_halves_the_cover():
    """Rung 2, both dials on: pair 1 at weight 0.9 with m_1 = 0.5 h_1, and the studentized statistic fails at
    m_1 = h_1 the same way."""
    w, tau, h = rca.toy(8, 0.9, 0.5)
    assert 1 - rca.rejections(w, tau, h, "mean").mean() == pytest.approx(0.5)
    w, tau, h = rca.toy(8, 0.9, 1.0)
    assert 1 - rca.rejections(w, tau, h, "t_loo").mean() == pytest.approx(0.5)


def test_a_dominant_pair_at_the_average_is_exact():
    """Rung 2, second dial off: m = 0 is the sharp null, exact at any dominance."""
    w, tau, h = rca.toy(8, 0.9, 0.0)
    assert 1 - rca.rejections(w, tau, h, "mean").mean() >= 0.95


def test_rejections_fall_on_coins_whose_flips_are_narrower_than_the_estimate():
    w, tau, h = rca.toy(8, 0.7, 0.5)
    rej = rca.rejections(w, tau, h, "mean")
    r = rca.variance_ratio(w, tau, h, isf.all_signs(8))
    assert rej.any() and np.all(r[rej] < 1.0)


def test_contribution_pairs_counts_equal_and_single_contributions():
    assert rca.contribution_pairs(np.full(5, 0.2), np.ones(5)) == pytest.approx(5.0)
    assert rca.contribution_pairs(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert rca.hetero_ratio(np.full(3, 1 / 3), np.full(3, 2.0), np.ones(3)) == 0.0
