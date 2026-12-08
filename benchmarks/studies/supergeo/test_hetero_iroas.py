"""Tests for ``hetero_iroas``: the heavy-up, the two estimators on every draw, and the bias identities of Chen,
Doudchenko, Jiang, Stein and Ying (2023, section 2.2, eq. (hetero_error))."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import hetero_iroas as hi
from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match


def _panel(K: int, seed: int = 0, *, q: int = 1):
    """K groups of halves with ``q`` geos each, positive spend, noisy responses."""
    rng = np.random.default_rng(seed)
    n = 2 * q * K
    groups = [(np.arange(2 * q * k, 2 * q * k + q), np.arange(2 * q * k + q, 2 * q * (k + 1))) for k in range(K)]
    S = rng.uniform(1.0, 5.0, n)
    Z = rng.normal(0.0, 3.0, n)
    return groups, Z, S


def _equal_spend(groups, S):
    """Spend equal across each group's halves, so r is the same on every draw."""
    S = S.copy()
    for a, b in groups:
        S[b] = S[a].sum() / len(b)
    return S


# --- smoke -------------------------------------------------------------------------------------------------------

def test_simulate_returns_finite_estimates_of_the_right_shape():
    groups, Z, S = _panel(12)
    theta = hi.theta_size(np.abs(Z) + 1.0, 0.2)
    out = hi.simulate(groups, Z, S, theta, 10.0, draws=50, seed=0)
    assert out["empirical"].shape == (50,) and np.all(np.isfinite(out["empirical"]))
    for rule in ("paper", "reference"):
        t = out["trimmed"][rule]
        assert t["estimate"].shape == (50,) and np.all(np.isfinite(t["estimate"]))
        assert np.all(t["lower"] <= t["estimate"]) and np.all(t["estimate"] <= t["upper"])
        assert np.all(t["trimmed"] >= 0)
    assert np.isfinite(out["target"])


# --- units: the effect models and the target ---------------------------------------------------------------------

def test_theta_size_is_one_at_c_zero_and_rises_with_size():
    Z = np.array([1.0, 2.0, 3.0, 6.0])
    assert np.array_equal(hi.theta_size(Z, 0.0), np.ones(4))
    th = hi.theta_size(Z, 0.2)
    assert np.all(np.diff(th) > 0)
    assert th == pytest.approx(1.0 + 0.2 * Z / Z.mean())


def test_theta_uniform_stays_in_its_band_and_is_seeded():
    a = hi.theta_uniform(500, 0.25, seed=3)
    assert np.all(a >= 0.75) and np.all(a <= 1.25)
    assert np.array_equal(a, hi.theta_uniform(500, 0.25, seed=3))
    assert not np.array_equal(a, hi.theta_uniform(500, 0.25, seed=4))


def test_the_target_is_the_spend_weighted_mean():
    theta, S = np.array([1.0, 3.0]), np.array([3.0, 1.0])
    assert hi.target_iroas(theta, S) == pytest.approx(1.5)


# --- units: the draws ---------------------------------------------------------------------------------------------

def test_every_coin_pattern_when_they_fit_in_the_draws():
    A = hi.coins(4, draws=100, seed=0)
    assert A.shape == (16, 4)
    assert {tuple(r) for r in A} == set(itertools.product((-1, 1), repeat=4))


def test_sampled_coins_are_seeded_and_fair_in_shape():
    A = hi.coins(20, draws=300, seed=1)
    assert A.shape == (300, 20) and set(np.unique(A)) == {-1, 1}
    assert np.array_equal(A, hi.coins(20, draws=300, seed=1))


@settings(max_examples=60, deadline=None)
@given(K=st.integers(1, 9), q=st.integers(1, 2), seed=st.integers(0, 10_000), B=st.floats(0.5, 1e4))
def test_the_spend_change_is_the_budget_on_every_draw(K, q, seed, B):
    groups, Z, S = _panel(K, seed, q=q)
    y, x = hi.contrasts(groups, hi.coins(K, draws=64, seed=seed), Z, S, np.ones_like(S), B)
    assert np.allclose(x.sum(axis=1), B, rtol=1e-12)
    assert np.all(x > 0)


# --- invariants: the error decomposition --------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(K=st.integers(1, 9), q=st.integers(1, 2), seed=st.integers(0, 10_000), c=st.floats(0.0, 1.0))
def test_the_ratio_error_is_the_match_error_plus_the_heterogeneity_error(K, q, seed, c):
    """theta_hat - theta = (1/B) sum_k A_k D_k + (1/B) sum_{treated} (theta_g - theta) dS_g, with theta the target
    over the geos in the design (eq. (hetero_error) with err_2 inside Z, the observed response)."""
    groups, Z, S = _panel(K, seed, q=q)
    theta = hi.theta_size(S, c)
    B = 7.0
    A = hi.coins(K, draws=40, seed=seed)
    y, x = hi.contrasts(groups, A, Z, S, theta, B)
    est = y.sum(axis=1) / B
    e1, e3 = hi.decompose(groups, A, Z, S, theta, B, hi.target_iroas(theta, S))
    assert np.allclose(est - hi.target_iroas(theta, S), e1 + e3, rtol=1e-9, atol=1e-9)


def test_with_no_noise_and_one_return_every_estimator_is_exact():
    groups, _, S = _panel(10)
    out = hi.simulate(groups, np.zeros_like(S), S, np.full(S.size, 2.5), 4.0, draws=30, seed=0)
    assert np.allclose(out["empirical"], 2.5)
    for rule in ("paper", "reference"):
        assert np.allclose(out["trimmed"][rule]["estimate"], 2.5)


@settings(max_examples=40, deadline=None)
@given(K=st.integers(1, 8), seed=st.integers(0, 10_000), c=st.floats(0.0, 1.0))
def test_over_every_coin_the_ratio_is_unbiased_when_every_geo_is_in(K, seed, c):
    """With each group's halves at equal spend, r is fixed, and the mean over all 2^K coin patterns of theta_hat is
    the target exactly: err_1 averages out and so does err_3 (eq. (hetero) of the paper)."""
    groups, Z, S = _panel(K, seed)
    S = _equal_spend(groups, S)
    theta = hi.theta_size(S, c)
    out = hi.simulate(groups, Z, S, theta, 3.0, draws=2 ** K, seed=0, rules=())
    assert out["empirical"].mean() == pytest.approx(out["target"], rel=1e-9)


def test_excluded_geos_bias_the_ratio_toward_the_kept_geos_return():
    """Drop groups: over all coins the ratio averages to the spend-weighted return of the geos kept, not the target
    over every geo, and the difference is the bias of section 2.2's "If some geos are excluded"."""
    groups, Z, S = _panel(8, 5)
    S = _equal_spend(groups, S)
    theta = hi.theta_size(S, 0.5)
    kept = groups[:5]
    out = hi.simulate(kept, Z, S, theta, 3.0, draws=2 ** 5, seed=0, rules=())
    idx = np.concatenate([np.concatenate(g) for g in kept])
    assert out["empirical"].mean() == pytest.approx(hi.target_iroas(theta[idx], S[idx]), rel=1e-9)
    assert out["target"] == pytest.approx(hi.target_iroas(theta, S))
    assert abs(out["empirical"].mean() - out["target"]) > 1e-3


# --- units: the trimmed fits and the summaries --------------------------------------------------------------------

def test_each_trimmed_row_is_the_library_fit_of_that_draw():
    groups, Z, S = _panel(9, 2)
    theta = hi.theta_size(S, 0.3)
    out = hi.simulate(groups, Z, S, theta, 5.0, draws=7, seed=4, level=0.8, max_trim_rate=0.2)
    y, x = hi.contrasts(groups, hi.coins(9, draws=7, seed=4), Z, S, theta, 5.0)
    for rule in ("paper", "reference"):
        for m in range(7):
            f = fit_trimmed_match(y[m], x[m], level=0.8, max_trim_rate=0.2, rule=rule)
            t = out["trimmed"][rule]
            assert t["estimate"][m] == f.estimate and t["lower"][m] == f.ci_lower and t["upper"][m] == f.ci_upper
            assert t["trimmed"][m] == f.trimmed_per_side


def test_summary_reports_bias_rmse_and_coverage():
    s = hi.summarize(np.array([1.0, 3.0]), 1.5, lower=np.array([0.0, 0.0]), upper=np.array([2.0, 1.0]))
    assert s["bias"] == pytest.approx(0.5)
    assert s["rmse"] == pytest.approx(np.sqrt((0.25 + 2.25) / 2))
    assert s["sd"] == pytest.approx(1.0)
    assert s["coverage"] == pytest.approx(0.5)
    assert "coverage" not in hi.summarize(np.array([1.0]), 1.0)


def test_design_exclusion_drops_the_most_distant_groups():
    groups = [(np.array([i]), np.array([i + 10])) for i in range(5)]
    cost = np.array([3.0, 9.0, 1.0, 7.0, 2.0])
    kept = hi.drop_most_distant(groups, cost, 2)
    assert [int(a[0]) for a, _ in kept] == [0, 2, 4]
    assert hi.drop_most_distant(groups, cost, 0) == groups


# --- edges --------------------------------------------------------------------------------------------------------

def test_one_group_gives_the_single_pair_ratio():
    groups, Z, S = _panel(1, 3)
    out = hi.simulate(groups, Z, S, np.ones(2), 2.0, draws=4, seed=0, rules=())
    assert out["empirical"].shape == (2,)        # both coins, exactly


def test_supergeo_halves_sum_their_geos():
    groups, Z, S = _panel(3, 1, q=2)
    A = np.array([[1, -1, 1]])
    y, x = hi.contrasts(groups, A, Z, S, np.ones_like(S), 6.0)
    a, b = groups[1]
    r = 6.0 / sum(S[(g[0] if s > 0 else g[1])].sum() for g, s in zip(groups, A[0]))
    assert y[0, 1] == pytest.approx(Z[b].sum() - Z[a].sum() + r * S[b].sum())
    assert x[0, 1] == pytest.approx(r * S[b].sum())


# --- failures -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("B", [0.0, -1.0, np.nan, np.inf])
def test_a_budget_that_is_not_positive_and_finite_is_refused(B):
    groups, Z, S = _panel(3)
    with pytest.raises(ValueError, match="budget"):
        hi.simulate(groups, Z, S, np.ones_like(S), B, draws=4, seed=0)


def test_mismatched_lengths_are_refused():
    groups, Z, S = _panel(3)
    with pytest.raises(ValueError, match="same length"):
        hi.simulate(groups, Z, S, np.ones(S.size - 1), 1.0, draws=4, seed=0)


def test_no_groups_and_empty_halves_are_refused():
    _, Z, S = _panel(3)
    with pytest.raises(ValueError, match="at least one group"):
        hi.simulate([], Z, S, np.ones_like(S), 1.0, draws=4, seed=0)
    with pytest.raises(ValueError, match="empty half"):
        hi.simulate([(np.array([0]), np.array([], int))], Z, S, np.ones_like(S), 1.0, draws=4, seed=0)


def test_a_treated_half_without_spend_is_refused():
    groups, Z, S = _panel(2)
    S[groups[0][0]] = 0.0
    with pytest.raises(ValueError, match="positive spend"):
        hi.simulate(groups, Z, S, np.ones_like(S), 1.0, draws=4, seed=0)


def test_dropping_every_group_is_refused():
    groups = [(np.array([0]), np.array([1]))]
    with pytest.raises(ValueError, match="keep at least one"):
        hi.drop_most_distant(groups, np.array([1.0]), 1)
    with pytest.raises(ValueError, match="cannot be negative"):
        hi.drop_most_distant(groups, np.array([1.0]), -1)
