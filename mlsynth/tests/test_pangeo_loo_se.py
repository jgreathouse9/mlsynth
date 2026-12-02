"""PANGEO's leave-one-out standard error and the effective number of pairs (PANGEO_ROADMAP.md, phase 5f, item 3).

Pair k's contrast d_k = tau_k + s_k h_k, with one fair coin s_k per pair and weights w_k fixed before the coins. The
leave-one-out variance centres each contrast on the weighted mean of the other pairs,

    V = sum_k w_k^2 (d_k - m_k)^2,   m_k = sum_{j != k} w_j d_j / sum_{j != k} w_j,

whose expectation over the coins is the variance of att = sum_k w_k d_k plus non-negative terms, for any weights
(the derivation and its exact-enumeration test are in benchmarks/studies/supergeo/inference_se.py). The matched-pair
variance it replaces in the t interval is below the variance in expectation when the weights are unequal. The
effective number of pairs is 1 / sum_k w_k^2; below `effects.FEW_EFFECTIVE_PAIRS` the leave-one-out t interval
covered 0.914 to 0.939 in the study's medians (inference_se_results/coverage.log), so the fit warns and points to the
inverted sign-flip interval.
"""
from __future__ import annotations

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import effects
from mlsynth.utils.pangeo_helpers.structures import PangeoFewPairsWarning


def _case(seed, K, shape=0.8):
    rng = np.random.default_rng(seed)
    w = rng.gamma(shape, 1.0, K) + 1e-3
    return rng.normal(size=K) * 2.0 + 0.5, w / w.sum()


def _recs(d, w):
    return [{"YT_pre": np.zeros(3), "YC_pre": np.zeros(3), "YT_post": np.full(2, x), "YC_post": np.zeros(2),
             "weight": float(v)} for x, v in zip(d, w)]


def _ri(d, w, alpha=0.05):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoFewPairsWarning)
        return effects._randomization_inference("program", _recs(d, w), alpha, rng=np.random.default_rng(0))


def _loo_exact(d, w):
    """The variance in exact rational arithmetic, from its definition."""
    d = [Fraction(float(x)) for x in d]
    w = [Fraction(float(x)) for x in w]
    tot = Fraction(0)
    for k in range(len(d)):
        rest = sum(w[j] for j in range(len(d)) if j != k)
        m = sum(w[j] * d[j] for j in range(len(d)) if j != k) / rest
        tot += w[k] ** 2 * (d[k] - m) ** 2
    return tot


# --- unit -----------------------------------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 12))
def test_the_variance_is_its_definition(seed, K):
    d, w = _case(seed, K)
    assert effects._loo_variance(d, w) == pytest.approx(float(_loo_exact(d, w)), rel=1e-12)


def test_the_variance_holds_its_digits_at_a_large_level_and_a_dominant_pair():
    """Invariant 9: the other pairs' mean is summed directly, not formed as (att - w_k d_k) / (1 - w_k), which
    cancels when one pair carries nearly all the weight and the contrasts sit at a large level."""
    d = 1e8 + np.array([0.0, 1.0, -2.0, 0.5, 3.0])
    w = np.array([1.0 - 4e-9, 1e-9, 1e-9, 1e-9, 1e-9])
    w = w / w.sum()
    exact = float(_loo_exact(d, w))
    assert effects._loo_variance(d, w) == pytest.approx(exact, rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 12), shift=st.floats(-1e3, 1e3), c=st.floats(0.01, 100))
def test_the_standard_error_ignores_a_shift_and_scales_with_the_data(seed, K, shift, c):
    d, w = _case(seed, K)
    v = effects._loo_variance(d, w)
    assert effects._loo_variance(d + shift, w) == pytest.approx(v, rel=1e-8, abs=1e-12 * (1 + shift * shift))
    assert effects._loo_variance(c * d, w) == pytest.approx(c * c * v, rel=1e-10)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 7), het=st.floats(0, 3))
def test_its_expectation_over_the_coins_covers_the_variance(seed, K, het):
    """For any weights fixed before the coins, E[V] >= Var(att), by enumerating every coin outcome."""
    rng = np.random.default_rng(seed)
    w = rng.gamma(0.5, 1.0, K) + 1e-3
    w /= w.sum()
    tau = 1.0 + het * rng.normal(size=K)
    h = rng.normal(size=K) * 2.0
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=K)))
    mean_v = np.mean([effects._loo_variance(tau + s * h, w) for s in signs])
    assert mean_v >= float(np.sum(w ** 2 * h ** 2)) * (1 - 1e-12)


def test_at_equal_weights_it_is_the_matched_pair_variance_times_k_over_k_minus_one():
    d, _ = _case(3, 8)
    w = np.full(8, 1 / 8)
    att = float(w @ d)
    paired = np.sum(w ** 2 * (d - att) ** 2) * 8 / 7
    assert effects._loo_variance(d, w) == pytest.approx(paired * 8 / 7)


def test_the_result_reports_the_standard_error_the_interval_and_the_effective_pairs():
    d, w = _case(11, 9)
    r = _ri(d, w, alpha=0.1)
    from scipy.stats import t
    assert r.se_loo == pytest.approx(np.sqrt(effects._loo_variance(d, w)))
    assert r.n_effective == pytest.approx(1.0 / np.sum(w ** 2))
    q = t.ppf(0.95, 8)
    assert r.ci_lower == pytest.approx(r.att - q * r.se_loo)
    assert r.ci_upper == pytest.approx(r.att + q * r.se_loo)
    att = float(w @ d)
    assert r.se_pair == pytest.approx(np.sqrt(np.sum(w ** 2 * (d - att) ** 2) * 9 / 8))


def test_the_summary_table_shows_the_new_columns():
    d, w = _case(4, 8)
    r = _ri(d, w)
    eff = effects.PangeoEffects(program=None, arms={}, pair_att={}, n_post=2, weighted=False, alpha=0.05,
                                randomization={"program": r})
    t = eff.randomization_summary()
    assert t.loc["program", "se_loo"] == r.se_loo
    assert t.loc["program", "n_effective"] == r.n_effective


# --- the warning ----------------------------------------------------------------------------------------------------

def test_few_effective_pairs_warn_and_name_the_level_and_the_inverted_interval():
    d, w = _case(1, 6)
    with pytest.warns(PangeoFewPairsWarning, match=r"'program'.*effective.*ci_lower_inverted"):
        effects._randomization_inference("program", _recs(d, w), 0.05, rng=np.random.default_rng(0))


def test_many_equal_pairs_do_not_warn():
    K = effects.FEW_EFFECTIVE_PAIRS
    d, _ = _case(1, K)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PangeoFewPairsWarning)
        effects._randomization_inference("program", _recs(d, np.full(K, 1.0)), 0.05, rng=np.random.default_rng(0))


def test_many_pairs_with_unequal_weights_warn_on_the_effective_count_not_the_count():
    K = 3 * effects.FEW_EFFECTIVE_PAIRS
    d, _ = _case(1, K)
    w = np.ones(K)
    w[0] = 10.0 * K                                  # one pair carries most of the weight
    assert 1.0 / np.sum((w / w.sum()) ** 2) < effects.FEW_EFFECTIVE_PAIRS
    with pytest.warns(PangeoFewPairsWarning):
        effects._randomization_inference("program", _recs(d, w), 0.05, rng=np.random.default_rng(0))


# --- edge -----------------------------------------------------------------------------------------------------------

def test_one_pair_has_no_standard_error():
    r = _ri(np.array([2.0]), np.array([1.0]))
    assert np.isnan(r.se_loo) and np.isnan(r.ci_lower) and np.isnan(r.ci_upper)
    assert r.n_effective == pytest.approx(1.0)


def test_one_pair_carrying_all_the_weight_has_no_standard_error():
    """The other pairs have no weight, so the pair has no mean to be centred on."""
    assert np.isnan(effects._loo_variance(np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 0.0])))


def test_a_pair_without_weight_adds_nothing():
    d, w = _case(5, 5)
    w0 = np.append(w, 0.0)
    assert effects._loo_variance(np.append(d, 1e6), w0) == pytest.approx(effects._loo_variance(d, w), rel=1e-10)


def test_equal_contrasts_have_zero_standard_error():
    assert effects._loo_variance(np.full(5, 3.0), np.full(5, 0.2)) == 0.0
