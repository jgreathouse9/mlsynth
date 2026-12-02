"""PANGEO's interval from inverting the sign-flip test.

The sign-flip test of the hypothesis that every pair's effect is theta compares |sum_k w_k (d_k - theta)| with
|sum_k w_k s_k (d_k - theta)| over the sign patterns s. With A_s = sum_k w_k s_k d_k and B_s = sum_k w_k s_k, the
pattern counts toward the p-value when (A_s - theta B_s)^2 >= (att - theta)^2, a quadratic inequality in theta, so the
set of thetas the test does not reject is found exactly from the roots (`effects._inverted_interval`), with no grid
and no bisection (CLAUDE.md invariant 8). Every pattern's set holds the estimate, so the accepted set is one interval
whose ends are order statistics of the roots. The interval is the measured choice of PANGEO_ROADMAP.md, phase 5f, item 2:
coverage 0.947 to 0.952 under a constant effect at every weight spread (benchmarks/studies/supergeo/
inference_signflip.py).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import effects


def _case(seed, K):
    rng = np.random.default_rng(seed)
    w = rng.gamma(0.8, 1.0, K) + 1e-3
    return rng.normal(size=K) * 2.0 + 0.5, w / w.sum()


def _signs(K):
    return np.array(list(itertools.product((-1.0, 1.0), repeat=K)))


def _p(d, w, theta, signs):
    """The p-value by brute force: the share of patterns whose statistic reaches the observed one."""
    x = d - theta
    T = np.abs(signs @ (w * x))
    return float(np.mean(T >= abs(float(w @ x)) - 1e-12))


def _breaks(d, w, signs):
    A, B, att = signs @ (w * d), signs @ w, float(w @ d)
    out = []
    for a_s, b_s in zip(A, B):
        qa, qb, qc = b_s ** 2 - 1.0, -2.0 * (a_s * b_s - att), a_s ** 2 - att ** 2
        if abs(qa) > 1e-12:
            disc = qb * qb - 4 * qa * qc
            if disc >= 0:
                out += list(np.roots([qa, qb, qc]).real)
        elif abs(qb) > 1e-12:
            out.append(-qc / qb)
    return np.array(out)


# --- unit and property: the closed form is the test's acceptance set ---------------------------------------------

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9),
       alpha=st.sampled_from([0.05, 0.1, 0.125, 0.2, 0.25, 0.3, 0.5]))
def test_the_interval_is_the_set_the_test_accepts(seed, K, alpha):
    """Including levels that are multiples of 1 / 2^K, where a p-value equal to alpha must be rejected."""
    d, w = _case(seed, K)
    signs = _signs(K)
    lo, hi = effects._inverted_interval(d, w, signs, alpha)
    br = _breaks(d, w, signs)
    span = float(np.ptp(d)) + 1.0
    grid = np.linspace(float(w @ d) - 6 * span, float(w @ d) + 6 * span, 801)
    for th in grid:
        if br.size and np.min(np.abs(br - th)) < 1e-7 * span:
            continue                                              # on a breakpoint the two sides may disagree
        assert (_p(d, w, th, signs) > alpha) == (lo <= th <= hi), (th, lo, hi)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9), alpha=st.sampled_from([0.05, 0.1, 0.2]))
def test_the_estimate_is_always_inside(seed, K, alpha):
    d, w = _case(seed, K)
    lo, hi = effects._inverted_interval(d, w, _signs(K), alpha)
    assert lo <= float(w @ d) <= hi


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 8), shift=st.floats(-50, 50), c=st.floats(0.01, 100))
def test_the_interval_moves_with_the_data(seed, K, shift, c):
    """Shifting every contrast by shift and scaling by c maps the interval the same way."""
    d, w = _case(seed, K)
    signs = _signs(K)
    lo, hi = effects._inverted_interval(d, w, signs, 0.1)
    lo2, hi2 = effects._inverted_interval(c * d + shift, w, signs, 0.1)
    for a, b in ((lo, lo2), (hi, hi2)):
        if np.isfinite(a):
            assert b == pytest.approx(c * a + shift, rel=1e-8, abs=1e-8 * (1 + abs(shift)))
        else:
            assert b == a


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 10), alpha=st.sampled_from([0.05, 0.1]))
def test_zero_is_outside_exactly_when_the_test_of_no_effect_rejects(seed, K, alpha):
    d, w = _case(seed, K)
    signs = _signs(K)
    lo, hi = effects._inverted_interval(d, w, signs, alpha)
    if np.min(np.abs(_breaks(d, w, signs))) > 1e-9:
        assert (lo <= 0.0 <= hi) == (_p(d, w, 0.0, signs) > alpha)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 9), drawn=st.integers(1, 40))
def test_every_patterns_counting_set_holds_the_estimate(seed, K, drawn):
    """The fact the closed form rests on: f_s(att) = (A_s - att B_s)^2 >= 0 for any pattern, drawn or not, so every
    pattern counts at the estimate and the p-value there is one."""
    d, w = _case(seed, K)
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(drawn, K))
    assert _p(d, w, float(w @ d), signs) == 1.0


def test_a_level_of_one_or_more_rejects_everywhere_but_the_estimate():
    d, w = _case(3, 6)
    att = float(w @ d)
    assert effects._inverted_interval(d, w, _signs(6), 1.0) == (att, att)


def test_a_tie_at_the_level_is_rejected():
    """At K = 3 and alpha = 0.25 the p-value outside the inner ring is 2/8 = alpha: rejected, so bounded."""
    d, w = _case(5, 3)
    signs = _signs(3)
    lo, hi = effects._inverted_interval(d, w, signs, 0.25)
    assert np.isfinite(lo) and np.isfinite(hi)
    assert _p(d, w, hi + 1e-6 * (1 + abs(hi)), signs) <= 0.25 < _p(d, w, hi, signs)


# --- edge -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("K", [1, 2, 3, 4, 5])
def test_with_too_few_pairs_for_the_level_the_interval_is_the_whole_line(K):
    """The two patterns +s and -s of the identity always count, so p >= 2 / 2^K > 0.05 for K <= 5."""
    d, w = _case(1, K)
    lo, hi = effects._inverted_interval(d, w, _signs(K), 0.05)
    assert lo == -np.inf and hi == np.inf


def test_six_pairs_give_a_bounded_interval_at_five_percent():
    d, w = _case(2, 6)
    lo, hi = effects._inverted_interval(d, w, _signs(6), 0.05)
    assert np.isfinite(lo) and np.isfinite(hi)


def test_equal_contrasts_give_the_point_or_the_line():
    w = np.full(8, 1 / 8)
    lo, hi = effects._inverted_interval(np.full(8, 3.0), w, _signs(8), 0.05)
    assert lo == pytest.approx(3.0) and hi == pytest.approx(3.0)


# --- end to end: the result carries it ------------------------------------------------------------------------------

def _recs(d, w):
    return [{"YT_pre": np.zeros(3), "YC_pre": np.zeros(3), "YT_post": np.full(2, x), "YC_post": np.zeros(2),
             "weight": float(v)} for x, v in zip(d, w)]


def test_the_randomization_result_reports_the_interval_and_agrees_with_its_p_value():
    d, w = _case(7, 9)
    r = effects._randomization_inference("program", _recs(d, w), 0.1, rng=np.random.default_rng(0))
    lo, hi = effects._inverted_interval(d, w, _signs(9), 0.1)
    assert r.ci_lower_inverted == pytest.approx(lo) and r.ci_upper_inverted == pytest.approx(hi)
    assert (r.ci_lower_inverted <= 0.0 <= r.ci_upper_inverted) == (r.p_permutation > 0.1)


def test_many_pairs_use_the_drawn_patterns_for_both_the_p_value_and_the_interval():
    d, w = _case(3, 20)
    r = effects._randomization_inference("program", _recs(d, w), 0.05, rng=np.random.default_rng(0))
    assert not r.exact and np.isfinite(r.ci_lower_inverted) and np.isfinite(r.ci_upper_inverted)
    assert r.ci_lower_inverted < r.att < r.ci_upper_inverted


def test_the_summary_table_shows_the_interval():
    import pandas as pd
    d, w = _case(4, 8)
    r = effects._randomization_inference("program", _recs(d, w), 0.05, rng=np.random.default_rng(0))
    eff = effects.PangeoEffects(program=None, arms={}, pair_att={}, n_post=2, weighted=False, alpha=0.05,
                                randomization={"program": r})
    t = eff.randomization_summary()
    assert isinstance(t, pd.DataFrame)
    assert t.loc["program", "ci_lower_inverted"] == r.ci_lower_inverted
    assert t.loc["program", "ci_upper_inverted"] == r.ci_upper_inverted
