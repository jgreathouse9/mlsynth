"""PANGEO's augmented DiD inference from the coins (PANGEO_ROADMAP.md, phase 5f, item 4: the `/rca` of the ADID
intervals' size of 0.07 to 0.16).

The ladder (the PR body carries the whole of it):

- The time-series interval of Li and Van den Bulte (Proposition 3.1, Appendix A.1) rejected a true null of no effect
  7 to 16% of the time at 5% on designed panels. Three causes, each measured against a 20,000-period oracle of the
  population projection: the z critical value where the paper prescribes t(T1 - 2) for small samples (p. 7), with
  the HAC's small-sample bias on regression residuals; serial correlation left in the error by imperfect loading
  matches, which 52 pre-period residuals cannot estimate; and the design chosen on the same window the regression is
  fitted on, so the pre-period residuals understate the post-period error by 19 to 31%.
- The last two are not defects of the variance formula: the pre-period does not carry the information. The coins
  do. The design is fixed before them, so a sign-flip test whose statistic is the ADID estimate, refitted under each
  coin outcome, has its nominal size whatever the selection or the serial correlation (Ritzwoller, Romano and
  Shaikh, arXiv 2406.09521v2, Theorem 2.1, for any statistic). Measured: 0.037 to 0.056 against 0.075 to 0.127.

Under the hypothesis that every pair's effect is theta, the treated half's post-period values carry theta. A flip s
keeps pair k's assignment (s_k = +1) or swaps its halves. The pre-period fit does not depend on theta, so the flipped
estimate is linear in theta, att_s(theta) = a_s + b_s theta with b_s = -u_s + (1 - u_s) c_s, u_s the weight share
kept and c_s the flipped fit's control coefficient (1 for plain DiD). Each pattern counts on a quadratic inequality,
and the interval comes from its roots (`effects._adid_flip_inference`).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import effects

N_PRE, N_POST = 12, 4


def _signs(K):
    return np.array(list(itertools.product((1.0, -1.0), repeat=K)))       # identity first


def _pairs(seed, K, *, level=0.0, spread=1.0):
    """K pairs' half paths (K, T) with a shared factor and pair-specific loadings, so the ADID slope is not 1."""
    rng = np.random.default_rng(seed)
    T = N_PRE + N_POST
    f = np.cumsum(rng.normal(size=T)) * 0.5
    A = level + rng.normal(1.0, spread, (K, 1)) * f + rng.normal(size=(K, T))
    B = level + rng.normal(1.0, spread, (K, 1)) * f + rng.normal(size=(K, T))
    w = rng.gamma(1.0, 1.0, K) + 0.1
    return A, B, w / w.sum()


def _att(A, B, w, keep, theta=0.0, treated=None, augment=True, trend=True):
    """The ADID estimate by its own definition: halves picked by ``keep``, theta taken off the post-period of the
    halves ``treated`` (the actually treated ones, as booleans: True = A treated)."""
    A = A.copy(); B = B.copy()
    if treated is not None:
        A[treated, N_PRE:] -= theta
        B[~treated, N_PRE:] -= theta
    YT = np.where(keep[:, None], A, B); YC = np.where(keep[:, None], B, A)
    return effects._adid(w @ YT, w @ YC, N_PRE, N_POST, augment, trend, 0.05)["att"]


def _p_brute(A, B, w, signs, theta=0.0, augment=True, trend=True):
    """p-value of 'every effect is theta' with A treated in every pair, by refitting each flip."""
    treated = np.ones(len(w), bool)
    obs = abs(_att(A, B, w, treated, theta, treated, augment, trend))
    null = [abs(_att(A, B, w, s > 0, theta, treated, augment, trend)) for s in signs]
    return float(np.mean(np.asarray(null) >= obs - 1e-10))


def _infer(A, B, w, signs, alpha, augment=True, trend=True):
    return effects._adid_flip_inference(A, B, w, signs, N_PRE, augment, trend, alpha)


# --- unit: the p-value and the interval are the test's -----------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(2, 7), augment=st.booleans())
def test_the_p_value_is_the_share_of_refitted_flips_at_least_as_far_out(seed, K, augment):
    A, B, w = _pairs(seed, K)
    s = _signs(K)
    out = _infer(A, B, w, s, 0.1, augment=augment)
    assert out.p_value == pytest.approx(_p_brute(A, B, w, s, augment=augment))


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(3, 7), alpha=st.sampled_from([0.1, 0.125, 0.2, 0.25, 0.3]),
       augment=st.booleans())
def test_the_interval_is_the_set_of_effects_the_test_accepts(seed, K, alpha, augment):
    """Brute force on a grid: theta is inside exactly when the refitted test of theta does not reject. Levels that
    are multiples of 1 / 2^K put p-values on the level, where the test rejects."""
    A, B, w = _pairs(seed, K)
    s = _signs(K)
    out = _infer(A, B, w, s, alpha, augment=augment)
    span = float(np.ptp(A[:, N_PRE:] - B[:, N_PRE:])) + 1.0
    grid = np.linspace(out.att - 4 * span, out.att + 4 * span, 161)
    for th in grid:
        if np.min(np.abs(out.breakpoints - th)) < 1e-7 * span:
            continue                                                       # the two sides of a root may differ
        accepted = _p_brute(A, B, w, s, th, augment=augment) > alpha
        if out.is_interval:
            assert accepted == (out.ci_lower <= th <= out.ci_upper), (th, out.ci_lower, out.ci_upper)
        else:
            assert accepted <= (out.ci_lower <= th <= out.ci_upper)        # the bounds are the outermost points


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 8), alpha=st.sampled_from([0.05, 0.1, 0.2]))
def test_the_estimate_is_always_inside(seed, K, alpha):
    A, B, w = _pairs(seed, K)
    out = _infer(A, B, w, _signs(K), alpha)
    assert out.ci_lower <= out.att <= out.ci_upper


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 8), delta=st.floats(-20, 20))
def test_an_effect_on_the_treated_halves_moves_the_interval_by_itself(seed, K, delta):
    A, B, w = _pairs(seed, K)
    s = _signs(K)
    a = _infer(A, B, w, s, 0.1)
    A2 = A.copy(); A2[:, N_PRE:] += delta
    b = _infer(A2, B, w, s, 0.1)
    assert b.att == pytest.approx(a.att + delta, abs=1e-8)
    assert b.p_value == a.p_value or delta != 0.0
    for x, y in ((a.ci_lower, b.ci_lower), (a.ci_upper, b.ci_upper)):
        assert y == x + delta if not np.isfinite(x) else y == pytest.approx(x + delta, abs=1e-7 * (1 + abs(x)))


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 8), alpha=st.sampled_from([0.05, 0.1, 0.2]))
def test_zero_is_inside_exactly_when_the_test_of_no_effect_does_not_reject(seed, K, alpha):
    A, B, w = _pairs(seed, K)
    out = _infer(A, B, w, _signs(K), alpha)
    if out.is_interval and np.min(np.abs(out.breakpoints)) > 1e-9:
        assert (out.ci_lower <= 0.0 <= out.ci_upper) == (out.p_value > alpha)


# --- the incident: the test holds its level on a designed panel ---------------------------------------------------

@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(3, 6), alpha=st.sampled_from([0.1, 0.2]))
def test_over_every_coin_outcome_the_test_rejects_a_true_null_at_most_alpha(seed, K, alpha):
    """Rung 3. The pairs are fixed before the coins (here: any fixed halves, however chosen), every coin outcome is
    equally likely, there is no effect, and the reference set is every flip. Then P(p <= alpha) <= alpha exactly,
    whatever the regression's fit: the property the time-series interval lacked on designed panels."""
    A, B, w = _pairs(seed, K, spread=2.0)
    s = _signs(K)
    rejected = 0
    for coins in s:                                    # each coin outcome in turn is the one observed
        keep = coins > 0
        T = np.where(keep[:, None], A, B); C = np.where(keep[:, None], B, A)
        rejected += _infer(T, C, w, s, alpha).p_value <= alpha
    assert rejected / len(s) <= alpha + 1e-12


# --- edge -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("K", [1, 2, 3, 4])
def test_too_few_pairs_for_the_level_give_the_whole_line(K):
    """At most 16 patterns: the identity alone is a share of at least 1/16 > 0.05."""
    A, B, w = _pairs(1, K)
    out = _infer(A, B, w, _signs(K), 0.05)
    assert out.ci_lower == -np.inf and out.ci_upper == np.inf and out.p_value > 0.05


def test_plain_did_uses_a_control_coefficient_of_one():
    A, B, w = _pairs(5, 6)
    s = _signs(6)
    out = _infer(A, B, w, s, 0.1, augment=False, trend=False)
    assert out.p_value == pytest.approx(_p_brute(A, B, w, s, augment=False, trend=False))


def test_identical_halves_give_a_p_value_of_one():
    A, _, w = _pairs(2, 5)
    assert _infer(A, A.copy(), w, _signs(5), 0.1).p_value == 1.0


def test_a_disconnected_accepted_set_is_reported_and_its_hole_is_rejected():
    """When some flipped fit has |b_s| > 1 its pattern counts on two rays, and the accepted set can have a hole: a
    theta between the bounds that the test rejects (found by search: 967 of 9,000 random cases)."""
    A, B, w = _pairs(1, 5, spread=2.0)
    s = _signs(5)
    out = _infer(A, B, w, s, 0.1)
    assert not out.is_interval
    pts = out.breakpoints
    mids = 0.5 * (pts[1:] + pts[:-1])
    inside = mids[(mids > out.ci_lower) & (mids < out.ci_upper)]
    assert any(_p_brute(A, B, w, s, th) <= 0.1 for th in inside)


def test_a_reference_of_the_identity_alone_accepts_every_effect():
    A, B, w = _pairs(2, 4)
    out = _infer(A, B, w, np.ones((1, 4)), 0.5)
    assert out.p_value == 1.0 and out.ci_lower == -np.inf and out.ci_upper == np.inf and out.is_interval


# --- end to end: the reported ADID inference is the flip test's ------------------------------------------------------

def _recs(A, B, w):
    return [{"YT_pre": a[:N_PRE], "YC_pre": b[:N_PRE], "YT_post": a[N_PRE:], "YC_post": b[N_PRE:], "weight": float(v)}
            for a, b, v in zip(A, B, w)]


def test_the_level_estimate_reports_the_flip_test_and_keeps_the_time_series_se():
    A, B, w = _pairs(7, 9)
    est = effects._aggregate("program", _recs(A, B, w), 0.1, True, True, rng=np.random.default_rng(0))
    out = _infer(A, B, w, _signs(9), 0.1)
    assert est.att == pytest.approx(out.att)
    assert est.p_value == pytest.approx(out.p_value)
    assert est.ci_lower == pytest.approx(out.ci_lower) and est.ci_upper == pytest.approx(out.ci_upper)
    assert est.ci_is_interval == out.is_interval and est.exact and est.n_perm == 2 ** 9
    ts = effects._adid(w @ A, w @ B, N_PRE, N_POST, True, True, 0.1)
    assert est.se == pytest.approx(ts["se"])
    # A percent of the size of the level: this panel's level is near zero and its baseline negative, where the
    # signed form gave a lower end above the upper one (test_pangeo_negative_level.py).
    assert est.ci_lower_pct == pytest.approx(est.ci_lower / abs(est.baseline) * 100.0)
    assert est.ci_lower_pct <= est.att_pct <= est.ci_upper_pct


def test_many_pairs_draw_the_patterns_and_still_hold_the_estimate():
    A, B, w = _pairs(3, 18)
    est = effects._aggregate("program", _recs(A, B, w), 0.05, True, True, rng=np.random.default_rng(0))
    assert not est.exact and est.n_perm == 20_000
    assert est.ci_lower <= est.att <= est.ci_upper and 0.0 < est.p_value <= 1.0


def test_the_drawn_patterns_are_seeded():
    A, B, w = _pairs(3, 18)
    a = effects._aggregate("program", _recs(A, B, w), 0.05, True, True, rng=np.random.default_rng(4))
    b = effects._aggregate("program", _recs(A, B, w), 0.05, True, True, rng=np.random.default_rng(4))
    assert (a.p_value, a.ci_lower, a.ci_upper) == (b.p_value, b.ci_lower, b.ci_upper)


def test_drawn_patterns_hold_the_observed_assignment_so_p_never_falls_below_one_over_their_count():
    """Remark 2.1: the Monte Carlo test keeps its level when the identity is among the patterns, which floors the
    p-value at 1 / n_perm. A large effect puts the observed estimate beyond every drawn flip."""
    A, B, w = _pairs(3, 18)
    A = A.copy(); A[:, N_PRE:] += 1e3
    est = effects._aggregate("program", _recs(A, B, w), 0.05, True, True, rng=np.random.default_rng(0))
    assert not est.exact and est.p_value == pytest.approx(1.0 / est.n_perm)
