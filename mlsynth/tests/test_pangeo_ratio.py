"""PANGEO's ratio outcome: incremental return on ad spend (PANGEO_ROADMAP.md, phase 5f, item 5).

Pair k's response contrast dY_k and spend contrast dS_k are within-pair difference-in-differences of the outcome and
of spend. The ratio is theta = sum_k w_k dY_k / sum_k w_k dS_k, weights fixed before the coins. Under the hypothesis
that every pair's incremental response is theta times its incremental spend, the adjusted contrasts dY_k - theta dS_k
carry no effect, so the sign-flip test on them is exact (Ritzwoller, Romano and Shaikh, Theorem 2.1), and the set of
thetas it does not reject is a confidence set for the ratio. With A_s = sum w s dY and C_s = sum w s dS, pattern s
counts when (A_s - theta C_s)^2 >= (A - theta C)^2, a quadratic in theta. Unlike the effect's interval, C_s^2 can
exceed C^2, so a pattern can count on two rays: the set can be unbounded, or have a hole, and the report says so.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import effects


def _signs(K):
    return np.array(list(itertools.product((1.0, -1.0), repeat=K)))


def _case(seed, K, *, spend=5.0, noise=1.0, theta=2.0):
    rng = np.random.default_rng(seed)
    w = rng.gamma(1.0, 1.0, K) + 0.1
    dS = spend + rng.normal(size=K)
    dY = theta * dS + noise * rng.normal(size=K)
    return dY, dS, w / w.sum()


def _p(dY, dS, w, theta, signs):
    x = w * (dY - theta * dS)
    return float(np.mean(np.abs(signs @ x) >= abs(x.sum()) - 1e-10 * (1 + np.abs(x).sum())))


def _ratio(dY, dS, w, signs, alpha):
    return effects._ratio_inference("program", dY, dS, w, signs, alpha)


# --- unit and property ----------------------------------------------------------------------------------------------

def test_the_ratio_is_incremental_response_over_incremental_spend():
    dY, dS, w = _case(0, 6)
    r = _ratio(dY, dS, w, _signs(6), 0.1)
    assert r.incremental_response == pytest.approx(w @ dY)
    assert r.incremental_spend == pytest.approx(w @ dS)
    assert r.iroas == pytest.approx((w @ dY) / (w @ dS))


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(3, 8), alpha=st.sampled_from([0.1, 0.125, 0.2, 0.25, 0.3]),
       spend=st.sampled_from([0.3, 1.0, 5.0]), noise=st.sampled_from([0.3, 1.0, 3.0]))
def test_the_set_is_the_ratios_the_test_accepts(seed, K, alpha, spend, noise):
    """Brute force on a grid, levels on multiples of 1 / 2^K included."""
    dY, dS, w = _case(seed, K, spend=spend, noise=noise)
    s = _signs(K)
    r = _ratio(dY, dS, w, s, alpha)
    span = 10.0 * (1.0 + abs(r.iroas))
    for th in np.linspace(r.iroas - span, r.iroas + span, 241):
        if r.breakpoints.size and np.min(np.abs(r.breakpoints - th)) < 1e-7 * span:
            continue
        accepted = _p(dY, dS, w, th, s) > alpha
        if r.is_interval:
            assert accepted == (r.ci_lower <= th <= r.ci_upper), (th, r.ci_lower, r.ci_upper)
        else:
            assert accepted <= (r.ci_lower <= th <= r.ci_upper)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 8), alpha=st.sampled_from([0.05, 0.1, 0.2]))
def test_the_estimate_is_always_inside(seed, K, alpha):
    dY, dS, w = _case(seed, K)
    r = _ratio(dY, dS, w, _signs(K), alpha)
    assert r.ci_lower <= r.iroas <= r.ci_upper


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 8), c=st.floats(0.01, 100.0), m=st.floats(0.01, 100.0))
def test_scaling_response_and_spend_scales_the_ratio_and_its_set(seed, K, c, m):
    dY, dS, w = _case(seed, K)
    s = _signs(K)
    a = _ratio(dY, dS, w, s, 0.1)
    b = _ratio(c * dY, m * dS, w, s, 0.1)
    assert b.iroas == pytest.approx(a.iroas * c / m, rel=1e-9)
    for x, y in ((a.ci_lower, b.ci_lower), (a.ci_upper, b.ci_upper)):
        assert y == x if not np.isfinite(x) else y == pytest.approx(x * c / m, rel=1e-7, abs=1e-9)
    assert (a.bounded, a.is_interval) == (b.bounded, b.is_interval)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 8), alpha=st.sampled_from([0.05, 0.1, 0.2]))
def test_a_ratio_of_zero_is_the_test_of_no_effect_on_the_response(seed, K, alpha):
    dY, dS, w = _case(seed, K, theta=float(np.random.default_rng(seed).choice([0.0, 0.3, 2.0])))
    s = _signs(K)
    r = _ratio(dY, dS, w, s, alpha)
    assert r.p_value == pytest.approx(_p(dY, dS, w, 0.0, s))
    if r.is_interval and (not r.breakpoints.size or np.min(np.abs(r.breakpoints)) > 1e-9):
        assert (r.ci_lower <= 0.0 <= r.ci_upper) == (r.p_value > alpha)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 8), alpha=st.sampled_from([0.1, 0.2, 0.3]),
       spend=st.sampled_from([0.05, 0.3, 1.0, 5.0]))
def test_the_set_is_unbounded_exactly_when_spend_alone_cannot_be_told_from_its_flips(seed, K, alpha, spend):
    """Far from the estimate a pattern counts when |C_s| >= |C| (the theta^2 terms dominate), so the set reaches
    infinity when more than alpha of the patterns move spend at least as much as the observed assignment."""
    dY, dS, w = _case(seed, K, spend=spend)
    s = _signs(K)
    r = _ratio(dY, dS, w, s, alpha)
    C, Cs = w @ dS, s @ (w * dS)
    if np.mean(np.abs(Cs) > abs(C) * (1 + 1e-9)) > alpha:
        assert not r.bounded
    if np.mean(np.abs(Cs) >= abs(C) * (1 - 1e-9)) <= alpha:
        assert r.bounded


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), K=st.integers(3, 7), theta=st.floats(-5, 5), alpha=st.sampled_from([0.1, 0.2]))
def test_over_every_coin_outcome_the_true_ratio_is_rejected_at_most_alpha(seed, K, theta, alpha):
    """Every pair's incremental response is theta times its incremental spend plus a half imbalance whose sign the
    coin sets. Over every coin outcome the set misses theta at most alpha of the time."""
    rng = np.random.default_rng(seed)
    w = rng.gamma(1.0, 1.0, K) + 0.1; w /= w.sum()
    dS = 3.0 + rng.normal(size=K); h = rng.normal(size=K) * 2.0
    s = _signs(K)
    missed = 0
    for coins in s:
        r = _ratio(theta * dS + coins * h, dS, w, s, alpha)
        missed += not (r.ci_lower <= theta <= r.ci_upper)
    assert missed / len(s) <= alpha + 1e-12


# --- edge -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("K", [1, 2, 3, 4])
def test_too_few_pairs_for_the_level_give_the_whole_line(K):
    dY, dS, w = _case(1, K)
    r = _ratio(dY, dS, w, _signs(K), 0.05)
    assert r.ci_lower == -np.inf and r.ci_upper == np.inf and not r.bounded


def test_no_incremental_spend_gives_no_ratio():
    dY, dS, w = _case(2, 6)
    dS = dS - (w @ dS)                                  # weighted spend contrast exactly zero
    r = _ratio(dY, dS, w, _signs(6), 0.1)
    assert np.isnan(r.iroas) and not r.bounded


def test_a_disconnected_set_is_reported():
    """Found by search: weak spend, so some patterns move spend more than the observed assignment."""
    found = None
    for seed in range(400):
        dY, dS, w = _case(seed, 6, spend=0.3)
        r = _ratio(dY, dS, w, _signs(6), 0.2)
        if not r.is_interval:
            found = (dY, dS, w, r)
            break
    assert found is not None
    dY, dS, w, r = found
    s = _signs(6)
    mids = 0.5 * (r.breakpoints[1:] + r.breakpoints[:-1])
    inside = mids[(mids > r.ci_lower) & (mids < r.ci_upper)]
    assert any(_p(dY, dS, w, th, s) <= 0.2 for th in inside)


def test_a_response_without_any_spend_change_has_no_ratio_that_explains_it():
    """Spend moves in no pair, so no ratio can turn the response into noise: the test rejects every theta whenever
    it rejects no effect, and the set is empty."""
    K = 6
    w = np.full(K, 1.0 / K)
    r = _ratio(np.full(K, 3.0), np.zeros(K), w, _signs(K), 0.05)
    assert np.isnan(r.iroas) and np.isnan(r.ci_lower) and np.isnan(r.ci_upper) and not r.bounded


def test_many_pairs_draw_the_patterns_with_the_observed_assignment_among_them():
    K = 18
    dY, dS, w = _case(4, K, theta=50.0)
    signs, exact = effects._sign_patterns(K, rng=np.random.default_rng(0))
    signs[0] = 1.0
    r = effects._ratio_inference("program", dY, dS, w, signs, 0.05, exact=exact)
    assert not r.exact and r.n_perm == 20_000 and r.p_value >= 1.0 / r.n_perm
    assert r.ci_lower <= r.iroas <= r.ci_upper


# --- end to end -----------------------------------------------------------------------------------------------------

def _panel_with_spend(seed=0, units_per_arm=6):
    from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
    d = make_seasonal_sales_panel(units_per_arm=units_per_arm, arms=("A", "B"), T=104, seed=seed, n_post=8)
    rng = np.random.default_rng(seed)
    d["spend"] = 10.0 + rng.normal(size=len(d))
    return d


def _fit(d, **kw):
    cfg = dict(df=d, outcome="sales", arm="arm", unitid="unit", time="time", post_col="post_col",
               max_supergeo_size=3, compute_power=False, display_graphs=False)
    cfg.update(kw)
    return PANGEO(cfg).fit()


def test_the_fit_reports_the_ratio_per_level_when_given_spend():
    d = _panel_with_spend()
    des = _fit(d.copy())
    treated = [u for u, a in des.assignment.items() if a == "treatment"]
    post_t = (d.post_col == 1) & d.unit.isin(treated)
    d.loc[post_t, "spend"] += 4.0
    d.loc[post_t, "sales"] += 2.0 * 4.0
    res = _fit(d, spend_col="spend")
    e = res.effects
    assert set(e.ratio) == {"program"} | {str(a) for a in res.arm_designs}
    r = e.ratio["program"]
    assert r.incremental_spend == pytest.approx(4.0, rel=0.2)
    assert r.ci_lower <= r.iroas <= r.ci_upper
    t = e.ratio_summary()
    assert isinstance(t, pd.DataFrame) and t.loc["program", "iroas"] == r.iroas
    assert {"ci_lower", "ci_upper", "bounded", "is_interval", "p_value"} <= set(t.columns)
    assert e.trimmed == {} and e.trimmed_summary().empty


def test_without_spend_there_is_no_ratio():
    e = _fit(_panel_with_spend()).effects
    assert e.ratio == {} and e.ratio_summary().empty


def test_spend_cannot_be_the_outcome():
    with pytest.raises(MlsynthConfigError, match="spend_col"):
        _fit(_panel_with_spend(), spend_col="sales")


def test_spend_without_a_post_period_gives_the_design_its_spend_balance_and_no_ratio():
    d = _panel_with_spend()
    res = _fit(d[d.post_col == 0].drop(columns="post_col"), post_col=None, spend_col="spend")
    assert res.effects is None and res.spend_balance is not None


def test_a_missing_spend_column_is_refused():
    with pytest.raises(MlsynthDataError, match="nope"):
        _fit(_panel_with_spend(), spend_col="nope")


def test_non_finite_spend_is_refused():
    d = _panel_with_spend()
    d.loc[d.index[5], "spend"] = np.nan
    with pytest.raises(MlsynthDataError):
        _fit(d, spend_col="spend")


def test_the_program_level_pairs_each_spend_contrast_with_its_own_response_contrast():
    """Spend increments differ by market, so a program level that stacked the arms' spend contrasts in another order
    than their response contrasts would test the wrong pairs. Rebuilt pair by pair from the frame."""
    d = _panel_with_spend(seed=1, units_per_arm=16)
    des = _fit(d.copy(), max_supergeo_size=2)
    rng = np.random.default_rng(5)
    bump = {u: float(rng.uniform(1.0, 9.0)) for u in d.unit.unique()}
    treated = [u for u, a in des.assignment.items() if a == "treatment"]
    post_t = (d.post_col == 1) & d.unit.isin(treated)
    d.loc[post_t, "spend"] += d.loc[post_t, "unit"].map(bump)
    d.loc[post_t, "sales"] += 1.5 * d.loc[post_t, "unit"].map(bump)
    res = _fit(d, spend_col="spend", max_supergeo_size=2)
    pre, post = d[d.post_col == 0], d[d.post_col == 1]

    def did(col, t, c):
        m = lambda frame, units: frame[frame.unit.isin(units)].groupby("time")[col].mean().mean()
        return (m(post, t) - m(pre, t)) - (m(post, c) - m(pre, c))

    dY, dS, w = [], [], []
    for arm in res.arm_designs:
        for p in res.arm_designs[arm].pairs:
            t, c = list(p.treatment), list(p.control)
            dY.append(did("sales", t, c)); dS.append(did("spend", t, c)); w.append(len(t) + len(c))
    w = np.asarray(w, float) / sum(w)
    signs, _ = effects._sign_patterns(len(w), rng=np.random.default_rng(0))
    want = effects._ratio_inference("program", np.asarray(dY), np.asarray(dS), w, signs, res.effects.alpha)
    got = res.effects.ratio["program"]
    assert len(w) >= 8 and want.bounded                  # enough pairs that the set depends on the pairing
    assert got.iroas == pytest.approx(want.iroas, rel=1e-9)
    assert (got.ci_lower, got.ci_upper, got.p_value) == pytest.approx((want.ci_lower, want.ci_upper, want.p_value),
                                                                       rel=1e-8)
