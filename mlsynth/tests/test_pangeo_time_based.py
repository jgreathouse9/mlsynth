"""PANGEO's time-based noise: the MDE and the test that read held-out weeks instead of coin flips.

Every run of X consecutive held-out periods is a test with no treatment. Pair k's error on it is the run's mean gap less
the mean gap of every period before it, the plain difference-in-differences contrast the sign-flip test uses. The
standard error is the pairs' root mean square errors pooled with the pair weights, on
``floor(n_B / X) * (sum v_k)^2 / sum v_k^2`` degrees of freedom, ``v_k = w_k^2 rms_k^2``. It is finite at any number of
pairs, where the sign-flip test cannot reject at five or fewer.
"""
from __future__ import annotations

import math
import types
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from scipy.stats import t as tdist

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthDataError
from mlsynth.utils.pangeo_helpers import power as pw
from mlsynth.utils.pangeo_helpers import time_based as tb


def _gaps(K, T0=52, seed=0, scale=1.0, level=0.0):
    return level + scale * np.random.default_rng(seed).normal(size=(K, T0))


def _direct(G, w, n_B, X):
    """The definition, one window and one pair at a time."""
    K, T0 = G.shape
    w = np.asarray(w, float) / np.sum(w)
    v = []
    for k in range(K):
        e = [G[k, s:s + X].mean() - G[k, :s].mean() for s in range(T0 - n_B, T0 - X + 1)]
        v.append(w[k] ** 2 * np.mean(np.square(e)))
    v = np.array(v)
    return math.sqrt(v.sum()), (n_B // X) * v.sum() ** 2 / np.sum(v ** 2)


def _designs(G, n_B=16, sizes=None, arms=1, base=100.0):
    out = {}
    for k in range(G.shape[0]):
        n = 1 if sizes is None else sizes[k]
        r = G[k, -n_B:] - G[k, :-n_B].mean() if n_B else np.empty(0)
        out.setdefault(f"arm{k % arms}", types.SimpleNamespace(pairs=[])).pairs.append(types.SimpleNamespace(
            treatment=[f"t{k}_{i}" for i in range(n)], control=[f"c{k}_{i}" for i in range(n)],
            treatment_mean=base + G[k], control_mean=np.full(G.shape[1], base), holdout_resid=r, ratio_resid=r))
    return out


def _panel(n_pairs=3, T0=40, n_post=4, lift=0.0, seed=0, post=True):
    rng = np.random.default_rng(seed)
    T = T0 + (n_post if post else 0)
    common = 100 + np.cumsum(rng.normal(size=T))
    rows = []
    for u in range(2 * n_pairs):
        y = common + 3 * u + rng.normal(size=T)
        rows += [{"unit": f"u{u:02d}", "time": t, "y": y[t], "arm": "a", **({"post": int(t >= T0)} if post else {})}
                 for t in range(T)]
    return pd.DataFrame(rows)


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "y", "unitid": "unit", "time": "time", "arm": "arm", "max_supergeo_size": 1,
           "display_graphs": False, "power_post_periods": [2, 4], **kw}
    if "post" in df:
        cfg["post_col"] = "post"
    return PANGEO(cfg).fit()


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_smoke_three_pairs_get_a_finite_mde_where_the_sign_flip_test_has_none():
    res = _fit(_panel(3, post=False))
    for pt in res.power.program.points:
        assert pt.mde_absolute == float("inf")
        assert math.isfinite(pt.time_based.mde_absolute) and pt.time_based.mde_absolute > 0
        assert math.isfinite(pt.time_based.mde_pct)


def test_smoke_the_effects_carry_the_matching_test():
    res = _fit(_panel(3))
    e = res.effects.time_based["program"]
    assert e.att == res.effects.randomization["program"].att
    assert e.ci_lower < e.att < e.ci_upper and 0.0 <= e.p_value <= 1.0
    assert set(res.effects.time_based) == {"program", "a"}


# --- unit -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("K, n_B, X", [(1, 16, 4), (3, 16, 4), (5, 16, 5), (4, 7, 7), (6, 12, 1)])
def test_the_noise_is_the_definition(K, n_B, X):
    G, w = _gaps(K, level=50.0), np.arange(1.0, K + 1)
    n = tb.window_noise(G, w, n_B, X)
    se, df = _direct(G, w, n_B, X)
    assert n.se == pytest.approx(se, rel=1e-12) and n.df == pytest.approx(df, rel=1e-12)
    assert n.windows == n_B - X + 1 and n.independent_windows == n_B // X


def test_the_mde_is_the_t_quantiles_times_the_standard_error():
    n = tb.window_noise(_gaps(3), np.ones(3), 16, 4)
    m = tb.time_based_mde(n, alpha=0.1, power_target=0.7, baseline=-50.0)
    mult = tdist.ppf(0.95, n.df) + tdist.ppf(0.7, n.df)
    assert m.multiplier == pytest.approx(mult) and m.mde_absolute == pytest.approx(mult * n.se)
    assert m.mde_pct == pytest.approx(100 * mult * n.se / 50.0)        # a share of the baseline's size
    assert (m.se, m.df, m.windows, m.independent_windows) == (n.se, n.df, 13, 4)


def test_the_test_and_its_interval_agree():
    n = tb.window_noise(_gaps(3), np.ones(3), 16, 4)
    q = tdist.ppf(0.975, n.df)
    for att in (0.99 * q * n.se, 1.01 * q * n.se, -1.01 * q * n.se):
        e = tb.time_based_inference("program", att, n, alpha=0.05)
        assert e.p_value == pytest.approx(2 * tdist.sf(abs(att) / n.se, n.df))
        assert (e.p_value > 0.05) == (e.ci_lower < 0 < e.ci_upper)
        assert e.ci_upper - att == pytest.approx(q * n.se) and att - e.ci_lower == pytest.approx(q * n.se)


def test_planning_and_analysis_use_one_standard_error():
    res = _fit(_panel(3, n_post=4))
    plan = res.power.program.points[1].time_based
    done = res.effects.time_based["program"]
    assert res.power.program.points[1].post_periods == 4
    assert (plan.se, plan.df) == (pytest.approx(done.se, rel=1e-12), pytest.approx(done.df, rel=1e-12))


def test_the_power_analysis_weights_pairs_by_their_markets_and_splits_arms():
    G, sizes = _gaps(6), [1, 5, 2, 1, 1, 3]
    p = pw.compute_pangeo_power(_designs(G, sizes=sizes, arms=2), post_periods=[4])
    order = [0, 2, 4, 1, 3, 5]                      # arm0's pairs, then arm1's
    se, df = _direct(G[order], np.array(sizes)[order], 16, 4)
    got = p.program.points[0].time_based
    assert got.se == pytest.approx(se, rel=1e-9) and got.df == pytest.approx(df, rel=1e-9)
    assert p.arms["arm1"].points[0].time_based.se == pytest.approx(_direct(G[1::2], sizes[1::2], 16, 4)[0], rel=1e-9)


def test_each_arm_is_tested_on_its_own_estimate_and_noise():
    a, b = _panel(3, seed=0), _panel(3, seed=1)
    b["unit"], b["arm"] = "v" + b["unit"], "b"
    res = _fit(pd.concat([a, b]))
    e, r = res.effects.time_based, res.effects.randomization
    assert set(e) == {"program", "a", "b"}
    assert all(e[k].att == r[k].att for k in e) and len({e[k].att for k in e}) == 3
    for k in ("a", "b"):
        assert e[k].se == pytest.approx(res.power.arms[k].points[1].time_based.se, rel=1e-12)
    assert e["a"].se != e["b"].se


def test_the_summaries_carry_it():
    res = _fit(_panel(3))
    s = res.power.summary()
    assert list(s["program_time_based_mde_pct"]) == [pt.time_based.mde_pct for pt in res.power.program.points]
    assert list(s["program_time_based_mde_abs"]) == [pt.time_based.mde_absolute for pt in res.power.program.points]
    assert list(s["arm_a_time_based_mde_pct"]) == [pt.time_based.mde_pct for pt in res.power.arms["a"].points]
    t = res.effects.time_based_summary()
    assert list(t.index) == ["program", "a"]
    assert t.loc["program", "p_value"] == res.effects.time_based["program"].p_value


def test_the_sign_flip_results_do_not_move():
    """The time-based numbers sit beside the coin-based ones and never set them, or the automatic Q."""
    G = _gaps(8)
    a = pw.compute_pangeo_power(_designs(G), post_periods=[4]).program.points[0]
    b = pw.compute_pangeo_power(_designs(G, n_B=0), post_periods=[4]).program.points[0]
    assert math.isfinite(a.time_based.se) and math.isnan(b.time_based.se)
    assert a.multiplier == b.multiplier == pytest.approx(tdist.ppf(0.975, 7) + tdist.ppf(0.8, 7))


def test_the_null_rejection_rate_and_the_power_hold_at_few_pairs():
    """3 pairs, 52 periods, 16 held out, a 4-period test, AR(1) 0.5 noise: near 5% with no effect, near 80% at the MDE."""
    rng, R, T, X = np.random.default_rng(1), 4000, 56, 4
    z = rng.normal(size=(R, 3, T))
    e = np.empty_like(z)
    e[..., 0] = z[..., 0]
    for t in range(1, T):
        e[..., t] = 0.5 * e[..., t - 1] + math.sqrt(0.75) * z[..., t]
    null = hit = 0
    for g in e:
        n = tb.window_noise(g[:, :52], np.ones(3), 16, X)
        att = float((g[:, 52:].mean(1) - g[:, :52].mean(1)).mean())
        mde = tb.time_based_mde(n, alpha=0.05, power_target=0.8, baseline=1.0).mde_absolute
        null += tb.time_based_inference("p", att, n, alpha=0.05).p_value <= 0.05
        hit += tb.time_based_inference("p", att + mde, n, alpha=0.05).p_value <= 0.05
    assert 0.03 <= null / R <= 0.06
    assert 0.77 <= hit / R <= 0.84


# --- properties -----------------------------------------------------------------------------------------------------

_cases = dict(K=st.integers(1, 8), n_B=st.integers(1, 20), n_E=st.integers(1, 30), x=st.integers(1, 20),
              seed=st.integers(0, 10_000))


@settings(max_examples=80, deadline=None)
@given(scale=st.floats(1e-6, 1e6), wscale=st.floats(1e-6, 1e6), **_cases)
def test_property_units_levels_and_pair_order_do_not_matter(K, n_B, n_E, x, seed, scale, wscale):
    X = min(x, n_B)
    rng = np.random.default_rng(seed)
    G, w = rng.normal(size=(K, n_E + n_B)), rng.uniform(0.1, 5.0, K)
    a = tb.window_noise(G, w, n_B, X)
    perm = rng.permutation(K)
    level = rng.uniform(-10, 10, size=(K, 1))
    b = tb.window_noise((scale * (G + level))[perm], (wscale * w)[perm], n_B, X)
    assert b.se == pytest.approx(scale * a.se, rel=1e-7) and b.df == pytest.approx(a.df, rel=1e-7)


@settings(max_examples=80, deadline=None)
@given(**_cases)
def test_property_the_degrees_of_freedom_lie_between_one_pair_and_all(K, n_B, n_E, x, seed):
    X = min(x, n_B)
    n = tb.window_noise(_gaps(K, n_E + n_B, seed), np.random.default_rng(seed).uniform(0.1, 5, K), n_B, X)
    m = n_B // X
    assert m * (1 - 1e-9) <= n.df <= K * m * (1 + 1e-9)
    assert n.windows >= n.independent_windows >= 1


@settings(max_examples=60, deadline=None)
@given(signs=st.lists(st.sampled_from([-1.0, 1.0]), min_size=5, max_size=5), seed=st.integers(0, 1000))
def test_property_the_noise_does_not_depend_on_the_coins(signs, seed):
    G = _gaps(5, seed=seed)
    a, b = (tb.window_noise(g, np.ones(5), 16, 4) for g in (G, np.asarray(signs)[:, None] * G))
    assert (a.se, a.df) == (pytest.approx(b.se, rel=1e-12), pytest.approx(b.df, rel=1e-12))


@settings(max_examples=60, deadline=None)
@given(alpha=st.floats(0.001, 0.5), power=st.floats(0.5, 0.99), seed=st.integers(0, 1000), up=st.floats(1.01, 3.0))
def test_property_a_stricter_test_needs_a_larger_effect(alpha, power, seed, up):
    n = tb.window_noise(_gaps(3, seed=seed), np.ones(3), 16, 4)
    base = tb.time_based_mde(n, alpha=alpha, power_target=power, baseline=1.0).mde_absolute
    assert tb.time_based_mde(n, alpha=alpha / up, power_target=power, baseline=1.0).mde_absolute > base
    assert base > 0


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 1000), level=st.sampled_from([0.0, 1e6, 1e9]))
def test_property_a_large_level_costs_no_more_than_the_datas_own_rounding(seed, level):
    """Against exact rational arithmetic on gaps whose level dwarfs their noise (CLAUDE.md invariant 9)."""
    G = level + _gaps(2, 20, seed)
    n = tb.window_noise(G, np.ones(2), 6, 3)
    v = Fraction(0)
    for row in G:
        r = [Fraction(float(x)) for x in row]
        errs = [sum(r[s:s + 3]) / 3 - sum(r[:s]) / s for s in range(14, 18)]
        v += Fraction(1, 4) * sum(e * e for e in errs) / len(errs)
    assert n.se == pytest.approx(math.sqrt(v), rel=1e-12)


# --- edge -----------------------------------------------------------------------------------------------------------

def test_one_pair_still_has_a_test():
    n = tb.window_noise(_gaps(1), np.ones(1), 16, 4)
    assert n.df == pytest.approx(4.0) and n.se > 0


@pytest.mark.parametrize("n_B, X", [(3, 4), (0, 2), (52, 4), (16, 0), (16, -1)])
def test_no_honest_window_means_no_number(n_B, X):
    """Shorter than the test, nothing held out, or nothing before the held-out periods to compare with, or a
    horizon of no periods, which the power analysis accepts."""
    n = tb.window_noise(_gaps(3), np.ones(3), n_B, X)
    assert n.windows == 0 and n.independent_windows == 0 and math.isnan(n.se) and math.isnan(n.df)
    m = tb.time_based_mde(n, alpha=0.05, power_target=0.8, baseline=1.0)
    e = tb.time_based_inference("p", 1.0, n, alpha=0.05)
    assert all(math.isnan(x) for x in (m.multiplier, m.mde_absolute, m.mde_pct, e.ci_lower, e.ci_upper, e.p_value))
    assert e.att == 1.0


def test_residuals_that_outnumber_the_periods_count_as_every_period():
    G = _gaps(2, 6)
    d = _designs(G, n_B=3)
    for p in d["arm0"].pairs:
        p.ratio_resid = np.zeros(7)
    gaps, n_B = tb.held_out_gaps(d["arm0"].pairs)
    assert n_B == 6 and np.allclose(gaps, G)
    assert tb.window_noise(gaps, np.ones(2), n_B, 1).windows == 0


def test_gaps_that_never_move_measure_no_noise():
    n = tb.window_noise(np.full((3, 20), 0.1), np.ones(3), 6, 2)
    assert n.se == 0.0 and math.isnan(n.df)
    assert math.isnan(tb.time_based_mde(n, alpha=0.05, power_target=0.8, baseline=1.0).mde_absolute)
    assert math.isnan(tb.time_based_inference("p", 0.0, n, alpha=0.05).p_value)


def test_a_pair_without_noise_leaves_the_others():
    G = np.vstack([_gaps(1), np.zeros((1, 52))])
    n = tb.window_noise(G, np.ones(2), 16, 4)
    assert n.df == pytest.approx(4.0) and n.se == pytest.approx(_direct(G[:1], [1.0], 16, 4)[0] / 2)


def test_a_baseline_at_zero_has_no_percentage():
    n = tb.window_noise(_gaps(3), np.ones(3), 16, 4)
    m = tb.time_based_mde(n, alpha=0.05, power_target=0.8, baseline=0.0)
    assert math.isnan(m.mde_pct) and math.isfinite(m.mde_absolute)


def test_extreme_scales_do_not_overflow_the_degrees_of_freedom():
    for s in (1e-120, 1e120):
        n = tb.window_noise(_gaps(3, scale=s), np.ones(3), 16, 4)
        assert n.df == pytest.approx(tb.window_noise(_gaps(3), np.ones(3), 16, 4).df, rel=1e-9)


def test_a_panel_too_short_to_hold_out_reports_no_number():
    """Every period then serves the design and the noise, so no window is honest."""
    res = _fit(_panel(3, T0=5, post=False), frac_E=0.9)
    assert res.metadata["n_holdout"] == 0
    assert math.isnan(res.power.program.points[0].time_based.mde_absolute)


# --- failure --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("G, w, n_B, X, match", [
    (np.zeros(5), [1.0], 2, 1, "pairs by periods"),
    (np.zeros((2, 5)), [1.0], 2, 1, "weights"),
    (np.zeros((2, 5)), [3.0, -1.0], 2, 1, "weights"),
    (np.zeros((2, 5)), [0.0, 0.0], 2, 1, "weights"),
    (np.zeros((2, 5)), [1.0, np.nan], 2, 1, "weights"),
    (np.array([[1.0, np.nan, 1.0]]), [1.0], 1, 1, "finite"),
    (np.zeros((2, 5)), [1.0, 1.0], 6, 1, "held-out"),
    (np.zeros((2, 5)), [1.0, 1.0], -1, 1, "held-out"),
])
def test_malformed_input_is_refused(G, w, n_B, X, match):
    with pytest.raises(MlsynthDataError, match=match):
        tb.window_noise(G, np.asarray(w), n_B, X)
