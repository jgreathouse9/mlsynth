"""PANGEO's power analysis on an outcome whose level is negative.

A percent MDE is the smallest detectable effect as a share of the size of the baseline level, a magnitude. The
design-based one was ``mde / baseline * 100`` with the baseline's sign kept, so on an outcome at a negative level
(net margin, a year-over-year change, a centred index) it was negative, and everything that ranks designs by it read
the ranking backwards:

* ``q_selection="mde_min"`` takes the smallest score, which was the most negative: the design with the largest MDE;
* ``q_selection="pareto_1se"`` adds the score's standard error, itself negative, to the best score, found no design
  within that threshold of the best, and the fit raised ``max() iterable argument is empty``;
* ``power_for_effect`` read a percent effect as a negative absolute one.

The time-based MDE (``time_based.time_based_mde``) already divided by the level's absolute value. The invariant the
tests assert is that negating the outcome changes no design, no absolute MDE and no percent MDE: ``-y`` has the
same gaps squared, the same noise, and a baseline of the same size.
"""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import effects, pipeline
from mlsynth.utils.pangeo_helpers.power import _percent, mde_before_coins
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel


def _panel(n, sign=1.0, shift=0.0, seed=0):
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
    return df.assign(sales=sign * (df["sales"] - shift))


def _fit_frame(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


@functools.lru_cache(maxsize=None)
def _fit(n, sign=1.0, shift=0.0, seed=0, **kw):
    return _fit_frame(_panel(n, sign, shift, seed), **dict(kw))


def _halves(res):
    return sorted(tuple(sorted((tuple(sorted(p.treatment)), tuple(sorted(p.control)))))
                  for d in res.arm_designs.values() for p in d.pairs)


def _scores(res):
    return [(r["q"], r["n_program_pairs"], r["mean_program_mde_pct"], r["mde_se"]) for r in res.metadata["q_sweep"]]


# --------------------------------------------------------------------------- smoke

def test_smoke_a_negative_level_reports_a_positive_percent_mde():
    res = _fit(12, shift=2000.0, max_supergeo_size=1)
    curve = res.power.program
    assert curve.baseline < 0
    for pt in curve.points:
        assert np.isfinite(pt.mde_pct) and pt.mde_pct > 0
        assert pt.mde_pct == pytest.approx(100.0 * pt.mde_absolute / abs(curve.baseline), rel=1e-12)


# --------------------------------------------------------------------------- the percent

@settings(max_examples=300, deadline=None)
@given(mde=st.floats(0.0, 1e12, allow_nan=False), baseline=st.floats(-1e12, 1e12, allow_nan=False))
def test_the_percent_is_a_share_of_the_levels_size(mde, baseline):
    # Over every MDE and baseline: never negative, the same for a level and its negative, and mde / |baseline| where
    # the baseline is not zero.
    out = _percent(mde, baseline)
    if abs(baseline) <= 1e-12:
        assert math.isnan(out) and math.isnan(_percent(mde, -baseline))
        return
    assert out >= 0.0
    assert out == _percent(mde, -baseline)
    assert out == mde / abs(baseline) * 100.0


def test_an_infinite_mde_is_an_infinite_percent_at_either_sign():
    assert _percent(float("inf"), 5.0) == float("inf")
    assert _percent(float("inf"), -5.0) == float("inf")


def _rows(rng, k, sign):
    return [{"resid": [rng.normal(size=12), rng.normal(size=12)], "T0": 12, "weight": float(rng.uniform(1, 3)),
             "baseline": [sign * float(rng.uniform(5, 15)), sign * float(rng.uniform(5, 15))]} for _ in range(k)]


@settings(max_examples=80, deadline=None)
@given(seed=st.integers(0, 10_000), k=st.integers(6, 14))
def test_the_design_score_does_not_read_the_levels_sign(seed, k):
    # The automatic size's score before the coins: the same absolute and percent MDE for baselines of either sign,
    # and no negative percent.
    pos = mde_before_coins(_rows(np.random.default_rng(seed), k, 1.0), post_periods=[4, 8], alpha=0.05,
                           power_target=0.8)
    neg = mde_before_coins(_rows(np.random.default_rng(seed), k, -1.0), post_periods=[4, 8], alpha=0.05,
                           power_target=0.8)
    assert pos == neg
    assert all(pct > 0 for _, pct in neg)


# --------------------------------------------------------------------------- the automatic size

def test_the_incident_mde_min_took_the_design_with_the_larger_mde():
    # 20 markets at a 10% level: sizes 1 and 2 both have a finite MDE, and size 1's is the smaller. Shifted to a
    # level near -1990, the scores were -0.039 and -0.040 and the rule took size 2. The fit had a time trend, then the
    # default; without one size 2 has the smaller MDE and the panel cannot tell the two rules apart.
    kw = (("max_supergeo_size", None), ("power_alpha", 0.10), ("att_trend", True))
    res = _fit(20, 1.0, 2000.0, 0, **dict(kw))
    finite = [(q, s) for q, _, s, _ in _scores(res) if s is not None and np.isfinite(s)]
    assert len(finite) >= 2 and all(s > 0 for _, s in finite)
    assert res.metadata["max_supergeo_size"] == min(finite, key=lambda t: t[1])[0] == 1


def test_the_incident_pareto_1se_raised_on_a_negative_level():
    res = _fit(16, 1.0, 2000.0, 0, max_supergeo_size=None, q_selection="pareto_1se")
    assert res.metadata["max_supergeo_size"] == 1
    assert all(se is None or se > 0 for _, _, _, se in _scores(res))


@pytest.mark.parametrize("rule", ["mde_min", "pareto_1se"])
def test_negating_the_outcome_changes_no_choice_and_no_mde(rule):
    kw = dict(max_supergeo_size=None, q_selection=rule, power_alpha=0.10)
    pos, neg = _fit(20, 1.0, 0.0, 0, **kw), _fit(20, -1.0, 0.0, 0, **kw)
    assert pos.metadata["max_supergeo_size"] == neg.metadata["max_supergeo_size"]
    assert _halves(pos) == _halves(neg)
    assert [(q, pairs) for q, pairs, _, _ in _scores(pos)] == [(q, pairs) for q, pairs, _, _ in _scores(neg)]
    for column in (2, 3):     # the score and its standard error, a missing one read as nan
        a, b = (np.array([np.nan if row[column] is None else row[column] for row in _scores(res)], dtype=float)
                for res in (pos, neg))
        np.testing.assert_allclose(a, b, rtol=1e-9, equal_nan=True)
    assert pos.power.program.baseline == pytest.approx(-neg.power.program.baseline, rel=1e-12)
    for a, b in zip(pos.power.program.points, neg.power.program.points):
        assert a.mde_absolute == pytest.approx(b.mde_absolute, rel=1e-9)
        assert a.mde_pct == pytest.approx(b.mde_pct, rel=1e-9) and b.mde_pct > 0


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), shift=st.floats(-5000.0, 5000.0), sign=st.sampled_from([1.0, -1.0]))
def test_no_score_of_the_sweep_is_negative_at_any_level(seed, shift, sign):
    # Over panels moved to any level and reflected: every score the automatic size ranks on is positive or
    # infinite, its standard error positive, and the size chosen has the smallest score.
    df = _panel(12, sign, shift, seed)
    res = _fit_frame(df, max_supergeo_size=None)
    rows = [r for r in res.metadata["q_sweep"] if r["feasible"]]
    assert rows
    for r in rows:
        assert r["mean_program_mde_pct"] > 0
        assert r["mde_se"] is None or r["mde_se"] > 0
    chosen = [r for r in rows if r["q"] == res.metadata["max_supergeo_size"]]
    assert chosen and min(r["mean_program_mde_pct"] for r in chosen) == min(r["mean_program_mde_pct"] for r in rows)


# --------------------------------------------------------------------------- power at an effect

def test_power_for_an_effect_is_the_same_at_either_sign_of_the_level():
    pos, neg = _fit(16, 1.0, 0.0, 0, max_supergeo_size=1), _fit(16, -1.0, 0.0, 0, max_supergeo_size=1)
    X = pos.power.program.points[0].post_periods
    for pct in (1.0, 5.0, 20.0, -5.0):
        a, b = pos.power.power_for_effect(pct, X), neg.power.power_for_effect(pct, X)
        assert a == pytest.approx(b, rel=1e-9)
    assert neg.power.power_for_effect(50.0, X) > neg.power.power_for_effect(1.0, X)


def test_power_at_the_reported_mde_is_the_target_on_a_negative_level():
    res = _fit(16, 1.0, 2000.0, 0, max_supergeo_size=1)
    pt = res.power.program.points[0]
    assert res.power.power_for_effect(pt.mde_pct, pt.post_periods) == pytest.approx(res.power.power_target, abs=0.02)


# --------------------------------------------------------------------------- the effect's percent

N_PRE, N_POST = 12, 4


def _recs(seed, k, sign, effect):
    # k pairs at a level near 40 with ``effect`` added to the treated half's post-period, reflected by ``sign``.
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        common = rng.normal(size=N_PRE + N_POST)
        a = 40.0 + common + 0.3 * rng.normal(size=N_PRE + N_POST)
        b = 40.0 + common + 0.3 * rng.normal(size=N_PRE + N_POST)
        a[N_PRE:] += effect
        a, b = sign * a, sign * b
        out.append({"YT_pre": a[:N_PRE], "YC_pre": b[:N_PRE], "YT_post": a[N_PRE:], "YC_post": b[N_PRE:],
                    "weight": float(rng.uniform(1, 3))})
    return out


def _estimate(seed, k, sign, effect):
    return effects._aggregate("program", _recs(seed, k, sign, effect), 0.1, True, True,
                              rng=np.random.default_rng(0))


def test_an_effect_on_a_negative_level_has_the_effects_sign_in_percent():
    # A planted rise of 4 on a level near -40: the estimate is positive, and so is its percent. Divided by the
    # signed level it was near -10%, with the interval's ends in the wrong order.
    est = _estimate(3, 8, -1.0, -4.0)                     # reflected with the panel: a rise of 4
    assert est.baseline < 0 and est.att > 0
    assert est.att_pct > 0
    assert est.ci_lower_pct <= est.att_pct <= est.ci_upper_pct
    assert est.att_pct == pytest.approx(100.0 * est.att / abs(est.baseline), rel=1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), k=st.integers(6, 10), effect=st.floats(-6.0, 6.0))
def test_reflecting_the_outcome_reflects_the_effect_and_its_percent(seed, k, effect):
    # Over panels and effects of either sign: the outcome reflected gives the estimate, its percent and its
    # interval reflected, the interval's ends in order at either sign of the level.
    pos, neg = _estimate(seed, k, 1.0, effect), _estimate(seed, k, -1.0, effect)
    assert neg.att == pytest.approx(-pos.att, rel=1e-9, abs=1e-12)
    assert neg.att_pct == pytest.approx(-pos.att_pct, rel=1e-9, abs=1e-12)
    assert neg.ci_lower_pct == pytest.approx(-pos.ci_upper_pct, rel=1e-9, abs=1e-9)
    assert neg.ci_upper_pct == pytest.approx(-pos.ci_lower_pct, rel=1e-9, abs=1e-9)
    for est in (pos, neg):
        assert est.ci_lower_pct <= est.ci_upper_pct
        assert est.att_pct * est.att >= 0


# --------------------------------------------------------------------------- edge

def test_a_level_of_zero_has_no_percent():
    # Paths centred on zero in every market: the baseline is zero to rounding, and the percent is not a number.
    assert math.isnan(_percent(1.0, 0.0)) and math.isnan(_percent(1.0, 1e-13)) and math.isnan(_percent(1.0, -1e-13))


def test_the_selection_rule_of_scores_is_unchanged_for_positive_levels():
    rows = [{"q": 1, "feasible": True, "n_program_pairs": 10, "mean_program_mde_pct": 4.0, "mde_se": 0.5},
            {"q": 2, "feasible": True, "n_program_pairs": 5, "mean_program_mde_pct": 3.0, "mde_se": 0.5}]
    assert pipeline._select_row(rows, method="mde_min")["q"] == 2
    assert pipeline._select_row(rows, method="pareto_1se")["q"] == 2
