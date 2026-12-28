"""Trimmed Match power by simulation (PANGEO_ROADMAP.md, phase 5, "Estimators by simulation").

Trimmed Match has no closed-form variance, so with ``power_simulations > 0`` PANGEO measures its error by
simulation on the held-out window, the residuals the closed form reads (``SupergeoPair.ratio_resid``, plain
difference-in-differences fit on the estimation window E and evaluated on the blank window B). For each horizon X,
every run of X consecutive held-out periods is one window; pair k's contrast with no effect is its residuals' mean
over the window, d_k. A draw flips each pair's coin, A_k = +-1, so pair k enters Trimmed Match with the response
contrast w_k A_k d_k and the spend contrast its frozen treated half receives, w_k s_k / sum_j w_j s_j, where w_k is
the pair's share of the level's weight and s_k = sum omega^2 / sum omega over its treated half (1 without weights),
the closed form's spend per unit of budget (``power._spend_share``). The estimate is then the error, on the scale of
``MDEPoint.ratio_se``: the iROAS error times the denominator B g / X. With no trimming it is sum_k w_k A_k d_k, whose
root mean square over every coin pattern is sqrt(sum_k w_k^2 d_k^2), the ratio's exact spread.

The test the analysis reports is Trimmed Match's interval at level 1 - alpha, which rejects when it excludes zero.
An effect tau on every pair, on the same scale, moves each draw's interval by tau, so with the effect the test rejects
when the draw's interval excludes -tau. The minimum detectable effect is the least tau >= 0 at which that happens in
at least power_target of the windows and draws, and the rejection rate with no effect is the share excluding zero.

The tests recompute each quantity from that description, not from the module's code.
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import types
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

import mlsynth.estimators.pangeo as pangeo_estimator
from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, trimmed_power
from mlsynth.utils.pangeo_helpers.power import (
    TrimmedMatchPower,
    compute_pangeo_power,
    power_with_budget,
)
from mlsynth.utils.pangeo_helpers.structures import SupergeoPair
from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match
from mlsynth.utils.pangeo_helpers.trimmed_power import simulate_trimmed_power

_BUDGET = 25_000.0
_PROPS = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# --- fixtures ----------------------------------------------------------------------------------------------------------

def _cfg(**kw):
    df = make_seasonal_sales_panel(units_per_arm=6, arms=("A", "B"), T=60, seed=0, covariates=True)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2,
               display_graphs=False, power_post_periods=[2, 4])
    cfg.update(kw)
    return cfg


@functools.lru_cache(maxsize=None)
def _fit(sims: int = 20, budget: float | None = _BUDGET, Q: int = 2, weighted: bool = False, arms=("A", "B")):
    df = make_seasonal_sales_panel(units_per_arm=6, arms=arms, T=60, seed=0, covariates=True)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=Q,
               display_graphs=False, power_post_periods=[2, 4, 30])
    if sims:
        cfg["power_simulations"] = sims
    if budget is not None:
        cfg["power_budget"] = budget
    if weighted:
        cfg["weight_col"] = "population"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _curves(power):
    return [("program", power.program)] + [(str(a), c) for a, c in power.arms.items()]


def _design(seed, sizes, n_b, *, scale=1.0):
    """Pairs with the given (treated, control) half sizes and heavy-tailed held-out plain-DiD residuals."""
    rng = np.random.default_rng(seed)
    pairs, u = [], 0
    for k, (nt, nc) in enumerate(sizes):
        t = [f"m{u + i}" for i in range(nt)]
        u += nt
        c = [f"m{u + i}" for i in range(nc)]
        u += nc
        yt = rng.normal(100.0, 1.0, n_b + 6)
        pairs.append(SupergeoPair(
            treatment=t, control=c, gap_variance=1.0, parallelism_r2=0.5, treatment_mean=yt,
            control_mean=yt + rng.normal(0.0, 1.0, n_b + 6), holdout_resid=rng.normal(0.0, 1.0, n_b),
            ratio_resid=scale * (1.0 + k) * rng.standard_t(2, n_b)))
    return pairs


def _arms(pairs, split=None):
    split = len(pairs) if split is None else split
    out = {"A": types.SimpleNamespace(pairs=pairs[:split])}
    if split < len(pairs):
        out["B"] = types.SimpleNamespace(pairs=pairs[split:])
    return out


def _weights(pairs, seed=0):
    rng = np.random.default_rng(seed)
    return {m: float(rng.uniform(1.0, 9.0)) for p in pairs for m in list(p.treatment) + list(p.control)}


def _power(designs, X=(2, 4), weights=None, budget=None, alpha=0.05, power_target=0.80):
    return compute_pangeo_power(designs, post_periods=list(X), unit_weights=weights, budget=budget, alpha=alpha,
                                power_target=power_target)


def _sim(designs, X=(2, 4), weights=None, budget=None, alpha=0.05, power_target=0.80, **kw):
    kw.setdefault("draws", 200)
    return simulate_trimmed_power(_power(designs, X, weights, budget, alpha, power_target), designs,
                                  unit_weights=weights, **kw)


def _pair_shares(pairs, weights):
    """w_k: the pair's markets' total weight (their count without weights) over the level's."""
    if weights is None:
        w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float)
    else:
        w = np.array([sum(weights[m] for m in list(p.treatment) + list(p.control)) for p in pairs])
    return w / w.sum()


def _spend_shares(pairs, weights):
    """s_k: sum omega^2 / sum omega over the treated half (1 without weights)."""
    if weights is None:
        return np.ones(len(pairs))
    return np.array([sum(weights[m] ** 2 for m in p.treatment) / sum(weights[m] for m in p.treatment)
                     for p in pairs])


def _windows(pairs, X):
    D = np.array([np.asarray(p.ratio_resid, dtype=float) for p in pairs])
    return [D[:, j:j + X].mean(axis=1) for j in range(D.shape[1] - X + 1)]


def _expected(pairs, X, weights=None, **fit_kw):
    """(pooled, per-window) root mean square of Trimmed Match's error over every coin pattern, recomputed."""
    wn = _pair_shares(pairs, weights)
    s = _spend_shares(pairs, weights)
    x = wn * s / np.sum(wn * s)
    per = []
    for d in _windows(pairs, X):
        errs = [fit_trimmed_match(wn * np.array(A) * d, x, **fit_kw).estimate
                for A in itertools.product((-1.0, 1.0), repeat=len(pairs))]
        per.append(float(np.mean(np.square(errs))))
    return math.sqrt(float(np.mean(per))), np.sqrt(per)


def _ratio_spread(pairs, X, weights=None):
    wn = _pair_shares(pairs, weights)
    return math.sqrt(float(np.mean([np.sum((wn * d) ** 2) for d in _windows(pairs, X)])))


#: The spend's factor in :func:`_intervals`' fits: in those units every standard error is far below 1e4, so an interval
#: reaching the reference's clip at +-1e10 is wider than 1e6 standard errors and is replaced, as in units of the return.
_SPEND_UNIT = 2.0 ** 40


def _intervals(pairs, X, weights=None, alpha=0.05, **fit_kw):
    """Every window and coin pattern's interval at level 1 - alpha, with no effect, recomputed: (lo, hi). The fits
    take the spend times ``_SPEND_UNIT``, which divides every estimate and end exactly by it, and the ends are
    multiplied back."""
    wn = _pair_shares(pairs, weights)
    s = _spend_shares(pairs, weights)
    x = wn * s / np.sum(wn * s)
    fits = [fit_trimmed_match(wn * np.array(A) * d, x * _SPEND_UNIT, level=1.0 - alpha, **fit_kw)
            for d in _windows(pairs, X) for A in itertools.product((-1.0, 1.0), repeat=len(pairs))]
    return (np.array([f.ci_lower for f in fits]) * _SPEND_UNIT,
            np.array([f.ci_upper for f in fits]) * _SPEND_UNIT)


def _share(lo, hi, tau):
    """The share of the draws whose interval, moved by the effect tau, excludes zero."""
    return float(np.mean((lo + tau > 0) | (hi + tau < 0)))


def _least_effect(lo, hi, target):
    """The least tau >= 0 whose share reaches the target, by evaluating the share at zero and on both sides of every
    end of every interval: the share is constant between ends, so the infimum is zero or an end, approached from one
    side within 1e-9 of it; inf when no tau reaches the target."""
    ends = -np.concatenate([lo, hi])
    ends = ends[np.isfinite(ends) & (ends >= 0)]
    points = np.concatenate([[0.0], ends * (1.0 + 1e-9) + 1e-300, ends * (1.0 - 1e-9)])
    hits = [tau for tau in points if _share(lo, hi, tau) >= target]
    return min(hits) if hits else math.inf


def _same_effect(got, want):
    if math.isinf(want):
        assert math.isinf(got) and got > 0
    else:
        assert got == pytest.approx(want, rel=1e-8, abs=1e-300)


def _same(a: TrimmedMatchPower, b: TrimmedMatchPower) -> bool:
    for f in dataclasses.fields(TrimmedMatchPower):
        u, v = getattr(a, f.name), getattr(b, f.name)
        if isinstance(u, float) and math.isnan(u):
            if not (isinstance(v, float) and math.isnan(v)):
                return False
        elif u != v:
            return False
    return True


# --- smoke -------------------------------------------------------------------------------------------------------------

def test_smoke_power_simulations_attach_trimmed_match_power_to_every_level_and_horizon():
    res = _fit()
    for _, curve in _curves(res.power):
        for pt in curve.points[:2]:
            t = pt.trimmed
            assert isinstance(t, TrimmedMatchPower)
            assert t.windows > 0 and t.draws > 0
            assert np.isfinite([t.rmse, t.rmse_median, t.rmse_max, t.ratio_rmse]).all()
            assert t.rmse > 0.0 and t.ratio_rmse > 0.0
            assert t.mde_absolute > 0.0 and t.mde_iroas > 0.0      # infinite where the interval detects nothing
            assert 0.0 <= t.null_rejection_rate <= 1.0
    assert np.isfinite([pt.trimmed.mde_iroas for pt in res.power.program.points[:2]]).all()
    assert res.power.metadata["trimmed_simulation"] == {
        "draws": 20, "seed": 0, "trim_rate": None, "max_trim_rate": 0.25, "rule": "paper"}


def test_the_simulation_is_off_by_default():
    res = _fit(sims=0)
    assert all(pt.trimmed is None for _, curve in _curves(res.power) for pt in curve.points)
    assert "trimmed_simulation" not in res.power.metadata
    assert PANGEO(_cfg()).config.power_simulations == 0


def test_trim_settings_serve_the_simulation_without_trimmed_match_or_a_post_period(monkeypatch):
    seen = {}
    real = pangeo_estimator.simulate_trimmed_power

    def spy(power, designs, **kw):
        seen.update(kw)
        return real(power, designs, **kw)

    monkeypatch.setattr(pangeo_estimator, "simulate_trimmed_power", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = PANGEO(_cfg(power_simulations=8, trim_rate=0.0, max_trim_rate=0.2, trim_rule="reference")).fit()
    assert seen == {"draws": 8, "unit_weights": None, "trim_rate": 0.0, "max_trim_rate": 0.2, "rule": "reference"}
    assert res.power.metadata["trimmed_simulation"] == {
        "draws": 8, "seed": 0, "trim_rate": 0.0, "max_trim_rate": 0.2, "rule": "reference"}
    assert res.effects is None


# --- unit: what is simulated -------------------------------------------------------------------------------------------

def test_with_no_trimming_and_every_pattern_the_rmse_is_the_ratios_exact_spread():
    pairs = _design(0, [(1, 1)] * 4, n_b=7)
    t = _sim(_arms(pairs), X=(3,), draws=16, trim_rate=0.0).program.points[0].trimmed
    assert (t.exact, t.draws, t.windows) == (True, 16, 5)
    want = _ratio_spread(pairs, 3)
    assert t.ratio_rmse == pytest.approx(want, rel=1e-12)
    assert t.rmse == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("trim", [dict(), dict(trim_rate=0.2), dict(rule="reference"), dict(max_trim_rate=0.1)])
def test_the_errors_are_trimmed_match_on_the_coins_and_the_frozen_spend(weighted, trim):
    pairs = _design(1, [(1, 1), (2, 1), (1, 2), (2, 2), (1, 1), (3, 1)], n_b=6)
    weights = _weights(pairs) if weighted else None
    t = _sim(_arms(pairs), X=(2,), weights=weights, draws=64, **trim).program.points[0].trimmed
    pooled, per = _expected(pairs, 2, weights, **trim)
    assert t.exact and t.draws == 64
    assert t.rmse == pytest.approx(pooled, rel=1e-9)
    assert t.rmse_median == pytest.approx(float(np.median(per)), rel=1e-9)
    assert t.rmse_max == pytest.approx(float(np.max(per)), rel=1e-9)
    assert t.ratio_rmse == pytest.approx(_ratio_spread(pairs, 2, weights), rel=1e-12)


def _budget_units(pairs, lp, weights, X):
    """Each pair's share of the level's weight, and the spend contrast B spent over X periods on the program's
    treated markets in proportion to weight gives it: dS_k = B s_k / (X Omega_T), Omega_T the treated weight."""
    omega_t = sum(weights[m] for p in pairs for m in p.treatment)
    return _pair_shares(lp, weights), _BUDGET * _spend_shares(lp, weights) / (X * omega_t)


def test_the_error_is_the_iroas_error_of_the_spend_the_budget_buys_times_the_denominator():
    """End to end in the estimator's units: Trimmed Match on (w_k A_k d_k, w_k dS_k) is the iROAS error, and the
    simulated root mean square over the denominator B g / X is its root mean square."""
    pairs = _design(2, [(1, 1), (2, 1), (1, 2), (2, 2), (1, 1), (1, 3), (2, 1)], n_b=6)
    weights = _weights(pairs, 3)
    designs = _arms(pairs, 4)
    X = 3
    power = _sim(designs, X=(X,), weights=weights, budget=_BUDGET, draws=128)
    for level, curve in _curves(power):
        lp = pairs if level == "program" else designs[level].pairs
        wn, dS = _budget_units(pairs, lp, weights, X)
        errs = [fit_trimmed_match(wn * np.array(A) * d, wn * dS).estimate
                for d in _windows(lp, X) for A in itertools.product((-1.0, 1.0), repeat=len(lp))]
        iroas_rmse = math.sqrt(float(np.mean(np.square(errs))))
        t = curve.points[0].trimmed
        assert t.exact
        assert t.rmse * X / (_BUDGET * curve.spend_per_budget) == pytest.approx(iroas_rmse, rel=1e-9)


@pytest.mark.parametrize("sizes, weighted", [([(1, 1)] * 7, False), ([(1, 1), (2, 1), (1, 2), (2, 2), (1, 1), (1, 3),
                                                                      (2, 1)], True)])
def test_the_minimum_detectable_return_is_the_least_return_the_reported_interval_detects(sizes, weighted):
    """End to end in the estimator's units, with the return in the responses: Trimmed Match's interval at level
    1 - alpha on (theta w_k dS_k + w_k A_k d_k, w_k dS_k) excludes zero in at least power_target of the windows and
    patterns just above the minimum detectable return, and in fewer just below it."""
    pairs = _design(2, sizes, n_b=6)
    weights = _weights(pairs, 3) if weighted else {m: 1.0 for p in pairs for m in list(p.treatment) + list(p.control)}
    designs = _arms(pairs, 4)
    X = 3
    power = _sim(designs, X=(X,), weights=weights, budget=_BUDGET, draws=128)
    finite = 0
    for level, curve in _curves(power):
        lp = pairs if level == "program" else designs[level].pairs
        wn, dS = _budget_units(pairs, lp, weights, X)

        def share(theta):
            fits = [fit_trimmed_match(theta * wn * dS + wn * np.array(A) * d, wn * dS, level=0.95)
                    for d in _windows(lp, X) for A in itertools.product((-1.0, 1.0), repeat=len(lp))]
            return float(np.mean([f.ci_lower > 0 or f.ci_upper < 0 for f in fits]))

        mde = curve.points[0].trimmed.mde_iroas
        if math.isinf(mde):
            assert share(1e9 * curve.points[0].trimmed.rmse) < 0.8
            continue
        finite += 1
        assert mde > 0
        assert share(mde * (1.0 + 1e-6)) >= 0.8 > share(mde * (1.0 - 1e-6))
    assert finite >= 1


@pytest.mark.parametrize("scale", [2.0 ** -30, 1.0, 1e5, 1e7])
def test_under_the_reference_rule_the_mde_is_the_analysiss_whatever_the_units_of_the_response(scale):
    """The reference clips an interval's ends to +-1e10 and replaces one wider than 1e6 standard errors by the
    estimate +- 3c standard errors, constants in the units of the fit. The analysis fits in units of the return, where
    the 2-pair intervals that reach the clip are replaced; in the simulation's units, with the responses 1e5 times
    larger, they are not (the test's power), and the minimum detectable return must still be the analysis's."""
    pairs = _design(0, [(1, 1), (1, 1)], n_b=2, scale=scale)
    weights = _weights(pairs, 0)
    X = 1
    t = _sim(_arms(pairs), X=(X,), weights=weights, budget=_BUDGET, draws=4,
             rule="reference").program.points[0].trimmed
    wn, dS = _budget_units(pairs, pairs, weights, X)
    patterns = [np.array(A) for A in itertools.product((-1.0, 1.0), repeat=len(pairs))]

    def share(theta):
        fits = [fit_trimmed_match(theta * wn * dS + wn * A * d, wn * dS, level=0.95, rule="reference")
                for d in _windows(pairs, X) for A in patterns]
        assert all(max(abs(f.ci_lower), abs(f.ci_upper)) < 1e10 for f in fits)
        return float(np.mean([f.ci_lower > 0 or f.ci_upper < 0 for f in fits]))

    if scale >= 1e5:
        x = wn * dS / np.sum(wn * dS)
        clipped = [fit_trimmed_match(wn * A * d, x, level=0.95, rule="reference").ci_upper == 1e10
                   for d in _windows(pairs, X) for A in patterns]
        assert all(clipped)
    mde = t.mde_iroas
    assert 0 < mde < math.inf
    assert share(mde * (1.0 + 1e-6)) >= 0.8 > share(mde * (1.0 - 1e-6))


@pytest.mark.parametrize("sizes, weighted", [([(1, 1)] * 6, False), ([(1, 1), (2, 1), (1, 2), (2, 2), (1, 1), (3, 1)],
                                                                      False), ([(1, 1)] * 6, True)])
@pytest.mark.parametrize("trim", [dict(), dict(trim_rate=0.2), dict(rule="reference"), dict(max_trim_rate=0.1)])
def test_the_mde_is_the_least_effect_at_which_the_reported_interval_excludes_zero_often_enough(sizes, weighted, trim):
    pairs = _design(1, sizes, n_b=6)
    weights = _weights(pairs) if weighted else None
    t = _sim(_arms(pairs), X=(2,), weights=weights, draws=64, **trim).program.points[0].trimmed
    lo, hi = _intervals(pairs, 2, weights, **trim)
    assert t.null_rejection_rate == float(np.mean((lo > 0) | (hi < 0)))
    _same_effect(t.mde_absolute, _least_effect(lo, hi, 0.8))


@pytest.mark.parametrize("alpha, target", [(0.1, 0.9), (0.2, 0.5), (0.01, 0.8)])
def test_the_reported_test_is_at_the_analysiss_level_and_power(alpha, target):
    pairs = _design(21, [(1, 1)] * 7, n_b=6)
    t = _sim(_arms(pairs), X=(2,), draws=128, alpha=alpha, power_target=target).program.points[0].trimmed
    lo, hi = _intervals(pairs, 2, alpha=alpha)
    assert t.null_rejection_rate == float(np.mean((lo > 0) | (hi < 0)))
    _same_effect(t.mde_absolute, _least_effect(lo, hi, target))


def test_an_interval_unbounded_too_often_detects_no_effect():
    """With few pairs of unequal spend, Trimmed Match's interval can be the whole line (its studentized trimmed mean
    stays below the critical value however far the return is), and a test that never rejects detects nothing."""
    pairs = _design(0, [(1, 1), (3, 1), (1, 1)], n_b=5)
    lo, hi = _intervals(pairs, 2)
    assert np.all(np.isinf(lo)) and np.all(np.isinf(hi))
    power = _sim(_arms(pairs), X=(2,), draws=8, budget=_BUDGET)
    t = power.program.points[0].trimmed
    assert t.mde_absolute == math.inf and t.mde_iroas == math.inf and t.null_rejection_rate == 0.0
    assert np.isfinite(t.rmse)
    assert power.budget_for_iroas(2.0, 2, estimator="trimmed") == math.inf


def test_the_windows_are_every_run_of_x_held_out_periods():
    pairs = _design(3, [(1, 1)] * 5, n_b=9)
    power = _sim(_arms(pairs), X=(0, 1, 4, 9, 10), draws=32)
    got = [pt.trimmed.windows for pt in power.program.points]
    assert got == [0, 9, 6, 1, 0]
    one = power.program.points[3].trimmed
    assert one.rmse == pytest.approx(one.rmse_median) and one.rmse == pytest.approx(one.rmse_max)
    for none in (power.program.points[0].trimmed, power.program.points[4].trimmed):
        assert (none.draws, none.exact) == (0, False)
        assert math.isnan(none.rmse) and math.isnan(none.ratio_rmse) and math.isnan(none.rmse_max)
        assert math.isnan(none.rmse_median)
        assert math.isnan(none.mde_absolute) and math.isnan(none.null_rejection_rate)


def test_every_pattern_is_drawn_once_when_there_are_no_more_than_the_draws():
    pairs = _design(4, [(1, 1)] * 8, n_b=5)
    power = _sim(_arms(pairs, 3), X=(2,), draws=200)
    assert (power.arms["A"].points[0].trimmed.draws, power.arms["A"].points[0].trimmed.exact) == (8, True)
    assert (power.arms["B"].points[0].trimmed.draws, power.arms["B"].points[0].trimmed.exact) == (32, True)
    assert (power.program.points[0].trimmed.draws, power.program.points[0].trimmed.exact) == (200, False)


def test_the_seed_fixes_the_draws():
    pairs = _design(5, [(1, 1)] * 9, n_b=6)
    a = _sim(_arms(pairs), X=(2,), draws=50, seed=7).program.points[0].trimmed
    b = _sim(_arms(pairs), X=(2,), draws=50, seed=7).program.points[0].trimmed
    c = _sim(_arms(pairs), X=(2,), draws=50, seed=8).program.points[0].trimmed
    assert _same(a, b)
    assert c.rmse != a.rmse
    assert c.ratio_rmse == a.ratio_rmse


def test_the_estimate_does_not_depend_on_the_fits_interval_level():
    """The fits run at the analysis's level 1 - alpha, and the estimate, so the root mean square error, does not
    depend on it: section 6 chooses the trim by the 50% interval, and the root of the trimmed mean involves no
    threshold."""
    rng = np.random.default_rng(6)
    for rule, kw in [("paper", {}), ("paper", dict(trim_rate=0.1)), ("reference", {})]:
        for _ in range(20):
            n = int(rng.integers(4, 30))
            y, x = rng.standard_t(2, n), rng.uniform(0.2, 3.0, n)
            ests = {fit_trimmed_match(y, x, level=lv, rule=rule, **kw).estimate for lv in (0.5, 0.8, 0.95)}
            assert len(ests) == 1


def test_one_arm_shares_the_programs_simulation(monkeypatch):
    rows = []
    real_one, real_batch = trimmed_power.fit_trimmed_match, trimmed_power.fit_trimmed_match_batch
    monkeypatch.setattr(trimmed_power, "fit_trimmed_match", lambda y, x, **kw: rows.append(1) or real_one(y, x, **kw))
    monkeypatch.setattr(trimmed_power, "fit_trimmed_match_batch",
                        lambda Y, x, **kw: rows.extend([1] * len(Y)) or real_batch(Y, x, **kw))
    pairs = _design(7, [(1, 1), (2, 1), (1, 1), (1, 2), (2, 2), (1, 1), (1, 1), (2, 1)], n_b=5)
    power = _sim(_arms(pairs), X=(2,), draws=30)
    assert _same(power.arms["A"].points[0].trimmed, power.program.points[0].trimmed)
    assert len(rows) == 30 * 4


def test_a_common_spend_contrast_takes_the_batched_fit(monkeypatch):
    calls = {"one": 0, "batch": 0}
    real_one, real_batch = trimmed_power.fit_trimmed_match, trimmed_power.fit_trimmed_match_batch

    def one(y, x, **kw):
        calls["one"] += 1
        return real_one(y, x, **kw)

    def batch(Y, x, **kw):
        calls["batch"] += 1
        return real_batch(Y, x, **kw)

    monkeypatch.setattr(trimmed_power, "fit_trimmed_match", one)
    monkeypatch.setattr(trimmed_power, "fit_trimmed_match_batch", batch)
    pairs = _design(8, [(1, 1)] * 9, n_b=6)
    got = _sim(_arms(pairs), X=(2, 3), draws=40).program.points
    assert calls == {"one": 0, "batch": 2}
    monkeypatch.setattr(trimmed_power, "fit_trimmed_match_batch", real_batch)
    calls["batch"] = 0
    varying = _design(8, [(1, 1)] * 8 + [(2, 1)], n_b=6)
    _sim(_arms(varying), X=(2,), draws=40)
    assert calls == {"one": 5 * 40, "batch": 0}
    # the batched path's errors are the per-draw fit's
    wn = _pair_shares(pairs, None)
    signs = np.random.default_rng(0).choice((-1.0, 1.0), size=(40, 9))
    for pt, X in zip(got, (2, 3)):
        errs = [real_one(wn * A * d, np.full(9, 1.0 / 9)).estimate for d in _windows(pairs, X) for A in signs]
        assert pt.trimmed.rmse == pytest.approx(math.sqrt(float(np.mean(np.square(errs)))), rel=1e-12)


@pytest.mark.parametrize("elements", [1, 7, 50])
def test_the_batched_fit_takes_the_draws_in_chunks(monkeypatch, elements):
    """A bounded number of responses per batched call, every draw fitted once, in order."""
    pairs = _design(20, [(1, 1)] * 9, n_b=6)
    whole = _sim(_arms(pairs), X=(2,), draws=13).program.points[0].trimmed
    sizes = []
    real = trimmed_power.fit_trimmed_match_batch
    monkeypatch.setattr(trimmed_power, "_BATCH_ELEMENTS", elements)
    monkeypatch.setattr(trimmed_power, "fit_trimmed_match_batch",
                        lambda Y, x, **kw: sizes.append(len(Y)) or real(Y, x, **kw))
    chunked = _sim(_arms(pairs), X=(2,), draws=13).program.points[0].trimmed
    assert _same(chunked, whole)
    step = max(1, elements // 9)
    assert sizes == [step] * (65 // step) + ([65 % step] if 65 % step else [])


def test_the_simulated_pairs_are_the_levels_own_with_the_programs_coins_unshared():
    """Each level is simulated on its own pairs, with weights renormalised over them."""
    pairs = _design(9, [(1, 1), (2, 1), (1, 1), (1, 2), (2, 2)], n_b=5)
    designs = _arms(pairs, 2)
    power = _sim(designs, X=(2,), draws=64)
    for name in ("A", "B"):
        t = power.arms[name].points[0].trimmed
        assert t.rmse == pytest.approx(_expected(designs[name].pairs, 2)[0], rel=1e-9)
        assert t.ratio_rmse == pytest.approx(_ratio_spread(designs[name].pairs, 2), rel=1e-12)


# --- unit: the minimum detectable return -------------------------------------------------------------------------------

_INF = math.inf


@pytest.mark.parametrize("lo, hi, target, want", [
    ([0.5, -1.0, -2.0, 1.0], [1.0, 1.0, 2.0, 2.0], 0.5, 0.0),             # half reject with no effect: attained
    ([-1.0, -2.0, -3.0, -4.0], [1.0, 2.0, 3.0, 4.0], 0.5, 2.0),           # the second end, approached from above
    ([-3.0, -1.0, -10.0, -10.0], [-2.0, 1.0, 10.0, 10.0], 0.5, 1.0),      # one below zero until 2, one above from 1
    ([-1.0, -0.5, -4.0, -2.0], [1.0, -0.25, 4.0, 2.0], 0.75, 2.0),        # a draw that stops and starts again
    ([-_INF, -1.0, -_INF], [_INF, 1.0, _INF], 0.5, _INF),                 # the whole line never excludes an effect
    ([-_INF, -1.0, -2.0], [_INF, 1.0, 2.0], 0.6, 2.0),
    ([0.0, -0.0], [0.0, -0.0], 0.8, 0.0),                                 # points at zero: zero, approached
])
def test_the_least_effect_is_the_infimum_of_the_effects_whose_share_reaches_the_power(lo, hi, target, want):
    lo, hi = np.array(lo), np.array(hi)
    got = trimmed_power._least_effect(lo, hi, target)
    assert got == want and math.copysign(1.0, got) == 1.0
    _same_effect(got, _least_effect(lo, hi, target))


def test_the_minimum_detectable_return_is_the_minimum_detectable_effect_over_the_denominator():
    res = _fit()
    for _, curve in _curves(res.power):
        for pt in curve.points[:2]:
            want = pt.trimmed.mde_absolute * pt.post_periods / (_BUDGET * curve.spend_per_budget)
            assert pt.trimmed.mde_iroas == pytest.approx(want, rel=1e-12)


def test_without_a_budget_the_minimum_detectable_return_is_nan_and_the_rmse_is_the_same():
    a, b = _fit(budget=None), _fit()
    for (_, ca), (_, cb) in zip(_curves(a.power), _curves(b.power)):
        for pa, pb in zip(ca.points, cb.points):
            assert math.isnan(pa.trimmed.mde_iroas)
            assert _same(pa.trimmed, dataclasses.replace(pb.trimmed, mde_iroas=math.nan))


def test_the_budget_can_come_before_or_after_the_simulation():
    pairs = _design(10, [(1, 1), (2, 1), (1, 2), (1, 1), (2, 2)], n_b=6)
    weights = _weights(pairs, 1)
    designs = _arms(pairs, 3)
    power = _power(designs, weights=weights)
    kw = dict(draws=32, unit_weights=weights)
    first = power_with_budget(simulate_trimmed_power(power, designs, **kw), _BUDGET)
    then = simulate_trimmed_power(power_with_budget(power, _BUDGET), designs, **kw)
    for (_, ca), (_, cb) in zip(_curves(first), _curves(then)):
        for pa, pb in zip(ca.points, cb.points):
            assert _same(pa.trimmed, pb.trimmed)
            assert not math.isnan(pa.trimmed.mde_iroas)


def test_the_budget_for_a_trimmed_match_return():
    """The budget whose minimum detectable return is the one asked: infinite where the interval detects no effect."""
    res = _fit(budget=None)
    power = res.power
    finite = 0
    for level, curve in _curves(power):
        pt = curve.points[1]
        b = power.budget_for_iroas(2.0, pt.post_periods, level=level, estimator="trimmed")
        assert b == pytest.approx(pt.trimmed.mde_absolute * pt.post_periods / (2.0 * curve.spend_per_budget),
                                  rel=1e-12)
        if math.isinf(b):
            continue
        finite += 1
        back = power_with_budget(power, b)
        got = back.program if level == "program" else back.arms[level]
        assert got.points[1].trimmed.mde_iroas == pytest.approx(2.0, rel=1e-12)
    assert finite >= 1
    assert power.budget_for_iroas(2.0, 4) == power.budget_for_iroas(2.0, 4, estimator="ratio")
    assert math.isnan(power.budget_for_iroas(2.0, 7, estimator="trimmed"))


def test_the_summary_reports_trimmed_match():
    res = _fit()
    s = res.power.summary()
    same = np.testing.assert_array_equal       # nan where the horizon outruns the held-out window
    points = res.power.program.points
    same(s["program_trimmed_rmse"].to_numpy(), [pt.trimmed.rmse for pt in points])
    same(s["program_trimmed_mde_abs"].to_numpy(), [pt.trimmed.mde_absolute for pt in points])
    same(s["program_trimmed_null_rejection_rate"].to_numpy(), [pt.trimmed.null_rejection_rate for pt in points])
    same(s["program_trimmed_mde_iroas"].to_numpy(), [pt.trimmed.mde_iroas for pt in points])
    for arm, curve in res.power.arms.items():
        same(s[f"arm_{arm}_trimmed_mde_iroas"].to_numpy(), [pt.trimmed.mde_iroas for pt in curve.points])
    assert np.isfinite(s["program_trimmed_mde_iroas"].to_numpy()[:2]).all()
    plain = _fit(budget=None).power.summary()
    assert {"program_trimmed_rmse", "program_trimmed_mde_abs", "program_trimmed_null_rejection_rate"} <= set(plain)
    assert "program_trimmed_mde_iroas" not in plain
    assert not any("trimmed" in c for c in _fit(sims=0).power.summary().columns)


def test_the_fit_simulates_its_own_design():
    """The estimator hands the simulation the design judged on the held-out weeks, and the weights: the same numbers as
    a direct call."""
    for weighted in (False, True):
        res = _fit(weighted=weighted, budget=None)
        df = make_seasonal_sales_panel(units_per_arm=6, arms=("A", "B"), T=60, seed=0, covariates=True)
        weights = df.groupby("unit")["population"].mean().to_dict() if weighted else None
        stripped = dataclasses.replace(
            res.power, program=dataclasses.replace(res.power.program, points=[
                dataclasses.replace(p, trimmed=None) for p in res.power.program.points]),
            arms={a: dataclasses.replace(c, points=[dataclasses.replace(p, trimmed=None) for p in c.points])
                  for a, c in res.power.arms.items()})
        again = simulate_trimmed_power(stripped, res.held_out_designs, draws=20, unit_weights=weights)
        for (_, ca), (_, cb) in zip(_curves(res.power), _curves(again)):
            for pa, pb in zip(ca.points, cb.points):
                assert _same(pa.trimmed, pb.trimmed)


# --- edge cases --------------------------------------------------------------------------------------------------------

def test_a_level_with_one_pair_has_no_trimmed_match_but_has_its_ratio_spread():
    pairs = _design(11, [(1, 1)] * 5, n_b=6)
    power = _sim(_arms(pairs, 4), X=(2,), draws=16)
    t = power.arms["B"].points[0].trimmed
    assert (t.draws, t.exact, t.windows) == (0, False, 5)
    assert math.isnan(t.rmse) and math.isnan(t.rmse_median) and math.isnan(t.rmse_max) and math.isnan(t.mde_iroas)
    assert math.isnan(t.mde_absolute) and math.isnan(t.null_rejection_rate)
    assert t.ratio_rmse == pytest.approx(_ratio_spread(pairs[4:], 2), rel=1e-12)
    assert np.isfinite(power.program.points[0].trimmed.rmse)


def test_a_level_with_no_pairs():
    pairs = _design(12, [(1, 1)] * 4, n_b=6)
    designs = {"A": types.SimpleNamespace(pairs=pairs), "empty": types.SimpleNamespace(pairs=[])}
    t = _sim(designs, X=(2,), draws=16).arms["empty"].points[0].trimmed
    assert (t.windows, t.draws, t.exact) == (0, 0, False)
    assert math.isnan(t.rmse) and math.isnan(t.ratio_rmse)
    assert math.isnan(t.mde_absolute) and math.isnan(t.null_rejection_rate)


def test_residuals_of_zero_give_errors_of_zero():
    """Every interval is the point zero: no draw rejects without an effect, and every effect above zero is detected,
    so the least effect detected is zero, approached and not attained."""
    pairs = [dataclasses.replace(p, ratio_resid=np.zeros(6)) for p in _design(13, [(1, 1), (2, 1), (1, 1)], 6)]
    t = _sim(_arms(pairs), X=(2,), budget=_BUDGET, draws=8).program.points[0].trimmed
    assert (t.rmse, t.rmse_max, t.ratio_rmse, t.mde_iroas) == (0.0, 0.0, 0.0, 0.0)
    assert (t.mde_absolute, t.null_rejection_rate) == (0.0, 0.0)
    assert math.copysign(1.0, t.mde_absolute) == 1.0


def test_a_pair_without_a_ratio_residual_falls_back_to_its_centred_full_pre_gap():
    pairs = _design(14, [(1, 1)] * 3, n_b=6)
    short = dataclasses.replace(pairs[0], ratio_resid=np.zeros(1))
    gap = np.asarray(short.treatment_mean) - np.asarray(short.control_mean)
    full = dataclasses.replace(pairs[0], ratio_resid=gap - gap.mean())
    a = _sim(_arms([short] + pairs[1:]), X=(2,), draws=8).program.points[0].trimmed
    b = _sim(_arms([full] + pairs[1:]), X=(2,), draws=8).program.points[0].trimmed
    assert a.windows == 0 and b.windows == 0      # the other pairs' 6 periods against the fallback's 12
    pairs12 = [dataclasses.replace(p, ratio_resid=np.resize(p.ratio_resid, 12)) for p in pairs[1:]]
    a = _sim(_arms([short] + pairs12), X=(2,), draws=8).program.points[0].trimmed
    b = _sim(_arms([full] + pairs12), X=(2,), draws=8).program.points[0].trimmed
    assert a.windows == 11 and _same(a, b)


def test_supergeo_pairs_of_unequal_halves_are_simulated():
    res = _fit()
    sizes = {(len(p.treatment), len(p.control)) for d in res.arm_designs.values() for p in d.pairs}
    assert len(sizes) > 1
    assert all(np.isfinite(pt.trimmed.rmse) for _, c in _curves(res.power) for pt in c.points[:2])


# --- failure -----------------------------------------------------------------------------------------------------------

def test_a_fixed_trim_that_leaves_fewer_than_two_pairs_is_reported_with_its_level():
    pairs = _design(15, [(1, 1)] * 7, n_b=5)
    with pytest.raises(MlsynthDataError, match=r"level 'B'.*fewer than two pairs"):
        _sim(_arms(pairs, 4), X=(2,), draws=8, trim_rate=0.25)


@pytest.mark.parametrize("draws", [0, -3, 2.5, True, "200", None])
def test_draws_must_be_a_positive_integer(draws):
    pairs = _design(17, [(1, 1)] * 4, n_b=5)
    with pytest.raises(MlsynthConfigError, match="draws must be a positive integer"):
        _sim(_arms(pairs), X=(2,), draws=draws)


@pytest.mark.parametrize("seed", [-1, 1.5, True, None])
def test_the_seed_must_be_a_non_negative_integer(seed):
    pairs = _design(17, [(1, 1)] * 4, n_b=5)
    with pytest.raises(MlsynthConfigError, match="seed must be a non-negative integer"):
        _sim(_arms(pairs), X=(2,), draws=8, seed=seed)


@pytest.mark.parametrize("kw, what", [
    (dict(rule="median"), "rule must be 'paper' or 'reference'"),
    (dict(trim_rate=-0.1), "trim_rate must be a number in"),
    (dict(trim_rate=0.5, max_trim_rate=0.49), "trim_rate must be a number in"),
    (dict(trim_rate=float("nan")), "trim_rate must be a number in"),
    (dict(trim_rate="0.1"), "trim_rate must be a number in"),
    (dict(max_trim_rate=0.5), "max_trim_rate must be a number in"),
    (dict(max_trim_rate=-0.01), "max_trim_rate must be a number in"),
    (dict(max_trim_rate=True), "max_trim_rate must be a number in"),
    (dict(trim_rate=0.3, max_trim_rate=0.2), "exceeds max_trim_rate"),
])
def test_the_trim_settings_are_checked_before_any_fit(kw, what):
    """A level with one pair runs no fit, so these are refused by the simulation's own check."""
    pairs = _design(17, [(1, 1)], n_b=5)
    with pytest.raises(MlsynthConfigError, match=what):
        _sim(_arms(pairs), X=(2,), draws=8, **kw)


def test_the_design_must_be_the_analysiss():
    pairs = _design(18, [(1, 1)] * 6, n_b=5)
    power = _power(_arms(pairs, 3))
    with pytest.raises(MlsynthDataError, match="arms are not the power analysis's"):
        simulate_trimmed_power(power, {"A": types.SimpleNamespace(pairs=pairs)}, draws=8)


def test_a_unit_without_a_weight_is_reported():
    pairs = _design(19, [(1, 1)] * 4, n_b=5)
    weights = _weights(pairs)
    power = _power(_arms(pairs), weights=weights)
    weights.pop(pairs[2].control[0])
    with pytest.raises(MlsynthDataError, match="has no aggregation weight"):
        simulate_trimmed_power(power, _arms(pairs), draws=8, unit_weights=weights)


def test_the_budget_for_a_trimmed_match_return_needs_the_simulation():
    with pytest.raises(MlsynthConfigError, match="power_simulations"):
        _fit(sims=0, budget=None).power.budget_for_iroas(2.0, 4, estimator="trimmed")


def test_an_unknown_estimator_is_refused():
    with pytest.raises(MlsynthConfigError, match="estimator must be 'ratio' or 'trimmed'"):
        _fit(budget=None).power.budget_for_iroas(2.0, 4, estimator="median")


@pytest.mark.parametrize("sims", [-1, 2.5, True, False, "many"])
def test_the_config_refuses_a_count_that_is_not_a_whole_number_of_draws(sims):
    with pytest.raises(MlsynthConfigError, match="power_simulations"):
        PANGEO(_cfg(power_simulations=sims))


def test_the_simulation_needs_the_power_analysis():
    with pytest.raises(MlsynthConfigError, match="power_simulations needs compute_power"):
        PANGEO(_cfg(power_simulations=20, compute_power=False))


@pytest.mark.parametrize("kw", [dict(trim_rate=0.1), dict(max_trim_rate=0.3), dict(trim_rule="reference")])
def test_trim_settings_without_trimmed_match_or_the_simulation_are_refused(kw):
    with pytest.raises(MlsynthConfigError, match="need trimmed_match=True or power_simulations"):
        PANGEO(_cfg(power_simulations=0, **kw))


# --- properties --------------------------------------------------------------------------------------------------------

_SIZES = st.lists(st.sampled_from([(1, 1), (1, 1), (2, 1), (1, 2), (2, 2), (3, 1)]), min_size=2, max_size=6)


@_PROPS
@given(seed=st.integers(0, 10_000), sizes=_SIZES, n_b=st.integers(2, 8), X=st.integers(1, 9),
       weighted=st.booleans())
def test_property_no_trimming_over_every_pattern_is_the_ratios_exact_spread(seed, sizes, n_b, X, weighted):
    pairs = _design(seed, sizes, n_b)
    weights = _weights(pairs, seed) if weighted else None
    t = _sim(_arms(pairs), X=(X,), weights=weights, draws=2 ** len(pairs), trim_rate=0.0).program.points[0].trimmed
    if X > n_b:
        assert t.windows == 0 and math.isnan(t.rmse) and math.isnan(t.ratio_rmse)
        return
    assert t.exact and t.windows == n_b - X + 1
    want = _ratio_spread(pairs, X, weights)
    assert t.ratio_rmse == pytest.approx(want, rel=1e-12, abs=0.0)
    assert t.rmse == pytest.approx(want, rel=1e-9, abs=0.0)


@_PROPS
@given(seed=st.integers(0, 10_000), sizes=_SIZES, n_b=st.integers(2, 8), X=st.integers(1, 8),
       draws=st.integers(1, 80), weighted=st.booleans(), rule=st.sampled_from(["paper", "reference"]))
def test_property_the_window_summaries_order_and_pool(seed, sizes, n_b, X, draws, weighted, rule):
    pairs = _design(seed, sizes, n_b)
    weights = _weights(pairs, seed) if weighted else None
    t = _sim(_arms(pairs), X=(X,), weights=weights, draws=draws, rule=rule).program.points[0].trimmed
    if X > n_b:
        return
    assert t.draws == min(draws, 2 ** len(pairs)) if t.exact else t.draws == draws
    assert t.exact == (2 ** len(pairs) <= draws)
    assert 0.0 <= t.rmse_median <= t.rmse_max
    assert t.rmse <= t.rmse_max * (1.0 + 1e-12)
    if t.windows == 1:
        assert t.rmse == pytest.approx(t.rmse_max, rel=1e-12)


@_PROPS
@given(seed=st.integers(0, 10_000), sizes=_SIZES, n_b=st.integers(2, 7), X=st.integers(1, 7),
       c=st.sampled_from([1e-6, 0.5, -3.0, 1e5]), wscale=st.sampled_from([1e-3, 7.0, 1e4]),
       rule=st.sampled_from(["paper", "reference"]))
def test_property_errors_scale_with_the_residuals_and_ignore_the_weights_unit(seed, sizes, n_b, X, c, wscale, rule):
    pairs = _design(seed, sizes, n_b)
    weights = _weights(pairs, seed)
    kw = dict(X=(X,), draws=2 ** len(pairs), rule=rule)
    base = _sim(_arms(pairs), weights=weights, **kw).program.points[0].trimmed
    if X > n_b:
        return
    scaled = [dataclasses.replace(p, ratio_resid=c * np.asarray(p.ratio_resid)) for p in pairs]
    t = _sim(_arms(scaled), weights=weights, **kw).program.points[0].trimmed
    for f in ("rmse", "rmse_median", "rmse_max", "ratio_rmse", "mde_absolute"):
        assert getattr(t, f) == pytest.approx(abs(c) * getattr(base, f), rel=1e-7)
    assert t.null_rejection_rate == base.null_rejection_rate
    unit = {m: wscale * v for m, v in weights.items()}
    t = _sim(_arms(pairs), weights=unit, **kw).program.points[0].trimmed
    for f in ("rmse", "rmse_median", "rmse_max", "ratio_rmse", "mde_absolute"):
        assert getattr(t, f) == pytest.approx(getattr(base, f), rel=1e-7)
    assert t.null_rejection_rate == base.null_rejection_rate


@_PROPS
@given(K=st.integers(2, 8), seed=st.integers(0, 10_000), spread=st.sampled_from([1.0, 10.0, 1e3, 1e6]),
       scale=st.sampled_from([0.0, 2.0 ** -500, 1e-8, 1.0, 1e8, 2.0 ** 500]),
       level=st.sampled_from([0.5, 0.95, 0.99]))
def test_property_in_the_fits_units_every_estimate_and_standard_error_is_at_most_one(K, seed, spread, scale, level):
    """The fits take the responses times 2^-e: every estimate lies between the least and largest Y_k / x_k, and the
    reference's standard error is at most sqrt(K) max|r_k| over the untrimmed spend, so responses at most
    b = 2 min x / (sqrt(K) (1 + max x / min x)) put both at or below one, and an interval reaching the clip is
    replaced: no end is the clip."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, spread, K)
    x = x / x.sum()
    contrib = scale * rng.standard_t(2, (3, K))
    e = trimmed_power._scale_exponent(contrib, x)
    assert isinstance(e, int)
    if scale == 0.0:
        assert e == 0
        return
    b = 2.0 * x.min() / (math.sqrt(K) * (1.0 + x.max() / x.min()))
    assert np.max(np.abs(np.ldexp(contrib, -e))) <= b < np.max(np.abs(np.ldexp(contrib, 2 - e)))
    for c in contrib:
        for A in rng.choice([-1.0, 1.0], size=(4, K)):
            f = fit_trimmed_match(np.ldexp(c * A, -e), x, level=level, rule="reference")
            assert abs(f.estimate) <= 1.0 and f.std_error <= 1.0
            assert max(abs(f.ci_lower), abs(f.ci_upper)) < 1e10


@_PROPS
@given(seed=st.integers(0, 10_000), sizes=_SIZES, n_b=st.integers(2, 7), X=st.integers(1, 7),
       perm_seed=st.integers(0, 1000))
def test_property_the_pairs_order_does_not_matter_when_every_pattern_is_drawn(seed, sizes, n_b, X, perm_seed):
    pairs = _design(seed, sizes, n_b)
    order = np.random.default_rng(perm_seed).permutation(len(pairs))
    kw = dict(X=(X,), draws=2 ** len(pairs))
    a = _sim(_arms(pairs), **kw).program.points[0].trimmed
    b = _sim(_arms([pairs[i] for i in order]), **kw).program.points[0].trimmed
    if X > n_b:
        return
    for f in ("rmse", "rmse_median", "rmse_max", "ratio_rmse", "mde_absolute"):
        assert getattr(b, f) == pytest.approx(getattr(a, f), rel=1e-9)
    assert b.null_rejection_rate == a.null_rejection_rate


@_PROPS
@given(seed=st.integers(0, 10_000), sizes=_SIZES, n_b=st.integers(2, 6), X=st.integers(1, 6), weighted=st.booleans(),
       rule=st.sampled_from(["paper", "reference"]), alpha=st.sampled_from([0.01, 0.05, 0.1, 0.3]),
       target=st.sampled_from([0.5, 0.8, 0.9, 0.99]), scale=st.sampled_from([2.0 ** -30, 1.0, 1e5, 1e8]))
def test_property_the_mde_is_the_least_effect_the_reported_interval_detects(seed, sizes, n_b, X, weighted, rule,
                                                                            alpha, target, scale):
    pairs = _design(seed, sizes, n_b, scale=scale)
    weights = _weights(pairs, seed) if weighted else None
    t = _sim(_arms(pairs), X=(X,), weights=weights, draws=2 ** len(pairs), rule=rule, alpha=alpha,
             power_target=target).program.points[0].trimmed
    if X > n_b:
        assert math.isnan(t.mde_absolute) and math.isnan(t.null_rejection_rate)
        return
    lo, hi = _intervals(pairs, X, weights, alpha, rule=rule)
    assert t.null_rejection_rate == float(np.mean((lo > 0) | (hi < 0)))
    _same_effect(t.mde_absolute, _least_effect(lo, hi, target))


@_PROPS
@given(seed=st.integers(0, 10_000), sizes=_SIZES, n_b=st.integers(2, 7), X=st.integers(1, 7), draws=st.integers(1, 80),
       weighted=st.booleans(), rule=st.sampled_from(["paper", "reference"]),
       alphas=st.lists(st.sampled_from([0.01, 0.05, 0.1, 0.2]), min_size=2, max_size=2, unique=True),
       targets=st.lists(st.sampled_from([0.5, 0.8, 0.9]), min_size=2, max_size=2, unique=True))
def test_property_a_stricter_level_or_a_higher_power_needs_a_larger_effect(seed, sizes, n_b, X, draws, weighted, rule,
                                                                         alphas, targets):
    """Under the paper's rule a smaller alpha widens every draw's interval about the same estimate (the trim does not
    depend on the level, and the interval of a larger critical value contains that of a smaller one), so each draw
    rejects at fewer effects. The reference's replacement of a wide interval is not nested in the other levels'
    intervals (the next test), so there only the rmse is compared across levels. A higher power_target asks more of
    the same draws under either rule."""
    pairs = _design(seed, sizes, n_b)
    weights = _weights(pairs, seed) if weighted else None
    (strict, loose), (low, high) = sorted(alphas), sorted(targets)

    def run(alpha, target):
        return _sim(_arms(pairs), X=(X,), weights=weights, draws=draws, rule=rule, alpha=alpha,
                    power_target=target).program.points[0].trimmed

    base = run(loose, low)
    if X > n_b:
        return
    tighter, more = run(strict, low), run(loose, high)
    if rule == "paper":
        assert tighter.null_rejection_rate <= base.null_rejection_rate
        assert tighter.mde_absolute >= base.mde_absolute
    assert more.null_rejection_rate == base.null_rejection_rate
    assert more.mde_absolute >= base.mde_absolute
    assert (tighter.rmse, more.rmse) == (base.rmse, base.rmse)


def test_under_the_reference_rule_a_stricter_level_can_need_a_smaller_effect():
    """The reference replaces an interval wider than 1e6 standard errors by the estimate +- 3c standard errors. On
    these three pairs every drawn 99% interval is that wide and becomes the estimate +- 7.7 standard errors, while the
    80% intervals are kept and reach up to 10.4 standard errors from the estimate on one side: the 99% test detects a
    smaller effect than the 80% one."""
    pairs = _design(1360, [(1, 2), (2, 1), (1, 1)], n_b=2)
    weights = _weights(pairs, 1360)

    def run(alpha):
        return _sim(_arms(pairs), X=(1,), weights=weights, draws=2, rule="reference",
                    alpha=alpha).program.points[0].trimmed

    strict, loose = run(0.01), run(0.2)
    assert strict.mde_absolute < loose.mde_absolute
    assert strict.null_rejection_rate < loose.null_rejection_rate
    lo, hi = _intervals(pairs, 1, weights, 0.01, rule="reference")
    lo_80, hi_80 = _intervals(pairs, 1, weights, 0.2, rule="reference")
    assert np.any(hi_80 > hi)


@_PROPS
@given(seed=st.integers(0, 10_000), n=st.integers(2, 40), theta=st.floats(-1e3, 1e3), c=st.floats(1e-3, 1e3),
       rule=st.sampled_from(["paper", "reference"]), fixed=st.booleans())
def test_property_trimmed_match_is_equivariant_so_nothing_is_injected_and_spend_is_normalised(
        seed, n, theta, c, rule, fixed):
    """The simulation's two premises: a common return theta shifts the estimate and both ends of the interval by
    theta (so the error does not depend on the return, none is injected, and the draw's interval with the effect is
    its interval without it moved by theta), and spend scaled by c scales them by 1/c (so the fits run on spend
    normalised to sum to one, and the iROAS error and interval are those over B g / X). An unbounded end stays
    unbounded."""
    rng = np.random.default_rng(seed)
    y, x = rng.standard_t(2, n) * 10.0, rng.uniform(0.1, 2.0, n)
    kw = dict(rule=rule, trim_rate=0.0 if fixed else None, level=0.95)
    base = fit_trimmed_match(y, x, **kw)
    size = float(np.abs(y).sum() / np.abs(x).sum()) + abs(theta)
    moved = fit_trimmed_match(y + theta * x, x, **kw)
    scaled = fit_trimmed_match(y, c * x, **kw)
    assert moved.estimate - theta == pytest.approx(base.estimate, abs=1e-9 * size)
    assert scaled.estimate * c == pytest.approx(base.estimate, rel=1e-9, abs=1e-12 * size)
    for end in ("ci_lower", "ci_upper"):
        want = getattr(base, end)
        if math.isinf(want):
            assert getattr(moved, end) == want and getattr(scaled, end) == want
            continue
        tol = 1e-9 * (size + abs(want))
        assert getattr(moved, end) - theta == pytest.approx(want, abs=tol)
        assert getattr(scaled, end) * c == pytest.approx(want, rel=1e-9, abs=tol)
