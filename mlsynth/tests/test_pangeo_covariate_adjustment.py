"""PANGEO's effect step adjusted for time-varying covariates the treatment cannot move (issue 1334).

The slopes come from ``outcome ~ covariates | market + period`` on the pre-period rows, through the shared
:func:`mlsynth.utils.covariate_adjustment.twfe_covariate_beta`. Each market's outcome then loses the slope times how
far its covariate sits from the all-market mean of that period, centred at the market's pre-period mean of that
distance, and the effects are estimated on what is left. With ``adjust_mean_regressor`` the all-market mean of each
covariate is also a regressor of the augmented DiD.

What the tests pin:

- a covariate effect planted in a panel is removed, and the planted treatment effect is read back;
- the slopes, the adjusted outcome and the regressors are fixed before the coins: the post-period rows never enter
  the fit, and an effect added to the treated markets' post rows moves the estimate one for one;
- every difference of halves is the one Kranz's two-step gives, read against the shared helper's own output;
- with the regressor on, subtracting the whole covariate effect gives the same estimate, test and interval;
- the invariances: a market-specific constant or a rescaling of a covariate changes nothing; a period-specific constant
  changes nothing in the slopes, in any difference of halves, or (regressor off) in the augmented DiD;
- the sign-flip test with regressors is the share of refitted flips at least as far out.
"""
from __future__ import annotations

import dataclasses
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
from mlsynth.utils.pangeo_helpers import effects
from mlsynth.utils.pangeo_helpers.covariate_effects import (
    AdjustedOutcome,
    CovariateAdjustment,
    adjust_for_covariates,
    kept_regressors,
)
from mlsynth.utils.pangeo_helpers.effects import compute_pangeo_effects
from mlsynth.utils.pangeo_helpers.setup import build_post_matrix, prepare_pangeo_inputs

_PROPS = dict(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
BETA = (2.0, -1.0)
T_PRE, T_POST = 30, 6


def _panel(seed=0, n=12, t_pre=T_PRE, t_post=T_POST, beta=BETA, noise=0.05, loading_sd=0.2, arms=("A",),
           weights=False):
    """Markets with a level, a loading on a random-walk factor, and covariates made of a part every market shares
    and a part of its own. ``noise=0`` and ``loading_sd=0`` leave ``a_i + f_t + x'beta`` exactly."""
    rng = np.random.default_rng(seed)
    T, q = t_pre + t_post, len(beta)
    f = np.cumsum(rng.normal(size=T)) * 0.3
    common = rng.normal(size=(T, q))
    rows = []
    for arm in arms:
        a = rng.normal(10.0, 1.0, n)
        lam = 1.0 + loading_sd * rng.normal(size=n)
        x = common[None] + rng.normal(size=(n, T, q))
        y = a[:, None] + lam[:, None] * f[None] + x @ np.asarray(beta) + noise * rng.normal(size=(n, T))
        pop = rng.uniform(1.0, 5.0, n)
        for i in range(n):
            for t in range(T):
                rows.append((f"{arm}{i:02d}", t, arm, int(t >= t_pre), y[i, t], pop[i], *x[i, t]))
    d = pd.DataFrame(rows, columns=["unit", "time", "arm", "post_col", "sales", "pop"] + [f"x{j + 1}" for j in range(q)])
    return d if weights else d.drop(columns="pop")


def _cfg(d, **kw):
    cfg = dict(df=d, outcome="sales", arm="arm", unitid="unit", time="time", post_col="post_col",
               max_supergeo_size=1, compute_power=False, display_graphs=False)
    cfg.update(kw)
    return cfg


def _fit(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _treated(res):
    return sorted(u for u, a in res.assignment.items() if a == "treatment")


def _plant(d, treated, tau):
    d = d.copy()
    d.loc[(d.post_col == 1) & d.unit.isin(treated), "sales"] += tau
    return d


def _step(frame, res, covariates=("x1", "x2"), *, mean_regressor=True, augment=True, trend=False, weight_col=None,
          alpha=0.1):
    """The effect step as the estimator runs it, on a design solved once."""
    pre, post = frame[frame.post_col == 0], frame[frame.post_col == 1]
    inputs = prepare_pangeo_inputs(df=pre, outcome="sales", arm="arm", unitid="unit", time="time",
                                   weight_col=weight_col)
    Y_post, _ = build_post_matrix(post, inputs, "sales", "unit", "time")
    adjusted = None
    if covariates:
        adjusted = adjust_for_covariates(pre, post, inputs, Y_post, list(covariates), outcome="sales", unitid="unit",
                                         time="time", mean_regressor=mean_regressor, trend=trend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eff = compute_pangeo_effects(res, inputs, Y_post, alpha=alpha, augment=augment, trend=trend,
                                     adjusted=adjusted)
    return eff, adjusted, inputs, Y_post


def _numbers(eff):
    """Every number the effect step reports, flattened."""
    out = []
    for e in [eff.program] + list(eff.arms.values()):
        out += [e.att, e.att_pct, e.baseline, e.se, e.ci_lower, e.ci_upper, e.p_value, e.scale]
        out += list(np.asarray(e.observed)) + list(np.asarray(e.counterfactual))
    for v in eff.pair_att.values():
        out += list(v)
    for r in eff.randomization.values():
        out += [r.att, r.se_pair, r.se_loo, r.p_permutation, r.ci_lower_inverted, r.ci_upper_inverted]
    for r in eff.lift.values():
        out += [r.lift, r.ci_lower, r.ci_upper, r.p_value]
    for r in eff.time_based.values():
        out += [r.att, r.se, r.p_value]
    return np.asarray(out, dtype=float)


@pytest.fixture(scope="module")
def exact():
    """A panel that is exactly ``a_i + f_t + x'beta``, its design, and the markets the coins treated."""
    d = _panel(noise=0.0, loading_sd=0.0)
    res = _fit(_cfg(d))
    return d, res, _treated(res)


@pytest.fixture(scope="module")
def noisy():
    d = _panel(seed=3)
    res = _fit(_cfg(d))
    return d, res, _treated(res)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_the_fit_reports_an_adjusted_effect_and_what_the_adjustment_did(noisy):
    d, _, _ = noisy
    res = _fit(_cfg(d, adjust_covariates=["x1", "x2"]))
    rep = res.effects.covariate_adjustment
    assert isinstance(rep, CovariateAdjustment)
    assert rep.covariates == ("x1", "x2") and rep.beta.shape == (2,) and np.all(np.isfinite(rep.beta))
    assert rep.n_units == 12 and rep.n_periods == T_PRE and rep.n_rows == 12 * T_PRE
    assert rep.mean_regressors == ("x1", "x2") and rep.dropped_regressors == ()
    assert set(rep.mean_adjustment) == {"program", "A"}
    assert set(rep.post_outside_range) == {"x1", "x2"}
    assert np.isfinite(res.effects.program.att) and 0.0 < res.effects.program.p_value <= 1.0
    assert res.report.effects.att == res.effects.program.att
    assert res.effects.metadata["adjust_covariates"] == ["x1", "x2"]


def test_no_adjustment_is_reported_when_none_is_asked_for(noisy):
    d, res, _ = noisy
    assert res.effects.covariate_adjustment is None
    assert "adjust_covariates" not in res.effects.metadata
    bare = _fit(_cfg(d.drop(columns=["x1", "x2"]))).effects        # covariate columns in the frame change nothing
    assert np.array_equal(_numbers(res.effects), _numbers(bare), equal_nan=True)
    assert res.effects.metadata == bare.metadata


# --- unit: a planted covariate effect is removed -------------------------------------------------------------------

@pytest.mark.parametrize("mean_regressor", [True, False])
@pytest.mark.parametrize("augment", [True, False])
@pytest.mark.parametrize("trend", [True, False])
def test_a_planted_covariate_effect_is_removed_and_the_treatment_effect_read_back(exact, mean_regressor, augment,
                                                                                   trend):
    d, res, treated = exact
    tau = 0.75
    planted = _plant(d, treated, tau)
    raw = _step(planted, res, covariates=(), augment=augment, trend=trend)[0]
    adj = _step(planted, res, mean_regressor=mean_regressor, augment=augment, trend=trend)[0]
    assert adj.program.att == pytest.approx(tau, abs=1e-8)
    assert adj.arms["A"].att == pytest.approx(tau, abs=1e-8)
    assert adj.pair_att["A"] == pytest.approx([tau] * len(adj.pair_att["A"]), abs=1e-7)
    assert adj.randomization["program"].att == pytest.approx(tau, abs=1e-9)
    assert abs(raw.program.att - tau) > 1e-2          # the covariates differ between the halves, and it shows


def test_the_slopes_are_the_planted_ones_on_an_exact_panel(exact):
    d, res, _ = exact
    rep = _step(d, res)[1].report
    assert rep.beta == pytest.approx(BETA, abs=1e-10)


def test_a_covariate_unrelated_to_the_outcome_leaves_the_effect_within_noise(noisy):
    d, res, treated = noisy
    d = _plant(d, treated, 0.5)
    d["x3"] = np.random.default_rng(11).normal(size=len(d))
    raw = _step(d, res, covariates=())[0]
    adj = _step(d, res, covariates=("x3",))[0]
    assert abs(adj.program.att - raw.program.att) < raw.randomization["program"].se_loo
    assert abs(adj.randomization["program"].att - raw.randomization["program"].att) \
        < 0.25 * raw.randomization["program"].se_loo


def test_the_adjustment_cuts_the_error_when_the_covariates_move_the_outcome(noisy):
    d, res, treated = noisy
    tau = 0.5
    d = _plant(d, treated, tau)
    raw = _step(d, res, covariates=())[0]
    adj = _step(d, res)[0]
    assert abs(adj.program.att - tau) < 0.5 * abs(raw.program.att - tau)
    assert adj.randomization["program"].se_loo < 0.5 * raw.randomization["program"].se_loo


# --- unit: fixed before the coins ----------------------------------------------------------------------------------

def test_the_post_period_rows_never_enter_the_fit(noisy):
    d, res, treated = noisy
    base = _step(d, res)[1].report.beta
    moved = _plant(d, treated, 40.0)
    moved.loc[moved.post_col == 1, ["x1", "x2"]] *= -3.0
    assert np.array_equal(_step(moved, res)[1].report.beta, base)


@settings(**_PROPS)
@given(tau=st.floats(-50.0, 50.0), mean_regressor=st.booleans(), augment=st.booleans(), trend=st.booleans())
def test_an_effect_on_the_treated_post_rows_moves_every_estimate_one_for_one(noisy, tau, mean_regressor, augment,
                                                                             trend):
    d, res, treated = noisy
    kw = dict(mean_regressor=mean_regressor, augment=augment, trend=trend)
    a = _step(d, res, **kw)[0]
    b = _step(_plant(d, treated, tau), res, **kw)[0]
    tol = 1e-9 * (1.0 + abs(tau))
    assert b.program.att - a.program.att == pytest.approx(tau, abs=tol)
    assert b.arms["A"].att - a.arms["A"].att == pytest.approx(tau, abs=tol)
    assert np.asarray(b.pair_att["A"]) - np.asarray(a.pair_att["A"]) == pytest.approx(tau, abs=10 * tol)
    assert b.randomization["program"].att - a.randomization["program"].att == pytest.approx(tau, abs=tol)


def test_the_adjusted_outcome_and_the_regressors_do_not_read_the_post_outcome(noisy):
    d, res, treated = noisy
    a = _step(d, res)[1]
    b = _step(_plant(d, treated, 7.0), res)[1]
    assert np.array_equal(a.Y_pre, b.Y_pre) and np.array_equal(a.regressors, b.regressors)
    assert np.array_equal(np.round(b.Y_post - a.Y_post, 9) != 0.0,
                          np.repeat(np.isin(sorted(d.unit.unique()), treated)[:, None], T_POST, axis=1))


# --- unit: what is taken off ---------------------------------------------------------------------------------------

def test_each_market_keeps_its_pre_period_level(noisy):
    d, res, _ = noisy
    _, adjusted, inputs, _ = _step(d, res)
    assert adjusted.Y_pre.mean(axis=1) == pytest.approx(inputs.Y.mean(axis=1), rel=1e-12)


def test_the_all_market_path_is_left_as_it_was(noisy):
    """Only what differs between markets within a period is taken off: the all-market mean moves by one constant."""
    d, res, _ = noisy
    _, adjusted, inputs, Y_post = _step(d, res)
    removed = np.hstack([inputs.Y - adjusted.Y_pre, Y_post - adjusted.Y_post]).mean(axis=0)
    assert np.ptp(removed) < 1e-10
    assert np.abs(np.hstack([inputs.Y - adjusted.Y_pre, Y_post - adjusted.Y_post])).max() > 0.1


def test_what_is_taken_off_is_the_slopes_times_the_distance_from_the_all_market_mean(noisy):
    d, res, _ = noisy
    _, adjusted, inputs, Y_post = _step(d, res)
    beta = adjusted.report.beta
    units = list(inputs.unit_names)
    X = np.stack([d.pivot(index="unit", columns="time", values=c).loc[units].to_numpy() for c in ("x1", "x2")], axis=2)
    D = X - X.mean(axis=0)
    D = D - D[:, :T_PRE].mean(axis=1, keepdims=True)
    assert np.hstack([inputs.Y - adjusted.Y_pre, Y_post - adjusted.Y_post]) == pytest.approx(D @ beta, abs=1e-10)
    assert adjusted.regressors == pytest.approx(X.mean(axis=0), abs=1e-12)


def test_every_difference_of_halves_is_the_shared_two_step_s(noisy):
    """Kranz's two-step takes off the whole ``x'beta``. What every market shares in a period cancels in a difference of
    halves, so PANGEO's contrasts are the ones the shared helper's adjusted outcome gives."""
    d, res, treated = noisy
    d = _plant(d, treated, 0.4)
    got = _step(d, res)[0]
    y2 = adjust_outcome_for_covariates(d, "unit", "time", "sales", "post_col", ["x1", "x2"],
                                       rows=(d.post_col == 0).to_numpy())
    wide = d.assign(y2=y2).pivot(index="unit", columns="time", values="y2")
    contrasts = []
    for p in res.arm_designs["A"].pairs:
        t, c = wide.loc[list(p.treatment)].mean(axis=0), wide.loc[list(p.control)].mean(axis=0)
        contrasts.append((t.iloc[T_PRE:].mean() - t.iloc[:T_PRE].mean()) - (c.iloc[T_PRE:].mean() - c.iloc[:T_PRE].mean()))
    assert got.randomization["program"].att == pytest.approx(float(np.mean(contrasts)), abs=1e-10)


@settings(**_PROPS)
@given(seed=st.integers(0, 10_000), augment=st.booleans(), trend=st.booleans(), tau=st.floats(-2.0, 2.0))
def test_with_the_regressor_on_taking_off_the_whole_covariate_effect_gives_the_same_estimate(seed, augment, trend, tau):
    """The all-market mean of ``x'beta`` is in the span of the regressors, so leaving it in the outcome or taking it
    off moves no residual: the estimate, the test and the interval are the plain two-step's with the regressor."""
    d = _panel(seed=seed, n=8, t_pre=16, t_post=4)
    res = _DESIGNS.setdefault("n8", _fit(_cfg(_panel(seed=0, n=8, t_pre=16, t_post=4))))
    d = _plant(d, _treated(res), tau)
    eff, adjusted, inputs, Y_post = _step(d, res, augment=augment, trend=trend)
    units = list(inputs.unit_names)
    X = np.stack([d.pivot(index="unit", columns="time", values=c).loc[units].to_numpy() for c in ("x1", "x2")], axis=2)
    whole = AdjustedOutcome(Y_pre=inputs.Y - X[:, :16] @ adjusted.report.beta,
                            Y_post=Y_post - X[:, 16:] @ adjusted.report.beta,
                            regressors=adjusted.regressors, report=adjusted.report)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = compute_pangeo_effects(res, inputs, Y_post, alpha=0.1, augment=augment, trend=trend, adjusted=whole)
    for a, b in [(eff.program, other.program), (eff.arms["A"], other.arms["A"])]:
        assert a.att == pytest.approx(b.att, abs=1e-8)
        assert a.p_value == b.p_value
        assert (a.ci_lower, a.ci_upper) == pytest.approx((b.ci_lower, b.ci_upper), abs=1e-7)
        assert a.scale == pytest.approx(b.scale, abs=1e-8)
    assert eff.pair_att["A"] == pytest.approx(other.pair_att["A"], abs=1e-7)


_DESIGNS: dict = {}


def test_an_adjustment_that_takes_nothing_off_is_the_unadjusted_effect(noisy):
    """The pairs' pre-period paths rebuilt from the outcome matrix are the design's own."""
    d, res, _ = noisy
    raw, _, inputs, Y_post = _step(d, res, covariates=())
    rep = _step(d, res)[1].report
    nothing = AdjustedOutcome(Y_pre=inputs.Y, Y_post=Y_post, regressors=None, report=rep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = compute_pangeo_effects(res, inputs, Y_post, alpha=0.1, adjusted=nothing)
    assert _numbers(got) == pytest.approx(_numbers(raw), rel=1e-12, abs=1e-12)
    assert got.covariate_adjustment.mean_adjustment == pytest.approx({"program": 0.0, "A": 0.0}, abs=1e-12)


# --- unit: what is reported ----------------------------------------------------------------------------------------

def test_the_mean_adjustment_is_what_came_off_each_level_s_difference_of_halves(noisy):
    d, res, _ = noisy
    raw = _step(d, res, covariates=())[0]
    adj = _step(d, res)[0]
    rep = adj.covariate_adjustment
    for level in ("program", "A"):
        assert rep.mean_adjustment[level] == pytest.approx(
            raw.randomization[level].att - adj.randomization[level].att, abs=1e-12)
    assert abs(rep.mean_adjustment["program"]) > 1e-3


def test_the_share_of_post_values_outside_the_pre_period_range_is_reported(noisy):
    d, res, _ = noisy
    d = d.copy()
    hi = d.loc[d.post_col == 0, "x1"].max()
    post = d.index[d.post_col == 1]
    d.loc[post, "x1"] = hi - 1.0
    d.loc[post[:9], "x1"] = hi + 1.0
    lo = d.loc[d.post_col == 0, "x2"].min()
    d.loc[post, "x2"] = lo + 1.0
    d.loc[post[-3:], "x2"] = lo - 1.0
    rep = _step(d, res)[1].report
    assert rep.post_outside_range == pytest.approx({"x1": 9 / len(post), "x2": 3 / len(post)}, rel=1e-12)


def test_a_post_value_on_the_edge_of_the_range_is_inside_it(noisy):
    d, res, _ = noisy
    d = d.copy()
    d.loc[d.post_col == 1, "x1"] = d.loc[d.post_col == 0, "x1"].max()
    d.loc[d.post_col == 1, "x2"] = d.loc[d.post_col == 0, "x2"].min()
    assert _step(d, res)[1].report.post_outside_range == {"x1": 0.0, "x2": 0.0}


def test_the_time_based_noise_is_the_adjusted_pairs_own_movement(exact):
    """On a panel that is exactly the covariates' effect and what the halves share, the adjusted pairs do not move."""
    d, res, _ = exact
    raw, adj = _step(d, res, covariates=())[0], _step(d, res)[0]
    assert raw.time_based["program"].se > 0.1 and raw.time_based["A"].se > 0.1
    assert adj.time_based["program"].se < 1e-9 and adj.time_based["A"].se < 1e-9


def test_without_the_regressor_none_is_built_or_named(noisy):
    d, res, _ = noisy
    adjusted = _step(d, res, mean_regressor=False)[1]
    assert adjusted.regressors is None
    assert adjusted.report.mean_regressors == () and adjusted.report.dropped_regressors == ()


def test_the_regressor_changes_the_augmented_did_and_no_difference_of_halves(noisy):
    d, res, _ = noisy
    on, off = _step(d, res)[0], _step(d, res, mean_regressor=False)[0]
    assert abs(on.program.att - off.program.att) > 1e-6
    assert on.randomization["program"].att == off.randomization["program"].att
    assert on.lift["program"].lift == off.lift["program"].lift
    assert on.time_based["program"].se == off.time_based["program"].se


# --- edge ----------------------------------------------------------------------------------------------------------

def test_a_covariate_with_no_shared_movement_is_left_out_of_the_regressors_and_named(noisy):
    """A covariate handed over as its distance from the all-market mean has an all-market mean of zero, which the
    constant reproduces."""
    d, res, _ = noisy
    d = d.copy()
    d["x1"] = d["x1"] - d.groupby("time")["x1"].transform("mean")
    eff, adjusted, _, _ = _step(d, res)
    assert adjusted.report.mean_regressors == ("x2",) and adjusted.report.dropped_regressors == ("x1",)
    assert adjusted.regressors.shape == (T_PRE + T_POST, 1)
    assert adjusted.regressors[:, 0] == pytest.approx(d.groupby("time")["x2"].mean().to_numpy(), abs=1e-12)
    assert eff.metadata["adjust_covariates"] == ["x1", "x2"] and eff.metadata["adjust_mean_regressors"] == ["x2"]
    assert _step(d, res, mean_regressor=False)[0].metadata["adjust_mean_regressors"] == []
    assert np.all(np.isfinite(_numbers(eff)[np.isfinite(_numbers(_step(d, res, covariates=())[0]))]))


def test_with_every_regressor_left_out_the_fit_is_the_one_without_them(noisy):
    d, res, _ = noisy
    d = d.copy()
    for c in ("x1", "x2"):
        d[c] = d[c] - d.groupby("time")[c].transform("mean")
    on, adjusted, _, _ = _step(d, res)
    assert adjusted.regressors is None and adjusted.report.dropped_regressors == ("x1", "x2")
    assert _numbers(on) == pytest.approx(_numbers(_step(d, res, mean_regressor=False)[0]), rel=1e-12, abs=1e-12)


def test_a_regressor_that_repeats_an_earlier_one_is_left_out(noisy):
    d, res, _ = noisy
    d = d.copy()
    shared = d.groupby("time")["x1"].transform("mean")
    d["x3"] = 2.0 * shared + (d["x2"] - d.groupby("time")["x2"].transform("mean"))
    rep = _step(d, res, covariates=("x1", "x3"))[1].report
    assert rep.mean_regressors == ("x1",) and rep.dropped_regressors == ("x3",)


def test_a_trending_mean_is_kept_without_the_trend_and_left_out_with_it(noisy):
    d, res, _ = noisy
    d = d.copy()
    d["x1"] = (d["x1"] - d.groupby("time")["x1"].transform("mean")) + 0.5 * d["time"]
    assert _step(d, res, covariates=("x1",), trend=True)[1].report.dropped_regressors == ("x1",)
    assert _step(d, res, covariates=("x1",), trend=False)[1].report.mean_regressors == ("x1",)


def test_kept_regressors_measures_against_the_covariate_s_own_spread():
    rng = np.random.default_rng(0)
    t = np.arange(20.0)
    spread = np.array([1.0, 1.0, 1.0])
    Z = np.column_stack([rng.normal(size=20), 3.0 + 0.2 * t + 1e-12 * rng.normal(size=20), rng.normal(size=20)])
    assert kept_regressors(Z, spread, trend=True) == [0, 2]
    assert kept_regressors(Z, spread, trend=False) == [0, 1, 2]
    assert kept_regressors(Z * 1e-9, spread, trend=True) == []            # nothing shared, next to the spread
    assert kept_regressors(Z * 1e-9, spread * 1e-9, trend=True) == [0, 2]   # the same data in other units
    assert kept_regressors(np.zeros((20, 1)), np.array([0.0]), trend=True) == []


def test_a_constant_or_a_straight_line_is_read_as_one_at_any_level():
    """The columns are centred before anything is projected, so a level a billion times the spread leaves no
    residue for the rule to mistake for movement."""
    t = np.arange(20.0)
    for level in (0.0, 1.0, 3e9, -7e12):
        assert kept_regressors(np.full((20, 1), level), np.array([1e-3]), trend=True) == []
        assert kept_regressors(np.full((20, 1), level), np.array([1e-3]), trend=False) == []
    line = (1e6 + 0.5 * t)[:, None]
    assert kept_regressors(line, np.array([1.0]), trend=True) == []
    assert kept_regressors(line, np.array([1.0]), trend=False) == [0]
    wiggle = (1e6 + 0.5 * t + 0.01 * np.cos(t))[:, None]
    assert kept_regressors(wiggle, np.array([1.0]), trend=True) == [0]
    assert kept_regressors(np.zeros((1, 2)), np.array([1.0, 1.0]), trend=True) == []        # one pre-period


def test_a_single_covariate(exact):
    d, res, treated = exact
    d = d.copy()
    d["sales"] = d["sales"] - BETA[1] * d["x2"]
    eff, adjusted, _, _ = _step(_plant(d, treated, 0.3), res, covariates=("x1",))
    assert adjusted.report.beta == pytest.approx([BETA[0]], abs=1e-10)
    assert eff.program.att == pytest.approx(0.3, abs=1e-8)


def test_an_arm_of_one_pair_of_single_markets():
    d = _panel(seed=5, n=2, noise=0.0, loading_sd=0.0)
    res = _fit(_cfg(d))
    d = _plant(d, _treated(res), 1.25)
    got = _fit(_cfg(d, adjust_covariates=["x1", "x2"]))
    assert len(got.arm_designs["A"].pairs) == 1
    assert got.effects.program.att == pytest.approx(1.25, abs=1e-8)
    assert got.effects.program.n_perm == 2


def test_two_arms_and_market_weights():
    d = _panel(seed=2, n=8, arms=("A", "B"), noise=0.0, loading_sd=0.0, weights=True)
    res = _fit(_cfg(d, weight_col="pop", max_supergeo_size=2))
    d = _plant(d, _treated(res), -0.6)
    got = _fit(_cfg(d, weight_col="pop", max_supergeo_size=2, adjust_covariates=["x1", "x2"]))
    for level in (got.effects.program, got.effects.arms["A"], got.effects.arms["B"]):
        assert level.att == pytest.approx(-0.6, abs=1e-8)
    raw = _fit(_cfg(d, weight_col="pop", max_supergeo_size=2)).effects
    taken = got.effects.covariate_adjustment.mean_adjustment
    assert set(taken) == {"program", "A", "B"}
    for level in ("program", "A", "B"):
        assert taken[level] == pytest.approx(
            raw.randomization[level].att - got.effects.randomization[level].att, abs=1e-10)
    assert abs(taken["A"] - taken["B"]) > 1e-3 and abs(taken["program"] - taken["A"]) > 1e-3
    assert got.effects.covariate_adjustment.n_units == 16


def test_too_few_pre_periods_for_the_regression_raises_and_says_what_to_change():
    d = _panel(seed=1, n=8, t_pre=4, t_post=3)
    res = _fit(_cfg(d))
    with pytest.raises(MlsynthEstimationError, match="adjust_mean_regressor"):
        _step(d, res, trend=True)
    assert np.isfinite(_step(d, res, trend=True, mean_regressor=False)[0].program.att)


def test_as_many_pre_periods_as_coefficients_is_enough():
    d = _panel(seed=1, n=8, t_pre=5, t_post=3)
    res = _fit(_cfg(d))
    eff, adjusted, _, _ = _step(d, res, trend=True)
    assert adjusted.regressors.shape == (8, 2) and np.isfinite(eff.program.att)
    with pytest.raises(MlsynthEstimationError, match="5 periods and the augmented DiD 6 coefficients"):
        d3 = d.assign(x3=np.random.default_rng(0).normal(size=len(d)))
        _step(d3, res, covariates=("x1", "x2", "x3"), trend=True)
    assert np.isfinite(_step(d3, res, covariates=("x1", "x2", "x3"))[0].program.att)
    assert np.isfinite(_step(d3, res, covariates=("x1", "x2", "x3"), trend=True, augment=False)[0].program.att)


def test_the_same_shortfall_raises_through_the_estimator():
    d = _panel(seed=1, n=8, t_pre=4, t_post=3)
    with pytest.raises(MlsynthEstimationError, match="adjust_mean_regressor"):
        _fit(_cfg(d, adjust_covariates=["x1", "x2"], att_trend=True))


# --- failure -------------------------------------------------------------------------------------------------------

def test_a_covariate_the_market_effects_absorb_is_reported_not_given_a_slope(noisy):
    d, _, _ = noisy
    d = d.copy()
    d["flat"] = d["unit"].map({u: float(i) for i, u in enumerate(sorted(d.unit.unique()))})
    with pytest.raises(MlsynthEstimationError, match="flat"):
        _fit(_cfg(d, adjust_covariates=["x1", "flat"]))


def test_a_covariate_every_market_shares_is_reported_not_given_a_slope(noisy):
    d, _, _ = noisy
    d = d.copy()
    d["national"] = np.sin(d["time"])
    with pytest.raises(MlsynthEstimationError, match="national"):
        _fit(_cfg(d, adjust_covariates=["national"]))


@pytest.mark.parametrize("where", [0, 1])
def test_a_missing_column_raises_and_is_named(noisy, where):
    d, res, _ = noisy
    with pytest.raises(MlsynthDataError, match="x9"):
        _fit(_cfg(d, adjust_covariates=["x1", "x9"]))
    pre, post = d[d.post_col == 0], d[d.post_col == 1]
    frames = [pre, post]
    frames[where] = frames[where].drop(columns="x2")
    inputs = prepare_pangeo_inputs(df=pre, outcome="sales", arm="arm", unitid="unit", time="time")
    Y_post, _ = build_post_matrix(post, inputs, "sales", "unit", "time")
    with pytest.raises(MlsynthDataError, match="x2"):
        adjust_for_covariates(frames[0], frames[1], inputs, Y_post, ["x1", "x2"], outcome="sales", unitid="unit",
                              time="time")


@pytest.mark.parametrize("period, bad", [(0, np.nan), (0, np.inf), (T_PRE + 1, np.nan), (T_PRE + 1, -np.inf)])
def test_a_non_finite_covariate_value_raises(noisy, period, bad):
    d, _, _ = noisy
    d = d.copy()
    d.loc[(d.unit == "A03") & (d.time == period), "x1"] = bad
    with pytest.raises(MlsynthDataError):
        _fit(_cfg(d, adjust_covariates=["x1"]))


def test_a_covariate_that_is_not_a_number_raises(noisy):
    d, _, _ = noisy
    d = d.copy()
    d["sky"] = np.where(d["x1"] > 0, "clear", "rain")
    with pytest.raises(MlsynthDataError, match="sky"):
        _fit(_cfg(d, adjust_covariates=["sky"]))


def test_a_market_period_with_no_covariate_row_raises(noisy):
    d, res, _ = noisy
    pre, post = d[d.post_col == 0], d[d.post_col == 1]
    inputs = prepare_pangeo_inputs(df=pre, outcome="sales", arm="arm", unitid="unit", time="time")
    Y_post, _ = build_post_matrix(post, inputs, "sales", "unit", "time")
    short = post.drop(post.index[5])
    with pytest.raises(MlsynthDataError):
        adjust_for_covariates(pre, short, inputs, Y_post, ["x1"], outcome="sales", unitid="unit", time="time")


def test_post_matrix_of_another_shape_raises(noisy):
    d, res, _ = noisy
    pre, post = d[d.post_col == 0], d[d.post_col == 1]
    inputs = prepare_pangeo_inputs(df=pre, outcome="sales", arm="arm", unitid="unit", time="time")
    Y_post, _ = build_post_matrix(post, inputs, "sales", "unit", "time")
    with pytest.raises(MlsynthDataError, match="post-period"):
        adjust_for_covariates(pre, post, inputs, Y_post[:, :-1], ["x1"], outcome="sales", unitid="unit", time="time")


def test_pre_period_rows_that_are_not_the_design_s_raise(noisy):
    d, res, _ = noisy
    pre, post = d[d.post_col == 0], d[d.post_col == 1]
    inputs = prepare_pangeo_inputs(df=pre, outcome="sales", arm="arm", unitid="unit", time="time")
    Y_post, _ = build_post_matrix(post, inputs, "sales", "unit", "time")
    for other in (pre[pre.time != 3], pre.assign(time=pre.time + 100)):
        with pytest.raises(MlsynthDataError, match="does not cover the outcome's pre-period"):
            adjust_for_covariates(other, post, inputs, Y_post, ["x1"], outcome="sales", unitid="unit", time="time")


class TestConfig:
    def test_adjust_covariates_needs_post_col(self, noisy):
        d, _, _ = noisy
        with pytest.raises(MlsynthConfigError, match="adjust_covariates needs post_col"):
            PANGEO(_cfg(d[d.post_col == 0].drop(columns="post_col"), post_col=None, adjust_covariates=["x1"]))

    @pytest.mark.parametrize("value", [[], [""], ["x1", "x1"], [3], 7])
    def test_adjust_covariates_names_distinct_columns(self, noisy, value):
        d, _, _ = noisy
        with pytest.raises(MlsynthConfigError, match="adjust_covariates must name one column or several distinct"):
            PANGEO(_cfg(d, adjust_covariates=value))

    def test_none_given_outright_asks_for_no_adjustment(self, noisy):
        d, _, _ = noisy
        est = PANGEO(_cfg(d, adjust_covariates=None))
        assert est.config.adjust_covariates is None
        assert est.fit().effects.covariate_adjustment is None

    @pytest.mark.parametrize("name", ["sales", "unit", "time", "post_col", "arm"])
    def test_adjust_covariates_cannot_name_the_panel_s_own_columns(self, noisy, name):
        d, _, _ = noisy
        with pytest.raises(MlsynthConfigError, match="adjust_covariates"):
            PANGEO(_cfg(d, adjust_covariates=["x1", name]))

    def test_one_name_is_read_as_one_column(self, noisy):
        d, _, _ = noisy
        assert PANGEO(_cfg(d, adjust_covariates="x1")).config.adjust_covariates == ["x1"]

    @pytest.mark.parametrize("value", [True, False])
    def test_the_regressor_switch_needs_covariates_to_adjust_for(self, noisy, value):
        d, _, _ = noisy
        with pytest.raises(MlsynthConfigError, match="adjust_mean_regressor needs adjust_covariates"):
            PANGEO(_cfg(d, adjust_mean_regressor=value))

    def test_the_regressor_is_on_unless_switched_off(self, noisy):
        d, _, _ = noisy
        assert PANGEO(_cfg(d, adjust_covariates=["x1"])).config.adjust_mean_regressor is True
        off = _fit(_cfg(d, adjust_covariates=["x1", "x2"], adjust_mean_regressor=False))
        assert off.effects.covariate_adjustment.mean_regressors == ()
        on = _fit(_cfg(d, adjust_covariates=["x1", "x2"]))
        assert on.effects.program.att != off.effects.program.att

    def test_the_trend_setting_decides_the_regressors_kept(self, noisy):
        d, _, _ = noisy
        d = d.copy()
        d["x1"] = (d["x1"] - d.groupby("time")["x1"].transform("mean")) + 0.5 * d["time"]
        on = _fit(_cfg(d, adjust_covariates=["x1"], att_trend=True)).effects.covariate_adjustment
        off = _fit(_cfg(d, adjust_covariates=["x1"])).effects.covariate_adjustment
        assert on.dropped_regressors == ("x1",) and off.mean_regressors == ("x1",)

    def test_the_design_does_not_read_the_covariates(self, noisy):
        d, res, _ = noisy
        got = _fit(_cfg(d, adjust_covariates=["x1", "x2"]))
        assert got.assignment == res.assignment


# --- properties: what a covariate's units and levels cannot change ----------------------------------------------------

@st.composite
def _shifts(draw, n, T):
    return (np.array(draw(st.lists(st.floats(-20.0, 20.0), min_size=n, max_size=n))),
            np.array(draw(st.lists(st.floats(-20.0, 20.0), min_size=T, max_size=T))))


@settings(**_PROPS)
@given(shift=_shifts(12, T_PRE + T_POST), mean_regressor=st.booleans(), augment=st.booleans(), trend=st.booleans())
def test_a_market_specific_constant_on_a_covariate_changes_nothing(noisy, shift, mean_regressor, augment, trend):
    d, res, _ = noisy
    kw = dict(mean_regressor=mean_regressor, augment=augment, trend=trend)
    base, a0, _, _ = _step(d, res, **kw)
    moved = d.copy()
    moved["x1"] = moved["x1"] + moved["unit"].map(dict(zip(sorted(d.unit.unique()), shift[0])))
    got, a1, _, _ = _step(moved, res, **kw)
    assert a1.report.beta == pytest.approx(a0.report.beta, rel=1e-8, abs=1e-10)
    assert a1.Y_pre == pytest.approx(a0.Y_pre, abs=1e-8) and a1.Y_post == pytest.approx(a0.Y_post, abs=1e-8)
    assert _numbers(got) == pytest.approx(_numbers(base), rel=1e-6, abs=1e-7, nan_ok=True)


@settings(**_PROPS)
@given(shift=_shifts(12, T_PRE + T_POST), augment=st.booleans(), trend=st.booleans())
def test_a_period_specific_constant_on_a_covariate_changes_nothing_without_the_regressor(noisy, shift, augment, trend):
    d, res, _ = noisy
    kw = dict(mean_regressor=False, augment=augment, trend=trend)
    base, a0, _, _ = _step(d, res, **kw)
    moved = d.copy()
    moved["x2"] = moved["x2"] + moved["time"].map(dict(enumerate(shift[1])))
    got, a1, _, _ = _step(moved, res, **kw)
    assert a1.report.beta == pytest.approx(a0.report.beta, rel=1e-8, abs=1e-10)
    assert a1.Y_pre == pytest.approx(a0.Y_pre, abs=1e-8) and a1.Y_post == pytest.approx(a0.Y_post, abs=1e-8)
    assert _numbers(got) == pytest.approx(_numbers(base), rel=1e-6, abs=1e-7, nan_ok=True)


@settings(**_PROPS)
@given(shift=_shifts(12, T_PRE + T_POST), augment=st.booleans(), trend=st.booleans())
def test_with_the_regressor_a_period_specific_constant_still_leaves_the_slopes_and_every_difference_of_halves(
        noisy, shift, augment, trend):
    """The regressor is the covariate's all-market mean, which a period-specific constant changes: the augmented DiD
    may move, and nothing else does."""
    d, res, _ = noisy
    kw = dict(mean_regressor=True, augment=augment, trend=trend)
    base, a0, _, _ = _step(d, res, **kw)
    moved = d.copy()
    moved["x2"] = moved["x2"] + moved["time"].map(dict(enumerate(shift[1])))
    got, a1, _, _ = _step(moved, res, **kw)
    assert a1.report.beta == pytest.approx(a0.report.beta, rel=1e-8, abs=1e-10)
    assert a1.Y_pre == pytest.approx(a0.Y_pre, abs=1e-8) and a1.Y_post == pytest.approx(a0.Y_post, abs=1e-8)
    for level in ("program", "A"):
        assert got.randomization[level].att == pytest.approx(base.randomization[level].att, abs=1e-8)
        assert got.lift[level].lift == pytest.approx(base.lift[level].lift, abs=1e-8)
        assert got.time_based[level].se == pytest.approx(base.time_based[level].se, rel=1e-6)


@settings(**_PROPS)
@given(scale=st.floats(0.01, 100.0), sign=st.sampled_from([-1.0, 1.0]), mean_regressor=st.booleans(),
       augment=st.booleans(), trend=st.booleans())
def test_a_covariate_s_units_change_nothing(noisy, scale, sign, mean_regressor, augment, trend):
    d, res, _ = noisy
    kw = dict(mean_regressor=mean_regressor, augment=augment, trend=trend)
    base, a0, _, _ = _step(d, res, **kw)
    moved = d.copy()
    moved["x1"] = moved["x1"] * (sign * scale)
    got, a1, _, _ = _step(moved, res, **kw)
    assert a1.report.beta[0] * (sign * scale) == pytest.approx(a0.report.beta[0], rel=1e-8)
    assert _numbers(got) == pytest.approx(_numbers(base), rel=1e-6, abs=1e-7, nan_ok=True)
    assert a1.report.mean_regressors == a0.report.mean_regressors


# --- properties: the augmented DiD and its sign-flip test with regressors ---------------------------------------------

N_PRE, N_POST = 12, 4


def _signs(K):
    return np.array(list(itertools.product((1.0, -1.0), repeat=K)))


def _pairs(seed, K, q):
    rng = np.random.default_rng(seed)
    T = N_PRE + N_POST
    f = np.cumsum(rng.normal(size=T)) * 0.5
    Z = rng.normal(size=(T, q))
    A = rng.normal(1.0, 1.0, (K, 1)) * f + Z @ rng.normal(size=q) + rng.normal(size=(K, T))
    B = rng.normal(1.0, 1.0, (K, 1)) * f + Z @ rng.normal(size=q) + rng.normal(size=(K, T))
    w = rng.gamma(1.0, 1.0, K) + 0.1
    return A, B, w / w.sum(), Z


@settings(**_PROPS)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 6), q=st.integers(1, 3), augment=st.booleans(),
       trend=st.booleans())
def test_the_sign_flip_test_with_regressors_is_the_share_of_refitted_flips_at_least_as_far_out(seed, K, q, augment,
                                                                                               trend):
    A, B, w, Z = _pairs(seed, K, q)
    s = _signs(K)
    got = effects._adid_flip_inference(A, B, w, s, N_PRE, augment, trend, 0.1, Z)

    def att(keep):
        YT, YC = np.where(keep[:, None], A, B), np.where(keep[:, None], B, A)
        return effects._adid(w @ YT, w @ YC, N_PRE, N_POST, augment, trend, 0.1, Z)["att"]

    obs = att(np.ones(K, bool))
    null = np.array([att(row > 0) for row in s])
    assert got.att == pytest.approx(obs, abs=1e-9)
    assert got.p_value == float(np.mean(np.abs(null) >= abs(obs) - 1e-9 * (1.0 + abs(obs))))
    assert got.ci_lower <= obs <= got.ci_upper


@settings(**_PROPS)
@given(seed=st.integers(0, 10_000), K=st.integers(1, 6), q=st.integers(1, 3), augment=st.booleans(),
       trend=st.booleans())
def test_the_batched_fit_with_regressors_is_the_single_fit_pair_by_pair(seed, K, q, augment, trend):
    A, B, _, Z = _pairs(seed, K, q)
    batch = effects._adid_att_batch(A, B, N_PRE, augment, trend, Z)
    single = [effects._adid(A[k], B[k], N_PRE, N_POST, augment, trend, 0.1, Z)["att"] for k in range(K)]
    assert batch == pytest.approx(single, abs=1e-9)


@settings(**_PROPS)
@given(seed=st.integers(0, 10_000), q=st.integers(1, 3), augment=st.booleans(), trend=st.booleans(),
       theta=st.floats(-5.0, 5.0))
def test_the_fit_reads_a_regressor_s_span_and_not_its_units(seed, q, augment, trend, theta):
    """Adding a multiple of a regressor to the treated path, or mixing the regressors, moves no estimate: the fit
    projects the regressors out."""
    A, B, _, Z = _pairs(seed, 1, q)
    base = effects._adid(A[0], B[0], N_PRE, N_POST, augment, trend, 0.1, Z)
    mix = np.random.default_rng(seed).normal(size=(q, q)) + 3.0 * np.eye(q)
    moved = effects._adid(A[0] + theta * Z[:, 0], B[0], N_PRE, N_POST, augment, trend, 0.1, Z @ mix)
    assert moved["att"] == pytest.approx(base["att"], abs=1e-8)
    assert moved["scale"] == pytest.approx(base["scale"], abs=1e-8)
    plain = effects._adid(A[0], B[0], N_PRE, N_POST, augment, trend, 0.1)
    assert abs(plain["att"] - base["att"]) > 1e-9


@pytest.mark.parametrize("augment", [True, False])
@pytest.mark.parametrize("trend", [True, False])
def test_the_design_matrix_of_one_series_is_its_row_of_the_batch(augment, trend):
    _, B, _, Z = _pairs(7, 3, 2)
    batch = effects._design_matrix(B, N_PRE + N_POST, augment, trend, Z)
    for k in range(3):
        one = effects._design_matrix(B[k], N_PRE + N_POST, augment, trend, Z)
        assert np.array_equal(one, batch[k])
        assert np.array_equal(one[:, -2:], Z)                                   # the regressors are the last columns
    assert effects._design_matrix(B[0], N_PRE + N_POST, augment, trend).shape[1] == 1 + augment + trend


def test_the_counterfactual_with_regressors_is_the_fitted_line():
    A, B, _, Z = _pairs(4, 1, 2)
    r = effects._adid(A[0], B[0], N_PRE, N_POST, True, True, 0.1, Z)
    assert (A[0] - r["counterfactual"])[N_PRE:].mean() == pytest.approx(r["att"], abs=1e-12)
    X = np.column_stack([np.ones(N_PRE), B[0, :N_PRE], np.arange(N_PRE, dtype=float), Z[:N_PRE]])
    resid = (A[0] - r["counterfactual"])[:N_PRE]
    assert X.T @ resid == pytest.approx(np.zeros(X.shape[1]), abs=1e-8)        # least squares on the pre-period


def test_the_report_is_frozen(noisy):
    d, res, _ = noisy
    rep = _step(d, res)[1].report
    with pytest.raises(dataclasses.FrozenInstanceError):
        rep.beta = np.zeros(2)
