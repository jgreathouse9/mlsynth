"""What PANGEO's blank window holds, as ``frac_E`` and ``SupergeoPair`` document it.

``frac_E`` splits the pretest's ``T0`` periods in two (``pipeline._windows``): the estimation window E, the first
``round(frac_E * T0)`` periods, on which the design is chosen, and the blank window B, the rest, which the design never
reads. The design returned is made again on all T0 periods; the pairs that were judged on B stay on the result
(``PangeoResults.held_out_designs``), and those are the pairs read here. A panel too short to leave two periods on each
side uses every period for both. Each pair's ``gap_level`` is its mean gap on B, the pretest periods nearest the test.
Its ``holdout_resid`` is the residual on B of the ATT's counterfactual model fitted on E: plain or augmented
difference-in-differences, with or without a trend (``att_augment``, ``att_trend``). B feeds the minimum detectable effect and the choices made out of sample; the
sign-flip test's level does not rest on it, since its reference distribution comes from the coins.
"""
from __future__ import annotations

import dataclasses
import functools
import warnings

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.pipeline import _build_pair, _windows

_MODELS = [(True, True), (True, False), (False, True), (False, False)]


@functools.lru_cache(maxsize=None)
def _fit(augment: bool = True, trend: bool = True, frac_E: float = 0.7):
    df = make_seasonal_sales_panel(units_per_arm=8, arms=("A",), T=40, seed=3)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=1,
               display_graphs=False, power_post_periods=[4], att_augment=augment, att_trend=trend, frac_E=frac_E)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _pairs(res):
    return [p for d in res.held_out_designs.values() for p in d.pairs]


def _expected_resid(yT, yC, e_idx, b_idx, augment, trend):
    """The ATT model fitted on E by least squares and evaluated on B, written out apart from the library."""
    t = np.arange(yT.size, dtype=float)
    X = np.column_stack([np.ones(yT.size)] + ([yC] if augment else []) + ([t] if trend else []))
    y = yT if augment else yT - yC
    beta = np.linalg.pinv(X[e_idx]) @ y[e_idx]
    return y[b_idx] - X[b_idx] @ beta


# --- smoke -----------------------------------------------------------------------------------------------------------

def test_smoke_a_default_fit_holds_out_the_last_30_percent():
    res = _fit()
    assert res.metadata["n_estimation"] == 28 and res.metadata["n_holdout"] == 12
    for p in _pairs(res):
        assert np.isfinite(p.gap_level)
        assert p.holdout_resid.shape == (12,) and np.all(np.isfinite(p.holdout_resid))


# --- unit ------------------------------------------------------------------------------------------------------------

def test_the_fixture_tells_the_two_windows_apart():
    """The tests below have power only if a pair's mean gap differs between E and B."""
    e_idx, b_idx, _ = _windows(40, 0.7)
    gaps = [p.treatment_mean - p.control_mean for p in _pairs(_fit())]
    assert max(abs(g[b_idx].mean() - g[e_idx].mean()) for g in gaps) > 1e-3


@pytest.mark.parametrize("frac_E", [0.5, 0.7])
def test_gap_level_is_the_mean_gap_on_the_blank_window(frac_E):
    res = _fit(frac_E=frac_E)
    e_idx, b_idx, holdout = _windows(40, frac_E)
    assert holdout
    for p in _pairs(res):
        gap = p.treatment_mean - p.control_mean
        assert p.gap_level == pytest.approx(float(gap[b_idx].mean()), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("augment,trend", _MODELS)
def test_holdout_resid_is_the_att_models_residual_fit_on_e_and_evaluated_on_b(augment, trend):
    res = _fit(augment, trend)
    e_idx, b_idx, _ = _windows(40, 0.7)
    for p in _pairs(res):
        expected = _expected_resid(p.treatment_mean, p.control_mean, e_idx, b_idx, augment, trend)
        np.testing.assert_allclose(p.holdout_resid, expected, rtol=1e-9, atol=1e-9)


def test_the_att_and_its_sign_flip_test_do_not_read_the_blank_window():
    """The analysis reads every pretest period and the coins; the pairs' blank-window fields do not enter it."""
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs
    from mlsynth.utils.pangeo_helpers.effects import compute_pangeo_effects
    res = _fit()
    df = make_seasonal_sales_panel(units_per_arm=8, arms=("A",), T=40, seed=3)
    inp = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time")
    Y_post = inp.Y[:, -6:] + 1.0
    scrambled = {a: dataclasses.replace(d, pairs=[dataclasses.replace(p, holdout_resid=-50.0 * p.holdout_resid[::-1],
                                                                      gap_level=p.gap_level + 1e3)
                                                  for p in d.pairs])
                 for a, d in res.arm_designs.items()}
    base = compute_pangeo_effects(res, inp, Y_post)
    other = compute_pangeo_effects(res.model_copy(update={"arm_designs": scrambled}), inp, Y_post)
    assert other.program.att == base.program.att and other.program.p_value == base.program.p_value
    assert other.randomization["program"].p_permutation == base.randomization["program"].p_permutation
    assert other.randomization["program"].att == base.randomization["program"].att


def test_holdout_resid_is_not_the_gap_less_its_blank_window_level():
    """The residual is out of sample: it does not average to zero on B, as a gap centred on its own B mean would."""
    for p in _pairs(_fit()):
        gap = p.treatment_mean - p.control_mean
        _, b_idx, _ = _windows(gap.size, 0.7)
        assert not np.allclose(p.holdout_resid, gap[b_idx] - p.gap_level, atol=1e-6)


# --- edge ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("T0,frac_E", [(3, 0.7), (4, 0.7), (5, 0.9), (10, 0.1), (2, 0.5)])
def test_a_panel_too_short_to_hold_out_uses_every_period_for_both(T0, frac_E):
    e_idx, b_idx, holdout = _windows(T0, frac_E)
    assert not holdout
    np.testing.assert_array_equal(e_idx, np.arange(T0))
    np.testing.assert_array_equal(b_idx, np.arange(T0))


def test_without_a_blank_window_the_level_and_residual_are_read_on_every_period():
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(2, 4)).cumsum(axis=1)
    e_idx, b_idx, holdout = _windows(4, 0.7)
    assert not holdout
    p = _build_pair({"side_a": np.array([0]), "side_b": np.array([1])}, Y, ["a", "b"], 4,
                    e_idx=e_idx, b_idx=b_idx, att_augment=False, att_trend=False)
    gap = Y[0] - Y[1]
    assert p.gap_level == pytest.approx(gap.mean(), rel=1e-12)
    np.testing.assert_allclose(p.holdout_resid, gap - gap.mean(), atol=1e-12)


# --- properties ------------------------------------------------------------------------------------------------------

@settings(max_examples=300, deadline=None)
@given(T0=st.integers(1, 200), frac_E=st.floats(0.01, 0.99, allow_nan=False))
def test_the_windows_split_the_pretest_or_share_all_of_it(T0, frac_E):
    e_idx, b_idx, holdout = _windows(T0, frac_E)
    if holdout:
        assert e_idx.size >= 2 and b_idx.size >= 2
        np.testing.assert_array_equal(np.concatenate([e_idx, b_idx]), np.arange(T0))
        assert e_idx.size == int(round(frac_E * T0))
    else:
        np.testing.assert_array_equal(e_idx, np.arange(T0))
        np.testing.assert_array_equal(b_idx, np.arange(T0))
        n_E = int(round(frac_E * T0))
        assert n_E < 2 or T0 - n_E < 2


@settings(max_examples=150, deadline=None)
@given(T0=st.integers(8, 60), frac_E=st.floats(0.3, 0.8, allow_nan=False), augment=st.booleans(),
       trend=st.booleans(), seed=st.integers(0, 2**31 - 1))
def test_each_pair_reads_its_level_on_b_and_its_residual_out_of_sample(T0, frac_E, augment, trend, seed):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(4, T0)).cumsum(axis=1) + 10.0
    e_idx, b_idx, holdout = _windows(T0, frac_E)
    p = _build_pair({"side_a": np.array([0, 2]), "side_b": np.array([1, 3])}, Y, list("abcd"), T0,
                    e_idx=e_idx, b_idx=b_idx, att_augment=augment, att_trend=trend)
    yT, yC = Y[[0, 2]].mean(axis=0), Y[[1, 3]].mean(axis=0)
    assert p.gap_level == pytest.approx(float((yT - yC)[b_idx].mean()), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(p.holdout_resid, _expected_resid(yT, yC, e_idx, b_idx, augment, trend),
                               rtol=1e-7, atol=1e-7)
    assert p.holdout_resid.size == b_idx.size == (T0 - e_idx.size if holdout else T0)
