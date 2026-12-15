"""GEOX's augsynth engine against GeoLift's market selection, cell by cell.

The ladder of an RCA. ``GEOX(engine="augsynth", dtw=1)`` on GeoLift's
walkthrough configuration nominated the same 11 regions as R's
``GeoLiftMarketSelection(dtw = 1)`` and matched its investment to 6e-11, but
detected lift differed by up to 0.021, scaled L2 imbalance by up to 0.041, 4 of
110 cells disagreed on significance, and the two shortlists differed.

Two causes, each pinned here:

1. The walkthrough configuration fitted ridge-augmented SCM
   (``augment="ridge"``). ``GeoLiftMarketSelection`` defaults to
   ``model = "none"``, augsynth's ``progfunc = "none"``: plain SCM. The published
   top five matched anyway, because on those regions cross-validation picked a
   ridge penalty near 1e9, where the augmentation vanishes, so the check that
   was meant to clear the fit had no power on it.
2. The engine's conformal refit did not follow the point fit. augsynth refits
   under the null with the fitted model's own ``progfunc``
   (``compute_permute_test_stats``, ``inference.R``); the engine called
   ``conformal_pvalue`` without ``refit``, so the refit was always
   ridge-augmented, and under ``augment=None``, with no fitted penalty to pin,
   it re-selected the penalty on a window containing the injected effect and
   absorbed it. The cause is dormant at ``augment="ridge"``, so fixing cause 1
   alone turned 4 significance disagreements into 7.

Gold in ``benchmarks/reference/geox_geolift/`` is R's per-cell table from a live
``GeoLiftMarketSelection`` run (``reference.sh``). Block conformal permutes by
cyclic shift, so its p-values carry no randomness and are compared exactly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.cases.geox_augsynth_geolift import walkthrough_config
from mlsynth.exceptions import MlsynthEstimationError
from mlsynth.utils.conformal.ridge_inference import (
    conformal_att_interval, conformal_pvalue)
from mlsynth.utils.datautils import geoex_dataprep
from mlsynth.utils.geox_helpers.engines import EngineFit, resolve_engine
from mlsynth.utils.geox_helpers.engines.augsynth import conformal_refit
from mlsynth.utils.geox_helpers.orchestration import engine_settings
from mlsynth.utils.geox_helpers.shaping import aggregate_treated, donor_matrix
from mlsynth.utils.geox_helpers.simulate import inject_effect, simulate_backtest
from mlsynth.utils.geox_helpers.windows import (
    backtest_pre_periods, backtest_treatment_window)

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "benchmarks" / "reference" / "geox_geolift"
PANEL = ROOT / "basedata" / "geolift_market_data.csv"
ENGINE = resolve_engine("augsynth")


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(PANEL)


@pytest.fixture(scope="module")
def wide(panel):
    return geoex_dataprep(panel, "location", "date", "Y")["Ywide"]


def _gold(tag):
    return pd.read_csv(GOLD / f"cells_{tag}.csv")


def _cells(wide, gold, engine_kwargs):
    """GEOX's backtest rows for every (region, duration) in ``gold``."""
    T = wide.shape[0]
    rows = []
    for (location, duration), group in gold.groupby(["location", "duration"],
                                                    sort=False):
        region = frozenset(location.split(", "))
        y = aggregate_treated(wide, region, how="mean").to_numpy()
        total = aggregate_treated(wide, region, how="sum").to_numpy()
        Y0 = donor_matrix(wide, region).to_numpy()
        for row in simulate_backtest(
                y, Y0, T, int(duration), 1, sorted(group["EffectSize"]),
                n_tr=len(region), seed=0, cpic=7.5, treated_total=total,
                engine="augsynth", engine_kwargs=engine_kwargs, alpha=0.1):
            rows.append({"location": location, "duration": int(duration),
                         "EffectSize": row["effect_size"],
                         "geox_p": row["p_value"],
                         "geox_l2": row["scaled_l2"],
                         "geox_lift": row["detected_lift"],
                         "geox_investment": row["investment"]})
    return gold.merge(pd.DataFrame(rows),
                      on=["location", "duration", "EffectSize"], how="left")


@pytest.fixture(scope="module", params=["block_1", "block_0"])
def walkthrough_cells(request, panel, wide):
    """Every cell of R's block run, scored at the walkthrough benchmark's settings."""
    config = walkthrough_config(panel, conformal_type="block")
    return request.param, _cells(wide, _gold(request.param), engine_settings(config))


# ---------------------------------------------------------------------------
# Rungs 0-1: the reported quantities and what moved with them
# ---------------------------------------------------------------------------

class TestWalkthroughCells:
    """The walkthrough benchmark's settings reproduce GeoLift's cells."""

    def test_every_cell_is_scored(self, walkthrough_cells):
        _, cells = walkthrough_cells
        assert cells["geox_p"].notna().all()

    def test_investment(self, walkthrough_cells):
        _, cells = walkthrough_cells
        np.testing.assert_allclose(cells["geox_investment"], cells["Investment"],
                                   rtol=1e-12)

    def test_scaled_imbalance(self, walkthrough_cells):
        """Cause 1: a ridge-augmented fit moved this by up to 0.041."""
        _, cells = walkthrough_cells
        np.testing.assert_allclose(cells["geox_l2"], cells["ScaledL2Imbalance"],
                                   rtol=0, atol=1e-6)

    def test_detected_lift(self, walkthrough_cells):
        """Cause 1: a ridge-augmented fit moved this by up to 0.021."""
        _, cells = walkthrough_cells
        np.testing.assert_allclose(cells["geox_lift"], cells["detected_lift"],
                                   rtol=0, atol=1e-6)

    def test_block_conformal_p_values_are_exact(self, walkthrough_cells):
        """Cause 2, with cause 1 removed: block p-values are deterministic, so
        they agree exactly or the refit is not the reference's."""
        _, cells = walkthrough_cells
        np.testing.assert_allclose(cells["geox_p"], cells["pvalue"],
                                   rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Rung 2: the refit follows the point fit, at every call site
# ---------------------------------------------------------------------------

def _toy(seed=0, T=40, J=8, pre=30, lift=0.0):
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(T, 2)).cumsum(axis=0)
    Y0 = 50 + factors @ rng.normal(size=(2, J)) + rng.normal(scale=0.5, size=(T, J))
    y = Y0[:, :3].mean(axis=1) + rng.normal(scale=0.5, size=T)
    return inject_effect(y, pre, T - 1, lift), Y0, pre


class TestRefitRule:
    def test_plain_scm_refits_plain_scm(self):
        fit = ENGINE.fit_once(*_toy()[:2], 30, 30, 39, 1, augment=None)
        assert conformal_refit(fit) == {"refit": "sc"}

    def test_ridge_refits_ridge_at_the_fitted_penalty(self):
        fit = ENGINE.fit_once(*_toy()[:2], 30, 30, 39, 1, augment="ridge")
        rule = conformal_refit(fit)
        assert rule["refit"] == "ridge"
        assert rule["lambda_"] == fit.extras["lambda_"] is not None

    @pytest.mark.parametrize("augment", [None, "ridge"])
    @pytest.mark.parametrize("conformal_type", ["block", "iid"])
    @pytest.mark.parametrize("fixed_effects", [True, False])
    def test_sweep_p_values_test_the_fitted_estimator(
            self, augment, conformal_type, fixed_effects):
        y, Y0, pre = _toy(seed=3)
        fit = ENGINE.fit_once(y, Y0, pre, pre, 39, 1, augment=augment,
                              fixed_effects=fixed_effects)
        swept = ENGINE.sweep_p_values(
            fit, y, Y0, pre, pre, 39, [0.0, 0.05], conformal_type=conformal_type,
            ns=200, seed=0)
        for es, p in zip([0.0, 0.05], swept["p_value"]):
            expected = conformal_pvalue(
                inject_effect(y, pre, 39, es), Y0, pre, ns=200, seed=0,
                conformal_type=conformal_type,
                fixed_effects=fit.extras["fixed_effects"], **conformal_refit(fit))
            assert p == expected

    @pytest.mark.parametrize("augment", [None, "ridge"])
    def test_the_readout_tests_the_fitted_estimator(self, augment):
        y, Y0, pre = _toy(seed=5, lift=0.04)
        fit = ENGINE.fit_once(y, Y0, pre, pre, 39, 1, augment=augment)
        p, info = ENGINE.point_inference(fit, y, Y0, pre, pre, 39,
                                         conformal_type="block", alpha=0.1)
        rule = conformal_refit(fit)
        fe = fit.extras["fixed_effects"]
        assert p == conformal_pvalue(y, Y0, pre, conformal_type="block",
                                     fixed_effects=fe, **rule)
        lo, hi = conformal_att_interval(y, Y0, pre, alpha=0.1,
                                        conformal_type="block",
                                        fixed_effects=fe, **rule)
        assert (info["ci_lower"], info["ci_upper"]) == (
            None if np.isnan(lo) else lo, None if np.isnan(hi) else hi)


# ---------------------------------------------------------------------------
# Rung 3: the invariant the refit has to keep
# ---------------------------------------------------------------------------

class TestProperties:
    @settings(max_examples=25, deadline=None)
    @given(seed=st.integers(0, 2 ** 31 - 1), T=st.integers(30, 60),
           J=st.integers(5, 12), post=st.integers(5, 12),
           fixed_effects=st.booleans())
    def test_plain_scm_rejects_a_lift_that_dwarfs_the_noise(
            self, seed, T, J, post, fixed_effects):
        """A 100% lift on a treated market that is a mix of donors plus noise
        of sd 0.5 at level 50 is rejected at the block floor 1/T. The refit of
        the shipped engine re-selected a ridge penalty on the window holding
        the lift and absorbed it: p above 0.1 on 11 of 40 such panels."""
        pre = T - post
        y, Y0, _ = _toy(seed=seed, T=T, J=J, pre=pre)
        fit = ENGINE.fit_once(y, Y0, pre, pre, T - 1, 1, augment=None,
                              fixed_effects=fixed_effects)
        p = ENGINE.sweep_p_values(fit, y, Y0, pre, pre, T - 1, [1.0],
                                  conformal_type="block")["p_value"][0]
        assert p == pytest.approx(1.0 / T)

    @settings(max_examples=15, deadline=None)
    @given(seed=st.integers(0, 2 ** 31 - 1), power=st.integers(-6, 7),
           augment=st.sampled_from([None, "ridge"]))
    def test_p_values_do_not_depend_on_the_unit_of_measure(self, seed, power,
                                                           augment):
        """Holds before and after the fix: scale is not what separates the two
        refits (an eliminated hypothesis, kept as an invariant)."""
        y, Y0, pre = _toy(seed=seed, lift=0.03)
        c = 2.0 ** power
        swept = []
        for a, b in ((y, Y0), (c * y, c * Y0)):
            fit = ENGINE.fit_once(a, b, pre, pre, 39, 1, augment=augment)
            swept.append(ENGINE.sweep_p_values(fit, a, b, pre, pre, 39, [0.0, 0.05],
                                               conformal_type="block")["p_value"])
        assert swept[0] == swept[1]


# ---------------------------------------------------------------------------
# Rung 4: the contract that let the bad refit through
# ---------------------------------------------------------------------------

def _fit(augment, lam):
    return EngineFit(counterfactual=np.zeros(5), donor_weights=np.ones(2) / 2,
                     time_weights=None, pre_rmspe=0.0, scaled_l2=0.0,
                     extras={"augment": augment, "lambda_": lam,
                             "fixed_effects": True})


class TestRefitContract:
    def test_a_ridge_refit_without_a_fitted_penalty_is_refused(self):
        """Re-selecting the penalty on a window that holds the effect is how
        the effect was absorbed; the engine never asks for it."""
        with pytest.raises(MlsynthEstimationError, match="penalty"):
            conformal_refit(_fit("ridge", None))

    def test_an_unknown_augmentation_is_refused(self):
        with pytest.raises(MlsynthEstimationError, match="augment"):
            conformal_refit(_fit("lasso", None))

    def test_plain_scm_carries_no_penalty(self):
        assert "lambda_" not in conformal_refit(_fit(None, 3.0))
