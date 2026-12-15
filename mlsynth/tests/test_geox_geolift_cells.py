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

A third cause sat above the engine, in the shared ranking:

3. ``compute_rank`` dropped over-budget designs before forming GeoLift's
   composite rank. GeoLift forms the rank over every design and then drops
   the over-budget ones, compressing the survivors with ``rank(ties.method =
   "min")`` (``GeoLiftMarketSelection`` steps 7 and 11). A mean of dense ranks
   moves when rows leave the field, so the shipped order put two of the 24
   walkthrough designs at dtw = 0 one place off, the "marginal rank-6 design"
   the benchmark case had put down to augsynth versions.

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
from mlsynth.utils.geox_helpers.aggregate import compute_power, compute_rank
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
# Cause 3: the composite rank is formed before the budget gate
# ---------------------------------------------------------------------------

def _cube_from(cells):
    """R's per-cell table as GEOX's simulation cube."""
    return pd.DataFrame({
        "candidate": cells["location"].map(lambda s: frozenset(s.split(", "))),
        "duration": cells["duration"].astype(int),
        "effect_size": cells["EffectSize"],
        "p_value": cells["pvalue"],
        "placebo_mean_effect": cells["att_estimator"],
        "detected_lift": cells["detected_lift"],
        "scaled_l2": cells["ScaledL2Imbalance"],
        "pre_rmspe": np.nan, "pre_rmspe_lambda": np.nan,
        "investment": cells["Investment"],
    })


class TestRanking:
    @pytest.mark.parametrize("tag", ["block_0", "block_1", "iid_0", "iid_1"])
    def test_geolift_cells_rank_as_geolift_ranks_them(self, tag):
        """The rank link alone: R's own cells in, R's BestMarkets out. Free of
        the engine and of Monte Carlo, so it holds for the iid runs too."""
        ranked = compute_rank(compute_power(_cube_from(_gold(tag)), alpha=0.1),
                              power_threshold=0.8, budget=1e5)
        ranked = ranked.assign(location=ranked["candidate"].map(
            lambda c: ", ".join(sorted(c))))
        best = pd.read_csv(GOLD / f"best_{tag}.csv")
        merged = best.merge(ranked, on=["location", "duration"], how="outer",
                            indicator=True)
        assert (merged["_merge"] == "both").all()
        np.testing.assert_array_equal(merged["rank_x"], merged["rank_y"])
        np.testing.assert_allclose(merged["mde"], merged["EffectSize"])

    def test_an_unpriced_table_ignores_the_budget(self):
        """Without cpic there is no investment to gate on: the budget leaves
        every design in, and does not read the missing price as over budget."""
        table = compute_power(_cube_from(_gold("block_1")), alpha=0.1)
        unpriced = table.drop(columns="investment")
        free = compute_rank(unpriced, budget=None)
        gated = compute_rank(unpriced, budget=1.0)
        assert len(gated) == len(free) > 0
        assert gated["investment"].isna().all()
        np.testing.assert_array_equal(gated["rank"], free["rank"])

    def test_an_empty_table_ranks_nothing(self):
        out = compute_rank(compute_power(pd.DataFrame()), budget=1e5)
        assert out.empty and "rank" in out.columns

    @settings(max_examples=200, deadline=None)
    @given(data=st.data(), n=st.integers(3, 12),
           budget=st.floats(1.0, 100.0))
    def test_the_budget_filters_designs_without_reordering_them(self, data, n,
                                                               budget):
        """Two designs that both fit the budget stand in the same order, ties
        included, whether or not the budget is applied."""
        grid = [0.0, 0.05, 0.1, 0.15, 0.2]
        rows = []
        for i in range(n):
            volume = data.draw(st.integers(1, 100)) / 10.0
            for es in grid:
                rows.append({
                    "candidate": frozenset({f"m{i}"}), "duration": 10,
                    "effect_size": es,
                    "power": data.draw(st.sampled_from(
                        [0.5, 0.85, 0.9, 0.95, 1.0])),
                    "placebo_mean_effect": 0.0,
                    "detected_lift": es + data.draw(st.sampled_from(
                        [-0.004, -0.002, 0.0, 0.001, 0.003, 0.006])),
                    "scaled_l2": 0.1, "pre_rmspe": 0.1,
                    "pre_rmspe_lambda": np.nan,
                    "investment": 100.0 * es * volume})
        table = pd.DataFrame(rows)
        free = compute_rank(table, budget=None).set_index("candidate")["rank"]
        gated = compute_rank(table, budget=budget).set_index("candidate")["rank"]
        assert set(gated.index) <= set(free.index)
        for a in gated.index:
            for b in gated.index:
                assert ((gated[a] < gated[b]) == (free[a] < free[b])
                        and (gated[a] == gated[b]) == (free[a] == free[b]))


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
        """On this panel the fitted estimator's refit and conformal_pvalue's
        default give different block p-values under both augmentations (0.025
        against 0.2 plain, 0.15 against 0.2 ridge), so a readout that drops the
        refit fails here; at a 4% lift the two coincided and it did not."""
        y, Y0, pre = _toy(seed=5, lift=1.0)
        fit = ENGINE.fit_once(y, Y0, pre, pre, 39, 1, augment=augment)
        p, info = ENGINE.point_inference(fit, y, Y0, pre, pre, 39,
                                         conformal_type="block", alpha=0.1)
        rule = conformal_refit(fit)
        fe = fit.extras["fixed_effects"]
        assert p == conformal_pvalue(y, Y0, pre, conformal_type="block",
                                     fixed_effects=fe, **rule)
        assert p != conformal_pvalue(y, Y0, pre, conformal_type="block",
                                     fixed_effects=fe)
        lo, hi = conformal_att_interval(y, Y0, pre, alpha=0.1,
                                        conformal_type="block",
                                        fixed_effects=fe, **rule)
        assert (info["ci_lower"], info["ci_upper"]) == (
            None if np.isnan(lo) else lo, None if np.isnan(hi) else hi)


# ---------------------------------------------------------------------------
# Rung 3: the invariant the refit has to keep
# ---------------------------------------------------------------------------

def _oracle_block_p(y, Y0, pre, fixed_effects, tol=1e-6):
    """augsynth's block conformal p-value for plain SCM, from first principles."""
    import cvxpy as cp
    if fixed_effects:
        y, Y0 = y - y.mean(), Y0 - Y0.mean(axis=0)
    w = cp.Variable(Y0.shape[1], nonneg=True)
    cp.Problem(cp.Minimize(cp.sum_squares(y - Y0 @ w)),
               [cp.sum(w) == 1]).solve(solver=cp.CLARABEL)
    u = y - Y0 @ np.asarray(w.value).ravel()
    m = u.size - pre
    shifts = np.array([np.abs(np.roll(u, s)[pre:]).sum() for s in range(u.size)])
    obs = shifts[0]
    scale = tol * max(obs, 1.0)
    return (float(np.mean(shifts >= obs + scale)),
            float(np.mean(shifts >= obs - scale)))


class TestProperties:
    @settings(max_examples=25, deadline=None)
    @given(seed=st.integers(0, 2 ** 31 - 1), T=st.integers(30, 60),
           J=st.integers(5, 12), post=st.integers(5, 12),
           lift=st.floats(0.0, 2.0), fixed_effects=st.booleans())
    def test_plain_scm_p_value_is_augsynths_test(
            self, seed, T, J, post, lift, fixed_effects):
        """The block p-value of a plain-SCM fit is augsynth's test of plain SCM
        (``progfunc = "none"``): refit simplex weights on every period of the
        null series, demeaned over the whole window when ``fixedeff``, and rank
        the post block's ``S_1`` among its ``T`` cyclic shifts. The oracle
        solves the simplex problem with cvxpy, not the library's solver, and
        the p-value must lie between the oracle's at ``obs + tol`` and at
        ``obs - tol``. The shipped refit (ridge, penalty re-selected on the
        window holding the lift) left p above 0.1 against a 100% lift on 11 of
        40 such panels, where this test rejects at 1/T."""
        pre = T - post
        y, Y0, _ = _toy(seed=seed, T=T, J=J, pre=pre, lift=lift)
        fit = ENGINE.fit_once(y, Y0, pre, pre, T - 1, 1, augment=None,
                              fixed_effects=fixed_effects)
        p = ENGINE.sweep_p_values(fit, y, Y0, pre, pre, T - 1, [0.0],
                                  conformal_type="block")["p_value"][0]
        lo, hi = _oracle_block_p(y, Y0, pre, fixed_effects)
        assert lo - 1e-12 <= p <= hi + 1e-12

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
