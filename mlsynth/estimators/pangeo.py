"""PANGEO: Parallel-trends supergeo experimental design.

PANGEO is a prospective **experimental-design** method for geographic
(geo) experiments, in the lineage of Supergeo Design (Chen, Doudchenko,
Jiang, Stein & Ying 2023). The Supergeo idea -- group geos into composite
"supergeos" and form balanced pairs, randomising treatment within each
pair, without trimming any geo -- is retained, including its set-
partitioning mixed-integer program.

The departure is the **matching objective**. Supergeo matches on a
*scalar* aggregate (the summed response) or a few summary covariate
balances. PANGEO instead matches on the full
pre-treatment **trajectory**: it chooses the partition whose treatment and
control halves are as *parallel as possible* over the pre-period, scored
by the difference-in-differences pre-period residual sum of squares (the
level-removed gap variance; cf.
:func:`mlsynth.utils.selector_helpers._did_from_mean`). Because the DiD
level shift is absorbed, two supergeos can differ in level yet still match
perfectly on *shape* -- exactly what a downstream DiD / synthetic-control
analysis needs, and what scalar sum-matching throws away.

Multi-arm support: a single categorical column names each geo's eligible
treatment arm (e.g. ``A``/``B``/``C``); arms occupy non-overlapping geos
and PANGEO designs each arm independently. The output is a **design**
(supergeo pairs + treatment/control assignment + achieved parallelism),
not a treatment effect.
"""

from __future__ import annotations

import functools
import warnings
from typing import Union

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ..config_models import PANGEOConfig
from ..exceptions import (
    MlsynthConfigError,
    MlsynthDataError,
    MlsynthEstimationError,
)
from ..utils.pangeo_helpers import refit
from ..utils.pangeo_helpers.border import border_weights, compute_border_share, kept_apart
from ..utils.pangeo_helpers.covariate_effects import adjust_for_covariates
from ..utils.pangeo_helpers.effects import (
    build_effect_report,
    compute_pangeo_effects,
)
from ..utils.pangeo_helpers.launched_design import read_launched
from ..utils.pangeo_helpers.held_out_parallelism import of_design as held_out_parallelism_of
from ..utils.pangeo_helpers.pipeline import run_pangeo
from ..utils.pangeo_helpers.plotter import plot_pangeo
from ..utils.pangeo_helpers.power import power_with_budget
from ..utils.pangeo_helpers.series import design_series, realized_series
from ..utils.pangeo_helpers.setup import build_post_matrix, prepare_pangeo_inputs
from ..utils.pangeo_helpers.budget import BudgetLimits
from ..utils.pangeo_helpers.spend import compute_spend_balance, market_spend
from ..utils.pangeo_helpers.structures import PangeoRemadeDesignWarning, PangeoResults
from ..utils.pangeo_helpers.trimmed_power import simulate_trimmed_power
from ..utils.pangeo_helpers.triplet_design import run_triplets


class PANGEO:
    """Parallel-trends supergeo experimental design.

    Parameters
    ----------
    config : PANGEOConfig or dict
        Configuration object. See
        :class:`mlsynth.config_models.PANGEOConfig`.
    """

    def __init__(self, config: Union[PANGEOConfig, dict]) -> None:
        if isinstance(config, dict):
            try:
                config = PANGEOConfig(**config)
            except ValidationError as exc:
                raise MlsynthConfigError(
                    f"Invalid PANGEO configuration: {exc}"
                ) from exc
        self.config: PANGEOConfig = config
        self.df: pd.DataFrame = config.df
        self.outcome: str = config.outcome
        self.arm: str = config.arm
        self.unitid: str = config.unitid
        self.time: str = config.time
        self.post_col = config.post_col
        self.weight_col = config.weight_col
        self.max_supergeo_size = config.max_supergeo_size
        self.min_pairs: int = config.min_pairs
        self.q_selection: str = config.q_selection
        self.q_min_pairs: int = config.q_min_pairs
        self.q_pair_search: bool = config.q_pair_search
        self.compute_q_sweep: bool = config.compute_q_sweep
        self.fast: bool = config.fast
        self.fast_candidates: int = config.fast_candidates
        self.objective: str = config.objective
        self.mip_backend: str = config.mip_backend
        self.mip_rel_gap: float = config.mip_rel_gap
        self.mip_abs_gap: float = config.mip_abs_gap
        self.recency_decay: float = config.recency_decay
        self.frac_E: float = config.frac_E
        self.refit_design: bool = config.refit_design
        self.covariates = config.covariates
        self.covariate_weights = config.covariate_weights
        self.standardize_covariates: bool = config.standardize_covariates
        self.compute_power: bool = config.compute_power
        self.power_target: float = config.power_target
        self.power_alpha: float = config.power_alpha
        self.power_post_periods = config.power_post_periods
        self.att_augment: bool = config.att_augment
        self.att_trend: bool = config.att_trend
        self.display_graphs: bool = config.display_graphs
        self.save = config.save

    def fit(self) -> PangeoResults:
        """Design the parallel supergeo pairs and return :class:`PangeoResults`.

        The held-out weeks choose the group size and give the minimum
        detectable effect; the design returned is then made on every
        pre-period week, unless ``refit_design`` is off.

        ``results.series`` holds the series the design is read on, for the
        program and for each arm: the treated aggregate, the control
        aggregate and the treated aggregate's augmented-DiD counterfactual,
        over the pre-period and, with post rows, on through the post-period.

        With a ``post_col``, the realized DiD ATT on the post rows is attached
        as ``results.effects``. It is read off the design the experiment ran
        when ``launched_design`` gives it. Without that the design is made
        again from the pre rows, with a ``PangeoRemadeDesignWarning``: it is
        the launched one only if those rows are the design run's.
        """
        try:
            if self.post_col is not None:
                if self.post_col not in self.df.columns:
                    raise MlsynthDataError(
                        f"post_col {self.post_col!r} missing.")
                pre_df = self.df[self.df[self.post_col] == 0].copy()
                post_df = self.df[self.df[self.post_col] != 0].copy()
                if pre_df.empty:
                    raise MlsynthDataError("No pre-period rows (post_col).")
            else:
                pre_df, post_df = self.df, None

            inputs = prepare_pangeo_inputs(
                df=pre_df, outcome=self.outcome, arm=self.arm,
                unitid=self.unitid, time=self.time,
                covariates=self.covariates,
                standardize_covariates=self.standardize_covariates,
                weight_col=self.weight_col,
                strata=self.config.strata,
                small_strata=self.config.small_strata,
                coordinates=self.config.coordinates,
                distance_weight=self.config.distance_weight,
            )
            design_spend = None
            if self.config.spend_col is not None:     # read and checked before the solve
                design_spend = market_spend(pre_df, inputs, self.config.spend_col, self.unitid, self.time)
            spend_gap = None
            if self.config.max_pair_spend_gap is not None:     # the config refuses the gap without spend_col
                spend_gap = (design_spend, self.config.max_pair_spend_gap)
            budget = None
            limits = BudgetLimits(cap=self.config.budget_cap, floor=self.config.budget_floor,
                                  max_sd=self.config.max_cut_sd)
            if limits.active:                                  # the config refuses limits without spend_col
                budget = (design_spend, limits)
            exclusion_spend = None
            if self.config.exclude_pairs != 0 and self.config.spend_col is not None:
                exclusion_spend, labels = build_post_matrix(
                    pre_df, inputs, self.config.spend_col, self.unitid, self.time)
                if list(labels) != list(inputs.time_labels):     # pragma: no cover - both read the same rows
                    raise MlsynthDataError("spend_col's periods do not match the outcome's.")
            borders = None
            if self.config.adjacency is not None:     # a panel market it does not name is refused before the solve
                W = border_weights(inputs.unit_names, self.config.adjacency)
                if self.config.separate_halves:
                    borders = kept_apart(W, self.config.separate_threshold)
            if self.config.supergeos_per_group == 3:       # the config refuses every option this path does not read
                solve, options = run_triplets, dict(
                    max_supergeo_size=self.max_supergeo_size, min_pairs=self.min_pairs,
                    objective=self.objective, recency_decay=self.recency_decay, frac_E=self.frac_E,
                    compute_power=self.compute_power, power_target=self.power_target, power_alpha=self.power_alpha,
                    power_post_periods=self.power_post_periods, att_augment=self.att_augment,
                    att_trend=self.att_trend, assignment_seed=self.config.assignment_seed,
                    verbose=self.config.verbose)
            else:
                solve, options = run_pangeo, dict(
                    max_supergeo_size=self.max_supergeo_size,
                    min_pairs=self.min_pairs,
                    fast_candidates=self.fast_candidates,
                    objective=self.objective,
                    recency_decay=self.recency_decay,
                    frac_E=self.frac_E,
                    covariate_weights=self.covariate_weights,
                    compute_power=self.compute_power,
                    power_target=self.power_target,
                    power_alpha=self.power_alpha,
                    power_post_periods=self.power_post_periods,
                    att_augment=self.att_augment,
                    att_trend=self.att_trend,
                    q_selection=self.q_selection,
                    q_min_pairs=self.q_min_pairs,
                    q_pair_search=self.q_pair_search,
                    compute_q_sweep=self.compute_q_sweep,
                    mip_backend=self.mip_backend,
                    mip_rel_gap=self.mip_rel_gap,
                    mip_abs_gap=self.mip_abs_gap,
                    assignment_seed=self.config.assignment_seed,
                    certify_node_limit=self.config.certify_node_limit,
                    popmusic_node_limit=self.config.popmusic_node_limit,
                    noise_stop_block=self.config.noise_stop_block,
                    search_node_limit=self.config.search_node_limit,
                    search_work_limit=self.config.search_work_limit,
                    certify_work_limit=self.config.certify_work_limit,
                    popmusic_work_limit=self.config.popmusic_work_limit,
                    search_threads=self.config.search_threads,
                    count_split=self.config.count_split,
                    odd_set_cuts=self.config.odd_set_cuts,
                    max_stratum_size=self.config.max_stratum_size,
                    seed_exact_search=self.config.seed_exact_search,
                    compare_unstratified=self.config.compare_unstratified,
                    certify_past_column_limit=self.config.certify_past_column_limit,
                    verbose=self.config.verbose,
                    borders=borders,
                    spend_gap=spend_gap,
                    budget=budget,
                    exclude_pairs=self.config.exclude_pairs,
                    exclusion_method=self.config.exclusion_method,
                    max_excluded_share=self.config.max_excluded_share,
                    exclusion_spend=exclusion_spend,
                )
            launched = None
            if self.config.launched_design is not None:
                launched = functools.partial(
                    read_launched, table=self.config.launched_design, objective=self.objective, frac_E=self.frac_E,
                    att_augment=self.att_augment, att_trend=self.att_trend)
            elif post_df is not None and not post_df.empty:
                warnings.warn(
                    f"PANGEO made the design again from the panel's {inputs.Y.shape[1]} pre-periods and read the effect "
                    "off it. That is the design you launched only if nothing it reads has changed since: a week, a "
                    "market or a setting more or less can change which markets count as treated. Pass launched_design "
                    "(the design run's results, or their design_table) to read the launched one.",
                    PangeoRemadeDesignWarning, stacklevel=2)
            # The held-out weeks make the choices and measure the noise; the design returned is then made on every
            # pre-period week (utils/pangeo_helpers/refit.py).
            results = refit.design(solve, inputs, options, launched=launched, refit=self.refit_design,
                                   for_the_test=post_df is not None and not post_df.empty)
            results = results.model_copy(update={"held_out_parallelism": held_out_parallelism_of(results, inputs)})
            if self.config.adjacency is not None:
                results = results.model_copy(update={
                    "border_share": compute_border_share(results, inputs.unit_names, self.config.adjacency)})
            if borders is not None:
                results = results.model_copy(update={"metadata": {
                    **results.metadata, "separate_threshold": float(self.config.separate_threshold)}})
            if self.config.power_simulations:
                uw = inputs.weights
                results = results.model_copy(update={"power": simulate_trimmed_power(
                    results.power, results.held_out_designs, draws=self.config.power_simulations,
                    unit_weights=None if uw is None else dict(zip(inputs.unit_names, map(float, uw))),
                    trim_rate=self.config.trim_rate, max_trim_rate=self.config.max_trim_rate,
                    rule=self.config.trim_rule)})
            if design_spend is not None:
                results = results.model_copy(update={"spend_balance": compute_spend_balance(
                    results, inputs.unit_names, design_spend, periods=inputs.Y.shape[1])})
            if self.config.power_budget is not None:
                results = results.model_copy(update={
                    "power": power_with_budget(results.power, self.config.power_budget)})

            if post_df is not None and not post_df.empty:
                Y_post, post_labels = build_post_matrix(
                    post_df, inputs, self.outcome, self.unitid, self.time)
                spend = None
                if self.config.spend_col is not None:
                    spend = tuple(build_post_matrix(
                        frame, inputs, self.config.spend_col, self.unitid, self.time)[0]
                        for frame in (pre_df, post_df))
                adjusted = None
                if self.config.adjust_covariates is not None:
                    adjusted = adjust_for_covariates(
                        pre_df, post_df, inputs, Y_post, self.config.adjust_covariates, outcome=self.outcome,
                        unitid=self.unitid, time=self.time, mean_regressor=self.config.adjust_mean_regressor,
                        trend=self.att_trend)
                effects = compute_pangeo_effects(
                    results, inputs, Y_post, alpha=self.power_alpha,
                    augment=self.att_augment, trend=self.att_trend, spend=spend, adjusted=adjusted,
                    trimmed_match=self.config.trimmed_match, trim_rate=self.config.trim_rate,
                    max_trim_rate=self.config.max_trim_rate, trim_rule=self.config.trim_rule)
                results = results.model_copy(update={
                    "effects": effects,
                    "report": build_effect_report(effects),
                    "series": realized_series(effects, np.concatenate([inputs.time_labels, post_labels]),
                                              inputs.Y.shape[1]),
                })
            else:
                # No post period yet: the same series over the pre-period, on the result and not only in the plot.
                results = results.model_copy(update={"series": design_series(
                    results, inputs, augment=self.att_augment, trend=self.att_trend)})

            if self.display_graphs:
                plot_pangeo(results, save=self.save, outcome_label=self.outcome)
            return results
        except (MlsynthConfigError, MlsynthDataError, MlsynthEstimationError):
            raise
        except Exception as exc:
            raise MlsynthEstimationError(
                f"PANGEO design failed: {exc}"
            ) from exc
