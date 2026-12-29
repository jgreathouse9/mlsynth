"""Configuration for the PANGEO estimator.

Co-located with the helper package; re-exported from
:mod:`mlsynth.config_models` for backward compatibility.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Literal, Optional, Union
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from .border import check_adjacency
from .launched import supergeos_of, table_of
from .parallelism import option_name

#: The exact path's default node budgets for a design run by the estimator: the capped search (the start design's
#: search and the proof), POPMUSIC, and the iterative cutoff. Measured on the seasonal simulated arms (seed 0, 42 design
#: periods, serial tree, three solves side by side on four cores): the optimum was proved at 40 markets and Q = 3 in
#: 29 s and at 80 markets and Q = 2 in 80 s. The library function ``columns.solve_exact`` keeps the study budgets
#: (``cover.SEARCH_NODE_LIMIT`` and the rest) as its own defaults.
DESIGN_SEARCH_NODE_LIMIT = 5_000_000
DESIGN_POPMUSIC_NODE_LIMIT = 1_000_000
#: The certify rounds are stopped by their work limit (below): a node there read 7,500 to 29,000 groups on the 60-market
#: arms at Q = 3 that a cap of 500,000 nodes had stopped with 1 to 3% of the work limit used, and all three are proved
#: optimal without it. This cap binds only where a node reads fewer than 200 groups. The certified gap at 120 markets and
#: Q = 2 (seasonal arms, 42 design periods, serial tree, one core each, four solves side by side), at a cap of 500,000
#: nodes and at this one: 6.91% in 240 s and 0.29% in 1,557 s on seed 1; 6.89% in 246 s and 4.92% in 1,422 s on seed 2.
#: The closing search (``cover.CERTIFY_CLOSING``), added since, brings the latter to 4.00%, and 200 volume steps a node
#: in the rounds (``cover.CERTIFY_ITERATIONS``) bring the two to 0.24% and 3.56%.
DESIGN_CERTIFY_NODE_LIMIT = 1_000_000_000

#: The same stages' default work limits, in group visits (the groups the volume tree's steps read,
#: ``vtree.search``): a node costs about as many visits as the groups still open at it, so a node budget alone does not
#: bound a stage's time. Set on the Trimmed Match example data (174 geos, weekly, Q = 2, past the column limit): at
#: the node budgets above, the window to week 48 made 1.44e10 visits in its proof (5M nodes, 339 s), 1.76e9 in
#: POPMUSIC (1M nodes, 31 s) and 1.67e11 in its certificate (500k nodes, 1,175 s), so it runs as before; the window to
#: week 32 made 7.5e9 visits in 1,500 proof nodes (150 s), and these limits end its stages after 2e10, 5e9 and 2e11
#: visits. Single-threaded, with other jobs on the machine, the kernel made 4e7 to 1.4e8 visits a second.
DESIGN_SEARCH_WORK_LIMIT = 20_000_000_000
DESIGN_POPMUSIC_WORK_LIMIT = 5_000_000_000
DESIGN_CERTIFY_WORK_LIMIT = 200_000_000_000

_FAST_DEPRECATED = ("PANGEO: 'fast' is deprecated and no longer changes the design; it will be removed in a later "
                    "release. Every arm is designed by the exact path, which returns a proved optimum or a "
                    "certified gap.")


_WITH_THREE = frozenset({
    "df", "outcome", "arm", "unitid", "time", "post_col", "launched_design", "spend_col", "weight_col",
    "supergeos_per_group",
    "max_supergeo_size", "min_pairs", "assignment_seed", "objective", "recency_decay", "frac_E", "refit_design",
    "compute_power",
    "power_target", "power_alpha", "power_post_periods", "power_budget", "att_augment", "att_trend",
    "display_graphs", "save", "verbose"})
"""The options a design of groups of three reads (``supergeos_per_group=3``)."""


def _is_default(field, value) -> bool:
    """Whether an option holds its default: None where that is the default, or an equal plain value. A table or a list
    is a choice made."""
    return value is field.default or (isinstance(value, (int, float, str)) and value == field.default)


class PANGEOConfig(BaseModel):
    """Configuration for the PANGEO experimental-design estimator.

    Parallel-trends supergeo design (in the Supergeo / Chen et al. 2023
    lineage): partitions each treatment arm's geos into supergeo pairs
    whose treatment/control halves are maximally parallel over the
    pre-period, via a cvxpy/HiGHS set-partitioning MIP. A prospective
    *design* method -- it returns supergeo pairs + a treatment/control
    assignment, not a treatment effect -- so it takes a single categorical
    ``arm`` column, not a binary ``treat`` indicator.

    Parameters
    ----------
    df : pd.DataFrame
        Historical (pre-treatment) balanced long panel.
    outcome : str
        Historical outcome column (e.g. sales).
    arm : str
        Single categorical column naming each geo's eligible treatment arm
        (e.g. values ``A``/``B``/``C``). Arms occupy non-overlapping geos;
        the design runs independently within each arm.
    unitid : str
        Unit (geo) identifier column.
    time : str
        Time-period column.
    post_col : str, optional
        0/1 indicator column marking post-treatment periods (0 = pre). When
        given, the design is built on the pre rows alone -- identical to the
        design-only result -- and the realized difference-in-differences ATT
        is additionally computed on the post rows (``results.effects``).
    launched_design : pd.DataFrame or PangeoResults, optional
        With ``post_col``, the design the experiment ran: the design run's
        results, or its ``design_table`` as saved. The effects are read off
        its groups and its treated halves. Without it the design is made
        again from the pre rows, which is the launched one only if nothing
        it reads has changed since; a ``PangeoRemadeDesignWarning`` says so.
    adjust_covariates : str or list of str, optional
        Numeric time-varying columns the treatment cannot move, realized
        weather above all. With ``post_col``, their slopes are fitted on the
        pre-period rows with market and period effects, and each market's
        outcome loses the slopes times its covariates' distance from the
        all-market mean of the period before the effects are estimated
        (``results.effects.covariate_adjustment``). The design does not read
        them. Never name a column the treatment can move (price, traffic).
    adjust_mean_regressor : bool
        With ``adjust_covariates``, each covariate's all-market mean is also
        a regressor of the augmented DiD (default). Costs one pre-period
        degree of freedom per covariate.
    weight_col : str, optional
        Per-unit aggregation weight (e.g. population), constant within a
        unit. Makes both the supergeo design and the ATT population-weighted.
    max_supergeo_size : int
        Q -- the maximum size of either supergeo within a pair. Set ``1``
        to recover classic matched pairs.
    min_pairs : int
        Minimum number of supergeo pairs per arm.
    strata : str or list of str, optional
        Column, or columns ordered from broad to fine, naming each geo's
        stratum (a region; regions then states). No supergeo pair crosses the
        finest level, and each stratum of each arm is designed as the arm
        would be.
    adjacency : pd.DataFrame, optional
        Border lengths between markets: square, indexed and columned by
        market, symmetric, non-negative and finite (zero for no border; the
        diagonal is not read). Every panel market needs a row. Each arm
        reports the share of its border that separates a treated market from
        a control market (``results.border_share``); the design changes only
        with ``separate_halves``.
    separate_halves : bool
        No pair puts two markets that share a border (a positive entry of
        ``adjacency``) in opposite halves, so no border separates the halves
        of one pair whatever its coin. Needs ``adjacency``. Off by default.
    separate_threshold : float
        The ``adjacency`` entry above which ``separate_halves`` keeps two
        markets apart. 0 (default): every positive entry, the rule for a
        table of border lengths. For a table of commuting or shopping flows,
        where almost every two markets have a positive entry, the flow (in
        the table's units) past which two markets are kept apart. An entry
        equal to the threshold is not kept apart. Read only with
        ``separate_halves``.
    exclude_pairs : int or 'cv'
        Pairs of each arm left out at design time, or 'cv' to choose the
        count on the held-out window. 0 by default. The estimate then refers
        to the included markets.
    exclusion_method : {'nested', 'optimal'}
        Drop the full pairing's costliest pairs, or re-pair the rest.
    max_excluded_share : float
        Cap on the share of an arm's pairs exclusion may drop (0.25).
    max_pair_spend_gap : float, optional
        A share tau in [0, 1): every pair's halves keep design spends with
        ``|S_T - S_C| <= tau (S_T + S_C)``, so the treated half holds between
        ``(1 - tau)/2`` and ``(1 + tau)/2`` of its pair's spend whatever its
        coin. Needs ``spend_col``. Off by default.
    budget_cap, budget_floor, max_cut_sd : float, optional
        Limits on each arm's go-dark cut over every assignment: at most
        ``budget_cap``, at least ``budget_floor``, standard deviation at most
        ``max_cut_sd``, in ``spend_col`` summed over the design window. Each
        arm is designed without them first and re-designed with them only when
        its design breaks one (``results.budget_limits``). Need ``spend_col``.
    """

    class Config:
        arbitrary_types_allowed = True
        extra = "forbid"   # an option the config does not define is refused, not ignored (CLAUDE.md invariant 1)

    df: pd.DataFrame = Field(..., description="Historical pre-treatment panel.")
    outcome: str = Field(..., description="Historical outcome column (e.g. sales).")
    arm: str = Field(..., description="Categorical column of each geo's arm.")
    unitid: str = Field(..., description="Unit (geo) identifier column.")
    time: str = Field(..., description="Time-period column.")
    post_col: Optional[str] = Field(
        default=None,
        description="0/1 indicator of post-treatment periods. If given, the "
                    "design uses pre rows only and a realized DiD ATT is "
                    "computed on the post rows (results.effects).")
    launched_design: Optional[pd.DataFrame] = Field(
        default=None,
        description="The design the experiment ran, for the analysis run "
                    "(needs post_col): the design run's results, or its "
                    "results.design_table as saved, one row a market with the "
                    "columns unit, arm, group, part and status (treatment, "
                    "control or excluded). The effects are read off its groups "
                    "and its treated halves (results.design_source is "
                    "'launched'). Only the design judged on held-out weeks is "
                    "still solved for, whose noise the power analysis and the "
                    "time-based test read. Without this option an analysis run "
                    "makes the design again from its pre rows. Weeks that "
                    "arrived between the design and the launch then change the "
                    "groups and which half counts as treated, so the fit warns "
                    "(PangeoRemadeDesignWarning).")
    spend_col: Optional[str] = Field(
        default=None,
        description="Per-unit, per-period ad spend column. The design reads "
                    "its pre-period rows: each designed market's spend summed "
                    "over them gives results.spend_balance, how the treated "
                    "halves' spend (what a go-dark cuts) varies with the "
                    "coins. With post_col, the incremental return on ad spend "
                    "(incremental outcome over incremental spend) is also "
                    "reported per level with its sign-flip confidence set "
                    "(results.effects.ratio).")
    trimmed_match: bool = Field(
        default=False,
        description="With post_col, also report Trimmed Match (Chen and Au "
                    "2022) per level: on the lift (results.effects.trimmed_lift) "
                    "and, with spend_col, on the iROAS (results.effects.trimmed). "
                    "Each is the root of the trimmed mean of the pairs' "
                    "residuals, which a few pairs with outlying responses do not "
                    "decide, with its interval at level 1 - power_alpha. Each "
                    "pair enters with its weighted response contrast and its "
                    "weighted counterfactual response (lift) or spend contrast "
                    "(iROAS), so with no trimming the estimate is the ratio's.")
    trim_rate: Optional[float] = Field(
        default=None, ge=0.0, lt=0.5,
        description="A fixed Trimmed Match trim rate lambda: m = ceil(n lambda) "
                    "pairs are trimmed from each end. None chooses the rate per "
                    "level, the one whose 50% interval is narrowest (Chen and "
                    "Au, section 6). Needs trimmed_match or power_simulations.")
    max_trim_rate: float = Field(
        default=0.25, ge=0.0, lt=0.5,
        description="Largest trim rate the data-driven choice considers. Needs "
                    "trimmed_match or power_simulations.")
    trim_rule: Literal["paper", "reference"] = Field(
        default="paper",
        description="'paper': Student t threshold and the trim rate minimising "
                    "the 50% interval's width (Chen and Au 2022, sections 5.2 "
                    "and 6). 'reference': google/trimmed_match's normal "
                    "threshold, standard-error trim rule and wide-interval "
                    "fallback. Needs trimmed_match or power_simulations.")
    weight_col: Optional[str] = Field(
        default=None,
        description="Per-unit aggregation weight column (e.g. population); "
                    "makes the design and ATT population-weighted.")
    max_supergeo_size: Optional[int] = Field(
        default=None, ge=1,
        description="Q: max size of either supergeo within a pair. If None "
                    "(default), Q is selected automatically by minimising the "
                    "program-level MDE over feasible Q (see metadata "
                    "'q_sweep').")
    supergeos_per_group: Literal[2, 3] = Field(
        default=2,
        description="How many supergeos a group holds, one of them treated. 2 "
                    "(default) is a pair: half the supergeos are treated. 3 "
                    "treats one supergeo in three, each with probability 1/3, "
                    "so a go-dark or a heavy-up touches a third of the markets "
                    "(Chen et al. 2023, arXiv:2301.12044, section 5). The "
                    "groups are chosen by an exact search on the same "
                    "trajectories; max_supergeo_size is then the most markets "
                    "a supergeo holds and must be 1 (the arm's number of "
                    "markets a multiple of 3) or 2 (any number from 3 up), and "
                    "min_pairs the fewest groups. Without a floor the search "
                    "merges markets into few groups, and two groups cannot "
                    "reject at 5%, so set min_pairs. Takes the objectives "
                    "'trajectory' and 'weighted', weight_col, spend_col and "
                    "several arms; the other design options are refused.")
    min_pairs: int = Field(
        default=1, ge=1,
        description="Minimum number of supergeo pairs per arm.")
    strata: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Column, or columns ordered from broad to fine (regions, "
                    "then states within them), naming each geo's stratum, "
                    "constant within a geo. Each arm is cut at the finest "
                    "column and each stratum is designed as the arm would be, "
                    "so no supergeo pair crosses a stratum; the result is the "
                    "optimum among such designs when every stratum's proof "
                    "finishes (stratum_reports). The columns must nest, every "
                    "stratum of an arm needs at least 2 geos, and min_pairs "
                    "must not exceed the fewest pairs the strata hold between "
                    "them. Stored as a list of columns.")
    max_stratum_size: Optional[int] = Field(
        default=None,
        description="Largest number of geos the exact path designs as one "
                    "arm or stratum. A larger one is split into automatic "
                    "strata of near-equal size by balanced k-means on the "
                    "rows the cost uses, each designed exactly, then repaired "
                    "by exact re-solves of pairs of strata "
                    "(results.automatic_strata). It is also the size of the "
                    "automatic strata, which hold at most 16 geos when it is "
                    "None (default). An arm is then split only past "
                    "MAX_COLUMNS, and there only in the cases "
                    "certify_past_column_limit names. At least 2. Pairs "
                    "(max_supergeo_size=1) are never split.")
    seed_exact_search: bool = Field(
        default=True,
        description="When max_stratum_size splits an arm or stratum the exact "
                    "path can design whole, start the exact search from the "
                    "split's design and return the better of the two, with "
                    "the search's certificate (True); False returns the "
                    "split's design alone, uncertified. Past MAX_COLUMNS see "
                    "certify_past_column_limit.")
    certify_past_column_limit: bool = Field(
        default=True,
        description="Past MAX_COLUMNS, search every group a cheaper design "
                    "could use, without storing the rest (True): the root LP "
                    "by streamed column generation, then the exact path's "
                    "search, POPMUSIC and certify rounds on the groups the "
                    "root LP's bound cannot exclude at a first design's cost. "
                    "The design returned is never worse than the first and "
                    "carries a certified gap (mip_reports, path 'streamed'). "
                    "Under objective 'trajectory' or 'weighted', with "
                    "separate_halves off, no max_pair_spend_gap and no "
                    "max_stratum_size, the first design is the side-means "
                    "start's, which forms no strata (results.start_designs). "
                    "In every other case, and where that start finds no "
                    "design, it is the automatic strata's "
                    "(results.automatic_strata). False returns the automatic "
                    "strata's design alone, uncertified.")
    verbose: bool = Field(
        default=False,
        description="Log the exact solver's progress through the logging "
                    "module, to stderr when no handler is configured: within "
                    "MAX_COLUMNS each stage of the exact path (scoring, the root "
                    "LP, each search, POPMUSIC, the certificate, each MIP) and the "
                    "running search's counters every few seconds; past it each "
                    "column-generation round of the streamed solver, the "
                    "survivors, each search stage, the running search's "
                    "counters every few seconds and the result. Silent when "
                    "False.")
    compare_unstratified: bool = Field(
        default=False,
        description="With strata, also design every arm across all its geos "
                    "(same Q and settings) and report both designs' in-sample "
                    "and held-out costs, pair counts and MDEs in "
                    "results.strata_price. The design returned is the "
                    "stratified one. Costs a second design per arm.")
    small_strata: Literal["raise", "merge"] = Field(
        default="raise",
        description="What to do with a stratum of an arm too small to hold "
                    "a pair (one geo). 'raise' refuses it. 'merge' joins it to "
                    "the stratum under the same parent whose within-stratum "
                    "sum of squares it raises least, on the rows the design's "
                    "cost uses (each geo's estimation-window path with its "
                    "level removed, covariates stacked in with their weights), "
                    "going up a level only when it is alone under its parent; "
                    "the result names the merged strata (merged_strata). Needs "
                    "strata.")
    q_selection: Literal["mde_min", "pareto_1se"] = Field(
        default="mde_min",
        description="Rule for automatic Q (only when max_supergeo_size is "
                    "None). 'mde_min' picks the feasible Q of smallest program "
                    "MDE. 'pareto_1se' treats Q as a two-objective choice "
                    "(minimise MDE, maximise pair count K): keep the "
                    "Pareto-efficient Q on (MDE down, K up), then a 1-SE "
                    "tie-break takes the largest K whose MDE is within one "
                    "standard error of the frontier's best -- spending pairs on "
                    "power only when the gain beats its own sampling noise.")
    q_min_pairs: int = Field(
        default=1, ge=1,
        description="Inference floor for q_selection='pareto_1se': prefer a Q "
                    "with at least this many supergeo pairs when the 1-SE band "
                    "admits one (more pairs => more credible permutation / "
                    "t-based inference). Ignored for 'mde_min'.")
    q_pair_search: bool = Field(
        default=False, strict=True,
        description="With automatic Q (max_supergeo_size None), also search "
                    "the pair count. Each size's cheapest design tends to "
                    "hold few, large groups, and the MDE falls as pairs are "
                    "added, so designs between the sizes' cheapest ones can "
                    "have a lower MDE. With True each size is designed at "
                    "rising floors on its pair count (each floor one past "
                    "the count the last design held), every design is a row "
                    "of metadata['q_sweep'], and q_selection chooses among "
                    "them; metadata['q_pair_floor'] is the floor of the "
                    "design returned, so max_supergeo_size=q_selected with "
                    "min_pairs=q_pair_floor reproduces it. It designs more: "
                    "timed against the plain sweep it took 0.7 times as long "
                    "at 16 markets, 1.1 at 20 and 1.2 at 24 swept to size 6, "
                    "and 2.1 to 2.7 times at 24 swept to size 4. The row "
                    "chosen is the least of more scores, so its score sits "
                    "lower against its design's MDE than the plain sweep's "
                    "(docs/pangeo.rst gives the measured sizes). False "
                    "(default) designs each size once. Not built with a "
                    "size given, strata or max_stratum_size.")
    compute_q_sweep: bool = Field(
        default=False,
        description="When max_supergeo_size is fixed, also run the full Q sweep "
                    "and attach it to metadata['q_sweep'] (feasibility, pair "
                    "count, mean program MDE + its SE, randomization p-value "
                    "floor per Q) so the chosen Q can be audited against the "
                    "Pareto/1-SE alternatives. No effect in auto-Q mode, where "
                    "the sweep is always produced.")
    assignment_seed: int = Field(
        default=0,
        description="Seed of the fair coin drawn in each supergeo pair to "
                    "decide which half is treated (Chen et al. 2023, "
                    "arXiv:2301.12044v1, section 2, p. 7): an integer from 0 to "
                    "2^63 - 1. Set a different seed for a different draw. The "
                    "same seed gives the same draw on the same pre-period rows "
                    "alone; an analysis run reads the launched draw from "
                    "launched_design.")
    adjacency: Optional[pd.DataFrame] = Field(
        default=None,
        description="Border lengths between markets: a square DataFrame indexed "
                    "and columned by market, symmetric, non-negative and finite "
                    "(zero for no border; the diagonal is not read), with a row "
                    "for every panel market. Each arm reports the share of its "
                    "border that separates a treated market from a control market "
                    "(results.border_share); the design changes only with "
                    "separate_halves.")
    separate_halves: bool = Field(
        default=False, strict=True,
        description="Keep two markets that share a border (a positive entry of "
                    "adjacency) out of opposite halves of one pair, so no border "
                    "separates a pair's treated half from its control half "
                    "whatever its coin. Each group is split only where no border "
                    "crosses between its halves. A Q with no design that keeps "
                    "them apart is skipped by the automatic choice of Q; a "
                    "design with no such split for some group raises. Needs "
                    "adjacency.")
    separate_threshold: float = Field(
        default=0.0, ge=0.0, strict=True, allow_inf_nan=False,
        description="The adjacency entry above which separate_halves keeps two "
                    "markets apart. 0 (default): every positive entry, the rule "
                    "for a table of border lengths. For a table of commuting or "
                    "shopping flows, where almost every two markets have a "
                    "positive entry, the flow (in the table's units) past which "
                    "two markets are kept apart. An entry equal to the threshold "
                    "is not kept apart. Read only with separate_halves.")
    max_pair_spend_gap: Optional[float] = Field(
        default=None, ge=0.0, lt=1.0, strict=True, allow_inf_nan=False,
        description="Keep each pair's halves near equal in spend: a share tau "
                    "in [0, 1) such that every pair's two halves, with design "
                    "spends S_T and S_C (spend_col summed over the design "
                    "rows), satisfy |S_T - S_C| <= tau (S_T + S_C). Whatever "
                    "its coin, each pair's treated half then holds between "
                    "(1 - tau)/2 and (1 + tau)/2 of the pair's spend. Each "
                    "group is split only where its halves meet the gap, read "
                    "with a floating-point rule that admits every split within "
                    "it and none past tau + 8 gamma_(2Q+2) (gamma_n = n u / "
                    "(1 - n u), u = 2^-53). A Q with no design that meets it is "
                    "skipped by the automatic choice of Q; a design with no such "
                    "split for some group raises. Needs spend_col; None leaves "
                    "the design as without spend.")
    budget_cap: Optional[float] = Field(
        default=None, ge=0.0, allow_inf_nan=False,
        description="The most a go-dark may cut from each arm, in spend_col "
                    "summed over the design window: every assignment's treated "
                    "halves spend at most this, sum_k max(S_k+, S_k-) <= cap. "
                    "Each arm is designed without it first and kept when it "
                    "meets it; otherwise re-designed through the exact-cover "
                    "program with the row. A cap below half an arm's spend "
                    "admits no design and raises. Needs spend_col.")
    budget_floor: Optional[float] = Field(
        default=None, ge=0.0, allow_inf_nan=False,
        description="The least a go-dark must cut from each arm (for power), "
                    "in spend_col summed over the design window: every "
                    "assignment's treated halves spend at least this, "
                    "sum_k min(S_k+, S_k-) >= floor. Applied as budget_cap is. "
                    "A floor above half an arm's spend admits no design and "
                    "raises. Needs spend_col.")
    max_cut_sd: Optional[float] = Field(
        default=None, ge=0.0, allow_inf_nan=False,
        description="The largest standard deviation of each arm's go-dark cut "
                    "over the coins, sqrt(sum_k g_k^2) / 2 with g_k the gap "
                    "between pair k's halves' spend over the design window. "
                    "Applied as budget_cap is. Needs spend_col.")
    exclude_pairs: Union[int, Literal["cv"]] = Field(
        default=0,
        description="Pairs of each arm left out of the experiment at design "
                    "time (Trimmed Match Design's geo exclusion): a count, or "
                    "'cv' to choose it per arm on the held-out window as the "
                    "count of least cost-adjusted RMSE of the ratio "
                    "estimator, sqrt(sum_k D_k^2) over the kept markets' "
                    "held-out spend, among the designs formed on the "
                    "estimation window (the fewest dropped among ties). The "
                    "estimate then refers to the included markets' return, "
                    "not the full arm's, and differs from it when the return "
                    "varies with market size (results' arm_designs[arm]."
                    "estimand; PANGEO_ROADMAP.md, phase 5). Needs "
                    "max_supergeo_size=1 and mip_backend='auto', and is not "
                    "built with strata, separate_halves or "
                    "max_pair_spend_gap; 'cv' needs spend_col. 0 (default) "
                    "excludes none.")
    exclusion_method: Literal["nested", "optimal"] = Field(
        default="nested",
        description="Which pairs exclude_pairs drops: 'nested' (default; "
                    "Trimmed Match Design's rule) the costliest of the full "
                    "optimal pairing, 'optimal' those outside the least-cost "
                    "matching of the pairs kept, re-paired. Needs "
                    "exclude_pairs.")
    max_excluded_share: float = Field(
        default=0.25, gt=0.0, lt=1.0, strict=True, allow_inf_nan=False,
        description="The largest share of an arm's pairs exclude_pairs may "
                    "drop, rounded down, and never so many that fewer than "
                    "min_pairs remain; a fixed count past it is refused and "
                    "'cv' searches up to it. Needs exclude_pairs.")
    fast: Optional[bool] = Field(
        default=None, strict=True,
        description="Deprecated, and removed in a later release: it no longer "
                    "changes the design. Every arm is designed by the exact "
                    "path (every admissible group scored, the root bound, a "
                    "capped search, POPMUSIC and the iterative cutoff), which "
                    "returns a proved optimum or a certified gap. The "
                    "clustering heuristic it used to select measured 6.4 to "
                    "26.8 times the optimum's cost on seasonal arms of 20 to 80 "
                    "markets and no longer runs (max_stratum_size and "
                    "certify_past_column_limit say how an arm too large for "
                    "the exact path is designed). Passing True or False "
                    "raises a DeprecationWarning.")
    fast_candidates: int = Field(
        default=5, ge=1,
        description="Accepted and unused: the clustering heuristic it tuned "
                    "no longer runs (max_stratum_size and "
                    "certify_past_column_limit say how an arm too large for "
                    "the exact path is designed).")
    objective: Literal["trajectory", "r2", "weighted", "supergeo_total", "ss_res"] = Field(
        default="trajectory",
        description="What the design makes small, summed over pairs. "
                    "'trajectory': the squared gap between the two halves' "
                    "average paths in each period, after removing the gap's "
                    "own average, added up over the periods (in the outcome's "
                    "squared units, so pairs that move more count more). "
                    "'ss_res' is its earlier name and is stored as "
                    "'trajectory'. 'r2': the same sum over the average "
                    "movement of the two halves (1-R^2; every pair counts "
                    "equally). 'weighted': the same sum with recent periods "
                    "counting more. "
                    "'supergeo_total': the design objective of Chen et al. "
                    "(2023, arXiv:2301.12044v1, section 2, p. 8): the squared "
                    "difference of the halves' totals over the estimation "
                    "window, with no level shift and no trajectory. "
                    "'supergeo_total' is available at every Q: pairs are "
                    "paired in sorted order of their totals (a closed form), "
                    "and groups (Q >= 2, each half at most Q markets) go to "
                    "the exact path, since no closed form is known for them "
                    "(the paper shows the design NP-hard for groups of three "
                    "markets, section 3.1, Theorem 5, p. 13). The paper caps "
                    "a group at u markets split any way (section 3, p. 12, "
                    "with u = 4 in its section 4): at Q = 2 the groups are its "
                    "u = 4 groups, a group of four split two against two, "
                    "not one against three. Reach for it to compare designs "
                    "on the paper's objective.")
    mip_backend: Literal["auto", "mlsynth", "highspy", "cvxpy"] = Field(
        default="auto",
        description="Backend for the exact-cover MIP: 'auto' "
                    "solves it with the library's own branch and bound. "
                    "Naming a backend asks for that MIP in "
                    "place of the exact path's search: 'mlsynth' is the "
                    "library's; 'highspy' (which must be installed) and "
                    "'cvxpy' (its first installed MILP solver, HiGHS by "
                    "preference) are reference solvers. All state the same "
                    "program.")
    mip_rel_gap: float = Field(
        default=0.0, ge=0.0, lt=1.0, allow_inf_nan=False,
        description="Relative gap the exact path must close (groups "
                    "larger than pairs): the exact-cover search stops once "
                    "its design is within it of the bound it proved, and the "
                    "MIP, where one runs, solves to it. 0, the default, solves "
                    "to the optimum; HiGHS's own default of 1e-4 returned a design "
                    "0.002% dearer than the optimum on a 20-market panel with "
                    "one outlying market and reported it optimal. The gap "
                    "asked for and the gap proven are on the result "
                    "(mip_reports).")
    mip_abs_gap: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False,
        description="Absolute gap the exact path must close, in the "
                    "objective's units, for the search and the MIP alike; 0 by "
                    "default.")
    search_node_limit: int = Field(
        default=DESIGN_SEARCH_NODE_LIMIT, ge=0, strict=True,
        description="Nodes the exact path's proof (groups larger than "
                    "pairs) may place, searching from the best design so far "
                    "for a cheaper one and for the proof that none exists. "
                    "An arm whose proof finishes inside it is returned "
                    "optimal. Past the column limit, as within it, only the "
                    "start design's search runs before the proof (a quick "
                    "search past it, cover.STREAMED_QUICK_LIMIT, is 0 nodes "
                    "by default), unless the cutoff, lowered to fit the "
                    "column limit, cuts a group of the automatic design: then "
                    "a quick search of up to 1,500,000 nodes runs first "
                    "(cover.STREAMED_CUT_START_LIMIT), capped by this limit. "
                    "The side-means start has been through the start "
                    "design's search already: while the cutoff keeps it, that "
                    "search is not run a second time and the proof starts "
                    "from it. "
                    "The start design's search keeps its own cap of 200,000 "
                    "nodes (cover.START_NODE_LIMIT), and POPMUSIC and the "
                    "certify rounds theirs (popmusic_node_limit, "
                    "certify_node_limit). 0 skips the start design's search "
                    "and the proof: within the column limit the arm goes to "
                    "the MIP loop. Deterministic: the same panel gives the "
                    "same design on any machine.")
    certify_node_limit: int = Field(
        default=DESIGN_CERTIFY_NODE_LIMIT, ge=0, strict=True,
        description="Nodes the exact path (groups larger than pairs) may "
                    "place after its proof stops at its cap, raising a proved "
                    "lower bound by the iterative cutoff (rounds below the "
                    "root bound times 1.01^i, i chosen by predicted cost). If "
                    "the rounds prove the design, it is optimal; if the "
                    "budget runs out first, the best "
                    "design is returned with the gap it certified "
                    "(mip_reports: search 'certified', status "
                    "'certified_gap', dual_bound and proven_gap) and a "
                    "PangeoCertifiedGapWarning. Deterministic. With the "
                    "default budgets a 120-market Q = 2 seasonal arm was "
                    "returned within a certified 5.11% of the optimum in "
                    "454 s. 0 leaves a capped proof to the MIP loop.")
    popmusic_node_limit: int = Field(
        default=DESIGN_POPMUSIC_NODE_LIMIT, ge=0, strict=True,
        description="Nodes the exact path (groups larger than pairs) may "
                    "place each time it improves a design by POPMUSIC: a "
                    "capped proof's design before the iterative cutoff, "
                    "and the design the proof starts from when no search "
                    "holds one (the proof then starts from consecutive "
                    "pairs). "
                    "Every group of the design seeds a cluster of its nearest "
                    "groups, re-covered exactly, a cover kept only when its "
                    "upper bound is lower, so the design never gets worse, "
                    "and the certified gap is then measured from the better "
                    "design. Deterministic. 0 skips it.")
    search_work_limit: Optional[int] = Field(
        default=DESIGN_SEARCH_WORK_LIMIT, ge=0, strict=True,
        description="Group visits the exact path's proof (groups larger "
                    "than pairs) may make: each node it bounds visits about "
                    "as many groups as are still open at it, so its cost "
                    "per node varies by orders of magnitude between panels "
                    "and search_node_limit alone does not bound its time. "
                    "The proof stops at whichever of the two limits comes "
                    "first, and a proof stopped by this one goes on as one "
                    "stopped by its node cap (POPMUSIC, then the certify "
                    "rounds). Deterministic: a count, not seconds. None "
                    "for no work limit.")
    certify_work_limit: Optional[int] = Field(
        default=DESIGN_CERTIFY_WORK_LIMIT, ge=0, strict=True,
        description="Group visits the certify rounds may make, shared "
                    "across rounds as certify_node_limit is; the rounds stop "
                    "at whichever comes first and the design is returned "
                    "with the gap they certified. Deterministic. None for no "
                    "work limit.")
    popmusic_work_limit: Optional[int] = Field(
        default=DESIGN_POPMUSIC_WORK_LIMIT, ge=0, strict=True,
        description="Group visits POPMUSIC may make each time it runs, "
                    "shared across its subproblems as popmusic_node_limit "
                    "is; it stops at whichever comes first. Deterministic. "
                    "None for no work limit.")
    search_threads: Optional[int] = Field(
        default=None, ge=1, strict=True,
        description="Threads for the exact path's proof and certify rounds "
                    "(groups larger than pairs). None, the default, runs "
                    "the serial tree. An integer runs the tree as a queue "
                    "of tasks in rounds whose schedule is fixed before each "
                    "round starts, so the design, its bound and every count "
                    "are the same for 1 thread as for 8; only the time "
                    "changes. The rounds visit the tree in another order "
                    "than the serial tree, so node counts differ from the "
                    "default's, and the design can where two tie.")
    count_split: bool = Field(
        default=True, strict=True,
        description="Splits the exact path's proof (groups larger than "
                    "pairs) at its root by the number of groups: designs of "
                    "exactly the least count k, which hold only groups of "
                    "the sizes such a design can have, and designs of at "
                    "least k + 1, bounded first by the root LP's duals and "
                    "then by their own LP. The two sides hold every design, "
                    "so the design and its proof are those of the unsplit "
                    "proof. A gate on the root LP runs the split only where "
                    "it can pay (the root LP's optimum weights a group no "
                    "design of k groups holds, or its duals close the k + 1 "
                    "side) and leaves the proof unsplit elsewhere; the "
                    "arm's mip_reports entry names its decision. Set it "
                    "off to reproduce the unsplit proof's node counts; the "
                    "design is the same either way.")
    odd_set_cuts: bool = Field(
        default=True, strict=True,
        description="Tightens the stored exact path's root bound with "
                    "odd-set cuts: for a set S of an odd number of markets, "
                    "every design holds a group meeting S in an odd number "
                    "of markets. The cuts are formed once, by the first "
                    "stage that asks with an incumbent, over the groups "
                    "that incumbent cannot exclude; POPMUSIC, the proof and "
                    "the certificate then keep only the groups both the "
                    "root LP and the cut LP admit, and the proof and the "
                    "certificate budget their paths with the cut LP's "
                    "bound. Every design below the incumbent is kept, so "
                    "the proved design is the one the root LP alone "
                    "proves; the cuts change the work, not the answer. "
                    "Where no odd set separates (often at Q = 3) none are "
                    "formed. The arm's mip_reports entry carries "
                    "odd_set_status, odd_set_cuts and odd_set_bound. Set it "
                    "off to reproduce the root LP's filter alone. The "
                    "streamed path reads the root LP alone either way.")
    noise_stop_block: Optional[int] = Field(
        default=None, ge=1, strict=True,
        description="Stops the exact path's search (groups larger than "
                    "pairs) at the design cost's resolution, when set: the "
                    "periods per block of the estimation window left out in "
                    "turn to estimate it (7 for a week of daily data, 1 for "
                    "weekly data). The noise is the median jackknife "
                    "standard error of the cost difference between the "
                    "design and its closest two-market swaps; the proof and "
                    "the certify rounds then stop once the design is within "
                    "two of them of the optimum (a larger mip_abs_gap is "
                    "kept), a difference the window cannot resolve. "
                    "mip_reports carry noise_se and noise_gap. None (the "
                    "default) leaves the search exact. Pairs (max_supergeo_"
                    "size=1) have a closed form and no search.")
    recency_decay: float = Field(
        default=0.97, gt=0.0, le=1.0,
        description="Geometric recency-weight decay for objective='weighted' "
                    "(period t weight = recency_decay**(T0-1-t)).")
    frac_E: float = Field(
        default=0.7, gt=0.0, lt=1.0,
        description="Fraction of the pre-period a design is made on before "
                    "it is judged on the rest, the held-out weeks, which it "
                    "never read. They choose Q, give the MDE and the "
                    "time-based test their noise, and are what "
                    "exclude_pairs='cv' and compare_unstratified judge on. "
                    "The design returned is then made on every pre-period "
                    "week (refit_design). "
                    "The sign-flip test needs no blank window, since its "
                    "reference distribution comes from the coins, and the "
                    "ATT regression reads every pre-period. The split is "
                    "LEXSCM's and SPCD's, whose conformal intervals rest on "
                    "it; PANGEO reports none. A panel too short to leave two "
                    "periods on each side uses every period for both.")
    refit_design: bool = Field(
        default=True,
        description="Make the design returned on every pre-period week, at "
                    "the Q (and the pair floor and exclusion counts) the "
                    "held-out weeks chose. The design they judged is kept on "
                    "results.validation; results.power and the time-based "
                    "test read their noise from it, since the returned "
                    "design read every week. Costs one more solve when "
                    "anything is read from the held-out weeks (Q chosen "
                    "automatically, compute_power, a post period, ...). "
                    "False returns the judged design, made on the first "
                    "frac_E of the pre-period: set it, with att_trend=True, "
                    "to analyse an experiment designed by a version before "
                    "this option.")
    covariates: Optional[List[str]] = Field(
        default=None,
        description="Optional baseline (time-invariant) covariate columns to "
                    "balance across each supergeo pair, in addition to "
                    "pre-period parallelism. Each unit's covariate value is "
                    "its mean over the panel; the per-pair cost gains a "
                    "standardized SMD^2 imbalance term "
                    "sum_m w_m ((cbar_A - cbar_B)/s_m)^2, keeping the outer "
                    "selection a linear MILP.")
    covariate_weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="Per-covariate weight on the standardized SMD^2 imbalance "
                    "penalty (default 1.0 each). Larger up-weights balancing "
                    "that covariate relative to raw parallelism.")
    standardize_covariates: bool = Field(
        default=True,
        description="Standardize each covariate by its cross-unit std before "
                    "the SMD^2 imbalance (puts covariates on a common scale).")
    coordinates: Optional[List[str]] = Field(
        default=None, min_length=2, max_length=2,
        description="The latitude column and the longitude column, in that order and in degrees, each constant "
                    "within a unit. Each pair then reports centroid_distance_km, the straight-line distance "
                    "between its halves' centres (each the mean of its markets' points on the globe, weighted as "
                    "the half's outcome is), and metadata carries distance_scale_km and "
                    "mean_centroid_distance_km. The design is unchanged unless distance_weight is positive.")
    distance_weight: float = Field(
        default=0.0, ge=0.0, strict=True, allow_inf_nan=False,
        description="The weight of the distance term: a pair's cost gains distance_weight * (d / s_d)^2, d its "
                    "centroid_distance_km and s_d the root mean square distance of the panel's markets from their "
                    "own centre (distance_scale_km). That is the variance a shock linear across the map adds to "
                    "the gap between the halves, up to a constant, so the term prefers halves that share "
                    "regional shocks. It is on the scale of covariate_weights, in the cost's own units; a "
                    "starting point measured on simulated panels is 0.1 to 0.3 times the mean cost of a pair in "
                    "the design without the term (docs, 'Distance between the halves'). At 0 (default) the "
                    "distances are reported and the design is unchanged. "
                    "Near halves also share customers; separate_halves keeps bordering markets out of opposite "
                    "halves and holds beside the term. The term is the covariate penalty on three columns, so "
                    "designs with it are scored as designs with covariates are. Read only with coordinates.")
    compute_power: bool = Field(
        default=True,
        description="Attach a program- and arm-level MDE / power analysis to "
                    "the result (AR(1) serial-correlation-corrected DiD; the "
                    "program-level MDE is the headline metric).")
    power_target: float = Field(
        default=0.80, gt=0.0, lt=1.0,
        description="Target power the stored MDEs are computed at.")
    power_alpha: float = Field(
        default=0.05, gt=0.0, lt=1.0,
        description="Two-sided significance level for the MDE.")
    power_post_periods: List[int] = Field(
        default_factory=lambda: list(range(2, 13)),
        description="Post-period horizons (X) to evaluate the MDE at "
                    "(default 2..12).")
    power_budget: Optional[float] = Field(
        default=None, gt=0.0, allow_inf_nan=False,
        description="Planned total change in spend over the post periods, "
                    "across every treated market of the program (a cut for a "
                    "go-dark test, given as its size). With it, each MDE is "
                    "also stated as a minimum detectable incremental return "
                    "on ad spend, the budget spread over the treated markets "
                    "in proportion to weight_col (equally without it); "
                    "results.power.budget_for_iroas gives the budget for a "
                    "target return without it. Needs compute_power.")
    power_simulations: int = Field(
        default=0, ge=0,
        description="Coin patterns per held-out window for Trimmed Match's "
                    "power by simulation (e.g. 200); 0, the default, runs no "
                    "simulation. Trimmed Match's variance has no closed form, "
                    "so with a positive count each MDE point also gets "
                    "Trimmed Match's error, the minimum detectable effect of "
                    "its interval at level 1 - power_alpha at power_target, "
                    "and that interval's rejection rate with no effect "
                    "(MDEPoint.trimmed on the curves of results.power): "
                    "Trimmed Match is fitted to each pair's held-out residual "
                    "mean over every run of X periods, under every coin "
                    "pattern when there are no more than this many, else "
                    "this many drawn, with the trim settings trim_rate, "
                    "max_trim_rate and trim_rule. Costs windows times draws "
                    "fits per horizon and level where the pairs' spend "
                    "contrasts differ. Needs compute_power.")
    att_augment: bool = Field(
        default=True,
        description="Use the augmented DiD (free control-scale coefficient "
                    "delta_2, Li & Van den Bulte 2022) for the realized ATT; "
                    "False forces delta_2=1 (plain DiD).")
    att_trend: bool = Field(
        default=False,
        description="Add a linear time trend to the realized ATT's "
                    "counterfactual. Off by default: the augmented DiD of Li "
                    "and Van den Bulte (2022), eq. (2.4), has a constant and "
                    "the control average alone. A trend removes a steady "
                    "drift apart that the design and the control average "
                    "leave, and costs precision where there is none, more "
                    "the shorter the pre-period.")
    adjust_covariates: Optional[List[str]] = Field(
        default=None,
        description="Numeric time-varying columns the treatment cannot "
                    "move (realized weather). With post_col: slopes from "
                    "outcome ~ covariates | market + period on the "
                    "pre-period rows; each market's outcome loses the "
                    "slopes times its covariates' distance from the "
                    "all-market mean of the period, and every effect is "
                    "read on what is left "
                    "(results.effects.covariate_adjustment). One name or "
                    "several distinct ones. Needs post_col.")
    adjust_mean_regressor: bool = Field(
        default=True,
        description="With adjust_covariates: each covariate's all-market "
                    "mean is also a regressor of the augmented DiD, at "
                    "the cost of one pre-period degree of freedom each. "
                    "Needs adjust_covariates.")
    display_graphs: bool = Field(
        default=True,
        description="Plot treatment vs control aggregate trajectories per arm.")
    save: Union[bool, str] = Field(
        default=False, description="Save the plot (True or a filename base).")

    @field_validator("assignment_seed", mode="before")
    @classmethod
    def _seed_is_an_integer(cls, v):
        """The coins' seed: an integer (not a bool) from 0 to 2^63 - 1."""
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 0 <= int(v) < 2 ** 63:
            raise ValueError(f"assignment_seed must be an integer from 0 to 2^63 - 1, not {v!r}")
        return int(v)

    @field_validator("adjacency", mode="after")
    @classmethod
    def _adjacency_is_a_table_of_border_lengths(cls, v):
        """None, or a square, symmetric matrix of non-negative finite lengths keyed by market."""
        if v is not None:
            check_adjacency(v)
        return v

    @field_validator("launched_design", mode="before")
    @classmethod
    def _launched_design_is_a_table(cls, v):
        """None, or a table: the one given, or that of the results given."""
        if v is None:
            return None
        table = table_of(v)
        if table is None:
            raise ValueError("launched_design takes the design run's results or their design_table (a DataFrame), not "
                             f"{type(v).__name__}.")
        return table

    @model_validator(mode="after")
    def _launched_design_scope(self) -> "PANGEOConfig":
        """The launched design is read by the analysis, is a design (:func:`.launched.read_table`, which
        :func:`.launched.supergeos_of` reads it with), and its groups are of the size the options describe."""
        if self.launched_design is None:
            return self
        if self.post_col is None:
            raise ValueError("launched_design is read when the experiment is analysed: it needs post_col.")
        k = supergeos_of(self.launched_design)
        if k != self.supergeos_per_group:
            raise ValueError(f"launched_design's groups have {k} supergeos; pass supergeos_per_group={k}, as the "
                             "design run did.")
        return self

    @field_validator("max_stratum_size", mode="before")
    @classmethod
    def _stratum_size_holds_a_pair(cls, v):
        """None, or an integer (not a bool) of at least 2."""
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError(f"max_stratum_size must be an integer, not a bool ({v!r})")
        if not isinstance(v, (int, np.integer)) or int(v) < 2:
            raise ValueError(f"max_stratum_size must be an integer of at least 2 (a pair), not {v!r}")
        return int(v)

    @field_validator("adjust_covariates", mode="before")
    @classmethod
    def _adjust_covariates_are_distinct_columns(cls, v):
        """None, or one column name or several distinct ones, stored as a list."""
        if v is None:
            return None
        cols = [v] if isinstance(v, str) else v
        if (not isinstance(cols, (list, tuple)) or not cols or any(not isinstance(c, str) or not c for c in cols)
                or len(set(cols)) != len(cols)):
            raise ValueError(f"adjust_covariates must name one column or several distinct ones, not {v!r}")
        return list(cols)

    @model_validator(mode="after")
    def _three_supergeos_scope(self) -> "PANGEOConfig":
        """Groups of three take the options in :data:`_WITH_THREE`. Any other
        one set away from its default is refused by name, so an option added
        later is refused until it is built for them."""
        if self.supergeos_per_group == 2:
            return self
        if self.max_supergeo_size not in (1, 2):
            raise ValueError("supergeos_per_group=3 needs max_supergeo_size to be 1 or 2, the most markets a "
                             f"supergeo holds; got {self.max_supergeo_size!r}. The automatic choice is not built.")
        if self.objective not in ("trajectory", "weighted"):
            raise ValueError(f"supergeos_per_group=3 is not built with objective={self.objective!r}; it takes "
                             "'trajectory' and 'weighted'.")
        given = [n for n in type(self).model_fields if n in self.model_fields_set - _WITH_THREE
                 and not _is_default(type(self).model_fields[n], getattr(self, n))]
        if given:
            raise ValueError(f"supergeos_per_group=3 is not built with {', '.join(given)}.")
        return self

    @model_validator(mode="after")
    def _covariate_adjustment_settings(self) -> "PANGEOConfig":
        """The adjustment is made on the post period, to columns that are not the panel's own."""
        if self.adjust_covariates is None:
            if "adjust_mean_regressor" in self.model_fields_set:
                raise ValueError("adjust_mean_regressor needs adjust_covariates: the covariates whose all-market "
                                 "means it adds to the augmented DiD.")
            return self
        if self.post_col is None:
            raise ValueError("adjust_covariates needs post_col: the adjustment is made to the realized effect.")
        own = {self.outcome, self.unitid, self.time, self.arm, self.post_col}
        taken = [c for c in self.adjust_covariates if c in own]
        if taken:
            raise ValueError(f"adjust_covariates names {taken}, the panel's own outcome, market, period, arm or "
                             "post_col column.")
        return self

    @field_validator("strata", mode="after")
    @classmethod
    def _strata_are_distinct_columns(cls, v):
        """One column name or several distinct ones, stored as a list."""
        if v is None:
            return None
        cols = [v] if isinstance(v, str) else list(v)
        if not cols or any(not c for c in cols) or len(set(cols)) != len(cols):
            raise ValueError(f"strata must name one column or several distinct ones, not {v!r}")
        return cols

    @model_validator(mode="after")
    def _trimmed_match_settings(self) -> "PANGEOConfig":
        """Trimmed Match is computed on the post period, and its settings mean nothing without it or its power
        simulation."""
        if self.trimmed_match and self.post_col is None:
            raise ValueError("trimmed_match needs post_col: Trimmed Match is measured after the intervention.")
        given = {"trim_rate", "max_trim_rate", "trim_rule"} & self.model_fields_set
        if given and not self.trimmed_match and not self.power_simulations:
            raise ValueError(f"{', '.join(sorted(given))} need trimmed_match=True or power_simulations > 0.")
        if self.trim_rate is not None and self.trim_rate > self.max_trim_rate:
            raise ValueError(f"trim_rate {self.trim_rate} exceeds max_trim_rate {self.max_trim_rate}.")
        return self

    @field_validator("power_simulations", mode="before")
    @classmethod
    def _simulations_are_a_count(cls, v):
        """A number of draws, not a switch: True would otherwise be one draw."""
        if isinstance(v, bool):
            raise ValueError("power_simulations is a number of coin patterns (e.g. 200), not True or False.")
        return v

    @model_validator(mode="after")
    def _simulations_need_the_power_analysis(self) -> "PANGEOConfig":
        """The simulation adds Trimmed Match to the power analysis's points, and there are none without it."""
        if self.power_simulations and not self.compute_power:
            raise ValueError("power_simulations needs compute_power=True: it adds Trimmed Match to the power "
                             "analysis.")
        return self

    @model_validator(mode="after")
    def _power_budget_needs_the_power_analysis(self) -> "PANGEOConfig":
        """The budget states the power analysis's MDEs as returns on spend, and there are none without it."""
        if self.power_budget is not None and not self.compute_power:
            raise ValueError("power_budget needs compute_power=True: it states the power analysis's MDEs as returns "
                             "on spend.")
        return self

    @model_validator(mode="after")
    def _coordinates_are_two_columns(self) -> "PANGEOConfig":
        """A latitude and a longitude are two columns; the same one twice is a slip."""
        if self.coordinates is not None and self.coordinates[0] == self.coordinates[1]:
            raise ValueError("coordinates names two different columns, the latitude then the longitude.")
        return self

    @model_validator(mode="after")
    def _distance_weight_needs_coordinates(self) -> "PANGEOConfig":
        """The term is a function of the markets' positions; a weight set without them would be read by nothing."""
        if self.distance_weight != 0.0 and self.coordinates is None:
            raise ValueError("distance_weight is read only with coordinates; pass coordinates=[latitude column, "
                             "longitude column] or leave distance_weight at 0.")
        return self

    @model_validator(mode="after")
    def _spend_is_a_separate_input(self) -> "PANGEOConfig":
        """Spend is read beside the outcome: the design reads its pre-period rows, the ratio its increment."""
        if self.spend_col is not None and self.spend_col == self.outcome:
            raise ValueError("spend_col must name a column other than the outcome.")
        return self

    @model_validator(mode="after")
    def _spend_gap_needs_spend(self) -> "PANGEOConfig":
        """The halves' spends are read from ``spend_col``."""
        if self.max_pair_spend_gap is not None and self.spend_col is None:
            raise ValueError("max_pair_spend_gap needs spend_col: the spend each pair's halves are balanced on.")
        return self

    @model_validator(mode="after")
    def _budget_limits_scope(self) -> "PANGEOConfig":
        """The limits read each arm's cut from ``spend_col``, and act on the arm as one problem."""
        given = [n for n in ("budget_cap", "budget_floor", "max_cut_sd") if getattr(self, n) is not None]
        if not given:
            return self
        if self.spend_col is None:
            raise ValueError(f"{', '.join(given)} need spend_col: the spend a go-dark cuts.")
        if self.budget_cap is not None and self.budget_floor is not None and self.budget_floor > self.budget_cap:
            raise ValueError(f"budget_floor={self.budget_floor} is above budget_cap={self.budget_cap}.")
        for name, on in (("strata", self.strata is not None), ("exclude_pairs", self.exclude_pairs != 0)):
            if on:
                raise ValueError(f"{', '.join(given)} limit each arm's cut as one problem and are not built with "
                                 f"{name}.")
        return self

    @model_validator(mode="after")
    def _separate_halves_needs_a_map(self) -> "PANGEOConfig":
        """Which markets share a border is read from ``adjacency``."""
        if self.separate_halves and self.adjacency is None:
            raise ValueError("separate_halves needs adjacency: the border lengths between markets.")
        return self

    @model_validator(mode="after")
    def _separate_threshold_needs_the_setting(self) -> "PANGEOConfig":
        """The threshold names which entries ``separate_halves`` reads; without the setting nothing reads it."""
        if self.separate_threshold != 0.0 and not self.separate_halves:
            raise ValueError("separate_threshold is read only with separate_halves; set separate_halves=True or "
                             "leave the threshold at 0.")
        return self

    @model_validator(mode="after")
    def _pair_search_scope(self) -> "PANGEOConfig":
        """The pair-count search acts on the automatic size's sweep, with a floor on each whole arm."""
        if not self.q_pair_search:
            return self
        if self.max_supergeo_size is not None:
            raise ValueError(
                f"q_pair_search searches the pair count while the group size is chosen automatically; "
                f"max_supergeo_size={self.max_supergeo_size} names the size. Leave max_supergeo_size unset, or set "
                f"min_pairs for a floor at that size.")
        for name, on in (("strata", self.strata is not None),
                         ("max_stratum_size", self.max_stratum_size is not None)):
            if on:
                raise ValueError(f"q_pair_search raises a floor on each arm's pair count and is not built with "
                                 f"{name}, where a floor is met stratum by stratum.")
        return self

    @model_validator(mode="after")
    def _comparison_needs_strata(self) -> "PANGEOConfig":
        """The price of strata is a comparison with them, so it needs them."""
        if self.compare_unstratified and self.strata is None:
            raise ValueError("compare_unstratified=True needs strata: name the strata column(s).")
        return self

    @model_validator(mode="after")
    def _small_strata_needs_strata(self) -> "PANGEOConfig":
        """Merging small strata is a choice about strata, so it needs them."""
        if self.small_strata != "raise" and self.strata is None:
            raise ValueError("small_strata='merge' needs strata: name the strata column(s).")
        return self

    @field_validator("exclude_pairs", mode="before")
    @classmethod
    def _exclusion_is_a_count_or_cv(cls, v):
        """A non-negative integer (not a bool) or 'cv'."""
        if isinstance(v, str) and v == "cv":
            return v
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < 0:
            raise ValueError(f"exclude_pairs must be a non-negative integer or 'cv', not {v!r}")
        return int(v)

    @model_validator(mode="after")
    def _exclusion_scope(self) -> "PANGEOConfig":
        """Exclusion is built for the pairs path on whole arms."""
        given = {"exclusion_method", "max_excluded_share"} & self.model_fields_set
        if self.exclude_pairs == 0:
            if given:
                raise ValueError(f"{', '.join(sorted(given))} need exclude_pairs (a count or 'cv').")
            return self
        if self.max_supergeo_size != 1:
            raise ValueError("exclude_pairs drops pairs: it needs max_supergeo_size=1.")
        if self.mip_backend != "auto":
            raise ValueError("exclude_pairs needs mip_backend='auto' (the closed form or the blossom matcher).")
        for name, on in (("strata", self.strata is not None), ("separate_halves", self.separate_halves),
                         ("max_pair_spend_gap", self.max_pair_spend_gap is not None)):
            if on:
                raise ValueError(f"exclude_pairs is not built with {name}.")
        if self.exclude_pairs == "cv" and self.spend_col is None:
            raise ValueError("exclude_pairs='cv' needs spend_col: the count is chosen by the cost-adjusted RMSE, "
                             "which divides by the kept markets' held-out spend.")
        return self

    @model_validator(mode="after")
    def _fast_deprecated(self) -> "PANGEOConfig":
        """``fast`` is accepted for one release and no longer changes the design."""
        if self.fast is not None:
            warnings.warn(_FAST_DEPRECATED, DeprecationWarning, stacklevel=2)
        return self

    @field_validator("objective", mode="before")
    @classmethod
    def _one_name_per_objective(cls, v):
        """``"ss_res"`` is stored as ``"trajectory"``, its name since."""
        return option_name(v)

    @field_validator("supergeos_per_group", mode="before")
    @classmethod
    def _supergeos_are_a_count(cls, v):
        """True equals 1 and 2.0 equals 2, so the literal alone would read them."""
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) not in (2, 3):
            raise ValueError(f"supergeos_per_group must be 2 or 3, not {v!r}")
        return int(v)

    @model_validator(mode="after")
    def _supergeo_total_scope(self) -> "PANGEOConfig":
        """The paper's objective is designed at every Q (each half at most Q
        markets) and under the automatic Q sweep. The noise stop is refused:
        it estimates the cost's noise from blocks of periods, and a squared
        difference of totals is not a sum over periods."""
        if self.objective == "supergeo_total" and self.noise_stop_block is not None:
            raise ValueError("noise_stop_block needs a cost summed over "
                             "periods; objective='supergeo_total' is a "
                             "squared difference of totals.")
        return self
