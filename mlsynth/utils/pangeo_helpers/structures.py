"""Frozen dataclasses for the PANGEO design estimator.

PANGEO is a *prospective experimental design* method: from historical
(pre-treatment) sales it partitions each treatment arm's geos into
supergeo pairs whose treatment/control halves are maximally parallel over
the pre-period, so a later difference-in-differences / synthetic-control
analysis has clean parallel trends. The output is a **design**
(supergeo pairs + treatment/control assignment + achieved parallelism),
not a treatment effect.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ...config_models import DesignResult
from ...exceptions import MlsynthDataError


class PangeoNoDesignError(MlsynthDataError):
    """No design of an arm or stratum at the Q asked for keeps every pair's halves apart (``separate_halves``) or
    their spend within ``max_pair_spend_gap``, proved at zero gap. The automatic choice of Q skips such a Q, and
    raises this when every Q is one."""


class PangeoExcludedUnitWarning(UserWarning):
    """A market left out of the design (an odd arm's pairs on the exact path)."""


class PangeoFewPairsWarning(UserWarning):
    """Few effective pairs (``RandomizationInference.n_effective`` below ``effects.FEW_EFFECTIVE_PAIRS``): the
    leave-one-out t interval under-covered there in simulation; the inverted sign-flip interval did not."""


class PangeoStrataWarning(UserWarning):
    """Trimmed Match refused a stratum's pairs (fewer than two, no spend change, a trim rate past what they allow), so
    the national return built from the strata is not reported (``StrataEffects.unfit`` has the reason)."""


class PangeoHeuristicFallbackWarning(UserWarning):
    """No longer raised: an arm with more candidate groups than the exact path scores (``columns.MAX_COLUMNS``) is
    searched without storing them (:mod:`.streamed`), from the side-means start (``PangeoResults.start_designs``) or
    from automatic strata (``PangeoResults.automatic_strata``). Kept so that filters naming it still import."""


class PangeoInSampleNoiseWarning(UserWarning):
    """The noise behind a power analysis was measured on weeks the design read, so its minimum detectable effect is too
    small: the pairs carry no held-out residuals (``PangeoResults.held_out_designs`` are the ones that do)."""


class PangeoRemadeDesignWarning(UserWarning):
    """An analysis run (``post_col``) made the design again from the panel's pre-period rows and read the effect off it.
    That is the design the experiment ran only if nothing it reads has changed since the design run; ``launched_design``
    reads the launched one (:mod:`.launched`)."""


class PangeoCertifiedGapWarning(UserWarning):
    """An arm's design returned without a proof of optimality, with the gap its node budget certified (the exact
    path's ``certify_node_limit``; the arm's ``mip_reports`` entry has the design's bound and the gap)."""


@dataclass(frozen=True)
class SupergeoPair:
    """One supergeo pair within an arm.

    Attributes
    ----------
    treatment : list
        Unit names assigned to treatment in this pair.
    control : list
        Unit names assigned to control in this pair.
    gap_variance : float
        Pre-period level-removed gap variance between the two halves
        (lower = more parallel; the DiD pre-period residual SS).
    parallelism_r2 : float
        R^2 of the within-pair parallel-trends fit (1 = perfectly parallel):
        1 less ``gap_variance`` over the average movement of the group's
        supergeos, a movement being the sum of squares of a mean path about
        its own mean. The coin that picks the treated one does not change it.
    treatment_mean : np.ndarray
        Pre-period mean trajectory of the treatment half.
    control_mean : np.ndarray
        Pre-period mean trajectory of the control half.
    covariate_smd : dict
        ``{covariate_name: standardized mean difference}`` between the
        treatment and control halves (empty if no covariates were used).
    centroid_distance_km : float or None
        The straight-line distance in kilometres between the centres of the
        two halves, each centre the mean of its markets' points on the globe
        weighted as the half's outcome is (:mod:`.distance`). Between two
        markets it is the chord of the great circle, 0.4% short of the arc at
        2,000 km. ``None`` when the design was not given ``coordinates``.
    gap_level : float
        The pair's gap level :math:`\\delta`: its mean gap over the held-out
        blank window B, the pretest periods nearest the test (the whole
        pretest when the design held none out). The ATT does not
        read it; its regression fits its own level on every pretest period.
    holdout_resid : np.ndarray
        The residuals on the blank window B of the ATT's counterfactual model
        (plain or augmented difference-in-differences, with or without a
        trend: ``att_augment``, ``att_trend``) fitted on the estimation
        window E. B is excluded from the optimisation, so these residuals are
        an honest out-of-sample estimate of the parallel-trends noise: the
        variance behind the MDE. Empty on a design made on every week
        (``PangeoResults.arm_designs`` under ``refit_design``), which left no
        week out; ``PangeoResults.held_out_designs`` carry them.
    ratio_resid : np.ndarray
        The same window's residuals of plain difference-in-differences,
        ``gap[B] - mean(gap[E])``, whatever the ATT's model. The reported
        return on ad spend divides plain difference-in-differences contrasts
        (``effects._pair_did_contrasts``), so these are the noise behind the
        minimum detectable return (``MDEPoint.mde_iroas``). Equal to
        ``holdout_resid`` when the ATT is plain difference-in-differences
        without a trend. Empty where ``holdout_resid`` is.
    first_half_treated : bool
        The pair's coin: True when the half holding the pair's first unit (the
        lowest index in the panel) is the treated half. Drawn with probability
        one half, independently across pairs, from the design's
        ``assignment_seed`` (Chen et al. 2023, arXiv:2301.12044, section 3).
    stratum : Any
        The stratum the pair's markets share, when the design was given
        ``strata``: the label of the one column, or the tuple of labels from
        broad to fine of several. ``None`` for an unstratified design.
    controls : list of list or None
        For a group of three (``supergeos_per_group=3``), the markets of each
        of the two untreated supergeos, in the order of their first markets;
        ``control`` lists the same markets together. ``control_mean`` is then
        the mean of the two supergeos' mean paths, each supergeo counted once
        whatever its number of markets, and ``gap_variance`` the group's cost:
        its supergeos' three squared distances, summed and divided by four.
        ``None`` for a pair.
    treated_part : int or None
        For a group of three, which of its supergeos the draw treats, from 0
        to 2 in the order of their first markets, each with probability 1/3
        (:mod:`.one_of_three`). ``first_half_treated`` is then True when it is
        0. ``None`` for a pair.
    """

    treatment: List[Any]
    control: List[Any]
    gap_variance: float
    parallelism_r2: float
    treatment_mean: np.ndarray
    control_mean: np.ndarray
    covariate_smd: Dict[str, float] = field(default_factory=dict)
    centroid_distance_km: Optional[float] = None
    gap_level: float = 0.0
    holdout_resid: np.ndarray = field(default_factory=lambda: np.empty(0))
    ratio_resid: np.ndarray = field(default_factory=lambda: np.empty(0))
    first_half_treated: bool = True
    stratum: Any = None
    controls: Optional[List[List[Any]]] = None
    treated_part: Optional[int] = None

    @property
    def n_supergeos(self) -> int:
        """How many supergeos the draw chooses between: 2 in a pair, 3 in a group of three."""
        return 2 if self.controls is None else 1 + len(self.controls)


@dataclass(frozen=True)
class ArmDesign:
    """The supergeo-pair design for a single treatment arm.

    Attributes
    ----------
    arm : Any
        Arm label.
    pairs : list of SupergeoPair
        The chosen supergeo pairs partitioning the arm's units.
    n_units : int
        Number of geos eligible for the arm.
    total_gap_variance : float
        Sum of the pairs' gap variances -- the design objective value.
    mean_parallelism_r2 : float
        Mean of the pairs' ``parallelism_r2``.
    treatment_units : list
        All units assigned to treatment in the arm.
    control_units : list
        All units assigned to control in the arm.
    excluded_units : list
        Units left out of the design: with pairs on the exact path, the one
        market an odd arm leaves out so that the rest pair at the least cost
        (``pairs.solve_pairs``). Empty otherwise. With ``strata``, every
        stratum's, in stratum order.
    stratum_sizes : dict
        ``{stratum_label: number of the arm's geos in it}`` when the design
        was given ``strata``; empty otherwise. No pair crosses a stratum.
    excluded_pairs : int
        Pairs left out at design time by ``exclude_pairs`` (0 without it);
        their markets are in ``excluded_units``.
    exclusion_criterion : list of float
        With ``exclude_pairs`` and ``spend_col`` on a panel long enough to
        hold out, the cost-adjusted RMSE of the ratio estimator on the
        held-out window (``pairs.holdout_criterion``) by the number of
        pairs dropped, from 0 to the cap; ``exclude_pairs='cv'`` takes its
        least. Empty otherwise. A design made again on every week carries the
        curve of the design that was judged (``PangeoResults.validation``).
    estimand : str, optional
        With pairs excluded, what the estimate refers to: the included
        markets' return or effect, not the full arm's. None when no pair is
        excluded.
    """

    arm: Any
    pairs: List[SupergeoPair]
    n_units: int
    total_gap_variance: float
    mean_parallelism_r2: float
    treatment_units: List[Any]
    control_units: List[Any]
    excluded_units: List[Any] = field(default_factory=list)
    stratum_sizes: Dict[Any, int] = field(default_factory=dict)
    excluded_pairs: int = 0
    exclusion_criterion: List[float] = field(default_factory=list)
    estimand: Optional[str] = None


@dataclass(frozen=True)
class MipSolveReport:
    """How one arm's exact-cover MIP was solved.

    HiGHS stops a MIP at its tolerance and reports "optimal" there, so the
    design alone does not say how close to the optimum it is. The report
    carries what the solver proved: the gaps asked for, whether the solver
    could be given them, the status, whether the solve was repeated with
    presolve off, and the proven gap and dual bound.

    Attributes
    ----------
    backend : str
        ``"mlsynth"``, ``"highspy"`` or ``"cvxpy"``.
    solver_name : str or None
        The MIP solver that ran (mlsynth, HiGHS, SCIP, ...).
    status : str
        The final status: ``"optimal"`` or ``"optimal_inaccurate"`` from a
        MIP or a finished search, or ``"certified_gap"`` when the exact
        path's certify budget ended its rounds first and the design comes
        with the gap it certified (``search`` is then ``"certified"``). A
        design of groups of three (:mod:`.triplets`) also reads
        ``"certified_gap"`` when its work limit ended its search, and
        ``"no_bound"`` when no positive bound was reached, so nothing is
        known of its distance from the cheapest. Other statuses raise.
    presolve_retry : bool
        True when the first solve was not optimal and was repeated once with
        presolve off.
    requested_rel_gap, requested_abs_gap : float
        The relative and absolute gaps the solver was asked to close.
    gap_enforced : bool
        False when the solver cannot be given the gaps through cvxpy
        (GLPK_MI, CBC); the design is then optimal only to that solver's own
        tolerance.
    proven_gap : float or None
        The relative gap between the design's cost and the solver's dual
        bound at the end, when the solver reports it.
    dual_bound : float or None
        The solver's lower bound on the optimum, when reported.
    objective_value : float
        The design's total cost.
    node_count : float or None
        Branch-and-bound nodes, when reported.
    solve_seconds : float
        Wall time of the solve, the retry included; with groups left out by
        the root bound, the total over the MIPs solved.
    columns_scored : int or None
        Candidate groups scored, every group of 2 to 2Q units, when the root
        bound left groups out of the MIP (:mod:`.columns`); None otherwise.
    columns_solved : int or None
        Candidate groups in the last MIP: those whose reduced cost the
        Lagrangian bound could not rule out, and a fixed design's groups.
    lagrangian_bound : float or None
        The root LP's Lagrangian bound, a lower bound on the optimum.
    search : str or None
        The exact-cover search before the MIP (:mod:`.cover`): ``"proved"``
        when it proved the design optimal and no MIP ran (``backend`` is then
        ``"search"``, ``proven_gap`` its certified gap and ``dual_bound`` a
        rigorous lower bound on the optimum), ``"node_limit"`` when its node
        cap stopped it and the MIP took over, ``"certified"`` when the proof's
        cap and then the certify budget stopped it and the design is returned
        with its certified gap (``proven_gap``, ``dual_bound``; no MIP ran),
        or ``"off"``; None when the design did not
        come from :mod:`.columns`.
    search_nodes : int or None
        Groups the search placed.
    search_work : int or None
        Group visits of the search's volume-tree stages (the proof, POPMUSIC
        and the certificate, :func:`.vtree.search`), the count their work
        limits cap; None when no such stage ran.
    noise_se : float or None
        With the noise stop (``noise_stop_block``), the design cost's resolution: the median jackknife standard error
        of the cost difference to the design's closest neighbours (:mod:`.noise`); NaN when the design has no
        neighbour. None without the stop, or when no search ran.
    noise_gap : float or None
        With the noise stop, the absolute gap the search closed: two noises, or ``requested_abs_gap`` when larger.
    count_split : str or None
        The group-count split at the proof's root (``count_split``, :func:`.columns._count_plan`): ``"both"`` when
        the proof searched designs of exactly k groups and of at least k + 1 apart, ``"k_side"`` when only the
        first could beat the cutoff, ``"no_effect"`` or ``"no_gain"`` when the gate left the proof unsplit, and
        ``"off"`` when the option was off or no proof ran; None when the design did not come from :mod:`.columns`.
    band_proof : str or None
        The proof past the streamed path's column cap (:mod:`.bands`): ``"proved"`` when the designs with a group
        above the cutoff were searched to the target's threshold, ``"node_limit"`` when the nodes or group visits
        ran out first, ``"no_room"`` when the stored groups a case needs fill the cap, ``"not_collected"`` when
        groups past the stage's reach were not collected (no set join for the arm, or more of them at every
        threshold tried than a walk holds), and ``"off"`` when the stage did not run (the cap did not bind,
        or the survivors were not searched to the end); None when the design did not come from the streamed path.
    band_cases : int or None
        The cases that proof searched to their end; None as for ``band_proof``.
    band_groups : int or None
        The groups it collected past the cutoff; None as for ``band_proof``.
    band_walks : int or None
        The walks of the set join that collected them: one where the groups up to the target's threshold fit a
        walk, more where they are collected a walk at a time; None as for ``band_proof``.
    odd_set_status : str or None
        The odd-set cuts on the root bound (``odd_set_cuts``, :mod:`.oddset`): ``"off"`` when the option was off,
        ``"not_run"`` when no stage asked for them, ``"none"`` when no odd set separates the root LP's optimum,
        ``"raised"`` when the cuts raised the bound, ``"no_gain"`` when they did not, and ``"lp_failed"`` when the
        first master LP failed; None when the design did not come from :mod:`.columns` or came from its streamed path.
    odd_set_cuts : int or None
        Odd-set cuts in the last master LP, when they were formed.
    odd_set_bound : float or None
        The cut LP's Lagrangian bound over the groups its incumbent cannot exclude, a lower bound on every design
        below that incumbent, when the cuts were formed (``lagrangian_bound`` stays the root LP's).
    """

    backend: str
    solver_name: Optional[str]
    status: str
    presolve_retry: bool
    requested_rel_gap: float
    requested_abs_gap: float
    gap_enforced: bool
    proven_gap: Optional[float]
    dual_bound: Optional[float]
    objective_value: float
    node_count: Optional[float]
    solve_seconds: float
    columns_scored: Optional[int] = None
    columns_solved: Optional[int] = None
    lagrangian_bound: Optional[float] = None
    search: Optional[str] = None
    search_nodes: Optional[int] = None
    search_work: Optional[int] = None
    noise_se: Optional[float] = None
    noise_gap: Optional[float] = None
    count_split: Optional[str] = None
    band_proof: Optional[str] = None
    band_cases: Optional[int] = None
    band_groups: Optional[int] = None
    band_walks: Optional[int] = None
    odd_set_status: Optional[str] = None
    odd_set_cuts: Optional[int] = None
    odd_set_bound: Optional[float] = None

    @classmethod
    def from_diagnostics(cls, d: Dict[str, Any]) -> "MipSolveReport":
        """From :func:`.mip.solve_partition`'s diagnostics."""
        return cls(
            backend=d["backend"], solver_name=d.get("solver_name"),
            status=d["status"], presolve_retry=bool(d["presolve_retry"]),
            requested_rel_gap=float(d["mip_rel_gap_requested"]),
            requested_abs_gap=float(d["mip_abs_gap_requested"]),
            gap_enforced=bool(d["gap_enforced"]), proven_gap=d.get("mip_gap"),
            dual_bound=d.get("dual_bound"),
            objective_value=float(d["objective_value"]),
            node_count=d.get("node_count"),
            solve_seconds=float(d["solve_seconds"]),
            columns_scored=d.get("columns_scored"),
            columns_solved=d.get("columns_solved"),
            lagrangian_bound=d.get("lagrangian_bound"),
            search=d.get("search"),
            search_nodes=d.get("search_nodes"),
            search_work=d.get("search_work"),
            noise_se=d.get("noise_se"),
            noise_gap=d.get("noise_gap"),
            count_split=d.get("count_split"),
            band_proof=d.get("band_proof"),
            band_cases=d.get("band_cases"),
            band_groups=d.get("band_groups"),
            band_walks=d.get("band_walks"),
            odd_set_status=d.get("odd_set_status"),
            odd_set_cuts=d.get("odd_set_cuts"),
            odd_set_bound=d.get("odd_set_bound"),
        )


@dataclass(frozen=True)
class AutomaticStrataReport:
    """How an arm, or an imposed stratum, too large for the exact path was designed on automatic strata.

    Attributes
    ----------
    sizes : list of int
        The strata's sizes, before the re-solves.
    within_ss : float
        Their within-stratum sum of squares W on the rows the cost uses.
    stability : float or None
        For k-means strata, the share of pairs of markets on which the strata
        fitted on the first and second halves of the estimation window agree
        (both together or both apart): 1 when the two halves give the same
        strata. None for LP-guided strata, whose halves would each need a root
        LP of their own.
    passes : int
        Passes of exact re-solves over pairs of strata.
    moves : int
        Unions whose exact design replaced the two strata's.
    cost_start : float
        The design's in-sample cost with each stratum designed exactly.
    cost_after_pairs : float
        Its cost after the re-solves of pairs of strata.
    neighbourhood_sweeps, neighbourhood_moves : int
        Sweeps of exact re-solves over neighbourhoods across the strata, and
        the neighbourhoods whose new design was kept.
    cost : float
        The design's in-sample cost after every re-solve, never above
        ``cost_after_pairs`` or ``cost_start``. The design carries no
        certificate.
    method : str
        ``"kmeans"``: balanced k-means on the rows the cost uses.
        ``"lp_affinity"``: the strata keep together the markets the root LP
        groups together (Kernighan-Lin passes on the LP affinity from the
        k-means strata), past the column limit when the streamed search runs.
    affinity_kept : float or None
        For LP-guided strata, the share of the LP affinity inside the strata,
        in [0, 1]; None for k-means strata.
    """

    sizes: List[int]
    within_ss: float
    stability: Optional[float]
    passes: int
    moves: int
    cost_start: float
    cost: float
    cost_after_pairs: float = float("nan")
    neighbourhood_sweeps: int = 0
    neighbourhood_moves: int = 0
    method: str = "kmeans"
    affinity_kept: Optional[float] = None


@dataclass(frozen=True)
class SideMeansStartReport:
    """How the streamed search's first design for an arm past ``columns.MAX_COLUMNS`` was found by the side-means
    start (:mod:`.side_means`): the exact nearest neighbours of every set of 1 to Q markets by the distance between
    their mean rows, the unions as candidate groups, and a search over those groups at the root LP's duals; where its
    windows hold a design only once widened, POPMUSIC's passes over clusters of at most half the arm on that design;
    where they hold none, a capped search over every candidate group and POPMUSIC on its design.

    Attributes
    ----------
    sets : int
        The sets of 1 to Q markets searched.
    coordinates : int
        The principal coordinates the distances were taken in, the numerical rank of the arm's rows.
    neighbours : int
        The nearest sets listed for each set and each size.
    groups : int
        The candidate groups scored: the distinct unions of a set with a set on its lists.
    design_found : bool
        Whether a search over the candidate groups found a design. When none did, the arm started from the
        automatic strata (``PangeoResults.automatic_strata``).
    found_by : str or None
        ``"start_design"`` when the windows of :func:`.cover.start_design` held the design (POPMUSIC's passes over
        clusters of at most half the arm then lowered it where ``widened`` is above 0); ``"capped_search"`` when
        they held none and the search over every candidate group, capped at ``cover.START_NODE_LIMIT`` nodes, found
        it (then POPMUSIC lowered it); None without a design.
    cost : float or None
        The start's in-sample cost, the sum of its groups' costs; None without a design. The streamed search that
        starts from it is never worse.
    seconds : float
        The start's time, from the set table to the design.
    search_nodes : int
        The nodes of the searches over the candidate groups, POPMUSIC's excluded.
    popmusic_start : float or None
        The cost of the design POPMUSIC started from, the capped search's or the widened windows'; None where
        POPMUSIC did not run.
    popmusic_nodes : int
        The nodes POPMUSIC placed (0 where it did not run).
    widened : int
        The times :func:`.cover.start_design` grew its window: 0 where the first window, the groups of least
        reduced cost, held the design. Above 0 the design came from a wider window.
    """

    sets: int
    coordinates: int
    neighbours: int
    groups: int
    design_found: bool
    cost: Optional[float]
    seconds: float
    search_nodes: int = 0
    found_by: Optional[str] = None
    popmusic_start: Optional[float] = None
    popmusic_nodes: int = 0
    widened: int = 0


@dataclass(frozen=True)
class StrataPriceReport:
    """One arm's stratified design beside its design across all markets, from ``compare_unstratified=True``.

    Costs are the total gap variance of the design's pairs (the sum over pairs of the level-removed squared gap
    between the halves' mean paths) on the estimation window (``*_cost``) and on the held-out window
    (``*_holdout_cost``; the whole pre-period when the panel is too short to hold out).

    Attributes
    ----------
    q : int
        The supergeo size both designs used.
    stratified_cost, unstratified_cost : float
        In-sample cost of the design with strata and of the one without.
    stratified_holdout_cost, unstratified_holdout_cost : float
        The same on the held-out window.
    stratified_pairs, unstratified_pairs : int
        The designs' pair counts.
    stratified_mde_pct, unstratified_mde_pct : float or None
        Mean program minimum detectable effect (% of baseline) of each design
        when power is computed, None otherwise.
    unstratified_gap : float or None
        The gap the unstratified design's exact search certified (0 when it
        proved its optimum), None when it has no certificate.
    """

    q: int
    stratified_cost: float
    unstratified_cost: float
    stratified_holdout_cost: float
    unstratified_holdout_cost: float
    stratified_pairs: int
    unstratified_pairs: int
    stratified_mde_pct: Optional[float]
    unstratified_mde_pct: Optional[float]
    unstratified_gap: Optional[float]


@dataclass(frozen=True)
class BorderShareReport:
    """How much of one arm's shared border separates a treated market from a control market, from ``adjacency``.

    The measure covers every border between two of the arm's designed markets, weighted by its length (the
    ``adjacency`` entry). Borders to a market outside the design (an excluded market, another arm's, one outside the
    panel) are not in it. Each border falls in one of three parts: between the two halves of one pair, which puts a
    treated market beside a control market whatever the pair's coin; inside one half, which never does; and between
    two pairs, which does with probability 1/2, since the pairs' coins are independent.

    Attributes
    ----------
    expected : float
        The share over the coins, ``across_halves + between_pairs / 2``. Independent fair coins per market would
        give 1/2 on any map, so a share above 1/2 means the design's pairs put more of the border between treatment
        and control than unit-level randomization would.
    realized : float
        The share under the coins drawn (``assignment_seed``).
    across_halves, within_halves, between_pairs : float
        The three parts' shares of the border; they add up to 1.
    total_border : float
        The summed length of the borders measured.
    n_borders : int
        How many borders of positive length were measured. When it is 0 the shares are NaN.
    """

    expected: float
    realized: float
    across_halves: float
    within_halves: float
    between_pairs: float
    total_border: float
    n_borders: int


def _share(part: float, whole: float) -> float:
    """``part / whole``, NaN when nothing is spent."""
    return part / whole if whole > 0.0 else float("nan")


@dataclass(frozen=True)
class SpendBalanceReport:
    """How the treated halves' spend varies with the coins, for one arm or for the program, from ``spend_col``.

    Each designed market's spend is summed over the pre-period rows (the design window). Pair k's halves spend
    ``S_k+`` and ``S_k-``, and its fair coin treats one of them, so the treated halves' spend is
    ``B0 + sum_k A_k g_k / 2`` with ``B0 = sum_k (S_k+ + S_k-) / 2``, ``g_k = S_k+ - S_k-`` and ``A_k = +-1``
    independent. Over the coins its mean is ``B0``, half of ``total``. A go-dark test cuts each treated market's whole
    spend, so the cut is the treated spend and moves with the coins by as much as this report says. A heavy-up that
    raises every treated market's spend by one proportion ``r`` spends a fixed budget ``B`` at ``r = B / treated``, so
    its ``r`` moves with the coins the same way.

    A design of groups of three (``supergeos_per_group=3``) treats one supergeo in three: the mean is a third of
    ``total``, ``least`` and ``most`` take each group's lightest and heaviest supergeo, ``sd`` is
    ``sqrt(sum over groups of the three squared differences) / 3``, and ``largest_gap`` is the largest group's
    heaviest less lightest supergeo over the group's spend.

    Attributes
    ----------
    total : float
        The designed markets' spend over the design window. A market in no pair is not in it.
    treated : float
        The treated halves' spend under the coins drawn (``assignment_seed``).
    least, most : float
        The treated spend's range over every assignment: ``sum_k min(S_k+, S_k-)`` and ``sum_k max(S_k+, S_k-)``.
    sd : float
        The treated spend's standard deviation over the coins, ``sqrt(sum_k g_k^2) / 2``.
    largest_gap : float
        The largest pair's ``|g_k| / (S_k+ + S_k-)``, 0 for a pair with no spend in either half.
    n_pairs : int
        The pairs measured.
    periods : int
        The design-window periods each market's spend is summed over.
    share, share_least, share_most, share_sd : float
        ``treated``, ``least``, ``most`` and ``sd`` as shares of ``total`` (NaN when ``total`` is 0).
    """

    total: float
    treated: float
    least: float
    most: float
    sd: float
    largest_gap: float
    n_pairs: int
    periods: int

    @property
    def share(self) -> float:
        return _share(self.treated, self.total)

    @property
    def share_least(self) -> float:
        return _share(self.least, self.total)

    @property
    def share_most(self) -> float:
        return _share(self.most, self.total)

    @property
    def share_sd(self) -> float:
        return _share(self.sd, self.total)


@dataclass(frozen=True)
class SpendBalance:
    """The spend balance of the whole program and of each arm (:class:`SpendBalanceReport`).

    The arms' coins are independent, so the program's treated spend adds the arms': its range is the sum of theirs
    and its variance the sum of their variances.
    """

    program: SpendBalanceReport
    arms: Dict[Any, SpendBalanceReport] = field(default_factory=dict)


@dataclass(frozen=True)
class HeldOutParallelism:
    """How parallel one arm's groups are on weeks they were chosen to match on and on weeks they were not
    (:mod:`.held_out_parallelism`).

    Each number is 1 less the groups' gap variance over their average movement, both summed over the groups, on
    windows of ``weeks`` periods: 1 for groups whose sides run parallel, 0 when the gaps move as much as the sides do,
    and negative when they move more.

    Attributes
    ----------
    r2_read : float
        Over every run of ``weeks`` consecutive periods among those the design read. ``nan`` when it read fewer.
    r2_held_out : float
        On the ``weeks`` periods it did not read. The drop from ``r2_read`` is how much of the match was the choice of
        groups fitting those periods.
    r2_random : float
        On the same held-out periods, the average for groups of the same sizes with their markets drawn at random from
        the arm. What ``r2_held_out`` has above it is what the matching achieved.
    gap_left : float
        On the same held-out periods, the groups' gap variance over the random groups': 0 for groups whose sides run
        parallel, 1 for a design no better than chance.
    weeks : int
        The held-out periods.

    Every number is ``nan`` for one held-out period or for markets that do not move.
    """

    r2_read: float
    r2_held_out: float
    r2_random: float
    gap_left: float
    weeks: int


@dataclass(frozen=True)
class LevelSeries:
    """One level's series, the program's or an arm's (:mod:`.series`).

    Attributes
    ----------
    level : str
        ``"program"`` or the arm's label as text.
    treated : np.ndarray
        The treated aggregate: the pairs' treated paths averaged under ``pair_weights``.
    control : np.ndarray
        The control aggregate: the pairs' control paths averaged under the same weights.
    counterfactual : np.ndarray
        The augmented-DiD prediction of ``treated`` from ``control``, fitted on the pre-period
        (:func:`.effects.adid_counterfactual`).
    pair_weights : np.ndarray
        Each pair's share of the level, summing to one, in the order of the level's pairs (an arm's
        ``ArmDesign.pairs``; arm after arm for the program). A pair's share is its markets' total ``weight_col``
        value, both halves, or its market count without ``weight_col``. It is fixed before the pair's coin.
    """

    level: str
    treated: np.ndarray
    control: np.ndarray
    counterfactual: np.ndarray
    pair_weights: np.ndarray

    @property
    def gap(self) -> np.ndarray:
        """``treated`` less ``counterfactual``: the fit's residual before the experiment, the per-period effect
        in it."""
        return self.treated - self.counterfactual


@dataclass(frozen=True)
class PangeoSeries:
    """The series a design is read on, at every level (:mod:`.series`).

    A design-only fit covers the pre-period, where ``counterfactual`` is the in-sample fit. A fit with post rows
    covers the pre-period and then the post-period, and its series are the ones the effects are computed on.

    Attributes
    ----------
    program : LevelSeries
        Every arm's pairs pooled.
    arms : dict
        ``{arm_label: LevelSeries}``, in the order of ``PangeoResults.arm_designs``.
    time_labels : np.ndarray
        The label of every period the series cover, in order.
    n_pre : int
        The pre-periods, which the series start with and the counterfactual is fitted on.
    """

    program: LevelSeries
    arms: Dict[Any, LevelSeries]
    time_labels: np.ndarray
    n_pre: int

    @property
    def n_post(self) -> int:
        """The post-periods the series end with: 0 for a design-only fit."""
        return int(self.program.treated.size - self.n_pre)

    def to_frame(self) -> pd.DataFrame:
        """The series as a table, one row a level and period, the program first.

        Columns: ``level``; ``time``, the period's label; ``period``, its position from 0; ``post``, 1 in the
        post-period; ``treated``, ``control``, ``counterfactual`` and ``gap``."""
        periods = np.arange(self.program.treated.size)
        return pd.concat([pd.DataFrame({
            "level": s.level, "time": self.time_labels, "period": periods, "post": (periods >= self.n_pre).astype(int),
            "treated": s.treated, "control": s.control, "counterfactual": s.counterfactual, "gap": s.gap,
        }) for s in (self.program, *self.arms.values())], ignore_index=True)


@dataclass(frozen=True)
class ValidationDesign:
    """The design the held-out weeks judged, kept when the returned design was made again on every pre-period week
    (:mod:`.refit`).

    It is not the design to run: the markets to treat are ``PangeoResults.assignment``. It is here because its noise was
    measured on weeks it did not read, which the returned design has none of. ``PangeoResults.power`` is its power
    analysis, and the time-based test after the experiment takes its standard error from it.

    Attributes
    ----------
    arm_designs : dict
        ``{arm_label: ArmDesign}``, made on the first ``n_estimation`` weeks. Each pair's ``holdout_resid`` and
        ``ratio_resid`` are its residuals on the ``n_holdout`` weeks after them.
    max_supergeo_size : int
        Its Q, which is the returned design's.
    n_estimation, n_holdout : int
        The weeks it was made on and the weeks it was judged on.
    mip_reports : dict
        ``{arm_label: MipSolveReport}`` of its solves, as ``PangeoResults.mip_reports`` holds the returned design's.
    """

    arm_designs: Dict[Any, ArmDesign]
    max_supergeo_size: int
    n_estimation: int
    n_holdout: int
    mip_reports: Dict[Any, MipSolveReport] = field(default_factory=dict)


@dataclass(frozen=True)
class BudgetLimitsReport:
    """One arm's go-dark budget limits and how its design meets them (``budget_cap``, ``budget_floor``,
    ``max_cut_sd``; :mod:`.budget`).

    The arm is designed without the limits first. A design that meets them is optimal with them and is kept
    (``binding`` empty, ``cost`` equal to ``cost_unconstrained``); otherwise the arm is re-designed through the
    exact-cover program with one row per limit, and ``binding`` names the limits that design broke.

    Attributes
    ----------
    budget_cap, budget_floor, max_cut_sd : float or None
        The limits, in ``spend_col`` summed over the design window; None when not set.
    most, least, sd : float
        The returned design's cut over the assignments: its largest, its smallest and its standard deviation
        (:class:`SpendBalanceReport`'s ``most``, ``least`` and ``sd``).
    binding : tuple of str
        The limits the design without them broke, by name. Empty when it met them all.
    cost, cost_unconstrained : float
        The design cost of the returned design and of the design without the limits; their difference is the
        price of the limits in the design's objective.
    """

    budget_cap: Optional[float]
    budget_floor: Optional[float]
    max_cut_sd: Optional[float]
    most: float
    least: float
    sd: float
    binding: Tuple[str, ...]
    cost: float
    cost_unconstrained: float


# --------------------------------------------------------------------------
# Trimmed Match (Chen and Au 2022) on a level's pairs: trimmed_match.py
# --------------------------------------------------------------------------

class TrimCandidate(BaseModel):
    """One trim rate on the grid the trim rate is chosen from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trim_rate: float = Field(..., description="The trim rate lambda of eq. (5.1).")
    trimmed_per_side: int = Field(
        ..., description="Pairs trimmed from each end of the ordered residuals, "
                         "m = ceil(n lambda).")
    estimate: float = Field(..., description="The Trimmed Match estimate at this trim rate, eq. (5.4).")
    ci_lower: float = Field(..., description="Lower end of the interval (5.7) at the reporting level.")
    ci_upper: float = Field(..., description="Upper end of the interval (5.7) at the reporting level.")
    selection_width: Optional[float] = Field(
        default=None,
        description="Width of the 50% interval (5.7), which section 6 minimises "
                    "to choose the trim rate. None under rule='reference' and for "
                    "a fixed trim rate.")
    std_error: Optional[float] = Field(
        default=None,
        description="The reference implementation's standard error, which its "
                    "trim-rate rule minimises. Set under rule='reference' only.")


class TrimmedMatchFit(BaseModel):
    """Trimmed Match on the pair differences (Chen and Au 2022)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimate: float = Field(..., description="The iROAS estimate, eq. (5.4).")
    ci_lower: float = Field(..., description="Lower end of the confidence interval; -inf when unbounded.")
    ci_upper: float = Field(..., description="Upper end of the confidence interval; +inf when unbounded.")
    level: float = Field(..., description="Confidence level of the interval.")
    critical_value: float = Field(
        ..., description="Threshold c on |T| in (5.7): a Student t quantile "
                         "under rule='paper', a normal quantile under 'reference'.")
    rule: Literal["paper", "reference"] = Field(..., description="Which trim-rate and interval rules were applied.")
    trim_rate: float = Field(..., description="The trim rate used.")
    trimmed_per_side: int = Field(..., description="Pairs trimmed from each end, m.")
    max_trim_rate: float = Field(..., description="Largest trim rate the data-driven choice considered.")
    data_driven: bool = Field(..., description="True when the trim rate was chosen from the data.")
    std_error: Optional[float] = Field(
        default=None, description="The reference implementation's standard error (rule='reference' only).")
    n_pairs: int = Field(..., description="Number of matched pairs.")
    candidates: List[TrimCandidate] = Field(
        ..., description="Every trim rate considered, in increasing order; one "
                         "entry for a fixed trim rate.")
    epsilons: List[float] = Field(
        ..., description="Residuals eps_i = Y_i - estimate * X_i, eq. (3.2), in pair order.")
    trimmed_pairs: List[int] = Field(
        ..., description="Positions of the pairs with the m smallest and m "
                         "largest residuals at the estimate.")
    wilcoxon_p: Optional[float] = Field(
        default=None,
        description="Wilcoxon signed-rank p-value for symmetry of the residuals "
                    "about zero, section 8's check of Assumption 1. Approximate, "
                    "since the residuals use the estimated iROAS. None when every "
                    "residual is zero.")


@dataclass(frozen=True)
class TrimmedMatchBatch:
    """Trimmed Match on many draws of the responses, with one spend difference.

    Returned by :func:`~.trimmed_match.fit_trimmed_match_batch`. Entry r of
    each array is :func:`~.trimmed_match.fit_trimmed_match` on draw r, with
    every pair's spend difference ``spend_difference``: the same estimate,
    interval, critical value, trim rate, trim and standard error. The arrays
    are read-only.

    Attributes
    ----------
    estimate : np.ndarray
        The iROAS estimate of each draw, eq. (5.4).
    ci_lower, ci_upper : np.ndarray
        Each draw's interval (5.7) at ``level``.
    critical_value : np.ndarray
        Each draw's threshold c on |T|, which under rule="paper" depends on
        the trim chosen.
    trim_rate : np.ndarray
        Each draw's trim rate: chosen from the data, or the fixed one.
    trimmed_per_side : np.ndarray
        Pairs trimmed from each end in each draw, m (integers).
    std_error : np.ndarray or None
        The reference implementation's standard error of each draw;
        None under rule="paper".
    level, rule, max_trim_rate, data_driven
        The fit's settings, as on :class:`TrimmedMatchFit`.
    n_pairs : int
        Pairs per draw.
    spend_difference : float
        The spend difference every pair of every draw shares.
    """

    estimate: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    critical_value: np.ndarray
    trim_rate: np.ndarray
    trimmed_per_side: np.ndarray
    std_error: Optional[np.ndarray]
    level: float
    rule: Literal["paper", "reference"]
    max_trim_rate: float
    data_driven: bool
    n_pairs: int
    spend_difference: float


class PangeoResults(DesignResult):
    """Top-level container returned by :meth:`mlsynth.PANGEO.fit`.

    A :class:`~mlsynth.config_models.DesignResult` (the experimental-design
    family): it chooses the treatment/control assignment *before* any
    intervention, and -- once post-period outcomes exist -- resolves to an
    :class:`~mlsynth.config_models.EffectResult` via :attr:`report`.

    Inherited design fields
    -----------------------
    report : EffectResult or None
        The realized effect report (program-level Augmented-DiD ATT mapped to
        the standard effect surface); ``None`` for a design-only fit.
    assignment : dict
        Flat ``{unit_name: "treatment"|"control"}`` map across all arms.
    selected_units : list
        Units assigned to treatment (the design's chosen treated set).
    power : PangeoPower or None
        Program- and arm-level MDE / power analysis, of ``validation`` when
        there is one.
    metadata : dict
        Free-form design diagnostics (solver, q_sweep, solver_diagnostics, ...).

    PANGEO-specific fields
    ----------------------
    arm_designs : dict
        ``{arm_label: ArmDesign}`` -- the supergeo-pair design per arm.
    max_supergeo_size : int
        The Q used (max size of either supergeo within a pair).
    supergeos_per_group : int
        2 when each group is a pair with one half treated, 3 when it holds
        three supergeos with one treated (``supergeos_per_group`` of the
        configuration).
    time_labels : np.ndarray
        Pre-period time labels the design was built on.
    effects : PangeoEffects or None
        The rich realized-ATT object (per-pair, per-arm, program, plus the
        design-based randomization inference) when post-period data is given.
    assignment_seed : int or None
        The seed of the coins that labelled each pair's halves treatment and
        control. ``None`` for a design read from ``launched_design``, whose
        coins had been tossed.
    design_source : str
        ``"solved"`` when the fit made the design from the pre-period rows,
        ``"launched"`` when it read the one passed as ``launched_design``.
    excluded_units : list
        Every arm's ``ArmDesign.excluded_units``, in arm order: the markets in
        no pair, absent from ``assignment``.
    mip_reports : dict
        ``{arm_label: MipSolveReport}`` for every arm designed by the
        exact-cover MIP; empty when no arm was (the fast path, the pairs
        path). An arm designed stratum by stratum has no entry here.
    stratum_reports : dict
        ``{arm_label: {stratum_label: MipSolveReport}}`` for the strata of a
        stratified arm designed by the exact-cover MIP. Every stratum proved
        makes the arm's design the optimum among the designs whose pairs stay
        inside the strata, since the cost is a sum over pairs and the strata
        share no market.
    merged_strata : dict
        ``{arm_label: {merged_label: [stratum_label, ...]}}`` under
        ``small_strata="merge"``: each stratum made by merging a stratum too
        small to hold a pair into its least costly relative, labelled by the
        tuple of the strata it took in. The arm is designed on the merged
        strata, so ``ArmDesign.stratum_sizes`` and each pair's ``stratum``
        carry the merged labels.
    automatic_strata : dict
        ``{arm_label or (arm_label, stratum_label): AutomaticStrataReport}``
        for every arm or imposed stratum designed on automatic strata (past
        ``columns.MAX_COLUMNS`` or ``max_stratum_size``). Their designs carry
        no certificate unless a search started from them: past
        ``MAX_COLUMNS`` the streamed search (``certify_past_column_limit``),
        whose report is in ``mip_reports``. The pairs keep the imposed
        stratum's label, or none.
        An arm the exact path could design whole, split by
        ``max_stratum_size``, has a report here and its exact search's in
        ``mip_reports``: the split started the search.
    start_designs : dict
        ``{arm_label or (arm_label, stratum_label): SideMeansStartReport}``
        for every arm or imposed stratum past ``MAX_COLUMNS`` whose streamed
        search the side-means start was tried for (objectives ``trajectory`` and
        ``weighted``, with no ``adjacency`` and no spend gap). When it found
        a design, the search started from it and the arm has no
        ``automatic_strata`` report; when it found none, the arm started
        from the automatic strata.
    strata_price : dict
        ``{arm_label: StrataPriceReport}`` under ``compare_unstratified=True``:
        the stratified design beside the same arm designed across all its
        markets.
    border_share : dict
        ``{arm_label: BorderShareReport}`` when the config gives
        ``adjacency``: the share of each arm's border between two of its
        designed markets that separates a treated market from a control
        market, over the coins and as drawn. Empty without ``adjacency``.
    spend_balance : SpendBalance or None
        With ``spend_col``: how the treated halves' spend over the design
        window varies with the coins, for the program and for each arm
        (:class:`SpendBalanceReport`). None without ``spend_col``.
    budget_limits : dict
        ``{arm_label: BudgetLimitsReport}`` when the config sets
        ``budget_cap``, ``budget_floor`` or ``max_cut_sd``: each arm's
        limits on its go-dark cut, which of them changed its design, and
        the design cost they added. Empty without them.
    validation : ValidationDesign or None
        With ``refit_design`` (the default), the design made on the
        estimation window and judged on the held-out weeks, whose noise is
        behind ``power`` and the time-based test. ``None`` when the design
        returned is that design (``refit_design=False``), when the panel is
        too short to hold weeks out, or when nothing asked for reads them.
    held_out_parallelism : dict
        ``{arm_label: HeldOutParallelism}``: how parallel the groups are on
        the weeks the design did not read, beside the weeks it read and
        beside groups drawn at random. Measured on ``held_out_designs``;
        empty when no week was held out.
    series : PangeoSeries or None
        The treated aggregate, the control aggregate and the treated
        aggregate's augmented-DiD counterfactual, for the program and for
        each arm: the lines :func:`.plotter.plot_pangeo` draws. Over the
        pre-period for a design-only fit, and over the pre-period and the
        post-period once post rows are given. ``fit`` fills it; ``None`` on
        a result assembled without it.
    """

    arm_designs: Dict[Any, ArmDesign] = Field(default_factory=dict)
    max_supergeo_size: Optional[int] = None
    supergeos_per_group: int = 2
    time_labels: Optional[np.ndarray] = None
    effects: Optional[Any] = None  # PangeoEffects when post-period data given
    assignment_seed: Optional[int] = None
    design_source: Literal["solved", "launched"] = "solved"
    excluded_units: List[Any] = Field(default_factory=list)
    mip_reports: Dict[Any, MipSolveReport] = Field(default_factory=dict)
    stratum_reports: Dict[Any, Dict[Any, MipSolveReport]] = Field(default_factory=dict)
    merged_strata: Dict[Any, Dict[Any, List[Any]]] = Field(default_factory=dict)
    automatic_strata: Dict[Any, AutomaticStrataReport] = Field(default_factory=dict)
    start_designs: Dict[Any, SideMeansStartReport] = Field(default_factory=dict)
    strata_price: Dict[Any, StrataPriceReport] = Field(default_factory=dict)
    border_share: Dict[Any, BorderShareReport] = Field(default_factory=dict)
    spend_balance: Optional[SpendBalance] = None
    budget_limits: Dict[Any, BudgetLimitsReport] = Field(default_factory=dict)
    validation: Optional[ValidationDesign] = None
    held_out_parallelism: Dict[Any, HeldOutParallelism] = Field(default_factory=dict)
    series: Optional[PangeoSeries] = None

    @property
    def held_out_designs(self) -> Dict[Any, ArmDesign]:
        """The arms' designs whose held-out residuals are honest noise: ``validation``'s when there is one, else the
        returned designs."""
        return self.arm_designs if self.validation is None else self.validation.arm_designs

    @property
    def design_table(self) -> pd.DataFrame:
        """The design as a table, one row a market: save it when the experiment is launched and pass it back as
        ``launched_design`` when the experiment is analysed.

        Columns: ``unit``, the market; ``arm``; ``group``, its pair or group of three, numbered from 1 across the arms;
        ``part``, which of the group's supergeos holds it, numbered from 0 in the order of their first markets;
        ``status``, ``"treatment"``, ``"control"`` or ``"excluded"``. A market left out has no group and no part."""
        rows, groups = [], itertools.count(1)
        for arm, design in self.arm_designs.items():
            for p, g in zip(design.pairs, groups):
                treated = int(not p.first_half_treated) if p.treated_part is None else int(p.treated_part)
                sides = list(p.controls if p.controls is not None else [p.control])
                sides.insert(treated, p.treatment)
                rows += [(u, arm, g, k, "treatment" if k == treated else "control")
                         for k, side in enumerate(sides) for u in side]
            rows += [(u, arm, None, None, "excluded") for u in design.excluded_units]
        table = pd.DataFrame(rows, columns=["unit", "arm", "group", "part", "status"])
        return table.astype({"group": "Int64", "part": "Int64"})

    class Config:
        arbitrary_types_allowed = True
        extra = "allow"
        frozen = True  # preserve the immutable-result contract (use model_copy)
