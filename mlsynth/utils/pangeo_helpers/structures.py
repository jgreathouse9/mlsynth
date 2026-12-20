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

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ...config_models import DesignResult
from ...exceptions import MlsynthConfigError, MlsynthDataError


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
    started from automatic strata (``PangeoResults.automatic_strata``) and searched from there
    (:mod:`.streamed`). Kept so that filters naming it still import."""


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
        R^2 of the within-pair parallel-trends fit (1 = perfectly parallel).
    treatment_mean : np.ndarray
        Pre-period mean trajectory of the treatment half.
    control_mean : np.ndarray
        Pre-period mean trajectory of the control half.
    covariate_smd : dict
        ``{covariate_name: standardized mean difference}`` between the
        treatment and control halves (empty if no covariates were used).
    gap_level : float
        The pair's gap level :math:`\\delta`: its mean gap over the held-out
        blank window B, the pretest periods nearest the test (the whole
        pretest when the panel is too short to hold one out). The ATT does not
        read it; its regression fits its own level on every pretest period.
    holdout_resid : np.ndarray
        The residuals on the blank window B of the ATT's counterfactual model
        (plain or augmented difference-in-differences, with or without a
        trend: ``att_augment``, ``att_trend``) fitted on the estimation
        window E. B is excluded from the optimisation, so these residuals are
        an honest out-of-sample estimate of the parallel-trends noise: the
        variance behind the MDE.
    ratio_resid : np.ndarray
        The same window's residuals of plain difference-in-differences,
        ``gap[B] - mean(gap[E])``, whatever the ATT's model. The reported
        return on ad spend divides plain difference-in-differences contrasts
        (``effects._pair_did_contrasts``), so these are the noise behind the
        minimum detectable return (``MDEPoint.mde_iroas``). Equal to
        ``holdout_resid`` when the ATT is plain difference-in-differences
        without a trend.
    first_half_treated : bool
        The pair's coin: True when the half holding the pair's first unit (the
        lowest index in the panel) is the treated half. Drawn with probability
        one half, independently across pairs, from the design's
        ``assignment_seed`` (Chen et al. 2023, arXiv:2301.12044, section 3).
    stratum : Any
        The stratum the pair's markets share, when the design was given
        ``strata``: the label of the one column, or the tuple of labels from
        broad to fine of several. ``None`` for an unstratified design.
    """

    treatment: List[Any]
    control: List[Any]
    gap_variance: float
    parallelism_r2: float
    treatment_mean: np.ndarray
    control_mean: np.ndarray
    covariate_smd: Dict[str, float] = field(default_factory=dict)
    gap_level: float = 0.0
    holdout_resid: np.ndarray = field(default_factory=lambda: np.empty(0))
    ratio_resid: np.ndarray = field(default_factory=lambda: np.empty(0))
    first_half_treated: bool = True
    stratum: Any = None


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
        Mean within-pair parallel-trends R^2 across pairs.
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
        least. Empty otherwise.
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


#: The stages of the exact path that run the volume tree, in the order they run, as :class:`PruneCounts` names them.
PRUNE_STAGES = ("proof", "start_popmusic", "popmusic", "certify")


@dataclass(frozen=True)
class TreeCounts:
    """What one stage's volume trees (:func:`.vtree.search`) cut, rule by rule, at each depth.

    Every rule the tree prunes by is a test on a node or a group, so each is counted exactly. A node the trees place
    is counted once, at its depth (a group placed at depth d makes a node at depth d + 1; the root is at 0), under
    the first of these that holds, in the order the tree tests them:

    - ``designs``: its group covers the units left, a design; ``short_covers`` when the design would have fewer
      groups than the arm's least count, k;
    - ``table``: the covered-set table rules it out, an earlier node having covered the same units in as many
      groups for no more;
    - ``budget``: the path budget rules it out, the root's bound and the path's positive reduced costs reaching the
      target;
    - ``empty``: no group is left for its list (none fits, or the budget ruled out every one that fits);
    - ``at_parent``: its Lagrangian bound reaches the target at the multipliers it starts from, its parent's
      (the root LP's at the root), before any volume step; ``after_steps``: after the volume steps;
    - ``stranded``: after its reduced-cost fixing, a unit left is in no open group;
    - ``branched``: none of these, so it lists its children.

    The first nine counts at a depth therefore add up to the nodes there, and over every depth to ``placed`` plus
    the trees' roots. The groups, in group visits: ``listed`` the open groups scanned to build a node's list (its
    parent's), ``ruled_out`` those of them the path budget dropped (tested before whether the group fits, as the
    tree tests them), ``open`` the groups open when a node is bounded, ``fixed`` those its reduced-cost fixing
    dropped. A node a task of the round schedule replays (``search_threads``) is counted once, by the task that
    first placed or bounded it, so the counts are the same for every thread count.

    Attributes
    ----------
    trees : int
        Trees the stage ran (POPMUSIC runs one a subproblem, the certificate one a round).
    groups : int
        Groups handed to the trees, summed over them: the groups each tree started from, those the root's reduced
        costs could not rule out under its target.
    designs, short_covers, table, budget, empty, at_parent, after_steps, stranded, branched : tuple of int
        The nodes each rule settled, one count a depth from the root to the deepest depth any count reached.
    listed, ruled_out, open, fixed : tuple of int
        The groups, one count a depth.
    """

    trees: int
    groups: int
    designs: Tuple[int, ...]
    short_covers: Tuple[int, ...]
    table: Tuple[int, ...]
    budget: Tuple[int, ...]
    empty: Tuple[int, ...]
    at_parent: Tuple[int, ...]
    after_steps: Tuple[int, ...]
    stranded: Tuple[int, ...]
    branched: Tuple[int, ...]
    listed: Tuple[int, ...]
    ruled_out: Tuple[int, ...]
    open: Tuple[int, ...]
    fixed: Tuple[int, ...]

    @classmethod
    def from_tally(cls, tally) -> "TreeCounts":
        """From a stage's tally (:class:`.vtree.Tally`): its trees, its groups and its counts, an array of
        non-negative integers with a row a depth and a column each of :data:`.vtree.COUNT_NAMES`."""
        from .vtree import COUNT_NAMES

        trees, groups, counts = tally
        counts = np.asarray(counts)
        if counts.ndim != 2 or counts.shape[1] != len(COUNT_NAMES):
            raise MlsynthConfigError(f"prune counts need a row a depth and {len(COUNT_NAMES)} columns; got shape "
                                     f"{counts.shape}.")
        if not np.issubdtype(counts.dtype, np.integer):
            raise MlsynthConfigError(f"prune counts must be integers; got dtype {counts.dtype}.")
        if (counts < 0).any():
            raise MlsynthConfigError("prune counts must not be negative.")
        for name, value in (("trees", trees), ("groups", groups)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise MlsynthConfigError(f"a stage's {name} must be a non-negative integer; got {value!r}.")
        used = np.flatnonzero(counts.any(axis=1))
        rows = counts[:int(used[-1]) + 1] if used.size else counts[:1]
        return cls(trees=int(trees), groups=int(groups),
                   **{name: tuple(int(x) for x in rows[:, c]) for c, name in enumerate(COUNT_NAMES)})

    @property
    def placed(self) -> int:
        """The nodes the trees placed: every node counted, less the trees' roots."""
        from .vtree import COUNT_NAMES, OUTCOMES

        return sum(sum(getattr(self, name)) for name in COUNT_NAMES[:OUTCOMES]) - self.trees

    def totals(self) -> Dict[str, int]:
        """Each count summed over the depths, by name."""
        from .vtree import COUNT_NAMES

        return {name: sum(getattr(self, name)) for name in COUNT_NAMES}

    def shares(self) -> Dict[str, float]:
        """Each node rule's share of the nodes counted (the roots among them), and each group rule's share of the
        groups it is tested on: ``ruled_out`` of ``listed`` and ``fixed`` of ``open``. NaN where nothing was
        counted to share."""
        from .vtree import COUNT_NAMES, OUTCOMES

        tot = self.totals()
        nodes = sum(tot[name] for name in COUNT_NAMES[:OUTCOMES])
        share = lambda a, b: a / b if b else float("nan")  # noqa: E731
        out = {name: share(tot[name], nodes) for name in COUNT_NAMES[:OUTCOMES]}
        out["ruled_out"] = share(tot["ruled_out"], tot["listed"])
        out["fixed"] = share(tot["fixed"], tot["open"])
        return out


@dataclass(frozen=True)
class PruneCounts:
    """What each stage of an arm's exact path cut in its volume trees (:class:`TreeCounts`), a stage None when it
    ran no tree. The groups the root's bound rules out before any tree are on the report: ``columns_scored``
    groups in all, ``columns_solved`` in the last search.

    Attributes
    ----------
    proof : TreeCounts or None
        The proof from the start design (both sides of a group-count split).
    start_popmusic : TreeCounts or None
        POPMUSIC on the proof's start.
    popmusic : TreeCounts or None
        POPMUSIC on a capped proof's design.
    certify : TreeCounts or None
        The certificate's rounds.
    """

    proof: Optional[TreeCounts] = None
    start_popmusic: Optional[TreeCounts] = None
    popmusic: Optional[TreeCounts] = None
    certify: Optional[TreeCounts] = None

    @classmethod
    def from_stages(cls, stages: Optional[Dict[str, Any]]) -> Optional["PruneCounts"]:
        """From the stages' tallies by name (the diagnostics' ``prune_counts``); None when no stage ran a tree."""
        if not stages:
            return None
        unknown = sorted(set(stages) - set(PRUNE_STAGES))
        if unknown:
            raise MlsynthConfigError(f"prune counts name a stage of {PRUNE_STAGES}; got {unknown}.")
        return cls(**{name: TreeCounts.from_tally(tally) for name, tally in stages.items()})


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
        ``"highspy"`` or ``"cvxpy"``.
    solver_name : str or None
        The MIP solver that ran (HiGHS, SCIP, ...).
    status : str
        The final status: ``"optimal"`` or ``"optimal_inaccurate"`` from a
        MIP or a finished search, or ``"certified_gap"`` when the exact
        path's certify budget ended its rounds first and the design comes
        with the gap it certified (``search`` is then ``"certified"``). Other statuses
        raise.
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
        ``"off"`` or ``"unavailable"`` (no numba); None when the design did not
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
    prune_counts : PruneCounts or None
        What each volume-tree stage's rules cut, by rule and depth (:class:`PruneCounts`); None when no such stage
        ran a tree.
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
    prune_counts: Optional[PruneCounts] = None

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
            prune_counts=PruneCounts.from_stages(d.get("prune_counts")),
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
    windows hold no design, a capped search over every candidate group and POPMUSIC on its design.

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
        ``"start_design"`` when the windows of :func:`.cover.start_design` held the design; ``"capped_search"`` when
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
        The capped search's design cost, from which POPMUSIC started; None where POPMUSIC did not run.
    popmusic_nodes : int
        The nodes POPMUSIC placed (0 where it did not run).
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
        Program- and arm-level MDE / power analysis.
    metadata : dict
        Free-form design diagnostics (solver, q_sweep, solver_diagnostics, ...).

    PANGEO-specific fields
    ----------------------
    arm_designs : dict
        ``{arm_label: ArmDesign}`` -- the supergeo-pair design per arm.
    max_supergeo_size : int
        The Q used (max size of either supergeo within a pair).
    time_labels : np.ndarray
        Pre-period time labels the design was built on.
    effects : PangeoEffects or None
        The rich realized-ATT object (per-pair, per-arm, program, plus the
        design-based randomization inference) when post-period data is given.
    assignment_seed : int
        The seed of the coins that labelled each pair's halves treatment and
        control. A run with the same seed on the same pre-period panel labels
        the pairs the same way, which is how an analysis run (``post_col``)
        reads the assignment the experiment ran.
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
        search the side-means start was tried for (objectives ``ss_res`` and
        ``weighted``, with no ``adjacency`` and no spend gap). When it found
        a design, the search started from it and the arm has no
        ``automatic_strata`` report; when it found none, the arm started
        from the automatic strata as before.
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
        (:class:`SpendBalanceReport`). None without ``spend_col``.    budget_limits : dict
        ``{arm_label: BudgetLimitsReport}`` when the config sets
        ``budget_cap``, ``budget_floor`` or ``max_cut_sd``: each arm's
        limits on its go-dark cut, which of them changed its design, and
        the design cost they added. Empty without them.
    """

    arm_designs: Dict[Any, ArmDesign] = Field(default_factory=dict)
    max_supergeo_size: Optional[int] = None
    time_labels: Optional[np.ndarray] = None
    effects: Optional[Any] = None  # PangeoEffects when post-period data given
    assignment_seed: Optional[int] = None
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

    class Config:
        arbitrary_types_allowed = True
        extra = "allow"
        frozen = True  # preserve the immutable-result contract (use model_copy)
