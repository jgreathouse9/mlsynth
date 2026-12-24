"""PANGEO's exact path past the column limit: the groups are scored as they are enumerated and kept only when they
can matter.

:func:`.columns.solve_exact` stores every group of 2 to 2Q markets, and an arm with more than
:data:`.columns.MAX_COLUMNS` of them was designed on automatic strata with no certificate. Scoring is cheap; storing
is the limit (PANGEO_ROADMAP.md, phase 4c). This module never stores the whole enumeration:

1. The root LP by column generation (:func:`stream_root`). Each round solves the master LP over the groups collected
   so far, as :func:`.columns.root_lp` does, and prices with one streamed pass that keeps only the groups of most
   negative reduced cost. With the final duals, one more pass forms the Lagrangian bound L exactly as
   :func:`.columns.lagrangian_bound` does.
2. Elimination at a cutoff U (:func:`survivors`). A design D with at least k groups costs, for any duals,
   :math:`c(D) \\ge L + \\max(\\bar c_g, 0)` for each of its groups g (the Lagrangian argument of
   :mod:`.columns`), so every design that costs at most U uses only groups whose rigorous reduced cost is at most
   U - L. One pass keeps those groups, in enumeration order, as a :class:`.columns.ColumnPool` whose ``full_rows``
   are their rows of the complete pool (:func:`.columns.column_index`).
3. The exact path's search on the survivors: the start search (:func:`.cover.start_design`, with a quick search past
   it when the cutoff below cuts a group of the start design), the proof from the better of its design and the start
   design, POPMUSIC and the iterative cutoff (:func:`solve_streamed`). A start design the start search has been
   run for already (the side-means start, :mod:`.side_means`) and that the cutoff keeps goes to the proof with no
   second start search. A lower bound B over the survivors bounds every
   design that costs at most U, and every other design costs more than U, so the arm's lower bound is
   :math:`\\max(L, \\min(B, U))`. Survivors that a finished search shows to hold no design are the case of no
   such design at all: every design costs more than U, and the bound is U.

U is the start design's rigorous upper bound. When more than ``max_columns`` groups survive it, U is lowered until
they fit (:func:`cutoff_for`). A search of those survivors to its end then settles the designs made of them alone,
and the designs with a group above the lowered cutoff are searched in cases that each fit ``max_columns``
(:mod:`.bands`, ``band_proof`` in :func:`solve_streamed`): the bound passes U, and reaches the design where the
cases reach its threshold.

Where a group's cost is the least distance between its halves' plain mean rows (:func:`.set_join.applies`), the
passes of steps 1 and 2 are answered by the set join (:mod:`.set_join`): a range join over the sets of 1 to Q
markets finds the few groups a pass keeps, and the pass's own kernel scores each of them, so every result is the
pass's to the last bit. The cutoff, its count and its survivors come from one join, at a threshold a random sample
of the groups chooses (:func:`cutoff_for`). Elsewhere, and where a join would hold too many candidates, the pass
runs; a join is not started where a count already taken at the same duals shows its collection past the join's limit
(:func:`_past_limit`). :attr:`Scorer.join_counts` counts which answered. With ``verbose`` each collection the join
makes (the bound's, a count's, the cutoff's, the survivors') logs its walk, one line a tree pair
(:func:`.set_join.collect`); a pricing round's join logs nothing of its own, and its round's line says which
priced.
"""
from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Sequence, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthEstimationError
from ..solvers.cover_simplex import CoverLP
from . import bands, columns, cover, mip, popmusic, set_join, vtree
from .columns import ColumnPool, RootLP, _down, _gamma, _up
from .structures import PangeoCertifiedGapWarning

logger = logging.getLogger(__name__)

#: The cutoffs :func:`cutoff_for` tries between L and the start design's bound.
CUTOFF_STEPS = 1024
#: The groups past the column cap that the cutoff's join may hold (:func:`cutoff_for`), as a share of the cap and at
#: the least. The join has to return more groups than the cap to show that the next cutoff does not fit, so its
#: threshold is aimed at the middle of this room.
CUTOFF_ROOM = 0.05
CUTOFF_ROOM_LEAST = 1 << 17
#: The standard deviations of the sampled count that half the room has to hold (:func:`_draws`).
CUTOFF_DEVIATIONS = 4.0
#: The share of those draws taken first, to see whether the start design's cutoff fits (:func:`_walk_at`).
CUTOFF_FIRST = 1.0 / 16.0


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so
    the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # pragma: no cover - pytest's caplog installs a handler
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)


def _pass(mode, n, *args):
    """One pass over every group of 2 to min(2Q, n) units, in :func:`.columns.column_index` order: mode 0 to 4 of
    :func:`.columns._score_pass`, which inlines the stored pool's scorers. ``args`` are :attr:`Scorer.args`, then pi,
    sigma, scale, keep, tol, edges and gwidth. Returns (values, members, largest cost, negative sum, magnitude sum,
    counts, groups, splits), splits the splits admitted and the splits scored in the groups the Gram bound's rule
    scores, and the groups the caps rule out (:func:`.columns._score_batch`)."""
    *scorer, pi, sigma, scale, keep, tol, edges, gwidth = args
    o = columns._run_kernel(mode, columns._NO_SCORE_ROWS, n, *scorer, pi=pi, sigma=sigma, scale=scale, keep=keep,
                            tol=tol, edges=edges, gwidth=gwidth)
    order = np.lexsort((o[16], o[0]))       # by value, a tie by the place in the enumeration: a stable sort's order
    return o[0][order], o[1][order], o[2], o[3], o[4], o[5], o[6], o[15]


def _collect(n, *args):
    """Every group whose rigorous reduced cost is at most ``thr`` (``size`` of them), in enumeration order, as
    :func:`.columns.score_columns` lays a pool out, with its row of the complete pool and its reduced cost, the count
    collected, and the splits admitted and scored by the rule: :func:`.columns._score_pass` in its collection mode.
    ``args`` are :attr:`Scorer.args`, then pi, sigma, thr, gwidth and size."""
    *scorer, pi, sigma, thr, gwidth, size = args
    o = columns._run_kernel(columns._MODE_COLLECT, columns._NO_SCORE_ROWS, n, *scorer, pi=pi, sigma=sigma,
                            gwidth=gwidth, thr=thr, size=size)
    return o[7], o[8], o[9], o[10], o[11], o[12], o[13], o[14], o[15]


def _score_rows(rows, *scorer):
    """The cost and its rigorous bounds of each group in ``rows`` (ascending positions padded with -1), and the
    splits admitted and scored by the rule, as a pass reports them: :func:`.columns._score_pass` on the rows.
    ``scorer`` is :attr:`Scorer.args`."""
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    o = columns._run_kernel(columns._MODE_ROWS, rows, rows.shape[1], *scorer)
    return o[8], o[9], o[10], o[15]


class Scorer:
    """An arm's groups as :func:`.columns.score_columns` scores them, without storing them: the compiled scorer's
    inputs, built once. The arguments are ``score_columns``'s. With ``borders`` or ``spend_gap``, one pass finds the
    largest upper bound of a group that splits, and ``blocked`` is :func:`.columns.blocked_cost` of it, the cost every
    pass then gives a group that does not (infinite without either, where every group splits).

    ``join`` (True by default) answers the passes by the set join where it applies (:meth:`join`); False runs every
    pass. ``join_counts`` counts the queries the join answered (``"join"``), the passes run where it does not apply
    (``"pass"``) and the passes run where it applies but could not answer (``"fallback"``)."""

    def __init__(self, unit_indices, Ypre: np.ndarray, max_size: int, *, objective: str = "ss_res",
                 weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
                 cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
                 unit_weights: Optional[np.ndarray] = None, borders: Optional[np.ndarray] = None,
                 spend_gap: Optional[Tuple[np.ndarray, float]] = None, join: bool = True):
        if not isinstance(join, (bool, np.bool_)):
            raise MlsynthConfigError(f"join must be True or False; got {join!r}.")
        if objective not in columns._OBJECTIVES:
            raise ValueError(f"Unknown objective {objective!r}; expected one of {sorted(columns._OBJECTIVES)}.")
        if objective == "weighted" and weights is None:
            raise ValueError("objective='weighted' requires weights.")
        idx = np.asarray(unit_indices, dtype=int)
        self.unit_indices = idx
        self.n = int(idx.size)
        self.max_size = int(max_size)
        self.width = max(min(2 * self.max_size, self.n), 1)
        self.groups = columns.count_columns(self.n, self.max_size)
        Y = np.asarray(Ypre, dtype=float)[idx]
        self._rows = Y
        self._join_on = bool(join) and set_join.applies(objective, weights, cov, unit_weights, borders, spend_gap)
        self._geometry = None
        self._built = False
        self._collected = None
        self._drawn = None
        self.join_counts = {"join": 0, "pass": 0, "fallback": 0}
        k = columns._prepare(Y, objective, weights, None if cov is None else np.asarray(cov, float)[idx],
                             cov_scales, cov_weights, self.width)
        u = np.ones(self.n) if unit_weights is None else np.asarray(unit_weights, dtype=float)[idx]
        apart, sep = columns._borders_by_position(borders, idx, np.asarray(Ypre).shape[0])
        spend, tau = columns._spend_gap_by_position(spend_gap, idx, np.asarray(Ypre).shape[0])
        base = (self.max_size, columns._OBJECTIVES[objective], k["A"], k["Nu"], k["w"], k["use_w"], k["W"],
                k["sw"], k["Cc"], k["sc"], k["om"], k["has_cov"], u, k["tot"], k["tot_err"], k["k1t"],
                k["g_s"], k["g_mu"], k["g_c"], k["gam"], apart, sep, spend, tau)
        gram = columns._gram_args(columns._gram_data(
            k["A"], u, self.width, columns.SKIP_SPLITS and objective == "ss_res" and cov is None
            and columns._rule_reaches(self.width, self.max_size)))
        self.gwidth = _gamma(self.width + 3)          # as columns._rc_lower: the pool's width + 3
        self.blocked = math.inf
        self._counted = None        # (duals, {threshold: count}): the counts found at the last duals asked
        if sep or tau >= 0.0:
            self.args = base + (columns._UNSPLIT,) + gram
            self.blocked = columns.blocked_cost(self.n, float(self.run(4, np.zeros(self.n), 0.0)[2]))
        self.args = base + (self.blocked,) + gram

    def run(self, mode, pi, sigma, scale=1.0, keep=1, tol=0.0, edges=None):
        e = np.zeros(1) if edges is None else np.asarray(edges, dtype=float)
        return _pass(mode, self.n, *self.args, np.asarray(pi, dtype=float), float(sigma), float(scale), int(keep),
                     float(tol), e, self.gwidth)

    def score(self, groups: Sequence[Sequence[int]]):
        """The cost, cost_lo and cost_up of each group (ascending positions)."""
        R = np.full((len(groups), self.width), -1, np.int64)
        for i, gr in enumerate(groups):
            R[i, :len(gr)] = gr
        cost, lo, up, _ = _score_rows(R, *self.args)
        return cost, lo, up

    def score_rows(self, rows: np.ndarray):
        """The cost, cost_lo, cost_up and split shape of each group in ``rows`` (ascending positions padded with -1),
        as a pass scores it."""
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        o = columns._run_kernel(columns._MODE_ROWS, rows, rows.shape[1], *self.args)
        return o[8], o[9], o[10], o[11]

    @property
    def bound_constants(self):
        """The constants of the scorer's split bounds (:func:`.columns._lo_at`, :func:`.columns._up_at`) that the
        join's margin reads: Nu, sw, k1t, g_s, g_mu and eta."""
        a = self.args
        return (np.asarray(a[3]), float(a[7]), np.asarray(a[15]), float(a[16]), float(a[17]), columns._ETA)

    def join(self) -> Optional[set_join.Geometry]:
        """The arm's :class:`.set_join.Geometry`, built on the first call and kept; None where the join does not
        apply (``join`` off, :func:`.set_join.applies` false, or rows with no principal direction)."""
        if not self._built:
            self._built = True
            if self._join_on:
                self._geometry = set_join.geometry(self._rows, self.max_size, self)
        return self._geometry

    def _answered(self, by_join: bool) -> str:
        if by_join:
            self.join_counts["join"] += 1
            return "the set join"
        self.join_counts["pass" if self.join() is None else "fallback"] += 1
        return "the pass"


def _padded(groups, width: int) -> np.ndarray:
    """The groups (ascending tuples) as rows of ``width`` members, padded with -1: the pool's layout."""
    R = np.full((len(groups), width), -1, np.int32)
    for i, gr in enumerate(groups):
        R[i, :len(gr)] = gr
    return R


def _in_pool_order(rows) -> list:
    """The groups (ascending tuples) in the stored pool's order, :func:`.columns.column_index`'s: groups of fewer
    units first, then lexicographic within a size. The master LP's duals need not be unique, and the solver's answer
    depends on the order of its columns, so the streamed root lists them as :func:`.columns.root_lp` does and takes
    the same rounds."""
    return sorted(rows, key=lambda g: (len(g), g))


def _priced(scorer: Scorer, mode: int, pi, sigma: float, scale: float = 1.0, keep: int = 1, tol: float = 0.0):
    """The rows a pricing pass keeps (mode 0, the ``keep`` cheapest, and the largest cost of any group; mode 1, the
    ``keep`` of most negative scaled reduced cost below -``tol``, and None), and which answered: the set join
    (:func:`.set_join.price`, :func:`.set_join.largest_cost`) or the pass."""
    geo = scorer.join()
    if geo is not None:
        cmax = set_join.largest_cost(geo) if mode == 0 else None
        if mode == 1 or cmax is not None:
            rows = set_join.price(geo, scorer, pi, sigma, scale, keep, tol, mode)
            if rows is not None:
                return rows, cmax, scorer._answered(True)
    _, rows, cmax, *_ = scorer.run(mode, pi, sigma, scale=scale, keep=keep, tol=tol)
    return rows, (cmax if mode == 0 else None), scorer._answered(False)


def _negative_sums(scorer: Scorer, pi, sigma: float, verbose: bool = False):
    """The bound pass's sums of the negative rigorous reduced costs and of their magnitudes, in enumeration order,
    and the groups enumerated: from the set join where it answers (:func:`.set_join.bound_terms`, which logs its
    walk when ``verbose``), else the pass."""
    geo = scorer.join()
    if geo is not None:
        got = set_join.bound_terms(geo, scorer, pi, sigma, verbose=verbose)
        if got is not None:
            scorer._answered(True)
            return got[0], got[1], scorer.groups
    _, _, _, s2, sabs, _, total, _ = scorer.run(2, pi, sigma)
    scorer._answered(False)
    return s2, sabs, total


def _past_limit(scorer: Scorer, root: RootLP, thr: float) -> Optional[Tuple[float, int]]:
    """The count kept at ``root``'s duals that shows the collection at ``thr`` past the join's limit
    (:data:`.set_join.JOIN_LIMIT`): the lowest threshold at or below ``thr`` counted above the limit, with its
    count; None when no count kept shows it. The groups at or below a threshold are among those at or below any
    higher one, and the join holds every group it returns, so at such a threshold it walks to its limit and returns
    nothing."""
    kept = scorer._counted
    if kept is None or kept[0] != (np.asarray(root.pi, dtype=float).tobytes(), float(root.sigma)):
        return None
    past = [(e, c) for e, c in kept[1].items() if e <= float(thr) and c > set_join.JOIN_LIMIT]
    return min(past) if past else None


def _joined(scorer: Scorer, root: RootLP, thr: float, verbose: bool = False):
    """The groups of rigorous reduced cost at most ``thr`` at ``root``'s duals, from the set join
    (:func:`.set_join.collect`), kept for the next query at the same duals and threshold (a count and then the
    collection join once); None where the pass runs. A join past its limit is kept too, as None, so the queries
    after it at the same duals and threshold go to the pass without joining again. Where a count already taken at
    these duals shows the collection past the join's limit (:func:`_past_limit`: the cutoff's counts, when the
    survivors are collected), the join is not walked at all. ``verbose`` logs each walk the join makes (one line a
    tree pair, through :mod:`.set_join`'s logger) and each walk a count spared; a query answered from what was kept
    walks nothing and logs nothing."""
    geo = scorer.join()
    if geo is None:
        return None
    key = (np.asarray(root.pi, dtype=float).tobytes(), float(root.sigma), float(thr))
    if scorer._collected is not None and scorer._collected[0] == key:
        return scorer._collected[1]
    past = _past_limit(scorer, root, thr)
    if past is not None:
        if verbose:
            logger.info("set join: not walked at threshold %.10g, %d groups counted at or below threshold %.10g, "
                        "more than its limit of %d: the pass answers", float(thr), past[1], past[0],
                        set_join.JOIN_LIMIT)
        return None
    got = set_join.collect(geo, scorer, root.pi, root.sigma, thr, verbose=verbose)
    scorer._collected = (key, got)
    if got is None:
        return None
    scorer._answered(True)
    return got


def stream_root(scorer: Scorer, k: int, *, verbose: bool = False) -> RootLP:
    """The root LP over every group with the row ``sum(x) >= k``, by column generation as :func:`.columns.root_lp`
    runs it (the seed design and the ``SEED_PER_UNIT * n`` cheapest groups, then at most ``BATCH_PER_UNIT * n`` groups
    of most negative reduced cost a round until none enters, costs scaled by :func:`.mip._cost_scale`), with every
    pricing round one streamed pass. The bound is :func:`.columns.lagrangian_bound`'s formula at the final duals,
    summed in enumeration order. ``reduced_costs`` is empty: nothing is stored. The last LP's optimum is kept
    (``primal_members``, ``primal_x``, listed in the stored pool's order): no group enters it, so it is an optimum
    over every group. Each pass is answered by the set join where it applies (:func:`_priced`,
    :func:`_negative_sums`), with the pass's result.

    One LP serves every round, as in :func:`.columns.root_lp`
    (:class:`~mlsynth.utils.solvers.cover_simplex.CoverLP`): a round scores its entering groups, each group once,
    and adds them to the LP as it stands, and the primal iteration continues from the basis the last round ended
    at.

    ``verbose`` logs one line a round through this module's logger and one line an iteration of the LP through
    the engine's. An LP that does not reach an optimum raises
    :class:`~mlsynth.exceptions.MlsynthEstimationError` naming its status."""
    n = scorer.n
    t0 = time.perf_counter()
    zero = np.zeros(n)
    seed_m, cmax, _ = _priced(scorer, 0, zero, 0.0, keep=min(columns.SEED_PER_UNIT * n, scorer.groups))
    scale = mip._cost_scale(np.array([cmax]))
    tol = columns._RTOL * max(1.0, cmax * scale)
    rows = {tuple(int(x) for x in rr if x >= 0) for rr in seed_m}
    rows |= {tuple(int(x) for x in g) for g in columns.seed_partition(n)}
    lp = CoverLP(n, float(k), scorer.width, verbose=bool(verbose), name="streamed root LP")
    listed, new = [], rows                              # the LP's groups in the order they entered it
    rounds = 0
    while True:
        batch = _in_pool_order(new)
        cost, _, _ = scorer.score(batch)
        lp.add_columns(_padded(batch, scorer.width), cost * scale)
        listed += batch
        res = lp.solve()
        if res.status != "optimal":
            raise MlsynthEstimationError(f"PANGEO: the root LP did not solve ({res.status}).")
        pi, sigma, value, x = res.pi, res.sigma, res.objective, res.x
        rounds += 1
        ent_m, _, by = _priced(scorer, 1, pi, max(sigma, 0.0), scale=scale, keep=columns.BATCH_PER_UNIT * n, tol=tol)
        new = {tuple(int(x) for x in rr if x >= 0) for rr in ent_m} - rows
        if verbose:
            logger.info("streamed root: round %d, LP over %d groups, value %.10g, %d entering, priced by %s, %.1f s",
                        rounds, len(listed), value / scale, len(new), by, time.perf_counter() - t0)
        if not new:
            break
        rows |= new
    pi, sigma = pi / scale, max(sigma / scale, 0.0)
    s2, sabs, total = _negative_sums(scorer, pi, sigma, verbose)
    e2 = (_gamma(max(total, 1)) * sabs + columns._ETA) * (1.0 + _gamma(max(total, 1))) + columns._ETA
    s1 = math.fsum(float(x) for x in pi)
    L = _down(Fraction(s1) - abs(Fraction(s1)) * Fraction(columns._U) + Fraction(sigma) * k + Fraction(s2)
              - Fraction(e2))
    if verbose:
        logger.info("streamed root: bound L %.10g over %d groups, LP value %.10g, %d rounds, %.1f s", L, total,
                    value / scale, rounds, time.perf_counter() - t0)
    by_row = sorted(range(len(listed)), key=lambda i: (len(listed[i]), listed[i]))
    pm, px = columns._support(_padded(listed, scorer.width)[by_row], np.asarray(x, dtype=float)[by_row])
    return RootLP(pi, sigma, np.zeros(0), L, value / scale, rounds, len(rows), pm, px)


def threshold(root: RootLP, cut) -> float:
    """The largest reduced cost a group of a design that costs at most ``cut`` can have, rounded up: U - L."""
    if cut == -math.inf:
        return -math.inf
    return _up(Fraction(cut) - Fraction(root.bound))


def _counts(scorer: Scorer, root: RootLP) -> dict:
    """The counts the scorer has found at ``root``'s duals, by threshold (:func:`count_at`, :func:`cutoff_for`); a
    new dict when the duals are others."""
    key = (np.asarray(root.pi, dtype=float).tobytes(), float(root.sigma))
    if scorer._counted is None or scorer._counted[0] != key:
        scorer._counted = (key, {})
    return scorer._counted[1]


def count_at(scorer: Scorer, root: RootLP, thr: float, verbose: bool = False) -> int:
    """The groups whose rigorous reduced cost at ``root``'s duals is at most ``thr``: the set join's collection
    (:func:`_joined`, kept for :func:`survivors` at the same threshold) where it answers, else a counting pass, kept
    for the next query at the same duals and threshold, so the survivors at the cutoff's threshold take the cutoff's
    count. ``verbose`` logs the join's walk."""
    if thr != -math.inf:
        got = _joined(scorer, root, thr, verbose)
        if got is not None:
            return int(got[0].shape[0])
    found = _counts(scorer, root)
    if float(thr) not in found:
        found[float(thr)] = int(scorer.run(3, root.pi, root.sigma, edges=[thr])[5][0])
        scorer._answered(False)
    return found[float(thr)]


def _counts_at(rcs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """How many of ``rcs`` are at most each edge, as the counting pass counts them (a reduced cost equal to an edge
    is counted at it)."""
    return np.searchsorted(np.sort(np.asarray(rcs, dtype=float)), np.asarray(edges, dtype=float), side="right")


def join_limit(cap: int) -> int:
    """The groups a join made for a pool of ``cap`` groups may hold: ``CUTOFF_ROOM`` more than the cap, and at least
    ``CUTOFF_ROOM_LEAST`` more. The cutoff's walk (:func:`cutoff_for`) and the walks past the cutoff
    (:func:`.bands.prove`) are both given this limit, and the draws that aim them are sized by it
    (:func:`_draws`, :class:`Draws`)."""
    return int(cap) + max(int(CUTOFF_ROOM * int(cap)), CUTOFF_ROOM_LEAST)


def _draw_groups(rng, n: int, m: int, rows: int) -> np.ndarray:
    """``rows`` groups of ``m`` of ``n`` markets (ascending), independent and each uniform over the C(n, m) groups.

    Market by market: with j = n - m, ..., n - 1 in turn, a market u uniform on 0, ..., j joins the group, or j does
    where u is in it already. After step j the group is uniform over the groups of its size on 0, ..., j, by
    induction: a group of i markets holding j arises when the i - 1 others were drawn and u is one of them or j,
    i of j + 1 values; one without j arises from each of its i markets drawn last. Either has probability
    1 / C(j, i - 1) * i / (j + 1) = 1 / C(j + 1, i)."""
    R = np.empty((rows, m), np.int64)
    for i, j in enumerate(range(n - m, n)):
        u = rng.integers(0, j + 1, size=rows)
        R[:, i] = np.where((R[:, :i] == u[:, None]).any(axis=1), j, u)
    return np.sort(R, axis=1)


def _draws(groups: int, cap: int, limit: int) -> int:
    """The groups to draw so that the sampled count at the middle of (cap, limit] has ``CUTOFF_DEVIATIONS`` standard
    deviations within half its width. Of N draws, N c / groups fall at or below a threshold that c groups do, with a
    standard deviation of at most the square root of that (binomial; less when drawn by size), so the count's
    relative error is 1 / sqrt(N c / groups)."""
    middle, half = 0.5 * (cap + limit), 0.5 * (limit - cap)
    return max(math.ceil((CUTOFF_DEVIATIONS * middle / half) ** 2 * groups / middle), 1)


def _sampled(scorer: Scorer, root: RootLP, rng, share: float) -> Tuple[np.ndarray, np.ndarray]:
    """The rigorous reduced costs at ``root``'s duals of groups drawn at random (:func:`_draw_groups`), ascending,
    and the groups of the arm estimated at or below each: ``share`` of the groups of every size, rounded up, each
    standing for its size's groups over its draws."""
    rcs, counts = [], []
    for m in range(2, scorer.width + 1):
        size = math.comb(scorer.n, m)
        rows = math.ceil(size * share)
        R = np.full((rows, scorer.width), -1, np.int64)
        R[:, :m] = _draw_groups(rng, scorer.n, m, rows)
        rcs.append(set_join._rigorous_rc(R, scorer.score_rows(R)[1], np.asarray(root.pi, dtype=float),
                                         float(root.sigma), scorer.gwidth))
        counts.append(np.full(rows, size / rows))
    rc = np.concatenate(rcs)
    order = np.argsort(rc)
    return rc[order], np.cumsum(np.concatenate(counts)[order])


class Draws:
    """The reduced costs at ``root``'s duals of groups drawn at random, which aim the set join's walks: the cutoff's
    (:func:`_walk_at`) and those past the cutoff (:func:`.bands.thresholds`). One stream seeded 0 gives the first
    ``CUTOFF_FIRST`` of the draws and then all of them (:func:`_draws` draws for the cap and the join's limit, each
    draw standing for its size's groups over its draws, :func:`_sampled`). Each is drawn when first asked for and
    kept (CLAUDE.md invariant 12); a walk that needs neither draws nothing. ``groups`` is the arm's number of
    groups.

    What is kept is a copy of each array the sampler returns. The sampler allocates its two arrays while its scratch
    (the drawn rows and their scores) is live, and an array kept from then holds the freed scratch in the process
    beneath it: on an 89-market arm in halves of three, the 14 MB of draws for a limit of 20 million groups were
    47 MB resident kept that way, and the 56 MB for 5 million were 187 MB. The copies are made once the scratch is
    freed, and the resident growth is the size of the draws (14 MB and 55 MB there)."""

    def __init__(self, scorer: Scorer, root: RootLP, cap: int, limit: int):
        self.groups = int(scorer.groups)
        self._scorer, self._root = scorer, root
        self._share = _draws(self.groups, int(cap), int(limit)) / self.groups
        self._rng = self._first = self._full = None

    def _draw(self, part: float) -> Tuple[np.ndarray, np.ndarray]:
        if self._rng is None:
            self._rng = np.random.default_rng(0)
        rc, below = _sampled(self._scorer, self._root, self._rng, part * self._share)
        return rc.copy(), below.copy()                      # made with the sample's scratch freed: see the class

    def first(self) -> Tuple[np.ndarray, np.ndarray]:
        """The first share's reduced costs, ascending, and the groups of the arm estimated at or below each."""
        if self._first is None:
            self._first = self._draw(CUTOFF_FIRST)
        return self._first

    def full(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same of all the draws, which follow the first share in the stream."""
        if self._full is None:
            self.first()
            self._full = self._draw(1.0)
        return self._full


def draws_for(scorer: Scorer, root: RootLP, cap: int, limit: int) -> Draws:
    """The scorer's draws at ``root``'s duals for a cap and its limit: the ones it has when all three are the same,
    so the walks past the cutoff read what the cutoff's walk drew, else new ones, kept in their place."""
    key = (np.asarray(root.pi, dtype=float).tobytes(), float(root.sigma), int(cap), int(limit))
    if scorer._drawn is None or scorer._drawn[0] != key:
        scorer._drawn = (key, Draws(scorer, root, cap, limit))
    return scorer._drawn[1]


def _walk_at(scorer: Scorer, root: RootLP, z: Fraction, cap: int, limit: int, verbose: bool = False) -> float:
    """The threshold at which the cutoff's join walks: ``z``'s, or, where more groups than ``limit`` are likely to
    lie at or below it, one at which about (cap + limit) / 2 do. The second is the matching quantile of the reduced
    costs of groups drawn at random from a fixed seed (:class:`Draws`, kept on the scorer by :func:`draws_for`). A
    first ``CUTOFF_FIRST`` of the draws settles the easy case: h of them at or below ``z``'s threshold, with
    ``CUTOFF_DEVIATIONS`` d, put its count under h + d sqrt(h) + d^2 draws' worth of groups, and the join walks at
    ``z``'s when that is within the limit. The choice decides only what the join walks: :func:`cutoff_for` takes
    nothing else from it."""
    top = threshold(root, z)
    if scorer.groups <= limit:
        return top
    t0 = time.perf_counter()
    kept = draws_for(scorer, root, cap, limit)
    d = CUTOFF_DEVIATIONS
    rc, below = kept.first()
    hits, drawn, thr = int(np.searchsorted(rc, top, "right")), rc.size, top
    if (hits + d * math.sqrt(hits) + d * d) * scorer.groups / drawn > limit:
        rc, below = kept.full()
        hits, drawn = int(np.searchsorted(rc, top, "right")), rc.size
        at = int(np.searchsorted(below, 0.5 * (cap + limit)))
        thr = min(top, float(rc[at])) if at < rc.size else top
    if verbose:
        _ensure_handler()
        logger.info("cutoff: %d groups drawn of %d, %d of them at or below the start design's threshold %.10g; the "
                    "set join walks at %.10g, %.2f s", drawn, scorer.groups, hits, top, thr,
                    time.perf_counter() - t0)
    return thr


def _cutoffs(root: RootLP, z: Fraction) -> Tuple[list, np.ndarray]:
    """The evenly spaced cutoffs between L and ``z``, both included (``z`` alone at or below L, where nothing lies
    between the two), and the threshold of each."""
    L = Fraction(root.bound)
    cuts = [L + (z - L) * Fraction(j, CUTOFF_STEPS) for j in range(CUTOFF_STEPS + 1)] if z > L else [z]
    return cuts, np.array([threshold(root, c) for c in cuts])


def _largest_fit(root: RootLP, cuts, counts, cap: int) -> Tuple[Fraction, int]:
    """The last of the ascending ``cuts`` with at most ``cap`` groups, and its count; ``(L, 0)`` when none has."""
    fit = np.flatnonzero(np.asarray(counts) <= cap)
    return (cuts[int(fit[-1])], int(counts[fit[-1]])) if fit.size else (Fraction(root.bound), 0)


def _cutoff_joined(scorer: Scorer, root: RootLP, z: Fraction, cap: int, verbose: bool):
    """:func:`cutoff_for`'s answer from one walk of the set join, its survivors kept for :func:`survivors`; None
    where the join does not apply or its collection does not settle the cutoff."""
    geo = scorer.join()
    if geo is None:
        return None
    top = threshold(root, z)
    limit = join_limit(cap)
    thr = _walk_at(scorer, root, z, cap, limit, verbose)
    got = set_join.collect(geo, scorer, root.pi, root.sigma, thr, limit=limit, verbose=verbose)
    if got is None or (got[0].shape[0] <= cap and thr < top):
        return None
    scorer._answered(True)
    cut, count = z, got[0].shape[0]
    if count > cap:             # a cutoff below thr is counted exactly here; one at thr or more has over cap, as here
        cuts, edges = _cutoffs(root, z)
        cut, count = _largest_fit(root, cuts, _counts_at(got[6], edges), cap)
        if count:
            keep = got[6] <= threshold(root, cut)
            got = tuple(a[keep] for a in got)
    if count:
        scorer._collected = ((np.asarray(root.pi, dtype=float).tobytes(), float(root.sigma), threshold(root, cut)),
                             got)
    return cut, count


def cutoff_for(scorer: Scorer, root: RootLP, z, cap: int, verbose: bool = False) -> Tuple[Fraction, int]:
    """The cutoff and its survivors: ``z`` when at most ``cap`` groups survive it, else the largest of
    ``CUTOFF_STEPS`` evenly spaced cutoffs between L and ``z`` whose survivors fit. When none fits, ``(L, 0)``: no
    design costs less than L, so an empty pool and the bound L lose nothing.

    Where the set join applies, one walk finds the cutoff, its count and its survivors (CLAUDE.md invariant 12). A
    sample of the groups chooses the walk's threshold (:func:`_walk_at`): ``z``'s when its groups fit, else a little
    past the cap's. The walk returns every group at or below that threshold, so counting its reduced costs at the
    evenly spaced cutoffs is exact, and more groups than the cap show that no higher cutoff fits; the survivors are
    the ones at or below the cutoff's, kept for :func:`survivors`. The join may hold ``CUTOFF_ROOM`` more groups than
    the cap (at least ``CUTOFF_ROOM_LEAST`` more), whatever :data:`.set_join.JOIN_LIMIT` is: the caller has asked for
    a pool of up to ``cap`` groups. Elsewhere, and where the sample missed (the join returned no more than the cap
    below ``z``'s threshold, or walked past its limit), one counting pass over all the cutoffs finds it, ``z`` the
    last of them. ``verbose`` logs the sample, the join's walk and the cutoff."""
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1:
        raise MlsynthConfigError(f"max_columns must be a positive integer; got {cap!r}.")
    t0 = time.perf_counter()
    z, cap = Fraction(z), int(cap)
    found, by = _cutoff_joined(scorer, root, z, cap, verbose), "the set join"
    if found is None:
        cuts, edges = _cutoffs(root, z)
        counts = scorer.run(3, root.pi, root.sigma, edges=edges)[5]
        by = scorer._answered(False)
        _counts(scorer, root).update((float(e), int(c)) for e, c in zip(edges, counts))
        found = _largest_fit(root, cuts, counts, cap)
    if verbose:
        _ensure_handler()
        logger.info("cutoff: %.10g keeps %d groups of a cap of %d (start design %.10g), by %s, %.2f s",
                    float(found[0]), found[1], cap, float(z), by, time.perf_counter() - t0)
    return found


def survivors(scorer: Scorer, root: RootLP, thr: float, verbose: bool = False) -> Tuple[ColumnPool, RootLP]:
    """The groups whose rigorous reduced cost is at most ``thr``, as a pool (``complete`` False, ``full_rows`` their
    rows of the complete pool) and the root restricted to them (its reduced costs theirs, its bound the arm's).
    ``verbose`` logs the join's walk. This collection is a solve's last walk, so the stage gives back the join's
    bit array (:meth:`.set_join.Geometry.release`): the pool built here and the search after it do not carry it."""
    got, geo = None, scorer.join()
    if geo is not None and thr == -math.inf:               # no group: nothing to join
        w = scorer.width
        got = (np.full((0, w), -1, np.int32), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, np.int32),
               np.zeros(0, np.int64), np.zeros(0))
    elif thr != -math.inf:
        got = _joined(scorer, root, thr, verbose)
    if geo is not None:
        geo.release()
    if got is not None:
        members, cost, lo, up, side, full, rcs = got
        scorer._collected = None                              # the pool holds them now
    else:
        # The join has just declined this threshold, so the count walks nothing and has nothing to log.
        size = 0 if thr == -math.inf else count_at(scorer, root, thr)
        members, cost, lo, up, side, full, rcs, out, _ = _collect(
            scorer.n, *scorer.args, np.asarray(root.pi, dtype=float), float(root.sigma), float(thr), scorer.gwidth,
            size)
        scorer._answered(False)
    side = columns._split_shape(members, side, scorer.max_size)        # a blocked group reads as its first split
    pool = ColumnPool(scorer.unit_indices, members, cost, side, False, lo, up, full_rows=full)
    return pool, RootLP(root.pi, root.sigma, rcs, root.bound, root.lp_value, root.rounds, root.pool_size)


@dataclass(frozen=True)
class Prepared:
    """An arm's scorer and streamed root LP, solved once and shared by the LP-guided strata and the search
    (:func:`prepare`). ``k`` is the fewest groups a design holds and ``seconds`` the root LP's time."""

    scorer: "Scorer"
    root: RootLP
    k: int
    seconds: float


def prepare(unit_indices, Ypre: np.ndarray, max_size: int, *, min_pairs: int = 1, objective: str = "ss_res",
            weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
            cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
            unit_weights: Optional[np.ndarray] = None, verbose: bool = False,
            borders: Optional[np.ndarray] = None, spend_gap: Optional[Tuple[np.ndarray, float]] = None) -> Prepared:
    """The scorer of an arm and its root LP (:func:`stream_root`), for :func:`solve_streamed`'s ``prepared``."""
    if verbose:
        _ensure_handler()
    scorer = Scorer(unit_indices, Ypre, max_size, objective=objective, weights=weights, cov=cov,
                    cov_scales=cov_scales, cov_weights=cov_weights, unit_weights=unit_weights, borders=borders,
                    spend_gap=spend_gap)
    n, Q = scorer.n, scorer.max_size
    if not columns.feasible(n, Q, min_pairs):
        raise MlsynthConfigError(
            f"No design of {n} markets has {min_pairs} groups of at most {2 * Q} markets; lower min_pairs.")
    k = columns.min_groups(n, Q, min_pairs)
    t = time.perf_counter()
    root = stream_root(scorer, k, verbose=verbose)
    return Prepared(scorer, root, k, time.perf_counter() - t)


def _check_limit(name: str, value, default: int) -> int:
    if value is None:
        return int(default)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise MlsynthConfigError(f"{name} must be a non-negative integer; got {value!r}.")
    return int(value)


def solve_streamed(
    unit_indices, Ypre: np.ndarray, max_size: int, *, start: Sequence[dict], min_pairs: int = 1,
    objective: str = "ss_res", weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None, search_node_limit: Optional[int] = None,
    popmusic_node_limit: Optional[int] = None, certify_node_limit: Optional[int] = None,
    max_columns: Optional[int] = None, verbose: bool = False, progress: Optional[np.ndarray] = None,
    prepared: Optional[Prepared] = None, borders: Optional[np.ndarray] = None,
    spend_gap: Optional[Tuple[np.ndarray, float]] = None, search_work_limit: Optional[int] = None,
    popmusic_work_limit: Optional[int] = None, certify_work_limit: Optional[int] = None,
    search_threads: Optional[int] = None, count_split: bool = True, start_searched: bool = False,
    band_proof: bool = True,
):
    """The design of one arm too large to score whole, from the design ``start`` (groups as
    :meth:`.columns.ColumnPool.candidates` returns them, covering every market once), with a certified lower bound:
    ``(chosen, diagnostics)`` as :func:`.columns.solve_exact` returns them.

    The steps are the module docstring's. The cutoff is ``start``'s rigorous upper bound, lowered when more than
    ``max_columns`` groups (:data:`.columns.MAX_COLUMNS` when None) survive it. On the survivors run the start search
    (:func:`.cover.start_design`, followed by a quick search of at most ``cover.STREAMED_QUICK_LIMIT`` nodes, 0 by
    default, or ``cover.STREAMED_CUT_START_LIMIT``, 1.5 million, when the cutoff cuts a group of ``start``), the proof
    from the better of its design and ``start`` (when every group of ``start`` survives), POPMUSIC and the iterative
    cutoff, with the node and work limits of ``solve_exact`` (a node limit of 0 skips a stage; the quick search has no
    work limit) and its ``search_threads`` for the proof and the certify rounds, and its ``count_split`` for the proof
    (:func:`.columns._count_plan`). ``proof_work``, ``popmusic_work`` and
    ``certify_work`` report each stage's group visits when it ran, and ``search_work`` their total. The design returned is the best found, never worse than ``start``. ``dual_bound`` is
    :math:`\\max(L, \\min(B, U))` for the certificate's bound B over the survivors and the cutoff U; ``status`` is
    ``"optimal"`` when the survivors' proof finished at or below U, else ``"certified_gap"`` with a
    :class:`.structures.PangeoCertifiedGapWarning`. When the survivors give no design, ``start`` is returned
    (``search`` is ``"no_survivor_design"``). Its bound is U where the quick search ended having found none: every
    design of the arm then has a group above the cutoff, and by step 2 of the module docstring costs more than U
    (U is at least L, so this is the formula above with no B to take the least with). Where that search was off or
    stopped at its node limit, a design may lie among the survivors and the bound is L. ``prepared``
    (:func:`prepare`, on the same markets and
    settings) supplies the scorer and root LP instead of solving them again; its seconds are reported as
    ``lp_seconds``. ``borders`` and ``spend_gap`` (:func:`.columns.score_columns`) keep bordering markets out of
    opposite halves and each group's halves' spend within its tau when the root LP is solved here; a ``prepared``
    root carries its own.

    ``start_searched`` (False by default) states that the start search has been run for ``start`` already. It has
    for the side-means start: :func:`.side_means.start` runs :func:`.cover.start_design` over its candidate groups at
    this root's duals, and a capped search where that finds no design. The estimator passes True for it alone. While
    the cutoff keeps every group of such a start and the quick search past the start search is off
    (``cover.STREAMED_QUICK_LIMIT`` at 0, the default), the start search is not run a second time, over the survivors
    (CLAUDE.md invariant 12): the proof starts from ``start``, and ``search`` reports the proof's status
    (``"proved"``, or ``"node_limit"`` when its limit stopped it) until the certificate reports its own. A second
    start search looks for another first design, in windows of least reduced cost with no cost to stay under. The
    proof needs a design below the start, and its tree finds those under its bound in less time than the second
    search takes; the measurements are in :mod:`.cover`'s docstring. A start of another origin (the automatic
    strata's design, a caller's), a start the cutoff cuts, and a quick budget above 0 keep the start search. A value
    that is not a bool raises :class:`~mlsynth.exceptions.MlsynthConfigError`.

    ``band_proof`` (True by default) runs the proof past the cap (:func:`.bands.prove`) where the cap stopped the
    proof: the cutoff was lowered, a search of the survivors ended (the proof, the certificate, or a quick search
    that found no design), and the result is not optimal yet, which is when its bound is the cutoff. The designs
    with a group above the cutoff are then searched in cases of at most ``max_columns`` groups each, from the
    design in hand. The stage is the certificate past the cap and spends what the certificate left of its two
    limits: ``certify_node_limit`` less the nodes its rounds used, and ``certify_work_limit`` less their group
    visits (the whole of each when no round ran), on ``search_threads``. A design a case finds
    replaces the one in hand. With B the bound over the survivors (none when they hold no design), :math:`B'`
    the least bound of the cases searched to their end and r the reduced cost they reached, ``dual_bound`` is
    :math:`\\min(B, B', L + r)`, never below the value above; ``status`` is ``"optimal"`` when the cases reached
    the threshold of the design returned. The stage does not run on a solve whose survivors were not searched to
    the end, since a design below the cutoff may then remain, or when the certificate left no node or no group
    visit (a ``certify_node_limit`` of 0 switches both off). The
    diagnostics carry ``band_proof`` (the stage's status, :class:`.bands.BandProof`; ``"off"`` when it did not
    run), ``band_cases``, ``band_groups``, ``band_walks`` (the walks of the set join that collected those groups),
    ``band_nodes`` and ``band_work``, the last two also counted in ``search_nodes`` and ``search_work``. False
    leaves the solve as it is without the stage. A value that is not a bool raises
    :class:`~mlsynth.exceptions.MlsynthConfigError`.

    ``verbose`` (False by default, when nothing is emitted and no thread starts) logs, through this module's logger,
    each column-generation round, each stage as it ends and the result; and while a search runs, a line of its
    counters every ``columns.LOG_INTERVAL`` seconds from the exact path's watch thread (:class:`.columns._Watch`,
    through :mod:`.columns`' logger), naming its stage: the quick search, the proof search, POPMUSIC (whose counters
    are a subproblem tree's), the certificate and the band proof (whose counters are a case's tree's; the stage logs
    its collection and one line a case through :mod:`.bands`' logger). The counters are read from ``progress``, or from an array of the
    solve's own. The proof's count split logs one line an iteration of its LP through the engine's logger, each
    beginning ``tail LP``. Where a searched start goes to the proof with no second start search, one line says
    so. A ``verbose`` that is not a bool raises
    :class:`~mlsynth.exceptions.MlsynthConfigError`. The log changes nothing the solve returns (CLAUDE.md invariant
    10)."""
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be True or False; got {verbose!r}.")
    if not isinstance(count_split, (bool, np.bool_)):
        raise MlsynthConfigError(f"count_split must be True or False; got {count_split!r}.")
    if not isinstance(start_searched, (bool, np.bool_)):
        raise MlsynthConfigError(f"start_searched must be True or False; got {start_searched!r}.")
    if not isinstance(band_proof, (bool, np.bool_)):
        raise MlsynthConfigError(f"band_proof must be True or False; got {band_proof!r}.")
    args = (unit_indices, Ypre, max_size, start, min_pairs, objective, weights, cov, cov_scales, cov_weights,
            unit_weights, search_node_limit, popmusic_node_limit, certify_node_limit, max_columns, prepared, borders,
            spend_gap, (search_work_limit, popmusic_work_limit, certify_work_limit),
            vtree.check_threads("search_threads", search_threads), count_split, bool(start_searched),
            bool(band_proof))
    if not verbose:
        return _streamed(*args, progress, None)
    cover._check_progress(progress)
    _ensure_handler()
    columns._ensure_handler()
    prog = cover.new_progress() if progress is None else progress
    watch = columns._Watch(prog, columns.LOG_INTERVAL)
    watch.start()
    try:
        return _streamed(*args, prog, watch)
    finally:
        watch.stop()


def _streamed(unit_indices, Ypre, max_size, start, min_pairs, objective, weights, cov, cov_scales, cov_weights,
              unit_weights, search_node_limit, popmusic_node_limit, certify_node_limit, max_columns, prepared, borders,
              spend_gap, works, threads, count_split, start_searched, band_proof, progress,
              watch: Optional[columns._Watch]):
    """:func:`solve_streamed` past its ``verbose`` check, ``works`` the proof's, POPMUSIC's and the certificate's
    work limits, ``threads`` the proof's and the certificate's thread count (None, the serial tree). ``watch`` (a :class:`.columns._Watch`, None when silent)
    names each search's stage for the lines of its counters."""
    verbose = watch is not None
    begin = watch.begin if verbose else (lambda stage, subproblems=False: None)
    search_node_limit = _check_limit("search_node_limit", search_node_limit, cover.SEARCH_NODE_LIMIT)
    popmusic_node_limit = _check_limit("popmusic_node_limit", popmusic_node_limit, cover.POPMUSIC_NODE_LIMIT)
    certify_node_limit = _check_limit("certify_node_limit", certify_node_limit, cover.CERTIFY_NODE_LIMIT)
    search_work, popmusic_work, certify_work = (
        vtree.check_work_limit(name, value) for name, value in zip(
            ("search_work_limit", "popmusic_work_limit", "certify_work_limit"), works))
    cap = columns.MAX_COLUMNS if max_columns is None else max_columns
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1:
        raise MlsynthConfigError(f"max_columns must be a positive integer; got {max_columns!r}.")
    cover._check_progress(progress)
    t0 = time.perf_counter()
    if prepared is None:
        prepared = prepare(unit_indices, Ypre, max_size, min_pairs=min_pairs, objective=objective, weights=weights,
                           cov=cov, cov_scales=cov_scales, cov_weights=cov_weights, unit_weights=unit_weights,
                           verbose=verbose, borders=borders, spend_gap=spend_gap)
    elif (not isinstance(prepared, Prepared)
          or not np.array_equal(prepared.scorer.unit_indices, np.asarray(unit_indices, dtype=int))
          or prepared.scorer.max_size != max_size
          or prepared.k != columns.min_groups(prepared.scorer.n, prepared.scorer.max_size, min_pairs)):
        raise MlsynthConfigError("The prepared root LP is for other markets, another max_size or another min_pairs.")
    scorer, root, k, lp_seconds = prepared.scorer, prepared.root, prepared.k, prepared.seconds
    idx, n, Q = scorer.unit_indices, scorer.n, scorer.max_size
    start_full = columns._start_rows(start, idx, Q, k)
    pos = {int(u): p for p, u in enumerate(idx)}
    start_groups = [tuple(sorted(pos[int(u)] for u in np.asarray(g["members"]).ravel())) for g in start]
    _, _, start_up = scorer.score(start_groups)
    z_start = sum((Fraction(float(x)) for x in start_up), Fraction(0))
    L = Fraction(root.bound)
    cut, count = cutoff_for(scorer, root, z_start, int(cap), verbose)
    t2 = time.perf_counter()
    pool, sroot = survivors(scorer, root, threshold(root, cut) if count else -math.inf, verbose)
    if verbose:
        logger.info("survivors: %d of %d groups at cutoff %.10g (start design %.10g), %.1f s", len(pool),
                    scorer.groups, float(cut), float(z_start), time.perf_counter() - t2)
    info = dict(search="off", search_nodes=0, search_start=None, start_upper=float(_up(z_start)), search_work=0,
                count_split="off", band_proof="off", band_cases=0, band_groups=0, band_walks=0, band_nodes=0,
                band_work=0)
    hit = np.searchsorted(pool.full_rows, start_full) if len(pool) else np.zeros(0, np.int64)
    start_in = bool(len(pool)) and bool(np.all(hit < len(pool))) and bool(
        np.all(pool.full_rows[np.minimum(hit, max(len(pool) - 1, 0))] == start_full))
    start_rows = hit.astype(np.int64) if start_in else np.zeros(0, dtype=np.int64)
    best_rows, lower_surv, proved = None, None, False
    holds_none = False                                    # a finished search found no design among the survivors
    quick_rows = np.zeros(0, dtype=np.int64)
    quick_cap = cover.STREAMED_QUICK_LIMIT if start_in else cover.STREAMED_CUT_START_LIMIT
    # A start the start search has been run for already, kept by the cutoff, with no quick search past it: the stage
    # below would be that start search a second time (CLAUDE.md invariant 12), so the proof starts from the start.
    once = start_searched and start_in and int(quick_cap) < 1
    if once and verbose and search_node_limit > 0:
        logger.info("start search: not run again, it has been run for the start design, which survives the cutoff")
    if len(pool) and search_node_limit > 0 and not once:
        begin("quick search")
        quick = columns._search(pool, sroot, k, Q, min(int(quick_cap), search_node_limit), progress=progress)
        info.update(search=quick["search"], search_nodes=quick["nodes"])
        quick_rows = np.asarray(quick["rows"], dtype=np.int64)
        if verbose:
            logger.info("quick search: %s, %d nodes", quick["search"], quick["nodes"])
        holds_none = quick["search"] == "proved" and not quick_rows.size
        if quick["search"] == "proved" and quick_rows.size:
            best_rows, lower_surv, proved = quick_rows, Fraction(quick["lower"]), True
            info["search_start"] = "staged"
    if best_rows is None:
        z_from, rows_from = columns._incumbent(pool, [start_rows, quick_rows]) if len(pool) else (None, None)
        if rows_from is None:
            info["search"] = "no_survivor_design"
        else:
            info["search_start"] = "start_design" if rows_from is start_rows else "quick_design"
            best_rows, lower_surv = rows_from, None
            if search_node_limit > 0:
                begin("proof search")
                found = columns._search_from(pool, sroot, k, Q, search_node_limit, z_from, rows_from,
                                             progress=progress, work_limit=search_work, threads=threads,
                                             count_split=count_split, verbose=verbose)
                info.update({key: v for key, v in found.items() if key.startswith("count_split")})
                info["search_nodes"] += found["nodes"]
                info["proof_work"] = found["work"]
                info["search_work"] += found["work"]
                info["second_search"] = found["stage"]
                best_rows = np.asarray(found["rows"], dtype=np.int64)
                if verbose:
                    logger.info("proof search: %s, %d nodes", found["search"], found["nodes"])
                info["search"] = found["search"]          # the proof's own outcome: "proved", or "node_limit"
                if found["search"] == "proved":
                    lower_surv, proved = Fraction(found["lower"]), True
            if not proved:
                z_c, rows_c = columns._incumbent(pool, [best_rows])
                if popmusic_node_limit > 0:
                    paths = np.asarray(Ypre, dtype=float)[idx]
                    begin("POPMUSIC", subproblems=True)
                    pm = popmusic.improve(pool, sroot, k, Q, rows_c, paths - paths.mean(axis=1, keepdims=True),
                                          popmusic_node_limit, progress=progress, work_limit=popmusic_work)
                    info["search_nodes"] += pm["nodes"]
                    info["popmusic_work"] = pm["work"]
                    info["search_work"] += pm["work"]
                    info.update(popmusic_start=float(pm["start_upper"]), popmusic_passes=pm["passes"],
                                popmusic_subproblems=pm["subproblems"], popmusic_improved=pm["improved"],
                                popmusic_nodes=pm["nodes"])
                    z_c, rows_c = pm["upper"], np.asarray(pm["rows"], dtype=np.int64)
                    if verbose:
                        logger.info("POPMUSIC: %.10g -> %.10g, %d nodes", float(pm["start_upper"]),
                                    float(pm["upper"]), pm["nodes"])
                best_rows = rows_c
                if certify_node_limit > 0:
                    begin("certificate")
                    cert = columns._certify(pool, sroot, k, Q, z_c, rows_c, certify_node_limit, progress=progress,
                                            work_limit=certify_work, threads=threads,
                                            searched=z_from if search_node_limit > 0 else None)
                    info["search_nodes"] += cert["nodes"]
                    info["certify_work"] = cert["work"]
                    info["search_work"] += cert["work"]
                    info.update(certify_rounds=cert["rounds"], certify_nodes=cert["nodes"],
                                certify_fitted=cert["fitted"], certify_scout=cert["scout"],
                                certify_closing=cert["closing"])
                    best_rows = np.asarray(cert["rows"], dtype=np.int64)
                    lower_surv = Fraction(cert["lower"])
                    proved = cert["search"] == "proved"
                    info["search"] = "proved" if proved else "certified"
                    if verbose:
                        logger.info("certificate: %s, %d rounds, %d nodes, scout %s, closing search %s", cert["search"],
                                    cert["rounds"], cert["nodes"], cert["scout"], cert["closing"])
    if best_rows is None:
        chosen = list(start)
        upper = z_start
        z = math.fsum(float(g["score"]) for g in start)
        lower = cut if holds_none else L                  # every design has a group above the cutoff, or none known
    else:
        chosen = pool.candidates(best_rows)
        upper = sum((Fraction(float(pool.cost_up[j])) for j in best_rows), Fraction(0))
        z = math.fsum(float(pool.cost[j]) for j in best_rows)
        if upper > z_start:                                   # never worse than the start design
            chosen, upper, z = list(start), z_start, math.fsum(float(g["score"]) for g in start)
        lower = max(L, min(lower_surv, cut)) if lower_surv is not None else L
    lower = min(lower, upper)
    optimal = proved and lower_surv is not None and lower_surv <= cut
    # The survivors searched to the end and the bound still at the cutoff: the cap stopped the proof, not the tree.
    # No design made of the survivors alone is below ``upper`` (none exists, or the search ended on the best), so
    # what is left is the designs with a group above the cutoff, searched one band of reduced costs at a time.
    settled = holds_none if best_rows is None else (proved and lower_surv is not None)
    # The stage is the certificate past the cap, and spends what the certificate left of its two limits.
    nodes_left = certify_node_limit - info.get("certify_nodes", 0)
    work_left = None if certify_work is None else certify_work - info.get("certify_work", 0)
    if band_proof and settled and not optimal and count and nodes_left > 0 and (work_left is None or work_left > 0):
        begin("band proof")
        band = bands.prove(scorer, root, pool, sroot, k, upper, threshold(root, cut), int(cap), nodes_left,
                           work_limit=work_left, threads=threads, progress=progress, verbose=verbose)
        info.update(band_proof=band.status, band_cases=band.cases, band_groups=band.groups, band_walks=band.walks,
                    band_nodes=band.nodes,
                    band_work=band.work)
        info["search_nodes"] += band.nodes
        info["search_work"] += band.work
        if band.chosen is not None:
            chosen, upper, z = band.chosen, band.upper, band.cost
        # Every design is made of the survivors alone (at least lower_surv, when any exists), or has its largest
        # reduced cost in a searched case (at least the cases' bound), or above the cases' reach (more than L + reach).
        parts = [L + Fraction(band.reach)]
        parts += [Fraction(band.lower)] if band.lower != math.inf else []
        parts += [lower_surv] if lower_surv is not None else []
        lower = min(max(lower, min(parts)), upper)
        optimal = band.closed
    gap = float((upper - lower) / abs(Fraction(z))) if z != 0 else float(upper - lower)
    d = dict(path="streamed", backend="search", solver_name="exact-cover search on streamed survivors",
             status="optimal" if optimal else "certified_gap", presolve_retry=False, mip_rel_gap_requested=0.0,
             mip_abs_gap_requested=0.0, gap_enforced=True, mip_gap=gap, dual_bound=float(lower),
             node_count=float(info["search_nodes"]), solve_seconds=time.perf_counter() - t0,
             n_candidate_pairs=scorer.groups, columns_scored=scorer.groups, columns_kept=len(pool),
             columns_solved=len(pool), cutoff=float(cut), lagrangian_bound=float(L), lp_value=root.lp_value,
             lp_rounds=root.rounds, lp_seconds=lp_seconds, mip_solves=0, objective_value=float(z),
             objective_upper=_up(upper), n_selected_pairs=len(chosen), **info)
    if verbose:
        logger.info("result: design %.10g, lower bound %.10g, certified gap %.4g, %s, %.1f s", z, float(lower),
                    gap, d["status"], d["solve_seconds"])
    if not optimal:
        warnings.warn(
            f"PANGEO: the design of an arm of {n} markets ({scorer.groups:,} candidate groups, {len(pool):,} kept at "
            f"the cutoff {float(cut):.6g}) is returned within a certified gap of {gap:.2%} of its cost (dual bound "
            f"{float(lower):.6g}).", PangeoCertifiedGapWarning, stacklevel=3)
    return chosen, d
