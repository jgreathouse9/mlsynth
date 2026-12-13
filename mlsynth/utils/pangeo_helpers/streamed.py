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
3. The exact path's search on the survivors: the quick search, the proof from the better of it and the start
   design, POPMUSIC and the iterative cutoff (:func:`solve_streamed`). A lower bound B over the survivors bounds every
   design that costs at most U, and every other design costs more than U, so the arm's lower bound is
   :math:`\\max(L, \\min(B, U))`.

U is the start design's rigorous upper bound. When more than ``max_columns`` groups survive it, U is lowered until
they fit (:func:`cutoff_for`); the bound then reads U where the survivors' search cannot reach.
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

from ...exceptions import MlsynthConfigError
from . import columns, cover, mip, popmusic, vtree
from .columns import (ColumnPool, RootLP, _down, _gamma, _score_group, _score_group_skip, _scorer_scratch, _up,
                      _uses_rule)
from .structures import PangeoCertifiedGapWarning

try:  # numba is the optional ``fast`` extra; without it the same code runs as Python
    from numba import njit
except ImportError:  # pragma: no cover - the suite runs with numba installed
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

logger = logging.getLogger(__name__)

#: Compiled code is cached on disk only under this module name (see :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.streamed"
_CACHE = __name__ == CANONICAL_NAME
#: The cutoffs :func:`cutoff_for` tries between L and the start design's bound, in one pass.
CUTOFF_STEPS = 1024


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so
    the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # pragma: no cover - pytest's caplog installs a handler
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)


@njit(cache=_CACHE)
def _push(buf_v, buf_m, nb, cap, keep, v, g, m):
    """Insert (v, g) into a buffer holding the ``keep`` smallest values seen, compacting when full: ``(nb, thr)``,
    thr the value a later entry must beat (inf until the first compaction)."""
    buf_v[nb] = v
    for j in range(buf_m.shape[1]):
        buf_m[nb, j] = g[j] if j < m else -1
    nb += 1
    thr = np.inf
    if nb == cap:
        o = np.argsort(buf_v[:nb], kind="mergesort")[:keep]
        buf_v[:keep] = buf_v[o]
        buf_m[:keep] = buf_m[o]
        nb = keep
        thr = buf_v[keep - 1]
    return nb, thr


@njit(cache=_CACHE)
def _pass(mode, n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c, gam,
          apart, sep, spend, tau, blocked, G, Nt, sg, kapt, amt, eta, unit, skip, pi, sigma, scale, keep, tol, edges,
          gwidth):
    """One pass over every group of 2 to min(2Q, n) units, in :func:`.columns.column_index` order.

    mode 0: the ``keep`` cheapest groups, and the largest cost. mode 1: the ``keep`` most negative reduced costs of
    the costs times ``scale`` below -tol. mode 2: the sum of the negative rigorous reduced costs (the formula of
    :func:`.columns._rc_lower`, term for term) and of their magnitudes. mode 3: for each of the ascending ``edges``,
    the number of groups whose rigorous reduced cost is at most it. mode 4: the largest upper bound of a group with a
    split chosen (as :func:`.columns.score_columns` reads it for :func:`.columns.blocked_cost`), in the place of the
    largest cost. Returns (values, members, largest cost, negative sum, magnitude sum, counts, groups, splits), splits
    the splits admitted and the splits scored in groups of three or more where the Gram bound applies
    (:func:`.columns._score_group_skip`)."""
    hi = min(2 * Q, n)
    width = max(hi, 1)
    g = np.empty(width, np.int64)
    skip = skip and obj == 0 and not has_cov          # the bound is the ss_res cost's, without covariates
    scr, tabs, sscr = _scorer_scratch(width, A.shape[1], Q, skip)
    cov = (Cc, sc, om, has_cov, g_c)
    gram = (G, Nt, sg, kapt, amt, eta, unit)
    cap = max(2 * keep, 1)
    buf_v = np.empty(cap)
    buf_m = np.full((cap, width), -1, np.int64)
    nb = 0
    thr = np.inf
    cmax = 0.0
    s2 = 0.0
    sabs = 0.0
    counts = np.zeros(edges.size, np.int64)
    total = 0
    for m in range(2, hi + 1):
        rule = _uses_rule(skip, tabs[0], m)
        for j in range(m):
            g[j] = j
        while True:
            if rule:
                s, lo, up, mk = _score_group_skip(g, m, Q, A, Nu, w, use_w, W, sw, u, k1t, g_s, g_mu, gam, apart,
                                                  sep, spend, tau, blocked, gram, tabs, sscr)
            else:
                s, lo, up, mk = _score_group(g, m, Q, obj, A, Nu, w, use_w, W, sw, cov, u, tot, tot_err, k1t, g_s,
                                             g_mu, gam, apart, sep, spend, tau, blocked, scr)
            total += 1
            if mode == 4:
                if mk != 0 and up > cmax:
                    cmax = up
            elif mode == 0:
                if s > cmax:
                    cmax = s
                if s < thr:
                    nb, t2 = _push(buf_v, buf_m, nb, cap, keep, s, g, m)
                    if t2 < np.inf:
                        thr = t2
            elif mode == 1:
                rc = s * scale - sigma
                for j in range(m):
                    rc -= pi[g[j]]
                if rc < -tol and rc < thr:
                    nb, t2 = _push(buf_v, buf_m, nb, cap, keep, rc, g, m)
                    if t2 < np.inf:
                        thr = t2
            else:
                rc = lo - sigma
                mag = abs(lo) + sigma
                for j in range(m):
                    rc -= pi[g[j]]
                    mag += abs(pi[g[j]])
                rc = rc - 2.0 * gwidth * (mag + abs(rc))
                if mode == 2:
                    if rc < 0.0:
                        s2 += rc
                        sabs += -rc
                else:
                    p = np.searchsorted(edges, rc)       # the first edge >= rc
                    if p < edges.size:
                        counts[p] += 1
            j = m - 1
            while j >= 0 and g[j] == n - m + j:
                j -= 1
            if j < 0:
                break
            g[j] += 1
            for i in range(j + 1, m):
                g[i] = g[i - 1] + 1
    if mode == 3:
        for p in range(1, edges.size):
            counts[p] += counts[p - 1]
    if mode <= 1 and nb > 0:
        o = np.argsort(buf_v[:nb], kind="mergesort")[:min(keep, nb)]
        return buf_v[o], buf_m[o], cmax, s2, sabs, counts, total, sscr[8]
    return buf_v[:0], buf_m[:0], cmax, s2, sabs, counts, total, sscr[8]


@njit(cache=_CACHE)
def _collect(n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c, gam,
             apart, sep, spend, tau, blocked, G, Nt, sg, kapt, amt, eta, unit, skip, pi, sigma, thr, gwidth, size):
    """Every group whose rigorous reduced cost is at most ``thr`` (``size`` of them), in enumeration order, as
    :func:`.columns._score_all` lays a pool out, with its row of the complete pool and its reduced cost, the count
    collected, and the splits admitted and scored by the rule (:func:`.columns._score_group_skip`)."""
    hi = min(2 * Q, n)
    width = max(hi, 1)
    g = np.empty(width, np.int64)
    skip = skip and obj == 0 and not has_cov          # the bound is the ss_res cost's, without covariates
    scr, tabs, sscr = _scorer_scratch(width, A.shape[1], Q, skip)
    cov = (Cc, sc, om, has_cov, g_c)
    gram = (G, Nt, sg, kapt, amt, eta, unit)
    members = np.full((size, width), -1, np.int32)
    cost = np.empty(size)
    cost_lo = np.empty(size)
    cost_up = np.empty(size)
    side_a = np.zeros(size, np.int32)
    full = np.empty(size, np.int64)
    rcs = np.empty(size)
    out = 0
    total = 0
    for m in range(2, hi + 1):
        rule = _uses_rule(skip, tabs[0], m)
        for j in range(m):
            g[j] = j
        while True:
            if rule:
                s, lo, up, mk = _score_group_skip(g, m, Q, A, Nu, w, use_w, W, sw, u, k1t, g_s, g_mu, gam, apart,
                                                  sep, spend, tau, blocked, gram, tabs, sscr)
            else:
                s, lo, up, mk = _score_group(g, m, Q, obj, A, Nu, w, use_w, W, sw, cov, u, tot, tot_err, k1t, g_s,
                                             g_mu, gam, apart, sep, spend, tau, blocked, scr)
            rc = lo - sigma
            mag = abs(lo) + sigma
            for j in range(m):
                rc -= pi[g[j]]
                mag += abs(pi[g[j]])
            rc = rc - 2.0 * gwidth * (mag + abs(rc))
            if rc <= thr and out < size:
                for j in range(m):
                    members[out, j] = g[j]
                cost[out] = s
                cost_lo[out] = lo
                cost_up[out] = up
                side_a[out] = mk
                full[out] = total
                rcs[out] = rc
                out += 1
            total += 1
            j = m - 1
            while j >= 0 and g[j] == n - m + j:
                j -= 1
            if j < 0:
                break
            g[j] += 1
            for i in range(j + 1, m):
                g[i] = g[i - 1] + 1
    return members, cost, cost_lo, cost_up, side_a, full, rcs, out, sscr[8]


@njit(cache=_CACHE)
def _score_rows(rows, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c,
                gam, apart, sep, spend, tau, blocked, G, Nt, sg, kapt, amt, eta, unit, skip):
    """The cost and its rigorous bounds of each group in ``rows`` (ascending positions padded with -1), and the
    splits admitted and scored by the rule (:func:`.columns._score_group_skip`), as a pass reports them."""
    width = rows.shape[1]
    g = np.empty(width, np.int64)
    skip = skip and obj == 0 and not has_cov          # the bound is the ss_res cost's, without covariates
    scr, tabs, sscr = _scorer_scratch(width, A.shape[1], Q, skip)
    cov = (Cc, sc, om, has_cov, g_c)
    gram = (G, Nt, sg, kapt, amt, eta, unit)
    cost = np.empty(rows.shape[0])
    lo_ = np.empty(rows.shape[0])
    up_ = np.empty(rows.shape[0])
    for i in range(rows.shape[0]):
        m = 0
        while m < width and rows[i, m] >= 0:
            g[m] = rows[i, m]
            m += 1
        if _uses_rule(skip, tabs[0], m):
            s, lo, up, mk = _score_group_skip(g, m, Q, A, Nu, w, use_w, W, sw, u, k1t, g_s, g_mu, gam, apart, sep,
                                              spend, tau, blocked, gram, tabs, sscr)
        else:
            s, lo, up, mk = _score_group(g, m, Q, obj, A, Nu, w, use_w, W, sw, cov, u, tot, tot_err, k1t, g_s, g_mu,
                                         gam, apart, sep, spend, tau, blocked, scr)
        cost[i] = s
        lo_[i] = lo
        up_[i] = up
    return cost, lo_, up_, sscr[8]


class Scorer:
    """An arm's groups as :func:`.columns.score_columns` scores them, without storing them: the compiled scorer's
    inputs, built once. The arguments are ``score_columns``'s. With ``borders`` or ``spend_gap``, one pass finds the
    largest upper bound of a group that splits, and ``blocked`` is :func:`.columns.blocked_cost` of it, the cost every
    pass then gives a group that does not (infinite without either, where every group splits)."""

    def __init__(self, unit_indices, Ypre: np.ndarray, max_size: int, *, objective: str = "ss_res",
                 weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
                 cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
                 unit_weights: Optional[np.ndarray] = None, borders: Optional[np.ndarray] = None,
                 spend_gap: Optional[Tuple[np.ndarray, float]] = None):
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


def _in_pool_order(rows) -> list:
    """The groups (ascending tuples) in the stored pool's order, :func:`.columns.column_index`'s: groups of fewer
    units first, then lexicographic within a size. The master LP's duals need not be unique, and the solver's answer
    depends on the order of its columns, so the streamed root lists them as :func:`.columns.root_lp` does and takes
    the same rounds."""
    return sorted(rows, key=lambda g: (len(g), g))


def stream_root(scorer: Scorer, k: int, *, verbose: bool = False) -> RootLP:
    """The root LP over every group with the row ``sum(x) >= k``, by column generation as :func:`.columns.root_lp`
    runs it (the seed design and the ``SEED_PER_UNIT * n`` cheapest groups, then at most ``BATCH_PER_UNIT * n`` groups
    of most negative reduced cost a round until none enters, costs scaled by :func:`.mip._cost_scale`), with every
    pricing round one streamed pass. The bound is :func:`.columns.lagrangian_bound`'s formula at the final duals,
    summed in enumeration order. ``reduced_costs`` is empty: nothing is stored. The last LP's optimum is kept
    (``primal_members``, ``primal_x``): no group enters it, so it is an optimum over every group."""
    n = scorer.n
    t0 = time.perf_counter()
    zero = np.zeros(n)
    _, seed_m, cmax, *_ = scorer.run(0, zero, 0.0, keep=min(columns.SEED_PER_UNIT * n, scorer.groups))
    scale = mip._cost_scale(np.array([cmax]))
    tol = columns._RTOL * max(1.0, cmax * scale)
    rows = {tuple(int(x) for x in rr if x >= 0) for rr in seed_m}
    rows |= {tuple(int(x) for x in g) for g in columns.seed_partition(n)}
    rounds = 0
    while True:
        listed = _in_pool_order(rows)
        cost, lo, up = scorer.score(listed)
        R = np.full((len(listed), scorer.width), -1, np.int32)
        for i, gr in enumerate(listed):
            R[i, :len(gr)] = gr
        master = ColumnPool(scorer.unit_indices, R, cost, np.zeros(len(listed), np.int32), True, lo, up)
        pi, sigma, value, x = columns._master(master, np.arange(len(listed)), cost * scale, n, k)
        rounds += 1
        ent_v, ent_m, *_ = scorer.run(1, pi, max(sigma, 0.0), scale=scale, keep=columns.BATCH_PER_UNIT * n, tol=tol)
        new = {tuple(int(x) for x in rr if x >= 0) for rr in ent_m} - rows
        if verbose:
            logger.info("streamed root: round %d, LP over %d groups, value %.10g, %d entering, %.1f s", rounds,
                        len(listed), value / scale, len(new), time.perf_counter() - t0)
        if not new:
            break
        rows |= new
    pi, sigma = pi / scale, max(sigma / scale, 0.0)
    _, _, _, s2, sabs, _, total, _ = scorer.run(2, pi, sigma)
    e2 = (_gamma(max(total, 1)) * sabs + columns._ETA) * (1.0 + _gamma(max(total, 1))) + columns._ETA
    s1 = math.fsum(float(x) for x in pi)
    L = _down(Fraction(s1) - abs(Fraction(s1)) * Fraction(columns._U) + Fraction(sigma) * k + Fraction(s2)
              - Fraction(e2))
    if verbose:
        logger.info("streamed root: bound L %.10g over %d groups, LP value %.10g, %d rounds, %.1f s", L, total,
                    value / scale, rounds, time.perf_counter() - t0)
    pm, px = columns._support(R, x)
    return RootLP(pi, sigma, np.zeros(0), L, value / scale, rounds, len(rows), pm, px)


def threshold(root: RootLP, cut) -> float:
    """The largest reduced cost a group of a design that costs at most ``cut`` can have, rounded up: U - L."""
    if cut == -math.inf:
        return -math.inf
    return _up(Fraction(cut) - Fraction(root.bound))


def count_at(scorer: Scorer, root: RootLP, thr: float) -> int:
    """The groups whose rigorous reduced cost at ``root``'s duals is at most ``thr``."""
    return int(scorer.run(3, root.pi, root.sigma, edges=[thr])[5][0])


def cutoff_for(scorer: Scorer, root: RootLP, z, cap: int) -> Tuple[Fraction, int]:
    """The cutoff and its survivors: ``z`` when at most ``cap`` groups survive it, else the largest of
    ``CUTOFF_STEPS`` evenly spaced cutoffs between L and ``z`` whose survivors fit, found in one pass. When none fits,
    ``(L, 0)``: no design costs less than L, so an empty pool and the bound L lose nothing."""
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1:
        raise MlsynthConfigError(f"max_columns must be a positive integer; got {cap!r}.")
    z = Fraction(z)
    L = Fraction(root.bound)
    count = count_at(scorer, root, threshold(root, z))
    if count <= cap:
        return z, count
    cuts = [L + (z - L) * Fraction(j, CUTOFF_STEPS) for j in range(CUTOFF_STEPS + 1)]
    edges = np.array([threshold(root, c) for c in cuts])
    counts = scorer.run(3, root.pi, root.sigma, edges=edges)[5]
    fit = np.flatnonzero(counts <= cap)
    if fit.size == 0:
        return L, 0
    j = int(fit[-1])
    return cuts[j], int(counts[j])


def survivors(scorer: Scorer, root: RootLP, thr: float) -> Tuple[ColumnPool, RootLP]:
    """The groups whose rigorous reduced cost is at most ``thr``, as a pool (``complete`` False, ``full_rows`` their
    rows of the complete pool) and the root restricted to them (its reduced costs theirs, its bound the arm's)."""
    size = 0 if thr == -math.inf else count_at(scorer, root, thr)
    members, cost, lo, up, side, full, rcs, out, _ = _collect(
        scorer.n, *scorer.args, np.asarray(root.pi, dtype=float), float(root.sigma), float(thr), scorer.gwidth,
        size)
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
    search_threads: Optional[int] = None,
):
    """The design of one arm too large to score whole, from the design ``start`` (groups as
    :meth:`.columns.ColumnPool.candidates` returns them, covering every market once), with a certified lower bound:
    ``(chosen, diagnostics)`` as :func:`.columns.solve_exact` returns them.

    The steps are the module docstring's. The cutoff is ``start``'s rigorous upper bound, lowered when more than
    ``max_columns`` groups (:data:`.columns.MAX_COLUMNS` when None) survive it. On the survivors run the quick search
    (``cover.STREAMED_QUICK_LIMIT`` nodes at most), the proof from the better of its design and ``start`` (when every
    group of ``start`` survives), POPMUSIC and the iterative cutoff, with the node and work limits of ``solve_exact``
    (a node limit of 0 skips a stage; the quick search has no work limit) and its ``search_threads`` for the proof
    and the certify rounds. ``proof_work``, ``popmusic_work`` and
    ``certify_work`` report each stage's group visits when it ran, and ``search_work`` their total. The design returned is the best found, never worse than ``start``. ``dual_bound`` is
    :math:`\\max(L, \\min(B, U))` for the certificate's bound B over the survivors and the cutoff U; ``status`` is
    ``"optimal"`` when the survivors' proof finished at or below U, else ``"certified_gap"`` with a
    :class:`.structures.PangeoCertifiedGapWarning`. When the survivors hold no design, ``start`` is returned with the
    bound L (``search`` is ``"no_survivor_design"``). ``prepared`` (:func:`prepare`, on the same markets and
    settings) supplies the scorer and root LP instead of solving them again; its seconds are reported as
    ``lp_seconds``. ``borders`` and ``spend_gap`` (:func:`.columns.score_columns`) keep bordering markets out of
    opposite halves and each group's halves' spend within its tau when the root LP is solved here; a ``prepared``
    root carries its own.

    ``verbose`` (False by default, when nothing is emitted and no thread starts) logs, through this module's logger,
    each column-generation round, each stage as it ends and the result; and while a search runs, a line of its
    counters every ``columns.LOG_INTERVAL`` seconds from the exact path's watch thread (:class:`.columns._Watch`,
    through :mod:`.columns`' logger), naming its stage: the quick search, the proof search, POPMUSIC (whose counters
    are a subproblem tree's) and the certificate. The counters are read from ``progress``, or from an array of the
    solve's own. A ``verbose`` that is not a bool raises :class:`~mlsynth.exceptions.MlsynthConfigError`. The log
    changes nothing the solve returns (CLAUDE.md invariant 10)."""
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be True or False; got {verbose!r}.")
    args = (unit_indices, Ypre, max_size, start, min_pairs, objective, weights, cov, cov_scales, cov_weights,
            unit_weights, search_node_limit, popmusic_node_limit, certify_node_limit, max_columns, prepared, borders,
            spend_gap, (search_work_limit, popmusic_work_limit, certify_work_limit),
            vtree.check_threads("search_threads", search_threads))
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
              spend_gap, works, threads, progress, watch: Optional[columns._Watch]):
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
    cut, count = cutoff_for(scorer, root, z_start, int(cap))
    t2 = time.perf_counter()
    pool, sroot = survivors(scorer, root, threshold(root, cut) if count else -math.inf)
    if verbose:
        logger.info("survivors: %d of %d groups at cutoff %.10g (start design %.10g), %.1f s", len(pool),
                    scorer.groups, float(cut), float(z_start), time.perf_counter() - t2)
    info = dict(search="off", search_nodes=0, search_start=None, start_upper=float(_up(z_start)), search_work=0)
    hit = np.searchsorted(pool.full_rows, start_full) if len(pool) else np.zeros(0, np.int64)
    start_in = bool(len(pool)) and bool(np.all(hit < len(pool))) and bool(
        np.all(pool.full_rows[np.minimum(hit, max(len(pool) - 1, 0))] == start_full))
    start_rows = hit.astype(np.int64) if start_in else np.zeros(0, dtype=np.int64)
    best_rows, lower_surv, proved = None, None, False
    quick_rows = np.zeros(0, dtype=np.int64)
    if len(pool) and search_node_limit > 0:
        begin("quick search")
        quick = columns._search(pool, sroot, k, Q, min(int(cover.STREAMED_QUICK_LIMIT), search_node_limit),
                                progress=progress)
        info.update(search=quick["search"], search_nodes=quick["nodes"])
        quick_rows = np.asarray(quick["rows"], dtype=np.int64)
        if verbose:
            logger.info("quick search: %s, %d nodes", quick["search"], quick["nodes"])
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
                                             progress=progress, work_limit=search_work, threads=threads)
                info["search_nodes"] += found["nodes"]
                info["proof_work"] = found["work"]
                info["search_work"] += found["work"]
                info["second_search"] = found["stage"]
                best_rows = np.asarray(found["rows"], dtype=np.int64)
                if verbose:
                    logger.info("proof search: %s, %d nodes", found["search"], found["nodes"])
                if found["search"] == "proved":
                    lower_surv, proved = Fraction(found["lower"]), True
                    info["search"] = "proved"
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
                                            work_limit=certify_work, threads=threads)
                    info["search_nodes"] += cert["nodes"]
                    info["certify_work"] = cert["work"]
                    info["search_work"] += cert["work"]
                    info.update(certify_rounds=cert["rounds"], certify_nodes=cert["nodes"],
                                certify_fitted=cert["fitted"])
                    best_rows = np.asarray(cert["rows"], dtype=np.int64)
                    lower_surv = Fraction(cert["lower"])
                    proved = cert["search"] == "proved"
                    info["search"] = "proved" if proved else "certified"
                    if verbose:
                        logger.info("certificate: %s, %d rounds, %d nodes", cert["search"], cert["rounds"],
                                    cert["nodes"])
    if best_rows is None:
        chosen = list(start)
        upper = z_start
        z = math.fsum(float(g["score"]) for g in start)
        lower = L
    else:
        chosen = pool.candidates(best_rows)
        upper = sum((Fraction(float(pool.cost_up[j])) for j in best_rows), Fraction(0))
        z = math.fsum(float(pool.cost[j]) for j in best_rows)
        if upper > z_start:                                   # never worse than the start design
            chosen, upper, z = list(start), z_start, math.fsum(float(g["score"]) for g in start)
        lower = max(L, min(lower_surv, cut)) if lower_surv is not None else L
    lower = min(lower, upper)
    optimal = proved and lower_surv is not None and lower_surv <= cut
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
