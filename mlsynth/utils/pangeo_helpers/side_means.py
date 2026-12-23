"""The side-means start: the streamed path's first design, from the exact nearest neighbours of sets of markets.

The identity. Under ``ss_res`` and ``weighted``, with or without covariates, a group split into halves A and B costs

    c(A | B) = || m_A - m_B ||^2 ,    m_S = (sum_{p in S} u_p x_p) / (sum_{p in S} u_p),

the squared distance between the halves' unit-weighted mean rows, with x_p market p's row of
:func:`.strata.cost_rows` and u_p its unit weight (1 without weights). The scorer forms the gap
sum_p c_p a_p with c_p = u_p / U_A on half A and c_p = -u_p / U_B on half B (:mod:`.columns`, the batch scorer),
removes its mean (its weighted mean under ``weighted``) and adds, for each covariate, the weighted squared
standardized difference of the halves' means; :func:`.strata.cost_rows` lays out those terms as one row per market.
A group's cost is the least c(A | B) over its splits into halves of at most Q markets. Under ``r2`` the cost is a
ratio, and under ``supergeo_total`` a squared difference of sums, so neither is a distance between means; and with
``borders`` or a spend gap the scorer admits only some splits. Those arms keep the automatic strata's start
(:func:`applies`).

The candidates. The groups of least cost are therefore unions A u B of a set A of at most Q markets and a set B,
disjoint from it, whose mean row lies near A's. For every set A of 1 to Q markets and every size t, the start lists
the :data:`NEIGHBOURS` sets of t markets disjoint from A whose mean rows are nearest A's (:func:`nearest_sets`). The
candidate groups are the unions of each set with each set on its lists (:func:`candidate_groups`), and the arm's
scorer scores each one: its best split, with rigorous bounds on its cost.

The coordinates. With X - xbar = U S V' the SVD of the arm's rows centred over the markets, and d its numerical rank,
market p's principal coordinates are (x_p - xbar) V_d, and a set's are the u-weighted mean of its members'
(:func:`set_coordinates`; the projection is linear). Every difference x_a - x_b lies in the span of V_d, so
||m_A - m_B|| is the distance between the sets' coordinates: at most n - 1 coordinates carry every distance, and the
first ones carry the most of it.

The search. A k-d tree (Bentley, Commun. ACM 18 (1975) 509-517) per size class on the first :data:`TREE_DIMS`
coordinates, split at the median of its widest coordinate until a node holds at most :data:`LEAF` sets: the rule of
Friedman, Bentley and Finkel (ACM Trans. Math. Softw. 3 (1977) 209-226, p. 213), the key of largest spread as the
discriminator and the median as the partition. A query visits a node only while the squared distance from its point
to the node's box is below its current k-th distance: their bounds-overlap-ball test (p. 212), with the box of the
node's sets, which lies inside the node's cell, in place of the cell. The test needs only a dissimilarity that does not
decrease as any one coordinate difference grows and whose partial sum over a subset of the coordinates is at most the
whole (p. 217, eqs. 14-15), and the squared Euclidean distance is one. That box distance sums, over the tree's
coordinates alone, terms each no larger than the corresponding term of the distance to any set in the box, so it is a
lower bound on all of them, and a node skipped holds no set nearer than the k-th. A set in a leaf is dropped once its
partial sum reaches the k-th distance, by the same argument. So the lists are those of a search over every pair, and
``TREE_DIMS`` and ``LEAF`` change only the time. The sets are stored and queried in tree order, so a leaf's sets lie
together in memory and consecutive queries walk the same leaves.

Rounding. The distances decide only which groups enter the start's pool: the arm's scorer then scores each group with
rigorous bounds, the design's cost is the scorer's, and the streamed search that starts from the design is never worse
than it. No bound or certificate rests on these distances (CLAUDE.md invariant 9). They are summed from coordinate
differences, not from the expansion |a|^2 + |b|^2 - 2 a'b.

The design. Over the candidate pool, the reduced costs at the streamed root LP's duals (the root the streamed search
solves for the arm, once) give :func:`.cover.start_design` its windows, and its design is the start. When its windows
hold no design, a search over every candidate group, capped at :data:`.cover.START_NODE_LIMIT` nodes, finds one, and
POPMUSIC (:func:`.popmusic.improve`) lowers it with the arm's POPMUSIC budgets, its clusters by the arm's paths
centred over time, as the streamed search does when its proof stops. On the panels of
benchmarks/studies/supergeo/PANGEO_ROADMAP.md (phase 4d), where the first window held a design POPMUSIC changed its
cost by at most 1.5% and took 13 to 25 s, so it does not run there; where the windows held none it took the capped
search's design from 2.11, 0.91 and 1.84 to 1.51, 0.70 and 1.27, below the automatic strata's 1.92, 1.01 and 1.64.
When the capped search finds none too, :func:`start` returns None and the arm keeps the automatic strata's start.

A design from a widened window. The first window holds the groups of least reduced cost, and a design's cost is the
root LP's value plus its groups' reduced costs (:func:`.cover.start_design`), so a design found there lies near the
bound. When that window is proved to hold no design the window grows 4-fold at a time, and on arms whose markets
differ much in level it grows to hundreds of thousands of groups before one holds a design; the capped search then
returns the first design its depth-first order meets, with nothing tying it to the bound. On a simulated 60-market
arm at Q = 3 (a seasonal panel with AR(1) factors, seed 1, each market's level multiplied by a lognormal factor
exp(1.5 z), the largest 17.6 times the median), four windows are proved to hold none and the fifth, of 614,400
groups, gives a design 33.0% above the root bound where the optimum is 4.22% above it. So where
:func:`.cover.start_design` reports ``widened`` above 0, POPMUSIC's passes run on its design over clusters of at most
half the arm (``largest``), with the same budgets. On that arm the passes at 16 and 24 markets take the design to 4.62%
above the bound in 1.5 s, and the fit that follows proves the optimum in 174 s where it took 595 s (one core, the two
timed in turn).

Why half the arm. Past half the arm any two clusters share markets, and one cluster's re-cover is most of the arm's
problem, which the streamed proof that follows solves over the survivors with the arm's bound. On the arm above the
passes at every size below the arm's reach the optimum for 9 s more, and the fit that follows is no faster: its
stages cost by the count of survivors, which the last 0.4% of the bound lowers from 4.5 to 4.2 million. On another
arm of that panel (seed 2, exp(1.0 z)) the passes above half the arm took 95.8 s to lower the start from 9.5% to
8.1% above the bound, that arm's optimum, and the fit took 126 s where it took 77 s without them. Over nine such
arms of 52 and 60 markets the passes up to half the arm took 0.05 to 0.12 s on eight, whose designs they left as
found or lowered by 0.01% of the bound, and the 1.5 s above on the ninth; on three simulated arms of 89 markets
they took 5 to 57 s and lowered the start by 2 to 10% of the bound. Three other remedies were measured and left
out. A window balanced over the markets (the groups that rank first among their markets' groups by reduced cost,
alone or joined to the window of least reduced cost) in place of the 4-fold growth gave a better design on some
arms and none within the node cap on others, among them two of the three arms of 89 markets. Trying each market's
groups in order of reduced cost in the capped search, in place of cost, gave a better design on two of the nine
arms and a worse one on two, 107% above the bound on the arm above. POPMUSIC on every start, widened or not, is the
13 to 25 s above.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from math import comb
from typing import NamedTuple, Optional, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import columns, cover, popmusic, vtree
from .structures import SideMeansStartReport

try:  # numba is the optional ``fast`` extra; without it the same code runs as Python
    from numba import njit
    _NUMBA = True
except ImportError:  # pragma: no cover - the suite runs with numba installed
    _NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

#: Compiled code is cached on disk only under this module name (see :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.side_means"
_CACHE = __name__ == CANONICAL_NAME

logger = logging.getLogger(__name__)

#: The nearest sets listed for each set and each size: the one setting that changes the candidate pool.
NEIGHBOURS = 10
#: The coordinates the k-d tree splits on. The lists do not depend on it, only the time does.
TREE_DIMS = 4
#: The most sets in a leaf of the k-d tree. The lists do not depend on it, only the time does.
LEAF = 16

_OBJECTIVES = ("ss_res", "weighted")


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so
    the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # pragma: no cover - pytest's caplog installs a handler
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)


def applies(objective: str, borders, spend_gap) -> bool:
    """Whether a split's cost is the squared distance between its halves' mean rows, with every split admitted: the
    objectives ``ss_res`` and ``weighted`` (covariates and unit weights included), with no ``borders`` and no spend
    gap."""
    return objective in _OBJECTIVES and borders is None and spend_gap is None


# ---------------------------------------------------------------------------------------------------------- the sets

class SetTable(NamedTuple):
    """Every set of 1 to q of n markets, by size and then lexicographically.

    ``members`` holds each set's positions ascending, padded with -1 to q columns; ``sizes`` its size; ``masks`` its
    positions as bits of ceil(n / 64) words; ``bounds`` the first row of each size and the row count (q + 1
    entries). q is at most n."""

    n: int
    members: np.ndarray
    sizes: np.ndarray
    masks: np.ndarray
    bounds: np.ndarray


def set_table(n: int, q: int) -> SetTable:
    """Every set of 1 to ``min(q, n)`` of ``n`` markets (:class:`SetTable`)."""
    if n < 1 or q < 1:
        raise MlsynthConfigError(f"The side-means start needs at least one market and sets of at least one; got "
                                 f"n={n}, q={q}.")
    q = min(int(q), int(n))
    blocks, sizes = [], []
    for s in range(1, q + 1):
        c = comb(n, s)
        S = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), s)), dtype=np.int32,
                        count=c * s).reshape(c, s)
        pad = np.full((c, q), -1, dtype=np.int32)
        pad[:, :s] = S
        blocks.append(pad)
        sizes.append(np.full(c, s, dtype=np.int32))
    members, size = np.vstack(blocks), np.concatenate(sizes)
    masks = np.zeros((members.shape[0], (n + 63) // 64), dtype=np.uint64)
    for c in range(q):
        ok = np.flatnonzero(members[:, c] >= 0)
        v = members[ok, c].astype(np.int64)
        np.bitwise_or.at(masks, (ok, v // 64), np.left_shift(np.uint64(1), (v % 64).astype(np.uint64)))
    bounds = np.concatenate([[0], np.cumsum([comb(n, s) for s in range(1, q + 1)])]).astype(np.int64)
    return SetTable(int(n), members, size, masks, bounds)


def set_coordinates(X: np.ndarray, table: SetTable, unit_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Each set's unit-weighted mean row in the markets' principal coordinates, one row per set of ``table``.

    ``X`` is the arm's rows of the cost (:func:`.strata.cost_rows`), one per market; ``unit_weights`` the markets'
    weights, positive (1 without them). The coordinates are those of the SVD of the rows centred over the markets,
    the directions of singular value at most 1e-13 times the largest dropped; when every direction is dropped (every
    row equal), one coordinate of zeros."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] != table.n:
        raise MlsynthConfigError(f"The side-means start needs one row per market: got {X.shape[0]} rows for "
                                 f"{table.n} markets.")
    if not np.all(np.isfinite(X)):
        raise MlsynthDataError("The side-means start needs finite rows of the cost.")
    u = np.ones(table.n) if unit_weights is None else np.asarray(unit_weights, dtype=float)
    if u.shape != (table.n,) or not np.all(np.isfinite(u)) or not np.all(u > 0):
        raise MlsynthDataError("The side-means start needs unit weights that are positive and finite, one per market.")
    return set_means(principal_rows(X)[2], table, u)


def principal_rows(X: np.ndarray):
    """``(Xc, V, C)``: the rows centred over the markets, the right singular vectors of the directions kept (a view of
    numpy's ``Vt``, columns; None when every direction is dropped) and each market's principal coordinates
    ``C = Xc V`` (one column of zeros when none is kept). The product is taken on the view: its layout decides the
    order BLAS sums in, and :mod:`.set_join` bounds the rounding of these exact arrays."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    if Xc.shape[1] and np.any(Xc):
        _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
        d = int(np.count_nonzero(sv > sv[0] * 1e-13))
        V = Vt[:d].T
        return Xc, V, Xc @ V
    return Xc, None, np.zeros((X.shape[0], 1))


def set_means(C: np.ndarray, table: SetTable, u: np.ndarray) -> np.ndarray:
    """Each set's ``u``-weighted mean of the markets' coordinates ``C``, summed over its members in order."""
    P = np.zeros((table.members.shape[0], C.shape[1]))
    W = np.zeros(table.members.shape[0])
    for c in range(table.members.shape[1]):
        ok = table.members[:, c] >= 0
        m = table.members[ok, c]
        P[ok] += u[m, None] * C[m]
        W[ok] += u[m]
    return np.ascontiguousarray(P / W[:, None])


# ---------------------------------------------------------------------------------------------------- the tree search

def _build_tree(P: np.ndarray, bounds: np.ndarray, r: int, leaf: int):
    """A k-d tree per size class on the first ``r`` coordinates of ``P``: the permutation of the sets into tree order,
    each node's box (``lo``, ``hi``), its range of the permutation, its children (-1 at a leaf), each class's root, and
    the deepest node's depth."""
    perm, lo, hi, ns, ne, left, right, roots = [], [], [], [], [], [], [], []
    depth = 0
    for t in range(bounds.size - 1):
        order = np.arange(bounds[t], bounds[t + 1], dtype=np.int64)
        base = int(bounds[t])
        stack = [(0, order.size, -1, 0)]                 # (start, end, parent, depth); a parent's left child first
        while stack:
            s, e, parent, dep = stack.pop()
            me = len(ns)
            depth = max(depth, dep)
            pts = P[order[s:e], :r]
            ns.append(base + s), ne.append(base + e)
            lo.append(pts.min(axis=0)), hi.append(pts.max(axis=0))
            left.append(-1), right.append(-1)
            if parent < 0:
                roots.append(me)
            elif left[parent] < 0:
                left[parent] = me
            else:
                right[parent] = me
            if e - s > leaf:
                dim = int(np.argmax(hi[me] - lo[me]))
                m = (s + e) // 2
                sub = order[s:e]
                order[s:e] = sub[np.argpartition(P[sub, dim], m - s)]
                stack.append((m, e, me, dep + 1))        # popped second: the right child
                stack.append((s, m, me, dep + 1))        # popped first: the left child
        perm.append(order)
    return (np.concatenate(perm), np.ascontiguousarray(np.array(lo)), np.ascontiguousarray(np.array(hi)),
            np.array(ns, np.int64), np.array(ne, np.int64), np.array(left, np.int64), np.array(right, np.int64),
            np.array(roots, np.int64), depth)


@njit(cache=_CACHE, inline="always")
def _box(q, lo, hi, node, r):
    """The squared distance from the point ``q`` to the box of ``node`` over its first ``r`` coordinates."""
    s = 0.0
    for c in range(r):
        x = q[c]
        g = 0.0
        if x < lo[node, c]:
            g = lo[node, c] - x
        elif x > hi[node, c]:
            g = x - hi[node, c]
        s += g * g
    return s


@njit(cache=_CACHE)
def _search(Pp, maskp, perm, k, r, lo, hi, ns, ne, left, right, roots, stack_size, D, J):
    """Fill ``D`` and ``J`` (rows of the sets, ``(N, classes, k)``) with each set's k nearest disjoint sets of each
    class and their squared distances, ascending, padded with inf and -1. ``Pp`` and ``maskp`` are the coordinates and
    masks in tree order (``perm``), the order the queries are taken in."""
    dim = Pp.shape[1]
    words = maskp.shape[1]
    st = np.empty(stack_size, np.int64)
    sl = np.empty(stack_size)
    for oi in range(perm.size):
        a = perm[oi]
        q = Pp[oi]
        for t in range(roots.size):
            bd = D[a, t]
            bj = J[a, t]
            sp = 1
            st[0] = roots[t]
            sl[0] = 0.0
            while sp > 0:
                sp -= 1
                node = st[sp]
                if sl[sp] >= bd[k - 1]:
                    continue
                if left[node] < 0:
                    for ii in range(ns[node], ne[node]):
                        hit = False
                        for w in range(words):
                            if maskp[ii, w] & maskp[oi, w]:
                                hit = True
                                break
                        if hit:
                            continue
                        thr = bd[k - 1]
                        d = 0.0
                        for c in range(dim):
                            x = q[c] - Pp[ii, c]
                            d += x * x
                            if d >= thr:
                                break
                        if d < thr:
                            i = k - 1
                            while i > 0 and bd[i - 1] > d:
                                bd[i] = bd[i - 1]
                                bj[i] = bj[i - 1]
                                i -= 1
                            bd[i] = d
                            bj[i] = perm[ii]
                else:
                    lc, rc = left[node], right[node]
                    dl, dr = _box(q, lo, hi, lc, r), _box(q, lo, hi, rc, r)
                    if dl <= dr:                         # the nearer child on top: searched first
                        st[sp], sl[sp], st[sp + 1], sl[sp + 1] = rc, dr, lc, dl
                    else:
                        st[sp], sl[sp], st[sp + 1], sl[sp + 1] = lc, dl, rc, dr
                    sp += 2


class SetGeometry(NamedTuple):
    """An arm's sets, their coordinates and one k-d tree per size class, built once (:func:`set_geometry`) and read
    by the side-means start and by :mod:`.set_join` (CLAUDE.md invariant 12).

    ``perm`` takes tree order to rows of ``table``; ``P``, ``masks`` and ``members`` are the sets' coordinates, bit
    masks and members in tree order; ``lo``, ``hi``, ``ns``, ``ne``, ``left``, ``right``, ``roots`` and ``depth`` are
    :func:`_build_tree`'s; ``r`` the coordinates the tree splits on and ``leaf`` its leaf size."""

    table: SetTable
    perm: np.ndarray
    P: np.ndarray
    masks: np.ndarray
    members: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    ns: np.ndarray
    ne: np.ndarray
    left: np.ndarray
    right: np.ndarray
    roots: np.ndarray
    depth: int
    r: int
    leaf: int


def set_geometry(P: np.ndarray, table: SetTable, *, tree_dims: int = TREE_DIMS, leaf: int = LEAF) -> SetGeometry:
    """The sets of ``table`` at coordinates ``P`` (:func:`set_coordinates`) in tree order, with their trees."""
    for name, v in (("tree_dims", tree_dims), ("leaf", leaf)):
        if isinstance(v, bool) or int(v) != v or v < 1:
            raise MlsynthConfigError(f"The side-means search needs {name} of at least 1; got {v!r}.")
    P = np.ascontiguousarray(P, dtype=float)
    r = min(int(tree_dims), P.shape[1])
    perm, lo, hi, ns, ne, left, right, roots, depth = _build_tree(P, table.bounds, r, int(leaf))
    return SetGeometry(table, perm, np.ascontiguousarray(P[perm]), np.ascontiguousarray(table.masks[perm]),
                       np.ascontiguousarray(table.members[perm].astype(np.int64)), lo, hi, ns, ne, left, right, roots,
                       int(depth), r, int(leaf))


def nearest_sets_of(geo: SetGeometry, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`nearest_sets` over a :class:`SetGeometry` already built."""
    if isinstance(k, bool) or int(k) != k or k < 1:
        raise MlsynthConfigError(f"The side-means search needs k of at least 1; got {k!r}.")
    N, classes = geo.table.members.shape[0], geo.table.bounds.size - 1
    D = np.full((N, classes, int(k)), np.inf)
    J = np.full((N, classes, int(k)), -1, dtype=np.int64)
    _search(geo.P, geo.masks, geo.perm, int(k), geo.r, geo.lo, geo.hi, geo.ns, geo.ne, geo.left, geo.right,
            geo.roots, 2 * geo.depth + 2, D, J)
    return J, D


def nearest_sets(P: np.ndarray, table: SetTable, k: int, *, tree_dims: int = TREE_DIMS,
                 leaf: int = LEAF) -> Tuple[np.ndarray, np.ndarray]:
    """Each set's ``k`` nearest sets of each size disjoint from it, by the squared distance between rows of ``P``
    (:func:`set_coordinates`): ``(J, D)``, rows of ``table`` and their squared distances, each ``(sets, sizes, k)``,
    ascending, padded with -1 and inf where a size has fewer than ``k`` disjoint sets. Exact: the module docstring
    gives the argument; ``tree_dims`` and ``leaf`` change only the time."""
    return nearest_sets_of(set_geometry(P, table, tree_dims=tree_dims, leaf=leaf), k)


# ------------------------------------------------------------------------------------------------ the candidate groups

@njit(cache=_CACHE)
def _unions(J, masks):
    """The union of each set with each set on its lists, as bit masks (with repeats)."""
    N, C, k = J.shape
    count = 0
    for a in range(N):
        for t in range(C):
            for i in range(k):
                if J[a, t, i] >= 0:
                    count += 1
    W = masks.shape[1]
    U = np.empty((count, W), np.uint64)
    p = 0
    for a in range(N):
        for t in range(C):
            for i in range(k):
                b = J[a, t, i]
                if b >= 0:
                    for w in range(W):
                        U[p, w] = masks[a, w] | masks[b, w]
                    p += 1
    return U


@njit(cache=_CACHE)
def _members(U, width):
    """Each mask's positions ascending, padded with -1 to ``width`` columns."""
    G, W = U.shape
    out = np.full((G, width), -1, np.int32)
    for g in range(G):
        c = 0
        for w in range(W):
            x = U[g, w]
            for i in range(64):
                if (x >> np.uint64(i)) & np.uint64(1):
                    out[g, c] = 64 * w + i
                    c += 1
    return out


@njit(cache=_CACHE)
def _ranks(members, n, B, offset):
    """:func:`.columns.column_index` of each row: the groups of fewer markets first, then the lexicographic rank
    among groups of its size, C(n, m) - 1 - sum_i C(n - 1 - g_i, m - i) (the combinatorial number system)."""
    G, width = members.shape
    out = np.empty(G, np.int64)
    for j in range(G):
        m = 0
        while m < width and members[j, m] >= 0:
            m += 1
        r = B[n, m] - 1
        for i in range(m):
            r -= B[n - 1 - members[j, i], m - i]
        out[j] = offset[m] + r
    return out


def group_rows(members: np.ndarray, n: int) -> np.ndarray:
    """The row of each group (ascending positions, padded with -1) in a complete pool of ``n`` markets:
    :func:`.columns.column_index`, computed in one compiled pass."""
    M = np.ascontiguousarray(members, dtype=np.int64)
    valid = M >= 0
    if M.ndim != 2 or (M.shape[1] > 1 and (np.any(valid[:, 1:] & ~valid[:, :-1])
                                           or np.any((M[:, 1:] <= M[:, :-1]) & valid[:, 1:]))) or np.any(M >= n):
        raise MlsynthConfigError("Group rows must list ascending positions below n, padded with -1 at the end.")
    width = M.shape[1]
    B = np.zeros((n + 1, width + 1), dtype=np.int64)
    for a in range(n + 1):
        for b in range(width + 1):
            B[a, b] = comb(a, b)
    offset = np.zeros(width + 1, dtype=np.int64)
    for m in range(3, width + 1):
        offset[m] = offset[m - 1] + comb(n, m - 1)
    return _ranks(M, int(n), B, offset)


def candidate_groups(J: np.ndarray, table: SetTable, n: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    """The unions of each set with each set on its lists (:func:`nearest_sets`), once each: ``(members, rows)``, the
    groups' ascending positions padded with -1 to ``width`` columns (int32, the pool's layout) and their rows of the
    complete pool (:func:`group_rows`), sorted by row."""
    U = _unions(np.ascontiguousarray(J, dtype=np.int64), table.masks)
    U = np.unique(U, axis=0) if U.shape[0] else U
    G = _members(np.ascontiguousarray(U), int(width))
    rows = group_rows(G, n)
    o = np.argsort(rows, kind="stable")
    return np.ascontiguousarray(G[o]), rows[o]


# ----------------------------------------------------------------------------------------------------------- the start

def _score(G: np.ndarray, scorer) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each group's cost, its rigorous bounds and its chosen split (a bit mask over the row's positions), from the
    arm's scorer: :func:`.columns._score_pass` on the rows."""
    o = columns._run_kernel(columns._MODE_ROWS, np.ascontiguousarray(G, dtype=np.int64), G.shape[1], *scorer.args)
    return o[8], o[9], o[10], np.asarray(o[11], dtype=np.int32)


def _limit(name: str, value, default: int) -> int:
    """``value`` as a node limit: ``default`` when None, else a non-negative int; anything else raises."""
    if value is None:
        return int(default)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise MlsynthConfigError(f"{name} must be a non-negative integer; got {value!r}.")
    return int(value)


def start(prepared, X: np.ndarray, paths: np.ndarray, unit_weights: Optional[np.ndarray] = None, *,
          popmusic_node_limit: Optional[int] = None, popmusic_work_limit: Optional[int] = None,
          verbose: bool = False):
    """The side-means start of the arm whose streamed root LP is ``prepared`` (:func:`.streamed.prepare`):
    ``(chosen, report)``, ``chosen`` the design as :meth:`.columns.ColumnPool.candidates` gives groups, or None when
    no search over the candidate pool finds a design; ``report`` a :class:`.SideMeansStartReport`.

    ``X`` holds the arm's rows of the cost (:func:`.strata.cost_rows`) and ``paths`` its pretest paths, one row per
    market in the arm's order, and ``unit_weights`` the markets' weights in that order, as the scorer uses them.
    ``popmusic_node_limit`` and ``popmusic_work_limit`` are POPMUSIC's budgets where it runs
    (:data:`.cover.POPMUSIC_NODE_LIMIT` and no work limit when None; a node limit of 0 skips it): on the capped
    search's design at every cluster size, and on a design from a widened window at clusters of at most half the
    arm. The module docstring gives the method; ``verbose`` logs each stage through this module's logger."""
    if verbose:
        _ensure_handler()
    t0 = time.perf_counter()
    scorer, root, k = prepared.scorer, prepared.root, prepared.k
    n, Q, width = scorer.n, scorer.max_size, scorer.width
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] != n:
        raise MlsynthConfigError(f"The side-means start needs one row of the cost per market of the arm: got "
                                 f"{X.shape[0]} rows for {n} markets.")
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or paths.shape[0] != n:
        raise MlsynthConfigError(f"The side-means start needs one row of paths per market of the arm: got "
                                 f"{paths.shape[0] if paths.ndim else 0} rows for {n} markets.")
    if not np.all(np.isfinite(paths)):
        raise MlsynthDataError("The side-means start needs finite paths.")
    pm_nodes = _limit("popmusic_node_limit", popmusic_node_limit, cover.POPMUSIC_NODE_LIMIT)
    pm_work = vtree.check_work_limit("popmusic_work_limit", popmusic_work_limit)
    # The set join (set_join.py) builds these sets, coordinates and trees from the same rows when it prices the
    # arm's root LP; they are read here, not built twice (CLAUDE.md invariant 12).
    joined = scorer.join() if unit_weights is None else None
    if joined is not None:
        sets = joined.sets
    else:
        table = set_table(n, Q)
        sets = set_geometry(set_coordinates(X, table, unit_weights), table)
    table = sets.table
    if verbose:
        logger.info("side-means start: %d sets of 1 to %d markets, %d coordinates%s, %.2f s", table.members.shape[0],
                    table.members.shape[1], sets.P.shape[1], ", the set join's" if joined is not None else "",
                    time.perf_counter() - t0)
    J, _ = nearest_sets_of(sets, NEIGHBOURS)
    if verbose:
        logger.info("side-means start: nearest sets, %d of each size per set, %.2f s", NEIGHBOURS,
                    time.perf_counter() - t0)
    G, rows = candidate_groups(J, table, n, width)
    cost, lo, up, side = _score(G, scorer)
    pool = columns.ColumnPool(scorer.unit_indices, G, cost, side, False, lo, up, full_rows=rows)
    rc = np.asarray(columns._rc_lower(pool, root.pi, root.sigma), dtype=float)
    sroot = columns.RootLP(root.pi, root.sigma, rc, root.bound, root.lp_value, root.rounds, root.pool_size)
    if verbose:
        logger.info("side-means start: %d candidate groups scored, %.2f s", len(pool), time.perf_counter() - t0)
    found = cover.start_design(pool, sroot, k, Q)
    design, found_by, nodes, widened = found.rows, "start_design", int(found.nodes), int(found.widened)
    if verbose:
        logger.info("side-means start: windows, %s, %d nodes, window growths: %d, %.2f s", found.status, nodes,
                    widened, time.perf_counter() - t0)
    # POPMUSIC runs on a design from a widened window, over clusters of at most half the arm, and on the capped
    # search's design, at every cluster size.
    run_pm, largest = widened > 0, n // 2
    if not design.size:
        # The windows hold no design: one search over every candidate group, capped as the start's searches are.
        res = cover.search(pool, sroot, np.arange(len(pool)), k, Q, np.inf, cover.START_NODE_LIMIT)
        design, found_by, nodes = res.rows, "capped_search", nodes + int(res.nodes)
        run_pm, largest = True, None
        if verbose:
            logger.info("side-means start: capped search, %s, %d nodes, %.2f s", res.status, res.nodes,
                        time.perf_counter() - t0)
    pm_start, pm_spent = None, 0
    if run_pm and design.size and pm_nodes > 0:
        pm = popmusic.improve(pool, sroot, k, Q, design, paths - paths.mean(axis=1, keepdims=True), pm_nodes,
                              work_limit=pm_work, largest=largest)
        pm_start = math.fsum(float(pool.cost[j]) for j in design)
        design, pm_spent = np.asarray(pm["rows"], dtype=np.int64), int(pm["nodes"])
        if verbose:
            logger.info("side-means start: POPMUSIC over clusters %s, %.10g -> %.10g, %d nodes, %.2f s",
                        "of every size below the arm's" if largest is None else f"of at most {largest} markets",
                        pm_start, math.fsum(float(pool.cost[j]) for j in design), pm_spent, time.perf_counter() - t0)
    report = dict(sets=int(table.members.shape[0]), coordinates=int(sets.P.shape[1]), neighbours=int(NEIGHBOURS),
                  groups=int(len(pool)), search_nodes=nodes, popmusic_start=pm_start, popmusic_nodes=pm_spent,
                  widened=widened)
    if not design.size:
        if verbose:
            logger.info("side-means start: no design over the candidate groups (%d nodes), %.2f s", nodes,
                        time.perf_counter() - t0)
        return None, SideMeansStartReport(**report, design_found=False, found_by=None, cost=None,
                                          seconds=time.perf_counter() - t0)
    chosen = pool.candidates(design)
    z = math.fsum(float(g["score"]) for g in chosen)
    if verbose:
        logger.info("side-means start: design %.10g, %d groups, %d nodes, %.2f s", z, len(chosen), nodes,
                    time.perf_counter() - t0)
    return chosen, SideMeansStartReport(**report, design_found=True, found_by=found_by, cost=z,
                                        seconds=time.perf_counter() - t0)
