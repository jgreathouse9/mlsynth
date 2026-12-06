"""POPMUSIC over a PANGEO design: the incumbent improved by exact re-covers of clusters of its groups.

The exact path's start design (:func:`.columns.solve_exact`) can sit far above the optimum: at 120 geos and Q = 2 it
was 11.6% above the best design known. :func:`improve` lowers it before the proof, and lowers the proof's design
again before the certify rounds when the proof stops at its cap with a different one. In each pass every group of
the design seeds one cluster (:func:`cluster`): the seed and the groups nearest it by the centroid of their markets'
centred paths, while the cluster holds at most ``dim`` markets. The seeds are drawn at random from the groups that
have not seeded a cluster at this size. Each cluster's markets are re-covered exactly: the volume-bound tree
(:func:`.vtree.search`) from the arm root's duals on those markets, searching below the cluster's own rigorous upper
bound, with as many groups as the rest of the design leaves short of the floor k, over the groups inside them
(:func:`subproblem`) whose reduced cost at those duals that bound cannot exclude (:func:`_kept`). The groups left out
are in no cover below the bound, so a tree run to its proof finds a cover in the same cases, at the same upper bound,
as over every group inside the cluster. A cover found there replaces the cluster's groups, its upper bound is below
theirs, so the design's bound never rises, and the groups it brings in seed clusters of their own in the same pass.
They join the design in row order, so the clusters drawn after it depend on the cover found and not on the order a
tree reached its groups, which changes with the groups a tree is handed and the order it visits them.
A cluster searched before at the same floor with no cover taken is not searched again: its tree would give the same
answer, in at most the nodes it spent. ``dim`` starts at ``alpha`` and grows by ``delta`` after each pass, while it
is below the arm's size, and every tree draws on one node budget, so the result is the same on every machine.

The schedule is Algorithm 1 of Bijiga, Warwicker and Rebennack ("Branch-and-Cut POPMUSIC for the Electric Vehicle
Routing Problem With Time Windows", Networks 2026, doi:10.1002/net.70072, p. 12), with a design's groups in place of
routes, the centroid of a group's paths in place of a route's centre of gravity (their eq. 53, p. 11), and the volume
tree in place of their branch and cut. Their passes partition the routes into disjoint clusters, one subproblem each
(section 3.3, p. 11); here every group seeds one, so a pass's clusters overlap. With disjoint clusters a pass at
``dim`` markets forms about n / dim of them, one at 72 markets of 120, while the 30 groups of a 120-market Q = 2 design
seed up to 30 distinct ones. The method is POPMUSIC (partial optimisation metaheuristic under special intensification
conditions), which they cite to Essays and Surveys in Metaheuristics (Springer, 2002), pp. 613-629.

Measured single-threaded with every default. On a 120-geo Q = 2 seasonal arm the 12 million node budget runs out
inside the pass at 104 markets, at 9.0026 from the start design's 10.0328. Clusters of 16 to 56 markets improve
nothing there, and the first covers are taken at 64. On a 120-market Q = 2 arm of the Masini and Medeiros retail panel
it ends at 1,028,211.85 after 139,570 nodes, and the skip passes over 207 repeated clusters. On six 75-airport Q = 2
arms it reaches the optimum, and on those arms and two 48-market Masini arms, handing each tree every group inside its
cluster searches the same clusters and takes the same covers, in 1.2 times the time.
When the seeds replaced the disjoint partition, before the filter and the row order, the partition ended the seasonal
arm at 9.1238 within the same budget and needed 20.6 million nodes to reach 8.9927, the seeds reached 8.9914, and both
ended the Masini arm at the same design; the seeds placed 1.48 times the partition's nodes on the airport arms, and
without the skip 1.41 times their own on the Masini arm. Returning the groups a cover keeps to the seeds as well
reached 8.9280 on the seasonal arm, but on one airport arm placed 2.2 times these seeds' nodes and took 10.6 times as
long. No cluster is the whole arm: that would be the capped proof again.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence

import numpy as np

from ...exceptions import MlsynthConfigError
from . import columns, vtree

try:  # numba is the optional ``fast`` extra, as for :mod:`.cover`
    from numba import njit
except ImportError:  # pragma: no cover - the suite runs with numba installed
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

#: Compiled code is cached on disk only under this module name (see :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.popmusic"
_CACHE = __name__ == CANONICAL_NAME

ALPHA = 16              # markets in a cluster at the first pass
DELTA = 8               # markets a cluster grows by
SUB_LIMIT = 2_000_000   # nodes one subproblem's tree may place
SEED = 0                # the generator of the clusters' seeds, fixed so the design is reproducible


@njit(cache=_CACHE)
def _enumerate(U, n, Q, B):  # pragma: no cover - compiled; checked through rows_within
    """Every group of 2 to min(2Q, |U|) of the ascending markets U: its row of a complete pool of n units (the groups
    of fewer units first, then the lexicographic rank, :func:`.columns.column_index`) and its members as positions
    into U, padded with -1. ``B[a, b]`` is the binomial coefficient a choose b."""
    nu = U.size
    top = min(2 * Q, nu)
    total = 0
    for m in range(2, top + 1):
        total += B[nu, m]
    rows = np.empty(total, dtype=np.int64)
    mem = -np.ones((total, max(top, 0)), dtype=np.int64)
    c = np.empty(max(top, 1), dtype=np.int64)
    out = 0
    base = 0
    for m in range(2, top + 1):
        for i in range(m):
            c[i] = i
        while True:
            idx = base
            prev = -1
            for i in range(m):
                g = U[c[i]]
                for j in range(prev + 1, g):
                    idx += B[n - 1 - j, m - 1 - i]
                prev = g
                mem[out, i] = c[i]
            rows[out] = idx
            out += 1
            i = m - 1
            while i >= 0 and c[i] == nu - m + i:
                i -= 1
            if i < 0:
                break
            c[i] += 1
            for j in range(i + 1, m):
                c[j] = c[j - 1] + 1
        base += B[n, m]
    return rows, mem


def _binomials(n: int, top: int) -> np.ndarray:
    """``(n + 1, top + 1)`` binomial coefficients in int64."""
    B = np.zeros((n + 1, top + 1), dtype=np.int64)
    for a in range(n + 1):
        for b in range(min(a, top) + 1):
            B[a, b] = math.comb(a, b)
    return B


def rows_within(units, n: int, Q: int):
    """The rows of a complete pool of ``n`` units (:func:`.columns.column_index`) of every group of 2 to
    min(2Q, |units|) of the ascending positions ``units``, ascending by size and then lexicographically, and their
    members as positions into ``units`` padded with -1: ``(rows, members)``."""
    U = np.ascontiguousarray(np.asarray(units, dtype=np.int64))
    top = min(2 * int(Q), U.size)
    if top < 2:
        return np.zeros(0, dtype=np.int64), np.zeros((0, max(top, 0)), dtype=np.int64)
    return _enumerate(U, int(n), int(Q), _binomials(int(n), top))


def subproblem(pool, units, Q: int):
    """The groups of ``pool`` inside the ascending positions ``units``, as a pool over positions into ``units`` with
    the arm pool's costs, bounds and splits: ``(sub, rows)``, ``rows`` their rows of ``pool``. A pool of some of the
    arm's groups (``pool.full_rows`` set, :func:`.streamed.survivors`) gives the groups inside ``units`` it holds."""
    U = np.asarray(units, dtype=np.int64)
    rows, mem = rows_within(U, int(pool.unit_indices.size), Q)
    if pool.full_rows is not None:
        at = np.minimum(np.searchsorted(pool.full_rows, rows), max(len(pool) - 1, 0))
        hit = pool.full_rows[at] == rows if len(pool) else np.zeros(rows.size, dtype=bool)
        rows, mem = at[hit], mem[hit]
    sub = columns.ColumnPool(np.arange(U.size), mem, pool.cost[rows], pool.side_a[rows], True,
                             pool.cost_lo[rows], pool.cost_up[rows])
    return sub, rows


def cluster(centroids: np.ndarray, sizes: Sequence[int], seed: int, dim: int) -> List[int]:
    """One cluster of a design's groups (their indices): the group ``seed``, then the others in order of squared
    distance of their centroid from its (ties by index), each joining when the cluster's markets stay within ``dim``
    and passed over otherwise, until it holds ``dim`` markets or none remain. A seed larger than ``dim`` stands
    alone."""
    C = np.asarray(centroids, dtype=float)
    d = np.sum((C - C[seed]) ** 2, axis=1)
    pick, used = [int(seed)], int(sizes[seed])
    for g in np.argsort(d, kind="mergesort"):
        if used >= dim:
            break
        g = int(g)
        if g == seed or used + int(sizes[g]) > dim:
            continue
        pick.append(g)
        used += int(sizes[g])
    return pick


def _key(groups: Sequence[int], floor: int):
    """A searched cluster's identity: its groups (rows of the pool, in any order) and the floor its tree kept."""
    return frozenset(int(j) for j in groups), int(floor)


@dataclass(frozen=True)
class _Duals:
    """The arm root's cover duals on a subproblem's markets, with no group-count dual: the form vtree.search reads."""

    pi: np.ndarray
    sigma: float = 0.0


def _count(name: str, value, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < least:
        raise MlsynthConfigError(f"POPMUSIC {name} must be an integer of at least {least}; got {value!r}.")
    return int(value)


def _upper(pool, rows) -> Fraction:
    """A design's rigorous upper bound: the sum of its groups' cost_up, in rationals."""
    return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))


def _kept(sub, pi: np.ndarray, upper: Fraction) -> np.ndarray:
    """The rows of the subproblem ``sub`` that a cover costing at most ``upper`` can hold: those whose reduced cost
    at the duals ``pi`` (no group-count dual) is at most ``upper`` less the Lagrangian bound there, both rigorous
    lower bounds (:func:`.columns.lagrangian_bound`). A cover holding a group of positive reduced cost costs at least
    the bound plus that reduced cost, so a group withheld is in no cover at or below ``upper``, for any duals."""
    L, rc = columns.lagrangian_bound(sub, pi, 0.0, 1)
    return np.flatnonzero(rc <= columns._up(upper - Fraction(L))).astype(np.int64)


def improve(pool, root, k: int, Q: int, rows: Sequence[int], paths: np.ndarray, node_limit: int, *,
            alpha: Optional[int] = None, delta: Optional[int] = None, sub_limit: Optional[int] = None,
            seed: Optional[int] = None, progress: Optional[np.ndarray] = None) -> dict:
    """POPMUSIC from the design ``rows`` (rows of the complete ``pool``, an exact cover with at least ``k`` groups),
    as in the module docstring, its clusters by the centroids of ``paths`` (the arm's paths, one row a position of
    ``pool.unit_indices``, centred), its trees placing at most ``node_limit`` groups in all and ``sub_limit`` each.
    ``alpha``, ``delta``, ``sub_limit`` and ``seed`` are the module's constants when None.

    Returns ``rows`` (the design, int64), ``upper`` (its rigorous upper bound, a Fraction, at most the start's),
    ``start_upper``, ``passes`` (one a size), ``subproblems`` (trees run), ``skipped`` (clusters not searched again),
    ``improved`` (covers taken), ``nodes``, ``seconds`` and ``trace``, one ``(dim, subproblems, improved, nodes)`` a
    pass. ``progress`` (:func:`.cover.new_progress`) receives every tree's counts."""
    t0 = time.perf_counter()
    if isinstance(node_limit, bool) or not isinstance(node_limit, (int, np.integer)) or node_limit < 0:
        raise MlsynthConfigError(f"POPMUSIC node_limit must be a non-negative integer; got {node_limit!r}.")
    alpha = _count("alpha", ALPHA if alpha is None else alpha, 2)
    delta = _count("delta", DELTA if delta is None else delta, 1)
    sub_limit = _count("sub_limit", SUB_LIMIT if sub_limit is None else sub_limit, 1)
    n = int(pool.unit_indices.size)
    P = np.asarray(paths, dtype=float)
    pi = np.asarray(root.pi, dtype=float)
    design = [int(j) for j in rows]
    start = _upper(pool, design)
    rng = np.random.default_rng(SEED if seed is None else seed)
    units = lambda j: [int(u) for u in pool.members[j] if u >= 0]  # noqa: E731
    left = int(node_limit)
    passes = subs = skipped = taken = nodes = 0
    dim = alpha
    trace = []
    searched = set()            # clusters searched at a floor with no cover taken: the same search finds none again
    while dim < n and left > 0:
        passes += 1
        tried, changed, subs0, nodes0 = set(), 0, subs, nodes
        while left > 0:
            untried = [i for i, j in enumerate(design) if j not in tried]
            if not untried:
                break
            at = untried[int(rng.integers(len(untried)))]
            tried.add(design[at])
            cent = np.array([P[units(j)].mean(axis=0) for j in design])
            part = cluster(cent, [len(units(j)) for j in design], at, dim)
            if len(part) < 2:
                continue
            groups = [design[i] for i in part]
            floor = max(int(k) - (len(design) - len(groups)), 1)
            key = _key(groups, floor)
            if key in searched:
                skipped += 1
                continue
            U = sorted(u for j in groups for u in units(j))
            sub, srows = subproblem(pool, U, Q)
            old = _upper(pool, groups)
            best = columns._up(old)
            res = vtree.search(sub, _Duals(pi[U]), _kept(sub, pi[U], Fraction(best)), floor, best,
                               min(left, sub_limit), progress=progress)
            subs += 1
            nodes += int(res.nodes)
            left -= int(res.nodes)
            new = sorted(int(j) for j in srows[res.rows])     # row order: the run follows the covers
            if new and _upper(pool, new) < old:
                inside = set(part)
                design = [j for i, j in enumerate(design) if i not in inside] + new
                changed += 1
            else:
                searched.add(key)
        taken += changed
        trace.append((dim, subs - subs0, changed, nodes - nodes0))
        dim += delta
    return dict(rows=np.asarray(design, dtype=np.int64), upper=_upper(pool, design), start_upper=start,
                passes=passes, subproblems=subs, skipped=skipped, improved=taken, nodes=nodes,
                seconds=time.perf_counter() - t0, trace=trace)
