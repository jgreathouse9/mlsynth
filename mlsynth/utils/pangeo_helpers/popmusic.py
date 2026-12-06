"""POPMUSIC over a PANGEO design: the incumbent improved by exact re-covers of clusters of its groups.

The exact path's start design (:func:`.columns.solve_exact`) can sit far above the optimum: at 120 geos and Q = 2 it
was 11.6% above the best design known. :func:`improve` lowers it before the proof, at clusters of at most two thirds
of the arm (:data:`STOP`), and after a proof stopped by its cap it resumes on the proof's design at the larger sizes
with the nodes the first run left, so a proof that proves does not wait on them. In each pass every group of
the design seeds one cluster (:func:`cluster`): the seed and the groups nearest it by the centroid of their markets'
centred paths, while the cluster holds at most ``dim`` markets. The seeds are drawn at random from the groups that
have not seeded a cluster at this size. Each cluster's markets are re-covered exactly: the volume-bound tree
(:func:`.vtree.search`) over every group inside them (:func:`subproblem`), from the arm root's duals on those markets,
searching below the cluster's own rigorous upper bound, with as many groups as the rest of the design leaves short of
the floor k. A cover found there replaces the cluster's groups, its upper bound is below theirs, so the design's
bound never rises, and the groups it brings in seed clusters of their own in the same pass. A cluster searched before
at the same floor with no cover taken is not searched again: its tree would give the same answer, in at most the
nodes it spent. ``dim`` starts at ``alpha`` and grows by ``delta`` after each pass, while it is below the arm's size
(and, given a stop, at most the stop times that size after the first pass), and every tree draws on one node budget,
so the result is the same on every machine.

The schedule is Algorithm 1 of Bijiga, Warwicker and Rebennack ("Branch-and-Cut POPMUSIC for the Electric Vehicle
Routing Problem With Time Windows", Networks 2026, doi:10.1002/net.70072, p. 12), with a design's groups in place of
routes, the centroid of a group's paths in place of a route's centre of gravity (their eq. 53, p. 11), and the volume
tree in place of their branch and cut. Their passes partition the routes into disjoint clusters, one subproblem each
(section 3.3, p. 11); here every group seeds one, so a pass's clusters overlap. With disjoint clusters a pass at
``dim`` markets forms about n / dim of them, one at 72 markets of 120, while the 30 groups of a 120-market Q = 2 design
seed up to 30 distinct ones. The method is POPMUSIC (partial optimisation metaheuristic under special intensification
conditions), which they cite to Essays and Surveys in Metaheuristics (Springer, 2002), pp. 613-629.

Measured single-threaded with every default. On a 120-geo Q = 2 seasonal arm the 12 million node budget runs out
inside the pass at 96 markets, at 8.9914 from the start design's 10.0328; the disjoint partition this replaced ended at
9.1238 within the same budget, and needed 20.6 million nodes to reach 8.9927. Clusters of 16 to 56 markets improve
nothing there, and the first covers are taken at 64. On a 120-market Q = 2 arm of the Masini and Medeiros retail panel
both end at the same design (1,028,211.85), the seeds after 145,515 nodes and the partition after 132,537; the skip
passes over 208 repeated clusters, and without it the seeds placed 204,981 nodes. On seven 75-airport Q = 2 arms both
reach the optimum from every start design, the seeds placing 1.48 times the partition's nodes. Returning the groups a
cover keeps to the seeds as well reached 8.9280 on the seasonal arm, but on one airport arm placed 2.2 times these
seeds' nodes and took 10.6 times as long. No cluster is the whole arm: that would be the capped proof again.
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
#: The run on the proof's start passes only at sizes of at most this fraction of the arm (after its first size),
#: and leaves the larger sizes, with the nodes it did not place, to the run after a capped proof
#: (:func:`.columns.solve_exact`). None runs every size there.
STOP: Optional[Fraction] = Fraction(2, 3)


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


def _fraction(name: str, value) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)) or not 0 < value <= 1:
        raise MlsynthConfigError(f"POPMUSIC {name} must be a number in (0, 1]; got {value!r}.")
    return Fraction(value)


def _upper(pool, rows) -> Fraction:
    """A design's rigorous upper bound: the sum of its groups' cost_up, in rationals."""
    return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))


def improve(pool, root, k: int, Q: int, rows: Sequence[int], paths: np.ndarray, node_limit: int, *,
            alpha: Optional[int] = None, delta: Optional[int] = None, sub_limit: Optional[int] = None,
            seed: Optional[int] = None, progress: Optional[np.ndarray] = None, stop=None,
            start_dim: Optional[int] = None) -> dict:
    """POPMUSIC from the design ``rows`` (rows of the complete ``pool``, an exact cover with at least ``k`` groups),
    as in the module docstring, its clusters by the centroids of ``paths`` (the arm's paths, one row a position of
    ``pool.unit_indices``, centred), its trees placing at most ``node_limit`` groups in all and ``sub_limit`` each.
    ``alpha``, ``delta``, ``sub_limit`` and ``seed`` are the module's constants when None.

    The passes start at ``start_dim`` markets (an integer of at least ``alpha``; ``alpha`` when None). With ``stop``
    (an int, float or Fraction in (0, 1]), a pass after the first runs only at a size of at most ``stop`` times the
    arm's size, compared exactly; the first runs whatever the stop.

    Returns ``rows`` (the design, int64), ``upper`` (its rigorous upper bound, a Fraction, at most the start's),
    ``start_upper``, ``passes`` (one a size), ``subproblems`` (trees run), ``skipped`` (clusters not searched again),
    ``improved`` (covers taken), ``nodes``, ``seconds``, ``trace``, one ``(dim, subproblems, improved, nodes)`` a
    pass, ``start_dim`` (the first size) and ``next_dim``, the size the next pass would run at: at least the arm's
    size when every size ran, and below it when the stop or the budget ended the run. ``progress``
    (:func:`.cover.new_progress`) receives every tree's counts."""
    t0 = time.perf_counter()
    if isinstance(node_limit, bool) or not isinstance(node_limit, (int, np.integer)) or node_limit < 0:
        raise MlsynthConfigError(f"POPMUSIC node_limit must be a non-negative integer; got {node_limit!r}.")
    alpha = _count("alpha", ALPHA if alpha is None else alpha, 2)
    delta = _count("delta", DELTA if delta is None else delta, 1)
    sub_limit = _count("sub_limit", SUB_LIMIT if sub_limit is None else sub_limit, 1)
    first = alpha if start_dim is None else _count("start_dim", start_dim, alpha)
    n = int(pool.unit_indices.size)
    bound = n if stop is None else _fraction("stop", stop) * n
    P = np.asarray(paths, dtype=float)
    pi = np.asarray(root.pi, dtype=float)
    design = [int(j) for j in rows]
    start = _upper(pool, design)
    rng = np.random.default_rng(SEED if seed is None else seed)
    units = lambda j: [int(u) for u in pool.members[j] if u >= 0]  # noqa: E731
    left = int(node_limit)
    passes = subs = skipped = taken = nodes = 0
    dim = first
    trace = []
    searched = set()            # clusters searched at a floor with no cover taken: the same search finds none again
    while dim < n and left > 0 and (dim == first or dim <= bound):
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
            res = vtree.search(sub, _Duals(pi[U]), np.arange(len(sub)), floor, columns._up(old),
                               min(left, sub_limit), progress=progress)
            subs += 1
            nodes += int(res.nodes)
            left -= int(res.nodes)
            new = [int(j) for j in srows[res.rows]]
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
                seconds=time.perf_counter() - t0, trace=trace, start_dim=first, next_dim=dim)
