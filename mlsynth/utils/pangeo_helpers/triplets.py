"""Groups of three supergeos with one of them treated: the design.

Chen, Doudchenko, Jiang, Stein and Ying (2023, arXiv:2301.12044v1, section 5, pp. 18-19) name supergeo triplets as a
way to treat a smaller share of the markets: "constructing supergeo triplets, quadruplets, etc. and assigning only one
supergeo in each group to treatment". Here a group has three parts of one or two markets each, and one part, drawn
with equal chance, is treated.

The cost. With a_1, a_2, a_3 the parts' mean rows (each market's row centred, :func:`.strata.cost_rows`), treating
part j sets it against the mean of the other two, and the group's cost is the mean of the squared gap over the draws::

    (1/3) sum_j |a_j - (a_i + a_k)/2|^2 = (1/4) (|a_1 - a_2|^2 + |a_1 - a_3|^2 + |a_2 - a_3|^2).

(Expand each gap as ``(3/2)(a_j - abar)`` and use ``sum_j |a_j - abar|^2 = (1/3) sum_{i<j} |a_i - a_j|^2``.) It is a
pair's cost ``|a_1 - a_2|^2`` with one more part. A design is a partition of the arm's markets into groups, at least
``min_groups`` of them, and its cost is the sum.

No list of every group. At 120 markets there are 7,260 parts and tens of billions of groups. The reduced cost of a group
under prices pi (one a market) and sigma (one for the count of groups) is a sum over the edges between its parts::

    sum_{p<q} e_pq - sigma,    e_pq = |a_p - a_q|^2 / 4 - (Pi_p + Pi_q) / 2,    Pi_p = the prices of part p's markets.

If it is at most w, the two lightest of its three edges meet at one part and sum to at most 2 (w + sigma) / 3, the mean of
three numbers being at least the mean of the two smallest. So a walk over each part's sorted edges finds the cheapest
group, or every group up to w.

Three stages.

1. Neighbourhoods (:func:`improve`), when the arm has more than 48 markets: the markets of a few groups drawn at random
   are designed again to their optimum, first 24 markets at once, then 36, then 48, each until every group has led a draw
   and none gave a better design. This is the scheme of :mod:`.popmusic` with this module's solver inside and one
   difference, the draw. Groups that lie close together, which is what that module takes, ended 33 to 71% above it at 60
   and 90 markets: two unlike markets can make one supergeo that offsets a third, so the groups to trade markets with are
   not the near ones. The sizes are what limits the design. At 60 to 120 markets every neighbourhood of 24 to 36 markets
   of a finished design was at its optimum, so no further draw of that size helps, and only more markets at once do.
2. The root (:func:`root`): column generation on the exact-cover linear program. A set of markets is one column and
   carries the cost of its cheapest split. The bound is weak duality: the prices, plus min_groups sigma, plus every
   negative reduced cost, less what the unlisted sets can add.
3. The search (:func:`prove`): a design that costs at most L + w, with L the root's bound, holds only groups whose reduced
   cost is at most w (the reduced-cost argument of :mod:`.columns`). The volume tree (:mod:`.vtree`) searches those for
   growing w, and the first design it finds is the best one. A work limit ends it, with the last window's end as the bound.
   An arm of up to 48 markets comes here first, because this stage alone proves it sooner than the two together, and
   goes through the neighbourhoods only when the limit ends the search.

Rounding. Distances are formed from the differences of the parts' rows, never from cross products: ``|a|^2 + |b|^2 - 2 a'b``
loses every digit when the markets share a large movement (CLAUDE.md invariant 9). :func:`cost_error` bounds what the
rounding of the rows and of the sums can move a cost by, and the bounds the search and the certificate use carry it.
"""
from __future__ import annotations

import logging
import math
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numba import njit

from ...exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from ..solvers.cover_simplex import CoverLP
from . import columns, cover, vtree
from .cover import _CACHE

logger = logging.getLogger(__name__)

#: The most markets one supergeo of a group can hold.
MAX_PART = 2
#: Markets designed again at once in :func:`improve`, one pass a size. An arm no larger than the last is searched first.
#: On 54 simulated panels of 60, 90 and 120 markets these passes gave designs 3.7% cheaper on average (cheaper on 42,
#: dearer on 7) than passes of 24 and 36 that went on for 150 idle draws, in the same time. On 18 of them passes of 36, 48
#: and 60 gave 9.5%, in 2.8 times the time.
NEIGHBOURHOODS = (24, 36, 48)
#: The volume tree's work for one neighbourhood and for the whole arm, in group visits (:func:`.vtree.search`).
NEIGHBOURHOOD_WORK = 200_000_000
WORK_LIMIT = 3_000_000_000
#: Simplex steps a row the root's program may take from its last basis before it is solved again from the slack one.
STEPS_PER_ROW = 20
#: Groups listed at once. A window that holds more ends the search with the bound it has.
CAP = 30_000_000
#: Groups a window's list has room for at first; one that holds more is walked again with room for all of them.
FIRST_LIST = 200_000
#: Parts whose distances are held in memory: 12,000 is 154 markets at two a part, and 1.2 GB.
MAX_PARTS = 12_000
_U = 2.0 ** -53
_NONE = 1 << 40                                   # sorts a missing market after every market


# --------------------------------------------------------------------------------------------------- the parts

def parts_of(n: int, q: int) -> np.ndarray:
    """Every supergeo of at most ``q`` of ``n`` markets, one a row: (i, -1) for the single ones, first, then (i, j)."""
    one = np.column_stack([np.arange(n), np.full(n, -1)])
    return np.vstack([one, np.column_stack(np.triu_indices(n, 1))] if q > 1 else [one]).astype(np.int64)


def place(n: int) -> np.ndarray:
    """The row of :func:`parts_of` that holds markets i < j, and in the last column (index -1) market i alone."""
    at, parts = np.full((n, n + 1), -1, np.int64), parts_of(n, 2)
    at[parts[:, 0], parts[:, 1]] = np.arange(len(parts))
    return at


def part_rows(rows: np.ndarray, parts: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """Each part's mean of its markets' rows, weighted by ``weights`` when given."""
    x = np.asarray(rows, dtype=float)
    i, j = parts[:, 0], parts[:, 1]
    if weights is None:
        both = (x[i] + x[j]) / 2.0
    else:
        s = weights[i] / (weights[i] + weights[j])
        both = s[:, None] * x[i] + (1.0 - s)[:, None] * x[j]
    return np.ascontiguousarray(np.where(j[:, None] >= 0, both, x[i]))


@njit(cache=_CACHE)
def distances(a):
    """Squared distances between the rows of ``a``, each a sum of squared differences."""
    n = len(a)
    E = np.zeros((n, n))
    for p in range(n):
        for q in range(p):
            v = 0.0
            for t in range(a.shape[1]):
                d = a[p, t] - a[q, t]
                v += d * d
            E[p, q] = E[q, p] = v
    return E


def cost_error(cost, reach: float, T: int):
    """The most a computed cost can differ from the exact cost of the markets' rows as given.

    A part's row carries an error of at most 6u times the largest market's norm ``reach`` (one weighted mean: a share, its
    complement, two products and a sum), so an edge's difference is off by a vector of norm at most
    eta = 13 u reach, and its squared length by at most ``2 eta |d| + eta^2``. The sum of T squared differences and of three
    edges adds a relative (T + 8) u (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Lemma 3.1). With
    three edges, ``sum |d| <= sqrt(3 sum |d|^2)``."""
    eta = 13.0 * _U * reach
    c = np.asarray(cost, dtype=float)
    return 1.01 * ((T + 8.0) * _U * c + eta * np.sqrt(3.0 * c) + 0.75 * eta * eta)


def part_prices(parts: np.ndarray, pi: np.ndarray) -> np.ndarray:
    return pi[parts[:, 0]] + np.where(parts[:, 1] >= 0, pi[parts[:, 1]], 0.0)


# --------------------------------------------------------------------------------------------------- pricing

@njit(cache=_CACHE, inline="always")
def _touch(parts, p, q):
    return (parts[p, 0] == parts[q, 0] or parts[p, 0] == parts[q, 1]
            or (parts[p, 1] >= 0 and (parts[p, 1] == parts[q, 0] or parts[p, 1] == parts[q, 1])))


@njit(cache=_CACHE)
def _edges(E, parts, Pi, p, lim, e, idx):
    """The parts that share no market with part ``p`` and whose edge to it, with its lightest one, is within ``lim``, by
    edge: their number, with the edges in ``e`` and the parts in ``idx``."""
    n, low = len(parts), np.inf
    for q in range(n):
        if q != p:
            e[q] = E[p, q] / 4.0 - (Pi[p] + Pi[q]) / 2.0
            if e[q] < low and not _touch(parts, p, q):
                low = e[q]
    k = 0
    for q in range(n):
        if q != p and e[q] + low <= lim and not _touch(parts, p, q):
            e[k], idx[k] = e[q], q
            k += 1
    o = np.argsort(e[:k])
    e[:k], idx[:k] = e[:k][o], idx[:k][o]
    return k


@njit(cache=_CACHE)
def _walk(E, parts, Pi, sigma, w, slack, cap):
    """Every group of reduced cost at most ``w``, from the part where its two lightest edges meet, and how many there are
    (more than are returned when ``cap`` is too small). ``slack`` is the edges' room for rounding."""
    n, m, out = len(parts), 0, np.empty((cap, 3), np.int64)
    lim = 2.0 * (w + sigma) / 3.0 + slack
    e, idx = np.empty(n), np.empty(n, np.int64)
    for p in range(n):
        k = _edges(E, parts, Pi, p, lim, e, idx)
        for a in range(k):
            if 2.0 * e[a] > lim:
                break
            for b in range(a + 1, k):
                if e[a] + e[b] > lim:
                    break
                q, r = idx[a], idx[b]
                c = E[q, r] / 4.0 - (Pi[q] + Pi[r]) / 2.0
                if c < e[b] or e[a] + e[b] + c - sigma > w or _touch(parts, q, r):
                    continue
                if m < cap:
                    out[m, 0], out[m, 1], out[m, 2] = p, q, r
                m += 1
    return out[:min(m, cap)], m


@njit(cache=_CACHE)
def cheapest(E, parts, Pi, sigma, w):
    """For each part, the group of least reduced cost among those whose two lightest edges meet at it, when that is below
    ``w``: its parts, or -1, and the reduced cost, or infinity."""
    n = len(parts)
    out, rc = np.full((n, 3), -1, np.int64), np.full(n, np.inf)
    e, idx = np.empty(n), np.empty(n, np.int64)
    for p in range(n):
        best = w
        lim = 2.0 * (best + sigma) / 3.0
        k = _edges(E, parts, Pi, p, lim, e, idx)
        for a in range(k):
            if 2.0 * e[a] > lim:
                break
            for b in range(a + 1, k):
                if e[a] + e[b] > lim:
                    break
                q, r = idx[a], idx[b]
                v = e[a] + e[b] + E[q, r] / 4.0 - (Pi[q] + Pi[r]) / 2.0 - sigma
                if v < best and not _touch(parts, q, r):
                    best, lim = v, 2.0 * (v + sigma) / 3.0
                    out[p, 0], out[p, 1], out[p, 2] = p, q, r
        if out[p, 0] >= 0:
            rc[p] = best
    return out, rc


@njit(cache=_CACHE)
def _split(E, at, mem):
    """The cheapest way to cut each set of markets into three parts of one or two. The first market is in the first part
    and every place of the others is tried, at most 3^5 of them."""
    out = np.full((len(mem), 3), -1, np.int64)
    side, p = np.empty((3, 2), np.int64), np.empty(3, np.int64)
    for t in range(len(mem)):
        m, best = 0, np.inf
        while m < mem.shape[1] and mem[t, m] >= 0:
            m += 1
        for code in range(3 ** (m - 1)):
            side[:] = -1
            side[0, 0] = mem[t, 0]
            c, fits = code, True
            for u in range(1, m):
                s = c % 3
                c //= 3
                if side[s, 0] < 0:
                    side[s, 0] = mem[t, u]
                elif side[s, 1] < 0:
                    side[s, 1] = mem[t, u]
                else:
                    fits = False
                    break
            if not fits or side[1, 0] < 0 or side[2, 0] < 0:
                continue
            for s in range(3):
                p[s] = at[side[s, 0], side[s, 1]]
            v = E[p[0], p[1]] + E[p[0], p[2]] + E[p[1], p[2]]
            if v < best:
                best = v
                out[t, 0], out[t, 1], out[t, 2] = p[0], p[1], p[2]
    return out


def sets_of(E: np.ndarray, parts: np.ndarray, g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The groups ``g`` (rows of three parts) as sets of markets: the members, sorted and padded with -1, the cost and the
    parts, one row a set, the cheapest of the splits given."""
    g = np.asarray(g, dtype=np.int64).reshape(-1, 3)
    mem = np.sort(np.where(parts[g] < 0, _NONE, parts[g]).reshape(len(g), 6), axis=1)
    cost = (E[g[:, 0], g[:, 1]] + E[g[:, 0], g[:, 2]] + E[g[:, 1], g[:, 2]]) / 4.0
    o = np.lexsort((cost,) + tuple(mem[:, j] for j in range(5, -1, -1)))
    mem, cost, g = mem[o], cost[o], g[o]
    first = np.ones(len(mem), dtype=bool)
    first[1:] = (mem[1:] != mem[:-1]).any(axis=1)
    return np.where(mem == _NONE, -1, mem).astype(np.int16)[first], cost[first], g[first]


def _cheapest_splits(E, parts, at, g):
    """The sets of markets in ``g``, each at the cheapest of all its splits: a set is one column of the program, and a
    column entered at the cost of a poorer split keeps the better one out."""
    return sets_of(E, parts, _split(E, at, sets_of(E, parts, g)[0]))


def _room(E, Pi, sigma, w) -> float:
    """What rounding can move a reduced cost near ``w`` or a pair of edges by: a few units in the last place of the
    largest terms that can meet in one."""
    big = 3.0 * float(np.abs(Pi).max(initial=0.0)) + abs(sigma) + abs(w)
    return 32.0 * _U * big


def below(E: np.ndarray, parts: np.ndarray, pi: np.ndarray, sigma: float, w: float, cap: int = CAP
          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Every set of markets with a split whose reduced cost is at most ``w``, as :func:`sets_of` gives them, and whether
    the list is complete (it is not when there are more than ``cap`` splits)."""
    Pi = part_prices(parts, pi)
    slack = _room(E, Pi, sigma, w)
    g, m = _walk(E, parts, Pi, sigma, w, slack, min(cap, FIRST_LIST))
    if len(g) < m <= cap:
        g, m = _walk(E, parts, Pi, sigma, w, slack, m)
    return sets_of(E, parts, g) + (len(g) == m,)


def _reduced(mem, cost, pi, sigma):
    return cost - np.where(mem >= 0, pi[mem], 0.0).sum(axis=1) - sigma


# --------------------------------------------------------------------------------------------------- the root

def root(E: np.ndarray, parts: np.ndarray, start: np.ndarray, k: int, *, error=None, verbose: bool = False
         ) -> Tuple[np.ndarray, float, float]:
    """Prices pi and sigma and the lower bound they give on every design of at least ``k`` groups, by column
    generation from the groups ``start``.

    Each round adds, for every part, the cheapest group found at it (:func:`cheapest`), at its cheapest split. It
    ends when every set of negative reduced cost is in the program already; the full list (:func:`below`) is asked
    before it does, because the fast pass keeps one group a part and another can hide behind it. Such a set sits at
    its upper limit of one. A program that has taken ``STEPS_PER_ROW`` steps a row from its last basis is solved
    again from the slack basis. The start is one design, so 18 of 91 basic variables are positive for 90 markets in
    18 groups, and when it is already the program's optimum every step of the proof changes the basis and moves
    nothing. On one such panel 268,100 steps did not end it (40,000 of them gave 40,000 different bases, so it
    crawled and did not cycle), and the dual iteration, which perturbs the costs, ended it from the slack basis in
    801. The bound is Lagrangian: the prices, plus k sigma, plus each negative reduced cost once, less the tolerance
    and the rounding (``error``, a function of the cost) for the n/3 groups a design can have at most."""
    n = int(parts[:, 0].max()) + 1
    at = place(n)
    mem, cost, g = _cheapest_splits(E, parts, at, start)
    middle = float(np.median(cost))
    scale = 2.0 ** -round(math.log2(middle)) if middle > 0 else 1.0    # the LP's tolerances are absolute
    lp, held, have, rounds = CoverLP(n, float(k), 6, verbose=verbose, name="triplet root"), [], set(), 0
    while True:
        new = np.array([i for i, m in enumerate(mem) if m.tobytes() not in have], dtype=np.int64)
        have.update(mem[i].tobytes() for i in new)
        held.append((mem[new], cost[new] * scale))
        lp.add_columns(*held[-1])
        res = lp.solve(max_iterations=STEPS_PER_ROW * (n + 1))
        if res.status == "iteration_limit":
            lp = CoverLP(n, float(k), 6, verbose=verbose, name="triplet root")
            lp.add_columns(*(np.concatenate(z) for z in zip(*held)))
            res = lp.solve()
        if res.status != "optimal":
            raise MlsynthEstimationError(f"the root of the groups of three ended {res.status}.")
        pi, sigma, rounds = res.pi / scale, max(res.sigma / scale, 0.0), rounds + 1
        tol = 1e-9 * res.objective / scale
        g = cheapest(E, parts, part_prices(parts, pi), sigma, -tol)[0]
        mem, cost, g = _cheapest_splits(E, parts, at, g[g[:, 0] >= 0])
        if verbose:
            logger.info("triplet root round %d: value %.10g, %d sets price out, %d in the program", rounds,
                        res.objective / scale, sum(m.tobytes() not in have for m in mem), len(have))
        if all(m.tobytes() in have for m in mem):
            mem, cost, g, complete = below(E, parts, pi, sigma, -tol)
            if all(m.tobytes() in have for m in mem):
                if not complete:
                    raise MlsynthEstimationError(
                        "the root of the groups of three ended with more negative groups than it can list.")
                room = _slack(E, parts, pi, sigma, 0.0, error)
                low = math.fsum([*pi, k * sigma, *(_reduced(mem, cost, pi, sigma) - room), -(tol + room) * (n / 3.0)])
                return pi, sigma, low


def _slack(E, parts, pi, sigma, w, error) -> float:
    """What rounding can move the reduced cost of a group near ``w`` by. Its cost is then at most w + 3 max Pi + sigma."""
    Pi = part_prices(parts, pi)
    top = max(3.0 * float(np.abs(Pi).max()) + abs(sigma) + abs(w), 0.0)
    return _room(E, Pi, sigma, w) + (0.0 if error is None else float(error(top)))


# --------------------------------------------------------------------------------------------------- the search

def prove(E: np.ndarray, parts: np.ndarray, start: np.ndarray, k: int = 1, *, work_limit: int = WORK_LIMIT,
          top: Optional[float] = None, error=None, verbose: bool = False, stats: Optional[dict] = None
          ) -> Tuple[Optional[np.ndarray], float, str]:
    """The cheapest design of at least ``k`` groups that costs less than ``top`` (the cost of the design ``start`` when
    None): its groups as rows of parts, a cost no design is below, and ``"optimal"``, or ``"limit"`` when the work limit
    or the list's size ended it. When no design is cheaper it returns ``start``, or None if ``top`` was given.

    The windows start at a small share of the bound, or of the room below ``top`` when that is larger, and double. A
    window that is a multiple of the bound alone never opens for a bound of zero or less. When adding the window's width is
    lost to rounding the window takes all the room there is, so every pass moves forward."""
    given = top is not None
    pi, sigma, low = root(E, parts, start, k, error=error, verbose=verbose)
    if stats is not None:
        stats.update(root=low)
    if not given:
        top = float(sets_of(E, parts, start)[1].sum())
    best = None if given else np.asarray(start, dtype=np.int64)
    if given and low >= top:
        return None, top, "optimal"
    n = int(parts[:, 0].max()) + 1
    err = (lambda c: np.zeros_like(c)) if error is None else error
    w, proved, last, left = max(0.0025 * low, (top - low) / 1024.0), low, -math.inf, int(work_limit)
    prog = cover.new_progress()
    watch = columns._Watch(prog, columns.LOG_INTERVAL) if verbose else None
    if watch is not None:
        watch.start()
        watch.begin("triplet search")
    try:
        while True:
            lim = min(low + w, top)
            if lim <= last:
                lim = top
            room = _slack(E, parts, pi, sigma, lim - low, error)
            mem, cost, g, complete = below(E, parts, pi, sigma, lim - low + room)
            if not complete:
                return best, proved, "limit"
            rc, e = _reduced(mem, cost, pi, sigma), err(cost)
            pool = columns.ColumnPool(np.arange(n), mem, cost, np.zeros(len(cost), np.int64), False,
                                      np.maximum(cost - e, 0.0), cost + e)
            base = low - room * (n / 3.0)
            s = vtree.search(pool, columns.RootLP(pi, sigma, rc, low, low, 0, 0), np.arange(len(cost)), k,
                             lim + 1e-12 * abs(lim), 10 ** 9, work_limit=max(left, 1), budget=(rc, base), progress=prog)
            left -= int(s.work)
            if stats is not None:
                stats["work"] = stats.get("work", 0) + int(s.work)
                stats["nodes"] = stats.get("nodes", 0) + int(s.nodes)
                stats["sets"] = len(cost)
            if verbose:
                logger.info("triplet window %.6g above %.10g: %d sets, %s, %d nodes, design %s", lim - low, low, len(cost),
                            s.status, s.nodes, "found" if len(s.rows) else "none")
            if s.status != "proved" or (left <= 0 and not len(s.rows) and lim < top):
                proved = max(proved, min(lim, float(s.lower))) if s.status == "proved" else proved
                return (g[s.rows] if len(s.rows) else best), proved, "limit"
            if len(s.rows):
                return g[s.rows], min(float(cost[s.rows].sum()), float(s.lower)), "optimal"
            proved = max(proved, min(lim, float(s.lower)))
            if lim >= top:
                return best, proved, "optimal"
            last, w = lim, 2.0 * w
    finally:
        if watch is not None:
            watch.stop()


# --------------------------------------------------------------------------------------------------- neighbourhoods

def any_start(n: int, q: int) -> np.ndarray:
    """Markets in file order, three to a group, and the one or two left over doubled up in the first group."""
    s = np.arange(n - n % 3, dtype=np.int64).reshape(-1, 3)
    if n % 3:
        at = place(n)
        for j, u in enumerate(range(n - n % 3, n)):
            s[0, j] = at[s[0, j], u]
    return s


def design_parts(parts: np.ndarray, best: np.ndarray) -> List[List[List[int]]]:
    """Rows of parts as lists of markets."""
    return [[[int(u) for u in parts[p] if u >= 0] for p in row] for row in best]


def _group_cost(rows, w, group) -> float:
    a = [rows[p].mean(axis=0) if w is None else w[p] @ rows[p] / w[p].sum() for p in group]
    return float(sum(((a[i] - a[j]) ** 2).sum() for i, j in ((0, 1), (0, 2), (1, 2))) / 4.0)


def as_parts(groups, n: int) -> np.ndarray:
    """Lists of markets as rows of parts, the inverse of :func:`design_parts`."""
    at = place(n)
    return np.array([[at[min(p), max(p) if len(p) > 1 else -1] for p in g] for g in groups], dtype=np.int64)


def improve(rows: np.ndarray, weights: Optional[np.ndarray], q: int, groups, k: int, *,
            sizes: Optional[Sequence[int]] = None, verbose: bool = False) -> list:
    """A design no worse than ``groups``, by designing neighbourhoods of it again to their optimum.

    One pass a size below the arm's: a group and others drawn at random, up to ``size`` markets, are designed again from
    the design they have, and a cheaper one replaces it. Every group leads a draw, all of them again after a better
    design, and the pass ends once each has led one and none was better. A neighbourhood keeps enough groups for the
    whole design to have at least ``k``. The draws come from a generator of fixed seed, so a panel gives one design."""
    rng, t0, solved = np.random.default_rng(0), time.perf_counter(), 0
    groups = [[list(p) for p in g] for g in groups]
    cost = [_group_cost(rows, weights, g) for g in groups]
    tried = set()
    for size in (z for z in (NEIGHBOURHOODS if sizes is None else sizes) if z < len(rows)):
        todo = list(rng.permutation(len(groups)))
        while todo:
            i = int(todo.pop())
            take, units = [i], sum(map(len, groups[i]))
            for j in rng.permutation(len(groups)):
                m = sum(map(len, groups[j]))
                if j != i and units + m <= size:
                    take.append(int(j))
                    units += m
            floor = max(int(k) - (len(groups) - len(take)), 1)
            key = (floor, tuple(sorted(tuple(sorted(sum(groups[j], []))) for j in take)))
            if len(take) < 2 or key in tried:
                continue
            tried.add(key)
            solved += 1
            U = np.array(sorted(u for j in take for p in groups[j] for u in p))
            here = {int(u): i for i, u in enumerate(U)}
            start = as_parts([[[here[u] for u in p] for p in groups[j]] for j in take], len(U))
            parts, w = parts_of(len(U), q), None if weights is None else weights[U]
            found = prove(distances(part_rows(rows[U], parts, w)), parts, start, floor,
                          top=math.fsum(cost[j] for j in take) * (1.0 - 1e-9), work_limit=NEIGHBOURHOOD_WORK)[0]
            if found is not None:
                new = [[[int(U[u]) for u in p] for p in g] for g in design_parts(parts, found)]
                groups = [g for j, g in enumerate(groups) if j not in take] + new
                cost = [c for j, c in enumerate(cost) if j not in take] + [_group_cost(rows, weights, g) for g in new]
                todo = list(rng.permutation(len(groups)))
            if verbose:
                logger.info("triplet neighbourhood %d: %d markets, %s, cost %.10g, %d groups, %.1f s", solved, len(U),
                            "better" if found is not None else "kept", math.fsum(cost), len(groups),
                            time.perf_counter() - t0)
    return groups


# --------------------------------------------------------------------------------------------------- one arm

def check_size(n: int, q: int, min_groups: int) -> None:
    """Refuse an arm of ``n`` markets that no design of groups of three fits, saying what would."""
    if isinstance(q, bool) or not isinstance(q, (int, np.integer)) or not 1 <= q <= MAX_PART:
        raise MlsynthConfigError(f"groups of three take max_supergeo_size 1 or {MAX_PART}; got {q!r}.")
    if n < 3:
        raise MlsynthDataError(f"a group of three needs at least 3 markets; this arm has {n}.")
    if q == 1 and n % 3:
        raise MlsynthConfigError(
            f"groups of three single markets need a number of markets that 3 divides; this arm has {n}. "
            f"max_supergeo_size=2 designs any number of markets from 3 up.")
    if min_groups * 3 > n:
        raise MlsynthConfigError(f"min_pairs={min_groups} asks for more groups of three than {n} markets can make "
                                 f"({n // 3}).")


def _single_start(rows, w, k, verbose):
    """The first design of parts of two: the best groups of single markets on all but the last n mod 3 markets, and each of
    those joined to the single market that raises the cost least."""
    n = len(rows)
    m = n - n % 3
    parts = parts_of(m, 1)
    best = prove(distances(part_rows(rows[:m], parts, w)), parts, any_start(m, 1), k, verbose=verbose)[0]
    groups = design_parts(parts, best)
    for u in range(m, n):
        i, s = min(((i, s) for i, g in enumerate(groups) for s in range(3) if len(g[s]) == 1), key=lambda z: _group_cost(
            rows, w, [p + [u] if s == z[1] else p for s, p in enumerate(groups[z[0]])]) - _group_cost(rows, w, groups[z[0]]))
        groups[i][s] = groups[i][s] + [u]
    return groups


def solve_triplets(unit_indices: Sequence[int], rows: np.ndarray, max_size: int, *, min_groups: int = 1,
                   unit_weights: Optional[np.ndarray] = None, work_limit: Optional[int] = None, verbose: bool = False
                   ) -> Tuple[List[dict], dict]:
    """The cheapest partition of an arm's markets into at least ``min_groups`` groups of three supergeos of at most
    ``max_size`` markets.

    ``rows`` holds one row a market, such that a pair of markets' squared distance is the pair's cost
    (:func:`.strata.cost_rows`), and ``unit_weights`` the markets' weights inside a supergeo's mean (equal when None).
    ``work_limit`` caps the search's work in group visits (``WORK_LIMIT`` when None). Returns the groups, each a dict of
    ``members`` (``unit_indices`` of its markets, ascending), ``parts`` (one array of them a supergeo, in the order of their
    first markets) and ``score`` (its cost), and the diagnostics :class:`.structures.MipSolveReport` reads. Their
    ``status`` is ``"optimal"``; ``"certified_gap"`` when the work limit ended the search, with ``dual_bound`` a cost no
    design is below; or ``"no_bound"`` when the arm has more than ``MAX_PARTS`` parts, whose design comes from the
    neighbourhoods alone.

    Raises :class:`MlsynthConfigError` for a size, a floor or a switch it does not take and :class:`MlsynthDataError` for
    fewer than three markets, weights that are not positive and one a market, or rows that are not finite."""
    t0 = time.perf_counter()
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be a bool; got {verbose!r}.")
    idx, x = np.asarray(unit_indices, dtype=np.int64).ravel(), np.asarray(rows, dtype=float)
    n = idx.size
    check_size(n, max_size, min_groups)
    limit = WORK_LIMIT if work_limit is None else vtree.check_work_limit("work_limit", work_limit)
    if limit < 1:
        raise MlsynthConfigError(f"work_limit must be at least 1; got {work_limit!r}.")
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise MlsynthDataError(f"the groups of three need one finite row a market; got shape {x.shape} for {n} markets.")
    w = None if unit_weights is None else np.asarray(unit_weights, dtype=float)
    if w is not None and (w.shape != (n,) or not (np.isfinite(w) & (w > 0)).all()):
        raise MlsynthDataError("the groups of three need one positive, finite weight a market.")
    if verbose:
        columns._ensure_handler()
        _ensure_handler()

    q, k = int(max_size), max(int(min_groups), 1)
    parts, reach, T = parts_of(n, q), float(np.sqrt((x * x).sum(axis=1).max())), x.shape[1]
    search_first = q == 1 or n <= NEIGHBOURHOODS[-1]
    if search_first:
        start = any_start(n, q)
    else:
        start = as_parts(improve(x, w, q, _single_start(x, w, k, verbose), k, verbose=verbose), n)
    stats: dict = {}
    if len(parts) > MAX_PARTS:
        best, low, status = start, None, "no_bound"
        groups = design_parts(parts, best)
        costs = [_group_cost(x, w, g) for g in groups]
    else:
        E = distances(part_rows(x, parts, w))
        best, low, status = prove(E, parts, start, k, work_limit=limit, error=lambda c: cost_error(c, reach, T),
                                  verbose=verbose, stats=stats)
        if search_first and status == "limit":               # it may have stopped at the start, the markets in file order
            found = [design_parts(parts, best)] + ([_single_start(x, w, k, verbose)] if q > 1 else [])
            found = min(found, key=lambda design: math.fsum(_group_cost(x, w, g) for g in design))
            best = as_parts(improve(x, w, q, found, k, verbose=verbose), n)
        groups = design_parts(parts, best)
        costs = [float(E[a, b] + E[a, c] + E[b, c]) / 4.0 for a, b, c in best]
    chosen = []
    for g, c in zip(groups, costs):
        g = sorted((sorted(p) for p in g), key=lambda p: p[0])
        chosen.append({"members": np.sort(idx[sum(g, [])]), "parts": [idx[p] for p in g], "score": c})
    chosen.sort(key=lambda g: int(g["members"][0]))
    value = math.fsum(costs)
    if low is not None:
        low = min(max(low, 0.0), value)
    gap = None if low is None else (0.0 if value <= 0.0 else (value - low) / value)
    status = {"limit": "certified_gap"}.get(status, status)
    if verbose:
        logger.info("triplet design: %d groups, cost %.10g, no design below %s, %s, %.1f s", len(chosen), value,
                    columns._g(low), status, time.perf_counter() - t0)
    return chosen, {
        "backend": "search", "solver_name": None, "status": status, "presolve_retry": False,
        "mip_rel_gap_requested": 0.0, "mip_abs_gap_requested": 0.0, "gap_enforced": True, "mip_gap": gap,
        "dual_bound": low, "objective_value": value, "node_count": stats.get("nodes"),
        "solve_seconds": time.perf_counter() - t0, "columns_solved": stats.get("sets"),
        "lagrangian_bound": stats.get("root"),
        "search": {"optimal": "proved", "certified_gap": "certified"}.get(status),
        "search_nodes": stats.get("nodes"), "search_work": stats.get("work")}


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so the
    log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # pragma: no cover - pytest's caplog installs a handler
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)
