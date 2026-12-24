"""Branch and bound for the cover program, on the library's persistent cover simplex.

The program chooses columns, each a set of units with a cost, so that

    min c'x   s.t.   every unit is in one chosen column,   sum_j x_j >= k,   r_l <= S x <= r_u,   x binary,

with a row of ``S`` for each side row. It is the partition program PANGEO solves when a design carries rows the
combinatorial searches do not handle (a budget cap, a floor, an exclusion), written for any exact cover. A column
may hold no unit: any cover may take it or leave it, and it counts toward k and in the rows.

Method. A node of the tree is the program with some columns held at 0 or at 1. Its linear relaxation is solved by
:class:`~mlsynth.utils.solvers.cover_simplex.CoverLP`, one linear program kept for the whole tree: moving to a node
changes the boxes of the columns that differ and the dual iteration goes on from the basis the last node ended at.

* Branching is on a pair of units (r, s) whose columns holding both carry a fractional total: one child holds at 0
  every column with exactly one of the two (together), the other every column with both (apart). For a
  set-partitioning program with distinct 0-1 columns a fractional point always has such a pair (Vanderbeck,
  "Branching in branch-and-price: a generic scheme", Math. Program. A 130 (2011) 249-294, p. 256, eq. (21), who
  gives the rule as Ryan and Foster's; their 1981 paper was not checked). The condition fails here in two ways,
  columns over one member set and side rows, and a fractional point with no fractional pair is branched on its
  largest fractional column (held at 1, held at 0). Both rules split a node's covers between its children and
  lose none.
* Among the fractional pairs the one taken holds the unit that the fewest columns still free can cover (every
  cover has one of those columns, so few of them means few ways on), and among equals the pair with the largest
  total. The together child comes first, and the search dives: it goes on from that child, and when a node closes
  it takes the open node of least bound.
* At the root, a caller's ``separator`` may name odd sets of units. For an odd set S every exact cover has a column
  meeting S in an odd number of units (the columns of a cover split S, and an odd number is not a sum of even
  ones), so the row "the columns meeting S oddly sum to at least 1" holds for every cover. The rows the point
  violates are added and the program re-solved, round after round; the solver checks each set is odd, so a
  separator can cost time and cannot cost the optimum. A cut row has an entry for about half the columns, and each
  one the basis holds slows every later iteration, so the slack ones are deleted in place, which moves neither the
  point nor the bound, each time the bound has risen since the last deletion, and once at the end. The rounds go on
  until the separator names no set the point violates. A set deleted and named again can come back only at a
  higher bound, so the rounds do not cycle.
* When a cover is found, every column whose reduced cost at the root puts a cover holding it at or above the
  incumbent is held at 0 for the rest of the search. With multipliers y, root value L(y) and reduced cost d_j, a
  cover with x_j = 1 costs at least L(y) + max(0, d_j) (the Lagrangian with x_j at 1 in place of its cheaper
  end); Atamturk, Nemhauser and Savelsbergh state the rule for the optimal multipliers of the relaxation ("A
  combined Lagrangian, linear programming, and implication heuristic for large-scale set partitioning problems",
  J. Heuristics 1 (1995) 247-259, sect. 4, p. 251), and the Lagrangian form holds for any multipliers.

Large programs. Most columns of a large program are in no cover near the cheapest, and every pass reads them all.
A program with more than ``2 * START_COLUMNS`` columns a unit is therefore solved on few columns at a time, with
nothing given up:

* The relaxation without cuts is solved over every column, once. The cut rounds then run on the
  ``START_COLUMNS * units`` columns of least reduced cost. The multipliers they end on price every other column
  (each cut row's entries are the parities of its set, so they are known for any column); those with a negative
  reduced cost join and the rounds go on until none does. The multipliers are then as good for the whole program
  as for the few columns, and L(y) below is a bound for any multipliers.
* The search runs in rounds. With root value L and m columns, a round looks for covers that cost less than L + d,
  d the m-th least reduced cost. A cover holding a column of reduced cost at least d costs at least L + d, by the
  rule in the last point above, so the round needs only the other columns: at most m of them, and L + d closes nodes
  from the first one on, with no cover known. The cheapest cover a round finds is the cheapest there is. A round
  that finds none has proved that every cover costs at least L + d; m doubles, and once 2m reaches the number of
  columns the round takes them all and no cap. The rounds before the last therefore hold fewer columns than it
  does, all together.

Bounds a decision rests on. A node is closed, a column fixed or a branch called infeasible on a number computed in
floating point, so each such number carries a bound on its rounding (CLAUDE.md invariant 9). For any multipliers
y, with the multiplier of a one-sided row read as zero when its sign is the wrong one,

    L(y) = sum_i min(y_i r_l,i, y_i r_u,i) + sum_j min over x_j in [l_j, u_j] of (c_j - a_j'y) x_j

is at most the cost of every point of the node (Neumaier and Shcherbina, "Safe bounds in linear and mixed-integer
linear programming", Math. Program. A 99 (2004) 283-296, sect. 3, pp. 286-288: with every variable boxed, a lower
bound needs no dual feasibility, only a safe evaluation; they use directed rounding, and the bounds here are a
priori). :func:`_safe_bound` returns a number at most L(y) in exact arithmetic:

* Rounding. Let s be a sum of m terms, each a float or the product of two floats, S its value computed in floating
  point (each product rounded, the terms added in any order) and A the sum of the terms' magnitudes computed the
  same way. With gamma_k = k u / (1 - k u) and u = 2^-53, |S - s| is at most gamma_m times the exact sum of
  magnitudes (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM 2002, sect. 3.1, Lemma 3.1
  and eq. (3.5), p. 63; a float is the product of itself and 1), and A is at least (1 - m u) of that sum, a term
  passing through at most m roundings that each lose a factor 1 - u. Take E = fl(g A + 2^-1000). The two
  roundings of E and the rounding of S - E lose a factor 1 - u each, so fl(S - E) <= s holds when
  g >= (m + 1) u / ((1 - m u)^2 (1 - u)^3); fl(S + E) >= s by the same steps. That denominator is at least
  1 - (2m + 3) u, and g is (m + 3) u / (1 - (2m + 6) u) as computed (:func:`_gamma`): its two products are exact
  and its two roundings leave it above (m + 1) u / (1 - (2m + 3) u) for every m up to 2^51, so no size of
  program is outside the bound. The constant 2^-1000 covers the products that underflow, each losing at most
  2^-1075 and no relative part (Rump, "Verification methods: rigorous results using floating-point arithmetic",
  Acta Numerica 19 (2010) 287-449, eqs. (2.3) and (2.4), p. 302), and a cost that underflows when scaled. Rump's
  eq. (2.6), p. 303, bounds the error of fl(c - x'y) by gamma_n |x|'|y| with no term in c, which fails as printed
  for c = 1 and x = y = 2^-30 (the computed value is 1 and the error is 2^-60), so it is not used.
* A reduced cost d_j = c_j - a_j'y is such a sum, of at most width + sides + 2 terms: d_j - E_j is at most its
  exact value and d_j + E_j at least.
* x_j in {0, 1} boxes, so a column's term is 0 (held at 0), d_j (held at 1) or min(0, d_j), each nondecreasing
  in d_j: with d_j - E_j in place of d_j the term is a lower bound.
* The rows' terms and the columns' are summed in order with their magnitudes, at most columns + rows terms, and
  the E of that sum is subtracted.

The function also returns the plain value, the same sum with no allowance. A node is closed when the plain value
plus its allowance (plain less safe) reaches the incumbent less the gap asked for: as far as rounding can tell,
the node holds nothing better. The safe value is what enters ``dual_bound``, so the returned bound is exact
whatever was closed, and it trails the incumbent by at most the gap plus twice the allowance, a few units of
rounding of the multipliers' sizes. Costs that share a level far above their differences therefore get a wider
certified gap, reported, and the same search.

An infeasible relaxation comes with a ray, multipliers whose value under zero costs is positive (Neumaier and
Shcherbina, sect. 4, p. 289, eqs. (12)-(14)); :func:`_ray_proves` evaluates it by :func:`_safe_bound` and the
node is closed only when the safe value is positive. A ray that does not pass, and a relaxation stopped at its
iteration limit, leave the node open: it is branched on its first free column, and a node with no free column is
one point, checked against the cover, the count and the rows themselves.

A side row is met when the sum of its chosen coefficients, correctly rounded (``math.fsum``), is within
``row_tol`` of its bounds. The relaxation and the bounds are given each row widened by ``row_tol`` and then by one
float more: a correctly rounded sum inside a bound has its exact value inside the next float beyond it, so the
Lagrangian value is a bound for every cover the check admits. The relaxation's own tolerance can admit a point a
little past that, so an integral point of the relaxation is checked against the rows directly. A point that fails
is branched on a column of it the path does not hold yet; when the path holds them all, the node's other covers
are that point with columns of no unit added, and it is branched on the first of those still free.

The compiled pieces call no BLAS or LAPACK routine: every sum a decision rests on is taken in a fixed order, so the
tree is the same on every machine (CLAUDE.md invariant 9; ``cover_simplex`` follows the same rule).

Log. With ``verbose`` the solver writes a line for each node as the node closes or branches (its number, depth,
the relaxation's status, bound, the incumbent, the gap to the least open bound, pivots, what was decided, open
nodes, seconds), a line for each cut round, each pricing of the columns left out, each round of a large program
and each new cover, and one at the end, at INFO through this module's
logger (CLAUDE.md invariant 10). Off, it writes nothing.
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.solvers.cover_simplex import CoverLP

try:  # numba is the optional ``fast`` extra; without it the same functions run as plain Python
    from numba import njit
    _NUMBA = True
except ImportError:  # pragma: no cover - the suite runs with numba installed
    _NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

logger = logging.getLogger(__name__)

#: Compiled code is cached on disk only under this module name.
CANONICAL_NAME = "mlsynth.utils.solvers.cover_bnb"
_CACHE = __name__ == CANONICAL_NAME

#: A value of the relaxation within this of 0 or 1 is integral.
INT_TOL = 1e-9
#: A pair's total must be this far inside (0, 1) to be branched on.
FRAC_TOL = 1e-7
#: A cut is added when the point misses it by more than this.
CUT_VIOLATION = 1e-9
#: Columns a unit in the first restricted program of a large one (module docstring, "Large programs"). A program with
#: at most twice as many is searched whole.
START_COLUMNS = 2
#: The unit roundoff of IEEE double precision, and the constant that covers an underflow (module docstring).
_U = 2.0 ** -53
_TINY = 2.0 ** -1000

#: Kinds of decision on the path to a node.
TOGETHER, APART, ONE, ZERO = 0, 1, 2, 3
#: What :func:`_assess` finds at a point.
INTEGRAL, PAIR, COLUMN = 0, 1, 2


# --- compiled pieces ------------------------------------------------------------------------------------------------

@njit(cache=_CACHE)
def _gamma(m):  # pragma: no cover - compiled; checked against rational arithmetic
    """The factor g of the allowance of a sum of ``m`` terms (module docstring): at least
    (m + 1) u / ((1 - m u)^2 (1 - u)^3) for every m up to 2^51. The products (m + 3) u and (2m + 6) u are exact, and
    the subtraction and the division round once each, which the two spare units of the numerator cover."""
    return (m + 3.0) * _U / (1.0 - (2.0 * m + 6.0) * _U)


@njit(cache=_CACHE)
def _unit_lists(mem, n):  # pragma: no cover - compiled; checked through the tests of the tree's boxes
    """The columns holding each unit, as (start, columns): unit u's are ``columns[start[u]:start[u + 1]]``."""
    nc, width = mem.shape
    start = np.zeros(n + 1, dtype=np.int64)
    for j in range(nc):
        for t in range(width):
            u = mem[j, t]
            if u >= 0:
                start[u + 1] += 1
    for u in range(n):
        start[u + 1] += start[u]
    cols = np.empty(start[n], dtype=np.int64)
    fill = start[:n].copy()
    for j in range(nc):
        for t in range(width):
            u = mem[j, t]
            if u >= 0:
                cols[fill[u]] = j
                fill[u] += 1
    return start, cols


@njit(cache=_CACHE)
def _holds(mem, j, u):  # pragma: no cover - compiled; checked through the tests of the tree's boxes
    for t in range(mem.shape[1]):
        if mem[j, t] == u:
            return True
    return False


@njit(cache=_CACHE)
def _apply(kind, a, b, sign, mem, start, cols, ban, one, stamp, touched, nt,
           tick):  # pragma: no cover - compiled; checked through the tests of the tree's boxes
    """Add ``sign`` to the counters a decision moves, and list each column met for the first time this move."""
    if kind == TOGETHER or kind == APART:
        for p in range(start[a], start[a + 1]):
            j = cols[p]
            if _holds(mem, j, b) == (kind == APART):
                ban[j] += sign
                if stamp[j] != tick:
                    stamp[j] = tick
                    touched[nt] = j
                    nt += 1
        if kind == TOGETHER:
            for p in range(start[b], start[b + 1]):
                j = cols[p]
                if not _holds(mem, j, a):
                    ban[j] += sign
                    if stamp[j] != tick:
                        stamp[j] = tick
                        touched[nt] = j
                        nt += 1
    else:
        if kind == ONE:
            one[a] += sign
        else:
            ban[a] += sign
        if stamp[a] != tick:
            stamp[a] = tick
            touched[nt] = a
            nt += 1
    return nt


@njit(cache=_CACHE)
def _switch(cur, tgt, parent, kind, na, nb, depth, mem, start, cols, ban, one, glob, lo, up, conf, stamp, touched,
            stack, tick):  # pragma: no cover - compiled; checked through the tests of the tree's boxes
    """Move the boxes from node ``cur``'s to node ``tgt``'s: undo the decisions from ``cur`` up to their common
    ancestor, apply those from it down to ``tgt``. Returns the number of columns whose box changed, listed at the
    front of ``touched``, and the change in the number of columns held at 1 by the path and at 0 by anything."""
    nt = 0
    ns = 0
    c, t = cur, tgt
    while depth[c] > depth[t]:
        nt = _apply(kind[c], na[c], nb[c], -1, mem, start, cols, ban, one, stamp, touched, nt, tick)
        c = parent[c]
    while depth[t] > depth[c]:
        stack[ns] = t
        ns += 1
        t = parent[t]
    while c != t:
        nt = _apply(kind[c], na[c], nb[c], -1, mem, start, cols, ban, one, stamp, touched, nt, tick)
        c = parent[c]
        stack[ns] = t
        ns += 1
        t = parent[t]
    for i in range(ns - 1, -1, -1):
        v = stack[i]
        nt = _apply(kind[v], na[v], nb[v], 1, mem, start, cols, ban, one, stamp, touched, nt, tick)
    changed = 0
    dconf = 0
    for i in range(nt):
        j = touched[i]
        newup = 0.0 if (ban[j] > 0 or glob[j]) else 1.0
        held = one[j] > 0
        cf = 1 if (held and newup == 0.0) else 0
        newlo = 1.0 if (held and newup == 1.0) else 0.0
        dconf += cf - conf[j]
        conf[j] = cf
        if newlo != lo[j] or newup != up[j]:
            lo[j] = newlo
            up[j] = newup
            touched[changed] = j
            changed += 1
    return changed, dconf


@njit(cache=_CACHE)
def _fix(dhi, gap, glob, one, lo, up, conf, fixed,
         changed):  # pragma: no cover - compiled; checked through the tests of the tree's boxes
    """Hold at 0 for good every column not yet so held whose ``max(0, dhi)`` reaches ``gap``. Returns how many
    (listed in ``fixed``), how many of them had a box that changed (listed in ``changed``), and the change in the
    number of columns the path holds at 1 against it."""
    nf = 0
    nch = 0
    dconf = 0
    for j in range(dhi.shape[0]):
        if glob[j]:
            continue
        v = dhi[j] if dhi[j] > 0.0 else 0.0
        if v >= gap:
            glob[j] = True
            fixed[nf] = j
            nf += 1
            if up[j] != 0.0 or lo[j] != 0.0:
                up[j] = 0.0
                lo[j] = 0.0
                changed[nch] = j
                nch += 1
            if one[j] > 0 and conf[j] == 0:
                conf[j] = 1
                dconf += 1
    return nf, nch, dconf


@njit(cache=_CACHE)
def _assess(x, mem, lo, up, count, f, pairs, out):  # pragma: no cover - compiled; checked through its own tests
    """What to do at the point ``x``. ``out`` becomes (INTEGRAL, -1, -1) when every value is within INT_TOL of 0 or
    1; (PAIR, r, s) for a pair of units r < s whose columns holding both total strictly inside
    (FRAC_TOL, 1 - FRAC_TOL): the pair holding the unit that the fewest columns still free (``lo`` below ``up``)
    can cover, the largest total among equals, then the lowest pair; and (COLUMN, j, -1), the largest fractional
    column and the lowest among equals, when no pair is fractional. The totals are summed over the columns in
    increasing order. ``count`` (units), ``f`` (units by units) and ``pairs`` are scratch, ``f`` zero on entry and
    on return."""
    nc, width = mem.shape
    npairs = 0
    nfrac = 0
    bestj = -1
    bestx = -1.0
    count[:] = 0
    for j in range(nc):
        if lo[j] < up[j]:
            for s in range(width):
                if mem[j, s] >= 0:
                    count[mem[j, s]] += 1
        v = x[j]
        if v <= INT_TOL:
            continue
        if v < 1.0 - INT_TOL:
            nfrac += 1
            if v > bestx:
                bestx = v
                bestj = j
        for s in range(width):
            p = mem[j, s]
            if p < 0:
                continue
            for t in range(s + 1, width):
                q = mem[j, t]
                if q < 0:
                    continue
                a = p if p < q else q
                b = q if p < q else p
                if f[a, b] == 0.0:
                    pairs[npairs, 0] = a
                    pairs[npairs, 1] = b
                    npairs += 1
                f[a, b] += v
    fewest = nc + 1
    best = -1.0
    br = -1
    bs = -1
    for i in range(npairs):
        a = pairs[i, 0]
        b = pairs[i, 1]
        v = f[a, b]
        f[a, b] = 0.0
        if nfrac > 0 and v > FRAC_TOL and v < 1.0 - FRAC_TOL:
            c = min(count[a], count[b])
            if c < fewest or (c == fewest and (v > best or (v == best and (a < br or (a == br and b < bs))))):
                fewest = c
                best = v
                br = a
                bs = b
    if nfrac == 0:
        out[0] = INTEGRAL
        out[1] = -1
        out[2] = -1
    elif br >= 0:
        out[0] = PAIR
        out[1] = br
        out[2] = bs
    else:
        out[0] = COLUMN
        out[1] = bestj
        out[2] = -1


@njit(cache=_CACHE)
def _bound_kernel(mem, side, cost, lo, up, rlo, rup, y, n, dlo, dhi,
                  work):  # pragma: no cover - compiled; checked against rational arithmetic
    """The Lagrangian value of ``y`` and a number at most its exact value (module docstring). ``dlo`` and ``dhi``
    receive each reduced cost less and plus its rounding bound; ``work`` is scratch for the side multipliers."""
    nc, width = mem.shape
    nside = side.shape[1]
    gc = _gamma(width + nside + 2.0)        # a reduced cost is a sum of width + sides + 2 terms
    gr = _gamma(nc + n + nside + 1.0)       # and the value one of columns + rows terms
    plain = 0.0
    safe = 0.0
    size = 0.0
    for i in range(n):                      # a cover row is an equation with right-hand side 1
        v = y[i]
        plain += v
        safe += v
        size += abs(v)
    sig = y[n] if y[n] > 0.0 else 0.0       # the count row has a lower bound only
    v = sig * rlo[n]
    plain += v
    safe += v
    size += abs(v)
    for t in range(nside):
        v = y[n + 1 + t]
        term = 0.0
        if v > 0.0:
            if rlo[n + 1 + t] == -np.inf:
                v = 0.0
            else:
                term = v * rlo[n + 1 + t]
        elif v < 0.0:
            if rup[n + 1 + t] == np.inf:
                v = 0.0
            else:
                term = v * rup[n + 1 + t]
        work[t] = v
        plain += term
        safe += term
        size += abs(term)
    for j in range(nc):
        d = cost[j]
        a = abs(d)
        for t in range(width):
            u = mem[j, t]
            if u >= 0:
                d -= y[u]
                a += abs(y[u])
        d -= sig
        a += sig
        for t in range(nside):
            p = work[t] * side[j, t]
            d -= p
            a += abs(p)
        e = gc * a + _TINY
        dl = d - e
        dlo[j] = dl
        dhi[j] = d + e
        if up[j] == 0.0:
            continue
        if lo[j] == 1.0:
            plain += d
            safe += dl
            size += abs(dl)
        else:
            if d < 0.0:
                plain += d
            if dl < 0.0:
                safe += dl
                size += abs(dl)
    return safe - (gr * size + _TINY), plain


@njit(cache=_CACHE)
def _parity_rows(mem, sets, x, par, act):  # pragma: no cover - compiled; checked through its own test
    """For each row of ``sets`` (booleans over the units), the 0/1 row marking the columns that meet the set in an
    odd number of units, in ``par``, and that row's value at ``x``, summed over the columns in order, in ``act``."""
    nc, width = mem.shape
    for r in range(sets.shape[0]):
        s = 0.0
        for j in range(nc):
            odd = False
            for t in range(width):
                u = mem[j, t]
                if u >= 0 and sets[r, u]:
                    odd = not odd
            if odd:
                par[r, j] = 1.0
                s += x[j]
            else:
                par[r, j] = 0.0
        act[r] = s


# --- the tree's state -----------------------------------------------------------------------------------------------

def _safe_bound(mem, side, cost, lo, up, rlo, rup, y, n, dlo, dhi=None):
    """A number at most the exact Lagrangian value of the multipliers ``y`` (cover rows, count row, side rows) over
    the boxes ``lo``/``up``, and its plain floating-point value. ``dlo`` receives a lower bound of each reduced
    cost and ``dhi``, when given, an upper one. The derivation is in the module docstring."""
    if dhi is None:
        dhi = np.empty(mem.shape[0])
    safe, plain = _bound_kernel(mem, side, cost, lo, up, rlo, rup, y, n, dlo, dhi, np.empty(side.shape[1]))
    return float(safe), float(plain)


def _ray_proves(mem, side, lo, up, rlo, rup, ray, n, zero, scratch) -> bool:
    """Whether ``ray`` proves the node has no point: its safe value under zero costs is positive (Neumaier and
    Shcherbina 2004, sect. 4, eqs. (12)-(14))."""
    return _safe_bound(mem, side, zero, lo, up, rlo, rup, ray, n, scratch)[0] > 0.0


class _Tree:
    """The nodes made so far: each its parent, the decision that made it and its depth. Node 0 is the root."""

    def __init__(self):
        self.parent = np.zeros(64, dtype=np.int64)
        self.kind = np.full(64, -1, dtype=np.int64)
        self.a = np.full(64, -1, dtype=np.int64)
        self.b = np.full(64, -1, dtype=np.int64)
        self.depth = np.zeros(64, dtype=np.int64)
        self.size = 1
        self.deepest = 0

    def add(self, parent: int, kind: int, a: int, b: int) -> int:
        if self.size == self.parent.shape[0]:
            for name in ("parent", "kind", "a", "b", "depth"):
                old = getattr(self, name)
                new = np.zeros(2 * old.shape[0], dtype=np.int64)
                new[:old.shape[0]] = old
                setattr(self, name, new)
        node = self.size
        self.parent[node], self.kind[node], self.a[node], self.b[node] = parent, kind, a, b
        self.depth[node] = self.depth[parent] + 1
        self.deepest = max(self.deepest, int(self.depth[node]))
        self.size += 1
        return node


class _Boxes:
    """The columns' boxes at the node the linear program stands at: how many decisions of the path hold each
    column at 0 (``ban``) and at 1 (``one``), the columns held at 0 for good (``glob``), and the boxes these give.
    ``conflicts`` counts the columns the path holds at 1 that something holds at 0: a node with one has no point
    at or below the incumbent's threshold."""

    def __init__(self, mem: np.ndarray, n: int):
        nc = mem.shape[0]
        self.mem = mem
        self.start, self.cols = _unit_lists(mem, n)
        self.ban = np.zeros(nc, dtype=np.int64)
        self.one = np.zeros(nc, dtype=np.int64)
        self.glob = np.zeros(nc, dtype=np.bool_)
        self.lo = np.zeros(nc)
        self.up = np.ones(nc)
        self.conf = np.zeros(nc, dtype=np.int64)
        self.conflicts = 0
        self._stamp = np.zeros(nc, dtype=np.int64)
        self._touched = np.zeros(nc, dtype=np.int64)
        self._fixed = np.zeros(nc, dtype=np.int64)
        self._stack = np.zeros(64, dtype=np.int64)
        self._tick = 0

    def move(self, tree: _Tree, cur: int, tgt: int) -> np.ndarray:
        """Take the boxes from node ``cur``'s to node ``tgt``'s; the columns whose box changed."""
        if self._stack.shape[0] < tree.deepest + 1:
            self._stack = np.zeros(2 * (tree.deepest + 1), dtype=np.int64)
        self._tick += 1
        changed, dconf = _switch(cur, tgt, tree.parent, tree.kind, tree.a, tree.b, tree.depth, self.mem, self.start,
                                 self.cols, self.ban, self.one, self.glob, self.lo, self.up, self.conf, self._stamp,
                                 self._touched, self._stack, self._tick)
        self.conflicts += int(dconf)
        return self._touched[:changed].copy()

    def fix(self, dhi: np.ndarray, gap: float):
        """Hold at 0 for good the columns whose ``max(0, dhi)`` reaches ``gap``; those columns, and the ones among
        them whose box changed."""
        nf, nch, dconf = _fix(dhi, gap, self.glob, self.one, self.lo, self.up, self.conf, self._fixed, self._touched)
        self.conflicts += int(dconf)
        return self._fixed[:nf].copy(), self._touched[:nch].copy()


# --- the solver -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CoverBnBResult:
    """One solve of the cover program.

    ``status`` is ``"optimal"`` (the search ended with a cover), ``"infeasible"`` (it ended with none: no exact
    cover uses ``min_columns`` columns and meets the rows) or ``"node_limit"``. ``columns`` are the chosen
    columns in increasing order (None when no cover was found) and ``objective`` the sum of their costs, correctly
    rounded (infinite when there is none). ``dual_bound`` is a number no cover that meets the rows costs less
    than, with its rounding bounded (module docstring); it is infinite when the program is infeasible, and at the
    end of a search it trails ``objective`` by at most the gap asked for plus the rounding of the bounds.
    ``nodes`` counts the nodes examined, ``lp_iterations`` the simplex iterations over all of them,
    ``max_depth`` the deepest node, ``incumbent_node`` the node that found the returned cover (0 when none),
    ``cuts_added`` the root's cut rows and ``cuts_kept`` those left once the slack ones were deleted,
    ``columns_fixed`` the columns held at 0 by reduced cost or left out of a large program's last round,
    ``variable_branches`` the branches on a column, and ``open_nodes`` the nodes left open by a node limit."""

    status: str
    columns: Optional[np.ndarray]
    objective: float
    dual_bound: float
    nodes: int
    lp_iterations: int
    max_depth: int
    incumbent_node: int
    cuts_added: int
    cuts_kept: int
    columns_fixed: int
    variable_branches: int
    open_nodes: int


def _cost_scale(cost: np.ndarray) -> float:
    """The power of two that puts the largest cost magnitude in [2^29, 2^30), 1 when every cost is 0: the linear
    program's tolerances are absolute, so the costs' units decide what it can tell apart, and a power of two
    multiplies exactly. The exponent is capped at 1023, the largest power of two."""
    top = float(np.max(np.abs(cost))) if cost.size else 0.0
    if top == 0.0:
        return 1.0
    _, e = math.frexp(top)                                   # top = m 2^e, 0.5 <= m < 1
    return math.ldexp(1.0, min(30 - e, 1023))


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger,
    so the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)


def _integer(value, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < least:
        raise MlsynthConfigError(f"{name} must be an integer of at least {least}; got {value!r}.")
    return int(value)


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise MlsynthConfigError(f"{name} must be a number; got {value!r}.")
    return float(value)


def _check_rows(rows, nc: int, row_tol: float):
    """``rows`` as (coefficients by column, lower, upper), the bounds widened by ``row_tol``."""
    if rows is None:
        return np.zeros((0, nc)), np.zeros(0), np.zeros(0)
    if not isinstance(rows, (tuple, list)) or len(rows) != 3:
        raise MlsynthConfigError(f"rows must be None or (coefficients, lower, upper); got {rows!r}.")
    try:
        coef = np.asarray(rows[0], dtype=float)
        lower = np.asarray(rows[1], dtype=float)
        upper = np.asarray(rows[2], dtype=float)
    except (TypeError, ValueError) as exc:
        raise MlsynthConfigError(f"rows must hold numbers; got {rows!r}.") from exc
    if coef.ndim != 2 or coef.shape[1] != nc or lower.shape != (coef.shape[0],) or upper.shape != lower.shape:
        raise MlsynthConfigError(f"rows must be a coefficient for each of the {nc} columns in each row and a lower "
                                 f"and an upper bound for each row; got shapes {coef.shape}, {lower.shape} and "
                                 f"{upper.shape}.")
    if not np.all(np.isfinite(coef)):
        raise MlsynthDataError("rows: the coefficients must be finite.")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise MlsynthDataError("rows: each row needs lower <= upper, and neither may be NaN.")
    if np.any(np.isinf(lower) & np.isinf(upper)) or np.any(lower == np.inf) or np.any(upper == -np.inf):
        raise MlsynthDataError("rows: each row needs a finite lower or a finite upper bound.")
    return coef, lower - row_tol, upper + row_tol


def _widen(lower: np.ndarray, upper: np.ndarray):
    """The rows the relaxation and the bounds are given: each bound moved one float outward. A cover is admitted
    when the correctly rounded sum of its coefficients is inside the bounds, and then the exact sum is inside the
    next float beyond each (rounding to nearest keeps order), so every admitted cover is a point of these rows."""
    return np.nextafter(lower, -np.inf), np.nextafter(upper, np.inf)


def _check_sets(sets, n: int) -> np.ndarray:
    if not isinstance(sets, np.ndarray) or sets.dtype != np.bool_ or sets.ndim != 2 or sets.shape[1] != n:
        raise MlsynthConfigError(f"separator must return a boolean array with a row for each set and a column for "
                                 f"each of the {n} units; got {sets!r}.")
    if sets.shape[0] and np.any(sets.sum(axis=1) % 2 == 0):
        raise MlsynthConfigError("separator returned a set with an even number of units; only an odd set gives a "
                                 "row every cover meets.")
    return sets


def solve_cover(members, cost, units: int, *, min_columns: int = 1, rows=None, row_tol: float = 1e-9,
                rel_gap: float = 0.0, abs_gap: float = 0.0, separator: Optional[Callable] = None,
                cut_rounds: Optional[int] = None, node_limit: Optional[int] = None, verbose: bool = False,
                name: str = "cover B&B") -> CoverBnBResult:
    """The cheapest exact cover of ``units`` units by the columns ``members`` that uses at least ``min_columns``
    columns and meets ``rows``, by branch and bound on the cover simplex (module docstring).

    ``members`` is an integer array with a row for each column listing its units, padded with ``-1`` (a row of
    ``-1`` alone is a column with no unit); ``cost`` the columns' costs. ``rows`` is None or
    ``(coefficients, lower, upper)``: a row of coefficients, one for each column, and a lower and an upper bound
    for each side row, either of which may be infinite; a row is met within ``row_tol``. The search stops when no
    cover can cost less than the incumbent by more than
    ``max(abs_gap, rel_gap * |incumbent|)`` (both 0 by default), or at ``node_limit`` nodes. ``separator``, when
    given, is called at the root with the members of the columns in the point's support and their values, until it
    names no set the point violates or ``cut_rounds`` times (None, the default, for no such limit), and returns a
    boolean array with a row for each odd set of units to cut on. ``verbose``
    logs a line a node under ``name``.

    Raises :class:`MlsynthConfigError` for an argument of the wrong type or shape, or a separator that returns
    anything but odd sets, and :class:`MlsynthDataError` for a unit that does not exist or is listed twice, a cost
    or coefficient that is not finite, costs so large that their sum over a cover overflows, row bounds out of
    order, or a tolerance or gap out of its range."""
    n = _integer(units, "units", 1)
    k = _integer(min_columns, "min_columns", 0)
    rounds = None if cut_rounds is None else _integer(cut_rounds, "cut_rounds", 0)
    limit = None if node_limit is None else _integer(node_limit, "node_limit", 1)
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be a bool; got {verbose!r}.")
    if not isinstance(name, str):
        raise MlsynthConfigError(f"name must be a string; got {name!r}.")
    if separator is not None and not callable(separator):
        raise MlsynthConfigError(f"separator must be callable or None; got {separator!r}.")
    row_tol, rel_gap, abs_gap = _number(row_tol, "row_tol"), _number(rel_gap, "rel_gap"), _number(abs_gap, "abs_gap")
    if not (0.0 <= row_tol < math.inf):
        raise MlsynthDataError(f"row_tol must be finite and not negative; got {row_tol!r}.")
    if not (0.0 <= rel_gap < 1.0):
        raise MlsynthDataError(f"rel_gap must be in [0, 1); got {rel_gap!r}.")
    if not (0.0 <= abs_gap < math.inf):
        raise MlsynthDataError(f"abs_gap must be finite and not negative; got {abs_gap!r}.")
    try:
        mem = np.asarray(members)
        c = np.asarray(cost, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MlsynthConfigError("members must be an integer array and cost numbers.") from exc
    if mem.ndim != 2 or mem.dtype.kind not in "iu" or mem.shape[1] < 1:
        raise MlsynthConfigError(f"members must be an integer array with a row for each column; got shape "
                                 f"{mem.shape} and dtype {mem.dtype}.")
    mem = np.ascontiguousarray(mem, dtype=np.int64)
    nc, width = mem.shape
    if c.shape != (nc,):
        raise MlsynthConfigError(f"cost must hold a cost for each of the {nc} columns; got shape {c.shape}.")
    coef, slo, sup = _check_rows(rows, nc, row_tol)
    wlo, wup = _widen(slo, sup)
    finite = bool(np.all(np.isfinite(c)))
    most = min(nc, n + int(np.count_nonzero(np.all(mem < 0, axis=1))))   # a column for each unit, and those of none
    if finite and nc and not math.isfinite(float(np.max(np.abs(c))) * most):
        raise MlsynthDataError("cost: the costs are too large for the sum over a cover to be finite.")
    scale = _cost_scale(c) if finite else 1.0
    cs = c * scale
    lp = CoverLP(n, float(k), width)
    lp.add_columns(mem, cs)                                   # refuses a bad unit or cost; nothing is built before
    nuser = coef.shape[0]
    if nuser:
        lp.add_rows(coef, wlo, wup)
    if verbose:
        _ensure_handler()
    search = _Search(lp, mem, cs, scale, c, n, k, coef, slo, sup, wlo, wup, rel_gap, abs_gap, separator, rounds,
                     limit, bool(verbose), name)
    return search.run()


class _Search:
    """One run of the branch and bound: the linear program, the tree, the boxes and the incumbent."""

    def __init__(self, lp, mem, cs, scale, cost, n, k, coef, ulo, uup, slo, sup, rel_gap, abs_gap, separator, rounds,
                 limit, verbose, name, cap=math.inf):
        self.lp, self.mem, self.cs, self.scale, self.cost = lp, mem, cs, scale, cost
        self.n, self.k, self.nc, self.width = n, k, mem.shape[0], mem.shape[1]
        self.empty = np.all(mem < 0, axis=1)                         # the columns with no unit
        self.nuser = coef.shape[0]                                   # the caller's rows come first among the side rows
        self.ulo, self.uup = ulo, uup                                # the bounds a cover is checked against
        self.srows, self.slo, self.sup = coef, slo, sup              # every side row, by row, as the relaxation has it
        self.sets = np.zeros((0, n), dtype=np.bool_)                 # the odd set of each cut row, in the rows' order
        self.cap = cap                                               # only covers that cost less than this are wanted
        self._sync()
        self.rel_gap, self.abs_gap = rel_gap, abs_gap * scale
        self.separator, self.rounds, self.limit = separator, rounds, limit
        self.verbose, self.name = verbose, name
        self.tree, self.boxes = _Tree(), _Boxes(mem, n)
        self.inc, self.best, self.inc_node = math.inf, None, 0
        self.dual = math.inf                                         # the least safe value of anything closed
        self.nodes = self.iters = self.cuts_added = self.cuts_kept = self.fixed = self.varbr = 0
        self.root = None                                             # (safe, hi, dlo, dhi) of the root's multipliers
        self.heap: list = []
        self.tick = 0
        self.zero = np.zeros(self.nc)
        self._pivots = 0
        self.dlo, self.dhi = np.zeros(self.nc), np.zeros(self.nc)
        self.f = np.zeros((n, n))
        self.count = np.zeros(n, dtype=np.int64)
        self.pairs = np.zeros((n * (n - 1) // 2 + 1, 2), dtype=np.int64)
        self.out = np.zeros(3, dtype=np.int64)
        self.t0 = time.perf_counter() if verbose else 0.0

    # ---- pieces -----------------------------------------------------------------------------------------------

    def _sync(self) -> None:
        """The side rows by column, and every row's bounds in the multipliers' order, from the rows as kept."""
        self.side = np.ascontiguousarray(self.srows.T)
        self.rlo = np.concatenate([np.ones(self.n), [float(self.k)], self.slo])
        self.rup = np.concatenate([np.ones(self.n), [np.inf], self.sup])
        self.y = np.zeros(self.n + 1 + self.srows.shape[0])

    def _threshold(self) -> float:
        """What a bound must reach for its node to hold nothing the search still wants: the incumbent less the gap,
        or with no cover yet the cap (infinite unless the search is one round of a larger one)."""
        if self.best is None:
            return self.cap
        return self.inc - max(self.abs_gap, self.rel_gap * abs(self.inc))

    def _bound(self, res, dlo=None, dhi=None):
        """The safe and plain values of a solve's multipliers over the boxes the program stands at."""
        y, n = self.y, self.n
        y[:n] = res.pi
        y[n] = res.sigma
        y[n + 1:] = res.mu
        return _safe_bound(self.mem, self.side, self.cs, self.boxes.lo, self.boxes.up, self.rlo, self.rup, y, n,
                           self.dlo if dlo is None else dlo, self.dhi if dhi is None else dhi)

    def _solve(self, cutoff: bool):
        threshold = self._threshold()
        res = self.lp.solve(cutoff=threshold) if cutoff and threshold < math.inf else self.lp.solve()
        self.iters += res.iterations
        self._pivots += res.iterations
        return res

    def _set(self, columns: np.ndarray) -> None:
        if columns.size:
            self.lp.set_bounds(columns, self.boxes.lo[columns], self.boxes.up[columns])

    def _is_cover(self, sel: np.ndarray) -> bool:
        """Whether the columns ``sel`` cover every unit once, number at least ``min_columns`` and meet the rows."""
        units = self.mem[sel].ravel()
        units = units[units >= 0]
        if units.size != self.n or np.unique(units).size != self.n or sel.size < self.k:
            return False
        for t in range(self.nuser):
            v = math.fsum(self.srows[t, sel].tolist())
            if not (self.ulo[t] <= v <= self.uup[t]):
                return False
        return True

    def _take(self, sel: np.ndarray, node: int) -> None:
        """Make the cover ``sel`` the incumbent if it is cheaper (and below the cap), and fix what the root's reduced
        costs then rule out."""
        z = math.fsum(self.cs[sel].tolist())
        if z >= min(self.inc, self.cap):
            return
        self.inc, self.best, self.inc_node = z, sel, node
        newly = self._refix()
        if self.verbose:
            logger.info("%s cover cost %.12g at node %d fixed %d", self.name, z / self.scale, node, newly)

    def _refix(self) -> int:
        if self.root is None:
            return 0
        safe0, hi0, dlo0, dhi0 = self.root
        fixed, changed = self.boxes.fix(dhi0, self._threshold() - hi0)
        if fixed.size:
            # A cover holding a fixed column costs at least the root's safe value plus that column's safe reduced
            # cost when positive; the sum is rounded once, and 4u of its size covers that.
            v = safe0 + max(0.0, float(dlo0[fixed].min()))
            self.dual = min(self.dual, v - (4.0 * _U * abs(v) + _TINY))
            self.fixed += int(fixed.size)
            self._set(changed)
        return int(fixed.size)

    def _log(self, node, depth, status, safe, outcome) -> None:
        if self.best is None:
            gap, inc = "inf", "none"
        else:
            least = min(self.heap[0][3] if self.heap else self.inc, safe if outcome.startswith("branch") else
                        self.inc, self.inc)
            gap = "%.3g" % ((self.inc - least) / (abs(self.inc) if self.inc != 0.0 else 1.0))
            inc = "%.12g" % (self.inc / self.scale)
        logger.info("%s node %d depth %d lp %s bound %.12g incumbent %s gap %s pivots %d -> %s open %d t %.3f",
                    self.name, node, depth, status, safe / self.scale, inc, gap, self._pivots, outcome,
                    len(self.heap), time.perf_counter() - self.t0)

    # ---- the root's cuts --------------------------------------------------------------------------------------

    def _purge(self) -> bool:
        """Delete the cut rows whose logical is basic: slack at the point, so deleting them moves neither the point
        nor the bound (:meth:`~.cover_simplex.CoverLP.delete_rows`). Whether there were any."""
        u, t = self.nuser, self.srows.shape[0]
        if t == u:
            return False
        slack = np.flatnonzero(np.asarray(self.lp.basis()[2])[self.n + 1:] == 2)
        slack = slack[slack >= u]
        if slack.size == 0:
            return False
        self.lp.delete_rows(slack)
        keep = np.ones(t, dtype=np.bool_)
        keep[slack] = False
        self.srows, self.slo, self.sup = self.srows[keep], self.slo[keep], self.sup[keep]
        self.sets = self.sets[keep[u:]]
        return True

    def _cut(self, res):
        """Rounds of the separator's cuts, until it names no set the point violates, a solve leaves the point where
        it was, or ``cut_rounds`` are spent. Whenever the bound has risen since the last purge the slack cut rows
        are deleted. Returns the last solve, which is optimal unless a cut left the program with no point."""
        purged = -math.inf
        r = 0
        while self.rounds is None or self.rounds > 0:
            x = res.x
            supp = np.flatnonzero(x > INT_TOL)
            if not np.any(x[supp] < 1.0 - INT_TOL):
                break
            sets = _check_sets(self.separator(self.mem[supp].copy(), x[supp].copy()), self.n)
            par, act = np.zeros((sets.shape[0], self.nc)), np.zeros(sets.shape[0])
            _parity_rows(self.mem, sets, x, par, act)
            missed = act < 1.0 - CUT_VIOLATION
            k = int(missed.sum())
            if k == 0:
                break
            if res.bound > purged:
                self._purge()
                purged = res.bound
            if self.rounds is not None:
                self.rounds -= 1
            r += 1
            par = par[missed]
            self.lp.add_rows(par, np.ones(k), np.full(k, np.inf))
            self.srows = np.vstack([self.srows, par])
            self.slo = np.concatenate([self.slo, np.ones(k)])
            self.sup = np.concatenate([self.sup, np.full(k, np.inf)])
            self.sets = np.vstack([self.sets, sets[missed]])
            self.cuts_added += k
            res = self._solve(False)
            if self.verbose:
                logger.info("%s cuts round %d added %d rows %d pivots %d bound %.12g", self.name, r, k,
                            self.sets.shape[0], res.iterations, res.bound / self.scale)
            if res.status != "optimal" or res.iterations == 0:
                break
        if res.status == "optimal" and self._purge():
            res = self._solve(False)                                 # no iteration: the multipliers of the rows left
        self._sync()
        self.cuts_kept = self.sets.shape[0]
        if self.verbose and self.cuts_added:
            logger.info("%s cuts kept %d of %d bound %.12g", self.name, self.cuts_kept, self.cuts_added,
                        res.bound / self.scale)
        return res

    # ---- a large program --------------------------------------------------------------------------------------

    def _part(self, keep: np.ndarray, cap: float, name: str) -> "_Search":
        """The search of the columns ``keep`` alone, under this one's rows, for covers that cost less than
        ``cap``."""
        mem, cs, rows = self.mem[keep], self.cs[keep], self.srows[:, keep]
        lp = CoverLP(self.n, float(self.k), self.width)
        lp.add_columns(mem, cs)
        if rows.shape[0]:
            lp.add_rows(rows, self.slo, self.sup)
        part = _Search(lp, mem, cs, self.scale, self.cost[keep], self.n, self.k, rows, self.ulo, self.uup, self.slo,
                       self.sup, self.rel_gap, self.abs_gap / self.scale, None, 0, None, self.verbose, name, cap)
        part.nuser, part.sets, part.t0 = self.nuser, self.sets, self.t0
        return part

    def _sift(self) -> bool:
        """Whether the root's cuts leave the program a point, found on few columns: the separator's rounds on the
        columns of least reduced cost, then every column outside whose reduced cost at the multipliers they end on
        is negative (past its rounding) joins, and the rounds go on, until none does. The rows, and the root's bound
        and reduced costs over every column, are then those of the last multipliers. When the few columns have no
        point under the rows, every column joins; when all of them have none the rows stay and the bound is the one
        from before the cuts."""
        base = self.srows
        order = np.argsort(self.root[3], kind="stable")
        keep = np.sort(order[:START_COLUMNS * self.n])
        inside = np.zeros(self.nc, dtype=np.bool_)
        inside[keep] = True
        part = self._part(keep, math.inf, self.name)
        part.separator, part.rounds = self.separator, self.rounds
        res = part._solve(False)
        while True:
            if res.status == "optimal":
                res = part._cut(res)
            par = np.zeros((part.sets.shape[0], self.nc))
            _parity_rows(self.mem, part.sets, self.zero, par, np.zeros(part.sets.shape[0]))
            self.srows = np.vstack([base, par])
            self.slo, self.sup, self.sets = part.slo, part.sup, part.sets
            self._sync()
            if res.status == "optimal":
                dlo, dhi = np.zeros(self.nc), np.zeros(self.nc)
                safe, plain = self._bound(res, dlo, dhi)
                new = np.flatnonzero(~inside & (dhi < 0.0))
            else:
                new = np.flatnonzero(~inside)
            if self.verbose:
                logger.info("%s columns %d lp %s bound %.12g joining %d", self.name, keep.size, res.status,
                            res.bound / self.scale, new.size)
            if new.size == 0:
                break
            part.lp.add_columns(self.mem[new], self.cs[new], side=self.srows[:, new])
            inside[new] = True
            keep = np.concatenate([keep, new])
            part.mem, part.cs, part.nc, part.srows = self.mem[keep], self.cs[keep], keep.size, self.srows[:, keep]
            res = part._solve(False)
        self.iters += part.iters
        self.cuts_added, self.cuts_kept = part.cuts_added, self.sets.shape[0]
        if res.status != "optimal":
            return False
        self.root = (safe, plain + (plain - safe), dlo, dhi)
        x = res.x
        if not np.any((x > INT_TOL) & (x < 1.0 - INT_TOL)):
            sel = np.sort(keep[x > 0.5])
            if self._is_cover(sel):
                self._take(sel, self.nodes)
        return True

    def _rounds(self):
        """The search of a large program (module docstring, "Large programs"). Returns the status and the number of
        open nodes."""
        separator, self.separator = self.separator, None
        out = self._evaluate(0, -math.inf, -math.inf, -math.inf)
        self.separator = separator
        if out is None:
            return ("infeasible" if self.best is None else "optimal"), 0
        if self.root is None:                                        # no multipliers to choose columns by
            return self._tree(out)
        # With no point under the cuts the one round is the whole program, whose root proves it.
        m = START_COLUMNS * self.n
        if separator is not None and self.rounds != 0 and not self._sift():
            m = self.nc
        safe, hi, dlo, _ = self.root
        d = np.maximum(dlo, 0.0)
        ranked = np.sort(d)
        r = 0
        self.dual = safe                                             # from here on, what is proved of every cover
        while True:
            threshold = self._threshold()
            if hi >= threshold:                                      # the cuts' point is a cover, and the cheapest
                return "optimal", 0
            if self.limit is not None and self.nodes >= self.limit:
                return "node_limit", 1
            while 2 * m < self.nc and ranked[m] == 0.0:              # a cap at the root value holds no cover
                m *= 2
            reach = float(ranked[m]) if 2 * m < self.nc else math.inf
            last = hi + reach >= threshold
            if last:
                reach = threshold - hi
            cap = hi + reach
            keep = np.flatnonzero(d < reach)
            r += 1
            if self.verbose:
                logger.info("%s round %d columns %d of %d cap %.12g", self.name, r, keep.size, self.nc,
                            cap / self.scale)
            part = self._part(keep, cap, "%s round %d" % (self.name, r))
            part.limit = None if self.limit is None else self.limit - self.nodes
            status, left = part._tree()
            # A cover the round left out holds a column outside it, and costs at least the root's safe value plus
            # that column's safe reduced cost when positive; the sum is rounded once, and 4u of its size covers it.
            rest = np.ones(self.nc, dtype=np.bool_)
            rest[keep] = False
            bound = part._least()
            if keep.size < self.nc:
                v = safe + max(0.0, float(dlo[rest].min()))
                bound = min(bound, v - (4.0 * _U * abs(v) + _TINY))
            self.dual = max(self.dual, bound)
            if part.best is not None:
                self.inc, self.best, self.inc_node = part.inc, keep[part.best], self.nodes + part.inc_node
            self.nodes += part.nodes
            self.iters += part.iters
            self.varbr += part.varbr
            self.tree.deepest = max(self.tree.deepest, part.tree.deepest)
            self.fixed = self.nc - keep.size + part.fixed
            if status == "node_limit" or last or part.best is not None:
                return (status if status == "node_limit" or self.best is None else "optimal"), left
            m *= 2

    # ---- one node ---------------------------------------------------------------------------------------------

    def _free_column(self) -> int:
        free = np.flatnonzero(self.boxes.lo < self.boxes.up)
        return int(free[0]) if free.size else -1

    def _unsolved(self, k, depth, status, safe, plain, hi):
        """A node whose relaxation gave no point and no proof: branch on its first free column, or, with none,
        check the one point it holds."""
        j = self._free_column()
        if j >= 0:
            self.varbr += 1
            if self.verbose:
                self._log(k, depth, status, safe, "branch column %d" % j)
            return safe, plain, hi, (ONE, j, -1), (ZERO, j, -1)
        sel = np.flatnonzero(self.boxes.lo == 1.0)
        if self._is_cover(sel):
            # The node's one cover: its cost is summed with one rounding, and 4u of its size covers that.
            z = math.fsum(self.cs[sel].tolist())
            self.dual = min(self.dual, z - (4.0 * _U * abs(z) + _TINY))
            self._take(sel, k)
        if self.verbose:
            self._log(k, depth, status, safe, "point")
        return None

    def _evaluate(self, node: int, safe_in: float, plain_in: float, hi_in: float):
        """Examine the node the program stands at. Returns None when it closes, or its bounds (safe, plain, with
        allowance) and the decisions of its two children, the first the one to dive into."""
        self.nodes += 1
        self._pivots = 0
        k, depth = self.nodes, int(self.tree.depth[node])            # k: the node's place in the order examined
        boxes = self.boxes
        if boxes.conflicts:
            # The path holds at 1 a column fixed at 0 by reduced cost: every cover here is one the fixing set aside.
            if self.verbose:
                self._log(k, depth, "none", safe_in, "fixed")
            return None
        res = self._solve(True)
        if res.status == "cutoff":
            safe, plain = self._bound(res)
            if plain + (plain - safe) >= self._threshold():
                self.dual = min(self.dual, max(safe, safe_in))
                if self.verbose:
                    self._log(k, depth, "cutoff", safe, "cutoff")
                return None
            res = self._solve(False)                       # the safe evaluation does not confirm the stop: go on
        if node == 0 and res.status == "optimal" and self.separator is not None and self.rounds != 0:
            res = self._cut(res)
        status = res.status
        if status == "infeasible":
            if _ray_proves(self.mem, self.side, boxes.lo, boxes.up, self.rlo, self.rup, res.ray, self.n, self.zero,
                           self.dlo):
                if self.verbose:
                    self._log(k, depth, status, math.inf, "infeasible")
                return None
            return self._unsolved(k, depth, status, safe_in, plain_in, hi_in)
        root = node == 0 and status == "optimal"
        dlo, dhi = (np.zeros(self.nc), np.zeros(self.nc)) if root else (None, None)
        safe, plain = self._bound(res, dlo, dhi)
        hi = max(plain + (plain - safe), hi_in)
        safe, plain = max(safe, safe_in), max(plain, plain_in)
        if root:
            self.root = (safe, hi, dlo, dhi)
        if hi >= self._threshold():
            self.dual = min(self.dual, safe)
            if self.verbose:
                self._log(k, depth, status, safe, "bound")
            return None
        if status != "optimal":
            return self._unsolved(k, depth, status, safe, plain, hi)
        _assess(res.x, self.mem, boxes.lo, boxes.up, self.count, self.f, self.pairs, self.out)
        code, a, b = int(self.out[0]), int(self.out[1]), int(self.out[2])
        if code == INTEGRAL:
            sel = np.flatnonzero(res.x > 0.5)
            if self._is_cover(sel):
                self.dual = min(self.dual, safe)
                self._take(sel, k)
                if self.verbose:
                    self._log(k, depth, status, safe, "integral")
                return None
            # The relaxation's tolerance admitted a point the rows refuse: branch on a column of it not yet held
            # at 1. With every one held, the node's other covers are this point with columns of no unit added (the
            # point covers every unit already), so the branch is on the first such column still free; with none,
            # the node holds no cover.
            loose = sel[boxes.lo[sel] == 0.0]
            if loose.size == 0:
                loose = np.flatnonzero(self.empty & (boxes.lo < boxes.up))
            if loose.size == 0:
                if self.verbose:
                    self._log(k, depth, status, safe, "point")
                return None
            code, a, b = COLUMN, int(loose[0]), -1
        if code == PAIR:
            if self.verbose:
                self._log(k, depth, status, safe, "branch pair %d %d" % (a, b))
            return safe, plain, hi, (TOGETHER, a, b), (APART, a, b)
        self.varbr += 1
        if self.verbose:
            self._log(k, depth, status, safe, "branch column %d" % a)
        return safe, plain, hi, (ONE, a, -1), (ZERO, a, -1)

    # ---- the search -------------------------------------------------------------------------------------------

    def run(self) -> CoverBnBResult:
        if self.nc == 0:
            return self._result("infeasible", 0)
        if self.nc <= 2 * START_COLUMNS * self.n:
            return self._result(*self._tree())
        return self._result(*self._rounds())

    def _tree(self, root=None):
        """The branch and bound over this search's columns, from ``root``, what :meth:`_evaluate` returned for node
        0, or from the start (None). Returns the status and the number of open nodes."""
        tree, heap = self.tree, self.heap
        cur = 0
        out = self._evaluate(0, -math.inf, -math.inf, -math.inf) if root is None else root
        while True:
            if out is not None:
                safe, plain, hi, first, second = out
                nxt = tree.add(cur, *first)
                other = tree.add(cur, *second)
                self.tick += 1
                heapq.heappush(heap, (plain, self.tick, other, safe, hi))
                if self.limit is not None and self.nodes >= self.limit:
                    self.tick += 1
                    heapq.heappush(heap, (plain, self.tick, nxt, safe, hi))
                    return "node_limit", len(heap)
                bounds = (safe, plain, hi)
            else:
                nxt = -1
                while heap:
                    plain, _, node, safe, hi = heapq.heappop(heap)
                    if hi >= self._threshold():
                        self.dual = min(self.dual, safe)            # closed by a cover found since it was made
                        continue
                    nxt, bounds = node, (safe, plain, hi)
                    break
                if nxt < 0:
                    break
                if self.limit is not None and self.nodes >= self.limit:
                    self.tick += 1
                    heapq.heappush(heap, (plain, self.tick, nxt, safe, hi))
                    return "node_limit", len(heap)
            self._set(self.boxes.move(tree, cur, nxt))
            cur = nxt
            out = self._evaluate(cur, *bounds)
        return ("optimal" if self.best is not None else "infeasible"), 0

    def _least(self) -> float:
        """The least a cover the search still allows for can cost: over what it closed, what it found and what is
        open."""
        return min([self.dual, self.inc] + [entry[3] for entry in self.heap])

    def _result(self, status: str, open_nodes: int) -> CoverBnBResult:
        if self.best is None:
            columns, objective = None, math.inf
        else:
            columns = np.sort(self.best).astype(np.int64)
            objective = math.fsum(self.cost[columns].tolist())
        dual = self._least()
        dual = dual / self.scale if math.isfinite(dual) else dual
        if self.verbose:
            logger.info("%s done status %s nodes %d pivots %d objective %.12g bound %.12g cuts %d kept %d fixed %d "
                        "t %.3f", self.name, status, self.nodes, self.iters, objective, dual, self.cuts_added,
                        self.cuts_kept, self.fixed, time.perf_counter() - self.t0)
        return CoverBnBResult(status=status, columns=columns, objective=objective, dual_bound=dual, nodes=self.nodes,
                              lp_iterations=self.iters, max_depth=self.tree.deepest, incumbent_node=self.inc_node,
                              cuts_added=self.cuts_added, cuts_kept=self.cuts_kept, columns_fixed=self.fixed,
                              variable_branches=self.varbr, open_nodes=open_nodes)
