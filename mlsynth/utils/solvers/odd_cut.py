"""Odd sets of units whose parity rows a point violates, for covers by columns of at most two units.

A cover program chooses columns, each a set of units, so that every unit is in one chosen column
(:mod:`mlsynth.utils.solvers.cover_bnb`). Take a set S with an odd number of units. The chosen columns split S
among them, and an odd number is not a sum of even ones, so one of them meets S in an odd number of units: the row
"the columns meeting S oddly sum to at least 1" holds for every cover. A point of the linear relaxation can violate
it, and the branch and bound adds the rows its point violates. When no column holds more than two units, the most
violated row is a lightest cut of a graph, and :func:`odd_cut_sets` finds it.

The graph. Its nodes are the units and one more, d. A column over two units is an edge between them, a column over
one unit an edge from it to d, each with the column's value as its weight; a column of no unit meets every set in
zero units and is no edge. For a set S of units, the columns that meet S oddly are the pairs with one unit in S and
the columns of one unit in S, which are the edges with one end in S. So the value of S's row at the point is the
weight of the cut between S and the other nodes, and the row is violated when that weight is below 1.

Odd cuts. Let T be the units, and d with them when their number is odd, so that T has an even number of nodes. A
cut is T-odd when one side holds an odd number of T's nodes; the other side then does too, and the side without d
is a set of an odd number of units. The odd sets of units are the T-odd cuts, and the most violated row is a
lightest T-odd cut.

The tree. A cut tree of the graph is a tree on its nodes in which, for each edge x ~ y, the two parts the tree
falls into without that edge are a lightest cut between x and y. One of the edges whose parts are T-odd gives a
lightest T-odd cut (Letchford and Theis, "Odd minimum cut sets and b-matchings revisited", arXiv:math/0607088v1,
2006, Theorem 3.1, p. 5, with the tree defined by their condition (6), p. 4; they give the theorem as Padberg and
Rao's and the proof as Rizzi's, and neither of those papers was checked). The proof is three steps. The tree's
T-odd edges meet each node of T an odd number of times and every other node an even number, so an odd number of
them cross any T-odd set U. Take one, x ~ y: U is a cut between x and y, so the edge's own parts, a lightest such
cut, weigh no more than U. And they are T-odd. So :func:`_odd_sides` reads the answer off the tree: each T-odd
edge lighter than the limit gives a violated row, and the lightest of them the most violated row there is.

Building the tree. :func:`_cut_tree` runs one maximum flow for each node but node 0, on the graph itself. Every
node starts as a child of node 0. For s = 1, 2, ..., with t the parent s has by then, a maximum flow from s to t
gives a lightest cut between them, X being the side of s: the nodes s still reaches when no more flow fits
(Bazaraa, Jarvis and Sherali, Linear Programming and Network Flows, 4th ed., Wiley 2010, sect. 12.1, pp. 611-612,
whose proof of Theorem 12.1 shows that set's cut weighs what the flow carries). The other children of t inside X
become children of s. If t's own parent is inside X, s takes t's place under it, with the weight t's edge had,
and t becomes a child of s; in every case the edge between s and t takes the flow's value. The rule is Gusfield's
by Hartmann and Wagner's account ("Dynamic Gomory-Hu tree construction - fast and simple", arXiv:1310.0178v1, 2013,
sect. 2, pp. 3-4, who state as their Lemmas 2 and 3 the two results it rests on and give their source as his 1990
paper); that paper was not available, and the proof that the tree this ends with is a cut tree was not checked.
No row depends on it. A set this module returns gives a row every cover meets because the set is odd, which the
branch and bound checks, and the row is added only when the point violates it, which the branch and bound
computes from the row itself. What the tree's property decides is whether a violated row is found whenever one
exists, and the tests compare that with the enumeration of every odd set, and each edge of the tree with the
enumeration of every cut between its ends.

Each flow is found by sending what fits along a path of fewest edges, found breadth first, until s no longer
reaches t; the number of such paths is of the order of nodes times edges (Bazaraa, Jarvis and Sherali, sect. 12.1,
p. 617, who state the bound and leave its proof to their references). An edge that can carry at most ``EPS`` more
counts as full, so a flow stops within ``EPS`` an edge of the most there is; a path fills at least one edge to
exactly zero. The side of s when a flow ends is the same for every maximum flow (it is the smallest side a
lightest cut can have), so with values whose sums are exact the sets do not depend on the order of the columns.

The columns are read once (CLAUDE.md invariant 12). :func:`_edges` checks each column against the rules (its
units between -1 and the last unit, no unit twice, its value finite and not negative) and writes its edge in the
same pass. At a column a rule refuses it stops, and :func:`_refuse` names the rule.

Log. With ``verbose`` the function writes a line for each flow (its source, its sink, its value and the number of
paths it took) and one for the call (nodes, edges, flows, paths, the lightest odd cut, the sets returned and the
limit they are below, seconds), at INFO through this module's logger (CLAUDE.md invariant 10). The flows run in
compiled code, ``LOG_FLOWS`` of them at a time, and the lines of each batch are written when it ends, so the log
of a long call is read while the call runs. Off, the whole call is one compiled piece (:func:`_separate`: the
edges, the flows, the sets) and nothing is written; the two paths run the same three pieces.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError

try:  # numba is the optional ``fast`` extra; without it the same functions run as plain Python
    from numba import njit
except ImportError:  # pragma: no cover - the suite runs with numba installed
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

logger = logging.getLogger(__name__)

#: Compiled code is cached on disk only under this module name.
CANONICAL_NAME = "mlsynth.utils.solvers.odd_cut"
_CACHE = __name__ == CANONICAL_NAME

#: An edge that can carry at most this much more counts as full, and a column of at most this value as absent.
EPS = 1e-12
#: A set is returned when its row is below 1 by more than this.
VIOLATION = 1e-9
#: The most sets one call returns.
MOST = 64
#: With ``verbose``, the flows that run before their lines are written.
LOG_FLOWS = 256


# --- compiled pieces ------------------------------------------------------------------------------------------------

@njit(cache=_CACHE)
def _edges(mem, x, n, eps, eu, ev, ew):  # pragma: no cover - compiled; checked against the array reference
    """The graph's edges from the columns, in one pass and in the columns' order: ``eu[e]``, ``ev[e]`` and
    ``ew[e]`` take the ends and the weight of edge e, and the number of edges is returned. A column is an edge when
    it holds a unit and its value is above ``eps``: between its two units, or from its one unit (in either place)
    to node ``n``. The pass stops and returns -1 at the first column a rule refuses: a unit below -1 or above
    ``n - 1``, the same unit twice, or a value that is negative or not finite."""
    two = mem.shape[1] == 2
    ne = 0
    for j in range(mem.shape[0]):
        a = mem[j, 0]
        b = mem[j, 1] if two else -1
        v = x[j]
        if a < -1 or a >= n or b < -1 or b >= n or (a >= 0 and a == b) or not (v >= 0.0) or v == np.inf:
            return -1
        if a < 0:
            a = b
            b = -1
        if a >= 0 and v > eps:
            eu[ne] = a
            ev[ne] = b if b >= 0 else n
            ew[ne] = v
            ne += 1
    return ne


@njit(cache=_CACHE)
def _cut_tree(nv, eu, ev, ew, eps, parent, weight, sink, value, paths, start,
              stop):  # pragma: no cover - compiled; checked against the enumeration of every cut
    """The flows of the nodes ``start`` up to and not including ``stop`` in the construction of the cut tree of
    the graph on nodes ``0..nv-1`` with an edge between ``eu[k]`` and ``ev[k]`` of weight ``ew[k]`` for each k
    (module docstring). ``parent`` and ``weight`` hold the tree and are updated in place: node v's edge goes to
    ``parent[v]`` and weighs ``weight[v]``, and node 0 is its own parent. They start as zeros, and the tree is
    complete once every node from 1 has had its flow, in order. For the flow of each node s, ``sink[s]``,
    ``value[s]`` and ``paths[s]`` take its sink, its value and the number of paths it took."""
    m = eu.shape[0]
    first = np.zeros(nv + 1, dtype=np.int64)            # node v's arcs are arcs[first[v]:first[v + 1]]
    for k in range(m):
        first[eu[k] + 1] += 1
        first[ev[k] + 1] += 1
    for v in range(nv):
        first[v + 1] += first[v]
    fill = first[:nv].copy()
    arcs = np.empty(2 * m, dtype=np.int64)              # edge k is arc 2k from eu[k] to ev[k] and arc 2k + 1 back
    head = np.empty(2 * m, dtype=np.int64)
    for k in range(m):
        arcs[fill[eu[k]]] = 2 * k
        fill[eu[k]] += 1
        arcs[fill[ev[k]]] = 2 * k + 1
        fill[ev[k]] += 1
        head[2 * k] = ev[k]
        head[2 * k + 1] = eu[k]
    left = np.empty(2 * m)                              # what each arc can still carry
    seen = np.zeros(nv, dtype=np.int64)                 # the search that last reached each node
    via = np.empty(nv, dtype=np.int64)                  # the arc it was reached by
    queue = np.empty(nv, dtype=np.int64)
    stamp = 0
    for s in range(start, stop):
        t = parent[s]
        for k in range(m):
            left[2 * k] = ew[k]
            left[2 * k + 1] = ew[k]
        flow = 0.0
        count = 0
        while True:
            stamp += 1
            seen[s] = stamp
            queue[0] = s
            qh = 0
            qt = 1
            found = False
            while qh < qt and not found:
                v = queue[qh]
                qh += 1
                for p in range(first[v], first[v + 1]):
                    a = arcs[p]
                    w = head[a]
                    if seen[w] != stamp and left[a] > eps:
                        seen[w] = stamp
                        via[w] = a
                        if w == t:
                            found = True
                            break
                        queue[qt] = w
                        qt += 1
            if not found:
                break                                   # the nodes of this last search are the side of s
            room = np.inf
            w = t
            while w != s:
                a = via[w]
                if left[a] < room:
                    room = left[a]
                w = head[a ^ 1]
            w = t
            while w != s:
                a = via[w]
                left[a] -= room
                left[a ^ 1] += room
                w = head[a ^ 1]
            flow += room
            count += 1
        sink[s] = t
        value[s] = flow
        paths[s] = count
        for v in range(nv):
            if v != s and seen[v] == stamp and parent[v] == t:
                parent[v] = s
        if seen[parent[t]] == stamp:
            parent[s] = parent[t]
            parent[t] = s
            weight[s] = weight[t]
            weight[t] = flow
        else:
            weight[s] = flow


@njit(cache=_CACHE)
def _odd_sides(n, parent, weight, limit, most):  # pragma: no cover - compiled; checked against every odd set
    """The odd sets of the ``n`` units that the tree's T-odd edges lighter than ``limit`` give, lightest first and
    the lower node's first among equals, at most ``most`` of them: a boolean row for each over the units, the
    weight of each, and the weight of the lightest T-odd edge of all. The tree is on nodes ``0..n``, node ``n``
    being the extra one (module docstring)."""
    nv = n + 1
    first = np.zeros(nv + 1, dtype=np.int64)            # node v's children are child[first[v]:first[v + 1]]
    for v in range(1, nv):
        first[parent[v] + 1] += 1
    for v in range(nv):
        first[v + 1] += first[v]
    fill = first[:nv].copy()
    child = np.empty(nv, dtype=np.int64)
    for v in range(1, nv):
        child[fill[parent[v]]] = v
        fill[parent[v]] += 1
    order = np.empty(nv, dtype=np.int64)                # the nodes, each before the nodes below it
    place = np.empty(nv, dtype=np.int64)                # and each node's place in that order
    stack = np.empty(nv, dtype=np.int64)
    stack[0] = 0
    top = 1
    k = 0
    while top > 0:
        top -= 1
        v = stack[top]
        place[v] = k
        order[k] = v
        k += 1
        for p in range(first[v], first[v + 1]):
            stack[top] = child[p]
            top += 1
    size = np.ones(nv, dtype=np.int64)                  # the nodes at and below each node,
    odd = np.ones(nv, dtype=np.int64)                   # and how many of them are in T
    odd[n] = n & 1
    for i in range(nv - 1, 0, -1):
        v = order[i]
        size[parent[v]] += size[v]
        odd[parent[v]] += odd[v]
    pick = np.empty(nv, dtype=np.int64)
    npick = 0
    least = np.inf
    for v in range(1, nv):
        if odd[v] & 1:
            if weight[v] < least:
                least = weight[v]
            if weight[v] < limit:
                pick[npick] = v
                npick += 1
    light = pick[:npick]
    ranked = light[np.argsort(weight[light], kind="mergesort")]
    k = min(most, npick)
    sets = np.zeros((k, n), dtype=np.bool_)
    cuts = np.empty(k)
    for i in range(k):
        v = ranked[i]
        lo = place[v]
        hi = lo + size[v]
        extra = lo <= place[n] and place[n] < hi        # the part below v holds the extra node: take the other part
        for u in range(n):
            sets[i, u] = (lo <= place[u] and place[u] < hi) != extra
        cuts[i] = weight[v]
    return sets, cuts, least


@njit(cache=_CACHE)
def _separate(mem, x, n, eps, limit, most):  # pragma: no cover - compiled; checked against every odd set
    """A call without the log, in one piece: the edges (:func:`_edges`), the tree (:func:`_cut_tree`, every flow
    in one batch) and the sets (:func:`_odd_sides`). Returns the sets and the number of edges; for columns a rule
    refuses, no set and -1."""
    k = mem.shape[0]
    eu = np.empty(k, dtype=np.int64)
    ev = np.empty(k, dtype=np.int64)
    ew = np.empty(k, dtype=np.float64)
    ne = _edges(mem, x, n, eps, eu, ev, ew)
    if ne < 0:
        return np.zeros((0, n), dtype=np.bool_), ne
    nv = n + 1
    parent = np.zeros(nv, dtype=np.int64)
    weight = np.zeros(nv, dtype=np.float64)
    sink = np.full(nv, -1, dtype=np.int64)
    value = np.zeros(nv, dtype=np.float64)
    paths = np.zeros(nv, dtype=np.int64)
    _cut_tree(nv, eu[:ne], ev[:ne], ew[:ne], eps, parent, weight, sink, value, paths, np.int64(1), nv)
    sets, _, _ = _odd_sides(n, parent, weight, limit, most)
    return sets, ne


# --- the function ---------------------------------------------------------------------------------------------------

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


def _refuse(mem: np.ndarray, x: np.ndarray, n: int) -> None:
    """Raise for columns the compiled pass refused, naming the rule that refuses them: the values' rule first,
    then the units' range, then a unit listed twice. The pass refuses exactly when one of the three is broken, so
    when the first two hold the third is the one."""
    if not np.all(np.isfinite(x)) or np.any(x < 0.0):
        raise MlsynthDataError("values: each value must be finite and not negative.")
    if int(mem.min()) < -1 or int(mem.max()) >= n:
        raise MlsynthDataError(f"members names a unit outside 0..{n - 1} (-1 marks an empty place).")
    raise MlsynthDataError("members: a column lists a unit twice.")


def odd_cut_sets(members, values, units: int, *, most: int = MOST, violation: float = VIOLATION,
                 verbose: bool = False, name: str = "odd cuts") -> np.ndarray:
    """Odd sets of the ``units`` units whose parity rows the point ``values`` violates, the most violated first
    (module docstring).

    ``members`` is an integer array with a row for each column listing its one or two units, an empty place
    marked ``-1`` (a row of ``-1`` alone is a column of no unit); ``values`` holds the point's value on each of
    those columns, none negative. The call may pass the columns of the point's support alone, which is what
    :func:`~mlsynth.utils.solvers.cover_bnb.solve_cover` gives its ``separator``. Returns a boolean array with a
    row for each set and a column for each unit: the sets the cut tree's odd edges give whose rows are below
    ``1 - violation``, lightest first, at most ``most`` of them. The first is a most violated row over every odd
    set; the array has no row when no odd set's row is below the limit. ``verbose`` logs a line a flow under
    ``name``.

    Raises :class:`MlsynthConfigError` for an argument of the wrong type or shape, columns of more than two
    units among them, and :class:`MlsynthDataError` for a unit that does not exist or is listed twice in a
    column, a value that is negative or not finite, or a ``violation`` outside [0, 1)."""
    n = _integer(units, "units", 1)
    cap = _integer(most, "most", 1)
    if isinstance(violation, bool) or not isinstance(violation, (int, float, np.integer, np.floating)):
        raise MlsynthConfigError(f"violation must be a number; got {violation!r}.")
    violation = float(violation)
    if not (0.0 <= violation < 1.0):
        raise MlsynthDataError(f"violation must be in [0, 1); got {violation!r}.")
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be a bool; got {verbose!r}.")
    if not isinstance(name, str):
        raise MlsynthConfigError(f"name must be a string; got {name!r}.")
    try:
        mem = np.asarray(members)
    except (TypeError, ValueError) as exc:
        raise MlsynthConfigError("members must be an integer array with a row for each column.") from exc
    if mem.ndim != 2 or mem.dtype.kind not in "iu" or mem.shape[1] < 1:
        raise MlsynthConfigError(f"members must be an integer array with a row for each column; got shape "
                                 f"{mem.shape} and dtype {mem.dtype}.")
    if mem.shape[1] > 2:
        raise MlsynthConfigError(f"members: the odd cut is for columns of at most two units; got a width of "
                                 f"{mem.shape[1]}.")
    if mem.dtype.kind == "u":                                      # an unsigned number above the signed range
        mem = np.minimum(mem.astype(np.uint64, copy=False), np.uint64(n))   # would wrap: n is past the last unit too
    mem = np.ascontiguousarray(mem, dtype=np.int64)
    k = mem.shape[0]
    try:
        x = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MlsynthConfigError(f"values must hold a number for each column; got {values!r}.") from exc
    if x.shape != (k,):
        raise MlsynthConfigError(f"values must hold a number for each of the {k} columns; got shape {x.shape}.")
    x = np.ascontiguousarray(x)
    limit = 1.0 - violation
    if not verbose:
        sets, ne = _separate(mem, x, n, EPS, limit, cap)
        if ne < 0:
            _refuse(mem, x, n)
        return sets
    eu = np.empty(k, dtype=np.int64)
    ev = np.empty(k, dtype=np.int64)
    ew = np.empty(k, dtype=np.float64)
    ne = int(_edges(mem, x, n, EPS, eu, ev, ew))
    if ne < 0:
        _refuse(mem, x, n)
    eu, ev, ew = eu[:ne], ev[:ne], ew[:ne]
    _ensure_handler()
    t0 = time.perf_counter()
    nv = n + 1
    parent = np.zeros(nv, dtype=np.int64)
    weight = np.zeros(nv)
    sink = np.full(nv, -1, dtype=np.int64)
    value = np.zeros(nv)
    paths = np.zeros(nv, dtype=np.int64)
    for start in range(1, nv, LOG_FLOWS):
        stop = min(nv, start + LOG_FLOWS)
        _cut_tree(nv, eu, ev, ew, EPS, parent, weight, sink, value, paths, start, stop)
        for s in range(start, stop):
            logger.info("%s flow %d of %d from %d to %d value %.17g paths %d", name, s, n, s, int(sink[s]),
                        float(value[s]), int(paths[s]))
    sets, _, least = _odd_sides(n, parent, weight, limit, cap)
    logger.info("%s done nodes %d edges %d flows %d paths %d lightest %.17g sets %d below %.17g t %.6f", name,
                n + 1, ne, n, int(paths.sum()), float(least), int(sets.shape[0]), limit, time.perf_counter() - t0)
    return sets
