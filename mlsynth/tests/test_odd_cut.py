"""Tests for the odd sets whose parity rows a point violates, for covers by columns of at most two units
(``mlsynth.utils.solvers.odd_cut``).

The references are exhaustive. For the sets: the value of every odd set's row at the point, summed from the row's
definition (the columns that meet the set in an odd number of units). For the tree: the lightest cut between two
nodes over every set of nodes that separates them. Where numbers are compared exactly the values are multiples of
1/16, so every sum and every flow is exact in floating point; one property draws arbitrary floats and compares
within a tolerance. The tests of the log assert both sides of CLAUDE.md invariant 10: nothing is emitted by
default, and a line for each flow appears with ``verbose`` on.
"""

from __future__ import annotations

import itertools
import logging
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.solvers import odd_cut as oc
from mlsynth.utils.solvers.cover_bnb import solve_cover
from mlsynth.utils.solvers.odd_cut import odd_cut_sets

LOGGER = "mlsynth.utils.solvers.odd_cut"
INF = math.inf
_SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))


# --- helpers --------------------------------------------------------------------------------------------------------

def _mem(groups, width=2):
    mem = -np.ones((len(groups), width), dtype=np.int64)
    for j, g in enumerate(groups):
        mem[j, :len(g)] = g
    return mem


def _row(groups, values, units):
    """The value at the point of the parity row of the set ``units``: the sum over the columns that meet it in an
    odd number of units, correctly rounded."""
    units = set(units)
    return math.fsum(v for g, v in zip(groups, values) if len(units.intersection(g)) % 2 == 1)


def _odd_sets(groups, values, n):
    """Every set of an odd number of the ``n`` units with its row's value, lightest first."""
    out = []
    for size in range(1, n + 1, 2):
        for units in itertools.combinations(range(n), size):
            out.append((_row(groups, values, units), units))
    return sorted(out)


def _as_sets(rows):
    return [tuple(int(u) for u in np.flatnonzero(r)) for r in rows]


def _graph(groups, values, n):
    """The graph the module builds: a node for each unit and node ``n``; an edge for each column of positive value
    that holds a unit, between its two units, or from its one unit to node ``n``."""
    eu, ev, ew = [], [], []
    for g, v in zip(groups, values):
        if len(g) and v > oc.EPS:
            eu.append(g[0])
            ev.append(g[1] if len(g) == 2 else n)
            ew.append(v)
    return np.array(eu, dtype=np.int64), np.array(ev, dtype=np.int64), np.array(ew, dtype=float)


def _cut(eu, ev, ew, side):
    return math.fsum(w for u, v, w in zip(eu.tolist(), ev.tolist(), ew.tolist()) if (u in side) != (v in side))


def _lightest(eu, ev, ew, nv, x, y):
    """The least weight of a cut between ``x`` and ``y``, over every set of nodes that holds x and not y."""
    others = [v for v in range(nv) if v != x and v != y]
    best = INF
    for size in range(len(others) + 1):
        for extra in itertools.combinations(others, size):
            best = min(best, _cut(eu, ev, ew, {x, *extra}))
    return best


def _below(parent, v):
    """The nodes whose path to node 0 passes through ``v``, ``v`` itself among them."""
    nv = len(parent)
    out = set()
    for u in range(nv):
        w, steps = u, 0
        while w != v and w != 0:
            w = int(parent[w])
            steps += 1
            assert steps <= nv, "the parents do not lead to node 0"
        if w == v:
            out.add(u)
    return out


def _tree(eu, ev, ew, nv, breaks=()):
    """The cut tree and its flows, the flows run in batches that end at ``breaks``."""
    parent, weight = np.zeros(nv, dtype=np.int64), np.zeros(nv)
    sink, value, paths = np.full(nv, -1, dtype=np.int64), np.zeros(nv), np.zeros(nv, dtype=np.int64)
    ends = sorted({1, nv, *[b for b in breaks if 1 < b < nv]})
    for start, stop in zip(ends, ends[1:]):
        oc._cut_tree(nv, eu, ev, ew, oc.EPS, parent, weight, sink, value, paths, start, stop)
    return parent, weight, sink, value, paths


def _instance(seed, n, columns, grid=16, top=16):
    """Columns of at most two of ``n`` units, some of none and some repeated, with values that are multiples of
    1/``grid`` up to ``top``/``grid``."""
    rng = np.random.default_rng(seed)
    groups, values = [], []
    for _ in range(columns):
        size = int(rng.integers(0, min(n, 2) + 1))
        groups.append(tuple(int(u) for u in rng.choice(n, size=size, replace=False)))
        values.append(float(rng.integers(0, top + 1)) / grid)
    return groups, values


def _two_triangles():
    """Six units in two triangles whose edges all hold one half: each triangle is an odd set no edge leaves."""
    groups = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    return groups, [0.5] * 6


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


def _field(line, key):
    return line.split(f" {key} ", 1)[1].split()[0]


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_two_half_triangles_give_one_of_them():
    groups, values = _two_triangles()
    sets = odd_cut_sets(_mem(groups), values, 6)
    assert sets.dtype == np.bool_ and sets.shape == (1, 6) and sets.flags.c_contiguous
    assert _as_sets(sets)[0] in [(0, 1, 2), (3, 4, 5)]
    assert _row(groups, values, _as_sets(sets)[0]) == 0.0


def test_a_cover_violates_no_row():
    groups = [(0, 1), (2, 3), (4,)]
    sets = odd_cut_sets(_mem(groups), [1.0, 1.0, 1.0], 5)
    assert sets.dtype == np.bool_ and sets.shape == (0, 5)


def test_the_separator_closes_a_pairs_program_at_the_root():
    """The two triangles at cost 1 an edge and three pairs across at costs 5, 6 and 7: the relaxation takes every
    triangle edge at one half (cost 3), the row of one triangle asks for a pair across, and the cheapest cover
    (cost 7, the pair at 5 and an edge of each triangle) is then the relaxation's one optimum."""
    groups = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]
    cost = [1.0] * 6 + [5.0, 6.0, 7.0]
    plain = solve_cover(_mem(groups), cost, 6)
    cut = solve_cover(_mem(groups), cost, 6, separator=lambda members, values: odd_cut_sets(members, values, 6))
    assert plain.status == cut.status == "optimal" and plain.objective == cut.objective == 7.0
    assert cut.cuts_added >= 1 and cut.nodes == 1 and plain.nodes > 1


# --- the tree -------------------------------------------------------------------------------------------------------

def _check_tree(eu, ev, ew, nv):
    parent, weight, sink, value, paths = _tree(eu, ev, ew, nv)
    assert parent.shape == weight.shape == (nv,) and parent[0] == 0
    for v in range(1, nv):
        side = _below(parent, v)
        assert v in side and int(parent[v]) not in side
        assert weight[v] == _cut(eu, ev, ew, side), (v, side)
        assert weight[v] == _lightest(eu, ev, ew, nv, v, int(parent[v])), (v, side)
    return parent, weight, sink, value, paths


def test_each_edge_of_the_tree_is_a_lightest_cut_between_its_ends():
    # A path 0 - 1 - 2 - 3 with a light middle edge, and a chord.
    eu = np.array([0, 1, 2, 0], dtype=np.int64)
    ev = np.array([1, 2, 3, 2], dtype=np.int64)
    ew = np.array([3.0, 0.25, 2.0, 0.5])
    parent, weight, *_ = _check_tree(eu, ev, ew, 4)
    assert sorted(weight[1:].tolist()) == [0.75, 2.0, 3.25]             # {2, 3}, {3} and {1}


def test_the_tree_of_a_graph_with_no_edge_hangs_every_node_on_the_first_at_weight_zero():
    none = np.zeros(0, dtype=np.int64)
    parent, weight, sink, value, paths = _tree(none, none, np.zeros(0), 5)
    assert parent.tolist() == [0, 0, 0, 0, 0] and weight.tolist() == [0.0] * 5
    assert sink[1:].tolist() == [0, 0, 0, 0] and value[1:].tolist() == [0.0] * 4 and paths.tolist() == [0] * 5


def test_the_tree_of_two_nodes_is_their_one_cut():
    eu, ev, ew = np.array([0, 1], dtype=np.int64), np.array([1, 0], dtype=np.int64), np.array([0.5, 0.25])
    parent, weight, sink, value, paths = _check_tree(eu, ev, ew, 2)
    assert parent.tolist() == [0, 0] and weight[1] == 0.75 and sink[1] == 0 and value[1] == 0.75 and paths[1] == 2


def test_the_sinks_other_children_on_the_sources_side_become_the_sources():
    """A path 2 - 0 - 1 - 3 with weights 4, 1, 4. The flow from 1 to 0 gives the side {1, 3}, so node 3, a child of
    0 until then, becomes a child of 1, and its own flow is then to 1. Left under 0 its flow would be to 0, of
    value 1, and its edge of the tree would weigh 1 where the cut round it weighs 4."""
    eu = np.array([2, 0, 1], dtype=np.int64)
    ev = np.array([0, 1, 3], dtype=np.int64)
    ew = np.array([4.0, 1.0, 4.0])
    parent, weight, sink, value, paths = _check_tree(eu, ev, ew, 4)
    assert parent.tolist() == [0, 0, 0, 1] and weight[1:].tolist() == [1.0, 4.0, 4.0]
    assert sink[1:].tolist() == [0, 0, 1] and value[1:].tolist() == [1.0, 4.0, 4.0]


def test_a_flow_that_puts_its_sinks_parent_on_the_sources_side_trades_their_places():
    """A triangle with weights 1 (0 - 1), 2 (0 - 2) and 4 (1 - 2). The flow from 1 to 0 is 3 with side {1, 2}, so
    2 becomes a child of 1. The flow from 2 to 1 is 5 with side {2, 0}: the parent of 1 is on the side of 2. Node 2
    takes the place of 1 under 0 with the weight 3 that edge had, and 1 becomes a child of 2 at weight 5."""
    eu = np.array([0, 0, 1], dtype=np.int64)
    ev = np.array([1, 2, 2], dtype=np.int64)
    ew = np.array([1.0, 2.0, 4.0])
    parent, weight, sink, value, paths = _check_tree(eu, ev, ew, 3)
    assert parent.tolist() == [0, 2, 0] and weight[1:].tolist() == [5.0, 3.0]
    assert sink[1:].tolist() == [0, 1] and value[1:].tolist() == [3.0, 5.0] and paths[1:].tolist() == [2, 2]


def test_the_flows_are_reported_one_for_each_node_but_the_first():
    eu = np.array([0, 1, 2, 0], dtype=np.int64)
    ev = np.array([1, 2, 3, 2], dtype=np.int64)
    ew = np.array([3.0, 0.25, 2.0, 0.5])
    parent, weight, sink, value, paths = _tree(eu, ev, ew, 4)
    assert sink[0] == -1 and value[0] == 0.0 and paths[0] == 0
    for s in range(1, 4):
        assert 0 <= sink[s] < 4 and sink[s] != s
        assert value[s] == _lightest(eu, ev, ew, 4, s, int(sink[s]))
        assert paths[s] >= 1
    assert sorted(value[1:].tolist()) == sorted(weight[1:].tolist())


def test_capacity_at_most_the_threshold_carries_no_flow():
    eu, ev = np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
    at = _tree(eu, ev, np.array([oc.EPS]), 2)
    above = _tree(eu, ev, np.array([2.0 * oc.EPS]), 2)
    assert at[1][1] == 0.0 and at[4][1] == 0
    assert above[1][1] == 2.0 * oc.EPS and above[4][1] == 1


def test_a_flow_turns_back_what_an_earlier_path_sent_along_an_edge():
    """Node 1 reaches node 0 in three edges through 2 and 3 only, so the first path is 1 - 2 - 3 - 0, which fills
    the edge between 2 and 3 in that direction. The other two units of flow come into 3 the long way round
    (1 - 4 - 5 - 3) and leave 2 the long way round (2 - 6 - 7 - 0), so they cross that edge from 3 to 2: one takes
    the edge's own room in that direction and the other turns the first path's unit back. A search that does not
    give a path's flow back to the opposite direction stops at 2."""
    eu = np.array([1, 2, 3, 1, 4, 5, 2, 6, 7], dtype=np.int64)
    ev = np.array([2, 3, 0, 4, 5, 3, 6, 7, 0], dtype=np.int64)
    ew = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    parent, weight, sink, value, paths = _check_tree(eu, ev, ew, 8)
    assert sink[1] == 0 and value[1] == 3.0 and paths[1] == 2


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), nv=st.integers(2, 7), edges=st.integers(0, 16))
def test_property_each_edge_of_the_tree_is_a_lightest_cut_between_its_ends(seed, nv, edges):
    rng = np.random.default_rng(seed)
    eu = rng.integers(0, nv, size=edges).astype(np.int64)
    ev = ((eu + rng.integers(1, nv, size=edges)) % nv).astype(np.int64)
    ew = rng.integers(0, 17, size=edges) / 16.0
    parent, weight, sink, value, paths = _check_tree(eu, ev, ew, nv)
    for s in range(1, nv):
        assert value[s] == _lightest(eu, ev, ew, nv, s, int(sink[s]))


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), nv=st.integers(2, 9), edges=st.integers(0, 24),
       breaks=st.lists(st.integers(-1, 10), max_size=4))
def test_property_the_flows_run_in_batches_build_the_same_tree(seed, nv, edges, breaks):
    rng = np.random.default_rng(seed)
    eu = rng.integers(0, nv, size=edges).astype(np.int64)
    ev = ((eu + rng.integers(1, nv, size=edges)) % nv).astype(np.int64)
    ew = rng.integers(0, 17, size=edges) / 16.0
    whole, parts = _tree(eu, ev, ew, nv), _tree(eu, ev, ew, nv, breaks)
    for a, b in zip(whole, parts):
        assert np.array_equal(a, b)


# --- the edges ------------------------------------------------------------------------------------------------------

def _edge_lists(mem, x, n):
    """The graph's edges by their definition, an array operation at a time: the reference for the compiled pass."""
    a = mem[:, 0]
    b = mem[:, 1] if mem.shape[1] == 2 else np.full(mem.shape[0], -1, dtype=np.int64)
    one = np.where(a >= 0, a, b)
    other = np.where((a >= 0) & (b >= 0), b, n)
    keep = (one >= 0) & (x > oc.EPS)
    return one[keep], other[keep], x[keep]


def _refused(mem, x, n):
    """Whether a rule refuses the columns: a value negative or not finite, a unit outside -1..n-1, a unit twice."""
    a = mem[:, 0]
    b = mem[:, 1] if mem.shape[1] == 2 else np.full(mem.shape[0], -1, dtype=np.int64)
    return bool(np.any(~np.isfinite(x)) or np.any(x < 0.0) or np.any(mem < -1) or np.any(mem >= n)
                or np.any((a >= 0) & (a == b)))


def _edges(mem, x, n):
    """The compiled pass's count and its lists cut to the count."""
    k = mem.shape[0]
    eu, ev, ew = np.full(k, -7, dtype=np.int64), np.full(k, -7, dtype=np.int64), np.full(k, -7.0)
    ne = int(oc._edges(mem, x, n, oc.EPS, eu, ev, ew))
    return ne, eu, ev, ew


def test_a_column_is_an_edge_between_its_units_or_to_the_extra_node():
    mem = np.array([[0, 1], [-1, 2], [3, -1], [-1, -1], [1, 2], [2, 3]], dtype=np.int64)
    x = np.array([0.5, 0.25, 0.75, 0.5, oc.EPS, 0.0])
    ne, eu, ev, ew = _edges(mem, x, 4)
    assert ne == 3
    assert eu[:3].tolist() == [0, 2, 3] and ev[:3].tolist() == [1, 4, 4] and ew[:3].tolist() == [0.5, 0.25, 0.75]
    assert eu[3:].tolist() == [-7] * 3 and ev[3:].tolist() == [-7] * 3      # nothing is written past the count


def test_the_edges_of_columns_of_one_unit_all_end_at_the_extra_node():
    mem = np.array([[2], [-1], [0]], dtype=np.int64)
    ne, eu, ev, ew = _edges(mem, np.array([0.5, 0.5, 0.25]), 3)
    assert ne == 2 and eu[:2].tolist() == [2, 0] and ev[:2].tolist() == [3, 3] and ew[:2].tolist() == [0.5, 0.25]


def test_no_columns_make_no_edges():
    assert _edges(np.zeros((0, 2), dtype=np.int64), np.zeros(0), 5)[0] == 0
    assert _edges(np.zeros((0, 1), dtype=np.int64), np.zeros(0), 5)[0] == 0


@pytest.mark.parametrize("mem, x", [
    ([[0, 3]], [0.5]), ([[3, 0]], [0.5]), ([[3, -1]], [0.5]), ([[-1, 3]], [0.5]),       # the unit past the last
    ([[-2, 0]], [0.5]), ([[0, -2]], [0.5]), ([[-2, -1]], [0.5]),                        # below the empty mark
    ([[1, 1]], [0.5]), ([[0, 1], [2, 2]], [0.5, 0.5]),                                  # a unit twice
    ([[0, 1]], [math.nan]), ([[0, 1]], [math.inf]), ([[0, 1]], [-math.inf]),            # a value not finite
    ([[0, 1]], [-0.25]), ([[0, 1]], [-5e-324]),                                         # a negative value
    ([[-1, -1]], [math.nan]), ([[-1, -1]], [-1.0]),                                     # in a column of no unit too
    ([[0, 1], [1, 2], [0, 2]], [0.5, 0.5, -1.0]),                                       # in the last column
])
def test_the_pass_reports_columns_a_rule_refuses(mem, x):
    assert _edges(np.array(mem, dtype=np.int64), np.array(x), 3)[0] == -1


def test_the_pass_accepts_what_the_rules_accept():
    """Two columns of no unit are not a unit twice, a value of zero or of negative zero is no edge and no error,
    and the largest finite value is a capacity."""
    mem = np.array([[-1, -1], [0, 1], [1, 2], [0, 2]], dtype=np.int64)
    ne, eu, ev, ew = _edges(mem, np.array([0.5, 0.0, -0.0, 1.7976931348623157e308]), 3)
    assert ne == 1 and (int(eu[0]), int(ev[0]), float(ew[0])) == (0, 2, 1.7976931348623157e308)


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 7), columns=st.integers(0, 16), width=st.integers(1, 2),
       bad=st.lists(st.tuples(st.integers(0, 15), st.sampled_from(["unit", "twice", "value"]),
                              st.integers(-4, 9), st.sampled_from([math.nan, math.inf, -math.inf, -1.0, -5e-324])),
                    max_size=2))
def test_property_the_pass_gives_the_reference_edges_or_reports_a_refusal(seed, n, columns, width, bad):
    """Over columns of either width with zero, one or two faults put in: the pass reports a refusal exactly when a
    rule refuses, and otherwise its edges are the reference's, in the columns' order."""
    rng = np.random.default_rng(seed)
    groups, values = _instance(seed, n, columns)
    mem = _mem([g[:width] for g in groups], width=width)
    x = np.array(values, dtype=float)
    for where, kind, unit, value in bad:
        if columns:
            j = where % columns
            if kind == "unit":
                mem[j, int(rng.integers(0, width))] = unit
            elif kind == "twice" and width == 2:
                mem[j] = int(rng.integers(0, n))
            elif kind == "value":
                x[j] = value
    ne, eu, ev, ew = _edges(mem, x, n)
    if _refused(mem, x, n):
        assert ne == -1
    else:
        one, other, w = _edge_lists(mem, x, n)
        assert ne == one.shape[0]
        assert np.array_equal(eu[:ne], one) and np.array_equal(ev[:ne], other) and np.array_equal(ew[:ne], w)


# --- the sets -------------------------------------------------------------------------------------------------------

def _check_sets(groups, values, n, **kw):
    """What every call must return: odd sets, each with a row below the limit, lightest first, none twice, the
    first a lightest odd set of all, and none at all exactly when no odd set is below the limit."""
    violation = kw.get("violation", oc.VIOLATION)
    most = kw.get("most", oc.MOST)
    sets = odd_cut_sets(_mem(groups), values, n, **kw)
    assert sets.dtype == np.bool_ and sets.ndim == 2 and sets.shape[1] == n and sets.shape[0] <= most
    found = _as_sets(sets)
    weights = [_row(groups, values, s) for s in found]
    assert all(len(s) % 2 == 1 for s in found)
    assert all(w < 1.0 - violation for w in weights)
    assert weights == sorted(weights)
    assert len(set(found)) == len(found)
    every = _odd_sets(groups, values, n)
    if every[0][0] < 1.0 - violation:
        assert found and weights[0] == every[0][0]
    else:
        assert found == []
    return found, weights


def test_the_sets_are_the_odd_sides_of_the_trees_light_edges():
    groups, values = _instance(11, 7, 12)
    n = 7
    eu, ev, ew = _graph(groups, values, n)
    parent, weight, *_ = _tree(eu, ev, ew, n + 1)
    want = []
    for v in range(1, n + 1):
        side = _below(parent, v)
        if n in side:
            side = set(range(n + 1)) - side
        if len(side) % 2 == 1 and weight[v] < 1.0 - oc.VIOLATION:
            want.append((float(weight[v]), v, tuple(sorted(side))))
    found, weights = _check_sets(groups, values, n)
    assert len(want) >= 2
    assert found == [s for _, _, s in sorted(want)] and weights == [w for w, _, _ in sorted(want)]


def test_an_odd_number_of_units_counts_the_columns_of_one_unit():
    """Three units and the three pairs at one half, no column of one unit: the set of all three is odd and no
    column meets it oddly."""
    groups = [(0, 1), (1, 2), (0, 2)]
    found, weights = _check_sets(groups, [0.5, 0.5, 0.5], 3)
    assert found == [(0, 1, 2)] and weights == [0.0]
    # A column of one unit at one half is a column that meets the set oddly: the row is at one half.
    found, weights = _check_sets(groups + [(1,)], [0.5, 0.5, 0.5, 0.5], 3)
    assert (0, 1, 2) in found and weights[found.index((0, 1, 2))] == 0.5


def test_an_even_number_of_units_never_gives_the_set_of_them_all():
    groups = [(0, 1), (0,), (1,)]
    found, _ = _check_sets(groups, [0.25, 0.125, 0.125], 2)
    assert (0, 1) not in found and found
    for seed in range(40):
        groups, values = _instance(seed, 4, 9)
        found, _ = _check_sets(groups, values, 4)
        assert (0, 1, 2, 3) not in found


def test_columns_over_the_same_units_add_up():
    one = _check_sets([(0, 1), (2, 3), (1, 2), (0, 3)], [0.75, 0.75, 0.25, 0.25], 4)
    split = _check_sets([(0, 1), (0, 1), (0, 1), (2, 3), (1, 2), (0, 3)], [0.25, 0.25, 0.25, 0.75, 0.25, 0.25], 4)
    assert one == split


def test_a_column_of_no_unit_changes_nothing():
    groups, values = _two_triangles()
    with_empty = odd_cut_sets(_mem(groups + [(), ()]), values + [0.5, 1.0], 6)
    assert np.array_equal(with_empty, odd_cut_sets(_mem(groups), values, 6))


def test_a_unit_may_stand_in_either_place_of_its_column():
    groups, values = _instance(5, 5, 10)
    first = _mem(groups)
    assert ((first[:, 0] >= 0) & (first[:, 1] < 0)).any() and (first[:, 1] >= 0).any()
    turned = np.ascontiguousarray(first[:, ::-1])                 # (u, -1) written (-1, u), each pair turned round
    sets = odd_cut_sets(first, values, 5)
    assert np.array_equal(sets, odd_cut_sets(turned, values, 5)) and sets.shape[0] >= 1
    # One unit, covered by a column that names it in the second place: no row is violated.
    assert odd_cut_sets(np.array([[-1, 0]]), [1.0], 1).shape == (0, 1)
    assert odd_cut_sets(np.array([[0, -1]]), [1.0], 1).shape == (0, 1)


def test_members_of_width_one_are_columns_of_one_unit():
    wide = odd_cut_sets(_mem([(0,), (1,), (2,)]), [0.25, 1.0, 0.5], 3)
    narrow = odd_cut_sets(_mem([(0,), (1,), (2,)], width=1), [0.25, 1.0, 0.5], 3)
    assert np.array_equal(wide, narrow) and _as_sets(wide)[0] == (0,)


def test_a_set_is_returned_only_when_its_row_is_below_one_less_the_violation():
    groups = [(0, 1), (0,), (1,)]
    values = [0.5, 0.25, 0.25]                                     # the rows of {0} and of {1} are at 0.75
    assert len(odd_cut_sets(_mem(groups), values, 2)) == 1
    assert len(odd_cut_sets(_mem(groups), values, 2, violation=0.25)) == 0       # 0.75 is not below 0.75
    assert len(odd_cut_sets(_mem(groups), values, 2, violation=0.25 - 2.0 ** -40)) == 1
    assert len(odd_cut_sets(_mem(groups), values, 2, violation=0.0)) == 1
    tight = [0.5, 0.5, 0.5]                                        # both rows at 1
    assert len(odd_cut_sets(_mem(groups), tight, 2, violation=0.0)) == 0


def test_most_keeps_the_lightest_sets():
    groups = [(0,), (1,), (2,), (3,), (4,), (5,), (6,)]
    values = [0.5, 0.125, 0.75, 0.25, 0.625, 0.375, 0.0625]
    found, weights = _check_sets(groups, values, 7)
    assert len(found) >= 4
    for most in (1, 2, 3):
        kept, kept_weights = _check_sets(groups, values, 7, most=most)
        assert kept == found[:most] and kept_weights == weights[:most]


def test_the_same_input_gives_the_same_sets():
    groups, values = _instance(3, 7, 14)
    first = odd_cut_sets(_mem(groups), values, 7)
    assert np.array_equal(first, odd_cut_sets(_mem(groups), values, 7)) and first.shape[0] >= 1


def test_the_arguments_are_left_as_given():
    groups, values = _instance(3, 7, 14)
    mem, x = _mem(groups), np.array(values)
    keep_mem, keep_x = mem.copy(), x.copy()
    odd_cut_sets(mem, x, 7)
    assert np.array_equal(mem, keep_mem) and np.array_equal(x, keep_x)


def test_the_layout_and_the_number_type_of_the_arguments_change_no_set(caplog):
    """Lists, 32-bit integers, column-major storage and strided views give the sets of the plain arrays, with and
    without the log (the values are multiples of 1/16, exact in single precision too)."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, values = _instance(3, 7, 14)
    mem, x = _mem(groups), np.array(values)
    want = odd_cut_sets(mem, x, 7)
    wide = np.zeros((mem.shape[0], 4), dtype=np.int64)
    wide[:, ::2] = mem
    long = np.zeros(2 * x.shape[0])
    long[::2] = x
    assert not wide[:, ::2].flags.c_contiguous and not long[::2].flags.c_contiguous
    for m in (mem.tolist(), mem.astype(np.int32), mem.astype(np.uint8 if mem.min() >= 0 else np.int8),
              np.asfortranarray(mem), wide[:, ::2]):
        for v in (x.tolist(), x.astype(np.float32), long[::2], tuple(values)):
            for verbose in (False, True):
                assert np.array_equal(odd_cut_sets(m, v, 7, verbose=verbose), want)
    assert want.shape[0] >= 1


def test_twenty_half_triangles():
    groups = [pair for t in range(20) for pair in [(3 * t, 3 * t + 1), (3 * t + 1, 3 * t + 2), (3 * t, 3 * t + 2)]]
    values = [0.5] * 60
    sets = odd_cut_sets(_mem(groups), values, 60)
    found = _as_sets(sets)
    assert 1 <= len(found) <= oc.MOST
    for s in found:
        assert len(s) % 2 == 1 and _row(groups, values, s) == 0.0
        assert all(sum(u // 3 == t for u in s) in (0, 3) for t in range(20))    # whole triangles


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 8), columns=st.integers(0, 18),
       most=st.sampled_from([1, 2, 64]), violation=st.sampled_from([0.0, 1e-9, 0.125, 0.5]))
def test_property_the_sets_are_odd_violated_sorted_and_begin_at_the_lightest(seed, n, columns, most, violation):
    groups, values = _instance(seed, n, columns)
    _check_sets(groups, values, n, most=most, violation=violation)


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 7), columns=st.integers(0, 16))
def test_property_the_sets_do_not_depend_on_the_order_of_the_columns(seed, n, columns):
    """The side of a flow's source is the same for every maximum flow, so the tree is a function of the graph's
    weights; with values whose sums are exact, so are the sets."""
    groups, values = _instance(seed, n, columns)
    sets = odd_cut_sets(_mem(groups), values, n)
    order = np.random.default_rng(seed + 1).permutation(columns)
    shuffled = odd_cut_sets(_mem([groups[j] for j in order]), [values[j] for j in order], n)
    assert np.array_equal(sets, shuffled)


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 7), columns=st.integers(0, 16),
       scale=st.sampled_from([1.0, 0.3, 3.0, 1e6]))
def test_property_with_any_values_the_first_set_is_within_rounding_of_the_lightest(seed, n, columns, scale):
    """Values that are not multiples of a power of two: sums round, so the comparison is within a tolerance far
    above the rounding of a sum of 16 values and far below any difference the sets could be told apart by."""
    rng = np.random.default_rng(seed)
    groups, _ = _instance(seed, n, columns)
    values = (rng.random(columns) * scale * (rng.random(columns) < 0.8)).tolist()
    sets = odd_cut_sets(_mem(groups), values, n)
    found = _as_sets(sets)
    weights = [_row(groups, values, s) for s in found]
    tol = 1e-9 * max(1.0, scale)
    assert all(len(s) % 2 == 1 for s in found) and len(set(found)) == len(found)
    assert all(w < 1.0 - oc.VIOLATION + tol for w in weights)
    assert all(a <= b + tol for a, b in zip(weights, weights[1:]))
    least = _odd_sets(groups, values, n)[0][0]
    if least < 1.0 - oc.VIOLATION - tol:
        assert found and abs(weights[0] - least) <= tol
    if least >= 1.0 - oc.VIOLATION + tol:
        assert found == []


# --- edge cases -----------------------------------------------------------------------------------------------------

def test_no_columns_at_all():
    none = np.zeros((0, 2), dtype=np.int64)
    one = odd_cut_sets(none, [], 1)
    assert _as_sets(one) == [(0,)]                                 # one unit and nothing covers it
    two = odd_cut_sets(none, np.zeros(0), 2)
    assert two.shape == (1, 2) and _as_sets(two)[0] in [(0,), (1,)]
    five, _ = _check_sets([], [], 5)
    assert len(five) >= 1


def test_values_of_zero_are_no_columns():
    groups, values = _two_triangles()
    zeros = odd_cut_sets(_mem(groups), [0.0] * 6, 6)
    none = odd_cut_sets(np.zeros((0, 2), dtype=np.int64), [], 6)
    assert np.array_equal(zeros, none) and zeros.shape[0] >= 1


def test_a_column_is_an_edge_when_its_value_is_above_the_threshold(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, _ = _two_triangles()
    edges = []
    for value in (0.0, oc.EPS, 2.0 * oc.EPS, 0.5):
        caplog.clear()
        odd_cut_sets(_mem(groups), [value] * 6, 6, verbose=True)
        edges.append(int(_field([line for line in _lines(caplog) if " done " in line][0], "edges")))
    assert edges == [0, 0, 6, 6]


def test_one_unit():
    assert _as_sets(odd_cut_sets(_mem([(0,)]), [0.25], 1)) == [(0,)]
    assert odd_cut_sets(_mem([(0,)]), [1.0], 1).shape == (0, 1)
    assert odd_cut_sets(_mem([(0,), (0,)]), [0.5, 0.5], 1).shape == (0, 1)


def test_values_above_one_are_capacity_like_any_other():
    groups = [(0, 1), (1, 2), (0, 2), (3,), (0, 3)]
    found, weights = _check_sets(groups, [7.0, 7.0, 7.0, 0.5, 0.25], 4)
    assert found[0] == (0, 1, 2) and weights[0] == 0.25           # the heavy triangle, left by one light pair


# --- failures -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("units", [0, -1, 2.0, "2", None, True, np.float64(3.0)])
def test_units_must_be_a_positive_integer(units):
    with pytest.raises(MlsynthConfigError, match="units"):
        odd_cut_sets(_mem([(0,)]), [0.5], units)


def test_a_numpy_integer_is_a_number_of_units():
    assert odd_cut_sets(_mem([(0,)]), [0.5], np.int64(1)).shape == (1, 1)


@pytest.mark.parametrize("members", [
    [[0, 1, 2]],                                                   # three units in a column
    [0, 1],                                                        # not a row for each column
    [[0.0, 1.0]],                                                  # not integers
    [[[0, 1]]],
    [[0, 1], [2]],                                                 # rows of different lengths: numpy refuses them
    "ab",
    None,
])
def test_members_must_be_an_integer_array_of_width_one_or_two(members):
    with pytest.raises(MlsynthConfigError, match="members"):
        odd_cut_sets(members, [0.5], 3)


def test_members_of_width_three_are_refused_by_name():
    with pytest.raises(MlsynthConfigError, match="at most two units"):
        odd_cut_sets(np.array([[0, 1, -1]]), [0.5], 3)


@pytest.mark.parametrize("members", [[[0, 3]], [[3, -1]], [[-2, 0]], [[0, -5]]])
def test_a_unit_that_does_not_exist_is_refused(members):
    with pytest.raises(MlsynthDataError, match="outside 0..2"):
        odd_cut_sets(np.array(members), [0.5], 3)


def test_a_column_that_lists_a_unit_twice_is_refused():
    with pytest.raises(MlsynthDataError, match="twice"):
        odd_cut_sets(np.array([[0, 1], [2, 2]]), [0.5, 0.5], 3)


@pytest.mark.parametrize("unit", [3, 255, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1])
def test_an_unsigned_unit_past_the_last_is_refused_whatever_its_size(unit):
    """A 64-bit unsigned number above the signed range is no unit: read as a signed number it would be the empty
    mark (the largest) or a negative number."""
    for verbose in (False, True):
        with pytest.raises(MlsynthDataError, match="outside 0..2"):
            odd_cut_sets(np.array([[0, unit]], dtype=np.uint64), [0.5], 3, verbose=verbose)
        with pytest.raises(MlsynthDataError, match="outside 0..2"):
            odd_cut_sets(np.array([[unit], [1]], dtype=np.uint64), [0.5, 0.5], 3, verbose=verbose)


@pytest.mark.parametrize("kind", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_unsigned_members_are_units_like_any_other(kind):
    groups = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    values = [0.5] * 6 + [0.0625]
    want = odd_cut_sets(_mem(groups), values, 6)
    assert np.array_equal(odd_cut_sets(_mem(groups).astype(kind), values, 6), want) and want.shape[0] >= 1
    assert np.array_equal(odd_cut_sets(_mem(groups).astype(kind), values, 6, verbose=True), want)
    big = np.array([[0, 299]], dtype=np.uint16)                    # a unit that no 8-bit type holds
    assert odd_cut_sets(big, [0.5], 300).shape[1] == 300


@pytest.mark.parametrize("verbose", [False, True])
def test_the_first_rule_a_column_breaks_is_the_one_reported(verbose):
    """The values' rule, then the units' range, then a unit twice, wherever in the columns each is broken."""
    twice, outside, ok = [1, 1], [0, 7], [0, 1]
    with pytest.raises(MlsynthDataError, match="values"):
        odd_cut_sets(np.array([twice, outside, ok]), [0.5, 0.5, math.nan], 3, verbose=verbose)
    with pytest.raises(MlsynthDataError, match="values"):
        odd_cut_sets(np.array([ok, twice]), [-1.0, 0.5], 3, verbose=verbose)
    with pytest.raises(MlsynthDataError, match="outside"):
        odd_cut_sets(np.array([twice, outside]), [0.5, 0.5], 3, verbose=verbose)
    with pytest.raises(MlsynthDataError, match="twice"):
        odd_cut_sets(np.array([ok, twice]), [0.5, 0.5], 3, verbose=verbose)
    with pytest.raises(MlsynthDataError, match="twice"):
        odd_cut_sets(np.array([twice, ok]), [0.0, 0.5], 3, verbose=verbose)     # a value of zero is still a column


@pytest.mark.parametrize("values", [[0.5], [0.5, 0.5, 0.5], [[0.5, 0.5]], 0.5])
def test_values_must_hold_one_number_for_each_column(values):
    with pytest.raises(MlsynthConfigError, match="values"):
        odd_cut_sets(_mem([(0, 1), (1, 2)]), values, 3)


@pytest.mark.parametrize("values", [["a", "b"], [{}, 0.5], [[0.5], [0.5, 0.5]]])
def test_values_that_are_not_numbers_are_refused(values):
    with pytest.raises(MlsynthConfigError, match="values"):
        odd_cut_sets(_mem([(0, 1), (1, 2)]), values, 3)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -0.25, -1e-300])
def test_a_value_that_is_not_finite_or_is_negative_is_refused(bad):
    with pytest.raises(MlsynthDataError, match="values"):
        odd_cut_sets(_mem([(0, 1), (1, 2)]), [0.5, bad], 3)


@pytest.mark.parametrize("most", [0, -3, 1.0, "4", None, True])
def test_most_must_be_a_positive_integer(most):
    with pytest.raises(MlsynthConfigError, match="most"):
        odd_cut_sets(_mem([(0,)]), [0.5], 1, most=most)


@pytest.mark.parametrize("violation", ["0.1", None, True, [0.1]])
def test_violation_must_be_a_number(violation):
    with pytest.raises(MlsynthConfigError, match="violation"):
        odd_cut_sets(_mem([(0,)]), [0.5], 1, violation=violation)


@pytest.mark.parametrize("violation", [-1e-12, 1.0, 2.0, math.nan, math.inf, -math.inf])
def test_violation_must_be_in_its_range(violation):
    with pytest.raises(MlsynthDataError, match="violation"):
        odd_cut_sets(_mem([(0,)]), [0.5], 1, violation=violation)


@pytest.mark.parametrize("verbose", [1, 0, "yes", None])
def test_verbose_must_be_a_bool(verbose):
    with pytest.raises(MlsynthConfigError, match="verbose"):
        odd_cut_sets(_mem([(0,)]), [0.5], 1, verbose=verbose)


@pytest.mark.parametrize("name", [None, 3, b"cuts"])
def test_name_must_be_a_string(name):
    with pytest.raises(MlsynthConfigError, match="name"):
        odd_cut_sets(_mem([(0,)]), [0.5], 1, name=name)


def test_a_refused_call_logs_nothing_and_returns_nothing(caplog):
    caplog.set_level(1)
    with pytest.raises(MlsynthDataError):
        odd_cut_sets(_mem([(0, 1)]), [math.nan], 2, verbose=True)
    assert _lines(caplog) == []


_BAD_VALUES = st.sampled_from([math.nan, math.inf, -math.inf, -1.0, -5e-324])


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 6), columns=st.integers(1, 10), bad=_BAD_VALUES,
       where=st.integers(0, 9))
def test_property_one_bad_value_anywhere_is_reported_as_a_data_error(seed, n, columns, bad, where):
    groups, values = _instance(seed, n, columns)
    values[where % columns] = bad
    for verbose in (False, True):
        with pytest.raises(MlsynthDataError, match="values"):
            odd_cut_sets(_mem(groups), values, n, verbose=verbose)


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 6), columns=st.integers(1, 10),
       unit=st.one_of(st.integers(-9, -2), st.integers(0, 9)), where=st.integers(0, 9), slot=st.integers(0, 1))
def test_property_one_bad_unit_anywhere_is_reported_as_a_data_error(seed, n, columns, unit, where, slot):
    groups, values = _instance(seed, n, columns)
    mem = _mem(groups)
    j = where % columns
    mem[j, slot] = unit if unit < 0 else n + unit
    for verbose in (False, True):
        with pytest.raises(MlsynthDataError, match=f"outside 0..{n - 1} "):
            odd_cut_sets(mem, values, n, verbose=verbose)


# --- the log --------------------------------------------------------------------------------------------------------

def test_nothing_is_logged_by_default(caplog, capsys):
    caplog.set_level(1)                                                 # every level, were any emitted
    groups, values = _two_triangles()
    odd_cut_sets(_mem(groups), values, 6)
    odd_cut_sets(_mem(groups), values, 6, verbose=False)
    assert [r for r in caplog.records if r.name.startswith("mlsynth")] == []
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_verbose_logs_a_line_for_each_flow_and_one_for_the_call(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, values = _two_triangles()
    sets = odd_cut_sets(_mem(groups), values, 6, verbose=True, name="triangles")
    lines = _lines(caplog)
    flows = [line for line in lines if " flow " in line]
    assert len(flows) == 6                                              # seven nodes, one flow for each but the first
    assert all(line.startswith("triangles flow ") for line in flows)
    assert [int(_field(line, "flow")) for line in flows] == [1, 2, 3, 4, 5, 6]
    for key in ("from", "to", "value", "paths"):
        assert all(f" {key} " in line for line in flows), key
    eu, ev, ew = _graph(groups, values, 6)
    parent, weight, sink, value, paths = _tree(eu, ev, ew, 7)
    assert [int(_field(line, "from")) for line in flows] == [1, 2, 3, 4, 5, 6]
    assert [int(_field(line, "to")) for line in flows] == sink[1:].tolist()
    assert [float(_field(line, "value")) for line in flows] == value[1:].tolist()
    assert [int(_field(line, "paths")) for line in flows] == paths[1:].tolist()
    done = [line for line in lines if " done " in line]
    assert len(done) == 1 and done[0].startswith("triangles done ") and lines[-1] == done[0]
    assert int(_field(done[0], "nodes")) == 7 and int(_field(done[0], "edges")) == 6
    assert int(_field(done[0], "flows")) == 6 and int(_field(done[0], "paths")) == int(paths.sum())
    assert float(_field(done[0], "lightest")) == 0.0 and int(_field(done[0], "sets")) == sets.shape[0] == 1
    assert float(_field(done[0], "below")) == 1.0 - oc.VIOLATION and float(_field(done[0], "t")) >= 0.0
    assert all(r.levelno == logging.INFO for r in caplog.records if r.name == LOGGER)


def test_verbose_reports_the_lightest_odd_cut_when_no_set_is_below_the_limit(caplog):
    """Two units joined at 1 with nothing else: the tree's edges are {1} at weight 1 and the extra node at 0, whose
    other side holds both units. Only the first is odd, and it is not below the limit."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    sets = odd_cut_sets(_mem([(0, 1)]), [1.0], 2, verbose=True)
    done = [line for line in _lines(caplog) if " done " in line]
    assert sets.shape == (0, 2) and _field(done[0], "lightest") == "1" and _field(done[0], "sets") == "0"


def test_verbose_changes_no_set(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    for seed in range(12):
        groups, values = _instance(seed, 7, 14)
        assert np.array_equal(odd_cut_sets(_mem(groups), values, 7, verbose=True),
                              odd_cut_sets(_mem(groups), values, 7))


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 9), columns=st.integers(0, 20), batch=st.integers(1, 11),
       most=st.integers(1, 5), violation=st.sampled_from([0.0, 1e-9, 0.125, 0.5]))
def test_property_a_verbose_call_returns_the_quiet_calls_sets(seed, n, columns, batch, most, violation):
    """The two paths share their compiled pieces and differ in who drives them: over the domain, any batch size,
    cap and violation, the sets are the same array."""
    groups, values = _instance(seed, n, columns)
    quiet = odd_cut_sets(_mem(groups), values, n, most=most, violation=violation)
    saved = oc.LOG_FLOWS
    oc.LOG_FLOWS = batch
    try:
        logged = odd_cut_sets(_mem(groups), values, n, most=most, violation=violation, verbose=True)
    finally:
        oc.LOG_FLOWS = saved
    assert logged.dtype == quiet.dtype and np.array_equal(logged, quiet)


def test_verbose_writes_the_flows_a_batch_at_a_time_and_changes_no_set(caplog, monkeypatch):
    """Batches of four flows on a graph of 31 nodes: eight batches, the last of two flows. The lines come in the
    flows' order whatever the batch, and the sets are those of one batch."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, values = _instance(8, 30, 70)
    quiet = odd_cut_sets(_mem(groups), values, 30)
    for size in (1, 4, 29, 30, 31):
        caplog.clear()
        monkeypatch.setattr(oc, "LOG_FLOWS", size)
        assert np.array_equal(odd_cut_sets(_mem(groups), values, 30, verbose=True), quiet)
        flows = [line for line in _lines(caplog) if " flow " in line]
        assert [int(_field(line, "flow")) for line in flows] == list(range(1, 31)), size
    assert quiet.shape[0] >= 1


def test_verbose_writes_a_batchs_lines_before_the_next_batch_runs(caplog, monkeypatch):
    """The log is read while the call runs: when the batch that starts at flow s begins, the lines of the s - 1
    flows before it are written. Without ``verbose`` there are no batches: the call is one compiled piece."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, values = _instance(8, 30, 70)
    kernel, calls = oc._cut_tree, []

    def watched(nv, eu, ev, ew, eps, parent, weight, sink, value, paths, start, stop):
        calls.append((int(start), int(stop), sum(" flow " in line for line in _lines(caplog))))
        return kernel(nv, eu, ev, ew, eps, parent, weight, sink, value, paths, start, stop)

    monkeypatch.setattr(oc, "_cut_tree", watched)
    monkeypatch.setattr(oc, "LOG_FLOWS", 4)
    odd_cut_sets(_mem(groups), values, 30, verbose=True)
    assert calls == [(s, min(31, s + 4), s - 1) for s in range(1, 31, 4)]
    caplog.clear()
    calls.clear()
    quiet = odd_cut_sets(_mem(groups), values, 30)
    assert calls == [] and quiet.shape[0] >= 1


def test_the_default_batch_is_the_engines():
    assert oc.LOG_FLOWS == 256


def test_verbose_attaches_a_handler_when_none_is_configured():
    logger = logging.getLogger(LOGGER)
    saved = (logger.handlers[:], logger.level, logger.propagate)
    root = logging.getLogger()
    root_handlers = root.handlers[:]
    try:
        for h in root.handlers[:]:
            root.removeHandler(h)
        for h in logger.handlers[:]:
            logger.removeHandler(h)
        logger.setLevel(logging.NOTSET)
        groups, values = _two_triangles()
        odd_cut_sets(_mem(groups), values, 6)
        assert logger.handlers == [] and logger.level == logging.NOTSET     # a quiet call leaves the logger alone
        odd_cut_sets(_mem(groups), values, 6, verbose=True)
        assert len(logger.handlers) == 1 and isinstance(logger.handlers[0], logging.StreamHandler)
        assert logger.level == logging.INFO
        odd_cut_sets(_mem(groups), values, 6, verbose=True)
        assert len(logger.handlers) == 1                                # the second call adds none
    finally:
        for h in logger.handlers[:]:
            logger.removeHandler(h)
        for h in saved[0]:
            logger.addHandler(h)
        logger.setLevel(saved[1])
        logger.propagate = saved[2]
        for h in root_handlers:
            root.addHandler(h)


# --- the compiled pieces --------------------------------------------------------------------------------------------

def test_each_compiled_piece_has_one_signature():
    """Every call in the module passes each piece the same types, so each is compiled once (a second signature is
    a second compile, about a second each)."""
    groups, values = _instance(3, 7, 14)
    odd_cut_sets(_mem(groups), values, 7)
    odd_cut_sets(_mem([(0,)], width=1), [0.5], 1, verbose=True)
    odd_cut_sets(np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float32), 3)
    for verbose in (False, True):
        odd_cut_sets(np.asfortranarray(_mem(groups)), np.array(values, dtype=np.float32), 7, verbose=verbose)
        odd_cut_sets(_mem(groups).tolist(), np.repeat(np.array(values), 2)[::2], 7, verbose=verbose)
    _tree(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), 4, breaks=(2,))
    _edges(_mem(groups), np.array(values), 7)
    for piece in (oc._edges, oc._cut_tree, oc._odd_sides, oc._separate):
        signatures = getattr(piece, "signatures", None)
        if signatures is not None:                                      # absent when numba is not installed
            assert len(signatures) == 1, piece
