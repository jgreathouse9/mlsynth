"""Tests for the branch and bound on the cover program (``mlsynth.utils.solvers.cover_bnb``).

The solver chooses columns (sets of units) so that every unit is covered once, at least ``min_columns`` columns are
used and the side rows hold, at least cost. The reference is exhaustive: every test that compares a value
enumerates the exact covers and takes the cheapest in rational arithmetic. The tests of the bound compare it with
the Lagrangian value in rational arithmetic on inputs whose costs share a large level, and the tests of the log
assert both sides of CLAUDE.md invariant 10: nothing is emitted by default, and one line a node appears with
``verbose`` on.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.solvers import cover_bnb as cb
from mlsynth.utils.solvers.cover_bnb import CoverBnBResult, solve_cover
from mlsynth.utils.solvers.cover_simplex import CoverLP
from mlsynth.utils.solvers.odd_cut import odd_cut_sets

LOGGER = "mlsynth.utils.solvers.cover_bnb"
INF = math.inf
#: The largest search in this file takes 65 nodes. One that passes this many has lost its bound or its way down
#: the tree.
NODE_CAP = 2000


@pytest.fixture(autouse=True, scope="module")
def _runaway_guard():
    """Fail a search that passes NODE_CAP nodes. A defect that stops nodes closing gives no wrong answer to assert
    on: the search goes on until memory runs out, so the failure is reported here, in under a second."""
    real = cb._Search._evaluate

    def evaluate(self, node, safe_in, plain_in, hi_in):
        if self.nodes >= NODE_CAP:
            raise AssertionError(f"the search passed {NODE_CAP} nodes: every program in this file closes in far fewer")
        return real(self, node, safe_in, plain_in, hi_in)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cb._Search, "_evaluate", evaluate)
        yield


# --- helpers --------------------------------------------------------------------------------------------------------

def _mem(groups, width=None):
    groups = [tuple(g) for g in groups]
    width = width or max((len(g) for g in groups), default=1)
    mem = -np.ones((len(groups), width), dtype=np.int64)
    for j, g in enumerate(groups):
        mem[j, :len(g)] = g
    return mem


def _covers(groups, n):
    """Every exact cover of 0..n-1 by ``groups``, as sorted tuples of column indices. A column with no unit covers
    nothing, so each cover comes with every subset of those columns."""
    holds = [[j for j, g in enumerate(groups) if u in g] for u in range(n)]
    empty = [j for j, g in enumerate(groups) if len(g) == 0]
    out = []

    def go(covered, chosen):
        u = next((v for v in range(n) if v not in covered), None)
        if u is None:
            for r in range(len(empty) + 1):
                for extra in itertools.combinations(empty, r):
                    out.append(tuple(sorted(chosen + list(extra))))
            return
        for j in holds[u]:
            if covered.isdisjoint(groups[j]):
                go(covered | set(groups[j]), chosen + [j])

    go(frozenset(), [])
    return out


def _is_cover(cover, groups, n):
    """Whether ``cover`` is a sorted tuple of distinct columns whose groups hold each of 0..n-1 once: membership in
    :func:`_covers` decided from the chosen columns alone, since a program of a hundred groups has millions of
    covers."""
    cover = [int(j) for j in cover]
    if cover != sorted(set(cover)):
        return False
    return sorted(u for j in cover for u in groups[j]) == list(range(n))


def _feasible(cover, rows, row_tol, min_columns):
    if len(cover) < min_columns:
        return False
    if rows is None:
        return True
    coef, lower, upper = rows
    for t in range(len(lower)):
        v = math.fsum(float(coef[t][j]) for j in cover)
        if not (float(lower[t]) - row_tol <= v <= float(upper[t]) + row_tol):
            return False
    return True


def _brute(groups, cost, n, min_columns=1, rows=None, row_tol=1e-9):
    """The exact optimum (a Fraction) and the covers that reach it; ``(None, [])`` when no cover is feasible."""
    best, argbest = None, []
    for cover in _covers(groups, n):
        if not _feasible(cover, rows, row_tol, min_columns):
            continue
        z = sum(Fraction(float(cost[j])) for j in cover)
        if best is None or z < best:
            best, argbest = z, [cover]
        elif z == best:
            argbest.append(cover)
    return best, argbest


def _cheapest(groups, cost, n, min_columns=1):
    """The least exact cost of an exact cover, or None, for a program with no side row: least[S][k], the cheapest
    way to cover the units S with k columns (k stops counting at ``min_columns``), built from the cover of S without
    the group that holds its lowest unit. Programs the enumeration is too slow for."""
    holding = [[] for _ in range(n)]
    for g, c in zip(groups, cost):
        holding[min(g)].append((sum(1 << u for u in g), Fraction(float(c))))
    full = (1 << n) - 1
    least = [{0: Fraction(0)}] + [{} for _ in range(full)]
    for low in range(n - 1, -1, -1):                                    # S over units >= low that holds low
        for rest in range(1 << (n - 1 - low)):
            units = (rest << (low + 1)) | (1 << low)
            for bits, c in holding[low]:
                if bits & ~units == 0:
                    for k, v in least[units & ~bits].items():
                        k = min(k + 1, min_columns)
                        if k not in least[units] or v + c < least[units][k]:
                            least[units][k] = v + c
    return least[full].get(min_columns)


def _best(groups, cost, n, min_columns=1, rows=None, row_tol=1e-9):
    if rows is None and len(groups) > 40 and all(groups):
        return _cheapest(groups, cost, n, min_columns)
    return _brute(groups, cost, n, min_columns, rows, row_tol)[0]


def _program(seed, n, width, extra, level=0.0, spread=10.0):
    """Random groups over ``n`` units that hold at least one exact cover, with costs ``level + spread * U(0, 1)``."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()
    groups, at = [], 0
    while at < n:
        k = int(rng.integers(1, width + 1))
        groups.append(tuple(sorted(order[at:at + k])))
        at += k
    for _ in range(extra):
        k = int(rng.integers(1, min(width, n) + 1))
        groups.append(tuple(sorted(rng.choice(n, size=k, replace=False).tolist())))
    cost = level + spread * rng.random(len(groups))
    return groups, cost


def _pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _odd_components(members, values):
    """A separator for the tests: the odd connected components of the support graph, as rows of booleans."""
    n = int(members.max()) + 1 if members.size else 0
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for g in members:
        g = [int(u) for u in g if u >= 0]
        for u in g[1:]:
            parent[find(u)] = find(g[0])
    comps = {}
    for u in range(n):
        comps.setdefault(find(u), []).append(u)
    return [c for c in comps.values() if len(c) % 2 == 1]


def _separator(n):
    def separate(members, values):
        sets = _odd_components(members, values)
        out = np.zeros((len(sets), n), dtype=bool)
        for r, s in enumerate(sets):
            out[r, s] = True
        return out
    return separate


def _two_triangles():
    """Six units, pairs only: cheap inside two triangles, dear across. The LP puts a half on each triangle edge."""
    groups = _pairs(6)
    cost = np.array([1.0 if (i < 3) == (j < 3) else 10.0 for i, j in groups])
    return groups, cost


def _check(result, groups, cost, n, **kw):
    best = _best(groups, cost, n, kw.get("min_columns", 1), kw.get("rows"), kw.get("row_tol", 1e-9))
    if best is None:
        assert result.status == "infeasible" and result.columns is None
        assert result.objective == INF and result.dual_bound == INF
        return best
    assert result.status == "optimal"
    cover = tuple(int(j) for j in result.columns)
    assert _is_cover(cover, groups, n)
    assert _feasible(cover, kw.get("rows"), kw.get("row_tol", 1e-9), kw.get("min_columns", 1))
    assert result.objective == math.fsum(float(cost[j]) for j in cover)
    top = max(abs(float(best)), float(np.max(np.abs(cost))) if len(cost) else 0.0)
    assert Fraction(result.objective) - best <= Fraction(1e-9) * Fraction(top)
    assert Fraction(result.dual_bound) <= best
    return best


def _search(monkeypatch, groups, cost, n, **kw):
    """The solver's state for a program, built by ``solve_cover`` and handed over before the search runs."""
    held = []
    with monkeypatch.context() as patch:
        patch.setattr(cb._Search, "run", lambda self: held.append(self))
        solve_cover(_mem(groups), cost, n, **kw)
    return held[0]


def _twice_under_a_cap(seed, n, cap):
    """Every group twice, the second copy dearer, under a row that caps how many first copies a cover may use. Where
    the relaxation mixes a group's two copies no pair of units is fractional, so the search branches on columns."""
    rng = np.random.default_rng(seed)
    base, first = _program(seed, n, 2, 10)
    groups = base + base
    cost = np.concatenate([first, first + 5.0 * rng.random(len(base))])
    weight = np.concatenate([np.ones(len(base)), np.zeros(len(base))])
    return groups, cost, (weight[None, :], [-INF], [cap])


@pytest.mark.parametrize("min_columns", [0, 1, 3, 9])
def test_the_two_references_agree(min_columns):
    for seed in range(10):
        groups, cost = _program(seed, 6, 3, 20)
        assert _cheapest(groups, cost, 6, min_columns) == _brute(groups, cost, 6, min_columns)[0]


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_a_search_past_the_node_cap_is_reported(monkeypatch):
    groups, cost = _two_triangles()
    search = _search(monkeypatch, groups, cost, 6)
    search.nodes = NODE_CAP - 1
    assert search._evaluate(0, -INF, -INF, -INF) is not None            # under the cap the node is examined
    with pytest.raises(AssertionError, match=f"passed {NODE_CAP} nodes"):
        search._evaluate(0, -INF, -INF, -INF)


def test_the_cover_check_agrees_with_the_enumeration_on_every_subset():
    groups = [(0, 1), (2, 3), (0, 2), (1, 3), (0,), (1, 2, 3), (), (0, 1, 2, 3), (3,), (1, 2)]
    listed = set(_covers(groups, 4))
    assert listed and all(tuple(sorted(c)) == c for c in listed)
    seen = 0
    for r in range(len(groups) + 1):
        for subset in itertools.combinations(range(len(groups)), r):
            assert _is_cover(subset, groups, 4) == (subset in listed)
            seen += subset in listed
    assert seen == len(listed)
    assert not _is_cover((1, 0), groups, 4)                       # the right columns out of order
    assert not _is_cover((0, 0, 1), groups, 4)                    # a column named twice
    assert not _is_cover((0, 1), groups, 5)                       # a unit left out


def test_a_small_program_solves_to_the_cheapest_cover():
    groups, cost = _program(0, 8, 3, 30)
    result = solve_cover(_mem(groups), cost, 8)
    assert isinstance(result, CoverBnBResult)
    best = _check(result, groups, cost, 8)
    assert math.isfinite(result.objective) and result.objective == float(best)   # the exact sum, rounded once


def test_the_result_names_what_ran():
    groups, cost = _two_triangles()
    result = solve_cover(_mem(groups), cost, 6)
    assert result.status == "optimal" and result.nodes == 3 and result.lp_iterations > 0
    assert result.incumbent_node == 2 and result.max_depth == 1         # found at the second node examined
    assert result.open_nodes == 0 and result.cuts_added == 0 and result.cuts_kept == 0
    assert result.variable_branches == 0                                # every branch here is on a pair of units
    assert result.columns.dtype == np.int64
    with pytest.raises(Exception):
        result.status = "other"                                        # frozen


# --- unit -----------------------------------------------------------------------------------------------------------

def test_the_fractional_triangles_are_closed_by_branching_on_pairs():
    groups, cost = _two_triangles()
    lp = CoverLP(6, 1.0, 2)
    lp.add_columns(_mem(groups), cost)
    assert lp.solve().objective == pytest.approx(3.0)                   # the LP's half-edges
    result = solve_cover(_mem(groups), cost, 6)
    assert result.objective == 12.0                                     # one edge in each triangle and one across
    _check(result, groups, cost, 6)


def test_odd_set_cuts_raise_the_root_bound_to_the_optimum():
    groups, cost = _two_triangles()
    plain = solve_cover(_mem(groups), cost, 6, node_limit=1)
    cut = solve_cover(_mem(groups), cost, 6, separator=_separator(6), node_limit=1)
    assert plain.dual_bound == pytest.approx(3.0) and cut.dual_bound == pytest.approx(12.0)
    result = solve_cover(_mem(groups), cost, 6, separator=_separator(6))
    assert result.objective == 12.0 and result.nodes <= solve_cover(_mem(groups), cost, 6).nodes
    _check(result, groups, cost, 6)


def test_cuts_no_multiplier_holds_are_dropped_after_the_root():
    """Each triangle's cut is the same row, the columns that cross: one of the two carries the multiplier."""
    groups, cost = _two_triangles()
    result = solve_cover(_mem(groups), cost, 6, separator=_separator(6))
    assert result.objective == 12.0
    assert result.cuts_added == 2 and result.cuts_kept == 1


def test_a_side_row_changes_the_cover_and_the_cover_meets_it():
    groups, cost = _program(3, 8, 2, 24)
    free = solve_cover(_mem(groups), cost, 8)
    weight = np.zeros(len(groups))
    weight[free.columns] = 1.0
    rows = (weight[None, :], [-INF], [float(len(free.columns)) - 1.0])  # not every column of the free optimum
    result = solve_cover(_mem(groups), cost, 8, rows=rows)
    assert result.objective > free.objective
    assert weight[result.columns].sum() <= len(free.columns) - 1.0
    _check(result, groups, cost, 8, rows=rows)


def test_a_row_with_a_lower_bound_is_met():
    groups, cost = _program(4, 7, 3, 20)
    weight = np.array([float(len(g) == 1) for g in groups])
    rows = (weight[None, :], [1.0], [INF])                              # at least one unit left alone
    if not any(len(g) == 1 for g in groups):
        groups.append((0,))
        cost = np.append(cost, 50.0)
        weight = np.append(weight, 1.0)
        rows = (weight[None, :], [1.0], [INF])
    result = solve_cover(_mem(groups), cost, 7, rows=rows)
    assert weight[result.columns].sum() >= 1.0
    _check(result, groups, cost, 7, rows=rows)


def test_min_columns_forces_a_finer_cover():
    groups = [(0, 1, 2, 3), (0, 1), (2, 3), (0,), (1,), (2,), (3,)]
    cost = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0])
    assert solve_cover(_mem(groups), cost, 4).columns.tolist() == [0]
    assert solve_cover(_mem(groups), cost, 4, min_columns=2).columns.tolist() == [1, 2]
    three = solve_cover(_mem(groups), cost, 4, min_columns=3)
    assert three.objective == 8.0 and len(three.columns) == 3
    _check(three, groups, cost, 4, min_columns=3)
    assert solve_cover(_mem(groups), cost, 4, min_columns=5).status == "infeasible"


def test_columns_over_one_member_set_are_branched_on_as_columns():
    groups = [(0, 1), (0, 1)]
    cost = np.array([0.0, 10.0])
    rows = (np.array([[1.0, 0.0]]), [-INF], [0.5])                      # the LP mixes the two; no pair is fractional
    result = solve_cover(_mem(groups), cost, 2, rows=rows)
    assert result.columns.tolist() == [1] and result.objective == 10.0
    assert result.variable_branches >= 1
    _check(result, groups, cost, 2, rows=rows)


def test_columns_are_fixed_by_reduced_cost_once_a_cover_is_known():
    groups, cost = _two_triangles()
    cost = cost.copy()
    cost[[groups.index((0, 3)), groups.index((1, 4))]] = 1000.0         # two columns far above any gap
    result = solve_cover(_mem(groups), cost, 6)
    assert result.objective == 12.0 and result.columns_fixed >= 2
    _check(result, groups, cost, 6)


def test_a_fixed_column_is_held_at_zero_in_the_relaxation_for_the_rest_of_the_search(monkeypatch):
    groups, cost = _two_triangles()
    cost = cost.copy()
    cost[[groups.index((0, 3)), groups.index((1, 4))]] = 1000.0
    events, real_fix, real_set = [], cb._Boxes.fix, CoverLP.set_bounds

    def fix(self, dhi, gap):
        fixed, changed = real_fix(self, dhi, gap)
        events.append(("fix", fixed.copy(), None))
        return fixed, changed

    def set_bounds(self, columns, lower, upper):
        events.append(("set", np.array(columns), np.array(upper, dtype=float)))
        return real_set(self, columns, lower, upper)

    monkeypatch.setattr(cb._Boxes, "fix", fix)
    monkeypatch.setattr(CoverLP, "set_bounds", set_bounds)
    result = solve_cover(_mem(groups), cost, 6)
    told = np.ones(len(groups))                                         # the relaxation's upper bounds, as it was told
    held = np.zeros(len(groups), dtype=bool)                            # the columns fixed so far
    moves_after = 0
    for kind, columns, upper in events:
        if kind == "fix":
            held[columns] = True
            continue
        told[columns] = upper
        assert not told[held].any()                                     # ... every one of them at zero, after each call
        moves_after += bool(held.any())
    assert held.sum() == result.columns_fixed >= 2 and not told[held].any()
    assert moves_after >= 2                                             # the boxes moved on after the fixing


def test_the_search_dives_into_the_first_child_then_takes_the_open_node_of_least_bound(monkeypatch):
    groups, cost, rows = _twice_under_a_cap(253, 8, 2.5)
    seen, real = [], cb._Search._evaluate

    def evaluate(self, node, safe_in, plain_in, hi_in):
        waiting = [entry[0] for entry in self.heap]
        out = real(self, node, safe_in, plain_in, hi_in)
        seen.append((node, int(self.tree.parent[node]), int(self.tree.kind[node]), plain_in, waiting, out is None))
        return out

    monkeypatch.setattr(cb._Search, "_evaluate", evaluate)
    result = solve_cover(_mem(groups), cost, 8, rows=rows)
    assert len(seen) == result.nodes
    choices = 0
    for (node, parent, kind, plain, waiting, _), (last, _, _, _, _, closed) in zip(seen[1:], seen):
        if closed:                                                      # the last node closed: the least open bound
            assert all(plain <= other for other in waiting)
            choices += any(plain < other for other in waiting)
        else:                                                           # it branched: its first child
            assert parent == last and kind in (cb.TOGETHER, cb.ONE)
    assert choices >= 3                                                 # the order was decided among unequal bounds


def test_a_search_of_many_nodes_under_a_row_ends_at_the_optimum():
    groups, cost, rows = _twice_under_a_cap(253, 8, 2.5)
    result = solve_cover(_mem(groups), cost, 8, rows=rows)
    assert result.nodes > 64 and result.variable_branches >= 10 and result.max_depth >= 5
    _check(result, groups, cost, 8, rows=rows)


def test_what_a_gaps_fixing_sets_aside_is_counted_in_the_dual_bound():
    """Three units, the three pairs and the three singles, one single dearer. The dive takes the pair that leaves
    the dear single (2.3); with a gap of a fifth every single is then fixed at zero, which sets aside the two
    covers of cost 2, and nothing else is left. The bound must stay at or under the optimum the search set aside."""
    groups = [(0, 1), (1, 2), (0, 2), (0,), (1,), (2,)]
    cost = [1.0, 1.0, 1.0, 1.0, 1.0, 1.3]
    best, _ = _brute(groups, cost, 3)
    assert best == 2
    result = solve_cover(_mem(groups), cost, 3, rel_gap=0.2)
    assert result.status == "optimal" and result.columns.tolist() == [0, 5] and result.objective == 2.3
    assert result.columns_fixed == 3
    assert Fraction(result.dual_bound) <= best and result.objective - result.dual_bound <= 0.2 * 2.3 * (1.0 + 1e-9)
    exact = solve_cover(_mem(groups), cost, 3)
    assert exact.objective == 2.0 and Fraction(exact.dual_bound) <= best


def test_the_dual_bound_is_within_the_stated_tolerance_of_the_objective():
    groups, cost = _program(5, 9, 3, 40)
    result = solve_cover(_mem(groups), cost, 9)
    top = max(abs(result.objective), float(np.max(np.abs(cost))))
    assert result.dual_bound <= result.objective
    assert result.objective - result.dual_bound <= 1e-11 * top            # a few units of rounding, no fixed slack


def test_a_gap_stops_the_search_within_it():
    groups, cost = _program(6, 10, 3, 60, level=100.0)
    exact = solve_cover(_mem(groups), cost, 10)
    loose = solve_cover(_mem(groups), cost, 10, rel_gap=0.5)
    assert loose.status == "optimal" and loose.nodes < exact.nodes       # the gap closes nodes the exact search opens
    assert loose.dual_bound <= exact.objective <= loose.objective
    assert loose.objective - loose.dual_bound <= 0.5 * abs(loose.objective) * (1.0 + 1e-9)
    wide = solve_cover(_mem(groups), cost, 10, abs_gap=1e6)
    assert wide.objective - wide.dual_bound <= 1e6 * (1.0 + 1e-9) and wide.dual_bound <= exact.objective


def test_a_node_limit_returns_what_is_known():
    groups, cost = _two_triangles()
    result = solve_cover(_mem(groups), cost, 6, node_limit=1)
    assert result.status == "node_limit" and result.nodes == 1 and result.open_nodes == 2
    assert result.columns is None and result.objective == INF
    assert result.dual_bound <= 3.0 and result.dual_bound == pytest.approx(3.0, rel=1e-12)
    later = solve_cover(_mem(groups), cost, 6, node_limit=1000)
    assert later.status == "optimal" and later.open_nodes == 0


def test_a_node_limit_met_with_a_cover_in_hand_returns_it():
    groups, cost = _program(7, 12, 3, 120)
    full = solve_cover(_mem(groups), cost, 12)
    for limit in range(1, full.nodes):
        part = solve_cover(_mem(groups), cost, 12, node_limit=limit)
        assert part.status == "node_limit" and part.nodes == limit and part.open_nodes >= 1
        assert part.dual_bound <= full.objective
        if part.columns is not None:
            assert part.objective >= full.objective
            assert _is_cover(part.columns.tolist(), groups, 12)
    assert solve_cover(_mem(groups), cost, 12, node_limit=full.nodes).status == "optimal"


def test_the_same_input_gives_the_same_tree():
    groups, cost = _program(8, 12, 3, 100)
    a = solve_cover(_mem(groups), cost, 12)
    b = solve_cover(_mem(groups), cost, 12)
    assert a.columns.tolist() == b.columns.tolist() and a.nodes == b.nodes
    assert a.lp_iterations == b.lp_iterations and a.dual_bound == b.dual_bound


def test_costs_are_scaled_by_a_power_of_two_and_the_answer_is_in_the_callers_units():
    groups, cost = _program(9, 9, 3, 40)
    base = solve_cover(_mem(groups), cost, 9)
    for k in (-60, -20, 20, 60):
        scaled = solve_cover(_mem(groups), cost * 2.0 ** k, 9)
        assert scaled.columns.tolist() == base.columns.tolist() and scaled.nodes == base.nodes
        assert scaled.objective == base.objective * 2.0 ** k and scaled.dual_bound == base.dual_bound * 2.0 ** k


def test_the_cost_scale_puts_the_largest_cost_in_its_band():
    assert cb._cost_scale(np.array([0.0, 0.0])) == 1.0 and cb._cost_scale(np.zeros(0)) == 1.0
    for top in (1e-290, 3e-7, 1.0, 5.0, 2.0 ** 29, 2.0 ** 30, 1e200, 1.7e308):
        s = cb._cost_scale(np.array([-top, top / 3.0]))
        assert 2.0 ** 29 <= top * s < 2.0 ** 30 and math.frexp(s)[0] == 0.5
    for top in (5e-324, 1e-300):                                        # past the largest power of two: capped
        assert cb._cost_scale(np.array([top])) == 2.0 ** 1023


# --- the bound ------------------------------------------------------------------------------------------------------

def _exact_lagrangian(mem, side, cost, lo, up, rlo, rup, y, n):
    """The Lagrangian value of ``y`` in rational arithmetic, wrong-signed multipliers on one-sided rows read as 0."""
    F = Fraction
    y = [F(float(v)) for v in y]
    m = len(y)
    total = F(0)
    for i in range(m):
        if y[i] > 0:
            if rlo[i] == -INF:
                y[i] = F(0)
            else:
                total += y[i] * F(float(rlo[i]))
        elif y[i] < 0:
            if rup[i] == INF:
                y[i] = F(0)
            else:
                total += y[i] * F(float(rup[i]))
    reduced = []
    for j in range(mem.shape[0]):
        d = F(float(cost[j])) - y[n]
        for u in mem[j]:
            if u >= 0:
                d -= y[int(u)]
        for t in range(side.shape[1]):
            d -= y[n + 1 + t] * F(float(side[j, t]))
        reduced.append(d)
        if up[j] == 0.0:
            continue
        total += d if lo[j] == 1.0 else min(d, F(0))
    return total, reduced


def _bound_case(seed, n=7, width=3, extra=25, nside=2, level=0.0, ylevel=1.0):
    rng = np.random.default_rng(seed)
    groups, cost = _program(seed, n, width, extra, level=level, spread=1.0)
    mem = _mem(groups, width)
    nc = len(groups)
    side = rng.normal(size=(nc, nside))
    lo = np.zeros(nc)
    up = (rng.random(nc) < 0.8).astype(float)
    lo[(rng.random(nc) < 0.2) & (up == 1.0)] = 1.0
    rlo = np.concatenate([np.ones(n), [2.0], rng.normal(size=nside)])
    rup = np.concatenate([np.ones(n), [INF], rlo[n + 1:] + rng.random(nside)])
    if nside:
        rlo[n + 1] = -INF                                               # one side row has an upper bound only
    y = ylevel * rng.normal(size=n + 1 + nside) + level / 2.0
    return mem, side, cost, lo, up, rlo, rup, y, n


@pytest.mark.parametrize("level", [0.0, 1e6, 1e12, 2.0 ** 60])
@pytest.mark.parametrize("seed", range(6))
def test_the_safe_bound_is_below_the_exact_lagrangian_at_a_large_shared_level(seed, level):
    mem, side, cost, lo, up, rlo, rup, y, n = _bound_case(seed, level=level)
    dlo, dhi = np.zeros(mem.shape[0]), np.zeros(mem.shape[0])
    safe, plain = cb._safe_bound(mem, side, cost, lo, up, rlo, rup, y, n, dlo, dhi)
    exact, reduced = _exact_lagrangian(mem, side, cost, lo, up, rlo, rup, y, n)
    assert Fraction(safe) <= exact <= Fraction(plain) + (Fraction(plain) - Fraction(safe))
    assert all(Fraction(float(dlo[j])) <= reduced[j] <= Fraction(float(dhi[j])) for j in range(mem.shape[0]))
    # ... and no further below than the rounding it allows for: a few thousand units of rounding of the terms' sizes
    size = sum(abs(Fraction(float(v))) for v in y) * mem.shape[0] + sum(abs(Fraction(float(c))) for c in cost)
    assert exact - Fraction(safe) <= Fraction(1e-9) * size + Fraction(1, 2 ** 900)


def test_the_safe_bound_is_strictly_below_where_plain_evaluation_rounds_above():
    """Costs at a level of 2^60 with multipliers that cancel them: evaluated in floating point with no allowance,
    the Lagrangian comes out above its exact value on some of these, and the safe value never does."""
    above = 0
    for seed in range(40):
        mem, side, cost, lo, up, rlo, rup, y, n = _bound_case(seed, level=2.0 ** 60)
        exact, _ = _exact_lagrangian(mem, side, cost, lo, up, rlo, rup, y, n)
        yc = np.array(y, dtype=float)
        for i in range(n + 1, yc.size):
            if (yc[i] > 0 and rlo[i] == -INF) or (yc[i] < 0 and rup[i] == INF):
                yc[i] = 0.0
        yc[n] = max(yc[n], 0.0)
        plain = sum(yc[i] * (rlo[i] if yc[i] > 0 else rup[i]) for i in range(yc.size) if yc[i] != 0.0)
        for j in range(mem.shape[0]):
            d = cost[j] - yc[n] - sum(yc[int(u)] for u in mem[j] if u >= 0) - float(yc[n + 1:] @ side[j])
            if up[j] != 0.0:
                plain += d if lo[j] == 1.0 else min(d, 0.0)
        above += Fraction(float(plain)) > exact
        safe, value = cb._safe_bound(mem, side, cost, lo, up, rlo, rup, y, n, np.zeros(mem.shape[0]))
        assert Fraction(safe) <= exact
        assert abs(value - float(plain)) <= 1e-9 * abs(value) + 1e-300    # the plain value is that evaluation
    assert above >= 1


def test_the_safe_bound_reads_a_wrong_signed_multiplier_as_zero():
    mem, side, cost, lo, up, rlo, rup, y, n = _bound_case(11)
    y = y.copy()
    y[n] = -3.0                                                         # the count row has no upper bound
    y[n + 1] = 2.0                                                      # this side row has no lower bound
    fixed = y.copy()
    fixed[n] = fixed[n + 1] = 0.0
    scratch = np.zeros(mem.shape[0])
    a = cb._safe_bound(mem, side, cost, lo, up, rlo, rup, y, n, scratch)
    b = cb._safe_bound(mem, side, cost, lo, up, rlo, rup, fixed, n, scratch)
    assert a == b and math.isfinite(a[0]) and math.isfinite(a[1])


def test_the_safe_bound_of_an_optimal_basis_is_just_below_the_lp_value():
    groups, cost = _program(12, 10, 3, 60)
    mem = _mem(groups)
    lp = CoverLP(10, 1.0, 3)
    lp.add_columns(mem, cost)
    res = lp.solve()
    nc = len(groups)
    y = np.concatenate([res.pi, [res.sigma], res.mu])
    rlo = np.concatenate([np.ones(10), [1.0]])
    rup = np.concatenate([np.ones(10), [INF]])
    safe, plain = cb._safe_bound(mem, np.zeros((nc, 0)), cost, np.zeros(nc), np.ones(nc), rlo, rup, y, 10,
                                 np.zeros(nc))
    assert safe <= plain and plain == pytest.approx(res.bound, rel=1e-12)
    assert safe <= res.objective and res.objective - safe <= 1e-6 * abs(res.objective)
    assert plain - safe <= 1e-12 * abs(res.objective)                    # the allowance is a few units of rounding


def test_the_sums_allowance_covers_the_rows_when_every_column_is_held_at_zero():
    """With no column free the value is the sum of the rows' multipliers alone. These three round above their
    exact sum when added in order, and the allowance of the sum brings the safe value back under it."""
    mem = _mem([(0,), (1,), (2,)])
    y = np.array([1.0, 1.5 * 2.0 ** -53, 1.5 * 2.0 ** -53, 0.0])
    rlo, rup = np.array([1.0, 1.0, 1.0, 0.0]), np.array([1.0, 1.0, 1.0, INF])
    safe, plain = cb._safe_bound(mem, np.zeros((3, 0)), np.zeros(3), np.zeros(3), np.zeros(3), rlo, rup, y, 3,
                                 np.zeros(3))
    exact = sum(Fraction(float(v)) for v in y)
    assert Fraction(plain) > exact                                      # the plain sum is above its exact value
    assert Fraction(safe) <= exact and exact - Fraction(safe) <= Fraction(1, 2 ** 45)


def test_a_ray_proves_a_node_only_under_the_boxes_it_holds_for():
    mem = _mem([(0,), (0,)])
    side, zero, scratch = np.zeros((2, 0)), np.zeros(2), np.zeros(2)
    rlo, rup = np.array([1.0, 0.0]), np.array([1.0, INF])
    ray = np.array([1.0, 0.0])                                          # the unit's row: it must be covered
    held = np.zeros(2)
    assert cb._ray_proves(mem, side, held, np.zeros(2), rlo, rup, ray, 1, zero, scratch)        # no column may cover it
    assert not cb._ray_proves(mem, side, held, np.array([1.0, 0.0]), rlo, rup, ray, 1, zero, scratch)   # value 0
    assert not cb._ray_proves(mem, side, held, np.ones(2), rlo, rup, ray, 1, zero, scratch)     # value -1
    assert not cb._ray_proves(mem, side, held, np.zeros(2), rlo, rup, -ray, 1, zero, scratch)   # the wrong sign


def test_a_ray_whose_value_is_within_its_rounding_proves_nothing():
    """The ray's value under zero costs is 2^-1001, positive, and less than the bound on what rounding and
    underflow can have added to it: the node stays open."""
    mem = _mem([(0,), (0,)])
    rlo, rup = np.array([1.0, 0.0]), np.array([1.0, INF])
    ray = np.array([2.0 ** -1001, 0.0])
    safe, plain = cb._safe_bound(mem, np.zeros((2, 0)), np.zeros(2), np.zeros(2), np.zeros(2), rlo, rup, ray, 1,
                                 np.zeros(2))
    assert plain == 2.0 ** -1001 and safe < 0.0
    assert not cb._ray_proves(mem, np.zeros((2, 0)), np.zeros(2), np.zeros(2), rlo, rup, ray, 1, np.zeros(2),
                              np.zeros(2))


def test_a_reduced_costs_allowance_counts_the_multipliers_when_the_cost_is_zero():
    """A column of zero cost over three units whose multipliers round when summed: the computed reduced cost is off
    by half a unit of rounding of the multipliers' size, which an allowance built from the cost alone would miss."""
    mem = _mem([(0, 1, 2)])
    rlo, rup = np.array([1.0, 1.0, 1.0, 0.0]), np.array([1.0, 1.0, 1.0, INF])
    for sign in (1.0, -1.0):
        y = sign * np.array([1.0, 1.5 * 2.0 ** -53, 1.5 * 2.0 ** -53, 0.0])
        dlo, dhi = np.zeros(1), np.zeros(1)
        cb._safe_bound(mem, np.zeros((1, 0)), np.zeros(1), np.zeros(1), np.ones(1), rlo, rup, y, 3, dlo, dhi)
        exact = -sum(Fraction(float(v)) for v in y)
        computed = ((0.0 - y[0]) - y[1]) - y[2]
        assert Fraction(float(computed)) != exact                       # the plain reduced cost is not the exact one
        assert Fraction(float(dlo[0])) <= exact <= Fraction(float(dhi[0]))
        assert dhi[0] - dlo[0] <= 2.0 ** -45


def test_a_reduced_costs_factor_is_taken_at_its_number_of_terms():
    """A reduced cost over three units, the count row and two side rows is a sum of 3 + 2 + 2 terms. Here every
    term is a small integer and they cancel, so the computed reduced cost is 0 and its two ends are the allowance
    itself: the factor for seven terms times the magnitudes' sum, 28."""
    mem = _mem([(0, 1, 2)])
    side = np.array([[0.5, 0.25]])
    rlo, rup = np.array([1.0, 1.0, 1.0, 1.0, 0.0, -INF]), np.array([1.0, 1.0, 1.0, INF, INF, 5.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 8.0, -16.0])
    dlo, dhi = np.zeros(1), np.zeros(1)
    cb._safe_bound(mem, side, np.array([10.0]), np.zeros(1), np.ones(1), rlo, rup, y, 3, dlo, dhi)
    assert dhi[0] == cb._gamma(7.0) * 28.0 and dlo[0] == -dhi[0]


def test_the_values_factor_is_taken_at_its_number_of_terms():
    """The value is a sum of columns + rows terms: here four columns, two cover rows, the count row and a side
    row. With every column held at 0 and the two multipliers cancelling, the plain value is 0 and the safe value
    is the allowance alone: the factor for eight terms times the magnitudes' sum, 2."""
    mem = _mem([(0,), (1,), (0, 1), (0, 1)])
    rlo, rup = np.array([1.0, 1.0, 0.0, -INF]), np.array([1.0, 1.0, INF, 3.0])
    y = np.array([1.0, -1.0, 0.0, 0.0])
    safe, plain = cb._safe_bound(mem, np.zeros((4, 1)), np.zeros(4), np.zeros(4), np.zeros(4), rlo, rup, y, 2,
                                 np.zeros(4))
    assert plain == 0.0 and safe == -2.0 * cb._gamma(8.0)


def test_the_allowance_factor_meets_the_lemmas_requirement_at_every_size():
    """For a sum of m terms the lemma needs g >= (m + 1) u / ((1 - m u)^2 (1 - u)^3). gamma_{m+2} meets that only up
    to about 2^26 terms; the factor used meets it at every size an array can have, and is no looser than its two
    spare units in the numerator and the product's expansion make it."""
    u = Fraction(1, 2 ** 53)

    def need(m):
        return (m + 1) * u / ((1 - m * u) ** 2 * (1 - u) ** 3)

    for m in (1, 2, 7, 100, 10 ** 6, 2 ** 25, 2 ** 27, 2 ** 30, 10 ** 12, 2 ** 45, 2 ** 51):
        g = Fraction(cb._gamma(float(m)))
        assert g >= need(m)
        if m <= 2 ** 45:                                                # past that the expansion itself is loose
            assert g <= need(m) * Fraction(m + 3, m + 1) * Fraction(1001, 1000)
    m = 2 ** 27
    assert (m + 2) * u / (1 - (m + 2) * u) < need(m)                    # where gamma_{m+2} falls short


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 8), width=st.integers(1, 4), extra=st.integers(0, 30),
       nside=st.integers(0, 3), level=st.sampled_from([0.0, 1.0, 1e8, 1e15, 2.0 ** 70]),
       ylevel=st.sampled_from([0.0, 1e-200, 1.0, 1e9, 1e30]))
def test_property_the_safe_bound_never_exceeds_the_exact_lagrangian(seed, n, width, extra, nside, level, ylevel):
    mem, side, cost, lo, up, rlo, rup, y, n = _bound_case(seed, n, width, extra, nside, level, ylevel)
    dlo, dhi = np.zeros(mem.shape[0]), np.zeros(mem.shape[0])
    safe, plain = cb._safe_bound(mem, side, cost, lo, up, rlo, rup, y, n, dlo, dhi)
    exact, reduced = _exact_lagrangian(mem, side, cost, lo, up, rlo, rup, y, n)
    assert Fraction(safe) <= exact
    assert all(Fraction(float(dlo[j])) <= reduced[j] <= Fraction(float(dhi[j])) for j in range(mem.shape[0]))


# --- the compiled pieces --------------------------------------------------------------------------------------------

def test_the_unit_lists_hold_each_units_columns_in_order():
    mem = np.array([[0, 2, -1], [-1, 1, 2], [0, 1, 2], [3, -1, -1]], dtype=np.int64)
    start, cols = cb._unit_lists(mem, 5)
    lists = [cols[start[u]:start[u + 1]].tolist() for u in range(5)]
    assert lists == [[0, 2], [1, 2], [0, 1, 2], [3], []]


class _Path:
    """The boxes a path of decisions gives, applied from nothing: the reference for :func:`cover_bnb._switch`."""

    def __init__(self, mem, glob):
        self.mem, self.glob = mem, glob

    def boxes(self, decisions):
        nc = self.mem.shape[0]
        ban, one = np.zeros(nc, dtype=int), np.zeros(nc, dtype=int)
        for kind, a, b in decisions:
            for j in range(nc):
                g = set(int(u) for u in self.mem[j] if u >= 0)
                if kind == cb.TOGETHER and len(g & {a, b}) == 1:
                    ban[j] += 1
                elif kind == cb.APART and {a, b} <= g:
                    ban[j] += 1
                elif kind == cb.ONE and j == a:
                    one[j] += 1
                elif kind == cb.ZERO and j == a:
                    ban[j] += 1
        up = np.where((ban > 0) | self.glob, 0.0, 1.0)
        lo = np.where((one > 0) & (up == 1.0), 1.0, 0.0)
        return lo, up, int(np.sum((one > 0) & (up == 0.0)))


def _random_tree(rng, mem, n, size):
    tree = cb._Tree()
    paths = {0: []}
    for _ in range(size):
        parent = int(rng.integers(0, tree.size))
        kind = int(rng.integers(0, 4))
        if kind in (cb.TOGETHER, cb.APART):
            if n < 2:
                continue
            a, b = sorted(rng.choice(n, size=2, replace=False).tolist())
        else:
            a, b = int(rng.integers(0, mem.shape[0])), -1
        node = tree.add(parent, kind, a, b)
        paths[node] = paths[parent] + [(kind, a, b)]
    return tree, paths


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 7), width=st.integers(1, 3), extra=st.integers(0, 15),
       size=st.integers(0, 25), moves=st.integers(1, 30))
def test_property_moving_between_any_nodes_gives_the_boxes_of_the_target_path(seed, n, width, extra, size, moves):
    rng = np.random.default_rng(seed)
    groups, _ = _program(seed, n, width, extra)
    mem = _mem(groups, width)
    nc = mem.shape[0]
    tree, paths = _random_tree(rng, mem, n, size)
    state = cb._Boxes(mem, n)
    state.glob[:] = rng.random(nc) < 0.15
    ref = _Path(mem, state.glob.copy())
    lo0, up0, _ = ref.boxes([])
    state.lo[:], state.up[:] = lo0, up0                                 # the boxes of the root under the fixed columns
    cur, lp_lo, lp_up = 0, lo0.copy(), up0.copy()
    for _ in range(moves):
        tgt = int(rng.integers(0, tree.size))
        changed = state.move(tree, cur, tgt)
        lp_lo[changed], lp_up[changed] = state.lo[changed], state.up[changed]     # what set_bounds is told
        lo, up, conflicts = ref.boxes(paths[tgt])
        assert np.array_equal(state.lo, lo) and np.array_equal(state.up, up)
        assert np.array_equal(lp_lo, lo) and np.array_equal(lp_up, up)
        assert state.conflicts == conflicts
        assert len(set(changed.tolist())) == changed.size
        cur = tgt


def test_the_tree_keeps_every_node_past_its_first_allocation():
    tree = cb._Tree()
    made = [tree.add(i // 2, i % 4, i, i + 1) for i in range(300)]
    assert made == list(range(1, 301)) and tree.size == 301
    for i, node in enumerate(made):
        assert (tree.parent[node], tree.kind[node], tree.a[node], tree.b[node]) == (i // 2, i % 4, i, i + 1)
        assert tree.depth[node] == tree.depth[i // 2] + 1
    assert tree.depth[0] == 0 and tree.deepest == int(tree.depth[:tree.size].max())


def test_a_move_along_a_path_deeper_than_the_first_stack_gives_the_paths_boxes():
    mem = _mem([(0,)] * 100)
    tree, node, path = cb._Tree(), 0, []
    for j in range(90):
        kind = cb.ZERO if j % 3 else cb.ONE
        node = tree.add(node, kind, j, -1)
        path.append((kind, j, -1))
    state = cb._Boxes(mem, 1)
    lo, up, _ = _Path(mem, np.zeros(100, dtype=bool)).boxes(path)
    changed = state.move(tree, 0, node)
    assert np.array_equal(state.lo, lo) and np.array_equal(state.up, up)
    assert sorted(changed.tolist()) == list(range(90))
    back = state.move(tree, node, 0)
    assert not state.lo.any() and state.up.all() and sorted(back.tolist()) == list(range(90))


def test_a_move_to_the_same_node_changes_nothing():
    groups, _ = _program(1, 6, 2, 10)
    mem = _mem(groups, 2)
    tree = cb._Tree()
    node = tree.add(0, cb.TOGETHER, 0, 1)
    state = cb._Boxes(mem, 6)
    assert state.move(tree, 0, node).size > 0
    assert state.move(tree, node, node).size == 0


def _assess(x, mem, n, held=()):
    """What the kernel finds at ``x`` with the columns ``held`` held at 0 and every other one free."""
    lo, up = np.zeros(len(mem)), np.ones(len(mem))
    up[list(held)] = 0.0
    count = np.full(n, 77, dtype=np.int64)                              # scratch: whatever it holds does not count
    f = np.zeros((n, n))
    pairs = np.zeros((n * (n - 1) // 2 + 1, 2), dtype=np.int64)
    out = np.zeros(3, dtype=np.int64)
    cb._assess(np.asarray(x, dtype=float), mem, lo, up, count, f, pairs, out)
    assert not f.any()                                                  # the scratch is left clean
    return tuple(int(v) for v in out)


def test_an_integral_point_is_reported_as_integral():
    mem = _mem([(0, 1), (2, 3), (0, 2), (1, 3)])
    assert _assess([1.0, 1.0 - 1e-12, 1e-12, 0.0], mem, 4)[0] == cb.INTEGRAL


def test_the_branching_pair_is_the_largest_fractional_one():
    mem = _mem([(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)])
    code, r, s = _assess([0.7, 0.3, 0.3, 0.6, 0.4, 0.4], mem, 6)
    assert (code, r, s) == (cb.PAIR, 0, 1)
    code, r, s = _assess([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], mem, 6)        # every pair ties: the lowest pair
    assert (code, r, s) == (cb.PAIR, 0, 1)
    code, r, s = _assess([0.2, 0.8, 0.8, 0.9, 0.1, 0.1], mem, 6)
    assert (code, r, s) == (cb.PAIR, 3, 4)


def test_the_branching_pair_holds_the_unit_with_the_fewest_free_columns():
    """Units 3, 4 and 5 are in one more column each than units 0, 1 and 2, so a pair of the first triangle is taken
    though the second one's total is larger. With that extra column and one of the second triangle held at 0, unit 3
    has the fewest free columns."""
    mem = _mem([(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (3, 4, 5)])
    x = [0.6, 0.4, 0.4, 0.8, 0.2, 0.2, 0.0]
    assert _assess(x, mem, 6) == (cb.PAIR, 0, 1)
    assert _assess(x, mem, 6, held=[6, 4]) == (cb.PAIR, 3, 4)


def test_a_pair_summed_over_several_columns_is_one_fraction():
    mem = _mem([(0, 1, 2), (0, 1, 3), (2, 3, -1), (0, 2, -1), (1, 3, -1)])
    code, r, s = _assess([0.4, 0.4, 0.2, 0.2, 0.2], mem, 4)             # units 0 and 1 together at 0.8
    assert (code, r, s) == (cb.PAIR, 0, 1)


def test_with_no_fractional_pair_the_branch_is_on_the_largest_fractional_column():
    mem = _mem([(0, 1), (0, 1), (0, 1)])
    assert _assess([0.25, 0.45, 0.30], mem, 2) == (cb.COLUMN, 1, -1)
    assert _assess([0.5, 0.5, 0.0], mem, 2) == (cb.COLUMN, 0, -1)       # a tie: the lowest column


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 7), width=st.integers(1, 3), extra=st.integers(0, 20))
def test_property_the_branching_pair_is_the_reference_one(seed, n, width, extra):
    rng = np.random.default_rng(seed)
    groups, _ = _program(seed, n, width, extra)
    mem = _mem(groups, width)
    x = np.where(rng.random(len(groups)) < 0.5, 0.0, rng.random(len(groups)))
    x[rng.random(len(groups)) < 0.2] = 1.0
    f = {}
    for j, g in enumerate(groups):
        if x[j] > cb.INT_TOL:
            for a in g:
                for b in g:
                    if a < b:
                        f[(a, b)] = f.get((a, b), 0.0) + x[j]
    frac = [j for j in range(len(groups)) if cb.INT_TOL < x[j] < 1.0 - cb.INT_TOL]
    inside = {p: v for p, v in f.items() if cb.FRAC_TOL < v < 1.0 - cb.FRAC_TOL}
    held = np.flatnonzero(rng.random(len(groups)) < 0.4)
    free = [sum(1 for j, g in enumerate(groups) if u in g and j not in set(held.tolist())) for u in range(n)]
    code, r, s = _assess(x, mem, n, held)
    if not frac:
        assert code == cb.INTEGRAL
    elif inside:
        assert code == cb.PAIR
        assert (r, s) == min(inside, key=lambda p: (min(free[p[0]], free[p[1]]), -inside[p], p))
    else:
        assert code == cb.COLUMN and r == min(j for j in frac if x[j] == max(x[frac]))


def test_the_parity_rows_mark_the_columns_that_meet_a_set_oddly():
    mem = _mem([(0, 1), (1, 2), (0, 1, 2), (3, -1, -1), (2, 3, -1)], 3)
    sets = np.array([[True, True, True, False], [True, False, False, False], [False, False, False, True]])
    x = np.array([0.5, 0.25, 0.125, 1.0, 2.0])
    par, act = np.zeros((3, 5)), np.zeros(3)
    cb._parity_rows(mem, sets, x, par, act)
    # the last set holds the last unit: padding read as a unit would count it once for each padded entry
    assert par.tolist() == [[0.0, 0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0]]
    assert act.tolist() == [2.125, 0.625, 3.0]


def test_fixing_takes_the_columns_whose_reduced_cost_reaches_the_gap():
    mem = _mem([(0,), (0,), (0,), (0,)])
    state = cb._Boxes(mem, 1)
    state.one[2] = 1
    state.lo[2] = 1.0
    state.ban[3] = 1
    state.up[3] = 0.0
    dhi = np.array([5.0, 4.999, 7.0, 9.0])
    fixed, changed = state.fix(dhi, 5.0)
    assert fixed.tolist() == [0, 2, 3] and changed.tolist() == [0, 2]   # column 3's box was at zero already
    assert state.glob.tolist() == [True, False, True, True]
    assert state.up.tolist() == [0.0, 1.0, 0.0, 0.0] and state.lo.tolist() == [0.0, 0.0, 0.0, 0.0]
    assert state.conflicts == 1                                         # column 2 is held at one by the path
    again, moved = state.fix(dhi, 5.0)
    assert again.size == 0 and moved.size == 0                          # nothing is fixed twice
    none, _ = cb._Boxes(mem, 1).fix(np.array([-3.0, -1.0, 0.0, 2.0]), 0.0)
    assert none.tolist() == [0, 1, 2, 3]                                # a gap of zero or less takes every column
    signed, _ = cb._Boxes(mem, 1).fix(np.array([-6.0, 6.0, -5.0, 5.0]), 5.0)
    assert signed.tolist() == [1, 3]                                    # a negative reduced cost counts as zero


# --- edge cases -----------------------------------------------------------------------------------------------------

def test_one_column_covering_every_unit():
    result = solve_cover(_mem([(0, 1, 2)]), [4.0], 3)
    assert result.status == "optimal" and result.columns.tolist() == [0]
    assert result.objective == 4.0 and result.nodes == 1


def test_one_unit():
    result = solve_cover(_mem([(0,), (0,)]), [3.0, 2.0], 1)
    assert result.columns.tolist() == [1] and result.objective == 2.0


def test_no_columns_at_all():
    result = solve_cover(np.zeros((0, 2), dtype=np.int64), np.zeros(0), 3)
    assert result.status == "infeasible" and result.columns is None and result.nodes == 0
    assert result.objective == INF and result.dual_bound == INF


def test_a_unit_no_column_holds_has_no_cover():
    result = solve_cover(_mem([(0, 1), (0,), (1,)]), [1.0, 1.0, 1.0], 3)
    assert result.status == "infeasible" and result.columns is None


def test_units_that_can_only_be_covered_twice_have_no_cover():
    groups = [(0, 1), (1, 2), (0, 2)]
    result = solve_cover(_mem(groups), [1.0, 1.0, 1.0], 3)              # the LP has the half-triangle; no cover exists
    assert result.status == "infeasible"
    assert _brute(groups, [1.0, 1.0, 1.0], 3)[0] is None


def test_rows_no_cover_meets_give_no_cover():
    groups, cost = _program(13, 6, 2, 15)
    rows = (np.ones((1, len(groups))), [-INF], [1.0])                   # at most one column over six units of pairs
    result = solve_cover(_mem(groups), cost, 6, rows=rows)
    _check(result, groups, cost, 6, rows=rows)
    assert result.status == "infeasible"


def test_equal_costs_everywhere_end_in_a_few_nodes():
    groups = _pairs(10)
    result = solve_cover(_mem(groups), np.full(len(groups), 3.0), 10)
    assert result.objective == 15.0 and result.nodes <= 30              # 945 covers tie; the bound closes the ties


def test_zero_costs_everywhere():
    groups = _pairs(8)
    result = solve_cover(_mem(groups), np.zeros(len(groups)), 8)
    assert result.status == "optimal" and result.objective == 0.0 and result.nodes <= 20
    assert result.dual_bound <= 0.0 and result.dual_bound >= -1e-200


def test_negative_costs():
    groups, cost = _program(14, 8, 3, 30)
    cost = cost - 20.0
    _check(solve_cover(_mem(groups), cost, 8), groups, cost, 8)


def test_duplicate_columns_at_different_costs_use_the_cheaper():
    groups = [(0, 1), (0, 1), (2,), (2,)]
    result = solve_cover(_mem(groups), [5.0, 4.0, 1.0, 2.0], 3)
    assert result.columns.tolist() == [1, 2] and result.objective == 5.0


def test_min_columns_of_zero_and_no_rows():
    groups, cost = _program(15, 6, 3, 12)
    none = solve_cover(_mem(groups), cost, 6, min_columns=0, rows=(np.zeros((0, len(groups))), [], []))
    assert none.objective == solve_cover(_mem(groups), cost, 6).objective


def test_members_may_be_padded_anywhere():
    a = solve_cover(np.array([[0, 1, -1], [2, -1, -1], [0, -1, -1], [1, 2, -1]]), [3.0, 1.0, 1.0, 1.0], 3)
    b = solve_cover(np.array([[-1, 0, 1], [-1, -1, 2], [0, -1, -1], [1, -1, 2]]), [3.0, 1.0, 1.0, 1.0], 3)
    assert a.columns.tolist() == b.columns.tolist() == [2, 3] and a.objective == b.objective == 2.0


def test_a_row_met_only_within_the_tolerance_counts_as_met():
    groups = [(0, 1), (0,), (1,)]
    cost = [1.0, 5.0, 5.0]
    rows = (np.array([[1.0, 0.0, 0.0]]), [-INF], [1.0 - 5e-10])         # the pair misses the row by 5e-10
    assert solve_cover(_mem(groups), cost, 2, rows=rows).columns.tolist() == [0]
    assert solve_cover(_mem(groups), cost, 2, rows=rows, row_tol=1e-10).columns.tolist() == [1, 2]
    assert solve_cover(_mem(groups), cost, 2, rows=rows, row_tol=0.0).columns.tolist() == [1, 2]


def test_a_row_missed_by_one_float_is_missed():
    """The check compares the correctly rounded sum of a cover's coefficients with the row's own bounds. The
    relaxation is given the row one float wider, and a cover inside that sliver is not admitted."""
    groups = [(0, 1), (0,), (1,)]
    cost = [1.0, 5.0, 5.0]
    over = (np.array([[1.0 + 2.0 ** -52, 0.0, 0.0]]), [-INF], [1.0])
    assert solve_cover(_mem(groups), cost, 2, rows=over, row_tol=0.0).columns.tolist() == [1, 2]
    under = (np.array([[1.0 - 2.0 ** -53, 0.5, 0.5]]), [1.0], [INF])       # the singles reach the bound exactly
    assert solve_cover(_mem(groups), cost, 2, rows=under, row_tol=0.0).columns.tolist() == [1, 2]
    exact = (np.array([[1.0, 0.0, 0.0]]), [1.0], [1.0])
    assert solve_cover(_mem(groups), cost, 2, rows=exact, row_tol=0.0).columns.tolist() == [0]


def test_the_relaxation_is_given_each_row_one_float_wider_than_the_check(monkeypatch):
    lower, upper = cb._widen(np.array([-INF, 1.0, 0.0, -2.0]), np.array([2.0, INF, 0.0, -2.0]))
    assert lower.tolist() == [-INF, 1.0 - 2.0 ** -53, -5e-324, -2.0 - 2.0 ** -51]
    assert upper.tolist() == [2.0 + 2.0 ** -51, INF, 5e-324, -2.0 + 2.0 ** -52]
    told, real = [], CoverLP.add_rows

    def add_rows(self, coef, lo, up):
        told.append((np.array(coef), np.array(lo), np.array(up)))
        return real(self, coef, lo, up)

    monkeypatch.setattr(CoverLP, "add_rows", add_rows)
    groups, cost = _program(3, 8, 2, 24)
    coef = np.arange(len(groups), dtype=float)[None, :] / len(groups)
    solve_cover(_mem(groups), cost, 8, rows=(coef, [0.25], [3.0]), row_tol=0.125)
    assert len(told) == 1 and np.array_equal(told[0][0], coef)
    assert told[0][1].tolist() == [np.nextafter(0.125, -INF)] and told[0][2].tolist() == [np.nextafter(3.125, INF)]


def test_a_callers_row_is_kept_when_the_cuts_with_no_multiplier_are_dropped(monkeypatch):
    """The triangles' two cuts are one row twice, so one of them carries no multiplier and is dropped. The caller's
    row carries none either (it is slack at the root), and it stays, first, with the one cut kept."""
    groups, cost = _two_triangles()
    rows = (np.ones((1, len(groups))), [-INF], [5.0])                   # at most five columns: slack everywhere
    gone, real = [], CoverLP.delete_rows

    def delete_rows(self, which):
        gone.extend(np.asarray(which).tolist())
        return real(self, which)

    monkeypatch.setattr(CoverLP, "delete_rows", delete_rows)
    result = solve_cover(_mem(groups), cost, 6, rows=rows, separator=_separator(6))
    assert result.objective == 12.0 and result.cuts_added == 2 and result.cuts_kept == 1
    assert len(gone) == 1 and gone[0] in (1, 2)                         # a cut, and not row 0, the caller's
    search = _search(monkeypatch, groups, cost, 6, rows=rows, separator=_separator(6))
    search._cut(search._solve(False))
    assert search.srows.shape == (2, len(groups)) and np.array_equal(search.srows[0], rows[0][0])
    assert search.slo[0] == -INF and search.sup[0] == np.nextafter(5.0 + 1e-9, INF)
    assert search.slo[1] == 1.0 and search.sup[1] == INF                # the cut: at least one column across
    assert set(np.flatnonzero(search.srows[1]).tolist()) == {j for j, (a, b) in enumerate(groups)
                                                             if (a < 3) != (b < 3)}
    _check(result, groups, cost, 6, rows=rows)


def test_a_cover_the_lp_admits_within_its_tolerance_but_the_row_refuses_is_not_returned():
    """The linear program's rows hold to its own tolerance, so its point can miss a side row by a little more than
    ``row_tol``. The cover is checked against the row directly, and the search goes on without it."""
    groups = [(0, 1), (0,), (1,)]
    cost = [1.0, 5.0, 5.0]
    miss = 1.5e-9                                                       # above row_tol, inside the LP's tolerance
    rows = (np.array([[1.0, 0.0, 0.0]]), [-INF], [1.0 - miss - 1e-9])
    lp = CoverLP(2, 1.0, 2)
    lp.add_columns(_mem(groups), cost)
    lp.add_rows(rows[0], rows[1], [rows[2][0] + 1e-9])
    assert lp.solve().x.tolist() == [1.0, 0.0, 0.0]                     # the LP takes the pair
    result = solve_cover(_mem(groups), cost, 2, rows=rows)
    assert result.columns.tolist() == [1, 2] and result.objective == 10.0
    alone = solve_cover(_mem(groups[:1]), cost[:1], 2, rows=(rows[0][:, :1], rows[1], rows[2]))
    assert alone.status == "infeasible"


def test_a_refused_point_with_a_column_of_no_unit_still_free_is_branched_on_that_column():
    """A column with no unit can join any cover. When the relaxation's point is refused by a row and every column
    of it is held, the node's other covers are that point with such columns added, so the node is branched on the
    first one still free; closing it would lose the cover that takes the column and meets the row."""
    groups = [(0, 1), ()]
    cost = [1.0, 0.5]
    rows = (np.array([[1.0, -5e-9]]), [-INF], [1.0 - 2.5e-9])           # the pair alone misses the row by 1.5e-9
    lp = CoverLP(2, 1.0, 2)
    lp.add_columns(_mem(groups, 2), cost)
    lp.add_rows(rows[0], rows[1], [rows[2][0] + 1e-9])
    assert lp.solve().x.tolist() == [1.0, 0.0]                          # the LP's tolerance takes the pair alone
    result = solve_cover(_mem(groups, 2), cost, 2, rows=rows)
    assert result.status == "optimal" and result.columns.tolist() == [0, 1] and result.objective == 1.5
    _check(result, groups, cost, 2, rows=rows)


def test_costs_whose_sum_over_a_cover_would_overflow_are_refused():
    with pytest.raises(MlsynthDataError, match="too large"):
        solve_cover(_mem([(0,), (1,)]), [1e308, 1e308], 2)
    three = [6e307, 6e307, 6e307]
    with pytest.raises(MlsynthDataError, match="too large"):           # a cover may hold both columns of no unit
        solve_cover(_mem([(0,), (), ()]), three, 1)
    result = solve_cover(_mem([(0,), (0,), (0,)]), three, 1)            # here a cover holds one column
    assert result.status == "optimal" and result.objective == 6e307 and result.dual_bound <= 6e307


# --- the rules that guard a decision --------------------------------------------------------------------------------

def test_a_cutoff_the_safe_bound_does_not_confirm_is_solved_to_the_end(monkeypatch):
    """The linear program stops at the incumbent's threshold on its own arithmetic. With every evaluation of the
    bound made to fall short, no stop is confirmed: each is followed by a solve with no cutoff, and the search
    closes its nodes by their points alone, at the same optimum."""
    groups, cost = _program(37, 9, 3, 40)                               # its search closes nodes at a cutoff
    base = solve_cover(_mem(groups), cost, 9)
    real_bound, real_solve = cb._safe_bound, CoverLP.solve
    calls = []

    def short(mem, side, costs, *rest):
        safe, plain = real_bound(mem, side, costs, *rest)
        if not np.any(costs):                                           # a ray, valued under zero costs: as it is
            return safe, plain
        return safe - 2.0 ** 40, plain - 2.0 ** 40

    def solve(self, **kw):
        res = real_solve(self, **kw)
        calls.append((kw.get("cutoff") is not None, res.status))
        return res

    monkeypatch.setattr(cb, "_safe_bound", short)
    monkeypatch.setattr(CoverLP, "solve", solve)
    result = solve_cover(_mem(groups), cost, 9)
    assert result.objective == base.objective and result.nodes > base.nodes
    stops = [i for i, (cut, status) in enumerate(calls) if status == "cutoff"]
    assert stops and all(calls[i][0] and not calls[i + 1][0] for i in stops)
    _check(result, groups, cost, 9)


def test_a_ray_the_safe_evaluation_does_not_confirm_is_branched_on(monkeypatch):
    groups = [(0, 1), (1, 2), (0, 2)]
    monkeypatch.setattr(cb, "_ray_proves", lambda *a: False)
    result = solve_cover(_mem(groups), [1.0, 1.0, 1.0], 3)
    assert result.status == "infeasible" and result.nodes > 1 and result.variable_branches >= 1


def test_an_unconfirmed_ray_still_ends_at_the_optimum(monkeypatch):
    groups, cost = _program(17, 7, 2, 14)
    rows = (np.array([[float(len(g))] for g in groups]).T, [-INF], [6.0])
    groups.append((0, 1, 2))                                            # one column of three keeps a cover in reach
    cost = np.append(cost, 1.0)
    rows = (np.append(rows[0], [[0.0]], axis=1), rows[1], rows[2])
    base = solve_cover(_mem(groups, 3), cost, 7, rows=rows)
    monkeypatch.setattr(cb, "_ray_proves", lambda *a: False)
    result = solve_cover(_mem(groups, 3), cost, 7, rows=rows)
    assert result.status == base.status and result.objective == base.objective
    _check(result, groups, cost, 7, rows=rows)


def test_an_lp_stopped_at_its_iteration_limit_is_branched_on(monkeypatch):
    groups, cost = _program(18, 5, 2, 6)

    class Limited(CoverLP):
        def solve(self, **kw):
            return super().solve(max_iterations=1, **{k: v for k, v in kw.items() if k != "max_iterations"})

    monkeypatch.setattr(cb, "CoverLP", Limited)
    result = solve_cover(_mem(groups), cost, 5)
    _check(result, groups, cost, 5)
    assert result.variable_branches >= 1


def test_a_point_with_every_column_decided_is_checked_directly(monkeypatch):
    """With every LP stopped at once and no ray believed, the search reaches nodes whose columns are all fixed, and
    each such point is accepted or refused by the cover, the count and the rows themselves."""
    groups = [(0, 1), (0,), (1,), (0, 1)]
    cost = [4.0, 1.0, 1.0, 3.0]

    class Stopped(CoverLP):
        def solve(self, **kw):
            return super().solve(max_iterations=0)

    monkeypatch.setattr(cb, "CoverLP", Stopped)
    monkeypatch.setattr(cb, "_ray_proves", lambda *a: False)
    result = solve_cover(_mem(groups), cost, 2)
    assert result.status == "optimal" and result.columns.tolist() == [1, 2] and result.objective == 2.0
    rows = (np.array([[0.0, 1.0, 1.0, 0.0]]), [-INF], [1.0])            # not both singles
    result = solve_cover(_mem(groups), cost, 2, rows=rows)
    assert result.columns.tolist() == [3] and result.objective == 3.0
    assert solve_cover(_mem(groups), cost, 2, min_columns=3).status == "infeasible"


def test_a_cover_found_at_a_decided_point_enters_the_bound_with_its_rounding(monkeypatch):
    """With no linear program ever finishing, the cover is found at a node whose columns are all decided. Its cost
    is a sum rounded once, here upward, and the bound must not pass the exact sum."""
    cost = [1.0, 1.0 + 3 * 2.0 ** -52]
    best = Fraction(cost[0]) + Fraction(cost[1])

    class Unfinished(CoverLP):
        def solve(self, **kw):
            return dataclasses.replace(super().solve(max_iterations=0), status="iteration_limit")

    monkeypatch.setattr(cb, "CoverLP", Unfinished)
    result = solve_cover(_mem([(0,), (1,)]), cost, 2)
    assert result.status == "optimal" and result.columns.tolist() == [0, 1]
    assert result.objective == float(best) and Fraction(result.objective) > best     # the sum rounds upward
    assert Fraction(result.dual_bound) <= best and float(best) - result.dual_bound <= 1e-14
    assert result.incumbent_node == 3 and result.nodes == 7 and result.variable_branches == 3


def test_a_node_whose_path_holds_a_column_fixed_at_zero_closes_with_no_solve(monkeypatch, caplog):
    """Reduced-cost fixing holds a column at 0 for the rest of the search. A node whose path holds that column at 1
    has only covers the fixing set aside, counted in the dual bound when the column was fixed, so it closes
    without a linear program and without moving the bound."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, cost = _two_triangles()
    search = _search(monkeypatch, groups, cost, 6, verbose=True, name="held")
    out = search._evaluate(0, -INF, -INF, -INF)
    assert out is not None                                              # the root branches
    j = groups.index((0, 1))
    node = search.tree.add(0, cb.ONE, j, -1)
    fixed, changed = search.boxes.fix(np.where(np.arange(len(groups)) == j, 1.0, -1.0), 0.5)
    assert fixed.tolist() == [j]
    search._set(changed)
    search._set(search.boxes.move(search.tree, 0, node))
    assert search.boxes.conflicts == 1
    monkeypatch.setattr(CoverLP, "solve", lambda self, **kw: 1 / 0)     # any solve would raise
    dual = search.dual
    assert search._evaluate(node, *out[:3]) is None
    assert search.nodes == 2 and search.dual == dual
    line = _node_lines(caplog)[-1]
    assert line.startswith("held node 2 depth 1 lp none ") and " -> fixed open " in line


def test_a_cut_that_leaves_the_relaxation_with_no_point_ends_the_search_at_the_root():
    groups = [(0, 1), (1, 2), (0, 2)]                                   # no column meets the three units oddly
    result = solve_cover(_mem(groups), [1.0, 1.0, 1.0], 3, separator=_separator(3))
    assert result.status == "infeasible" and result.nodes == 1 and result.cuts_added == 1
    assert solve_cover(_mem(groups), [1.0, 1.0, 1.0], 3).nodes > 1      # without the cut it takes branching


# --- the separator --------------------------------------------------------------------------------------------------

def test_a_set_of_even_size_is_refused():
    groups, cost = _two_triangles()

    def even(members, values):
        out = np.zeros((1, 6), dtype=bool)
        out[0, :2] = True
        return out

    with pytest.raises(MlsynthConfigError, match="odd"):
        solve_cover(_mem(groups), cost, 6, separator=even)


@pytest.mark.parametrize("bad", [lambda m, v: np.zeros((1, 5), dtype=bool), lambda m, v: np.zeros(6, dtype=bool),
                                 lambda m, v: np.ones((1, 6)), lambda m, v: "sets"])
def test_a_separator_must_return_boolean_rows_over_the_units(bad):
    groups, cost = _two_triangles()
    with pytest.raises(MlsynthConfigError, match="separator"):
        solve_cover(_mem(groups), cost, 6, separator=bad)


def test_a_cut_the_point_already_meets_is_not_added():
    groups, cost = _two_triangles()

    def met(members, values):
        out = np.zeros((1, 6), dtype=bool)
        out[0, 0] = True                                                # one unit: its row already says this
        return out

    result = solve_cover(_mem(groups), cost, 6, separator=met)
    assert result.cuts_added == 0 and result.objective == 12.0


def test_the_separator_is_asked_at_the_root_alone():
    """Cut rounds belong to the root. The rows they keep are part of the one program the tree runs on, and a round
    at a deeper node would drop rows and rebuild that program in the middle of the search."""
    groups, cost = _program(6, 10, 3, 60, level=100.0)
    calls = []

    def nothing(members, values):
        calls.append(int(members.shape[0]))
        return np.zeros((0, 10), dtype=bool)

    result = solve_cover(_mem(groups), cost, 10, separator=nothing)
    assert result.max_depth >= 2 and result.nodes > 3                   # nodes under the root branch too
    assert len(calls) == 1 and result.cuts_added == 0
    _check(result, groups, cost, 10)


def test_the_separator_sees_the_support_and_its_values():
    groups, cost = _two_triangles()
    seen = []

    def watch(members, values):
        seen.append((members.copy(), values.copy()))
        return np.zeros((0, 6), dtype=bool)

    solve_cover(_mem(groups), cost, 6, separator=watch)
    members, values = seen[0]
    assert members.dtype == np.int64 and members.shape == (6, 2) and values == pytest.approx([0.5] * 6)
    assert sorted(map(tuple, members.tolist())) == [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]


def test_no_cut_rounds_means_the_separator_is_never_called():
    groups, cost = _two_triangles()
    result = solve_cover(_mem(groups), cost, 6, separator=lambda m, v: 1 / 0, cut_rounds=0)
    assert result.objective == 12.0 and result.cuts_added == 0


def test_the_cut_rounds_stop_at_their_limit():
    groups, cost = _program(19, 14, 2, 80)
    calls = []

    def count(members, values):
        calls.append(1)
        return _separator(14)(members, values)

    solve_cover(_mem(groups), cost, 14, separator=count, cut_rounds=1)
    assert len(calls) <= 1


# --- failures -------------------------------------------------------------------------------------------------------

def test_arguments_of_the_wrong_kind_raise_config_errors():
    mem, cost = _mem([(0, 1), (0,), (1,)]), [1.0, 1.0, 1.0]
    bad = [
        dict(members=[[0.5, 1.0]], cost=[1.0], units=2),
        dict(members=np.zeros(3, dtype=np.int64), cost=cost, units=2),
        dict(members=mem, cost=cost, units=0),
        dict(members=mem, cost=cost, units=2.0),
        dict(members=mem, cost=cost, units=True),
        dict(members=mem, cost=[1.0, 1.0], units=2),
        dict(members=mem, cost="abc", units=2),
        dict(members=mem, cost=cost, units=2, min_columns=-1),
        dict(members=mem, cost=cost, units=2, min_columns=1.5),
        dict(members=mem, cost=cost, units=2, min_columns=True),
        dict(members=mem, cost=cost, units=2, rows=np.ones((1, 3))),
        dict(members=mem, cost=cost, units=2, rows=(np.ones((1, 3)), [0.0])),
        dict(members=mem, cost=cost, units=2, rows=(np.ones((1, 2)), [0.0], [1.0])),
        dict(members=mem, cost=cost, units=2, rows=(np.ones((1, 3)), [0.0, 0.0], [1.0])),
        dict(members=mem, cost=cost, units=2, rows=(np.ones((2, 2, 3)), [0.0], [1.0])),
        dict(members=mem, cost=cost, units=2, rows=("abc", [0.0], [1.0])),
        dict(members=mem, cost=cost, units=2, row_tol="tight"),
        dict(members=mem, cost=cost, units=2, rel_gap=None),
        dict(members=mem, cost=cost, units=2, abs_gap=True),
        dict(members=mem, cost=cost, units=2, separator=3),
        dict(members=mem, cost=cost, units=2, cut_rounds=-1),
        dict(members=mem, cost=cost, units=2, cut_rounds=1.0),
        dict(members=mem, cost=cost, units=2, node_limit=0),
        dict(members=mem, cost=cost, units=2, node_limit=2.5),
        dict(members=mem, cost=cost, units=2, verbose=1),
        dict(members=mem, cost=cost, units=2, name=7),
    ]
    for kw in bad:
        with pytest.raises(MlsynthConfigError):
            solve_cover(**kw)


def test_bad_numbers_raise_data_errors():
    mem, cost = _mem([(0, 1), (0,), (1,)]), [1.0, 1.0, 1.0]
    bad = [
        dict(members=mem, cost=[1.0, np.nan, 1.0], units=2),
        dict(members=mem, cost=[1.0, np.inf, 1.0], units=2),
        dict(members=_mem([(0, 2), (0,), (1,)]), cost=cost, units=2),          # a unit that does not exist
        dict(members=_mem([(0, 0), (0,), (1,)]), cost=cost, units=2),          # a unit listed twice
        dict(members=mem, cost=cost, units=2, rows=(np.array([[1.0, np.nan, 0.0]]), [0.0], [1.0])),
        dict(members=mem, cost=cost, units=2, rows=(np.ones((1, 3)), [2.0], [1.0])),
        dict(members=mem, cost=cost, units=2, rows=(np.ones((1, 3)), [np.nan], [1.0])),
        dict(members=mem, cost=cost, units=2, rows=(np.ones((1, 3)), [-INF], [INF])),
        dict(members=mem, cost=cost, units=2, row_tol=-1e-9),
        dict(members=mem, cost=cost, units=2, row_tol=INF),
        dict(members=mem, cost=cost, units=2, rel_gap=1.0),
        dict(members=mem, cost=cost, units=2, rel_gap=-0.1),
        dict(members=mem, cost=cost, units=2, rel_gap=np.nan),
        dict(members=mem, cost=cost, units=2, abs_gap=-1.0),
        dict(members=mem, cost=cost, units=2, abs_gap=INF),
    ]
    for kw in bad:
        with pytest.raises(MlsynthDataError):
            solve_cover(**kw)


def test_a_refused_call_reports_what_was_wrong():
    mem = _mem([(0, 1)])
    with pytest.raises(MlsynthConfigError, match="node_limit"):
        solve_cover(mem, [1.0], 2, node_limit=0)
    with pytest.raises(MlsynthDataError, match="rel_gap"):
        solve_cover(mem, [1.0], 2, rel_gap=2.0)
    with pytest.raises(MlsynthConfigError, match="rows"):
        solve_cover(mem, [1.0], 2, rows=[1.0])


# --- the log --------------------------------------------------------------------------------------------------------

def _node_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and " depth " in r.getMessage()]


def _field(line, key):
    return line.split(f" {key} ", 1)[1].split()[0]


def test_nothing_is_logged_by_default(caplog, capsys):
    caplog.set_level(1)                                                 # every level, were any emitted
    groups, cost = _two_triangles()
    solve_cover(_mem(groups), cost, 6, separator=_separator(6))
    solve_cover(_mem(groups), cost, 6)
    assert [r for r in caplog.records if r.name.startswith("mlsynth")] == []
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_verbose_logs_one_line_a_node(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, cost = _two_triangles()
    result = solve_cover(_mem(groups), cost, 6, verbose=True, name="triangles")
    lines = _node_lines(caplog)
    assert len(lines) == result.nodes
    assert all(line.startswith("triangles node ") for line in lines)
    assert [int(_field(line, "node")) for line in lines] == list(range(1, result.nodes + 1))
    for key in ("depth", "lp", "bound", "incumbent", "gap", "pivots", "open", "t"):
        assert all(f" {key} " in line for line in lines), key
    assert sum(int(_field(line, "pivots")) for line in lines) == result.lp_iterations
    assert "-> branch pair 0 1" in lines[0] and float(_field(lines[0], "bound")) == pytest.approx(3.0)
    assert _field(lines[0], "incumbent") == "none"
    closes = {line.split(" -> ", 1)[1].split()[0] for line in lines}
    assert closes <= {"branch", "integral", "bound", "cutoff", "infeasible", "fixed", "point"} and "integral" in closes
    assert float(_field(lines[-1], "incumbent")) == 12.0
    assert all(r.levelno == logging.INFO for r in caplog.records if r.name == LOGGER)
    done = [r.getMessage() for r in caplog.records if r.name == LOGGER and " done " in r.getMessage()]
    assert len(done) == 1 and "status optimal" in done[0] and f"nodes {result.nodes}" in done[0]


def test_verbose_names_every_way_a_node_ends(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=LOGGER)

    def ends(*args, **kw):
        caplog.clear()
        result = solve_cover(*args, verbose=True, **kw)
        lines = _node_lines(caplog)
        assert len(lines) == result.nodes
        return [line.split(" -> ", 1)[1].split(" open ")[0] for line in lines]

    groups, cost = _program(37, 9, 3, 40)
    named = ends(_mem(groups), cost, 9)
    assert named[0].startswith("branch pair ") and {"integral", "cutoff", "bound"} <= set(named)
    mixed = ends(_mem([(0, 1), (0, 1)]), [0.0, 10.0], 2, rows=(np.array([[1.0, 0.0]]), [-INF], [0.5]))
    assert mixed == ["branch column 0", "infeasible", "integral"]
    refused = ends(_mem([(0, 1), (0,), (1,)]), [1.0, 5.0, 5.0], 2,
                   rows=(np.array([[1.0, 0.0, 0.0]]), [-INF], [1.0 - 2.5e-9]))
    assert refused[:2] == ["branch column 0", "point"] and refused[-1] == "integral"

    class Stopped(CoverLP):
        def solve(self, **kw):
            return super().solve(max_iterations=0)

    monkeypatch.setattr(cb, "CoverLP", Stopped)
    monkeypatch.setattr(cb, "_ray_proves", lambda *a: False)
    stopped = ends(_mem([(0, 1), (0,), (1,), (0, 1)]), [4.0, 1.0, 1.0, 3.0], 2)
    assert stopped[:2] == ["branch column 0", "integral"] and "point" in stopped and "bound" in stopped
    status = [line.split(" lp ", 1)[1].split()[0] for line in _node_lines(caplog)]
    assert status[0] == "iteration_limit" and set(status) == {"iteration_limit", "optimal"}


def test_verbose_reports_the_cut_rounds_and_each_new_cover(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, cost = _two_triangles()
    result = solve_cover(_mem(groups), cost, 6, separator=_separator(6), verbose=True)
    msgs = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    cuts = [m for m in msgs if " cuts round " in m]
    assert len(cuts) >= 1 and "added 2" in cuts[0] and float(_field(cuts[0], "bound")) == pytest.approx(12.0)
    assert sum(" cuts kept 1 of 2 " in m for m in msgs) == 1
    found = [m for m in msgs if " cover " in m and " cost 12" in m]
    assert len(found) == 1


def test_the_node_lines_arrive_while_the_search_runs(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, cost = _two_triangles()
    seen = []
    real = CoverLP.solve

    def solve(self, **kw):
        seen.append(len(_node_lines(caplog)))
        return real(self, **kw)

    monkeypatch.setattr(CoverLP, "solve", solve)
    result = solve_cover(_mem(groups), cost, 6, verbose=True)
    assert seen == list(range(result.nodes))                            # node k's LP starts with k - 1 lines written


def test_verbose_changes_no_number(caplog):
    groups, cost = _program(20, 12, 3, 100)
    quiet = solve_cover(_mem(groups), cost, 12)
    caplog.set_level(logging.INFO, logger=LOGGER)
    loud = solve_cover(_mem(groups), cost, 12, verbose=True)
    assert quiet.columns.tolist() == loud.columns.tolist() and quiet.objective == loud.objective
    assert (quiet.nodes, quiet.lp_iterations, quiet.dual_bound, quiet.columns_fixed, quiet.max_depth) == (
        loud.nodes, loud.lp_iterations, loud.dual_bound, loud.columns_fixed, loud.max_depth)


def test_verbose_attaches_a_handler_when_none_is_configured():
    logger = logging.getLogger(LOGGER)
    root = logging.getLogger()
    saved = (logger.handlers[:], logger.level, logger.propagate, root.handlers[:])
    try:
        logger.handlers, root.handlers = [], []
        logger.setLevel(logging.NOTSET)
        solve_cover(_mem([(0, 1)]), [1.0], 2, verbose=True)
        assert len(logger.handlers) == 1 and isinstance(logger.handlers[0], logging.StreamHandler)
        assert logger.level == logging.INFO
        solve_cover(_mem([(0, 1)]), [1.0], 2, verbose=True)
        assert len(logger.handlers) == 1                                # one handler, however many solves
    finally:
        logger.handlers, root.handlers = saved[0], saved[3]
        logger.setLevel(saved[1])
        logger.propagate = saved[2]


# --- no BLAS --------------------------------------------------------------------------------------------------------

def test_the_module_calls_no_blas_or_lapack_routine():
    """A decision the tree rests on is summed in a fixed order by compiled loops, so the tree is the same on every
    machine. ``@``, ``np.dot`` and ``np.linalg`` hand a sum to whichever BLAS kernel the machine has."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(cb))
    uses = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("dot", "linalg", "matmul", "einsum", "inner", "vdot",
                                                              "tensordot"):
            uses.append(node.lineno)
    assert uses == []


# --- the program as a whole -----------------------------------------------------------------------------------------

@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 9), width=st.integers(1, 4), extra=st.integers(0, 30),
       feasible=st.booleans(), level=st.sampled_from([0.0, -5.0, 1e6, 1e12]), min_columns=st.integers(0, 4),
       nrows=st.integers(0, 2), cuts=st.booleans(), ties=st.booleans(), empties=st.integers(0, 2))
def test_property_the_search_ends_at_the_brute_force_optimum(seed, n, width, extra, feasible, level, min_columns,
                                                             nrows, cuts, ties, empties):
    rng = np.random.default_rng(seed)
    groups, cost = _program(seed, n, width, extra, level=level)
    groups += [()] * empties                                            # columns with no unit: a cover may take any
    cost = np.concatenate([cost, level + 10.0 * rng.random(empties) - 3.0])
    if ties:
        cost = level + np.round(cost - level)                           # many equal costs
    if not feasible and n > 1:
        groups = [g for g in groups if 0 not in g or len(g) > 1]       # unit 0 may be left with no way to be covered
        cost = cost[:len(groups)]
    if not groups:
        groups, cost = [(0,)], np.array([level])
    rows = None
    if nrows:
        coef = np.round(rng.normal(size=(nrows, len(groups))), 1)
        act = coef @ (rng.random(len(groups)) < 0.3)
        lower = np.where(rng.random(nrows) < 0.5, -INF, act - rng.random(nrows))
        upper = np.where(np.isinf(lower) | (rng.random(nrows) < 0.5), act + rng.random(nrows), INF)
        rows = (coef, lower, upper)
    kw = dict(min_columns=min_columns, rows=rows)
    result = solve_cover(_mem(groups, width), cost, n, separator=_separator(n) if cuts else None, **kw)
    best = _check(result, groups, cost, n, **kw)
    if best is not None:
        assert result.objective - result.dual_bound <= 1e-9 * max(abs(result.objective),
                                                                  float(np.max(np.abs(cost)))) + 1e-250


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(4, 10), extra=st.integers(5, 40), limit=st.integers(1, 12),
       gap=st.sampled_from([0.0, 0.01, 0.3]))
def test_property_the_dual_bound_holds_wherever_the_search_stops(seed, n, extra, limit, gap):
    groups, cost = _program(seed, n, 3, extra, level=10.0)
    best, _ = _brute(groups, cost, n)
    result = solve_cover(_mem(groups, 3), cost, n, node_limit=limit, rel_gap=gap)
    assert result.status in ("optimal", "node_limit")
    assert Fraction(result.dual_bound) <= best
    if result.columns is not None:
        assert result.objective >= float(best)                          # each the exact sum, rounded once
    if result.status == "optimal":
        assert result.objective - result.dual_bound <= max(gap, 1e-9) * max(
            abs(result.objective), float(np.max(np.abs(cost)))) * (1.0 + 1e-9)


def test_a_matching_program_with_a_budget_row_at_a_large_cost_level():
    """Pairs over 12 units whose costs share a level and differ in the units place, under a budget row. A tolerance
    relative to the costs' size would call covers a unit apart equal from a level of 1e9 on; the bound's own
    rounding allowance is what a node is closed on, and the optimum is the exact one at each level."""
    rng = np.random.default_rng(21)
    groups = _pairs(12)
    steps = rng.integers(0, 50, size=len(groups)).astype(float)
    spend = rng.integers(1, 20, size=len(groups)).astype(float)
    for level in (0.0, 1e9, 1e12):
        cost = level + steps
        free = solve_cover(_mem(groups), cost, 12)
        rows = (spend[None, :], [-INF], [float(spend[free.columns].sum()) - 1.0])
        result = solve_cover(_mem(groups), cost, 12, rows=rows, separator=_separator(12))
        best, argbest = _brute(groups, cost, 12, rows=rows)
        assert Fraction(result.objective) == best and tuple(result.columns.tolist()) in argbest
        # the costs are whole numbers, so a bound within one of the objective proves the optimum
        assert Fraction(result.dual_bound) <= best and result.objective - result.dual_bound < 1.0


# --- large programs -------------------------------------------------------------------------------------------------

def _dense(seed, n, extra, width=3, level=0.0):
    """A program with well over four columns a unit, which the solver takes in rounds."""
    groups, cost = _program(seed, n, width, extra, level=level)
    assert len(groups) > 2 * cb.START_COLUMNS * n
    return groups, cost


def _planar(seed=15):
    """Pairs of 14 points in the plane, each costing its distance: with the exact odd-set cuts seed 15 takes seven
    rounds, two columns outside the first 28 join by their reduced cost, and one cut goes slack."""
    at = np.random.default_rng(seed).random((14, 2))
    groups = _pairs(14)
    return groups, np.array([math.hypot(*(at[a] - at[b])) for a, b in groups])


def _odd_cuts(members, values):
    return odd_cut_sets(members, values, 14)


def _round_lines(caplog):
    """(columns, of, cap) of each round's line."""
    out = []
    for rec in caplog.records:
        line = rec.getMessage()
        if " cap " in line and " round " in line:
            words = line.split()
            out.append((int(_field(line, "columns")), int(words[words.index("of") + 1]), float(_field(line, "cap"))))
    return out


def test_a_large_program_solves_to_the_cheapest_cover_in_rounds(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    seen = 0
    for seed in range(12):
        groups, cost = _dense(seed, 9, 90)
        caplog.clear()
        result = solve_cover(_mem(groups), cost, 9, verbose=True)
        _check(result, groups, cost, 9)
        rounds = _round_lines(caplog)
        seen += len(rounds)
        for r, (columns, of, cap) in enumerate(rounds):
            assert of == len(groups)
            assert columns <= cb.START_COLUMNS * 9 * 2 ** r or cap == INF      # at most m, and m doubles
        assert all(cap > float(result.objective) or r + 1 < len(rounds) for r, (_, _, cap) in enumerate(rounds))
        assert all(cap <= result.objective + 1e-9 for _, _, cap in rounds[:-1])   # a failed round proves its cap
    assert seen >= 6


def test_a_round_that_finds_nothing_doubles_its_columns_and_the_last_takes_them_all(caplog):
    """Every column of small reduced cost holds unit 0 with one other unit; a cover needs three columns that do not,
    all dear, so no round but the one over every column holds a cover."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    n = 5
    rng = np.random.default_rng(3)
    groups, cost = [], []
    for _ in range(12):
        groups += [(0, 1), (1, 2), (0, 2), (3, 4)]
        cost += (rng.random(4)).tolist()
    groups += [(0,), (1,), (2,)]
    cost += [500.0, 501.0, 502.0]
    result = solve_cover(_mem(groups, 2), np.array(cost), n, verbose=True)
    _check(result, groups, np.array(cost), n)
    rounds = _round_lines(caplog)
    assert [c[2] == INF for c in rounds] == [False] * (len(rounds) - 1) + [True] and len(rounds) >= 2
    assert rounds[-1][0] == len(groups)


@pytest.mark.parametrize("seed", [10, 15, 17, 40, 46])
def test_the_cuts_found_on_few_columns_price_every_column(monkeypatch, seed):
    """After the root's cuts no column of the whole program has a reduced cost certainly negative, the bound is the
    one the cuts give over every column, and each kept row is its set's parity row."""
    groups, cost = _planar(seed)
    search = _search(monkeypatch, groups, cost, 14, separator=_odd_cuts)
    separator, search.separator = search.separator, None
    assert search._evaluate(0, -INF, -INF, -INF) is not None
    uncut = search.root[0]
    search.separator = separator
    assert search._sift()
    safe, hi, dlo, dhi = search.root
    assert np.all(dhi >= 0.0) and safe > uncut and safe <= hi
    assert search.srows.shape == (search.sets.shape[0], len(groups)) and search.cuts_kept == search.sets.shape[0]
    for row, odd in zip(search.srows, search.sets):
        assert [bool(v) for v in row] == [sum(bool(odd[u]) for u in g) % 2 == 1 for g in groups]
    whole = CoverLP(14, 1.0, 2)
    whole.add_columns(_mem(groups), search.cs)
    whole.add_rows(search.srows, search.slo, search.sup)
    assert whole.solve().bound == pytest.approx(hi, rel=1e-9)
    best = _best(groups, search.cs, 14)
    assert Fraction(safe) <= best


def test_a_cut_point_that_is_the_cheapest_cover_ends_a_large_program_at_the_root():
    """Two triangles with every edge five times: the cuts leave the cheapest cover as the point."""
    base, first = _two_triangles()
    groups = base * 5
    cost = np.concatenate([first + 0.5 * i for i in range(5)])
    result = solve_cover(_mem(groups), cost, 6, separator=_separator(6))
    _check(result, groups, cost, 6)
    assert result.nodes == 1 and result.cuts_added >= 2 and result.dual_bound == pytest.approx(12.0)


def test_a_large_program_whose_relaxation_is_a_cover_ends_at_the_root():
    groups = _pairs(6) * 3
    cost = np.array([1.0 if (i, j) in ((0, 1), (2, 3), (4, 5)) else 9.0 for i, j in groups])
    result = solve_cover(_mem(groups), cost, 6)
    assert result.nodes == 1 and result.objective == 3.0
    _check(result, groups, cost, 6)


def test_a_large_program_no_cover_fits_is_infeasible_with_and_without_cuts():
    """Pairs over an odd number of units: the relaxation has a point and no cover exists. A cut on all the units
    empties it, on the few columns and then on all of them, and one node proves the whole program."""
    groups = _pairs(7) * 2
    cost = np.arange(len(groups), dtype=float)
    result = solve_cover(_mem(groups), cost, 7)
    assert result.status == "infeasible" and result.dual_bound == INF
    cut = solve_cover(_mem(groups), cost, 7, separator=lambda m, v: np.ones((1, 7), dtype=bool))
    assert cut.status == "infeasible" and cut.dual_bound == INF and cut.columns is None and cut.nodes == 2


def test_few_columns_with_no_point_under_the_cuts_send_the_rounds_to_every_column(caplog):
    """Seven units: the cheap columns are pairs, which cannot cover an odd number of units once it is cut on, and the
    singles, dear, can."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups = _pairs(7) * 2 + [(i,) for i in range(7)]
    cost = np.concatenate([1.0 + 0.01 * np.arange(42), 100.0 + np.arange(7)])
    result = solve_cover(_mem(groups, 2), cost, 7, separator=lambda m, v: np.ones((1, 7), dtype=bool), verbose=True)
    _check(result, groups, cost, 7)
    lines = [r.getMessage() for r in caplog.records if " joining " in r.getMessage()]
    assert "lp infeasible" in lines[0] and int(_field(lines[0], "joining")) == len(groups) - cb.START_COLUMNS * 7
    assert int(_field(lines[-1], "joining")) == 0 and "lp optimal" in lines[-1]


def test_a_large_program_whose_root_is_not_solved_is_searched_whole(monkeypatch):
    groups, cost = _dense(4, 7, 60)
    real, calls = CoverLP.solve, []

    def solve(self, **kw):
        calls.append(1)
        return dataclasses.replace(real(self, **kw), status="iteration_limit") if len(calls) == 1 else real(self, **kw)

    monkeypatch.setattr(CoverLP, "solve", solve)
    result = solve_cover(_mem(groups), cost, 7)
    _check(result, groups, cost, 7)
    assert result.variable_branches >= 1


def test_the_columns_left_out_of_the_last_round_are_counted_as_fixed():
    counts = []
    for seed in range(8):
        groups, cost = _dense(seed, 9, 90)
        result = solve_cover(_mem(groups), cost, 9)
        counts.append(result.columns_fixed)
        assert 0 <= result.columns_fixed <= len(groups)
    assert max(counts) >= 50


def test_a_round_counts_its_nodes_in_the_programs_total(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    for seed in range(8):
        groups, cost = _dense(seed, 9, 90)
        caplog.clear()
        result = solve_cover(_mem(groups), cost, 9, verbose=True)
        lines = [r.getMessage() for r in caplog.records if " depth " in r.getMessage() and " lp " in r.getMessage()]
        assert result.nodes == len(lines) and 1 <= result.incumbent_node <= result.nodes
        assert result.max_depth == max(int(_field(line, "depth")) for line in lines)
        named = lines[result.incumbent_node - 1]                        # that node is where a cover was found
        assert "-> integral" in named or "-> point" in named


@pytest.mark.parametrize("limit", [1, 2, 3, 5])
def test_a_node_limit_stops_a_large_program_at_a_valid_bound(limit):
    stopped = 0
    for seed in range(10):
        groups, cost = _dense(seed, 9, 90, level=10.0)
        best = _best(groups, cost, 9)
        result = solve_cover(_mem(groups), cost, 9, node_limit=limit)
        assert result.nodes <= limit
        assert -INF < result.dual_bound and Fraction(result.dual_bound) <= best
        if result.status == "node_limit":
            stopped += 1
            assert result.open_nodes >= 1
        else:
            _check(result, groups, cost, 9)
    assert stopped >= 1 or limit == 5


def test_a_second_rounds_bound_starts_from_the_roots_value():
    """The first round proves a bound above the root's. The columns the second leaves out are priced from the root's
    value: priced from the raised one, the bound at the node limit is 25.02 and the cheapest cover costs 22.32."""
    groups, cost = _program(9, 4, 3, 34, level=10.0)
    result = solve_cover(_mem(groups, 3), cost, 4, node_limit=7)
    assert Fraction(result.dual_bound) <= _best(groups, cost, 4)


def test_a_first_round_with_no_column_priced_above_zero_is_widened():
    """Every cost is zero, so no reduced cost ranks the columns, and the first round takes them all."""
    groups, _ = _dense(2, 7, 60)
    result = solve_cover(_mem(groups), np.zeros(len(groups)), 7, min_columns=5)
    assert result.status == "optimal" and result.objective == 0.0 and len(result.columns) >= 5


def test_the_cut_rounds_limit_holds_across_the_columns_that_join():
    groups, cost = _planar()
    asked = []

    def count(members, values):
        asked.append(1)
        return _odd_cuts(members, values)

    free = solve_cover(_mem(groups), cost, 14, separator=count)
    assert len(asked) == 7 and free.cuts_added == 7
    for limit in (1, 3):
        asked.clear()
        held = solve_cover(_mem(groups), cost, 14, separator=count, cut_rounds=limit)
        assert len(asked) == limit and held.objective == free.objective
    _check(free, groups, cost, 14)


def test_only_the_columns_the_multipliers_price_below_zero_join(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, cost = _planar()
    added, real = [], CoverLP.add_columns

    def add_columns(self, members, *args, **kw):
        added.append(len(members))
        return real(self, members, *args, **kw)

    monkeypatch.setattr(CoverLP, "add_columns", add_columns)
    result = solve_cover(_mem(groups), cost, 14, separator=_odd_cuts, verbose=True)
    assert added == [91, 28, 2] and result.nodes == 1 and result.cuts_kept == 6
    lines = [r.getMessage() for r in caplog.records if " joining " in r.getMessage()]
    assert [(int(_field(line, "columns")), int(_field(line, "joining"))) for line in lines] == [(28, 2), (30, 0)]


def test_the_rounds_of_cuts_stop_when_a_solve_does_not_move(monkeypatch):
    """A separator that names the same set at a point the solve leaves where it was would be asked for ever."""
    groups, cost = _two_triangles()
    asked, real = [], CoverLP.solve

    def solve(self, **kw):
        res = real(self, **kw)
        return res if len(asked) == 0 else dataclasses.replace(res, x=still[0], iterations=0)

    def separate(members, values):
        asked.append(1)
        assert len(asked) < 5
        return _separator(6)(members, values)

    lp = CoverLP(6, 1.0, 2)
    lp.add_columns(_mem(groups), cost)
    still = [lp.solve().x]
    search = _search(monkeypatch, groups, cost, 6, separator=separate)
    monkeypatch.setattr(CoverLP, "solve", solve)
    search._cut(search._solve(False))
    assert len(asked) == 1


def test_the_slack_cut_rows_are_deleted_when_the_bound_rises_and_their_sets_with_them(monkeypatch):
    groups, cost = _planar(17)
    deleted, real = [], CoverLP.delete_rows

    def delete_rows(self, rows):
        deleted.append(len(rows))
        return real(self, rows)

    monkeypatch.setattr(CoverLP, "delete_rows", delete_rows)
    search = _search(monkeypatch, groups, cost, 14, separator=_odd_cuts)
    res = search._cut(search._solve(False))
    assert res.status == "optimal" and search.cuts_added - sum(deleted) == search.cuts_kept == len(search.sets)
    assert sum(deleted) >= 1 and res.mu.size == search.srows.shape[0] == search.slo.size == search.sup.size
    assert not np.any(np.asarray(search.lp.basis()[2])[15:] == 2)
    for row, odd in zip(search.srows, search.sets):
        assert [bool(v) for v in row] == [bool(odd[a]) != bool(odd[b]) for a, b in groups]


def test_verbose_reports_each_pricing_and_each_round(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups = _pairs(12) + [(i,) for i in range(12)]
    cost = np.concatenate([10.0 * np.random.default_rng(1).random(66), np.full(12, 60.0)])
    rows = (np.ones((1, 78)) * np.arange(78) % 7, [-INF], [12.0])
    result = solve_cover(_mem(groups), cost, 12, rows=rows, separator=_separator(12), verbose=True, name="big")
    lines = [r.getMessage() for r in caplog.records]
    assert sum(" joining " in line for line in lines) >= 1 and len(_round_lines(caplog)) >= 1
    assert all(line.startswith("big ") for line in lines)
    caplog.clear()
    assert solve_cover(_mem(groups), cost, 12, rows=rows, separator=_separator(12)).objective == result.objective
    assert not caplog.records


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 6), width=st.integers(1, 4), extra=st.integers(10, 36),
       start=st.integers(1, 2), level=st.sampled_from([0.0, -5.0, 1e6, 1e12]), min_columns=st.integers(0, 5),
       nrows=st.integers(0, 2), cuts=st.booleans(), ties=st.booleans(), whole=st.booleans(),
       gap=st.sampled_from([0.0, 0.0, 0.05]), limit=st.sampled_from([None, None, 1, 4, 9]))
def test_property_the_rounds_end_at_the_brute_force_optimum(seed, n, width, extra, start, level, min_columns, nrows,
                                                            cuts, ties, whole, gap, limit):
    """Whatever the size of the first round, a program taken in rounds ends at the cheapest cover, within the gap,
    and at a node limit its bound still holds."""
    rng = np.random.default_rng(seed)
    groups, cost = _program(seed, n, width, extra, level=level)
    if ties:
        cost = level + np.round((cost - level) / 4.0)
    if not whole and n > 2:
        kept = [j for j, g in enumerate(groups) if len(g) > 1]         # perhaps no cover at all
        if kept:
            groups, cost = [groups[j] for j in kept], cost[kept]
    rows = None
    if nrows:
        coef = np.round(rng.normal(size=(nrows, len(groups))), 1)
        rows = (coef, np.full(nrows, -INF), coef @ (rng.random(len(groups)) < 2.0 / max(len(groups), 1)) + 0.5)
    kw = dict(min_columns=min_columns, rows=rows)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cb, "START_COLUMNS", start)
        result = solve_cover(_mem(groups, width), cost, n, separator=_separator(n) if cuts else None, rel_gap=gap,
                             node_limit=limit, **kw)
    best = _best(groups, cost, n, **kw)
    if result.status == "node_limit":
        assert limit is not None and result.nodes <= limit and result.open_nodes >= 1
        assert best is None or Fraction(result.dual_bound) <= best
        if result.columns is not None:
            assert _is_cover(tuple(result.columns.tolist()), groups, n) and Fraction(result.objective) >= \
                best - Fraction(1e-9) * abs(best)
    elif gap == 0.0:
        _check(result, groups, cost, n, **kw)
    elif best is None:
        assert result.status == "infeasible"
    else:
        size = max(abs(result.objective), float(np.max(np.abs(cost))))
        assert result.status == "optimal" and Fraction(result.dual_bound) <= best
        assert result.objective - float(best) <= gap * abs(result.objective) + 1e-9 * size
        assert result.objective - result.dual_bound <= gap * abs(result.objective) + 1e-9 * size


def test_the_separator_is_asked_only_before_the_first_node_closes(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    branched = 0
    for seed in range(37, 45):
        groups, cost = _program(seed, 9, 3, 25)
        caplog.clear()
        closed = []

        def separate(members, values):
            closed.append(len(_node_lines(caplog)))
            return _separator(9)(members, values)

        result = solve_cover(_mem(groups), cost, 9, separator=separate, verbose=True)
        assert set(closed) <= {0}
        branched += bool(closed) and result.nodes > 1
    assert branched >= 1


def test_a_capped_search_keeps_no_cover_at_its_cap_and_closes_nodes_with_it(monkeypatch):
    groups, cost = _dense(9, 9, 90)
    search = _search(monkeypatch, groups, cost, 9)
    every = np.arange(len(groups))
    free = search._part(every, INF, "free")
    assert free._tree() == ("optimal", 0) and free.nodes > 1
    at = search._part(every, free.inc, "at")
    assert at._tree() == ("infeasible", 0) and at.best is None and at._least() == pytest.approx(free.inc)
    above = search._part(every, free.inc * (1 + 1e-6), "above")
    assert above._tree() == ("optimal", 0) and above.inc == free.inc
    low = search._part(every, 1e-3 * free.inc, "low")
    assert low._tree() == ("infeasible", 0) and low.nodes == 1                 # the cap closes the root


def test_the_columns_a_round_leaves_out_are_in_the_fixed_count(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    for seed in (3, 4, 9, 10, 11):
        groups, cost = _dense(seed, 9, 90)
        caplog.clear()
        result = solve_cover(_mem(groups), cost, 9, verbose=True)
        assert result.columns_fixed >= len(groups) - _round_lines(caplog)[-1][0] > len(groups) // 2


def test_the_second_round_has_twice_the_columns(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, cost = _dense(9, 9, 90)
    solve_cover(_mem(groups), cost, 9, verbose=True)
    assert [columns for columns, _, _ in _round_lines(caplog)] == [18, 36]


def test_no_round_is_run_with_its_cap_at_the_roots_value(caplog):
    """Two triangles with every edge six times at one cost: 36 columns of reduced cost zero, more than the first
    round's 12, so the 13th least reduced cost is zero and would cap the round where no cover fits."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    base, first = _two_triangles()
    inner = [g for g in base if (g[0] < 3) == (g[1] < 3)]
    cross = [g for g in base if (g[0] < 3) != (g[1] < 3)]
    groups = inner * 6 + cross
    cost = np.array([1.0] * (6 * len(inner)) + [10.0] * len(cross))
    result = solve_cover(_mem(groups), cost, 6, verbose=True)
    _check(result, groups, cost, 6)
    rounds = _round_lines(caplog)
    assert len(rounds) == 1 and rounds[0][0] >= 36


def test_a_known_cover_caps_the_round(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    groups, cost = _dense(9, 9, 90)
    known = solve_cover(_mem(groups), cost, 9)
    search = _search(monkeypatch, groups, cost, 9)
    search.verbose = True
    search.inc, search.best = float(search.cs[known.columns].sum()), known.columns
    assert search._rounds() == ("optimal", 0)
    assert np.array_equal(search.best, known.columns)
    rounds = _round_lines(caplog)
    assert rounds and rounds[-1][0] < len(groups) and rounds[-1][2] == pytest.approx(known.objective)


def test_a_cover_is_taken_only_below_the_cap(monkeypatch):
    """A node's bound can sit under the cap by its rounding while the cover at its point costs the cap."""
    groups, cost = _dense(9, 9, 90)
    search = _search(monkeypatch, groups, cost, 9)
    every = np.arange(len(groups))
    free = search._part(every, INF, "free")
    free._tree()
    for cap, taken in ((free.inc, False), (np.nextafter(free.inc, INF), True)):
        part = search._part(every, cap, "part")
        part._take(free.best, 1)
        assert (part.best is not None) == taken


# ---- costs spread over many decades --------------------------------------------------------------------------------

def _spread(seed, n, spread):
    """Every group of two to four of ``n`` markets at its cheapest split's squared gap of totals, about one market in
    five ``spread`` times the others' size; the costs are scaled as PANGEO scales them, the largest near 2^30."""
    rng = np.random.default_rng(seed)
    z = rng.normal(100.0, 20.0, n) * rng.choice([1.0, spread], n, p=[0.8, 0.2])
    groups = [g for k in (2, 3, 4) for g in itertools.combinations(range(n), k)]
    cost = np.array([min((z[list(g)].sum() - 2.0 * z[list(a)].sum()) ** 2
                         for k in range(1, len(g)) for a in itertools.combinations(g, k)) for g in groups])
    return groups, cost * 2.0 ** (30 - np.frexp(cost.max())[1])


def _odd_sets(n):
    """The separator PANGEO uses on groups of more than two."""
    from mlsynth.utils.pangeo_helpers.oddset import odd_sets
    word, shift = np.arange(n) >> 6, (np.arange(n) & 63).astype(np.uint64)
    return lambda members, values: ((odd_sets(members, n)[:, word] >> shift) & np.uint64(1)).astype(bool)


@pytest.mark.parametrize("seed, n", [(85, 7), (131, 7), (124, 9), (221, 9), (261, 9), (350, 9), (400, 9), (458, 9)])
def test_costs_over_six_decades_are_solved(seed, n):
    """Regression: with the largest cost near 1e9 the relaxation's reduced-cost tolerance is near 1e-4, and a cut's
    multiplier could end up past it on the wrong side of zero. The dual iteration gave the basis up as singular, and
    did it again from the slack basis, so the program was refused."""
    groups, cost = _spread(seed, n, 1e6)
    res = solve_cover(_mem(groups), cost, n, separator=_odd_sets(n))
    want = float(_cheapest(groups, cost, n))
    assert res.status == "optimal"
    assert res.dual_bound <= want <= res.objective * (1.0 + 1e-12)
    assert res.objective - want <= 1e-13 * cost.max()
