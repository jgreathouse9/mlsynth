"""Tests for the persistent cover simplex (``mlsynth.utils.solvers.cover_simplex``).

The engine keeps one basis across solves of a growing linear program

    min c'x   s.t.   each of n rows covered once,   sum_j count_j x_j >= k,   side rows,   lower <= x <= upper,

and re-solves by the primal simplex after columns are added and by the dual simplex after rows are added or bounds
change. HiGHS (through scipy) is the reference: every test that compares a value solves the same program afresh
with ``scipy.optimize.linprog``. The tests of the log assert both sides of CLAUDE.md invariant 10: nothing is
emitted by default, and one line an iteration appears with ``verbose`` on.
"""

from __future__ import annotations

import logging
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy.optimize import linprog

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from mlsynth.utils.solvers import cover_simplex as cs
from mlsynth.utils.solvers.cover_simplex import CoverLP

TOL = 1e-6
LOGGER = "mlsynth.utils.solvers.cover_simplex"


class Model:
    """A cover LP kept twice: in the engine, and as plain lists the reference is rebuilt from."""

    def __init__(self, n, k, width, **kw):
        self.n, self.k, self.width = int(n), float(k), int(width)
        self.lp = CoverLP(n, k, width, **kw)
        self.members, self.cost, self.lo, self.up, self.cnt = [], [], [], [], []
        self.rows = []                                       # [coefficients by column, lower, upper]

    def add(self, groups, cost, upper=None, count=None, side=None):
        groups = [tuple(g) for g in groups]
        mem = -np.ones((len(groups), self.width), dtype=np.int64)
        for r, g in enumerate(groups):
            mem[r, :len(g)] = g
        up = np.ones(len(groups)) if upper is None else np.broadcast_to(np.asarray(upper, float), (len(groups),))
        cn = np.ones(len(groups)) if count is None else np.asarray(count, float)
        sd = np.zeros((len(self.rows), len(groups))) if side is None else np.asarray(side, float)
        self.lp.add_columns(mem, cost, upper=upper, count=count, side=side)
        self.members += groups
        self.cost += [float(c) for c in cost]
        self.lo += [0.0] * len(groups)
        self.up += [float(u) for u in up]
        self.cnt += [float(c) for c in cn]
        for t, row in enumerate(self.rows):
            row[0] += [float(v) for v in sd[t]]
        return self

    def cut(self, coef, lower, upper):
        coef = np.atleast_2d(np.asarray(coef, float))
        lower, upper = np.atleast_1d(np.asarray(lower, float)), np.atleast_1d(np.asarray(upper, float))
        self.lp.add_rows(coef, lower, upper)
        for t in range(coef.shape[0]):
            self.rows.append([[float(v) for v in coef[t]], float(lower[t]), float(upper[t])])
        return self

    def bounds(self, cols, lower, upper):
        self.lp.set_bounds(cols, lower, upper)
        for j, a, b in zip(np.atleast_1d(cols), np.atleast_1d(lower), np.atleast_1d(upper)):
            self.lo[int(j)], self.up[int(j)] = float(a), float(b)
        return self

    def count(self, k):
        self.lp.set_count(k)
        self.k = float(k)
        return self

    def matrix(self):
        A = np.zeros((self.n, len(self.members)))
        for j, g in enumerate(self.members):
            A[list(g), j] = 1.0
        return A

    def reference(self):
        """The optimal value by HiGHS on the program built afresh, or None when it has no solution."""
        nc = len(self.members)
        if nc == 0:
            return None
        ub, rhs = [-np.asarray(self.cnt)], [-self.k]
        for coef, lower, upper in self.rows:
            if np.isfinite(upper):
                ub.append(np.asarray(coef)); rhs.append(upper)
            if np.isfinite(lower):
                ub.append(-np.asarray(coef)); rhs.append(-lower)
        res = linprog(self.cost, A_eq=self.matrix(), b_eq=np.ones(self.n), A_ub=np.array(ub), b_ub=rhs,
                      bounds=list(zip(self.lo, self.up)), method="highs")
        return float(res.fun) if res.status == 0 else None


def assert_optimal(model, res, tol=TOL):
    """The Karush-Kuhn-Tucker conditions of the program at the engine's answer, and the reference's value."""
    ref = model.reference()
    assert ref is not None and res.status == "optimal"
    x, A = res.x, model.matrix()
    cost, lo, up, cnt = map(np.asarray, (model.cost, model.lo, model.up, model.cnt))
    scale = 1.0 + np.abs(cost).max()
    assert np.all(x >= lo - tol) and np.all(x <= up + tol)                     # the boxes
    assert np.allclose(A @ x, 1.0, atol=tol)                                   # every row covered once
    assert cnt @ x >= model.k - tol                                            # the count row
    d = cost - A.T @ res.pi - cnt * res.sigma
    for t, (coef, lower, upper) in enumerate(model.rows):
        act = float(np.asarray(coef) @ x)
        assert lower - tol <= act <= upper + tol
        d = d - np.asarray(coef) * res.mu[t]
        if not np.isfinite(upper):
            assert res.mu[t] >= -tol * scale
        if not np.isfinite(lower):
            assert res.mu[t] <= tol * scale
        if lower + tol < act < upper - tol:
            assert abs(res.mu[t]) <= tol * scale                               # a slack row has no multiplier
    assert res.sigma >= -tol * scale
    if cnt @ x > model.k + tol:
        assert abs(res.sigma) <= tol * scale
    inside = (x > lo + tol) & (x < up - tol)
    assert np.all(np.abs(d[inside]) <= tol * scale)                            # complementary slackness
    assert np.all(d[(x <= lo + tol) & (up > lo)] >= -tol * scale)
    assert np.all(d[(x >= up - tol) & (up > lo)] <= tol * scale)
    assert res.objective == pytest.approx(float(cost @ x), abs=tol * scale)
    assert res.objective == pytest.approx(ref, abs=tol * scale)
    assert res.bound == pytest.approx(res.objective, abs=tol * scale)          # strong duality


def support_cut(x):
    """A row the point ``x`` violates by a half: the total over its support, lowered."""
    on = (x > 1e-9).astype(float)
    return on, -np.inf, float(on @ x) - 0.5


def _lines(caplog, kind):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and f" {kind} it " in r.getMessage()]


def groups_of(rng, n, width, count):
    count = min(count, sum(math.comb(n, size) for size in range(1, min(width, n) + 1)))   # as many as exist
    out = set()
    while len(out) < count:
        size = int(rng.integers(1, width + 1))
        out.add(tuple(sorted(rng.choice(n, size=min(size, n), replace=False).tolist())))
    return sorted(out)


def partition_of(rng, n, width):
    """Groups that cover every row once, so a program holding them has a point."""
    order, out, i = rng.permutation(n).tolist(), [], 0
    while i < n:
        size = int(rng.integers(1, width + 1))
        out.append(tuple(sorted(order[i:i + size])))
        i += size
    return out


def random_model(rng, n, width, extra, **kw):
    seed = partition_of(rng, n, width)
    more = [g for g in groups_of(rng, n, width, extra) if g not in set(seed)]
    k = int(rng.integers(0, len(seed) + 1))
    model = Model(n, k, width, **kw)
    return model, seed, more, k


# ---------------------------------------------------------------- smoke

def test_a_small_cover_lp_solves_to_the_reference():
    m = Model(4, 1, 2).add([(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], [3.0, 3.0, 1.0, 1.5, 2.0, 2.0])
    res = m.lp.solve()
    assert res.status == "optimal"
    assert res.objective == pytest.approx(2.5)
    assert np.allclose(res.x, [0, 0, 1, 1, 0, 0])
    assert_optimal(m, res)


def test_the_result_names_what_ran():
    m = Model(4, 1, 2).add([(0, 1), (2, 3), (0, 2), (1, 3)], [3.0, 3.0, 1.0, 1.5])
    res = m.lp.solve()
    assert res.iterations == res.primal_iterations + res.dual_iterations > 0
    assert res.pi.shape == (4,) and res.mu.shape == (0,) and isinstance(res.sigma, float)
    assert m.lp.n_columns == 4 and m.lp.n_rows == 5
    assert (res.method, res.cold, res.ray) == ("dual", True, None)         # the first solve: from the slack basis
    m.add([(0, 3), (1, 2)], [0.1, 0.1])
    after = m.lp.solve()
    assert (after.method, after.cold) == ("primal", False) and after.dual_iterations == 0
    m.cut([0, 0, 0, 0, 1, 1], -np.inf, 1.0)
    cut = m.lp.solve()
    assert (cut.method, cut.cold) == ("dual", False) and cut.primal_iterations == 0
    assert_optimal(m, cut)


# ---------------------------------------------------------------- unit: the two iterations

def test_columns_added_to_an_optimum_are_priced_in_by_the_primal_iteration():
    rng = np.random.default_rng(3)
    m, seed, more, _ = random_model(rng, 12, 4, 60)
    m.add(seed, rng.uniform(5, 9, len(seed)))
    first = m.lp.solve()
    assert_optimal(m, first)
    m.add(more, rng.uniform(0.5, 6, len(more)))
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.dual_iterations == 0 and res.primal_iterations > 0        # the old basis stayed primal feasible
    assert res.objective < first.objective


def test_columns_added_in_batches_reach_the_one_shot_optimum():
    rng = np.random.default_rng(5)
    seed = partition_of(rng, 14, 4)
    more = [g for g in groups_of(rng, 14, 4, 90) if g not in set(seed)]
    cost = rng.uniform(0.5, 6, len(more))
    seed_cost = rng.uniform(5, 9, len(seed))
    whole = Model(14, 2, 4).add(seed, seed_cost).add(more, cost)
    target = whole.lp.solve()
    step = Model(14, 2, 4).add(seed, seed_cost)
    for a in range(0, len(more), 17):
        step.add(more[a:a + 17], cost[a:a + 17])
        res = step.lp.solve()
        assert_optimal(step, res)
    assert res.objective == pytest.approx(target.objective, abs=TOL)


def test_a_violated_row_added_to_an_optimum_is_met_by_the_dual_iteration():
    m = Model(4, 1, 2).add([(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], [3.0, 3.0, 1.0, 1.5, 2.0, 2.0])
    first = m.lp.solve()
    m.cut([0, 0, 1, 1, 0, 0], -np.inf, 1.0)                                # the optimum uses both: now at most one
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.dual_iterations > 0 and res.primal_iterations == 0         # the basis stayed dual feasible
    assert res.objective > first.objective
    assert res.mu.shape == (1,) and res.mu[0] < 0


def test_a_row_the_optimum_already_meets_costs_no_iteration():
    m = Model(4, 1, 2).add([(0, 1), (2, 3), (0, 2), (1, 3)], [3.0, 3.0, 1.0, 1.5])
    first = m.lp.solve()
    m.cut([1, 1, 1, 1], 1.0, np.inf)
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.iterations == 0 and res.objective == pytest.approx(first.objective)


def test_bounds_changed_after_a_solve_are_resolved():
    rng = np.random.default_rng(7)
    m, seed, more, _ = random_model(rng, 10, 3, 40)
    m.add(seed, rng.uniform(5, 9, len(seed))).add(more, rng.uniform(0.5, 6, len(more)))
    first = m.lp.solve()
    used = int(np.argmax(first.x))
    m.bounds([used], [0.0], [0.0])                                         # a branch: the group is forbidden
    down = m.lp.solve()
    assert_optimal(m, down)
    assert down.objective >= first.objective - TOL and down.x[used] == 0.0
    assert (down.method, down.cold, down.primal_iterations) == ("dual", False, 0)    # reduced costs did not move
    idle = int(np.argmin(down.x + (np.arange(down.x.size) == used)))
    m.bounds([used, idle], [0.0, 1.0], [1.0, 1.0])                         # and another: a group is forced in
    up = m.lp.solve()
    assert (up.method, up.cold) == ("dual", False)
    if m.reference() is None:
        assert up.status == "infeasible"
    else:
        assert_optimal(m, up)
        assert up.x[idle] == pytest.approx(1.0)


def test_the_count_row_can_be_raised_between_solves():
    m = Model(6, 1, 3).add([(0, 1, 2), (3, 4, 5), (0, 1), (2, 3), (4, 5)], [1.0, 1.0, 2.0, 2.0, 2.0])
    assert m.lp.solve().objective == pytest.approx(2.0)
    m.count(3)
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.objective == pytest.approx(6.0) and res.sigma > 0
    assert (res.method, res.cold, res.primal_iterations) == ("dual", False, 0) and res.dual_iterations > 0


def test_a_count_multiplier_within_rounding_below_zero_is_returned_as_zero():
    """One unit and two columns that cover it: one counts once at cost 1, the other counts twice and is cheaper
    by less than the dual tolerance, and the count must reach 1.5. The solve stops at a half of each with the
    count row tight, where the row's multiplier is the cost difference: negative, and inside the tolerance. A
    negative multiplier on a row with no upper bound has no finite Lagrangian, so it is returned as zero and
    the bound stays a bound."""
    m = Model(1, 1.5, 1).add([(0,), (0,)], [1.0, 1.0 - 5e-8], count=[1.0, 2.0])
    res = m.lp.solve()
    assert res.status == "optimal" and np.allclose(res.x, [0.5, 0.5])
    assert m.lp._y[1] == pytest.approx(-5e-8, rel=1e-6)                    # the basis's own multiplier
    assert res.sigma == 0.0
    assert np.isfinite(res.bound) and res.bound <= m.reference() + 1e-12
    assert res.objective == pytest.approx(m.reference(), abs=1e-7)


def test_columns_can_carry_their_own_count_and_side_coefficients():
    m = Model(4, 2, 2).add([(0, 1), (2, 3)], [1.0, 1.0])
    m.cut([1.0, 0.0], -np.inf, 5.0)
    m.add([(0, 2), (1, 3), ()], [0.2, 0.2, 10.0], upper=[1.0, 1.0, 3.0], count=[1.0, 1.0, 1.0],
          side=[[2.0, 7.0, 0.0]])
    res = m.lp.solve()
    assert_optimal(m, res)
    m.count(3)                                                             # only the empty column can add a third
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.x[4] == pytest.approx(1.0)


def test_a_solve_with_nothing_changed_takes_no_iteration():
    rng = np.random.default_rng(11)
    m, seed, more, _ = random_model(rng, 9, 3, 30)
    m.add(seed + more, rng.uniform(1, 5, len(seed) + len(more)))
    first = m.lp.solve()
    again = m.lp.solve()
    assert again.iterations == 0 and again.status == "optimal"
    assert again.objective == first.objective and np.array_equal(again.x, first.x)


# ---------------------------------------------------------------- edge cases

def test_a_program_with_no_columns_has_no_point():
    res = CoverLP(3, 0, 2).solve()
    assert res.status == "infeasible" and res.bound == np.inf


def test_a_row_no_column_covers_has_no_point():
    m = Model(3, 0, 2).add([(0, 1)], [1.0])
    assert m.lp.solve().status == "infeasible" and m.reference() is None


def test_a_count_no_cover_reaches_has_no_point_and_adding_columns_restores_one():
    m = Model(4, 3, 2).add([(0, 1), (2, 3)], [1.0, 1.0])
    assert m.lp.solve().status == "infeasible"
    m.add([(0,), (1,)], [4.0, 4.0])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.objective == pytest.approx(9.0)


def test_one_column_covering_every_row():
    m = Model(3, 1, 3).add([(0, 1, 2)], [2.5])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.x[0] == pytest.approx(1.0)


def test_duplicate_groups_at_different_costs_use_the_cheaper():
    m = Model(2, 1, 2).add([(0, 1), (0, 1), (0, 1)], [3.0, 1.0, 2.0])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.objective == pytest.approx(1.0)


def test_equal_costs_everywhere_still_end_at_the_reference():
    rng = np.random.default_rng(13)                                        # every vertex ties: degenerate throughout
    m, seed, more, _ = random_model(rng, 12, 3, 80)
    m.add(seed + more, np.ones(len(seed) + len(more)))
    assert_optimal(m, m.lp.solve())


def test_negative_costs_and_fixed_columns():
    m = Model(4, 0, 2).add([(0, 1), (2, 3), (0, 2), (1, 3)], [-1.0, -2.0, -5.0, 1.0])
    m.bounds([2], [0.0], [0.0])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.objective == pytest.approx(-3.0)


def test_empty_changes_change_nothing():
    m = Model(4, 1, 2).add([(0, 1), (2, 3), (0, 2), (1, 3)], [3.0, 3.0, 1.0, 1.5])
    first = m.lp.solve()
    m.lp.add_columns(np.zeros((0, 2), dtype=np.int64), [])
    m.lp.add_rows(np.zeros((0, 4)), [], [])
    m.lp.set_bounds([], [], [])
    again = m.lp.solve()
    assert (m.lp.n_columns, m.lp.n_rows) == (4, 5)
    assert again.iterations == 0 and again.objective == first.objective


def test_one_upper_bound_is_shared_by_the_columns_it_comes_with():
    m = Model(2, 0, 1)
    m.lp.add_columns(np.array([[0], [1]]), [1.0, 2.0], upper=3.0)
    m.members, m.cost, m.lo, m.up, m.cnt = [(0,), (1,)], [1.0, 2.0], [0.0, 0.0], [3.0, 3.0], [1.0, 1.0]
    assert_optimal(m, m.lp.solve())


def test_a_cutoff_above_the_optimum_and_a_cutoff_on_a_primal_solve_end_at_the_optimum():
    rng = np.random.default_rng(53)
    m, seed, more, _ = random_model(rng, 10, 3, 40)
    m.add(seed, rng.uniform(5, 9, len(seed)))
    high = m.lp.solve(cutoff=1e9)                                          # never reached: the solve finishes
    assert_optimal(m, high)
    m.add(more, rng.uniform(0.5, 6, len(more)))
    res = m.lp.solve(cutoff=-1e9)                                          # a primal solve has no bound to compare
    assert res.method == "primal"
    assert_optimal(m, res)


def test_capacity_grows_past_the_first_allocation():
    rng = np.random.default_rng(17)
    seed = partition_of(rng, 8, 2)
    m = Model(8, 1, 2).add(seed, rng.uniform(5, 9, len(seed)))
    for _ in range(6):                                                     # past the initial column and row capacity
        more = groups_of(rng, 8, 2, 20)
        m.add(more, rng.uniform(0.5, 6, len(more)), side=np.zeros((len(m.rows), len(more))))
        m.cut(rng.integers(0, 2, len(m.members)).astype(float), 0.0, float(len(m.members)))
        assert_optimal(m, m.lp.solve())
    assert m.lp.n_columns > cs.FIRST_COLUMNS and len(m.rows) > cs.FIRST_ROWS


def test_refactorizations_do_not_change_the_answer(monkeypatch):
    rng = np.random.default_rng(19)
    seed = partition_of(rng, 16, 4)
    more = [g for g in groups_of(rng, 16, 4, 150) if g not in set(seed)]
    cost = np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))])
    plain = Model(16, 2, 4).add(seed + more, cost).lp.solve()
    monkeypatch.setattr(cs, "REFACTOR_EVERY", 3)
    m = Model(16, 2, 4).add(seed + more, cost)
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.refactorizations > plain.refactorizations
    assert res.objective == pytest.approx(plain.objective, abs=TOL)


# ---------------------------------------------------------------- the rules behind the constants

def _three_solves(rng_seed, n=14, width=4, extra=120, **kw):
    """A cold solve, a solve after columns are added and a solve after a row cuts the optimum off."""
    rng = np.random.default_rng(rng_seed)
    seed = partition_of(rng, n, width)
    more = [g for g in groups_of(rng, n, width, extra) if g not in set(seed)]
    m = Model(n, 2, width, **kw).add(seed, rng.uniform(5, 9, len(seed)))
    out = [m.lp.solve()]
    assert_optimal(m, out[-1])
    m.add(more, rng.uniform(0.5, 6, len(more)))
    out.append(m.lp.solve())
    assert_optimal(m, out[-1])
    m.cut(*support_cut(out[-1].x))
    out.append(m.lp.solve())
    if m.reference() is None:
        assert out[-1].status == "infeasible"
    else:
        assert_optimal(m, out[-1])
    return m, out


@pytest.mark.parametrize("size", [1, 2, 7])
def test_any_candidate_list_size_prices_to_the_same_optimum(monkeypatch, size):
    """The list is a subset of the columns that price out, so its size changes the path and not the end: an
    optimum is declared only by a pass over every column."""
    _, plain = _three_solves(59)
    monkeypatch.setattr(cs, "CANDIDATES", size)
    _, small = _three_solves(59)
    assert [r.objective for r in small] == pytest.approx([r.objective for r in plain], abs=TOL)
    monkeypatch.setattr(cs, "CANDIDATES", 4 * cs.FIRST_COLUMNS)            # and a list longer than the columns
    _, large = _three_solves(59)
    assert [r.objective for r in large] == pytest.approx([r.objective for r in plain], abs=TOL)


def test_blands_rule_and_the_perturbation_end_at_the_same_optimum(monkeypatch, caplog):
    """With the stall count at one, the primal iteration turns to Bland's rule at its first degenerate step and
    the dual perturbs its costs at its first step without a rise, then turns to Bland's rule too: the path
    changes, the optimum does not. The log's notes show each rule ran."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    _, plain = _three_solves(61)
    monkeypatch.setattr(cs, "STALL_AFTER", 1)
    _, stalled = _three_solves(61, verbose=True)
    assert [r.objective for r in stalled] == pytest.approx([r.objective for r in plain], abs=TOL)
    assert [r.iterations for r in stalled] != [r.iterations for r in plain]
    assert any(" bland" in line for line in _lines(caplog, "primal"))
    caplog.clear()
    rng = np.random.default_rng(74)                                        # equal costs: the dual ties throughout
    groups = partition_of(rng, 12, 3)
    groups += [g for g in groups_of(rng, 12, 3, 80) if g not in set(groups)]
    m = Model(12, 1, 3, verbose=True).add(groups, np.ones(len(groups)))
    res = m.lp.solve()
    assert_optimal(m, res)
    dual = _lines(caplog, "dual")
    assert any(" perturbed" in line for line in dual) and any(" bland" in line for line in dual)
    assert res.method == "dual" and res.dual_iterations == len(dual)


def _near_ties(seed, spread):
    """A cover LP whose costs sit within ``spread`` of one: closer together than the dual's perturbation when
    ``spread`` is zero or a few 1e-5."""
    rng = np.random.default_rng(seed)
    groups = partition_of(rng, 12, 3)
    groups += [g for g in groups_of(rng, 12, 3, 80) if g not in set(groups)]
    return groups, 1.0 + spread * rng.uniform(0, 1, len(groups))


@pytest.mark.parametrize("seed", [200, 207, 227])
def test_costs_closer_together_than_the_perturbation_end_at_the_true_optimum(monkeypatch, caplog, seed):
    """The perturbed program's optimum is not the program's when costs differ by less than the perturbation.
    The true costs come back at that basis and the primal iteration finishes: its steps are counted, and the
    value is the reference's to rounding, far inside the perturbation's size (1e-5)."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(cs, "STALL_AFTER", 1)
    groups, cost = _near_ties(seed, 2e-5)
    m = Model(12, 1, 3, verbose=True).add(groups, cost)
    res = m.lp.solve()
    assert_optimal(m, res)
    assert any(" perturbed" in line for line in _lines(caplog, "dual"))
    assert res.method == "dual" and res.primal_iterations > 0
    assert res.objective == pytest.approx(m.reference(), abs=1e-9)


@pytest.mark.parametrize("seed", [336, 343, 354])
def test_a_cutoff_is_compared_with_the_bound_of_the_true_costs(monkeypatch, caplog, seed):
    """While the costs are perturbed the dual objective is the perturbed program's, which can pass a cutoff the
    program's own bound has not reached. The cutoff is compared with the bound of the true costs at the same
    multipliers, so a solve stopped by it returns a bound that reaches it."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(cs, "STALL_AFTER", 1)
    groups, cost = _near_ties(seed, 0.0)
    m = Model(12, 1, 3, verbose=True).add(groups, cost)
    cutoff = m.reference() - 1e-4
    res = m.lp.solve(cutoff=cutoff)
    assert any(" perturbed" in line for line in _lines(caplog, "dual"))
    assert res.status in ("optimal", "cutoff") and res.bound >= cutoff - 1e-9
    assert res.bound <= m.reference() + 1e-9


@pytest.mark.parametrize("seed", [200, 207])
def test_a_limit_met_under_perturbed_costs_is_followed_by_a_right_solve(monkeypatch, caplog, seed):
    """A dual solve stopped while its costs are perturbed leaves a basis that is dual feasible for those costs
    only. Its bound is still the true costs' and a lower bound; the next solve starts from the slack basis."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(cs, "STALL_AFTER", 1)
    groups, cost = _near_ties(seed, 2e-5)
    full = Model(12, 1, 3).add(groups, cost).lp.solve()
    m = Model(12, 1, 3, verbose=True).add(groups, cost)
    part = m.lp.solve(max_iterations=full.dual_iterations - 3)
    assert part.status == "iteration_limit" and " perturbed" in _lines(caplog, "dual")[-1]
    assert part.bound <= m.reference() + 1e-9
    rest = m.lp.solve()
    assert rest.cold and rest.method == "dual"
    assert_optimal(m, rest)


def test_refactoring_at_every_step_changes_no_optimum(monkeypatch):
    _, plain = _three_solves(79)
    monkeypatch.setattr(cs, "REFACTOR_EVERY", 1)
    _, every = _three_solves(79)
    assert [r.objective for r in every] == pytest.approx([r.objective for r in plain], abs=TOL)
    assert sum(r.refactorizations for r in every) > sum(r.refactorizations for r in plain)
    cold, priced, cut = every
    assert cold.primal_iterations == 0 and cold.refactorizations >= cold.dual_iterations > 0   # every dual step
    assert priced.dual_iterations == 0 and 0 < priced.refactorizations <= priced.primal_iterations
    assert cut.primal_iterations == 0 and cut.refactorizations >= cut.dual_iterations > 0


# ---------------------------------------------------------------- the numbers the iterations carry

def _value(line, key):
    return float(line.split(f" {key} ")[1].split()[0])


def test_a_solve_shorter_than_the_refactor_period_never_refactors():
    """The basic values, the multipliers, the reduced costs and the inverse are updated at each step, and an
    optimum is declared only on numbers that satisfy the program's own equations: an update that went wrong
    would fail that check and force a refactorization. On solves shorter than the period, with bound changes in
    both iterations, there is none."""
    flips = 0
    for seed in range(83, 95):
        rng = np.random.default_rng(seed)
        groups = partition_of(rng, 10, 3)
        more = [g for g in groups_of(rng, 10, 3, 40) if g not in set(groups)]
        m = Model(10, 1, 3).add(groups, rng.uniform(5, 9, len(groups)))
        out = [m.lp.solve()]
        m.add(more, rng.uniform(0.5, 6, len(more)), upper=rng.choice([0.25, 0.5, 1.0], len(more)))
        out.append(m.lp.solve())
        assert_optimal(m, out[-1])
        m.cut(*support_cut(out[-1].x))
        out.append(m.lp.solve())
        if m.reference() is None:
            continue
        assert_optimal(m, out[-1])
        assert sum(r.iterations for r in out) < cs.REFACTOR_EVERY
        assert [r.refactorizations for r in out] == [0, 0, 0]
        flips += int(np.any((out[-1].x > 0.2) & (out[-1].x < 0.8)))
    assert flips > 0                                                       # some optimum sat at a bound below one


def test_the_dual_steepest_edge_weights_are_the_squared_row_norms_of_the_inverse():
    """The weights are carried by a recurrence from step to step; at the end of a dual solve with no
    refactorization they are still the squared row norms of the inverse they price by."""
    rng = np.random.default_rng(97)
    m, seed, more, _ = random_model(rng, 12, 3, 60)
    m.add(seed + more, np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))]))
    res = m.lp.solve()
    assert (res.method, res.primal_iterations, res.refactorizations) == ("dual", 0, 0) and res.dual_iterations > 8
    assert np.allclose(m.lp._beta, (m.lp._Binv ** 2).sum(axis=1), rtol=1e-9, atol=0.0)


def test_the_log_carries_the_objective_and_the_bound_of_each_step(caplog):
    """The primal lines' objective falls from step to step and ends at the solve's; the dual lines' bound never
    falls (Pan, Linear Programming Computation, 2nd ed., Lemma 8.3.4, p. 216) and stays below the optimum."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    rng = np.random.default_rng(101)
    seed = partition_of(rng, 12, 3)
    more = [g for g in groups_of(rng, 12, 3, 70) if g not in set(seed)]
    m = Model(12, 2, 3, verbose=True).add(seed, rng.uniform(5, 9, len(seed)))
    a = m.lp.solve()
    m.add(more, rng.uniform(0.5, 6, len(more)))
    b = m.lp.solve()
    m.cut(*support_cut(b.x))
    c = m.lp.solve()
    assert_optimal(m, c)
    assert (b.primal_iterations, b.dual_iterations) > (2, 0) and c.dual_iterations > 0 and c.primal_iterations == 0
    objs = [_value(line, "obj") for line in _lines(caplog, "primal")]
    assert len(objs) == b.primal_iterations and objs[0] <= a.objective + TOL
    assert all(later <= earlier + TOL for earlier, later in zip(objs, objs[1:]))
    assert objs[-1] == pytest.approx(b.objective, rel=1e-9)
    bounds = [_value(line, "bound") for line in _lines(caplog, "dual")]
    first, last = bounds[:a.dual_iterations], bounds[a.dual_iterations:]
    assert len(last) == c.dual_iterations
    for seq, opt in ((first, a.objective), (last, c.objective)):
        assert all(later >= earlier - TOL for earlier, later in zip(seq, seq[1:]))
        assert all(v <= opt + TOL for v in seq)
    assert last[0] == pytest.approx(b.objective, abs=TOL)                  # the cut solve starts at the old optimum


def test_an_entering_column_that_reaches_its_upper_bound_first_changes_bound(caplog):
    """Two units each covered alone at cost 5, then one column covering both at cost 1 that may be used a half:
    it enters, reaches a half before either basic variable reaches zero, and stays nonbasic at its upper bound
    (Pan, Algorithm 8.1.1, p. 204). The basis does not change and no dual step is needed."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    m = Model(2, 0, 2, verbose=True).add([(0,), (1,)], [5.0, 5.0])
    assert m.lp.solve().objective == pytest.approx(10.0)
    before = m.lp.basis()[0]
    m.add([(0, 1)], [1.0], upper=0.5)
    res = m.lp.solve()
    assert_optimal(m, res)
    assert np.allclose(res.x, [0.5, 0.5, 0.5]) and res.objective == pytest.approx(5.5)
    assert (res.primal_iterations, res.dual_iterations) == (1, 0)
    assert np.array_equal(m.lp.basis()[0], before) and m.lp.basis()[1][2] == 1
    (line,) = _lines(caplog, "primal")
    assert " bound change" in line and _value(line, "step") == pytest.approx(0.5)
    assert _value(line, "obj") == pytest.approx(5.5)
    m.add([(0,)], [4.0])                                                   # the next solve starts with it there
    last = m.lp.solve()
    assert_optimal(m, last)
    assert last.objective == pytest.approx(5.0) and last.primal_iterations > 0
    assert _value(_lines(caplog, "primal")[-1], "obj") == pytest.approx(5.0)


def test_added_columns_are_priced_from_the_list_before_any_pass_over_every_column():
    """The columns just added are the candidate list, so the first step prices them alone; the one pass over
    every column is the one that proves the optimum. A cold solve is a dual one and makes no pass."""
    m = Model(2, 0, 2).add([(0,), (1,)], [5.0, 5.0])
    assert m.lp.solve().pricing_passes == 0
    m.add([(0, 1)], [1.0])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert (res.primal_iterations, res.pricing_passes) == (1, 1) and res.objective == pytest.approx(1.0)
    assert m.lp.solve().pricing_passes == 1                                # and a solve with nothing to do: one


@pytest.mark.parametrize("bound", ["column", "row"])
def test_a_basic_variable_that_rises_to_its_upper_bound_ends_the_primal_step(bound):
    """The ratio test has a case for each bound (Pan, Linear Programming Computation, 2nd ed., (8.15)-(8.16),
    p. 202): a basic variable the step lowers stops it at its lower bound, one the step raises stops it at its
    upper. Unit 0 is covered by a pair at cost 3 or alone at cost 1, unit 1 by the pair or alone at cost 0 up to
    0.4, so the optimum uses the pair 0.6 and the single on unit 0 at 0.4. A second single on unit 1 at cost 0.5
    then enters: the pair falls and the single on unit 0 rises, and that single may be used 0.7 at most, as its
    own upper bound or as a side row. It reaches 0.7 at a step of 0.3, before the pair reaches zero at 0.6, and
    leaves there. A ratio test without the upper case steps to 0.6, and a dual step has to bring the single back."""
    m = Model(2, 0, 2).add([(0, 1), (0,), (1,)], [3.0, 1.0, 0.0], upper=[1.0, 0.7 if bound == "column" else 1.0, 0.4])
    if bound == "row":
        m.cut([0.0, 1.0, 0.0], -np.inf, 0.7)
    first = m.lp.solve()
    assert_optimal(m, first)
    assert np.allclose(first.x, [0.6, 0.4, 0.4]) and first.objective == pytest.approx(2.2)
    m.add([(1,)], [0.5], side=None if bound == "column" else [[0.0]])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert np.allclose(res.x, [0.3, 0.7, 0.4, 0.3]) and res.objective == pytest.approx(1.75)
    assert (res.method, res.primal_iterations, res.dual_iterations) == ("primal", 1, 0)
    cstat, rstat = m.lp.basis()[1:3]
    assert (cstat[1] == 1) if bound == "column" else (rstat[3] == 1 and res.mu[0] == pytest.approx(-1.5))


@pytest.mark.parametrize("row", ["count", "side"])
def test_a_row_that_goes_slack_enters_the_basis_in_the_primal_iteration(row):
    """The primal iteration prices the rows with the columns. Two units, each covered alone at cost 2 or
    together at cost 1, and a row asking for a total of 1.5: the pair is used a half, the row is tight and its
    multiplier is 3. Two singles at cost 0.1 are then added. They enter, the optimum uses them alone, the total
    is 2 and the row is slack, so its logical variable has to enter too. With the rows left out of the pricing
    the solve stops at the vertex where the row is still tight, at 0.6, and calls it optimal; the optimum is
    0.2."""
    m = Model(2, 1.5 if row == "count" else 0, 2).add([(0,), (1,), (0, 1)], [2.0, 2.0, 1.0])
    if row == "side":
        m.cut([1.0, 1.0, 1.0], 1.5, np.inf)
    first = m.lp.solve()
    assert_optimal(m, first)
    assert first.objective == pytest.approx(2.5) and np.allclose(first.x, 0.5)
    assert (first.sigma if row == "count" else first.mu[0]) == pytest.approx(3.0)
    m.add([(0,), (1,)], [0.1, 0.1], side=None if row == "count" else [[1.0, 1.0]])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert np.allclose(res.x, [0.0, 0.0, 0.0, 1.0, 1.0]) and res.objective == pytest.approx(0.2)
    assert (res.method, res.primal_iterations, res.dual_iterations) == ("primal", 3, 0)
    assert (res.sigma if row == "count" else res.mu[0]) == 0.0
    assert m.lp.basis()[2][2] == 2                                         # the row's logical variable is basic


def test_a_dual_optimum_is_declared_on_numbers_that_satisfy_the_program(monkeypatch):
    """The dual iteration carries its multipliers by a recurrence. Here one is disturbed in the middle of a
    solve, as a wrong update would: the optimum is then checked against the program's own equations, the check
    fails, the basis is refactored, and the multipliers returned are the basis's."""
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    _uncompiled(monkeypatch)
    rng = np.random.default_rng(103)
    m, seed, more, _ = random_model(rng, 8, 3, 30)
    m.add(seed + more, np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))]))
    real, calls, hit = cs._dual_tolerance, [], []

    def disturbs_once(y, pars):
        calls.append(0)
        out = np.flatnonzero(m.lp._rstat[:m.n] != 2)                       # cover rows whose logical has left
        if not hit and len(calls) >= 3 and out.size:
            hit.append(int(out[0]))
            y[hit[0]] += 1e-3                                              # carried from here on by the recurrence
        return real(y, pars)

    monkeypatch.setattr(cs, "_dual_tolerance", disturbs_once)
    res = m.lp.solve()
    assert hit and len(calls) > 4 and (res.method, res.primal_iterations) == ("dual", 0)
    assert_optimal(m, res)
    assert res.refactorizations == 1


def test_a_primal_optimum_is_declared_on_numbers_that_satisfy_the_program(monkeypatch):
    """The primal iteration moves the basic values step by step. With one of them disturbed in the middle of a
    solve, the point it ends at no longer covers each unit once; the check against the rows finds it, the basis
    is refactored, and the point returned is the basis's. (A disturbed multiplier would not do for this test:
    the update ``y' = y + (d_q / alpha_rq) rho_r`` zeroes the entering column's reduced cost whatever ``y``
    was, so each pivot removes the part of the error that column sees.)"""
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    _uncompiled(monkeypatch)
    rng = np.random.default_rng(109)
    m, seed, more, _ = random_model(rng, 8, 3, 30)
    m.add(seed, rng.uniform(5, 9, len(seed)))
    assert_optimal(m, m.lp.solve())
    m.add(more, rng.uniform(0.5, 6, len(more)))
    real, calls, hit = cs._dual_tolerance, [], []

    def disturbs_once(y, pars):
        calls.append(0)
        if not hit and len(calls) >= 2:
            hit.append(int(np.flatnonzero(m.lp._basic >= 0)[0]))
            m.lp._xB[hit[0]] += 0.25
        return real(y, pars)

    monkeypatch.setattr(cs, "_dual_tolerance", disturbs_once)
    res = m.lp.solve()
    assert hit and res.method == "primal"
    assert_optimal(m, res)
    assert res.refactorizations >= 1


def test_a_dual_optimum_is_declared_on_reduced_costs_of_the_right_sign(monkeypatch):
    """The dual iteration carries the reduced costs by a recurrence too. Here the reduced cost of a column the
    optimum uses is pushed far up in the middle of a solve, so the ratio test never lets it in and the solve
    ends at a worse point that satisfies every row. The check recomputes the reduced costs from the
    multipliers, finds that column's negative, and the solve goes on to the optimum."""
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    rng = np.random.default_rng(113)
    _, seed, more, k = random_model(rng, 8, 3, 30)
    cost = np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))])
    used = np.flatnonzero(Model(8, k, 3).add(seed + more, cost).lp.solve().x > 0.5)
    _uncompiled(monkeypatch)
    m = Model(8, k, 3).add(seed + more, cost)
    real, calls, hit = cs._dual_tolerance, [], []

    def disturbs_once(y, pars):
        calls.append(0)
        out = [j for j in used if m.lp._cstat[j] == 0]                     # not in the basis yet
        if not hit and len(calls) >= 2 and out:
            hit.append(int(out[0]))
            m.lp._dc[hit[0]] += 1e3
        return real(y, pars)

    monkeypatch.setattr(cs, "_dual_tolerance", disturbs_once)
    res = m.lp.solve()
    assert hit and (res.method, res.primal_iterations) == ("dual", 0)
    assert_optimal(m, res)
    assert res.refactorizations >= 1 and res.x[hit[0]] > 0.5


def test_the_consistency_check_reads_what_defines_a_basis():
    """The check behind every optimum: the rows of ``A x - s = 0``, zero reduced costs on the basic variables,
    and, when asked, the signs of the nonbasic reduced costs."""
    rng = np.random.default_rng(107)
    m, seed, more, _ = random_model(rng, 8, 3, 30)
    m.add(seed + more, np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))]))
    res = m.lp.solve()
    assert_optimal(m, res)
    lp = m.lp

    def check(signs, cost=None, xB=None, y=None):
        return cs._consistent(lp._mem, lp._cnt, lp._side, lp._n, lp._nside, lp._width, lp._ncols,
                              lp._cost if cost is None else cost, lp._clo, lp._cup, lp._cstat, lp._rlo, lp._rup,
                              lp._rstat, lp._basic, lp._xB if xB is None else xB, lp._y if y is None else y,
                              1e-7, 1e-9, signs)

    assert check(True) and check(False)
    basic, cstat, rstat = lp.basis()
    j = int(np.flatnonzero(cstat == 0)[0])                                 # a nonbasic column made to price out
    cost = lp._cost.copy()
    cost[j] -= 1e3
    assert not check(True, cost=cost) and check(False, cost=cost)
    k = int(basic[basic >= 0][0])                                          # a basic column's cost moved
    cost = lp._cost.copy()
    cost[k] += 1e-3
    assert not check(True, cost=cost) and not check(False, cost=cost)
    xB = lp._xB.copy()                                                     # a basic value off its row
    xB[int(np.flatnonzero(basic >= 0)[0])] += 1e-6
    assert not check(False, xB=xB)
    row = int(np.flatnonzero(rstat == 2)[0]) if np.any(rstat == 2) else None
    if row is not None:                                                    # a basic logical with a multiplier
        y = lp._y.copy()
        y[row] = 1e-3
        assert not check(False, y=y)


def _uncompiled(monkeypatch):
    for name in cs.KERNELS:
        monkeypatch.setattr(cs, name, getattr(cs, name).py_func)


def test_a_failed_refactorization_restarts_once_from_the_slack_basis(monkeypatch):
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    _uncompiled(monkeypatch)
    real, calls = cs._refactor, []

    def fails_once(*args):
        calls.append(len(calls))
        return False if len(calls) == 1 else real(*args)

    monkeypatch.setattr(cs, "_refactor", fails_once)
    monkeypatch.setattr(cs, "REFACTOR_EVERY", 2)
    m = Model(4, 1, 2).add([(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], [3.0, 3.0, 1.0, 1.5, 2.0, 2.0])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.cold and len(calls) > 1


def test_a_basis_that_cannot_be_factored_from_the_slack_basis_either_is_reported(monkeypatch):
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    _uncompiled(monkeypatch)
    monkeypatch.setattr(cs, "_refactor", lambda *args: False)
    monkeypatch.setattr(cs, "REFACTOR_EVERY", 2)
    m = Model(4, 1, 2).add([(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], [3.0, 3.0, 1.0, 1.5, 2.0, 2.0])
    with pytest.raises(MlsynthEstimationError, match="singular"):
        m.lp.solve()


def test_a_singular_matrix_is_refused_by_the_factorization():
    n, width = 2, 2
    mem = np.array([[0, 1], [0, 1]], dtype=np.int64)                       # two equal columns as the basis
    Binv = np.zeros((3, 3))
    basic = np.array([0, 1, -3], dtype=np.int64)
    assert not cs._refactor(mem, np.ones(2), np.zeros((2, 1)), n, 0, width, basic, Binv)
    basic = np.array([0, -2, -3], dtype=np.int64)                          # and a basis that is not
    assert cs._refactor(mem, np.ones(2), np.zeros((2, 1)), n, 0, width, basic, Binv)
    B = np.array([[1.0, 0, 0], [1.0, -1, 0], [1.0, 0, -1]])
    assert np.allclose(Binv @ B, np.eye(3))


def test_infeasibility_is_claimed_only_with_a_ray_that_proves_it(monkeypatch):
    m = Model(4, 3, 2).add([(0, 1), (2, 3)], [1.0, 1.0])                   # the count cannot reach three
    res = m.lp.solve()
    assert res.status == "infeasible" and res.bound == np.inf
    # the ray: multipliers whose bound under zero costs is positive (Farkas)
    A, ray = m.matrix(), res.ray
    assert ray[4] >= 0                                                     # the count row is a >= row
    d = -(A.T @ ray[:4] + np.asarray(m.cnt) * ray[4])
    value = np.minimum(np.asarray(m.lo) * d, np.asarray(m.up) * d).sum() + ray[:4].sum() + m.k * ray[4]
    assert value > 0
    monkeypatch.setattr(cs, "INFEASIBILITY_MARGIN", 2.0)                   # a margin no ray can clear
    unproven = Model(4, 3, 2).add([(0, 1), (2, 3)], [1.0, 1.0]).lp.solve()
    assert unproven.status == "iteration_limit" and unproven.ray is None
    assert np.isfinite(unproven.bound)


# ---------------------------------------------------------------- limits

def test_an_iteration_limit_stops_the_solve_and_the_next_call_finishes_it():
    rng = np.random.default_rng(23)
    m, seed, more, _ = random_model(rng, 14, 4, 90)
    m.add(seed + more, np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))]))
    full = Model(14, m.k, 4).add(m.members, m.cost).lp.solve()
    assert full.iterations > 4
    part = m.lp.solve(max_iterations=3)
    assert part.status == "iteration_limit" and part.iterations == 3
    assert part.bound <= full.objective + TOL                              # a dual stop still bounds the optimum
    rest = m.lp.solve()
    assert_optimal(m, rest)
    assert rest.objective == pytest.approx(full.objective, abs=TOL)


def test_a_primal_solve_stopped_at_the_limit_goes_on_by_the_primal_iteration():
    """A primal stop leaves a basis that is primal feasible and not dual feasible, so the next call prices on
    from it without a dual step."""
    rng = np.random.default_rng(31)
    m, seed, more, _ = random_model(rng, 14, 4, 90)
    m.add(seed, rng.uniform(5, 9, len(seed)))
    assert_optimal(m, m.lp.solve())
    m.add(more, rng.uniform(0.5, 6, len(more)))
    full = Model(14, m.k, 4).add(m.members, m.cost).lp.solve()
    part = m.lp.solve(max_iterations=1)
    assert (part.status, part.method, part.primal_iterations, part.dual_iterations) == ("iteration_limit",
                                                                                         "primal", 1, 0)
    assert part.objective >= full.objective - TOL                          # a primal stop is a point, not a bound
    rest = m.lp.solve()
    assert (rest.method, rest.cold, rest.dual_iterations) == ("primal", False, 0)
    assert_optimal(m, rest)


def test_a_row_added_after_a_primal_stop_restarts_from_the_slack_basis():
    """After a primal stop the basis is not dual feasible, and a row added then takes its primal feasibility
    away too: neither iteration can start from it, so the solve starts from the slack basis and says so."""
    rng = np.random.default_rng(37)
    m, seed, more, _ = random_model(rng, 14, 4, 90)
    m.add(seed, rng.uniform(5, 9, len(seed)))
    assert_optimal(m, m.lp.solve())
    m.add(more, rng.uniform(0.5, 6, len(more)))
    part = m.lp.solve(max_iterations=1)
    assert (part.status, part.method) == ("iteration_limit", "primal")
    m.cut(*support_cut(part.x))
    res = m.lp.solve()
    assert (res.method, res.cold) == ("dual", True)
    assert_optimal(m, res)


def test_a_candidate_list_raised_after_the_engine_was_built_is_given_room(monkeypatch):
    rng = np.random.default_rng(41)
    seed = partition_of(rng, 10, 3)
    more = [g for g in groups_of(rng, 10, 3, 30) if g not in set(seed)]
    cost = np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))])
    plain = Model(10, 1, 3).add(seed + more, cost).lp.solve()
    m = Model(10, 1, 3).add(seed, cost[:len(seed)])
    assert_optimal(m, m.lp.solve())
    monkeypatch.setattr(cs, "CANDIDATES", 8 * cs.FIRST_COLUMNS)            # longer than the list's array
    m.add(more, cost[len(seed):])
    res = m.lp.solve()
    assert_optimal(m, res)
    assert res.method == "primal" and res.objective == pytest.approx(plain.objective, abs=TOL)


def test_a_cutoff_stops_a_dual_solve_once_its_bound_reaches_it():
    rng = np.random.default_rng(29)
    m, seed, more, _ = random_model(rng, 12, 3, 60)
    m.add(seed + more, np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))]))
    opt = Model(12, m.k, 3).add(m.members, m.cost).lp.solve().objective
    res = m.lp.solve(cutoff=0.5 * opt)
    assert res.status == "cutoff" and 0.5 * opt - TOL <= res.bound <= opt + TOL
    assert_optimal(m, m.lp.solve())                                        # and the solve goes on from there


# ---------------------------------------------------------------- failures

def test_arguments_of_the_wrong_kind_raise_config_errors():
    with pytest.raises(MlsynthConfigError, match="rows"):
        CoverLP(0, 1, 2)
    with pytest.raises(MlsynthConfigError, match="width"):
        CoverLP(3, 1, 0)
    with pytest.raises(MlsynthConfigError, match="verbose"):
        CoverLP(3, 1, 2, verbose="yes")
    lp = CoverLP(3, 1, 2)
    with pytest.raises(MlsynthConfigError, match="members"):
        lp.add_columns(np.zeros((2, 3), dtype=int), [1.0, 1.0])
    with pytest.raises(MlsynthConfigError, match="cost"):
        lp.add_columns(np.array([[0, 1]]), [1.0, 2.0])
    with pytest.raises(MlsynthConfigError, match="side"):
        lp.add_columns(np.array([[0, 1]]), [1.0], side=np.zeros((2, 1)))
    lp.add_columns(np.array([[0, 1], [2, -1]]), [1.0, 1.0])
    with pytest.raises(MlsynthConfigError, match="coef"):
        lp.add_rows(np.zeros((1, 5)), [0.0], [1.0])
    with pytest.raises(MlsynthConfigError, match="max_iterations"):
        lp.solve(max_iterations=-1)
    with pytest.raises(MlsynthConfigError, match="cutoff"):
        lp.solve(cutoff=float("nan"))
    with pytest.raises(MlsynthConfigError, match="columns"):
        lp.set_bounds([7], [0.0], [1.0])
    with pytest.raises(MlsynthConfigError, match="count"):
        CoverLP(3, "one", 2)
    with pytest.raises(MlsynthConfigError, match="name"):
        CoverLP(3, 1, 2, name=7)
    with pytest.raises(MlsynthConfigError, match="count"):
        lp.set_count(None)
    with pytest.raises(MlsynthConfigError, match="cutoff"):
        lp.solve(cutoff="low")
    with pytest.raises(MlsynthConfigError, match="max_iterations"):
        lp.solve(max_iterations=2.5)
    with pytest.raises(MlsynthConfigError, match="cost"):
        lp.add_columns(np.array([[0, 1]]), ["cheap"])
    with pytest.raises(MlsynthConfigError, match="members"):
        lp.add_columns(np.array([[0.0, 1.0]]), [1.0])                      # units are integers
    with pytest.raises(MlsynthConfigError, match="coef"):
        lp.add_rows([["a", "b"]], [0.0], [1.0])
    with pytest.raises(MlsynthConfigError, match="lower"):
        lp.add_rows(np.ones((1, 2)), [0.0, 0.0], [1.0])
    with pytest.raises(MlsynthConfigError, match="columns"):
        lp.set_bounds([0.5], [0.0], [1.0])
    lp.add_rows([1.0, 1.0], 0.0, 2.0)                                      # one row given flat, scalar bounds
    with pytest.raises(MlsynthConfigError, match="side"):
        lp.add_columns(np.array([[0, 2]]), [1.0])                          # a side row exists: its coefficient is owed
    with pytest.raises(MlsynthConfigError, match="side"):
        lp.add_columns(np.array([[0, 2]]), [1.0], side=[["a"]])
    with pytest.raises(MlsynthDataError, match="side"):
        lp.add_columns(np.array([[0, 2]]), [1.0], side=[[np.nan]])
    with pytest.raises(MlsynthDataError, match="count"):
        lp.add_columns(np.array([[0, 2]]), [1.0], count=[np.inf], side=[[0.0]])
    assert lp.n_columns == 2 and lp.n_rows == 5


def test_bad_numbers_raise_data_errors():
    lp = CoverLP(3, 1, 2)
    with pytest.raises(MlsynthDataError, match="members"):
        lp.add_columns(np.array([[0, 3]]), [1.0])                          # a row that does not exist
    with pytest.raises(MlsynthDataError, match="members"):
        lp.add_columns(np.array([[1, 1]]), [1.0])                          # a row listed twice
    with pytest.raises(MlsynthDataError, match="cost"):
        lp.add_columns(np.array([[0, 1]]), [np.nan])
    with pytest.raises(MlsynthDataError, match="upper"):
        lp.add_columns(np.array([[0, 1]]), [1.0], upper=[-1.0])
    lp.add_columns(np.array([[0, 1], [2, -1]]), [1.0, 1.0])
    with pytest.raises(MlsynthDataError, match="bounds"):
        lp.set_bounds([0], [1.0], [0.0])
    with pytest.raises(MlsynthDataError, match="bounds"):
        lp.set_bounds([0], [0.0], [np.inf])
    with pytest.raises(MlsynthDataError, match="lower"):
        lp.add_rows(np.ones((1, 2)), [2.0], [1.0])
    with pytest.raises(MlsynthDataError, match="lower"):
        lp.add_rows(np.ones((1, 2)), [-np.inf], [np.inf])
    with pytest.raises(MlsynthDataError, match="coef"):
        lp.add_rows(np.array([[np.inf, 0.0]]), [0.0], [1.0])
    with pytest.raises(MlsynthDataError, match="count"):
        lp.set_count(np.nan)
    with pytest.raises(MlsynthDataError, match="count"):
        CoverLP(3, np.inf, 2)
    assert lp.n_columns == 2 and lp.n_rows == 4                            # a refused call changed nothing
    assert lp.solve().status == "optimal"


# ---------------------------------------------------------------- the log (invariant 10)

def test_nothing_is_logged_by_default(caplog, monkeypatch):
    caplog.set_level(1, logger=LOGGER)                                     # every level, were any emitted
    monkeypatch.setattr(cs, "TRACE_ROWS", 2)                               # a buffer that would fill at once
    rng = np.random.default_rng(31)
    m, seed, more, _ = random_model(rng, 10, 3, 50)
    m.add(seed + more, rng.uniform(1, 6, len(seed) + len(more)))
    first = m.lp.solve()
    m.cut(rng.integers(0, 2, len(m.members)).astype(float), 1.0, 2.0)
    m.lp.solve()
    assert first.iterations > 4 and m.lp.batches == 0                      # no record was kept, so none handed over
    assert [r for r in caplog.records if r.name.startswith("mlsynth")] == []


def test_verbose_logs_one_line_an_iteration_and_one_a_solve(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    rng = np.random.default_rng(31)
    seed = partition_of(rng, 12, 3)
    more = [g for g in groups_of(rng, 12, 3, 70) if g not in set(seed)]
    m = Model(12, 2, 3, verbose=True, name="unit LP").add(seed, rng.uniform(5, 9, len(seed)))
    a = m.lp.solve()
    m.add(more, rng.uniform(0.5, 6, len(more)))
    b = m.lp.solve()
    m.cut(*support_cut(b.x))                                              # cuts the optimum off
    c = m.lp.solve()
    assert b.primal_iterations > 0 and c.dual_iterations > 0
    assert len(_lines(caplog, "primal")) == a.primal_iterations + b.primal_iterations + c.primal_iterations
    assert len(_lines(caplog, "dual")) == a.dual_iterations + b.dual_iterations + c.dual_iterations
    msgs = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert all(msg.startswith("unit LP: ") for msg in msgs)
    assert sum(" solve " in msg for msg in msgs) == 3
    assert all(r.levelno == logging.INFO for r in caplog.records if r.name == LOGGER)
    # the lines carry the iteration's numbers: the objective of the last primal line is the solve's
    last = _lines(caplog, "primal")[a.primal_iterations + b.primal_iterations - 1]
    assert float(last.split(" obj ")[1].split()[0]) == pytest.approx(b.objective, rel=1e-9)


def test_the_iteration_lines_arrive_before_the_solve_returns(caplog, monkeypatch):
    """The kernel hands its records over each time its buffer fills, so the lines are written while the solve
    runs: with room for two records, the solve's summary line is the last of many batches."""
    monkeypatch.setattr(cs, "TRACE_ROWS", 2)
    caplog.set_level(logging.INFO, logger=LOGGER)
    rng = np.random.default_rng(37)
    m, seed, more, _ = random_model(rng, 12, 3, 70, verbose=True)
    m.add(seed + more, np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))]))
    res = m.lp.solve()
    assert res.iterations > 6
    assert m.lp.batches >= (res.iterations - 1) // 2                       # one handover every two records
    msgs = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert " solve " in msgs[-1] and len(msgs) == res.iterations + 1


def test_verbose_changes_no_number(monkeypatch):
    rng = np.random.default_rng(41)
    seed = partition_of(rng, 14, 4)
    more = [g for g in groups_of(rng, 14, 4, 100) if g not in set(seed)]
    cost = np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))])
    outs = []
    for verbose, rows in ((False, 64), (True, 64), (True, 1), (True, 3)):
        monkeypatch.setattr(cs, "TRACE_ROWS", rows)
        m = Model(14, 2, 4, verbose=verbose).add(seed, cost[:len(seed)])
        r1 = m.lp.solve()
        m.add(more, cost[len(seed):])
        r2 = m.lp.solve()
        m.cut(*support_cut(r2.x))
        r3 = m.lp.solve()
        outs.append([(r.status, r.iterations, r.objective, r.x.tobytes(), r.pi.tobytes(), r.sigma)
                     for r in (r1, r2, r3)])
    assert outs[1] == outs[0] and outs[2] == outs[0] and outs[3] == outs[0]


def test_verbose_attaches_a_handler_when_none_is_configured():
    logger = logging.getLogger(LOGGER)
    saved = (logger.handlers[:], logger.level, logger.propagate)
    root = logging.getLogger()
    root_handlers = root.handlers[:]
    try:
        logger.handlers, root.handlers = [], []
        for name in ("mlsynth.utils.solvers", "mlsynth.utils", "mlsynth"):
            assert logging.getLogger(name).handlers == []
        logger.setLevel(logging.NOTSET)
        CoverLP(2, 0, 2)                                                   # a silent engine configures nothing
        assert logger.handlers == [] and logger.level == logging.NOTSET
        CoverLP(2, 0, 2, verbose=True)
        assert len(logger.handlers) == 1 and logger.level == logging.INFO
        CoverLP(2, 0, 2, verbose=True)
        assert len(logger.handlers) == 1                                   # and only one, however many engines
    finally:
        logger.handlers, logger.level, logger.propagate = saved
        root.handlers = root_handlers


# ---------------------------------------------------------------- the kernels as plain Python

def test_the_kernels_run_uncompiled_to_the_same_numbers(monkeypatch):
    """Each compiled kernel is one Python function (numba's ``py_func``): run uncompiled, the engine returns the
    compiled engine's statuses, iteration counts and points bit for bit."""
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    rng = np.random.default_rng(43)
    seed = partition_of(rng, 8, 3)
    more = [g for g in groups_of(rng, 8, 3, 30) if g not in set(seed)]
    cost = np.concatenate([rng.uniform(5, 9, len(seed)), rng.uniform(0.5, 6, len(more))])

    def run():
        m = Model(8, 1, 3).add(seed, cost[:len(seed)])
        r1 = m.lp.solve()
        m.add(more, cost[len(seed):])
        r2 = m.lp.solve()
        m.cut(*support_cut(r2.x))
        r3 = m.lp.solve()
        m.bounds([int(np.argmax(r3.x))], [0.0], [0.0])
        r4 = m.lp.solve()
        return [(r.status, r.iterations, r.primal_iterations, r.objective, r.x.tobytes(), r.pi.tobytes())
                for r in (r1, r2, r3, r4)]

    compiled = run()
    _uncompiled(monkeypatch)
    assert run() == compiled


# ---------------------------------------------------------------- the driver

def _driver_args(ints):
    """The driver's arguments with ``ints`` in place and nothing else: the scripted iterations read nothing."""
    return (0, 0, 0, 0) + (None,) * 19 + (ints, None, None, None)


def _scripted(monkeypatch, ints, codes):
    """Replace both iterations by fakes that return the next of ``codes`` and record which ran, with the mode and
    the entry flag it was called under."""
    calls, left = [], list(codes)

    def fake(name):
        def run(*args):
            calls.append((name, int(ints[cs.I_MODE]), int(ints[cs.I_ENTRY])))
            return left.pop(0)
        return run

    monkeypatch.setattr(cs, "_primal", fake("primal"))
    monkeypatch.setattr(cs, "_dual", fake("dual"))
    return calls


def test_the_driver_is_a_python_loop():
    """Unit: the loop that hands over between the two iterations is plain Python, and every kernel it calls is
    compiled. Compiled, the loop linked both iterations into one more library and added 2 s to the first solve on
    a machine for nothing at run time (one call a solve either way)."""
    assert "_iterate" not in cs.KERNELS
    assert not hasattr(cs._iterate, "py_func")
    if cs._NUMBA:  # pragma: no branch - the suite runs with numba installed
        assert all(hasattr(getattr(cs, name), "py_func") for name in cs.KERNELS)


@pytest.mark.parametrize("mode,name", [(0, "primal"), (1, "dual")])
def test_the_driver_runs_the_iteration_the_mode_names(monkeypatch, mode, name):
    """Unit: mode 0 runs the primal iteration and mode 1 the dual, once, and its code is returned."""
    ints = np.zeros(cs._NI, dtype=np.int64)
    ints[cs.I_MODE] = mode
    calls = _scripted(monkeypatch, ints, [cs._CUTOFF])
    assert cs._iterate(*_driver_args(ints)) == cs._CUTOFF
    assert calls == [(name, mode, 0)]
    assert ints[cs.I_SWITCH] == 0 and ints[cs.I_MODE] == mode


def test_the_driver_hands_over_when_an_iteration_asks(monkeypatch):
    """Unit: an iteration that asks for the other gets it, entered afresh (the entry flag set), and each
    hand-over is counted."""
    ints = np.zeros(cs._NI, dtype=np.int64)
    ints[cs.I_MODE] = 1
    calls = _scripted(monkeypatch, ints, [cs._SWITCH, cs._SWITCH, cs._INFEASIBLE])
    assert cs._iterate(*_driver_args(ints)) == cs._INFEASIBLE
    assert calls == [("dual", 1, 0), ("primal", 0, 1), ("dual", 1, 1)]
    assert ints[cs.I_SWITCH] == 2


def test_the_driver_gives_up_after_max_switches(monkeypatch):
    """Edge: two iterations that keep handing over to each other end as trouble after ``MAX_SWITCHES``
    hand-overs, not in a loop."""
    ints = np.zeros(cs._NI, dtype=np.int64)
    calls = _scripted(monkeypatch, ints, [cs._SWITCH] * (cs.MAX_SWITCHES + 5))
    assert cs._iterate(*_driver_args(ints)) == cs._TROUBLE
    assert [c[0] for c in calls] == ["primal", "dual"] * (cs.MAX_SWITCHES // 2) + ["primal"]
    assert ints[cs.I_SWITCH] == cs.MAX_SWITCHES + 1


# ---------------------------------------------------------------- exact arithmetic (invariant 9)

def _exact_basis_check(model, basis):
    """With the basis the engine stopped at, the basic solution and the multipliers in rational arithmetic: the
    exact objective, and whether the basis is exactly primal and dual feasible."""
    n, nc, rows = model.n, len(model.members), model.rows
    m = n + 1 + len(rows)

    def column(code):
        col = [Fraction(0)] * m
        if code >= 0:
            for i in model.members[code]:
                col[i] = Fraction(1)
            col[n] = Fraction(model.cnt[code])
            for t, row in enumerate(rows):
                col[n + 1 + t] = Fraction(row[0][code])
        else:
            col[-code - 1] = Fraction(-1)
        return col

    row_lo = [Fraction(1)] * n + [Fraction(model.k)] + [None if not np.isfinite(r[1]) else Fraction(r[1]) for r in rows]
    row_up = [Fraction(1)] * n + [None] + [None if not np.isfinite(r[2]) else Fraction(r[2]) for r in rows]
    basic, cstat, rstat = basis
    value = {}
    for j in range(nc):
        if cstat[j] != 2:
            value[j] = Fraction(model.up[j]) if cstat[j] == 1 else Fraction(model.lo[j])
    for i in range(m):
        if rstat[i] != 2:
            value[-i - 1] = row_up[i] if rstat[i] == 1 else row_lo[i]
    rhs = [Fraction(0)] * m
    for code, v in value.items():
        for i, a in enumerate(column(code)):
            rhs[i] -= a * v
    B = [column(int(code)) for code in basic]                              # columns

    def solve(mat_rows, b):
        M = [list(r) + [bi] for r, bi in zip(mat_rows, b)]
        for c in range(m):
            p = next(r for r in range(c, m) if M[r][c] != 0)
            M[c], M[p] = M[p], M[c]
            M[c] = [v / M[c][c] for v in M[c]]
            for r in range(m):
                if r != c and M[r][c] != 0:
                    M[r] = [a - M[r][c] * b_ for a, b_ in zip(M[r], M[c])]
        return [M[r][m] for r in range(m)]

    xB = solve([[B[c][r] for c in range(m)] for r in range(m)], rhs)
    cB = [Fraction(model.cost[int(code)]) if code >= 0 else Fraction(0) for code in basic]
    y = solve(B, cB)                                                       # B'y = cB
    for code, v in zip(basic, xB):
        value[int(code)] = v
    primal = True
    for j in range(nc):
        primal &= Fraction(model.lo[j]) <= value[j] <= Fraction(model.up[j])
    for i in range(m):
        s = value[-i - 1]
        primal &= (row_lo[i] is None or s >= row_lo[i]) and (row_up[i] is None or s <= row_up[i])
    dual = True
    for j in range(nc):
        if cstat[j] != 2 and model.up[j] > model.lo[j]:
            d = Fraction(model.cost[j]) - sum(a * yi for a, yi in zip(column(j), y))
            dual &= d >= 0 if cstat[j] == 0 else d <= 0
    for i in range(m):
        if rstat[i] != 2 and row_lo[i] != row_up[i]:
            dual &= y[i] >= 0 if rstat[i] == 0 else y[i] <= 0
    objective = sum(Fraction(model.cost[j]) * value[j] for j in range(nc))
    return objective, primal, dual


@pytest.mark.parametrize("level", [0.0, 1e6, 1e9])
def test_the_basis_is_exactly_optimal_under_a_large_shared_cost_level(level):
    """Costs that share a large level and differ by small integers: the float reduced costs are differences of
    sums near the level. The basis the engine stops at is optimal in rational arithmetic, and its float objective
    is the exact one to the level's rounding."""
    rng = np.random.default_rng(47)
    for _ in range(12):
        seed = partition_of(rng, 9, 3)
        more = [g for g in groups_of(rng, 9, 3, 40) if g not in set(seed)]
        m = Model(9, int(rng.integers(0, len(seed) + 1)), 3)
        m.add(seed, level + rng.integers(20, 40, len(seed)).astype(float))
        m.lp.solve()
        m.add(more, level + rng.integers(1, 30, len(more)).astype(float))
        res = m.lp.solve()
        m.cut(*support_cut(res.x))
        res = m.lp.solve()
        if res.status != "optimal":
            assert m.reference() is None
            continue
        objective, primal, dual = _exact_basis_check(m, m.lp.basis())
        assert primal and dual
        assert abs(Fraction(res.objective) - objective) <= Fraction(1e-9) * (1 + abs(objective))


@pytest.mark.parametrize("seed", [3, 14, 15, 22, 37])
def test_tied_costs_at_a_large_shared_level_do_not_price_out_on_their_rounding(seed):
    """Costs that share a level of 1e9 and take three values above it leave many reduced costs at exactly zero.
    A reduced cost is a cost less a sum of multipliers, each near the level, so its rounding is near 1e-6, above
    the absolute tolerance of 1e-7. The tolerance therefore grows with the size of the costs and multipliers
    (``DUAL_REL_TOL``): the solve ends in about as many steps as the same program without the level, at a basis
    that is optimal in rational arithmetic. Under the absolute tolerance alone these five programs run to the
    iteration limit, entering columns on their rounding."""
    def solve(level):
        rng = np.random.default_rng(seed)
        first = partition_of(rng, 12, 3)
        more = [g for g in groups_of(rng, 12, 3, 120) if g not in set(first)]
        m = Model(12, int(rng.integers(0, len(first) + 1)), 3)
        m.add(first, level + rng.integers(20, 23, len(first)).astype(float))
        m.lp.solve()
        m.add(more, level + rng.integers(1, 4, len(more)).astype(float))
        return m, m.lp.solve()

    (_, plain), (m, res) = solve(0.0), solve(1e9)
    assert plain.status == res.status == "optimal"
    assert res.iterations <= 4 * plain.iterations
    objective, primal, dual = _exact_basis_check(m, m.lp.basis())
    assert primal and dual
    assert abs(Fraction(res.objective) - objective) <= Fraction(1e-9) * (1 + abs(objective))


# ---------------------------------------------------------------- properties over the domain

_SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=list(HealthCheck))


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 10), width=st.integers(1, 4), extra=st.integers(0, 40),
       feasible=st.booleans(), negative=st.booleans())
def test_property_a_cold_solve_agrees_with_the_reference(seed, n, width, extra, feasible, negative):
    rng = np.random.default_rng(seed)
    base = partition_of(rng, n, width) if feasible else []
    more = [g for g in groups_of(rng, n, width, extra) if g not in set(base)]
    groups = base + more
    m = Model(n, int(rng.integers(0, n + 2)), width)
    if groups:
        m.add(groups, rng.normal(0, 3, len(groups)) if negative else rng.uniform(0, 5, len(groups)))
    res = m.lp.solve()
    if m.reference() is None:
        assert res.status == "infeasible" and res.bound == np.inf
    else:
        assert_optimal(m, res)


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 9), width=st.integers(1, 3),
       steps=st.lists(st.sampled_from(["columns", "row", "bounds", "count", "solve"]), min_size=1, max_size=9))
def test_property_any_sequence_of_changes_ends_at_the_reference(seed, n, width, steps):
    """State persists across calls, so the invariant is over sequences: after any mix of column additions, row
    additions, bound changes and count changes, each solve agrees with a fresh reference of the program as it
    then stands, and a bound returned at any stop is a lower bound on that program."""
    rng = np.random.default_rng(seed)
    base = partition_of(rng, n, width)
    m = Model(n, int(rng.integers(0, len(base) + 1)), width).add(base, rng.uniform(3, 8, len(base)))
    for step in steps + ["solve"]:
        nc = len(m.members)
        if step == "columns":
            more = groups_of(rng, n, width, int(rng.integers(1, 8)))
            side = rng.integers(0, 2, (len(m.rows), len(more))).astype(float)
            m.add(more, rng.uniform(0, 6, len(more)), side=side)
        elif step == "row":
            coef = rng.integers(0, 2, nc).astype(float)
            if rng.random() < 0.5:
                m.cut(coef, float(rng.integers(0, 2)), np.inf)
            else:
                m.cut(coef, -np.inf, float(rng.integers(1, 3)))
        elif step == "bounds":
            j = int(rng.integers(0, nc))
            v = float(rng.integers(0, 2))
            m.bounds([j], [v if rng.random() < 0.5 else 0.0], [v if rng.random() < 0.7 else 1.0])
        elif step == "count":
            m.count(int(rng.integers(0, len(base) + 2)))
        else:
            limit = None if rng.random() < 0.7 else int(rng.integers(0, 4))
            res = m.lp.solve(max_iterations=limit)
            ref = m.reference()
            if res.status == "optimal":
                assert_optimal(m, res)
            elif res.status == "infeasible":
                assert ref is None
            else:
                assert res.status == "iteration_limit" and limit is not None
                if ref is not None and np.isfinite(res.bound):
                    assert res.bound <= ref + TOL * (1 + abs(ref))
    final = m.lp.solve()
    ref = m.reference()
    if ref is None:
        assert final.status == "infeasible"
    else:
        assert_optimal(m, final)


@_SETTINGS
@given(seed=st.integers(0, 2**32 - 1), rows=st.integers(1, 5))
def test_property_the_log_is_one_line_an_iteration_for_any_buffer(seed, rows):
    rng = np.random.default_rng(seed)
    logger = logging.getLogger(LOGGER)
    got = []

    class Keep(logging.Handler):
        def emit(self, record):
            got.append(record.getMessage())

    handler = Keep()
    logger.addHandler(handler)
    old_rows, old_level = cs.TRACE_ROWS, logger.level
    try:
        cs.TRACE_ROWS = rows
        logger.setLevel(logging.INFO)
        m, base, more, _ = random_model(rng, 8, 3, 25, verbose=True)
        m.add(base, rng.uniform(4, 8, len(base)))
        total = m.lp.solve().iterations
        if more:
            m.add(more, rng.uniform(0, 6, len(more)))
            total += m.lp.solve().iterations
        quiet, _, _, _ = random_model(np.random.default_rng(seed), 8, 3, 25)
        quiet.add(base, m.cost[:len(base)])
        quiet.lp.solve()
        assert sum(" it " in line for line in got) == total
    finally:
        cs.TRACE_ROWS = old_rows
        logger.setLevel(old_level)
        logger.removeHandler(handler)


# ---------------------------------------------------------------- the factorization, and no BLAS under it

def _exact_inverse(B):
    """The inverse of a float matrix in rational arithmetic (None when it is singular), by Gauss-Jordan
    elimination on Fractions: the oracle the compiled inverse is held to."""
    m = len(B)
    A = [[Fraction(float(v)) for v in row] + [Fraction(int(i == j)) for j in range(m)] for i, row in enumerate(B)]
    for k in range(m):
        p = next((i for i in range(k, m) if A[i][k] != 0), None)
        if p is None:
            return None
        A[k], A[p] = A[p], A[k]
        A[k] = [v / A[k][k] for v in A[k]]
        for i in range(m):
            if i != k and A[i][k] != 0:
                A[i] = [a - A[i][k] * b for a, b in zip(A[i], A[k])]
    return [row[m:] for row in A]


def _inverse_error(B, inv, exact):
    """The largest entry of ``inv - B^-1`` over the largest entry of ``B^-1``, and the condition number of ``B``
    in the infinity norm, both exact."""
    m = len(B)
    err = max(abs(Fraction(float(inv[i, j])) - exact[i][j]) for i in range(m) for j in range(m))
    top = max(abs(v) for row in exact for v in row)
    cond = (max(sum(abs(Fraction(float(v))) for v in row) for row in B) * max(sum(abs(v) for v in row) for row in exact))
    return float(err / top), float(cond)


def _inverted(B, kernel=None):
    B = np.array(B, dtype=float)
    inv = np.full(B.shape, np.nan)                         # whatever the caller's buffer held is overwritten
    ok = (kernel or cs._invert)(B.copy(), inv)
    return ok, inv


def _cover_basis(rng, n, width, logicals):
    """A square matrix in the layout of a cover basis: ``logicals`` columns ``-e_i`` on distinct rows, the others
    a group's column (ones on its rows and on the count row ``n``)."""
    m = n + 1
    B = np.zeros((m, m))
    logicals = min(logicals, m)
    rows = rng.choice(m, logicals, replace=False)
    for c in range(m):
        if c < logicals:
            B[rows[c], c] = -1.0
        else:
            B[rng.choice(n, int(rng.integers(1, min(width, n) + 1)), replace=False), c] = 1.0
            B[n, c] = 1.0
    return B


def test_the_inverse_of_a_cover_basis_is_the_exact_one_to_rounding():
    rng, seen = np.random.default_rng(5), 0
    while seen < 25:
        B = _cover_basis(rng, int(rng.integers(3, 12)), 4, int(rng.integers(0, 6)))
        exact = _exact_inverse(B)
        if exact is None:
            continue
        seen += 1
        ok, inv = _inverted(B)
        err, cond = _inverse_error(B, inv, exact)
        assert ok and err <= 8 * len(B) * np.finfo(float).eps * cond


@pytest.mark.parametrize("name", ["hilbert", "shared level", "small differences", "graded"])
def test_the_inverse_of_an_ill_conditioned_matrix_is_within_its_condition_of_the_exact_one(name):
    """CLAUDE.md invariant 9: the inverse is checked in rational arithmetic where the matrix is ill conditioned (a
    Hilbert matrix, columns that share a level of 1e8, columns 1e-9 apart, rows graded over 12 decades), not only
    on benign bases. The bound is the forward error of Gaussian elimination with partial pivoting, a small
    multiple of the unit roundoff times the condition number."""
    rng, m = np.random.default_rng(17), 7
    B = {"hilbert": np.array([[1.0 / (i + j + 1) for j in range(m)] for i in range(m)]),
         "shared level": 1e8 + rng.integers(-3, 4, (m, m)).astype(float),
         "small differences": np.ones((m, m)) + 1e-9 * rng.integers(-5, 6, (m, m)),
         "graded": rng.integers(-4, 5, (m, m)) * (10.0 ** -np.arange(0, 2 * m, 2))[:, None]}[name]
    exact = _exact_inverse(B)
    assert exact is not None
    ok, inv = _inverted(B)
    err, cond = _inverse_error(B, inv, exact)
    assert ok and cond > 1e6 and err <= 8 * m * np.finfo(float).eps * cond


def test_a_zero_leading_pivot_is_met_by_exchanging_rows():
    """Pan's example of a nonsingular matrix with no LU factorization as it stands (Linear Programming
    Computation, 2nd ed., sect. 4.3, p. 102), and a cyclic shift, which needs an exchange at every step."""
    ok, inv = _inverted([[0.0, 1.0], [1.0, 1.0]])
    assert ok and np.array_equal(inv, [[-1.0, 1.0], [1.0, 0.0]])
    shift = np.roll(np.eye(6), 1, axis=0)
    ok, inv = _inverted(shift)
    assert ok and np.array_equal(inv, shift.T)


def test_the_pivot_is_the_largest_entry_of_its_column():
    """Without the choice of the largest pivot the multiplier is 1e20 and the second row's own entries are lost to
    rounding: the computed inverse then has a zero where the exact one has -1."""
    B = [[1e-20, 1.0], [1.0, 1.0]]
    ok, inv = _inverted(B)
    err, cond = _inverse_error(B, inv, _exact_inverse(B))
    assert ok and err <= 16 * np.finfo(float).eps * cond


@pytest.mark.parametrize("B", [[[0.0]], [[1.0, 1.0], [1.0, 1.0]], [[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [3.0, 0.0, 1.0]],
                               [[2.0, 4.0, 1.0], [1.0, 2.0, 3.0], [1.0, 2.0, 5.0]],
                               [[1.0, float("nan")], [float("nan"), float("nan")]]])
def test_a_matrix_with_no_pivot_left_in_a_column_has_no_inverse(B):
    ok, _ = _inverted(B)
    assert not ok


def test_the_inverse_of_one_entry_and_of_nothing():
    ok, inv = _inverted([[-4.0]])
    assert ok and inv[0, 0] == -0.25
    ok, inv = _inverted(np.zeros((0, 0)))
    assert ok and inv.shape == (0, 0)


def test_the_inverse_overwrites_whatever_its_buffer_held():
    B = np.array([[2.0, 1.0], [1.0, 1.0]])
    inv = np.full((2, 2), 7.0)
    assert cs._invert(B.copy(), inv) and np.array_equal(inv, [[1.0, -1.0], [-1.0, 2.0]])


def test_a_basis_whose_inverse_is_out_of_scale_is_refused_by_the_factorization():
    """A basis that is singular to rounding leaves a pivot of rounding's size, not zero: the factorization
    refuses it by the size of the inverse's entries."""
    n, width = 2, 2
    mem = np.array([[0, 1], [0, 1]], dtype=np.int64)
    side = np.array([[1.0], [1.0 + 1e-15]])                # two columns that differ in the last place of one entry
    basic = np.array([0, 1, -3, -1], dtype=np.int64)       # both, with the count row's logical and row 0's
    assert not cs._refactor(mem, np.ones(2), side, n, 1, width, basic, np.zeros((4, 4)))


def test_the_bordered_rows_are_the_new_rows_times_the_inverse():
    rng = np.random.default_rng(3)
    on_basis = rng.integers(-2, 3, (3, 5)).astype(float)
    Binv = rng.integers(-3, 4, (5, 5)).astype(float)
    out = np.zeros((8, 8))
    out[5:, :5] = 9.0                                      # whatever the caller's buffer held is overwritten
    cs._border(on_basis, Binv, out)
    assert np.array_equal(out[5:, :5], on_basis @ Binv)    # integers: the product is exact in any order
    assert not out[:5].any() and not out[:, 5:].any()


def test_the_reported_objective_is_the_costs_times_the_point_summed_in_order():
    """One sum in the columns' order, whatever the machine: a BLAS dot product sums in as many strands as its
    kernel's vectors are wide, and on this program its last places are not this sum's."""
    rng = np.random.default_rng(8)
    m, seed, more, _ = random_model(rng, 15, 3, 150)
    m.add(seed, rng.uniform(5, 9, len(seed))).add(more, rng.uniform(0.5, 6, len(more)))
    res = m.lp.solve()
    in_order = 0.0
    for c, v in zip(m.cost, res.x):
        in_order += c * v
    assert res.status == "optimal" and np.count_nonzero(res.x) > 6 and res.objective == in_order


_BLAS_CALLS = {"dot", "vdot", "inner", "matmul", "tensordot", "einsum", "kron"}


def _blas_uses(source):
    """What in a module's source reaches BLAS or LAPACK: the ``@`` operator, anything under ``linalg``, and the
    numpy products that are BLAS calls."""
    import ast
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
            found.append((node.lineno, "@"))
        elif isinstance(node, ast.Attribute) and (node.attr == "linalg" or node.attr in _BLAS_CALLS):
            found.append((node.lineno, node.attr))
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and "linalg" in ast.dump(node):
            found.append((node.lineno, "linalg"))
    return sorted(found)


def test_the_engine_calls_no_blas_or_lapack_routine():
    """A BLAS or LAPACK routine rounds as the machine's kernel does (OpenBLAS picks one by the CPU), and the
    engine's choice among optimal vertices follows that rounding: the same program then ends at another vertex on
    another machine. Every product and the inverse are compiled loops here."""
    import inspect
    assert _blas_uses("a = b @ c\nd = np.linalg.inv(a)\ne = x.dot(y)\nfrom numpy import linalg\n") == [
        (1, "@"), (2, "linalg"), (3, "dot"), (4, "linalg")]                        # the check sees each kind
    assert _blas_uses(inspect.getsource(cs)) == []


_BITS = r"""
import hashlib, json, sys
import numpy as np
import numba
from mlsynth.utils.solvers import cover_simplex as cs

cs.REFACTOR_EVERY = 3                                       # so that most steps follow a refactorization
rng = np.random.default_rng(11)
n, width = 12, 4
digest, refs = hashlib.sha256(), 0


def groups(count):
    out = np.full((count, width), -1, dtype=np.int64)
    for r in range(count):
        size = int(rng.integers(2, width + 1))
        out[r, :size] = np.sort(rng.choice(n, size, replace=False))
    return out


def take(res):
    global refs
    refs += res.refactorizations
    digest.update(res.status.encode())
    digest.update(np.int64([res.iterations, res.refactorizations]).tobytes())
    for v in (res.x, res.pi, [res.sigma], res.mu, [res.objective], [res.bound]):
        digest.update(np.ascontiguousarray(np.asarray(v, dtype=float)).tobytes())
    return res


lp = cs.CoverLP(n, 3.0, width)
lp.add_columns(np.arange(n, dtype=np.int64).reshape(-1, width), rng.uniform(5, 9, n // width))
take(lp.solve())
for _ in range(4):
    g = groups(40)
    side = (rng.random((lp.n_rows - n - 1, len(g))) < 0.3).astype(float)
    lp.add_columns(g, rng.uniform(0.5, 6, len(g)), side=side if len(side) else None)
    res = take(lp.solve())
    coef = (rng.random((2, lp.n_columns)) < 0.3).astype(float)
    lp.add_rows(coef, np.full(2, -np.inf), np.maximum(0.25, 0.75 * (coef @ res.x)))
    take(lp.solve())
H = rng.normal(size=(60, 60))
control = hashlib.sha256(np.linalg.inv(H).tobytes() + (H @ H).tobytes()).hexdigest()
print(json.dumps({"engine": digest.hexdigest(), "control": control, "refs": refs, "cpu": numba.config.CPU_NAME}))
"""


def _bits(**env):
    import json
    import os
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", _BITS], env={**os.environ, **env}, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _together(envs):
    """One fresh process for each environment, run side by side."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, len(envs))) as pool:
        return list(pool.map(lambda env: _bits(**env), envs))


def _openblas_kernels():
    """The OpenBLAS kernels this CPU can run, by its flags (x86-64 Linux; none elsewhere)."""
    import platform
    import sys
    if not sys.platform.startswith("linux") or platform.machine() not in ("x86_64", "AMD64"):
        return []                                          # pragma: no cover - the suite runs on x86-64 Linux
    with open("/proc/cpuinfo") as f:
        flags = set(next((line for line in f if line.startswith("flags")), "").split())
    need = {"Nehalem": {"sse4_2"}, "Sandybridge": {"avx"}, "Haswell": {"avx2", "fma"},
            "SkylakeX": {"avx512f", "avx512vl", "avx512bw", "avx512dq"}}
    return [name for name, has in need.items() if has <= flags]


def test_the_engine_ends_at_the_same_bits_under_every_blas_kernel():
    """A sequence of solves with columns and rows added, refactoring every third step, run in a fresh process
    under each OpenBLAS kernel the CPU supports (``OPENBLAS_CORETYPE``): every status, iteration count, point,
    multiplier, objective and bound is the same bit for bit. A LAPACK inverse and a BLAS product computed beside
    them are the control: they differ between the kernels, or the comparison says nothing and the test skips."""
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    kernels = _openblas_kernels()
    runs = dict(zip(kernels, _together([dict(OPENBLAS_CORETYPE=name) for name in kernels])))
    if len({r["control"] for r in runs.values()}) < 2:     # pragma: no cover - one kernel, or no OpenBLAS
        pytest.skip(f"the BLAS kernels {kernels} give one result on this machine")
    assert all(r["refs"] > 10 for r in runs.values())
    assert len({r["engine"] for r in runs.values()}) == 1, runs


def test_the_engine_ends_at_the_same_bits_compiled_for_a_generic_cpu():
    """The compiled loops themselves are the other way a machine could enter: numba compiles for the host CPU.
    Compiled for the generic x86-64 target (no AVX, no FMA), the same sequence ends at the same bits, so no step
    was fused or reordered for the host's instruction set."""
    if not cs._NUMBA:  # pragma: no cover - the suite runs with numba installed
        pytest.skip("numba is not installed")
    host, generic = _together([{}, dict(NUMBA_CPU_NAME="generic", NUMBA_CPU_FEATURES="")])
    assert generic["cpu"] == "generic" != host["cpu"]
    assert generic["refs"] == host["refs"] > 10 and generic["engine"] == host["engine"]


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 9), width=st.integers(1, 4), logicals=st.integers(0, 10),
       scale=st.sampled_from([1.0, 1e-6, 1e6]))
def test_property_the_factorization_inverts_what_is_nonsingular_and_refuses_what_is_not(seed, n, width, logicals,
                                                                                        scale):
    """Over cover bases of every shape, singular ones included: a nonsingular basis is inverted to within its
    condition of the exact inverse, compiled and uncompiled to the same bits, and a singular one is refused, by a
    zero pivot or by the size of what came out."""
    rng = np.random.default_rng(seed)
    B = _cover_basis(rng, n, width, logicals) * scale
    exact = _exact_inverse(B)
    ok, inv = _inverted(B)
    if exact is None:
        assert not ok or not np.all(np.abs(inv) * scale <= 1e12)
        return
    err, cond = _inverse_error(B, inv, exact)
    assert ok and err <= 8 * len(B) * np.finfo(float).eps * cond
    if cs._NUMBA:
        ok_py, inv_py = _inverted(B, cs._invert.py_func)
        assert ok_py and inv_py.tobytes() == inv.tobytes()
