"""The count split's tail LP and the clique rounds' LP run on the library's own simplex.

:func:`columns._tail_lp` bounds the k + 1 side of the count split with one elastic LP, and
:func:`columns._separate_cliques` solves an LP a round, each round's with the cliques found so far. Both were
``scipy.optimize.linprog`` calls: the tail's built and solved from nothing, the clique rounds' rebuilt and solved
from nothing every round. Both now use :class:`mlsynth.utils.solvers.cover_simplex.CoverLP`. The tail LP is one
program with the elastic slack as a column of no market; the clique rounds keep one program, add each round's
cliques as rows, and go on by the dual iteration from the basis the last round stopped at (CLAUDE.md invariant 12:
compute once). With ``verbose`` each LP logs one line an iteration while it runs, under the names ``tail LP`` and
``clique LP``, and the clique rounds one line a round (invariant 10); without it nothing is emitted.

Another solver stops at another optimal vertex, so the multipliers, and the cliques separated from the point, are
not HiGHS's. What does not depend on the vertex is checked here: the LP value against ``scipy`` on the same program
(``scipy`` is the oracle, not the solver), the tail's bound against every design by brute force in rationals, and
each clique against the point it was separated from. Without numba the engine would run as plain Python, so there
the ``scipy`` LPs stay.
"""
from __future__ import annotations

import logging
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import HealthCheck, assume, example, given, settings, strategies as st
from scipy.optimize import linprog

from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns, cover, streamed
from mlsynth.utils.solvers import cover_simplex
from mlsynth.utils.solvers.cover_simplex import CoverLP

ENGINE = cover_simplex.__name__
FREE = (7, 24, 2)                   # the count split runs both sides and the tail LP closes the k + 1 side
NOLP = (10, 20, 2)                  # no fractional cover of k + 1 groups: the slack is positive at the optimum
CLIQUED = (7, 16, 2, 20)            # seed, markets, Q, periods: the clique rounds find cliques over every group


def _panel(seed, n, T=12, levels=5.0, twins=False):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels
    if twins:
        Y[1] = Y[0]
    return Y


def _arm(seed, n, Q, T=12, **kw):
    pool = columns.score_columns(np.arange(n), _panel(seed, n, T, **kw), Q)
    return pool, columns.min_groups(n, Q, 1)


def _start(pool, root, k, Q):
    """The proof's start design (cover.start_design) with its upper bound, as solve_exact begins from."""
    rows = np.asarray(cover.start_design(pool, root, k, Q).rows, dtype=np.int64)
    return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0)), rows


def _elastic(pool, cols, k, cut):
    """The elastic LP of :func:`columns._tail_lp` by scipy, at the unscaled costs: the oracle for its value."""
    n = int(pool.unit_indices.size)
    rows = pool.members[cols]
    r, c = np.nonzero(rows >= 0)
    A = sp.csr_matrix((np.ones(r.size), (rows[r, c], r)), shape=(n, cols.size + 1))
    cost = np.append(pool.cost[cols], columns._slack_price(cut))
    return linprog(cost, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size + 1)), b_ub=[-(k + 1.0)],
                   bounds=[(0.0, 1.0)] * cols.size + [(0.0, k + 1.0)], method="highs")


def _by_count(members, cost, n):
    """The least cost of an exact cover of the n markets at each group count, by enumeration in rationals."""
    first = {}
    for j in range(len(members)):
        m = members[j][members[j] >= 0]
        first.setdefault(int(m.min()), []).append((sum(1 << int(i) for i in m), j))
    best = {}

    def walk(used, g, total):
        if used == (1 << n) - 1:
            best[g] = min(best.get(g, total), total)
            return
        low = next(i for i in range(n) if not used >> i & 1)
        for mask, j in first.get(low, []):
            if not used & mask:
                walk(used | mask, g + 1, total + Fraction(float(cost[j])))
    walk(0, 0, Fraction(0))
    return best


def _no_scipy(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("the LP called scipy.optimize.linprog")

    monkeypatch.setattr(columns, "linprog", refuse)


def _counting(monkeypatch):
    """Replace ``columns.CoverLP`` by a subclass that records every LP made, what was added and each solve."""
    made = []

    class Counting(CoverLP):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.args, self.kwargs = a, kw
            self.added, self.rows, self.results, self.events = [], [], [], []
            made.append(self)

        def add_columns(self, members, cost, **kw):
            self.added.append((np.array(members, dtype=np.int64, copy=True), np.array(cost, dtype=float), kw))
            self.events.append("columns")
            return super().add_columns(members, cost, **kw)

        def add_rows(self, coef, lower, upper):
            self.rows.append((np.array(coef, dtype=float), np.array(lower, dtype=float),
                              np.array(upper, dtype=float)))
            self.events.append("rows")
            return super().add_rows(coef, lower, upper)

        def solve(self, **kw):
            res = super().solve(**kw)
            self.results.append(res)
            self.events.append("solve")
            return res

    monkeypatch.setattr(columns, "CoverLP", Counting)
    return made


def _iteration_lines(caplog, name):
    return [r for r in caplog.records if r.name == ENGINE and r.getMessage().startswith(name + ": ")
            and (" primal it " in r.getMessage() or " dual it " in r.getMessage())]


def _round_lines(caplog):
    return [r for r in caplog.records if r.name == columns.__name__ and "clique LP: round " in r.getMessage()]


def _cliqued():
    seed, n, Q, T = CLIQUED
    pool, k = _arm(seed, n, Q, T)
    return pool, k, np.arange(len(pool)), n


# --- the tail LP: smoke ---------------------------------------------------------------------------------------------

def test_smoke_the_tail_lp_solves_on_the_engine(monkeypatch):
    """Smoke: the tail LP is one engine LP and no scipy call; the bound is a rational and the reduced costs cover
    the groups it was given."""
    _no_scipy(monkeypatch)
    made = _counting(monkeypatch)
    pool, k = _arm(*FREE)
    cols = np.arange(len(pool))
    bound, rc = columns._tail_lp(pool, cols, k, Fraction(float(pool.cost.sum())))
    assert isinstance(bound, Fraction) and bound > 0
    assert np.isfinite(np.asarray(rc[cols])).all()
    assert len(made) == 1 and len(made[0].results) == 1


# --- the tail LP: the program ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("panel", [FREE, NOLP, (2, 18, 3)])
def test_the_tail_program_is_the_elastic_lp(monkeypatch, panel):
    """Unit: a cover row a market, the count row at k + 1, the groups at their scaled costs with bound one, and
    the slack: a column of no market, in the count row alone, at the price times the scale, with bound k + 1. One
    solve, from the slack basis."""
    made = _counting(monkeypatch)
    pool, k = _arm(*panel)
    n = panel[1]
    cols = np.flatnonzero(np.arange(len(pool)) % 3 != 1)
    cut = Fraction(float(pool.cost.sum()))
    columns._tail_lp(pool, cols, k, cut)
    (lp,) = made
    assert lp.args == (n, k + 1.0, pool.members.shape[1]) and lp.kwargs == {"verbose": False, "name": "tail LP"}
    price = columns._slack_price(cut)
    scale = columns.mip._cost_scale(np.append(pool.cost[cols], price))
    (mem, cost, kw), (smem, scost, skw) = lp.added
    assert np.array_equal(mem, pool.members[cols]) and np.array_equal(cost, pool.cost[cols] * scale) and kw == {}
    assert smem.shape == (1, pool.members.shape[1]) and (smem == -1).all()
    assert scost.tolist() == [price * scale] and list(skw) == ["upper"] and list(skw["upper"]) == [k + 1.0]
    assert lp.events == ["columns", "columns", "solve"] and lp.rows == []
    assert lp.n_columns == cols.size + 1 and lp.n_rows == n + 1
    assert lp.results[0].cold and lp.results[0].status == "optimal"


@pytest.mark.parametrize("panel", [FREE, NOLP, (4, 20, 2), (2, 18, 3)])
def test_the_tail_bound_is_the_elastic_lps_value(panel):
    """Unit: at the optimum the count row's multiplier is at most the slack's price, so the bound over the groups
    alone is the elastic LP's value, which no vertex changes; scipy solves the same program for it."""
    pool, k = _arm(*panel)
    cols = np.arange(len(pool))
    cut = Fraction(float(pool.cost.sum()))
    want = _elastic(pool, cols, k, cut)
    bound, _ = columns._tail_lp(pool, cols, k, cut)
    assert want.status == 0 and float(bound) == pytest.approx(want.fun, rel=1e-9)
    assert float(bound) <= want.fun * (1 + 1e-12)


def test_the_slack_is_positive_where_no_cover_has_k_plus_one_groups(monkeypatch):
    """Unit: on NOLP's k + 1 survivors no fractional cover has k + 1 groups; the slack carries the count the groups
    cannot, its price lifts the bound past the cutoff, and the side closes on its LP."""
    pool, k = _arm(*NOLP)
    root = columns.root_lp(pool, k)
    z, rows = _start(pool, root, k, NOLP[2])
    made = _counting(monkeypatch)
    out = columns._search_from(pool, root, k, NOLP[2], 10**8, z, rows, count_split=True)
    (lp,) = [m for m in made if m.kwargs["name"] == "tail LP"]
    slack = float(lp.results[0].x[-1])
    assert slack > 2.0 ** -columns.SLACK_PRICE_EXP
    assert out["count_split_tail"] == "lp" and out["count_split_tail_nodes"] == 0
    assert out["count_split_tail_bound"] > float(pool.cost[out["rows"]].sum())


def test_the_tail_lp_is_the_same_on_every_call():
    """Unit: the LP is built from nothing each call, so two calls return the same doubles."""
    pool, k = _arm(*FREE)
    cols = np.arange(len(pool))
    (b0, r0), (b1, r1) = (columns._tail_lp(pool, cols, k, Fraction(3)) for _ in range(2))
    assert b0 == b1 and np.array_equal(np.asarray(r0[cols]), np.asarray(r1[cols]))


# --- the tail LP: the log (invariant 10) ----------------------------------------------------------------------------

def test_the_tail_lp_is_silent_by_default(caplog):
    """Unit: without ``verbose`` no record is emitted at any level."""
    caplog.set_level(logging.DEBUG)
    pool, k = _arm(*FREE)
    columns._tail_lp(pool, np.arange(len(pool)), k, Fraction(3))
    assert [r for r in caplog.records if r.name in (ENGINE, columns.__name__)] == []


def test_the_tail_lp_logs_every_iteration(caplog, monkeypatch):
    """Unit: with ``verbose`` the engine logs one INFO line an iteration under the LP's name, and the logged solve
    returns the silent solve's doubles."""
    made = _counting(monkeypatch)
    caplog.set_level(logging.INFO)
    pool, k = _arm(*FREE)
    cols = np.arange(len(pool))
    quiet = columns._tail_lp(pool, cols, k, Fraction(3))
    assert _iteration_lines(caplog, "tail LP") == []
    loud = columns._tail_lp(pool, cols, k, Fraction(3), verbose=True)
    lines = _iteration_lines(caplog, "tail LP")
    assert len(lines) == made[1].results[0].iterations > 0
    assert all(r.levelno == logging.INFO for r in lines)
    assert made[1].kwargs == {"verbose": True, "name": "tail LP"}
    assert quiet[0] == loud[0] and np.array_equal(np.asarray(quiet[1][cols]), np.asarray(loud[1][cols]))


def test_the_split_passes_its_verbose_to_the_tail_lp(monkeypatch):
    """Unit: the proof's ``verbose`` reaches the tail LP, and the default is off."""
    seen, real = [], columns._tail_lp

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(columns, "_tail_lp", spy)
    pool, k = _arm(*FREE)
    root = columns.root_lp(pool, k)
    z, rows = _start(pool, root, k, FREE[2])
    for verbose in (False, True):
        out = columns._search_from(pool, root, k, FREE[2], 10**8, z, rows, count_split=True, verbose=verbose)
        assert out["count_split"] == "both"
    quiet = columns._search_from(pool, root, k, FREE[2], 10**8, z, rows, count_split=True)
    assert quiet["count_split"] == "both"
    assert seen == [{"verbose": False}, {"verbose": True}, {"verbose": False}]


def test_the_exact_solve_passes_its_verbose_to_the_tail_lp(caplog):
    """Unit: ``solve_exact(verbose=True)`` carries the tail LP's iteration lines, and the default carries none."""
    caplog.set_level(logging.INFO)
    Y = _panel(1, 12)
    _, d = columns.solve_exact(np.arange(12), Y, 2)
    assert d["count_split"] == "both" and d["count_split_lp_seconds"] > 0.0
    assert _iteration_lines(caplog, "tail LP") == []
    columns.solve_exact(np.arange(12), Y, 2, verbose=True)
    assert len(_iteration_lines(caplog, "tail LP")) > 0


def _proof_spy(monkeypatch):
    seen, real = [], columns._search_from

    def spy(*a, **kw):
        seen.append(kw.get("verbose"))
        return real(*a, **kw)

    monkeypatch.setattr(columns, "_search_from", spy)
    return seen


@pytest.mark.parametrize("verbose", [False, True])
def test_the_exact_solve_passes_its_verbose_to_the_first_proof(monkeypatch, verbose):
    """Unit: the proof from the design the searches before it hold takes the solve's ``verbose``."""
    seen = _proof_spy(monkeypatch)
    _, d = columns.solve_exact(np.arange(12), _panel(1, 12), 2, verbose=verbose)
    assert d["search_start"] == "quick_design" and seen == [verbose]


@pytest.mark.parametrize("verbose", [False, True])
def test_the_exact_solve_passes_its_verbose_to_the_proof_after_the_first_mip(monkeypatch, verbose):
    """Unit: the proof from the first MIP's design, reached when the searches before it hold no design, takes the
    solve's ``verbose`` too."""
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)
    seen = _proof_spy(monkeypatch)
    _, d = columns.solve_exact(np.arange(14), _panel(13, 14), 3, verbose=verbose)
    assert d["search_start"] == "first_mip" and seen == [verbose]


@pytest.mark.parametrize("verbose", [False, True])
def test_the_streamed_solve_passes_its_verbose_to_the_proof(monkeypatch, verbose):
    """Unit: the streamed path's proof takes the solve's ``verbose``."""
    seen, real = [], columns._search_from

    def spy(*a, **kw):
        seen.append(kw.get("verbose"))
        return real(*a, **kw)

    monkeypatch.setattr(columns, "_search_from", spy)
    monkeypatch.setattr(cover, "STREAMED_QUICK_LIMIT", 1)                    # the quick search proves nothing
    n, Y = 16, _panel(FREE[0], 16)
    pool = columns.score_columns(np.arange(n), Y, 2)
    start = pool.candidates([columns.column_index(g, n) for g in columns.seed_partition(n)])
    streamed.solve_streamed(np.arange(n), Y, 2, start=start, max_columns=10 ** 6, verbose=verbose)
    assert seen == [verbose]


# --- the tail LP: edge cases ----------------------------------------------------------------------------------------

def test_no_group_leaves_the_tail_lp_without_a_point():
    """Edge: with no group the LP is the slack alone, no market is covered, and there is no bound."""
    pool, k = _arm(*FREE)
    assert columns._tail_lp(pool, np.zeros(0, dtype=np.int64), k, Fraction(1)) is None


def test_a_market_in_no_group_leaves_the_tail_lp_without_a_point(monkeypatch):
    """Edge: the slack restores the count, not the cover; the engine reports the program infeasible."""
    made = _counting(monkeypatch)
    pool, k = _arm(*FREE)
    cols = np.flatnonzero(~(pool.members == 0).any(axis=1))
    assert columns._tail_lp(pool, cols, k, Fraction(1)) is None
    assert made[0].results[0].status == "infeasible"


def test_the_smallest_arm_has_a_tail_bound():
    """Edge: two markets are one group, so no design has two groups: the slack pays for the whole count."""
    pool, k = _arm(0, 2, 1)
    assert k == 1 and len(pool) == 1
    bound, _ = columns._tail_lp(pool, np.arange(1), k, Fraction(1))
    assert float(bound) == pytest.approx(float(pool.cost[0]) + columns._slack_price(Fraction(1)), rel=1e-9)


def test_twin_markets_keep_the_tail_bound_valid():
    """Edge: a group of cost zero (two markets with one path) leaves the bound at or below every design."""
    pool, k = _arm(3, 8, 2, twins=True)
    cols = np.arange(len(pool))
    bound, _ = columns._tail_lp(pool, cols, k, Fraction(float(pool.cost.sum())))
    best = _by_count(pool.members, pool.cost_lo, 8)
    assert all(bound <= v for g, v in best.items() if g >= k + 1)


# --- the tail LP: failures ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["iteration_limit", "cutoff", "infeasible"])
def test_a_tail_solve_that_is_not_optimal_gives_no_bound(monkeypatch, status):
    """Failure: any status but ``optimal`` returns None, and the split reports the side as ``lp_failed``."""
    real = CoverLP.solve

    def solve(self, **kw):
        res = real(self, **kw)
        if self._name == "tail LP":
            object.__setattr__(res, "status", status)
        return res

    monkeypatch.setattr(CoverLP, "solve", solve)
    pool, k = _arm(*FREE)
    assert columns._tail_lp(pool, np.arange(len(pool)), k, Fraction(3)) is None
    root = columns.root_lp(pool, k)
    z, rows = _start(pool, root, k, FREE[2])
    out = columns._search_from(pool, root, k, FREE[2], 10**8, z, rows, count_split=True)
    assert out["count_split_tail"] == "lp_failed" and out["search"] == "proved"


def test_an_engine_error_in_the_tail_lp_propagates(monkeypatch):
    """Failure: an error the engine raises reaches the caller as raised."""
    def broken(self, **kw):
        raise MlsynthEstimationError("the basis could not be refactored")

    monkeypatch.setattr(CoverLP, "solve", broken)
    pool, k = _arm(*FREE)
    with pytest.raises(MlsynthEstimationError, match="could not be refactored"):
        columns._tail_lp(pool, np.arange(len(pool)), k, Fraction(3))


@pytest.mark.parametrize("bad", ["yes", 1, 0, None, 1.0])
@pytest.mark.parametrize("numba", [True, False])
def test_a_tail_verbose_that_is_not_a_bool_raises(monkeypatch, bad, numba):
    """Failure: ``verbose`` is checked before any LP, with the engine or without it."""
    monkeypatch.setattr(columns, "_NUMBA", numba)
    made = _counting(monkeypatch)
    pool, k = _arm(0, 8, 2)
    with pytest.raises(MlsynthConfigError, match="verbose must be True or False"):
        columns._tail_lp(pool, np.arange(len(pool)), k, Fraction(3), verbose=bad)
    assert made == []


# --- the tail LP: without numba -------------------------------------------------------------------------------------

def test_without_numba_the_scipy_tail_lp_runs(monkeypatch):
    """Unit: without numba the engine is plain Python, so the tail keeps the scipy LP: no engine LP is made, and
    the bound is the engine's to rounding."""
    pool, k = _arm(*FREE)
    cols = np.arange(len(pool))
    cut = Fraction(float(pool.cost.sum()))
    engine, _ = columns._tail_lp(pool, cols, k, cut)
    monkeypatch.setattr(columns, "_NUMBA", False)
    made = _counting(monkeypatch)
    calls, real = [], columns._linprog

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(columns, "_linprog", spy)
    bound, rc = columns._tail_lp(pool, cols, k, cut, verbose=True)
    assert made == [] and len(calls) == 1
    assert float(bound) == pytest.approx(float(engine), rel=1e-9)
    assert np.asarray(rc[cols]).shape == cols.shape


def test_without_numba_a_scipy_tail_lp_with_no_optimum_gives_no_bound(monkeypatch):
    """Failure: a scipy result that is not optimal returns None."""
    monkeypatch.setattr(columns, "_NUMBA", False)
    pool, k = _arm(*FREE)
    fail = type("R", (), {"status": 2})()
    monkeypatch.setattr(columns, "_linprog", lambda *a, **kw: fail)
    assert columns._tail_lp(pool, np.arange(len(pool)), k, Fraction(1)) is None


# --- the tail LP: properties ----------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(2, 10), Q=st.integers(1, 3), share=st.floats(0.0, 1.0),
       cut=st.sampled_from(["zero", "low", "every", "huge", "negative"]),
       levels=st.sampled_from([0.0, 5.0, 1e6]), twins=st.booleans())
def test_property_the_tail_bound_is_the_elastic_value_and_below_every_design(seed, n, Q, share, cut, levels, twins):
    """Property: over any subset of the groups (none among them), any cutoff, panels at levels up to a million and
    with twin markets, the engine's tail LP has a bound exactly where scipy's elastic LP has an optimum; the bound
    is that LP's value to rounding and never above it; and it is at most the cost, in rationals, of every design
    of at least k + 1 groups by those groups."""
    assume(columns.feasible(n, Q, 1))
    pool, k = _arm(seed, n, Q, levels=levels, twins=twins and n >= 3)
    cols = np.flatnonzero(np.random.default_rng(seed).random(len(pool)) < share)
    c = {"zero": Fraction(0), "low": Fraction(float(pool.cost.min())), "every": Fraction(float(pool.cost.sum())),
         "huge": Fraction(10) ** 400, "negative": -Fraction(float(pool.cost.sum()))}[cut]
    out = columns._tail_lp(pool, cols, k, c)
    want = _elastic(pool, cols, k, c)
    best = _by_count(pool.members[cols], pool.cost_lo[cols], n)
    assert (out is None) == (want.status != 0)
    if out is None:
        assert not best                                    # no exact cover by the groups, of any count
        return
    size = float(np.abs(pool.cost[cols]).sum()) + columns._slack_price(c) * (k + 1.0)
    assert float(out[0]) == pytest.approx(want.fun, rel=1e-7, abs=1e-9 * size)
    assert float(out[0]) <= want.fun + 1e-9 * size
    assert all(out[0] <= v for g, v in best.items() if g >= k + 1)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 10), Q=st.integers(1, 3), share=st.floats(0.3, 1.0),
       bad=st.one_of(st.none(), st.integers(), st.text(max_size=3), st.floats(allow_nan=True)))
def test_property_a_tail_lp_takes_a_bool_or_raises(seed, n, Q, share, bad):
    """Property: every ``verbose`` that is not a bool raises the configuration error, whatever the groups."""
    assume(columns.feasible(n, Q, 1))
    pool, k = _arm(seed, n, Q)
    cols = np.flatnonzero(np.random.default_rng(seed).random(len(pool)) < share)
    with pytest.raises(MlsynthConfigError, match="verbose must be True or False"):
        columns._tail_lp(pool, cols, k, Fraction(1), verbose=bad)


# --- the clique rounds: smoke ---------------------------------------------------------------------------------------

def test_smoke_the_clique_rounds_solve_on_the_engine(monkeypatch):
    """Smoke: the rounds run on one engine LP and no scipy call, and find cliques."""
    _no_scipy(monkeypatch)
    made = _counting(monkeypatch)
    pool, k, keep, n = _cliqued()
    cliques = columns._separate_cliques(pool, keep, k)
    assert len(cliques) > 0 and all(len(K) >= 2 for K in cliques)
    assert len(made) == 1 and made[0].kwargs == {"verbose": False, "name": "clique LP"}


# --- the clique rounds: one LP kept ---------------------------------------------------------------------------------

def test_the_clique_rounds_keep_one_lp(monkeypatch):
    """Unit: one LP for every round. It holds the kept groups at their scaled costs from the start; each round
    solves it and adds its new cliques as rows; every solve after the first is a dual one from the kept basis."""
    made = _counting(monkeypatch)
    pool, k, keep, n = _cliqued()
    cliques = columns._separate_cliques(pool, keep, k)
    (lp,) = made
    assert lp.args == (n, float(k), pool.members.shape[1])
    ((mem, cost, kw),) = lp.added
    scale = columns.mip._cost_scale(pool.cost[keep])
    assert np.array_equal(mem, pool.members[keep]) and np.array_equal(cost, pool.cost[keep] * scale) and kw == {}
    assert lp.events[0] == "columns" and lp.events[1] == "solve"
    assert 2 <= len(lp.results) <= columns.CLIQUE_ROUNDS
    assert lp.events[1:] == (["solve", "rows"] * len(lp.results))[:len(lp.events) - 1]
    assert lp.results[0].cold and all(r.status == "optimal" for r in lp.results)
    assert all(r.method == "dual" and not r.cold for r in lp.results[1:])
    assert sum(len(c) for c, _, _ in lp.rows) == len(cliques) and lp.n_rows == n + 1 + len(cliques)


def test_each_clique_is_a_row_of_ones_over_its_groups_with_bound_one(monkeypatch):
    """Unit: a clique enters as the row ``sum of its groups <= 1``, a one on each of its groups and nothing else,
    in the order the cliques are returned."""
    made = _counting(monkeypatch)
    pool, k, keep, n = _cliqued()
    keep = keep[keep % 5 != 2]                          # a subset: the rows index the kept groups, not the pool
    cliques = columns._separate_cliques(pool, keep, k)
    rows = made[0].rows
    assert len(cliques) > 0
    coef = np.concatenate([c for c, _, _ in rows])
    assert all(np.isneginf(lo).all() and (up == 1.0).all() for _, lo, up in rows)
    assert coef.shape == (len(cliques), keep.size) and set(np.unique(coef)) == {0.0, 1.0}
    for row, K in zip(coef, cliques):
        assert np.array_equal(keep[row == 1.0], K)


def test_each_clique_cuts_off_the_point_it_was_separated_from(monkeypatch):
    """Unit: a round's point satisfies every clique of the rounds before it, and violates each clique the round
    adds."""
    made = _counting(monkeypatch)
    pool, k, keep, n = _cliqued()
    columns._separate_cliques(pool, keep, k)
    lp = made[0]
    before = np.zeros((0, keep.size))
    for res, (coef, _, _) in zip(lp.results, lp.rows):
        assert (before @ res.x <= 1.0 + 1e-7).all()
        assert (coef @ res.x > 1.0 + 1e-9).all()
        before = np.concatenate([before, coef])
    if len(lp.results) > len(lp.rows):                  # the round that found no new clique
        assert (before @ lp.results[-1].x <= 1.0 + 1e-7).all()


def test_each_rounds_value_is_the_lp_with_the_cliques_so_far(monkeypatch):
    """Unit: the kept LP is, at every round, the LP over the kept groups with the cliques found so far: scipy's
    value for that program, rebuilt from nothing, is the engine's. The value does not fall from round to round."""
    made = _counting(monkeypatch)
    pool, k, keep, n = _cliqued()
    cliques = columns._separate_cliques(pool, keep, k)
    lp = made[0]
    held = np.cumsum([0] + [len(c) for c, _, _ in lp.rows])
    values = []
    for r, res in enumerate(lp.results):
        want, _, _ = columns._lp(pool, keep, np.arange(n), k, list(cliques[:held[min(r, len(held) - 1)]]))
        assert res.objective == pytest.approx(want.fun, rel=1e-9)
        values.append(res.objective)
    assert all(b >= a * (1 - 1e-12) for a, b in zip(values, values[1:])) and values[-1] > values[0]


def test_the_clique_rounds_stop_at_their_limit(monkeypatch):
    """Unit: ``rounds`` caps the LP solves, and one round returns only its own cliques."""
    made = _counting(monkeypatch)
    pool, k, keep, n = _cliqued()
    one = columns._separate_cliques(pool, keep, k, rounds=1)
    assert len(made[0].results) == 1 and len(made[0].rows) == 1 and len(one) == len(made[0].rows[0][0])
    two = columns._separate_cliques(pool, keep, k, rounds=2)
    assert len(made[1].results) == 2 and len(two) >= len(one)
    assert all(np.array_equal(a, b) for a, b in zip(one, two))


def test_the_clique_rounds_are_the_same_on_every_call():
    """Unit: the LP is built from nothing each call, so two calls return the same cliques."""
    pool, k, keep, n = _cliqued()
    a, b = columns._separate_cliques(pool, keep, k), columns._separate_cliques(pool, keep, k)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


# --- the clique rounds: the log (invariant 10) ----------------------------------------------------------------------

def test_the_clique_rounds_are_silent_by_default(caplog):
    """Unit: without ``verbose`` no record is emitted at any level."""
    caplog.set_level(logging.DEBUG)
    pool, k, keep, n = _cliqued()
    columns._separate_cliques(pool, keep, k)
    assert [r for r in caplog.records if r.name in (ENGINE, columns.__name__)] == []


def test_the_clique_rounds_log_every_iteration_and_every_round(caplog, monkeypatch):
    """Unit: with ``verbose`` the engine logs one INFO line an iteration under the LP's name, and the rounds one
    line each, carrying the round, the kept groups, the LP's value, the cliques the round adds and the cliques in
    all; the logged rounds return the silent rounds' cliques."""
    made = _counting(monkeypatch)
    caplog.set_level(logging.INFO)
    pool, k, keep, n = _cliqued()
    quiet = columns._separate_cliques(pool, keep, k)
    assert _iteration_lines(caplog, "clique LP") == [] and _round_lines(caplog) == []
    loud = columns._separate_cliques(pool, keep, k, verbose=True)
    lp = made[1]
    lines = _iteration_lines(caplog, "clique LP")
    assert len(lines) == sum(r.iterations for r in lp.results) > 0
    assert all(r.levelno == logging.INFO for r in lines)
    rounds = _round_lines(caplog)
    assert len(rounds) == len(lp.results) and all(r.levelno == logging.INFO for r in rounds)
    new = [len(c) for c, _, _ in lp.rows] + [0] * (len(lp.results) - len(lp.rows))
    scale = columns.mip._cost_scale(pool.cost[keep])
    assert [(r.args[0], r.args[1], r.args[3], r.args[4]) for r in rounds] == [
        (i + 1, f"{keep.size:,}", new[i], int(np.sum(new[:i + 1]))) for i in range(len(new))]
    assert [r.args[2] for r in rounds] == [res.objective / scale for res in lp.results]
    assert len(quiet) == len(loud) and all(np.array_equal(a, b) for a, b in zip(quiet, loud))


def test_the_reoptimised_search_passes_its_verbose_to_the_clique_rounds(monkeypatch):
    """Unit: the re-optimised search's ``verbose`` reaches the clique rounds, through the gated search and the
    window search, and the default is off."""
    seen, real = [], columns._separate_cliques

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(columns, "_separate_cliques", spy)
    monkeypatch.setattr(columns, "_reopt_budget", lambda *a, **kw: 0)        # the plain stage places no node
    pool, k = _arm(4, 12, 2)
    root = columns.root_lp(pool, k)
    keep = np.arange(len(pool))
    for search in (columns._search_reopt, columns._search_gated, columns._search_window):
        search(pool, root, keep, k, 2, np.inf, 10**7)
        search(pool, root, keep, k, 2, np.inf, 10**7, verbose=True)
    assert seen == [{"verbose": False}, {"verbose": True}] * 3


def test_the_exact_solve_passes_its_verbose_to_the_clique_rounds(caplog, monkeypatch):
    """Unit: with the window search on (it is off by default) and its plain stage given no node,
    ``solve_exact(verbose=True)`` carries the clique LP's lines, and the default carries none."""
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 20_000_000)
    monkeypatch.setattr(columns, "_reopt_budget", lambda *a, **kw: 0)
    caplog.set_level(logging.INFO)
    Y = _panel(7, 16, 20)
    _, d = columns.solve_exact(np.arange(16), Y, 2)
    assert d["window_search"] != "off"
    assert _iteration_lines(caplog, "clique LP") == [] and _round_lines(caplog) == []
    columns.solve_exact(np.arange(16), Y, 2, verbose=True)
    assert len(_iteration_lines(caplog, "clique LP")) > 0 and len(_round_lines(caplog)) > 0


# --- the clique rounds: edge cases ----------------------------------------------------------------------------------

def test_groups_that_cover_no_design_separate_no_clique(monkeypatch):
    """Edge: every market is in a group, but no fractional cover exists: the LP is infeasible at the first round
    and no clique is returned."""
    made = _counting(monkeypatch)
    pool, k = _arm(0, 6, 1)
    keep = np.flatnonzero((pool.members == 0).any(axis=1) | (pool.members == 1).any(axis=1))
    held = np.zeros(6, dtype=bool)
    held[pool.members[keep][pool.members[keep] >= 0]] = True
    assert held.all()
    assert columns._separate_cliques(pool, keep, k) == ()
    assert [r.status for r in made[0].results] == ["infeasible"]


def test_an_integral_point_separates_no_clique(monkeypatch):
    """Edge: an arm of four markets in pairs has an integral LP; one solve, no row."""
    made = _counting(monkeypatch)
    pool, k = _arm(0, 4, 1)
    assert columns._separate_cliques(pool, np.arange(len(pool)), k) == ()
    assert len(made[0].results) == 1 and made[0].rows == []


@pytest.mark.parametrize("rounds", [0, -1])
def test_no_round_makes_no_lp(monkeypatch, rounds):
    """Edge: with no round, no group or a market in no group, no LP is made."""
    made = _counting(monkeypatch)
    pool, k, keep, n = _cliqued()
    assert columns._separate_cliques(pool, keep, k, rounds=rounds) == ()
    assert columns._separate_cliques(pool, keep[:0], k) == ()
    assert columns._separate_cliques(pool, np.flatnonzero(~(pool.members == 0).any(axis=1)), k) == ()
    assert made == []


# --- the clique rounds: failures ------------------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["iteration_limit", "infeasible"])
def test_a_round_that_is_not_optimal_ends_the_rounds_with_the_cliques_so_far(monkeypatch, status):
    """Failure: a round whose LP has no optimum adds nothing and ends the rounds; the earlier rounds' cliques are
    returned, each one valid on its own."""
    pool, k, keep, n = _cliqued()
    first = columns._separate_cliques(pool, keep, k, rounds=1)
    real, calls = CoverLP.solve, []

    def solve(self, **kw):
        res = real(self, **kw)
        calls.append(1)
        if len(calls) == 2:
            object.__setattr__(res, "status", status)
        return res

    monkeypatch.setattr(CoverLP, "solve", solve)
    got = columns._separate_cliques(pool, keep, k)
    assert len(calls) == 2
    assert len(got) == len(first) > 0 and all(np.array_equal(a, b) for a, b in zip(got, first))


def test_an_engine_error_in_the_clique_rounds_propagates(monkeypatch):
    """Failure: an error the engine raises reaches the caller as raised."""
    def broken(self, **kw):
        raise MlsynthEstimationError("the basis could not be refactored")

    monkeypatch.setattr(CoverLP, "solve", broken)
    pool, k, keep, n = _cliqued()
    with pytest.raises(MlsynthEstimationError, match="could not be refactored"):
        columns._separate_cliques(pool, keep, k)


@pytest.mark.parametrize("bad", ["yes", 1, 0, None, 1.0])
@pytest.mark.parametrize("numba", [True, False])
def test_a_clique_verbose_that_is_not_a_bool_raises(monkeypatch, bad, numba):
    """Failure: ``verbose`` is checked before any LP, with the engine or without it, and with no round to run."""
    monkeypatch.setattr(columns, "_NUMBA", numba)
    made = _counting(monkeypatch)
    pool, k = _arm(0, 8, 2)
    for rounds in (None, 0):
        with pytest.raises(MlsynthConfigError, match="verbose must be True or False"):
            columns._separate_cliques(pool, np.arange(len(pool)), k, rounds=rounds, verbose=bad)
    assert made == []


# --- the clique rounds: without numba -------------------------------------------------------------------------------

def test_without_numba_the_scipy_clique_lp_runs(caplog, monkeypatch):
    """Unit: without numba the rounds keep the scipy LP, rebuilt each round: no engine LP is made, the cliques are
    cliques of the kept groups, and ``verbose`` still logs a line a round."""
    monkeypatch.setattr(columns, "_NUMBA", False)
    made = _counting(monkeypatch)
    calls, real = [], columns._lp

    def spy(pool_, cols, units, kk, cliques):
        calls.append(len(cliques))
        return real(pool_, cols, units, kk, cliques)

    monkeypatch.setattr(columns, "_lp", spy)
    caplog.set_level(logging.INFO)
    pool, k, keep, n = _cliqued()
    cliques = columns._separate_cliques(pool, keep, k, verbose=True)
    assert made == [] and len(calls) >= 2 and calls[0] == 0 and calls == sorted(calls)
    assert len(cliques) >= calls[-1] > 0
    for K in cliques:
        sets = [set(int(u) for u in pool.members[j] if u >= 0) for j in K]
        assert all(a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    assert len(_round_lines(caplog)) == len(calls) and _iteration_lines(caplog, "clique LP") == []


def test_without_numba_a_scipy_clique_lp_with_no_optimum_ends_the_rounds(monkeypatch):
    """Failure: a scipy LP with no optimum ends the rounds with no clique."""
    monkeypatch.setattr(columns, "_NUMBA", False)
    monkeypatch.setattr(columns, "_lp", lambda *a, **kw: (None, [], 1.0))
    pool, k, keep, n = _cliqued()
    assert columns._separate_cliques(pool, keep, k) == ()


# --- the clique rounds: properties ----------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 12), Q=st.integers(1, 3), share=st.floats(0.5, 1.0),
       rounds=st.integers(0, 4), levels=st.sampled_from([0.0, 5.0, 1e6]), numba=st.booleans())
@example(seed=45, n=4, Q=1, share=0.5, rounds=0, levels=0.0, numba=False)       # none of the six groups is kept
@example(seed=45, n=4, Q=1, share=0.5, rounds=3, levels=0.0, numba=True)
def test_property_the_cliques_are_valid_and_tighten_the_lp(seed, n, Q, share, rounds, levels, numba):
    """Property: over arms, subsets of the groups, round limits and panel levels, with the engine and without it,
    every clique returned is a set of two or more kept groups that meet pairwise, no clique is returned twice,
    and the LP with the cliques (scipy, from nothing) is at least the LP without them and at most the cost of
    every design by the kept groups; where the cliques leave that LP no point, the kept groups hold no design.
    A subset that keeps no group has no clique and no design, and no LP to compare: scipy refuses a program with
    no variable, and the rounds return before they build one."""
    assume(columns.feasible(n, Q, 1))
    pool, k = _arm(seed, n, Q, levels=levels)
    keep = np.flatnonzero(np.random.default_rng(seed).random(len(pool)) < share)
    saved = columns._NUMBA
    columns._NUMBA = numba
    try:
        cliques = columns._separate_cliques(pool, keep, k, rounds=rounds)
    finally:
        columns._NUMBA = saved
    if rounds == 0 or keep.size == 0:
        assert cliques == ()
    if keep.size == 0:
        assert not _by_count(pool.members[keep], pool.cost[keep], n)
        return
    kept = set(keep.tolist())
    keys = [tuple(K.tolist()) for K in cliques]
    assert len(set(keys)) == len(keys)
    for K in cliques:
        assert len(K) >= 2 and set(K.tolist()) <= kept
        sets = [set(int(u) for u in pool.members[j] if u >= 0) for j in K]
        assert all(a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    plain, _, scale = columns._lp(pool, keep, np.arange(n), k, [])
    cut, _, _ = columns._lp(pool, keep, np.arange(n), k, list(cliques))
    best = _by_count(pool.members[keep], pool.cost[keep], n)
    designs = [v for g, v in best.items() if g >= k]
    if plain is None:
        assert cliques == () and not designs
        return
    if cut is None:                                     # the cliques cut off every fractional cover
        assert not designs
        return
    assert cut.fun >= plain.fun * (1 - 1e-9) - 1e-9
    if designs:
        assert cut.fun / scale <= float(min(designs)) * (1 + 1e-9) + 1e-9


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(6, 14), Q=st.integers(1, 2), share=st.floats(0.6, 1.0))
def test_property_the_kept_lp_is_the_rebuilt_lp_at_every_round(seed, n, Q, share):
    """Property: at every round the engine's kept LP has the value of the LP rebuilt from nothing with the cliques
    found so far (scipy), each new clique is violated by the round's point, and the point satisfies the cliques
    before it."""
    assume(columns.feasible(n, Q, 1))
    pool, k = _arm(seed, n, Q)
    keep = np.flatnonzero(np.random.default_rng(seed).random(len(pool)) < share)
    made, real = [], columns.CoverLP

    class Counting(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.rows, self.results = [], []
            made.append(self)

        def add_rows(self, coef, lower, upper):
            self.rows.append(np.array(coef, dtype=float))
            return super().add_rows(coef, lower, upper)

        def solve(self, **kw):
            self.results.append(super().solve(**kw))
            return self.results[-1]

    columns.CoverLP = Counting
    try:
        cliques = columns._separate_cliques(pool, keep, k)
    finally:
        columns.CoverLP = real
    if not made:
        assert cliques == ()
        return
    lp = made[0]
    held = np.cumsum([0] + [len(c) for c in lp.rows])
    before = np.zeros((0, keep.size))
    for r, res in enumerate(lp.results):
        want, _, _ = columns._lp(pool, keep, np.arange(n), k, list(cliques[:held[min(r, len(held) - 1)]]))
        assert (want is None) == (res.status != "optimal")
        if want is None:
            continue
        assert res.objective == pytest.approx(want.fun, rel=1e-7, abs=1e-9)
        assert (before @ res.x <= 1.0 + 1e-7).all()
        if r < len(lp.rows):
            assert (lp.rows[r] @ res.x > 1.0 + 1e-9).all()
            before = np.concatenate([before, lp.rows[r]])
