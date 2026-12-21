"""PANGEO's root LP runs on the library's own simplex, one LP for the whole column generation.

:func:`columns.root_lp` (the stored pool) and :func:`streamed.stream_root` (past the column limit) solve the root LP
by column generation. Each round's master was a ``scipy.optimize.linprog`` call: the constraint matrix rebuilt and
HiGHS started from nothing, eleven times on a 60-market arm. Both now keep one
:class:`mlsynth.utils.solvers.cover_simplex.CoverLP`. A round adds its entering groups to the LP already solved, the
point it holds stays feasible, and the primal iteration continues from the basis it stopped at (CLAUDE.md invariant
12: compute once). With ``verbose`` the LP logs one line an iteration while it runs, and the column generation one
line a round (invariant 10); without it nothing is emitted.

Another solver stops at another optimal vertex, so the multipliers are not HiGHS's. What does not depend on the vertex
is checked here: the LP value against ``scipy`` on the same columns (``scipy`` is the oracle, not the solver), the
bound against the brute-force optimum, optimality over every group, and the returned point against the rows.
Without numba the engine would run as plain Python, so there the ``scipy`` master stays.
"""
from __future__ import annotations

import json
import logging
import pathlib

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy.optimize import linprog

from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns, streamed
from mlsynth.utils.solvers import cover_simplex
from mlsynth.utils.solvers.cover_simplex import CoverLP

ENGINE = cover_simplex.__name__
FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "pangeo" / "root_master_solve_error.json"


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q, min_pairs=1, T=12):
    Y = _panel(seed, n, T)
    return columns.score_columns(np.arange(n), Y, Q), columns.min_groups(n, Q, min_pairs), Y


def _full_lp(members, cost, n, k):
    """The LP over the given groups with the count row, by scipy: the oracle the engine's value is held to."""
    r, c = np.nonzero(members >= 0)
    A = sp.csr_matrix((np.ones(r.size), (members[r, c], r)), shape=(n, len(cost)))
    return linprog(cost, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, len(cost))), b_ub=[-float(k)], bounds=(0, 1),
                   method="highs", options={"presolve": False})


def _brute_opt(pool, n, k):
    best = np.inf
    rows = [tuple(int(p) for p in r if p >= 0) for r in pool.members]
    by_first = {}
    for j, r in enumerate(rows):
        by_first.setdefault(r[0], []).append(j)

    def go(left, acc, count):
        nonlocal best
        if acc >= best:
            return
        if not left:
            if count >= k:
                best = acc
            return
        for j in by_first.get(min(left), []):
            if set(rows[j]) <= left:
                go(left - set(rows[j]), acc + pool.cost[j], count + 1)

    go(set(range(n)), 0.0, 0)
    return best


def _no_scipy(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("the root LP called scipy.optimize.linprog")

    monkeypatch.setattr(columns, "linprog", refuse)


def _counting(monkeypatch, module):
    """Replace ``module.CoverLP`` by a subclass that records every LP made, the columns added and each solve."""
    made = []

    class Counting(CoverLP):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.added, self.results, self.kwargs = [], [], kw
            made.append(self)

        def add_columns(self, members, cost, **kw):
            self.added.append(np.array(members, dtype=np.int64, copy=True))
            return super().add_columns(members, cost, **kw)

        def solve(self, **kw):
            res = super().solve(**kw)
            self.results.append(res)
            return res

    monkeypatch.setattr(module, "CoverLP", Counting)
    return made


def _coverage(root, n):
    """Each market's total weight under the returned point, and the point's group count."""
    cover = np.zeros(n)
    for row, x in zip(root.primal_members, root.primal_x):
        cover[[int(u) for u in row if u >= 0]] += x
    return cover, float(np.sum(root.primal_x))


def _iteration_lines(caplog):
    return [r for r in caplog.records if r.name == ENGINE and (" primal it " in r.getMessage()
                                                               or " dual it " in r.getMessage())]


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_the_stored_root_solves_on_the_engine(monkeypatch):
    """Smoke: the stored root LP returns a finite bound and multipliers with scipy's linprog out of reach."""
    _no_scipy(monkeypatch)
    pool, k, _ = _arm(3, 14, 2)
    root = columns.root_lp(pool, k)
    assert isinstance(root, columns.RootLP)
    assert np.isfinite(root.bound) and np.isfinite(root.lp_value) and np.isfinite(root.pi).all()
    assert root.rounds >= 1 and root.sigma >= 0.0


def test_smoke_the_streamed_root_solves_on_the_engine(monkeypatch):
    """Smoke: the streamed root LP returns a finite bound and multipliers with scipy's linprog out of reach."""
    _no_scipy(monkeypatch)
    Y = _panel(3, 14)
    root = streamed.stream_root(streamed.Scorer(np.arange(14), Y, 2), columns.min_groups(14, 2, 1))
    assert np.isfinite(root.bound) and np.isfinite(root.lp_value) and np.isfinite(root.pi).all()
    assert root.rounds >= 1 and root.sigma >= 0.0


# --- one LP for the whole column generation -----------------------------------------------------------------------

@pytest.mark.parametrize("seed,n,Q", [(0, 24, 2), (1, 30, 2), (2, 16, 3)])
def test_the_stored_root_keeps_one_lp(monkeypatch, seed, n, Q):
    """Unit (invariant 12): one LP is made, it is solved once a round, every column enters it once, and only the
    first solve starts from the slack basis."""
    made = _counting(monkeypatch, columns)
    pool, k, _ = _arm(seed, n, Q)
    root = columns.root_lp(pool, k)
    assert root.rounds >= 2, "the fixture must take more than one round to say anything"
    assert len(made) == 1
    lp = made[0]
    assert len(lp.results) == root.rounds
    assert len(lp.added) == root.rounds                      # the first columns, then one batch a later round
    rows = np.concatenate(lp.added)
    assert len(rows) == root.pool_size == lp.n_columns
    assert len({tuple(r) for r in rows.tolist()}) == len(rows)
    assert lp.results[0].cold and not any(r.cold for r in lp.results[1:])
    assert all(r.dual_iterations == 0 for r in lp.results[1:])   # added columns keep the point feasible


@pytest.mark.parametrize("seed,n,Q", [(3, 12, 2), (1, 16, 2), (2, 10, 3), (5, 18, 2)])
def test_each_round_adds_the_least_reduced_costs_at_its_multipliers(monkeypatch, seed, n, Q):
    """Unit: the LP starts with the seed partition and the SEED_PER_UNIT * n cheapest groups, and each later round
    adds the BATCH_PER_UNIT * n groups outside it of least reduced cost at the multipliers the solve before
    returned, ties by row (:func:`columns._price_numpy` is the oracle). Each arm has a round with more entering
    groups than its batch, so the choice is seen."""
    made = _counting(monkeypatch, columns)
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 24)).cumsum(axis=1) + 50.0 * rng.normal(size=(n, 1))
    pool, k = columns.score_columns(np.arange(n), Y, Q), columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    lp, = made
    cost = pool.cost * root.cost_scale
    row_of = {tuple(r): j for j, r in enumerate(pool.members.tolist())}
    added = [np.array([row_of[tuple(r)] for r in batch.tolist()]) for batch in lp.added]
    first = np.zeros(len(pool), dtype=bool)
    first[[columns.column_index(g, n) for g in columns.seed_partition(n)]] = True
    first[np.argpartition(cost, columns.SEED_PER_UNIT * n - 1)[:columns.SEED_PER_UNIT * n]] = True
    assert np.array_equal(added[0], np.flatnonzero(first))
    in_pool, chose = first, False
    for res, batch in zip(lp.results, added[1:] + [np.zeros(0, dtype=int)]):
        sigma = max(res.sigma, 0.0)
        every, _ = columns._price_numpy(pool.members, cost, res.pi, sigma, in_pool, -root.price_tol, len(pool))
        want, _ = columns._price_numpy(pool.members, cost, res.pi, sigma, in_pool, -root.price_tol,
                                       columns.BATCH_PER_UNIT * n)
        chose |= every.size > want.size
        assert np.array_equal(batch, np.sort(want))
        in_pool[batch] = True
    assert chose and np.array_equal(np.flatnonzero(in_pool), root.master_columns)


@pytest.mark.parametrize("seed,n,Q", [(0, 24, 2), (2, 16, 3)])
def test_the_streamed_root_keeps_one_lp(monkeypatch, seed, n, Q):
    """Unit (invariant 12): the streamed root makes one LP, solves it once a round and scores each group once."""
    made = _counting(monkeypatch, streamed)
    Y = _panel(seed, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    scored = []
    real = sc.score
    monkeypatch.setattr(sc, "score", lambda rows: scored.extend(rows) or real(rows))
    root = streamed.stream_root(sc, columns.min_groups(n, Q, 1))
    assert root.rounds >= 2, "the fixture must take more than one round to say anything"
    assert len(made) == 1
    lp = made[0]
    assert len(lp.results) == root.rounds
    rows = np.concatenate(lp.added)
    assert len(rows) == root.pool_size == lp.n_columns
    assert len({tuple(r) for r in rows.tolist()}) == len(rows)
    assert len(scored) == len(set(scored)) == root.pool_size  # no group's cost is computed twice
    assert lp.results[0].cold and not any(r.cold for r in lp.results[1:])


# --- the LP it solves ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n,Q,min_pairs", [(10, 2, 1), (10, 2, 5), (12, 3, 2), (12, 3, 6), (9, 2, 3)])
def test_the_stored_root_is_the_lp_over_every_group(n, Q, min_pairs):
    """Unit: the value is the full LP's (scipy, every group, the count row at k), the bound sits at or below it,
    and at the multipliers returned no group outside the LP prices below the tolerance. A group of the LP at its
    upper bound of one can: the bound counts it (:func:`columns.lagrangian_bound`)."""
    pool, k, _ = _arm(11, n, Q, min_pairs)
    full = _full_lp(pool.members, pool.cost, n, k)
    root = columns.root_lp(pool, k)
    scale = max(1.0, abs(full.fun))
    assert root.lp_value == pytest.approx(full.fun, rel=1e-9, abs=1e-9)
    assert full.fun - 1e-7 * scale <= root.bound <= root.lp_value + 1e-9 * scale
    assert np.isin(np.flatnonzero(root.reduced_costs < -1e-7 * scale), root.master_columns).all()


@pytest.mark.parametrize("n,Q,min_pairs", [(10, 2, 1), (10, 2, 5), (12, 3, 2), (9, 2, 3)])
def test_the_stored_root_returns_the_point_of_its_columns(n, Q, min_pairs):
    """Unit: the returned point is the LP's. It covers each market once, holds at least k groups, costs the LP
    value, and its columns are the pool rows named, in order."""
    pool, k, _ = _arm(5, n, Q, min_pairs)
    root = columns.root_lp(pool, k)
    cover, count = _coverage(root, n)
    assert np.allclose(cover, 1.0, atol=1e-7)
    assert count >= k - 1e-7
    cols = np.asarray(root.master_columns)
    assert cols.size == root.pool_size and np.all(np.diff(cols) > 0)
    index = {tuple(int(u) for u in pool.members[j] if u >= 0): j for j in cols}
    rows = [index[tuple(int(u) for u in row if u >= 0)] for row in root.primal_members]   # KeyError: not a column
    assert float(pool.cost[rows] @ root.primal_x) == pytest.approx(root.lp_value, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("n,Q", [(12, 2), (12, 3)])
def test_the_streamed_root_returns_the_point_of_its_columns(n, Q):
    """Unit: the streamed root's point covers each market once, costs the LP value, and is listed in pool order
    (by size, then by members), the order the stored root lists its support in."""
    Y = _panel(5, n)
    pool = columns.score_columns(np.arange(n), Y, Q)
    k = columns.min_groups(n, Q, 1)
    root = streamed.stream_root(streamed.Scorer(np.arange(n), Y, Q), k)
    cover, count = _coverage(root, n)
    assert np.allclose(cover, 1.0, atol=1e-7) and count >= k - 1e-7
    groups = [tuple(int(u) for u in row if u >= 0) for row in root.primal_members]
    assert groups == sorted(groups, key=lambda g: (len(g), g))
    rows = [columns.column_index(g, n) for g in groups]
    assert float(pool.cost[rows] @ root.primal_x) == pytest.approx(root.lp_value, rel=1e-9, abs=1e-9)
    assert root.lp_value == pytest.approx(_full_lp(pool.members, pool.cost, n, k).fun, rel=1e-9, abs=1e-9)


def test_the_root_is_the_same_on_every_call():
    """Unit: no state survives a call. Two calls give the same doubles."""
    pool, k, Y = _arm(8, 16, 2)
    a, b = columns.root_lp(pool, k), columns.root_lp(pool, k)
    assert np.array_equal(a.pi, b.pi) and a.bound == b.bound and a.rounds == b.rounds
    sa = streamed.stream_root(streamed.Scorer(np.arange(16), Y, 2), k)
    sb = streamed.stream_root(streamed.Scorer(np.arange(16), Y, 2), k)
    assert np.array_equal(sa.pi, sb.pi) and sa.bound == sb.bound and sa.rounds == sb.rounds


# --- the log (invariant 10) ---------------------------------------------------------------------------------------

def test_the_stored_root_is_silent_by_default(caplog):
    """Unit: without ``verbose`` neither the engine nor the column generation emits a record at any level."""
    caplog.set_level(logging.DEBUG)
    pool, k, _ = _arm(0, 24, 2)
    columns.root_lp(pool, k)
    assert [r for r in caplog.records if r.name in (ENGINE, columns.__name__)] == []


def test_the_stored_root_logs_every_iteration(caplog, monkeypatch):
    """Unit: with ``verbose`` the engine logs one INFO line an iteration, and the column generation one a round,
    carrying the round, the groups the LP held at its solve and the groups entering after it."""
    made = _counting(monkeypatch, columns)
    caplog.set_level(logging.INFO)
    pool, k, _ = _arm(0, 24, 2)
    root = columns.root_lp(pool, k, verbose=True)
    lp = made[0]
    lines = _iteration_lines(caplog)
    assert len(lines) == sum(r.iterations for r in lp.results) > 0
    assert all(r.levelno == logging.INFO and r.getMessage().startswith("root LP: ") for r in lines)
    rounds = [r for r in caplog.records if r.name == columns.__name__ and "root LP: round " in r.getMessage()]
    assert len(rounds) == root.rounds >= 2
    assert all(r.levelno == logging.INFO for r in rounds)
    held = np.cumsum([len(b) for b in lp.added])            # the LP's groups at each round's solve
    entering = [len(b) for b in lp.added[1:]] + [0]
    assert [(r.args[0], r.args[1], r.args[3]) for r in rounds] == [
        (i + 1, int(held[i]), entering[i]) for i in range(root.rounds)]


def test_the_log_changes_nothing_the_stored_root_returns(caplog):
    """Unit: the logged solve returns the silent solve's doubles."""
    caplog.set_level(logging.INFO)
    pool, k, _ = _arm(0, 24, 2)
    quiet, loud = columns.root_lp(pool, k), columns.root_lp(pool, k, verbose=True)
    assert np.array_equal(quiet.pi, loud.pi) and quiet.sigma == loud.sigma and quiet.bound == loud.bound
    assert quiet.rounds == loud.rounds and np.array_equal(quiet.primal_x, loud.primal_x)


def test_the_streamed_root_logs_every_iteration(caplog, monkeypatch):
    """Unit: the streamed root is silent by default, and with ``verbose`` logs one INFO line an iteration and one a
    round, carrying the round, the groups the LP held at its solve and the groups entering after it."""
    made = _counting(monkeypatch, streamed)
    caplog.set_level(logging.DEBUG)
    Y = _panel(0, 24)
    k = columns.min_groups(24, 2, 1)
    streamed.stream_root(streamed.Scorer(np.arange(24), Y, 2), k)
    assert [r for r in caplog.records if r.name in (ENGINE, streamed.__name__)] == []
    streamed.stream_root(streamed.Scorer(np.arange(24), Y, 2), k, verbose=True)
    lines = _iteration_lines(caplog)
    assert len(lines) == sum(r.iterations for r in made[1].results) > 0
    assert all(r.getMessage().startswith("streamed root LP: ") for r in lines)
    rounds = [r for r in caplog.records if r.name == streamed.__name__ and "streamed root: round " in r.getMessage()]
    held = np.cumsum([len(b) for b in made[1].added])       # the LP's groups at each round's solve
    entering = [len(b) for b in made[1].added[1:]] + [0]
    assert len(rounds) == len(held) >= 2
    assert [(r.args[0], r.args[1], r.args[3]) for r in rounds] == [
        (i + 1, int(held[i]), entering[i]) for i in range(len(held))]


def test_the_exact_solve_passes_its_verbose_to_the_root(caplog):
    """Unit: ``solve_exact(verbose=True)`` carries the root LP's iteration lines, and the default carries none."""
    caplog.set_level(logging.INFO)
    Y = _panel(4, 16)
    columns.solve_exact(np.arange(16), Y, 2)
    assert _iteration_lines(caplog) == []
    columns.solve_exact(np.arange(16), Y, 2, verbose=True)
    assert len(_iteration_lines(caplog)) > 0


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_a_verbose_that_is_not_a_bool_raises(bad):
    """Failure: the root LP's ``verbose`` is checked, as the engine's is."""
    pool, k, _ = _arm(0, 8, 2)
    with pytest.raises(MlsynthConfigError, match="verbose"):
        columns.root_lp(pool, k, verbose=bad)


# --- edge cases ---------------------------------------------------------------------------------------------------

def test_two_markets_are_one_group():
    """Edge: two markets, one group, one round, and the bound is that group's cost."""
    pool, k, _ = _arm(0, 2, 1)
    root = columns.root_lp(pool, k)
    assert root.rounds == 1 and root.pool_size == 1
    assert root.bound <= pool.cost[0] and root.bound == pytest.approx(pool.cost[0], rel=1e-12)


@pytest.mark.parametrize("Q", [1, 2])
def test_every_count_the_arm_admits(Q):
    """Edge: the count row from slack (k = the fewest groups) to binding (k = n / 2, every group a pair), each
    value the full LP's."""
    n = 10
    pool, _, _ = _arm(2, n, Q)
    low = columns.min_groups(n, Q, 1)
    values = []
    for k in range(low, n // 2 + 1):
        root = columns.root_lp(pool, k)
        assert root.lp_value == pytest.approx(_full_lp(pool.members, pool.cost, n, k).fun, rel=1e-9, abs=1e-9)
        values.append(root.lp_value)
    assert values == sorted(values)                          # a tighter count row never lowers the LP


def test_twin_markets_give_a_zero_bound():
    """Edge: every market has a twin, so the pairs of twins cost nothing: a degenerate LP of value 0."""
    base = _panel(6, 6)
    Y = np.concatenate([base, base])
    pool = columns.score_columns(np.arange(12), Y, 2)
    root = columns.root_lp(pool, columns.min_groups(12, 2, 1))
    assert root.lp_value == pytest.approx(0.0, abs=1e-9)
    assert root.bound <= 1e-12 and root.bound == pytest.approx(0.0, abs=1e-6 * float(np.abs(pool.cost).max()))


def test_the_engine_solves_the_master_highs_presolve_fails_on():
    """Edge: the 98-column, 28-market master on which HiGHS's presolve returns "Solve error"
    (``test_pangeo_lp_presolve_retry.py``) is solved by the engine to the same optimum."""
    fx = json.loads(FIXTURE.read_text())
    width = max(len(c) for c in fx["cols"])
    members = -np.ones((len(fx["cols"]), width), dtype=np.int64)
    for i, c in enumerate(fx["cols"]):
        members[i, : len(c)] = c
    cost = np.array([float.fromhex(x) for x in fx["costs"]])
    lp = CoverLP(fx["n"], float(fx["k"]), width)
    lp.add_columns(members, cost)
    res = lp.solve()
    assert res.status == "optimal"
    assert res.objective == pytest.approx(500943768.66096747, rel=1e-9)


# --- failures -----------------------------------------------------------------------------------------------------

def test_a_count_no_design_meets_is_reported():
    """Failure: more groups asked for than the markets can form. The LP has no point and the root says so."""
    pool, _, _ = _arm(0, 8, 2)
    with pytest.raises(MlsynthEstimationError, match=r"root LP did not solve \(infeasible\)"):
        columns.root_lp(pool, 5)


def test_a_streamed_count_no_design_meets_is_reported():
    """Failure: the streamed root reports an LP without a point the same way."""
    with pytest.raises(MlsynthEstimationError, match=r"root LP did not solve \(infeasible\)"):
        streamed.stream_root(streamed.Scorer(np.arange(8), _panel(0, 8), 2), 5)


@pytest.mark.parametrize("status", ["iteration_limit", "cutoff"])
def test_a_solve_that_is_not_optimal_is_reported(monkeypatch, status):
    """Failure: any status but ``optimal`` raises with the status named; its multipliers are not used."""
    real = CoverLP.solve

    def solve(self, **kw):
        res = real(self, **kw)
        object.__setattr__(res, "status", status)
        return res

    monkeypatch.setattr(CoverLP, "solve", solve)
    pool, k, Y = _arm(0, 8, 2)
    with pytest.raises(MlsynthEstimationError, match=rf"root LP did not solve \({status}\)"):
        columns.root_lp(pool, k)
    with pytest.raises(MlsynthEstimationError, match=rf"root LP did not solve \({status}\)"):
        streamed.stream_root(streamed.Scorer(np.arange(8), Y, 2), k)


def test_an_engine_error_propagates(monkeypatch):
    """Failure: an error the engine raises reaches the caller as raised."""
    def broken(self, **kw):
        raise MlsynthEstimationError("the basis could not be refactored")

    monkeypatch.setattr(CoverLP, "solve", broken)
    pool, k, Y = _arm(0, 8, 2)
    with pytest.raises(MlsynthEstimationError, match="could not be refactored"):
        columns.root_lp(pool, k)
    with pytest.raises(MlsynthEstimationError, match="could not be refactored"):
        streamed.stream_root(streamed.Scorer(np.arange(8), Y, 2), k)


# --- without numba ------------------------------------------------------------------------------------------------

def test_without_numba_the_scipy_master_runs(monkeypatch):
    """Unit: without numba the engine is plain Python, so the root keeps the scipy master: no engine LP is made and
    the value is the full LP's."""
    monkeypatch.setattr(columns, "_NUMBA", False)
    made_c, made_s = _counting(monkeypatch, columns), _counting(monkeypatch, streamed)
    pool, k, Y = _arm(1, 12, 2)
    want = _full_lp(pool.members, pool.cost, 12, k).fun
    root = columns.root_lp(pool, k)
    sroot = streamed.stream_root(streamed.Scorer(np.arange(12), Y, 2), k)
    assert made_c == [] and made_s == []
    assert root.lp_value == pytest.approx(want, rel=1e-9, abs=1e-9)
    assert sroot.lp_value == pytest.approx(want, rel=1e-9, abs=1e-9)


def test_without_numba_verbose_still_logs_the_rounds(caplog, monkeypatch):
    """Unit: the scipy master has no iterations to log; the round lines still appear with ``verbose``."""
    monkeypatch.setattr(columns, "_NUMBA", False)
    caplog.set_level(logging.INFO)
    pool, k, _ = _arm(0, 24, 2)
    root = columns.root_lp(pool, k, verbose=True)
    rounds = [r for r in caplog.records if r.name == columns.__name__ and "root LP: round " in r.getMessage()]
    assert len(rounds) == root.rounds and _iteration_lines(caplog) == []


# --- properties ---------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(2, 9), Q=st.integers(1, 3), min_pairs=st.integers(1, 5),
       levels=st.sampled_from([0.0, 5.0, 1e6]), twins=st.booleans())
def test_property_the_root_is_the_full_lp_and_its_bound_holds(seed, n, Q, min_pairs, levels, twins):
    """Property: on any arm that admits a design (levels from none to 1e6, twin markets or not, any count), the
    stored root's value is the full LP's, its bound is at most every design's cost and at most the LP value, no
    group outside the LP prices below the tolerance, and the returned point covers each market once."""
    if not columns.feasible(n, Q, min_pairs):
        return
    Y = _panel(seed, n, 8, levels)
    if twins and n >= 4:
        Y[n // 2:2 * (n // 2)] = Y[:n // 2]
    pool = columns.score_columns(np.arange(n), Y, Q)
    k = columns.min_groups(n, Q, min_pairs)
    root = columns.root_lp(pool, k)
    full = _full_lp(pool.members, pool.cost, n, k)
    scale = max(1.0, abs(full.fun), float(np.abs(pool.cost).max()))
    assert root.lp_value == pytest.approx(full.fun, rel=1e-8, abs=1e-8 * scale)
    assert root.bound <= root.lp_value + 1e-9 * scale
    assert root.bound <= _brute_opt(pool, n, k) + 1e-9 * scale
    assert np.isin(np.flatnonzero(root.reduced_costs < -1e-7 * scale), root.master_columns).all()
    cover, count = _coverage(root, n)
    assert np.allclose(cover, 1.0, atol=1e-7) and count >= k - 1e-7


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 12), Q=st.integers(1, 3), min_pairs=st.integers(1, 4))
def test_property_the_stored_and_streamed_roots_agree(seed, n, Q, min_pairs):
    """Property: the two roots solve one LP. Their values agree, and each bound is valid for the other's LP."""
    if not columns.feasible(n, Q, min_pairs):
        return
    Y = _panel(seed, n, 8)
    pool = columns.score_columns(np.arange(n), Y, Q)
    k = columns.min_groups(n, Q, min_pairs)
    stored = columns.root_lp(pool, k)
    stream = streamed.stream_root(streamed.Scorer(np.arange(n), Y, Q), k)
    scale = max(1.0, abs(stored.lp_value))
    assert stream.lp_value == pytest.approx(stored.lp_value, rel=1e-8, abs=1e-8 * scale)
    assert stream.bound <= stored.lp_value + 1e-9 * scale and stored.bound <= stream.lp_value + 1e-9 * scale
    assert stream.bound == pytest.approx(stored.bound, rel=1e-6, abs=1e-6 * scale)
