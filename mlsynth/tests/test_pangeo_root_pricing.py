"""The root LP's passes over the whole pool, compiled, held to the numpy forms they replace bit for bit.

Column generation prices every group once a round and adds the BATCH_PER_UNIT * n of least reduced cost
(:func:`columns.root_lp`), and the Lagrangian bound reads every group's rigorous reduced cost once
(:func:`columns._rc_lower`). On a 40-market Q = 3 arm (4.6 million groups, eleven rounds) the numpy forms took 4.1 of
the root LP's 4.3 seconds, HiGHS 0.10, and the root LP takes 0.84 seconds compiled. The compiled passes compute the same doubles in the same order and keep the same
groups, so the root LP's duals, bound, reduced costs and rounds are those of the numpy forms, which stay in the library
for a Python without numba and serve here as the oracle; the rounds are also checked against the numpy loop as it
stood, copied here. Equality is checked on the bits (``-0.0`` and ``0.0`` told apart), on random pools, on pools whose
reduced costs tie exactly, and on pools built to round badly: costs at levels to 1e15 with differences to 1e-9 of them,
multipliers of both signs and of every size.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=float)).view(np.int64)


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(_bits(a), _bits(b))


def _pool(rng, n, width, N, level=1.0, spread=1.0, signs=True):
    """A pool of N groups over n units, each of 2 to ``width`` distinct units padded with -1 at its end, costs at
    ``level`` with differences of ``spread`` of it, and multipliers of both signs (``signs``) on the same scale."""
    members = np.full((N, width), -1, dtype=np.int32)
    for j in range(N):
        m = int(rng.integers(2, min(width, n) + 1))
        members[j, :m] = np.sort(rng.choice(n, size=m, replace=False))
    cost = level * (1.0 + spread * rng.random(N))
    pi = level * (rng.standard_normal(n) if signs else rng.random(n)) / width
    return members, cost, pi


def _price_both(members, cost, pi, sigma, in_pool, tol, keep=None):
    """The numpy pass's and the compiled pass's (rows, reduced costs), every entering group when ``keep`` is None."""
    keep = len(cost) + 5 if keep is None else keep
    return (columns._price_numpy(members, cost, pi, sigma, in_pool, -tol, keep),
            columns._price(members, cost, pi, sigma, in_pool, -tol, keep))


def _arm(seed, n, Q):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 24)).cumsum(axis=1) + 50.0 * rng.normal(size=(n, 1))
    return columns.score_columns(np.arange(n), Y, Q), columns.min_groups(n, Q, 1)


def _rounds_by_hand(pool, k):
    """Column generation as :func:`columns.root_lp` ran it before the compiled pass, line for line: every group priced
    in numpy, the entering groups sorted stably by reduced cost, the BATCH_PER_UNIT * n least added. Returns the
    duals, the rounds, the last master's size, and whether some round had more entering groups than its batch."""
    n = pool.unit_indices.size
    scale = columns.mip._cost_scale(pool.cost)
    cost = pool.cost * scale
    tol = columns._RTOL * max(1.0, float(np.abs(cost).max()))
    in_pool = np.zeros(len(pool), dtype=bool)
    in_pool[[columns.column_index(g, n) for g in columns.seed_partition(n)]] = True
    first = min(len(pool), columns.SEED_PER_UNIT * n)
    in_pool[np.argpartition(cost, first - 1)[:first]] = True
    rounds, chose = 0, False
    while True:
        cols = np.flatnonzero(in_pool)
        pi, sigma, _, _ = columns._master(pool, cols, cost, n, k)
        rounds += 1
        pad = np.append(pi, 0.0)
        rc = cost - max(sigma, 0.0)
        for j in range(pool.members.shape[1]):
            rc = rc - pad[pool.members[:, j]]
        out = np.where(in_pool, np.inf, rc)
        entering = np.flatnonzero(out < -tol)
        if entering.size == 0:
            return pi / scale, rounds, cols.size, chose
        take = min(entering.size, columns.BATCH_PER_UNIT * n)
        chose |= entering.size > take
        in_pool[entering[np.argsort(out[entering], kind="stable")[:take]]] = True


# --- smoke -----------------------------------------------------------------------------------------------------------

def test_smoke_root_lp_solves_a_small_arm():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(14, 20)).cumsum(axis=1)
    pool = columns.score_columns(np.arange(14), Y, 2)
    k = columns.min_groups(14, 2, 1)
    root = columns.root_lp(pool, k)
    assert np.isfinite(root.bound) and np.isfinite(root.pi).all() and root.sigma >= 0.0
    assert root.bound <= root.lp_value * (1 + 1e-9) + 1e-12
    assert root.reduced_costs.shape == (len(pool),) and root.rounds >= 1


# --- unit: the compiled passes are the numpy forms --------------------------------------------------------------------

@pytest.mark.parametrize("level,spread", [(1.0, 1.0), (1e15, 1e-9), (1e-12, 1.0), (3.0, 1e-15)])
@pytest.mark.parametrize("width", [2, 4, 6])
def test_price_is_the_numpy_pass(level, spread, width):
    rng = np.random.default_rng(width)
    members, cost, pi = _pool(rng, 11, width, 400, level, spread)
    in_pool = rng.random(400) < 0.3
    for sigma in (0.0, 0.25 * level, 3.0 * level):
        for tol in (0.0, 1e-9 * level):
            for keep in (1, 3, 40, None):
                want, got = _price_both(members, cost, pi, sigma, in_pool, tol, keep)
                assert _same(want[0], got[0]) and _same(want[1], got[1])


@pytest.mark.parametrize("level,spread", [(1.0, 1.0), (1e15, 1e-9), (1e-12, 1.0), (3.0, 1e-15)])
@pytest.mark.parametrize("width", [2, 4, 6])
def test_rc_lower_is_the_numpy_pass(level, spread, width):
    rng = np.random.default_rng(7 + width)
    members, cost, pi = _pool(rng, 9, width, 300, level, spread)
    pool = columns.ColumnPool(np.arange(9), members, cost, np.zeros(300, np.int32), True, cost * (1 - 1e-12),
                              cost * (1 + 1e-12))
    for sigma in (0.0, 0.5 * level):
        want = columns._rc_lower_numpy(pool, pi, sigma)
        assert _same(columns._rc_lower(pool, pi, sigma), want)
        lo = pool.cost_lo - 0.1 * level
        assert _same(columns._rc_lower(pool, pi, sigma, lo), columns._rc_lower_numpy(pool, pi, sigma, lo))
        rows = np.sort(rng.choice(300, size=40, replace=False))
        got = columns._rc_lower(pool, pi, sigma, lo, rows=rows)
        ref = columns._rc_lower_numpy(pool, pi, sigma, lo, rows=rows)
        assert isinstance(got, columns._Rows) and _same(got.rows, ref.rows) and _same(got.values, ref.values)


def test_a_group_at_the_tolerance_does_not_enter():
    """A group enters only strictly below the tolerance, as the numpy pass's ``out < ntol``."""
    members = np.array([[0, 1], [1, 2]], dtype=np.int32)
    cost = np.array([1.0, 0.5])
    pi = np.array([0.5, 0.5, 0.25])                       # reduced costs 0.0 and -0.25, exactly
    for tol, rows in ((0.0, [1]), (0.25, [])):
        want, got = _price_both(members, cost, pi, 0.0, np.zeros(2, bool), tol)
        assert got[0].tolist() == rows and _same(want[0], got[0]) and _same(want[1], got[1])


def test_price_orders_ties_by_row():
    """Equal reduced costs are taken in order of row, as the stable sort of the numpy pass takes them."""
    members = np.array([[0, 1], [0, 1], [1, 2], [0, 2]], dtype=np.int32)
    cost = np.array([1.0, 1.0, 5.0, 1.0])
    pi = np.array([1.0, 1.0, 1.0])
    for keep, rows in ((None, [0, 1, 3]), (2, [0, 1]), (1, [0])):
        want, got = _price_both(members, cost, pi, 0.0, np.zeros(4, bool), 0.0, keep)
        assert got[0].tolist() == rows and _same(want[0], got[0]) and _same(want[1], got[1])


def test_the_batch_is_the_least_reduced_costs_then_the_least_rows():
    """Reduced costs -1, -2, -1, -2, -1 at rows 0 to 4: the three kept are rows 1 and 3 (the -2s, by row), then 0."""
    members = np.array([[0, 1]] * 5, dtype=np.int32)
    cost = np.array([-1.0, -2.0, -1.0, -2.0, -1.0])
    want, got = _price_both(members, cost, np.zeros(2), 0.0, np.zeros(5, bool), 0.0, 3)
    assert got[0].tolist() == [1, 3, 0] and got[1].tolist() == [-2.0, -2.0, -1.0]
    assert _same(want[0], got[0]) and _same(want[1], got[1])


@pytest.mark.parametrize("keep", [1, 2, 5, 17, 64, 199, 200, 1000])
def test_the_batch_keeps_the_stable_order_through_many_ties(keep):
    """Six hundred groups on four reduced costs, so the buffer compacts many times with ties across its boundary: the
    groups kept are the first ``keep`` of a stable sort of every entering group."""
    rng = np.random.default_rng(keep)
    members = np.zeros((600, 2), dtype=np.int32)
    members[:, 1] = 1
    cost = -rng.integers(1, 5, 600).astype(float)
    in_pool = rng.random(600) < 0.2
    entering = np.flatnonzero(~in_pool)
    want_rows = entering[np.argsort(cost[entering], kind="stable")[:keep]]
    want, got = _price_both(members, cost, np.zeros(2), 0.0, in_pool, 0.0, keep)
    assert got[0].tolist() == want_rows.tolist() and _same(want[0], got[0]) and _same(want[1], got[1])


# --- edge ------------------------------------------------------------------------------------------------------------

def test_price_with_every_group_in_the_pool_enters_none():
    rng = np.random.default_rng(1)
    members, cost, pi = _pool(rng, 8, 4, 50)
    want, got = _price_both(members, cost, pi, 0.0, np.ones(50, bool), 0.0)
    assert got[0].size == 0 and got[1].size == 0 and want[0].size == 0


def test_a_batch_of_none_keeps_none():
    rng = np.random.default_rng(2)
    members, cost, pi = _pool(rng, 6, 3, 30)
    want, got = _price_both(members, -cost, pi, 0.0, np.zeros(30, bool), 0.0, 0)
    assert got[0].size == 0 and got[1].size == 0 and _same(want[0], got[0]) and _same(want[1], got[1])


def test_price_and_rc_lower_on_an_empty_pool():
    members = np.zeros((0, 4), dtype=np.int32)
    cost = np.zeros(0)
    want, got = _price_both(members, cost, np.zeros(5), 0.0, np.zeros(0, bool), 0.0)
    assert got[0].size == 0 and want[0].size == 0
    pool = columns.ColumnPool(np.arange(5), members, cost, np.zeros(0, np.int32), True, cost, cost)
    assert columns._rc_lower(pool, np.zeros(5), 0.0).shape == (0,)


def test_padding_reads_a_zero_multiplier():
    """A padded member (-1) subtracts nothing: the numpy pass read the zero appended to the multipliers there."""
    members = np.array([[0, 1, -1, -1], [2, 3, 4, -1]], dtype=np.int32)
    cost = np.array([-0.0, 1.0])
    pi = np.array([0.0, 0.0, 0.5, 0.25, 0.25, 9.0])
    want, got = _price_both(members, cost, pi, 0.0, np.zeros(2, bool), -1.0)
    assert _same(want[1], got[1])
    assert got[1].tolist() == [0.0, 0.0] and np.signbit(got[1][0])


def test_a_nan_cost_never_enters():
    members = np.array([[0, 1], [1, 2]], dtype=np.int32)
    cost = np.array([np.nan, -1.0])
    want, got = _price_both(members, cost, np.zeros(3), 0.0, np.zeros(2, bool), 0.0)
    assert got[0].tolist() == [1] and _same(want[1], got[1])


@pytest.mark.parametrize("seed,n,Q", [(0, 12, 2), (1, 16, 2), (2, 10, 3), (5, 18, 2)])
def test_root_lp_is_the_numpy_root_lp(monkeypatch, seed, n, Q):
    """Every field of the root LP is the one the numpy passes give: the same masters, so the same duals and rounds,
    and the same bound and reduced costs."""
    pool, k = _arm(seed, n, Q)
    got = columns.root_lp(pool, k)
    monkeypatch.setattr(columns, "_price_kernel", None)
    monkeypatch.setattr(columns, "_rc_lower_kernel", None)
    want = columns.root_lp(pool, k)
    for f in ("pi", "reduced_costs", "primal_members", "primal_x"):
        assert _same(getattr(got, f), getattr(want, f)), f
    for f in ("sigma", "bound", "lp_value", "rounds", "pool_size"):
        assert getattr(got, f) == getattr(want, f), f


@pytest.mark.parametrize("seed,n,Q", [(0, 12, 2), (1, 16, 2), (2, 10, 3), (5, 18, 2)])
def test_each_round_adds_the_least_reduced_costs(monkeypatch, seed, n, Q):
    """The rounds, the duals and the last master are those of the numpy loop as it stood: each round adds the
    BATCH_PER_UNIT * n entering groups of least reduced cost, ties by row. Each arm has a round with more entering
    groups than its batch, so the choice is seen. The loop solves its masters with ``scipy``, as the root LP does
    without numba, so the comparison runs there; with numba the root LP runs on the library's simplex, another
    optimal vertex, and ``test_pangeo_root_engine`` checks each batch at that solver's multipliers."""
    monkeypatch.setattr(columns, "_NUMBA", False)
    pool, k = _arm(seed, n, Q)
    pi, rounds, size, chose = _rounds_by_hand(pool, k)
    root = columns.root_lp(pool, k)
    assert chose
    assert _same(root.pi, pi) and root.rounds == rounds and root.pool_size == size


# --- properties over the domain --------------------------------------------------------------------------------------

@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 14), width=st.integers(2, 6), N=st.integers(0, 120),
       level=st.sampled_from([1e-9, 1.0, 1e6, 1e15]), spread=st.sampled_from([1e-12, 1e-6, 1.0]),
       signs=st.booleans(), sigma=st.sampled_from([0.0, 0.5, 7.0]), share=st.floats(0.0, 1.0),
       tol=st.sampled_from([0.0, 1e-9, 0.5]), keep=st.integers(1, 130), ties=st.booleans())
def test_property_price_is_the_numpy_pass(seed, n, width, N, level, spread, signs, sigma, share, tol, keep, ties):
    rng = np.random.default_rng(seed)
    members, cost, pi = _pool(rng, n, width, N, level, spread, signs)
    if ties:                     # costs and duals on a grid, so many reduced costs are exactly equal
        cost = level * rng.integers(-3, 4, N).astype(float)
        pi = 0.5 * level * rng.integers(-2, 3, n).astype(float)
    in_pool = rng.random(N) < share
    want, got = _price_both(members, cost, pi, sigma * level, in_pool, tol * level, keep)
    assert _same(want[0], got[0]) and _same(want[1], got[1])
    assert got[0].size <= keep and not in_pool[got[0]].any() and (got[1] < -tol * level).all()


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 14), width=st.integers(2, 6), N=st.integers(0, 120),
       level=st.sampled_from([1e-9, 1.0, 1e6, 1e15]), spread=st.sampled_from([1e-12, 1e-6, 1.0]),
       signs=st.booleans(), sigma=st.sampled_from([0.0, 0.5, 7.0]), shift=st.booleans(), some=st.booleans())
def test_property_rc_lower_is_the_numpy_pass(seed, n, width, N, level, spread, signs, sigma, shift, some):
    rng = np.random.default_rng(seed)
    members, cost, pi = _pool(rng, n, width, N, level, spread, signs)
    pool = columns.ColumnPool(np.arange(n), members, cost, np.zeros(N, np.int32), True, cost * (1 - 1e-12),
                              cost * (1 + 1e-12))
    lo = pool.cost_lo - level * rng.random(N) if shift else None
    rows = np.sort(rng.choice(N, size=N // 2, replace=False)) if some and N else None
    got = columns._rc_lower(pool, pi, sigma * level, lo, rows=rows)
    want = columns._rc_lower_numpy(pool, pi, sigma * level, lo, rows=rows)
    if rows is None:
        assert _same(got, want)
    else:
        assert _same(got.rows, want.rows) and _same(got.values, want.values)


# --- failure ---------------------------------------------------------------------------------------------------------

def test_root_lp_reports_a_master_that_does_not_solve(monkeypatch):
    """Without numba the masters are ``scipy``'s: one HiGHS does not solve is raised as an estimation error, with
    the compiled pricing as before. (With numba: ``test_pangeo_root_engine``.)"""
    monkeypatch.setattr(columns, "_NUMBA", False)
    rng = np.random.default_rng(4)
    Y = rng.normal(size=(10, 16)).cumsum(axis=1)
    pool = columns.score_columns(np.arange(10), Y, 2)

    class Failed:
        status, message = 2, "infeasible (forced)"

    monkeypatch.setattr(columns, "_linprog", lambda *a, **kw: Failed())
    with pytest.raises(columns.MlsynthEstimationError, match="root LP did not solve"):
        columns.root_lp(pool, columns.min_groups(10, 2, 1))
