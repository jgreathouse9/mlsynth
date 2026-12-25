"""PANGEO's POPMUSIC finder (:mod:`.popmusic`): the incumbent improved by exact re-covers of clusters of its groups.

After a proof stops at its cap, :func:`columns.solve_exact` hands the best design to :func:`popmusic.improve` before
the certify rounds. In each pass every group of the design seeds one cluster, the seed and its nearest groups by the
centroid of their markets' centred paths up to ``dim`` markets, and each cluster's markets are re-covered exactly with
the volume tree over the groups inside them that a design cheaper than the current one can hold (rigorous reduced cost
at most U - L), keeping the design's group floor ``k``. A cover is taken only when its
rigorous upper bound is below the cluster's, and the groups it brings in seed clusters of their own in the same pass.
A cluster already searched at the same floor without a cover taken is not searched again. ``dim`` starts at
``alpha`` and grows by ``delta`` after each pass, while it is below the arm's size, and the passes share one node
budget. The oracle is the plain cover search over every group, run to its proof.
"""
from __future__ import annotations

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, popmusic, vtree
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q, min_pairs=1):
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, min_pairs)
    root = columns.root_lp(pool, k)
    return Y, idx, pool, k, root


def _paths(Y):
    P = np.asarray(Y, dtype=float)
    return P - P.mean(axis=1, keepdims=True)


def _optimum(pool, root, k, Q):
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9)
    assert res.status == "proved"
    return sum((Fraction(float(pool.cost_up[j])) for j in res.rows), Fraction(0))


def _upper(pool, rows):
    return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))


def _seed_design(pool, n):
    return np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)


def _units(pool, j):
    return [int(u) for u in pool.members[j] if u >= 0]


def _is_cover(pool, rows, n, k):
    got = sorted(u for j in rows for u in _units(pool, j))
    return got == list(range(n)) and len(rows) >= k


def _start(pool, root, k, Q, n):
    """A start design for an arm: the quick search's first cover, else the seed partition when the pool holds it,
    else None."""
    rows = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 1).rows
    if rows.size == 0:
        rows = _seed_design(pool, n)
    if rows.size == 0 or rows.max() >= len(pool) or not _is_cover(pool, rows, n, k):
        return None
    return rows


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_improve_returns_a_cover_no_worse_than_the_seed_design():
    """Smoke: from the seed partition of a 14-unit Q = 2 arm, POPMUSIC returns an exact cover with at least k groups,
    its upper bound at most the start's, with its counts."""
    n, Q = 14, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=4, delta=2)
    assert _is_cover(pool, out["rows"], n, k)
    assert out["upper"] == _upper(pool, out["rows"]) and out["upper"] <= _upper(pool, rows)
    assert out["start_upper"] == _upper(pool, rows)
    assert out["passes"] >= 1 and out["subproblems"] >= 1 and out["nodes"] >= 0 and out["seconds"] >= 0
    assert isinstance(out["rows"], np.ndarray) and out["rows"].dtype == np.int64


def test_smoke_improve_lowers_the_seed_design_and_can_stop_above_the_optimum():
    """Smoke: from the seed partition of a 12-unit arm, POPMUSIC lowers the design and stays at or above the optimum.
    It re-covers only clusters of nearest groups below the arm's size, so here it stops above the optimum."""
    n, Q = 12, 2
    Y, _, pool, k, root = _arm(5, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=4, delta=2)
    assert _optimum(pool, root, k, Q) <= out["upper"] < out["start_upper"] and out["improved"] >= 1


# --- unit: the groups inside a set of markets ---------------------------------------------------------------------

@pytest.mark.parametrize("n,Q,U", [(10, 2, [0, 3, 4, 7, 9]), (12, 3, [1, 2, 5, 6, 8, 10, 11]), (8, 2, [2, 6]),
                                   (9, 1, [0, 4, 8])])
def test_rows_within_lists_every_group_of_the_markets_at_its_complete_pool_row(n, Q, U):
    """Every group of 2 to min(2Q, |U|) of the markets U, ascending by size and then lexicographically, at its row
    of a complete pool (:func:`columns.column_index`), with its members as positions into U."""
    rows, members = popmusic.rows_within(np.array(U), n, Q)
    want = [g for m in range(2, min(2 * Q, len(U)) + 1) for g in itertools.combinations(U, m)]
    assert rows.tolist() == [columns.column_index(g, n) for g in want]
    width = min(2 * Q, len(U))
    assert members.shape == (len(want), width)
    for g, mem in zip(want, members):
        assert [U[p] for p in mem if p >= 0] == list(g) and (mem[len(g):] == -1).all()


def test_rows_within_is_empty_with_fewer_than_two_markets():
    rows, members = popmusic.rows_within(np.array([3]), 6, 2)
    assert rows.size == 0 and members.shape[0] == 0


def test_the_subproblem_pool_holds_the_pool_rows_costs_and_splits_on_local_positions():
    """The subproblem's groups carry the arm pool's costs, bounds and splits; its units are positions into U."""
    n, Q = 10, 2
    _, _, pool, _, _ = _arm(1, n, Q)
    U = np.array([0, 2, 3, 6, 7, 9])
    sub, rows = popmusic.subproblem(pool, U, Q)
    assert np.array_equal(sub.unit_indices, np.arange(U.size)) and sub.complete
    assert np.array_equal(sub.cost, pool.cost[rows]) and np.array_equal(sub.cost_up, pool.cost_up[rows])
    assert np.array_equal(sub.cost_lo, pool.cost_lo[rows]) and np.array_equal(sub.side_a, pool.side_a[rows])
    for i, j in enumerate(rows):
        assert [int(U[p]) for p in sub.members[i] if p >= 0] == _units(pool, j)


# --- unit: the groups a cheaper design can hold -------------------------------------------------------------------

def _masks(pool, rows):
    return vtree._group_masks(pool.members[rows], vtree._words(pool.unit_indices.size))


def _brute_within(pool, U, rc, thr):
    """Every row of ``pool`` whose markets are inside U and whose reduced cost is at most ``thr``, ascending: the
    oracle of :func:`popmusic.within`."""
    Us = {int(u) for u in U}
    return [j for j in range(len(pool)) if set(_units(pool, j)) <= Us and rc[j] <= thr]


def _check_sub(pool, U, Q, sub, rows, want):
    """``sub`` is the pool of the rows ``want`` of ``pool`` on positions into U, as :func:`popmusic.subproblem` builds
    one, and ``rows`` are those rows."""
    assert rows.dtype == np.int64 and rows.tolist() == want
    assert np.array_equal(sub.unit_indices, np.arange(len(U))) and sub.complete
    assert sub.members.shape == (len(want), min(2 * Q, len(U)))
    for name in ("cost", "cost_lo", "cost_up", "side_a"):
        assert np.array_equal(getattr(sub, name), getattr(pool, name)[rows])
    for i, j in enumerate(want):
        g = _units(pool, j)
        assert [int(U[p]) for p in sub.members[i] if p >= 0] == g and (sub.members[i][len(g):] == -1).all()


def _spy_rows_within(monkeypatch):
    calls, real = [], popmusic.rows_within
    monkeypatch.setattr(popmusic, "rows_within", lambda *a: calls.append(a) or real(*a))
    return calls


def _part(pool, keep):
    """A pool of the rows ``keep`` of the complete ``pool``, as :func:`.streamed.survivors` gives one."""
    keep = np.asarray(keep, dtype=np.int64)
    return columns.ColumnPool(pool.unit_indices, pool.members[keep], pool.cost[keep], pool.side_a[keep], False,
                              pool.cost_lo[keep], pool.cost_up[keep], full_rows=keep)


@pytest.mark.parametrize("seed,n,Q,U,q", [(1, 10, 2, [0, 1, 2, 4, 5, 7, 8, 9], 0.3),
                                          (2, 12, 3, [0, 1, 2, 3, 5, 6, 7, 9, 10, 11], 0.3),
                                          (3, 11, 2, list(range(11)), 0.1), (4, 10, 1, [0, 1, 3, 4, 5, 6, 8, 9], 0.4)])
def test_within_holds_the_groups_inside_the_markets_at_or_below_the_threshold(monkeypatch, seed, n, Q, U, q):
    """The subproblem holds the groups inside U whose reduced cost is at most the threshold, a group at it included,
    each with the arm pool's costs, bounds and split, on positions into U, ascending by row. It reads them from the
    candidates when those are fewer than the groups inside U, dropping a candidate above the threshold, and from the
    list of the groups inside U otherwise; both give the same pool."""
    _, _, pool, _, root = _arm(seed, n, Q)
    rc = np.asarray(root.reduced_costs, dtype=float)
    U = np.array(U)
    inside = _brute_within(pool, U, rc, np.inf)
    thr = float(np.sort(rc[inside])[int(q * len(inside))])               # the reduced cost of a group inside U
    want = _brute_within(pool, U, rc, thr)
    assert 0 < len(want) < len(inside) and any(rc[j] == thr for j in want)
    calls = _spy_rows_within(monkeypatch)
    short = np.flatnonzero(rc <= thr)
    above = [j for j in inside if rc[j] > thr][:3]                       # candidates inside U above the threshold
    wide = np.union1d(short, above)
    assert wide.size < columns.count_columns(U.size, Q)                   # the candidates are the shorter list
    for cand in (short, wide):
        sub, rows = popmusic.within(pool, U, Q, rc, thr, cand, _masks(pool, cand))
        assert not calls
        _check_sub(pool, U, Q, sub, rows, want)
    every = np.arange(len(pool))                                          # every row: the list inside U is shorter
    sub, rows = popmusic.within(pool, U, Q, rc, thr, every, _masks(pool, every))
    assert len(calls) == 1
    _check_sub(pool, U, Q, sub, rows, want)


def test_within_reads_markets_past_the_first_mask_word(monkeypatch):
    """At 70 markets a group's mask spans two words: a subproblem of markets on both sides of market 64 holds the
    same groups by either list."""
    n, Q = 70, 1
    Y = _panel(7, n)
    pool = columns.score_columns(np.arange(n), Y, Q)
    root = columns.root_lp(pool, columns.min_groups(n, Q, 1))
    rc = np.asarray(root.reduced_costs, dtype=float)
    U = np.array(list(range(0, 42, 3)) + list(range(58, 70)))
    thr = float(np.quantile(rc, 0.05))
    want = _brute_within(pool, U, rc, thr)
    assert any(min(_units(pool, j)) < 64 <= max(_units(pool, j)) for j in want)   # a group across the two words
    calls = _spy_rows_within(monkeypatch)
    short = np.flatnonzero(rc <= thr)
    assert short.size < columns.count_columns(U.size, Q)
    sub, rows = popmusic.within(pool, U, Q, rc, thr, short, _masks(pool, short))
    assert not calls and _masks(pool, short).shape[1] == 2
    _check_sub(pool, U, Q, sub, rows, want)
    every = np.arange(len(pool))
    sub, rows = popmusic.within(pool, U, Q, rc, thr, every, _masks(pool, every))
    assert len(calls) == 1
    _check_sub(pool, U, Q, sub, rows, want)


@pytest.mark.parametrize("seed", [5, 6])
def test_within_over_a_pool_of_some_groups_holds_those_it_has(monkeypatch, seed):
    """Over a pool of some of the arm's groups (``full_rows`` set, as the streamed path's survivors), the subproblem
    holds that pool's groups inside U at or below the threshold, at their rows of that pool, by either list."""
    n, Q = 11, 2
    _, _, pool, _, root = _arm(seed, n, Q)
    rc_all = np.asarray(root.reduced_costs, dtype=float)
    part = _part(pool, np.flatnonzero(rc_all <= np.quantile(rc_all, 0.6)))
    rc = rc_all[part.full_rows]
    thr = float(np.quantile(rc, 0.3))
    U = np.array([0, 2, 3, 4, 6, 7, 9, 10])
    want = _brute_within(part, U, rc, thr)
    assert 0 < len(want) < len(_brute_within(part, U, rc, np.inf))
    calls = _spy_rows_within(monkeypatch)
    short = np.flatnonzero(rc <= thr)
    assert short.size < columns.count_columns(U.size, Q) <= len(part)
    sub, rows = popmusic.within(part, U, Q, rc, thr, short, _masks(part, short))
    assert not calls
    _check_sub(part, U, Q, sub, rows, want)
    every = np.arange(len(part))
    sub, rows = popmusic.within(part, U, Q, rc, thr, every, _masks(part, every))
    assert len(calls) == 1
    _check_sub(part, U, Q, sub, rows, want)


def test_within_at_no_threshold_is_the_subproblem():
    """With no threshold, the subproblem is :func:`popmusic.subproblem`'s, every group inside U, field for field."""
    n, Q = 10, 2
    _, _, pool, _, root = _arm(1, n, Q)
    rc = np.asarray(root.reduced_costs, dtype=float)
    U = np.array([0, 2, 3, 6, 7, 9])
    every = np.arange(len(pool))
    sub, rows = popmusic.within(pool, U, Q, rc, np.inf, every, _masks(pool, every))
    ref, ref_rows = popmusic.subproblem(pool, U, Q)
    assert np.array_equal(rows, ref_rows) and sub.complete == ref.complete
    for name in ("unit_indices", "members", "cost", "side_a", "cost_lo", "cost_up"):
        assert np.array_equal(getattr(sub, name), getattr(ref, name))


def test_within_is_empty_below_every_reduced_cost_and_with_one_market():
    n, Q = 10, 2
    _, _, pool, _, root = _arm(2, n, Q)
    rc = np.asarray(root.reduced_costs, dtype=float)
    none = np.zeros(0, dtype=np.int64)
    sub, rows = popmusic.within(pool, np.arange(6), Q, rc, float(rc.min()) - 1.0, none, _masks(pool, none))
    assert rows.size == 0 and len(sub) == 0 and sub.members.shape == (0, 4)
    every = np.arange(len(pool))
    sub, rows = popmusic.within(pool, np.array([4]), Q, rc, np.inf, every, _masks(pool, every))
    assert rows.size == 0 and len(sub) == 0


def _events(patch, pool, P):
    """Record in order each cluster formed (the design's rows then, the cluster's rows) and each subproblem built (its
    markets, threshold, candidates, their masks and its rows). ``patch(name, value)`` replaces a module attribute."""
    allc = np.array([P[_units(pool, j)].mean(axis=0) for j in range(len(pool))])
    events, real_cluster, real_within = [], popmusic.cluster, popmusic.within

    def cluster(cent, sizes, seed, dim):
        rows = [int(np.flatnonzero((allc == c).all(axis=1))[0]) for c in np.asarray(cent)]
        part = real_cluster(cent, sizes, seed, dim)
        events.append(("cluster", rows, [rows[i] for i in part]))
        return part

    def within(p, U, q, rc, thr, cand, masks):
        sub, rows = real_within(p, U, q, rc, thr, cand, masks)
        events.append(("within", [int(u) for u in U], thr, np.array(cand), np.array(masks), np.array(rows)))
        return sub, rows
    patch("cluster", cluster)
    patch("within", within)
    return events


@pytest.mark.parametrize("seed,n,Q", [(6, 16, 2), (3, 14, 2), (2, 12, 3)])
def test_every_subproblem_holds_the_groups_a_cheaper_design_can_use(monkeypatch, seed, n, Q):
    """Each subproblem holds exactly the groups inside its cluster's markets whose rigorous reduced cost is at most
    the least double at or above U - L, U the design's rigorous upper bound when the cluster formed and L the root's
    bound. Its candidates are every group of the arm at or below that threshold, with their masks, and the cluster's
    own groups are among its groups. Covers are taken, so the threshold falls during the passes."""
    Y, _, pool, k, root = _arm(seed, n, Q)
    rows = _seed_design(pool, n)
    rc = np.asarray(root.reduced_costs, dtype=float)
    L = Fraction(float(root.bound))
    events = _events(lambda name, v: monkeypatch.setattr(popmusic, name, v), pool, _paths(Y))
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=4, delta=2)
    subs = [i for i, e in enumerate(events) if e[0] == "within"]
    assert len(subs) == out["subproblems"] and out["improved"] >= 1
    thrs = set()
    for i in subs:
        (_, design, groups), (_, U, thr, cand, masks, got) = events[i - 1], events[i]
        assert U == sorted(u for j in groups for u in _units(pool, j))
        assert thr == columns._up(_upper(pool, design) - L)
        assert cand.tolist() == np.flatnonzero(rc <= thr).tolist() and np.array_equal(masks, _masks(pool, cand))
        assert got.tolist() == _brute_within(pool, U, rc, thr) and set(groups) <= set(got.tolist())
        thrs.add(thr)
    assert len(thrs) > 1


# --- unit: the clusters -------------------------------------------------------------------------------------------

def test_a_cluster_is_its_seed_and_the_groups_nearest_it_by_centroid():
    """With groups on two far-apart lines and room for three groups, each seed's cluster is its own line, the seed
    first and the rest by distance."""
    cent = np.array([[0.0], [10.0], [1.0], [11.0], [2.0], [12.0]])
    for g in range(6):
        part = popmusic.cluster(cent, [2] * 6, g, 6)
        assert part[0] == g and sorted(part) == ([0, 2, 4] if g % 2 == 0 else [1, 3, 5])
    assert popmusic.cluster(cent, [2] * 6, 4, 6) == [4, 2, 0]


def test_a_cluster_holds_at_most_dim_markets_and_stops_at_dim():
    """Every cluster's markets are within dim, and a cluster with room left took every group there was."""
    rng = np.random.default_rng(0)
    cent = rng.normal(size=(9, 3))
    sizes = [2, 3, 4, 2, 2, 3, 4, 2, 3]
    for dim in (4, 6, 9, 12, 25):
        for g in range(9):
            part = popmusic.cluster(cent, sizes, g, dim)
            used = sum(sizes[i] for i in part)
            assert len(set(part)) == len(part) and used <= dim
            assert used == sum(sizes) or all(used + sizes[i] > dim for i in range(9) if i not in part)


def test_a_group_that_would_overflow_is_passed_over_for_a_farther_one_that_fits():
    """A nearer group too large for the room left is skipped and a farther one that fits joins the cluster."""
    cent = np.array([[0.0], [1.0], [5.0]])
    assert popmusic.cluster(cent, [2, 4, 2], 0, 4) == [0, 2]


def test_a_seed_larger_than_dim_stands_alone():
    cent = np.array([[0.0], [1.0]])
    assert popmusic.cluster(cent, [4, 2], 0, 3) == [0]


def test_a_cluster_fills_to_dim_exactly():
    """A group that brings the cluster to exactly dim markets joins it."""
    cent = np.array([[0.0], [1.0], [2.0]])
    assert popmusic.cluster(cent, [2, 2, 2], 0, 4) == [0, 1]


# --- unit: the passes ---------------------------------------------------------------------------------------------

def test_a_cover_is_taken_only_when_its_upper_bound_is_lower(monkeypatch):
    """From the optimum nothing improves: every subproblem's best cover is the cluster's own, so the design comes
    back unchanged and no subproblem counts as improved."""
    n, Q = 12, 2
    Y, _, pool, k, root = _arm(5, n, Q)
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9)
    out = popmusic.improve(pool, root, k, Q, res.rows, _paths(Y), 10**6, alpha=4, delta=2)
    assert sorted(out["rows"].tolist()) == sorted(res.rows.tolist()) and out["improved"] == 0


def test_every_subproblem_searches_below_its_clusters_upper_bound_with_the_floor_kept(monkeypatch):
    """Each subproblem's tree searches below the least double at or above its cluster's rigorous upper bound, over
    every group of its subproblem, with the group floor the rest of the design leaves it, and with the arm root's
    duals on the cluster's markets."""
    n, Q = 14, 2
    Y, _, pool, k, root = _arm(3, n, Q, min_pairs=6)
    rows = _seed_design(pool, n)
    calls, real, uppers = [], vtree.search, []

    def tree(sub, r, keep, kk, best_up, node_limit, **kw):
        calls.append(dict(sub=sub, pi=np.array(r.pi), sigma=r.sigma, keep=np.array(keep), k=kk, best_up=best_up,
                          cluster=uppers[-1]))
        return real(sub, r, keep, kk, best_up, node_limit, **kw)
    monkeypatch.setattr(vtree, "search", tree)
    seen = []
    real_sub, real_up = popmusic.within, popmusic._upper
    monkeypatch.setattr(popmusic, "within", lambda p, U, q, *a: seen.append(np.array(U)) or real_sub(p, U, q, *a))

    def up(p, groups):
        v = real_up(p, groups)
        uppers.append((sorted(u for j in groups for u in _units(p, j)), v))   # the last before a tree is its cluster's
        return v
    monkeypatch.setattr(popmusic, "_upper", up)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=6, delta=2)
    assert calls and len(calls) == len(seen) == out["subproblems"]
    for c, U in zip(calls, seen):
        assert np.array_equal(c["keep"], np.arange(len(c["sub"]))) and c["sigma"] == 0.0
        assert np.array_equal(c["pi"], np.asarray(root.pi, dtype=float)[U])
        assert c["cluster"][0] == U.tolist() and c["best_up"] == columns._up(c["cluster"][1]) and c["k"] >= 1
    assert _is_cover(pool, out["rows"], n, k)


def test_the_floor_is_the_groups_the_rest_of_the_design_leaves_short_of_k(monkeypatch):
    """With every group a pair forced (k = n / 2), a subproblem of r groups must keep r groups, so the design keeps
    n / 2 groups."""
    n, Q = 12, 2
    Y, _, pool, k, root = _arm(4, n, Q, min_pairs=6)
    assert k == 6
    rows = _seed_design(pool, n)
    ks, real = [], vtree.search
    monkeypatch.setattr(vtree, "search", lambda sub, r, keep, kk, *a, **kw: ks.append((len(sub.unit_indices), kk))
                        or real(sub, r, keep, kk, *a, **kw))
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=4, delta=2)
    assert all(kk == m // 2 for m, kk in ks)
    assert len(out["rows"]) == 6 and _is_cover(pool, out["rows"], n, k)


def test_the_passes_share_one_node_budget_and_each_tree_gets_what_is_left(monkeypatch):
    """Every tree's limit is the lesser of the subproblem cap and what the earlier trees left; the counted nodes
    are the trees' and never pass the budget."""
    n, Q = 16, 2
    Y, _, pool, k, root = _arm(6, n, Q)
    rows = _seed_design(pool, n)
    limits, used, real = [], [], vtree.search

    def tree(sub, r, keep, kk, best_up, node_limit, **kw):
        limits.append(int(node_limit))
        res = real(sub, r, keep, kk, best_up, node_limit, **kw)
        used.append(int(res.nodes))
        return res
    monkeypatch.setattr(vtree, "search", tree)
    budget = 40
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), budget, alpha=6, delta=2, sub_limit=25)
    left = budget
    for lim, u in zip(limits, used):
        assert lim == min(25, left) and lim > 0
        left -= u
    assert out["nodes"] == sum(used) <= budget


def test_a_zero_budget_returns_the_start_unchanged_with_no_pass():
    n, Q = 12, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 0, alpha=4, delta=2)
    assert out["rows"].tolist() == rows.tolist() and out["passes"] == 0 and out["nodes"] == 0


@pytest.mark.parametrize("seed", [3, 6, 9])
def test_one_pass_a_size_from_alpha_by_delta_below_the_arm(seed):
    """The passes run at alpha, alpha + delta, ... one pass a size, every size below the arm's size, and with budget
    left the last is the last size below it. The trace adds up to the counts."""
    n, Q, alpha, delta = 16, 2, 4, 3
    Y, _, pool, k, root = _arm(seed, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=alpha, delta=delta)
    tr = out["trace"]
    assert [d for d, *_ in tr] == list(range(alpha, n, delta)) and len(tr) == out["passes"]
    assert out["nodes"] < 10**7
    assert sum(t[1] for t in tr) == out["subproblems"] and sum(t[2] for t in tr) == out["improved"]
    assert sum(t[3] for t in tr) == out["nodes"]


def _seeds(monkeypatch, pool, P):
    """Record every cluster formed as (dim, the design's rows then, the seed's row, the cluster's rows), the rows read
    back from the centroids the pass hands to :func:`popmusic.cluster`."""
    allc = np.array([P[_units(pool, j)].mean(axis=0) for j in range(len(pool))])
    formed, real = [], popmusic.cluster

    def cluster(cent, sizes, seed, dim):
        rows = [int(np.flatnonzero((allc == c).all(axis=1))[0]) for c in np.asarray(cent)]
        part = real(cent, sizes, seed, dim)
        formed.append((dim, rows, rows[seed], [rows[i] for i in part]))
        return part
    monkeypatch.setattr(popmusic, "cluster", cluster)
    return formed


def test_every_group_seeds_one_cluster_a_size_from_the_optimum(monkeypatch):
    """From the optimum nothing is taken, so at every size each group of the design seeds exactly one cluster."""
    n, Q = 14, 2
    Y, _, pool, k, root = _arm(8, n, Q)
    best = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    formed = _seeds(monkeypatch, pool, _paths(Y))
    out = popmusic.improve(pool, root, k, Q, best, _paths(Y), 10**7, alpha=4, delta=2)
    assert out["improved"] == 0 and out["passes"] == len(range(4, n, 2))
    for dim in range(4, n, 2):
        assert sorted(seed for d, _, seed, _ in formed if d == dim) == sorted(int(j) for j in best)


def test_the_groups_a_cover_brings_in_seed_clusters_in_the_same_pass(monkeypatch):
    """After a cover is taken the pass goes on: no group seeds two clusters at one size, and every group of the
    design a pass ends with has seeded one at that size."""
    n, Q = 16, 2
    Y, _, pool, k, root = _arm(6, n, Q)
    rows = _seed_design(pool, n)
    formed = _seeds(monkeypatch, pool, _paths(Y))
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=4, delta=2)
    dims = [d for d, *_ in out["trace"]]
    assert out["improved"] >= 1 and any(imp > 0 for _, _, imp, _ in out["trace"][:-1])
    for i, dim in enumerate(dims):
        seeds = [seed for d, _, seed, _ in formed if d == dim]
        assert len(seeds) == len(set(seeds))
        end = out["rows"].tolist() if i + 1 == len(dims) else next(r for d, r, *_ in formed if d == dims[i + 1])
        assert set(end) <= set(seeds)


def test_a_cluster_searched_before_at_its_floor_is_not_searched_again(monkeypatch):
    """From the optimum the same clusters form at several sizes and seeds; each is searched once, so no two trees
    share their markets and floor, and every cluster formed was either searched or had been searched."""
    n, Q = 14, 2
    Y, _, pool, k, root = _arm(8, n, Q)
    best = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    formed = _seeds(monkeypatch, pool, _paths(Y))
    trees, real_tree, real_sub, last = [], vtree.search, popmusic.within, {}
    monkeypatch.setattr(popmusic, "within", lambda p, U, q, *a: last.update(U=tuple(U)) or real_sub(p, U, q, *a))
    monkeypatch.setattr(vtree, "search", lambda sub, r, keep, kk, *a, **kw: trees.append((last["U"], kk))
                        or real_tree(sub, r, keep, kk, *a, **kw))
    out = popmusic.improve(pool, root, k, Q, best, _paths(Y), 10**7, alpha=4, delta=2)
    clusters = [tuple(sorted(u for j in part for u in _units(pool, j))) for *_, part in formed if len(part) > 1]
    assert len(clusters) > len(set(clusters))                    # repeats exist, so the test has power
    assert len(trees) == len(set(trees)) == out["subproblems"] and {U for U, _ in trees} == set(clusters)
    assert out["skipped"] == len(clusters) - len(trees)


def test_a_repeat_is_keyed_by_its_groups_and_its_floor():
    """A cluster searched at one floor is a different search at another: the key holds both, and not the order."""
    assert popmusic._key([5, 3, 9], 2) == popmusic._key([9, 5, 3], 2)
    assert popmusic._key([5, 3, 9], 2) != popmusic._key([5, 3, 9], 3)
    assert popmusic._key([5, 3, 9], 2) != popmusic._key([5, 3, 8], 2)


@pytest.mark.parametrize("seed", [3, 6, 9])
def test_largest_ends_the_passes_at_that_cluster_size(seed):
    """With ``largest`` the passes run at alpha, alpha + delta, ... up to the last size at or below it. They are the
    first passes of the run with no ``largest``, pass for pass, and the passes left out could only have lowered the
    bound."""
    n, Q, alpha, delta = 16, 2, 4, 3
    Y, _, pool, k, root = _arm(seed, n, Q)
    rows = _seed_design(pool, n)
    full = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=alpha, delta=delta)
    assert full["improved"] > 0                                    # the arm has covers to take: the test has power
    for largest in (3, 4, 6, 7, 10, 13, 15, 16, 40):
        out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=alpha, delta=delta, largest=largest)
        dims = [d for d in range(alpha, n, delta) if d <= largest]
        assert [t[0] for t in out["trace"]] == dims and out["passes"] == len(dims)
        assert out["trace"] == full["trace"][:len(dims)]
        assert _is_cover(pool, out["rows"], n, k) and full["upper"] <= out["upper"] <= _upper(pool, rows)
    whole = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=alpha, delta=delta, largest=n - 1)
    assert whole["rows"].tolist() == full["rows"].tolist() and whole["trace"] == full["trace"]


def test_a_largest_below_alpha_runs_no_pass():
    n, Q = 12, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=4, delta=2, largest=3)
    assert out["rows"].tolist() == rows.tolist() and out["passes"] == 0 and out["nodes"] == 0 and out["trace"] == []
    assert popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=4, delta=2, largest=0)["passes"] == 0


def test_a_pass_at_exactly_largest_runs():
    """The bound is inclusive: a pass whose clusters hold ``largest`` markets runs, and the next size does not."""
    n, Q = 12, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=4, delta=2, largest=6)
    assert [t[0] for t in out["trace"]] == [4, 6]


def test_a_seed_larger_than_dim_runs_no_tree():
    """With every group larger than the first size, the pass at it forms only lone seeds and runs no tree."""
    n, Q = 12, 3
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = np.array([columns.column_index(g, n) for g in ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))], np.int64)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=4, delta=20)
    assert out["passes"] == 1 and out["subproblems"] == 0 and out["rows"].tolist() == rows.tolist()


def test_with_alpha_at_the_arms_size_no_pass_runs():
    n, Q = 10, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**6, alpha=n, delta=2)
    assert out["passes"] == 0 and out["rows"].tolist() == rows.tolist()


def test_improve_is_deterministic():
    n, Q = 14, 2
    Y, _, pool, k, root = _arm(8, n, Q)
    rows = _seed_design(pool, n)
    a = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**5, alpha=4, delta=2)
    b = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**5, alpha=4, delta=2)
    assert a["rows"].tolist() == b["rows"].tolist() and a["nodes"] == b["nodes"]


# --- unit: the wiring in solve_exact ------------------------------------------------------------------------------

def _capped(monkeypatch):
    """A 14-unit Q = 3 arm whose quick search and proof stop at their caps."""
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)


def _no_design(monkeypatch):
    """A 14-unit Q = 3 arm none of whose searches holds a design (the start search has no nodes, the quick search
    one, the window search is off), and whose proof stops at its cap: the incumbent is the seed partition."""
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)


def _proof_returns(monkeypatch, pool, rows):
    """The proof stops at its cap holding ``rows``: a design other than the one it started from. Only the proof is
    replaced: POPMUSIC's own trees run as they do."""
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: dict(
        search="node_limit", rows=np.asarray(rows, np.int64), lower=0.0, nodes=0, work=0, kept=0, stage="volume",
        seconds=0.0))


def test_a_capped_proof_runs_popmusic_and_certifies_from_its_design(monkeypatch):
    """After a capped proof, POPMUSIC improves the proof's design with the arm's centred paths and its budget, and
    the certify rounds start from POPMUSIC's design and bound; the diagnostics report its counts. The start search
    held a design, so this is POPMUSIC's only run."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _capped(monkeypatch)
    seed_rows = _seed_design(pool, n)
    _proof_returns(monkeypatch, pool, seed_rows)
    seen, certs = [], []
    real_imp, real_cert = popmusic.improve, columns._certify

    def imp(pl, rt, kk, q, rows, paths, limit, **kw):
        seen.append(dict(rows=np.array(rows), paths=np.array(paths), limit=limit))
        return real_imp(pl, rt, kk, q, rows, paths, limit, **kw)

    def cert(pl, rt, kk, q, z_up, rows, limit, **kw):
        certs.append(dict(z_up=z_up, rows=np.array(rows)))
        return real_cert(pl, rt, kk, q, z_up, rows, limit, **kw)
    monkeypatch.setattr(popmusic, "improve", imp)
    monkeypatch.setattr(columns, "_certify", cert)
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=777)
    assert len(seen) == 1 and seen[0]["limit"] == 777
    assert sorted(seen[0]["rows"].tolist()) == sorted(seed_rows.tolist())
    assert np.allclose(seen[0]["paths"], _paths(Y)[idx])
    out = real_imp(pool, root, k, Q, seen[0]["rows"], _paths(Y), 777)
    assert len(certs) == 1 and certs[0]["z_up"] == out["upper"]
    assert sorted(certs[0]["rows"].tolist()) == sorted(out["rows"].tolist())
    assert d["popmusic_nodes"] == out["nodes"] and d["popmusic_passes"] == out["passes"]
    assert d["popmusic_improved"] == out["improved"] and d["popmusic_start"] == float(out["start_upper"])
    assert d["search_nodes"] >= d["popmusic_nodes"] + d["certify_nodes"]
    assert not any(key.startswith("start_popmusic") for key in d)


def test_popmusics_trees_count_in_the_search_nodes_and_the_progress_total(monkeypatch):
    """POPMUSIC's nodes are part of ``search_nodes``, which ends equal to the progress array's total."""
    n, Q = 14, 3
    Y, idx, pool, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    _proof_returns(monkeypatch, pool, _seed_design(pool, n))
    prog = cover.new_progress()
    _, d = columns.solve_exact(idx, Y, Q, progress=prog)
    assert d["popmusic_nodes"] > 0 and "start_popmusic_nodes" not in d
    assert d["search_nodes"] == int(prog[cover.P_TOTAL])


def test_popmusics_trees_before_the_proof_count_in_the_search_nodes_and_the_progress_total(monkeypatch):
    """POPMUSIC on a start no search held runs before the proof, and its nodes too are part of ``search_nodes``,
    which ends equal to the progress array's total."""
    n, Q = 14, 3
    Y, idx, pool, *_ = _arm(2, n, Q)
    _no_design(monkeypatch)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    prog = cover.new_progress()
    _, d = columns.solve_exact(idx, Y, Q, progress=prog)
    assert d["start_popmusic_nodes"] > 0
    assert d["search_nodes"] == int(prog[cover.P_TOTAL])
    proof_and_rounds = d["search_nodes"] - d["start_popmusic_nodes"] - d.get("popmusic_nodes", 0)
    assert proof_and_rounds >= 0


def test_a_better_popmusic_design_is_the_one_returned_with_its_certified_gap(monkeypatch):
    """When the certify budget runs out, the design returned is POPMUSIC's and the gap is measured from it."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _capped(monkeypatch)
    opt = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    monkeypatch.setattr(popmusic, "improve", lambda pl, rt, kk, q, rows, paths, limit, **kw: dict(
        rows=np.asarray(opt, dtype=np.int64), upper=_upper(pool, opt), start_upper=_upper(pool, rows), passes=1,
        subproblems=1, improved=1, nodes=5, work=0, seconds=0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = columns.solve_exact(idx, Y, Q, certify_node_limit=1)
    assert d["objective_value"] == pytest.approx(float(pool.cost[opt].sum()), rel=1e-12)
    assert d["popmusic_nodes"] == 5 and "start_popmusic_nodes" not in d


def test_the_rounds_start_from_popmusics_design_not_the_proofs(monkeypatch):
    """The certify rounds receive POPMUSIC's design and bound, whatever the proof held: with POPMUSIC stubbed to
    return the seed partition (a different exact cover), the rounds start from exactly that design and bound."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _capped(monkeypatch)
    seed_rows = _seed_design(pool, n)
    opt = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    _proof_returns(monkeypatch, pool, opt)
    starts, real_cert = [], columns._certify
    monkeypatch.setattr(popmusic, "improve", lambda pl, rt, kk, q, rows, paths, limit, **kw: starts.append(
        np.array(rows)) or dict(rows=seed_rows, upper=_upper(pool, seed_rows), start_upper=_upper(pool, rows),
                                passes=1, subproblems=1, improved=1, nodes=0, work=0, seconds=0.0))
    certs = []
    monkeypatch.setattr(columns, "_certify", lambda pl, rt, kk, q, z_up, rows, limit, **kw: certs.append(
        (z_up, sorted(np.asarray(rows).tolist()))) or real_cert(pl, rt, kk, q, z_up, rows, limit, **kw))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        columns.solve_exact(idx, Y, Q, certify_node_limit=1)
    assert len(starts) == 1 and sorted(starts[0].tolist()) == sorted(np.asarray(opt).tolist())
    assert certs == [(_upper(pool, seed_rows), sorted(seed_rows.tolist()))]


def test_a_zero_popmusic_budget_skips_it(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
    called = []
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: called.append(1))
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=0)
    assert called == [] and "popmusic_nodes" not in d and d["certify_rounds"] >= 1


def test_an_arm_that_proves_never_runs_popmusic(monkeypatch):
    """An arm the quick search proves (the quick search given its former budget; it is off by default)."""
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1_500_000)
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    called = []
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: called.append(1))
    _, d = columns.solve_exact(idx, Y, Q)
    assert d["search"] == "proved" and called == [] and "popmusic_nodes" not in d


def test_the_default_popmusic_budget_is_the_module_constant(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
    seen, real = [], popmusic.improve
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: seen.append(a[6]) or real(*a, **kw))
    columns.solve_exact(idx, Y, Q)
    assert seen == [cover.POPMUSIC_NODE_LIMIT]


def test_a_capped_proof_from_the_seed_design_runs_popmusic_too(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(13, n, Q)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    seen, real = [], popmusic.improve
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: seen.append(1) or real(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q)
    assert seen == [1] and d["search_start"] == "seed_design" and d["start_popmusic_passes"] >= 0


# --- unit: POPMUSIC on the proof's start ------------------------------------------------------------------------

def _record_proofs(monkeypatch):
    """Record every proof's incumbent (upper bound and rows) and run it."""
    proofs, real = [], columns._search_from

    def rec(pl, rt, kk, q, limit, z_up, rows, **kw):
        proofs.append((z_up, sorted(np.asarray(rows).tolist())))
        return real(pl, rt, kk, q, limit, z_up, rows, **kw)
    monkeypatch.setattr(columns, "_search_from", rec)
    return proofs


def _record_improve(monkeypatch):
    calls, real = [], popmusic.improve

    def rec(pl, rt, kk, q, rows, paths, limit, **kw):
        out = real(pl, rt, kk, q, rows, paths, limit, **kw)
        calls.append(dict(rows=sorted(np.asarray(rows).tolist()), limit=limit, paths=np.array(paths), out=out))
        return out
    monkeypatch.setattr(popmusic, "improve", rec)
    return calls


def test_smoke_the_proof_starts_from_the_design_a_search_held_and_popmusic_follows_a_capped_proof(monkeypatch):
    """The start search holds a design: the proof starts from that design and its upper bound, not from POPMUSIC's
    improvement of it, and POPMUSIC runs once, after the proof stopped at its cap, on the design the proof held,
    with the arm's centred paths and its budget."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _capped(monkeypatch)
    order, held, ended = [], [], []
    real_quick, real_proof, real_imp = columns._search, columns._search_from, popmusic.improve

    def quick(*a, **kw):
        held.append(real_quick(*a, **kw))
        return held[-1]

    def proof(pl, rt, kk, q, limit, z_up, rows, **kw):
        order.append(("proof", z_up, sorted(np.asarray(rows).tolist())))
        ended.append(real_proof(pl, rt, kk, q, limit, z_up, rows, **kw))
        return ended[-1]

    def imp(pl, rt, kk, q, rows, paths, limit, **kw):
        order.append(("popmusic", sorted(np.asarray(rows).tolist()), limit, np.array(paths)))
        return real_imp(pl, rt, kk, q, rows, paths, limit, **kw)
    monkeypatch.setattr(columns, "_search", quick)
    monkeypatch.setattr(columns, "_search_from", proof)
    monkeypatch.setattr(popmusic, "improve", imp)
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=777)
    start_rows = np.asarray(held[0]["rows"], dtype=np.int64)
    assert start_rows.size and _is_cover(pool, start_rows, n, k) and d["search_start"] == "quick_design"
    assert [step[0] for step in order] == ["proof", "popmusic"]
    assert order[0][1:] == (_upper(pool, start_rows), sorted(start_rows.tolist()))
    assert ended[0]["search"] != "proved"
    assert order[1][1] == sorted(np.asarray(ended[0]["rows"]).tolist()) and order[1][2] == 777
    assert np.allclose(order[1][3], _paths(Y)[idx])
    assert not any(key.startswith("start_popmusic") for key in d) and d["popmusic_nodes"] >= 0


def test_a_proof_that_ends_from_a_searchs_design_never_runs_popmusic(monkeypatch):
    """Every default budget: the start search holds a design, the proof ends from it, and POPMUSIC is not called:
    the solve places the nodes, and visits the groups, of a solve given no POPMUSIC budget."""
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    _, off = columns.solve_exact(idx, Y, Q, popmusic_node_limit=0)
    called = []
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: called.append(1))
    chosen, d = columns.solve_exact(idx, Y, Q)
    assert d["search"] == "proved" and d["search_start"] == "quick_design" and called == []
    assert not any("popmusic" in key for key in d)
    assert (d["search_nodes"], d["search_work"], d["objective_value"]) == (
        off["search_nodes"], off["search_work"], off["objective_value"])


def test_a_design_the_window_search_held_starts_the_proof_as_it_is(monkeypatch):
    """The quick search holds no design and the window search holds one: a search held the proof's start, so
    POPMUSIC does not run before the proof."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(13, n, Q)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 10**6)
    order, real_proof = [], columns._search_from
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: order.append("proof") or real_proof(*a, **kw))
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: order.append("popmusic"))
    _, d = columns.solve_exact(idx, Y, Q)
    assert d["search_start"] == "first_window" and order and order[0] == "proof"
    assert not any(key.startswith("start_popmusic") for key in d)


def test_a_design_handed_in_is_improved_first_when_no_search_held_one(monkeypatch):
    """``start`` is a design from outside the solve. With no search of the solve holding a design, it is the
    incumbent, and POPMUSIC improves it before the proof as it improves the seed partition."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _no_design(monkeypatch)
    seed_rows = _seed_design(pool, n)
    start = [dict(members=[int(idx[u]) for u in _units(pool, j)]) for j in seed_rows]
    order, real_proof, real_imp = [], columns._search_from, popmusic.improve
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: order.append("proof") or real_proof(*a, **kw))
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: order.append("popmusic") or real_imp(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q, start=start)
    assert d["search_start"] == "start_design" and order[:2] == ["popmusic", "proof"]
    assert d["start_popmusic_start"] == float(_upper(pool, seed_rows))


def test_a_design_handed_in_that_a_searchs_design_does_not_beat_starts_the_proof_as_it_is(monkeypatch):
    """``start`` costs no more than the design the start search held (here it is the optimum), so it is the
    incumbent, and a search held a design: the proof starts from ``start`` with no POPMUSIC before it."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _capped(monkeypatch)
    opt = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    start = [dict(members=[int(idx[u]) for u in _units(pool, j)]) for j in opt]
    proofs = _record_proofs(monkeypatch)
    order, real_proof, real_imp = [], columns._search_from, popmusic.improve
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: order.append("proof") or real_proof(*a, **kw))
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: order.append("popmusic") or real_imp(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q, start=start)
    assert d["search_start"] == "start_design" and order[0] == "proof"
    assert proofs[0] == (_upper(pool, opt), sorted(np.asarray(opt).tolist()))
    assert not any(key.startswith("start_popmusic") for key in d)


def test_smoke_the_proof_starts_from_popmusics_design_of_the_seed_partition(monkeypatch):
    """When no search holds a design, POPMUSIC improves the incumbent (the seed partition) with the arm's centred
    paths and its budget, and the proof starts from POPMUSIC's design and upper bound."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _no_design(monkeypatch)
    proofs, calls = _record_proofs(monkeypatch), _record_improve(monkeypatch)
    order, real_proof, real_imp = [], columns._search_from, popmusic.improve
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: order.append("proof") or real_proof(*a, **kw))
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: order.append("popmusic") or real_imp(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=777)
    assert d["search_start"] == "seed_design" and order[:2] == ["popmusic", "proof"]
    first = calls[0]
    assert first["limit"] == 777 and np.allclose(first["paths"], _paths(Y)[idx])
    assert first["rows"] == sorted(_seed_design(pool, n).tolist())
    assert proofs[0] == (first["out"]["upper"], sorted(np.asarray(first["out"]["rows"]).tolist()))
    assert first["out"]["upper"] <= first["out"]["start_upper"]


def test_popmusic_on_the_start_lowers_a_poor_incumbent_before_the_proof(monkeypatch):
    """With the window and quick searches giving no design and a poor start (the seed partition), the proof's
    incumbent is POPMUSIC's improvement of the start, strictly below it."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    seed_rows = _seed_design(pool, n)
    start = [dict(members=[int(idx[u]) for u in _units(pool, j)]) for j in seed_rows]
    proofs = _record_proofs(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, start=start)
    assert proofs[0][0] < _upper(pool, seed_rows)
    assert d["start_popmusic_start"] == float(_upper(pool, seed_rows))
    assert d["start_popmusic_upper"] == float(proofs[0][0]) < d["start_popmusic_start"]
    assert d["start_popmusic_improved"] >= 1


def test_the_starts_popmusic_is_reported_and_counted_in_the_search_nodes(monkeypatch):
    """``start_popmusic_*`` report the run on the proof's start (the seed partition: no search held a design), and
    its nodes count in ``search_nodes``, which ends equal to the progress array's total."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _no_design(monkeypatch)
    calls = _record_improve(monkeypatch)
    prog = cover.new_progress()
    _, d = columns.solve_exact(idx, Y, Q, progress=prog)
    out = calls[0]["out"]
    assert d["start_popmusic_start"] == float(out["start_upper"])
    assert d["start_popmusic_upper"] == float(out["upper"])
    assert (d["start_popmusic_passes"], d["start_popmusic_subproblems"], d["start_popmusic_improved"],
            d["start_popmusic_nodes"]) == (out["passes"], out["subproblems"], out["improved"], out["nodes"])
    assert d["search_nodes"] == int(prog[cover.P_TOTAL])
    assert d["search_nodes"] >= d["start_popmusic_nodes"] + d.get("popmusic_nodes", 0)


def test_the_proof_from_the_seed_design_starts_from_popmusics_design_too(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(13, n, Q)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    proofs, calls = _record_proofs(monkeypatch), _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q)
    assert d["search_start"] == "seed_design"
    out = calls[0]["out"]
    assert proofs[0] == (out["upper"], sorted(np.asarray(out["rows"]).tolist()))
    assert d["start_popmusic_nodes"] == out["nodes"]


def test_popmusic_after_the_proof_is_skipped_when_the_proof_kept_popmusics_design(monkeypatch):
    """POPMUSIC is deterministic, so a capped proof that found nothing below POPMUSIC's design would hand it back the
    design it ended on: the second run is skipped and the rounds start from that design."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _no_design(monkeypatch)
    calls = _record_improve(monkeypatch)
    certs, real_cert = [], columns._certify
    monkeypatch.setattr(columns, "_certify", lambda pl, rt, kk, q, z_up, rows, limit, **kw: certs.append(
        (z_up, sorted(np.asarray(rows).tolist()))) or real_cert(pl, rt, kk, q, z_up, rows, limit, **kw))
    monkeypatch.setattr(vtree, "search", lambda *a, **kw: cover.CoverSearch(
        "node_limit", np.zeros(0, np.int64), float(a[4]), -np.inf, 1, stage="volume"))
    _, d = columns.solve_exact(idx, Y, Q)
    assert len(calls) == 1 and "popmusic_nodes" not in d
    out = calls[0]["out"]
    assert certs == [(out["upper"], sorted(np.asarray(out["rows"]).tolist()))]


def test_popmusic_after_the_proof_runs_when_the_proof_found_a_cheaper_design(monkeypatch):
    """A proof that lowered POPMUSIC's design hands its own design to a second POPMUSIC run."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _no_design(monkeypatch)
    seed_rows = _seed_design(pool, n)
    opt = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    seen = []
    monkeypatch.setattr(popmusic, "improve", lambda pl, rt, kk, q, rows, paths, limit, **kw: seen.append(
        sorted(np.asarray(rows).tolist())) or dict(rows=np.asarray(rows if len(seen) > 1 else seed_rows, np.int64),
        upper=_upper(pool, rows if len(seen) > 1 else seed_rows), start_upper=_upper(pool, rows), passes=1,
        subproblems=1, improved=0, nodes=3, work=0, seconds=0.0))
    monkeypatch.setattr(vtree, "search", lambda *a, **kw: cover.CoverSearch(
        "node_limit", np.asarray(opt, np.int64), float(_upper(pool, opt)), -np.inf, 1, stage="volume"))
    _, d = columns.solve_exact(idx, Y, Q)
    assert len(seen) == 2 and seen[1] == sorted(np.asarray(opt).tolist())
    assert d["popmusic_nodes"] == 3 and d["start_popmusic_nodes"] == 3


def test_a_zero_popmusic_budget_skips_it_on_the_start_too(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _no_design(monkeypatch)
    called = []
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: called.append(1))
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=0)
    assert called == [] and not any(key.startswith("start_popmusic") for key in d)


def test_a_zero_certify_budget_still_improves_the_start(monkeypatch):
    """``certify_node_limit=0`` leaves a capped proof to the MIP loop; with no search holding a design the proof
    still starts from POPMUSIC's design, and no POPMUSIC runs after it."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _no_design(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=0)
    assert len(calls) == 1 and d["mip_solves"] >= 1 and "popmusic_nodes" not in d
    assert d["start_popmusic_nodes"] == calls[0]["out"]["nodes"]


def test_a_zero_certify_budget_and_a_searchs_design_run_no_popmusic(monkeypatch):
    """``certify_node_limit=0`` leaves a capped proof to the MIP loop. The start search held the proof's start, so
    POPMUSIC has no run before the proof, and with no certificate none after it."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=0)
    assert calls == [] and d["mip_solves"] >= 1 and not any("popmusic" in key for key in d)


# --- failures -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1, 2.5, True, "10"])
def test_an_invalid_popmusic_budget_is_refused_by_name(bad):
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    with pytest.raises(MlsynthConfigError, match="popmusic_node_limit"):
        columns.solve_exact(idx, Y, Q, popmusic_node_limit=bad)


@pytest.mark.parametrize("kw,name", [(dict(node_limit=-1), "node_limit"), (dict(node_limit=True), "node_limit"),
                                     (dict(alpha=1), "alpha"), (dict(alpha=2.0), "alpha"), (dict(delta=0), "delta"),
                                     (dict(sub_limit=0), "sub_limit"), (dict(largest=-1), "largest"),
                                     (dict(largest=True), "largest"), (dict(largest=6.0), "largest")])
def test_improve_refuses_invalid_settings_by_name(kw, name):
    n, Q = 10, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    args = dict(node_limit=100, alpha=4, delta=2, sub_limit=10)
    args.update(kw)
    limit = args.pop("node_limit")
    with pytest.raises(MlsynthConfigError, match=name):
        popmusic.improve(pool, root, k, Q, _seed_design(pool, n), _paths(Y), limit, **args)


def test_improve_refuses_reduced_costs_that_are_not_one_a_group():
    """POPMUSIC reads one root reduced cost a pool group; a root of another pool is refused by name, not read out of
    place."""
    import dataclasses
    n, Q = 10, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    for bad in (root.reduced_costs[:-1], np.append(root.reduced_costs, 0.0), root.reduced_costs.reshape(1, -1)):
        with pytest.raises(MlsynthConfigError, match="reduced cost"):
            popmusic.improve(pool, dataclasses.replace(root, reduced_costs=bad), k, Q, _seed_design(pool, n),
                             _paths(Y), 100, alpha=4, delta=2)


def test_the_config_refuses_a_negative_popmusic_budget():
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
    from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
    df = make_seasonal_sales_panel(units_per_arm=6, arms=("A",), T=20, seed=0)
    with pytest.raises(Exception, match="popmusic_node_limit"):
        PANGEOConfig(df=df, outcome="sales", arm="arm", unitid="unit", time="time", popmusic_node_limit=-1)
    cfg = PANGEOConfig(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    from mlsynth.utils.pangeo_helpers.config import DESIGN_POPMUSIC_NODE_LIMIT
    assert cfg.popmusic_node_limit == DESIGN_POPMUSIC_NODE_LIMIT


def test_the_estimator_passes_its_popmusic_budget_to_the_exact_path(monkeypatch):
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, pipeline
    df = make_seasonal_sales_panel(units_per_arm=8, arms=("A",), T=24, seed=0)
    seen, real = [], columns.solve_exact
    monkeypatch.setattr(pipeline, "solve_exact", lambda *a, **kw: seen.append(kw.get("popmusic_node_limit"))
                        or real(*a, **kw))
    PANGEO(dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", fast=False, max_supergeo_size=2,
                popmusic_node_limit=1234)).fit()
    assert seen and set(seen) == {1234}


# --- properties ---------------------------------------------------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(6, 14), Q=st.integers(1, 3), budget=st.integers(0, 3000),
       alpha=st.integers(2, 8), delta=st.integers(1, 4), sub=st.integers(1, 500), pairs=st.integers(1, 7),
       largest=st.one_of(st.none(), st.integers(0, 16)))
def test_property_improve_returns_a_cover_between_the_optimum_and_its_start(seed, n, Q, budget, alpha, delta, sub,
                                                                            pairs, largest):
    """Property: over arms, sizes, floors and every setting, the design returned is an exact cover with at least k
    groups, its upper bound at least the optimum's and at most the start's, its nodes within the budget, and no
    pass at a cluster size above ``largest`` or at the arm's size."""
    if not columns.feasible(n, Q, pairs):
        return
    Y, _, pool, k, root = _arm(seed, n, Q, min_pairs=pairs)
    start = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 1).rows
    if start.size == 0:
        start = _seed_design(pool, n)
    if not _is_cover(pool, start, n, k):
        return
    out = popmusic.improve(pool, root, k, Q, start, _paths(Y), budget, alpha=alpha, delta=delta, sub_limit=sub,
                           largest=largest)
    assert _is_cover(pool, out["rows"], n, k)
    assert _optimum(pool, root, k, Q) <= out["upper"] <= _upper(pool, start) and out["nodes"] <= budget
    top = n - 1 if largest is None else min(n - 1, largest)
    assert all(alpha <= t[0] <= top for t in out["trace"])
    if budget > 0:                                             # with budget left, every size up to the top has its pass
        assert [t[0] for t in out["trace"]][:1] == [alpha][:int(alpha <= top)]


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 14), Q=st.integers(1, 3), alpha=st.integers(2, 6),
       delta=st.integers(1, 3), pairs=st.integers(1, 7))
def test_property_skipping_a_repeat_changes_nothing_but_the_trees_run(seed, n, Q, alpha, delta, pairs):
    """Property: with the budget not binding, skipping clusters already searched at their floor returns the same
    design, covers and passes as searching every cluster formed; it runs the skipped trees fewer, in fewer nodes."""
    if not columns.feasible(n, Q, pairs):
        return
    Y, _, pool, k, root = _arm(seed, n, Q, min_pairs=pairs)
    start = _start(pool, root, k, Q, n)
    if start is None:
        return
    a = popmusic.improve(pool, root, k, Q, start, _paths(Y), 10**8, alpha=alpha, delta=delta)
    saved = popmusic._key
    popmusic._key = lambda groups, floor: object()             # no two clusters ever match: every one is searched
    try:
        b = popmusic.improve(pool, root, k, Q, start, _paths(Y), 10**8, alpha=alpha, delta=delta)
    finally:
        popmusic._key = saved
    assert a["rows"].tolist() == b["rows"].tolist() and a["improved"] == b["improved"] and a["passes"] == b["passes"]
    assert b["skipped"] == 0 and a["subproblems"] + a["skipped"] == b["subproblems"] and a["nodes"] <= b["nodes"]


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.integers(1, 3), alpha=st.integers(2, 6),
       delta=st.integers(1, 3))
def test_property_every_group_of_a_pass_seeds_once(seed, n, Q, alpha, delta):
    """Property: at every size no group seeds two clusters, and every group of the design the pass ends with has
    seeded one, whatever covers the pass took."""
    if not columns.feasible(n, Q, 1):
        return
    Y, _, pool, k, root = _arm(seed, n, Q)
    start = _start(pool, root, k, Q, n)
    if start is None:
        return
    P = _paths(Y)
    allc = np.array([P[_units(pool, j)].mean(axis=0) for j in range(len(pool))])
    formed, real = [], popmusic.cluster

    def cluster(cent, sizes, s, dim):
        rows = [int(np.flatnonzero((allc == c).all(axis=1))[0]) for c in np.asarray(cent)]
        formed.append((dim, rows, rows[s]))
        return real(cent, sizes, s, dim)
    popmusic.cluster = cluster
    try:
        out = popmusic.improve(pool, root, k, Q, start, P, 10**8, alpha=alpha, delta=delta)
    finally:
        popmusic.cluster = real
    dims = [d for d, *_ in out["trace"]]
    for i, dim in enumerate(dims):
        seeds = [s for d, _, s in formed if d == dim]
        end = out["rows"].tolist() if i + 1 == len(dims) else next(r for d, r, _ in formed if d == dims[i + 1])
        assert len(seeds) == len(set(seeds)) and set(end) <= set(seeds)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(U=st.lists(st.integers(0, 15), min_size=0, max_size=9, unique=True), Q=st.integers(1, 3))
def test_property_rows_within_matches_the_combinatorial_number_system(U, Q):
    n = 16
    U = sorted(U)
    rows, members = popmusic.rows_within(np.array(U, dtype=np.int64), n, Q)
    want = [g for m in range(2, min(2 * Q, len(U)) + 1) for g in itertools.combinations(U, m)]
    assert rows.tolist() == [columns.column_index(g, n) for g in want]
    assert all([U[p] for p in mem if p >= 0] == list(g) for g, mem in zip(want, members))


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), quick=st.integers(1, 60),
       pm=st.sampled_from([0, 1, 50, 10**6]), cert=st.sampled_from([1, 50, 10**7]))
def test_property_solve_exact_brackets_the_optimum_whatever_the_popmusic_budget(seed, n, quick, pm, cert):
    """Property: with POPMUSIC between the capped proof and the rounds, the dual bound stays at or below the optimum
    and the design at or above it, and a proof returns the optimum."""
    Q = 3
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    z = float(_optimum(pool, columns.root_lp(pool, k), k, Q))
    saved = (cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT)
    cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT = quick, 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=cert, popmusic_node_limit=pm)
    finally:
        cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT = saved
    assert d["objective_value"] >= z * (1 - 1e-9)
    if d.get("dual_bound") is not None:
        assert d["dual_bound"] <= z * (1 + 1e-9) + 1e-12
    if d["search"] == "proved":
        assert d["objective_value"] == pytest.approx(z, rel=1e-9)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.sampled_from([2, 3]), quick=st.integers(1, 60),
       pm=st.sampled_from([0, 1, 50, 10**6]), alpha=st.integers(2, 8))
def test_property_the_proof_starts_from_a_cover_no_worse_than_the_incumbent(seed, n, Q, quick, pm, alpha):
    """Property: whatever the budgets, every proof starts from an exact cover of the arm with at least k groups,
    whose upper bound is its rows' and at most the incumbent's (the best of the start, window and quick designs),
    and equal to it when POPMUSIC is off."""
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    proofs, incumbents = [], []
    real_from, real_inc = columns._search_from, columns._incumbent

    def rec_from(pl, rt, kk, q, limit, z_up, rows, **kw):
        proofs.append((z_up, np.asarray(rows)))
        return real_from(pl, rt, kk, q, limit, z_up, rows, **kw)

    def rec_inc(pl, designs):
        out = real_inc(pl, designs)
        incumbents.append(out[0])
        return out
    saved = (cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT, popmusic.ALPHA, columns._search_from,
             columns._incumbent)
    cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT, popmusic.ALPHA = quick, 1, alpha
    columns._search_from, columns._incumbent = rec_from, rec_inc
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            columns.solve_exact(idx, Y, Q, popmusic_node_limit=pm)
    finally:
        (cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT, popmusic.ALPHA, columns._search_from,
         columns._incumbent) = saved
    for z_up, rows in proofs[:1]:
        assert _is_cover(pool, rows, n, k)
        assert z_up == _upper(pool, rows)
        assert z_up <= incumbents[0]
        if pm == 0:
            assert z_up == incumbents[0]


def _cheaper_covers(pool, U, floor, old):
    """Every exact cover of the markets U by groups of ``pool`` with at least ``floor`` groups and a rigorous upper
    bound below ``old``, each a list of rows. Costs are at least 0, so a partial cover at or above ``old`` is cut;
    the group covering the least uncovered market has it as its least member."""
    assert float(np.min(pool.cost_up)) >= 0.0
    Us = {int(u) for u in U}
    first = {}
    for j in range(len(pool)):
        g = _units(pool, j)
        if set(g) <= Us:
            first.setdefault(g[0], []).append(j)
    out = []

    def go(left, chosen, up):
        if not left:
            if len(chosen) >= floor:
                out.append(list(chosen))
            return
        for j in first.get(min(left), []):
            g = set(_units(pool, j))
            v = up + Fraction(float(pool.cost_up[j]))
            if g <= left and v < old:
                go(left - g, chosen + [j], v)
    go(frozenset(Us), [], Fraction(0))
    return out


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(6, 11), Q=st.integers(1, 3), alpha=st.integers(2, 6),
       delta=st.integers(1, 3), pairs=st.integers(1, 5))
def test_property_no_cover_a_subproblem_could_take_is_left_out(seed, n, Q, alpha, delta, pairs):
    """Property: every exact cover of a cluster's markets with the cluster's floor of groups and a rigorous upper
    bound below the cluster's uses only groups its subproblem holds, so the threshold drops no cover POPMUSIC could
    take, whatever the arm, sizes and floor."""
    if not columns.feasible(n, Q, pairs):
        return
    Y, _, pool, k, root = _arm(seed, n, Q, min_pairs=pairs)
    start = _start(pool, root, k, Q, n)
    if start is None:
        return
    saved = (popmusic.cluster, popmusic.within)
    events = _events(lambda name, v: setattr(popmusic, name, v), pool, _paths(Y))
    try:
        popmusic.improve(pool, root, k, Q, start, _paths(Y), 10**8, alpha=alpha, delta=delta)
    finally:
        popmusic.cluster, popmusic.within = saved
    for i, e in enumerate(events):
        if e[0] != "within":
            continue
        (_, design, groups), (_, U, _, _, _, got) = events[i - 1], e
        floor = max(k - (len(design) - len(groups)), 1)
        held = set(got.tolist())
        for cov in _cheaper_covers(pool, U, floor, _upper(pool, groups)):
            assert set(cov) <= held


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 14), Q=st.integers(1, 3), alpha=st.integers(2, 6),
       delta=st.integers(1, 3), pairs=st.integers(1, 7))
def test_property_each_tree_finds_the_cover_the_tree_over_every_group_finds(seed, n, Q, alpha, delta, pairs):
    """Property: with no tree stopped by its budget, each subproblem's tree over the groups at or below the threshold
    finds the cover (the same groups) that the tree over every group inside the cluster's markets finds from the same
    duals, floor and bound, or both find none. The threshold changes the groups searched and nothing a tree
    returns; a tree over fewer groups can list a cover in another order, so the passes after it may seed other
    clusters."""
    if not columns.feasible(n, Q, pairs):
        return
    Y, _, pool, k, root = _arm(seed, n, Q, min_pairs=pairs)
    start = _start(pool, root, k, Q, n)
    if start is None:
        return
    trees, last, real_tree, real_within = [], {}, vtree.search, popmusic.within

    def within(p, U, q, *rest):
        sub, rows = real_within(p, U, q, *rest)
        last.update(U=np.array(U), rows=rows)
        return sub, rows

    def tree(sub, r, keep, kk, best_up, limit, **kw):
        res = real_tree(sub, r, keep, kk, best_up, limit, **kw)
        trees.append((last["U"], last["rows"], r, kk, best_up, res))
        return res
    popmusic.within, vtree.search = within, tree
    try:
        popmusic.improve(pool, root, k, Q, start, _paths(Y), 10**8, alpha=alpha, delta=delta)
    finally:
        popmusic.within, vtree.search = real_within, real_tree
    assert trees
    for U, rows, r, kk, best_up, res in trees:
        assert res.status == "proved"
        full, full_rows = popmusic.subproblem(pool, U, Q)
        ref = vtree.search(full, r, np.arange(len(full)), kk, best_up, 10**8)
        assert ref.status == "proved"
        assert sorted(full_rows[ref.rows].tolist()) == sorted(rows[res.rows].tolist())


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 14), Q=st.integers(2, 3), budget=st.integers(0, 4000),
       held=st.booleans(), capped=st.booleans())
def test_property_popmusic_precedes_the_proof_exactly_when_no_search_held_a_design(seed, n, Q, budget, held,
                                                                                    capped):
    """Property: over arms, sizes, POPMUSIC budgets, starts a search held or did not, and proofs that end or stop
    at their cap. A design a search held starts the proof at its own upper bound, with no POPMUSIC before it and no
    ``start_popmusic_*`` reported; with no such design and a positive budget, POPMUSIC runs first and the proof
    starts from its design and bound; POPMUSIC never runs after a proof that ended; and the design returned costs
    no more than the proof's start."""
    Y, idx, pool, k, root = _arm(seed, n, Q)
    events, quick = [], []
    saved = {name: getattr(cover, name) for name in ("START_NODE_LIMIT", "WINDOW_NODE_LIMIT", "SEARCH_QUICK_LIMIT",
                                                      "VOLUME_NODE_LIMIT")}
    real_quick, real_proof, real_imp = columns._search, columns._search_from, popmusic.improve

    def quick_search(*a, **kw):
        quick.append(real_quick(*a, **kw))
        return quick[-1]

    def proof(pl, rt, kk, q, limit, z_up, rows, **kw):
        out = real_proof(pl, rt, kk, q, limit, z_up, rows, **kw)
        events.append(("proof", z_up, sorted(np.asarray(rows).tolist()), out["search"]))
        return out

    def imp(pl, rt, kk, q, rows, paths, limit, **kw):
        out = real_imp(pl, rt, kk, q, rows, paths, limit, **kw)
        events.append(("popmusic", out["upper"], sorted(np.asarray(out["rows"]).tolist())))
        return out
    try:
        if not held:
            cover.START_NODE_LIMIT, cover.WINDOW_NODE_LIMIT, cover.SEARCH_QUICK_LIMIT = 0, 0, 1
        if capped:
            cover.VOLUME_NODE_LIMIT = 1
        columns._search, columns._search_from, popmusic.improve = quick_search, proof, imp
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=budget)
    finally:
        columns._search, columns._search_from, popmusic.improve = real_quick, real_proof, real_imp
        for name, value in saved.items():
            setattr(cover, name, value)
    proofs = [e for e in events if e[0] == "proof"]
    if not proofs:                                        # the quick search proved its design: no proof ran
        assert d["search_start"] == "staged" and not any("popmusic" in key for key in d)
        return
    at = events.index(proofs[0])
    quick_rows = np.asarray(quick[0]["rows"], dtype=np.int64)
    if quick_rows.size:                                   # a search held a design
        assert at == 0 and not any(key.startswith("start_popmusic") for key in d)
        assert proofs[0][1] <= _upper(pool, quick_rows)
        if d["search_start"] == "quick_design":
            assert proofs[0][1:3] == (_upper(pool, quick_rows), sorted(quick_rows.tolist()))
    elif budget > 0:                                      # the seed partition, improved first
        assert d["search_start"] == "seed_design" and at == 1 and events[0][0] == "popmusic"
        assert proofs[0][1:3] == events[0][1:3]
        assert d["start_popmusic_upper"] == float(events[0][1]) <= d["start_popmusic_start"]
    else:
        assert d["search_start"] == "seed_design" and at == 0
        assert not any("popmusic" in key for key in d)
    if proofs[0][3] == "proved":
        assert len(events) == at + 1 and "popmusic_nodes" not in d
    # objective_upper is the returned design's upper bound rounded up; the start's is rounded to nearest here
    assert d["objective_upper"] <= np.nextafter(float(proofs[0][1]), np.inf)
