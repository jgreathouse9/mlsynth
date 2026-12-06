"""PANGEO's POPMUSIC finder (:mod:`.popmusic`): the incumbent improved by exact re-covers of clusters of its groups.

After a proof stops at its cap, :func:`columns.solve_exact` hands the best design to :func:`popmusic.improve` before
the certify rounds. In each pass every group of the design seeds one cluster, the seed and its nearest groups by the
centroid of their markets' centred paths up to ``dim`` markets, and each cluster's markets are re-covered exactly with
the volume tree over every group inside them, keeping the design's group floor ``k``. A cover is taken only when its
rigorous upper bound is below the cluster's, and the groups it brings in seed clusters of their own in the same pass.
A cluster already searched at the same floor without a cover taken is not searched again. ``dim`` starts at
``alpha`` and grows by ``delta`` after each pass, while it is below the arm's size, and the passes share one node
budget. On the proof's start the passes stop at ``popmusic.STOP`` of the arm when a certificate can follow, and after
a capped proof POPMUSIC resumes at the next size with the nodes the first run left. The oracle is the plain cover
search over every group, run to its proof.
"""
from __future__ import annotations

import itertools
import logging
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
    every group inside the cluster's markets, with the group floor the rest of the design leaves it, and with the
    arm root's duals on those markets."""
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
    real_sub, real_up = popmusic.subproblem, popmusic._upper
    monkeypatch.setattr(popmusic, "subproblem", lambda p, U, q: seen.append(np.array(U)) or real_sub(p, U, q))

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
    trees, real_tree, real_sub, last = [], vtree.search, popmusic.subproblem, {}
    monkeypatch.setattr(popmusic, "subproblem", lambda p, U, q: last.update(U=tuple(U)) or real_sub(p, U, q))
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


# --- unit: a run stopped at a fraction of the arm, and resumed at a size -------------------------------------------

def _dims(out):
    return [d for d, *_ in out["trace"]]


@pytest.mark.parametrize("stop,dims,nxt", [(Fraction(1, 2), [4, 7], 10), (0.5, [4, 7], 10),
                                           (Fraction(5, 8), [4, 7, 10], 13), (1, [4, 7, 10, 13], 16)])
def test_passes_run_at_sizes_of_at_most_the_stop_times_the_arm(stop, dims, nxt):
    """With ``stop``, a pass runs only at a size of at most ``stop * n`` markets, a size equal to it included, and
    ``next_dim`` is the size the next pass would have run at. A stop of 1 runs every size, as no stop does."""
    n, Q = 16, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = _seed_design(pool, n)
    out = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=4, delta=3, stop=stop)
    assert _dims(out) == dims and out["next_dim"] == nxt and out["start_dim"] == 4
    full = popmusic.improve(pool, root, k, Q, rows, _paths(Y), 10**7, alpha=4, delta=3)
    assert _dims(full) == [4, 7, 10, 13] and full["next_dim"] == 16


def test_the_first_pass_runs_whatever_the_stop():
    """The first size runs even above ``stop * n``, so an arm below alpha + delta markets runs the pass it ran
    without a stop."""
    n, Q = 16, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    out = popmusic.improve(pool, root, k, Q, _seed_design(pool, n), _paths(Y), 10**7, alpha=4, delta=3,
                           stop=Fraction(1, 100))
    assert _dims(out) == [4] and out["next_dim"] == 7


def test_start_dim_begins_the_passes_at_that_size():
    n, Q = 16, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    out = popmusic.improve(pool, root, k, Q, _seed_design(pool, n), _paths(Y), 10**7, alpha=4, delta=3,
                           start_dim=10)
    assert _dims(out) == [10, 13] and out["next_dim"] == 16 and out["start_dim"] == 10
    at = popmusic.improve(pool, root, k, Q, _seed_design(pool, n), _paths(Y), 10**7, alpha=4, delta=3,
                          start_dim=10, stop=Fraction(1, 100))
    assert _dims(at) == [10] and at["next_dim"] == 13


def test_a_stopped_run_resumed_at_its_next_size_runs_every_size_once_within_one_budget():
    n, Q, budget = 16, 2, 10**7
    Y, _, pool, k, root = _arm(6, n, Q)
    rows = _seed_design(pool, n)
    a = popmusic.improve(pool, root, k, Q, rows, _paths(Y), budget, alpha=4, delta=3, stop=Fraction(1, 2))
    b = popmusic.improve(pool, root, k, Q, a["rows"], _paths(Y), budget - a["nodes"], alpha=4, delta=3,
                         start_dim=a["next_dim"])
    assert _dims(a) + _dims(b) == list(range(4, n, 3)) and a["nodes"] + b["nodes"] <= budget
    assert _is_cover(pool, b["rows"], n, k) and b["upper"] <= a["upper"] <= _upper(pool, rows)


def test_with_no_budget_the_next_size_is_the_first():
    n, Q = 16, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    rows = _seed_design(pool, n)
    assert popmusic.improve(pool, root, k, Q, rows, _paths(Y), 0, alpha=4, delta=3)["next_dim"] == 4
    assert popmusic.improve(pool, root, k, Q, rows, _paths(Y), 0, alpha=4, delta=3, start_dim=10)["next_dim"] == 10


def test_with_alpha_at_the_arms_size_the_next_size_is_alpha():
    n, Q = 10, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    out = popmusic.improve(pool, root, k, Q, _seed_design(pool, n), _paths(Y), 10**6, alpha=n, delta=2,
                           stop=Fraction(1, 2))
    assert out["passes"] == 0 and out["next_dim"] == n


# --- unit: the wiring in solve_exact ------------------------------------------------------------------------------

def _capped(monkeypatch):
    """A 14-unit Q = 3 arm whose quick search and proof stop at their caps."""
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)


def _proof_returns(monkeypatch, pool, rows):
    """The proof stops at its cap holding ``rows``: a design other than the one it started from. Only the proof is
    replaced: POPMUSIC's own trees run as they do."""
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: dict(
        search="node_limit", rows=np.asarray(rows, np.int64), lower=0.0, nodes=0, kept=0, stage="volume",
        seconds=0.0))


def test_a_capped_proof_runs_popmusic_and_certifies_from_its_design(monkeypatch):
    """After a capped proof that holds a design other than the one it started from, POPMUSIC improves the proof's
    design with the arm's centred paths and its budget, and the certify rounds start from POPMUSIC's design and
    bound; the diagnostics report its counts."""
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
    assert len(seen) == 2 and seen[1]["limit"] == 777
    assert sorted(seen[1]["rows"].tolist()) == sorted(seed_rows.tolist())
    assert np.allclose(seen[1]["paths"], _paths(Y)[idx])
    out = real_imp(pool, root, k, Q, seen[1]["rows"], _paths(Y), 777)
    assert len(certs) == 1 and certs[0]["z_up"] == out["upper"]
    assert sorted(certs[0]["rows"].tolist()) == sorted(out["rows"].tolist())
    assert d["popmusic_nodes"] == out["nodes"] and d["popmusic_passes"] == out["passes"]
    assert d["popmusic_improved"] == out["improved"] and d["popmusic_start"] == float(out["start_upper"])
    assert d["search_nodes"] >= d["start_popmusic_nodes"] + d["popmusic_nodes"] + d["certify_nodes"]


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
    assert d["start_popmusic_nodes"] > 0 and d["popmusic_nodes"] > 0
    assert d["search_nodes"] == int(prog[cover.P_TOTAL])


def test_a_better_popmusic_design_is_the_one_returned_with_its_certified_gap(monkeypatch):
    """When the certify budget runs out, the design returned is POPMUSIC's and the gap is measured from it."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _capped(monkeypatch)
    opt = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    monkeypatch.setattr(popmusic, "improve", lambda pl, rt, kk, q, rows, paths, limit, **kw: dict(
        rows=np.asarray(opt, dtype=np.int64), upper=_upper(pool, opt), start_upper=_upper(pool, rows), passes=1,
        subproblems=1, improved=1, nodes=5, seconds=0.0, start_dim=popmusic.ALPHA, next_dim=n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = columns.solve_exact(idx, Y, Q, certify_node_limit=1)
    assert d["objective_value"] == pytest.approx(float(pool.cost[opt].sum()), rel=1e-12)
    assert d["start_popmusic_nodes"] == 5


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
                                passes=1, subproblems=1, improved=1, nodes=0, seconds=0.0,
                                start_dim=popmusic.ALPHA, next_dim=n))
    certs = []
    monkeypatch.setattr(columns, "_certify", lambda pl, rt, kk, q, z_up, rows, limit, **kw: certs.append(
        (z_up, sorted(np.asarray(rows).tolist()))) or real_cert(pl, rt, kk, q, z_up, rows, limit, **kw))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        columns.solve_exact(idx, Y, Q, certify_node_limit=1)
    assert len(starts) == 2 and sorted(starts[1].tolist()) == sorted(np.asarray(opt).tolist())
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


def test_a_capped_proof_from_the_first_mips_design_runs_popmusic_too(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(13, n, Q)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)
    seen, real = [], popmusic.improve
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: seen.append(1) or real(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q)
    assert seen == [1] and d["search_start"] == "first_mip" and d["start_popmusic_passes"] >= 0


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
        calls.append(dict(rows=sorted(np.asarray(rows).tolist()), limit=limit, paths=np.array(paths), kw=kw, out=out))
        return out
    monkeypatch.setattr(popmusic, "improve", rec)
    return calls


def test_smoke_the_proof_starts_from_popmusics_design_of_the_incumbent(monkeypatch):
    """When the quick search stops at its cap, POPMUSIC improves the incumbent (the best of the start, window and
    quick designs) with the arm's centred paths and its budget, and the proof starts from POPMUSIC's design and
    upper bound."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    _capped(monkeypatch)
    proofs, calls = _record_proofs(monkeypatch), _record_improve(monkeypatch)
    order, real_proof, real_imp = [], columns._search_from, popmusic.improve
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: order.append("proof") or real_proof(*a, **kw))
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: order.append("popmusic") or real_imp(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=777)
    assert order[:2] == ["popmusic", "proof"]
    first = calls[0]
    assert first["limit"] == 777 and np.allclose(first["paths"], _paths(Y)[idx])
    assert _is_cover(pool, first["rows"], n, k)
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
    """``start_popmusic_*`` report the run on the proof's start, and its nodes count in ``search_nodes``, which ends
    equal to the progress array's total."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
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


def test_the_proof_from_the_first_mips_design_starts_from_popmusics_design_too(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(13, n, Q)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)
    proofs, calls = _record_proofs(monkeypatch), _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q)
    assert d["search_start"] == "first_mip"
    out = calls[0]["out"]
    assert proofs[0] == (out["upper"], sorted(np.asarray(out["rows"]).tolist()))
    assert d["start_popmusic_nodes"] == out["nodes"]


def test_popmusic_after_the_proof_is_skipped_when_the_proof_kept_popmusics_design(monkeypatch):
    """POPMUSIC is deterministic, so a capped proof that found nothing below POPMUSIC's design would hand it back the
    design it ended on: the second run is skipped and the rounds start from that design."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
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
    _capped(monkeypatch)
    seed_rows = _seed_design(pool, n)
    opt = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    seen = []
    monkeypatch.setattr(popmusic, "improve", lambda pl, rt, kk, q, rows, paths, limit, **kw: seen.append(
        sorted(np.asarray(rows).tolist())) or dict(rows=np.asarray(rows if len(seen) > 1 else seed_rows, np.int64),
        upper=_upper(pool, rows if len(seen) > 1 else seed_rows), start_upper=_upper(pool, rows), passes=1,
        subproblems=1, improved=0, nodes=3, seconds=0.0, start_dim=popmusic.ALPHA, next_dim=n))
    monkeypatch.setattr(vtree, "search", lambda *a, **kw: cover.CoverSearch(
        "node_limit", np.asarray(opt, np.int64), float(_upper(pool, opt)), -np.inf, 1, stage="volume"))
    _, d = columns.solve_exact(idx, Y, Q)
    assert len(seen) == 2 and seen[1] == sorted(np.asarray(opt).tolist())
    assert d["popmusic_nodes"] == 3 and d["start_popmusic_nodes"] == 3


def test_a_zero_popmusic_budget_skips_it_on_the_start_too(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
    called = []
    monkeypatch.setattr(popmusic, "improve", lambda *a, **kw: called.append(1))
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=0)
    assert called == [] and not any(key.startswith("start_popmusic") for key in d)


def test_a_zero_certify_budget_still_improves_the_start(monkeypatch):
    """``certify_node_limit=0`` leaves a capped proof to the MIP loop; the proof still starts from POPMUSIC's
    design, and no POPMUSIC runs after it."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _capped(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=0)
    assert len(calls) == 1 and d["mip_solves"] >= 1 and "popmusic_nodes" not in d
    assert d["start_popmusic_nodes"] == calls[0]["out"]["nodes"]


# --- unit: the start's run stops at a fraction of the arm, and a capped proof's run resumes ----------------------

def _tail(monkeypatch):
    """The capped 14-unit Q = 3 arm with clusters from 4 markets by 2: the start's run stops at two thirds of the
    arm, after the sizes 4, 6 and 8, and leaves 10 and 12."""
    _capped(monkeypatch)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)


def _proof_keeps(monkeypatch):
    """The proof stops at its cap holding the design it started from."""
    monkeypatch.setattr(columns, "_search_from", lambda pl, rt, kk, q, limit, z_up, rows, **kw: dict(
        search="node_limit", rows=np.asarray(rows, np.int64), lower=0.0, nodes=0, kept=0, stage="volume",
        seconds=0.0))


def test_the_starts_run_stops_at_two_thirds_of_the_arm_and_reports_its_next_size(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _tail(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q)
    assert popmusic.STOP == Fraction(2, 3)
    assert calls[0]["kw"]["stop"] == popmusic.STOP and _dims(calls[0]["out"]) == [4, 6, 8]
    assert d["start_popmusic_next_dim"] == calls[0]["out"]["next_dim"] == 10


def test_a_capped_proof_resumes_popmusic_at_the_next_size_with_the_budget_left(monkeypatch):
    """After a capped proof, POPMUSIC resumes at the size the start's run stopped before, with what the start's run
    left of the one budget, on the proof's design even when it is the design the start's run returned."""
    n, Q, budget = 14, 3, 10**6
    Y, idx, *_ = _arm(2, n, Q)
    _tail(monkeypatch)
    _proof_keeps(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=budget)
    first, tail = calls
    assert tail["rows"] == sorted(np.asarray(first["out"]["rows"]).tolist())
    assert tail["kw"]["start_dim"] == 10 and tail["kw"].get("stop") is None
    assert tail["limit"] == budget - first["out"]["nodes"] and _dims(tail["out"]) == [10, 12]
    assert d["popmusic_start_dim"] == 10 and d["popmusic_nodes"] == tail["out"]["nodes"]
    assert d["start_popmusic_nodes"] + d["popmusic_nodes"] <= budget


def test_a_resumed_run_starts_from_the_capped_proofs_own_design(monkeypatch):
    n, Q, budget = 14, 3, 10**6
    Y, idx, pool, k, root = _arm(2, n, Q)
    _tail(monkeypatch)
    seed_rows = _seed_design(pool, n)
    _proof_returns(monkeypatch, pool, seed_rows)
    calls = _record_improve(monkeypatch)
    columns.solve_exact(idx, Y, Q, popmusic_node_limit=budget)
    first, tail = calls
    assert tail["rows"] == sorted(seed_rows.tolist()) != sorted(np.asarray(first["out"]["rows"]).tolist())
    assert tail["kw"]["start_dim"] == 10 and tail["limit"] == budget - first["out"]["nodes"]


def test_an_arm_the_proof_proves_runs_no_tail(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q)
    assert d["search"] == "proved" and len(calls) == 1 and calls[0]["out"]["next_dim"] == 10
    assert "popmusic_nodes" not in d and "popmusic_start_dim" not in d


def test_with_no_stop_the_start_runs_every_size_and_the_skip_rule_holds(monkeypatch):
    """With ``popmusic.STOP`` None the start's run goes through every size, and a capped proof that kept its design
    runs no POPMUSIC after it."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _tail(monkeypatch)
    monkeypatch.setattr(popmusic, "STOP", None)
    _proof_keeps(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q)
    assert calls[0]["kw"]["stop"] is None and _dims(calls[0]["out"]) == [4, 6, 8, 10, 12]
    assert len(calls) == 1 and "popmusic_nodes" not in d and d["start_popmusic_next_dim"] == 14


def test_a_start_that_spent_the_budget_leaves_no_tail(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _tail(monkeypatch)
    _proof_keeps(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=1)
    assert calls[0]["out"]["nodes"] == 1 and calls[0]["out"]["next_dim"] < n
    assert len(calls) == 1 and "popmusic_nodes" not in d


def test_with_no_certify_budget_the_start_runs_every_size(monkeypatch):
    """``certify_node_limit=0`` leaves a capped proof to the MIP loop, where no run resumes: the start's run does
    not stop."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _tail(monkeypatch)
    calls = _record_improve(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=0)
    assert calls[0]["kw"]["stop"] is None and _dims(calls[0]["out"]) == [4, 6, 8, 10, 12] and len(calls) == 1


def test_the_stop_and_the_resume_are_logged_when_verbose(monkeypatch, caplog):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _tail(monkeypatch)
    _proof_keeps(monkeypatch)
    with caplog.at_level(logging.INFO, logger=columns.__name__):
        _, d = columns.solve_exact(idx, Y, Q, popmusic_node_limit=10**6, verbose=True)
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == columns.__name__)
    left = 10**6 - d["start_popmusic_nodes"]
    assert f"POPMUSIC on the proof's start stops before clusters of 10 of 14 markets, {left:,} nodes left" in text
    assert f"POPMUSIC on the capped proof's design resumes at clusters of 10 markets with {left:,} nodes" in text


# --- failures -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1, 2.5, True, "10"])
def test_an_invalid_popmusic_budget_is_refused_by_name(bad):
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    with pytest.raises(MlsynthConfigError, match="popmusic_node_limit"):
        columns.solve_exact(idx, Y, Q, popmusic_node_limit=bad)


@pytest.mark.parametrize("kw,name", [(dict(node_limit=-1), "node_limit"), (dict(node_limit=True), "node_limit"),
                                     (dict(alpha=1), "alpha"), (dict(alpha=2.0), "alpha"), (dict(delta=0), "delta"),
                                     (dict(sub_limit=0), "sub_limit"), (dict(stop=0), "stop"),
                                     (dict(stop=-0.5), "stop"), (dict(stop=1.5), "stop"),
                                     (dict(stop=Fraction(3, 2)), "stop"), (dict(stop=True), "stop"),
                                     (dict(stop="1/2"), "stop"), (dict(stop=float("nan")), "stop"),
                                     (dict(stop=float("inf")), "stop"), (dict(start_dim=3), "start_dim"),
                                     (dict(start_dim=-1), "start_dim"), (dict(start_dim=6.0), "start_dim"),
                                     (dict(start_dim=True), "start_dim")])
def test_improve_refuses_invalid_settings_by_name(kw, name):
    n, Q = 10, 2
    Y, _, pool, k, root = _arm(3, n, Q)
    args = dict(node_limit=100, alpha=4, delta=2, sub_limit=10)
    args.update(kw)
    limit = args.pop("node_limit")
    with pytest.raises(MlsynthConfigError, match=name):
        popmusic.improve(pool, root, k, Q, _seed_design(pool, n), _paths(Y), limit, **args)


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
       alpha=st.integers(2, 8), delta=st.integers(1, 4), sub=st.integers(1, 500), pairs=st.integers(1, 7))
def test_property_improve_returns_a_cover_between_the_optimum_and_its_start(seed, n, Q, budget, alpha, delta, sub,
                                                                            pairs):
    """Property: over arms, sizes, floors and every setting, the design returned is an exact cover with at least k
    groups, its upper bound at least the optimum's and at most the start's, and its nodes within the budget."""
    if not columns.feasible(n, Q, pairs):
        return
    Y, _, pool, k, root = _arm(seed, n, Q, min_pairs=pairs)
    start = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 1).rows
    if start.size == 0:
        start = _seed_design(pool, n)
    if not _is_cover(pool, start, n, k):
        return
    out = popmusic.improve(pool, root, k, Q, start, _paths(Y), budget, alpha=alpha, delta=delta, sub_limit=sub)
    assert _is_cover(pool, out["rows"], n, k)
    assert _optimum(pool, root, k, Q) <= out["upper"] <= _upper(pool, start) and out["nodes"] <= budget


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


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(6, 14), Q=st.integers(1, 3), alpha=st.integers(2, 8),
       delta=st.integers(1, 4), stop=st.fractions(min_value=Fraction(1, 50), max_value=1),
       budget=st.integers(0, 3000), lift=st.one_of(st.none(), st.integers(0, 6)))
def test_property_a_stopped_run_passes_only_at_sizes_within_the_stop(seed, n, Q, alpha, delta, stop, budget, lift):
    """Property: from its first size (alpha, or start_dim) a run passes one size at a time by delta, below the arm's
    size and, after the first, at most stop * n; next_dim is the size after its last pass; it ends at the arm's size,
    past the stop, or with the budget spent; and its design is a cover between the optimum and its start."""
    if not columns.feasible(n, Q, 1):
        return
    Y, _, pool, k, root = _arm(seed, n, Q)
    start = _start(pool, root, k, Q, n)
    if start is None:
        return
    first = alpha if lift is None else alpha + lift
    out = popmusic.improve(pool, root, k, Q, start, _paths(Y), budget, alpha=alpha, delta=delta, stop=stop,
                           start_dim=None if lift is None else first)
    dims = _dims(out)
    assert dims == list(range(first, first + delta * len(dims), delta)) and out["start_dim"] == first
    assert all(d < n for d in dims) and all(d <= stop * n for d in dims[1:])
    assert out["next_dim"] == (dims[-1] + delta if dims else first)
    assert out["next_dim"] >= n or out["next_dim"] > stop * n or out["nodes"] == budget
    assert _is_cover(pool, out["rows"], n, k) and out["nodes"] <= budget
    assert _optimum(pool, root, k, Q) <= out["upper"] <= _upper(pool, start)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 14), Q=st.integers(1, 3), alpha=st.integers(2, 6),
       delta=st.integers(1, 3), stop=st.fractions(min_value=Fraction(1, 50), max_value=1))
def test_property_a_stopped_run_and_its_resume_pass_at_every_size_of_one_run(seed, n, Q, alpha, delta, stop):
    """Property: a run stopped at ``stop`` and resumed on its design at its next size, with the budget it left, pass
    at the sizes one unstopped run passes at, end no higher than the stopped run, and spend at most the budget."""
    budget = 10**7
    if not columns.feasible(n, Q, 1):
        return
    Y, _, pool, k, root = _arm(seed, n, Q)
    start = _start(pool, root, k, Q, n)
    if start is None:
        return
    kw = dict(alpha=alpha, delta=delta)
    full = popmusic.improve(pool, root, k, Q, start, _paths(Y), budget, **kw)
    a = popmusic.improve(pool, root, k, Q, start, _paths(Y), budget, stop=stop, **kw)
    assert full["nodes"] < budget
    dims = _dims(a)
    if a["next_dim"] < n:
        assert a["next_dim"] > stop * n
        b = popmusic.improve(pool, root, k, Q, a["rows"], _paths(Y), budget - a["nodes"], start_dim=a["next_dim"],
                             **kw)
        dims += _dims(b)
        assert b["upper"] <= a["upper"] and a["nodes"] + b["nodes"] <= budget and _is_cover(pool, b["rows"], n, k)
    assert dims == _dims(full)


_VALUES = st.one_of(st.none(), st.booleans(), st.integers(-3, 30), st.floats(allow_nan=True, allow_infinity=True),
                    st.fractions(), st.text(max_size=3))


@settings(max_examples=60, deadline=None)
@given(stop=_VALUES, start_dim=_VALUES)
def test_property_stop_and_start_dim_are_refused_by_name_outside_their_domains(stop, start_dim):
    """Property: ``stop`` is accepted exactly when it is None or a number (int, float or Fraction, not bool) in
    (0, 1], and ``start_dim`` exactly when it is None or an integer of at least alpha; the first refused is named."""
    n, Q, alpha = 10, 2, 4
    Y, _, pool, k, root = _ARM_10
    ok_stop = stop is None or (isinstance(stop, (int, float, Fraction)) and not isinstance(stop, bool)
                               and 0 < stop <= 1)
    ok_start = start_dim is None or (isinstance(start_dim, int) and not isinstance(start_dim, bool)
                                     and start_dim >= alpha)
    call = lambda: popmusic.improve(pool, root, k, Q, _seed_design(pool, n), _paths(Y), 0,  # noqa: E731
                                    alpha=alpha, delta=2, stop=stop, start_dim=start_dim)
    if ok_stop and ok_start:
        assert call()["passes"] == 0
    else:
        with pytest.raises(MlsynthConfigError, match="start_dim" if not ok_start else "stop"):
            call()


_ARM_10 = _arm(3, 10, 2)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.sampled_from([2, 3]), alpha=st.integers(2, 4),
       delta=st.integers(1, 2), pm=st.sampled_from([0, 1, 50, 10**6]),
       stop=st.sampled_from([None, Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), 1]),
       cert=st.sampled_from([0, 50, 10**7]))
def test_property_solve_exact_resumes_where_the_start_stopped_within_one_budget(seed, n, Q, alpha, delta, pm, stop,
                                                                                cert):
    """Property: over budgets and stops, the start's run stops only when a certificate can follow; POPMUSIC after a
    capped proof resumes exactly when the start's run stopped with budget left, at its next size and with what it
    left; the two runs spend at most the one budget; and the design and bound bracket the optimum."""
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    z = float(_optimum(pool, columns.root_lp(pool, k), k, Q))
    calls, real = [], popmusic.improve

    def rec(pl, rt, kk, q, rows, paths, limit, **kw):
        out = real(pl, rt, kk, q, rows, paths, limit, **kw)
        calls.append(dict(limit=limit, kw=kw, out=out))
        return out
    saved = (cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT, popmusic.ALPHA, popmusic.DELTA, popmusic.STOP,
             popmusic.improve)
    cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT = 1, 1
    popmusic.ALPHA, popmusic.DELTA, popmusic.STOP, popmusic.improve = alpha, delta, stop, rec
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=cert, popmusic_node_limit=pm)
    finally:
        (cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT, popmusic.ALPHA, popmusic.DELTA, popmusic.STOP,
         popmusic.improve) = saved
    assert d["objective_value"] >= z * (1 - 1e-9)
    if d.get("dual_bound") is not None:
        assert d["dual_bound"] <= z * (1 + 1e-9) + 1e-12
    if not calls:
        return
    first = calls[0]
    assert first["kw"]["stop"] == (stop if cert > 0 else None)
    stopped = first["out"]["next_dim"] < n and first["out"]["nodes"] < pm
    resumed = [c for c in calls[1:] if c["kw"].get("start_dim") is not None]
    assert bool(resumed) == (stopped and "certify_rounds" in d)
    if resumed:
        tail = resumed[0]
        assert first["out"]["next_dim"] > stop * n and tail["kw"]["start_dim"] == first["out"]["next_dim"]
        assert tail["limit"] == pm - first["out"]["nodes"] and first["out"]["nodes"] + tail["out"]["nodes"] <= pm
        assert d["popmusic_start_dim"] == tail["kw"]["start_dim"]
