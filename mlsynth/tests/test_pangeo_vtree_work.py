"""The work budget of the volume tree (:func:`mlsynth.utils.pangeo_helpers.vtree.search`).

A node cap does not bound a tree's time: a node costs about as much as the groups still open at it, and on the
Trimmed Match example data (174 geos, Q = 2) that ran from 20 groups on one window's working depth to 600 thousand on
another's, 60 microseconds to 110 milliseconds a node. The tree therefore also counts its work in group visits: the
groups each bounded node's volume step prices, the groups its bound pass reads, and the parent's open groups scanned
to build each child's list. ``work_limit`` stops the tree, like ``node_limit``, before it places a node once the
count has reached the limit.

The tests hold the count to a reference that replays the tree's control flow in Python over the same compiled steps
(:func:`_reference`), and hold the stop to the node cap: a tree stopped by its work limit is the tree stopped by a
node limit at the node count it reached, field for field.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, vtree

_BIG = np.iinfo(np.int64).max


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q, min_pairs=1):
    pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
    k = columns.min_groups(n, Q, min_pairs)
    return pool, columns.root_lp(pool, k), k


class _Stop(Exception):
    pass


def _reference(pool, root, keep, k, best_up, T, fix, node_limit=_BIG, work_limit=_BIG, kappa=vtree.PRICING_KAPPA):
    """The tree's search without its covered-set table, depth first in Python, each node bounded by the kernel's own
    volume step and bound pass; returns (stopped, best, sorted design positions, nodes, work)."""
    n = int(pool.unit_indices.size)
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    clo = np.ascontiguousarray(pool.cost_lo[keep], dtype=float)
    cup = np.ascontiguousarray(pool.cost_up[keep], dtype=float)
    C, W = mem.shape
    Wd = vtree._words(n)
    gm = vtree._group_masks(mem, Wd)
    pib, xt, xbar = np.empty(n), np.empty(C), np.empty(C)
    v, r0, r1, pit, pf = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    rcv, act, rcl = np.empty(C), np.empty(C, dtype=np.int64), np.empty(C)
    sup, ins, newp = np.empty(C, dtype=np.int64), np.zeros(C, dtype=np.int8), np.empty(C, dtype=np.int64)
    s = dict(nodes=0, work=0, best=float(best_up), design=[], lowest=np.inf)
    s["tgt"] = cover.gap_target(s["best"], 0.0, 0.0)

    def has(m, u):
        return bool((int(m[u >> 6]) >> (u & 63)) & 1)

    def node(d, opn, unc, pin, s_in, flo, fab, fup, fua, chosen):
        kk = k - d if k > d else 0
        f_lo = vtree._low(flo, fab, d)
        target = s["tgt"] - f_lo
        no = opn.size
        s_out, _, priced = vtree._volume(mem, clo, opn, 0, no, unc, n, kk, pin, s_in, target, T, pib, xt, xbar, v,
                                         r0, r1, pit, rcv, act, pf, float(kappa), sup, ins, newp)
        s["work"] += int(priced)
        L = vtree._bound_at(mem, clo, opn, 0, no, pib, s_out, unc, n, kk, rcl)
        s["work"] += no
        tot = L + f_lo
        tot = tot - (vtree._gam(2) * abs(tot) + vtree._ETA)
        if tot >= s["tgt"]:
            return
        pis, sig = pib.copy(), s_out
        if fix:
            kept = []
            for i in range(no):
                lo = rcl[i]
                if lo > 0.0:
                    tj = L + lo + f_lo
                    tj = tj - (vtree._gam(3) * (abs(L) + lo + abs(f_lo)) + vtree._ETA)
                    if tj >= s["tgt"]:
                        continue
                kept.append(opn[i])
            opn = np.asarray(kept, dtype=np.int64)
        cnt = np.zeros(n, dtype=np.int64)
        for j in opn:
            for u in mem[j]:
                if u >= 0:
                    cnt[u] += 1
        g0, cmin = -1, C + 1
        for u in range(n):
            if has(unc, u) and cnt[u] < cmin:
                cmin, g0 = cnt[u], u
        if cmin == 0:
            return
        cands = [j for j in opn if has(gm[j], g0)]
        keys = []
        for j in cands:
            rcj = clo[j]
            for u in mem[j]:
                if u >= 0:
                    rcj -= pis[u]
            keys.append(rcj)
        order = np.argsort(np.asarray(keys, dtype=float), kind="mergesort")
        for a in (cands[i] for i in order):
            if s["nodes"] >= node_limit or s["work"] >= work_limit:
                raise _Stop
            s["nodes"] += 1
            kid = unc & ~gm[a]
            if not kid.any():
                if d + 1 >= k:
                    picked = chosen + [a]
                    us = sum(cup[e] for e in picked)
                    ua = sum(abs(cup[e]) for e in picked)
                    ls = sum(clo[e] for e in picked)
                    la = sum(abs(clo[e]) for e in picked)
                    s["lowest"] = min(s["lowest"], vtree._low(ls, la, d + 1))
                    up = vtree._up(us, ua, d + 1)
                    if up < s["best"]:
                        s["best"] = up
                        s["tgt"] = cover.gap_target(up, 0.0, 0.0)
                        s["design"] = picked
                continue
            child = np.asarray([j for j in opn if not (gm[j] & gm[a]).any()], dtype=np.int64)
            s["work"] += opn.size
            if child.size == 0:
                continue
            node(d + 1, child, kid, pis, sig, flo + clo[a], fab + abs(clo[a]), fup + cup[a], fua + abs(cup[a]),
                 chosen + [a])

    unc0 = vtree._mask_of(np.arange(n), Wd)
    pi0 = np.ascontiguousarray(root.pi, dtype=float)
    stopped = False
    try:
        node(0, np.arange(C, dtype=np.int64), unc0, pi0, float(max(root.sigma, 0.0)), 0.0, 0.0, 0.0, 0.0, [])
    except _Stop:
        stopped = True
    return stopped, s["best"], sorted(int(j) for j in s["design"]), s["nodes"], s["work"]


def _search(pool, root, k, best_up=np.inf, node_limit=10**8, **kw):
    kw.setdefault("table_entries", 0)
    return vtree.search(pool, root, np.arange(len(pool)), k, best_up, node_limit, **kw)


def _same(a, b):
    assert (a.status, a.nodes, a.work, a.upper, a.lower) == (b.status, b.nodes, b.work, b.upper, b.lower)
    assert np.array_equal(a.rows, b.rows)


# ----------------------------------------------------------------------------- smoke


def test_smoke_the_tree_reports_its_work():
    pool, root, k = _arm(3, 12, 2)
    res = _search(pool, root, k)
    assert res.status == "proved" and res.nodes > 0
    assert isinstance(res.work, int) and res.work >= len(pool), "the root's bound pass alone reads every group"


# ----------------------------------------------------------------------------- the count


@pytest.mark.parametrize("seed,n,Q,min_pairs", [(1, 10, 2, 1), (2, 9, 3, 1), (4, 12, 2, 3), (6, 11, 2, 1),
                                               (8, 30, 1, 1)])
@pytest.mark.parametrize("iterations,fix", [(0, False), (20, True), (50, True)])
def test_the_work_is_the_group_visits_of_the_reference(seed, n, Q, min_pairs, iterations, fix):
    pool, root, k = _arm(seed, n, Q, min_pairs)
    res = _search(pool, root, k, iterations=iterations, fix=fix)
    stopped, best, design, nodes, work = _reference(pool, root, np.arange(len(pool)), k, np.inf, iterations, fix)
    assert (res.status == "node_limit") == stopped and res.nodes == nodes and res.upper == best
    assert sorted(res.rows.tolist()) == design
    assert res.work == work, "the tree counts the groups priced, bounded and scanned to build each child"


def test_the_work_of_a_capped_tree_is_the_reference_up_to_the_cap():
    pool, root, k = _arm(5, 14, 3)
    for limit in (1, 7, 40, 300):
        res = _search(pool, root, k, node_limit=limit, iterations=30)
        stopped, best, design, nodes, work = _reference(pool, root, np.arange(len(pool)), k, np.inf, 30, True,
                                                        node_limit=limit)
        assert res.status == "node_limit" and stopped
        assert res.nodes == nodes == limit and res.work == work


def test_the_work_does_not_depend_on_kappa_beyond_the_groups_priced():
    # kappa changes the groups the volume step prices and nothing else: the tree is the same, and the work moves by
    # the pricing alone, more at kappa 0 (every group at every step).
    pool, root, k = _arm(5, 14, 3)
    full = _search(pool, root, k, kappa=0.0)
    lazy = _search(pool, root, k)
    assert (full.nodes, full.upper) == (lazy.nodes, lazy.upper)
    assert full.work > lazy.work


# ----------------------------------------------------------------------------- the stop


@pytest.mark.parametrize("seed,n,Q", [(5, 14, 3), (2, 12, 2), (8, 13, 2)])
def test_a_tree_stopped_by_its_work_is_the_tree_stopped_at_its_node_count(seed, n, Q):
    pool, root, k = _arm(seed, n, Q)
    full = _search(pool, root, k)
    for frac in (0.0, 0.01, 0.1, 0.5, 0.9):
        W = int(frac * full.work)
        a = _search(pool, root, k, work_limit=W)
        b = _search(pool, root, k, node_limit=a.nodes)
        if a.status == "proved":
            _same(a, full)
            continue
        _same(a, b)
        assert a.work >= W, "the tree stops only once its work reaches the limit"
        if a.nodes > 0:
            c = _search(pool, root, k, node_limit=a.nodes - 1)
            assert c.work < W, "one node earlier the work was still below the limit"


def test_a_work_limit_equal_to_a_capped_trees_work_stops_where_it_stopped():
    """The stop tests ``work >= work_limit``: a limit equal to the work of the tree capped at N nodes stops the tree
    at N nodes, not one later."""
    pool, root, k = _arm(5, 14, 3)
    full = _search(pool, root, k)
    for N in (1, 2, 5, 17, full.nodes // 2):
        b = _search(pool, root, k, node_limit=N)
        assert b.status == "node_limit"
        _same(_search(pool, root, k, work_limit=b.work), b)


def test_a_work_limit_at_or_above_the_work_changes_nothing():
    pool, root, k = _arm(5, 14, 3)
    full = _search(pool, root, k)
    _same(_search(pool, root, k, work_limit=full.work + 1), full)
    _same(_search(pool, root, k, work_limit=10**18), full)


def test_the_tighter_of_the_two_limits_stops_the_tree():
    pool, root, k = _arm(5, 14, 3)
    full = _search(pool, root, k)
    by_work = _search(pool, root, k, work_limit=full.work // 3)
    by_nodes = _search(pool, root, k, node_limit=max(by_work.nodes // 2, 1))
    both = _search(pool, root, k, node_limit=max(by_work.nodes // 2, 1), work_limit=full.work // 3)
    _same(both, by_nodes)
    both = _search(pool, root, k, node_limit=by_work.nodes * 2, work_limit=full.work // 3)
    _same(both, by_work)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 13), Q=st.integers(1, 3), min_pairs=st.integers(1, 3),
       frac=st.floats(0.0, 1.2), iterations=st.integers(0, 60), fix=st.booleans(), table=st.booleans(),
       incumbent=st.booleans())
def test_property_the_work_stop_is_a_node_stop(seed, n, Q, min_pairs, frac, iterations, fix, table, incumbent):
    if not columns.feasible(n, Q, min_pairs):
        return
    pool, root, k = _arm(seed, n, Q, min_pairs)
    kw = dict(iterations=iterations, fix=fix, table_entries=None if table else 0)
    full = _search(pool, root, k, **kw)
    best_up = full.upper * 1.05 if incumbent and np.isfinite(full.upper) else np.inf
    full = _search(pool, root, k, best_up=best_up, **kw)
    W = int(frac * full.work)
    a = _search(pool, root, k, best_up=best_up, work_limit=W, **kw)
    if a.status == "proved":
        _same(a, full)
        return
    _same(a, _search(pool, root, k, best_up=best_up, node_limit=a.nodes, **kw))
    assert a.work >= W
    assert a.work <= full.work, "a capped tree's work is a prefix of the full tree's"


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 12), Q=st.integers(1, 3), limit=st.integers(0, 400))
def test_property_the_work_grows_with_the_nodes(seed, n, Q, limit):
    if not columns.feasible(n, Q, 1):
        return
    pool, root, k = _arm(seed, n, Q)
    a = _search(pool, root, k, node_limit=limit)
    b = _search(pool, root, k, node_limit=limit + 1)
    assert a.work <= b.work and a.nodes <= b.nodes


# ----------------------------------------------------------------------------- edges


def test_a_zero_work_limit_bounds_the_root_and_places_nothing():
    pool, root, k = _arm(3, 12, 2)
    res = _search(pool, root, k, work_limit=0)
    assert res.nodes == 0 and res.status == "node_limit"
    assert res.work >= len(pool), "the root is bounded before the first placement is weighed against the limit"
    _same(res, _search(pool, root, k, node_limit=0))


def test_no_groups_do_no_work():
    pool, root, k = _arm(3, 10, 2)
    res = vtree.search(pool, root, np.zeros(0, dtype=np.int64), k, np.inf, 10, work_limit=0)
    assert res.status == "proved" and res.nodes == 0 and res.work == 0


def test_a_root_pruned_by_its_bound_does_only_the_roots_work():
    pool, root, k = _arm(3, 10, 2)
    res = _search(pool, root, k, best_up=float(root.bound) * 0.5)
    assert res.status == "proved" and res.nodes == 0
    assert len(pool) <= res.work <= 2 * len(pool), "the root's pricing and bound pass, no step taken"


def test_the_search_that_does_not_count_reports_no_work():
    # cover.search has no work count: its CoverSearch carries 0.
    assert cover.CoverSearch("proved", np.zeros(0, dtype=np.int64), 1.0, 1.0, 0).work == 0


# ----------------------------------------------------------------------------- failures


@pytest.mark.parametrize("bad", [-1, -10**12, 1.5, float("inf"), float("nan"), True, "100", np.float64(3.0)])
def test_a_work_limit_that_is_not_a_non_negative_integer_is_refused(bad):
    pool, root, k = _arm(2, 10, 2)
    with pytest.raises(MlsynthConfigError, match="work_limit"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10, work_limit=bad)


def test_an_integer_work_limit_of_numpy_type_is_accepted():
    pool, root, k = _arm(2, 10, 2)
    a = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6, work_limit=np.int64(50))
    b = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6, work_limit=50)
    _same(a, b)
