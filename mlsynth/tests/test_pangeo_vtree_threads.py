"""The volume tree in deterministic rounds on threads (:func:`vtree.search` with ``threads``).

With ``threads`` set, the tree is searched as a queue of tasks, each a path of groups and the candidates left at its
end (:func:`vtree._rounds`): a round runs the first ``ROUND_TASKS`` of them with the bound the round began with,
each for at most ``ROUND_CAP`` nodes, and a task stopped by its cap is replaced by its frontier. A round's tasks
and their inputs depend on nothing a thread does, so the result is the same for every thread count.

Three defects of the study this came from are pinned here (``benchmarks/studies/supergeo/threads/README.md``, Root
cause of the wrong design): a task's saved candidates filtered by the unit its node branches on when bounded again;
the same at a forced step of its path; and a node cap that counts the replayed path.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, vtree

_ARMS = {}
_E = np.zeros(0, dtype=np.int64)


def _arm(seed, n, Q=2, T=12):
    """A random-walk arm, its root LP and its optimum by the serial tree with no incumbent."""
    if (seed, n, Q) not in _ARMS:
        rng = np.random.default_rng(seed)
        Y = rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * 5.0
        pool = columns.score_columns(np.arange(n), Y, Q)
        k = columns.min_groups(n, Q, 1)
        root = columns.root_lp(pool, k)
        ser = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9)
        assert ser.status == "proved"
        _ARMS[(seed, n, Q)] = (pool, k, root, float(ser.upper))
    return _ARMS[(seed, n, Q)]


def _search(seed, n, slack, Q=2, node_limit=10**9, **kw):
    """The search below a bound ``slack`` above the serial optimum, over the groups that bound cannot exclude."""
    pool, k, root, opt = _arm(seed, n, Q)
    z = opt * (1 + slack)
    keep = np.flatnonzero(np.asarray(root.reduced_costs) <= z - root.bound)
    return vtree.search(pool, root, keep, k, z, node_limit, **kw), opt, pool, k, z


def _small_rounds(monkeypatch, tasks=2, cap=5):
    monkeypatch.setattr(vtree, "ROUND_TASKS", tasks)
    monkeypatch.setattr(vtree, "ROUND_CAP", cap)


def _is_design(pool, rows, n, k):
    units = sorted(int(u) for j in rows for u in pool.members[j] if u >= 0)
    return units == list(range(n)) and len(rows) >= k


def _close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _kernel(pool, root, keep, k, best, node_limit, path=_E, allow=_E, work_limit=None):
    n = int(pool.unit_indices.size)
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    return vtree._tree(mem, vtree._group_masks(mem, vtree._words(n)),
                       np.ascontiguousarray(pool.cost_lo[keep], dtype=float),
                       np.ascontiguousarray(pool.cost_up[keep], dtype=float), n, int(k),
                       np.ascontiguousarray(root.pi, dtype=float), float(max(root.sigma, 0.0)), float(best),
                       vtree.ITERATIONS, True, int(node_limit), cover.new_progress(), 1 << 30,
                       float(vtree.PRICING_KAPPA), 0.0, 0.0, int(vtree.TABLE_ENTRIES), int(vtree.TABLE_START),
                       vtree._WORK_NONE if work_limit is None else int(work_limit), path, allow,
                       *vtree._step_rules(), False, vtree._NO_RC, 0.0, *vtree._layout(mem.shape[1], n))


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_two_threads_prove_the_serial_optimum(monkeypatch):
    _small_rounds(monkeypatch)
    res, opt, pool, k, _ = _search(5, 20, 0.05, threads=2)
    assert res.status == "proved" and res.stage == "volume"
    assert _close(res.upper, opt) and _is_design(pool, res.rows, 20, k)
    assert res.nodes > 0 and res.work > 0


# --- unit ---------------------------------------------------------------------------------------------------------

def test_the_defaults():
    assert vtree.ROUND_TASKS == 32 and vtree.ROUND_CAP == 5000


def test_without_threads_the_tree_is_the_serial_tree(monkeypatch):
    """Unit: ``threads=None`` never enters the rounds."""
    monkeypatch.setattr(vtree, "_rounds", lambda *a, **kw: pytest.fail("the rounds ran"))
    res, opt, _, _, _ = _search(5, 20, 0.05)
    assert _close(res.upper, opt)


def test_the_reproduction_of_the_studys_wrong_design_returns_the_optimum(monkeypatch):
    """Unit: 20 markets, seed 5, a bound 5% above the optimum, one task a round, 5 nodes a task. The study's first
    rules returned 10.276317 here for an optimum of 10.200882."""
    _small_rounds(monkeypatch, 1, 5)
    res, opt, _, _, _ = _search(5, 20, 0.05, threads=1)
    assert opt == pytest.approx(10.200881651535601) and _close(res.upper, opt)


def test_the_second_cause_alone_is_covered(monkeypatch):
    """Unit: the same arm from a bound 30% above the optimum, where the path rule alone lost the optimum."""
    _small_rounds(monkeypatch, 1, 5)
    res, opt, _, _, _ = _search(5, 20, 0.3, threads=1)
    assert _close(res.upper, opt)


def test_a_capped_tree_returns_its_frontier_deepest_first():
    """Unit: a tree stopped by its cap reports, per depth with candidates left, the path to it and they: depths
    descending, every path a prefix of the path below it, every candidate set non-empty, and its groups sharing a
    unit (the one the node branched on)."""
    pool, k, root, opt = _arm(5, 20)
    keep = np.arange(len(pool))
    st, _, _, nodes, _, _, replayed, fdep, fpath, foff, fcand, _ = _kernel(pool, root, keep, k, opt * 1.3, 7)
    assert st == 1 and nodes == 7 and replayed == 0 and fdep.size > 0
    assert list(fdep) == sorted(fdep, reverse=True) and foff[-1] == fcand.size
    for q in range(fdep.size):
        cands = fcand[foff[q]:foff[q + 1]]
        assert cands.size > 0
        shared = set.intersection(*[{int(u) for u in pool.members[keep[j]] if u >= 0} for j in cands])
        assert shared
        if q + 1 < fdep.size:
            assert np.array_equal(fpath[q + 1, :fdep[q + 1]], fpath[q, :fdep[q + 1]])


def test_a_tree_that_ends_has_no_frontier():
    pool, k, root, opt = _arm(5, 12)
    out = _kernel(pool, root, np.arange(len(pool)), k, opt * 1.3, 10**9)
    assert out[0] == 0 and out[7].size == 0 and out[10].size == 0


def test_a_task_replays_its_path_whatever_its_cap():
    """Unit: the node cap counts the nodes at and below the path's end. A task with a cap of 1 places its path's
    nodes and one of its own, so a schedule of such tasks ends (counting the replay handed the task back
    unchanged)."""
    pool, k, root, opt = _arm(5, 20)
    keep = np.arange(len(pool))
    out = _kernel(pool, root, keep, k, opt * 1.3, 40)
    fdep, fpath, foff, fcand = out[7:11]
    q = int(np.argmax(fdep))
    assert fdep[q] >= 2
    path, allow = fpath[q, :fdep[q]].copy(), fcand[foff[q]:foff[q + 1]].copy()
    st, _, _, nodes, _, _, replayed, fd2, _, fo2, fc2, _ = _kernel(pool, root, keep, k, opt * 1.3, 1, path, allow)
    assert replayed == fdep[q] and nodes == 1
    left = [tuple(fc2[fo2[i]:fo2[i + 1]]) for i in range(fd2.size) if fd2[i] == fdep[q]]
    assert st == 0 or left != [tuple(allow)]


def test_a_work_limit_spent_on_the_path_hands_the_task_back_whole():
    """Unit: a limit reached while the path is replayed does not end the task there, where there is no frontier to
    report. The replay finishes and the task comes back as its own frontier, the path and every saved candidate."""
    pool, k, root, opt = _arm(5, 20)
    keep = np.arange(len(pool))
    out = _kernel(pool, root, keep, k, opt * 1.3, 40)
    fdep, fpath, foff, fcand = out[7:11]
    q = int(np.argmax(fdep))
    path, allow = fpath[q, :fdep[q]].copy(), fcand[foff[q]:foff[q + 1]].copy()
    st, _, _, nodes, _, work, replayed, fd2, fp2, fo2, fc2, _ = _kernel(pool, root, keep, k, opt * 1.3, 10**9, path,
                                                                     allow, work_limit=1)
    assert st == 1 and nodes == 0 and replayed == fdep[q] and work > 1
    assert list(fd2) == [fdep[q]] and np.array_equal(fp2[0, :fd2[0]], path)
    assert sorted(fc2) == sorted(allow)


def test_a_stopped_tasks_frontier_takes_its_place_in_the_queue(monkeypatch):
    """Unit: the queue is depth first. With one task a round, a stopped task's frontier runs before the tasks that
    were waiting behind it, in the frontier's own order."""
    seen = []
    kids = {(): [(1,), (2,)], (1,): [(1, 3), (1, 4)]}

    def fake(*a):
        path = tuple(int(g) for g in a[20])  # the task's path, after the 20 arguments every tree takes
        seen.append(path)
        new = kids.get(path, [])
        fpath = np.zeros((len(new), 3), dtype=np.int64)
        for q, child in enumerate(new):
            fpath[q, :len(child)] = child
        return (1 if new else 0, a[8], _E, 1, np.inf, 1, 0, np.array([len(c) for c in new], dtype=np.int64), fpath,
                np.arange(len(new) + 1, dtype=np.int64), np.arange(len(new), dtype=np.int64),
                np.zeros((a[4] // 2 + 3, len(vtree.COUNT_NAMES)), dtype=np.int64))   # no counts: a[4] is n

    _arm(5, 12)                                # built by the real tree, before the fake stands in for it
    monkeypatch.setattr(vtree, "_tree", fake)
    _small_rounds(monkeypatch, 1, 5)
    res = _search(5, 12, 0.3, threads=2)[0]
    assert seen == [(), (1,), (1, 3), (1, 4), (2,)]
    assert res.status == "proved" and res.nodes == 5


def test_a_task_searches_its_saved_candidates_under_a_lower_bound():
    """Unit: every frontier task of a capped tree, searched to its end under the optimum's bound, and the capped
    tree's own best: the least of them is the optimum. Under that lower bound some task's node branches on another
    unit than the one its candidates were saved for; the candidates are searched all the same."""
    pool, k, root, opt = _arm(5, 20)
    keep = np.arange(len(pool))
    st, best, _, _, _, _, _, fdep, fpath, foff, fcand, _ = _kernel(pool, root, keep, k, opt * 1.3, 25)
    assert st == 1
    tight = float(np.nextafter(opt, np.inf))
    for q in range(fdep.size):
        out = _kernel(pool, root, keep, k, tight, 10**9, fpath[q, :fdep[q]].copy(), fcand[foff[q]:foff[q + 1]].copy())
        assert out[0] == 0
        best = min(best, out[1])
    assert _close(best, opt)


def test_the_node_limit_is_never_passed_and_the_status_says_so(monkeypatch):
    _small_rounds(monkeypatch, 3, 4)
    full, opt, _, _, _ = _search(5, 20, 0.3, threads=2)
    for limit in (0, 1, 2, 7, 23, full.nodes - 1):
        res, _, _, _, z = _search(5, 20, 0.3, node_limit=limit, threads=2)
        assert res.status == "node_limit" and res.nodes <= limit
        assert res.upper <= z
    assert _search(5, 20, 0.3, node_limit=0, threads=2)[0].nodes == 0


def test_the_work_limit_stops_the_rounds(monkeypatch):
    _small_rounds(monkeypatch, 3, 4)
    full, _, _, _, _ = _search(5, 20, 0.3, threads=2)
    res, _, _, _, _ = _search(5, 20, 0.3, threads=2, work_limit=full.work // 3)
    assert res.status == "node_limit" and 0 < res.work < full.work
    none, _, _, _, z = _search(5, 20, 0.3, threads=2, work_limit=0)
    assert none.status == "node_limit" and none.nodes == 0 and none.upper == z


def test_the_progress_array_ends_with_the_searchs_counts(monkeypatch):
    _small_rounds(monkeypatch)
    prog = cover.new_progress()
    prog[cover.P_TOTAL] = 11.0
    res, _, _, _, _ = _search(5, 20, 0.05, threads=3, progress=prog)
    assert prog[cover.P_NODES] == res.nodes and prog[cover.P_TOTAL] == 11.0 + res.nodes
    assert prog[cover.P_INCUMBENT] == res.upper and prog[cover.P_DONE] == 1.0 and prog[cover.P_SEARCHES] == 1.0


def test_the_gap_reaches_the_tasks(monkeypatch):
    """Unit: with a relative gap the rounds stop short of the optimum's proof, within the gap."""
    _small_rounds(monkeypatch)
    exact, opt, _, _, _ = _search(5, 20, 0.3, threads=2)
    loose, _, _, _, _ = _search(5, 20, 0.3, threads=2, rel_gap=0.2)
    assert loose.status == "proved" and loose.nodes < exact.nodes
    assert loose.upper <= opt * 1.2 * (1 + 1e-9) and loose.lower <= opt * (1 + 1e-9)


# --- edge ---------------------------------------------------------------------------------------------------------

def test_no_groups_proves_nothing_to_find():
    pool, k, root, opt = _arm(5, 12)
    res = vtree.search(pool, root, _E, k, opt, 100, threads=2)
    assert res.status == "proved" and res.rows.size == 0 and res.nodes == 0


def test_a_bound_below_the_optimum_leaves_nothing_to_find(monkeypatch):
    _small_rounds(monkeypatch)
    res, opt, _, _, z = _search(5, 20, -1e-9, threads=2)
    assert res.status == "proved" and res.rows.size == 0 and res.upper == z


def test_a_two_unit_arm_is_its_one_group():
    pool, k, root, opt = _arm(1, 2, Q=1)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 100, threads=2)
    assert res.status == "proved" and list(res.rows) == [0] and _close(res.upper, opt)


def test_more_threads_than_tasks(monkeypatch):
    _small_rounds(monkeypatch, 2, 5)
    res, opt, _, _, _ = _search(5, 12, 0.05, threads=16)
    assert _close(res.upper, opt)


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2", float("inf")])
def test_a_bad_thread_count_is_refused(bad):
    pool, k, root, opt = _arm(5, 12)
    with pytest.raises(MlsynthConfigError, match="threads"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 100, threads=bad)


@pytest.mark.parametrize("name", ["ROUND_TASKS", "ROUND_CAP"])
@pytest.mark.parametrize("bad", [0, -3])
def test_a_schedule_that_could_not_progress_is_refused(monkeypatch, name, bad):
    pool, k, root, opt = _arm(5, 12)
    monkeypatch.setattr(vtree, name, bad)
    with pytest.raises(MlsynthConfigError, match=name):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 100, threads=2)


# --- property -----------------------------------------------------------------------------------------------------

@settings(max_examples=120, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 30), n=st.sampled_from([4, 8, 12, 16, 20]), Q=st.sampled_from([1, 2, 3]),
       slack=st.sampled_from([-1e-9, 1e-9, 0.02, 0.1, 0.5, np.inf]), tasks=st.integers(1, 40), cap=st.integers(1, 60),
       threads=st.sampled_from([1, 3]), table=st.sampled_from([None, 0]), fix=st.booleans())
def test_property_the_rounds_return_the_serial_optimum(monkeypatch, seed, n, Q, slack, tasks, cap, threads, table,
                                                      fix):
    """Property: over panels, group sizes, bounds (below the optimum, at it, above it, none), round sizes, caps,
    thread counts, the table and the fixing, the rounds end and return the serial tree's optimum as an exact cover
    with at least k groups, and nothing from a bound below it."""
    if Q == 3 and n > 12:
        n = 12                                             # every group of up to 6 of 16 units is too many to keep
    _small_rounds(monkeypatch, tasks, cap)
    res, opt, pool, k, z = _search(seed, n, slack, Q=Q, threads=threads, table_entries=table, fix=fix)
    assert res.status == "proved"
    if slack < 0:
        assert res.rows.size == 0 and res.upper == z
    else:
        assert _close(res.upper, opt) and _is_design(pool, res.rows, n, k)
        assert res.upper == float(sum((Fraction(float(pool.cost_up[j])) for j in res.rows), Fraction(0))) \
            or _close(res.upper, float(pool.cost_up[res.rows].sum()))


@settings(max_examples=80, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 30), n=st.sampled_from([12, 16, 20]), slack=st.sampled_from([0.02, 0.1, 0.5]),
       tasks=st.integers(1, 40), cap=st.integers(1, 60), threads=st.integers(2, 6),
       limit=st.sampled_from([10**9, 3, 40, 400]), work=st.sampled_from([None, 2_000, 200_000]))
def test_property_the_result_does_not_depend_on_the_thread_count(monkeypatch, seed, n, slack, tasks, cap, threads,
                                                                limit, work):
    """Property: whatever stops the search, every field of the result is the one-thread result's, bit for bit."""
    _small_rounds(monkeypatch, tasks, cap)
    one = _search(seed, n, slack, node_limit=limit, threads=1, work_limit=work)[0]
    many = _search(seed, n, slack, node_limit=limit, threads=threads, work_limit=work)[0]
    assert (one.status, one.upper, one.lower, one.nodes, one.work) == \
        (many.status, many.upper, many.lower, many.nodes, many.work)
    assert np.array_equal(one.rows, many.rows) and one.nodes <= limit


@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 30), n=st.sampled_from([12, 16, 20]), slack=st.sampled_from([0.02, 0.1, 0.5]),
       tasks=st.integers(1, 12), cap=st.integers(1, 30), limit=st.integers(0, 600))
def test_property_a_stopped_search_holds_a_design_no_worse_than_its_bound(monkeypatch, seed, n, slack, tasks, cap,
                                                                         limit):
    """Property: a search stopped by its node limit reports at most that many nodes, a bound no higher than the
    one it began with, never below the optimum, and rows that are a design whenever the bound moved."""
    _small_rounds(monkeypatch, tasks, cap)
    res, opt, pool, k, z = _search(seed, n, slack, node_limit=limit, threads=2)
    assert res.nodes <= limit and res.upper <= z and res.upper >= opt * (1 - 1e-9)
    if res.upper < z:
        assert _is_design(pool, res.rows, n, k)
    else:
        assert res.rows.size == 0
