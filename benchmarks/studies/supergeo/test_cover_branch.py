import itertools
import json

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import cover_branch as cb
from benchmarks.studies.supergeo import covariate_paths as cp
from benchmarks.studies.supergeo.test_covariate_paths import _brute, _small

KINDS = ("together", "apart", "same", "notsame")


def _cap(t, eps):
    zK = cp.solve_cover(t, t["kpi"])[1]
    return zK, (1 + eps) * zK * (1 + 1e-12) + 1e-12


def _g(a, b):
    return {"members": sorted(a + b), "side_a": a, "side_b": b}


def _cons(data, n, size=3):
    pairs = list(itertools.combinations(range(n), 2))
    return tuple(data.draw(st.lists(st.tuples(st.sampled_from(KINDS), st.sampled_from(pairs)).map(
        lambda c: (c[0],) + c[1]), max_size=size, unique_by=lambda c: c[1:])))


def test_allowed_follows_each_kind():
    g = _g([0, 1], [2])
    assert cb.allowed(g, [("together", 0, 2)]) and cb.allowed(g, [("together", 3, 4)])
    assert not cb.allowed(g, [("together", 0, 3)])          # one without the other
    assert not cb.allowed(g, [("apart", 0, 2)]) and cb.allowed(g, [("apart", 0, 3)])
    assert cb.allowed(g, [("same", 0, 1)]) and not cb.allowed(g, [("same", 0, 2)])
    assert not cb.allowed(g, [("same", 0, 3)]) and cb.allowed(g, [("same", 3, 4)])
    assert not cb.allowed(g, [("notsame", 0, 1)]) and cb.allowed(g, [("notsame", 0, 2)])
    assert cb.allowed(g, [("notsame", 0, 3)])


def test_allowed_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        cb.allowed(_g([0], [1]), [("near", 0, 1)])


def test_branch_on_a_pair_when_the_partitions_differ():
    a = [_g([0], [1]), _g([2], [3])]
    b = [_g([0], [2]), _g([1], [3])]
    kids = cb.branch(a, b)
    assert [k[0] for k in kids] == ["together", "apart"]


def test_branch_on_a_half_when_only_the_splits_differ():
    a = [_g([0], [1, 2]), _g([3], [4])]
    b = [_g([1], [0, 2]), _g([4], [3])]
    kids = cb.branch(a, b)
    assert [k[0] for k in kids] == ["same", "notsame"]


def test_branch_refuses_one_design_twice():
    with pytest.raises(ValueError, match="same design"):
        cb.branch([_g([0], [1]), _g([2], [3])], [_g([3], [2]), _g([1], [0])])


def _design(perm, sizes, flips):
    out, i = [], 0
    for s, f in zip(sizes, flips):
        m = list(perm[i:i + s]); i += s
        k = 1 if s <= 3 else 2
        a, b = m[:k], m[k:]
        if s == 3:
            j = f % 3
            a, b = [m[j]], [u for u in m if u != m[j]]
        elif s == 4:
            j = 1 + f % 3
            a = [m[0], m[j]]; b = [u for u in m if u not in a]
        out.append(_g(a, b))
    return out


@settings(max_examples=100, deadline=None)
@given(st.permutations(range(8)), st.permutations(range(8)),
       st.sampled_from([(2, 2, 2, 2), (3, 3, 2), (4, 4), (4, 2, 2), (3, 2, 3)]),
       st.sampled_from([(2, 2, 2, 2), (3, 3, 2), (4, 4), (4, 2, 2), (2, 3, 3)]),
       st.lists(st.integers(0, 2), min_size=4, max_size=4), st.lists(st.integers(0, 2), min_size=4, max_size=4))
def test_the_branch_puts_two_different_designs_in_different_children(p, q, s, r, f, h):
    """Ryan and Foster (1981, p. 279), extended to halves: two different designs disagree on a pair or on a half,
    and each child of that branch keeps one of them and drops the other."""
    a, b = _design(p, s, f), _design(q, r, h)
    key = lambda d: {(frozenset(g["side_a"]), frozenset(g["side_b"])) for g in d} | \
        {(frozenset(g["side_b"]), frozenset(g["side_a"])) for g in d}
    if key(a) == key(b):
        with pytest.raises(ValueError):
            cb.branch(a, b)
        return
    left, right = cb.branch(a, b)
    ok = lambda d, c: all(cb.allowed(g, [c]) for g in d)
    assert ok(a, left) != ok(a, right) and ok(b, left) != ok(b, right) and ok(a, left) != ok(b, left)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**16), st.data())
def test_table_node_keeps_its_constraints_and_its_optimum(seed, data):
    S, W = _small(seed)
    t = cp.column_table(S, W)
    cons = _cons(data, 6)
    sub = cb.table_sub(t, cons)
    col = lambda j: {"members": t["members"][j], "side_a": t["side_a"][j], "side_b": t["side_b"][j]}
    ref = _brute(6, t, lambda p: sum(t["weather"][j] for j in p),
                 lambda p: all(cb.allowed(col(j), cons) for j in p))
    if ref is None:
        with pytest.raises(cb.Infeasible):
            sub(0.0)
        return
    design, Wd, Kd, lower = sub(0.0)
    assert all(cb.allowed(g, cons) for g in design)
    assert Wd == pytest.approx(ref[0]) and lower == pytest.approx(Wd)


def test_a_chain_of_togethers_past_the_largest_group_is_infeasible():
    S, W = _small(1)
    sub = cb.table_sub(cp.column_table(S, W), [("together", u, u + 1) for u in range(4)])
    with pytest.raises(cb.Infeasible):
        sub(None)


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.0, 0.01, 0.02, 0.05, 0.10, 0.5]))
def test_branch_and_bound_proves_the_budget_optimum(seed, eps):
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    out = cb.branch_and_bound(lambda cons, trace: cb.table_node(t, cap, cons), cap)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, eps))
    tol = 1e-7 * max(1.0, opt)
    assert out["proved"] and out["weather"] == pytest.approx(opt, abs=tol)
    assert out["bound"] == pytest.approx(opt, abs=tol)
    groups = out["design"]
    assert sorted(u for g in groups for u in g["members"]) == list(range(8))
    assert cp.design_cost(S, groups) <= cap * (1 + 1e-12)
    assert cp.design_cost(W, groups) == pytest.approx(out["weather"])


def test_branch_and_bound_at_one_node_reports_the_root_gap():
    S, W = _small(4, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.02)
    full = cb.branch_and_bound(lambda cons, trace: cb.table_node(t, cap, cons), cap)
    one = cb.branch_and_bound(lambda cons, trace: cb.table_node(t, cap, cons), cap, node_limit=1)
    assert one["nodes"] == 1
    assert one["bound"] <= full["weather"] + 1e-9 <= one["weather"] + 2e-9
    assert one["proved"] == (one["bound"] >= one["weather"] - 1e-9 * max(1.0, one["weather"]))
    assert full["nodes"] > 1 and not one["proved"]


def test_branch_and_bound_refuses_a_cap_below_the_sales_optimum():
    S, W = _small(5, n=8)
    t = cp.column_table(S, W)
    zK, _ = _cap(t, 0.0)
    with pytest.raises(ValueError, match="no cover"):
        cb.branch_and_bound(lambda cons, trace: cb.table_node(t, 0.9 * zK, cons), 0.9 * zK)


def test_branch_and_bound_refuses_a_nonpositive_node_limit():
    with pytest.raises(ValueError, match="node_limit"):
        cb.branch_and_bound(lambda cons, trace: None, 1.0, node_limit=0)


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.data())
def test_rows_node_blocks_like_the_table(seed, data):
    """The library search, with blocked groups priced out and constrained halves rescored, finds the
    constrained optimum of the column table."""
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    cons = _cons(data, 8)
    tab = cb.table_sub(t, cons)
    try:
        ref = tab(0.0)
    except cb.Infeasible:
        with cb.blocking(cons), pytest.raises(cb.Infeasible):
            cb.rows_sub(S, W, cons)(0.0)
        return
    with cb.blocking(cons):
        design, Wd, Kd, lower = cb.rows_sub(S, W, cons)(0.0)
    assert all(cb.allowed(g, cons) for g in design)
    assert Wd == pytest.approx(ref[1], rel=1e-7, abs=1e-9)


def test_blocking_restores_the_library_scorer():
    from mlsynth.utils.pangeo_helpers import columns
    before = columns.score_columns
    with pytest.raises(RuntimeError):
        with cb.blocking([("together", 0, 1)]):
            assert columns.score_columns is not before
            raise RuntimeError
    assert columns.score_columns is before


@settings(max_examples=6, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.05, 0.10]))
def test_rows_branch_and_bound_matches_the_mip(seed, eps):
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, eps))
    out = cb.branch_and_bound(lambda cons, trace: cb.rows_node(S, W, cap, cons), cap)
    tol = 1e-7 * max(1.0, opt)
    assert out["proved"] and out["weather"] == pytest.approx(opt, abs=tol)
    assert cp.design_cost(S, out["design"]) <= cap * (1 + 1e-12)


def test_a_group_with_no_split_in_one_half_is_blocked():
    """A pair {0, 1} has one split, with 0 and 1 in opposite halves, so "same" leaves it no split and it takes the
    blocked cost; a triple holding both keeps a split with 0 and 1 together."""
    from mlsynth.utils.pangeo_helpers import columns
    S, _ = _small(3, n=6)
    plain = columns.score_columns(np.arange(6), S, 2)
    with cb.blocking([("same", 0, 1)]):
        pool = columns.score_columns(np.arange(6), S, 2)
    rows = [list(m[m >= 0]) for m in pool.members]
    pair, triple = rows.index([0, 1]), rows.index([0, 1, 2])
    M = columns.blocked_cost(6, float(pool.cost_up[pool.cost < pool.cost.max()].max()))
    assert pool.cost[pair] == M == pool.cost.max()
    c = pool.candidates([triple])[0]
    assert ({0, 1} <= set(c["side_a"])) or ({0, 1} <= set(c["side_b"]))
    assert pool.cost[triple] >= plain.cost[triple]
    assert pool.cost[triple] == pytest.approx(cp.gap_cost(S, c["side_a"], c["side_b"]))


def _ticks():
    """A clock that reads 0, 1, 2, ... on successive calls: one second passes per reading."""
    count = itertools.count()
    return lambda: float(next(count))


def _bb(seed, eps, **kw):
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    return S, cap, cb.branch_and_bound(lambda cons, trace: cb.table_node(t, cap, cons), cap, **kw)


def test_a_time_limit_stops_between_nodes_and_reports_the_open_bound():
    _, _, full = _bb(4, 0.02)
    _, _, out = _bb(4, 0.02, time_limit=2.0, clock=_ticks())
    assert out["nodes"] == 2 and out["stopped"] == "time_limit" and not out["proved"]
    assert out["open"] > 0
    assert out["bound"] <= full["weather"] + 1e-9 <= out["weather"] + 2e-9


def test_the_root_runs_even_when_the_limit_has_passed():
    _, _, out = _bb(4, 0.02, time_limit=1e-9, clock=_ticks())
    assert out["nodes"] == 1 and out["design"] is not None and out["stopped"] == "time_limit"


def test_a_search_that_finishes_reports_no_stop():
    _, _, out = _bb(4, 0.02, time_limit=1e9)
    assert out["proved"] and out["stopped"] is None


def test_a_node_limit_stop_is_reported_as_such():
    _, _, out = _bb(4, 0.02, node_limit=1)
    assert out["stopped"] == "node_limit"


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
def test_branch_and_bound_refuses_a_nonpositive_time_limit(limit):
    with pytest.raises(ValueError, match="time_limit"):
        cb.branch_and_bound(lambda cons, trace: None, 1.0, time_limit=limit)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.02, 0.05, 0.1]), st.integers(1, 40))
def test_a_stopped_search_brackets_the_optimum_and_solves_one_node_per_second(seed, eps, limit):
    """Over panels, caps and limits: a search stopped by its clock solved exactly the nodes the clock allowed
    (the root, then one per second until the limit), its bound is at most the proved optimum, and its design
    keeps within the cap at a weather cost no better than that optimum."""
    _, _, full = _bb(seed, eps)
    S, cap, out = _bb(seed, eps, time_limit=float(limit), clock=_ticks())
    tol = 1e-7 * max(1.0, full["weather"])
    assert out["nodes"] == min(limit, full["nodes"])
    assert out["bound"] <= full["weather"] + tol <= out["weather"] + 2 * tol
    assert cp.design_cost(S, out["design"]) <= cap * (1 + 1e-12)
    assert (out["stopped"] == "time_limit") == (limit < full["nodes"])


def _fake(outs):
    calls = []

    def node(cons, trace=None):
        calls.append(cons)
        out = outs[len(calls) - 1]
        if isinstance(out, Exception):
            raise out
        return out
    return node, calls


def _env(bound, W, lo=None, hi=None, certified=True):
    return {"bound": bound, "incumbent": [_g([0], [1])], "incumbent_weather": W, "lo": lo, "hi": hi,
            "certified": certified}


def test_a_node_over_the_cap_below_the_root_is_pruned_and_one_not_certified_still_branches():
    """A node whose solves stopped short of a proof still has a valid bound (each solve's own lower bound) and two
    covers to split, and its two children hold every cover it held: it branches like any other."""
    lo = [_g([0], [1]), _g([2], [3])]
    hi = [_g([0], [2]), _g([1], [3])]
    seen = []
    node, calls = _fake([_env(1.0, 5.0, lo, hi), cp.OverCap("over"), _env(2.0, 6.0, lo, hi, certified=False),
                         _env(5.0, 5.0), _env(5.0, 5.0)])
    out = cb.branch_and_bound(node, 1.0, log=lambda *row: seen.append(row))
    assert out["nodes"] == 5 and len(calls) == 5
    assert calls[1] == [("together", 0, 1)] and calls[2] == [("apart", 0, 1)]
    assert calls[3][:1] == calls[4][:1] == [("apart", 0, 1)] and len(calls[3]) == len(calls[4]) == 2
    assert out["weather"] == 5.0 and out["bound"] == 5.0 and out["proved"]
    assert [r[0] for r in seen] == [1, 3, 4, 5]


def test_an_uncertified_node_with_one_cover_stays_open_at_its_bound():
    node, _ = _fake([_env(3.0, 4.0, [_g([0], [1])], None, certified=False)])
    out = cb.branch_and_bound(node, 1.0)
    assert out["nodes"] == 1 and out["bound"] == 3.0 and not out["proved"]


def test_a_node_that_is_one_cover_closes_at_its_bound():
    node, _ = _fake([_env(3.0, 4.0, [_g([0], [1])], None)])
    out = cb.branch_and_bound(node, 1.0)
    assert out["nodes"] == 1 and out["bound"] == 3.0 and not out["proved"]


def test_an_infeasible_child_is_dropped_and_a_better_incumbent_prunes_the_queue():
    lo = [_g([0], [1]), _g([2], [3])]
    hi = [_g([0], [2]), _g([1], [3])]
    node, calls = _fake([_env(1.0, 9.0, lo, hi), cb.Infeasible("none"), _env(2.0, 1.5, lo, hi)])
    out = cb.branch_and_bound(node, 1.0)
    assert len(calls) == 3 and out["weather"] == 1.5 and out["proved"] and out["bound"] == 1.5


def test_the_queue_drops_a_node_the_incumbent_has_overtaken():
    lo = [_g([0], [1]), _g([2], [3])]
    hi = [_g([0], [2]), _g([1], [3])]
    node, calls = _fake([_env(1.0, 9.0, lo, hi), _env(2.0, 1.0, lo, hi)])
    out = cb.branch_and_bound(node, 1.0)
    assert len(calls) == 2 and out["proved"] and out["open"] == 0


def test_the_library_search_reports_a_node_with_no_cover():
    S, W = _small(2, n=8)
    cons = [("together", u, u + 1) for u in range(4)]
    with cb.blocking(cons), pytest.raises(cb.Infeasible):
        cb.rows_sub(S, W, cons)(0.0)


def test_the_trace_records_every_solve_step_and_node():
    """The finest grain the study keeps: one event per subproblem solve, per envelope step and per node, each
    tagged with its node, so a slow or wrong node can be read back from the trace alone."""
    S, W = _small(4, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.02)
    events = []
    out = cb.branch_and_bound(lambda cons, trace: cb.table_node(t, cap, cons, trace=trace), cap,
                              trace=events.append)
    kinds = {e["event"] for e in events}
    assert kinds == {"solve", "step", "node"}
    nodes = [e for e in events if e["event"] == "node"]
    assert len(nodes) == out["nodes"] and [e["node"] for e in nodes] == list(range(1, out["nodes"] + 1))
    assert all(e["depth"] == len(e["cons"]) for e in nodes)
    assert {e["outcome"] for e in nodes} <= {"branched", "closed", "infeasible", "over_cap", "unbranched"}
    branched = [e for e in nodes if e["outcome"] == "branched"]
    assert branched and all(e["branch"] in ("pair", "half") for e in branched)
    solves = [e for e in events if e["event"] == "solve"]
    assert all(e["node"] in range(1, out["nodes"] + 1) and e["seconds"] >= 0 for e in solves)
    for e in solves:
        assert e["lower"] <= e["value"] + 1e-9 * max(1.0, abs(e["value"]))
    steps = [e for e in events if e["event"] == "step"]
    assert all(e["bound"] >= e["g"] - 1e-9 * max(1.0, abs(e["g"])) for e in steps)


def test_the_library_solves_carry_their_status_and_search_nodes():
    S, W = _small(1, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.05)
    events = []
    cb.branch_and_bound(lambda cons, trace: cb.rows_node(S, W, cap, cons, trace=trace), cap, node_limit=3,
                        trace=events.append)
    solves = [e for e in events if e["event"] == "solve"]
    assert solves and all(e["status"] for e in solves) and all("search_nodes" in e for e in solves)
    assert all(e["proved"] == (e["status"] == "optimal") for e in solves)


def test_nothing_is_emitted_without_a_trace(capsys, caplog):
    import logging
    S, W = _small(2, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.02)
    with caplog.at_level(logging.DEBUG):
        cb.branch_and_bound(lambda cons, trace: cb.rows_node(S, W, cap, cons, trace=trace), cap, node_limit=2)
    # Only this repository's loggers count: at DEBUG, numba logs while it compiles a kernel and matplotlib while it is
    # first imported, and both happen inside the call when no earlier test in the process has used the search.
    ours = [r for r in caplog.records if r.name.split(".")[0] in ("mlsynth", "benchmarks", "root")]
    assert capsys.readouterr() == ("", "") and ours == []


def test_an_infeasible_node_is_in_the_trace():
    S, W = _small(1)
    events = []
    sub = cb.table_sub(cp.column_table(S, W), [("together", 0, 1), ("apart", 1, 2), ("together", 2, 3),
                                               ("together", 0, 2)], trace=events.append)
    with pytest.raises(cb.Infeasible):
        sub(0.0)
    assert events and events[-1]["status"] == "infeasible"
    S8, W8 = _small(2, n=8)
    cons = [("together", u, u + 1) for u in range(4)]
    seen = []
    with cb.blocking(cons), pytest.raises(cb.Infeasible):
        cb.rows_sub(S8, W8, cons, trace=seen.append)(0.0)
    assert [e["event"] for e in seen] == ["solve_start", "solve", "blocked"]


def test_a_branched_node_records_the_children_it_pushed():
    """Each branched node lists the constraints of the children it pushed, and every later node is one of them,
    so the tree can be rebuilt from the trace alone."""
    S, W = _small(4, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.02)
    events = []
    cb.branch_and_bound(lambda cons, trace: cb.table_node(t, cap, cons, trace=trace), cap, trace=events.append)
    nodes = [e for e in events if e["event"] == "node"]
    pushed = set()
    for e in nodes:
        if e["outcome"] == "branched":
            assert len(e["children"]) == 2
            assert all(c[:-1] == e["cons"] for c in e["children"])
            assert e["children"][0][-1][1:] == e["children"][1][-1][1:]
            pushed.update(json.dumps(c) for c in e["children"])
        else:
            assert "children" not in e
    later = [e for e in nodes if e["node"] > 1]
    assert later and all(json.dumps(e["cons"]) in pushed for e in later)


def test_a_solve_that_raises_leaves_its_inputs_in_the_trace(monkeypatch):
    """A 'solve_start' event precedes each library solve, so a solve that dies leaves its mu, node constraints and
    size as the trace's last event."""
    S, W = _small(1, n=8)
    events = []

    def boom(*a, **k):
        raise RuntimeError("HiGHS died")

    from mlsynth.utils.pangeo_helpers import columns
    monkeypatch.setattr(columns, "solve_exact", boom)
    cons = [("apart", 0, 1)]
    with cb.blocking(cons), pytest.raises(RuntimeError, match="HiGHS died"):
        cb.rows_sub(S, W, cons, trace=events.append)(0.5)
    assert events[-1]["event"] == "solve_start" and events[-1]["mu"] == 0.5
    assert events[-1]["markets"] == 8 and events[-1]["periods"] == S.shape[1] + W.shape[1]


def test_every_solve_is_preceded_by_its_start():
    S, W = _small(1, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.05)
    events = []
    cb.branch_and_bound(lambda cons, trace: cb.rows_node(S, W, cap, cons, trace=trace), cap, node_limit=2,
                        trace=events.append)
    lib = [e for e in events if e["event"] in ("solve_start", "solve")]
    assert lib and [e["event"] for e in lib] == ["solve_start", "solve"] * (len(lib) // 2)
    assert all(a["mu"] == b["mu"] and a["node"] == b["node"] for a, b in zip(lib[::2], lib[1::2]))


def _covers(n, table):
    """Every exact cover of range(n) by the table's columns."""
    out = []
    _brute(n, table, lambda p: 0.0, feasible=lambda p: out.append(list(p)) or False)
    return out


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from([0.0, 0.01, 0.05, 0.2, 1.0]), st.sampled_from([6, 8]))
def test_the_budget_filter_keeps_every_group_of_every_design_under_the_cap(seed, eps, n):
    """Reduced-cost fixing on the sales row: a group the filter drops is in no exact cover whose sales cost is at
    most the cap, so the budget optimum over the kept groups is the optimum over all of them."""
    S, W = _small(seed, n=n)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    kept = set(cb.budget_columns(t, cap)["kept"].tolist())
    for p in _covers(n, t):
        if sum(t["kpi"][j] for j in p) <= cap:
            assert set(p) <= kept


def test_the_budget_filter_drops_most_groups_and_reports_its_lp():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.01)
    out = cb.budget_columns(t, cap)
    m = len(t["members"])
    assert 0 < out["kept"].size < m and out["lp"] <= zK + 1e-9 * zK
    assert np.all(np.asarray(t["kpi"])[out["kept"]] <= cap)
    assert out["kept"].size < int((np.asarray(t["kpi"]) <= cap).sum())  # more than the groups over the cap alone
    assert np.all(np.diff(out["kept"]) > 0)


def test_a_cap_below_the_sales_lp_keeps_nothing():
    S, W = _small(1, n=6)
    t = cp.column_table(S, W)
    out = cb.budget_columns(t, 0.5 * cb.budget_columns(t, 1e12)["lp"])
    assert out["kept"].size == 0


def test_an_infinite_cap_keeps_every_group():
    S, W = _small(2, n=6)
    t = cp.column_table(S, W)
    assert cb.budget_columns(t, np.inf)["kept"].size == len(t["members"])


@pytest.mark.parametrize("cap", [np.nan, -1.0])
def test_the_budget_filter_refuses_a_bad_cap(cap):
    S, W = _small(0, n=6)
    with pytest.raises(ValueError, match="cap"):
        cb.budget_columns(cp.column_table(S, W), cap)


@settings(max_examples=6, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.05, 0.10]))
def test_the_filtered_rows_branch_and_bound_matches_the_mip(seed, eps):
    """With the groups the budget filter drops blocked at every node, the search proves the same optimum."""
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, eps))
    groups = cb.budget_groups(t, cap)
    assert len(groups) < len({tuple(m) for m in t["members"]})
    out = cb.branch_and_bound(lambda cons, trace: cb.rows_node(S, W, cap, cons, groups=groups), cap)
    assert out["proved"] and out["weather"] == pytest.approx(opt, abs=1e-7 * max(1.0, opt))
    assert all(tuple(sorted(g["members"])) in groups for g in out["design"])


def test_groups_outside_the_filter_take_the_blocked_cost():
    from mlsynth.utils.pangeo_helpers import columns
    S, W = _small(4, n=8)
    groups = {(0, 1), (2, 3), (4, 5), (6, 7)}
    with cb.blocking([], groups=groups):
        pool = columns.score_columns(np.arange(8), np.ascontiguousarray(S), 2)
    M = float(pool.cost.max())
    open_ = [tuple(int(u) for u in m if u >= 0) for m, c in zip(pool.members, pool.cost) if c < M]
    assert sorted(open_) == sorted(groups)


def _outside_by_tuples(members, ids, groups):
    return np.array([tuple(sorted(int(ids[p]) for p in m if p >= 0)) not in groups for m in members], bool)


@st.composite
def _pools_and_filters(draw):
    """Unit ids in any order, rows of 0 to ``width`` positions in any order with the padding anywhere, and a
    filter mixing rows' own groups (sorted, and unsorted), groups with a market outside the pool, groups wider
    than a row, the empty group and groups of repeated markets."""
    top = draw(st.sampled_from([8, 40, 10**6]))
    n = draw(st.integers(2, 8))
    ids = draw(st.lists(st.integers(0, top), min_size=n, max_size=n, unique=True))
    width = draw(st.integers(2, 4))
    rows = draw(st.lists(st.lists(st.integers(0, n - 1), min_size=0, max_size=width, unique=True), min_size=0,
                         max_size=12))
    members = np.full((len(rows), width), -1, np.int64)
    for r, row in enumerate(rows):
        slots = draw(st.permutations(range(width)))
        members[r, sorted(slots[:len(row)])] = row
    own = [tuple(sorted(ids[p] for p in row)) for row in rows]
    pick = st.sampled_from(own) if own else st.nothing()
    other = st.lists(st.integers(-2, top + 3), min_size=0, max_size=width + 2).map(tuple)
    groups = set(draw(st.lists(st.one_of(pick, pick.map(lambda g: tuple(reversed(g))), other), max_size=10)))
    return members, np.array(ids, np.int64), groups


@settings(max_examples=300, deadline=None)
@given(_pools_and_filters())
def test_the_outside_mask_is_membership_of_the_sorted_group(case):
    """A row is outside the filter exactly when its markets, sorted, are not one of the filter's tuples: whatever
    the order of the pool's ids and of a row's positions, with ids too large for an integer key, and with tuples
    in the filter that no row can be (unsorted, repeated, outside the pool, wider than a row)."""
    members, ids, groups = case
    assert np.array_equal(cb.outside(members, ids, groups), _outside_by_tuples(members, ids, groups))


def test_the_outside_mask_tells_a_market_numbered_zero_from_padding():
    members = np.array([[0, 1, 2, -1], [1, 2, -1, -1]])
    ids = np.array([0, 2, 5])
    assert cb.outside(members, ids, {(2, 5)}).tolist() == [True, False]
    assert cb.outside(members, ids, {(0, 2, 5)}).tolist() == [False, True]


def test_the_outside_mask_ignores_a_tuple_with_a_market_outside_the_pool():
    """Ids 0..3 key in base 5 with digits 1 to 4. Read as digits, (0, 7) is 1 * 5 + 8 = 13 = 2 * 5 + 3, the key
    of the row (1, 2), and (-1, 1) is 0 * 5 + 2, the key of the row (1) with its padding."""
    ids = np.arange(4)
    members = np.array([[1, 2], [1, -1], [0, 1]])
    assert cb.outside(members, ids, {(0, 7), (-1, 1)}).tolist() == [True, True, True]
    assert cb.outside(members, ids, {(0, 7), (-1, 1), (0, 1)}).tolist() == [True, True, False]


def test_the_outside_mask_of_no_rows_and_of_no_groups():
    assert cb.outside(np.zeros((0, 4), np.int64), np.arange(3), {(0, 1)}).shape == (0,)
    assert cb.outside(np.array([[0, 1]]), np.arange(3), set()).tolist() == [True]
    assert cb.outside(np.array([[0, 1]]), np.arange(3), {()}).tolist() == [True]
    assert cb.outside(np.array([[-1, -1], [0, 1]]), np.arange(3), {()}).tolist() == [False, True]
    assert cb.outside(np.array([[-1, -1]]), np.arange(3), set()).tolist() == [True]


def test_one_cache_serves_pools_of_different_ids():
    """The filter's keys depend on the pool's largest id and a row's width, so a cache carried from one pool to
    another holds a set of keys for each."""
    groups = {(0, 1), (1, 9), (0, 1, 9)}
    known = {}
    small = cb.outside(np.array([[0, 1], [1, 2]]), np.arange(3), groups, known)
    large = cb.outside(np.array([[0, 1, -1], [1, 2, -1], [0, 1, 2]]), np.array([0, 1, 9]), groups, known)
    assert small.tolist() == [False, True] and large.tolist() == [False, False, False]
    assert sorted(known) == [(4, 2), (11, 3)]


def test_ids_past_the_integer_keys_fall_back_to_tuples():
    ids = np.array([3, 2**40, 7])
    members = np.array([[0, 1, 2, -1], [2, 0, -1, -1]])
    assert cb._key_base(ids, 4) is None and cb._key_base(np.arange(50), 4) == 51
    assert cb.outside(members, ids, {(3, 7)}).tolist() == [True, False]
    assert cb.outside(members, ids, {(3, 7, 2**40)}).tolist() == [False, True]


def test_a_negative_id_falls_back_to_tuples():
    """Keyed, the id -1 would be the padding's digit, and the row (-1, 0) would share the key of the tuple (0,)."""
    ids = np.array([-1, 0, 3])
    members = np.array([[0, 1], [1, 2]])
    assert cb._key_base(ids, 2) is None
    assert cb.outside(members, ids, {(0,)}).tolist() == [True, True]
    assert cb.outside(members, ids, {(-1, 0)}).tolist() == [False, True]


def test_a_tuple_wider_than_a_row_has_no_key():
    """Five ids of a million each would read past an int64; a row holds three, so the tuple is no row's."""
    ids = np.array([0, 10**6, 5])
    members = np.array([[0, 2, 1], [2, 0, -1]])
    assert cb._key_base(ids, 3) == 10**6 + 2
    assert cb.outside(members, ids, {(10**6,) * 5, (0, 5)}).tolist() == [True, False]
    assert cb._group_keys({(10**6,) * 5, (1, 2, 3, 4)}, 10**6 + 2, 3).size == 0


def test_the_filter_is_keyed_once_a_block(monkeypatch):
    """Inside one ``blocking`` block the filter's keys are built on the first scoring and reused on the next."""
    from mlsynth.utils.pangeo_helpers import columns
    S, W = _small(4, n=8)
    groups = {(0, 1), (2, 3), (4, 5), (6, 7), (0, 2, 4)}
    calls = []
    real = cb._group_keys
    monkeypatch.setattr(cb, "_group_keys", lambda *a: calls.append(a[1:]) or real(*a))
    with cb.blocking([], groups=groups):
        first = columns.score_columns(np.arange(8), np.ascontiguousarray(S), 2)
        second = columns.score_columns(np.arange(8), np.ascontiguousarray(S), 2)
    assert len(calls) == 1 and np.array_equal(first.cost, second.cost)
    M = float(first.cost.max())
    assert int((first.cost < M).sum()) == 5


def test_a_filter_that_admits_no_cover_is_infeasible():
    S, W = _small(4, n=8)
    with cb.blocking([], groups={(0, 1)}), pytest.raises(cb.Infeasible):
        cb.rows_sub(S, W, [], groups={(0, 1)})(0.0)


# ---- the node screen: a sales-only LP over the columns a node allows ----

def _col(t, j):
    return {"members": list(t["members"][j]), "side_a": list(t["side_a"][j]), "side_b": list(t["side_b"][j])}


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([5, 6, 8]), st.data())
def test_the_allowed_mask_is_allowed_column_by_column(seed, n, data):
    S, W = _small(seed, n=n)
    t = cp.column_table(S, W)
    cons = _cons(data, n, size=4)
    mask = cb.allowed_mask(t, cons)
    assert mask.dtype == bool and mask.shape == (len(t["members"]),)
    assert mask.tolist() == [cb.allowed(_col(t, j), cons) for j in range(len(t["members"]))]


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**16), st.data())
def test_the_allowed_mask_does_not_depend_on_how_large_the_market_labels_are(seed, data):
    """The masks hold 64 markets to a word: columns relabelled onto markets up to 199 are allowed exactly when
    the originals are under the constraints relabelled the same way."""
    S, W = _small(seed, n=6)
    t = cp.column_table(S, W)
    cons = _cons(data, 6, size=4)
    to = data.draw(st.lists(st.integers(0, 199), min_size=6, max_size=6, unique=True))
    big = {"n": 200, "members": [[to[u] for u in m] for m in t["members"]],
           "side_a": [[to[u] for u in a] for a in t["side_a"]]}
    moved = [(kind, to[u], to[v]) for kind, u, v in cons]
    assert cb.allowed_mask(big, moved).tolist() == cb.allowed_mask(t, cons).tolist()


def _pairs_table(n, seed=0):
    """Every pair of n markets as a column, on a seeded panel."""
    rng = np.random.default_rng(seed)
    S, W = rng.normal(size=(n, 6)), rng.normal(size=(n, 6))
    pairs = list(itertools.combinations(range(n), 2))
    return {"n": n, "members": [list(p) for p in pairs], "side_a": [[p[0]] for p in pairs],
            "side_b": [[p[1]] for p in pairs],
            "kpi": np.array([cp.gap_cost(S, [a], [b]) for a, b in pairs]),
            "weather": np.array([cp.gap_cost(W, [a], [b]) for a, b in pairs])}


@pytest.mark.parametrize("n", [62, 64, 66, 130])
def test_the_screen_runs_past_one_word_of_markets(n):
    t = _pairs_table(n)
    out = cb.screen(t, np.inf, [])
    assert out["groups"] == {tuple(m) for m in t["members"]}
    out = cb.screen(t, np.inf, [("together", 0, n - 1)])
    assert all((0 in g) == (n - 1 in g) for g in out["groups"]) and (0, n - 1) in out["groups"]


@pytest.mark.parametrize("n,lost", [(66, 65), (66, 64), (66, 63), (66, 0), (130, 128), (6, 5)])
def test_the_screen_sees_a_market_no_column_reaches_in_any_word(n, lost):
    t = _pairs_table(n)
    keep = [j for j, m in enumerate(t["members"]) if lost not in m]
    cut = {"n": n, **{k: [t[k][j] for j in keep] for k in ("members", "side_a", "side_b")},
           "kpi": t["kpi"][keep], "weather": t["weather"][keep]}
    assert cb._screen(cut, np.inf, [])["outcome"] == "infeasible"


@pytest.mark.parametrize("n", [1, 5, 63, 64, 65, 128, 129])
def test_reach_is_every_market_and_nothing_less(n):
    full = {"n": n, "members": [[u] for u in range(n)], "side_a": [[u] for u in range(n)]}
    mem, side, _ = cb._bits(full)
    assert mem.shape == side.shape == (n, (n + 63) // 64)
    assert cb._reach(mem, n) and not cb._reach(mem[:0], n)
    for drop in {0, n // 2, n - 1}:
        assert not cb._reach(np.delete(mem, drop, axis=0), n)
    for u in range(n):
        assert cb._has(mem, u).tolist() == [v == u for v in range(n)]


def test_the_allowed_mask_refuses_an_unknown_kind():
    S, W = _small(0, n=6)
    with pytest.raises(ValueError, match="kind"):
        cb.allowed_mask(cp.column_table(S, W), [("near", 0, 1)])


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from([0.0, 0.01, 0.05, 0.2]), st.sampled_from([6, 8]), st.data())
def test_the_screen_is_sound(seed, eps, n, data):
    """A node the screen closes holds no cover under the cap that obeys its constraints, and a node it keeps
    keeps every group of every such cover."""
    S, W = _small(seed, n=n)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    cons = _cons(data, n)
    ok = [p for p in _covers(n, t) if sum(t["kpi"][j] for j in p) <= cap
          and all(cb.allowed(_col(t, j), cons) for j in p)]
    try:
        out = cb.screen(t, cap, cons)
    except (cb.Infeasible, cp.OverCap):
        assert not ok
        return
    for p in ok:
        assert {tuple(sorted(t["members"][j])) for j in p} <= out["groups"]
    assert out["lower"] <= cap + out["margin"]


def test_the_screen_keeps_the_root_when_the_cap_is_the_sales_optimum():
    """Seed 5164 at n = 8: HiGHS's duals give 1'y over the sales optimum, so a check on 1'y alone closed the root
    with the optimum at the cap. Every cover's sales is at least 1'y plus the negative reduced costs."""
    S, W = _small(5164, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.0)
    out = cb.screen(t, cap, [])
    assert out["lower"] <= zK <= cap and out["groups"]


def test_the_screen_closes_a_node_whose_lp_is_over_the_cap():
    """together(u, v) on the two markets the sales optimum keeps furthest apart pushes the LP over a tight cap."""
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.0)
    closed = 0
    for u, v in itertools.combinations(range(8), 2):
        try:
            cb.screen(t, cap, [("apart", u, v)])
            cb.screen(t, cap, [("together", u, v)])
        except cp.OverCap:
            closed += 1
    assert closed > 0


def test_the_screen_reports_a_node_with_no_column_cover_as_infeasible():
    S, W = _small(0, n=6)
    t = cp.column_table(S, W)
    with pytest.raises(cb.Infeasible):
        cb.screen(t, np.inf, [("together", 0, 1), ("apart", 0, 1)])
    with pytest.raises(cb.Infeasible):                     # five markets together pass the largest group
        cb.screen(t, np.inf, [("together", 0, u) for u in range(1, 5)])


def test_columns_that_reach_every_market_but_admit_no_fractional_cover_are_infeasible():
    """At n = 5 the four constraints leave columns over every market, and none partitions them even fractionally:
    the screen's LP, not its coverage check, closes the node, and the screened node raises before any solve."""
    S, W = _small(0, n=5)
    t = cp.column_table(S, W)
    cons = [("apart", 1, 3), ("apart", 1, 4), ("together", 0, 3), ("apart", 0, 4)]
    mem, _, _ = cb._bits(t)
    assert cb._reach(mem[cb.allowed_mask(t, cons)], 5)
    with pytest.raises(cb.Infeasible):
        cb.screen(t, np.inf, cons)
    events = []
    with pytest.raises(cb.Infeasible):
        cb.screened_node(S, W, t, np.inf, cons, trace=events.append)
    assert [(e["event"], e["outcome"]) for e in events] == [("screen", "infeasible")]


def test_the_screen_keeps_only_the_groups_it_is_given():
    S, W = _small(2, n=8)
    t = cp.column_table(S, W)
    groups = cb.budget_groups(t, _cap(t, 0.05)[1])
    out = cb.screen(t, _cap(t, 0.05)[1], [], groups=groups)
    assert out["groups"] <= groups
    with pytest.raises(cb.Infeasible):
        cb.screen(t, np.inf, [], groups={(0, 1)})


def test_the_screen_narrows_the_groups_below_the_root():
    """A child's own fixing need not sit inside the root's (its duals differ); given the root's groups, it does,
    and on some children it keeps fewer."""
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    root = cb.screen(t, cap, [])["groups"]
    narrower = 0
    for u, v in itertools.combinations(range(8), 2):
        for c in (("together", u, v), ("apart", u, v)):
            try:
                g = cb.screen(t, cap, [c], groups=root)["groups"]
            except (cb.Infeasible, cp.OverCap):
                continue
            assert g <= root
            narrower += len(g) < len(root)
    assert narrower > 0


@pytest.mark.parametrize("cap", [np.nan, -1.0])
def test_the_screen_refuses_a_bad_cap(cap):
    S, W = _small(0, n=6)
    with pytest.raises(ValueError, match="cap"):
        cb.screen(cp.column_table(S, W), cap, [])


@settings(max_examples=6, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.05, 0.10]))
def test_the_screened_branch_and_bound_matches_the_mip(seed, eps):
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, eps))
    out = cb.branch_and_bound(lambda cons, trace: cb.screened_node(S, W, t, cap, cons, trace=trace), cap)
    assert out["proved"] and out["weather"] == pytest.approx(opt, abs=1e-7 * max(1.0, opt))


def test_a_screened_node_records_its_screen_and_skips_the_solves_when_it_closes():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.0)
    for u, v in itertools.combinations(range(8), 2):
        for c in (("together", u, v), ("apart", u, v)):
            try:
                cb.screen(t, cap, [c])
            except cp.OverCap:
                events = []
                with pytest.raises(cp.OverCap):
                    cb.screened_node(S, W, t, cap, [c], trace=events.append)
                assert [e["event"] for e in events] == ["screen"]
                assert events[0]["outcome"] == "over_cap" and events[0]["lower"] > cap
                events = []
                cb.screened_node(S, W, t, cap, [], trace=events.append)
                assert events[0]["event"] == "screen" and events[0]["outcome"] == "open"
                assert events[0]["kept_groups"] >= 1 and "solve" in [e["event"] for e in events]
                return
    pytest.fail("no over-cap node to screen")


def test_a_screened_node_searches_only_the_groups_its_screen_keeps(monkeypatch):
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    seen = {}
    monkeypatch.setattr(cb, "rows_node", lambda *a, **k: seen.update(k) or "out")
    assert cb.screened_node(S, W, t, cap, [("apart", 0, 1)]) == "out"
    assert seen["groups"] == cb.screen(t, cap, [("apart", 0, 1)])["groups"]


def test_the_screen_at_an_infinite_cap_keeps_every_allowed_group():
    S, W = _small(1, n=6)
    t = cp.column_table(S, W)
    cons = [("apart", 0, 1)]
    allowed = {tuple(sorted(t["members"][j])) for j in np.flatnonzero(cb.allowed_mask(t, cons))}
    assert cb.screen(t, np.inf, cons)["groups"] == allowed


# ---- every solve of a filtered node keeps the filter ----

def test_every_solve_of_a_filtered_node_keeps_the_filter():
    """The envelope's lines must come from covers the node holds. A weather-only cover from outside the filter
    gives a line below the node's own dual function, and the search stops at its crossing, a weaker bound (on
    seed 3 at 28 markets, 5325.58 against 5329.30 at the same node, and 59 nodes against 19)."""
    S, W = _small(1, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.01)[1]
    groups = cb.budget_groups(t, cap)
    with cb.blocking([]):
        free = cb.rows_sub(S, W, [])(0.0)
    assert any(tuple(sorted(g["members"])) not in groups for g in free[0])
    events = []
    cb.rows_node(S, W, cap, [], trace=events.append, groups=groups)
    solves = [e for e in events if e["event"] == "solve"]
    assert solves[0]["mu"] == 0.0 and len(solves) > 1
    assert all(tuple(sorted(g)) in groups for e in solves for g in e["groups"])


# ---- nested screens: a child's screen starts from its parent's groups ----

def _recording_screen(monkeypatch):
    calls = []
    real = cb._screen

    def rec(table, cap, cons, groups=None):
        out = real(table, cap, cons, groups)
        calls.append({"cons": tuple(tuple(c) for c in cons), "given": groups, "kept": out.get("groups")})
        return out
    monkeypatch.setattr(cb, "_screen", rec)
    return calls


def test_a_child_screen_is_given_its_parents_groups(monkeypatch):
    """Each child's region lies inside its parent's, so every cover under the cap there uses only groups the
    parent's fixing kept, and the child's screen searches inside them."""
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    calls = _recording_screen(monkeypatch)
    root = cb.budget_groups(t, cap)
    cb.branch_and_bound(cb.nested_node(S, W, t, cap, groups=root), cap)
    by_cons = {c["cons"]: c for c in calls}
    assert calls[0]["cons"] == () and calls[0]["given"] == root
    children = [c for c in calls if c["cons"]]
    assert children, "the search did not branch"
    for c in children:
        parent = by_cons[c["cons"][:-1]]
        assert c["given"] == parent["kept"]
        if c["kept"] is not None:
            assert c["kept"] <= parent["kept"]


def test_a_nested_screen_without_root_groups_starts_from_every_group(monkeypatch):
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    calls = _recording_screen(monkeypatch)
    cb.nested_node(S, W, t, cap)([], None)
    assert calls[0]["given"] is None


def test_a_nested_screen_records_the_groups_it_was_given():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    root = cb.budget_groups(t, cap)
    events = []
    cb.nested_node(S, W, t, cap, groups=root)([], events.append)
    first = events[0]
    assert first["event"] == "screen" and first["given_groups"] == len(root) >= first["kept_groups"]
    events = []
    cb.nested_node(S, W, t, cap)([], events.append)
    assert events[0]["given_groups"] is None


@settings(max_examples=8, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.0, 0.01, 0.05, 0.10]))
def test_the_nested_screened_branch_and_bound_matches_the_mip(seed, eps):
    """Inheriting the parent's groups drops no cover under the cap: the search proves the MIP's optimum."""
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, eps))
    out = cb.branch_and_bound(cb.nested_node(S, W, t, cap, groups=cb.budget_groups(t, cap)), cap)
    assert out["proved"] and out["weather"] == pytest.approx(opt, abs=1e-7 * max(1.0, opt))


# ---- warm starts: a child's cutting plane starts from the covers its ancestors found ----

def _recording(sub):
    mus = []

    def rec(mu):
        mus.append(mu)
        return sub(mu)
    return rec, mus


def _lines(covers, t):
    """(design, weather, sales) of column-index covers of the table."""
    return [([_col(t, j) for j in p], float(sum(t["weather"][j] for j in p)), float(sum(t["kpi"][j] for j in p)))
            for p in covers]


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.0, 0.01, 0.05, 0.2, 1.0]), st.data())
def test_kelley_without_lines_finds_the_lagrangian_bound(seed, eps, data):
    """With no lines given, the search is the envelope search of ``covariate_paths._lagrangian``: it solves at
    mu = 0 and for sales alone first, and reaches the same maximum of the dual function."""
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    cons = _cons(data, 8, size=2)
    try:
        ref = cp._lagrangian(cb.table_sub(t, cons), cap, 200)
    except (cb.Infeasible, cp.OverCap) as exc:
        with pytest.raises(type(exc)):
            cb.kelley(cb.table_sub(t, cons), cap)
        return
    sub, mus = _recording(cb.table_sub(t, cons))
    out = cb.kelley(sub, cap)
    tol = 1e-7 * max(1.0, abs(ref["bound"]))
    assert out["bound"] == pytest.approx(ref["bound"], abs=tol)
    assert out["incumbent_weather"] <= ref["incumbent_weather"] + tol
    assert mus[0] == 0.0 and (out["hi"] is None or mus[1] is None)
    assert out["certified"] and out["subproblems"] == len(mus) == len(out["covers"])
    if out["hi"] is not None:
        W_lo, K_lo = cp.design_cost(W, out["lo"]), cp.design_cost(S, out["lo"])
        W_hi, K_hi = cp.design_cost(W, out["hi"]), cp.design_cost(S, out["hi"])
        assert K_lo > cap >= K_hi
        mu = out["mu"]
        assert min(W_lo + mu * (K_lo - cap), W_hi + mu * (K_hi - cap)) >= out["bound"] - 1e-6 * max(1.0, abs(out["bound"]))


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.05, 0.2]), st.data())
def test_kelley_from_inherited_covers_reaches_the_same_bound_without_the_end_solves(seed, eps, data):
    """Every cover the node holds gives a line at or above its dual function, so lines from covers found before
    steer the search without changing its maximum. With a line on each side of the cap, neither the weather-only
    nor the sales-only solve runs."""
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    try:
        cold = cb.kelley(cb.table_sub(t, []), cap)
    except cp.OverCap:
        return
    covers = _covers(8, t)
    given_ = _lines(data.draw(st.lists(st.sampled_from(covers), min_size=1, max_size=6)), t)
    sub, mus = _recording(cb.table_sub(t, []))
    out = cb.kelley(sub, cap, lines=given_)
    tol = 1e-7 * max(1.0, abs(cold["bound"]))
    assert out["bound"] == pytest.approx(cold["bound"], abs=tol)
    assert out["subproblems"] == len(mus) and len(out["covers"]) == len(given_) + len(mus)
    over = any(K > cap for _, _, K in given_)
    under = any(K <= cap for _, _, K in given_)
    least_over = min(given_, key=lambda c: c[1])[2] > cap
    if under and least_over:
        assert mus[0] not in (0.0, None)
    if over and not under:
        assert mus[0] is None
    if under:
        assert None not in mus
    best_given = min([Wd for _, Wd, K in given_ if K <= cap], default=np.inf)
    assert out["incumbent_weather"] <= best_given + tol


def test_kelley_with_every_cover_given_solves_once():
    """With every cover's line in hand the model is the dual function itself: one solve at its maximum confirms
    it."""
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    cold = cb.kelley(cb.table_sub(t, []), cap)
    assert cold["hi"] is not None
    sub, mus = _recording(cb.table_sub(t, []))
    out = cb.kelley(sub, cap, lines=_lines(_covers(8, t), t))
    assert len(mus) == 1 and mus[0] not in (0.0, None)
    assert out["bound"] == pytest.approx(cold["bound"], abs=1e-7 * max(1.0, abs(cold["bound"])))


def test_kelley_given_only_covers_over_the_cap_still_finds_one_under_it():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    over = [c for c in _lines(_covers(8, t), t) if c[2] > cap][:3]
    sub, mus = _recording(cb.table_sub(t, []))
    out = cb.kelley(sub, cap, lines=over)
    assert mus[0] is None and len(mus) > 1
    assert out["bound"] == pytest.approx(cb.kelley(cb.table_sub(t, []), cap)["bound"], rel=1e-7)


def test_kelley_given_covers_over_the_cap_raises_when_none_is_under_it():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, 0.0)
    over = [c for c in _lines(_covers(8, t), t) if c[2] > cap][:2]
    with pytest.raises(cp.OverCap):
        cb.kelley(cb.table_sub(t, []), zK * 0.5, lines=over)


def test_kelley_given_only_covers_under_the_cap_solves_at_zero_first():
    """Lines all sloping down put the model's maximum at mu = 0, where the weather-only solve decides."""
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    under = [c for c in _lines(_covers(8, t), t) if c[2] <= cap][:2]
    sub, mus = _recording(cb.table_sub(t, []))
    out = cb.kelley(sub, cap, lines=under)
    assert mus[0] == 0.0 and None not in mus
    assert out["incumbent_weather"] <= min(c[1] for c in under)


def test_kelley_stops_at_zero_when_the_weather_optimum_fits():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    out = cb.kelley(cb.table_sub(t, []), np.inf)
    assert out["hi"] is None and out["subproblems"] == 1 and out["mu"] == 0.0
    assert out["bound"] == pytest.approx(out["incumbent_weather"])


def test_kelley_traces_its_lines_and_steps():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    lines = _lines(_covers(8, t), t)[:4]
    events = []
    cb.kelley(cb.table_sub(t, []), cap, lines=lines, trace=events.append)
    warm = [e for e in events if e["event"] == "warm"]
    assert len(warm) == 1 and warm[0]["lines"] == 4
    assert warm[0]["over"] == sum(K > cap for _, _, K in lines) and warm[0]["under"] == 4 - warm[0]["over"]
    assert warm[0]["least_over"] == (min(lines, key=lambda c: c[1])[2] > cap)
    assert [e for e in events if e["event"] == "step"]


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**16), st.data())
def test_inherit_keeps_exactly_the_covers_the_child_holds(seed, data):
    S, W = _small(seed, n=6)
    t = cp.column_table(S, W)
    covers = _lines(_covers(6, t), t)
    cons = _cons(data, 6)
    groups = data.draw(st.none() | st.just({tuple(sorted(g["members"])) for d, _, _ in covers[::2] for g in d}))
    kept = cb.inherit(covers, cons, groups)
    want = [c for c in covers if all(cb.allowed(g, cons) for g in c[0])
            and (groups is None or all(tuple(sorted(g["members"])) in groups for g in c[0]))]
    assert [c[0] for c in kept] == [c[0] for c in want]


# ---- fixing against the incumbent ----

@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from([0.01, 0.05, 0.2]), st.sampled_from([6, 8]),
       st.floats(0.0, 50.0), st.data())
def test_the_incumbent_cut_keeps_every_group_of_every_better_design(seed, eps, n, mu, data):
    """With mu >= 0 and W the incumbent, every cover under the cap that beats W has weather + mu sales at most
    W + mu cap, so reduced-cost fixing of that objective against that threshold drops none of its groups; a node
    the cut closes holds no such cover."""
    S, W = _small(seed, n=n)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    cons = _cons(data, n, size=2)
    ok = [p for p in _covers(n, t) if sum(t["kpi"][j] for j in p) <= cap
          and all(cb.allowed(_col(t, j), cons) for j in p)]
    if not ok:
        return
    weathers = sorted(sum(t["weather"][j] for j in p) for p in ok)
    W_best = data.draw(st.sampled_from(weathers))
    better = [p for p in ok if sum(t["weather"][j] for j in p) < W_best]
    out = cb._screen(t, cap, cons, cut=(W_best, mu))
    if out["outcome"] != "open":
        assert out["outcome"] == "beaten" and not better
        return
    for p in better:
        assert {tuple(sorted(t["members"][j])) for j in p} <= out["groups"]


def test_the_incumbent_cut_drops_groups():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    plain = cb._screen(t, cap, [])
    out = cb.kelley(cb.table_sub(t, []), cap)
    cut = cb._screen(t, cap, [], cut=(out["incumbent_weather"], out["mu"]))
    assert cut["outcome"] in ("open", "beaten")
    assert cut["outcome"] == "beaten" or cut["groups"] < plain["groups"]
    assert cut["cut_kept_groups"] == len(cut["groups"]) and cut["screen_kept_groups"] == len(plain["groups"])


def test_the_incumbent_cut_with_no_incumbent_is_the_screen():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    assert cb._screen(t, cap, [], cut=(np.inf, 1.0))["groups"] == cb._screen(t, cap, [])["groups"]


def test_the_incumbent_cut_refuses_a_negative_multiplier():
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    with pytest.raises(ValueError, match="multiplier"):
        cb._screen(t, _cap(t, 0.05)[1], [], cut=(1.0, -1.0))


def test_branch_and_bound_hands_the_incumbent_to_a_node_that_asks():
    lo = [_g([0], [1]), _g([2], [3])]
    hi = [_g([0], [2]), _g([1], [3])]
    seen = []

    def node(cons, trace=None, incumbent=None):
        seen.append(incumbent)
        return _env(1.0, 9.0, lo, hi) if not cons else _env(9.0, 9.0)
    cb.branch_and_bound(node, 1.0, with_incumbent=True)
    assert seen == [np.inf, 9.0, 9.0]


def test_a_node_no_better_than_the_incumbent_is_closed_and_traced():
    lo = [_g([0], [1]), _g([2], [3])]
    hi = [_g([0], [2]), _g([1], [3])]
    node, calls = _fake([_env(1.0, 9.0, lo, hi), cb.Beaten("none better"), _env(9.0, 9.0)])
    events = []
    out = cb.branch_and_bound(node, 1.0, trace=events.append)
    assert out["proved"] and out["weather"] == 9.0
    assert [e["outcome"] for e in events if e["event"] == "node"] == ["branched", "beaten", "closed"]


# ---- the warm node: inherited covers and the incumbent cut ----

@settings(max_examples=8, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.0, 0.01, 0.05, 0.10]), st.booleans(), st.booleans(),
       st.booleans(), st.booleans())
def test_the_warm_branch_and_bound_matches_the_mip(seed, eps, rooted, lines, cut, start):
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, eps))
    groups = cb.budget_groups(t, cap) if rooted else None
    out = cb.branch_and_bound(cb.warm_node(S, W, t, cap, groups=groups, lines=lines, cut=cut, start=start), cap,
                              with_incumbent=True)
    assert out["proved"] and out["weather"] == pytest.approx(opt, abs=1e-7 * max(1.0, opt))


def _branching_seed(eps=0.05, **switches):
    for seed in range(40):
        S, W = _small(seed, n=8)
        t = cp.column_table(S, W)
        cap = _cap(t, eps)[1]
        events = []
        out = cb.branch_and_bound(cb.warm_node(S, W, t, cap, **switches), cap, with_incumbent=True,
                                  trace=events.append)
        if out["nodes"] >= 3:
            return S, W, t, cap, events
    pytest.fail("no search branched")


def test_a_warm_child_starts_from_its_parents_covers():
    S, W, t, cap, events = _branching_seed()
    nodes = {e["node"]: e for e in events if e["event"] == "node"}
    by = {tuple(map(tuple, e["cons"])): e for e in nodes.values()}
    warm = {e["node"]: e for e in events if e["event"] == "warm"}
    solves = {}
    for e in events:
        if e["event"] == "solve":
            solves.setdefault(e["node"], []).append(e["mu"])
    children = [k for k, e in nodes.items() if e["cons"] and k in warm]
    assert children
    for k in children:
        parent = by[tuple(map(tuple, nodes[k]["cons"]))[:-1]]
        assert warm[k]["lines"] <= parent["covers_held"]
        if warm[k]["under"]:
            assert None not in solves.get(k, [])
        if warm[k]["least_over"] and warm[k]["under"] and solves.get(k):
            assert solves[k][0] not in (0.0, None)
    assert any(warm[k]["lines"] > 0 for k in children)
    assert warm[1]["lines"] == 0


def test_a_warm_node_cuts_against_the_incumbent_from_its_parents_multiplier():
    S, W, t, cap, events = _branching_seed()
    screens = {e["node"]: e for e in events if e["event"] == "screen"}
    nodes = {e["node"]: e for e in events if e["event"] == "node"}
    by = {tuple(map(tuple, e["cons"])): e for e in nodes.values()}
    assert screens[1]["cut_mu"] is None and screens[1]["cut_incumbent"] is None
    for k, s in screens.items():
        if k == 1:
            continue
        parent = by[tuple(map(tuple, nodes[k]["cons"]))[:-1]]
        assert s["cut_mu"] == parent["mu"] and s["cut_incumbent"] == nodes[k]["incumbent"]
        if s["outcome"] == "open":
            assert s["cut_kept_groups"] <= s["screen_kept_groups"]


def test_a_warm_node_without_lines_starts_every_envelope_cold_and_still_cuts():
    S, W, t, cap, events = _branching_seed(lines=False)
    warm = [e for e in events if e["event"] == "warm"]
    assert len(warm) >= 3 and all(e["lines"] == 0 for e in warm)
    screens = [e for e in events if e["event"] == "screen" and e["node"] != 1]
    assert screens and all(e["cut_mu"] is not None for e in screens)


def test_a_warm_node_without_the_cut_screens_like_the_nested_node_and_still_inherits():
    S, W, t, cap, events = _branching_seed(cut=False)
    screens = [e for e in events if e["event"] == "screen"]
    assert len(screens) >= 3
    assert all(e["cut_mu"] is None and e["cut_kept_groups"] == e["screen_kept_groups"]
               for e in screens if e["outcome"] == "open")
    assert all(e["outcome"] != "beaten" for e in screens)
    assert any(e["lines"] > 0 for e in events if e["event"] == "warm")


def test_a_warm_node_with_both_switches_off_matches_the_nested_node():
    S, W, t, cap, events = _branching_seed(lines=False, cut=False)
    plain = []
    cb.branch_and_bound(cb.nested_node(S, W, t, cap), cap, trace=plain.append)
    nodes = [(tuple(map(tuple, e["cons"])), e["outcome"]) for e in events if e["event"] == "node"]
    assert nodes == [(tuple(map(tuple, e["cons"])), e["outcome"]) for e in plain if e["event"] == "node"]


def test_a_warm_child_is_given_its_parents_groups(monkeypatch):
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.05)[1]
    calls = []
    real = cb._screen

    def rec(table, cap, cons, groups=None, cut=None):
        out = real(table, cap, cons, groups, cut)
        calls.append({"cons": tuple(tuple(c) for c in cons), "given": groups, "kept": out.get("groups")})
        return out
    monkeypatch.setattr(cb, "_screen", rec)
    root = cb.budget_groups(t, cap)
    cb.branch_and_bound(cb.warm_node(S, W, t, cap, groups=root), cap, with_incumbent=True)
    by_cons = {c["cons"]: c for c in calls}
    assert calls[0]["given"] == root
    children = [c for c in calls if c["cons"]]
    assert children
    for c in children:
        assert c["given"] == by_cons[c["cons"][:-1]]["kept"]


def test_a_warm_node_with_no_cover_is_infeasible_without_a_solve():
    S, W = _small(1, n=8)
    t = cp.column_table(S, W)
    events = []
    with pytest.raises(cb.Infeasible):
        cb.warm_node(S, W, t, _cap(t, 0.05)[1])([("together", u, u + 1) for u in range(4)], events.append)
    assert [e["event"] for e in events] == ["screen"] and events[0]["outcome"] == "infeasible"


def test_kelley_takes_the_best_given_cover_under_the_cap_as_its_incumbent():
    """The covers given under the cap are incumbents: a search whose solves find only worse covers returns the
    best given one."""
    under, over = [_g([0], [1])], [_g([0], [2])]

    def sub(mu):
        return [_g([1], [2])], 6.0, 4.0, 6.0 + mu * 4.0
    out = cb.kelley(sub, 5.0, lines=[(over, 1.0, 10.0), (under, 5.0, 0.0)])
    assert out["subproblems"] == 1 and out["mu"] == pytest.approx(0.4)
    assert out["incumbent"] == under and out["incumbent_weather"] == 5.0
    assert out["lo"] == over and out["hi"] == under


def test_inherit_drops_a_cover_with_a_group_outside_the_given_ones():
    S, W = _small(2, n=6)
    t = cp.column_table(S, W)
    covers = _lines(_covers(6, t), t)
    one = {tuple(sorted(g["members"])) for g in covers[0][0]}
    kept = cb.inherit(covers, [], one)
    assert kept and len(kept) < len(covers)
    assert all({tuple(sorted(g["members"])) for g in c[0]} <= one for c in kept)


def test_a_cut_below_every_cover_closes_the_node_as_beaten():
    """Weather is positive on every group, so with an incumbent of zero at mu = 0 no group fits and the node
    holds no cover that beats it."""
    S, W = _small(3, n=8)
    t = cp.column_table(S, W)
    out = cb._screen(t, _cap(t, 0.05)[1], [], cut=(0.0, 0.0))
    assert out["outcome"] == "beaten" and out["cut_kept_groups"] == 0
    assert out["cut_mu"] == 0.0 and out["cut_incumbent"] == 0.0


# ---- the start design: the known cover least at the solve's multiplier ----

def _value(c, mu):
    return c[1] if mu == 0.0 else c[2] if mu is None else c[1] + mu * c[2]


def _starting(sub):
    """A sub taking ``start``, recording (mu, start, cover found) and solving without it."""
    calls = []

    def rec(mu, start=None):
        out = sub(mu)
        calls.append((mu, start, (out[0], out[1], out[2])))
        return out
    return rec, calls


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.0, 0.01, 0.05, 0.2]), st.data())
def test_kelley_starts_each_solve_from_the_known_cover_least_at_its_multiplier(seed, eps, data):
    """With ``starts``, each solve is handed the cover least at its multiplier among the covers known when it
    runs (the given lines and the covers found before it), and none when no cover is known."""
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK, cap = _cap(t, eps)
    covers = _lines(_covers(8, t), t)
    given = data.draw(st.lists(st.sampled_from(covers), max_size=4)) if covers else []
    sub, calls = _starting(cb.table_sub(t, []))
    try:
        cb.kelley(sub, cap, given, starts=True)
    except cp.OverCap:
        pass
    known = list(given)
    assert calls
    for mu, start, found in calls:
        if not known:
            assert start is None
        else:
            least = min(_value(c, mu) for c in known)
            match = [c for c in known if c[0] == start]
            assert match and _value(match[0], mu) == pytest.approx(least)
        known.append(found)


def test_kelley_without_starts_calls_its_sub_with_the_multiplier_alone():
    def sub(mu):
        return [_g([1], [2])], 6.0, 4.0, 6.0 + mu * 4.0
    out = cb.kelley(sub, 5.0, lines=[([_g([0], [2])], 1.0, 10.0), ([_g([0], [1])], 5.0, 0.0)])
    assert out["subproblems"] == 1


def test_rows_sub_passes_its_start_to_the_library(monkeypatch):
    from mlsynth.utils.pangeo_helpers import columns
    S, W = _small(1, n=8)
    first = cp.rows_sub(S, W, {}, [0])(0.5)[0]
    seen, real = [], columns.solve_exact

    def rec(*a, **k):
        seen.append(k.get("start"))
        return real(*a, **k)
    monkeypatch.setattr(columns, "solve_exact", rec)
    with cb.blocking([]):
        cb.rows_sub(S, W, [])(0.5, start=first)
    assert seen == [first]


def test_a_warm_child_starts_its_solves_from_the_covers_it_holds():
    S, W, t, cap, events = _branching_seed()
    solves = [e for e in events if e["event"] == "solve"]
    warm = {e["node"]: e for e in events if e["event"] == "warm"}
    assert all(e["start_value"] is None for e in solves if e["node"] == 1 and e is solves[0])
    held = [e for e in solves if e["node"] != 1 and warm[e["node"]]["lines"] > 0]
    assert held and all(e["start_value"] is not None for e in held)
    assert all(e["start_value"] >= e["value"] - 1e-9 * max(1.0, abs(e["value"])) for e in solves
               if e["start_value"] is not None and e["proved"])


def test_a_warm_node_without_starts_hands_the_library_none():
    S, W, t, cap, events = _branching_seed(start=False)
    solves = [e for e in events if e["event"] == "solve"]
    assert solves and all(e["start_value"] is None for e in solves)


def _trace_file(tmp_path, rows):
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_the_parquet_copy_holds_a_column_that_is_a_count_in_one_event_and_a_list_in_another(tmp_path):
    import pandas as pd
    rows = [{"event": "filter", "groups": 4}, {"event": "solve", "groups": [3, 1], "mu": None},
            {"event": "node", "hi": {"members": [0, 1]}, "mu": 2.5}]
    out = cb.trace_to_parquet(_trace_file(tmp_path, rows))
    back = pd.read_parquet(out)
    assert out.endswith("trace.parquet") and len(back) == 3
    assert [json.loads(g) if isinstance(g, str) else g for g in back["groups"]][:2] == [4, [3, 1]]
    assert json.loads(back["hi"][2]) == {"members": [0, 1]}
    assert back["mu"][2] == 2.5 and pd.isna(back["mu"][1])


def test_the_parquet_copy_keeps_scalar_columns_typed(tmp_path):
    import pandas as pd
    out = cb.trace_to_parquet(_trace_file(tmp_path, [{"event": "a", "x": 1.5}, {"event": "b", "x": 2.0}]))
    assert pd.read_parquet(out)["x"].dtype == float


@settings(max_examples=40, deadline=None)
@given(st.lists(st.one_of(st.integers(-5, 5), st.floats(-1, 1), st.none(),
                          st.lists(st.integers(0, 9), max_size=3)), min_size=1, max_size=6))
def test_every_trace_value_survives_the_parquet_copy(tmp_path_factory, values):
    import pandas as pd
    path = _trace_file(tmp_path_factory.mktemp("t"), [{"event": "e", "v": v} for v in values])
    back = pd.read_parquet(cb.trace_to_parquet(path))["v"]
    mixed = any(isinstance(v, list) for v in values)
    for v, b in zip(values, back):
        if v is None:
            assert b is None or pd.isna(b)
        elif mixed:
            assert json.loads(b) == v
        else:
            assert b == pytest.approx(v)
