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


def test_a_node_over_the_cap_below_the_root_is_pruned_and_one_not_certified_stays_open():
    lo = [_g([0], [1]), _g([2], [3])]
    hi = [_g([0], [2]), _g([1], [3])]
    seen = []
    node, calls = _fake([_env(1.0, 5.0, lo, hi), cp.OverCap("over"), _env(2.0, 6.0, lo, hi, certified=False)])
    out = cb.branch_and_bound(node, 1.0, log=lambda *row: seen.append(row))
    assert out["nodes"] == 3 and len(calls) == 3
    assert calls[1] == [("together", 0, 1)] and calls[2] == [("apart", 0, 1)]
    assert out["weather"] == 5.0 and out["bound"] == 2.0 and not out["proved"]
    assert [r[0] for r in seen] == [1, 3]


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
    assert capsys.readouterr() == ("", "") and not caplog.records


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
    assert int(np.bitwise_or.reduce(mem[cb.allowed_mask(t, cons)])) == 2**5 - 1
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


# ---- the weather-only solve runs over every allowed group ----

def test_the_weather_only_solve_ignores_the_filter_and_the_others_keep_it():
    """The solve at mu = 0 relaxes the filter: its least cover over all allowed groups is a lower bound on the
    filtered one, and a cover over the cap is the envelope's start either way. Blocking the groups the filter
    drops makes that solve a harder problem (on seed 1 its optimum rises from 15.50 to 18.44), so it is solved
    without them; every solve with a sales price keeps the filter."""
    S, W = _small(1, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.01)[1]
    groups = cb.budget_groups(t, cap)
    with cb.blocking([]):
        free = cb.rows_sub(S, W, [])(0.0)
    with cb.blocking([], groups):
        filtered = cb.rows_sub(S, W, [], groups=groups)(0.0)
    assert free[1] < filtered[1] - 1e-6
    events = []
    cb.rows_node(S, W, cap, [], trace=events.append, groups=groups)
    solves = [e for e in events if e["event"] == "solve"]
    assert solves[0]["mu"] == 0.0 and solves[0]["weather"] == pytest.approx(free[1], rel=1e-12)
    assert any(tuple(sorted(g)) not in groups for g in solves[0]["groups"])
    assert len(solves) > 1
    assert all(tuple(sorted(g)) in groups for e in solves[1:] for g in e["groups"])


def test_a_filter_that_admits_no_cover_is_infeasible_at_the_node():
    """The weather-only cover is over the cap, so the filtered sales solve runs and finds no cover."""
    S, W = _small(4, n=8)
    cap = _cap(cp.column_table(S, W), 0.01)[1]
    with pytest.raises(cb.Infeasible):
        cb.rows_node(S, W, cap, [], groups={(0, 1)})


def test_a_weather_optimum_under_the_cap_is_the_node_answer_whatever_the_filter():
    """A cover that obeys the node's constraints and keeps within the cap is a design, inside the filter or not."""
    S, W = _small(4, n=8)
    with cb.blocking([]):
        free = cb.rows_sub(S, W, [])(0.0)
    out = cb.rows_node(S, W, np.inf, [], groups={(0, 1)})
    assert out["incumbent_weather"] == pytest.approx(free[1], rel=1e-12) and out["bound"] == out["incumbent_weather"]


def test_the_weather_only_solve_keeps_the_node_constraints():
    """Relaxing the filter at mu = 0 leaves the node's own constraints in place: its solve is the constrained,
    unfiltered weather optimum."""
    S, W = _small(1, n=8)
    t = cp.column_table(S, W)
    cap = _cap(t, 0.01)[1]
    cons = [("apart", 0, 1), ("together", 2, 3)]
    with cb.blocking(cons):
        want = cb.rows_sub(S, W, cons)(0.0)
    with cb.blocking([]):
        free = cb.rows_sub(S, W, [])(0.0)
    assert want[1] > free[1] + 1e-6
    events = []
    try:
        cb.rows_node(S, W, cap, cons, trace=events.append, groups=cb.budget_groups(t, cap))
    except (cb.Infeasible, cp.OverCap):
        pass
    first = next(e for e in events if e["event"] == "solve")
    assert first["mu"] == 0.0 and first["weather"] == pytest.approx(want[1], rel=1e-12)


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
