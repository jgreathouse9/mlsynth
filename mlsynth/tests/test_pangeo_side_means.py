"""The side-means start (:mod:`.side_means`): exact nearest neighbours of sets of markets by the distance between
their unit-weighted mean rows, the unions as candidate groups, and a first design for the streamed path from them.

The oracles: a split's cost from the scorer (:func:`.columns.score_columns`) for the cost identity, an all-pairs
numpy search for the tree's lists, :func:`.columns.column_index` for the ranks, and the library's own start
(automatic strata on the root LP's affinity) for the fallbacks.
"""
from __future__ import annotations

import dataclasses
import itertools
import logging
import math
import warnings
from dataclasses import replace
from math import comb

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import columns, cover, side_means as sm, strata, streamed
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning, SideMeansStartReport


def _paths(seed, n, T=10, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _brute(P, table, k):
    """Every set's k nearest disjoint sets of each size by an all-pairs numpy search: the sorted distances."""
    N, q = table.members.shape[0], table.members.shape[1]
    out = np.full((N, q, k), np.inf)
    for a in range(N):
        A = set(table.members[a][table.members[a] >= 0])
        for t in range(q):
            lo, hi = table.bounds[t], table.bounds[t + 1]
            d = [float(np.sum((P[a] - P[b]) ** 2)) for b in range(lo, hi)
                 if not A & set(table.members[b][table.members[b] >= 0])]
            d = sorted(d)[:k]
            out[a, t, :len(d)] = d
    return out


def _union_sets(J, table):
    """The unions of each set with each listed neighbour, as frozensets of positions."""
    got = set()
    for a in range(J.shape[0]):
        for b in J[a].ravel():
            if b >= 0:
                got.add(frozenset(table.members[a][table.members[a] >= 0]) | frozenset(
                    table.members[b][table.members[b] >= 0]))
    return got


# ---------------------------------------------------------------- the set table

@settings(max_examples=30, deadline=None)
@given(n=st.integers(1, 12), q=st.integers(1, 4))
def test_the_table_holds_every_set_of_one_to_q_markets_once(n, q):
    tab = sm.set_table(n, q)
    q_eff = min(q, n)
    assert tab.members.shape == (sum(comb(n, s) for s in range(1, q_eff + 1)), q_eff)
    assert tab.bounds.tolist() == [0] + list(np.cumsum([comb(n, s) for s in range(1, q_eff + 1)]))
    seen = set()
    for i, row in enumerate(tab.members):
        S = tuple(int(v) for v in row if v >= 0)
        assert list(S) == sorted(S) and len(S) == tab.sizes[i] and all(v == -1 for v in row[len(S):])
        assert tab.bounds[len(S) - 1] <= i < tab.bounds[len(S)]
        word = [0] * tab.masks.shape[1]
        for v in S:
            word[v // 64] |= 1 << (v % 64)
        assert [int(w) for w in tab.masks[i]] == word
        seen.add(S)
    assert len(seen) == tab.members.shape[0]


def test_the_table_masks_span_more_than_one_word():
    tab = sm.set_table(70, 1)
    assert tab.masks.shape == (70, 2)
    assert int(tab.masks[69, 1]) == 1 << 5 and int(tab.masks[69, 0]) == 0


@pytest.mark.parametrize("n, q", [(0, 2), (5, 0), (5, -1)])
def test_the_table_refuses_an_empty_arm_or_a_size_below_one(n, q):
    with pytest.raises(MlsynthConfigError, match="side-means"):
        sm.set_table(n, q)


# ---------------------------------------------------------------- the cost identity

def _split_cost(P, table, A, B):
    index = {tuple(int(v) for v in row if v >= 0): i for i, row in enumerate(table.members)}
    return float(np.sum((P[index[tuple(sorted(A))]] - P[index[tuple(sorted(B))]]) ** 2))


def _cheapest_split(P, table, g, Q):
    best = np.inf
    for m in range(1, len(g)):
        for A in itertools.combinations(g, m):
            B = tuple(v for v in g if v not in A)
            if len(A) <= Q and len(B) <= Q:
                best = min(best, _split_cost(P, table, A, B))
    return best


@pytest.mark.parametrize("objective", ["ss_res", "weighted"])
@pytest.mark.parametrize("with_cov", [False, True])
@pytest.mark.parametrize("with_unit_weights", [False, True])
def test_a_groups_cheapest_split_is_the_distance_between_its_halves_mean_rows(objective, with_cov,
                                                                              with_unit_weights):
    n, Q, T = 7, 2, 9
    Y = _paths(3, n, T)
    rng = np.random.default_rng(4)
    w = np.linspace(0.5, 1.5, T) if objective == "weighted" else None
    cov = rng.normal(size=(n, 2)) * [1.0, 30.0] if with_cov else None
    scales, om = (np.array([1.3, 25.0]), np.array([0.7, 2.0])) if with_cov else (None, None)
    u = rng.uniform(0.5, 3.0, n) if with_unit_weights else None
    pool = columns.score_columns(np.arange(n), Y, Q, objective=objective, weights=w, cov=cov, cov_scales=scales,
                                 cov_weights=om, unit_weights=u)
    X = strata.cost_rows(Y, objective, weights=w, cov=cov, cov_scales=scales, cov_weights=om)
    tab = sm.set_table(n, Q)
    P = sm.set_coordinates(X, tab, u)
    for j in range(len(pool)):
        g = tuple(int(v) for v in pool.members[j] if v >= 0)
        got = _cheapest_split(P, tab, g, Q)
        assert got == pytest.approx(float(pool.cost[j]), rel=1e-9, abs=1e-9 * float(pool.cost.max()))


def test_principal_coordinates_keep_every_distance_and_drop_only_null_directions():
    n, T = 9, 40                                   # more periods than markets: at most n - 1 coordinates
    X = strata.cost_rows(_paths(5, n, T), "ss_res")
    tab = sm.set_table(n, 2)
    P = sm.set_coordinates(X, tab)
    assert P.shape[1] <= n - 1
    M = np.vstack([X[[v for v in row if v >= 0]].mean(axis=0) for row in tab.members])
    for a, b in [(0, 5), (3, 20), (11, 40)]:
        assert np.sum((P[a] - P[b]) ** 2) == pytest.approx(np.sum((M[a] - M[b]) ** 2), rel=1e-10)


def test_equal_rows_leave_one_zero_coordinate():
    X = np.zeros((5, 4))
    P = sm.set_coordinates(X, sm.set_table(5, 2))
    assert P.shape == (15, 1) and not P.any()


def test_coordinates_refuse_rows_that_are_not_finite_or_weights_that_are_not_positive():
    tab = sm.set_table(4, 2)
    X = np.ones((4, 3))
    X[1, 2] = np.nan
    with pytest.raises(MlsynthDataError, match="finite"):
        sm.set_coordinates(X, tab)
    with pytest.raises(MlsynthDataError, match="unit weights"):
        sm.set_coordinates(np.ones((4, 3)), tab, np.array([1.0, 0.0, 1.0, 1.0]))
    with pytest.raises(MlsynthConfigError, match="rows"):
        sm.set_coordinates(np.ones((5, 3)), tab)


# ---------------------------------------------------------------- the tree search

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(2, 11), q=st.integers(1, 3), k=st.integers(1, 6),
       dims=st.integers(1, 5), leaf=st.integers(1, 9))
def test_the_tree_lists_are_the_exact_nearest_disjoint_sets(seed, n, q, k, dims, leaf):
    X = strata.cost_rows(_paths(seed, n), "ss_res")
    tab = sm.set_table(n, q)
    P = sm.set_coordinates(X, tab)
    J, D = sm.nearest_sets(P, tab, k, tree_dims=dims, leaf=leaf)
    ref = _brute(P, tab, k)
    scale = max(float(np.max(D[np.isfinite(D)], initial=0.0)), 1.0)
    assert np.array_equal(np.isfinite(D), np.isfinite(ref))
    fin = np.isfinite(ref)
    assert np.allclose(D[fin], ref[fin], rtol=1e-10, atol=1e-12 * scale)
    for a in range(J.shape[0]):
        A = set(tab.members[a][tab.members[a] >= 0])
        for t in range(J.shape[1]):
            for i in range(k):
                b = J[a, t, i]
                assert (b >= 0) == np.isfinite(D[a, t, i])
                if b >= 0:
                    assert tab.bounds[t] <= b < tab.bounds[t + 1]
                    assert not A & set(tab.members[b][tab.members[b] >= 0])
                    assert D[a, t, i] == pytest.approx(float(np.sum((P[a] - P[b]) ** 2)), rel=1e-10,
                                                       abs=1e-12 * scale)
            row = D[a, t][np.isfinite(D[a, t])]
            assert np.all(np.diff(row) >= 0)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 10))
def test_the_candidate_groups_do_not_depend_on_the_order_of_the_markets(seed, n):
    q, k = 2, 3
    X = strata.cost_rows(_paths(seed, n), "ss_res")
    perm = np.random.default_rng(seed + 1).permutation(n)
    got = []
    for rows, back in ((X, np.arange(n)), (X[perm], perm)):
        tab = sm.set_table(n, q)
        P = sm.set_coordinates(rows, tab)
        J, _ = sm.nearest_sets(P, tab, k)
        got.append({frozenset(int(back[v]) for v in g) for g in _union_sets(J, tab)})
    assert got[0] == got[1]


def test_the_tree_search_refuses_a_count_or_dimension_below_one():
    tab = sm.set_table(5, 2)
    P = sm.set_coordinates(strata.cost_rows(_paths(0, 5), "ss_res"), tab)
    for kw in (dict(k=0), dict(k=2, tree_dims=0), dict(k=2, leaf=0)):
        with pytest.raises(MlsynthConfigError, match="side-means"):
            sm.nearest_sets(P, tab, **kw)


# ---------------------------------------------------------------- the candidate groups

@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(2, 12), q=st.integers(1, 3), k=st.integers(1, 4))
def test_the_candidates_are_the_unions_once_each_in_pool_order(seed, n, q, k):
    X = strata.cost_rows(_paths(seed, n), "ss_res")
    tab = sm.set_table(n, q)
    J, _ = sm.nearest_sets(sm.set_coordinates(X, tab), tab, k)
    width = max(min(2 * q, n), 1)
    G, rows = sm.candidate_groups(J, tab, n, width)
    assert G.shape[1] == width
    want = _union_sets(J, tab)
    got = [frozenset(int(v) for v in g if v >= 0) for g in G]
    assert len(got) == len(set(got)) and set(got) == want
    for g in G:
        m = int(np.sum(g >= 0))
        assert 2 <= m <= width and list(g[:m]) == sorted(g[:m]) and np.all(g[m:] == -1)
    assert rows.tolist() == [columns.column_index(tuple(int(v) for v in g if v >= 0), n) for g in G]
    assert np.all(np.diff(rows) > 0)


@settings(max_examples=40, deadline=None)
@given(data=st.data(), n=st.integers(2, 30), q=st.integers(1, 3))
def test_group_ranks_are_the_pools_rows(data, n, q):
    width = min(2 * q, n)
    m = data.draw(st.integers(2, width))
    g = sorted(data.draw(st.sets(st.integers(0, n - 1), min_size=m, max_size=m)))
    row = np.full((1, width), -1, np.int64)
    row[0, :m] = g
    assert int(sm.group_rows(row, n)[0]) == columns.column_index(tuple(g), n)


def test_ranks_refuse_a_row_that_is_not_ascending():
    with pytest.raises(MlsynthConfigError, match="ascending"):
        sm.group_rows(np.array([[3, 1, -1]]), 5)


# ---------------------------------------------------------------- the kernels' Python bodies

@pytest.mark.parametrize("seed,n,q,k,dims,leaf", [(0, 9, 2, 3, 2, 2), (4, 8, 3, 4, 5, 1), (7, 11, 1, 2, 1, 3)])
def test_each_kernels_python_body_gives_its_compiled_answer(monkeypatch, seed, n, q, k, dims, leaf):
    """The tree search, its box distance, the unions, the members and the ranks, each run as its Python body
    (``py_func``), give the compiled kernels' lists, distances, groups and rows bit for bit."""
    X = strata.cost_rows(_paths(seed, n), "ss_res")
    tab = sm.set_table(n, q)
    P = sm.set_coordinates(X, tab)
    width = max(min(2 * q, n), 1)

    def run():
        J, D = sm.nearest_sets(P, tab, k, tree_dims=dims, leaf=leaf)
        G, rows = sm.candidate_groups(J, tab, n, width)
        return J, D, G, rows

    compiled = run()
    for name in ("_box", "_search", "_unions", "_members", "_ranks"):
        monkeypatch.setattr(sm, name, getattr(sm, name).py_func)
    for a, b in zip(compiled, run()):
        assert a.dtype == b.dtype and np.array_equal(a, b)


# ---------------------------------------------------------------- the start

Q3 = 3


def _prepared(Y, n):
    return streamed.prepare(np.arange(n), Y, Q3, min_pairs=1)


def test_the_start_is_a_design_of_the_arm_with_its_report():
    n = 13
    Y = _paths(11, n, T=12)
    prepared = _prepared(Y, n)
    X = strata.cost_rows(Y, "ss_res")
    chosen, rep = sm.start(prepared, X, Y)
    assert isinstance(rep, SideMeansStartReport)
    assert chosen is not None and rep.design_found
    members = sorted(int(u) for g in chosen for u in g["members"])
    assert members == list(range(n))
    assert all(2 <= len(g["members"]) <= 2 * Q3 for g in chosen) and len(chosen) >= prepared.k
    assert rep.cost == pytest.approx(sum(float(g["score"]) for g in chosen), rel=1e-12)
    assert rep.sets == sum(comb(n, s) for s in range(1, Q3 + 1)) and rep.neighbours == sm.NEIGHBOURS
    assert 1 <= rep.coordinates <= n - 1 and rep.groups > 0 and rep.seconds >= 0.0
    # every group of the start is one of the scorer's: its score is the scorer's cost of that group
    cost, _, _, _ = streamed._score_rows(
        np.array([sorted(g["members"]) + [-1] * (prepared.scorer.width - len(g["members"])) for g in chosen]),
        *prepared.scorer.args)
    assert np.allclose(cost, [float(g["score"]) for g in chosen], rtol=0, atol=0)
    # and its halves are the scorer's split: the score is the squared distance of their mean rows
    for g in chosen:
        a, b = np.asarray(g["side_a"]), np.asarray(g["side_b"])
        assert 1 <= a.size <= Q3 and 1 <= b.size <= Q3
        assert sorted(a.tolist() + b.tolist()) == sorted(int(v) for v in g["members"])
        gap = X[a].mean(axis=0) - X[b].mean(axis=0)
        assert float(gap @ gap) == pytest.approx(float(g["score"]), rel=1e-9, abs=1e-12)


def test_the_start_builds_its_own_sets_where_the_scorer_keeps_no_join():
    """A scorer without the set join (``join=False``) leaves the start to build the same sets and tree: the same
    design and report."""
    n = 12
    Y = _paths(21, n, T=12)
    prepared = _prepared(Y, n)
    assert prepared.scorer.join() is not None
    off = streamed.Prepared(streamed.Scorer(np.arange(n), Y, Q3, join=False), prepared.root, prepared.k,
                            prepared.seconds)
    X = strata.cost_rows(Y, "ss_res")
    a, ra = sm.start(prepared, X, Y)
    b, rb = sm.start(off, X, Y)
    assert [sorted(g["members"]) for g in a] == [sorted(g["members"]) for g in b]
    da, db = dataclasses.asdict(ra), dataclasses.asdict(rb)
    da.pop("seconds"), db.pop("seconds")
    assert da == db


def test_the_start_is_never_worse_than_the_seed_partition_on_easy_arms():
    for seed in range(4):
        n = 12
        Y = _paths(seed, n, T=12)
        prepared = _prepared(Y, n)
        chosen, rep = sm.start(prepared, strata.cost_rows(Y, "ss_res"), Y)
        pool = columns.score_columns(np.arange(n), Y, Q3)
        seed_cost = float(sum(pool.cost[[columns.column_index(g, n) for g in columns.seed_partition(n)]]))
        assert rep.design_found and rep.cost <= seed_cost + 1e-9


def test_with_no_design_in_the_pool_the_start_reports_none(monkeypatch):
    n = 10
    Y = _paths(2, n, T=12)
    prepared = _prepared(Y, n)
    monkeypatch.setattr(sm.cover, "start_design", lambda *a, **kw: _none(7))
    monkeypatch.setattr(sm.cover, "search", lambda *a, **kw: _none(5))
    monkeypatch.setattr(sm.popmusic, "improve", _no_popmusic)
    chosen, rep = sm.start(prepared, strata.cost_rows(Y, "ss_res"), Y)
    assert chosen is None and not rep.design_found and rep.cost is None and rep.search_nodes == 12
    assert rep.found_by is None and rep.popmusic_start is None and rep.popmusic_nodes == 0


def test_with_no_design_the_start_logs_it_when_verbose(monkeypatch, caplog):
    n = 10
    Y = _paths(2, n, T=12)
    monkeypatch.setattr(sm.cover, "start_design", lambda *a, **kw: _none(7))
    monkeypatch.setattr(sm.cover, "search", lambda *a, **kw: _none(5))
    with caplog.at_level(logging.INFO, logger=sm.logger.name):
        sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y, verbose=True)
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == sm.logger.name)
    assert "no design over the candidate groups (12 nodes)" in text


def _none(nodes):
    return sm.cover.CoverSearch(rows=np.zeros(0, np.int64), status="node_limit", nodes=nodes, upper=np.inf,
                                lower=0.0)


def _no_popmusic(*a, **kw):
    raise AssertionError("POPMUSIC runs only on the capped search's design or a widened window's")


def test_where_the_first_window_holds_the_design_popmusic_does_not_run(monkeypatch):
    n = 13
    Y = _paths(11, n, T=12)
    monkeypatch.setattr(sm.popmusic, "improve", _no_popmusic)
    chosen, rep = sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y)
    assert chosen is not None and rep.found_by == "start_design" and rep.widened == 0
    assert rep.popmusic_start is None and rep.popmusic_nodes == 0


def test_a_start_report_built_without_its_counts_reads_that_nothing_ran():
    """Unit: the report's optional fields default to the step not having run: no search nodes, no step named, no
    POPMUSIC, and a window that was not widened."""
    rep = SideMeansStartReport(sets=1, coordinates=1, neighbours=1, groups=1, design_found=False, cost=None,
                               seconds=0.0)
    assert (rep.search_nodes, rep.found_by, rep.popmusic_start, rep.popmusic_nodes, rep.widened) == (0, None, None, 0, 0)


def _windows_widen(monkeypatch, alpha=4, delta=2):
    """A start whose first window, one group a market, holds no design, so its windows widen. POPMUSIC's first
    cluster is set to ``alpha`` markets and its growth to ``delta`` (None leaves the module's), so that its passes
    fit a small arm. The start design's result and POPMUSIC's calls are recorded."""
    calls = {"windows": [], "popmusic": []}
    real_start, real_improve = sm.cover.start_design, sm.popmusic.improve
    monkeypatch.setattr(sm.cover, "START_PER_UNIT", 1)
    if alpha is not None:
        monkeypatch.setattr(sm.popmusic, "ALPHA", alpha)
        monkeypatch.setattr(sm.popmusic, "DELTA", delta)

    def start_design(pool, root, k, Q, **kw):
        res = real_start(pool, root, k, Q, **kw)
        calls["windows"].append(dict(pool=pool, res=res))
        return res

    def improve(pool, root, k, Q, rows, paths, node_limit, **kw):
        pm = real_improve(pool, root, k, Q, rows, paths, node_limit, **kw)
        calls["popmusic"].append(dict(rows=np.asarray(rows), paths=np.asarray(paths), node_limit=node_limit,
                                      kw=dict(kw), pm=pm,
                                      groups={tuple(int(u) for u in pool.members[j] if u >= 0) for j in pm["rows"]}))
        return pm

    monkeypatch.setattr(sm.cover, "start_design", start_design)
    monkeypatch.setattr(sm.popmusic, "improve", improve)
    return calls


def _groups(chosen):
    return {tuple(sorted(int(u) for u in g["members"])) for g in chosen}


def test_a_design_from_a_widened_window_gets_popmusics_passes_up_to_half_the_arm(monkeypatch):
    # 20 markets and a first window of one group a market: the first two windows are proved to hold no design and the
    # third gives it. With POPMUSIC's first cluster at 4 markets, the pass at 10 markets, half the arm, takes a cover:
    # the test sees the passes run, the bound on their clusters, and POPMUSIC's design kept.
    n = 20
    Y = _paths(7, n, T=12)
    calls = _windows_widen(monkeypatch)
    chosen, rep = sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y, popmusic_node_limit=50_000,
                           popmusic_work_limit=10 ** 9)
    (w,), (p,) = calls["windows"], calls["popmusic"]
    res, pool = w["res"], w["pool"]
    windows_cost = math.fsum(float(pool.cost[j]) for j in res.rows)
    assert res.rows.size and res.widened == 2
    # POPMUSIC from the windows' design, clustering on the paths centred over time, with the budgets given and no
    # cluster above half the arm
    assert np.array_equal(np.sort(p["rows"]), np.sort(res.rows))
    assert np.allclose(p["paths"], Y - Y.mean(axis=1, keepdims=True), rtol=0, atol=0)
    assert p["node_limit"] == 50_000 and p["kw"] == dict(work_limit=10 ** 9, largest=n // 2)
    assert [t[0] for t in p["pm"]["trace"]] == [4, 6, 8, 10]
    assert p["pm"]["improved"] > 0 and rep.cost < 0.97 * windows_cost
    assert _groups(chosen) == p["groups"]                                                   # POPMUSIC's design
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n))
    assert rep.cost == pytest.approx(sum(float(g["score"]) for g in chosen), rel=1e-12)
    # the report: the windows found it, widened twice; POPMUSIC's start and nodes; the searches' nodes without them
    assert rep.design_found and rep.found_by == "start_design" and rep.widened == 2
    assert rep.popmusic_start == windows_cost and rep.popmusic_nodes == p["pm"]["nodes"] > 0
    assert rep.search_nodes == res.nodes


def test_a_popmusic_budget_of_zero_keeps_the_widened_windows_design(monkeypatch):
    n = 20
    Y = _paths(7, n, T=12)
    calls = _windows_widen(monkeypatch)
    monkeypatch.setattr(sm.popmusic, "improve", _no_popmusic)
    chosen, rep = sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y, popmusic_node_limit=0)
    (w,) = calls["windows"]
    assert rep.found_by == "start_design" and rep.widened == 2
    assert rep.popmusic_start is None and rep.popmusic_nodes == 0
    assert _groups(chosen) == {tuple(int(u) for u in w["pool"].members[j] if u >= 0) for j in w["res"].rows}


def test_on_an_arm_below_two_first_clusters_no_pass_fits_half_the_arm(monkeypatch):
    # POPMUSIC's first cluster holds popmusic.ALPHA markets: an arm of fewer than twice that has no pass at or below
    # half of it, and the windows' design stands.
    n = 20
    Y = _paths(7, n, T=12)
    calls = _windows_widen(monkeypatch, alpha=None)
    assert n // 2 < sm.popmusic.ALPHA
    chosen, rep = sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y)
    (w,), (p,) = calls["windows"], calls["popmusic"]
    assert p["kw"]["largest"] == n // 2 and p["pm"]["passes"] == 0 and rep.popmusic_nodes == 0
    assert p["node_limit"] == sm.cover.POPMUSIC_NODE_LIMIT and p["kw"]["work_limit"] is None
    assert rep.widened == 2 and rep.cost == rep.popmusic_start
    assert _groups(chosen) == {tuple(int(u) for u in w["pool"].members[j] if u >= 0) for j in w["res"].rows}


def test_half_an_arm_of_an_odd_number_of_markets_rounds_down(monkeypatch):
    # 19 markets: the clusters hold at most 9. With a first cluster of 4 growing by 2 the passes are at 4, 6 and 8,
    # and none at 10.
    n = 19
    Y = _paths(0, n, T=12)
    calls = _windows_widen(monkeypatch)
    _, rep = sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y)
    (p,) = calls["popmusic"]
    assert rep.widened == 2 and p["kw"]["largest"] == 9 and [t[0] for t in p["pm"]["trace"]] == [4, 6, 8]


def _level_spread_walk(seed, n, sigma, T=12):
    """A random-walk panel whose markets' levels are spread by a lognormal factor exp(sigma z) of median 1."""
    Y = 10.0 + np.random.default_rng(seed).normal(size=(n, T)).cumsum(axis=1)
    scale = np.exp(sigma * np.random.default_rng(1000 + seed).standard_normal(n))
    return Y * (scale / np.median(scale))[:, None]


def test_regression_on_a_level_spread_arm_the_widened_windows_design_is_lowered():
    """The reproduction, with every constant the library's. 32 markets whose levels spread over a lognormal factor,
    the largest 96 times the median. The start's first three windows are proved to hold no design; the fourth, of
    81,920 groups, gives one when its search stops at its node cap, 29.1% above the root bound on an arm whose
    optimum is 1.25% above it. POPMUSIC's pass at 16 markets, half the arm, takes that design to 5.2% above the
    bound."""
    n = 32
    Y = _level_spread_walk(11, n, 2.0)
    assert 90 < Y.mean(axis=1).max() / np.median(Y.mean(axis=1)) < 100
    prepared = _prepared(Y, n)
    chosen, rep = sm.start(prepared, strata.cost_rows(Y, "ss_res"), Y)
    L = float(prepared.root.bound)
    assert rep.cost < 1.07 * L                                  # 1.29 L without the pass
    assert rep.found_by == "start_design" and rep.widened == 3
    assert rep.popmusic_start > 1.25 * L and rep.popmusic_nodes > 0
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n)) and len(chosen) >= prepared.k


def test_the_widened_start_is_silent_by_default_and_logs_its_popmusic_when_verbose(monkeypatch, caplog):
    n = 20
    Y = _paths(7, n, T=12)
    _windows_widen(monkeypatch)
    prepared, X = _prepared(Y, n), strata.cost_rows(Y, "ss_res")
    with caplog.at_level(logging.DEBUG, logger=sm.logger.name):
        sm.start(prepared, X, Y)
    assert not [r for r in caplog.records if r.name == sm.logger.name]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=sm.logger.name):
        _, rep = sm.start(prepared, X, Y, verbose=True)
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == sm.logger.name)
    assert "windows, proved, " in text and "window growths: 2" in text
    assert "POPMUSIC over clusters of at most 10 markets" in text
    assert f"{rep.popmusic_start:.10g} -> {rep.cost:.10g}, {rep.popmusic_nodes} nodes" in text


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(8, 18), per=st.sampled_from([1, 2, 40]),
       cap=st.sampled_from([5, 60, 200_000]), budget=st.sampled_from([0, 3, 5_000]), alpha=st.integers(2, 6))
def test_property_popmusic_runs_on_a_widened_or_capped_design_and_never_raises_it(seed, n, per, cap, budget, alpha):
    """Property: over arms, first windows, node caps, POPMUSIC budgets and first cluster sizes. The start with
    POPMUSIC returns a design exactly when the start without it does, a design of the arm at a cost no higher.
    POPMUSIC runs exactly where its budget is above 0 and the design came from a widened window or from the capped
    search, and it starts from the design the start without it returns; elsewhere the two starts are one design."""
    Y = _paths(seed, n, T=12)
    prepared = _prepared(Y, n)
    X = strata.cost_rows(Y, "ss_res")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sm.cover, "START_PER_UNIT", per)
        mp.setattr(sm.cover, "START_NODE_LIMIT", cap)
        mp.setattr(sm.popmusic, "ALPHA", alpha)
        mp.setattr(sm.popmusic, "DELTA", 2)
        plain, r0 = sm.start(prepared, X, Y, popmusic_node_limit=0)
        chosen, rep = sm.start(prepared, X, Y, popmusic_node_limit=budget)
    assert r0.popmusic_start is None and r0.popmusic_nodes == 0
    assert (chosen is None) == (plain is None) and rep.found_by == r0.found_by and rep.widened == r0.widened >= 0
    if plain is None:
        return
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n)) and len(chosen) >= prepared.k
    assert rep.cost <= r0.cost * (1 + 1e-9)
    if budget > 0 and (rep.found_by == "capped_search" or rep.widened > 0):
        assert rep.popmusic_start == r0.cost and rep.popmusic_nodes <= budget
    else:
        assert rep.popmusic_start is None and rep.popmusic_nodes == 0
        assert _groups(chosen) == _groups(plain)


def _greedy_finds_none(monkeypatch, widened=0):
    """The greedy start finds no design, after ``widened`` growths of its window; the capped search and POPMUSIC run,
    their calls recorded."""
    calls = {"search": [], "popmusic": []}
    real_search, real_improve = sm.cover.search, sm.popmusic.improve
    monkeypatch.setattr(sm.cover, "start_design", lambda *a, **kw: replace(_none(7), widened=widened))

    def search(pool, root, keep, k, Q, upper, node_limit, **kw):
        res = real_search(pool, root, keep, k, Q, upper, node_limit, **kw)
        calls["search"].append(dict(groups=len(pool), keep=np.asarray(keep), upper=upper, node_limit=node_limit,
                                    rows=res.rows, nodes=res.nodes))
        return res

    def improve(pool, root, k, Q, rows, paths, node_limit, **kw):
        pm = real_improve(pool, root, k, Q, rows, paths, node_limit, **kw)
        calls["popmusic"].append(dict(rows=np.asarray(rows), paths=np.asarray(paths), node_limit=node_limit,
                                      work_limit=kw.get("work_limit"), largest=kw.get("largest", "not given"), pm=pm,
                                      groups={tuple(int(u) for u in pool.members[j] if u >= 0) for j in pm["rows"]}))
        return pm

    monkeypatch.setattr(sm.cover, "search", search)
    monkeypatch.setattr(sm.popmusic, "improve", improve)
    return calls


@pytest.mark.parametrize("widened", [0, 3])
def test_where_the_greedy_start_finds_none_popmusic_improves_the_capped_searchs_design(monkeypatch, widened):
    # 20 markets, more than POPMUSIC's first cluster (popmusic.ALPHA), and the capped search cut to 50 nodes, so its
    # design is one POPMUSIC lowers: the test has power to see POPMUSIC's design kept. Whether or not the windows
    # were widened before they stopped with no design, POPMUSIC runs at every cluster size, here 16 of the 20 markets.
    n = 20
    Y = _paths(0, n, T=12)
    calls = _greedy_finds_none(monkeypatch, widened)
    monkeypatch.setattr(sm.cover, "START_NODE_LIMIT", 50)
    prepared = _prepared(Y, n)
    chosen, rep = sm.start(prepared, strata.cost_rows(Y, "ss_res"), Y, popmusic_node_limit=50_000,
                           popmusic_work_limit=10 ** 9)
    (s,), (p,) = calls["search"], calls["popmusic"]
    # the capped search: every candidate group, no incumbent, the start's own cap
    assert np.array_equal(s["keep"], np.arange(s["groups"])) and s["upper"] == np.inf
    assert s["node_limit"] == sm.cover.START_NODE_LIMIT == 50 and s["rows"].size
    # POPMUSIC from its design, clustering on the paths centred over time, with the budgets given
    assert np.array_equal(np.sort(p["rows"]), np.sort(s["rows"]))
    assert np.allclose(p["paths"], Y - Y.mean(axis=1, keepdims=True), rtol=0, atol=0)
    assert p["node_limit"] == 50_000 and p["work_limit"] == 10 ** 9
    assert p["largest"] is None and [t[0] for t in p["pm"]["trace"]] == [sm.popmusic.ALPHA] == [16]
    assert chosen is not None and rep.design_found and rep.found_by == "capped_search" and rep.widened == widened
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n))
    assert rep.popmusic_nodes == p["pm"]["nodes"] and rep.search_nodes == 7 + s["nodes"]
    assert rep.cost <= rep.popmusic_start + 1e-12 * abs(rep.popmusic_start)
    assert {tuple(sorted(int(u) for u in g["members"])) for g in chosen} == p["groups"]    # POPMUSIC's design
    assert p["pm"]["improved"] > 0 and rep.cost < 0.9 * rep.popmusic_start
    assert rep.cost == pytest.approx(sum(float(g["score"]) for g in chosen), rel=1e-12)


def test_a_popmusic_budget_of_zero_keeps_the_capped_searchs_design(monkeypatch):
    n = 13
    Y = _paths(11, n, T=12)
    calls = _greedy_finds_none(monkeypatch)
    monkeypatch.setattr(sm.popmusic, "improve", _no_popmusic)
    chosen, rep = sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y, popmusic_node_limit=0)
    (s,) = calls["search"]
    assert rep.found_by == "capped_search" and rep.popmusic_start is None and rep.popmusic_nodes == 0
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n))
    assert rep.search_nodes == 7 + s["nodes"]


def test_popmusic_takes_the_default_budgets_when_none_are_given(monkeypatch):
    n = 13
    Y = _paths(11, n, T=12)
    calls = _greedy_finds_none(monkeypatch)
    sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y)
    (p,) = calls["popmusic"]
    assert p["node_limit"] == sm.cover.POPMUSIC_NODE_LIMIT and p["work_limit"] is None and p["largest"] is None


@pytest.mark.parametrize("kw, match", [
    (dict(popmusic_node_limit=-1), "popmusic_node_limit"), (dict(popmusic_node_limit=True), "popmusic_node_limit"),
    (dict(popmusic_work_limit=-1), "popmusic_work_limit"), (dict(popmusic_work_limit=1.5), "popmusic_work_limit")])
def test_the_start_refuses_a_budget_that_is_not_a_count(kw, match):
    n = 8
    Y = _paths(1, n)
    with pytest.raises(MlsynthConfigError, match=match):
        sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y, **kw)


def test_the_start_refuses_paths_of_another_arm():
    n = 8
    Y = _paths(1, n)
    with pytest.raises(MlsynthConfigError, match="paths"):
        sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y[:7])
    with pytest.raises(MlsynthDataError, match="paths"):
        sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), np.where(np.eye(n, Y.shape[1]) > 0, np.nan, Y))


def test_the_fallback_logs_its_search_and_popmusic_when_verbose(monkeypatch, caplog):
    n = 13
    Y = _paths(11, n, T=12)
    _greedy_finds_none(monkeypatch)
    with caplog.at_level(logging.INFO, logger=sm.logger.name):
        sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y, verbose=True)
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == sm.logger.name)
    assert "capped search" in text and "POPMUSIC over clusters of every size below the arm's" in text


def test_the_start_is_silent_by_default_and_logs_its_stages_when_verbose(caplog):
    n = 11
    Y = _paths(6, n, T=12)
    prepared = _prepared(Y, n)
    X = strata.cost_rows(Y, "ss_res")
    with caplog.at_level(logging.DEBUG, logger=sm.logger.name):
        sm.start(prepared, X, Y)
    assert not [r for r in caplog.records if r.name == sm.logger.name]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=sm.logger.name):
        sm.start(prepared, X, Y, verbose=True)
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == sm.logger.name)
    assert "side-means start" in text and "nearest sets" in text and "candidate groups" in text


@pytest.mark.parametrize("level", [logging.NOTSET, logging.WARNING])
def test_verbose_logs_its_stages_when_the_callers_logger_level_would_drop_them(caplog, level):
    # The caller set no level (NOTSET: the root's WARNING applies) or one above INFO; verbose still logs.
    n = 11
    Y = _paths(6, n, T=12)
    old = sm.logger.level
    sm.logger.setLevel(level)
    try:
        sm.start(_prepared(Y, n), strata.cost_rows(Y, "ss_res"), Y, verbose=True)
        assert sm.logger.level == logging.INFO
    finally:
        sm.logger.setLevel(old)
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == sm.logger.name)
    assert "side-means start" in text and "candidate groups" in text


def test_the_start_refuses_rows_of_another_arm():
    n = 8
    Y = _paths(1, n)
    with pytest.raises(MlsynthConfigError, match="rows"):
        sm.start(_prepared(Y, n), strata.cost_rows(Y[:7], "ss_res"), Y)


@pytest.mark.parametrize("objective, borders, spend, ok", [
    ("ss_res", False, False, True), ("weighted", False, False, True), ("r2", False, False, False),
    ("supergeo_total", False, False, False), ("ss_res", True, False, False), ("ss_res", False, True, False)])
def test_the_start_applies_where_a_split_costs_the_distance_of_its_halves_means(objective, borders, spend, ok):
    assert sm.applies(objective, np.eye(3, dtype=bool) if borders else None,
                      (np.ones(3), 0.1) if spend else None) is ok


# ---------------------------------------------------------------- the estimator past the limit

BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time")


def _fit(n, monkeypatch, objective="ss_res", **kw):
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q3) - 1)
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=24, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        return PANGEO(dict(df=df, **BASE, max_supergeo_size=Q3, compute_power=False, objective=objective,
                           **kw)).fit()


def test_past_the_limit_the_streamed_search_starts_from_the_side_means_start(monkeypatch):
    calls = []
    real = sm.start

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(sm, "start", counted)
    roots = []
    real_root = streamed.stream_root

    def counted_root(*a, **kw):
        roots.append(1)
        return real_root(*a, **kw)

    monkeypatch.setattr(streamed, "stream_root", counted_root)

    def no_affinity(*a, **kw):
        raise AssertionError("the root LP's affinity is formed only for the automatic strata")

    monkeypatch.setattr(strata, "affinity", no_affinity)
    res = _fit(12, monkeypatch)
    d = res.metadata["solver_diagnostics"]["A"]
    assert len(calls) == 1 and len(roots) == 1          # one root LP: the start's duals and the search's
    assert d["path"] == "streamed" and d["start_method"] == "side_means" and d["strata_method"] is None
    rep = res.start_designs["A"]
    assert isinstance(rep, SideMeansStartReport) and rep.design_found
    assert "A" not in res.automatic_strata
    assert res.metadata["start_designs"]["A"]["design_found"] is True
    assert res.metadata["start_designs"]["A"]["widened"] == rep.widened >= 0
    assert d["objective_value"] <= rep.cost + 1e-9                  # never worse than its start


def test_regression_past_the_limit_the_start_search_runs_once(monkeypatch):
    """The reproduction of the repeated stage, small. The side-means start is the start search's design
    (:func:`.cover.start_design` over its candidate groups). The streamed search then ran the start search again, over
    the survivors of that design's cutoff, before its proof: two start searches a fit, and on the 21 arms measured
    the second never gave the proof a design that saved it the search's own time. One runs, the start's, and the
    proof starts from its design."""
    searches, quick = [], []
    real, real_quick = cover.start_design, columns._search
    monkeypatch.setattr(cover, "start_design", lambda *a, **kw: searches.append(len(a[0])) or real(*a, **kw))
    monkeypatch.setattr(columns, "_search", lambda *a, **kw: quick.append(1) or real_quick(*a, **kw))
    res = _fit(12, monkeypatch)
    d = res.metadata["solver_diagnostics"]["A"]
    assert d["path"] == "streamed" and d["start_method"] == "side_means"
    assert len(searches) == 1 and quick == []
    assert d["search_start"] == "start_design" and d["search"] == "proved" and d["status"] == "optimal"
    assert d["objective_value"] <= res.start_designs["A"].cost + 1e-9


def _solve_calls(monkeypatch):
    """The keyword arguments of every streamed solve a fit runs."""
    seen = []
    real = streamed.solve_streamed

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(streamed, "solve_streamed", spy)
    return seen


@pytest.mark.parametrize("kw, method, searched", [
    (dict(), "side_means", True), (dict(objective="r2"), "automatic_strata", False),
    (dict(max_stratum_size=8), "automatic_strata", False)], ids=["side-means", "identity-fails", "strata-asked"])
def test_the_estimator_says_of_the_side_means_start_alone_that_it_was_searched(monkeypatch, kw, method, searched):
    """Only the side-means start is the start search's design: the automatic strata's design has been through no
    start search, so the streamed solve is told to run its own."""
    seen = _solve_calls(monkeypatch)
    res = _fit(12, monkeypatch, **kw)
    (call,) = seen
    assert res.metadata["solver_diagnostics"]["A"]["start_method"] == method
    assert call["start_searched"] is searched


def test_a_side_means_start_with_no_design_leaves_the_strata_start_unsearched(monkeypatch):
    def none(prepared, X, paths, unit_weights=None, **kw):
        return None, SideMeansStartReport(sets=0, coordinates=0, neighbours=sm.NEIGHBOURS, groups=0,
                                          design_found=False, cost=None, seconds=0.0)

    monkeypatch.setattr(sm, "start", none)
    seen = _solve_calls(monkeypatch)
    res = _fit(12, monkeypatch)
    (call,) = seen
    assert res.metadata["solver_diagnostics"]["A"]["start_method"] == "automatic_strata"
    assert call["start_searched"] is False


def test_the_estimator_hands_the_start_the_arms_paths_and_its_popmusic_budgets(monkeypatch):
    seen = []
    real = sm.start

    def spy(prepared, X, paths, unit_weights=None, **kw):
        seen.append(dict(n=prepared.scorer.n, paths=np.asarray(paths), kw=kw))
        return real(prepared, X, paths, unit_weights, **kw)

    monkeypatch.setattr(sm, "start", spy)
    _fit(12, monkeypatch, popmusic_node_limit=12_345, popmusic_work_limit=678_901)
    (c,) = seen
    assert c["paths"].shape[0] == c["n"] == 12 and c["paths"].shape[1] > 0
    assert c["kw"]["popmusic_node_limit"] == 12_345 and c["kw"]["popmusic_work_limit"] == 678_901


@pytest.mark.parametrize("objective", ["r2", "supergeo_total"])
def test_where_the_identity_fails_the_start_is_the_automatic_strata(monkeypatch, objective):
    def boom(*a, **kw):
        raise AssertionError("the side-means start runs only where a split costs its halves' mean distance")

    monkeypatch.setattr(sm, "start", boom)
    res = _fit(12, monkeypatch, objective=objective)
    d = res.metadata["solver_diagnostics"]["A"]
    assert d["path"] == "streamed" and d["start_method"] == "automatic_strata"
    assert d["strata_method"] == "lp_affinity" and res.automatic_strata["A"].method == "lp_affinity"
    assert not res.start_designs


def test_a_start_with_no_design_falls_back_to_the_automatic_strata(monkeypatch):
    def none(prepared, X, paths, unit_weights=None, **kw):
        return None, SideMeansStartReport(sets=0, coordinates=0, neighbours=sm.NEIGHBOURS, groups=0,
                                          design_found=False, cost=None, seconds=0.0)

    monkeypatch.setattr(sm, "start", none)
    res = _fit(12, monkeypatch)
    d = res.metadata["solver_diagnostics"]["A"]
    assert d["start_method"] == "automatic_strata" and res.automatic_strata["A"].method == "lp_affinity"
    assert not res.start_designs["A"].design_found


def test_a_max_stratum_size_keeps_the_strata_it_asks_for(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("max_stratum_size asks for automatic strata of that size")

    monkeypatch.setattr(sm, "start", boom)
    res = _fit(12, monkeypatch, max_stratum_size=8)
    d = res.metadata["solver_diagnostics"]["A"]
    assert d["path"] == "streamed" and d["start_method"] == "automatic_strata"
    assert max(res.automatic_strata["A"].sizes) <= 8 and not res.start_designs
