import itertools
import math
import time

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import capped_tree as ct
from benchmarks.studies.supergeo import covariate_paths as cp
from benchmarks.studies.supergeo.test_covariate_paths import _small


def _covers(n, mem):
    """Every exact cover of range(n) by the rows of ``mem``, as lists of rows."""
    sets = [frozenset(int(u) for u in r if u >= 0) for r in mem]
    out = []

    def rec(left, picked):
        if not left:
            out.append(list(picked))
            return
        u = min(left)
        for j, m in enumerate(sets):
            if u in m and m <= left:
                rec(left - m, picked + [j])
    rec(frozenset(range(n)), [])
    return out


def _case(seed=0, n=6, eps=0.1):
    S, W = _small(seed, n)
    t = cp.column_table(S, W)
    a = ct.column_arrays(t)
    covers = _covers(n, a["mem"])
    K = np.array([a["kpi"][c].sum() for c in covers])
    Wt = np.array([a["weather"][c].sum() for c in covers])
    cap = (1 + eps) * K.min() * (1 + 1e-12) + 1e-12
    return {"S": S, "W": W, "table": t, "n": n, "cap": cap, "covers": covers, "K": K, "Wt": Wt, **a}


def _best(c, cap=None, upper=math.inf):
    """The least weather among the covers within the cap and below ``upper``, None when there is none."""
    cap = c["cap"] if cap is None else cap
    ok = (c["K"] <= cap) & (c["Wt"] < upper)
    return float(c["Wt"][ok].min()) if ok.any() else None


def _duals(c, mu):
    pi, _ = ct.cover_duals(c["weather"] + mu * c["kpi"], c["mem"], c["n"])
    pi_k, slack = ct.cover_duals(c["kpi"], c["mem"], c["n"])
    return pi, pi_k, slack


def _search(c, mu=1.0, upper=math.inf, cap=None, **kw):
    pi, pi_k, slack = _duals(c, mu)
    return ct.search(c["mem"], c["weather"], c["kpi"], c["n"], c["cap"] if cap is None else cap, mu, upper,
                     pi, pi_k, slack, **kw)


def _is_cover(n, mem, design):
    got = sorted(int(u) for j in design for u in mem[j] if u >= 0)
    return got == list(range(n))


# ---- column_arrays and cover_duals

def test_column_arrays_keep_every_split_in_table_order():
    S, W = _small(0, 5)
    t = cp.column_table(S, W)
    a = ct.column_arrays(t)
    assert a["mem"].shape == (len(t["members"]), 4) and a["mem"].dtype == np.int64
    assert [sorted(int(u) for u in r if u >= 0) for r in a["mem"]] == [sorted(m) for m in t["members"]]
    np.testing.assert_array_equal(a["kpi"], t["kpi"])
    np.testing.assert_array_equal(a["weather"], t["weather"])
    np.testing.assert_array_equal(a["index"], np.arange(len(t["members"])))


def test_column_arrays_keep_only_the_groups_given():
    S, W = _small(0, 5)
    t = cp.column_table(S, W)
    a = ct.column_arrays(t, groups={(0, 1), (2, 3, 4)})
    assert {tuple(int(u) for u in r if u >= 0) for r in a["mem"]} == {(0, 1), (2, 3, 4)}
    assert len(a["index"]) == 4                       # one split of the pair, three of the triple
    np.testing.assert_array_equal(a["kpi"], np.asarray(t["kpi"])[a["index"]])


def test_cover_duals_bound_every_cover_from_below():
    c = _case()
    pi, slack = ct.cover_duals(c["kpi"], c["mem"], c["n"])
    groups = np.array([len(x) for x in c["covers"]])
    assert slack >= 0.0
    assert np.all(c["K"] >= pi.sum() - groups * slack - 1e-9 * abs(pi).sum())
    assert 0.0 < pi.sum() <= c["K"].min() * (1 + 1e-9)             # the LP is a relaxation of the covers


def test_slack_of_is_the_most_a_reduced_cost_falls_below_zero():
    c = _case()
    pi = np.zeros(c["n"])
    assert ct.slack_of(c["kpi"], c["mem"], pi) == 0.0             # costs are non-negative
    pi = np.full(c["n"], 1e6)
    s = ct.slack_of(c["kpi"], c["mem"], pi)
    rc = c["kpi"] - np.where(c["mem"] >= 0, pi[c["mem"]], 0.0).sum(1)
    assert s >= -rc.min() and s == pytest.approx(-rc.min(), rel=1e-9)


def test_cover_duals_refuse_markets_no_column_covers():
    c = _case()
    with pytest.raises(ValueError, match="cover"):
        ct.cover_duals(c["kpi"][:1], c["mem"][:1], c["n"])


# ---- search

def test_search_finds_and_proves_the_least_weather_under_the_cap():
    c = _case()
    r = _search(c)
    assert r["status"] == "proved"
    assert _is_cover(c["n"], c["mem"], r["design"])
    assert c["kpi"][r["design"]].sum() <= c["cap"]
    assert r["weather"] == pytest.approx(_best(c), rel=1e-12)
    assert r["lower"] <= _best(c) <= r["weather"]
    assert r["weather"] - r["lower"] <= 1e-9 * r["weather"]
    assert r["nodes"] >= len(r["design"]) and r["improvements"] >= 1


@pytest.mark.parametrize("mu", [0.0, 0.3, 1.0, 5.0, 100.0])
def test_search_is_exact_at_any_multiplier(mu):
    c = _case(seed=3, n=7, eps=0.05)
    r = _search(c, mu=mu)
    assert r["status"] == "proved" and r["weather"] == pytest.approx(_best(c), rel=1e-12)


def test_the_cap_binds_in_the_fixture():
    c = _case(seed=3, n=7, eps=0.05)
    assert _best(c) > c["Wt"].min() * (1 + 1e-9)


def test_search_from_the_optimum_returns_no_design_and_proves_it():
    c = _case()
    r = _search(c, upper=_best(c))
    assert r["status"] == "proved" and len(r["design"]) == 0
    assert r["weather"] == _best(c) and r["improvements"] == 0
    assert r["lower"] <= _best(c) and _best(c) - r["lower"] <= 1e-9 * _best(c)


def test_search_below_an_upper_between_two_designs_finds_only_the_better():
    c = _case(eps=1.0)
    ok = np.sort(c["Wt"][c["K"] <= c["cap"]])
    assert len(ok) >= 2 and ok[1] > ok[0]
    r = _search(c, upper=0.5 * (ok[0] + ok[1]))
    assert r["weather"] == pytest.approx(ok[0], rel=1e-12) and len(r["design"]) > 0


def test_search_with_no_cover_under_the_cap_proves_there_is_none():
    c = _case()
    r = _search(c, cap=0.5 * c["K"].min())
    assert r["status"] == "proved" and len(r["design"]) == 0 and r["weather"] == math.inf
    assert r["lower"] == math.inf


def test_search_at_a_cap_only_the_least_sales_cover_meets():
    c = _case()
    k = np.sort(c["K"])
    cap = 0.5 * (k[0] + k[1])
    r = _search(c, cap=cap)
    assert r["weather"] == pytest.approx(float(c["Wt"][np.argmin(c["K"])]), rel=1e-12)


def test_the_sales_cut_fires_and_changes_no_answer():
    c = _case(seed=3, n=7, eps=0.02)
    pi, pi_k, slack = _duals(c, 1.0)
    args = (c["mem"], c["weather"], c["kpi"], c["n"], c["cap"], 1.0, math.inf, pi)
    with_cut = ct.search(*args, pi_k, slack)
    none = np.zeros(c["n"])
    without = ct.search(*args, none, ct.slack_of(c["kpi"], c["mem"], none))
    assert with_cut["sales_cuts"] > without["sales_cuts"]      # zero multipliers still cut on the sales placed
    assert with_cut["weather"] == without["weather"]
    assert with_cut["nodes"] < without["nodes"]


def test_the_bound_cut_fires_from_a_known_upper():
    c = _case(seed=3, n=7, eps=0.05)
    r = _search(c, upper=_best(c) * (1 + 1e-6))
    cold = _search(c)
    assert r["bound_cuts"] > 0 and r["nodes"] < cold["nodes"]
    assert r["weather"] == pytest.approx(_best(c), rel=1e-12)


def test_search_stops_at_its_node_limit_with_a_valid_bound():
    c = _case(seed=3, n=7, eps=0.05)
    r = _search(c, node_limit=3)
    assert r["status"] == "node_limit" and r["nodes"] == 3
    assert r["lower"] == -math.inf
    full = _search(c)
    assert full["nodes"] > 3


def test_a_node_limit_of_zero_places_nothing():
    c = _case()
    r = _search(c, node_limit=0)
    assert r["status"] == "node_limit" and r["nodes"] == 0 and len(r["design"]) == 0


def test_search_stops_when_its_flag_is_set():
    c = _case()
    stop = np.ones(1, dtype=np.int8)
    r = _search(c, stop=stop)
    assert r["status"] == "stopped" and r["nodes"] == 0 and r["lower"] == -math.inf
    stop[0] = 0
    assert _search(c, stop=stop)["status"] == "proved"


def test_search_writes_its_counts_to_the_progress_array():
    c = _case()
    prog = np.zeros(ct.PROGRESS)
    r = _search(c, progress=prog)
    assert prog[ct.P_NODES] == r["nodes"] and prog[ct.P_UPPER] == r["weather"]


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_search_on_the_smallest_panels(n):
    c = _case(seed=1, n=n, eps=0.5)
    r = _search(c)
    assert r["status"] == "proved" and r["weather"] == pytest.approx(_best(c), rel=1e-12)


def test_search_with_no_columns_proves_there_is_no_cover():
    c = _case()
    r = ct.search(c["mem"][:0], c["weather"][:0], c["kpi"][:0], c["n"], c["cap"], 1.0, math.inf,
                  np.zeros(c["n"]), np.zeros(c["n"]), 0.0)
    assert r["status"] == "proved" and len(r["design"]) == 0 and r["weather"] == math.inf


def test_search_with_a_market_no_column_holds():
    c = _case()
    keep = np.flatnonzero((c["mem"] != 0).all(1))
    r = ct.search(c["mem"][keep], c["weather"][keep], c["kpi"][keep], c["n"], c["cap"], 1.0, math.inf,
                  np.zeros(c["n"]), np.zeros(c["n"]), 0.0)
    assert r["status"] == "proved" and len(r["design"]) == 0


def test_search_is_right_for_any_multipliers_given():
    c = _case(seed=5, n=7, eps=0.05)
    rng = np.random.default_rng(0)
    for _ in range(5):
        pi = rng.normal(size=c["n"]) * c["weather"].mean()
        pi_k = rng.normal(size=c["n"]) * c["kpi"].mean()
        r = ct.search(c["mem"], c["weather"], c["kpi"], c["n"], c["cap"], 0.7, math.inf, pi, pi_k,
                      ct.slack_of(c["kpi"], c["mem"], pi_k))
        assert r["status"] == "proved" and r["weather"] == pytest.approx(_best(c), rel=1e-12)


def test_search_holds_at_large_levels():
    c = _case(seed=2, n=6, eps=0.1)
    scale = 1e12
    pi, pi_k, slack = _duals(c, 1.0)
    r = ct.search(c["mem"], c["weather"] * scale, c["kpi"] * scale, c["n"], c["cap"] * scale, 1.0, math.inf,
                  pi * scale, pi_k * scale, slack * scale)
    ok = (c["K"] * scale <= c["cap"] * scale)
    assert r["lower"] <= (c["Wt"][ok] * scale).min() * (1 + 1e-12)
    assert r["weather"] == pytest.approx(float((c["Wt"][ok]).min()) * scale, rel=1e-9)


@pytest.mark.parametrize("bad", [
    {"mu": -1.0}, {"mu": math.nan}, {"mu": math.inf}, {"cap": math.nan}, {"cap": math.inf}, {"upper": math.nan},
    {"node_limit": -1}, {"slack_k": -1.0}, {"slack_k": math.nan}, {"n": 0}])
def test_search_refuses_bad_arguments(bad):
    c = _case()
    pi, pi_k, slack = _duals(c, 1.0)
    kw = {"n": c["n"], "cap": c["cap"], "mu": 1.0, "upper": math.inf, "slack_k": slack, "node_limit": 100}
    kw.update(bad)
    with pytest.raises(ValueError):
        ct.search(c["mem"], c["weather"], c["kpi"], kw["n"], kw["cap"], kw["mu"], kw["upper"], pi, pi_k,
                  kw["slack_k"], node_limit=kw["node_limit"])


def test_search_refuses_mismatched_shapes():
    c = _case()
    pi, pi_k, slack = _duals(c, 1.0)
    with pytest.raises(ValueError, match="columns"):
        ct.search(c["mem"], c["weather"][:-1], c["kpi"], c["n"], c["cap"], 1.0, math.inf, pi, pi_k, slack)
    with pytest.raises(ValueError, match="markets"):
        ct.search(c["mem"], c["weather"], c["kpi"], c["n"], c["cap"], 1.0, math.inf, pi[:-1], pi_k, slack)
    with pytest.raises(ValueError, match="markets"):
        ct.search(c["mem"], c["weather"], c["kpi"], c["n"] - 1, c["cap"], 1.0, math.inf, pi[:-1], pi_k[:-1], slack)
    with pytest.raises(ValueError, match="stop"):
        ct.search(c["mem"], c["weather"], c["kpi"], c["n"], c["cap"], 1.0, math.inf, pi, pi_k, slack,
                  stop=np.zeros(1))


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 7), eps=st.floats(0.0, 0.6),
       mu=st.floats(0.0, 20.0), frac=st.one_of(st.none(), st.floats(0.0, 1.0)),
       limit=st.one_of(st.none(), st.integers(0, 40)))
def test_search_agrees_with_enumeration(seed, n, eps, mu, frac, limit):
    c = _case(seed, n, eps)
    ok = np.sort(c["Wt"][c["K"] <= c["cap"]])
    upper = math.inf if frac is None else float(ok[0] + frac * (ok[-1] - ok[0]))
    r = _search(c, mu=mu, upper=upper, **({} if limit is None else {"node_limit": limit}))
    best = _best(c, upper=upper)
    if len(r["design"]):
        assert _is_cover(n, c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]
        assert c["weather"][r["design"]].sum() <= r["weather"] < upper
    else:
        assert r["weather"] == upper
    if r["status"] == "proved":
        assert r["weather"] == (upper if best is None else pytest.approx(best, rel=1e-12))
        assert r["lower"] <= (upper if best is None else best)
    else:
        assert r["status"] == "node_limit" and r["nodes"] == limit and r["lower"] == -math.inf
        assert best is None or r["weather"] >= best * (1 - 1e-12)


# ---- popmusic

def _start(c, worst=True):
    """A cover within the cap: the one of most weather among those of the most groups (or the sales-only one)."""
    ok = np.flatnonzero(c["K"] <= c["cap"])
    most = max(len(c["covers"][j]) for j in ok)
    ok = np.array([j for j in ok if len(c["covers"][j]) == most])
    j = ok[np.argmax(c["Wt"][ok])] if worst else int(np.argmin(c["K"]))
    return np.array(c["covers"][j])


def _pm(c, start, mu=1.0, **kw):
    pi, pi_k, slack = _duals(c, mu)
    paths = np.hstack([c["S"], c["W"]])
    return ct.popmusic(c["mem"], c["weather"], c["kpi"], c["n"], c["cap"], mu, start, paths, pi, pi_k, slack, **kw)


def test_popmusic_lowers_a_poor_design_and_stays_within_the_cap():
    c = _case(seed=4, n=8, eps=3.0)
    start = _start(c)
    r = _pm(c, start, alpha=4, delta=2)
    assert _is_cover(c["n"], c["mem"], r["design"])
    assert c["kpi"][r["design"]].sum() <= c["cap"]
    assert r["weather"] == pytest.approx(c["weather"][r["design"]].sum(), rel=1e-12)
    assert r["sales"] == pytest.approx(c["kpi"][r["design"]].sum(), rel=1e-12)
    assert _best(c) * (1 - 1e-12) <= r["weather"] < c["weather"][start].sum()
    assert r["improved"] >= 1 and r["moves"] >= r["improved"] and r["stopped"] is None


def test_popmusic_leaves_the_optimum_alone():
    c = _case(seed=4, n=8, eps=0.1)
    ok = np.flatnonzero(c["K"] <= c["cap"])
    start = np.array(c["covers"][ok[np.argmin(c["Wt"][ok])]])
    r = _pm(c, start, alpha=4, delta=2)
    assert sorted(r["design"]) == sorted(start) and r["improved"] == 0 and r["moves"] >= 1


def test_popmusic_never_searches_the_whole_arm():
    c = _case(seed=4, n=8, eps=0.1)
    start = _start(c)
    events = []
    r = _pm(c, start, alpha=8, delta=2, trace=events.append)
    assert r["moves"] == 0 and sorted(r["design"]) == sorted(start) and r["passes"] == 0
    r = _pm(c, start, alpha=4, delta=2, trace=events.append)
    moves = [e for e in events if e["event"] == "move"]
    assert moves and max(e["markets"] for e in moves) < c["n"]
    assert [e["dim"] for e in events if e["event"] == "pass"] == [4, 6]


def test_popmusic_traces_every_move_and_pass():
    c = _case(seed=4, n=8, eps=0.1)
    events = []
    r = _pm(c, _start(c), alpha=4, delta=2, trace=events.append)
    moves = [e for e in events if e["event"] == "move"]
    assert len(moves) == r["moves"] and sum(e["improved"] for e in moves) == r["improved"]
    assert [e["move"] for e in moves] == list(range(1, len(moves) + 1))
    for e in moves:
        assert {"dim", "markets", "columns", "nodes", "status", "weather", "sales_left", "seconds"} <= set(e)
    assert all(a["weather"] >= b["weather"] for a, b in zip(moves, moves[1:]))
    assert moves[-1]["weather"] == r["weather"]
    passes = [e for e in events if e["event"] == "pass"]
    assert len(passes) == r["passes"] and passes[-1]["weather"] == r["weather"]


def test_popmusic_skips_a_cluster_it_has_searched():
    c = _case(seed=4, n=8, eps=0.1)
    events = []
    r = _pm(c, _start(c), alpha=4, delta=2, trace=events.append)
    assert r["skipped"] == sum(e["skipped"] for e in events if e["event"] == "pass")
    assert r["skipped"] >= 1


def test_popmusic_is_reproducible_and_follows_its_seed():
    c = _case(seed=4, n=8, eps=0.1)
    a, b = _pm(c, _start(c), alpha=4, delta=2, seed=1), _pm(c, _start(c), alpha=4, delta=2, seed=1)
    assert list(a["design"]) == list(b["design"]) and a["moves"] == b["moves"]
    ea, eb = [], []
    _pm(c, _start(c), alpha=4, delta=2, seed=1, trace=ea.append)
    _pm(c, _start(c), alpha=4, delta=2, seed=2, trace=eb.append)
    first = lambda ev: [e["markets_list"] for e in ev if e["event"] == "move"]
    assert first(ea) != first(eb)


def test_popmusic_stops_between_moves_at_its_time_limit():
    c = _case(seed=4, n=8, eps=3.0)
    ticks = itertools.count()
    r = _pm(c, _start(c), alpha=4, delta=2, time_limit=2.5, clock=lambda: float(next(ticks)))
    assert r["stopped"] == "time_limit" and r["moves"] == 2
    assert _is_cover(c["n"], c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]


def test_popmusic_caps_each_cluster_search():
    c = _case(seed=4, n=8, eps=0.1)
    events = []
    _pm(c, _start(c), alpha=6, delta=2, sub_limit=1, trace=events.append)
    moves = [e for e in events if e["event"] == "move"]
    assert moves and all(e["nodes"] <= e["tries"] for e in moves)
    assert any(e["status"] == "node_limit" for e in moves)
    assert all(e["nodes"] <= 1 for e in events if e["event"] == "try")


@pytest.mark.parametrize("bad", [{"alpha": 1}, {"delta": 0}, {"sub_limit": -1}, {"time_limit": 0.0},
                                 {"time_limit": math.nan}, {"tries": 0}, {"tries": -1}, {"tries": 1.5},
                                 {"tries": True}])
def test_popmusic_refuses_bad_settings(bad):
    c = _case(seed=4, n=8, eps=0.1)
    with pytest.raises(ValueError):
        _pm(c, _start(c), **bad)


def test_popmusic_refuses_a_start_that_is_no_cover_or_over_the_cap():
    c = _case(seed=4, n=8, eps=0.1)
    start = _start(c)
    with pytest.raises(ValueError, match="cover"):
        _pm(c, start[:-1])
    with pytest.raises(ValueError, match="cover"):
        _pm(c, np.r_[start, start[:1]])
    over = np.array(c["covers"][int(np.argmax(c["K"]))])
    with pytest.raises(ValueError, match="cap"):
        _pm(c, over)
    with pytest.raises(ValueError, match="paths"):
        pi, pi_k, slack = _duals(c, 1.0)
        ct.popmusic(c["mem"], c["weather"], c["kpi"], c["n"], c["cap"], 1.0, start, np.zeros((3, 2)), pi, pi_k,
                    slack)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(5, 8), eps=st.floats(0.0, 0.5), mu=st.floats(0.0, 10.0),
       pick=st.integers(0, 10**6), alpha=st.integers(2, 9), delta=st.integers(1, 4), rs=st.integers(0, 5),
       sub=st.sampled_from([0, 1, 5, 2_000_000]), tries=st.integers(1, 4))
def test_popmusic_keeps_a_cover_within_the_cap_and_never_raises_weather(seed, n, eps, mu, pick, alpha, delta, rs,
                                                                         sub, tries):
    c = _case(seed, n, eps)
    ok = np.flatnonzero(c["K"] <= c["cap"])
    start = np.array(c["covers"][ok[pick % len(ok)]])
    events = []
    r = _pm(c, start, mu=mu, alpha=alpha, delta=delta, seed=rs, sub_limit=sub, tries=tries, trace=events.append)
    ran = [e for e in events if e["event"] == "try"]
    assert r["moves"] <= r["tries"] == len(ran) <= tries * r["moves"]
    assert r["nodes"] == sum(e["nodes"] for e in ran) <= sub * len(ran)
    for m in (e for e in events if e["event"] == "move"):
        mine = [e for e in ran if e["move"] == m["move"]]
        assert [e["try"] for e in mine] == list(range(m["tries"])) and m["nodes"] == sum(e["nodes"] for e in mine)
        assert all(e["status"] == "node_limit" and not e["improved"] for e in mine[:-1])
        assert m["tries"] == tries or mine[-1]["status"] == "proved" or mine[-1]["improved"]
    assert _is_cover(n, c["mem"], r["design"])
    assert c["kpi"][r["design"]].sum() <= c["cap"]
    assert _best(c) * (1 - 1e-12) <= c["weather"][r["design"]].sum() <= c["weather"][start].sum()
    if r["improved"] == 0:
        assert sorted(r["design"]) == sorted(start)
    else:
        assert c["weather"][r["design"]].sum() < c["weather"][start].sum()


# ---- the finder's tries

def _answers(calls, status, real=None):
    """A stand-in for ``ct.search`` that records each call. With ``real`` the tree runs and its status is
    replaced; without, no design comes back and 7 nodes are reported."""
    def search(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k, node_limit=None, stop=None):
        calls.append({"mem": mem.copy(), "cap": cap, "upper": upper, "pi": pi.copy(), "limit": node_limit,
                      "stop": stop})
        if real is not None:
            return {**real(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k), "status": status(len(calls))}
        return {"status": status(len(calls)), "design": np.zeros(0, dtype=np.int64), "weather": upper, "nodes": 7,
                "sales_cuts": 0, "bound_cuts": 0, "designs": 0}
    return search


@settings(max_examples=200, deadline=None)
@given(pi=st.lists(st.one_of(st.just(0.0), st.floats(-1e12, 1e12)), min_size=0, max_size=12),
       scale=st.floats(0.0, 1.0), seed=st.integers(0, 2**32 - 1))
def test_the_jitter_moves_each_multiplier_within_the_scale_of_their_level(pi, scale, seed):
    pi = np.array(pi, float)
    level = float(np.abs(pi).mean()) if pi.size and np.abs(pi).any() else 1.0
    out = ct._jitter(pi, np.random.default_rng(seed), scale)
    assert out.shape == pi.shape and out.dtype == float
    assert np.all(np.abs(out - pi) <= scale * level + 4 * np.finfo(float).eps * np.abs(pi))
    again = ct._jitter(pi, np.random.default_rng(seed), scale)
    assert np.array_equal(out, again)
    if scale == 0.0:
        assert np.array_equal(out, pi)


def test_the_jitter_moves_a_zero_multiplier_and_all_zero_multipliers():
    out = ct._jitter(np.array([0.0, 8.0, 0.0, -4.0]), np.random.default_rng(0), 1e-3)
    assert out[0] != 0.0 and out[2] != 0.0 and np.all(np.abs(out - [0.0, 8.0, 0.0, -4.0]) <= 3e-3)
    assert np.abs(out - [0.0, 8.0, 0.0, -4.0]).max() > 3e-5          # of the level's size, not of rounding's
    zero = ct._jitter(np.zeros(5), np.random.default_rng(0), 1e-3)
    assert np.all(zero != 0.0) and np.all(np.abs(zero) <= 1e-3) and len(set(zero)) == 5
    assert (zero > 0).any() and (zero < 0).any()


def test_the_jitter_takes_the_default_scale_and_follows_its_generator():
    pi = np.arange(1.0, 9.0)
    a, b = ct._jitter(pi, np.random.default_rng(1)), ct._jitter(pi, np.random.default_rng(2))
    assert not np.array_equal(a, b) and not np.array_equal(a, pi)
    assert np.array_equal(a, ct._jitter(pi, np.random.default_rng(1), ct.JITTER))
    assert np.abs(a - pi).max() <= ct.JITTER * 4.5 * (1 + 1e-9)
    assert np.abs(a - pi).max() > 0.01 * ct.JITTER * 4.5


def test_popmusic_tries_a_search_again_when_it_runs_out_of_nodes(monkeypatch):
    c = _case(seed=4, n=8, eps=0.1)
    pi, _, _ = _duals(c, 1.0)
    calls, events = [], []
    monkeypatch.setattr(ct, "search", _answers(calls, lambda k: "node_limit"))
    r = _pm(c, _start(c), alpha=4, delta=2, sub_limit=11, tries=3, seed=5, trace=events.append)
    moves = [e for e in events if e["event"] == "move"]
    assert r["moves"] == len(moves) >= 2 and len(calls) == r["tries"] == 3 * len(moves)
    assert r["nodes"] == 7 * len(calls) and r["improved"] == 0
    draws = np.random.default_rng(5).spawn(1)[0]
    for m, e in enumerate(moves):
        first, second, third = calls[3 * m:3 * m + 3]
        own = pi[e["markets_list"]]
        assert np.array_equal(first["pi"], own)                      # the first try is on the multipliers given
        assert np.array_equal(second["pi"], ct._jitter(own, draws))  # the later ones on the seed's draws, in order
        assert np.array_equal(third["pi"], ct._jitter(own, draws))
        assert not np.array_equal(second["pi"], own) and not np.array_equal(third["pi"], second["pi"])
        for other in (second, third):
            assert np.array_equal(other["mem"], first["mem"])
            assert (other["cap"], other["upper"], other["limit"]) == (first["cap"], first["upper"], 11)
        assert e["tries"] == 3 and e["nodes"] == 21 and e["status"] == "node_limit" and not e["improved"]
    tried = [e for e in events if e["event"] == "try"]
    assert [(e["move"], e["try"]) for e in tried] == [(m + 1, t) for m in range(len(moves)) for t in range(3)]
    for e in tried:
        assert {"nodes", "status", "improved", "weather", "sales_cuts", "bound_cuts", "designs", "seconds"} <= set(e)
        assert e["nodes"] == 7 and e["status"] == "node_limit" and e["improved"] is False


def test_popmusic_stops_trying_at_a_proof(monkeypatch):
    c = _case(seed=4, n=8, eps=0.1)
    calls, events = [], []
    monkeypatch.setattr(ct, "search", _answers(calls, lambda k: "proved"))
    r = _pm(c, _start(c), alpha=4, delta=2, tries=4, trace=events.append)
    assert r["moves"] >= 2 and len(calls) == r["tries"] == r["moves"]
    assert all(e["tries"] == 1 for e in events if e["event"] == "move")
    calls.clear()
    monkeypatch.setattr(ct, "search", _answers(calls, lambda k: "proved" if k % 3 == 0 else "node_limit"))
    r = _pm(c, _start(c), alpha=4, delta=2, tries=4)
    assert len(calls) == r["tries"] == 3 * r["moves"]


def test_popmusic_stops_trying_at_a_design(monkeypatch):
    c = _case(seed=4, n=8, eps=3.0)
    calls, events = [], []
    monkeypatch.setattr(ct, "search", _answers(calls, lambda k: "node_limit", real=ct.search))
    r = _pm(c, _start(c), alpha=4, delta=2, tries=3, trace=events.append)
    moves = [e for e in events if e["event"] == "move"]
    assert r["improved"] >= 1 and any(not e["improved"] for e in moves)
    assert all(e["tries"] == (1 if e["improved"] else 3) for e in moves)
    assert _is_cover(c["n"], c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]
    assert r["weather"] < c["weather"][_start(c)].sum()


def test_popmusic_takes_the_design_of_a_later_try(monkeypatch):
    c = _case(seed=4, n=8, eps=3.0)
    real, calls, events = ct.search, [], []

    def first_try_finds_nothing(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k, node_limit=None,
                                stop=None):
        calls.append(pi.copy())
        if len(calls) % 2:
            return {"status": "node_limit", "design": np.zeros(0, dtype=np.int64), "weather": upper, "nodes": 3,
                    "sales_cuts": 0, "bound_cuts": 0, "designs": 0}
        return real(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k)
    monkeypatch.setattr(ct, "search", first_try_finds_nothing)
    r = _pm(c, _start(c), alpha=4, delta=2, tries=2, trace=events.append)
    monkeypatch.setattr(ct, "search", real)
    plain = _pm(c, _start(c), alpha=4, delta=2, tries=1)
    assert r["improved"] >= 1 and r["tries"] == 2 * r["moves"]
    assert r["weather"] == pytest.approx(plain["weather"], rel=1e-12)
    assert _is_cover(c["n"], c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]
    took = [e for e in events if e["event"] == "try" and e["improved"]]
    assert took and all(e["try"] == 1 for e in took)


def test_the_tries_leave_the_clusters_as_one_try_draws_them(monkeypatch):
    c = _case(seed=4, n=8, eps=0.1)
    lists = {}
    for tries in (1, 4):
        events = []
        monkeypatch.setattr(ct, "search", _answers([], lambda k: "node_limit"))
        _pm(c, _start(c), alpha=4, delta=2, tries=tries, seed=3, trace=events.append)
        lists[tries] = [e["markets_list"] for e in events if e["event"] == "move"]
    assert lists[1] == lists[4] and len(lists[1]) >= 2


def test_one_try_within_its_nodes_is_the_finder_of_any_number_of_tries():
    c = _case(seed=4, n=8, eps=3.0)
    runs = []
    for tries in (1, 4):
        events = []
        r = _pm(c, _start(c), alpha=4, delta=2, tries=tries, trace=events.append)
        runs.append((list(r["design"]), r["moves"], r["tries"], r["nodes"],
                     [{k: v for k, v in e.items() if k != "seconds"} for e in events]))
    assert runs[0] == runs[1] and runs[0][1] == runs[0][2] >= 1


def test_popmusic_by_default_gives_each_cluster_four_tries_of_fifty_thousand_nodes(monkeypatch):
    c = _case(seed=4, n=8, eps=0.1)
    calls = []
    monkeypatch.setattr(ct, "search", _answers(calls, lambda k: "node_limit"))
    r = _pm(c, _start(c), alpha=4, delta=2)
    assert (ct.TRIES, ct.SUB_LIMIT) == (4, 50_000)
    assert r["tries"] == len(calls) == 4 * r["moves"] and {k["limit"] for k in calls} == {50_000}


def test_popmusic_that_runs_no_search_reports_no_tries():
    c = _case(seed=4, n=8, eps=0.1)
    r = _pm(c, _start(c), alpha=8, delta=2)
    assert (r["moves"], r["tries"], r["nodes"]) == (0, 0, 0)


# ---- solve

def test_solve_proves_the_budget_arm_on_a_small_panel():
    c = _case(seed=4, n=8, eps=0.1)
    events = []
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], trace=events.append, alpha=4, delta=2)
    assert r["status"] == "proved" and r["stopped"] is None
    assert r["weather"] == pytest.approx(_best(c), rel=1e-12)
    assert r["bound"] <= _best(c) * (1 + 1e-12) and r["gap"] <= 1e-9
    assert r["sales"] <= c["cap"]
    groups = sorted(sorted(g["members"]) for g in r["design"])
    assert sorted(u for g in groups for u in g) == list(range(c["n"]))
    assert cp.design_cost(c["W"] - c["W"].mean(1, keepdims=True), r["design"]) == pytest.approx(r["weather"])
    kinds = [e["event"] for e in events]
    assert kinds[0] == "root" and kinds[-1] == "proof" and "pass" in kinds
    assert {"root_seconds", "finder_seconds", "proof_seconds", "columns", "proof_nodes", "root_bound",
            "root_weather", "finder_weather", "mu"} <= set(r)
    assert r["root_bound"] <= r["bound"] and r["finder_weather"] <= r["root_weather"]


def test_solve_reports_the_finders_tries_and_nodes():
    c = _case(seed=4, n=8, eps=0.1)
    events = []
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], trace=events.append, alpha=4, delta=2, sub_limit=1, tries=2)
    tried = [e for e in events if e["event"] == "try" and not e.get("deep")]
    assert r["finder_tries"] == len(tried) > r["finder_moves"] >= 1
    assert r["finder_nodes"] == sum(e["nodes"] for e in tried) >= 1 and max(e["nodes"] for e in tried) <= 1
    assert max(e["try"] for e in tried) == 1
    assert r["status"] == "proved" and r["weather"] == pytest.approx(_best(c), rel=1e-12)


def test_solve_hands_the_finder_its_settings_and_the_defaults(monkeypatch):
    c = _case(seed=4, n=8, eps=0.1)
    real, seen = ct.popmusic, []

    def finder(*args, **kw):
        seen.append(kw)
        return real(*args, **kw)
    monkeypatch.setattr(ct, "popmusic", finder)
    ct.solve(c["S"], c["W"], c["table"], c["cap"], alpha=4, delta=2, sub_limit=9, tries=3, deep_limit=None)
    ct.solve(c["S"], c["W"], c["table"], c["cap"], alpha=4, delta=2, deep_limit=None)
    assert len(seen) == 2
    assert (seen[0]["sub_limit"], seen[0]["tries"]) == (9, 3)
    assert (seen[1]["sub_limit"], seen[1]["tries"]) == (ct.SUB_LIMIT, ct.TRIES)


def test_solve_with_no_time_for_the_finder_reports_no_tries():
    c = _case(seed=4, n=8, eps=0.1)
    ticks = itertools.count()
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=0.5, clock=lambda: float(next(ticks)))
    assert (r["finder_moves"], r["finder_tries"], r["finder_nodes"]) == (0, 0, 0) and r["status"] == "time_limit"


def test_solve_refuses_a_cap_no_cover_meets():
    c = _case(seed=4, n=8, eps=0.1)
    with pytest.raises(cp.OverCap):
        ct.solve(c["S"], c["W"], c["table"], 0.5 * c["K"].min())


def test_solve_out_of_time_after_the_finder_returns_its_design_and_the_root_bound():
    c = _case(seed=4, n=8, eps=0.1)
    ticks = itertools.count()
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=1.5, clock=lambda: float(next(ticks)))
    assert r["status"] == "time_limit" and r["stopped"] == "time_limit" and r["proof_nodes"] == 0
    assert r["bound"] == r["root_bound"] <= _best(c) * (1 + 1e-12) <= r["weather"] * (1 + 1e-12)
    assert r["sales"] <= c["cap"] and r["gap"] >= 0.0


def test_solve_within_a_generous_time_limit_is_the_unlimited_solve():
    c = _case(seed=4, n=8, eps=0.1)
    a = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=3600.0)
    b = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert a["status"] == b["status"] == "proved" and a["weather"] == b["weather"]


def test_solve_stops_its_proof_at_the_node_limit():
    c = _case(seed=3, n=8, eps=0.02)
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], node_limit=0, alpha=8)
    assert r["status"] == "node_limit" and r["stopped"] == "node_limit"
    assert r["bound"] == r["root_bound"] and r["weather"] >= _best(c) * (1 - 1e-12)


@pytest.mark.parametrize("bad", [{"time_limit": 0.0}, {"time_limit": -1.0}, {"node_limit": -1}, {"deep_limit": -1},
                                 {"deep_limit": 1.5}, {"deep_limit": True}, {"deep_limit": "many"}])
def test_solve_refuses_bad_limits(bad):
    c = _case(seed=4, n=6, eps=0.1)
    with pytest.raises(ValueError):
        ct.solve(c["S"], c["W"], c["table"], c["cap"], **bad)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 8), eps=st.floats(0.0, 0.5), alpha=st.integers(2, 8),
       sub=st.integers(0, 300), tries=st.integers(1, 3), deep=st.one_of(st.none(), st.integers(0, 3000)),
       limit=st.one_of(st.none(), st.integers(0, 40)))
def test_solve_agrees_with_enumeration(seed, n, eps, alpha, sub, tries, deep, limit):
    c = _case(seed, n, eps)
    kw = {} if limit is None else {"node_limit": limit}
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], alpha=alpha, delta=2, sub_limit=sub, tries=tries,
                 deep_limit=deep, **kw)
    best = _best(c)
    assert r["sales"] <= c["cap"] and r["bound"] <= best * (1 + 1e-12)
    assert sorted(u for g in r["design"] for u in g["members"]) == list(range(n))
    assert best * (1 - 1e-12) <= r["weather"] <= r["deep_weather"] <= r["finder_weather"] <= r["root_weather"]
    assert r["proof_nodes"] <= r["proof_nodes_all"] and r["proof_runs"] in (1, 2)
    assert (r["deep_limit"], r["deep_moves"] == 0 or deep is not None) == (deep, True)
    if limit is None:
        assert r["status"] == "proved" and r["weather"] == pytest.approx(best, rel=1e-12)
    else:
        assert r["status"] in ("proved", "node_limit")
        assert r["status"] == "proved" or r["bound"] == r["root_bound"]


def test_slack_of_no_columns_is_zero():
    assert ct.slack_of(np.zeros(0), np.zeros((0, 4), dtype=np.int64), np.zeros(3)) == 0.0


def test_solve_takes_the_proof_trees_design_when_the_finder_runs_no_pass():
    c = _case(seed=10, n=8, eps=0.5)
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])          # 8 markets are under one cluster of 16
    assert r["finder_moves"] == 0 and r["proof_improved"] > 0 and r["status"] == "proved"
    assert r["root_weather"] > r["weather"] == pytest.approx(_best(c), rel=1e-12)
    assert r["sales"] <= c["cap"]
    assert cp.design_cost(c["W"] - c["W"].mean(1, keepdims=True), r["design"]) == pytest.approx(r["weather"])


@pytest.mark.parametrize("deep", [None, 50])
def test_solve_stops_its_proof_tree_at_the_time_limit(monkeypatch, deep):
    c = _case(seed=4, n=8, eps=0.1)
    seen = {}

    def waits(*args, stop=None, **kw):
        t0 = time.perf_counter()
        while stop[0] == 0 and time.perf_counter() - t0 < 5.0:
            time.sleep(0.01)
        seen["stopped"] = bool(stop[0])
        return {"status": "stopped" if stop[0] else "proved", "design": np.zeros(0, dtype=np.int64),
                "weather": math.inf, "lower": -math.inf, "nodes": 0, "improvements": 0}
    monkeypatch.setattr(ct, "search", waits)
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=0.2, clock=lambda: 0.0, deep_limit=deep)
    assert seen["stopped"] and r["status"] == "time_limit" and r["stopped"] == "time_limit"
    assert r["bound"] == r["root_bound"] and r["proof_seconds"] < 4.0 and r["proof_runs"] == 1


def test_a_design_with_a_group_outside_the_rows_has_no_positions():
    c = _case(seed=4, n=6, eps=0.1)
    row = ct._rows_of(c["table"], c["index"])
    inside = [{k: list(c["table"][k][j]) for k in ("members", "side_a", "side_b")} for j in (0, 1)]
    assert list(ct._positions(row, inside)) == [0, 1]
    assert ct._positions(row, inside + [{"members": [0, 99], "side_a": [0], "side_b": [99]}]) is None


# ---- the finder's flag
def test_popmusic_stops_before_its_first_cluster_at_a_raised_flag():
    c = _case(seed=4, n=8, eps=3.0)
    start = _start(c)
    r = _pm(c, start, alpha=4, delta=2, stop=np.ones(1, dtype=np.int8))
    assert (r["stopped"], r["moves"], r["passes"]) == ("stopped", 0, 0) and list(r["design"]) == list(start)


def test_popmusic_stops_between_clusters_when_its_flag_is_raised():
    c = _case(seed=4, n=8, eps=3.0)
    flag = np.zeros(1, dtype=np.int8)

    def raises(e):
        if e["event"] == "move" and e["move"] == 2:
            flag[0] = 1
    r = _pm(c, _start(c), alpha=4, delta=2, stop=flag, trace=raises)
    assert (r["stopped"], r["moves"]) == ("stopped", 2)
    assert _is_cover(c["n"], c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]


def test_popmusic_with_a_lowered_flag_is_the_finder_without_one():
    c = _case(seed=4, n=8, eps=3.0)
    a = _pm(c, _start(c), alpha=4, delta=2, stop=np.zeros(1, dtype=np.int8))
    b = _pm(c, _start(c), alpha=4, delta=2)
    assert a["stopped"] is None and list(a["design"]) == list(b["design"]) and a["moves"] == b["moves"] > 0


def test_popmusic_out_of_time_says_so_whatever_its_flag():
    c = _case(seed=4, n=8, eps=3.0)
    ticks = itertools.count()
    r = _pm(c, _start(c), alpha=4, delta=2, time_limit=2.5, clock=lambda: float(next(ticks)),
            stop=np.zeros(1, dtype=np.int8))
    assert r["stopped"] == "time_limit" and r["moves"] == 2


def _flagged(calls, flag, at, real, relabel=None):
    """A stand-in for ``ct.search`` that raises ``flag`` before call ``at`` (counted from 1) and runs the tree
    with the flag it was handed; ``relabel(k, result)`` may replace call k's result."""
    def search(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k, node_limit=None, stop=None):
        calls.append(stop)
        if len(calls) == at:
            flag[0] = 1
        res = real(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k, node_limit=node_limit, stop=stop)
        return res if relabel is None else relabel(len(calls), res)
    return search


def test_popmusic_hands_its_flag_to_every_cluster_search(monkeypatch):
    c = _case(seed=4, n=8, eps=3.0)
    flag, calls = np.zeros(1, dtype=np.int8), []
    monkeypatch.setattr(ct, "search", _flagged(calls, flag, 0, ct.search))
    r = _pm(c, _start(c), alpha=4, delta=2, stop=flag)
    assert r["tries"] == len(calls) > 0 and all(got is flag for got in calls)
    calls.clear()
    _pm(c, _start(c), alpha=4, delta=2)
    assert len(calls) > 0 and all(got is None for got in calls)


def test_a_search_stopped_in_flight_ends_the_finder_without_another_try_or_cluster(monkeypatch):
    c = _case(seed=4, n=8, eps=3.0)
    flag, calls, events = np.zeros(1, dtype=np.int8), [], []
    monkeypatch.setattr(ct, "search", _flagged(calls, flag, 2, ct.search))
    r = _pm(c, _start(c), alpha=4, delta=2, tries=3, sub_limit=1, stop=flag, trace=events.append)
    ran = [e for e in events if e["event"] == "try"]
    assert len(calls) == 2 and [e["status"] for e in ran][-1] == "stopped" and ran[-1]["nodes"] == 0
    last = [e for e in events if e["event"] == "move"][-1]
    assert (last["status"], last["tries"], last["improved"]) == ("stopped", ran[-1]["try"] + 1, False)
    assert r["stopped"] == "stopped" and r["tries"] == 2 and r["passes"] == 0
    assert _is_cover(c["n"], c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]


def test_a_cover_from_a_stopped_search_is_kept(monkeypatch):
    c = _case(seed=4, n=8, eps=3.0)
    start, calls, took = _start(c), [], []

    def relabel(k, res):
        if len(res["design"]) and not took:
            took.append(k)
            return {**res, "status": "stopped"}
        return res
    monkeypatch.setattr(ct, "search", _flagged(calls, np.zeros(1, dtype=np.int8), 0, ct.search, relabel))
    r = _pm(c, start, alpha=4, delta=2, stop=np.zeros(1, dtype=np.int8))
    assert took == [len(calls)] and (r["stopped"], r["improved"]) == ("stopped", 1)
    assert _is_cover(c["n"], c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]
    assert r["weather"] < c["weather"][start].sum()


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(5, 8), eps=st.floats(0.0, 0.5), pick=st.integers(0, 10**6),
       alpha=st.integers(2, 9), delta=st.integers(1, 4), rs=st.integers(0, 5),
       sub=st.sampled_from([0, 1, 5, 2_000_000]), tries=st.integers(1, 4), at=st.integers(1, 12))
def test_a_flag_raised_before_any_search_lets_no_later_search_place_a_node(seed, n, eps, pick, alpha, delta, rs,
                                                                           sub, tries, at):
    c = _case(seed, n, eps)
    ok = np.flatnonzero(c["K"] <= c["cap"])
    start = np.array(c["covers"][ok[pick % len(ok)]])
    kw = {"alpha": alpha, "delta": delta, "seed": rs, "sub_limit": sub, "tries": tries}
    plain = _pm(c, start, **kw)
    flag, calls, events, real = np.zeros(1, dtype=np.int8), [], [], ct.search
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ct, "search", _flagged(calls, flag, at, real))
        r = _pm(c, start, stop=flag, trace=events.append, **kw)
    ran = [e for e in events if e["event"] == "try"]
    assert len(calls) == r["tries"] == len(ran)
    if at > plain["tries"]:
        assert (r["stopped"], r["tries"], r["moves"]) == (None, plain["tries"], plain["moves"])
        assert list(r["design"]) == list(plain["design"])
    else:
        hit = ran[at - 1]
        assert ran[-1]["move"] == hit["move"] and all(e["nodes"] == 0 for e in ran[at - 1:])
        if hit["status"] == "stopped":
            assert r["stopped"] == "stopped" and len(ran) == at
        else:                                  # the search ended by itself before it read the flag
            assert r["stopped"] == ("stopped" if hit["move"] < plain["moves"] else None)
    assert _is_cover(n, c["mem"], r["design"]) and c["kpi"][r["design"]].sum() <= c["cap"]
    assert plain["weather"] * (1 - 1e-12) <= r["weather"] <= c["weather"][start].sum() * (1 + 1e-12)


# ---- the proof beside the deep pass
def _ranked(mem, weather, kpi, n, cap):
    """The covers within the cap as rows of ``mem``, least weather first."""
    ok = [np.array(cv, dtype=np.int64) for cv in _covers(n, mem) if ct._sums(kpi, cv)[2] <= cap]
    return sorted(ok, key=lambda cv: ct._sums(weather, cv)[1])


def _until(flag, seconds=5.0):
    """Waits for ``flag`` to be raised; whether it was."""
    t0 = time.perf_counter()
    while flag[0] == 0 and time.perf_counter() - t0 < seconds:
        time.sleep(0.002)
    return bool(flag[0])


def _stages(monkeypatch, deep, proofs, start=-1):
    """Stand-ins for the stages of ``ct.solve``. The short finder returns the cover of rank ``start`` (by weather
    among those within the cap, -1 the worst). ``deep(kw)`` gives the deep pass's (rank or None, stopped);
    ``proofs[i](stop)`` gives proof run i's (status, rank or None, nodes). Returns what the stages were handed."""
    log = {"finder": [], "uppers": [], "proofs": []}

    def finder(mem, weather, kpi, n, cap, mu, design, paths, pi, pi_k, slack_k, **kw):
        log["finder"].append(kw)
        if len(log["finder"]) == 1:
            log["ranked"], log["weather"] = _ranked(mem, weather, kpi, n, cap), weather
            took, improved, stopped = log["ranked"][start], 1, None
        else:
            rank, stopped = deep(kw)
            took, improved = (design, 0) if rank is None else (log["ranked"][rank], 1)
        return {"design": np.asarray(took, dtype=np.int64), "weather": ct._sums(weather, took)[1],
                "sales": ct._sums(kpi, took)[1], "moves": 3, "tries": 4, "nodes": 11, "improved": improved,
                "passes": 1, "skipped": 0, "stopped": stopped}

    def search(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k, node_limit=None, stop=None, progress=None):
        log["uppers"].append(upper)
        log["proofs"].append({"node_limit": node_limit, "progress": progress, "stop": stop})
        status, rank, nodes = proofs[len(log["uppers"]) - 1](stop)
        took = np.zeros(0, dtype=np.int64) if rank is None else log["ranked"][rank]
        return {"status": status, "design": took, "weather": upper if rank is None else ct._sums(weather, took)[1],
                "lower": ct._sums(weather, log["ranked"][0])[0] if status == "proved" else -math.inf,
                "nodes": nodes, "improvements": 0 if rank is None else 1, "sales_cuts": 0, "bound_cuts": 0,
                "designs": 0}
    monkeypatch.setattr(ct, "popmusic", finder)
    monkeypatch.setattr(ct, "search", search)
    return log


def _upper(log, rank):
    return ct._sums(log["weather"], log["ranked"][rank])[2]


def _value(log, rank):
    return ct._sums(log["weather"], log["ranked"][rank])[1]


def _wide():
    return _case(seed=3, n=8, eps=0.5)                    # 59 covers within the cap


def test_solve_by_default_runs_a_deep_pass_of_one_try_of_two_million_nodes(monkeypatch):
    c = _wide()
    log = _stages(monkeypatch, lambda kw: (None, None), [lambda stop: ("proved", 0, 5)])
    ct.solve(c["S"], c["W"], c["table"], c["cap"], alpha=5, delta=3, seed=7, sub_limit=9, tries=3)
    short, deep = log["finder"]
    assert ct.DEEP_LIMIT == 2_000_000
    assert (deep["sub_limit"], deep["tries"]) == (2_000_000, 1) and (short["sub_limit"], short["tries"]) == (9, 3)
    assert all((kw["alpha"], kw["delta"], kw["seed"]) == (5, 3, 7) for kw in log["finder"])
    assert short.get("stop") is None and deep["stop"] is not None


def test_solve_hands_the_deep_pass_its_limit_and_the_finders_design(monkeypatch):
    c = _wide()
    log = _stages(monkeypatch, lambda kw: (None, None), [lambda stop: ("proved", 0, 5)], start=4)
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], deep_limit=123)
    assert log["finder"][1]["sub_limit"] == 123 and r["deep_limit"] == 123
    assert log["uppers"] == [_upper(log, 4)]


def test_solve_without_a_deep_limit_runs_no_deep_pass(monkeypatch):
    c = _wide()
    log = _stages(monkeypatch, lambda kw: (0, None), [lambda stop: ("proved", 0, 5)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], deep_limit=None)
    assert len(log["finder"]) == 1 and len(log["uppers"]) == 1 and r["status"] == "proved"
    assert (r["deep_limit"], r["deep_moves"], r["deep_nodes"], r["deep_improved"], r["deep_stopped"],
            r["deep_seconds"]) == (None, 0, 0, 0, None, 0.0)
    assert r["deep_weather"] == r["finder_weather"] and (r["proof_runs"], r["proof_nodes_all"]) == (1, 5)


def test_a_proof_that_ends_proved_stops_the_deep_pass(monkeypatch):
    c = _wide()
    seen = {}

    def deep(kw):
        seen["told"] = _until(kw["stop"])
        return None, "stopped"
    log = _stages(monkeypatch, deep, [lambda stop: ("proved", 0, 5)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert seen["told"] and r["status"] == "proved" and r["deep_stopped"] == "stopped"
    assert r["weather"] == _value(log, 0) and (r["proof_runs"], r["proof_nodes"], r["proof_nodes_all"]) == (1, 5, 5)
    assert (r["deep_moves"], r["deep_nodes"], r["deep_improved"]) == (3, 11, 0) and r["deep_seconds"] >= 0.0


def test_a_proof_that_runs_out_of_nodes_leaves_the_deep_pass_running(monkeypatch):
    c = _wide()
    seen = {}

    def deep(kw):
        seen["told"] = _until(kw["stop"], 0.3)
        return None, None
    _stages(monkeypatch, deep, [lambda stop: ("node_limit", None, 5)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert not seen["told"] and r["status"] == "node_limit" and r["proof_runs"] == 1


def test_a_better_design_from_the_deep_pass_restarts_the_proof_from_it(monkeypatch):
    c = _wide()
    seen = {}

    def first(stop):
        seen["stopped"] = _until(stop)
        return "stopped", None, 8
    log = _stages(monkeypatch, lambda kw: (1, None), [first, lambda stop: ("proved", 0, 5)])
    events = []
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], trace=events.append)
    assert seen["stopped"] and log["uppers"] == [_upper(log, -1), _upper(log, 1)]
    assert r["status"] == "proved" and r["weather"] == _value(log, 0) and r["deep_weather"] == _value(log, 1)
    assert (r["proof_runs"], r["proof_nodes"], r["proof_nodes_all"], r["deep_improved"]) == (2, 5, 13, 1)
    runs = [e for e in events if e["event"] == "proof"]
    assert [e["run"] for e in runs] == [1, 2] and [e["status"] for e in runs] == ["stopped", "proved"]
    assert runs[0]["weather"] == _value(log, 1) and runs[1]["weather"] == _value(log, 0)
    assert runs[0]["bound"] == r["root_bound"] and runs[1]["bound"] == r["bound"]


def test_the_restart_takes_the_stopped_proofs_design_when_it_is_the_better(monkeypatch):
    c = _wide()
    log = _stages(monkeypatch, lambda kw: (2, None),
                  [lambda stop: ("stopped" if _until(stop) else "proved", 1, 8), lambda stop: ("proved", None, 5)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert log["uppers"][1] == _upper(log, 1) and r["weather"] == _value(log, 1) and r["status"] == "proved"
    assert r["deep_weather"] == _value(log, 2) and r["proof_runs"] == 2


def test_the_restart_takes_the_deep_design_when_it_is_the_better(monkeypatch):
    c = _wide()
    log = _stages(monkeypatch, lambda kw: (1, None),
                  [lambda stop: ("stopped" if _until(stop) else "proved", 2, 8), lambda stop: ("proved", None, 5)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert log["uppers"][1] == _upper(log, 1) and r["weather"] == _value(log, 1) and r["status"] == "proved"


def test_a_proof_out_of_nodes_runs_again_from_a_better_deep_design(monkeypatch):
    c = _wide()
    log = _stages(monkeypatch, lambda kw: (1, None),
                  [lambda stop: ("node_limit", None, 8), lambda stop: ("node_limit", None, 6)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert log["uppers"][1] == _upper(log, 1) and r["status"] == "node_limit" and r["weather"] == _value(log, 1)
    assert (r["proof_runs"], r["proof_nodes"], r["proof_nodes_all"]) == (2, 6, 14) and r["bound"] == r["root_bound"]


def test_a_deep_pass_that_finds_nothing_leaves_the_proof_to_finish(monkeypatch):
    c = _wide()
    seen = {}

    def first(stop):
        seen["stopped"] = _until(stop, 0.3)
        return "proved", 0, 9
    log = _stages(monkeypatch, lambda kw: (None, None), [first])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert not seen["stopped"] and len(log["uppers"]) == 1 and r["proof_runs"] == 1
    assert r["status"] == "proved" and r["weather"] == _value(log, 0)


def test_a_proved_proof_is_not_run_again_for_a_deep_design(monkeypatch):
    c = _wide()
    told = {}

    def deep(kw):
        told["told"] = _until(kw["stop"])
        return 1, "stopped"
    log = _stages(monkeypatch, deep, [lambda stop: ("proved", 0, 9)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert told["told"] and len(log["uppers"]) == 1 and r["proof_runs"] == 1
    assert r["status"] == "proved" and r["weather"] == _value(log, 0) and r["deep_improved"] == 1


def test_no_second_proof_starts_past_the_time_limit(monkeypatch):
    c = _wide()
    now = [0.0]

    def deep(kw):
        now[0] = 100.0
        return 1, "time_limit"
    log = _stages(monkeypatch, deep, [lambda stop: ("stopped" if _until(stop) else "proved", None, 8)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=50.0, clock=lambda: now[0])
    assert len(log["uppers"]) == 1 and r["status"] == "time_limit" and r["stopped"] == "time_limit"
    assert log["finder"][1]["time_limit"] == 50.0 and log["finder"][1]["clock"]() == 100.0
    assert r["weather"] == _value(log, 1) and r["bound"] == r["root_bound"]
    assert (r["proof_runs"], r["proof_nodes"], r["proof_nodes_all"]) == (1, 0, 8)


def test_the_second_proof_is_stopped_at_the_time_limit(monkeypatch):
    c = _wide()
    seen = []

    def waits(stop):
        seen.append(_until(stop))
        return "stopped", None, 4
    log = _stages(monkeypatch, lambda kw: (1, None), [waits, waits])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=0.3, clock=lambda: 0.0)
    assert seen == [True, True] and len(log["uppers"]) == 2
    assert r["status"] == "time_limit" and r["weather"] == _value(log, 1) and r["proof_seconds"] < 4.0


def test_the_time_limit_stops_the_deep_pass_where_it_stands(monkeypatch):
    c = _wide()
    seen, events = {}, []

    def deep(kw):
        seen["told"] = _until(kw["stop"])
        time.sleep(0.05)                       # the stopped proof has returned by now
        seen["still"] = bool(kw["stop"][0])
        return None, "stopped"
    _stages(monkeypatch, deep, [lambda stop: ("stopped" if _until(stop) else "proved", None, 8)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=0.3, clock=lambda: 0.0, trace=events.append)
    assert seen == {"told": True, "still": True} and r["proof_seconds"] < 4.0
    assert (r["status"], r["deep_stopped"]) == ("time_limit", "time_limit")
    assert [e["stopped"] for e in events if e["event"] == "deep"] == ["time_limit"]


def test_a_deep_pass_the_proof_stopped_says_so_under_a_time_limit(monkeypatch):
    c = _wide()

    def deep(kw):
        _until(kw["stop"])
        return None, "stopped"
    _stages(monkeypatch, deep, [lambda stop: ("proved", 0, 5)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=50.0, clock=lambda: 0.0)
    assert (r["status"], r["deep_stopped"]) == ("proved", "stopped")


def test_a_deep_pass_that_ends_by_itself_keeps_its_own_word_past_the_time_limit(monkeypatch):
    c = _wide()

    def deep(kw):
        _until(kw["stop"])
        return None, None
    _stages(monkeypatch, deep, [lambda stop: ("stopped" if _until(stop) else "proved", None, 8)])
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], time_limit=0.3, clock=lambda: 0.0)
    assert (r["status"], r["deep_stopped"]) == ("time_limit", None)


def test_each_proof_run_gets_the_node_limit_the_progress_array_and_its_own_flag(monkeypatch):
    c = _wide()
    prog = np.zeros(8)
    log = _stages(monkeypatch, lambda kw: (1, None),
                  [lambda stop: ("stopped" if _until(stop) else "proved", None, 8), lambda stop: ("proved", 0, 5)])
    ct.solve(c["S"], c["W"], c["table"], c["cap"], node_limit=77, progress=prog)
    assert [p["node_limit"] for p in log["proofs"]] == [77, 77]
    assert all(p["progress"] is prog for p in log["proofs"])
    assert log["proofs"][0]["stop"] is not log["proofs"][1]["stop"] and log["proofs"][1]["stop"][0] == 0


def test_an_error_in_the_proof_is_raised_and_ends_the_deep_pass(monkeypatch):
    c = _wide()
    told = {}

    def deep(kw):
        told["told"] = _until(kw["stop"])
        return None, "stopped"

    def fails(stop):
        raise RuntimeError("the tree failed")
    _stages(monkeypatch, deep, [fails])
    with pytest.raises(RuntimeError, match="the tree failed"):
        ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert told["told"]


def test_an_error_in_the_deep_pass_is_raised_and_stops_the_proof(monkeypatch):
    c = _wide()
    seen = {}

    def deep(kw):
        raise RuntimeError("the pass failed")

    def first(stop):
        seen["stopped"] = _until(stop)
        return "stopped", None, 8
    _stages(monkeypatch, deep, [first])
    with pytest.raises(RuntimeError, match="the pass failed"):
        ct.solve(c["S"], c["W"], c["table"], c["cap"])
    assert seen["stopped"]


def test_the_deep_pass_marks_its_events_and_reports_itself():
    c = _case(seed=4, n=8, eps=3.0)
    events = []
    r = ct.solve(c["S"], c["W"], c["table"], c["cap"], alpha=4, delta=2, node_limit=0, trace=events.append)
    deep = [e for e in events if e.get("deep")]
    assert r["deep_stopped"] is None and r["deep_moves"] >= 1 and r["finder_moves"] >= 1
    assert sum(e["event"] == "move" for e in deep) == r["deep_moves"]
    assert sum(e["event"] == "move" for e in events if not e.get("deep")) == r["finder_moves"]
    assert sum(e["nodes"] for e in deep if e["event"] == "try") == r["deep_nodes"]
    ends = [e for e in events if e["event"] == "deep"]
    assert len(ends) == 1 and ends[0]["deep"] is True
    assert (ends[0]["moves"], ends[0]["nodes"], ends[0]["improved"], ends[0]["stopped"], ends[0]["weather"]) == (
        r["deep_moves"], r["deep_nodes"], r["deep_improved"], None, r["deep_weather"])
    assert ends[0]["seconds"] == r["deep_seconds"] > 0.0
    kinds = [e["event"] for e in events]
    assert kinds.index("deep") < kinds.index("proof") and kinds[-1] == "proof"
    assert r["status"] == "node_limit" and r["weather"] == pytest.approx(_best(c), rel=1e-12)


def test_solve_with_and_without_the_deep_pass_proves_the_same_design():
    c = _case(seed=4, n=8, eps=3.0)
    a = ct.solve(c["S"], c["W"], c["table"], c["cap"], alpha=4, delta=2, sub_limit=1, tries=1)
    b = ct.solve(c["S"], c["W"], c["table"], c["cap"], alpha=4, delta=2, sub_limit=1, tries=1, deep_limit=None)
    assert a["status"] == b["status"] == "proved" and a["weather"] == b["weather"] == pytest.approx(_best(c))
    assert a["seconds"] == pytest.approx(a["root_seconds"] + a["finder_seconds"] + a["proof_seconds"])
    assert a["deep_seconds"] <= a["proof_seconds"]


def test_a_bad_deep_limit_is_refused_before_any_stage_runs():
    c = _case(seed=4, n=8, eps=0.1)
    ticks = itertools.count()
    with pytest.raises(ValueError, match="deep_limit"):
        ct.solve(c["S"], c["W"], c["table"], c["cap"], deep_limit=-1, time_limit=0.5, clock=lambda: float(next(ticks)))
    assert next(ticks) == 0
