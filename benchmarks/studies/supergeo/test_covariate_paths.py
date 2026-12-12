import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import covariate_paths as cp


def test_panel_shapes_and_communities():
    XD, XH, z = cp.panel(0)
    assert XD.shape == (cp.N, cp.TD, 3) and XH.shape == (cp.N, cp.TH, 3)
    assert np.all(np.isfinite(XD)) and np.all(np.isfinite(XH))
    assert np.bincount(z).tolist() == [cp.N // cp.K] * cp.K


def test_weight_zero_leaves_sales_alone():
    XD, XH, _ = cp.panel(1)
    CD, CH = cp.prepare(XD, XH, 0.0)
    assert np.allclose(CD[:, :, 1:], 0) and np.allclose(CH[:, :, 1:], 0)
    assert np.allclose(CD[:, :, 0], XD[:, :, 0] - XD[:, :, 0].mean(axis=1, keepdims=True))


def test_prepare_refuses_a_negative_weight_and_a_constant_series():
    XD, XH, _ = cp.panel(2)
    with pytest.raises(ValueError, match="nonnegative"):
        cp.prepare(XD, XH, -0.1)
    XD[:, :, 2] = 7.0
    with pytest.raises(ValueError, match="constant"):
        cp.prepare(XD, XH, 1.0)


def test_same_community_counts_groups_inside_one_community():
    z = np.array([0, 0, 1, 1])
    assert cp.same_community([{"members": [0, 1]}, {"members": [2, 3]}], z) == 1.0
    assert cp.same_community([{"members": [0, 2]}, {"members": [1, 3]}], z) == 0.0
    with pytest.raises(ValueError, match="no groups"):
        cp.same_community([], z)


def test_identical_halves_cost_nothing():
    XD, XH, _ = cp.panel(3)
    CD, _ = cp.prepare(XD, XH, 1.0)
    Y = cp.stack(CD)
    Y[1] = Y[0] + 5.0  # a level shift is removed
    assert cp.gap_cost(Y, [0], [1]) == pytest.approx(0.0, abs=1e-9)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.0, 4.0), st.permutations(range(8)), st.integers(1, 2), st.integers(1, 2))
def test_stacked_cost_is_the_weighted_sum_over_series(seed, w, perm, a, b):
    rng = np.random.default_rng(seed)
    XD = rng.normal(size=(8, 12, 3)) + rng.normal(0, 10, size=(8, 1, 3))
    XH = rng.normal(size=(8, 6, 3))
    CD, _ = cp.prepare(XD, XH, w)
    side_a, side_b = list(perm[:a]), list(perm[a:a + b])
    whole, parts = cp.stacked_cost(CD, side_a, side_b)
    assert whole == pytest.approx(parts, rel=1e-9, abs=1e-9)
    sales_only, _ = cp.stacked_cost(cp.prepare(XD, XH, 0.0)[0], side_a, side_b)
    assert whole >= sales_only - 1e-9


def test_balanced_halves_compares_the_halves_communities():
    z = np.array([0, 0, 1, 1])
    assert cp.balanced_halves([{"side_a": [0, 2], "side_b": [1, 3]}], z) == 1.0
    assert cp.balanced_halves([{"side_a": [0, 1], "side_b": [2, 3]}], z) == 0.0
    with pytest.raises(ValueError, match="no groups"):
        cp.balanced_halves([], z)


# ---- the budget and minimax-regret arms ----------------------------------------------------------------------

def _small(seed=0, n=6, T=10):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)), rng.normal(size=(n, 2 * T))


def _brute(n, table, objective, feasible=lambda idx: True):
    """Every exact cover of range(n) by the table's columns, the best by ``objective``."""
    best = None

    def rec(left, picked):
        nonlocal best
        if not left:
            if feasible(picked):
                v = objective(picked)
                if best is None or v < best[0] - 1e-12:
                    best = (v, list(picked))
            return
        u = min(left)
        for j in range(len(table["members"])):
            m = set(table["members"][j])
            if u in m and m <= left:
                rec(left - m, picked + [j])
    rec(set(range(n)), [])
    return best


def test_column_table_counts_and_costs():
    S, W = _small()
    t = cp.column_table(S, W)
    assert len(t["members"]) == 15 + 3 * 20 + 3 * 15  # pairs; triples x 3 splits; quads x 3 two-two splits
    for j in range(0, len(t["members"]), 7):
        a, b = t["side_a"][j], t["side_b"][j]
        assert 1 <= len(a) <= 2 and 1 <= len(b) <= 2 and sorted(a + b) == sorted(t["members"][j])
        assert t["kpi"][j] == pytest.approx(cp.gap_cost(S, a, b))
        assert t["weather"][j] == pytest.approx(cp.gap_cost(W, a, b))


def test_column_table_refuses_mismatched_markets():
    S, W = _small()
    with pytest.raises(ValueError, match="markets"):
        cp.column_table(S, W[:-1])


def _table_by_loop(S, W):
    """The table one split at a time: the enumeration and ``gap_cost`` on each split."""
    n = S.shape[0]
    rows = []
    for m in itertools.combinations(range(n), 2):
        rows.append((list(m), [m[0]], [m[1]]))
    for m in itertools.combinations(range(n), 3):
        rows += [(list(m), [m[k]], [u for u in m if u != m[k]]) for k in range(3)]
    for m in itertools.combinations(range(n), 4):
        rows += [(list(m), [m[0], m[k]], [u for u in m if u not in (m[0], m[k])]) for k in (1, 2, 3)]
    return rows, [cp.gap_cost(S, a, b) for _, a, b in rows], [cp.gap_cost(W, a, b) for _, a, b in rows]


def _rounding(Y, a, b):
    """A bound on what two ways of rounding the level-removed gap's squared norm can differ by: the gap's squared
    norm before its level is removed, times the series' length, times a few units of rounding."""
    d = Y[list(a)].mean(axis=0) - Y[list(b)].mean(axis=0)
    return 64 * d.size * np.finfo(float).eps * float(d @ d) + 1e-300


def test_the_side_arrays_pad_a_single_market_half():
    A = cp._sides([[3], [0, 2], [5]])
    assert A.dtype == np.int64 and A.tolist() == [[3, -1], [0, 2], [5, -1]]
    assert cp._sides([]).shape == (0, 2)


def test_the_compiled_costs_are_the_gap_cost_of_each_row():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(5, 9))
    A = np.array([[0, -1], [1, 2], [4, -1], [0, 3]])
    B = np.array([[1, -1], [3, -1], [0, 2], [1, 4]])
    out = cp._gap_costs(Y, A, B)
    for j in range(4):
        a, b = [u for u in A[j] if u >= 0], [u for u in B[j] if u >= 0]
        assert abs(out[j] - cp.gap_cost(Y, a, b)) <= _rounding(Y, a, b)
    assert cp._gap_costs(Y, A[:0], B[:0]).shape == (0,)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**16), st.integers(4, 7), st.integers(1, 12), st.sampled_from([0.0, 1.0, 1e6]),
       st.sampled_from([1e-3, 1.0, 1e4]))
def test_the_table_is_the_loop_over_splits_to_rounding(seed, n, T, level, scale):
    """Every column, its halves and both costs equal the enumeration with ``gap_cost`` on each split, the costs to
    the rounding of the gap's own squared norm: with a market level a million times the variation, and one week."""
    rng = np.random.default_rng(seed)
    S = level * rng.normal(size=(n, 1)) + scale * rng.normal(size=(n, T))
    W = level * rng.normal(size=(n, 1)) + scale * rng.normal(size=(n, 2 * T))
    t = cp.column_table(S, W)
    rows, kpi, weather = _table_by_loop(S, W)
    assert t["n"] == n
    assert (t["members"], t["side_a"], t["side_b"]) == tuple([r[i] for r in rows] for i in range(3))
    assert t["kpi"].shape == t["weather"].shape == (len(rows),)
    for j, (_, a, b) in enumerate(rows):
        assert abs(t["kpi"][j] - kpi[j]) <= _rounding(S, a, b)
        assert abs(t["weather"][j] - weather[j]) <= _rounding(W, a, b)
    assert (t["kpi"] >= 0).all() and (t["weather"] >= 0).all()


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.integers(4, 6))
def test_twin_markets_cost_exactly_nothing(seed, n):
    """Two markets with one path up to a level make a pair of cost exactly zero, and a group of four whose halves
    are two such twins each costs zero when split with a twin on each side."""
    rng = np.random.default_rng(seed)
    S = rng.normal(size=(n, 8))
    S[1] = S[0]
    S[3] = S[2]
    t = cp.column_table(S, S)
    cost = {(tuple(a), tuple(b)): c for a, b, c in zip(t["side_a"], t["side_b"], t["kpi"])}
    assert cost[(0,), (1,)] == 0.0 and cost[(2,), (3,)] == 0.0
    assert cost[(0, 2), (1, 3)] == 0.0 and cost[(0, 3), (1, 2)] == 0.0
    assert np.array_equal(t["kpi"], t["weather"])


def _exact_cost(Y, a, b):
    """The level-removed gap's squared norm in rational arithmetic on the floats as given."""
    from fractions import Fraction
    F = [[Fraction(float(x)) for x in row] for row in Y]
    mean = lambda side: [sum(F[u][t] for u in side) / len(side) for t in range(len(F[0]))]
    d = [x - y for x, y in zip(mean(a), mean(b))]
    level = sum(d) / len(d)
    return sum((x - level) ** 2 for x in d)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**16), st.integers(2, 20), st.sampled_from([0.0, 1e3, 1e6, 1e9]),
       st.sampled_from([1e-6, 1.0]), st.sampled_from([0.0, 1.0, 1e4]))
def test_the_compiled_costs_against_exact_arithmetic_on_ill_conditioned_rows(seed, T, level, noise, common):
    """Markets that share a large common path, sit at levels up to 1e9 and differ by as little as 1e-6: the
    compiled cost is within the rounding of residuals formed directly (an error of a few units in the last place
    of the largest entry in each residual), the bound a one-pass sum of squares less a squared sum misses by the
    square of the level."""
    rng = np.random.default_rng(seed)
    Y = level * (1 + rng.normal(size=(4, 1))) + common * rng.normal(size=(1, T)) + noise * rng.normal(size=(4, T))
    A = np.array([[0, -1], [0, -1], [0, 1], [0, 3]])
    B = np.array([[1, -1], [2, 3], [2, 3], [1, 2]])
    out = cp._gap_costs(np.ascontiguousarray(Y), A, B)
    eps = np.finfo(float).eps
    for j in range(4):
        a, b = [int(u) for u in A[j] if u >= 0], [int(u) for u in B[j] if u >= 0]
        exact = float(_exact_cost(Y, a, b))
        delta = 16 * T * eps * float(np.abs(Y[a + b]).max())
        assert abs(out[j] - exact) <= 2 * math.sqrt(T * exact) * delta + T * delta ** 2 + 8 * T * eps * exact
        assert out[j] >= 0.0


def test_a_table_of_one_market_is_empty_and_two_markets_one_pair():
    one = cp.column_table(np.ones((1, 4)), np.ones((1, 4)))
    assert one["members"] == [] and one["kpi"].shape == (0,) and one["weather"].shape == (0,)
    two = cp.column_table(np.array([[0.0, 1.0, 3.0], [0.0, 0.0, 0.0]]), np.zeros((2, 3)))
    assert two["members"] == [[0, 1]] and two["side_a"] == [[0]] and two["side_b"] == [[1]]
    assert two["kpi"][0] == pytest.approx(cp.gap_cost(np.array([[0.0, 1.0, 3.0], [0.0, 0.0, 0.0]]), [0], [1]))
    assert two["weather"][0] == 0.0


def test_cover_minimises_like_brute_force():
    S, W = _small(1)
    t = cp.column_table(S, W)
    picked, value = cp.solve_cover(t, t["kpi"])
    ref = _brute(6, t, lambda p: sum(t["kpi"][j] for j in p))
    assert value == pytest.approx(ref[0])
    assert sorted(u for j in picked for u in t["members"][j]) == list(range(6))


def test_budget_arm_respects_the_budget_and_matches_brute_force():
    S, W = _small(2)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    for eps in (0.0, 0.05, 0.5):
        picked = cp.budget_design(t, zK, eps)
        assert sum(t["kpi"][j] for j in picked) <= (1 + eps) * zK * (1 + 1e-9)
        ref = _brute(6, t, lambda p: sum(t["weather"][j] for j in p),
                     lambda p: sum(t["kpi"][j] for j in p) <= (1 + eps) * zK * (1 + 1e-9))
        assert sum(t["weather"][j] for j in picked) == pytest.approx(ref[0])


def test_budget_refuses_a_negative_tolerance():
    S, W = _small()
    t = cp.column_table(S, W)
    with pytest.raises(ValueError, match="nonnegative"):
        cp.budget_design(t, 1.0, -0.01)


def test_minimax_regret_matches_brute_force():
    S, W = _small(3)
    t = cp.column_table(S, W)
    w = 1.0
    comb = t["kpi"] + w * t["weather"]
    zK, zC = cp.solve_cover(t, t["kpi"])[1], cp.solve_cover(t, comb)[1]
    picked, regret = cp.minimax_design(t, w, zK, zC)
    r = lambda p: max(sum(t["kpi"][j] for j in p) / zK, sum(comb[j] for j in p) / zC) - 1
    assert regret == pytest.approx(r(picked), abs=1e-9)
    assert regret == pytest.approx(_brute(6, t, r)[0], abs=1e-9)
    assert regret >= -1e-12


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.lists(st.floats(0.0, 1.0), min_size=2, max_size=4, unique=True))
def test_a_larger_budget_never_buys_less_balance(seed, epss):
    S, W = _small(seed)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    vals = []
    for eps in sorted(epss):
        picked = cp.budget_design(t, zK, eps)
        assert sum(t["kpi"][j] for j in picked) <= (1 + eps) * zK * (1 + 1e-9)
        vals.append(sum(t["weather"][j] for j in picked))
    assert all(b <= a + 1e-9 * max(1.0, a) for a, b in zip(vals, vals[1:]))


# ---- reduced-cost fixing before the MIP ------------------------------------------------------------------------

@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.0, 0.5))
def test_fixing_against_an_incumbent_keeps_the_budget_optimum(seed, eps):
    S, W = _small(seed)
    t = cp.column_table(S, W)
    pick_K, zK = cp.solve_cover(t, t["kpi"])
    U = sum(t["weather"][j] for j in pick_K)  # the sales optimum is inside every budget
    info = {}
    fixed = cp.budget_design(t, zK, eps, incumbent=U, info=info)
    plain = cp.budget_design(t, zK, eps)
    assert sum(t["weather"][j] for j in fixed) == pytest.approx(sum(t["weather"][j] for j in plain), abs=1e-9)
    assert 0 < info["kept"] <= len(t["members"])


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.1, 3.0))
def test_fixing_against_an_incumbent_keeps_the_minimax_optimum(seed, w):
    S, W = _small(seed)
    t = cp.column_table(S, W)
    comb = t["kpi"] + w * t["weather"]
    pK, zK = cp.solve_cover(t, t["kpi"])
    pC, zC = cp.solve_cover(t, comb)
    reg = lambda p: max(sum(t["kpi"][j] for j in p) / zK, sum(comb[j] for j in p) / zC) - 1
    info = {}
    _, r_fixed = cp.minimax_design(t, w, zK, zC, incumbent=min(reg(pK), reg(pC)), info=info)
    _, r_plain = cp.minimax_design(t, w, zK, zC)
    assert r_fixed == pytest.approx(r_plain, abs=1e-9)
    assert 0 < info["kept"] <= len(t["members"])


def test_an_incumbent_below_the_optimum_is_refused():
    S, W = _small(4)
    t = cp.column_table(S, W)
    pick_K, zK = cp.solve_cover(t, t["kpi"])
    with pytest.raises(ValueError, match="incumbent"):
        cp.budget_design(t, zK, 0.1, incumbent=-1.0)


# ---- splits dominated within their group ----------------------------------------------------------------------

def test_pareto_columns_drops_only_dominated_splits():
    S, W = _small(5)
    t = cp.column_table(S, W)
    p = cp.pareto_columns(t)
    kept = set(p["source"])
    assert len(kept) < len(t["members"])
    for j in range(len(t["members"])):
        rivals = [i for i in range(len(t["members"])) if t["members"][i] == t["members"][j] and i != j]
        dominated = any(t["kpi"][i] <= t["kpi"][j] and t["weather"][i] <= t["weather"][j]
                        and (t["kpi"][i] < t["kpi"][j] or t["weather"][i] < t["weather"][j]) for i in rivals)
        earlier_twin = any(i < j and t["kpi"][i] == t["kpi"][j] and t["weather"][i] == t["weather"][j]
                           for i in rivals)
        assert (j in kept) == (not dominated and not earlier_twin)
    for k, j in enumerate(p["source"]):
        assert p["members"][k] == t["members"][j] and p["kpi"][k] == t["kpi"][j]
        assert p["weather"][k] == t["weather"][j] and p["side_a"][k] == t["side_a"][j]
    assert sorted({tuple(m) for m in p["members"]}) == sorted({tuple(m) for m in t["members"]})


def test_pareto_columns_keeps_one_of_two_identical_splits():
    t = {"n": 3, "members": [[0, 1, 2]] * 3, "side_a": [[0], [1], [2]], "side_b": [[1, 2], [0, 2], [0, 1]],
         "kpi": np.array([1.0, 1.0, 2.0]), "weather": np.array([3.0, 3.0, 1.0])}
    p = cp.pareto_columns(t)
    assert p["source"] == [0, 2] and p["n"] == 3


def test_pareto_columns_refuses_an_empty_table():
    with pytest.raises(ValueError, match="no columns"):
        cp.pareto_columns({"n": 2, "members": [], "side_a": [], "side_b": [], "kpi": np.array([]),
                           "weather": np.array([])})


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.0, 0.5), st.floats(0.1, 3.0))
def test_pruned_table_keeps_every_arms_optimum(seed, eps, w):
    S, W = _small(seed)
    t = cp.column_table(S, W)
    p = cp.pareto_columns(t)
    zK = cp.solve_cover(t, t["kpi"])[1]
    assert cp.solve_cover(p, p["kpi"])[1] == pytest.approx(zK, abs=1e-12)
    wt = lambda tab, pk: sum(tab["weather"][j] for j in pk)
    assert wt(p, cp.budget_design(p, zK, eps)) == pytest.approx(wt(t, cp.budget_design(t, zK, eps)), abs=1e-9)
    combt, combp = t["kpi"] + w * t["weather"], p["kpi"] + w * p["weather"]
    zC = cp.solve_cover(t, combt)[1]
    assert cp.solve_cover(p, combp)[1] == pytest.approx(zC, abs=1e-9)
    assert cp.minimax_design(p, w, zK, zC)[1] == pytest.approx(cp.minimax_design(t, w, zK, zC)[1], abs=1e-9)


# ---- minimax regret as a descent over capped problems ---------------------------------------------------------

def test_capped_design_matches_the_budget_arm():
    S, W = _small(6)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    for eps in (0.0, 0.1):
        cap = (1 + eps) * zK * (1 + 1e-12) + 1e-12
        got = cp.capped_design(t, t["weather"], t["kpi"], cap)
        want = cp.budget_design(t, zK, eps)
        assert sum(t["weather"][j] for j in got) == pytest.approx(sum(t["weather"][j] for j in want), abs=1e-12)


def test_capped_design_reports_no_cover_below_the_cutoff_or_under_the_cap():
    S, W = _small(7)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    zW = cp.solve_cover(t, t["weather"])[1]
    assert cp.capped_design(t, t["weather"], t["kpi"], 10 * zK, cutoff=0.5 * zW, info={}) is None
    assert cp.capped_design(t, t["weather"], t["kpi"], 0.5 * zK) is None
    assert cp.capped_design(t, t["weather"], t["kpi"], 0.5 * zK, cutoff=10 * zW, info={}) is None


def test_minimax_descent_matches_brute_force_and_counts_its_steps():
    S, W = _small(3)
    t = cp.column_table(S, W)
    w = 1.0
    comb = t["kpi"] + w * t["weather"]
    pK, zK = cp.solve_cover(t, t["kpi"])
    zC = cp.solve_cover(t, comb)[1]
    info = {}
    picked, regret = cp.minimax_descent(t, w, zK, zC, pK, info=info)
    r = lambda p: max(sum(t["kpi"][j] for j in p) / zK, sum(comb[j] for j in p) / zC) - 1
    assert regret == pytest.approx(r(picked), abs=1e-12)
    assert regret == pytest.approx(_brute(6, t, r)[0], abs=1e-5)
    assert info["steps"] >= 1 and len(info["kept"]) == info["steps"]
    assert sorted(u for j in picked for u in t["members"][j]) == list(range(6))


def test_minimax_descent_from_the_optimum_stops_after_one_step():
    S, W = _small(8)
    t = cp.column_table(S, W)
    comb = t["kpi"] + 0.5 * t["weather"]
    zK, zC = cp.solve_cover(t, t["kpi"])[1], cp.solve_cover(t, comb)[1]
    best, r_best = cp.minimax_design(t, 0.5, zK, zC)
    info = {}
    _, r = cp.minimax_descent(t, 0.5, zK, zC, best, info=info)
    assert r == pytest.approx(r_best, abs=1e-5) and info["steps"] == 1


def test_minimax_descent_raises_when_a_step_does_not_improve():
    S, W = _small(0)
    t = cp.pareto_columns(cp.column_table(S, W))
    comb = t["kpi"] + t["weather"]
    pK, zK = cp.solve_cover(t, t["kpi"])
    zC = cp.solve_cover(t, comb)[1]
    with pytest.raises(RuntimeError, match="did not lower the regret"):
        cp.minimax_descent(t, 1.0, zK, zC, pK, rel=0.0)


def test_minimax_descent_refuses_a_start_that_is_not_a_cover():
    S, W = _small()
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    with pytest.raises(ValueError, match="exact cover"):
        cp.minimax_descent(t, 1.0, zK, zK, [0])


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.1, 3.0), st.booleans())
def test_minimax_descent_reaches_the_minimax_optimum(seed, w, from_blend):
    S, W = _small(seed)
    t = cp.pareto_columns(cp.column_table(S, W))
    comb = t["kpi"] + w * t["weather"]
    pK, zK = cp.solve_cover(t, t["kpi"])
    pC, zC = cp.solve_cover(t, comb)
    _, r_mip = cp.minimax_design(t, w, zK, zC)
    _, r = cp.minimax_descent(t, w, zK, zC, pC if from_blend else pK)
    assert r_mip - 1e-9 <= r <= r_mip + 1e-5 * (1 + r_mip)


# ---- the Lagrangian bound of the budget arm ---------------------------------------------------------------------

def _lp_bound(t, cap):
    from scipy.optimize import linprog
    A = cp._cover_matrix(t)
    lp = linprog(t["weather"], A_ub=t["kpi"][None, :], b_ub=[cap], A_eq=A, b_eq=np.ones(t["n"]),
                 bounds=(0, 1), method="highs")
    return lp.fun


def test_lagrangian_bound_lies_between_the_lp_bound_and_the_optimum():
    S, W = _small(9)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    cap = 1.05 * zK
    out = cp.lagrangian_budget(t, cap)
    opt = _brute(6, t, lambda p: sum(t["weather"][j] for j in p), lambda p: sum(t["kpi"][j] for j in p) <= cap)[0]
    assert _lp_bound(t, cap) - 1e-9 <= out["bound"] <= opt + 1e-9
    assert sum(t["kpi"][j] for j in out["incumbent"]) <= cap * (1 + 1e-12)
    assert out["incumbent_weather"] == pytest.approx(sum(t["weather"][j] for j in out["incumbent"]))
    assert out["incumbent_weather"] >= opt - 1e-9 and out["mu"] >= 0 and out["subproblems"] >= 1


def test_lagrangian_bound_is_exact_when_the_weather_optimum_fits_the_budget():
    S, W = _small(10)
    t = cp.column_table(S, W)
    pW, zW = cp.solve_cover(t, t["weather"])
    cap = sum(t["kpi"][j] for j in pW) + 1.0
    out = cp.lagrangian_budget(t, cap)
    assert out["mu"] == 0.0 and out["subproblems"] == 1
    assert out["bound"] == pytest.approx(zW) and out["incumbent_weather"] == pytest.approx(zW)


def test_lagrangian_budget_refuses_a_cap_below_the_sales_optimum():
    S, W = _small(11)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    with pytest.raises(ValueError, match="no cover"):
        cp.lagrangian_budget(t, 0.9 * zK)


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.0, 0.5))
def test_lagrangian_bound_is_valid_and_dominates_the_lp(seed, eps):
    S, W = _small(seed)
    t = cp.pareto_columns(cp.column_table(S, W))
    zK = cp.solve_cover(t, t["kpi"])[1]
    cap = (1 + eps) * zK * (1 + 1e-12) + 1e-12
    out = cp.lagrangian_budget(t, cap)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, eps))
    tol = 1e-7 * max(1.0, opt)
    assert _lp_bound(t, cap) - tol <= out["bound"] <= opt + tol <= out["incumbent_weather"] + 2 * tol


@settings(max_examples=10, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.0, 0.5))
def test_lagrangian_on_the_library_search_matches_the_mip(seed, eps):
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    cap = (1 + eps) * zK * (1 + 1e-12) + 1e-12
    mip = cp.lagrangian_budget(t, cap)
    lib = cp.lagrangian_budget_rows(S, W, cap)
    tol = 1e-7 * max(1.0, mip["bound"])
    assert lib["bound"] == pytest.approx(mip["bound"], abs=tol)
    assert lib["incumbent_weather"] == pytest.approx(mip["incumbent_weather"], abs=tol)
    groups = lib["incumbent"]
    assert sorted(u for g in groups for u in g["members"]) == list(range(8))
    assert cp.design_cost(S, groups) <= cap * (1 + 1e-12)
    assert cp.design_cost(W, groups) == pytest.approx(lib["incumbent_weather"])


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.0, 0.5))
def test_lagrangian_rows_is_certified_when_every_solve_is_proved(seed, eps):
    """The library's search proves every cover at 8 markets, and its dual bound can sit a rounding error below
    the cover's recomputed cost; a proved solve is certified all the same."""
    S, W = _small(seed, n=8)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    cap = (1 + eps) * zK * (1 + 1e-12) + 1e-12
    assert cp.lagrangian_budget_rows(S, W, cap)["certified"]


def test_lagrangian_rows_refuses_mismatched_markets_and_a_cap_below_the_sales_optimum():
    S, W = _small(12, n=8)
    with pytest.raises(ValueError, match="markets"):
        cp.lagrangian_budget_rows(S, W[:-1], 1.0)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    with pytest.raises(ValueError, match="no cover"):
        cp.lagrangian_budget_rows(S, W, 0.9 * zK)


def _lines_sub(lines, slack=0.0):
    """A subproblem over a fixed list of covers, each a (weather, sales) line; ``slack`` lowers the certified
    bound below the value found, as a search stopped before its proof would."""
    def sub(mu):
        if mu is None:
            i = min(range(len(lines)), key=lambda i: lines[i][1])
            return i, lines[i][0], lines[i][1], lines[i][1] - slack
        i = min(range(len(lines)), key=lambda i: lines[i][0] + mu * lines[i][1])
        return i, lines[i][0], lines[i][1], lines[i][0] + mu * lines[i][1] - slack
    return sub


def test_the_envelope_reaches_the_best_line_crossing():
    lines = [(1.0, 10.0), (3.0, 6.0), (6.0, 4.0), (9.0, 1.0)]
    out = cp._lagrangian(_lines_sub(lines), 5.0, 50)
    want = max(min(w + mu * (k - 5.0) for w, k in lines) for mu in np.linspace(0, 10, 100001))
    assert out["bound"] == pytest.approx(want, abs=1e-6)
    # (6, 4) is the optimum under the cap but lies above the envelope at the crossing (mu = 1.2), so no
    # subproblem returns it: the incumbent is (9, 1), and the gap between 9 and the bound is the duality gap
    assert out["incumbent"] == 3 and out["incumbent_weather"] == 9.0 and out["certified"]


def test_an_uncertified_subproblem_lowers_the_bound_and_ends_the_search():
    lines = [(1.0, 10.0), (3.0, 6.0), (6.0, 4.0), (9.0, 1.0)]
    exact = cp._lagrangian(_lines_sub(lines), 5.0, 50)
    loose = cp._lagrangian(_lines_sub(lines, slack=0.5), 5.0, 50)
    assert loose["bound"] <= exact["bound"] - 0.5 + 1e-12
    assert loose["incumbent_weather"] == exact["incumbent_weather"] and not loose["certified"]


def test_a_cache_shares_subproblems_across_caps():
    S, W = _small(13, n=8)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    cache = {}
    first = cp.lagrangian_budget_rows(S, W, 1.3 * zK, cache=cache)
    again = cp.lagrangian_budget_rows(S, W, 1.3 * zK, cache=cache)
    assert first["solved"] == first["subproblems"] and again["solved"] == 0
    assert again["bound"] == first["bound"] and again["incumbent_weather"] == first["incumbent_weather"]
    other = cp.lagrangian_budget_rows(S, W, 1.1 * zK, cache=cache)
    assert other["solved"] <= other["subproblems"] - 2  # mu = 0 and the sales-only cover are cached


def test_lagrangian_rows_reads_an_unproved_solve_from_its_dual_bound(monkeypatch):
    """A solve that stops at its node limit is not certified, and its g(mu) comes from the dual bound."""
    from mlsynth.utils.pangeo_helpers import columns
    S, W = _small(5, n=8)
    t = cp.column_table(S, W)
    zK = cp.solve_cover(t, t["kpi"])[1]
    exact = cp.lagrangian_budget_rows(S, W, 1.2 * zK)
    real = columns.solve_exact

    def stopped(*a, **k):
        g, d = real(*a, **k)
        return g, {**d, "status": "node_limit", "dual_bound": 0.5 * float(d["dual_bound"])}

    monkeypatch.setattr(columns, "solve_exact", stopped)
    loose = cp.lagrangian_budget_rows(S, W, 1.2 * zK)
    assert exact["certified"] and not loose["certified"]
    assert loose["bound"] < exact["bound"]


# ---- a start design handed to the library's exact search ----

def _capture(monkeypatch):
    from mlsynth.utils.pangeo_helpers import columns
    calls, real = [], columns.solve_exact

    def rec(*a, **k):
        calls.append(k.get("start"))
        return real(*a, **k)
    monkeypatch.setattr(columns, "solve_exact", rec)
    return calls


def test_rows_sub_hands_its_start_to_the_library_and_traces_it(monkeypatch):
    S, W = _small(1, n=6)
    calls = _capture(monkeypatch)
    events = []
    sub = cp.rows_sub(S, W, {}, [0], trace=events.append)
    g, Wg, Kg, low = sub(0.5)
    calls_before = list(calls)
    g2, Wg2, Kg2, low2 = cp.rows_sub(S, W, {}, [0], trace=events.append)(0.5, start=g)
    assert calls_before == [None] and calls[-1] == g
    solves = [e for e in events if e["event"] == "solve"]
    assert solves[0]["start_value"] is None
    assert solves[1]["start_value"] == pytest.approx(Wg + 0.5 * Kg)
    assert Wg2 + 0.5 * Kg2 == pytest.approx(Wg + 0.5 * Kg)


@settings(max_examples=10, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.0, 0.3, None]))
def test_a_start_never_changes_the_proved_optimum(seed, mu):
    S, W = _small(seed, n=6)
    cold = cp.rows_sub(S, W, {}, [0])(mu)
    other = cp.rows_sub(S, W, {}, [0])(1.0 if mu is None else None)[0]
    warm = cp.rows_sub(S, W, {}, [0])(mu, start=other)
    assert warm[3] == pytest.approx(cold[3], rel=1e-9, abs=1e-9)


def test_rows_sub_refuses_a_start_that_is_not_a_cover():
    from mlsynth.exceptions import MlsynthConfigError
    S, W = _small(1, n=6)
    with pytest.raises(MlsynthConfigError, match="every market"):
        cp.rows_sub(S, W, {}, [0])(0.5, start=[{"members": [0, 1]}, {"members": [2, 3]}])
