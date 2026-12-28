"""PANGEO's groups of three supergeos, one of them treated (:mod:`.triplets`): the design.

Chen, Doudchenko, Jiang, Stein and Ying (2023, arXiv:2301.12044v1, section 5) propose supergeo triplets to lower the
share of markets an experiment treats. A group's cost is the mean, over its three equally likely draws, of the squared
gap between the treated supergeo's path and the mean of the other two. The oracle lists every set of markets with every
split, and solves the exact cover over them with SciPy's MILP.

The first part is the ladder of a root-cause analysis of the prototype, which returned a design of 2.94 times the
optimum on one panel of six markets. Its causes, each pinned below: the program held a set of markets at the cost of a
poor split; the search window was a multiple of a bound that can be zero or negative; the bound took the negative
reduced costs off twice. Latent beside them: a list cut short passed for complete, distances formed from cross
products, a pricing pass that keeps one group a part ending the column generation, a panel it could not solve, and a
last window whose proof was dropped. A second incident, at 90 markets: a linear program that begins at its own optimum
and never proves it.
"""
from __future__ import annotations

import itertools
import logging
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import triplets as U
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel


# --------------------------------------------------------------------------- the oracle

def splits(m, q, r=3):
    """Every way to cut the markets ``m`` into ``r`` parts of at most ``q``."""
    if r == 1:
        return [[list(m)]] if 1 <= len(m) <= q else []
    first, rest, out = m[0], list(m[1:]), []
    for s in range(q):
        for a in itertools.combinations(rest, s):
            out += [[[first, *a]] + t for t in splits([u for u in rest if u not in a], q, r - 1)] \
                if len(rest) - s >= r - 1 else []
    return out


def cost_of(x, parts, w=None):
    """The definition: the mean over the draws of the squared gap between the treated part and the mean of the rest."""
    w = np.ones(len(x)) if w is None else w
    a = np.array([w[p] @ (x[p] - x[p].mean(1, keepdims=True)) / w[p].sum() for p in parts])
    return float(np.mean([((a[i] - np.delete(a, i, 0).mean(0)) ** 2).sum() for i in range(3)]))


class Listed:
    """Every set of markets at its cheapest split, and the two programs over them."""

    def __init__(self, x, q, w=None):
        n = len(x)
        self.sets = [m for s in range(3, 3 * q + 1) for m in itertools.combinations(range(n), s)]
        self.cost = np.array([min(cost_of(x, p, w) for p in splits(list(m), q)) for m in self.sets])
        self.A = np.array([[float(u in m) for m in self.sets] for u in range(n)])
        self.unit = max(float(self.cost.mean()), 1e-300)

    def best(self, k=1):
        rows = [LinearConstraint(self.A, 1, 1), LinearConstraint(np.ones((1, len(self.cost))), k, np.inf)]
        return milp(self.cost / self.unit, constraints=rows, bounds=Bounds(0, 1), integrality=np.ones(len(self.cost)),
                    options=dict(mip_rel_gap=0)).fun * self.unit

    def lp(self, k=1):
        return linprog(self.cost / self.unit, A_eq=self.A, b_eq=np.ones(len(self.A)), A_ub=-np.ones((1, len(self.cost))),
                       b_ub=[-k]).fun * self.unit

    def reduced(self, pi, sigma):
        return self.cost - self.A.T @ pi - sigma


def draw(seed, n, kind):
    """ordinary; one pair of twins; every market with a twin (a bound near zero); every market moving alike (zero)."""
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=(n, 2)) @ rng.normal(size=(2, 8)) * rng.choice([1, 5]) + rng.normal(size=(n, 8))
         + rng.lognormal(3, 1, (n, 1)))
    if kind == "pair":
        x[1] = x[0] + 7.0
    if kind == "twins":
        x = np.repeat(x[:(n + 1) // 2], 2, 0)[:n]
    if kind == "alike":
        x = x[0] + rng.lognormal(2, 1, (n, 1))
    return x


def rows(x):
    return x - x.mean(1, keepdims=True)


def problem(x, q, w=None):
    """The parts and their distances, as the solver forms them."""
    parts = U.parts_of(len(x), q)
    return parts, U.distances(U.part_rows(rows(x), parts, w))


def start_of(n, q):
    """Markets in file order, the ones left over doubled up: a start whose splits are poor on purpose."""
    return U.any_start(n, q)


def total(E, parts, best):
    return float(U.sets_of(E, parts, best)[1].sum())


def solve(x, q, start=None, k=1, w=None, **kw):
    """The solver with no neighbourhood stage: (design, cost, no design is below, status)."""
    parts, E = problem(x, q, w)
    start = start_of(len(x), q) if start is None else start
    best, low, status = U.prove(E, parts, start, k, **kw)
    return U.design_parts(parts, best), total(E, parts, best), low, status


KINDS = ["ordinary", "pair", "twins", "alike"]
panels = st.tuples(st.integers(0, 10 ** 6), st.sampled_from([1, 2]), st.integers(0, 3), st.sampled_from(KINDS))


def size(q, extra):
    return 6 + 3 * (extra % 2) if q == 1 else 6 + extra


# --------------------------------------------------------------------------- rung 0: the reported design

def test_the_design_of_a_small_panel_is_the_best_one():
    x = draw(0, 7, "ordinary")
    gs, top, low, status = solve(x, 2)
    want = Listed(x, 2).best()
    assert status == "optimal" and top == pytest.approx(want, rel=1e-7) and low == pytest.approx(want, rel=1e-7)


# --------------------------------------------------------------------------- rung 1: what moved with it

@pytest.mark.parametrize("seed,n,q", [(0, 7, 2), (3, 8, 2), (4, 9, 1)])
def test_the_bound_is_the_linear_program_over_every_group(seed, n, q):
    x = draw(seed, n, "ordinary")
    parts, E = problem(x, q)
    assert U.root(E, parts, start_of(n, q), 1)[2] == pytest.approx(Listed(x, q).lp(), rel=1e-6)


# --------------------------------------------------------------------------- rung 2: the step that did it

@pytest.mark.parametrize("seed,n", [(2, 10), (3, 8), (4, 9), (6, 7)])
def test_the_program_holds_each_set_at_its_cheapest_split(monkeypatch, seed, n):
    x, held = draw(seed, n, "ordinary"), {}
    add = U.CoverLP.add_columns

    def spy(self, mem, cost):
        for m, c in zip(np.asarray(mem), np.asarray(cost)):
            held[tuple(int(u) for u in m if u >= 0)] = float(c)
        return add(self, mem, cost)
    monkeypatch.setattr(U.CoverLP, "add_columns", spy)
    parts, E = problem(x, 2)
    U.root(E, parts, start_of(n, 2), 1)
    want = {m: min(cost_of(x, p) for p in splits(list(m), 2)) for m in held}
    ratio = np.array([held[m] / want[m] for m in held])                # one common power of two
    assert ratio == pytest.approx(np.full(len(ratio), ratio.min()), rel=1e-9)


@pytest.mark.parametrize("low", [0.0, -5.0])
@pytest.mark.parametrize("q", [1, 2])
def test_the_window_opens_when_the_bound_is_not_positive(monkeypatch, q, low):
    """Zero prices and any bound at or below zero are valid, and the search has to work from them."""
    x = draw(7, 9, "ordinary")
    monkeypatch.setattr(U, "root", lambda *a, **k: (np.zeros(9), 0.0, low))
    gs, top, proved, status = solve(x, q)
    assert status == "optimal" and top == pytest.approx(Listed(x, q).best(), rel=1e-7)


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("copies", [np.repeat, lambda b, k, _: np.tile(b, (k, 1))])
def test_exact_copies_give_a_cost_of_zero_and_the_search_ends(monkeypatch, q, copies):
    windows, real = [], U.below

    def count(*a, **k):
        windows.append(1)
        assert len(windows) < 100, "the window does not open"
        return real(*a, **k)
    monkeypatch.setattr(U, "below", count)
    m = 2 + q                                                          # three copies make a group of singles, four one of a pair
    x = copies(np.array([[0.0, 3, 1, 4], [2, 2, 5, 1], [7, 0, 0, 9]]), m, 0) + np.arange(3.0 * m)[:, None]
    gs, top, low, status = solve(x, q)
    assert status == "optimal" and top == pytest.approx(0.0, abs=1e-20)


def test_a_step_lost_to_rounding_does_not_repeat_the_same_window(monkeypatch):
    """The bound sits one step of the number format below a design of cost zero, so adding the window's width leaves it
    there."""
    windows, real = [], U.below

    def count(*a, **k):
        windows.append(1)
        assert len(windows) < 100, "the window does not open"
        return real(*a, **k)
    monkeypatch.setattr(U, "below", count)
    monkeypatch.setattr(U, "root", lambda *a, **k: (np.zeros(12), 0.0, -5e-324))
    assert solve(np.ones((12, 4)), 2)[-1] == "optimal"


def test_the_first_window_is_a_sliver_of_the_room_when_the_bound_is_negative(monkeypatch):
    """The groups to list grow with the window, so the first one is a sliver of the room between bound and start."""
    x = draw(2, 8, "ordinary")
    monkeypatch.setattr(U, "root", lambda *a, **k: (np.zeros(8), 0.0, -5.0))
    widths, real = [], U.below
    monkeypatch.setattr(U, "below", lambda E, p, pi, sigma, w, *a, **k: widths.append(w) or real(E, p, pi, sigma, w, *a, **k))
    parts, E = problem(x, 2)
    top = total(E, parts, start_of(8, 2))
    assert solve(x, 2)[-1] == "optimal"
    assert 0 < widths[0] <= (top + 5.0) / 1000


@pytest.mark.parametrize("seed,n,q", [(1, 9, 1), (3, 8, 2)])
def test_the_root_does_not_rest_on_the_fast_pricing_alone(monkeypatch, seed, n, q):
    """The fast pass keeps one group a part, so another one can hide behind it. The full list at the end finds it."""
    x = draw(seed, n, "ordinary")
    parts, E = problem(x, q)
    blind = np.full((len(parts), 3), -1, np.int64), np.full(len(parts), np.inf)
    monkeypatch.setattr(U, "cheapest", lambda *a: blind)
    assert U.root(E, parts, start_of(n, q), 1)[2] == pytest.approx(Listed(x, q).lp(), rel=1e-6)


#: The best design known of 90 markets (``make_seasonal_sales_panel``, seed 1, AR(1), 52 weeks) in 18 groups of three
#: supergeos of at most two, as rows of :func:`.triplets.parts_of`.
BEST_OF_90 = [[40, 1349, 3799], [67, 529, 2818], [87, 2134, 3204], [1934, 3890, 3407], [61, 33, 1122], [44, 1486, 3288],
              [59, 626, 56], [36, 77, 903], [1688, 31, 72], [27, 1829, 162], [39, 4088, 3740], [3522, 11, 2981],
              [3932, 1568, 50], [28, 243, 748], [799, 3355, 348], [2375, 2923, 511], [382, 3493, 1309], [1615, 16, 1176]]


def test_a_program_that_stalls_at_its_starting_design_is_solved_from_scratch(monkeypatch):
    """The incident: the root failed with ``iteration_limit`` after 268,100 simplex steps that moved nothing, because the
    start was already the optimum of its second program. The bound must be the one another start reaches."""
    d = make_seasonal_sales_panel(units_per_arm=90, arms=("A",), T=52, seed=1, factor="ar1")
    x, seen = rows(d.pivot(index="unit", columns="time", values="sales").to_numpy(float)), []

    class Spy(U.CoverLP):
        def solve(self, **kw):
            out = super().solve(**kw)
            seen.append((out.status, out.iterations))
            return out
    monkeypatch.setattr(U, "CoverLP", Spy)
    parts, E = problem(x, 2)
    start = np.array(BEST_OF_90)
    low = U.root(E, parts, start, 18)[2]
    assert "iteration_limit" in [s for s, _ in seen], "the panel no longer stalls, so this test has lost its power"
    assert max(i for _, i in seen) <= 20 * 91 + 1000
    assert 0.0 < low < total(E, parts, start)
    assert low == pytest.approx(U.root(E, parts, start_of(90, 2), 18)[2], rel=1e-6)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10 ** 6), st.sampled_from([1, 2]), st.integers(1, 2))
def test_solving_every_program_from_scratch_gives_the_same_bound(seed, q, k):
    n = 9 if q == 1 else 7
    x = draw(seed, n, "noise")
    parts, E = problem(x, q)
    want = U.root(E, parts, start_of(n, q), k)[2]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(U, "STEPS_PER_ROW", 0)
        assert U.root(E, parts, start_of(n, q), k)[2] == pytest.approx(want, rel=1e-6, abs=1e-9 * float(E.max()))


def test_a_program_that_cannot_be_solved_is_reported(monkeypatch):
    class Stuck(U.CoverLP):
        def solve(self, **kw):
            return super().solve(max_iterations=0)
    monkeypatch.setattr(U, "CoverLP", Stuck)
    parts, E = problem(draw(0, 9, "noise"), 1)
    with pytest.raises(MlsynthEstimationError, match="ended iteration_limit"):
        U.root(E, parts, start_of(9, 1), 1)


# --------------------------------------------------------------------------- rung 3: the invariants

@settings(max_examples=40, deadline=None)
@given(panels, st.integers(1, 3))
def test_the_root_reaches_the_linear_program_over_every_group(p, k):
    seed, q, extra, kind = p
    n = size(q, extra)
    k = min(k, n // 3)
    x = draw(seed, n, kind)
    parts, E = problem(x, q)
    low, every = U.root(E, parts, start_of(n, q), k)[2], Listed(x, q)
    slack = 1e-6 * (every.lp(k) + 1e-3 * every.unit) + 1e-20 * (x ** 2).sum()
    assert abs(low - every.lp(k)) <= slack and low <= every.best(k) + slack


@settings(max_examples=40, deadline=None)
@given(panels, st.integers(1, 3), st.booleans())
def test_the_design_is_the_best_of_all(p, k, weighted):
    seed, q, extra, kind = p
    n = size(q, extra)
    k = min(k, n // 3)
    x = draw(seed, n, kind)
    w = np.random.default_rng(seed).uniform(0.2, 5.0, n) if weighted else None
    chosen, d = U.solve_triplets(np.arange(n) + 100, rows(x), q, min_groups=k, unit_weights=w)
    gs, want = [[[int(u) - 100 for u in p] for p in g["parts"]] for g in chosen], Listed(x, q, w).best(k)
    slack = 1e-7 * (want + 1e-3 * x.var()) + 1e-20 * (x ** 2).sum()
    assert d["status"] == "optimal" and abs(d["objective_value"] - want) <= slack
    assert abs(sum(cost_of(x, g, w) for g in gs) - want) <= slack and d["dual_bound"] <= want + slack
    assert sorted(u for g in gs for p in g for u in p) == list(range(n)) and len(gs) >= k
    assert all(len(g) == 3 and all(1 <= len(p) <= q for p in g) for g in gs)
    for g, parts in zip(chosen, gs):
        assert sorted(g["members"]) == sorted(u + 100 for p in parts for u in p)
        assert abs(g["score"] - cost_of(x, parts, w)) <= slack


@settings(max_examples=40, deadline=None)
@given(panels, st.floats(0, 1), st.floats(0, 1))
def test_prices_find_the_cheapest_group_and_the_window_lists_them_all(p, scale, share):
    seed, q, extra, kind = p
    n = size(q, extra)
    x = draw(seed, n, kind)
    parts, E = problem(x, q)
    every = Listed(x, q)
    pi, sigma = np.random.default_rng(seed).uniform(0, 1, n) * every.unit * scale, share * every.unit
    rc, eps = every.reduced(pi, sigma), 1e-9 * every.unit + 1e-20 * (x ** 2).sum()
    found = U.cheapest(E, parts, U.part_prices(parts, pi), sigma, 0.0)[1].min()
    assert min(found, 0.0) == pytest.approx(min(rc.min(), 0.0), abs=eps)
    w = float(np.quantile(rc, share))
    mem, cost, g, complete = U.below(E, parts, pi, sigma, w)
    assert complete
    got = {tuple(int(u) for u in a if u >= 0): c for a, c in zip(mem, cost)}
    for s, c, v in zip(every.sets, every.cost, rc):
        assert v > w - eps or got[s] == pytest.approx(c, abs=eps)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10 ** 6), st.sampled_from([1, 2]))
def test_the_cost_does_not_move_with_the_markets_order_or_their_levels(seed, q):
    x = draw(seed, 9, "ordinary")
    rng = np.random.default_rng(seed)
    o = rng.permutation(9)
    a = U.solve_triplets(np.arange(9), rows(x), q)[1]["objective_value"]
    b = U.solve_triplets(np.arange(9), rows((x + rng.lognormal(3, 1, (9, 1)))[o]), q)[1]["objective_value"]
    assert a == pytest.approx(b, rel=1e-7)


def exact_cost(a):
    """The cost of three rows in rational arithmetic on the doubles given."""
    F = [[Fraction(float(v)) for v in row] for row in a]
    return sum((p - q) ** 2 for i, j in ((0, 1), (0, 2), (1, 2)) for p, q in zip(F[i], F[j])) / 4


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10 ** 6), st.sampled_from([1.0, 1e4, 1e8]), st.sampled_from([1.0, 1e-3, 1e-6]))
def test_costs_match_rational_arithmetic_beside_a_large_shared_movement(seed, shared, small):
    """|a|^2 + |b|^2 - 2 a'b loses every digit when the markets share a large movement (CLAUDE.md invariant 9)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=20) * shared + rng.normal(size=(6, 20)) * small
    parts = U.parts_of(6, 2)
    a = U.part_rows(x, parts, None)
    E = U.distances(a)
    for p, q, r in ((0, 1, 2), (6, 16, 20), (0, 11, 20)):
        want = exact_cost(a[[p, q, r]])
        got = (E[p, q] + E[p, r] + E[q, r]) / 4.0
        assert abs(Fraction(got) - want) <= Fraction(1, 10 ** 12) * want


# --------------------------------------------------------------------------- rung 4: the contracts

def test_a_list_that_is_cut_short_is_not_called_complete(monkeypatch):
    real = U.below
    monkeypatch.setattr(U, "below", lambda *a, **k: real(*a, cap=3))
    try:
        status = solve(draw(5, 10, "ordinary"), 2)[-1]
    except MlsynthEstimationError as exc:
        assert "negative groups" in str(exc)
        return
    assert status != "optimal"


def test_a_root_with_more_negative_groups_than_it_can_list_is_reported(monkeypatch):
    real = U.below
    monkeypatch.setattr(U, "below", lambda *a, **k: real(*a, **k)[:3] + (False,))
    with pytest.raises(MlsynthEstimationError, match="more negative groups than it can list"):
        solve(draw(5, 9, "ordinary"), 2)


@pytest.mark.parametrize("room", [1, 7, 200])
def test_a_list_longer_than_its_first_room_is_walked_again(monkeypatch, room):
    parts, E = problem(draw(2, 9, "ordinary"), 2)
    pi, w = np.zeros(9), float(np.median(E[E > 0]))
    whole = U.below(E, parts, pi, 0.0, w)
    monkeypatch.setattr(U, "FIRST_LIST", room)
    again = U.below(E, parts, pi, 0.0, w)
    assert whole[3] and again[3] and len(whole[0]) > room
    for a, b in zip(whole[:3], again[:3]):
        np.testing.assert_array_equal(a, b)


def test_a_search_stopped_by_its_work_limit_says_so_and_keeps_a_valid_bound():
    x = draw(5, 12, "ordinary")
    chosen, d = U.solve_triplets(np.arange(12), rows(x), 2, work_limit=1)
    best = U.solve_triplets(np.arange(12), rows(x), 2)[1]["objective_value"]
    assert d["status"] == "certified_gap" and d["search"] == "certified"
    assert d["dual_bound"] <= best * (1 + 1e-9) <= d["objective_value"] * (1 + 2e-9)
    assert d["mip_gap"] == pytest.approx((d["objective_value"] - d["dual_bound"]) / d["objective_value"])


@pytest.mark.parametrize("n,q,k,w,error,words", [
    (2, 2, 1, None, MlsynthDataError, "3 markets"),
    (0, 1, 1, None, MlsynthDataError, "3 markets"),
    (7, 1, 1, None, MlsynthConfigError, "max_supergeo_size=2"),
    (9, 2, 4, None, MlsynthConfigError, "min_pairs"),
    (9, 3, 1, None, MlsynthConfigError, "max_supergeo_size"),
    (9, 0, 1, None, MlsynthConfigError, "max_supergeo_size"),
    (9, 2, 1, "short", MlsynthDataError, "weight"),
    (9, 2, 1, "zero", MlsynthDataError, "weight"),
])
def test_a_problem_it_cannot_solve_is_refused_by_name(n, q, k, w, error, words):
    w = {"short": np.ones(4), "zero": np.zeros(9)}.get(w)
    with pytest.raises(error, match=words):
        U.solve_triplets(np.arange(n), np.ones((n, 5)), q, min_groups=k, unit_weights=w)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_panel_with_a_missing_value_is_refused(bad):
    x = np.ones((6, 5))
    x[2, 3] = bad
    with pytest.raises(MlsynthDataError, match="finite"):
        U.solve_triplets(np.arange(6), x, 2)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_a_work_limit_that_is_not_a_positive_count_is_refused(limit):
    with pytest.raises(MlsynthConfigError, match="work_limit"):
        U.solve_triplets(np.arange(6), rows(draw(0, 6, "ordinary")), 2, work_limit=limit)


def test_three_markets_make_the_one_group():
    x = draw(1, 3, "ordinary")
    for q in (1, 2):
        chosen, d = U.solve_triplets(np.arange(3), rows(x), q)
        assert d["status"] == "optimal" and len(chosen) == 1
        assert chosen[0]["score"] == pytest.approx(cost_of(x, [[0], [1], [2]]))


# --------------------------------------------------------------------------- the neighbourhood stage

@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n", [12, 13, 14])
def test_the_first_design_of_a_large_arm_places_every_market(n, weighted):
    """The best groups of single markets on the first 3 (n // 3), and each market left over where it costs least."""
    x = draw(n, n, "ordinary")
    w = np.random.default_rng(n).uniform(0.5, 4.0, n) if weighted else None
    gs = U._single_start(rows(x), w, 2, False)
    m = n - n % 3
    single = solve(x[:m], 1, k=2, w=None if w is None else w[:m])[0]
    assert sorted(u for g in gs for p in g for u in p) == list(range(n)) and len(gs) == m // 3
    kept = [[[u for u in p if u < m] for p in g] for g in gs]
    assert sorted(map(sorted, kept)) == sorted(map(sorted, single))
    for u in range(m, n):                                             # the design as it was when u was placed
        before = [[[v for v in p if v < u] for p in g] for g in gs]
        after = [[[v for v in p if v <= u] for p in g] for g in gs]
        raised = math.fsum(cost_of(x, g, w) for g in after) - math.fsum(cost_of(x, g, w) for g in before)
        ways = [cost_of(x, [p + [u] if j == i else p for j, p in enumerate(g)], w) - cost_of(x, g, w)
                for g in before for i in range(3) if len(g[i]) == 1]
        assert raised == pytest.approx(min(ways), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("n", [16, 17])
def test_an_arm_three_does_not_divide_is_designed_through_its_neighbourhoods(monkeypatch, n):
    monkeypatch.setattr(U, "NEIGHBOURHOODS", (9,))
    x = draw(1, n, "ordinary")
    chosen, d = U.solve_triplets(np.arange(n), rows(x), 2, min_groups=3)
    assert sorted(u for g in chosen for u in g["members"]) == list(range(n)) and len(chosen) >= 3
    assert d["objective_value"] == pytest.approx(solve(x, 2, k=3)[1], rel=1e-7)


@settings(max_examples=25, deadline=None)
@given(panels, st.floats(0.3, 1.7))
def test_a_design_is_asked_to_cost_less_than_a_given_value(p, share):
    """``top`` given: no design when none costs less, and the best one when some does."""
    seed, q, extra, kind = p
    x = draw(seed, size(q, extra), kind)
    parts, E = problem(x, q)
    want = solve(x, q)[1]
    top = share * want
    best, low, status = U.prove(E, parts, start_of(len(x), q), 1, top=top)
    assert status == "optimal"
    if share < 1 - 1e-6 or want < 1e-9 * float(E.max()):
        assert best is None
    elif share > 1 + 1e-6:
        assert total(E, parts, best) == pytest.approx(want, rel=1e-7)


@pytest.mark.parametrize("n,q", [(12, 2), (13, 2), (14, 2)])
def test_improvement_ends_no_worse_than_its_start_and_no_better_than_the_optimum(n, q):
    x = draw(n, n, "ordinary")
    parts, E = problem(x, q)
    start = start_of(n, q)
    gs = U.improve(rows(x), None, q, U.design_parts(parts, start), 1, sizes=(9,))
    now = sum(cost_of(x, g) for g in gs)
    assert sorted(u for g in gs for p in g for u in p) == list(range(n))
    assert solve(x, q)[1] * (1 - 1e-9) <= now <= total(E, parts, start) * (1 + 1e-9)


def test_improvement_keeps_the_floor_on_the_number_of_groups():
    """Twelve markets, four groups at least: merging two groups would lower the cost and is not allowed."""
    x = draw(3, 12, "ordinary")
    start = U.design_parts(U.parts_of(12, 2), start_of(12, 2))
    assert len(start) == 4
    free, held = (U.improve(rows(x), None, 2, start, k, sizes=(9,)) for k in (1, 4))
    assert len(held) == 4 and len(free) < 4


def test_a_large_arm_is_improved_and_its_bound_is_below_its_cost(monkeypatch):
    monkeypatch.setattr(U, "NEIGHBOURHOODS", (9,))
    calls, real = [], U.improve
    monkeypatch.setattr(U, "improve", lambda *a, **k: calls.append(1) or real(*a, **k))
    x = draw(8, 15, "ordinary")
    d = U.solve_triplets(np.arange(15), rows(x), 2)[1]
    assert calls and d["status"] == "optimal"
    assert d["objective_value"] == pytest.approx(solve(x, 2)[1], rel=1e-7)


def seasons(n, seed=0, T=26):
    """Every market with a season of its own on a common walk: no two paths are close, and file order is a poor design."""
    rng, t = np.random.default_rng([n, seed]), np.arange(T)
    x = np.outer(rng.uniform(0.5, 1.5, n), np.cumsum(rng.normal(size=T)))
    x += np.sin(2 * np.pi * t / 13 + rng.uniform(0, 2 * np.pi, (n, 1))) + 0.1 * rng.normal(size=(n, T))
    return x


def led(monkeypatch, x, groups, sizes=None, q=2):
    """The markets of every neighbourhood :func:`improve` designs, when none of them gives a better design."""
    seen, r = [], rows(x)
    real = U.part_rows
    monkeypatch.setattr(U, "part_rows", lambda a, parts, w: seen.append(
        {int(np.flatnonzero((r == row).all(1))[0]) for row in a}) or real(a, parts, w))
    monkeypatch.setattr(U, "prove", lambda *a, **k: (None, 0.0, "optimal"))
    out = U.improve(r, None, q, groups, 1, sizes=sizes)
    assert sorted(sorted(sum(g, [])) for g in out) == sorted(sorted(sum(g, [])) for g in groups)
    return seen


@pytest.mark.parametrize("n,q", [(30, 1), (30, 2), (31, 2)])
def test_a_pass_ends_once_every_group_has_led_a_draw(monkeypatch, n, q):
    """A pass that finds nothing makes one draw a group, and no market is left out of all of them."""
    groups = U.design_parts(U.parts_of(n, q), start_of(n, q))
    for sizes in [(9,), (9, 12)]:
        with monkeypatch.context() as m:
            seen = led(m, draw(n, n, "ordinary"), groups, sizes, q)
        assert len(seen) <= len(groups) * len(sizes)
        assert set().union(*seen) == set(range(n)) and max(map(len, seen)) <= sizes[-1]


def test_every_group_leads_again_after_a_better_design(monkeypatch):
    """A better design on the last draw of a pass starts the pass over: a group that led before may now trade. Twenty
    groups, four at a time, so two draws are almost never the same four."""
    n, calls = 60, []
    groups = U.design_parts(U.parts_of(n, 2), start_of(n, 2))

    def stub(E, parts, start, *a, **k):
        calls.append(1)
        return (start if len(calls) == len(groups) else None), 0.0, "optimal"

    monkeypatch.setattr(U, "prove", stub)
    U.improve(rows(draw(1, n, "ordinary")), None, 2, groups, 1, sizes=(12,))
    assert 1.5 * len(groups) < len(calls) <= 2 * len(groups)


@pytest.mark.parametrize("n,largest", [(24, 0), (25, 24), (36, 24), (48, 36), (49, 48), (60, 48)])
def test_the_neighbourhoods_go_up_to_48_markets_and_never_hold_the_whole_arm(monkeypatch, n, largest):
    """Designs that no 36 markets could improve were 4.8% above what 48 at once found, at 60 to 120 markets."""
    seen = led(monkeypatch, draw(n, n, "ordinary"), U.design_parts(U.parts_of(n, 2), start_of(n, 2)))
    assert max(map(len, seen), default=0) in ({0} if largest == 0 else {largest, largest - 1, largest - 2})


@pytest.mark.parametrize("n,first", [(47, "search"), (48, "search"), (49, "neighbourhoods")])
def test_an_arm_of_up_to_48_markets_goes_to_the_search_first(monkeypatch, n, first):
    """The search alone proves such an arm sooner than the neighbourhoods and the search together."""
    order = []
    monkeypatch.setattr(U, "improve", lambda r, w, q, g, k, **kw: order.append("neighbourhoods") or g)
    monkeypatch.setattr(U, "prove", lambda E, parts, start, k=1, **kw: (
        order.append("search") if parts.shape[0] > n else None) or (start, 0.0, "optimal"))
    U.solve_triplets(np.arange(n), rows(draw(n, n, "ordinary")), 2)
    assert order[0] == first and order.count("search") == 1
    assert (order.count("neighbourhoods") == 1) == (first == "neighbourhoods")


@pytest.mark.parametrize("n,q", [(30, 1), (31, 2), (36, 2), (42, 2)])
def test_a_stopped_search_leaves_no_arm_in_file_order(n, q):
    """The search gives nothing when it stops before its first design. The neighbourhoods design the arm then: file order
    costs 10 to 250 times the optimum on these panels, and neighbourhoods of 24 and 36 markets at most half as much again."""
    x = seasons(n)
    file_order = sum(cost_of(x, g) for g in U.design_parts(U.parts_of(n, q), start_of(n, q)))
    chosen, d = U.solve_triplets(np.arange(n), rows(x), q, work_limit=1)
    best = U.solve_triplets(np.arange(n), rows(x), q)[1]
    assert d["status"] == "certified_gap" and best["status"] == "optimal"
    assert best["objective_value"] <= d["objective_value"] * (1 + 1e-9)
    assert d["objective_value"] < 1.5 * best["objective_value"] < 0.25 * file_order
    assert d["dual_bound"] <= best["objective_value"] * (1 + 1e-9)
    assert sum(cost_of(x, [p.tolist() for p in g["parts"]]) for g in chosen) == pytest.approx(d["objective_value"])


@settings(max_examples=30, deadline=None)
@given(panels, st.integers(1, 2000), st.integers(1, 2), st.booleans())
def test_a_stopped_search_costs_no_more_than_the_best_groups_of_single_markets(p, limit, k, weighted):
    """At any work limit, weights and floor: every market placed once, the floor kept, and a cost no higher than the first
    design a large arm starts from."""
    seed, _, extra, kind = p
    n = size(2, extra)
    x = draw(seed, n, kind)
    w = np.random.default_rng(seed).uniform(0.5, 4.0, n) if weighted else None
    chosen, d = U.solve_triplets(np.arange(n), rows(x), 2, min_groups=k, unit_weights=w, work_limit=limit)
    first = math.fsum(cost_of(x, g, w) for g in U._single_start(rows(x), w, k, False))
    assert sorted(u for g in chosen for u in g["members"]) == list(range(n)) and len(chosen) >= k
    assert d["objective_value"] <= first * (1 + 1e-9) + 1e-9
    assert d["dual_bound"] <= d["objective_value"]


def test_a_design_the_stopped_search_did_find_is_kept_when_it_is_the_cheaper_one(monkeypatch):
    """The optimum handed back with ``"limit"``: the neighbourhoods start from it, and not from the single markets."""
    n = 14
    x = seasons(n)
    parts, E = problem(x, 2)
    best, _, _ = U.prove(E, parts, start_of(n, 2), 1)
    real = U.prove
    monkeypatch.setattr(U, "prove", lambda e, p, *a, **k: (best, 0.0, "limit") if len(p) == len(parts) else real(e, p, *a, **k))
    d = U.solve_triplets(np.arange(n), rows(x), 2)[1]
    assert d["objective_value"] == pytest.approx(total(E, parts, best), rel=1e-9) and d["status"] == "certified_gap"


def test_the_same_panel_gives_the_same_design_twice():
    x = draw(4, 30, "ordinary")
    a, b = (U.solve_triplets(np.arange(30), rows(x), 2, work_limit=10 ** 6)[0] for _ in range(2))
    assert [[p.tolist() for p in g["parts"]] for g in a] == [[p.tolist() for p in g["parts"]] for g in b]


def test_an_arm_whose_distances_do_not_fit_in_memory_is_improved_without_a_bound(monkeypatch):
    monkeypatch.setattr(U, "NEIGHBOURHOODS", (9,))
    monkeypatch.setattr(U, "MAX_PARTS", 60)                            # nine markets have 45 parts, twelve have 78
    x = draw(6, 12, "ordinary")
    chosen, d = U.solve_triplets(np.arange(12), rows(x), 2)
    assert d["status"] == "no_bound" and d["dual_bound"] is None and d["mip_gap"] is None
    assert sorted(u for g in chosen for u in g["members"]) == list(range(12))


# --------------------------------------------------------------------------- the log

def test_it_is_silent_by_default_and_logs_every_round_on_request(caplog, capfd):
    x = rows(draw(9, 12, "ordinary"))
    with caplog.at_level(logging.DEBUG):
        U.solve_triplets(np.arange(12), x, 2)
        assert not [r for r in caplog.records if "triplet" in r.getMessage()]
        assert capfd.readouterr() == ("", "")
        U.solve_triplets(np.arange(12), x, 2, verbose=True)
    said = [r.getMessage() for r in caplog.records]
    assert any("triplet root round 1:" in s for s in said) and any("triplet window" in s for s in said)
    assert any("triplet design" in s for s in said)


def test_the_neighbourhoods_are_logged_on_request(monkeypatch, caplog):
    monkeypatch.setattr(U, "NEIGHBOURHOODS", (9,))
    x = rows(draw(9, 16, "ordinary"))
    with caplog.at_level(logging.DEBUG):
        U.solve_triplets(np.arange(16), x, 2)
        assert not [r for r in caplog.records if "triplet" in r.getMessage()]
        U.solve_triplets(np.arange(16), x, 2, verbose=True)
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("triplet neighbourhood")]
    assert said[0].startswith("triplet neighbourhood 1: 9 markets, ") and any(", kept, " in s for s in said)


def test_verbose_must_be_a_switch():
    with pytest.raises(MlsynthConfigError, match="verbose"):
        U.solve_triplets(np.arange(6), rows(draw(0, 6, "ordinary")), 2, verbose="yes")
