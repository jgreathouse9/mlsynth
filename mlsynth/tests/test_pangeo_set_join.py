"""PANGEO's set join (:mod:`.set_join`): the streamed path's passes over every group, answered from the sets' mean
rows by a range join over a k-d tree, with the pass's own scorer deciding every result.

The oracle is the pass itself (:class:`.streamed.Scorer` with ``join=False``): the root LP, the counts, the survivors
and the cutoff come out the same to the last bit, since every group the join emits is scored by the pass's kernel and
the margin keeps every group the pass keeps. The margin is checked against exact rational arithmetic on panels built
to defeat it: a large shared factor, a large level, markets parallel to 1e-7, and markets of very different sizes.
"""
from __future__ import annotations

import itertools
import logging
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, example, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import columns, mip, set_join, side_means as sm, strata, streamed


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _ill(kind, seed, n, T=16):
    """Panels whose rounding the margin has to carry: the coordinates cancel what the rounding does not."""
    rng = np.random.default_rng(seed)
    walk = rng.normal(size=(n, T)).cumsum(axis=1)
    f = rng.normal(size=T).cumsum()
    small = rng.normal(size=(n, T))
    return {
        "shared_factor": 1e8 * f[None, :] + small,
        "level": 1e9 + small,
        "parallel": f[None, :] + 1e-7 * small,
        "shared_and_level": 1e9 + 1e6 * f[None, :] + 1e-3 * small,
        "mixed_sizes": walk * np.logspace(0, 6, n)[:, None],
    }[kind]


ILL = ("shared_factor", "level", "parallel", "shared_and_level", "mixed_sizes")


def _scorers(Y, Q):
    n = Y.shape[0]
    return streamed.Scorer(np.arange(n), Y, Q), streamed.Scorer(np.arange(n), Y, Q, join=False)


def _root_fields(r):
    return (np.asarray(r.pi).tobytes(), r.sigma, r.bound, r.lp_value, r.rounds, r.pool_size,
            np.asarray(r.primal_members).tobytes(), np.asarray(r.primal_x).tobytes())


def _groups(n, Q):
    return [g for m in range(2, min(2 * Q, n) + 1) for g in itertools.combinations(range(n), m)]


def _rc_all(scorer, pi, sigma):
    """Every group's rigorous reduced cost, as the pass forms it, in enumeration order."""
    n = scorer.n
    rows = np.full((scorer.groups, scorer.width), -1, np.int64)
    for i, g in enumerate(_groups(n, scorer.max_size)):
        rows[i, :len(g)] = g
    _, lo, _, _ = streamed._score_rows(rows, *scorer.args)
    pi = np.asarray(pi, float)
    rc = lo - sigma
    mag = np.abs(lo) + sigma
    for j in range(rows.shape[1]):
        ok = rows[:, j] >= 0
        rc[ok] -= pi[rows[ok, j]]
        mag[ok] += np.abs(pi[rows[ok, j]])
    return rc - 2.0 * scorer.gwidth * (mag + np.abs(rc)), rows


# ---------------------------------------------------------------- where the join applies

@pytest.mark.parametrize("kw, ok", [
    ({}, True),
    (dict(unit_weights=np.ones(6)), True),
    (dict(objective="weighted", weights=np.ones(12)), False),
    (dict(objective="supergeo_total"), False),
    (dict(objective="r2"), False),
    (dict(cov=np.ones((6, 1)), cov_scales=np.ones(1)), False),
    (dict(unit_weights=np.arange(1.0, 7.0)), False),
    (dict(borders=np.zeros((6, 6), bool)), False),
    (dict(spend_gap=(np.ones(6), 0.5)), False),
])
def test_the_join_applies_where_a_split_costs_the_distance_of_plain_set_means(kw, ok):
    args = dict(objective="ss_res", weights=None, cov=None, unit_weights=None, borders=None, spend_gap=None)
    args.update({k: v for k, v in kw.items() if k in args})
    assert set_join.applies(**args) is ok


def test_a_scorer_builds_its_join_once_and_only_where_it_applies():
    Y = _panel(0, 8)
    sc, off = _scorers(Y, 2)
    g = sc.join()
    assert isinstance(g, set_join.Geometry) and sc.join() is g
    assert off.join() is None
    assert streamed.Scorer(np.arange(8), Y, 2, objective="r2").join() is None


@pytest.mark.parametrize("Y", [np.ones((6, 10)), np.ones((6, 1)) * np.arange(6.0)[:, None]])
def test_rows_without_a_direction_leave_the_pass(Y):
    """Equal rows (every cost zero) have no principal direction: no geometry, and the pass runs."""
    sc = streamed.Scorer(np.arange(6), Y, 2)
    assert sc.join() is None
    k = columns.min_groups(6, 2, 1)
    assert _root_fields(streamed.stream_root(sc, k)) == _root_fields(
        streamed.stream_root(streamed.Scorer(np.arange(6), Y, 2, join=False), k))


# ---------------------------------------------------------------- places in the enumeration

@settings(max_examples=300, deadline=None)
@given(st.data())
def test_a_unions_place_is_its_column_index(data):
    """The place formed from the two sets' members is :func:`.columns.column_index`, past one mask word too."""
    n = data.draw(st.integers(2, 140), label="n")
    Q = data.draw(st.integers(1, 3), label="Q")
    m = data.draw(st.integers(2, min(2 * Q, n)), label="m")
    g = sorted(data.draw(st.lists(st.integers(0, n - 1), min_size=m, max_size=m, unique=True), label="g"))
    cut = data.draw(st.integers(max(1, m - Q), min(Q, m - 1)), label="cut")
    A = data.draw(st.permutations(g), label="perm")[:cut]
    B = [x for x in g if x not in A]
    mem = np.full((2, Q), -1, np.int64)
    mem[0, :len(A)] = sorted(A)
    mem[1, :len(B)] = sorted(B)
    buf = np.empty(2 * Q, np.int64)
    k = set_join._merge(mem, 0, 1, buf)
    assert list(buf[:k]) == g
    assert set_join._place(buf, k, n, set_join._binom(n, 2 * Q)) == columns.column_index(tuple(g), n)


# ---------------------------------------------------------------- the root LP

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 13), Q=st.integers(1, 3))
@example(seed=7462, n=11, Q=2)       # a master whose duals are not unique (test_pangeo_streamed)
def test_the_root_from_the_join_is_the_pass_root_bit_for_bit(seed, n, Q):
    assume(columns.feasible(n, Q, 1))       # Q = 1 with n odd has no design: prepare refuses it
    Y = _panel(seed, n)
    sc, off = _scorers(Y, Q)
    k = columns.min_groups(n, Q, 1)
    assert _root_fields(streamed.stream_root(sc, k)) == _root_fields(streamed.stream_root(off, k))
    assert sc.join_counts["pass"] == sc.join_counts["fallback"] == 0 and sc.join_counts["join"] > 0


@pytest.mark.parametrize("kind", ILL)
def test_the_root_from_the_join_is_the_pass_root_on_ill_conditioned_panels(kind):
    Y = _ill(kind, 3, 10)
    for Q in (2, 3):
        sc, off = _scorers(Y, Q)
        k = columns.min_groups(10, Q, 1)
        assert _root_fields(streamed.stream_root(sc, k)) == _root_fields(streamed.stream_root(off, k))


def test_the_root_from_the_join_is_the_pass_root_past_one_mask_word():
    n = 66
    Y = _panel(5, n, T=8)
    sc, off = _scorers(Y, 1)
    k = columns.min_groups(n, 1, 1)
    assert _root_fields(streamed.stream_root(sc, k)) == _root_fields(streamed.stream_root(off, k))
    assert sc.join().masks.shape[1] == 2


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12), Q=st.integers(1, 3), lift=st.floats(0.0, 3.0))
def test_pricing_keeps_the_pass_groups_and_its_largest_cost(seed, n, Q, lift):
    """The seed (the keep cheapest) and a pricing round (the keep most negative below -tol) at duals of any size:
    the groups the pass keeps, ties to the earlier group, and the pass's largest cost."""
    Y = _panel(seed, n)
    sc, off = _scorers(Y, Q)
    keep0 = min(columns.SEED_PER_UNIT * n, off.groups)
    _, m0, cmax, *_ = off.run(0, np.zeros(n), 0.0, keep=keep0)
    geo = sc.join()
    assert set_join.largest_cost(geo) == cmax
    got = set_join.price(geo, sc, np.zeros(n), 0.0, 1.0, keep0, 0.0, 0)
    assert {tuple(r) for r in got} == {tuple(r) for r in np.asarray(m0)}
    scale = mip._cost_scale(np.array([cmax]))
    tol = columns._RTOL * max(1.0, cmax * scale)
    rng = np.random.default_rng(seed)
    pi = rng.uniform(0.0, 1.0, n) * cmax * scale * lift / max(Q, 1)
    sigma = float(rng.uniform(0.0, 1.0) * cmax * scale * lift)
    keep = columns.BATCH_PER_UNIT * n
    _, m1, *_ = off.run(1, pi, sigma, scale=scale, keep=keep, tol=tol)
    got = set_join.price(geo, sc, pi, sigma, scale, keep, tol, 1)
    assert {tuple(r) for r in got} == {tuple(r) for r in np.asarray(m1)}


def test_ties_at_the_last_place_keep_the_earlier_groups():
    """Markets in identical pairs give many groups of equal cost: the pass keeps the earliest of a tie."""
    base = _panel(2, 4)
    Y = np.vstack([base, base, base])
    sc, off = _scorers(Y, 2)
    for keep in (3, 7, 20):
        _, m0, *_ = off.run(0, np.zeros(12), 0.0, keep=keep)
        got = set_join.price(sc.join(), sc, np.zeros(12), 0.0, 1.0, keep, 0.0, 0)
        assert {tuple(r) for r in got} == {tuple(r) for r in np.asarray(m0)}


def test_the_largest_cost_leaves_the_closed_form_where_rounding_could_decide_it():
    """Every group of three or more costs at most 3/4 of its largest pair (the mean over a shape's splits is
    m / (2 p q) of the mean pairwise cost); where the margin cannot separate the two, no closed form is given."""
    Y = _panel(1, 8)
    geo = streamed.Scorer(np.arange(8), Y, 2).join()
    assert set_join.largest_cost(geo) is not None
    geo.cmax_bound = geo.pair_max          # a group could round above the largest pair
    assert set_join.largest_cost(geo) is None


# ---------------------------------------------------------------- the survivors and the cutoff

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12), Q=st.integers(1, 3), frac=st.floats(0.0, 1.5))
def test_survivors_from_the_join_are_the_pass_survivors(seed, n, Q, frac):
    assume(columns.feasible(n, Q, 1))
    Y = _panel(seed, n)
    sc, off = _scorers(Y, Q)
    k = columns.min_groups(n, Q, 1)
    root = streamed.stream_root(off, k)
    rc, _ = _rc_all(off, root.pi, root.sigma)
    thr = float(np.quantile(rc, min(frac, 1.0))) if frac <= 1.0 else float(rc.max()) + 1.0
    assert streamed.count_at(sc, root, thr) == streamed.count_at(off, root, thr) == int(np.sum(rc <= thr))
    a, ra = streamed.survivors(sc, root, thr)
    b, rb = streamed.survivors(off, root, thr)
    for name in ("members", "cost", "cost_lo", "cost_up", "side_a", "full_rows"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name
    assert np.array_equal(ra.reduced_costs, rb.reduced_costs)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 12), cap=st.integers(1, 600))
def test_the_cutoff_from_the_join_is_the_pass_cutoff(seed, n, cap):
    Y = _panel(seed, n)
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(n, 2, 1))
    z = Fraction(root.bound) + 5
    assert streamed.cutoff_for(sc, root, z, cap) == streamed.cutoff_for(off, root, z, cap)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), qs=st.lists(st.tuples(st.sampled_from(["count", "survivors"]),
                                                         st.floats(0.0, 1.0)), min_size=1, max_size=6))
def test_counts_and_survivors_in_any_order_are_the_pass_answers(seed, qs):
    """The scorer keeps one collection between calls: whatever the order of the queries and their thresholds, each
    answer is the pass's at the threshold it asks."""
    n = 9
    Y = _panel(seed, n)
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(n, 2, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    for kind, frac in qs:
        thr = float(np.quantile(rc, frac))
        if kind == "count":
            assert streamed.count_at(sc, root, thr) == int(np.sum(rc <= thr))
        else:
            a, _ = streamed.survivors(sc, root, thr)
            b, _ = streamed.survivors(off, root, thr)
            assert np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)


def test_the_scorer_lets_go_of_a_collection_the_survivors_take():
    Y = _panel(20, 9)
    sc = streamed.Scorer(np.arange(9), Y, 2)
    root = streamed.stream_root(sc, columns.min_groups(9, 2, 1))
    streamed.count_at(sc, root, 0.2)
    assert sc._collected is not None
    streamed.survivors(sc, root, 0.2)
    assert sc._collected is None


def test_the_cutoffs_counts_take_a_reduced_cost_at_an_edge():
    rcs = np.array([0.5, -1.0, 0.25, 0.25, 2.0])
    edges = np.array([-2.0, -1.0, 0.25, 0.5, 3.0])
    assert streamed._counts_at(rcs, edges).tolist() == [0, 1, 3, 4, 5]


def test_a_join_past_its_limit_hands_the_pass_the_work(monkeypatch):
    Y = _panel(3, 10)
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(10, 2, 1))
    monkeypatch.setattr(set_join, "JOIN_LIMIT", 1)
    rc, _ = _rc_all(off, root.pi, root.sigma)
    thr = float(np.quantile(rc, 0.5))
    a, _ = streamed.survivors(sc, root, thr)
    b, _ = streamed.survivors(off, root, thr)
    assert np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)
    assert sc.join_counts["fallback"] > 0
    assert _root_fields(streamed.stream_root(sc, columns.min_groups(10, 2, 1))) == _root_fields(root)


def test_no_threshold_leaves_no_survivors_without_a_join():
    """At a threshold of -inf (no design reaches the cutoff) the survivors are empty, as the pass's."""
    Y = _panel(7, 8)
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(8, 2, 1))
    before = dict(sc.join_counts)
    a, ra = streamed.survivors(sc, root, -math.inf)
    b, rb = streamed.survivors(off, root, -math.inf)
    for name in ("members", "cost", "cost_lo", "cost_up", "side_a", "full_rows"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape, name
    assert len(a) == 0 and ra.reduced_costs.size == 0 and ra.reduced_costs.dtype == rb.reduced_costs.dtype
    assert sc.join_counts == before


def test_a_count_and_a_collection_at_one_threshold_join_once():
    Y = _panel(4, 9)
    sc = streamed.Scorer(np.arange(9), Y, 2)
    root = streamed.stream_root(sc, columns.min_groups(9, 2, 1))
    before = sc.join_counts["join"]
    thr = 0.5
    streamed.count_at(sc, root, thr)
    streamed.survivors(sc, root, thr)
    assert sc.join_counts["join"] == before + 1


def _split_count(n, Q):
    return sum(sum(1 for _ in _splits(G, Q)) for G in _groups(n, Q))


def test_the_joins_limit_counts_groups_not_the_splits_that_reach_them():
    """Every split of every group passes a threshold above every cost, so the join meets each group once per split;
    it holds each group once, and answers at a limit of the groups' number, not the splits'."""
    n, Q = 9, 3
    Y = _panel(5, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    geo = sc.join()
    groups = len(_groups(n, Q))
    assert _split_count(n, Q) > 2 * groups                  # the splits outnumber the groups
    want = set_join.collect(geo, sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9)
    assert want[0].shape[0] == groups
    got = set_join.collect(geo, sc, np.zeros(n), 0.0, 1e12, limit=groups)
    assert got is not None
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert set_join.collect(geo, sc, np.zeros(n), 0.0, 1e12, limit=groups - 1) is None


def test_a_join_stops_at_the_first_group_past_its_limit(monkeypatch):
    """The walk returns as soon as it meets one group more than the limit holds: the first tree pair already holds
    more than two, so the join walks it alone, and stops there with three."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    walks = []
    real = set_join._join
    monkeypatch.setattr(set_join, "_join", lambda *a: walks.append(real(*a)[0]) or real(*a))
    assert set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=2) is None
    assert walks == [3]


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 11), Q=st.integers(1, 3), frac=st.floats(0.0, 1.0),
       off=st.integers(-3, 3))
def test_a_join_answers_exactly_when_its_groups_fit_its_limit(seed, n, Q, frac, off):
    """At any duals, threshold and limit, the collection answers when its groups number at most the limit, with the
    collection an unlimited join gives, and returns None otherwise."""
    Y = _panel(seed, n)
    sc, off_sc = _scorers(Y, Q)
    rng = np.random.default_rng(seed)
    pi = rng.normal(size=n)
    sigma = float(abs(rng.normal()))
    rc, _ = _rc_all(off_sc, pi, sigma)
    thr = float(np.quantile(rc, frac))
    want = set_join.collect(sc.join(), sc, pi, sigma, thr, limit=10 ** 9)
    assert want[0].shape[0] == int(np.sum(rc <= thr))
    limit = max(want[0].shape[0] + off, 0)
    got = set_join.collect(sc.join(), sc, pi, sigma, thr, limit=limit)
    if limit < want[0].shape[0]:
        assert got is None
    else:
        for a, b in zip(want, got):
            assert a.dtype == b.dtype and np.array_equal(a, b)


def test_a_join_past_its_limit_runs_once_for_a_count_and_its_survivors(monkeypatch):
    """A join that does not answer at some duals and threshold is not run again there: the count and the survivors
    after it go to the pass, with one join between them."""
    Y = _panel(3, 10)
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(10, 2, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    thr = float(np.quantile(rc, 0.5))
    monkeypatch.setattr(set_join, "JOIN_LIMIT", 1)
    calls = []
    real = set_join._join_all
    monkeypatch.setattr(set_join, "_join_all", lambda *a: calls.append(a[4]) or real(*a))
    count = streamed.count_at(sc, root, thr)
    a, _ = streamed.survivors(sc, root, thr)
    b, _ = streamed.survivors(off, root, thr)
    assert len(calls) == 1
    assert count == len(a) == int(np.sum(rc <= thr))
    assert np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), qs=st.lists(st.tuples(st.sampled_from(["count", "survivors"]),
                                                         st.sampled_from([0.1, 0.5, 0.9])), min_size=1, max_size=6))
def test_joins_past_their_limit_in_any_order_give_the_pass_answers_and_run_once_a_threshold(seed, qs):
    """Queries in any order at thresholds where the join does not answer: each answer is the pass's, and the join
    runs once for each query whose threshold is not the one before it."""
    n = 9
    Y = _panel(seed, n)
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(n, 2, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    calls = []
    real = set_join._join_all
    with pytest.MonkeyPatch.context() as m:
        m.setattr(set_join, "JOIN_LIMIT", 0)
        m.setattr(set_join, "_join_all", lambda *a: calls.append(a[4]) or real(*a))
        prev, fresh = None, 0
        for kind, frac in qs:
            thr = float(np.quantile(rc, frac))
            want = int(np.sum(rc <= thr))
            fresh += thr != prev
            prev = thr
            if kind == "count":
                assert streamed.count_at(sc, root, thr) == want
            else:
                a, _ = streamed.survivors(sc, root, thr)
                b, _ = streamed.survivors(off, root, thr)
                assert np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)
    assert len(calls) <= fresh


# ---------------------------------------------------------------- the margin, in exact arithmetic

def _exact_cost(Yf, A, B):
    T = len(Yf[0])
    g = [sum(Yf[i][t] for i in A) / len(A) - sum(Yf[i][t] for i in B) / len(B) for t in range(T)]
    m = sum(g) / T
    return sum((x - m) ** 2 for x in g)


def _splits(G, Q):
    seen = set()
    for k in range(1, min(Q, len(G) - 1) + 1):
        for A in itertools.combinations(G, k):
            B = tuple(x for x in G if x not in A)
            if 1 <= len(B) <= Q and (min(A, B), max(A, B)) not in seen:
                seen.add((min(A, B), max(A, B)))
                yield A, B


@pytest.mark.parametrize("kind", ("benign",) + ILL)
def test_the_margin_bounds_every_rounding_against_exact_arithmetic(kind):
    """For every split of every group: the join's computed distance d~ within F_fwd above and F_rev below the
    exact cost; the scorer's cost and lower bound within W_sc of the exact optimum."""
    n, Q = 8, 2
    Y = _panel(6, n, T=16) if kind == "benign" else _ill(kind, 6, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    geo = sc.join()
    b = geo.bounds
    where = {tuple(int(x) for x in geo.mem[i] if x >= 0): i for i in range(geo.mem.shape[0])}
    Yf = [[Fraction(float(v)) for v in row] for row in Y]
    groups = _groups(n, Q)
    cost, lo, up = sc.score(groups)
    for gi, G in enumerate(groups):
        best = None
        for A, B in _splits(G, Q):
            c = _exact_cost(Yf, A, B)
            best = c if best is None or c < best else best
            d = Fraction(set_join._dist(geo.P, where[A], where[B]))
            assert d <= c + Fraction(b.f_fwd) and d >= c - Fraction(b.f_rev), (G, A)
        assert Fraction(lo[gi]) <= best <= Fraction(up[gi])
        assert abs(best - Fraction(cost[gi])) <= Fraction(b.w_sc) and best - Fraction(lo[gi]) <= Fraction(b.w_sc)


@pytest.mark.parametrize("kind", ILL)
def test_every_group_at_its_own_threshold_is_collected(kind):
    """thr equal to a group's rigorous reduced cost keeps it in the pass; the join must emit it. Without the margin
    the shared-factor, parallel and shared-and-level panels lose every such group."""
    n, Q = 9, 2
    Y = _ill(kind, 8, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    geo = sc.join()
    rng = np.random.default_rng(0)
    for trial in range(2):
        pi = rng.uniform(0.0, 1.0, n) * geo.bounds.cmax / Q * trial
        sigma = float(rng.uniform(0.0, 1.0) * geo.bounds.cmax * trial)
        rc, rows = _rc_all(sc, pi, sigma)
        for i in range(0, rows.shape[0], 3):
            got = set_join.collect(geo, sc, pi, sigma, float(rc[i]))
            assert got is not None
            assert columns.column_index(tuple(int(x) for x in rows[i] if x >= 0), n) in set(got[5].tolist())


@settings(max_examples=40, deadline=None)
@given(kind=st.sampled_from(("benign",) + ILL), thr=st.floats(-10.0, 10.0), sigma=st.floats(0.0, 10.0),
       scale=st.floats(1e-3, 1e3), seed=st.integers(0, 1000))
def test_each_margin_covers_every_error_its_derivation_names(kind, thr, sigma, scale, seed):
    """The collection's margin holds a split's forward error, the scorer's error (its lower bound below the exact
    cost) and the reduced cost's rounding; pricing's the larger of the two coordinate errors and the scorer's. The
    exact-arithmetic tests show each term bounds its error; this one, that each is charged."""
    n, Q = 8, 2
    Y = _panel(6, n, T=16) if kind == "benign" else _ill(kind, 6, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    b = sc.join().bounds
    pi = np.random.default_rng(seed).normal(size=n) * b.cmax
    Pi = float(np.sort(np.abs(pi))[::-1][:2 * Q].sum())
    e_rc = 5.01 * sc.gwidth * (b.cmax + sigma + Pi)
    assert b.collect(thr, sigma, pi, sc.gwidth) >= b.f_fwd + b.w_sc + e_rc
    assert b.price(sigma, pi, scale, 1e-9, thr, thr) >= max(b.f_fwd, b.f_rev) + b.w_sc


def test_the_margin_grows_with_the_rounding_of_the_data_not_with_its_spread():
    """A shared path of size 1e8 cancels in the coordinates and multiplies the rounding of the centring, so the
    margin grows a thousandfold and more while the costs stay as they were. A level of 1e9 is removed from each row
    before the coordinates, and its rounding lies along the constant direction, to which the principal directions
    are orthogonal up to rounding: the margin grows, by less."""
    Y = _panel(9, 8, T=16)
    f = np.random.default_rng(9).normal(size=16).cumsum()
    a = streamed.Scorer(np.arange(8), Y, 2).join().bounds
    b = streamed.Scorer(np.arange(8), Y + 1e8 * f[None, :], 2).join().bounds
    c = streamed.Scorer(np.arange(8), Y + 1e9, 2).join().bounds
    assert b.d_err > 1e3 * a.d_err and c.d_err > a.d_err
    z = np.zeros(8)
    assert b.collect(0.0, 0.0, z) > c.collect(0.0, 0.0, z) > a.collect(0.0, 0.0, z)
    assert abs(b.cmax - a.cmax) < 1e-6 * a.cmax


# ---------------------------------------------------------------- the kernels' Python bodies

@pytest.mark.parametrize("wide", [1.0, 1e3])
def test_a_margin_wider_than_the_rigorous_one_changes_no_answer(monkeypatch, wide):
    """The join decides which groups are read, never a value: with any wider margin the collection and both pricing
    modes are the same."""
    n, Q = 10, 2
    Y = _panel(19, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    root = streamed.stream_root(streamed.Scorer(np.arange(n), Y, Q, join=False), columns.min_groups(n, Q, 1))
    geo = sc.join()

    def answers():
        return (set_join.collect(geo, sc, root.pi, root.sigma, 0.4),
                set_join.price(geo, sc, np.zeros(n), 0.0, 1.0, 25, 0.0, 0),
                set_join.price(geo, sc, root.pi * 2.0, 0.05, 1.0, 25, 1e-9, 1))

    want = answers()
    price, collect = set_join.Bounds.price, set_join.Bounds.collect
    monkeypatch.setattr(set_join.Bounds, "price", lambda self, *a: price(self, *a) + wide)
    monkeypatch.setattr(set_join.Bounds, "collect", lambda self, *a: collect(self, *a) + wide)
    got = answers()
    for a, b in zip(want[0], got[0]):
        assert np.array_equal(a, b)
    assert np.array_equal(want[1], got[1]) and np.array_equal(want[2], got[2])


@pytest.mark.parametrize("Q", [2, 3])
def test_a_join_that_outgrows_its_first_buffers_grows_them_in_one_walk(monkeypatch, Q):
    """Buffers of four groups grow as the walk finds more, in the walk itself: each tree pair is walked once, and
    the collection is the one large buffers give, its groups found through several splits held once."""
    Y = _panel(18, 9)
    sc = streamed.Scorer(np.arange(9), Y, Q)
    root = streamed.stream_root(streamed.Scorer(np.arange(9), Y, Q, join=False), columns.min_groups(9, Q, 1))
    want = set_join.collect(sc.join(), sc, root.pi, root.sigma, 0.5)
    monkeypatch.setattr(set_join, "FIRST_CAP", 4)
    walks = []
    real = set_join._join
    monkeypatch.setattr(set_join, "_join", lambda *a: walks.append(1) or real(*a))
    got = set_join.collect(sc.join(), sc, root.pi, root.sigma, 0.5)
    roots = sc.join().sets.roots.size
    assert want[0].shape[0] > 4 and len(walks) == roots * (roots + 1) // 2
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("first", [1, 2, 4])
def test_a_group_met_again_after_the_buffers_grow_is_held_once(monkeypatch, first):
    """Every split of every group passes, so each group is met again after buffers of one, two or four groups have
    doubled past its first meeting: the grown set still holds it, and the join holds every group once."""
    n, Q = 9, 3
    Y = _panel(5, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    want = set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9)
    monkeypatch.setattr(set_join, "FIRST_CAP", first)
    got = set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9)
    assert np.unique(got[0], axis=0).shape[0] == got[0].shape[0] == len(_groups(n, Q))
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_each_kernels_python_body_gives_its_compiled_answer(monkeypatch):
    """Every kernel's Python body gives its compiled answer, on queries that reach each branch: duals of both signs,
    thresholds below zero, three trees, groups found through more than one split, buffers that grow, a probe that
    collides and a join past its limit."""
    n, Q = 9, 3
    Y = _panel(11, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    root = streamed.stream_root(streamed.Scorer(np.arange(n), Y, Q, join=False), columns.min_groups(n, Q, 1))
    mixed = np.random.default_rng(11).normal(size=n) * float(np.abs(root.pi).max())

    def run():
        geo = streamed.Scorer(np.arange(n), Y, Q).join()
        out = ()
        for pi, sigma, thr in ((root.pi, root.sigma, 0.3), (mixed, 0.0, -0.5), (mixed, 0.2, 1.0)):
            out += set_join.collect(geo, sc, pi, sigma, thr)
        with monkeypatch.context() as m:       # buffers of one group, every split passing: growth and collisions
            m.setattr(set_join, "FIRST_CAP", 1)
            out += set_join.collect(geo, sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9)
            out += (set_join.collect(geo, sc, np.zeros(n), 0.0, 1e12, limit=5),)
        with monkeypatch.context() as m:       # a walk margin wide enough to admit values above the bar
            m.setattr(set_join.Bounds, "price", lambda self, *a: 10.0)
            out += (set_join.price(geo, sc, np.zeros(n), 0.0, 1.0, 30, 0.0, 0),)
        out += (set_join.price(geo, sc, root.pi * 3.0, 0.1, 1.0, 20, 1e-9, 1),
                set_join.price(geo, sc, mixed, 0.0, 1.0, 40, 1e-9, 1),
                set_join.price(geo, sc, np.zeros(n), 0.0, 1.0, 7, 0.0, 0),
                set_join.price(geo, sc, np.zeros(n), 0.0, 1.0, 200, 0.0, 0),
                set_join.bound_terms(geo, sc, root.pi, root.sigma), set_join._dist(geo.P, 0, 5))
        return out

    compiled = run()
    for name in ("_join", "_topk", "_merge", "_place", "_rows", "_pointbox", "_boxgap", "_overlap", "_leaf_order",
                 "_node_max", "_neg_sums", "_dist", "_hmax", "_slot", "_rehash", "_grow"):
        monkeypatch.setattr(set_join, name, getattr(set_join, name).py_func)
    for a, b in zip(compiled, run()):
        assert np.array_equal(np.asarray(a), np.asarray(b))



@pytest.mark.parametrize("p, thr, sizes", [(0.0, 1e12, (2, 3, 4, 5, 6)), (1e3, -3e3, (4, 5, 6))])
def test_places_that_all_share_one_slot_give_the_same_collection(monkeypatch, p, thr, sizes):
    """With every place sent to the hash set's first slot, each probe walks the run of slots before it, in the walk,
    after a growth and in a rehash, and the walk holds every group once all the same (the Python bodies, where the
    slot can be replaced). At duals of 1e3 a market and a threshold of -3e3 only groups of four or more pass, so the
    first group held is one the walk meets again through another split."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    pi = np.full(n, p)
    want = set_join.collect(sc.join(), sc, pi, 0.0, thr, limit=10 ** 9)
    for name in ("_join", "_merge", "_place", "_rows", "_pointbox", "_boxgap", "_overlap", "_rehash", "_grow"):
        monkeypatch.setattr(set_join, name, getattr(set_join, name).py_func)
    monkeypatch.setattr(set_join, "_slot", lambda key, mask: 0)
    monkeypatch.setattr(set_join, "FIRST_CAP", 1)
    got = set_join.collect(sc.join(), sc, pi, 0.0, thr, limit=10 ** 9)
    assert got[0].shape[0] == sum(len(list(itertools.combinations(range(n), m))) for m in sizes)
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and np.array_equal(a, b)


# ---------------------------------------------------------------- sharing with the side-means start

def test_the_side_means_start_reads_the_joins_sets_and_tree():
    """The side-means start lists the same nearest sets from the join's geometry as from its own (invariant 12)."""
    n, Q = 10, 3
    Y = _panel(12, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    geo = sc.join()
    X = strata.cost_rows(Y, "ss_res")
    table = sm.set_table(n, Q)
    J1, D1 = sm.nearest_sets(sm.set_coordinates(X, table), table, sm.NEIGHBOURS)
    J2, D2 = sm.nearest_sets_of(geo.sets, sm.NEIGHBOURS)
    assert np.array_equal(J1, J2) and np.array_equal(D1, D2)


# ---------------------------------------------------------------- logging and failures

def test_the_root_logs_how_each_round_was_priced_when_verbose(caplog):
    Y = _panel(13, 9)
    sc = streamed.Scorer(np.arange(9), Y, 2)
    with caplog.at_level(logging.INFO, logger=streamed.logger.name):
        streamed.stream_root(sc, columns.min_groups(9, 2, 1), verbose=True)
    lines = [r.getMessage() for r in caplog.records if "streamed root: round" in r.getMessage()]
    assert lines and all("by the set join" in s for s in lines)


def test_the_join_is_silent_by_default(caplog):
    Y = _panel(14, 9)
    with caplog.at_level(logging.DEBUG):
        sc = streamed.Scorer(np.arange(9), Y, 2)
        root = streamed.stream_root(sc, columns.min_groups(9, 2, 1))
        streamed.survivors(sc, root, 0.1)
    assert not caplog.records


def test_the_geometry_refuses_rows_that_are_not_finite():
    Y = _panel(15, 6)
    Y[2, 3] = np.nan
    with pytest.raises(MlsynthDataError):
        set_join.geometry(Y, 2, streamed.Scorer(np.arange(6), _panel(15, 6), 2, join=False))


@pytest.mark.parametrize("join", [1, "yes", None])
def test_a_scorer_refuses_a_join_flag_that_is_not_a_bool(join):
    with pytest.raises(MlsynthConfigError, match="join"):
        streamed.Scorer(np.arange(6), _panel(17, 6), 2, join=join)


def test_the_join_refuses_a_scorer_of_another_arm():
    Y = _panel(16, 7)
    with pytest.raises(MlsynthConfigError, match="markets"):
        set_join.geometry(Y, 2, streamed.Scorer(np.arange(6), _panel(16, 6), 2, join=False))
