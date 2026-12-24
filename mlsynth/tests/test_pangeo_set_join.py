"""PANGEO's set join (:mod:`.set_join`): the streamed path's passes over every group, answered from the sets' mean
rows by a range join over a k-d tree, with the pass's own scorer deciding every result.

The oracle is the pass itself (:class:`.streamed.Scorer` with ``join=False``): the root LP, the counts, the survivors
and the cutoff come out the same to the last bit, since every group the join emits is scored by the pass's kernel and
the margin keeps every group the pass keeps. The margin is checked against exact rational arithmetic on panels built
to defeat it: a large shared factor, a large level, markets parallel to 1e-7, and markets of very different sizes.
"""
from __future__ import annotations

import collections
import copy
import itertools
import dataclasses
import logging
import math
import pickle
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, example, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import columns, mip, set_join, side_means as sm, strata, streamed


def _own_records(caplog):
    """mlsynth's log records: with an empty cache numba logs its own compilation at DEBUG."""
    return [r for r in caplog.records if r.name.startswith("mlsynth")]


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


def _hash_set(m):
    """Every walk keeps a hash set of the places it has met: no arm's places are few enough for a bit each."""
    m.setattr(set_join, "SET_BITS", 0)


def _one_bit(m):
    """Every walk keeps one bit a place, whatever its limit."""
    m.setattr(set_join, "SET_BITS", 1 << 62)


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


def _places(n, Q):
    return sum(math.comb(n, k) for k in range(2, min(2 * Q, n) + 1))


@pytest.mark.parametrize("n, Q", [(2, 1), (2, 3), (5, 1), (6, 2), (9, 3), (7, 4), (12, 3)])
def test_a_geometry_counts_its_arms_places(n, Q):
    """The places of an arm are its groups of 2 to 2Q markets, the scorer's count."""
    sc = streamed.Scorer(np.arange(n), _panel(3, n), Q)
    assert sc.join().places == len(_groups(n, Q)) == sc.groups == _places(n, Q)


@pytest.mark.parametrize("n, Q", [(2, 1), (9, 3), (12, 2), (11, 3)])
def test_a_geometry_lends_one_clear_bit_array_of_a_bit_a_place_to_one_walk_at_a_time(monkeypatch, n, Q):
    """The array has a 64-bit word for every 64 places, the last one partly used, and every bit clear; it is made at
    the first borrowing and lent again once handed back clear. While it is lent, and where a bit a place does not
    fit, a borrower gets nothing. An array handed back with bits set is let go of, and one whose hand-back never
    ran is not lent again either: the next borrower gets a new one, every bit clear."""
    geo = streamed.Scorer(np.arange(n), _panel(3, n), Q).join()
    assert geo._bits is None
    bits = set_join._borrow(geo, 10 ** 9)
    assert bits is geo._bits and bits.dtype == np.uint64 and bits.shape == (-(-_places(n, Q) // 64),)
    assert not bits.any() and set_join._borrow(geo, 10 ** 9) is None            # lent: the next borrower gets none
    set_join._return(geo, True)
    assert not geo._walking.locked() and set_join._borrow(geo, 10 ** 9) is bits  # handed back clear: the same array
    bits[0] = 1
    set_join._return(geo, False)                                                 # handed back with a bit set
    assert geo._bits is None and not geo._walking.locked()
    second = set_join._borrow(geo, 10 ** 9)
    assert second is geo._bits and second is not bits and second.shape == bits.shape and not second.any()
    second[-1] = 1
    geo._walking.release()                                                       # the hand-back never ran
    third = set_join._borrow(geo, 10 ** 9)
    assert third is geo._bits and third is not second and third.shape == bits.shape and not third.any()
    set_join._return(geo, True)
    assert set_join._borrow(geo, 10 ** 9) is third
    set_join._return(geo, True)
    _hash_set(monkeypatch)
    assert set_join._borrow(geo, 10 ** 9) is None and geo._walking.acquire(blocking=False)   # no fit: nothing lent
    geo._walking.release()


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


@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("none", [False, True])
def test_the_survivors_stage_gives_back_the_joins_bit_array(limit, none):
    """The survivors' collection is a solve's last walk, so the stage gives the bit array back whichever way it is
    answered: by the join, by the pass where the join is past its limit, or with no threshold at all. A query
    after it walks on a new array and gives the pass's answer."""
    Y = _panel(3, 10)
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(10, 2, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    lo, thr, hi = (float(np.quantile(rc, q)) for q in (0.2, 0.5, 0.7))
    geo = sc.join()
    assert streamed.count_at(sc, root, lo) == streamed.count_at(off, root, lo) and geo._bits is not None
    with pytest.MonkeyPatch.context() as m:
        if limit is not None:
            m.setattr(set_join, "JOIN_LIMIT", limit)
        a, _ = streamed.survivors(sc, root, -math.inf if none else thr)
    assert geo._bits is None and not geo._walking.locked()
    b, _ = streamed.survivors(off, root, -math.inf if none else thr)
    assert np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)
    assert (sc.join_counts["fallback"] > 0) == (limit is not None and not none)    # the pass answered: declined
    assert streamed.count_at(sc, root, hi) == streamed.count_at(off, root, hi) and geo._bits is not None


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

def _walk_counter(monkeypatch):
    calls = []
    real = set_join._join_all
    monkeypatch.setattr(set_join, "_join_all", lambda *a: calls.append(a[4]) or real(*a))
    return calls


def test_a_count_past_the_joins_limit_sends_the_thresholds_above_it_to_the_pass_without_a_walk(monkeypatch):
    """A count taken at these duals bounds every collection at a higher threshold from below. Past the join's
    limit, a join there would walk to its limit and return nothing, so the pass answers without it; below the
    counted threshold nothing is known, and the join walks."""
    n = 10
    sc, off = _scorers(_panel(3, n), 2)
    root = streamed.stream_root(off, columns.min_groups(n, 2, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    lo, mid, hi = (float(np.quantile(rc, q)) for q in (0.2, 0.5, 0.8))
    monkeypatch.setattr(set_join, "JOIN_LIMIT", int(np.sum(rc <= mid)) - 1)
    calls = _walk_counter(monkeypatch)
    assert streamed.count_at(sc, root, mid) == int(np.sum(rc <= mid)) and len(calls) == 1     # walked, gave up
    assert streamed.count_at(sc, root, hi) == int(np.sum(rc <= hi)) and len(calls) == 1
    a, _ = streamed.survivors(sc, root, hi)
    b, _ = streamed.survivors(off, root, hi)
    assert len(calls) == 1 and np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)
    joined = sc.join_counts["join"]
    a, _ = streamed.survivors(sc, root, lo)
    b, _ = streamed.survivors(off, root, lo)
    assert len(calls) == 2 and sc.join_counts["join"] == joined + 1
    assert np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)


def _same_pool(a, b):
    for name in ("members", "cost", "cost_lo", "cost_up", "side_a", "full_rows"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name


def _cutoff_case(n=12, seed=3, q=0.9, Q=3):
    sc, off = _scorers(_panel(seed, n), Q)
    root = streamed.stream_root(off, columns.min_groups(n, Q, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    return sc, off, root, rc, Fraction(root.bound) + Fraction(float(np.quantile(rc, q)))


def _tight_room(m, least=60):
    m.setattr(streamed, "CUTOFF_ROOM_LEAST", least)


def _modes(monkeypatch, sc):
    seen = []
    real = sc.run
    monkeypatch.setattr(sc, "run", lambda mode, *a, **k: seen.append(mode) or real(mode, *a, **k))
    return seen


@pytest.mark.parametrize("q", [0.05, 0.9])
def test_the_cutoff_and_its_survivors_take_one_walk_and_no_pass(monkeypatch, q):
    """The streamed path's own sequence, with the join's own limit below the cap as :data:`.set_join.JOIN_LIMIT` is
    below ``max_columns``. One walk, at a threshold a sample of the groups chose, gives the cutoff, its count and its
    survivors, whether the start design's cutoff fits (q = 0.05) or a lower one has to be found (q = 0.9)."""
    sc, off, root, rc, z = _cutoff_case(q=q)
    cap = int(np.sum(rc <= np.quantile(rc, 0.3)))
    _tight_room(monkeypatch)
    monkeypatch.setattr(set_join, "JOIN_LIMIT", 1)
    calls, passes = _walk_counter(monkeypatch), _modes(monkeypatch, sc)
    answered = sc.join_counts["join"]
    cut, count = streamed.cutoff_for(sc, root, z, cap)
    assert sc.join_counts["join"] == answered + 1
    a, ra = streamed.survivors(sc, root, streamed.threshold(root, cut))
    assert len(calls) == 1 and passes == []
    assert (cut == z) == (q == 0.05) and 0 < count == len(a) <= cap
    assert streamed.cutoff_for(off, root, z, cap) == (cut, count)
    b, rb = streamed.survivors(off, root, streamed.threshold(root, cut))
    _same_pool(a, b)
    assert np.array_equal(ra.reduced_costs, rb.reduced_costs)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 12), Q=st.integers(1, 3), cap=st.integers(1, 1500),
       least=st.integers(1, 400), sds=st.sampled_from([0.01, 1.0, 4.0]), at=st.floats(-0.2, 1.2), twins=st.booleans())
def test_the_sampled_cutoff_is_the_pass_cutoff_whatever_the_sample_says(seed, n, Q, cap, least, sds, at, twins):
    """The sample only chooses where the join walks: at any room, any sample size (0.01 deviations: a draw or so),
    any start design cost and with twin markets (equal reduced costs), the cutoff, its count and its survivors are
    the counting pass's."""
    assume(columns.feasible(n, Q, 1))
    Y = _panel(seed, n)
    if twins:
        Y[1::2] = Y[0::2][: Y[1::2].shape[0]]
    sc, off = _scorers(Y, Q)
    root = streamed.stream_root(off, columns.min_groups(n, Q, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    z = Fraction(root.bound) + Fraction(float(np.quantile(rc, min(max(at, 0.0), 1.0)))) + (at > 1.0)
    with pytest.MonkeyPatch.context() as m:
        _tight_room(m, least)
        m.setattr(streamed, "CUTOFF_DEVIATIONS", sds)
        cut, count = streamed.cutoff_for(sc, root, z, cap)
    assert (cut, count) == streamed.cutoff_for(off, root, z, cap)
    thr = streamed.threshold(root, cut) if count else -np.inf
    a, _ = streamed.survivors(sc, root, thr)
    b, _ = streamed.survivors(off, root, thr)
    _same_pool(a, b)


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_a_sample_that_misses_sends_the_cutoff_to_one_pass(monkeypatch, share):
    """A threshold estimated too low (the join returns no more groups than the cap) or too high (it walks past its
    limit) settles nothing: one counting pass gives the cutoff."""
    sc, off, root, rc, z = _cutoff_case()
    cap = int(np.sum(rc <= np.quantile(rc, 0.3)))
    _tight_room(monkeypatch)
    monkeypatch.setattr(streamed, "_walk_at", lambda *a, **k: float(np.quantile(rc, 0.85 * share)))
    passes = _modes(monkeypatch, sc)
    got = streamed.cutoff_for(sc, root, z, cap)
    assert passes == [3] and got == streamed.cutoff_for(off, root, z, cap)


def test_no_cutoff_fits_when_more_groups_than_the_cap_lie_at_the_bound(monkeypatch):
    """Twin markets give more groups at reduced cost zero or below than the cap: (L, 0), from the join alone."""
    Y = _panel(5, 10)
    Y[1::2] = Y[0::2]
    sc, off = _scorers(Y, 2)
    root = streamed.stream_root(off, columns.min_groups(10, 2, 1))
    z = Fraction(root.bound) + 5
    _tight_room(monkeypatch, 10 ** 6)
    passes = _modes(monkeypatch, sc)
    assert streamed.cutoff_for(sc, root, z, 3) == (Fraction(root.bound), 0) == streamed.cutoff_for(off, root, z, 3)
    assert passes == []


@settings(max_examples=30, deadline=None)
@given(n=st.integers(2, 14), m=st.integers(2, 8), rows=st.integers(0, 60), seed=st.integers(0, 10_000))
def test_the_drawn_groups_are_ascending_distinct_markets(n, m, rows, seed):
    assume(m <= n)
    R = streamed._draw_groups(np.random.default_rng(seed), n, m, rows)
    assert R.shape == (rows, m) and np.all(np.diff(R, axis=1) > 0)
    assert rows == 0 or (R.min() >= 0 and R.max() < n)


@pytest.mark.parametrize("n, m", [(6, 2), (6, 3), (6, 5), (5, 5)])
def test_the_drawn_groups_are_uniform_over_the_groups_of_a_size(n, m):
    """Pearson's chi-square over the C(n, m) groups, below the mean by no less and above it by no more than six
    standard deviations."""
    N = 40_000
    R = streamed._draw_groups(np.random.default_rng(0), n, m, N)
    cells = math.comb(n, m)
    got = np.array(list(collections.Counter(map(tuple, R)).values()))
    assert got.size == cells
    chi2 = float(np.sum((got - N / cells) ** 2) / (N / cells))
    assert chi2 <= cells - 1 + 6 * math.sqrt(2 * (cells - 1))


def test_the_sample_estimates_the_count_within_its_deviations():
    """At the draws :func:`.streamed._draws` asks for, the estimated count at the threshold chosen is within the
    join's room on each of 20 panels: above the cap, at most the limit."""
    for seed in range(20):
        sc, _, root, rc, z = _cutoff_case(n=14, seed=seed)
        cap, limit = rc.size // 3, rc.size // 3 + rc.size // 5
        thr = streamed._walk_at(sc, root, z, cap, limit)
        assert cap < int(np.sum(rc <= thr)) <= limit


def test_the_cutoff_draws_from_its_own_stream(monkeypatch):
    """The sample touches no global random state, and two calls choose the same threshold."""
    sc, _, root, rc, z = _cutoff_case()
    np.random.seed(7)
    want = np.random.random()
    np.random.seed(7)
    a = streamed._walk_at(sc, root, z, 100, 160)
    assert np.random.random() == want and streamed._walk_at(sc, root, z, 100, 160) == a


@pytest.mark.parametrize("below", [Fraction(0), Fraction(1, 10)])
def test_a_start_design_at_or_below_the_bound_has_its_own_cutoff_alone(below):
    """Rounding can put the start design's cost at L or under it: its cutoff is kept when its groups fit the cap."""
    sc, off, root, rc, _ = _cutoff_case()
    z = Fraction(root.bound) - below
    want = int(np.sum(rc <= streamed.threshold(root, z)))
    for s in (sc, off):
        assert streamed.cutoff_for(s, root, z, 10 ** 6) == (z, want)


def test_a_first_draw_settles_a_start_design_whose_groups_fit(monkeypatch):
    """Far under the limit, a sixteenth of the draws is enough and the join walks at the start design's threshold;
    past it, every draw is taken. The scorer keeps what it drew, so the second walk draws the rest alone."""
    sc, _, root, rc, z = _cutoff_case(n=14)
    low = Fraction(root.bound) + Fraction(float(np.quantile(rc, 0.01)))
    shares = []
    real = streamed._sampled
    monkeypatch.setattr(streamed, "_sampled", lambda s, r, g, share: shares.append(share) or real(s, r, g, share))
    cap, limit = rc.size // 2, rc.size // 2 + rc.size // 20
    assert streamed._walk_at(sc, root, low, cap, limit) == streamed.threshold(root, low)
    full = streamed._draws(rc.size, cap, limit) / rc.size
    assert shares == [streamed.CUTOFF_FIRST * full]
    assert streamed._walk_at(sc, root, z, cap, limit) < streamed.threshold(root, z)
    assert shares[1:] == [full]


def test_two_fits_of_one_arm_draw_the_same_groups():
    """The draws come from one seeded stream, so two fits of an arm walk at the same threshold: scorers made apart
    draw the same reduced costs, in the first share and in the whole."""
    sc, _, root, rc, z = _cutoff_case(n=14)
    twin = _cutoff_case(n=14)[0]
    cap, limit = rc.size // 2, rc.size // 2 + rc.size // 20
    one, two = (streamed.draws_for(s, root, cap, limit) for s in (sc, twin))
    assert one is not two
    for a, b in ((one.first(), two.first()), (one.full(), two.full())):
        assert a[0].size and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert streamed._walk_at(sc, root, z, cap, limit) == streamed._walk_at(twin, root, z, cap, limit)


@pytest.mark.parametrize("groups, cap, limit", [(625_173_736, 20_000_000, 21_000_000), (56_048_997, 20_000_000,
                                                 21_000_000), (10_000, 100, 101), (500, 3, 400)])
def test_the_draws_hold_the_count_inside_the_room(groups, cap, limit):
    """At the middle of the room, CUTOFF_DEVIATIONS deviations of the draws expected at or below the threshold are
    at most half the room's share of them; one draw in a hundred fewer would not be enough."""
    middle, half, d = 0.5 * (cap + limit), 0.5 * (limit - cap), streamed.CUTOFF_DEVIATIONS
    N = streamed._draws(groups, cap, limit)
    for draws, ok in ((N, True), (0.99 * N - 1, False)):
        hits = max(draws, 0.0) * middle / groups
        assert (d * math.sqrt(hits) <= hits * half / middle * (1 + 1e-12)) == ok or (not ok and hits == 0.0)


@pytest.mark.parametrize("share, calls, clipped", [(0.5, 1, True), (0.97, 2, True), (1.5, 2, False)])
def test_what_a_sample_says_decides_where_the_join_walks(monkeypatch, share, calls, clipped):
    """A sample whose count at the start design's threshold is a clear half of the limit settles it at once; one
    within its own deviations of the limit asks for every draw; and the walk never passes the start design's
    threshold, whatever quantile the sample gives."""
    sc, _, root, rc, z = _cutoff_case()
    top, cap, limit = streamed.threshold(root, z), rc.size // 2, rc.size // 2 + 20
    N = 4000
    hits = int(share * limit / sc.groups * N)
    fake = np.concatenate([np.linspace(top - 2.0, top, hits), np.linspace(top + 1.0, top + 2.0, N - hits)])
    seen = []
    monkeypatch.setattr(streamed, "_sampled",
                        lambda *a: seen.append(1) or (fake, np.arange(1, N + 1) * (sc.groups / N)))
    thr = streamed._walk_at(sc, root, z, cap, limit)
    assert len(seen) == calls and (thr == top if share == 0.5 or share < 0.97 else thr <= top)
    assert clipped or thr < top


def test_a_draw_stands_for_its_sizes_groups():
    """The estimated counts end at the arm's groups, and each size's draws stand for that size's groups."""
    sc, _, root, rc, _ = _cutoff_case()
    got, below = streamed._sampled(sc, root, np.random.default_rng(0), 0.05)
    assert np.all(np.diff(got) >= 0) and below[-1] == pytest.approx(sc.groups)
    assert np.isin(got, rc).all()


def test_no_group_is_drawn_where_the_join_can_hold_them_all(monkeypatch):
    sc, _, root, rc, z = _cutoff_case()
    monkeypatch.setattr(streamed, "_draw_groups", lambda *a: pytest.fail("drawn"))
    assert streamed._walk_at(sc, root, z, 10, rc.size) == streamed.threshold(root, z)


def test_the_cutoffs_sample_is_logged_only_when_verbose(caplog, monkeypatch):
    sc, off, root, rc, z = _cutoff_case()
    cap = int(np.sum(rc <= np.quantile(rc, 0.3)))
    _tight_room(monkeypatch)
    with caplog.at_level(logging.DEBUG):
        streamed.cutoff_for(sc, root, z, cap)
    assert not _own_records(caplog)
    with caplog.at_level(logging.INFO):
        cut, count = streamed.cutoff_for(sc, root, z, cap, verbose=True)
        streamed.cutoff_for(off, root, z, cap, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name == streamed.__name__]
    assert lines[0].startswith("cutoff: ") and "groups drawn" in lines[0]
    assert lines[1].startswith("cutoff: ") and f"{count} groups" in lines[1] and "the set join" in lines[1]
    assert lines[2].startswith("cutoff: ") and f"{count} groups" in lines[2] and "the pass" in lines[2]
    assert len(lines) == 3


def test_a_count_shows_a_collection_past_the_limit_only_from_a_threshold_at_or_below_it(monkeypatch):
    """The counts kept at the root's duals: one above the limit, at the threshold asked or below it, shows the
    collection past the limit; a count equal to the limit, a count at a higher threshold, and counts kept at other
    duals show nothing."""
    n = 8
    sc = streamed.Scorer(np.arange(n), _panel(7, n), 2)
    root = streamed.stream_root(sc, columns.min_groups(n, 2, 1))
    monkeypatch.setattr(set_join, "JOIN_LIMIT", 5)
    assert streamed._past_limit(sc, root, 9.0) is None                       # no count kept at all
    streamed._counts(sc, root).update({2.5: 11, 1.0: 5, 2.0: 9})
    assert [streamed._past_limit(sc, root, t) for t in (0.5, 1.0, 1.5, 2.0, 3.0)] == \
        [None, None, None, (2.0, 9), (2.0, 9)]
    kept = sc._counted
    other = dataclasses.replace(root, sigma=root.sigma + 1.0)
    assert streamed._past_limit(sc, other, 3.0) is None and sc._counted is kept


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), share=st.floats(0.0, 1.0),
       qs=st.lists(st.tuples(st.sampled_from(["count", "survivors"]), st.sampled_from([0.1, 0.3, 0.5, 0.7, 0.9])),
                   min_size=1, max_size=8))
def test_queries_in_any_order_at_any_limit_walk_only_where_no_count_or_kept_answer_settles_it(seed, share, qs):
    """Counts and survivors in any order at any limit: each answer is the pass's, and the join walks exactly at the
    queries that neither the answer kept from the query before nor a count at or below their threshold settles."""
    n = 9
    sc, off = _scorers(_panel(seed, n), 2)
    geo = sc.join()
    root = streamed.stream_root(off, columns.min_groups(n, 2, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    limit = int(share * rc.size)
    within = {f: int(_walk_rows(geo, sc, root.pi, root.sigma, float(np.quantile(rc, f)))[0][0].size)
              for f in {f for _, f in qs}}
    calls = []
    real = set_join._join_all
    walks, counted, kept = 0, {}, None            # the model: walks so far, the pass's counts, the answer kept
    with pytest.MonkeyPatch.context() as m:
        m.setattr(set_join, "JOIN_LIMIT", limit)
        m.setattr(set_join, "_join_all", lambda *a: calls.append(a[4]) or real(*a))
        for kind, f in qs:
            thr = float(np.quantile(rc, f))
            want = int(np.sum(rc <= thr))
            if kept is not None and kept[0] == thr:
                answered = kept[1]
            elif any(c > limit for e, c in counted.items() if e <= thr):
                answered = False
            else:
                walks += 1
                answered = within[f] <= limit
                kept = (thr, answered)
            if not answered:
                counted[thr] = want
            if kind == "count":
                assert streamed.count_at(sc, root, thr) == want
            else:
                a, _ = streamed.survivors(sc, root, thr)
                b, _ = streamed.survivors(off, root, thr)
                assert np.array_equal(a.full_rows, b.full_rows) and np.array_equal(a.cost, b.cost)
                if answered:
                    kept = None                    # the pool took the collection
            assert len(calls) == walks, (kind, f)


def test_a_join_not_walked_logs_the_count_that_settled_it(caplog, monkeypatch):
    n = 10
    sc, off = _scorers(_panel(3, n), 2)
    root = streamed.stream_root(off, columns.min_groups(n, 2, 1))
    rc, _ = _rc_all(off, root.pi, root.sigma)
    mid, hi = (float(np.quantile(rc, q)) for q in (0.5, 0.8))
    limit = int(np.sum(rc <= mid)) - 1
    monkeypatch.setattr(set_join, "JOIN_LIMIT", limit)
    streamed.count_at(sc, root, mid)
    with caplog.at_level(logging.DEBUG):
        streamed.count_at(sc, root, hi)
    assert not _own_records(caplog)
    hi2 = float(np.quantile(rc, 0.9))
    with caplog.at_level(logging.INFO):
        streamed.count_at(sc, root, hi2, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name == streamed.__name__]
    assert len(lines) == 1 and lines[0].startswith("set join: not walked")
    assert f"{limit + 1} groups" in lines[0] and f"limit of {limit}" in lines[0] and "the pass answers" in lines[0]
    assert not [r for r in caplog.records if r.name == set_join.logger.name]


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


@pytest.mark.parametrize("force", [_hash_set, _one_bit])
@pytest.mark.parametrize("Q", [2, 3])
def test_a_join_that_outgrows_its_first_buffers_grows_them_in_one_walk(monkeypatch, Q, force):
    """Buffers of four groups grow as the walk finds more, in the walk itself: each tree pair is walked once, and
    the collection is the one large buffers give, its groups found through several splits held once."""
    Y = _panel(18, 9)
    sc = streamed.Scorer(np.arange(9), Y, Q)
    root = streamed.stream_root(streamed.Scorer(np.arange(9), Y, Q, join=False), columns.min_groups(9, Q, 1))
    want = set_join.collect(sc.join(), sc, root.pi, root.sigma, 0.5)
    monkeypatch.setattr(set_join, "FIRST_CAP", 4)
    force(monkeypatch)
    walks = []
    real = set_join._join
    monkeypatch.setattr(set_join, "_join", lambda *a: walks.append(1) or real(*a))
    got = set_join.collect(sc.join(), sc, root.pi, root.sigma, 0.5)
    roots = sc.join().sets.roots.size
    assert want[0].shape[0] > 4 and len(walks) == roots * (roots + 1) // 2
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("force", [_hash_set, _one_bit])
@pytest.mark.parametrize("first", [1, 2, 4])
def test_a_group_met_again_after_the_buffers_grow_is_held_once(monkeypatch, first, force):
    """Every split of every group passes, so each group is met again after buffers of one, two or four groups have
    doubled past its first meeting: the grown hash set still holds it, as its bit does, and the join holds every
    group once."""
    n, Q = 9, 3
    Y = _panel(5, n)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    want = set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9)
    monkeypatch.setattr(set_join, "FIRST_CAP", first)
    force(monkeypatch)
    got = set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9)
    assert np.unique(got[0], axis=0).shape[0] == got[0].shape[0] == len(_groups(n, Q))
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_each_kernels_python_body_gives_its_compiled_answer(monkeypatch):
    """Every kernel's Python body gives its compiled answer, on queries that reach each branch, with a hash set of
    the places met and with one bit a place: duals of both signs, thresholds below zero, three trees, groups found
    through more than one split, buffers that grow, a probe that collides, a join past its limit, and each tree
    pair's counts."""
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
        for thr, limit in ((0.3, 10 ** 9), (1e12, 40)):   # each tree pair's counts, to the walk's end and to its stop
            out += (np.array([_counts(w) + (-1 if w.probes is None else w.probes,)
                              for w in _walk_rows(geo, sc, root.pi, root.sigma, thr, limit)[1]]),)
        out += (set_join.price(geo, sc, root.pi * 3.0, 0.1, 1.0, 20, 1e-9, 1),
                set_join.price(geo, sc, mixed, 0.0, 1.0, 40, 1e-9, 1),
                set_join.price(geo, sc, np.zeros(n), 0.0, 1.0, 7, 0.0, 0),
                set_join.price(geo, sc, np.zeros(n), 0.0, 1.0, 200, 0.0, 0),
                set_join.bound_terms(geo, sc, root.pi, root.sigma), set_join._dist(geo.P, 0, 5))
        return out

    def both():
        out = ()
        for force in (_hash_set, _one_bit):
            with monkeypatch.context() as m:
                force(m)
                out += run()
        return out

    compiled = both()
    for name in ("_join", "_topk", "_merge", "_place", "_rows", "_pointbox", "_boxgap", "_overlap", "_leaf_order",
                 "_node_max", "_neg_sums", "_dist", "_hmax", "_slot", "_rehash", "_grow", "_tally", "_clear"):
        monkeypatch.setattr(set_join, name, getattr(set_join, name).py_func)
    for a, b in zip(compiled, both()):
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
    _hash_set(monkeypatch)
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


# ---------------------------------------------------------------- the hash set: where a place rests, the walk's work

def _rests(keys, size):
    """How many slots past its first each of ``keys`` rests in a hash set of ``size`` slots that holds them all
    (:func:`.set_join._rehash`): what a lookup of it reads beyond its first slot."""
    keys = np.asarray(keys, np.int64)
    tab = set_join._rehash(keys, keys.size, size)
    at = np.flatnonzero(tab >= 0)
    assert at.size == keys.size and set(tab[at].tolist()) == set(keys.tolist())
    home = np.array([set_join._slot(int(k), size - 1) for k in tab[at]], np.int64)
    return (at - home) % size


@pytest.mark.parametrize("bits", [10, 14, 17])
def test_places_a_table_size_apart_rest_near_their_first_slots(bits):
    """Two runs of consecutive places a table size apart, a quarter of the slots each: what the set holds once a
    walk's places span more than its slots (an arm's 5- and 6-market groups fill stretches of the enumeration many
    times the set's size). Slots drawn at random leave a place 0.5 slots from its first at this load; a slot that
    kept consecutive places in consecutive slots left each an eighth of the table from it, 16,384 slots at 2^17."""
    size = 1 << bits
    run = np.arange(size // 4)
    rest = _rests(np.concatenate([run, size + run]), size)
    assert rest.mean() <= 1.0 and rest.max() <= 64


@settings(max_examples=150, deadline=None)
@given(bits=st.integers(10, 13), base=st.integers(0, 2 ** 45),
       runs=st.lists(st.tuples(st.integers(0, 7), st.integers(0, 2 ** 13), st.integers(1, 2 ** 11)),
                     min_size=1, max_size=6))
@example(bits=10, base=0, runs=[(0, 0, 256), (1, 0, 256)])        # two runs a table size apart
@example(bits=12, base=2 ** 40, runs=[(j, 0, 300) for j in range(6)])
def test_runs_of_consecutive_places_rest_near_their_first_slots(bits, base, runs):
    """A set at most half full of runs of consecutive places, wherever they start and however many table sizes
    apart: a place rests two slots from its first at most on average (random slots give 0.5 at half full, and never
    more than 0.96 in 50,000 draws of 512 places in 1,024 slots)."""
    size = 1 << bits
    keys = np.unique(np.concatenate([base + b * size + o + np.arange(m) for b, o, m in runs]))[:size // 2]
    assume(keys.size >= 64)
    assert _rests(keys, size).mean() <= 2.0


@pytest.mark.parametrize("bits", [8, 16, 24])
def test_places_that_share_their_low_bits_start_in_different_slots(bits):
    """A place and the places a whole number of table sizes above it share their low bits; 4,096 such pairs share a
    first slot about as often as two random slots would (16 times in 4,096 slots of 256, 0.06 in the larger
    tables), not every time."""
    size = 1 << bits
    k = np.arange(4096, dtype=np.int64) * 7919
    first = np.array([[set_join._slot(int(x + j * size), size - 1) for x in k] for j in (0, 1, 2, 5, 1 << 20)])
    assert int(np.sum(first[1:] == first[0])) <= 4 * 4 * 4096 // size + 8


@settings(max_examples=300, deadline=None)
@given(key=st.integers(0, 2 ** 63 - 1), bits=st.integers(0, 40))
def test_a_slot_lies_in_its_table_and_the_python_body_gives_the_compiled_one(key, bits):
    """A place's first slot is one of the table's, the same from the Python body as from the compiled one, and the
    Python body raises no overflow warning on the way (its products wrap as the compiled ones do)."""
    mask = (1 << bits) - 1
    a = set_join._slot(key, mask)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = set_join._slot.py_func(key, mask)
    assert 0 <= int(a) <= mask and int(a) == int(b)


def _walk_rows(geo, sc, pi, sigma, thr, limit=10 ** 9):
    """:func:`.set_join.collect`'s walk at these duals and threshold: what it returns, and each tree pair's work."""
    pi = np.asarray(pi, dtype=float)
    W, Wn, od = geo.weights(pi)
    marg = geo.bounds.collect(float(thr), float(sigma), pi, sc.gwidth)
    rows = []
    got = set_join._join_all(geo, W, Wn, od, float(thr) + float(sigma), marg, limit, rows.append)
    return got, rows


def _counts(w):
    """A tree pair's counts apart from the slots its hash set read (None with one bit a place)."""
    return (w.node_pairs, w.cut, w.compared, w.within, w.new, w.repeats, w.held, int(w.stopped))


def test_a_walk_whose_places_outgrow_its_hash_set_reads_about_a_slot_a_lookup(monkeypatch):
    """24 markets in halves of at most two (12,926 groups), every split within the line, first buffers of four
    groups: the set is rebuilt at each doubling, and until the last its slots number fewer than the places it draws
    from. A lookup reads under two slots past its first (0.6 measured; 29 when consecutive places kept consecutive
    slots)."""
    n, Q = 24, 2
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    monkeypatch.setattr(set_join, "FIRST_CAP", 4)
    _hash_set(monkeypatch)
    got, rows = _walk_rows(sc.join(), sc, np.zeros(n), 0.0, 1e12)
    within = sum(w.within for w in rows)
    assert got[0].size == len(_groups(n, Q)) and within == _split_count(n, Q)
    assert sum(w.probes for w in rows) <= 2 * within


def test_a_walk_counts_its_node_pairs_its_set_pairs_and_its_groups():
    """A line above every cost: each tree pair's walk compares every disjoint pair of its sets and finds each
    within the line, a group is new once and met before at each further split, and no box is cut. A line below
    every cost: each walk pops its two roots, cuts them, and compares nothing."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    got, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, 1e12)
    assert [w.sizes for w in rows] == [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]
    by = {}
    for G in _groups(n, Q):
        for A, B in _splits(G, Q):
            key = tuple(sorted((len(A), len(B))))
            by[key] = by.get(key, 0) + 1
    assert [w.compared for w in rows] == [w.within for w in rows] == [by[w.sizes] for w in rows]
    assert sum(w.new for w in rows) == got[0].size == len(_groups(n, Q))
    assert all(w.within == w.new + w.repeats and w.cut == 0 and w.node_pairs >= 1 and not w.stopped for w in rows)
    assert [w.held for w in rows] == np.cumsum([w.new for w in rows]).tolist()
    assert rows[0].repeats == 0 and rows[1].repeats == 2 * math.comb(n, 3)      # a triple has three splits
    assert all(w.seconds >= 0.0 for w in rows)
    none, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, -1e12)
    assert none[0].size == 0 and len(rows) == 6
    assert all(_counts(w) == (1, 1, 0, 0, 0, 0, 0, 0) for w in rows)


@pytest.mark.parametrize("limit, sizes", [(5, (1, 1)), (455, (3, 3))])
def test_a_walk_past_its_limit_reports_the_tree_pair_it_stopped_in(limit, sizes):
    """Past its limit the walk ends in the tree pair that met one group too many: that row is the last, it holds
    the limit's groups, and the pair that did not fit is within the line without being new or met before."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    got, rows = _walk_rows(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit)
    assert got is None and rows[-1].sizes == sizes and rows[-1].stopped and rows[-1].held == limit
    assert not any(w.stopped for w in rows[:-1]) and sum(w.new for w in rows) == limit
    assert rows[-1].within == rows[-1].new + rows[-1].repeats + 1
    assert all(w.within == w.new + w.repeats for w in rows[:-1])


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(2, 11), Q=st.integers(1, 3), frac=st.floats(-0.2, 1.2),
       first=st.sampled_from([1, 2, 4, 64, 1 << 16]), off=st.integers(-3, 3), bit=st.booleans())
def test_a_walks_counts_add_up_at_any_line_first_buffers_and_limit(seed, n, Q, frac, first, off, bit):
    """Whatever the line, the first buffers, the limit and what the walk keeps of the places it has met (a hash set
    or one bit each): a tree pair's set pairs within the line are its new
    groups and those met before (and, where it stopped, the one that did not fit), it compares at least those, cuts
    at most the node pairs it pops, and holds what the walks so far found new; the walk stops exactly when the
    groups within the line outnumber the limit, and otherwise returns as many places as it found new."""
    sc = streamed.Scorer(np.arange(n), _panel(seed, n), Q)
    geo = sc.join()
    rc, _ = _rc_all(sc, np.zeros(n), 0.0)
    thr = float(rc.min() - 1.0 if frac < 0 else rc.max() + 1.0 if frac > 1 else np.quantile(rc, frac))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(set_join, "FIRST_CAP", first)
        (_one_bit if bit else _hash_set)(m)
        whole, every = _walk_rows(geo, sc, np.zeros(n), 0.0, thr)
        total = int(whole[0].size)
        limit = max(total + off, 0)
        got, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, thr, limit)
    trees = geo.sets.roots.size
    assert len(every) == trees * (trees + 1) // 2 and sum(w.new for w in every) == total >= int(np.sum(rc <= thr))
    assert (got is None) == (total > limit) == rows[-1].stopped
    assert not any(w.stopped for w in rows[:-1]) and not any(w.stopped for w in every)
    for walked in (every, rows):
        held = 0
        for w in walked:
            held += w.new
            assert w.within == w.new + w.repeats + int(w.stopped) and w.compared >= w.within
            assert 1 <= w.node_pairs and 0 <= w.cut <= w.node_pairs and w.held == held
            assert w.probes is None if bit else w.probes >= 0
    same = len(rows) - 1 if got is None else len(rows)
    assert [_counts(w) for w in rows[:same]] == [_counts(w) for w in every[:same]]
    assert [w.probes for w in rows[:same]] == [w.probes for w in every[:same]]
    if got is None:
        assert rows[-1].held == limit
    else:
        assert len(rows) == len(every) and np.array_equal(got[0], whole[0])


def test_a_walk_counts_the_slots_its_lookups_read_past_their_first(monkeypatch):
    """With every place sent to the first slot (the Python bodies, where the slot can be replaced) the set holds
    its places in the order the walk met them. A lookup of a group reads the slots before its own, at its first
    meeting and at each split after it, and a group that arrives at full buffers is placed again after they grow,
    past every slot held."""
    n, Q = 7, 2
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    for name in ("_join", "_merge", "_place", "_rows", "_pointbox", "_boxgap", "_overlap", "_rehash", "_grow",
                 "_tally"):
        monkeypatch.setattr(set_join, name, getattr(set_join, name).py_func)
    monkeypatch.setattr(set_join, "_slot", lambda key, mask: 0)
    monkeypatch.setattr(set_join, "FIRST_CAP", 1)
    _hash_set(monkeypatch)
    met = []
    real = set_join._join
    monkeypatch.setattr(set_join, "_join", lambda *a: met.append(real(*a)) or met[-1])
    got, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, 1e12)
    nout, oi = met[-1][0], met[-1][1]
    groups = _groups(n, Q)
    assert nout == len(groups) == got[0].size
    order = {int(place): i for i, place in enumerate(oi[:nout])}
    lookups = sum(order[place] * sum(1 for _ in _splits(G, Q)) for place, G in enumerate(groups))
    regrown = sum(1 << j for j in range(nout.bit_length()) if (1 << j) < nout)
    assert sum(w.probes for w in rows) == lookups + regrown


def _walk_silent(geo, sc, pi, sigma, thr, limit=10 ** 9):
    """:func:`.set_join.collect`'s walk at these duals and threshold with no report asked."""
    pi = np.asarray(pi, dtype=float)
    W, Wn, od = geo.weights(pi)
    marg = geo.bounds.collect(float(thr), float(sigma), pi, sc.gwidth)
    return set_join._join_all(geo, W, Wn, od, float(thr) + float(sigma), marg, limit)


@pytest.mark.parametrize("force", [_hash_set, _one_bit])
def test_a_walk_nobody_asked_to_report_keeps_no_counts(monkeypatch, force):
    """With no report a walk hands its kernel no work array: the kernel compiled for that call has no counter in
    it, so a silent collection costs what it cost before a walk could report (1.000 of the seconds, against 1.02
    with the counts kept, on a 60-market arm's walks of 0.2 and 0.5 s). With a report each tree pair's walk gets
    an array of its own."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    force(monkeypatch)
    seen = []
    real = set_join._join
    monkeypatch.setattr(set_join, "_join", lambda *a: seen.append(a[-1]) or real(*a))
    silent = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    assert len(seen) == 6 and all(w is None for w in seen)
    del seen[:]
    told, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, 1e12)
    assert len(seen) == 6 and all(isinstance(w, np.ndarray) and w.dtype == np.int64 and w.shape == (len(set_join.WORK),)
                                  for w in seen)
    assert [tuple(int(x) for x in w) for w in seen] == [(r.node_pairs, r.cut, r.compared, r.within, r.repeats,
                                                          r.probes or 0) for r in rows]
    assert all((r.probes is None) == (force is _one_bit) for r in rows)
    assert np.array_equal(silent[0], told[0]) and np.array_equal(silent[1], told[1])


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(2, 11), Q=st.integers(1, 3), frac=st.floats(-0.2, 1.2),
       first=st.sampled_from([1, 2, 4, 64, 1 << 16]), off=st.integers(-3, 3), bit=st.booleans())
def test_a_walk_holds_the_same_groups_whether_or_not_it_reports(seed, n, Q, frac, first, off, bit):
    """Whatever the line, the first buffers, the limit and what the walk keeps of the places it has met, a walk that
    keeps no counts returns what the walk that reports returns: the same places and rows, and nothing exactly when
    the other returns nothing."""
    sc = streamed.Scorer(np.arange(n), _panel(seed, n), Q)
    geo = sc.join()
    rc, _ = _rc_all(sc, np.zeros(n), 0.0)
    thr = float(rc.min() - 1.0 if frac < 0 else rc.max() + 1.0 if frac > 1 else np.quantile(rc, frac))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(set_join, "FIRST_CAP", first)
        (_one_bit if bit else _hash_set)(m)
        whole = _walk_silent(geo, sc, np.zeros(n), 0.0, thr)
        limit = max(int(whole[0].size) + off, 0)
        quiet = _walk_silent(geo, sc, np.zeros(n), 0.0, thr, limit)
        told, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, thr, limit)
    assert (quiet is None) == (told is None) == rows[-1].stopped
    if quiet is not None:
        assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(quiet, told))
        assert np.array_equal(quiet[0], whole[0])


# ---------------------------------------------------------------- the places a walk has met: one bit each

def _structures(monkeypatch):
    """What each call of the walk's kernel was handed to keep the places it meets: (hash set, bit array), one of
    them None."""
    seen = []
    real = set_join._join
    monkeypatch.setattr(set_join, "_join", lambda *a: seen.append((a[22], a[23])) or real(*a))
    return seen


@settings(max_examples=300, deadline=None)
@given(places=st.integers(1, 2 ** 40), limit=st.integers(0, 2 ** 26), first=st.sampled_from([1, 3, 4, 1 << 16]))
@example(places=2 ** 31, limit=1 << 24, first=1 << 16)
@example(places=2 ** 31 + 1, limit=1 << 24, first=1 << 16)
@example(places=128 * 4, limit=0, first=3)
@example(places=128 * 4 + 1, limit=0, first=3)
def test_one_bit_a_place_fits_exactly_where_its_words_do_not_outnumber_the_hash_sets_slots(places, limit, first):
    """A hash set that holds a walk's limit of groups has two slots a group at the least, and never fewer than
    twice the first buffers: one bit a place fits exactly when its 64-bit words number no more than those slots."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(set_join, "FIRST_CAP", first)
        fits = set_join._one_bit_fits(places, limit)
    cap = 1 << max(first - 1, 0).bit_length()
    assert fits == ((places + 63) // 64 <= 2 * max(limit, cap))


@pytest.mark.parametrize("Q, n", [(2, 476), (3, 108), (4, 57)])
def test_the_default_limit_keeps_one_bit_a_place_up_to_108_markets_in_halves_of_three(Q, n):
    """At the default limit a bit array is at most 268 MB (2^28 bytes), the hash set's size there: arms of up to
    476, 108 and 57 markets in halves of at most two, three and four."""
    assert set_join._one_bit_fits(_places(n, Q), set_join.JOIN_LIMIT)
    assert not set_join._one_bit_fits(_places(n + 1, Q), set_join.JOIN_LIMIT)
    assert _places(n, Q) <= 2 ** 31 < _places(n + 1, Q)


def test_a_walk_keeps_one_bit_a_place_where_they_fit_and_a_hash_set_where_they_do_not(monkeypatch):
    """On a small arm every walk is handed the geometry's bit array, one bit for each place and no hash set, and
    reports no slots; with the places counted as too many, a hash set and no bits. Both hold the same groups, and
    count the same work."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    assert geo._bits is None                                   # no walk yet, no array
    seen = _structures(monkeypatch)
    got, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, 1e12)
    again, _ = _walk_rows(geo, sc, np.zeros(n), 0.0, 1e12)
    assert len(seen) == 12 and all(tab is None and bits is geo._bits for tab, bits in seen)
    assert geo._bits.dtype == np.uint64 and geo._bits.shape == ((geo.places + 63) // 64,)
    assert all(w.probes is None for w in rows)
    del seen[:]
    _hash_set(monkeypatch)
    want, hashed = _walk_rows(geo, sc, np.zeros(n), 0.0, 1e12)
    assert len(seen) == 6 and all(bits is None and tab.dtype == np.int64 for tab, bits in seen)
    assert all(w.probes is not None and w.probes >= 0 for w in hashed)
    assert [_counts(w) for w in rows] == [_counts(w) for w in hashed]
    for a, b, c in zip(got, want, again):
        assert a.dtype == b.dtype and np.array_equal(a, b) and np.array_equal(a, c)
    assert got[0].size == len(_groups(n, Q))


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(2, 11), Q=st.integers(1, 3), frac=st.floats(-0.2, 1.2),
       first=st.sampled_from([1, 2, 4, 64, 1 << 16]), off=st.integers(-3, 3))
def test_a_walk_holds_the_same_groups_with_one_bit_a_place_as_with_a_hash_set(seed, n, Q, frac, first, off):
    """Whatever the line, the first buffers and the limit, a walk that keeps one bit a place returns what a walk
    with a hash set returns, the places and the rows, stops exactly when that one stops, counts the same work, and
    leaves every bit clear."""
    sc = streamed.Scorer(np.arange(n), _panel(seed, n), Q)
    geo = sc.join()
    rc, _ = _rc_all(sc, np.zeros(n), 0.0)
    thr = float(rc.min() - 1.0 if frac < 0 else rc.max() + 1.0 if frac > 1 else np.quantile(rc, frac))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(set_join, "FIRST_CAP", first)
        _hash_set(m)
        whole = _walk_silent(geo, sc, np.zeros(n), 0.0, thr)
        limit = max(int(whole[0].size) + off, 0)
        want, hashed = _walk_rows(geo, sc, np.zeros(n), 0.0, thr, limit)
        assert geo._bits is None
    with pytest.MonkeyPatch.context() as m:
        m.setattr(set_join, "FIRST_CAP", first)
        _one_bit(m)
        got, bitted = _walk_rows(geo, sc, np.zeros(n), 0.0, thr, limit)
        quiet = _walk_silent(geo, sc, np.zeros(n), 0.0, thr, limit)
    assert geo._bits.shape == ((geo.places + 63) // 64,) and not geo._bits.any()
    assert (got is None) == (want is None) == (quiet is None) == (int(whole[0].size) > limit)
    assert [_counts(w) for w in bitted] == [_counts(w) for w in hashed]
    if got is not None:
        for a, b, c in zip(got, want, quiet):
            assert a.dtype == b.dtype and np.array_equal(a, b) and np.array_equal(a, c)


def _raising(calls):
    def report(w):
        calls.append(w)
        raise RuntimeError("the report failed")
    return report


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(3, 10), Q=st.integers(1, 3),
       qs=st.lists(st.tuples(st.floats(-0.2, 1.2), st.one_of(st.none(), st.integers(-3, 2)), st.booleans(),
                             st.sampled_from(["ends", "ends", "raises", "no room"])),
                   min_size=2, max_size=7))
def test_walks_in_sequence_on_one_geometry_each_hold_their_own_groups(seed, n, Q, qs):
    """The bit array outlives a walk. Whatever came before on the geometry (walks at whatever lines and limits,
    ended or stopped past their limit; walks whose report raised with bits set; walks whose array could not be
    allocated; releases between them), a walk holds exactly the groups a new hash set holds, gives the lock back,
    and leaves every bit clear for the next."""
    sc = streamed.Scorer(np.arange(n), _panel(seed, n), Q)
    geo = sc.join()
    places = geo.places
    rc, _ = _rc_all(sc, np.zeros(n), 0.0)
    for frac, off, release, kind in qs:
        thr = float(rc.min() - 1.0 if frac < 0 else rc.max() + 1.0 if frac > 1 else np.quantile(rc, frac))
        with pytest.MonkeyPatch.context() as m:
            _hash_set(m)
            whole = _walk_silent(geo, sc, np.zeros(n), 0.0, thr)
            limit = 10 ** 9 if off is None else max(int(whole[0].size) + off, 0)
            want = _walk_silent(geo, sc, np.zeros(n), 0.0, thr, limit)
        with pytest.MonkeyPatch.context() as m:
            _one_bit(m)
            if kind == "raises":                     # ends at its first tree pair's report, that pair's bits set
                W, Wn, od = geo.weights(np.zeros(n))
                marg = geo.bounds.collect(thr, 0.0, np.zeros(n), sc.gwidth)
                calls = []
                with pytest.raises(RuntimeError, match="the report failed"):
                    set_join._join_all(geo, W, Wn, od, thr, marg, limit, _raising(calls))
                assert len(calls) == 1 and geo._bits is None and not geo._walking.locked()
                continue
            if kind == "no room":                    # the geometry holds no array, and none can be allocated
                geo.release()
                geo.places = 2 ** 62
            try:
                got = _walk_silent(geo, sc, np.zeros(n), 0.0, thr, limit)
            finally:
                geo.places = places
        assert (got is None) == (want is None) and not geo._walking.locked()
        assert got is None or all(np.array_equal(a, b) for a, b in zip(got, want))
        if kind == "no room":
            assert geo._bits is None
        else:
            assert geo._bits.shape == (-(-places // 64),) and not geo._bits.any()
        if release:
            geo.release()
            assert geo._bits is None and not geo._walking.locked()


@pytest.mark.parametrize("limit", [10 ** 9, 40])
def test_the_bit_array_is_clear_after_a_walk_that_ended_and_after_one_that_stopped(limit):
    """While the walk runs the array holds a bit for each group met (seen from the walk's report); after it, ended
    or stopped past its limit, none."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    W, Wn, od = geo.weights(np.zeros(n))
    marg = geo.bounds.collect(1e12, 0.0, np.zeros(n), sc.gwidth)
    during = []
    got = set_join._join_all(geo, W, Wn, od, 1e12, marg, limit,
                             lambda w: during.append((w.held, int(sum(bin(int(x)).count("1") for x in geo._bits)))))
    assert (got is None) == (limit == 40) and during and all(held == bits for held, bits in during)
    assert during[-1][0] == min(limit, len(_groups(n, Q))) and not geo._bits.any()


@pytest.mark.parametrize("clear", [set_join._clear, set_join._clear.py_func])
def test_clearing_the_places_a_walk_held_clears_each_ones_word_and_no_other(clear):
    """The words of the places given go to zero, the first and the last place's included, whichever bit of the
    word a place has; every other word keeps what it held."""
    full = np.uint64(2 ** 64 - 1)
    bits = np.full(9, full)
    clear(bits, np.array([0, 63, 64, 130, 449, 575], np.int64))
    assert [int(b) for b in bits] == [0, 0, 0, int(full), int(full), int(full), int(full), 0, 0]
    clear(bits, np.empty(0, np.int64))
    assert int(bits[3]) == int(full) and int(bits[0]) == 0


def test_a_walk_that_does_not_end_gives_up_its_bit_array():
    """A report that raises ends the walk between two tree pairs, with bits set. The error reaches the caller, the
    geometry lets go of the array, and the next walk, on a new one, holds what it should; the walk after that keeps
    the new array."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    want = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    first = geo._bits
    W, Wn, od = geo.weights(np.zeros(n))
    marg = geo.bounds.collect(1e12, 0.0, np.zeros(n), sc.gwidth)
    calls = []

    def report(w):
        calls.append(w)
        if len(calls) == 3:
            raise RuntimeError("the report failed")

    with pytest.raises(RuntimeError, match="the report failed"):
        set_join._join_all(geo, W, Wn, od, 1e12, marg, 10 ** 9, report)
    assert len(calls) == 3 and first.any() and geo._bits is None
    got = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    second = geo._bits
    assert second is not None and second is not first and not second.any()
    assert all(np.array_equal(a, b) for a, b in zip(got, want))
    again = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    assert geo._bits is second and all(np.array_equal(a, b) for a, b in zip(again, want))


def test_a_walk_whose_bit_array_cannot_be_allocated_keeps_a_hash_set():
    """Where the array cannot be allocated the walk keeps a hash set, as an arm beyond the rule does, and holds
    what it should; the lock taken for the array is given back, so the next walk is lent one. Here the arm's places
    are overstated to a count whose array no machine can allocate (2^59 bytes), under a limit the rule passes."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    W, Wn, od = geo.weights(np.zeros(n))
    marg = geo.bounds.collect(1e12, 0.0, np.zeros(n), sc.gwidth)
    first = []
    want = set_join._join_all(geo, W, Wn, od, 1e12, marg, 2 ** 60, first.append)
    assert first and all(r.probes is None for r in first) and geo._bits is not None
    geo.release()
    places, geo.places = geo.places, 2 ** 62
    rows = []
    try:
        assert set_join._one_bit_fits(geo.places, 2 ** 60)
        got = set_join._join_all(geo, W, Wn, od, 1e12, marg, 2 ** 60, rows.append)
    finally:
        geo.places = places
    assert all(np.array_equal(a, b) for a, b in zip(got, want))
    assert len(rows) == len(first) and all(r.probes is not None for r in rows)      # a hash set kept the places
    assert geo._bits is None and not geo._walking.locked()
    del rows[:]
    again = set_join._join_all(geo, W, Wn, od, 1e12, marg, 2 ** 60, rows.append)
    assert all(r.probes is None for r in rows) and geo._bits is not None and not geo._bits.any()
    assert all(np.array_equal(a, b) for a, b in zip(again, want))


def test_an_array_a_walk_left_marked_is_let_go_of_before_its_successor_is_made():
    """An array whose hand-back never ran is not held while the next one is made: where that one cannot be
    allocated either, the geometry holds none, and the walk keeps a hash set and holds what it should."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    want = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12, 2 ** 60)
    geo.release()
    bits = set_join._borrow(geo, 2 ** 60)
    bits[0] = 1
    geo._walking.release()                           # the hand-back never ran: the array stays, marked
    assert geo._bits is bits
    places, geo.places = geo.places, 2 ** 62
    try:
        got = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12, 2 ** 60)
    finally:
        geo.places = places
    assert all(np.array_equal(a, b) for a, b in zip(got, want))
    assert geo._bits is None and not geo._walking.locked()


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_a_borrowing_that_fails_gives_the_lock_back(error):
    """Whatever stops the array from being made, other than want of room, reaches the caller, and the lock taken
    for the array is given back first: the next borrower is lent one."""
    class Failing(int):
        def __add__(self, other):
            raise error("stopped while the array was made")

    geo = streamed.Scorer(np.arange(9), _panel(5, 9), 3).join()
    places, geo.places = geo.places, Failing(geo.places)
    try:
        with pytest.raises(error, match="stopped while the array was made"):
            set_join._borrow(geo, 10 ** 9)
    finally:
        geo.places = places
    assert geo._bits is None and not geo._walking.locked()
    bits = set_join._borrow(geo, 10 ** 9)
    assert bits is not None and bits is geo._bits and not bits.any()
    set_join._return(geo, True)


def test_a_bit_walk_over_thousands_of_words_holds_what_a_hash_walk_holds():
    """24 markets in halves of at most three: 190,026 places in 2,970 words. At a line that takes a third of the
    groups and at one that takes all, a walk with one bit a place returns the places and rows a hash walk returns,
    in enumeration order, and leaves every word zero."""
    n, Q = 24, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    rc, _ = _rc_all(sc, np.zeros(n), 0.0)
    assert geo.places == rc.size == 190_026
    third = float(np.quantile(rc, 1 / 3))
    sizes = []
    for thr in (third, 1e12):
        with pytest.MonkeyPatch.context() as m:
            _hash_set(m)
            want = _walk_silent(geo, sc, np.zeros(n), 0.0, thr)
        got = _walk_silent(geo, sc, np.zeros(n), 0.0, thr)
        assert geo._bits.shape == (2_970,) and not geo._bits.any()
        assert np.all(np.diff(got[0]) > 0)
        assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(got, want))
        sizes.append(int(got[0].size))
    assert int(np.count_nonzero(rc <= third)) <= sizes[0] < geo.places // 2 and sizes[1] == geo.places


def test_a_geometry_that_releases_its_bit_array_walks_on_a_new_one():
    """A caller whose walks are done releases the array: the geometry holds none and its lock is free, and the next
    walk, on a new array, holds what it should. A release where there is no array changes nothing."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    geo.release()
    assert geo._bits is None and not geo._walking.locked()
    want = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    first = geo._bits
    assert first is not None
    geo.release()
    assert geo._bits is None and not geo._walking.locked()
    got = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    assert geo._bits is not None and geo._bits is not first and not geo._bits.any()
    assert all(np.array_equal(a, b) for a, b in zip(got, want))


def test_a_release_during_a_walk_leaves_the_walk_its_array():
    """A release that lands while a walk holds the array (here from the walk's report, between two tree pairs) takes
    it from the geometry, not from the walk: the walk ends on the array it borrowed, clears it and holds what it
    should, the lock comes back free, and the next walk allocates its own."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    want = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    lent = geo._bits
    W, Wn, od = geo.weights(np.zeros(n))
    marg = geo.bounds.collect(1e12, 0.0, np.zeros(n), sc.gwidth)
    seen = []

    def report(w):
        if w.sizes == (1, 2):                       # two tree pairs walked: their groups' bits are set
            seen.append(bool(lent.any()))
            geo.release()

    got = set_join._join_all(geo, W, Wn, od, 1e12, marg, 10 ** 9, report)
    assert seen == [True] and geo._bits is None and not geo._walking.locked()
    assert all(np.array_equal(a, b) for a, b in zip(got, want)) and not lent.any()
    again = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    assert geo._bits is not None and geo._bits is not lent
    assert all(np.array_equal(a, b) for a, b in zip(again, want))


def test_a_release_as_the_array_is_made_leaves_the_borrower_its_array():
    """The borrower gets the array it made, not what the geometry holds a moment later. Here the geometry forgets
    the array the moment it is stored, as a release from another thread at the worst time would have it: the
    borrower still gets an array with the lock, and a walk keeps one bit a place, holds what it should and gives
    the lock back."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    want = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)

    class Forgetful(set_join.Geometry):
        _bits = property(lambda self: None, lambda self, value: None)

    geo.__class__ = Forgetful
    bits = set_join._borrow(geo, 10 ** 9)
    assert bits is not None and bits.shape == (-(-geo.places // 64),) and not bits.any() and geo._walking.locked()
    set_join._return(geo, True)
    rows = []
    W, Wn, od = geo.weights(np.zeros(n))
    marg = geo.bounds.collect(1e12, 0.0, np.zeros(n), sc.gwidth)
    got = set_join._join_all(geo, W, Wn, od, 1e12, marg, 10 ** 9, rows.append)
    assert rows and all(r.probes is None for r in rows) and not geo._walking.locked()
    assert all(np.array_equal(a, b) for a, b in zip(got, want))


def test_a_walk_begun_inside_another_on_the_same_geometry_keeps_a_hash_set(monkeypatch):
    """One bit array serves one walk at a time. A walk begun while another holds it (here from the first walk's
    report, between two tree pairs, at another line) keeps a hash set, and each holds what it holds alone."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    rc, _ = _rc_all(sc, np.zeros(n), 0.0)
    low = float(np.quantile(rc, 0.4))
    want_out = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    want_in = _walk_silent(geo, sc, np.zeros(n), 0.0, low)
    assert 0 < want_in[0].size < want_out[0].size
    seen = _structures(monkeypatch)
    W, Wn, od = geo.weights(np.zeros(n))
    marg = geo.bounds.collect(1e12, 0.0, np.zeros(n), sc.gwidth)
    inner = []

    def report(w):
        if w.sizes == (1, 2):                       # two tree pairs walked: their groups' bits are set
            inner.append(_walk_silent(geo, sc, np.zeros(n), 0.0, low))

    got = set_join._join_all(geo, W, Wn, od, 1e12, marg, 10 ** 9, report)
    assert [bits is not None for _, bits in seen] == [True] * 2 + [False] * 6 + [True] * 4
    assert [tab is None for tab, _ in seen] == [True] * 2 + [False] * 6 + [True] * 4
    assert len(inner) == 1 and all(np.array_equal(a, b) for a, b in zip(inner[0], want_in))
    assert all(np.array_equal(a, b) for a, b in zip(got, want_out)) and not geo._bits.any()
    del seen[:]
    after = _walk_silent(geo, sc, np.zeros(n), 0.0, low)          # the array is free again
    assert all(bits is geo._bits for _, bits in seen) and all(np.array_equal(a, b) for a, b in zip(after, want_in))


def test_a_geometry_that_has_walked_pickles_and_copies_without_its_bit_array():
    """The bit array is scratch space of the walks, not the geometry's content: a pickled or copied geometry starts
    without one, and its walks hold what the original's hold."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    want = _walk_silent(geo, sc, np.zeros(n), 0.0, 1e12)
    assert geo._bits is not None
    for other in (pickle.loads(pickle.dumps(geo)), copy.deepcopy(geo)):
        assert other is not geo and other._bits is None and other.places == geo.places
        got = _walk_silent(other, sc, np.zeros(n), 0.0, 1e12)
        assert other._bits is not None and other._bits is not geo._bits and not other._bits.any()
        assert all(np.array_equal(a, b) for a, b in zip(got, want))
    with_walk = pickle.loads(pickle.dumps(sc))                   # a scorer carries its geometry
    assert with_walk.join()._bits is None and with_walk.join().places == geo.places


@pytest.mark.parametrize("probes, part", [(None, "3 met before, one bit a place, 7 held"),
                                          (11, "3 met before, 11 slots read past the first, 7 held"),
                                          (0, "3 met before, 0 slots read past the first, 7 held")])
def test_a_tree_pairs_line_says_what_the_walk_kept_of_the_places_it_met(probes, part):
    line = set_join._walk_line(set_join.TreeWalk((2, 3), 10, 1, 9, 8, 3, probes, 4, 7, False, 0.5))
    assert part in line and ("one bit a place" in line) == (probes is None) == ("slots read" not in line)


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
    assert not _own_records(caplog)


@pytest.mark.parametrize("force", [_hash_set, _one_bit])
def test_a_collection_logs_each_tree_pair_and_its_answer_when_verbose(caplog, monkeypatch, force):
    """One line a tree pair as its walk ends, carrying the walk's counts and what it kept of the places it met (the
    slots its hash set read past the first, or one bit a place), then the answer."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    geo = sc.join()
    force(monkeypatch)
    _, rows = _walk_rows(geo, sc, np.zeros(n), 0.0, 1e12)
    with caplog.at_level(logging.INFO, logger=set_join.logger.name):
        got = set_join.collect(geo, sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name == set_join.logger.name]
    assert len(lines) == len(rows) + 1 and all(s.startswith("set join: ") for s in lines)
    for s, w in zip(lines, rows):
        assert f"sets of {w.sizes[0]} and {w.sizes[1]} markets" in s
        for part in (f"{w.node_pairs} node pairs", f"{w.cut} cut by their boxes", f"{w.compared} set pairs compared",
                     f"{w.within} within the line", f"{w.new} groups new", f"{w.repeats} met before",
                     "one bit a place" if force is _one_bit else f"{w.probes} slots read past the first",
                     f"{w.held} held"):
            assert part in s
        assert ("slots read past the first" in s) == (force is _hash_set) == ("one bit a place" not in s)
    assert lines[-1].startswith(f"set join: {got[0].shape[0]} groups at or below threshold 1e+12")
    assert all(r.levelno == logging.INFO for r in caplog.records if r.name == set_join.logger.name)


def test_the_answer_line_counts_the_groups_kept_not_those_within_the_line(caplog):
    """On a panel whose rounding widens the line, the walk holds groups the pass's reduced cost then drops: the
    answer line reports the groups kept."""
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _ill("shared_and_level", 2, n), Q)
    geo = sc.join()
    rc, _ = _rc_all(sc, np.zeros(n), 0.0)
    thr = float(np.quantile(rc, 0.1))
    within = int(_walk_rows(geo, sc, np.zeros(n), 0.0, thr)[0][0].size)
    with caplog.at_level(logging.INFO, logger=set_join.logger.name):
        kept = int(set_join.collect(geo, sc, np.zeros(n), 0.0, thr, verbose=True)[0].shape[0])
    last = [r.getMessage() for r in caplog.records if r.name == set_join.logger.name][-1]
    assert kept == int(np.sum(rc <= thr)) < within
    assert last.startswith(f"set join: {kept} groups at or below threshold ")


def test_a_collection_past_its_limit_logs_where_it_stopped(caplog):
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    with caplog.at_level(logging.INFO, logger=set_join.logger.name):
        assert set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=5, verbose=True) is None
    lines = [r.getMessage() for r in caplog.records if r.name == set_join.logger.name]
    assert len(lines) == 2 and "sets of 1 and 1 markets" in lines[0] and "stopped past its limit" in lines[0]
    assert "more than 5 groups" in lines[1] and "the pass answers" in lines[1]


def test_a_collection_and_the_bounds_sums_are_silent_by_default(caplog):
    n, Q = 9, 3
    sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
    with caplog.at_level(logging.DEBUG):
        set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=10 ** 9)
        set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=5)
        set_join.bound_terms(sc.join(), sc, np.zeros(n), 0.0)
    assert not _own_records(caplog)


def test_verbose_reaches_the_joins_of_the_bound_the_counts_the_cutoff_and_the_survivors(caplog):
    """Each query the join answers logs its walk when the streamed path is verbose: the root LP's bound, a count, a
    cutoff's count and the survivors at another threshold; a query answered from the collection kept logs none."""
    n = 9
    Y = _panel(14, n)
    sc = streamed.Scorer(np.arange(n), Y, 2)

    def walks():
        return sum(1 for r in caplog.records if r.name == set_join.logger.name and "sets of" in r.getMessage())

    with caplog.at_level(logging.INFO):
        root = streamed.stream_root(sc, columns.min_groups(n, 2, 1), verbose=True)
        after_root = walks()
        streamed.count_at(sc, root, 0.1, verbose=True)
        after_count = walks()
        streamed.count_at(sc, root, 0.1, verbose=True)              # kept: no walk
        kept = walks()
        streamed.cutoff_for(sc, root, Fraction(root.bound) + Fraction(3, 10), 10 ** 6, verbose=True)
        after_cutoff = walks()
        streamed.survivors(sc, root, 0.2, verbose=True)
        after_survivors = walks()
    assert 0 < after_root < after_count == kept < after_cutoff < after_survivors


@pytest.mark.parametrize("level, after", [(logging.NOTSET, logging.INFO), (logging.WARNING, logging.INFO),
                                          (logging.DEBUG, logging.DEBUG), (logging.INFO, logging.INFO)])
def test_verbose_sets_the_joins_logger_to_info_when_its_level_would_hide_the_lines(level, after):
    old = set_join.logger.level
    try:
        set_join.logger.setLevel(level)
        n, Q = 9, 3
        sc = streamed.Scorer(np.arange(n), _panel(5, n), Q)
        set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=5)
        assert set_join.logger.level == level                         # silent: the logger is left alone
        set_join.collect(sc.join(), sc, np.zeros(n), 0.0, 1e12, limit=5, verbose=True)
        assert set_join.logger.level == after
    finally:
        set_join.logger.setLevel(old)
        for h in list(set_join.logger.handlers):
            set_join.logger.removeHandler(h)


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


# ---------------------------------------------------------------- a walk seeded with the groups already held

def _seeded_case(seed, n, Q):
    """An arm's two scorers, random duals, and every group's rigorous reduced cost with its place."""
    Y = _panel(seed, n)
    sc, off = _scorers(Y, Q)
    rng = np.random.default_rng(seed)
    pi = rng.normal(size=n)
    sigma = float(abs(rng.normal()))
    rc, _ = _rc_all(off, pi, sigma)
    return sc, pi, sigma, rc


def test_a_seeded_join_returns_the_groups_past_the_ones_held():
    """End to end on one arm: the groups at or below a threshold, less the places handed in as held."""
    sc, pi, sigma, rc = _seeded_case(3, 10, 2)
    low, high = (float(np.quantile(rc, q)) for q in (0.3, 0.8))
    held = set_join.collect(sc.join(), sc, pi, sigma, low)[5]
    got = set_join.collect(sc.join(), sc, pi, sigma, high, seen=held)
    want = np.flatnonzero((rc > low) & (rc <= high))
    assert want.size and np.array_equal(got[5], want)
    assert np.array_equal(got[6], rc[want])


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 11), Q=st.integers(1, 3), lowf=st.floats(0.0, 1.0),
       highf=st.floats(0.0, 1.0), off=st.integers(-3, 3), hashed=st.booleans(), shuffled=st.booleans())
def test_a_seeded_join_is_the_collection_less_the_places_held_under_a_limit_on_what_it_returns(
        seed, n, Q, lowf, highf, off, hashed, shuffled):
    """At any duals, any two thresholds in either order and either way of keeping the places met: a walk seeded with
    the places at or below one threshold returns the unseeded collection's groups that are not among them, each
    array in the same order with the same values. Its limit counts the groups within the line that are not held
    (the kept ones and any the margin let in), in whatever order the held places are given: None exactly when
    those number more than the limit."""
    sc, pi, sigma, rc = _seeded_case(seed, n, Q)
    low, high = float(np.quantile(rc, lowf)), float(np.quantile(rc, highf))
    with pytest.MonkeyPatch.context() as m:
        (_hash_set if hashed else _one_bit)(m)
        geo = sc.join()
        walked, real = [], set_join._join_all
        m.setattr(set_join, "_join_all", lambda *a, **k: walked.append(real(*a, **k)) or walked[-1])
        whole = set_join.collect(geo, sc, pi, sigma, high, limit=10 ** 9)
        line = walked[0][0]                                 # the places within the line at the higher threshold
        held = np.flatnonzero(rc <= low)
        if shuffled:
            held = np.random.default_rng(seed).permutation(held)
        fresh = int(np.sum(~np.isin(line, held)))
        new = ~np.isin(whole[5], held)
        limit = max(fresh + off, 0)
        got = set_join.collect(geo, sc, pi, sigma, high, limit=limit, seen=held)
        if limit < fresh:
            assert got is None
        else:
            for a, b in zip(whole, got):
                assert a.dtype == b.dtype and np.array_equal(a[new], b)
        # the walk after a seeded one starts from a clear array: the unseeded collection again, whole
        again = set_join.collect(geo, sc, pi, sigma, high, limit=10 ** 9)
        for a, b in zip(whole, again):
            assert np.array_equal(a, b)


@pytest.mark.parametrize("hashed", [False, True])
def test_a_seeded_join_holds_only_the_groups_it_returns(monkeypatch, hashed):
    """With one bit a place the held groups are met as repeats: the walk's buffers never hold them, so a limit of
    the new groups alone is enough, and the kernel is never asked to hold more. A hash set cannot be seeded (it is
    rebuilt from the walk's own buffers when they grow), so that walk holds the held groups too and drops them
    before any row is built or scored."""
    (_hash_set if hashed else _one_bit)(monkeypatch)
    sc, pi, sigma, rc = _seeded_case(11, 10, 3)
    low, high = (float(np.quantile(rc, q)) for q in (0.5, 0.9))
    held = np.flatnonzero(rc <= low)
    new = int(np.sum((rc > low) & (rc <= high)))
    limits, scored = [], []
    sc.join()                                               # built before the counting: the geometry scores the pairs
    real_join, real_score = set_join._join, sc.score_rows
    monkeypatch.setattr(set_join, "_join", lambda *a: limits.append(a[25]) or real_join(*a))
    monkeypatch.setattr(sc, "score_rows", lambda R: scored.append(R.shape[0]) or real_score(R))
    set_join.collect(sc.join(), sc, pi, sigma, high, limit=10 ** 9)
    line = scored.pop()                                     # the groups within the line: the kept and any the margin let in
    del limits[:]
    got = set_join.collect(sc.join(), sc, pi, sigma, high, limit=line - held.size, seen=held)
    assert got[0].shape[0] == new
    assert set(limits) == ({line} if hashed else {line - held.size})
    assert scored == [line - held.size]
    assert set_join.collect(sc.join(), sc, pi, sigma, high, limit=line - held.size - 1, seen=held) is None


@pytest.mark.parametrize("seed_bits", [set_join._seed, set_join._seed.py_func])
def test_seeding_sets_the_bit_of_each_place_and_no_other(seed_bits):
    """One bit a place, at the place's own position in its word: the first and last bit of a word, two places of one
    word, and a place already set; every other bit stays as it was."""
    places = np.array([0, 63, 64, 130, 131, 449, 575], np.int64)
    bits = np.zeros(9, np.uint64)
    bits[2] = np.uint64(1) << np.uint64(2)                  # place 130, set before
    bits[8] = np.uint64(1)                                  # place 512, not among them
    seed_bits(bits, places)
    held = sorted(64 * w + b for w in range(9) for b in range(64) if (int(bits[w]) >> b) & 1)
    assert held == [0, 63, 64, 130, 131, 449, 512, 575]
    seed_bits(bits, np.empty(0, np.int64))
    assert sorted(64 * w + b for w in range(9) for b in range(64) if (int(bits[w]) >> b) & 1) == held


def test_a_seeded_hash_walk_counts_its_limit_after_the_held_places_are_dropped(monkeypatch):
    """Held places that lie outside the line leave the hash set's room unused, so the walk can end within its room
    holding more new groups than the limit: it returns None exactly then, as the walk with one bit a place does."""
    sc, pi, sigma, rc = _seeded_case(7, 10, 2)
    high, far = (float(np.quantile(rc, q)) for q in (0.5, 0.95))
    held = np.flatnonzero((rc <= float(np.quantile(rc, 0.2))) | (rc > far))    # low ones, and ones above the line
    for mode in (_hash_set, _one_bit):
        with pytest.MonkeyPatch.context() as m:
            mode(m)
            geo = sc.join()
            walked, real = [], set_join._join_all
            m.setattr(set_join, "_join_all", lambda *a, **k: walked.append(real(*a, **k)) or walked[-1])
            whole = set_join.collect(geo, sc, pi, sigma, high, limit=10 ** 9)
            line = walked[0][0]
            fresh = int(np.sum(~np.isin(line, held)))
            outside = int(np.sum(~np.isin(held, line)))
            assert fresh > 1 and outside >= 1                # one held place outside the line is room for one new group
            assert set_join.collect(geo, sc, pi, sigma, high, limit=fresh - 1, seen=held) is None
            got = set_join.collect(geo, sc, pi, sigma, high, limit=fresh, seen=held)
            new = ~np.isin(whole[5], held)
            for a, b in zip(whole, got):
                assert np.array_equal(a[new], b)


def test_a_seeded_join_past_its_limit_leaves_the_bit_array_clear(monkeypatch):
    """A walk that stops past its limit has set the held groups' bits and its own: the array goes back clear."""
    _one_bit(monkeypatch)
    sc, pi, sigma, rc = _seeded_case(7, 10, 2)
    low, high = (float(np.quantile(rc, q)) for q in (0.4, 0.9))
    geo = sc.join()
    assert set_join.collect(geo, sc, pi, sigma, high, limit=1, seen=np.flatnonzero(rc <= low)) is None
    assert geo._bits is not None and not geo._bits.any() and not geo._lent


def test_a_seeded_join_with_nothing_held_or_everything_held(monkeypatch):
    """No place held is the plain collection; every place held leaves no group, under a limit of none."""
    sc, pi, sigma, rc = _seeded_case(5, 9, 2)
    high = float(np.quantile(rc, 0.7))
    geo = sc.join()
    whole = set_join.collect(geo, sc, pi, sigma, high)
    none = set_join.collect(geo, sc, pi, sigma, high, seen=np.zeros(0, np.int64))
    for a, b in zip(whole, none):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    for hashed in (False, True):
        with pytest.MonkeyPatch.context() as m:
            (_hash_set if hashed else _one_bit)(m)
            every = set_join.collect(geo, sc, pi, sigma, high, limit=0, seen=np.arange(rc.size))
            assert all(a.shape[0] == 0 for a in every)
            assert [a.dtype for a in every] == [a.dtype for a in whole]
            assert every[0].shape[1] == whole[0].shape[1]


@pytest.mark.parametrize("seen, message", [
    (np.array([-1]), "from 0 to"),
    (np.array([10 ** 12]), "from 0 to"),
    (np.array([[0, 1]]), "one-dimensional"),
    (np.array([0.5]), "integers"),
    (np.array([True, False]), "integers"),
])
def test_a_seeded_join_refuses_places_that_are_not_the_arms(seen, message):
    sc, pi, sigma, rc = _seeded_case(5, 8, 2)
    with pytest.raises(MlsynthConfigError, match=message):
        set_join.collect(sc.join(), sc, pi, sigma, 0.0, seen=seen)
    assert not sc.join()._lent                              # refused before any array is lent
