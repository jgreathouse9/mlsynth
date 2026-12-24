"""PANGEO's proof past the storage cap (:mod:`.bands`): the designs whose largest reduced cost lies above the
cutoff, searched one band of reduced costs at a time, each case a pool within the cap.

The oracle is every design of a small arm, enumerated: each partition into groups of 2 to 2Q markets with at least k
groups, with its rigorous bounds and its groups' rigorous reduced costs. The stage's claim is checked against all
of them: no design it did not return, whose largest reduced cost is above the cutoff's threshold and at most the
stage's reach, has an upper bound below the stage's target.
"""
from __future__ import annotations

import functools
import logging
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, example, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import bands, columns, set_join, streamed, vtree
from mlsynth.utils.pangeo_helpers.columns import _down, _up
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport, PangeoCertifiedGapWarning


def _own_records(caplog):
    """mlsynth's log records: with an empty cache numba logs its own compilation at DEBUG."""
    return [r for r in caplog.records if r.name.startswith("mlsynth")]


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _designs(n, Q, k):
    """Every design of n markets: the partitions into groups of 2 to 2Q markets with at least k groups, each a
    list of ascending tuples."""
    out = []

    def place(left, groups):
        if not left:
            if len(groups) >= k:
                out.append(list(groups))
            return
        first, rest = left[0], left[1:]
        for size in range(1, min(2 * Q, len(left))):
            for others in _subsets(rest, size):
                taken = set(others)
                place([u for u in rest if u not in taken], groups + [(first,) + others])

    place(list(range(n)), [])
    return out


def _subsets(items, size):
    if size == 0:
        yield ()
        return
    for i in range(len(items) - size + 1):
        for tail in _subsets(items[i + 1:], size - 1):
            yield (items[i],) + tail


class _Arm:
    """A small arm with its streamed root, every group's rigorous numbers by place, and every design."""

    def __init__(self, seed, n, Q):
        self.n, self.Q = n, Q
        self.Y = _panel(seed, n)
        self.idx = np.arange(n)
        self.k = columns.min_groups(n, Q, 1)
        self.scorer = streamed.Scorer(self.idx, self.Y, Q)
        self.root = streamed.stream_root(self.scorer, self.k)
        every, eroot = streamed.survivors(streamed.Scorer(self.idx, self.Y, Q), self.root, math.inf)
        assert len(every) == self.scorer.groups
        self.every = every
        self.rc = np.asarray(eroot.reduced_costs, float)             # by place: every group survives +inf
        self.lo, self.up = every.cost_lo, every.cost_up
        self.designs = _designs(n, Q, self.k)
        place = [[columns.column_index(g, n) for g in d] for d in self.designs]
        self.d_up = [sum((Fraction(float(self.up[j])) for j in rows), Fraction(0)) for rows in place]
        self.d_lo = [sum((Fraction(float(self.lo[j])) for j in rows), Fraction(0)) for rows in place]
        self.d_r1 = [max(float(self.rc[j]) for j in rows) for rows in place]
        self.best = min(self.d_up)
        self.place = place

    def start(self, rank):
        """The design at ``rank`` (a share from 0, the optimum, to 1, the worst) as a start design, and its bound."""
        order = sorted(range(len(self.d_up)), key=lambda i: self.d_up[i])
        i = order[min(len(order) - 1, int(rank * len(order)))]
        return self.every.candidates(np.array(sorted(self.place[i]))), self.d_up[i]

    def solve(self, rank, cap, **kw):
        """The streamed solve from the design at ``rank`` under the column cap, its warnings set aside."""
        start, z = self.start(rank)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            chosen, d = streamed.solve_streamed(self.idx, self.Y, self.Q, start=start, max_columns=cap, **kw)
        return chosen, d, z

    def pool_at(self, w0):
        """The survivors at the threshold w0 and the best design among them: its upper bound, else None."""
        pool, sroot = streamed.survivors(self.scorer, self.root, w0)
        inside = [u for u, r in zip(self.d_up, self.d_r1) if r <= w0]
        return pool, sroot, (min(inside) if inside else None)

    def prove(self, w0, cap, upper=None, **kw):
        """The band stage past the threshold w0, from the best design among the survivors (any design's bound
        ``upper`` when given), with the survivors' pool, its root and that bound."""
        pool, sroot, inside = self.pool_at(w0)
        start = max(self.d_up) if inside is None else inside
        start = start if upper is None else upper
        kw.setdefault("node_limit", 10 ** 7)
        return bands.prove(self.scorer, self.root, pool, sroot, self.k, start, w0, cap, **kw), pool, sroot, start

    def threshold(self, frac):
        """A threshold between the root's bound and the optimum's allowance, a share ``frac`` of the way."""
        return float(frac * float(self.best - Fraction(self.root.bound)))


@functools.lru_cache(maxsize=None)
def _arm(seed, n, Q):
    """The arm, built once a session: its designs are enumerated when it is made. The seeds the tests name have a
    root bound well below the optimum (7% to 25% of it), so thresholds and bands are not at rounding's scale."""
    return _Arm(seed, n, Q)


def _groups_of(chosen):
    return sorted(tuple(sorted(int(u) for u in g["members"])) for g in chosen)


def _check(arm, proof, w0, start):
    """The stage's claim against every design, and what it returned against the arm.

    Two statements hold of every design whose largest reduced cost is above the threshold and at most the reach.
    Its lower cost is at least the stage's ``lower``, in exact arithmetic: that is the rigorous bound. And unless it
    is the design returned, its upper bound is not below the target; the tree compares sums it forms in doubles, so
    this one is checked to a relative 1e-12."""
    L = Fraction(arm.root.bound)
    assert proof.reach >= w0
    assert Fraction(proof.target) <= Fraction(_up(start))
    if proof.chosen is not None:
        got = _groups_of(proof.chosen)
        assert sorted(u for g in got for u in g) == list(range(arm.n)) and len(got) >= arm.k
        rows = [columns.column_index(g, arm.n) for g in got]
        assert proof.upper == sum((Fraction(float(arm.up[j])) for j in rows), Fraction(0))
        assert proof.upper < start and proof.target == pytest.approx(float(proof.upper), rel=1e-12)
        assert proof.cost == pytest.approx(float(proof.upper), rel=1e-9)
        assert sum(float(arm.rc[j]) > w0 for j in rows) == 1        # one group past the cutoff, the others below
    else:
        assert proof.upper is None and proof.cost is None
    slack = 1 - Fraction(1, 10 ** 12)
    for groups, u, lo, r1 in zip(arm.designs, arm.d_up, arm.d_lo, arm.d_r1):
        if w0 < r1 <= proof.reach:
            assert lo >= Fraction(proof.lower), (groups, float(lo), proof.lower)
            if proof.chosen is None or sorted(groups) != _groups_of(proof.chosen):
                assert u >= Fraction(proof.target) * slack, (groups, float(u), proof.target, r1, proof.reach)
    if not proof.cases:                                     # no case searched: nothing past the cutoff is bounded,
        assert proof.lower == math.inf                      # unless no group lies there at all (proved, with none)
        assert proof.reach == w0 or (proof.status == "proved" and proof.groups == 0)
    if proof.closed:
        assert proof.status == "proved"
        assert L + Fraction(proof.reach) >= Fraction(proof.target)


# ---------------------------------------------------------------- the stage end to end

def _arm_with_a_dominant_group(n=8, Q=2):
    """The first arm whose optimum has one group of more than 0.6 of its allowance above the root's bound, so a
    cutoff just under that group is past half the allowance and holds the optimum out of the pool."""
    for seed in range(200):
        arm = _arm(seed, n, Q)
        r1 = arm.d_r1[arm.d_up.index(arm.best)]
        if r1 > 0.6 * float(arm.best - Fraction(arm.root.bound)) > 0.0:
            return arm, r1
    raise AssertionError("no such arm in 200 seeds")                         # pragma: no cover


@pytest.mark.parametrize("share, lowered", [(1.0, False), (0.7, True), (0.55, True)])
def test_the_stage_proves_past_a_cutoff_that_held_the_optimum_out(share, lowered):
    """An arm whose optimum has a group above the cutoff's threshold, searched from a worse design. With the
    threshold just under that group the design in hand is within twice the threshold of the root's bound and is the
    target. With a lower threshold and the worst design in hand, the target is lowered to twice the threshold
    above the bound: the optimum lies below it, a case finds it, and from then on the target is that design's own,
    so the stage closes on it."""
    arm, r1 = _arm_with_a_dominant_group()
    w0 = float(np.nextafter(r1, -np.inf)) if share == 1.0 else share * r1
    pool, _, inside = arm.pool_at(w0)
    assert inside is None or inside > arm.best                       # the survivors do not hold the optimum
    proof, _, _, start = arm.prove(w0, cap=10 ** 6, upper=max(arm.d_up) if lowered else None)
    assert start > arm.best
    target, own = bands.first_target(float(arm.root.bound), w0, start)
    assert own is not lowered and arm.best < target
    assert proof.status == "proved" and proof.closed
    assert proof.upper == arm.best and proof.target < target       # the found design's bound is the target now
    assert proof.target == pytest.approx(float(arm.best), rel=1e-12)
    assert proof.cases >= 1 and proof.groups >= 1
    _check(arm, proof, w0, start)


def test_the_stage_proves_a_design_optimal_when_no_band_design_beats_it():
    arm = _arm(3, 9, 3)
    w0 = arm.threshold(0.75)
    proof, _, _, start = arm.prove(w0, cap=10 ** 6, upper=arm.best)
    assert proof.status == "proved" and proof.closed and proof.chosen is None
    assert Fraction(proof.target) >= arm.best and proof.reach >= _up(Fraction(proof.target) - Fraction(arm.root.bound))
    _check(arm, proof, w0, start)


# ---------------------------------------------------------------- the claim, over arms, cutoffs and caps

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 9), Q=st.integers(1, 3), frac=st.floats(0.05, 1.2),
       cap=st.integers(1, 400), from_best=st.booleans(),
       limit=st.sampled_from([10 ** 7, 10 ** 7, 10 ** 7, 0, 1, 3, 20]), threads=st.sampled_from([None, None, 2]))
@example(seed=3, n=10, Q=2, frac=0.8, cap=10 ** 6, from_best=False, limit=10 ** 7, threads=None)
@example(seed=3, n=10, Q=2, frac=0.3, cap=10 ** 6, from_best=True, limit=10 ** 7, threads=None)   # a lowered target
@example(seed=11, n=9, Q=3, frac=0.7, cap=60, from_best=False, limit=10 ** 7, threads=None)
@example(seed=0, n=10, Q=3, frac=0.5, cap=39, from_best=False, limit=10 ** 7, threads=None)       # four cases
@example(seed=0, n=10, Q=2, frac=0.6, cap=25, from_best=False, limit=10 ** 7, threads=None)       # cases after a find
@example(seed=0, n=10, Q=3, frac=0.5, cap=39, from_best=False, limit=20, threads=None)            # stopped part way
def test_no_design_in_reach_beats_the_target_unless_it_is_returned(seed, n, Q, frac, cap, from_best, limit, threads):
    """Over arms, group sizes, cutoffs on either side of half the allowance, caps down to one group, node limits
    and both trees: every design the stage did not return, whose largest reduced cost is above the cutoff's
    threshold and at most the stage's reach, has an upper bound of at least the stage's target; a design it
    returns is a design of the arm, below the bound it started from, with one group past the cutoff; and no case
    holds more groups than the cap."""
    assume(columns.feasible(n, Q, 1))
    arm = _Arm(seed, n, Q)
    assume(arm.best > Fraction(arm.root.bound))
    w0 = arm.threshold(frac)
    sizes, ended, real = [], [], vtree.search

    def spy(pool, root, keep, k, best, node_limit, **kw):
        res = real(pool, root, keep, k, best, node_limit, **kw)
        sizes.append(len(pool))
        ended.append((res.status, kw["budget"][1], best))
        return res

    with pytest.MonkeyPatch.context() as m:
        m.setattr(vtree, "search", spy)
        proof, pool, _, start = arm.prove(w0, cap, upper=arm.best if from_best else None, node_limit=limit,
                                          threads=threads)
    _check(arm, proof, w0, start)
    assert all(s <= cap for s in sizes) and len(sizes) >= proof.cases
    # A case the limit stopped ends the stage, short of that case; and no case starts from a base bound at or
    # past its own target, which a design found by an earlier case lowers.
    assert [st for st, _, _ in ended[:-1]] == ["proved"] * (len(ended) - 1)
    assert proof.cases == sum(st == "proved" for st, _, _ in ended)
    if ended and ended[-1][0] != "proved":
        assert proof.status == "node_limit"
    assert all(base < best for _, base, best in ended)
    assert proof.groups <= cap
    assert proof.status in ("proved", "node_limit", "no_room", "not_collected", "off")
    if proof.status == "node_limit":
        assert limit < 10 ** 7
    if limit == 0:
        assert proof.cases == 0 and proof.nodes == 0


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 10), Q=st.integers(1, 3), frac=st.floats(0.5, 1.0),
       caps=st.lists(st.integers(20, 3000), min_size=2, max_size=3))
def test_the_answer_does_not_depend_on_where_the_cap_puts_the_edges(seed, n, Q, frac, caps):
    """With room for every case, whatever the cap: the stage ends proved, and its design's bound (or that it found
    none) and its target are the same for every cap, one that holds every group at once included."""
    assume(columns.feasible(n, Q, 1))
    arm = _Arm(seed, n, Q)
    assume(arm.best > Fraction(arm.root.bound))
    w0 = arm.threshold(frac)
    whole = arm.prove(w0, 10 ** 7)[0]
    assert whole.status in ("proved", "off") and whole.cases <= 1
    for cap in caps:
        proof = arm.prove(w0, cap)[0]
        if proof.status == "proved":
            assert proof.upper == whole.upper and proof.closed == whole.closed
            assert (proof.target == whole.target) or proof.upper is not None


# ---------------------------------------------------------------- the target and the edges

@settings(max_examples=200, deadline=None)
@given(L=st.floats(-1e6, 1e6), w0=st.floats(0.0, 1e6), gap=st.floats(0.0, 4.0))
def test_the_first_target_is_the_designs_bound_or_twice_the_threshold_above_the_root(L, w0, gap):
    """The target is at most the design's bound rounded up and at most L + 2 w0 in exact arithmetic, and is one of
    the two: a lower edge of w0 or more is then at least half the target's allowance."""
    upper = Fraction(L) + Fraction(gap) * Fraction(w0) + Fraction(1, 10 ** 6)
    tgt, full = bands.first_target(L, w0, upper)
    assert Fraction(tgt) <= Fraction(L) + 2 * Fraction(w0) or (full and tgt == _up(upper))
    assert tgt <= _up(upper)
    if full:
        assert tgt == _up(upper) and Fraction(tgt) - Fraction(L) <= 2 * Fraction(w0)
    else:
        assert tgt == _down(Fraction(L) + 2 * Fraction(w0)) and tgt < _up(upper)
    assert 2 * Fraction(w0) >= Fraction(tgt) - Fraction(L)


@pytest.mark.parametrize("store, a, room, edge", [
    ([1.0, 2.0, 3.0], 0.0, 3, 9.0),            # all three fit: the top
    ([1.0, 2.0, 3.0], 0.0, 2, 2.0),            # two fit: the second value, not the first
    ([1.0, 2.0, 3.0], 0.0, 1, 1.0),
    ([1.0, 2.0, 2.0, 3.0], 0.0, 2, 1.0),       # the tied pair would make three
    ([1.0, 2.0, 2.0, 3.0], 0.0, 3, 2.0),       # and with room for it, both of the pair come
    ([1.0, 1.0, 2.0], 0.0, 1, None),           # the lowest value alone is two groups
    ([1.0, 2.0, 3.0], 0.0, 0, None),
    ([1.0, 2.0, 3.0], 0.0, -4, None),
    ([1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 2, 4.0),  # counted from the lower edge, itself left out
    ([1.0, 2.0, 3.0], 3.0, 0, 9.0),            # nothing above the lower edge fits any room
    ([], 0.0, 5, 9.0),
])
def test_an_edge_on_stores_small_enough_to_read(store, a, room, edge):
    assert bands.next_edge(np.array(store), a, 9.0, room) == edge


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_an_edge_is_the_highest_whose_case_fits_the_cap(data):
    """Over sorted reduced costs with ties, and room drawn around the number of groups above the lower edge: the
    edge is the top when the band to the top fits, else the largest reduced cost b in the store with at most
    ``room`` groups in (a, b], so one more distinct value would not fit; None when not even the lowest value above
    a fits."""
    values = st.integers(0, 12).map(lambda v: v / 8.0)
    store = np.sort(np.array(data.draw(st.lists(values, min_size=0, max_size=40)), float))
    a = data.draw(values)
    top = max(a, data.draw(values)) + 1.0
    store = store[store <= top]
    above = store[store > a]
    room = data.draw(st.integers(-2, above.size + 2))
    b = bands.next_edge(store, a, top, room)
    if above.size <= room:
        assert b == top
    elif b is None:
        assert room < 1 or int(np.sum(above == above[0])) > room
    else:
        held = int(np.sum((store > a) & (store <= b)))
        assert a < b < top and b in store and 1 <= held <= room
        nxt = above[above > b]
        assert nxt.size and held + int(np.sum(above == nxt[0])) > room      # the next value would not fit


# ---------------------------------------------------------------- one case's pool

def _case(arm, w0, a, b):
    pool, sroot, _ = arm.pool_at(w0)
    got = set_join.collect(arm.scorer.join(), arm.scorer, arm.root.pi, arm.root.sigma, b, seen=pool.full_rows)
    order = np.argsort(got[6], kind="stable")
    store = tuple(x[order] for x in got)
    T = Fraction(_up(arm.best)) - Fraction(arm.root.bound)
    base_thr = _up(T - Fraction(a))
    i0, i1 = (int(np.searchsorted(store[6], x, "right")) for x in (a, b))
    return pool, sroot, store, base_thr, (i0, i1), bands.case(pool, sroot, store, arm.root, a, base_thr, i0, i1)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(5, 10), Q=st.integers(1, 3), frac=st.floats(0.5, 0.95),
       wide=st.floats(0.0, 1.0))
def test_a_case_holds_the_low_groups_and_the_band_with_one_more_unit_on_the_band(seed, n, Q, frac, wide):
    """A case's pool is the survivors at or below its base threshold, as the pool holds them, then the band's
    groups, each with the extra unit n after its last member and no other group with it; its bounds are the
    groups' own; its budget is rigorous: each band group's reduced cost less the lower edge rounded down and not
    negative, the others' unchanged, and a base of at most L + a in exact arithmetic."""
    assume(columns.feasible(n, Q, 1))
    arm = _Arm(seed, n, Q)
    assume(arm.best > Fraction(arm.root.bound))
    a = arm.threshold(frac)
    b = a + wide * (float(arm.rc.max()) - a) + 1e-9
    pool, sroot, store, base_thr, (i0, i1), (cpool, croot, budget, base) = _case(arm, a, a, b)
    nb, w = base.size, pool.members.shape[1]
    assert np.array_equal(base, np.flatnonzero(sroot.reduced_costs <= base_thr))
    assert len(cpool) == nb + (i1 - i0) and cpool.unit_indices.size == n + 1
    assert cpool.members.shape == (len(cpool), w + 1)
    assert np.array_equal(cpool.members[:nb, :w], pool.members[base]) and np.all(cpool.members[:nb, w] == -1)
    for row, src in zip(cpool.members[nb:], store[0][i0:i1]):
        m = int(np.sum(src >= 0))
        assert np.array_equal(row[:m], src[:m]) and row[m] == n and np.all(row[m + 1:] == -1)
        assert np.all(np.diff(row[:m + 1]) > 0)                              # ascending, the extra unit last
    assert not np.any(cpool.members[:nb] == n)
    assert np.array_equal(cpool.cost_lo, np.concatenate([pool.cost_lo[base], store[2][i0:i1]]))
    assert np.array_equal(cpool.cost_up, np.concatenate([pool.cost_up[base], store[3][i0:i1]]))
    r, bound = budget
    assert np.array_equal(r[:nb], sroot.reduced_costs[base])
    for x, rc in zip(r[nb:], store[6][i0:i1]):
        assert 0.0 <= Fraction(float(x)) <= Fraction(float(rc)) - Fraction(a)
        assert Fraction(float(rc)) - Fraction(a) - Fraction(float(x)) <= 2 * Fraction(math.ulp(float(rc)))
    assert Fraction(bound) <= Fraction(arm.root.bound) + Fraction(a)
    assert Fraction(arm.root.bound) + Fraction(a) - Fraction(bound) <= Fraction(math.ulp(bound))
    assert np.array_equal(croot.pi[:n], arm.root.pi) and croot.pi[n] == a and croot.sigma == arm.root.sigma


def test_a_band_that_holds_no_group_is_a_case_of_the_low_groups_alone():
    arm = _arm(0, 9, 3)
    a = arm.threshold(0.8)
    pool, sroot, store, base_thr, _, _ = _case(arm, a, a, a + 1.0)
    cpool, _, (r, _), base = bands.case(pool, sroot, store, arm.root, a, base_thr, 0, 0)
    assert len(cpool) == base.size and r.size == base.size and not np.any(cpool.members == arm.n)


# ---------------------------------------------------------------- where the stage does not run, or stops

def test_no_threshold_or_a_cutoff_at_the_target_leaves_the_stage_off():
    arm = _arm(0, 9, 3)
    for w0 in (-math.inf, 0.0):
        pool, sroot, _ = arm.pool_at(w0)
        off = bands.prove(arm.scorer, arm.root, pool, sroot, arm.k, arm.best, w0, 100, 10 ** 6)
        assert (off.status, off.cases, off.groups, off.nodes, off.work, off.closed) == ("off", 0, 0, 0, 0, False)
        assert off.reach == w0 and off.chosen is None
    high = _up(Fraction(_up(arm.best)) - Fraction(arm.root.bound))             # the cutoff holds the target already
    proof, *_ = arm.prove(high, 10 ** 6, upper=arm.best)
    assert proof.status == "off" and proof.reach == high


def test_without_a_join_the_stage_collects_nothing():
    arm = _arm(0, 9, 3)
    w0 = arm.threshold(0.8)
    pool, sroot, _ = arm.pool_at(w0)
    plain = streamed.Scorer(arm.idx, arm.Y, arm.Q, join=False)
    proof = bands.prove(plain, arm.root, pool, sroot, arm.k, arm.best, w0, 10 ** 6, 10 ** 6)
    assert (proof.status, proof.reach, proof.cases, proof.closed) == ("not_collected", w0, 0, False)


def test_more_groups_past_the_cutoff_than_the_cap_are_not_collected(monkeypatch):
    """The store may hold as many groups as the cap: one fewer than lie between the cutoff and the target, and the
    join stops; the stage then leaves the bound where the cutoff put it."""
    arm = _arm(0, 10, 3)
    w0 = arm.threshold(0.6)
    whole, *_ = arm.prove(w0, 10 ** 6, upper=arm.best)
    assert whole.groups > 1
    limits, real = [], set_join.collect

    def spy(*a, **k):
        if "seen" in k:                                    # the stage's walk; the survivors' own passes none
            limits.append(k["limit"])
        return real(*a, **k)

    monkeypatch.setattr(set_join, "collect", spy)
    proof, *_ = arm.prove(w0, whole.groups - 1, upper=arm.best)
    assert limits == [whole.groups - 1]
    assert (proof.status, proof.reach, proof.groups, proof.closed) == ("not_collected", w0, 0, False)
    assert arm.prove(w0, whole.groups, upper=arm.best)[0].groups == whole.groups


def test_a_stage_that_collects_nothing_says_why_when_verbose(caplog):
    """Each of the two reasons is one line under verbose, and no line by default."""
    arm = _arm(0, 10, 3)
    w0 = arm.threshold(0.6)
    pool, sroot, _ = arm.pool_at(w0)
    plain = streamed.Scorer(arm.idx, arm.Y, arm.Q, join=False)

    def said(scorer, cap, **kw):
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            proof = bands.prove(scorer, arm.root, pool, sroot, arm.k, arm.best, w0, cap, 10 ** 6, **kw)
        assert proof.status == "not_collected"
        return [r.getMessage() for r in _own_records(caplog) if r.name.endswith(".bands")]

    assert said(plain, 10 ** 6) == [] and said(arm.scorer, 1) == []
    why, end = said(plain, 10 ** 6, verbose=True)
    assert why == "bands: the groups past the cutoff are not collected: the set join does not apply to this arm"
    assert end.startswith("bands: not_collected, 0 cases, ")
    why, end = said(arm.scorer, 1, verbose=True)
    assert why.startswith("bands: the groups past the cutoff are not collected: more than 1 of them at or below "
                          "the target's threshold ")
    assert end.startswith("bands: not_collected, 0 cases, ")


def test_the_stage_hands_the_join_back_its_bit_array():
    arm = _arm(3, 10, 2)
    w0 = arm.threshold(0.8)
    arm.prove(w0, 10 ** 6, upper=arm.best)
    geo = arm.scorer.join()
    assert geo._bits is None and not geo._lent


def test_a_case_with_no_room_stops_the_stage_at_its_lower_edge(monkeypatch):
    """A cap that the stored groups of the first case fill leaves no room for a band: the stage stops where the
    cutoff put it. One more group of room and the first case runs. The collection is given its groups whatever the
    cap here, so the cap decides the room alone."""
    arm = _arm(3, 10, 2)
    w0 = arm.threshold(0.6)
    real = set_join.collect
    monkeypatch.setattr(set_join, "collect", lambda *a, **k: real(*a, **{**k, "limit": 10 ** 9}))
    whole, _, sroot, _ = arm.prove(w0, 10 ** 6, upper=arm.best)
    assert whole.groups > 0 and whole.status == "proved"
    T = Fraction(_up(arm.best)) - Fraction(arm.root.bound)
    base = int(np.sum(sroot.reduced_costs <= _up(T - Fraction(w0))))
    assert base > 0
    stuck, *_ = arm.prove(w0, base, upper=arm.best)
    assert (stuck.status, stuck.reach, stuck.cases, stuck.closed, stuck.lower) == ("no_room", w0, 0, False, math.inf)
    moved, *_ = arm.prove(w0, base + 1, upper=arm.best)
    assert moved.cases >= 1 and moved.reach > w0


@pytest.mark.parametrize("nodes, work, walks", [(0, None, 0), (10 ** 6, 0, 0), (10 ** 6, 1, 1)])
def test_a_spent_budget_stops_the_stage_before_a_case(nodes, work, walks):
    """No node left, or no group visit left for a case's own groups: the stage builds no case. With no node or no
    visit at all it does not collect the groups either."""
    arm = _arm(3, 10, 2)
    w0 = arm.threshold(0.8)
    pool, sroot, _ = arm.pool_at(w0)
    calls, real = [], vtree.search
    walked, collect = [], set_join.collect
    with pytest.MonkeyPatch.context() as m:
        m.setattr(vtree, "search", lambda *a, **k: calls.append(1) or real(*a, **k))
        m.setattr(set_join, "collect", lambda *a, **k: walked.append(1) or collect(*a, **k))
        proof = bands.prove(arm.scorer, arm.root, pool, sroot, arm.k, arm.best, w0, 10 ** 6, nodes, work_limit=work)
    assert not calls and len(walked) == walks
    assert (proof.status, proof.cases, proof.nodes, proof.reach, proof.closed) == ("node_limit", 0, 0, w0, False)


def test_the_cases_share_the_node_and_work_limits():
    """Each case is given what the cases before it left of the nodes and of the group visits, a case's own groups
    counted as visits when it is built."""
    arm = _arm(0, 10, 3)
    w0 = arm.threshold(0.5)
    seen, real = [], vtree.search

    def spy(pool, root, keep, k, best, node_limit, **kw):
        res = real(pool, root, keep, k, best, node_limit, **kw)
        seen.append((len(pool), int(node_limit), kw.get("work_limit"), res.nodes, res.work))
        return res

    with pytest.MonkeyPatch.context() as m:
        m.setattr(vtree, "search", spy)
        proof, *_ = arm.prove(w0, 39, node_limit=10 ** 6, work_limit=10 ** 9)
    assert len(seen) >= 3 and proof.cases == len(seen) and proof.status == "proved"
    nodes, work = 10 ** 6, 10 ** 9
    for size, node_limit, work_limit, used_nodes, used_work in seen:
        work -= size
        assert (node_limit, work_limit) == (nodes, work)
        nodes, work = nodes - used_nodes, work - used_work
    assert proof.nodes == 10 ** 6 - nodes and proof.work == 10 ** 9 - work


@pytest.mark.parametrize("kw, match", [
    (dict(cap=0), "cap"),
    (dict(cap=True), "cap"),
    (dict(cap=2.5), "cap"),
    (dict(node_limit=-1), "node_limit"),
    (dict(node_limit=1.5), "node_limit"),
    (dict(work_limit=-1), "work_limit"),
    (dict(w0=math.nan), "threshold"),
    (dict(w0=math.inf), "threshold"),
    (dict(threads=0), "threads"),
])
def test_the_stage_refuses_limits_that_are_not_counts(kw, match):
    arm = _arm(0, 9, 3)
    pool, sroot, _ = arm.pool_at(arm.threshold(0.8))
    args = dict(w0=arm.threshold(0.8), cap=100, node_limit=10 ** 6)
    args.update(kw)
    with pytest.raises(MlsynthConfigError, match=match):
        bands.prove(arm.scorer, arm.root, pool, sroot, arm.k, arm.best, args.pop("w0"), args.pop("cap"),
                    args.pop("node_limit"), **args)


def test_a_pool_that_is_not_the_survivors_at_the_threshold_is_refused():
    """The stage seeds the join with the pool's places and reads its reduced costs: a stored pool (no places), or
    one whose groups pass the threshold, is not the survivors' pool."""
    arm = _arm(0, 10, 3)
    w0 = arm.threshold(0.5)
    pool, sroot, _ = arm.pool_at(arm.threshold(0.75))
    assert float(np.max(sroot.reduced_costs)) > w0
    with pytest.raises(MlsynthConfigError, match="survivors"):
        bands.prove(arm.scorer, arm.root, pool, sroot, arm.k, arm.best, w0, 100, 10 ** 6)
    stored = columns.score_columns(arm.idx, arm.Y, arm.Q)
    with pytest.raises(MlsynthConfigError, match="survivors"):
        bands.prove(arm.scorer, arm.root, stored, columns.root_lp(stored, arm.k), arm.k, arm.best, w0, 100, 10 ** 6)


def test_a_pool_without_its_places_is_refused_though_every_group_is_at_or_below_the_threshold():
    """A stored pool holds no places to seed the join with. At a threshold no reduced cost passes, its size and
    its costs are those of the survivors' pool, and the missing places alone refuse it."""
    arm = _arm(0, 10, 3)
    stored = columns.score_columns(arm.idx, arm.Y, arm.Q)
    sroot = columns.root_lp(stored, arm.k)
    w0 = float(np.max(sroot.reduced_costs))
    assert stored.full_rows is None and len(stored) == np.asarray(sroot.reduced_costs).size and math.isfinite(w0)
    with pytest.raises(MlsynthConfigError, match="a pool with its places"):
        bands.prove(arm.scorer, arm.root, stored, sroot, arm.k, arm.best, w0, 100, 10 ** 6)


# ---------------------------------------------------------------- the log

def test_the_stage_is_silent_by_default_and_logs_each_case_when_verbose(caplog):
    arm = _arm(0, 10, 3)
    w0 = arm.threshold(0.5)
    with caplog.at_level(logging.DEBUG):
        quiet, *_ = arm.prove(w0, 39)
    assert not _own_records(caplog)
    with caplog.at_level(logging.INFO):
        loud, *_ = arm.prove(w0, 39, verbose=True)
    lines = [r.getMessage() for r in _own_records(caplog) if r.name.endswith(".bands")]
    assert (quiet.status, quiet.cases, quiet.upper, quiet.reach) == (loud.status, loud.cases, loud.upper, loud.reach)
    assert lines[0].startswith("bands: target ") and f"{loud.groups} groups past the cutoff" in lines[0]
    cases = [x for x in lines if x.startswith("band case ")]
    assert len(cases) == loud.cases >= 2
    for i, line in enumerate(cases, 1):
        assert line.startswith(f"band case {i}: reduced costs (") and " nodes, " in line and " group visits, " in line
    assert lines[-1].startswith(f"bands: {loud.status}, {loud.cases} cases") and "reach" in lines[-1]
    assert any(r.name.endswith(".set_join") for r in _own_records(caplog))     # the join's walk is logged with it


# ---------------------------------------------------------------- the stage inside the streamed solve

def _upper_of(arm, chosen):
    return sum((Fraction(float(arm.up[columns.column_index(g, arm.n)])) for g in _groups_of(chosen)), Fraction(0))


def test_a_solve_the_cap_stopped_short_of_a_proof_is_proved_by_the_bands():
    """A cap that lowers the cutoff under the arm's optimum: without the stage the solve returns its start design
    within a certified gap; with it, a case past the cutoff finds the optimum and the cases prove it."""
    arm = _arm(3, 9, 3)
    chosen0, d0, z = arm.solve(0.0005, 30, band_proof=False)
    assert d0["status"] == "certified_gap" and d0["band_proof"] == "off" and d0["band_cases"] == 0
    assert d0["cutoff"] < float(arm.best) < d0["objective_upper"]
    chosen, d, _ = arm.solve(0.0005, 30)
    assert d["status"] == "optimal" and d["band_proof"] == "proved" and d["band_cases"] >= 1
    assert d["band_groups"] >= 1 and d["band_nodes"] >= 1 and d["band_work"] >= 1
    assert _upper_of(arm, chosen) == arm.best and d["objective_upper"] == _up(arm.best)
    assert d["objective_value"] == pytest.approx(float(arm.best), rel=1e-12)
    assert d["dual_bound"] > d["cutoff"] and d["dual_bound"] > d0["dual_bound"]
    assert d["mip_gap"] < 1e-9 < d0["mip_gap"]
    assert d["search_nodes"] == d0["search_nodes"] + d["band_nodes"]
    assert d["search_work"] == d0["search_work"] + d["band_work"]


def test_a_start_that_is_the_optimum_is_proved_in_several_cases():
    """The start is the optimum and the cap cuts it: the survivors hold no design, and three cases of at most the
    cap's groups each prove that no design with a group past the cutoff beats it."""
    arm = _arm(0, 10, 3)
    chosen0, d0, z = arm.solve(0.0, 39, band_proof=False)
    assert (d0["status"], d0["search"]) == ("certified_gap", "no_survivor_design") and z == arm.best
    assert d0["dual_bound"] == d0["cutoff"]
    chosen, d, _ = arm.solve(0.0, 39)
    assert (d["status"], d["band_proof"]) == ("optimal", "proved") and d["band_cases"] >= 3
    assert _groups_of(chosen) == _groups_of(chosen0) and d["objective_upper"] == d0["objective_upper"]
    assert d["dual_bound"] > d0["dual_bound"] and d["mip_gap"] < 1e-9 < d0["mip_gap"]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(5, 10), Q=st.integers(1, 3), cap=st.integers(1, 300),
       rank=st.floats(0.0, 1.0), limit=st.sampled_from([None, None, None, 0, 1, 50]))
@example(seed=3, n=9, Q=3, cap=30, rank=0.0005, limit=None)       # a case finds the optimum
@example(seed=0, n=10, Q=3, cap=39, rank=0.0, limit=None)         # three cases prove the start
@example(seed=0, n=10, Q=3, cap=60, rank=0.02, limit=None)        # more groups past the cutoff than the cap
@example(seed=0, n=10, Q=3, cap=25, rank=0.0, limit=None)         # no room for a band
@example(seed=0, n=10, Q=3, cap=25, rank=0.5, limit=None)         # a lowered target, proved, short of the design
@example(seed=0, n=9, Q=3, cap=25, rank=0.0, limit=None)          # the survivors hold the optimum, above the cutoff
def test_the_bands_only_raise_the_bound_and_never_worsen_the_design(seed, n, Q, cap, rank, limit):
    """Over arms, group sizes, caps, start designs and node limits, the solve with the stage against the solve
    without it: the bound is at least as high and never past the arm's optimum, the design costs no more and is a
    design of the arm, a solve that was optimal stays as it was, a solve reported optimal returns the optimum, and
    where the stage did not run nothing changes."""
    assume(columns.feasible(n, Q, 1))
    arm = _arm(seed, n, Q) if (seed, n, Q) in {(0, 10, 3), (3, 9, 3), (0, 9, 3)} else _Arm(seed, n, Q)
    kw = {} if limit is None else dict(search_node_limit=limit)
    chosen0, d0, z = arm.solve(rank, cap, band_proof=False, **kw)
    chosen, d, _ = arm.solve(rank, cap, **kw)
    best_lo = min(arm.d_lo)
    for c, r in ((chosen0, d0), (chosen, d)):
        got = _groups_of(c)
        assert sorted(u for g in got for u in g) == list(range(n)) and len(got) >= arm.k
        assert Fraction(r["dual_bound"]) <= best_lo and arm.best <= Fraction(r["objective_upper"])
        assert Fraction(r["objective_upper"]) <= Fraction(_up(z))
        if r["status"] == "optimal":
            assert Fraction(r["objective_upper"]) == Fraction(_up(arm.best))
    assert d["dual_bound"] >= d0["dual_bound"] and d["objective_upper"] <= d0["objective_upper"]
    assert d0["band_proof"] == "off" and d0["band_cases"] == d0["band_groups"] == 0
    if d0["status"] == "optimal" or d["band_proof"] == "off":
        assert d["band_proof"] == "off" and _groups_of(chosen) == _groups_of(chosen0)
        assert (d["status"], d["dual_bound"], d["search_nodes"]) == (d0["status"], d0["dual_bound"], d0["search_nodes"])
    else:
        assert d["search_nodes"] == d0["search_nodes"] + d["band_nodes"]
        assert d["search_work"] == d0["search_work"] + d["band_work"]
        if d["status"] == "optimal":
            assert d["band_proof"] == "proved" and d["mip_gap"] < 1e-9
        if d["band_proof"] != "proved":
            assert d["status"] == "certified_gap"


def _stage_calls(mp):
    calls, real = [], bands.prove

    def spy(*a, **k):
        out = real(*a, **k)
        calls.append((a, k, out))
        return out
    mp.setattr(bands, "prove", spy)
    return calls


def test_the_stage_gets_the_cap_the_cutoffs_threshold_and_the_certificates_limits(monkeypatch):
    arm = _arm(0, 10, 3)
    calls = _stage_calls(monkeypatch)
    _, d, z = arm.solve(0.0, 39, certify_node_limit=10 ** 5, certify_work_limit=10 ** 8, search_node_limit=50,
                        search_work_limit=10 ** 6, search_threads=2)
    (a, k, out), = calls
    scorer, root, pool, sroot, kk, upper, w0, cap, nodes = a
    assert (kk, cap, upper) == (arm.k, 39, z) and len(pool) == d["columns_kept"] <= 39
    assert float(np.max(sroot.reduced_costs)) <= w0         # the cutoff's threshold: what the survivors were kept at
    assert w0 == pytest.approx(d["cutoff"] - d["lagrangian_bound"], rel=1e-9)
    assert "certify_nodes" not in d and nodes == 10 ** 5    # no certificate ran: its limits are the stage's, whole
    assert (k["work_limit"], k["threads"], k["verbose"]) == (10 ** 8, 2, False)
    assert (d["band_proof"], d["band_cases"], d["band_groups"]) == (out.status, out.cases, out.groups)


@pytest.mark.parametrize("work", [10 ** 8, None])
def test_the_stage_has_what_the_certificate_left_of_its_limits(monkeypatch, work):
    """Here the proof search is off and the certificate searches the survivors to the end: the stage is given the
    certificate's node limit less the nodes it used, and its work limit less its group visits (no limit stays
    none), not the proof search's."""
    arm = _arm(0, 9, 3)
    calls = _stage_calls(monkeypatch)
    _, d, _ = arm.solve(0.0, 25, search_node_limit=0, search_work_limit=5, certify_node_limit=10 ** 5,
                        certify_work_limit=work)
    assert d["search"] == "proved" and d["certify_nodes"] > 0 and d["certify_work"] > 0
    (a, k, out), = calls
    assert a[8] == 10 ** 5 - d["certify_nodes"]
    assert k["work_limit"] == (None if work is None else work - d["certify_work"])
    assert (d["band_proof"], d["status"]) == ("proved", "optimal")
    assert d["search_nodes"] == d["certify_nodes"] + d["band_nodes"]
    assert d["search_work"] == d["certify_work"] + d["band_work"]


@pytest.mark.parametrize("spent", ["nodes", "work"])
def test_the_stage_does_not_run_when_the_certificate_left_nothing(monkeypatch, spent):
    """A certificate that ended on the survivors with its last node, or its last group visit: the stage is off."""
    arm = _arm(0, 9, 3)
    calls = _stage_calls(monkeypatch)
    real = columns._certify

    def used_up(*a, **k):
        out = dict(real(*a, **k))
        out["nodes" if spent == "nodes" else "work"] = 10 ** 5 if spent == "nodes" else 10 ** 8
        return out

    monkeypatch.setattr(columns, "_certify", used_up)
    _, d, _ = arm.solve(0.0, 25, search_node_limit=0, certify_node_limit=10 ** 5, certify_work_limit=10 ** 8)
    assert d["search"] == "proved" and not calls
    assert (d["band_proof"], d["status"]) == ("off", "certified_gap") and d["dual_bound"] == d["cutoff"]


@pytest.mark.parametrize("kw, why", [
    (dict(search_node_limit=0), "no search ran on survivors that hold no design"),
    (dict(search_node_limit=1), "the survivors' search stopped at its limit"),
    (dict(certify_node_limit=0), "the certificate is off, and the stage spends its limits"),
    (dict(band_proof=False), "switched off"),
])
def test_the_stage_does_not_run_unless_the_survivors_were_searched_to_the_end(monkeypatch, kw, why):
    arm = _arm(0, 10, 3)
    calls = _stage_calls(monkeypatch)
    _, d, _ = arm.solve(0.0, 39, **kw)
    assert not calls, why
    assert (d["band_proof"], d["band_cases"], d["band_groups"], d["status"]) == ("off", 0, 0, "certified_gap")


def test_the_stage_does_not_run_on_a_solve_that_is_optimal_already(monkeypatch):
    arm = _arm(0, 10, 3)
    calls = _stage_calls(monkeypatch)
    _, d, _ = arm.solve(0.0, 10 ** 6)
    assert not calls and (d["status"], d["band_proof"]) == ("optimal", "off")


def test_a_stage_that_stops_short_reports_a_gap_and_keeps_what_its_cases_proved(monkeypatch):
    """The stage given one node less than its cases need: the solve is not optimal and warns, and its bound is at
    least what the cutoff gave and at most what the finished stage gives."""
    arm = _arm(0, 10, 3)
    _, whole, _ = arm.solve(0.0, 39)
    _, off, _ = arm.solve(0.0, 39, band_proof=False)
    real = bands.prove
    monkeypatch.setattr(bands, "prove", lambda *a, **k: real(*a[:8], whole["band_nodes"] - 1, *a[9:], **k))
    with pytest.warns(PangeoCertifiedGapWarning):
        _, d = streamed.solve_streamed(arm.idx, arm.Y, arm.Q, start=arm.start(0.0)[0], max_columns=39)
    assert (d["band_proof"], d["status"]) == ("node_limit", "certified_gap")
    assert 1 <= d["band_cases"] < whole["band_cases"]
    assert off["dual_bound"] < d["dual_bound"] < whole["dual_bound"]
    assert d["mip_gap"] > 1e-9


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_a_band_switch_that_is_not_a_bool_is_refused(bad):
    arm = _arm(0, 9, 3)
    with pytest.raises(MlsynthConfigError, match="band_proof"):
        streamed.solve_streamed(arm.idx, arm.Y, arm.Q, start=arm.start(0.5)[0], band_proof=bad)


def test_the_solve_logs_the_stage_when_verbose_and_nothing_by_default(caplog):
    arm = _arm(0, 10, 3)
    with caplog.at_level(logging.DEBUG):
        arm.solve(0.0, 39)
    assert not _own_records(caplog)
    with caplog.at_level(logging.INFO):
        _, d, _ = arm.solve(0.0, 39, verbose=True)
    lines = [r.getMessage() for r in _own_records(caplog)]
    assert any(x.startswith("bands: target ") for x in lines)
    assert sum(x.startswith("band case ") for x in lines) == d["band_cases"] >= 1
    assert any(x.startswith("bands: proved, ") for x in lines)
    assert lines.index(next(x for x in lines if x.startswith("bands: target "))) < \
        lines.index(next(x for x in lines if x.startswith("result: ")))


@pytest.mark.parametrize("on", [True, False])
def test_the_watch_is_told_the_stage_it_is_reading(monkeypatch, on):
    """The lines the watch logs while the cases' trees run are named for the stage, the last one of the solve."""
    arm = _arm(0, 10, 3)
    stages, real = [], columns._Watch.begin
    monkeypatch.setattr(columns._Watch, "begin",
                        lambda self, stage, subproblems=False: stages.append(stage) or real(self, stage, subproblems))
    _, d, _ = arm.solve(0.0, 39, verbose=True, band_proof=on)
    assert (d["band_proof"] == "proved") is on
    assert stages and (stages[-1] == "band proof") is on and stages.count("band proof") == int(on)


def test_the_solve_report_carries_the_stages_outcome():
    arm = _arm(0, 10, 3)
    _, d, _ = arm.solve(0.0, 39)
    report = MipSolveReport.from_diagnostics(d)
    assert (report.band_proof, report.band_cases, report.band_groups) == ("proved", d["band_cases"], d["band_groups"])
    off = MipSolveReport.from_diagnostics({k: v for k, v in d.items() if not k.startswith("band_")})
    assert (off.band_proof, off.band_cases, off.band_groups) == (None, None, None)
