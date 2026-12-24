"""PANGEO's proof past the storage cap (:mod:`.bands`): the designs whose largest reduced cost lies above the
cutoff, searched one band of reduced costs at a time, each case a pool within the cap.

The oracle is every design of a small arm, enumerated: each partition into groups of 2 to 2Q markets with at least k
groups, with its rigorous bounds and its groups' rigorous reduced costs. The stage's claim is checked against all
of them: no design it did not return, whose largest reduced cost is above the cutoff's threshold and at most the
stage's reach, has an upper bound below the stage's target.
"""
from __future__ import annotations

import dataclasses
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
        self.scorer._drawn = None                                    # as on a scorer no walk has been aimed on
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


def _tight(m, room=0.25, least=4):
    """A join's room past the cap small enough that an arm of a few hundred groups overflows a walk. At the least it
    has by default, 2^17 groups, one walk holds every group of the arms here."""
    m.setattr(streamed, "CUTOFF_ROOM", room)
    m.setattr(streamed, "CUTOFF_ROOM_LEAST", least)


def _walks(m):
    """The stage's walks as they are made: (threshold, limit, the places held, the collection or None)."""
    made, real = [], set_join.collect

    def spy(*a, **k):
        got = real(*a, **k)
        if "seen" in k:                                    # the stage's walks; the survivors' own pass no places
            made.append((float(a[4]), k["limit"], np.array(k["seen"]), got))
        return got

    m.setattr(set_join, "collect", spy)
    return made


class _Wide:
    """A 14-market arm in halves of at most three: 6461 groups, a few hundred of them between the thresholds the
    tests use, so that walks of a hundred groups or two are several. Its designs are too many to enumerate: the
    oracle is the stored exact solve's optimum, and the stage that collects every group in one walk."""

    def __init__(self, seed=1, n=14, Q=3):
        self.n, self.Q, self.idx, self.Y = n, Q, np.arange(n), _panel(seed, n)
        self.k = columns.min_groups(n, Q, 1)
        self.scorer = streamed.Scorer(self.idx, self.Y, Q)
        self.root = streamed.stream_root(self.scorer, self.k)
        every, eroot = streamed.survivors(streamed.Scorer(self.idx, self.Y, Q), self.root, math.inf)
        self.rc = np.asarray(eroot.reduced_costs, float)             # by place
        chosen, d = columns.solve_exact(self.idx, self.Y, Q)
        assert d["status"] == "optimal"
        rows = [columns.column_index(g, n) for g in _groups_of(chosen)]
        self.optimum = every.candidates(np.array(sorted(rows)))
        self.best = sum((Fraction(float(every.cost_up[j])) for j in rows), Fraction(0))
        self.r1 = max(float(self.rc[j]) for j in rows)               # the optimum's largest reduced cost
        self.far = self.best + 10 ** 6                               # a bound far above every target used

    def threshold(self, frac):
        return float(frac * float(self.best - Fraction(self.root.bound)))

    def prove(self, w0, cap, upper, **kw):
        pool, sroot = streamed.survivors(self.scorer, self.root, w0)
        self.scorer._drawn = None                                    # as on a scorer no walk has been aimed on
        kw.setdefault("node_limit", 10 ** 7)
        return bands.prove(self.scorer, self.root, pool, sroot, self.k, upper, w0, cap, **kw), pool


@functools.lru_cache(maxsize=None)
def _wide():
    return _Wide()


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
       limit=st.sampled_from([10 ** 7, 10 ** 7, 10 ** 7, 0, 1, 3, 20]), threads=st.sampled_from([None, None, 2]),
       room=st.sampled_from([None, None, 0.25, 0.5, 2.0]))
@example(seed=3, n=10, Q=2, frac=0.8, cap=10 ** 6, from_best=False, limit=10 ** 7, threads=None, room=None)
@example(seed=3, n=10, Q=2, frac=0.3, cap=10 ** 6, from_best=True, limit=10 ** 7, threads=None, room=None)  # lowered
@example(seed=11, n=9, Q=3, frac=0.7, cap=60, from_best=False, limit=10 ** 7, threads=None, room=None)
@example(seed=0, n=10, Q=3, frac=0.5, cap=39, from_best=False, limit=10 ** 7, threads=None, room=None)  # four cases
@example(seed=0, n=10, Q=2, frac=0.6, cap=25, from_best=False, limit=10 ** 7, threads=None, room=None)  # after a find
@example(seed=0, n=10, Q=3, frac=0.5, cap=39, from_best=False, limit=20, threads=None, room=None)   # stopped part way
@example(seed=0, n=10, Q=3, frac=0.6, cap=40, from_best=False, limit=10 ** 7, threads=None, room=0.25)  # an aimed walk
@example(seed=0, n=10, Q=3, frac=0.6, cap=40, from_best=False, limit=20, threads=None, room=0.25)   # and stopped
def test_no_design_in_reach_beats_the_target_unless_it_is_returned(seed, n, Q, frac, cap, from_best, limit, threads,
                                                                   room):
    """Over arms, group sizes, cutoffs on either side of half the allowance, caps down to one group, node limits,
    both trees, and a join's room from the default (one walk holds the arm) down to a quarter of the cap (several
    walks): every design the stage did not return, whose largest reduced cost is above the cutoff's threshold and at
    most the stage's reach, has an upper bound of at least the stage's target; a design it returns is a design of
    the arm, below the bound it started from, with one group past the cutoff; no case holds more groups than the
    cap; and no walk holds more than the join's limit, or a group a walk before it held."""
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
        if room is not None:
            _tight(m, room)
        most, walks = streamed.join_limit(cap), _walks(m)
        proof, pool, _, start = arm.prove(w0, cap, upper=arm.best if from_best else None, node_limit=limit,
                                          threads=threads)
    _check(arm, proof, w0, start)
    assert all(s <= cap for s in sizes) and len(sizes) >= proof.cases
    held, made = set(pool.full_rows.tolist()), [w for w in walks if w[3] is not None]
    for thr, lim, seen, got in made:
        places = set(got[5].tolist())
        assert lim == most and got[5].size <= most and set(seen.tolist()) == held and not places & held
        held |= places
    assert (proof.walks, proof.groups) == (len(made), sum(w[3][5].size for w in made))
    # A case the limit stopped ends the stage, short of that case; and no case starts from a base bound at or
    # past its own target, which a design found by an earlier case lowers.
    assert [st for st, _, _ in ended[:-1]] == ["proved"] * (len(ended) - 1)
    assert proof.cases == sum(st == "proved" for st, _, _ in ended)
    if ended and ended[-1][0] != "proved":
        assert proof.status == "node_limit"
    assert all(base < best for _, base, best in ended)
    assert proof.status in ("proved", "node_limit", "no_room", "not_collected", "off")
    if proof.status == "node_limit":
        assert limit < 10 ** 7
    if limit == 0:
        assert proof.cases == 0 and proof.nodes == 0


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 10), Q=st.integers(1, 3), frac=st.floats(0.5, 1.0),
       caps=st.lists(st.integers(20, 3000), min_size=2, max_size=3), room=st.sampled_from([None, 0.25, 1.0]))
@example(seed=0, n=10, Q=3, frac=0.6, caps=[40, 55], room=0.25)             # walks aimed by the draws
def test_the_answer_does_not_depend_on_where_the_cap_puts_the_edges(seed, n, Q, frac, caps, room):
    """With room for every case, whatever the cap and however many walks collect the groups: the stage ends proved,
    and its design's bound (or that it found none) and its target are the same for every cap, one that holds every
    group at once included."""
    assume(columns.feasible(n, Q, 1))
    arm = _Arm(seed, n, Q)
    assume(arm.best > Fraction(arm.root.bound))
    w0 = arm.threshold(frac)
    whole = arm.prove(w0, 10 ** 7)[0]
    assert whole.status in ("proved", "off") and whole.cases <= 1
    for cap in caps:
        with pytest.MonkeyPatch.context() as m:
            if room is not None:
                _tight(m, room)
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


def test_a_stage_that_collects_nothing_says_why_when_verbose(caplog, monkeypatch):
    """Each of the two reasons is one line under verbose, and no line by default: an arm with no set join, and
    groups above the reach of which more than a walk's limit lie at or below every threshold tried."""
    arm = _arm(0, 10, 3)
    w0 = arm.threshold(0.6)
    pool, sroot, _ = arm.pool_at(w0)
    plain = streamed.Scorer(arm.idx, arm.Y, arm.Q, join=False)

    def said(scorer, **kw):
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            proof = bands.prove(scorer, arm.root, pool, sroot, arm.k, arm.best, w0, 40, 10 ** 6, **kw)
        assert (proof.status, proof.reach, proof.cases, proof.walks, proof.closed) == ("not_collected", w0, 0, 0, False)
        return [r.getMessage() for r in _own_records(caplog) if r.name.endswith(".bands")]

    assert said(plain) == []
    why, end = said(plain, verbose=True)
    assert why == "bands: the groups past the cutoff are not collected: the set join does not apply to this arm"
    assert end.startswith("bands: not_collected, 0 cases, 0 walks, ")
    real = set_join.collect
    monkeypatch.setattr(set_join, "collect", lambda *a, **k: None if "seen" in k else real(*a, **k))
    assert said(arm.scorer) == []
    head, stopped, why, end = said(arm.scorer, verbose=True)
    assert head.startswith("bands: target ") and stopped.startswith("band walk 1: stopped past ")
    assert why.startswith(f"bands: the groups above {w0:.10g} are not collected: more than "
                          f"{streamed.join_limit(40)} of them at or below each of the 1 thresholds tried, the lowest ")
    assert end.startswith("bands: not_collected, 0 cases, 0 walks, ")


@pytest.mark.parametrize("wide, frac, cap", [(False, 0.8, 10 ** 6), (True, 0.6, 100)])
def test_no_case_is_searched_while_the_join_holds_its_bit_array(monkeypatch, wide, frac, cap):
    """A walk's bit array (78 MB on an 89-market arm in halves of three) goes back to the join before the walk's
    cases are searched, in a stage of one walk and in one of several: every walk borrows one, and none is held
    while a tree runs."""
    arm = _wide() if wide else _arm(3, 10, 2)
    if wide:
        _tight(monkeypatch)
    geo, held, lent, search, seed = arm.scorer.join(), [], [], vtree.search, set_join._seed
    monkeypatch.setattr(set_join, "_seed", lambda bits, seen: lent.append(geo._bits is bits) or seed(bits, seen))
    monkeypatch.setattr(vtree, "search", lambda *a, **k: held.append(geo._bits is not None) or search(*a, **k))
    proof = arm.prove(arm.threshold(frac), cap, arm.best)[0]
    assert proof.status == "proved" and proof.cases == len(held) >= 1 and not any(held)
    assert len(lent) >= proof.walks >= (2 if wide else 1) and all(lent)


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


# ---------------------------------------------------------------- the walks past the cutoff

@pytest.mark.parametrize("cap, room, least, want", [
    (20_000_000, 0.05, 1 << 17, 21_000_000),               # the default: a twentieth more
    (1000, 0.05, 1 << 17, 1000 + (1 << 17)),               # and never fewer than its least more
    (40, 0.25, 4, 50),
    (39, 0.25, 4, 48),                                     # the share is rounded down
    (1, 0.25, 4, 5),
])
def test_a_join_may_hold_the_caps_room_more_than_the_cap(monkeypatch, cap, room, least, want):
    _tight(monkeypatch, room, least)
    assert streamed.join_limit(cap) == want


def test_the_cutoffs_join_and_the_stages_walks_hold_the_same_room(monkeypatch):
    """One rule says how many groups a join may hold for a cap: the cutoff's walk and the stage's walks are given
    its limit, and the draws of both are sized by it."""
    arm = _wide()
    _tight(monkeypatch)
    limits, sized, real, draws = [], [], set_join.collect, streamed._draws
    monkeypatch.setattr(set_join, "collect", lambda *a, **k: limits.append(k.get("limit")) or real(*a, **k))
    monkeypatch.setattr(streamed, "_draws", lambda g, c, lim: sized.append((c, lim)) or draws(g, c, lim))
    sc = streamed.Scorer(arm.idx, arm.Y, arm.Q)
    streamed.cutoff_for(sc, arm.root, arm.best, 100)
    assert limits == [125] and sized == [(100, 125)]
    del limits[:], sized[:]
    arm.prove(arm.threshold(0.6), 100, arm.best)
    seeded = limits[1:]                                    # after the survivors' own collection, which has no limit
    assert limits[0] is None and len(seeded) >= 2 and set(seeded) == {125} and set(sized) == {(100, 125)}


class _Kept:
    """Draws as the stage keeps them, from arrays: each draw one group, and a record of what was asked for."""

    def __init__(self, first, full, groups=None):
        self._first, self._full = (np.sort(np.asarray(x, float)) for x in (first, full))
        self.groups = self._full.size if groups is None else groups
        self.asked = []

    def first(self):
        self.asked.append("first")
        return self._first, np.arange(1.0, self._first.size + 1) * (self.groups / max(self._first.size, 1))

    def full(self):
        self.asked.append("full")
        return self._full, np.arange(1.0, self._full.size + 1) * (self.groups / max(self._full.size, 1))


def test_a_walk_goes_to_the_top_when_every_group_not_held_fits_it():
    """With no more groups left in the arm than a walk holds, nothing is drawn and the one threshold is the top."""
    kept = _Kept([], [])
    assert list(bands.thresholds(kept, 1.0, 9.0, cap=20, limit=30, left=30)) == [9.0]
    assert kept.asked == []
    assert list(bands.thresholds(kept, 1.0, 9.0, cap=20, limit=30, left=31)) == [9.0]     # no draw above the edge
    assert kept.asked == ["first", "full"]


def test_a_walk_goes_to_the_top_first_when_the_first_draws_put_its_groups_within_the_limit():
    """A hundred groups, each drawn once in the full draws and one in ten in the first. One of the first draws lies
    above the edge: with four deviations that is at most (1 + 4 + 16) * 10 = 210 groups, within a limit of 210, and
    the walk tries the top before the full draws are made. One group fewer of limit and it does not."""
    full = np.arange(1.0, 101.0)
    kept = _Kept(full[9::10], full)                        # 10, 20, ..., 100
    got = bands.thresholds(kept, 90.5, 200.0, cap=150, limit=210, left=10 ** 6)
    assert next(got) == 200.0 and kept.asked == ["first"]
    rest = list(got)
    assert kept.asked == ["first", "full"] and rest == sorted(rest, reverse=True)
    assert all(90.5 < t < 200.0 for t in rest)
    kept = _Kept(full[9::10], full)                        # all the draws are made first, and find ten groups there
    assert next(bands.thresholds(kept, 90.5, 200.0, cap=150, limit=209, left=10 ** 6)) == 200.0
    assert kept.asked == ["first", "full"]


def test_a_walk_past_what_fits_aims_at_the_middle_of_the_room_and_then_halves_its_draws():
    """A hundred groups at reduced costs 1 to 100, each drawn once; ten are held, at or below 10.5. A walk that may
    hold 30 groups for a cap of 20 aims at 25 of them: the threshold 35. Each threshold after it has half the draws
    of the one before between the edge and itself, down to the lowest draw above the edge."""
    rc = np.arange(1.0, 101.0)
    kept = _Kept(rc, rc)
    assert list(bands.thresholds(kept, 10.5, 100.5, cap=20, limit=30, left=90)) == [35.0, 23.0, 17.0, 14.0, 12.0, 11.0]
    assert list(bands.thresholds(kept, 10.5, 20.0, cap=20, limit=30, left=90)) == [20.0, 17.0, 14.0, 12.0, 11.0]
    assert list(bands.thresholds(kept, 99.5, 100.5, cap=20, limit=30, left=90)) == [100.5, 100.0]
    assert list(bands.thresholds(kept, 100.0, 100.5, cap=20, limit=30, left=90)) == [100.5]
    twins = _Kept(np.repeat(rc, 3), np.repeat(rc, 3), groups=100)          # each group drawn three times
    assert list(bands.thresholds(twins, 10.5, 100.5, cap=20, limit=30, left=90)) == [35.0, 23.0, 17.0, 14.0, 12.0, 11.0]


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_a_walks_thresholds_fall_from_at_most_the_top_to_the_lowest_draw_above_the_edge(data):
    """Over draws with ties, edges, tops, caps, limits and counts of groups left: the thresholds are above the edge
    and at most the top, each lower than the one before, each the top or a drawn reduced cost; the one threshold is
    the top when the groups left fit the limit; and the last is the lowest draw above the edge, or the top where no
    draw lies between the two."""
    values = st.integers(0, 40).map(lambda v: v / 4.0)
    full = np.sort(np.array(data.draw(st.lists(values, min_size=0, max_size=60)), float))
    first = full[::data.draw(st.integers(1, 8))]
    a = data.draw(values)
    top = a + data.draw(st.integers(1, 40)) / 4.0
    cap = data.draw(st.integers(1, 50))
    limit = cap + data.draw(st.integers(1, 30))
    left = data.draw(st.integers(0, 200))
    kept = _Kept(first, full, groups=data.draw(st.integers(1, 500)))
    got = list(bands.thresholds(kept, a, top, cap, limit, left))
    assert got and all(a < t <= top for t in got) and all(x > y for x, y in zip(got, got[1:]))
    assert all(t == top or t in full for t in got)
    if left <= limit:
        assert got == [top] and kept.asked == []
    else:
        between = full[(full > a) & (full < top)]
        assert got[-1] == (float(between[0]) if between.size else top)
        assert len(got) <= 3 + int(math.log2(full.size + 1))


def test_the_draws_are_the_cutoffs_and_each_is_made_once(monkeypatch):
    """The draws that aim a walk: the first share and then all of them, from one stream seeded 0, sized by the cap
    and the join's limit. Each is drawn when first asked for and kept, and the interpreter's global stream is not
    read."""
    arm = _arm(0, 10, 3)
    cap, limit = 40, 50
    share = streamed._draws(arm.scorer.groups, cap, limit) / arm.scorer.groups
    rng = np.random.default_rng(0)
    want = [streamed._sampled(arm.scorer, arm.root, rng, streamed.CUTOFF_FIRST * share),
            streamed._sampled(arm.scorer, arm.root, rng, share)]
    assert want[0][0].size < want[1][0].size
    shares, real = [], streamed._sampled
    monkeypatch.setattr(streamed, "_sampled", lambda s, r, g, sh: shares.append(sh) or real(s, r, g, sh))
    np.random.seed(7)
    after = np.random.random()
    np.random.seed(7)
    kept = streamed.Draws(arm.scorer, arm.root, cap, limit)
    assert kept.groups == arm.scorer.groups and shares == []
    for _ in range(2):
        for got, (rc, below) in zip((kept.first(), kept.full()), want):
            assert np.array_equal(got[0], rc) and np.array_equal(got[1], below)
    assert shares == [streamed.CUTOFF_FIRST * share, share] and np.random.random() == after
    alone = streamed.Draws(arm.scorer, arm.root, cap, limit).full()        # asked for first, it follows the first share
    assert np.array_equal(alone[0], want[1][0]) and np.array_equal(alone[1], want[1][1])


def test_the_draws_kept_are_copies_made_once_the_sample_is_scored(monkeypatch):
    """The arrays a scorer keeps are copies made after the sample is scored and sorted, not the arrays the sampler
    sorted into: those are allocated while its scratch (the drawn rows and their scores) is live, and kept, they
    hold the freed scratch in the process beneath them. On an 89-market arm in halves of three the draws for a
    limit of 20 million groups are 14 MB and kept that way were 47 MB resident, and for 5 million, 56 MB and
    187 MB."""
    arm = _arm(0, 10, 3)
    made, real = [], streamed._sampled
    monkeypatch.setattr(streamed, "_sampled", lambda s, r, g, sh: made.append(real(s, r, g, sh)) or made[-1])
    kept = streamed.Draws(arm.scorer, arm.root, 40, 50)
    got = [kept.first(), kept.full()]
    assert len(made) == 2 and made[0][0].size < made[1][0].size
    for (rc, below), (drawn, under) in zip(got, made):
        assert rc is not drawn and below is not under and rc.flags.owndata and below.flags.owndata
        assert not np.shares_memory(rc, drawn) and not np.shares_memory(below, under)
        assert np.array_equal(rc, drawn) and np.array_equal(below, under) and rc.dtype == drawn.dtype
    assert kept.first() is got[0] and kept.full() is got[1]


def test_a_scorer_keeps_its_draws_for_the_same_duals_cap_and_limit():
    """The draws are the scorer's while the duals, the cap and the limit are the ones they were made for; any other
    of the three gets draws of its own, which take their place."""
    arm = _arm(0, 10, 3)
    sc = streamed.Scorer(arm.idx, arm.Y, arm.Q)
    kept = streamed.draws_for(sc, arm.root, 40, 50)
    assert isinstance(kept, streamed.Draws) and streamed.draws_for(sc, arm.root, 40, 50) is kept
    moved = columns.RootLP(np.asarray(arm.root.pi, float) + 1.0, arm.root.sigma, arm.root.reduced_costs,
                           arm.root.bound, arm.root.bound, 0, 0)
    lifted = columns.RootLP(arm.root.pi, float(arm.root.sigma) + 1.0, arm.root.reduced_costs, arm.root.bound,
                            arm.root.bound, 0, 0)
    for root, cap, limit in ((arm.root, 41, 50), (arm.root, 40, 51), (moved, 40, 50), (lifted, 40, 50)):
        kept = streamed.draws_for(sc, arm.root, 40, 50)                    # each differs from these in one thing
        other = streamed.draws_for(sc, root, cap, limit)
        assert other is not kept and streamed.draws_for(sc, root, cap, limit) is other
        assert streamed.draws_for(sc, arm.root, 40, 50) is not other
    assert streamed.draws_for(streamed.Scorer(arm.idx, arm.Y, arm.Q), arm.root, 40, 50) is not kept


def test_the_stage_reads_the_draws_the_cutoff_made(monkeypatch):
    """The cutoff's walk and the walks past it are aimed by one sample (CLAUDE.md invariant 12): a stage on the
    scorer the cutoff was found on draws nothing, though its walks are several and aimed by all the draws; on a
    scorer with no draws kept it makes the same draws itself."""
    arm = _wide()
    _tight(monkeypatch)
    shares, real = [], streamed._sampled
    monkeypatch.setattr(streamed, "_sampled", lambda s, r, g, sh: shares.append(sh) or real(s, r, g, sh))
    sc = streamed.Scorer(arm.idx, arm.Y, arm.Q)
    cut, count = streamed.cutoff_for(sc, arm.root, arm.best, 170)
    assert count <= 170 and len(shares) == 2 and shares[0] == streamed.CUTOFF_FIRST * shares[1]
    w0 = streamed.threshold(arm.root, cut)
    pool, sroot = streamed.survivors(sc, arm.root, w0)
    proof = bands.prove(sc, arm.root, pool, sroot, arm.k, arm.best, w0, 170, 10 ** 7)
    assert (proof.status, proof.closed) == ("proved", True) and proof.walks >= 2 and len(shares) == 2
    alone, _ = arm.prove(w0, 170, arm.best)
    assert alone == proof and shares[2:] == shares[:2]


@pytest.mark.parametrize("cap, drawn", [(660, False), (600, True)])
def test_the_stage_draws_only_when_the_groups_not_held_pass_a_walks_limit(monkeypatch, cap, drawn):
    """An arm of 837 groups, 37 of them held at the cutoff. A walk that may hold the 800 others goes to the target's
    threshold with nothing drawn, though the arm has more groups than the walk holds; one that may hold 750 draws
    before it walks."""
    arm = _arm(0, 10, 3)
    w0 = arm.threshold(0.6)
    _tight(monkeypatch)
    limit = streamed.join_limit(cap)
    shares, real = [], streamed._sampled
    monkeypatch.setattr(streamed, "_sampled", lambda s, r, g, sh: shares.append(sh) or real(s, r, g, sh))
    walks = _walks(monkeypatch)
    proof, pool, _, start = arm.prove(w0, cap, upper=max(arm.d_up))
    left = arm.scorer.groups - len(pool)
    assert (left <= limit) == (not drawn) and limit < arm.scorer.groups
    assert bool(shares) == drawn and proof.status == "proved" and proof.walks == len(walks) == 1
    L = Fraction(arm.root.bound)
    assert walks[0][0] == _up(Fraction(bands.first_target(float(arm.root.bound), w0, start)[0]) - L)


@pytest.mark.parametrize("kept", ["one bit a place", "a hash set"])
@pytest.mark.parametrize("cap, far", [(100, False), (170, True)])
def test_groups_that_no_walk_holds_at_once_are_collected_a_walk_at_a_time(monkeypatch, kept, cap, far):
    """More groups lie between the cutoff and the target than a walk may hold, with the optimum in hand (the cases
    prove it) and with a bound far above it (the target is lowered, and a case past the first walk finds the
    optimum). Each walk is seeded with every group at or below the stage's reach, meets none of them as new, holds
    no more than the join's limit, and returns every group above the reach and at or below its threshold: no group
    held is collected or scored again. The draws are made once. The stage ends as it does when one walk holds every
    group, on the stored exact solve's optimum. So it is with the join's places kept one bit each or in a hash set,
    which is seeded differently."""
    arm = _wide()
    w0, upper = arm.threshold(0.6), (arm.far if far else arm.best)
    assert w0 < arm.r1
    whole, pool = arm.prove(w0, 10 ** 6, upper)
    assert (whole.status, whole.walks, whole.closed) == ("proved", 1, True)
    assert whole.upper == arm.best or (whole.upper is None and not far)
    _tight(monkeypatch)
    if kept == "a hash set":
        monkeypatch.setattr(set_join, "SET_BITS", 0)
    limit = streamed.join_limit(cap)
    assert limit < whole.groups
    shares, real = [], streamed._sampled
    monkeypatch.setattr(streamed, "_sampled", lambda s, r, g, sh: shares.append(sh) or real(s, r, g, sh))
    met, join = [], set_join._join_all
    monkeypatch.setattr(set_join, "_join_all", lambda *a, **k: met.append(join(*a, **k)) or met[-1])
    walks = _walks(monkeypatch)
    proof, _ = arm.prove(w0, cap, upper)
    made = [w for w in walks if w[3] is not None]
    assert proof.status == "proved" and proof.walks == len(made) >= 2 and len(made) == len(walks)
    assert (proof.upper, proof.closed) == (whole.upper, whole.closed)
    held, edge = set(pool.full_rows.tolist()), w0
    for (thr, lim, seen, got), new in zip(made, met[1:]):                # met[0] is the survivors' own collection
        places = set(got[5].tolist())
        assert lim == limit and len(places) == got[5].size <= limit
        assert seen.size == len(held) and set(seen.tolist()) == held
        assert places <= set(new[0].tolist()) and not held & set(new[0].tolist())      # no group held is met as new
        assert places == set(np.flatnonzero((arm.rc > edge) & (arm.rc <= thr)).tolist())
        held, edge = held | places, thr
    assert edge >= proof.reach and proof.groups == len(held) - len(pool)
    assert len(shares) == 2 and shares[0] < shares[1]                    # the first share and the whole, once each
    geo = arm.scorer.join()
    assert geo._bits is None and not geo._lent


def test_a_walk_that_meets_more_than_its_limit_is_made_again_lower(monkeypatch):
    """The draws only aim a walk. One the join stops past its limit is made again at the next lower threshold, with
    the same places held, and the stage ends as it does when every walk fits."""
    arm = _wide()
    w0 = arm.threshold(0.6)
    _tight(monkeypatch)
    plain, _ = arm.prove(w0, 170, arm.far)
    tried, real = [], set_join.collect

    def stopped_twice(*a, **k):
        if "seen" not in k:
            return real(*a, **k)
        tried.append((float(a[4]), len(k["seen"])))
        return None if len(tried) <= 2 else real(*a, **k)

    monkeypatch.setattr(set_join, "collect", stopped_twice)
    proof, _ = arm.prove(w0, 170, arm.far)
    assert tried[0][0] > tried[1][0] > tried[2][0] > w0 and len({held for _, held in tried[:3]}) == 1
    assert (proof.status, proof.upper, proof.closed) == ("proved", plain.upper, plain.closed)
    assert proof.upper == arm.best and proof.walks == len(tried) - 2 >= plain.walks


def test_groups_no_threshold_fits_are_not_collected_and_the_cases_before_them_stand(monkeypatch):
    """After a first walk and its cases, every threshold of the next walk is stopped past the limit: the stage ends
    there, not collected, with the reach, the cases and the bound of the first walk's groups."""
    arm = _wide()
    w0 = arm.threshold(0.6)
    _tight(monkeypatch)
    tried, real = [], set_join.collect

    def one_walk(*a, **k):
        if "seen" not in k:
            return real(*a, **k)
        tried.append(float(a[4]))
        return real(*a, **k) if len(tried) == 1 else None

    monkeypatch.setattr(set_join, "collect", one_walk)
    proof, _ = arm.prove(w0, 170, arm.far)
    assert len(tried) >= 4 and all(x > y for x, y in zip(tried[1:], tried[2:]))     # the second walk's, falling
    assert (proof.status, proof.walks, proof.closed) == ("not_collected", 1, False)
    assert proof.cases >= 1 and math.isfinite(proof.lower) and proof.reach == tried[0] < tried[-1]
    assert proof.lower >= float(arm.root.bound) + w0
    assert proof.groups == int(np.sum((arm.rc > w0) & (arm.rc <= tried[0])))


@pytest.mark.parametrize("spent", ["nodes", "work"])
def test_a_budget_spent_by_a_walks_cases_ends_the_stage_before_the_next_walk(monkeypatch, spent):
    """The last case of the first walk's groups uses the last node, or the last group visit: no second walk is
    made, and the stage reports the limit with the first walk's cases."""
    arm = _wide()
    w0 = arm.threshold(0.6)
    _tight(monkeypatch)
    order, search = [], vtree.search

    def run(last=None):
        del order[:]

        def spy(pool, root, keep, k, best, node_limit, **kw):
            res = search(pool, root, keep, k, best, node_limit, **kw)
            order.append("case")
            if order.count("case") == last:
                res = dataclasses.replace(res, **({"nodes": node_limit} if spent == "nodes" else
                                                  {"work": kw["work_limit"]}))
            return res

        with pytest.MonkeyPatch.context() as m:
            m.setattr(vtree, "search", spy)
            collect = set_join.collect
            m.setattr(set_join, "collect",
                      lambda *a, **k: (order.append("walk") if "seen" in k else None) or collect(*a, **k))
            return arm.prove(w0, 170, arm.far, node_limit=10 ** 6, work_limit=10 ** 9)[0]

    whole = run()
    assert whole.status == "proved" and order.count("walk") >= 2
    first = order[1:].index("walk")                                        # the cases before the second walk
    assert first >= 1
    proof = run(last=first)
    assert order == ["walk"] + ["case"] * first
    assert (proof.status, proof.walks, proof.cases, proof.closed) == ("node_limit", 1, first, False)
    assert w0 < proof.reach < whole.reach


def test_a_walk_after_a_design_is_found_goes_no_higher_than_that_designs_threshold(monkeypatch):
    """A design found among an earlier walk's groups lowers the target: the walks after it stop at the new target's
    threshold, below the one the stage began with."""
    arm = _wide()
    w0 = arm.threshold(0.6)
    _tight(monkeypatch)
    L, events, search = Fraction(arm.root.bound), [], vtree.search

    def spy(pool, root, keep, k, best, node_limit, **kw):
        res = search(pool, root, keep, k, best, node_limit, **kw)
        if res.rows.size:
            events.append(("found", _up(Fraction(float(res.upper)) - L)))
        return res

    monkeypatch.setattr(vtree, "search", spy)
    collect = set_join.collect
    monkeypatch.setattr(set_join, "collect", lambda *a, **k: (events.append(("walk", float(a[4]))) if "seen" in k
                                                              else None) or collect(*a, **k))
    proof, _ = arm.prove(w0, 170, arm.far)
    top0 = _up(Fraction(bands.first_target(float(arm.root.bound), w0, arm.far)[0]) - L)
    assert proof.status == "proved" and proof.upper == arm.best
    finds = [i for i, e in enumerate(events) if e[0] == "found"]
    assert finds and any(e[0] == "walk" for e in events[finds[0]:])        # a walk after the first find
    top = top0
    for kind, x in events:
        if kind == "found":
            top = min(top, x)
        else:
            assert x <= top
    assert top < top0 and events[-1] == ("walk", top) or events[-1][0] == "found"


def test_the_stage_logs_each_walk_when_verbose_and_nothing_by_default(caplog, monkeypatch):
    arm = _wide()
    w0 = arm.threshold(0.6)
    _tight(monkeypatch)
    with caplog.at_level(logging.DEBUG):
        quiet, _ = arm.prove(w0, 170, arm.far)
    assert not _own_records(caplog)
    tried, real = [], set_join.collect

    def stopped_once(*a, **k):
        if "seen" not in k:
            return real(*a, **k)
        tried.append(float(a[4]))
        return None if len(tried) == 1 else real(*a, **k)

    monkeypatch.setattr(set_join, "collect", stopped_once)
    with caplog.at_level(logging.INFO):
        loud, _ = arm.prove(w0, 170, arm.far, verbose=True)
    lines = [r.getMessage() for r in _own_records(caplog) if r.name.endswith(".bands")]
    assert (quiet.status, quiet.upper) == (loud.status, loud.upper) == ("proved", arm.best) and loud.walks >= 2
    assert lines[0].startswith("bands: target ") and "a walk holds at most 212" in lines[0]
    assert lines[1] == f"band walk 1: stopped past 212 groups above {w0:.10g} and at or below {tried[0]:.10g}"
    walks = [x for x in lines if x.startswith("band walk ") and " groups, " in x]
    assert len(walks) == loud.walks == len(tried) - 1
    for i, (line, thr) in enumerate(zip(walks, tried[1:]), 1):
        assert line.startswith(f"band walk {i}: reduced costs (") and f", {thr:.10g}], " in line and " held, " in line
    assert sum(x.startswith("band case ") for x in lines) == loud.cases
    assert lines[-1].startswith(f"bands: proved, {loud.cases} cases, {loud.walks} walks, reach ")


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
    assert lines[0].startswith("bands: target ") and f"{len(arm.pool_at(w0)[0])} groups stored at or below" in lines[0]
    walks = [x for x in lines if x.startswith("band walk ")]
    assert len(walks) == loud.walks == 1 and lines[1] == walks[0]
    assert walks[0].startswith(f"band walk 1: reduced costs ({w0:.10g}, ") and f"], {loud.groups} groups, " in walks[0]
    cases = [x for x in lines if x.startswith("band case ")]
    assert len(cases) == loud.cases >= 2
    for i, line in enumerate(cases, 1):
        assert line.startswith(f"band case {i}: reduced costs (") and " nodes, " in line and " group visits, " in line
    assert lines[-1].startswith(f"bands: {loud.status}, {loud.cases} cases, 1 walks, reach ")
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
    assert d["band_groups"] >= 1 and d["band_nodes"] >= 1 and d["band_work"] >= 1 and d["band_walks"] == 1
    assert _upper_of(arm, chosen) == arm.best and d["objective_upper"] == _up(arm.best)
    assert d["objective_value"] == pytest.approx(float(arm.best), rel=1e-12)
    assert d["dual_bound"] > d["cutoff"] and d["dual_bound"] > d0["dual_bound"]
    assert d["mip_gap"] < 1e-9 < d0["mip_gap"]
    assert d["search_nodes"] == d0["search_nodes"] + d["band_nodes"]
    assert d["search_work"] == d0["search_work"] + d["band_work"]


@pytest.mark.parametrize("tight", [True, False])
def test_a_solve_whose_groups_past_the_cutoff_fit_no_walk_is_proved_a_walk_at_a_time(monkeypatch, tight):
    """A 14-market arm from its optimum under a cap of 170 groups: the cutoff falls below the optimum, and some 390
    groups lie between it and the optimum's threshold. With room for 212 groups a walk the stage collects them in
    several walks, with the default room in one, and either way the cases prove the optimum."""
    arm = _wide()
    if tight:
        _tight(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen0, d0 = streamed.solve_streamed(arm.idx, arm.Y, arm.Q, start=arm.optimum, max_columns=170,
                                              band_proof=False)
        chosen, d = streamed.solve_streamed(arm.idx, arm.Y, arm.Q, start=arm.optimum, max_columns=170)
    assert (d0["status"], d0["band_proof"], d0["band_walks"]) == ("certified_gap", "off", 0)
    assert (d["status"], d["band_proof"]) == ("optimal", "proved") and d["mip_gap"] < 1e-9 < d0["mip_gap"]
    assert _groups_of(chosen) == _groups_of(chosen0) == _groups_of(arm.optimum)
    w0 = streamed.threshold(arm.root, Fraction(d["cutoff"]))
    between = int(np.sum((arm.rc > w0) & (arm.rc <= arm.threshold(1.0))))
    assert d["band_groups"] == between > streamed.join_limit(170) * tight
    assert (d["band_walks"] >= 2) == tight and d["band_walks"] >= 1 and d["band_cases"] >= d["band_walks"]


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
    assert d0["band_proof"] == "off" and d0["band_cases"] == d0["band_groups"] == d0["band_walks"] == 0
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
    assert (d["band_proof"], d["band_cases"], d["band_groups"], d["band_walks"]) == (out.status, out.cases,
                                                                                     out.groups, out.walks)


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
    assert report.band_walks == d["band_walks"] == 1
    off = MipSolveReport.from_diagnostics({k: v for k, v in d.items() if not k.startswith("band_")})
    assert (off.band_proof, off.band_cases, off.band_groups, off.band_walks) == (None, None, None, None)
