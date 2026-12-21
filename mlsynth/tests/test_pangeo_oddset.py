"""Odd-set cuts at PANGEO's root LP (:mod:`.oddset`).

For a set S of markets with |S| odd, every exact cover x holds a group meeting S in an odd number of markets, since
the groups' intersections with S sum to |S|: sum over the groups G with |G n S| odd of x_G is at least 1. For pairs
these are Edmonds' blossom inequalities x(delta(S)) >= 1. A fractional LP point whose support meets S evenly in every
group violates the cut by 1. The cut LP's Lagrangian bound holds for any multipliers of the right signs, over every
design whose groups lie in its scope; its filter keeps every group of every design below the scope's incumbent.
"""
from __future__ import annotations

import dataclasses
import itertools
import logging
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, oddset, popmusic, vtree
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport
from mlsynth.utils.solvers import cover_simplex
from mlsynth.utils.solvers.cover_simplex import CoverLP

ENGINE = cover_simplex.__name__
needs_numba = pytest.mark.skipif(not columns._NUMBA, reason="numba not installed")
# "cover" is the library's simplex, the cut LP's master with numba; "linprog" is scipy's, the master without it.
MASTERS = ["linprog", pytest.param("cover", marks=needs_numba)]


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _setup(seed, n, Q):
    pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
    k = columns.min_groups(n, Q, 1)
    return pool, k, columns.root_lp(pool, k)


# (seed, markets, Q). CUT's root LP point is fractional and admits odd sets: the cut bound rises from 8.29 to 10.63.
# CUT3 is a Q = 3 panel whose point admits them too. NOCUT's point admits none.
CUT = (3, 8, 2)
CUT3 = (0, 9, 3)
NOCUT = (0, 8, 2)


def _designs(pool, n, k):
    """Every exact cover of the n markets by pool groups with at least k groups: (rows, exact cost upper bound)."""
    rows = [tuple(int(p) for p in r if p >= 0) for r in pool.members]
    by_first = {}
    for j, r in enumerate(rows):
        by_first.setdefault(r[0], []).append(j)
    out = []

    def go(left, acc):
        if not left:
            if len(acc) >= k:
                out.append(list(acc))
            return
        for j in by_first.get(min(left), []):
            if set(rows[j]) <= left:
                go(left - set(rows[j]), acc + [j])

    go(set(range(n)), [])
    return [(d, sum((Fraction(float(pool.cost_up[j])) for j in d), Fraction(0))) for d in out]


def _opt(pool, n, k):
    return min(float(sum(pool.cost[j] for j in d)) for d, _ in _designs(pool, n, k))


def _start(pool, root, k, Q):
    s = cover.start_design(pool, root, k, Q)
    rows = np.asarray(s.rows, dtype=np.int64)
    return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0)), rows


# --- the reference separation -------------------------------------------------------------------------------------

def _reference(members, n, cap):
    """The odd sets of :func:`oddset.odd_sets`, in Python integers: the reduced row echelon form of the rows' market
    masks over GF(2) (pivot each row's lowest set bit), the null space basis from its free columns in increasing
    order, the odd ones kept and each even one made odd by adding the odd one of fewest markets (the first such in
    the basis), that one first and the others in basis order up to ``cap`` in all, then sorted by size, stably."""
    piv = {}
    for g in members:
        r = 0
        for u in g:
            if u >= 0:
                r ^= 1 << int(u)
        for c, pr in piv.items():
            if (r >> c) & 1:
                r ^= pr
        if r:
            c = (r & -r).bit_length() - 1
            for c2 in list(piv):
                if (piv[c2] >> c) & 1:
                    piv[c2] ^= r
            piv[c] = r
    basis = []
    for f in range(n):
        if f in piv:
            continue
        s = 1 << f
        for c, pr in piv.items():
            if (pr >> f) & 1:
                s |= 1 << c
        basis.append(s)
    pop = lambda s: bin(s).count("1")  # noqa: E731
    odd = [s for s in basis if pop(s) % 2 == 1]
    if not odd:
        return []
    s0 = min(odd, key=pop)
    out = [s0]
    for s in basis:
        if len(out) >= cap:
            break
        if s != s0:
            out.append(s if pop(s) % 2 == 1 else s ^ s0)
    return sorted(out, key=pop)


def _numpy_reference(members, n, cap):
    """The same sets by a column-by-column elimination in numpy words (the separation before rows were held as
    Python integers): for each market in increasing order, the first unused row holding it becomes its pivot row
    and is XORed into every other row holding it; the basis is read off the free columns as in :func:`_reference`."""
    W = oddset.words(n)
    A = oddset.group_words(members, n)
    one = np.uint64(1)
    used = np.zeros(A.shape[0], dtype=bool)
    piv = np.full(n, -1, dtype=np.int64)
    for c in range(n):
        col = ((A[:, c >> 6] >> np.uint64(c & 63)) & one).astype(bool)
        cand = col & ~used
        if not cand.any():
            continue
        r = int(np.argmax(cand))
        used[r] = True
        piv[c] = r
        col[r] = False
        A[col] ^= A[r]
    free = np.flatnonzero(piv < 0)
    if free.size == 0:
        return []
    B = np.zeros((free.size, W), dtype=np.uint64)
    B[np.arange(free.size), free >> 6] = np.left_shift(one, (free & 63).astype(np.uint64))
    fw, fb = free >> 6, (free & 63).astype(np.uint64)
    for c in np.flatnonzero(piv >= 0):
        holds = ((A[piv[c], fw] >> fb) & one).astype(bool)
        B[holds, c >> 6] |= np.left_shift(one, np.uint64(c & 63))
    size = oddset._popcount(B).sum(axis=1)
    odd = size % 2 == 1
    if not odd.any():
        return []
    first = int(np.flatnonzero(odd)[np.argmin(size[odd])])
    rest = np.delete(np.arange(free.size), first)[:cap - 1]
    out = np.vstack([B[first:first + 1], B[rest]])
    out[1:][~odd[rest]] ^= B[first]
    return _ints(out[np.argsort(oddset._popcount(out).sum(axis=1), kind="stable")])


def _ints(words):
    """The rows of a (c, W) uint64 array as Python integers."""
    return [sum(int(w) << (64 * i) for i, w in enumerate(row)) for row in np.asarray(words)]


def _members(rng, n, m, width):
    out = np.full((m, width), -1, dtype=np.int64)
    for i in range(m):
        size = int(rng.integers(1, min(width, n) + 1))
        out[i, :size] = np.sort(rng.choice(n, size=size, replace=False))
    return out


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_the_cut_root_raises_the_bound_and_stays_below_the_optimum():
    pool, k, root = _setup(*CUT)
    c = oddset.cut_root(pool, k, root)
    assert isinstance(c, oddset.CutRoot)
    assert c.cuts > 0 and c.bound > root.bound
    assert c.bound <= _opt(pool, CUT[1], k) + 1e-12
    assert c.reduced_costs.shape == c.filter.shape == (len(pool),)
    assert np.isfinite(c.reduced_costs).all() and np.isfinite(c.filter).all()


def test_smoke_solve_exact_with_cuts_returns_the_optimum_and_reports_them():
    n, Q = CUT[1], CUT[2]
    Y = _panel(CUT[0], n)
    _, off = columns.solve_exact(np.arange(n), Y, Q, odd_set_cuts=False)
    _, on = columns.solve_exact(np.arange(n), Y, Q, odd_set_cuts=True)
    assert off["status"] == on["status"] == "optimal"
    assert on["objective_value"] == pytest.approx(off["objective_value"], rel=1e-12)
    assert off["odd_set_status"] == "off" and off["odd_set_cuts"] is None
    assert on["odd_set_status"] in oddset.STATUSES


def test_smoke_the_estimator_takes_the_option_and_reports_it_on_the_solve_report():
    df = make_seasonal_sales_panel(units_per_arm=12, arms=("A",), T=20, seed=0)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2,
               compute_power=False, display_graphs=False)
    a = PANGEO({**cfg, "odd_set_cuts": False}).fit()
    b = PANGEO({**cfg, "odd_set_cuts": True}).fit()
    ra, rb = a.mip_reports["A"], b.mip_reports["A"]
    assert ra.odd_set_status == "off" and ra.odd_set_cuts is None and ra.odd_set_bound is None
    assert rb.odd_set_status in oddset.STATUSES and isinstance(rb.odd_set_cuts, int)
    assert rb.objective_value == pytest.approx(ra.objective_value, rel=1e-12)


# --- unit: separation ---------------------------------------------------------------------------------------------

def test_the_triangle_of_pairs_gives_its_blossom():
    members = np.array([[0, 1], [1, 2], [0, 2]])
    assert _ints(oddset.odd_sets(members, 3)) == [0b111]


def test_a_perfect_matching_admits_no_odd_set():
    members = np.array([[0, 1], [2, 3], [4, 5]])
    assert oddset.odd_sets(members, 6).shape == (0, 1)


def test_no_rows_admit_every_single_market_up_to_the_cap():
    assert _ints(oddset.odd_sets(np.zeros((0, 2), dtype=np.int64), 5, cap=3)) == [1, 2, 4]


def test_the_sets_of_more_than_sixty_four_markets_take_more_words():
    """Pairs on markets 0 to 65, a triangle of pairs on 66 to 68, and market 69 in no row: the single market 69 is
    the smallest odd set, and the triangle's blossom is among the sets once the cap reaches past the 33 pair blocks."""
    members = np.array([[u, u + 1] for u in range(0, 66, 2)] + [[66, 67], [67, 68], [66, 68]])
    sets = _ints(oddset.odd_sets(members, 70, cap=40))
    assert oddset.odd_sets(members, 70).shape[1] == 2
    assert sets[0] == 1 << 69
    assert (1 << 66 | 1 << 67 | 1 << 68) in sets


def test_the_group_words_hold_each_rows_markets():
    members = np.array([[0, 65, -1], [3, -1, -1]])
    w = oddset.group_words(members, 70)
    assert _ints(w) == [1 | 1 << 65, 1 << 3]


def test_the_parities_are_those_of_each_intersection():
    members = np.array([[0, 1, -1], [1, 2, 3], [4, -1, -1]])
    sets = oddset.odd_sets(np.zeros((0, 3), dtype=np.int64), 5, cap=5)        # the five single markets
    par = oddset.parities(oddset.group_words(members, 5), sets)
    want = np.array([[len({0, 1} & {u}) % 2, len({1, 2, 3} & {u}) % 2, len({4} & {u}) % 2] for u in range(5)])
    assert par.dtype == bool and (par == want.astype(bool)).all()


def test_the_cut_words_give_each_market_the_cuts_that_hold_it():
    sets = np.array([[0b011], [0b110]], dtype=np.uint64)
    w = oddset.cut_words(sets, 3)
    assert w.shape == (3, 1)
    assert [int(x) for x in w[:, 0]] == [0b01, 0b11, 0b10]


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 140), m=st.integers(0, 60), width=st.integers(1, 6),
       cap=st.integers(1, 40))
def test_property_the_odd_sets_are_the_references(seed, n, m, width, cap):
    """Property: the separation returns the reference's sets in the reference's order, for any rows, any number of
    markets (one word or several) and any cap."""
    members = _members(np.random.default_rng(seed), n, m, width)
    got = oddset.odd_sets(members, n, cap=cap)
    assert got.shape[1] == max(1, -(-n // 64))
    assert _ints(got) == _reference(members, n, cap)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 140), m=st.integers(0, 60), width=st.integers(1, 6),
       cap=st.integers(1, 40), dup=st.integers(0, 8))
def test_property_the_odd_sets_do_not_depend_on_the_elimination(seed, n, m, width, cap, dup):
    """Property: the separation returns the sets of a column-by-column elimination, which reaches the same reduced
    row echelon form by another order of row operations, for any rows, repeated rows (``dup`` copies of rows
    already given, which reduce to zero) and any cap."""
    rng = np.random.default_rng(seed)
    members = _members(rng, n, m, width)
    if dup and members.shape[0]:
        members = np.vstack([members, members[rng.integers(0, members.shape[0], size=dup)]])
    assert _ints(oddset.odd_sets(members, n, cap=cap)) == _numpy_reference(members, n, cap)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 140), m=st.integers(0, 60), width=st.integers(1, 6),
       cap=st.integers(1, 40))
def test_property_each_odd_set_is_odd_and_meets_every_row_evenly(seed, n, m, width, cap):
    """Property: every set returned is odd, distinct from the others, and meets every row in an even number of
    markets, so an LP point supported on the rows violates its cut by 1."""
    members = _members(np.random.default_rng(seed), n, m, width)
    sets = _ints(oddset.odd_sets(members, n, cap=cap))
    assert len(sets) <= cap and len(set(sets)) == len(sets)
    rows = [{int(u) for u in g if u >= 0} for g in members]
    for s in sets:
        S = {u for u in range(n) if (s >> u) & 1}
        assert len(S) % 2 == 1
        assert all(len(S & r) % 2 == 0 for r in rows)


def test_the_separation_refuses_a_cap_below_one():
    with pytest.raises(MlsynthConfigError, match="cap"):
        oddset.odd_sets(np.array([[0, 1]]), 2, cap=0)


# --- unit: the pricing and reduced-cost passes -------------------------------------------------------------------

def _price_reference(members, cost, scale, pi, sigma, bits, mu, skip, ntol, keep):
    """The pricing pass without its prefilter, in Python doubles: each group's cost times ``scale`` less sigma and its
    members' duals, less the mu of every cut it meets oddly in increasing order of cut (the same operations in the
    same order as the compiled pass, so the same doubles); a buffer of 2 keep entries, compacted to its keep least by
    a stable sort each time it fills, the compacted buffer's last value the threshold from then on."""
    cap, buf, thr = 2 * keep, [], math.inf
    W = bits.shape[1]
    for j in range(cost.size):
        if skip[j]:
            continue
        r = float(cost[j]) * float(scale) - float(sigma)
        par = [0] * W
        for u in members[j]:
            if u >= 0:
                r = r - float(pi[u])
                for w in range(W):
                    par[w] ^= int(bits[u, w])
        for c in range(mu.size):
            if (par[c >> 6] >> (c & 63)) & 1:
                r = r - float(mu[c])
        if r < ntol and r < thr:
            buf.append((j, r))
            if len(buf) == cap:
                buf = sorted(buf, key=lambda e: e[1])[:keep]
                thr = buf[-1][1]
    buf = sorted(buf, key=lambda e: e[1])[:keep]
    return [j for j, _ in buf], [v for _, v in buf]


def _rc_reference(members, lo, pi, sigma, bits, mu, c2, rows):
    """The rigorous reduced-cost pass in Python doubles, its cut duals subtracted in increasing order of cut."""
    out = []
    W = bits.shape[1]
    for j in rows:
        r, mg = float(lo[j]) - sigma, abs(float(lo[j])) + sigma
        par = [0] * W
        for u in members[j]:
            if u >= 0:
                r, mg = r - float(pi[u]), mg + abs(float(pi[u]))
                for w in range(W):
                    par[w] ^= int(bits[u, w])
        for c in range(mu.size):
            if (par[c >> 6] >> (c & 63)) & 1:
                r, mg = r - float(mu[c]), mg + float(mu[c])
        out.append(r - c2 * (mg + abs(r)))
    return out


def _price(members, cost, scale, pi, sigma, bits, mu, skip, ntol, keep):
    """The compiled pass as :func:`oddset.cut_root` calls it: (rows, values, groups priced past the prefilter)."""
    mbar, g = oddset._prefilter_args(mu)
    i, v, full = oddset._price_cut_pass(members, cost, float(scale), pi, float(sigma), bits, mu, skip,
                                        oddset._skip_words(skip), ntol, keep,
                                        np.empty(2 * keep, dtype=np.int64), np.empty(2 * keep), mbar, g)
    return i.tolist(), v.tolist(), int(full)


def _random_cut_words(rng, n, K):
    """(n, words(K)) cut words of K random sets of the n markets, and the sets."""
    sets = np.zeros((K, oddset.words(n)), dtype=np.uint64)
    for c in range(K):
        for u in np.flatnonzero(rng.random(n) < rng.uniform(0.1, 0.9)):
            sets[c, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
    return oddset.cut_words(sets, n), sets


def _priced_instance(seed, n, m, width, K, level, keep, scale, spread):
    """A pricing instance with a large shared level: each group's cost is its members' duals plus sigma plus a
    small difference, so its reduced cost is a small number formed from large ones; cut duals of mixed sizes."""
    rng = np.random.default_rng(seed)
    members = _members(rng, n, m, width)
    pi = rng.normal(size=n) * spread + level / max(width, 1)
    sigma = abs(float(rng.normal())) * level
    exact = np.array([sum(pi[u] for u in g if u >= 0) for g in members]) + sigma
    cost = (exact + rng.normal(size=m) * spread) / scale
    bits, _ = _random_cut_words(rng, n, K)
    mu = rng.exponential(size=K) * spread * rng.choice([1e-9, 1e-3, 1.0, 1e3], size=K)
    mu[rng.random(K) < 0.1] += level
    skip = rng.random(m) < 0.2
    ntol = -float(rng.choice([1e-12, 1e-9, 1e-6 * spread, spread]))
    return members, cost, pi, sigma, bits, mu, skip, ntol


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 140), m=st.integers(1, 40), width=st.integers(1, 6),
       K=st.integers(0, 140), level=st.sampled_from([0.0, 1.0, 1e8, 2.0**53, 1e16]), keep=st.integers(1, 6),
       scale=st.sampled_from([1.0, 2.0**-20, 2.0**10]), spread=st.sampled_from([1e-6, 1.0, 1e4]))
def test_property_the_pricing_pass_is_the_pass_without_its_prefilter(seed, n, m, width, K, level, keep, scale,
                                                                     spread):
    """Property: the pricing pass returns the rows and the values, to the bit, of the pass that sums every group's
    cut duals (no prefilter), on groups whose reduced costs are small differences of large numbers, cut duals of
    every size from 1e-9 to the level, one or several words of markets and of cuts, and buffers that fill."""
    members, cost, pi, sigma, bits, mu, skip, ntol = _priced_instance(seed, n, m, width, K, level, keep, scale,
                                                                      spread)
    got = _price(members, cost, scale, pi, sigma, bits, mu, skip, ntol, keep)
    assert got[:2] == _price_reference(members, cost, scale, pi, sigma, bits, mu, skip, ntol, keep)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 140), m=st.integers(1, 40), width=st.integers(1, 6),
       K=st.integers(0, 140), level=st.sampled_from([0.0, 1.0, 1e8, 2.0**53, 1e16]))
def test_property_the_reduced_cost_pass_subtracts_the_cut_duals_in_order_of_cut(seed, n, m, width, K, level):
    """Property: the rigorous reduced-cost pass returns, to the bit, the pass that walks every cut in increasing
    order, over every row and over a subset of rows."""
    members, cost, pi, sigma, bits, mu, _, _ = _priced_instance(seed, n, m, width, K, level, 1, 1.0, 1.0)
    c2 = 2.0 * columns._gamma(width + K + 3)
    out = np.empty(m)
    oddset._rc_cut_pass(members, cost, pi, sigma, bits, mu, c2, oddset._NO_ROWS, True, out)
    assert out.tolist() == _rc_reference(members, cost, pi, sigma, bits, mu, c2, range(m))
    rows = np.arange(0, m, 2, dtype=np.int64)
    out = np.empty(rows.size)
    oddset._rc_cut_pass(members, cost, pi, sigma, bits, mu, c2, rows, False, out)
    assert out.tolist() == _rc_reference(members, cost, pi, sigma, bits, mu, c2, rows.tolist())


def _rounding_case(K=3, big=None):
    """One group {0, 1} costing 2^53 + 2 with zero duals, market 0 in cuts 0 and 1 (duals 1 and 1) and in cut
    ``big`` (dual 2^53), market 1 in none. Subtracted in order of cut, 2^53 + 2 - 1 rounds to 2^53 (a tie, to
    even), then 2^53 - 1 is exact and the reduced cost ends at -1, though the exact value is 0."""
    big = K - 1 if big is None else big
    mu = np.ones(K)
    mu[big] = 2.0 ** 53
    sets = np.zeros((K, 1), dtype=np.uint64)
    for c in (0, 1, big):
        sets[c, 0] = np.uint64(1)
    return (np.array([[0, 1]], dtype=np.int64), np.array([2.0 ** 53 + 2.0]), np.zeros(2), oddset.cut_words(sets, 2),
            mu)


def test_the_prefilter_keeps_a_group_its_rounding_brings_below_the_threshold():
    """Edge: the exact reduced cost (0) clears the threshold (-0.5) by the cut duals' sum, but the pass's own
    doubles end at -1, below it; the prefilter's margin keeps the group, so the pass returns it as the pass
    without a prefilter does. With no margin the prefilter would skip it."""
    members, cost, pi, bits, mu = _rounding_case()
    args = (members, cost, 1.0, pi, 0.0, bits, mu, np.zeros(1, dtype=bool), -0.5, 1)
    assert _price_reference(*args) == ([0], [-1.0])
    assert _price(*args)[:2] == ([0], [-1.0])


def test_the_cut_duals_are_subtracted_in_order_of_cut_across_words():
    """Edge: with 65 cuts the big dual is cut 64, in the second word; subtracted in order of cut the group's
    reduced cost ends at -1 (as in the case above), and from the second word first it would end at 0."""
    members, cost, pi, bits, mu = _rounding_case(K=65, big=64)
    assert bits.shape == (2, 2)
    args = (members, cost, 1.0, pi, 0.0, bits, mu, np.zeros(1, dtype=bool), -0.5, 1)
    assert _price(*args)[:2] == _price_reference(*args) == ([0], [-1.0])
    c2 = 2.0 * columns._gamma(2 + 65 + 3)
    out = np.empty(1)
    oddset._rc_cut_pass(members, cost, pi, 0.0, bits, mu, c2, oddset._NO_ROWS, True, out)
    assert out.tolist() == _rc_reference(members, cost, pi, 0.0, bits, mu, c2, [0])
    assert out[0] < -1.0


def test_the_prefilter_prices_only_the_groups_the_cut_duals_can_bring_below_the_threshold():
    """Unit: three groups meeting both cuts (duals 1 and 1). A reduced cost of 100 before the cuts clears the
    threshold by more than the duals' sum, so its cuts are not summed; one of -100 is priced in full and enters at
    -102; the skipped row is never priced."""
    members = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int64)
    sets = np.array([[0b01], [0b01]], dtype=np.uint64)
    bits = oddset.cut_words(sets, 2)
    cost = np.array([100.0, -100.0, 100.0])
    skip = np.array([False, False, True])
    rows, vals, full = _price(members, cost, 1.0, np.zeros(2), 0.0, bits, np.ones(2), skip, -1e-9, 4)
    assert (rows, vals, full) == ([1], [-102.0], 1)


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 16, 23])
def test_the_skip_words_are_a_view_of_the_flags_eight_to_a_word(n):
    """Unit: the words hold the whole words of eight flags (none past the last), share the flags' memory, and a word
    reads as all skipped exactly when its eight flags are set, before and after flags are set in place."""
    skip = np.zeros(n, dtype=bool)
    w = oddset._skip_words(skip)
    assert w.dtype == np.uint64 and w.size == n // 8 and (w.size == 0 or np.shares_memory(w, skip))
    assert not (w == oddset._EIGHT_SKIPPED).any()
    skip[:8] = True
    assert (w == oddset._EIGHT_SKIPPED).tolist() == [b == 0 for b in range(n // 8)]


@settings(max_examples=200, deadline=None)
@given(flags=st.lists(st.booleans(), max_size=80), marks=st.lists(st.integers(0, 79), max_size=20))
def test_property_a_skip_word_reads_as_all_skipped_exactly_when_its_eight_flags_are(flags, marks):
    """Property: for any flags, and after any of them are set in place, word b reads as eight skipped groups exactly
    when flags 8b to 8b + 7 are all set, and the words cover the whole words of eight and nothing past them."""
    skip = np.array(flags, dtype=bool)
    w = oddset._skip_words(skip)
    for step in [None] + [m for m in marks if m < skip.size]:
        if step is not None:
            skip[step] = True
        assert w.size == skip.size // 8
        assert (w == oddset._EIGHT_SKIPPED).tolist() == [bool(skip[8 * b:8 * b + 8].all()) for b in range(w.size)]


def test_the_cut_root_prices_with_a_view_of_its_skip_flags(monkeypatch):
    """Unit: every pricing pass of the cut root reads the words of the same skip flags the root marks its entered
    groups in, so a group marked in place is seen by the next pass's word test."""
    pool, k, root = _setup(*CUT)
    real, seen = oddset._price_cut_pass, []

    def spy(members, cost, scale, pi, sigma, bits, mu, skip, words, *rest):
        seen.append((skip, isinstance(words, np.ndarray) and np.shares_memory(words, skip),
                     isinstance(words, np.ndarray) and np.array_equal(words, skip[:skip.size - skip.size % 8]
                                                                     .view(np.uint64))))
        return real(members, cost, scale, pi, sigma, bits, mu, skip, words, *rest)

    monkeypatch.setattr(oddset, "_price_cut_pass", spy)
    assert oddset.cut_root(pool, k, root) is not None
    assert len(seen) > 1 and all(s is seen[0][0] for s, _, _ in seen)
    assert all(view and equal for _, view, equal in seen)


@pytest.mark.parametrize("m", [1, 5, 8, 16, 21, 24])
def test_the_pricing_pass_reads_its_skip_flags_a_word_of_eight_at_a_time(m):
    """Unit: the pass reads the skip flags eight at a time and passes a word of eight skipped groups in one test,
    so it must price every live group of a word that holds a skipped one, of a word that holds none, and of the
    tail past the last whole word (none, three, five or all of the groups). Every live group enters here, with
    reduced cost -1 - j, and the skipped ones would too: the rows are exactly the live ones, least first."""
    members = np.zeros((m, 1), dtype=np.int64)
    cost = -1.0 - np.arange(m, dtype=float)
    bits = np.zeros((1, 1), dtype=np.uint64)
    skip = np.ones(m, dtype=bool)
    skip[7::8] = False  # one live group closing each whole word (a word that holds skipped groups)
    skip[8:16] = False  # a word with no skipped group
    skip[m - m % 8 + 1:] = False  # the tail past the last whole word, but its first group
    live = np.flatnonzero(~skip)
    rows, vals, full = _price(members, cost, 1.0, np.zeros(1), 0.0, bits, np.zeros(0), skip, -0.5, m)
    assert rows == live[::-1].tolist()
    assert vals == (-1.0 - live[::-1]).tolist()
    assert full == live.size
    # every flag set: nothing is priced
    assert _price(members, cost, 1.0, np.zeros(1), 0.0, bits, np.zeros(0), np.ones(m, dtype=bool), -0.5, m) == (
        [], [], 0)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 70), m=st.integers(0, 90), width=st.integers(1, 6),
       K=st.integers(0, 70), keep=st.integers(1, 6), density=st.sampled_from([0.0, 0.5, 0.9, 0.99, 1.0]),
       runs=st.booleans())
def test_property_the_pricing_pass_prices_every_live_group_at_every_density_of_skips(seed, n, m, width, K, keep,
                                                                                    density, runs):
    """Property: at every share of skipped groups, from none to all, scattered or in runs that fill whole words of
    eight flags, and at every count of groups, with or without a tail past the last whole word, the pass returns
    the rows and values, to the bit, of the pass that tests one flag at a time and sums every cut dual."""
    members, cost, pi, sigma, bits, mu, _, ntol = _priced_instance(seed, n, max(m, 1), width, K, 1.0, keep, 1.0, 1.0)
    members, cost = members[:m], cost[:m]
    rng = np.random.default_rng(seed + 1)
    if runs:
        skip = np.repeat(rng.random((m + 7) // 8) < density, 8)[:m]
        skip ^= rng.random(m) < (1.0 - density) / 8
    else:
        skip = rng.random(m) < density
    got = _price(members, cost, 1.0, pi, sigma, bits, mu, skip, ntol, keep)
    assert got[:2] == _price_reference(members, cost, 1.0, pi, sigma, bits, mu, skip, ntol, keep)
    assert got[2] <= int((~skip).sum())


_FINITE = st.floats(-1e17, 1e17, allow_nan=False, allow_infinity=False)


def test_the_prefilter_slack_is_formed_once_for_each_count_of_cuts(monkeypatch):
    """Unit: g = 5 gamma_{K+5} is formed in exact rationals once for each count of cuts K, and a later pass at the
    same K reads it back; the sum is formed afresh at every call."""
    oddset._prefilter_slack.cache_clear()
    real, calls = columns._gamma, []
    monkeypatch.setattr(columns, "_gamma", lambda k: calls.append(k) or real(k))
    try:
        mu = np.array([0.5, 0.25, 0.125])
        assert oddset._prefilter_args(mu) == (0.875, 5.0 * real(8))
        assert oddset._prefilter_args(np.array([1.0, 2.0, 4.0])) == (7.0, 5.0 * real(8))
        assert calls == [8]
        assert oddset._prefilter_args(mu[:2]) == (0.75, 5.0 * real(7))
        assert calls == [8, 7]
    finally:
        oddset._prefilter_slack.cache_clear()


@settings(max_examples=200, deadline=None)
@given(seq=st.lists(st.lists(st.floats(2.0 ** -60, 1e17, allow_nan=False, allow_infinity=False), max_size=70),
                    min_size=1, max_size=6))
def test_property_the_prefilter_args_are_the_correctly_rounded_sum_and_5_gamma_at_every_call(seq):
    """Property: over any sequence of passes (counts of cuts repeated or not, none included), each call returns the
    correctly rounded sum of its duals and 5 gamma_{K+5} for its own count K, whatever the earlier calls were."""
    for mu in seq:
        mbar, g = oddset._prefilter_args(np.array(mu, dtype=float))
        assert mbar == math.fsum(mu)
        assert g == 5.0 * columns._gamma(len(mu) + 5)


@settings(max_examples=400, deadline=None)
@given(mu=st.lists(st.floats(2.0 ** -60, 1e17, allow_nan=False, allow_infinity=False), min_size=0, max_size=12),
       lim=st.floats(-1e17, -2.0 ** -60, allow_nan=False, allow_infinity=False), ulps=st.integers(-8, 64),
       r_free=_FINITE, near=st.booleans(), data=st.data())
def test_property_a_group_the_prefilter_skips_cannot_enter(mu, lim, ulps, r_free, near, data):
    """Property: when the prefilter's test holds (in the doubles the compiled pass evaluates it in), the exact
    reduced cost less the duals' full sum clears the threshold by the sum's rounding bound, in rational arithmetic,
    and every subset of the duals subtracted in order of cut, in doubles, ends at or above the threshold. Reduced
    costs are drawn anywhere and a few ulps from the boundary lim + sum(mu), where the rounding decides."""
    mu = np.array(mu, dtype=float)
    mbar, g = oddset._prefilter_args(mu)
    if near:
        r0 = lim + mbar
        for _ in range(abs(ulps)):
            r0 = math.nextafter(r0, math.inf if ulps > 0 else -math.inf)
    else:
        r0 = r_free
    assume(math.isfinite(r0))
    if not r0 - mbar >= lim + g * (abs(r0) + mbar + abs(lim)):
        return
    F = Fraction
    M = sum((F(float(x)) for x in mu), F(0))
    assert F(r0) - M - F(columns._gamma(max(mu.size, 1))) * (abs(F(r0)) + M) >= F(lim)
    picks = data.draw(st.lists(st.lists(st.booleans(), min_size=mu.size, max_size=mu.size), min_size=1,
                               max_size=6))
    for keep in picks + [[True] * mu.size]:
        r = r0
        for c in range(mu.size):
            if keep[c]:
                r = r - float(mu[c])
        assert r >= lim


def _lowest_bits(xs):
    """The index of each word's lowest set bit, as the compiled passes compute it (:func:`oddset._cttz`)."""
    xs = np.asarray(xs, dtype=np.uint64)
    out = np.empty(xs.size, dtype=np.int64)
    oddset._lowest_set_bits(xs, out)
    return out.tolist()


def test_the_trailing_bit_index_is_each_words_lowest_set_bit():
    """Unit: the count of trailing zeros of each of the 64 single bits is its index, and of a word with several set
    bits, the index of the lowest."""
    assert _lowest_bits([1 << c for c in range(64)]) == list(range(64))
    assert _lowest_bits([0b1100, (1 << 63) | (1 << 5), (1 << 64) - 1, 0xF0F0F0F0F0F0F0F0]) == [2, 5, 0, 4]


@settings(max_examples=300, deadline=None)
@given(x=st.integers(1, (1 << 64) - 1))
def test_property_the_trailing_bit_index_is_the_lowest_set_bit_of_every_word(x):
    """Property: for every nonzero 64-bit word, the count of trailing zeros is the bit length of the word ANDed with
    its two's complement, less one."""
    assert _lowest_bits([x]) == [(x & -x).bit_length() - 1]


def _recording(monkeypatch):
    """Replace ``oddset.CoverLP`` by a subclass that records every LP made: its keyword arguments, each solve's
    result, and the side rows it was handed as one matrix over its columns (``rows``), with their bounds."""
    made = []

    class Recording(CoverLP):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.kwargs, self.results, self.bounds = kw, [], []
            self.rows = np.zeros((0, 0))
            made.append(self)

        def add_columns(self, members, cost, **kw):
            super().add_columns(members, cost, **kw)      # refuses columns without their side coefficients
            side = kw.get("side")
            block = np.zeros((self.rows.shape[0], len(members))) if side is None else np.asarray(side, dtype=float)
            self.rows = np.hstack([self.rows, block])

        def add_rows(self, coef, lower, upper):
            super().add_rows(coef, lower, upper)
            coef = np.atleast_2d(np.asarray(coef, dtype=float))
            held = self.rows if self.rows.shape[0] else np.zeros((0, coef.shape[1]))
            self.rows = np.vstack([held, coef])
            self.bounds += list(zip(np.broadcast_to(lower, coef.shape[0]).tolist(),
                                    np.broadcast_to(upper, coef.shape[0]).tolist()))

        def solve(self, **kw):
            res = super().solve(**kw)
            self.results.append(res)
            return res

    monkeypatch.setattr(oddset, "CoverLP", Recording)
    return made


@needs_numba
def test_the_cover_masters_cut_rows_are_the_parities_of_every_column(monkeypatch):
    """Unit: columns added before a cut, the cut, and columns added after it: the LP's cut row holds exactly the
    columns that meet the cut's set oddly, in the order the columns were added, and each row is at least 1 with no
    upper bound."""
    pool, k, root = _setup(*CUT)
    n = int(pool.unit_indices.size)
    cols = np.asarray(root.master_columns, dtype=np.int64)
    sets = oddset.odd_sets(root.primal_members, n)
    made = _recording(monkeypatch)
    M = oddset._CoverMaster(pool, 1.0, n, k)
    M.add_cols(cols[:3])
    M.add_cuts(sets[:1])
    M.add_cols(cols[3:])
    M.add_cuts(sets[1:])
    want = oddset.parities(oddset.group_words(pool.members[cols], n), sets)
    assert np.array_equal(made[0].rows, want.astype(float))
    assert made[0].bounds == [(1.0, np.inf)] * sets.shape[0]
    assert np.array_equal(M.cols, cols) and np.array_equal(M.sets, sets)
    assert (made[0].n_columns, made[0].n_rows) == (cols.size, n + 1 + sets.shape[0])


@needs_numba
def test_the_cover_masters_columns_carry_the_scaled_costs_and_the_groups_markets(monkeypatch):
    """Unit: each column of the LP is its group's markets and its cost times the scale."""
    pool, k, root = _setup(*CUT)
    n = int(pool.unit_indices.size)
    cols = np.asarray(root.master_columns, dtype=np.int64)
    seen = []

    class Seeing(CoverLP):
        def add_columns(self, members, cost, **kw):
            seen.append((np.array(members, copy=True), np.array(cost, copy=True)))
            return super().add_columns(members, cost, **kw)

    monkeypatch.setattr(oddset, "CoverLP", Seeing)
    M = oddset._CoverMaster(pool, 4.0, n, k)
    M.add_cols(cols[:2])
    M.add_cols(cols[2:])
    assert np.array_equal(np.vstack([m for m, _ in seen]), pool.members[cols])
    assert np.array_equal(np.concatenate([c for _, c in seen]), pool.cost[cols] * 4.0)
    assert M.solve()[3] == pytest.approx(4.0 * _value(pool, cols, n, k), rel=1e-9)


def _value(pool, cols, n, k):
    """The LP value over the columns ``cols`` with no cut, by scipy's master."""
    M = oddset._LinprogMaster(pool, 1.0, n, k)
    M.add_cols(cols)
    return M.solve()[3]


@needs_numba
def test_the_cover_master_forms_each_columns_words_once_and_only_when_a_cut_needs_them(monkeypatch):
    """Unit: columns added before any cut form no group words; the first cut forms them once for every column; a
    column added after a cut forms its own once, and a later cut forms none."""
    pool, k, root = _setup(*CUT)
    n = int(pool.unit_indices.size)
    cols = np.asarray(root.master_columns, dtype=np.int64)
    sets = oddset.odd_sets(root.primal_members, n)
    assert cols.size > 3 and sets.shape[0] > 1
    made = _recording(monkeypatch)
    real, worded = oddset.group_words, []
    monkeypatch.setattr(oddset, "group_words", lambda mem, nn: worded.append(len(mem)) or real(mem, nn))
    M = oddset._CoverMaster(pool, 1.0, n, k)
    M.add_cols(cols[:2])
    M.add_cols(cols[2:3])
    assert worded == []
    M.add_cuts(sets[:1])
    assert sum(worded) == 3
    M.add_cols(cols[3:])
    assert sum(worded) == cols.size
    M.add_cuts(sets[1:])
    assert sum(worded) == cols.size
    assert np.array_equal(made[0].rows, oddset.parities(real(pool.members[cols], n), sets).astype(float))


@needs_numba
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(3, 9), Q=st.integers(1, 3),
       ops=st.lists(st.tuples(st.booleans(), st.integers(1, 6)), max_size=8))
def test_property_the_cover_masters_cut_rows_are_the_parities_after_any_sequence_of_additions(seed, n, Q, ops):
    """Property: after every step of any sequence of column and cut additions, each cut row of the LP holds
    exactly the columns that meet its set oddly, no column's group words have been formed twice, and none have been
    formed before the first cut."""
    if not columns.feasible(n, Q, 1):
        return
    pool = columns.score_columns(np.arange(n), _panel(seed, n, 8), Q)
    k = columns.min_groups(n, Q, 1)
    rng = np.random.default_rng(seed)
    real, worded = oddset.group_words, []
    cols, sets = np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.uint64)
    with pytest.MonkeyPatch.context() as mp:
        made = _recording(mp)
        mp.setattr(oddset, "group_words", lambda mem, nn: worded.append(len(mem)) or real(mem, nn))
        M = oddset._CoverMaster(pool, 1.0, n, k)
        for is_cols, m in ops:
            if is_cols:
                new = rng.choice(pool.cost.size, size=m)
                M.add_cols(new)
                cols = np.concatenate([cols, new])
            else:
                new = _random_sets(rng, n, m)
                M.add_cuts(new)
                sets = np.vstack([sets, new])
            want = oddset.parities(real(pool.members[cols], n), sets).astype(float)
            assert made[0].rows.shape == want.shape and np.array_equal(made[0].rows, want)
            assert sum(worded) <= cols.size
            if sets.shape[0] == 0:
                assert worded == []


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(1, 140), K=st.integers(0, 140))
def test_property_the_cut_words_hold_bit_c_of_market_u_when_u_is_in_set_c(seed, n, K):
    """Property: for one or several words of markets and of cuts (none included), bit c of market u's cut words is
    set exactly when market u is in set c."""
    words, sets = _random_cut_words(np.random.default_rng(seed), n, K)
    assert words.shape == (n, oddset.words(K)) and words.dtype == np.uint64
    for u in range(n):
        got = sum(int(x) << (64 * w) for w, x in enumerate(words[u]))
        want = sum(1 << c for c in range(K) if (int(sets[c, u >> 6]) >> (u & 63)) & 1)
        assert got == want


# --- unit: the bound ----------------------------------------------------------------------------------------------

def _random_sets(rng, n, count):
    out = []
    for _ in range(count):
        size = int(rng.integers(0, (n - 1) // 2 + 1)) * 2 + 1
        out.append(sum(1 << int(u) for u in rng.choice(n, size=min(size, n - (n % 2 == 0)), replace=False)))
    return np.array([[s] for s in out], dtype=np.uint64).reshape(-1, 1)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(3, 8), Q=st.integers(1, 3), spread=st.floats(0.0, 3.0),
       count=st.integers(1, 4))
def test_property_the_cut_bound_holds_for_any_multipliers(seed, n, Q, spread, count):
    """Property: at any market duals, any count dual (clipped at 0) and any cut duals (clipped at 0), over odd
    sets of any markets, the cut bound is at most the cost of every design. The bound is what licenses leaving a
    group out, so it must hold off the LP optimum too."""
    if not columns.feasible(n, Q, 1):
        return
    pool = columns.score_columns(np.arange(n), _panel(seed, n, 8), Q)
    k = columns.min_groups(n, Q, 1)
    rng = np.random.default_rng(seed)
    scale = spread * float(np.median(pool.cost))
    pi = rng.normal(size=n) * scale
    sigma = float(rng.normal() * scale)
    sets = _random_sets(rng, n, count)
    mu = rng.normal(size=count) * scale
    bound, rc = oddset.cut_bound(pool, None, pi, sigma, k, sets, mu)
    assert bound <= _opt(pool, n, k)
    par = oddset.parities(oddset.group_words(pool.members, n), sets)
    exact = (pool.cost - pi[pool.members].sum(axis=1, where=pool.members >= 0) - max(sigma, 0.0)
             - (np.maximum(mu, 0.0)[:, None] * par).sum(axis=0))
    assert (rc <= exact + 1e-12 * max(1.0, abs(pool.cost).max())).all()


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 8), Q=st.integers(1, 3), share=st.floats(0.0, 1.0),
       count=st.integers(1, 4))
def test_property_the_scoped_cut_bound_holds_for_every_design_in_its_scope(seed, n, Q, share, count):
    """Property: over a scope of rows, the cut bound is at most the cost of every design whose groups all lie in
    the scope, at any multipliers."""
    if not columns.feasible(n, Q, 1):
        return
    pool = columns.score_columns(np.arange(n), _panel(seed, n, 8), Q)
    k = columns.min_groups(n, Q, 1)
    rng = np.random.default_rng(seed)
    designs = _designs(pool, n, k)
    inside = rng.random(len(pool)) < share
    for j in designs[int(rng.integers(len(designs)))][0]:
        inside[j] = True                                       # at least one design lies in the scope
    rows = np.flatnonzero(inside)
    scale = float(np.median(pool.cost))
    sets = _random_sets(rng, n, count)
    bound, rc = oddset.cut_bound(pool, rows, rng.normal(size=n) * scale, abs(rng.normal()) * scale, k, sets,
                                 np.abs(rng.normal(size=count)) * scale)
    assert rc.shape == rows.shape
    best = min(float(sum(pool.cost[j] for j in d)) for d, _ in designs if inside[d].all())
    assert bound <= best


def test_the_cut_bound_sums_its_cut_duals_and_reads_only_the_positive_ones():
    pool, k, root = _setup(*NOCUT)
    n = NOCUT[1]
    sets = np.array([[0b111], [0b11111]], dtype=np.uint64)
    plain, _ = columns.lagrangian_bound(pool, root.pi, root.sigma, k)
    with_zero, _ = oddset.cut_bound(pool, None, root.pi, root.sigma, k, sets, np.zeros(2))
    assert with_zero == plain
    neg, _ = oddset.cut_bound(pool, None, root.pi, root.sigma, k, sets, np.array([-1.0, -2.0]))
    assert neg == plain


# --- unit: the combined filter ------------------------------------------------------------------------------------

_F = st.floats(-1e12, 1e12, allow_nan=False, allow_infinity=False)


@settings(max_examples=400, deadline=None)
@given(rp=st.lists(_F, min_size=1, max_size=8), rcut=st.lists(_F, min_size=8, max_size=8), lp=_F,
       up=st.floats(0.0, 1e6, allow_nan=False), tiny=st.booleans())
def test_property_the_filter_is_at_most_the_exact_maximum_and_at_least_the_plain(rp, rcut, lp, up, tiny):
    """Property, in exact rationals, on levels up to 1e12 with differences down to an ulp: the filter of a group is
    at least its plain reduced cost and at most max(rc_p, rc_c + L_c - L_p), so a group of a design below the
    threshold passes it whenever both pairs admit it."""
    lc = np.nextafter(lp, np.inf) if tiny else lp + up
    assume(lc > lp)
    rc_p = np.asarray(rp, dtype=float)
    rows = np.arange(rc_p.size)
    rc_c = np.asarray(rcut[:rc_p.size], dtype=float)
    f = oddset.combined_filter(rc_p, lp, rc_c, lc, rows)
    for j in range(rc_p.size):
        assert f[j] >= rc_p[j]
        exact = max(Fraction(rc_p[j]), Fraction(rc_c[j]) + Fraction(lc) - Fraction(lp))
        assert Fraction(f[j]) <= exact


def test_the_filter_leaves_rows_outside_the_scope_at_their_plain_reduced_cost():
    rc_p = np.array([0.0, 1.0, 2.0, 3.0])
    f = oddset.combined_filter(rc_p, 1.0, np.array([5.0, 6.0]), 2.0, np.array([1, 3]))
    assert f[0] == 0.0 and f[2] == 2.0
    # rc_cut is aligned with rows: row 1 reads 5 + d and row 3 reads 6 + d, each a step below the exact sum
    assert 6.0 - 1e-12 < f[1] < 6.0 and 7.0 - 1e-12 < f[3] < 7.0


def test_property_the_filter_keeps_every_group_of_every_design_below_the_threshold():
    """On every small panel where the cuts raise the bound, at the start design's cutoff and at random cutoffs
    between the optimum and the start's: every group of every design whose cost upper bound is below the cutoff
    passes the filter at the plain bound, and so does every group of the optimum."""
    rng = np.random.default_rng(0)
    for seed, n, Q in [CUT, CUT3, (5, 8, 2), (11, 8, 2), (3, 9, 3)]:
        pool, k, root = _setup(seed, n, Q)
        z, rows = _start(pool, root, k, Q)
        designs = _designs(pool, n, k)
        c = oddset.cut_root(pool, k, root, z, rows)
        assert c is not None
        opt = min(u for _, u in designs)
        for U in [z] + [opt + (z - opt) * Fraction(float(rng.random())) for _ in range(4)]:
            keep = c.filter <= columns._up(U - Fraction(root.bound))
            for d, u in designs:
                if u <= U:
                    assert keep[d].all()


# --- unit: the cut root -------------------------------------------------------------------------------------------

@pytest.fixture(params=MASTERS)
def master(request, monkeypatch):
    monkeypatch.setattr(oddset, "MASTER", request.param)
    return request.param


def test_no_odd_set_separates_an_integral_point(master):
    pool, k, root = _setup(*NOCUT)
    assert oddset.odd_sets(root.primal_members, NOCUT[1]).shape[0] == 0
    assert oddset.cut_root(pool, k, root) is None


@pytest.mark.parametrize("panel", [CUT, CUT3])
def test_the_cut_root_raises_the_bound_on_a_fractional_point(master, panel):
    pool, k, root = _setup(*panel)
    c = oddset.cut_root(pool, k, root)
    assert c.bound > root.bound and c.bound <= _opt(pool, panel[1], k)
    assert c.scope == len(pool) and c.threshold == np.inf
    assert c.sigma >= 0 and c.cuts > 0 and 0 < c.active <= c.cuts and c.rounds >= 1
    assert (c.filter >= root.reduced_costs).all()


def test_the_scope_is_the_rows_below_the_threshold_and_the_incumbents(master):
    pool, k, root = _setup(*CUT)
    z, rows = _start(pool, root, k, CUT[2])
    c = oddset.cut_root(pool, k, root, z, rows)
    thr = columns._up(z - Fraction(root.bound))
    inside = root.reduced_costs <= thr
    inside[rows] = True
    assert c.threshold == thr and c.scope == int(inside.sum())
    assert (c.reduced_costs[~inside] == root.reduced_costs[~inside]).all()
    assert (c.filter[~inside] == root.reduced_costs[~inside]).all()
    assert c.bound <= _opt(pool, CUT[1], k)


def test_the_scope_takes_the_incumbents_rows_above_the_threshold(monkeypatch):
    """The incumbent's rows start the master and lie in the scope even where the threshold leaves them out: at the
    root bound's own cutoff the threshold is 0, and the master needs a design."""
    pool, k, root = _setup(*CUT)
    _, rows = _start(pool, root, k, CUT[2])
    first = []
    real = oddset._new_master

    def spy(*a):
        m = real(*a)
        add = m.add_cols

        def add_cols(cols):
            if not first:
                first.append(np.asarray(cols).copy())
            return add(cols)
        m.add_cols = add_cols
        return m
    monkeypatch.setattr(oddset, "_new_master", spy)
    rep = {}
    c = oddset.cut_root(pool, k, root, Fraction(root.bound), rows, report=rep)
    assert first and set(rows.tolist()) <= set(first[0].tolist())
    assert (root.reduced_costs[first[0]] <= 0.0)[~np.isin(first[0], rows)].all()
    below = root.reduced_costs <= c.threshold
    assert c.threshold == 0.0 and not below[rows].all()      # the threshold leaves some of the incumbent's rows out
    below[rows] = True
    assert rep["status"] == "raised" and c.scope == int(below.sum())
    assert c.bound <= float(pool.cost[rows].sum())            # the bound holds for the incumbent, a design in scope


def test_the_cut_roots_count_dual_is_the_cut_lps(master):
    """The cut root's sigma is the cut LP's own count dual, the one its bound is formed with."""
    pool, k, root = _setup(*CUT)
    c = oddset.cut_root(pool, k, root)
    assert c.sigma >= 0.0
    again, _ = oddset.cut_bound(pool, None, c.pi, c.sigma, k, c.sets, c.mu)
    assert again == c.bound


def test_a_master_that_fails_at_once_gives_no_cut_root(monkeypatch):
    pool, k, root = _setup(*CUT)
    real = oddset._new_master

    def failing(*a):
        m = real(*a)
        m.solve = lambda: None
        return m
    monkeypatch.setattr(oddset, "_new_master", failing)
    holder = oddset.LazyCuts(pool, k, root)
    assert holder.at() is None
    assert holder.report()["odd_set_status"] == "lp_failed"


def test_a_master_that_fails_later_keeps_the_last_duals_and_a_valid_bound(monkeypatch):
    pool, k, root = _setup(*CUT)
    real = oddset._new_master

    def later(*a):
        m = real(*a)
        solve, calls = m.solve, [0]

        def once():
            calls[0] += 1
            return solve() if calls[0] == 1 else None
        m.solve = once
        return m
    monkeypatch.setattr(oddset, "_new_master", later)
    c = oddset.cut_root(pool, k, root)
    assert c is None or c.bound <= _opt(pool, CUT[1], k)


def test_the_cut_root_refuses_a_root_of_another_pool():
    pool, k, root = _setup(*CUT)
    other = dataclasses.replace(root, reduced_costs=root.reduced_costs[:-1])
    with pytest.raises(MlsynthConfigError, match="reduced cost"):
        oddset.cut_root(pool, k, other)


def test_the_cut_root_refuses_an_incumbent_without_its_rows():
    pool, k, root = _setup(*CUT)
    z, _ = _start(pool, root, k, CUT[2])
    with pytest.raises(MlsynthConfigError, match="rows"):
        oddset.cut_root(pool, k, root, z, np.zeros(0, dtype=np.int64))


def test_a_root_without_its_master_columns_starts_the_master_from_the_seed_design():
    pool, k, root = _setup(*CUT)
    bare = dataclasses.replace(root, master_columns=None, cost_scale=None, price_tol=None)
    c = oddset.cut_root(pool, k, bare)
    assert c is not None and root.bound < c.bound <= _opt(pool, CUT[1], k)


def _refuse_scipy(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("the cut LP called scipy.optimize.linprog")

    monkeypatch.setattr(columns, "_linprog", refuse)


@needs_numba
@pytest.mark.parametrize("panel", [CUT, CUT3])
def test_the_cut_root_is_one_lp_on_the_engine_and_calls_no_other_solver(monkeypatch, panel):
    """Unit: by default the whole cut phase is one LP on the library's simplex, its cuts and columns added to the LP
    as it stands, so that only the first solve starts from the slack basis (CLAUDE.md invariant 12); scipy's
    ``linprog`` is not called."""
    pool, k, root = _setup(*panel)
    made = _recording(monkeypatch)
    _refuse_scipy(monkeypatch)
    c = oddset.cut_root(pool, k, root)
    assert c is not None and len(made) == 1
    lp = made[0]
    assert lp.kwargs == dict(verbose=False, name="cut LP")
    assert len(lp.results) == c.rounds and lp.rows.shape[0] == c.cuts
    assert [r.cold for r in lp.results] == [True] + [False] * (c.rounds - 1)
    assert all(r.status == "optimal" for r in lp.results)


def test_without_numba_the_scipy_master_solves_the_cut_lp(monkeypatch):
    """Edge: without numba the engine would run as plain Python, so the cut LP stays on scipy's master: no engine LP
    is made, and the bound is a valid one above the root's."""
    pool, k, root = _setup(*CUT)
    made = _recording(monkeypatch)
    monkeypatch.setattr(columns, "_NUMBA", False)
    c = oddset.cut_root(pool, k, root)
    assert not made
    assert c is not None and root.bound < c.bound <= _opt(pool, CUT[1], k)


def test_the_cut_module_holds_no_highs_model():
    """The cut LP has no HiGHS model of its own: nothing here sizes HiGHS's thread scheduler, which a model of the
    cut phase once sized at one thread for the whole process."""
    assert not hasattr(oddset, "highspy") and not hasattr(oddset, "_HighsMaster")


def _same_program(panel):
    """The two masters holding one program: the root's columns and the odd sets of its point, columns and cuts
    added in turn, so that columns precede cuts and follow them."""
    pool, k, root = _setup(*panel)
    n = panel[1]
    cols = np.asarray(root.master_columns, dtype=np.int64)
    sets = oddset.odd_sets(root.primal_members, n)
    assert cols.size > 3 and sets.shape[0] >= 1
    masters = [oddset._LinprogMaster(pool, 1.0, n, k), oddset._CoverMaster(pool, 1.0, n, k)]
    for M in masters:
        M.add_cols(cols[:3])
        M.add_cuts(sets[:1])
        M.add_cols(cols[3:])
        M.add_cuts(sets[1:])
    return pool, k, n, cols, sets, masters


@needs_numba
@pytest.mark.parametrize("panel", [CUT, CUT3])
def test_the_cover_master_solves_the_program_scipy_solves(panel):
    """Unit: on one program the engine's value is scipy's (scipy the oracle); its point covers each market once
    with at least k groups and satisfies each cut; its multipliers have the right signs and give the value back
    (strong duality), so they are the program's duals and not another's."""
    pool, k, n, cols, sets, (reference, M) = _same_program(panel)
    want = reference.solve()
    pi, sigma, mu, value, x = M.solve()
    assert value == pytest.approx(want[3], rel=1e-9)
    mem = pool.members[cols]
    cover_ = np.zeros(n)
    for j, row in enumerate(mem):
        cover_[row[row >= 0]] += x[j]
    par = oddset.parities(oddset.group_words(mem, n), sets).astype(float)
    assert x.shape == (cols.size,) and (x >= -1e-9).all() and (x <= 1 + 1e-9).all()
    assert np.allclose(cover_, 1.0, atol=1e-8) and x.sum() >= k - 1e-8 and (par @ x >= 1 - 1e-8).all()
    assert pi.shape == (n,) and mu.shape == (sets.shape[0],) and sigma >= 0.0 and (mu >= 0.0).all()
    rc = pool.cost[cols] - np.array([pi[row[row >= 0]].sum() for row in mem]) - sigma - par.T @ mu
    dual = pi.sum() + sigma * k + mu.sum() + np.minimum(rc, 0.0).sum()
    assert dual == pytest.approx(value, rel=1e-9, abs=1e-9)


@needs_numba
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 9), Q=st.integers(1, 3),
       ops=st.lists(st.tuples(st.booleans(), st.integers(1, 6)), min_size=1, max_size=6))
def test_property_the_cover_master_has_scipys_value_after_any_sequence_of_additions(seed, n, Q, ops):
    """Property: from a design's columns, after every step of any sequence of column additions and cuts of odd
    sets (which every design satisfies, so the program stays feasible), the engine's LP, continued from the basis
    its last solve ended at, has the value scipy finds from nothing, and multipliers of the right signs."""
    if not columns.feasible(n, Q, 1):
        return
    pool = columns.score_columns(np.arange(n), _panel(seed, n, 8), Q)
    k = columns.min_groups(n, Q, 1)
    rng = np.random.default_rng(seed)
    design = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    masters = [oddset._LinprogMaster(pool, 1.0, n, k), oddset._CoverMaster(pool, 1.0, n, k)]
    for M in masters:
        M.add_cols(design)
    for is_cols, m in ops:
        new = rng.choice(pool.cost.size, size=m) if is_cols else _random_sets(rng, n, m)
        for M in masters:
            (M.add_cols if is_cols else M.add_cuts)(new)
        want, got = (M.solve() for M in masters)
        assert want is not None and got is not None
        assert got[3] == pytest.approx(want[3], rel=1e-8, abs=1e-8)
        assert got[1] >= 0.0 and (got[2] >= 0.0).all() and got[2].shape == (masters[1].sets.shape[0],)


# --- unit: the lazy holder ----------------------------------------------------------------------------------------

def _count_calls(monkeypatch):
    calls = []
    real = oddset.cut_root

    def spy(*a, **kw):
        calls.append(a)
        return real(*a, **kw)
    monkeypatch.setattr(oddset, "cut_root", spy)
    return calls


def test_the_holder_computes_once_and_serves_every_ask_at_or_below_its_scope(monkeypatch):
    pool, k, root = _setup(*CUT)
    z, rows = _start(pool, root, k, CUT[2])
    calls = _count_calls(monkeypatch)
    holder = oddset.LazyCuts(pool, k, root)
    first = holder.at(z, rows)
    assert first is not None and holder.at(z, rows) is first
    assert holder.at(Fraction(root.bound), rows) is first
    assert holder.at(z + 1, rows) is None                    # above the scope: the plain root
    assert len(calls) == 1
    rep = holder.report()
    assert rep["odd_set_status"] == "raised" and rep["odd_set_cuts"] == first.cuts
    assert rep["odd_set_bound"] == first.bound and rep["odd_set_scope"] == first.scope


def test_the_holder_asked_with_no_incumbent_scopes_every_row(monkeypatch):
    pool, k, root = _setup(*CUT)
    z, rows = _start(pool, root, k, CUT[2])
    holder = oddset.LazyCuts(pool, k, root)
    c = holder.at()
    assert c.scope == len(pool) and holder.at(z, rows) is c


def test_the_holder_reports_when_nothing_was_asked_and_when_nothing_separates():
    pool, k, root = _setup(*CUT)
    rep = oddset.LazyCuts(pool, k, root).report()
    assert rep["odd_set_status"] == "not_run" and rep["odd_set_cuts"] == 0 and rep["odd_set_bound"] is None
    pool, k, root = _setup(*NOCUT)
    holder = oddset.LazyCuts(pool, k, root)
    assert holder.at() is None
    assert holder.report()["odd_set_status"] == "none"


def test_the_holder_reports_a_cut_bound_that_does_not_beat_the_root(monkeypatch):
    pool, k, root = _setup(*CUT)
    monkeypatch.setattr(oddset, "cut_bound", lambda *a: (root.bound, np.asarray(a[1], dtype=float) * 0.0))
    holder = oddset.LazyCuts(pool, k, root)
    assert holder.at() is None
    assert holder.report()["odd_set_status"] == "no_gain"


# --- unit: rule C, the start ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("panel", [CUT, CUT3, NOCUT, (5, 12, 2), (2, 10, 3)])
def test_the_start_is_mains_when_the_first_window_holds_a_design(panel):
    pool, k, root = _setup(*panel)
    asked = []
    plain = cover.start_design(pool, root, k, panel[2])
    got = cover.start_design(pool, root, k, panel[2], rerank=lambda: asked.append(1))
    assert plain.rows.size and not asked
    assert np.array_equal(got.rows, plain.rows) and got.nodes == plain.nodes and got.status == plain.status


def _spy_windows(monkeypatch):
    seen = []
    real = cover.search

    def spy(pool, root, keep, *a, **kw):
        seen.append(np.asarray(keep).copy())
        return real(pool, root, keep, *a, **kw)
    monkeypatch.setattr(cover, "search", spy)
    return seen


def test_a_capped_first_window_is_searched_again_ranked_by_the_rerank_vector(monkeypatch):
    pool, k, root = _setup(*CUT)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 1)
    seen = _spy_windows(monkeypatch)
    v = np.random.default_rng(0).random(len(pool))
    count = min(len(pool), cover.START_PER_UNIT * CUT[1])
    out = cover.start_design(pool, root, k, CUT[2], rerank=lambda: v)
    assert len(seen) == 2
    assert np.array_equal(seen[1], np.flatnonzero(v <= np.partition(v, count - 1)[count - 1]))
    assert out.status != "proved" or out.rows.size


def test_a_capped_first_window_with_no_rerank_vector_returns_as_main_does(monkeypatch):
    pool, k, root = _setup(*CUT)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 1)
    seen = _spy_windows(monkeypatch)
    out = cover.start_design(pool, root, k, CUT[2], rerank=lambda: None)
    assert len(seen) == 1 and out.rows.size == 0


def test_an_empty_first_window_is_searched_again_at_its_count_then_widened(monkeypatch):
    """A first window proved to hold no design: the same count again by the rerank vector, then main's widening."""
    pool, k, root = _setup(5, 12, 2)
    monkeypatch.setattr(cover, "START_PER_UNIT", 1)            # twelve groups: no exact cover of twelve markets
    count = 12
    first = cover.search(pool, root, np.flatnonzero(root.reduced_costs <= np.partition(root.reduced_costs,
                         count - 1)[count - 1]), k, 2, np.inf, cover.START_NODE_LIMIT)
    assert first.status == "proved" and first.rows.size == 0
    seen = _spy_windows(monkeypatch)
    v = -root.reduced_costs
    cover.start_design(pool, root, k, 2, rerank=lambda: v)
    assert np.array_equal(seen[1], np.flatnonzero(v <= np.partition(v, count - 1)[count - 1]))
    assert seen[0].size == seen[1].size == count
    assert all(a.size < b.size for a, b in zip(seen[1:], seen[2:]))


def test_the_rerank_is_asked_once(monkeypatch):
    pool, k, root = _setup(5, 12, 2)
    asked = []
    monkeypatch.setattr(cover, "START_PER_UNIT", 1)
    cover.start_design(pool, root, k, 2, rerank=lambda: asked.append(1))
    assert len(asked) == 1


# --- unit: the proof and the certificate read the cut pair ---------------------------------------------------------

def _spy_vtree(monkeypatch):
    seen = []
    real = vtree.search

    def spy(pool, root, keep, *a, budget=None, **kw):
        seen.append(dict(root=root, keep=np.asarray(keep).copy(), budget=budget))
        return real(pool, root, keep, *a, budget=budget, **kw)
    monkeypatch.setattr(vtree, "search", spy)
    return seen


def test_the_proof_keeps_what_the_filter_keeps_and_budgets_with_the_cut_pair(monkeypatch):
    pool, k, root = _setup(*CUT)
    z, rows = _start(pool, root, k, CUT[2])
    c = oddset.cut_root(pool, k, root, z, rows)
    seen = _spy_vtree(monkeypatch)
    out = columns._search_from(pool, root, k, CUT[2], 10**8, z, rows, cut=c)
    assert out["search"] == "proved"
    first = seen[0]
    assert first["root"] is root                                  # the volume start reads the plain duals
    assert first["budget"][0] is c.reduced_costs and first["budget"][1] == c.bound
    want = np.flatnonzero(c.filter <= columns._up(columns._cutoff(z) - Fraction(root.bound)))
    assert np.array_equal(first["keep"], want)


def test_the_count_split_reads_the_cut_pairs_bound_and_sigma():
    pool, k, root = _setup(*CUT)
    c = oddset.cut_root(pool, k, root)
    keep = np.arange(len(pool))
    plan = columns._count_plan(pool, root, keep, k, CUT[2], Fraction(10**9), pair=c)
    if plan[2] is not None:
        assert plan[2] == columns._down(Fraction(c.bound) + Fraction(c.sigma))
    plain = columns._count_plan(pool, root, keep, k, CUT[2], Fraction(10**9))
    if plain[2] is not None:
        assert plain[2] == columns._down(Fraction(root.bound) + Fraction(root.sigma))


@pytest.mark.parametrize("panel", [(7, 24, 2), (0, 20, 2), (1, 20, 2)])
def test_the_split_proof_with_cuts_proves_the_unsplit_optimum(panel):
    pool, k, root = _setup(*panel)
    z, rows = _start(pool, root, k, panel[2])
    c = oddset.cut_root(pool, k, root, z, rows)
    plain = columns._search_from(pool, root, k, panel[2], 10**8, z, rows, count_split=False)
    cut = columns._search_from(pool, root, k, panel[2], 10**8, z, rows, count_split=True, cut=c)
    assert plain["search"] == cut["search"] == "proved"
    assert float(pool.cost[cut["rows"]].sum()) == pytest.approx(float(pool.cost[plain["rows"]].sum()), rel=1e-12)


def test_the_tail_searches_only_the_groups_the_proofs_filter_keeps(monkeypatch):
    """The k + 1 side's survivors are a subset of the proof's: a group the root's reduced costs exclude stays out of
    the tail where the cut pair's reduced costs admit it. Lowering a cut reduced cost to 0 only weakens the pair's
    budget, so the weakened pair is still a bound, and the proof's optimum is unchanged."""
    panel = (7, 24, 2)
    pool, k, root = _setup(*panel)
    z, rows = _start(pool, root, k, panel[2])
    c = oddset.cut_root(pool, k, root, z, rows)
    cutoff = columns._cutoff(z)
    out = np.asarray(root.reduced_costs) > columns._up(cutoff - Fraction(root.bound))
    assert out.any()
    weak = dataclasses.replace(c, reduced_costs=np.where(out, 0.0, c.reduced_costs))
    seen = _spy_vtree(monkeypatch)
    monkeypatch.setattr(columns, "_tail_lp", lambda *a, **kw: None)         # the tail is searched at the pair
    res = columns._search_from(pool, root, k, panel[2], 10**8, z, rows, count_split=True, cut=weak)
    assert res["count_split"] == "both" and res["count_split_tail"] == "lp_failed" and len(seen) == 2
    keep = np.flatnonzero(weak.filter <= columns._up(cutoff - Fraction(root.bound)))
    assert set(seen[1]["keep"].tolist()) <= set(keep.tolist())
    plain = columns._search_from(pool, root, k, panel[2], 10**8, z, rows, count_split=False)
    assert res["search"] == plain["search"] == "proved"
    assert float(pool.cost[res["rows"]].sum()) == pytest.approx(float(pool.cost[plain["rows"]].sum()), rel=1e-12)


def test_the_start_reads_the_plain_root_when_the_cuts_form_nothing(monkeypatch):
    """A first window that holds no design asks for the cuts; where none forms, the rerank gives the start search no
    vector and the start is reported as plain."""
    pool, k, root = _setup(*NOCUT)
    got, real = [], cover.start_design

    def spy(*a, rerank=None, **kw):
        got.append(rerank())
        return real(*a, **kw)
    monkeypatch.setattr(cover, "start_design", spy)
    cuts = oddset.LazyCuts(pool, k, root)
    out = columns._search(pool, root, k, NOCUT[2], 10**6, cuts=cuts)
    assert got == [None] and cuts.start == "plain"
    assert cuts.report()["odd_set_status"] == "none" and out["rows"].size


def test_the_certificate_steps_from_the_cut_bound_and_keeps_what_the_filter_keeps(monkeypatch):
    pool, k, root = _setup(*CUT)
    z, rows = _start(pool, root, k, CUT[2])
    c = oddset.cut_root(pool, k, root, z, rows)
    seen = _spy_vtree(monkeypatch)
    out = columns._certify(pool, root, k, CUT[2], z, rows, 10**8, cut=c)
    assert out["search"] == "proved"
    first = seen[0]
    U = Fraction(c.bound) * (1 + Fraction(cover.CERTIFY_STEP))
    T = columns._cutoff(z)
    want = np.flatnonzero(c.filter <= columns._up(min(U, T) - Fraction(root.bound)))
    assert np.array_equal(first["keep"], want)
    assert first["budget"][0] is c.reduced_costs and first["budget"][1] == c.bound and first["root"] is root
    assert out["lower"] >= c.bound or out["rows"].size


def test_the_certificate_closes_in_closed_form_when_the_cut_bound_reaches_the_target():
    pool, k, root = _setup(*CUT)
    z, rows = _start(pool, root, k, CUT[2])
    c = oddset.cut_root(pool, k, root, z, rows)
    high = dataclasses.replace(c, bound=float(z) + 1.0)
    out = columns._certify(pool, root, k, CUT[2], z, rows, 10**8, cut=high)
    assert out["search"] == "proved" and out["rounds"] == 0


# --- integration: solve_exact ----------------------------------------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**5), n=st.integers(6, 10), Q=st.integers(2, 3))
def test_property_solve_exact_with_cuts_returns_the_optimum(seed, n, Q):
    """Property: with the cuts, the exact path returns an optimal design on every small panel."""
    Y = _panel(seed, n)
    chosen, d = columns.solve_exact(np.arange(n), Y, Q, odd_set_cuts=True)
    pool = columns.score_columns(np.arange(n), Y, Q)
    k = columns.min_groups(n, Q, 1)
    assert d["status"] == "optimal"
    assert d["objective_value"] == pytest.approx(_opt(pool, n, k), rel=1e-9, abs=1e-12)
    assert d["dual_bound"] <= d["objective_upper"]


def test_popmusic_reads_the_filter_and_the_plain_bound(monkeypatch):
    seen = []
    real = popmusic.improve

    def spy(pool, root, *a, **kw):
        seen.append(root)
        return real(pool, root, *a, **kw)
    monkeypatch.setattr(popmusic, "improve", spy)
    made = []
    real_root = oddset.cut_root

    def spy_root(*a, **kw):
        c = real_root(*a, **kw)
        made.append(c)
        return c
    monkeypatch.setattr(oddset, "cut_root", spy_root)
    n, Q = CUT[1], CUT[2]
    columns.solve_exact(np.arange(n), _panel(CUT[0], n), Q, odd_set_cuts=True)
    assert seen and made and made[0] is not None
    assert seen[0].reduced_costs is made[0].filter
    pool, k, root = _setup(*CUT)
    assert seen[0].bound == root.bound and np.array_equal(seen[0].pi, root.pi)


def test_the_off_switch_never_forms_the_cut_root(monkeypatch):
    calls = _count_calls(monkeypatch)
    starts = []
    real = cover.start_design

    def spy(*a, rerank=None, **kw):
        starts.append(rerank)
        return real(*a, rerank=rerank, **kw)
    monkeypatch.setattr(cover, "start_design", spy)
    n, Q = CUT[1], CUT[2]
    _, d = columns.solve_exact(np.arange(n), _panel(CUT[0], n), Q, odd_set_cuts=False)
    assert not calls and starts == [None]
    assert d["odd_set_status"] == "off" and d["odd_set_bound"] is None


def test_the_proof_and_the_certificate_are_handed_the_cut_root(monkeypatch):
    """Wiring: on an arm whose cuts raise the bound, solve_exact hands the proof the cut root the holder formed, and
    hands it to the certificate too when the proof stops at its cap."""
    made = []
    real_root = oddset.cut_root

    def spy_root(*a, **kw):
        c = real_root(*a, **kw)
        made.append(c)
        return c
    proofs, certs = [], []
    real_from, real_cert = columns._search_from, columns._certify

    def spy_from(*a, cut=None, **kw):
        proofs.append(cut)
        return real_from(*a, cut=cut, **kw)

    def spy_cert(*a, cut=None, **kw):
        certs.append(cut)
        return real_cert(*a, cut=cut, **kw)
    monkeypatch.setattr(oddset, "cut_root", spy_root)
    monkeypatch.setattr(columns, "_search_from", spy_from)
    monkeypatch.setattr(columns, "_certify", spy_cert)
    n, Q = CUT[1], CUT[2]
    Y = _panel(CUT[0], n)
    columns.solve_exact(np.arange(n), Y, Q)
    assert len(made) == 1 and made[0] is not None and proofs and all(p is made[0] for p in proofs)
    _, d = columns.solve_exact(np.arange(n), Y, Q, search_node_limit=1)
    assert len(made) == 2 and certs and all(c is made[1] for c in certs)
    assert d["status"] == "optimal"


def test_the_mip_path_reads_the_plain_root(monkeypatch):
    calls = _count_calls(monkeypatch)
    n, Q = CUT[1], CUT[2]
    _, d = columns.solve_exact(np.arange(n), _panel(CUT[0], n), Q, search_node_limit=0)
    assert not calls and d["odd_set_status"] == "not_run"


def test_the_solve_report_carries_the_cuts():
    d = dict(backend="search", status="optimal", presolve_retry=False, mip_rel_gap_requested=0.0,
             mip_abs_gap_requested=0.0, gap_enforced=True, objective_value=1.0, solve_seconds=0.0,
             odd_set_cuts=3, odd_set_bound=0.5, odd_set_status="raised")
    r = MipSolveReport.from_diagnostics(d)
    assert (r.odd_set_cuts, r.odd_set_bound, r.odd_set_status) == (3, 0.5, "raised")


# --- logging ---------------------------------------------------------------------------------------------------------

def test_the_cut_phase_is_silent_by_default_and_logs_each_round_with_verbose(caplog):
    """Off, nothing is logged; on, each round of the cut LP and its bound are logged through the exact path's logger
    (CLAUDE.md invariant 10)."""
    n, Q = CUT[1], CUT[2]
    Y = _panel(CUT[0], n)
    name = columns.__name__
    with caplog.at_level(logging.DEBUG, logger=name):
        columns.solve_exact(np.arange(n), Y, Q, odd_set_cuts=True)
    assert not [r for r in caplog.records if r.name.startswith("mlsynth")]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=name):
        columns.solve_exact(np.arange(n), Y, Q, odd_set_cuts=True, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name == name]
    assert any(line.startswith("odd-set cuts: round") for line in lines)
    assert any(line.startswith("odd-set cuts: bound") for line in lines)


def _cut_lp_lines(caplog):
    """The cut LP's iteration lines: the engine's logger, the LP's name first."""
    return [r for r in caplog.records if r.name == ENGINE and r.getMessage().startswith("cut LP: ")
            and (" primal it " in r.getMessage() or " dual it " in r.getMessage())]


@needs_numba
def test_the_cut_lp_logs_one_line_an_iteration_with_verbose_and_nothing_without(monkeypatch, caplog):
    """Off, the cut root emits nothing through any of the library's loggers; on, the cut LP logs one INFO line an
    iteration through the engine's logger while it runs, as many lines as the iterations its solves report
    (CLAUDE.md invariant 10). The log changes nothing the cut root returns."""
    pool, k, root = _setup(*CUT)
    made = _recording(monkeypatch)
    with caplog.at_level(logging.DEBUG):
        quiet = oddset.cut_root(pool, k, root)
    assert quiet is not None and not [r for r in caplog.records if r.name.startswith("mlsynth")]
    caplog.clear()
    with caplog.at_level(logging.INFO):
        loud = oddset.cut_root(pool, k, root, verbose=True)
    assert [m.kwargs for m in made] == [dict(verbose=False, name="cut LP"), dict(verbose=True, name="cut LP")]
    lines = _cut_lp_lines(caplog)
    iterations = sum(r.iterations for r in made[1].results)
    assert iterations > 0 and len(lines) == iterations
    assert all(r.levelno == logging.INFO for r in lines)
    assert (loud.bound, loud.cuts, loud.rounds, loud.lp_value) == (quiet.bound, quiet.cuts, quiet.rounds, quiet.lp_value)


@needs_numba
def test_the_exact_solve_passes_verbose_to_the_cut_lp(caplog):
    """With ``verbose`` the exact solve's log holds the cut LP's iteration lines; without it, nothing."""
    n, Q = CUT[1], CUT[2]
    Y = _panel(CUT[0], n)
    with caplog.at_level(logging.INFO):
        columns.solve_exact(np.arange(n), Y, Q, verbose=True)
    assert _cut_lp_lines(caplog)
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        columns.solve_exact(np.arange(n), Y, Q)
    assert not [r for r in caplog.records if r.name.startswith("mlsynth")]


@needs_numba
def test_the_holder_passes_verbose_to_the_cut_lp(monkeypatch):
    pool, k, root = _setup(*CUT)
    made = _recording(monkeypatch)
    assert oddset.LazyCuts(pool, k, root, verbose=True).at() is not None
    assert oddset.LazyCuts(pool, k, root).at() is not None
    assert [m.kwargs["verbose"] for m in made] == [True, False]


# --- failure -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0])
def test_the_cut_root_and_its_holder_refuse_a_verbose_that_is_not_a_bool(bad):
    pool, k, root = _setup(*CUT)
    with pytest.raises(MlsynthConfigError, match="verbose"):
        oddset.cut_root(pool, k, root, verbose=bad)
    with pytest.raises(MlsynthConfigError, match="verbose"):
        oddset.LazyCuts(pool, k, root, verbose=bad)


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0])
def test_solve_exact_refuses_odd_set_cuts_that_is_not_a_bool(bad):
    with pytest.raises(MlsynthConfigError, match="odd_set_cuts"):
        columns.solve_exact(np.arange(8), _panel(0, 8), 2, odd_set_cuts=bad)


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_the_config_refuses_odd_set_cuts_that_is_not_a_bool(bad):
    df = make_seasonal_sales_panel(units_per_arm=6, arms=("A",), T=20, seed=0)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=1,
               compute_power=False, display_graphs=False, odd_set_cuts=bad)
    with pytest.raises(MlsynthConfigError, match="odd_set_cuts"):
        PANGEO(cfg)


# --- edge --------------------------------------------------------------------------------------------------------------

def test_one_group_arm_admits_no_cut():
    pool, k, root = _setup(0, 2, 1)
    assert oddset.cut_root(pool, k, root) is None


def test_a_root_without_its_lp_point_separates_nothing():
    pool, k, root = _setup(*CUT)
    bare = dataclasses.replace(root, primal_members=None, primal_x=None)
    assert oddset.cut_root(pool, k, bare) is None


# --- the masters' failure paths -----------------------------------------------------------------------------------

def _cover_master():
    pool, k, root = _setup(*CUT)
    n = int(pool.unit_indices.size)
    M = oddset._CoverMaster(pool, 1.0, n, k)
    M.add_cols(np.asarray(root.master_columns, dtype=np.int64))
    return M


@needs_numba
@pytest.mark.parametrize("status", ["infeasible", "iteration_limit", "cutoff"])
def test_the_cover_master_returns_none_when_the_lp_reaches_no_optimum(monkeypatch, status):
    """Failure: an LP that stops anywhere but at an optimum is reported as no solution, and its multipliers are not
    read as duals (the cut root then ends at the last duals, or reports ``lp_failed``)."""
    M = _cover_master()
    assert M.solve() is not None
    real = M.lp.solve
    monkeypatch.setattr(M.lp, "solve", lambda **kw: dataclasses.replace(real(**kw), status=status))
    assert M.solve() is None


@needs_numba
def test_the_cover_master_returns_none_on_a_cut_no_column_meets():
    """Failure: over one design's groups, the row of a set that is one whole group of even size holds no column
    (that group meets the set evenly and every other group not at all), so the LP is infeasible: the engine says
    so, and the master returns None."""
    pool, k, _ = _setup(*CUT)
    n = CUT[1]
    design = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    M = oddset._CoverMaster(pool, 1.0, n, k)
    M.add_cols(design)
    assert M.solve() is not None
    group = [int(u) for u in pool.members[design[0]] if u >= 0]
    assert len(group) % 2 == 0
    M.add_cuts(np.array([[sum(1 << u for u in group)]], dtype=np.uint64))
    assert M.solve() is None
    assert M.lp.solve().status == "infeasible"


@needs_numba
def test_a_cut_lp_the_engine_cannot_solve_gives_no_cut_root(monkeypatch):
    """Failure: an engine LP that is infeasible at its first solve leaves the cut root with no duals, and the
    holder reports ``lp_failed``, not a bound."""
    pool, k, root = _setup(*CUT)

    class Infeasible(CoverLP):
        def solve(self, **kw):
            return dataclasses.replace(super().solve(**kw), status="infeasible")

    monkeypatch.setattr(oddset, "CoverLP", Infeasible)
    holder = oddset.LazyCuts(pool, k, root)
    assert holder.at() is None
    assert holder.report()["odd_set_status"] == "lp_failed"


def test_the_linprog_master_returns_none_when_linprog_finds_no_optimum(monkeypatch):
    """Failure: linprog's non-zero status is reported as no solution, not read as duals."""
    pool, k, root = _setup(*CUT)
    n = int(pool.unit_indices.size)
    M = oddset._LinprogMaster(pool, 1.0, n, k)
    M.add_cols(np.asarray(root.master_columns, dtype=np.int64))
    assert M.solve() is not None

    class Failed:
        status = 2

    monkeypatch.setattr(columns, "_linprog", lambda *a, **k: Failed())
    assert M.solve() is None
