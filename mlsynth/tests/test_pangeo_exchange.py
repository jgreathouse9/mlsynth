"""Exchange dominance of group pairs (:mod:`mlsynth.utils.pangeo_helpers.exchange`) in the proof's tree
(:func:`mlsynth.utils.pangeo_helpers.vtree.search`).

Two disjoint groups G and H of a pool are a dominated pair when another split of their union into two groups of the
pool, G' and H', costs less. Exchanging G and H for G' and H' in a design keeps an exact cover with as many groups, so
a design holding a dominated pair is not optimal, and the tree drops a child that forms one with its parent. The tests
hold the module to that claim:

- the flags against a brute force over every pair in exact rationals: every flagged pair is dominated in exact
  arithmetic, on ill-conditioned costs as well, and on costs without near ties every dominated pair is flagged;
- the partner lists' structure, pairs outside the cut, ties, and pools of more than 64 units;
- the share estimate: drawing every pair, it counts what the flags count, and it is deterministic;
- the tree: hand arms on which the flags drop known children, with the nodes counted; the marks of one list do not
  reach the next; the gate's steps, taken in the run (an estimate that waits for its probe, a low share, a pairs cap,
  a tree that ends within its rent, flags made before the first placement as if given from the start, flags made where
  a work limit would have stopped the tree, at the target of that moment); the same optimum as without the flags over
  arms, incumbents, gaps, fixing, table sizes, threads, probes, rents and two mask words; the gate's inputs
  registered for a tree's run alone, removed when the tree raises, and kept apart for two searches at once;
- malformed settings refused.
"""
from __future__ import annotations

import inspect
import itertools
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns, cover, exchange, vtree


# --- fixtures -----------------------------------------------------------------------------------------------------

def _pool(groups, lo, up, n):
    """A hand pool whose groups carry the cost intervals [lo, up]."""
    w = max(len(g) for g in groups)
    members = -np.ones((len(groups), w), dtype=np.int64)
    for j, g in enumerate(groups):
        members[j, :len(g)] = sorted(g)
    lo, up = np.asarray(lo, dtype=float), np.asarray(up, dtype=float)
    return columns.ColumnPool(np.arange(n), members, (lo + up) / 2, np.zeros(len(groups), dtype=np.int64), True,
                              lo.copy(), up.copy())


def _held(n):
    """Zero multipliers, held by taking no volume steps: a node's bound is the lower cost of its path."""
    class Root:
        pass
    root = Root()
    root.pi, root.sigma = np.zeros(n), 0.0
    return root


def _inputs(groups, n):
    """The masks and lowest units of hand groups, as the tree builds them."""
    pool = _pool(groups, [1.0] * len(groups), [1.0] * len(groups), n)
    mem = np.ascontiguousarray(pool.members, dtype=np.int64)
    return vtree._group_masks(mem, vtree._words(n)), exchange.lowest_units(mem)


def _brute(groups, lo, up, rcp, cut):
    """Every in-budget disjoint pair (the group with the lower lowest unit first, kept when the other's reduced cost
    is below the cut less its own, as the scan compares them) and the ones another in-budget pair of the same union
    beats in exact rationals: the upper costs of the other pair below the lower costs of this one."""
    K = len(groups)
    pairs = []
    for i, j in itertools.combinations(range(K), 2):
        if groups[i] & groups[j]:
            continue
        a, b = (i, j) if min(groups[i]) < min(groups[j]) else (j, i)
        if rcp[b] < cut - rcp[a]:
            pairs.append((a, b))
    by_union = {}
    for a, b in pairs:
        by_union.setdefault(groups[a] | groups[b], []).append((a, b))
    dominated = set()
    for split in by_union.values():
        for a, b in split:
            here = Fraction(float(lo[a])) + Fraction(float(lo[b]))
            if any(Fraction(float(up[c])) + Fraction(float(up[d])) < here for c, d in split if (c, d) != (a, b)):
                dominated.add(frozenset((a, b)))
    return pairs, dominated


def _flagged(part):
    """The flagged pairs of a :class:`.exchange.Partners`, from its lists."""
    out = set()
    for i in range(part.ptr.size - 1):
        for j in part.idx[part.ptr[i]:part.ptr[i + 1]]:
            out.add(frozenset((i, int(j))))
    return out


def _random_pool(seed, n, sizes, groups_max, level=1.0, spread=1.0, ties=False):
    """Distinct random groups of the given sizes over n units, lower costs around ``level`` with relative spread
    ``spread`` (integers when ``ties``, so sums tie or differ by at least 1), upper costs at or just above them, and
    reduced costs in eighths."""
    rng = np.random.default_rng(seed)
    every = [frozenset(c) for s in sizes for c in itertools.combinations(range(n), s)]
    pick = rng.permutation(len(every))[:groups_max]
    groups = [every[p] for p in sorted(pick)]
    K = len(groups)
    if ties:
        lo = rng.integers(1, 6, size=K).astype(float)
        up = lo.copy()
    else:
        lo = level * (1.0 + spread * rng.random(K))
        up = lo + level * spread * 1e-3 * rng.random(K) * (rng.random(K) < 0.5)
    rcp = rng.integers(0, 16, size=K) / 8.0
    return groups, lo, up, rcp


def _check_flags(groups, lo, up, rcp, cut, n, complete):
    masks, low = _inputs(groups, n)
    part = exchange.partners(masks, rcp, np.asarray(lo, float), np.asarray(up, float), low, n, cut)
    pairs, dominated = _brute(groups, lo, up, rcp, cut)
    flagged = _flagged(part)
    assert part.pairs == len(pairs)
    assert part.unions == len({groups[a] | groups[b] for a, b in pairs})
    assert part.dominated == len(flagged)
    assert flagged <= dominated, "every flagged pair is dominated in exact arithmetic"
    if complete:
        assert flagged == dominated, "away from near ties every dominated pair is flagged"
    return part, flagged


# --- the flags ----------------------------------------------------------------------------------------------------

def test_smoke_the_flags_on_a_small_pool():
    """Smoke: the six pairs of four units: of the three splits of {0, 1, 2, 3}, the two dearer are flagged, each in
    both of its groups' lists."""
    groups = [frozenset(g) for g in [(0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)]]
    lo = [1.0, 5.0, 2.0, 2.0, 4.5, 3.0]
    part, flagged = _check_flags(groups, lo, lo, np.zeros(6), 1.0, 4, True)
    assert flagged == {frozenset((0, 1)), frozenset((4, 5))}
    assert (part.pairs, part.unions, part.dominated) == (3, 1, 2)
    assert part.ptr.tolist() == [0, 1, 2, 2, 2, 3, 4]
    assert part.idx.tolist() == [1, 0, 5, 4]


@pytest.mark.parametrize("seed", range(8))
def test_the_flags_are_the_brute_forces_on_costs_without_near_ties(seed):
    """Unit: on random pools of pairs and triples over seven units, costs well apart, the flags are the exact
    dominated pairs, and so are the counts of pairs and unions."""
    groups, lo, up, rcp = _random_pool(seed, 7, (2, 3), 40)
    _check_flags(groups, lo, up, rcp, 1.0 + 1 / 16, 7, True)


def test_equal_costs_flag_nothing():
    """Unit: three splits of one union at the same cost: none is beaten, none flagged (the comparison is strict)."""
    groups = [frozenset(g) for g in [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]]
    part, flagged = _check_flags(groups, [2.0] * 6, [2.0] * 6, np.zeros(6), 1.0, 4, True)
    assert flagged == set() and part.dominated == 0


def _meeting(c):
    """The summed cost s of the split (0, 2), (1, 3) of {0, 1, 2, 3}, at s / 2 a group, whose upper bound
    (:func:`.vtree._up`) equals the lower bound (:func:`.vtree._low`) of the split (0, 1), (2, 3) at c a group,
    exactly: found by stepping one ulp at a time from below. None when no double meets it."""
    low = vtree._low(2 * c, 2 * c, 2)
    s = (low - vtree._ETA) / (1 + vtree._gam(4) + vtree._gam(2))
    for _ in range(20):
        s = np.nextafter(s, -np.inf)
    while vtree._up(s, s, 2) < low:
        s = np.nextafter(s, np.inf)
    return s if vtree._up(s, s, 2) == low else None


@pytest.mark.parametrize("c", [1.0, 0.75, 3.0, 0.3])
@pytest.mark.parametrize("words", [1, 2])
def test_bounds_that_only_meet_flag_nothing(c, words):
    """Unit: the split (0, 1), (2, 3) at c a group, against the split (0, 2), (1, 3) whose summed cost's upper bound
    equals the first split's lower bound exactly: neither is flagged, since only bounds strictly apart certify the
    exchange; one ulp cheaper, the first is. On masks of one word and of two (:func:`.vtree._xflag1`,
    :func:`.vtree._xflagw`), and in the estimate drawing every pair (:func:`.vtree._xdraw`)."""
    s = _meeting(c)
    assert s is not None and s < 2 * c
    groups = [frozenset(g) for g in [(0, 1), (2, 3), (0, 2), (1, 3)]]
    masks, low = _inputs(groups, 4)
    if words == 2:
        masks = np.ascontiguousarray(np.hstack([masks, np.zeros_like(masks)]))
    kernel = vtree._xflag1 if words == 1 else vtree._xflagw
    for total, want in ((s, 0), (np.nextafter(s, -np.inf), 1)):
        cost = np.array([c, c, total / 2, total / 2])
        pairs, unions, nd, di, dj = kernel(masks, np.zeros(4), cost, cost.copy(), low, 4, 1.0, vtree._XBUCKET)
        assert (pairs, unions, nd) == (2, 1, want)
        if want:
            assert sorted([int(di[0]), int(dj[0])]) == [0, 1]
        est = exchange.estimate(masks, np.zeros(4), cost, cost.copy(), low, 4, 1.0, _all_pairs(np.zeros(4), 1.0))
        assert (est.in_budget, est.dominated) == (2, want)


def test_a_pair_outside_the_cut_is_neither_flagged_nor_an_alternative():
    """Unit: with the cheap split (0, 1), (2, 3) at reduced costs summing to the cut, it is not an in-budget pair:
    it flags nothing and is not flagged; the two other splits, within the cut, are compared with each other only."""
    groups = [frozenset(g) for g in [(0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)]]
    lo = [1.0, 5.0, 2.0, 2.0, 4.5, 3.0]
    rcp = np.array([0.0, 0.0, 0.5, 0.5, 0.0, 0.0])
    part, flagged = _check_flags(groups, lo, lo, rcp, 1.0, 4, True)
    assert flagged == {frozenset((4, 5))}
    assert (part.pairs, part.dominated) == (2, 1)


def test_more_than_64_units_flag_what_the_brute_force_does():
    """Edge: pairs over 70 units, whose masks take two words: the flags are the brute force's."""
    groups, lo, up, rcp = _random_pool(3, 70, (2,), 400)
    _, flagged = _check_flags(groups, lo, up, rcp, 1.0 + 1 / 16, 70, True)
    assert flagged, "the pool holds dominated pairs"


def test_an_empty_or_single_pool_flags_nothing():
    """Edge: no group, one group, and groups that all meet: no pair, nothing flagged, lists of the right length."""
    for groups, n in (([frozenset((0, 1))], 2), ([frozenset((0, 1)), frozenset((1, 2)), frozenset((0, 2))], 3)):
        part, flagged = _check_flags(groups, [1.0] * len(groups), [1.0] * len(groups), np.zeros(len(groups)), 1.0,
                                     n, True)
        assert (part.pairs, part.dominated) == (0, 0)
        assert part.ptr.tolist() == [0] * (len(groups) + 1)
    masks = np.zeros((0, 1), dtype=np.uint64)
    part = exchange.partners(masks, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), 4, 1.0)
    assert part.ptr.tolist() == [0] and part.idx.size == 0


def test_the_partner_lists_are_symmetric_sorted_and_hold_each_pair_once():
    """Unit: each flagged pair sits in both of its groups' lists, each list ascending without repeats."""
    groups, lo, up, rcp = _random_pool(11, 8, (2, 3), 60)
    part, flagged = _check_flags(groups, lo, up, rcp, 1.5 + 1 / 16, 8, True)
    assert part.idx.size == 2 * len(flagged)
    for i in range(len(groups)):
        row = part.idx[part.ptr[i]:part.ptr[i + 1]].tolist()
        assert row == sorted(set(row))
        for j in row:
            assert i in part.idx[part.ptr[j]:part.ptr[j + 1]].tolist()


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 9), triples=st.booleans(), count=st.integers(2, 50),
       level=st.sampled_from([1.0, 1e8, 1e15]), spread=st.sampled_from([1e-15, 1e-12, 1e-6, 1.0]),
       ties=st.booleans(), cut=st.sampled_from([0.0, 0.5 + 1 / 16, 1.0 + 1 / 16, 4.0]))
def test_property_every_flag_is_an_exact_dominance(seed, n, triples, count, level, spread, ties, cut):
    """Property: over random pools, levels to 1e15 with relative differences down to 1e-15, integer costs with ties,
    and cuts from nothing to everything, every flagged pair is beaten by another in-budget split of its union in exact
    rationals, and the counts of pairs and unions are the brute force's. With integer costs (sums tie or differ by at
    least 1) every dominated pair is flagged."""
    groups, lo, up, rcp = _random_pool(seed, n, (2, 3) if triples else (2,), count, level, spread, ties)
    _check_flags(groups, lo, up, rcp, cut, n, ties)



# --- the kernels --------------------------------------------------------------------------------------------------

def _kernel_flags(out):
    """(pairs, unions, flagged, the flagged pairs as ascending (lower, higher) tuples) of a flags kernel's result."""
    pairs, unions, nd, di, dj = out
    assert di.size == dj.size == nd
    return int(pairs), int(unions), int(nd), sorted(zip(np.minimum(di, dj).tolist(), np.maximum(di, dj).tolist()))


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 9), triples=st.booleans(), count=st.integers(2, 60),
       ties=st.booleans(), cut=st.sampled_from([0.0, 0.5 + 1 / 16, 1.0 + 1 / 16, 4.0, np.inf]),
       bucket=st.sampled_from([1, 2, 3, 8, 4096]), words=st.integers(2, 3))
def test_property_the_kernels_flag_the_same_pairs_at_any_width_and_bucket(seed, n, triples, count, ties, cut, bucket,
                                                                         words):
    """Property: the one-word kernel and the kernel of any width, with buckets from one pair to every pair of a
    unit, and masks padded with empty words, flag the same pairs, each once, and count the same pairs and unions;
    the kernel the tree calls takes the one or the other by the masks' width."""
    groups, lo, up, rcp = _random_pool(seed, n, (2, 3) if triples else (2,), count, ties=ties)
    masks, low = _inputs(groups, n)
    args = (np.asarray(rcp, float), np.asarray(lo, float), np.asarray(up, float), low, n, cut)
    want = _kernel_flags(vtree._xflag1(masks, *args, 4096))
    padded = np.zeros((masks.shape[0], words), dtype=np.uint64)
    padded[:, 0] = masks[:, 0]
    assert _kernel_flags(vtree._xflag1(masks, *args, bucket)) == want
    assert _kernel_flags(vtree._xflagw(masks, *args, bucket)) == want
    assert _kernel_flags(vtree._xflagw(padded, *args, bucket)) == want
    assert _kernel_flags(vtree._xflag(masks, *args)) == want
    assert _kernel_flags(vtree._xflag(padded, *args)) == want


def test_the_kernel_lists_hold_each_flagged_pair_in_both_groups_lists():
    """Unit: the tree's lists (:func:`.vtree._xlists`, in the order the pairs were flagged) hold each flagged pair in
    both of its groups' lists, once in each; :func:`.exchange.partners` holds the same lists in ascending order."""
    groups, lo, up, rcp = _random_pool(11, 8, (2, 3), 60)
    masks, low = _inputs(groups, 8)
    args = (np.asarray(rcp, float), np.asarray(lo, float), np.asarray(up, float), low, 8, 1.5 + 1 / 16)
    _, _, nd, di, dj = vtree._xflag(masks, *args)
    ptr, idx = vtree._xlists(len(groups), di, dj)
    part = exchange.partners(masks, *args)
    assert nd > 0 and idx.size == 2 * nd
    for i in range(len(groups)):
        mine = sorted(idx[ptr[i]:ptr[i + 1]].tolist())
        assert mine == part.idx[part.ptr[i]:part.ptr[i + 1]].tolist()
        assert mine == sorted([int(b) for a, b in zip(di, dj) if a == i] + [int(a) for a, b in zip(di, dj) if b == i])


def test_the_radix_order_is_the_stable_order_on_ties_zeros_and_extremes():
    """Unit: the flags' and the estimate's order of the reduced costs (:func:`.vtree._xorder`) is numpy's stable
    order: ties, signed zeros (equal, so in index order), the least subnormal, the largest double and infinities;
    an empty array has an empty order."""
    x = np.array([0.5, -0.0, 0.0, np.inf, 5e-324, 0.5, 1.7976931348623157e308, 0.0, 2.0, -0.0, -np.inf, -3.0,
                  -5e-324, -3.0])
    assert vtree._xorder(x).tolist() == np.argsort(x, kind="stable").tolist()
    assert vtree._xorder(np.zeros(0)).size == 0
    rng = np.random.default_rng(4)
    for y in (rng.integers(0, 50, 5000) / 8.0, rng.random(5000) * 10.0 ** rng.integers(-300, 300, 5000)):
        assert vtree._xorder(y).tolist() == np.argsort(y, kind="stable").tolist()


@settings(max_examples=300, deadline=None)
@given(values=st.lists(st.one_of(st.sampled_from([0.0, -0.0, 0.25, 1.0, np.inf, -np.inf]),
                                 st.floats(allow_nan=False)), max_size=80))
def test_property_the_radix_order_is_the_stable_order(values):
    """Property: over any doubles but NaN, with repeats, the order is numpy's stable order."""
    x = np.asarray(values, dtype=float)
    assert vtree._xorder(x).tolist() == np.argsort(x, kind="stable").tolist()


# --- the estimate -------------------------------------------------------------------------------------------------

def _all_pairs(rcp, cut):
    """The unordered pairs whose reduced costs, in ascending order, keep the larger below the cut less the smaller."""
    r = np.sort(rcp, kind="mergesort")
    return sum(1 for p in range(r.size) for q in range(p + 1, r.size) if r[q] < cut - r[p])


@pytest.mark.parametrize("seed", range(6))
def test_drawing_every_pair_the_estimate_counts_the_flags(seed):
    """Unit: drawing as many pairs as there are in budget, the estimate draws each once: its disjoint pairs are the
    flags' pairs, its dominated pairs the flags', and its estimate of the pairs exact."""
    groups, lo, up, rcp = _random_pool(seed, 7, (2, 3), 40)
    cut = 1.0 + 1 / 16
    masks, low = _inputs(groups, 7)
    lo, up = np.asarray(lo, float), np.asarray(up, float)
    part = exchange.partners(masks, rcp, lo, up, low, 7, cut)
    every = _all_pairs(rcp, cut)
    est = exchange.estimate(masks, rcp, lo, up, low, 7, cut, every)
    assert est.drawn == every
    assert est.in_budget == part.pairs
    assert est.dominated == part.dominated
    assert est.pairs == pytest.approx(part.pairs)
    assert est.share == pytest.approx(part.dominated / max(part.pairs, 1))


def test_the_estimate_is_deterministic_and_bounded():
    """Unit: the same pool and cut give the same estimate; fewer draws draw fewer pairs, never more than asked."""
    groups, lo, up, rcp = _random_pool(5, 8, (2, 3), 70)
    masks, low = _inputs(groups, 8)
    lo, up = np.asarray(lo, float), np.asarray(up, float)
    a = exchange.estimate(masks, rcp, lo, up, low, 8, 1.5, 64)
    b = exchange.estimate(masks, rcp, lo, up, low, 8, 1.5, 64)
    assert a == b
    assert a.drawn == 64 and 0 <= a.dominated <= a.in_budget <= a.drawn
    assert 0.0 <= a.share <= 1.0


def test_an_empty_budget_estimates_nothing():
    """Edge: a cut that keeps no pair, and no draws: nothing drawn, a share of 0 and no pairs."""
    groups, lo, up, rcp = _random_pool(5, 8, (2,), 20)
    masks, low = _inputs(groups, 8)
    lo, up = np.asarray(lo, float), np.asarray(up, float)
    for cut, draws in ((0.0, 64), (4.0, 0)):
        est = exchange.estimate(masks, rcp, lo, up, low, 8, cut, draws)
        assert (est.drawn, est.in_budget, est.dominated, est.share, est.pairs) == (0, 0, 0, 0.0, 0.0)


# --- the tree -----------------------------------------------------------------------------------------------------

@pytest.fixture
def forced(monkeypatch):
    """The flags before the first placement: the estimate drawn at once, any share passing, no rent paid, and one
    level, over the whole cut."""
    monkeypatch.setattr(vtree, "EXCHANGE_PROBE", 0.0)
    monkeypatch.setattr(vtree, "EXCHANGE_SHARE", 0.0)
    monkeypatch.setattr(vtree, "EXCHANGE_RENT", 0.0)
    monkeypatch.setattr(vtree, "EXCHANGE_LEVELS", (1.0,))
    return monkeypatch


_TREE_ARGS = list(inspect.signature(getattr(vtree._tree, "py_func", vtree._tree)).parameters)


def _spy_tree(monkeypatch, swap=None):
    """Record the exchange state (``xio``) each tree of a search ends with; ``swap(args)`` replaces the arguments."""
    seen, real = [], vtree._tree
    at = _TREE_ARGS.index("xio")

    def spy(*args):
        if swap is not None:
            args = swap(args)
        out = real(*args)
        seen.append(args[at].copy())
        return out

    monkeypatch.setattr(vtree, "_tree", spy)
    return seen


def _run(groups, lo, n, best, **kw):
    pool = _pool([tuple(g) for g in groups], lo, lo, n)
    rc = kw.pop("rc", np.zeros(len(groups)))
    return vtree.search(pool, _held(n), np.arange(len(pool)), 1, best, 10**6, iterations=0, fix=False,
                        table_entries=0, budget=(rc, 0.0), **kw)


# Units 0-3: (0, 2) at 1 with (1, 3) at 5, (0, 1) at 2 with (2, 3) at 2 (the optimum, 4), (0, 3) at 4.5 with (1, 2)
# at 3. The two dearer splits of {0, 1, 2, 3} are dominated pairs, so below (0, 2) and below (0, 3) the child list is
# empty: four placements against five without the flags.
_FOUR = ([(0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)], [1.0, 5.0, 2.0, 2.0, 4.5, 3.0], 4)


def test_smoke_the_flags_prove_the_same_optimum_with_fewer_nodes(forced):
    """Smoke: on a 16-unit Q = 2 arm, from an incumbent 2% above the optimum, the tree with the flags proves the
    optimum the tree without them proves, from flags on some pairs, with no more nodes."""
    pool = columns.score_columns(np.arange(16), _panel(2, 16), 2)
    k = columns.min_groups(16, 2, 1)
    root = columns.root_lp(pool, k)
    off = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=(root.reduced_costs, root.bound))
    z = float(pool.cost[off.rows].sum())
    best = 1.02 * z
    keep = np.flatnonzero(root.reduced_costs <= best - root.bound)
    on = vtree.search(pool, root, keep, k, best, 10**7, budget=(root.reduced_costs, root.bound))
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    plain = vtree.search(pool, root, keep, k, best, 10**7, budget=(root.reduced_costs, root.bound))
    assert on.status == plain.status == "proved"
    assert float(pool.cost[on.rows].sum()) == pytest.approx(z, rel=1e-9)
    assert on.exchange > 0 and plain.exchange == 0
    assert on.nodes <= plain.nodes


def test_a_child_that_forms_a_dominated_pair_with_its_parent_is_not_placed(forced):
    """Unit: below an incumbent at 10, the flags leave (0, 2) and (0, 3) without a child: four placements against
    five, the optimum (0, 1), (2, 3) either way."""
    groups, lo, n = _FOUR
    on = _run(groups, lo, n, 10.0)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = _run(groups, lo, n, 10.0)
    assert on.status == off.status == "proved"
    assert sorted(on.rows.tolist()) == sorted(off.rows.tolist()) == [2, 3]
    assert (on.nodes, off.nodes) == (4, 5)
    assert (on.exchange, off.exchange) == (2, 0)


# Units 0-5. (0, 1) at 0.3 with (2, 3) at 1 is beaten by (0, 2) and (1, 3) at 0.5 each; (0, 1, 4, 5) at 0.35 with
# (2, 3) is the optimum, 1.35, and its pair is not flagged (no other split of the six units in two groups). The root
# tries (0, 1), then (0, 1, 4, 5): a mark (2, 3) kept from the first list would empty the second.
_MARKS = ([(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (0, 1, 4, 5)], [0.3, 1.0, 0.5, 0.5, 1.0, 0.35], 6)


def test_the_marks_of_one_list_do_not_reach_the_next(forced):
    """Unit: the second root candidate's list keeps (2, 3), flagged only with the first: the tree finds the optimum
    (0, 1, 4, 5), (2, 3) at 1.35, which a mark left set would hide behind (0, 2), (1, 3), (4, 5) at 2."""
    groups, lo, n = _MARKS
    res = _run(groups, lo, n, 10.0)
    assert res.status == "proved"
    assert sorted(res.rows.tolist()) == [1, 5]
    assert res.exchange == 1


@pytest.mark.parametrize("pairs", [16, 32])
def test_with_two_words_the_flags_drop_what_they_drop_with_one(forced, pairs):
    """Edge: the four-unit arm after 32 or 64 units covered by fixed pairs, one word of units and two: the fixed
    pairs are placed first, then the arm's four placements with the flags and five without."""
    groups, lo, n = _FOUR
    shift = 2 * pairs
    fixed = [(2 * i, 2 * i + 1) for i in range(pairs)]
    big = fixed + [tuple(u + shift for u in g) for g in groups]
    cost = [0.0] * pairs + lo
    on = _run(big, cost, n + shift, 10.0)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = _run(big, cost, n + shift, 10.0)
    assert on.status == off.status == "proved"
    assert (on.nodes, off.nodes) == (pairs + 4, pairs + 5)


def _spy_calls_of(monkeypatch, module, name):
    """Record every call of ``module.<name>`` made through the module and pass it through."""
    calls, real = [], getattr(module, name)

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(module, name, spy)
    return calls


def test_a_pool_without_a_dominated_pair_makes_no_flags(forced):
    """Edge: every union of two groups made in one way only: the estimate is drawn and finds nothing to flag, the
    flags are not made, and the tree is the tree without the gate."""
    groups = [(0, 1), (2, 3), (4, 5), (0, 2, 4), (1, 3, 5)]
    lo = [1.0, 1.0, 1.0, 2.0, 2.0]
    seen = _spy_tree(forced)
    on = _run(groups, lo, 6, 10.0)
    xio = seen[-1]
    assert xio[vtree.X_EST_AT] >= 0 and xio[vtree.X_EST_SHARE] == 0.0
    assert xio[vtree.X_BUY_AT] == -1 and xio[vtree.X_FLAGGED] == 0
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = _run(groups, lo, 6, 10.0)
    assert on.exchange == 0
    assert (on.nodes, on.work, on.rows.tolist()) == (off.nodes, off.work, off.rows.tolist())


def test_a_share_below_the_threshold_makes_no_flags(forced):
    """Unit: two of the three pairs are dominated; a threshold above two thirds leaves the tree without flags, one at
    or below it gives them."""
    groups, lo, n = _FOUR
    forced.setattr(vtree, "EXCHANGE_SHARE", 0.7)
    assert _run(groups, lo, n, 10.0).exchange == 0
    forced.setattr(vtree, "EXCHANGE_SHARE", 0.6)
    assert _run(groups, lo, n, 10.0).exchange == 2


def test_a_share_at_the_threshold_makes_the_flags(forced):
    """Unit: the threshold holds its own value: two dominated pairs of the three drawn, at a threshold of two
    thirds."""
    groups, lo, n = _FOUR
    forced.setattr(vtree, "EXCHANGE_SHARE", 2 / 3)
    assert _run(groups, lo, n, 10.0).exchange == 2


def test_more_pairs_than_the_cap_make_no_flags(forced):
    """Unit: three in-budget pairs estimated, a cap of two: the estimate is drawn and passes its share, and the flags
    are not made; a cap of three makes them."""
    groups, lo, n = _FOUR
    seen = _spy_tree(forced)
    forced.setattr(vtree, "EXCHANGE_PAIRS_MAX", 2.0)
    assert _run(groups, lo, n, 10.0).exchange == 0
    assert seen[-1][vtree.X_EST_PAIRS] == 3.0 and seen[-1][vtree.X_BUY_AT] == -1
    forced.setattr(vtree, "EXCHANGE_PAIRS_MAX", 3.0)
    assert _run(groups, lo, n, 10.0).exchange == 2


@settings(max_examples=200, deadline=None)
@given(best=st.one_of(st.just(np.inf), st.floats(-1e15, 1e15, allow_nan=False)),
       base=st.one_of(st.just(-np.inf), st.floats(-1e15, 1e15, allow_nan=False)),
       rel=st.sampled_from([0.0, 1e-9, 0.01]), ab=st.sampled_from([0.0, 1e-6, 3.0]))
def test_property_the_cut_holds_every_pair_a_path_can_hold(best, base, rel, ab):
    """Property: the cut is at or above the exact difference of the gap target and the budget's base, so no pair
    the budget lets onto a path is left out of the flags; +inf when the difference is."""
    cut = vtree._exchange_cut(best, rel, ab, base)
    tgt = float(cover.gap_target(best, rel, ab))
    if tgt == np.inf or base == -np.inf:
        assert cut == np.inf
    else:
        assert Fraction(cut) >= Fraction(tgt) - Fraction(base)


def test_a_target_of_minus_infinity_cuts_every_pair():
    """Edge: no pair is below a cut of -inf, so a target no design can reach makes no flags."""
    assert vtree._exchange_cut(-np.inf, 0.0, 0.0, 0.0) == -np.inf


@pytest.mark.parametrize("x,want", [(-1.0, 0), (0.0, 0), (0.25, 1), (3.0, 3), (3.5, 4), (2.0 ** 62, 2 ** 62),
                                    (1e19, np.iinfo(np.int64).max), (np.inf, np.iinfo(np.int64).max),
                                    (np.nan, np.iinfo(np.int64).max)])
def test_a_rent_in_work_rounds_up_and_saturates(x, want):
    """Unit: the work at which the gate steps is the least count at or above its rent, 0 below 0 and the largest
    count past it (none for NaN)."""
    assert vtree._xwork(x) == want


def test_the_lowest_units_skip_the_padding_and_need_no_order():
    """Unit: members in any order, padded with -1; a row of padding alone has none."""
    mem = np.array([[3, 1, -1], [-1, 4, 2], [-1, -1, -1], [0, 5, 6]])
    assert exchange.lowest_units(mem).tolist() == [1, 2, -1, 0]
    assert exchange.lowest_units(np.zeros((0, 2), dtype=np.int64)).size == 0


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


_ARMS = {}


def _arm(seed, n, Q, min_pairs=1):
    if (seed, n, Q, min_pairs) not in _ARMS:
        pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
        k = columns.min_groups(n, Q, min_pairs)
        _ARMS[(seed, n, Q, min_pairs)] = (pool, columns.root_lp(pool, k), k)
    return _ARMS[(seed, n, Q, min_pairs)]


def _estimate_of(pool, root, keep, best, samples=None, level=1.0):
    """The estimate the tree draws over the pool rows ``keep`` below the incumbent ``best``, at the fraction
    ``level`` of the cut."""
    n = pool.unit_indices.size
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    rcp = np.maximum(np.asarray(root.reduced_costs, dtype=float)[keep], 0.0)
    cut = level * vtree._exchange_cut(best, 0.0, 0.0, root.bound)
    return exchange.estimate(vtree._group_masks(mem, vtree._words(n)), rcp, pool.cost_lo[keep], pool.cost_up[keep],
                             exchange.lowest_units(mem), n, cut,
                             vtree.EXCHANGE_SAMPLES if samples is None else samples)


def _partners_of(pool, root, keep, best, level=1.0):
    """The flags over the pool rows ``keep`` below the incumbent ``best``, at the fraction ``level`` of the cut."""
    n = pool.unit_indices.size
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    rcp = np.maximum(np.asarray(root.reduced_costs, dtype=float)[keep], 0.0)
    cut = level * vtree._exchange_cut(best, 0.0, 0.0, root.bound)
    return exchange.partners(vtree._group_masks(mem, vtree._words(n)), rcp, pool.cost_lo[keep], pool.cost_up[keep],
                             exchange.lowest_units(mem), n, cut)


def _due(xio):
    """The work at which each level of the flags was due, as the estimate set it."""
    L = (xio.size - vtree.XIO_SIZE) // 2
    return xio[vtree.XIO_SIZE + L:].tolist()


def test_the_estimate_waits_for_its_probe(monkeypatch):
    """Unit: with a probe past the tree's work, no estimate is drawn and no flags made: the tree without the gate,
    node for node. A probe of 0 draws it before the first placement."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    monkeypatch.setattr(vtree, "EXCHANGE_SHARE", 0.0)
    monkeypatch.setattr(vtree, "EXCHANGE_RENT", 0.0)
    monkeypatch.setattr(vtree, "EXCHANGE_PROBE", 1e12)
    seen = _spy_tree(monkeypatch)
    on = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert seen[-1][vtree.X_EST_AT] == -1 and np.isnan(seen[-1][vtree.X_EST_SHARE]) and on.exchange == 0
    monkeypatch.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert (on.status, on.nodes, on.work, on.rows.tolist()) == (off.status, off.nodes, off.work, off.rows.tolist())
    monkeypatch.setattr(vtree, "EXCHANGE_SAMPLES", 1024)
    monkeypatch.setattr(vtree, "EXCHANGE_PROBE", 0.0)
    vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert seen[-1][vtree.X_EST_AT] >= 0 and seen[-1][vtree.X_BUY_NODES] == 0


def test_a_tree_that_ends_within_its_rent_makes_no_flags(forced):
    """Unit: with a rent far above the tree's work, the estimate passes and the tree ends before the flags would be
    made: no flags, and the nodes, work and design of the tree without the gate."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    forced.setattr(vtree, "EXCHANGE_RENT", 1e12)
    seen = _spy_tree(forced)
    on = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=budget)
    assert seen[-1][vtree.X_EST_AT] >= 0 and seen[-1][vtree.X_EST_SHARE] > 0 and seen[-1][vtree.X_BUY_AT] == -1
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=budget)
    assert on.exchange == 0
    assert (on.status, on.nodes, on.work, on.rows.tolist()) == (off.status, off.nodes, off.work, off.rows.tolist())


def test_flags_made_before_the_first_placement_are_flags_given_from_the_start(forced):
    """Unit: a probe and a rent of 0 make the flags before the tree places a node, at the incumbent it starts from:
    the same tree, node for node and visit for visit, as the tree without the gate handed the same flags."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    best = 1.05 * vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget).upper
    seen = _spy_tree(forced)
    on = vtree.search(pool, root, keep, k, best, 10**9, budget=budget)
    part = _partners_of(pool, root, keep, best)
    assert seen[-1][vtree.X_BUY_NODES] == 0 and seen[-1][vtree.X_FLAGGED] == part.dominated > 0
    at = [_TREE_ARGS.index(name) for name in ("xio", "xptr", "xidx")]

    def given(args):
        args = list(args)
        for i, v in zip(at, vtree._exchange_off()[:1] + (part.ptr, part.idx)):
            args[i] = v
        return tuple(args)

    _spy_tree(forced, given)                   # wraps the first spy: the tree it runs is handed the flags
    ref = vtree.search(pool, root, keep, k, best, 10**9, budget=budget)
    assert seen[-1][vtree.X_DRAWS] == 0 and seen[-1][vtree.X_EST_AT] == -1
    assert (on.status, on.nodes, on.work, on.upper, on.rows.tolist()) == (ref.status, ref.nodes, ref.work, ref.upper,
                                                                           ref.rows.tolist())


def test_the_flags_are_made_where_a_work_limit_would_stop_the_tree(forced):
    """Unit: with the estimate drawn at once and a rent a fifth of the tree's work, the flags are made at the node
    where a work limit of the rent stops the tree without them, at that tree's incumbent; the estimate is the one
    drawn at the start; and the search proves the same optimum."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    whole = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 10**6)
    est = _estimate_of(pool, root, keep, np.inf)
    forced.setattr(vtree, "EXCHANGE_RENT", whole.work / 5 / est.pairs)
    seen = _spy_tree(forced)
    on = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    xio = seen[-1]
    assert (xio[vtree.X_EST_SHARE], xio[vtree.X_EST_PAIRS]) == (est.share, est.pairs)
    limit = max(int(xio[vtree.X_EST_AT]), int(vtree._xwork(vtree.EXCHANGE_RENT * est.pairs)))
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    cut = vtree.search(pool, root, keep, k, np.inf, 10**9, work_limit=limit, budget=budget)
    assert cut.status == "node_limit"
    assert (xio[vtree.X_BUY_AT], xio[vtree.X_BUY_NODES]) == (cut.work, cut.nodes)
    assert xio[vtree.X_FLAGGED] == _partners_of(pool, root, keep, cut.upper).dominated > 0
    assert on.exchange == xio[vtree.X_FLAGGED]
    assert on.status == whole.status == "proved"
    assert float(pool.cost[on.rows].sum()) == pytest.approx(float(pool.cost[whole.rows].sum()), rel=1e-12)


def test_a_level_makes_the_flags_within_its_fraction_of_the_cut(forced):
    """Unit: one level at half the cut, made before the first placement: the pairs flagged over the pairs within half
    the cut, and the tree the tree handed those flags from the start."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    best = 1.05 * vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget).upper
    forced.setattr(vtree, "EXCHANGE_LEVELS", (0.5,))
    seen = _spy_tree(forced)
    on = vtree.search(pool, root, keep, k, best, 10**9, budget=budget)
    half, whole = _partners_of(pool, root, keep, best, 0.5), _partners_of(pool, root, keep, best)
    assert 0 < half.pairs < whole.pairs
    assert seen[-1][vtree.X_FLAGGED] == half.dominated and seen[-1][vtree.X_LEVELS] == 1
    at = [_TREE_ARGS.index(name) for name in ("xio", "xptr", "xidx")]

    def given(args):
        args = list(args)
        for i, v in zip(at, vtree._exchange_off()[:1] + (half.ptr, half.idx)):
            args[i] = v
        return tuple(args)

    _spy_tree(forced, given)
    ref = vtree.search(pool, root, keep, k, best, 10**9, budget=budget)
    assert (on.status, on.nodes, on.work, on.upper) == (ref.status, ref.nodes, ref.work, ref.upper)


def test_levels_due_together_make_only_the_highest(forced):
    """Unit: with no rent, every level is due before the first placement, and only the top one is made: the levels
    made count all of them, and the pairs flagged are the top level's."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    best = 1.05 * vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget).upper
    forced.setattr(vtree, "EXCHANGE_LEVELS", (0.25, 0.5, 0.75))
    seen = _spy_tree(forced)
    vtree.search(pool, root, keep, k, best, 10**9, budget=budget)
    assert seen[-1][vtree.X_LEVELS] == 3 and _due(seen[-1]) == [seen[-1][vtree.X_EST_AT]] * 3
    assert seen[-1][vtree.X_BUY_NODES] == 0
    assert seen[-1][vtree.X_FLAGGED] == _partners_of(pool, root, keep, best, 0.75).dominated


def test_each_level_is_made_when_its_rent_is_due(forced):
    """Unit: two levels, at half and three quarters of the cut, from an incumbent no design beats (so the cut never
    moves), with a rent that makes the first a quarter of the way into the tree, after the estimate; the second holds
    more than twice the pairs, so it is due after the work doubles: the first is made where a work limit of its rent
    stops the tree without the flags; the second later, at its own rent or after it; the pairs flagged at the end are
    the second level's."""
    pool, root, k = _arm(3, 18, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    z_up = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget).upper
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    whole = vtree.search(pool, root, keep, k, z_up, 10**9, budget=budget)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 10**6)
    forced.setattr(vtree, "EXCHANGE_LEVELS", (0.5, 0.75))
    est = _estimate_of(pool, root, keep, z_up, level=0.75)
    half = _estimate_of(pool, root, keep, z_up, level=0.5)
    forced.setattr(vtree, "EXCHANGE_RENT", whole.work / 4 / (half.drawn * est.in_budget / est.drawn))
    seen = _spy_tree(forced)
    on = vtree.search(pool, root, keep, k, z_up, 10**9, budget=budget)
    xio = seen[-1]
    first, second = _due(xio)
    assert xio[vtree.X_EST_AT] < first and 2 * first <= second < whole.work
    assert xio[vtree.X_LEVELS] == 2 and xio[vtree.X_BUY_AT] >= second
    assert xio[vtree.X_FLAGGED] == _partners_of(pool, root, keep, z_up, 0.75).dominated
    assert on.status == whole.status == "proved" and on.exchange == xio[vtree.X_FLAGGED]
    stop = vtree.search(pool, root, keep, k, z_up, 10**9, work_limit=int(second) - 1, budget=budget)
    assert seen[-1][vtree.X_LEVELS] == 1
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    plain = vtree.search(pool, root, keep, k, z_up, 10**9, work_limit=int(first), budget=budget)
    assert (seen[-2][vtree.X_BUY_AT], seen[-2][vtree.X_BUY_NODES]) == (plain.work, plain.nodes)
    assert seen[-2][vtree.X_FLAGGED] == _partners_of(pool, root, keep, z_up, 0.5).dominated
    assert stop.status == "node_limit"


def _stack(chosen, opens, cands, cpos, C):
    """A tree's stack as :func:`.vtree._xretro` reads it: the open lists and candidate lists of depths 0 to d, the
    candidates taken at each, and the groups placed (``chosen[e - 1]`` above depth e), packed into the tree's arrays,
    with marks for ``C`` groups."""
    D = len(opens)
    off, nopen, coff, ncand, cp = (np.zeros(D + 1, np.int64) for _ in range(5))
    buf, cbuf = [], []
    for e in range(D):
        off[e], nopen[e] = len(buf), len(opens[e])
        coff[e], ncand[e], cp[e] = len(cbuf), len(cands[e]), cpos[e]
        buf += list(opens[e])
        cbuf += list(cands[e])
    chosen = np.array(list(chosen) + [0], np.int64)
    return (chosen, np.array(buf + [0], np.int64), off, nopen, np.array(cbuf + [0], np.int64), coff, cp, ncand,
            np.zeros(C, np.uint8))


def _retro_by_hand(d, chosen, opens, cands, cpos, partners):
    """The stack filter written out: from depth 1 down, a group placed that is a partner of a group above ends the
    path there; otherwise its partners join the marks, and depth e's open list and the candidates not yet taken lose
    the marked groups. Returns (the depth to go on from, the entries read, the lists)."""
    marked, seen, top = set(), 0, d
    opens, cands = [list(o) for o in opens], [list(c) for c in cands]
    for e in range(1, d + 1):
        if chosen[e - 1] in marked:
            top = e - 1
            break
        marked |= partners[chosen[e - 1]]
        seen += len(opens[e]) + len(cands[e]) - cpos[e]
        opens[e] = [j for j in opens[e] if j not in marked]
        cands[e] = cands[e][:cpos[e]] + [j for j in cands[e][cpos[e]:] if j not in marked]
    return top, seen, opens, cands


def _retro(d, chosen, opens, cands, cpos, pairs, C):
    """:func:`.vtree._xretro` on a stack built by :func:`_stack` with the flagged ``pairs``: (the depth to go on
    from, the entries read, the lists, the marks left)."""
    di = np.array([a for a, _ in pairs], np.int32)
    dj = np.array([b for _, b in pairs], np.int32)
    ptr, idx = vtree._xlists(C, di, dj)
    ch, buf, off, nopen, cbuf, coff, cp, ncand, xmk = _stack(chosen, opens, cands, cpos, C)
    top, seen = vtree._xretro(d, ch, buf, off, nopen, cbuf, coff, cp, ncand, ptr, idx, xmk)
    lists = ([buf[off[e]:off[e] + nopen[e]].tolist() for e in range(len(opens))],
             [cbuf[coff[e]:coff[e] + ncand[e]].tolist() for e in range(len(opens))])
    return int(top), int(seen), lists, xmk


def test_the_stack_filter_drops_partners_ends_a_stained_path_and_clears_its_marks():
    """Unit: groups 0 to 7, flagged pairs (0, 5), (1, 6) and (2, 3); placed 0, then 1, then 2: depth 1 loses 5,
    depth 2 loses 5 and 6, and 2 is no partner of 0 or 1, so depth 3 loses 5, 6 and 3; the candidates already taken
    stay, and 6, a candidate at depth 1, stays there, since 1 is placed below it; the entries read are counted; and
    the marks are all clear on return. With 6 placed second, a partner of nothing above, and 1 third, a partner of
    6, the path ends above depth 3, and depth 3's lists stay as they were."""
    opens = [list(range(8)), [1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7]]
    cands = [[0], [5, 1, 2, 6], [6, 2, 5], [3, 7, 5]]
    cpos = [1, 1, 0, 0]
    pairs = [(0, 5), (1, 6), (2, 3)]
    top, seen, (o, c), xmk = _retro(3, [0, 1, 2], opens, cands, cpos, pairs, 8)
    assert top == 3 and seen == (7 + 3) + (6 + 3) + (5 + 3)
    assert o[1:] == [[1, 2, 3, 4, 6, 7], [2, 3, 4, 7], [4, 7]] and o[0] == opens[0]
    assert c[1:] == [[5, 1, 2, 6], [2], [7]] and not xmk.any()
    top, seen, (o, c), xmk = _retro(3, [0, 6, 1], opens, cands, cpos, pairs, 8)
    assert top == 2 and o[3] == opens[3] and c[3] == cands[3] and not xmk.any()


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10**6), C=st.integers(2, 40), d=st.integers(1, 7), density=st.floats(0.0, 0.6))
def test_property_the_stack_filter_is_the_filter_written_out(seed, C, d, density):
    """Property: over random flagged pairs among ``C`` groups and random stacks of depth ``d`` (lists in any order,
    candidates taken part way), the stack filter returns what the filter written out returns, the depth to go on
    from, the entries read and every list, and leaves the marks all clear."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a in range(C) for b in range(a + 1, C) if rng.random() < density]
    partners = {g: set() for g in range(C)}
    for a, b in pairs:
        partners[a].add(b)
        partners[b].add(a)
    chosen = [int(g) for g in rng.integers(0, C, size=d)]
    opens = [rng.permutation(C)[:rng.integers(0, C + 1)].tolist() for _ in range(d + 1)]
    cands = [o[:rng.integers(0, len(o) + 1)] for o in opens]
    cpos = [int(rng.integers(0, len(c) + 1)) for c in cands]
    top, seen, lists, xmk = _retro(d, chosen, opens, cands, cpos, pairs, C)
    want_top, want_seen, want_o, want_c = _retro_by_hand(d, chosen, opens, cands, cpos, partners)
    assert (top, seen) == (want_top, want_seen)
    assert lists == (want_o, want_c)
    assert not xmk.any(), "the filter clears every mark it set"


def _spy_frontiers(monkeypatch):
    """Record the frontier each tree of a search ends with, as (path, candidates left) entries deepest first, with
    its exchange state (``xio``)."""
    seen, real = [], vtree._tree
    at = _TREE_ARGS.index("xio")

    def spy(*args):
        out = real(*args)
        fdep, fpath, foff, fcand = out[7:]
        seen.append(([(fpath[q, :fdep[q]].tolist(), fcand[foff[q]:foff[q + 1]].tolist()) for q in range(fdep.size)],
                     args[at].copy()))
        return out

    monkeypatch.setattr(vtree, "_tree", spy)
    return seen


def _stained(path, flagged):
    """Whether a path holds a flagged pair."""
    return any(frozenset(p) in flagged for p in itertools.combinations(path, 2))


def _clean(frontier, flagged):
    """A frontier as a tree that holds the flags leaves it: no entry below a path that holds a flagged pair, and no
    candidate that forms one with a group of its path; an entry left without candidates is dropped."""
    out = []
    for path, left in frontier:
        if not _stained(path, flagged):
            keep = [c for c in left if not any(frozenset((a, c)) in flagged for a in path)]
            if keep:
                out.append((path, keep))
    return out


def _in_run_buy(mp, pool, root, keep, k, part, **kw):
    """Flags made part way into the tree, one level over the whole cut, with the rent a fraction ``part`` of the
    work of the tree without them: the work at which they are made (None when the tree ends first), the frontier of
    the tree without the flags stopped by that work, which is the stack the flags find, and the flags made there.
    ``mp`` holds the gate's settings (the estimate drawn at once, any share passing)."""
    mp.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    whole = vtree.search(pool, root, keep, k, np.inf, 10**9, **kw)
    mp.setattr(vtree, "EXCHANGE_SAMPLES", 10**6)
    est = _estimate_of(pool, root, keep, np.inf)
    if est.dominated == 0:
        return None, None, None
    mp.setattr(vtree, "EXCHANGE_RENT", part * whole.work / est.pairs)
    seen = _spy_frontiers(mp)
    vtree.search(pool, root, keep, k, np.inf, 10**9, **kw)
    at = int(seen[-1][1][vtree.X_BUY_AT])
    if at < 0:
        return None, None, None
    mp.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    plain = vtree.search(pool, root, keep, k, np.inf, 10**9, work_limit=int(_due(seen[-1][1])[0]), **kw)
    assert plain.status == "node_limit" and plain.work == at
    mp.setattr(vtree, "EXCHANGE_SAMPLES", 10**6)
    return at, seen[-1][0], _flagged(_partners_of(pool, root, keep, plain.upper))


def test_flags_made_part_way_reach_the_lists_already_on_the_stack(forced):
    """Unit: on an 18-unit arm, flags made two fifths into the tree, where its stack holds candidates that form a
    flagged pair with a group of their path, and a path that holds one: the tree that stops at the first limit past
    the flags leaves the stack without them (the entries below that path dropped, the candidates dropped, the rest
    as they were); at later limits no frontier holds either; and the search proves the optimum."""
    pool, root, k = _arm(5, 18, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    at, stack, flagged = _in_run_buy(forced, pool, root, keep, k, 0.4, budget=budget)
    assert any(_stained(path, flagged) for path, _ in stack)
    assert _clean(stack, flagged) != stack and _clean(stack, flagged)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    whole = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 10**6)
    on = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert on.status == whole.status == "proved" and on.work < whole.work
    assert float(pool.cost[on.rows].sum()) == pytest.approx(float(pool.cost[whole.rows].sum()), rel=1e-12)
    seen = _spy_frontiers(forced)
    for extra in (1, 1000, (on.work - at) // 2):
        res = vtree.search(pool, root, keep, k, np.inf, 10**9, work_limit=at + extra, budget=budget)
        frontier, xio = seen[-1]
        assert res.status == "node_limit" and xio[vtree.X_BUY_AT] == at
        assert frontier == (_clean(stack, flagged) if extra == 1 else _clean(frontier, flagged))


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 16), Q=st.integers(2, 3), part=st.sampled_from([0.1, 0.25, 0.5]),
       extra=st.sampled_from([1, 100, 10**4]), fix=st.booleans(), table=st.sampled_from([0, None]))
def test_property_once_the_flags_are_made_no_list_holds_a_partner_of_its_path(seed, n, Q, part, extra, fix, table):
    """Property: flags made part way into a random-walk arm's tree, at fractions of its work, with fixing and the
    covered-set table on and off: at any limit past them the frontier holds no path with a flagged pair and no
    candidate that forms one with a group of its path, the first limit past them leaves the stack the flags found
    less exactly those, and the tree proves the optimum the tree without the flags proves."""
    pool, root, k = _arm(seed, n, Q)
    kw = dict(fix=fix, table_entries=table, budget=(root.reduced_costs, root.bound))
    keep = np.arange(len(pool))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vtree, "EXCHANGE_PROBE", 0.0)
        mp.setattr(vtree, "EXCHANGE_SHARE", 0.0)
        mp.setattr(vtree, "EXCHANGE_LEVELS", (1.0,))
        at, stack, flagged = _in_run_buy(mp, pool, root, keep, k, part, **kw)
        if at is None:
            return                             # no pair dominated, or the tree ends before the flags are made
        seen = _spy_frontiers(mp)
        cut = vtree.search(pool, root, keep, k, np.inf, 10**9, work_limit=at + extra, **kw)
        on = vtree.search(pool, root, keep, k, np.inf, 10**9, **kw)
        mp.setattr(vtree, "EXCHANGE_SAMPLES", 0)
        off = vtree.search(pool, root, keep, k, np.inf, 10**9, **kw)
    frontier = seen[0][0]
    assert frontier == _clean(frontier, flagged)
    if extra == 1 and stack and stack[0][0]:   # a stack below the root: the filter reads it, and that work stops
        assert frontier == _clean(stack, flagged)
    assert on.status == off.status == "proved"
    assert float(pool.cost[on.rows].sum()) == pytest.approx(float(pool.cost[off.rows].sum()), rel=1e-12)


def test_a_level_the_next_replaces_before_the_work_doubles_is_skipped(forced):
    """Unit: levels at three quarters of the cut and the whole of it, from an incumbent no design beats, with a rent
    that makes the first due half way into the tree: the whole cut holds fewer than twice the pairs, so the
    second level is due before the work doubles and the first is not made. Its due is the second's; no flags are made
    before it; and the flags are made once, there, over the whole cut, where a work limit of that due stops the tree
    without them."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    z_up = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget).upper
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    whole = vtree.search(pool, root, keep, k, z_up, 10**9, budget=budget)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 10**6)
    forced.setattr(vtree, "EXCHANGE_LEVELS", (0.75, 1.0))
    top, low = _estimate_of(pool, root, keep, z_up), _estimate_of(pool, root, keep, z_up, level=0.75)
    lower = low.drawn * top.in_budget / top.drawn          # the first level's pairs as the gate estimates them
    assert lower < top.pairs < 2 * lower
    forced.setattr(vtree, "EXCHANGE_RENT", whole.work / 2 / lower)
    seen = _spy_tree(forced)
    on = vtree.search(pool, root, keep, k, z_up, 10**9, budget=budget)
    xio = seen[-1]
    first, second = _due(xio)
    assert first == second > xio[vtree.X_EST_AT]
    assert xio[vtree.X_LEVELS] == 2 and xio[vtree.X_FLAGGED] == _partners_of(pool, root, keep, z_up).dominated
    assert on.status == whole.status == "proved" and on.exchange == xio[vtree.X_FLAGGED]
    vtree.search(pool, root, keep, k, z_up, 10**9, work_limit=int(second) - 1, budget=budget)
    assert seen[-1][vtree.X_LEVELS] == 0 and seen[-1][vtree.X_BUY_AT] == -1
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    plain = vtree.search(pool, root, keep, k, z_up, 10**9, work_limit=int(second), budget=budget)
    assert (xio[vtree.X_BUY_AT], xio[vtree.X_BUY_NODES]) == (plain.work, plain.nodes)


@pytest.mark.parametrize("due,want", [([10, 15, 40], [15, 15, 40]), ([10, 19, 30], [10, 30, 30]),
                                      ([10, 20], [10, 20]), ([10, 19], [19, 19]), ([0, 0], [0, 0]),
                                      ([3, 4, 5, 7], [3, 7, 7, 7]), ([5], [5]),
                                      ([5, vtree._WORK_NONE], [5, vtree._WORK_NONE]),
                                      ([vtree._WORK_NONE - 1, vtree._WORK_NONE], [vtree._WORK_NONE] * 2)])
def test_a_level_takes_the_next_due_when_that_comes_before_its_own_doubles(due, want):
    """Unit: from the top down, a level whose next kept level is due below twice its own due takes that due, so the
    two are made together, as the higher; at exactly twice, or at a due no work reaches, it keeps its own."""
    xrb = np.array(due, dtype=np.int64)
    vtree._xskip(xrb)
    assert xrb.tolist() == want


@settings(max_examples=300, deadline=None)
@given(due=st.lists(st.one_of(st.integers(0, 10**6), st.just(int(vtree._WORK_NONE))), min_size=1, max_size=6))
def test_property_each_level_kept_serves_until_the_work_doubles(due):
    """Property: over non-decreasing dues, the result is non-decreasing, the top level keeps its due, every level
    takes its own due or a later one's, a level that keeps its own has the next due at twice its own or later, and a
    level that takes another's takes the next level's, due below twice its own."""
    due = sorted(due)
    xrb = np.array(due, dtype=np.int64)
    vtree._xskip(xrb)
    out = xrb.tolist()
    assert out == sorted(out) and out[-1] == due[-1] and all(o in due[i:] for i, o in enumerate(out))
    for i in range(len(due) - 1):
        if out[i] == due[i] and out[i] != out[i + 1]:
            assert out[i + 1] >= 2 * due[i]
        else:
            assert out[i] == out[i + 1] < 2 * due[i] or out[i] == out[i + 1] == due[i]


@pytest.mark.parametrize("values,pairs", [([0.0, 1.0, 2.0, 3.0], 4.0), ([0.0, 0.0, 0.0], 0.5),
                                          ([1.0, 1.0, 1.0, 1.0], 2.0)])
def test_the_pairs_within_a_cut_are_counted_from_the_sorted_values(values, pairs):
    """Unit: the pairs p < q with r[q] below the cut less r[p], from ascending values: (0, 1), (0, 2), (0, 3), (1, 2)
    under a cut of 4; none under a cut at or below a pair's sum."""
    r = np.array(values)
    brute = sum(1 for p in range(r.size) for q in range(p + 1, r.size) if r[q] < pairs - r[p])
    assert vtree._xwithin(r, pairs) == brute


@settings(max_examples=200, deadline=None)
@given(values=st.lists(st.integers(0, 12).map(lambda x: x / 4), max_size=30),
       cut=st.integers(-4, 30).map(lambda x: x / 4))
def test_property_the_pairs_within_a_cut_are_the_brute_forces(values, cut):
    """Property: over ascending values in quarters with ties, and cuts below, at and above their sums, the count is
    the brute force's."""
    r = np.sort(np.array(values, dtype=float))
    brute = sum(1 for p in range(r.size) for q in range(p + 1, r.size) if r[q] < cut - r[p])
    assert vtree._xwithin(r, cut) == brute


def test_on_threads_the_flags_give_the_serial_answer(forced):
    """Edge: in rounds of two tasks of at most five nodes, on one thread and on two, the tree with the flags proves
    the serial optimum, the same rounds on both, with the estimate and the flags made once a search."""
    forced.setattr(vtree, "ROUND_TASKS", 2)
    forced.setattr(vtree, "ROUND_CAP", 5)
    pool, root, k = _arm(5, 20, 2)
    budget = (root.reduced_costs, root.bound)
    serial = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=budget)
    made, drawn = _spy_calls_of(forced, vtree, "_xmake"), _spy_calls_of(forced, vtree, "_xplan")
    one = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, threads=1, budget=budget)
    assert (len(made), len(drawn)) == (1, 1), "the flags are made once, not every round"
    two = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, threads=2, budget=budget)
    assert (len(made), len(drawn)) == (2, 2)
    assert one.status == two.status == serial.status == "proved"
    assert (one.nodes, one.work, one.rows.tolist(), one.exchange) == (two.nodes, two.work, two.rows.tolist(),
                                                                      two.exchange)
    assert two.exchange > 0
    assert float(pool.cost[two.rows].sum()) == pytest.approx(float(pool.cost[serial.rows].sum()), rel=1e-12)


def test_on_threads_a_rent_of_zero_makes_the_flags_before_the_first_round(forced):
    """Unit: in rounds, a probe and a rent of 0 make the flags before the first round runs: the four-unit arm,
    searched whole in that round, places the four nodes of the serial tree with the flags, not the five without."""
    forced.setattr(vtree, "ROUND_TASKS", 2)
    forced.setattr(vtree, "ROUND_CAP", 5)
    groups, lo, n = _FOUR
    res = _run(groups, lo, n, 10.0, threads=2)
    assert res.status == "proved" and (res.nodes, res.exchange) == (4, 2)


def test_on_threads_levels_due_together_make_only_the_highest_before_the_first_round(forced):
    """Unit: in rounds, with no rent, the three levels are due before the first round, and one call makes the top
    level alone: the levels made count all three, the pairs it flags are the top level's, and the first round's
    tasks search with them."""
    forced.setattr(vtree, "ROUND_TASKS", 2)
    forced.setattr(vtree, "ROUND_CAP", 5)
    forced.setattr(vtree, "EXCHANGE_LEVELS", (0.25, 0.5, 0.75))
    pool, root, k = _arm(5, 20, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    made, real = [], vtree._xmake

    def spy(*args):
        made.append(real(*args))
        return made[-1]

    forced.setattr(vtree, "_xmake", spy)
    handed = _spy_calls_of(forced, vtree, "_tree")
    res = vtree.search(pool, root, keep, k, np.inf, 10**9, threads=2, budget=budget)
    top = _partners_of(pool, root, keep, np.inf, 0.75)
    assert len(made) == 1 and made[0][0] == 3 and made[0][2].size == 2 * top.dominated > 0
    assert handed[0][_TREE_ARGS.index("xidx")].size == 2 * top.dominated
    assert res.status == "proved" and res.exchange == top.dominated


def test_on_threads_the_estimate_waits_for_its_probe_and_the_flags_for_their_rent(forced):
    """Unit: in rounds, a probe past the rounds' work draws no estimate; a rent past it makes no flags after an
    estimate that passed; and the rounds are then the rounds without the gate."""
    forced.setattr(vtree, "ROUND_TASKS", 2)
    forced.setattr(vtree, "ROUND_CAP", 5)
    pool, root, k = _arm(5, 20, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = vtree.search(pool, root, keep, k, np.inf, 10**9, threads=2, budget=budget)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 1024)
    made, drawn = _spy_calls_of(forced, vtree, "_xmake"), _spy_calls_of(forced, vtree, "_xplan")
    for name, value, calls in (("EXCHANGE_PROBE", 1e12, (0, 0)), ("EXCHANGE_RENT", 1e12, (0, 1))):
        forced.setattr(vtree, "EXCHANGE_PROBE", 0.0)
        forced.setattr(vtree, "EXCHANGE_RENT", 0.0)
        forced.setattr(vtree, name, value)
        made.clear()
        drawn.clear()
        on = vtree.search(pool, root, keep, k, np.inf, 10**9, threads=2, budget=budget)
        assert (len(made), len(drawn)) == calls and on.exchange == 0
        assert (on.status, on.nodes, on.work, on.rows.tolist()) == (off.status, off.nodes, off.work,
                                                                    off.rows.tolist())


def test_more_than_64_units_the_flags_prove_the_same_optimum(forced):
    """Edge: on a 70-unit pairs arm, whose unit sets take two words, the flags change no answer."""
    pool, root, k = _arm(13, 70, 1)
    budget = (root.reduced_costs, root.bound)
    on = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8, budget=budget)
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8, budget=budget)
    assert on.status == off.status == "proved"
    assert float(pool.cost[on.rows].sum()) == pytest.approx(float(pool.cost[off.rows].sum()), rel=1e-12)


def test_without_a_budget_there_are_no_flags(forced):
    """Edge: the flags are drawn from the pairs a path budget lets through, so a search without a budget draws no
    estimate and makes no flags, on one thread or in rounds."""
    pool, root, k = _arm(2, 12, 2)
    seen = _spy_tree(forced)
    for threads in (None, 2):
        res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8, threads=threads)
        assert res.status == "proved" and res.exchange == 0
    assert all(x[vtree.X_DRAWS] == 0 and x[vtree.X_EST_AT] == -1 for x in seen)


def test_the_gate_s_inputs_are_registered_for_the_tree_s_run_alone(forced):
    """Unit: a serial search registers the gate's inputs under the token it hands the tree, for the tree's run only:
    the tree runs with one entry under its token, holding the search's exchange state, and the entry is gone when the
    search returns; the flags the gate makes from it are the flags the search reports."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    held, real = [], vtree._tree
    at_gate, at_xio = _TREE_ARGS.index("gate"), _TREE_ARGS.index("xio")

    def spy(*args):
        held.append((args[at_gate], args[at_xio], dict(vtree._GATES)))
        return real(*args)

    forced.setattr(vtree, "_tree", spy)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=budget)
    (token, xio, gates), = held
    assert token >= 0 and list(gates) == [token] and gates[token].xio is xio
    assert token not in vtree._GATES
    assert res.status == "proved" and res.exchange == xio[vtree.X_FLAGGED] > 0


def test_a_tree_without_a_gate_token_makes_no_flags(forced):
    """Edge: handed a token of -1, the tree draws no estimate and makes no flags, though its exchange state holds
    draws, and it searches as the tree with the gate off."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    at = _TREE_ARGS.index("gate")
    seen = _spy_tree(forced, lambda args: args[:at] + (-1,) + args[at + 1:])
    on = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert seen[-1][vtree.X_DRAWS] > 0 and seen[-1][vtree.X_EST_AT] == -1 and on.exchange == 0
    forced.setattr(vtree, "EXCHANGE_SAMPLES", 0)
    off = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert (on.status, on.nodes, on.work, on.rows.tolist()) == (off.status, off.nodes, off.work, off.rows.tolist())


def test_a_tree_that_raises_leaves_no_gate_registered(forced):
    """Failure: an error in the tree's run reaches the caller, and the gate's inputs registered for the run are
    removed all the same."""
    pool, root, k = _arm(2, 16, 2)
    tokens = []

    def broken(*args):
        tokens.append(args[_TREE_ARGS.index("gate")])
        raise RuntimeError("the tree failed")

    forced.setattr(vtree, "_tree", broken)
    with pytest.raises(RuntimeError, match="the tree failed"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=(root.reduced_costs, root.bound))
    assert len(tokens) == 1 and tokens[0] >= 0 and tokens[0] not in vtree._GATES


def test_the_gate_reads_the_inputs_under_its_own_token(forced):
    """Unit: with another search's inputs registered under another token, the tree's gate reads its own: the
    estimate and the flags are written into the tree's exchange state, the other entry's is left as it was, and the
    other entry is still registered when the search returns."""
    pool, root, k = _arm(2, 16, 2)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    alone = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert vtree._GATES == {}                  # nothing registered between searches
    mem = np.ascontiguousarray(pool.members, dtype=np.int64)
    decoy = vtree._exchange_io(vtree._exchange_settings(), len(pool))
    forced.setattr(vtree, "_GATES", {-7: vtree._Gate(mem, vtree._group_masks(mem, 1), np.zeros(len(pool)),
                                                     pool.cost_lo, pool.cost_up, 16, decoy)})
    forced.setattr(vtree, "_GATE_TOKENS", itertools.count(5))
    seen = _spy_tree(forced)
    res = vtree.search(pool, root, keep, k, np.inf, 10**9, budget=budget)
    assert seen[-1][vtree.X_EST_AT] >= 0 and seen[-1][vtree.X_FLAGGED] == res.exchange == alone.exchange > 0
    assert decoy[vtree.X_EST_AT] == -1 and list(vtree._GATES) == [-7]
    assert (res.nodes, res.work, res.rows.tolist()) == (alone.nodes, alone.work, alone.rows.tolist())


def test_serial_searches_on_two_threads_at_once_keep_their_own_gates(forced):
    """Edge: two serial searches run at once on two threads, each with its own gate, give what each gives alone:
    the same design, nodes, work and flags; and no gate is left registered."""
    arms = [_arm(2, 16, 2), _arm(5, 20, 2)]

    def solve(arm):
        pool, root, k = arm
        res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=(root.reduced_costs, root.bound))
        return res.status, res.nodes, res.work, res.rows.tolist(), res.exchange

    alone = [solve(a) for a in arms]
    with ThreadPoolExecutor(max_workers=2) as ex:
        together = list(ex.map(solve, arms * 2))
    assert together == alone * 2 and all(a[4] > 0 for a in alone)
    assert not vtree._GATES


def test_the_gate_leaves_no_code_that_numba_compiles_in_every_process(forced):
    """Unit: a search whose gate draws the estimate and makes a level leaves no lifted code of this module in the
    process. numba does not cache lifted code, a block in its object mode included (``LiftedCode.can_cache``), so
    such a block is compiled at the first gate of every process; the gate is a C function the compiled tree calls
    (:func:`.vtree._gate_entry`), which compiles nothing."""
    import gc

    from numba.core.dispatcher import LiftedCode

    pool, root, k = _arm(2, 16, 2)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=(root.reduced_costs, root.bound))
    assert res.status == "proved" and res.exchange > 0
    assert LiftedCode.can_cache is False
    lifted = [o for o in gc.get_objects() if isinstance(o, LiftedCode) and o.func_ir.func_id.modname == vtree.__name__]
    assert lifted == []


def _gate_array(stack):
    """The gate array (``XA_*``) as the tree fills it, pointing at the arrays of a stack built by :func:`_stack`."""
    ch, buf, off, nopen, cbuf, coff, cp, ncand, xmk = stack
    xa = np.zeros(vtree.XA_SIZE, dtype=np.int64)
    xa[vtree.XA_STACK] = off.size
    for at, a in ((vtree.XA_CHOSEN, ch), (vtree.XA_OFF, off), (vtree.XA_NOPEN, nopen), (vtree.XA_COFF, coff),
                  (vtree.XA_CPOS, cp), (vtree.XA_NCAND, ncand), (vtree.XA_MARK, xmk), (vtree.XA_BUF, buf),
                  (vtree.XA_CBUF, cbuf)):
        xa[at] = a.ctypes.data
    xa[vtree.XA_NBUF], xa[vtree.XA_NCBUF] = buf.size, cbuf.size
    return xa


def test_the_gate_entry_makes_a_level_filters_the_stack_and_hands_the_lists_over(forced):
    """Unit: the gate's entry called as the tree calls it, on the four-unit hand pool (flagged pairs (0, 1) and
    (4, 5)) and a stack with group 0 placed and group 1 open below it. Mode 0 draws the estimate and, with no rent,
    makes the level at once; the stack loses 1 below 0, as :func:`.vtree._xretro` drops it; the state, the next due,
    the level, the depth to go on from, the entries read and the lists' sizes are written into the gate array, and it
    returns 1. Mode 1 copies the lists into the arrays the gate array points at and returns 0: the lists the flags
    give, recorded as made at the tree's work and nodes."""
    groups, lo, n = _FOUR
    C = len(groups)
    pool = _pool(groups, lo, lo, n)
    mem = np.ascontiguousarray(pool.members, dtype=np.int64)
    xio = vtree._exchange_io(vtree._exchange_settings(), C)
    gate = vtree._Gate(mem, vtree._group_masks(mem, 1), np.zeros(C), pool.cost_lo, pool.cost_up, n, xio)
    forced.setitem(vtree._GATES, 41, gate)
    stack = _stack([0], [list(range(C)), [1]], [[0, 2, 4], [1]], [1, 0], C)
    ch = np.zeros(stack[2].size, dtype=np.int64)  # the tree's chosen groups, as long as its other stack arrays
    stack = (ch,) + stack[1:]
    _, buf, off, nopen, cbuf, coff, cp, ncand, xmk = stack
    xa = _gate_array(stack)
    xa[vtree.XA_STATE], xa[vtree.XA_LEVEL], xa[vtree.XA_WORK], xa[vtree.XA_NODES], xa[vtree.XA_DEPTH] = 0, 0, 7, 1, 1
    assert vtree._gate_entry(41, 0, 100.0, xa.ctypes.data) == 1
    assert (xa[vtree.XA_STATE], xa[vtree.XA_NEXT], xa[vtree.XA_LEVEL]) == (3, vtree._WORK_NONE, 1)
    assert (xa[vtree.XA_DEPTH], xa[vtree.XA_SEEN], xa[vtree.XA_NPTR], xa[vtree.XA_NIDX]) == (1, 2, C + 1, 4)
    assert (nopen[1], ncand[1], nopen[0], ncand[0]) == (0, 0, C, 3) and not xmk.any()
    ptr, idx = np.full(C + 1, -1, dtype=np.int64), np.full(4, -1, dtype=np.int32)
    xa[vtree.XA_PTR], xa[vtree.XA_IDX] = ptr.ctypes.data, idx.ctypes.data
    assert vtree._gate_entry(41, 1, 0.0, xa.ctypes.data) == 0
    assert {(a, int(b)) for a in range(C) for b in idx[ptr[a]:ptr[a + 1]]} == {(0, 1), (1, 0), (4, 5), (5, 4)}
    assert gate.pending is None and gate.error is None
    assert (xio[vtree.X_FLAGGED], xio[vtree.X_LEVELS], xio[vtree.X_BUY_AT], xio[vtree.X_BUY_NODES]) == (2, 1, 7, 1)


def test_the_gate_entry_without_a_level_hands_nothing_over(forced):
    """Unit: with a rent the tree has not reached, mode 0 draws the estimate, makes no level, writes the state and
    the next due, leaves the stack as it was, holds no lists and returns 0."""
    groups, lo, n = _FOUR
    C = len(groups)
    pool = _pool(groups, lo, lo, n)
    mem = np.ascontiguousarray(pool.members, dtype=np.int64)
    forced.setattr(vtree, "EXCHANGE_RENT", 1e9)
    xio = vtree._exchange_io(vtree._exchange_settings(), C)
    gate = vtree._Gate(mem, vtree._group_masks(mem, 1), np.zeros(C), pool.cost_lo, pool.cost_up, n, xio)
    forced.setitem(vtree._GATES, 42, gate)
    stack = _stack([0], [list(range(C)), [1]], [[0, 2, 4], [1]], [1, 0], C)
    stack = (np.zeros(stack[2].size, dtype=np.int64),) + stack[1:]
    xa = _gate_array(stack)
    xa[vtree.XA_STATE], xa[vtree.XA_LEVEL], xa[vtree.XA_WORK], xa[vtree.XA_DEPTH] = 0, 0, 7, 1
    assert vtree._gate_entry(42, 0, 100.0, xa.ctypes.data) == 0
    assert (xa[vtree.XA_STATE], xa[vtree.XA_LEVEL], xa[vtree.XA_DEPTH]) == (1, 0, 1)
    assert xa[vtree.XA_NEXT] == gate.xrb[0] > 7 and xio[vtree.X_EST_AT] == 7
    assert (stack[3][1], stack[7][1]) == (1, 1) and gate.pending is None


def test_a_gate_entry_with_no_gate_registered_returns_minus_one():
    """Edge: the entry called with a token nothing is registered under returns -1, and reads nothing."""
    assert -5 not in vtree._GATES
    assert vtree._gate_entry(-5, 0, 1.0, 0) == -1


@pytest.mark.parametrize("error", [RuntimeError("the gate failed"), KeyboardInterrupt()])
def test_an_error_in_the_gate_stops_the_tree_and_reaches_the_caller(forced, capfd, error):
    """Failure: a gate step that raises, an interrupt included (not an ``Exception``), stops the tree at that step:
    one step is taken, the search raises what the step raised, no gate is left registered, and nothing is written
    to the terminal (an exception that left the C function would be printed and lost)."""
    pool, root, k = _arm(2, 16, 2)
    calls = []

    def broken(*args):
        calls.append(args[11])                 # the work at the step
        raise error

    forced.setattr(vtree, "_gate_step", broken)
    with pytest.raises(type(error)) as caught:
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=(root.reduced_costs, root.bound))
    assert caught.value is error and len(calls) == 1 and not vtree._GATES
    assert capfd.readouterr() == ("", "")


def test_an_error_in_the_copy_stops_the_tree_and_reaches_the_caller(forced, capfd):
    """Failure: an error while the lists are copied into the tree (mode 1) stops the tree and reaches the caller
    too, with nothing written to the terminal."""
    pool, root, k = _arm(2, 16, 2)
    real = vtree._gate_run

    def broken(gate, mode, cut, addr):
        if mode == 1:
            raise MemoryError("no room for the lists")
        return real(gate, mode, cut, addr)

    forced.setattr(vtree, "_gate_run", broken)
    with pytest.raises(MemoryError, match="no room"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=(root.reduced_costs, root.bound))
    assert not vtree._GATES and capfd.readouterr() == ("", "")


def test_a_tree_whose_gate_is_not_registered_stops_and_the_search_raises(forced, capfd):
    """Failure: a tree handed a token with no gate registered under it stops at its first gate, and the search raises
    :class:`~mlsynth.exceptions.MlsynthEstimationError` naming the gate, with nothing written to the terminal."""
    pool, root, k = _arm(2, 16, 2)
    at = _TREE_ARGS.index("gate")
    _spy_tree(forced, lambda args: args[:at] + (10**12,) + args[at + 1:])
    with pytest.raises(MlsynthEstimationError, match="exchange gate"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9, budget=(root.reduced_costs, root.bound))
    assert not vtree._GATES and capfd.readouterr() == ("", "")


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(5, 14), Q=st.integers(1, 3), min_pairs=st.integers(1, 3),
       above=st.sampled_from([None, 0.0, 0.01, 0.1]), rel=st.sampled_from([0.0, 0.01]), fix=st.booleans(),
       table=st.sampled_from([0, None]), threads=st.sampled_from([None, 2]), rent=st.sampled_from([0.0, 1.0, 50.0]),
       probe=st.sampled_from([0.0, 3.0, 1e12]), levels=st.sampled_from([(1.0,), (0.5, 0.75), (0.25, 0.5, 1.0)]))
def test_property_the_flags_change_no_answer(seed, n, Q, min_pairs, above, rel, fix, table, threads, rent, probe,
                                             levels):
    """Property: over random-walk arms, incumbents at and above the optimum (or none), a relative gap, fixing on and
    off, the covered-set table on and off, serial and on threads, probes that draw the estimate at once, part way or
    never, rents that make the flags at once, part way or never, and levels of the flags over fractions of the cut,
    the tree with the gate proves what the tree without it proves: a design within the gap of the optimum, or none
    below an incumbent the gap already holds."""
    if 2 * min_pairs > n or (Q == 1 and n % 2):
        return                                 # no exact cover: pairs alone cannot cover an odd count
    pool, root, k = _arm(seed, n, Q, min_pairs)
    budget = (root.reduced_costs, root.bound)
    keep = np.arange(len(pool))
    z = float(pool.cost[vtree.search(pool, root, keep, k, np.inf, 10**9).rows].sum())
    best = np.inf if above is None else (1.0 + above) * z
    kw = dict(rel_gap=rel, fix=fix, table_entries=table, threads=threads, budget=budget)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vtree, "EXCHANGE_SHARE", 0.0)
        mp.setattr(vtree, "EXCHANGE_RENT", rent)
        mp.setattr(vtree, "EXCHANGE_PROBE", probe)
        mp.setattr(vtree, "EXCHANGE_LEVELS", levels)
        on = vtree.search(pool, root, keep, k, best, 10**9, **kw)
        mp.setattr(vtree, "EXCHANGE_SAMPLES", 0)
        off = vtree.search(pool, root, keep, k, best, 10**9, **kw)
    assert not vtree._GATES, "every search removes the gate it registered"
    assert on.status == off.status == "proved"
    assert (on.rows.size > 0) == (off.rows.size > 0)
    if on.rows.size:
        units = sorted(int(u) for j in on.rows for u in pool.members[j] if u >= 0)
        assert units == list(range(n)) and on.rows.size >= k
        c_on, c_off = float(pool.cost[on.rows].sum()), float(pool.cost[off.rows].sum())
        assert c_on <= max(c_off, z) * (1 + rel) + 1e-9 * abs(z)


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,value", [("EXCHANGE_SAMPLES", -1), ("EXCHANGE_SAMPLES", 1.5),
                                        ("EXCHANGE_SAMPLES", True), ("EXCHANGE_SHARE", -0.1),
                                        ("EXCHANGE_SHARE", 1.1), ("EXCHANGE_SHARE", float("nan")),
                                        ("EXCHANGE_RENT", -1.0), ("EXCHANGE_RENT", float("inf")),
                                        ("EXCHANGE_RENT", float("nan")), ("EXCHANGE_PROBE", -1.0),
                                        ("EXCHANGE_PROBE", float("inf")), ("EXCHANGE_PROBE", "0"),
                                        ("EXCHANGE_PAIRS_MAX", -1.0), ("EXCHANGE_PAIRS_MAX", float("nan")),
                                        ("EXCHANGE_PAIRS_MAX", True), ("EXCHANGE_LEVELS", ()),
                                        ("EXCHANGE_LEVELS", (0.0,)), ("EXCHANGE_LEVELS", (0.5, 0.5)),
                                        ("EXCHANGE_LEVELS", (0.75, 0.5)), ("EXCHANGE_LEVELS", (1.5,)),
                                        ("EXCHANGE_LEVELS", [0.5]), ("EXCHANGE_LEVELS", (True,)),
                                        ("EXCHANGE_LEVELS", (float("nan"),))])
def test_a_malformed_setting_is_refused(monkeypatch, name, value):
    """Failure: draws that are not a whole number from 0, a share threshold outside [0, 1], a rent, a probe or a
    most pairs that is not a finite number from 0, and levels that are not a nonempty tuple of increasing fractions
    in (0, 1] are refused by a search, naming the setting."""
    pool, root, k = _arm(1, 6, 2)
    monkeypatch.setattr(vtree, name, value)
    with pytest.raises(MlsynthConfigError, match=name):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10, budget=(root.reduced_costs, root.bound))
