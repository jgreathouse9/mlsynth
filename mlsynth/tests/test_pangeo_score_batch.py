"""PANGEO's scoring kernels hand the per-group scorer a batch of groups at a time, and the streamed passes rule a group
out from its Gram estimates once its cost or lower bound cannot change what the pass reads.

A compiled function binds every array it is given with an atomic reference count, inlined or not, and the per-group
scorer reads about thirty arrays: called once a group, the binding took about 300 ns of each group's 650 ns in a
pricing pass over the 4,598,438 groups of 40 seasonal markets at Q = 3. :func:`.columns._score_batch` binds them once
for :data:`.columns.SCORE_BATCH` groups. The pruning gives each group of a pricing pass the cost at or above which it
cannot enter the pass's heap (:func:`.columns._price_cap`), and each group of a bound pass, a count or a collection
the lower bound at or above which its rigorous reduced cost is not read (:func:`.columns._rc_cap`); the rule's
estimates then stop the group as soon as no split can come under its cap.

Neither changes a result. The oracle for the batches is the same kernels at another batch size, bit for bit, the
counts of the work included; for the pruning, the same pass without it, bit for bit, with counts that can only fall;
for the caps, the kernels' own arithmetic in Python, in the kernels' order of operations, on inputs chosen to defeat
them: multipliers of 10^15 that cancel, subnormal costs, thresholds at zero, scales from 2^-60 to 2^60.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns as C
from mlsynth.utils.pangeo_helpers import streamed as S


def _bits(a):
    a = np.asarray(a)
    return a.view(np.int64) if a.dtype == np.float64 else a


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(_bits(a), _bits(b))


@contextlib.contextmanager
def _knobs(batch=None, prune=None, rule=None):
    old = (C.SCORE_BATCH, C.PRUNE_GROUPS, C.SKIP_SPLITS)
    if batch is not None:
        C.SCORE_BATCH = batch
    if prune is not None:
        C.PRUNE_GROUPS = prune
    if rule is not None:
        C.SKIP_SPLITS = rule
    try:
        yield
    finally:
        C.SCORE_BATCH, C.PRUNE_GROUPS, C.SKIP_SPLITS = old


def _panel(seed: int, n: int, T: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 + rng.normal(size=(n, T)).cumsum(axis=1)


def _scorer(seed, n, T, Q, weighted=False, bordered=False, gapped=False, rule=True) -> S.Scorer:
    rng = np.random.default_rng(seed + 7)
    u = rng.uniform(0.5, 3.0, n) if weighted else None
    borders = None
    if bordered:
        b = rng.uniform(size=(n, n)) < 0.3
        b = b | b.T
        np.fill_diagonal(b, False)
        borders = b
    gap = (rng.uniform(0.1, 3.0, n) / n, 0.05) if gapped else None
    with _knobs(rule=rule):
        return S.Scorer(np.arange(n), _panel(seed, n, T), Q, unit_weights=u, borders=borders, spend_gap=gap)


def _pool(sc: S.Scorer):
    return C._score_all(sc.n, *sc.args[:-8], sc.groups, *sc.args[-8:])


def _passes(sc: S.Scorer, pi, sigma, scale, keep, tol, edges, thr):
    """Every streamed mode at the given duals: the five passes, the collection at ``thr`` and the rescoring of every
    group. Each is a tuple of arrays and numbers, its last entry the counts of the work."""
    out = {}
    for mode in range(5):
        out[mode] = S._pass(mode, sc.n, *sc.args, pi, sigma, scale, keep, tol, edges, sc.gwidth)
    out["collect"] = _written(S._collect(sc.n, *sc.args, pi, sigma, thr, sc.gwidth, max(sc.groups, 1)))
    rows = np.full((max(sc.groups, 1), sc.width), -1, np.int64)
    rows[:sc.groups] = _pool(sc)[0][:sc.groups]
    out["rows"] = S._score_rows(rows[:sc.groups], *sc.args)
    return out


def _written(col):
    """A collection's arrays up to its count: the entries past it are not written."""
    return tuple(a[:col[7]] for a in col[:7]) + tuple(col[7:])


def _results_equal(a, b) -> bool:
    """Every entry but the last (the counts of the work), bit for bit."""
    return len(a) == len(b) and all(_same(x, y) for x, y in zip(a[:-1], b[:-1]))


def _duals(seed, n, big):
    rng = np.random.default_rng(seed + 11)
    pi = rng.normal(size=n) * (1e3 if big else 5.0)
    return pi, abs(float(rng.normal())), float(2.0 ** int(rng.integers(-3, 4)))


# --- the batch size --------------------------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2 ** 31), n=st.integers(1, 9), T=st.integers(1, 8), Q=st.integers(1, 3),
       weighted=st.booleans(), bordered=st.booleans(), gapped=st.booleans(), rule=st.booleans(),
       batch=st.integers(-2, 9), big=st.booleans())
def test_property_the_batch_size_never_changes_a_result(seed, n, T, Q, weighted, bordered, gapped, rule, batch, big):
    # the pool, every pass, the collection and the rescoring are the same at any batch size, bit for bit, the counts of
    # the work included when nothing is pruned: a batch of one is the old scorer called once a group
    sc = _scorer(seed, n, T, Q, weighted, bordered, gapped, rule)
    pi, sigma, scale = _duals(seed, n, big)
    edges = np.array([-1.0, 0.0, 2.0])
    with _knobs(batch=C.SCORE_BATCH, prune=False):
        want_pool, want = _pool(sc), _passes(sc, pi, sigma, scale, 3, 0.0, edges, 0.5)
    with _knobs(batch=batch, prune=False):
        got_pool, got = _pool(sc), _passes(sc, pi, sigma, scale, 3, 0.0, edges, 0.5)
    assert all(_same(x, y) for x, y in zip(got_pool, want_pool))
    for key in want:
        assert _results_equal(got[key], want[key]) and _same(got[key][-1], want[key][-1]), key


@pytest.mark.parametrize("batch", [1, 14, 15, 16, 56, 57, 58, 0, -3, 10 ** 6])
def test_a_batch_that_ends_at_a_size_or_at_the_last_group_drops_and_repeats_no_group(batch):
    # six markets at Q = 3 have 15 pairs and 57 groups in all: batches ending at the pairs' end, one short of the last
    # group, at it and past it; a batch size below one is one
    sc = _scorer(4, 6, 7, 3)
    pi, sigma, scale = _duals(4, 6, False)
    edges = np.array([0.0, 1.0])
    with _knobs(batch=256, prune=False):
        want_pool, want = _pool(sc), _passes(sc, pi, sigma, scale, 57, 0.0, edges, 1.0)
    with _knobs(batch=batch, prune=False):
        got_pool, got = _pool(sc), _passes(sc, pi, sigma, scale, 57, 0.0, edges, 1.0)
    assert got_pool[0].shape[0] == 57
    assert all(_same(x, y) for x, y in zip(got_pool, want_pool))
    for key in want:
        assert _results_equal(got[key], want[key]) and _same(got[key][-1], want[key][-1]), key


def test_rows_of_mixed_sizes_across_a_batch_boundary_are_each_scored_at_their_size():
    sc = _scorer(5, 8, 9, 3)
    rows = np.array([[0, 1, -1, -1, -1, -1], [2, 3, 4, 5, 6, 7], [1, 4, 6, -1, -1, -1], [0, 2, 3, 5, -1, -1],
                     [3, 7, -1, -1, -1, -1]], dtype=np.int64)
    with _knobs(batch=256):
        want = S._score_rows(rows, *sc.args)
    for batch in (1, 2, 3, 4):
        with _knobs(batch=batch):
            got = S._score_rows(rows, *sc.args)
        assert all(_same(x, y) for x, y in zip(got, want))
    members, cost, lo, up, side, _ = _pool(sc)
    for i, row in enumerate(rows):                 # each row's score is the pool's score of that group
        g = tuple(int(p) for p in row if p >= 0)
        j = next(k for k, mm in enumerate(members) if tuple(int(p) for p in mm if p >= 0) == g)
        assert (want[0][i], want[1][i], want[2][i]) == (cost[j], lo[j], up[j])


# --- the pruning ------------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2 ** 31), n=st.integers(1, 9), T=st.integers(1, 8), Q=st.integers(1, 3),
       weighted=st.booleans(), bordered=st.booleans(), gapped=st.booleans(), rule=st.booleans(),
       batch=st.integers(1, 9), big=st.booleans(), keep=st.integers(0, 6), tol=st.sampled_from([0.0, 1e-9, -1e-9, 0.5]),
       thr=st.sampled_from([0.0, 0.5, -0.5, 1e3, np.inf, -np.inf]))
def test_property_the_pruning_never_changes_a_pass(seed, n, T, Q, weighted, bordered, gapped, rule, batch, big, keep,
                                                   tol, thr):
    # with and without the pruning, every mode gives the same result bit for bit; the splits admitted and scored can
    # only fall, and a pruned group is counted only where something is pruned
    sc = _scorer(seed, n, T, Q, weighted, bordered, gapped, rule)
    pi, sigma, scale = _duals(seed, n, big)
    edges = np.sort(np.random.default_rng(seed).normal(size=3) * 5.0)
    with _knobs(batch=batch, prune=False):
        off = _passes(sc, pi, sigma, scale, keep, tol, edges, thr)
    with _knobs(batch=batch, prune=True):
        on = _passes(sc, pi, sigma, scale, keep, tol, edges, thr)
    for key in off:
        assert _results_equal(on[key], off[key]), key
        assert (on[key][-1] <= off[key][-1])[:2].all() and off[key][-1][2] == 0, key
    for key in (0, 4, "rows"):                     # these modes read every group: nothing is pruned
        assert _same(on[key][-1], off[key][-1]), key


def test_a_pricing_pass_at_duals_no_group_can_beat_scores_no_split():
    # with every multiplier at -1000 a group's price is its cost times the scale plus 1000 a market or more: none can
    # come under -tol, so every group is ruled out by its cap before its first split
    sc = _scorer(6, 8, 9, 3)
    pi = np.full(sc.n, -1e3)
    with _knobs(prune=False):
        off = S._pass(1, sc.n, *sc.args, pi, 0.0, 1.0, 5, 0.0, np.zeros(1), sc.gwidth)
    with _knobs(prune=True):
        on = S._pass(1, sc.n, *sc.args, pi, 0.0, 1.0, 5, 0.0, np.zeros(1), sc.gwidth)
    assert on[0].size == 0 and _results_equal(on, off)
    assert off[-1][1] > 0 and off[-1][2] == 0
    assert on[-1][0] == 0 and on[-1][1] == 0 and on[-1][2] == sc.groups


@pytest.mark.parametrize("Q", [2, 3])
def test_every_capped_mode_rules_groups_out_at_duals_that_price_most_groups_out(Q):
    # duals near the pool's costs: the pricing pass keeps a few groups, the bound pass reads a few negative reduced
    # costs, and the cap rules out most of the rest; at Q = 2 the whole scorer rules a group out only when its cap is
    # not positive, which these duals make true for some groups
    sc = _scorer(8, 9, 10, Q)
    members, cost, lo, up, side, _ = _pool(sc)
    pi = np.zeros(sc.n)
    for g, c in zip(members, cost):                # each market's share of the cheapest group through it
        for p in g[g >= 0]:
            pi[p] = max(pi[p], c / (g >= 0).sum())
    pi -= np.median(pi)
    edges = np.array([-1.0, -0.1])
    for mode in (1, 2, 3):
        with _knobs(prune=False):
            off = S._pass(mode, sc.n, *sc.args, pi, 0.0, 1.0, 4, 0.0, edges, sc.gwidth)
        with _knobs(prune=True):
            on = S._pass(mode, sc.n, *sc.args, pi, 0.0, 1.0, 4, 0.0, edges, sc.gwidth)
        assert _results_equal(on, off) and on[-1][2] > 0, mode
    with _knobs(prune=True):
        col = _written(S._collect(sc.n, *sc.args, pi, 0.0, -0.1, sc.gwidth, sc.groups))
    with _knobs(prune=False):
        ref = _written(S._collect(sc.n, *sc.args, pi, 0.0, -0.1, sc.gwidth, sc.groups))
    assert _results_equal(col, ref) and col[-1][2] > 0


def test_a_collection_at_an_infinite_cutoff_and_a_count_without_edges_are_not_capped_and_capped_whole():
    sc = _scorer(9, 7, 8, 3)
    pi, sigma, _ = _duals(9, 7, False)
    with _knobs(prune=True):
        col = S._collect(sc.n, *sc.args, pi, sigma, np.inf, sc.gwidth, sc.groups)
        cnt = S._pass(3, sc.n, *sc.args, pi, sigma, 1.0, 1, 0.0, np.zeros(0), sc.gwidth)
        pri = S._pass(1, sc.n, *sc.args, pi, sigma, 1.0, 0, 0.0, np.zeros(1), sc.gwidth)
    assert col[7] == sc.groups and col[-1][2] == 0          # every group read: nothing pruned
    assert cnt[5].size == 0 and cnt[-1][2] == sc.groups     # no edge to count at: every group pruned
    assert pri[0].size == 0 and pri[-1][2] == sc.groups     # a heap of none: every group pruned


# --- the caps: the kernels' arithmetic, in Python ----------------------------------------------------------------------

def _kernel_price(s, scale, sigma, pis):
    """The pricing pass's price of a group of cost s, in its order of operations."""
    v = s * scale - sigma
    for p in pis:
        v -= p
    return v


def _kernel_rc(lo, sigma, pis, gwidth):
    """The rigorous reduced cost the bound pass, the counts and the collection read, in their order of operations."""
    rc = lo - sigma
    mag = abs(lo) + sigma
    for p in pis:
        rc -= p
        mag += abs(p)
    return rc - 2.0 * gwidth * (mag + abs(rc))


def _sums(sigma, pis):
    """The sums the kernels form for a group's caps, in their order: S = sigma + sum(pi), C = |sigma| + sum(|pi|)."""
    S_ = sigma
    C_ = abs(sigma)
    for p in pis:
        S_ += p
        C_ += abs(p)
    return S_, C_


def _above(x):
    """Values at and just above x, the costs or bounds the claim must hold for."""
    out = [x, math.nextafter(x, math.inf), x * (1.0 + 2.0 ** -40) if x > 0 else x + 2.0 ** -1000, abs(x) * 2.0 + 1.0]
    return [y for y in out if y >= 0.0 and math.isfinite(y)]


_magnitude = st.sampled_from([0.0, 1e-300, 1e-12, 1e-3, 1.0, 1e3, 1e9, 1e15, 1e100])


@st.composite
def _multipliers(draw):
    """m multipliers and sigma, with large ones that cancel: pi_1 = X, pi_2 = -X (1 - d), the rest small."""
    m = draw(st.integers(2, 6))
    X = draw(_magnitude)
    d = draw(st.sampled_from([0.0, 1e-16, 1e-12, 1e-6, 0.5]))
    rest = draw(st.lists(st.floats(-10.0, 10.0, allow_nan=False), min_size=m - 2, max_size=m - 2))
    pis = [X, -X * (1.0 - d)] + rest
    draw(st.randoms()).shuffle(pis)
    sigma = draw(st.one_of(st.just(0.0), _magnitude, st.floats(0.0, 1e3)))
    return m, pis, sigma


@settings(max_examples=600, deadline=None)
@given(mps=_multipliers(), k=st.integers(-60, 60), tv=st.one_of(st.sampled_from([0.0, -1e-9, -1e-300, -5e-324]),
                                                                 st.floats(-1e6, 1e6, allow_nan=False)))
def test_property_a_cost_at_or_above_the_price_cap_never_prices_below_the_heap_s_bar(mps, k, tv):
    # the claim the pricing pass rests on: a group whose cost is at least its cap has a computed price of at least
    # tv = min(the heap's bar, -tol), so it does not enter the heap
    m, pis, sigma = mps
    scale = 2.0 ** k
    S_, C_ = _sums(sigma, pis)
    cap = C._price_cap(S_, C_, tv, scale, C._gamma(m + 2))
    assume(math.isfinite(cap))
    for s in _above(max(cap, 0.0)):
        assert _kernel_price(s, scale, sigma, pis) >= tv, (s, cap)


@settings(max_examples=600, deadline=None)
@given(mps=_multipliers(), th=st.one_of(st.sampled_from([0.0, -0.0, 1e-300, -1e-300]),
                                        st.floats(-1e6, 1e6, allow_nan=False)),
       w=st.integers(2, 9))
def test_property_a_lower_bound_at_or_above_the_reduced_cost_cap_never_reads_at_or_below_the_threshold(mps, th, w):
    # the claim the bound pass, the counts and the collection rest on: a group whose lower bound is at least its cap
    # has a computed rigorous reduced cost above th, so it is neither summed (th = 0), counted nor collected
    m, pis, sigma = mps
    gwidth = C._gamma(w + 3)
    S_, C_ = _sums(sigma, pis)
    cap = C._rc_cap(S_, C_, th, C._gamma(m + 2), gwidth)
    assume(math.isfinite(cap))
    for lo in _above(max(cap, 0.0)):
        assert _kernel_rc(lo, sigma, pis, gwidth) > th, (lo, cap)


def test_the_caps_cancel_nothing_on_multipliers_that_cancel():
    # a pair of multipliers of 10^15 that cancel to 0.25 leaves a price whose rounding is about 0.125: a cap without
    # the rounding's slack lets a cost of 0.25 price at -tv's side of the bar
    pis = [1e15, -1e15 + 0.25, 0.0]
    S_, C_ = _sums(0.0, pis)
    cap = C._price_cap(S_, C_, -1e-9, 1.0, C._gamma(5))
    assert cap > 0.25 + 1e-3
    for s in _above(cap):
        assert _kernel_price(s, 1.0, 0.0, pis) >= -1e-9


def test_infinite_and_undefined_thresholds():
    g, gw = C._gamma(5), C._gamma(9)
    assert C._price_cap(1.0, 1.0, -np.inf, 1.0, g) <= 0.0      # nothing enters a heap whose bar is minus infinity
    assert C._price_cap(np.inf, np.inf, 0.0, 1.0, g) == np.inf  # an overflowed sum prunes nothing
    assert C._rc_cap(1.0, 1.0, np.inf, g, gw) == np.inf          # every reduced cost is read
    assert C._rc_cap(1.0, 1.0, -np.inf, g, gw) <= 0.0            # none is
    assert C._price_cap(np.nan, 1.0, 0.0, 1.0, g) == np.inf      # undefined sums prune nothing
    assert C._rc_cap(1.0, np.nan, 0.0, g, gw) == np.inf
    assert C._price_cap(-5.0, 5.0, -1e-9, 1.0, g) <= 0.0         # sigma plus the multipliers below the bar: none enters


# --- the caps in the kernel: the sums it forms, the bar it reads, the groups it counts --------------------------------

def _group_score(sc: S.Scorer, group):
    """The pool's cost and lower bound of ``group``, the scorer's own."""
    members, cost, lo, up, side, _ = _pool(sc)
    for mm, c, l in zip(members, cost, lo):
        if tuple(int(p) for p in mm if p >= 0) == tuple(group):
            return float(c), float(l)
    raise AssertionError(group)


def _cancelling_sigma(s, sign):
    """A sigma of 1.5 2^e, e from 19, whose rounding puts fl(fl(s - sigma) + sigma) at least 2e-11 below s: the
    kernel's price of a group of cost s with pi_a = -sigma then errs downward by more than a cap without the rounding's
    slack allows for. Within a binade the error is set by s's bits below sigma's ulp, so the search steps the
    binade."""
    for e in range(19, 60):
        sigma = sign * 1.5 * 2.0 ** e
        y = (s - sigma) + sigma
        if y <= s - 2e-11:
            return sigma, y
    raise AssertionError(s)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_group_whose_price_rounds_just_under_the_bar_is_kept(sign):
    # the kernel's own sums for a group's cap, on multipliers that cancel: with pi_0 = -sigma, sigma about +-10^6, the
    # price of the group {0, 1, 2, 3} is fl(fl(s - sigma) + sigma) - pi_1, about 6e-11 off its exact value, while
    # S = sigma + pi_0 + pi_1 is pi_1 exactly. pi_1 is the least double that puts the computed price under the bar
    # (-tol = 0), so the group enters the heap. A cap without the rounding's slack, or with C summed without the
    # magnitudes (sigma > 0) or from a signed sigma (sigma < 0), is at most s and would rule it out
    sc = _scorer(12, 6, 7, 3)
    group = (0, 1, 2, 3)
    s, _ = _group_score(sc, group)
    assert 0.0 < s < 1e3
    sigma, y = _cancelling_sigma(s, sign)
    pi = np.zeros(sc.n)
    pi[0] = -sigma
    pi[1] = math.nextafter(y, math.inf)
    price = _kernel_price(s, 1.0, sigma, pi[list(group)])
    assert -1e-12 < price < 0.0                    # the group is just under the bar
    g = C._gamma(len(group) + 2)
    signed = abs(sigma) + pi[0] + pi[1] if sign > 0 else sigma + abs(pi[0]) + abs(pi[1])
    for wrong in (C._price_cap(pi[1], 2.0 * abs(sigma) + pi[1], -0.0, 1.0, 0.0),   # no slack
                  C._price_cap(pi[1], signed, -0.0, 1.0, g)):                     # C from signed terms
        assert s >= wrong                          # the test has power: such a cap rules the group out
    assert s < C._price_cap(*_sums(sigma, pi[list(group)]), -0.0, 1.0, g)
    keep = sc.groups
    with _knobs(prune=False):
        off = S._pass(1, sc.n, *sc.args, pi, sigma, 1.0, keep, 0.0, np.zeros(1), sc.gwidth)
    with _knobs(prune=True):
        on = S._pass(1, sc.n, *sc.args, pi, sigma, 1.0, keep, 0.0, np.zeros(1), sc.gwidth)
    assert _results_equal(on, off)
    assert any(tuple(int(p) for p in mm if p >= 0) == group for mm in on[1])


def _rule_groups(n: int, Q: int):
    """The splits and the number of the groups of n markets that the rule scores: those of SKIP_MIN_SPLITS splits
    or more."""
    splits = groups = 0
    for m in range(3, min(2 * Q, n) + 1):
        K = sum(math.comb(m - 1, a - 1) for a in range(1, min(Q, m - 1) + 1) if m - a <= Q)
        if K >= C.SKIP_MIN_SPLITS:
            splits += math.comb(n, m) * K
            groups += math.comb(n, m)
    return splits, groups


@pytest.mark.parametrize("mode", [1, 2, 3, "collect"])
def test_caps_below_every_estimate_rule_out_every_group_the_rule_scores_before_a_split(mode):
    # with every multiplier at 1e-9 a group's cap is about m 1e-9, below every split's estimate: each group the rule
    # scores is ruled out before its first split, its splits counted as admitted and none as scored, and the groups
    # of fewer splits, scored whole, are never ruled out by a positive cap
    sc = _scorer(13, 8, 9, 3)
    pi = np.full(sc.n, 1e-9)
    splits, groups = _rule_groups(8, 3)
    assert groups > 0

    def run():
        if mode == "collect":
            return S._collect(sc.n, *sc.args, pi, 0.0, 0.0, sc.gwidth, sc.groups)
        return S._pass(mode, sc.n, *sc.args, pi, 0.0, 1.0, 5, 0.0, np.zeros(1), sc.gwidth)

    with _knobs(prune=False):
        off = run()
    with _knobs(prune=True):
        on = run()
    assert list(on[-1]) == [splits, 0, groups]
    assert off[-1][0] == splits and off[-1][1] > 0 and off[-1][2] == 0
    if mode == "collect":
        assert _results_equal(_written(on), _written(off))
    else:
        assert _results_equal(on, off)


def test_a_pricing_pass_rules_out_the_groups_priced_above_the_heap_s_bar_once_it_is_full():
    # every multiplier at 1000 prices every group below -tol = 0, so only the heap's bar can rule a group out: once
    # the heap of one is full, a group of four or more markets that cannot beat the price it holds is ruled out. A
    # batch's caps are taken as it is filled, at the bar then, so the batches here are of one group: the 238 groups
    # of eight markets fit in one batch of SCORE_BATCH, filled at an empty heap's bar, -tol
    sc = _scorer(14, 8, 9, 3)
    pi = np.full(sc.n, 1e3)
    with _knobs(batch=1, prune=False):
        off = S._pass(1, sc.n, *sc.args, pi, 0.0, 1.0, 1, 0.0, np.zeros(1), sc.gwidth)
    with _knobs(batch=1, prune=True):
        on = S._pass(1, sc.n, *sc.args, pi, 0.0, 1.0, 1, 0.0, np.zeros(1), sc.gwidth)
    assert _results_equal(on, off) and on[0].size == 1
    assert on[-1][2] > 0 and off[-1][2] == 0


@pytest.mark.parametrize("Q", [2, 3])
def test_the_rule_s_scratch_is_built_only_where_the_rule_runs(Q):
    # without the rule's data (every group at Q = 2) the scorer reads no rule scratch, so none is built. The positions
    # are int32, a pool's members' type, and the caps start infinite
    sc = _scorer(3, 9, 7, Q)
    gram = sc.args[25:]
    sk = C._skip_data(gram, sc.width, Q, 0, False)
    assert (sk is None) == (Q == 2)
    bat, scr, sscr = C._batch_scratch(5, sc.width, 7, sk)
    rb, ms, caps, res, mks = bat
    assert rb.shape == (5, sc.width) and rb.dtype == np.int32
    assert caps.shape == (5, 2) and np.isposinf(caps).all()
    assert len(scr) == 7 and scr[6].tolist() == [0, 0, 0]
    if sk is None:
        assert sscr is None
    else:
        assert len(sscr) == 11 and sscr[3].shape == (5, sk[1][1].shape[1]) and np.shares_memory(sscr[10], scr[6])


def test_both_kernels_take_their_batch_buffers_from_the_one_builder(monkeypatch):
    # the stored pool (_score_all) and every streamed pass (_run_kernel) make their batch buffers with the one numpy
    # builder before the kernel runs, so the batch scorer sees the same argument types from either path, and a process
    # that runs both compiles it once for each value of sk. No kernel allocates them: each array type a compiled
    # function allocates compiles one more numpy implementation from an empty numba cache
    import inspect

    import numba
    seen = {}
    real = C._batch_scratch

    def spy(B, width, T, sk):
        out = real(B, width, T, sk)
        seen.setdefault((inspect.stack()[1].function, sk is None), set()).add(numba.typeof(out))
        return out

    monkeypatch.setattr(C, "_batch_scratch", spy)
    pi = np.linspace(-1.0, 1.0, 9)
    for Q in (2, 3):
        sc = _scorer(3, 9, 7, Q)
        _pool(sc)
        S._pass(1, sc.n, *sc.args, pi, 0.0, 1.0, 4, 0.0, np.zeros(1), sc.gwidth)
    assert set(seen) == {(f, none) for f in ("_score_all", "_run_kernel") for none in (True, False)}
    for none in (True, False):
        assert len(seen["_score_all", none]) == 1 and seen["_score_all", none] == seen["_run_kernel", none]
