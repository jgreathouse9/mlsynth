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
    for key in (4, "rows"):                        # these modes read every group: nothing is pruned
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
    assert caps.shape == (5, 3) and np.isposinf(caps).all()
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


# --- the seed pass: the cheapest groups and the largest cost ----------------------------------------------------------
#
# Mode 0 keeps the 3n cheapest groups and the largest cost, which sets the root LP's scale and tolerance. A split's
# exact cost is at most its widest pair's across the halves, so the largest cost is a pair's unless rounding lifts a
# larger group past it. Every pair is read, and its upper bound kept; a group whose pairs are all under the floor at
# the largest cost read so far cannot raise it, and is out once every split is past the heap's bar.

from mlsynth.tests.test_pangeo_split_skip import _exact_cost, _panel as _kind_panel  # noqa: E402


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(kind=st.sampled_from(["gauss", "factor", "level", "near", "dup", "tiny", "shared", "common"]),
       seed=st.integers(0, 2 ** 31), n=st.integers(3, 6), T=st.integers(1, 7),
       weights=st.sampled_from(["unit", "spread", "extreme"]), data=st.data())
def test_property_no_split_costs_more_than_its_widest_pair_across_the_halves(kind, seed, n, T, weights, data):
    # exact arithmetic on the panel's doubles: the halves' means are sum_p a_p y_p and sum_q b_q y_q, weights
    # nonnegative and summing to one, so their difference is sum_{p in A, q in B} a_p b_q (y_p - y_q), weights a_p b_q
    # summing to one; the level fit is linear, and the triangle inequality bounds the norm of the sum by the largest
    # term's. The panels are the ones built to break a Gram-matrix cost: large shared factors, large levels, near
    # duplicates, exact duplicates, subnormal paths
    Y = _kind_panel(kind, n=n, T=T, seed=seed)
    rng = np.random.default_rng(seed)
    u = {"unit": np.ones(n), "spread": rng.uniform(0.5, 3.0, n),
         "extreme": 2.0 ** rng.integers(-60, 61, n).astype(float)}[weights]
    m = data.draw(st.integers(2, n))
    g = sorted(data.draw(st.permutations(range(n)))[:m])
    mask = data.draw(st.integers(1, (1 << m) - 2))
    E = _exact_cost(Y, g, mask, u)
    widest = max(_exact_cost(Y, [g[p], g[q]], 1, u) for p in range(m) for q in range(m)
                 if (mask >> p) & 1 and not (mask >> q) & 1)
    assert E <= widest


def _batch_call(sc: S.Scorer, groups, caps, rule=True, stale=None):
    """:func:`.columns._score_batch` on ``groups``, each with its row (cap_s, cap_lo, cap_hi) of ``caps``, the rule's
    estimates first set to ``stale`` where given: (res, mks, stats)."""
    (Qm, obj, A, Nu, w, use_w, W, sw, Cc, scv, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c, gam, apart, sep,
     spend, tau) = sc.args[:24]
    blocked, gram = sc.args[24], sc.args[25:]
    sk = C._skip_data(gram, sc.width, Qm, obj, has_cov) if rule else None
    bat, scr, sscr = C._batch_scratch(len(groups), sc.width, A.shape[1], sk)
    rb, ms, cp, res, mks = bat
    if stale is not None and sscr is not None:
        sscr[3][:] = stale
    for b, g in enumerate(groups):
        rb[b, :len(g)] = g
        ms[b] = len(g)
        cp[b] = caps[b]
    C._score_batch(bat, len(groups), Qm, obj, A, Nu, w, use_w, W, sw, (Cc, scv, om, has_cov, g_c), u, tot, tot_err,
                   k1t, g_s, g_mu, gam, apart, sep, spend, tau, blocked, sk, scr, sscr)
    return res.copy(), mks.copy(), scr[6].copy()


@pytest.mark.parametrize("rule", [True, False])
def test_a_group_whose_cost_may_be_above_its_ceiling_is_never_ruled_out(rule):
    # the third cap, the ceiling: a group is ruled out only once a split it scored costs at most it, or, with no
    # split scored, when it is infinite. With cap_s at 0 every group is past the price cap before its first split,
    # and at 1e-300 every split the rule scores is past it, yet a group whose ceiling is minus infinity or half its
    # cost is scored as without caps, the rule's estimates taken for it even where its cap is 0 (the estimates set to
    # infinity first, so a group scored without them stops at its first split)
    sc = _scorer(15, 8, 9, 3)
    groups = [(0, 1, 2, 3), (1, 2, 4, 5, 6), (0, 2, 3, 5, 6, 7), (2, 5, 7), (3, 6)]
    ruled = [b for b, g in enumerate(groups) if len(g) >= 4] if rule else []
    inf = np.inf
    free_res, free_mks, free_stats = _batch_call(sc, groups, [(inf, inf, inf)] * len(groups), rule)
    cost = free_res[:, 0]
    assert (cost > 0).all() and (free_mks > 0).all() and free_stats[2] == 0
    for cap_s in (0.0, 1e-300):
        for ceiling in (np.full(len(groups), -inf), 0.5 * cost):
            caps = [(cap_s, inf, h) for h in ceiling]
            res, mks, stats = _batch_call(sc, groups, caps, rule, stale=inf)
            assert _same(res, free_res) and _same(mks, free_mks) and stats[2] == 0, (cap_s, ceiling)
    res, mks, stats = _batch_call(sc, groups, [(0.0, inf, inf)] * len(groups), rule)
    assert (mks == -1).all() and stats[1] == 0 and stats[2] == len(groups)       # out at the top: nothing scored
    res, mks, stats = _batch_call(sc, groups, [(1e-300, inf, inf)] * len(groups), rule)
    assert (mks[ruled] == -1).all() and stats[1] == 0 and stats[2] == len(ruled)
    rest = [b for b in range(len(groups)) if b not in ruled]
    assert _same(res[rest], free_res[rest]) and _same(mks[rest], free_mks[rest])
    res, mks, stats = _batch_call(sc, groups, [(1e-300, inf, 1e300)] * len(groups), rule)
    assert (mks[ruled] == -1).all() and stats[1] == len(ruled) and stats[2] == len(ruled)   # one split each


def _seed_pass(sc: S.Scorer, prune: bool, batch=None, keep=None):
    keep = 3 * sc.n if keep is None else keep
    with _knobs(batch=batch, prune=prune):
        return S._pass(0, sc.n, *sc.args, np.zeros(sc.n), 0.0, 1.0, keep, 0.0, np.zeros(1), sc.gwidth)


def test_the_seed_pass_scores_a_split_only_where_a_group_holds_a_pair_at_the_largest_cost():
    # every pair is read, and the largest cost is the widest pair's; once the pairs are read a group without a pair at
    # the floor of the largest cost is out as soon as the rule's estimates put every split past the heap's bar, most
    # before their first split, while each of the groups holding both markets of the widest pair needs a split
    # scored at most the largest cost. Without the caps every group the rule scores scores at least one split
    sc = _scorer(16, 10, 9, 3)
    off, on = _seed_pass(sc, False), _seed_pass(sc, True)
    assert _results_equal(on, off)
    members, cost, lo, up, side, _ = _pool(sc)
    size = (members >= 0).sum(1)
    pairs = np.flatnonzero(size == 2)
    top = pairs[np.argmax(cost[pairs])]
    assert cost[top] == off[2] == cost.max()
    spanning = sum(math.comb(sc.n - 2, m - 2) for m in range(4, 7))        # the groups the rule scores holding both
    splits, groups = _rule_groups(sc.n, 3)
    assert spanning <= on[-1][1] < groups <= off[-1][1]
    assert on[-1][2] > 0 and off[-1][2] == 0


def test_the_seed_pass_reads_every_pair_after_its_heap_fills_with_groups_of_cost_zero():
    # ten copies of one path give 45 pairs of cost 0, more than the heap of 3n = 36 holds, so its bar falls to 0 and
    # every later group's price cap is 0 before the widest pair, the last pair, is read: a pair's upper bound fills
    # the floor's table and its cost may be the largest, so no pair is ruled out
    rng = np.random.default_rng(17)
    T = 9
    base = 100.0 + rng.normal(size=T).cumsum()
    v = 5.0 * rng.normal(size=T)
    Y = np.vstack([base] * 10 + [base + v, base - v])     # the pair (10, 11) is twice as wide as any other
    sc = S.Scorer(np.arange(12), Y, 3)
    off, on = _seed_pass(sc, False), _seed_pass(sc, True)
    assert _results_equal(on, off)
    assert off[0].size == 36 and off[0].max() == 0.0
    members, cost, *_ = _pool(sc)
    widest = [i for i, g in enumerate(members) if tuple(int(p) for p in g if p >= 0) == (10, 11)][0]
    assert off[2] == cost[widest] == cost.max() > 0.0
    assert on[-1][2] > 0


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2 ** 31), n=st.integers(4, 9), T=st.integers(1, 8), copies=st.integers(0, 4),
       weights=st.sampled_from(["unit", "spread", "extreme"]), batch=st.integers(1, 9), keep=st.integers(0, 30),
       bordered=st.booleans(), gap=st.sampled_from([None, 0.0, 0.1, 0.2, 0.34, 0.6]))
def test_property_the_seed_pass_is_the_same_with_and_without_its_caps(seed, n, T, copies, weights, batch, keep,
                                                                     bordered, gap):
    # copies of the first market tie pairs at cost 0 and at the widest pair; weights from 2^-60 to 2^60 put a
    # group's cost within rounding of its widest pair's; borders and spend gaps block groups, whose cost is the
    # blocked cost, a gap with every pair admitted (spends within a factor of 1.5)
    rng = np.random.default_rng(seed)
    Y = _panel(seed, n, T)
    for j in range(min(copies, n - 1)):
        Y[j + 1] = Y[0]
    u = {"unit": None, "spread": rng.uniform(0.5, 3.0, n),
         "extreme": 2.0 ** rng.integers(-60, 61, n).astype(float)}[weights]
    borders = None
    if bordered:
        b = rng.uniform(size=(n, n)) < 0.2
        borders = b | b.T
        np.fill_diagonal(borders, False)
    spend_gap = None if gap is None else (rng.uniform(1.0, 1.5, n), gap)
    sc = S.Scorer(np.arange(n), Y, 3, unit_weights=u, borders=borders, spend_gap=spend_gap)
    off, on = _seed_pass(sc, False, batch, keep), _seed_pass(sc, True, batch, keep)
    assert _results_equal(on, off)
    assert (on[-1][:2] <= off[-1][:2]).all() and off[-1][2] == 0


def test_the_seed_pass_keeps_the_cost_of_a_group_a_spend_gap_blocks_with_its_pairs_admitted():
    # the widest pair bounds every split, not a group with no admitted split, whose cost is the blocked cost: a spend
    # gap of 0.2 admits every pair of spends 1 and 1.5 but no split of three markets of spend 1 (1 against 2), while
    # the widest pair, (0, 1), is in no such group. With nothing kept every group is past the heap's bar, so a
    # ceiling would rule out each blocked group before its splits were tried, one group a batch once the pairs are
    # read (a ceiling then gives 294.7, the widest pair's cost, for 4096); the seed pass takes none with a gap
    rng = np.random.default_rng(23)
    T = 9
    base = 50.0 + rng.normal(size=T).cumsum()
    v = 4.0 * rng.normal(size=T)
    Y = np.vstack([base + v, base - v] + [base + 0.1 * rng.normal(size=T) for _ in range(6)])
    spend = np.array([1.5] + [1.0] * 7)
    sc = S.Scorer(np.arange(8), Y, 3, spend_gap=(spend, 0.2))
    members, cost, lo, up, side, _ = _pool(sc)
    size = (members >= 0).sum(1)
    blocked = side == 0
    assert blocked.any() and not blocked[size == 2].any()                        # pairs admitted, triples blocked
    assert not any(0 in g[:3] and 1 in g[:3] for g in members[blocked])         # none holds the widest pair
    for keep in (0, 24):
        for batch in (1, None):
            off, on = _seed_pass(sc, False, batch, keep), _seed_pass(sc, True, batch, keep)
            assert _results_equal(on, off) and off[2] == cost.max() == sc.blocked, (keep, batch)


def _split_costs(sc: S.Scorer, g):
    """Each admissible split's (computed cost, lower bound) in the group ``g``, by :func:`.columns._traj`."""
    (Qm, obj, A, Nu, w, use_w, W, sw, Cc, scv, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c, gam, apart, sep,
     spend, tau) = sc.args[:24]
    m = len(g)
    pos = np.array(g, np.int64)
    r = np.empty(A.shape[1])
    out = []
    for mask in _masks(m, Qm):
        UA = UB = 0.0
        for p in range(m):
            if (mask >> p) & 1:
                UA += u[g[p]]
            else:
                UB += u[g[p]]
        c = np.array([u[g[p]] / UA if (mask >> p) & 1 else -u[g[p]] / UB for p in range(m)])
        s, lo, _ = C._traj(pos, m, c, A, Nu, w, False, W, sw, float(k1t[m]), g_s, g_mu, r)
        out.append((s, lo))
    return out


def _masks(m: int, Q: int):
    out = []
    for size_a in range(1, min(Q, m - 1) + 1):
        if m - size_a <= Q:
            for rest in __import__("itertools").combinations(range(1, m), size_a - 1):
                out.append(1 | sum(1 << p for p in rest))
    return out


@pytest.mark.parametrize("kind", ["gauss", "factor", "level", "near", "dup", "tiny", "shared", "common"])
def test_the_floor_at_a_split_s_cost_is_at_most_its_lower_bound(kind):
    # the floor at c is LO(c) at the arm's largest error terms, so a split of computed cost s has a lower bound of at
    # least the floor at any c <= s: if its group's pairs are all under the floor at the largest cost so far, its exact
    # cost is too, and its computed cost is below it. Checked at c = s, where the inequality is tightest, for every
    # split of groups of three to six markets on the panels built to break the bounds, with weights far from one
    Y = _kind_panel(kind, n=8, T=11, seed=18)
    u = 2.0 ** np.random.default_rng(18).integers(-20, 21, 8).astype(float)
    sc = S.Scorer(np.arange(8), Y, 3, unit_weights=u)
    gram = sc.args[25:]
    sk = C._skip_data(gram, sc.width, 3, 0, False)
    assert sk is not None
    G, Nt, sg, kapt, amt, eta, unit = sk[0]
    (Qm, obj, A, Nu, w, use_w, W, sw) = sc.args[:8]
    k1t, g_s, g_mu = sc.args[15], sc.args[16], sc.args[17]
    T = A.shape[1]
    er, emu, floor = np.zeros(7), np.zeros(7), np.full(7, -np.inf)
    pup, near = np.zeros((8, 8)), np.zeros(8, np.bool_)
    C._seed_terms(Nu, Nt, sg, amt, kapt, eta, k1t, g_mu, sw, T, 6, er, emu)
    rng = np.random.default_rng(19)
    checked = 0
    for _ in range(40):
        m = int(rng.integers(3, 7))
        g = tuple(sorted(int(x) for x in rng.choice(8, m, replace=False)))
        for s, lo in _split_costs(sc, g):
            least = C._seed_floors(s, er, emu, 6, T, g_s, floor, pup, near)
            assert lo >= floor[m] >= least, (g, s, lo, floor[m])
            checked += 1
    assert checked > 200


def test_a_market_is_near_unless_each_of_its_pairs_is_under_the_least_floor():
    # the least floor over the sizes; a pair at it is not under it, and a NaN, which orders with nothing, is under no
    # floor wherever it falls in the row: before or after a larger bound, or alone
    er, emu = np.zeros(7), np.zeros(7)
    er[6] = 1e-3                                                            # the largest group's floor is the least
    floor = np.full(7, -np.inf)
    pup = np.full((5, 5), 1.0)
    near = np.zeros(5, np.bool_)
    least = C._seed_floors(4.0, er, emu, 6, 9, 1e-14, floor, pup, near)
    assert least == floor[6] == min(floor[3:7]) and floor[3] > least and 1.0 < least < 4.0
    assert not near.any()
    pup[0, 3] = pup[3, 0] = least
    pup[1, 2] = pup[2, 1] = np.nan
    pup[4, 0] = 3.9                                                         # row 4 is read alone: only q != p
    pup[4, 1] = np.nan
    C._seed_floors(4.0, er, emu, 6, 9, 1e-14, floor, pup, near)
    assert near.tolist() == [True, True, True, True, True]
    pup[4, 0], pup[4, 1] = 1.0, 1.0
    pup[1, 2] = 1.0                                                         # row 1 under; row 2 keeps its NaN
    C._seed_floors(4.0, er, emu, 6, 9, 1e-14, floor, pup, near)
    assert near.tolist() == [True, False, True, True, False]
    pup[2, 2] = np.nan                                                      # the diagonal is not a pair
    pup[2, 1] = 1.0
    C._seed_floors(4.0, er, emu, 6, 9, 1e-14, floor, pup, near)
    assert near.tolist() == [True, False, False, True, False]


def test_a_group_is_under_the_floor_unless_two_of_its_near_markets_make_a_pair_at_it():
    near = np.array([True, False, True, True, False])
    pup = np.full((5, 5), 1.0)
    floor = 2.0
    pup[0, 2] = pup[2, 0] = floor
    g = np.array([0, 1, 2, 4], np.int64)
    assert not C._near_pairs_under(g, 4, near, pup, floor)                 # at the floor: not under it
    pup[0, 2] = pup[2, 0] = math.nextafter(floor, -math.inf)
    assert C._near_pairs_under(g, 4, near, pup, floor)
    pup[2, 3] = pup[3, 2] = np.nan                                          # undefined: not under it
    assert not C._near_pairs_under(np.array([1, 2, 3], np.int64), 3, near, pup, floor)
    assert C._near_pairs_under(np.array([1, 2, 3], np.int64), 2, near, pup, floor)   # only g[:m] is read
