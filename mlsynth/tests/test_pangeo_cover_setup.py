"""The exact-cover search's set-up: each unit's list of groups, and the search that may place no node.

:func:`mlsynth.utils.pangeo_helpers.cover.search` built each unit's list of groups, cheapest first, by one
lexicographic sort of every (group, unit) entry, and ran its kernel even when its node limit let it place no node.

The lists are now built by a stable sort of the groups by cost and one pass that appends each group, in that order, to
the list of each of its units: a counting pass by unit, which keeps the order it is given, so a unit's groups stay
cheapest first with ties in the order of their rows. A search given no node is answered from the units' counts of
groups: the kernel branches on the first uncovered unit with the fewest groups, ends at once when that count is 0,
stops at its limit on the first group of that unit that meets no covered unit, and ends with no node when every
group of it does.

The clique arrays (``cover._clique_arrays``) were built by a Python loop over every kept group, cliques or none: a
dictionary of the kept rows' positions and one list a row. They are now built from the cliques alone: each clique's
members are looked up in the kept rows by binary search, and with no clique to credit the arrays are the empty ones.

All three are the same computation by another route, so the oracle is the code as it was: :func:`_search_before`
below is the body of ``cover._search`` before the change (the lexicographic sort, then the kernel whatever the
limit), and :func:`_clique_arrays_before` the clique arrays' loop. Every test compares the search with it exactly, in
every field of the result and in the progress array, over the arguments the callers pass: windows, node limits at
and below 0, incumbents, gaps, fixed groups, clique duals and shifted costs.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover
from mlsynth.utils.pangeo_helpers.cover import CoverSearch, gap_target


# --- the oracle: cover._search as it was before the change ----------------------------------------------------------

def _lex(rows, lo, n):
    """Each unit's groups, cheapest first, by the lexicographic sort the search used."""
    unit = rows.ravel()
    col = np.repeat(np.arange(rows.shape[0]), rows.shape[1])
    ok = unit >= 0
    unit, col = unit[ok], col[ok]
    order = np.lexsort((lo[col], unit))
    gcols = col[order].astype(np.int64)
    gptr = np.zeros(n + 1, dtype=np.int64)
    gptr[1:] = np.cumsum(np.bincount(unit, minlength=n))
    return gptr, gcols


def _clique_arrays_before(keep, fixed, cliques, mu):
    """``cover._clique_arrays`` as it was: a dictionary over the kept rows and a list a row."""
    pos = {int(j): t for t, j in enumerate(keep)}
    fx = set(int(j) for j in fixed)
    kmem, kptr, mus = [], [0], []
    per = [[] for _ in range(keep.size)]
    for K, m in zip(cliques, mu):
        if fx & set(int(j) for j in K):
            continue
        local = [pos[int(j)] for j in K if int(j) in pos]
        for t in local:
            per[t].append(len(mus))
        kmem += local
        kptr.append(len(kmem))
        mus.append(float(m))
    gkptr = np.zeros(keep.size + 1, dtype=np.int64)
    gkptr[1:] = np.cumsum([len(p) for p in per])
    gk = np.array([K for p in per for K in p], dtype=np.int64)
    return (np.asarray(kptr, dtype=np.int64), np.asarray(kmem, dtype=np.int64), np.asarray(mus, dtype=float),
            gkptr, gk)


def _search_before(pool, root, keep, k, Q, best_up, node_limit, fixed, prog, rel=0.0, ab=0.0) -> CoverSearch:
    keep = np.asarray(keep, dtype=np.int64)
    fixed = np.asarray(fixed, dtype=np.int64)
    n = int(pool.unit_indices.size)
    cliques = tuple(getattr(root, "cliques", ()))
    mu_all = np.asarray(getattr(root, "mu", np.zeros(0)), dtype=float)
    shifted = getattr(root, "cost_lo", None)
    has_shift = shifted is not None
    shifted = pool.cost_lo if shifted is None else shifted
    unc = np.ones(n, dtype=np.bool_)
    for j in fixed:
        unc[pool.members[j][pool.members[j] >= 0]] = False
    P0 = float(np.asarray(shifted[fixed], dtype=float).sum()) if fixed.size else 0.0
    R0 = float(pool.cost_up[fixed].sum()) if fixed.size else 0.0
    T0 = float(pool.cost_lo[fixed].sum()) if fixed.size else 0.0
    k_rem = max(int(k) - int(fixed.size), 0)
    g2 = 2.0 * cover._gamma(2 * n + 8) + 4.0 * cover._U
    if not unc.any():
        upper = R0 + g2 * R0
        if k_rem > 0 or upper >= best_up:
            return CoverSearch("proved", np.zeros(0, np.int64), float(best_up), float(best_up), 0)
        return CoverSearch("proved", fixed, float(upper), float(min(upper, T0 - g2 * T0)), 0)
    if keep.size == 0:
        return CoverSearch("proved", keep, float(best_up), float(gap_target(float(best_up), rel, ab)), 0)
    rows = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    lo = np.ascontiguousarray(shifted[keep], dtype=float)
    tlo = np.ascontiguousarray(pool.cost_lo[keep], dtype=float)
    up = np.ascontiguousarray(pool.cost_up[keep], dtype=float)
    rc = np.asarray(root.reduced_costs[keep], dtype=float)
    size = (rows >= 0).sum(axis=1).astype(np.int64)
    pad = np.append(np.asarray(root.pi, dtype=float), 0.0)
    pisum = pad[rows].sum(axis=1)
    gptr, gcols = _lex(rows, lo, n)
    sm = float(root.sigma) + float(rc.min())
    pi_unc = np.asarray(root.pi, dtype=float)[unc]
    S0 = math.fsum(float(x) for x in pi_unc)
    absA0 = float(np.abs(pi_unc).sum()) * (1.0 + cover._gamma(n))
    kptr, kmem, mu, gkptr, gk = _clique_arrays_before(keep, fixed, cliques, mu_all)
    muS = math.fsum(float(m) for m in mu_all)
    muS = muS * (1.0 + 2.0 * cover._U) if muS > 0 else 0.0
    gK = cover._gamma(int(mu.size) + 4)
    W = -(-n // 64)
    status, nodes, upper, lowest, path = cover._cover(
        n, W, rows, size, lo, up, tlo, pisum, gptr, gcols, S0, absA0, sm, k_rem, int(Q), float(best_up), g2,
        int(node_limit), unc, P0, R0, T0, kptr, kmem, mu, gkptr, gk, float(muS), gK, has_shift, prog, rel, ab)
    found = keep[path[path >= 0]]
    if found.size and fixed.size:
        found = np.concatenate([fixed, found])
    return CoverSearch("node_limit" if status else "proved", found, float(upper),
                       float(min(gap_target(float(upper), rel, ab), lowest)), int(nodes))


def _both(*args, **kw):
    """The search and the search as it was, on the same arguments, each with its own progress array."""
    p_new, p_old = cover.new_progress(), cover.new_progress()
    new = cover.search(*args, progress=p_new, **kw)
    real = cover._search
    cover._search = _search_before
    try:
        old = cover.search(*args, progress=p_old, **kw)
    finally:
        cover._search = real
    return new, old, p_new, p_old


def _same(new, old, p_new=None, p_old=None):
    """Two results equal in every field, and the two progress arrays equal entry for entry."""
    assert new.status == old.status, (new, old)
    assert new.rows.dtype == old.rows.dtype and np.array_equal(new.rows, old.rows), (new, old)
    assert new.upper == old.upper or (math.isnan(new.upper) and math.isnan(old.upper)), (new, old)
    assert new.lower == old.lower or (math.isnan(new.lower) and math.isnan(old.lower)), (new, old)
    assert new.nodes == old.nodes, (new, old)
    assert (new.stage, new.work, new.widened) == (old.stage, old.work, old.widened)
    if p_new is not None:
        assert np.array_equal(p_new, p_old, equal_nan=True), (p_new, p_old)


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _setup(seed, n, Q, min_pairs=1, T=12):
    Y = _panel(seed, n, T)
    pool = columns.score_columns(np.arange(n), Y, Q)
    k = columns.min_groups(n, Q, min_pairs)
    return pool, k, columns.root_lp(pool, k)


def _by_hand(n, groups, cost=None, width=4):
    """A pool of the listed groups (tuples of units) over n units, and duals that are all 0: reduced costs are the
    costs, so the search's order within a unit is the order of ``cost``."""
    members = np.full((len(groups), width), -1, dtype=np.int64)
    for j, g in enumerate(groups):
        members[j, :len(g)] = sorted(g)
    c = np.arange(1.0, len(groups) + 1.0) if cost is None else np.asarray(cost, dtype=float)
    pool = columns.ColumnPool(np.arange(n), members, c.copy(), np.zeros(len(groups), dtype=np.int64), True, c.copy(),
                              c.copy())
    return pool, columns._Duals(np.zeros(n), 0.0, c.copy())


def _kernel_and_lists_forbidden(monkeypatch):
    """Neither the kernel nor the list builder may be entered. ``test_the_search_sorts_the_costs_stably`` holds that
    the search builds its lists through ``cover._lists``, so forbidding that name forbids the lists."""
    def no(*a, **kw):
        raise AssertionError("a search given no node built its lists or ran its kernel")
    monkeypatch.setattr(cover, "_cover", no)
    monkeypatch.setattr(cover, "_lists", no, raising=False)


# --- the lists ------------------------------------------------------------------------------------------------------

def _random_rows(rng, groups, n, width):
    rows = np.full((groups, width), -1, dtype=np.int64)
    for j in range(groups):
        size = int(rng.integers(1, min(width, n) + 1))
        rows[j, :size] = np.sort(rng.choice(n, size=size, replace=False))
    return rows


def test_smoke_the_lists_are_the_lexicographic_sorts():
    """Each unit's groups cheapest first, in the two arrays the kernel reads, on an arm's own groups and costs."""
    pool, k, root = _setup(3, 12, 2)
    rows = np.ascontiguousarray(pool.members, dtype=np.int64)
    lo = np.ascontiguousarray(pool.cost_lo, dtype=float)
    gptr, gcols = cover._lists(rows, np.argsort(lo, kind="stable"), 12)
    ref = _lex(rows, lo, 12)
    assert gptr.dtype == np.int64 and gcols.dtype == np.int64
    assert np.array_equal(gptr, ref[0]) and np.array_equal(gcols, ref[1])
    for u in range(12):                                   # the invariant itself, not only the reference
        mine = gcols[gptr[u]:gptr[u + 1]]
        assert all((rows[j] == u).any() for j in mine) and np.all(np.diff(lo[mine]) >= 0)
    assert gptr[0] == 0 and gptr[-1] == (rows >= 0).sum()


def test_groups_of_equal_cost_stay_in_pool_order_within_a_unit():
    """Ties: the lexicographic sort kept groups of equal cost in the order of their rows. The pass appends in the
    order it is given, so with the stable order of the costs the lists are the same; given another order of the tied
    groups they are not, which is what a sort that is not stable would hand it."""
    rng = np.random.default_rng(5)
    rows = _random_rows(rng, 600, 9, 4)
    lo = rng.integers(0, 2, 600).astype(float)            # two values: every list is two long runs of ties
    ref = _lex(rows, lo, 9)
    out = cover._lists(rows, np.argsort(lo, kind="stable"), 9)
    assert np.array_equal(out[0], ref[0]) and np.array_equal(out[1], ref[1])
    back = np.argsort(lo[::-1], kind="stable")
    reverse_ties = (599 - back)                            # the same costs ascending, ties in descending row order
    assert np.all(np.diff(lo[reverse_ties]) >= 0)
    other = cover._lists(rows, reverse_ties, 9)
    assert np.array_equal(other[0], ref[0]) and not np.array_equal(other[1], ref[1])


def test_the_search_sorts_the_costs_stably(monkeypatch):
    """The search builds its lists once, through ``cover._lists``, and hands it the stable order: on a pool of two
    cost values the lists its kernel receives are the lexicographic sort's."""
    rng = np.random.default_rng(6)
    n = 10
    groups = [tuple(int(u) for u in rng.choice(n, size=2, replace=False)) for _ in range(500)]
    pool, duals = _by_hand(n, groups, cost=rng.integers(1, 3, 500).astype(float), width=2)
    seen, built = [], []
    real, real_lists = cover._cover, cover._lists

    def spy(*args):
        seen.append((args[2], args[4], args[8], args[9]))
        return real(*args)

    def spy_lists(*args):
        out = real_lists(*args)
        built.append(out)
        return out

    monkeypatch.setattr(cover, "_cover", spy)
    monkeypatch.setattr(cover, "_lists", spy_lists)
    cover.search(pool, duals, np.arange(500), 1, 1, np.inf, 50)
    (rows, lo, gptr, gcols), = seen
    (made,) = built
    assert made[0] is gptr and made[1] is gcols
    ref = _lex(rows, lo, n)
    assert np.array_equal(gptr, ref[0]) and np.array_equal(gcols, ref[1])


def test_a_unit_in_no_group_has_an_empty_list():
    """Edge: units 0 and 3 are in no group; their lists are empty and the others' are whole."""
    rows = np.array([[1, 2, -1], [2, 4, -1], [1, 4, 5]], dtype=np.int64)
    gptr, gcols = cover._lists(rows, np.array([2, 0, 1], dtype=np.int64), 6)
    assert gptr.tolist() == [0, 0, 2, 4, 4, 6, 7]
    assert gcols.tolist() == [2, 0, 0, 1, 2, 1, 2]


def test_one_group_and_no_group():
    """Edge: a single group lists itself under each of its units, and no group gives empty lists of the right shape."""
    gptr, gcols = cover._lists(np.array([[0, 1]], dtype=np.int64), np.array([0], dtype=np.int64), 2)
    assert gptr.tolist() == [0, 1, 2] and gcols.tolist() == [0, 0]
    gptr, gcols = cover._lists(np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.int64), 3)
    assert gptr.tolist() == [0, 0, 0, 0] and gcols.size == 0 and gcols.dtype == np.int64


def test_signed_zeros_and_infinite_costs_order_as_the_lexicographic_sort():
    """Edge: -0.0 and 0.0 tie, and infinite costs sort to the ends, as the lexicographic sort has them."""
    rng = np.random.default_rng(8)
    rows = _random_rows(rng, 200, 7, 4)
    lo = rng.choice(np.array([-np.inf, -1.0, -0.0, 0.0, 2.5, np.inf]), size=200)
    ref = _lex(rows, lo, 7)
    out = cover._lists(rows, np.argsort(lo, kind="stable"), 7)
    assert np.array_equal(out[0], ref[0]) and np.array_equal(out[1], ref[1])


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10**6), n=st.integers(1, 70), width=st.integers(1, 6), groups=st.integers(0, 300),
       values=st.sampled_from([1, 2, 5, 10**6]))
def test_property_the_lists_are_the_lexicographic_sorts(seed, n, width, groups, values):
    """Property: over group counts (none included), widths, unit counts past one mask word and costs from all tied
    to all distinct, the lists are the lexicographic sort's, entry for entry."""
    rng = np.random.default_rng(seed)
    rows = _random_rows(rng, groups, n, width)
    lo = rng.integers(0, values, groups).astype(float) - 0.5 * values
    ref = _lex(rows, lo, n)
    out = cover._lists(rows, np.argsort(lo, kind="stable"), n)
    assert np.array_equal(out[0], ref[0]) and np.array_equal(out[1], ref[1])


# --- the search that may place no node ------------------------------------------------------------------------------

def test_smoke_a_search_given_no_node_stops_at_its_first_node():
    """Over an arm's groups every unit has a group and nothing is covered: the kernel places its first node and its
    limit stops it there, with no design, the incumbent bound returned and one node counted."""
    pool, k, root = _setup(4, 12, 2)
    new, old, p_new, p_old = _both(pool, root, np.arange(len(pool)), k, 2, np.inf, 0)
    _same(new, old, p_new, p_old)
    assert (new.status, new.rows.size, new.upper, new.lower, new.nodes) == ("node_limit", 0, np.inf, np.inf, 1)


def test_a_search_given_no_node_builds_no_lists_and_runs_no_kernel(monkeypatch):
    """The answer comes from the units' counts: the lists are not built and the kernel is not entered, at a limit of
    0 and below it."""
    pool, k, root = _setup(4, 12, 2)
    ref = [_both(pool, root, np.arange(len(pool)), k, 2, 123.0, limit)[1] for limit in (0, -1, -10**9)]
    _kernel_and_lists_forbidden(monkeypatch)
    for limit, old in zip((0, -1, -10**9), ref):
        _same(cover.search(pool, root, np.arange(len(pool)), k, 2, 123.0, limit), old)


def test_one_node_is_still_the_kernels_search(monkeypatch):
    """The closed form covers the limits below 1 only: with one node to place the kernel runs."""
    pool, k, root = _setup(4, 12, 2)
    new, old, p_new, p_old = _both(pool, root, np.arange(len(pool)), k, 2, np.inf, 1)
    _same(new, old, p_new, p_old)
    assert new.nodes == 2
    _kernel_and_lists_forbidden(monkeypatch)
    with pytest.raises(AssertionError, match="built its lists or ran its kernel"):
        cover.search(pool, root, np.arange(len(pool)), k, 2, np.inf, 1)


def test_no_node_and_a_unit_in_no_kept_group_is_proved():
    """A unit no kept group holds: the kernel ends before any node, proved, and so does the count."""
    pool, k, root = _setup(14, 8, 2)
    keep = np.flatnonzero(~(pool.members == 0).any(axis=1))
    for best in (np.inf, 50.0):
        new, old, p_new, p_old = _both(pool, root, keep, k, 2, best, 0)
        _same(new, old, p_new, p_old)
        assert (new.status, new.nodes, new.rows.size, new.upper, new.lower) == ("proved", 0, 0, best, best)


def test_no_node_and_every_group_of_the_unit_over_a_covered_unit_is_proved():
    """Units 4 and 5 are covered by the fixed group. Unit 0 has the fewest groups, one, and it meets unit 4: the
    kernel skips it, finds no other, and ends with no node, proved. Unit 1 has as few and a group that fits, so
    the answer turns on unit 0 being the first of the fewest."""
    groups = [(4, 5), (0, 4), (1, 2), (2, 3), (3, 5)]
    pool, duals = _by_hand(6, groups)
    new, old, p_new, p_old = _both(pool, duals, np.arange(1, 5), 2, 2, np.inf, 0, fixed=(0,))
    _same(new, old, p_new, p_old)
    assert (new.status, new.nodes, new.rows.size) == ("proved", 0, 0)
    # with units 0 and 1 exchanged the first of the fewest has the group that fits, and the limit stops the search
    groups = [(4, 5), (1, 4), (0, 2), (2, 3), (3, 5)]
    pool, duals = _by_hand(6, groups)
    new, old, p_new, p_old = _both(pool, duals, np.arange(1, 5), 2, 2, np.inf, 0, fixed=(0,))
    _same(new, old, p_new, p_old)
    assert (new.status, new.nodes, new.rows.size) == ("node_limit", 1, 0)


def test_no_node_counts_every_kept_group_of_a_unit_not_only_those_that_fit():
    """The kernel chooses its first unit by its count of kept groups, covered units or not. Unit 3 has three groups
    and none fits; unit 0 has two and both fit. The unit is 0, a node is placed and the limit stops the search. A
    count of the groups that fit would find unit 3 with none and call the search proved."""
    groups = [(4, 5), (0, 1), (0, 2), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5), (3, 4, 5)]
    pool, duals = _by_hand(6, groups)
    new, old, p_new, p_old = _both(pool, duals, np.arange(1, 10), 2, 2, np.inf, 0, fixed=(0,))
    _same(new, old, p_new, p_old)
    assert (new.status, new.nodes, new.rows.size) == ("node_limit", 1, 0)


def test_no_node_and_a_covered_unit_in_the_fewest_groups_is_passed_over():
    """Units 4 and 5 are covered by the fixed group and in no kept group, so their counts are 0, the lowest of all.
    The first unit is chosen among the uncovered ones, each of which has a group that fits: a node is placed and
    the limit stops the search. A choice over every unit would take unit 4, find no group and call it proved."""
    groups = [(4, 5), (0, 1), (0, 2), (1, 2), (2, 3), (0, 3), (1, 3)]
    pool, duals = _by_hand(6, groups)
    new, old, p_new, p_old = _both(pool, duals, np.arange(1, 7), 2, 2, np.inf, 0, fixed=(0,))
    _same(new, old, p_new, p_old)
    assert (new.status, new.nodes, new.rows.size) == ("node_limit", 1, 0)


def test_no_node_under_a_gap_returns_the_incumbents_target():
    """The lower bound a proved search with no design returns is the incumbent's gap target, with the relative and
    the absolute gap, as the kernel's is."""
    pool, k, root = _setup(14, 8, 2)
    keep = np.flatnonzero(~(pool.members == 0).any(axis=1))
    for rel, ab in ((0.1, 0.0), (0.0, 7.0), (0.1, 7.0)):
        new, old, p_new, p_old = _both(pool, root, keep, k, 2, 50.0, 0, rel_gap=rel, abs_gap=ab)
        _same(new, old, p_new, p_old)
        assert new.status == "proved" and new.lower == gap_target(50.0, rel, ab) < 50.0


def test_no_node_keeps_the_answers_that_need_no_kernel():
    """Edge: the two answers the search gave before any list was built are unchanged at a limit of 0: fixed groups
    that are the whole design, and no kept group."""
    pool, k, root = _setup(4, 4, 1)
    pair = np.flatnonzero((pool.members[:, 0] == 0) & (pool.members[:, 1] == 1))
    rest = np.flatnonzero((pool.members[:, 0] == 2) & (pool.members[:, 1] == 3))
    fixed = (int(pair[0]), int(rest[0]))
    for keep in (np.arange(len(pool)), np.zeros(0, dtype=np.int64)):
        new, old, p_new, p_old = _both(pool, root, keep, 2, 1, np.inf, 0, fixed=fixed)
        _same(new, old, p_new, p_old)
        assert new.status == "proved" and np.array_equal(new.rows, np.asarray(fixed))
    new, old, p_new, p_old = _both(pool, root, np.zeros(0, dtype=np.int64), 2, 1, np.inf, 0)
    _same(new, old, p_new, p_old)
    assert (new.status, new.nodes, new.rows.size) == ("proved", 0, 0)


def test_no_node_with_clique_duals_and_shifted_costs():
    """The duals of the LP with clique cuts and its shifted costs change what a node is pruned against, and no node
    is bounded: the answer is the one the kernel gives on those duals."""
    pool, k, root = _setup(7, 16, 2, T=20)
    keep = np.arange(len(pool))
    cliques = columns._separate_cliques(pool, keep, k)
    duals, _, _ = columns._residual_lp(pool, keep, np.arange(16), k, cliques)
    assert len(cliques) > 0 and duals.cost_lo is not None
    new, old, p_new, p_old = _both(pool, duals, keep, k, 2, np.inf, 0)
    _same(new, old, p_new, p_old)
    assert (new.status, new.nodes) == ("node_limit", 1)


def test_no_node_past_64_units():
    """Edge: at 66 units the kernel's uncovered set spans two words; the counts read every unit."""
    rng = np.random.default_rng(16)
    base = rng.normal(size=(33, 8)).cumsum(axis=1) * 10.0
    Y = np.repeat(base, 2, axis=0) + rng.normal(scale=1e-3, size=(66, 8))
    pool = columns.score_columns(np.arange(66), Y, 1)
    k = columns.min_groups(66, 1, 1)
    root = columns.root_lp(pool, k)
    for keep in (np.arange(len(pool)), np.flatnonzero(~(pool.members == 65).any(axis=1))):
        new, old, p_new, p_old = _both(pool, root, keep, k, 1, np.inf, 0)
        _same(new, old, p_new, p_old)
    assert (new.status, new.nodes) == ("proved", 0)


def test_no_node_still_checks_its_arguments():
    """Failure: a search given no node checks the gap and the progress array before it answers, as any search."""
    pool, k, root = _setup(4, 8, 2)
    keep = np.arange(len(pool))
    with pytest.raises(MlsynthConfigError, match="rel_gap"):
        cover.search(pool, root, keep, k, 2, np.inf, 0, rel_gap=-0.1)
    with pytest.raises(MlsynthConfigError, match="abs_gap"):
        cover.search(pool, root, keep, k, 2, np.inf, 0, abs_gap=float("nan"))
    with pytest.raises(MlsynthConfigError, match="progress"):
        cover.search(pool, root, keep, k, 2, np.inf, 0, progress=np.zeros(3))


def test_no_node_adds_its_node_to_the_progress_total():
    """State across calls: two searches into one progress array, the second with no node, leave the total at the sum
    of their nodes, the count of searches at 2 and the done flag set."""
    pool, k, root = _setup(4, 10, 2)
    keep = np.arange(len(pool))
    prog = cover.new_progress()
    first = cover.search(pool, root, keep, k, 2, np.inf, 25, progress=prog)
    second = cover.search(pool, root, keep, k, 2, np.inf, 0, progress=prog)
    assert (second.status, second.nodes) == ("node_limit", 1)
    assert prog[cover.P_TOTAL] == first.nodes + 1 and prog[cover.P_SEARCHES] == 2.0
    assert prog[cover.P_NODES] == 1.0 and prog[cover.P_DONE] == 1.0 and prog[cover.P_INCUMBENT] == np.inf


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), Q=st.sampled_from([1, 2, 3]), n=st.integers(3, 14),
       window=st.sampled_from(["all", "small", "random", "none"]),
       cap=st.sampled_from([-10**9, -1, 0, 1, 2, 5, 50, 2000, 10**7]),
       incumbent=st.sampled_from(["none", "above", "below"]), rel=st.sampled_from([0.0, 0.01, 0.2]),
       ab=st.sampled_from([0.0, 0.5]), duals=st.sampled_from(["root", "cliques", "shift"]),
       fix=st.sampled_from(["no", "disjoint", "overlapping"]))
def test_property_the_search_is_the_search_as_it_was(seed, Q, n, window, cap, incumbent, rel, ab, duals, fix):
    """Property: over arms, windows (an empty one included), node limits below, at and above 0, incumbents, relative
    and absolute gaps, duals with cliques and shifted costs, and a fixed group with the kept groups disjoint from it
    or not, the search returns what it returned before the change, field for field, and leaves the same progress
    array."""
    if Q == 3:
        n = min(n, 10)
    if Q == 1 and n % 2:
        n += 1
    pool, k, root = _setup(seed, n, Q, T=14)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(pool))
    fixed = ()
    units = np.arange(n)
    if fix != "no" and k >= 2:
        j = int(rng.integers(len(pool)))
        mem = set(int(p) for p in pool.members[j][pool.members[j] >= 0])
        if n - len(mem) >= 2:
            fixed = (j,)
            units = np.array([u for u in range(n) if u not in mem], dtype=np.int64)
            if fix == "disjoint":
                rows = np.array([r for r in rows if not (set(int(p) for p in pool.members[r][pool.members[r] >= 0])
                                                           & mem)], dtype=np.int64)
            else:
                rows = rows[rows != j]
    if window == "small" and rows.size > 4:
        rc = np.asarray(root.reduced_costs)[rows]
        rows = rows[rc <= np.partition(rc, min(rows.size - 1, 4 * n))[min(rows.size - 1, 4 * n)]]
    elif window == "random" and rows.size > 4:
        rows = np.sort(rng.choice(rows, size=max(rows.size // 2, 1), replace=False))
    elif window == "none":
        rows = rows[:0]
    kk = max(k - len(fixed), 1)
    use = root
    if duals == "cliques" and rows.size and fix != "overlapping":
        cl = columns._separate_cliques(pool, rows, kk)
        out = columns._residual_lp(pool, rows, units, kk, cl)
        use = out[0] if out is not None else root
    elif duals == "shift":
        use = columns._Duals(np.asarray(root.pi, dtype=float), float(root.sigma), np.asarray(root.reduced_costs),
                             cost_lo=np.array(pool.cost_lo, copy=True))
    best = np.inf
    if incumbent != "none":
        full = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**6)
        if full.rows.size:
            best = full.upper * (1.05 if incumbent == "above" else 0.999)
    new, old, p_new, p_old = _both(pool, use, rows, k, Q, best, cap, fixed=fixed, rel_gap=rel, abs_gap=ab)
    _same(new, old, p_new, p_old)
    if cap < 1 and rows.size and len(units):
        assert new.rows.size == 0 and new.nodes in (0, 1) and new.upper == best
        assert (new.status == "node_limit") == (new.nodes == 1)


# --- the clique arrays -----------------------------------------------------------------------------------------------

class _NoWalk(np.ndarray):
    """Kept rows that refuse to be read one by one from Python."""

    def __iter__(self):
        raise AssertionError("the kept rows were walked one by one")


def _same_arrays(new, old):
    assert len(new) == len(old) == 5
    for a, b in zip(new, old):
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), (new, old)


_NONE = np.zeros(0, dtype=np.int64)


def test_smoke_the_clique_arrays_of_an_arm_are_the_loops():
    """The cliques an arm's LP separates, with and without a fixed group: the five arrays are the loop's."""
    pool, k, root = _setup(7, 16, 2, T=20)
    keep = np.arange(len(pool))
    cliques = columns._separate_cliques(pool, keep, k)
    duals, _, _ = columns._residual_lp(pool, keep, np.arange(16), k, cliques)
    assert len(duals.cliques) > 0
    member = int(np.asarray(duals.cliques[0]).ravel()[0])
    for fixed in (_NONE, np.array([member], dtype=np.int64)):
        new = cover._clique_arrays(keep, fixed, duals.cliques, duals.mu)
        _same_arrays(new, _clique_arrays_before(keep, fixed, duals.cliques, duals.mu))
    assert new[0].size - 1 < len(duals.cliques)             # the clique holding the fixed group is not credited


def test_with_no_clique_the_arrays_are_the_empty_ones_and_the_kept_rows_are_not_walked():
    """Edge: no clique, or every clique holding a fixed group. The arrays are the empty ones, each row's list of
    cliques is empty, and the kept rows are not read one by one: a search over millions of groups pays nothing for
    cliques it does not have."""
    keep = np.arange(50, dtype=np.int64)
    for fixed, cliques, mu in ((_NONE, (), np.zeros(0)), (np.array([3], dtype=np.int64), ((3, 4), (9, 3)),
                                                          np.array([0.5, 0.25]))):
        kptr, kmem, mus, gkptr, gk = cover._clique_arrays(keep.view(_NoWalk), fixed, cliques, mu)
        assert kptr.tolist() == [0] and kmem.size == 0 and mus.size == 0 and gk.size == 0
        assert gkptr.shape == (51,) and not gkptr.any()
        _same_arrays((kptr, kmem, mus, gkptr, gk), _clique_arrays_before(keep, fixed, cliques, mu))


def test_credited_cliques_are_placed_without_walking_the_kept_rows():
    """With cliques to credit the members are looked up in the kept rows, which are still not read one by one."""
    keep = np.arange(0, 400, 2, dtype=np.int64)
    cliques = ((10, 20, 31, 398), (0, 2, 4), (7, 9), ())
    mu = np.array([0.5, 0.125, 2.0, 1.0])
    new = cover._clique_arrays(keep.view(_NoWalk), _NONE, cliques, mu)
    _same_arrays(new, _clique_arrays_before(keep, _NONE, cliques, mu))
    kptr, kmem, mus, gkptr, gk = new
    assert kptr.tolist() == [0, 3, 6, 6, 6] and kmem.tolist() == [5, 10, 199, 0, 1, 2]
    assert mus.tolist() == [0.5, 0.125, 2.0, 1.0]           # a clique with no kept member keeps its dual
    assert gk.tolist() == [1, 1, 1, 0, 0, 0] and gkptr[1] == 1 and gkptr[-1] == 6


def test_kept_rows_out_of_order_and_repeated_are_placed_as_the_loop_placed_them():
    """Edge: the kept rows in no order, one of them twice. A member is placed at its row's last position, as the
    loop's dictionary had it, and a clique that names a row twice lists it twice."""
    keep = np.array([9, 3, 7, 3, 12, 0], dtype=np.int64)
    cliques = ((3, 12, 5), (0, 9), (3, 3), (), (12, 7, 9, 0))
    mu = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    new = cover._clique_arrays(keep, _NONE, cliques, mu)
    _same_arrays(new, _clique_arrays_before(keep, _NONE, cliques, mu))
    assert new[1].tolist() == [3, 4, 5, 0, 3, 3, 4, 2, 0, 5]


def test_more_duals_than_cliques_and_fewer():
    """Edge: the cliques and their duals are read in pairs, to the end of the shorter, as the loop read them."""
    keep = np.arange(12, dtype=np.int64)
    cliques = ((0, 1), (2, 3), (4, 5))
    for mu in (np.array([1.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.zeros(0)):
        _same_arrays(cover._clique_arrays(keep, _NONE, cliques, mu), _clique_arrays_before(keep, _NONE, cliques, mu))


def test_no_kept_row():
    """Edge: no kept row. The search answers before it asks for the arrays; asked directly, they are the loop's."""
    for cliques, mu in (((), np.zeros(0)), (((1, 2), (3,)), np.array([1.0, 2.0]))):
        _same_arrays(cover._clique_arrays(_NONE, _NONE, cliques, mu), _clique_arrays_before(_NONE, _NONE, cliques, mu))


@settings(max_examples=300, deadline=None)
@given(seed=st.integers(0, 10**6), rows=st.integers(0, 60), span=st.integers(1, 80), count=st.integers(0, 8),
       order=st.sampled_from(["ascending", "shuffled", "repeats"]), fix=st.integers(0, 3),
       duals=st.sampled_from(["as many", "fewer", "more"]))
def test_property_the_clique_arrays_are_the_loops(seed, rows, span, count, order, fix, duals):
    """Property: over kept rows ascending, shuffled and with repeats (none included), cliques of rows kept and not
    kept, empty and with a row named twice, fixed groups inside and outside the cliques, and duals fewer and more
    than the cliques, the five arrays are the loop's, with its dtypes and shapes."""
    rng = np.random.default_rng(seed)
    if order == "repeats":
        keep = rng.integers(0, span, size=rows)
    else:
        keep = np.sort(rng.choice(span, size=min(rows, span), replace=False))
        if order == "shuffled":
            rng.shuffle(keep)
    keep = keep.astype(np.int64)
    cliques = tuple(tuple(int(j) for j in rng.integers(0, span + 5, size=int(rng.integers(0, 6))))
                    for _ in range(count))
    fixed = rng.integers(0, span + 5, size=fix).astype(np.int64)
    m = {"as many": count, "fewer": max(count - 2, 0), "more": count + 2}[duals]
    mu = rng.uniform(0.0, 3.0, size=m)
    _same_arrays(cover._clique_arrays(keep, fixed, cliques, mu), _clique_arrays_before(keep, fixed, cliques, mu))


# --- the first node, read off the counts ----------------------------------------------------------------------------

def test_the_first_node_of_a_few_groups():
    """Unit: the step itself. Units 0..3, nothing covered: every unit has a group, so a node is placed. Without the
    groups of unit 3 the search ends at its root. With unit 1 covered, unit 0's one group meets it and unit 0 is the
    first of the fewest, so no node is placed. With every unit covered there is nothing to branch on."""
    members = np.array([[0, 1, -1], [1, 2, -1], [2, 3, -1], [1, 2, 3]], dtype=np.int64)
    every = np.arange(4, dtype=np.int64)
    open_all = np.ones(4, dtype=np.bool_)
    assert cover._first_node(members, every, open_all) == 1
    assert cover._first_node(members, np.array([0, 1], dtype=np.int64), open_all) == 0
    assert cover._first_node(members, every, np.array([True, False, True, True])) == 0
    assert cover._first_node(members, every, np.zeros(4, dtype=np.bool_)) == 0
    assert cover._first_node(members, np.array([2, 2, 0, 1], dtype=np.int64), open_all) == 1     # rows in any order


# --- the callers ----------------------------------------------------------------------------------------------------

def _with_the_search_as_it_was(run):
    real = cover._search
    cover._search = _search_before
    try:
        return run()
    finally:
        cover._search = real


@pytest.mark.parametrize("seed, n, Q", [(0, 12, 2), (1, 14, 2), (2, 10, 3), (3, 12, 1)])
def test_the_stage_before_the_proof_returns_what_it_returned(seed, n, Q):
    """``columns._search`` at a node limit of 0, the stage every exact solve runs: the start design's windows (each
    a search with its lists), then the search given no node. Its status, design, bound, nodes and kept count are the
    ones it returned with the search as it was."""
    pool, k, root = _setup(seed, n, Q)
    new = columns._search(pool, root, k, Q, 0)
    old = _with_the_search_as_it_was(lambda: columns._search(pool, root, k, Q, 0))
    assert new["search"] == old["search"] == "node_limit"
    assert np.array_equal(new["rows"], old["rows"]) and new["rows"].size
    assert (new["lower"], new["nodes"], new["kept"]) == (old["lower"], old["nodes"], old["kept"])


@pytest.mark.parametrize("seed, n, Q", [(0, 12, 2), (5, 10, 3)])
def test_the_exact_solve_returns_what_it_returned(seed, n, Q):
    """End to end on the stored path: the design and every diagnostic but the seconds are the ones the solve
    returned with the search as it was."""
    Y = _panel(seed, n)

    def run():
        chosen, d = columns.solve_exact(np.arange(n), Y, Q)
        return chosen, d

    new, d_new = run()
    old, d_old = _with_the_search_as_it_was(run)
    assert [sorted(np.asarray(g["members"]).ravel().tolist()) for g in new] == [
        sorted(np.asarray(g["members"]).ravel().tolist()) for g in old]
    skip = {key for key in d_new if "seconds" in key}
    assert skip and {key: v for key, v in d_new.items() if key not in skip} == {
        key: v for key, v in d_old.items() if key not in skip}
