"""The covered-set table of the volume tree (:mod:`mlsynth.utils.pangeo_helpers.vtree`).

A design's cost is a sum over its groups, so two partial designs that cover the same units with the same number of
groups have the same completions, and the dearer one needs no search: each of its completions costs at least the
same completion of the cheaper one, which the tree has already searched (depth first, an earlier path's subtree is
closed before a later path is placed). The tree keeps, for each covered set and depth it has placed, the least
rigorous upper bound on a path's cost that reached it, and cuts a placement whose rigorous lower bound reaches that.
The tests hold the table to that claim: hand arms on which the cut is known placement by placement (the depth in the
key, the upper bound in the comparison, the cheapest bound kept, growth and the size cap); two-word keys; the
rounding of both bounds against exact rational arithmetic on ill-conditioned terms; and, over arms, incumbents,
gaps, caps and ill-conditioned pools, the same answers as the tree without the table.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, vtree


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q, min_pairs=1):
    pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
    k = columns.min_groups(n, Q, min_pairs)
    return pool, columns.root_lp(pool, k), k


def _plain_optimum(pool, root, k, Q):
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9)
    assert res.status == "proved"
    return float(pool.cost[res.rows].sum())


def _assert_cover(pool, rows, n, k):
    units = sorted(int(u) for j in rows for u in pool.members[j] if u >= 0)
    assert units == list(range(n)), "the design covers every unit exactly once"
    assert len(rows) >= k


def _close(a, b):
    return a == pytest.approx(b, rel=1e-9, abs=1e-12)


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
    """Zero multipliers, held by taking no volume steps: every group's reduced cost is its lower cost."""
    class Root:
        pass
    root = Root()
    root.pi, root.sigma = np.zeros(n), 0.0
    return root


def _run(pool, k, n, **kw):
    return vtree.search(pool, _held(n), np.arange(len(pool)), k, np.inf, 10**6, iterations=0, fix=False, **kw)


_REST = [(4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7)]

# Units 0-3 are covered at depth 2 by three pairs of pairs, tried in this order (by lower cost at zero multipliers):
# P1 = (0, 1) + (2, 3) at [2, 4], P2 = (0, 2) + (1, 3) at [3, 5], P3 = (0, 3) + (1, 2) at [4.5, 4.5]. Units 4-7
# follow by their six pairs at [0, 5]: three designs and six placements under each path. P2's lower bound 3 is below
# P1's upper bound 4, so P2 is searched, and its upper bound 5 leaves the entry at 4; P3's lower bound 4.5 reaches 4,
# so P3 is cut when its second pair is placed. No design under P2 or P3 beats P1's first (4 + 10), and none of them
# reaches the bound's target. Without the table: 3 + 3 + 3 * 6 = 24 placements; with it, 3 + 3 + 2 * 6 = 18.
_THREE = ([(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)] + _REST,
          [1.0, 1.0, 1.5, 1.5, 2.25, 2.25] + [0.0] * 6,
          [3.0, 1.0, 2.5, 2.5, 2.25, 2.25] + [5.0] * 6)
_THREE_DESIGN = [0, 1, 6, 11]

# P1 = (0, 1) + (2, 3) at [2, 4] is tried first; P2 = (0, 2) + (1, 3) at [3, 3]. P2's lower bound 3 is below P1's
# upper bound 4, so P2 is searched, and its designs (upper bound 3) are the cheapest. Compared with P1's lower bound
# 2, P2 would be cut and P1's design returned at 4.
_WIDE = ([(0, 1), (2, 3), (0, 2), (1, 3)] + _REST, [1.0, 1.0, 1.5, 1.5] + [0.0] * 6, [3.0, 1.0, 1.5, 1.5] + [0.0] * 6)

# At least four groups. (0, 1, 2, 3) at 1 covers units 0-3 in one group and is tried first; (0, 1) + (2, 3) at 4
# covers them in two. Only the second path reaches four groups: (0, 1), (2, 3), (4, 5), (6, 7) at 8, in nine
# placements. Keyed on the covered set alone, the second path would meet the first one's entry (1 <= 4) and be cut,
# leaving no design.
_DEPTH = ([(0, 1, 2, 3), (0, 1), (2, 3), (4, 5, 6, 7), (4, 5), (6, 7)], [1.0, 2.0, 2.0, 1.0, 2.0, 2.0],
          [1.0, 2.0, 2.0, 1.0, 2.0, 2.0])


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_the_table_proves_the_same_optimum_in_fewer_placements():
    """Smoke: on a 12-unit Q = 2 arm from no incumbent, with the root's multipliers held and no fixing, the tree with
    its table proves the optimum the tree without it proves, placing fewer groups."""
    pool, root, k = _arm(1, 12, 2)
    kw = dict(iterations=0, fix=False)
    on = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**7, **kw)
    off = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**7, table_entries=0, **kw)
    assert on.status == off.status == "proved"
    _assert_cover(pool, on.rows, 12, k)
    assert _close(float(pool.cost[on.rows].sum()), float(pool.cost[off.rows].sum()))
    assert 0 < on.nodes < off.nodes


# --- unit ---------------------------------------------------------------------------------------------------------

def test_a_set_reached_again_at_no_lower_cost_is_cut():
    """Unit: P3 is cut at its second pair and its six placements below are not made; P2 is searched."""
    pool = _pool(*_THREE, 8)
    on, off = _run(pool, 1, 8), _run(pool, 1, 8, table_entries=0)
    assert on.status == off.status == "proved"
    assert (on.nodes, off.nodes) == (18, 24)
    assert sorted(on.rows.tolist()) == sorted(off.rows.tolist()) == _THREE_DESIGN
    assert on.upper == off.upper


def test_a_set_is_cut_only_at_the_upper_bound_it_was_reached_at():
    """Unit: P2 is searched although P1's lower bound is below its own, and its design (upper bound 3) is
    returned."""
    res = _run(_pool(*_WIDE, 8), 1, 8)
    assert res.status == "proved"
    assert sorted(res.rows.tolist()) == [2, 3, 4, 9]
    assert Fraction(res.upper) >= Fraction(3) and res.upper < 3.0 + 1e-9


def test_a_set_covered_in_fewer_groups_does_not_cut_a_deeper_path():
    """Unit: the key holds the depth, so the two-group path to units 0-3 is searched after the one-group path and
    reaches the only design with four groups."""
    res = _run(_pool(*_DEPTH, 8), 4, 8)
    assert res.status == "proved"
    assert sorted(res.rows.tolist()) == [1, 2, 4, 5]
    assert res.nodes == 9


def test_the_table_grows_without_losing_a_set(monkeypatch):
    """Unit: started at two slots, the table doubles four times on the three-path arm (seven sets) and still cuts
    P3."""
    monkeypatch.setattr(vtree, "TABLE_START", 2)
    assert _run(_pool(*_THREE, 8), 1, 8).nodes == 18


def test_the_default_size_is_the_modules(monkeypatch):
    """Unit: ``table_entries=None`` reads ``TABLE_ENTRIES`` when the search is called; 0 there switches the table
    off."""
    monkeypatch.setattr(vtree, "TABLE_ENTRIES", 0)
    assert _run(_pool(*_THREE, 8), 1, 8).nodes == 24


def _key(*words):
    return np.array(words, dtype=np.uint64)


def test_keys_that_differ_past_the_first_word_are_different_sets():
    """Unit: a slot matches only a key equal in every word and in its depth; probing from a held slot moves on to
    the next free one, and wraps around the table."""
    tkey = np.zeros((4, 2), dtype=np.uint64)
    tdep = np.zeros(4, dtype=np.int64)
    tkey[1], tdep[1] = _key(5, 1), 2
    assert vtree._probe(tkey, tdep, _key(5, 1), 2, 1) == 1
    assert vtree._probe(tkey, tdep, _key(5, 2), 2, 1) == 2, "the second word differs"
    assert vtree._probe(tkey, tdep, _key(5, 1), 3, 1) == 2, "the depth differs"
    tkey[2], tdep[2] = _key(5, 2), 2
    tkey[3], tdep[3] = _key(7, 7), 1
    assert vtree._probe(tkey, tdep, _key(9, 9), 2, 1) == 0
    assert vtree._probe(tkey, tdep, _key(7, 7), 1, 1) == 3


# --- edge ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("entries,nodes", [(0, 24), (1, 24), (2, 18)])
def test_the_table_holds_at_most_its_size(entries, nodes):
    """Edge: with room for one set the table holds units 0-1 at depth 1, which no later path reaches, and cuts
    nothing; with room for two it also holds units 0-3 at depth 2 and cuts P3; with none it is off."""
    assert _run(_pool(*_THREE, 8), 1, 8, table_entries=entries).nodes == nodes


def test_more_than_64_units_the_table_keys_two_words():
    """Edge: on a 70-unit pairs arm, whose covered sets take two 64-bit words, the table changes no answer and
    cuts placements."""
    n = 70
    pool, root, k = _arm(13, n, 1)
    on = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**7)
    off = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**7, table_entries=0)
    assert on.status == off.status == "proved"
    _assert_cover(pool, on.rows, n, k)
    assert _close(float(pool.cost[on.rows].sum()), float(pool.cost[off.rows].sum()))
    assert on.nodes <= off.nodes


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1, 2.5, True, "8", 2**40 + 1])
def test_a_malformed_table_size_is_refused(bad):
    pool, root, k = _arm(1, 6, 2)
    with pytest.raises(MlsynthConfigError, match="table_entries"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10, table_entries=bad)


# --- rounding -----------------------------------------------------------------------------------------------------

@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**6), m=st.integers(1, 40), level=st.sampled_from([1.0, 1e8, 1e12, 1e15]),
       spread=st.sampled_from([1e-9, 1e-3, 1.0]))
def test_property_a_paths_bounds_hold_its_exact_sum(seed, m, level, spread):
    """Property: summed left to right as the tree sums a path, the lower and upper bounds of m terms with large
    levels and small differences hold the terms' exact rational sum between them."""
    rng = np.random.default_rng(seed)
    x = np.abs(level * (1.0 + spread * rng.normal(size=m)))
    s = a = 0.0
    for v in x:
        s += v
        a += abs(v)
    exact = sum((Fraction(float(v)) for v in x), Fraction(0))
    assert Fraction(vtree._low(s, a, m)) <= exact <= Fraction(vtree._up(s, a, m))


# --- property -----------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(sets=st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3), st.integers(1, 3)), min_size=1, max_size=12,
                     unique=True),
       grows=st.integers(1, 3))
def test_property_growth_keeps_every_set_and_its_bound(sets, grows):
    """Property: sets keyed on two words and a depth, drawn from a few values so that many share a word, each go to
    their own slot, and after growing the table each is found with its bound, in a table twice the size per
    growth."""
    size = 32
    tkey = np.zeros((size, 2), dtype=np.uint64)
    tdep = np.zeros(size, dtype=np.int64)
    tval = np.zeros(size)
    slots = set()
    for i, (a, b, dd) in enumerate(sets):
        s = vtree._slot(tkey, tdep, _key(a, b), dd)
        assert tdep[s] == 0 and s not in slots
        slots.add(s)
        tkey[s], tdep[s], tval[s] = _key(a, b), dd, float(i)
    for _ in range(grows):
        tkey, tdep, tval = vtree._grow(tkey, tdep, tval)
    assert tdep.size == size * 2 ** grows and tkey.shape == (tdep.size, 2) and tval.size == tdep.size
    assert int((tdep > 0).sum()) == len(sets)
    for i, (a, b, dd) in enumerate(sets):
        s = vtree._slot(tkey, tdep, _key(a, b), dd)
        assert tdep[s] == dd and tkey[s].tolist() == [a, b] and tval[s] == float(i)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 13), Q=st.integers(2, 3), min_pairs=st.integers(1, 3),
       incumbent=st.sampled_from(["none", "optimum", "above", "below"]), fix=st.booleans(),
       iterations=st.sampled_from([0, 5, 50]), gap=st.sampled_from([(0.0, 0.0), (0.02, 0.0), (0.0, 0.5)]),
       entries=st.sampled_from([1, 3, 64, None]))
def test_property_the_table_changes_no_answer(seed, n, Q, min_pairs, incumbent, fix, iterations, gap, entries):
    """Property: over arms, cardinality rows, incumbents, fixing, step counts, gaps and table sizes, the tree with its
    table proves what the tree without it proves: no design when the incumbent is below the optimum or already within
    the gap of it, else a design at the optimum with no gap and within the gap with one, and a lower bound at most
    the optimum."""
    if not columns.feasible(n, Q, min_pairs):
        return
    pool, root, k = _arm(seed, n, Q, min_pairs)
    z = _plain_optimum(pool, root, k, Q)
    best = dict(none=np.inf, optimum=float(columns._up(Fraction(z) * (1 + Fraction(1, 10**9)))),
                above=1.3 * z + 1e-9, below=0.7 * z)[incumbent]
    kw = dict(fix=fix, iterations=iterations, rel_gap=gap[0], abs_gap=gap[1])
    keep = np.arange(len(pool))
    on = vtree.search(pool, root, keep, k, best, 10**7, table_entries=entries, **kw)
    off = vtree.search(pool, root, keep, k, best, 10**7, table_entries=0, **kw)
    for res in (on, off):
        assert res.status == "proved"
        assert res.lower <= z * (1 + 1e-12) + 1e-12
        if incumbent == "below":
            assert res.rows.size == 0
        if res.rows.size == 0:
            assert incumbent == "below" or (gap != (0.0, 0.0) and incumbent != "none")
            assert res.upper == best and cover.gap_target(best, gap[0], gap[1]) <= z * (1 + 1e-9) + 1e-9
            continue
        _assert_cover(pool, res.rows, n, k)
        c = float(pool.cost[res.rows].sum())
        assert c >= z * (1 - 1e-9) - 1e-12
        if gap == (0.0, 0.0):
            assert _close(c, z)
        else:
            assert cover.gap_target(res.upper, gap[0], gap[1]) <= z * (1 + 1e-9) + 1e-9


def _exact_min(groups, cost, n, k):
    """The least exact (rational) sum of ``cost`` over the exact covers of n units by ``groups`` with at least k
    groups."""
    by_unit = {i: [j for j, g in enumerate(groups) if min(g) == i] for i in range(n)}
    best = [None]

    def rec(unc, count, total):
        if not unc:
            if count >= k:
                best[0] = total if best[0] is None else min(best[0], total)
            return
        for j in by_unit[min(unc)]:
            if groups[j] <= unc:
                rec(unc - groups[j], count + 1, total + cost[j])

    rec(frozenset(range(n)), 0, Fraction(0))
    return best[0]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.sampled_from([5, 7, 8, 9]), level=st.sampled_from([1.0, 1e8, 1e15]),
       spread=st.sampled_from([1e-9, 1e-3]), width=st.sampled_from([0.0, 1e-12, 1e-4]),
       iterations=st.sampled_from([0, 5, 50]), share=st.sampled_from([0.0, 0.34]),
       gap=st.sampled_from([(0.0, 0.0), (1e-3, 0.0), (0.0, 1.0)]))
def test_property_on_ill_conditioned_pools_the_table_changes_no_answer(seed, n, level, spread, width, iterations,
                                                                      share, gap):
    """Property: on pools of every pair and triple whose costs are a large level times the group's size and differ by
    little (so every cover costs nearly the same, and the tree reaches the same units by many paths), with cost
    intervals from none to wide, cardinality rows and gaps, the tree with its table proves a lower bound at most the
    exact least lower cost of a cover, an upper bound at least its design's exact upper cost and within the gap of
    the exact least upper cost, and with no gap the upper bound the tree without the table proves, to rounding."""
    rng = np.random.default_rng(seed)
    groups = [frozenset(g) for size in (2, 3) for g in itertools.combinations(range(n), size)]
    lo = np.abs(level * np.array([len(g) for g in groups]) * (1.0 + spread * rng.random(len(groups))))
    up = np.maximum(lo * (1.0 + width * rng.random(len(groups))), lo)
    pool = _pool([sorted(g) for g in groups], lo, up, n)
    k = max(1, int(share * n))
    kw = dict(iterations=iterations, rel_gap=gap[0], abs_gap=gap[1])
    on = vtree.search(pool, _held(n), np.arange(len(pool)), k, np.inf, 10**7, **kw)
    off = vtree.search(pool, _held(n), np.arange(len(pool)), k, np.inf, 10**7, table_entries=0, **kw)
    zlo = _exact_min(groups, [Fraction(float(v)) for v in lo], n, k)
    zup = _exact_min(groups, [Fraction(float(v)) for v in up], n, k)
    for res in (on, off):
        assert res.status == "proved"
        _assert_cover(pool, res.rows, n, k)
        assert Fraction(res.lower) <= zlo
        assert Fraction(res.upper) >= sum((Fraction(float(up[j])) for j in res.rows), Fraction(0))
        assert cover.gap_target(res.upper, gap[0], gap[1]) <= float(zup) * (1 + 1e-12)
    if gap == (0.0, 0.0):
        assert on.upper == pytest.approx(off.upper, rel=1e-12, abs=0.0)
