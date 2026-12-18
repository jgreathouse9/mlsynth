"""The path budget of the volume tree (:func:`mlsynth.utils.pangeo_helpers.vtree.search`, ``budget``).

For multipliers :math:`\\pi` on the units and :math:`\\sigma \\ge 0` on the cardinality row, every exact cover x with
at least k groups costs at least :math:`L + \\sum_{G \\in x} \\max(\\bar c_G, 0)`, with :math:`\\bar c` the groups'
reduced costs and L the Lagrangian bound. So the groups of a path bring every design through them to at least L plus
the sum of their positive reduced costs. Given the pair (reduced costs, L) as ``budget``, the tree drops an open group
below a path when that sum with the group's own reaches the target, and skips a candidate whose path's sum alone
reaches it. The tests hold the budget to that claim:

- hand arms on which the groups it drops and the candidates it skips are known, with the nodes and the work counted;
- the rounding of both comparisons against exact rational arithmetic on ill-conditioned terms;
- unit sets of two words, and the rounds on threads;
- malformed budgets refused;
- over arms, incumbents, gaps, fixing and table sizes, the answers of the tree without the budget, with the budget a
  real root's, or any multipliers' on ill-conditioned pools.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, vtree

_U = Fraction(1, 2**53)


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


_ARMS = {}


def _arm(seed, n, Q, min_pairs=1):
    """A random-walk arm, its root LP and the least number of groups."""
    if (seed, n, Q, min_pairs) not in _ARMS:
        pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
        k = columns.min_groups(n, Q, min_pairs)
        _ARMS[(seed, n, Q, min_pairs)] = (pool, columns.root_lp(pool, k), k)
    return _ARMS[(seed, n, Q, min_pairs)]


def _optimum(pool, root, k):
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9)
    assert res.status == "proved"
    return float(pool.cost[res.rows].sum())


def _budget(root):
    return (root.reduced_costs, root.bound)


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
    """Zero multipliers, held by taking no volume steps: every group's reduced cost at a node is its lower cost, and
    a node's bound is the lower cost of its path."""
    class Root:
        pass
    root = Root()
    root.pi, root.sigma = np.zeros(n), 0.0
    return root


def _covers(groups, n, k):
    """Every exact cover of n units by ``groups`` (sets) with at least k groups, as lists of positions."""
    by_unit = {i: [j for j, g in enumerate(groups) if min(g) == i] for i in range(n)}
    out = []

    def rec(unc, chosen):
        if not unc:
            if len(chosen) >= k:
                out.append(list(chosen))
            return
        for j in by_unit[min(unc)]:
            if groups[j] <= unc:
                rec(unc - groups[j], chosen + [j])

    rec(frozenset(range(n)), [])
    return out


def _assert_valid(groups, lo, rc, base, n, k):
    """The budget's claim on a hand arm, in exact rationals: every cover's lower cost is at least the base plus the
    positive parts of its groups' reduced costs."""
    for x in _covers(groups, n, k):
        cost = sum((Fraction(float(lo[j])) for j in x), Fraction(0))
        assert cost >= Fraction(float(base)) + sum((max(Fraction(float(rc[j])), Fraction(0)) for j in x),
                                                   Fraction(0))


def _run(arm, best, **kw):
    groups, cost, n = arm[0], arm[1], arm[2]
    pool = _pool(groups, cost, cost, n)
    return vtree.search(pool, _held(n), np.arange(len(pool)), 1, best, 10**6, iterations=0, fix=False,
                        table_entries=0, **kw)


# Units 0-3 and their three designs, tried from unit 0 in order of lower cost: (0, 2) at 1 with (1, 3) at 5 (cost 6),
# (0, 1) at 2 with (2, 3) at 2 (cost 4, the optimum), (0, 3) at 4.5 with (1, 2) at 3 (cost 7.5). The budget is that
# of the multipliers 1 on every unit: reduced costs -1, 3, 0, 0, 2.5, 1 and bound 4 - 1 = 3. Below an incumbent at 4,
# (1, 3) is dropped from the list below (0, 2), since 3 + 0 + 3 reaches 4, and (0, 3) is skipped at the root, since
# 3 + 2.5 does. Without the budget the tree places (1, 3) and bounds the node below (0, 3).
_FOUR = ([(0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)], [1.0, 5.0, 2.0, 2.0, 4.5, 3.0], 4,
         np.array([-1.0, 3.0, 0.0, 0.0, 2.5, 1.0]), 3.0)

# One design: (0, 1) at 0.5, (2, 3) at 0.5 and (4, 5) at 2, each group's reduced cost 0.8 over a bound of 0. Below an
# incumbent at 2.2 the path (0, 1), (2, 3) reaches 1.6, and (4, 5) at 0.8 brings it to 2.4: it is dropped below the
# path, although neither (0, 1) nor (2, 3) alone with it reaches 2.2, and the path's lower cost, 1, is below it.
_CHAIN = ([(0, 1), (2, 3), (4, 5)], [0.5, 0.5, 2.0], 6, np.array([0.8, 0.8, 0.8]), 0.0)


def _forced(arm, pairs):
    """``arm`` moved to the units after 2 * ``pairs`` units covered by fixed pairs at cost 0 and reduced cost 0, which
    the tree places first (each unit of a pair is in one group)."""
    groups, cost, n, rc, base = arm
    shift = 2 * pairs
    fixed = [(2 * i, 2 * i + 1) for i in range(pairs)]
    return (fixed + [tuple(u + shift for u in g) for g in groups], [0.0] * pairs + list(cost), n + shift,
            np.concatenate([np.zeros(pairs), rc]), base)


def test_the_hand_budgets_hold_on_every_design():
    """The fixtures: each hand budget is a valid one, every design's cost at least its base plus its groups' positive
    reduced costs, in exact rationals."""
    for groups, cost, n, rc, base in (_FOUR, _CHAIN, _forced(_FOUR, 3)):
        _assert_valid([frozenset(g) for g in groups], cost, rc, base, n, 1)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_the_budget_proves_the_same_optimum_with_less_work():
    """Smoke: on a 16-unit Q = 2 arm, from an incumbent 2% above the optimum over the groups its upper bound cannot
    exclude, the tree with the root's budget proves the optimum the tree without it proves, with less work and no
    more nodes."""
    pool, root, k = _arm(2, 16, 2)
    z = _optimum(pool, root, k)
    best = 1.02 * z
    keep = np.flatnonzero(root.reduced_costs <= best - root.bound)
    on = vtree.search(pool, root, keep, k, best, 10**7, budget=_budget(root))
    off = vtree.search(pool, root, keep, k, best, 10**7)
    assert on.status == off.status == "proved"
    _assert_cover(pool, on.rows, 16, k)
    assert _close(float(pool.cost[on.rows].sum()), z)
    assert _close(float(pool.cost[off.rows].sum()), z)
    assert on.work < off.work
    assert on.nodes <= off.nodes


# --- unit ---------------------------------------------------------------------------------------------------------

def test_a_group_the_paths_budget_rules_out_is_not_placed_below_the_path():
    """Unit: below an incumbent at the optimum, (1, 3) is dropped from the list below (0, 2) and (0, 3) is skipped
    at the root: four placements in 26 group visits (the root bound in 12, two child lists of six, one node bounded
    in two), against five in 36 without the budget. Neither tree finds a design below the incumbent."""
    groups, cost, n, rc, base = _FOUR
    on = _run(_FOUR, 4.0, budget=(rc, base))
    off = _run(_FOUR, 4.0)
    assert on.status == off.status == "proved"
    assert (on.nodes, on.work) == (4, 26)
    assert (off.nodes, off.work) == (5, 36)
    assert on.rows.size == off.rows.size == 0
    assert on.upper == off.upper == 4.0


def test_a_candidate_whose_path_reaches_the_target_is_skipped_unbounded():
    """Unit: (0, 3) is skipped before its child list is scanned. Scanning the root's six groups for it and dropping
    (1, 2) would place the same four nodes in 32 visits."""
    groups, cost, n, rc, base = _FOUR
    assert _run(_FOUR, 4.0, budget=(rc, base)).work == 26


def test_the_paths_sum_is_carried_down_the_path():
    """Unit: (4, 5) is dropped below the path (0, 1), (2, 3), whose reduced costs with its own sum to 2.4 over the
    target 2.2, though its reduced cost with the last group's alone, 1.6, does not reach it: two placements against
    three without the budget."""
    groups, cost, n, rc, base = _CHAIN
    on = _run(_CHAIN, 2.2, budget=(rc, base))
    off = _run(_CHAIN, 2.2)
    assert on.status == off.status == "proved"
    assert (on.nodes, off.nodes) == (2, 3)
    assert on.rows.size == off.rows.size == 0


def test_a_negative_reduced_cost_on_the_path_lowers_no_budget():
    """Unit: (0, 2)'s reduced cost of -1 counts as 0 on its path (the bound already holds every negative reduced
    cost), so below an incumbent at 5.5, (1, 3) at 3 is dropped below it: 3 + 0 + 3 reaches 5.5, where 3 - 1 + 3 would
    not. The tree finds the optimum (0, 1), (2, 3) in four placements against five without the budget."""
    groups, cost, n, rc, base = _FOUR
    on = _run(_FOUR, 5.5, budget=(rc, base))
    off = _run(_FOUR, 5.5)
    assert on.status == off.status == "proved"
    assert sorted(on.rows.tolist()) == sorted(off.rows.tolist()) == [2, 3]
    assert (on.nodes, off.nodes) == (4, 5)


def test_the_budget_is_compared_with_the_gap_target():
    """Unit: with an absolute gap of 1 below an incumbent at 6, the target is 5, and (1, 3) is dropped below (0, 2)
    (3 + 0 + 3 reaches 5, not 6). The tree finds the optimum in four placements."""
    groups, cost, n, rc, base = _FOUR
    on = _run(_FOUR, 6.0, budget=(rc, base), abs_gap=1.0)
    assert on.status == "proved"
    assert sorted(on.rows.tolist()) == [2, 3]
    assert on.nodes == 4


def test_the_skip_compares_the_path_with_the_gap_target():
    """Unit: with an absolute gap of 3.5 below an incumbent at 6, the target is 2.5, under the base 3, so every
    candidate of the root is skipped unbounded: three placements in the root bound's 12 visits, and no design (the
    incumbent is within the gap of every design)."""
    groups, cost, n, rc, base = _FOUR
    res = _run(_FOUR, 6.0, budget=(rc, base), abs_gap=3.5)
    assert res.status == "proved"
    assert (res.nodes, res.work) == (3, 12)
    assert res.rows.size == 0


def test_the_base_is_part_of_the_budget():
    """Unit: with the base at 0 instead of 3, no path reaches the incumbent at 4 and the tree places what it places
    without the budget: the base is what lets the root's multipliers cut a path whose own groups are cheap."""
    groups, cost, n, rc, base = _FOUR
    weak = _run(_FOUR, 4.0, budget=(rc, 0.0))
    assert weak.nodes == _run(_FOUR, 4.0).nodes == 5


# --- edge ---------------------------------------------------------------------------------------------------------

def test_an_incumbent_under_the_base_skips_every_candidate_of_the_root():
    """Edge: below an incumbent at 2.9, under the base 3, every candidate of the root is skipped: three placements
    and no work past the root's bound (12 visits)."""
    groups, cost, n, rc, base = _FOUR
    res = _run(_FOUR, 2.9, budget=(rc, base))
    assert res.status == "proved"
    assert (res.nodes, res.work) == (3, 12)
    assert res.rows.size == 0


def test_a_budget_that_cuts_nothing_is_the_tree_without_it():
    """Edge: with no positive reduced cost and a base of -inf, no group is dropped and no candidate skipped: the same
    nodes, work, design and bounds as the tree without a budget, on a real arm with every default."""
    pool, root, k = _arm(3, 14, 2)
    keep = np.arange(len(pool))
    none = (np.full(len(pool), -1.0), -np.inf)
    on = vtree.search(pool, root, keep, k, np.inf, 10**7, budget=none)
    off = vtree.search(pool, root, keep, k, np.inf, 10**7)
    assert (on.status, on.nodes, on.work) == (off.status, off.nodes, off.work)
    assert on.rows.tolist() == off.rows.tolist()
    assert (on.upper, on.lower) == (off.upper, off.lower)


@pytest.mark.parametrize("pairs", [16, 32, 64])
def test_with_two_or_three_words_the_budget_cuts_what_it_cuts_with_one(pairs):
    """Edge: the four-unit arm after 32, 64 or 128 units covered by fixed pairs, so its units sit in the first, second
    or third word of units. The tree builds a child's list in its own pass for one word and for two, and in a loop
    over the words past that; each places the pairs first, then the arm's four placements with the budget and five
    without, below the same incumbent."""
    arm = _forced(_FOUR, pairs)
    groups, cost, n, rc, base = arm
    assert vtree._words(n) == {16: 1, 32: 2, 64: 3}[pairs]
    on = _run(arm, 4.0, budget=(rc, base))
    off = _run(arm, 4.0)
    assert on.status == off.status == "proved"
    assert on.rows.size == off.rows.size == 0
    assert (on.nodes, off.nodes) == (pairs + 2, pairs + 5)


def test_more_than_64_units_the_root_budget_proves_the_same_optimum():
    """Edge: on a 70-unit pairs arm, whose unit sets take two words, the root's budget changes no answer and saves
    work, from an incumbent 2% above the optimum."""
    n = 70
    pool, root, k = _arm(13, n, 1)
    z = _optimum(pool, root, k)
    best = 1.02 * z
    keep = np.flatnonzero(root.reduced_costs <= best - root.bound)
    on = vtree.search(pool, root, keep, k, best, 10**7, budget=_budget(root))
    off = vtree.search(pool, root, keep, k, best, 10**7)
    assert on.status == off.status == "proved"
    _assert_cover(pool, on.rows, n, k)
    assert _close(float(pool.cost[on.rows].sum()), z)
    assert on.work < off.work


def test_on_threads_the_budget_gives_the_serial_answer(monkeypatch):
    """Edge: in rounds of two tasks of at most five nodes, on one thread and on two, the tree with the root's budget
    proves the serial optimum, the same rounds on both, with less work than the rounds without the budget."""
    monkeypatch.setattr(vtree, "ROUND_TASKS", 2)
    monkeypatch.setattr(vtree, "ROUND_CAP", 5)
    pool, root, k = _arm(5, 20, 2)
    z = _optimum(pool, root, k)
    best = 1.05 * z
    keep = np.flatnonzero(root.reduced_costs <= best - root.bound)
    one = vtree.search(pool, root, keep, k, best, 10**9, threads=1, budget=_budget(root))
    two = vtree.search(pool, root, keep, k, best, 10**9, threads=2, budget=_budget(root))
    off = vtree.search(pool, root, keep, k, best, 10**9, threads=2)
    assert one.status == two.status == off.status == "proved"
    assert (one.nodes, one.work, one.rows.tolist()) == (two.nodes, two.work, two.rows.tolist())
    assert _close(float(pool.cost[two.rows].sum()), z)
    assert two.work < off.work


def test_an_empty_search_still_checks_its_budget():
    """Edge: with no group kept the search proves at once, and a malformed budget is refused all the same."""
    pool, root, k = _arm(1, 6, 2)
    empty = np.zeros(0, dtype=np.int64)
    res = vtree.search(pool, root, empty, k, 5.0, 10, budget=_budget(root))
    assert res.status == "proved" and res.rows.size == 0
    with pytest.raises(MlsynthConfigError, match="budget"):
        vtree.search(pool, root, empty, k, 5.0, 10, budget=(root.reduced_costs[:-1], root.bound))


# --- the proof hands the tree the root's budget --------------------------------------------------------------------

def _recording(monkeypatch):
    calls = []
    search = vtree.search

    def record(*args, **kw):
        calls.append(kw.get("budget"))
        return search(*args, **kw)

    monkeypatch.setattr(vtree, "search", record)
    return calls


def test_the_proof_and_the_certify_rounds_search_with_the_roots_budget(monkeypatch):
    """Unit: the proof from a design (:func:`.columns._search_from`) and every round of the iterative cutoff
    (:func:`.columns._certify`) hand the tree the root's reduced costs and bound."""
    pool, root, k = _arm(4, 12, 2)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9)
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in res.rows), Fraction(0))
    calls = _recording(monkeypatch)
    columns._search_from(pool, root, k, 2, 10**6, z_up, res.rows)
    columns._certify(pool, root, k, 2, z_up, res.rows, 10**6)
    assert len(calls) >= 2
    for budget in calls:
        assert budget is not None
        assert budget[0] is root.reduced_costs and budget[1] == root.bound


# --- failure ------------------------------------------------------------------------------------------------------

def _bad_budgets(rc, base):
    nan, posinf, two = rc.copy(), rc.copy(), np.vstack([rc, rc])
    nan[0], posinf[0] = np.nan, np.inf
    return [rc, (rc,), (rc, base, 0), [rc, base], (rc[:-1], base), (two, base), (nan, base), (posinf, base),
            (rc, np.nan), (rc, np.inf), (rc, "0"), (rc, True), (rc, None), ("costs", base), (None, base)]


@pytest.mark.parametrize("which", range(15))
def test_a_malformed_budget_is_refused(which):
    """Failure: a budget that is not a pair of one finite-or-minus-infinity lower bound per pool row and a base that
    is a real number below +inf is refused, naming the budget."""
    pool, root, k = _arm(1, 6, 2)
    bad = _bad_budgets(np.asarray(root.reduced_costs, dtype=float), root.bound)[which]
    with pytest.raises(MlsynthConfigError, match="budget"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10, budget=bad)


def test_a_budget_of_minus_infinity_is_accepted():
    """Failure, the other side: reduced costs of -inf and a base of -inf are lower bounds (on nothing), and accepted."""
    pool, root, k = _arm(1, 6, 2)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6,
                       budget=(np.full(len(pool), -np.inf), -np.inf))
    assert res.status == "proved"
    _assert_cover(pool, res.rows, 6, k)


# --- rounding -----------------------------------------------------------------------------------------------------

def _summed(terms):
    r = 0.0
    for v in terms:
        r += v
    return r


@settings(max_examples=300, deadline=None)
@given(seed=st.integers(0, 10**6), m=st.integers(1, 40), level=st.sampled_from([1.0, 1e8, 1e12, 1e15]),
       spread=st.sampled_from([1e-9, 1e-3, 1.0]), sign=st.sampled_from([-1.0, 1.0]),
       scale=st.sampled_from([1e-6, 1.0, 1e6]), near=st.sampled_from([-1e-9, -1e-15, 0.0, 1e-15, 1e-9]))
def test_property_the_budgets_comparisons_hold_the_exact_sums(seed, m, level, spread, sign, scale, near):
    """Property: for m non-negative terms with large levels and small differences, summed left to right as the tree
    sums a path, and a base of either sign from a millionth to a million times their size, the lower bound the skip
    compares holds the exact sum of the base and the terms, and the threshold the list compares is at or above the
    exact amount a further term must reach for the sum to meet a target near it, each within a few units of rounding
    of the terms' magnitudes."""
    rng = np.random.default_rng(seed)
    terms = np.abs(level * (1.0 + spread * rng.normal(size=m)))
    base = sign * scale * level * m * (1.0 + spread * rng.normal())
    r = _summed(terms)
    exact = Fraction(float(base)) + sum((Fraction(float(v)) for v in terms), Fraction(0))
    size = abs(Fraction(float(base))) + sum((Fraction(float(v)) for v in terms), Fraction(0))
    slack = 4 * (m + 12) * _U * size + Fraction(2.0**-1000)

    low = vtree._budget_low(float(base), r, m)
    assert Fraction(low) <= exact
    assert exact - Fraction(low) <= slack

    tgt = float(exact * (1 + Fraction(near)))
    thr = vtree._budget_cut(tgt, float(base), r, m)
    need = Fraction(tgt) - exact               # the least further term that brings the sum to the target
    assert Fraction(thr) >= need
    assert Fraction(thr) - need <= slack + 8 * _U * abs(Fraction(tgt))


def test_a_target_far_above_the_path_keeps_the_threshold_above_the_exact_amount():
    """Edge: one term t = 0.75 * 2**-53 under a target of 1. The exact amount a further term must reach is 1 - t, and
    the double nearest 1 - s (s the term's lower bound) is 1 - 2**-53, below it: the difference rounds to nearest,
    and the threshold is the bound above it."""
    t = 0.75 * _U
    thr = vtree._budget_cut(1.0, 0.0, t, 1)
    assert Fraction(thr) >= 1 - Fraction(t)
    assert Fraction(thr) - (1 - Fraction(t)) <= 16 * Fraction(_U)


def test_a_path_whose_sum_rounded_up_at_every_step_keeps_the_threshold_above_the_exact_amount():
    """Edge: a lead term of 1 and 79 terms of 1.5 * 2**-53, summed left to right, round up at every step, so the
    computed sum r is 39.5 units of rounding above the exact one. With the target just above r, a threshold taken
    from r itself would sit below the exact amount a further term must reach; the threshold takes the sum's lower
    bound."""
    terms = [1.0] + [1.5 * _U] * 79
    r = _summed(terms)
    exact = sum((Fraction(v) for v in terms), Fraction(0))
    assert Fraction(r) - exact == Fraction(79, 2) * Fraction(_U)
    tgt = r * (1 + 2.0**-40)
    thr = vtree._budget_cut(tgt, 0.0, r, len(terms))
    assert Fraction(thr) >= Fraction(tgt) - exact
    assert Fraction(vtree._budget_low(0.0, r, len(terms))) <= exact


@settings(max_examples=300, deadline=None)
@given(m=st.integers(1, 120), lead=st.sampled_from([1.0, 3.0, 1e8, 1e-8, 2.0**600]),
       frac=st.sampled_from([0.75, 1.5, 0.25]), far=st.sampled_from([0.0, 2.0**-40, 1e-9, 1.0, 1e6]),
       base_scale=st.sampled_from([0.0, -0.5, 0.5, -1e6, 1e-6]))
def test_property_far_targets_and_sums_rounded_up_keep_both_comparisons_exact(m, lead, frac, far, base_scale):
    """Property: a lead term and m - 1 terms of frac units in the last place of it, summed left to right (at frac =
    0.75 every addition rounds up), a base of either sign up to a million times the lead, and a target from the
    computed sum to a million times above it: the skip's lower bound holds the exact sum of the base and the terms,
    and the threshold is at or above the exact amount a further term must reach, within a few units of rounding of
    the magnitudes involved."""
    terms = [lead] + [frac * float(np.spacing(lead))] * (m - 1)
    r = _summed(terms)
    base = base_scale * lead
    exact = Fraction(base) + sum((Fraction(v) for v in terms), Fraction(0))
    low = vtree._budget_low(base, r, m)
    assert Fraction(low) <= exact
    tgt = float(Fraction(r) + Fraction(base) + Fraction(far) * (abs(Fraction(r)) + abs(Fraction(base))))
    need = Fraction(tgt) - exact
    thr = vtree._budget_cut(tgt, base, r, m)
    assert Fraction(thr) >= need
    size = abs(Fraction(tgt)) + abs(Fraction(base)) + sum((Fraction(v) for v in terms), Fraction(0))
    assert Fraction(thr) - need <= 4 * (m + 12) * Fraction(_U) * size + Fraction(2.0**-1000)


@pytest.mark.parametrize("tgt,base", [(np.inf, 3.0), (np.inf, -np.inf), (4.0, -np.inf)])
def test_infinite_targets_and_bases_cut_nothing(tgt, base):
    """Edge: with no incumbent, or a base of -inf, the threshold is +inf and the skip's lower bound is below the
    target: nothing is dropped or skipped."""
    assert vtree._budget_cut(tgt, base, 2.5, 3) == np.inf
    assert vtree._budget_low(base, 2.5, 3) < tgt


# --- property -----------------------------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 13), Q=st.integers(2, 3), min_pairs=st.integers(1, 3),
       incumbent=st.sampled_from(["none", "optimum", "above", "below"]), fix=st.booleans(),
       iterations=st.sampled_from([0, 5, 50]), gap=st.sampled_from([(0.0, 0.0), (0.02, 0.0), (0.0, 0.5)]),
       entries=st.sampled_from([0, 3, None]), threads=st.sampled_from([None, 2]))
def test_property_the_roots_budget_changes_no_answer(monkeypatch, seed, n, Q, min_pairs, incumbent, fix, iterations,
                                                     gap, entries, threads):
    """Property: over arms, cardinality rows, incumbents, fixing, step counts, gaps, table sizes and rounds on threads,
    the tree with the root's budget proves what the tree without it proves: no design when the incumbent is below the
    optimum or already within the gap of it, else a design at the optimum with no gap and within the gap with one,
    and a lower bound at most the optimum."""
    if not columns.feasible(n, Q, min_pairs):
        return
    monkeypatch.setattr(vtree, "ROUND_TASKS", 3)
    monkeypatch.setattr(vtree, "ROUND_CAP", 7)
    pool, root, k = _arm(seed, n, Q, min_pairs)
    z = _optimum(pool, root, k)
    best = dict(none=np.inf, optimum=float(columns._up(Fraction(z) * (1 + Fraction(1, 10**9)))),
                above=1.3 * z + 1e-9, below=0.7 * z)[incumbent]
    kw = dict(fix=fix, iterations=iterations, rel_gap=gap[0], abs_gap=gap[1], table_entries=entries, threads=threads)
    keep = np.arange(len(pool))
    on = vtree.search(pool, root, keep, k, best, 10**7, budget=_budget(root), **kw)
    off = vtree.search(pool, root, keep, k, best, 10**7, **kw)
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
    return min(sum((cost[j] for j in x), Fraction(0)) for x in _covers(groups, n, k))


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.sampled_from([5, 7, 8, 9]), level=st.sampled_from([1.0, 1e8, 1e15]),
       spread=st.sampled_from([1e-9, 1e-3]), width=st.sampled_from([0.0, 1e-12, 1e-4]),
       iterations=st.sampled_from([0, 5, 50]), share=st.sampled_from([0.0, 0.34]),
       duals=st.sampled_from(["zero", "level", "noisy"]), incumbent=st.sampled_from(["none", "above"]),
       gap=st.sampled_from([(0.0, 0.0), (1e-3, 0.0), (0.0, 1.0)]))
def test_property_any_multipliers_budget_changes_no_answer_on_ill_conditioned_pools(seed, n, level, spread, width,
                                                                                    iterations, share, duals,
                                                                                    incumbent, gap):
    """Property: on pools of every pair and triple whose costs are a large level times the group's size and differ by
    little, with cost intervals from none to wide, the budget of any multipliers (:func:`.columns.lagrangian_bound`:
    none, half the level on every unit so that every reduced cost cancels to near zero, or noise at the level) and
    a sigma at or above zero, the tree proves a lower bound at most the exact least lower cost of a cover, an upper
    bound at least its design's exact upper cost and within the gap of the exact least upper cost, and with no gap
    the upper bound the tree without the budget proves, to rounding."""
    rng = np.random.default_rng(seed)
    groups = [frozenset(g) for size in (2, 3) for g in itertools.combinations(range(n), size)]
    lo = np.abs(level * np.array([len(g) for g in groups]) * (1.0 + spread * rng.random(len(groups))))
    up = np.maximum(lo * (1.0 + width * rng.random(len(groups))), lo)
    pool = _pool([sorted(g) for g in groups], lo, up, n)
    k = max(1, int(share * n))
    pi = dict(zero=np.zeros(n), level=0.5 * level * (1.0 + spread * rng.normal(size=n)),
              noisy=level * rng.normal(size=n))[duals]
    sigma = 0.0 if duals == "zero" else float(abs(level * spread * rng.normal()))
    L, rc = columns.lagrangian_bound(pool, pi, sigma, k)
    zlo = _exact_min(groups, [Fraction(float(v)) for v in lo], n, k)
    zup = _exact_min(groups, [Fraction(float(v)) for v in up], n, k)
    best = np.inf if incumbent == "none" else float(columns._up(zup * Fraction(13, 10)))
    kw = dict(iterations=iterations, rel_gap=gap[0], abs_gap=gap[1])
    on = vtree.search(pool, _held(n), np.arange(len(pool)), k, best, 10**7, budget=(rc, L), **kw)
    off = vtree.search(pool, _held(n), np.arange(len(pool)), k, best, 10**7, **kw)
    for res in (on, off):
        assert res.status == "proved"
        _assert_cover(pool, res.rows, n, k)
        assert Fraction(res.lower) <= zlo
        assert Fraction(res.upper) >= sum((Fraction(float(up[j])) for j in res.rows), Fraction(0))
        assert cover.gap_target(res.upper, gap[0], gap[1]) <= float(zup) * (1 + 1e-12)
    if gap == (0.0, 0.0):
        assert on.upper == pytest.approx(off.upper, rel=1e-12, abs=0.0)
