"""PANGEO's exact search stopped at a requested gap (``mip_rel_gap`` / ``mip_abs_gap`` on the search path).

Every search prunes a node when its lower bound reaches the target :math:`T(z) = z - \\max(r |z|, a)` of the
incumbent's upper bound z, in place of z itself (r the relative gap, a the absolute). A search that ends under its
cap has then seen every design below T(z), so the least of T(z) and its lowest leaf bound is a rigorous lower bound
on the optimum, and the design returned is within the requested gap of it. With r = a = 0 the target is z and the
search is the exact one. The oracle is the plain cover search over every group, run to its proof.
"""
from __future__ import annotations

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, vtree


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q):
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    return Y, idx, pool, k, root


def _optimum(pool, root, k, Q):
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9)
    assert res.status == "proved"
    return res.upper, float(pool.cost[res.rows].sum())


def _within(upper, lower, rel, ab):
    """The gap the search promises between a design's upper bound and the bound it proved, with rounding room."""
    return upper - lower <= max(rel * abs(upper), ab) * (1 + 1e-9) + 1e-9 * abs(upper)


# --- the target ---------------------------------------------------------------------------------------------------

@settings(max_examples=200, deadline=None)
@given(z=st.floats(-1e12, 1e12, allow_nan=False), rel=st.floats(0, 0.99), ab=st.floats(0, 1e6))
def test_the_target_is_at_most_the_incumbent_and_below_it_by_the_gap(z, rel, ab):
    t = cover.gap_target(z, rel, ab)
    assert t <= z
    assert math.isclose(z - t, max(rel * abs(z), ab), rel_tol=1e-9, abs_tol=1e-9 * max(abs(z), 1.0))


@settings(max_examples=200, deadline=None)
@given(z=st.floats(-1e12, 1e12, allow_nan=False) | st.just(np.inf) | st.just(-0.0))
def test_no_gap_leaves_the_incumbent_unchanged(z):
    assert cover.gap_target(z, 0.0, 0.0) == z


@pytest.mark.parametrize("rel, ab", [(0.0, 0.0), (0.5, 0.0), (0.0, 3.0), (0.2, 1.0)])
def test_an_infinite_incumbent_keeps_an_infinite_target(rel, ab):
    assert cover.gap_target(np.inf, rel, ab) == np.inf


@settings(max_examples=200, deadline=None)
@given(a=st.floats(-1e9, 1e9, allow_nan=False), b=st.floats(-1e9, 1e9, allow_nan=False),
       rel=st.floats(0, 0.99), ab=st.floats(0, 1e3))
def test_the_target_never_rises_as_the_incumbent_falls(a, b, rel, ab):
    """Pruned earlier at a higher incumbent, a node was pruned at a target at least the final one, so the final
    target bounds every pruned node."""
    lo, hi = min(a, b), max(a, b)
    assert cover.gap_target(lo, rel, ab) <= cover.gap_target(hi, rel, ab)


@pytest.mark.parametrize("rel, ab", [(-0.1, 0.0), (1.0, 0.0), (1.5, 0.0), (np.nan, 0.0), (0.0, -1.0),
                                     (0.0, np.nan), (0.0, np.inf), (np.inf, 0.0), ("0.1", 0.0), (True, 0.0)])
def test_a_gap_out_of_range_is_refused_by_both_searches(rel, ab):
    _, _, pool, k, root = _arm(0, 8, 2)
    keep = np.arange(len(pool))
    with pytest.raises(MlsynthConfigError, match="gap"):
        cover.search(pool, root, keep, k, 2, np.inf, 100, rel_gap=rel, abs_gap=ab)
    with pytest.raises(MlsynthConfigError, match="gap"):
        vtree.search(pool, root, keep, k, np.inf, 100, rel_gap=rel, abs_gap=ab)


# --- the searches ------------------------------------------------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.sampled_from([8, 10, 12]), rel=st.floats(0, 0.5),
       ab=st.floats(0, 5.0), which=st.sampled_from(["cover", "vtree"]))
def test_a_search_under_a_gap_returns_a_design_within_it_and_a_rigorous_bound(seed, n, rel, ab, which):
    """From no incumbent, the search finds a design, proves, and reports a lower bound at most the optimum and
    within the gap of the design's upper bound."""
    _, _, pool, k, root = _arm(seed, n, 2)
    z_up, _ = _optimum(pool, root, k, 2)
    keep = np.arange(len(pool))
    if which == "cover":
        res = cover.search(pool, root, keep, k, 2, np.inf, 10**8, rel_gap=rel, abs_gap=ab)
    else:
        res = vtree.search(pool, root, keep, k, np.inf, 10**8, rel_gap=rel, abs_gap=ab)
    assert res.status == "proved" and res.rows.size
    assert res.upper == pytest.approx(float(pool.cost_up[res.rows].sum()), rel=1e-9)
    assert res.lower <= z_up
    assert _within(res.upper, res.lower, rel, ab)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.sampled_from([8, 10, 12]), which=st.sampled_from(["cover", "vtree"]))
def test_a_zero_gap_is_the_exact_search(seed, n, which):
    _, _, pool, k, root = _arm(seed, n, 2)
    keep = np.arange(len(pool))
    if which == "cover":
        a = cover.search(pool, root, keep, k, 2, np.inf, 10**8)
        b = cover.search(pool, root, keep, k, 2, np.inf, 10**8, rel_gap=0.0, abs_gap=0.0)
    else:
        a = vtree.search(pool, root, keep, k, np.inf, 10**8)
        b = vtree.search(pool, root, keep, k, np.inf, 10**8, rel_gap=0.0, abs_gap=0.0)
    assert np.array_equal(a.rows, b.rows) and (a.upper, a.lower, a.nodes) == (b.upper, b.lower, b.nodes)


def _from_above(which, rel=0.0, ab=0.0):
    """The search from an incumbent bound 5% above the optimum's, and the optimum's upper bound."""
    _, _, pool, k, root = _arm(3, 12, 2)
    z_up, _ = _optimum(pool, root, k, 2)
    keep = np.arange(len(pool))
    if which == "cover":
        return cover.search(pool, root, keep, k, 2, z_up * 1.05, 10**8, rel_gap=rel, abs_gap=ab), z_up
    return vtree.search(pool, root, keep, k, z_up * 1.05, 10**8, rel_gap=rel, abs_gap=ab), z_up


@pytest.mark.parametrize("which", ["cover", "vtree"])
def test_without_a_gap_the_search_from_above_finds_the_optimum(which):
    res, z_up = _from_above(which)
    assert res.rows.size and res.upper == pytest.approx(z_up, rel=1e-12)


@pytest.mark.parametrize("which", ["cover", "vtree"])
@pytest.mark.parametrize("rel, ab", [(0.10, 0.0), (0.0, "z")])
def test_a_gap_wider_than_the_incumbents_excess_proves_it_in_fewer_nodes(which, rel, ab):
    """The incumbent 5% above the optimum is within a 10% gap (relative, or absolute at a tenth of the optimum):
    the search proves a design within the gap, its bound at most the optimum, in fewer nodes than the exact search
    from the same incumbent."""
    exact, z_up = _from_above(which)
    res, _ = _from_above(which, rel, z_up * 0.10 if ab == "z" else ab)
    ab = z_up * 0.10 if ab == "z" else ab
    assert res.status == "proved" and res.lower <= z_up
    assert _within(res.upper, res.lower, rel, ab)
    assert res.nodes < exact.nodes


def test_a_gap_cuts_the_nodes_a_proof_takes():
    _, _, pool, k, root = _arm(5, 14, 2)
    keep = np.arange(len(pool))
    exact = cover.search(pool, root, keep, k, 2, np.inf, 10**9)
    loose = cover.search(pool, root, keep, k, 2, np.inf, 10**9, rel_gap=0.2)
    assert loose.nodes < exact.nodes


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), rel=st.floats(0, 0.5), ab=st.floats(0, 5.0))
def test_the_reoptimised_search_honours_the_gap(seed, rel, ab):
    _, _, pool, k, root = _arm(seed, 10, 2)
    z_up, _ = _optimum(pool, root, k, 2)
    keep = np.arange(len(pool))
    res = columns._search_reopt(pool, root, keep, k, 2, z_up * 1.3, 10**8, gap=(rel, ab))
    assert res.status == "proved" and res.lower <= z_up
    assert _within(res.upper, res.lower, rel, ab)
    if res.upper >= z_up * 1.3:                       # nothing found: the incumbent itself is within the gap
        assert res.rows.size == 0


# --- nothing to search ------------------------------------------------------------------------------------------
# A caller keeps only the groups whose reduced cost fits under the gap target, so an empty set proves no design lies
# below the target T, not below the incumbent: the lower bound is T. Reporting the incumbent put a bound above the
# optimum on GeoLift study 6 at a 10% gap (30,072,723 against 29,657,487).

@pytest.mark.parametrize("which", ["cover", "vtree", "reopt"])
def test_a_search_with_nothing_to_search_under_a_gap_reports_its_target(which):
    _, _, pool, k, root = _arm(1, 12, 2)
    B, _ = _optimum(pool, root, k, 2)
    empty = np.zeros(0, np.int64)
    if which == "cover":
        res = cover.search(pool, root, empty, k, 2, B * 1.05, 10**6, rel_gap=0.1)
    elif which == "vtree":
        res = vtree.search(pool, root, empty, k, B * 1.05, 10**6, rel_gap=0.1)
    else:
        res = columns._search_reopt(pool, root, empty, k, 2, B * 1.05, 10**6, gap=(0.1, 0.0))
    assert res.status == "proved"
    assert res.lower == cover.gap_target(B * 1.05, 0.1, 0.0) < B


def test_a_gap_whose_target_is_under_the_root_bound_reports_the_root_bound():
    """At a 50% gap the target of any design lies under the root bound, so no group is kept and the search proves
    at once. The search's own bound is the target; the root bound is rigorous too and higher, and the report
    carries it."""
    Y, idx, pool, k, root = _arm(1, 12, 2)
    z_up, _ = _optimum(pool, root, k, 2)
    _, d = columns.solve_exact(idx, Y, 2, mip_rel_gap=0.5)
    assert d["backend"] == "search" and d["status"] == "optimal"
    assert 0.5 * d["objective_upper"] < root.bound
    assert d["dual_bound"] == root.bound == d["lagrangian_bound"]
    assert d["dual_bound"] <= z_up
    assert d["mip_gap"] == pytest.approx((d["objective_upper"] - root.bound) / d["objective_value"], rel=1e-12)


# --- solve_exact -------------------------------------------------------------------------------------------------

@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.sampled_from([10, 12, 14]), rel=st.floats(0, 0.9),
       ab=st.floats(0, 3.0), limit=st.sampled_from([1, 50, None]))
def test_solve_exact_reports_a_design_within_the_gap_and_a_rigorous_dual_bound(seed, n, rel, ab, limit):
    """Every search path (proved at once, the window and the proof from a design, the certify rounds after a
    capped proof) returns a design within the gap and a dual bound at most the optimum."""
    Y, idx, pool, k, root = _arm(seed, n, 2)
    z_up, _ = _optimum(pool, root, k, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, d = columns.solve_exact(idx, Y, 2, mip_rel_gap=rel, mip_abs_gap=ab, search_node_limit=limit)
    assert d["backend"] == "search" and d["gap_enforced"]
    assert root.bound <= d["dual_bound"] <= z_up
    assert _within(d["objective_upper"], d["dual_bound"], rel, ab)


@pytest.mark.parametrize("limit", [1, None])
def test_solve_exact_with_a_zero_gap_is_unchanged(limit):
    Y, idx, _, _, _ = _arm(7, 12, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, da = columns.solve_exact(idx, Y, 2, search_node_limit=limit)
        b, db = columns.solve_exact(idx, Y, 2, mip_rel_gap=0.0, mip_abs_gap=0.0, search_node_limit=limit)
    assert [list(map(int, g["members"])) for g in a] == [list(map(int, g["members"])) for g in b]
    for key in ("objective_value", "objective_upper", "dual_bound", "search_nodes", "search"):
        assert da[key] == db[key]


def test_solve_exact_under_a_wide_gap_places_fewer_nodes():
    Y, idx, _, _, _ = _arm(5, 14, 2)
    _, exact = columns.solve_exact(idx, Y, 2)
    _, loose = columns.solve_exact(idx, Y, 2, mip_rel_gap=0.25)
    assert loose["search_nodes"] < exact["search_nodes"]
    assert loose["mip_gap"] <= 0.25 * (1 + 1e-9)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), rel=st.floats(0.0, 0.3), ab=st.floats(0, 3.0))
def test_the_certify_rounds_honour_the_gap(seed, rel, ab):
    """From the seed design, the rounds prove a design within the gap and a bound at most the optimum."""
    n = 12
    _, _, pool, k, root = _arm(seed, n, 2)
    z_opt, _ = _optimum(pool, root, k, 2)
    rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))
    res = columns._certify(pool, root, k, 2, z_up, rows, 10**8, gap=(rel, ab))
    upper = float(pool.cost_up[res["rows"]].sum())
    assert res["search"] == "proved" and res["lower"] <= z_opt
    assert _within(upper, res["lower"], rel, ab)


@pytest.mark.parametrize("growth", [1.0, cover.CERTIFY_GROWTH])
def test_the_certify_rounds_stop_once_the_cutoff_reaches_the_target(growth, monkeypatch):
    """From the optimum, the exact rounds climb to its upper bound; a gap of half the root gap ends them at the
    first cutoff that reaches the target, on fewer visits, with the optimum returned. Where each round is one whole
    step (a growth of 1) they are fewer rounds too; rounds sized by their cost can reach either end in as many."""
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", growth)
    n = 14
    _, _, pool, k, root = _arm(11, n, 2)
    full = cover.search(pool, root, np.arange(len(pool)), k, 2, np.inf, 10**9)
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in full.rows), Fraction(0))
    rel = float((z_up - Fraction(root.bound)) / z_up) / 2
    assert rel > 0.02
    exact = columns._certify(pool, root, k, 2, z_up, full.rows, 10**8)
    loose = columns._certify(pool, root, k, 2, z_up, full.rows, 10**8, gap=(rel, 0.0))
    assert loose["work"] < exact["work"] and loose["rounds"] <= exact["rounds"]
    assert growth > 1.0 or loose["rounds"] < exact["rounds"]
    assert loose["search"] == "proved" and np.array_equal(np.sort(loose["rows"]), np.sort(full.rows))
    assert _within(float(z_up), loose["lower"], rel, 0.0)


def test_the_reoptimised_search_prunes_every_branch_below_a_target_under_the_root_bound():
    """A gap so wide that the target falls below the root bound prunes every branch: no node is placed, and the
    bound is the target."""
    _, _, pool, k, root = _arm(3, 12, 2)
    z_up, _ = _optimum(pool, root, k, 2)
    best = z_up * 1.05
    assert cover.gap_target(best, 0.9, 0.0) < root.bound
    res = columns._search_reopt(pool, root, np.arange(len(pool)), k, 2, best, 10**8, gap=(0.9, 0.0))
    assert res.status == "proved" and res.nodes == 0 and res.rows.size == 0
    assert res.lower == pytest.approx(cover.gap_target(best, 0.9, 0.0), rel=1e-12)


def test_the_proof_keeps_only_the_groups_below_the_target():
    """Reduced-cost fixing against the target: the quick search and the proof from a design keep fewer groups
    under a gap than without one, and find a design within it."""
    _, _, pool, k, root = _arm(5, 14, 2)
    exact = columns._search(pool, root, k, 2, 10**8)
    loose = columns._search(pool, root, k, 2, 10**8, gap=(0.1, 0.0))
    assert loose["kept"] < exact["kept"]
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in exact["rows"]), Fraction(0)) * Fraction(11, 10)
    f_exact = columns._search_from(pool, root, k, 2, 10**8, z_up, exact["rows"])
    f_loose = columns._search_from(pool, root, k, 2, 10**8, z_up, exact["rows"], gap=(0.1, 0.0))
    assert f_loose["kept"] < f_exact["kept"]
    assert f_loose["search"] == "proved" and f_loose["lower"] <= float(pool.cost_up[exact["rows"]].sum())


def test_the_rounds_below_the_target_search_exactly(monkeypatch):
    """A round below the target is not an incumbent's search: it proves its whole cutoff. Stopped by the budget
    in a later round, the rounds under a small gap certify the same cutoff as the exact rounds."""
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.0)      # the budget is counted for the rounds alone
    n = 14
    _, _, pool, k, root = _arm(11, n, 2)
    rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))
    full = columns._certify(pool, root, k, 2, z_up, rows, 10**8)
    budget = full["nodes"] - 1
    exact = columns._certify(pool, root, k, 2, z_up, rows, budget)
    loose = columns._certify(pool, root, k, 2, z_up, rows, budget, gap=(1e-3, 0.0))
    assert exact["search"] == "node_limit" and exact["rounds"] > 1
    assert (loose["cutoff"], loose["lower"], loose["rounds"]) == (exact["cutoff"], exact["lower"], exact["rounds"])


# --- a gap search is the exact search from its target ------------------------------------------------------------
# From the optimum's own upper bound z, no design beats the incumbent, so the search under the gap prunes, fixes and
# steps against its target T throughout, exactly as the search without a gap from T does: same nodes, same bound.
# (From an incumbent above the optimum the two differ, since the gap search accepts a design between T and its
# incumbent and moves its target.) A stage that drops the gap prunes at z instead and places more nodes.

def _below_target(seed=1, n=12):
    """An arm (by default one with a 14.5% root gap), its optimum's upper bound z as the incumbent B, and a 5% gap,
    whose target lies between the root bound and the optimum."""
    _, _, pool, k, root = _arm(seed, n, 2)
    B, _ = _optimum(pool, root, k, 2)
    rel = 0.05
    T = cover.gap_target(B, rel, 0.0)
    assert root.bound < T < B
    return pool, k, root, B, rel, T


def _same(a, b):
    assert (a.status, a.nodes, a.lower) == (b.status, b.nodes, b.lower)
    assert a.rows.size == 0 and b.rows.size == 0


@pytest.mark.parametrize("which", ["cover", "vtree"])
def test_a_gap_search_with_nothing_below_its_target_is_the_exact_search_from_the_target(which):
    pool, k, root, B, rel, T = _below_target()
    keep = np.arange(len(pool))
    if which == "cover":
        _same(cover.search(pool, root, keep, k, 2, B, 10**8, rel_gap=rel), cover.search(pool, root, keep, k, 2, T, 10**8))
    else:
        _same(vtree.search(pool, root, keep, k, B, 10**8, rel_gap=rel), vtree.search(pool, root, keep, k, T, 10**8))


def test_the_reoptimised_branches_are_the_exact_branches_from_the_target():
    """On this arm branches survive the branch bound and are searched (1,255 nodes); searched without the gap from
    B, they place 2,060."""
    pool, k, root, B, rel, T = _below_target(4, 16)
    keep = np.arange(len(pool))
    res = columns._search_reopt(pool, root, keep, k, 2, B, 10**8, gap=(rel, 0.0))
    assert res.nodes > 0
    _same(columns._search_reopt(pool, root, keep, k, 2, B, 10**8, gap=(rel, 0.0)),
          columns._search_reopt(pool, root, keep, k, 2, T, 10**8))


def test_the_gated_search_is_the_exact_gated_search_from_the_target():
    pool, k, root, B, rel, T = _below_target()
    keep = np.arange(len(pool))
    _same(columns._search_gated(pool, root, keep, k, 2, B, 10**8, gap=(rel, 0.0)),
          columns._search_gated(pool, root, keep, k, 2, T, 10**8))


def test_the_gated_search_hands_its_gap_to_the_reoptimised_stage(monkeypatch):
    """With the plain stage capped at 50 nodes it does not prove, and the re-optimised stage under the gap from B
    is the exact gated search from T (1,306 nodes); without the gap that stage prunes at B and places 3,008."""
    monkeypatch.setattr(cover, "PLAIN_STAGE_LIMIT", 50)
    pool, k, root, B, rel, T = _below_target(4, 16)
    keep = np.arange(len(pool))
    a = columns._search_gated(pool, root, keep, k, 2, B, 10**8, gap=(rel, 0.0))
    assert a.stage == "reoptimised"
    _same(a, columns._search_gated(pool, root, keep, k, 2, T, 10**8))


def test_the_proof_from_a_design_is_the_exact_proof_from_the_target():
    pool, k, root, B, rel, T = _below_target()
    rows = np.zeros(0, np.int64)
    a = columns._search_from(pool, root, k, 2, 10**8, Fraction(B), rows, gap=(rel, 0.0))
    b = columns._search_from(pool, root, k, 2, 10**8, Fraction(T), rows)
    assert (a["search"], a["nodes"], a["lower"], a["kept"]) == (b["search"], b["nodes"], b["lower"], b["kept"])


def test_the_quick_search_proves_under_the_gap_over_its_kept_groups():
    """The quick search is the start design, then the cover search under the gap from its upper bound over the
    groups below the target: its nodes and bound are those two searches' own."""
    _, _, pool, k, root = _arm(2, 14, 2)  # the proof places 2,379 nodes under the gap, 2,412 without it
    gap = (0.05, 0.0)
    start = cover.start_design(pool, root, k, 2)
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in start.rows), Fraction(0))
    keep = np.flatnonzero(root.reduced_costs <= columns._up(columns._cutoff(z_up, gap) - Fraction(root.bound)))
    proof = cover.search(pool, root, keep, k, 2, columns._up(z_up), 10**8, rel_gap=gap[0])
    got = columns._search(pool, root, k, 2, 10**8, gap=gap)
    assert (got["nodes"], got["lower"], got["kept"]) == (start.nodes + proof.nodes, proof.lower, keep.size)


def test_the_volume_tree_moves_its_target_with_each_new_incumbent():
    """From no incumbent, the tree under a gap places fewer nodes than the exact tree: each design it finds lowers
    the target it prunes against."""
    _, _, pool, k, root = _arm(5, 14, 2)
    keep = np.arange(len(pool))
    exact = vtree.search(pool, root, keep, k, np.inf, 10**9)
    loose = vtree.search(pool, root, keep, k, np.inf, 10**9, rel_gap=0.2)
    assert loose.nodes < exact.nodes
