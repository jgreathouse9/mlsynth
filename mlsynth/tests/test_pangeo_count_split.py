"""The group-count split at the proof's root (``count_split``): exactly k groups against at least k + 1.

Every design has at least k groups, so its count is k or at least k + 1, and the two sides partition the designs
(Vanderbeck, Oper. Res. 48 (2000), p. 117, eq. (14), with the class of every group). A design of exactly k groups
holds only groups of n - 2Q(k - 1) to n - 2(k - 1) markets, so the k side searches fewer groups; a design of at
least k + 1 groups costs at least L + sigma at the root's duals, and at least its own LP's bound. The proof over
the two sides returns the design the proof over every group returns, at the same cost. The gate decides from the
root LP alone when the split can pay (:func:`columns._count_plan`).
"""
from __future__ import annotations

import dataclasses
import itertools
import logging
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import HealthCheck, assume, given, settings, strategies as st
from scipy.optimize import linprog

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, vtree
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _count_end(pool, root, k, Q, room=None):
    """The root at optimal multipliers whose count multiplier is the largest any optimal root has, or ``room``
    where that is less. It is the program

        max sigma   s.t.   sum_{i in g} pi_i + sigma <= c_g for every group g,   sum(pi) + k sigma >= L,
                           0 <= sigma <= room,

    solved by HiGHS as an oracle: its value is a number of the arm, whichever optimal vertex the root's own solver
    ended at. (A shift from the solver's multipliers to the first small group they price out is not: on one arm it
    gave 1.26, 3.69 or 0 as the vertex moved, and a gate test built on it passed on one machine and failed on
    another.) At n = 2Qk the cover rows imply the count row, so the root's own solver may return sigma = 0 where
    this one is positive, and the gate's cases need a positive one."""
    n, m = int(pool.unit_indices.size), len(pool)
    r, c = np.nonzero(pool.members >= 0)
    groups = sp.csr_matrix((np.ones(r.size), (r, pool.members[r, c])), shape=(m, n))
    rows = sp.vstack([sp.hstack([groups, np.ones((m, 1))]), -np.append(np.ones(n), float(k))[None, :]]).tocsr()
    value = float(root.bound)
    res = linprog(-np.append(np.zeros(n), 1.0), A_ub=rows, b_ub=np.append(pool.cost, -(value - 1e-9 * abs(value))),
                  bounds=[(None, None)] * n + [(0.0, room)], method="highs")
    assert res.status == 0, res.message
    pi, sigma = res.x[:n], float(res.x[n])
    bound, rc = columns.lagrangian_bound(pool, pi, sigma, k)
    return dataclasses.replace(root, pi=pi, sigma=sigma, reduced_costs=rc, bound=bound)


def _setup(seed, n, Q, T=12, count_end=False):
    """``count_end``: False for the root as solved, True for the largest count multiplier an optimal root has, and
    "open" for half the gap from the bound to the optimum where that is less, so that the bound plus the
    multiplier stays under any design's cost."""
    pool = columns.score_columns(np.arange(n), _panel(seed, n, T), Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    if not count_end:
        return pool, k, root
    room = (_optimum(pool, root, k, Q) - float(root.bound)) / 2 if count_end == "open" else None
    return pool, k, _count_end(pool, root, k, Q, room)


def _optimum(pool, root, k, Q):
    """The plain search over every group from no incumbent, run to its proof: an oracle that shares no code with the
    split, its gate or the volume tree."""
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9)
    assert res.status == "proved"
    return float(pool.cost[res.rows].sum())


def _start(pool, root, k, Q):
    """The start design the proof begins from in solve_exact (cover.start_design), with its upper bound."""
    s = cover.start_design(pool, root, k, Q)
    rows = np.asarray(s.rows, dtype=np.int64)
    return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0)), rows


def _proof(pool, root, k, Q, split, **kw):
    z, rows = _start(pool, root, k, Q)
    return columns._search_from(pool, root, k, Q, 10**8, z, rows, count_split=split, **kw)


def _cost(pool, rows):
    return float(pool.cost[np.asarray(rows, dtype=np.int64)].sum())


def _sizes(pool, rows):
    return (pool.members[np.asarray(rows, dtype=np.int64)] >= 0).sum(axis=1)


# Panels (seed, markets, Q) picked by what the gate decides from the start design's cutoff. SIGMA and OPEN hold
# n = 2Qk markets, where the count multiplier takes a range of values over the optimal roots (``_count_end``:
# sigma > 0, every LP group of four). SIGMA is read at the largest, and its L + sigma passes the cutoff: the k
# side alone. OPEN is read halfway to the optimum, under any cutoff: the proof unsplit. FREE's count row does not
# bind (sigma = 0, the LP holds groups of three, as the 32-market GeoLift windows' LPs do): both sides, the k + 1
# side closed by its LP's bound. NOLP is a FREE panel whose k + 1 side's LP has no optimum (no design of k + 1
# groups among its survivors).
SIGMA = (1, 20, 2)
OPEN = (4, 20, 2)
FREE = (7, 24, 2)
NOLP = (10, 20, 2)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_solve_exact_with_the_split_returns_the_optimum_and_reports_the_split():
    n, Q = 16, 2
    Y = _panel(2, n)
    _, off = columns.solve_exact(np.arange(n), Y, Q, count_split=False)
    _, on = columns.solve_exact(np.arange(n), Y, Q, count_split=True)
    assert off["status"] == on["status"] == "optimal"
    assert on["objective_value"] == pytest.approx(off["objective_value"], rel=1e-12)
    assert off["count_split"] == "off"
    assert on["count_split"] in columns.COUNT_SPLIT_DECISIONS and on["count_split"] != "off"


def test_smoke_the_estimator_takes_the_option_and_reports_it_on_the_solve_report():
    df = make_seasonal_sales_panel(units_per_arm=12, arms=("A",), T=20, seed=0)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2,
               compute_power=False, display_graphs=False)
    a = PANGEO({**cfg, "count_split": False}).fit()
    b = PANGEO({**cfg, "count_split": True}).fit()
    ra, rb = a.mip_reports["A"], b.mip_reports["A"]
    assert ra.count_split == "off" and rb.count_split in columns.COUNT_SPLIT_DECISIONS
    assert rb.objective_value == pytest.approx(ra.objective_value, rel=1e-12)


# --- unit: the sizes of a design of exactly k groups --------------------------------------------------------------

def _compositions(n, Q, k):
    """Every multiset of k group sizes from 2 to 2Q that sums to n."""
    return [c for c in itertools.combinations_with_replacement(range(2, 2 * Q + 1), k) if sum(c) == n]


@settings(max_examples=200, deadline=None)
@given(Q=st.integers(1, 4), n=st.integers(2, 26), extra=st.integers(0, 3))
def test_property_the_k_side_sizes_are_exactly_those_of_the_designs_of_k_groups(Q, n, extra):
    """Property: over every arm size, Q and group count k from the least upward, a size lies in
    _count_sizes(n, Q, k) exactly when some design of exactly k groups holds a group of that size."""
    k = -(-n // (2 * Q)) + extra
    if k > n // 2:
        return
    lo, hi = columns._count_sizes(n, Q, k)
    seen = {m for c in _compositions(n, Q, k) for m in c}
    assert seen == set(range(lo, hi + 1))


def test_the_k_side_sizes_at_ninety_markets_admit_every_size():
    """At 90 markets and Q = 2 a design of 23 groups is 22 groups of four and a pair, or 21 and two triples: the k
    side holds every group, and the gate leaves the proof as it was."""
    assert columns._count_sizes(90, 2, 23) == (2, 4)
    assert columns._count_sizes(32, 2, 8) == (4, 4)
    assert columns._count_sizes(52, 3, 9) == (4, 6)


# --- unit: the gate -----------------------------------------------------------------------------------------------

def _plan(seed, n, Q, count_end=False):
    pool, k, root = _setup(seed, n, Q, count_end=count_end)
    z, rows = _start(pool, root, k, Q)
    keep = np.flatnonzero(root.reduced_costs <= columns._up(z - Fraction(root.bound)))
    return pool, k, root, keep, z, columns._count_plan(pool, root, keep, k, Q, z)


def test_the_gate_leaves_the_proof_alone_when_the_k_side_holds_every_survivor():
    pool, k, root, keep, z, (decision, keep_k, _) = _plan(0, 18, 2)
    assert columns._count_sizes(18, 2, k) == (2, 4)
    assert decision == "no_effect" and np.array_equal(keep_k, keep)


def test_the_gate_runs_the_k_side_alone_when_the_root_duals_close_the_other():
    pool, k, root, keep, z, (decision, keep_k, base) = _plan(*SIGMA, count_end=True)
    assert root.sigma > 0 and Fraction(base) > z
    assert base == columns._down(Fraction(root.bound) + Fraction(root.sigma))
    assert decision == "k_side"
    lo, hi = columns._count_sizes(SIGMA[1], SIGMA[2], k)
    s = _sizes(pool, keep_k)
    assert ((s >= lo) & (s <= hi)).all() and set(keep_k) < set(keep)


def test_the_gate_skips_the_split_when_the_root_lp_lies_in_the_k_side_and_the_other_side_is_open():
    pool, k, root, keep, z, (decision, keep_k, base) = _plan(*OPEN, count_end="open")
    assert root.sigma > 0 and Fraction(base) <= z
    sz = (root.primal_members >= 0).sum(axis=1)
    assert (sz == 4).all()
    assert decision == "no_gain" and np.array_equal(keep_k, keep)


def test_the_gate_splits_with_the_tail_lp_when_the_root_lp_leaves_the_k_side():
    pool, k, root, keep, z, (decision, keep_k, base) = _plan(*FREE)
    assert root.sigma == 0.0
    sz = (root.primal_members >= 0).sum(axis=1)
    assert root.primal_x[sz != 4].sum() > 0
    assert decision == "both" and keep_k.size < keep.size


class _Unread:
    """Stands in for a pool's members where the gate must not read them."""

    def __getitem__(self, key):
        raise AssertionError("the gate read the survivors' members")


def test_the_gate_decides_no_effect_from_the_size_range_alone():
    """At 18 markets and Q = 2 a design of k groups can hold every size from 2 to 2Q, so every survivor fits and the
    gate decides without reading one (at 90 markets and Q = 2 the same holds over a million survivors)."""
    pool, k, root = _setup(0, 18, 2)
    assert columns._count_sizes(18, 2, k) == (2, 4)
    keep = np.arange(len(pool))
    d, keep_k, base = columns._count_plan(dataclasses.replace(pool, members=_Unread()), root, keep, k, 2,
                                          Fraction(10 ** 6))
    assert d == "no_effect" and np.array_equal(keep_k, keep) and base is None


def test_the_gate_reads_the_survivors_when_one_end_of_the_range_binds():
    """SIGMA's range is 4 to 4 (the top is 2Q, the bottom is not 2): the gate must read the sizes."""
    pool, k, root, keep, z, (decision, keep_k, base) = _plan(*SIGMA, count_end=True)
    lo, hi = columns._count_sizes(SIGMA[1], SIGMA[2], k)
    assert hi == 2 * SIGMA[2] and lo > 2 and decision == "k_side"
    with pytest.raises(AssertionError, match="read the survivors"):
        columns._count_plan(dataclasses.replace(pool, members=_Unread()), root, keep, k, SIGMA[2], z)


def test_the_gate_keeps_the_tail_open_when_k_plus_one_groups_exactly_fit():
    """At 7 markets and Q = 2, k = 2 and k + 1 = 3 = n // 2: two pairs and a triple are a design of k + 1 groups,
    so with L + sigma under the cutoff the gate may not call the tail impossible."""
    pool, k, root = _setup(0, 7, 2)
    assert k == 2 and k + 1 == 7 // 2 and columns._count_sizes(7, 2, k) == (3, 4)
    cut = Fraction(float(pool.cost_up.sum())) + 1
    d, keep_k, base = columns._count_plan(pool, root, np.arange(len(pool)), k, 2, cut)
    assert Fraction(base) <= cut and d in ("no_gain", "both")


def test_a_design_of_k_plus_one_groups_at_n_over_two_is_the_optimum_the_split_returns():
    """At 7 markets and Q = 2 with the groups of three and four priced up, the optimum is two pairs and a triple,
    k + 1 = n // 2 groups. The split returns it."""
    pool, k, root = _cheap_pairs(n=7, Q=2, seed=3)
    out = _proof(pool, root, k, 2, True)
    assert out["search"] == "proved" and out["count_split"] in ("both", "no_gain")
    assert len(out["rows"]) == k + 1
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, 2), rel=1e-12)


def test_the_gate_reads_a_root_without_its_primal_as_holding_no_mass_outside():
    pool, k, r0 = _setup(*FREE)
    root = dataclasses.replace(r0, primal_members=None, primal_x=None)
    z, _ = _start(pool, root, k, FREE[2])
    keep = np.flatnonzero(root.reduced_costs <= columns._up(z - Fraction(root.bound)))
    assert columns._count_plan(pool, root, keep, k, FREE[2], z)[0] == "no_gain"


# --- unit: the proof over the two sides ---------------------------------------------------------------------------

@pytest.mark.parametrize("panel,count_end", [(SIGMA, False), (SIGMA, True), (OPEN, False), (OPEN, True),
                                             (FREE, False), (NOLP, False), (NOLP, True), ((7, 16, 2), False),
                                             ((7, 16, 2), True), ((0, 12, 3), False), ((0, 12, 3), True),
                                             ((2, 18, 3), False), ((2, 18, 3), True)])
def test_the_split_proves_the_optimum_the_unsplit_proof_proves(panel, count_end):
    """At the root the solver returns and, on the arms of n = 2Qk markets, at the far end of its segment of optimal
    roots (where SIGMA's gate runs the k side alone): the same optimum."""
    pool, k, root = _setup(*panel, count_end=count_end)
    a = _proof(pool, root, k, panel[2], False)
    b = _proof(pool, root, k, panel[2], True)
    assert a["search"] == b["search"] == "proved"
    assert _cost(pool, b["rows"]) == pytest.approx(_cost(pool, a["rows"]), rel=1e-12)
    assert _cost(pool, b["rows"]) == pytest.approx(_optimum(pool, root, k, panel[2]), rel=1e-12)


def test_the_k_side_searches_only_its_groups_and_the_tail_searches_k_plus_one(monkeypatch):
    pool, k, root = _setup(*FREE)
    calls, real = [], vtree.search

    def spy(pool_, root_, keep, kk, best, limit, **kw):
        calls.append((np.asarray(keep).copy(), int(kk), kw.get("budget")))
        return real(pool_, root_, keep, kk, best, limit, **kw)
    monkeypatch.setattr(vtree, "search", spy)
    out = _proof(pool, root, k, FREE[2], True)
    assert out["count_split"] == "both"
    lo, hi = columns._count_sizes(FREE[1], FREE[2], k)
    first = calls[0]
    assert first[1] == k and ((_sizes(pool, first[0]) >= lo) & (_sizes(pool, first[0]) <= hi)).all()
    for keep, kk, _ in calls[1:]:
        assert kk == k + 1


def test_the_k_side_alone_runs_one_tree_over_its_groups(monkeypatch):
    """On SIGMA's arm the gate runs the k side alone: one tree, over the groups a design of k groups can hold, at
    the root's budget, and its nodes are the proof's."""
    pool, k, root = _setup(*SIGMA, count_end=True)
    calls, real = [], vtree.search

    def spy(pool_, root_, keep, kk, best, limit, **kw):
        calls.append((np.asarray(keep).copy(), int(kk), kw.get("budget")))
        return real(pool_, root_, keep, kk, best, limit, **kw)
    monkeypatch.setattr(vtree, "search", spy)
    out = _proof(pool, root, k, SIGMA[2], True)
    assert out["count_split"] == "k_side" and out["count_split_tail"] == "none"
    assert len(calls) == 1 and calls[0][1] == k and calls[0][2][1] == root.bound
    lo, hi = columns._count_sizes(SIGMA[1], SIGMA[2], k)
    s = _sizes(pool, calls[0][0])
    assert ((s >= lo) & (s <= hi)).all() and out["kept"] == calls[0][0].size
    assert out["nodes"] == out["count_split_k_nodes"]


def _cheap_pairs(n=12, Q=2, seed=5):
    """An arm whose groups of four cost more than their pairs: the optimum is all pairs, a design of more than k
    groups, so the k + 1 side's tree finds it."""
    pool, k, root = _setup(seed, n, Q)
    sz = (pool.members >= 0).sum(axis=1)
    pool = dataclasses.replace(pool, cost=np.where(sz == 2, pool.cost * 1e-3, pool.cost + 10.0),
                               cost_lo=np.where(sz == 2, pool.cost_lo * 1e-3, pool.cost_lo + 10.0),
                               cost_up=np.where(sz == 2, pool.cost_up * 1e-3, pool.cost_up + 10.0))
    return pool, k, columns.root_lp(pool, k)


def test_the_searched_tail_pairs_its_lp_bound_with_its_lp_reduced_costs(monkeypatch):
    """The k + 1 side's tree takes its budget from its own LP: base and reduced costs at the same multipliers (a
    base from one and reduced costs from another bound nothing)."""
    pool, k, root = _cheap_pairs()
    lps, calls = [], []
    real_lp, real_search = columns._tail_lp, vtree.search

    def lp_spy(pool_, cols, kk, cut, **kw):
        r = real_lp(pool_, cols, kk, cut, **kw)
        lps.append((np.asarray(cols).copy(), r))
        return r

    def spy(pool_, root_, keep, kk, best, limit, **kw):
        calls.append((np.asarray(keep).copy(), int(kk), kw.get("budget")))
        return real_search(pool_, root_, keep, kk, best, limit, **kw)
    monkeypatch.setattr(columns, "_tail_lp", lp_spy)
    monkeypatch.setattr(vtree, "search", spy)
    out = _proof(pool, root, k, 2, True)
    assert out["count_split"] == "both" and out["count_split_tail"] == "searched"
    (cols, (bound, rc)), (keep_t, kk, (tail_rc, tail_base)) = lps[0], calls[1]
    assert kk == k + 1 and tail_base == columns._down(bound) == out["count_split_tail_bound"]
    assert set(keep_t) <= set(cols)
    assert np.array_equal(np.asarray(tail_rc)[keep_t], np.asarray(rc[keep_t]))
    assert not np.array_equal(np.asarray(tail_rc)[keep_t], np.asarray(root.reduced_costs)[keep_t])


def test_the_tail_lp_bound_is_at_least_the_root_duals_bound():
    """The k + 1 side's LP has the root's survivors and one more group: its bound is at least the root's L + sigma
    (up to rounding), and it closes the side on the FREE panel."""
    pool, k, root = _setup(*FREE)
    out = _proof(pool, root, k, FREE[2], True)
    assert out["count_split"] == "both" and out["count_split_tail"] == "lp"
    assert out["count_split_lp_seconds"] > 0.0 and out["count_split_tail_nodes"] == 0
    assert out["count_split_tail_bound"] >= _cost(pool, out["rows"])
    assert out["count_split_tail_bound"] >= columns._down(Fraction(root.bound) + Fraction(root.sigma))


def test_the_elastic_tail_lp_closes_a_side_whose_plain_lp_has_no_point(monkeypatch):
    """NOLP's k + 1 survivors cover every market, but no fractional cover by them has k + 1 groups: the plain LP
    has no point. The elastic count row's slack is positive at the optimum, its price lifts the Lagrangian bound
    past the cutoff, and the side closes on its one LP, with no tree."""
    pool, k, root = _setup(*NOLP)
    seen, real = [], columns._tail_lp

    def spy(pool_, cols, kk, cut, **kw):
        seen.append(np.asarray(cols).copy())
        return real(pool_, cols, kk, cut, **kw)
    monkeypatch.setattr(columns, "_tail_lp", spy)
    out = _proof(pool, root, k, NOLP[2], True)
    assert out["count_split"] == "both" and out["count_split_tail"] == "lp"
    assert out["count_split_tail_nodes"] == 0 and out["nodes"] == out["count_split_k_nodes"]
    assert out["count_split_tail_bound"] > _cost(pool, out["rows"])
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, NOLP[2]), rel=1e-12)
    res, _, _ = columns._lp(pool, seen[0], np.arange(NOLP[1]), k + 1, ())
    assert res is None                                  # the plain LP over the same groups has no point


def test_the_elastic_tail_lp_gives_the_plain_lps_bound_when_the_plain_lp_has_a_point():
    """Where a fractional cover of k + 1 groups exists, the slack is zero at the optimum (its price exceeds the count
    row's dual) and the elastic LP's bound is the plain LP's, the two computed independently."""
    for panel in (FREE, OPEN, (2, 18, 3)):
        pool, k, root = _setup(*panel)
        n, cols = panel[1], np.arange(len(pool))
        res, _, scale = columns._lp(pool, cols, np.arange(n), k + 1, ())
        pi = np.asarray(res.eqlin.marginals) / scale
        sigma = max(-float(res.ineqlin.marginals[0]) / scale, 0.0)
        _, plain = columns._bound_from(pool, cols, np.arange(n), k + 1, [], pi, sigma, np.zeros(0), restrict=True)
        cut = Fraction(float(pool.cost.sum()))
        bound, rc = columns._tail_lp(pool, cols, k, cut)
        assert float(bound) == pytest.approx(float(plain), rel=1e-9)
        assert np.asarray(rc).shape[0] == len(pool)


def test_without_numba_the_scipy_tail_lp_gives_the_engines_bound(monkeypatch):
    """A numba-less install solves the tail LP by scipy, and the program is the same one. On FREE the count row
    asks for k + 1 groups and its dual enters the bound, which sits well above the root's; on the survivors NOLP's
    proof hands the tail, the plain LP has no point and the bound comes from the slack of the elastic row. On
    both the scipy bound is the engine's to rounding."""
    pool, k, root = _setup(*FREE)
    cases = [(pool, k, np.arange(len(pool)), Fraction(float(pool.cost.sum())), float(root.bound))]
    pool, k, root = _setup(*NOLP)
    seen, real = [], columns._tail_lp

    def spy(pool_, cols, kk, cut, **kw):
        seen.append((np.asarray(cols).copy(), cut))
        return real(pool_, cols, kk, cut, **kw)
    with monkeypatch.context() as patch:
        patch.setattr(columns, "_tail_lp", spy)
        _proof(pool, root, k, NOLP[2], True)
    assert columns._lp(pool, seen[0][0], np.arange(NOLP[1]), k + 1, ())[0] is None
    cases.append((pool, k) + seen[0] + (float(root.bound),))
    for pool, k, cols, cut, root_bound in cases:
        engine = columns._tail_lp(pool, cols, k, cut)
        with monkeypatch.context() as patch:
            patch.setattr(columns, "_NUMBA", False)
            made = []
            patch.setattr(columns, "CoverLP", lambda *a, **kw: made.append(1))
            plain = columns._tail_lp(pool, cols, k, cut)
        assert made == []                                   # the scipy path made no engine LP
        assert engine is not None and plain is not None
        assert float(plain[0]) == pytest.approx(float(engine[0]), rel=1e-9)
        assert float(plain[0]) > 1.2 * root_bound           # the k + 1 groups cost something the root's k do not


def test_the_elastic_price_is_sixty_four_times_the_cutoff_and_one_at_a_zero_cutoff():
    assert columns._slack_price(Fraction(3, 2)) == 96.0
    assert columns._slack_price(Fraction(-3, 2)) == 96.0
    assert columns._slack_price(Fraction(0)) == 1.0
    assert columns._slack_price(Fraction(10) ** 400) == 1.0          # past the doubles: one, the bound stays valid
    assert columns._slack_price(Fraction(1, 10 ** 400)) == 1.0       # below them: one


def test_the_tail_lp_returns_none_when_highs_returns_no_optimum(monkeypatch):
    """Without numba the tail LP is the scipy call; the engine's statuses are in
    ``test_pangeo_tail_clique_engine.py``."""
    pool, k, root = _setup(*FREE)
    monkeypatch.setattr(columns, "_NUMBA", False)
    fail = type("R", (), {"status": 2})()
    monkeypatch.setattr(columns, "_linprog", lambda *a, **kw: fail)
    assert columns._tail_lp(pool, np.arange(len(pool)), k, Fraction(1)) is None


def test_a_market_no_tail_survivor_covers_leaves_the_tail_lp_without_a_point():
    """The elastic row restores the count, not the cover: with a market in no group, the LP has no point and the
    side falls back to its tree at the root's duals."""
    pool, k, root = _setup(*FREE)
    cols = np.flatnonzero(~(pool.members == 0).any(axis=1))
    assert columns._tail_lp(pool, cols, k, Fraction(1)) is None


def test_the_counts_add_up():
    pool, k, root = _setup(*FREE)
    out = _proof(pool, root, k, FREE[2], True)
    assert out["nodes"] == out["count_split_k_nodes"] + out["count_split_tail_nodes"]
    assert out["work"] >= 0 and out["kept"] > 0


def test_a_tail_design_cheaper_than_the_k_sides_is_returned(monkeypatch):
    """When the cheapest design has more than k groups, the tail's tree finds it (:func:`_cheap_pairs`). The proof
    starts from three groups of four, so neither the start nor the k side holds the all-pairs optimum, and the
    k + 1 side's tree is the one that returns it."""
    pool, k, root = _cheap_pairs()
    n = int(pool.unit_indices.size)
    rows = np.asarray([columns.column_index(g, n) for g in [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)]])
    z = sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))
    found, real = [], vtree.search

    def spy(pool_, root_, keep, kk, best, limit, **kw):
        res = real(pool_, root_, keep, kk, best, limit, **kw)
        found.append((int(kk), res.rows.size))
        return res
    monkeypatch.setattr(vtree, "search", spy)
    out = columns._search_from(pool, root, k, 2, 10**8, z, rows, count_split=True)
    assert out["search"] == "proved" and out["count_split_tail"] == "searched"
    assert found[-1][0] == k + 1 and found[-1][1] > 0
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, 2), rel=1e-12)
    assert (_sizes(pool, out["rows"]) == 2).all() and len(out["rows"]) > k


# --- properties ---------------------------------------------------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 16), Q=st.integers(1, 3),
       force=st.sampled_from([None, "k_side", "both"]))
def test_property_the_split_returns_the_optimal_cost_on_every_small_panel(seed, n, Q, force):
    """Property: across arm sizes, Q and panels, and with the gate's decision forced to either split, the proof over
    the two sides returns a design whose cost is the brute-force optimum, the unsplit proof's."""
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    if force is not None:
        real = columns._count_plan

        def forced(pool_, root_, keep, k_, Q_, cut, pair=None):
            d, keep_k, base = real(pool_, root_, keep, k_, Q_, cut, pair=pair)
            lo, hi = columns._count_sizes(pool_.unit_indices.size, Q_, k_)
            s = (pool_.members[keep] >= 0).sum(axis=1)
            inside = keep[(s >= lo) & (s <= hi)]
            if force == "k_side" and d != "k_side":       # the k side alone is exact only when no tail design fits
                return d, keep_k, base
            duals = root_ if pair is None else pair       # the bound and sigma of one LP (the cut LP's with cuts)
            return force, inside, columns._down(Fraction(duals.bound) + Fraction(float(duals.sigma)))
        columns._count_plan, saved = forced, real
    try:
        out = _proof(pool, root, k, Q, True)
    finally:
        if force is not None:
            columns._count_plan = saved
    assert out["search"] == "proved"
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, Q), rel=1e-12, abs=1e-12)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 16), Q=st.integers(1, 3))
def test_property_the_gate_never_drops_a_design_of_exactly_k_groups(seed, n, Q):
    """Property: the k side's groups hold every survivor a design of exactly k groups can use, and a "k_side"
    decision is taken only when no design of at least k + 1 groups can lie below the cutoff."""
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    z, rows = _start(pool, root, k, Q)
    keep = np.flatnonzero(root.reduced_costs <= columns._up(z - Fraction(root.bound)))
    decision, keep_k, base = columns._count_plan(pool, root, keep, k, Q, z)
    lo, hi = columns._count_sizes(n, Q, k)
    s = (pool.members[keep] >= 0).sum(axis=1)
    assert set(keep[(s >= lo) & (s <= hi)]) <= set(keep_k)
    if decision == "k_side":
        assert k + 1 > n // 2 or Fraction(base) > z


def _cheapest_by_count(members, cost_up, n):
    """Every exact cover of the n markets by the groups ``members`` (rows padded with -1), enumerated: the least
    cost (each group's rounded up, as the proof's cutoff is) at each group count. An oracle for arms of at most 10
    markets that shares no code with the gate or the trees."""
    first = {}
    for j in range(len(members)):
        m = members[j][members[j] >= 0]
        first.setdefault(int(m.min()), []).append((sum(1 << int(i) for i in m), j))
    best = {}

    def walk(used, g, cost):
        if used == (1 << n) - 1:
            best[g] = min(best.get(g, cost), cost)
            return
        low = next(i for i in range(n) if not used >> i & 1)
        for mask, j in first.get(low, []):
            if not used & mask:
                walk(used | mask, g + 1, cost + Fraction(float(cost_up[j])))
    walk(0, 0, Fraction(0))
    return best


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 10), Q=st.integers(1, 3))
def test_property_the_root_bound_on_more_groups_is_below_every_such_design(seed, n, Q):
    """Property: L + sigma, the gate's bound on a design of at least k + 1 groups, is at most the cost of each such
    design, and the k side's sizes hold every design of exactly k groups (brute force over every exact cover)."""
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    best = _cheapest_by_count(pool.members, pool.cost_up, n)
    assert min(best) == k
    base = columns._down(Fraction(root.bound) + Fraction(float(max(root.sigma, 0.0))))
    for g, c in best.items():
        if g >= k + 1:
            assert Fraction(base) <= c
    keep = np.arange(len(pool))
    lo, hi = columns._count_sizes(n, Q, k)
    cut = max(best.values()) + 1
    d, keep_k, base_g = columns._count_plan(pool, root, keep, k, Q, cut)
    if base_g is not None:
        assert all(Fraction(base_g) <= c for g, c in best.items() if g >= k + 1)
    if d in ("k_side", "both"):
        assert _cheapest_by_count(pool.members[keep_k], pool.cost_up[keep_k], n).get(k) == best[k]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 10), Q=st.integers(1, 3), share=st.floats(0.2, 1.0),
       cut=st.sampled_from(["zero", "low", "every", "huge", "negative"]))
def test_property_the_tail_lp_bound_is_below_every_design_of_k_plus_one_groups(seed, n, Q, share, cut):
    """Property: over any subset of the groups and any cutoff (zero, negative and past the doubles among them), the
    elastic LP's bound is at most the cost of each design of at least k + 1 groups by those groups (brute force over
    every exact cover, each group at its cost's lower bound). The bound holds at any multipliers of the right signs,
    so the slack's price and the cutoff decide its strength, not its validity."""
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    cols = np.flatnonzero(np.random.default_rng(seed).random(len(pool)) < share)
    assume(cols.size > 0)
    c = {"zero": Fraction(0), "low": Fraction(float(pool.cost.min())), "every": Fraction(float(pool.cost.sum())),
         "huge": Fraction(10) ** 400, "negative": -Fraction(float(pool.cost.sum()))}[cut]
    out = columns._tail_lp(pool, cols, k, c)
    best = _cheapest_by_count(pool.members[cols], pool.cost_lo[cols], n)
    if out is not None:
        assert all(Fraction(out[0]) <= v for g, v in best.items() if g >= k + 1)
    else:                                               # no point: no exact cover by the groups, of any count
        assert not best


# --- the streamed path ---------------------------------------------------------------------------------------------

def _streamed(Y, n, Q, **kw):
    from mlsynth.utils.pangeo_helpers import streamed
    pool = columns.score_columns(np.arange(n), Y, Q)
    start = pool.candidates([columns.column_index(g, n) for g in columns.seed_partition(n)])
    return streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=10 ** 6, **kw)


def test_the_streamed_proof_takes_the_option_and_reports_the_decision(monkeypatch):
    """With the quick search capped at one node, the streamed path's proof runs, and the option reaches it."""
    monkeypatch.setattr(cover, "STREAMED_QUICK_LIMIT", 1)
    n, Q = 16, 2
    Y = _panel(FREE[0], n)
    _, off = _streamed(Y, n, Q, count_split=False)
    _, on = _streamed(Y, n, Q, count_split=True)
    assert off["search"] == on["search"] == "proved"
    assert on["objective_value"] == pytest.approx(off["objective_value"], rel=1e-12)
    assert off["count_split"] == "off"
    assert on["count_split"] in columns.COUNT_SPLIT_DECISIONS and on["count_split"] != "off"


def test_the_streamed_path_without_a_proof_reports_the_split_off():
    n, Q = 12, 2
    _, d = _streamed(_panel(3, n), n, Q, count_split=True, search_node_limit=0)
    assert d["count_split"] == "off"


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_the_streamed_path_refuses_a_count_split_that_is_not_a_bool(bad):
    with pytest.raises(MlsynthConfigError, match="count_split"):
        _streamed(_panel(0, 8), 8, 2, count_split=bad)


# --- edge cases ---------------------------------------------------------------------------------------------------

def test_pairs_only_admit_no_tail_and_the_split_has_no_effect():
    pool, k, root = _setup(0, 10, 1)
    out = _proof(pool, root, k, 1, True)
    assert out["count_split"] == "no_effect" and out["search"] == "proved"


def test_one_group_arm():
    """n <= 2Q: k = 1 and the k side is the whole arm as one group."""
    pool, k, root = _setup(0, 4, 2)
    assert k == 1 and columns._count_sizes(4, 2, 1) == (4, 4)
    out = _proof(pool, root, k, 2, True)
    assert out["search"] == "proved"
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, 2), rel=1e-12)


def test_no_tail_design_exists_when_k_plus_one_groups_need_more_markets():
    """At 6 markets and Q = 3, k = 1 and two groups need 4 markets: k + 1 <= n // 2, the tail is open. At 5 markets
    and Q = 2, k = 2 and three groups need 6 markets: no tail design, the k side alone."""
    pool, k, root = _setup(3, 5, 2)
    assert k + 1 > 5 // 2
    z, _ = _start(pool, root, k, 2)
    keep = np.flatnonzero(root.reduced_costs <= columns._up(z - Fraction(root.bound)))
    d, _, _ = columns._count_plan(pool, root, keep, k, 2, z)
    assert d in ("no_effect", "k_side")
    out = _proof(pool, root, k, 2, True)
    assert out["search"] == "proved"
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, 2), rel=1e-12)


def test_a_failed_tail_lp_falls_back_to_the_root_duals(monkeypatch):
    pool, k, root = _setup(*FREE)
    monkeypatch.setattr(columns, "_tail_lp", lambda *a, **kw: None)
    out = _proof(pool, root, k, FREE[2], True)
    assert out["count_split"] == "both" and out["count_split_tail"] == "lp_failed"
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, FREE[2]), rel=1e-12)


def test_a_k_side_stopped_by_its_cap_leaves_the_tail_unsearched():
    pool, k, root = _setup(*FREE)
    z, rows = _start(pool, root, k, FREE[2])
    out = columns._search_from(pool, root, k, FREE[2], 1, z, rows, count_split=True)
    assert out["search"] == "node_limit" and out["count_split_tail"] == "not_run"
    assert out["count_split_tail_nodes"] == 0


def test_the_tail_gets_what_the_k_side_left_of_both_limits(monkeypatch):
    pool, k, root = _setup(*FREE)
    seen, real = [], vtree.search

    def spy(pool_, root_, keep, kk, best, limit, **kw):
        res = real(pool_, root_, keep, kk, best, limit, **kw)
        seen.append((int(kk), int(limit), kw.get("work_limit"), int(res.nodes), int(res.work)))
        return res
    monkeypatch.setattr(vtree, "search", spy)
    monkeypatch.setattr(columns, "_tail_lp", lambda *a, **kw: None)         # the tail is searched
    z, rows = _start(pool, root, k, FREE[2])
    columns._search_from(pool, root, k, FREE[2], 10**6, z, rows, count_split=True, work_limit=10**9)
    assert len(seen) == 2
    (k1, l1, w1, n1, v1), (k2, l2, w2, _, _) = seen
    assert (k1, l1, w1) == (k, 10**6, 10**9) and (k2, l2, w2) == (k + 1, 10**6 - n1, 10**9 - v1)


def test_a_gap_applies_to_both_sides():
    pool, k, root = _setup(*FREE)
    out = _proof(pool, root, k, FREE[2], True, gap=(0.5, 0.0))
    assert out["search"] == "proved"
    best = _optimum(pool, root, k, FREE[2])
    assert _cost(pool, out["rows"]) <= best / 0.5 + 1e-12


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0])
def test_solve_exact_refuses_a_count_split_that_is_not_a_bool(bad):
    with pytest.raises(MlsynthConfigError, match="count_split"):
        columns.solve_exact(np.arange(8), _panel(0, 8), 2, count_split=bad)


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_the_config_refuses_a_count_split_that_is_not_a_bool(bad):
    df = make_seasonal_sales_panel(units_per_arm=6, arms=("A",), T=20, seed=0)
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=1,
               compute_power=False, display_graphs=False, count_split=bad)
    with pytest.raises(MlsynthConfigError, match="count_split"):
        PANGEO(cfg)


def test_the_proof_from_the_first_mips_design_reports_the_decision(monkeypatch):
    """The proof that runs from the first MIP's design, when the quick search stops with no design (the setup of
    test_pangeo_cover's first-MIP test), takes the option and reports its decision too."""
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)
    n, Q = 16, 2
    Y = _panel(FREE[0], n)
    _, on = columns.solve_exact(np.arange(n), Y, Q, count_split=True)
    _, off = columns.solve_exact(np.arange(n), Y, Q, count_split=False)
    assert on["search_start"] == off["search_start"] == "first_mip"
    assert on["count_split"] in columns.COUNT_SPLIT_DECISIONS and on["count_split"] != "off"
    assert off["count_split"] == "off"
    assert on["objective_value"] == pytest.approx(off["objective_value"], rel=1e-12)


# --- report and log -----------------------------------------------------------------------------------------------

def test_the_solve_report_carries_the_decision():
    rep = MipSolveReport.from_diagnostics(dict(backend="search", status="optimal", presolve_retry=False,
                                               mip_rel_gap_requested=0.0, mip_abs_gap_requested=0.0,
                                               gap_enforced=True, objective_value=1.0, solve_seconds=0.0,
                                               count_split="both"))
    assert rep.count_split == "both"
    rep = MipSolveReport.from_diagnostics(dict(backend="highs", status="optimal", presolve_retry=False,
                                               mip_rel_gap_requested=0.0, mip_abs_gap_requested=0.0,
                                               gap_enforced=True, objective_value=1.0, solve_seconds=0.0))
    assert rep.count_split is None


def test_verbose_logs_the_split_and_silence_emits_nothing(caplog):
    """On the root LP alone, where this arm's gate splits both ways; its odd-set cuts raise the bound to the
    optimum, and the gate then searches the k side alone (test_pangeo_oddset.py)."""
    n, Q = 16, 2
    Y = _panel(FREE[0], n)
    with caplog.at_level(logging.INFO, logger=columns.logger.name):
        columns.solve_exact(np.arange(n), Y, Q, count_split=True, verbose=False, odd_set_cuts=False)
    assert not [r for r in caplog.records if r.name == columns.logger.name]
    with caplog.at_level(logging.INFO, logger=columns.logger.name):
        columns.solve_exact(np.arange(n), Y, Q, count_split=True, verbose=True, odd_set_cuts=False)
    lines = [r.getMessage() for r in caplog.records if r.name == columns.logger.name]
    assert any(m.startswith("count split: both") for m in lines)
