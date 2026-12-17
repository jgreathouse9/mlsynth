"""The group-count split in every round of the iterative cutoff (:func:`columns._certify`, ``count_split``).

A round searches every design below its cutoff U. The designs of exactly k groups and those of at least k + 1
partition them, as at the proof's root (:func:`columns._split_search`), so a round can search the two sides in
place of the whole: the gate (:func:`columns._count_plan`) is read at the round's own cutoff, U with no gap and
U's gap target in the last round. Below :math:`L + \\sigma` no design of k + 1 groups lies under the cutoff and the
round is the k side's tree alone, over the groups a design of k groups can hold. A round that finds no design
proves the lesser of U and its tree's lowest leaf whichever way it searched, so the rounds prove what the unsplit
rounds prove, and the first round to find a design returns the optimum.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns, cover, vtree


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _setup(seed, n, Q, T=12):
    pool = columns.score_columns(np.arange(n), _panel(seed, n, T), Q)
    k = columns.min_groups(n, Q, 1)
    return pool, k, columns.root_lp(pool, k)


def _optimum(pool, root, k, Q):
    """The plain search over every group from no incumbent, run to its proof: an oracle that shares no code with
    the rounds, the split or the volume tree."""
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9)
    assert res.status == "proved"
    return float(pool.cost[res.rows].sum())


def _start(pool, root, k, Q):
    s = cover.start_design(pool, root, k, Q)
    rows = np.asarray(s.rows, dtype=np.int64)
    return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0)), rows


def _cost(pool, rows):
    return float(pool.cost[np.asarray(rows, dtype=np.int64)].sum())


def _sizes(pool, rows):
    return (pool.members[np.asarray(rows, dtype=np.int64)] >= 0).sum(axis=1)


def _none():
    return np.zeros(0, dtype=np.int64)


def _rounds(pool, root, k, Q, split, start=True, limit=10**8, **kw):
    """The rounds from the start design (``start``) or from no design."""
    z, rows = _start(pool, root, k, Q) if start else (None, _none())
    return columns._certify(pool, root, k, Q, z, rows, limit, count_split=split, **kw)


def _cheap_pairs(n=12, Q=2, seed=5):
    """An arm whose groups of four cost more than their pairs: the optimum is all pairs, a design of more than k
    groups, so a round that dropped the k + 1 side would miss it."""
    pool, k, root = _setup(seed, n, Q)
    sz = (pool.members >= 0).sum(axis=1)
    pool = dataclasses.replace(pool, cost=np.where(sz == 2, pool.cost * 1e-3, pool.cost + 10.0),
                               cost_lo=np.where(sz == 2, pool.cost_lo * 1e-3, pool.cost_lo + 10.0),
                               cost_up=np.where(sz == 2, pool.cost_up * 1e-3, pool.cost_up + 10.0))
    return pool, k, columns.root_lp(pool, k)


class _Spy:
    """Records every volume tree a round runs: the groups, the group count, the cutoff and the step count."""

    def __init__(self, monkeypatch):
        self.calls, real = [], vtree.search

        def spy(pool_, root_, keep, kk, best, limit, **kw):
            res = real(pool_, root_, keep, kk, best, limit, **kw)
            self.calls.append(dict(keep=np.asarray(keep).copy(), k=int(kk), best=float(best),
                                   iterations=kw.get("iterations"), budget=kw.get("budget"), out=res))
            return res
        monkeypatch.setattr(vtree, "search", spy)


class _Plans:
    """Records every decision of the gate: the cutoff it was read at and what it decided."""

    def __init__(self, monkeypatch):
        self.calls, real = [], columns._count_plan

        def spy(pool_, root_, keep, k_, Q_, cut):
            out = real(pool_, root_, keep, k_, Q_, cut)
            self.calls.append(dict(cut=Fraction(cut), decision=out[0], keep=np.asarray(keep).copy()))
            return out
        monkeypatch.setattr(columns, "_count_plan", spy)


# Panels (seed, markets, Q) from test_pangeo_count_split.py. SIGMA: L + sigma passes the start design's cutoff, so
# every round runs the k side alone. OPEN: L + sigma is under that cutoff, so the rounds below it run the k side
# alone and the rounds above it the whole tree. FREE: sigma = 0 and the root LP holds groups outside the k side, so
# both sides run, the k + 1 side bounded by its LP. NOLP: FREE with a k + 1 side whose LP has no point.
SIGMA = (1, 20, 2)
OPEN = (0, 20, 2)
FREE = (7, 24, 2)
NOLP = (10, 20, 2)
PANELS = [SIGMA, OPEN, FREE, NOLP, (7, 16, 2), (0, 12, 3), (2, 18, 3), (0, 18, 2)]


# --- smoke --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("panel", PANELS)
@pytest.mark.parametrize("start", [True, False])
def test_smoke_split_rounds_prove_the_optimum_the_unsplit_rounds_prove(panel, start):
    pool, k, root = _setup(*panel)
    Q = panel[2]
    a = _rounds(pool, root, k, Q, False, start=start)
    b = _rounds(pool, root, k, Q, True, start=start)
    assert a["search"] == b["search"] == "proved"
    opt = _optimum(pool, root, k, Q)
    assert _cost(pool, b["rows"]) == pytest.approx(opt, rel=1e-12)
    assert _cost(pool, b["rows"]) == pytest.approx(_cost(pool, a["rows"]), rel=1e-12)
    assert b["lower"] <= opt * (1 + 1e-12)


def test_smoke_the_stage_options_run_split_rounds_to_the_optimum(monkeypatch):
    """With the certificate first's options (growth, trial, gate off so the rounds run to the end), the split rounds
    end where the unsplit rounds end."""
    monkeypatch.setattr(cover, "CERTIFY_TRIAL_NODES", 1)
    pool, k, root = _setup(*FREE)
    opts = dict(growth=cover.CERTIFY_GROWTH, trial=True)
    a = _rounds(pool, root, k, 2, False, start=False, **opts)
    b = _rounds(pool, root, k, 2, True, start=False, **opts)
    assert a["search"] == b["search"] == "proved"
    assert _cost(pool, b["rows"]) == pytest.approx(_optimum(pool, root, k, 2), rel=1e-12)


# --- unit: the gate at each round's cutoff ------------------------------------------------------------------------

def test_the_rounds_are_unsplit_by_default(monkeypatch):
    pool, k, root = _setup(*FREE)
    plans = _Plans(monkeypatch)
    z, rows = _start(pool, root, k, 2)
    out = columns._certify(pool, root, k, 2, z, rows, 10**8)
    assert out["search"] == "proved" and plans.calls == []


def test_each_round_reads_the_gate_once_at_its_own_cutoff(monkeypatch):
    """FREE's root LP holds groups outside the k side, so a split can pay at every cutoff: one decision a round,
    read at the round's cutoff (the bound its tree is handed, rounded up), and over the round's own survivors."""
    pool, k, root = _setup(*FREE)
    plans, trees = _Plans(monkeypatch), _Spy(monkeypatch)
    out = _rounds(pool, root, k, 2, True, start=False)
    assert out["search"] == "proved" and len(plans.calls) == out["rounds"] >= 2
    firsts = [c for c in trees.calls if c["k"] == k]             # one tree of k groups a round, split or not
    assert len(firsts) == len(plans.calls)
    for p, c in zip(plans.calls, firsts):
        assert c["best"] == float(columns._up(p["cut"]))
        assert set(c["keep"]) <= set(p["keep"])
        survivors = np.flatnonzero(root.reduced_costs <= columns._up(p["cut"] - Fraction(root.bound)))
        assert np.array_equal(p["keep"], survivors)


def test_rounds_below_the_root_bound_on_more_groups_run_the_k_side_alone(monkeypatch):
    """OPEN's cardinality row binds and its root LP lies in the k side: every round whose cutoff is below
    L + sigma runs one tree, over the groups of the sizes a design of k groups can hold (at the lowest cutoffs every
    survivor is one, and the gate says so), and the rounds above it run the whole tree without reading the
    gate."""
    pool, k, root = _setup(*OPEN)
    plans, trees = _Plans(monkeypatch), _Spy(monkeypatch)
    out = _rounds(pool, root, k, 2, True, start=False)
    assert out["search"] == "proved"
    base = Fraction(columns._down(Fraction(root.bound) + Fraction(root.sigma)))
    lo, hi = columns._count_sizes(OPEN[1], 2, k)
    # below L + sigma the k side is the round's tree; at the lowest cutoffs every survivor is in it already
    assert all(p["cut"] < base and p["decision"] in ("k_side", "no_effect") for p in plans.calls)
    assert "k_side" in [p["decision"] for p in plans.calls]
    assert len(plans.calls) < out["rounds"]                     # the rounds above L + sigma read no gate
    above = 0
    for c in trees.calls:
        s = _sizes(pool, c["keep"])
        inside = bool(((s >= lo) & (s <= hi)).all())
        if Fraction(c["best"]) < base:
            assert inside and c["k"] == k
        elif Fraction(c["best"]) > base:
            above += 1
            assert not inside
    assert above >= 1


def test_the_precheck_reads_the_root_alone_and_opens_only_where_a_split_can_pay():
    """The precheck (:func:`columns._count_open`) takes no survivors. Where a design of k groups can hold groups of
    every size it is closed at every cutoff; where the root LP lies in the k side it is open only below
    L + sigma; where the root LP leaves the k side it is open at every cutoff."""
    pool, k, root = _setup(0, 18, 2)
    L = Fraction(root.bound)
    cuts = [L * Fraction(f) for f in ("1", "1.01", "1.1", "2", "100")]
    assert not any(columns._count_open(pool, root, k, 2)(c) for c in cuts)
    pool, k, root = _setup(*OPEN)
    base = Fraction(columns._down(Fraction(root.bound) + Fraction(root.sigma)))
    may = columns._count_open(pool, root, k, 2)
    assert may(base - Fraction(1, 10**9)) and not may(base) and not may(base * 2)
    pool, k, root = _setup(*FREE)
    may = columns._count_open(pool, root, k, 2)
    assert all(may(Fraction(root.bound) * Fraction(f)) for f in ("1", "1.5", "100"))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 16), Q=st.integers(1, 3),
       f=st.fractions(min_value=Fraction(-2), max_value=Fraction(4)))
def test_property_the_precheck_skips_only_rounds_the_gate_leaves_unsplit(seed, n, Q, f):
    """Property: at any cutoff, over the survivors it leaves, a cutoff the precheck closes is one where the gate
    decides "no_effect" or "no_gain", so a round that skips the gate runs the tree the gate would have run."""
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    L = Fraction(root.bound)
    cut = L + f * abs(L) if L != 0 else f
    keep = np.flatnonzero(root.reduced_costs <= columns._up(cut - L)) if cut >= L else np.zeros(0, np.int64)
    decision = columns._count_plan(pool, root, keep, k, Q, cut)[0]
    if not columns._count_open(pool, root, k, Q)(cut):
        assert decision in ("no_effect", "no_gain")
    if decision in ("k_side", "both"):
        assert columns._count_open(pool, root, k, Q)(cut)


def test_a_round_split_both_ways_searches_the_k_side_then_k_plus_one(monkeypatch):
    pool, k, root = _setup(*FREE)
    plans, trees = _Plans(monkeypatch), _Spy(monkeypatch)
    out = _rounds(pool, root, k, 2, True, start=False)
    assert out["search"] == "proved" and "both" in [p["decision"] for p in plans.calls]
    lo, hi = columns._count_sizes(FREE[1], 2, k)
    for c in trees.calls:
        if c["k"] == k:
            s = _sizes(pool, c["keep"])
            assert ((s >= lo) & (s <= hi)).all()
        else:
            assert c["k"] == k + 1


def test_the_last_round_reads_the_gate_at_its_gap_target(monkeypatch):
    """The last round searches below the incumbent's gap target, so the gate is read there: a tail design between
    the target and the incumbent need not be searched, one below the target must be."""
    pool, k, root = _setup(*OPEN)
    plans = _Plans(monkeypatch)
    z, rows = _start(pool, root, k, 2)
    gap = (0.05, 0.0)
    trees = _Spy(monkeypatch)
    out = columns._certify(pool, root, k, 2, z, rows, 10**8, gap=gap, count_split=True)
    assert out["search"] == "proved"
    assert plans.calls[-1]["cut"] == columns._cutoff(z, gap) < z
    # every round before the last reads the gate at its own cutoff, the one its tree is handed, with no gap
    bests = {c["best"] for c in trees.calls}
    assert all(float(columns._up(p["cut"])) in bests for p in plans.calls[:-1])


def test_the_split_search_hands_the_step_count_to_both_trees(monkeypatch):
    """The cheap-pairs arm, whose k + 1 side the LP leaves open: both trees take the step count they are handed,
    and the tree's default when handed none."""
    pool, k, root = _cheap_pairs()
    trees = _Spy(monkeypatch)
    z, rows = _start(pool, root, k, 2)
    keep = np.flatnonzero(root.reduced_costs <= columns._up(z - Fraction(root.bound)))
    plan = columns._count_plan(pool, root, keep, k, 2, z)
    assert plan[0] == "both"
    out = columns._split_search(pool, root, k, 10**8, z, rows, plan, None, (0.0, 0.0), None, None, iterations=7)
    assert out["count_split_tail"] == "searched"
    assert [(c["k"], c["iterations"]) for c in trees.calls] == [(k, 7), (k + 1, 7)]
    columns._split_search(pool, root, k, 10**8, z, rows, plan, None, (0.0, 0.0), None, None)
    assert [(c["k"], c["iterations"]) for c in trees.calls[2:]] == [(k, None), (k + 1, None)]


def test_the_trial_reruns_its_round_through_the_split_at_the_trial_steps(monkeypatch):
    """OPEN's rounds below L + sigma run the k side alone, and with a trial of 10 nodes its decision round is one
    of them. The trial's rerun is the same round: the same trees, over the same groups, at the trial's step count,
    with the gate read once for the two runs."""
    monkeypatch.setattr(cover, "CERTIFY_TRIAL_NODES", 10)
    pool, k, root = _setup(*OPEN)
    plans, trees = _Plans(monkeypatch), _Spy(monkeypatch)
    out = _rounds(pool, root, k, 2, True, start=False, growth=cover.CERTIFY_GROWTH, trial=True)
    assert out["search"] == "proved"
    trial = [c for c in trees.calls if c["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS]
    assert trial, "the trial did not run"
    best = trial[0]["best"]
    first = [c for c in trees.calls if c["iterations"] is None and c["best"] == best]
    assert [(c["k"], c["keep"].tolist()) for c in first] == [(c["k"], c["keep"].tolist()) for c in trial]
    read = [p for p in plans.calls if float(columns._up(p["cut"])) == best]
    assert len(read) == 1 and read[0]["decision"] == "k_side"
    lo, hi = columns._count_sizes(OPEN[1], 2, k)
    for c in trial:
        s_ = _sizes(pool, c["keep"])
        assert c["k"] == k and ((s_ >= lo) & (s_ <= hi)).all()


def test_split_rounds_hand_their_trees_the_thread_count(monkeypatch):
    pool, k, root = _setup(*FREE)
    calls, real = [], vtree.search

    def spy(*a, **kw):
        calls.append(kw.get("threads"))
        return real(*a, **kw)
    monkeypatch.setattr(vtree, "search", spy)
    out = _rounds(pool, root, k, 2, True, start=False, threads=2)
    assert out["search"] == "proved" and calls and set(calls) == {2}


def test_split_rounds_take_what_is_left_of_both_limits(monkeypatch):
    """Each split round's trees are capped at what the rounds before them left of the node and work budgets."""
    pool, k, root = _setup(*FREE)
    calls, real = [], vtree.search

    def spy(pool_, root_, keep, kk, best, limit, **kw):
        res = real(pool_, root_, keep, kk, best, limit, **kw)
        calls.append((int(limit), kw.get("work_limit"), int(res.nodes), int(res.work)))
        return res
    monkeypatch.setattr(vtree, "search", spy)
    N, W = 10**7, 10**12
    out = _rounds(pool, root, k, 2, True, start=False, limit=N, work_limit=W)
    assert out["search"] == "proved"
    nodes = work = 0
    for limit, wl, n_, w_ in calls:
        assert limit == N - nodes and wl == W - work
        nodes, work = nodes + n_, work + w_
    assert out["nodes"] == nodes and out["work"] == work


def test_a_round_whose_range_holds_every_size_runs_the_unsplit_tree(monkeypatch):
    """At 18 markets and Q = 2 a design of k groups can hold groups of every size: the gate decides from the range
    alone and every round runs exactly the unsplit round's tree."""
    pool, k, root = _setup(0, 18, 2)
    assert columns._count_sizes(18, 2, k) == (2, 4)
    a = _rounds(pool, root, k, 2, False, start=False)
    b = _rounds(pool, root, k, 2, True, start=False)
    for key in ("search", "rounds", "nodes", "work", "lower"):
        assert a[key] == b[key]
    assert np.array_equal(a["rows"], b["rows"])


def test_a_design_of_more_than_k_groups_is_found_by_a_split_round():
    """An arm whose pairs are cheap: the optimum is all pairs, more than k groups. The k side alone would miss it;
    the rounds that split both ways search the k + 1 side and return it."""
    pool, k, root = _cheap_pairs()
    out = _rounds(pool, root, k, 2, True, start=False)
    assert out["search"] == "proved"
    assert (_sizes(pool, out["rows"]) == 2).all() and len(out["rows"]) > k
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, 2), rel=1e-12)


# --- unit: the k + 1 side's multipliers, held from round to round --------------------------------------------------

class _LPs:
    """Counts the k + 1 side's LP solves and the bounds reused from an earlier round's multipliers."""

    def __init__(self, monkeypatch):
        self.solved, self.reused = [], []
        real_lp, real_re = columns._tail_lp, columns._tail_reused

        def lp(pool_, cols, kk, cut, held=None):
            out = real_lp(pool_, cols, kk, cut, held)
            self.solved.append(dict(cols=np.asarray(cols).copy(), cut=Fraction(cut), out=out))
            return out

        def re(pool_, cols, kk, held):
            out = real_re(pool_, cols, kk, held)
            self.reused.append(dict(cols=np.asarray(cols).copy(), out=out))
            return out
        monkeypatch.setattr(columns, "_tail_lp", lp)
        monkeypatch.setattr(columns, "_tail_reused", re)


def _never_reused(monkeypatch):
    """Every round solves its own LP: the reused bound is set below every cutoff."""
    monkeypatch.setattr(columns, "_tail_reused", lambda pool_, cols, kk, held: (-Fraction(10) ** 400, None))


def test_rounds_reuse_an_earlier_rounds_multipliers_where_their_bound_closes_the_side(monkeypatch):
    """FREE's rounds split both ways and the k + 1 side's LP closes the side in each: after the first LP, a round
    prices its survivors at the multipliers the last LP left and solves no LP when that bound passes its cutoff.
    The rounds end exactly as they do with an LP in every round."""
    pool, k, root = _setup(*FREE)
    with monkeypatch.context() as m:
        _never_reused(m)
        lps = _LPs(m)
        every = _rounds(pool, root, k, 2, True, start=False)
        solved_every = len(lps.solved)
    lps = _LPs(monkeypatch)
    held = _rounds(pool, root, k, 2, True, start=False)
    assert solved_every == every["rounds"] >= 3
    assert 1 <= len(lps.solved) < solved_every and len(lps.reused) >= 1
    assert len(lps.solved) + sum(1 for r in lps.reused if r["out"][0] > 0) >= solved_every
    for key in ("search", "rounds", "nodes", "work", "lower"):
        assert every[key] == held[key]
    assert np.array_equal(every["rows"], held["rows"])


def test_a_reused_bound_under_the_cutoff_solves_the_lp_and_holds_its_multipliers(monkeypatch):
    """The cheap-pairs arm's k + 1 side holds the optimum, so its bound falls under a round's cutoff: the round
    tries the held multipliers, then solves its LP, holds the LP's multipliers and searches the side with the LP's
    bound and reduced costs."""
    pool, k, root = _cheap_pairs()
    lps, trees = _LPs(monkeypatch), _Spy(monkeypatch)
    out = _rounds(pool, root, k, 2, True, start=False)
    assert out["search"] == "proved" and len(out["rows"]) > k
    tails = [c for c in trees.calls if c["k"] == k + 1]
    assert tails and lps.solved
    last = lps.solved[-1]
    bound, rc = last["out"]
    assert tails[-1]["budget"][1] == columns._down(bound)
    assert set(tails[-1]["keep"]) <= set(last["cols"])


def test_the_reused_bound_at_the_lps_own_multipliers_is_the_lps_bound():
    pool, k, root = _setup(*FREE)
    z, _ = _start(pool, root, k, 2)
    cols = np.flatnonzero(root.reduced_costs <= columns._up(z - Fraction(root.bound)))
    held = {}
    bound, rc = columns._tail_lp(pool, cols, k, z, held)
    assert set(held) == {"pi", "sigma"} and held["sigma"] >= 0.0
    again, rc2 = columns._tail_reused(pool, cols, k, held)
    assert again == bound
    assert np.array_equal(np.asarray(rc)[cols], np.asarray(rc2)[cols])


def test_the_proof_solves_its_own_tail_lp_and_reuses_none(monkeypatch):
    pool, k, root = _setup(*FREE)
    lps = _LPs(monkeypatch)
    z, rows = _start(pool, root, k, 2)
    out = columns._search_from(pool, root, k, 2, 10**8, z, rows, count_split=True)
    assert out["count_split"] == "both" and len(lps.solved) == 1 and lps.reused == []


def test_a_failed_lp_holds_the_multipliers_of_the_last_lp_that_had_a_point(monkeypatch):
    pool, k, root = _setup(*FREE)
    z, _ = _start(pool, root, k, 2)
    cols = np.flatnonzero(root.reduced_costs <= columns._up(z - Fraction(root.bound)))
    held = {}
    columns._tail_lp(pool, cols, k, z, held)
    kept = dict(held)
    monkeypatch.setattr(columns, "_linprog", lambda *a, **kw: type("R", (), {"status": 2})())
    assert columns._tail_lp(pool, cols, k, z, held) is None
    assert held["sigma"] == kept["sigma"] and np.array_equal(held["pi"], kept["pi"])


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 10), Q=st.integers(1, 3), share=st.floats(0.2, 1.0),
       more=st.floats(0.0, 1.0), cut=st.sampled_from(["low", "every", "huge"]))
def test_property_a_reused_bound_is_below_every_design_of_k_plus_one_groups(seed, n, Q, share, more, cut):
    """Property: multipliers an LP left over some groups, priced over a larger set of groups, bound every design of
    at least k + 1 groups by the larger set (brute force over every exact cover, each group at its cost's lower
    bound), and never pass the LP's own bound over the larger set by more than its rounding: any multipliers of the
    right signs bound, and the LP's are the best."""
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    rng = np.random.default_rng(seed)
    first = np.flatnonzero(rng.random(len(pool)) < share)
    assume(first.size > 0)
    extra = np.flatnonzero(rng.random(len(pool)) < more)
    cols = np.union1d(first, extra)
    c = {"low": Fraction(float(pool.cost.min())), "every": Fraction(float(pool.cost.sum())),
         "huge": Fraction(10) ** 400}[cut]
    held = {}
    assume(columns._tail_lp(pool, first, k, c, held) is not None)
    again, _ = columns._tail_reused(pool, cols, k, held)
    best = _cheapest_by_count(pool.members[cols], pool.cost_lo[cols], n)
    assert all(Fraction(again) <= v for g, v in best.items() if g >= k + 1)


def _cheapest_by_count(members, cost_up, n):
    """Every exact cover of the n markets by the groups ``members``, enumerated: the least cost at each group count
    (the oracle of ``test_pangeo_count_split.py``, which shares no code with the bound)."""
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


# --- solve_exact: the stage and the certificate -------------------------------------------------------------------

def _certify_calls(monkeypatch):
    calls, real = [], columns._certify

    def cert(*a, **kw):
        out = real(*a, **kw)
        calls.append(dict(kw=kw, out=out))
        return out
    monkeypatch.setattr(columns, "_certify", cert)
    return calls


@pytest.mark.parametrize("split", [True, False])
def test_solve_exact_hands_count_split_to_the_stage_and_to_the_certificate_after_a_capped_proof(monkeypatch, split):
    """The stage's rounds and the certificate's rounds after a capped proof split as the proof does: both are
    handed the solve's ``count_split``."""
    n, Q = 14, 3
    Y = _panel(2, n)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    calls = _certify_calls(monkeypatch)
    _, d = columns.solve_exact(np.arange(n), Y, Q, certify_first_node_limit=3, count_split=split)
    assert len(calls) == 2 and "gate" in calls[0]["kw"] and "gate" not in calls[1]["kw"]
    assert [c["kw"]["count_split"] for c in calls] == [split, split]
    assert d["search"] == "proved"


def test_smoke_solve_exact_with_the_stage_and_the_split_proves_the_optimum(monkeypatch):
    """FREE's arm, where the rounds split both ways: the stage on, the solve proves the oracle's optimum."""
    calls = _certify_calls(monkeypatch)
    seed, n, Q = FREE
    pool, k, root = _setup(*FREE)
    _, d = columns.solve_exact(np.arange(n), _panel(seed, n), Q, certify_first_node_limit=10**7)
    assert calls and calls[0]["kw"]["count_split"] is True
    assert d["status"] == "optimal"
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)
    assert d["dual_bound"] <= d["objective_value"] * (1 + 1e-12)


# --- edge ---------------------------------------------------------------------------------------------------------

def test_a_nonpositive_root_bound_runs_the_last_round_alone_with_the_split():
    """Eight markets on two paths, four each: the optimum is zero, the rigorous root bound at or below it, and the
    closed form runs the last round alone, split or not."""
    rng = np.random.default_rng(3)
    base = rng.normal(size=(2, 12)).cumsum(axis=1)
    Y = np.repeat(base, 4, axis=0)
    pool = columns.score_columns(np.arange(8), Y, 2)
    k = columns.min_groups(8, 2, 1)
    root = columns.root_lp(pool, k)
    assert root.bound <= 0.0
    z, rows = _start(pool, root, k, 2)
    out = columns._certify(pool, root, k, 2, z, rows, 3000, count_split=True)
    assert out["search"] == "proved" and out["rounds"] == 1


def test_a_round_stopped_by_its_cap_ends_the_rounds_with_the_bound_proved_before_it():
    pool, k, root = _setup(*FREE)
    full = _rounds(pool, root, k, 2, True, start=False)
    assert full["rounds"] >= 2
    out = _rounds(pool, root, k, 2, True, start=False, limit=1)
    assert out["search"] == "node_limit" and out["lower"] <= _optimum(pool, root, k, 2)


def test_a_failed_tail_lp_falls_back_to_the_root_duals_in_a_round(monkeypatch):
    pool, k, root = _setup(*FREE)
    monkeypatch.setattr(columns, "_tail_lp", lambda *a, **kw: None)
    out = _rounds(pool, root, k, 2, True, start=False)
    assert out["search"] == "proved"
    assert _cost(pool, out["rows"]) == pytest.approx(_optimum(pool, root, k, 2), rel=1e-12)


# --- properties ---------------------------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 16), Q=st.integers(1, 3), start=st.booleans(),
       limit=st.sampled_from([1, 3, 10, 50, 10**8]), gap=st.sampled_from([0.0, 0.01, 0.1]),
       opts=st.sampled_from(["none", "stage"]))
def test_property_split_rounds_never_prove_a_bound_above_the_optimum(seed, n, Q, start, limit, gap, opts):
    """Property: across arm sizes, Q, panels, starts, caps, gaps and the stage's options, the split rounds' bound is
    at most the brute-force optimum, a proved run returns a design within the gap of it, and a proof with no gap
    returns the optimum."""
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    kw = dict(growth=cover.CERTIFY_GROWTH, trial=True) if opts == "stage" else {}
    out = _rounds(pool, root, k, Q, True, start=start, limit=limit, gap=(gap, 0.0), **kw)
    opt = _optimum(pool, root, k, Q)
    tol = 1e-12 * max(1.0, abs(opt))
    assert out["lower"] <= opt + tol
    if out["rows"].size:
        assert sorted(int(u) for g in pool.members[out["rows"]] for u in g if u >= 0) == list(range(n))
    if out["search"] == "proved":
        c = _cost(pool, out["rows"])
        assert opt - tol <= c and (c - opt) <= gap * abs(c) + tol
        if gap == 0.0:
            assert c == pytest.approx(opt, rel=1e-12, abs=1e-12)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 16), Q=st.integers(1, 3), start=st.booleans())
def test_property_split_and_unsplit_rounds_prove_the_same_cost(seed, n, Q, start):
    assume(columns.feasible(n, Q, 1))
    pool, k, root = _setup(seed, n, Q)
    a = _rounds(pool, root, k, Q, False, start=start)
    b = _rounds(pool, root, k, Q, True, start=start)
    assert a["search"] == b["search"] == "proved"
    assert _cost(pool, b["rows"]) == pytest.approx(_cost(pool, a["rows"]), rel=1e-12, abs=1e-12)
