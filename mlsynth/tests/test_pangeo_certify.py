"""PANGEO's certified gap: the iterative cutoff after a capped proof (:func:`columns._certify`).

When the proof from the best design (:func:`columns._search_from`) stops at its cap, rounds of the volume tree search
below the cutoffs ``L (1 + CERTIFY_STEP)^i`` (L the root bound), the last capped at the incumbent's upper bound. A
round that ends with no design proves every design costs at least its cutoff (or the tree's lowest leaf bound, when
lower); a round that ends with a design proves that design optimal. When the rounds' node budget
(``certify_node_limit``) runs out, :func:`columns.solve_exact` returns the best design with the highest bound proved,
reported as a certified gap, and no MIP runs. ``certify_node_limit=0`` leaves a capped proof to the MIP loop, as
before. The oracle is the plain cover search from the root's duals over every group, run to its proof.

A round stopped by its budget certifies nothing, so from the third round on the rounds size the next one from the two
before it (:func:`columns._fit_exponent`): a full step when it is predicted to fit what is left of the node and work
budgets, else the cutoff predicted to use the share ``cover.CERTIFY_FIT`` of it, and no round when that cutoff is at
or below the last one proved. The scripted trees below carry node and work counts, and :class:`_Growing` is a tree
whose count grows by a fixed ratio a step, on which the fixed schedule is an oracle computed here.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, mip, vtree
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport, PangeoCertifiedGapWarning


@pytest.fixture(autouse=True, scope="module")
def _rounds_alone():
    """The budgets here are counted for the rounds alone: no share is kept for the closing search
    (``cover.CERTIFY_CLOSING``), which ``test_pangeo_certify_closing.py`` tests."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(cover, "CERTIFY_CLOSING", 0.0)
        yield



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
    return float(pool.cost[res.rows].sum())


def _seed_design(pool, n):
    rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    return rows, sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))


def _far(root, z_up):
    """The scripted tests need the incumbent at least five steps above the root bound, so no early round is last."""
    assert z_up > Fraction(root.bound) * (1 + Fraction(cover.CERTIFY_STEP)) ** 5


class _Trees:
    """Records every tree the rounds run (keep, incumbent bound, node limit, result); ``script`` replaces the tree
    with a list of outcomes, one a call: ``("none", status, lower)`` for no design or ``("found", status, lower)``
    for the first kept group's design (any rows stand for a design here), with the nodes and the group visits the
    round used as optional fourth and fifth entries (3 nodes and no visits when absent)."""

    def __init__(self, set_attr, script=None):
        self.calls, real, self.script = [], vtree.search, list(script) if script is not None else None

        def tree(pool, root, keep, k, best_up, node_limit, **kw):
            if self.script is None:
                out = real(pool, root, keep, k, best_up, node_limit, **kw)
            else:
                kind, status, lower, *used = self.script.pop(0)
                nodes, work = (used[0] if used else 3), (used[1] if len(used) > 1 else 0)
                rows = np.asarray(keep[:1], dtype=np.int64) if kind == "found" else np.zeros(0, np.int64)
                up = float(pool.cost_up[rows].sum()) if rows.size else float(best_up)
                out = cover.CoverSearch(status, rows, up, float(lower), int(nodes), stage="volume", work=int(work))
            self.calls.append(dict(keep=np.asarray(keep), best_up=best_up, limit=int(node_limit),
                                   work_limit=kw.get("work_limit"), out=out, iterations=kw.get("iterations"),
                                   gap=(kw.get("rel_gap", 0.0), kw.get("abs_gap", 0.0))))
            return out
        set_attr(vtree, "search", tree)


def _exponent(L, best_up):
    """The exponent e of the cutoff L (1 + step)^e a round searched below, from the bound it was handed."""
    return math.log(best_up / float(L)) / math.log(1 + cover.CERTIFY_STEP)


def _growing(L, n1, ratio, per=1):
    """A tree for ``vtree.search`` that places ``n1 * ratio^(e - 1)`` nodes (rounded up) below the cutoff
    L (1 + step)^e, visits ``per`` groups a node, finds no design, and is stopped at its caps when they are lower."""
    def tree(pool, root, keep, k, best_up, node_limit, **kw):
        need = math.ceil(n1 * ratio ** (round(_exponent(L, best_up), 9) - 1) - 1e-9)
        cap = int(node_limit) if kw.get("work_limit") is None else min(int(node_limit), kw["work_limit"] // per)
        used = min(need, cap)
        return cover.CoverSearch("proved" if need <= cap else "node_limit", np.zeros(0, np.int64), float(best_up),
                                 1e300, used, stage="volume", work=used * per)
    return tree


def _fixed_steps(n1, ratio, budget, per=1, work=None):
    """The whole steps the fixed schedule finishes on :func:`_growing`'s tree: step i costs n1 ratio^(i - 1) nodes
    and runs with what the steps before it left."""
    m, left, wleft = 0, budget, work
    while True:
        need = n1 * ratio ** m
        if need > left or (wleft is not None and need * per > wleft):
            return m
        left -= need
        if wleft is not None:
            wleft -= need * per
        m += 1


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_the_rounds_prove_the_optimum_from_a_poor_design():
    """Smoke: from the seed design of a 12-unit Q = 2 arm, the rounds end proved with the optimum and a rigorous
    lower bound at or below it."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**8)
    z = _optimum(pool, root, k, Q)
    assert out["search"] == "proved" and out["stage"] == "certify" and out["rounds"] >= 1
    assert float(pool.cost[out["rows"]].sum()) == pytest.approx(z, rel=1e-9)
    assert out["lower"] <= z * (1 + 1e-12) and np.isfinite(out["lower"]) and out["nodes"] > 0


def test_smoke_solve_exact_certifies_a_capped_proof_without_a_mip(monkeypatch):
    """Smoke: a 14-unit Q = 3 arm whose quick search and proof both stop at their caps is proved by the rounds, and
    no MIP runs."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    mips = []
    _, d = columns.solve_exact(idx, Y, Q, solve=lambda c, i, **kw: mips.append(1) or mip.solve_partition(c, i, **kw))
    assert mips == [] and d["mip_solves"] == 0 and d["search"] == "proved" and d["backend"] == "search"
    assert d["certify_rounds"] >= 1 and d["status"] == "optimal"
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)


# --- unit: the rounds ---------------------------------------------------------------------------------------------

def test_each_round_searches_below_its_cutoff_over_the_groups_that_cutoff_keeps(monkeypatch):
    """The i-th round's incumbent bound is the least double at or above L (1 + step)^i, and its groups are those
    whose reduced cost is at most that cutoff less L."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    L = Fraction(root.bound)
    trees = _Trees(monkeypatch.setattr, script=[("none", "proved", 1e300)] * 2 + [("none", "node_limit", 0.0)])
    columns._certify(pool, root, k, Q, z_up, rows, 10**6)
    step = Fraction(cover.CERTIFY_STEP)
    for i, call in enumerate(trees.calls[:3], start=1):
        U = L * (1 + step) ** i
        assert call["best_up"] == columns._up(U)
        assert np.array_equal(call["keep"], np.flatnonzero(root.reduced_costs <= columns._up(U - L)))


def test_no_round_searches_above_the_incumbent_and_the_last_is_capped_at_it(monkeypatch):
    """From a poor design through the real tree, every round's bound is at most the incumbent's upper bound, and the
    round that proves is the one capped at it or one that found a cheaper design."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(5, n, Q)
    rows, z_up = _seed_design(pool, n)
    trees = _Trees(monkeypatch.setattr)
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**8)
    assert out["search"] == "proved" and all(c["best_up"] <= columns._up(z_up) for c in trees.calls)
    last = trees.calls[-1]
    assert last["best_up"] == columns._up(z_up) or last["out"].rows.size > 0


def test_a_round_with_no_design_proves_the_lesser_of_its_cutoff_and_its_lowest_leaf(monkeypatch):
    """A proved round with no design bounds every design below by its cutoff, or by the tree's lowest leaf bound
    when that is lower; a later round stopped by its cap leaves that bound standing."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    L = Fraction(root.bound)
    U1 = L * (1 + Fraction(cover.CERTIFY_STEP))
    leaf = float(L) + 0.25 * float(U1 - L)                 # below the first cutoff
    _Trees(monkeypatch.setattr, script=[("none", "proved", leaf), ("none", "node_limit", 0.0)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6)
    assert out["search"] == "node_limit" and out["lower"] == columns._down(Fraction(leaf))
    assert sorted(out["rows"]) == sorted(rows) and out["rounds"] == 2


def test_a_proved_round_with_no_design_and_a_high_leaf_proves_its_cutoff(monkeypatch):
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    L = Fraction(root.bound)
    U1 = L * (1 + Fraction(cover.CERTIFY_STEP))
    _Trees(monkeypatch.setattr, script=[("none", "proved", 1e300), ("none", "node_limit", 0.0)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6)
    assert out["lower"] == columns._down(U1) and out["cutoff"] == columns._down(U1)


def test_a_round_that_finds_and_proves_a_design_ends_the_rounds_with_it(monkeypatch):
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    trees = _Trees(monkeypatch.setattr, script=[("none", "proved", 1e300), ("found", "proved", 0.0)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6)
    assert out["search"] == "proved" and len(trees.calls) == 2
    assert np.array_equal(out["rows"], trees.calls[1]["out"].rows) and out["lower"] == 0.0


def test_a_design_found_by_a_round_its_cap_stopped_is_kept_with_the_earlier_bound(monkeypatch):
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    L = Fraction(root.bound)
    U1 = L * (1 + Fraction(cover.CERTIFY_STEP))
    trees = _Trees(monkeypatch.setattr, script=[("none", "proved", 1e300), ("found", "node_limit", 0.0)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6)
    assert out["search"] == "node_limit" and np.array_equal(out["rows"], trees.calls[1]["out"].rows)
    assert out["lower"] == columns._down(U1)


def test_the_rounds_share_one_node_budget(monkeypatch):
    """Each round gets what the earlier rounds left of the budget, and the rounds together place at most it."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    trees = _Trees(monkeypatch.setattr, script=[("none", "proved", 1e300)] * 3 + [("none", "node_limit", 0.0)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100)
    assert [c["limit"] for c in trees.calls] == [100, 97, 94, 91]
    assert out["nodes"] == 12 and out["search"] == "node_limit"


# --- unit: the growth fit (columns._fit_exponent) -----------------------------------------------------------------
# The histories below are (exponent, (nodes, group visits)) of finished rounds; 10 then 40 nodes a whole step is a
# ratio of 4, so the next whole step is predicted at 160.

_H = [(1.0, (10, 0)), (2.0, (40, 0))]


def test_fewer_than_two_finished_rounds_take_the_full_step():
    assert columns._fit_exponent([], (10, None), 1.0) == (1.0, None)
    assert columns._fit_exponent([(1.0, (50, 500))], (10, 10), 2.0) == (2.0, None)


def test_a_full_step_predicted_to_fit_is_taken():
    assert columns._fit_exponent(_H, (160, None), 3.0) == (3.0, None)          # exactly what is left
    assert columns._fit_exponent(_H, (10**6, None), 3.0) == (3.0, None)


def test_a_full_step_predicted_not_to_fit_gives_the_cutoff_predicted_to_use_the_share():
    e, binding = columns._fit_exponent(_H, (159, None), 3.0)
    assert binding == "nodes" and 2.0 < e < 3.0
    assert 40 * 4 ** (e - 2.0) == pytest.approx(cover.CERTIFY_FIT * 159, rel=1e-12)
    assert 0.5 <= cover.CERTIFY_FIT < 1


def test_the_growth_is_read_over_the_exponents_of_the_two_rounds():
    """Half a step apart, 100 then 200 nodes is a ratio of 4 a whole step: a step and a half on is predicted at
    1,600."""
    hist = [(4.0, (100, 0)), (4.5, (200, 0))]
    assert columns._fit_exponent(hist, (1600, None), 6.0) == (6.0, None)
    e, binding = columns._fit_exponent(hist, (1599, None), 6.0)
    assert binding == "nodes" and 4.5 < e < 6.0
    assert 200 * 4 ** (e - 4.5) == pytest.approx(cover.CERTIFY_FIT * 1599, rel=1e-12)


def test_only_the_last_two_rounds_are_read():
    hist = [(0.5, (1, 0))] + _H
    assert columns._fit_exponent(hist, (159, None), 3.0) == columns._fit_exponent(_H, (159, None), 3.0)


def test_no_round_when_less_is_left_than_the_last_round_used():
    """Every round restarts the tree, so it costs at least the round below it: with less left, none can finish."""
    assert columns._fit_exponent(_H, (39, None), 3.0) == (None, "nodes")


def test_the_whole_step_is_tried_when_no_higher_cutoff_fits_the_share_but_the_last_count_fits_what_is_left():
    """From the last round's count up to that count over the share, no cutoff above the last is predicted to use
    the share. The whole step is tried: a round that finds the optimum costs less than a round that finds
    nothing, which is what the prediction is of."""
    for left in (40, int(40 / cover.CERTIFY_FIT)):
        assert columns._fit_exponent(_H, (left, None), 3.0) == (3.0, None)
    e, binding = columns._fit_exponent(_H, (int(40 / cover.CERTIFY_FIT) + 1, None), 3.0)
    assert binding == "nodes" and 2.0 < e < 2.05


def test_a_prediction_past_the_range_of_a_double_does_not_fit():
    """65 times the visits over a hundredth of a step predicts a whole step past 1e308: it fits no budget, and the
    fitted cutoff is still found."""
    hist = [(1.0, (1, 1)), (1.01, (1, 65))]
    e, binding = columns._fit_exponent(hist, (10, 10**9), 3.0)
    assert binding == "work" and 1.01 < e < 3.0
    assert 65 * 65 ** ((e - 1.01) / 0.01) == pytest.approx(cover.CERTIFY_FIT * 10**9, rel=1e-6)


def test_a_budget_without_growth_or_without_a_limit_is_not_fitted():
    assert columns._fit_exponent([(1.0, (40, 0)), (2.0, (40, 0))], (41, None), 3.0) == (3.0, None)
    assert columns._fit_exponent([(1.0, (50, 0)), (2.0, (40, 0))], (41, None), 3.0) == (3.0, None)
    assert columns._fit_exponent([(1.0, (0, 0)), (2.0, (40, 0))], (41, None), 3.0) == (3.0, None)
    assert columns._fit_exponent([(1.0, (40, 0)), (2.0, (40, 0))], (30, None), 3.0) == (3.0, None)
    assert columns._fit_exponent([(1.0, (50, 0)), (2.0, (40, 0))], (30, None), 3.0) == (3.0, None)
    # the visits grow and have no limit; the nodes have one and do not grow
    assert columns._fit_exponent([(1.0, (40, 10)), (2.0, (40, 1000))], (41, None), 3.0) == (3.0, None)


def test_the_work_budget_is_fitted_as_the_node_budget_is_and_the_lower_cutoff_is_taken():
    hist = [(1.0, (10, 100)), (2.0, (40, 900))]                     # nodes times 4 a step, visits times 9
    e, binding = columns._fit_exponent(hist, (1000, 8000), 3.0)     # 160 nodes fit, 8100 visits do not
    assert binding == "work" and 900 * 9 ** (e - 2.0) == pytest.approx(cover.CERTIFY_FIT * 8000, rel=1e-12)
    by_nodes, _ = columns._fit_exponent(hist, (150, None), 3.0)
    for wleft in (8000, 4000):                                      # neither fits: the nodes bind, then the visits
        by_work, _ = columns._fit_exponent(hist, (10**9, wleft), 3.0)
        e, binding = columns._fit_exponent(hist, (150, wleft), 3.0)
        assert e == min(by_nodes, by_work) and binding == ("nodes" if by_nodes < by_work else "work")
    assert by_work < by_nodes
    assert columns._fit_exponent(hist, (150, 899), 3.0) == (None, "work")
    assert columns._fit_exponent(hist, (39, 8000), 3.0) == (None, "nodes")
    assert columns._fit_exponent(hist, (39, 899), 3.0) == (None, "nodes")
    # the nodes have a fitted cutoff and the visits only the whole step, or the reverse: the whole step is tried
    assert columns._fit_exponent(hist, (150, int(900 / cover.CERTIFY_FIT)), 3.0) == (3.0, None)
    assert columns._fit_exponent(hist, (int(40 / cover.CERTIFY_FIT), 8000), 3.0) == (3.0, None)


@settings(max_examples=300, deadline=None)
@given(a=st.integers(0, 10**6), b=st.integers(1, 10**9), wa=st.integers(0, 10**8), wb=st.integers(1, 10**11),
       d0=st.floats(0.01, 2.0), d1=st.floats(0.01, 2.0), left=st.integers(1, 10**10),
       wleft=st.one_of(st.none(), st.integers(1, 10**12)), more=st.integers(0, 10**10))
def test_property_the_fit_returns_the_whole_step_a_cutoff_inside_it_or_no_round_by_the_state_of_each_budget(
        a, b, wa, wb, d0, d1, left, wleft, more):
    """Property: over histories, budgets and targets, each growing, limited budget is in one of four states: the
    target is predicted to fit it; less is left of it than its last count; its share is at most its last count;
    or it has a fitted cutoff. The fit returns no round exactly when a budget has less left than its last count,
    naming one; else the target when every budget fits or one has no cutoff for its share; else a cutoff strictly
    between the last round's and the target at which every budget is predicted to use at most its share, the
    binding one all of it. More of every budget never turns a round into no round."""
    e0, e1, target = 1.0, 1.0 + d0, 1.0 + d0 + d1
    hist = [(e0, (a, wa)), (e1, (b, wb))]
    live = {name: (u0, u1, lim) for name, u0, u1, lim in (("nodes", a, b, left), ("work", wa, wb, wleft))
            if lim is not None and u1 > u0 > 0}

    def predicted(name, e):
        u0, u1, _ = live[name]
        try:
            return u1 * (u1 / u0) ** ((e - e1) / (e1 - e0))
        except OverflowError:
            return math.inf

    def state(name):
        _, u1, lim = live[name]
        if predicted(name, target) <= lim:
            return "fits"
        if lim < u1:
            return "none"
        return "whole" if cover.CERTIFY_FIT * lim <= u1 else "fitted"

    states = {name: state(name) for name in live}
    e, binding = columns._fit_exponent(hist, (left, wleft), target)
    if "none" in states.values():
        assert e is None and states[binding] == "none"
    elif "whole" in states.values() or all(v == "fits" for v in states.values()):
        assert (e, binding) == (target, None)
    else:
        assert e1 < e < target and states[binding] == "fitted"
        for name in live:
            if states[name] == "fitted":
                assert predicted(name, e) <= cover.CERTIFY_FIT * live[name][2] * (1 + 1e-9)
        assert predicted(binding, e) == pytest.approx(cover.CERTIFY_FIT * live[binding][2], rel=1e-9)
    bigger, _ = columns._fit_exponent(hist, (left + more, None if wleft is None else wleft + more), target)
    assert e is None or bigger is not None


# --- unit: the fitted round in the rounds -------------------------------------------------------------------------

def _scripted(set_attr):
    """The arm the scripted rounds run on. Their node and visit counts are written for a share of one half and for
    rounds one whole step apart, which this sets, so the scenarios do not move with ``cover.CERTIFY_FIT`` or
    ``cover.CERTIFY_GROWTH``."""
    set_attr(cover, "CERTIFY_FIT", 0.5)
    set_attr(cover, "CERTIFY_GROWTH", 1.0)
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    return pool, k, root, rows, z_up, Q, Fraction(root.bound), 1 + Fraction(cover.CERTIFY_STEP)


def _at(L, e):
    """The cutoff of a fitted round of exponent e."""
    return L * Fraction((1 + cover.CERTIFY_STEP) ** e)


_DONE = ("none", "proved", 1e300)
#: A search stopped by its budget with no design: the one run with all that is left (``test_pangeo_certify_tail.py``).
_STOPPED = ("none", "node_limit", 0.0)


def test_the_third_round_is_a_full_step_when_it_is_predicted_to_fit(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("none", "node_limit", 0.0, 160)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 210)          # 160 left, the step predicted at 160
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3) and trees.calls[2]["limit"] == 160
    assert out["fitted"] == 0 and out["unfit"] is None and out["rounds"] == 3
    assert out["lower"] == columns._down(L * step ** 2)


def test_a_full_step_predicted_not_to_fit_is_replaced_by_the_fitted_cutoff(monkeypatch):
    """With 159 nodes left and the step predicted at 160, the third round searches below the fitted cutoff, over the
    groups that cutoff keeps; it finishes, proves its cutoff, and leaves less than it used, so no round is sized
    after it: the one with the 79 left (:func:`columns._tail_exponent`) is stopped and the bound stays."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (80,), _STOPPED + (79,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 209)
    e, _ = columns._fit_exponent(_H, (159, None), 3.0)
    U = _at(L, e)
    assert L * step ** 2 < U < L * step ** 3 and len(trees.calls) == 4
    assert trees.calls[2]["best_up"] == columns._up(U) and trees.calls[2]["limit"] == 159
    assert np.array_equal(trees.calls[2]["keep"], np.flatnonzero(root.reduced_costs <= columns._up(U - L)))
    assert out["search"] == "node_limit" and out["lower"] == columns._down(U) and out["cutoff"] == columns._down(U)
    assert out["fitted"] == 1 and out["unfit"] == "nodes" and out["rounds"] == 4 and out["nodes"] == 209
    assert trees.calls[3]["limit"] == 79
    assert sorted(out["rows"]) == sorted(rows)


def test_a_fitted_round_its_budget_stopped_leaves_the_bound_of_the_round_before(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("none", "node_limit", 0.0, 159)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 209)
    assert out["search"] == "node_limit" and out["lower"] == columns._down(L * step ** 2)
    assert out["fitted"] == 1 and out["unfit"] is None and out["nodes"] == 209


def test_a_fitted_round_with_a_leaf_below_its_cutoff_proves_the_leaf(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    leaf = float(L * step ** 2) * (1 + 1e-6)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("none", "proved", leaf, 80),
                                        _STOPPED + (79,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 209)
    assert out["lower"] == columns._down(Fraction(leaf)) and out["fitted"] == 1


def test_the_whole_step_after_a_fitted_round_is_the_one_it_replaced(monkeypatch):
    """A fitted round that used far less than predicted is followed by the whole step it stood in for, when that is
    now predicted to fit: the grid of whole steps does not move."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (41,),
                                                ("none", "node_limit", 0.0, 118)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 209)
    e, _ = columns._fit_exponent(_H, (159, None), 3.0)
    assert len(trees.calls) == 4 and trees.calls[3]["best_up"] == columns._up(L * step ** 3)
    assert trees.calls[3]["limit"] == 118
    assert out["fitted"] == 1 and out["unfit"] is None and out["lower"] == columns._down(_at(L, e))


def test_the_round_after_a_fitted_round_is_fitted_from_it(monkeypatch):
    """The fit after a fitted round reads that round's exponent and count. Rounds of 1 and 100 nodes with 9,000
    left give a fitted third round; it uses 2,990, which predicts the whole step past the 6,010 left, and the
    fourth round is fitted again, above the third."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (1,), _DONE + (100,), _DONE + (2990,),
                                                ("none", "node_limit", 0.0, 6010)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 9101)
    e1, _ = columns._fit_exponent([(1.0, (1, 0)), (2.0, (100, 0))], (9000, None), 3.0)
    e2, binding = columns._fit_exponent([(2.0, (100, 0)), (e1, (2990, 0))], (6010, None), 3.0)
    assert binding == "nodes" and 2.0 < e1 < e2 < 3.0 and len(trees.calls) == 4
    assert trees.calls[2]["best_up"] == columns._up(_at(L, e1))
    assert trees.calls[3]["best_up"] == columns._up(_at(L, e2))
    assert out["fitted"] == 2 and out["unfit"] is None and out["lower"] == columns._down(_at(L, e1))


def test_no_round_is_sized_when_less_is_left_than_the_last_round_used(monkeypatch):
    """39 nodes left after rounds of 10 and 40: no round can finish, so none is sized to, and the result names the
    node budget. The third search is the one with all that is left (:func:`columns._tail_exponent`,
    ``test_pangeo_certify_tail.py``), below the cutoff that function gives, above the second whole step and on no
    whole step; stopped, it leaves the bound."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOPPED + (39,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89)
    assert len(trees.calls) == 3 and out["rounds"] == 3 and out["nodes"] == 89 and out["search"] == "node_limit"
    e = columns._tail_exponent([(1.0, (10, 0)), (2.0, (40, 0))], (39, None))
    assert e > 2.0 and e != round(e) and trees.calls[2]["best_up"] == columns._up(_at(L, e))
    assert trees.calls[2]["limit"] == 39
    assert out["unfit"] == "nodes" and out["fitted"] == 0 and out["lower"] == columns._down(L * step ** 2)


def test_a_whole_step_predicted_not_to_fit_is_tried_when_the_share_fits_no_cutoff_and_can_prove_a_design(
        monkeypatch):
    """80 nodes left after rounds of 10 and 40: the step is predicted at 160 and the share (40, at one half) fits
    no cutoff above the last, so the whole step is tried with the 80. It finds a design and proves it with 60:
    a round that holds the optimum costs less than its prediction (the 40-geo arm's seventeenth round)."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("found", "proved", 0.0, 60)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 130)
    assert len(trees.calls) == 3 and trees.calls[2]["best_up"] == columns._up(L * step ** 3)
    assert trees.calls[2]["limit"] == 80
    assert out["search"] == "proved" and out["fitted"] == 0 and out["unfit"] is None
    assert np.array_equal(out["rows"], trees.calls[2]["out"].rows)


def test_the_work_limit_fits_the_round_as_the_node_limit_does(monkeypatch):
    """With nodes to spare and 8,000 visits left where the step is predicted at 8,100, the third round is fitted to
    the visits and handed what is left of them; after it fewer visits are left than it used, and the result names
    them. The search with the 3,999 left (:func:`columns._tail_exponent`) is stopped."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10, 100), _DONE + (40, 900), _DONE + (80, 4001),
                                                _STOPPED + (5, 3999)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6, work_limit=9000)
    e, binding = columns._fit_exponent([(1.0, (10, 100)), (2.0, (40, 900))], (10**6 - 50, 8000), 3.0)
    assert binding == "work" and len(trees.calls) == 4 and trees.calls[2]["work_limit"] == 8000
    assert trees.calls[2]["best_up"] == columns._up(_at(L, e)) and trees.calls[3]["work_limit"] == 3999
    assert out["unfit"] == "work" and out["fitted"] == 1 and out["work"] == 9000
    assert out["lower"] == columns._down(_at(L, e))


def test_the_round_at_the_incumbent_is_predicted_at_the_incumbents_cutoff(monkeypatch):
    """An incumbent 2.2 steps above the root bound, 100 nodes left after rounds of 10 and 40: the whole step would
    be predicted at 160, the round below the incumbent at 53, so that round runs and proves the design."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    z_up = _at(L, 2.2)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (53,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 150)
    assert trees.calls[2]["best_up"] == columns._up(z_up) and out["search"] == "proved" and out["fitted"] == 0


def test_a_round_at_the_incumbent_predicted_not_to_fit_is_fitted_below_it(monkeypatch):
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    z_up = _at(L, 2.9)                                     # the round below it is predicted at 139 of 100 left
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (51,), _STOPPED + (49,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 150)
    e, _ = columns._fit_exponent(_H, (100, None), math.log(float(z_up / L)) / math.log(float(step)))
    assert trees.calls[2]["best_up"] == columns._up(_at(L, e)) < columns._up(z_up)
    assert out["search"] == "node_limit" and out["fitted"] == 1 and out["lower"] == columns._down(_at(L, e))


def test_with_a_gap_the_last_round_is_predicted_at_the_gap_target(monkeypatch):
    """An incumbent six steps above the root bound whose gap target is 2.2 steps above it: with 100 nodes left the
    round below the target is predicted at 53 and runs with the gap, where the incumbent's own cutoff would be
    predicted past what is left."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    z_up = L * step ** 6
    rel = float(1 - _at(L, 2.2) / z_up)
    T = columns._cutoff(z_up, (rel, 0.0))
    assert L * step ** 2 < T < L * step ** 3
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (53,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 150, gap=(rel, 0.0))
    assert trees.calls[2]["best_up"] == columns._up(z_up) and out["search"] == "proved" and out["fitted"] == 0
    assert np.array_equal(trees.calls[2]["keep"], np.flatnonzero(root.reduced_costs <= columns._up(T - L)))


def test_a_root_bound_of_zero_runs_the_last_round_alone(monkeypatch):
    """With a root bound of zero every cutoff L (1 + s)^e of the schedule is zero, the root bound itself, so no
    round below the incumbent's target can prove more than it: the last round runs alone, below the incumbent's
    upper bound, with the whole budget (issue 1357). The schedule this replaces ran whole steps at the cutoff zero
    until the budget ran out, and a tree that placed no nodes there never spent it."""
    pool, k, root, rows, z_up, Q, _, _ = _scripted(monkeypatch.setattr)
    root0 = dataclasses.replace(root, bound=0.0)
    for budget in (80, 209):
        trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,)])
        out = columns._certify(pool, root0, k, Q, z_up, rows, budget)
        assert [c["best_up"] for c in trees.calls] == [columns._up(z_up)] and trees.calls[0]["limit"] == budget
        assert out["fitted"] == 0 and out["unfit"] is None and out["search"] == "proved" and out["rounds"] == 1


# --- unit: the round sized by its cost (columns._stretched) --------------------------------------------------------

_FREE = (10**12, None)


def test_a_round_is_stretched_to_the_last_whole_step_within_the_growth(monkeypatch):
    """Visits doubling a step and a growth of 16: four steps past the last round. At 15.9 the fourth step is past
    the growth, so three."""
    hist = [(1.0, (5, 100)), (2.0, (9, 200))]
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", 16.0)
    assert columns._stretched(hist, _FREE, 3) == 6
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", 15.9)
    assert columns._stretched(hist, _FREE, 3) == 5


def test_the_growth_is_read_from_the_last_two_rounds_over_the_steps_between_them(monkeypatch):
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", 16.0)
    hist = [(1.0, (1, 1)), (2.0, (9, 100)), (4.0, (9, 400))]       # doubling a step, not quadrupling
    assert columns._stretched(hist, _FREE, 5) == 8


def test_nodes_size_the_round_where_no_visits_are_counted(monkeypatch):
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", 16.0)
    assert columns._stretched([(1.0, (10, 0)), (2.0, (40, 0))], _FREE, 3) == 4


def test_no_round_is_stretched_without_two_rounds_growth_or_room(monkeypatch):
    """Fewer than two rounds, a cost that did not grow, a growth above the limit, and a budget whose share is used
    up by a round as dear as the last each leave the next whole step."""
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", 16.0)
    monkeypatch.setattr(cover, "CERTIFY_FIT", 0.5)
    hist = [(1.0, (5, 100)), (2.0, (10, 200))]
    assert columns._stretched([], _FREE, 1) == 1 and columns._stretched(hist[:1], _FREE, 2) == 2
    assert columns._stretched([(1.0, (5, 100)), (2.0, (5, 100))], _FREE, 3) == 3
    assert columns._stretched([(1.0, (5, 100)), (2.0, (4, 90))], _FREE, 3) == 3
    assert columns._stretched([(1.0, (5, 100)), (2.0, (500, 10000))], _FREE, 3) == 3
    assert columns._stretched(hist, (20, None), 3) == 3 and columns._stretched(hist, (21, None), 3) == 6
    assert columns._stretched(hist, (10**6, 400), 3) == 3 and columns._stretched(hist, (10**6, 401), 3) == 6


@settings(max_examples=300, deadline=None)
@given(a=st.integers(0, 10**6), b=st.integers(0, 10**9), na=st.integers(0, 10**6), nb=st.integers(0, 10**6),
       e0=st.floats(1.0, 20.0), d=st.floats(1e-6, 5.0), left=st.integers(1, 10**9),
       wleft=st.one_of(st.none(), st.integers(1, 10**12)), growth=st.floats(1.0, 1e6))
def test_property_a_stretched_round_is_a_whole_step_past_the_last_predicted_within_the_growth(
        a, b, na, nb, e0, d, left, wleft, growth):
    """Property: over histories, budgets and growths the result is a whole step, never before the next one; when it
    is past the next one, the round is predicted to cost at most the growth times the last."""
    e1 = e0 + d
    i = math.floor(e1) + 1
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_GROWTH", growth)
        j = columns._stretched([(e0, (na, a)), (e1, (nb, b))], (left, wleft), i)
    finally:
        mp.undo()
    assert isinstance(j, int) and j >= i
    if j > i:
        x, y = (a, b) if b > a > 0 else (na, nb)
        assert y > x > 0 and (j - e1) / (e1 - e0) * math.log(y / x) <= math.log(growth) * (1 + 1e-9) + 1e-9


def _stretching(set_attr, growth=16.0):
    out = _scripted(set_attr)
    set_attr(cover, "CERTIFY_GROWTH", growth)
    return out


def test_the_rounds_skip_the_whole_steps_a_stretched_round_covers(monkeypatch):
    """Rounds of 10 and 20 nodes, doubling a step: the third round is step 6 at a growth of 16, over the groups its
    cutoff keeps, and it proves that cutoff."""
    pool, k, root, rows, _, Q, L, step = _stretching(monkeypatch.setattr)
    z_up = L * step ** 30
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (20,), _DONE + (320,),
                                                ("none", "node_limit", 0.0)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6)
    U = L * step ** 6
    assert trees.calls[2]["best_up"] == columns._up(U)
    assert np.array_equal(trees.calls[2]["keep"], np.flatnonzero(root.reduced_costs <= columns._up(U - L)))
    assert trees.calls[3]["best_up"] == columns._up(L * step ** 10)          # the grid goes on from step 6
    assert out["lower"] == columns._down(U) and out["fitted"] == 0 and out["rounds"] == 4


def test_a_stretched_round_past_the_incumbent_is_the_last_round(monkeypatch):
    pool, k, root, rows, _, Q, L, step = _stretching(monkeypatch.setattr)
    z_up = _at(L, 5.4)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (20,), _DONE + (200,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6)
    assert trees.calls[2]["best_up"] == columns._up(z_up) and out["search"] == "proved" and out["rounds"] == 3


def test_a_stretched_round_past_the_budget_is_fitted_and_the_grid_goes_on_from_it(monkeypatch):
    """170 left after 10 and 20: step 6 is predicted at 320, the share (85) at e = 2 + log2(4.25), above step 4. The
    fitted round uses 21, and the next whole step after it is step 5, not one past step 6."""
    pool, k, root, rows, _, Q, L, step = _stretching(monkeypatch.setattr)
    z_up = L * step ** 30
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (20,), _DONE + (81,),
                                                ("none", "node_limit", 0.0, 89)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 200)
    e = 2.0 + math.log(0.5 * 170 / 20) / math.log(2)
    assert _exponent(L, trees.calls[2]["best_up"]) == pytest.approx(e, abs=1e-9)
    assert trees.calls[3]["best_up"] == columns._up(L * step ** 5) and out["fitted"] == 1


def test_a_fit_below_the_next_whole_step_gives_way_to_it_when_it_fits(monkeypatch):
    """62 left after 10 and 20: step 6 does not fit and the share (31) is reached below step 3, which is predicted
    at 40 and fits, so step 3 runs, as it would with no stretching."""
    pool, k, root, rows, _, Q, L, step = _stretching(monkeypatch.setattr)
    z_up = L * step ** 30
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (20,), ("none", "node_limit", 0.0)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 92)
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3) and out["fitted"] == 0


def test_a_fitted_cutoff_on_a_whole_step_is_that_step_exactly(monkeypatch):
    """80 left after 10 and 20: step 6 does not fit and the share (40) is predicted at step 3 to rounding, so step 3
    runs at its exact cutoff and is not counted as fitted."""
    pool, k, root, rows, _, Q, L, step = _stretching(monkeypatch.setattr)
    z_up = L * step ** 30
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (20,), ("none", "node_limit", 0.0)])
    monkeypatch.setattr(columns, "_fit_exponent",
                        lambda hist, lefts, target: (target, None) if len(hist) < 2 else (3.0 + 1e-13, "nodes"))
    out = columns._certify(pool, root, k, Q, z_up, rows, 110)
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3) and out["fitted"] == 0


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(ratio=st.floats(1.05, 60.0), n1=st.integers(1, 50), steps=st.floats(2.0, 60.0), budget=st.integers(10**5, 10**9))
def test_property_with_steady_growth_the_stretched_rounds_prove_what_the_whole_steps_prove_for_no_more(
        ratio, n1, steps, budget):
    """Property: on a tree whose count grows by a fixed ratio a step, a proof the whole steps finish is finished by
    the stretched rounds, with at most as many nodes and rounds (a node a round for the counts' rounding)."""
    mp = pytest.MonkeyPatch()
    try:
        pool, k, root, rows, _, Q, L, _ = _scripted(mp.setattr)
        z_up = _at(L, steps)
        mp.setattr(vtree, "search", _growing(L, n1, ratio))
        plain = columns._certify(pool, root, k, Q, z_up, rows, budget)
        mp.setattr(cover, "CERTIFY_GROWTH", 16.0)
        out = columns._certify(pool, root, k, Q, z_up, rows, budget)
    finally:
        mp.undo()
    if plain["search"] == "proved":
        assert out["search"] == "proved" and out["rounds"] <= plain["rounds"]
        assert out["nodes"] <= plain["nodes"] + plain["rounds"]


@pytest.mark.parametrize("bad", [0.5, math.inf, math.nan, True, "16"])
def test_failure_a_growth_that_sizes_no_round_is_refused(monkeypatch, bad):
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", bad)
    with pytest.raises(MlsynthConfigError, match="CERTIFY_GROWTH"):
        columns._stretched([(1.0, (1, 1)), (2.0, (2, 2))], _FREE, 3)


# --- unit: what the warning says ----------------------------------------------------------------------------------

def test_the_warning_names_the_budget_and_how_it_ended_the_rounds():
    nodes, work = "certify_node_limit (100 nodes)", "certify_work_limit (7 group visits)"
    assert columns._ran_out(dict(work=5, unfit=None), 100, None) == nodes + " ran out"
    assert columns._ran_out(dict(work=5, unfit=None), 100, 7) == nodes + " ran out"
    assert columns._ran_out(dict(work=7, unfit=None), 100, 7) == work + " ran out"
    assert columns._ran_out(dict(work=5, unfit="nodes"), 100, 7) == nodes + " left too little for a further round"
    assert columns._ran_out(dict(work=5, unfit="work"), 100, 7) == work + " left too little for a further round"


def test_solve_exact_reports_the_fitted_rounds_and_a_budget_that_fit_no_further_round(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    real = columns._certify
    monkeypatch.setattr(columns, "_certify", lambda *a, **kw: {**real(*a, **kw), "fitted": 2, "unfit": "nodes"})
    with pytest.warns(PangeoCertifiedGapWarning,
                      match=r"certify_node_limit \(1 nodes\) left too little for a further round before the proof"):
        _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=1)
    assert d["certify_fitted"] == 2 and d["status"] == "certified_gap"


def test_solve_exact_reports_no_fitted_round_when_none_ran(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    with pytest.warns(PangeoCertifiedGapWarning, match=r"certify_node_limit \(1 nodes\) ran out before the proof"):
        _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=1)
    assert d["certify_fitted"] == 0


# --- edges --------------------------------------------------------------------------------------------------------

def test_a_budget_of_zero_runs_no_round_and_proves_the_root_bound(monkeypatch):
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    trees = _Trees(monkeypatch.setattr)
    out = columns._certify(pool, root, k, Q, z_up, rows, 0)
    assert trees.calls == [] and out["search"] == "node_limit" and out["rounds"] == 0
    assert out["lower"] == columns._down(Fraction(root.bound)) and sorted(out["rows"]) == sorted(rows)


def test_an_incumbent_within_one_step_of_the_root_bound_takes_a_single_round(monkeypatch):
    """When the incumbent's bound is below the first cutoff, the only round is the plain proof below it."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    best = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in best), Fraction(0))
    trees = _Trees(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_STEP", float(z_up / Fraction(root.bound)))     # one step past the optimum
    out = columns._certify(pool, root, k, Q, z_up, best, 10**8)
    assert len(trees.calls) == 1 and trees.calls[0]["best_up"] == columns._up(z_up) and out["search"] == "proved"


# --- solve_exact: wiring and reporting ----------------------------------------------------------------------------

def test_a_certify_budget_of_zero_leaves_a_capped_proof_to_the_mip_loop(monkeypatch):
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=0)
    assert d["search"] == "node_limit" and d["mip_solves"] >= 1 and "certify_rounds" not in d
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)


def test_a_budget_that_runs_out_returns_the_design_with_its_certified_gap_and_warns(monkeypatch):
    """With a budget too small to finish, the design comes back without a MIP, reported as a certified gap: the
    dual bound at or below the optimum, the gap the distance from the design's upper bound to it, and a warning."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    mips = []
    with pytest.warns(PangeoCertifiedGapWarning, match="certified"):
        _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=1,
                                   solve=lambda c, i, **kw: mips.append(1) or mip.solve_partition(c, i, **kw))
    z = _optimum(pool, root, k, Q)
    assert mips == [] and d["mip_solves"] == 0 and d["search"] == "certified" and d["status"] == "certified_gap"
    assert d["dual_bound"] <= z * (1 + 1e-12) <= d["objective_value"] * (1 + 1e-12) + 1e-300
    assert d["mip_gap"] == pytest.approx((d["objective_upper"] - d["dual_bound"]) / abs(d["objective_value"]))
    assert d["mip_gap"] >= 0 and d["certify_rounds"] >= 1
    report = MipSolveReport.from_diagnostics({**d, "solver_name": d["solver_name"]})
    assert report.search == "certified" and report.status == "certified_gap" and report.dual_bound == d["dual_bound"]


def test_the_default_certify_budget_is_the_module_constant(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    seen = []
    real = columns._certify
    monkeypatch.setattr(columns, "_certify", lambda *a, **kw: seen.append(a[6]) or real(*a, **kw))
    columns.solve_exact(idx, Y, Q)
    assert seen == [cover.CERTIFY_NODE_LIMIT]


def _seed_start_setup(monkeypatch):
    """No quick or window design, so the proof starts from the first MIP's design, and the proof is capped."""
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)


def test_a_capped_proof_from_the_seed_design_is_certified_too(monkeypatch):
    """When the proof starts from the seed design and stops at its cap, the rounds follow it, prove the
    optimum, and no MIP runs."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(13, n, Q)
    _seed_start_setup(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q)
    assert d["search_start"] == "seed_design" and d["search"] == "proved" and d["mip_solves"] == 0
    assert d["certify_rounds"] >= 1
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)


def test_a_certified_gap_from_the_seed_design_runs_no_mip(monkeypatch):
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(13, n, Q)
    _seed_start_setup(monkeypatch)
    with pytest.warns(PangeoCertifiedGapWarning):
        _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=1)
    assert d["search"] == "certified" and d["status"] == "certified_gap" and d["mip_solves"] == 0
    assert d["dual_bound"] <= _optimum(pool, root, k, Q) * (1 + 1e-12)


# --- failures -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1, 2.5, True, "10"])
def test_an_invalid_certify_budget_is_refused_by_name(bad):
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    with pytest.raises(MlsynthConfigError, match="certify_node_limit"):
        columns.solve_exact(idx, Y, Q, certify_node_limit=bad)


def test_the_config_refuses_a_negative_certify_budget():
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
    from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
    df = make_seasonal_sales_panel(units_per_arm=6, arms=("A",), T=20, seed=0)
    with pytest.raises(Exception, match="certify_node_limit"):
        PANGEOConfig(df=df, outcome="sales", arm="arm", unitid="unit", time="time", certify_node_limit=-1)
    cfg = PANGEOConfig(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    from mlsynth.utils.pangeo_helpers.config import DESIGN_CERTIFY_NODE_LIMIT
    assert cfg.certify_node_limit == DESIGN_CERTIFY_NODE_LIMIT


# --- properties ---------------------------------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.integers(2, 3), quick=st.integers(1, 60),
       vlimit=st.sampled_from([1, 50, 10**7]), budget=st.sampled_from([0, 1, 5, 50, 10**7]))
def test_property_the_design_and_its_bound_bracket_the_optimum_whatever_the_caps(seed, n, Q, quick, vlimit, budget):
    """Property: over arms and every cap, the dual bound is at or below the optimum and the design at or above it;
    a proof (search "proved") returns the optimum; a certified gap returns without a MIP and a non-negative gap; and
    only a certify budget of 0 leaves a capped proof to the MIP loop."""
    if not columns.feasible(n, Q, 1):
        return
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    z = _optimum(pool, columns.root_lp(pool, k), k, Q)
    saved = (cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT)
    cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT = quick, vlimit
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            _, d = columns.solve_exact(idx, Y, Q, certify_node_limit=budget)
    finally:
        cover.SEARCH_QUICK_LIMIT, cover.VOLUME_NODE_LIMIT = saved
    assert d["objective_value"] >= z * (1 - 1e-9)
    if d.get("dual_bound") is not None:
        assert d["dual_bound"] <= z * (1 + 1e-9) + 1e-12
    if d["search"] == "proved" or d["mip_solves"] >= 1:
        assert d["objective_value"] == pytest.approx(z, rel=1e-9)
    if d["search"] == "certified":
        assert d["mip_solves"] == 0 and d["mip_gap"] >= 0 and budget > 0
    if d["mip_solves"] >= 1 and d.get("second_search") == "volume":
        assert budget == 0


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.integers(2, 3),
       b1=st.integers(0, 400), extra=st.integers(0, 4000))
def test_property_the_cutoffs_rise_to_the_incumbent_and_the_bound_proved_is_at_most_the_optimum(seed, n, Q, b1, extra):
    """Property: over arms and budgets through the real tree, each round searches below a cutoff above the last
    round's and at most the incumbent's, the rounds place at most the budget, the bound proved is at most the
    optimum and the design at least it, and a budget large enough proves the optimum."""
    if not columns.feasible(n, Q, 1):
        return
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    rows, z_up = _seed_design(pool, n)
    z = _optimum(pool, root, k, Q)
    for budget in (b1, b1 + extra, 10**8):
        saved, ups = vtree.search, []
        vtree.search = lambda *a, **kw: ups.append(a[4]) or saved(*a, **kw)
        try:
            out = columns._certify(pool, root, k, Q, z_up, rows, budget)
        finally:
            vtree.search = saved
        assert all(x < y for x, y in zip(ups, ups[1:])) and all(u <= columns._up(z_up) for u in ups)
        assert out["nodes"] <= budget and 0 <= out["fitted"] <= out["rounds"] == len(ups)
        assert out["lower"] <= z * (1 + 1e-9) + 1e-12
        assert float(pool.cost[out["rows"]].sum()) >= z * (1 - 1e-9)
        if budget == 10**8:
            assert out["search"] == "proved" and float(pool.cost[out["rows"]].sum()) == pytest.approx(z, rel=1e-9)


_GROWN = {}


def _grown(n1, ratio, budget, per, work):
    """The rounds on :func:`_growing`'s tree, from an incumbent 60 steps above the root bound."""
    if not _GROWN:
        _, _, pool, k, root = _arm(3, 12, 2)
        _GROWN.update(pool=pool, k=k, root=root, L=Fraction(root.bound))
    L, saved = _GROWN["L"], vtree.search
    vtree.search = _growing(L, n1, ratio, per)
    try:
        return columns._certify(_GROWN["pool"], _GROWN["root"], _GROWN["k"], 2,
                                L * (1 + Fraction(cover.CERTIFY_STEP)) ** 60, np.zeros(0, np.int64), budget,
                                work_limit=work)
    finally:
        vtree.search = saved


_growth = dict(n1=st.integers(1, 40), ratio=st.integers(2, 20), budget=st.integers(0, 10**7),
               per=st.integers(1, 30), work=st.one_of(st.none(), st.integers(1, 10**8)))


@settings(max_examples=300, deadline=None)
@given(**_growth)
def test_property_on_a_tree_of_constant_growth_the_rounds_prove_at_least_the_fixed_schedule(
        n1, ratio, budget, per, work):
    """Property: where every whole step costs a fixed multiple of the one before, the fit predicts each step
    exactly, so the rounds prove at least the bound of every whole step the fixed schedule finishes on the same
    budgets; they stay within both budgets. One whole step a round, each of those steps is run, or the last of
    them gives way to the round sized to the budgets (:func:`columns._last_exponent`), which proves more."""
    out = _grown(n1, ratio, budget, per, work)
    L, step = _GROWN["L"], 1 + Fraction(cover.CERTIFY_STEP)
    m = _fixed_steps(n1, ratio, budget, per, work)
    assert out["lower"] >= columns._down(L * step ** m)
    assert out["nodes"] <= budget and (work is None or out["work"] <= work)
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_GROWTH", 1.0)                       # one whole step a round
        plain = _grown(n1, ratio, budget, per, work)
    finally:
        mp.undo()
    whole = plain["rounds"] - plain["fitted"]
    assert plain["lower"] >= columns._down(L * step ** m)
    assert whole >= m or (whole == m - 1 and plain["lower"] > columns._down(L * step ** m))


@settings(max_examples=300, deadline=None)
@given(more=st.integers(0, 10**7), more_work=st.integers(0, 10**8), **_growth)
def test_property_on_a_tree_of_constant_growth_a_larger_budget_proves_less_by_a_bounded_reach_at_most(
        n1, ratio, budget, per, work, more, more_work):
    """Property: where every whole step costs a fixed multiple of the one before, more nodes and more visits lower
    the bound proved by at most ln(1 + share) / ln(ratio) of a step, and by nothing when the smaller budgets
    fitted no round. The drop is the reach of the round sized to the budgets (:func:`columns._last_exponent`):
    budgets that hold a round after a whole step run the step, and smaller ones that hold none run the sized
    round, which ends higher. Through a real tree the fit can also miss, and a larger budget that tries a higher
    cutoff and is stopped proves less than a smaller one that finished a lower cutoff."""
    a = _grown(n1, ratio, budget, per, work)
    b = _grown(n1, ratio, budget + more, per, None if work is None else work + more_work)
    L, reach = float(_GROWN["L"]), math.log1p(cover.CERTIFY_FIT) / math.log(ratio)
    steps = [math.log(out["lower"] / L) / math.log(1 + cover.CERTIFY_STEP) for out in (a, b)]
    assert steps[0] <= steps[1] + reach + 1e-9
    if a["fitted"] == 0:
        assert a["lower"] <= b["lower"]


@pytest.mark.parametrize("ratio, budget", [(2, 9), (3, 19), (6, 67), (15, 365)])
def test_a_budget_that_holds_the_third_step_and_no_round_after_it_ends_above_the_step_within_the_reach(ratio, budget):
    """The round the property above takes its reach from, at four growths: after rounds of 1 and ``ratio`` nodes,
    ``budget`` holds the third step and no round after it, so the third round is sized to the budget. It ends above
    the third step, by at most ln(1 + share) / ln(ratio) of a step."""
    small = _grown(1, ratio, budget, 1, None)
    L, step = _GROWN["L"], 1 + Fraction(cover.CERTIFY_STEP)
    assert small["fitted"] == 1 and small["lower"] > columns._down(L * step ** 3)
    assert small["lower"] <= columns._down(L * step ** 3) * (1 + cover.CERTIFY_STEP) ** (
        math.log1p(cover.CERTIFY_FIT) / math.log(ratio))


# --- the root bound closes the gap: no round (the closed form) ----------------------------------------------------

@pytest.mark.parametrize("where", ["below zero", "zero", "between zero and the root bound"])
@pytest.mark.parametrize("budget", [10**6, 0])
def test_a_gap_target_below_the_root_bound_is_proved_with_no_round(where, budget, monkeypatch):
    """The root bound L is a rigorous lower bound on every design's cost, so when the incumbent's gap target T is
    below it no design lies below T: the incumbent is proved within the gap by L alone, with no round and no node,
    whatever is left of the budget, and the bound returned is L. A round there searches below T, where nothing is,
    and returns T, under L; at T <= 0 the exponent log(T / L) of the cutoff it would be predicted at is
    undefined."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    L = Fraction(root.bound)
    ab = {"below zero": 10 * float(z_up), "zero": columns._up(z_up),
          "between zero and the root bound": float(z_up - L / 2)}[where]
    T = columns._cutoff(z_up, (0.0, ab))
    assert {"below zero": T < 0, "zero": T == 0, "between zero and the root bound": 0 < T < L}[where]
    trees = _Trees(monkeypatch.setattr)
    out = columns._certify(pool, root, k, Q, z_up, rows, budget, gap=(0.0, ab))
    assert trees.calls == [] and out["search"] == "proved" and out["rounds"] == out["nodes"] == out["work"] == 0
    assert out["lower"] == out["cutoff"] == columns._down(L) and sorted(out["rows"]) == sorted(rows)


@pytest.mark.parametrize("ulps, runs", [(0, False), (1, True)], ids=["at-the-root-bound", "an-ulp-above"])
def test_the_closed_form_holds_at_the_root_bound_and_not_an_ulp_above(ulps, runs, monkeypatch):
    """At T = L no design lies below T either, so no round runs; an ulp above L the root bound no longer closes the
    gap, and a round runs below T. The target is pinned, since z - gap reaches only the doubles on z's grid."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    T = Fraction(math.nextafter(float(root.bound), math.inf) if ulps else float(root.bound))
    monkeypatch.setattr(columns, "_cutoff", lambda z, gap=(0.0, 0.0): T)
    trees = _Trees(monkeypatch.setattr)
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6, gap=(0.0, float(z_up - T)))
    assert (len(trees.calls) > 0) is runs and out["search"] == "proved"


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), share=st.floats(0.0, 30.0), rel=st.sampled_from([0.0, 0.01, 0.5]),
       budget=st.integers(0, 10**6))
def test_property_over_every_gap_the_rounds_end_with_a_rigorous_bound(seed, share, rel, budget):
    """Property: over every gap, the absolute part from none to thirty times the incumbent's bound (targets below
    zero included), the rounds end without error and return a bound at most the optimum. A target at or below the
    root bound runs no round and is proved at the root bound; a proved incumbent is within the gap of the larger of
    the bound returned and the root bound, the bound the exact path reports (:func:`columns.solve_exact`)."""
    n, Q = 10, 2
    _, _, pool, k, root = _arm(seed, n, Q)
    rows, z_up = _seed_design(pool, n)
    ab, L = share * float(z_up), Fraction(root.bound)
    out = columns._certify(pool, root, k, Q, z_up, rows, budget, gap=(rel, ab))
    z = _optimum(pool, root, k, Q)
    assert out["lower"] <= z * (1 + 1e-12)
    if columns._cutoff(z_up, (rel, ab)) <= L:
        assert out["search"] == "proved" and out["rounds"] == 0 and out["lower"] == columns._down(L)
    if out["search"] == "proved":
        up = float(sum((Fraction(float(pool.cost_up[j])) for j in out["rows"]), Fraction(0)))
        assert up - max(out["lower"], float(L)) <= max(rel * abs(up), ab) * (1 + 1e-12) + 1e-12 * abs(up)
