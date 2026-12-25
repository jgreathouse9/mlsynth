"""PANGEO's certify rounds: the last round the budgets hold is sized to them (:func:`columns._last_exponent`).

A round restarts the tree, so a whole step that finishes with too little left for any round above it ends the rounds
at that step's cutoff with budget unspent. When the two rounds before predict that, the round is sized to the share
``cover.CERTIFY_FIT`` of what is left instead: its cutoff is above the whole step's, by at most
``ln(1 + share) / ln(growth a step)`` of a step, and one round reaches it where the whole step and a round after it
would not. Three conditions decide it, each on the prediction of the two rounds before: the step is within the share
of what the rounds may use; the step and the round after it (the next whole step, or the incumbent's round when
that is nearer) are together past all that is left; and the share of what the step would leave is at most the step's
own use, so no fitted round would follow either. The scripted trees are ``test_pangeo_certify.py``'s; rounds of 10
then 40 nodes a whole step grow by 4, so the third whole step is predicted at 160.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import re
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.tests.test_pangeo_certify import _DONE, _Trees, _arm, _at, _fixed_steps, _growing, _scripted
from mlsynth.utils.pangeo_helpers import columns, cover, vtree

_H = [(1.0, (10, 0)), (2.0, (40, 0))]
_STOP = ("none", "node_limit", 0.0)


@pytest.fixture(autouse=True)
def _rounds_alone(monkeypatch):
    """No share is kept for the closing search unless a test sets one."""
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.0)


def _share():
    return cover.CERTIFY_FIT


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_a_whole_step_no_round_would_follow_gives_way_to_the_round_sized_to_the_budget(monkeypatch):
    """With 400 nodes left and a share of one half, the third step is predicted at 160: within the share (200), and
    the share of the 240 it would leave (120) holds no round above it. The round searches below the cutoff predicted
    to use 200 instead, and proves it."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (200,), _STOP + (150,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 450)
    e = columns._last_exponent(_H, (400, None), 3.0)
    assert e == pytest.approx(2.0 + math.log(200 / 40) / math.log(4), rel=1e-12) and 3.0 < e < 4.0
    assert trees.calls[2]["best_up"] == columns._up(_at(L, e)) and trees.calls[2]["limit"] == 400
    assert out["lower"] == columns._down(_at(L, e)) and out["fitted"] == 1 and out["search"] == "node_limit"


# --- unit: the exponent (columns._last_exponent) -------------------------------------------------------------------

def test_fewer_than_two_finished_rounds_size_no_round():
    assert columns._last_exponent([], (10**6, None), 1.0) is None
    assert columns._last_exponent([(1.0, (50, 500))], (10**6, 10**9), 2.0) is None


def test_a_whole_step_a_round_would_follow_is_run():
    """Predicted at 160 with 1,000 left: the share of the 840 it leaves holds a round above it."""
    phi = _share()
    left = math.ceil(160 * (1 + phi) / phi) + 5                # the share of what the step leaves is above its use
    assert phi * (left - 160) > 160
    assert columns._last_exponent(_H, (left, None), 3.0) is None
    assert columns._last_exponent(_H, (10**6, None), 3.0) is None


def test_a_whole_step_past_the_share_is_run():
    """A step predicted to use more than the share of what is left has no cutoff above it that fits the share: it
    runs as :func:`columns._fit_exponent` decides, with what is left."""
    phi = _share()
    for left in (160, int(160 / phi) - 1):
        assert phi * left < 160
        assert columns._last_exponent(_H, (left, None), 3.0) is None


def test_the_round_is_sized_to_the_share_of_what_is_left():
    phi = _share()
    left = math.floor(160 * (1 + phi) / phi) - 5               # the share of what the step leaves is below its use
    assert phi * (left - 160) < 160 < phi * left
    e = columns._last_exponent(_H, (left, None), 3.0)
    assert 3.0 < e <= 3.0 + math.log1p(phi) / math.log(4) + 1e-12
    assert 40 * 4 ** (e - 2.0) == pytest.approx(phi * left, rel=1e-12)


def test_the_reach_above_the_whole_step_is_at_most_the_log_of_one_plus_the_share_over_the_growth():
    """At the boundary, where the share of what the step leaves equals its use, the round reaches
    ln(1 + share) / ln(growth) of a step above it; a larger budget runs the whole step."""
    phi = _share()
    edge = 160 * (1 + phi) / phi
    e = columns._last_exponent(_H, (math.floor(edge) - 1, None), 3.0)
    assert e == pytest.approx(3.0 + math.log1p(phi) / math.log(4), abs=2e-2) and e < 3.0 + math.log1p(phi) / math.log(4)
    assert columns._last_exponent(_H, (math.ceil(edge) + 1, None), 3.0) is None


def test_a_whole_step_the_next_whole_step_would_follow_is_run():
    """Rounds of 100 then 110 grow by 1.1 a step: the third is predicted at 121 and the fourth at 133.1. With 260
    left the fourth fits what the third leaves (139), though the share of it (111.2) is below the third's use; with
    250 it does not (129), and the round is sized to the share of 250."""
    phi = 0.8
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_FIT", phi)
        hist = [(1.0, (100, 0)), (2.0, (110, 0))]
        assert phi * (260 - 121) < 121 < 133.1 < 260 - 121
        assert columns._last_exponent(hist, (260, None), 3.0) is None
        assert 250 - 121 < 133.1
        e = columns._last_exponent(hist, (250, None), 3.0)
        assert 110 * 1.1 ** (e - 2.0) == pytest.approx(phi * 250, rel=1e-12) and e > 8.0
        assert e <= 3.0 + math.log1p(phi) / math.log(1.1)
    finally:
        mp.undo()


def test_the_incumbents_round_that_would_follow_the_whole_step_keeps_it():
    """With the incumbent a quarter of a step above the third step, its round is predicted at 160 * 4^0.25 = 226.3:
    the step and it are 386.3 together, within 400, so the step runs. Three tenths of a step above (242.5, 402.5
    together) they are past 400, and the round is sized."""
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_FIT", 0.5)
        assert columns._last_exponent(_H, (400, None), 3.0, after=0.25) is None
        assert columns._last_exponent(_H, (400, None), 3.0, after=0.3) == columns._last_exponent(_H, (400, None), 3.0)
        assert columns._last_exponent(_H, (400, None), 3.0) > 3.0
    finally:
        mp.undo()


def test_the_round_after_the_step_is_held_against_all_that_is_left_the_kept_share_included():
    """The rounds may use 400 and 50 more are kept back: half a step on, the round after the step is predicted at
    320, 480 with the step, past 450; a quarter of a step on (386.3 together) it is within them. The round is
    sized to the share of the 400 either way."""
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_FIT", 0.5)
        sized = columns._last_exponent(_H, (400, None), 3.0)
        assert columns._last_exponent(_H, (400, None), 3.0, full=(450, None), after=0.5) == sized
        assert columns._last_exponent(_H, (400, None), 3.0, full=(450, None), after=0.25) is None
        assert columns._last_exponent(_H, (400, None), 3.0, full=(500, None), after=0.5) is None
        assert columns._last_exponent(_H, (400, 10**9), 3.0, full=(450, None), after=0.5) == sized
        # an incumbent at the step's own cutoff: its round costs the step again, 320 together, within 400
        assert columns._last_exponent(_H, (400, None), 3.0, after=0.0) is None
        mp.setattr(cover, "CERTIFY_FIT", 0.8)
        # a share of 0.8 and 300 left: the step is within the share (240), and twice the step is past 300
        sized = columns._last_exponent(_H, (300, None), 3.0)
        assert sized > 3.0 and columns._last_exponent(_H, (300, None), 3.0, after=0.0) == sized
        # a distance under zero, from the rounding of the incumbent's exponent, is read as zero
        assert columns._last_exponent(_H, (300, None), 3.0, after=-1e-12) == sized
        assert columns._last_exponent(_H, (300, None), 3.0, after=-50.0) == sized
    finally:
        mp.undo()


def test_the_growth_is_read_over_the_exponents_of_the_last_two_rounds():
    """Half a step apart, 100 then 200 nodes is a ratio of 4 a whole step: a step and a half on is predicted at
    1,600."""
    phi = _share()
    hist = [(4.0, (100, 0)), (4.5, (200, 0))]
    left = math.floor(1600 * (1 + phi) / phi) - 5
    e = columns._last_exponent(hist, (left, None), 6.0)
    assert 200 * 4 ** (e - 4.5) == pytest.approx(phi * left, rel=1e-12) and e > 6.0
    assert columns._last_exponent([(0.5, (1, 0))] + hist, (left, None), 6.0) == e


def test_a_budget_without_growth_or_without_a_limit_sizes_no_round():
    for hist in ([(1.0, (40, 0)), (2.0, (40, 0))], [(1.0, (50, 0)), (2.0, (40, 0))], [(1.0, (0, 0)), (2.0, (40, 0))]):
        assert columns._last_exponent(hist, (300, None), 3.0) is None
    # the visits grow and have no limit; the nodes have one and do not grow
    assert columns._last_exponent([(1.0, (40, 10)), (2.0, (40, 1000))], (300, None), 3.0) is None


def test_no_round_is_sized_when_the_share_is_at_most_the_last_count():
    phi = _share()
    for left in (40, int(40 / phi)):
        assert columns._last_exponent(_H, (left, None), 2.0 + 1e-6) is None


def test_either_budget_ends_the_rounds_and_the_lower_exponent_is_taken():
    """Nodes times 4 a step and visits times 9: the third step is predicted at 160 nodes and 8,100 visits."""
    phi = _share()
    hist = [(1.0, (10, 100)), (2.0, (40, 900))]
    wleft = math.floor(8100 * (1 + phi) / phi) - 50            # the visits end the rounds, the nodes have room
    by_work = columns._last_exponent(hist, (10**9, wleft), 3.0)
    assert 900 * 9 ** (by_work - 2.0) == pytest.approx(phi * wleft, rel=1e-12)
    left = math.floor(160 * (1 + phi) / phi) - 5               # the nodes end them, the visits have room
    by_nodes = columns._last_exponent(hist, (left, 10**12), 3.0)
    assert 40 * 4 ** (by_nodes - 2.0) == pytest.approx(phi * left, rel=1e-12)
    assert columns._last_exponent(hist, (left, wleft), 3.0) == min(by_nodes, by_work)
    assert by_work != by_nodes
    # a budget that ends the rounds with the other's step past its share: the whole step runs
    assert columns._last_exponent(hist, (left, int(8100 / phi) - 1), 3.0) is None
    # neither ends them
    assert columns._last_exponent(hist, (10**9, 10**12), 3.0) is None
    # no limit on the visits: the nodes decide alone
    assert columns._last_exponent(hist, (left, None), 3.0) == by_nodes


def test_a_prediction_past_the_range_of_a_double_sizes_no_round():
    """65 times the visits over a hundredth of a step predicts a whole step past 1e308: it is past the share, and
    nothing overflows."""
    hist = [(1.0, (1, 1)), (1.01, (1, 65))]
    assert columns._last_exponent(hist, (10, 10**9), 3.0) is None


def test_an_exponent_within_the_tolerance_of_the_whole_step_is_the_whole_step():
    """A step predicted to use the share exactly is its own round. Rounds of 15 and 18 predict the third at 21.6,
    the share 0.8 of 27, and the exponent of the share computes to 3 + 9e-16."""
    hist = [(1.0, (15, 0)), (2.0, (18, 0))]
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_FIT", 0.8)
        assert 2.0 + math.log(0.8 * 27 / 18) / math.log(18 / 15) > 3.0
        assert columns._last_exponent(hist, (27, None), 3.0) is None
        assert columns._last_exponent(hist, (28, None), 3.0) > 3.0
    finally:
        mp.undo()


@settings(max_examples=400, deadline=None)
@given(a=st.integers(0, 10**6), b=st.integers(1, 10**9), wa=st.integers(0, 10**8), wb=st.integers(1, 10**11),
       d0=st.floats(0.01, 2.0), d1=st.floats(0.01, 2.0), left=st.integers(1, 10**11),
       wleft=st.one_of(st.none(), st.integers(1, 10**13)), phi=st.floats(0.5, 0.99),
       kept=st.integers(0, 10**10), after=st.floats(0.0, 1.0))
def test_property_the_round_is_sized_exactly_when_the_step_fits_the_share_and_no_round_would_follow(
        a, b, wa, wb, d0, d1, left, wleft, phi, kept, after):
    """Property: over histories, budgets, kept shares, targets, distances to the round after and shares. With every
    growing, limited budget's whole step predicted within the share of what the rounds may use of it, and one of
    them such that the step and the round after it are together past all that is left of it and the share of what
    the step leaves the rounds is at most the step's use, the result is the exponent at which every such budget is
    predicted to use at most its share and one of them all of it; it lies above the target by at most
    ln(1 + share) / ln(growth a step) of a budget that ends the rounds. Otherwise there is none. (Cases within
    1e-6 of a boundary are left to the unit tests.)"""
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_FIT", phi)
        e0, e1, target = 1.0, 1.0 + d0, 1.0 + d0 + d1
        hist = [(e0, (a, wa)), (e1, (b, wb))]
        live = {name: (u0, u1, lim) for name, u0, u1, lim in (("nodes", a, b, left), ("work", wa, wb, wleft))
                if lim is not None and u1 > u0 > 0}

        def log_need(name, e):
            u0, u1, _ = live[name]
            return math.log(u1) + math.log(u1 / u0) * (e - e1) / (e1 - e0)

        slack = {name: math.log(phi * live[name][2]) - log_need(name, target) for name in live}
        # ln(share of what the step leaves / the step's use), -inf when the step uses all that is left or more
        rest_share = {}
        for name in live:
            need = log_need(name, target)
            lim = live[name][2]
            rest = lim - math.exp(need) if need < math.log(lim) else 0.0
            rest_share[name] = math.log(phi * rest) - need if rest > 0 else -math.inf
        rates = {name: math.log(live[name][1] / live[name][0]) / (e1 - e0) for name in live}
        full = (left + kept, None if wleft is None else wleft + kept)
        # ln((the step's use + the next round's) / all that is left): above zero when the two are past it
        both = {name: log_need(name, target) + rates[name] * after + math.log1p(math.exp(-rates[name] * after))
                - math.log(live[name][2] + kept) for name in live}
        near = (any(abs(s) < 1e-6 or abs(s) / rates[name] < 1e-7 for name, s in slack.items())
                or any(abs(v) < 1e-6 for v in rest_share.values()) or any(abs(v) < 1e-6 for v in both.values()))
        e = columns._last_exponent(hist, (left, wleft), target, full=full, after=after)
        if near:
            return
        ends = [name for name in live if rest_share[name] < 0 and both[name] > 0]
        fires = bool(live) and all(s > 0 for s in slack.values()) and bool(ends)
        if not fires:
            assert e is None
            return
        assert e is not None and e > target
        for name in live:
            assert log_need(name, e) <= math.log(phi * live[name][2]) + 1e-9
        assert any(abs(log_need(name, e) - math.log(phi * live[name][2])) < 1e-9 for name in live)
        assert e <= target + math.log1p(phi) / max(rates[name] for name in ends) + 1e-9
    finally:
        mp.undo()


# --- unit: the round in the rounds ----------------------------------------------------------------------------------

def test_a_whole_step_a_round_would_follow_runs_in_the_rounds(monkeypatch):
    """1,000 left: the step predicted at 160 leaves 840, whose half holds a round above it."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (160,), _STOP + (790,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 1050)
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3) and out["fitted"] == 0


def test_a_whole_step_past_the_share_runs_in_the_rounds(monkeypatch):
    """300 left: the step predicted at 160 is past the half of it, so no higher cutoff fits the share."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (160,), _STOP + (140,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 350)
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3) and out["fitted"] == 0


def test_the_sized_round_takes_what_the_rounds_may_use_and_the_groups_its_cutoff_keeps(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10, 100), _DONE + (40, 400), _DONE + (200, 2000),
                                                _STOP + (150, 1500)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 450, work_limit=10**9)
    U = _at(L, columns._last_exponent([(1.0, (10, 100)), (2.0, (40, 400))], (400, 10**9 - 500), 3.0))
    assert trees.calls[2]["best_up"] == columns._up(U)
    assert (trees.calls[2]["limit"], trees.calls[2]["work_limit"]) == (400, 10**9 - 500)
    assert np.array_equal(trees.calls[2]["keep"], np.flatnonzero(root.reduced_costs <= columns._up(U - L)))
    assert trees.calls[2]["gap"] == (0.0, 0.0) and trees.calls[2]["iterations"] == cover.CERTIFY_ITERATIONS
    assert out["rounds"] == 4 and out["nodes"] == 400


def test_the_work_budget_sizes_the_round_as_the_node_budget_does(monkeypatch):
    """Nodes to spare and 4,000 visits left: the step predicted at 1,600 visits leaves 2,400, whose half holds no
    round above it."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10, 100), _DONE + (40, 400), _DONE + (200, 2000),
                                                _STOP + (150, 1500)])
    columns._certify(pool, root, k, Q, z_up, rows, 10**6, work_limit=4500)
    e = columns._last_exponent([(1.0, (10, 100)), (2.0, (40, 400))], (10**6 - 50, 4000), 3.0)
    assert 400 * 4 ** (e - 2.0) == pytest.approx(2000, rel=1e-12)
    assert trees.calls[2]["best_up"] == columns._up(_at(L, e))


def test_a_sized_round_its_budget_stopped_leaves_the_bound_of_the_round_before(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (400,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 450)
    assert out["search"] == "node_limit" and out["lower"] == columns._down(L * step ** 2) and out["rounds"] == 3
    assert out["fitted"] == 1 and out["nodes"] == 450


def test_a_sized_round_that_finds_a_design_and_finishes_proves_it(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("found", "proved", 1e300, 120)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 450)
    found = trees.calls[2]["out"].rows
    assert out["search"] == "proved" and np.array_equal(out["rows"], found) and len(trees.calls) == 3
    assert out["lower"] == columns._down(Fraction(float(pool.cost_up[found[0]])))


def test_the_whole_steps_go_on_from_a_sized_round_that_cost_less_than_predicted(monkeypatch):
    """The sized round finishes with 50 nodes of the 200 predicted. The next whole step is the first above its
    cutoff, predicted from it and the round before."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (50,), _STOP + (350,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 450)
    e = columns._last_exponent(_H, (400, None), 3.0)
    hist = [(2.0, (40, 0)), (e, (50, 0))]
    assert columns._fit_exponent(hist, (350, None), 4.0) == (4.0, None)
    assert columns._last_exponent(hist, (350, None), 4.0) is None
    assert trees.calls[3]["best_up"] == columns._up(L * step ** 4) and trees.calls[3]["limit"] == 350
    assert out["lower"] == columns._down(_at(L, e)) and out["fitted"] == 1


def test_a_sized_round_that_reaches_the_incumbent_is_the_last_round(monkeypatch):
    """A share of 0.8 and 300 left, the third step predicted at 160: the incumbent sits two tenths of a step above
    it, its round predicted at 211, past the 140 the step would leave, and the 112 a fitted round could use hold
    none. The round sized to 240 reaches the incumbent, so the round is the one capped at it, with all that is
    left, and it is not counted as fitted."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_FIT", 0.8)
    z_up = _at(L, 3.2)
    assert L * step ** 3 < z_up < _at(L, columns._last_exponent(_H, (300, None), 3.0, after=0.2))
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (211,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 350)
    assert len(trees.calls) == 3 and trees.calls[2]["best_up"] == columns._up(z_up) and trees.calls[2]["limit"] == 300
    assert np.array_equal(trees.calls[2]["keep"], np.flatnonzero(root.reduced_costs <= columns._up(z_up - L)))
    assert out["search"] == "proved" and out["fitted"] == 0 and out["lower"] == columns._down(z_up)


def test_a_sized_round_that_reaches_the_incumbent_takes_the_kept_share_and_the_gap(monkeypatch):
    """The rounds may use 350 of 437 and 87 are kept back. After 50, the step (160) and the incumbent's round (236,
    0.28 of a step on) are past the 387 left, and the round sized to 240 reaches the incumbent."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_FIT", 0.8)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.2)
    z_up = _at(L, 3.28)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (236,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 437, gap=(0.0, 1e-12))
    assert int(0.2 * 437) == 87 and [c["limit"] for c in trees.calls] == [350, 340, 387]
    assert trees.calls[2]["gap"] == (0.0, 1e-12) and trees.calls[2]["best_up"] == columns._up(z_up)
    assert out["search"] == "proved" and out["closing"] == "off" and out["scout"] == "off" and out["fitted"] == 0


def test_the_incumbents_round_that_fits_after_the_whole_step_is_not_preempted(monkeypatch):
    """A share of one half and 400 left: the incumbent sits a quarter of a step above the third step, and its round
    (226) fits the 240 the step leaves. The step runs, then the incumbent's round, which proves it."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    z_up = _at(L, 3.25)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (160,), _DONE + (226,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 450)
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3)
    assert trees.calls[3]["best_up"] == columns._up(z_up) and trees.calls[3]["limit"] == 240
    assert out["search"] == "proved" and out["fitted"] == 0 and out["rounds"] == 4


def test_the_incumbents_round_that_fits_with_the_kept_share_is_not_preempted(monkeypatch):
    """The rounds may use 411 of 456 and 45 are kept back. After 50, the step (160) and the incumbent's round (226,
    a quarter of a step on) are 386 together: past the 361 the rounds may use and within the 406 left, which the
    incumbent's round takes. The step runs, then the incumbent's round with all that is left."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    z_up = _at(L, 3.25)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (160,), _DONE + (226,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 456)
    assert [c["limit"] for c in trees.calls] == [411, 401, 361, 246]
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3) and trees.calls[3]["best_up"] == columns._up(z_up)
    assert out["search"] == "proved" and out["fitted"] == 0


def test_a_whole_step_that_would_follow_only_with_the_kept_share_does_not_keep_the_step(monkeypatch):
    """Rounds of 256 and 320 grow by 1.25 a step, and the rounds may use 1,426 of 1,584. After 576, the third step
    (400) and the fourth (500) are 900 together: past the 850 the rounds may use, though within the 1,008 left.
    A whole step does not take the kept share, so none would follow, and the round is sized to half of 850."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    hist = [(1.0, (256, 0)), (2.0, (320, 0))]
    e = columns._last_exponent(hist, (850, None), 3.0)
    assert e is not None and columns._last_exponent(hist, (850, None), 3.0, full=(1008, None)) is None
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (256,), _DONE + (320,), _DONE + (425,), _STOP + (158,),
                                                _STOP + (158,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 1584)
    assert [c["limit"] for c in trees.calls[:3]] == [1426, 1170, 850]
    assert trees.calls[2]["best_up"] == columns._up(_at(L, e)) and out["fitted"] == 1


def test_with_a_share_kept_back_the_sized_round_uses_the_rounds_budget_and_the_scout_and_closing_follow(monkeypatch):
    """The rounds may use 450 of 500. The sized round finishes; the next step is predicted past what is left, so the
    scout searches below it and the closing search below the incumbent, each with the 50 kept back."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (200,), _STOP + (50,),
                                                _STOP + (50,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 500)
    e = columns._last_exponent(_H, (400, None), 3.0)
    assert [c["limit"] for c in trees.calls] == [450, 440, 400, 50, 50]
    assert trees.calls[2]["best_up"] == columns._up(_at(L, e))
    assert trees.calls[3]["best_up"] == columns._up(L * step ** 4) and trees.calls[4]["best_up"] == columns._up(z_up)
    assert out["scout"] == "none" and out["closing"] == "none" and out["lower"] == columns._down(_at(L, e))
    assert out["rounds"] == 3 and out["fitted"] == 1 and out["unfit"] == "nodes"


def test_no_scout_takes_the_place_of_the_sized_round(monkeypatch):
    """The sized round is predicted to fit, so it runs as a round and not as the scout."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("found", "proved", 1e300, 150)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 500)
    assert trees.calls[2]["iterations"] == cover.CERTIFY_ITERATIONS and trees.calls[2]["limit"] == 400
    assert out["search"] == "proved" and out["scout"] == "off" and out["closing"] == "off"


def test_a_sized_cutoff_on_a_whole_step_is_that_step_exactly(monkeypatch):
    """Rounds of 256 and 320 nodes grow by 1.25 a step. With a share of 0.8 and 625 left the third step (400) is
    within the share (500), the fourth (500) is past the 225 it leaves, and the share of that (180) holds no
    round. The share is predicted at the fourth step exactly, which is formed as the exact power and not counted
    as fitted. The search with the 125 left (:func:`columns._tail_exponent`) is stopped."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_FIT", 0.8)
    hist = [(1.0, (256, 0)), (2.0, (320, 0))]
    e = columns._last_exponent(hist, (625, None), 3.0)
    assert abs(e - 4.0) < 1e-9
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (256,), _DONE + (320,), _DONE + (500,), _STOP + (125,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 1201)
    assert len(trees.calls) == 4 and trees.calls[3]["limit"] == 125
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 4) and trees.calls[2]["limit"] == 625
    assert out["fitted"] == 0 and out["lower"] == columns._down(L * step ** 4) and out["unfit"] == "nodes"


def test_a_stretched_step_no_round_would_follow_is_sized_too(monkeypatch):
    """With a growth of 16 the third round is stretched to the fourth step (640 predicted). 1,400 left hold it within
    the share, and the half of the 760 it leaves holds no round: the round is sized to 700."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_GROWTH", 16.0)
    assert columns._stretched(_H, (1400, None), 3) == 4
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (700,), _STOP + (700,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 1450)
    e = columns._last_exponent(_H, (1400, None), 4.0)
    assert 4.0 < e < 5.0 and trees.calls[2]["best_up"] == columns._up(_at(L, e)) and out["fitted"] == 1


def test_a_root_bound_at_or_below_zero_sizes_no_round(monkeypatch):
    """With L <= 0 the last round runs alone (the closed form), whatever the budgets."""
    pool, k, root, rows, z_up, Q, _, _ = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,)])
    out = columns._certify(pool, dataclasses.replace(root, bound=0.0), k, Q, z_up, rows, 450)
    assert len(trees.calls) == 1 and trees.calls[0]["best_up"] == columns._up(z_up) and out["fitted"] == 0


# --- the rounds' log ------------------------------------------------------------------------------------------------

_NAME = "mlsynth.utils.pangeo_helpers.columns"


def _logged():
    """A log callable in ``logger.info``'s form, and the lines it was given."""
    lines = []
    return lines, lambda fmt, *args: lines.append(fmt % args)


def test_the_rounds_log_nothing_unless_given_a_log(monkeypatch, caplog, capsys):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (200,), _STOP + (150,)])
    with caplog.at_level(logging.DEBUG, logger=_NAME):
        columns._certify(pool, root, k, Q, z_up, rows, 450)
    out = capsys.readouterr()
    assert [r for r in caplog.records if r.name == _NAME] == [] and out.out == "" and out.err == ""


def test_each_round_logs_a_line_when_it_starts_and_a_line_when_it_ends(monkeypatch):
    """The start line carries the cutoff, how it was chosen, the limits and the prediction of the two rounds before;
    the end line the status, the counts, the seconds, the groups its cutoff kept and the design it found."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (200,), _STOP + (150,)])
    lines, log = _logged()
    out = columns._certify(pool, root, k, Q, z_up, rows, 450, log=log)
    e = columns._last_exponent(_H, (400, None), 3.0)
    groups = [int(c["keep"].size) for c in trees.calls]
    assert len(lines) == 2 * out["rounds"] == 8
    assert lines[0] == f"certify round 1: below {float(L * step):.10g} (whole step 1), at most 450 nodes and " \
                       f"any number of visits"
    assert lines[1].startswith("certify round 1: proved, 10 nodes, 0 visits, ")
    assert lines[1].endswith(f" s, {groups[0]} groups, design none")
    assert lines[2] == f"certify round 2: below {float(L * step ** 2):.10g} (whole step 2), at most 440 nodes and " \
                       f"any number of visits"
    assert lines[4] == f"certify round 3: below {float(_at(L, e)):.10g} (sized to the budgets, step {e:.3f}), " \
                       f"at most 400 nodes and any number of visits, predicted 200 nodes"
    assert lines[5].startswith("certify round 3: proved, 200 nodes, ") and f", {groups[2]} groups, " in lines[5]
    assert lines[6] == f"certify round 4: below {float(L * step ** 4):.10g} (whole step 4), at most 200 nodes and " \
                       f"any number of visits, predicted 640 nodes"
    assert lines[7].startswith("certify round 4: node_limit, 150 nodes, 0 visits, ")
    assert all(re.search(r", \d+\.\d\d s, ", line) for line in lines[1::2])


def test_the_log_gives_the_work_limit_and_both_predictions(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10, 100), _DONE + (40, 900), _DONE + (160, 8100), _STOP + (10, 10)])
    lines, log = _logged()
    columns._certify(pool, root, k, Q, z_up, rows, 10**6, work_limit=10**9, log=log)
    assert lines[1].startswith("certify round 1: proved, 10 nodes, 100 visits, ")
    assert lines[4].endswith("(whole step 3), at most 999,950 nodes and 999,999,000 visits, "
                             "predicted 160 nodes and 8100 visits")


def test_a_fitted_round_is_logged_as_fitted(monkeypatch):
    """150 left: the third step, predicted at 160, does not fit, and the round is fitted to half of 150."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (75,), _STOP + (75,)])
    lines, log = _logged()
    out = columns._certify(pool, root, k, Q, z_up, rows, 200, log=log)
    e, _ = columns._fit_exponent(_H, (150, None), 3.0)
    assert out["fitted"] == 1 and 2.0 < e < 3.0
    assert f"(fitted to the budgets, step {e:.3f}), at most 150 nodes" in lines[4] and "predicted 75 nodes" in lines[4]


def test_the_incumbents_round_and_a_design_found_are_logged(monkeypatch):
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    z_up = _at(L, 2.5)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("found", "proved", 1e300, 60)])
    lines, log = _logged()
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6, log=log)
    cost = float(sum((Fraction(float(pool.cost_up[j])) for j in out["rows"]), Fraction(0)))
    assert out["search"] == "proved" and len(trees.calls) == 3
    assert lines[4].startswith(f"certify round 3: below {float(z_up):.10g} (the incumbent's cutoff), at most ")
    assert lines[4].endswith(", predicted 80 nodes")
    assert lines[5].endswith(f" groups, design {cost:.10g}")


def test_the_scout_and_the_closing_search_log_their_own_lines(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (200,), _STOP + (50,),
                                                _STOP + (50,)])
    lines, log = _logged()
    out = columns._certify(pool, root, k, Q, z_up, rows, 500, log=log)
    assert out["rounds"] == 3 and len(trees.calls) == 5 and len(lines) == 10
    assert lines[6] == f"certify scout: below {float(L * step ** 4):.10g} (whole step 4 is predicted past the " \
                       f"nodes left), at most 50 nodes and any number of visits, predicted 640 nodes"
    assert lines[7].startswith("certify scout: node_limit, 50 nodes, 0 visits, ")
    assert lines[8] == f"certify closing search: below {float(z_up):.10g} (the incumbent's cutoff), at most 50 " \
                       f"nodes and any number of visits"
    assert lines[9].startswith("certify closing search: node_limit, 50 nodes, ")
    assert lines[9].endswith(f", {int(trees.calls[4]['keep'].size)} groups, design none")


def test_a_root_bound_at_or_below_zero_logs_its_one_round(monkeypatch):
    pool, k, root, rows, z_up, Q, _, _ = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,)])
    lines, log = _logged()
    columns._certify(pool, dataclasses.replace(root, bound=0.0), k, Q, z_up, rows, 450, log=log)
    assert len(lines) == 2 and lines[0] == f"certify round 1: below {float(z_up):.10g} (the incumbent's cutoff), " \
                                           f"at most 450 nodes and any number of visits"


def test_the_prediction_in_a_log_line_is_the_exponential_through_the_last_two_rounds():
    assert columns._predicted([], 1.0) == "" and columns._predicted([(1.0, (10, 100))], 2.0) == ""
    assert columns._predicted(_H, 3.0) == ", predicted 160 nodes"
    assert columns._predicted(_H, 2.0) == ", predicted 40 nodes" and columns._predicted(_H, 1.0) == ", predicted 10 nodes"
    hist = [(4.0, (100, 1000)), (4.5, (200, 3000))]
    assert columns._predicted(hist, 5.5) == ", predicted 800 nodes and 2.7e+04 visits"
    assert columns._predicted([(1.0, (40, 10)), (2.0, (40, 90))], 3.0) == ", predicted 810 visits"
    assert columns._predicted([(1.0, (40, 0)), (2.0, (30, 0))], 3.0) == ""
    assert columns._predicted([(1.0, (1, 0)), (2.0, (2, 0)), (3.0, (8, 0))], 4.0) == ", predicted 32 nodes"
    assert columns._predicted([(1.0, (1, 1)), (1.01, (1, 65))], 3.0) == ", predicted 1.014e+304 visits"   # capped


@settings(max_examples=200, deadline=None)
@given(a=st.integers(1, 10**6), grow=st.integers(1, 10**6), d=st.floats(0.01, 3.0), e=st.floats(0.0, 40.0))
def test_property_the_prediction_passes_through_the_last_two_rounds_and_rises_with_the_exponent(a, grow, d, e):
    """Property: the predicted count is the first round's at its exponent and the second's at its own, and a higher
    exponent predicts no fewer."""
    hist = [(1.0, (a, 0)), (1.0 + d, (a + grow, 0))]

    def count(x):
        return float(columns._predicted(hist, x).removeprefix(", predicted ").removesuffix(" nodes"))
    assert count(1.0) == pytest.approx(a, rel=1e-3) and count(1.0 + d) == pytest.approx(a + grow, rel=1e-3)
    assert count(e) <= count(e + 0.5) * (1 + 1e-3)


def test_the_exact_path_hands_the_rounds_its_log_when_verbose_and_none_when_silent(monkeypatch, caplog):
    """Through :func:`columns.solve_exact` with the proof stopped at its cap: verbose, each certify round logs its two
    lines on the module's logger before the certificate's own line; silent, none."""
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 20_000_000)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    n, Q = 14, 3
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(n, 20)).cumsum(axis=1)
    with caplog.at_level(logging.INFO, logger=_NAME):
        _, d = columns.solve_exact(np.arange(n), Y, Q, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name == _NAME]
    rounds = [line for line in lines if line.startswith("certify round ")]
    assert d["certify_rounds"] >= 1 and len(rounds) == 2 * d["certify_rounds"]
    assert rounds[0].startswith("certify round 1: below ") and "whole step 1" in rounds[0]
    assert lines.index(rounds[-1]) < next(i for i, line in enumerate(lines) if line.startswith("certificate:"))
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_NAME):
        columns.solve_exact(np.arange(n), Y, Q)
    assert [r for r in caplog.records if r.name == _NAME] == []


# --- edge ---------------------------------------------------------------------------------------------------------

def test_edge_either_side_of_the_budget_whose_share_after_the_step_is_the_steps_use(monkeypatch):
    """A share of one half: with 480 left the step's 160 leaves 320, whose half is the step's own use. A node more
    and a fitted round would follow, so the step runs; a node fewer and none would, so the round is sized."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    assert columns._last_exponent(_H, (481, None), 3.0) is None
    e = columns._last_exponent(_H, (479, None), 3.0)
    assert 40 * 4 ** (e - 2.0) == pytest.approx(239.5, rel=1e-12)


def test_edge_two_rounds_are_needed_before_any_round_is_sized(monkeypatch):
    """The second round has one round behind it: it is the whole step, whatever is left."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _STOP + (15,)])
    columns._certify(pool, root, k, Q, z_up, rows, 25)
    assert trees.calls[1]["best_up"] == columns._up(L * step ** 2)


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0.0, 1.0, -0.5, math.nan, math.inf, True, "0.8"])
def test_failure_a_share_that_sizes_no_round_is_refused_by_name(bad, monkeypatch):
    from mlsynth.exceptions import MlsynthConfigError
    monkeypatch.setattr(cover, "CERTIFY_FIT", bad)
    with pytest.raises(MlsynthConfigError, match="CERTIFY_FIT"):
        columns._last_exponent(_H, (400, None), 3.0)


# --- properties: the rounds on a tree of constant growth -------------------------------------------------------------

_GROWN = {}


def _grown(n1, ratio, budget, per=1, work=None, growth=None):
    """The rounds on :func:`_growing`'s tree, from an incumbent 60 steps above the root bound; the calls' cutoffs."""
    if not _GROWN:
        _, _, pool, k, root = _arm(3, 12, 2)
        _GROWN.update(pool=pool, k=k, root=root, L=Fraction(root.bound))
    L, saved, tree, calls = _GROWN["L"], vtree.search, _growing(_GROWN["L"], n1, ratio, per), []

    def logged(pool, root, keep, k, best_up, node_limit, **kw):
        out = tree(pool, root, keep, k, best_up, node_limit, **kw)
        calls.append((math.log(best_up / float(L)) / math.log(1 + cover.CERTIFY_STEP), out.status, out.nodes))
        return out
    vtree.search = logged
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_CLOSING", 0.0)
        if growth is not None:
            mp.setattr(cover, "CERTIFY_GROWTH", growth)
        out = columns._certify(_GROWN["pool"], _GROWN["root"], _GROWN["k"], 2,
                               L * (1 + Fraction(cover.CERTIFY_STEP)) ** 60, np.zeros(0, np.int64), budget,
                               work_limit=work)
    finally:
        mp.undo()
        vtree.search = saved
    return out, calls


def _reached(out):
    return math.log(float(Fraction(out["lower"]) / _GROWN["L"])) / math.log(1 + cover.CERTIFY_STEP)


def _whole(e):
    return abs(e - round(e)) < 1e-9


@settings(max_examples=300, deadline=None)
@given(n1=st.integers(1, 40), ratio=st.integers(2, 20), budget=st.integers(0, 10**7))
def test_property_on_a_tree_of_constant_growth_a_sized_round_finishes_above_the_whole_step_it_replaced(
        n1, ratio, budget):
    """Property: one whole step a round, on a tree whose count grows by a fixed ratio a step, where the fit predicts
    each round exactly. A round sized to the budget (a cutoff off the whole steps whose own whole step did not run
    before it) finishes; it is above that step by at most ln(1 + share) / ln(ratio) of a step; no round finishes
    after it; the rounds prove at least the whole steps the fixed schedule finishes and less than one more; and
    they stay in the budget. The search with all that is left (:func:`columns._tail_exponent`), the last call
    when the rounds ended on a budget, is sized to nothing and stopped, and is left out."""
    out, calls = _grown(n1, ratio, budget, growth=1.0)
    if out["unfit"] is not None:
        assert calls[-1][1] == "node_limit"
        calls = calls[:-1]
    m = _fixed_steps(n1, ratio, budget)
    assert out["nodes"] <= budget and m - 1e-9 <= _reached(out) < m + 1
    ran = set()
    for at, (e, status, _) in enumerate(calls):
        if _whole(e):
            ran.add(round(e))
        elif math.floor(e) not in ran and math.floor(e) >= 3:
            assert status == "proved" and math.floor(e) == m
            assert e <= m + math.log1p(cover.CERTIFY_FIT) / math.log(ratio) + 1e-9
            assert all(later[1] != "proved" for later in calls[at + 1:])


@settings(max_examples=300, deadline=None)
@given(n1=st.integers(1, 40), ratio=st.integers(2, 20), budget=st.integers(0, 10**7), more=st.integers(0, 10**7),
       growth=st.sampled_from([1.0, 16.0]))
def test_property_on_a_tree_of_constant_growth_a_larger_budget_proves_less_by_at_most_the_sized_reach(
        n1, ratio, budget, more, growth):
    """Property: on a tree of constant growth, a budget that holds a round after the whole step runs that step, and
    a smaller one that holds none runs the round sized to it, which reaches higher: more nodes lower the bound
    proved by at most ln(1 + share) / ln(ratio) of a step, and by nothing when the smaller budget fitted no
    round."""
    a, _ = _grown(n1, ratio, budget, growth=growth)
    b, _ = _grown(n1, ratio, budget + more, growth=growth)
    assert _reached(a) <= _reached(b) + math.log1p(cover.CERTIFY_FIT) / math.log(ratio) + 1e-9
    if a["fitted"] == 0:
        assert a["lower"] <= b["lower"]


def _planted(L, n1, ratio, at, drag):
    """A tree of constant growth with the optimum planted at the exponent ``at``: below a cutoff under it the tree
    places n1 ratio^(e - 1) nodes and finds nothing; below a cutoff above it, it finds the design and places what
    the tree at the optimum's own cutoff would, and the share ``drag`` of the rest of what a tree with no design
    would."""
    def tree(pool, root, keep, k, best_up, node_limit, **kw):
        e = math.log(best_up / float(L)) / math.log(1 + cover.CERTIFY_STEP)
        found = e > at
        need = n1 * ratio ** (min(e, at) - 1)
        if found:
            need += drag * (n1 * ratio ** (e - 1) - need)
        need = math.ceil(need - 1e-9)
        used = min(need, int(node_limit))
        done = need <= int(node_limit)
        rows = np.asarray(keep[:1], dtype=np.int64) if found and done else np.zeros(0, np.int64)
        return cover.CoverSearch("proved" if done else "node_limit", rows, float(best_up), 1e300, used,
                                 stage="volume", work=0)
    return tree


@settings(max_examples=400, deadline=None)
@given(n1=st.integers(1, 40), ratio=st.integers(2, 20), budget=st.integers(0, 10**7), at=st.floats(2.5, 12.0),
       drag=st.floats(0.0, 1.0), growth=st.sampled_from([1.0, 16.0]))
def test_property_sizing_the_last_round_loses_no_proof_the_whole_steps_reach(n1, ratio, budget, at, drag, growth):
    """Property: on a tree of constant growth with the optimum planted anywhere and found at any cost between the
    tree at its own cutoff and the tree that finds nothing, the rounds prove the optimum whenever the rounds with
    no round sized to the budget do: the sized round's cutoff is above the whole step's, and it is predicted, as a
    tree that finds nothing, within what is left."""
    if not _GROWN:
        _grown(1, 2, 0)
    L, saved = _GROWN["L"], vtree.search
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_CLOSING", 0.0)
        mp.setattr(cover, "CERTIFY_GROWTH", growth)
        vtree.search = _planted(L, n1, ratio, at, drag)
        args = (_GROWN["pool"], _GROWN["root"], _GROWN["k"], 2, L * (1 + Fraction(cover.CERTIFY_STEP)) ** 60,
                np.zeros(0, np.int64), budget)
        sized = columns._certify(*args)
        mp.setattr(columns, "_last_exponent", lambda *a, **kw: None)
        plain = columns._certify(*args)
    finally:
        mp.undo()
        vtree.search = saved
    if plain["search"] == "proved":
        assert sized["search"] == "proved"
