"""PANGEO's certify rounds: with less left than the last round used, one more round runs with all of it
(:func:`columns._tail_exponent`).

A round restarts the tree, so it costs at least the round below it, and when less is left of a budget than the last
round used no round can finish. The rounds then ended with that budget unspent. With nothing kept back for a scout or
a closing search, one more round now runs with all that is left: below the cutoff
:math:`e_1 + \\tau (e_1 - e_0) / \\ln(b / a)`, :math:`\\tau` (``cover.CERTIFY_TAIL``) over :math:`\\ln g` of a step above
the last round at a growth of g a step, where the two rounds before predict :math:`e^\\tau` times the last round's
use. It is there for a design. Stopped, it keeps any design it found and leaves the bound; finished, it is a round
like the others. It does not run when a share is kept back (the scout and the closing search look for the design
then), nor when its cutoff reaches the incumbent's. The scripted trees are ``test_pangeo_certify.py``'s: rounds of 10
then 40 nodes grow by 4 a whole step, and the scenarios are written for :math:`\\tau = 2`, which the fixture sets, so
the tail is at step 2 + 2 / ln 4 = 3.443.
"""
from __future__ import annotations

import logging
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.tests.test_pangeo_certify import (_DONE, _GROWN, _Trees, _at, _grown, _optimum, _panel, _scripted,
                                               _seed_design)
from mlsynth.utils.pangeo_helpers import columns, cover, vtree
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning

_H = [(1.0, (10, 0)), (2.0, (40, 0))]
_HW = [(1.0, (10, 100)), (2.0, (40, 900))]              # nodes times 4 a step, visits times 9
_STOP = ("none", "node_limit", 0.0)
_FOUND = ("found", "node_limit", 0.0)
_TAIL = 2.0 + 2.0 / math.log(4)
_NAME = columns.__name__


@pytest.fixture(autouse=True)
def _rounds_alone(monkeypatch):
    """No share is kept for the closing search unless a test sets one, and the tail's reach is the 2 the scenarios
    are written for, so they do not move with ``cover.CERTIFY_TAIL``."""
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.0)
    monkeypatch.setattr(cover, "CERTIFY_TAIL", 2.0)


def _logged():
    """A log callable in ``logger.info``'s form, and the lines it was given."""
    lines = []
    return lines, lambda fmt, *args: lines.append(fmt % args)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_with_less_left_than_the_last_round_used_one_more_round_runs_with_all_of_it(monkeypatch):
    """39 nodes left after rounds of 10 and 40: no round can finish. One more runs with the 39, below the cutoff at
    step 3.443, finds a design before the 39 stop it, and the design is returned with the bound of the second
    round."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _FOUND + (39,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89)
    e = columns._tail_exponent(_H, (39, None))
    assert e == pytest.approx(_TAIL, rel=1e-12)
    assert len(trees.calls) == 3 and trees.calls[2]["best_up"] == columns._up(_at(L, e))
    assert trees.calls[2]["limit"] == 39 and out["nodes"] == 89
    assert out["rows"].size and np.array_equal(out["rows"], trees.calls[2]["out"].rows)
    assert out["search"] == "node_limit" and out["lower"] == columns._down(L * step ** 2)


def test_smoke_the_exact_path_runs_the_tail_and_logs_it_when_verbose_and_nothing_when_silent(monkeypatch, caplog):
    """Through :func:`columns.solve_exact` at the default kept share, with the proof stopped at its cap and 20
    certify nodes: the stopped proof already searched below the design, so nothing is kept back, the rounds end
    on the node budget after three, and the fourth is the tail, with the 5 nodes left."""
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    n, Q = 16, 2
    Y = np.random.default_rng(7).normal(size=(n, 20)).cumsum(axis=1)
    with caplog.at_level(logging.INFO, logger=_NAME), pytest.warns(PangeoCertifiedGapWarning,
                                                                   match="certify_node_limit"):
        _, d = columns.solve_exact(np.arange(n), Y, Q, certify_node_limit=20, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name == _NAME]
    tail = [line for line in lines if "all that is left" in line]
    assert d["status"] == "certified_gap" and d["certify_rounds"] == 4
    assert len(tail) == 1 and tail[0].startswith("certify round 4: below ") and "at most 5 nodes" in tail[0]
    assert d["certify_nodes"] == 20 and np.isfinite(d["mip_gap"]) and d["mip_gap"] >= 0
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_NAME), warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        _, quiet = columns.solve_exact(np.arange(n), Y, Q, certify_node_limit=20)
    assert [r for r in caplog.records if r.name == _NAME] == [] and quiet["certify_rounds"] == 4


# --- unit: the exponent (columns._tail_exponent) --------------------------------------------------------------------

def test_fewer_than_two_finished_rounds_give_no_tail():
    assert columns._tail_exponent([], (0, None)) is None
    assert columns._tail_exponent([(1.0, (50, 500))], (10, 100)) is None


def test_the_tail_is_the_reach_over_the_log_of_the_growth_above_the_last_round():
    """Times 4 a step and a reach of 2: e squared times the last round's use is predicted 2 / ln 4 of a step above
    it."""
    e = columns._tail_exponent(_H, (39, None))
    assert e == 2.0 + 2.0 / math.log(4)
    assert 40 * 4 ** (e - 2.0) == pytest.approx(math.e ** 2 * 40, rel=1e-12)


@pytest.mark.parametrize("reach", [0.5, 1, 1.0, 2.5, 3])
def test_the_tails_distance_is_in_proportion_to_the_reach(monkeypatch, reach):
    """At a reach of 1 the tail is where the short budget's predicted use is e times its last; at any other, that
    many times as far above the last round."""
    monkeypatch.setattr(cover, "CERTIFY_TAIL", reach)
    e = columns._tail_exponent(_H, (39, None))
    assert e == 2.0 + reach * 1.0 / math.log(4)
    assert 40 * 4 ** (e - 2.0) == pytest.approx(math.exp(reach) * 40, rel=1e-12)
    assert columns._tail_exponent(_HW, (10**6, 899)) == 2.0 + reach * 1.0 / math.log(9)


def test_a_budget_with_as_much_left_as_the_last_round_used_gives_no_tail():
    """A round can finish within what the last one used when it finds a design, so the rounds decide (the whole
    step tried with what is left, :func:`columns._fit_exponent`)."""
    assert columns._tail_exponent(_H, (40, None)) is None
    assert columns._tail_exponent(_H, (10**6, None)) is None
    assert columns._tail_exponent(_H, (39, None)) is not None


def test_the_growth_is_read_over_the_exponents_of_the_last_two_rounds():
    """Half a step apart, 100 then 200 nodes is a ratio of 4 a whole step; and only the last two rounds are read."""
    hist = [(4.0, (100, 0)), (4.5, (200, 0))]
    assert columns._tail_exponent(hist, (199, None)) == pytest.approx(4.5 + 2.0 / math.log(4), rel=1e-12)
    assert columns._tail_exponent([(0.5, (1, 0))] + hist, (199, None)) == columns._tail_exponent(hist, (199, None))
    assert columns._tail_exponent([(1.0, (10, 0)), (3.0, (160, 0))], (159, None)) == pytest.approx(
        3.0 + 2.0 / math.log(4), rel=1e-12)


def test_a_short_budget_without_growth_or_without_a_limit_gives_no_tail():
    for hist in ([(1.0, (40, 0)), (2.0, (40, 0))], [(1.0, (50, 0)), (2.0, (40, 0))], [(1.0, (0, 0)), (2.0, (40, 0))]):
        assert columns._tail_exponent(hist, (39, None)) is None
    # the visits grew and have no limit; the nodes have one, with room
    assert columns._tail_exponent(_HW, (40, None)) is None


def test_the_short_budgets_growth_places_the_tail_and_the_nodes_come_first():
    by_nodes, by_work = 2.0 + 2.0 / math.log(4), 2.0 + 2.0 / math.log(9)
    assert columns._tail_exponent(_HW, (39, 10**9)) == by_nodes
    assert columns._tail_exponent(_HW, (39, None)) == by_nodes
    assert columns._tail_exponent(_HW, (10**6, 899)) == by_work
    assert columns._tail_exponent(_HW, (40, 899)) == by_work
    assert columns._tail_exponent(_HW, (39, 899)) == by_nodes
    assert columns._tail_exponent(_HW, (10**6, 900)) is None
    assert by_nodes != by_work


@settings(max_examples=400, deadline=None)
@given(a=st.integers(0, 10**6), b=st.integers(0, 10**9), wa=st.integers(0, 10**8), wb=st.integers(0, 10**11),
       d0=st.floats(0.01, 2.0), d1=st.floats(0.01, 2.0), left=st.integers(0, 10**10),
       wleft=st.one_of(st.none(), st.integers(0, 10**12)), reach=st.floats(0.05, 8.0),
       earlier=st.lists(st.tuples(st.integers(0, 10**6), st.integers(0, 10**6)), max_size=2))
def test_property_the_tail_is_where_the_first_short_budget_is_predicted_at_e_to_the_reach_times_its_last_use(
        a, b, wa, wb, d0, d1, left, wleft, reach, earlier):
    """Property: over histories, budgets and reaches. The tail is read from the first budget (the nodes, then the
    visits) that has a limit, grew over the last two rounds and has less left than the last round used; it is above
    the last round's exponent, where that budget's predicted use is e to the reach times its last; with no such
    budget there is none, whatever the reach. And every budget :func:`columns._fit_exponent` ends the rounds on is
    that one."""
    e0, e1 = 1.0, 1.0 + d0
    hist = [(0.1 * (i + 1), used) for i, used in enumerate(earlier)] + [(e0, (a, wa)), (e1, (b, wb))]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cover, "CERTIFY_TAIL", reach)
        e = columns._tail_exponent(hist, (left, wleft))
    short = [(name, u0, u1) for name, u0, u1, lim in (("nodes", a, b, left), ("work", wa, wb, wleft))
             if lim is not None and u1 > u0 > 0 and lim < u1]
    fit, binding = columns._fit_exponent(hist, (left, wleft), e1 + d1)
    if not short:
        assert e is None and fit is not None
        return
    name, u0, u1 = short[0]
    assert e > e1 and math.log(u1 / u0) * (e - e1) / (e1 - e0) == pytest.approx(reach, rel=1e-9)
    assert e == e1 + reach * (e1 - e0) / math.log(u1 / u0)
    assert fit is None and binding == name


# --- unit: the tail in the rounds -----------------------------------------------------------------------------------

def test_a_tail_its_budget_stops_with_no_design_leaves_the_design_and_the_bound(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (39,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89)
    assert len(trees.calls) == 3 and out["search"] == "node_limit" and out["nodes"] == 89
    assert np.array_equal(out["rows"], rows)
    assert out["lower"] == out["cutoff"] == columns._down(L * step ** 2)


def test_the_tail_is_counted_as_a_round_not_as_a_fitted_one_and_the_result_names_the_budget(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (39,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89)
    assert out["rounds"] == 3 and out["fitted"] == 0 and out["unfit"] == "nodes"
    assert out["scout"] == "off" and out["closing"] == "off"


def test_the_tail_takes_all_that_is_left_of_both_limits_at_the_rounds_step_count(monkeypatch):
    """899 visits left where the last round used 900, and nodes to spare: the visits' growth (times 9) places the
    tail, and it runs with every node and visit left, over the groups its cutoff keeps."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10, 100), _DONE + (40, 900), _STOP + (30, 899)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6, work_limit=1899)
    U = _at(L, 2.0 + 2.0 / math.log(9))
    assert trees.calls[2]["best_up"] == columns._up(U)
    assert (trees.calls[2]["limit"], trees.calls[2]["work_limit"]) == (10**6 - 50, 899)
    assert np.array_equal(trees.calls[2]["keep"], np.flatnonzero(root.reduced_costs <= columns._up(U - L)))
    assert trees.calls[2]["gap"] == (0.0, 0.0) and trees.calls[2]["iterations"] == cover.CERTIFY_ITERATIONS
    assert out["unfit"] == "work" and out["work"] == 1899 and out["nodes"] == 80 and out["rounds"] == 3


def test_a_tail_that_finishes_with_a_design_proves_it(monkeypatch):
    """A round whose cutoff is above the optimum costs less than its prediction: it finds the optimum and ends
    once every design below it is excluded."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("found", "proved", 0.0, 30)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89)
    assert out["search"] == "proved" and np.array_equal(out["rows"], trees.calls[2]["out"].rows)
    assert out["unfit"] is None and out["rounds"] == 3 and out["nodes"] == 80 and out["fitted"] == 0


def test_a_tail_that_finishes_with_no_design_proves_its_cutoff_and_the_rounds_go_on(monkeypatch):
    """The tail, at step 3.443, finishes with 20 of the 39 and no design: its cutoff is proved, and the first
    whole step above it, the fourth, is tried with the 19 left. Stopped, it leaves the tail's bound, and no budget
    is named: a round ran out."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _DONE + (20,), _STOP + (19,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89)
    assert len(trees.calls) == 4 and trees.calls[3]["best_up"] == columns._up(L * step ** 4)
    assert trees.calls[3]["limit"] == 19
    assert out["lower"] == out["cutoff"] == columns._down(_at(L, columns._tail_exponent(_H, (39, None))))
    assert out["rounds"] == 4 and out["fitted"] == 0 and out["unfit"] is None and out["search"] == "node_limit"


def test_a_tail_with_a_leaf_below_its_cutoff_proves_the_leaf(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    leaf = float(L * step ** 2) * 1.001
    assert leaf < float(_at(L, _TAIL))
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), ("none", "proved", leaf, 20), _STOP + (19,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89)
    assert out["lower"] == leaf


def test_with_a_share_kept_back_no_tail_runs_and_the_scout_and_the_closing_search_do(monkeypatch):
    """98 nodes with a tenth kept back: the rounds may use 89, and 39 are left of that after two. The scout
    searches below the third whole step with the 9 kept back, at the tree's own step count, and the closing search
    follows."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (9,), _STOP + (9,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 98)
    assert len(trees.calls) == 4 and trees.calls[2]["best_up"] == columns._up(L * step ** 3)
    assert trees.calls[2]["limit"] == 9 and trees.calls[2]["iterations"] is None
    assert trees.calls[3]["best_up"] == columns._up(z_up)
    assert out["rounds"] == 2 and out["scout"] == "none" and out["closing"] == "none" and out["unfit"] == "nodes"


def test_with_a_share_kept_back_and_the_incumbents_round_out_of_reach_no_tail_runs_either(monkeypatch):
    """Rounds of 10 then 160 nodes, 320 nodes with a tenth kept back, and an incumbent at step 2.9: after two
    rounds 150 are left, 118 of them the rounds', and the incumbent's round is predicted at 1940. The tail's
    cutoff, at step 2 + 2 / ln 16 = 2.721, is under the incumbent's, and the tail still does not run: the closing
    search looks for the design with the 32 kept back."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    z_up = _at(L, 2.9)
    tail = columns._tail_exponent([(1.0, (10, 0)), (2.0, (160, 0))], (118, None))
    assert tail == pytest.approx(2.721, abs=5e-4) and _at(L, tail) < z_up
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (160,), _STOP + (32,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 320)
    assert len(trees.calls) == 3 and trees.calls[2]["best_up"] == columns._up(z_up) and trees.calls[2]["limit"] == 32
    assert out["rounds"] == 2 and out["closing"] == "none" and out["scout"] == "off" and out["unfit"] == "nodes"


def test_with_a_share_kept_back_and_no_closing_search_to_repeat_the_tail_runs(monkeypatch):
    """Nothing is kept back when the stopped proof already searched below the incumbent (``searched``), whatever
    the share: the rounds have the whole budget, and the tail runs."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (39,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89, searched=z_up)
    assert len(trees.calls) == 3 and trees.calls[2]["best_up"] == columns._up(_at(L, _TAIL))
    assert trees.calls[2]["limit"] == 39 and out["scout"] == "off" and out["closing"] == "off"


def test_no_tail_runs_when_its_cutoff_reaches_the_incumbents(monkeypatch):
    """An incumbent at step 2.5: the round below it is predicted at 80 with 39 left, and the tail's cutoff, at step
    3.443, is above it. The rounds end with the 39 unspent. The same with the incumbent at step 3.2, between the
    third whole step and the tail."""
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    for at in (2.5, 3.2):
        trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,)])
        out = columns._certify(pool, root, k, Q, _at(L, at), rows, 89)
        assert len(trees.calls) == 2 and out["rounds"] == 2 and out["nodes"] == 50
        assert out["unfit"] == "nodes" and out["search"] == "node_limit"
        assert out["lower"] == columns._down(L * step ** 2)


def test_edge_a_tail_whose_cutoff_is_the_incumbents_does_not_run_and_one_a_hair_below_it_does(monkeypatch):
    pool, k, root, rows, _, Q, L, step = _scripted(monkeypatch.setattr)
    at = _at(L, columns._tail_exponent(_H, (39, None)))
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,)])
    out = columns._certify(pool, root, k, Q, at, rows, 89)
    assert len(trees.calls) == 2 and out["unfit"] == "nodes"
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (39,)])
    out = columns._certify(pool, root, k, Q, at * (1 + Fraction(1, 10**9)), rows, 89)
    assert len(trees.calls) == 3 and trees.calls[2]["best_up"] == columns._up(at) and out["rounds"] == 3


def test_with_a_gap_the_tail_is_held_against_the_gap_target_not_the_incumbent(monkeypatch):
    """The incumbent is far above, and an absolute gap brings its target to step 2.5: the tail's cutoff is past
    the target, so it does not run."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    gap = (0.0, float(z_up - _at(L, 2.5)))
    T = columns._cutoff(z_up, gap)
    assert L * step ** 2 < T < _at(L, _TAIL) < z_up
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 89, gap=gap)
    assert len(trees.calls) == 2 and out["rounds"] == 2 and out["unfit"] == "nodes"


# --- unit: the log ----------------------------------------------------------------------------------------------------

def test_the_tail_logs_nothing_unless_given_a_log(monkeypatch, caplog, capsys):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _FOUND + (39,)])
    with caplog.at_level(logging.DEBUG, logger=_NAME):
        columns._certify(pool, root, k, Q, z_up, rows, 89)
    out = capsys.readouterr()
    assert [r for r in caplog.records if r.name == _NAME] == [] and out.out == "" and out.err == ""


def test_the_tail_logs_its_cutoff_how_it_was_chosen_its_limits_and_its_prediction(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _FOUND + (39,)])
    lines, log = _logged()
    out = columns._certify(pool, root, k, Q, z_up, rows, 89, log=log)
    assert len(lines) == 2 * out["rounds"] == 6
    assert lines[4] == (f"certify round 3: below {float(_at(L, _TAIL)):.10g} (all that is left, step 3.443), "
                        "at most 39 nodes and any number of visits, predicted 295.6 nodes")
    assert lines[5].startswith("certify round 3: node_limit, 39 nodes, 0 visits, ")
    found = float(sum(Fraction(float(pool.cost_up[j])) for j in trees.calls[2]["out"].rows))
    assert lines[5].endswith(f" groups, design {found:.10g}")


def test_the_tails_log_gives_the_work_limit_and_both_predictions(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10, 100), _DONE + (40, 900), _STOP + (30, 899)])
    lines, log = _logged()
    columns._certify(pool, root, k, Q, z_up, rows, 10**6, work_limit=1899, log=log)
    e = 2.0 + 2.0 / math.log(9)
    assert f"(all that is left, step {e:.3f}), at most 999,950 nodes and 899 visits, " in lines[4]
    assert lines[4].endswith("predicted %.4g nodes and %.4g visits" % (40 * 4 ** (e - 2.0), math.e ** 2 * 900))


# --- edge -----------------------------------------------------------------------------------------------------------

def test_edge_a_tail_runs_with_one_node_left_and_none_with_no_node_left(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (1,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 51)
    assert len(trees.calls) == 3 and trees.calls[2]["limit"] == 1 and out["nodes"] == 51
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 50)
    assert len(trees.calls) == 2 and out["rounds"] == 2 and out["unfit"] is None


def test_edge_with_as_much_left_as_the_last_round_used_the_whole_step_is_tried_not_the_tail(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (40,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 90)
    assert trees.calls[2]["best_up"] == columns._up(L * step ** 3) and trees.calls[2]["limit"] == 40
    assert out["unfit"] is None and out["rounds"] == 3


def test_edge_one_finished_round_gives_no_tail(monkeypatch):
    """With one finished round there is no growth to read: the second whole step is tried with the 5 left."""
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _STOP + (5,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 15)
    assert len(trees.calls) == 2 and trees.calls[1]["best_up"] == columns._up(L * step ** 2)
    assert out["rounds"] == 2 and out["unfit"] is None


# --- failure --------------------------------------------------------------------------------------------------------

def test_failure_an_error_in_the_tails_tree_is_raised(monkeypatch):
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    calls = []

    def tree(pool_, root_, keep, k_, best_up, node_limit, **kw):
        calls.append(best_up)
        if len(calls) == 3:
            raise MlsynthEstimationError("the tail's tree failed")
        return cover.CoverSearch("proved", np.zeros(0, np.int64), float(best_up), 1e300, (10, 40)[len(calls) - 1],
                                 stage="volume", work=0)

    monkeypatch.setattr(vtree, "search", tree)
    with pytest.raises(MlsynthEstimationError, match="the tail's tree failed"):
        columns._certify(pool, root, k, Q, z_up, rows, 89)
    assert len(calls) == 3 and calls[2] == columns._up(_at(L, _TAIL))


@pytest.mark.parametrize("reach", [0, 0.0, -1.0, math.inf, math.nan, True, "2", None])
def test_failure_a_reach_that_is_not_a_finite_number_above_zero_raises(monkeypatch, reach):
    """A reach of 0 would run the last round again and an infinite one has no cutoff: both are refused where the
    reach is read, before any history is, and the rounds report it."""
    monkeypatch.setattr(cover, "CERTIFY_TAIL", reach)
    for hist, lefts in ((_H, (39, None)), ([], (0, None)), (_H, (10**6, None))):
        with pytest.raises(MlsynthConfigError, match="cover.CERTIFY_TAIL must be finite and above 0"):
            columns._tail_exponent(hist, lefts)
    pool, k, root, rows, z_up, Q, L, step = _scripted(monkeypatch.setattr)
    _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (40,), _STOP + (39,)])
    with pytest.raises(MlsynthConfigError, match="cover.CERTIFY_TAIL must be finite and above 0"):
        columns._certify(pool, root, k, Q, z_up, rows, 89)


# --- properties -----------------------------------------------------------------------------------------------------

def _without_the_tail(run):
    """``run()`` with the tail switched off: the rounds end with budget left, as they did before it."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(columns, "_tail_exponent", lambda hist, lefts: None)
        return run()


@settings(max_examples=300, deadline=None)
@given(n1=st.integers(1, 40), ratio=st.integers(2, 20), budget=st.integers(0, 10**7), per=st.integers(1, 30),
       work=st.one_of(st.none(), st.integers(1, 10**8)))
def test_property_on_a_tree_of_constant_growth_the_tail_spends_what_is_left_and_proves_nothing(
        n1, ratio, budget, per, work):
    """Property: where every whole step costs a fixed multiple of the one before and no design is found, a round
    above the last costs more than the last, so the tail is stopped. Against the rounds without it: the bound,
    the cutoff and the fitted rounds are the same; it runs exactly when the rounds ended on a budget with less
    left than the last round used; and it leaves no node, or less than one node's visits."""
    run = lambda: _grown(n1, ratio, budget, per, work)
    out, plain = run(), _without_the_tail(run)
    assert (out["lower"], out["cutoff"], out["fitted"]) == (plain["lower"], plain["cutoff"], plain["fitted"])
    assert out["unfit"] == plain["unfit"] and out["search"] == plain["search"] == "node_limit"
    assert out["rounds"] == plain["rounds"] + (plain["unfit"] is not None)
    assert out["nodes"] <= budget and (work is None or out["work"] <= work)
    if plain["unfit"] is not None:
        assert out["nodes"] == budget or (work is not None and work - out["work"] < per)
        assert out["nodes"] > plain["nodes"] or plain["nodes"] == budget or (
            work is not None and work - plain["work"] < per)


def _planted(L, n1, ratio, at, place, seen):
    """A tree of constant growth with the optimum planted at the exponent ``at``. Below a cutoff under it the tree
    places n1 ratio^(e - 1) nodes and finds nothing. Below a cutoff above it, it meets the design after the share
    ``place`` of those nodes and ends after as many as the tree at the optimum's own cutoff places, or at the
    design when that comes later; stopped after it met the design, it returns it. ``seen`` receives each call's
    exponent, node limit, the node the design is met at (infinite when the cutoff does not hold it) and the nodes
    the tree needs to end."""
    def tree(pool, root, keep, k, best_up, node_limit, **kw):
        e = math.log(best_up / float(L)) / math.log(1 + cover.CERTIFY_STEP)
        full = math.ceil(n1 * ratio ** (e - 1) - 1e-9)
        met = max(1, math.ceil(place * full)) if e > at else math.inf
        need = max(met, math.ceil(n1 * ratio ** (at - 1) - 1e-9)) if e > at else full
        seen.append((e, int(node_limit), met, need))
        rows = np.asarray(keep[:1], dtype=np.int64) if met <= int(node_limit) else np.zeros(0, np.int64)
        return cover.CoverSearch("proved" if need <= int(node_limit) else "node_limit", rows, float(best_up), 1e300,
                                 min(need, int(node_limit)), stage="volume", work=0)
    return tree


@settings(max_examples=500, deadline=None)
@given(n1=st.integers(1, 40), ratio=st.integers(2, 20), budget=st.integers(0, 10**6), above=st.floats(0.0, 1.5),
       place=st.floats(0.0, 0.5), share=st.floats(0.01, 0.99))
def test_property_on_a_planted_tree_the_tail_returns_the_optimum_exactly_when_it_holds_it_and_meets_it_in_time(
        n1, ratio, budget, above, place, share):
    """Property: on a tree of constant growth with the optimum planted ``above`` steps over the step the budget
    ends the whole steps at, and met at any place in the first half of a round that holds it. When the rounds
    without the tail end on the budget, the tail takes all that is left, at the exponent the last two rounds give,
    and is stopped: a tree that holds the optimum places at least the nodes of the round below it, more than is
    left. It returns the optimum exactly when its cutoff is above the optimum and the node the optimum is met at
    is within what is left; otherwise the design is the rounds'. The bound is the rounds' either way. When the
    rounds end any other way, the tail changes nothing."""
    if not _GROWN:
        _grown(1, 2, 0, 1, None)
    L, pool, k, root = (_GROWN[key] for key in ("L", "pool", "k", "root"))
    m = 0                                                   # the whole steps a tree with no design finishes
    while sum(n1 * ratio ** j for j in range(m + 1)) <= budget and m < 40:
        m += 1
    seen = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cover, "CERTIFY_FIT", share)
        mp.setattr(vtree, "search", _planted(L, n1, ratio, m + above, place, seen))
        run = lambda: columns._certify(pool, root, k, 2, L * (1 + Fraction(cover.CERTIFY_STEP)) ** 60,
                                       np.zeros(0, np.int64), budget)
        out, with_tail = run(), list(seen)
        del seen[:]
        plain, without = _without_the_tail(run), list(seen)
    keys = ("search", "lower", "cutoff", "rounds", "fitted", "unfit", "nodes")
    if plain["unfit"] is None:
        assert [out[key] for key in keys] == [plain[key] for key in keys] and with_tail == without
        return
    assert plain["search"] == "node_limit" and not plain["rows"].size and with_tail[:len(without)] == without
    (e0, _, _, n0), (e1, _, _, n1_last) = [call for call in without if call[3] <= call[1]][-2:]
    e, limit, met, need = with_tail[len(without)]
    assert limit == budget - plain["nodes"] < n1_last
    assert e == pytest.approx(columns._tail_exponent([(e0, (n0, 0)), (e1, (n1_last, 0))], (limit, None)), abs=1e-6)
    assert need > limit and out["rows"].size == (met <= limit)
    assert [out[key] for key in keys[:3]] == [plain[key] for key in keys[:3]]
    assert out["nodes"] == budget and out["rounds"] == plain["rounds"] + 1 and out["unfit"] == plain["unfit"]


@pytest.mark.parametrize("n, Q, seed, budget", [(12, 3, 7, 130), (13, 2, 5, 23)])
def test_on_a_real_tree_the_tail_spends_what_the_rounds_left_and_returns_a_design_under_its_cutoff(n, Q, seed, budget):
    """Two arms whose rounds end on the node budget with the seed design, many times the bound, still the
    incumbent. The tail spends the nodes the rounds left, is stopped, and returns a design under its cutoff; the
    bound is the rounds'."""
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    rows, z_up = _seed_design(pool, n)
    ups, real = [], vtree.search
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vtree, "search", lambda *a, **kw: ups.append(a[4]) or real(*a, **kw))
        run = lambda: columns._certify(pool, root, k, Q, z_up, rows, budget)
        out = run()
        tail_up = ups[-1]
        plain = _without_the_tail(run)
    cost = lambda res: float(pool.cost[res["rows"]].sum())
    assert plain["unfit"] == "nodes" and plain["nodes"] < budget and sorted(plain["rows"]) == sorted(rows)
    assert out["nodes"] == budget and out["rounds"] == plain["rounds"] + 1 and out["unfit"] == "nodes"
    assert out["lower"] == plain["lower"] and out["search"] == "node_limit" and out["fitted"] == plain["fitted"]
    assert cost(out) < tail_up < cost(plain) / 5
    z = _optimum(pool, root, k, Q)
    assert out["lower"] <= z * (1 + 1e-9) + 1e-12 and cost(out) >= z * (1 - 1e-9)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.integers(2, 3),
       raw=st.one_of(st.none(), st.integers(0, 4000)), pick=st.floats(0.0, 1.0), frac=st.floats(0.0, 1.0),
       work=st.one_of(st.none(), st.integers(1, 400_000)))
def test_property_against_the_rounds_without_it_the_tail_keeps_the_bound_and_the_design_or_betters_them(
        seed, n, Q, raw, pick, frac, work):
    """Property: over arms and budgets through the real tree. The rounds with the tail prove a bound at least as
    high and return a design at most as dear as the rounds without it, within the same node limit (the tree reads
    its visit limit between nodes, so a round can pass it by one node's visits), and the two still bracket the
    optimum. The node budget is any number, or the arm's own first rounds and a part of the next, where the rounds
    end with less left than the last used."""
    if not columns.feasible(n, Q, 1):
        return
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    rows, z_up = _seed_design(pool, n)
    z = _optimum(pool, root, k, Q)
    budget = raw
    if budget is None:
        sizes, real = [], vtree.search
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(vtree, "search", lambda *a, **kw: sizes.append(real(*a, **kw)) or sizes[-1])
            columns._certify(pool, root, k, Q, z_up, rows, 10**8)
        sizes = [int(res.nodes) for res in sizes]
        upto = min(len(sizes), 2 + int(pick * len(sizes)))
        budget = sum(sizes[:upto]) + int(frac * sizes[upto - 1])
    run = lambda: columns._certify(pool, root, k, Q, z_up, rows, budget, work_limit=work)
    out, plain = run(), _without_the_tail(run)
    cost = lambda res: float(pool.cost[res["rows"]].sum())
    assert out["lower"] >= plain["lower"] and cost(out) <= cost(plain) * (1 + 1e-12)
    assert out["rounds"] >= plain["rounds"] and out["nodes"] >= plain["nodes"] and out["work"] >= plain["work"]
    assert out["nodes"] <= budget
    assert out["lower"] <= z * (1 + 1e-9) + 1e-12 and cost(out) >= z * (1 - 1e-9)
    if plain["search"] == "proved":
        assert out["search"] == "proved" and out["rounds"] == plain["rounds"]
