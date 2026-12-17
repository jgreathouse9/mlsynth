"""PANGEO's certificate first: the iterative cutoff run from the start design, before POPMUSIC and the proof.

:func:`columns._certify` takes four keyword options, each off by default so the rounds after a capped proof run as
they did before:

- ``growth`` (a ratio K): after two finished rounds the next whole step is sized so that its round is predicted to
  cost about K times the last, at least one step (:func:`columns._next_exponent`), still fitted to the budgets
  (:func:`columns._fit_exponent`).
- ``trial``: the first finished round that places at least ``cover.CERTIFY_TRIAL_NODES`` nodes is run again at
  ``cover.CERTIFY_TRIAL_ITERATIONS`` volume steps a node; the rounds keep that setting when its tree visited fewer
  groups, the default otherwise, and the history is rescaled to the setting kept.
- ``gate`` (a node and a work budget): at that same round, before the trial, the round at the incumbent's own cutoff
  is predicted from the last two rounds; when it fits both budgets, the rounds hand over (``search="gated"``).
- ``resume`` (a state a run returned): the rounds go on from where that run left them.

:func:`columns.solve_exact` runs the stage with ``certify_first_node_limit`` > 0 (off by default; the estimator's
config sets it): a proved stage returns the design with no POPMUSIC, proof or MIP; a stage that hands over or runs out
leaves the solve to POPMUSIC and the proof as before, from the better of the two designs, and the certificate after
a capped proof resumes the stage's rounds.

The scripted trees below place a set number of nodes at each cutoff, at each step count, so every schedule is an
oracle computed here.
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, mip, vtree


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


_STEP = 1 + Fraction(cover.CERTIFY_STEP)


def _exponent(L, best_up):
    """The exponent e of the cutoff L (1 + step)^e a round searched below, from the bound it was handed."""
    return math.log(best_up / float(L)) / math.log(float(_STEP))


class _Law:
    """A scripted tree for ``vtree.search``: at the cutoff L (1 + step)^e it places ``n1 * ratio^(e - 1)`` nodes
    (rounded up) at the default step count, ``f100`` times as many at ``cover.CERTIFY_TRIAL_ITERATIONS``, and visits
    ``per`` (default) or ``per100`` groups a node; ``table`` (exponent to nodes) replaces the law where it has the
    exponent. It finds a design (the first kept group stands for one) at every cutoff at or above ``find`` and none
    below, and is stopped at its node and work caps. Every call is recorded with its exponent, the bound it was
    handed, its step count, caps and result."""

    def __init__(self, set_attr, L, n1, ratio, f100=1.0, per=1, per100=None, find=None, table=None):
        self.calls = []
        self.L, self.n1, self.ratio, self.f100 = float(L), n1, ratio, f100
        self.per, self.per100, self.find, self.table = per, per if per100 is None else per100, find, table or {}

        def tree(pool, root, keep, k, best_up, node_limit, **kw):
            e = round(_exponent(self.L, best_up), 9)
            it = kw.get("iterations")
            more = it == cover.CERTIFY_TRIAL_ITERATIONS
            base = self.table.get(e, self.n1 * self.ratio ** (e - 1))
            need = math.ceil(base * (self.f100 if more else 1.0) - 1e-9)
            per = self.per100 if more else self.per
            wl = kw.get("work_limit")
            cap = int(node_limit) if wl is None else min(int(node_limit), int(wl) // per)
            used = min(need, cap)
            found = self.find is not None and e >= self.find - 1e-9
            rows = np.asarray(keep[:1], dtype=np.int64) if found else np.zeros(0, np.int64)
            up = float(pool.cost_up[rows].sum()) if rows.size else float(best_up)
            out = cover.CoverSearch("proved" if need <= cap else "node_limit", rows, up, 1e300, used,
                                    stage="volume", work=used * per)
            self.calls.append(dict(e=e, best_up=float(best_up), iterations=it, limit=int(node_limit), work_limit=wl,
                                   out=out))
            return out
        set_attr(vtree, "search", tree)

    @property
    def exponents(self):
        return [c["e"] for c in self.calls]


def _fake_arm():
    """A 12-unit Q = 2 arm whose pool and root the scripted rounds run over."""
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, _ = _seed_design(pool, n)
    return pool, root, k, Q, rows


def _far_up(root, e=80):
    """An incumbent bound e whole steps above the root bound: no scripted round below it is the last."""
    return Fraction(root.bound) * _STEP ** e


def _run(monkeypatch, law=None, budget=10**9, work=None, up=None, **opts):
    pool, root, k, Q, rows = _fake_arm()
    tree = _Law(monkeypatch.setattr, root.bound, **(law or dict(n1=10, ratio=2)))
    z_up = _far_up(root) if up is None else up(root)
    out = columns._certify(pool, root, k, Q, z_up, rows, budget, work_limit=work, **opts)
    return out, tree, root


# --- growth: rounds sized to cost about K times the last ------------------------------------------------------------

def test_growth_takes_whole_steps_until_two_rounds_have_finished(monkeypatch):
    """With fewer than two finished rounds there is no growth to read, so the first two rounds are e = 1 and 2."""
    _, tree, _ = _run(monkeypatch, budget=10**5, growth=16.0)
    assert tree.exponents[:2] == [1.0, 2.0]


def test_growth_sizes_the_step_so_the_round_costs_about_K_times_the_last(monkeypatch):
    """On a tree that doubles a step, K = 16 is four doublings: after e = 1 and 2 the rounds are at 6, 10, 14."""
    _, tree, _ = _run(monkeypatch, budget=10**7, growth=16.0)
    assert tree.exponents[:5] == pytest.approx([1.0, 2.0, 6.0, 10.0, 14.0], abs=1e-9)


def test_a_sized_step_need_not_be_whole(monkeypatch):
    """On a tree that triples a step, K = 16 is ln 16 / ln 3 = 2.52 steps: the third round searches below
    L (1 + step)^4.52, not below a whole step."""
    _, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=3), budget=10**7, growth=16.0)
    d = math.log(16.0) / math.log(3.0)
    assert tree.exponents[:4] == pytest.approx([1.0, 2.0, 2.0 + d, 2.0 + 2 * d], abs=1e-6)


def test_growth_never_steps_less_than_one_whole_step(monkeypatch):
    """On a tree that grows 32-fold a step, K = 16 is under one step, so the rounds take whole steps."""
    _, tree, _ = _run(monkeypatch, law=dict(n1=2, ratio=32), budget=10**8, growth=16.0)
    assert tree.exponents[:4] == pytest.approx([1.0, 2.0, 3.0, 4.0], abs=1e-9)


def test_growth_takes_a_whole_step_when_the_rounds_did_not_grow(monkeypatch):
    _, tree, _ = _run(monkeypatch, law=dict(n1=7, ratio=1), budget=60, growth=16.0)
    assert tree.exponents[:5] == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0], abs=1e-9)


def test_next_exponent_reads_the_nodes_of_the_last_two_rounds():
    hist = [(1.0, (10, 999)), (2.0, (20, 1)), (6.0, (320, 5))]
    assert columns._next_exponent(hist, 16.0) == pytest.approx(10.0)
    assert columns._next_exponent(hist[:1], 16.0) == 2.0
    assert columns._next_exponent(hist, None) == 7.0
    assert columns._next_exponent([(1.0, (10, 0)), (2.5, (10, 0))], 16.0) == 3.5
    assert columns._next_exponent([(1.0, (0, 0)), (2.0, (5, 0))], 16.0) == 3.0


def test_a_growth_step_predicted_not_to_fit_is_fitted_below_it_and_then_tried_again(monkeypatch):
    """With 1,000 nodes, after e = 1, 2 (10 and 20 nodes) and 6 (320), the step at 10 is predicted at 5,120: the
    round searches below the cutoff fitted to the share of what is left (:func:`columns._fit_exponent`)."""
    out, tree, _ = _run(monkeypatch, budget=1000, growth=16.0)
    assert tree.exponents[:3] == pytest.approx([1.0, 2.0, 6.0], abs=1e-9)
    left = 1000 - 10 - 20 - 320
    fit, binding = columns._fit_exponent([(2.0, (20, 20)), (6.0, (320, 320))], (left, None), 10.0)
    assert binding == "nodes" and 6.0 < fit < 10.0
    assert tree.exponents[3] == pytest.approx(fit, abs=1e-6) and out["fitted"] >= 1


# --- the trial: the step count read off one round run twice ---------------------------------------------------------

@pytest.fixture
def trial_nodes(monkeypatch):
    monkeypatch.setattr(cover, "CERTIFY_TRIAL_NODES", 100)


def _at(tree, it=None):
    return [c["e"] for c in tree.calls if c["iterations"] == it]


def test_the_trial_reruns_the_first_round_of_the_trial_nodes_at_more_steps(monkeypatch, trial_nodes):
    """Rounds of 10, 20, 40, 80 and 160 nodes: the fifth is the first of at least 100, and it is run again at
    ``CERTIFY_TRIAL_ITERATIONS`` steps a node, at the same cutoff, right after it."""
    _, tree, _ = _run(monkeypatch, budget=3000, trial=True)
    its = [c["iterations"] for c in tree.calls]
    assert its[:5] == [None] * 5 and its[5] == cover.CERTIFY_TRIAL_ITERATIONS
    assert tree.exponents[5] == tree.exponents[4] == 5.0


def test_the_trial_keeps_more_steps_when_their_tree_visits_fewer_groups(monkeypatch, trial_nodes):
    """Half the nodes at 1.5 times the visits a node: 0.75 of the visits, so every later round runs at more
    steps."""
    out, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=2, f100=0.5, per=2, per100=3), budget=5000, trial=True)
    assert tree.calls[5]["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS
    assert all(c["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS for c in tree.calls[6:]) and len(tree.calls) > 6
    assert out["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS


def test_the_trial_keeps_the_default_when_more_steps_visit_more_groups(monkeypatch, trial_nodes):
    out, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=2, f100=0.8, per=2, per100=3), budget=5000, trial=True)
    assert _at(tree, cover.CERTIFY_TRIAL_ITERATIONS) == [5.0] and len(tree.calls) > 6
    assert all(c["iterations"] is None for c in tree.calls[6:]) and out["iterations"] == vtree.ITERATIONS


def test_a_tie_in_visits_keeps_the_default(monkeypatch, trial_nodes):
    out, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=2, f100=0.5, per=2, per100=4), budget=5000, trial=True)
    assert tree.calls[5]["out"].work == tree.calls[4]["out"].work
    assert all(c["iterations"] is None for c in tree.calls[6:]) and out["iterations"] == vtree.ITERATIONS


def test_the_trial_runs_once(monkeypatch, trial_nodes):
    """Later rounds of at least the trial's nodes are not run again, whichever setting the trial kept."""
    for f100, per100 in ((0.5, 3), (0.8, 3)):
        _, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=2, f100=f100, per=2, per100=per100), budget=10**5,
                          trial=True)
        es = tree.exponents
        assert sum(a == b for a, b in zip(es, es[1:])) == 1


def test_both_runs_of_the_trial_count_against_both_budgets(monkeypatch, trial_nodes):
    out, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=2, f100=0.5, per=2, per100=3), budget=5000,
                        work=10**5, trial=True)
    assert out["nodes"] == sum(c["out"].nodes for c in tree.calls) and out["rounds"] == len(tree.calls)
    assert out["work"] == sum(c["out"].work for c in tree.calls)
    used = sum(c["out"].nodes for c in tree.calls[:5])
    used_w = sum(c["out"].work for c in tree.calls[:5])
    assert tree.calls[5]["limit"] == 5000 - used and tree.calls[5]["work_limit"] == 10**5 - used_w


def test_after_a_switch_the_history_is_rescaled_by_the_trials_ratios(monkeypatch):
    """At 100 steps the tree places half the nodes at a half of the visits. The trial runs at the second round
    (20 nodes; the trial's 10), so the growth read from the first two rounds is the first scaled by a half against
    the trial's count: a doubling, and K = 16 puts the next round at 6. Read unscaled (10 against 10), it would
    be flat, and the next round at 3."""
    monkeypatch.setattr(cover, "CERTIFY_TRIAL_NODES", 15)
    out, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=2, f100=0.5, per=2, per100=2), budget=10**5,
                        growth=16.0, trial=True)
    assert tree.exponents[:3] == [1.0, 2.0, 2.0] and tree.calls[2]["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS
    assert tree.exponents[3] == pytest.approx(6.0, abs=1e-9)
    hist = out["state"]["hist"]
    assert hist[0][1] == pytest.approx((5.0, 10.0)) and hist[1][1] == (10, 20)


def test_a_rerun_its_budget_stops_keeps_the_default_and_the_first_runs_bound(monkeypatch, trial_nodes):
    """The fifth round (160 nodes) leaves 40 of 350 nodes; the rerun, which would place 80 with fewer visits, is
    stopped, so the default is kept and the bound is the fifth round's cutoff."""
    out, tree, root = _run(monkeypatch, law=dict(n1=10, ratio=2, f100=0.5, per=1, per100=1), budget=350,
                           trial=True)
    assert tree.calls[5]["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS and tree.calls[5]["out"].status != "proved"
    assert out["iterations"] == vtree.ITERATIONS and out["state"]["iterations"] is None
    assert out["lower"] == columns._down(Fraction(root.bound) * _STEP ** 5) and out["search"] == "node_limit"


def test_a_round_that_finds_a_design_is_not_run_again(monkeypatch, trial_nodes):
    """The fifth round is the first of the trial's nodes and finds the design: it proves it, and no round is
    rerun."""
    out, tree, _ = _run(monkeypatch, law=dict(n1=10, ratio=2, find=5), budget=10**5, trial=True)
    assert out["search"] == "proved" and len(tree.calls) == 5
    assert all(c["iterations"] is None for c in tree.calls)


def test_the_trial_off_runs_every_round_at_the_default(monkeypatch, trial_nodes):
    _, tree, _ = _run(monkeypatch, budget=10**4)
    assert all(c["iterations"] is None for c in tree.calls)
    es = tree.exponents
    assert all(b > a for a, b in zip(es, es[1:]))


# --- the gate: hand the arm to the proof when the proof is predicted to fit ---------------------------------------

def _up_at(e):
    return lambda root: Fraction(root.bound) * _STEP ** e


def test_the_gate_hands_over_when_the_round_at_the_incumbent_is_predicted_to_fit(monkeypatch, trial_nodes):
    """Rounds of 10, 20, 40, 80 and 160 nodes on a tree that doubles; the incumbent's cutoff is at e = 9, where the
    round is predicted at 160 * 2^4 = 2,560 nodes. A gate of 2,561 hands over after the fifth round, with no
    trial; a gate of 2,559 does not."""
    out, tree, root = _run(monkeypatch, up=_up_at(9), gate=(2561, None), trial=True)
    assert out["search"] == "gated" and len(tree.calls) == 5
    assert out["lower"] == columns._down(Fraction(root.bound) * _STEP ** 5)
    out, tree, _ = _run(monkeypatch, up=_up_at(9), gate=(2559, None), trial=True)
    assert out["search"] != "gated" and tree.calls[5]["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS


def test_the_gate_reads_the_work_budget_too(monkeypatch, trial_nodes):
    """Three visits a node: the round at the incumbent is predicted at 7,680 visits."""
    law = dict(n1=10, ratio=2, per=3)
    out, _, _ = _run(monkeypatch, law=law, up=_up_at(9), gate=(10**6, 7681))
    assert out["search"] == "gated"
    out, _, _ = _run(monkeypatch, law=law, up=_up_at(9), gate=(10**6, 7679))
    assert out["search"] != "gated"
    out, _, _ = _run(monkeypatch, law=law, up=_up_at(9), gate=(2559, 10**9))
    assert out["search"] != "gated"


def test_a_round_whose_count_fell_is_predicted_at_that_count(monkeypatch, trial_nodes):
    """300 nodes, then 150: the round at the incumbent is predicted at 150, not at 150 halved per step."""
    law = dict(n1=10, ratio=2, table={1.0: 300, 2.0: 150})
    out, tree, _ = _run(monkeypatch, law=law, up=_up_at(30), gate=(149, None), budget=2000)
    assert out["search"] != "gated" and len(tree.calls) > 2
    out, tree, _ = _run(monkeypatch, law=law, up=_up_at(30), gate=(150, None), budget=2000)
    assert out["search"] == "gated" and len(tree.calls) == 2


def test_the_decision_waits_for_a_round_with_one_before_it(monkeypatch, trial_nodes):
    """The first round places 200 nodes, past the trial's, but with no round before it there is nothing to predict
    from: the second round is the one the gate and the trial are read at."""
    out, tree, _ = _run(monkeypatch, law=dict(n1=200, ratio=2), up=_up_at(9), gate=(10**12, None), trial=True,
                        budget=10**6)
    assert out["search"] == "gated" and tree.exponents == [1.0, 2.0]
    out, tree, _ = _run(monkeypatch, law=dict(n1=200, ratio=2), up=_up_at(9), trial=True, budget=10**6)
    assert [c["iterations"] for c in tree.calls[:3]] == [None, None, cover.CERTIFY_TRIAL_ITERATIONS]
    assert tree.exponents[1] == tree.exponents[2] == 2.0


def test_the_gate_is_read_once(monkeypatch, trial_nodes):
    """Read at the second round (400 against 200 nodes), the round at the incumbent is predicted at 51,200 and the
    rounds go on; the third (410) would predict under 500, but the gate is not read again."""
    law = dict(n1=200, ratio=2, table={3.0: 410, 4.0: 420, 5.0: 430, 6.0: 440, 7.0: 450, 8.0: 460})
    out, tree, _ = _run(monkeypatch, law=law, up=_up_at(9), gate=(10**4, None), budget=10**6)
    assert out["search"] == "proved" and len(tree.calls) == 9


def test_a_round_that_does_not_grow_is_predicted_flat(monkeypatch, trial_nodes):
    _, tree, _ = _run(monkeypatch, law=dict(n1=150, ratio=1), up=_up_at(30), gate=(150, None))
    assert len(tree.calls) == 2
    out, tree, _ = _run(monkeypatch, law=dict(n1=150, ratio=1), up=_up_at(30), gate=(149, None), budget=1500)
    assert out["search"] != "gated" and len(tree.calls) > 2


def test_the_gate_and_the_trial_wait_for_a_round_of_the_trial_nodes(monkeypatch, trial_nodes):
    """The rounds below the trial's nodes are neither gated nor run twice."""
    _, tree, _ = _run(monkeypatch, up=_up_at(9), gate=(10**12, None), trial=True)
    assert len(tree.calls) == 5 and tree.exponents == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_gate_fits_is_the_exponential_through_the_last_two_rounds():
    hist = [(2.0, (20, 60)), (5.0, (160, 480))]
    assert columns._gate_fits(hist, 8.0, (1280, 3840))
    assert not columns._gate_fits(hist, 8.0, (1279, 3840))
    assert not columns._gate_fits(hist, 8.0, (1280, 3839))
    assert columns._gate_fits(hist, 8.0, (1280, None))
    fell = [(1.0, (300, 0)), (2.0, (150, 0))]     # a count that fell is held at its last value, not extrapolated
    assert columns._gate_fits(fell, 30.0, (150, None)) and not columns._gate_fits(fell, 30.0, (149, None))
    assert not columns._gate_fits([(1.0, (2, 0)), (1.001, (10**9, 0))], 500.0, (10**300, None))


# --- resume --------------------------------------------------------------------------------------------------------

def test_resume_goes_on_from_the_state_a_run_left(monkeypatch):
    """A run of 150 nodes finishes 10, 20, 40, 80 nodes of rounds (e = 1..4) and is stopped in the fifth; resumed,
    the rounds start at the fifth, and the bound proved over both runs is the one an unstopped run proves."""
    out, tree, root = _run(monkeypatch, budget=150)
    assert out["search"] == "node_limit" and out["state"]["next"] == 5.0
    assert out["lower"] == columns._down(Fraction(root.bound) * _STEP ** 4)
    again, tree2, _ = _run(monkeypatch, budget=10**4, resume=out["state"])
    assert tree2.exponents[0] == 5.0 and again["lower"] >= out["lower"]
    whole, _, _ = _run(monkeypatch, budget=10**4 + 150)
    assert again["lower"] == whole["lower"] and again["cutoff"] == whole["cutoff"]


def test_resume_with_less_left_than_the_last_round_used_ends_at_once_with_the_resumed_bound(monkeypatch):
    out, _, _ = _run(monkeypatch, budget=150)
    again, tree, _ = _run(monkeypatch, budget=79, resume=out["state"])
    assert tree.calls == [] and again["unfit"] == "nodes"
    assert again["lower"] == out["lower"] and again["cutoff"] == out["cutoff"] and again["rounds"] == 0


def test_resume_proves_with_no_round_when_the_target_is_at_or_below_the_resumed_bound(monkeypatch):
    """The closed form against the bound already proved: no design lies below it."""
    out, _, root = _run(monkeypatch, budget=150)
    for budget in (0, 10**4):
        again, tree, _ = _run(monkeypatch, budget=budget, resume=out["state"], up=_up_at(4))
        assert tree.calls == [] and again["search"] == "proved"


def test_resume_keeps_the_step_count_and_the_trial_decided(monkeypatch, trial_nodes):
    law = dict(n1=10, ratio=2, f100=0.5, per=2, per100=3)
    out, tree, _ = _run(monkeypatch, law=law, budget=500, trial=True)
    assert out["state"]["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS and out["state"]["decided"]
    again, tree2, _ = _run(monkeypatch, law=law, budget=10**5, trial=True, resume=out["state"])
    assert tree2.calls and all(c["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS for c in tree2.calls)
    es = tree2.exponents
    assert all(b > a for a, b in zip(es, es[1:]))


def test_the_default_options_run_every_round_at_the_default_steps_and_return_the_state(monkeypatch):
    out, tree, _ = _run(monkeypatch, budget=150)
    assert all(c["iterations"] is None for c in tree.calls) and out["iterations"] == vtree.ITERATIONS
    st_ = out["state"]
    assert st_["hist"] == ((1.0, (10, 10)), (2.0, (20, 20)), (3.0, (40, 40)), (4.0, (80, 80)))
    assert st_["iterations"] is None and st_["decided"] == (False, False) and st_["lower"] == st_["cutoff"]


# --- solve_exact: the stage -----------------------------------------------------------------------------------------

def test_smoke_the_certificate_first_proves_the_optimum_with_no_popmusic_proof_or_mip(monkeypatch):
    """Smoke: on a 14-unit Q = 3 arm the stage proves the optimum from the start design: no POPMUSIC, no proof
    and no MIP run, and the design is the oracle's."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    mips = []
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7,
                               solve=lambda c, i, **kw: mips.append(1) or mip.solve_partition(c, i, **kw))
    assert d["first_search"] == "proved" and d["search"] == "proved" and d["status"] == "optimal"
    assert mips == [] and d["mip_solves"] == 0 and "second_search" not in d and "start_popmusic_nodes" not in d
    assert d["first_rounds"] >= 1 and d["search_start"] == "quick_design"
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)
    assert d["dual_bound"] <= d["objective_value"] * (1 + 1e-12)


def test_the_stage_is_off_by_default(monkeypatch):
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    seen, real = [], columns._certify
    monkeypatch.setattr(columns, "_certify", lambda *a, **kw: seen.append(kw) or real(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q)
    assert d["first_search"] == "off" and all("gate" not in kw for kw in seen)
    assert cover.CERTIFY_FIRST_NODE_LIMIT == 0


def _spy(monkeypatch, first=None):
    """Records every certificate call's options; ``first`` replaces the stage's result."""
    calls, real = [], columns._certify

    def cert(*a, **kw):
        out = real(*a, **kw)
        if "gate" in kw and first is not None:
            out = first(out)
        calls.append(dict(args=a, kw=kw, out=out))
        return out
    monkeypatch.setattr(columns, "_certify", cert)
    return calls


def test_a_stage_that_hands_over_goes_to_the_proof_with_no_popmusic_before_it(monkeypatch):
    """A gated stage: the proof runs from the stage's design with no POPMUSIC before it, and returns the design the
    solve with the stage off returns."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _, off = columns.solve_exact(idx, Y, Q)
    gated = lambda out: dict(out, search="gated")
    calls = _spy(monkeypatch, gated)
    pm, real_pm = [], columns.popmusic.improve
    monkeypatch.setattr(columns.popmusic, "improve", lambda *a, **kw: pm.append(1) or real_pm(*a, **kw))
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    assert d["first_search"] == "gated" and "start_popmusic_nodes" not in d and "second_search" in d and pm == []
    assert d["objective_value"] == off["objective_value"] and d["search"] == off["search"] == "proved"
    assert calls[0]["kw"]["gate"] == (min(cover.SEARCH_NODE_LIMIT, cover.VOLUME_NODE_LIMIT), None)
    assert calls[0]["kw"]["growth"] == cover.CERTIFY_GROWTH and calls[0]["kw"]["trial"] is True


def test_a_stage_that_runs_out_falls_back_and_the_certificate_resumes_its_rounds(monkeypatch):
    """The stage's budget stops it; POPMUSIC and the capped proof follow, and the certificate after them starts
    from the stage's rounds: it is handed their state and proves a bound at least as high."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=3)
    first, cert = calls
    assert first["out"]["search"] == "node_limit" and d["first_search"] == "node_limit"
    assert cert["kw"]["resume"] == first["out"]["state"] and "gate" not in cert["kw"]
    assert cert["kw"]["growth"] == cover.CERTIFY_GROWTH and cert["kw"]["trial"] is True
    assert "start_popmusic_nodes" in d and d["search"] == "proved"
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)
    assert d["dual_bound"] >= first["out"]["lower"]


def test_the_stage_counts_its_rounds_nodes_and_work(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    calls = _spy(monkeypatch)
    quick, real_quick = [], columns._search
    monkeypatch.setattr(columns, "_search", lambda *a, **kw: quick.append(real_quick(*a, **kw)) or quick[-1])
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    out = calls[0]["out"]
    assert d["first_search"] == "proved" and d["search_nodes"] == quick[0]["nodes"] + out["nodes"]
    assert d["first_nodes"] == out["nodes"] and d["first_work"] == out["work"] and d["first_rounds"] == out["rounds"]
    assert d["first_fitted"] == out["fitted"] and d["first_iterations"] == out["iterations"]
    assert d["search_work"] == out["work"] + d.get("proof_work", 0) + d.get("certify_work", 0)
    assert d["search_nodes"] >= out["nodes"] and calls[0]["args"][6] == 10**7


def test_the_stage_runs_out_its_work_limit_too(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7, certify_first_work_limit=0)
    assert calls[0]["kw"]["work_limit"] == 0 and d["first_search"] == "node_limit" and d["first_work"] == 0


def test_a_design_the_stage_found_is_the_proofs_start(monkeypatch):
    """A design found by a round its budget stopped is a candidate for the proof's start, with the quick search's:
    the quick search is made to return the seed design and the stage to hand back the optimum, and the proof
    starts from the optimum, not from the seed design above it."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    best = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows
    z = float(pool.cost[best].sum())
    seed_rows, _ = _seed_design(pool, n)
    assert float(pool.cost[seed_rows].sum()) > z * (1 + 1e-9)
    real_quick = columns._search
    monkeypatch.setattr(columns, "_search",
                        lambda *a, **kw: dict(real_quick(*a, **kw), search="node_limit", rows=seed_rows))
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    starts, real = [], columns._search_from
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: starts.append(a[6]) or real(*a, **kw))
    _spy(monkeypatch, lambda out: dict(out, search="node_limit", rows=np.asarray(best, dtype=np.int64)))
    columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7, popmusic_node_limit=0)
    assert len(starts) == 1 and float(pool.cost[np.asarray(starts[0])].sum()) == pytest.approx(z, rel=1e-12)


def _first_mip_setup(monkeypatch):
    """No quick or window design, so the proof starts from the first MIP's design, and the proof is capped."""
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)


def test_the_stage_runs_from_the_first_mips_design_when_no_search_found_one(monkeypatch):
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(13, n, Q)
    _first_mip_setup(monkeypatch)
    monkeypatch.setattr(cover, "CERTIFY_NO_DESIGN_ROUNDS", 0)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    assert d["first_search"] == "proved" and d["search_start"] == "first_mip" and d["mip_solves"] == 1
    assert "second_search" not in d
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)


def test_a_stage_from_the_first_mips_design_that_runs_out_falls_back_to_the_proof(monkeypatch):
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(13, n, Q)
    _first_mip_setup(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=1)
    assert d["first_search"] == "node_limit" and d["search_start"] == "first_mip" and "second_search" in d
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)


def test_the_noise_stop_turns_the_stage_off(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7, noise_block=4)
    assert d["first_search"] == "off" and "first_rounds" not in d


@pytest.mark.parametrize("how", [dict(backend="highspy"), dict(search_node_limit=0)], ids=["mip", "no-search"])
def test_a_named_backend_or_no_search_runs_no_stage(how):
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7, **how)
    assert d["first_search"] == "off"


def test_the_stage_logs_a_line_with_verbose_and_nothing_without(caplog, capsys):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    with caplog.at_level(logging.INFO, logger=columns.logger.name):
        columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    assert not [r for r in caplog.records if "certificate first" in r.getMessage()]
    assert capsys.readouterr() == ("", "")
    with caplog.at_level(logging.INFO, logger=columns.logger.name):
        columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("certificate first:")]
    assert len(lines) == 1 and "proved" in lines[0] and "steps a node" in lines[0]


# --- the decision round's size ---------------------------------------------------------------------------------------

def test_by_default_the_decision_is_read_at_the_first_round_past_the_first_of_ten_nodes(monkeypatch):
    """Rounds of 3, 6 and 12 nodes: the third is the first of at least ``cover.CERTIFY_TRIAL_NODES`` (10), and the
    trial reruns it. At 1,000 nodes, the size the stage was first built with, a 20-market GeoLift arm placed its
    whole proof before the decision (the root-cause analysis of the tier-1 losses, PANGEO_ROADMAP.md)."""
    assert cover.CERTIFY_TRIAL_NODES == 10
    _, tree, _ = _run(monkeypatch, law=dict(n1=3, ratio=2), budget=10**4, trial=True)
    assert [c["iterations"] for c in tree.calls[:4]] == [None, None, None, cover.CERTIFY_TRIAL_ITERATIONS]
    assert tree.exponents[2] == tree.exponents[3] == 3.0


# --- no design: the rounds before the first MIP -----------------------------------------------------------------------

def _run_nd(monkeypatch, law=None, budget=10**9, work=None, **opts):
    """The rounds with no design held: no incumbent's bound (``z_up`` None) and no rows."""
    pool, root, k, Q, _ = _fake_arm()
    tree = _Law(monkeypatch.setattr, root.bound, **(law or dict(n1=10, ratio=2)))
    out = columns._certify(pool, root, k, Q, None, np.zeros(0, dtype=np.int64), budget, work_limit=work, **opts)
    return out, tree, root


def test_with_no_design_the_first_round_that_finds_one_proves_it_optimal(monkeypatch):
    """With no incumbent no round is capped at an incumbent's cutoff: each searches every design below its own, and
    the first to find one (the fifth) holds the cheapest design below its cutoff, every other design costing at least
    the cutoff. The rounds end with it proved and its cost as the bound."""
    out, tree, root = _run_nd(monkeypatch, law=dict(n1=10, ratio=2, find=5))
    assert tree.exponents == [1.0, 2.0, 3.0, 4.0, 5.0] and out["search"] == "proved"
    pool = _fake_arm()[0]
    rows = tree.calls[-1]["out"].rows
    assert rows.size and np.array_equal(out["rows"], rows)
    assert out["lower"] == columns._down(sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0)))


def test_with_no_design_the_rounds_stop_after_max_rounds_with_the_bound_they_proved(monkeypatch):
    out, tree, root = _run_nd(monkeypatch, max_rounds=3)
    assert tree.exponents == [1.0, 2.0, 3.0] and out["search"] == "node_limit" and out["rows"].size == 0
    assert out["lower"] == columns._down(Fraction(root.bound) * _STEP ** 3) and out["unfit"] is None
    assert len(out["state"]["hist"]) == 3 and out["state"]["next"] == 4.0


def test_max_rounds_counts_the_rounds_of_a_resumed_state(monkeypatch):
    out, _, _ = _run_nd(monkeypatch, max_rounds=2)
    again, tree, _ = _run_nd(monkeypatch, max_rounds=3, resume=out["state"])
    assert tree.exponents == [3.0] and len(again["state"]["hist"]) == 3
    again, tree, _ = _run_nd(monkeypatch, max_rounds=2, resume=out["state"])
    assert tree.calls == [] and again["search"] == "node_limit" and again["rounds"] == 0


def test_a_trial_rerun_is_not_a_finished_round_for_max_rounds(monkeypatch, trial_nodes):
    """Rounds of 10 to 160 nodes; the fifth is the trial's and is run twice: five finished rounds, six trees."""
    out, tree, _ = _run_nd(monkeypatch, max_rounds=5, trial=True)
    assert len(tree.calls) == 6 and len(out["state"]["hist"]) == 5 and out["rounds"] == 6


def test_max_rounds_of_zero_runs_no_round(monkeypatch):
    out, tree, root = _run_nd(monkeypatch, max_rounds=0)
    assert tree.calls == [] and out["search"] == "node_limit" and out["lower"] == columns._down(Fraction(root.bound))


def test_with_no_design_and_a_root_bound_of_zero_no_round_runs(monkeypatch):
    """Every cutoff above a root bound of zero is zero, so with no incumbent the rounds cannot rise: none runs, and
    the caller goes on to the first MIP."""
    pool, root, k, Q, _ = _fake_arm()
    tree = _Law(monkeypatch.setattr, 1.0, n1=10, ratio=2)
    for bound in (0.0, -1.0):
        out = columns._certify(pool, replace(root, bound=bound), k, Q, None, np.zeros(0, dtype=np.int64), 10**6)
        assert tree.calls == [] and out["search"] == "node_limit" and out["rounds"] == 0


def test_with_no_design_the_gate_is_not_read(monkeypatch, trial_nodes):
    """With no incumbent there is no round at its cutoff to predict: the gate is left unread for a resumed run."""
    out, tree, _ = _run_nd(monkeypatch, gate=(10**12, None), max_rounds=6, trial=True)
    assert out["search"] == "node_limit" and len(tree.calls) == 7 and out["state"]["decided"] == (False, True)


def test_a_resumed_run_reads_the_gate_before_its_first_round(monkeypatch, trial_nodes):
    """Five rounds of 10 to 160 nodes with no design, the trial read at the fifth; then a design at e = 9. Resumed
    with the gate, the round at its cutoff is predicted at 160 * 2^4 = 2,560 nodes: within a gate of 2,561 the
    rounds hand over with no tree, and past one of 2,559 they go on at e = 6, with no second trial."""
    out, _, _ = _run_nd(monkeypatch, trial=True, max_rounds=5)
    assert out["state"]["decided"] == (False, True)
    again, tree, _ = _run(monkeypatch, up=_up_at(9), gate=(2561, None), trial=True, resume=out["state"])
    assert again["search"] == "gated" and tree.calls == [] and again["state"]["decided"] == (True, True)
    again, tree, _ = _run(monkeypatch, up=_up_at(9), gate=(2559, None), trial=True, resume=out["state"])
    assert again["search"] != "gated" and tree.exponents[0] == 6.0
    assert all(c["iterations"] is None for c in tree.calls) and again["state"]["decided"] == (True, True)


def test_a_resumed_gate_waits_for_a_round_of_the_trial_nodes(monkeypatch, trial_nodes):
    """Resumed after rounds of 10 to 80 nodes, all below the trial's 100: the gate is read after the next round."""
    out, _, _ = _run_nd(monkeypatch, max_rounds=4)
    again, tree, _ = _run(monkeypatch, up=_up_at(9), gate=(10**12, None), resume=out["state"])
    assert again["search"] == "gated" and tree.exponents == [5.0]


def test_a_resumed_run_with_no_round_before_the_last_waits_for_one(monkeypatch):
    """One finished round is no growth to predict from: the gate waits for the second."""
    out, _, _ = _run_nd(monkeypatch, law=dict(n1=200, ratio=2), max_rounds=1)
    again, tree, _ = _run(monkeypatch, law=dict(n1=200, ratio=2), up=_up_at(9), gate=(10**12, None),
                          resume=out["state"])
    assert again["search"] == "gated" and tree.exponents == [2.0]


def _proof_spy(monkeypatch):
    """Records each proof's node and work limits."""
    seen, real = [], columns._search_from
    monkeypatch.setattr(columns, "_search_from",
                        lambda *a, **kw: seen.append((a[4], kw.get("work_limit"))) or real(*a, **kw))
    return seen


@pytest.mark.parametrize("budgets, spent, expected", [
    # the stage's budget is the larger: the proof gets what the stage left of it, at most its own
    ((100, 1000, 100, 3000), (10, 2500), (90, 500)),
    ((100, 1000, 100, 3000), (10, 500), (90, 1000)),
    # the proof's budget is the larger: the stage's spend comes off it
    ((100, 1000, 40, 500), (40, 500), (60, 500)),
    ((100, 1000, 300, 3000), (250, 0), (50, 1000)),
    # a stage that spent the larger budget, or more, leaves the proof nothing
    ((100, 1000, 100, 3000), (100, 3000), (0, 0)),
    ((100, 1000, 100, 3000), (150, 4000), (0, 0)),
    # no limit is unbounded: the proof keeps its own work budget after a stage with none, and has none with none
    ((100, 1000, 100, None), (10, 10**12), (90, 1000)),
    ((100, None, 100, 3000), (10, 2500), (90, None)),
])
def test_the_stage_and_the_proof_share_the_larger_of_their_budgets(budgets, spent, expected):
    assert columns._proof_budgets(*budgets, *spent) == expected


_LIMIT = st.one_of(st.none(), st.integers(0, 10**6))


@settings(max_examples=500, deadline=None)
@given(node_limit=st.integers(0, 10**6), work_limit=_LIMIT, first_node_limit=st.integers(0, 10**6),
       first_work_limit=_LIMIT, first_nodes=st.integers(0, 2 * 10**6), first_work=st.integers(0, 2 * 10**6))
def test_property_the_proofs_budget_is_the_most_the_shared_budget_and_its_own_allow(
        node_limit, work_limit, first_node_limit, first_work_limit, first_nodes, first_work):
    """Over every budget, None included: the proof gets at most its own budget, the two stages together spend at
    most the larger of their budgets (unbounded when either is None), and the proof gets all of what those two
    bounds allow."""
    nodes, work = columns._proof_budgets(node_limit, work_limit, first_node_limit, first_work_limit, first_nodes,
                                         first_work)
    for got, own, other, spent in ((nodes, node_limit, first_node_limit, first_nodes),
                                   (work, work_limit, first_work_limit, first_work)):
        if own is None:
            assert got is None
            continue
        assert isinstance(got, int) and 0 <= got <= own
        if other is None:
            assert got == own                               # an unbounded stage leaves the proof its own budget
            continue
        shared = max(own, other)
        assert spent + got <= shared or got == 0
        assert got == own or spent + got == shared or (got == 0 and spent >= shared)


def test_after_a_stage_that_ran_out_the_proof_has_what_the_stage_left_of_the_larger_budget(monkeypatch):
    """The stage and the proof search the same designs: when the stage runs out, the two share the larger of their
    budgets, and the proof is given what the stage left of it, at most its own."""
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    seen = _proof_spy(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=3, search_work_limit=10**9)
    assert d["first_search"] == "node_limit" and d["first_nodes"] > 0 and d["first_work"] > 0
    spent = d["first_work"]
    # no stage work limit: the shared budget is unbounded and the proof keeps its own
    assert seen[0] == (min(cover.SEARCH_NODE_LIMIT, cover.VOLUME_NODE_LIMIT) - d["first_nodes"], 10**9)
    for first_work in (spent + 7, 10**9 + spent // 2, 10**12):
        seen.clear()
        _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=3, search_work_limit=10**9,
                                   certify_first_work_limit=first_work)
        assert d["first_search"] == "node_limit" and d["first_work"] == spent
        nodes = min(cover.SEARCH_NODE_LIMIT, cover.VOLUME_NODE_LIMIT) - d["first_nodes"]
        assert seen[0] == (nodes, min(10**9, max(10**9, first_work) - spent))
    # the middle case is the one the two simpler rules get wrong: neither the whole budget nor the proof's less the
    # stage's spend
    assert 10**9 - spent < seen[0][1] < 10**9 or first_work == 10**12
    seen.clear()
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=3, search_work_limit=10**9,
                               certify_first_work_limit=10**9 + spent // 2)
    assert 10**9 - spent < seen[0][1] < 10**9
    seen.clear()
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=3)
    assert seen[0] == (min(cover.SEARCH_NODE_LIMIT, cover.VOLUME_NODE_LIMIT) - d["first_nodes"], None)


def test_a_stage_that_spent_the_larger_budget_leaves_the_proof_none(monkeypatch):
    """The stage spends its 3 nodes, the larger node budget, so the proof (capped at 2) gets none; with no stage work
    limit the proof keeps its own work budget."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(2, n, Q)
    seen = _proof_spy(monkeypatch)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 2)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=3, search_work_limit=1)
    assert d["first_search"] == "node_limit" and d["first_nodes"] == 3 and seen[0] == (0, 1)
    assert d["dual_bound"] <= _optimum(pool, root, k, Q) * (1 + 1e-9)


@pytest.mark.parametrize("how", ["gated", "off"])
def test_a_gated_or_absent_stage_leaves_the_proof_its_whole_budget(monkeypatch, how):
    n, Q = 14, 3
    Y, idx, *_ = _arm(2, n, Q)
    seen = _proof_spy(monkeypatch)
    _spy(monkeypatch, lambda out: dict(out, search="gated"))
    _, d = columns.solve_exact(idx, Y, Q, search_work_limit=10**9,
                               certify_first_node_limit=10**7 if how == "gated" else 0)
    assert d["first_search"] == how and seen[0] == (cover.SEARCH_NODE_LIMIT, 10**9)


def test_with_no_design_the_stage_proves_the_optimum_before_the_first_mip(monkeypatch):
    """No search holds a design: the stage's rounds run with none, before the first MIP, and here the rounds reach
    the optimum: it is returned with no MIP."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(13, n, Q)
    _first_mip_setup(monkeypatch)
    monkeypatch.setattr(cover, "CERTIFY_NO_DESIGN_ROUNDS", 10**3)
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    assert d["first_search"] == "proved" and d["mip_solves"] == 0 and d["search_start"] == "certificate_first"
    assert len(calls) == 1 and calls[0]["args"][4] is None and calls[0]["kw"]["gate"] is None
    assert calls[0]["kw"]["max_rounds"] == 10**3 and d["status"] == "optimal"
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)


def test_with_no_design_rounds_that_do_not_prove_go_to_the_first_mip_and_resume_from_its_design(monkeypatch):
    """One round with no design, then the first MIP; the stage resumes from the MIP's design with what the round
    left of its budgets, the gate read before its next round, and its counts are the two runs' sums."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(13, n, Q)
    _first_mip_setup(monkeypatch)
    monkeypatch.setattr(cover, "CERTIFY_NO_DESIGN_ROUNDS", 1)
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7, certify_first_work_limit=10**9)
    nd, after = calls[0], calls[1]
    assert nd["args"][4] is None and nd["kw"]["gate"] is None and nd["kw"]["max_rounds"] == 1
    assert nd["out"]["search"] == "node_limit" and len(nd["out"]["state"]["hist"]) == 1
    assert after["kw"]["resume"] == nd["out"]["state"] and after["kw"]["gate"] is not None
    assert after["args"][4] is not None and after["kw"]["max_rounds"] is None
    assert after["args"][6] == 10**7 - nd["out"]["nodes"] and after["kw"]["work_limit"] == 10**9 - nd["out"]["work"]
    assert d["mip_solves"] >= 1 and d["first_nodes"] == nd["out"]["nodes"] + after["out"]["nodes"]
    assert d["first_rounds"] == nd["out"]["rounds"] + after["out"]["rounds"]
    assert d["first_work"] == nd["out"]["work"] + after["out"]["work"]
    assert d["first_fitted"] == nd["out"]["fitted"] + after["out"]["fitted"]
    assert d["objective_value"] == pytest.approx(_optimum(pool, root, k, Q), rel=1e-9)


def test_by_default_three_rounds_run_with_no_design_before_the_first_mip(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(13, n, Q)
    _first_mip_setup(monkeypatch)
    calls = _spy(monkeypatch)
    columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    assert cover.CERTIFY_NO_DESIGN_ROUNDS == 3
    assert calls[0]["args"][4] is None and calls[0]["kw"]["max_rounds"] == 3


def test_with_no_design_rounds_at_zero_the_stage_waits_for_the_first_mips_design(monkeypatch):
    n, Q = 14, 3
    Y, idx, *_ = _arm(13, n, Q)
    _first_mip_setup(monkeypatch)
    monkeypatch.setattr(cover, "CERTIFY_NO_DESIGN_ROUNDS", 0)
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    assert calls and all(c["args"][4] is not None for c in calls) and d["mip_solves"] >= 1
    assert calls[0]["kw"].get("resume") is None


def test_a_design_the_no_design_rounds_found_is_the_stages_start(monkeypatch):
    """A round the budget stopped can hold a design: the stage then goes on from it, as from the MIP's, and the
    solve needs no MIP to start."""
    n, Q = 14, 3
    Y, idx, pool, k, root = _arm(13, n, Q)
    _first_mip_setup(monkeypatch)
    best = np.asarray(cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**9).rows, dtype=np.int64)
    calls, real = [], columns._certify

    def cert(*a, **kw):
        out = real(*a, **kw)
        if a[4] is None:
            out = dict(out, search="node_limit", rows=best)
        calls.append(dict(args=a, kw=kw, out=out))
        return out
    monkeypatch.setattr(columns, "_certify", cert)
    _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=10**7)
    assert calls[0]["args"][4] is None and calls[1]["args"][4] is not None
    assert np.array_equal(np.asarray(calls[1]["args"][5]), best) and calls[1]["kw"]["resume"] is not None
    assert d["objective_value"] == pytest.approx(float(pool.cost[best].sum()), rel=1e-12)
    assert d["search"] == "proved" and d["search_start"] == "certificate_first" and d["mip_solves"] == 0


# --- failures -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1, 2.5, True, "10"])
def test_an_invalid_first_node_limit_is_refused_by_name(bad):
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    with pytest.raises(MlsynthConfigError, match="certify_first_node_limit"):
        columns.solve_exact(idx, Y, Q, certify_first_node_limit=bad)


@pytest.mark.parametrize("bad", [-1, 2.5, True, "10"])
def test_an_invalid_first_work_limit_is_refused_by_name(bad):
    n, Q = 12, 2
    Y, idx, *_ = _arm(3, n, Q)
    with pytest.raises(MlsynthConfigError, match="certify_first_work_limit"):
        columns.solve_exact(idx, Y, Q, certify_first_work_limit=bad)


# --- the estimator's config ------------------------------------------------------------------------------------------

def _df(n=8, T=24, seed=0):
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
    return make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T, seed=seed)


_BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time")


def test_the_config_defaults_are_the_design_budgets_and_a_negative_is_refused():
    from mlsynth.utils.pangeo_helpers import config as pconfig
    cfg = pconfig.PANGEOConfig(df=_df(), **_BASE)
    assert cfg.certify_first_node_limit == pconfig.DESIGN_CERTIFY_FIRST_NODE_LIMIT > 0
    assert cfg.certify_first_work_limit == pconfig.DESIGN_CERTIFY_FIRST_WORK_LIMIT > 0
    assert pconfig.PANGEOConfig(df=_df(), **_BASE, certify_first_work_limit=None).certify_first_work_limit is None
    for name in ("certify_first_node_limit", "certify_first_work_limit"):
        for bad in (-1, 2.5, True, "10"):
            with pytest.raises(Exception, match=name):
                pconfig.PANGEOConfig(df=_df(), **_BASE, **{name: bad})


def test_the_estimator_passes_the_stages_budgets_to_the_exact_path(monkeypatch):
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers import config as pconfig, pipeline
    seen, real = [], columns.solve_exact
    names = ("certify_first_node_limit", "certify_first_work_limit")

    def spy(*a, **kw):
        seen.append(tuple(kw.get(name) for name in names))
        return real(*a, **kw)
    monkeypatch.setattr(pipeline, "solve_exact", spy)
    PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2)).fit()
    PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2, certify_first_node_limit=0,
                certify_first_work_limit=None)).fit()
    assert seen[0] == (pconfig.DESIGN_CERTIFY_FIRST_NODE_LIMIT, pconfig.DESIGN_CERTIFY_FIRST_WORK_LIMIT)
    assert seen[-1] == (0, None)


_REPORT = dict(backend="search", status="optimal", presolve_retry=False, mip_rel_gap_requested=0.0,
               mip_abs_gap_requested=0.0, gap_enforced=True, objective_value=1.0, solve_seconds=0.0)


@settings(max_examples=30, deadline=None)
@given(value=st.sampled_from([None, "off", "proved", "gated", "node_limit"]))
def test_property_the_solve_report_carries_the_stages_outcome(value):
    """The report carries what the exact path reported for the stage, and None when its diagnostics have none."""
    from mlsynth.utils.pangeo_helpers.structures import MipSolveReport
    d = dict(_REPORT) if value is None else dict(_REPORT, first_search=value)
    assert MipSolveReport.from_diagnostics(d).first_search == value


def test_smoke_the_estimators_report_says_what_the_stage_did():
    """On by default in the estimator's config, the stage reports its outcome on ``mip_reports``; off, it reports
    ``"off"``."""
    from mlsynth import PANGEO
    on = PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2)).fit().mip_reports["A"]
    off = PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2, certify_first_node_limit=0)).fit().mip_reports["A"]
    assert on.first_search in ("proved", "gated", "node_limit") and off.first_search == "off"
    assert on.objective_value == pytest.approx(off.objective_value, rel=1e-9)


# --- properties -------------------------------------------------------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.integers(2, 3), first=st.integers(1, 3000),
       vlimit=st.sampled_from([1, 50, 10**6]), budget=st.sampled_from([0, 40, 10**6]),
       trial=st.sampled_from([1, 50, 1000]))
def test_property_with_the_stage_on_the_design_and_its_bound_bracket_the_optimum(seed, n, Q, first, vlimit, budget,
                                                                                trial):
    Y, idx, pool, k, root = _arm(seed, n, Q)
    z = _optimum(pool, root, k, Q)
    saved = cover.VOLUME_NODE_LIMIT, cover.CERTIFY_TRIAL_NODES
    cover.VOLUME_NODE_LIMIT, cover.CERTIFY_TRIAL_NODES = vlimit, trial
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=first, certify_node_limit=budget)
    finally:
        cover.VOLUME_NODE_LIMIT, cover.CERTIFY_TRIAL_NODES = saved
    assert d["dual_bound"] <= z * (1 + 1e-9) + 1e-12
    assert d["objective_value"] >= z * (1 - 1e-9) - 1e-12
    if d["status"] == "optimal":
        assert d["objective_value"] == pytest.approx(z, rel=1e-9, abs=1e-12)
    assert d["first_search"] in ("proved", "gated", "node_limit") or d["search_start"] == "staged"


@settings(max_examples=300, deadline=None)
@given(n1=st.integers(1, 50), ratio=st.sampled_from([1, 1.5, 2, 3, 8]), budget=st.integers(0, 10**5),
       work=st.one_of(st.none(), st.integers(0, 10**6)), growth=st.sampled_from([None, 4.0, 16.0]),
       trial=st.booleans(), f100=st.sampled_from([0.3, 0.7, 1.0, 1.4]), per=st.integers(1, 4),
       per100=st.integers(1, 6), tn=st.integers(1, 500))
def test_property_on_a_scripted_tree_the_rounds_keep_the_budgets_rise_and_choose_the_setting_by_visits(
        n1, ratio, budget, work, growth, trial, f100, per, per100, tn):
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_TRIAL_NODES", tn)
        out, tree, root = _run(mp, law=dict(n1=n1, ratio=ratio, f100=f100, per=per, per100=per100),
                               budget=budget, work=work, growth=growth, trial=trial)
    finally:
        mp.undo()
    assert out["nodes"] == sum(c["out"].nodes for c in tree.calls) <= budget
    assert work is None or out["work"] <= work
    es = tree.exponents
    repeats = [i for i in range(1, len(es)) if es[i] == es[i - 1]]
    assert all(es[i] >= es[i - 1] for i in range(1, len(es)))
    assert len(repeats) <= (1 if trial else 0)
    for i in repeats:
        assert i >= 2                            # the decision needs a round before the one it is read at
        first, again = tree.calls[i - 1], tree.calls[i]
        assert first["iterations"] is None and again["iterations"] == cover.CERTIFY_TRIAL_ITERATIONS
        assert first["out"].nodes >= tn and first["out"].status == "proved"
        switched = again["out"].status == "proved" and again["out"].work < first["out"].work
        assert all(c["iterations"] == (cover.CERTIFY_TRIAL_ITERATIONS if switched else None)
                   for c in tree.calls[i + 1:])
    if not repeats:
        assert all(c["iterations"] is None for c in tree.calls)
    proved = [c["best_up"] for c in tree.calls if c["out"].status == "proved"]
    if proved:                                   # the highest cutoff proved, rounded down: at or just below its bound
        assert out["lower"] in (max(proved), float(np.nextafter(max(proved), -np.inf)))
    else:
        assert out["lower"] == columns._down(Fraction(root.bound))


@settings(max_examples=200, deadline=None)
@given(m=st.integers(0, 6), ratio=st.integers(2, 4), eT=st.integers(4, 12), scale=st.floats(0.05, 20.0))
def test_property_the_gate_hands_over_exactly_when_the_round_at_the_incumbent_is_predicted_to_fit(
        m, ratio, eT, scale):
    """On a tree whose count multiplies by a whole ratio a step from a power of two, the prediction from two whole
    steps is the tree's own count at the incumbent's cutoff, n1 ratio^(eT - 1); the gate hands over when that is
    within its budget and not when it is past it."""
    n1 = 2 ** m
    tn = n1 * ratio ** 2                      # the decision is at the third round, below the incumbent
    pred = n1 * ratio ** (eT - 1)
    limit = int(pred * scale)
    assume(abs(limit - pred) > 1e-6 * pred)
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_TRIAL_NODES", tn)
        out, tree, _ = _run(mp, law=dict(n1=n1, ratio=ratio), up=_up_at(eT), gate=(limit, None),
                            budget=10 * pred + 10**3)
    finally:
        mp.undo()
    assert (out["search"] == "gated") == (limit >= pred)
    if out["search"] == "gated":
        assert len(tree.calls) == 3


@settings(max_examples=300, deadline=None)
@given(n1=st.integers(1, 50), ratio=st.sampled_from([1, 1.5, 2, 3, 8]), budget=st.integers(0, 10**5),
       work=st.one_of(st.none(), st.integers(0, 10**6)), growth=st.sampled_from([None, 16.0]), trial=st.booleans(),
       rounds=st.integers(0, 8), find=st.one_of(st.none(), st.integers(1, 30)), tn=st.integers(1, 500))
def test_property_with_no_design_the_rounds_keep_their_caps_and_a_design_found_ends_them_proved(
        n1, ratio, budget, work, growth, trial, rounds, find, tn):
    """With no incumbent, over the scripted trees: the rounds keep both budgets and the round cap, are never gated
    (there is no round at an incumbent's cutoff to predict), rise, and end proved exactly when a round finished with
    a design, that design returned."""
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(cover, "CERTIFY_TRIAL_NODES", tn)
        out, tree, root = _run_nd(mp, law=dict(n1=n1, ratio=ratio, find=find), budget=budget, work=work,
                                  growth=growth, trial=trial, max_rounds=rounds, gate=(10**12, None))
    finally:
        mp.undo()
    assert out["nodes"] == sum(c["out"].nodes for c in tree.calls) <= budget
    assert work is None or out["work"] <= work
    assert len(out["state"]["hist"]) <= rounds and out["state"]["decided"][0] is False
    es = tree.exponents
    assert all(es[i] >= es[i - 1] for i in range(1, len(es)))
    found = [c for c in tree.calls if c["out"].rows.size and c["out"].status == "proved"]
    if out["search"] == "proved":
        assert found and tree.calls[-1] is found[0] and np.array_equal(out["rows"], found[0]["out"].rows)
        assert out["lower"] <= float(_fake_arm()[0].cost_up[out["rows"]].sum()) * (1 + 1e-12)
    else:
        assert out["search"] == "node_limit" and not found


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.integers(2, 3), first=st.integers(1, 3000),
       rounds=st.integers(0, 4), budget=st.sampled_from([0, 40, 10**6]))
def test_property_with_no_design_before_the_first_mip_the_design_and_its_bound_bracket_the_optimum(
        seed, n, Q, first, rounds, budget):
    Y, idx, pool, k, root = _arm(seed, n, Q)
    z = _optimum(pool, root, k, Q)
    mp = pytest.MonkeyPatch()
    try:
        _first_mip_setup(mp)
        mp.setattr(cover, "CERTIFY_NO_DESIGN_ROUNDS", rounds)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, d = columns.solve_exact(idx, Y, Q, certify_first_node_limit=first, certify_node_limit=budget)
    finally:
        mp.undo()
    assert d["dual_bound"] <= z * (1 + 1e-9) + 1e-12
    assert d["objective_value"] >= z * (1 - 1e-9) - 1e-12
    if d["status"] == "optimal":
        assert d["objective_value"] == pytest.approx(z, rel=1e-9, abs=1e-12)
    if d["mip_solves"] == 0:
        assert d["search_start"] == "certificate_first" and rounds > 0
    assert d["first_nodes"] <= first


@pytest.mark.parametrize("module", [columns, cover, vtree])
def test_failure_the_solver_modules_compile_without_an_invalid_escape(module):
    """A docstring's LaTeX (``\\max``, ``\\ln``, ``\\,``) in a string that is not raw is an invalid escape, a
    SyntaxWarning on Python 3.12 and later and an error to come; the branch's first build shipped two, in
    :func:`.columns._next_exponent` and :func:`.columns._gate_fits`. Compiled with warnings as errors, each module
    compiles."""
    import warnings
    with open(module.__file__, encoding="utf-8") as fh:
        src = fh.read()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile(src, module.__file__, "exec")
