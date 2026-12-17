"""PANGEO's certify rounds when the root bound is at or below zero (issue 1357).

The rounds (:func:`columns._certify`) search below the cutoffs ``L (1 + s)^i``, L the root bound. When L <= 0 each of
those cutoffs is at or below L, so no round below the incumbent's target can prove more than L, and with L < 0 the
cutoffs fall away from the target. A round below a cutoff under every design places no nodes, so the node budget,
the rounds' other exit, is never spent and the rounds did not end. A rigorous bound at or below zero is a valid
input: it is the exact answer when the optimum is zero (duplicate markets), and its sign is noise once the optimum
lies below what the root LP resolves next to the other groups' costs.

The ladder: rung 0 and 1 run the public estimator and :func:`columns.solve_exact` on eight markets with two distinct
paths; rung 2 runs the rounds with a scripted tree that places no nodes; rung 3 is a property over every sign and
size of L; rung 4 the edges (zero, one ulp below zero, the closed form T <= L). Each run counts the trees it starts
and fails once the count passes what the budget allows, naming the invariant, so a regression fails in seconds and
does not hang the suite.
"""
from __future__ import annotations

import dataclasses
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import columns, cover, vtree

STEP = 1 + Fraction(cover.CERTIFY_STEP)
_REAL_TREE = vtree.search            # the guard wraps this one, so examples of a property never nest wrappers


class RoundsDidNotEnd(AssertionError):
    pass


def _guard(set_attr, limit):
    """Count the trees started through ``vtree.search``; fail once more than ``limit`` start."""
    calls = []

    def tree(pool, root, keep, k, best_up, node_limit, **kw):
        if len(calls) >= limit:
            raise RoundsDidNotEnd(f"the certify rounds did not end: more than {limit} trees, the last cutoffs "
                                  f"{[c['best_up'] for c in calls[-3:]]} with the root bound {root.bound!r}")
        out = _REAL_TREE(pool, root, keep, k, best_up, node_limit, **kw)
        calls.append(dict(best_up=float(best_up), nodes=int(out.nodes), status=out.status))
        return out
    set_attr(vtree, "search", tree)
    return calls


def _scripted(set_attr, limit, outcome=("proved", 0)):
    """A tree that finds no design, ends with ``outcome`` (status, nodes) and records each cutoff and node limit;
    it fails once more than ``limit`` trees start."""
    calls = []

    def tree(pool, root, keep, k, best_up, node_limit, **kw):
        if len(calls) >= limit:
            raise RoundsDidNotEnd(f"the certify rounds did not end: more than {limit} trees, the last cutoffs "
                                  f"{[c['best_up'] for c in calls[-3:]]} with the root bound {root.bound!r}")
        status, nodes = outcome
        calls.append(dict(best_up=float(best_up), limit=int(node_limit), keep=np.asarray(keep)))
        return cover.CoverSearch(status, np.zeros(0, np.int64), float(best_up), 1e300, int(nodes), stage="volume",
                                 work=0)
    set_attr(vtree, "search", tree)
    return calls


def _twin_paths(noise=0.0, level=0.0):
    """Eight markets on two distinct random-walk paths, four markets each: the optimum is zero (pair twins)."""
    rng = np.random.default_rng(0)
    paths = level + rng.normal(size=(2, 12)).cumsum(axis=1)
    return paths[[0, 0, 0, 0, 1, 1, 1, 1]] + noise * rng.normal(size=(8, 12))


def _arm(Y, Q):
    n = Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y, Q)
    k = columns.min_groups(n, Q, 1)
    return pool, k, columns.root_lp(pool, k)


def _least_upper(pool, n, k):
    """The least rigorous upper bound on a design's cost, over every exact cover by pool groups with at least k
    groups (exact rationals)."""
    first = {}
    for j in range(len(pool)):
        m = pool.members[j][pool.members[j] >= 0]
        first.setdefault(int(m.min()), []).append((sum(1 << int(i) for i in m), j))
    cup = [Fraction(float(x)) for x in pool.cost_up]
    best, full = [None], (1 << n) - 1

    def walk(used, g, up):
        if used == full:
            if g >= k and (best[0] is None or up < best[0]):
                best[0] = up
            return
        low = (~used & (used + 1)).bit_length() - 1
        for mask, j in first.get(low, []):
            if not used & mask:
                walk(used | mask, g + 1, up + cup[j])
    walk(0, 0, Fraction(0))
    return best[0]


def _whole_steps(L, T):
    """The rounds of whole steps from L > 0 to the target T: the least i with L (1 + s)^i >= T."""
    i, U = 1, L * STEP
    while U < T:
        i, U = i + 1, U * STEP
    return i


# --- rung 0: smoke, the public estimator -----------------------------------------------------------------------------

def test_smoke_the_estimator_returns_with_a_capped_proof_on_twin_markets(monkeypatch):
    """PANGEO with the proof capped (``search_node_limit``) on eight markets with two distinct sales paths: the
    root bound rounds to -1e-323 and the certify rounds ran without end on the default budget."""
    Y = _twin_paths(level=100.0)
    df = pd.DataFrame([dict(unit=f"A{i}", time=t, sales=float(Y[i, t]), arm="A") for i in range(8) for t in range(12)])
    calls = _guard(monkeypatch.setattr, 200)
    res = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                  "max_supergeo_size": 2, "display_graphs": False, "search_node_limit": 12}).fit()
    covered = sorted(u for p in res.arm_designs["A"].pairs for u in p.treatment + p.control)
    assert covered == sorted(f"A{i}" for i in range(8))
    assert len(calls) <= 3


# --- rung 1: the result of the exact solve ---------------------------------------------------------------------------

@pytest.mark.parametrize("budget", [3000, 10_000, None])
def test_solve_exact_on_twin_markets_ends_with_one_round(monkeypatch, budget):
    """The capped proof leaves an incumbent of upper bound about 7e-29 over a root bound of -1e-323. With 3,000
    nodes the rounds ended only because 19 rounds at the cutoff -1e-323 spent the budget proving nothing; with
    10,000 or the default they ran without end. Now one round runs, below the incumbent's cutoff, and proves the
    design."""
    Y = _twin_paths()
    pool, k, root = _arm(Y, 2)
    assert root.bound <= 0.0
    calls = _guard(monkeypatch.setattr, 50)
    opts = {} if budget is None else dict(certify_node_limit=budget)
    chosen, d = columns.solve_exact(np.arange(8), Y, 2, search_node_limit=12, **opts)
    assert d["certify_rounds"] == 1
    assert d["status"] == "optimal"
    opt = _least_upper(pool, 8, k)
    assert Fraction(float(d["dual_bound"])) <= opt
    assert sorted(m for c in chosen for m in c["members"]) == list(range(8))


# --- rung 2: the rounds, with a tree that places no nodes ------------------------------------------------------------

@pytest.mark.parametrize("L", [-8.135e-318, -1e-323, -5e-324, -0.0, 0.0, -1.0])
def test_a_root_bound_at_or_below_zero_runs_the_last_round_alone(monkeypatch, L):
    """Every cutoff L (1 + s)^e of the schedule is at or below L when L <= 0, so the last round is the only one that
    can prove a bound above L: it runs alone, below the incumbent's upper bound, with the whole budget."""
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    rootL = dataclasses.replace(root, bound=L)
    rows, z_up = np.zeros(0, np.int64), Fraction(1, 7)
    calls = _scripted(monkeypatch.setattr, 5)
    out = columns._certify(pool, rootL, k, 2, z_up, rows, 3000)
    assert [c["best_up"] for c in calls] == [columns._up(z_up)]
    assert calls[0]["limit"] == 3000
    assert np.array_equal(calls[0]["keep"], np.flatnonzero(root.reduced_costs <= columns._up(z_up - Fraction(L))))
    assert out["search"] == "proved" and out["rounds"] == 1 and out["fitted"] == 0


def test_a_last_round_stopped_by_its_budget_proves_the_root_bound(monkeypatch):
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    rootL = dataclasses.replace(root, bound=-1e-323)
    calls = _scripted(monkeypatch.setattr, 5, outcome=("node_limit", 3000))
    out = columns._certify(pool, rootL, k, 2, Fraction(1, 7), np.zeros(0, np.int64), 3000)
    assert len(calls) == 1
    assert out["search"] == "node_limit" and out["lower"] == -1e-323 and out["rounds"] == 1


# --- rung 3: properties over the sign and size of the root bound -------------------------------------------------

_BOUNDS = st.one_of(
    st.sampled_from([-0.0, 0.0, -5e-324, -1e-323, 5e-324, 1e-323, -8.135e-318]),
    st.floats(-1e3, -1e-320, allow_nan=False),
    st.floats(1e-300, 1e3, allow_nan=False),
)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(L=_BOUNDS, ratio=st.floats(1.0001, 40.0), nodes=st.sampled_from([0, 1, 7]), budget=st.integers(1, 10**7))
def test_property_every_round_searches_above_the_bound_proved_and_the_rounds_end(monkeypatch, L, ratio, nodes,
                                                                                 budget):
    """For any root bound L, an incumbent above it and a tree that finds no design: every round searches below a
    cutoff above L (a round at or below L proves nothing L does not), the cutoffs never fall, and the rounds end,
    after one round when L <= 0 and after the whole steps to the target when L > 0, whatever the rounds cost.

    The cutoffs rise only weakly: below about 6e-322 a step of 1% is under the spacing of the doubles, so two
    whole steps from a positive subnormal L can hand the tree the same double."""
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    rootL = dataclasses.replace(root, bound=L)
    z_up = Fraction(L) * Fraction(ratio) if L > 0 else Fraction(ratio)
    expected = 1 if L <= 0 else _whole_steps(Fraction(L), z_up)
    if L > 0 and expected * max(nodes, 1) > budget:
        budget = expected * max(nodes, 1)                   # a budget that lasts to the target: the count is exact
    calls = _scripted(monkeypatch.setattr, expected + 1, outcome=("proved", nodes))
    out = columns._certify(pool, rootL, k, 2, z_up, np.zeros(0, np.int64), budget)
    prev = -math.inf
    for c in calls:
        assert Fraction(c["best_up"]) > Fraction(L), (c["best_up"], L)
        assert c["best_up"] >= prev, (c["best_up"], prev)
        prev = c["best_up"]
    assert len(calls) == expected
    assert out["search"] == "proved" and Fraction(out["lower"]) <= z_up


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 10**6), distinct=st.integers(1, 3), noise=st.sampled_from([0.0, 1e-13, 1e-11, 1e-3]),
       cap=st.integers(1, 30), budget=st.sampled_from([5, 300, 10_000, None]))
def test_property_the_exact_solve_on_near_twin_markets_ends_with_a_valid_bound(monkeypatch, seed, distinct, noise,
                                                                               cap, budget):
    """Eight markets on one to three distinct paths, with noise from none to 1e-3: the root bound's sign varies.
    The solve ends, returns an exact cover, and its dual bound is at most the optimum; with a root bound at or
    below zero the certify rounds are one round at most. With a positive root bound the whole steps to the
    incumbent run (135 on the twin panel at noise 1e-3), so the guard allows 2,000 trees."""
    rng = np.random.default_rng(seed)
    paths = rng.normal(size=(distinct, 10)).cumsum(axis=1)
    Y = paths[rng.integers(0, distinct, 8)] + noise * rng.normal(size=(8, 10))
    pool, k, root = _arm(Y, 2)
    _guard(monkeypatch.setattr, 2000)
    opts = {} if budget is None else dict(certify_node_limit=budget)
    chosen, d = columns.solve_exact(np.arange(8), Y, 2, search_node_limit=cap, **opts)
    assert sorted(m for c in chosen for m in c["members"]) == list(range(8))
    if d.get("dual_bound") is not None:
        assert Fraction(float(d["dual_bound"])) <= _least_upper(pool, 8, k)
    if root.bound <= 0.0:
        assert d.get("certify_rounds", 0) <= 1


# --- rung 4: edges --------------------------------------------------------------------------------------------------

def test_a_target_at_or_below_a_nonpositive_root_bound_is_proved_with_no_round(monkeypatch):
    """The closed form T <= L still decides first: an incumbent of upper bound zero over a root bound of zero."""
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    calls = _scripted(monkeypatch.setattr, 1)
    out = columns._certify(pool, dataclasses.replace(root, bound=0.0), k, 2, Fraction(0), np.zeros(0, np.int64), 100)
    assert calls == [] and out["search"] == "proved" and out["rounds"] == 0


def test_a_budget_of_zero_runs_no_round_whatever_the_sign_of_the_root_bound(monkeypatch):
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    calls = _scripted(monkeypatch.setattr, 1)
    out = columns._certify(pool, dataclasses.replace(root, bound=-1e-323), k, 2, Fraction(1, 7),
                           np.zeros(0, np.int64), 0)
    assert calls == [] and out["search"] == "node_limit" and out["lower"] == -1e-323


# --- rung 5: the closed form under the certificate first's options -------------------------------------------------
# The certificate first (columns.solve_exact, ``certify_first_node_limit``) runs the same rounds with the schedule
# options growth, trial, gate, resume and max_rounds. With L <= 0 every cutoff of that schedule is at or below L too,
# and the gate and the trial read rounds that never finish below the target, so the closed form decides there as well.

_OPTIONS = [dict(growth=16.0), dict(trial=True), dict(gate=(10**6, None)), dict(max_rounds=3),
            dict(growth=16.0, trial=True, gate=(10**6, 10**9))]


@pytest.mark.parametrize("opts", _OPTIONS, ids=["growth", "trial", "gate", "max_rounds", "all"])
@pytest.mark.parametrize("L", [-1e-323, -0.0, 0.0, -1.0])
def test_under_the_stages_options_a_nonpositive_root_bound_runs_the_last_round_alone(monkeypatch, L, opts):
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    z_up = Fraction(1, 7)
    calls = _scripted(monkeypatch.setattr, 5)
    out = columns._certify(pool, dataclasses.replace(root, bound=L), k, 2, z_up, np.zeros(0, np.int64), 3000, **opts)
    assert [(c["best_up"], c["limit"]) for c in calls] == [(columns._up(z_up), 3000)]
    assert out["search"] == "proved" and out["rounds"] == 1 and out["fitted"] == 0


@pytest.mark.parametrize("L", [-1e-323, 0.0, -1.0])
def test_a_run_resumed_from_rounds_with_no_design_runs_the_last_round_alone(monkeypatch, L):
    """The stage's first call holds no design (``z_up`` None, ``max_rounds``): with L <= 0 no cutoff rises and no
    round runs. Resumed with the first MIP's design, the last round runs alone."""
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    rootL = dataclasses.replace(root, bound=L)
    calls = _scripted(monkeypatch.setattr, 5)
    nd = columns._certify(pool, rootL, k, 2, None, np.zeros(0, np.int64), 3000, growth=16.0, trial=True,
                          max_rounds=3)
    assert calls == [] and nd["rounds"] == 0 and nd["search"] == "node_limit"
    out = columns._certify(pool, rootL, k, 2, Fraction(1, 7), np.zeros(0, np.int64), 3000, growth=16.0, trial=True,
                           gate=(10**6, None), resume=nd["state"])
    assert [c["best_up"] for c in calls] == [columns._up(Fraction(1, 7))]
    assert out["search"] == "proved" and out["rounds"] == 1


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(L=st.one_of(st.sampled_from([-0.0, 0.0, -5e-324, -1e-323, -8.135e-318]), st.floats(-1e3, -1e-320)),
       growth=st.sampled_from([None, 2.5, 16.0]), trial=st.booleans(),
       gate=st.one_of(st.none(), st.tuples(st.integers(0, 10**7), st.one_of(st.none(), st.integers(0, 10**12)))),
       max_rounds=st.one_of(st.none(), st.integers(1, 5)), budget=st.integers(1, 10**7),
       outcome=st.sampled_from([("proved", 0), ("proved", 9), ("node_limit", 1)]), held=st.booleans())
def test_property_under_any_options_a_nonpositive_root_bound_runs_at_most_the_last_round(
        monkeypatch, L, growth, trial, gate, max_rounds, budget, outcome, held):
    """For every root bound at or below zero, every combination of the stage's options, every budget and every
    outcome of the tree: with a design one tree runs, below the incumbent's upper bound with the whole budget, and
    the bound proved is at least L; with none no tree runs."""
    pool, k, root = _arm(_twin_paths(noise=1e-3), 2)
    z_up = Fraction(1, 7) if held else None
    calls = _scripted(monkeypatch.setattr, 2, outcome=outcome)
    out = columns._certify(pool, dataclasses.replace(root, bound=L), k, 2, z_up, np.zeros(0, np.int64), budget,
                           growth=growth, trial=trial, gate=gate, max_rounds=max_rounds)
    if not held:
        assert calls == [] and out["rounds"] == 0
        return
    assert [(c["best_up"], c["limit"]) for c in calls] == [(columns._up(z_up), budget)]
    assert out["rounds"] == 1 and Fraction(out["lower"]) >= Fraction(columns._down(Fraction(L)))
    assert out["search"] == ("proved" if outcome[0] == "proved" else "node_limit")


@pytest.mark.parametrize("budget", [3000, 10**6])
def test_solve_exact_with_the_stage_on_twin_markets_proves_in_one_round(monkeypatch, budget):
    """The certificate first from the start design on the twin panel (root bound -1e-323): one round, below the
    start's cutoff, proves the optimum, with no POPMUSIC, proof or MIP."""
    Y = _twin_paths()
    pool, k, root = _arm(Y, 2)
    assert root.bound <= 0.0
    calls = _guard(monkeypatch.setattr, 50)
    chosen, d = columns.solve_exact(np.arange(8), Y, 2, search_node_limit=12, certify_first_node_limit=budget)
    assert d["first_search"] == "proved" and d["first_rounds"] == 1 and d["status"] == "optimal"
    assert Fraction(float(d["dual_bound"])) <= _least_upper(pool, 8, k)
    assert sorted(m for c in chosen for m in c["members"]) == list(range(8))
    assert len(calls) <= 3
