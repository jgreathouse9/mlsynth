"""The root-cause ladder of the rounds spike's wrong design (README, "Root cause of the wrong design").

Incident: ``rounds`` on a seasonal 80-market Q = 2 arm (seed 2), B = 32, cap = 5,000, from the bound 5.215931,
returned 5.151180 where the serial tree proves 5.069013. Run: ``python -m pytest test_rounds.py -q`` from this
directory. The defective rules stay selectable in :mod:`ptree` so each rung shows its failure.
"""
import os
import sys

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rounds_lib  # noqa: E402
from mlsynth.utils.pangeo_helpers import columns, vtree  # noqa: E402

_ARMS = {}


def _arm(seed, n, Q=2, T=12):
    if (seed, n) not in _ARMS:
        rng = np.random.default_rng(seed)
        Y = rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * 5.0
        pool = columns.score_columns(np.arange(n), Y, Q)
        k = columns.min_groups(n, Q, 1)
        root = columns.root_lp(pool, k)
        ser = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**9)
        assert ser.status == "proved"
        _ARMS[(seed, n)] = (pool, k, root, float(ser.upper))
    return _ARMS[(seed, n)]


def _run(seed, n, slack, B, cap, **kw):
    """The rounds from a bound ``slack`` above the serial optimum, over the groups that bound cannot exclude."""
    pool, k, root, opt = _arm(seed, n)
    z = opt * (1 + slack)
    keep = np.flatnonzero(np.asarray(root.reduced_costs) <= z - root.bound)
    return rounds_lib.rounds(pool, root, keep, k, z, B, cap, max_rounds=200_000, **kw), opt, pool, k


def _wrong(r, opt):
    return abs(r["upper"] - opt) > 1e-9 * opt


OLD = dict(path_rule="candidates", allow_rule="candidates")


# --- rung 0: the reported design ---------------------------------------------------------------------------------

def test_reproduction_the_old_rules_return_a_design_above_the_optimum():
    """20 markets, seed 5, a bound 5% above the optimum, one task a round, 5 nodes a task: 10.2763 for 10.2009."""
    r, opt, _, _ = _run(5, 20, 0.05, 1, 5, **OLD)
    assert r["upper"] == pytest.approx(10.27631700403071) and opt == pytest.approx(10.200881651535601)
    assert _wrong(r, opt)


def test_the_corrected_rules_return_the_optimum_on_the_reproduction():
    r, opt, pool, k = _run(5, 20, 0.05, 1, 5)
    assert not _wrong(r, opt)
    assert sorted(int(u) for j in r["rows"] for u in pool.members[j] if u >= 0) == list(range(20))
    assert len(r["rows"]) >= k


# --- rung 1: what moved with it ----------------------------------------------------------------------------------

def test_the_wrong_run_branched_on_a_unit_its_task_was_not_cut_on():
    """The wrong run's tasks were re-bounded at nodes whose branching unit is not in the task's saved groups."""
    r, _, _, _ = _run(5, 20, 0.05, 1, 5, **OLD)
    assert r["mis_allow"] > 0


def test_the_wrong_run_places_fewer_nodes_than_the_corrected_one():
    """Lost subtrees are nodes not placed: the wrong run is cheaper, which is how it passed for a speedup."""
    bad, _, _, _ = _run(5, 20, 0.05, 1, 5, **OLD)
    good, _, _, _ = _run(5, 20, 0.05, 1, 5)
    assert bad["nodes"] < good["nodes"]


# --- rung 2: which rule ------------------------------------------------------------------------------------------

def test_each_rule_alone_loses_designs():
    """Two causes: correcting the path rule alone, or the allow rule alone, still returns a wrong design."""
    allow_only, opt, _, _ = _run(5, 20, 0.05, 1, 5, path_rule="open", allow_rule="candidates")
    path_only, opt2, _, _ = _run(5, 20, 0.3, 1, 5, path_rule="candidates", allow_rule="open")
    assert _wrong(allow_only, opt) and _wrong(path_only, opt2)


def test_the_covered_set_table_is_not_a_cause():
    """Cleared: with the table off the old rules are wrong at the same value, and the corrected ones are right."""
    bad, opt, _, _ = _run(5, 20, 0.05, 1, 5, table=0, **OLD)
    good, _, _, _ = _run(5, 20, 0.05, 1, 5, table=0)
    assert bad["upper"] == pytest.approx(10.27631700403071) and not _wrong(good, opt)


def test_a_bound_nothing_beats_cannot_show_the_defect():
    """The dial: from a bound just below the optimum no design is found, no task is re-run under a lower bound, no
    node branches on another unit, and the old rules place the corrected rules' nodes. A check with a bound that
    never moves has no power here. (The bound is below the optimum, not at it: a design's rigorous upper bound is
    its groups' costs summed along the tree's path and rounded up, and another path's order can give a value one
    unit in the last place lower, which the tree then reports as a design found.)"""
    for seed, n in ((5, 20), (0, 20), (2, 16)):
        old, opt, _, _ = _run(seed, n, -1e-9, 1, 5, **OLD)
        new, _, _, _ = _run(seed, n, -1e-9, 1, 5)
        assert old["mis_allow"] == old["mis_path"] == 0 and old["nodes"] == new["nodes"] > 0
        assert old["upper"] == new["upper"] == opt * (1 - 1e-9) and old["rows"].size == new["rows"].size == 0


# --- rung 4: the contract nobody enforced ------------------------------------------------------------------------

def test_a_cap_as_short_as_a_path_hands_the_task_back_for_ever_under_the_all_rule():
    """Third fault, latent in the incident (cap 5,000, paths under 20): the cap checked at every depth stops a task
    at its path's end before it places a node of its own, and its frontier is the task again."""
    with pytest.raises(RuntimeError, match="not being used up"):
        pool, k, root, opt = _arm(0, 12)
        z = opt * 1.05
        keep = np.flatnonzero(np.asarray(root.reduced_costs) <= z - root.bound)
        rounds_lib.rounds(pool, root, keep, k, z, 2, 1, limit_rule="all", max_rounds=500)


def test_a_cap_of_one_finishes_under_the_past_path_rule():
    r, opt, _, _ = _run(0, 12, 0.05, 2, 1)
    assert not _wrong(r, opt)


@pytest.mark.parametrize("name", ["B", "cap", "threads"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_a_schedule_that_could_not_progress_is_refused(name, bad):
    pool, k, root, opt = _arm(0, 12)
    kw = dict(B=2, cap=5, threads=1)
    kw[name] = bad
    with pytest.raises(ValueError, match=name):
        rounds_lib.rounds(pool, root, np.arange(len(pool)), k, opt * 2, **kw)


# --- rung 3: the invariant, over the domain ----------------------------------------------------------------------

@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 30), n=st.sampled_from([8, 12, 16, 20]), slack=st.sampled_from([-1e-9, 1e-9, 0.02, 0.1, 0.5]),
       B=st.integers(1, 40), cap=st.integers(1, 60), threads=st.sampled_from([1, 3]), table=st.sampled_from([None, 0]))
def test_property_the_rounds_return_the_serial_optimum(seed, n, slack, B, cap, threads, table):
    """For every panel, bound, round size, cap, thread count and table setting: the rounds end, and return the
    serial tree's optimum as an exact cover with at least k groups (nothing, from a bound below the optimum)."""
    r, opt, pool, k = _run(seed, n, slack, B, cap, threads=threads, table=table)
    if slack < 0:
        assert r["rows"].size == 0 and r["upper"] == opt * (1 + slack)
    else:
        assert not _wrong(r, opt)
        assert sorted(int(u) for j in r["rows"] for u in pool.members[j] if u >= 0) == list(range(n))
        assert len(r["rows"]) >= k


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 30), n=st.sampled_from([12, 16, 20]), slack=st.sampled_from([0.02, 0.1, 0.5]),
       B=st.integers(1, 40), cap=st.integers(1, 60), threads=st.integers(2, 6))
def test_property_the_result_does_not_depend_on_the_thread_count(seed, n, slack, B, cap, threads):
    """The schedule is deterministic: bound, design, nodes, rounds, tasks and capped tasks are those of one thread."""
    one, _, _, _ = _run(seed, n, slack, B, cap, threads=1)
    many, _, _, _ = _run(seed, n, slack, B, cap, threads=threads)
    for key in ("upper", "nodes", "rounds", "tasks", "capped"):
        assert one[key] == many[key]
    assert np.array_equal(one["rows"], many["rows"])


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 30), n=st.sampled_from([12, 16, 20]), slack=st.sampled_from([0.02, 0.1, 0.5]),
       B=st.integers(1, 8), cap=st.integers(1, 30))
def test_property_the_old_rules_are_wrong_only_where_a_node_branched_on_another_unit(seed, n, slack, B, cap):
    """The cause is necessary: an old-rules run with no mismatch at any node returns the optimum."""
    r, opt, _, _ = _run(seed, n, slack, B, cap, **OLD)
    if _wrong(r, opt):
        assert r["mis_allow"] + r["mis_path"] > 0
