"""PANGEO's closing search: the certify rounds keep a share of their budget for one search below the best design.

The rounds of :func:`columns._certify` search below cutoffs near the root bound, so when their budget ends them first,
the range between the last cutoff and the best design has not been searched from that design. The share
``cover.CERTIFY_CLOSING`` of each limit is kept for one tree over that range. The round that is itself capped at the
best design takes the whole budget, since it is that search. The oracle is the plain cover search run to its proof.
"""
from __future__ import annotations

import dataclasses
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.tests.test_pangeo_certify import _Trees, _arm, _exponent, _far, _optimum, _panel, _seed_design
from mlsynth.utils.pangeo_helpers import columns, cover, streamed

_STOP = ("none", "node_limit", 0.0)
_DONE = ("none", "proved", 1e300)


def _start(set_attr, share=0.1):
    set_attr(cover, "CERTIFY_CLOSING", share)
    set_attr(cover, "CERTIFY_GROWTH", 1.0)
    n, Q = 12, 2
    _, _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    _far(root, z_up)
    return pool, k, root, rows, z_up, Q


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_a_budget_that_ends_the_rounds_is_followed_by_one_search_below_the_design(monkeypatch):
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE, _STOP + (87,), ("found", "node_limit", 0.0, 10)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100)
    assert len(trees.calls) == 3 and out["closing"] == "better" and out["search"] == "node_limit"
    assert np.array_equal(out["rows"], trees.calls[2]["out"].rows)
    assert out["nodes"] == 100 and out["rounds"] == 2


# --- unit --------------------------------------------------------------------------------------------------------

def test_the_closing_search_takes_the_kept_share_the_designs_cutoff_and_the_groups_it_admits(monkeypatch):
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10, 100), _STOP + (30, 1700), _STOP + (5, 200)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 1000, work_limit=2000)
    assert [(c["limit"], c["work_limit"]) for c in trees.calls] == [(900, 1800), (890, 1700), (100, 200)]
    assert trees.calls[2]["best_up"] == columns._up(z_up)
    assert np.array_equal(trees.calls[2]["keep"],
                          np.flatnonzero(root.reduced_costs <= columns._up(z_up - Fraction(root.bound))))
    assert out["closing"] == "none" and out["work"] == 2000 and out["kept"] == trees.calls[2]["keep"].size
    assert sorted(out["rows"]) == sorted(rows)


@pytest.mark.parametrize("gap", [(0.0, 0.0), (0.01, 0.0), (0.0, 1e-3)])
def test_the_closing_search_proves_no_more_than_the_callers_gap(monkeypatch, gap):
    """The rounds are capped below the gap's target and take no gap; the closing search starts from the design's own
    bound, so it is handed the gap, and the groups it admits stop at the same target."""
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (90,), _STOP + (10,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100, gap=gap)
    assert out["closing"] == "none" and trees.calls[1]["gap"] == gap and trees.calls[0]["gap"] == (0.0, 0.0)
    assert np.array_equal(trees.calls[1]["keep"], np.flatnonzero(
        root.reduced_costs <= columns._up(columns._cutoff(z_up, gap) - Fraction(root.bound))))


def test_the_closing_search_runs_below_a_design_a_stopped_round_found(monkeypatch):
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    monkeypatch.setattr(columns, "_cutoff", lambda z, gap=(0.0, 0.0): Fraction(root.bound) * 2)
    trees = _Trees(monkeypatch.setattr, script=[("found", "node_limit", 0.0, 90), _STOP + (10,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100)
    found = trees.calls[0]["out"].rows
    assert trees.calls[1]["best_up"] == columns._up(Fraction(float(pool.cost_up[found[0]])))
    assert np.array_equal(out["rows"], found) and out["closing"] == "none"


@pytest.mark.parametrize("kind", ["none", "found"])
def test_a_closing_search_that_finishes_proves_the_design(monkeypatch, kind):
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (90,), (kind, "proved", 1e300, 4)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100)
    want = trees.calls[1]["out"].rows if kind == "found" else rows
    z = sum((Fraction(float(pool.cost_up[j])) for j in want), Fraction(0))
    assert out["search"] == "proved" and out["closing"] == "proved" and sorted(out["rows"]) == sorted(want)
    assert out["lower"] == columns._down(z)


def test_the_rounds_that_end_with_budget_left_are_followed_by_the_kept_share_alone(monkeypatch):
    """Rounds of 10 and 400 nodes leave 490 of the rounds' 900, more than the last used but the third is predicted
    at 16,000 with no cutoff in reach of the share: it is tried and stopped, or the rounds end; either way the
    closing search is handed the kept 100 nodes and no more."""
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_DONE + (10,), _DONE + (500,), _STOP + (100,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 1000)
    assert out["unfit"] == "nodes" and trees.calls[-1]["limit"] == 100 and len(trees.calls) == 3


@pytest.mark.parametrize("work", [False, True])
@pytest.mark.parametrize("second, runs", [(429, True), (460, True), (495, True), (496, False)])
def test_a_round_only_the_kept_share_is_short_for_still_runs(monkeypatch, second, runs, work):
    """The 120-market arm of seed 1: its last finished round used 8.46e10 visits and 1.04e11 were left, 8.4e10 of them
    not kept back. With no share kept the next whole step ran and found a design 3.2% better; the rounds ended before
    it once a share was kept. After rounds of 10 and ``second``, with ``second`` at most what is left of the whole
    limit, the third step runs on what is not kept and the closing search still has its 100."""
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    used = (lambda x: (1, x)) if work else (lambda x: (x, 0))
    rest = 990 - second - 100
    third = [_STOP + used(rest)] if runs else []
    trees = _Trees(monkeypatch.setattr, script=[_DONE + used(10), _DONE + used(second)] + third + [_STOP + used(100)])
    limits = dict(work_limit=1000) if work else {}
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**6 if work else 1000, **limits)
    given = [c["work_limit" if work else "limit"] for c in trees.calls]
    assert given == [900, 890] + ([rest] if runs else []) + [100]
    assert out["rounds"] == 2 + runs and out["unfit"] == (None if runs else "work" if work else "nodes")
    if runs:
        assert _exponent(root.bound, trees.calls[2]["best_up"]) == pytest.approx(3.0)


# --- edge --------------------------------------------------------------------------------------------------------

def test_the_round_at_the_design_takes_the_whole_budget_and_no_search_repeats_it(monkeypatch):
    n, Q = 12, 2
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    _, _, pool, k, root = _arm(3, n, Q)
    rows, _ = _seed_design(pool, n)
    z_up = Fraction(root.bound) * Fraction(1001, 1000)
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (100, 100)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100, work_limit=1000)
    assert [(c["limit"], c["work_limit"]) for c in trees.calls] == [(100, 1000)] and out["closing"] == "off"


def test_a_root_bound_at_zero_runs_its_one_round_with_the_whole_budget(monkeypatch):
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (100,)])
    out = columns._certify(pool, dataclasses.replace(root, bound=0.0), k, Q, z_up, rows, 100)
    assert [c["limit"] for c in trees.calls] == [100] and out["closing"] == "off"


def test_a_cutoff_an_earlier_search_was_stopped_at_is_not_searched_again(monkeypatch):
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr)
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (100, 1000)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100, work_limit=1000, searched=z_up)
    assert [(c["limit"], c["work_limit"]) for c in trees.calls] == [(100, 1000)] and out["closing"] == "off"
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (90,), _STOP + (10,)])
    out = columns._certify(pool, root, k, Q, z_up, rows, 100, searched=z_up * 2)
    assert len(trees.calls) == 2 and out["closing"] == "none"


def test_with_nothing_to_keep_back_the_rounds_run_as_without_a_closing_search(monkeypatch):
    """A share of 0, and a budget whose share rounds to no node."""
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr, share=0.0)
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (100,)])
    assert columns._certify(pool, root, k, Q, z_up, rows, 100)["closing"] == "off" and trees.calls[0]["limit"] == 100
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.1)
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (9,)])
    assert columns._certify(pool, root, k, Q, z_up, rows, 9)["closing"] == "off" and trees.calls[0]["limit"] == 9
    trees = _Trees(monkeypatch.setattr, script=[_STOP + (90, 9)])
    assert columns._certify(pool, root, k, Q, z_up, rows, 100, work_limit=9)["closing"] == "off"
    assert trees.calls[0]["limit"] == 100 and trees.calls[0]["work_limit"] == 9


# --- failure -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [1.0, -0.1, float("nan"), True, "0.1", None])
def test_failure_a_share_outside_zero_to_one_is_refused(monkeypatch, bad):
    pool, k, root, rows, z_up, Q = _start(monkeypatch.setattr, share=bad)
    with pytest.raises(MlsynthConfigError, match="CERTIFY_CLOSING"):
        columns._certify(pool, root, k, Q, z_up, rows, 100)


# --- the callers ---------------------------------------------------------------------------------------------------

def _stopped(real):
    """The proof stopped before its first node, so the certificate runs."""
    def search(*a, **kw):
        out = real(*a, **kw)
        return {**out, "search": "node_limit"}
    return search


def test_solve_exact_reports_the_closing_search_and_the_cutoff_its_proof_started_from(monkeypatch):
    n, seen, real = 14, [], columns._certify

    def spy(*a, **kw):
        out = real(*a, **kw)
        seen.append((kw["searched"], out))
        return out
    monkeypatch.setattr(columns, "_certify", spy)
    monkeypatch.setattr(columns, "_search_from", _stopped(columns._search_from))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, d = columns.solve_exact(np.arange(n), _panel(1, n), 2, certify_node_limit=12, popmusic_node_limit=0)
    assert len(seen) == 1 and d["certify_closing"] == seen[0][1]["closing"]
    assert isinstance(seen[0][0], Fraction) and float(seen[0][0]) >= d["objective_value"] * (1 - 1e-12)


def test_the_streamed_path_reports_the_closing_search_and_its_proofs_cutoff(monkeypatch):
    n, seen, real = 14, [], columns._certify
    Y, idx = _panel(1, n), np.arange(n)
    pool = columns.score_columns(idx, Y, 2)
    start = pool.candidates(_seed_design(pool, n)[0])

    def spy(*a, **kw):
        seen.append(kw["searched"])
        return {**real(*a, **kw), "closing": "better"}
    monkeypatch.setattr(columns, "_certify", spy)
    monkeypatch.setattr(columns, "_search_from", _stopped(columns._search_from))
    kw = dict(start=start, popmusic_node_limit=0, certify_node_limit=50)
    _, d = streamed.solve_streamed(idx, Y, 2, search_node_limit=5, **kw)
    assert d["certify_closing"] == "better" and isinstance(seen[0], Fraction)
    streamed.solve_streamed(idx, Y, 2, search_node_limit=0, **kw)
    assert seen[1] is None                                  # no proof ran, so no cutoff was searched


# --- properties --------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), budget=st.integers(0, 4000), work=st.one_of(st.none(), st.integers(1, 10**6)),
       share=st.floats(0.0, 0.99), rel=st.sampled_from([0.0, 0.01]))
def test_property_the_bound_holds_the_design_never_gets_worse_and_the_limits_hold(seed, budget, work, share, rel):
    n, Q = 10, 2
    _, _, pool, k, root = _arm(seed, n, Q)
    rows, z_up = _seed_design(pool, n)
    old = cover.CERTIFY_CLOSING
    cover.CERTIFY_CLOSING = share
    try:
        out = columns._certify(pool, root, k, Q, z_up, rows, budget, work_limit=work, gap=(rel, 0.0))
    finally:
        cover.CERTIFY_CLOSING = old
    z = _optimum(pool, root, k, Q)
    up = sum((Fraction(float(pool.cost_up[j])) for j in out["rows"]), Fraction(0))
    assert out["lower"] <= z * (1 + 1e-12) and up <= z_up and out["nodes"] <= budget
    assert sorted(sum((list(pool.candidates([j])[0]["members"]) for j in out["rows"]), [])) == list(range(n))
    if out["search"] == "proved":
        assert float(up) - max(out["lower"], float(root.bound)) <= (rel + 1e-9) * float(up)
