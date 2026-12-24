"""PANGEO's partition MIP on the library's branch and bound: the same program and contract as the reference backends.

The oracle is an enumeration of the exact covers; HiGHS, where installed, is a second one on larger programs. The
solver has its own suite (``test_cover_bnb.py``), so these tests are about what the backend hands it and hands back.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import mip


def _group(members, score):
    m = np.asarray(members)
    half = max(len(m) // 2, 1)
    return {"members": m, "score": float(score), "side_a": m[:half], "side_b": m[half:]}


def _program(seed, n, width, extra, labels=None):
    """Groups of up to ``width`` of ``n`` units, one cover planted, under the arm's labels."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) if labels is None else labels
    order, at, out = rng.permutation(n), 0, []
    while at < n:
        k = int(rng.integers(1, width + 1))
        out.append(sorted(order[at:at + k].tolist()))
        at += k
    out += [sorted(rng.choice(n, int(rng.integers(1, min(width, n) + 1)), replace=False).tolist()) for _ in range(extra)]
    return [_group(labels[g], c) for g, c in zip(out, 1.0 + 9.0 * rng.random(len(out)))]


def _least(cands, units, min_pairs=1, rows=()):
    """The least cost of an exact cover of at least ``min_pairs`` groups that meets the rows, or None."""
    sets = [frozenset(int(u) for u in c["members"]) for c in cands]
    best = [None]

    def walk(left, chosen):
        if not left:
            if len(chosen) >= min_pairs and all(sum(a[j] for j in chosen) <= b + 1e-9 for a, b in rows):
                z = math.fsum(cands[j]["score"] for j in chosen)
                best[0] = z if best[0] is None else min(best[0], z)
            return
        u = min(left)
        for j, s in enumerate(sets):
            if u in s and s <= left:
                walk(left - s, chosen + [j])

    walk(frozenset(int(u) for u in units), [])
    return best[0]


def _solve(cands, units, **kw):
    return mip.solve_partition(cands, units, return_diagnostics=True, backend="mlsynth", **kw)


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 8), width=st.integers(1, 6), extra=st.integers(0, 25),
       min_pairs=st.integers(0, 4), row=st.booleans())
def test_property_the_design_is_the_cheapest_cover_under_any_labels(seed, n, width, extra, min_pairs, row):
    """The units are named by arbitrary labels in arbitrary order, as an arm's are in its panel."""
    rng = np.random.default_rng(seed)
    units = rng.choice(1000, n, replace=False)
    cands = _program(seed, n, width, extra, units)
    rows = [(rng.integers(0, 5, len(cands)).astype(float), 6.0)] if row else []
    want = _least(cands, units, min_pairs, rows)
    if want is None:
        with pytest.raises(MlsynthEstimationError):
            _solve(cands, units, min_pairs=min_pairs, rows=rows)
        return
    chosen, d = _solve(cands, units, min_pairs=min_pairs, rows=rows)
    assert sorted(int(u) for c in chosen for u in c["members"]) == sorted(units.tolist())
    assert all(any(c is k for k in cands) for c in chosen) and len(chosen) >= min_pairs
    assert d["objective_value"] == pytest.approx(want, rel=1e-9)
    assert d["dual_bound"] <= want * (1 + 1e-12) and 0.0 <= d["mip_gap"] <= 1e-9


def test_the_diagnostics_have_the_reference_backends_fields():
    units = np.arange(8)
    cands = _program(3, 8, 4, 30)
    _, ours = _solve(cands, units)
    _, theirs = mip.solve_partition(cands, units, return_diagnostics=True, backend="cvxpy")
    assert set(ours) == set(theirs)
    assert ours["path"] == "exact_mip" and ours["status"] == "optimal" and ours["backend"] == "mlsynth"
    assert ours["n_candidate_pairs"] == len(cands) and ours["presolve_retry"] is False and ours["gap_enforced"] is True
    assert ours["node_count"] >= 1 and ours["simplex_iterations"] >= 1 and ours["solve_seconds"] > 0.0
    chosen = mip.solve_partition(cands, units, backend="mlsynth")
    assert ours["n_selected_pairs"] == len(chosen) and isinstance(chosen, list)


def test_the_stated_gaps_reach_the_solver(monkeypatch):
    seen, real = {}, mip.solve_cover
    monkeypatch.setattr(mip, "solve_cover", lambda *a, **kw: seen.update(kw) or real(*a, **kw))
    _, d = _solve(_program(1, 6, 2, 10), np.arange(6), mip_rel_gap=0.25, mip_abs_gap=0.5)
    assert (seen["rel_gap"], seen["abs_gap"]) == (0.25, 0.5)
    assert (d["mip_rel_gap_requested"], d["mip_abs_gap_requested"]) == (0.25, 0.5)


def test_the_gap_reported_is_the_designs_distance_from_the_bound(monkeypatch):
    real = mip.solve_cover

    def looser(*a, **kw):
        res = real(*a, **kw)
        return type(res)(**{**res.__dict__, "dual_bound": 0.75 * res.objective})

    monkeypatch.setattr(mip, "solve_cover", looser)
    _, d = _solve(_program(1, 6, 2, 10), np.arange(6))
    assert d["mip_gap"] == pytest.approx(0.25)
    cands = [_group([0, 1], 0.0)]
    _, d = _solve(cands, np.arange(2))
    assert d["objective_value"] == 0.0 and d["mip_gap"] <= 1e-200


@pytest.mark.parametrize("width", [2, 4])
def test_the_cuts_close_two_triangles_at_the_root(width):
    """Two triangles of cheap pairs, every other pair dear: the relaxation takes halves around each triangle, and the
    cut on a triangle's units leaves the cheapest cover. A group of four, dearer than any cover, asks for the
    separator of wider groups."""
    cands = [_group(g, 1.0 if (g[0] < 3) == (g[1] < 3) else 10.0) for g in itertools.combinations(range(6), 2)]
    if width == 4:
        cands.append(_group([0, 1, 2, 3], 100.0))
    _, d = _solve(cands, np.arange(6))
    assert d["objective_value"] == 12.0 and d["node_count"] == 1


@pytest.mark.parametrize("n", [64, 65, 70])
def test_the_wide_separators_words_become_one_flag_a_unit(monkeypatch, n):
    words = np.zeros((2, (n + 63) // 64), dtype=np.uint64)
    sets = [{0, 1, 63}, {2, 5, n - 1}]
    for row, s in zip(words, sets):
        for u in s:
            row[u >> 6] |= np.uint64(1) << np.uint64(u & 63)
    monkeypatch.setattr(mip, "odd_sets", lambda members, k: words)
    out = mip._separator(n, 4)(np.zeros((1, 4), dtype=np.int64), np.ones(1))
    assert out.shape == (2, n) and out.dtype == bool
    assert [set(np.flatnonzero(r).tolist()) for r in out] == sets


def test_no_cover_is_reported_with_its_reason():
    odd = [_group(g, 1.0) for g in itertools.combinations(range(5), 2)]
    with pytest.raises(MlsynthEstimationError, match=r"status=infeasible.*arm size 5 is odd"):
        _solve(odd, np.arange(5))
    pairs = [_group(g, 1.0) for g in itertools.combinations(range(4), 2)]
    with pytest.raises(mip.MipInfeasibleError):
        _solve(pairs, np.arange(4), rows=[(np.ones(6), 1.0)])
    with pytest.raises(MlsynthEstimationError, match="no admissible supergeo pairs"):
        _solve([], np.arange(4))


@pytest.mark.skipif(not mip._highspy_available(), reason="highspy is not installed")
@pytest.mark.parametrize("seed", range(6))
def test_it_agrees_with_highs_on_larger_programs(seed):
    n, width = 20, (2, 4, 6)[seed % 3]
    cands = _program(seed, n, width, 300)
    _, a = _solve(cands, np.arange(n))
    _, b = mip.solve_partition(cands, np.arange(n), return_diagnostics=True, backend="highspy")
    assert a["objective_value"] == pytest.approx(b["objective_value"], rel=1e-9)


@pytest.mark.parametrize("width, asked", [(1, "pairs"), (2, "pairs"), (3, "wide"), (4, "wide")])
def test_pairs_get_the_exact_separator_and_wider_groups_the_null_space_one(monkeypatch, width, asked):
    called = []
    monkeypatch.setattr(mip, "odd_cut_sets", lambda m, v, n: called.append("pairs") or np.zeros((0, n), dtype=bool))
    monkeypatch.setattr(mip, "odd_sets", lambda m, n: called.append("wide") or np.zeros((0, 1), dtype=np.uint64))
    out = mip._separator(6, width)(np.zeros((1, width), dtype=np.int64), np.ones(1))
    assert called == [asked] and out.shape == (0, 6)
