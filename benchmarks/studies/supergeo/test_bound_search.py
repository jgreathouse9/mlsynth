"""Tests of the bound-search harness (bound_search.py): the brute-force optimum, the validity gate and the score."""
import itertools
import os
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.studies.supergeo import bound_search as bs


def _designs(n, Q):
    """Every exact cover of range(n) by groups of 2 to 2Q, by recursion on the lowest uncovered unit."""
    def rec(left):
        if not left:
            yield []
            return
        first, rest = left[0], left[1:]
        for size in range(1, min(2 * Q, len(left))):
            for others in itertools.combinations(rest, size):
                group = (first,) + others
                remaining = tuple(x for x in rest if x not in others)
                for tail in rec(remaining):
                    yield [group] + tail
    yield from rec(tuple(range(n)))


def _enumerated(inst):
    row = {tuple(int(x) for x in r[r >= 0]): j for j, r in enumerate(inst.members)}
    lo = up = math.inf
    for d in _designs(inst.n, inst.Q):
        if len(d) < inst.k:
            continue
        lo = min(lo, math.fsum(inst.cost_lo[row[g]] for g in d))
        up = min(up, math.fsum(inst.cost_up[row[g]] for g in d))
    return lo, up


@pytest.mark.parametrize("n,Q,kind", [(6, 2, "rw"), (8, 2, "ar1"), (7, 3, "level"), (8, 3, "rw")])
def test_brute_force_optimum_matches_enumeration(n, Q, kind):
    inst = bs.small_instance(n, Q, kind, seed=3)
    lo, up = _enumerated(inst)
    assert inst.opt_lo == pytest.approx(lo, rel=1e-12, abs=1e-300)
    assert inst.opt_up == pytest.approx(up, rel=1e-12, abs=1e-300)
    assert inst.opt_lo <= inst.opt_up


def test_brute_force_respects_min_groups():
    inst = bs.small_instance(8, 2, "rw", seed=0, min_pairs=3)
    assert inst.k == 3
    lo, up = _enumerated(inst)
    assert inst.opt_up == pytest.approx(up, rel=1e-12)


@settings(max_examples=25, deadline=None)
@given(n=st.integers(4, 9), Q=st.integers(2, 3), kind=st.sampled_from(bs.KINDS), seed=st.integers(0, 10_000))
def test_root_bound_never_exceeds_the_optimum(n, Q, kind, seed):
    """The root Lagrangian bound is rigorous: at most every design's exact cost, so at most opt_lo's design's."""
    inst = bs.small_instance(n, Q, kind, seed=seed)
    assert inst.root_bound <= inst.opt_up
    assert bs.check(inst, inst.root_bound) == "valid"


def test_gate_flags_a_bound_above_the_optimum():
    inst = bs.small_instance(8, 2, "rw", seed=1)
    assert bs.check(inst, inst.opt_up * (1 + 1e-9) + 1e-300) == "invalid"
    assert bs.check(inst, math.nan) == "invalid"
    assert bs.check(inst, -math.inf) == "valid"


def test_gate_reports_the_rounding_band():
    """Between the least cost_lo sum and the least cost_up sum the exact optimum may sit either side."""
    inst = bs.small_instance(8, 2, "level", seed=2)
    if inst.opt_lo < inst.opt_up:
        mid = 0.5 * (inst.opt_lo + inst.opt_up)
        assert bs.check(inst, mid) == "suspect"


def test_evaluate_scores_baselines():
    small = [bs.small_instance(6, 2, "rw", seed=s) for s in range(4)]
    bench = [bs.small_instance(10, 2, "ar1", seed=9)]
    root = bs.evaluate(lambda inst: inst.root_bound, small, bench)
    assert root["invalid"] == 0
    assert root["bench"][0]["closed"] == pytest.approx(0.0, abs=1e-12)
    cheat = bs.evaluate(lambda inst: inst.opt_up * 2.0 + 1.0, small, bench)
    assert cheat["invalid"] == len(small) + len(bench)     # a bench value above its optimum is invalid too
    assert cheat["bench"][0]["check"] == "invalid"
    assert cheat["valid"] is False


def test_evaluate_reports_a_candidate_that_raises():
    small = [bs.small_instance(6, 2, "rw", seed=0)]

    def boom(inst):
        raise RuntimeError("candidate failed")

    out = bs.evaluate(boom, small, [])
    assert out["errors"] == 1
    assert out["valid"] is False
    assert "candidate failed" in out["first_error"]


def test_instance_arrays_are_consistent():
    inst = bs.small_instance(9, 3, "rw", seed=4)
    N = len(inst.cost)
    assert inst.members.shape[0] == N == inst.cost_lo.size == inst.cost_up.size == inst.reduced_costs.size
    assert np.all(inst.cost_lo <= inst.cost) and np.all(inst.cost <= inst.cost_up)
    assert inst.A.shape == (9, inst.A.shape[1])
    np.testing.assert_allclose(inst.A.mean(axis=1), 0.0, atol=1e-9)


@pytest.mark.parametrize("n,Q", [(9, 3), (7, 4), (12, 2), (5, 2)])
def test_members_follow_the_enumeration_order(n, Q):
    """The cache stores no members: they are every group of 2..min(2Q, n) in column_index order."""
    pool = bs.columns.score_columns(np.arange(n), np.random.default_rng(n).normal(size=(n, 12)), Q)
    np.testing.assert_array_equal(bs.enumerate_members(n, Q), pool.members)


def _rec(tmp_path, n=10, Q=2, kind="ar1", seed=5):
    Y = bs._panel(n, kind, seed)
    inst = bs.small_instance(n, Q, kind, seed)
    return Y, inst, bs.record(inst, Y)


def test_record_round_trip_rebuilds_and_then_reads_the_cache(tmp_path):
    Y, inst, rec = _rec(tmp_path)
    cache = str(tmp_path / "cache")
    first = bs.restore(rec, Y, cache)                  # nothing cached: scored and solved again, then cached
    assert os.path.exists(bs._cache_path(cache, rec["name"]))
    second = bs.restore(rec, Y, cache)                 # read from the cache
    for a in (first, second):
        assert a.root_bound == inst.root_bound
        assert (a.opt_lo, a.opt_up) == (inst.opt_lo, inst.opt_up)
        for f in ("members", "cost", "cost_lo", "cost_up", "side_a", "reduced_costs", "pi"):
            np.testing.assert_array_equal(getattr(a, f), getattr(inst, f))


@pytest.mark.parametrize("field,value", [("root_bound", 1e-3), ("groups", 1)])
def test_restore_refuses_a_record_the_code_no_longer_reproduces(tmp_path, field, value):
    Y, inst, rec = _rec(tmp_path)
    bad = dict(rec)
    bad[field] = rec[field] + value
    with pytest.raises(bs.StaleRecord, match=field):
        bs.restore(bad, Y, str(tmp_path / "c1"))
    bs.restore(rec, Y, str(tmp_path / "c2"))           # cached under the good record
    with pytest.raises(bs.StaleRecord, match=field):
        bs.restore(bad, Y, str(tmp_path / "c2"))       # the cache does not excuse the check


def test_records_survive_parquet(tmp_path):
    Y, inst, rec = _rec(tmp_path)
    path = str(tmp_path / "bench.parquet")
    bs.write_records([rec], path)
    back = bs.read_records(path)[rec["name"]]
    assert back["root_bound"] == rec["root_bound"] and back["opt_up"] == rec["opt_up"]
    np.testing.assert_array_equal(back["pi"], rec["pi"])


def test_no_cache_dir_writes_nothing(tmp_path, monkeypatch):
    Y, inst, rec = _rec(tmp_path)
    monkeypatch.chdir(tmp_path)
    a = bs.restore(rec, Y, None)
    assert a.root_bound == inst.root_bound
    assert os.listdir(tmp_path) == []
