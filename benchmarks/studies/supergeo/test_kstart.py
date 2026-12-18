"""The balanced-clustering start study's measurements: the incumbent read from the solve's log, the time to an
incumbent within a share of the optimum, and the primal integral (kstart_results/DOD.md)."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import kstart as ks

LINES = [
    (0.10, "scored 1,234 groups of up to 4 markets over 24 markets, 0.05 s"),
    (0.20, "root LP: bound 3.5, LP value 3.6, 4 rounds, 0.01 s"),
    (0.25, "start design: upper bound 9.5"),
    (0.30, "quick search: 100 nodes, 100 in all, 1,000 nodes/s, no design yet, lowest leaf 3.5, depth 0, "
           "root branches 0/4, 0.1 s"),
    (0.40, "quick search: 200 nodes, 200 in all, 1,000 nodes/s, incumbent 7.25, lowest leaf 3.5, depth 3, "
           "root branches 1/4, 0.2 s"),
    (0.50, "quick search: node_limit, 2,000 nodes over 1,234 groups, design 7, 0.25 s"),
    (0.60, "POPMUSIC on the proof's start: subproblem 50 nodes, 300 in all, 9 nodes/s, subproblem incumbent 0.5, "
           "lowest leaf 0.1, depth 2, root branches 0/3, 0.4 s"),
    (0.70, "POPMUSIC on the proof's start: 7 -> 6.5, 2 passes, 4 subproblems, 120 nodes"),
    (0.80, "proof: 5,000 nodes, 6,000 in all, 50,000 nodes/s, incumbent 6.25, lowest leaf 4, depth 7, "
           "root branches 2/9, 0.6 s"),
    (0.90, "proof from the quick_design design (6.5): node_limit, 9,000 nodes over 1,000 groups, 0.20 s"),
    (0.95, "certificate: 100 nodes, 9,100 in all, 1,000 nodes/s, incumbent 5.5, lowest leaf 5.9, depth 2, "
           "root branches 0/1, 0.8 s"),
    (1.00, "certificate: proved, 3 rounds, 400 nodes, lower bound 6.0, 0.05 s"),
    (1.05, "MIP 1 over 300 groups: 6.125 (optimal), 0.02 s"),
    (1.10, "result: design 6, lower bound 6, gap 0, optimal, search proved, 9,400 nodes, 0 MIPs, 1.10 s"),
]


def test_parse_reads_each_full_design_and_skips_subproblems_and_cutoffs():
    ev = ks.parse_events(LINES)
    assert ev == [(0.25, 9.5), (0.40, 7.25), (0.50, 7.0), (0.70, 6.5), (0.80, 6.25), (0.90, 6.5),
                  (1.05, 6.125), (1.10, 6.0)]


def test_parse_skips_no_design_and_none():
    ev = ks.parse_events([(0.1, "quick search: node_limit, 5 nodes over 9 groups, no design, 0.01 s"),
                          (0.2, "result: design none, lower bound 3, gap none, node_limit, search off, 5 nodes, "
                                "0 MIPs, 0.20 s")])
    assert ev == []


def test_curve_is_the_running_minimum_in_time_order():
    curve = ks.incumbent_curve([(0.5, 7.0), (0.2, 9.0), (0.3, 8.0), (0.4, 8.5), (0.6, 6.0)], offset=1.0)
    assert curve == [(1.2, 9.0), (1.3, 8.0), (1.5, 7.0), (1.6, 6.0)]


def test_time_to_share():
    curve = [(1.0, 10.0), (2.0, 6.5), (3.0, 6.05), (4.0, 6.0)]
    assert ks.time_to(curve, 6.0, 0.10) == 2.0
    assert ks.time_to(curve, 6.0, 0.01) == 3.0
    assert ks.time_to(curve, 6.0, 0.0) == 4.0
    assert ks.time_to(curve, 6.0, 0.5) == 2.0          # 10 > 1.5 * 6
    assert ks.time_to(curve, 6.0, 0.7) == 1.0


def test_time_to_tolerates_rounding_at_the_optimum_and_reports_never():
    assert ks.time_to([(2.0, 6.0 * (1 + 1e-12))], 6.0, 0.0) == 2.0
    assert math.isinf(ks.time_to([(2.0, 7.0)], 6.0, 0.01))
    assert math.isinf(ks.time_to([], 6.0, 0.05))


def test_time_to_a_zero_optimum_uses_the_absolute_tolerance():
    assert ks.time_to([(1.0, 1e-3), (2.0, 0.0)], 0.0, 0.01) == 2.0


def test_primal_integral_by_hand():
    # no design until 1, then gap (8-6)/8 = 0.25 until 3, then 0 until the horizon 5
    curve = [(1.0, 8.0), (3.0, 6.0)]
    assert ks.primal_integral(curve, 6.0, 5.0) == pytest.approx(1.0 + 0.25 * 2.0)
    assert ks.primal_integral(curve, 6.0, 2.0) == pytest.approx(1.0 + 0.25 * 1.0)
    assert ks.primal_integral([], 6.0, 4.0) == pytest.approx(4.0)
    assert ks.primal_integral([(0.0, 6.0)], 6.0, 4.0) == pytest.approx(0.0)


def test_primal_gap_definition():
    assert ks.primal_gap(8.0, 6.0) == pytest.approx(0.25)
    assert ks.primal_gap(6.0, 6.0) == 0.0
    assert ks.primal_gap(None, 6.0) == 1.0
    assert ks.primal_gap(0.0, 0.0) == 0.0
    assert ks.primal_gap(-1.0, 2.0) == 1.0          # signs differ


_curve = st.lists(st.tuples(st.floats(0.0, 10.0), st.floats(1.0, 100.0)), max_size=12)


@settings(max_examples=300, deadline=None)
@given(_curve, st.floats(1.0, 100.0), st.floats(0.0, 20.0))
def test_primal_integral_lies_in_zero_to_horizon(events, zstar, horizon):
    zs = min([z for _, z in events] + [zstar])      # the optimum is no dearer than any design
    curve = ks.incumbent_curve(events)
    p = ks.primal_integral(curve, zs, horizon)
    assert -1e-12 <= p <= horizon + 1e-12


@settings(max_examples=300, deadline=None)
@given(_curve, st.floats(0.0, 10.0), st.floats(1.0, 100.0), st.floats(0.0, 20.0))
def test_an_extra_design_never_raises_the_integral_or_delays_any_share(events, t, z, horizon):
    zs = min([zz for _, zz in events] + [z])
    base = ks.incumbent_curve(events)
    more = ks.incumbent_curve(events + [(t, z)])
    assert ks.primal_integral(more, zs, horizon) <= ks.primal_integral(base, zs, horizon) + 1e-12
    for e in (0.0, 0.01, 0.05):
        assert ks.time_to(more, zs, e) <= ks.time_to(base, zs, e)


@settings(max_examples=300, deadline=None)
@given(_curve, st.floats(1.0, 100.0))
def test_a_looser_share_is_reached_no_later(events, z):
    zs = min([zz for _, zz in events] + [z])
    curve = ks.incumbent_curve(events)
    ts = [ks.time_to(curve, zs, e) for e in (0.0, 0.01, 0.02, 0.05)]
    assert all(a >= b for a, b in zip(ts, ts[1:]))


@settings(max_examples=200, deadline=None)
@given(_curve, st.floats(0.0, 5.0))
def test_the_curve_never_rises_and_keeps_the_cheapest(events, offset):
    curve = ks.incumbent_curve(events, offset=offset)
    zs = [z for _, z in curve]
    ts = [t for t, _ in curve]
    assert all(a > b for a, b in zip(zs, zs[1:]))
    assert all(a <= b for a, b in zip(ts, ts[1:]))
    if events:
        assert zs[-1] == min(z for _, z in events)


def test_the_real_log_gives_a_curve_ending_at_the_proved_design():
    """The parser on the solve's own log: a change of the log's format fails here, not in a silent study."""
    idx, Y = ks.panel("rw", 16, 0)
    chosen, d, ev, sec = ks.solve(idx, Y, 2)
    curve = ks.incumbent_curve(ev)
    assert d["status"] == "optimal"
    assert curve and curve[-1][1] == pytest.approx(d["objective_value"], rel=1e-9)
    assert 0.0 <= curve[0][0] <= curve[-1][0] <= sec + 0.5


def test_panels_have_the_asked_size_and_are_reproducible():
    for gen in ("rw", "ar1", "planted", "geolift"):
        idx, Y = ks.panel(gen, 24, 3)
        idx2, Y2 = ks.panel(gen, 24, 3)
        assert idx.size == 24 and np.isfinite(Y[idx]).all()
        assert np.array_equal(Y, Y2) and np.array_equal(idx, idx2)
    with pytest.raises(ValueError):
        ks.panel("geolift", 60, 0)
    with pytest.raises(ValueError):
        ks.panel("weather", 24, 0)


def test_each_start_covers_the_arm_once():
    idx, Y = ks.panel("rw", 24, 1)
    for name in ("K", "L", "G"):
        start, build, shared, info = ks.make_start(name, idx, Y, 2)
        members = np.sort(np.concatenate([np.asarray(g["members"]).ravel() for g in start]))
        assert np.array_equal(members, np.sort(idx)), name
        assert build >= 0.0 and shared >= 0.0
        assert all(2 <= np.asarray(g["members"]).size <= 4 for g in start), name


def test_a_record_counts_the_build_on_the_arms_clock():
    d = {"status": "optimal", "objective_value": 6.0, "_lines": [(0.5, "start design: upper bound 7")]}
    rec = ks._record(d, [(0.5, 7.0), (1.0, 6.0)], 1.5, build=2.0, shared=0.25)
    assert rec["events"] == [[2.5, 7.0], [3.0, 6.0]]
    assert rec["seconds"] == pytest.approx(3.5) and rec["solve_seconds"] == 1.5
    assert rec["shared_seconds"] == 0.25
