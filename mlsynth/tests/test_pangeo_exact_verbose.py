"""PANGEO's exact path logs its progress on request (CLAUDE.md invariant 10).

:func:`mlsynth.utils.pangeo_helpers.columns.solve_exact` takes ``verbose`` (False by default). Off, it emits
nothing. On, it logs one line per stage as the stage ends (scoring, the root LP, the quick, window and proof
searches, POPMUSIC, the certificate, each MIP, and the result), and while a compiled search runs, a line of its
progress counters (:func:`.cover.new_progress`) every ``columns.LOG_INTERVAL`` seconds from a thread that reads
them: the searches release the GIL. The log changes nothing the solve returns. ``PANGEOConfig.verbose`` reaches it.
"""
from __future__ import annotations

import logging
import threading
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning

NAME = columns.__name__


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == NAME]


def _members(chosen):
    return sorted(sorted(int(u) for u in g["members"]) for g in chosen)


def _watchers():
    return [t for t in threading.enumerate() if t.name == columns.LOG_THREAD and t.is_alive()]


def _same(a, b):
    (c0, d0), (c1, d1) = a, b
    assert _members(c0) == _members(c1)
    for key in ("objective_value", "objective_upper", "dual_bound", "status", "search", "search_nodes",
                "mip_solves", "search_start"):
        assert d0.get(key) == d1.get(key), key


def _capped(monkeypatch):
    """A quick search and a proof both stopped by their caps, with the window search on (it is off by default): the
    window search, POPMUSIC and the certificate run."""
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 20_000_000)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)


def _no_design(monkeypatch):
    """No search holds a design (the start search has no nodes, the quick search one, the window search is off) and
    the proof stops at its cap: the proof's start is the seed partition, which POPMUSIC improves first."""
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_verbose_logs_and_returns_the_design_it_returns_silent(caplog):
    n, Q = 12, 2
    Y = _panel(0, n)
    silent = columns.solve_exact(np.arange(n), Y, Q)
    with caplog.at_level(logging.INFO, logger=NAME):
        loud = columns.solve_exact(np.arange(n), Y, Q, verbose=True)
    _same(silent, loud)
    text = "\n".join(_lines(caplog))
    assert "scored" in text and "root LP" in text and "result" in text
    assert not _watchers()


# --- silence ------------------------------------------------------------------------------------------------------

def test_the_exact_path_is_silent_by_default(caplog, capsys, monkeypatch):
    _capped(monkeypatch)
    n, Q = 14, 3
    with caplog.at_level(logging.DEBUG, logger=NAME):
        columns.solve_exact(np.arange(n), _panel(2, n), Q)
    assert _lines(caplog) == []
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""
    assert not _watchers()


def test_verbose_false_starts_no_thread(monkeypatch):
    started = []
    monkeypatch.setattr(columns._Watch, "start", lambda self: started.append(self))
    n = 10
    columns.solve_exact(np.arange(n), _panel(1, n), 2, verbose=False)
    assert started == []


# --- unit: the stage lines ----------------------------------------------------------------------------------------

def test_each_stage_logs_its_result_when_verbose(monkeypatch, caplog):
    _capped(monkeypatch)
    n, Q = 14, 3
    with caplog.at_level(logging.INFO, logger=NAME):
        _, d = columns.solve_exact(np.arange(n), _panel(2, n), Q, verbose=True)
    lines = _lines(caplog)
    text = "\n".join(lines)
    assert d["search"] == "proved" and d["certify_rounds"] >= 1
    for stage in ("scored", "root LP", "quick search", "window search", "proof from",
                  "POPMUSIC on the capped proof's design", "certificate"):
        assert stage in text, stage
    assert "POPMUSIC on the proof's start" not in text           # a search held the proof's start
    assert f"{d['certify_rounds']} rounds" in text
    assert lines[-1].startswith("result") and f"{d['objective_value']:.10g}" in lines[-1]
    assert f"{d['dual_bound']:.10g}" in lines[-1]


def test_the_stages_log_in_the_order_they_run(monkeypatch, caplog):
    _capped(monkeypatch)
    n, Q = 14, 3
    with caplog.at_level(logging.INFO, logger=NAME):
        columns.solve_exact(np.arange(n), _panel(2, n), Q, verbose=True)
    lines = [m for m in _lines(caplog) if "nodes/s" not in m]
    order = ["scored", "root LP", "quick search", "window search", "proof from",
             "POPMUSIC on the capped proof's design", "certificate", "result"]
    at = [next(i for i, m in enumerate(lines) if m.startswith(s)) for s in order]
    assert at == sorted(at)


def test_popmusic_on_a_start_no_search_held_logs_before_the_proof(monkeypatch, caplog):
    """With no search holding a design the proof's start is the seed partition: POPMUSIC on it logs its result,
    before the proof's line."""
    _no_design(monkeypatch)
    n, Q = 14, 3
    with caplog.at_level(logging.INFO, logger=NAME):
        _, d = columns.solve_exact(np.arange(n), _panel(2, n), Q, verbose=True)
    lines = [m for m in _lines(caplog) if "nodes/s" not in m]
    assert d["search_start"] == "seed_design"
    at = [next(i for i, m in enumerate(lines) if m.startswith(s))
          for s in ("POPMUSIC on the proof's start: ", "proof from the seed_design design")]
    assert at == sorted(at)
    assert f"{d['start_popmusic_start']:.10g} -> {d['start_popmusic_upper']:.10g}" in lines[at[0]]


def test_each_mip_logs_its_groups_and_value_when_verbose(caplog):
    n, Q = 10, 2
    with caplog.at_level(logging.INFO, logger=NAME):
        _, d = columns.solve_exact(np.arange(n), _panel(3, n), Q, search_node_limit=0, verbose=True)
    mips = [m for m in _lines(caplog) if m.startswith("MIP ")]
    assert d["mip_solves"] >= 1 and len(mips) == d["mip_solves"]
    assert mips[0].startswith("MIP 1 over ")
    assert f"{d['objective_value']:.10g}" in mips[-1]


def test_a_proof_from_the_seed_design_names_its_start(monkeypatch, caplog):
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    n, Q = 14, 3
    with caplog.at_level(logging.INFO, logger=NAME):
        _, d = columns.solve_exact(np.arange(n), _panel(13, n), Q, verbose=True)
    assert d["search_start"] == "seed_design"
    assert any(m.startswith("proof from the seed_design design") for m in _lines(caplog))


def test_a_certified_gap_is_logged_as_the_result(monkeypatch, caplog):
    _capped(monkeypatch)
    n, Q = 14, 3
    with caplog.at_level(logging.INFO, logger=NAME), pytest.warns(PangeoCertifiedGapWarning):
        _, d = columns.solve_exact(np.arange(n), _panel(2, n), Q, certify_node_limit=1, verbose=True)
    last = _lines(caplog)[-1]
    assert d["status"] == "certified_gap" and last.startswith("result") and "certified_gap" in last


def test_popmusic_on_the_capped_proofs_design_logs_its_counts(monkeypatch, caplog):
    """A capped proof that holds a design other than the one it started from runs POPMUSIC on that design; the
    line carries the start, the result, and the counts the diagnostics report."""
    _capped(monkeypatch)
    n, Q = 14, 3
    pool = columns.score_columns(np.arange(n), _panel(2, n), Q)
    seed_rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: dict(
        search="node_limit", rows=seed_rows, lower=0.0, nodes=0, work=0, kept=0, stage="volume", seconds=0.0))
    with caplog.at_level(logging.INFO, logger=NAME):
        _, d = columns.solve_exact(np.arange(n), _panel(2, n), Q, popmusic_node_limit=777, verbose=True)
    lines = [m for m in _lines(caplog) if m.startswith("POPMUSIC on the capped proof's design:")]
    assert len(lines) == 1
    assert f"{d['popmusic_passes']} passes" in lines[0] and f"{d['popmusic_nodes']} nodes" in lines[0]
    assert lines[0].split(": ")[1].startswith(f"{d['popmusic_start']:.10g} -> ")


# --- unit: the counters -------------------------------------------------------------------------------------------

def test_a_poll_logs_the_counters_once_per_change(caplog):
    prog = cover.new_progress()
    w = columns._Watch(prog, 10.0)
    w.begin("proof")
    with caplog.at_level(logging.INFO, logger=NAME):
        assert w.poll() is False                       # nothing placed yet
        prog[cover.P_NODES] = 5000
        prog[cover.P_TOTAL] = 5000
        prog[cover.P_INCUMBENT] = 12.5
        prog[cover.P_DEPTH] = 7
        prog[cover.P_ROOT_DONE] = 3
        prog[cover.P_ROOT_TOTAL] = 9
        prog[cover.P_LOWEST] = 10.25
        assert w.poll() is True
        assert w.poll() is False                       # unchanged
        prog[cover.P_NODES] = 6000
        prog[cover.P_TOTAL] = 6000
        assert w.poll() is True
    lines = _lines(caplog)
    assert len(lines) == 2
    line = lines[0]
    assert line.startswith("proof: 5,000 nodes") and "5,000 in all" in line and "nodes/s" in line
    assert "incumbent 12.5" in line and "lowest leaf 10.25" in line and "depth 7" in line
    assert "root branches 3/9" in line
    assert lines[1].startswith("proof: 6,000 nodes")


def test_a_poll_before_any_design_says_so(caplog):
    prog = cover.new_progress()
    w = columns._Watch(prog, 10.0)
    w.begin("quick search")
    prog[cover.P_NODES] = prog[cover.P_TOTAL] = 1
    with caplog.at_level(logging.INFO, logger=NAME):
        assert w.poll() is True
    line = _lines(caplog)[0]
    assert "no design yet" in line and "lowest leaf none" in line


def test_a_poll_in_a_subproblem_stage_names_the_subproblems_tree(caplog):
    """POPMUSIC's trees write their own incumbent into the array: a subproblem's, far below the design's. The line
    says whose counters it carries, and a later stage that searches the whole arm drops the label."""
    prog = cover.new_progress()
    w = columns._Watch(prog, 10.0)
    w.begin("POPMUSIC on the proof's start", subproblems=True)
    prog[cover.P_NODES] = prog[cover.P_TOTAL] = 40
    prog[cover.P_INCUMBENT] = 2.5
    with caplog.at_level(logging.INFO, logger=NAME):
        assert w.poll() is True
        w.begin("proof")
        prog[cover.P_NODES], prog[cover.P_TOTAL] = 5, 45
        assert w.poll() is True
    sub, whole = _lines(caplog)
    assert sub.startswith("POPMUSIC on the proof's start: subproblem 40 nodes, 40 in all")
    assert "subproblem incumbent 2.5" in sub
    assert whole.startswith("proof: 5 nodes, 45 in all") and "subproblem" not in whole


def test_a_subproblem_stage_with_no_design_yet_says_whose(caplog):
    prog = cover.new_progress()
    w = columns._Watch(prog, 10.0)
    w.begin("POPMUSIC on the capped proof's design", subproblems=True)
    prog[cover.P_NODES] = prog[cover.P_TOTAL] = 3
    with caplog.at_level(logging.INFO, logger=NAME):
        assert w.poll() is True
    assert "no subproblem design yet" in _lines(caplog)[0]


def test_only_the_popmusic_stages_are_begun_as_subproblem_stages(monkeypatch):
    """The solve marks the two POPMUSIC stages as running subproblem trees and no other stage. Both run when no
    search holds a design (POPMUSIC improves the seed partition first) and the capped proof returns a design other
    than POPMUSIC's (here the seed partition again)."""
    from mlsynth.utils.pangeo_helpers import popmusic
    _no_design(monkeypatch)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    n, Q = 14, 3
    pool = columns.score_columns(np.arange(n), _panel(2, n), Q)
    seed_rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: dict(
        search="node_limit", rows=seed_rows, lower=0.0, nodes=0, work=0, kept=0, stage="volume", seconds=0.0))
    seen = []
    real = columns._Watch.begin

    def begin(self, stage, subproblems=False):
        seen.append((stage, subproblems))
        return real(self, stage, subproblems=subproblems)
    monkeypatch.setattr(columns._Watch, "begin", begin)
    columns.solve_exact(np.arange(n), _panel(2, n), Q, verbose=True)
    marked = {s for s, sub in seen if sub}
    assert marked == {"POPMUSIC on the proof's start", "POPMUSIC on the capped proof's design"}
    assert all(not sub for s, sub in seen if not s.startswith("POPMUSIC"))


def test_a_new_stage_logs_nothing_until_it_places_a_group(caplog):
    prog = cover.new_progress()
    w = columns._Watch(prog, 10.0)
    w.begin("window search")
    prog[cover.P_NODES] = prog[cover.P_TOTAL] = 8
    with caplog.at_level(logging.INFO, logger=NAME):
        assert w.poll() is True
        w.begin("proof")
        assert w.poll() is False                       # the proof has placed nothing yet
    assert len(_lines(caplog)) == 1


def test_the_counters_are_logged_while_a_search_runs(monkeypatch, caplog):
    """A stage that waits until the thread has logged its counters: the line comes from another thread while the
    stage runs, not after it."""
    monkeypatch.setattr(columns, "LOG_INTERVAL", 0.001)
    seen = threading.Event()

    class Seen(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("quick search: 123 nodes"):
                seen.set()

    real = columns._search

    def slow(pool, root, k, Q, node_limit, progress=None, gap=(0.0, 0.0), cuts=None):
        assert progress is not None                    # verbose supplies an array when the caller passes none
        progress[cover.P_NODES] = 123
        progress[cover.P_TOTAL] += 123
        assert seen.wait(10.0), "no progress line while the stage ran"
        progress[cover.P_TOTAL] -= 123
        return real(pool, root, k, Q, node_limit, progress=progress, gap=gap, cuts=cuts)

    monkeypatch.setattr(columns, "_search", slow)
    h = Seen()
    columns.logger.addHandler(h)
    try:
        with caplog.at_level(logging.INFO, logger=NAME):
            columns.solve_exact(np.arange(10), _panel(4, 10), 2, verbose=True)
    finally:
        columns.logger.removeHandler(h)
    assert seen.is_set() and not _watchers()


def test_the_thread_stops_when_the_solve_raises(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("a stage failed")

    monkeypatch.setattr(columns, "_search", boom)
    with pytest.raises(RuntimeError, match="a stage failed"):
        columns.solve_exact(np.arange(10), _panel(4, 10), 2, verbose=True)
    assert not _watchers()


def test_the_callers_progress_array_is_the_one_logged_and_it_ends_at_the_nodes(caplog):
    prog = cover.new_progress()
    n = 12
    with caplog.at_level(logging.INFO, logger=NAME):
        _, d = columns.solve_exact(np.arange(n), _panel(5, n), 2, progress=prog, verbose=True)
    assert prog[cover.P_TOTAL] == d["search_nodes"] > 0


def test_verbose_sets_the_logger_to_info_when_it_has_no_level():
    old = columns.logger.level
    try:
        columns.logger.setLevel(logging.NOTSET)
        columns.solve_exact(np.arange(8), _panel(6, 8), 2, verbose=True)
        assert columns.logger.level == logging.INFO
    finally:
        columns.logger.setLevel(old)
        for h in list(columns.logger.handlers):
            columns.logger.removeHandler(h)


# --- edge cases ---------------------------------------------------------------------------------------------------

def test_a_numpy_bool_is_a_bool(caplog):
    with caplog.at_level(logging.INFO, logger=NAME):
        columns.solve_exact(np.arange(6), _panel(7, 6), 2, verbose=np.bool_(True))
    assert any(m.startswith("result") for m in _lines(caplog))


def test_an_arm_the_quick_search_proves_logs_no_later_stage(monkeypatch, caplog):
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1_500_000)            # off by default: given its former budget
    n = 6
    with caplog.at_level(logging.INFO, logger=NAME):
        _, d = columns.solve_exact(np.arange(n), _panel(8, n), 2, verbose=True)
    text = "\n".join(_lines(caplog))
    assert d["search_start"] == "staged"
    assert "quick search: proved" in text and "window search" not in text and "proof from" not in text


# --- failures -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["yes", 1, 0, None, 1.0])
def test_a_verbose_that_is_not_a_bool_is_refused_by_name(bad):
    with pytest.raises(MlsynthConfigError, match="verbose"):
        columns.solve_exact(np.arange(6), _panel(7, 6), 2, verbose=bad)


# --- property -----------------------------------------------------------------------------------------------------

@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow,
                                                                   HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12), Q=st.integers(1, 3), quick=st.sampled_from([1, 30, None]))
def test_the_log_changes_nothing_and_ends_with_one_result_line(caplog, monkeypatch, seed, n, Q, quick):
    if Q == 1:
        n -= n % 2                                     # pairs cover only an even arm
    if quick is not None:
        monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", quick)
        monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    Y = _panel(seed, n)
    caplog.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        silent = columns.solve_exact(np.arange(n), Y, Q)
        with caplog.at_level(logging.INFO, logger=NAME):
            loud = columns.solve_exact(np.arange(n), Y, Q, verbose=True)
    _same(silent, loud)
    lines = _lines(caplog)
    assert sum(m.startswith("result") for m in lines) == 1 and lines[-1].startswith("result")
    assert not _watchers()


# --- the pipeline -------------------------------------------------------------------------------------------------

from mlsynth import PANGEO                                                       # noqa: E402
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel               # noqa: E402

BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time")


def _fit(n, **kw):
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=24, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        return PANGEO(dict(df=df, **BASE, max_supergeo_size=2, compute_power=False, **kw)).fit()


def test_verbose_reaches_the_exact_path(caplog):
    with caplog.at_level(logging.INFO, logger=NAME):
        _fit(10, verbose=True)
    assert any(m.startswith("result") for m in _lines(caplog))


def test_the_pipeline_is_silent_by_default(caplog):
    with caplog.at_level(logging.DEBUG, logger=NAME):
        _fit(10)
    assert _lines(caplog) == []


def test_verbose_reaches_each_strata_solve(caplog):
    """With strata, each stratum's exact solve logs, and so does the search seeded with their design."""
    with caplog.at_level(logging.INFO, logger=NAME):
        _fit(12, verbose=True, max_stratum_size=6)
    assert sum(m.startswith("result") for m in _lines(caplog)) >= 3
