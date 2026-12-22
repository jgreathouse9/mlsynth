"""PANGEO's search past the column limit logs its counters while it runs (CLAUDE.md invariant 10).

:func:`mlsynth.utils.pangeo_helpers.streamed.solve_streamed` takes ``verbose`` (False by default). Off, it emits
nothing and starts no thread. On, besides a line per column-generation round and a line as each stage ends, it logs
the running search's progress counters (:func:`.cover.new_progress`) every ``columns.LOG_INTERVAL`` seconds from the
exact path's watch thread (:class:`.columns._Watch`), each line naming its stage: the quick search, the proof search,
POPMUSIC (whose counters are a subproblem tree's) and the certificate. Without the counters, a certificate over 1.1
million surviving groups ran for 31 minutes and logged nothing. The log changes nothing the solve returns.
"""
from __future__ import annotations

import logging
import threading
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, set_join, streamed
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning

Q = 2
NAME = columns.__name__
#: A quick search and a proof both stopped by their caps, so POPMUSIC and the certificate run.
CAPPED = dict(search_node_limit=2, popmusic_node_limit=10 ** 5, certify_node_limit=10 ** 6)
STAGES = ["quick search", "proof search", "POPMUSIC", "certificate"]


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _seed_start(Y, n):
    pool = columns.score_columns(np.arange(n), Y, Q)
    return pool.candidates([columns.column_index(g, n) for g in columns.seed_partition(n)])


def _solve(n, seed, **kw):
    Y = _panel(seed, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        return streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), **kw)


def _watchers():
    return [t for t in threading.enumerate() if t.name == columns.LOG_THREAD and t.is_alive()]


def _members(chosen):
    return sorted(sorted(int(u) for u in g["members"]) for g in chosen)


def _record_stages(monkeypatch):
    seen = []
    real = columns._Watch.begin

    def begin(self, stage, subproblems=False):
        seen.append((stage, subproblems))
        return real(self, stage, subproblems=subproblems)

    monkeypatch.setattr(columns._Watch, "begin", begin)
    return seen


# --- smoke --------------------------------------------------------------------------------------------------------

def test_the_counters_are_logged_while_the_quick_search_runs(monkeypatch, caplog):
    """A quick search that waits until the thread has logged its counters: the line comes from another thread while
    the search runs, not after it, and names the stage."""
    monkeypatch.setattr(columns, "LOG_INTERVAL", 0.001)
    seen = threading.Event()

    class Seen(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("quick search: 123 nodes"):
                seen.set()

    real = columns._search

    def slow(pool, root, k, Q, node_limit, progress=None, gap=(0.0, 0.0)):
        assert progress is not None                    # verbose supplies an array when the caller passes none
        progress[cover.P_NODES] = 123
        progress[cover.P_TOTAL] += 123
        assert seen.wait(10.0), "no progress line while the quick search ran"
        progress[cover.P_TOTAL] -= 123
        return real(pool, root, k, Q, node_limit, progress=progress, gap=gap)

    monkeypatch.setattr(columns, "_search", slow)
    h = Seen()
    columns.logger.addHandler(h)
    try:
        with caplog.at_level(logging.INFO, logger=NAME):
            _solve(10, 4, verbose=True)
    finally:
        columns.logger.removeHandler(h)
    assert seen.is_set() and not _watchers()


# --- unit: the stages, the thread, the array ------------------------------------------------------------------------

def test_each_search_stage_is_named_in_the_order_it_runs(monkeypatch):
    """A quick search and a proof stopped by their caps: the watch is told the quick search, the proof search,
    POPMUSIC and the certificate, in that order, with only POPMUSIC's counters a subproblem tree's."""
    seen = _record_stages(monkeypatch)
    _, d = _solve(12, 11, verbose=True, **CAPPED)
    assert d["certify_rounds"] >= 1 and d["popmusic_nodes"] >= 0
    assert seen == [(s, s == "POPMUSIC") for s in STAGES]


def test_a_stage_is_named_before_its_search_places_a_group(monkeypatch):
    """Each search sees its own stage's name on the watch when it starts: a line logged during it is labelled with
    the stage that is running, not the one before."""
    current = {}
    real = columns._Watch.begin

    def begin(self, stage, subproblems=False):
        current["stage"] = stage
        return real(self, stage, subproblems=subproblems)

    monkeypatch.setattr(columns._Watch, "begin", begin)
    during = []

    def spy(name, fn):
        def wrapped(*a, **kw):
            during.append((name, current.get("stage")))
            return fn(*a, **kw)
        return wrapped

    monkeypatch.setattr(columns, "_search", spy("quick search", columns._search))
    monkeypatch.setattr(columns, "_search_from", spy("proof search", columns._search_from))
    monkeypatch.setattr(streamed.popmusic, "improve", spy("POPMUSIC", streamed.popmusic.improve))
    monkeypatch.setattr(columns, "_certify", spy("certificate", columns._certify))
    _solve(12, 11, verbose=True, **CAPPED)
    assert during == [(s, s) for s in STAGES]


def test_verbose_false_starts_no_thread_and_logs_nothing(monkeypatch, caplog):
    started = []
    monkeypatch.setattr(columns._Watch, "start", lambda self: started.append(self))
    with caplog.at_level(logging.DEBUG):
        _solve(12, 11, **CAPPED)
    assert started == [] and not _watchers()
    assert not [r for r in caplog.records if r.name in (NAME, streamed.__name__)]


def test_the_thread_stops_when_a_search_raises(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("a stage failed")

    monkeypatch.setattr(columns, "_search", boom)
    with pytest.raises(RuntimeError, match="a stage failed"):
        _solve(10, 4, verbose=True)
    assert not _watchers()


def test_the_callers_progress_array_is_the_one_logged_and_it_ends_at_the_nodes():
    prog = cover.new_progress()
    _, d = _solve(12, 11, progress=prog, verbose=True, **CAPPED)
    assert prog[cover.P_TOTAL] == d["search_nodes"] > 0


@pytest.mark.parametrize("verbose", [False, True])
def test_the_gap_warning_points_at_the_caller(verbose):
    """The certified-gap warning names the line that called the solve, with the log on or off."""
    n = 12
    Y = _panel(11, n)
    with pytest.warns(PangeoCertifiedGapWarning) as rec:
        streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), search_node_limit=2,
                                popmusic_node_limit=0, certify_node_limit=1, verbose=verbose)
    assert [w.filename for w in rec] == [__file__]


def test_verbose_sets_the_watch_logger_to_info_when_it_has_no_level():
    """The counters go through the exact path's logger: with no level set on it, the streamed solve sets INFO there
    too, so the lines are not dropped below the default WARNING."""
    old = columns.logger.level
    try:
        columns.logger.setLevel(logging.NOTSET)
        _solve(8, 2, verbose=True)
        assert columns.logger.level == logging.INFO
    finally:
        columns.logger.setLevel(old)
        for h in list(columns.logger.handlers):
            columns.logger.removeHandler(h)


# --- edge cases ---------------------------------------------------------------------------------------------------

def test_streamed_logs_the_set_joins_walks_when_verbose(monkeypatch, caplog):
    """Each query the set join answers logs its walk through the join's own logger: the root LP's bound in each
    round, then the cutoff's, whose walk also holds the survivors, whether or not the column limit lowers the cutoff;
    where a pass finds the cutoff, the survivors' own walk. All come before the survivors' stage line. Silent, the
    join logs none."""
    n = 8
    Y = _panel(2, n)

    def answers(**kw):
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), **kw)
        lines = [(r.name, r.getMessage()) for r in caplog.records]
        got = [i for i, (name, s) in enumerate(lines) if name == set_join.logger.name and "at or below" in s]
        stage = [i for i, (name, s) in enumerate(lines) if name == streamed.__name__ and s.startswith("survivors:")]
        assert not got or (len(stage) == 1 and got[-1] < stage[0])
        return len(got)

    sc = streamed.Scorer(np.arange(n), Y, Q)
    with caplog.at_level(logging.INFO):
        streamed.stream_root(sc, columns.min_groups(n, Q, 1), verbose=True)
    root = sum(1 for r in caplog.records if r.name == set_join.logger.name and "at or below" in r.getMessage())
    assert root >= 1
    assert answers(verbose=True) == root + 1
    assert answers(verbose=True, max_columns=40) == root + 1
    assert answers() == answers(max_columns=40) == 0
    monkeypatch.setattr(streamed, "_cutoff_joined", lambda *args: None)
    assert answers(verbose=True, max_columns=40) == root + 1 and answers(max_columns=40) == 0


def test_an_arm_the_quick_search_proves_names_no_later_stage(monkeypatch):
    monkeypatch.setattr(cover, "STREAMED_QUICK_LIMIT", 1_500_000)      # the quick search, on: 0 by default
    seen = _record_stages(monkeypatch)
    _, d = _solve(8, 2, verbose=True)
    assert d["search"] == "proved" and d["search_start"] == "staged"
    assert seen == [("quick search", False)]


def test_a_searched_start_names_the_proof_search_first(monkeypatch, caplog):
    """A start that is the start search's design already (``start_searched``) gets no second start search, so no
    quick search stage is named and none is logged: the proof search is the first stage."""
    seen = _record_stages(monkeypatch)
    with caplog.at_level(logging.INFO):
        _, d = _solve(8, 2, verbose=True, start_searched=True)
    assert seen == [("proof search", False)] and d["search"] == "proved"
    lines = [r.getMessage() for r in caplog.records if r.name == streamed.__name__]
    assert not any(s.startswith("quick search:") for s in lines)
    assert sum(s.startswith("proof search:") for s in lines) == 1
    said = [i for i, s in enumerate(lines) if s.startswith("start search: not run again")]
    assert len(said) == 1 and said[0] < [i for i, s in enumerate(lines) if s.startswith("proof search:")][0]


def test_a_searched_start_is_silent_by_default_and_says_nothing_of_a_stage_that_ran(caplog):
    """Silent, the solve of a searched start logs nothing; and the line that says the start search is not run again
    is logged only when it is not: with a quick budget turned back on, or no search budget at all, it is absent."""
    with caplog.at_level(logging.DEBUG):
        _solve(8, 2, start_searched=True)
    assert not [r for r in caplog.records if r.name in (streamed.__name__, NAME)]
    for kw in (dict(), dict(start_searched=True, search_node_limit=0, popmusic_node_limit=0, certify_node_limit=0)):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            _solve(8, 2, verbose=True, **kw)
        assert not any(r.getMessage().startswith("start search: not run again") for r in caplog.records)


def test_a_searched_starts_capped_proof_names_the_later_stages(monkeypatch):
    seen = _record_stages(monkeypatch)
    _, d = _solve(12, 11, verbose=True, start_searched=True, **CAPPED)
    assert seen == [(s, s == "POPMUSIC") for s in STAGES[1:]] and d["certify_rounds"] >= 1


def test_with_no_search_budget_only_popmusic_and_the_certificate_are_named(monkeypatch):
    seen = _record_stages(monkeypatch)
    _solve(12, 11, verbose=True, search_node_limit=0, popmusic_node_limit=10 ** 5, certify_node_limit=10 ** 6)
    assert seen == [("POPMUSIC", True), ("certificate", False)]


def test_survivors_that_hold_no_design_name_no_stage(monkeypatch):
    seen = _record_stages(monkeypatch)
    _, d = _solve(10, 5, verbose=True, max_columns=1)
    assert d["search"] == "no_survivor_design" and seen == [] and not _watchers()


def test_a_numpy_bool_is_a_bool(monkeypatch):
    seen = _record_stages(monkeypatch)
    _solve(8, 2, verbose=np.bool_(True))
    assert seen == [("quick search", False), ("proof search", False)]


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["yes", 1, 0, None, 1.0])
def test_a_verbose_that_is_not_a_bool_is_refused_by_name(bad):
    with pytest.raises(MlsynthConfigError, match="verbose must be True or False"):
        _solve(8, 2, verbose=bad)
    assert not _watchers()


def _read_only():
    a = cover.new_progress()
    a.flags.writeable = False
    return a


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize("bad", [lambda: np.zeros(2), lambda: np.zeros(cover.PROGRESS_SLOTS, dtype=np.float32),
                                 _read_only, lambda: [0.0] * cover.PROGRESS_SLOTS],
                         ids=["short", "float32", "read-only", "list"])
def test_a_progress_that_is_not_the_array_is_refused_before_the_thread_starts(monkeypatch, verbose, bad):
    """A wrong ``progress`` is refused by name before the watch thread exists, so no thread reads it."""
    started = []
    monkeypatch.setattr(columns._Watch, "start", lambda self: started.append(self))
    with pytest.raises(MlsynthConfigError, match="progress must be"):
        _solve(8, 2, progress=bad(), verbose=verbose)
    assert started == [] and not _watchers()


# --- property: the log changes nothing ------------------------------------------------------------------------------

@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(5, 12), search=st.sampled_from([0, 2, 10 ** 6]),
       pm=st.sampled_from([0, 10 ** 4]), cert=st.sampled_from([0, 10 ** 5]),
       cap=st.sampled_from([None, 40]), searched=st.booleans())
def test_the_log_changes_nothing_the_solve_returns(seed, n, search, pm, cert, cap, searched):
    kw = dict(search_node_limit=search, popmusic_node_limit=pm, certify_node_limit=cert, max_columns=cap,
              start_searched=searched)
    quiet, loud = _solve(n, seed, **kw), _solve(n, seed, verbose=True, **kw)
    assert _members(quiet[0]) == _members(loud[0])
    for key in ("objective_value", "objective_upper", "dual_bound", "status", "search", "search_nodes",
                "search_start", "certify_rounds", "popmusic_nodes", "cutoff"):
        assert quiet[1].get(key) == loud[1].get(key), key
    assert not _watchers()
