"""By default :func:`columns.solve_exact` runs no quick search past the start design and no window search: the proof
runs from the start design after POPMUSIC. The streamed solver's quick search keeps its own budget,
``cover.STREAMED_QUICK_LIMIT``. The measurement behind the defaults is in :mod:`.cover`'s docstring."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns, cover, streamed


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _optimum(idx, Y, Q):
    """The arm's optimum by the plain cover search over every group, run to its proof (the oracle of
    ``test_pangeo_first_window.py``); it shares no code with the stages chosen here."""
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(len(idx), Q, 1)
    res = cover.search(pool, columns.root_lp(pool, k), np.arange(len(pool)), k, Q, np.inf, 10**9)
    assert res.status == "proved"
    return float(pool.cost[res.rows].sum())


def _spy(monkeypatch, module=columns):
    """Records the node budget of every quick search ``module`` runs, and every window search."""
    calls = dict(quick=[], window=0)
    real_search, real_window = columns._search, columns._search_window

    def search(pool, root, k, Q, node_limit, *a, **kw):
        calls["quick"].append(int(node_limit))
        return real_search(pool, root, k, Q, node_limit, *a, **kw)

    def window(*a, **kw):
        calls["window"] += 1
        return real_window(*a, **kw)
    monkeypatch.setattr(columns, "_search", search)
    monkeypatch.setattr(columns, "_search_window", window)
    return calls


def _close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_the_default_exact_path_proves_the_optimum_from_the_start_design(monkeypatch):
    n, Q = 14, 3
    Y = _panel(2, n)
    calls = _spy(monkeypatch)
    chosen, d = columns.solve_exact(np.arange(n), Y, Q)
    assert d["status"] == "optimal" and d["search"] == "proved"
    assert _close(d["objective_value"], _optimum(np.arange(n), Y, Q))
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n))
    assert calls == dict(quick=[0], window=0)


# --- unit ---------------------------------------------------------------------------------------------------------

def test_the_default_caps_are_off_for_the_exact_path_and_kept_for_the_streamed_one():
    assert cover.SEARCH_QUICK_LIMIT == 0 and cover.WINDOW_NODE_LIMIT == 0
    assert cover.STREAMED_QUICK_LIMIT == 1_500_000


def test_the_window_search_is_reported_off_by_default():
    n, Q = 12, 2
    _, d = columns.solve_exact(np.arange(n), _panel(5, n), Q)
    assert d["window_search"] == "off"
    assert d["search_start"] in ("start_design", "quick_design", "staged")


def test_turning_the_caps_back_on_runs_both_stages(monkeypatch):
    """The caps stay the switches: set, the quick search gets its budget and a capped one is followed by the window
    search, as before the defaults changed."""
    n, Q = 14, 3
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 30)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 1_000)
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(np.arange(n), _panel(2, n), Q)
    assert calls["quick"] == [30] and calls["window"] == 1
    assert d["window_search"] != "off"


def test_the_streamed_quick_search_keeps_its_own_budget(monkeypatch):
    n, Q = 10, 2
    Y = _panel(7, n)
    start = columns.solve_exact(np.arange(n), Y, Q)[0]
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 7)
    calls = _spy(monkeypatch)
    streamed.solve_streamed(np.arange(n), Y, Q, start=start)
    assert calls["quick"] == [cover.STREAMED_QUICK_LIMIT] and calls["window"] == 0


def test_the_streamed_quick_budget_is_capped_by_the_search_limit(monkeypatch):
    n, Q = 10, 2
    Y = _panel(7, n)
    start = columns.solve_exact(np.arange(n), Y, Q)[0]
    calls = _spy(monkeypatch)
    streamed.solve_streamed(np.arange(n), Y, Q, start=start, search_node_limit=5)
    assert calls["quick"] == [5]


# --- edge cases ---------------------------------------------------------------------------------------------------

def test_the_smallest_arm_is_proved_with_both_stages_off(monkeypatch):
    n, Q = 4, 2
    Y = _panel(1, n)
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(np.arange(n), Y, Q)
    assert d["status"] == "optimal" and _close(d["objective_value"], _optimum(np.arange(n), Y, Q))
    assert calls["window"] == 0 and calls["quick"] in ([], [0])


def test_no_search_budget_runs_neither_stage(monkeypatch):
    n, Q = 10, 2
    calls = _spy(monkeypatch)
    _, d = columns.solve_exact(np.arange(n), _panel(3, n), Q, search_node_limit=0)
    assert calls == dict(quick=[], window=0) and d["search"] == "off"


def test_a_start_with_no_design_goes_to_the_mip_loop(monkeypatch):
    """With the quick search off, a start search that ends without a design leaves the proof to start from the
    first MIP's design, the path an arm took before when both searches held nothing."""
    n, Q = 14, 3
    Y = _panel(2, n)
    real = cover.start_design
    monkeypatch.setattr(cover, "start_design", lambda pool, root, k, Q, progress=None: replace(
        real(pool, root, k, Q, progress=progress), rows=np.zeros(0, dtype=np.int64), status="node_limit"))
    _, d = columns.solve_exact(np.arange(n), Y, Q)
    assert d["search_start"] == "first_mip" and d["mip_solves"] >= 1
    assert d["status"] == "optimal" and _close(d["objective_value"], _optimum(np.arange(n), Y, Q))


# --- property -----------------------------------------------------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12), Q=st.integers(1, 3))
def test_the_defaults_change_the_path_not_the_optimum(seed, n, Q):
    """Over random arms the default path returns the oracle's optimum, proved, and never runs the window search."""
    if Q == 1:
        n -= n % 2
    Y = _panel(seed, n)
    seen = []
    real = columns._search_window
    columns._search_window = lambda *a, **kw: seen.append(1) or real(*a, **kw)
    try:
        _, d = columns.solve_exact(np.arange(n), Y, Q)
    finally:
        columns._search_window = real
    assert d["status"] == "optimal" and not seen
    assert _close(d["objective_value"], _optimum(np.arange(n), Y, Q))
