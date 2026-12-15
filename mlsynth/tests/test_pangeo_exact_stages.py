"""By default neither exact path searches past its start search before the proof. :func:`columns.solve_exact` runs no
quick search past the start design and no window search: the proof runs from the start design after POPMUSIC. The
streamed solver (:func:`streamed.solve_streamed`) runs its start search alone as well (``cover.STREAMED_QUICK_LIMIT``
is 0): its proof runs from the better of that search's design and the start design it is given. The caps stay the
switches. The measurements behind the defaults are in :mod:`.cover`'s docstring."""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, streamed
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning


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


def _start(Y, n, Q):
    """A start design for the streamed solver, far above the optimum: the seed partition (consecutive pairs, the last
    three markets together when n is odd), scored."""
    pool = columns.score_columns(np.arange(n), Y, Q)
    return pool.candidates([columns.column_index(g, n) for g in columns.seed_partition(n)])


def _cost(groups):
    return sum(float(g["score"]) for g in groups)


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


def test_smoke_the_default_streamed_path_proves_the_optimum_without_a_quick_search(monkeypatch):
    n, Q = 12, 3
    Y = _panel(2, n)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q))
    assert d["status"] == "optimal" and d["search"] == "proved"
    assert _close(_cost(chosen), _optimum(np.arange(n), Y, Q))
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n))
    assert calls == dict(quick=[0], window=0)


# --- unit ---------------------------------------------------------------------------------------------------------

def test_the_default_caps_are_off_for_both_paths():
    assert cover.SEARCH_QUICK_LIMIT == 0 and cover.WINDOW_NODE_LIMIT == 0
    assert cover.STREAMED_QUICK_LIMIT == 0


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
    """The streamed solver reads its own cap, 0, not the exact path's, set here to 7."""
    n, Q = 10, 2
    Y = _panel(7, n)
    start = columns.solve_exact(np.arange(n), Y, Q)[0]
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 7)
    calls = _spy(monkeypatch)
    streamed.solve_streamed(np.arange(n), Y, Q, start=start)
    assert calls["quick"] == [0] and calls["window"] == 0


def test_turning_the_streamed_cap_back_on_runs_the_quick_search(monkeypatch):
    """The cap stays the switch: set, the streamed solver searches that many nodes past its start search before the
    proof, as it did before the default changed, and proves the same optimum."""
    n, Q = 12, 3
    Y = _panel(2, n)
    monkeypatch.setattr(cover, "STREAMED_QUICK_LIMIT", 1_500_000)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q))
    assert calls == dict(quick=[1_500_000], window=0)
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


def test_a_streamed_quick_budget_turned_back_on_is_capped_by_the_search_limit(monkeypatch):
    n, Q = 10, 2
    Y = _panel(7, n)
    start = columns.solve_exact(np.arange(n), Y, Q)[0]
    monkeypatch.setattr(cover, "STREAMED_QUICK_LIMIT", 1_500_000)
    calls = _spy(monkeypatch)
    streamed.solve_streamed(np.arange(n), Y, Q, start=start, search_node_limit=5)
    assert calls["quick"] == [5]


def test_the_streamed_proof_starts_from_the_start_searchs_design_when_it_is_cheaper(monkeypatch):
    """With the quick search off the start search's design is all the stage hands on: from a start far above the
    optimum (the seed partition) the proof starts from that design (``quick_design``) and proves the optimum."""
    n, Q = 12, 3
    Y = _panel(2, n)
    start = _start(Y, n, Q)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start)
    assert calls["quick"] == [0]
    assert d["search_start"] == "quick_design" and d["status"] == "optimal"
    assert _cost(chosen) < _cost(start) and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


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


def test_a_streamed_start_search_with_no_design_leaves_the_proof_to_the_given_start(monkeypatch):
    """With the quick search off, a start search that ends without a design leaves the proof to start from the design
    the streamed solver was given: the case in which the quick search used to search every survivor with no cost to
    stay under."""
    n, Q = 12, 3
    Y = _panel(2, n)
    real = cover.start_design
    monkeypatch.setattr(cover, "start_design", lambda pool, root, k, Q, progress=None: replace(
        real(pool, root, k, Q, progress=progress), rows=np.zeros(0, dtype=np.int64), status="node_limit"))
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q))
    assert calls["quick"] == [0]
    assert d["search_start"] == "start_design" and d["status"] == "optimal" and d["search"] == "proved"
    assert _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


def test_the_smallest_streamed_arm_is_proved_with_the_quick_search_off(monkeypatch):
    n, Q = 4, 2
    Y = _panel(1, n)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q))
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))
    assert calls["window"] == 0 and calls["quick"] in ([], [0])


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("limit", [-1, True, 2.5, "5"])
def test_an_invalid_search_limit_raises_before_the_streamed_start_search(monkeypatch, limit):
    """The streamed solver checks its search limit before it runs anything: the error is raised, naming the limit, and
    no search starts."""
    n, Q = 10, 2
    Y = _panel(7, n)
    calls = _spy(monkeypatch)
    with pytest.raises(MlsynthConfigError, match="search_node_limit"):
        streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), search_node_limit=limit)
    assert calls == dict(quick=[], window=0)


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


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 11), Q=st.integers(1, 3),
       cap=st.sampled_from([0, 1, 50, 1_500_000]), limit=st.sampled_from([None, 0, 3, -1, True, 2.5]))
def test_the_streamed_cap_changes_the_path_not_the_optimum(seed, n, Q, cap, limit):
    """Over random arms, the streamed quick search's cap (0 by default; the switch on at the other values) and the
    search limit. An invalid limit raises before any search starts. A valid one asks the quick search for the lesser
    of the cap and the limit (no quick search at a limit of 0), returns a design never above the start with a bound at
    or below the oracle's optimum, and with no limit given the oracle's optimum, proved."""
    if Q == 1:
        n -= n % 2
    Y = _panel(seed, n)
    start = _start(Y, n, Q)
    seen = []
    real, old = columns._search, cover.STREAMED_QUICK_LIMIT

    def spy(pool, root, k, Q_, node_limit, *a, **kw):
        seen.append(int(node_limit))
        return real(pool, root, k, Q_, node_limit, *a, **kw)
    columns._search, cover.STREAMED_QUICK_LIMIT = spy, cap
    try:
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            with pytest.raises(MlsynthConfigError, match="search_node_limit"):
                streamed.solve_streamed(np.arange(n), Y, Q, start=start, search_node_limit=limit)
            assert seen == []
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, search_node_limit=limit)
    finally:
        columns._search, cover.STREAMED_QUICK_LIMIT = real, old
    opt = _optimum(np.arange(n), Y, Q)
    budget = cover.SEARCH_NODE_LIMIT if limit is None else limit
    assert seen == ([min(cap, budget)] if budget > 0 else [])
    tol = 1e-9 * max(1.0, abs(opt))
    assert _cost(chosen) <= _cost(start) + tol
    assert float(d["dual_bound"]) <= opt + tol and opt <= _cost(chosen) + tol
    if limit is None:
        assert d["status"] == "optimal" and _close(_cost(chosen), opt)
