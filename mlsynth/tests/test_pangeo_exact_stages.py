"""By default neither exact path searches past its start search before the proof. :func:`columns.solve_exact` runs no
quick search past the start design and no window search: the proof runs from the start design after POPMUSIC. The
streamed solver (:func:`streamed.solve_streamed`) runs its start search alone as well (``cover.STREAMED_QUICK_LIMIT``
is 0): its proof runs from the better of that search's design and the start design it is given. When the cutoff,
lowered to fit ``max_columns``, cuts a group of that start design, the quick search keeps its old budget
(``cover.STREAMED_CUT_START_LIMIT``): the start search may then leave the proof nothing to start from. The caps stay the
switches. A start said to be the start search's design already (``start_searched``, the side-means start) and kept by
the cutoff goes to the proof with no second start search. The measurements behind the defaults are in :mod:`.cover`'s
docstring."""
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


def _failing_start_search(monkeypatch):
    """The start search made to end without a design, as it does on the seasonal arms of 52 to 60 markets at Q = 3
    and on five of the six Trimmed Match windows."""
    real = cover.start_design
    monkeypatch.setattr(cover, "start_design", lambda pool, root, k, Q, progress=None, rerank=None: replace(
        real(pool, root, k, Q, progress=progress, rerank=rerank), rows=np.zeros(0, dtype=np.int64), status="node_limit"))


def _start_survives(start, pool, n, Q):
    """Whether every group of ``start`` is in the survivors' pool, by the pool's rows of the complete pool."""
    full = columns._start_rows(start, np.arange(n), Q, columns.min_groups(n, Q, 1))
    if not len(pool):
        return False
    hit = np.searchsorted(pool.full_rows, full)
    return bool(np.all(hit < len(pool))) and bool(np.all(pool.full_rows[np.minimum(hit, len(pool) - 1)] == full))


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


def test_a_streamed_start_the_cutoff_cuts_keeps_the_old_quick_budget():
    assert cover.STREAMED_CUT_START_LIMIT == 1_500_000


def test_a_streamed_start_the_cutoff_cuts_gets_the_quick_search(monkeypatch):
    """With ``max_columns`` low enough that the lowered cutoff cuts a group of the given start (checked here), the
    quick search runs with the cut start's budget, and the arm keeps the design and bound it had before the default
    changed."""
    n, Q, cap = 12, 3, 83
    Y = _panel(2, n)
    start = _start(Y, n, Q)
    pools = []
    real = streamed.survivors
    monkeypatch.setattr(streamed, "survivors", lambda *a: pools.append(real(*a)) or pools[-1])
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=cap)
    assert not _start_survives(start, pools[-1][0], n, Q)
    assert calls == dict(quick=[1_500_000], window=0)
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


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


# --- a start that is the start search's design already ------------------------------------------------------------

def _start_searches(monkeypatch):
    """Counts the start searches (:func:`.cover.start_design`) a solve runs."""
    seen = []
    real = cover.start_design

    def counted(*a, **kw):
        seen.append(1)
        return real(*a, **kw)
    monkeypatch.setattr(cover, "start_design", counted)
    return seen


def test_smoke_a_searched_start_goes_to_the_proof_with_no_second_start_search(monkeypatch):
    """``start_searched`` states that the given start is the start search's design already, as the estimator states
    of the side-means start. While the cutoff keeps that start, the start search is not run again over the survivors:
    the proof starts from the start and proves the optimum."""
    n, Q = 12, 3
    Y = _panel(2, n)
    calls, searches = _spy(monkeypatch), _start_searches(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=True)
    assert calls == dict(quick=[], window=0) and searches == []
    assert d["status"] == "optimal" and d["search"] == "proved" and d["search_start"] == "start_design"
    assert _close(_cost(chosen), _optimum(np.arange(n), Y, Q))
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n))


def test_a_start_not_said_to_be_searched_gets_the_start_search_once(monkeypatch):
    """The default: a start of any other origin (the automatic strata's design, a caller's) gets the start search
    over the survivors, once."""
    n, Q = 12, 3
    Y = _panel(2, n)
    calls, searches = _spy(monkeypatch), _start_searches(monkeypatch)
    _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=False)
    assert calls == dict(quick=[0], window=0) and searches == [1]
    assert d["search_start"] == "quick_design" and d["status"] == "optimal"


def test_a_searched_starts_nodes_and_work_are_the_proofs_alone(monkeypatch):
    """With no start search before the proof, the nodes and the work reported are the proof's."""
    n, Q = 12, 3
    Y = _panel(2, n)
    proofs = []
    real = columns._search_from
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: proofs.append(real(*a, **kw)) or proofs[-1])
    _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=True)
    (proof,) = proofs
    assert d["search_nodes"] == proof["nodes"] > 0 and d["node_count"] == float(proof["nodes"])
    assert d["proof_work"] == d["search_work"] == proof["work"] > 0


def test_a_searched_start_the_cutoff_cuts_keeps_the_start_search(monkeypatch):
    """A start the lowered cutoff cuts (checked here) cannot start the proof, searched or not: the start search runs
    over the survivors with the cut start's budget, and the arm keeps its proved optimum."""
    n, Q, cap = 12, 3, 83
    Y = _panel(2, n)
    start = _start(Y, n, Q)
    pools = []
    real = streamed.survivors
    monkeypatch.setattr(streamed, "survivors", lambda *a: pools.append(real(*a)) or pools[-1])
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=cap, start_searched=True)
    assert not _start_survives(start, pools[-1][0], n, Q)
    assert calls == dict(quick=[1_500_000], window=0)
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


def test_a_cut_searched_start_keeps_the_start_search_with_its_switch_at_zero(monkeypatch):
    """What decides is whether the cutoff keeps the start, not the budget that applies: with the cut start's switch at
    0 the start search over the survivors is the one source of a design below the cutoff, and it runs."""
    n, Q = 12, 3
    Y = _panel(2, n)
    monkeypatch.setattr(cover, "STREAMED_CUT_START_LIMIT", 0)
    calls, searches = _spy(monkeypatch), _start_searches(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), max_columns=83,
                                        start_searched=True)
    assert calls == dict(quick=[0], window=0) and searches == [1]
    assert d["search_start"] == "quick_design" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


def test_the_streamed_cap_turned_back_on_searches_past_a_searched_start(monkeypatch):
    """The cap stays the switch: set, the quick search runs with its budget for a searched start as well."""
    n, Q = 12, 3
    Y = _panel(2, n)
    monkeypatch.setattr(cover, "STREAMED_QUICK_LIMIT", 1_500_000)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=True)
    assert calls == dict(quick=[1_500_000], window=0)
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


def test_a_searched_starts_proof_stopped_at_its_limit_is_what_search_reports(monkeypatch):
    """With no start search before it, the proof's own status is what ``search`` reports when no later stage runs: a
    proof stopped at its node limit reads ``node_limit`` (it read the start search's status before), and the design
    returned is never above the start, with a bound at or below the optimum."""
    n, Q = 12, 3
    Y = _panel(2, n)
    start = _start(Y, n, Q)
    calls = _spy(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, start_searched=True,
                                            search_node_limit=2, popmusic_node_limit=0, certify_node_limit=0)
    opt = _optimum(np.arange(n), Y, Q)
    assert calls == dict(quick=[], window=0)
    assert d["search"] == "node_limit" and d["status"] == "certified_gap" and d["search_start"] == "start_design"
    assert d["search_nodes"] > 0 and d["second_search"] is not None
    assert opt - 1e-9 <= _cost(chosen) <= _cost(start) + 1e-9 and float(d["dual_bound"]) <= opt + 1e-9


def test_a_searched_starts_stopped_proof_is_followed_by_the_certificate(monkeypatch):
    """A proof stopped at its limit hands on to POPMUSIC and the certificate as before, and ``search`` then reports
    the certificate's outcome."""
    n, Q = 12, 3
    Y = _panel(2, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=True,
                                            search_node_limit=2)
    assert d["search"] in ("proved", "certified") and d["certify_rounds"] >= 1
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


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
    monkeypatch.setattr(cover, "start_design", lambda pool, root, k, Q, progress=None, rerank=None: replace(
        real(pool, root, k, Q, progress=progress, rerank=rerank), rows=np.zeros(0, dtype=np.int64), status="node_limit"))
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
    monkeypatch.setattr(cover, "start_design", lambda pool, root, k, Q, progress=None, rerank=None: replace(
        real(pool, root, k, Q, progress=progress, rerank=rerank), rows=np.zeros(0, dtype=np.int64), status="node_limit"))
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q))
    assert calls["quick"] == [0]
    assert d["search_start"] == "start_design" and d["status"] == "optimal" and d["search"] == "proved"
    assert _close(_cost(chosen), _optimum(np.arange(n), Y, Q))


def test_a_cut_streamed_start_and_a_start_search_with_no_design_still_reach_the_proof(monkeypatch):
    """The case the cut start's budget is for. The lowered cutoff cuts the given start and the start search ends
    without a design, so only the quick search can hand the proof a design. With the start search alone this arm
    ended at the given start, the seed partition, with no proof; with the budget the quick search finds the optimum
    and the proof closes it."""
    n, Q = 12, 3
    Y = _panel(2, n)
    start = _start(Y, n, Q)
    _failing_start_search(monkeypatch)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=83)
    assert calls["quick"] == [1_500_000]
    assert d["search"] == "proved" and d["status"] == "optimal" and d["search_start"] in ("quick_design", "staged")
    opt = _optimum(np.arange(n), Y, Q)
    assert _close(_cost(chosen), opt) and _cost(chosen) < _cost(start)


def test_a_cut_streamed_starts_quick_search_is_capped_by_the_search_limit(monkeypatch):
    n, Q = 12, 3
    Y = _panel(2, n)
    calls = _spy(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), max_columns=83, search_node_limit=5)
    assert calls["quick"] == [5]


def test_a_cut_streamed_start_with_the_switch_at_zero_ends_at_the_given_start(monkeypatch):
    """The switch at 0 is the start search alone for a cut start as well: with no design from it the arm ends at the
    given start, reported as having no survivor design, with the root's bound."""
    n, Q = 12, 3
    Y = _panel(2, n)
    start = _start(Y, n, Q)
    _failing_start_search(monkeypatch)
    monkeypatch.setattr(cover, "STREAMED_CUT_START_LIMIT", 0)
    calls = _spy(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=83)
    assert calls["quick"] == [0] and d["search"] == "no_survivor_design"
    assert _close(_cost(chosen), _cost(start))


def test_the_smallest_streamed_arm_is_proved_with_the_quick_search_off(monkeypatch):
    n, Q = 4, 2
    Y = _panel(1, n)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q))
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))
    assert calls["window"] == 0 and calls["quick"] in ([], [0])


def test_the_smallest_streamed_arm_is_proved_from_a_searched_start(monkeypatch):
    n, Q = 4, 2
    Y = _panel(1, n)
    calls = _spy(monkeypatch)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=True)
    assert d["status"] == "optimal" and _close(_cost(chosen), _optimum(np.arange(n), Y, Q))
    assert calls == dict(quick=[], window=0)


def test_with_no_search_budget_a_searched_start_runs_no_search(monkeypatch):
    n, Q = 10, 2
    Y = _panel(3, n)
    start = _start(Y, n, Q)
    calls = _spy(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, start_searched=True,
                                            search_node_limit=0, popmusic_node_limit=0, certify_node_limit=0)
    assert calls == dict(quick=[], window=0) and d["search"] == "off" and d["search_nodes"] == 0
    assert d["search_start"] == "start_design" and _close(_cost(chosen), _cost(start))


def test_a_numpy_bool_says_the_start_was_searched(monkeypatch):
    n, Q = 10, 2
    Y = _panel(7, n)
    calls = _spy(monkeypatch)
    _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=np.bool_(True))
    assert calls == dict(quick=[], window=0) and d["status"] == "optimal"


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["yes", 1, 0, None, 1.0])
def test_a_start_searched_that_is_not_a_bool_raises_before_any_search(monkeypatch, bad):
    """``start_searched`` decides whether a search runs, so a value that is not a bool is refused by name before any
    search starts instead of being read for its truth."""
    n, Q = 10, 2
    Y = _panel(7, n)
    calls = _spy(monkeypatch)
    with pytest.raises(MlsynthConfigError, match="start_searched must be True or False"):
        streamed.solve_streamed(np.arange(n), Y, Q, start=_start(Y, n, Q), start_searched=bad)
    assert calls == dict(quick=[], window=0)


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


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 11), Q=st.integers(1, 3),
       cap=st.sampled_from([0, 1, 50, 1_500_000]), cut=st.sampled_from([0, 7, 1_500_000]),
       limit=st.sampled_from([None, 0, 3, -1, True, 2.5]), max_columns=st.sampled_from([None, 4, 25, 120]),
       fail=st.booleans(), searched=st.sampled_from([False, True, np.bool_(True), np.bool_(False), 1, 0, "yes", None]))
def test_the_streamed_cap_changes_the_path_not_the_optimum(seed, n, Q, cap, cut, limit, max_columns, fail, searched):
    """Over random arms, the streamed quick search's two caps (``cap`` while the given start survives the cutoff, 0 by
    default; ``cut`` once the lowered cutoff cuts it, 1.5 million by default), the search limit, the column limit, a
    start search that finds nothing, and a start said to be searched already or not. A ``start_searched`` that is not
    a bool raises, then an invalid limit, each by name and before any search starts. Valid ones ask the quick search,
    when any group survives and the limit is positive, for the lesser of the limit and the cap that applies, except
    for a searched start the cutoff keeps while its cap is 0, which gets no start search at all; the design is never
    above the start, its bound at or below the oracle's optimum, and with every group kept and no limit given the
    oracle's optimum, proved."""
    if Q == 1:
        n -= n % 2
    Y = _panel(seed, n)
    start = _start(Y, n, Q)
    seen, pools = [], []
    real, real_surv, real_start = columns._search, streamed.survivors, cover.start_design
    old = cover.STREAMED_QUICK_LIMIT, cover.STREAMED_CUT_START_LIMIT

    def spy(pool, root, k, Q_, node_limit, *a, **kw):
        seen.append(int(node_limit))
        return real(pool, root, k, Q_, node_limit, *a, **kw)

    def surv(*a):
        pools.append(real_surv(*a))
        return pools[-1]

    def nothing(pool, root, k, Q_, progress=None, rerank=None):
        return replace(real_start(pool, root, k, Q_, progress=progress, rerank=rerank), rows=np.zeros(0, dtype=np.int64),
                       status="node_limit")
    columns._search, streamed.survivors = spy, surv
    cover.STREAMED_QUICK_LIMIT, cover.STREAMED_CUT_START_LIMIT = cap, cut
    if fail:
        cover.start_design = nothing
    try:
        bad_flag = not isinstance(searched, (bool, np.bool_))
        if bad_flag or (limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0)):
            with pytest.raises(MlsynthConfigError, match="start_searched" if bad_flag else "search_node_limit"):
                streamed.solve_streamed(np.arange(n), Y, Q, start=start, search_node_limit=limit,
                                        max_columns=max_columns, start_searched=searched)
            assert seen == []
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
            chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, search_node_limit=limit,
                                                max_columns=max_columns, start_searched=searched)
    finally:
        columns._search, streamed.survivors, cover.start_design = real, real_surv, real_start
        cover.STREAMED_QUICK_LIMIT, cover.STREAMED_CUT_START_LIMIT = old
    opt = _optimum(np.arange(n), Y, Q)
    budget = cover.SEARCH_NODE_LIMIT if limit is None else limit
    pool = pools[-1][0]
    kept = _start_survives(start, pool, n, Q)
    applies = cap if kept else cut
    once = bool(searched) and kept and cap == 0         # the start search ran already: none over the survivors
    assert seen == ([min(applies, budget)] if budget > 0 and len(pool) and not once else [])
    tol = 1e-9 * max(1.0, abs(opt))
    assert _cost(chosen) <= _cost(start) + tol
    assert float(d["dual_bound"]) <= opt + tol and opt <= _cost(chosen) + tol
    if limit is None and max_columns is None:
        assert d["status"] == "optimal" and _close(_cost(chosen), opt)
