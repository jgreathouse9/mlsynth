"""``search_threads``: the exact path's proof and certify rounds on the round schedule of :func:`.vtree.search`.

None, the default, runs the serial tree. An integer runs the proof (:func:`.columns._search_from`) and every certify
round (:func:`.columns._certify`) as deterministic rounds on that many threads (``test_pangeo_vtree_threads.py``),
so the design, its bound and every count are the same for every thread count. POPMUSIC's subproblem trees stay
serial. The option reaches the trees from :func:`.columns.solve_exact`, :func:`.streamed.solve_streamed` and the
estimator's config.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, popmusic, streamed, vtree

_BAD = [0, -1, 1.5, True, "2", float("inf")]
_COUNTS = ("search", "status", "objective_value", "dual_bound", "search_nodes", "search_work")


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q):
    Y, idx = _panel(seed, n), np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, 1)
    return Y, pool, k, columns.root_lp(pool, k)


def _seed_design(pool, n):
    rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    return rows, sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))


def _spy_trees(monkeypatch):
    """Records the ``threads`` every tree is run with."""
    seen, real = [], vtree.search

    def tree(*a, **kw):
        seen.append(kw.get("threads"))
        return real(*a, **kw)
    monkeypatch.setattr(vtree, "search", tree)
    return seen


def _record_stages(monkeypatch):
    """Records the ``threads`` each call of the proof, the certificate and POPMUSIC receives, by stage."""
    seen = {}

    def wrap(name, real):
        def call(*a, **kw):
            seen.setdefault(name, []).append(kw.get("threads", "absent"))
            return real(*a, **kw)
        return call
    monkeypatch.setattr(columns, "_search_from", wrap("search", columns._search_from))
    monkeypatch.setattr(columns, "_certify", wrap("certify", columns._certify))
    monkeypatch.setattr(popmusic, "improve", wrap("popmusic", popmusic.improve))
    return seen


def _groups(chosen):
    return sorted(tuple(sorted(int(u) for u in g["members"])) for g in chosen)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_smoke_the_exact_path_on_threads_proves_the_serial_optimum():
    n, Q = 16, 2
    Y = _panel(3, n)
    serial, ds = columns.solve_exact(np.arange(n), Y, Q)
    chosen, d = columns.solve_exact(np.arange(n), Y, Q, search_threads=2)
    assert d["status"] == ds["status"] == "optimal"
    assert abs(d["objective_value"] - ds["objective_value"]) <= 1e-9 * max(1.0, abs(ds["objective_value"]))
    assert sorted(int(u) for g in chosen for u in g["members"]) == list(range(n)) and len(serial) == len(chosen)


# --- unit ---------------------------------------------------------------------------------------------------------

def test_search_from_passes_its_threads_to_the_tree(monkeypatch):
    n, Q = 12, 2
    _, pool, k, root = _arm(4, n, Q)
    rows, z = _seed_design(pool, n)
    seen = _spy_trees(monkeypatch)
    columns._search_from(pool, root, k, Q, 10**6, z, rows)
    columns._search_from(pool, root, k, Q, 10**6, z, rows, threads=3)
    assert seen == [None, 3]


def test_certify_passes_its_threads_to_every_round(monkeypatch):
    n, Q = 14, 3
    _, pool, k, root = _arm(2, n, Q)
    rows, z = _seed_design(pool, n)
    seen = _spy_trees(monkeypatch)
    out = columns._certify(pool, root, k, Q, z, rows, 10**6, threads=2)
    assert out["rounds"] == len(seen) >= 1 and set(seen) == {2}
    del seen[:]
    columns._certify(pool, root, k, Q, z, rows, 10**6)
    assert set(seen) == {None}


def test_solve_exact_hands_the_proof_and_the_certificate_its_threads(monkeypatch):
    """The proof and the certify rounds get ``search_threads``; POPMUSIC's subproblem trees are not offered it."""
    n, Q = 14, 3
    Y, _, _, _ = _arm(2, n, Q)
    seen = _record_stages(monkeypatch)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    columns.solve_exact(np.arange(n), Y, Q, search_threads=2)
    assert set(seen["search"]) == {2} and set(seen["certify"]) == {2}
    assert set(seen["popmusic"]) == {"absent"}


def test_solve_exact_defaults_to_the_serial_tree(monkeypatch):
    n, Q = 14, 3
    Y, _, _, _ = _arm(2, n, Q)
    seen = _spy_trees(monkeypatch)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    columns.solve_exact(np.arange(n), Y, Q)
    assert seen and set(seen) == {None}


def test_solve_streamed_hands_the_proof_and_the_certificate_its_threads(monkeypatch):
    n, Q = 10, 2
    Y = _panel(7, n)
    pool = columns.score_columns(np.arange(n), Y, Q)
    rows, _ = _seed_design(pool, n)
    seen = _record_stages(monkeypatch)
    streamed.solve_streamed(np.arange(n), Y, Q, start=pool.candidates(rows), max_columns=10**6, search_node_limit=1,
                            search_threads=2)
    assert set(seen["search"]) == {2} and set(seen["certify"]) == {2} and set(seen["popmusic"]) == {"absent"}


def test_the_result_is_the_same_for_every_thread_count(monkeypatch):
    """Every count the solve reports, not only its design: the schedule is fixed before a round starts."""
    monkeypatch.setattr(vtree, "ROUND_TASKS", 3)
    monkeypatch.setattr(vtree, "ROUND_CAP", 4)
    n, Q = 16, 2
    Y = _panel(3, n)
    runs = [columns.solve_exact(np.arange(n), Y, Q, search_threads=th) for th in (1, 2, 5)]
    for chosen, d in runs[1:]:
        assert _groups(chosen) == _groups(runs[0][0])
        assert [d.get(key) for key in _COUNTS] == [runs[0][1].get(key) for key in _COUNTS]


# --- edge ---------------------------------------------------------------------------------------------------------

def test_a_stage_that_runs_no_tree_ignores_the_option():
    """Two markets and pairs: one group, nothing to search."""
    Y = _panel(0, 2)
    chosen, d = columns.solve_exact(np.arange(2), Y, 1, search_threads=4)
    assert _groups(chosen) == [(0, 1)] and d["status"] == "optimal"


def test_a_capped_proof_on_threads_is_certified(monkeypatch):
    monkeypatch.setattr(vtree, "ROUND_TASKS", 2)
    monkeypatch.setattr(vtree, "ROUND_CAP", 3)
    n, Q = 14, 3
    Y, _, _, _ = _arm(2, n, Q)
    _, full = columns.solve_exact(np.arange(n), Y, Q)
    _, d = columns.solve_exact(np.arange(n), Y, Q, search_node_limit=1, search_threads=2)
    assert d["status"] == "optimal" and d["certify_rounds"] >= 1
    assert abs(d["objective_value"] - full["objective_value"]) <= 1e-9 * max(1.0, abs(full["objective_value"]))


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", _BAD)
def test_the_entry_points_refuse_a_bad_thread_count_by_name(bad):
    n, Q = 8, 2
    Y = _panel(1, n)
    with pytest.raises(MlsynthConfigError, match="search_threads"):
        columns.solve_exact(np.arange(n), Y, Q, search_threads=bad)
    pool = columns.score_columns(np.arange(n), Y, Q)
    rows, _ = _seed_design(pool, n)
    with pytest.raises(MlsynthConfigError, match="search_threads"):
        streamed.solve_streamed(np.arange(n), Y, Q, start=pool.candidates(rows), search_threads=bad)


@pytest.mark.parametrize("bad", _BAD)
def test_the_stages_refuse_a_bad_thread_count(bad):
    n, Q = 8, 2
    _, pool, k, root = _arm(1, n, Q)
    rows, z = _seed_design(pool, n)
    with pytest.raises(MlsynthConfigError, match="threads"):
        columns._search_from(pool, root, k, Q, 10, z, rows, threads=bad)
    with pytest.raises(MlsynthConfigError, match="threads"):
        columns._certify(pool, root, k, Q, z, rows, 10, threads=bad)


def test_check_threads_returns_none_and_plain_ints():
    assert vtree.check_threads("x", None) is None
    out = vtree.check_threads("x", np.int64(3))
    assert out == 3 and type(out) is int


# --- properties ---------------------------------------------------------------------------------------------------

@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 20), n=st.sampled_from([8, 12, 16]), Q=st.sampled_from([1, 2, 3]),
       tasks=st.integers(1, 6), cap=st.integers(1, 30), threads=st.integers(1, 4),
       limit=st.sampled_from([None, 1, 50]))
def test_property_the_exact_path_on_threads_returns_the_serial_optimum(monkeypatch, seed, n, Q, tasks, cap, threads,
                                                                       limit):
    """Over panels, group sizes, schedules, thread counts and proof caps: the threaded path ends optimal at the
    serial path's cost, and equals itself on one thread in every count."""
    monkeypatch.setattr(vtree, "ROUND_TASKS", tasks)
    monkeypatch.setattr(vtree, "ROUND_CAP", cap)
    Y = _panel(seed, n)
    _, ds = columns.solve_exact(np.arange(n), Y, Q)
    chosen, d = columns.solve_exact(np.arange(n), Y, Q, search_threads=threads, search_node_limit=limit)
    one, d1 = columns.solve_exact(np.arange(n), Y, Q, search_threads=1, search_node_limit=limit)
    assert d["status"] == ds["status"] == "optimal"
    assert abs(d["objective_value"] - ds["objective_value"]) <= 1e-9 * max(1.0, abs(ds["objective_value"]))
    assert _groups(chosen) == _groups(one) and [d.get(key) for key in _COUNTS] == [d1.get(key) for key in _COUNTS]


@settings(max_examples=40, deadline=None)
@given(bad=st.one_of(st.integers(max_value=0), st.floats(allow_nan=True), st.booleans(), st.text(max_size=3)))
def test_property_every_invalid_thread_count_is_refused(bad):
    with pytest.raises(MlsynthConfigError, match="search_threads"):
        vtree.check_threads("search_threads", bad)


# --- the estimator's config ----------------------------------------------------------------------------------------

def _df(n=8, T=24, seed=0):
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
    return make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T, seed=seed)


_BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time")


def test_the_config_defaults_to_the_serial_tree():
    from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
    assert PANGEOConfig(df=_df(), **_BASE).search_threads is None


def test_the_estimator_passes_its_threads_to_the_exact_path(monkeypatch):
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers import pipeline
    seen, real = [], columns.solve_exact

    def spy(*a, **kw):
        seen.append(kw.get("search_threads", "absent"))
        return real(*a, **kw)
    monkeypatch.setattr(pipeline, "solve_exact", spy)
    a = PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2)).fit()
    b = PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2, search_threads=2)).fit()
    assert seen[0] is None and seen[-1] == 2
    assert type(a) is type(b)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "2"])
def test_the_config_refuses_a_bad_thread_count_by_name(bad):
    from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
    with pytest.raises(Exception, match="search_threads"):
        PANGEOConfig(df=_df(), **_BASE, search_threads=bad)
