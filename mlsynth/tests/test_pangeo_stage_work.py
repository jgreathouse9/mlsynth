"""Work limits on PANGEO's tree stages: the proof, POPMUSIC and the certificate.

The volume tree counts its work in group visits and stops at a work limit (:mod:`.vtree`,
``test_pangeo_vtree_work.py``). Each stage that runs it takes a limit of its own beside its node limit, shared by the
trees it runs, and stops at whichever comes first: the proof (:func:`.columns._search_from`, ``search_work_limit``),
POPMUSIC (:func:`.popmusic.improve`, ``popmusic_work_limit``) and the certificate's rounds (:func:`.columns._certify`,
``certify_work_limit``). A stage's trees are deterministic and each starts with the stage's remaining limits, so a
stage stopped by its work limit is the stage stopped by a node limit at the node count it reached, field for field;
the tests hold the stages to that. None is no work limit, the library's default; the estimator's defaults are in
:mod:`.config`.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, popmusic, streamed, vtree
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport

_BAD = [-1, 1.5, float("inf"), True, "100", np.float64(3.0)]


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


class _Spy:
    """Records each tree a stage runs: its node limit, its work limit and its result."""

    def __init__(self, set_attr):
        self.calls, real = [], vtree.search

        def tree(*a, **kw):
            out = real(*a, **kw)
            self.calls.append(dict(nodes=int(a[5]), work_limit=kw.get("work_limit"), out=out))
            return out
        set_attr(vtree, "search", tree)


def _record_stages(monkeypatch):
    """Records the work limit each call of the proof, the certificate and POPMUSIC receives, by stage."""
    seen = {}

    def wrap(name, real):
        def call(*a, **kw):
            seen.setdefault(name, []).append(kw.get("work_limit"))
            return real(*a, **kw)
        return call
    monkeypatch.setattr(columns, "_search_from", wrap("search", columns._search_from))
    monkeypatch.setattr(columns, "_certify", wrap("certify", columns._certify))
    monkeypatch.setattr(popmusic, "improve", wrap("popmusic", popmusic.improve))
    return seen


def _same_certify(a, b):
    """``a`` (stopped by work) and ``b`` (stopped by nodes) proved the same. A tree's root is bounded before its
    first node, so the stage stopped by work may have started one more tree, which placed no node."""
    assert a["search"] == b["search"] and a["nodes"] == b["nodes"]
    assert np.array_equal(np.sort(a["rows"]), np.sort(b["rows"]))
    assert a["lower"] == b["lower"] and a["cutoff"] == b["cutoff"]
    assert a["rounds"] - b["rounds"] in (0, 1)


def _same_popmusic(a, b):
    """As :func:`_same_certify`, for POPMUSIC's design and counts; before that tree, POPMUSIC stopped by work may
    also have passed over clusters it had searched, into later passes."""
    assert np.array_equal(np.sort(a["rows"]), np.sort(b["rows"])) and a["upper"] == b["upper"]
    assert a["nodes"] == b["nodes"] and a["improved"] == b["improved"]
    assert a["subproblems"] - b["subproblems"] in (0, 1) and a["passes"] >= b["passes"]


def _popmusic(seed, n, Q, node_limit, **kw):
    Y, pool, k, root = _arm(seed, n, Q)
    rows, _ = _seed_design(pool, n)
    paths = Y - Y.mean(axis=1, keepdims=True)
    return popmusic.improve(pool, root, k, Q, rows, paths, node_limit, alpha=4, delta=2, sub_limit=10**6, **kw)


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_smoke_each_stage_reports_its_work():
    """Smoke: on a 12-unit Q = 2 arm the proof, POPMUSIC and the certificate each report a positive work count, and
    a limit far above it changes nothing."""
    n, Q = 12, 2
    Y, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    a = columns._search_from(pool, root, k, Q, 10**8, z_up, rows)
    b = columns._search_from(pool, root, k, Q, 10**8, z_up, rows, work_limit=10**15)
    assert a["work"] > 0 and a["work"] == b["work"] and a["search"] == b["search"] == "proved"
    c = columns._certify(pool, root, k, Q, z_up, rows, 10**8)
    d = columns._certify(pool, root, k, Q, z_up, rows, 10**8, work_limit=10**15)
    assert c["work"] > 0 and c["work"] == d["work"]
    _same_certify(c, d)
    e, f = _popmusic(3, n, Q, 10**8), _popmusic(3, n, Q, 10**8, work_limit=10**15)
    assert e["work"] > 0 and e["work"] == f["work"]
    _same_popmusic(e, f)


# --- unit: the certificate -----------------------------------------------------------------------------------------

def test_certify_gives_each_round_what_the_earlier_ones_left(monkeypatch):
    """Each round's tree gets the work limit less the work of the rounds before it, and the reported work is their
    sum."""
    monkeypatch.setattr(cover, "CERTIFY_CLOSING", 0.0)      # the budget is counted for the rounds alone
    n, Q = 12, 2
    _, pool, k, root = _arm(6, n, Q)
    rows, z_up = _seed_design(pool, n)
    full = columns._certify(pool, root, k, Q, z_up, rows, 10**8)
    W = full["work"] * 3 // 4
    spy = _Spy(monkeypatch.setattr)
    out = columns._certify(pool, root, k, Q, z_up, rows, 10**8, work_limit=W)
    used = 0
    for call in spy.calls:
        assert call["work_limit"] == W - used
        used += int(call["out"].work)
    assert out["work"] == used and out["rounds"] == len(spy.calls) and len(spy.calls) >= 3


def test_certify_without_a_work_limit_passes_none_to_its_trees(monkeypatch):
    n, Q = 10, 2
    _, pool, k, root = _arm(4, n, Q)
    rows, z_up = _seed_design(pool, n)
    spy = _Spy(monkeypatch.setattr)
    columns._certify(pool, root, k, Q, z_up, rows, 10**8)
    assert spy.calls and all(c["work_limit"] is None for c in spy.calls)


def test_certify_stopped_by_work_is_certify_stopped_by_nodes_where_it_stopped():
    n, Q = 12, 2
    _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    full = columns._certify(pool, root, k, Q, z_up, rows, 10**8)
    a = columns._certify(pool, root, k, Q, z_up, rows, 10**8, work_limit=full["work"] // 2)
    assert a["search"] == "node_limit" and a["nodes"] < full["nodes"]
    _same_certify(a, columns._certify(pool, root, k, Q, z_up, rows, a["nodes"]))


# --- unit: the proof -----------------------------------------------------------------------------------------------

def test_search_from_passes_its_work_limit_to_the_tree(monkeypatch):
    n, Q = 12, 2
    _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    spy = _Spy(monkeypatch.setattr)
    out = columns._search_from(pool, root, k, Q, 10**8, z_up, rows, work_limit=12345)
    assert [c["work_limit"] for c in spy.calls] == [12345] and out["work"] == spy.calls[0]["out"].work


def test_search_from_stopped_by_work_is_stopped_by_nodes_where_it_stopped():
    n, Q = 12, 2
    _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    full = columns._search_from(pool, root, k, Q, 10**8, z_up, rows)
    a = columns._search_from(pool, root, k, Q, 10**8, z_up, rows, work_limit=full["work"] // 2)
    b = columns._search_from(pool, root, k, Q, a["nodes"], z_up, rows)
    assert a["search"] == b["search"] == "node_limit" and a["nodes"] == b["nodes"] < full["nodes"]
    assert np.array_equal(np.sort(a["rows"]), np.sort(b["rows"])) and a["lower"] == b["lower"]
    assert a["work"] == b["work"]


# --- unit: POPMUSIC ------------------------------------------------------------------------------------------------

def test_popmusic_gives_each_tree_what_the_earlier_ones_left(monkeypatch):
    n, Q = 14, 2
    full = _popmusic(5, n, Q, 10**8)
    W = full["work"] // 2
    spy = _Spy(monkeypatch.setattr)
    out = _popmusic(5, n, Q, 10**8, work_limit=W)
    used = 0
    for call in spy.calls:
        assert call["work_limit"] == W - used
        used += int(call["out"].work)
    assert out["work"] == used and out["subproblems"] == len(spy.calls)


def test_popmusic_stopped_by_work_is_popmusic_stopped_by_nodes_where_it_stopped():
    n, Q = 14, 2
    full = _popmusic(5, n, Q, 10**8)
    a = _popmusic(5, n, Q, 10**8, work_limit=full["work"] // 2)
    assert a["nodes"] < full["nodes"]
    _same_popmusic(a, _popmusic(5, n, Q, a["nodes"]))


# --- unit: the entry points and their report -----------------------------------------------------------------------

def test_solve_exact_hands_each_stage_its_work_limit(monkeypatch):
    """solve_exact gives the proof, POPMUSIC and the certificate their work limits and reports each stage's work,
    their total in ``search_work`` and on the report."""
    n, Q = 14, 3
    Y, _, _, _ = _arm(2, n, Q)
    seen = _record_stages(monkeypatch)
    monkeypatch.setattr(cover, "VOLUME_NODE_LIMIT", 1)
    _, d = columns.solve_exact(np.arange(n), Y, Q, search_work_limit=10**12, certify_work_limit=10**13,
                               popmusic_work_limit=10**14)
    assert set(seen["search"]) == {10**12} and set(seen["certify"]) == {10**13}
    assert set(seen["popmusic"]) == {10**14}
    stages = ("proof_work", "certify_work", "popmusic_work", "start_popmusic_work")
    assert d["search_work"] == sum(d.get(key, 0) for key in stages)
    assert d["certify_work"] > 0 and MipSolveReport.from_diagnostics(d).search_work == d["search_work"]


def test_popmusic_on_a_capped_proofs_design_gets_the_work_limit(monkeypatch):
    """POPMUSIC on a capped proof's design is handed the work limit. The start search held the proof's start, so
    this is POPMUSIC's one run. At 14 units POPMUSIC's default cluster holds the whole arm, so its trees may make
    no visits; the limit it is handed is what this pins."""
    n, Q = 14, 3
    Y, pool, _, _ = _arm(2, n, Q)
    seed_rows, _ = _seed_design(pool, n)
    real_search, real_improve, limits = columns._search_from, popmusic.improve, []

    def capped(*a, **kw):
        return {**real_search(*a, **kw), "search": "node_limit", "rows": seed_rows}

    def improve(*a, **kw):
        limits.append(kw.get("work_limit"))
        return real_improve(*a, **kw)
    monkeypatch.setattr(columns, "_search_from", capped)
    monkeypatch.setattr(popmusic, "improve", improve)
    _, d = columns.solve_exact(np.arange(n), Y, Q, search_node_limit=1, popmusic_work_limit=10**14)
    assert limits == [10**14]
    assert "start_popmusic_work" not in d and d["search_work"] >= d["popmusic_work"]


def test_popmusic_on_a_start_no_search_held_gets_the_work_limit_both_times(monkeypatch):
    """With no search holding a design, POPMUSIC improves the proof's start (the seed partition) first, and when
    the capped proof returns a design other than POPMUSIC's it runs again on that one, with the same work limit
    as the first time. The proof is held to report the seed design, so the second run happens."""
    n, Q = 14, 3
    Y, pool, _, _ = _arm(2, n, Q)
    seed_rows, _ = _seed_design(pool, n)
    monkeypatch.setattr(cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    real_search, real_improve, limits = columns._search_from, popmusic.improve, []

    def capped(*a, **kw):
        return {**real_search(*a, **kw), "search": "node_limit", "rows": seed_rows}

    def improve(*a, **kw):
        limits.append(kw.get("work_limit"))
        return real_improve(*a, **kw)
    monkeypatch.setattr(columns, "_search_from", capped)
    monkeypatch.setattr(popmusic, "improve", improve)
    _, d = columns.solve_exact(np.arange(n), Y, Q, popmusic_work_limit=10**14)
    assert d["search_start"] == "seed_design" and limits == [10**14, 10**14]
    assert "popmusic_work" in d and d["search_work"] >= d["popmusic_work"] + d["start_popmusic_work"]


def test_a_tight_certify_work_limit_returns_a_certified_gap():
    n, Q = 14, 3
    Y, _, _, _ = _arm(2, n, Q)
    _, full = columns.solve_exact(np.arange(n), Y, Q, search_node_limit=1)
    assert full["status"] == "optimal" and full["certify_work"] > 0
    with pytest.warns(Warning, match=r"certify_work_limit \(1 group visits\) ran out"):
        _, d = columns.solve_exact(np.arange(n), Y, Q, search_node_limit=1, certify_work_limit=1)
    assert d["search"] == "certified" and d["status"] == "certified_gap" and d["certify_work"] < full["certify_work"]


def test_solve_streamed_hands_each_stage_its_work_limit(monkeypatch):
    n, Q = 10, 2
    Y = _panel(7, n)
    pool = columns.score_columns(np.arange(n), Y, Q)
    rows, _ = _seed_design(pool, n)
    start = pool.candidates(rows)
    seen = _record_stages(monkeypatch)
    _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=10**6, search_node_limit=1,
                                   search_work_limit=10**12, popmusic_work_limit=10**14,
                                   certify_work_limit=10**13)
    assert {key: set(v) for key, v in seen.items()} == {"search": {10**12}, "popmusic": {10**14}, "certify": {10**13}}
    assert d["search_work"] == d["proof_work"] + d["popmusic_work"] + d["certify_work"] and d["search_work"] > 0


def test_the_report_has_no_work_when_no_tree_ran():
    d = dict(backend="highs", solver_name=None, status="optimal", presolve_retry=False, mip_rel_gap_requested=0.0,
             mip_abs_gap_requested=0.0, gap_enforced=True, objective_value=1.0, solve_seconds=0.1)
    assert MipSolveReport.from_diagnostics(d).search_work is None


# --- edge ----------------------------------------------------------------------------------------------------------

def test_a_zero_work_limit_runs_no_node_in_any_stage():
    n, Q = 12, 2
    _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    a = columns._search_from(pool, root, k, Q, 10**8, z_up, rows, work_limit=0)
    assert a["search"] == "node_limit" and a["nodes"] == 0 and a["work"] > 0      # the root alone
    assert np.array_equal(np.sort(a["rows"]), np.sort(rows))
    c = columns._certify(pool, root, k, Q, z_up, rows, 10**8, work_limit=0)
    _same_certify(c, columns._certify(pool, root, k, Q, z_up, rows, 0))
    assert c["work"] == 0 and c["rounds"] == 0
    p = _popmusic(3, n, Q, 10**8, work_limit=0)
    _same_popmusic(p, _popmusic(3, n, Q, 0))
    assert p["work"] == 0


def test_a_node_limit_tighter_than_the_work_limit_still_binds():
    n, Q = 12, 2
    _, pool, k, root = _arm(3, n, Q)
    rows, z_up = _seed_design(pool, n)
    a = columns._certify(pool, root, k, Q, z_up, rows, 5, work_limit=10**15)
    _same_certify(a, columns._certify(pool, root, k, Q, z_up, rows, 5))


# --- failure -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", _BAD)
def test_the_stages_refuse_a_bad_work_limit(bad):
    n, Q = 8, 2
    Y, pool, k, root = _arm(1, n, Q)
    rows, z_up = _seed_design(pool, n)
    with pytest.raises(MlsynthConfigError, match="work_limit"):
        columns._search_from(pool, root, k, Q, 10, z_up, rows, work_limit=bad)
    with pytest.raises(MlsynthConfigError, match="work_limit"):
        columns._certify(pool, root, k, Q, z_up, rows, 10, work_limit=bad)
    with pytest.raises(MlsynthConfigError, match="work_limit"):
        popmusic.improve(pool, root, k, Q, rows, Y - Y.mean(axis=1, keepdims=True), 10, work_limit=bad)


@pytest.mark.parametrize("name", ["search_work_limit", "certify_work_limit", "popmusic_work_limit"])
@pytest.mark.parametrize("bad", _BAD)
def test_the_entry_points_refuse_a_bad_work_limit_by_name(name, bad):
    n, Q = 8, 2
    Y = _panel(1, n)
    with pytest.raises(MlsynthConfigError, match=name):
        columns.solve_exact(np.arange(n), Y, Q, **{name: bad})
    pool = columns.score_columns(np.arange(n), Y, Q)
    start = pool.candidates(_seed_design(pool, n)[0])
    with pytest.raises(MlsynthConfigError, match=name):
        streamed.solve_streamed(np.arange(n), Y, Q, start=start, **{name: bad})


# --- properties ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rounds_alone():
    """No share of the limits kept for the closing search: what the two limits stop is then the same rounds."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(cover, "CERTIFY_CLOSING", 0.0)
        yield


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(8, 13), Q=st.integers(2, 3), frac=st.floats(0.0, 1.2))
@example(seed=432, n=11, Q=2, frac=1.125)
def test_property_certify_stopped_by_work_is_certify_stopped_by_nodes(rounds_alone, seed, n, Q, frac):
    """Property: over panels, sizes and limits, no certificate proves more than the optimum costs, and one a limit
    stopped proves at most what the finished proof does; and where the rounds took whole steps only (no round
    fitted to a budget and none declined, :func:`columns._fit_exponent`), it equals the certificate given the node
    count it reached, and a larger work limit never proves less. A fitted round is sized from the budget it is
    fitted to, so the two limits then place different rounds.

    Two certificates that both finish are compared with the optimum's exact upper cost, not with each other. A
    finished tree's bound is the rounded-down sum of its optimal leaf's lower costs in the order its path chose them
    (:func:`.vtree._low`), and rounds at other cutoffs reach that leaf by another path: on the pinned example the
    work-limited certificate fits two rounds and reports 12.76824415444972 where the unlimited one reports
    12.768244154449718, one unit in the last place apart, each below the design's exact lower cost."""
    if not columns.feasible(n, Q, 1):
        return
    _, pool, k, root = _arm(seed, n, Q)
    rows, z_up = _seed_design(pool, n)
    full = columns._certify(pool, root, k, Q, z_up, rows, 10**7)
    W = int(full["work"] * frac)
    a = columns._certify(pool, root, k, Q, z_up, rows, 10**7, work_limit=W)
    by_nodes = columns._certify(pool, root, k, Q, z_up, rows, a["nodes"])
    b = columns._certify(pool, root, k, Q, z_up, rows, 10**7, work_limit=W + 1 + W // 3)
    whole = lambda c: c["fitted"] == 0 and c["unfit"] is None                              # noqa: E731
    assert full["search"] == "proved"
    z = sum((Fraction(float(pool.cost_up[j])) for j in full["rows"]), Fraction(0))
    for c in (a, by_nodes, b):
        assert Fraction(c["lower"]) <= z, "a certificate's bound is above the optimum's exact upper cost"
        if c["search"] != "proved":
            assert c["lower"] <= full["lower"], "a certificate a limit stopped proves more than the finished proof"
    if whole(a) and whole(by_nodes):
        _same_certify(a, by_nodes)
    if whole(a) and whole(b):
        assert a["lower"] <= b["lower"] and a["nodes"] <= b["nodes"] and a["work"] <= b["work"]


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(10, 15), frac=st.floats(0.0, 1.2))
def test_property_popmusic_stopped_by_work_is_popmusic_stopped_by_nodes(seed, n, frac):
    full = _popmusic(seed, n, 2, 10**7)
    a = _popmusic(seed, n, 2, 10**7, work_limit=int(full["work"] * frac))
    _same_popmusic(a, _popmusic(seed, n, 2, a["nodes"]))
    assert a["upper"] >= full["upper"] or a["nodes"] == full["nodes"]


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(bad=st.one_of(st.integers(max_value=-1), st.floats(allow_nan=True), st.booleans(), st.text(max_size=3)))
def test_property_every_invalid_work_limit_is_refused(bad):
    n, Q = 8, 2
    _, pool, k, root = _arm(1, n, Q)
    rows, z_up = _seed_design(pool, n)
    with pytest.raises(MlsynthConfigError, match="work_limit"):
        columns._certify(pool, root, k, Q, z_up, rows, 10, work_limit=bad)


# --- the estimator's config ----------------------------------------------------------------------------------------

def _df(n=8, T=24, seed=0):
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
    return make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T, seed=seed)


_BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time")
_NAMES = ("search_work_limit", "certify_work_limit", "popmusic_work_limit")


def test_the_config_defaults_are_the_design_work_limits():
    from mlsynth.utils.pangeo_helpers import config as pconfig
    cfg = pconfig.PANGEOConfig(df=_df(), **_BASE)
    assert (cfg.search_work_limit, cfg.certify_work_limit, cfg.popmusic_work_limit) == (
        pconfig.DESIGN_SEARCH_WORK_LIMIT, pconfig.DESIGN_CERTIFY_WORK_LIMIT, pconfig.DESIGN_POPMUSIC_WORK_LIMIT)
    assert all(isinstance(v, int) and v > 0 for v in (cfg.search_work_limit, cfg.certify_work_limit,
                                                        cfg.popmusic_work_limit))


def test_the_estimator_passes_its_work_limits_to_the_exact_path(monkeypatch):
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers import config as pconfig, pipeline
    seen, real = [], columns.solve_exact

    def spy(*a, **kw):
        seen.append(tuple(kw.get(name) for name in _NAMES))
        return real(*a, **kw)
    monkeypatch.setattr(pipeline, "solve_exact", spy)
    PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2)).fit()
    PANGEO(dict(df=_df(), **_BASE, max_supergeo_size=2, search_work_limit=777, certify_work_limit=None,
                popmusic_work_limit=55)).fit()
    assert seen[0] == (pconfig.DESIGN_SEARCH_WORK_LIMIT, pconfig.DESIGN_CERTIFY_WORK_LIMIT,
                       pconfig.DESIGN_POPMUSIC_WORK_LIMIT)
    assert seen[-1] == (777, None, 55)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("bad", [-1, 2.5, True, "10"])
def test_the_config_refuses_a_bad_work_limit_by_name(name, bad):
    from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
    with pytest.raises(Exception, match=name):
        PANGEOConfig(df=_df(), **_BASE, **{name: bad})
