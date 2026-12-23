"""The stored exact path when its start search holds no design.

The search is capped at ``cover.START_NODE_LIMIT`` nodes a window, so it can end with no design on an arm that has
one. The path then took its start from a partition MIP solved to its optimum with no limit: at 120 markets, Q = 2
(``make_seasonal_sales_panel(120, T=42, seed=0)``) HiGHS had not returned from the MIP's 1,260 groups after 80
minutes, inside none of the arm's budgets. Two of forty panels at 80 markets did the same. The seed partition,
consecutive pairs, is a design of every arm the path admits, so the proof starts from it and no MIP runs."""
from __future__ import annotations

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns, cover, make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _optimum(Y, Q, **kw):
    """The arm's optimum by the plain cover search over every group, run to its proof."""
    pool = columns.score_columns(np.arange(len(Y)), Y, Q, **kw)
    k = columns.min_groups(len(Y), Q, 1)
    root = columns.root_lp(pool, k)
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 50_000_000)
    assert res.status == "proved"
    return math.fsum(float(pool.cost[j]) for j in res.rows)


def _empty_start(monkeypatch):
    real = cover.start_design
    monkeypatch.setattr(cover, "start_design", lambda *a, **kw: replace(
        real(*a, **kw), rows=np.zeros(0, dtype=np.int64), status="node_limit"))


def _no_mip(*a, **kw):
    raise AssertionError("a partition MIP was called for the proof's start")


def _covers(chosen, n):
    return sorted(int(u) for g in chosen for u in g["members"]) == list(range(n))


def test_an_eighty_market_arm_whose_start_search_is_empty_calls_no_mip():
    """The incident at 80 markets, no function replaced: seed 2 is one of the two panels in forty whose start search
    ends at its cap with no design."""
    n = 80
    df = make_seasonal_sales_panel(n, arms=("A",), T=42, seed=2)
    Y = df.pivot(index="unit", columns="time", values="sales").to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = columns.solve_exact(np.arange(n), Y, 2, solve=_no_mip, search_node_limit=1_000,
                                        popmusic_node_limit=20_000, certify_node_limit=1_000)
    assert _covers(chosen, n) and d["mip_solves"] == 0
    assert 0.0 < d["dual_bound"] <= d["objective_value"]
    seed_cost = columns.score_columns(np.arange(n), Y, 1).cost[
        [columns.column_index(g, n) for g in columns.seed_partition(n)]].sum()
    assert d["objective_value"] < seed_cost


@pytest.mark.parametrize("n, Q, min_pairs", [(14, 3, 1), (13, 2, 1), (9, 3, 4), (10, 2, 5)])
def test_the_proof_starts_from_the_seed_design_and_proves_the_optimum(monkeypatch, n, Q, min_pairs):
    _empty_start(monkeypatch)
    Y = _panel(2, n)
    chosen, d = columns.solve_exact(np.arange(n), Y, Q, min_pairs=min_pairs, solve=_no_mip)
    assert d["search_start"] == "seed_design" and d["status"] == "optimal" and d["mip_solves"] == 0
    assert _covers(chosen, n) and len(chosen) >= min_pairs
    if min_pairs == 1:
        assert d["objective_value"] == pytest.approx(_optimum(Y, Q), rel=1e-9)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 13), Q=st.integers(2, 3),
       budget=st.sampled_from([1, 50, 5_000_000]), pop=st.sampled_from([0, 1_000]), barred=st.booleans())
def test_no_budget_leaves_the_start_to_a_mip(seed, n, Q, budget, pop, barred):
    """Whatever the budgets, and with groups barred by borders: the arm is covered, no MIP is called, the lower
    bound is at most the optimum and the design at least it, and a proof returns the optimum."""
    Y = _panel(seed, n)
    rng = np.random.default_rng(seed + 1)
    B = np.triu(rng.random((n, n)) < 0.3, 1)
    kw = dict(borders=B | B.T) if barred else {}
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        _empty_start(mp)
        chosen, d = columns.solve_exact(np.arange(n), Y, Q, solve=_no_mip, search_node_limit=budget,
                                        popmusic_node_limit=pop, certify_node_limit=max(budget, 1), **kw)
    z = _optimum(Y, Q, **kw)
    tol = 1e-9 * max(1.0, abs(z))
    assert _covers(chosen, n) and d["mip_solves"] == 0
    assert d["dual_bound"] <= z + tol and d["objective_value"] >= z - tol
    if d["status"] == "optimal":
        assert d["objective_value"] <= z + tol


def test_a_start_search_that_holds_a_design_is_not_replaced_by_the_seed(monkeypatch):
    seen, real = [], columns._search_from

    def spy(pool, root, k, Q, limit, z, rows, **kw):
        seen.append(np.asarray(rows).tolist())
        return real(pool, root, k, Q, limit, z, rows, **kw)

    monkeypatch.setattr(columns, "_search_from", spy)
    _, d = columns.solve_exact(np.arange(14), _panel(2, 14), 3, popmusic_node_limit=0)
    assert d["search_start"] == "quick_design" and len(seen) == 1


def test_the_log_names_the_seed_design(monkeypatch, caplog):
    _empty_start(monkeypatch)
    with caplog.at_level("INFO", logger="mlsynth.utils.pangeo_helpers.columns"):
        columns.solve_exact(np.arange(12), _panel(3, 12), 2, solve=_no_mip, verbose=True)
    assert any("proof from the seed_design design" in r.getMessage() for r in caplog.records)
