"""The resolution of a PANGEO design's cost, and the exact search stopped at it (roadmap phase 5g, item 2).

A design's neighbours are the designs one two-market swap away: a market of one group traded for a market of
another. The cost difference between the design and a neighbour is a sum over the estimation window's periods, so
the window's own variation gives it a standard error: each block of ``block`` consecutive periods is left out in turn,
every group refit on the periods left on the split it has on the whole window, and the spread of the B differences
so recomputed, scaled by (B - 1) / B, is the jackknife variance. The design's noise is the median of those standard
errors over the closest tenth of its neighbours (by the size of the difference). With ``noise_block`` set,
:func:`.columns.solve_exact` raises the search's absolute gap to two of them: a design that close to the optimum is
one the window cannot tell apart from it.

The oracle for a refit is :func:`.parallelism.split_cost` on the periods left, the cost the scorer's split has there.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from itertools import combinations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import columns, noise
from mlsynth.utils.pangeo_helpers.parallelism import split_cost
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport


def _panel(seed, n, T=24, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _rows(chosen, idx):
    pos = {int(u): p for p, u in enumerate(idx)}
    return [columns.column_index(sorted(pos[int(u)] for u in c["members"]), idx.size) for c in chosen]


def _design(seed, n=10, Q=2, T=24, **kw):
    Y, idx = _panel(seed, n, T), np.arange(n)
    pool = columns.score_columns(idx, Y, Q, **kw)
    chosen, _ = columns.solve_exact(idx, Y, Q, **kw)
    return Y, idx, pool, _rows(chosen, idx)


def _halves(pool, row, Y, u):
    pos = pool.members[row][pool.members[row] >= 0]
    mask = int(pool.side_a[row])
    ina = np.array([(mask >> p) & 1 for p in range(pos.size)], dtype=bool)
    rows = pool.unit_indices[pos]
    ua, ub = u[rows[ina]], u[rows[~ina]]
    return ua @ Y[rows[ina]] / ua.sum(), ub @ Y[rows[~ina]] / ub.sum()


def _refit(pool, row, Y, block, b, objective="ss_res", weights=None, u=None):
    """The group's split refit on the periods outside block b, by split_cost, scaled to the whole window."""
    T = Y.shape[1]
    u = np.ones(Y.shape[0]) if u is None else u
    keep = np.ones(T, dtype=bool)
    keep[b * block:(b + 1) * block] = False
    a, c = _halves(pool, row, Y, u)
    w = None if weights is None else weights[keep]
    s = split_cost(a[keep], c[keep], objective, w)
    if objective == "r2":
        return s
    if objective == "weighted":
        return s * weights.sum() / weights[keep].sum()
    return s * T / keep.sum()


def _brute_noise(pool, rows, Y, block, objective="ss_res", weights=None, u=None):
    """The noise by its definition, every neighbour built and refit by the oracle."""
    n, T = pool.unit_indices.size, Y.shape[1]
    B = T // block
    groups = [sorted(int(p) for p in pool.members[r][pool.members[r] >= 0]) for r in rows]
    D, SE = [], []
    for i, j in combinations(range(len(groups)), 2):
        for a in groups[i]:
            for b in groups[j]:
                gi = sorted([x for x in groups[i] if x != a] + [b])
                gj = sorted([x for x in groups[j] if x != b] + [a])
                ri, rj = columns.column_index(gi, n), columns.column_index(gj, n)
                D.append(pool.cost[ri] + pool.cost[rj] - pool.cost[rows[i]] - pool.cost[rows[j]])
                d = np.array([sum(sg * _refit(pool, r, Y, block, k, objective, weights, u)
                                  for sg, r in ((1, ri), (1, rj), (-1, rows[i]), (-1, rows[j]))) for k in range(B)])
                SE.append(math.sqrt((B - 1) / B * ((d - d.mean()) ** 2).sum()))
    if not D:
        return math.nan, 0
    near = np.argsort(np.abs(D), kind="stable")[:max(1, math.ceil(len(D) / 10))]
    return float(np.median(np.asarray(SE)[near])), len(D)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_a_design_has_a_finite_positive_noise():
    Y, idx, pool, rows = _design(0)
    nz = noise.design_noise(pool, rows, Y, 4)
    assert isinstance(nz, noise.DesignNoise)
    assert np.isfinite(nz.se) and nz.se > 0
    assert (nz.block, nz.blocks) == (4, 6)
    assert nz.neighbours > 0 and 1 <= nz.closest <= nz.neighbours


def test_the_exact_search_stops_at_the_noise_and_reports_it():
    Y, idx = _panel(3, 12), np.arange(12)
    chosen, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    assert d["noise_block"] == 4 and d["noise_blocks"] == 6
    assert np.isfinite(d["noise_se"]) and d["noise_se"] > 0
    assert d["noise_gap"] == pytest.approx(noise.NOISE_SES * d["noise_se"])
    rep = MipSolveReport.from_diagnostics(d)
    assert rep.noise_se == d["noise_se"] and rep.noise_gap == d["noise_gap"]
    assert len(chosen) >= 1


# --- unit: the refit, the swaps, the jackknife, the closest tenth ------------------------------------------------

@pytest.mark.parametrize("objective", ["ss_res", "r2", "weighted"])
@pytest.mark.parametrize("block", [1, 3, 5])
def test_each_refit_is_the_split_cost_on_the_periods_left(objective, block):
    """T = 24 is not a multiple of 5: the trailing periods are never left out and stay in every refit."""
    T = 24
    weights = 0.9 ** np.arange(T)[::-1] if objective == "weighted" else None
    Y, idx = _panel(1, 8, T), np.arange(8)
    u = np.random.default_rng(5).uniform(0.5, 2.0, 8)
    pool = columns.score_columns(idx, Y, 2, objective=objective, weights=weights, unit_weights=u)
    rows = np.arange(0, len(pool), 37)
    got = noise.refit_costs(pool, rows, Y, block, objective=objective, weights=weights, unit_weights=u)
    assert got.shape == (rows.size, T // block)
    want = np.array([[_refit(pool, r, Y, block, b, objective, weights, u) for b in range(T // block)]
                     for r in rows])
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_the_swaps_trade_one_market_between_two_groups():
    groups = [(0, 3), (1, 2, 5), (4, 6, 7, 8)]
    n = 9
    rows = [columns.column_index(g, n) for g in groups]
    sw = noise.swaps(rows, n)
    assert sw.shape == (2 * 3 + 2 * 4 + 3 * 4, 4)
    assert len({tuple(r) for r in sw.tolist()}) == sw.shape[0]
    pool = columns.score_columns(np.arange(n), _panel(0, n), 2)
    for oi, oj, ri, rj in sw:
        old = [set(pool.members[r][pool.members[r] >= 0].tolist()) for r in (oi, oj)]
        new = [set(pool.members[r][pool.members[r] >= 0].tolist()) for r in (ri, rj)]
        assert old[0] | old[1] == new[0] | new[1]
        assert (len(old[0]), len(old[1])) == (len(new[0]), len(new[1]))
        assert len(old[0] - new[0]) == 1 and len(old[1] - new[1]) == 1


def test_a_design_of_one_group_has_no_swaps():
    assert noise.swaps([columns.column_index((0, 1, 2, 3), 4)], 4).shape == (0, 4)


def test_the_jackknife_of_a_mean_is_its_standard_error():
    """Leaving out x_b, the mean of the rest; the jackknife standard error is then the sample's s / sqrt(B)."""
    x = np.random.default_rng(2).normal(size=9)
    loo = (x.sum() - x) / (x.size - 1)
    assert noise.jackknife_se(loo) == pytest.approx(x.std(ddof=1) / math.sqrt(x.size), rel=1e-12)


@pytest.mark.parametrize("objective", ["ss_res", "r2", "weighted"])
def test_the_noise_is_its_definition(objective):
    T = 24
    weights = 0.95 ** np.arange(T)[::-1] if objective == "weighted" else None
    Y, idx, pool, rows = _design(4, n=10, T=T, objective=objective, weights=weights)
    nz = noise.design_noise(pool, rows, Y, 4, objective=objective, weights=weights)
    se, count = _brute_noise(pool, rows, Y, 4, objective, weights)
    assert nz.neighbours == count
    assert nz.closest == max(1, math.ceil(count / 10))
    assert nz.se == pytest.approx(se, rel=1e-9)


def test_unit_weights_enter_the_noise():
    Y, idx, pool, rows = _design(6, n=10)
    u = np.random.default_rng(1).uniform(0.2, 5.0, 10)
    pool_u = columns.score_columns(idx, Y, 2, unit_weights=u)
    nz = noise.design_noise(pool_u, rows, Y, 4, unit_weights=u)
    se, _ = _brute_noise(pool_u, rows, Y, 4, u=u)
    assert nz.se == pytest.approx(se, rel=1e-9)
    assert nz.se != pytest.approx(noise.design_noise(pool, rows, Y, 4).se, rel=1e-6)


def test_the_noise_reads_the_arms_rows_of_the_panel():
    """The pool's markets are rows of the panel, as score_columns takes them: other rows are not read."""
    Y = _panel(7, 14)
    idx = np.arange(2, 12)
    pool = columns.score_columns(idx, Y, 2)
    chosen, _ = columns.solve_exact(idx, Y, 2)
    rows = _rows(chosen, idx)
    Y2 = Y.copy()
    Y2[[0, 1, 12, 13]] = 1e6
    assert noise.design_noise(pool, rows, Y2, 4).se == noise.design_noise(pool, rows, Y, 4).se


def test_the_order_of_the_designs_groups_does_not_move_the_noise():
    Y, idx, pool, rows = _design(8, n=12)
    assert noise.design_noise(pool, rows[::-1], Y, 3).se == pytest.approx(noise.design_noise(pool, rows, Y, 3).se,
                                                                          rel=1e-12)


def test_the_stop_raises_the_absolute_gap_to_two_noises_and_keeps_a_larger_one():
    Y, idx = _panel(3, 12), np.arange(12)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    se = d["noise_se"]
    _, big = columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=100 * se)
    assert big["noise_gap"] == 100 * se
    _, small = columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=se / 100)
    assert small["noise_gap"] == pytest.approx(2 * se)


def test_the_design_is_within_the_noise_gap_of_the_optimum():
    for seed in range(4):
        Y, idx = _panel(seed, 12), np.arange(12)
        _, d0 = columns.solve_exact(idx, Y, 2)
        _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
        assert d["objective_value"] >= d0["objective_value"] - 1e-9 * abs(d0["objective_value"])
        assert d["objective_value"] - d0["objective_value"] <= d["noise_gap"] * (1 + 1e-9)
        assert d["objective_upper"] - d["dual_bound"] <= d["noise_gap"] * (1 + 1e-9) + 1e-9 * d["objective_upper"]
        assert d["lagrangian_bound"] <= d["dual_bound"] <= d0["objective_value"] * (1 + 1e-12)


def test_the_stop_saves_nodes_when_the_noise_is_large():
    Y, idx = _panel(11, 14, T=16, levels=0.0), np.arange(14)
    _, d0 = columns.solve_exact(idx, Y, 2)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=2)
    assert d["search_nodes"] < d0["search_nodes"]


def test_without_the_stop_nothing_is_estimated():
    Y, idx = _panel(3, 12), np.arange(12)
    c0, d0 = columns.solve_exact(idx, Y, 2)
    assert not any(k.startswith("noise_") for k in d0)
    rep = MipSolveReport.from_diagnostics(d0)
    assert rep.noise_se is None and rep.noise_gap is None


def test_a_named_mip_backend_has_no_search_and_no_noise():
    Y, idx = _panel(3, 8), np.arange(8)
    _, d = columns.solve_exact(idx, Y, 2, backend="cvxpy", noise_block=4)
    assert "noise_se" not in d


def test_a_design_proved_before_the_proof_still_reports_its_noise():
    """An absolute gap far above the noise: the quick search proves its design before POPMUSIC and the proof, and
    the noise is estimated on that design for the report."""
    Y, idx = _panel(3, 12), np.arange(12)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=1e9)
    assert d["search_start"] == "staged" and "start_popmusic_nodes" not in d
    assert np.isfinite(d["noise_se"]) and d["noise_gap"] == 1e9


def test_with_the_search_off_no_noise_is_reported():
    """The noise stops a search: a design the MIP alone solved, with no search, carries none."""
    Y, idx = _panel(3, 10), np.arange(10)
    _, off = columns.solve_exact(idx, Y, 2, noise_block=4, search_node_limit=0)
    assert off["search"] == "off" and off["mip_solves"] >= 1 and "noise_se" not in off


def test_the_proof_from_the_first_mips_design_stops_at_its_noise(monkeypatch):
    """The quick search holding no design and the first MIP held to one group and the seed groups: the first MIP's
    design, improved by POPMUSIC, starts the proof, and the proof stops at that design's noise."""
    Y, idx = _panel(5, 12), np.arange(12)
    _, d0 = columns.solve_exact(idx, Y, 2)
    monkeypatch.setattr(columns, "_search", lambda *a, **k: dict(search="node_limit", rows=np.zeros(0, np.int64),
                                                               lower=None, nodes=0, kept=0, seconds=0.0))
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=3)
    assert "second_search" in d and "start_popmusic_nodes" in d
    assert np.isfinite(d["noise_se"]) and d["noise_gap"] == pytest.approx(2 * d["noise_se"])
    # The proof closed the noise's gap and no more: its own bound, the target, is under the root bound, which the
    # report carries, and an exact proof would have reported the optimum.
    assert d["objective_upper"] - d["noise_gap"] < d["lagrangian_bound"] == d["dual_bound"] < d0["objective_value"]
    assert d0["objective_value"] * (1 - 1e-12) <= d["objective_value"] <= d0["objective_value"] + d["noise_gap"]


def test_the_certificate_stops_at_the_noise_too(monkeypatch):
    """A proof capped at one node: the certify rounds run, and close the gap the noise set. On the root LP alone:
    with its odd-set cuts this arm's proof ends at its root, and no certificate runs."""
    Y, idx = _panel(1, 16), np.arange(16)
    seen, real = [], columns._certify

    def rec(*a, **kw):
        seen.append(kw["gap"])
        return real(*a, **kw)
    monkeypatch.setattr(columns, "_certify", rec)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=12, search_node_limit=1, popmusic_node_limit=0,
                               odd_set_cuts=False)
    assert d["certify_nodes"] > 0 and seen == [(0.0, d["noise_gap"])]
    assert np.isfinite(d["noise_se"]) and d["noise_gap"] == pytest.approx(2 * d["noise_se"])


def test_the_noise_is_the_improved_starts(monkeypatch):
    """The noise is estimated on the design POPMUSIC returned on the proof's start, the design the proof starts
    from, not on the start itself. The quick search holds no design, so the start is the seed pairs, which
    POPMUSIC improves."""
    from mlsynth.utils.pangeo_helpers import popmusic
    Y, idx = _panel(2, 20), np.arange(20)                 # POPMUSIC has no subproblem to solve on a smaller arm
    seed = np.array([columns.column_index(g, 20) for g in columns.seed_partition(20)], dtype=np.int64)
    monkeypatch.setattr(columns, "_search", lambda *a, **k: dict(search="node_limit", rows=np.zeros(0, np.int64),
                                                               lower=None, nodes=0, kept=0, seconds=0.0))
    out, rows_in = [], []
    real_pm, real_nz = popmusic.improve, noise.design_noise
    monkeypatch.setattr(popmusic, "improve", lambda *a, **k: out.append(real_pm(*a, **k)) or out[-1])
    monkeypatch.setattr(noise, "design_noise", lambda pool, rows, *a, **k: rows_in.append(
        sorted(np.asarray(rows).tolist())) or real_nz(pool, rows, *a, **k))
    columns.solve_exact(idx, Y, 2, noise_block=4)
    assert out[0]["improved"] and sorted(np.asarray(out[0]["rows"]).tolist()) != sorted(seed.tolist())
    assert rows_in[0] == sorted(np.asarray(out[0]["rows"]).tolist())


def test_the_noise_is_the_searchs_design_when_the_proof_starts_from_it(monkeypatch):
    """A search holds a design: the proof starts from it with no POPMUSIC before, and the noise is estimated on
    that design, the one the proof starts from."""
    from mlsynth.utils.pangeo_helpers import popmusic
    Y, idx = _panel(2, 20), np.arange(20)
    held, order, starts = [], [], []
    real_q, real_pm, real_nz, real_proof = columns._search, popmusic.improve, noise.design_noise, columns._search_from
    monkeypatch.setattr(columns, "_search", lambda *a, **k: held.append(real_q(*a, **k)) or held[-1])
    monkeypatch.setattr(popmusic, "improve", lambda *a, **k: order.append("popmusic") or real_pm(*a, **k))
    monkeypatch.setattr(noise, "design_noise", lambda pool, rows, *a, **k: order.append(
        ("noise", sorted(np.asarray(rows).tolist()))) or real_nz(pool, rows, *a, **k))
    monkeypatch.setattr(columns, "_search_from", lambda pl, rt, kk, q, limit, z_up, rows, **kw: starts.append(
        sorted(np.asarray(rows).tolist())) or order.append("proof") or real_proof(pl, rt, kk, q, limit, z_up, rows,
                                                                                    **kw))
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    quick = sorted(np.asarray(held[0]["rows"]).tolist())
    assert quick and d["search_start"] == "quick_design"
    assert order[0] == ("noise", quick) and order[1] == "proof" and starts[0] == quick


def test_the_strata_designs_stop_at_their_noise_too(monkeypatch):
    """Every exact solve the pipeline makes, the strata's and the arm's, is given the block."""
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, pipeline, prepare_pangeo_inputs, run_pangeo
    calls, real = [], pipeline.solve_exact

    def rec(*a, **kw):
        calls.append(kw.get("noise_block"))
        return real(*a, **kw)
    monkeypatch.setattr(pipeline, "solve_exact", rec)
    df = make_seasonal_sales_panel(units_per_arm=12, arms=("A",), T=30, seed=1)
    inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    run_pangeo(inp, max_supergeo_size=2, compute_power=False, max_stratum_size=6, noise_stop_block=3)
    assert len(calls) >= 3 and set(calls) == {3}


@pytest.mark.parametrize("call", [dict(), dict(max_supergeo_size=2, compute_q_sweep=True)],
                         ids=["automatic-q", "audit-sweep-beside-a-fixed-q"])
def test_every_q_the_pipeline_designs_stops_at_its_noise(call, monkeypatch):
    """Automatic Q designs each candidate Q, and the audit sweep beside a fixed Q does too: each exact solve is
    given the block."""
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, pipeline, prepare_pangeo_inputs, run_pangeo
    calls, real = [], pipeline.solve_exact

    def rec(*a, **kw):
        calls.append(kw.get("noise_block"))
        return real(*a, **kw)
    monkeypatch.setattr(pipeline, "solve_exact", rec)
    df = make_seasonal_sales_panel(units_per_arm=8, arms=("A",), T=24, seed=0)
    inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    run_pangeo(inp, compute_power=False, noise_stop_block=3, **call)
    assert len(calls) >= 2 and set(calls) == {3}


def test_a_poor_designs_noise_reads_its_closest_neighbours_by_size():
    """Pairs in the seed order: many neighbours are cheaper (D < 0), and the closest are by |D|, not D."""
    Y, idx = _panel(6, 10), np.arange(10)
    pool = columns.score_columns(idx, Y, 2)
    rows = [columns.column_index(g, 10) for g in columns.seed_partition(10)]
    sw = noise.swaps(rows, 10)
    D = pool.cost[sw[:, 2]] + pool.cost[sw[:, 3]] - pool.cost[sw[:, 0]] - pool.cost[sw[:, 1]]
    assert (D < 0).any() and (D > 0).any()
    se, count = _brute_noise(pool, rows, Y, 4)
    assert noise.design_noise(pool, rows, Y, 4).se == pytest.approx(se, rel=1e-9)


def test_the_log_names_the_noise(caplog):
    Y, idx = _panel(3, 10), np.arange(10)
    with caplog.at_level("INFO", logger=columns.logger.name):
        columns.solve_exact(idx, Y, 2, noise_block=4, verbose=True)
    assert any(r.getMessage().startswith("noise:") for r in caplog.records)


# --- edge cases ---------------------------------------------------------------------------------------------------

def test_one_group_has_no_neighbours_and_the_gap_stays():
    Y, idx = _panel(0, 4), np.arange(4)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=0.5)
    assert d["noise_neighbours"] == 0 and math.isnan(d["noise_se"])
    assert d["noise_gap"] == 0.5


def test_a_block_that_leaves_no_weight_gives_no_noise():
    """All the weight in the first block: leaving it out leaves a refit with no weight, so there is no estimate,
    and the search keeps the gap asked for."""
    T = 24
    w = np.zeros(T)
    w[:4] = 1.0
    Y, idx = _panel(2, 10, T), np.arange(10)
    pool = columns.score_columns(idx, Y, 2, objective="weighted", weights=w)
    rows = [columns.column_index(g, 10) for g in [(0, 1), (2, 3), (4, 5, 6, 7), (8, 9)]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(noise.design_noise(pool, rows, Y, 4, objective="weighted", weights=w).se)
        _, d = columns.solve_exact(idx, Y, 2, objective="weighted", weights=w, noise_block=4)
    assert math.isnan(d["noise_se"]) and d["noise_gap"] == 0.0


def test_two_blocks_are_enough():
    Y, idx, pool, rows = _design(5, n=8, T=10)
    nz = noise.design_noise(pool, rows, Y, 5)
    assert nz.blocks == 2 and np.isfinite(nz.se)


def test_parallel_markets_have_zero_noise_and_the_search_is_exact():
    """Every market the same path plus its own level: every split costs 0, so does every refit."""
    base = np.random.default_rng(0).normal(size=12).cumsum()
    Y = base + np.arange(8)[:, None] * 3.0
    _, d0 = columns.solve_exact(np.arange(8), Y, 2)
    _, d = columns.solve_exact(np.arange(8), Y, 2, noise_block=3)
    assert d["noise_se"] == pytest.approx(0.0, abs=1e-12)
    assert d["objective_value"] == pytest.approx(d0["objective_value"], abs=1e-12)


def test_covariates_add_a_constant_the_jackknife_drops():
    """The covariate term does not vary with the periods, so a refit leaves it out: the noise of a design depends on
    the paths alone, once the neighbours' differences fix which ones are closest."""
    Y, idx = _panel(9, 10), np.arange(10)
    cov = np.random.default_rng(3).normal(size=(10, 2))
    pool = columns.score_columns(idx, Y, 2, cov=cov, cov_scales=np.ones(2))
    rows = np.arange(0, len(pool), 53)
    np.testing.assert_allclose(noise.refit_costs(pool, rows, Y, 4),
                               [[_refit(pool, r, Y, 4, b) for b in range(6)] for r in rows], rtol=1e-10)


# --- failures -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("block", [0, -1, 1.5, "4", True, np.float64(4.0), None])
def test_a_block_that_is_not_a_positive_integer_is_refused(block):
    Y, idx, pool, rows = _design(0, n=8)
    with pytest.raises(MlsynthConfigError, match="noise_block"):
        noise.design_noise(pool, rows, Y, block)
    if block is not None:
        with pytest.raises(MlsynthConfigError, match="noise_block"):
            columns.solve_exact(idx, Y, 2, noise_block=block)


@pytest.mark.parametrize("block", [13, 24, 100])
def test_a_block_that_leaves_fewer_than_two_blocks_is_refused_before_the_solve(block, monkeypatch):
    Y, idx, pool, rows = _design(0, n=8, T=24)
    with pytest.raises(MlsynthDataError, match="two blocks"):
        noise.design_noise(pool, rows, Y, block)

    def no_scoring(*a, **k):  # pragma: no cover - the check runs first
        raise AssertionError("scored before the block was checked")
    monkeypatch.setattr(columns, "score_columns", no_scoring)
    with pytest.raises(MlsynthDataError, match="two blocks"):
        columns.solve_exact(idx, Y, 2, noise_block=block)


def test_the_paper_objective_has_no_noise():
    Y, idx = _panel(0, 6), np.arange(6)
    pool = columns.score_columns(idx, Y, 1, objective="supergeo_total")
    with pytest.raises(MlsynthConfigError, match="supergeo_total"):
        noise.design_noise(pool, [0], Y, 2, objective="supergeo_total")
    with pytest.raises(MlsynthConfigError, match="supergeo_total"):
        columns.solve_exact(idx, Y, 1, objective="supergeo_total", noise_block=2)


def test_an_incomplete_pool_is_refused():
    Y, idx, pool, rows = _design(0, n=8)
    part = columns.ColumnPool(pool.unit_indices, pool.members[:-1], pool.cost[:-1], pool.side_a[:-1], False,
                              pool.cost_lo[:-1], pool.cost_up[:-1])
    with pytest.raises(ValueError, match="complete pool"):
        noise.design_noise(part, rows, Y, 4)


# --- properties ---------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 8), block=st.integers(1, 8), B=st.integers(2, 6),
       rest=st.integers(0, 7), objective=st.sampled_from(["ss_res", "r2", "weighted"]), uw=st.booleans(),
       scale=st.sampled_from([1e-3, 1.0, 1e4]))
def test_every_refit_is_the_split_cost_on_the_periods_left(seed, n, block, B, rest, objective, uw, scale):
    """Over panels, block lengths, block counts and trailing periods (fewer than a block), objectives, unit weights
    and scales, with market levels a thousand times the paths' steps."""
    T = B * block + rest % block
    rng = np.random.default_rng(seed)
    Y = (rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * 1e3) * scale
    weights = rng.uniform(0.1, 1.0, T) if objective == "weighted" else None
    u = rng.uniform(0.5, 3.0, n) if uw else None
    pool = columns.score_columns(np.arange(n), Y, 2, objective=objective, weights=weights, unit_weights=u)
    rows = rng.choice(len(pool), size=min(6, len(pool)), replace=False)
    got = noise.refit_costs(pool, rows, Y, block, objective=objective, weights=weights, unit_weights=u)
    want = np.array([[_refit(pool, r, Y, block, b, objective, weights, u) for b in range(T // block)]
                     for r in rows])
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10 * max(1.0, float(np.abs(want).max())))


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 9), block=st.integers(1, 6), c=st.floats(0.01, 100.0),
       objective=st.sampled_from(["ss_res", "r2", "weighted"]))
def test_the_noise_scales_with_the_cost_and_ignores_levels(seed, n, block, c, objective):
    """Scaling every path by c scales an ss_res or weighted cost, and so its noise, by c^2 and leaves an r2 cost
    alone; a level added to a market's path changes no cost."""
    T = 18
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, T)).cumsum(axis=1)
    weights = rng.uniform(0.2, 1.0, T) if objective == "weighted" else None
    pool = columns.score_columns(np.arange(n), Y, 2, objective=objective, weights=weights)
    chosen, _ = columns.solve_exact(np.arange(n), Y, 2, objective=objective, weights=weights)
    rows = _rows(chosen, np.arange(n))
    se = noise.design_noise(pool, rows, Y, block, objective=objective, weights=weights).se
    scaled = noise.design_noise(pool, rows, c * Y, block, objective=objective, weights=weights).se
    shifted = noise.design_noise(pool, rows, Y + rng.normal(size=(n, 1)) * 50, block, objective=objective,
                                 weights=weights).se
    if math.isnan(se):
        assert len(rows) == 1 and math.isnan(scaled) and math.isnan(shifted)
        return
    k = 1.0 if objective == "r2" else c * c
    assert scaled == pytest.approx(k * se, rel=1e-6, abs=1e-12 * max(1.0, k))
    assert shifted == pytest.approx(se, rel=1e-6, abs=1e-9)


@settings(max_examples=300, deadline=None)
@given(block=st.integers(-5, 40) | st.floats(allow_nan=True) | st.booleans() | st.text(max_size=3) | st.none(),
       T=st.integers(0, 60), objective=st.sampled_from(["ss_res", "r2", "weighted", "supergeo_total"]))
def test_the_block_check_over_its_whole_domain(block, T, objective):
    """A positive integer leaving at least two blocks under a time-path objective is returned as it is; anything
    else is refused, a block that is not a positive integer (or the paper's objective) as a configuration error and
    a window too short for two blocks as a data error, before anything is scored."""
    is_int = isinstance(block, int) and not isinstance(block, bool)
    if not is_int or block < 1 or objective == "supergeo_total":
        with pytest.raises(MlsynthConfigError, match="noise_block"):
            noise.check_block(block, T, objective)
    elif T // block < 2:
        with pytest.raises(MlsynthDataError, match="two blocks"):
            noise.check_block(block, T, objective)
    else:
        assert noise.check_block(block, T, objective) == block


@settings(max_examples=100, deadline=None)
@given(x=st.lists(st.floats(-1e6, 1e6), min_size=2, max_size=40))
def test_the_jackknife_of_any_mean_is_its_standard_error(x):
    x = np.asarray(x)
    loo = (x.sum() - x) / (x.size - 1)
    assert noise.jackknife_se(loo) == pytest.approx(x.std(ddof=1) / math.sqrt(x.size), rel=1e-6,
                                                     abs=1e-9 * max(1.0, float(np.abs(x).max())))


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(6, 12), block=st.integers(2, 6), ab=st.floats(0.0, 5.0))
def test_the_stopped_design_is_within_its_gap_of_the_optimum(seed, n, block, ab):
    Y, idx = _panel(seed, n), np.arange(n)
    _, d0 = columns.solve_exact(idx, Y, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, d = columns.solve_exact(idx, Y, 2, noise_block=block, mip_abs_gap=ab)
    stop = noise.NOISE_SES * d["noise_se"] if np.isfinite(d["noise_se"]) else 0.0
    assert d["noise_gap"] == max(ab, stop)
    z0, z = d0["objective_value"], d["objective_value"]
    assert z0 - 1e-9 * abs(z0) <= z <= z0 + d["noise_gap"] * (1 + 1e-9) + 1e-9 * abs(z0)


# --- the estimator ------------------------------------------------------------------------------------------------

def _seasonal_config(**kw):
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
    df = make_seasonal_sales_panel(units_per_arm=10, arms=("A", "B"), T=40, seed=4)
    return {**dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2,
                   compute_power=False, display_graphs=False), **kw}


def test_the_estimator_stops_each_arm_at_its_noise_and_reports_it():
    from mlsynth import PANGEO
    res = PANGEO(_seasonal_config(noise_stop_block=4)).fit()
    off = PANGEO(_seasonal_config()).fit()
    for arm, rep in res.mip_reports.items():
        assert rep.noise_se is not None and rep.noise_se > 0
        assert rep.noise_gap == pytest.approx(noise.NOISE_SES * rep.noise_se)
        z0 = off.mip_reports[arm].objective_value
        assert z0 * (1 - 1e-9) <= rep.objective_value <= z0 + rep.noise_gap * (1 + 1e-9)
        assert off.mip_reports[arm].noise_se is None


def test_the_config_takes_the_stop_off_by_default():
    from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
    assert PANGEOConfig(**_seasonal_config()).noise_stop_block is None
    assert PANGEOConfig(**_seasonal_config(noise_stop_block=7)).noise_stop_block == 7


@pytest.mark.parametrize("bad", [0, -2, 1.5, "7", True])
def test_the_config_refuses_a_block_that_is_not_a_positive_integer(bad):
    from mlsynth import PANGEO
    with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
        PANGEO(_seasonal_config(noise_stop_block=bad))


def test_the_config_refuses_the_stop_with_the_paper_objective():
    from mlsynth import PANGEO
    with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
        PANGEO(_seasonal_config(noise_stop_block=4, objective="supergeo_total", max_supergeo_size=1))


@pytest.mark.parametrize("cuts", [False, True])
def test_a_capped_proof_under_a_noise_past_the_design_is_certified_by_the_root_bound(monkeypatch, cuts):
    """A proof stopped by its cap hands its design to the certificate at the noise's gap. With a noise past the
    design's cost the gap's target is under zero, and the certificate proves the design by the root bound alone,
    with no round (:func:`columns._certify`, the closed form), where it raised a math domain error taking the log
    of the target over the root bound. The proof is held to its cap here: a proof that starts under that target
    ends at its root, so the certificate meets one only when a capped proof's design, or POPMUSIC's improvement of
    it, brings the target under the root bound. With odd-set cuts that raise it, the bound is the cut LP's, which
    holds for every design below the incumbent the cuts were formed at, and so for every design."""
    Y, idx = _panel(0, 20), np.arange(20)
    real = noise.design_noise
    monkeypatch.setattr(noise, "design_noise", lambda *a, **kw: dataclasses.replace(real(*a, **kw), se=1e12))
    real_s = columns._search_from
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: {**real_s(*a, **kw), "search": "node_limit"})
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4, odd_set_cuts=cuts)
    assert d["search"] == "proved" and d["certify_rounds"] == 0 and d["certify_nodes"] == 0
    if cuts:
        assert d["odd_set_status"] == "raised" and d["dual_bound"] == d["odd_set_bound"] > d["lagrangian_bound"]
    else:
        assert d["dual_bound"] == d["lagrangian_bound"]
    assert d["noise_gap"] == noise.NOISE_SES * 1e12
