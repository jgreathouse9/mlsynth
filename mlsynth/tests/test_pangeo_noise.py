"""The resolution of a PANGEO design's cost, and the exact search stopped at it (roadmap phase 5g, item 2).

A design's cost is a sum over the estimation window's periods, so the difference between two designs' costs has a
standard error the window itself gives: each block of ``block`` consecutive periods is left out in turn, every group
refit on the periods left on the split it has on the whole window, and the spread of the B recomputed differences,
scaled by (B - 1) / B, is the jackknife variance. The design's competitors are its far designs: the designs POPMUSIC
returns from the design kicked by random two-market swaps, other than the design, each once, whose cost is no further
above the design's than the root bound is below it. The design's noise is the median of the standard errors of its
differences from them. With ``noise_block`` set, :func:`.columns.solve_exact` raises the search's absolute gap to two
of them: a design that close to the optimum is one the window cannot tell apart from it.

The oracle for a refit is :func:`.parallelism.split_cost` on the periods left, the cost the scorer's split has there;
the oracle for a restart is :func:`.popmusic.improve` called on the kicked design directly.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import columns, cover, noise, popmusic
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


def _root(pool, Q=2):
    k = columns.min_groups(pool.unit_indices.size, Q, 1)
    return columns.root_lp(pool, k), k


def _centred(Y, idx):
    P = np.asarray(Y, dtype=float)[idx]
    return P - P.mean(axis=1, keepdims=True)


def _groups(pool, rows):
    return sorted(tuple(sorted(int(p) for p in pool.members[r][pool.members[r] >= 0])) for r in rows)


def _cost(pool, rows):
    return math.fsum(float(pool.cost[int(r)]) for r in rows)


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


def _brute_far(pool, rows, designs, bound):
    """The far designs by their definition: each design once, in the order given, not the design, and no further
    above the design's cost than the bound is below it."""
    z = _cost(pool, rows)
    width = max(z - bound, 0.0)
    seen, out = {tuple(sorted(int(r) for r in rows))}, []
    for x in designs:
        key = tuple(sorted(int(r) for r in x))
        if key in seen:
            continue
        seen.add(key)
        if _cost(pool, key) - z <= width:
            out.append(key)
    return out


def _brute_se(pool, x, rows, Y, block, objective="ss_res", weights=None, u=None):
    """The jackknife standard error of cost(x) - cost(rows), every group refit by the oracle."""
    B = Y.shape[1] // block
    d = np.array([sum(_refit(pool, r, Y, block, b, objective, weights, u) for r in x)
                  - sum(_refit(pool, r, Y, block, b, objective, weights, u) for r in rows) for b in range(B)])
    return math.sqrt((B - 1) / B * ((d - d.mean()) ** 2).sum())


def _brute_noise(pool, rows, designs, Y, block, bound, objective="ss_res", weights=None, u=None):
    far = _brute_far(pool, rows, designs, bound)
    if not far:
        return math.nan, 0
    ses = [_brute_se(pool, x, rows, Y, block, objective, weights, u) for x in far]
    return float(np.median(ses)), len(far)


def _restarted(seed, n=20, T=24, **kw):
    """An arm large enough for POPMUSIC to re-cover clusters (more than popmusic.ALPHA markets), its exact design,
    and the restarts from it."""
    Y, idx, pool, rows = _design(seed, n=n, T=T, **kw)
    root, k = _root(pool)
    rs = noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), node_limit=200_000, work_limit=None)
    return Y, idx, pool, rows, root, rs


def _no_search(*a, **k):
    return dict(search="node_limit", rows=np.zeros(0, np.int64), lower=None, nodes=0, kept=0, seconds=0.0)


# --- smoke --------------------------------------------------------------------------------------------------------

def test_a_design_has_a_finite_positive_noise():
    Y, idx, pool, rows, root, rs = _restarted(0)
    nz = noise.design_noise(pool, rows, rs.designs, Y, 4, bound=root.bound)
    assert isinstance(nz, noise.DesignNoise)
    assert np.isfinite(nz.se) and nz.se > 0
    assert (nz.block, nz.blocks) == (4, 6)
    assert 1 <= nz.designs == len(nz.ses) <= noise.NOISE_RESTARTS
    assert nz.se == float(np.median(nz.ses))


def test_the_exact_search_stops_at_the_noise_and_reports_it():
    Y, idx = _panel(7, 20), np.arange(20)
    chosen, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    assert d["noise_block"] == 4 and d["noise_blocks"] == 6
    assert np.isfinite(d["noise_se"]) and d["noise_se"] > 0
    assert d["noise_gap"] == pytest.approx(noise.NOISE_SES * d["noise_se"])
    assert d["noise_restarts"] == noise.NOISE_RESTARTS and 1 <= d["noise_designs"] <= noise.NOISE_RESTARTS
    assert isinstance(d["noise_stopped"], bool) and d["noise_nodes"] > 0 and d["noise_work"] > 0
    rep = MipSolveReport.from_diagnostics(d)
    assert rep.noise_se == d["noise_se"] and rep.noise_gap == d["noise_gap"]
    assert rep.noise_designs == d["noise_designs"] and rep.noise_stopped is d["noise_stopped"]
    assert len(chosen) >= 1


# --- unit: the refit ----------------------------------------------------------------------------------------------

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


def test_the_jackknife_of_a_mean_is_its_standard_error():
    """Leaving out x_b, the mean of the rest; the jackknife standard error is then the sample's s / sqrt(B)."""
    x = np.random.default_rng(2).normal(size=9)
    loo = (x.sum() - x) / (x.size - 1)
    assert noise.jackknife_se(loo) == pytest.approx(x.std(ddof=1) / math.sqrt(x.size), rel=1e-12)


def test_the_jackknife_takes_one_statistic_a_row():
    """A two-dimensional ``d`` holds one statistic's recomputations a row, each centred on its own mean."""
    d = np.random.default_rng(4).normal(size=(3, 7)) + np.array([[0.0], [100.0], [-50.0]])
    np.testing.assert_allclose(noise.jackknife_se(d), [noise.jackknife_se(r) for r in d], rtol=1e-12)


# --- unit: the kick -----------------------------------------------------------------------------------------------

def test_a_kick_trades_markets_between_groups_and_keeps_their_sizes():
    groups = [(0, 3), (1, 2, 5), (4, 6, 7, 8), (9, 10)]
    n = 11
    rows = [columns.column_index(g, n) for g in groups]
    pool = columns.score_columns(np.arange(n), _panel(0, n), 2)
    for s in (1, 2, 5):
        x = noise.kick(rows, n, s, np.random.default_rng(s))
        got = _groups(pool, x)
        assert sorted(u for g in got for u in g) == list(range(n))
        assert sorted(len(g) for g in got) == sorted(len(g) for g in groups)
        assert 0 < len(set(got) - set(groups)) <= 2 * s
    assert noise.kick(rows, n, 0, np.random.default_rng(0)).tolist() == sorted(rows)


def test_a_kick_is_fixed_by_its_generator():
    n = 12
    rows = [columns.column_index(g, n) for g in columns.seed_partition(n)]
    a = noise.kick(rows, n, 4, np.random.default_rng(7))
    b = noise.kick(rows, n, 4, np.random.default_rng(7))
    assert a.dtype == np.int64 and a.tolist() == b.tolist() == sorted(a.tolist())
    assert noise.kick(rows, n, 4, np.random.default_rng(8)).tolist() != a.tolist()


def test_a_design_of_one_group_has_nothing_to_kick():
    row = columns.column_index((0, 1, 2, 3), 4)
    assert noise.kick([row], 4, 3, np.random.default_rng(0)).tolist() == [row]


def test_a_negative_kick_is_refused():
    with pytest.raises(ValueError, match="swaps"):
        noise.kick([columns.column_index((0, 1), 4), columns.column_index((2, 3), 4)], 4, -1,
                   np.random.default_rng(0))


# --- unit: the restarts -------------------------------------------------------------------------------------------

def test_each_restart_is_popmusic_from_its_kicked_design():
    """Restart r: the design kicked by NOISE_KICKS[r] swaps drawn from default_rng(r), then POPMUSIC with seed r on
    the restarts' share of the node and work budgets."""
    Y, idx, pool, rows = _design(1, n=20)
    root, k = _root(pool)
    P = _centred(Y, idx)
    rs = noise.restarts(pool, root, k, 2, rows, P, node_limit=40_000, work_limit=8_000_000)
    R = noise.NOISE_RESTARTS
    assert rs.kicks == noise.NOISE_KICKS and len(rs.designs) == R == len(noise.NOISE_KICKS)
    nodes = work = 0
    for r in range(R):
        start = noise.kick(rows, 20, noise.NOISE_KICKS[r], np.random.default_rng(r))
        pm = popmusic.improve(pool, root, k, 2, start, P, 40_000 // R, seed=r, work_limit=8_000_000 // R)
        assert rs.designs[r].tolist() == sorted(np.asarray(pm["rows"]).tolist())
        nodes, work = nodes + pm["nodes"], work + pm["work"]
    assert (rs.nodes, rs.work) == (nodes, work) and nodes > 0 and rs.seconds >= 0.0


def test_the_restarts_share_one_popmusic_budget(monkeypatch):
    Y, idx, pool, rows = _design(2, n=20)
    root, k = _root(pool)
    calls, real = [], popmusic.improve

    def rec(pool_, root_, k_, Q_, rows_, paths_, node_limit, **kw):
        calls.append((node_limit, kw.get("work_limit"), kw.get("seed")))
        starts.append(sorted(np.asarray(rows_).tolist()))
        return real(pool_, root_, k_, Q_, rows_, paths_, node_limit, **kw)
    starts = []
    monkeypatch.setattr(popmusic, "improve", rec)
    noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), node_limit=1001, work_limit=None)
    noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), node_limit=1001, work_limit=4003)
    noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), node_limit=2, work_limit=3)
    R = noise.NOISE_RESTARTS
    assert calls[:R] == [(1001 // R, None, r) for r in range(R)]
    assert calls[R:2 * R] == [(1001 // R, 4003 // R, r) for r in range(R)]
    assert calls[2 * R:] == [(1, 1, r) for r in range(R)]
    kicked = [noise.kick(rows, 20, noise.NOISE_KICKS[r], np.random.default_rng(r)).tolist() for r in range(R)]
    assert starts == 3 * kicked and len({tuple(x) for x in kicked}) == R and sorted(rows) not in kicked


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_the_restarts_on_threads_are_the_serial_restarts(threads):
    Y, idx, pool, rows = _design(3, n=20)
    root, k = _root(pool)
    P = _centred(Y, idx)
    a, b = cover.new_progress(), cover.new_progress()
    serial = noise.restarts(pool, root, k, 2, rows, P, node_limit=100_000, work_limit=None, progress=a)
    par = noise.restarts(pool, root, k, 2, rows, P, node_limit=100_000, work_limit=None, threads=threads, progress=b)
    assert [x.tolist() for x in par.designs] == [x.tolist() for x in serial.designs]
    assert (par.nodes, par.work) == (serial.nodes, serial.work)
    assert a[cover.P_TOTAL] == b[cover.P_TOTAL] == serial.nodes > 0


def test_each_restart_is_reported_as_it_finishes():
    Y, idx, pool, rows = _design(4, n=20)
    root, k = _root(pool)
    seen = []
    rs = noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), node_limit=50_000, work_limit=None,
                        report=lambda r, kick, x, nodes, work, seconds: seen.append((r, kick, x.tolist(), nodes)))
    assert [s[0] for s in seen] == list(range(noise.NOISE_RESTARTS))
    assert [s[1] for s in seen] == list(noise.NOISE_KICKS)
    assert [s[2] for s in seen] == [x.tolist() for x in rs.designs]
    assert sum(s[3] for s in seen) == rs.nodes


def test_no_budget_means_no_restarts():
    Y, idx, pool, rows = _design(5, n=20)
    root, k = _root(pool)
    rs = noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), node_limit=0, work_limit=None)
    assert rs.designs == () and rs.kicks == () and (rs.nodes, rs.work) == (0, 0)


# --- unit: the far designs and the noise --------------------------------------------------------------------------

def test_the_far_designs_are_the_other_designs_within_the_band_each_once():
    Y, idx, pool, rows = _design(6, n=12)
    root, _ = _root(pool)
    z = _cost(pool, rows)
    kicked = [noise.kick(rows, 12, s, np.random.default_rng(s)) for s in range(1, 30)]
    designs = [rows, *kicked, kicked[0], rows]
    for bound in (root.bound, z - 0.25 * (z - root.bound), z, z + 1.0):
        far = noise.far_designs(pool, rows, designs, bound)
        assert [tuple(x.tolist()) for x in far] == _brute_far(pool, rows, designs, bound)
        assert all(_cost(pool, x) - z <= max(z - bound, 0.0) for x in far)
    wide = noise.far_designs(pool, rows, designs, -1e300)
    assert len(wide) == len({tuple(x.tolist()) for x in kicked} - {tuple(sorted(rows))})
    assert len(noise.far_designs(pool, rows, designs, root.bound)) < len(wide)


def test_a_cheaper_design_is_always_within_the_band():
    """No design costs less than a rigorous bound, so one cheaper than the design is never further from it than the
    bound is; a bound at the design's own cost admits only the cheaper ones."""
    Y, idx, pool, rows = _design(7, n=12)
    worse = noise.kick(rows, 12, 3, np.random.default_rng(1))
    assert _cost(pool, worse) > _cost(pool, rows)
    far = noise.far_designs(pool, worse, [rows, worse], _cost(pool, worse))
    assert [x.tolist() for x in far] == [sorted(rows)]


@pytest.mark.parametrize("objective", ["ss_res", "r2", "weighted"])
def test_the_noise_is_its_definition(objective):
    T = 24
    weights = 0.95 ** np.arange(T)[::-1] if objective == "weighted" else None
    Y, idx, pool, rows = _design(4, n=12, T=T, objective=objective, weights=weights)
    root, _ = _root(pool)
    designs = [noise.kick(rows, 12, s, np.random.default_rng(s)) for s in range(1, 9)]
    for bound in (root.bound, -1e300):
        nz = noise.design_noise(pool, rows, designs, Y, 4, bound=bound, objective=objective, weights=weights)
        se, count = _brute_noise(pool, rows, designs, Y, 4, bound, objective, weights)
        assert nz.designs == count
        assert (math.isnan(se) and math.isnan(nz.se)) or nz.se == pytest.approx(se, rel=1e-9)
    assert count >= 3
    want = [_brute_se(pool, x, rows, Y, 4, objective, weights) for x in _brute_far(pool, rows, designs, -1e300)]
    np.testing.assert_allclose(nz.ses, want, rtol=1e-9)


def test_the_noise_is_the_median_of_the_far_designs_standard_errors():
    """Three far designs with three different standard errors: the noise is the middle one, not their mean."""
    Y, idx, pool, rows = _design(8, n=12)
    designs = [noise.kick(rows, 12, s, np.random.default_rng(10 + s)) for s in (2, 3, 4)]
    nz = noise.design_noise(pool, rows, designs, Y, 3, bound=-1e300)
    ses = sorted(_brute_se(pool, x, rows, Y, 3) for x in designs)
    assert nz.designs == 3 and len(set(np.round(ses, 12))) == 3
    assert nz.se == pytest.approx(ses[1], rel=1e-9)
    assert nz.se != pytest.approx(float(np.mean(ses)), rel=1e-6)


def test_the_noise_is_never_measured_against_the_design_itself():
    """Bayraksan and Morton (2006), Example 1: a candidate compared with itself has a difference of 0 and an interval
    of no width. A list holding only the design gives no far design and no noise."""
    Y, idx, pool, rows = _design(9, n=12)
    nz = noise.design_noise(pool, rows, [rows, list(reversed(rows))], Y, 4, bound=-1e300)
    assert nz.designs == 0 and nz.ses == () and math.isnan(nz.se)
    assert math.isnan(noise.design_noise(pool, rows, [], Y, 4, bound=-1e300).se)


def test_unit_weights_enter_the_noise():
    Y, idx, pool, rows = _design(6, n=12)
    u = np.random.default_rng(1).uniform(0.2, 5.0, 12)
    pool_u = columns.score_columns(idx, Y, 2, unit_weights=u)
    designs = [noise.kick(rows, 12, s, np.random.default_rng(s)) for s in (2, 4)]
    nz = noise.design_noise(pool_u, rows, designs, Y, 4, bound=-1e300, unit_weights=u)
    se, _ = _brute_noise(pool_u, rows, designs, Y, 4, -1e300, u=u)
    assert nz.se == pytest.approx(se, rel=1e-9)
    assert nz.se != pytest.approx(noise.design_noise(pool, rows, designs, Y, 4, bound=-1e300).se, rel=1e-6)


def test_the_noise_reads_the_arms_rows_of_the_panel():
    """The pool's markets are rows of the panel, as score_columns takes them: other rows are not read."""
    Y = _panel(7, 14)
    idx = np.arange(2, 12)
    pool = columns.score_columns(idx, Y, 2)
    chosen, _ = columns.solve_exact(idx, Y, 2)
    rows = _rows(chosen, idx)
    designs = [noise.kick(rows, 10, s, np.random.default_rng(s)) for s in (2, 3)]
    Y2 = Y.copy()
    Y2[[0, 1, 12, 13]] = 1e6
    assert noise.design_noise(pool, rows, designs, Y2, 4, bound=-1e300).se == \
        noise.design_noise(pool, rows, designs, Y, 4, bound=-1e300).se


def test_the_order_of_the_groups_and_of_the_designs_does_not_move_the_noise():
    Y, idx, pool, rows = _design(8, n=12)
    designs = [noise.kick(rows, 12, s, np.random.default_rng(s)) for s in (1, 2, 3, 5)]
    a = noise.design_noise(pool, rows, designs, Y, 3, bound=-1e300).se
    b = noise.design_noise(pool, rows[::-1], [x[::-1] for x in designs[::-1]], Y, 3, bound=-1e300).se
    assert a == pytest.approx(b, rel=1e-12)


def test_each_difference_is_the_exact_sum_of_its_refits(monkeypatch):
    """Refits near 1e15 that differ by less than 1, the ill-conditioned case: summed term by term, each partial sum
    near 3e15 rounds to the doubles' spacing there, 0.5, as large as the differences, so each block's difference is
    the correctly rounded sum of the far design's refits less the design's, checked against exact rational
    arithmetic."""
    from fractions import Fraction
    Y, idx, pool, rows = _design(11, n=12)
    designs = [noise.kick(rows, 12, s, np.random.default_rng(20 + s)) for s in (2, 3, 4)]
    big = {}

    def refits(pool_, used, Y_, block, **kw):
        rng = np.random.default_rng(int(np.sum(used)) % 2**32)
        out = 1e15 + rng.uniform(0.0, 1.0, size=(len(used), Y_.shape[1] // block))
        big.update({int(g): out[i] for i, g in enumerate(used)})
        return out
    monkeypatch.setattr(noise, "refit_costs", refits)
    nz = noise.design_noise(pool, rows, designs, Y, 4, bound=-1e300)
    own = {int(r) for r in rows}
    want = []
    for x in noise.far_designs(pool, rows, designs, -1e300):
        plus, minus = set(x.tolist()) - own, own - set(x.tolist())
        d = np.array([float(sum((Fraction(big[g][b]) for g in plus), Fraction(0))
                            - sum((Fraction(big[g][b]) for g in minus), Fraction(0))) for b in range(6)])
        want.append(float(noise.jackknife_se(d)))
    assert nz.designs == 3 and list(nz.ses) == want and max(want) > 0.0


def test_shared_groups_leave_the_difference():
    """Two designs sharing groups differ by the groups they do not share: the shared ones cancel exactly, at levels
    a million times the differences."""
    Y, idx, pool, rows = _design(10, n=12)
    x = noise.kick(rows, 12, 1, np.random.default_rng(3))
    assert len(set(x.tolist()) & set(rows)) > 0
    nz = noise.design_noise(pool, rows, [x], Y, 3, bound=-1e300)
    assert nz.se == pytest.approx(_brute_se(pool, x, rows, Y, 3), rel=1e-9)


# --- the stop in the exact search ---------------------------------------------------------------------------------

def _seeded(monkeypatch, n=20):
    """The quick search held to the seed pairs, so POPMUSIC, the restarts and the proof run whatever gap is asked
    for."""
    seed = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    monkeypatch.setattr(columns, "_search", lambda *a, **k: dict(search="node_limit", rows=seed, lower=None,
                                                               nodes=0, kept=0, seconds=0.0))


def test_the_stop_raises_the_absolute_gap_to_two_noises_and_keeps_a_larger_one(monkeypatch):
    """The restarts run for every gap asked for (the quick search proves nothing): the gap the proof closes is two
    noises, or the gap asked for when it is larger."""
    Y, idx = _panel(2, 20, T=16, levels=0.0), np.arange(20)
    _seeded(monkeypatch)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=2)
    se = d["noise_se"]
    assert se > 0.0 and d["noise_gap"] == pytest.approx(2 * se)
    _, big = columns.solve_exact(idx, Y, 2, noise_block=2, mip_abs_gap=100 * se)
    assert big["noise_restarts"] == noise.NOISE_RESTARTS and big["noise_se"] == se and big["noise_gap"] == 100 * se
    _, small = columns.solve_exact(idx, Y, 2, noise_block=2, mip_abs_gap=se / 100)
    assert small["noise_se"] == se and small["noise_gap"] == pytest.approx(2 * se)


def test_the_design_is_within_the_noise_gap_of_the_optimum():
    for seed in range(3):
        Y, idx = _panel(seed, 20), np.arange(20)
        _, d0 = columns.solve_exact(idx, Y, 2)
        _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
        assert d["objective_value"] >= d0["objective_value"] - 1e-9 * abs(d0["objective_value"])
        assert d["objective_value"] - d0["objective_value"] <= d["noise_gap"] * (1 + 1e-9)
        assert d["objective_upper"] - d["dual_bound"] <= d["noise_gap"] * (1 + 1e-9) + 1e-9 * d["objective_upper"]
        assert d["lagrangian_bound"] <= d["dual_bound"] <= d0["objective_value"] * (1 + 1e-12)


def test_the_stop_saves_proof_nodes_when_the_noise_is_large():
    """Two noises past the root bound's distance from the design: the proof's target is under the root bound and
    the proof places nothing past its start."""
    Y, idx = _panel(2, 20, T=16, levels=0.0), np.arange(20)
    _, d0 = columns.solve_exact(idx, Y, 2)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=2)
    assert d["noise_stopped"] is True
    assert d["search_nodes"] - d["noise_nodes"] < d0["search_nodes"]
    assert d["proof_work"] < d0["proof_work"]
    assert d["search_work"] >= d["noise_work"] > 0


def test_the_stop_does_no_more_search_work_than_the_exact_solve_when_its_proof_is_cheap():
    """The incident of the stop's runtime: twenty markets of a random walk (seed 0, 24 periods, blocks of 4 periods).
    The exact solve visits 93,101 groups: 69,181 in POPMUSIC on the proof's start and 23,920 in the proof. The stop
    visited 12,186,386 for the same design: 69,181 in POPMUSIC, 12,117,205 in its four restarts, each POPMUSIC from
    the design kicked to 2.18 to 4.66 times its cost, and 0 in the proof. The noise can only shorten a proof, so a
    stop that costs more than the proof it shortens costs more than the exact solve."""
    Y, idx = _panel(0, 20), np.arange(20)
    _, d0 = columns.solve_exact(idx, Y, 2)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    assert d["objective_value"] == d0["objective_value"]
    assert d["search_work"] <= d0["search_work"]


@pytest.mark.parametrize("threads", [None, 2])
def test_the_restarts_count_in_the_search_nodes_and_the_progress_total(threads):
    """The restarts' trees are the search's: their nodes count in ``search_nodes``, which the progress array's total
    equals as it does without the stop, serially and on threads."""
    Y, idx = _panel(2, 20, T=16, levels=0.0), np.arange(20)
    prog = cover.new_progress()
    _, d = columns.solve_exact(idx, Y, 2, noise_block=2, progress=prog, search_threads=threads)
    assert d["noise_nodes"] > 0 and d["noise_restarts"] == noise.NOISE_RESTARTS
    assert prog[cover.P_TOTAL] == d["search_nodes"]
    assert d["search_work"] == d["start_popmusic_work"] + d["noise_work"] + d["proof_work"]


def test_without_the_stop_nothing_is_estimated():
    Y, idx = _panel(3, 20), np.arange(20)
    c0, d0 = columns.solve_exact(idx, Y, 2)
    assert not any(k.startswith("noise_") for k in d0)
    rep = MipSolveReport.from_diagnostics(d0)
    assert rep.noise_se is None and rep.noise_gap is None and rep.noise_designs is None and rep.noise_stopped is None


def test_a_named_mip_backend_has_no_search_and_no_noise():
    Y, idx = _panel(3, 8), np.arange(8)
    _, d = columns.solve_exact(idx, Y, 2, backend="cvxpy", noise_block=4)
    assert "noise_se" not in d


def _no_restarts(*a, **k):
    raise AssertionError("a design proved before the proof runs no restarts")


def test_a_design_proved_before_the_proof_runs_no_restarts_and_reports_the_noise_unmeasured(monkeypatch):
    """An absolute gap far above the noise: the quick search proves its design before POPMUSIC and the proof. The
    noise could only widen the gap of a proof that does not run, so no restart runs and the report says the noise
    was not measured: NaN, no restarts, no far designs, and the gap the one asked for."""
    Y, idx = _panel(7, 20), np.arange(20)
    monkeypatch.setattr(noise, "restarts", _no_restarts)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=1e9)
    assert d["search_start"] == "staged" and "start_popmusic_nodes" not in d
    assert math.isnan(d["noise_se"]) and d["noise_gap"] == 1e9
    assert d["noise_restarts"] == 0 and d["noise_designs"] == 0 and d["noise_block"] == 4 and d["noise_blocks"] == 6
    assert d["noise_stopped"] is False and d["noise_improved"] is False
    assert d["noise_nodes"] == 0 and d["noise_work"] == 0 and d["noise_seconds"] == 0.0


def test_a_design_the_first_mip_proved_runs_no_restarts_and_reports_the_noise_unmeasured(monkeypatch):
    """The quick search holding no design and the first MIP holding every group: the MIP proves the design, no proof
    runs, so no restart runs either, and the report says the noise was not measured. With no search at all there is
    no noise report."""
    Y, idx = _panel(7, 20), np.arange(20)
    monkeypatch.setattr(columns, "_search", _no_search)
    monkeypatch.setattr(columns, "FIRST_MIN", 10**9)
    monkeypatch.setattr(noise, "restarts", _no_restarts)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    assert d["mip_solves"] == 1 and "second_search" not in d
    assert math.isnan(d["noise_se"]) and d["noise_gap"] == 0.0
    assert d["noise_restarts"] == 0 and d["noise_designs"] == 0 and d["noise_stopped"] is False
    _, off = columns.solve_exact(idx, Y, 2, noise_block=4, search_node_limit=0)
    assert "noise_se" not in off


def test_the_proof_from_the_first_mips_design_stops_at_its_noise(monkeypatch):
    """The quick search holding no design and the first MIP held to one group and the seed groups: the first MIP's
    design, improved by POPMUSIC, starts the proof, and the proof stops at that design's noise."""
    Y, idx = _panel(5, 20), np.arange(20)
    _, d0 = columns.solve_exact(idx, Y, 2)
    monkeypatch.setattr(columns, "_search", _no_search)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=3)
    assert "second_search" in d and "start_popmusic_nodes" in d
    assert np.isfinite(d["noise_se"]) and d["noise_gap"] == pytest.approx(2 * d["noise_se"])
    assert d0["objective_value"] * (1 - 1e-12) <= d["objective_value"] <= d0["objective_value"] + d["noise_gap"]


def test_the_certificate_stops_at_the_noise_too(monkeypatch):
    """A proof capped at one node: the certify rounds run, and close the gap the noise set."""
    Y, idx = _panel(7, 20), np.arange(20)
    seen, real = [], columns._certify

    def rec(*a, **kw):
        seen.append(kw["gap"])
        return real(*a, **kw)
    monkeypatch.setattr(columns, "_certify", rec)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=12, search_node_limit=1)
    assert d["certify_nodes"] > 0 and seen == [(0.0, d["noise_gap"])]
    assert np.isfinite(d["noise_se"]) and d["noise_gap"] == pytest.approx(2 * d["noise_se"])


def test_the_restarts_start_from_the_improved_start(monkeypatch):
    """The restarts kick the design POPMUSIC returned on the proof's start, the design the proof starts from, not
    the start itself. The quick search hands the proof the seed pairs, which POPMUSIC improves."""
    Y, idx = _panel(2, 20), np.arange(20)
    seed = np.array([columns.column_index(g, 20) for g in columns.seed_partition(20)], dtype=np.int64)
    monkeypatch.setattr(columns, "_search", lambda *a, **k: dict(search="node_limit", rows=seed, lower=None,
                                                               nodes=0, kept=0, seconds=0.0))
    out, starts = [], []
    real_pm, real_rs = popmusic.improve, noise.restarts
    monkeypatch.setattr(popmusic, "improve", lambda *a, **k: out.append(real_pm(*a, **k)) or out[-1])
    monkeypatch.setattr(noise, "restarts", lambda pool, root, k, Q, rows, *a, **kw: starts.append(
        sorted(np.asarray(rows).tolist())) or real_rs(pool, root, k, Q, rows, *a, **kw))
    columns.solve_exact(idx, Y, 2, noise_block=4)
    assert out[0]["improved"] and sorted(np.asarray(out[0]["rows"]).tolist()) != sorted(seed.tolist())
    assert starts[0] == sorted(np.asarray(out[0]["rows"]).tolist())


def test_a_cheaper_design_a_restart_finds_starts_the_proof(monkeypatch):
    """POPMUSIC held at the seed pairs and a restart that returns the optimum: the proof starts from the optimum,
    and the report says the restarts improved the start."""
    Y, idx = _panel(4, 20), np.arange(20)
    best, d0 = columns.solve_exact(idx, Y, 2)
    opt = np.array(sorted(_rows(best, idx)), dtype=np.int64)
    seed = np.array(sorted(columns.column_index(g, 20) for g in columns.seed_partition(20)), dtype=np.int64)
    monkeypatch.setattr(columns, "_search", lambda *a, **k: dict(search="node_limit", rows=seed, lower=None,
                                                               nodes=0, kept=0, seconds=0.0))

    def held(pool, root, k, Q, rows, *a, **kw):
        up = columns._incumbent(pool, [np.asarray(rows)])[0]
        return dict(rows=np.asarray(rows, dtype=np.int64), upper=up, start_upper=up, passes=0, subproblems=0,
                    skipped=0, improved=0, nodes=0, work=0, seconds=0.0, trace=[])
    monkeypatch.setattr(popmusic, "improve", held)
    monkeypatch.setattr(noise, "restarts", lambda *a, **kw: noise.Restarts((opt,), (2,), 7, 11, 0.0))
    froms, real = [], columns._search_from

    def rec(pool, root, k, Q, node_limit, z_up, rows, **kw):
        froms.append((z_up, sorted(np.asarray(rows).tolist())))
        return real(pool, root, k, Q, node_limit, z_up, rows, **kw)
    monkeypatch.setattr(columns, "_search_from", rec)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    assert froms[0][1] == opt.tolist()
    assert float(froms[0][0]) == pytest.approx(d0["objective_value"], rel=1e-12)
    assert d["noise_improved"] is True and (d["noise_nodes"], d["noise_work"]) == (7, 11)
    assert d["objective_value"] == pytest.approx(d0["objective_value"], rel=1e-12)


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


@pytest.mark.parametrize("ab, stopped", [(0.0, True), (1e9, False)])
def test_noise_stopped_names_the_gap_that_ended_the_run(ab, stopped):
    """True when the proof closed a gap the noise had widened past the one asked for; False when the gap asked for
    was the wider one."""
    Y, idx = _panel(2, 20, T=16, levels=0.0), np.arange(20)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=2, mip_abs_gap=ab)
    assert d["search"] == "proved" and d["noise_stopped"] is stopped
    assert MipSolveReport.from_diagnostics(d).noise_stopped is stopped


def test_a_proof_whose_root_bound_closes_the_asked_gap_was_not_stopped_by_the_noise(monkeypatch):
    """The quick search held to the seed pairs, so POPMUSIC, the restarts and the proof run. Asked for a gap between
    the root bound's distance from the design and the noise's gap, the proof under the noise's gap ends at the root
    bound, which closes the gap asked for as well: the gap asked for would have ended the run."""
    Y, idx = _panel(2, 20, T=16, levels=0.0), np.arange(20)
    _seeded(monkeypatch)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=2)
    width = d["objective_upper"] - d["dual_bound"]
    assert d["search"] == "proved" and d["noise_stopped"] is True and 0.0 < width < d["noise_gap"]
    ab = 0.5 * (width + d["noise_gap"])
    _, e = columns.solve_exact(idx, Y, 2, noise_block=2, mip_abs_gap=ab)
    assert e["search"] == "proved" and e["noise_gap"] == d["noise_gap"] > ab
    assert e["objective_upper"] - e["dual_bound"] <= ab and e["noise_stopped"] is False


def test_a_certificate_that_runs_out_was_not_stopped_by_the_noise(monkeypatch):
    Y, idx = _panel(7, 20), np.arange(20)
    real = columns._certify
    monkeypatch.setattr(columns, "_certify", lambda *a, **kw: {**real(*a, **kw), "search": "node_limit"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, d = columns.solve_exact(idx, Y, 2, noise_block=12, search_node_limit=1)
    assert d["search"] == "certified" and d["noise_stopped"] is False


def test_the_log_names_the_noise_and_each_restart(caplog):
    Y, idx = _panel(3, 20), np.arange(20)
    with caplog.at_level("INFO", logger=columns.logger.name):
        columns.solve_exact(idx, Y, 2, noise_block=4)
    assert not [r for r in caplog.records if r.name == columns.logger.name]
    with caplog.at_level("INFO", logger=columns.logger.name):
        columns.solve_exact(idx, Y, 2, noise_block=4, verbose=True)
    msgs = [r.getMessage() for r in caplog.records if r.name == columns.logger.name]
    assert sum(m.startswith("noise restart") for m in msgs) == noise.NOISE_RESTARTS
    assert any(m.startswith("noise:") for m in msgs)


def test_the_log_says_when_the_noise_was_not_measured(caplog):
    """A design the quick search proves: with verbose on, one line says the noise was not measured and no restart
    is logged; with it off, nothing is."""
    Y, idx = _panel(7, 20), np.arange(20)
    with caplog.at_level("INFO", logger=columns.logger.name):
        columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=1e9)
    assert not [r for r in caplog.records if r.name == columns.logger.name]
    with caplog.at_level("INFO", logger=columns.logger.name):
        columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=1e9, verbose=True)
    msgs = [r.getMessage() for r in caplog.records if r.name == columns.logger.name]
    assert sum(m.startswith("noise: not measured") for m in msgs) == 1
    assert not any(m.startswith("noise restart") for m in msgs)


# --- edge cases ---------------------------------------------------------------------------------------------------

def test_one_group_has_no_far_design_and_the_gap_stays():
    Y, idx = _panel(0, 4), np.arange(4)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4, mip_abs_gap=0.5)
    assert d["noise_designs"] == 0 and math.isnan(d["noise_se"])
    assert d["noise_gap"] == 0.5 and d["noise_stopped"] is False


def test_a_small_arm_whose_restarts_find_no_far_design_stays_exact():
    """Twenty markets: POPMUSIC's first clusters hold sixteen of them, and the restarts end at the design or above
    its band. No far design, no noise, and the search proves the optimum."""
    Y, idx = _panel(3, 20), np.arange(20)
    pool = columns.score_columns(idx, Y, 2)
    root, k = _root(pool)
    best, d0 = columns.solve_exact(idx, Y, 2)
    rows = _rows(best, idx)
    rs = noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), node_limit=columns.cover.POPMUSIC_NODE_LIMIT,
                        work_limit=None)
    z = _cost(pool, rows)
    assert all(x.tolist() == sorted(rows) or _cost(pool, x) - z > z - root.bound for x in rs.designs)
    assert any(x.tolist() != sorted(rows) for x in rs.designs)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    assert d["noise_designs"] == 0 and math.isnan(d["noise_se"]) and d["noise_gap"] == 0.0
    assert d["noise_stopped"] is False and d["search"] == "proved"
    assert d["objective_value"] == d0["objective_value"] and d["dual_bound"] == d0["dual_bound"]


def test_with_popmusic_off_there_are_no_restarts_and_no_noise():
    Y, idx = _panel(3, 20), np.arange(20)
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4, popmusic_node_limit=0)
    assert d["noise_restarts"] == 0 and d["noise_designs"] == 0
    assert math.isnan(d["noise_se"]) and d["noise_gap"] == 0.0


def test_restarts_that_all_return_the_design_give_no_noise(monkeypatch):
    Y, idx = _panel(3, 20), np.arange(20)
    _, d0 = columns.solve_exact(idx, Y, 2)
    monkeypatch.setattr(noise, "restarts", lambda pool, root, k, Q, rows, *a, **kw: noise.Restarts(
        tuple(np.sort(np.asarray(rows, dtype=np.int64)) for _ in noise.NOISE_KICKS), noise.NOISE_KICKS, 0, 0, 0.0))
    _, d = columns.solve_exact(idx, Y, 2, noise_block=4)
    assert d["noise_designs"] == 0 and math.isnan(d["noise_se"]) and d["noise_gap"] == 0.0
    assert d["objective_value"] == pytest.approx(d0["objective_value"], rel=1e-12)


def test_a_block_that_leaves_no_weight_gives_no_noise():
    """All the weight in the first block: leaving it out leaves a refit with no weight, so there is no estimate,
    and the search keeps the gap asked for."""
    T = 24
    w = np.zeros(T)
    w[:4] = 1.0
    Y, idx = _panel(2, 20, T), np.arange(20)
    pool = columns.score_columns(idx, Y, 2, objective="weighted", weights=w)
    rows = [columns.column_index(g, 20) for g in columns.seed_partition(20)]
    designs = [noise.kick(rows, 20, 3, np.random.default_rng(0))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(noise.design_noise(pool, rows, designs, Y, 4, bound=-1e300, objective="weighted",
                                             weights=w).se)
        _, d = columns.solve_exact(idx, Y, 2, objective="weighted", weights=w, noise_block=4)
    assert math.isnan(d["noise_se"]) and d["noise_gap"] == 0.0


def test_a_noise_that_overflows_is_not_measured():
    """Paths near 1e150: the costs are finite, but the squares in the jackknife overflow and every standard error is
    infinite. An infinite noise would widen the gap without end and stop the search at its first design, so the
    noise is NaN, as with a block that leaves no weight, and the search keeps the gap asked for."""
    Y = np.random.default_rng(5).normal(size=(12, 24)).cumsum(axis=1) * 1e150
    pool = columns.score_columns(np.arange(12), Y, 2)
    rows = [columns.column_index(g, 12) for g in columns.seed_partition(12)]
    designs = [noise.kick(rows, 12, s, np.random.default_rng(s)) for s in (2, 3, 4)]
    with np.errstate(over="ignore"):
        nz = noise.design_noise(pool, rows, designs, Y, 4, bound=-1.7e308)
    assert np.isfinite(pool.cost).all() and nz.designs == 3 and all(math.isinf(s) for s in nz.ses)
    assert math.isnan(nz.se)


def test_two_blocks_are_enough():
    Y, idx, pool, rows = _design(5, n=8, T=10)
    designs = [noise.kick(rows, 8, 2, np.random.default_rng(0))]
    nz = noise.design_noise(pool, rows, designs, Y, 5, bound=-1e300)
    assert nz.blocks == 2 and np.isfinite(nz.se)


def test_parallel_markets_have_no_noise_to_stop_at_and_the_search_is_exact():
    """Every market the same path plus its own level: every split costs 0 up to rounding, so does every refit of
    every far design, and the noise is 0. At the real bound the band is decided by the rounding of costs near 1e-28,
    so it may hold no far design and the noise is not measured, which leaves the gap as asked; either way no gap
    widens. A solve proves its design before the proof, so it reports the noise unmeasured."""
    base = np.random.default_rng(0).normal(size=12).cumsum()
    Y = base + np.arange(20)[:, None] * 3.0
    pool = columns.score_columns(np.arange(20), Y, 2)
    rows = [columns.column_index([2 * g, 2 * g + 1], 20) for g in range(10)]
    designs = [noise.kick(rows, 20, s, np.random.default_rng(s)) for s in (2, 4, 8, 16)]
    nz = noise.design_noise(pool, rows, designs, Y, 3, bound=-1e300)
    assert nz.designs == 4 and max(nz.ses) == pytest.approx(0.0, abs=1e-12)
    at = noise.design_noise(pool, rows, designs, Y, 3, bound=0.0).se
    assert math.isnan(at) or at == pytest.approx(0.0, abs=1e-12)
    _, d0 = columns.solve_exact(np.arange(8), Y[:8], 2)
    _, d = columns.solve_exact(np.arange(8), Y[:8], 2, noise_block=3)
    assert math.isnan(d["noise_se"]) or d["noise_se"] == pytest.approx(0.0, abs=1e-12)
    assert d["noise_gap"] == pytest.approx(0.0, abs=1e-12)
    assert d["objective_value"] == pytest.approx(d0["objective_value"], abs=1e-12)


def test_covariates_add_a_constant_the_jackknife_drops():
    """The covariate term does not vary with the periods, so a refit leaves it out."""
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
        noise.design_noise(pool, rows, [rows], Y, block, bound=0.0)
    if block is not None:
        with pytest.raises(MlsynthConfigError, match="noise_block"):
            columns.solve_exact(idx, Y, 2, noise_block=block)


@pytest.mark.parametrize("block", [13, 24, 100])
def test_a_block_that_leaves_fewer_than_two_blocks_is_refused_before_the_solve(block, monkeypatch):
    Y, idx, pool, rows = _design(0, n=8, T=24)
    with pytest.raises(MlsynthDataError, match="two blocks"):
        noise.design_noise(pool, rows, [rows], Y, block, bound=0.0)

    def no_scoring(*a, **k):  # pragma: no cover - the check runs first
        raise AssertionError("scored before the block was checked")
    monkeypatch.setattr(columns, "score_columns", no_scoring)
    with pytest.raises(MlsynthDataError, match="two blocks"):
        columns.solve_exact(idx, Y, 2, noise_block=block)


def test_the_paper_objective_has_no_noise():
    Y, idx = _panel(0, 6), np.arange(6)
    pool = columns.score_columns(idx, Y, 1, objective="supergeo_total")
    with pytest.raises(MlsynthConfigError, match="supergeo_total"):
        noise.design_noise(pool, [0], [[0]], Y, 2, bound=0.0, objective="supergeo_total")
    with pytest.raises(MlsynthConfigError, match="supergeo_total"):
        columns.solve_exact(idx, Y, 1, objective="supergeo_total", noise_block=2)


def test_an_incomplete_pool_is_refused():
    Y, idx, pool, rows = _design(0, n=8)
    part = columns.ColumnPool(pool.unit_indices, pool.members[:-1], pool.cost[:-1], pool.side_a[:-1], False,
                              pool.cost_lo[:-1], pool.cost_up[:-1])
    root, k = _root(pool)
    with pytest.raises(ValueError, match="complete pool"):
        noise.design_noise(part, rows, [rows], Y, 4, bound=0.0)
    with pytest.raises(ValueError, match="complete pool"):
        noise.far_designs(part, rows, [rows], 0.0)
    with pytest.raises(ValueError, match="complete pool"):
        noise.restarts(part, root, k, 2, rows, _centred(Y, idx), node_limit=10, work_limit=None)


@pytest.mark.parametrize("kw", [dict(node_limit=-1), dict(node_limit=1.5), dict(node_limit=True),
                                dict(node_limit=None), dict(work_limit=-1), dict(work_limit=2.5),
                                dict(work_limit=True), dict(threads=0), dict(threads=1.5), dict(threads=True)])
def test_the_restarts_refuse_a_budget_or_threads_that_are_not_counts(kw):
    """A node budget is a non-negative integer, a work budget one or None, threads a positive integer or None: any
    other value is a configuration error, raised before a restart runs."""
    Y, idx, pool, rows = _design(0, n=8)
    root, k = _root(pool)
    args = {**dict(node_limit=40, work_limit=None, threads=None), **kw}
    with pytest.raises(MlsynthConfigError, match="restarts"):
        noise.restarts(pool, root, k, 2, rows, _centred(Y, idx), **args)


@pytest.mark.parametrize("bound", [math.nan, math.inf, -math.inf, None, "low", [1.0]])
def test_a_bound_that_is_not_a_finite_number_is_refused(bound):
    Y, idx, pool, rows = _design(0, n=8)
    with pytest.raises(ValueError, match="bound"):
        noise.far_designs(pool, rows, [rows], bound)
    with pytest.raises(ValueError, match="bound"):
        noise.design_noise(pool, rows, [rows], Y, 4, bound=bound)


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
@given(seed=st.integers(0, 10**6), n=st.integers(5, 10), block=st.integers(1, 6), c=st.floats(0.01, 100.0),
       objective=st.sampled_from(["ss_res", "r2", "weighted"]))
def test_the_noise_scales_with_the_cost_and_ignores_levels(seed, n, block, c, objective):
    """Scaling every path by c scales an ss_res or weighted cost, its bound and so its noise by c^2, and leaves an r2
    cost alone; a level added to a market's path changes no cost. The far designs are the same in all three."""
    T = 18
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, T)).cumsum(axis=1)
    weights = rng.uniform(0.2, 1.0, T) if objective == "weighted" else None
    pool = columns.score_columns(np.arange(n), Y, 2, objective=objective, weights=weights)
    chosen, _ = columns.solve_exact(np.arange(n), Y, 2, objective=objective, weights=weights)
    rows = _rows(chosen, np.arange(n))
    designs = [noise.kick(rows, n, s, np.random.default_rng(seed + s)) for s in (1, 2, 3)]
    k = 1.0 if objective == "r2" else c * c
    pool_c = columns.score_columns(np.arange(n), c * Y, 2, objective=objective, weights=weights)
    Y_s = Y + rng.normal(size=(n, 1)) * 50
    pool_s = columns.score_columns(np.arange(n), Y_s, 2, objective=objective, weights=weights)
    z = _cost(pool, rows)
    bound = z - 0.5 * abs(z) - 1e-9
    se = noise.design_noise(pool, rows, designs, Y, block, bound=bound, objective=objective, weights=weights)
    scaled = noise.design_noise(pool_c, rows, designs, c * Y, block, bound=k * bound, objective=objective,
                                weights=weights)
    shifted = noise.design_noise(pool_s, rows, designs, Y_s, block, bound=bound, objective=objective,
                                 weights=weights)
    assert se.designs == scaled.designs == shifted.designs
    if se.designs == 0:
        assert math.isnan(se.se) and math.isnan(scaled.se) and math.isnan(shifted.se)
        return
    assert scaled.se == pytest.approx(k * se.se, rel=1e-6, abs=1e-12 * max(1.0, k))
    assert shifted.se == pytest.approx(se.se, rel=1e-6, abs=1e-9)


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


@settings(max_examples=150, deadline=None)
@given(sizes=st.lists(st.integers(2, 4), min_size=1, max_size=6), s=st.integers(0, 12), seed=st.integers(0, 10**6))
def test_every_kick_is_a_cover_of_the_same_sizes(sizes, s, seed):
    """Over designs of groups of two to four markets, kick sizes and generators: a kick covers every market once,
    keeps the multiset of group sizes, changes at most two groups a swap, and leaves a design of one group alone."""
    n = sum(sizes)
    perm = np.random.default_rng(seed).permutation(n)
    groups, at = [], 0
    for m in sizes:
        groups.append(tuple(sorted(int(u) for u in perm[at:at + m])))
        at += m
    rows = [columns.column_index(g, n) for g in groups]
    x = noise.kick(rows, n, s, np.random.default_rng(seed))
    got = [tuple(noise._members(int(r), n)) for r in x]
    assert sorted(u for g in got for u in g) == list(range(n))
    assert sorted(len(g) for g in got) == sorted(sizes)
    assert len(set(got) - set(groups)) <= min(2 * s, len(groups))
    if len(groups) == 1:
        assert x.tolist() == rows
    elif s == 1:        # two different groups trade a market each: both change, the rest do not
        assert len(set(got) - set(groups)) == 2


@settings(max_examples=200, deadline=None)
@given(swaps=st.integers(-5, 12) | st.floats(allow_nan=True) | st.booleans() | st.text(max_size=3) | st.none())
def test_the_kicks_swaps_over_their_whole_domain(swaps):
    """A non-negative integer is a number of swaps; anything else, a bool or a float of integral value included, is
    refused before any market moves."""
    n = 8
    rows = [columns.column_index(g, n) for g in columns.seed_partition(n)]
    if isinstance(swaps, int) and not isinstance(swaps, bool) and swaps >= 0:
        assert len(noise.kick(rows, n, swaps, np.random.default_rng(0))) == len(rows)
    else:
        with pytest.raises(ValueError, match="swaps"):
            noise.kick(rows, n, swaps, np.random.default_rng(0))


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), picks=st.lists(st.integers(0, 40), max_size=12),
       where=st.floats(-1.0, 2.0), self_in=st.booleans())
def test_the_far_designs_over_their_domain(seed, picks, where, self_in):
    """Over lists of designs with repeats, the design among them or not, and bounds from above the design's cost to
    far below it: the far designs are exactly the definition's, in first-seen order."""
    n = 12
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 16)).cumsum(axis=1)
    pool = columns.score_columns(np.arange(n), Y, 2)
    rows = [columns.column_index(g, n) for g in columns.seed_partition(n)]
    menu = [noise.kick(rows, n, 1 + p % 6, np.random.default_rng(seed + p)) for p in range(41)]
    designs = [menu[p] for p in picks] + ([rows] if self_in else [])
    z = _cost(pool, rows)
    bound = z - where * max(abs(z), 1.0)
    got = noise.far_designs(pool, rows, designs, bound)
    assert [tuple(x.tolist()) for x in got] == _brute_far(pool, rows, designs, bound)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), order=st.permutations(range(5)), repeat=st.integers(0, 4))
def test_the_noise_ignores_the_order_of_the_designs_and_their_repeats(seed, order, repeat):
    n = 12
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 18)).cumsum(axis=1)
    pool = columns.score_columns(np.arange(n), Y, 2)
    rows = [columns.column_index(g, n) for g in columns.seed_partition(n)]
    designs = [noise.kick(rows, n, 1 + s, np.random.default_rng(seed + s)) for s in range(5)]
    a = noise.design_noise(pool, rows, designs, Y, 3, bound=-1e300)
    b = noise.design_noise(pool, rows, [designs[i] for i in order] + [designs[repeat], rows], Y, 3, bound=-1e300)
    assert a.designs == b.designs
    assert (math.isnan(a.se) and math.isnan(b.se)) or a.se == pytest.approx(b.se, rel=1e-12)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(6, 20), block=st.integers(2, 6), ab=st.floats(0.0, 5.0))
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
    if d["noise_stopped"]:
        assert stop > ab and d["search"] == "proved"


# --- the estimator ------------------------------------------------------------------------------------------------

def _seasonal_config(**kw):
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
    df = make_seasonal_sales_panel(units_per_arm=20, arms=("A", "B"), T=40, seed=4)
    return {**dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2,
                   compute_power=False, display_graphs=False), **kw}


def test_the_estimator_stops_each_arm_at_its_noise_and_reports_it():
    from mlsynth import PANGEO
    res = PANGEO(_seasonal_config(noise_stop_block=4)).fit()
    off = PANGEO(_seasonal_config()).fit()
    for arm, rep in res.mip_reports.items():
        assert rep.noise_se is not None and rep.noise_se > 0
        assert rep.noise_gap == pytest.approx(noise.NOISE_SES * rep.noise_se)
        assert rep.noise_designs >= 1 and isinstance(rep.noise_stopped, bool)
        z0 = off.mip_reports[arm].objective_value
        assert z0 * (1 - 1e-9) <= rep.objective_value <= z0 + rep.noise_gap * (1 + 1e-9)
        assert off.mip_reports[arm].noise_se is None and off.mip_reports[arm].noise_stopped is None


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
