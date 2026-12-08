"""Phase 5d (blockfactor.py): blocked designs under a grouped factor model on observed weather.

The tests check the sorted designs against every pairing of small panels (unblocked, and within clusters with one
market of an odd cluster left out), the pairing of the markets left out, the weather control against panels it fits
exactly and against the plain held-out cost where it has nothing to control, its invariances, the k-means partition,
the simulation's construction (each market's weather is a complete window of one city's observed weather, a cluster's
cities come from one region and its markets share their loadings and sensitivities, the scales only scale the draws),
each arm's design and scores, that the arguments reach the functions they are passed to, that only the costs read the
evaluation window, the summary, and the failures, each argument across its domain. The weather source here is
generated (:func:`_weather_source`), so no test reads the network or the dataset.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from . import blockfactor as bf
from . import covsel
from . import weather210 as wx


def _matchings(items):
    """Every perfect matching of an even-sized list."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for i, other in enumerate(rest):
        for m in _matchings(rest[:i] + rest[i + 1:]):
            yield [(first, other)] + m


def _gap_cost(levels, pairs):
    return float(sum((levels[a] - levels[b]) ** 2 for a, b in pairs))


def _best_within(levels, members):
    """The least sum of squared level gaps over pairings of the members, one left out when their count is odd."""
    members = [int(m) for m in members]
    if len(members) % 2 == 0:
        return min(_gap_cost(levels, m) for m in _matchings(members))
    return min(_gap_cost(levels, m) for out in members for m in _matchings([x for x in members if x != out]))


def _panel_with_levels(levels, T=6, seed=0, wiggle=1e-3, extra=0):
    """Markets whose means over the first T periods are the given levels, with small distinct wiggles around them,
    followed by `extra` periods of large noise."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(len(levels), T)) * wiggle
    Z -= Z.mean(axis=1, keepdims=True)
    Y = np.asarray(levels, dtype=float)[:, None] + Z
    return np.hstack([Y, rng.normal(0.0, 100.0, size=(len(levels), extra))])


def _cross_share(clusters, pairs):
    return float(np.mean([clusters[a] != clusters[b] for a, b in pairs]))


def _sorted_set(pairs):
    return sorted(tuple(sorted(p)) for p in pairs)


def _weather_source(seed=0, n_regions=7, per=13, days=400, holes=0.0):
    """Weather in the source's layout, standardized: each region a seasonal cycle of its own phase and amplitude plus
    a regional AR(1), each city that plus its own daily noise, for two variables; a share `holes` of city-days
    missing in runs of a week, as the observed records have."""
    rng = np.random.default_rng(seed)
    n = n_regions * per
    region = np.repeat(np.arange(n_regions), per)
    t = np.arange(days)
    values = np.empty((n, 2, days))
    for v in range(2):
        phase, amp = rng.uniform(0, 2 * np.pi, n_regions), rng.uniform(0.5, 2.0, n_regions)
        shocks = rng.normal(size=(n_regions, days))
        ar = np.zeros((n_regions, days))
        for d in range(1, days):
            ar[:, d] = 0.8 * ar[:, d - 1] + shocks[:, d]
        regional = amp[:, None] * np.sin(2 * np.pi * t / 365 + phase[:, None]) + ar
        values[:, v] = regional[region] + 0.5 * rng.normal(size=(n, days))
    for i, d in zip(*np.nonzero(rng.random((n, days // 7)) < holes)):
        values[i, rng.integers(2), 7 * d:7 * d + 7] = np.nan
    return SimpleNamespace(values=wx.standardize(values), region=region)


_SRC = _weather_source()
_HOLEY = [_weather_source(seed=h + 1, holes=h / 100) for h in range(4)]
_KW = dict(factors=0.3, weather=0.3, spread=0.0)
_T = bf.N_EST + bf.N_HELD + bf.N_EVAL
_ODD_SHARE = sum(size % 2 for size in bf.CLUSTER_SIZES) / 2 / (bf.N_MARKETS // 2)
_NOT_AN_INT = st.one_of(st.booleans(), st.floats(allow_nan=True, allow_infinity=True), st.none(), st.text(max_size=2))
_NOT_A_SCALE = st.one_of(st.floats(max_value=-1e-12), st.sampled_from([np.nan, np.inf, -np.inf]), st.booleans(),
                         st.none(), st.text(max_size=2))


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_the_study_runs_end_to_end_on_one_seed():
    row = bf.run_seed(source=_SRC, seed=1, n_perm=99, **_KW)
    assert set(row["cost"]) == set(bf.ARMS) == set(row["cross"])
    for arm in bf.ARMS:
        assert set(row["cost"][arm]) == set(bf.ANALYSES)
        assert all(np.isfinite(v) and v >= 0 for v in row["cost"][arm].values())
        assert 0.0 <= row["cross"][arm] <= 1.0
    for key in ("u", "r"):
        assert set(row["p"][key]) == set(row["test"][key]) == set(bf.CANDIDATES)
        for c in bf.CANDIDATES:
            assert 0 < row["p"][key][c] <= 1 and row["test"][key][c] == (row["p"][key][c] <= bf.ALPHA)
    # seed 1: the held-out paths separate the planted clusters and their residuals do not; the arm follows r
    assert row["test"]["u"]["planted"] and not row["test"]["r"]["planted"]
    assert row["tested"] == row["test"]["r"]["planted"]
    assert row["cross"]["blocked"] == row["cross"]["blocked_sorted"] == pytest.approx(_ODD_SHARE)
    json.dumps(row)


def test_the_test_separates_the_planted_clusters_and_not_a_random_partition():
    """Clusters that carry loadings and weather separate the held-out paths in every one of ten seeds; a random
    partition of the same sizes is separated at 0.05 in at most two."""
    planted, random = [], []
    for seed in range(10):
        Y, clusters, _, rand = bf.simulate(source=_SRC, seed=seed, factors=1.0, weather=1.0, spread=0.0)
        U = covsel.heldout_paths(Y, bf.N_EST, bf.N_HELD)
        planted.append(covsel.permutation_test(U, clusters, 199, np.random.default_rng(0)).p_max)
        random.append(covsel.permutation_test(U, rand, 199, np.random.default_rng(0)).p_max)
    assert max(planted) <= 0.01
    assert sum(p <= 0.05 for p in random) <= 2


# --- the sorted designs ---------------------------------------------------------------------------------------------

def test_unblocked_sorted_pairs_are_neighbours_in_level_order():
    assert bf.sorted_pairs(_panel_with_levels([5.0, -1.0, 3.0, 0.0, 9.0, 2.0]), 6) == [(1, 3), (5, 2), (0, 4)]


def test_within_a_cluster_the_market_left_out_is_the_one_whose_removal_costs_least():
    """Levels 0, 1 and 10 in one cluster and 50 alone in another: leaving out 10 keeps the pair (0, 1), and the two
    markets left out, 10 and 50, are paired with each other. Levels 0, 1, 5, 9, 10: the middle one is left out."""
    pairs = bf.sorted_pairs(_panel_with_levels([0.0, 1.0, 10.0, 50.0]), 6, [0, 0, 0, 1])
    assert _sorted_set(pairs) == [(0, 1), (2, 3)]
    pairs = bf.sorted_pairs(_panel_with_levels([9.0, 0.0, 5.0, 10.0, 1.0, 70.0]), 6, [0, 0, 0, 0, 0, 1])
    assert _sorted_set(pairs) == [(0, 3), (1, 4), (2, 5)]


def test_the_markets_left_out_are_paired_by_the_distance_of_their_paths():
    """Four markets alone in their clusters: two pairs of paths that move together, whatever their levels."""
    t = np.arange(8.0)
    Y = np.array([100 + np.sin(t), np.cos(t), 7 + np.sin(t), -40 + np.cos(t)])
    assert _sorted_set(bf.sorted_pairs(Y, 8, np.arange(4))) == [(0, 2), (1, 3)]


def test_the_markets_left_out_are_paired_on_the_fit_window_only():
    """Two later periods that would pair 0 with 1 and 2 with 3 are not read."""
    t = np.arange(8.0)
    Y = np.array([100 + np.sin(t), np.cos(t), 7 + np.sin(t), -40 + np.cos(t)])
    late = np.hstack([Y, np.repeat([[1e3], [1e3], [-1e3], [-1e3]], 2, axis=1)])
    assert _sorted_set(bf.sorted_pairs(late, 8, np.arange(4))) == [(0, 2), (1, 3)]


def test_clusters_of_even_count_are_never_joined():
    clusters = np.repeat([0, 1, 2], 4)
    pairs = bf.sorted_pairs(_panel_with_levels(np.random.default_rng(3).normal(size=12)), 6, clusters)
    assert _cross_share(clusters, pairs) == 0.0


def test_a_single_cluster_is_the_unblocked_design():
    Y = _panel_with_levels(np.random.default_rng(4).normal(size=10))
    assert bf.sorted_pairs(Y, 6, np.zeros(10, dtype=int)) == bf.sorted_pairs(Y, 6)


def test_two_markets_make_one_pair():
    assert bf.sorted_pairs(_panel_with_levels([3.0, 1.0]), 6) == [(1, 0)]
    assert _sorted_set(bf.sorted_pairs(_panel_with_levels([3.0, 1.0]), 6, [0, 1])) == [(0, 1)]


def test_the_levels_are_read_over_the_fit_window_only():
    Y = _panel_with_levels([0.0, 1.0, 2.0, 3.0])
    late = np.hstack([Y, np.array([[100.0], [-100.0], [100.0], [-100.0]])])
    assert bf.sorted_pairs(late, 6) == bf.sorted_pairs(Y, 6) == [(0, 1), (2, 3)]


# --- the weather control --------------------------------------------------------------------------------------------

def _own_weather(rng, n, T, V=2):
    return rng.normal(size=(n, V, T)).cumsum(axis=2)


def test_the_control_removes_weather_it_can_see():
    """Markets that are a level plus their own weather series times sensitivities that differ across markets: every
    pair's gap is in the span of its two markets' series, so the controlled cost is zero, while the plain cost is not."""
    rng = np.random.default_rng(6)
    W = _own_weather(rng, 4, 30)
    beta = rng.normal(1.0, 0.5, size=(4, 2))
    Y = rng.normal(0, 10, size=(4, 1)) + np.einsum("iv,ivt->it", beta, W)
    pairs = [(0, 2), (1, 3)]
    assert bf.weather_cost(Y, W, pairs, 20, 10) == pytest.approx(0.0, abs=1e-18)
    assert covsel.heldout_cost(Y, pairs, 20, 10) > 1e-3


@pytest.mark.parametrize("side", [0, 1])
def test_the_control_fits_both_markets_weather(side):
    """A gap that is one market's weather alone is fitted exactly, whichever market of the pair carries it."""
    rng = np.random.default_rng(17)
    W = _own_weather(rng, 2, 30)
    Y = np.zeros((2, 30))
    Y[side] = (1 - 2 * side) * (W[side, 0] - 0.5 * W[side, 1])
    assert bf.weather_cost(Y, W, [(0, 1)], 20, 10) == pytest.approx(0.0, abs=1e-18)
    assert covsel.heldout_cost(Y, [(0, 1)], 20, 10) > 1e-3


def test_the_control_is_fitted_on_the_fit_window_only():
    """Gaps that are zero over the fit window and one market's weather after it: the fitted coefficients are zero, so
    d_p is the mean gap over the evaluation window."""
    rng = np.random.default_rng(7)
    W = rng.normal(size=(2, 2, 30))
    Y = np.zeros((2, 30))
    Y[1, 20:] = W[1, 0, 20:]
    d = -W[1, 0, 20:30].mean()
    assert bf.weather_cost(Y, W, [(0, 1)], 20, 10) == pytest.approx(d * d, rel=1e-12)


@pytest.mark.parametrize("level", [0.0, 0.7, 9.7])
def test_weather_that_never_moves_controls_nothing(level):
    """At 0.7 and 9.7 the centred constant is rounding residue, not zero, and fits nothing."""
    Y = np.random.default_rng(9).normal(size=(4, 30))
    pairs = [(0, 2), (1, 3)]
    assert bf.weather_cost(Y, np.full((4, 2, 30), level), pairs, 20, 10) == pytest.approx(
        covsel.heldout_cost(Y, pairs, 20, 10), rel=1e-12)


def test_two_fit_periods_fit_one_direction_whatever_the_weathers_level():
    """Two fit periods leave one direction in the centred weather; a level added to the weather leaves the other
    singular values at rounding size, and they fit nothing."""
    rng = np.random.default_rng(16)
    Y, W = rng.normal(size=(4, 6)), rng.normal(size=(4, 2, 6))
    pairs = [(0, 2), (1, 3)]
    base = bf.weather_cost(Y, W, pairs, 2, 3)
    for level in (4.0, 97.3, -1e3):
        assert bf.weather_cost(Y, W + level, pairs, 2, 3) == pytest.approx(base, rel=1e-6)


def test_one_fit_period_leaves_nothing_to_fit_the_weather_on():
    rng = np.random.default_rng(13)
    Y, W = rng.normal(size=(4, 12)), rng.normal(size=(4, 2, 12))
    pairs = [(0, 2), (1, 3)]
    assert bf.weather_cost(Y, W, pairs, 1, 5) == pytest.approx(covsel.heldout_cost(Y, pairs, 1, 5), rel=1e-12)


def test_the_control_reads_no_period_after_the_evaluation_window():
    rng = np.random.default_rng(10)
    Y, W = rng.normal(size=(4, 30)), rng.normal(size=(4, 2, 30))
    pairs = [(0, 2), (1, 3)]
    Y2, W2 = Y.copy(), W.copy()
    Y2[:, 28:] = 1e6
    W2[:, :, 28:] = -1e6
    assert bf.weather_cost(Y2, W2, pairs, 20, 8) == bf.weather_cost(Y, W, pairs, 20, 8)


# --- the k-means partition ------------------------------------------------------------------------------------------

def test_k_means_recovers_clusters_far_apart_and_numbers_them_by_first_appearance():
    rng = np.random.default_rng(11)
    shapes = rng.normal(size=(3, 10)) * 10
    Y = rng.normal(0, 50, size=(15, 1)) + shapes[np.repeat([2, 0, 1], 5)] + rng.normal(0, 0.01, size=(15, 10))
    assert np.array_equal(bf.kmeans_partition(Y, 10, 3, seed=0), np.repeat([0, 1, 2], 5))


def test_k_means_reads_the_estimation_window_only():
    rng = np.random.default_rng(12)
    Y = rng.normal(size=(12, 20))
    late = Y.copy()
    late[:, 10:] = rng.normal(0, 100, size=(12, 10))
    assert np.array_equal(bf.kmeans_partition(Y, 10, 3, seed=1), bf.kmeans_partition(late, 10, 3, seed=1))


def test_k_means_into_as_many_clusters_as_markets_gives_each_its_own():
    Y = np.random.default_rng(14).normal(size=(5, 6))
    assert np.array_equal(bf.kmeans_partition(Y, 6, 5, seed=0), np.arange(5))


def test_k_means_is_given_the_seed(monkeypatch):
    seen = []
    real = bf.KMeans

    def spy(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(bf, "KMeans", spy)
    bf.kmeans_partition(np.random.default_rng(15).normal(size=(8, 6)), 6, 2, seed=7)
    assert seen == [dict(n_clusters=2, n_init=bf.N_INIT, random_state=7)]


# --- the simulation -------------------------------------------------------------------------------------------------

def _windows_of(W, source):
    """For each market's weather W[i] (variables x periods), the city and start day of the window of the source it is,
    found by its first value (the generated values are distinct) and checked over the whole window."""
    out = []
    for w in W:
        j, s = (int(x[0]) for x in np.nonzero(source.values[:, 0] == w[0, 0]))
        assert np.array_equal(source.values[j, :, s:s + w.shape[1]], w)
        out.append((j, s))
    return out


def test_the_simulation_is_seeded_and_plants_clusters_of_the_stated_sizes():
    first, second = bf.simulate(source=_SRC, seed=1, **_KW), bf.simulate(source=_SRC, seed=1, **_KW)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    Y, clusters, W, random = first
    assert Y.shape == (bf.N_MARKETS, _T) and W.shape == (bf.N_MARKETS, 2, _T)
    assert tuple(np.bincount(clusters)) == bf.CLUSTER_SIZES
    assert sorted(np.bincount(random)) == sorted(bf.CLUSTER_SIZES) and not np.array_equal(random, clusters)
    assert not np.array_equal(bf.simulate(source=_SRC, seed=2, **_KW)[2], W)


def test_each_market_is_a_city_and_each_cluster_a_region():
    """Every market's weather is one window of its own city's observed weather, the same days for every market; the
    cities are distinct, a cluster's cities share a region, and no two clusters share one."""
    _, clusters, W, _ = bf.simulate(source=_SRC, seed=3, **_KW)
    found = _windows_of(W, _SRC)
    cities, starts = [j for j, _ in found], {s for _, s in found}
    assert len(set(cities)) == bf.N_MARKETS and len(starts) == 1
    region = _SRC.region[cities]
    per_cluster = [set(region[clusters == c].tolist()) for c in range(len(bf.CLUSTER_SIZES))]
    assert all(len(r) == 1 for r in per_cluster) and len(set().union(*per_cluster)) == len(bf.CLUSTER_SIZES)


def test_the_windows_move_through_the_calendar():
    """Forty seeds start on many different days, so the panels see different seasons."""
    starts = {_windows_of(bf.simulate(source=_SRC, seed=s, **_KW)[2][:1], _SRC)[0][1] for s in range(40)}
    assert len(starts) >= 30 and max(starts) - min(starts) > 200


def test_markets_of_one_cluster_move_together_without_weather_spread_or_noise():
    """Shared loadings: within a cluster two markets differ by a constant; across clusters not."""
    Y, clusters, _, _ = bf.simulate(source=_SRC, seed=3, factors=1.0, weather=0.0, spread=0.0, noise=0.0)
    for c in range(len(bf.CLUSTER_SIZES)):
        members = np.flatnonzero(clusters == c)
        gaps = Y[members] - Y[members[0]]
        assert np.allclose(gaps - gaps[:, :1], 0.0, atol=1e-9)
    a, b = np.flatnonzero(clusters == 0)[0], np.flatnonzero(clusters == 1)[0]
    assert np.ptp(Y[a] - Y[b]) > 1.0


def test_spread_moves_loadings_within_a_cluster():
    Y, clusters, _, _ = bf.simulate(source=_SRC, seed=3, factors=1.0, weather=0.0, spread=0.5, noise=0.0)
    members = np.flatnonzero(clusters == 0)
    assert np.ptp(Y[members[1]] - Y[members[0]]) > 1e-3


def test_a_cluster_shares_its_sensitivities_to_its_markets_own_weather():
    """With weather alone, each market's path less its level is its own weather times sensitivities shared by its
    cluster: one least-squares fit per cluster leaves nothing, and clusters' sensitivities differ."""
    Y, clusters, W, _ = bf.simulate(source=_SRC, seed=4, factors=0.0, weather=1.0, spread=0.0, noise=0.0)
    betas = []
    for c in range(len(bf.CLUSTER_SIZES)):
        m = np.flatnonzero(clusters == c)
        X = np.concatenate([(W[i] - W[i].mean(axis=1, keepdims=True)).T for i in m])
        z = np.concatenate([Y[i] - Y[i].mean() for i in m])
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        assert np.allclose(X @ beta, z, atol=1e-9)
        betas.append(beta)
    assert np.ptp(np.array(betas), axis=0).min() > 1e-3


def test_a_source_without_complete_windows_is_refused():
    """Every city missing one day a week: no window of the panel's length is complete anywhere."""
    src = _weather_source()
    values = src.values.copy()
    values[:, 1, ::7] = np.nan
    with pytest.raises(ValueError, match="window"):
        bf.simulate(source=SimpleNamespace(values=values, region=src.region), seed=0, **_KW)


def test_regions_too_small_for_the_clusters_are_refused():
    src = _weather_source(n_regions=7, per=10)
    with pytest.raises(ValueError, match="window"):
        bf.simulate(source=src, seed=0, **_KW)


# --- the arms -------------------------------------------------------------------------------------------------------

def _spied_run(seed, monkeypatch, **kw):
    """run_seed, with every call of covsel.design_pairs recorded by its partition and its fit window."""
    seen = {}
    real = covsel.design_pairs

    def spy(Y, n_fit, labels=None):
        pairs = real(Y, n_fit, labels)
        seen[(None if labels is None else tuple(np.asarray(labels).tolist()), n_fit)] = pairs
        return pairs

    monkeypatch.setattr(bf.covsel, "design_pairs", spy)
    return bf.run_seed(source=_SRC, seed=seed, n_perm=99, **kw), seen


@pytest.mark.parametrize("seed, kw", [
    (0, dict(factors=0.1, weather=0.1, spread=0.0)),  # kept by the check and by the test
    (0, dict(factors=1.0, weather=1.0, spread=0.5)),  # kept by neither
    (6, dict(factors=0.3, weather=0.3, spread=0.0)),  # kept by the check, not by the test
])
def test_each_arm_is_its_design_scored_by_both_analyses(seed, kw, monkeypatch):
    row, seen = _spied_run(seed, monkeypatch, **kw)
    Y, clusters, W, _ = bf.simulate(source=_SRC, seed=seed, **kw)
    est = bf.kmeans_partition(Y, bf.N_EST, len(bf.CLUSTER_SIZES), seed=seed)
    designs = {"sorted": bf.sorted_pairs(Y, bf.N_FIT), "trajectory": seen[(None, bf.N_FIT)],
               "blocked_sorted": bf.sorted_pairs(Y, bf.N_FIT, clusters),
               "blocked": seen[(tuple(clusters.tolist()), bf.N_FIT)], "estimated": seen[(tuple(est.tolist()), bf.N_FIT)]}
    designs["checked"] = designs["blocked" if row["kept"] else "trajectory"]
    designs["tested"] = designs["blocked" if row["tested"] else "trajectory"]
    for arm, pairs in designs.items():
        assert row["cost"][arm]["did"] == covsel.heldout_cost(Y, pairs, bf.N_FIT, bf.N_EVAL)
        assert row["cost"][arm]["weather"] == bf.weather_cost(Y, W, pairs, bf.N_FIT, bf.N_EVAL)
        assert row["cross"][arm] == _cross_share(clusters, pairs)
    flags = {(0, 0.1): (True, True), (0, 1.0): (False, False), (6, 0.3): (True, False)}[(seed, kw["factors"])]
    assert (row["kept"], row["tested"]) == flags


def test_the_check_is_phase_5cs_on_the_planted_clusters(monkeypatch):
    calls = []
    real = covsel.checked_blocks

    def spy(Y, labels, n_est, n_held):
        out = real(Y, labels, n_est, n_held)
        calls.append((tuple(np.asarray(labels).tolist()), n_est, n_held, out is not None))
        return out

    monkeypatch.setattr(bf.covsel, "checked_blocks", spy)
    kw = dict(factors=1.0, weather=1.0, spread=0.5)
    for seed, kept in ((0, False), (9, True)):
        row = bf.run_seed(source=_SRC, seed=seed, n_perm=9, **kw)
        clusters = bf.simulate(source=_SRC, seed=seed, **kw)[1]
        assert calls[-1] == (tuple(clusters.tolist()), bf.N_EST, bf.N_HELD, kept) and row["kept"] == kept
    assert len(calls) == 2


def test_the_arguments_reach_the_simulation_and_the_test(monkeypatch):
    """noise reaches the simulation and n_perm every permutation test; a p-value of exactly ALPHA rejects."""
    sims, perms = [], []
    real = bf.simulate

    def sim(seed, **kw):
        sims.append((seed, kw))
        return real(seed, **kw)

    def perm(V, labels, n_perm, rng):
        perms.append(n_perm)
        return SimpleNamespace(p_max=bf.ALPHA)

    monkeypatch.setattr(bf, "simulate", sim)
    monkeypatch.setattr(bf.covsel, "permutation_test", perm)
    row = bf.run_seed(source=_SRC, seed=3, factors=0.2, weather=0.4, spread=0.6, noise=1.7, n_perm=37)
    assert sims == [(3, dict(source=_SRC, factors=0.2, weather=0.4, spread=0.6, noise=1.7))]
    assert perms == [37] * (2 * len(bf.CANDIDATES))
    assert all(row["test"][key][c] for key in ("u", "r") for c in bf.CANDIDATES) and row["tested"]


def test_only_the_costs_read_the_evaluation_window(monkeypatch):
    kw = dict(factors=0.3, weather=0.3, spread=0.5)
    row = bf.run_seed(source=_SRC, seed=4, n_perm=99, **kw)
    real = bf.simulate

    def noisy(seed, **k):
        Y, clusters, W, random = real(seed, **k)
        Y = Y.copy()
        Y[:, bf.N_FIT:] = np.random.default_rng(99).normal(0, 100, size=(len(Y), Y.shape[1] - bf.N_FIT))
        return Y, clusters, W, random

    monkeypatch.setattr(bf, "simulate", noisy)
    other = bf.run_seed(source=_SRC, seed=4, n_perm=99, **kw)
    for field in ("p", "test", "kept", "tested", "cross"):
        assert other[field] == row[field]
    assert all(other["cost"][arm][a] != row["cost"][arm][a] for arm in bf.ARMS for a in bf.ANALYSES)


def test_a_panel_without_variation_is_refused():
    with pytest.raises(ValueError, match="distinct"):
        bf.run_seed(source=_SRC, seed=0, factors=0.0, weather=0.0, spread=0.0, noise=0.0, n_perm=9)


def test_the_summary_is_a_ratio_of_means_over_the_trajectory_design():
    """Two seeds whose costs are not proportional, so the ratio of the mean costs differs from the mean of the
    per-seed ratios; the summary reports the former, by scenario in order of first appearance."""
    j = bf.ARMS.index("trajectory") + 1

    def row(did, weather, kept, tested, separated, scenario="s"):
        return dict(scenario=scenario, seed=0, kept=kept, tested=tested,
                    cost={arm: {"did": did(i + 1), "weather": weather(i + 1)} for i, arm in enumerate(bf.ARMS)},
                    cross={arm: 0.25 * (i % 2) for i, arm in enumerate(bf.ARMS)},
                    test={"u": {c: c == separated for c in bf.CANDIDATES}, "r": {c: False for c in bf.CANDIDATES}})

    out = bf.summarize([row(lambda x: x, lambda x: x / 2, True, False, "planted"),
                        row(lambda x: 1.0, lambda x: 1.0, True, True, "planted", scenario="t"),
                        row(lambda x: 10.0, lambda x: 4.0, False, False, "random")])
    assert list(out) == ["s", "t"] and (out["s"]["seeds"], out["t"]["seeds"]) == (2, 1)
    s = out["s"]
    for i, arm in enumerate(bf.ARMS):
        x = i + 1
        assert s["cost"][arm] == {"did": (x + 10) / 2, "weather": (x / 2 + 4) / 2}
        assert s["ratio"][arm]["did"] == pytest.approx((x + 10) / (j + 10))
        assert s["ratio"][arm]["weather"] == pytest.approx((x / 2 + 4) / (j + 10))
        assert s["wins"][arm] == {"did": 0.5 * (x < j), "weather": 0.5 * (x < j)}
        assert s["cross"][arm] == 0.25 * (i % 2)
    assert (s["kept"], s["tested"], out["t"]["tested"]) == (0.5, 0.0, 1.0)
    assert s["test"] == {"u": {"planted": 0.5, "estimated": 0.0, "random": 0.5}, "r": dict.fromkeys(bf.CANDIDATES, 0.0)}


# --- failures -------------------------------------------------------------------------------------------------------

_Y = np.random.default_rng(0).normal(size=(4, 10))
_W = np.random.default_rng(1).normal(size=(4, 2, 10))


def _with(A, value):
    A = A.copy()
    A.reshape(len(A), -1)[0, 3] = value
    return A


@pytest.mark.parametrize("call, match", [
    (lambda: bf.sorted_pairs(_Y[:3], 5), "even"),
    (lambda: bf.sorted_pairs(_Y[:3], 5, [0, 0, 1]), "even"),
    (lambda: bf.sorted_pairs(_Y, 5, [0, 1]), "one label per market"),
    (lambda: bf.sorted_pairs(_Y, 0), "n_fit"),
    (lambda: bf.sorted_pairs(_Y, 11), "n_fit"),
    (lambda: bf.sorted_pairs(_with(_Y, np.nan), 5), "finite"),
    (lambda: bf.weather_cost(_with(_Y, np.inf), _W, [(0, 2)], 5, 5), "finite"),
    (lambda: bf.weather_cost(_Y, _W[:, :, :9], [(0, 2)], 5, 5), "weather"),
    (lambda: bf.weather_cost(_Y, _W[:3], [(0, 2)], 5, 5), "weather"),
    (lambda: bf.weather_cost(_Y, _W[:, 0], [(0, 2)], 5, 5), "weather"),
    (lambda: bf.weather_cost(_Y, _W[:, :0], [(0, 2)], 5, 5), "weather"),
    (lambda: bf.weather_cost(_Y, _with(_W, np.inf), [(0, 2)], 5, 5), "finite"),
    (lambda: bf.weather_cost(_Y, _W, [], 5, 5), "no pairs"),
    (lambda: bf.weather_cost(_Y, _W, [(0, 0)], 5, 5), "disjoint pairs"),
    (lambda: bf.weather_cost(_Y, _W, [(0, 1), (1, 2)], 5, 5), "disjoint pairs"),
    (lambda: bf.weather_cost(_Y, _W, [(0, 4)], 5, 5), "disjoint pairs"),
    (lambda: bf.weather_cost(_Y, _W, [(0, -1)], 5, 5), "disjoint pairs"),
    (lambda: bf.weather_cost(_Y, _W, [(0, 1, 2)], 5, 5), "disjoint pairs"),
    (lambda: bf.weather_cost(_Y, _W, [(0, True)], 5, 5), "disjoint pairs"),
    (lambda: bf.weather_cost(_Y, _W, [0, 1], 5, 5), "disjoint pairs"),
    (lambda: bf.weather_cost(_Y, _W, [(0, 2)], 6, 5), "windows"),
    (lambda: bf.kmeans_partition(_Y, 5, 1, seed=0), "k must be"),
    (lambda: bf.kmeans_partition(_Y, 5, 5, seed=0), "k must be"),
    (lambda: bf.kmeans_partition(_Y, 11, 2, seed=0), "n_est"),
    (lambda: bf.kmeans_partition(_Y, 5, 2, seed=-1), "seed"),
    (lambda: bf.kmeans_partition(np.vstack([_Y[:2], _Y[:2]]), 5, 3, seed=0), "distinct"),
    (lambda: bf.simulate(source=_SRC, seed=-1, **_KW), "seed"),
    (lambda: bf.simulate(source=_SRC, seed=0, factors=-0.1, weather=0.0, spread=0.0), "factors"),
    (lambda: bf.simulate(source=_SRC, seed=0, factors=True, weather=0.0, spread=0.0), "factors"),
    (lambda: bf.simulate(source=_SRC, seed=0, factors=0.0, weather=np.nan, spread=0.0), "weather"),
    (lambda: bf.simulate(source=_SRC, seed=0, factors=0.0, weather=0.0, spread=-1.0), "spread"),
    (lambda: bf.simulate(source=_SRC, seed=0, factors=0.0, weather=0.0, spread=0.0, noise=np.inf), "noise"),
    (lambda: bf.simulate(source=SimpleNamespace(values=_SRC.values[:, 0], region=_SRC.region), seed=0, **_KW),
     "source"),
    (lambda: bf.simulate(source=SimpleNamespace(values=_SRC.values[:, :1], region=_SRC.region), seed=0, **_KW),
     "source"),
    (lambda: bf.simulate(source=SimpleNamespace(values=_SRC.values, region=_SRC.region[1:]), seed=0, **_KW),
     "region"),
    (lambda: bf.simulate(source=SimpleNamespace(values=_SRC.values, region=_SRC.region - 1), seed=0, **_KW),
     "region"),
    (lambda: bf.simulate(source=SimpleNamespace(values=_SRC.values, region=_SRC.region * 1.0), seed=0, **_KW),
     "region"),
    (lambda: bf.simulate(source=SimpleNamespace(values=_SRC.values[:, :, :_T - 1], region=_SRC.region), seed=0,
                         **_KW), "days"),
    (lambda: bf.run_seed(source=_SRC, seed=0, n_perm=0, **_KW), "n_perm"),
])
def test_failures_are_refused_by_name(call, match):
    with pytest.raises(ValueError, match=match):
        call()


# --- properties: valid arguments ------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), half=st.integers(1, 4), ties=st.booleans(), n_fit=st.integers(1, 6),
       extra=st.integers(0, 3))
def test_unblocked_sorted_pairs_are_the_cheapest_pairing_property(seed, half, ties, n_fit, extra):
    rng = np.random.default_rng(seed)
    n = 2 * half
    levels = rng.integers(0, 3, size=n).astype(float) if ties else rng.normal(size=n)
    pairs = bf.sorted_pairs(_panel_with_levels(levels, T=n_fit, seed=seed, extra=extra), n_fit)
    assert sorted(i for p in pairs for i in p) == list(range(n))
    assert _gap_cost(levels, pairs) == pytest.approx(_best_within(levels, range(n)), rel=1e-9, abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), sizes=st.lists(st.integers(1, 6), min_size=1, max_size=4),
       n_fit=st.integers(1, 6), extra=st.integers(0, 3))
def test_blocked_sorted_pairs_are_the_cheapest_within_each_cluster_property(seed, sizes, n_fit, extra):
    """Every market once; the fewest pairs across clusters (half the odd clusters); within each cluster the least
    sum of squared level gaps any pairing reaches with at most one market left out."""
    if sum(sizes) % 2:
        sizes = sizes + [1]
    rng = np.random.default_rng(seed)
    clusters = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
    levels = rng.normal(size=len(clusters))
    pairs = bf.sorted_pairs(_panel_with_levels(levels, T=n_fit, seed=seed, extra=extra), n_fit, clusters)
    assert sorted(i for p in pairs for i in p) == list(range(len(clusters)))
    assert sum(clusters[a] != clusters[b] for a, b in pairs) == sum(s % 2 for s in sizes) // 2
    for c in range(len(sizes)):
        within = [(a, b) for a, b in pairs if clusters[a] == clusters[b] == c]
        assert _gap_cost(levels, within) == pytest.approx(
            _best_within(levels, np.flatnonzero(clusters == c)), rel=1e-9, abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n_fit=st.integers(2, 20), n_eval=st.integers(1, 10),
       shift=st.floats(-1e3, 1e3), scale=st.floats(1e-2, 1e2), wshift=st.floats(-1e2, 1e2),
       wscale=st.floats(1e-2, 1e2))
def test_the_control_is_invariant_to_levels_and_the_weathers_units_property(seed, n_fit, n_eval, shift, scale, wshift,
                                                                           wscale):
    """Moving every market, or the weather, by a constant changes nothing; rescaling the weather changes nothing;
    rescaling the outcome scales the cost by the square; the order within a pair does not matter."""
    rng = np.random.default_rng(seed)
    T = n_fit + n_eval
    Y, W = rng.normal(size=(6, T)).cumsum(axis=1), rng.normal(size=(6, 2, T))
    pairs = [(0, 2), (1, 4), (3, 5)]
    base = bf.weather_cost(Y, W, pairs, n_fit, n_eval)
    assert np.isfinite(base) and base >= 0
    assert bf.weather_cost(Y + shift, W, pairs, n_fit, n_eval) == pytest.approx(base, rel=1e-6, abs=1e-9)
    assert bf.weather_cost(Y, wscale * W + wshift, pairs, n_fit, n_eval) == pytest.approx(base, rel=1e-6, abs=1e-9)
    assert bf.weather_cost(scale * Y, W, pairs, n_fit, n_eval) == pytest.approx(scale ** 2 * base, rel=1e-6)
    assert bf.weather_cost(Y, W, [(b, a) for a, b in pairs], n_fit, n_eval) == pytest.approx(base, rel=1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n_pairs=st.integers(1, 4), V=st.integers(1, 3), n_fit=st.integers(1, 12),
       n_eval=st.integers(1, 6))
def test_a_gap_made_of_its_markets_weather_is_removed_property(seed, n_pairs, V, n_fit, n_eval):
    """A pair's gap that is a constant plus each market's own series times any sensitivities is fitted exactly once
    the fit window has more periods than the pair has series, so the controlled cost is zero; with fewer, the cost is
    finite and at least zero."""
    rng = np.random.default_rng(seed)
    n, T = 2 * n_pairs, n_fit + n_eval + 2
    W = rng.normal(size=(n, V, T)).cumsum(axis=2)
    Y = rng.normal(0, 10, size=(n, 1)) + np.einsum("iv,ivt->it", rng.normal(size=(n, V)), W)
    pairs = [(2 * p, 2 * p + 1) for p in range(n_pairs)]
    cost = bf.weather_cost(Y, W, pairs, n_fit, n_eval)
    assert np.isfinite(cost) and cost >= 0
    if n_fit > 2 * V + 1:
        assert cost == pytest.approx(0.0, abs=1e-12 * (1 + covsel.heldout_cost(Y, pairs, n_fit, n_eval)))


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10 ** 6), holes=st.floats(0.0, 0.03))
def test_every_panel_takes_complete_windows_of_distinct_cities_property(seed, holes):
    """On weather with missing runs, every market's weather is a complete window of a distinct city, every cluster
    one region, and every region at most one cluster."""
    src = _HOLEY[round(holes * 100)]
    _, clusters, W, _ = bf.simulate(source=src, seed=seed, **_KW)
    assert np.isfinite(W).all()
    found = _windows_of(W, src)
    assert len({j for j, _ in found}) == bf.N_MARKETS and len({s for _, s in found}) == 1
    region = src.region[[j for j, _ in found]]
    per_cluster = [set(region[clusters == c].tolist()) for c in range(len(bf.CLUSTER_SIZES))]
    assert all(len(r) == 1 for r in per_cluster) and len(set().union(*per_cluster)) == len(bf.CLUSTER_SIZES)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(2, 12), T=st.integers(1, 8), data=st.data())
def test_k_means_numbers_k_clusters_by_first_appearance_from_the_estimation_window_property(seed, n, T, data):
    """On k distinct paths or more, k clusters numbered 0 .. k - 1 in order of first appearance, unchanged by the
    periods after the estimation window; on fewer (one period leaves every path at zero), refused."""
    n_est = data.draw(st.integers(1, T))
    k = data.draw(st.integers(2, n))
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, T + 2))
    if n_est == 1:
        with pytest.raises(ValueError, match="distinct"):
            bf.kmeans_partition(Y, n_est, k, seed=seed)
        return
    labels = bf.kmeans_partition(Y, n_est, k, seed=seed)
    _, first = np.unique(labels, return_index=True)
    assert sorted(set(labels.tolist())) == list(range(k)) and list(np.argsort(first)) == list(range(k))
    late = Y.copy()
    late[:, n_est:] = rng.normal(0, 100, size=(n, T + 2 - n_est))
    assert np.array_equal(bf.kmeans_partition(late, n_est, k, seed=seed), labels)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10 ** 6), factors=st.floats(0.1, 3.0), weather=st.floats(0.1, 3.0),
       spread=st.floats(0.0, 1.0), noise=st.floats(0.1, 3.0), c=st.floats(0.5, 3.0))
def test_the_scales_only_scale_the_draws_property(seed, factors, weather, spread, noise, c):
    """The draws do not depend on the scales: each part of the panel is linear in its own scale, and the parts add."""
    def sim(**kw):
        return bf.simulate(source=_SRC, seed=seed, **dict(dict(factors=0.0, weather=0.0, spread=spread, noise=0.0), **kw))[0]

    level = sim()
    assert np.ptp(level, axis=1).max() == 0.0
    for name, value in (("factors", factors), ("weather", weather), ("noise", noise)):
        part = sim(**{name: value}) - level
        assert np.allclose(sim(**{name: c * value}) - level, c * part, rtol=1e-9, atol=1e-9)
    whole = bf.simulate(source=_SRC, seed=seed, factors=factors, weather=weather, spread=spread, noise=noise)[0]
    parts = sum(sim(**{name: v}) - level for name, v in (("factors", factors), ("weather", weather), ("noise", noise)))
    assert np.allclose(whole, level + parts, rtol=1e-9, atol=1e-9)


@settings(max_examples=6, deadline=None)
@given(seed=st.integers(0, 10 ** 4), factors=st.sampled_from([0.0, 0.1, 1.0]), weather=st.sampled_from([0.0, 0.3, 1.0]),
       spread=st.sampled_from([0.0, 0.5]), noise=st.sampled_from([0.5, 1.0, 2.0]), n_perm=st.integers(9, 49))
def test_every_row_keeps_its_own_invariants_property(seed, factors, weather, spread, noise, n_perm):
    row = bf.run_seed(source=_SRC, seed=seed, factors=factors, weather=weather, spread=spread, noise=noise, n_perm=n_perm)
    for arm in bf.ARMS:
        assert all(np.isfinite(v) and v >= 0 for v in row["cost"][arm].values())
    assert row["cross"]["blocked"] == row["cross"]["blocked_sorted"] == pytest.approx(_ODD_SHARE)
    for arm, flag in (("checked", row["kept"]), ("tested", row["tested"])):
        source = "blocked" if flag else "trajectory"
        assert row["cost"][arm] == row["cost"][source] and row["cross"][arm] == row["cross"][source]
    for key in ("u", "r"):
        for c in bf.CANDIDATES:
            p = row["p"][key][c]
            assert 0 < p <= 1 and round(p * (n_perm + 1)) == pytest.approx(p * (n_perm + 1))
            assert row["test"][key][c] == (p <= bf.ALPHA)
    assert row["tested"] == row["test"]["r"]["planted"]


# --- properties: invalid arguments ----------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(n_fit=st.one_of(st.integers(-5, 0), st.integers(7, 12), _NOT_AN_INT), labelled=st.booleans())
def test_sorted_pairs_refuses_a_fit_window_outside_the_panel_property(n_fit, labelled):
    with pytest.raises(ValueError, match="n_fit"):
        bf.sorted_pairs(_panel_with_levels([0.0, 1.0, 2.0, 3.0]), n_fit, [0, 0, 1, 1] if labelled else None)


@settings(max_examples=40, deadline=None)
@given(windows=st.tuples(st.one_of(st.integers(-3, 12), _NOT_AN_INT), st.one_of(st.integers(-3, 12), _NOT_AN_INT)))
def test_weather_cost_takes_windows_inside_the_panel_and_refuses_the_rest_property(windows):
    n_fit, n_eval = windows
    valid = all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in windows) and n_fit + n_eval <= 10
    if valid:
        assert np.isfinite(bf.weather_cost(_Y, _W, [(0, 1), (2, 3)], n_fit, n_eval))
    else:
        with pytest.raises(ValueError, match="windows"):
            bf.weather_cost(_Y, _W, [(0, 1), (2, 3)], n_fit, n_eval)


@settings(max_examples=40, deadline=None)
@given(shape=st.lists(st.integers(0, 11), min_size=0, max_size=4))
def test_weather_cost_takes_weather_of_one_block_per_market_and_refuses_the_rest_property(shape):
    """The weather must be markets x series x periods: 4 markets, at least one series, the panel's 10 periods."""
    W = np.random.default_rng(2).normal(size=shape) if shape else np.float64(1.0)
    if len(shape) == 3 and shape[0] == 4 and shape[1] >= 1 and shape[2] == 10:
        assert bf.weather_cost(_Y, W, [(0, 1), (2, 3)], 5, 5) >= 0
    else:
        with pytest.raises(ValueError, match="weather"):
            bf.weather_cost(_Y, W, [(0, 1), (2, 3)], 5, 5)


@settings(max_examples=60, deadline=None)
@given(pairs=st.lists(st.tuples(st.integers(-2, 5), st.integers(-2, 5)), min_size=0, max_size=3))
def test_weather_cost_takes_disjoint_pairs_of_markets_and_refuses_the_rest_property(pairs):
    flat = [i for p in pairs for i in p]
    valid = bool(pairs) and len(set(flat)) == len(flat) and all(0 <= i < 4 for i in flat)
    if valid:
        assert bf.weather_cost(_Y, _W, pairs, 5, 5) >= 0
    else:
        with pytest.raises(ValueError, match="no pairs|disjoint pairs"):
            bf.weather_cost(_Y, _W, pairs, 5, 5)


@settings(max_examples=40, deadline=None)
@given(n_est=st.one_of(st.integers(-3, 0), st.integers(11, 14), _NOT_AN_INT),
       k=st.one_of(st.integers(-3, 1), st.integers(5, 8), _NOT_AN_INT),
       seed=st.one_of(st.integers(max_value=-1), _NOT_AN_INT), which=st.sampled_from(["n_est", "k", "seed"]))
def test_k_means_refuses_an_estimation_window_k_or_seed_outside_its_range_property(n_est, k, seed, which):
    kw = dict(n_est=5, k=2, seed=0)
    kw[which] = dict(n_est=n_est, k=k, seed=seed)[which]
    with pytest.raises(ValueError, match=which):
        bf.kmeans_partition(_Y, kw["n_est"], kw["k"], seed=kw["seed"])


@settings(max_examples=60, deadline=None)
@given(value=_NOT_A_SCALE, which=st.sampled_from(["factors", "weather", "spread", "noise"]),
       seed=st.one_of(st.integers(max_value=-1), _NOT_AN_INT), bad_seed=st.booleans())
def test_simulate_refuses_a_scale_or_seed_outside_its_range_property(value, which, seed, bad_seed):
    kw = dict(factors=0.1, weather=0.1, spread=0.1, noise=1.0)
    if bad_seed:
        with pytest.raises(ValueError, match="seed"):
            bf.simulate(source=_SRC, seed=seed, **kw)
    else:
        kw[which] = value
        with pytest.raises(ValueError, match=which):
            bf.simulate(source=_SRC, seed=0, **kw)
