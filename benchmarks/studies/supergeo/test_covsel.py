"""Phase 5c (covsel.py): choosing the partitions a design blocks on by a permutation test (Anand and Talbot).

The tests check the closed-form mean and variance of the statistic against every subset of a small panel (in exact
rational arithmetic on a panel with a large common level), the invariances of the test (translation, scale, renaming
levels, reordering markets), the p-value's range, the equal-count bins, the selection's residuals and its
per-step threshold, the blocking's least count of pairs across levels against brute force, the simulation's
construction, and the failures.
"""
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from . import covsel


def _panel(seed, n=8, T=12):
    return np.random.default_rng(seed).normal(size=(n, T)).cumsum(axis=1)


def _test(V, labels, seed=0, n_perm=199):
    return covsel.permutation_test(V, labels, n_perm, np.random.default_rng(seed))


def _subset_moments(V, k):
    """The mean and the variance of X over every k-subset of the rows of V taken as one level."""
    xs = []
    for sub in combinations(range(len(V)), k):
        labels = np.ones(len(V), dtype=int)
        labels[list(sub)] = 0
        xs.append(covsel.level_stats(V, labels)[0][0])
    return np.mean(xs), np.var(xs)


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_a_planted_partition_is_selected_and_noise_is_not():
    """Level shocks that start after the estimation window: the residual test picks the planted partition and
    leaves the random labels and the binned noise."""
    Y, cand = covsel.simulate(3, shock=1.0)
    R = covsel.neighbour_residuals(Y, covsel.N_EST, covsel.N_HELD, k=covsel.K_NEIGHBOURS)
    chosen = covsel.select(R, cand, alpha=0.05, n_perm=499, rng=np.random.default_rng(0))
    names = [c.name for c in chosen]
    assert names[0] == "planted"
    assert "random" not in names and "noise_binned" not in names
    assert all(0 < c.p <= 0.05 for c in chosen)


def test_the_study_runs_end_to_end_on_one_seed():
    row = covsel.run_seed(5, n_perm=199)
    assert set(row["cost"]) == set(covsel.ARMS) == set(row["joined"])
    assert all(np.isfinite(v) and v >= 0 for v in row["cost"].values())
    assert set(row["selected"]) == set(row["first"]) == {"u", "r"}
    for key in ("u", "r"):
        assert set(row["selected"][key]) == set(covsel.SUMMARIES)
        assert set(row["first"][key]) == set(covsel.CANDIDATES)
    assert row["joined"]["oracle"] == 0.0
    assert set(row["kept"]) == {"u", "r"}
    for key in ("u", "r"):
        if not row["kept"][key]:
            assert row["cost"][f"checked_{key}"] == row["cost"]["outcome"]
        if row["kept"][key]:
            assert row["cost"][f"checked_{key}"] == row["cost"][f"selected_{key}"]


def test_only_the_costs_read_the_evaluation_window(monkeypatch):
    """The selections and the held-out check see the first N_FIT periods alone: replacing the evaluation window
    leaves the p-values, the selections and the check's decisions as they were, and changes the costs. On seed 4
    both paths select the planted partition, and a check that read the evaluation window would drop both."""
    row = covsel.run_seed(4, n_perm=199)
    Y, cand = covsel.simulate(4)
    Y = Y.copy()
    Y[:, covsel.N_FIT:] = np.random.default_rng(0).normal(0.0, 100.0, Y[:, covsel.N_FIT:].shape)
    monkeypatch.setattr(covsel, "simulate", lambda seed, **kw: (Y, cand))
    other = covsel.run_seed(4, n_perm=199)
    assert other["first"] == row["first"] and other["selected"] == row["selected"]
    assert other["kept"] == row["kept"]
    assert other["cost"]["outcome"] != row["cost"]["outcome"]


def _row(scenario, selected_r, first_planted, outcome, oracle):
    names = {"u": {s: [] for s in covsel.SUMMARIES}, "r": {s: list(selected_r) for s in covsel.SUMMARIES}}
    first = {key: {c: {s: 1.0 for s in covsel.SUMMARIES} for c in covsel.CANDIDATES} for key in ("u", "r")}
    first["r"]["planted"] = {s: first_planted for s in covsel.SUMMARIES}
    cost = {arm: outcome for arm in covsel.ARMS}
    cost["oracle"] = oracle
    return dict(scenario=scenario, seed=0, first=first, selected=names, cost=cost,
                joined={arm: 0.5 for arm in covsel.ARMS}, kept={"u": False, "r": bool(selected_r)})


def test_the_summary_counts_rates_and_compares_each_design_with_the_outcome_only_one():
    rows = [_row("a", ["planted"], 0.001, 2.0, 1.0), _row("a", [], 0.5, 4.0, 5.0), _row("b", [], 0.5, 1.0, 1.0)]
    out = covsel.summarize(rows)
    assert set(out) == {"a", "b"} and out["a"]["seeds"] == 2 and out["b"]["seeds"] == 1
    assert out["a"]["selected"]["r"]["max"]["planted"] == 0.5 and out["a"]["selected"]["u"]["max"]["planted"] == 0.0
    assert out["a"]["first"]["r"]["planted"] == 0.5 and out["a"]["first"]["u"]["planted"] == 0.0
    assert out["a"]["cost"]["oracle"] == 3.0 and out["a"]["ratio"]["oracle"] == pytest.approx(3.0 / 3.0)
    assert out["a"]["wins"]["oracle"] == 0.5 and out["a"]["wins"]["outcome"] == 0.0
    assert out["b"]["ratio"]["outcome"] == 1.0 and out["a"]["joined"]["all"] == 0.5
    assert out["a"]["kept"] == {"u": 0.0, "r": 0.5}


# --- unit: the paths ------------------------------------------------------------------------------------------------

def test_held_out_paths_remove_the_estimation_window_level():
    Y = _panel(1)
    U = covsel.heldout_paths(Y, 6, 4)
    assert U.shape == (8, 4)
    np.testing.assert_allclose(U, Y[:, 6:10] - Y[:, :6].mean(axis=1, keepdims=True))
    np.testing.assert_allclose(covsel.heldout_paths(Y + np.arange(8)[:, None] * 100.0, 6, 4), U, atol=1e-9)


def test_a_markets_neighbours_exclude_itself_and_are_its_closest():
    Y = _panel(2)
    R = covsel.neighbour_residuals(Y, 6, 4, k=1)
    U = covsel.heldout_paths(Y, 6, 4)
    Z = Y[:, :6] - Y[:, :6].mean(axis=1, keepdims=True)
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(D, np.inf)
    np.testing.assert_allclose(R, U - U[D.argmin(axis=1)])


def test_with_every_other_market_as_a_neighbour_the_residual_is_the_market_less_the_rest():
    Y = _panel(3)
    U = covsel.heldout_paths(Y, 6, 4)
    R = covsel.neighbour_residuals(Y, 6, 4, k=7)
    np.testing.assert_allclose(R, U - (U.sum(axis=0) - U) / 7)


def test_reordering_the_markets_reorders_the_residuals():
    Y = _panel(4)
    order = np.random.default_rng(0).permutation(8)
    np.testing.assert_allclose(covsel.neighbour_residuals(Y[order], 6, 4, k=2),
                               covsel.neighbour_residuals(Y, 6, 4, k=2)[order])


# --- unit: the statistic and its closed-form moments ----------------------------------------------------------------

def test_the_between_level_sum_is_the_total_less_the_within_sum():
    V = np.random.default_rng(5).normal(size=(9, 3))
    labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
    X, sizes = covsel.level_stats(V, labels)
    total = ((V - V.mean(axis=0)) ** 2).sum()
    within = sum(((V[labels == l] - V[labels == l].mean(axis=0)) ** 2).sum() for l in range(3))
    assert np.isclose((sizes * X).sum(), total - within)


@pytest.mark.parametrize("k", range(1, 7))
def test_the_closed_form_moments_are_those_of_every_subset(k):
    V = np.random.default_rng(6).normal(size=(7, 3))
    mean, var = covsel.level_moments(V, [k])
    m, v = _subset_moments(V, k)
    assert mean[0] == pytest.approx(m, rel=1e-12)
    assert var[0] == pytest.approx(v, rel=1e-9, abs=1e-14)


def test_the_closed_form_moments_hold_in_exact_arithmetic_on_a_large_common_level():
    """Paths at 1e8 that differ by multiples of 1/64: every value is exact in floating point, the moments of X over
    every 3-subset are computed in rationals, and the closed form is checked against them. A one-pass variance of the
    uncentred paths would lose every digit here."""
    rng = np.random.default_rng(7)
    V = 1e8 + rng.integers(-64, 64, size=(7, 2)) / 64.0
    Q = [[Fraction(x) for x in row] for row in V]
    n, T, k = 7, 2, 3
    m = [sum(Q[i][t] for i in range(n)) / n for t in range(T)]
    xs = []
    for sub in combinations(range(n), k):
        ml = [sum(Q[i][t] for i in sub) / k for t in range(T)]
        xs.append(sum((ml[t] - m[t]) ** 2 for t in range(T)))
    exact_mean = sum(xs) / len(xs)
    exact_var = sum((x - exact_mean) ** 2 for x in xs) / len(xs)
    mean, var = covsel.level_moments(V, [k])
    assert mean[0] == pytest.approx(float(exact_mean), rel=1e-6)
    assert var[0] == pytest.approx(float(exact_var), rel=1e-6)


def test_a_level_of_every_market_has_no_spread():
    mean, var = covsel.level_moments(np.random.default_rng(8).normal(size=(5, 2)), [5])
    assert mean[0] == pytest.approx(0.0, abs=1e-15) and var[0] == pytest.approx(0.0, abs=1e-15)


# --- unit: the test -------------------------------------------------------------------------------------------------

def test_p_values_lie_between_one_over_the_draws_plus_one_and_one():
    V = np.random.default_rng(7).normal(size=(12, 4))
    t = _test(V, np.repeat(np.arange(3), 4))
    for p in (t.p_max, t.p_mean, t.p_between):
        assert 1 / 200 <= p <= 1


def test_a_partition_that_splits_the_markets_cleanly_has_the_least_p_value():
    """No other partition separates two clusters as well, so only a draw that repeats the split ties it: a chance of
    2 / C(24, 12) per draw, under 2e-4 over the 199 draws."""
    V = np.vstack([np.zeros((12, 2)), np.full((12, 2), 10.0)]) + np.random.default_rng(8).normal(0, 0.01, (24, 2))
    t = _test(V, np.repeat([0, 1], 12))
    assert t.p_max == t.p_mean == t.p_between == 1 / 200
    assert np.all(t.z > 3)


def test_the_z_scores_are_the_closed_form_standardisation():
    V = np.random.default_rng(9).normal(size=(9, 3))
    labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
    X, sizes = covsel.level_stats(V, labels)
    mean, var = covsel.level_moments(V, sizes)
    t = _test(V, labels)
    np.testing.assert_allclose(t.z, (X - mean) / np.sqrt(var))
    assert t.max_z == pytest.approx(t.z.max()) and t.mean_z == pytest.approx(t.z.mean())
    assert t.between == pytest.approx((sizes * X).sum())


def test_moving_or_scaling_every_path_changes_nothing():
    rng = np.random.default_rng(9)
    V = rng.normal(size=(10, 3))
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    t = _test(V, labels)
    for W in (V + rng.normal(size=3), 7.5 * V):
        s = _test(W, labels)
        np.testing.assert_allclose(s.z, t.z, rtol=1e-9, atol=1e-9)
        assert (s.p_max, s.p_mean, s.p_between) == (t.p_max, t.p_mean, t.p_between)


def test_renaming_the_levels_keeps_the_summaries():
    V = np.random.default_rng(10).normal(size=(10, 3))
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    t, s = _test(V, labels), _test(V, np.array(["c", "c", "c", "a", "a", "a", "a", "b", "b", "b"]))
    assert (s.max_z, s.mean_z, s.between) == pytest.approx((t.max_z, t.mean_z, t.between))


def test_identical_paths_carry_no_information():
    t = _test(np.ones((8, 3)), np.repeat([0, 1], 4))
    assert (t.p_max, t.p_mean, t.p_between) == (1.0, 1.0, 1.0)
    assert np.all(t.z == 0)


def test_two_markets_carry_no_information():
    """Two levels of one market each: every partition is the same one, so every draw ties the observed."""
    t = _test(np.random.default_rng(11).normal(size=(2, 3)), np.array([0, 1]))
    assert (t.p_max, t.p_mean, t.p_between) == (1.0, 1.0, 1.0)


def test_a_level_nearer_the_mean_than_chance_scores_below_zero():
    """Levels whose mean paths sit on the overall mean: z is negative at every level and the p-values are 1."""
    V = np.random.default_rng(12).normal(size=(6, 2))
    V = np.vstack([V, -V])
    t = _test(V, np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]))
    assert np.all(t.z < 0)
    assert (t.p_max, t.p_mean, t.p_between) == (1.0, 1.0, 1.0)


# --- unit: the bins, the selection, the designs ---------------------------------------------------------------------

def test_equal_count_bins_differ_in_size_by_at_most_one_and_follow_the_order():
    x = np.random.default_rng(11).normal(size=23)
    b = covsel.equal_count_bins(x, 4)
    sizes = np.bincount(b)
    assert len(sizes) == 4 and sizes.max() - sizes.min() <= 1
    order = np.argsort(x, kind="stable")
    assert np.all(np.diff(b[order]) >= 0)
    np.testing.assert_array_equal(covsel.equal_count_bins(np.exp(x), 4), b)


def test_crossing_gives_one_code_per_cell():
    a = np.array([0, 0, 1, 1, 0, 1])
    b = np.array(["x", "y", "x", "y", "x", "y"])
    c = covsel.cross(a, b)
    assert len(set(c)) == 4
    for i in range(6):
        for j in range(6):
            assert (c[i] == c[j]) == (a[i] == a[j] and b[i] == b[j])


def test_a_chosen_partition_leaves_residuals_it_cannot_separate():
    rng = np.random.default_rng(12)
    labels = np.repeat(np.arange(3), 4)
    V = rng.normal(size=(12, 2)) + 5.0 * labels[:, None]
    W = covsel.remove_levels(V, labels)
    X, _ = covsel.level_stats(W, labels)
    np.testing.assert_allclose(X, 0.0, atol=1e-20)
    chosen = covsel.select(V, {"a": labels, "b": labels.copy()}, alpha=0.05, n_perm=199, rng=rng)
    assert len(chosen) == 1 and chosen[0].name in {"a", "b"}
    t = covsel.permutation_test(W, labels, 199, rng)
    assert np.all(t.z < 0) and (t.p_max, t.p_mean, t.p_between) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("summary", covsel.SUMMARIES)
def test_a_partition_that_merges_a_chosen_ones_levels_is_not_chosen_after_it(summary):
    """After four levels are taken out, a candidate that merges them in twos has level means of zero on the
    residual: a balanced partition, which a two-sided score would read as informative. The four levels sit at 0, 6,
    3 and 9, so the merged levels (3 and 6) separate less and the four are chosen first."""
    rng = np.random.default_rng(13)
    four = np.repeat(np.arange(4), 6)
    V = rng.normal(size=(24, 20)) + 3.0 * np.array([0, 2, 1, 3])[four][:, None]
    chosen = covsel.select(V, {"four": four, "two": four // 2}, alpha=0.05, n_perm=199, rng=rng, summary=summary)
    assert [c.name for c in chosen] == ["four"]


def test_equal_p_values_go_to_the_stronger_candidate():
    """Two crossed splits of 48 markets, both past every draw on the raw paths, so their first-step p-values are
    equal (asserted, for five sets of draws): the one that separates the paths more is chosen first, whatever the
    order the candidates are given in, and the other after it."""
    strong = np.repeat([0, 1], 24)
    weak = np.tile(np.repeat([0, 1], 12), 2)
    V = (10.0 * strong + 7.0 * weak)[:, None] + np.random.default_rng(17).normal(0, 0.01, (48, 3))
    for seed in range(5):
        assert _test(V, strong, seed).p_max == _test(V, weak, seed).p_max == 1 / 200
    for cands in ({"weak": weak, "strong": strong}, {"strong": strong, "weak": weak}):
        chosen = covsel.select(V, cands, alpha=0.05, n_perm=199, rng=np.random.default_rng(18))
        assert [c.name for c in chosen] == ["strong", "weak"]


def _circle(n, scale, offset, phase=0.0):
    theta = phase + 2 * np.pi * np.arange(n) / n
    return scale * np.column_stack([np.cos(theta), np.sin(theta)]) + offset


@pytest.mark.parametrize("n, scale, offset", [(12, 7.7, 0.37), (16, 7.7, 0.37), (16, 0.1, 1000.0), (24, 1.0, 0.37)])
def test_a_level_the_same_under_every_partition_scores_zero(n, scale, offset):
    """Markets on a circle lie at one distance from their centre, so a level of one market, and one of all but one,
    has the same X under every relabelling: its variance is zero but for rounding, its z is 0 and every p-value is
    1. Standardised by the rounding, z is noise, and these panels' p-values fall to between 0.055 and 0.9."""
    V = _circle(n, scale, offset)
    for sizes in ((1, n - 1), (n - 1, 1)):
        t = _test(V, np.repeat([0, 1], sizes))
        assert np.array_equal(t.z, [0.0, 0.0])
        assert t.p_max == t.p_mean == t.p_between == 1.0


def test_each_step_divides_alpha_among_the_candidates_left():
    """With 39 draws the least p-value is 1/40: a clean split passes alone or beside one other candidate (alpha/2 =
    1/40) and fails beside two (alpha/3 < 1/40)."""
    V = np.vstack([np.zeros((10, 2)), np.full((10, 2), 10.0)]) + np.random.default_rng(14).normal(0, 0.01, (20, 2))
    split = np.repeat([0, 1], 10)
    other = np.random.default_rng(15).permutation(split)

    def names(cands):
        return [c.name for c in covsel.select(V, cands, alpha=0.05, n_perm=39, rng=np.random.default_rng(16))]

    assert names({"s": split}) == ["s"]
    assert names({"s": split, "x": other})[:1] == ["s"]
    assert names({"s": split, "x": other, "y": other[::-1].copy()}) == []


def test_selection_stops_when_nothing_passes():
    rng = np.random.default_rng(13)
    V = rng.normal(size=(12, 3))
    chosen = covsel.select(V, {"x": rng.permutation(np.repeat([0, 1], 6))}, alpha=1e-9, n_perm=99, rng=rng)
    assert chosen == []


def _brute_cross(labels):
    """The least number of pairs joining two levels over every perfect matching of range(len(labels))."""

    def best(rest):
        if not rest:
            return 0
        a = rest[0]
        return min((labels[a] != labels[b]) + best(rest[1:i] + rest[i + 1:]) for i, b in enumerate(rest[1:], 1))
    return best(list(range(len(labels))))


@pytest.mark.parametrize("labels", [[0, 0, 1, 1, 2, 2], [0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 0, 1, 2, 3],
                                    [0, 0, 0, 1, 2, 2, 2, 3]])
def test_blocking_joins_the_fewest_levels_a_pairing_can(labels):
    labels = np.array(labels)
    Y = _panel(14, n=len(labels))
    pairs = covsel.design_pairs(Y, 6, labels)
    assert sorted(u for p in pairs for u in p) == list(range(len(labels)))
    assert sum(labels[a] != labels[b] for a, b in pairs) == _brute_cross(list(labels))


def test_without_levels_the_design_is_the_matching_on_the_fit_window_cost():
    from mlsynth.utils.pangeo_helpers.matching import min_weight_matching
    Y = _panel(15)
    Z = Y[:, :6] - Y[:, :6].mean(axis=1, keepdims=True)
    W = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
    assert covsel.design_pairs(Y, 6, None) == min_weight_matching(W)["pairs"]


def test_within_the_blocks_the_design_is_the_cheapest_pairing():
    """Two even levels: the blocked design is the best pairing of each level on its own."""
    from mlsynth.utils.pangeo_helpers.matching import min_weight_matching
    Y = _panel(16)
    labels = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    Z = Y[:, :6] - Y[:, :6].mean(axis=1, keepdims=True)
    want = []
    for l in (0, 1):
        idx = np.flatnonzero(labels == l)
        W = ((Z[idx][:, None, :] - Z[idx][None, :, :]) ** 2).sum(axis=2)
        want += [tuple(sorted((int(idx[a]), int(idx[b])))) for a, b in min_weight_matching(W)["pairs"]]
    assert sorted(covsel.design_pairs(Y, 6, labels)) == sorted(want)


def _twins(diverge):
    """Eight markets on one path with market i + 4 a near copy of market i over the first 6 periods; over the next
    6, markets 4 to 7 move by diverge * (1, ..., 6)."""
    rng = np.random.default_rng(19)
    common = rng.normal(size=12).cumsum()
    Y = common + rng.normal(0, 0.1, (8, 12))
    Y[4:, :6] = Y[:4, :6] + rng.normal(0, 0.001, (4, 6))
    Y[4:, 6:] += diverge * np.arange(1, 7)
    return Y


def test_the_check_keeps_blocks_that_lower_the_held_out_cost():
    """The outcome-only design pairs each market with its near copy across the two halves, which then diverge;
    the blocked design pairs within halves and wins on the held-out window, though it costs more on the fit window."""
    Y = _twins(1.0)
    halves = np.repeat([0, 1], 4)
    plain, blocked = covsel.design_pairs(Y, 6, None), covsel.design_pairs(Y, 6, halves)
    assert covsel.heldout_cost(Y, blocked, 6, 6) < covsel.heldout_cost(Y, plain, 6, 6)
    assert np.array_equal(covsel.checked_blocks(Y, halves, 6, 6), halves)


def test_the_check_drops_blocks_that_raise_the_held_out_cost():
    """Markets 4 to 7 also move by (0, ..., 5) over the fit window, so the outcome-only design pairs within the
    halves; blocks that each hold one market of the other half force two pairs across the halves, and the mean gap
    of such a pair differs between the two windows."""
    Y = _twins(1.0)
    Y[4:, :6] += np.arange(6.0)
    split = np.array([0, 1, 1, 1, 0, 0, 0, 1])
    halves = np.repeat([0, 1], 4)
    plain, blocked = covsel.design_pairs(Y, 6, None), covsel.design_pairs(Y, 6, split)
    assert all(halves[a] == halves[b] for a, b in plain)
    assert sum(halves[a] != halves[b] for a, b in blocked) == 2
    assert covsel.heldout_cost(Y, blocked, 6, 6) > covsel.heldout_cost(Y, plain, 6, 6)
    assert covsel.checked_blocks(Y, split, 6, 6) is None


def test_the_check_keeps_no_blocks_that_change_nothing():
    Y = _twins(0.0)
    copies = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    assert covsel.design_pairs(Y, 6, copies) == covsel.design_pairs(Y, 6, None)
    assert covsel.checked_blocks(Y, copies, 6, 6) is None
    assert covsel.checked_blocks(Y, None, 6, 6) is None


def test_held_out_cost_is_zero_for_markets_that_move_together_and_ignores_levels():
    Y = _panel(16)
    Y[1] = Y[0] + 3.0
    assert covsel.heldout_cost(Y, [(0, 1)], 6, 6) == pytest.approx(0.0, abs=1e-20)
    shifted = Y + np.arange(8)[:, None] * 50.0
    pairs = [(0, 2), (1, 3), (4, 5), (6, 7)]
    assert covsel.heldout_cost(shifted, pairs, 6, 6) == pytest.approx(covsel.heldout_cost(Y, pairs, 6, 6))


def test_held_out_cost_is_the_mean_squared_window_gap():
    Y = _panel(17)
    pairs = [(0, 3), (1, 2)]
    d = [(Y[a, 6:10] - Y[b, 6:10]).mean() - (Y[a, :6] - Y[b, :6]).mean() for a, b in pairs]
    assert covsel.heldout_cost(Y, pairs, 6, 4) == pytest.approx(np.mean(np.square(d)))


def test_the_simulation_is_seeded_and_plants_levels_of_equal_size():
    Y, cand = covsel.simulate(1)
    Y2, cand2 = covsel.simulate(1)
    np.testing.assert_array_equal(Y, Y2)
    assert tuple(cand) == covsel.CANDIDATES
    for name in covsel.CANDIDATES:
        assert len(cand[name]) == covsel.N_MARKETS
        np.testing.assert_array_equal(cand[name], cand2[name])
    assert np.all(np.bincount(cand["planted"]) == covsel.N_MARKETS // covsel.N_LEVELS)
    assert Y.shape == (covsel.N_MARKETS, covsel.N_EST + covsel.N_HELD + covsel.N_EVAL)


def test_the_shock_starts_after_the_estimation_window_and_is_shared_within_a_level():
    Y1, cand = covsel.simulate(2, shock=1.0)
    Y0, _ = covsel.simulate(2, shock=0.0)
    D = Y1 - Y0
    assert np.all(D[:, :covsel.N_EST] == 0)
    assert np.all(D[:, covsel.N_EST] != 0)
    for level in range(covsel.N_LEVELS):
        rows = D[cand["planted"] == level]
        np.testing.assert_allclose(rows, np.broadcast_to(rows[0], rows.shape), rtol=0, atol=1e-12)
    assert len({tuple(D[cand["planted"] == level][0]) for level in range(covsel.N_LEVELS)}) == covsel.N_LEVELS


# --- edge cases and failures ----------------------------------------------------------------------------------------

def test_a_level_of_one_market_is_scored():
    V = np.random.default_rng(17).normal(size=(7, 2))
    t = _test(V, np.array([0, 1, 1, 1, 2, 2, 2]))
    assert t.z.shape == (3,) and np.all(np.isfinite(t.z))


def test_selection_with_no_candidates_chooses_nothing():
    assert covsel.select(np.ones((4, 2)), {}, alpha=0.05, n_perm=9, rng=np.random.default_rng(0)) == []


@pytest.mark.parametrize("call, match", [
    (lambda: covsel.permutation_test(np.ones((4, 2)), np.zeros(4, dtype=int), 9, np.random.default_rng(0)),
     "at least two levels"),
    (lambda: covsel.permutation_test(np.ones((4, 2)), np.array([0, 1, 0]), 9, np.random.default_rng(0)),
     "one label per market"),
    (lambda: covsel.permutation_test(np.ones((4, 2)), np.array([0, 1, 0, 1]), 0, np.random.default_rng(0)),
     "n_perm"),
    (lambda: covsel.permutation_test(np.ones((4, 2)), np.array([0, 1, 0, 1]), True, np.random.default_rng(0)),
     "n_perm"),
    (lambda: covsel.permutation_test(np.array([[1.0, np.nan], [0.0, 1.0]]), np.array([0, 1]), 9,
                                     np.random.default_rng(0)), "finite"),
    (lambda: covsel.permutation_test(np.ones(4), np.array([0, 1, 0, 1]), 9, np.random.default_rng(0)), "2-D"),
    (lambda: covsel.neighbour_residuals(np.ones((4, 8)), 4, 2, k=4), "k must be"),
    (lambda: covsel.neighbour_residuals(np.ones((4, 8)), 4, 2, k=0), "k must be"),
    (lambda: covsel.heldout_paths(np.ones((4, 8)), 6, 4), "periods"),
    (lambda: covsel.heldout_paths(np.ones((4, 8)), 0, 4), "periods"),
    (lambda: covsel.heldout_paths(np.ones((4, 8)), 4.0, 2), "periods"),
    (lambda: covsel.equal_count_bins(np.arange(5.0), 1), "n_bins"),
    (lambda: covsel.equal_count_bins(np.arange(5.0), 6), "n_bins"),
    (lambda: covsel.equal_count_bins(np.array([1.0]), 2), "two markets"),
    (lambda: covsel.equal_count_bins(np.array([1.0, np.inf]), 2), "finite"),
    (lambda: covsel.level_moments(np.ones((4, 2)), [0]), "size"),
    (lambda: covsel.level_moments(np.ones((4, 2)), [5]), "size"),
    (lambda: covsel.select(np.ones((4, 2)), {"a": np.array([0, 1, 0, 1])}, alpha=1.5, n_perm=9,
                           rng=np.random.default_rng(0)), "alpha"),
    (lambda: covsel.select(np.ones((4, 2)), {"a": np.array([0, 1, 0, 1])}, alpha=0.05, n_perm=9,
                           rng=np.random.default_rng(0), summary="median"), "summary"),
    (lambda: covsel.cross(), "at least one partition"),
    (lambda: covsel.design_pairs(np.ones((5, 8)), 4, None), "even"),
    (lambda: covsel.design_pairs(np.ones((4, 8)), 9, None), "n_fit"),
    (lambda: covsel.design_pairs(np.ones((4, 8)), 4, np.array([0, 1])), "one label per market"),
    (lambda: covsel.heldout_cost(np.ones((4, 8)), [], 4, 4), "no pairs"),
    (lambda: covsel.heldout_cost(np.ones((4, 8)), [(0, 1)], 6, 4), "periods"),
])
def test_failures_are_refused_by_name(call, match):
    with pytest.raises(ValueError, match=match):
        call()


# --- properties ------------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(2, 9), T=st.integers(1, 3), data=st.data(),
       shift=st.floats(-1e3, 1e3), scale=st.floats(1e-2, 1e2))
def test_the_closed_form_moments_are_those_of_every_subset_property(seed, n, T, data, shift, scale):
    k = data.draw(st.integers(1, n - 1))
    V = shift + scale * np.random.default_rng(seed).normal(size=(n, T))
    mean, var = covsel.level_moments(V, [k])
    m, v = _subset_moments(V, k)
    assert mean[0] == pytest.approx(m, rel=1e-7, abs=1e-12 * scale ** 2)
    assert var[0] == pytest.approx(v, rel=1e-6, abs=1e-12 * scale ** 4)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(4, 12), shift=st.floats(-1e3, 1e3), scale=st.floats(1e-3, 1e3))
def test_the_test_is_invariant_to_moving_and_scaling_the_paths(seed, n, shift, scale):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, 3))
    labels = rng.permutation(np.arange(n) % 2)
    t = covsel.permutation_test(V, labels, 49, np.random.default_rng(1))
    s = covsel.permutation_test(scale * V + shift, labels, 49, np.random.default_rng(1))
    np.testing.assert_allclose(s.z, t.z, rtol=1e-6, atol=1e-6)
    assert (s.p_max, s.p_mean, s.p_between) == (t.p_max, t.p_mean, t.p_between)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(3, 12), levels=st.integers(2, 4))
def test_the_z_scores_do_not_depend_on_the_order_of_the_markets(seed, n, levels):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, 2))
    labels = np.arange(n) % min(levels, n)
    order = rng.permutation(n)
    t = covsel.permutation_test(V, labels, 9, np.random.default_rng(0))
    s = covsel.permutation_test(V[order], labels[order], 9, np.random.default_rng(0))
    np.testing.assert_allclose(s.z, t.z, rtol=1e-9, atol=1e-9)
    for p in (s.p_max, s.p_mean, s.p_between):
        assert 1 / 10 <= p <= 1


@settings(max_examples=40, deadline=None)
@given(n=st.integers(4, 24), scale=st.floats(0.1, 10.0), offset=st.floats(-10.0, 10.0),
       phase=st.floats(0.0, 6.28), first=st.integers(0, 23), seed=st.integers(0, 10 ** 6))
def test_a_level_the_same_under_every_partition_scores_zero_property(n, scale, offset, phase, first, seed):
    labels = np.ones(n, dtype=int)
    labels[first % n] = 0
    t = _test(_circle(n, scale, offset, phase), labels, seed)
    assert np.array_equal(t.z, [0.0, 0.0])
    assert t.p_max == t.p_mean == t.p_between == 1.0


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(2, 40), n_bins=st.integers(2, 8))
def test_equal_count_bins_property(seed, n, n_bins):
    if n_bins > n:
        return
    x = np.random.default_rng(seed).normal(size=n)
    b = covsel.equal_count_bins(x, n_bins)
    sizes = np.bincount(b, minlength=n_bins)
    assert sizes.min() >= 1 and sizes.max() - sizes.min() <= 1
    assert np.all(np.diff(b[np.argsort(x, kind="stable")]) >= 0)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(6, 16), m=st.integers(1, 4), signal=st.floats(0.0, 3.0))
def test_selection_chooses_each_candidate_once_and_within_its_steps_threshold(seed, n, m, signal):
    rng = np.random.default_rng(seed)
    cands = {f"c{j}": rng.integers(0, 3, n) for j in range(m)}
    cands = {k: v for k, v in cands.items() if len(set(v)) >= 2}
    V = rng.normal(size=(n, 4)) + signal * next(iter(cands.values()), np.zeros(n))[:, None]
    chosen = covsel.select(V, cands, alpha=0.2, n_perm=39, rng=rng)
    names = [c.name for c in chosen]
    assert len(names) == len(set(names)) and set(names) <= set(cands)
    assert [c.step for c in chosen] == list(range(len(chosen)))
    for c in chosen:
        assert c.p <= 0.2 / (len(cands) - c.step)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10 ** 6), half=st.integers(1, 5), levels=st.integers(1, 4))
def test_blocking_on_levels_of_even_size_never_joins_two_levels(seed, half, levels):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.repeat(np.arange(levels), 2 * half))
    pairs = covsel.design_pairs(_panel(seed, n=len(labels)), 6, labels)
    assert all(labels[a] == labels[b] for a, b in pairs)
