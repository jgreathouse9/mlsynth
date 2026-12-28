"""PANGEO's parallelism R^2: 1 less a group's gap variance over the average movement of its supergeos.

The movement of a mean path is its sum of squares about its own mean. Dividing by one half's movement, as the
``r2`` objective and the reported ``parallelism_r2`` once did, makes the number depend on which half that is: the
objective took the half that holds the market listed first, and the report the half the coin treats."""
import itertools
import warnings
from fractions import Fraction as Fr

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import columns, noise
from mlsynth.utils.pangeo_helpers.parallelism import (
    best_split, gap_variance, movement, parallelism_r2, split_cost)
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.streamed import Scorer

SLOW = [HealthCheck.too_slow, HealthCheck.data_too_large]


def panel(n=8, T=36, seed=0, arms=("A",)):
    return make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)


def fit(d, **kw):
    kw = {"max_supergeo_size": 1, "display_graphs": False, "compute_power": False, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO({"df": d, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", **kw}).fit()


def exact_cost(a, b):
    """1 - R^2 of two paths in rational arithmetic."""
    a, b = [Fr(float(v)) for v in a], [Fr(float(v)) for v in b]

    def ss(x):
        m = sum(x) / len(x)
        return sum((v - m) ** 2 for v in x)
    return ss([x - y for x, y in zip(a, b)]) / ((ss(a) + ss(b)) / 2)


def random_paths(seed, T, k=2):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(k, 1)) * 10 + rng.normal(size=(k, T)) * rng.uniform(0.1, 5.0, size=(k, 1))


paths = st.builds(random_paths, st.integers(0, 10 ** 6), st.integers(2, 40))


# ---------------------------------------------------------------- the definition

def test_the_r2_divides_by_the_average_movement_of_the_halves():
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 3.0, 6.0, 9.0])     # movements 5 and 45, gap variance 20
    assert movement(a) == pytest.approx(5.0) and movement(b) == pytest.approx(45.0)
    assert movement(a, b) == pytest.approx(25.0)
    assert gap_variance(a, b) == pytest.approx(20.0)
    assert parallelism_r2(a, b) == pytest.approx(1 - 20 / 25)
    assert split_cost(a, b, "r2") == pytest.approx(20 / 25)


def test_halves_that_move_as_much_keep_the_r2_they_had():
    """With equal movements the average is each half's own, so the value is the one half's movement gives."""
    t = np.arange(24)
    a, b = np.sin(2 * np.pi * t / 12), np.sin(2 * np.pi * (t - 1) / 12)
    assert movement(a) == pytest.approx(movement(b))
    assert parallelism_r2(a, b) == pytest.approx(1 - gap_variance(a, b) / movement(a))


def test_one_flat_half_scores_minus_one_and_two_flat_halves_score_nothing():
    flat, moving = np.full(10, 3.0), np.arange(10.0)
    for a, b in ((flat, moving), (moving, flat)):
        assert parallelism_r2(a, b) == pytest.approx(-1.0)
        assert split_cost(a, b, "r2") == pytest.approx(2.0)
    assert np.isnan(parallelism_r2(flat, flat + 4.0))
    assert split_cost(flat, flat + 4.0, "r2") == 0.0


@given(paths)
@settings(max_examples=200, deadline=None)
def test_property_swapping_the_halves_changes_nothing(X):
    a, b = X
    assert parallelism_r2(a, b) == parallelism_r2(b, a)
    assert split_cost(a, b, "r2") == split_cost(b, a, "r2")


@given(paths, st.floats(1e-3, 1e3), st.floats(-1e3, 1e3))
@settings(max_examples=200, deadline=None)
def test_property_the_r2_is_bounded_free_of_scale_and_of_levels(X, scale, level):
    a, b = X
    r2 = parallelism_r2(a, b)
    assert -3.0 - 1e-9 <= r2 <= 1.0
    assert parallelism_r2(scale * a + level, scale * b - level) == pytest.approx(r2, abs=1e-6)
    assert parallelism_r2(a, a + level) == pytest.approx(1.0)
    assert parallelism_r2(a, level - a) == pytest.approx(-3.0)


# ---------------------------------------------------------------- the scorers

def _groups(pool):
    return [tuple(int(pool.unit_indices[p]) for p in row if p >= 0) for row in pool.members]


@given(st.integers(0, 10 ** 6), st.integers(4, 8), st.sampled_from([1, 2, 3]), st.booleans())
@settings(max_examples=40, deadline=None, suppress_health_check=SLOW)
def test_property_listing_the_markets_in_another_order_leaves_every_group_its_cost(seed, n, Q, weighted):
    """The cheapest split of a group is a property of the group: its exact cost lies within both orders' bounds,
    and each kernel's cost is best_split's."""
    rng = np.random.default_rng(seed)
    Y = random_paths(seed, 12, n)
    u = rng.uniform(0.5, 3.0, n) if weighted else None
    order = rng.permutation(n)
    one = columns.score_columns(np.arange(n), Y, Q, objective="r2", unit_weights=u)
    two = columns.score_columns(np.arange(n), Y[order], Q, objective="r2", unit_weights=None if u is None else u[order])
    streamed = Scorer(np.arange(n), Y, Q, objective="r2", unit_weights=u).score(_groups(one))[0]
    other = {tuple(sorted(int(order[i]) for i in g)): j for j, g in enumerate(_groups(two))}
    for i, g in enumerate(_groups(one)):
        j = other[g]
        assert two.cost[j] == pytest.approx(one.cost[i], rel=1e-9)
        assert max(one.cost_lo[i], two.cost_lo[j]) <= min(one.cost_up[i], two.cost_up[j])
        assert one.cost[i] == pytest.approx(best_split(np.array(g), Y, Q, objective="r2", unit_weights=u)[0], rel=1e-9)
        assert streamed[i] == one.cost[i]


@pytest.mark.parametrize("level, common, own, opposed", [
    (1e7, 1e6, 1e-2, False), (1e10, 1e6, 1.0, False), (0.0, 1e-7, 1e-9, False), (0.0, 1e-6, 1e-6, False),
    (1e7, 1.0, 1e-3, True), (1e7, 1.0, 0.7, True)])
def test_the_bounds_hold_the_exact_cost_on_badly_conditioned_panels(level, common, own, opposed):
    """Large levels, a large shared factor with nearly parallel markets, movements on both sides of the size below
    which the cost is the gap variance itself (1e-12), and ``opposed`` markets that take the shared factor with
    alternating signs. When two halves move against each other the sum of their paths is the small quantity, so its
    rounding, and not the gap's, decides the bounds."""
    rng = np.random.default_rng(3)
    n, T = 6, 10
    sign = (-1.0) ** np.arange(n) if opposed else np.ones(n)
    Y = level * (1 + rng.uniform(size=(n, 1))) + common * np.outer(sign, np.sin(np.arange(T))) + own * rng.normal(size=(n, T))
    pool = columns.score_columns(np.arange(n), Y, 1, objective="r2")
    for (i, j), lo, up in zip(_groups(pool), pool.cost_lo, pool.cost_up):
        a, b = [[Fr(float(v)) for v in Y[k]] for k in (i, j)]
        ss = lambda x: sum((v - sum(x) / T) ** 2 for v in x)
        gap, tot = ss([x - y for x, y in zip(a, b)]), (ss(a) + ss(b)) / 2
        exact = gap / tot if tot > Fr(1e-12) else gap
        assert Fr(float(lo)) <= exact <= Fr(float(up))


@given(st.integers(0, 10 ** 6), st.integers(1, 3), st.integers(1, 3), st.booleans(), st.sampled_from([0.0, 1e4, 1e7]))
@settings(max_examples=60, deadline=None, suppress_health_check=SLOW)
def test_property_both_sums_lie_in_their_intervals_and_the_bounds_cover_every_quotient(seed, na, nb, opposed, level):
    """The scorer reads the gap's sum of squares s and the summed paths' q, each with an interval that holds the exact
    value. The cost's bounds cover 4s / (s + q) for every s and q in the two intervals, so they take q's upper end
    below and its lower end above. On one panel the computed sums can be too close to the exact ones to tell."""
    rng, m, T = np.random.default_rng(seed), na + nb, 12
    sign = np.array([1.0] * na + [-1.0 if opposed else 1.0] * nb)
    Y = level * (1 + rng.uniform(size=(m, 1))) + np.outer(sign, np.sin(np.arange(T))) + rng.uniform(0.1, 1) * rng.normal(size=(m, T))
    k = columns._prepare(Y, "r2", None, None, None, None, m)
    c = np.array([1.0 / na] * na + [-1.0 / nb] * nb)
    s, s_lo, s_up, q, q_lo, q_up = columns._traj_both(
        np.arange(m), m, c, k["A"], k["Nu"], k["k1t"][m], k["g_s"], k["g_mu"], np.empty(T), np.empty(T))
    X = [[Fr(float(v)) for v in y] for y in Y]
    a = [sum(y[t] for y in X[:na]) / na for t in range(T)]
    b = [sum(y[t] for y in X[na:]) / nb for t in range(T)]
    ss = lambda x: sum((v - sum(x) / T) ** 2 for v in x)
    assert Fr(s_lo) <= ss([x - y for x, y in zip(a, b)]) <= Fr(s_up) and s_lo <= s <= s_up
    assert Fr(q_lo) <= ss([x + y for x, y in zip(a, b)]) <= Fr(q_up) and q_lo <= q <= q_up
    if m == 2:
        pool = columns.score_columns(np.arange(2), Y, 1, objective="r2")
        assert Fr(float(pool.cost_lo[0])) <= 4 * Fr(s_lo) / (Fr(s_lo) + Fr(q_up))
        assert Fr(float(pool.cost_up[0])) >= 4 * Fr(s_up) / (Fr(s_up) + Fr(q_lo))


def test_the_bounds_hold_whichever_side_of_the_threshold_a_movement_falls():
    """Pairs scaled so that their average movement is 1e-12 to within rounding: the exact movement is above it for
    some and not for others, and the cost is the ratio above it and the gap variance at or below it."""
    A = np.random.default_rng(0).normal(size=(2, 10))
    ss = lambda x: sum((v - sum(x) / len(x)) ** 2 for v in x)
    scale, sides = np.sqrt(1e-12 / movement(*A)), set()
    for k in range(-12, 13):
        Y = scale * (1 + k * np.finfo(float).eps) * A
        pool = columns.score_columns(np.arange(2), Y, 1, objective="r2")
        a, b = [[Fr(float(v)) for v in y] for y in Y]
        gap, tot = ss([x - y for x, y in zip(a, b)]), (ss(a) + ss(b)) / 2
        exact = gap / tot if tot > Fr(1e-12) else gap
        assert Fr(float(pool.cost_lo[0])) <= exact <= Fr(float(pool.cost_up[0]))
        assert pool.cost_lo[0] <= pool.cost[0] <= pool.cost_up[0]
        sides.add(tot > Fr(1e-12))
    assert sides == {True, False}


def test_flat_markets_are_paired_at_no_cost():
    Y = np.vstack([np.full(9, 2.0), np.full(9, 5.0), np.arange(9.0)])
    pool = columns.score_columns(np.arange(3), Y, 1, objective="r2")
    got = dict(zip(_groups(pool), pool.cost))
    assert got[(0, 1)] == 0.0 and got[(0, 2)] == pytest.approx(2.0) and got[(1, 2)] == pytest.approx(2.0)
    assert (pool.cost_lo <= pool.cost).all() and (pool.cost <= pool.cost_up).all()


@given(st.integers(0, 10 ** 6), st.booleans())
@settings(max_examples=30, deadline=None, suppress_health_check=SLOW)
def test_property_the_noise_stop_refits_the_same_cost(seed, weighted):
    n, T, block = 6, 24, 6
    rng = np.random.default_rng(seed)
    Y, u = random_paths(seed, T, n), rng.uniform(0.5, 3.0, n) if weighted else None
    pool = columns.score_columns(np.arange(n), Y, 2, objective="r2", unit_weights=u)
    rows = rng.choice(len(pool.cost), size=4, replace=False)
    got = noise.refit_costs(pool, rows, Y, block, objective="r2", unit_weights=u)
    w = np.ones(n) if u is None else u
    for i, r in enumerate(rows):
        g = [int(p) for p in pool.members[r] if p >= 0]
        A = [p for k, p in enumerate(g) if (int(pool.side_a[r]) >> k) & 1]
        B = [p for p in g if p not in A]
        a, b = (np.average(Y[s], axis=0, weights=w[s]) for s in (A, B))
        for k in range(T // block):
            keep = np.ones(T, bool)
            keep[k * block:(k + 1) * block] = False
            assert got[i, k] == pytest.approx(float(exact_cost(a[keep], b[keep])), rel=1e-8)


# ---------------------------------------------------------------- what fit reports

@pytest.mark.parametrize("Q, per_group", [(1, 2), (2, 2), (1, 3), (2, 3)])
def test_the_reported_r2_does_not_move_with_the_coin(Q, per_group):
    d = panel(12, 40)
    seen, treated = {}, set()
    for seed in range(6):
        r = fit(d, max_supergeo_size=Q, supergeos_per_group=per_group, assignment_seed=seed)
        design = r.arm_designs["A"]
        treated.add(tuple(sorted(design.treatment_units)))
        for p in design.pairs:
            seen.setdefault(frozenset(p.treatment) | frozenset(p.control), []).append(p.parallelism_r2)
        seen.setdefault("mean", []).append(design.mean_parallelism_r2)
    assert len(treated) > 1                                   # the coin did move
    for values in seen.values():
        assert values == pytest.approx([values[0]] * 6, rel=1e-12)


def test_a_group_of_three_divides_its_gap_variance_by_its_three_supergeos_movement():
    d = panel(12, 40)
    r = fit(d, max_supergeo_size=2, supergeos_per_group=3)
    Y = d.pivot(index="unit", columns="time", values="sales")
    E = int(r.metadata["n_design"]) if "n_design" in r.metadata else int(np.floor(0.7 * Y.shape[1]))
    for p in r.arm_designs["A"].pairs:
        parts = [Y.loc[list(s)].mean().to_numpy()[:E] for s in (p.treatment, *p.controls)]
        moved = sum(((x - x.mean()) ** 2).sum() for x in parts) / 3
        assert p.parallelism_r2 == pytest.approx(1 - p.gap_variance / moved)


@given(st.integers(0, 200), st.integers(0, 5))
@settings(max_examples=8, deadline=None, suppress_health_check=SLOW)
def test_property_the_r2_objective_reports_the_highest_mean_r2_of_every_pairing(seed, coin):
    """The solver's R^2 is the report's: with pairs, the design has the least sum of 1 - R^2, so no other pairing
    of the arm's markets has a higher mean of the numbers fit reports."""
    d = panel(8, 36, seed)
    r = fit(d, objective="r2", assignment_seed=coin)
    design = r.arm_designs["A"]
    Y = d.pivot(index="unit", columns="time", values="sales").to_numpy()
    E = len(design.pairs[0].treatment_mean) - len(design.pairs[0].holdout_resid)
    cost = {(i, j): split_cost(Y[i, :E], Y[j, :E], "r2") for i, j in itertools.combinations(range(8), 2)}

    def pairings(left):
        if not left:
            yield []
            return
        for j in left[1:]:
            for rest in pairings([k for k in left[1:] if k != j]):
                yield [(left[0], j), *rest]
    best = max(1 - np.mean([cost[p] for p in m]) for m in pairings(list(range(8))))
    assert design.mean_parallelism_r2 == pytest.approx(best, rel=1e-9)


@given(st.integers(0, 200))
@settings(max_examples=6, deadline=None, suppress_health_check=SLOW)
def test_property_the_r2_design_does_not_depend_on_the_order_of_the_markets(seed):
    """Unit names decide the order the markets are listed in; renaming them in reverse reverses it."""
    d = panel(8, 36, seed)
    names = sorted(d["unit"].unique())
    back = dict(zip(names, [f"z{len(names) - i:03d}" for i in range(len(names))]))
    one = fit(d, objective="r2", max_supergeo_size=2).arm_designs["A"]
    two = fit(d.assign(unit=d["unit"].map(back)), objective="r2", max_supergeo_size=2).arm_designs["A"]
    groups = lambda a, f: {frozenset(f(u) for u in [*p.treatment, *p.control]) for p in a.pairs}
    assert groups(one, back.get) == groups(two, lambda u: u)
    assert one.mean_parallelism_r2 == pytest.approx(two.mean_parallelism_r2, rel=1e-9)
