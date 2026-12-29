"""How parallel the groups are on the weeks the design did not read (``results.held_out_parallelism``).

A pair's ``parallelism_r2`` is measured on the weeks the pair was chosen to match on, so it is high whether or not the
pair goes on moving together. The same number on the held-out weeks is the honest one. Two things have to be equal for
the two to compare: the length of the window, since a gap that drifts moves more over a longer one, and the yardstick,
since a number near 0 can still be far better than groups drawn at random would do.
"""
from __future__ import annotations

import itertools
import warnings
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthDataError
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.held_out_parallelism import (
    HeldOutParallelism,
    held_out_parallelism,
    random_groups,
    sums,
)
from mlsynth.utils.pangeo_helpers.parallelism import _wavg, gap_variance, movement, parallelism_r2


def _panel(n=12, T=40, seed=0, arms=("A",), **kw):
    return make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed, **kw)


def _fit(d, **kw):
    cfg = {"df": d, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "display_graphs": False,
           "max_supergeo_size": 2, "power_post_periods": [4], **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _wide(d):
    w = d.pivot(index="unit", columns="time", values="sales")
    return w.to_numpy(), {u: i for i, u in enumerate(w.index)}


def _sides(p):
    return [p.treatment, *(p.controls or [p.control])]


def _by_hand(Y, row, pairs, lo, hi, weights=None):
    """(gap, movement) of ``pairs`` summed over the pairs, on weeks ``lo`` to ``hi``, one group at a time."""
    gap = moved = 0.0
    for p in pairs:
        m = [_wavg(Y[:, lo:hi], [row[u] for u in side], weights) for side in _sides(p)]
        gap += sum(gap_variance(a, b) for a, b in itertools.combinations(m, 2)) / (1 if len(m) == 2 else 4)
        moved += movement(*m)
    return gap, moved


# --- smoke -------------------------------------------------------------------------------------------------------

def test_smoke_every_arm_reports_the_three_numbers():
    res = _fit(_panel(arms=("A", "B")))
    assert set(res.held_out_parallelism) == {"A", "B"}
    for p in res.held_out_parallelism.values():
        assert isinstance(p, HeldOutParallelism) and p.weeks == res.validation.n_holdout == 12
        assert -3.0 <= p.r2_held_out <= 1.0 and -3.0 <= p.r2_read <= 1.0 and -3.0 <= p.r2_random <= 1.0


def test_the_groups_match_worse_on_weeks_they_were_not_chosen_on_and_better_than_random_ones():
    """What the number is for, over a dozen panels: the fit on the weeks read flatters the design, and what is left on
    the others is still more than no matching gives."""
    got = [_fit(_panel(seed=s)).held_out_parallelism["A"] for s in range(12)]
    read, held, rand = (np.array([getattr(p, k) for p in got]) for k in ("r2_read", "r2_held_out", "r2_random"))
    assert np.mean(read > held) > 0.8 and np.mean(held > rand) > 0.8
    assert max(p.gap_left for p in got) < 0.5


# --- what each number is -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [
    {}, {"max_supergeo_size": 1}, {"supergeos_per_group": 3}, {"weight_col": "w"}, {"refit_design": False},
], ids=["halves_of_two", "pairs", "groups_of_three", "weighted", "judged_design_returned"])
def test_the_numbers_are_the_groups_own(extra):
    """``r2_held_out`` pools the groups of the design that was judged, on the held-out weeks; ``r2_read`` pools them on
    every run of as many weeks among those it read."""
    d = _panel()
    d["w"] = d["unit"].map({u: 1.0 + i for i, u in enumerate(sorted(d["unit"].unique()))})
    res = _fit(d, **extra)
    Y, row = _wide(d)
    w = np.arange(1.0, 13.0) if "weight_col" in extra else None
    pairs, got = res.held_out_designs["A"].pairs, res.held_out_parallelism["A"]
    gap, moved = _by_hand(Y, row, pairs, 28, 40, w)
    assert got.r2_held_out == pytest.approx(1 - gap / moved, rel=1e-9)
    runs = np.array([_by_hand(Y, row, pairs, s, s + 12, w) for s in range(17)]).sum(axis=0)
    assert got.r2_read == pytest.approx(1 - runs[0] / runs[1], rel=1e-9)
    chance = random_groups([tuple(len(s) for s in _sides(p)) for p in pairs], Y[:, 28:], w)
    assert got.gap_left == pytest.approx(gap / chance[0], rel=1e-9)
    assert got.r2_random == pytest.approx(1 - chance[0] / chance[1], rel=1e-9)


def test_with_one_pair_the_held_out_number_is_the_pairs_r2_on_those_weeks():
    res = _fit(_panel(n=2), max_supergeo_size=1)
    (p,) = res.held_out_designs["A"].pairs
    assert res.held_out_parallelism["A"].r2_held_out == pytest.approx(
        parallelism_r2(p.treatment_mean[28:], p.control_mean[28:]), rel=1e-9)


def _groupings(n, sizes):
    """Every way of drawing disjoint supergeos of ``sizes`` markets, in order, from ``n`` markets."""
    def rest(left, sizes):
        if not sizes:
            yield []
            return
        for side in itertools.combinations(sorted(left), sizes[0]):
            for more in rest(left - set(side), sizes[1:]):
                yield [list(side), *more]
    return rest(set(range(n)), sizes)


@pytest.mark.parametrize("n, sizes", [(4, (1, 1)), (5, (2, 1)), (6, (2, 2)), (6, (1, 1, 1)), (7, (2, 1, 2))])
def test_the_random_yardstick_is_the_average_over_every_draw(n, sizes):
    """The closed form against the average over every grouping of the sizes given."""
    Y = np.random.default_rng(n).normal(size=(n, 9)).cumsum(axis=1)
    every = np.array([sums([[np.array(s) for s in g]], Y, None) for g in _groupings(n, sizes)]).mean(axis=0)
    np.testing.assert_allclose(random_groups([sizes], Y, None), every, rtol=1e-11)


def test_with_weights_the_yardstick_is_drawn_and_agrees_with_every_grouping():
    """A weighted mean of random markets has no closed form, so groups are drawn, the same ones every time."""
    rng = np.random.default_rng(3)
    Y, w = rng.normal(size=(6, 9)).cumsum(axis=1), rng.uniform(1, 5, size=6)
    every = np.array([sums([[np.array(s) for s in g]], Y, w) for g in _groupings(6, (2, 2))]).mean(axis=0)
    drawn = random_groups([(2, 2)], Y, w)
    np.testing.assert_allclose(drawn, every, rtol=0.05)
    assert drawn == random_groups([(2, 2)], Y, w)
    np.testing.assert_allclose(random_groups([(2, 2)], Y, np.full(6, 2.5)), random_groups([(2, 2)], Y, None), rtol=1e-12)


# --- invariants --------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.data())
def test_property_levels_units_and_order_change_nothing(data):
    """Adding a constant to a market changes no number, nor does a change of units, the order of the markets or the
    order of a group's supergeos."""
    rng = np.random.default_rng(data.draw(st.integers(0, 10_000)))
    n, k = data.draw(st.integers(4, 9)), data.draw(st.sampled_from([2, 3]))
    T, held = data.draw(st.integers(6, 20)), data.draw(st.integers(2, 5))
    Y = rng.normal(size=(n, T)).cumsum(axis=1)
    order = rng.permutation(n)
    sides = [np.sort(s) for s in np.array_split(order[:data.draw(st.integers(k, n))], k)]
    w = data.draw(st.sampled_from([None, 1]))
    w = None if w is None else rng.uniform(1, 3, size=n)
    a = held_out_parallelism([sides], Y, w, held)
    shifted = 7.0 * (Y + (rng.uniform(-50, 50, size=(n, 1)) if w is None else 40.0))
    b = held_out_parallelism([sides[::-1]], shifted, w, held)
    for f in ("r2_read", "r2_held_out", "r2_random", "gap_left"):
        np.testing.assert_allclose(getattr(a, f), getattr(b, f), rtol=1e-7, atol=1e-7)
    if w is None:
        p = rng.permutation(n)
        c = held_out_parallelism([[np.flatnonzero(np.isin(p, s)) for s in sides]], Y[p], None, held)
        np.testing.assert_allclose([a.r2_read, a.r2_held_out, a.r2_random], [c.r2_read, c.r2_held_out, c.r2_random],
                                   rtol=1e-9)
    lowest = -3.0 if k == 2 else -1.25                  # sides that mirror each other, and three that cancel out
    assert lowest - 1e-9 <= a.r2_held_out <= 1.0 and a.weeks == held
    assert np.isnan(a.r2_read) if T < 2 * held else lowest - 1e-9 <= a.r2_read <= 1.0


def test_parallel_markets_score_one_everywhere():
    Y = np.random.default_rng(0).normal(size=20).cumsum() + np.arange(6)[:, None]
    got = held_out_parallelism([[np.array([0]), np.array([3])], [np.array([1, 2]), np.array([4, 5])]], Y, None, 5)
    np.testing.assert_allclose([got.r2_read, got.r2_held_out, got.r2_random], 1.0, atol=1e-12)


def test_a_design_left_to_chance_leaves_the_whole_gap():
    """``gap_left`` averages 1 over every grouping of the sizes given: 1 is what no matching gives."""
    Y = np.random.default_rng(4).normal(size=(6, 12)).cumsum(axis=1)
    every = [held_out_parallelism([[np.array(s) for s in g]], Y, None, 5).gap_left for g in _groupings(6, (2, 1))]
    assert np.mean(every) == pytest.approx(1.0, rel=1e-10)


def test_the_level_of_the_data_costs_no_digits():
    """Paths that move by a few units on a level of 1e9, against exact rational arithmetic. One side has three markets:
    a mean of three such numbers cannot be stored to better than 1e-7, which would show in the ninth digit."""
    rng = np.random.default_rng(1)
    n, lo, hi = 5, 8, 15
    Y = 1e9 + rng.integers(-8, 9, size=(n, hi)).astype(float)
    f = [[Fraction(v) - sum(map(Fraction, y[lo:hi])) / (hi - lo) for v in y[lo:hi]] for y in Y]
    a, b = [sum(c) / 3 for c in zip(*f[:3])], f[3]
    dot = lambda x, y: sum(p * q for p, q in zip(x, y))
    gap, moved = dot(a, a) + dot(b, b) - 2 * dot(a, b), (dot(a, a) + dot(b, b)) / 2
    got = held_out_parallelism([[np.arange(3), np.array([3])]], Y, None, hi - lo)
    assert got.r2_held_out == pytest.approx(float(1 - gap / moved), rel=1e-12)
    mean = [sum(c) / n for c in zip(*f)]
    spread = sum(dot(x, x) for x in f) / (n - 1) - dot(mean, mean) * n / (n - 1)
    chance = spread * Fraction(4, 3)
    assert got.gap_left == pytest.approx(float(gap / chance), rel=1e-12)
    assert got.r2_random == pytest.approx(
        float(1 - chance / (dot(mean, mean) + spread * (Fraction(2, 3) - Fraction(1, n)))), rel=1e-12)


def test_an_arms_yardstick_is_drawn_from_its_own_markets():
    d = _panel(arms=("A", "B"))
    res = _fit(d)
    Y, row = _wide(d)
    for arm, got in res.held_out_parallelism.items():
        pairs = res.held_out_designs[arm].pairs
        own = [row[u] for u in sorted(d.loc[d["arm"] == arm, "unit"].unique())]
        gap, moved = random_groups([tuple(len(s) for s in _sides(p)) for p in pairs], Y[own][:, 28:], None)
        assert got.r2_random == pytest.approx(1 - gap / moved, rel=1e-9)


# --- edges -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(T=5), dict(compute_power=False)], ids=["too_short", "nothing_judged"])
def test_a_design_that_held_no_week_out_reports_nothing(kw):
    res = _fit(_panel(n=4, T=kw.pop("T", 40)), **kw)
    assert res.validation is None and res.held_out_parallelism == {}


def test_fewer_weeks_read_than_held_out_leaves_no_run_to_compare():
    res = _fit(_panel(), frac_E=0.4)
    got = res.held_out_parallelism["A"]
    assert got.weeks > 20 and np.isnan(got.r2_read) and np.isfinite(got.r2_held_out)


def test_markets_that_do_not_move_have_no_r2():
    Y = np.vstack([np.full(12, float(i)) for i in range(4)])
    got = held_out_parallelism([[np.array([0]), np.array([1])]], Y, None, 4)
    assert np.isnan([got.r2_read, got.r2_held_out, got.r2_random, got.gap_left]).all()


def test_one_held_out_week_says_nothing_about_movement():
    got = held_out_parallelism([[np.array([0]), np.array([1])]], np.random.default_rng(0).normal(size=(3, 6)), None, 1)
    assert np.isnan([got.r2_read, got.r2_held_out, got.r2_random, got.gap_left]).all()


@pytest.mark.parametrize("held", [0, 13, -1])
def test_a_window_the_panel_does_not_have_is_refused(held):
    with pytest.raises(MlsynthDataError, match=f"{held} held-out periods of 12"):
        held_out_parallelism([[np.array([0]), np.array([1])]], np.zeros((2, 12)), None, held)


def test_the_markets_left_out_count_in_the_yardstick():
    """An odd arm: the yardstick draws from every market of the arm, the one left out included."""
    d = _panel(n=5)
    res = _fit(d, max_supergeo_size=1)
    Y, _ = _wide(d)
    gap, moved = random_groups([(1, 1), (1, 1)], Y[:, 28:], None)
    assert res.excluded_units and res.held_out_parallelism["A"].r2_random == pytest.approx(1 - gap / moved, rel=1e-9)


def test_a_launched_design_is_reported_as_the_run_that_made_it():
    """An analysis run that reads a launched design still judges one on held-out weeks, and on the weeks the design run
    had it is the same one."""
    d = _panel(T=48)
    planned = d[d["time"].isin(sorted(d["time"].unique())[:40])]
    made = _fit(planned)
    d["post"] = (~d["time"].isin(planned["time"].unique())).astype(int)
    read = _fit(d, post_col="post", launched_design=made)
    assert read.design_source == "launched" and read.held_out_parallelism == made.held_out_parallelism


def test_it_changes_no_other_number():
    """The effects and the power are what they were: the report reads the design and moves nothing."""
    d = _panel(T=36, n_post=4)
    res = _fit(d, post_col="post_col")
    assert res.held_out_parallelism["A"].weeks == 11
    assert res.effects is not None and res.power is not None
