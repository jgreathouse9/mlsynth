import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import recast_grid as rg
from mlsynth.utils.geox_helpers.simulate import simulate_recast_panel

DAYS = {"A1": (90, 15), "A2": (90, 15), "A4": (30, 15)}


def test_a_panel_has_three_series_over_every_market_in_both_windows():
    XD, XH, z = rg.recast_panel(0, n=8, scenario="A1")
    assert XD.shape == (8, 90, 3) and XH.shape == (8, 15, 3)
    assert np.isfinite(XD).all() and np.isfinite(XH).all() and (XD > 0).all() and (XH > 0).all()
    assert z.shape == (8,) and (z == 0).all()


@pytest.mark.parametrize("scenario", rg.SCENARIOS)
def test_each_series_is_the_recast_panel_of_its_own_seed(scenario):
    XD, XH, _ = rg.recast_panel(3, n=6, scenario=scenario)
    for j in range(3):
        wide, _, _, pre = simulate_recast_panel(scenario, 0.0, rg.series_seed(3, j), n_control=5)
        Y = wide.to_numpy().T
        assert pre == DAYS[scenario][0]
        assert np.array_equal(XD[:, :, j], Y[:, :pre]) and np.array_equal(XH[:, :, j], Y[:, pre:])


def test_the_three_series_are_different_draws():
    XD, _, _ = rg.recast_panel(1, n=6)
    assert not np.array_equal(XD[:, :, 0], XD[:, :, 1])
    assert not np.array_equal(XD[:, :, 1], XD[:, :, 2])


def test_the_same_seed_gives_the_same_panel_and_another_seed_another():
    a, b, c = rg.recast_panel(2, n=6), rg.recast_panel(2, n=6), rg.recast_panel(5, n=6)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_series_seeds_never_collide_across_panels():
    seeds = {rg.series_seed(s, j) for s in range(200) for j in range(3)}
    assert len(seeds) == 600


def test_the_outlier_scenario_inflates_one_market():
    base, _, _ = rg.recast_panel(4, n=10, scenario="A1")
    out, _, _ = rg.recast_panel(4, n=10, scenario="A2")
    ratio = out[:, :, 0].mean(axis=1) / base[:, :, 0].mean(axis=1)
    assert np.sum(~np.isclose(ratio, 1.0)) == 1 and ratio.max() == pytest.approx(5.0)


def test_the_short_scenario_has_thirty_design_days():
    XD, XH, _ = rg.recast_panel(0, n=6, scenario="A4")
    assert XD.shape[1] == 30 and XH.shape[1] == 15


def test_the_smallest_panel_has_four_markets():
    XD, _, _ = rg.recast_panel(0, n=4)
    assert XD.shape[0] == 4


def test_extra_arguments_from_the_study_are_ignored():
    """``covariate_paths.panel`` is called with ``k``; a generator standing in for it takes and ignores it."""
    a = rg.recast_panel(0, n=6, k=4)
    b = rg.recast_panel(0, n=6)
    assert np.array_equal(a[0], b[0])


@pytest.mark.parametrize("scenario", ["A3", "B1", "", "a1"])
def test_a_scenario_outside_the_grid_is_refused(scenario):
    with pytest.raises(ValueError, match="scenario"):
        rg.recast_panel(0, n=6, scenario=scenario)


@pytest.mark.parametrize("n", [3, 0, -2])
def test_fewer_than_four_markets_are_refused(n):
    with pytest.raises(ValueError, match="markets"):
        rg.recast_panel(0, n=n)


@pytest.mark.parametrize("seed", [-1, 10_000_000])
def test_a_seed_outside_the_range_is_refused(seed):
    with pytest.raises(ValueError, match="seed"):
        rg.recast_panel(seed, n=6)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, rg.MAX_SEED), st.integers(4, 30), st.sampled_from(rg.SCENARIOS))
def test_every_panel_in_the_domain_is_its_three_recast_draws(seed, n, scenario):
    XD, XH, z = rg.recast_panel(seed, n=n, scenario=scenario)
    pre, post = DAYS[scenario]
    assert XD.shape == (n, pre, 3) and XH.shape == (n, post, 3) and z.shape == (n,)
    assert np.isfinite(XD).all() and (XD > 0).all() and (XH > 0).all()
    j = seed % 3
    wide, _, _, _ = simulate_recast_panel(scenario, 0.0, rg.series_seed(seed, j), n_control=n - 1)
    assert np.array_equal(XD[:, :, j], wide.to_numpy().T[:, :pre])


@settings(max_examples=40, deadline=None)
@given(st.integers(-5, rg.MAX_SEED + 5), st.integers(-2, 8), st.text(max_size=3))
def test_the_generator_returns_a_panel_or_raises_value_error(seed, n, scenario):
    """Over every argument, invalid ones included: a panel when all three are in range, else ValueError."""
    ok = 0 <= seed <= rg.MAX_SEED and n >= 4 and scenario in rg.SCENARIOS
    if ok:
        assert rg.recast_panel(seed, n=n, scenario=scenario)[0].shape[0] == n
    else:
        with pytest.raises(ValueError):
            rg.recast_panel(seed, n=n, scenario=scenario)
