"""Tests of the design-time study's measurements (design_time_rca.py)."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import design_time_rca as dt


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), weeks=st.integers(2, 10))
def test_removing_the_day_of_week_profile_leaves_no_weekly_pattern_and_keeps_the_mean(seed, weeks):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(5, 7 * weeks)) + np.tile(rng.normal(size=(5, 7)) * 10, (1, weeks))
    Z = dt.remove_day_of_week(Y)
    assert np.allclose(Z.mean(1), Y.mean(1))
    for k in range(7):                                   # every weekday now has the market's overall mean
        assert np.allclose(Z[:, k::7].mean(1), Z.mean(1))


def test_a_pure_weekly_panel_becomes_flat():
    Y = np.tile(np.arange(7.0), (3, 4)) + np.array([[1.0], [5.0], [9.0]])
    Z = dt.remove_day_of_week(Y)
    assert np.allclose(Z, Z.mean(1, keepdims=True))


def test_rescale_gives_every_market_a_mean_of_one():
    Y = np.random.default_rng(0).uniform(1, 9, size=(4, 14))
    assert np.allclose(dt.rescale(Y).mean(1), 1.0)


def test_the_root_gap_is_the_design_cost_over_the_bound():
    assert dt.root_gap({"objective_value": 100.0, "lp_value": 88.0}) == pytest.approx(12.0)


def test_shape_reads_a_rank_one_weekly_panel_as_one_component_all_weekly():
    rng = np.random.default_rng(1)
    a = rng.uniform(1, 3, size=(6, 1))
    Y = 10 + a * np.tile(rng.normal(size=7), 6)
    f = dt.shape(Y)
    assert f["first"] == pytest.approx(1.0) and f["second"] == pytest.approx(0.0, abs=1e-12)
    assert f["dow"] == pytest.approx(1.0)


def test_shape_finds_no_weekly_share_in_a_panel_without_one():
    """A panel whose every weekday has the market's own mean: nothing for the profile removal to take out."""
    rng = np.random.default_rng(2)
    v = rng.normal(size=(6, 42))
    for k in range(7):
        v[:, k::7] -= v[:, k::7].mean(1, keepdims=True)
    Y = rng.normal(size=(6, 1)) * 5 + v
    assert dt.shape(Y)["dow"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("rank", [1, 3])
def test_the_toy_panel_is_seeded_and_its_shared_pattern_dominates_at_low_noise(rank):
    a, b = dt.toy_panel(3, 0.05, rank), dt.toy_panel(3, 0.05, rank)
    assert a.shape == (dt.TOY_N, dt.TOY_T) and np.array_equal(a, b)
    f = dt.shape(a)
    assert f["dow"] > 0.99
    assert (f["first"] > 0.99) if rank == 1 else (f["first"] < 0.99)
