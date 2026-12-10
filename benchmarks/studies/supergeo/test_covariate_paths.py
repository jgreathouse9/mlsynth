import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import covariate_paths as cp


def test_panel_shapes_and_communities():
    XD, XH, z = cp.panel(0)
    assert XD.shape == (cp.N, cp.TD, 3) and XH.shape == (cp.N, cp.TH, 3)
    assert np.all(np.isfinite(XD)) and np.all(np.isfinite(XH))
    assert np.bincount(z).tolist() == [cp.N // cp.K] * cp.K


def test_weight_zero_leaves_sales_alone():
    XD, XH, _ = cp.panel(1)
    CD, CH = cp.prepare(XD, XH, 0.0)
    assert np.allclose(CD[:, :, 1:], 0) and np.allclose(CH[:, :, 1:], 0)
    assert np.allclose(CD[:, :, 0], XD[:, :, 0] - XD[:, :, 0].mean(axis=1, keepdims=True))


def test_prepare_refuses_a_negative_weight_and_a_constant_series():
    XD, XH, _ = cp.panel(2)
    with pytest.raises(ValueError, match="nonnegative"):
        cp.prepare(XD, XH, -0.1)
    XD[:, :, 2] = 7.0
    with pytest.raises(ValueError, match="constant"):
        cp.prepare(XD, XH, 1.0)


def test_same_community_counts_groups_inside_one_community():
    z = np.array([0, 0, 1, 1])
    assert cp.same_community([{"members": [0, 1]}, {"members": [2, 3]}], z) == 1.0
    assert cp.same_community([{"members": [0, 2]}, {"members": [1, 3]}], z) == 0.0
    with pytest.raises(ValueError, match="no groups"):
        cp.same_community([], z)


def test_identical_halves_cost_nothing():
    XD, XH, _ = cp.panel(3)
    CD, _ = cp.prepare(XD, XH, 1.0)
    Y = cp.stack(CD)
    Y[1] = Y[0] + 5.0  # a level shift is removed
    assert cp.gap_cost(Y, [0], [1]) == pytest.approx(0.0, abs=1e-9)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**16), st.floats(0.0, 4.0), st.permutations(range(8)), st.integers(1, 2), st.integers(1, 2))
def test_stacked_cost_is_the_weighted_sum_over_series(seed, w, perm, a, b):
    rng = np.random.default_rng(seed)
    XD = rng.normal(size=(8, 12, 3)) + rng.normal(0, 10, size=(8, 1, 3))
    XH = rng.normal(size=(8, 6, 3))
    CD, _ = cp.prepare(XD, XH, w)
    side_a, side_b = list(perm[:a]), list(perm[a:a + b])
    whole, parts = cp.stacked_cost(CD, side_a, side_b)
    assert whole == pytest.approx(parts, rel=1e-9, abs=1e-9)
    sales_only, _ = cp.stacked_cost(cp.prepare(XD, XH, 0.0)[0], side_a, side_b)
    assert whole >= sales_only - 1e-9


def test_balanced_halves_compares_the_halves_communities():
    z = np.array([0, 0, 1, 1])
    assert cp.balanced_halves([{"side_a": [0, 2], "side_b": [1, 3]}], z) == 1.0
    assert cp.balanced_halves([{"side_a": [0, 1], "side_b": [2, 3]}], z) == 0.0
    with pytest.raises(ValueError, match="no groups"):
        cp.balanced_halves([], z)
