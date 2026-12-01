"""Tests of the anticlustering strata (strata_anti.py)."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import strata_anti as sa
from mlsynth.utils.pangeo_helpers import strata


def _rows(seed, n, d=6):
    return np.random.default_rng(seed).normal(size=(n, d)) * np.random.default_rng(seed + 1).uniform(0.5, 3.0, size=n)[:, None]


def _sizes(n, k):
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 40), k=st.integers(1, 6))
def test_sizes_are_kept_and_every_unit_is_labelled(seed, n, k):
    k = min(k, n // 2) or 1
    sizes = _sizes(n, k)
    lab, W = sa.anticluster(_rows(seed, n), sizes, seed=seed)
    assert lab.shape == (n,)
    assert sorted(np.bincount(lab, minlength=k).tolist()) == sorted(sizes)
    assert W == pytest.approx(strata.within(_rows(seed, n), lab), rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 30), k=st.integers(2, 5))
def test_the_swap_gain_is_the_change_in_w(seed, n, k):
    k = min(k, n // 2)
    X = _rows(seed, n)
    lab = np.random.default_rng(seed).permutation(np.repeat(np.arange(k), _sizes(n, k)))
    rng = np.random.default_rng(seed + 7)
    i, j = rng.choice(n, 2, replace=False)
    if lab[i] == lab[j]:
        return
    S = np.stack([X[lab == c].sum(axis=0) for c in range(k)])
    cnt = np.bincount(lab, minlength=k)
    gain = sa.swap_gain(X, S, cnt, lab, i, j)
    after = lab.copy(); after[i], after[j] = lab[j], lab[i]
    assert gain == pytest.approx(strata.within(X, after) - strata.within(X, lab), abs=1e-8 * (1 + np.abs(X).sum()))


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 30), k=st.integers(2, 4))
def test_no_single_swap_raises_w_at_the_end(seed, n, k):
    k = min(k, n // 2)
    X = _rows(seed, n)
    lab, W = sa.anticluster(X, _sizes(n, k), seed=seed)
    for i in range(n):
        for j in range(i + 1, n):
            if lab[i] != lab[j]:
                after = lab.copy(); after[i], after[j] = lab[j], lab[i]
                assert strata.within(X, after) <= W + 1e-9 * (1 + W)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(8, 40), k=st.integers(2, 4))
def test_anticlusters_are_no_tighter_than_kmeans_clusters(seed, n, k):
    k = min(k, n // 2)
    X = _rows(seed, n)
    sizes = _sizes(n, k)
    _, W_anti = sa.anticluster(X, sizes, seed=seed)
    _, W_km = strata.balanced_kmeans(X, sizes, seed=seed)
    assert W_anti >= W_km - 1e-9 * (1 + W_km)


def test_the_same_seed_gives_the_same_strata():
    X = _rows(3, 24)
    a, _ = sa.anticluster(X, [8, 8, 8], seed=5)
    b, _ = sa.anticluster(X, [8, 8, 8], seed=5)
    assert np.array_equal(a, b)


def test_one_stratum_holds_everyone():
    lab, W = sa.anticluster(_rows(1, 10), [10], seed=0)
    assert np.all(lab == 0) and W == pytest.approx(strata.within(_rows(1, 10), lab))


def test_each_stratum_centroid_sits_near_the_whole_arm():
    """The point of anticlustering: every stratum a miniature of the arm (two far-apart blobs split evenly)."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-10, 1, (16, 3)), rng.normal(10, 1, (16, 3))])
    lab, _ = sa.anticluster(X, [8, 8, 8, 8], seed=0)
    for c in range(4):
        assert np.sum(X[lab == c, 0] < 0) == 4


@pytest.mark.parametrize("sizes", [[3, 3], [5, 6], [0, 12]])
def test_sizes_must_cover_the_units_once(sizes):
    with pytest.raises(ValueError, match="sizes"):
        sa.anticluster(_rows(1, 12), sizes, seed=0)
