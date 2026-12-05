"""Tests of the subspace strata check (strata_subspace.py)."""
import itertools

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import strata_subspace as ss
from mlsynth.utils.pangeo_helpers import strata


def _rows(seed, n, d=6):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)) * rng.uniform(0.5, 3.0, size=n)[:, None]


def _sizes(n, k):
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


def _objective(X, lab, rank):
    """The residual of ``lab`` under its own fit, computed here from the definition: each stratum's best-fit rank
    affine subspace is its mean plus the top right singular vectors of its centred rows."""
    total = 0.0
    for j in np.unique(lab):
        M = X[lab == j]
        C = M - M.mean(axis=0)
        s = np.linalg.svd(C, compute_uv=False)
        total += float((s[rank:] ** 2).sum())
    return total


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 40), k=st.integers(1, 5), rank=st.integers(0, 3))
def test_sizes_are_kept_and_the_residual_is_the_labels_own(seed, n, k, rank):
    k = min(k, n // 2) or 1
    sizes = _sizes(n, k)
    X = _rows(seed, n)
    lab, R = ss.ksub(X, sizes, rank, seed=seed, restarts=4)
    assert lab.shape == (n,)
    assert sorted(np.bincount(lab, minlength=k).tolist()) == sorted(sizes)
    assert R == pytest.approx(_objective(X, lab, rank), rel=1e-9, abs=1e-9)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 36), k=st.integers(2, 4), rank=st.integers(0, 3))
def test_the_result_is_no_worse_than_any_start(seed, n, k, rank):
    k = min(k, n // 2)
    sizes = _sizes(n, k)
    X = _rows(seed, n)
    start = np.random.default_rng(seed + 1).permutation(np.repeat(np.arange(k), sizes))
    _, R = ss.ksub(X, sizes, rank, seed=seed, restarts=0, starts=(start,))
    assert R <= _objective(X, start, rank) * (1 + 1e-9) + 1e-9


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 36), k=st.integers(2, 4))
def test_rank_zero_is_the_kmeans_criterion(seed, n, k):
    """A rank-0 affine subspace is the stratum's mean, so the residual is the within-stratum sum of squares."""
    k = min(k, n // 2)
    X = _rows(seed, n)
    lab, R = ss.ksub(X, _sizes(n, k), 0, seed=seed, restarts=3)
    assert R == pytest.approx(strata.within(X, lab), rel=1e-9)


def test_two_crossing_lines_are_separated_where_kmeans_cannot():
    """The point of subspace strata: points on two lines through one centre share a mean, so k-means splits them at
    random, while rank-1 strata put each line in its own stratum."""
    t = np.linspace(-5, 5, 12)
    X = np.vstack([np.outer(t, [1, 0, 0]), np.outer(t + 0.2, [0, 1, 0])])
    truth = np.repeat([0, 1], 12)
    lab, R = ss.ksub(X, [12, 12], 1, seed=0)
    assert R == pytest.approx(0.0, abs=1e-18)
    assert abs(strata.rand_agreement(lab, truth) - 1.0) < 1e-12
    km, _ = strata.balanced_kmeans(X, [12, 12], seed=0)
    assert strata.rand_agreement(km, truth) < 0.75


def test_the_same_seed_gives_the_same_strata():
    X = _rows(3, 24)
    a, _ = ss.ksub(X, [8, 8, 8], 2, seed=5)
    b, _ = ss.ksub(X, [8, 8, 8], 2, seed=5)
    assert np.array_equal(a, b)


def test_one_stratum_holds_everyone():
    X = _rows(1, 10)
    lab, R = ss.ksub(X, [10], 2, seed=0)
    assert np.all(lab == 0) and R == pytest.approx(_objective(X, lab, 2))


@pytest.mark.parametrize("sizes", [[3, 3], [5, 6], [0, 12]])
def test_sizes_must_cover_the_units_once(sizes):
    with pytest.raises(ValueError, match="sizes"):
        ss.ksub(_rows(1, 12), sizes, 1, seed=0)


def test_the_rank_cannot_be_negative():
    with pytest.raises(ValueError, match="rank"):
        ss.ksub(_rows(1, 12), [6, 6], -1, seed=0)


@settings(max_examples=30, deadline=None)
@given(n=st.integers(4, 8), k=st.integers(2, 3), m=st.integers(2, 4), data=st.data())
def test_the_random_rate_is_the_share_of_partitions_keeping_the_group(n, k, m, data):
    """random_kept against every labelling with the given sizes, each equally likely."""
    k = min(k, n // 2)
    m = min(m, n)
    sizes = _sizes(n, k)
    group = sorted(data.draw(st.lists(st.integers(0, n - 1), min_size=m, max_size=m, unique=True)))
    owner = np.repeat(np.arange(k), sizes)
    labellings = {tuple(owner[list(p)]) for p in itertools.permutations(range(n))}
    hits = sum(len({lab[i] for i in group}) == 1 for lab in labellings)
    assert ss.random_kept([group], sizes, n)[0] == pytest.approx(hits / len(labellings), rel=1e-12)


def test_kept_counts_whole_groups_by_size():
    lab = np.array([0, 0, 0, 0, 1, 1, 1, 0, 1, 1])
    groups = [[0, 1], [2, 3, 4], [5, 6, 8, 9], [7, 2]]
    out = ss.kept(groups, lab)
    assert out["KEPT"] == pytest.approx(0.75)
    assert out["K2"] == pytest.approx(1.0) and out["K3"] == pytest.approx(0.0) and out["K4"] == pytest.approx(1.0)
    assert out["MK"] == pytest.approx(8 / 11)


def test_kept_reports_no_rate_for_an_absent_size():
    out = ss.kept([[0, 1], [2, 3]], np.array([0, 0, 1, 1]))
    assert out["KEPT"] == 1.0 and out["K3"] is None and out["K4"] is None


def test_kept_refuses_an_empty_design():
    with pytest.raises(ValueError, match="groups"):
        ss.kept([], np.array([0, 1]))


def test_a_start_must_fill_the_sizes():
    with pytest.raises(ValueError, match="start"):
        ss.ksub(_rows(1, 12), [6, 6], 1, seed=0, restarts=0, starts=(np.repeat([0, 1], [5, 7]),))


def test_there_must_be_a_start():
    with pytest.raises(ValueError, match="start"):
        ss.ksub(_rows(1, 12), [6, 6], 1, seed=0, restarts=0)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 30), k=st.integers(2, 4), rank=st.integers(0, 3))
def test_several_starts_keep_the_lowest_run(seed, n, k, rank):
    k = min(k, n // 2)
    sizes = _sizes(n, k)
    X = _rows(seed, n)
    rng = np.random.default_rng(seed + 1)
    starts = [rng.permutation(np.repeat(np.arange(k), sizes)) for _ in range(4)]
    alone = [ss.ksub(X, sizes, rank, restarts=0, starts=(s,))[1] for s in starts]
    _, R = ss.ksub(X, sizes, rank, restarts=0, starts=starts)
    assert R == pytest.approx(min(alone), rel=1e-12, abs=1e-12)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 30), k=st.integers(2, 4), rank=st.integers(0, 3))
def test_the_strata_are_a_fixed_point_of_the_lloyd_step(seed, n, k, rank):
    """Lloyd steps run until the labels stop moving, so starting again from the result changes nothing."""
    k = min(k, n // 2)
    sizes = _sizes(n, k)
    X = _rows(seed, n)
    lab, R = ss.ksub(X, sizes, rank, seed=seed, restarts=2)
    again, R2 = ss.ksub(X, sizes, rank, restarts=0, starts=(lab,))
    assert np.array_equal(again, lab) and R2 == pytest.approx(R, rel=1e-12, abs=1e-12)
