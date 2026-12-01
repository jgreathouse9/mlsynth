"""Tests of the LP-guided strata (strata_lp.py)."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import strata_lp as sl
from benchmarks.studies.supergeo import strata_planted as sp
from mlsynth.utils.pangeo_helpers import columns, strata

Q = 2


def _arm(seed, n, s=1.0, sigma=0.5):
    YD, _, planted = sp.panel(n, seed, s, sigma)
    pool = columns.score_columns(np.arange(n), YD, Q)
    k = columns.min_groups(n, Q, 1)
    return YD, planted, pool, k, columns.root_lp(pool, k)


def _sizes(n, k):
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), G=st.integers(2, 5), s=st.floats(0.0, 2.0))
def test_the_lp_weights_solve_the_root_lp(seed, G, s):
    n = 4 * G
    YD, planted, pool, k, root = _arm(seed, n, s)
    x, rows = sl.lp_weights(pool, root, k)
    assert np.all(x >= -1e-9) and np.all(x <= 1 + 1e-9)
    cover = np.zeros(n)
    for w, j in zip(x, rows):
        cover[pool.members[j][pool.members[j] >= 0]] += w
    np.testing.assert_allclose(cover, 1.0, atol=1e-7)                 # every market covered once
    assert x.sum() >= k - 1e-7
    assert float(pool.cost[rows] @ x) == pytest.approx(root.lp_value, rel=1e-6, abs=1e-9)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), G=st.integers(2, 5))
def test_the_affinity_is_symmetric_and_sums_to_the_lp_mass(seed, G):
    n = 4 * G
    _, _, pool, k, root = _arm(seed, n)
    x, rows = sl.lp_weights(pool, root, k)
    A = sl.affinity(pool, x, rows, n)
    assert np.allclose(A, A.T) and np.all(np.diag(A) == 0) and np.all(A >= -1e-12)
    m = np.array([np.sum(pool.members[j] >= 0) for j in rows])
    assert A.sum() / 2 == pytest.approx(float(x @ (m * (m - 1) / 2)), rel=1e-9)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 24), k=st.integers(2, 4))
def test_the_swap_gain_is_the_change_in_kept_affinity(seed, n, k):
    k = min(k, n // 2)
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1, (n, n)); A = np.triu(A, 1); A = A + A.T
    lab = rng.permutation(np.repeat(np.arange(k), _sizes(n, k)))
    i, j = rng.choice(n, 2, replace=False)
    if lab[i] == lab[j]:
        return
    after = lab.copy(); after[i], after[j] = lab[j], lab[i]
    assert sl.swap_gain(A, lab, i, j) == pytest.approx(sl.kept(A, after) - sl.kept(A, lab), abs=1e-9)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), G=st.integers(3, 6), s=st.floats(0.0, 2.0))
def test_the_strata_keep_the_sizes_and_no_single_swap_keeps_more(seed, G, s):
    n = 4 * G
    YD, _, pool, k, root = _arm(seed, n, s)
    sizes = _sizes(n, 2)
    lab = sl.lp_strata(pool, root, k, strata.cost_rows(YD, "ss_res"), sizes)
    assert sorted(np.bincount(lab).tolist()) == sorted(sizes)
    x, rows = sl.lp_weights(pool, root, k)
    A = sl.affinity(pool, x, rows, n)
    for i in range(n):
        for j in range(i + 1, n):
            if lab[i] != lab[j]:
                assert sl.swap_gain(A, lab, i, j) <= 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_without_noise_the_strata_keep_every_planted_group(seed):
    """The LP's optimum is the planted design when it costs zero, so strata of whole multiples of four keep it."""
    n = 32
    YD, planted, pool, k, root = _arm(seed, n, s=2.0, sigma=0.0)
    lab = sl.lp_strata(pool, root, k, strata.cost_rows(YD, "ss_res"), [16, 16])
    assert sp.kept(planted, lab) == 1.0


def test_the_kept_affinity_is_at_least_the_kmeans_start():
    n = 24
    YD, _, pool, k, root = _arm(3, n, s=2.0, sigma=0.5)
    X = strata.cost_rows(YD, "ss_res")
    x, rows = sl.lp_weights(pool, root, k)
    A = sl.affinity(pool, x, rows, n)
    start = strata.balanced_kmeans(X, [12, 12], seed=0)[0]
    lab = sl.lp_strata(pool, root, k, X, [12, 12])
    assert sl.kept(A, lab) >= sl.kept(A, start) - 1e-12


def test_sizes_must_cover_the_units_once():
    YD, _, pool, k, root = _arm(1, 12)
    with pytest.raises(ValueError, match="sizes"):
        sl.lp_strata(pool, root, k, strata.cost_rows(YD, "ss_res"), [6, 5])


# ---------------------------------------------------------------- Kernighan-Lin bisection

def _blocks(G, size, w_in=1.0, w_out=0.05, seed=0):
    """G cliques of `size` markets each (weight w_in inside), light random weight between them, shuffled."""
    n = G * size
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, w_out, (n, n)); A = np.triu(A, 1); A = A + A.T
    for g in range(G):
        b = np.arange(g * size, (g + 1) * size)
        A[np.ix_(b, b)] = w_in
    np.fill_diagonal(A, 0.0)
    perm = rng.permutation(n)
    return A[np.ix_(perm, perm)], perm // size              # position i holds original market perm[i]


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), G=st.sampled_from([2, 4, 6]))
def test_kl_bisection_keeps_every_clique_whole_where_single_swaps_cannot(seed, G):
    """Two strata: Kernighan-Lin's bisection moves a clique split two and two, which no single swap does."""
    A, block = _blocks(G, 4, seed=seed)
    n = A.shape[0]
    start = np.random.default_rng(seed).permutation(np.repeat(np.arange(2), n // 2))
    lab = sl.kl_partition(A, start, [n // 2] * 2)
    assert sorted(np.bincount(lab).tolist()) == [n // 2] * 2
    for g in range(G):
        assert len(set(lab[block == g].tolist())) == 1


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(8, 32), k=st.sampled_from([2, 3, 4]))
def test_kl_ends_where_no_single_swap_keeps_more(seed, n, k):
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1, (n, n)); A = np.triu(A, 1); A = A + A.T
    sizes = _sizes(n, k)
    start = rng.permutation(np.repeat(np.arange(k), sizes))
    lab = sl.kl_partition(A, start, sizes)
    for i in range(n):                                   # a local optimum over single swaps too
        for j in range(i + 1, n):
            if lab[i] != lab[j]:
                assert sl.swap_gain(A, lab, i, j) <= 1e-9


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(8, 32), k=st.sampled_from([2, 3, 4]))
def test_kl_never_keeps_less_than_its_start(seed, n, k):
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1, (n, n)); A = np.triu(A, 1); A = A + A.T
    sizes = _sizes(n, k)
    start = rng.permutation(np.repeat(np.arange(k), sizes))
    lab = sl.kl_partition(A, start, sizes)
    assert sorted(np.bincount(lab, minlength=k).tolist()) == sorted(sizes)
    assert sl.kept(A, lab) >= sl.kept(A, start) - 1e-9


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), G=st.sampled_from([4, 8]))
def test_kl_keeps_cliques_whole_in_four_strata(seed, G):
    A, block = _blocks(G, 4, seed=seed)
    n = A.shape[0]
    start = np.random.default_rng(seed).permutation(np.repeat(np.arange(4), n // 4))
    lab = sl.kl_partition(A, start, [n // 4] * 4)
    assert sum(len(set(lab[block == g].tolist())) == 1 for g in range(G)) >= G - 1   # at most one left split
