"""Tests of the affinity strata with free sizes (strata_affinity.py)."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import strata_affinity as sa


def _blocks(sizes, w_in=1.0, w_out=0.0, seed=0):
    """An affinity with dense blocks of the given sizes, the markets shuffled: (A, true labels)."""
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(len(sizes)), sizes)
    perm = rng.permutation(z.size)
    z = z[perm]
    A = np.where(z[:, None] == z[None, :], w_in, w_out) * rng.uniform(0.5, 1.0, (z.size, z.size))
    A = (A + A.T) / 2.0
    np.fill_diagonal(A, 0.0)
    return A, z


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.all((a[:, None] == a[None, :]) == (b[:, None] == b[None, :])))


# smoke + unit: both builders recover separated blocks that fit under the cap
@pytest.mark.parametrize("build", [sa.capped_average, sa.line_strata])
def test_separated_blocks_are_recovered(build):
    A, z = _blocks([6, 4, 8, 5])
    lab = build(A, cap=8)
    assert _same(lab, z)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(2, 40), cap=st.integers(2, 12), density=st.floats(0.0, 1.0))
@pytest.mark.parametrize("build", [sa.capped_average, sa.line_strata])
def test_every_market_is_in_one_stratum_under_the_cap(build, seed, n, cap, density):
    if cap == 2 and n % 2:
        return
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1, (n, n)) * (rng.uniform(0, 1, (n, n)) < density)
    A = (A + A.T) / 2.0
    np.fill_diagonal(A, 0.0)
    lab = build(A, cap=cap)
    assert lab.shape == (n,)
    assert set(lab.tolist()) == set(range(int(lab.max()) + 1))     # labels 0..S-1
    assert np.bincount(lab).max() <= cap


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(2, 30), cap=st.integers(2, 10))
def test_the_line_cut_is_the_best_contiguous_cut_of_its_order(seed, n, cap):
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1, (n, n)); A = (A + A.T) / 2.0; np.fill_diagonal(A, 0.0)
    order = rng.permutation(n)
    if cap == 2 and n % 2:
        return
    lab = sa.cut_line(A, order, cap)
    best = sa.kept_share(A, lab)
    # every contiguous cut of the order into segments of 2 to cap keeps no more (brute force, small n)
    if n <= 12:
        import itertools
        for mask in itertools.product([0, 1], repeat=n - 1):
            cuts = [0] + [i + 1 for i, m in enumerate(mask) if m] + [n]
            if max(b - a for a, b in zip(cuts, cuts[1:])) > cap or min(b - a for a, b in zip(cuts, cuts[1:])) < 2:
                continue
            other = np.empty(n, dtype=int)
            for j, (a, b) in enumerate(zip(cuts, cuts[1:])):
                other[order[a:b]] = j
            assert sa.kept_share(A, other) <= best + 1e-12


# edge cases
def test_zero_affinity_still_partitions_under_the_cap():
    A = np.zeros((10, 10))
    for build in (sa.capped_average, sa.line_strata):
        lab = build(A, cap=4)
        assert np.bincount(lab).max() <= 4 and lab.size == 10


def test_cap_at_least_n_gives_one_stratum_on_a_connected_affinity():
    A, _ = _blocks([5, 5], w_in=1.0, w_out=0.2)
    assert sa.capped_average(A, cap=10).max() == 0
    assert sa.line_strata(A, cap=10).max() == 0


def test_lifetime_picks_the_planted_block_count_and_one_on_no_structure():
    A, z = _blocks([8, 8, 8, 8], w_in=1.0, w_out=0.05)
    k, _ = sa.lifetime(A)
    assert k == 4
    k1, _ = sa.lifetime(np.ones((12, 12)) - np.eye(12))
    assert k1 == 1


# failure: invalid input is reported
@pytest.mark.parametrize("bad", [dict(cap=1), dict(cap=0)])
def test_a_cap_below_two_is_refused(bad):
    A, _ = _blocks([3, 3])
    for build in (sa.capped_average, sa.line_strata):
        with pytest.raises(ValueError, match="cap"):
            build(A, **bad)


def test_an_asymmetric_or_negative_affinity_is_refused():
    A, _ = _blocks([3, 3])
    B = A.copy(); B[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        sa.capped_average(B, cap=4)
    with pytest.raises(ValueError, match="non-negative"):
        sa.line_strata(-A, cap=4)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(2, 40), cap=st.integers(2, 12), density=st.floats(0.0, 1.0))
@pytest.mark.parametrize("build", [sa.capped_average, sa.line_strata])
def test_every_stratum_holds_a_pair(build, seed, n, cap, density):
    """A stratum of one market has no design (no supergeo pair), so every stratum holds at least two."""
    if cap == 2 and n % 2:
        return                                   # no such partition exists; refused (below)
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1, (n, n)) * (rng.uniform(0, 1, (n, n)) < density)
    A = (A + A.T) / 2.0
    np.fill_diagonal(A, 0.0)
    assert np.bincount(build(A, cap=cap)).min() >= 2


def test_a_market_tied_to_nobody_is_not_left_alone():
    A, _ = _blocks([4, 4, 1], w_in=1.0)      # the block of one has no affinity to anyone
    for build in (sa.capped_average, sa.line_strata):
        lab = build(A, cap=4)
        assert np.bincount(lab).min() >= 2 and np.bincount(lab).max() <= 4


@pytest.mark.parametrize("n", [3, 5, 9])
def test_an_odd_count_under_a_cap_of_two_is_refused(n):
    A = np.ones((n, n)) - np.eye(n)
    for build in (sa.capped_average, sa.line_strata):
        with pytest.raises(ValueError, match="cannot be split"):
            build(A, cap=2)


def test_importing_the_study_leaves_the_thread_variables_alone():
    """The study pins one thread per runtime when it runs, not on import: the test suite imports it into every
    pytest worker, and a NUMBA_NUM_THREADS set there and later restored away stops numba from compiling."""
    import subprocess
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    env = {k: v for k, v in __import__("os").environ.items() if not k.endswith("_NUM_THREADS")}
    code = ("import os, sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import strata_affinity; "
            "print(sorted(k for k in os.environ if k.endswith('_NUM_THREADS')))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(here.parents[2]), str(here)],
                         env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"
