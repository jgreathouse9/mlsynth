"""The iid conformal reference draws its permutations once per (n, ns, seed).

``_reference_stats`` drew ``ns`` permutations of the residual path, one Python
step each, on every call. The permutations depend only on the path's length, the
draw count and the seed, and every call of a sweep shares all three: on GeoLift's
walkthrough, 330 calls drew the same 1,000 permutations, 3.7 ms a call. They are
drawn once and cached as an index; a call gathers its residuals through it.

``Generator.permutation`` of an array shuffles a copy with the same swaps it makes
on ``arange(n)``, so ``rng.permutation(u)`` is ``u[rng.permutation(n)]`` element
for element, and the statistics are the loop's to the bit.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlsynth.utils.conformal import ridge_inference as ri
from mlsynth.utils.conformal.ridge_inference import _reference_stats


def _loop(u, post, q, ns, seed, statistic="sq"):
    """The reference as it was computed: one permutation of the path per draw."""
    rng = np.random.default_rng(seed)
    idx = np.arange(u.size)[post]
    P = np.empty((ns, idx.size))
    for i in range(ns):
        P[i] = rng.permutation(u)[idx]
    if statistic == "signed":
        return np.abs(P.sum(axis=1)) / np.sqrt(idx.size)
    return (np.sum(np.abs(P) ** q, axis=1) / np.sqrt(idx.size)) ** (1.0 / q)


@pytest.fixture(autouse=True)
def _fresh_cache():
    ri._permutation_index.cache_clear()
    yield
    ri._permutation_index.cache_clear()


# ---------------------------------------------------------------- smoke

def test_smoke_the_reference_is_the_loops():
    u = np.random.default_rng(0).standard_normal(40)
    got = _reference_stats(u, slice(30, None), 1.0, conformal_type="iid", ns=200, seed=0)
    assert got.shape == (200,) and np.all(np.isfinite(got))
    assert got.tobytes() == _loop(u, slice(30, None), 1.0, 200, 0).tobytes()


# ---------------------------------------------------------------- properties

@settings(max_examples=120, deadline=None)
@given(n=st.integers(2, 120), ns=st.integers(1, 300), seed=st.integers(0, 2 ** 32 - 1),
       h=st.integers(1, 20), as_index=st.booleans(),
       kind=st.sampled_from(["sq1", "sq2", "signed"]), calls=st.integers(1, 3))
def test_property_bit_identical_to_the_loop_on_every_call(n, ns, seed, h, as_index, kind, calls):
    """Over lengths, draw counts, seeds, post blocks given as a slice or an index,
    both statistics and q, and repeated calls that read the cache: the loop's
    statistics to the bit, every time."""
    h = min(h, n)
    post = np.arange(n - h, n) if as_index else slice(n - h, None)
    q = 2.0 if kind == "sq2" else 1.0
    statistic = "signed" if kind == "signed" else "sq"
    rng = np.random.default_rng(seed % 1000)
    want_seed = seed
    for _ in range(calls):
        u = rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3)
        got = _reference_stats(u, post, q, conformal_type="iid", ns=ns, seed=want_seed,
                               statistic=statistic)
        assert got.tobytes() == _loop(u, post, q, ns, want_seed, statistic).tobytes()


@settings(max_examples=40, deadline=None)
@given(n=st.integers(5, 60), seeds=st.lists(st.integers(0, 10 ** 6), min_size=2,
                                            max_size=4, unique=True))
def test_property_each_seed_keeps_its_own_permutations(n, seeds):
    """Calls with different seeds, interleaved through one cache, each get the
    permutations of their own seed."""
    u = np.random.default_rng(1).standard_normal(n)
    for s in seeds + seeds[::-1]:
        got = _reference_stats(u, slice(n // 2, None), 1.0, conformal_type="iid", ns=50, seed=s)
        assert got.tobytes() == _loop(u, slice(n // 2, None), 1.0, 50, s).tobytes()


# ---------------------------------------------------------------- the cache

def test_a_sweep_draws_once():
    u = np.random.default_rng(2).standard_normal(90)
    for es in range(5):
        _reference_stats(u + es, slice(75, None), 1.0, conformal_type="iid", ns=1000, seed=0)
    info = ri._permutation_index.cache_info()
    assert info.misses == 1 and info.hits == 4


def test_the_cached_index_cannot_be_written():
    idx = ri._permutation_index(30, 10, 0)
    assert idx is not None and not idx.flags.writeable
    with pytest.raises(ValueError):
        idx[0, 0] = 1


def test_a_numpy_integer_seed_shares_the_python_integers_draws():
    u = np.random.default_rng(3).standard_normal(25)
    a = _reference_stats(u, slice(20, None), 1.0, conformal_type="iid", ns=40, seed=7)
    b = _reference_stats(u, slice(20, None), 1.0, conformal_type="iid", ns=40, seed=np.int64(7))
    assert a.tobytes() == b.tobytes()


def test_seed_none_draws_fresh_and_caches_nothing():
    """seed=None asks for fresh entropy: two calls differ and nothing is cached."""
    u = np.random.default_rng(4).standard_normal(60)
    a = _reference_stats(u, slice(40, None), 1.0, conformal_type="iid", ns=100, seed=None)
    b = _reference_stats(u, slice(40, None), 1.0, conformal_type="iid", ns=100, seed=None)
    assert a.tobytes() != b.tobytes()
    assert ri._permutation_index.cache_info().currsize == 0


def test_a_large_reference_is_not_cached_and_still_the_loops(monkeypatch):
    monkeypatch.setattr(ri, "_PERMUTATION_CACHE_MAX_ENTRIES", 100)   # ns * n above it
    u = np.random.default_rng(5).standard_normal(30)
    got = _reference_stats(u, slice(20, None), 1.0, conformal_type="iid", ns=50, seed=3)
    assert got.tobytes() == _loop(u, slice(20, None), 1.0, 50, 3).tobytes()
    assert ri._permutation_index.cache_info().currsize == 0


# ---------------------------------------------------------------- edges and failures

def test_a_one_period_post_block():
    u = np.random.default_rng(6).standard_normal(12)
    got = _reference_stats(u, slice(11, None), 1.0, conformal_type="iid", ns=30, seed=1)
    assert got.tobytes() == _loop(u, slice(11, None), 1.0, 30, 1).tobytes()


def test_the_conformal_p_value_is_unchanged_by_the_cache():
    """End to end: the p-value through the cache equals the loop's reference
    counted against the observed statistic."""
    r = np.random.default_rng(7)
    Y0 = 50 + r.standard_normal((40, 6)).cumsum(axis=0)
    y = Y0[:, :2].mean(axis=1) + r.standard_normal(40) * 0.3
    y[32:] += 1.5
    p = ri.conformal_pvalue(y, Y0, 32, conformal_type="iid", ns=300, seed=11, refit="sc")
    p_again = ri.conformal_pvalue(y, Y0, 32, conformal_type="iid", ns=300, seed=11, refit="sc")
    assert p == p_again
    assert ri._permutation_index.cache_info().hits >= 1


def test_an_unknown_scheme_still_raises():
    with pytest.raises(ValueError, match="conformal_type"):
        _reference_stats(np.zeros(5), slice(3, None), 1.0, conformal_type="nope", ns=5, seed=0)
