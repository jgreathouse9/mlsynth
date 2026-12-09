"""Tests for the design-time warning study (inference_signflip_warning.py)."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import inference_signflip_small as sfs
from benchmarks.studies.supergeo import inference_signflip_warning as sfw
from benchmarks.studies.supergeo import rca_signflip_small as rca


def test_placebo_scale_smoke():
    rng = np.random.default_rng(0)
    x = np.array([1.0, 2.0, 4.0])
    s = sfw.placebo_scale(x, 6, rng)
    assert s.shape == (3,) and np.all(np.isfinite(s)) and np.all(s > 0)


@settings(max_examples=30, deadline=None)
@given(st.lists(st.floats(0.1, 10.0), min_size=2, max_size=8), st.integers(0, 2 ** 31 - 1))
def test_placebo_scale_is_unbiased_in_square(x, seed):
    """Over many placebo windows sigma_hat^2 tends to (noise x)^2: the estimate targets the imbalance's scale."""
    x = np.asarray(x)
    s = sfw.placebo_scale(x, 20000, np.random.default_rng(seed), noise=0.1)
    assert np.allclose(s ** 2, (0.1 * x) ** 2, rtol=0.06)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(0.1, 10.0), min_size=1, max_size=10), st.floats(0.01, 5.0))
def test_count_is_scale_free_and_within_one_to_k(x, c):
    x = np.asarray(x)
    w = x / x.sum()
    n = sfw.estimated_pairs(w, x)
    assert 1.0 - 1e-9 <= n <= len(x) + 1e-9
    assert np.isclose(sfw.estimated_pairs(w, c * x), n)


def test_estimated_pairs_matches_the_rca_count():
    w = np.array([0.5, 0.3, 0.2])
    s = np.array([1.0, 2.0, 0.5])
    assert sfw.estimated_pairs(w, s) == pytest.approx(rca.contribution_pairs(w, s))


def test_panel_row_is_the_exact_coverage_and_the_counts():
    rng = np.random.default_rng(3)
    row = sfw.panel_row(6, 1.0, "size", "lift", rng, windows=(4, 12))
    rng = np.random.default_rng(3)
    w, tau, h, x = sfs.panel(6, 1.0, "lift", "size", rng)
    assert row["coverage"] == pytest.approx(sfs.exact_coverage(w, tau, h, "mean", 0.05))
    assert row["true_pairs"] == pytest.approx(rca.contribution_pairs(w, 0.1 * x))
    assert set(row) >= {"est_pairs_4", "est_pairs_12", "K", "sx", "weights", "pattern"}


def test_constant_effect_row_covers_whatever_the_count():
    rng = np.random.default_rng(1)
    for _ in range(5):
        row = sfw.panel_row(6, 1.0, "size", "constant", rng, windows=(4,))
        assert row["coverage"] >= 0.95 - 1e-12


def test_single_pair_counts_one():
    assert sfw.estimated_pairs(np.array([1.0]), np.array([3.0])) == pytest.approx(1.0)


def _rows():
    return [dict(coverage=c, true_pairs=p, est_pairs_4=p, pattern="lift")
            for c, p in [(0.5, 1.2), (0.9, 1.8), (0.95, 2.6), (0.96, 3.5), (0.95, 7.0)]]


def test_threshold_table_counts():
    t = sfw.threshold_table(_rows(), "est_pairs_4", (2.0, 3.0))
    # c0 = 2: flags the first two, both below 0.93.
    assert t[2.0] == dict(flagged=0.4, recall=1.0, precision=1.0, unflagged_median=0.95)
    # c0 = 3: flags three, two of them bad.
    assert t[3.0]["recall"] == 1.0 and t[3.0]["precision"] == pytest.approx(2 / 3)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.floats(0.0, 1.0), st.floats(1.0, 12.0)), min_size=1, max_size=30),
       st.floats(1.0, 12.0))
def test_threshold_rates_are_shares(pairs, c0):
    rows = [dict(coverage=c, true_pairs=p, pattern="lift") for c, p in pairs]
    t = sfw.threshold_table(rows, "true_pairs", (c0,))[c0]
    for k in ("flagged", "recall", "precision"):
        assert np.isnan(t[k]) or 0.0 <= t[k] <= 1.0


def test_bin_table_partitions_the_rows():
    rows = _rows()
    b = sfw.bin_table(rows, "true_pairs", (1.0, 2.0, 3.0, np.inf))
    assert sum(v["n"] for v in b.values()) == len(rows)


def test_failures_are_reported():
    with pytest.raises(ValueError, match="windows"):
        sfw.placebo_scale(np.ones(3), 0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="no rows"):
        sfw.threshold_table([], "true_pairs", (2.0,))
    with pytest.raises(ValueError, match="no rows"):
        sfw.bin_table([], "true_pairs", (1.0, np.inf))


def test_a_count_at_the_cutoff_is_not_flagged():
    rows = [dict(coverage=0.5, true_pairs=2.0), dict(coverage=0.96, true_pairs=5.0)]
    assert sfw.threshold_table(rows, "true_pairs", (2.0,))[2.0]["flagged"] == 0.0


def test_a_count_on_a_bin_edge_falls_in_one_bin():
    rows = [dict(coverage=0.9, true_pairs=2.0)]
    b = sfw.bin_table(rows, "true_pairs", (1.0, 2.0, 3.0))
    assert b[(1.0, 2.0)]["n"] == 0 and b[(2.0, 3.0)]["n"] == 1
