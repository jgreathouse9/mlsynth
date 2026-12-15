"""Tests of the numpy port of GeoLift's ``dtw > 0`` market ranking (``port.py``).

The gold files under ``gold/`` are the output of GeoLift's own
``MarketSelection`` and MarketMatching's own ``best_matches`` on
``basedata/geolift_market_data.csv``, written by ``reference.R``. The kernel is
also checked against a full-table dynamic programme that shares no code with it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

from . import port

HERE = Path(__file__).resolve().parent
GOLD = HERE / "gold"
PANEL = HERE.parents[2] / "basedata" / "geolift_market_data.csv"


def _wide(drop=()):
    panel = pd.read_csv(PANEL)
    wide = panel.pivot(index="date", columns="location", values="Y").sort_index()
    return wide[[c for c in sorted(wide.columns) if c not in drop]]


def _full_table_dtw(x, y, band=1):
    """Banded symmetric2 DTW by the textbook full table, one pair at a time."""
    n, m = len(x), len(y)
    cost = np.full((n, m), np.inf)
    for i in range(n):
        for j in range(m):
            if abs(i - j) > band:
                continue
            d = abs(x[i] - y[j])
            if i == 0 and j == 0:
                cost[i, j] = d
                continue
            best = np.inf
            if i > 0 and j > 0:
                best = min(best, cost[i - 1, j - 1] + 2.0 * d)
            if i > 0:
                best = min(best, cost[i - 1, j] + d)
            if j > 0:
                best = min(best, cost[i, j - 1] + d)
            cost[i, j] = best
    return cost[n - 1, m - 1]


panels = hnp.arrays(
    dtype=float,
    shape=st.tuples(st.integers(4, 12), st.integers(2, 5)),
    elements=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
)


# --- against the R reference ------------------------------------------------

@pytest.mark.parametrize("tag,drop", [("all", ()), ("excl", ("honolulu",))])
@pytest.mark.parametrize("weight", [0.25, 0.5, 0.75, 1])
def test_ranked_table_equals_the_r_reference_cell_for_cell(tag, drop, weight):
    gold = pd.read_csv(GOLD / f"best_controls_{tag}_{weight}.csv", header=None)
    ours = port.rank_markets_by_dtw(_wide(drop), float(weight))
    table = np.column_stack([ours.index.to_numpy(), ours.to_numpy()])
    assert (gold.to_numpy() == table).all(), (
        "the ranked neighbour table differs from GeoLift MarketSelection's")


def test_pair_quantities_equal_the_r_reference():
    gold = pd.read_csv(GOLD / "best_matches_dtw1.csv", skipinitialspace=True)
    gold["BestControl"] = gold["BestControl"].str.strip()
    wide = _wide()
    pairs = port.pair_table(wide)
    where = {unit: k for k, unit in enumerate(wide.columns)}
    a = gold["location"].map(where).to_numpy()
    b = gold["BestControl"].map(where).to_numpy()
    assert len(gold) == 40 * 39
    assert (pairs.raw_distance[a, b] == gold["RAWDIST"].to_numpy()).all()
    np.testing.assert_allclose(pairs.relative_distance[a, b],
                               gold["RelativeDistance"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(pairs.correlation[a, b], gold["Correlation"],
                               rtol=0, atol=1e-13)


@pytest.mark.parametrize("tag,drop", [("all", ()), ("excl", ("honolulu",))])
def test_geox_correlation_ranking_equals_the_r_reference_at_weight_zero(tag, drop):
    from mlsynth.utils.geox_helpers.similarity import rank_markets_by_correlation
    gold = pd.read_csv(GOLD / f"best_controls_{tag}_0.csv", header=None)
    ours = rank_markets_by_correlation(_wide(drop))
    table = np.column_stack([ours.index.to_numpy(), ours.to_numpy()])
    assert (gold.to_numpy() == table).all()


# --- the kernel -------------------------------------------------------------

def test_kernel_smoke():
    out = port.banded_dtw(np.array([[1.0, 2.0], [2.0, 2.0], [3.0, 5.0], [4.0, 1.0]]))
    assert out.shape == (2, 2)
    assert np.isfinite(out).all()


@settings(max_examples=60, deadline=None)
@given(panels)
def test_kernel_equals_the_full_table_programme(Y):
    ours = port.banded_dtw(Y)
    for a in range(Y.shape[1]):
        for b in range(Y.shape[1]):
            assert ours[a, b] == _full_table_dtw(Y[:, a], Y[:, b])


@settings(max_examples=60, deadline=None)
@given(panels)
def test_kernel_is_symmetric_zero_on_the_diagonal_and_bounded(Y):
    ours = port.banded_dtw(Y)
    assert (ours == ours.T).all()
    assert (np.diag(ours) == 0).all()
    # the diagonal path is always inside the band and costs d(0,0) + 2 sum d(i,i)
    gap = np.abs(Y[:, :, None] - Y[:, None, :])
    diagonal_path = gap[0] + 2.0 * gap[1:].sum(axis=0)
    assert (ours <= diagonal_path * (1 + 1e-12) + 1e-300).all()


def test_kernel_on_a_single_period_is_the_one_cell():
    out = port.banded_dtw(np.array([[1.0, 4.0, -2.0]]))
    assert (out == np.abs(np.subtract.outer([1.0, 4.0, -2.0], [1.0, 4.0, -2.0]))).all()


def test_kernel_takes_the_warp_when_it_is_cheaper():
    # y is x delayed by one period: the band-1 path follows the shift.
    x = np.array([0.0, 10.0, 0.0, 0.0, 0.0])
    y = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
    out = port.banded_dtw(np.column_stack([x, y]))
    assert out[0, 1] == 0.0


# --- the ranking ------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(panels, st.floats(0.01, 1.0))
def test_every_row_ranks_every_other_market_once(Y, weight):
    wide = pd.DataFrame(Y, columns=[f"m{k}" for k in range(Y.shape[1])])
    try:
        ranked = port.rank_markets_by_dtw(wide, weight)
    except ValueError:
        return          # a constant or zero-total market: refused, tested below
    for anchor, row in ranked.iterrows():
        assert sorted(row.tolist() + [anchor]) == sorted(wide.columns)


def test_single_neighbour():
    wide = pd.DataFrame({"a": [1.0, 2.0, 4.0, 3.0, 5.0], "b": [2.0, 1.0, 3.0, 5.0, 4.0]})
    ranked = port.rank_markets_by_dtw(wide, 1.0)
    assert ranked.loc["a"].tolist() == ["b"] and ranked.loc["b"].tolist() == ["a"]


# --- failures ---------------------------------------------------------------

@pytest.mark.parametrize("weight", [0.0, -0.1, 1.5, float("nan")])
def test_weight_outside_the_branch_is_refused(weight):
    with pytest.raises(ValueError, match="dtw"):
        port.rank_markets_by_dtw(_wide(), weight)


def test_constant_market_is_refused():
    wide = _wide().copy()
    wide["austin"] = 7.0
    with pytest.raises(ValueError, match="austin"):
        port.rank_markets_by_dtw(wide, 1.0)


def test_zero_total_market_is_refused():
    wide = pd.DataFrame({"a": [1.0, -1.0, 2.0, -2.0, 0.0], "b": [1.0, 2.0, 3.0, 5.0, 4.0]})
    with pytest.raises(ValueError, match="'a'"):
        port.rank_markets_by_dtw(wide, 1.0)


def test_too_few_periods_is_refused():
    with pytest.raises(ValueError, match="more than 3 periods"):
        port.rank_markets_by_dtw(_wide().iloc[:3], 1.0)


def test_missing_values_are_refused():
    wide = _wide().copy()
    wide.iloc[4, 2] = np.nan
    with pytest.raises(ValueError, match="missing"):
        port.rank_markets_by_dtw(wide, 1.0)


def test_one_market_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        port.rank_markets_by_dtw(_wide()[["austin"]], 1.0)
