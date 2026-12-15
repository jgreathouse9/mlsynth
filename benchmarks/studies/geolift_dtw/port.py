"""GeoLift's ``dtw > 0`` market ranking, in numpy.

``GeoLiftMarketSelection(dtw = w)`` with ``w > 0`` ranks each market's
neighbours through ``MarketMatching::best_matches(warping_limit = 1,
dtw_emphasis = w)``. For an anchor market ``a`` and every other market ``b``:

1. the dynamic time warping distance between the two outcome paths, under the
   ``symmetric2`` step pattern, an absolute local cost, and a Sakoe-Chiba band
   of half-width 1 (period ``i`` of ``a`` may align with periods ``i - 1``,
   ``i`` or ``i + 1`` of ``b``);
2. that distance divided by the anchor's absolute total, ``|sum_t Y_at|``;
3. the Pearson correlation of the two paths;
4. the rank of (2) ascending and the rank of (3) descending among the anchor's
   neighbours, ties averaged, blended as ``w * rank_distance + (1 - w) *
   rank_correlation``; neighbours are ordered by the blend, ties keeping the
   markets' sorted order.

The functions here are written from that description. The distance is computed
for all ordered pairs at once: with a band of half-width 1 only three diagonals
of the alignment table are live, so the table is carried as three ``N x N``
slices that advance one period per step, ``O(T N^2)`` time and ``O(N^2)``
memory. Each cell is the same sum the full table forms, in the same order, so
the two agree to the last bit (``test_port.py`` checks this).

Scope. The reference skips a pair when either market is constant, and at
``dtw = 1`` a constant market leaves its table altogether: no row of its own and
no cell in any other row (README, "Where a library version has to decide"). Its
code also sets the distance aside when the anchor totals zero. This port raises
on both; what a library version does with such a market is a design decision
outside the study.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

#: Half-width of the Sakoe-Chiba band GeoLift passes (``warping_limit = 1``).
BAND = 1


@dataclass(frozen=True)
class PairTable:
    """Per-pair quantities, indexed ``[anchor, neighbour]`` by column position."""

    raw_distance: np.ndarray
    relative_distance: np.ndarray
    correlation: np.ndarray


def banded_dtw(Y: np.ndarray) -> np.ndarray:
    """DTW distance between every pair of columns of ``Y``, band half-width 1.

    The ``symmetric2`` recurrence over the cells with ``|i - j| <= 1``:

        D[0, 0] = d(0, 0)
        D[i, j] = min(D[i-1, j-1] + 2 d(i, j), D[i-1, j] + d(i, j),
                      D[i, j-1] + d(i, j))

    with ``d(i, j) = |Y[i, a] - Y[j, b]|``, returned as ``D[T-1, T-1]`` (the
    unnormalised distance).

    Parameters
    ----------
    Y : np.ndarray
        Outcomes, shape ``(T, N)``: rows are periods, columns are markets.

    Returns
    -------
    np.ndarray
        Shape ``(N, N)``; entry ``[a, b]`` is the distance from market ``a`` to
        market ``b``. Symmetric, zero on the diagonal.
    """
    Y = np.asarray(Y, dtype=float)
    T, N = Y.shape
    unreachable = np.full((N, N), np.inf)

    def cost(i: int, j: int) -> np.ndarray:
        return np.abs(Y[i][:, None] - Y[j][None, :])

    # Row i of the table holds three live cells: below = D[i, i-1],
    # on = D[i, i], above = D[i, i+1].
    below = unreachable
    on = cost(0, 0)
    above = on + cost(0, 1) if T > 1 else unreachable
    for i in range(1, T):
        d_below, d_on = cost(i, i - 1), cost(i, i)
        new_below = np.minimum(below + 2.0 * d_below, on + d_below)
        new_on = np.minimum(np.minimum(on + 2.0 * d_on, above + d_on),
                            new_below + d_on)
        if i + 1 < T:
            d_above = cost(i, i + 1)
            new_above = np.minimum(above + 2.0 * d_above, new_on + d_above)
        else:
            new_above = unreachable
        below, on, above = new_below, new_on, new_above
    return on


def _validated(Ywide: pd.DataFrame) -> np.ndarray:
    Y = Ywide.to_numpy(dtype=float)
    T, N = Y.shape
    if N < 2:
        raise ValueError(f"need at least 2 markets to rank; got {N}.")
    if T <= 2 * BAND + 1:
        raise ValueError(
            f"a band of half-width {BAND} needs more than {2 * BAND + 1} "
            f"periods; got {T}.")
    if not np.isfinite(Y).all():
        raise ValueError("the panel has missing or non-finite outcomes.")
    constant = [str(u) for u, flat in zip(Ywide.columns, np.ptp(Y, axis=0) == 0)
                if flat]
    if constant:
        raise ValueError(f"constant markets have no correlation: {constant!r}.")
    empty = [str(u) for u, zero in zip(Ywide.columns, Y.sum(axis=0) == 0) if zero]
    if empty:
        raise ValueError(
            f"markets totalling zero have no relative distance: {empty!r}.")
    return Y


def pair_table(Ywide: pd.DataFrame) -> PairTable:
    """Raw distance, relative distance and correlation for every ordered pair."""
    Y = _validated(Ywide)
    raw = banded_dtw(Y)
    return PairTable(
        raw_distance=raw,
        relative_distance=raw / np.abs(Y.sum(axis=0))[:, None],
        correlation=np.corrcoef(Y, rowvar=False),
    )


def rank_markets_by_dtw(Ywide: pd.DataFrame, dtw: float) -> pd.DataFrame:
    """Rank, for each market, the others by the blended DTW / correlation rank.

    Parameters
    ----------
    Ywide : pd.DataFrame
        Wide outcomes, ``(n_periods, n_units)``, columns in the order ties are
        to be broken in (GeoLift sorts the market names).
    dtw : float
        The weight on the distance rank, in ``(0, 1]``. Zero is GeoLift's
        correlation branch, which is
        :func:`mlsynth.utils.geox_helpers.similarity.rank_markets_by_correlation`.

    Returns
    -------
    pd.DataFrame
        Shape ``(n_units, n_units - 1)``, the layout of
        ``rank_markets_by_correlation``: index is the anchor, columns are ranks
        ``1 .. n_units - 1``, cells are neighbour labels.

    Raises
    ------
    ValueError
        If ``dtw`` is outside ``(0, 1]``, or the panel has fewer than two
        markets, three or fewer periods, missing values, a constant market or
        a market totalling zero.
    """
    if not 0.0 < dtw <= 1.0:            # False for NaN too
        raise ValueError(f"dtw must be in (0, 1] for the DTW branch; got {dtw!r}.")
    pairs = pair_table(Ywide)
    units = Ywide.columns.to_numpy()
    N = len(units)

    others = ~np.eye(N, dtype=bool)

    def neighbours(square: np.ndarray) -> np.ndarray:
        return square[others].reshape(N, N - 1)

    distance_rank = rankdata(neighbours(pairs.relative_distance), axis=1)
    correlation_rank = rankdata(-neighbours(pairs.correlation), axis=1)
    blend = dtw * distance_rank + (1 - dtw) * correlation_rank
    order = np.argsort(blend, axis=1, kind="stable")
    position = neighbours(np.broadcast_to(np.arange(N), (N, N)))
    ranked = units[np.take_along_axis(position, order, axis=1)]
    return pd.DataFrame(
        ranked,
        index=pd.Index(units, name=Ywide.columns.name),
        columns=pd.Index(range(1, N), name="rank"),
    )
