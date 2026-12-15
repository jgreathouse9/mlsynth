"""Correlation-based market similarity for geo-experiment market selection.

These are the first, purely treatment-agnostic leaves of the market-selection
port: they take the wide ``time x unit`` outcome matrix (as produced by
:func:`mlsynth.utils.datautils.geoex_dataprep`) and answer "which units look
like which". Everything stays label-carrying — units flow through as the
``Ywide`` column :class:`pandas.Index`, not positional bookkeeping.

``correlation_matrix`` is the single seam for the similarity metric; swapping
in a residualized / mean-based metric later leaves :func:`rank_markets_by_correlation`
and every downstream consumer untouched.

Two rankings are offered. :func:`rank_markets_by_correlation` is GeoLift's
default (``dtw = 0``). :func:`rank_markets_by_dtw` is its ``dtw > 0`` branch,
the blend of a dynamic time warping distance rank and the correlation rank that
GeoLift takes from ``MarketMatching::best_matches``. :func:`rank_markets`
chooses between them from the weight.
"""

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError

from .dtw import banded_dtw_distances


def correlation_matrix(Ywide: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Pearson correlation between units (the columns of ``Ywide``).

    Faithful to GeoLift's ``MarketCorrelations``: raw Pearson on the level
    series, no detrending or scaling. This is deliberately the GeoLift baseline
    so the port has a direct validation target; it is also the one place to
    substitute a better-behaved similarity metric.

    Parameters
    ----------
    Ywide : pd.DataFrame
        Wide outcome matrix, shape ``(n_periods, n_units)`` — rows are time,
        columns are units.

    Returns
    -------
    pd.DataFrame
        An ``(n_units, n_units)`` correlation matrix indexed by the unit
        :class:`~pandas.Index` on both axes. Constant (zero-variance) units
        yield ``NaN`` correlations.
    """
    return Ywide.corr()


def rank_markets_by_correlation(Ywide: pd.DataFrame) -> pd.DataFrame:
    """Rank, for each unit, the other units from most to least correlated.

    The label-carrying analogue of GeoLift's ranked-neighbor matrix. Each
    anchor unit (a row) gets the *other* units ordered by descending Pearson
    correlation; the anchor itself is excluded (its self-correlation is a
    trivial ``1``). Units whose correlation is undefined — a constant series
    gives ``NaN`` — sort to the bottom instead of raising.

    Parameters
    ----------
    Ywide : pd.DataFrame
        Wide outcome matrix, shape ``(n_periods, n_units)``.

    Returns
    -------
    pd.DataFrame
        Shape ``(n_units, n_units - 1)``. The index is the anchor unit
        :class:`~pandas.Index`; columns are integer ranks ``1 .. n_units - 1``
        (``rank``); each cell holds the unit id at that similarity rank for the
        anchor.

    Raises
    ------
    MlsynthDataError
        If fewer than two units are present (nothing to rank against).
    """
    units = Ywide.columns
    if len(units) < 2:
        raise MlsynthDataError(
            "Need at least 2 units to rank markets by correlation; "
            f"got {len(units)}."
        )

    correlations = correlation_matrix(Ywide)

    # Vectorized ranking: a single argsort over the whole correlation matrix
    # instead of one pandas sort per anchor. Set the diagonal to +inf so each
    # anchor's self-correlation sorts to the front (then dropped by index, which
    # is robust even when a constant anchor's self-correlation is NaN); map any
    # remaining NaN (constant series) to -inf so it sorts last. ``argsort(-C,
    # kind="stable")`` gives descending order with ties keeping the original
    # column order -- identical to the per-anchor ``sort_values(ascending=False,
    # kind="stable")`` it replaces.
    C = correlations.to_numpy().astype(float, copy=True)
    np.fill_diagonal(C, np.inf)
    C = np.where(np.isnan(C), -np.inf, C)
    order = np.argsort(-C, kind="stable")                  # (n_units, n_units)

    n = C.shape[0]
    keep = order != np.arange(n)[:, None]                  # drop each row's own anchor
    neighbours = order[keep].reshape(n, n - 1)
    ranked = units.to_numpy()[neighbours]                  # indices -> unit labels

    return pd.DataFrame(
        ranked,
        index=pd.Index(units, name=units.name),
        columns=pd.Index(range(1, len(units)), name="rank"),
    )


def _blend_order(distance: np.ndarray, correlation: np.ndarray,
                 dtw: float) -> np.ndarray:
    """Column order of each row under the blended rank, ties in column order.

    ``distance`` and ``correlation`` are ``(anchors, neighbours)``. Each is
    ranked within its row with ties averaged, distance ascending and
    correlation descending, and the two ranks are blended as
    ``dtw * rank_distance + (1 - dtw) * rank_correlation``. An undefined
    correlation (a constant market) ranks last on that component.
    """
    distance_rank = rankdata(distance, axis=1)
    closeness = np.where(np.isnan(correlation), -np.inf, correlation)
    correlation_rank = rankdata(-closeness, axis=1)
    blend = dtw * distance_rank + (1 - dtw) * correlation_rank
    return np.argsort(blend, axis=1, kind="stable")


def rank_markets_by_dtw(Ywide: pd.DataFrame, dtw: float, *,
                        eligible: Optional[Iterable] = None) -> pd.DataFrame:
    """Rank each market's neighbours by a blend of DTW distance and correlation.

    GeoLift's ``dtw > 0`` branch. For an anchor market :math:`a` and a
    neighbour :math:`b`, let :math:`D_{ab}` be the dynamic time warping distance
    between their outcome paths under a Sakoe-Chiba band of half-width 1
    (:func:`~mlsynth.utils.geox_helpers.dtw.banded_dtw_distances`) and
    :math:`\\rho_{ab}` their Pearson correlation. Among the anchor's neighbours,
    :math:`r^D_{ab}` is the rank of :math:`D_{ab}` ascending and
    :math:`r^\\rho_{ab}` the rank of :math:`\\rho_{ab}` descending, ties
    averaged. Neighbours are ordered by

    .. math:: \\omega\\, r^D_{ab} + (1 - \\omega)\\, r^\\rho_{ab},

    with :math:`\\omega` the weight ``dtw`` and ties left in column order.

    Two departures from the reference:

    * The reference ranks :math:`D_{ab} / |\\sum_t y_{at}|`. The divisor is one
      positive number per anchor, so dividing cannot reverse the order of two
      of that anchor's neighbours; in floating point it can only merge two
      distances that differ in their last bits. It is undefined for an anchor
      whose outcomes total zero. The distance is ranked undivided, and the
      tables equal the reference's on its own example panel
      (``tests/test_geox_dtw.py``).
    * The reference drops a constant market from its table. Here the market's
      distance is measured like any other and its undefined correlation ranks
      last, which is what :func:`rank_markets_by_correlation` does.

    Parameters
    ----------
    Ywide : pd.DataFrame
        Wide outcome matrix, shape ``(n_periods, n_units)``. Ties are broken in
        its column order.
    dtw : float
        Weight on the distance rank, in ``(0, 1]``. At 1 the correlation plays
        no part.
    eligible : iterable, optional
        Markets the ranks are formed among; all of them when omitted. A blend
        of two ranks moves when a market leaves the field, so a market barred
        from treatment has to leave before the ranks are taken, which is what
        GeoLift does with ``exclude_markets``. Every anchor ranks the eligible
        markets first, and the others follow in column order so the table
        keeps the shape of :func:`rank_markets_by_correlation`.

    Returns
    -------
    pd.DataFrame
        Shape ``(n_units, n_units - 1)``: the index is the anchor, the columns
        are ranks ``1 .. n_units - 1``, each cell a neighbour's label.

    Raises
    ------
    MlsynthConfigError
        If ``dtw`` is outside ``(0, 1]`` or ``eligible`` names a market the
        panel does not have.
    MlsynthDataError
        If fewer than two markets are present or an outcome is not finite.
    """
    if not 0.0 < dtw <= 1.0:            # False for NaN too
        raise MlsynthConfigError(
            f"dtw must be in (0, 1] to rank by DTW distance; got {dtw!r}.")
    units = Ywide.columns
    n_units = len(units)
    if n_units < 2:
        raise MlsynthDataError(
            "Need at least 2 units to rank markets by DTW distance; "
            f"got {n_units}.")
    Y = Ywide.to_numpy(dtype=float)
    if not np.isfinite(Y).all():
        raise MlsynthDataError(
            "the DTW ranking needs finite outcomes in every market and period.")

    in_pool = np.ones(n_units, dtype=bool)
    if eligible is not None:
        wanted = list(eligible)
        unknown = [u for u in wanted if u not in units]
        if unknown:
            raise MlsynthConfigError(
                "eligible names markets not in the panel: "
                f"{sorted(map(str, unknown))}.")
        in_pool = np.asarray(units.isin(wanted))
    pool = np.flatnonzero(in_pool)
    outside = np.flatnonzero(~in_pool)

    distance = banded_dtw_distances(Y)
    correlation = correlation_matrix(Ywide).to_numpy(dtype=float)

    ranked = np.empty((n_units, n_units - 1), dtype=np.intp)
    # Anchors in the pool rank the pool's other members, then the outsiders.
    if pool.size:
        others = ~np.eye(pool.size, dtype=bool)
        neighbours = np.broadcast_to(pool, (pool.size, pool.size))[others].reshape(
            pool.size, pool.size - 1)
        block = np.ix_(pool, pool)
        order = _blend_order(
            distance[block][others].reshape(pool.size, pool.size - 1),
            correlation[block][others].reshape(pool.size, pool.size - 1), dtw)
        ranked[pool, :pool.size - 1] = np.take_along_axis(neighbours, order, axis=1)
        ranked[pool, pool.size - 1:] = outside
    # An anchor outside the pool ranks the whole pool, then the other outsiders.
    if outside.size:
        block = np.ix_(outside, pool)
        order = _blend_order(distance[block], correlation[block], dtw)
        ranked[outside, :pool.size] = pool[order]
        rest = ~np.eye(outside.size, dtype=bool)
        ranked[outside, pool.size:] = np.broadcast_to(
            outside, (outside.size, outside.size))[rest].reshape(
                outside.size, outside.size - 1)

    return pd.DataFrame(
        units.to_numpy()[ranked],
        index=pd.Index(units, name=units.name),
        columns=pd.Index(range(1, n_units), name="rank"),
    )


def rank_markets(Ywide: pd.DataFrame, *, dtw: float = 0.0,
                 eligible: Optional[Iterable] = None) -> pd.DataFrame:
    """Rank each market's neighbours, by correlation or by the DTW blend.

    ``dtw = 0`` is :func:`rank_markets_by_correlation`; ``dtw`` in ``(0, 1]`` is
    :func:`rank_markets_by_dtw` at that weight. ``eligible`` matters to the
    blend alone: an order by correlation is the same before and after a market
    leaves, so the correlation ranking takes the whole panel and nomination
    filters it.

    Raises
    ------
    MlsynthConfigError
        If ``dtw`` is outside ``[0, 1]``.
    """
    if not 0.0 <= dtw <= 1.0:           # False for NaN too
        raise MlsynthConfigError(f"dtw must be in [0, 1]; got {dtw!r}.")
    if dtw == 0.0:
        return rank_markets_by_correlation(Ywide)
    return rank_markets_by_dtw(Ywide, dtw, eligible=eligible)
