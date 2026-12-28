"""Pre-treatment parallelism scoring for PANGEO supergeo pairs.

The design objective replaces Supergeo's scalar sum-matching with a
**difference-in-differences parallelism** score on the full pre-period
*vector*. For a supergeo pair split into halves ``A`` and ``B`` with mean
trajectories :math:`\\bar Y_A, \\bar Y_B`, define the DiD level shift
:math:`\\delta = \\overline{(\\bar Y_A - \\bar Y_B)}` and score the pair by
the variance of the *level-removed* pre-period gap

.. math::

   \\text{score}(A, B) = \\sum_{t} \\big[(\\bar Y_{A,t} - \\bar Y_{B,t}) - \\delta\\big]^2 .

This is exactly the pre-period residual sum of squares of a DiD fit (cf.
:func:`mlsynth.utils.fdid_helpers.estimation.did_from_mean`): minimising it makes
the two halves run parallel, so the within-pair DiD comparison is clean
regardless of their *levels* (the level is absorbed by :math:`\\delta`).

The scale-free form of the score is :math:`1 - R^2`, the score over the average movement of the halves,

.. math::

   R^2(A, B) = 1 - \\frac{\\text{score}(A, B)}{\\tfrac12 \\big(M(A) + M(B)\\big)}, \\qquad
   M(A) = \\sum_t (\\bar Y_{A,t} - \\overline{\\bar Y_A})^2 .

Both the ``r2`` objective (:func:`split_cost`) and the reported ``parallelism_r2`` are this number. It is the same
whichever half is treated and whichever market is listed first. Dividing by one half's movement, as Forward DiD's
:math:`R^2` divides by the treated unit's (:func:`mlsynth.utils.fdid_helpers.estimation.did_from_mean`), has no such
symmetry, and a design's treated halves are drawn by a coin. The value is 1 for parallel halves, -1 when one half
does not move at all or when two halves with equal movements are uncorrelated, and at least -3 (halves that mirror
each other), since the score is at most :math:`2(M(A) + M(B))`.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np

_EPS = 1e-12


def _wavg(matrix: np.ndarray, idx, weights: Optional[np.ndarray]) -> np.ndarray:
    """Weighted column-mean of ``matrix[idx]`` (plain mean if ``weights`` is
    None). The supergeo aggregate -- weighting by e.g. population makes the
    design and the downstream ATT population-weighted and consistent.
    """
    if weights is None:
        return matrix[idx].mean(axis=0)
    return np.average(matrix[idx], axis=0, weights=weights[idx])


def gap_variance(mean_a: np.ndarray, mean_b: np.ndarray) -> float:
    """Variance of the level-removed gap between two trajectories (the DiD
    pre-period residual sum of squares).
    """
    gap = mean_a - mean_b
    resid = gap - gap.mean()
    return float(resid @ resid)


def movement(*means: np.ndarray) -> float:
    """The average, over the mean paths given, of a path's movement: its sum of squares about its own mean."""
    centred = [m - m.mean() for m in means]
    return sum(float(c @ c) for c in centred) / len(centred)


def relative_gap(gap_var: float, *means: np.ndarray) -> float:
    """``1 - R^2`` of a group with gap variance ``gap_var`` whose supergeos have the mean paths ``means``: the gap
    variance over their average movement. NaN where they do not move (an average of at most 1e-12)."""
    moved = movement(*means)
    return gap_var / moved if moved > _EPS else np.nan


def parallelism_r2(mean_a: np.ndarray, mean_b: np.ndarray) -> float:
    """R^2 of the DiD parallel-trends fit (1 = perfectly parallel), relative to the average movement of the two
    halves, so it is the same whichever half comes first (module docstring). NaN where neither half moves."""
    return 1.0 - relative_gap(gap_variance(mean_a, mean_b), mean_a, mean_b)


def cost_name(objective: str) -> str:
    """The search's own label for ``PANGEOConfig.objective``. The two differ for the default alone: a user asks for
    ``"trajectory"``, naming what is matched, and the search calls its cost ``"ss_res"``, the residual sum of squares
    :func:`split_cost` returns. ``"ss_res"``, the option's earlier name, and every other one come back as they are."""
    return "ss_res" if objective == "trajectory" else objective


def option_name(objective: str) -> str:
    """The name a config stores and a result reports for an objective given by either of its names: the reverse of
    :func:`cost_name`."""
    return "trajectory" if objective == "ss_res" else objective


def split_cost(
    mean_a: np.ndarray,
    mean_b: np.ndarray,
    objective: str = "ss_res",
    weights: Optional[np.ndarray] = None,
) -> float:
    """Per-pair cost minimised by the MIP (lower = more parallel).

    All three objectives are precomputed scalars, so the outer selection
    problem stays a linear MILP.

    * ``"ss_res"`` (the option ``"trajectory"``, :func:`cost_name`) -- the DiD residual sum of squares
      :math:`\\sum_t (g_t - \\bar g)^2` (scale-dependent; big-amplitude
      pairs weigh more).
    * ``"r2"`` -- ``1 - R^2``, the residual sum of squares over the average
      movement of the two halves (scale-free; every pair counts equally).
      Where neither half moves it is the residual sum of squares.
    * ``"weighted"`` -- weighted residual SS
      :math:`\\sum_t w_t (g_t - \\bar g_w)^2` with the level removed at the
      *weighted* mean :math:`\\bar g_w = \\sum_t w_t g_t / \\sum_t w_t`
      (e.g. recency weighting, so recent parallelism matters more).
    """
    gap = mean_a - mean_b
    if objective == "weighted":
        if weights is None:
            raise ValueError("objective='weighted' requires weights.")
        wsum = float(weights.sum())
        delta = float((weights * gap).sum()) / max(wsum, _EPS)
        resid = gap - delta
        return float((weights * resid ** 2).sum())
    resid = gap - gap.mean()
    ss_res = float(resid @ resid)
    if objective == "r2":
        share = relative_gap(ss_res, mean_a, mean_b)     # = 1 - R^2 (lower is better)
        return ss_res if np.isnan(share) else share
    return ss_res                        # "ss_res"


def supergeo_total(Ypre: np.ndarray, side_a, side_b) -> float:
    """The split cost of Chen, Doudchenko, Jiang, Stein and Ying, "Supergeo
    design: generalized matching for geographic experiments"
    (arXiv:2301.12044, eq. 3): the squared difference between the halves'
    totals over the window ``Ypre`` covers,

    .. math::

       \\Big(\\sum_{i \\in A} \\sum_t Y_{it} - \\sum_{i \\in B} \\sum_t Y_{it}\\Big)^2 .

    Sums over markets, not means (the paper's variance under a fixed budget
    is a sum over supergeos of this squared difference), and no level shift:
    the level is what the objective balances. Unit weights do not enter.
    """
    d = float(Ypre[side_a].sum()) - float(Ypre[side_b].sum())
    return d * d


def covariate_imbalance(
    cov_a: np.ndarray, cov_b: np.ndarray, scales: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Weighted standardized SMD^2 between two supergeos' covariate means.

    For supergeo means :math:`\\bar c_A, \\bar c_B` (averaged over each
    half's units) and per-covariate scales :math:`s_m`,

    .. math::

       \\sum_m w_m \\Big(\\frac{\\bar c_{A,m} - \\bar c_{B,m}}{s_m}\\Big)^2 .

    A precomputed scalar, so adding it to the trajectory cost keeps the
    outer set-partitioning problem a linear MILP.
    """
    smd = (cov_a - cov_b) / scales
    if weights is None:
        return float(smd @ smd)
    return float((weights * smd ** 2).sum())


def score_split(
    Ypre: np.ndarray, side_a, side_b, objective: str = "ss_res",
    weights: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None,
    cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None,
) -> float:
    """The cost of one split of a group into halves ``side_a`` and ``side_b`` (rows of ``Ypre``): the ``objective``
    (:func:`split_cost`, or :func:`supergeo_total`) plus the covariate imbalance when ``cov`` is given. The arguments
    are :func:`best_split`'s, which takes the least of this over a group's splits."""
    if objective == "supergeo_total":
        s = supergeo_total(Ypre, side_a, side_b)
    else:
        s = split_cost(_wavg(Ypre, side_a, unit_weights), _wavg(Ypre, side_b, unit_weights),
                       objective=objective, weights=weights)
    if cov is not None:
        s += covariate_imbalance(_wavg(cov, side_a, unit_weights), _wavg(cov, side_b, unit_weights),
                                 cov_scales, cov_weights)
    return s


def best_split(
    members: np.ndarray, Ypre: np.ndarray, max_size: int,
    objective: str = "ss_res", weights: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None,
    cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None,
) -> Tuple[float, List[int], List[int]]:
    """Best treatment/control split of a candidate supergeo pair.

    Parameters
    ----------
    members : np.ndarray
        Row indices (into ``Ypre``) of the units in this candidate pair.
    Ypre : np.ndarray
        Pre-period outcomes, shape ``(n_units, T0)``.
    max_size : int
        Maximum size of either supergeo (Q).
    objective : {"ss_res", "r2", "weighted"}
        Per-pair cost to minimise (see :func:`split_cost`).
    weights : np.ndarray, optional
        Length-``T0`` weights for ``objective="weighted"``.
    cov : np.ndarray, optional
        Baseline covariate matrix, shape ``(n_units, M)`` aligned with the
        rows of ``Ypre``. When given, a standardized SMD^2 imbalance term is
        added to each split's trajectory cost (see :func:`covariate_imbalance`).
    cov_scales : np.ndarray, optional
        Length-``M`` standardization scales for the covariates.
    cov_weights : np.ndarray, optional
        Length-``M`` per-covariate penalty weights (default 1 each).
    unit_weights : np.ndarray, optional
        Length-``n_units`` per-unit aggregation weights (e.g. population);
        the supergeo mean trajectory is the weighted average of its members.

    Returns
    -------
    score : float
        Minimum cost over admissible splits (``inf`` if none).
    side_a, side_b : list of int
        The treatment / control halves (unit indices) achieving it.
    """
    m = len(members)
    best = (np.inf, [], [])
    # Enumerate splits where side A has 1..min(max_size, m-1) members and
    # side B = remainder also respects max_size. Use combinations of A; the
    # complementary B is determined. Avoid double-counting by fixing the
    # first member to side A.
    first = members[0]
    rest = members[1:]
    for size_a in range(1, min(max_size, m - 1) + 1):
        size_b = m - size_a
        if size_b > max_size or size_b < 1:
            continue
        for combo in combinations(rest, size_a - 1):
            side_a = [first] + list(combo)
            set_a = set(side_a)
            side_b = [u for u in members if u not in set_a]
            s = score_split(Ypre, side_a, side_b, objective=objective, weights=weights, cov=cov,
                            cov_scales=cov_scales, cov_weights=cov_weights, unit_weights=unit_weights)
            if s < best[0]:
                best = (s, side_a, side_b)
    return best


def enumerate_candidate_pairs(
    unit_indices: np.ndarray, Ypre: np.ndarray, max_size: int,
    objective: str = "ss_res", weights: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None,
    cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None,
) -> List[dict]:
    """All admissible supergeo pairs over ``unit_indices`` with their scores.

    A candidate pair is any subset of size ``2 .. 2*max_size`` that can be
    split into two halves each of size ``<= max_size``. Returns a list of
    ``{"members", "score", "side_a", "side_b"}`` dicts -- the inputs to the
    set-partitioning MIP. ``score`` is the chosen ``objective`` (plus the
    optional standardized covariate-imbalance penalty when ``cov`` is given).
    """
    n = len(unit_indices)
    pairs: List[dict] = []
    upper = min(2 * max_size, n)
    for size in range(2, upper + 1):
        for combo in combinations(range(n), size):
            members = np.array([unit_indices[c] for c in combo])
            score, side_a, side_b = best_split(
                members, Ypre, max_size, objective=objective, weights=weights,
                cov=cov, cov_scales=cov_scales, cov_weights=cov_weights,
                unit_weights=unit_weights)
            if np.isfinite(score):
                pairs.append({
                    "members": members,
                    "score": score,
                    "side_a": np.array(side_a, dtype=int),
                    "side_b": np.array(side_b, dtype=int),
                })
    return pairs
