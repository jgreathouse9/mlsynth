"""PANGEO's effect step adjusted for time-varying covariates the treatment cannot move.

A design is fixed before the test, so it cannot balance weather nobody has forecast. Once the test has run the weather
is observed, and the campaign did not change it, so the part of the outcome it explains can be taken off before the
effect is estimated. The same holds for any covariate the treatment cannot move. A covariate the treatment can move
(price, store traffic, a competitor's response) must not be adjusted for: taking it off takes off part of the effect.

The slopes
----------

The slopes come from the regression ``outcome ~ covariates | market + period`` on the pre-period rows of the design's
markets, through :func:`mlsynth.utils.covariate_adjustment.twfe_covariate_beta`. That is the first step of the
two-step adjustment of Kranz (2022), whose reference implementation is ``skranz/xsynthdid``
(:mod:`mlsynth.utils.covariate_adjustment`), fitted here on the pre-period alone. No market is treated there, so
the slopes do not depend on which half of a pair the coin treated.

What is taken off
-----------------

Write :math:`x_{it}` for market i's covariates in period t, :math:`\\bar x_t` for their mean over the design's
markets that period, and :math:`\\hat\\beta` for the slopes. The adjusted outcome is

.. math::

   \\tilde y_{it} = y_{it} - \\big[(x_{it} - \\bar x_t) - m_i\\big]'\\hat\\beta ,
   \\qquad m_i = T_1^{-1}\\sum_{t \\le T_1} (x_{it} - \\bar x_t) .

Kranz's second step takes off the whole :math:`x_{it}'\\hat\\beta`. The two differ by
:math:`\\bar x_t'\\hat\\beta - m_i'\\hat\\beta`: a term every market shares in a period, and a constant of the market.

- In a difference of the two halves of a pair, post-period mean minus pre-period mean, both cancel. Every contrast of
  that kind (``randomization``, ``lift``, ``ratio``, ``trimmed``, ``time_based`` and the strata's) is the one the
  whole subtraction gives.
- The augmented DiD regresses the treated aggregate on the control aggregate with a free coefficient. What every
  market shares is the signal that coefficient is fitted on, so it stays in both aggregates.
- The market's constant keeps each market's pre-period mean where it was, so a baseline, and a percent of it, is on
  the outcome's own scale.

The regressor
-------------

With ``mean_regressor`` the all-market mean :math:`\\bar x_t` of each covariate is also a regressor of the augmented
DiD, at every level:

.. math::

   \\tilde y^{T}_t = \\delta_1 + \\delta_2\\,\\tilde y^{C}_t + \\gamma\\,t + \\bar x_t'\\theta + e_t .

It lets the treated aggregate respond to the shared part of a covariate differently from the control aggregate.
:math:`\\bar x_t'\\hat\\beta` is in the span of the regressors, so this fit is the one that takes the whole
:math:`x_{it}'\\hat\\beta` off and adds the same regressor: the two give the same estimate, test and interval. Li and
Van den Bulte (2022), Web Appendix C.6, equation (C.14), add the treated unit's own covariate to the regression
instead; the all-market mean is used here because it does not change with the coins. Each regressor costs one
pre-period degree of freedom.

Fixed before the coins
----------------------

The slopes read pre-period rows only, and :math:`\\bar x_t` is a mean over all the design's markets, the same
whichever half of each pair is treated. So the adjusted outcome and the regressors are fixed before the coins, and the
sign-flip test of :func:`.effects._adid_flip_inference` keeps its size with the adjusted outcome in the outcome's
place (Ritzwoller, Romano and Shaikh, arXiv 2406.09521v2, Theorem 2.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import MlsynthDataError
from ..covariate_adjustment import twfe_covariate_beta
from .setup import build_post_matrix

#: The all-market mean of a covariate is a regressor when the part of it that the constant, the trend and the regressors
#: kept before it do not reproduce is above this share of the covariate's own spread: the square root of the rounding
#: unit, below which fewer than half the digits of its coefficient are determined.
NO_SHARED_MOVEMENT = float(np.sqrt(np.finfo(float).eps))


@dataclass(frozen=True)
class CovariateAdjustment:
    """What the covariate adjustment fitted and took off (``PangeoEffects.covariate_adjustment``).

    Attributes
    ----------
    covariates : tuple of str
        The columns adjusted for, in the order given.
    beta : np.ndarray
        Their slopes, from ``outcome ~ covariates | market + period`` on the pre-period rows.
    n_rows, n_units, n_periods : int
        The rows the slopes were fitted on, and the markets and pre-periods they span.
    mean_regressors : tuple of str
        The covariates whose all-market mean is a regressor of the augmented DiD. Empty with the regressor off.
    dropped_regressors : tuple of str
        The covariates whose all-market mean was left out: the constant, the trend and the regressors before it
        reproduce it (:func:`kept_regressors`). The covariate is still taken off the outcome.
    post_outside_range : dict
        ``{covariate: share}``, the share of post-period market-periods whose value lies outside the range the
        covariate took on the rows the slopes were fitted on. Above zero, the adjustment extrapolates the slope.
    mean_adjustment : dict
        ``{"program" | arm: amount}``, what the adjustment took off the level's weighted difference of halves: the
        unadjusted ``randomization`` estimate minus the adjusted one.
    """

    covariates: Tuple[str, ...]
    beta: np.ndarray
    n_rows: int
    n_units: int
    n_periods: int
    mean_regressors: Tuple[str, ...] = ()
    dropped_regressors: Tuple[str, ...] = ()
    post_outside_range: Dict[str, float] = field(default_factory=dict)
    mean_adjustment: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AdjustedOutcome:
    """The adjusted outcome the effect step reads in the outcome's place.

    Attributes
    ----------
    Y_pre, Y_post : np.ndarray
        Adjusted pre- and post-period outcomes, ``(N, T_pre)`` and ``(N, T_post)``, rows in ``inputs.unit_names``
        order.
    regressors : np.ndarray or None
        ``(T_pre + T_post, q)``, the all-market means that enter the augmented DiD; None with none.
    report : CovariateAdjustment
    """

    Y_pre: np.ndarray
    Y_post: np.ndarray
    regressors: Optional[np.ndarray]
    report: CovariateAdjustment


def kept_regressors(Z_pre: np.ndarray, spread: np.ndarray, *, trend: bool) -> List[int]:
    """The columns of ``Z_pre`` that the constant, the trend and the columns kept before them do not reproduce.

    ``Z_pre`` is ``(T_pre, q)``, each covariate's all-market mean over the pre-period, and ``spread[j]`` covariate
    j's root mean square distance from its own mean over the pre-period's market-periods. Column j is kept when the
    root mean square of its residual, after projecting on the constant, the trend (with ``trend``) and the columns
    kept so far, is above ``NO_SHARED_MOVEMENT * spread[j]``. A covariate handed over as its distance from the
    all-market mean has a mean of zero and is left out, as is one whose mean is a straight line beside a trend.

    Every column is centred first, which projects the constant out, and the residual is formed from the centred
    columns (CLAUDE.md invariant 9). A mean's centred norm is at most ``spread[j] * sqrt(T_pre)``, the variance of
    means being at most the variance, so the residual's rounding error is of the order of the rounding unit times
    the size the rule compares it with, against a threshold of its square root.
    """
    n = Z_pre.shape[0]
    t = np.arange(n, dtype=float)
    basis = [t - t.mean()] if trend else []
    kept: List[int] = []
    for j in range(Z_pre.shape[1]):
        z = Z_pre[:, j] - Z_pre[:, j].mean()
        Q = np.linalg.qr(np.column_stack(basis))[0] if basis else np.zeros((n, 0))
        if float(np.linalg.norm(z - Q @ (Q.T @ z))) > NO_SHARED_MOVEMENT * float(spread[j]) * np.sqrt(n):
            kept.append(j)
            basis.append(z)
    return kept


def _covariate_cube(frame: pd.DataFrame, inputs: Any, covariates: Sequence[str], unitid: str, time: str,
                    labels: Optional[np.ndarray], which: str) -> np.ndarray:
    """``(N, T, q)``: each covariate read as the outcome is, rows in ``inputs.unit_names`` order."""
    missing = [c for c in covariates if c not in frame.columns]
    if missing:
        raise MlsynthDataError(f"adjust_covariates column(s) {missing} not in the {which} rows; available: "
                               f"{list(frame.columns)}")
    text = [c for c in covariates if not pd.api.types.is_numeric_dtype(frame[c])]
    if text:
        raise MlsynthDataError(f"adjust_covariates column(s) {text} are not numeric. Build the feature columns "
                               "(degree days, a rain-day count, an indicator) before the fit.")
    layers = []
    for c in covariates:
        X, got = build_post_matrix(frame, inputs, c, unitid, time)
        if labels is not None and (len(got) != len(labels) or np.any(got != labels)):
            raise MlsynthDataError(f"adjust_covariates column {c!r} does not cover the outcome's {which} periods.")
        layers.append(X)
    return np.stack(layers, axis=2)


def adjust_for_covariates(pre_df: pd.DataFrame, post_df: pd.DataFrame, inputs: Any, Y_post: np.ndarray,
                          covariates: Sequence[str], *, outcome: str, unitid: str, time: str,
                          mean_regressor: bool = True, trend: bool = False) -> AdjustedOutcome:
    """Take the covariates' effect off the outcome, pre- and post-period (see the module docstring).

    Parameters
    ----------
    pre_df, post_df : pandas.DataFrame
        The pre- and post-period rows of the long panel.
    inputs : PangeoInputs
        The design's inputs: the market order and the pre-period outcome matrix.
    Y_post : np.ndarray
        Post-period outcomes ``(N, T_post)``, rows in ``inputs.unit_names`` order.
    covariates : sequence of str
        Numeric time-varying columns the treatment cannot move.
    outcome, unitid, time : str
        Column names.
    mean_regressor : bool
        Whether each covariate's all-market mean becomes a regressor of the augmented DiD.
    trend : bool
        Whether the augmented DiD carries a trend, which decides the regressors kept (:func:`kept_regressors`).

    Raises
    ------
    MlsynthDataError
        A column is absent or not numeric, a market-period has no row or a non-finite value, or ``Y_post`` is not the
        post-period rows' shape.
    MlsynthEstimationError
        A covariate has no slope to fit: the market and period effects explain it entirely, or they and the
        covariates before it do (:func:`mlsynth.utils.covariate_adjustment.twfe_covariate_beta`).
    """
    covariates = list(covariates)
    units = list(inputs.unit_names)
    X_pre = _covariate_cube(pre_df, inputs, covariates, unitid, time, np.asarray(inputs.time_labels), "pre-period")
    X_post = _covariate_cube(post_df, inputs, covariates, unitid, time, None, "post-period")
    Y_post = np.asarray(Y_post, dtype=float)
    if Y_post.shape != X_post.shape[:2]:
        raise MlsynthDataError(f"the post-period outcome has shape {Y_post.shape} and the covariates' post-period "
                               f"rows {X_post.shape[:2]}.")
    n_pre = X_pre.shape[1]

    beta = twfe_covariate_beta(pre_df, outcome, covariates, unitid, time)   # the design's markets are pre_df's

    shared_pre, shared_post = X_pre.mean(axis=0), X_post.mean(axis=0)            # (T, q): the all-market means
    D_pre, D_post = X_pre - shared_pre, X_post - shared_post
    level = D_pre.mean(axis=1, keepdims=True)                                    # (N, 1, q): each market's own
    Y_pre_adj = np.asarray(inputs.Y, dtype=float) - (D_pre - level) @ beta
    Y_post_adj = Y_post - (D_post - level) @ beta

    regressors, kept = None, []
    if mean_regressor:
        spread = np.sqrt(np.mean((X_pre - X_pre.mean(axis=(0, 1))) ** 2, axis=(0, 1)))
        kept = kept_regressors(shared_pre, spread, trend=trend)
        if kept:
            regressors = np.vstack([shared_pre, shared_post])[:, kept]

    lo, hi = X_pre.min(axis=(0, 1)), X_pre.max(axis=(0, 1))
    outside = np.mean((X_post < lo) | (X_post > hi), axis=(0, 1))
    report = CovariateAdjustment(
        covariates=tuple(covariates), beta=np.asarray(beta, dtype=float), n_rows=int(len(pre_df)),
        n_units=len(units), n_periods=int(n_pre),
        mean_regressors=tuple(covariates[j] for j in kept),
        dropped_regressors=tuple(c for j, c in enumerate(covariates) if mean_regressor and j not in kept),
        post_outside_range={c: float(outside[j]) for j, c in enumerate(covariates)},
    )
    return AdjustedOutcome(Y_pre=Y_pre_adj, Y_post=Y_post_adj, regressors=regressors, report=report)
