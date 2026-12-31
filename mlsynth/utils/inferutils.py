"""General-purpose inference utilities for synthetic-control estimators.

These tools operate on a treated outcome series and a donor matrix and are
deliberately agnostic to *how* the synthetic-control weights are produced, so
any estimator (or backend) that yields ℓ2-consistent weights can reuse them.
This is why they live at the shared ``utils/`` level rather than inside a single
estimator's helper package.

Provides:

* :func:`debiased_sc_ttest`, the Chernozhukov, Wuthrich & Zhu (2025,
  arXiv:1812.10820) debiased synthetic-control *t*-test for the ATT;
* :func:`pda_prediction_intervals`, the Jiang, Li, Shen & Zhou (2025, *J. Appl.
  Econometrics*) bootstrap prediction intervals for the panel-data approach.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg.lapack import dgeqrf as _dgeqrf
from scipy.linalg.lapack import dorgqr as _dorgqr
from scipy.linalg.lapack import dtrtrs as _dtrtrs
from scipy.special import gammaln
from scipy.stats import norm as _norm
from scipy.stats import t as _t

from mlsynth.exceptions import (
    MlsynthConfigError,
    MlsynthDataError,
    MlsynthEstimationError,
)

WeightFn = Callable[[np.ndarray], np.ndarray]

# A refit callback: given a bootstrap treated series (length T), refit the PDA
# point estimator on its pre-period and return ``(counterfactual, support)`` --
# the full-length predicted untreated outcome and the active-support column
# indices used for the studentization sandwich.
PDARefitFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def _outcome_only_simplex(y: np.ndarray, Y0: np.ndarray) -> np.ndarray:
    """The canonical SC weights of CWZ eq. (6): the outcome-only simplex fit.

    Solves ``min_w ||Y0 w - y||^2  s.t.  1'w = 1, w >= 0`` — the same program as
    ``scinference``'s ``estimators.R::sc`` (``limSolve::lsei``). Used as the
    default per-fold solver when the caller supplies no ``weight_fn``.
    """
    from .solvers.active_set import solve_simplex_qp

    try:
        return solve_simplex_qp(Y0, y)
    except Exception as exc:  # pragma: no cover - defensive: degenerate fold
        raise MlsynthEstimationError(
            "outcome-only simplex SC failed to solve in debiased_sc_ttest"
        ) from exc


# ``split_conformal_quantile`` now lives with the rest of the conformal machinery
# in :mod:`mlsynth.utils.conformal`; re-exported here so existing imports keep
# working.
from .conformal.quantile import split_conformal_quantile  # noqa: E402,F401


def debiased_sc_ttest(
    y: np.ndarray,
    Y0: np.ndarray,
    T0: int,
    T1: int,
    K: int = 3,
    alpha: float = 0.1,
    weight_fn: Optional[WeightFn] = None,
) -> Dict[str, Any]:
    r"""Debiased synthetic-control *t*-test for the ATT (CWZ 2026).

    Implements the K-fold cross-fitting debiasing and self-normalized
    *t*-statistic of Chernozhukov, Wuthrich & Zhu (2026, JPE 134(9)), a faithful
    port of the
    authors' ``scinference`` package (``ttest.R::sc.cf``). The pre-period is split
    into ``K`` consecutive blocks of length ``r = min(floor(T0/K), T1)``; for each
    block ``H_k`` the weights are refit on the block's complement and

    .. math::

       \widehat{\tau}_k = \operatorname{mean}_{t > T_0}(y_t - \mathbf{Y}_{0,t}
       \widehat{\mathbf{w}}_{(k)}) - \operatorname{mean}_{t \in H_k}(y_t -
       \mathbf{Y}_{0,t}\widehat{\mathbf{w}}_{(k)}),

    where the second (held-out pre-period) term estimates and removes the SC bias.
    The debiased ATT is :math:`\widehat{\tau} = K^{-1}\sum_k \widehat{\tau}_k`,
    the self-normalized statistic
    :math:`\sqrt{K}(\widehat{\tau}-\tau)/\widehat{\sigma}` with
    :math:`\widehat{\sigma} = \sqrt{1 + Kr/T_1}\,\operatorname{sd}(\widehat{\tau}_k)`
    is asymptotically ``t_{K-1}``, and the CI is
    :math:`\widehat{\tau} \pm t_{K-1}(1-\alpha/2)\,\widehat{\sigma}/\sqrt{K}`.

    Following ``scinference``, the ``K`` blocks are the *last* ``K*r``
    pre-treatment periods (offset ``T0 - K*r``).

    Parameters
    ----------
    y : ndarray, shape (T,)
        Treated-unit outcomes, time-ordered, ``T = T0 + T1``.
    Y0 : ndarray, shape (T, J)
        Donor outcomes (one column per donor), time-ordered.
    T0, T1 : int
        Number of pre- and post-treatment periods.
    K : int, default 3
        Number of cross-fitting folds; must be ``>= 2``.
    alpha : float, default 0.1
        Significance level for the two-sided confidence interval.
    weight_fn : callable, optional
        ``weight_fn(pre_keep_idx) -> w`` returning the ``(J,)`` SC weights fit on
        the given pre-period row indices (the complement of each held-out block).
        Defaults to the outcome-only simplex (matches the reference). A covariate
        backend passes a closure that refits on those pre-years plus all post.

    Returns
    -------
    dict
        ``att``, ``se``, ``tstat``, ``dof`` (``=K-1``), ``ci_lower``,
        ``ci_upper``, ``tau_k`` ((K,) array), ``cf_post`` ((T1,) debiased
        post-period counterfactual, the fold average of
        ``Y0_post @ w_k + block_gap_k``, whose mean gap against ``y_post`` is
        ``att`` identically), ``K``, ``r``, ``alpha``.

    Raises
    ------
    MlsynthConfigError
        If ``K < 2`` or the block length ``r < 1`` (``K`` too large for ``T0`` or
        ``T1 < 1``).
    MlsynthDataError
        If ``y``/``Y0`` lengths are inconsistent with ``T0 + T1``.
    MlsynthEstimationError
        If ``weight_fn`` returns weights of the wrong shape, or the default
        solver fails.
    """
    if not isinstance(K, (int, np.integer)) or K < 2:
        raise MlsynthConfigError(f"K must be an integer >= 2; got {K!r}.")

    y = np.asarray(y, dtype=float).ravel()
    Y0 = np.asarray(Y0, dtype=float)
    if Y0.ndim != 2:
        raise MlsynthDataError("Y0 must be a 2-D (T, J) donor matrix.")
    T = T0 + T1
    if y.shape[0] != T:
        raise MlsynthDataError(
            f"len(y)={y.shape[0]} must equal T0+T1={T}."
        )
    if Y0.shape[0] != T:
        raise MlsynthDataError(
            f"Y0 has {Y0.shape[0]} rows; must equal T0+T1={T}."
        )

    r = min(T0 // K, T1)
    if r < 1:
        raise MlsynthConfigError(
            f"block length r=min(T0//K, T1)={r} < 1; need T0 >= K (got T0={T0}, "
            f"K={K}) and T1 >= 1 (got T1={T1})."
        )

    J = Y0.shape[1]
    if weight_fn is None:
        weight_fn = lambda idx: _outcome_only_simplex(y[idx], Y0[idx])

    y_pre, Y0_pre = y[:T0], Y0[:T0]
    y_post, Y0_post = y[T0:], Y0[T0:]
    offset = T0 - r * K

    tau = np.empty(K)
    cf_folds = np.empty((K, T1))
    for k in range(K):
        block = np.arange(offset + k * r, offset + k * r + r)
        keep = np.setdiff1d(np.arange(T0), block)
        w = np.asarray(weight_fn(keep), dtype=float).ravel()
        if w.shape != (J,):
            raise MlsynthEstimationError(
                f"weight_fn returned weights of shape {w.shape}; expected ({J},)."
            )
        post_gap = float(np.mean(y_post - Y0_post @ w))
        block_gap = float(np.mean(y_pre[block] - Y0_pre[block] @ w))
        tau[k] = post_gap - block_gap
        # Fold k's debiased counterfactual path over the post window: the fold's
        # SC prediction raised by the bias it shows on its own held-out block.
        cf_folds[k] = Y0_post @ w + block_gap

    att = float(tau.mean())
    # Averaging the fold paths gives a counterfactual whose post-period mean gap
    # is ``att`` identically:
    #   mean_t(y_t - K^-1 sum_k (x_t'w_k + b_k)) = K^-1 sum_k (post_gap_k - b_k).
    # Reporting it alongside the ATT keeps the series, the point estimate and
    # the interval describing one estimator.
    cf_post = cf_folds.mean(axis=0)
    se = float(np.sqrt(1.0 + (K * r) / T1) * tau.std(ddof=1) / np.sqrt(K))
    tstat = att / se if se > 0 else np.inf * np.sign(att)
    crit = float(_t.ppf(1 - alpha / 2, K - 1))
    return {
        "att": att,
        "se": se,
        "tstat": tstat,
        "dof": K - 1,
        "ci_lower": att - crit * se,
        "ci_upper": att + crit * se,
        "tau_k": tau,
        "cf_post": cf_post,
        "K": K,
        "r": r,
        "alpha": alpha,
    }


def rae(c0: float, K: int, alpha: float = 0.1) -> float:
    r"""Relative asymptotic efficiency of the K-fold debiased-SC CI (CWZ eq. 14).

    The ratio of the limiting expected CI length as :math:`K \to \infty` to its
    length at finite ``K``, as a function only of ``alpha``, ``K`` and
    ``c0 = T0/T1``. Reproduces the paper's Table 1. Used to guide the choice of
    ``K`` (higher ``K`` -> higher RAE / shorter intervals, traded against
    coverage accuracy).
    """
    K = int(K)
    if K < 2:
        raise MlsynthConfigError("rae requires K >= 2.")
    z = float(_norm.ppf(1 - alpha / 2))
    tq = float(_t.ppf(1 - alpha / 2, K - 1))
    if c0 < 1:
        g = float(K)
    elif c0 <= K:
        g = K / c0
    else:
        g = 1.0
    num = z * np.sqrt(min(1.0 / c0, 1.0)) * np.sqrt(1.0 + c0)
    gamma_ratio = float(np.exp(gammaln(K / 2) - gammaln((K - 1) / 2)))
    denom = (tq * (1.0 / (np.sqrt(K) * np.sqrt(K - 1)))
             * np.sqrt(1.0 + min(c0, K)) * np.sqrt(g) * np.sqrt(2.0) * gamma_ratio)
    return float(num / denom)


def _ar1(residuals: np.ndarray) -> float:
    """Lag-1 autocorrelation (AR(1) slope) of the demeaned residual series."""
    r = np.asarray(residuals, dtype=float).ravel()
    r = r - r.mean()
    if r.size < 2:
        return 0.0
    denom = float(np.dot(r[:-1], r[:-1]))
    if denom == 0.0:
        return 0.0
    return float(np.dot(r[1:], r[:-1]) / denom)


def select_K(
    T0: int,
    T1: int,
    residuals: np.ndarray,
    alpha: float = 0.1,
    rho_threshold: float = 0.5,
    block_min: int = 6,
    rae_target: float = 0.85,
    K_cap: int = 10,
) -> tuple:
    """Automatic choice of K for the debiased SC t-test (CWZ Section 3.2).

    A pragmatic operationalization of the paper's guidance: K=3 is the robust
    benchmark for small/moderate ``T0``; low persistence in the SC prediction
    errors bumps to K=4 for efficiency; and a larger ``T0`` (room for blocks of
    at least ``block_min`` periods) lets ``K`` climb to the smallest value whose
    RAE meets ``rae_target``. Persistence is gauged by an AR(1) fit to the SC
    pre-period residuals. Returns ``(K, info)``.

    For deliberate / publication work, choose ``K`` explicitly per Section 3.2;
    this is a sensible default, not a substitute for application-based judgement.
    """
    rho = _ar1(residuals)
    feasible = [K for K in range(2, K_cap + 1) if K <= T0 and T0 // K >= block_min]
    relaxed = False
    if not feasible:                       # T0 too small for block_min: relax it
        relaxed = True
        feasible = [K for K in range(2, min(K_cap, T0) + 1) if T0 // K >= 1] or [2]
    Kmin, Kmax = min(feasible), max(feasible)
    base = 4 if rho < rho_threshold else 3
    base = min(max(base, Kmin), Kmax)
    c0 = T0 / T1
    if relaxed:
        K = base
    else:
        climb = [K for K in feasible if K >= base and rae(c0, K, alpha) >= rae_target]
        K = min(climb) if climb else base
    info = {
        "rho_hat": float(rho), "K": int(K), "base": int(base),
        "K_feasible": (Kmin, Kmax), "rae": float(rae(c0, K, alpha)),
        "block_min": block_min, "relaxed": relaxed,
    }
    return int(K), info


# ---------------------------------------------------------------------------
# Jiang, Li, Shen & Zhou (2025) prediction intervals for the panel data approach
# ---------------------------------------------------------------------------

def _dwb_bandwidth(T0: int) -> int:
    """Dependent-wild-bootstrap kernel bandwidth ``floor(2 * T0**0.235)`` (Sec 2.3)."""
    return max(1, int(np.floor(2.0 * T0 ** 0.235)))


def _hac_bandwidth(T0: int) -> int:
    """HAC variance truncation lag ``floor(T0**0.24)`` (Sec 2.3)."""
    return max(1, int(np.floor(T0 ** 0.24)))


def _dwb_factor(T0: int, ell: int) -> np.ndarray:
    """Cholesky-like factor ``L`` of the Bartlett DWB covariance ``Sigma``.

    ``Sigma[s, t] = a((s - t) / ell)`` with the Bartlett kernel
    ``a(z) = max(1 - |z|, 0)`` (Condition 2.1). Correlated multipliers are then
    ``u = L z`` for standard-normal ``z`` -- each unit-variance and
    ``ell``-dependent. The factor is from an eigen-decomposition (clipping tiny
    negative eigenvalues), so it is robust even when ``Sigma`` is only PSD.
    """
    idx = np.arange(T0)
    d = np.abs(idx[:, None] - idx[None, :]) / float(ell)
    Sigma = np.clip(1.0 - d, 0.0, None)
    w, V = np.linalg.eigh(Sigma)
    w = np.clip(w, 0.0, None)
    return V * np.sqrt(w)


# A fit that leaves this share or less of the outcome's pre-period variance has
# interpolated its pre-period: there is no residual scale left to studentize
# against. The separation is stark in practice -- a saturated OLS fit leaves a
# relative residual variance of order 1e-30, while the sparse fits the method
# assumes leave order 1e-1 -- so the exact cut-off is not delicate. The share
# is of the outcome's own variance, with no absolute floor, so the verdict is
# the same in every unit of measurement.
_INTERPOLATION_TOL = 1e-12

# A residual is the difference of two stored series, so it is known only to the
# rounding of those series: half a unit in the last place of each term. A
# residual whose root mean square is within this many units of rounding of the
# outcome's is rounding, whatever the outcome's variance is. This is the clause
# that refuses a flat outcome reproduced to its last bit (its variance is zero,
# so the share above has nothing to be a share of) and a saturated fit of a
# series sitting at a level of 1e10, whose rounding is no longer small against
# its variance.
_ROUNDING_UNITS = 64.0

# Householder QR returns the factor of a matrix whose columns each differ from
# the given ones by at most ``c m n u`` times the column's own length, ``c`` a
# small integer and ``u`` the unit roundoff (Higham, Accuracy and Stability of
# Numerical Algorithms, 2nd ed., Theorem 19.4, p. 360). A diagonal entry of
# ``R`` within that distance of zero is a column the factorization cannot tell
# from one lying in the span of the columns before it. With ``c m n u`` written
# as ``_RANK_UNITS * m * n * eps``: over 13,000 simulated supports holding an
# exactly dependent column, in units from 1e-8 to 1e8, the largest diagonal
# entry was 0.39 of ``m n eps`` times the column's length, and the smallest on
# independent columns was 3e12 of it.
_RANK_UNITS = 8.0

_EPS = float(np.finfo(float).eps)


def _interpolates(resid_pre: np.ndarray, y_pre: np.ndarray) -> bool:
    """Whether a pre-period residual is no residual at all.

    Two tests, either of which decides. The first is statistical: the residual
    variance is at most ``_INTERPOLATION_TOL`` of the outcome's variance. The
    second is arithmetic: the residual's root mean square is within
    ``_ROUNDING_UNITS`` units of rounding of the outcome's, so it is the
    rounding of ``y - counterfactual`` and not a quantity the data resolve.

    Both are ratios of like quantities, so multiplying the outcome and the fit
    by one factor changes neither. The first does not move with a common level
    either. The second does, by design: a series stored at a level of 1e10
    carries a rounding of 1e-6 in every entry, and a residual of that size is
    not distinguishable from it.
    """
    sigma2 = float(np.mean(resid_pre ** 2))
    if sigma2 <= _INTERPOLATION_TOL * float(np.var(y_pre)):
        return True
    rounding = _ROUNDING_UNITS * _EPS
    return bool(sigma2 <= rounding * rounding * float(np.mean(y_pre ** 2)))


def _prediction_variance(
    X_pre_Q: np.ndarray, resid_pre: np.ndarray, X_post_Q: np.ndarray, K: int,
    intercept: bool = True,
) -> Optional[np.ndarray]:
    r"""Per-post-period prediction variance ``V_t`` of a least-squares fit.

    The fit regresses the outcome on the columns ``X_pre_Q`` and, when
    ``intercept`` is true, on a constant. Write :math:`\mathbf{z}_s` for the
    regressors of period :math:`s` (the constant first when there is one),
    :math:`e_s` for the pre-period residual and :math:`T_0` for the number of
    pre-periods. The variance is the heteroskedasticity- and
    autocorrelation-consistent (HAC) sandwich

    .. math::

        V_t = \frac{1}{T_0}\, \mathbf{z}_t^\top \mathbf{S}^{-1}
              \boldsymbol{\Phi}\, \mathbf{S}^{-1} \mathbf{z}_t ,
        \qquad \mathbf{S} = \frac{1}{T_0} \sum_{s} \mathbf{z}_s \mathbf{z}_s^\top ,

    with :math:`\boldsymbol{\Phi}` the Bartlett-weighted long-run covariance of
    the centred scores :math:`\mathbf{z}_s e_s`, lag :math:`l` weighted by
    :math:`1 - l / (K + 1)` for :math:`l \le K`.

    The constant is a regressor. A fit with a constant predicts the same errors
    whatever common level is added to the outcome and the donors, and its
    variance has to say the same. With the constant among the regressors it
    does, exactly: adding a level :math:`c` to every donor maps
    :math:`\mathbf{z}` to :math:`\mathbf{A}^\top \mathbf{z}` for one invertible
    :math:`\mathbf{A}`, and the quadratic form is unchanged under any such map.
    Without it the form depends on the level. On a simulated panel with a
    donor standard deviation of 2.5, a level of 10 moved it by factors of 0.62
    to 4.44 in exact arithmetic. Pass ``intercept=False`` only for a fit made
    without a constant, whose predictions do move with the level.

    How it is computed, and why not as written:

    1. *Shift, then centre.* With a constant, the first pre-period row is
       subtracted from every row, pre and post, and then the pre-period column
       means of those differences. Both are instances of the map above, so
       neither changes ``V_t``. The first subtraction is exact when the level
       is one the entries store exactly, so panels that differ by such a level
       give the same bits from there on, and a donor that does not vary
       becomes an exact zero column. The second takes the mean of numbers the
       size of the donors' variation, not of their level. This is the two-pass
       computation of a variance (Higham, Accuracy and Stability of Numerical
       Algorithms, 2nd ed., section 1.9, pp. 11-12) and the change of variable
       :math:`t - \bar t` of Bjorck (Numerical Methods for Least Squares
       Problems, 1996, Example 2.2.3, pp. 50-51), applied to the regressors.
       The second pass is a refinement and not what removes the level: with
       the first row 1e9 from every other, the worst error against exact
       arithmetic over six panels was 4.1e-8 with it and 1.4e-7 without.
       With neither subtraction the factorization of step 2 loses digits in
       proportion to the level: on the panel above, errors of 5.3e-10 at a
       level of 1e6 and 2.1e-8 at 1e8, against 1.0e-15 at every level with
       them.
    2. *Factor, do not invert.* :math:`\mathbf{S}^{-1}` is never formed. The
       regressors are factored :math:`\mathbf{Z} = \mathbf{Q}\mathbf{R}` by
       Householder reflections and each post-period row is carried to
       :math:`\mathbf{a}_t = \mathbf{R}^{-\top} \mathbf{z}_t` by a triangular
       solve, which is how the variance of a linear functional of a
       least-squares estimate is computed stably (Bjorck 1996, section 2.8.3,
       eq. 2.8.10, p. 118). The cross-product matrix has the square of the
       regressors' condition number, and a solve through it loses accuracy in
       proportion to that square (Bjorck 1996, section 2.2.1, p. 44, and
       section 2.2.3, p. 49; Golub and Van Loan, Matrix Computations, 4th
       ed., section 5.3.7, p. 268). The inverse it replaces returned negative
       variances from a level of 1e6. The same map sends the scores to
       :math:`\mathbf{R}^{-\top} \mathbf{z}_s e_s = \mathbf{q}_s e_s`, so the
       long-run covariance is taken of the rows of :math:`\mathbf{Q}` times
       the residuals.
    3. *A sum of squares.* With :math:`\mathbf{h}_s` the centred
       :math:`\mathbf{q}_s e_s`, set to zero outside the sample, and
       :math:`\mathbf{w}_j = \sum_{s=j}^{j+K} \mathbf{h}_s`, the Bartlett
       weights are the counts of windows that hold a pair of periods:
       :math:`\sum_j \mathbf{w}_j \mathbf{w}_j^\top = \sum_{s,u}
       \max(K + 1 - |s - u|, 0)\, \mathbf{h}_s \mathbf{h}_u^\top`. Hence

       .. math::

           V_t = \frac{1}{K + 1} \sum_{j=-K}^{T_0 - 1}
                 \left( \mathbf{a}_t^\top \mathbf{w}_j \right)^2 ,

       which no rounding makes negative. The form with one cross term per lag
       is the same number in exact arithmetic and is not sign-definite in
       floating point.

    Returns ``None``, the signal for the ``sigma^2``-only studentization, when
    the sandwich is not defined: the support is empty; the regressors, the
    constant counted, are as many as the pre-periods; or a column lies in the
    span of the ones before it. The last is read from the diagonal of
    :math:`\mathbf{R}`, each entry against its own column's length and the
    backward error of the factorization (``_RANK_UNITS``), so a donor recorded
    in other units is judged the same way. With a constant, a donor that does
    not vary is such a column.
    """
    factor = _sandwich_factor(X_pre_Q, X_post_Q, intercept)
    if factor is None:
        return None
    return _sandwich_variance(factor[0], factor[1], resid_pre, K)


def _sandwich_factor(
    X_pre_Q: np.ndarray, X_post_Q: np.ndarray, intercept: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    r"""The part of :func:`_prediction_variance` that does not read the residual.

    Returns ``(Q, A)``, both stored column by column: the orthonormal factor of
    the shifted pre-period regressors, ``(T0, p)``, and the post-period rows
    carried through :math:`\mathbf{R}^{-\top}`, ``(p, T1)``. ``None`` when the
    sandwich is not defined. The pair depends on the support's columns alone,
    so a bootstrap factors the original support once and reuses the pair on
    every draw whose refit selects the same donors.

    The orthonormal factor is built from the reflectors. Carrying the pre rows
    through :math:`\mathbf{R}^{-1}` by a triangular solve gives the same matrix
    in exact arithmetic at about half the cost (76 against 127 microseconds at
    400 periods and 35 regressors), and measured up to 4.6 times the error of
    this form on nearly parallel donors, so it is not used.
    """
    X_pre_Q = np.asarray(X_pre_Q, dtype=float)
    X_post_Q = np.asarray(X_post_Q, dtype=float)
    T0, q = X_pre_Q.shape
    p = q + int(bool(intercept))
    if q == 0 or p >= T0:
        return None
    # Column-major storage is what LAPACK reads; the post rows are built
    # transposed, as the right-hand sides of the triangular solve.
    Z = np.empty((T0, p), order="F")
    Zt_post = np.empty((p, X_post_Q.shape[0]), order="F")
    if intercept:
        origin = X_pre_Q[0]
        Z[:, 0] = 1.0
        Zt_post[0] = 1.0
        np.subtract(X_pre_Q, origin, out=Z[:, 1:])
        np.subtract(X_post_Q.T, origin[:, None], out=Zt_post[1:])
        centre = Z[:, 1:].sum(axis=0) / T0
        Z[:, 1:] -= centre
        Zt_post[1:] -= centre[:, None]
    else:
        Z[:] = X_pre_Q
        Zt_post[:] = X_post_Q.T

    lengths = np.sqrt(np.einsum("ij,ij->j", Z, Z))
    if not np.all(np.isfinite(lengths)):
        return None
    # Householder QR: the reflectors and R from ``dgeqrf``, the explicit
    # orthonormal factor from ``dorgqr``, the solve with R' from ``dtrtrs``.
    qr, tau, _, _ = _dgeqrf(Z, overwrite_a=1)
    R = np.array(qr[:p], order="F")
    tol = _RANK_UNITS * T0 * p * _EPS
    if np.any(np.abs(np.diagonal(R)) <= tol * lengths):
        return None
    A, _ = _dtrtrs(R, Zt_post, lower=0, trans=1, overwrite_b=1)
    Q, _, _ = _dorgqr(qr, tau, overwrite_a=1)
    return Q, A


def _sandwich_variance(
    Q: np.ndarray, A: np.ndarray, resid_pre: np.ndarray, K: int,
) -> np.ndarray:
    """``V_t`` from the factor pair and a residual: step 3 of
    :func:`_prediction_variance`, a sum of squared window totals.

    It is left in numpy. A compiled kernel for it ran in 2 microseconds a draw
    against 18 at 18 pre-periods, 16 milliseconds over 999 draws, and cost 1.1
    seconds to compile and 0.14 seconds to load from its cache in each
    process.
    """
    T0, p = Q.shape
    H = Q * np.asarray(resid_pre, dtype=float)[:, None]
    H -= H.sum(axis=0) / T0
    W = np.zeros((T0 + K, p))
    for shift in range(K + 1):
        W[shift:shift + T0] += H
    proj = W @ A
    return np.einsum("ij,ij->j", proj, proj) / (K + 1.0)


def pda_prediction_intervals(
    y: np.ndarray,
    X: np.ndarray,
    T0: int,
    *,
    counterfactual: np.ndarray,
    support: Sequence[int],
    refit: PDARefitFn,
    alpha: float = 0.05,
    n_boot: int = 999,
    dependent: bool = True,
    cumulative_block: int = 0,
    seed: Optional[int] = None,
    intercept: bool = True,
) -> Dict[str, Any]:
    r"""Bootstrap prediction intervals for the panel data approach (Jiang 2025).

    An estimator-agnostic implementation of Algorithm 2.1 of Jiang, Li, Shen &
    Zhou (2025, pp. 659-660): for each post-treatment period it constructs prediction
    intervals for the untreated potential outcome :math:`Y_t` and the treatment
    effect :math:`\Delta_t = y_t - \widehat Y_t`, using a dependent wild
    bootstrap for the pre-period prediction error and a simple residual bootstrap
    for the out-of-sample error. The bootstrap statistic is self-normalized by
    :math:`\sqrt{\widehat V_t + \widehat\sigma^2}`, where :math:`\widehat V_t` is
    the post-selection OLS HAC sandwich variance of the prediction and
    :math:`\widehat\sigma^2` the residual variance.

    The sandwich is the variance of the regression the point estimator fitted:
    the selected controls and, when ``intercept`` is true, a constant. With the
    constant counted, a fit that has one gives the same intervals whatever
    common level is added to ``y`` and every column of ``X``, and intervals
    that scale with the unit ``y`` and ``X`` are recorded in; see
    :func:`_prediction_variance` for the computation. The order in which
    ``support`` lists the controls does not enter: the columns are taken in
    sorted order, and a bootstrap draw whose refit selects the same controls
    reuses the factorization of the original sample's.

    The paper's regressor vector may hold a constant (model (2.1), p. 657) and
    holds one in its panel-data example, where it is the constant followed by
    the control units' outcomes (Example 2.1, p. 658); ``intercept=True`` is
    that case. The block size, the bandwidth and the multipliers follow the
    paper's section 2.3 (p. 660) and Remark 2.2. Three things here are not in
    Algorithm 2.1: the scores are centred before the long-run covariance is
    formed; a bootstrap draw whose studentizer is degenerate is left out and
    counted; and the :math:`\widehat\sigma^2`-only studentization and the
    circular-block ``error_paths`` are additions for the cases named below.
    Theorem 3.1 (p. 662) is the paper's coverage result, for the estimator and
    the stationary setting it states. This function applies the same
    construction to whatever ``refit`` is passed, and no result in the paper
    covers other selection rules.

    Both the equal-tailed (``eq``) and symmetric (``sy``) intervals of the paper
    are returned, and the ``studentization`` field reports whether the sandwich
    variance was usable (``"sandwich"``) or the method fell back to
    :math:`\widehat\sigma^2` alone (``"sigma2"``; e.g. an empty or rank-deficient
    support, as for the dense L2-relaxation in high dimensions).

    Parameters
    ----------
    y : ndarray, shape (T,)
        Treated-unit outcomes, ``T = T0 + T1``.
    X : ndarray, shape (T, p)
        Control-unit outcomes / covariates (the donor design).
    T0 : int
        Number of pre-treatment periods.
    counterfactual : ndarray, shape (T,)
        The point estimator's fitted untreated outcome :math:`\widehat Y` over
        all ``T`` periods (the interval centre).
    support : sequence of int
        Column indices of ``X`` in the estimator's active set, used for the
        sandwich variance. Empty or rank-deficient triggers the ``sigma^2``
        fallback, and so does a support with as many regressors, the constant
        counted, as there are pre-periods.
    refit : callable
        ``refit(y_boot) -> (cf_boot, support_boot)`` refits the point estimator
        on ``y_boot[:T0]`` and returns the full-length counterfactual and the
        bootstrap support indices.
    alpha : float, default 0.05
        Significance level (intervals have nominal coverage ``1 - alpha``).
    n_boot : int, default 999
        Number of bootstrap replications (``>= 2``).
    dependent : bool, default True
        Use the dependent wild bootstrap for the pre-period error (Bartlett
        multipliers). ``False`` uses ordinary i.i.d. standard-normal multipliers
        (Remark 2.2, valid when the errors are independent).
    cumulative_block : int, default 0
        Block length in periods for the post-period draw behind ``error_paths``,
        which a cumulative band accumulates. ``0`` means the whole horizon, the
        longest block a running total over ``T1`` periods is sensitive to; ``1``
        draws periods independently. A block longer than the horizon is clamped
        to it.

        Algorithm 2.1 draws the out-of-sample error i.i.d. from the centred
        pre-period residuals, which is what a per-period interval needs: it
        gives each post period the right marginal. A running total needs the
        joint law across post periods as well, and an i.i.d. draw carries none,
        so the accumulated standard error grows like ``sqrt(T1)`` however
        persistent the series is -- 1.68 times too narrow over six periods at an
        AR(0.6) error, 2.02 times at AR(0.8). Drawing in circular blocks from
        the same residuals reproduces whatever dependence the series has, and
        reduces to the i.i.d. draw when there is none.

        This affects ``error_paths`` alone. The studentized statistic behind the
        per-period intervals keeps Algorithm 2.1's i.i.d. draw, so those
        intervals do not move with this argument.
    seed : int, optional
        Seed for the bootstrap RNG.
    intercept : bool, default True
        Whether the point estimator fits a constant beside the selected
        controls. It decides the regressors of the sandwich variance. ``True``
        for a fit with a constant, whose prediction errors do not depend on a
        common level; ``False`` for a fit through the origin, whose errors do.
        Passing ``False`` for a fit that has a constant studentizes by a
        quantity that moves with the level of the data.

    Returns
    -------
    dict
        ``alpha``, ``n_boot`` (requested), ``n_degenerate`` and
        ``n_boot_effective`` (see below), ``post_periods`` (``T1``),
        ``studentization`` (``"sandwich"`` | ``"sigma2"``), ``intercept`` (the
        argument, as used), ``dependent``, ``se`` ((T1,)
        :math:`\sqrt{V_t + \sigma^2}`), and two blocks ``effect`` (for
        :math:`\Delta_t`) and ``counterfactual`` (for :math:`Y_t`), each a dict
        of ``point``, ``eq_lower``/``eq_upper`` (equal-tailed) and
        ``sy_lower``/``sy_upper`` (symmetric), all ``(T1,)`` arrays.

    Notes
    -----
    A bootstrap draw whose refit saturates the pre-period -- a selected support
    as large as ``T0``, which forward selection reaches on a few percent of
    draws -- interpolates it, leaving a residual scale of order 1e-15 against an
    O(1) post-period extrapolation error. The studentized statistic then reaches
    ~1e15 and carries the quantiles with it, producing an interval wide enough
    to cover unconditionally. Theorem 3.1 assumes the selected support stays
    sparse relative to ``T0``, which such a draw violates, so it takes no part
    in the quantiles and is counted in ``n_degenerate``; ``n_boot_effective`` is
    the number that did. Reaching fewer than two usable draws raises.

    Raises
    ------
    MlsynthConfigError
        If ``n_boot < 2``, ``alpha`` is out of ``(0, 1)``, ``intercept`` is not
        a boolean, or ``T1 = T - T0 < 1``.
    MlsynthDataError
        If array shapes are inconsistent.
    MlsynthEstimationError
        If the point estimator interpolates the pre-period (no residual scale to
        studentize against), or if fewer than two non-degenerate bootstrap draws
        remain. The fit interpolates when its residual variance is at most
        ``1e-12`` of the outcome's pre-period variance, or when the residual is
        within 64 units of rounding of the outcome; both are ratios, so the
        verdict is the same in every unit of measurement.
    """
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 2:
        raise MlsynthConfigError(f"n_boot must be an integer >= 2; got {n_boot!r}.")
    if not (0.0 < alpha < 1.0):
        raise MlsynthConfigError(f"alpha must be in (0, 1); got {alpha!r}.")
    if not isinstance(intercept, (bool, np.bool_)):
        raise MlsynthConfigError(
            f"intercept must be True or False; got {intercept!r}."
        )
    intercept = bool(intercept)

    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    counterfactual = np.asarray(counterfactual, dtype=float).ravel()
    if X.ndim != 2:
        raise MlsynthDataError("X must be a 2-D (T, p) control matrix.")
    T = y.shape[0]
    if X.shape[0] != T or counterfactual.shape[0] != T:
        raise MlsynthDataError(
            f"y, X, counterfactual must share length T; got {y.shape[0]}, "
            f"{X.shape[0]}, {counterfactual.shape[0]}."
        )
    T1 = T - T0
    if T1 < 1:
        raise MlsynthConfigError(f"need at least one post period; T0={T0}, T={T}.")

    # The variance is the same quadratic form in whatever order the support's
    # columns stand (a permutation of the regressors is an invertible map), so
    # the columns are taken in sorted order. A draw that selects the same
    # donors in another order, as forward selection does, then has the same
    # columns and the same factor.
    support = np.sort(np.asarray(list(support), dtype=int))
    rng = np.random.default_rng(seed)
    # The block draw behind ``error_paths`` takes its own stream. Sharing one
    # would make every later draw depend on the block length, which would move
    # the per-period intervals -- Algorithm 2.1's own output -- as a side effect
    # of an argument that is supposed to reach only the accumulated paths.
    rng_cum = np.random.default_rng(
        None if seed is None else int(seed) ^ 0x5EEDC0DE)

    if (isinstance(cumulative_block, bool)
            or not isinstance(cumulative_block, (int, np.integer))
            or cumulative_block < 0):
        raise MlsynthConfigError(
            "cumulative_block must be a non-negative integer; got "
            f"{cumulative_block!r}."
        )
    # 0 means the whole horizon, which is the longest block a total over T1
    # periods can be sensitive to; anything longer is clamped to it.
    cum_block = T1 if cumulative_block == 0 else min(int(cumulative_block), T1)

    K = _hac_bandwidth(T0)
    ell = _dwb_bandwidth(T0)
    L = _dwb_factor(T0, ell) if dependent else None

    resid_pre = y[:T0] - counterfactual[:T0]
    sigma2 = float(np.mean(resid_pre ** 2))
    y_pre_var = float(np.var(y[:T0]))
    if _interpolates(resid_pre, y[:T0]):
        raise MlsynthEstimationError(
            "the point estimator interpolates the pre-period (residual variance "
            f"{sigma2:.3g} against outcome variance {y_pre_var:.3g}), so there "
            "is no residual scale to studentize the bootstrap against. The "
            "support is saturated: refit with fewer donors than pre-periods."
        )

    # Original-sample studentization scale.
    s2 = sigma2
    # The factor of the support's regressors does not read the residual, so
    # it is computed here once and reused by every draw that selects the same
    # donors.
    factor = _sandwich_factor(
        X[:T0][:, support], X[T0:][:, support],
        intercept=intercept,
    ) if support.size else None
    Vt = None if factor is None else _sandwich_variance(
        factor[0], factor[1], resid_pre, K)
    studentization = "sandwich" if Vt is not None else "sigma2"
    se = np.sqrt((Vt if Vt is not None else 0.0) + s2)

    # Bootstrap.
    resid_centered = resid_pre - resid_pre.mean()
    S = np.empty((n_boot, T1))
    # The unstudentized post-period prediction errors. The per-period
    # intervals below need only the studentized ``S``, but a cumulative band
    # has to accumulate the errors on their own scale before taking a
    # standard error -- studentizing per period first would divide each
    # horizon by a different number and destroy the correlation the running
    # total depends on.
    E = np.empty((n_boot, T1))
    # A draw whose refit saturates the bootstrap pre-period leaves a residual
    # scale of order 1e-15 while its post-period extrapolation error stays O(1),
    # so the studentized statistic reaches ~1e15 and drags the quantiles with
    # it. The theory assumes the selected support stays sparse relative to T0,
    # which such a draw violates, so it is excluded and counted.
    degenerate = np.zeros(n_boot, dtype=bool)
    for b in range(n_boot):
        if dependent:
            e_pre = (L @ rng.standard_normal(T0)) * resid_pre
        else:
            e_pre = rng.standard_normal(T0) * resid_pre
        e_post = rng.choice(resid_centered, size=T1, replace=True)
        # The same residuals in circular blocks, for the accumulated paths only.
        # Wrapping keeps every start position equally likely, so no residual is
        # under-represented at the ends of the series.
        if cum_block > 1:
            starts = rng_cum.integers(0, T0, size=-(-T1 // cum_block))
            e_post_cum = np.concatenate([
                resid_centered[(st + np.arange(cum_block)) % T0] for st in starts
            ])[:T1]
        else:
            e_post_cum = rng_cum.choice(resid_centered, size=T1, replace=True)
        y_star = counterfactual.copy()
        y_star[:T0] += e_pre
        y_star[T0:] += e_post
        cf_star, supp_star = refit(y_star)
        cf_star = np.asarray(cf_star, dtype=float).ravel()
        supp_star = np.sort(np.asarray(list(supp_star), dtype=int))
        resid_star_pre = y_star[:T0] - cf_star[:T0]
        s2_star = float(np.mean(resid_star_pre ** 2))
        if np.array_equal(supp_star, support):
            factor_star = factor
        else:
            factor_star = _sandwich_factor(
                X[:T0][:, supp_star], X[T0:][:, supp_star],
                intercept=intercept,
            ) if supp_star.size else None
        Vt_star = None if factor_star is None else _sandwich_variance(
            factor_star[0], factor_star[1], resid_star_pre, K)
        se_star = np.sqrt((Vt_star if Vt_star is not None else 0.0) + s2_star)
        e_star_post = y_star[T0:] - cf_star[T0:]
        if s2_star <= _INTERPOLATION_TOL * sigma2 or not np.all(
            np.isfinite(se_star)
        ):
            degenerate[b] = True
            S[b] = 0.0          # excluded below; keeps the array finite
            E[b] = 0.0
            continue
        S[b] = e_star_post / np.where(se_star > 0, se_star, np.inf)
        # The refit reads only the bootstrap pre-period, so its extrapolation
        # error is the same whichever post draw is added to it. Recombining it
        # with the block draw costs no refit and leaves S untouched.
        E[b] = (e_star_post - e_post) + e_post_cum

    n_degenerate = int(degenerate.sum())
    S = S[~degenerate]
    E = E[~degenerate]
    if S.shape[0] < 2:
        raise MlsynthEstimationError(
            f"{n_degenerate} of {n_boot} bootstrap draws were degenerate "
            f"(the refit interpolated the bootstrap pre-period), leaving "
            f"{S.shape[0]} from which no quantile can be formed. The support is "
            "saturating: refit with fewer donors than pre-periods, or raise "
            "n_boot."
        )

    # Quantiles per post-period, over the non-degenerate draws.
    xi_lo = np.quantile(S, alpha / 2.0, axis=0)
    xi_hi = np.quantile(S, 1.0 - alpha / 2.0, axis=0)
    zeta = np.quantile(np.abs(S), 1.0 - alpha, axis=0)

    Y_hat = counterfactual[T0:]
    delta = y[T0:] - Y_hat

    cf_block = {
        "point": Y_hat,
        "eq_lower": Y_hat + xi_lo * se,
        "eq_upper": Y_hat + xi_hi * se,
        "sy_lower": Y_hat - zeta * se,
        "sy_upper": Y_hat + zeta * se,
    }
    # Delta_t = y_t - Y_t, so a (lo, hi) band on Y_t maps to (-hi, -lo) on Delta.
    eff_block = {
        "point": delta,
        "eq_lower": delta - xi_hi * se,
        "eq_upper": delta - xi_lo * se,
        "sy_lower": delta - zeta * se,
        "sy_upper": delta + zeta * se,
    }
    return {
        "alpha": float(alpha),
        "n_boot": int(n_boot),
        "n_degenerate": n_degenerate,
        "n_boot_effective": int(n_boot - n_degenerate),
        "post_periods": int(T1),
        "studentization": studentization,
        # Whether the sandwich counted a constant among the regressors. A band
        # studentized each way is not the same number, and only the one that
        # matches the fit is level-free, so the result says which it is.
        "intercept": intercept,
        # Which multiplier scheme produced these -- Algorithm 2.1's dependent
        # wild bootstrap or Remark 2.2's i.i.d. one. A band built under each
        # is not the same number, so the result has to say which it is.
        "dependent": bool(dependent),
        "se": se if np.ndim(se) else np.full(T1, float(se)),
        # Raw (unstudentized) post-period prediction errors, one row per usable
        # draw. The per-period intervals do not need them -- a cumulative band
        # does, because the running total's standard error has to come from
        # accumulating the errors before scaling, not after.
        "error_paths": E,
        "effect": eff_block,
        "counterfactual": cf_block,
    }
