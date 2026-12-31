"""Ridge augmentation for the bilevel SCM engine (Augmented SCM).

The ridge-augmented synthetic control of Ben-Michael, Feller & Rothstein (2021)
(``progfunc="Ridge"`` in the ``augsynth`` R package) is *not* a separate base
estimator -- it is a **bias-correction layer on top of any base donor weights**.
Given simplex SCM weights ``W`` and the pre-treatment outcomes, it adds a ridge
correction that closes the residual pre-treatment imbalance the simplex SCM
cannot, at the cost of leaving the simplex (the augmented weights may go
negative and need not sum to one). That is exactly why it lives in the bilevel
package: any backend's ``W`` can be augmented, so the capability rides along
"wherever the bilevel solver goes".

The structure follows ``sdfordham/pysyncon``'s ``AugSynth``, with the penalty
selection corrected to reproduce **augsynth R** exactly on its canonical Kansas
example (ATT -0.0401). The two corrections, both about the *scale* on which the
penalty is chosen, mirror augsynth's ``fit_ridgeaug_formatted``:

* outcomes are **centered** (each period minus its control-unit mean) *before*
  the lambda grid and cross-validation are built, so the chosen lambda is on the
  same scale as the centered ridge solve (pysyncon builds them on the raw
  outcomes, so it picks a lambda far too large and barely augments);
* the CV standard error divides by **sqrt(n_folds)**, not sqrt(n_lambdas).

A useful invariance keeps this clean: for simplex weights (``sum w = 1``), the
base SCM fit is identical on raw vs. centered outcomes -- the per-period shift
cancels -- so the engine's existing backends need no change; only this layer
centers, and only for its own correction.

The ridge formula (augsynth ``fit_ridgeaug_inner`` / pysyncon ``solve_ridge``):
with centered treated pre-vector ``A``, centered donor matrix ``B`` and base
weights ``W``,

    M = A - B @ W                              # residual imbalance
    N = (B @ B.T + lambda * I)^{-1}            # ridge-regularised Gram inverse
    W_ridge = M @ N @ B
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ...exceptions import MlsynthDataError, MlsynthEstimationError

_EPS = 1e-12


class SimplexFallbackWarning(RuntimeWarning):
    """The active set did not certify the base weights; cvxpy solved them.

    It names the solver status, the certificate's KKT error, and any repair
    made to the returned weights (``agents_solvers.md``, rules 1 and 8).
    """

# Max condition number of the ridge Gram ``B B^T + lambda I`` tolerated when
# tuning the penalty in the *residualized* covariate path, whose Gram is
# rank-deficient (see ``ridge_augment_weights``). Penalties below the implied
# floor (``lambda >= sigma_max^2 / (RESIDUALIZE_COND_MAX - 1)``) are dropped
# from the CV grid so the search cannot collapse onto the degenerate,
# near-singular tail; the 1-SE rule then lands in the stable region (for the
# augsynth Kansas study, the outcome-scale penalty lambda ~ 0.075).
RESIDUALIZE_COND_MAX = 4.0e2


def simplex_qp(B: np.ndarray, A: np.ndarray, warm_start=None, *,
               trace=None) -> np.ndarray:
    """Exact simplex SCM weights: ``min ||A - B @ w||^2`` s.t. ``w >= 0``,
    ``sum w = 1``.

    Solved by the active-set method
    (:func:`mlsynth.utils.solvers.active_set.solve_simplex_qp`), compiled
    (:func:`mlsynth.utils.solvers.fastqp.solve`, the same
    weights and verdict bit for bit, about five times faster at 36 donors), which avoids
    cvxpy's per-call canonicalisation overhead in the hot conformal /
    market-selection loops and is warm-startable. Augmented SCM augments an
    *accurately solved* simplex SCM (augsynth uses quadprog), so the base is
    solved exactly here. Falls back to cvxpy if the active set fails to certify
    convergence (degenerate cycling), keeping the result no worse than before.

    For a large donor pool (``J >= ACCEL_MIN_DONORS``) with no caller-supplied
    warm start, ``solve_simplex_qp`` seeds itself with a Gram-collapsed FISTA
    warm start (:func:`mlsynth.utils.solvers.accelerate.fista_warm_start`) so the
    active set is certified from the right support instead of built up pivot by
    pivot -- up to ~20x faster on a few hundred donors, and faster than a general
    interior-point solver (CLARABEL) on the same problem. That seeding used to
    happen here, which made it a property of this entry point and not of the
    solver: of the thirteen call sites in the library, twelve never supplied a
    warm start, SDID's two simplex programs among them, so they went in cold. It
    now happens in the solver, so this function only chooses the fallback.

    Parameters
    ----------
    B : numpy.ndarray, shape (m, J)
        Donor matching matrix (``m`` matching rows, ``J`` donors).
    A : numpy.ndarray, shape (m,)
        Treated unit's matching vector.
    trace : callable, optional
        Called with each row of the active set's log
        (:data:`mlsynth.utils.solvers.active_set.TRACE_COLUMNS`). The cvxpy
        fallback, when taken, adds no rows. The weights do not depend on it.

    Returns
    -------
    numpy.ndarray, shape (J,)
    """
    from . import fastqp

    B = np.asarray(B, dtype=float)
    A = np.asarray(A, dtype=float).ravel()
    # The compiled loop takes contiguous arrays and hands others to the Python
    # solver, about three times slower on Prop 99. A slice of a panel can be
    # stored with gaps, so it is copied (ravel has already copied such a target).
    if not (B.flags.c_contiguous or B.flags.f_contiguous):
        B = B.copy(order="K")
    # The active set compiled, the library's weights and verdict bit for bit
    # (fastqp; tests/test_simplex_qp_compiled.py).
    w, info = fastqp.solve(B, A, warm_start=warm_start, return_info=True, trace=trace)
    if info["converged"]:
        return w
    return _simplex_qp_cvxpy(B, A, reason=info.get("kkt_error"))


#: Solver statuses the fallback accepts as an optimum; "optimal_inaccurate" is
#: not one of them.
_CVXPY_OPTIMAL = ("optimal",)

#: Each fallback solver runs at tight tolerances. At its defaults CLARABEL
#: stopped at an interior point whose zero weights read 1e-10 to 4e-9, and the
#: certificate scored it 8.7e-4.
_CVXPY_TOLERANCES = {
    "CLARABEL": dict(tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12),
    "SCS": dict(eps_abs=1e-10, eps_rel=1e-10, max_iters=200_000),
}

#: A clip of a negative weight up to this size is the rounding of an interior-
#: point solver's feasibility tolerance and not a repair (rule 4); a larger one
#: is reported (rule 8).
_CLIP_ROUNDING = 1e-8


def _simplex_qp_cvxpy(B: np.ndarray, A: np.ndarray, reason=None) -> np.ndarray:
    """The simplex QP by cvxpy, when the active set did not certify its answer.

    CLARABEL first and SCS second, each on unit-scale data in difference form
    (the program :func:`active_set.solve_simplex_qp` solves), and each read by
    its status: a solver that does not report an optimum, or raises, has not
    returned one (``agents_solvers.md``, rule 1), and the next is tried. With no
    optimum from either, the fit raises. Non-finite data is refused before any
    solver sees it: a NaN or Inf leaves the active set uncertified, and what a
    solver then does with it differs by version. Every use of this path, the clip of any negative weight beyond the
    solvers' rounding, and the certificate of the point returned are reported
    in one :class:`SimplexFallbackWarning` (rule 8).
    """
    import cvxpy as cp

    from .active_set import _unit_problem, simplex_kkt_error

    B = np.asarray(B, dtype=float)
    A = np.asarray(A, dtype=float).ravel()
    if not (np.all(np.isfinite(B)) and np.all(np.isfinite(A))):
        raise MlsynthDataError(
            "simplex_qp: the design or the target contains NaN or Inf values; "
            "the base simplex weights are not defined.")
    D, _, _ = _unit_problem(B, A, None)
    w = cp.Variable(B.shape[1], nonneg=True)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(D @ w)), [cp.sum(w) == 1])
    tried = []
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            problem.solve(solver=solver, **_CVXPY_TOLERANCES[solver])
        except cp.error.SolverError as exc:
            tried.append(f"{solver}: raised {exc}")
            continue
        tried.append(f"{solver}: {problem.status}")
        if problem.status in _CVXPY_OPTIMAL and w.value is not None:
            break
    else:
        warnings.warn(SimplexFallbackWarning(
            "simplex_qp: the active set did not certify the base weights "
            f"(KKT error {reason}); the cvxpy fallback found no optimum "
            f"({'; '.join(tried)})."), stacklevel=3)
        raise MlsynthEstimationError(
            "simplex_qp: no solver returned an optimum for the base simplex "
            f"weights (status {'; '.join(tried)}).")
    raw = np.asarray(w.value, dtype=float).ravel()
    clipped = float(max(0.0, -raw.min()))
    weights = np.clip(raw, 0.0, None)
    total = weights.sum()
    weights = weights / total
    kkt = simplex_kkt_error(B, A, weights)
    repair = (f"; a negative weight of {clipped:.2e} was clipped to zero and the "
              f"weights renormalised from a sum of {total:.12g}"
              if clipped > _CLIP_ROUNDING else "")
    warnings.warn(SimplexFallbackWarning(
        "simplex_qp: the active set did not certify the base weights "
        f"(KKT error {reason}); solved by cvxpy ({'; '.join(tried)}), KKT error of "
        f"the returned weights {kkt:.2e}{repair}."), stacklevel=3)
    return weights


def solve_ridge(
    A: np.ndarray, B: np.ndarray, W: np.ndarray, lambda_: float
) -> np.ndarray:
    """Ridge augmentation to the base weights (augsynth/pysyncon ``solve_ridge``).

    Parameters
    ----------
    A : numpy.ndarray, shape (m,)
        Treated unit's (centered) matching vector.
    B : numpy.ndarray, shape (m, J)
        Donor (centered) matching matrix.
    W : numpy.ndarray, shape (J,)
        Base (simplex) SCM weights.
    lambda_ : float
        Ridge penalty.

    Returns
    -------
    numpy.ndarray, shape (J,)
        The additive ridge correction ``W_ridge``; the augmented weights are
        ``W + W_ridge``.
    """
    # Through B's thin SVD, as the grid path is, so the two agree to rounding.
    # Solving (B B^T + lambda I) X = B formed the Gram and squared the condition
    # number of B (agents_solvers.md, rule 6): against an exact rational solve
    # at the bottom of the CV grid (condition 1e8) it erred by 1.2e-6 to 1.5e-6
    # on a long and a short panel, where the SVD form errs by 7.2e-10 to
    # 8.5e-10 (#960).
    return solve_ridge_path(A, B, W, np.array([float(lambda_)]))[0]


def solve_ridge_path(
    A: np.ndarray, B: np.ndarray, W: np.ndarray, lambdas: np.ndarray
) -> np.ndarray:
    """Ridge corrections for a whole lambda grid from one matrix factorization.

    Equal to ``np.vstack([solve_ridge(A, B, W, lam) for lam in lambdas])``,
    from a single factorization. With the economy SVD ``B = U diag(S) V^T``
    (``r = min(m, J)`` components),

        inv(B B^T + lambda I) B = U diag(S / (S^2 + lambda)) V^T,

    so ``M @ inv(...) @ B = (a * S / (S^2 + lambda)) @ V^T`` with ``a = M U``,
    in either shape. The SVD factors ``B`` itself, so it does not square its
    condition number the way ``B B^T`` does (``agents_solvers.md``, rule 6): the
    eigendecomposition of ``B B^T`` that served short panels (``m <= J``) erred
    by 3.5e-6 against an exact solve at the bottom of the CV grid, the SVD by
    8.5e-10 (#960). A rank-deficient ``B`` (collinear donors) has singular values
    at rounding, which the ``+ lambda`` in each denominator keeps finite.

    Parameters
    ----------
    A : numpy.ndarray, shape (m,)
        Treated unit's (centered) matching vector.
    B : numpy.ndarray, shape (m, J)
        Donor (centered) matching matrix.
    W : numpy.ndarray, shape (J,)
        Base (simplex) SCM weights.
    lambdas : numpy.ndarray, shape (L,)
        Candidate ridge penalties.

    Returns
    -------
    numpy.ndarray, shape (L, J)
        Row ``i`` is the additive ridge correction for ``lambdas[i]``.
    """
    A = np.asarray(A, dtype=float).ravel()
    B = np.asarray(B, dtype=float)
    W = np.asarray(W, dtype=float).ravel()
    lambdas = np.asarray(lambdas, dtype=float).ravel()
    M = A - B @ W                                           # (m,)
    U, S, Vt = np.linalg.svd(B, full_matrices=False)       # U (m,r) S (r,) Vt (r,J)
    a = M @ U                                               # (r,)
    scale = (a[None, :] * S[None, :]) / (S[None, :] ** 2 + lambdas[:, None])
    return scale @ Vt                                       # (L, J)


def generate_lambdas(
    X: np.ndarray, lambda_min_ratio: float = 1e-8, n_lambda: int = 20
) -> np.ndarray:
    """A singular-value-scaled geometric grid of ridge penalties.

    ``lambda_max`` is the squared largest singular value of the (centered) donor
    matrix ``X`` (augsynth ``get_lambda_max``); the grid descends geometrically
    to ``lambda_max * lambda_min_ratio``. Matches augsynth's ``create_lambda_list``
    (exponents ``0..n_lambda`` -> ``n_lambda + 1`` points), so the 1-SE grid
    choice reproduces augsynth.
    """
    X = np.asarray(X, dtype=float)
    sing = np.linalg.svd(X, compute_uv=False)
    lambda_max = float(sing[0]) ** 2.0
    scaler = lambda_min_ratio ** (1.0 / n_lambda)
    return lambda_max * (scaler ** np.arange(n_lambda + 1))


class _HoldoutSplitter:
    """Iterate over leave-``holdout_len``-out splits of the matching *rows*
    (pre-treatment periods). Mirrors augsynth's ``get_lambda_errors`` loop."""

    def __init__(self, B: np.ndarray, A: np.ndarray, holdout_len: int = 1) -> None:
        if B.shape[0] != A.shape[0]:
            raise ValueError("B and A must have the same number of rows.")
        if holdout_len < 1:
            raise ValueError("holdout_len must be at least 1.")
        if holdout_len >= B.shape[0]:
            raise ValueError("holdout_len must be less than the number of rows.")
        self.B = B
        self.A = A
        self.holdout_len = holdout_len

    def __iter__(self):
        m = self.B.shape[0]
        # ``range(m - holdout_len)``, NOT ``m - holdout_len + 1``: augsynth's
        # ``get_lambda_errors`` loops ``i in 1:(ncol(X_c) - holdout_length)`` and
        # sizes its error matrix to match, so the LAST window is never held out.
        # One extra fold sounds harmless and is not: the final pre-period is the
        # one adjacent to treatment, and on a panel where it is atypical its
        # error dominates the mean. On the Song et al. PM2.5 cell that fold
        # carries ~9x the mean error of the other 24 and moved the selected
        # penalty from augsynth's 28.52 to 11.35.
        for idx in range(m - self.holdout_len):
            hold = slice(idx, idx + self.holdout_len)
            keep = np.ones(m, dtype=bool)
            keep[hold] = False
            yield self.B[keep], self.B[hold], self.A[keep], self.A[hold]


#: Longest panel whose held-out ridge errors come from one full SVD. The
#: closed form holds an ``m x m`` orthogonal factor (128 MiB at this size);
#: longer panels take the per-fold form, which factors each fold's rows.
_CV_CLOSED_MAX_ROWS = 4096


def _cv_fold_weights(base_weights_fn, B, A, *, holdout_len, warm_start_base):
    """Refit the base weights on every fold of augsynth's ``get_lambda_errors``.

    Returns a list of ``(hold, W)``: ``hold`` is the first held-out row (the
    fold holds out rows ``hold .. hold + holdout_len - 1``) and ``W`` the base
    weights fitted on the other rows. There are ``m - holdout_len`` folds (see
    :class:`_HoldoutSplitter`), so ``holdout_len`` is recoverable from the list.
    Each fold's solve is seeded with the previous fold's weights when the base
    solver takes ``warm_start`` and ``warm_start_base`` is set.
    """
    accepts_ws = False
    if warm_start_base:
        try:
            accepts_ws = "warm_start" in inspect.signature(base_weights_fn).parameters
        except (TypeError, ValueError):       # builtins / un-inspectable callables
            accepts_ws = False
    folds = []
    prev_W = None
    for hold, (B_t, _, A_t, _) in enumerate(
            _HoldoutSplitter(B, A, holdout_len=holdout_len)):
        if accepts_ws and prev_W is not None and prev_W.shape[0] == B_t.shape[1]:
            W = base_weights_fn(B_t, A_t, warm_start=prev_W)
        else:
            W = base_weights_fn(B_t, A_t)
        prev_W = np.asarray(W, dtype=float).ravel()
        folds.append((hold, prev_W))
    return folds


def _held_out_errors_per_fold(B, A, folds, lambdas):
    """Squared held-out errors, ``(n_folds, L)``, refitting the ridge per fold.

    The general form: any holdout length, any penalty including zero. Each fold
    factors its own training rows (:func:`solve_ridge_path`).
    """
    m = B.shape[0]
    h = m - len(folds)                        # the splitter makes m - h folds
    res = []
    for hold, W in folds:
        keep = np.ones(m, dtype=bool)
        keep[hold:hold + h] = False
        B_t, B_v, A_t, A_v = B[keep], B[hold:hold + h], A[keep], A[hold:hold + h]
        W_aug = W[None, :] + solve_ridge_path(A_t, B_t, W, lambdas)   # (L, J)
        resid = A_v[None, :] - W_aug @ B_v.T                          # (L, h)
        res.append(np.sum(resid ** 2, axis=1))                        # (L,)
    return np.asarray(res, dtype=float)


def _held_out_errors_closed(B, A, folds, lambdas):
    """Squared held-out errors, ``(n_folds, L)``, from one SVD of the whole ``B``.

    One period is held out per fold and every penalty is positive. Fold ``v``
    fits the ridge correction to the base residual ``r = A - B W_v`` on the
    rows other than ``v``, so its held-out error is the ridge leave-one-out
    prediction error of ``r``. With the hat matrix
    ``H = B (B'B + lambda I)^{-1} B'`` of the full matrix,

        r_v - b_v' beta_(-v) = (r_v - (H r)_v) / (1 - H_vv),

    the PRESS identity. Golub and Van Loan, Matrix Computations, 4th ed.
    (2013), section 6.1.4, p. 308, give it for exactly this problem, ridge
    regression ``min ||Ax - b||^2 + lambda ||x||^2`` with no intercept: eq.
    (6.1.16) updates the full fit to the fit without row k, (6.1.17) is the
    held-out residual above, and (6.1.19) its form through the SVD of A, under
    the stated condition ``lambda > 0``. (The printed (6.1.19) leads its
    numerator with ``(U'b)_k``; (6.1.17) gives ``b_k``, the residual's own
    component, which is what is computed here. They attribute the procedure to
    Golub, Heath and Wahba (1979), not read.) Cheng, Garrick and Fernando
    (2017), "Efficient strategies for leave-one-out cross validation for
    genomic best linear unbiased prediction", J. Anim. Sci. Biotechnol. 8:38,
    doi:10.1186/s40104-017-0164-6, derive the same residual on p. 2 for the
    mixed model equations ``(X*'X* + D lambda) beta* = X*'y``: eq. (3) is the
    fit without row j, eq. (4) its inverse as a rank-one downdate of the full
    one (the matrix inversion lemma), eqs. (5)-(6) the residual. Their
    ``X* = [1 X]`` carries an unpenalised mean (``D`` has a leading 0); without
    it, ``X* = B`` and ``D = I``, theirs is the problem here.

    It holds when the penalty does not depend on the held-out row and the
    response is fixed across the deletion, both true here: ``lambda`` is a grid
    point, and ``W_v`` was fitted once for fold ``v`` and enters the ridge as
    data. The downdate needs ``1 - H_vv > 0``, which ``lambda > 0`` gives
    (every eigenvalue of ``H`` is ``S^2 / (S^2 + lambda) < 1``). A zero penalty
    or a longer holdout goes to :func:`_held_out_errors_per_fold`.

    With the full SVD ``B = U diag(S) V'`` (``U`` is ``m x m``),
    ``I - H = U diag(f) U'`` with ``f_k = lambda / (S_k^2 + lambda)`` on the
    ``min(m, J)`` singular directions and ``f_k = 1`` on the complement of
    ``B``'s column space. So

        1 - H_vv      = sum_k U_vk^2 f_k,
        (r - H r)_v   = sum_k U_vk f_k (U'r)_k.

    The denominator is a sum of non-negative terms, so it carries no
    cancellation. Golub and Van Loan's (6.1.19) writes it as
    ``1 - sum_{k <= r} U_vk^2 S_k^2 / (S_k^2 + lambda)``, equal in exact
    arithmetic, which subtracts two numbers near 1 to get one near
    ``lambda / S^2`` wherever row v's leverage is near 1: on a panel with no
    more periods than donors, where the leverage is exactly 1, at the
    small-penalty end of the grid. It loses about ``u S_max^2 / lambda``
    relative: against exact rationals, 7.4e-8 at the default grid's floor
    (``lambda_min_ratio = 1e-8``) and 1.1e-3 at 1e-12, where the sum keeps
    1e-14. ``U'r`` is an orthogonal transform of a
    residual formed directly from the data, so nothing goes through ``B'B``.
    Against exact rational arithmetic on centred panels whose donors share a
    path up to 1e6 times their spread, the CV mean errs by 6.0e-10 relative,
    against 1.5e-8 for the per-fold form, beyond the rounding of ``r``
    itself, which both forms share (``tests/test_ridge_cv_closed_form.py``).

    One ``m x m`` factorization replaces ``m - 1`` factorizations of
    ``(m - 1) x J`` matrices; the per-fold cost drops to ``O(m^2)``.
    """
    m, J = B.shape
    # A full U without a full V on a wide panel: when m <= J the economy U is
    # already square, and when m > J the full V' is only J x J.
    U, S, _ = np.linalg.svd(B, full_matrices=m > J)
    hold = np.fromiter((h for h, _ in folds), dtype=np.intp, count=len(folds))
    W = np.stack([w for _, w in folds], axis=1)                    # (J, n)
    R = A[:, None] - B @ W                                         # (m, n)
    C = U.T @ R                                                    # (m, n)
    lam = lambdas[:, None]
    F = np.ones((lambdas.shape[0], m))                             # (L, m)
    F[:, :S.shape[0]] = lam / (S[None, :] ** 2 + lam)
    Uh = U[hold]                                                   # (n, m)
    num = (Uh * C.T) @ F.T                                         # (n, L)
    den = (Uh * Uh) @ F.T                                          # (n, L)
    return (num / den) ** 2


def cross_validate(
    base_weights_fn,
    X0: np.ndarray,
    X1: np.ndarray,
    lambdas: np.ndarray,
    holdout_len: int = 1,
    warm_start_base: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leave-one-period-out CV of the ridge penalty (augsynth ``get_lambda_errors``).

    For each holdout split, refit the base weights on the retained periods (via
    ``base_weights_fn(B_train, A_train)``), apply the ridge augmentation for each
    candidate lambda, and score the squared error on the held-out period(s).

    Parameters
    ----------
    base_weights_fn : callable
        ``(B, A) -> W`` base-weight solver (e.g. the simplex SCM fit), used to
        refit on each training fold.
    X0 : numpy.ndarray, shape (m, J)
        Centered donor matrix.
    X1 : numpy.ndarray, shape (m,)
        Centered treated vector.
    lambdas : numpy.ndarray
        Candidate ridge penalties.
    holdout_len : int, optional
        Block length held out each fold, by default ``1``.
    warm_start_base : bool, optional
        Seed each fold's base solve with the previous fold's weights when the
        base solver accepts a ``warm_start`` keyword (default ``True``). The
        leave-one-out folds are tiny perturbations of one another, so this
        roughly halves the active-set work; the base simplex objective is
        strictly convex under full column rank, so the optimum -- and thus the
        CV curve -- is unchanged. Set ``False`` for a cold refit each fold.

    Returns
    -------
    tuple of numpy.ndarray
        ``(lambdas, errors_mean, errors_se)`` -- the per-lambda mean CV error and
        its standard error across folds (``sd / sqrt(n_folds)``).
    """
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float).ravel()
    lambdas = np.asarray(lambdas, dtype=float).ravel()
    folds = _cv_fold_weights(base_weights_fn, X0, X1, holdout_len=holdout_len,
                             warm_start_base=warm_start_base)
    # The base weights have no closed form and are refitted per fold above; the
    # ridge part does (the PRESS identity, _held_out_errors_closed) when one
    # period is held out and every penalty is positive.
    if (holdout_len == 1 and lambdas.size and bool(np.all(lambdas > 0))
            and X0.shape[0] <= _CV_CLOSED_MAX_ROWS):
        arr = _held_out_errors_closed(X0, X1, folds, lambdas)
    else:
        arr = _held_out_errors_per_fold(X0, X1, folds, lambdas)
    n_folds = arr.shape[0]
    errors_mean = arr.mean(axis=0)
    # augsynth ``get_lambda_errors``: ``sd(x) / sqrt(length(x))`` over the folds.
    # R's ``sd`` is the SAMPLE standard deviation (n-1 denominator); numpy's
    # ``.std`` defaults to the population one, which made this too small by
    # ``sqrt((n-1)/n)``. It is not cosmetic: it feeds the 1-SE threshold in
    # :func:`best_lambda` directly, so it can change which penalty is selected.
    # With a single fold the sample sd is undefined -- R yields NA -- and a NaN
    # here would silently poison that threshold, so it degrades to zero, which
    # makes the 1-SE rule collapse to the plain minimum.
    ddof = 1 if n_folds > 1 else 0
    errors_se = arr.std(axis=0, ddof=ddof) / np.sqrt(n_folds)
    return lambdas, errors_mean, errors_se


def best_lambda(
    lambdas: np.ndarray,
    errors_mean: np.ndarray,
    errors_se: np.ndarray,
    min_1se: bool = True,
) -> float:
    """Select the ridge penalty from a CV curve (augsynth ``choose_lambda``).

    With ``min_1se`` (default), the *largest* lambda whose mean error is within
    one standard error of the minimum (the parsimonious 1-SE rule); otherwise the
    lambda at the outright minimum.
    """
    errors_mean = np.asarray(errors_mean, dtype=float)
    errors_se = np.asarray(errors_se, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)
    # A fold can leave a penalty with no finite error -- a near-singular ridge
    # solve, or a matching matrix with no rank left. Those penalties carry no
    # information about fit, so they take no part in the choice; comparing
    # against them makes the threshold NaN and selects nothing.
    finite = np.isfinite(errors_mean)
    if not finite.any():
        raise MlsynthEstimationError(
            "the ridge cross-validation curve is entirely non-finite, so no "
            "penalty can be selected. This happens when the centered donor "
            "matrix has no rank left -- a single donor, or donors identical to "
            "each other -- and the augmentation is zero for every penalty.")
    lambdas_f = lambdas[finite]
    mean_f = errors_mean[finite]
    se_f = errors_se[finite]
    if min_1se:
        threshold = mean_f.min() + se_f[int(mean_f.argmin())]
        return float(lambdas_f[mean_f <= threshold].max())
    return float(lambdas_f[int(mean_f.argmin())])


@dataclass
class RidgeAugmentResult:
    """Outcome of :func:`ridge_augment_weights`.

    Attributes
    ----------
    W : np.ndarray
        Augmented donor weights ``W_base + W_ridge`` (off the simplex in
        general).
    W_base : np.ndarray
        The base simplex SCM weights, before augmentation.
    W_ridge : np.ndarray
        The additive ridge correction.
    lambda_ : float
        Ridge penalty used.
    cv : dict or None
        Cross-validation curve (``lambdas``, ``errors_mean``, ``errors_se``)
        when lambda was selected by CV; ``None`` when a fixed lambda was given.
    """

    W: np.ndarray
    W_base: np.ndarray
    W_ridge: np.ndarray
    lambda_: float
    cv: Optional[Dict[str, Any]] = field(default=None)


def build_matching(
    y_pre: np.ndarray,
    Y0_pre: np.ndarray,
    Z0: Optional[np.ndarray] = None,
    z1: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the centered (and covariate-stacked) ASCM matching matrices.

    The outcomes are centered each period by their donor (control) mean
    (augsynth ``X_cent``). Auxiliary covariates, when supplied, are centered by
    their control mean, standardized to each have the centered-outcome standard
    deviation, and **stacked as extra matching rows** -- the parallel-inclusion
    default of augsynth (``residualize=FALSE``) / Ben-Michael et al. (2021) §6.

    Parameters
    ----------
    y_pre : np.ndarray, shape (T0,)
        Treated pre-treatment outcomes.
    Y0_pre : np.ndarray, shape (T0, J)
        Donor pre-treatment outcomes.
    Z0 : np.ndarray, optional, shape (J, K)
        Donor auxiliary covariates (``K`` covariates).
    z1 : np.ndarray, optional, shape (K,)
        Treated auxiliary covariates.

    Returns
    -------
    (B, A) : tuple of np.ndarray
        ``B`` shape ``(T0 [+K], J)`` donor matching matrix, ``A`` shape
        ``(T0 [+K],)`` treated matching vector.
    """
    y_pre = np.asarray(y_pre, dtype=float).ravel()
    Y0_pre = np.asarray(Y0_pre, dtype=float)
    mu = Y0_pre.mean(axis=1)
    B = Y0_pre - mu[:, None]          # centered donor matrix (T0, J)
    A = y_pre - mu                    # centered treated vector (T0,)

    if Z0 is not None and z1 is not None and np.asarray(Z0).size:
        Z0 = np.asarray(Z0, dtype=float)          # (J, K)
        z1 = np.asarray(z1, dtype=float).ravel()  # (K,)
        zmu = Z0.mean(axis=0)                      # control mean per covariate
        Z0c = Z0 - zmu[None, :]
        z1c = z1 - zmu
        sdx = float(B.std(ddof=1))                 # centered-outcome scale (scalar)
        sdz = Z0c.std(axis=0, ddof=1)              # per-covariate scale
        sdz = np.where(sdz < _EPS, 1.0, sdz)
        Z0n = sdx * Z0c / sdz                       # (J, K) standardized to outcome scale
        z1n = sdx * z1c / sdz                       # (K,)
        B = np.vstack([B, Z0n.T])                   # stack covariates as rows -> (T0+K, J)
        A = np.concatenate([A, z1n])                # (T0+K,)
    return B, A


def _residualized_matching(
    y_pre: np.ndarray, Y0_pre: np.ndarray, Z0: np.ndarray, z1: np.ndarray
):
    """augsynth ``residualize=TRUE``: regress the centered outcomes on the
    centered covariates (across units, per period) and match on the residuals,
    returning the residualized ``(B, A)`` and a closure that adds the covariate
    add-back to the residual-ASCM weights (``fit_ridgeaug_formatted`` lines
    79-98 and 135-140).
    """
    y_pre = np.asarray(y_pre, dtype=float).ravel()
    Y0_pre = np.asarray(Y0_pre, dtype=float)
    mu = Y0_pre.mean(axis=1)
    Xc = (Y0_pre - mu[:, None]).T                 # (J, T0) centered donor outcomes
    X1 = (y_pre - mu)[None, :]                     # (1, T0) centered treated
    Z0 = np.asarray(Z0, dtype=float)               # (J, K)
    z1 = np.asarray(z1, dtype=float).ravel()       # (K,)
    zmu = Z0.mean(axis=0)
    Zc = Z0 - zmu[None, :]                          # (J, K) centered by control mean
    z1c = z1 - zmu                                  # (K,)
    ZtZi = np.linalg.inv(Zc.T @ Zc)
    proj = ZtZi @ Zc.T @ Xc                         # (K, T0) regression coefficients
    resc = Xc - Zc @ proj                           # (J, T0) residualized donors
    rest = X1 - z1c[None, :] @ proj                 # (1, T0) residualized treated
    B, A = resc.T, rest.ravel()                     # (T0, J), (T0,)

    def add_back(W: np.ndarray) -> np.ndarray:
        return (z1c - Zc.T @ W) @ ZtZi @ Zc.T       # (J,) covariate-balance weights

    return B, A, add_back


def ridge_augment_weights(
    y_pre: np.ndarray,
    Y0_pre: np.ndarray,
    *,
    Z0: Optional[np.ndarray] = None,
    z1: Optional[np.ndarray] = None,
    residualize: bool = False,
    base_weights_fn=None,
    lambda_: Optional[float] = None,
    n_lambda: int = 20,
    lambda_min_ratio: float = 1e-8,
    holdout_length: int = 1,
    min_1se: bool = True,
    warm_start: Optional[np.ndarray] = None,
) -> RidgeAugmentResult:
    """Ridge-augment a simplex SCM fit on the pre-treatment outcomes.

    Centers the outcomes (each period minus its donor mean), optionally stacks
    standardized auxiliary covariates (augsynth's parallel-inclusion default),
    fits the base simplex SCM, selects the ridge penalty by leave-one-period-out
    CV when ``lambda_`` is ``None`` (augsynth's 1-SE rule by default), and
    returns the augmented weights. The base SCM (and each CV fold) is solved by
    ``base_weights_fn``; the default :func:`simplex_qp` is an exact QP, since
    Augmented SCM augments an accurately-solved simplex (augsynth uses quadprog).

    Parameters
    ----------
    y_pre : np.ndarray, shape (T0,)
        Treated pre-treatment outcomes.
    Y0_pre : np.ndarray, shape (T0, J)
        Donor pre-treatment outcomes.
    Z0 : np.ndarray, optional, shape (J, K)
        Donor auxiliary covariates; stacked into the matching matrix.
    z1 : np.ndarray, optional, shape (K,)
        Treated auxiliary covariates.
    base_weights_fn : callable, optional
        ``(B, A) -> W`` base-weight solver; defaults to :func:`simplex_qp`.
    lambda_ : float, optional
        Fixed ridge penalty; if ``None`` (default) it is chosen by CV.
    n_lambda, lambda_min_ratio, holdout_length, min_1se
        CV / grid hyper-parameters (augsynth defaults).
    """
    if base_weights_fn is None:
        base_weights_fn = simplex_qp

    has_cov = Z0 is not None and z1 is not None and np.asarray(Z0).size
    add_back = None
    cv: Optional[Dict[str, Any]] = None
    if residualize and has_cov:
        # Regress covariates out of the outcomes and match on the residuals;
        # the covariate balance is restored by an add-back on the final weights.
        B, A, add_back = _residualized_matching(y_pre, Y0_pre, Z0, z1)
        if lambda_ is None:
            # Conditioning guard. After residualizing out K covariates the
            # residual Gram ``B B^T`` is rank-deficient (T0 rows, rank <= J-K),
            # so for small lambda ``(B B^T + lambda I)`` is near-singular: the
            # ridge solve overfits and a CV on the residuals drifts to that
            # degenerate grid floor. Restrict the grid to penalties that keep
            # the ridge solve well-conditioned (cond <= RESIDUALIZE_COND_MAX),
            # then apply the usual leave-one-out CV / 1-SE rule on the rest.
            lambdas = generate_lambdas(B, lambda_min_ratio=lambda_min_ratio,
                                       n_lambda=n_lambda)
            ev_max = float(np.linalg.eigvalsh(B @ B.T)[-1])     # min eig ~ 0
            cond = (ev_max + lambdas) / lambdas
            keep = cond <= RESIDUALIZE_COND_MAX
            lambdas = lambdas[keep] if keep.any() else lambdas[:1]
            lambdas, mean, se = cross_validate(
                base_weights_fn, B, A, lambdas, holdout_len=holdout_length)
            lambda_ = best_lambda(lambdas, mean, se, min_1se=min_1se)
            cv = {"lambdas": lambdas, "errors_mean": mean, "errors_se": se}
    else:
        # Centered (and, with covariates, parallel-stacked) matching matrices.
        # The base simplex fit is invariant to the per-period centering
        # (sum w = 1), but the ridge correction is not.
        B, A = build_matching(y_pre, Y0_pre, Z0, z1)

    # Warm-start the base solve from a neighbouring fit (e.g. the previous
    # tau0 in a conformal grid sweep) when the base solver accepts it.
    if warm_start is not None:
        W_base = np.asarray(base_weights_fn(B, A, warm_start=warm_start),
                            dtype=float).ravel()
    else:
        W_base = np.asarray(base_weights_fn(B, A), dtype=float).ravel()

    if lambda_ is None:
        lambdas = generate_lambdas(B, lambda_min_ratio=lambda_min_ratio,
                                   n_lambda=n_lambda)
        if not np.any(lambdas > 0.0):
            # The centered matching matrix has no rank: augsynth centers each
            # period by the donor mean, so a single donor (or donors identical
            # to one another) leaves exactly zero. The ridge correction is then
            # zero for every penalty, so there is nothing to cross-validate and
            # the augmented fit is the base fit.
            lambda_ = 0.0
        else:
            lambdas, mean, se = cross_validate(
                base_weights_fn, B, A, lambdas, holdout_len=holdout_length
            )
            lambda_ = best_lambda(lambdas, mean, se, min_1se=min_1se)
            cv = {"lambdas": lambdas, "errors_mean": mean, "errors_se": se}

    if float(lambda_) == 0.0 and not np.any(np.asarray(B) != 0.0):
        W_ridge = np.zeros_like(W_base)   # no rank to correct on; see above
    else:
        W_ridge = solve_ridge(A, B, W_base, float(lambda_))
    W = W_base + W_ridge
    if add_back is not None:                 # residualize: restore covariate balance
        W = W + add_back(W)
    return RidgeAugmentResult(
        W=W, W_base=W_base, W_ridge=W_ridge,
        lambda_=float(lambda_), cv=cv,
    )
