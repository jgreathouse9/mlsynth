"""Original HCW best-subset panel data approach (Hsiao, Ching & Wan 2012).

The counterfactual for the treated unit is an *unrestricted* OLS regression
(with intercept) of its pre-treatment outcome on a **best-subset**-selected set
of control series (eq. 17), with no simplex / non-negativity constraint. The
subset is chosen in two steps (Section 5): for each model size the best subset
by residual sum of squares, then the size minimising a model-selection
criterion (AICc by default, also AIC / BIC). This is a direct port of the
``pampe`` R package (``leaps::regsubsets`` best-subset + AICc + ``lm`` with
intercept), and reproduces HCW (2012) Table XVI value-for-value.

Best-subset selection is combinatorial. Like ``pampe``'s ``nvmax`` argument, the
search ranges over model sizes up to ``nvmax`` (default: all controls); for a
large donor pool the caller must either cap ``nvmax`` or pre-restrict the pool
(as HCW did, limiting Hong Kong to ten candidate economies), otherwise a
translated error is raised pointing to the scalable ``fs`` / ``LASSO`` / ``l2``
variants.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from ....exceptions import MlsynthEstimationError

# Default cap on the number of branch-and-bound nodes explored. HCW's intended
# small pools (a few dozen donors) certify the optimum in far fewer; a large
# pool stops at the budget and returns the best incumbent with a valid
# optimality gap instead of refusing. ~200k nodes is a few seconds at worst.
_DEFAULT_NODE_BUDGET = 200_000

# Past this many donors the discrete first-order warm start is skipped: seeding
# every model size costs more than the pruning it would buy at that scale.
_WARMSTART_MAX_N = 128

_CRITERIA = ("AICc", "AIC", "BIC")

_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)
_LOG2 = float(np.log(2.0))

# A residual sum of squares is read off as the centred total minus what a
# subset explains, two terms of the total's size, each rounded. A result at or
# under this share of the total is the rounding of those terms.
_ZERO_RSS = 64.0 * _EPS


def _clean_rss(rss: float, tss: float) -> float:
    """``rss``, or zero when it is the rounding of the terms it came from.

    The search never forms a residual. It reads each subset's residual sum of
    squares from the cross-products as ``tss`` minus the explained sum of
    squares, where ``tss`` is the centred total of the treated series. For a
    subset that reproduces the series the two terms are equal and their
    computed difference is rounding of size ``eps * tss``, of either sign.
    :func:`info_criterion` returns minus infinity for a residual of zero or
    less, so without this rule the sign of that rounding decides whether the
    subset is an exact fit, and a change of unit flips the sign: with a
    treated series built as an exact combination of three donors and five
    pre-periods, the three were kept on 451 of 680 fits across units of
    ``1e-8`` to ``1e8``.

    A residual at most ``64 * eps * tss`` is returned as zero. That is a
    residual below ``1.2e-7`` of the treated series' own spread, in root mean
    square, which is also the resolution of a residual read from
    cross-products: forming them squares the range of the data, so a residual
    smaller than ``sqrt(eps)`` of the series cannot be told from zero here.
    Subsets that exact all score minus infinity and are not ranked against
    each other; the first one the search meets is returned.
    """
    return rss if rss > _ZERO_RSS * tss else 0.0


def info_criterion(rss: float, n: int, n_regressors: int, criterion: str) -> float:
    """Model-selection criterion for an OLS fit, in the ``pampe`` convention.

    Parameters
    ----------
    rss : float
        Residual sum of squares of the pre-period OLS fit.
    n : int
        Number of pre-treatment observations.
    n_regressors : int
        Number of regressors including the intercept (i.e. donors + 1).
    criterion : {"AICc", "AIC", "BIC"}
        Which criterion. ``pampe`` (and HCW Table XVI) count the error variance
        as a parameter, so the penalised parameter count is
        ``K = n_regressors + 1`` (donors + intercept + variance).

    Returns
    -------
    float
        The criterion value (lower is better). Uses the concentrated Gaussian
        form ``n * log(rss / n)`` (no ``n log 2*pi + n`` constant), matching the
        magnitudes HCW report (e.g. AICc = -171.771 for the Table XVI model).
    """
    if criterion not in _CRITERIA:
        raise MlsynthEstimationError(
            f"Unknown HCW criterion {criterion!r}; use one of {_CRITERIA}."
        )
    if rss <= 0 or n <= 0:
        return -np.inf
    K = n_regressors + 1                         # + error variance (pampe count)
    ll_term = n * np.log(rss / n)
    if criterion == "AIC":
        return float(ll_term + 2 * K)
    if criterion == "BIC":
        return float(ll_term + K * np.log(n))
    # AICc: the small-sample-corrected AIC.
    if n - K - 1 <= 0:                            # correction undefined; +inf
        return float("inf")
    return float(ll_term + 2 * K + 2 * K * (K + 1) / (n - K - 1))


def _rss(y: np.ndarray, Z: np.ndarray) -> float:
    """OLS residual sum of squares for design ``Z`` (intercept included)."""
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ coef
    return float(e @ e)


class _Working(NamedTuple):
    """The pre-period series the search and the refit are run on.

    ``stored = mean + len * 2**exp * working`` for each series, up to the
    rounding of the centring and of one division. ``y`` and the columns of
    ``X`` sum to zero and have length one, or are all zeros for a series that
    is a constant at the precision it is stored in. The unit of a series is
    kept in two parts, a length of moderate size and a binary exponent, so
    that it is representable for a series anywhere in the floating range.
    """

    y: np.ndarray            # (n,) working treated series
    X: np.ndarray            # (n, N) working donor series
    y_len: float             # centred length of the treated series / 2**y_exp
    y_exp: int               # binary exponent of the treated series' largest value
    x_len: np.ndarray        # (N,) the same two parts for each donor
    x_exp: np.ndarray
    y_mean: float            # pre-period mean of the stored treated series
    x_mean: np.ndarray       # (N,) pre-period mean of each stored donor
    constant: np.ndarray     # (N,) True where a donor is a constant


def _working_series(y_pre: np.ndarray, X_pre: np.ndarray) -> _Working:
    """Centre each pre-period series and scale it to length one.

    A regression with an intercept does not depend on the unit a series is
    recorded in: with the treated series multiplied by ``a`` and donor ``j`` by
    ``c_j``, every subset's residuals are multiplied by ``a``, its
    coefficients by ``a / c_j``, and the order of the subsets by an
    information criterion is the same. The arithmetic does depend on it.
    Cross-products of series in their stored units are of size ``c_j * c_l``,
    so a rank or pivot test on them compares numbers in different units, and
    they leave the floating-point range once a unit is near ``2**±512``. This
    function removes the units before a product is formed. For each series:

    1. Divide by the power of two just above its largest magnitude, so every
       value is below one. A power of two changes the exponent only, so the
       step is exact, and no square of a stored value is ever formed.
    2. Take differences from the first value, then subtract their mean. The
       first step is exact for a series near a level and turns a constant
       series into exact zeros (``0.1`` repeated has a mean that is not
       ``0.1``, and centring on that mean alone leaves its rounding behind).
    3. Call the series a constant when the length of the centred series is at
       most ``sqrt(n) * eps * max|x|``, and set it to zeros. Each stored value
       carries a rounding of up to ``eps / 2`` of itself, so a centred series
       that short is the rounding of its own values and is not a direction of
       the data. This is the numerical rank decision of Bjorck (Numerical
       Methods for Least Squares Problems, 1996, Definition 2.7.1,
       pp. 99-100): rank is relative to a tolerance set by the error in the
       data, here the rounding of the entries before centring.
    4. Divide the centred series by its length.

    Scaling the ``N`` columns of a matrix to equal length brings its
    condition number to within ``sqrt(N)`` of the smallest any column scaling
    reaches, and the condition number of their cross-product matrix, the
    matrix of correlations the search works on, to within ``N`` of the
    smallest any symmetric diagonal scaling reaches (van der Sluis, Numer.
    Math. 14 (1969) 14-23, Theorems 3.5(b) and 4.1, p. 19; in Bjorck 1996 the
    first is (1.4.30), p. 32, and in Higham, Accuracy and Stability of
    Numerical Algorithms, 2nd ed., 2002, they are Theorem 7.5, p. 125, and
    Corollary 7.6, p. 126). The tolerances of the search are then relative to
    columns of one size, which is what a relative tolerance needs to mean the
    same thing for every donor, and every quantity the search compares across
    donors (the order it visits them in, the supports its warm start tries)
    is a comparison of correlations.

    Every step is the same arithmetic on the same significands whatever
    power of two a series was multiplied by, so the working series, and with
    them the selected subset, the node count and the certificate, are
    identical bit for bit across such units. A unit that is not a power of two
    (dollars to cents) rounds each stored value and moves the working series
    in their last place; the search then finds the optimum of that panel, and
    visits the same nodes unless two donors tie to within that rounding.
    Scaling by a power of two alone would keep step 4 exact, and was measured
    first: it leaves the columns up to a factor of two apart, by amounts that
    depend on the unit, and a change from dollars to cents then changed the
    node count on 24 of 60 simulated panels and the subset a search stopped
    at eight nodes returns on 17.

    Raises
    ------
    MlsynthEstimationError
        If a pre-period value of the treated series or of a donor is NaN or
        infinite. A regression on such a value has no meaning, and the
        cross-products would carry it into every subset's score.
    """
    S = np.column_stack([y_pre, X_pre])
    if not np.isfinite(S).all():
        bad = np.flatnonzero(~np.isfinite(S).all(axis=0))
        names = ["the treated series" if j == 0 else f"donor {j - 1}" for j in bad]
        raise MlsynthEstimationError(
            "HCW needs finite pre-period values; found NaN or infinite values "
            f"in {', '.join(names)}."
        )
    n = S.shape[0]
    top = np.abs(S).max(axis=0, initial=0.0)
    raw_exp = np.frexp(top)[1]                   # top = f * 2**raw_exp, 1/2 <= f < 1
    S = np.ldexp(S, -raw_exp)
    top = np.ldexp(top, -raw_exp)
    first = S[:1].sum(axis=0)                    # the first row (zeros with no rows)
    S -= first
    mean_d = S.sum(axis=0) / max(n, 1)
    S -= mean_d
    length = np.sqrt(np.einsum("ij,ij->j", S, S))
    constant = length <= np.sqrt(n) * _EPS * top
    S[:, constant] = 0.0
    length[constant] = 1.0
    S /= length
    mean = np.ldexp(first + mean_d, raw_exp)
    return _Working(
        y=S[:, 0], X=S[:, 1:],
        y_len=float(length[0]), y_exp=int(raw_exp[0]),
        x_len=length[1:], x_exp=raw_exp[1:],
        y_mean=float(mean[0]), x_mean=mean[1:], constant=constant[1:],
    )


def _gram(y_pre: np.ndarray, X_pre: np.ndarray):
    """Pre-period cross-products of the centred series, for OLS-by-subset.

    The response and every donor are first centred on their own pre-period
    means, in two passes: the means, then the differences. With ``yc`` and
    ``Xc`` the centred series, returns ``(G, Zty, yty)`` for the design
    ``Z = [1, Xc]``: ``G = Z'Z`` (``(N+1, N+1)``), ``Zty = Z'yc`` (``(N+1,)``)
    and ``yty = yc'yc``. The constant keeps index 0 and donor ``j`` index
    ``j + 1``, the layout every consumer reads. Computed once; every subset's
    RSS then comes from a small submatrix solve, so the best-subset search
    costs no SVD and is independent of ``T0`` per subset.

    Every HCW model has an intercept, and a regression with an intercept has
    the same residuals on the centred series as on the raw ones, so each
    subset's RSS is the quantity it was. What changes is the arithmetic. On
    the raw series the entries of ``[1, X]'[1, X]`` are of size ``T0 * m**2``
    for a series at level ``m``, while the search compares sums of squares of
    size ``T0 * s**2`` for a standard deviation ``s``, and it reached them by
    subtraction: the sweep of the constant, ``y'y - b'G^+ b`` in
    :func:`_subset_rss`, and ``X'X - (X'1)(1'X)/n`` in :func:`_centered_gram`
    each cancel at the size of the level. Forming a cross-product squares the
    range of the data, and once the condition number of the design reaches
    ``u**-0.5`` (``u`` the unit roundoff) the computed product can be singular
    or indefinite (Higham, Accuracy and Stability of Numerical Algorithms, 2nd
    ed., 2002, section 20.4, pp. 386-387). For one donor, ``[1, x]`` has
    condition number ``(m**2 + s**2 + 1) / s``, which reaches ``u**-0.5`` near
    ``m = 14,000`` at ``s = 2``; more donors at a level reach it sooner.

    Centring in two passes before the products are formed removes the level
    from every one of them. Miller (Subset Selection in Regression, 2nd ed.,
    2002, section 2.1, pp. 11-13) writes the two routes as the sides of one
    identity, his equation (2.3). The left-hand side corrects the raw
    cross-products, ``sum(x_j * x_l) - sum(x_j) * sum(x_l) / n``, which is
    also the first stage of Gaussian elimination on the uncentred equations;
    the right-hand side sums the products of deviations from the means and
    "requires two passes through the data". In the single-precision
    regression Miller takes from Longley, the left-hand side kept 3.1 to 7.2
    accurate digits in the centred equations and the right-hand side 6.7 to
    7.2 (Table 2.1), and the coefficients solved from the left-hand side had
    no accurate digit in any of the seven. The gain holds only for
    regressions that include an intercept.

    The centred series sum to zero only up to the rounding of their means, so
    ``G[0, 1:]`` and ``Zty[0]`` hold those small sums and the constant column
    absorbs them: the fit is exact for any offset left in a centred series.
    """
    yc = y_pre - y_pre.mean()
    Xc = X_pre - X_pre.mean(axis=0)
    Z = np.column_stack([np.ones(len(yc)), Xc])
    return Z.T @ Z, Z.T @ yc, float(yc @ yc)


def _subset_rss(G: np.ndarray, Zty: np.ndarray, yty: float, cols) -> float:
    """RSS of OLS on the intercept + donor columns ``cols`` from the Gram.

    ``RSS = y'y - (Z_S'y)' (Z_S'Z_S)^{+} (Z_S'y)`` over the submatrix indexed by
    the intercept (column 0) and ``cols`` (shifted by +1), on the centred
    series :func:`_gram` forms, so ``y'y`` is the response's centred sum of
    squares and the difference does not cancel at the data's level. The solve
    goes through a symmetric eigendecomposition, dropping the near-null spectrum a collinear
    donor subset produces: solving the singular normal equations with ``lstsq``
    instead keeps a ~machine-epsilon direction and can return a garbage, even
    negative, RSS (platform-dependent). The eigen solve matches the full-rank
    direct solve and the min-norm fit on rank-deficient subsets alike; a result
    that is the rounding of ``y'y`` and the explained sum of squares is
    returned as zero (:func:`_clean_rss`).

    The rank tolerance is relative to the largest eigenvalue of the submatrix,
    so it means the same thing for every donor only when the columns are of
    one size. :func:`best_subset_select` hands over the cross-products of the
    working series (:func:`_working_series`), where each donor has length
    one and the constant a length of ``sqrt(n)``. On cross-products in
    the data's units a donor recorded in a unit ``1e8`` times smaller than
    another falls under the tolerance and is dropped.
    """
    idx = [0]
    idx.extend(c + 1 for c in cols)
    ii = np.asarray(idx)
    Gs = G[ii[:, None], ii]                     # the block, as np.ix_ gives it
    bs = Zty[idx]
    w, V = np.linalg.eigh(Gs)                     # Gs is symmetric PSD
    # Relative to the largest eigenvalue, with no floor: the constant's entry
    # is the number of periods, so that eigenvalue is at least that number.
    tol = max(Gs.shape) * _EPS * float(w[-1])
    inv_w = np.zeros_like(w)                       # pseudo-inverse: drop ~null dirs
    keep = w > tol
    inv_w[keep] = 1.0 / w[keep]
    sol = V @ (inv_w * (V.T @ bs))
    return _clean_rss(yty - float(bs @ sol), yty)


def _sweep(M: np.ndarray, k: int) -> None:
    """Symmetric Gauss-Jordan sweep of ``M`` on pivot ``k``, in place.

    The sweep operator (Goodnight 1979) is the Furnival-Wilson regression
    engine. Sweeping the intercept and a set of donor columns into the augmented
    cross-product matrix ``M = [1, X, y]'[1, X, y]`` (of the centred series; see
    :func:`_gram`) leaves, in the (y, y)
    diagonal, the residual sum of squares of regressing ``y`` on those columns.
    A depth-first search can therefore add a donor on the way down (this forward
    sweep) and remove it on the way back up (:func:`_unsweep`, the reverse
    sweep) in ``O(p^2)`` apiece, never re-solving an OLS from scratch. (Pivots
    must be non-degenerate; the caller skips any pivot whose diagonal has
    collapsed to zero, i.e. a donor collinear with the set already swept in.)

    Note the forward sweep is not its own inverse: applying it twice negates the
    pivot row and column, so removal must go through :func:`_unsweep`.
    """
    D = M[k, k]
    col = M[:, k].copy()
    row = M[k, :].copy()
    M -= np.outer(col, row) / D                  # a_ij - a_ik a_kj / a_kk
    M[k, :] = row / D                            # row k:  a_kj / a_kk
    M[:, k] = col / D                            # col k:  a_ik / a_kk
    M[k, k] = -1.0 / D                           # pivot:  -1 / a_kk


def _unsweep(M: np.ndarray, k: int) -> None:
    """Reverse sweep of ``M`` on pivot ``k``, in place: the inverse of :func:`_sweep`.

    Identical to the forward sweep except the pivot row and column are negated,
    which is exactly what undoes a prior :func:`_sweep` on the same pivot
    (``_sweep`` then ``_unsweep`` restores ``M`` to machine precision). This is
    how the search removes a donor when it backtracks.
    """
    D = M[k, k]
    col = M[:, k].copy()
    row = M[k, :].copy()
    M -= np.outer(col, row) / D
    M[k, :] = -row / D
    M[:, k] = -col / D
    M[k, k] = -1.0 / D


def _augmented(G: np.ndarray, Zty: np.ndarray, yty: float, N: int) -> np.ndarray:
    """Assemble the augmented cross-product matrix ``[1, X, y]'[1, X, y]``.

    ``X`` and ``y`` are the centred series of :func:`_gram`, so the sweep of
    the intercept changes the donor and response blocks only by the rounding
    of the means.

    Intercept at index 0, donors at 1..N, the response at N+1, so a donor with
    column index ``j`` lives at sweep index ``j + 1`` and the response diagonal
    ``M[N+1, N+1]`` holds the running RSS once the predictors are swept in.
    """
    M = np.empty((N + 2, N + 2))
    M[: N + 1, : N + 1] = G
    M[: N + 1, N + 1] = Zty
    M[N + 1, : N + 1] = Zty
    M[N + 1, N + 1] = yty
    return M


def _all_in_rss(M: np.ndarray, rem_idx: List[int], y_idx: int, cur_rss: float) -> float:
    """RSS of adding *every* remaining donor to the currently swept set.

    Given ``M`` swept on the intercept and the chosen donors, the un-swept block
    ``M[rem, rem]`` is the residual cross-product of the remaining donors and
    ``M[rem, y]`` their residual covariance with the response (Schur
    complements). Including all of them drops the RSS by the regression sum of
    squares ``M[y, rem] (M[rem, rem])^{+} M[rem, y]``. This is the smallest RSS
    any descendant subset can reach (RSS is monotone in the variable set), so it
    is the lower-bound ingredient for pruning. The symmetric-PSD eigen solve (as
    in :func:`_subset_rss`) drops the near-null spectrum of a rank-deficient
    remaining block, keeping the bound finite and non-negative.

    The tolerance is relative to the block's own largest eigenvalue and has no
    floor in the data's units. A floor of one made the test absolute for a
    block with eigenvalues under one: with every series in a unit ``2**-26``
    times smaller, each eigenvalue fell under it, no direction was kept, the
    bound equalled the node's own residual and the subtree holding the optimum
    was pruned. The largest eigenvalue is floored at zero, so a block that is
    rounding noise with no positive eigenvalue keeps nothing. Keeping a
    direction that is noise can only lower the value returned, and a lower
    value is still a bound.
    """
    if not rem_idx:
        return cur_rss
    ii = np.asarray(rem_idx)
    A = M[ii[:, None], ii]                       # the block, as np.ix_ gives it
    b = M[rem_idx, y_idx]
    w, V = np.linalg.eigh(A)
    tol = max(A.shape) * _EPS * max(float(w[-1]), 0.0)
    inv_w = np.zeros_like(w)
    keep = w > tol
    inv_w[keep] = 1.0 / w[keep]
    sol = V @ (inv_w * (V.T @ b))
    return max(cur_rss - float(b @ sol), 0.0)


def _resolve_nvmax(nvmax: Optional[int], N: int, T0: int) -> int:
    """Largest model size to search: bounded by donors and the OLS df."""
    cap = min(N, max(T0 - 2, 0))                 # need n > params for a fit
    if nvmax is None:
        return cap
    if nvmax < 1:
        raise MlsynthEstimationError("HCW nvmax must be a positive integer.")
    return min(nvmax, cap)


def best_subset_select(
    y: np.ndarray,
    X: np.ndarray,
    T0: int,
    *,
    criterion: str = "AICc",
    nvmax: Optional[int] = None,
    node_budget: Optional[int] = _DEFAULT_NODE_BUDGET,
    backend: str = "fw",
    stats: Optional[dict] = None,
) -> List[int]:
    """Best-subset donor selection by ``criterion`` (HCW Section 5 / ``pampe``).

    For every model size ``r = 1, ..., nvmax`` the subset of ``r`` donors with
    the smallest pre-period RSS is found, and the size (and subset) minimising
    ``criterion`` is returned. Size zero is not searched: HCW Section 5 selects
    among subsets of the controls, and pampe's ``regsubsets`` enumerates sizes
    ``1..nvmax``, so an intercept-only counterfactual -- the treated unit's own
    pre-period mean, extrapolated across the post window -- is not a candidate. The default ``backend="fw"`` is the exact
    Furnival-Wilson search; for a large pool it stops at ``node_budget`` and
    returns the best incumbent found with an optimality gap instead of refusing.
    ``backend="scip"`` selects the optional SCIP mixed-integer solver (requires
    ``pyscipopt``), which certifies the optimum at larger pool sizes. Pass a
    ``stats`` dict to receive the search diagnostics (node count / gap /
    certification).

    The answer does not depend on the level of the data: adding a constant to
    the response, to every donor, or a different one to each donor leaves
    every subset's residuals unchanged, and each series is centred before a
    cross-product is formed, so the search sees the same numbers.

    Nor does it depend on the unit each series is recorded in. The search runs
    on the working series of :func:`_working_series`, each centred and scaled
    to length one, so its tolerances compare columns of one size and no
    cross-product leaves the floating-point range. With a series multiplied
    by a power of two the working series are the same numbers, and the
    returned subset, the node count and the certificate are identical; with
    any other factor the stored values are rounded by the change of unit and
    the search finds the optimum of the rounded panel.
    ``incumbent_ic`` and ``lower_bound`` are reported in the unit of the
    treated series as it was passed: a criterion is ``n log(rss / n)`` plus a
    penalty, so the working value is moved by ``n log`` of the squared unit.
    ``stats["constant_donors"]`` lists the donors that are constant over the
    pre-period at the precision they are stored in; they explain nothing and
    are never fitted.

    Returns the selected donor column indices. The list is empty only when no
    size has a finite criterion: ``nvmax`` resolves to zero because
    ``T0 <= 2`` leaves no residual degrees of freedom, or the criterion is
    AICc and its correction is undefined at every size (``T0 <= 4``).
    """
    if criterion not in _CRITERIA:
        raise MlsynthEstimationError(
            f"Unknown HCW criterion {criterion!r}; use one of {_CRITERIA}."
        )
    y_pre = np.asarray(y, dtype=float)[:T0]
    X_pre = np.asarray(X, dtype=float)[:T0]
    return _select(
        _working_series(y_pre, X_pre), T0, criterion, nvmax, node_budget,
        backend, stats)


def _select(
    work: _Working,
    T0: int,
    criterion: str,
    nvmax: Optional[int],
    node_budget: Optional[int],
    backend: str,
    stats: Optional[dict],
) -> List[int]:
    """The search of :func:`best_subset_select` on working series already built.

    :func:`fit_hcw` builds the working series once and uses them for the
    search and for the refit.
    """
    N = work.X.shape[1]
    r_max = _resolve_nvmax(nvmax, N, T0)
    own = {} if stats is None else stats

    # Precompute the Gram sufficient statistics once, on the working series;
    # the Furnival-Wilson engine then reads each subset's RSS off a sweep of the
    # augmented cross-products, never re-solving an OLS from scratch.
    G, Zty, yty = _gram(work.y, work.X)

    if backend == "scip":
        try:
            from .scip import best_subset_scip
        except ImportError as exc:                # pyscipopt not installed
            raise MlsynthEstimationError(
                "The HCW 'scip' backend requires pyscipopt, which is not "
                "installed. Install it with 'pip install pyscipopt' (or "
                "'pip install mlsynth[scip]'), or use the default exact "
                "Furnival-Wilson backend (backend='fw')."
            ) from exc
        selected = best_subset_scip(G, Zty, yty, N, T0, r_max, criterion, stats=own)
    elif backend == "fw":
        selected = _best_subset_fw(
            G, Zty, yty, N, T0, r_max, criterion,
            node_budget=node_budget, _stats=own,
        )
    else:
        raise MlsynthEstimationError(
            f"Unknown HCW backend {backend!r}; use 'fw' or 'scip'."
        )

    # The search scored each subset on the working treated series, which is
    # the centred stored one divided by u = y_len * 2**y_exp: its residual
    # sums of squares are the stored ones divided by u**2, and n log(rss / n)
    # is lower by n log(u**2). An infinite criterion stays infinite.
    shift = 2.0 * T0 * (float(np.log(work.y_len)) + work.y_exp * _LOG2)
    for key in ("incumbent_ic", "lower_bound"):
        if key in own:
            own[key] = own[key] + shift
    own["constant_donors"] = np.flatnonzero(work.constant).tolist()
    return selected


def _best_subset_exhaustive(G, Zty, yty, N, n, r_max, criterion) -> List[int]:
    """Brute-force best subset: score every subset of size 1..``r_max``.

    The reference search -- correct by construction and the oracle that
    :func:`_best_subset_bnb` is validated against.
    """
    # The search starts at size one. HCW Section 5 selects among subsets of the
    # control units and pampe's ``regsubsets`` enumerates sizes 1..nvmax, so the
    # intercept-only model is not a candidate: a counterfactual built from the
    # treated unit's own pre-period mean uses no control at all.
    best_idx: List[int] = []
    best_ic = np.inf
    for r in range(1, r_max + 1):
        for combo in combinations(range(N), r):
            ic = info_criterion(_subset_rss(G, Zty, yty, combo), n, r + 1, criterion)
            if ic < best_ic:
                best_ic, best_idx = ic, list(combo)
    return best_idx


def _best_subset_bnb(G, Zty, yty, N, n, r_max, criterion) -> List[int]:
    """Best subset by branch-and-bound (Furnival-Wilson style pruning).

    Donors are ordered strongest-first (smallest univariate RSS) so the
    incumbent tightens early. At each node the criterion is lower-bounded over
    the whole subtree by the smallest achievable RSS (include *all* remaining
    donors -- RSS is monotone in the variable set) paired with the smallest
    feasible penalty (stop now); if that bound is no better than the incumbent,
    the subtree is pruned. The bound is a true lower bound, so the returned
    optimum is identical to :func:`_best_subset_exhaustive`.
    """
    uni = [_subset_rss(G, Zty, yty, (j,)) for j in range(N)]
    order = sorted(range(N), key=lambda j: uni[j])

    best = {"ic": info_criterion(_subset_rss(G, Zty, yty, ()), n, 1, criterion),
            "idx": []}

    def recurse(chosen: List[int], pos: int) -> None:
        k = len(chosen)
        if k >= 1:
            ic = info_criterion(_subset_rss(G, Zty, yty, chosen), n, k + 1, criterion)
            if ic < best["ic"]:
                best["ic"], best["idx"] = ic, list(chosen)
        if k >= r_max or pos >= N:
            return
        remaining = order[pos:]
        # Lower bound over the subtree: include every remaining donor (minimum
        # RSS) at the smallest feasible model size (minimum penalty).
        rss_lb = _subset_rss(G, Zty, yty, chosen + remaining)
        if info_criterion(rss_lb, n, max(k, 1) + 1, criterion) >= best["ic"]:
            return
        for p in range(pos, N):
            recurse(chosen + [order[p]], p + 1)

    recurse([], 0)
    return best["idx"]


def _centered_gram(G: np.ndarray, Zty: np.ndarray, yty: float, n: int):
    """Mean-centred donor cross-products ``(Sxx, Sxy, syy)`` from the Gram.

    Regressing ``y`` on ``[1, X_S]`` is equivalent to regressing the centred
    response on the centred donors, so the discrete first-order warm start works
    on ``Sxx = X'X - (X'1)(1'X)/n``, ``Sxy = X'y - (X'1)(1'y)/n`` and
    ``syy = y'y - (1'y)^2/n``. :func:`_gram` hands over the products of series
    that are already centred, so the sums ``X'1`` and ``1'y`` are the rounding
    of the means and each correction is far below the term it is taken from:
    nothing cancels here.
    """
    sx = G[0, 1:]                                # column sums of X (= 1'X)
    sy = float(Zty[0])                           # 1'y
    Sxx = G[1:, 1:] - np.outer(sx, sx) / n
    Sxy = Zty[1:] - sx * sy / n
    syy = yty - sy * sy / n
    return Sxx, Sxy, float(syy)


def _ls_on_support(Sxx: np.ndarray, Sxy: np.ndarray, support, N: int):
    """Least-squares coefficients on ``support`` (centred), and the explained SS.

    Returns ``(beta_full, explained)`` where ``beta_full`` is an ``N``-vector
    zero off the support and ``explained = Sxy_S' (Sxx_SS)^{-1} Sxy_S`` is the
    drop in centred RSS from fitting that support (larger is better). A least-
    norm solve covers a collinear support.
    """
    beta = np.zeros(N)
    support = list(support)
    if not support:
        return beta, 0.0
    ii = np.asarray(support)
    A = Sxx[ii[:, None], ii]                     # the block, as np.ix_ gives it
    b = Sxy[support]
    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    beta[support] = sol
    return beta, float(b @ sol)


def _discrete_first_order(
    Sxx: np.ndarray,
    Sxy: np.ndarray,
    k: int,
    L: float,
    *,
    restarts: int = 3,
    max_iter: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> List[int]:
    """Best-subset warm start by the Bertsimas-King-Mazumder (2016) method.

    Algorithm 1 of BKM: projected-gradient hard-thresholding for the
    cardinality-constrained least squares ``min ||y - X beta||^2`` s.t.
    ``||beta||_0 <= k``. From each start we iterate
    ``beta <- H_k(beta - (1/L) (Sxx beta - Sxy))`` -- a gradient step followed by
    the hard-threshold ``H_k`` (keep the ``k`` largest-magnitude entries) -- with
    a least-squares correction on the active set each step (the fully corrective
    variant, which converges in a few iterations). ``L`` must upper-bound the
    largest eigenvalue of ``Sxx``. Several starts (the univariate top-``k`` plus
    random supports) are tried and the support with the largest explained sum of
    squares is returned.

    This is a heuristic: the support need not be optimal. It only seeds the
    incumbent of the exact Furnival-Wilson search, which still certifies the true
    optimum -- so a good warm start prunes more, and a poor one costs nothing but
    correctness is never at risk.
    """
    N = Sxx.shape[0]
    k = min(k, N)
    if k <= 0:
        return []
    if rng is None:
        rng = np.random.default_rng(0)
    if not np.isfinite(L) or L <= 0:
        L = 1.0

    starts = [np.argsort(-np.abs(Sxy))[:k]]      # univariate top-k
    for _ in range(restarts):
        starts.append(rng.choice(N, size=k, replace=False))

    best_support: List[int] = []
    best_expl = -np.inf
    for s0 in starts:
        support = sorted({int(i) for i in s0})
        beta, _ = _ls_on_support(Sxx, Sxy, support, N)
        for _ in range(max_iter):
            grad = Sxx @ beta - Sxy
            c = beta - grad / L
            top = np.arange(N) if k >= N else np.argpartition(-np.abs(c), k - 1)[:k]
            new_support = sorted(int(i) for i in top)
            if new_support == support:
                break
            support = new_support
            beta, _ = _ls_on_support(Sxx, Sxy, support, N)
        _, expl = _ls_on_support(Sxx, Sxy, support, N)
        if expl > best_expl:
            best_expl, best_support = expl, support
    return best_support


def _best_subset_fw(
    G, Zty, yty, N, n, r_max, criterion,
    *,
    warm_start: bool = True,
    seed: int = 0,
    node_budget: Optional[int] = None,
    _stats: Optional[dict] = None,
) -> List[int]:
    """Best subset by the Furnival-Wilson leaps-and-bounds engine.

    The canonical ``leaps::regsubsets`` algorithm: a depth-first search over
    donor subsets driven by the sweep operator, so a donor's residual sum of
    squares is read off the swept augmented matrix in ``O(1)`` (after the
    ``O(p^2)`` descent sweep), not re-solved. Donors are ordered
    strongest-first so the incumbent tightens early. Each subtree is lower
    bounded by ``n log(rss_all_in / n) + penalty(k+1)`` -- the smallest RSS the
    subtree can reach (include every remaining donor) paired with the smallest
    penalty any descendant can carry (one more donor than the current node) --
    and pruned when that bound cannot beat the incumbent. The bound is a true
    lower bound on the information criterion, so the returned subset is identical
    to :func:`_best_subset_exhaustive`; the IC optimum is always the best-RSS
    subset at its own size, so this best-subset-then-criterion search returns it.

    With ``warm_start`` the incumbent is seeded from the Bertsimas-King-Mazumder
    discrete first-order method (:func:`_discrete_first_order`) at every size,
    which tightens the bound from the outset and prunes more subtrees. It can
    only lower the incumbent, never raise it, so the certified optimum is
    unchanged. (The seed is skipped past ``_WARMSTART_MAX_N`` donors, where its
    cost would outweigh the pruning it buys.)

    ``node_budget`` caps the number of explored nodes. If the search completes
    within it, the result is the certified optimum. If the budget is hit, the
    search stops early and returns the best incumbent found together with a
    valid lower bound -- the smallest subtree bound it never got to explore --
    so ``optimality_gap = incumbent - lower_bound`` certifies how far the
    returned subset can be from optimal (zero means provably optimal). ``_stats``
    (if given) receives ``nodes``, ``budget_hit``, ``lower_bound``,
    ``incumbent_ic``, ``optimality_gap`` and ``certified``.
    """
    M = _augmented(G, Zty, yty, N)
    y_idx = N + 1
    _sweep(M, 0)                                 # intercept always in
    tss = M[y_idx, y_idx]                         # intercept-only RSS

    # Strongest-first donor order by univariate (post-intercept) RSS reduction;
    # ``d0`` is each donor's standalone residual variance, the scale against
    # which a collapsed pivot signals collinearity with the swept set.
    d0 = np.array([M[j + 1, j + 1] for j in range(N)])
    red = np.array([
        (M[j + 1, y_idx] ** 2 / d0[j]) if d0[j] > 0.0 else 0.0
        for j in range(N)
    ])
    order = sorted(range(N), key=lambda j: red[j], reverse=True)

    # Size zero is excluded from the search; see ``_best_subset_exhaustive``.
    # ``best_rss[0] = tss`` below still records the intercept-only residual
    # sum of squares, which the branch bounds are computed against.
    best_ic = [np.inf]
    best_idx: List[int] = []
    best_rss = np.full(r_max + 1, np.inf)
    best_rss[0] = tss

    if warm_start and r_max >= 1 and N <= _WARMSTART_MAX_N:
        Sxx, Sxy, _ = _centered_gram(G, Zty, yty, n)
        L = float(np.linalg.eigvalsh(Sxx)[-1]) if N else 1.0
        rng = np.random.default_rng(seed)
        for k_size in range(1, r_max + 1):
            supp = _discrete_first_order(Sxx, Sxy, k_size, L, rng=rng)
            if not supp:                          # pragma: no cover - DFO returns
                continue                          # a non-empty support for k>=1
            rss = _subset_rss(G, Zty, yty, supp)
            ic = info_criterion(rss, n, len(supp) + 1, criterion)
            if ic < best_ic[0]:
                best_ic[0] = ic
                best_idx[:] = supp
            if rss < best_rss[len(supp)]:
                best_rss[len(supp)] = rss

    nodes = [0]
    budget_hit = [False]
    frontier_lb = [np.inf]

    def recurse(chosen: List[int], pos: int, k: int) -> None:
        nodes[0] += 1
        if k >= r_max or pos >= N:
            return
        cur_rss = M[y_idx, y_idx]
        rem_idx = [order[p] + 1 for p in range(pos, N)]
        rss_all = _clean_rss(_all_in_rss(M, rem_idx, y_idx, cur_rss), tss)
        # Lower bound over the subtree: descendants have size >= k+1, so pair the
        # all-in RSS with the (k+1)-donor penalty. Prune if it cannot improve.
        lb = info_criterion(rss_all, n, k + 2, criterion)
        if lb >= best_ic[0]:
            return
        # Over budget: leave this (un-prunable) subtree unexplored, but record its
        # lower bound so the reported gap stays a valid certificate.
        if node_budget is not None and nodes[0] >= node_budget:
            budget_hit[0] = True
            frontier_lb[0] = min(frontier_lb[0], lb)
            return
        for p in range(pos, N):
            d = order[p]
            idx = d + 1
            collinear = M[idx, idx] <= 1e-9 * d0[d]
            if not collinear:
                _sweep(M, idx)
            rss = _clean_rss(M[y_idx, y_idx], tss)
            k2 = k + 1
            ic = info_criterion(rss, n, k2 + 1, criterion)
            if ic < best_ic[0]:
                best_ic[0] = ic
                best_idx[:] = chosen + [d]
            if rss < best_rss[k2]:
                best_rss[k2] = rss
            recurse(chosen + [d], p + 1, k2)
            if not collinear:
                _unsweep(M, idx)                 # restore for the next branch

    recurse([], 0, 0)
    if budget_hit[0]:
        lower_bound = min(frontier_lb[0], best_ic[0])
    else:                                        # search completed -> optimum certified
        lower_bound = best_ic[0]
    gap = max(0.0, best_ic[0] - lower_bound)
    if _stats is not None:
        _stats.update(
            nodes=nodes[0],
            budget_hit=budget_hit[0],
            lower_bound=lower_bound,
            incumbent_ic=best_ic[0],
            optimality_gap=gap,
            certified=gap <= 1e-9,
        )
    return sorted(best_idx)


def fit_hcw(
    y: np.ndarray,
    X: np.ndarray,
    T0: int,
    *,
    criterion: str = "AICc",
    nvmax: Optional[int] = None,
    backend: str = "fw",
    select_stats: Optional[dict] = None,
) -> Tuple[List[int], np.ndarray, float, np.ndarray]:
    """HCW best-subset fit: select donors, refit OLS, extrapolate counterfactual.

    Returns ``(selected_indices, beta_full, intercept, counterfactual)`` where
    ``beta_full`` is an ``N``-vector with zeros off the selected support and the
    counterfactual is the OLS extrapolation ``X @ beta_full + intercept`` over
    all periods. ``backend`` selects the search engine ('fw' or 'scip'); pass a
    ``select_stats`` dict to receive the best-subset search diagnostics (node
    count, optimality gap, certification).

    The refit is least squares of the centred response on the centred selected
    donors, with the intercept recovered as ``mean(y) - mean(X_S) @ beta`` (the
    pre-period means). That is the regression on ``[1, X_S]`` in closed form
    for its constant, and it is the same fit at every level of the data. On
    the raw design the constant and a donor at level ``m`` with standard
    deviation ``s`` are nearly parallel: for one donor the ratio of the
    design's smallest to largest singular value is ``s / (m**2 + s**2 + 1)``,
    and it is smaller with several donors at a level. Below the cut ``lstsq``
    applies to that ratio (machine epsilon times the larger dimension) the
    direction is dropped and the fit returned is a different one.

    The same cut reads the units of the donors. In the data's units a donor
    recorded ``2**48`` times smaller than another selected donor has a column
    that far below the largest, falls under the cut and is not fitted. The
    refit therefore runs on the working series of :func:`_working_series`,
    where every selected column has length one, and each coefficient is
    carried back to the data's units by the ratio of the two units. The rank
    of the refit is decided on those
    scaled, centred columns, the matrix whose minimiser is reported. With a
    series multiplied by a power of two the coefficients, the intercept and
    the counterfactual are the stored ones in the new unit, bit for bit.

    Raises
    ------
    MlsynthEstimationError
        If a pre-period value is not finite, or if a coefficient in the data's
        units is outside the floating-point range (a treated series near
        ``2**600`` on donors near ``2**-600``).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    N = X.shape[1]
    if criterion not in _CRITERIA:
        raise MlsynthEstimationError(
            f"Unknown HCW criterion {criterion!r}; use one of {_CRITERIA}."
        )
    work = _working_series(y[:T0], X[:T0])
    selected = _select(
        work, T0, criterion, nvmax, _DEFAULT_NODE_BUDGET, backend, select_stats)

    beta_full = np.zeros(N)
    if not selected:                             # intercept-only counterfactual
        intercept_val = float(np.mean(y[:T0]))
        return [], beta_full, intercept_val, np.full(X.shape[0], intercept_val)

    coef_w, *_ = np.linalg.lstsq(work.X[:, selected], work.y, rcond=None)
    # Back to the data's units: a working coefficient multiplies a donor
    # divided by its unit to give the treated series divided by its own. The
    # ratio of the two lengths is of moderate size; the powers of two, which
    # carry the range, are applied exactly.
    coef = np.ldexp(coef_w * (work.y_len / work.x_len[selected]),
                    work.y_exp - work.x_exp[selected])
    lost = ~np.isfinite(coef) | ((coef_w != 0.0) & (np.abs(coef) < _TINY))
    if lost.any():
        raise MlsynthEstimationError(
            "An HCW coefficient is outside the floating-point range: the "
            "treated series and donor(s) "
            f"{[selected[i] for i in np.flatnonzero(lost)]} are recorded in "
            "units too far apart for their ratio to be a double. Rescale the "
            "treated series or those donors."
        )
    beta_full[selected] = coef
    intercept_val = work.y_mean - float(work.x_mean[selected] @ coef)
    counterfactual = X @ beta_full + intercept_val
    return selected, beta_full, intercept_val, counterfactual
