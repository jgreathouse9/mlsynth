"""The two-step covariate adjustment of Kranz (2022), for any panel estimator.

An estimator that absorbs unit and time effects by construction (synthetic
difference-in-differences, a difference-in-differences on matched markets) has
no slot for other controls. Kranz's ``xsynthdid`` adds time-varying covariates
by adjusting the outcome before the estimator runs:

1. fit ``y ~ X | unit + time`` on the rows with no treatment;
2. keep the covariate coefficients only;
3. subtract ``X @ beta`` from the outcome on every row of the panel;
4. run the estimator on the adjusted outcome.

Three properties of the recipe, each with an alternative that looks plausible
and gives a different estimator:

* The regression is fit on untreated rows and applied to every row. Subtracting
  on the estimation rows alone would leave the treated observations unadjusted,
  and those are the ones the estimate depends on.
* Only the covariate coefficients are removed. The unit and time effects stay in
  the outcome, because the estimator that runs next handles them.
* ``add_mean`` defaults to ``False``, matching ``adjust.outcome.for.x``. Turning
  it on re-centres the adjusted outcome on the original mean. An estimator that
  absorbs a constant shift reports the same effect either way, on a different
  level.

The covariates must be ones the treatment cannot move (realized weather is the
standard case): subtracting the fitted effect of a variable the treatment
changed removes part of the treatment effect with it.

Reference: `skranz/xsynthdid <https://github.com/skranz/xsynthdid>`_,
``R/adjust_y.R``, function ``adjust.outcome.for.x``. Cross-validated against a
live run of it in ``mlsynth/tests/test_sdid_covariates.py``, at the fitted
coefficient and the adjusted outcome element by element, and tested on planted
panels in ``mlsynth/tests/test_covariate_adjustment.py``.

SDID was the first caller; :mod:`mlsynth.utils.sdid_helpers.covariates`
re-exports these names.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.sparse import csgraph

from ..exceptions import MlsynthDataError, MlsynthEstimationError

def _design_matrix(frame: pd.DataFrame, covariates: Sequence[str]) -> np.ndarray:
    """Numeric design matrix, expanding categoricals to dummies (no intercept).

    Mirrors ``model.matrix(~ x1 + x2)[, -1]``: a categorical covariate becomes
    ``k - 1`` indicator columns, so a factor control behaves the same way it
    does in the reference.
    """
    return _expand(frame, covariates)[0]


def _expand(frame: pd.DataFrame, covariates: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """The design matrix and the name of each of its columns."""
    if not len(covariates):
        return np.zeros((len(frame), 0)), []
    sub = frame.loc[:, list(covariates)]
    expanded = pd.get_dummies(sub, drop_first=True, dtype=float)
    return np.asarray(expanded.to_numpy(), dtype=float), [str(c) for c in expanded.columns]


#: A covariate has a slope to fit when the share of its variation that the
#: unit and time effects and the covariates before it leave unexplained,
#: ``sqrt(1 - R^2)``, is above the square root of the rounding unit: when
#: ``1 - R^2`` is above the rounding unit itself, that is, when ``R^2`` is
#: not 1 in double precision. Below it the within-transformed column is
#: rounding error and fewer than half the digits of a slope are determined.
_NO_SLOPE = float(np.sqrt(np.finfo(float).eps))


def _unexplained_share(X: np.ndarray, Xw: np.ndarray) -> np.ndarray:
    """``sqrt(1 - R^2)`` of each covariate, on the fixed effects and the covariates before it.

    ``X`` holds the covariates and ``Xw`` their within transforms. Column ``j``
    of ``Xw`` is the residual of covariate ``j`` on the unit and time effects;
    its residual on the columns before it is the ``j``-th diagonal entry of the
    triangular factor of ``Xw = QR``, by the construction of the factorization
    (Gram-Schmidt in exact arithmetic; Householder reflections here, which do
    not form ``Xw' Xw`` and so do not square its conditioning). Each column is
    divided by the norm of the covariate about its mean first, so the entry is
    a share of the covariate's own variation and has no units.

    A covariate that does not vary is given share 0: one whose norm about its
    mean is within one rounding unit of its own norm, which is a constant as
    stored, or a constant but for the last digit of a few entries. The
    centring is done twice, so that the rounding of the first mean, the same
    in every row, is removed by the second and is not counted as variation.

    The share of a covariate the effects explain entirely is rounding error,
    1e-16 to 5e-13 on the panels in the tests, against a rule at 1.5e-8. One
    condition bounds what the rule can see: the stored values round at one
    part in 4.5e15 of their level, and that rounding is variation the effects
    do not explain. A covariate whose level is more than about 1e8 times its
    variation is therefore fitted, to its rounding.
    """
    if X.shape[1] == 0:
        return np.zeros(0)
    centred = X - X.mean(axis=0)
    centred = centred - centred.mean(axis=0)
    scale = np.linalg.norm(centred, axis=0)
    varies = scale > np.finfo(float).eps * np.linalg.norm(X, axis=0)
    R = np.linalg.qr(Xw / np.where(varies, scale, 1.0), mode="r")
    return np.where(varies, np.abs(np.diag(R)), 0.0)


def _dense_codes(codes: np.ndarray) -> np.ndarray:
    """Relabel integer codes as ``0 .. levels - 1``, in order, without sorting the rows."""
    seen = np.bincount(codes) > 0
    return codes if seen.all() else (np.cumsum(seen) - 1)[codes]


class _WithinSolve:
    """The residual of a column on unit and period indicators, by one linear solve.

    Least squares of ``x`` on indicators for the two factors has the normal
    equations ``c_a alpha_a + sum_b N_ab tau_b = (sum of x over a)`` and
    ``sum_a N_ab alpha_a + c_b tau_b = (sum of x over b)``, with ``N_ab`` the
    number of rows in cell ``(a, b)`` and ``c`` the row counts. Solving the
    first for ``alpha`` and substituting (block elimination) leaves

        (diag(c_b) - N' diag(1 / c_a) N) tau = sums over b of (x - its a-mean),

    one equation for each level of ``b``, and the residual is ``x - tau_b``
    less its ``a``-means. The factor with more levels is the one eliminated, so
    the system has one row for each level of the smaller factor.

    The matrix is the Laplacian of the graph that joins two levels of ``b``
    when some level of ``a`` has rows in both. It is singular by one constant
    vector for each connected component, since a constant can move between
    ``alpha`` and ``tau`` within a component, and positive definite once one
    ``tau`` in each component is fixed at zero. The reduced system is factored
    by Cholesky, so no tolerance decides its rank.

    The components are read off the matrix where that is possible. A level of
    ``b`` that shares a level of ``a`` with every other level of ``b`` is
    joined to all of them, so the graph is one component: a row of the matrix
    with no zero in it. A unit observed in every period gives every row that
    form, and so does a period in which every unit is observed. Where no row
    is full, a graph search finds the components. Both fix the first level of
    each component, so on a panel of one component they factor the same
    system and return the same digits.

    The cell counts are held as a dense table, one entry for each unit and
    period, and the system is formed from it by one matrix product,
    ``2 n_a n_b^2`` flops (Golub and Van Loan, Matrix Computations, 4th ed.,
    2013, Table 1.1.2, p. 12). Formed from a sparse table, one level of ``a``
    at a time, it takes a multiply and an add for each pair of rows a level
    holds, ``2 sum_a c_a^2`` flops: as many on a full panel and half as many on
    one 70% full. The count does not decide between the two. A flop count
    "ignores subscripting, memory traffic, and other overheads" (the same
    book, p. 17), a sparse product pays for its index vectors and its
    scattered references to the result (sections 11.1.1 and 11.1.2, p. 599),
    and the dense product is a level-3 operation (section 1.1.17, p. 12).
    Each level of ``a`` with ``c`` rows fills a ``c`` by ``c`` block of the
    product (Roos, Terlaky and Vial, Interior Point Methods for Linear
    Optimization, revised ed., 2005, p. 410, for a dense column in the normal
    equations of a linear program), so on a panel most of whose cells are
    observed the product is full and a sparse format has no zeros to skip.
    The same book gives no rule for where the two cross: "it is unclear what
    threshold density should be used to separate dense and sparse structures"
    (p. 409). Timed here on one thread: 0.10 ms dense against 1.71 ms sparse
    at 120 units by 104 periods with a quarter of the units missing a quarter
    of the periods, 1.7 ms against 19.9 ms at 400 by 300 with 30% of the cells
    missing, and 1.5 ms against 1.6 ms at 400 by 300 with 89% missing, where
    the sparse form does one flop for every 75 of the dense one.

    On a balanced panel, every cell holding one row, ``N' diag(1 / c_a) N`` is
    a constant matrix and the solution is the ``b``-means of the ``a``-centred
    column: ``x_ab - mean_a - mean_b + mean``. That case is solved by the two
    centrings, without forming the system. ``closed_form`` set to False sends
    every panel through the system and the graph search; the tests compare
    the two on the panels they share.

    Each column is solved twice, the second time on the first residual. The
    first solve's rounding is at the size of the column's effects times the
    system's condition number and has the shape of an ``alpha`` plus a
    ``tau``; the second removes it at the size of the residual. The tests
    compare the result with exact rational arithmetic at levels up to 1e9,
    and on a panel whose periods are joined in a chain, where the system's
    condition number is in the hundreds.

    What a second solve cannot return is a digit the first centring rounded
    away: ``x`` less its ``a``-mean is stored to one rounding unit of the
    ``b``-effects left in it, entry by entry. A column whose effects are
    ``k`` times its residual keeps the residual to ``k`` rounding units, so at
    the rule that decides whether a covariate has a slope, ``k`` near 6.7e7,
    half the digits remain.
    """

    def __init__(self, unit_codes: np.ndarray, time_codes: np.ndarray, closed_form: bool = True) -> None:
        a, b = _dense_codes(unit_codes), _dense_codes(time_codes)
        if a.max() < b.max():
            a, b = b, a
        self.a, self.b = a, b
        na, nb = int(a.max()) + 1, int(b.max()) + 1
        cells = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb)
        self.count_a = cells.sum(axis=1).astype(float)
        self.count_b = cells.sum(axis=0).astype(float)
        self.factor = None
        #: Rank of the indicators: their number, less one for each connected component.
        self.rank = na + nb - 1
        if closed_form and cells.min() == 1 and cells.max() == 1:
            return
        shared = (cells.T / self.count_a) @ cells
        joined = shared > 0.0
        system = np.negative(shared, out=shared)
        system.flat[:: nb + 1] += self.count_b
        if closed_form and joined.all(axis=1).any():
            self.free = slice(1, nb)
            self.factor = linalg.cho_factor(system[1:, 1:], lower=True, overwrite_a=True, check_finite=False)
            return
        components, labels = csgraph.connected_components(joined, directed=False)
        self.rank = na + nb - components
        fixed = np.unique(labels, return_index=True)[1]
        self.free = np.setdiff1d(np.arange(nb), fixed)
        self.factor = linalg.cho_factor(system[np.ix_(self.free, self.free)], lower=True, check_finite=False)

    def _once(self, x: np.ndarray) -> np.ndarray:
        x = x - (np.bincount(self.a, weights=x) / self.count_a)[self.a]
        sums = np.bincount(self.b, weights=x)
        if self.factor is None:
            return x - (sums / self.count_b)[self.b]
        tau = np.zeros(len(sums))
        tau[self.free] = linalg.cho_solve(self.factor, sums[self.free], check_finite=False)
        x = x - tau[self.b]
        return x - (np.bincount(self.a, weights=x) / self.count_a)[self.a]

    def residual(self, x: np.ndarray) -> np.ndarray:
        return self._once(self._once(x))


def _absorb(values: np.ndarray, unit_codes: np.ndarray, time_codes: np.ndarray,
            n_units: int, n_times: int, closed_form: bool = True) -> np.ndarray:
    """Two-way within transformation: the residual on unit and period indicators.

    One sweep of unit means and period means is the answer only on a balanced
    panel. The rows this is applied to are often the untreated ones, every
    control unit for every period plus the treated units before treatment,
    which is unbalanced whenever there is a treated unit. The residual is
    solved for directly (:class:`_WithinSolve`), in closed form where the
    panel is balanced and by one factored system where it is not.

    ``values`` is a column or a matrix of columns; each column is solved on its
    own and the answer does not depend on the others. ``n_units`` and
    ``n_times`` are accepted for callers that pass them and are not used: the
    levels are read from the codes, which need not be dense. ``closed_form``
    set to False sends every panel through the general solve, for the tests
    that compare the two.
    """
    out = np.array(values, dtype=float, copy=True)
    if out.shape[0] == 0:
        return out
    solve = _WithinSolve(np.asarray(unit_codes), np.asarray(time_codes), closed_form)
    columns = out.reshape(out.shape[0], -1)
    for j in range(columns.shape[1]):
        columns[:, j] = solve.residual(columns[:, j])
    return out


def twfe_covariate_beta(
    frame: pd.DataFrame,
    outcome: str,
    covariates: Sequence[str],
    unit: str,
    time: str,
) -> np.ndarray:
    """Covariate coefficients from ``outcome ~ covariates | unit + time``.

    The fixed effects are absorbed, not estimated, so this returns only the
    ``len(covariates)`` slopes, which is all the adjustment uses.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows to fit on. Callers pass the untreated subset.
    outcome, unit, time : str
        Column names.
    covariates : sequence of str
        Covariate column names. Categorical columns are expanded to dummies.

    Returns
    -------
    numpy.ndarray
        Shape ``(k,)`` coefficients, in the order the design matrix expands to.

    Raises
    ------
    MlsynthDataError
        A named column is absent, the rows carry non-finite values, or a row
        has no unit or no time label.
    MlsynthEstimationError
        The rows leave fewer degrees of freedom than covariates once the unit
        and time effects are fitted, or a covariate has no slope to fit: the unit
        and time effects explain it entirely, or they and the covariates listed
        before it do (:func:`_require_a_slope_for_each`).
    """
    missing = [c for c in list(covariates) + [outcome, unit, time]
               if c not in frame.columns]
    if missing:
        raise MlsynthDataError(
            f"column(s) {missing} not in the panel; available: "
            f"{list(frame.columns)}")
    if frame.empty:
        raise MlsynthEstimationError(
            "no rows to estimate the covariate effect on.")

    X, names = _expand(frame, covariates)
    y = np.asarray(frame[outcome].to_numpy(), dtype=float)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise MlsynthDataError(
            "covariate adjustment needs a panel free of NaN/inf in the outcome "
            "and covariate columns.")
    u_codes = pd.factorize(frame[unit], sort=True)[0]
    t_codes = pd.factorize(frame[time], sort=True)[0]
    if u_codes.min() < 0 or t_codes.min() < 0:
        raise MlsynthDataError(
            f"covariate adjustment needs a {unit!r} and a {time!r} label on every row; "
            f"{int((u_codes < 0).sum())} row(s) have no unit and {int((t_codes < 0).sum())} no time.")
    solve = _WithinSolve(u_codes, t_codes)
    free = X.shape[0] - solve.rank
    if free < X.shape[1]:
        raise MlsynthEstimationError(
            f"covariate regression has {X.shape[0]} row(s), and the unit and time effects "
            f"take {solve.rank} of them, leaving {free} degree(s) of freedom for "
            f"{X.shape[1]} covariate(s); not enough to identify the slopes.")
    Xw = np.empty_like(X)
    for j in range(X.shape[1]):
        Xw[:, j] = solve.residual(X[:, j])
    yw = solve.residual(y)

    _require_a_slope_for_each(X, Xw, names)
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    return np.asarray(beta, dtype=float)


def _require_a_slope_for_each(X: np.ndarray, Xw: np.ndarray, names: Sequence[str]) -> None:
    """Raise, naming them, when a covariate has no slope to fit.

    Least squares on a rank-deficient within matrix returns a finite number of
    any size: the column of an absorbed covariate is rounding error, and the
    slope on it was 3.0e11, 6.9e11, -8.6e10 and -2.3e11 on four seeds of a
    12-unit, 20-period panel. The two cases are named apart. A covariate is
    *absorbed* when the unit and time effects alone explain it: it is constant,
    or varies only by unit, only by period, or as a sum of the two. It is
    *collinear* when the effects together with the covariates listed before it
    explain it. The rule is :data:`_NO_SLOPE` on :func:`_unexplained_share`.

    ``fixest``, which the reference implementation fits with, applies the same
    test to the pivots of the Cholesky factor of the within cross-product, in
    the covariate's own squared units (``collin.tol``, 1e-9 by default), and
    drops the variable; it stops when every variable is dropped. Here the test
    is on the share, so that it does not move with the covariate's units, and a
    covariate with no slope stops the fit, since the caller named it as a
    control and the adjusted outcome would be computed without it.
    """
    net = _unexplained_share(X, Xw)
    if np.all(net > _NO_SLOPE):
        return
    alone = np.array([_unexplained_share(X[:, [j]], Xw[:, [j]])[0] for j in range(X.shape[1])])
    absorbed = [names[j] for j in range(len(names)) if alone[j] <= _NO_SLOPE]
    collinear = [names[j] for j in range(len(names)) if alone[j] > _NO_SLOPE >= net[j]]
    parts = []
    if absorbed:
        parts.append(
            f"covariate(s) {absorbed} are explained entirely by the unit and time effects (each is "
            "constant, or varies only by unit, only by period, or as a sum of the two), so no slope "
            "can be fitted")
    if collinear:
        parts.append(
            f"covariate(s) {collinear} are collinear with the covariates listed before them once "
            "the unit and time effects are removed")
    raise MlsynthEstimationError("; ".join(parts) + ". Drop them from the adjustment.")


def adjust_outcome_for_covariates(
    panel: pd.DataFrame,
    unit: str,
    time: str,
    outcome: str,
    treat: str,
    covariates: Sequence[str],
    rows: Optional[Any] = None,
    add_mean: bool = False,
) -> np.ndarray:
    """Kranz's adjusted outcome, ready to hand to an estimator.

    Parameters
    ----------
    panel : pandas.DataFrame
        Balanced long panel.
    unit, time, outcome, treat : str
        Column names.
    covariates : sequence of str
        Time-varying controls.
    rows : optional
        Boolean mask, or the name of a boolean column, selecting the rows the
        covariate effect is estimated on. Defaults to every row with
        ``treat == 0`` -- which includes control units *during* the treatment
        period, matching ``adjust.outcome.for.x``.
    add_mean : bool, default False
        Add back the mean covariate effect, so the adjusted outcome keeps the
        original mean. Off by default, as in the reference. An estimator that
        absorbs a constant shift, as SDID and a difference-in-differences do,
        reports the same effect either way; only the level moves.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_rows,)`` adjusted outcome, aligned to ``panel``'s row order.

    Raises
    ------
    MlsynthDataError
        A named column is absent, or the data carry non-finite values.
    MlsynthEstimationError
        No untreated rows to estimate on, or a covariate has no slope to fit
        (see :func:`twfe_covariate_beta`).
    """
    for name in (unit, time, outcome, treat):
        if name not in panel.columns:
            raise MlsynthDataError(
                f"column {name!r} not in the panel; available: "
                f"{list(panel.columns)}")
    covariates = list(covariates)
    missing = [c for c in covariates if c not in panel.columns]
    if missing:
        raise MlsynthDataError(
            f"covariate column(s) {missing} not in the panel; available: "
            f"{list(panel.columns)}")

    if rows is None:
        mask = np.asarray(panel[treat].to_numpy(), dtype=float) == 0.0
    elif isinstance(rows, str):
        if rows not in panel.columns:
            raise MlsynthDataError(f"rows column {rows!r} not in the panel.")
        mask = np.asarray(panel[rows].to_numpy()).astype(bool)
    else:
        mask = np.asarray(rows).astype(bool)
        if mask.shape != (len(panel),):
            raise MlsynthDataError(
                f"rows mask has shape {mask.shape}; expected ({len(panel)},).")

    if not mask.any():
        raise MlsynthEstimationError(
            "the covariate effect is estimated on untreated rows and none "
            "remain; every row is marked treated.")

    beta = twfe_covariate_beta(panel.loc[mask], outcome, covariates, unit, time)

    # Fit on the untreated rows, project over ALL of them. Building the design
    # from the full panel (not the masked subset) also keeps dummy columns
    # aligned when a categorical level appears only in the treated rows.
    X_full = _design_matrix(panel, covariates)
    if X_full.shape[1] != beta.shape[0]:
        raise MlsynthEstimationError(
            f"covariate design has {X_full.shape[1]} column(s) on the full "
            f"panel but {beta.shape[0]} on the estimation rows; a categorical "
            "level is present in one and not the other.")
    x_effect = X_full @ beta

    y = np.asarray(panel[outcome].to_numpy(), dtype=float)
    adjusted = y - x_effect
    if add_mean:
        adjusted = adjusted + float(np.mean(x_effect))
    return adjusted
