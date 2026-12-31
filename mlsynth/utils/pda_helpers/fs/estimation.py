"""Forward-selected PDA estimation (Shi & Huang 2023).

Greedy forward selection of control units: at each step add the donor whose
inclusion maximizes the pre-treatment OLS ``R^2`` (equivalently minimizes the
residual variance ``sigma^2 = mean(e^2)``). Selection **stops** as soon as the
modified information criterion

    IC(r) = log( sigma^2(U_r) ) + B * r,   B = log(log N) * log(T1) / T1

stops decreasing (the modified BIC that Shi & Huang, p. 520, take from Wang, Li
& Leng 2009, as the authors' ``fsPDA`` R package applies it), starting from the
intercept-only ``IC = log(var(y1))``.
The counterfactual is the OLS extrapolation on the selected set. This is a
direct port of ``est.fsPDA.R``.

Scoring the step without refitting
----------------------------------
Written as defined, each step refits OLS once per remaining donor and keeps the
smallest ``sigma^2``: ``N`` least-squares solves per step, and the run costs
``O(N T1 r^2)`` for ``r`` selected donors. The step's answer is available in one
matrix-vector product. Let ``r_vec = y1 - P y1`` be the pre-period residual on
the donors already selected (``P`` the projection onto their span, including the
constant when one is fitted) and ``z_j = x_j - P x_j`` donor ``j`` orthogonalised
against that span. Adding ``j`` drops the residual sum of squares by

    gain_j = (z_j' r_vec)^2 / ||z_j||^2 = (x_j' r_vec)^2 / ||z_j||^2,

the second equality because ``r_vec`` is already orthogonal to the selected
span. Minimising ``sigma^2`` over the pool is maximising ``gain_j`` over it, so
``Z' r_vec`` ranks every candidate at once and a rank-one downdate of ``Z``
carries the orthogonalisation into the next step. The cost per step falls to
``O(T1 N)``, and the donor pool no longer multiplies the number of solves.

The ranking is exact in exact arithmetic, so it decides the step; the step's
``sigma^2`` still comes from :func:`_ols_sigma2` on the winning design, which is
what the IC reads and what stops the search. Candidates whose scores sit within
rounding of the leader -- duplicated donors, a donor already inside the selected
span -- are all refit and compared the way the scan compares them, so the search
selects what the definition selects and stops where the definition stops.

The two part company only where the step has no answer to give. A donor pool can
contain donors that fit the pre-period identically -- exact duplicates, or a
pool of rank one, where every donor is a multiple of the same series -- and a
fit that has interpolated (``y1`` exactly in the donor span) puts every
remaining donor in that position, since the residual has fallen to ~1e-16 and
``log(sigma^2)`` keeps the search going. Inside such a set the scan's winner is
whichever candidate its least-squares solve rounded smallest, so reproducing it
means running the scan. What holds is that the two agree on the donors that
explain the outcome and on the counterfactual to machine precision: the members
of an equivalent set are interchangeable, and the extras an interpolating fit
collects carry coefficients at the 1e-16 level. How many extras it collects is
not a property of either rule -- once ``sigma^2`` is at 1e-31 the accept test
compares a ratio of rounding artefacts against ``exp(-B)``, so the step count
there follows the BLAS, for the scan as much as for this search.
Below ``_SHORTLIST_MAX`` equivalent donors the exact comparison settles the tie
the same way the scan settles it.

Fitting at a level, and in any units
------------------------------------
The search reads three things off a least-squares fit: the residual variance
the criterion compares at each step, the residual the next step's scores start
from, and the coefficients of the final fit. A regression with a constant has
the same slopes whatever level is added to the outcome and to each donor, and
any regression has the same fitted values whatever unit each donor is recorded
in. The design those fits are computed on has neither property unless it is
built to.

With a constant, the design ``[1, x_1 + L, ..., x_r + L]`` has one column of
length ``sqrt(T1)`` and ``r`` of length about ``L sqrt(T1)``. For one donor its
condition number is ``L**2 / sd(x)`` to leading order, the square of the
level: on panels of 10 donors and 18 pre-periods it is 2.5e12 at ``L = 1e6``
and 2.5e14 at ``L = 1e7``, where the least-squares routine's rank cutoff
(``eps * T1`` times the largest singular value) discards a direction the data
has. The residual variance then comes back wrong by factors up to 153 and the
search selects different donors on 60 of 60 panels. So the fit is not computed
there. When a constant is fitted,

1. the first pre-period row is subtracted from every row. A regression with a
   constant is unchanged by subtracting any fixed row from all of them, and for
   a level that was stored exactly these differences are the same
   floating-point numbers at every level, so the search that follows is the
   same computation bit for bit;
2. the pre-period mean of those differences is subtracted, which is the
   projection that removes the constant from the regression. The fits then
   have no constant column, and the constant is recovered in closed form as
   ``ybar - xbar' beta`` (the normal equation of the constant);
3. the counterfactual is formed as ``ybar + (x_t - xbar)' beta``, from the
   same differences, so the level enters once, in the final addition.

In either mode each donor's working column is divided, once, by the smallest
power of two above its length; every fit and every score of the search is
computed on those columns, and the coefficients of the final fit are scaled
back. A power of two changes no mantissa, so this is exact, and a donor
recorded in a unit that is a power of two times another gives the same search
bit for bit. Columns of equal length give a
condition number within a factor ``sqrt(r)`` of the best any column scaling can
give (van der Sluis, Numer. Math. 14 (1969) 14-23, Theorem 3.5(b), p. 19; for
any Holder norm in Higham, Accuracy and Stability of Numerical Algorithms, 2nd
ed., Theorem 7.5 and the remark after it, pp. 125-126); lengths that agree to
a factor of two, which is what powers of two leave, give it within
``2 sqrt(r)`` (van der Sluis, Th. 1.9 with Th. 1.14, pp. 15-16: a further
column scaling multiplies the largest singular value by at most its largest
factor and the smallest by at least its smallest factor). Unscaled, what a
change of one donor's
unit costs depends on the shape of the design: with 4 to 10 columns over 18
periods nothing, with one of 30 columns multiplied by 1e8 over 40 periods the
fitted values are off by 5.7e-8 of their norm, and with two columns 1e16 apart
the rank cutoff drops a direction on 40 of 40 draws. Scaled, the error is at
most 1.7e-14 over the same shapes.

A fit without a constant is a regression through the origin. It is not
invariant to a level, by definition, and its donors are used at the level
they were given.

Solves per step
---------------
An accepted step costs one solve per shortlisted candidate (one, away from
ties) and one for the accepted design, whose residual starts the next step's
scores and whose coefficients are the refit's when the search stops there. No
solve is repeated after the last step: the returned coefficients are those of
the last accepted design.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

# Width of the band below the leading score whose candidates are refit and
# compared exactly, as a fraction of the residual sum of squares the search
# started from. Scores this close are equal up to rounding, which is the regime
# where an argmax and the definitional scan can part company: exactly duplicated
# donors, or a donor lying in the span of those already selected.
_SHORTLIST_REL = 1e-9

# Ceiling on that shortlist. A pool of mutually collinear donors can put every
# remaining column within rounding of the leader; they fit the pre-period
# identically, so settling the first few by exact comparison is enough and the
# step keeps a bounded number of solves.
_SHORTLIST_MAX = 32

# A candidate whose orthogonalised norm has fallen this far below its starting
# norm lies in the span of the selected donors. It cannot lower the residual, and
# its score would be 0/0.
_RANK_TOL = 1e-12


def _column_scale(Z: np.ndarray) -> np.ndarray:
    """For each column of ``Z``, the smallest power of two above its length.

    Dividing a column by a power of two is exact, so the scaled columns carry
    the same digits as the given ones and have lengths in ``[1/2, 1)``. A
    column of zeros gets a scale of one.
    """
    Z = np.asarray(Z, dtype=float)
    length = np.sqrt(np.einsum("ij,ij->j", Z, Z))
    return np.ldexp(1.0, np.frexp(length)[1])


def _fit(y: np.ndarray, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Least squares of ``y`` on the columns of ``Z``: coefficients and residual.

    ``Z`` holds every regressor of the fit, already divided by
    :func:`_column_scale`, so the rank is decided on columns whose lengths
    agree to a factor of two (see the module docstring). When a constant is
    fitted the caller has removed it by centring ``y`` and ``Z``, so ``Z`` has
    no column of ones.
    """
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return coef, y - Z @ coef


def _ols_sigma2(y: np.ndarray, Z: np.ndarray) -> float:
    """Residual variance ``mean(e^2)`` of the fit :func:`_fit` computes."""
    return float(np.mean(_fit(y, Z)[1] ** 2))


def _working_series(
    y_pre: np.ndarray, X_pre: np.ndarray, intercept: bool,
) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """The outcome and donors every fit of the search is computed on.

    Returns ``(yw, Xw, y_origin, y_centre, x_origin, x_centre)`` with
    ``yw = (y_pre - y_origin) - y_centre`` and
    ``Xw = (X_pre - x_origin) - x_centre``.

    With a constant, the origin is the first pre-period row and the centre is
    the pre-period mean of the differences from it, so ``yw`` and ``Xw`` are
    the same floating-point numbers whatever stored level the series sit at, a
    donor that never varies is a column of exact zeros, and a regression of
    ``yw`` on columns of ``Xw`` needs no constant column. Without a constant
    the series are returned as given and every shift is zero.
    """
    N = X_pre.shape[1]
    if not intercept:
        return y_pre, X_pre, 0.0, 0.0, np.zeros(N), np.zeros(N)
    T0 = X_pre.shape[0]
    x_origin = np.array(X_pre[0], dtype=float) if T0 else np.zeros(N)
    y_origin = float(y_pre[0]) if T0 else 0.0
    Xw = X_pre - x_origin
    yw = y_pre - y_origin
    x_centre = Xw.mean(axis=0)
    y_centre = float(yw.mean())
    Xw -= x_centre
    yw -= y_centre
    return yw, Xw, y_origin, y_centre, x_origin, x_centre


def _shortlist(gain: np.ndarray, alive: np.ndarray, scale: float) -> List[int]:
    """Ascending indices of the leading candidates, ties included.

    Returns the donor maximising ``gain`` together with any live donor scoring
    within :data:`_SHORTLIST_REL` of it, capped at :data:`_SHORTLIST_MAX`. The
    band is measured against ``scale``, the residual sum of squares the search
    started from, so it stays an absolute width as the residual shrinks: once a
    fit approaches interpolation every remaining candidate falls inside it and
    the step is settled by exact comparison, which is where a ranking on
    rounding noise would otherwise decide it.
    """
    masked = np.where(alive, gain, -np.inf)
    order = np.argsort(-masked, kind="stable")          # ties keep index order
    best = masked[order[0]]
    cut = best - _SHORTLIST_REL * max(abs(best), scale)
    n_tied = int(np.count_nonzero(masked[order] >= cut))
    n_keep = max(1, min(n_tied, _SHORTLIST_MAX))
    return sorted(int(j) for j in order[:n_keep])


def forward_select(
    y: np.ndarray, X: np.ndarray, T0: int, intercept: bool = False,
) -> Tuple[List[int], np.ndarray, float, np.ndarray]:
    """Forward-select donors with the stop-on-increase IC rule, then refit OLS.

    Returns ``(selected_indices, beta_full, intercept, counterfactual)`` where
    ``beta_full`` is an ``N``-vector with zeros off the selected support.

    Selection is capped at ``T0 - 1 - intercept`` donors so the pre-period fit
    keeps a residual degree of freedom; see the comment on ``max_selected``.

    Parameters
    ----------
    intercept : bool, default False
        When ``False`` the donor regression is fit *without* a constant and the
        IC baseline is ``log(mean(y_pre**2))`` -- the paper's simulation
        convention (Shi & Huang 2023, ``simulation/FS.R``). This is the
        correctly-specified form for the factor DGP (mean-zero factors, no unit
        level shift) and yields valid test size. When ``True`` a constant is
        included and the baseline is ``log(var(y_pre))`` -- the released
        ``fsPDA`` R package convention (``est.fsPDA.R``), appropriate for panels
        with genuine level differences but size-distorting on centered data.
    """
    y_pre, X_pre = y[:T0], X[:T0]
    N = X.shape[1]
    B = np.log(np.log(max(N, 3))) * np.log(T0) / T0

    # The series every fit below is computed on: with a constant, differences
    # from the first pre-period row less their pre-period means, and a
    # regression on them has no constant column.
    yw, Xw, y_origin, y_centre, x_origin, x_centre = _working_series(
        y_pre, X_pre, intercept)
    IC = float(np.log(np.var(yw, ddof=1))) if intercept else float(np.log(np.mean(yw ** 2)))

    # Candidate donors orthogonalised against the selected span, and the current
    # residual. Fitting a constant means projecting out the vector of ones, which
    # is the centring already in the working series; the span grows by one
    # direction per accepted donor.
    scale = _column_scale(Xw)
    Xs = Xw / scale                       # every fit below is on these columns
    Z = Xs.copy()
    resid = np.array(yw, dtype=float, copy=True)
    coef = np.zeros(0)                    # of the accepted fit, in scaled units
    norm0 = np.einsum("ij,ij->j", Z, Z)
    norm = norm0.copy()
    rss0 = float(resid @ resid)

    selected: List[int] = []
    alive = np.ones(N, dtype=bool)
    # Leave at least one residual degree of freedom. The IC cannot enforce this
    # itself: it carries log(s2), which diverges to -inf as the fit approaches an
    # exact one, so every further donor keeps "improving" it and selection runs
    # to T0 -- T0 + 1 parameters once the intercept is counted. The resulting
    # residual variance is ~1e-31, which is the scale the Jiang et al. prediction
    # intervals studentize against.
    max_selected = max(0, T0 - 1 - int(intercept))
    for _ in range(max_selected):
        if not alive.any():
            break
        # Score every candidate at once. A donor inside the selected span keeps
        # its score at zero: it cannot lower the residual, and dividing by its
        # vanished norm would produce a NaN that could win the ranking. A donor
        # that never varied has ``norm0 == 0`` and fails the same test.
        usable = alive & (norm > _RANK_TOL * norm0)
        proj = Z.T @ resid
        gain = np.zeros(N)
        gain[usable] = proj[usable] ** 2 / norm[usable]

        best_j, best_s2 = None, np.inf
        for j in _shortlist(gain, alive, rss0):
            s2 = _ols_sigma2(yw, Xs[:, selected + [j]])
            if s2 < best_s2:
                best_s2, best_j = s2, j
        IC_new = np.log(best_s2) + B * (len(selected) + 1)
        if not IC_new < IC:               # stop at first non-improvement
            break

        IC = IC_new                       # accept and continue
        selected.append(best_j)
        alive[best_j] = False
        # Carry the exact residual forward, so the next step's scores start from
        # the fit the IC was computed on and no error accumulates along the path.
        # The coefficients of this solve are the refit's once selection stops.
        coef, resid = _fit(yw, Xs[:, selected])
        if norm[best_j] > 0.0:            # extend the span by the accepted donor
            q = Z[:, best_j] / np.sqrt(norm[best_j])
            Z -= np.outer(q, q @ Z)
            norm = np.einsum("ij,ij->j", Z, Z)

    if not selected:                          # degenerate: intercept-only / zero
        intercept_val = float(y_origin + y_centre) if intercept else 0.0
        beta_full = np.zeros(N)
        return [], beta_full, intercept_val, np.full(X.shape[0], intercept_val)

    coef = coef / scale[selected]             # back to the donors' own units
    beta_full = np.zeros(N)
    beta_full[selected] = coef
    if intercept:
        # The constant in closed form, ybar - xbar' beta, and the counterfactual
        # as ybar + (x_t - xbar)' beta from the same differences the fit used.
        y_level = y_origin + y_centre
        intercept_val = float(y_level - (x_origin[selected] + x_centre[selected]) @ coef)
        moved = (X[:, selected] - x_origin[selected]) - x_centre[selected]
        counterfactual = moved @ coef + y_level
    else:
        intercept_val = 0.0
        counterfactual = X @ beta_full + intercept_val
    return selected, beta_full, intercept_val, counterfactual
