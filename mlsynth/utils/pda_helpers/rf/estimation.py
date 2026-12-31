"""Random-forest donor selection for PDA (Liu, Long & Luo 2025).

The counterfactual is Hsiao, Ching & Wan's: an OLS regression of the treated
unit on a subset of controls over the pre-treatment window, extrapolated after
it. What this module supplies is the subset. A random forest grown on the
pre-treatment data ranks the controls by permutation importance, and a forward
search walks down that ranking, adding one control at a time and keeping the
prefix whose held-out mean squared error is smallest. The cost is ``2n`` forests
against the ``2^n`` subsets of the original best-subset search and the
``(n + 1/2) R - R^2/2`` of forward selection.

Three choices here are not the released code's, and each is named so the
released behaviour stays reachable.

Splitting. Section 2.2 divides the pre-treatment window into three disjoint
blocks in time order -- training, validation, testing -- citing Gu, Kelly and
Xiu (2020), on the grounds that preserving the ordering is what keeps future
data out of the validation set. ``split="temporal"`` does that and is the
default. The released ``RF.R`` takes a random 70/30 split of the pre-treatment
rows and has no validation block; ``split="random"`` reproduces it, and is what
the published estimates were computed with.

Tuning. With a validation block the number of trees, the depth and the number
of controls tried per split are chosen on it, as Section 2.2 Step 2 describes.
Under ``split="random"`` there is no validation block and nothing is tuned.

The cap. The released search runs the prefix length from 2 to ``n - 1`` with
nothing tying it to the pre-period length, while Assumption 3 of the paper
requires ``|U| / T1 -> 0``. When the search selects more controls than there are
pre-treatment periods the OLS fit interpolates the pre-period exactly, the
residual falls to rounding, and the long-run variance it is standardised by
collapses with it: measured over twenty seeds on the paper's own panels this
happens in 7 of 20 Brexit fits and 4 of 20 luxury-watch fits, returning test
statistics of -17.8 and -966336 with a p value of zero. ``k_max`` defaults to
``T0 - 2``, which leaves a residual degree of freedom; passing a larger value
reproduces the released search and sets ``cap_exceeds_pre_periods``.

Seeds. The selected set is a function of the random split and the forest, and on
the paper's panels it moves a great deal with the seed -- over twenty seeds the
luxury-watch ATE runs from -0.063 to -0.003 around a published -0.0266, and
across twenty Brexit seeds every one of the 167 controls is selected by some
seed. ``n_seeds`` re-runs the selection on consecutive seeds and reports the
spread as a diagnostic. The estimate stays the fit at ``seed``, so the estimator
remains a function of its arguments.

Levels and units. A regression tree splits on the order of a control's values
and predicts the mean outcome of a leaf, so in exact arithmetic a forest's
predictions, measured from the outcome's level, do not depend on the level a
series is stored at or on the unit it is measured in; the refit has a constant,
so its slopes do not either. scikit-learn's trees depend on both. The controls
are stored in single precision. The split criterion is the one-pass variance
``sum(y**2)/n - mean(y)**2``, which subtracts two numbers of the size of the
squared level to reach one of the size of the variance (the formula Higham,
Accuracy and Stability of Numerical Algorithms, 2nd ed., section 1.9,
pp. 11-12, shows cancelling). Two stopping tests are absolute: a node is a leaf
once its variance is at most ``2.2e-16``, and two values of a control within
``1e-7`` of each other are one value (scikit-learn 1.10, ``tree/_tree.pyx`` and
``tree/_partitioner.pxd``). On twelve panels of eight controls and twenty
pre-treatment periods the selection differed from its own at level zero on 8 at
a level of 1e6 and on all 12 at 1e8, and on 11 when every series was multiplied
by ``2**-30``.

So the forests are grown on working series (:func:`_working_series`): each
series is measured from its own first pre-treatment value, divided by the
largest such difference, and rounded to ``2**-22``. No level and no unit enters
a working series. For a level that was stored exactly and a unit that is a
power of two times another, the differences and their ratios are the same
floating-point numbers, so every forest, ranking and held-out error is the same
bit for bit. For any other level or unit the stored series are themselves
rounded differently, and the working series are the same unless that rounding
carries a value across a grid step.

The grid does three things. Every multiple of ``2**-22`` up to one is a
single-precision number, so scikit-learn's copy of a control is exact. Two
values of a control are equal or at least ``2**-22`` apart, which is above the
``1e-7`` threshold after its single-precision rounding, so the threshold
decides nothing. And a sum of the working outcome is exact in double precision
in any order, for up to ``2**31`` rows. The third decides the selection when
the pool is wide. With more controls than periods many candidate splits cut the
rows the same way; their scores are equal in exact arithmetic, and scikit-learn
keeps the first it tries. A tree adds the outcome on each side of a split in
the order of the control it splits on, so a sum that rounds differs by control
in its last digit, and that digit chose the split: the forest depended on the
digits the unit had left in the stored outcome. On the luxury-watch panel (87
controls, 35 pre-treatment periods) multiplying every series by 100 changed
the selected set on 5 of 5 seeds; on the working series it changes on none.

A control that takes one value over the pre-period is a column of exact zeros
and leaves the pool; no other control does, whatever its unit or level. (The
rule this replaces compared a control's standard deviation with ``1e-10`` times
the larger of the outcome's largest value and one, so a level of 1e12 or an
outcome in units ``2**34`` times the controls' emptied the pool.)

The refit (:func:`_ols`) removes the constant before it fits: the first
pre-treatment row is subtracted from the outcome and the selected controls,
then their pre-period means, and each centred column is divided by the smallest
power of two above its length. ``r`` columns of equal length give a condition
number within ``sqrt(r)`` of the least any column scaling reaches (van der
Sluis, Numer. Math. 14 (1969) 14-23, Theorem 3.5(b), p. 19; for any Holder norm
in Higham, Theorem 7.5, p. 125), and scaling them again by factors that agree
to a factor of two, which is what the powers of two leave, moves it by at most
two (van der Sluis, Th. 1.9 with Th. 1.14, pp. 15-16, applied to the largest
and to the smallest singular value), so these columns are within
``2 sqrt(r)``. The design ``[1, X]`` as stored has a condition number that
grows with the square of the level, and from a level of 1e7 the least-squares
routine's rank cutoff dropped a direction the data has. The counterfactual is
formed from the same differences, ``ybar + (x_t - xbar)' beta``, and the
outcome's level is added last, in one rounded addition.
"""

from __future__ import annotations

from math import isqrt
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ....exceptions import MlsynthConfigError, MlsynthDataError

# Smallest pre-treatment window a three-block split can be formed from: one
# period in each block, plus the two the OLS fit needs.
_MIN_T0 = 6
# Binary places the working series keep. The step, 2**-22, is the coarsest
# power of two that does three things at once: every multiple of it up to one
# is a single-precision number, so scikit-learn's copy of a control is exact;
# it is above the 1e-7 within which scikit-learn takes two values of a control
# for one, after that sum is rounded to single precision (at most 1.3e-7); and
# sums of up to 2**31 working values are exact in double precision.
_GRID_BITS = 22



def _power_of_two_above(size: np.ndarray) -> np.ndarray:
    """The smallest power of two above each entry of ``size``; one for a zero.

    Dividing by a power of two is exact, so a series divided by this scale
    carries the same digits as the given one and its largest entry in size
    lies in ``[1/2, 1)``.
    """
    return np.ldexp(1.0, np.frexp(np.asarray(size, dtype=float))[1])


def _column_scale(Z: np.ndarray) -> np.ndarray:
    """For each column of ``Z``, the smallest power of two above its length.

    The length is taken after the column is divided by the power of two above
    its largest entry, so the squares stay in range whatever the unit. A column
    of zeros gets a scale of one.
    """
    top = _power_of_two_above(np.abs(Z).max(axis=0))
    U = Z / top
    return top * _power_of_two_above(np.sqrt(np.einsum("ij,ij->j", U, U)))


def _working_series(y_pre: np.ndarray, X_pre: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """The pre-period outcome and controls in the units the forests are grown in.

    Each series is measured from its own first pre-treatment value, divided by
    the largest such difference, and rounded to ``2**-_GRID_BITS``. No level
    and no unit enters the result: for a level that was stored exactly and a
    unit that is a power of two times another the returned arrays are the same
    floating-point numbers, and for any other level or unit they are the same
    unless the rounding of the stored series carries a value across a grid
    step (see the module docstring). A control that takes one value over the
    pre-period is a column of exact zeros; every other series has a largest
    working value of exactly one.

    Raises
    ------
    MlsynthDataError
        If a series holds a value that is not finite, or two of its
        pre-treatment values lie so far apart that their difference is not a
        finite floating-point number.
    """
    Xd = X_pre - X_pre[0]
    yd = y_pre - y_pre[0]
    if not (np.isfinite(Xd).all() and np.isfinite(yd).all()):
        raise MlsynthDataError(
            "rfPDA needs finite pre-treatment series whose differences from "
            "the first period are finite")
    y_top = np.abs(yd).max()
    x_top = np.abs(Xd).max(axis=0)
    grid = 2.0 ** _GRID_BITS
    yw = yd / (y_top if y_top > 0.0 else 1.0)
    Xw = Xd / np.where(x_top > 0.0, x_top, 1.0)
    return np.round(yw * grid) / grid, np.round(Xw * grid) / grid


def _blocks(T0: int, split: str, train_fraction: float,
            validation_fraction: float, rng: np.random.Generator
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training, validation and testing row indices within the pre-period."""
    if split == "random":
        # The released RF.R: sample(1:T1, T1 * per_train), the rest held out.
        n_train = int(T0 * train_fraction)
        train = np.sort(rng.choice(T0, size=max(n_train, 1), replace=False))
        test = np.setdiff1d(np.arange(T0), train)
        return train, np.empty(0, dtype=int), test
    n_train = max(int(T0 * train_fraction), 1)
    n_val = max(int(T0 * validation_fraction), 1)
    if n_train + n_val >= T0:
        raise MlsynthConfigError(
            f"the split leaves no test block: train {n_train} + validation "
            f"{n_val} of {T0} pre-treatment periods")
    idx = np.arange(T0)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def _forest(n_estimators: int, max_depth, mtry, seed: int):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(
        n_estimators=int(n_estimators), max_depth=max_depth,
        max_features=mtry, random_state=int(seed), n_jobs=-1)


def _tune(Xtr, ytr, Xva, yva, n_estimators, seed) -> Tuple[int, Optional[int]]:
    """``(mtry, max_depth)`` minimising validation error -- Section 2.2 Step 2."""
    p = Xtr.shape[1]
    grid_mtry = sorted({max(p // 3, 1), max(isqrt(p), 1), p})
    best, choice = np.inf, (grid_mtry[0], None)
    for mtry in grid_mtry:
        for depth in (None, 5):
            rf = _forest(n_estimators, depth, mtry, seed).fit(Xtr, ytr)
            err = float(np.mean((rf.predict(Xva) - yva) ** 2))
            if err < best:
                best, choice = err, (mtry, depth)
    return choice


def _oob_importance(rf, X, y) -> np.ndarray:
    """Out-of-bag permutation importance, the quantity ``randomForest`` reports.

    For each tree the error is measured on the rows it did not draw, then
    measured again with one control's values permuted among those rows; the
    increase, averaged over trees, is that control's importance. Unlike R's
    ``importance(..., type = 1)`` the result is not divided by its standard
    error across trees, so it is the raw mean increase.
    """
    from sklearn.ensemble._forest import _generate_sample_indices
    n, p = X.shape
    rng = np.random.default_rng(0)
    total = np.zeros(p)
    counted = 0
    for est in rf.estimators_:
        try:
            drawn = _generate_sample_indices(est.random_state, n, n, None)
        except TypeError:  # pragma: no cover - older scikit-learn signature
            drawn = _generate_sample_indices(est.random_state, n, n)
        oob = np.setdiff1d(np.arange(n), np.unique(drawn))
        if oob.size < 2:
            continue
        counted += 1
        Xo, yo = X[oob], y[oob]
        # One predict per tree instead of one per (tree, control): the p noised
        # copies of the out-of-bag block are stacked and scored in one call.
        stack = np.repeat(Xo[None, :, :], p, axis=0)
        for j in range(p):
            stack[j, :, j] = Xo[rng.permutation(oob.size), j]
        pred = est.predict(stack.reshape(p * oob.size, -1)).reshape(p, oob.size)
        base = float(np.mean((est.predict(Xo) - yo) ** 2))
        total += np.mean((pred - yo[None, :]) ** 2, axis=1) - base
    return total / max(counted, 1)


def _importance(rf, X, y, kind: str, seed: int) -> np.ndarray:
    if kind == "oob":
        return _oob_importance(rf, X, y)
    from sklearn.inspection import permutation_importance
    # Equation (7) is the increase in prediction error on the held-out point
    # when one control is noised, which is this quantity on the test block.
    out = permutation_importance(rf, X, y, n_repeats=5, random_state=int(seed),
                                 n_jobs=-1)
    return np.asarray(out.importances_mean, dtype=float)


def _ols(y_pre: np.ndarray, X_pre: np.ndarray, cols: Sequence[int],
         X_all: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """OLS on ``[1, selected]`` over the pre-period, extrapolated to all rows.

    The constant is removed before the fit instead of being fitted as a column
    of ones: the first pre-treatment row is subtracted from the outcome and the
    selected controls, then their pre-period means, and each centred column is
    divided by :func:`_column_scale`. The slopes are the least-squares solution
    on those columns, scaled back. The counterfactual is built from the same
    differences, with the outcome's level added last, and the reported constant
    is ``ybar - xbar' beta`` (see the module docstring).
    """
    cols = list(cols)
    x_origin = np.array(X_pre[0, cols], dtype=float)
    y_origin = float(y_pre[0])
    Z = X_pre[:, cols] - x_origin
    r = y_pre - y_origin
    x_centre = Z.mean(axis=0)
    y_centre = float(r.mean())
    Z = Z - x_centre
    r = r - y_centre
    x_scale = _column_scale(Z)
    y_scale = float(_power_of_two_above(np.abs(r).max()))
    coef, *_ = np.linalg.lstsq(Z / x_scale, r / y_scale, rcond=None)
    slopes = coef * (y_scale / x_scale)
    beta = np.zeros(X_all.shape[1])
    beta[cols] = slopes
    fitted = ((X_all[:, cols] - x_origin) - x_centre) @ slopes + y_centre
    intercept = (y_origin + y_centre) - (x_origin + x_centre) @ slopes
    return beta, float(intercept), fitted + y_origin


def _one_fit(y, X, T0, *, split, train_fraction, validation_fraction,
             n_estimators, max_depth, mtry, k_max, importance, seed, live):
    """Selection for a single seed. Returns (selected, meta-bits).

    ``y`` and ``X`` are the working series of :func:`_working_series`; nothing
    here reads the stored ones.
    """
    rng = np.random.default_rng(seed)
    train, validation, test = _blocks(T0, split, train_fraction,
                                      validation_fraction, rng)
    y_pre, X_pre = y[:T0], X[:T0]
    Xl = X_pre[:, live]

    mtry_used, depth_used = mtry, max_depth
    if validation.size and (mtry is None or max_depth is None):
        tuned_mtry, tuned_depth = _tune(Xl[train], y_pre[train],
                                        Xl[validation], y_pre[validation],
                                        n_estimators, seed)
        mtry_used = tuned_mtry if mtry is None else mtry
        depth_used = tuned_depth if max_depth is None else max_depth

    rf = _forest(n_estimators, depth_used, mtry_used, seed).fit(Xl[train], y_pre[train])
    score_rows = test if test.size else train
    imp = _importance(rf, Xl[score_rows], y_pre[score_rows], importance, seed)
    order = np.argsort(-imp, kind="stable")

    best_k, best_mse = 1, np.inf
    for k in range(1, min(k_max, live.size) + 1):
        cols = order[:k]
        m = _forest(n_estimators, depth_used, min(mtry_used or k, k), seed)
        m.fit(Xl[train][:, cols], y_pre[train])
        mse = float(np.mean((m.predict(Xl[score_rows][:, cols]) - y_pre[score_rows]) ** 2))
        if mse < best_mse:
            best_mse, best_k = mse, k
    selected = [int(live[j]) for j in order[:best_k]]
    return selected, order, train, validation, test, mtry_used, depth_used


def rf_select(
    y: np.ndarray, X: np.ndarray, T0: int, *,
    split: str = "temporal", train_fraction: float = 0.6,
    validation_fraction: float = 0.2, n_estimators: int = 500,
    max_depth: Optional[int] = None, mtry: Optional[int] = None,
    k_max: Optional[int] = None, importance: str = "permutation",
    seed: int = 0, n_seeds: int = 1,
) -> Tuple[List[int], np.ndarray, float, np.ndarray, Dict]:
    """Select controls by random forest, then refit PDA's OLS on them.

    Returns ``(selected, beta_full, intercept, counterfactual, meta)`` where
    ``beta_full`` is an ``N``-vector zero off the selected support and ``meta``
    carries the split, the ranking, the cap and the seed diagnostic.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    T0 = int(T0)
    if T0 < _MIN_T0:
        raise MlsynthConfigError(
            f"rfPDA needs at least {_MIN_T0} pre-treatment periods to split "
            f"into training, validation and testing blocks; got {T0}")

    # The forests see each series from its own first pre-treatment value, in
    # its own units; a control that takes one value before treatment is then a
    # column of exact zeros, cannot be ranked, and leaves the pool.
    yw, Xw = _working_series(y[:T0], X[:T0])
    live = np.flatnonzero(np.abs(Xw).max(axis=0) > 0.0)
    dropped = [int(j) for j in np.flatnonzero(~np.isin(np.arange(X.shape[1]), live))]
    if live.size == 0:
        raise MlsynthConfigError("rfPDA has no control with pre-treatment variation")

    cap = (T0 - 2) if k_max is None else int(k_max)
    cap = max(1, min(cap, int(live.size)))

    fit_kw = dict(split=split, train_fraction=train_fraction,
                  validation_fraction=validation_fraction,
                  n_estimators=n_estimators, max_depth=max_depth, mtry=mtry,
                  k_max=cap, importance=importance, live=live)
    selected, order, train, validation, test, mtry_used, depth_used = _one_fit(
        yw, Xw, T0, seed=seed, **fit_kw)
    beta, const, cf = _ols(y[:T0], X[:T0], selected, X)

    spread = None
    if n_seeds > 1:
        atts, sets = [], []
        for s in range(seed, seed + int(n_seeds)):
            sel_s, *_ = _one_fit(yw, Xw, T0, seed=s, **fit_kw)
            _, _, cf_s = _ols(y[:T0], X[:T0], sel_s, X)
            atts.append(float(np.mean((y - cf_s)[T0:])))
            sets.append(set(sel_s))
        pairs = [len(a & b) / max(len(a | b), 1)
                 for i, a in enumerate(sets) for b in sets[i + 1:]]
        atts = np.asarray(atts, dtype=float)
        spread = {
            "n_seeds": int(n_seeds),
            "att_mean": float(atts.mean()),
            "att_sd": float(atts.std(ddof=1)) if atts.size > 1 else 0.0,
            "att_min": float(atts.min()), "att_max": float(atts.max()),
            "selection_jaccard_mean": float(np.mean(pairs)) if pairs else 1.0,
            "n_selected_min": int(min(len(s) for s in sets)),
            "n_selected_max": int(max(len(s) for s in sets)),
        }

    meta = {
        "split": split, "importance": importance,
        "importance_order": [int(live[j]) for j in order],
        "train_idx": train.tolist(), "validation_idx": validation.tolist(),
        "test_idx": test.tolist(),
        "n_estimators": int(n_estimators), "mtry": mtry_used,
        "max_depth": depth_used,
        "k_max": cap if k_max is None else int(k_max),
        "cap_binds": len(selected) == cap,
        "cap_exceeds_pre_periods": cap > T0 - 2,
        "selected": selected, "dropped_constant": dropped,
        "seed": int(seed), "seed_sensitivity": spread,
    }
    return selected, beta, const, cf, meta
