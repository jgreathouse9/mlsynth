"""Forward selection with a constant does not move with the level of the data.

A regression with a constant fits the same slopes whatever level is added to
the outcome and to each donor, so the forward selection built on it selects
the same donors, in the same order, with the same coefficients. The search
reads three things off a least-squares fit: the residual variance the
information criterion compares at each step, the residual the next step's
scores start from, and the coefficients of the final fit. All three were
fitted on the design ``[1, donors]`` as stored. With the donors at a level
``L`` that design's columns have lengths ``sqrt(T0)`` and about
``L sqrt(T0)``, and its condition number grows as ``(L / sd)**2``:

==========  ==================  ================================================
level       condition number    refits whose rank ``lstsq`` reports short
==========  ==================  ================================================
1e6         2.5e12 (median)     0 of 345
1e7         2.5e14              171 of 345
1e8         2.5e16              345 of 345
==========  ==================  ================================================

(60 panels of 10 donors and 18 pre-periods, the generator below; every fit
along the exact selection path.) From 1e7 the least-squares routine's rank
cutoff drops a direction the data has, the residual variance comes back wrong
by factors up to 153, and the selection differs from the exact one on 60 of 60
panels.

The oracle here shares no code with the library: forward selection and the
final fit in exact rational arithmetic.
"""

from __future__ import annotations

import contextlib
import io
import math
from fractions import Fraction
from functools import lru_cache
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

from mlsynth.utils.pda_helpers.fs import estimation as fs_est
from mlsynth.utils.pda_helpers.fs import forward_select

T0, N_POST, N = 18, 8, 10
EPS = float(np.finfo(float).eps)
LEVELS = [1e3, 1e6, 1e7, 1e8, 1e12, -1e8]
SEEDS = list(range(6))


# ----------------------------------------------------------------------
# Panels and the exact oracle
# ----------------------------------------------------------------------
def _panel(seed: int, n_donors: int = N, t0: int = T0, n_post: int = N_POST,
           noise: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """A factor panel on a grid of ``2**-10``, so adding a level stores exactly."""
    rng = np.random.default_rng(seed)
    T = t0 + n_post
    F = rng.standard_normal((T, 3))
    L = rng.standard_normal((3, n_donors))
    X = F @ L + rng.standard_normal((T, n_donors))
    beta = np.zeros(n_donors)
    idx = rng.choice(n_donors, min(4, n_donors), replace=False)
    beta[idx] = rng.uniform(0.5, 1.5, idx.size)
    y = X @ beta + noise * rng.standard_normal(T)
    return np.round(y * 1024) / 1024, np.round(X * 1024) / 1024


def _fr(values) -> List[Fraction]:
    return [Fraction(float(v)) for v in values]


def _exact_select(y_pre, X_pre, intercept: bool):
    """Forward selection in rational arithmetic.

    Returns ``(selected, sigma2_path, margins)``: the donors in the order they
    enter, the residual variance after each, and the change in the criterion
    at every step tried (the last one is the step that stopped the search).
    """
    t0, n = X_pre.shape
    B = math.log(math.log(max(n, 3))) * math.log(t0) / t0
    r = _fr(y_pre)
    Z = [_fr(X_pre[:, j]) for j in range(n)]
    if intercept:
        m = sum(r) / t0
        r = [v - m for v in r]
        for j in range(n):
            mj = sum(Z[j]) / t0
            Z[j] = [v - mj for v in Z[j]]
        base = sum(v * v for v in r) / (t0 - 1)
    else:
        base = sum(v * v for v in r) / t0
    if base == 0:
        return [], [], []
    ic = math.log(float(base))
    selected: List[int] = []
    path: List[Fraction] = []
    margins: List[float] = []
    for _ in range(max(0, t0 - 1 - int(intercept))):
        rss = sum(v * v for v in r)
        best, bj = None, None
        for j in range(n):
            if j in selected:
                continue
            zz = sum(v * v for v in Z[j])
            g = Fraction(0) if zz == 0 else sum(a * b for a, b in zip(Z[j], r)) ** 2 / zz
            if best is None or g > best:
                best, bj = g, j
        if bj is None:
            break
        s2 = (rss - best) / t0
        if s2 <= 0:
            break
        ic_new = math.log(float(s2)) + B * (len(selected) + 1)
        margins.append(ic_new - ic)
        if not ic_new < ic:
            break
        ic = ic_new
        selected.append(bj)
        path.append(s2)
        z = Z[bj]
        zz = sum(v * v for v in z)
        c = sum(a * b for a, b in zip(z, r)) / zz
        r = [a - c * b for a, b in zip(r, z)]
        for j in range(n):
            if j in selected:
                continue
            cj = sum(a * b for a, b in zip(z, Z[j])) / zz
            Z[j] = [a - cj * b for a, b in zip(Z[j], z)]
    return selected, path, margins


def _exact_fit(y, X, selected, intercept: bool, t0: int):
    """Exact OLS on the selected donors: ``(slopes, constant, counterfactual)``."""
    cols = [_fr(X[:, j]) for j in selected]
    yF = _fr(y)
    A = ([[Fraction(1)] * len(y)] if intercept else []) + cols
    p = len(A)
    M = [[sum(A[i][t] * A[k][t] for t in range(t0)) for k in range(p)]
         + [sum(A[i][t] * yF[t] for t in range(t0))] for i in range(p)]
    for i in range(p):
        piv = next(k for k in range(i, p) if M[k][i] != 0)
        M[i], M[piv] = M[piv], M[i]
        M[i] = [v / M[i][i] for v in M[i]]
        for k in range(p):
            if k != i and M[k][i] != 0:
                f = M[k][i]
                M[k] = [a - f * c for a, c in zip(M[k], M[i])]
    coef = [M[i][p] for i in range(p)]
    cf = [sum(coef[i] * A[i][t] for i in range(p)) for t in range(len(y))]
    if intercept:
        return coef[1:], coef[0], cf
    return coef, Fraction(0), cf


@lru_cache(maxsize=None)
def _reference(seed: int, intercept: bool = True):
    """The exact selection and fit of panel ``seed`` at level zero."""
    y, X = _panel(seed)
    selected, path, margins = _exact_select(y[:T0], X[:T0], intercept)
    slopes, const, cf = _exact_fit(y, X, selected, intercept, T0)
    return selected, path, margins, slopes, const, cf


def _cf_tolerance(cf: np.ndarray, y: np.ndarray) -> float:
    """Two units in the last place of the counterfactual's level, plus a share
    of the outcome's spread for the rounding of the fit itself."""
    return 2.0 * float(np.spacing(np.max(np.abs(cf)))) + 1e-11 * float(np.std(y))


def _solve(y, Z):
    """Least-squares coefficients in the columns' own units, from the two
    pieces the search fits with: the power-of-two scale of each column and the
    solve on the scaled columns."""
    Z = np.asarray(Z, dtype=float)
    scale = fs_est._column_scale(Z)
    return fs_est._fit(y, Z / scale)[0] / scale


def _spy(monkeypatch):
    """Record every design and response handed to the refit, and its answer."""
    calls = []
    real = fs_est._ols_sigma2

    def recorded(y, Z):
        out = real(y, Z)
        calls.append((np.array(y, copy=True), np.array(Z, copy=True), out))
        return out

    monkeypatch.setattr(fs_est, "_ols_sigma2", recorded)
    return calls


# ======================================================================
# The reproduction
# ======================================================================
class TestTheReproduction:
    """Ten donors, eighteen pre-periods, a level added to every series."""

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("level", LEVELS)
    def test_the_selection_is_the_exact_one_at_a_level(self, seed, level):
        y, X = _panel(seed)
        selected, _, margins, _, _, _ = _reference(seed)
        assert min(abs(m) for m in margins) > 1e-6          # no step is a near tie
        sel, _, _, _ = forward_select(y + level, X + level, T0, intercept=True)
        assert sel == selected

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("level", [0.0] + LEVELS)
    def test_the_counterfactual_is_the_exact_one_at_a_level(self, seed, level):
        y, X = _panel(seed)
        yl, Xl = y + level, X + level
        selected, _, _, _, _, _ = _reference(seed)
        _, _, cf_exact = _exact_fit(yl, Xl, selected, True, T0)
        _, _, _, cf = forward_select(yl, Xl, T0, intercept=True)
        err = np.max(np.abs(np.array([float(Fraction(float(c)) - e)
                                      for c, e in zip(cf, cf_exact)])))
        assert err <= _cf_tolerance(cf, y)

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("level", LEVELS)
    def test_the_slopes_are_the_ones_at_level_zero_bit_for_bit(self, seed, level):
        """A stored level leaves the selection's inputs unchanged, so its
        output is the same floating-point numbers, not merely close ones."""
        y, X = _panel(seed)
        assert np.array_equal((X + level) - level, X)
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=True)
        sel, beta, _, cf = forward_select(y + level, X + level, T0, intercept=True)
        assert sel == sel0
        assert np.array_equal(beta, beta0)
        assert np.max(np.abs((cf - level) - cf0)) <= _cf_tolerance(cf, y)

    @pytest.mark.parametrize("seed", SEEDS[:3])
    def test_the_slopes_are_the_exact_ones(self, seed):
        y, X = _panel(seed)
        selected, _, _, slopes, const, _ = _reference(seed)
        for level in (0.0, 1e8):
            sel, beta, icpt, _ = forward_select(y + level, X + level, T0, intercept=True)
            assert sel == selected
            exact = np.array([float(s) for s in slopes])
            np.testing.assert_allclose(beta[sel], exact, rtol=1e-11, atol=0)
            # The constant is the outcome's level less the donors' level times
            # the slopes: it cancels to the rounding of the level it is read at.
            exact_const = float(const + Fraction(level) * (1 - sum(slopes)))
            bound = 64 * EPS * abs(level) * (1 + float(np.sum(np.abs(exact)))) + 1e-11
            assert abs(icpt - exact_const) <= bound

    def test_each_series_at_its_own_level(self):
        """The constant absorbs a level per donor, not only a common one."""
        y, X = _panel(1)
        levels = np.array([1e8, -3e7, 0.0, 5e5, 2e9, 1e3, -1e8, 7e6, 1e7, 4e8])
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=True)
        sel, beta, _, cf = forward_select(y - 6e7, X + levels, T0, intercept=True)
        assert sel == sel0
        assert np.array_equal(beta, beta0)
        assert np.max(np.abs((cf + 6e7) - cf0)) <= _cf_tolerance(cf, y)


# ======================================================================
# What the criterion reads
# ======================================================================
class TestTheRefitAtALevel:

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("level", [0.0, 1e7, 1e8])
    def test_the_residual_variance_of_each_step_is_the_exact_one(
            self, monkeypatch, seed, level):
        y, X = _panel(seed)
        selected, path, _, _, _, _ = _reference(seed)
        calls = _spy(monkeypatch)
        sel, _, _, _ = forward_select(y + level, X + level, T0, intercept=True)
        assert sel == selected
        accepted = [s2 for _, Z, s2 in calls][:len(selected)]
        assert len(calls) == len(selected) + (len(selected) < T0 - 2)  # one fit a step
        np.testing.assert_allclose(accepted, [float(s) for s in path], rtol=1e-12)

    @pytest.mark.parametrize("level", [1e3, 1e8, 1e12])
    def test_the_refit_is_handed_the_same_numbers_at_every_level(
            self, monkeypatch, level):
        y, X = _panel(2)
        calls0 = _spy(monkeypatch)
        forward_select(y, X, T0, intercept=True)
        monkeypatch.undo()
        calls = _spy(monkeypatch)
        forward_select(y + level, X + level, T0, intercept=True)
        assert len(calls) == len(calls0) > 1
        for (ya, Za, sa), (yb, Zb, sb) in zip(calls0, calls):
            assert np.array_equal(ya, yb) and np.array_equal(Za, Zb) and sa == sb

    def test_no_column_handed_to_the_refit_sits_at_the_level(self, monkeypatch):
        y, X = _panel(3)
        calls = _spy(monkeypatch)
        forward_select(y + 1e8, X + 1e8, T0, intercept=True)
        spread = float(np.max(np.abs(X[:T0] - X[:T0].mean(axis=0))))
        for yy, Z, _ in calls:
            assert float(np.max(np.abs(Z))) <= 2.0 * spread
            assert float(np.max(np.abs(yy))) <= 2.0 * float(np.max(np.abs(y - y[:T0].mean())))

    def test_a_fit_through_the_origin_is_refit_on_the_donors_as_given(self, monkeypatch):
        """Without a constant there is no level to remove: the regression
        through the origin of ``y`` on ``X`` is a different fit from the one
        on centred series. The donors reach the refit as given, each divided
        by the power of two above its length, which changes no digit."""
        y, X = _panel(4)
        calls = _spy(monkeypatch)
        sel, _, _, _ = forward_select(y, X, T0, intercept=False)
        assert sel
        scale = fs_est._column_scale(X[:T0])
        assert np.array_equal(np.frexp(scale)[0], np.full(X.shape[1], 0.5))   # powers of two
        for k, (yy, Z, _) in enumerate(calls[:len(sel)]):
            cols = sel[:k + 1]
            assert np.array_equal(yy, y[:T0])
            assert np.array_equal(Z * scale[cols], X[:T0][:, cols])
            assert np.all((np.linalg.norm(Z, axis=0) >= 0.5) & (np.linalg.norm(Z, axis=0) < 1.0))


# ======================================================================
# The two helpers
# ======================================================================
class TestTheWorkingSeries:

    def test_it_is_the_same_numbers_at_every_stored_level(self):
        y, X = _panel(0)
        levels = np.array([1e8, -3e7, 0.0, 5e5, 2e9, 1e3, -1e8, 7e6, 1e7, 1e12])
        yw0, Xw0, *_ = fs_est._working_series(y[:T0], X[:T0], True)
        yw, Xw, y_origin, y_centre, x_origin, x_centre = fs_est._working_series(
            y[:T0] + 4e9, X[:T0] + levels, True)
        assert np.array_equal(yw, yw0) and np.array_equal(Xw, Xw0)
        assert y_origin == y[0] + 4e9 and np.array_equal(x_origin, X[0] + levels)
        assert np.array_equal(Xw, (X[:T0] + levels - x_origin) - x_centre)
        assert np.array_equal(yw, (y[:T0] + 4e9 - y_origin) - y_centre)

    def test_its_columns_have_no_mean_left(self):
        y, X = _panel(1)
        yw, Xw, *_ = fs_est._working_series(y[:T0] + 1e8, X[:T0] + 1e8, True)
        assert np.max(np.abs(Xw.mean(axis=0))) <= 4 * EPS * float(np.max(np.abs(Xw)))
        assert abs(yw.mean()) <= 4 * EPS * float(np.max(np.abs(yw)))

    def test_a_donor_that_never_varies_is_exact_zeros(self):
        y, X = _panel(2)
        X = X.copy()
        X[:, 4] = 0.1 + 1e8                               # not a round number
        _, Xw, *_ = fs_est._working_series(y[:T0], X[:T0], True)
        assert not Xw[:, 4].any()

    def test_without_a_constant_the_series_are_the_ones_given(self):
        y, X = _panel(3)
        yw, Xw, y_origin, y_centre, x_origin, x_centre = fs_est._working_series(
            y[:T0], X[:T0], False)
        assert np.array_equal(yw, y[:T0]) and np.array_equal(Xw, X[:T0])
        assert y_origin == 0.0 and y_centre == 0.0
        assert not x_origin.any() and not x_centre.any()
        assert x_origin.shape == x_centre.shape == (N,)

    def test_the_series_handed_in_are_not_written_to(self):
        y, X = _panel(4)
        y0, X0 = y.copy(), X.copy()
        fs_est._working_series(y[:T0], X[:T0], True)
        assert np.array_equal(y, y0) and np.array_equal(X, X0)

    def test_no_rows_gives_no_rows(self):
        y, X = _panel(5)
        with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
            yw, Xw, y_origin, _, x_origin, _ = fs_est._working_series(y[:0], X[:0], True)
        assert yw.shape == (0,) and Xw.shape == (0, N)
        assert y_origin == 0.0 and not x_origin.any()


class TestTheScaledSolve:

    @staticmethod
    def _exact(y, Z):
        slopes, _, _ = _exact_fit(y, Z, list(range(Z.shape[1])), False, Z.shape[0])
        return np.array([float(c) for c in slopes])

    def test_it_is_the_exact_least_squares_solution(self):
        y, X = _panel(0)
        Z = X[:T0, :5]
        np.testing.assert_allclose(_solve(y[:T0], Z), self._exact(y[:T0], Z),
                                   rtol=1e-12, atol=0)

    @pytest.mark.parametrize("e", [-200, -40, 40, 200])
    def test_a_column_in_another_unit_scales_its_coefficient_exactly(self, e):
        y, X = _panel(1)
        Z = X[:T0, :5]
        d = np.array([1.0, 2.0 ** e, 1.0, 2.0 ** -e, 2.0 ** (e // 2)])
        assert np.array_equal(_solve(y[:T0], Z * d) * d, _solve(y[:T0], Z))

    def test_columns_sixty_orders_apart_keep_every_direction(self):
        """Unscaled, the smaller columns fall under the rank cutoff of the
        largest and the fit is of fewer regressors than were given."""
        y, X = _panel(2)
        Z = X[:T0, :4] * np.array([2.0 ** 100, 1.0, 2.0 ** -100, 3.0])
        coef = _solve(y[:T0], Z)
        np.testing.assert_allclose(coef, self._exact(y[:T0], Z), rtol=1e-11, atol=0)
        # The residual variance on the scaled columns is that of the four
        # donors in one unit, and on the columns as given it is of fewer.
        scaled = Z / fs_est._column_scale(Z)
        same_unit = fs_est._ols_sigma2(y[:T0], X[:T0, :4])
        assert fs_est._ols_sigma2(y[:T0], scaled) == pytest.approx(same_unit, rel=1e-12)
        assert fs_est._ols_sigma2(y[:T0], Z) > 1.5 * same_unit

    @pytest.mark.parametrize("t0,k,unit", [(40, 30, 1e8), (100, 60, 1e8), (100, 60, 1e-8)])
    def test_one_column_in_another_unit_costs_no_digits_at_any_shape(self, t0, k, unit):
        """Unscaled, the routine's accuracy here depends on the shape: 5.7e-8
        of the fitted values' norm at 40 by 30 with one column times 1e8."""
        worst = 0.0
        for seed in range(10):
            rng = np.random.default_rng(seed)
            Z = rng.standard_normal((t0, k))
            Z -= Z.mean(axis=0)
            y = Z @ rng.standard_normal(k) + rng.standard_normal(t0)
            ref = Z @ _solve(y, Z)
            Zs = Z.copy()
            Zs[:, 0] *= unit
            fitted = Zs @ _solve(y, Zs)
            worst = max(worst, float(np.linalg.norm(fitted - ref) / np.linalg.norm(ref)))
        assert worst <= 1e-12

    def test_integer_columns_are_measured_as_floats(self):
        """The squares of integers this size do not fit in 64 bits."""
        rng = np.random.default_rng(0)
        Z = rng.integers(-9, 10, size=(T0, 3)) * 10 ** 10
        y = rng.standard_normal(T0)
        assert Z.dtype.kind == "i"
        np.testing.assert_allclose(_solve(y, Z), _solve(y, Z.astype(float)),
                                   rtol=0, atol=0)
        np.testing.assert_allclose(_solve(y, Z) * 1e10,
                                   _solve(y, Z.astype(float) / 1e10), rtol=1e-12)

    def test_a_column_of_zeros_gets_a_zero_coefficient(self):
        y, X = _panel(3)
        Z = X[:T0, :3].copy()
        Z[:, 1] = 0.0
        with np.errstate(all="raise"):
            coef = _solve(y[:T0], Z)
        assert coef[1] == 0.0 and np.all(np.isfinite(coef))
        keep = self._exact(y[:T0], Z[:, [0, 2]])
        np.testing.assert_allclose(coef[[0, 2]], keep, rtol=1e-12, atol=0)

    def test_a_column_of_ones_is_fitted_like_any_other(self):
        y, X = _panel(4)
        Z = np.column_stack([np.ones(T0), X[:T0, :3] + 1e6])
        s2 = fs_est._ols_sigma2(y[:T0] + 1e6, Z)
        yw, Xw, *_ = fs_est._working_series(y[:T0], X[:T0, :3], True)
        assert s2 == pytest.approx(fs_est._ols_sigma2(yw, Xw), rel=1e-6)


# ======================================================================
# Agreement with exact arithmetic away from a level
# ======================================================================
class TestTheExactSelection:

    @pytest.mark.parametrize("intercept", [False, True])
    @pytest.mark.parametrize("seed", SEEDS)
    def test_level_zero(self, seed, intercept):
        y, X = _panel(seed)
        selected, _, margins, slopes, const, cf_exact = _reference(seed, intercept)
        assert min(abs(m) for m in margins) > 1e-6
        sel, beta, icpt, cf = forward_select(y, X, T0, intercept=intercept)
        assert sel == selected
        np.testing.assert_allclose(beta[sel], [float(s) for s in slopes], rtol=1e-11)
        assert abs(icpt - float(const)) <= 1e-11
        off = np.setdiff1d(np.arange(N), sel)
        assert np.all(beta[off] == 0.0)
        np.testing.assert_allclose(cf, [float(c) for c in cf_exact], rtol=0, atol=1e-10)

    @pytest.mark.parametrize("seed", SEEDS[:3])
    def test_the_constant_and_slopes_reproduce_the_counterfactual(self, seed):
        y, X = _panel(seed)
        for level in (0.0, 1e6):
            sel, beta, icpt, cf = forward_select(y + level, X + level, T0, intercept=True)
            direct = (X + level)[:, sel] @ beta[sel] + icpt
            bound = 64 * EPS * abs(level) * (1 + float(np.sum(np.abs(beta)))) + 1e-10
            assert np.max(np.abs(cf - direct)) <= bound

    def test_the_panel_handed_in_is_left_as_it_was(self):
        y, X = _panel(0)
        y, X = y + 1e6, X + 1e6
        y0, X0 = y.copy(), X.copy()
        first = forward_select(y, X, T0, intercept=True)
        again = forward_select(y, X, T0, intercept=True)
        assert np.array_equal(y, y0) and np.array_equal(X, X0)
        assert first[0] == again[0]
        assert np.array_equal(first[1], again[1]) and np.array_equal(first[3], again[3])


# ======================================================================
# Units
# ======================================================================
class TestUnits:

    @pytest.mark.parametrize("intercept", [False, True])
    @pytest.mark.parametrize("k", [-8, -4, 4, 8])
    def test_every_series_in_other_units(self, k, intercept):
        """Powers of ten from 1e-8 to 1e8: same donors, same slopes."""
        y, X = _panel(1)
        s = 10.0 ** k
        sel0, beta0, icpt0, cf0 = forward_select(y, X, T0, intercept=intercept)
        sel, beta, icpt, cf = forward_select(y * s, X * s, T0, intercept=intercept)
        assert sel == sel0
        np.testing.assert_allclose(beta, beta0, rtol=1e-9, atol=0)
        np.testing.assert_allclose(cf, cf0 * s, rtol=1e-9, atol=1e-9 * s)
        assert icpt == pytest.approx(icpt0 * s, rel=1e-9, abs=1e-9 * s)

    @pytest.mark.parametrize("intercept", [False, True])
    @pytest.mark.parametrize("e", [-30, -10, 10, 30])
    def test_a_power_of_two_changes_nothing_but_the_exponent(self, e, intercept):
        y, X = _panel(2)
        s = 2.0 ** e
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=intercept)
        sel, beta, _, cf = forward_select(y * s, X * s, T0, intercept=intercept)
        assert sel == sel0
        np.testing.assert_allclose(beta, beta0, rtol=1e-12, atol=0)
        np.testing.assert_allclose(cf, cf0 * s, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("intercept", [False, True])
    @pytest.mark.parametrize("k", [-8, 8])
    def test_one_donor_in_other_units(self, k, intercept):
        y, X = _panel(3)
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=intercept)
        j = sel0[0]
        Xs = X.copy()
        Xs[:, j] *= 10.0 ** k
        sel, beta, _, cf = forward_select(y, Xs, T0, intercept=intercept)
        assert sel == sel0
        assert beta[j] * 10.0 ** k == pytest.approx(beta0[j], rel=1e-11)
        np.testing.assert_allclose(cf, cf0, rtol=1e-11, atol=1e-11)

    @pytest.mark.parametrize("intercept", [False, True])
    @pytest.mark.parametrize("e", [-40, -27, 27, 40])
    def test_one_donor_scaled_by_a_power_of_two_changes_no_bit(self, e, intercept):
        """The scaling inside the fit is by powers of two, so a donor recorded
        in a unit that is one gives the same floating-point fit."""
        y, X = _panel(5)
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=intercept)
        Xs = X.copy()
        for j in (sel0[0], sel0[-1], (sel0[0] + 1) % N):
            Xs[:, j] *= 2.0 ** e
        sel, beta, _, cf = forward_select(y, Xs, T0, intercept=intercept)
        assert sel == sel0
        assert np.array_equal(beta * (Xs[0] / X[0]), beta0)
        assert np.array_equal(cf, cf0)

    @pytest.mark.parametrize("intercept", [False, True])
    def test_two_donors_sixteen_orders_apart(self, intercept):
        """One donor times 1e8 and another times 1e-8: unscaled, the fit drops
        the smaller one as a direction below its rank cutoff."""
        y, X = _panel(0)
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=intercept)
        assert len(sel0) >= 2
        Xs = X.copy()
        Xs[:, sel0[0]] *= 1e8
        Xs[:, sel0[1]] *= 1e-8
        sel, beta, _, cf = forward_select(y, Xs, T0, intercept=intercept)
        assert sel == sel0
        np.testing.assert_allclose(cf, cf0, rtol=1e-10, atol=1e-10)
        assert beta[sel0[0]] * 1e8 == pytest.approx(beta0[sel0[0]], rel=1e-10)
        assert beta[sel0[1]] * 1e-8 == pytest.approx(beta0[sel0[1]], rel=1e-10)

    @pytest.mark.parametrize("k", [-8, 8])
    def test_units_and_a_level_together(self, k):
        y, X = _panel(4)
        s = 2.0 ** round(k * math.log2(10.0))
        sel0, beta0, _, _ = forward_select(y, X, T0, intercept=True)
        sel, beta, _, _ = forward_select((y + 2.0 ** 20) * s, (X + 2.0 ** 20) * s,
                                         T0, intercept=True)
        assert sel == sel0
        np.testing.assert_allclose(beta, beta0, rtol=1e-12, atol=0)


# ======================================================================
# Degenerate panels at a level
# ======================================================================
class TestEdgesAtALevel:
    LEVEL = 1e8

    def test_a_constant_donor_is_never_selected(self):
        y, X = _panel(0)
        X = X.copy()
        X[:, 2] = 0.0
        sel0, beta0, _, _ = forward_select(y, X, T0, intercept=True)
        sel, beta, _, _ = forward_select(y + self.LEVEL, X + self.LEVEL, T0, intercept=True)
        assert 2 not in sel and sel == sel0
        assert np.array_equal(beta, beta0)

    def test_duplicated_donors_break_the_tie_as_at_level_zero(self):
        y, X = _panel(1)
        X = X.copy()
        first = forward_select(y, X, T0, intercept=True)[0][0]
        twin = (first + 1) % N
        X[:, twin] = X[:, first]
        sel0, beta0, _, _ = forward_select(y, X, T0, intercept=True)
        sel, beta, _, _ = forward_select(y + self.LEVEL, X + self.LEVEL, T0, intercept=True)
        assert sel == sel0 and min(first, twin) in sel and max(first, twin) not in sel
        assert np.array_equal(beta, beta0)

    @pytest.mark.parametrize("seed", [17, 41, 74, 354])
    def test_whether_any_donor_enters_does_not_turn_on_the_level(self, seed):
        """Integer panels whose outcome the donors do not explain, at a level
        of ``2**52``, where one unit in the last place is 1. The best donor
        misses the criterion it has to beat by less than 0.03, and that
        criterion read off the outcome as stored is wrong by more: the mean
        of 18 numbers near ``2**52`` is off by up to a unit, and the variance
        around it with it."""
        t0 = 18
        rng = np.random.default_rng(seed)
        y = rng.integers(-8, 9, t0 + 6).astype(float)
        X = rng.integers(-8, 9, (t0 + 6, 10)).astype(float)
        level = 2.0 ** 52
        assert np.array_equal((y + level) - level, y)          # stored exactly
        selected, _, margins = _exact_select(y[:t0], X[:t0], True)
        assert selected == [] and 0.0 < margins[0] < 0.03
        stored = float(np.log(np.var(y[:t0] + level, ddof=1)))
        exact = float(np.log(np.var(y[:t0], ddof=1)))
        assert stored - exact > margins[0]                     # enough to admit a donor
        sel, beta, icpt, cf = forward_select(y + level, X + level, t0, intercept=True)
        assert sel == [] and not beta.any()
        assert icpt == float(np.mean(y[:t0])) + level
        assert np.all(cf == icpt)

    def test_a_single_donor(self):
        y, X = _panel(2, n_donors=1)
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=True)
        sel, beta, _, cf = forward_select(y + self.LEVEL, X + self.LEVEL, T0, intercept=True)
        assert sel == sel0 == [0]
        assert np.array_equal(beta, beta0)
        assert np.max(np.abs((cf - self.LEVEL) - cf0)) <= _cf_tolerance(cf, y)

    def test_a_constant_outcome_selects_nothing_and_returns_its_level(self):
        _, X = _panel(3)
        y = np.full(T0 + N_POST, 3.0)
        with np.errstate(divide="ignore"):
            sel, beta, icpt, cf = forward_select(y + self.LEVEL, X + self.LEVEL, T0,
                                                 intercept=True)
        assert sel == [] and not beta.any()
        assert icpt == 3.0 + self.LEVEL
        assert np.array_equal(cf, np.full(T0 + N_POST, 3.0 + self.LEVEL))

    def test_donors_that_never_vary_select_nothing(self):
        y, _ = _panel(4)
        X = np.zeros((T0 + N_POST, 5)) + self.LEVEL
        sel, beta, icpt, cf = forward_select(y + self.LEVEL, X, T0, intercept=True)
        assert sel == [] and not beta.any()
        mean = float(np.mean(y[:T0]))
        assert abs(icpt - (mean + self.LEVEL)) <= float(np.spacing(self.LEVEL))
        assert np.all(cf == icpt)

    @pytest.mark.parametrize("t0", [2, 3, 4])
    def test_a_short_pre_period(self, t0):
        y, X = _panel(5, n_donors=4, t0=t0, n_post=3)
        sel0, beta0, _, cf0 = forward_select(y, X, t0, intercept=True)
        sel, beta, _, cf = forward_select(y + self.LEVEL, X + self.LEVEL, t0, intercept=True)
        assert sel == sel0 and len(sel) <= max(0, t0 - 2)
        assert np.array_equal(beta, beta0)
        assert np.max(np.abs((cf - self.LEVEL) - cf0)) <= _cf_tolerance(cf, y)

    def test_one_pre_period_returns_that_period(self):
        y, X = _panel(5, n_donors=3, t0=4, n_post=2)
        with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
            sel, beta, icpt, cf = forward_select(y + self.LEVEL, X + self.LEVEL, 1,
                                                 intercept=True)
        assert sel == [] and not beta.any()
        assert icpt == y[0] + self.LEVEL and np.all(cf == icpt)

    def test_no_pre_period_selects_nothing(self):
        y, X = _panel(5, n_donors=3, t0=4, n_post=2)
        with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
            sel, beta, _, cf = forward_select(y, X, 0, intercept=True)
        assert sel == [] and not beta.any() and cf.shape == y.shape

    def test_no_post_period(self):
        y, X = _panel(0, n_post=0)
        sel0, beta0, _, cf0 = forward_select(y, X, T0, intercept=True)
        sel, beta, _, cf = forward_select(y + self.LEVEL, X + self.LEVEL, T0, intercept=True)
        assert sel == sel0 and np.array_equal(beta, beta0) and cf.shape == (T0,)

    def test_a_first_period_far_from_the_others(self):
        """The first pre-period is the origin the level is measured from; an
        outlying one costs digits of the origin's size, not the fit."""
        y, X = _panel(1)
        y, X = y.copy(), X.copy()
        X[0] += 2.0 ** 20
        y[0] -= 2.0 ** 20
        selected, _, margins = _exact_select(y[:T0], X[:T0], True)
        assert min(abs(m) for m in margins) > 1e-6
        slopes, _, cf_exact = _exact_fit(y, X, selected, True, T0)
        sel, beta, _, cf = forward_select(y, X, T0, intercept=True)
        assert sel == selected
        np.testing.assert_allclose(beta[sel], [float(s) for s in slopes], rtol=1e-8)
        np.testing.assert_allclose(cf, [float(c) for c in cf_exact], rtol=0, atol=1e-6)

    def test_integer_panels_are_accepted(self):
        y, X = _panel(2)
        yi, Xi = np.round(y * 8).astype(np.int64), np.round(X * 8).astype(np.int64)
        sel0, beta0, _, _ = forward_select(yi.astype(float), Xi.astype(float), T0,
                                           intercept=True)
        sel, beta, _, _ = forward_select(yi + 10 ** 8, Xi + 10 ** 8, T0, intercept=True)
        assert sel == sel0 and np.array_equal(beta, beta0)


# ======================================================================
# Properties
# ======================================================================
_small = st.tuples(st.integers(0, 10_000), st.integers(2, 6), st.integers(4, 10))


@st.composite
def _stored_level(draw):
    """A level that adds exactly to data on the ``2**-10`` grid."""
    magnitude = draw(st.integers(0, 12))
    mantissa = draw(st.integers(-9, 9))
    return float(mantissa) * 10.0 ** magnitude


class TestProperties:

    @settings(max_examples=60, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(spec=_small, level=_stored_level(), per_series=st.booleans())
    def test_a_stored_level_changes_no_bit_of_the_fit(self, spec, level, per_series):
        seed, n, t0 = spec
        y, X = _panel(seed, n_donors=n, t0=t0, n_post=3)
        shift = level * (np.arange(n) % 3 - 1.0) if per_series else np.full(n, level)
        Xl, yl = X + shift, y + level
        assume(np.array_equal(Xl - shift, X) and np.array_equal(yl - level, y))
        sel0, beta0, _, cf0 = forward_select(y, X, t0, intercept=True)
        sel, beta, icpt, cf = forward_select(yl, Xl, t0, intercept=True)
        assert sel == sel0
        assert np.array_equal(beta, beta0)
        assert np.max(np.abs((cf - level) - cf0)) <= _cf_tolerance(cf, y) + 1e-12

    @settings(max_examples=25, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(spec=_small, level=_stored_level())
    @example(spec=(0, 2, 4), level=3e7)
    @example(spec=(3, 6, 10), level=9e8)
    @example(spec=(1, 4, 6), level=-2e12)
    def test_the_selection_at_a_level_is_the_exact_one(self, spec, level):
        seed, n, t0 = spec
        y, X = _panel(seed, n_donors=n, t0=t0, n_post=2)
        assume(np.array_equal((X + level) - level, X))
        assume(np.array_equal((y + level) - level, y))
        selected, _, margins = _exact_select(y[:t0], X[:t0], True)
        assume(margins and min(abs(m) for m in margins) > 1e-6)
        sel, _, _, _ = forward_select(y + level, X + level, t0, intercept=True)
        assert sel == selected

    @settings(max_examples=60, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(spec=_small, e=st.integers(-40, 40), intercept=st.booleans())
    def test_a_power_of_two_unit_changes_no_decision(self, spec, e, intercept):
        seed, n, t0 = spec
        y, X = _panel(seed, n_donors=n, t0=t0, n_post=3)
        s = 2.0 ** e
        sel0, beta0, _, cf0 = forward_select(y, X, t0, intercept=intercept)
        sel, beta, _, cf = forward_select(y * s, X * s, t0, intercept=intercept)
        assert sel == sel0
        np.testing.assert_allclose(beta, beta0, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(cf, cf0 * s, rtol=1e-9, atol=1e-9 * s)

    @settings(max_examples=40, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(spec=_small, intercept=st.booleans(), level=_stored_level())
    def test_the_result_is_well_formed_for_any_panel(self, spec, intercept, level):
        seed, n, t0 = spec
        y, X = _panel(seed, n_donors=n, t0=t0, n_post=3)
        y0, X0 = (y + level).copy(), (X + level).copy()
        sel, beta, icpt, cf = forward_select(y0, X0, t0, intercept=intercept)
        assert np.array_equal(y0, y + level) and np.array_equal(X0, X + level)
        assert len(sel) == len(set(sel)) <= max(0, t0 - 1 - int(intercept))
        assert beta.shape == (n,) and cf.shape == (t0 + 3,)
        assert np.all(np.isfinite(beta)) and np.all(np.isfinite(cf)) and np.isfinite(icpt)
        assert not beta[np.setdiff1d(np.arange(n), sel)].any()
        if not intercept:
            assert icpt == 0.0


# ======================================================================
# End to end, and silence
# ======================================================================
def _long(y, X):
    T = y.shape[0]
    rows = [{"unit": "treated", "time": t, "y": float(y[t]), "treat": int(t >= T0)}
            for t in range(T)]
    for j in range(X.shape[1]):
        rows += [{"unit": f"d{j:02d}", "time": t, "y": float(X[t, j]), "treat": 0}
                 for t in range(T)]
    return pd.DataFrame(rows)


class TestEndToEnd:

    @pytest.mark.parametrize("level", [1e7, 1e8])
    def test_the_estimator_reports_the_same_donors_and_effect(self, level):
        from mlsynth import PDA

        y, X = _panel(0)

        def fit(lv):
            return PDA({"df": _long(y + lv, X + lv), "outcome": "y", "treat": "treat",
                        "unitid": "unit", "time": "time", "method": "fs",
                        "fs_intercept": True, "display_graphs": False}).fit()

        base, moved = fit(0.0), fit(level)
        expected = [f"d{j:02d}" for j in _reference(0)[0]]
        assert sorted(moved.weights.donor_weights) == sorted(expected)
        assert sorted(base.weights.donor_weights) == sorted(expected)
        assert moved.effects.att == pytest.approx(
            base.effects.att, abs=4 * float(np.spacing(level)) + 1e-10)


def test_the_search_prints_nothing(capsys):
    y, X = _panel(0)
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        forward_select(y + 1e8, X + 1e8, T0, intercept=True)
    out = capsys.readouterr()
    assert out.out == "" and out.err == "" and buffer.getvalue() == ""
