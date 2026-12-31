"""PDA prediction intervals do not depend on the level or the units of the data.

The intervals of ``inferutils.pda_prediction_intervals`` studentize each
post-period prediction error by ``sqrt(V_t + sigma^2)``, where ``V_t`` is the
heteroskedasticity- and autocorrelation-consistent (HAC) sandwich variance of
the fitted prediction. A fit with a constant gives the same prediction error
whatever common level is added to the treated series and the donors, so its
intervals must not move with that level, and multiplying every series by one
factor must multiply the intervals by that factor.

Three causes broke this, and each has its tests here.

1. The sandwich left the constant out of the regressors of a fit that has one.
   Without the constant the quadratic form depends on the donors' level in exact
   arithmetic: on the first panel below it moves by factors of 0.62 to 4.44 at
   a level of 10.
2. The sandwich was formed from the inverse of the raw cross-product matrix,
   whose condition number is the square of the design's and grows with the
   square of the level. At a level of 1e6 it returned a negative variance on
   195 of 200 calls.
3. The guard that refuses an interpolating fit compared the residual variance
   with ``max(var(y), 1.0)``, an absolute floor, so a panel recorded in small
   units was refused, and a flat series in large units fitted to its last bit
   was accepted.

The reference for ``V_t`` is the textbook formula in exact rational arithmetic
(``fractions.Fraction``). The panels are simulated, with entries rounded to
multiples of ``2**-10`` so that adding an integer level changes no stored bit
of a difference.
"""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils import inferutils
from mlsynth.utils.inferutils import (
    _hac_bandwidth,
    _prediction_variance,
    _sandwich_factor,
    _sandwich_variance,
    pda_prediction_intervals,
)
from mlsynth.utils.pda_helpers import orchestration

EPS = float(np.finfo(float).eps)
T0, N_POST = 18, 8
SUPPORT = np.array([0, 1, 2, 3])
SLOW = settings(max_examples=30, deadline=None,
                suppress_health_check=[HealthCheck.too_slow])


# ---------------------------------------------------------------------------
# Panels, a refit that does not move with the level, and the exact reference
# ---------------------------------------------------------------------------

def _panel(seed, n_donors=10, t0=T0, n_post=N_POST, noise=0.5):
    """Three-factor panel ``(y, X)``, entries on the grid of ``2**-10``."""
    rng = np.random.default_rng(seed)
    T = t0 + n_post
    F = rng.standard_normal((T, 3))
    L = rng.standard_normal((3, n_donors))
    X = F @ L + rng.standard_normal((T, n_donors))
    beta = np.zeros(n_donors)
    beta[:4] = rng.uniform(0.5, 1.5, size=4)
    y = X @ beta + noise * rng.standard_normal(T)
    return np.round(y * 1024) / 1024, np.round(X * 1024) / 1024


def _ols(y, X, t0, support, intercept=True):
    """OLS on ``support``; with a constant it is fitted on differences from the
    first pre-period row, so the fit is the same at every level."""
    cols = np.asarray(support, dtype=int)
    if not intercept:
        coef = np.linalg.lstsq(X[:t0][:, cols], y[:t0], rcond=None)[0]
        return X[:, cols] @ coef
    D = X[:, cols] - X[0, cols]
    d = y - y[0]
    Z = np.column_stack([np.ones(t0), D[:t0]])
    coef = np.linalg.lstsq(Z, d[:t0], rcond=None)[0]
    return y[0] + coef[0] + D @ coef[1:]


def _refit(X, t0, support, intercept=True):
    return lambda y_boot: (_ols(y_boot, X, t0, support, intercept),
                           np.asarray(support, dtype=int))


def _intervals(y, X, t0=T0, support=SUPPORT, n_boot=99, **kw):
    return pda_prediction_intervals(
        y, X, t0, counterfactual=_ols(y, X, t0, support),
        support=support, refit=_refit(X, t0, support), n_boot=n_boot, seed=0,
        **kw)


def _frac(a):
    return [[Fraction(float(v)) for v in row] for row in np.atleast_2d(a)]


def _solve(A, b):
    """Exact solution of ``A x = b`` by Gauss-Jordan over the rationals."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [v / M[c][c] for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b_ for a, b_ in zip(M[r], M[c])]
    return [row[n] for row in M]


def _exact_variance(X_pre, resid, X_post, K, intercept):
    """``x' S^-1 Phi S^-1 x / T0`` in exact arithmetic, the regressors with or
    without a leading constant, ``Phi`` the Bartlett-weighted HAC matrix of the
    centred scores ``z_s e_s`` with ``min(K, T0 - 1)`` lags."""
    lead = [Fraction(1)] if intercept else []
    Z = [lead + r for r in _frac(X_pre)]
    P = [lead + r for r in _frac(X_post)]
    e = [Fraction(float(v)) for v in resid]
    n, q = len(Z), len(Z[0])
    S = [[sum(Z[t][i] * Z[t][j] for t in range(n)) / n for j in range(q)]
         for i in range(q)]
    g = [[Z[t][i] * e[t] for i in range(q)] for t in range(n)]
    gbar = [sum(g[t][i] for t in range(n)) / n for i in range(q)]
    g = [[g[t][i] - gbar[i] for i in range(q)] for t in range(n)]
    Phi = [[sum(g[t][i] * g[t][j] for t in range(n)) / n for j in range(q)]
           for i in range(q)]
    for lag in range(1, min(K, n - 1) + 1):
        w = 1 - Fraction(lag, K + 1)
        G = [[sum(g[t][i] * g[t - lag][j] for t in range(lag, n)) / n
              for j in range(q)] for i in range(q)]
        Phi = [[Phi[i][j] + w * (G[i][j] + G[j][i]) for j in range(q)]
               for i in range(q)]
    out = []
    for p in P:
        a = _solve(S, p)
        out.append(sum(a[i] * Phi[i][j] * a[j]
                       for i in range(q) for j in range(q)) / n)
    return out


def _rel_err(computed, exact):
    return max(abs(Fraction(float(c)) - x) / x for c, x in zip(computed, exact))


def _parts(seed, support=SUPPORT, t0=T0):
    """Pre and post support columns and the level-free OLS residual."""
    y, X = _panel(seed, t0=t0)
    resid = y[:t0] - _ols(y, X, t0, support)[:t0]
    return X[:t0][:, support], resid, X[t0:][:, support]


def _level_tol(level, sd=1.0):
    """Relative movement the stored data allow at ``level``.

    A bootstrap pre-period is rebuilt at the level, so each of its entries
    carries a rounding of ``eps * level / 2``; against residuals of size
    ``sd`` that is a relative error of ``eps * level / sd``. The factor 1024
    covers its amplification through the refit and the sandwich. The defect
    this file fixes moved the intervals by 1e-2 and more at every level.
    """
    return 1024 * EPS * (1.0 + level / sd)


# ---------------------------------------------------------------------------
# The reproduction: the incident, small
# ---------------------------------------------------------------------------

class TestTheReproduction:
    """Ten donors, 18 pre-periods, 8 post-periods, a fit with a constant on
    four donors. Adding a level to every series must leave the intervals for
    the effect where they were."""

    @pytest.mark.parametrize("seed", [24, 3])
    @pytest.mark.parametrize("level", [10.0, 1e3, 1e6, 1e8])
    def test_the_intervals_do_not_move_with_the_level(self, seed, level):
        y, X = _panel(seed)
        base = _intervals(y, X)
        moved = _intervals(y + level, X + level)
        sd = float(np.std(y[:T0] - _ols(y, X, T0, SUPPORT)[:T0]))
        tol = _level_tol(level, sd)
        assert moved["studentization"] == base["studentization"] == "sandwich"
        assert moved["n_degenerate"] == base["n_degenerate"] == 0
        np.testing.assert_allclose(moved["se"], base["se"], rtol=tol)
        for key in ("eq_lower", "eq_upper", "sy_lower", "sy_upper"):
            width = base["effect"]["eq_upper"] - base["effect"]["eq_lower"]
            np.testing.assert_allclose(
                moved["effect"][key], base["effect"][key],
                atol=tol * float(np.max(np.abs(width))))

    @pytest.mark.parametrize("seed", [24, 3])
    def test_no_draw_is_lost_to_a_negative_variance(self, seed):
        # At a level of 1e6 the old sandwich returned a negative variance on
        # 195 of its 200 calls for the first panel, the original sample's
        # among them: the standard errors were not numbers, and 175 of the
        # 199 draws were discarded as degenerate.
        y, X = _panel(seed)
        out = _intervals(y + 1e6, X + 1e6, n_boot=199)
        assert out["n_degenerate"] == 0
        assert out["n_boot_effective"] == 199
        assert np.all(np.isfinite(out["se"]))


# ---------------------------------------------------------------------------
# Cause 1: the constant belongs to the regressors of a fit that has one
# ---------------------------------------------------------------------------

class TestTheConstantIsARegressor:
    @pytest.mark.parametrize("seed", [24, 3, 7])
    def test_with_a_constant_it_is_the_exact_sandwich_with_the_constant(self, seed):
        X_pre, e, X_post = _parts(seed)
        K = _hac_bandwidth(T0)
        got = _prediction_variance(X_pre, e, X_post, K, intercept=True)
        assert _rel_err(got, _exact_variance(X_pre, e, X_post, K, True)) < 1e-11

    @pytest.mark.parametrize("seed", [24, 3, 7])
    def test_without_a_constant_it_is_the_exact_sandwich_without_one(self, seed):
        X_pre, e, X_post = _parts(seed)
        K = _hac_bandwidth(T0)
        got = _prediction_variance(X_pre, e, X_post, K, intercept=False)
        assert _rel_err(got, _exact_variance(X_pre, e, X_post, K, False)) < 1e-11

    def test_the_two_forms_differ(self):
        # The constant is not a refinement: on the first panel the variance
        # with it is 0.96 to 5.05 times the variance without, by post-period.
        X_pre, e, X_post = _parts(24)
        K = _hac_bandwidth(T0)
        with_c = _prediction_variance(X_pre, e, X_post, K, intercept=True)
        without = _prediction_variance(X_pre, e, X_post, K, intercept=False)
        ratio = with_c / without
        assert ratio.min() < 1.0 and ratio.max() > 5.0

    def test_the_exact_form_with_a_constant_is_level_free(self):
        # The identity the fix rests on, checked where no rounding can blur
        # it: [1, X + c] = [1, X] A with A invertible, so the sandwich of the
        # regression with a constant is the same rational number at every c.
        X_pre, e, X_post = _parts(24)
        K = _hac_bandwidth(T0)
        base = _exact_variance(X_pre, e, X_post, K, True)
        for level in (10.0, 1e6):
            assert _exact_variance(X_pre + level, e, X_post + level, K, True) == base

    def test_the_exact_form_without_a_constant_moves_with_the_level(self):
        # The same check on the form the library used to apply to every fit.
        X_pre, e, X_post = _parts(24)
        K = _hac_bandwidth(T0)
        base = _exact_variance(X_pre, e, X_post, K, False)
        moved = _exact_variance(X_pre + 10.0, e, X_post + 10.0, K, False)
        ratios = [float(m / b) for m, b in zip(moved, base)]
        assert min(ratios) < 0.62 and max(ratios) > 4.4

    @pytest.mark.parametrize("K", [0, 1, 2, 5, T0 - 1, T0, T0 + 3])
    def test_every_bandwidth_matches_the_exact_sandwich(self, K):
        # The lag weights are 1 - l / (K + 1) over the lags the sample has,
        # also when K runs past the sample.
        X_pre, e, X_post = _parts(7)
        for intercept in (True, False):
            got = _prediction_variance(X_pre, e, X_post, K, intercept=intercept)
            exact = _exact_variance(X_pre, e, X_post, K, intercept)
            assert _rel_err(got, exact) < 1e-11


# ---------------------------------------------------------------------------
# Cause 2: the variance is formed from an orthogonal factor of shifted columns
# ---------------------------------------------------------------------------

class TestTheVarianceAtALevel:
    @pytest.mark.parametrize("seed", [24, 3, 7])
    @pytest.mark.parametrize("level", [10.0, 1e3, 1e6, 1e8, float(2 ** 40)])
    def test_a_stored_level_changes_no_bit(self, seed, level):
        # The columns are differenced against their first pre-period row
        # before anything else is computed. For a panel on the grid of 2**-10
        # and a level its entries store exactly, those differences are the
        # same floating-point numbers at every level, and so is the variance.
        X_pre, e, X_post = _parts(seed)
        assert np.array_equal((X_pre + level) - level, X_pre)
        K = _hac_bandwidth(T0)
        base = _prediction_variance(X_pre, e, X_post, K, intercept=True)
        moved = _prediction_variance(X_pre + level, e, X_post + level, K,
                                     intercept=True)
        assert np.array_equal(moved, base)

    @pytest.mark.parametrize("level", [1e6, 1e8, 1e12])
    def test_it_is_the_exact_value_at_a_level(self, level):
        X_pre, e, X_post = _parts(24)
        K = _hac_bandwidth(T0)
        got = _prediction_variance(X_pre + level, e, X_post + level, K,
                                   intercept=True)
        exact = _exact_variance(X_pre + level, e, X_post + level, K, True)
        assert _rel_err(got, exact) < 1e-11

    def test_it_is_exact_on_nearly_parallel_donors(self):
        # Two donors that share a large component and differ by a small one.
        # The regressors have a condition number of 1.3e7 and their
        # cross-product matrix one of 1.7e14. Measured on this panel: errors of
        # 2.1e-9 with the constant and 4.8e-9 without, where the inverse of the
        # cross-product returned 50.3, -56.1 and 16.9 for variances of 0.027,
        # 0.126 and 0.024.
        rng = np.random.default_rng(5)
        common = np.round(rng.standard_normal(T0 + N_POST) * 1024) / 1024
        small = np.round(rng.standard_normal((T0 + N_POST, 2)) * 1024) / 2 ** 33
        X = common[:, None] + small
        e = np.round(rng.standard_normal(T0) * 1024) / 1024
        K = _hac_bandwidth(T0)
        for intercept in (True, False):
            got = _prediction_variance(X[:T0], e, X[T0:], K, intercept=intercept)
            exact = _exact_variance(X[:T0], e, X[T0:], K, intercept)
            assert _rel_err(got, exact) < 1e-7

    @pytest.mark.parametrize("seed", range(6))
    def test_a_first_row_far_from_the_others_is_a_usable_origin(self, seed):
        # The origin subtracted first is a row of the data, and here it is the
        # worst one: 1e9 away from every other, which makes it a leverage
        # point of the regression whatever origin is used. Measured over these
        # six panels: errors up to 4.1e-8, and up to 1.4e-7 when the column
        # means are left in.
        t0, n_post = 60, 4
        rng = np.random.default_rng(seed)
        X = np.round(rng.standard_normal((t0 + n_post, 4)) * 1024) / 1024
        X[0] += 1e9
        e = np.round(rng.standard_normal(t0) * 1024) / 1024
        got = _prediction_variance(X[:t0], e, X[t0:], 2, intercept=True)
        assert _rel_err(got, _exact_variance(X[:t0], e, X[t0:], 2, True)) < 1e-6

    @pytest.mark.parametrize("jump", [0.0, 1e3, 1e9])
    def test_the_columns_that_are_factored_have_no_mean(self, monkeypatch, jump):
        # The second pass of the centring: what reaches the factorization is a
        # constant column and donor columns orthogonal to it, to the rounding
        # of one mean. With the first row far away the shift alone leaves an
        # offset of the size of the jump on every other row.
        X_pre, e, X_post = _parts(24)
        X_pre = X_pre.copy()
        X_pre[0] += jump
        seen = []
        real = inferutils._dgeqrf
        monkeypatch.setattr(
            inferutils, "_dgeqrf",
            lambda a, **kw: (seen.append(np.array(a)), real(a, **kw))[1])
        assert _prediction_variance(X_pre, e, X_post, 2, intercept=True) is not None
        Z = seen[0]
        assert np.array_equal(Z[:, 0], np.ones(T0))
        sums = np.abs(Z[:, 1:].sum(axis=0))
        assert np.all(sums <= 8 * T0 * EPS * np.abs(Z[:, 1:]).max(axis=0))

    @pytest.mark.parametrize("k", [-47, 47])
    @pytest.mark.parametrize("intercept", [True, False])
    def test_a_donor_in_far_smaller_or_larger_units_is_still_a_regressor(
            self, k, intercept):
        # 2**47 is 1.4e14. A column is judged dependent against its own
        # length; judged against the longest column, this one would be
        # dropped and the sandwich refused.
        X_pre, e, X_post = _parts(24)
        A, B = X_pre.copy(), X_post.copy()
        A[:, 2] *= 2.0 ** k
        B[:, 2] *= 2.0 ** k
        K = _hac_bandwidth(T0)
        got = _prediction_variance(A, e, B, K, intercept=intercept)
        assert got is not None
        assert _rel_err(got, _exact_variance(A, e, B, K, intercept)) < 1e-11

    @given(seed=st.integers(0, 10_000), level=st.integers(-2 ** 30, 2 ** 30),
           q=st.integers(1, 6), K=st.integers(0, 6))
    @example(seed=24, level=10 ** 6, q=4, K=2)
    @SLOW
    def test_property_a_stored_level_changes_no_bit(self, seed, level, q, K):
        X_pre, e, X_post = _parts(seed, support=np.arange(q))
        base = _prediction_variance(X_pre, e, X_post, K, intercept=True)
        moved = _prediction_variance(X_pre + float(level), e,
                                     X_post + float(level), K, intercept=True)
        assert base is not None and np.array_equal(moved, base)

    @given(seed=st.integers(0, 10_000), q=st.integers(1, 6),
           K=st.integers(0, T0 + 2), intercept=st.booleans(),
           spread=st.integers(0, 24))
    @SLOW
    def test_property_the_variance_is_never_negative(self, seed, q, K,
                                                     intercept, spread):
        # It is a sum of squares, so no input can make it negative, the
        # nearly collinear supports that ``spread`` builds included.
        X_pre, e, X_post = _parts(seed, support=np.arange(q))
        X_pre = X_pre.copy()
        X_post = X_post.copy()
        if q > 1:
            X_pre[:, 1] = X_pre[:, 0] + X_pre[:, 1] / 2.0 ** spread
            X_post[:, 1] = X_post[:, 0] + X_post[:, 1] / 2.0 ** spread
        v = _prediction_variance(X_pre, e, X_post, K, intercept=intercept)
        assert v is not None
        assert v.shape == (N_POST,) and np.all(np.isfinite(v)) and np.all(v >= 0.0)

    @given(seed=st.integers(0, 10_000), k=st.integers(-8, 8),
           intercept=st.booleans())
    @SLOW
    def test_property_one_columns_units_do_not_matter(self, seed, k, intercept):
        # Recording one donor in other units rescales its coefficient and
        # nothing else. An orthogonal factorization is stable column by
        # column, so the variance holds to rounding at every 10**k.
        X_pre, e, X_post = _parts(seed)
        K = _hac_bandwidth(T0)
        base = _prediction_variance(X_pre, e, X_post, K, intercept=intercept)
        A, B = X_pre.copy(), X_post.copy()
        A[:, 0] *= 10.0 ** k
        B[:, 0] *= 10.0 ** k
        moved = _prediction_variance(A, e, B, K, intercept=intercept)
        np.testing.assert_allclose(moved, base, rtol=1e-9)

    @given(seed=st.integers(0, 10_000), k=st.integers(-8, 8),
           intercept=st.booleans())
    @SLOW
    def test_property_common_units_scale_the_variance_by_their_square(
            self, seed, k, intercept):
        X_pre, e, X_post = _parts(seed)
        K = _hac_bandwidth(T0)
        s = 10.0 ** k
        base = _prediction_variance(X_pre, e, X_post, K, intercept=intercept)
        moved = _prediction_variance(X_pre * s, e * s, X_post * s, K,
                                     intercept=intercept)
        np.testing.assert_allclose(moved, base * s * s, rtol=1e-9)


# ---------------------------------------------------------------------------
# Edges: supports on which the sandwich is not defined
# ---------------------------------------------------------------------------

class TestSupportsWithoutASandwich:
    def test_an_empty_support_has_none(self):
        e = np.ones(T0)
        for intercept in (True, False):
            assert _prediction_variance(np.empty((T0, 0)), e,
                                        np.empty((N_POST, 0)), 2,
                                        intercept=intercept) is None

    def test_the_constant_counts_against_the_pre_periods(self):
        # T0 - 1 donors and a constant leave no residual degree of freedom.
        rng = np.random.default_rng(0)
        X = rng.standard_normal((T0 + 2, T0 - 1))
        e = rng.standard_normal(T0)
        assert _prediction_variance(X[:T0], e, X[T0:], 2, intercept=True) is None
        assert _prediction_variance(X[:T0], e, X[T0:], 2,
                                    intercept=False) is not None
        assert _prediction_variance(
            np.column_stack([X[:T0], X[:T0, 0] ** 2]), e,
            np.column_stack([X[T0:], X[T0:, 0] ** 2]), 2, intercept=False) is None

    @pytest.mark.parametrize("level", [0.0, 3.0, 1e8])
    def test_a_donor_that_does_not_vary_is_the_constant(self, level):
        # With a constant in the fit a flat donor adds no column, at any level.
        X_pre, e, X_post = _parts(24)
        A, B = X_pre.copy(), X_post.copy()
        A[:, 1] = 0.7 + level
        B[:, 1] = 0.7 + level
        assert _prediction_variance(A, e, B, 2, intercept=True) is None

    @pytest.mark.parametrize("intercept", [True, False])
    @pytest.mark.parametrize("k", [-8, 0, 8])
    def test_a_repeated_donor_has_none(self, intercept, k):
        # The second copy is judged against its own length, so the answer is
        # the same in every unit.
        X_pre, e, X_post = _parts(24)
        A, B = X_pre.copy(), X_post.copy()
        A[:, 3] = A[:, 0] * 10.0 ** k
        B[:, 3] = B[:, 0] * 10.0 ** k
        assert _prediction_variance(A, e, B, 2, intercept=intercept) is None

    def test_a_single_donor_and_three_pre_periods(self):
        X = np.array([[1.0], [2.0], [4.0], [3.0], [5.0]])
        e = np.array([0.5, -1.0, 0.5])
        for intercept in (True, False):
            got = _prediction_variance(X[:3], e, X[3:], 1, intercept=intercept)
            exact = _exact_variance(X[:3], e, X[3:], 1, intercept)
            assert _rel_err(got, exact) < 1e-12

    def test_a_support_without_a_sandwich_falls_back_and_says_so(self):
        y, X = _panel(24)
        X = X.copy()
        X[:, 1] = 2.0                       # a flat donor inside the support
        out = _intervals(y, X)
        assert out["studentization"] == "sigma2"
        assert np.allclose(out["se"], out["se"][0])

    @pytest.mark.parametrize("bad", [np.nan, np.inf, 1e200])
    @pytest.mark.parametrize("intercept", [True, False])
    def test_a_column_without_a_finite_length_has_none(self, bad, intercept):
        # A column whose length is not a finite number has no factorization:
        # an entry that is not a number, or one whose square overflows.
        X_pre, e, X_post = _parts(24)
        A = X_pre.copy()
        A[5, 2] = bad
        assert _prediction_variance(A, e, X_post, 2, intercept=intercept) is None


# ---------------------------------------------------------------------------
# One factorization per support: computed once, never borrowed
# ---------------------------------------------------------------------------

class TestOneFactorPerSupport:
    """The factor of a support's regressors does not read the residual, so the
    bootstrap computes the original support's once. A draw that selects another
    support is studentized with that support's own factor."""

    OTHER = np.array([0, 1, 4, 5])

    def _run(self, monkeypatch, pick, n_boot=24):
        y, X = _panel(24)
        factored, used, picked = [], [], []
        real_factor, real_variance = inferutils._sandwich_factor, inferutils._sandwich_variance

        def factor(X_pre, X_post, intercept=True):
            factored.append(np.array(X_pre, copy=True))
            return real_factor(X_pre, X_post, intercept=intercept)

        def variance(Q, A, resid, K):
            used.append((Q, A))
            return real_variance(Q, A, resid, K)

        def refit(y_boot):
            cols = pick(len(picked))
            picked.append(cols)
            return _ols(y_boot, X, T0, cols), cols

        monkeypatch.setattr(inferutils, "_sandwich_factor", factor)
        monkeypatch.setattr(inferutils, "_sandwich_variance", variance)
        out = pda_prediction_intervals(
            y, X, T0, counterfactual=_ols(y, X, T0, SUPPORT), support=SUPPORT,
            refit=refit, n_boot=n_boot, seed=0)
        return X, out, factored, used, picked

    def test_a_bootstrap_that_keeps_the_support_factors_once(self, monkeypatch):
        X, out, factored, used, picked = self._run(monkeypatch, lambda b: SUPPORT)
        assert len(picked) == 24 and out["n_degenerate"] == 0
        assert len(factored) == 1
        assert np.array_equal(factored[0], X[:T0][:, SUPPORT])
        assert len(used) == 25                      # the sample and 24 draws
        assert all(Q is used[0][0] and A is used[0][1] for Q, A in used)

    def test_a_draw_with_another_support_gets_its_own_factor(self, monkeypatch):
        X, out, factored, used, picked = self._run(
            monkeypatch, lambda b: self.OTHER if b % 3 == 1 else SUPPORT)
        others = [b for b, cols in enumerate(picked)
                  if np.array_equal(cols, self.OTHER)]
        assert len(others) == 8
        assert len(factored) == 1 + len(others)
        assert all(np.array_equal(f, X[:T0][:, self.OTHER]) for f in factored[1:])
        for b, cols in enumerate(picked):
            cols = np.sort(cols)
            Q, A = _sandwich_factor(X[:T0][:, cols], X[T0:][:, cols], True)
            got_Q, got_A = used[1 + b]
            assert np.array_equal(got_Q, Q) and np.array_equal(got_A, A)

    def test_the_same_donors_in_another_order_share_the_factor(self, monkeypatch):
        # Forward selection reports its donors in the order it chose them, and
        # a draw that chooses the same ones in another order has the same
        # regressors. The columns are taken in sorted order, so it is given the
        # original factor and no second factorization.
        X, out, factored, used, picked = self._run(
            monkeypatch, lambda b: np.roll(SUPPORT[::-1], b), n_boot=6)
        assert len({tuple(cols) for cols in picked}) == 4
        assert len(factored) == 1
        assert all(Q is used[0][0] for Q, _ in used)

    def test_the_intervals_do_not_depend_on_the_order_of_the_support(self):
        # One fit, reported with its donors in three orders: the same bits.
        y, X = _panel(24)
        cf = _ols(y, X, T0, SUPPORT)

        def run(order):
            order = np.array(order)
            return pda_prediction_intervals(
                y, X, T0, counterfactual=cf, support=order,
                refit=lambda yb: (_ols(yb, X, T0, SUPPORT), order),
                n_boot=49, seed=0)

        base = run(SUPPORT)
        for order in ([3, 1, 0, 2], [2, 3, 1, 0]):
            got = run(order)
            assert np.array_equal(got["se"], base["se"])
            for block in ("effect", "counterfactual"):
                for key in ("eq_lower", "eq_upper", "sy_lower", "sy_upper"):
                    assert np.array_equal(got[block][key], base[block][key]), key

    def test_a_support_given_out_of_order_is_factored_in_sorted_order(self, monkeypatch):
        y, X = _panel(24)
        seen = []
        real = inferutils._sandwich_factor
        monkeypatch.setattr(
            inferutils, "_sandwich_factor",
            lambda A, B, intercept=True: (seen.append(np.array(A)),
                                          real(A, B, intercept=intercept))[1])
        _intervals(y, X, support=np.array([3, 1, 0, 2]), n_boot=4)
        assert np.array_equal(seen[0], X[:T0][:, SUPPORT])

    def test_the_two_steps_compose_to_the_variance(self):
        X_pre, e, X_post = _parts(24)
        for intercept in (True, False):
            Q, A = _sandwich_factor(X_pre, X_post, intercept)
            assert Q.shape == (T0, 4 + intercept) and A.shape == (4 + intercept, N_POST)
            assert np.array_equal(
                _sandwich_variance(Q, A, e, 2),
                _prediction_variance(X_pre, e, X_post, 2, intercept=intercept))

    def test_the_factor_is_orthonormal_and_reproduces_the_post_rows(self):
        # Q'Q = I, and Q A = Z (Z'Z)^-1 Z_post', the projection weights of each
        # post-period row on the pre-period rows.
        X_pre, e, X_post = _parts(3)
        Q, A = _sandwich_factor(X_pre, X_post, True)
        assert np.max(np.abs(Q.T @ Q - np.eye(5))) < 64 * EPS
        Z = np.column_stack([np.ones(T0), X_pre])
        P = np.column_stack([np.ones(N_POST), X_post])
        hat = Z @ np.linalg.solve(Z.T @ Z, P.T)
        assert np.max(np.abs(Q @ A - hat)) < 1e-10


# ---------------------------------------------------------------------------
# Cause 3: the interpolation guard is relative to the outcome, with no floor
# ---------------------------------------------------------------------------

class TestUnits:
    @pytest.mark.parametrize("k", [-8, -6, -3, 3, 6, 8])
    def test_the_intervals_scale_with_the_units(self, k):
        # The first panel in units of 1e-8 was refused as an interpolating
        # fit: its residual variance, 2.21e-17, sat under an absolute 1e-12.
        y, X = _panel(24)
        s = 10.0 ** k
        base = _intervals(y, X)
        moved = _intervals(y * s, X * s)
        assert moved["n_degenerate"] == base["n_degenerate"]
        np.testing.assert_allclose(moved["se"], base["se"] * s, rtol=1e-9)
        for key in ("eq_lower", "eq_upper", "sy_lower", "sy_upper"):
            np.testing.assert_allclose(moved["effect"][key],
                                       base["effect"][key] * s,
                                       rtol=1e-7, atol=1e-9 * s)

    @given(seed=st.integers(0, 200), k=st.integers(-8, 8))
    @example(seed=24, k=-8)
    @settings(max_examples=15, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    def test_property_the_standard_error_scales_with_the_units(self, seed, k):
        y, X = _panel(seed)
        s = 10.0 ** k
        base = _intervals(y, X, n_boot=19)
        moved = _intervals(y * s, X * s, n_boot=19)
        np.testing.assert_allclose(moved["se"], base["se"] * s, rtol=1e-9)

    @pytest.mark.parametrize("k", [-8, -3, 0, 3, 8])
    @pytest.mark.parametrize("level", [0.0, 1e6, 1e10])
    def test_an_interpolating_fit_is_refused_in_every_unit(self, k, level):
        # 17 donors and a constant on 18 pre-periods reproduce the treated
        # series, whatever it is measured in and wherever it sits. At a level
        # of 1e10 the residual is the rounding of the stored series, about
        # 1e-6, and its variance is no longer small against the outcome's:
        # there the residual is judged against the rounding of its own terms.
        rng = np.random.default_rng(0)
        s = 10.0 ** k
        X = (np.round(rng.standard_normal((T0 + 4, T0 - 1)) * 1024) / 1024 + level) * s
        y = (np.round(rng.standard_normal(T0 + 4) * 1024) / 1024 + level) * s
        support = np.arange(T0 - 1)
        with pytest.raises(MlsynthEstimationError, match="interpolates"):
            pda_prediction_intervals(
                y, X, T0, counterfactual=_ols(y, X, T0, support),
                support=support, refit=_refit(X, T0, support), n_boot=9, seed=0)

    @pytest.mark.parametrize("k", [-60, -8, 0, 8, 60])
    def test_a_flat_series_fitted_to_its_last_bit_is_refused(self, k):
        # The outcome has no variance to compare the residual with, and the
        # residual is one rounding of the outcome: nothing to studentize by.
        # At 2**60 that rounding is 256, which no absolute cut-off calls zero.
        s = 2.0 ** k
        y = np.full(T0 + 3, s)
        X = np.random.default_rng(1).standard_normal((T0 + 3, 2))
        cf = y * (1.0 + EPS)
        assert float(np.var(y[:T0])) == 0.0 and np.all(cf != y)
        with pytest.raises(MlsynthEstimationError, match="interpolates"):
            pda_prediction_intervals(
                y, X, T0, counterfactual=cf, support=[0],
                refit=lambda yb: (cf, np.array([0])), n_boot=9, seed=0)

    @pytest.mark.parametrize("level", [1e6, 1e8])
    def test_a_real_residual_at_a_level_is_not_refused(self, level):
        # The rounding clause must not take a fit with a residual of ordinary
        # size for an interpolating one because the series sits far from zero.
        y, X = _panel(24)
        out = _intervals(y + level, X + level, n_boot=9)
        assert np.all(np.isfinite(out["se"])) and np.all(out["se"] > 0.4)

    def test_a_flat_series_with_a_real_residual_is_not_refused(self):
        # A flat outcome is not by itself an interpolated one.
        rng = np.random.default_rng(2)
        y = np.full(T0 + 3, 4.0)
        X = rng.standard_normal((T0 + 3, 2))
        cf = y + 0.25 * rng.standard_normal(T0 + 3)
        out = pda_prediction_intervals(
            y, X, T0, counterfactual=cf, support=[0],
            refit=lambda yb: (cf, np.array([0])), n_boot=9, seed=0)
        assert np.all(np.isfinite(out["se"])) and np.all(out["se"] > 0)


# ---------------------------------------------------------------------------
# The argument: validated, recorded, and set by each PDA variant
# ---------------------------------------------------------------------------

class TestTheInterceptArgument:
    def test_the_result_records_it(self):
        y, X = _panel(24)
        assert _intervals(y, X)["intercept"] is True
        out = pda_prediction_intervals(
            y, X, T0, counterfactual=_ols(y, X, T0, SUPPORT, intercept=False),
            support=SUPPORT, refit=_refit(X, T0, SUPPORT, intercept=False),
            n_boot=19, seed=0, intercept=False)
        assert out["intercept"] is False

    def test_it_defaults_to_a_fit_with_a_constant(self):
        y, X = _panel(24)
        a = _intervals(y, X)
        b = _intervals(y, X, intercept=True)
        assert np.array_equal(a["se"], b["se"])

    def test_it_changes_the_standard_error(self):
        y, X = _panel(24)
        a = _intervals(y, X, intercept=True)
        b = _intervals(y, X, intercept=False)
        assert not np.allclose(a["se"], b["se"], rtol=1e-3)

    @pytest.mark.parametrize("bad", [None, 1, 0, "yes", 1.0, [True]])
    def test_a_value_that_is_not_a_boolean_is_refused(self, bad):
        y, X = _panel(24)
        with pytest.raises(MlsynthConfigError, match="intercept"):
            _intervals(y, X, intercept=bad)

    def test_a_numpy_boolean_is_accepted(self):
        y, X = _panel(24)
        assert _intervals(y, X, n_boot=9, intercept=np.True_)["intercept"] is True

    @pytest.mark.parametrize("method, kw, expected", [
        (orchestration.HCW, {}, True),
        (orchestration.FS, {"fs_intercept": False}, False),
        (orchestration.FS, {"fs_intercept": True}, True),
        (orchestration.LASSO, {"lasso_criterion": "cv"}, True),
        (orchestration.LASSO, {"lasso_criterion": "mbic"}, False),
        (orchestration.L2, {}, True),
        (orchestration.RF, {"rf_kwargs": {"n_estimators": 20}}, True),
    ])
    def test_each_variant_passes_its_own_convention(self, monkeypatch, method,
                                                    kw, expected):
        seen = {}
        real = orchestration.pda_prediction_intervals

        def spy(*args, **kwargs):
            seen["intercept"] = kwargs.get("intercept", "absent")
            kwargs["n_boot"] = 5
            return real(*args, **kwargs)

        monkeypatch.setattr(orchestration, "pda_prediction_intervals", spy)
        y, X = _panel(24, n_donors=6)
        inputs = SimpleNamespace(y=y, X=X, T0=T0,
                                 donor_labels=np.array([f"d{j}" for j in range(6)]))
        fit = orchestration.run_pda(inputs, [method], None, 0.05,
                                    prediction_intervals=True, pi_n_boot=5,
                                    pi_seed=0, **kw)[method]
        assert seen["intercept"] is expected
        assert fit.prediction_intervals["intercept"] is expected

    @pytest.mark.parametrize("method, kw", [
        (orchestration.HCW, {}),
        (orchestration.LASSO, {"lasso_criterion": "cv"}),
    ])
    @pytest.mark.parametrize("level", [1e3, 1e6])
    def test_a_variant_with_a_constant_gives_level_free_intervals(
            self, method, kw, level):
        # End to end through the PDA fit: selection, refit and sandwich.
        y, X = _panel(24)
        labels = np.array([f"d{j}" for j in range(X.shape[1])])

        def run(c):
            inputs = SimpleNamespace(y=y + c, X=X + c, T0=T0, donor_labels=labels)
            return orchestration.run_pda(
                inputs, [method], None, 0.05, prediction_intervals=True,
                pi_n_boot=49, pi_seed=0, **kw)[method].prediction_intervals

        base, moved = run(0.0), run(level)
        assert moved["studentization"] == base["studentization"] == "sandwich"
        assert moved["n_degenerate"] == base["n_degenerate"]
        if method == orchestration.LASSO:
            # The LASSO path is solved to a tolerance of its own, so only the
            # original sample's standard error is compared, and to that.
            np.testing.assert_allclose(moved["se"], base["se"], rtol=1e-6)
            return
        tol = _level_tol(level)
        np.testing.assert_allclose(moved["se"], base["se"], rtol=tol)
        width = base["effect"]["eq_upper"] - base["effect"]["eq_lower"]
        np.testing.assert_allclose(
            moved["effect"]["eq_upper"] - moved["effect"]["eq_lower"], width,
            rtol=tol)


# ---------------------------------------------------------------------------
# Silence
# ---------------------------------------------------------------------------

def test_the_helper_prints_nothing(capsys):
    X_pre, e, X_post = _parts(24)
    _prediction_variance(X_pre, e, X_post, 2, intercept=True)
    y, X = _panel(24)
    _intervals(y, X, n_boot=9)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""

