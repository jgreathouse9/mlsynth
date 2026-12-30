"""The HCW best subset does not depend on the level of the data.

Every HCW model has an intercept, so adding a constant to the treated series,
to every donor, or a different constant to each donor leaves each subset's
residuals unchanged. The selected subset, its coefficients, the counterfactual
(up to the shift) and the reported certificate are therefore the same at every
level. This file is the ladder of the root-cause analysis in
https://github.com/jgreathouse9/mlsynth/issues/1447, where a common level of
1,000 on a panel whose series have a standard deviation near 2 returned a
different subset, reported as certified.

Four places formed quantities at the level of the data, and each has its own
test here:

* the subset scorer (``_subset_rss``), ``y'y - b'G^+ b`` on the cross-products
  of ``[1, X]``, which scores the warm start's incumbents;
* the search, which swept the intercept out of the cross-products of
  ``[1, X, y]`` by subtraction;
* the warm start's centred products (``_centered_gram``), the same subtraction;
* the refit in ``fit_hcw``, least squares on ``[1, X]`` at the data's level.

The oracles are independent of the code under test: exact rational arithmetic
on the floats as given for the residual sums of squares, and a brute-force
search over every subset scored by least squares on centred data.

The panels are simulated. ``_panel`` draws three common factors, loadings,
idiosyncratic noise and a treated series that loads on four donors.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PDA
from mlsynth.exceptions import MlsynthEstimationError
from mlsynth.utils.pda_helpers.hcw.estimation import (
    _all_in_rss,
    _augmented,
    _best_subset_bnb,
    _best_subset_exhaustive,
    _centered_gram,
    _gram,
    _resolve_nvmax,
    _subset_rss,
    _sweep,
    best_subset_select,
    fit_hcw,
    info_criterion,
)

# An information criterion is n * log(rss / n) plus a penalty, so 1e-6 here is a
# relative error of about 1e-6 / n in a residual sum of squares.
_IC_TOL = 1e-6

# Adding a level c to a series rounds each value to the nearest float at c, an
# error of up to eps * |c| / 2 that is in the data before any code runs. A
# fitted line moves by that much times the conditioning of the selected donors;
# this is the multiple allowed.
_SHIFT_ROUNDING = 1e4


# =========================================================================
# PANELS AND ORACLES
# =========================================================================

def _panel(seed, n_donors=10, T0=18, n_post=0, k=4, noise=0.5):
    """Factor panel: ``(y, X)`` over ``T0 + n_post`` periods.

    The pre-period draws come first and in a fixed order, so the pre-period of
    a panel does not depend on ``n_post``.
    """
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((T0, 3))
    L = rng.standard_normal((3, n_donors))
    X = F @ L + rng.standard_normal((T0, n_donors))
    kk = min(k, n_donors)
    beta = np.zeros(n_donors)
    beta[rng.choice(n_donors, size=kk, replace=False)] = rng.uniform(0.5, 1.5, size=kk)
    y = X @ beta + noise * rng.standard_normal(T0)
    if n_post:
        post = np.random.default_rng([seed, 1])
        Xp = post.standard_normal((n_post, 3)) @ L + post.standard_normal((n_post, n_donors))
        yp = Xp @ beta + noise * post.standard_normal(n_post)
        X, y = np.vstack([X, Xp]), np.concatenate([y, yp])
    return y, X


def _exact_rss(y, X, cols) -> Fraction:
    """Residual sum of squares of ``y`` on ``[1, X[:, cols]]``, exactly.

    The floats are taken as given and every operation is rational: exact
    centring, exact cross-products, Gaussian elimination over the rationals.
    The donors in ``cols`` must be linearly independent after centring.
    """
    n = len(y)
    yf = [Fraction(float(v)) for v in y]
    ybar = sum(yf) / n
    yc = [v - ybar for v in yf]
    Xc = []
    for j in cols:
        col = [Fraction(float(v)) for v in X[:, j]]
        m = sum(col) / n
        Xc.append([v - m for v in col])
    k = len(Xc)
    b = [sum(u * v for u, v in zip(Xc[i], yc)) for i in range(k)]
    aug = [[sum(u * v for u, v in zip(Xc[i], Xc[j])) for j in range(k)] + [b[i]]
           for i in range(k)]
    for i in range(k):
        piv = next(r for r in range(i, k) if aug[r][i] != 0)
        aug[i], aug[piv] = aug[piv], aug[i]
        for r in range(k):
            if r != i:
                f = aug[r][i] / aug[i][i]
                aug[r] = [u - f * v for u, v in zip(aug[r], aug[i])]
    beta = [aug[i][k] / aug[i][i] for i in range(k)]
    return sum(v * v for v in yc) - sum(u * v for u, v in zip(b, beta))


def _direct_rss(y, X, cols) -> float:
    """Residual sum of squares from least squares on centred data."""
    cols = list(cols)
    yc = y - y.mean()
    if not cols:
        return float(yc @ yc)
    Xc = X[:, cols] - X[:, cols].mean(axis=0)
    coef, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    e = yc - Xc @ coef
    return float(e @ e)


def _direct_ic(y, X, cols, criterion="AICc") -> float:
    return info_criterion(_direct_rss(y, X, cols), len(y), len(cols) + 1, criterion)


def _oracle_ic(y, X, criterion="AICc", nvmax=None) -> float:
    """Smallest criterion over every subset of size ``1..nvmax``, by brute force."""
    n, N = X.shape
    r_max = _resolve_nvmax(nvmax, N, n)
    return min(
        (_direct_ic(y, X, combo, criterion)
         for r in range(1, r_max + 1) for combo in combinations(range(N), r)),
        default=np.inf,
    )


def _shifted(y, X, level, shape="common", seed=0):
    """The panel at a level: one constant for all series, or one per donor."""
    if shape == "common":
        return y + level, X + level
    if shape == "treated":
        return y + level, X
    if shape == "donors":
        return y, X + level
    u = np.random.default_rng([seed, 2]).uniform(-1.0, 1.0, X.shape[1])
    return y + level, X + level * u


# =========================================================================
# RUNG 0 AND 1: THE FIT, AND EVERY FIELD THAT MOVES WITH THE SUBSET
# =========================================================================

def _frame(y, X, T0):
    T, N = X.shape
    rows = [("treated", t, float(y[t]), int(t >= T0)) for t in range(T)]
    rows += [(f"d{j:02d}", t, float(X[t, j]), 0) for j in range(N) for t in range(T)]
    return pd.DataFrame(rows, columns=["unit", "time", "outcome", "treat"])


def _fit(y, X, T0, **kw):
    cfg = {"df": _frame(y, X, T0), "outcome": "outcome", "treat": "treat",
           "unitid": "unit", "time": "time", "method": "hcw",
           "display_graphs": False}
    cfg.update(kw)
    return PDA(cfg).fit().fits["hcw"]


class TestTheFitAtALevel:
    """Layer 4: the estimator's reported fields at a level against level zero."""

    T0, N_POST = 18, 8

    @pytest.mark.parametrize("seed, level", [(24, 1e3), (49, 1e3), (0, 1e8)])
    def test_every_reported_field_is_the_one_at_level_zero(self, seed, level):
        y, X = _panel(seed, T0=self.T0, n_post=self.N_POST)
        base = _fit(y, X, self.T0)
        fit = _fit(y + level, X + level, self.T0)
        sd = float(np.std(y[:self.T0]))
        assert fit.selected_donors == base.selected_donors
        assert fit.donor_weights.keys() == base.donor_weights.keys()
        for name, w in base.donor_weights.items():
            assert fit.donor_weights[name] == pytest.approx(w, abs=2e-4)
        assert fit.metadata["certified_optimal"] is True
        assert fit.metadata["optimality_gap"] == 0.0
        np.testing.assert_allclose(fit.counterfactual - level, base.counterfactual,
                                   atol=1e-5 * sd)
        assert fit.att == pytest.approx(base.att, abs=1e-5 * sd)
        assert fit.att_se == pytest.approx(base.att_se, rel=1e-4)
        assert fit.p_value == pytest.approx(base.p_value, abs=1e-4)
        np.testing.assert_allclose(fit.ci, base.ci, atol=1e-4 * sd)

    def test_the_bootstrap_refits_are_the_ones_at_level_zero(self):
        # Prediction intervals re-run the selection and the refit on every
        # bootstrap draw. ``error_paths`` holds each draw's post-period
        # prediction error before it is studentized, so it moves only if a
        # draw's donors or coefficients do. The interval endpoints follow: the
        # studentizing variance counts the fit's constant among its regressors
        # (``inferutils._prediction_variance``), so it is level-free too.
        y, X = _panel(24, T0=self.T0, n_post=self.N_POST)
        kw = dict(prediction_intervals=True, pi_n_boot=49, pi_seed=0)
        base = _fit(y, X, self.T0, **kw).prediction_intervals
        fit = _fit(y + 1e3, X + 1e3, self.T0, **kw).prediction_intervals
        sd = np.std(y[:self.T0])
        assert fit["error_paths"].shape == base["error_paths"].shape == (49, self.N_POST)
        np.testing.assert_allclose(fit["error_paths"], base["error_paths"],
                                   atol=1e-8 * sd)
        assert fit["intercept"] is True and fit["studentization"] == "sandwich"
        np.testing.assert_allclose(fit["se"], base["se"], rtol=1e-8)
        for key in ("eq_lower", "eq_upper", "sy_lower", "sy_upper"):
            np.testing.assert_allclose(fit["effect"][key], base["effect"][key],
                                       atol=1e-7 * sd)


# =========================================================================
# RUNG 2: ONE TEST PER PLACE THAT WORKED AT THE DATA'S LEVEL
# =========================================================================

_LEVELS = [0.0, 1e3, 1e4, 1e6, 1e9, -1e9]


class TestTheSubsetScorer:
    """Cause 1: ``_subset_rss`` on cross-products formed at the data's level."""

    @pytest.mark.parametrize("level", _LEVELS)
    def test_matches_exact_rational_arithmetic_on_every_subset(self, level):
        y0, X0 = _panel(3, n_donors=4, T0=8)
        y, X = y0 + level, X0 + level
        G, Zty, yty = _gram(y, X)
        for r in range(0, 5):
            for cols in combinations(range(4), r):
                exact = float(_exact_rss(y, X, cols))
                assert _subset_rss(G, Zty, yty, cols) == pytest.approx(exact, rel=1e-9), cols

    @pytest.mark.parametrize("level", [1e3, 1e4, 1e6, 1e9])
    def test_matches_exact_arithmetic_per_donor_levels(self, level):
        y0, X0 = _panel(5, n_donors=4, T0=8)
        y, X = _shifted(y0, X0, level, "per-donor", seed=5)
        G, Zty, yty = _gram(y, X)
        for cols in [(0,), (1, 3), (0, 1, 2), (0, 1, 2, 3)]:
            exact = float(_exact_rss(y, X, cols))
            assert _subset_rss(G, Zty, yty, cols) == pytest.approx(exact, rel=1e-9), cols

    def test_the_level_direction_is_never_dropped_as_rank_deficient(self):
        # At a level of 10,000 the smallest eigenvalue of [1, X]'[1, X] fell
        # under the pseudo-inverse's cut, the constant-against-level direction
        # was dropped, and the score was the residual of a fit with no
        # intercept: about twenty times the true one.
        y0, X0 = _panel(0)
        y, X = y0 + 1e4, X0 + 1e4
        G, Zty, yty = _gram(y, X)
        cols = (2, 5, 8, 9)
        ratio = _subset_rss(G, Zty, yty, cols) / _direct_rss(y, X, cols)
        assert ratio == pytest.approx(1.0, rel=1e-8)

    @pytest.mark.parametrize("search", [_best_subset_exhaustive, _best_subset_bnb])
    @pytest.mark.parametrize("level", [1e3, 1e6])
    def test_the_searches_that_score_every_subset_keep_their_optimum(self, search, level):
        # These two are the oracles of the unit suite; both read every score
        # from the subset scorer.
        for seed in range(6):
            y0, X0 = _panel(seed, n_donors=7, T0=14)
            y, X = y0 + level, X0 + level
            r_max = _resolve_nvmax(None, 7, 14)
            sel = search(*_gram(y, X), 7, 14, r_max, "AICc")
            assert _direct_ic(y, X, sel) <= _oracle_ic(y, X) + _IC_TOL, seed


class TestTheSweep:
    """Cause 2: the search's sweep of the intercept out of ``[1, X, y]'[1, X, y]``."""

    @pytest.mark.parametrize("level", [0.0, 1e6, 1e8, 1e9])
    def test_swept_residual_matches_exact_rational_arithmetic(self, level):
        y0, X0 = _panel(3, n_donors=4, T0=8)
        y, X = y0 + level, X0 + level
        G, Zty, yty = _gram(y, X)
        for cols in [(), (0,), (1, 3), (0, 1, 2), (0, 1, 2, 3)]:
            M = _augmented(G, Zty, yty, 4)
            _sweep(M, 0)
            for j in cols:
                _sweep(M, j + 1)
            exact = float(_exact_rss(y, X, cols))
            assert M[5, 5] == pytest.approx(exact, rel=1e-8), cols

    @pytest.mark.parametrize("level", [1e6, 1e8])
    def test_the_bound_of_a_subtree_is_the_all_in_residual(self, level):
        # The pruning bound at the root is the residual of the model with every
        # donor; a bound above it prunes subsets that are not ruled out.
        y0, X0 = _panel(3, n_donors=4, T0=8)
        y, X = y0 + level, X0 + level
        G, Zty, yty = _gram(y, X)
        M = _augmented(G, Zty, yty, 4)
        _sweep(M, 0)
        bound = _all_in_rss(M, [1, 2, 3, 4], 5, M[5, 5])
        assert bound == pytest.approx(float(_exact_rss(y, X, (0, 1, 2, 3))), rel=1e-8)


class TestTheWarmStartProducts:
    """Cause 3: ``_centered_gram``, the same subtraction, feeding the warm start.

    The crossover arms of the analysis found this one harmless on its own (a
    poor proposal costs nodes, not correctness), and it is fixed by the same
    change.
    """

    @pytest.mark.parametrize("level", [0.0, 1e4, 1e8])
    def test_equals_the_products_of_centred_series(self, level):
        y0, X0 = _panel(1)
        y, X = y0 + level, X0 + level
        Sxx, Sxy, syy = _centered_gram(*_gram(y, X), len(y))
        Xc, yc = X - X.mean(axis=0), y - y.mean()
        scale = float(np.abs(Xc.T @ Xc).max())
        np.testing.assert_allclose(Sxx, Xc.T @ Xc, atol=1e-10 * scale)
        np.testing.assert_allclose(Sxy, Xc.T @ yc, atol=1e-10 * scale)
        assert syy == pytest.approx(float(yc @ yc), rel=1e-10)


class TestTheSearch:
    """The default search, whose incumbents come from both of the above."""

    # (level, criterion, seeds): each group holds a panel that returned a wrong
    # subset before the fix (10 donors, 18 pre-periods).
    CASES = [
        (1e3, "AICc", (24, 49)),
        (1e3, "AIC", (0, 1, 2, 3, 4, 5, 6, 7)),
        (1e3, "BIC", (0, 1, 2, 3, 4, 5, 6, 7)),
        (1e6, "AICc", (47,)),
        (1e7, "AICc", (0, 1, 2, 3)),
        (1e8, "AICc", (0, 1)),
    ]

    @pytest.mark.parametrize("level, criterion, seeds", CASES)
    def test_returns_the_brute_force_optimum_at_a_common_level(self, level, criterion, seeds):
        for seed in seeds:
            y0, X0 = _panel(seed)
            y, X = y0 + level, X0 + level
            stats: dict = {}
            sel = best_subset_select(y, X, len(y), criterion=criterion, stats=stats)
            assert stats["certified"] is True
            assert _direct_ic(y, X, sel, criterion) <= _oracle_ic(y, X, criterion) + _IC_TOL, seed

    @pytest.mark.parametrize("seed", [24, 49])
    def test_the_reported_criterion_is_the_returned_subset_s(self, seed):
        # Before the fix the warm start scored a seven-donor support at a
        # residual of 0.20 where the true one was 0.60 (seed 49), and a
        # nine-donor support at exactly zero (seed 24, a criterion of minus
        # infinity). The search then proved nothing could beat a subset it had
        # scored wrongly, and reported it certified.
        y0, X0 = _panel(seed)
        y, X = y0 + 1e3, X0 + 1e3
        stats: dict = {}
        sel = best_subset_select(y, X, len(y), stats=stats)
        assert np.isfinite(stats["incumbent_ic"])
        assert stats["incumbent_ic"] == pytest.approx(_direct_ic(y, X, sel), abs=_IC_TOL)

    @pytest.mark.parametrize("shape", ["treated", "donors", "per-donor"])
    @pytest.mark.parametrize("level", [1e3, 1e7])
    def test_a_level_on_part_of_the_panel(self, shape, level):
        # The treated series alone, the donors alone, and a level per donor.
        for seed in range(8):
            y0, X0 = _panel(seed)
            y, X = _shifted(y0, X0, level, shape, seed)
            sel = best_subset_select(y, X, len(y))
            assert _direct_ic(y, X, sel) <= _oracle_ic(y, X) + _IC_TOL, seed

    def test_the_subset_at_a_level_is_the_subset_at_zero(self):
        # The metamorphic statement of the same thing, on the sets themselves.
        for seed in (0, 24, 47, 49):
            y0, X0 = _panel(seed)
            base = best_subset_select(y0, X0, len(y0))
            for level in (1e3, 1e5, 1e7):
                assert best_subset_select(y0 + level, X0 + level, len(y0)) == base, (seed, level)


class TestTheRefit:
    """Cause 4: ``fit_hcw``'s least squares on ``[1, X]`` at the data's level."""

    @pytest.mark.parametrize("level", [1e8, 1e9, -1e9])
    def test_one_donor_slope_is_the_ratio_of_centred_products(self, level):
        # With one donor the selection has one candidate, so this isolates the
        # refit. Its slope is sum(xc * yc) / sum(xc ** 2).
        y0, X0 = _panel(2, n_donors=1, T0=12, n_post=4)
        y, X = y0 + level, X0 + level
        T0 = 12
        xc, yc = X[:T0, 0] - X[:T0, 0].mean(), y[:T0] - y[:T0].mean()
        slope = float(xc @ yc / (xc @ xc))
        sel, beta, intercept, cf = fit_hcw(y, X, T0)
        assert sel == [0]
        assert beta[0] == pytest.approx(slope, rel=1e-7)
        base = fit_hcw(y0, X0, T0)
        np.testing.assert_allclose(cf - level, base[3], atol=1e-5 * np.std(y0[:T0]))

    @pytest.mark.parametrize("level", [1e7, 1e8])
    def test_coefficients_and_counterfactual_at_a_level(self, level):
        for seed in range(4):
            y0, X0 = _panel(seed, n_post=6)
            T0 = 18
            base = fit_hcw(y0, X0, T0)
            sel, beta, intercept, cf = fit_hcw(y0 + level, X0 + level, T0)
            sd = float(np.std(y0[:T0]))
            assert sel == base[0]
            np.testing.assert_allclose(beta, base[1], atol=1e-6)
            np.testing.assert_allclose(cf - level, base[3], atol=1e-5 * sd)
            # The intercept absorbs the shift: a + c * (1 - sum of the slopes).
            assert intercept == pytest.approx(
                base[2] + level * (1.0 - beta.sum()), abs=1e-5 * sd + 1e-9 * abs(level))

    def test_the_counterfactual_is_the_reported_line(self):
        y, X = _panel(4, n_post=6)
        y, X = y + 1e6, X + 1e6
        sel, beta, intercept, cf = fit_hcw(y, X, 18)
        np.testing.assert_allclose(cf, X @ beta + intercept, atol=1e-6)


# =========================================================================
# RUNG 3: THE INVARIANT OVER THE DOMAIN
# =========================================================================

_SETTINGS = settings(
    max_examples=60, deadline=None, derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)

_DOMAIN = dict(
    seed=st.integers(0, 2**16),
    n_donors=st.integers(1, 6),
    T0=st.integers(4, 14),
    noise=st.floats(0.05, 1.0),
    criterion=st.sampled_from(["AICc", "AIC", "BIC"]),
    nvmax_draw=st.one_of(st.none(), st.integers(1, 6)),
    node_budget=st.sampled_from([None, 200_000, 3]),
    exponent=st.floats(0.0, 9.0),
    sign=st.sampled_from([-1.0, 1.0]),
    shape=st.sampled_from(["common", "treated", "donors", "per-donor"]),
    duplicate=st.booleans(),
)


@_SETTINGS
@given(**_DOMAIN)
def test_property_the_search_s_claims_hold_at_every_level(
        seed, n_donors, T0, noise, criterion, nvmax_draw, node_budget,
        exponent, sign, shape, duplicate):
    """At every level the search's three claims hold against brute force.

    * the reported incumbent criterion is the returned subset's own;
    * the reported lower bound is not above the optimum;
    * a search reported as certified returned the optimum.

    Every argument of ``best_subset_select`` is drawn, with a duplicated donor
    as the collinear case and a node budget of three as the case where the
    search stops before it finishes.
    """
    y0, X0 = _panel(seed, n_donors=n_donors, T0=T0, noise=noise)
    if duplicate:
        X0 = np.column_stack([X0, X0[:, 0]])
    y, X = _shifted(y0, X0, sign * 10.0 ** exponent, shape, seed)
    N = X.shape[1]
    nvmax = None if nvmax_draw is None else min(nvmax_draw, N)
    stats: dict = {}
    sel = best_subset_select(y, X, T0, criterion=criterion, nvmax=nvmax,
                             node_budget=node_budget, stats=stats)
    best = _oracle_ic(y, X, criterion, nvmax)
    if not np.isfinite(best):
        # No size has a finite criterion: no residual degree of freedom, or the
        # small-sample correction is undefined at every size.
        assert sel == []
        return
    assert len(sel) >= 1 and len(set(sel)) == len(sel)
    assert stats["incumbent_ic"] == pytest.approx(
        _direct_ic(y, X, sel, criterion), abs=_IC_TOL)
    assert stats["lower_bound"] <= best + _IC_TOL
    if stats["certified"]:
        assert _direct_ic(y, X, sel, criterion) <= best + _IC_TOL


@_SETTINGS
@given(seed=st.integers(0, 2**16), n_donors=st.integers(1, 5),
       T0=st.integers(5, 14), exponent=st.floats(0.0, 9.0),
       sign=st.sampled_from([-1.0, 1.0]),
       shape=st.sampled_from(["common", "treated", "donors", "per-donor"]))
def test_property_the_fit_moves_with_the_level_and_nothing_else(
        seed, n_donors, T0, exponent, sign, shape):
    """``fit_hcw`` at a level: the same donors and slopes, the line shifted.

    The counterfactual is compared in units of the pre-period standard
    deviation, with an allowance for the rounding the shift itself puts into
    the data (a unit in the last place of the level).
    """
    level = sign * 10.0 ** exponent
    y0, X0 = _panel(seed, n_donors=n_donors, T0=T0, n_post=3)
    y, X = _shifted(y0, X0, level, shape, seed)
    base = fit_hcw(y0, X0, T0)
    sel, beta, intercept, cf = fit_hcw(y, X, T0)
    sd = float(np.std(y0[:T0]))
    # Two subsets within the tolerance of each other can swap; then the lines
    # are both optimal and are not compared.
    if sel != base[0]:
        assert abs(_direct_ic(y0[:T0], X0[:T0], sel)
                   - _direct_ic(y0[:T0], X0[:T0], base[0])) <= 1e-4
        return
    shift_y = level if shape != "donors" else 0.0
    rounding = np.finfo(float).eps * abs(level)
    np.testing.assert_allclose(cf - shift_y, base[3],
                               atol=1e-6 * sd + _SHIFT_ROUNDING * rounding)
    np.testing.assert_allclose(cf, X @ beta + intercept,
                               atol=1e-9 * sd + _SHIFT_ROUNDING * rounding)


@_SETTINGS
@given(exponent=st.floats(0.0, 9.0),
       criterion=st.text(max_size=6).filter(lambda s: s not in ("AICc", "AIC", "BIC")),
       nvmax=st.integers(-3, 0),
       backend=st.text(max_size=5).filter(lambda s: s not in ("fw", "scip")))
def test_property_invalid_arguments_raise_at_every_level(exponent, criterion, nvmax, backend):
    """The invalid part of the domain: a translated error, never a subset."""
    y0, X0 = _panel(0, n_donors=4, T0=10)
    y, X = y0 + 10.0 ** exponent, X0 + 10.0 ** exponent
    with pytest.raises(MlsynthEstimationError, match="criterion"):
        best_subset_select(y, X, 10, criterion=criterion)
    with pytest.raises(MlsynthEstimationError, match="nvmax"):
        best_subset_select(y, X, 10, nvmax=nvmax)
    with pytest.raises(MlsynthEstimationError, match="backend"):
        best_subset_select(y, X, 10, backend=backend)


# =========================================================================
# RUNG 4: DEGENERATE PANELS AT A LEVEL
# =========================================================================

class TestDegeneratePanelsAtALevel:

    @pytest.mark.parametrize("level", [0.1, 1e4, 1e9, 1e12])
    def test_a_constant_donor_is_never_selected(self, level):
        # A donor that does not move is the intercept again. Its centred
        # values are zero up to the rounding of its mean, whatever its level.
        for seed in range(4):
            y0, X0 = _panel(seed)
            base = best_subset_select(y0, X0, len(y0))
            X1 = np.column_stack([X0, np.full(len(y0), level)])
            assert best_subset_select(y0, X1, len(y0)) == base, seed

    def test_a_constant_donor_in_a_panel_at_a_level(self):
        y0, X0 = _panel(1)
        base = best_subset_select(y0, X0, len(y0))
        X1 = np.column_stack([X0 + 1e6, np.full(len(y0), 1e6)])
        assert best_subset_select(y0 + 1e6, X1, len(y0)) == base

    @pytest.mark.parametrize("level", [1e3, 1e8])
    def test_a_duplicated_donor_at_a_level(self, level):
        y0, X0 = _panel(2, n_donors=6, T0=14)
        X1 = np.column_stack([X0, X0[:, 1]])
        y, X = y0 + level, X1 + level
        stats: dict = {}
        sel = best_subset_select(y, X, len(y), stats=stats)
        assert np.isfinite(stats["incumbent_ic"])
        assert _direct_ic(y, X, sel) <= _oracle_ic(y, X) + _IC_TOL

    @pytest.mark.parametrize("level", [0.0, 1e6])
    def test_one_donor(self, level):
        y0, X0 = _panel(0, n_donors=1, T0=8)
        stats: dict = {}
        assert best_subset_select(y0 + level, X0 + level, 8, stats=stats) == [0]
        assert stats["certified"] is True

    @pytest.mark.parametrize("T0", [1, 2])
    def test_no_residual_degree_of_freedom_gives_the_shifted_mean(self, T0):
        # With one or two pre-periods no donor model is searched, and the
        # counterfactual is the treated series' pre-period mean.
        y0, X0 = _panel(0, n_donors=3, T0=6)
        sel, beta, intercept, cf = fit_hcw(y0 + 1e6, X0 + 1e6, T0)
        assert sel == []
        assert not beta.any()
        assert intercept == pytest.approx(float(np.mean(y0[:T0])) + 1e6, abs=1e-6)
        np.testing.assert_allclose(cf, intercept)

    def test_three_pre_periods_search_models_of_one_donor(self):
        # BIC, because the small-sample correction of AICc is undefined with
        # three observations.
        y0, X0 = _panel(0, n_donors=3, T0=6)
        sel = best_subset_select(y0 + 1e6, X0 + 1e6, 3, criterion="BIC")
        assert len(sel) == 1
        assert sel == best_subset_select(y0, X0, 3, criterion="BIC")

    @pytest.mark.parametrize("T0", [3, 4])
    def test_aicc_undefined_at_every_size_selects_nothing(self, T0):
        y0, X0 = _panel(0, n_donors=3, T0=6)
        assert best_subset_select(y0 + 1e6, X0 + 1e6, T0) == []
        assert best_subset_select(y0, X0, T0) == []
