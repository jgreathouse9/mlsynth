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
from hypothesis import HealthCheck, example, given, settings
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

# The search reads a residual sum of squares off swept cross-products: the total
# less a fitted part b'(X'X)b, with X the centred donors of the subset and b
# their coefficients. Rounding of relative size eps in the cross-products is
# not a small change to the data (Bjorck 1996, section 2.2.1, p. 44): it moves
# the fitted part by up to eps * || |X| |b| ||^2, which is at most eps * r *
# cond(X)^2 times the total sum of squares for r donors, the squared condition
# number that the method of normal equations carries (Golub and Van Loan 2013,
# section 5.3.7, p. 268). The comparisons allow 64 units in the last place
# (agents/agents_solvers.md, rule 4) of that product.
#
# That term is the rounding of the returned subset's own cross-products. The
# search also sweeps donors into its matrix and back out in place as it walks
# its tree, and what each reversal leaves behind stays in the matrix; on a
# well-conditioned subset reached after 44 nodes the reported residual was 700
# units of eps times the total from the exact one, 4e-13 of the residual
# (``TestTheReference.test_rounding_carried_along_the_search_s_path``). The
# absolute tolerance ``_IC_TOL`` is what covers that part.
#
# Cross-products also cannot separate two donors whose relative difference e
# has e^2 below eps, although the donors themselves differ at e: the worked
# example of Lawson and Hanson (1995, chapter 19, section 1, pp. 126-129). The
# search takes two such donors as one, in a subset and in the bound over a
# subtree. ``_twin_spread`` measures that difference and ``_criterion_rounding``
# allows what it can move.
_TERM_ROUNDING = 64 * np.finfo(float).eps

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


def _centred(A):
    """Columns centred in two passes: on their first row, then on the mean of
    what is left, so the centring adds no rounding at the level."""
    A = A - A[0]
    return A - A.mean(axis=0)


def _rank_tolerance(A) -> float:
    """Length below which a combination of the columns of ``A`` is rounding.

    Each stored value carries a rounding of up to half a unit in its last
    place, so the stored matrix is within ``E`` of the one meant, with every
    entry of ``E`` at most ``eps * max|a|`` and so ``||E|| <= eps * max|a| *
    sqrt(m n)``. Singular values move by at most ``||E||`` (Lawson and Hanson
    1995, Theorem (5.7), p. 25), so one at or below that length is zero for a
    matrix the stored values cannot tell from the data. This is the numerical
    rank of Bjorck (1996, section 2.7.1, Definition 2.7.1, pp. 99-100) at the
    tolerance given there, and the pseudorank of Lawson and Hanson (1995,
    chapter 14, pp. 77-78): the rank of the nearby matrix put in place of the
    data when changes the size of the data's uncertainty could lower the rank.
    """
    return float(np.finfo(float).eps * np.abs(A).max() * np.sqrt(A.size))


def _direct_fit(y, X, cols):
    """Least squares of ``y`` on a constant and the donors ``cols``.

    Returns the residual sum of squares, the squared condition number of the
    centred donors and the length of the coefficient vector, through a singular
    value decomposition of the centred donors with the rank taken at
    ``_rank_tolerance``: a direction the stored values cannot tell from zero is
    not fitted.
    """
    cols = list(cols)
    yc = _centred(y)
    if not cols:
        return float(yc @ yc), 1.0, 0.0
    A = X[:, cols]
    U, sv, _ = np.linalg.svd(_centred(A), full_matrices=False)
    keep = sv > _rank_tolerance(A)
    z = U[:, keep].T @ yc
    e = yc - U[:, keep] @ z
    cond2 = float((sv[keep].max() / sv[keep].min()) ** 2) if keep.any() else 1.0
    return float(e @ e), cond2, float(np.linalg.norm(z / sv[keep]))


def _twin_spread(X) -> float:
    """Largest centred difference between two donors that are one donor at the
    precision of the stored values (their pair has rank one at
    ``_rank_tolerance``). Zero when no two donors are that close."""
    Xc = _centred(X)
    worst = 0.0
    for j, k in combinations(range(X.shape[1]), 2):
        pair = [j, k]
        if np.linalg.svd(Xc[:, pair], compute_uv=False)[-1] <= _rank_tolerance(X[:, pair]):
            worst = max(worst, float(np.linalg.norm(Xc[:, j] - Xc[:, k])))
    return worst


def _direct_rss(y, X, cols) -> float:
    """Residual sum of squares of ``y`` on a constant and the donors ``cols``."""
    return _direct_fit(y, X, cols)[0]


def _direct_ic(y, X, cols, criterion="AICc") -> float:
    return info_criterion(_direct_rss(y, X, cols), len(y), len(cols) + 1, criterion)


def _criterion_rounding(y, X, cols) -> float:
    """How far rounding moves the criterion of the subset ``cols`` as the search
    computes it.

    The criterion is ``n * log(rss / n)`` plus a penalty, and two things move
    the search's residual sum of squares. Its cross-products carry a rounding
    of ``_TERM_ROUNDING`` times the total sum of squares times the subset's
    squared condition number. And two donors that are one donor at the
    precision of the stored values are one donor to the search: putting one in
    place of the other changes the donors by a matrix ``E`` no longer than
    their difference, which moves the residual norm by at most ``||E||`` times
    the length of the coefficients (fit the changed donors with the unchanged
    coefficients, and the reverse). The criterion is known to ``n`` times the
    logarithm of one less the share of the residual the two can move, and not
    known at all once the residual is inside them.
    """
    rss, cond2, coef = _direct_fit(y, X, cols)
    moved = _twin_spread(X) * coef
    slack = (_TERM_ROUNDING * cond2 * _direct_rss(y, X, [])
             + 2.0 * np.sqrt(rss) * moved + moved ** 2)
    share = slack / max(rss, 1e-300)
    return float("inf") if share >= 1.0 else float(-len(y) * np.log1p(-share))


def _oracle(y, X, criterion="AICc", nvmax=None):
    """Smallest criterion over every subset of size ``1..nvmax``, and a subset
    that attains it, by brute force."""
    n, N = X.shape
    r_max = _resolve_nvmax(nvmax, N, n)
    return min(
        ((_direct_ic(y, X, combo, criterion), combo)
         for r in range(1, r_max + 1) for combo in combinations(range(N), r)),
        default=(np.inf, ()),
    )


def _oracle_ic(y, X, criterion="AICc", nvmax=None) -> float:
    """Smallest criterion over every subset of size ``1..nvmax``, by brute force."""
    return _oracle(y, X, criterion, nvmax)[0]


def _assert_claims(y, X, T0, criterion="AICc", nvmax=None, node_budget=None):
    """The search's three claims, against brute force, on one panel.

    * the reported incumbent criterion is the returned subset's own;
    * the reported lower bound is not above the optimum;
    * a search reported as certified returned the optimum.

    Each comparison allows ``_IC_TOL`` and the rounding of the residuals it
    rests on: the returned subset's for the first, the optimum's for the second,
    both for the third.
    """
    stats: dict = {}
    sel = best_subset_select(y, X, T0, criterion=criterion, nvmax=nvmax,
                             node_budget=node_budget, stats=stats)
    best, best_cols = _oracle(y, X, criterion, nvmax)
    if best == np.inf:
        # No size has a finite criterion: no residual degree of freedom, or the
        # small-sample correction is undefined at every size.
        assert sel == []
        return sel, stats
    assert len(sel) >= 1 and len(set(sel)) == len(sel)
    own = _IC_TOL + _criterion_rounding(y, X, sel)
    optimum = _IC_TOL + _criterion_rounding(y, X, best_cols)
    assert stats["incumbent_ic"] == pytest.approx(
        _direct_ic(y, X, sel, criterion), abs=own)
    assert stats["lower_bound"] <= best + optimum
    if stats["certified"]:
        assert _direct_ic(y, X, sel, criterion) <= best + own + optimum
    return sel, stats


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

    @pytest.mark.parametrize("seed", range(4))
    def test_the_line_passes_through_the_pre_period_means(self, seed):
        # Least squares with a constant puts the fitted line through the means
        # of the periods it was fitted on. A post-period that sits at another
        # level is not one of them and must not move the constant.
        y, X = _panel(seed, n_post=6)
        T0 = 18
        X[T0:] += 5.0
        y[T0:] -= 3.0
        sel, beta, intercept, cf = fit_hcw(y, X, T0)
        x_bar, y_bar = X[:T0].mean(axis=0), float(y[:T0].mean())
        assert sel and float(np.abs(beta).sum()) > 0.1
        # Each mean and each product is rounded at its own size.
        rounding = 16 * np.finfo(float).eps * (
            abs(y_bar) + float(np.abs(x_bar) @ np.abs(beta)) + float(np.abs(y[:T0]).max()))
        assert intercept + float(x_bar @ beta) == pytest.approx(y_bar, abs=rounding, rel=0.0)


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
# A donor stored twice, at two levels: the two copies differ by the rounding of
# their levels, and on four periods least squares on that difference scores
# 0.290 against 3.781 for either copy alone.
@example(seed=660, n_donors=1, T0=4, noise=1.0, criterion="AIC", nvmax_draw=None,
         node_budget=None, exponent=8.0, sign=-1.0, shape="per-donor", duplicate=True)
# The same, with a search stopped at three nodes, which returns both copies.
@example(seed=0, n_donors=4, T0=10, noise=0.5, criterion="BIC", nvmax_draw=None,
         node_budget=3, exponent=4.0, sign=-1.0, shape="per-donor", duplicate=True)
# A search stopped at three nodes whose bound takes the two copies as one
# donor: it reports -32.4971129, the criterion of a fit on their mean, and the
# subset holding the first copy scores -32.4971192.
@example(seed=5361, n_donors=3, T0=4, noise=0.05, criterion="BIC", nvmax_draw=6,
         node_budget=3, exponent=8.686174542068633, sign=1.0, shape="per-donor",
         duplicate=True)
# A subset that leaves 5.1e-12 of a total sum of squares of 11.7.
@example(seed=362, n_donors=6, T0=6, noise=0.05, criterion="BIC", nvmax_draw=None,
         node_budget=None, exponent=0.0, sign=1.0, shape="common", duplicate=False)
def test_property_the_search_s_claims_hold_at_every_level(
        seed, n_donors, T0, noise, criterion, nvmax_draw, node_budget,
        exponent, sign, shape, duplicate):
    """At every level the search's three claims hold against brute force.

    Every argument of ``best_subset_select`` is drawn, with a duplicated donor
    as the collinear case and a node budget of three as the case where the
    search stops before it finishes. The claims and what each comparison allows
    are in ``_assert_claims``.
    """
    y0, X0 = _panel(seed, n_donors=n_donors, T0=T0, noise=noise)
    if duplicate:
        X0 = np.column_stack([X0, X0[:, 0]])
    y, X = _shifted(y0, X0, sign * 10.0 ** exponent, shape, seed)
    nvmax = None if nvmax_draw is None else min(nvmax_draw, X.shape[1])
    _assert_claims(y, X, T0, criterion, nvmax, node_budget)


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
# THE REFERENCE, AND THE TWO PLACES WHERE IT DECIDES THE COMPARISON
# =========================================================================

def _stored_twice(seed, exponent, *, n_donors=3, T0=8, noise=0.5, sign=-1.0):
    """A panel whose first donor is recorded a second time, at another level."""
    y0, X0 = _panel(seed, n_donors=n_donors, T0=T0, noise=noise)
    X0 = np.column_stack([X0, X0[:, 0]])
    return _shifted(y0, X0, sign * 10.0 ** exponent, "per-donor", seed)


def _reported_rss(stats, n, k, criterion):
    """The residual sum of squares a reported criterion was computed from."""
    penalty = info_criterion(float(n), n, k, criterion)
    return n * float(np.exp((stats["incumbent_ic"] - penalty) / n))


class TestTheReference:
    """The brute-force reference, checked before it checks the search."""

    @pytest.mark.parametrize("exponent", [0, 3, 6, 9])
    def test_it_is_the_exact_residual_on_independent_donors(self, exponent):
        for seed in range(6):
            y0, X0 = _panel(seed, n_donors=6, T0=12)
            y, X = _shifted(y0, X0, 10.0 ** exponent, "per-donor", seed)
            for cols in ((), (0,), (1, 4), (0, 2, 3, 5)):
                exact = float(_exact_rss(y, X, cols))
                assert _direct_rss(y, X, cols) == pytest.approx(exact, rel=1e-9), (seed, cols)

    def test_the_two_copies_differ_by_the_rounding_of_their_levels(self):
        # In exact arithmetic on the stored values the copy is the original
        # plus a constant, up to one rounding of each: the spread of their
        # difference is at most a unit in the last place of the two together.
        eps = np.finfo(float).eps
        for exponent in range(10):
            rounded = 0
            for seed in range(10):
                _, X = _stored_twice(seed, exponent)
                a, b = X[:, 0], X[:, -1]
                gap = [Fraction(float(v)) - Fraction(float(w)) for v, w in zip(b, a)]
                assert max(gap) - min(gap) <= eps * (np.abs(a).max() + np.abs(b).max())
                rounded += max(gap) != min(gap)
            assert rounded, f"no panel at 1e{exponent} has copies that round differently"

    @pytest.mark.parametrize("exponent", range(10))
    def test_a_donor_stored_twice_adds_nothing(self, exponent):
        for seed in range(20):
            y, X = _stored_twice(seed, exponent)
            last = X.shape[1] - 1
            for cols in ((0,), (0, 1), (0, 1, 2)):
                without = _direct_rss(y, X, cols)
                assert _direct_rss(y, X, cols + (last,)) == pytest.approx(
                    without, rel=1e-6), (seed, cols)

    def test_a_donor_that_differs_by_more_than_rounding_is_fitted(self):
        # The rank is taken at the rounding of the stored values and no wider:
        # a copy moved by a thousand units in the last place of its level is a
        # donor of its own, and the reference fits it.
        for seed in range(10):
            y, X = _stored_twice(seed, 6)
            rng = np.random.default_rng([seed, 3])
            X = X.copy()
            X[:, -1] += 1e3 * np.spacing(1e6) * rng.standard_normal(len(y))
            cols = (0, X.shape[1] - 1)
            assert _direct_rss(y, X, cols) == pytest.approx(
                float(_exact_rss(y, X, cols)), rel=1e-6), seed

    def test_twins_are_donors_the_stored_values_cannot_tell_apart(self):
        rounded = 0
        for seed in range(10):
            y0, X0 = _panel(seed, n_donors=4, T0=10)
            assert _twin_spread(X0) == 0.0                       # independent donors
            both = np.column_stack([X0, X0[:, 0]])
            assert _twin_spread(both + 1e6) == 0.0               # one level: equal columns
            _, X = _stored_twice(seed, 6, n_donors=4, T0=10)
            a, b = _centred(X[:, [0]])[:, 0], _centred(X[:, [-1]])[:, 0]
            assert _twin_spread(X) == pytest.approx(float(np.linalg.norm(a - b)), rel=1e-12)
            assert _twin_spread(X) <= 2.0 * _rank_tolerance(X[:, [0, -1]])
            # Two levels in one binade round a value the same way, and then the
            # copies agree exactly; the panels below are the others.
            rounded += _twin_spread(X) > 0.0
            # A copy moved by a thousand units in the last place is another donor.
            moved = X.copy()
            moved[:, -1] += 1e3 * np.spacing(1e6) * np.random.default_rng(seed).standard_normal(10)
            assert _twin_spread(moved) == 0.0
        assert rounded >= 3, "too few panels whose copies round differently"

    def test_a_twin_moves_the_residual_by_no_more_than_its_allowance(self):
        # One copy in place of the other, in exact arithmetic on the stored
        # values: the two residuals differ by less than the allowance's term.
        for exponent in (4, 6, 8):
            for seed in range(20):
                y, X = _stored_twice(seed, exponent, n_donors=3, T0=6)
                last = X.shape[1] - 1
                first = float(_exact_rss(y, X, (0, 1)))
                other = float(_exact_rss(y, X, (1, last)))
                moved = _twin_spread(X) * _direct_fit(y, X, (0, 1))[2]
                assert abs(other - first) <= 2.0 * np.sqrt(first) * moved + moved ** 2

    def test_rounding_carried_along_the_search_s_path(self):
        # Six donors and an exact copy of the first, five periods. The search
        # returns the copy alone after sweeping other donors in and out, and
        # its residual differs from the exact one by more than the subset's
        # own cross-products round (the subset is one donor, condition number
        # one), and by far less than the criterion's tolerance resolves.
        y0, X0 = _panel(39020, n_donors=6, T0=5, noise=0.722036613432855)
        X = np.column_stack([X0, X0[:, 0]])
        stats: dict = {}
        sel = best_subset_select(y0, X, 5, stats=stats)
        assert len(sel) == 1 and stats["certified"]
        exact = float(_exact_rss(y0, X, tuple(sel)))
        reported = _reported_rss(stats, 5, 2, "AICc")
        assert _direct_fit(y0, X, sel)[1] == pytest.approx(1.0)
        assert abs(_direct_rss(y0, X, sel) - exact) <= _TERM_ROUNDING * _direct_rss(y0, X, [])
        assert abs(reported - exact) <= 1e-10 * exact
        assert 5 * abs(reported - exact) / exact <= 1e-3 * _IC_TOL

    def test_the_rounding_of_a_criterion(self):
        y, X = _panel(0, n_donors=4, T0=12)
        n = len(y)
        rss, cond2, coef = _direct_fit(y, X, (0, 1))
        Xc = X[:, [0, 1]] - X[:, [0, 1]].mean(axis=0)
        assert cond2 == pytest.approx(np.linalg.cond(Xc) ** 2, rel=1e-9)
        share = _TERM_ROUNDING * cond2 * _direct_rss(y, X, []) / rss
        assert _criterion_rounding(y, X, (0, 1)) == pytest.approx(n * share, rel=1e-6)
        assert _direct_fit(y, X, ()) == (pytest.approx(float(np.var(y) * n)), 1.0, 0.0)
        slopes = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)[0]
        assert coef == pytest.approx(float(np.linalg.norm(slopes)), rel=1e-9)
        # A residual inside the rounding of the total leaves the criterion open.
        exact = np.column_stack([X, y])
        assert _criterion_rounding(y, exact, (4,)) == float("inf")


class TestADonorStoredTwice:
    """A donor recorded twice, the second time at another level.

    Stored at two levels the copies round differently, so their difference is a
    column of rounding. With few periods, least squares on that column can cut
    the residual by more than a criterion's penalty: at 1e8 on four periods
    (seed 660) the pair scores 0.290 under AIC against 3.781 for either copy
    alone. The search does not fit that column, and the reference it is
    compared with does not either.

    The copies are one donor to the search and two to exact arithmetic on the
    stored values, so a claim that sets one copy against the other holds to
    what their difference can move the criterion, and no closer.
    """

    def test_the_reproduction(self):
        y0, X0 = _panel(660, n_donors=1, T0=4, noise=1.0)
        X0 = np.column_stack([X0, X0[:, 0]])
        y, X = _shifted(y0, X0, -1e8, "per-donor", 660)
        stats: dict = {}
        sel = best_subset_select(y, X, 4, criterion="AIC", stats=stats)
        assert len(sel) == 1 and stats["certified"]
        assert stats["lower_bound"] <= _oracle_ic(y, X, "AIC") + _IC_TOL
        assert _direct_ic(y, X, sel, "AIC") <= _oracle_ic(y, X, "AIC") + _IC_TOL

    @pytest.mark.parametrize("criterion", ["AICc", "AIC", "BIC"])
    @pytest.mark.parametrize("exponent", range(10))
    def test_the_claims_hold(self, criterion, exponent):
        for seed in range(12):
            for T0, n_donors in ((4, 1), (5, 2), (8, 3)):
                y, X = _stored_twice(seed, exponent, n_donors=n_donors, T0=T0)
                _assert_claims(y, X, T0, criterion)

    @pytest.mark.parametrize("exponent", [0, 4, 8])
    def test_a_finished_search_never_returns_both_copies(self, exponent):
        for seed in range(20):
            y, X = _stored_twice(seed, exponent, n_donors=4, T0=10)
            sel, stats = _assert_claims(y, X, 10, "BIC")
            assert stats["certified"]
            assert not (0 in sel and X.shape[1] - 1 in sel), seed

    def test_a_stopped_search_s_bound_takes_the_two_copies_as_one(self):
        # Three donors and a copy of the first at another level, four periods,
        # BIC, three nodes. In exact arithmetic on the stored values the subset
        # holding the first copy and the one holding the second differ: the
        # copies round differently at their levels. The search's bound over the
        # unvisited subtrees is the criterion of a fit on the mean of the two,
        # which lies between them and so above the smaller.
        y0, X0 = _panel(5361, n_donors=3, T0=4, noise=0.05)
        X0 = np.column_stack([X0, X0[:, 0]])
        y, X = _shifted(y0, X0, 10.0 ** 8.686174542068633, "per-donor", 5361)
        first = info_criterion(float(_exact_rss(y, X, (0, 2))), 4, 3, "BIC")
        second = info_criterion(float(_exact_rss(y, X, (2, 3))), 4, 3, "BIC")
        assert second - first > 1e-5
        mean = np.column_stack([X[:, 2], 0.5 * (_centred(X[:, [0]])[:, 0] + _centred(X[:, [3]])[:, 0])])
        merged = info_criterion(float(_exact_rss(y, mean, (0, 1))), 4, 3, "BIC")
        stats: dict = {}
        sel = best_subset_select(y, X, 4, criterion="BIC", nvmax=4, node_budget=3, stats=stats)
        assert sorted(sel) == [2, 3] and not stats["certified"]
        assert stats["lower_bound"] == pytest.approx(merged, abs=1e-7)
        assert first + _IC_TOL < stats["lower_bound"] < second - _IC_TOL
        # The same search run to the end returns the smaller of the two.
        _assert_claims(y, X, 4, "BIC", nvmax=4, node_budget=3)
        full, done = _assert_claims(y, X, 4, "BIC", nvmax=4)
        assert sorted(full) == [0, 2] and done["certified"]

    @pytest.mark.parametrize("exponent", [0, 4, 8])
    def test_a_stopped_search_reports_its_incumbent_s_own_criterion(self, exponent):
        # Three nodes: the search stops on the warm start's incumbent, which
        # can hold both copies. At 1e4 (seed 0) least squares on the rounding
        # between them scores that subset -5.792 against the reported -2.372.
        both = 0
        for seed in range(20):
            y, X = _stored_twice(seed, exponent, n_donors=4, T0=10)
            sel, stats = _assert_claims(y, X, 10, "BIC", node_budget=3)
            both += 0 in sel and X.shape[1] - 1 in sel
        assert both, "no stopped search returned both copies: the case is not exercised"


class TestNearInterpolation:
    """A subset that leaves almost nothing, at any level.

    The search's residual sum of squares is a total less a fitted part, known
    to the rounding of the total times the squared condition number of the
    subset. On six periods with six donors (seed 362, noise 0.05) the selected
    four leave 5.1e-12 of a total of 11.7, so that rounding is a share of about
    5e-4 of the residual, and the reported criterion is 8.5e-3 from the
    subset's own. The subset is the optimum; the digits of its criterion past
    the third are not determined by a residual computed this way.
    """

    def _case(self, level=0.0):
        y0, X0 = _panel(362, n_donors=6, T0=6, noise=0.05)
        return y0 + level, X0 + level

    @pytest.mark.parametrize("level", [0.0, 1e3, 1e6, 1e9])
    def test_the_claims_hold_within_the_rounding_of_the_total(self, level):
        y, X = self._case(level)
        sel, stats = _assert_claims(y, X, 6, "BIC")
        assert sel == [1, 2, 3, 4] and stats["certified"]

    @pytest.mark.parametrize("level", [0.0, 1e3, 1e6, 1e9])
    def test_the_reported_residual_is_within_the_rounding_of_the_total(self, level):
        y, X = self._case(level)
        stats: dict = {}
        sel = best_subset_select(y, X, 6, criterion="BIC", stats=stats)
        reported = _reported_rss(stats, 6, len(sel) + 1, "BIC")
        exact = float(_exact_rss(y, X, sel))
        total = float(_exact_rss(y, X, ()))
        assert exact < 1e-11 * total
        assert abs(reported - exact) <= _TERM_ROUNDING * _direct_fit(y, X, sel)[1] * total

    def test_the_bound_on_the_residual_over_many_panels(self):
        # Small panels, where a subset nearly interpolating is common: the
        # reported residual of the returned subset against the exact one, in
        # units of the term the comparisons allow for the subset's own
        # cross-products. On these 600 panels that term accounts for all of
        # the difference; rounding carried along the search's path is the
        # absolute tolerance's part (``TestTheReference``).
        worst = 0.0
        for T0, n_donors in ((5, 4), (6, 5), (6, 6), (8, 6)):
            for seed in range(150):
                y, X = _panel(seed, n_donors=n_donors, T0=T0, noise=0.05)
                stats: dict = {}
                sel = best_subset_select(y, X, T0, criterion="BIC", stats=stats)
                reported = _reported_rss(stats, T0, len(sel) + 1, "BIC")
                exact = float(_exact_rss(y, X, sel))
                bound = _TERM_ROUNDING * _direct_fit(y, X, sel)[1] * float(_exact_rss(y, X, ()))
                worst = max(worst, abs(reported - exact) / bound)
        assert worst <= 1.0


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
