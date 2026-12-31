"""The HCW best subset does not depend on the units of the data.

A regression with an intercept is the same regression in any unit. Multiply
the treated series by ``a`` and donor ``j`` by ``c_j``: every subset's
residuals are multiplied by ``a``, its coefficients by ``a / c_j``, and the
ranking of the subsets by an information criterion does not move. The selected
donors, the counterfactual (in the treated series' unit) and the reported
certificate are therefore the same whatever unit each series is recorded in.

This file is the ladder of a root-cause analysis. On the simulated panels
below (ten donors, eighteen pre-periods, standard deviations near 2), the
search returned a subset other than the optimum, reported as certified, on 16
of 60 panels with every series multiplied by ``2**-25``, on all 60 at
``2**-26`` and below, on 40 of 60 with one donor multiplied by ``2**24``, and
on 25 of 60 with each donor in a unit of its own between ``2**-20`` and
``2**20``. At ``2**400`` it raised ``LinAlgError``.

Eight places read the data's units, and each has its own test here:

* the search took a donor whose residual sum of squares was at most ``1e-14``
  as collinear with the donors already in the model, and never fitted it;
* the bound over a subtree dropped every direction of the remaining donors
  whose eigenvalue was under a tolerance with a floor of 1;
* the order in which donors are visited set the gain of a donor with a sum of
  squares at most ``1e-14`` to zero;
* the rank tolerances of the scorer and of the bound were relative to the
  largest column, so in mixed units the donors in small units were dropped;
* the cross-products were formed in the data's units and left the floating
  range at both ends;
* the refit handed least squares columns in the data's units, and its rank
  cut dropped a donor ``2**48`` times smaller than another;
* a donor whose values differ only in their last place was a donor or a
  constant according to its level;
* a subset that reproduces the treated series exactly was an exact fit or not
  according to the sign of a rounding residue, which a change of unit flips.

The oracles do not use the code under test: exact rational arithmetic on the
floats as given, and a brute-force search over every subset scored by least
squares on the panel in its stored units, where each series has a standard
deviation of order one.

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
from mlsynth.utils.pda_helpers.hcw import estimation as hcw
from mlsynth.utils.pda_helpers.hcw.estimation import (
    _all_in_rss,
    _augmented,
    _best_subset_fw,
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

_EPS = float(np.finfo(float).eps)

# A length recomputed by another order of summation differs in its last places.
_LENGTH_ROUNDING = 8 * _EPS


def _assert_length_one(col):
    assert abs(float(np.linalg.norm(col)) - 1.0) <= _LENGTH_ROUNDING


def _mean_rounding(a) -> float:
    """Bound on the difference of two means of ``a`` taken in different orders
    of summation: a few units in the last place of the largest value."""
    return 8 * _EPS * float(np.max(np.abs(a)))


# =========================================================================
# PANELS, UNITS AND ORACLES
# =========================================================================

def _panel(seed, n_donors=10, T0=18, n_post=0, k=4, noise=0.5):
    """Factor panel: ``(y, X)`` over ``T0 + n_post`` periods."""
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
        yp = Xp @ beta + noise * post.standard_normal(n_post) + 1.0
        X, y = np.vstack([X, Xp]), np.concatenate([y, yp])
    return y, X


def _in_units(y, X, y_exp=0, x_exp=0):
    """The panel with the treated series in units of ``2**-y_exp`` and donor
    ``j`` in units of ``2**-x_exp[j]``: each value multiplied by a power of
    two, which is exact."""
    x_exp = np.broadcast_to(np.asarray(x_exp, dtype=int), (X.shape[1],))
    return np.ldexp(y, int(y_exp)), np.ldexp(X, x_exp)


def _own_units(seed, n_donors, spread=20):
    """One exponent per donor, drawn from ``[-spread, spread]``."""
    return np.random.default_rng([seed, 7]).integers(-spread, spread + 1, n_donors)


def _exact_rss(y, X, cols) -> Fraction:
    """Residual sum of squares of ``y`` on ``[1, X[:, cols]]``, exactly.

    The floats are taken as given and every operation is rational. The donors
    in ``cols`` must be linearly independent after centring.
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
    """Residual sum of squares of ``y`` on a constant and the donors ``cols``,
    by least squares on centred columns. Used on panels in their stored units
    only, where the columns are of comparable length."""
    cols = list(cols)
    yc = y - y.mean()
    if not cols:
        return float(yc @ yc)
    Zc = X[:, cols] - X[:, cols].mean(axis=0)
    coef, *_ = np.linalg.lstsq(Zc, yc, rcond=None)
    e = yc - Zc @ coef
    return float(e @ e)


def _direct_ic(y, X, cols, criterion="AICc") -> float:
    return info_criterion(_direct_rss(y, X, cols), len(y), len(cols) + 1, criterion)


def _oracle(y, X, criterion="AICc", nvmax=None):
    """Smallest criterion over every subset of size ``1..nvmax`` and a subset
    that attains it, by brute force on the panel in its stored units."""
    n, N = X.shape
    r_max = _resolve_nvmax(nvmax, N, n)
    return min(
        ((_direct_ic(y, X, combo, criterion), combo)
         for r in range(1, r_max + 1) for combo in combinations(range(N), r)),
        default=(np.inf, ()),
    )


def _is_optimal(y, X, sel, criterion="AICc", nvmax=None) -> bool:
    """Whether ``sel`` attains the brute-force optimum of the stored panel."""
    best, _ = _oracle(y, X, criterion, nvmax)
    return len(sel) >= 1 and _direct_ic(y, X, sel, criterion) <= best + _IC_TOL


def _working(y, X):
    """The working series under test; absent before the fix."""
    return hcw._working_series(np.asarray(y, dtype=float), np.asarray(X, dtype=float))


def _search(y, X, T0, **kw):
    stats: dict = {}
    sel = best_subset_select(y, X, T0, stats=stats, **kw)
    return sel, stats


def _shift(n, y_exp) -> float:
    """What a criterion moves by when the treated series is multiplied by
    ``2**y_exp``: ``n * log`` of the factor squared."""
    return 2.0 * n * y_exp * float(np.log(2.0))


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


_FIT_UNITS = [
    ("every series", -26, np.full(10, -26)),
    ("every series", -40, np.full(10, -40)),
    ("the donors", 0, np.full(10, -30)),
    ("one donor", 0, np.array([0, 0, 0, 24, 0, 0, 0, 0, 0, 0])),
    ("one donor", 0, np.array([0, 0, 0, -40, 0, 0, 0, 0, 0, 0])),
    ("each donor its own", 0, None),
    ("the treated series", 30, np.zeros(10, dtype=int)),
]


class TestTheFitInAnotherUnit:
    """Layer 4: the estimator's reported fields in another unit against the
    stored one."""

    T0, N_POST = 18, 6

    @pytest.mark.parametrize("label, y_exp, x_exp", _FIT_UNITS,
                             ids=[f"{u[0]}-{i}" for i, u in enumerate(_FIT_UNITS)])
    @pytest.mark.parametrize("seed", [1, 7, 13])
    def test_every_reported_field_is_the_stored_one(self, seed, label, y_exp, x_exp):
        y, X = _panel(seed, T0=self.T0, n_post=self.N_POST)
        if x_exp is None:
            x_exp = _own_units(seed, 10)
        base = _fit(y, X, self.T0, hcw_holdout=2)
        fit = _fit(*_in_units(y, X, y_exp, x_exp), self.T0, hcw_holdout=2)
        a = 2.0 ** y_exp
        assert fit.selected_donors == base.selected_donors
        assert fit.metadata["certified_optimal"] is True
        assert fit.metadata["optimality_gap"] == 0.0
        np.testing.assert_array_equal(fit.counterfactual, base.counterfactual * a)
        np.testing.assert_array_equal(
            np.ldexp(np.asarray(fit.beta), x_exp - y_exp), np.asarray(base.beta))
        assert fit.intercept == base.intercept * a
        assert fit.att == pytest.approx(base.att * a, rel=1e-12, abs=0.0)
        assert fit.att_se == pytest.approx(base.att_se * a, rel=1e-9, abs=0.0)
        assert fit.p_value == pytest.approx(base.p_value, abs=1e-12)
        np.testing.assert_allclose(fit.ci, np.asarray(base.ci) * a, rtol=1e-9)
        assert fit.holdout.ratio == pytest.approx(base.holdout.ratio, rel=1e-12, abs=0.0)
        assert fit.holdout.n_origins == base.holdout.n_origins

    def test_the_bootstrap_refits_are_the_stored_ones(self):
        # Prediction intervals re-run the selection and the refit on every
        # bootstrap draw. ``error_paths`` holds each draw's post-period
        # prediction error before it is studentized, so it moves only if a
        # draw's donors or coefficients do. The treated series keeps its unit
        # here, so every draw's counterfactual is the stored one bit for bit.
        y, X = _panel(7, T0=self.T0, n_post=self.N_POST)
        kw = dict(prediction_intervals=True, pi_n_boot=29, pi_seed=0)
        base = _fit(y, X, self.T0, **kw).prediction_intervals["error_paths"]
        fit = _fit(*_in_units(y, X, 0, _own_units(7, 10)), self.T0,
                   **kw).prediction_intervals["error_paths"]
        assert fit.shape == base.shape == (29, self.N_POST)
        np.testing.assert_array_equal(fit, base)

    def test_the_constant_donors_are_named_on_the_result(self):
        y, X = _panel(7, T0=self.T0, n_post=self.N_POST)
        assert _fit(y, X, self.T0).metadata["constant_donors"] == []
        X[:self.T0, 2] = 0.1
        X[:self.T0, 8] = 1e12
        fit = _fit(y, X, self.T0)
        assert fit.metadata["constant_donors"] == ["d02", "d08"]
        assert not {"d02", "d08"} & set(fit.selected_donors)


# =========================================================================
# RUNG 2: ONE TEST PER PLACE THAT READ THE DATA'S UNITS
# =========================================================================

_SEEDS = range(12)


class TestTheSearchInASmallCommonUnit:
    """Causes 1 to 3: the constants ``1e-14`` and ``1`` in the search.

    The search is handed the cross-products of a panel in a small unit
    directly, without the working series, and without its warm start, so that
    the tree's own tests decide the answer.
    """

    @staticmethod
    def _cold(y, X, T0, **kw):
        stats: dict = {}
        G, Zty, yty = _gram(y, X)
        N = X.shape[1]
        sel = _best_subset_fw(G, Zty, yty, N, T0, _resolve_nvmax(None, N, T0),
                              "AICc", warm_start=False, _stats=stats, **kw)
        return sel, stats

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_a_donor_with_a_small_sum_of_squares_is_fitted(self, seed):
        # Cause 1. At 2**-25 a donor's residual sum of squares is near 2e-14;
        # a pivot rule with a floor of 1e-14 takes some as collinear.
        y, X = _panel(seed)
        sel, stats = self._cold(*_in_units(y, X, -25, -25), 18)
        assert _is_optimal(y, X, sel)
        assert stats["certified"] is True

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_the_bound_keeps_the_remaining_donors_directions(self, seed):
        # Cause 2. At 2**-40 every eigenvalue of the remaining donors' block
        # is near 1e-23; a tolerance with a floor of 1 drops them all, the
        # bound equals the node's own residual, and the subtree is pruned.
        y, X = _panel(seed)
        sel, stats = self._cold(*_in_units(y, X, -40, -40), 18)
        assert _is_optimal(y, X, sel)
        assert stats["certified"] is True

    @pytest.mark.parametrize("exp", [-20, -27, -40, -200, 30, 200])
    def test_the_all_in_bound_scales_with_the_unit_squared(self, exp):
        y, X = _panel(3, n_donors=6, T0=12)
        N = X.shape[1]

        def bound(yy, XX):
            M = _augmented(*_gram(yy, XX), N)
            _sweep(M, 0)
            _sweep(M, 2)
            return _all_in_rss(M, [1, 3, 4, 5, 6], N + 1, M[N + 1, N + 1])

        stored = bound(y, X)
        exact = float(_exact_rss(y, X, range(N)))
        assert stored == pytest.approx(exact, rel=1e-9, abs=0.0)
        scaled = bound(*_in_units(y, X, exp, exp))
        assert scaled == pytest.approx(exact * 4.0 ** exp, rel=1e-9, abs=0.0)

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_the_donors_are_visited_in_the_same_order(self, seed):
        # Cause 3. The order is by the gain each donor gives alone; with every
        # sum of squares under 1e-14 each gain was set to zero and the order
        # fell back to the columns' positions. The number of nodes a search
        # with no warm start visits is a function of that order.
        y, X = _panel(seed)
        _, stored = self._cold(y, X, 18)
        _, small = self._cold(*_in_units(y, X, -40, -40), 18)
        assert small["nodes"] == stored["nodes"]

    def test_the_order_decides_what_a_stopped_search_returns(self):
        y, X = _panel(4)
        stored, _ = self._cold(y, X, 18, node_budget=6)
        small, _ = self._cold(*_in_units(y, X, -40, -40), 18, node_budget=6)
        assert small == stored


class TestTheSearchInMixedUnits:
    """Cause 4: rank tolerances relative to the largest column."""

    @pytest.mark.parametrize("seed", _SEEDS)
    @pytest.mark.parametrize("exp", [-40, -24, 24, 40])
    def test_one_donor_in_another_unit(self, seed, exp):
        y, X = _panel(seed)
        x_exp = np.zeros(10, dtype=int)
        x_exp[3] = exp
        base, base_stats = _search(y, X, 18)
        sel, stats = _search(*_in_units(y, X, 0, x_exp), 18)
        assert _is_optimal(y, X, base)
        assert sel == base
        assert stats == base_stats

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_each_donor_in_a_unit_of_its_own(self, seed):
        y, X = _panel(seed)
        base, base_stats = _search(y, X, 18)
        sel, stats = _search(*_in_units(y, X, 0, _own_units(seed, 10)), 18)
        assert sel == base
        assert stats == base_stats

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_a_search_stopped_at_its_budget_returns_the_same_subset(self, seed):
        y, X = _panel(seed)
        x_exp = np.zeros(10, dtype=int)
        x_exp[3] = 20
        base, base_stats = _search(y, X, 18, node_budget=8)
        sel, stats = _search(*_in_units(y, X, 0, x_exp), 18, node_budget=8)
        assert sel == base
        assert stats == base_stats

    @pytest.mark.parametrize("criterion", ["AICc", "AIC", "BIC"])
    def test_against_exact_rational_arithmetic(self, criterion):
        # The optimum by exact arithmetic on the stored floats; a change of
        # unit by powers of two is exact, so it is the optimum in every unit.
        y, X = _panel(11, n_donors=5, T0=10)
        scored = {
            cols: info_criterion(float(_exact_rss(y, X, cols)), 10, len(cols) + 1, criterion)
            for r in range(1, 6) for cols in combinations(range(5), r)
        }
        ranked = sorted(scored, key=scored.get)
        assert scored[ranked[1]] - scored[ranked[0]] > 1e-3
        for y_exp, x_exp in [(0, 0), (-30, -30), (0, [30, -30, 0, 55, -55]),
                             (300, [-300, 300, 0, 100, -100]), (-600, -600), (400, 400)]:
            sel, stats = _search(*_in_units(y, X, y_exp, x_exp), 10, criterion=criterion)
            assert tuple(sel) == ranked[0], (y_exp, x_exp)
            assert stats["certified"] is True
            assert stats["incumbent_ic"] == pytest.approx(
                scored[ranked[0]] + _shift(10, y_exp), abs=1e-7)


class TestTheFloatingRange:
    """Cause 5: cross-products formed in the data's units."""

    @pytest.mark.parametrize("exp", [400, 500, 900, -520, -600, -900])
    @pytest.mark.parametrize("seed", [0, 5])
    def test_the_search_at_the_ends_of_the_range(self, seed, exp):
        # At 2**400 a product of two values is 2**800 and a sum of squares
        # times the count overflows; at 2**-600 a square underflows to zero.
        y, X = _panel(seed)
        base, base_stats = _search(y, X, 18)
        sel, stats = _search(*_in_units(y, X, exp, exp), 18)
        assert sel == base
        assert stats["certified"] is True
        assert stats["nodes"] == base_stats["nodes"]
        assert stats["incumbent_ic"] == pytest.approx(
            base_stats["incumbent_ic"] + _shift(18, exp), abs=1e-7)
        assert np.isfinite(stats["lower_bound"])

    @pytest.mark.parametrize("seed", [0, 5])
    def test_stored_values_that_are_subnormal(self, seed):
        # At 2**-1040 the stored values are subnormal and have lost up to
        # 2**-24 of themselves to the change of unit, so the panel is another
        # panel within that distance: the subset is compared through its
        # criterion on the stored panel.
        y, X = _panel(seed)
        sel, stats = _search(*_in_units(y, X, -1040, -1040), 18)
        assert _is_optimal(y, X, sel)
        assert stats["certified"] is True
        assert np.isfinite(stats["incumbent_ic"])

    def test_the_treated_series_alone_at_the_ends_of_the_range(self):
        y, X = _panel(2)
        base, _ = _search(y, X, 18)
        for exp in (-700, 700):
            sel, stats = _search(*_in_units(y, X, exp, 0), 18)
            assert sel == base
            assert np.isfinite(stats["incumbent_ic"])


class TestTheReportedCriterion:
    """The criterion and the bound are reported in the units of the data."""

    @pytest.mark.parametrize("y_exp, x_exp", [(-30, -30), (12, 0), (-9, 40), (0, -33)])
    def test_the_incumbent_criterion_is_the_subset_s_own(self, y_exp, x_exp):
        y0, X0 = _panel(6)
        y, X = _in_units(y0, X0, y_exp, x_exp)
        sel, stats = _search(y, X, 18)
        # The residuals are those of the stored panel times 2**y_exp exactly.
        own = info_criterion(_direct_rss(y0, X0, sel) * 4.0 ** y_exp, 18, len(sel) + 1, "AICc")
        assert stats["incumbent_ic"] == pytest.approx(own, abs=1e-7)
        assert stats["lower_bound"] == pytest.approx(own, abs=1e-7)
        assert stats["optimality_gap"] == 0.0

    @pytest.mark.parametrize("budget", [None, 5])
    def test_the_criterion_moves_by_the_unit_and_the_gap_does_not(self, budget):
        y, X = _panel(9)
        _, base = _search(y, X, 18, node_budget=budget)
        _, stats = _search(*_in_units(y, X, 17, -5), 18, node_budget=budget)
        for key in ("incumbent_ic", "lower_bound"):
            assert stats[key] == pytest.approx(base[key] + _shift(18, 17), abs=1e-9)
        for key in ("nodes", "budget_hit", "certified"):
            assert stats[key] == base[key]
        assert stats["optimality_gap"] == pytest.approx(base["optimality_gap"], abs=1e-9)


class TestTheWorkingSeries:
    """The series the search is handed: centred, each of length one."""

    def test_smoke(self):
        y, X = _panel(0)
        w = _working(y, X)
        assert w.y.shape == (18,) and w.X.shape == (18, 10)
        assert np.all(np.isfinite(w.y)) and np.all(np.isfinite(w.X))
        assert not w.constant.any()

    @pytest.mark.parametrize("seed", range(6))
    def test_each_series_is_centred_and_of_length_one(self, seed):
        y, X = _panel(seed)
        w = _working(y + 1e6, X - 3e4)
        for col in [w.y] + [w.X[:, j] for j in range(10)]:
            _assert_length_one(col)
            assert abs(col.sum()) <= 64 * _EPS * np.abs(col).sum()

    @pytest.mark.parametrize("seed", range(6))
    def test_the_stored_series_are_recovered(self, seed):
        y, X = _panel(seed)
        y, X = _in_units(y + 50.0, X - 7.0, 13, _own_units(seed, 10))
        w = _working(y, X)
        np.testing.assert_allclose(
            w.y_mean + np.ldexp(w.y * w.y_len, w.y_exp), y, rtol=1e-13)
        np.testing.assert_allclose(
            w.x_mean + np.ldexp(w.X * w.x_len, w.x_exp), X, rtol=1e-13)
        assert abs(w.y_mean - y.mean()) <= _mean_rounding(y)
        assert np.all(np.abs(w.x_mean - X.mean(axis=0)) <= 8 * _EPS * np.abs(X).max(axis=0))

    @pytest.mark.parametrize("y_exp, x_exp", [(-26, -26), (400, -400), (-1000, 900), (3, None)])
    def test_the_same_numbers_in_any_binary_unit(self, y_exp, x_exp):
        y, X = _panel(8)
        y, X = y + 4.0, X + 9.0
        if x_exp is None:
            x_exp = _own_units(8, 10, spread=300)
        base = _working(y, X)
        w = _working(*_in_units(y, X, y_exp, x_exp))
        np.testing.assert_array_equal(w.y, base.y)
        np.testing.assert_array_equal(w.X, base.X)
        assert w.y_exp == base.y_exp + y_exp and w.y_len == base.y_len
        np.testing.assert_array_equal(w.x_exp, base.x_exp + x_exp)
        np.testing.assert_array_equal(w.x_len, base.x_len)
        assert w.y_mean == np.ldexp(base.y_mean, y_exp)
        np.testing.assert_array_equal(w.x_mean, np.ldexp(base.x_mean, x_exp))
        np.testing.assert_array_equal(w.constant, base.constant)

    @pytest.mark.parametrize("value", [0.0, 0.1, 7.0, -3.3, 1e8, 1e15, 2.0 ** -1040])
    def test_a_constant_donor_is_a_column_of_zeros(self, value):
        y, X = _panel(0, n_donors=4, T0=14)
        X[:, 2] = value
        w = _working(y, X)
        assert w.constant.tolist() == [False, False, True, False]
        np.testing.assert_array_equal(w.X[:, 2], np.zeros(14))
        assert w.x_mean[2] == value

    @pytest.mark.parametrize("level", [1.0, 1e4, 1e8, 1e9, 1e12, -1e12])
    @pytest.mark.parametrize("exp", [0, 10, -300])
    def test_values_that_differ_in_their_last_place_are_a_constant(self, level, exp):
        # Cause 7. Each stored value carries a rounding of half a unit in its
        # last place, so a series whose spread is one such unit is a constant
        # to the precision it is stored in.
        y, X = _panel(0, n_donors=4, T0=14)
        steps = np.random.default_rng(1).integers(-1, 2, 14)
        X[:, 1] = level + np.spacing(abs(level)) * steps
        w = _working(*_in_units(y, X, exp, exp))
        assert w.constant.tolist() == [False, True, False, False]
        np.testing.assert_array_equal(w.X[:, 1], np.zeros(14))

    @pytest.mark.parametrize("level", [1e4, 1e8, 1e12])
    def test_a_small_spread_above_the_rounding_is_a_donor(self, level):
        y, X = _panel(0, n_donors=4, T0=14)
        X[:, 1] = level * (1.0 + 1e-12 * X[:, 1])
        w = _working(y, X)
        assert not w.constant.any()
        _assert_length_one(w.X[:, 1])

    def test_the_boundary_of_the_constant_rule(self):
        # A donor is a constant when its centred length is at most
        # sqrt(n) * eps * max|x|. Sixteen values alternating between
        # 1024 * (1 + (4 - h) eps) and 1024 * (1 + (4 + h) eps), each exactly
        # representable, have a centred length of sqrt(16) * h * eps * 1024:
        # at the rule's length for h = 1 and twice it for h = 2.
        n = 16
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        X = np.column_stack([np.linspace(0.0, 1.0, n), np.zeros(n)])
        for h, constant in [(1.0, True), (2.0, False)]:
            X[:, 1] = 1024.0 * (1.0 + (4.0 + h * side) * _EPS)
            assert bool(_working(np.arange(n, dtype=float), X).constant[1]) is constant

    def test_no_pre_periods(self):
        w = _working(np.empty(0), np.empty((0, 3)))
        assert w.y.shape == (0,) and w.X.shape == (0, 3)
        assert w.constant.tolist() == [True, True, True]
        assert w.y_mean == 0.0 and w.x_mean.tolist() == [0.0, 0.0, 0.0]
        stats: dict = {}
        assert best_subset_select(np.arange(4.0), np.ones((4, 3)), 0, stats=stats) == []
        assert stats["incumbent_ic"] == np.inf and stats["constant_donors"] == [0, 1, 2]

    def test_a_constant_treated_series_is_zeros(self):
        _, X = _panel(0, n_donors=3, T0=9)
        w = _working(np.full(9, 5.5), X)
        np.testing.assert_array_equal(w.y, np.zeros(9))
        assert w.y_mean == 5.5

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("where", ["treated", "donor"])
    def test_a_value_that_is_not_finite_raises(self, bad, where):
        y, X = _panel(0, n_donors=3, T0=9)
        if where == "treated":
            y[4] = bad
        else:
            X[4, 1] = bad
        with pytest.raises(MlsynthEstimationError, match="finite"):
            _working(y, X)
        with pytest.raises(MlsynthEstimationError, match="finite"):
            best_subset_select(y, X, 9)
        with pytest.raises(MlsynthEstimationError, match="finite"):
            fit_hcw(y, X, 9)

    def test_the_error_names_the_series_that_holds_the_value(self):
        y, X = _panel(0, n_donors=4, T0=9)
        bad_y = y.copy()
        bad_y[2] = np.nan
        with pytest.raises(MlsynthEstimationError, match=r"in the treated series\.$"):
            _working(bad_y, X)
        bad_X = X.copy()
        bad_X[3, 2] = np.inf
        with pytest.raises(MlsynthEstimationError, match=r"in donor 2\.$"):
            _working(y, bad_X)
        bad_X[5, 0] = np.nan
        with pytest.raises(MlsynthEstimationError, match=r"in donor 0, donor 2\.$"):
            _working(y, bad_X)
        with pytest.raises(
                MlsynthEstimationError, match=r"in the treated series, donor 0, donor 2\.$"):
            _working(bad_y, bad_X)


class TestConstantDonors:
    """Cause 7 at the level of the search and the fit."""

    @pytest.mark.parametrize("level", [1.0, 1e8, 1e9, 1e12])
    @pytest.mark.parametrize("exp", [0, 10])
    def test_a_donor_that_varies_in_its_last_place_changes_nothing(self, level, exp):
        y, X = _panel(0, n_donors=6, T0=14)
        base, base_stats = _search(y, X, 14)
        steps = np.random.default_rng(1).integers(-1, 2, 14)
        X7 = np.column_stack([X, level + np.spacing(level) * steps])
        sel, stats = _search(*_in_units(y, X7, exp, exp), 14)
        assert sel == base
        assert stats["constant_donors"] == [6]
        assert stats["certified"] is True

    def test_the_constant_donors_are_reported(self):
        y, X = _panel(0, n_donors=6, T0=14)
        X[:, 1] = 0.1
        X[:, 4] = -2.0
        sel, stats = _search(y, X, 14)
        assert stats["constant_donors"] == [1, 4]
        assert not {1, 4} & set(sel)
        _, clean = _search(*_panel(0, n_donors=6, T0=14), 14)
        assert clean["constant_donors"] == []

    @pytest.mark.parametrize("value", [3.0, 0.1])
    def test_every_donor_constant_gives_the_treated_mean(self, value):
        # No donor explains anything. The search returns the first donor, as it
        # did, and the fit is the treated series' pre-period mean with a zero
        # coefficient: 0.1 is not exactly representable, and its centred
        # column of rounding was fitted with a coefficient of 39.1.
        y, _ = _panel(0, n_donors=4, T0=14)
        X = np.full((14, 4), value)
        sel, beta, intercept, cf = fit_hcw(y, X, 14)
        assert sel == [0]
        np.testing.assert_array_equal(beta, np.zeros(4))
        assert abs(intercept - y.mean()) <= _mean_rounding(y)
        np.testing.assert_array_equal(cf, np.full(14, intercept))

    def test_a_constant_treated_series_is_fitted_by_its_value(self):
        _, X = _panel(0, n_donors=4, T0=14)
        sel, beta, intercept, cf = fit_hcw(np.full(14, 0.1), X, 14)
        assert len(sel) == 1
        np.testing.assert_array_equal(beta, np.zeros(4))
        np.testing.assert_allclose(cf, np.full(14, 0.1), rtol=1e-14)


class TestTheRefit:
    """Cause 6: least squares on the selected donors in the data's units."""

    @pytest.mark.parametrize("exp", [-60, -52, -48, 45, 48, 52, 60])
    @pytest.mark.parametrize("seed", range(4))
    def test_one_selected_donor_in_another_unit(self, seed, exp):
        # Least squares' default rank cut is relative to the largest column;
        # past 2**48 the smaller donors fall under it and are not fitted.
        y, X = _panel(seed, n_post=4)
        sel, beta, intercept, cf = fit_hcw(y, X, 18)
        x_exp = np.zeros(10, dtype=int)
        x_exp[sel[0]] = exp
        sel2, beta2, intercept2, cf2 = fit_hcw(*_in_units(y, X, 0, x_exp), 18)
        assert sel2 == sel
        np.testing.assert_array_equal(np.ldexp(beta2, x_exp), beta)
        assert intercept2 == intercept
        np.testing.assert_array_equal(cf2, cf)

    @pytest.mark.parametrize("y_exp, x_exp", [(-26, -26), (500, -500), (-400, 300), (9, None)])
    def test_the_fit_scales_with_the_units_exactly(self, y_exp, x_exp):
        y, X = _panel(3, n_post=4)
        if x_exp is None:
            x_exp = _own_units(3, 10, spread=200)
        x_exp = np.broadcast_to(np.asarray(x_exp), (10,))
        sel, beta, intercept, cf = fit_hcw(y, X, 18)
        ys, Xs = _in_units(y, X, y_exp, x_exp)
        sel2, beta2, intercept2, cf2 = fit_hcw(ys, Xs, 18)
        assert sel2 == sel
        np.testing.assert_array_equal(np.ldexp(beta2, x_exp - y_exp), beta)
        assert intercept2 == np.ldexp(intercept, y_exp)
        np.testing.assert_array_equal(cf2, np.ldexp(cf, y_exp))

    @pytest.mark.parametrize("seed", range(6))
    def test_the_fit_is_least_squares_on_the_selected_donors(self, seed):
        y, X = _panel(seed, n_post=3)
        sel, beta, intercept, cf = fit_hcw(y, X, 18)
        Z = np.column_stack([np.ones(18), X[:18, sel]])
        ref, *_ = np.linalg.lstsq(Z, y[:18], rcond=None)
        np.testing.assert_allclose(beta[sel], ref[1:], rtol=1e-9)
        assert intercept == pytest.approx(ref[0], abs=1e-9)
        np.testing.assert_allclose(cf, X @ beta + intercept, rtol=1e-12, atol=1e-12)
        off = np.setdiff1d(np.arange(10), sel)
        np.testing.assert_array_equal(beta[off], np.zeros(off.size))

    def test_a_coefficient_outside_the_floating_range_raises(self):
        # The treated series in units of 2**-600 and the donors in units of
        # 2**600: the coefficient is the stored one times 2**1200.
        y, X = _panel(0)
        with pytest.raises(MlsynthEstimationError, match="floating-point range"):
            fit_hcw(*_in_units(y, X, 600, -600), 18)

    def test_a_coefficient_that_underflows_raises(self):
        # The other way round the coefficient is the stored one times
        # 2**-1200, which is zero as a double: a fit that would return the
        # treated mean with every coefficient zero and say nothing.
        y, X = _panel(0)
        with pytest.raises(MlsynthEstimationError, match="floating-point range"):
            fit_hcw(*_in_units(y, X, -600, 600), 18)

    def test_a_coefficient_of_exactly_zero_is_not_an_underflow(self):
        # A selected donor that is a constant has a working coefficient of
        # exactly zero, in any unit.
        y, _ = _panel(0, n_donors=4, T0=14)
        X = np.full((14, 4), 3.0)
        sel, beta, _, _ = fit_hcw(*_in_units(y, X, -600, 600), 14)
        assert sel == [0]
        np.testing.assert_array_equal(beta, np.zeros(4))

    def test_an_unknown_criterion_raises_before_the_search(self):
        y, X = _panel(0)
        with pytest.raises(MlsynthEstimationError, match="criterion"):
            fit_hcw(y, X, 18, criterion="Cp")


def _exact_panel(seed, n_donors=3, T=12, level=5.0):
    """A treated series that is a constant plus an exact combination of every
    donor, up to the rounding of the sum."""
    rng = np.random.default_rng(seed)
    X = rng.normal(level, 1.0, size=(T, n_donors))
    beta = np.array([0.5, 0.3, 0.2, 0.7, 0.4])[:n_donors]
    return 1.0 + X @ beta, X


class TestAnExactFit:
    """Cause 8: a residual that is the rounding of its terms.

    A residual sum of squares is read off as the centred total minus what the
    subset explains. For a subset that reproduces the treated series the two
    are equal and the difference is rounding, positive or negative. The
    criterion is minus infinity for a residual of zero or less, so the sign of
    that rounding decided whether the fit was exact. At five pre-periods AICc
    is undefined above one donor, an exact three-donor fit was kept only when
    the sign fell the right way, and a change of unit flipped it: across units
    of 1e-8 to 1e8 the three donors were kept on 451 of 680 fits.
    """

    _UNITS = [1.0, 1e-8, 1e-3, 0.01, 100.0, 1e5, 1e8, 2.0 ** -30, 2.0 ** 30]

    @pytest.mark.parametrize("seed", range(12))
    def test_an_exact_fit_is_kept_in_every_unit(self, seed):
        y, X = _exact_panel(seed)
        for a in self._UNITS:
            sel, stats = _search(y * a, X * a, 5)
            assert sel == [0, 1, 2], a
            assert stats["incumbent_ic"] == -np.inf
            assert stats["certified"] is True

    @pytest.mark.parametrize("seed", range(40))
    def test_the_tree_alone_keeps_an_exact_fit_in_every_unit(self, seed):
        # With the warm start on, the exact subset is scored by the subset
        # scorer before the tree starts, and the tree never has to recognise
        # it. With it off the tree's own two reads decide: the residual at a
        # node, and the all-in residual a subtree's bound is made of. A
        # positive rounding residue at the second gives a finite bound with an
        # infinite AICc penalty at five pre-periods, and the subtree that
        # holds the exact fit is pruned.
        y, X = _exact_panel(seed)
        r_max = _resolve_nvmax(None, 3, 5)
        for k in range(-8, 9):
            w = _working(y[:5] * 10.0 ** k, X[:5] * 10.0 ** k)
            G, Zty, yty = _gram(w.y, w.X)
            sel = _best_subset_fw(G, Zty, yty, 3, 5, r_max, "AICc", warm_start=False)
            assert sel == [0, 1, 2], k

    @pytest.mark.parametrize("seed", range(12))
    def test_the_scorer_returns_zero_for_an_exact_fit(self, seed):
        y, X = _exact_panel(seed)
        for T0 in (5, 8, 12):
            w = _working(y[:T0], X[:T0])
            assert _subset_rss(*_gram(w.y, w.X), [0, 1, 2]) == 0.0

    @pytest.mark.parametrize("size", [1e-6, 1e-5, 1e-3])
    @pytest.mark.parametrize("seed", range(4))
    def test_a_small_residual_is_a_residual(self, seed, size):
        # A residual a millionth of the series' spread is 1e-12 of the centred
        # total as a sum of squares, a hundred times the rounding of the
        # difference it is read from: it is kept, to two digits or better.
        y, X = _exact_panel(seed)
        y = y + size * np.random.default_rng([seed, 9]).standard_normal(12)
        w = _working(y, X)
        rss = _subset_rss(*_gram(w.y, w.X), [0, 1, 2])
        exact = float(_exact_rss(y, X, [0, 1, 2])
                      / (Fraction(4) ** int(w.y_exp) * Fraction(w.y_len) ** 2))
        assert rss == pytest.approx(exact, rel=0.02, abs=0.0)
        sel, stats = _search(y, X, 12)
        assert sel == [0, 1, 2]
        assert np.isfinite(stats["incumbent_ic"])

    @pytest.mark.parametrize("seed", range(6))
    def test_the_fit_reproduces_the_treated_series(self, seed):
        y, X = _exact_panel(seed, T=16)
        for a in (1.0, 1e-8, 1e8):
            sel, beta, intercept, cf = fit_hcw(y * a, X * a, 5)
            assert sel == [0, 1, 2]
            np.testing.assert_allclose(cf, y * a, rtol=0, atol=1e-9 * a * np.std(y))

    def test_an_exact_single_donor_is_returned_alone(self):
        # Every subset holding the donor reproduces the series; the smallest
        # is found first and nothing replaces it.
        _, X = _exact_panel(3, n_donors=4)
        y = 2.0 - 3.0 * X[:, 2]
        for a in (1.0, 1e-8, 1e8):
            sel, stats = _search(y * a, X * a, 12)
            assert sel == [2]
            assert stats["incumbent_ic"] == -np.inf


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
    T0=st.integers(3, 14),
    noise=st.floats(0.05, 1.0),
    criterion=st.sampled_from(["AICc", "AIC", "BIC"]),
    nvmax_draw=st.one_of(st.none(), st.integers(1, 6)),
    node_budget=st.sampled_from([None, 200_000, 3]),
    duplicate=st.booleans(),
    constant=st.booleans(),
    y_exp=st.integers(-900, 900),
    exps=st.lists(st.integers(-900, 900), min_size=8, max_size=8),
)


@_SETTINGS
@given(**_DOMAIN)
def test_property_the_search_is_the_same_in_every_binary_unit(
        seed, n_donors, T0, noise, criterion, nvmax_draw, node_budget,
        duplicate, constant, y_exp, exps):
    """Every argument of ``best_subset_select`` is drawn, with a duplicated
    donor as the collinear case, a constant donor, and a node budget of three
    as the case where the search stops before it finishes. In any unit that is
    a power of two per series the returned subset and every reported number
    are the stored ones, the criterion and the bound moved by the unit of the
    treated series."""
    y, X = _panel(seed, n_donors=n_donors, T0=T0, noise=noise)
    if duplicate:
        X = np.column_stack([X, X[:, 0]])
    if constant:
        X = np.column_stack([X, np.full(T0, 0.1)])
    N = X.shape[1]
    nvmax = None if nvmax_draw is None else min(nvmax_draw, N)
    kw = dict(criterion=criterion, nvmax=nvmax, node_budget=node_budget)
    base, base_stats = _search(y, X, T0, **kw)
    sel, stats = _search(*_in_units(y, X, y_exp, exps[:N]), T0, **kw)
    assert sel == base
    for key in ("nodes", "budget_hit", "certified", "constant_donors"):
        assert stats[key] == base_stats[key], key
    for key in ("incumbent_ic", "lower_bound"):
        if np.isfinite(base_stats[key]):
            assert stats[key] == pytest.approx(
                base_stats[key] + _shift(T0, y_exp), abs=1e-7), key
        else:
            assert stats[key] == base_stats[key], key
    if np.isfinite(base_stats["optimality_gap"]):
        assert stats["optimality_gap"] == pytest.approx(
            base_stats["optimality_gap"], abs=1e-7)


@_SETTINGS
@given(seed=st.integers(0, 2**16), n_donors=st.integers(1, 6),
       T0=st.integers(5, 14), noise=st.floats(0.05, 1.0),
       criterion=st.sampled_from(["AICc", "AIC", "BIC"]),
       exponent=st.floats(-12.0, 12.0),
       shape=st.sampled_from(["common", "treated", "donors", "per-donor"]))
# In units of 1e-8 every donor's sum of squares is under 1e-14.
@example(seed=0, n_donors=6, T0=14, noise=0.5, criterion="AICc", exponent=-8.0,
         shape="common")
@example(seed=1, n_donors=6, T0=14, noise=0.5, criterion="BIC", exponent=-9.5,
         shape="donors")
# One donor per unit, the units up to 1e12 apart.
@example(seed=2, n_donors=6, T0=14, noise=0.5, criterion="AIC", exponent=12.0,
         shape="per-donor")
def test_property_the_optimum_is_found_in_every_decimal_unit(
        seed, n_donors, T0, noise, criterion, exponent, shape):
    """Units that are powers of ten, from 1e-12 to 1e12: the returned subset is
    the brute-force optimum of the stored panel and is reported as certified.
    A factor that is not a power of two rounds each value, so the subset is
    compared through its criterion and not through its list."""
    y, X = _panel(seed, n_donors=n_donors, T0=T0, noise=noise)
    a = 10.0 ** exponent
    u = np.random.default_rng([seed, 3]).uniform(-1.0, 1.0, n_donors)
    ys = y * a if shape in ("common", "treated") else y
    Xs = {"common": X * a, "treated": X, "donors": X * a,
          "per-donor": X * 10.0 ** (exponent * u)}[shape]
    sel, stats = _search(ys, Xs, T0, criterion=criterion)
    best, _ = _oracle(y, X, criterion)
    if best == np.inf:
        assert sel == []
        return
    assert _direct_ic(y, X, sel, criterion) <= best + _IC_TOL
    assert stats["certified"] is True


@_SETTINGS
@given(seed=st.integers(0, 2**16), n_donors=st.integers(1, 4),
       spare=st.integers(0, 8), exponent=st.floats(-8.0, 8.0),
       level=st.floats(-50.0, 50.0), criterion=st.sampled_from(["AICc", "AIC", "BIC"]))
def test_property_an_exact_fit_is_exact_in_every_unit(
        seed, n_donors, spare, exponent, level, criterion):
    """A treated series that is an exact combination of the donors, at any
    level, in any decimal unit, under any criterion, from the shortest
    pre-period that admits a subset of that size (where AICc is undefined for
    it) upward: the search reports a criterion of minus infinity and the fit
    reproduces the series."""
    T0 = n_donors + 2 + spare
    y, X = _exact_panel(seed, n_donors=n_donors, T=T0 + 2, level=level)
    a = 10.0 ** exponent
    stats: dict = {}
    sel, beta, intercept, cf = fit_hcw(y * a, X * a, T0, criterion=criterion,
                                       select_stats=stats)
    assert stats["incumbent_ic"] == -np.inf
    assert stats["certified"] is True
    spread = float(np.std(y[:T0]))
    np.testing.assert_allclose(cf[:T0], (y * a)[:T0], rtol=0, atol=1e-8 * a * spread)


@_SETTINGS
@given(seed=st.integers(0, 2**16), n_donors=st.integers(1, 5),
       T0=st.integers(3, 14), y_exp=st.integers(-400, 400),
       exps=st.lists(st.integers(-400, 400), min_size=5, max_size=5))
def test_property_the_fit_scales_with_the_units_and_nothing_else(
        seed, n_donors, T0, y_exp, exps):
    """``fit_hcw`` in any binary unit: the same donors, each coefficient in
    the ratio of the two units, the line in the unit of the treated series,
    bit for bit."""
    y, X = _panel(seed, n_donors=n_donors, T0=T0, n_post=3)
    x_exp = np.asarray(exps[:n_donors])
    sel, beta, intercept, cf = fit_hcw(y, X, T0)
    sel2, beta2, intercept2, cf2 = fit_hcw(*_in_units(y, X, y_exp, x_exp), T0)
    assert sel2 == sel
    np.testing.assert_array_equal(np.ldexp(beta2, x_exp - y_exp), beta)
    assert intercept2 == np.ldexp(intercept, y_exp)
    np.testing.assert_array_equal(cf2, np.ldexp(cf, y_exp))


@_SETTINGS
@given(rows=st.integers(1, 9), cols=st.integers(0, 5), data=st.data())
def test_property_the_working_series_over_every_finite_panel(rows, cols, data):
    """Any finite values, zeros, subnormal and very large ones included: the
    working series are finite, each is a column of zeros or of length one,
    and they are the same numbers when a series is moved to another
    binary unit that keeps its values in the normal range."""
    finite = st.floats(allow_nan=False, allow_infinity=False, width=64)
    y = np.array(data.draw(st.lists(finite, min_size=rows, max_size=rows)))
    X = np.array(data.draw(st.lists(st.lists(finite, min_size=cols, max_size=cols),
                                    min_size=rows, max_size=rows))).reshape(rows, cols)
    w = _working(y, X)
    assert w.y.shape == (rows,) and w.X.shape == (rows, cols)
    assert np.all(np.isfinite(w.y)) and np.all(np.isfinite(w.X))
    assert np.isfinite(w.y_mean) and np.all(np.isfinite(w.x_mean))
    for col, dead in [(w.y, not w.y.any())] + [(w.X[:, j], bool(w.constant[j]))
                                               for j in range(cols)]:
        if dead:
            np.testing.assert_array_equal(col, np.zeros(rows))
        else:
            _assert_length_one(col)
    # Move every series whose values are normal numbers to another unit.
    shift = data.draw(st.integers(-40, 40))
    stacked = np.column_stack([y, X])
    tiny = float(np.finfo(float).tiny)
    mag = np.abs(stacked[stacked != 0.0])
    if mag.size and (mag.min() < tiny * 2.0 ** 41 or mag.max() > 2.0 ** 980):
        return
    w2 = _working(np.ldexp(y, shift), np.ldexp(X, shift))
    np.testing.assert_array_equal(w2.y, w.y)
    np.testing.assert_array_equal(w2.X, w.X)
    np.testing.assert_array_equal(w2.constant, w.constant)


@_SETTINGS
@given(y_exp=st.integers(-900, 900), x_exp=st.integers(-900, 900),
       criterion=st.text(max_size=6).filter(lambda s: s not in ("AICc", "AIC", "BIC")),
       nvmax=st.integers(-3, 0),
       backend=st.text(max_size=5).filter(lambda s: s not in ("fw", "scip")),
       bad=st.sampled_from([np.nan, np.inf, -np.inf]))
def test_property_invalid_arguments_raise_in_every_unit(
        y_exp, x_exp, criterion, nvmax, backend, bad):
    """The invalid part of the domain: a translated error, never a subset."""
    y0, X0 = _panel(0, n_donors=4, T0=10)
    y, X = _in_units(y0, X0, y_exp, x_exp)
    with pytest.raises(MlsynthEstimationError, match="criterion"):
        best_subset_select(y, X, 10, criterion=criterion)
    with pytest.raises(MlsynthEstimationError, match="nvmax"):
        best_subset_select(y, X, 10, nvmax=nvmax)
    with pytest.raises(MlsynthEstimationError, match="backend"):
        best_subset_select(y, X, 10, backend=backend)
    X = X.copy()
    X[2, 1] = bad
    with pytest.raises(MlsynthEstimationError, match="finite"):
        best_subset_select(y, X, 10)


# =========================================================================
# RUNG 4: DEGENERATE PANELS IN ANOTHER UNIT
# =========================================================================

class TestDegeneratePanelsInAnotherUnit:

    @pytest.mark.parametrize("exp", [-40, 0, 40])
    def test_a_single_donor(self, exp):
        y, X = _panel(0, n_donors=1, T0=10, n_post=2)
        sel, beta, intercept, cf = fit_hcw(*_in_units(y, X, exp, exp), 10)
        assert sel == [0]
        base = fit_hcw(y, X, 10)
        np.testing.assert_array_equal(cf, np.ldexp(base[3], exp))

    @pytest.mark.parametrize("exp", [-40, 0, 40])
    @pytest.mark.parametrize("T0", [1, 2])
    def test_no_residual_degree_of_freedom_gives_the_treated_mean(self, exp, T0):
        y, X = _panel(0, n_donors=3, T0=T0, n_post=2)
        ys, Xs = _in_units(y, X, exp, exp)
        sel, beta, intercept, cf = fit_hcw(ys, Xs, T0)
        assert sel == []
        np.testing.assert_array_equal(beta, np.zeros(3))
        assert intercept == float(np.mean(ys[:T0]))
        np.testing.assert_array_equal(cf, np.full(T0 + 2, intercept))

    @pytest.mark.parametrize("exp", [-40, 40])
    def test_more_donors_than_periods(self, exp):
        y, X = _panel(2, n_donors=9, T0=6)
        base, base_stats = _search(y, X, 6)
        sel, stats = _search(*_in_units(y, X, exp, exp), 6)
        assert sel == base
        assert stats["nodes"] == base_stats["nodes"]

    @pytest.mark.parametrize("exp", [-40, 40])
    def test_a_duplicated_donor(self, exp):
        # Two copies of a donor, the second in another unit: one donor to the
        # search, and the copy that comes first is the one returned.
        y, X = _panel(5, n_donors=4, T0=12)
        X = np.column_stack([X, X[:, 1]])
        base, _ = _search(y, X, 12)
        sel, stats = _search(*_in_units(y, X, 0, [0, 0, 0, 0, exp]), 12)
        assert sel == base
        assert stats["certified"] is True

    def test_no_donors(self):
        y, _ = _panel(0, n_donors=1, T0=8)
        sel, beta, intercept, cf = fit_hcw(y, np.empty((8, 0)), 8)
        assert sel == [] and beta.shape == (0,)
        np.testing.assert_array_equal(cf, np.full(8, y.mean()))

    def test_the_scorer_on_the_working_series_matches_exact_arithmetic(self):
        # The scorer's rank tolerance is relative to the constant column's
        # length, so it is handed the working series: in units of 2**-40 the
        # stored cross-products would lose every donor.
        y0, X0 = _panel(3, n_donors=4, T0=8)
        y, X = _in_units(y0, X0, -40, [-40, 20, -70, 0])
        w = _working(y, X)
        G, Zty, yty = _gram(w.y, w.X)
        # The working treated series is the centred one of the panel as first
        # drawn, times 2**-40 and divided by y_len * 2**y_exp.
        unit = Fraction(4) ** (-40 - int(w.y_exp)) / Fraction(w.y_len) ** 2
        for r in range(0, 5):
            for cols in combinations(range(4), r):
                exact = float(_exact_rss(y0, X0, cols) * unit)
                assert _subset_rss(G, Zty, yty, cols) == pytest.approx(exact, rel=1e-9, abs=0.0), cols


# =========================================================================
# THE SCIP BACKEND
# =========================================================================

class TestTheScipBackendInAnotherUnit:
    """The optional mixed-integer backend is handed the same cross-products as
    the default search, so it solves the same programmes in any binary unit.
    In stored units its solver compares an objective of size ``2**(2 exp)``
    with tolerances of ``1e-6``: at ``2**-10`` it returned another subset on
    2 of 6 panels, reported as certified, and at ``2**-20`` it had not
    returned after 120 seconds on a panel it solves in under a second."""

    @pytest.mark.parametrize("y_exp, x_exp", [
        (-10, -10), (-27, -27), (21, 0), (0, [0, 0, 24, 0, 0, 0])])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_the_same_subset_and_certificate_as_in_the_stored_unit(self, seed, y_exp, x_exp):
        pytest.importorskip("pyscipopt")
        y, X = _panel(seed, n_donors=6, T0=14, k=3)
        base, base_stats = _search(y, X, 14, backend="scip")
        assert _is_optimal(y, X, base)
        sel, stats = _search(*_in_units(y, X, y_exp, x_exp), 14, backend="scip")
        assert sel == base
        assert stats == base_stats
