"""rfPDA does not move with the level or the units of the data.

A regression tree splits on the order of a control's values and predicts the
mean outcome of a leaf, so a forest's predictions, measured from the outcome's
level, are the same whatever constant is added to the outcome or to a control
and whatever positive unit each is measured in. The refit that follows is an
OLS regression with a constant, which has the same slopes at any level. The
selected donors, their ranking, their coefficients and the counterfactual's
distance from the level therefore do not depend on either.

On the code before this file they did. Twelve panels of eight donors and twenty
pre-treatment periods (the generator below, 60 trees), each compared with its
own fit at level zero:

===============================  ==========================================
level added to every series      result
===============================  ==========================================
1e6                              selection differs on 8 of 12
1e8                              selection differs on 12 of 12
1e10                             12 of 12; counterfactual off by a median of
                                 1.5 pre-period standard deviations
1e12                             raises "no control with pre-treatment
                                 variation" on 12 of 12
===============================  ==========================================

===============================  ==========================================
every series multiplied by       result
===============================  ==========================================
2**-40                           raises the same error on 12 of 12
2**-30, 2**-24                   selection differs on 11 of 12
2**-20                           selection differs on 6 of 12
2**100                           same selection, counterfactual off by a
                                 median of 0.19 standard deviations
2**130                           scikit-learn's ``ValueError`` on 12 of 12
===============================  ==========================================

Six causes, each measured alone:

1. scikit-learn stores the controls in single precision. At a level of 1e8 a
   control with a spread of a few units keeps 1.2 distinct values over twelve
   training rows, and above ``2**128`` it does not fit at all.
2. The split criterion is the one-pass variance ``sum(y**2)/n - mean(y)**2``,
   which cancels at the square of the outcome's level: trees grown on an
   outcome at 1e8 have 2.8 nodes where the same trees at level zero have 14.6.
   Its stopping tests are absolute (a node whose variance is at most
   ``2.2e-16`` is a leaf; two values of a control within ``1e-7`` are one
   value), so small units stop the trees too.
3. A control was dropped as constant when its standard deviation fell below
   ``1e-10 * max(max|y|, 1)``: a threshold in the outcome's units and at the
   outcome's level, with a floor of one.
4. The refit regressed on the stored design ``[1, X]`` by ``lstsq``, whose rank
   cutoff drops the constant's direction once the columns are long enough: from
   a level of 1e7, and from a unit of ``2**60``.
5. The standard error's moving-average fit has absolute stopping rules, and the
   test for a constant error series had an absolute tolerance of ``1e-8``. The
   standard error divided by the unit moved by a median of 14% at ``2**-10``
   and 26% from ``2**-27`` down. Dividing the series by a power of two before
   the fit removes that for units that are powers of two and for no others:
   over 1,200 series of 8 to 40 values in units between ``1e-6`` and ``1e6``,
   the fit's scaling still moved by a median of ``2e-6`` for first-order
   fits and ``6e-6`` for second-order ones, and by more than ``1e-5`` on 333
   of them, because the two fitted series then differ by a factor between a
   half and two.
6. With more controls than pre-treatment periods, many candidate splits cut
   the rows the same way and score the same in exact arithmetic. The tree
   keeps whichever sum rounds higher, and that rounding follows the digits the
   data are stored with. On the luxury-watch panel (87 controls, 35
   pre-treatment periods) multiplying every series by 100 changed the selected
   controls on 5 of 5 seeds; on panels of sixty controls from the generator
   below, multiplying by 0.001 changed them on 4 of 4. No level or extreme
   unit is needed, only a unit that is not a power of two.

The panels sit on a grid of ``2**-10``, so adding a level and multiplying by a
power of two store exactly and the comparisons below are between the same real
numbers. Other units are tested on panels of sixty controls, where the stored
series differ in their last digits and the working series do not. The refit
has an oracle that shares no code with the library: least squares in exact
rational arithmetic, which is also the oracle for sums of the working outcome.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PDA
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pda_helpers.config import PDAConfig
from mlsynth.utils.pda_helpers.rf import estimation as rf_est
from mlsynth.utils.pda_helpers.rf import inference as rf_inf
from mlsynth.utils.pda_helpers.rf import rf_ate_inference, rf_select

T0, N_POST, N = 20, 8, 8
GRID = 1024.0
SEEDS = [0, 1, 2]
LEVELS = [1e3, 1e6, 1e8, 1e12, -1e8]
POWERS = [-600, -40, -30, 100, 130, 600]
FOREST = dict(n_estimators=40, seed=0)
# A fit with nothing tuned and three prefixes searched, for the generated cases.
SMALL = dict(n_estimators=8, mtry=2, max_depth=3, k_max=3)

# The working series' grid, and a pool wider than the pre-treatment window.
STEP = 2.0 ** -22
WIDE = dict(n_estimators=30, seed=0)
OTHER_UNITS = [(0.0, 0.001), (0.1, 1.0), (1.0 / 3.0, 3.0)]

pytestmark = pytest.mark.filterwarnings("ignore")


# ----------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------
def _panel(seed: int, n_donors: int = N, t0: int = T0) -> Tuple[np.ndarray, np.ndarray]:
    """A two-factor panel on a grid of ``2**-10``; the first three donors carry the outcome."""
    rng = np.random.default_rng(seed)
    T = t0 + N_POST
    f = rng.standard_normal((T, 2))
    X = f @ rng.standard_normal((2, n_donors)) + 0.5 * rng.standard_normal((T, n_donors))
    y = X[:, :3] @ np.array([0.5, 0.3, 0.2]) + 0.3 * rng.standard_normal(T)
    return np.round(y * GRID) / GRID, np.round(X * GRID) / GRID


@lru_cache(maxsize=None)
def _base(seed: int):
    y, X = _panel(seed)
    return rf_select(y, X, T0, **FOREST)


def _wide_panel(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    return _panel(seed, n_donors=60)


@lru_cache(maxsize=None)
def _wide_base(seed: int):
    y, X = _wide_panel(seed)
    return rf_select(y, X, T0, **WIDE)


def _assert_same_fit(fit, base, level: float = 0.0, power: int = 0) -> None:
    """``fit`` is ``base`` with every series moved to ``(series + level) * 2**power``."""
    selected, beta, _, cf, meta = fit
    selected0, beta0, _, cf0, meta0 = base
    assert selected == selected0, "the selected donors moved"
    assert meta["importance_order"] == meta0["importance_order"], "the ranking moved"
    assert meta["dropped_constant"] == meta0["dropped_constant"]
    assert np.array_equal(beta, beta0), "the coefficients moved"
    want = (cf0 + level) * 2.0 ** power
    # The level is added to the counterfactual last, in one rounded addition.
    slack = 4.0 * float(np.spacing(np.abs(want).max())) if level else 0.0
    assert float(np.abs(cf - want).max()) <= slack, "the counterfactual moved"


# ----------------------------------------------------------------------
# Rung 0-1: the reproduction, at a level and in other units
# ----------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("seed", SEEDS)
def test_the_same_donors_are_selected_at_any_level(seed, level):
    y, X = _panel(seed)
    _assert_same_fit(rf_select(y + level, X + level, T0, **FOREST), _base(seed), level=level)


@pytest.mark.parametrize("power", POWERS)
@pytest.mark.parametrize("seed", SEEDS)
def test_the_same_donors_are_selected_in_any_units(seed, power):
    y, X = _panel(seed)
    s = 2.0 ** power
    _assert_same_fit(rf_select(y * s, X * s, T0, **FOREST), _base(seed), power=power)


@pytest.mark.parametrize("power", [-34, 34])
def test_the_outcome_s_units_do_not_decide_which_controls_are_constant(power):
    """The outcome alone in other units: every coefficient carries the unit."""
    y, X = _panel(0)
    s = 2.0 ** power
    selected, beta, _, cf, meta = rf_select(y * s, X, T0, **FOREST)
    selected0, beta0, _, cf0, meta0 = _base(0)
    assert meta["dropped_constant"] == []
    assert selected == selected0 and meta["importance_order"] == meta0["importance_order"]
    assert np.array_equal(beta, beta0 * s)
    assert np.array_equal(cf, cf0 * s)


@pytest.mark.parametrize("power", [-40, 40])
def test_one_control_in_other_units_keeps_its_place(power):
    """The top-ranked control alone in other units: its coefficient carries the inverse."""
    y, X = _panel(1)
    selected0, beta0, _, cf0, meta0 = _base(1)
    top = meta0["importance_order"][0]
    X2 = X.copy()
    X2[:, top] *= 2.0 ** power
    selected, beta, _, cf, meta = rf_select(y, X2, T0, **FOREST)
    assert top in selected and selected == selected0
    assert meta["importance_order"] == meta0["importance_order"]
    want = beta0.copy()
    want[top] /= 2.0 ** power
    assert np.array_equal(beta, want)
    assert np.array_equal(cf, cf0)


def test_levels_that_differ_by_series_change_nothing():
    """Each series at a level of its own, as stored panels are."""
    y, X = _panel(2)
    shifts = np.array([3e7, -2e5, 0.0, 4096.0, 1e9, -7e6, 5e3, 2e8])
    fit = rf_select(y + 1e6, X + shifts, T0, **FOREST)
    _assert_same_fit(fit, _base(2), level=1e6)


@pytest.mark.parametrize("level,power", [(1e8, 0), (0.0, -30)])
def test_the_seed_spread_is_the_same_at_any_level_and_unit(level, power):
    """The seed diagnostic re-runs the selection; it reads the same working series."""
    y, X = _panel(0)
    s = 2.0 ** power
    base = rf_select(y, X, T0, n_seeds=2, **FOREST)[4]["seed_sensitivity"]
    got = rf_select((y + level) * s, (X + level) * s, T0, n_seeds=2, **FOREST)[4]["seed_sensitivity"]
    for key in ("n_seeds", "selection_jaccard_mean", "n_selected_min", "n_selected_max"):
        assert got[key] == base[key], key
    for key in ("att_mean", "att_sd", "att_min", "att_max"):
        assert got[key] == pytest.approx(base[key] * s, rel=1e-6, abs=1e-6 * s)


# ----------------------------------------------------------------------
# Rung 2: the working series the forests are grown on
# ----------------------------------------------------------------------
def test_the_working_series_start_at_zero_in_units_of_their_own_range():
    y, X = _panel(3)
    X[:T0, 5] = 7.25
    yw, Xw = rf_est._working_series(y[:T0], X[:T0])
    assert yw[0] == 0.0 and not Xw[0].any()
    assert np.abs(yw).max() == 1.0
    top = np.abs(Xw).max(axis=0)
    assert not Xw[:, 5].any(), "a control with one pre-treatment value is exact zeros"
    assert (top[np.arange(N) != 5] == 1.0).all()
    # Each value is its difference from the first, over the largest, to the grid.
    d = X[:T0, 0] - X[0, 0]
    assert np.abs(Xw[:, 0] - d / np.abs(d).max()).max() <= STEP / 2.0


def test_a_series_that_never_moves_gets_a_unit_scale():
    assert rf_est._power_of_two_above(0.0) == 1.0
    yw, Xw = rf_est._working_series(np.full(6, 3.0), np.full((6, 2), -4.0))
    assert not yw.any() and not Xw.any()


@pytest.mark.parametrize("power", [0, -600, 600])
def test_each_refit_column_is_scaled_to_a_length_between_a_half_and_one(power):
    _, X = _panel(3)
    Z = X[:T0] - X[:T0].mean(axis=0)
    Z[:, 4] = 0.0
    s = 2.0 ** power
    scale = rf_est._column_scale(Z * s)
    assert (np.frexp(scale)[0] == 0.5).all(), "powers of two"
    assert scale[4] == 1.0, "a column of zeros keeps a unit scale"
    live = np.arange(N) != 4
    U = (Z * s) / scale
    length = np.sqrt((U[:, live] ** 2).sum(axis=0))
    assert ((length >= 0.5) & (length < 1.0)).all()
    assert np.array_equal(scale[live], rf_est._column_scale(Z)[live] * s)


@settings(max_examples=200, deadline=None)
@given(st.floats(min_value=1e-300, max_value=1e300, allow_nan=False))
def test_the_scale_is_the_power_of_two_just_above(size):
    scale = float(rf_est._power_of_two_above(size))
    mantissa, _ = np.frexp(scale)
    assert mantissa == 0.5, "a power of two"
    assert 0.5 <= size / scale < 1.0


_grid_ints = st.integers(min_value=-(2 ** 20), max_value=2 ** 20)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    rows=st.lists(st.lists(_grid_ints, min_size=4, max_size=4), min_size=2, max_size=8),
    level=st.integers(min_value=-(2 ** 40), max_value=2 ** 40),
    power=st.integers(min_value=-300, max_value=300),
)
def test_the_working_series_are_the_same_numbers_at_any_level_and_unit(rows, level, power):
    """Property: an exact shift and an exact change of unit leave them bit for bit."""
    A = np.array(rows, dtype=float) / GRID
    y, X = A[:, 0], A[:, 1:]
    s = 2.0 ** power
    yw, Xw = rf_est._working_series(y, X)
    yw2, Xw2 = rf_est._working_series((y + level) * s, (X + level) * s)
    assert np.array_equal(yw, yw2) and np.array_equal(Xw, Xw2)


# ----------------------------------------------------------------------
# Rung 2: the grid the working series are rounded to
# ----------------------------------------------------------------------
def _splits(a: float, b: float) -> bool:
    """Whether scikit-learn's tree separates two values of a control."""
    from sklearn.tree import DecisionTreeRegressor
    tree = DecisionTreeRegressor().fit(np.array([[a], [b]]), np.array([0.0, 1.0]))
    return tree.tree_.node_count == 3


@pytest.mark.parametrize("seed", SEEDS)
def test_the_working_series_lie_on_a_grid_that_single_precision_stores(seed):
    y, X = _wide_panel(seed)
    yw, Xw = rf_est._working_series(y[:T0] * 0.001, X[:T0] * 7.0 + 0.1)
    assert STEP == 2.0 ** -rf_est._GRID_BITS
    assert np.array_equal(np.round(yw / STEP) * STEP, yw), "the outcome is off the grid"
    assert np.array_equal(np.round(Xw / STEP) * STEP, Xw), "a control is off the grid"
    assert np.array_equal(Xw.astype(np.float32).astype(float), Xw), "the cast rounds"
    assert np.abs(yw).max() == 1.0 and (np.abs(Xw).max(axis=0) == 1.0).all()


def test_two_values_of_a_control_are_one_value_or_can_be_split():
    """Values 7e-8 of the range apart are one value; values 3e-7 apart are split.

    scikit-learn treats two values of a control within ``1e-7`` as one, in
    single precision. A grid step above that leaves no pair for the threshold
    to decide.
    """
    x = np.array([0.0, 1.0, 0.5, 0.5 + 7e-8, 0.25, 0.25 + 3e-7, 0.75, 0.125])
    _, Xw = rf_est._working_series(np.arange(8.0), x[:, None])
    w = Xw[:, 0]
    assert w[3] == w[2]
    assert w[5] != w[4] and _splits(w[4], w[5])
    v = np.unique(w)
    assert all(_splits(a, b) for a, b in zip(v[:-1], v[1:]))


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
                min_size=2, max_size=10))
def test_any_two_working_values_of_a_control_are_equal_or_can_be_split(values):
    """Property: the split threshold never decides between two working values."""
    x = np.array(values)
    _, Xw = rf_est._working_series(np.zeros(x.size), x[:, None])
    v = np.unique(Xw[:, 0])
    assert all(_splits(a, b) for a, b in zip(v[:-1], v[1:]))


@settings(max_examples=150, deadline=None)
@given(values=st.lists(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
                       min_size=3, max_size=40),
       data=st.data())
def test_sums_of_the_working_outcome_are_exact_in_any_order(values, data):
    """Property: two splits that cut the rows the same way add up the same outcome.

    A tree scores a split from the sum of the outcome on each side, added in the
    order of the control it splits on. Sums that round differ by control in
    their last digits, and those digits then choose among splits that are tied.
    """
    y = np.array(values)
    yw, _ = rf_est._working_series(y, y[:, None])
    order = data.draw(st.permutations(list(range(y.size))))
    counts = data.draw(st.lists(st.integers(min_value=0, max_value=5),
                                min_size=y.size, max_size=y.size))
    exact = sum(Fraction(float(v)) * c for v, c in zip(yw, counts))
    total = 0.0
    for i in order:
        total += counts[i] * yw[i]
    assert Fraction(total) == exact


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    rows=st.lists(st.lists(st.integers(min_value=-4096, max_value=4096), min_size=4, max_size=4),
                  min_size=2, max_size=8),
    level=st.floats(min_value=-100.0, max_value=100.0),
    unit=st.floats(min_value=1e-6, max_value=1e6),
)
def test_the_working_series_are_the_same_numbers_in_any_units(rows, level, unit):
    """Property: a level and a unit that do not store exactly leave them bit for bit.

    The panel is on a grid of ``2**-10``, so a working value is a ratio ``p/q``
    with ``q <= 2**13`` and sits at least ``2**-23 / q`` from the nearest point
    where the grid's rounding changes; storing the panel at the level and in the
    unit moves it by at most ``2**-35 / q``.
    """
    A = np.array(rows, dtype=float) / GRID
    y, X = A[:, 0], A[:, 1:]
    yw, Xw = rf_est._working_series(y, X)
    yw2, Xw2 = rf_est._working_series((y + level) * unit, (X + level) * unit)
    assert np.array_equal(yw, yw2) and np.array_equal(Xw, Xw2)


# ----------------------------------------------------------------------
# Rung 0-1: units that are not powers of two, on a pool wider than the window
# ----------------------------------------------------------------------
@pytest.mark.parametrize("level,unit", OTHER_UNITS)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_same_donors_are_selected_in_units_that_are_not_powers_of_two(seed, level, unit):
    """Sixty controls on twenty periods: many splits cut the rows the same way.

    The stored series at the level and in the unit are not the same digits, so
    the comparison is to rounding in the refit, not bit for bit.
    """
    y, X = _wide_panel(seed)
    selected0, _, _, cf0, meta0 = _wide_base(seed)
    selected, _, _, cf, meta = rf_select((y + level) * unit, (X + level) * unit, T0, **WIDE)
    assert selected == selected0, "the selected donors moved"
    assert meta["importance_order"] == meta0["importance_order"], "the ranking moved"
    assert np.abs(cf / unit - level - cf0).max() <= 1e-9 * np.std(y[:T0])


# ----------------------------------------------------------------------
# Rung 2: the refit, against exact rational least squares
# ----------------------------------------------------------------------
def _exact_slopes(y: np.ndarray, X: np.ndarray) -> List[Fraction]:
    """Slopes of the regression of ``y`` on ``[1, X]`` in exact rational arithmetic."""
    n, k = X.shape
    yf = [Fraction(float(v)) for v in y]
    Xf = [[Fraction(float(v)) for v in row] for row in X]
    ybar = sum(yf) / n
    xbar = [sum(Xf[t][j] for t in range(n)) / n for j in range(k)]
    A = [[sum((Xf[t][i] - xbar[i]) * (Xf[t][j] - xbar[j]) for t in range(n))
          for j in range(k)] + [sum((Xf[t][i] - xbar[i]) * (yf[t] - ybar) for t in range(n))]
         for i in range(k)]
    for i in range(k):                      # Gauss-Jordan; the panels have full rank
        piv = next(r for r in range(i, k) if A[r][i] != 0)
        A[i], A[piv] = A[piv], A[i]
        A[i] = [v / A[i][i] for v in A[i]]
        for r in range(k):
            if r != i and A[r][i] != 0:
                A[r] = [a - A[r][i] * b for a, b in zip(A[r], A[i])]
    return [A[i][k] for i in range(k)]


@pytest.mark.parametrize("level", [0.0, 1e6, 1e8, 1e12])
@pytest.mark.parametrize("seed", SEEDS)
def test_the_refit_is_least_squares_at_any_level(seed, level):
    y, X = _panel(seed)
    cols = [0, 1, 2]
    exact = np.array([float(b) for b in _exact_slopes(y[:T0], X[:T0, cols])])
    beta, const, cf = rf_est._ols(y[:T0] + level, X[:T0] + level, cols, X + level)
    assert np.abs(beta[cols] - exact).max() <= 1e-12 * np.abs(exact).max()
    assert not beta[3:].any()
    fitted = X[:, cols] @ exact + (y[:T0].mean() - X[:T0, cols].mean(axis=0) @ exact)
    assert np.abs(cf - level - fitted).max() <= 1e-11 + 4.0 * np.spacing(abs(level))


def test_the_refit_is_least_squares_on_controls_sixteen_orders_apart():
    y, X = _panel(4)
    cols = [0, 1, 2]
    unit = np.array([1e8, 1.0, 1e-8])
    exact = np.array([float(b) for b in _exact_slopes(y[:T0], X[:T0, cols] * unit)])
    Xu = X.copy()
    Xu[:, cols] *= unit
    beta, _, cf = rf_est._ols(y[:T0], Xu[:T0], cols, Xu)
    assert np.abs(beta[cols] / exact - 1.0).max() <= 1e-10
    _, _, cf_plain = rf_est._ols(y[:T0], X[:T0], cols, X)
    assert np.abs(cf - cf_plain).max() <= 1e-10


def test_the_reported_intercept_reproduces_the_counterfactual():
    y, X = _panel(5)
    beta, const, cf = rf_est._ols(y[:T0], X[:T0], [1, 4, 6], X)
    assert np.abs(X @ beta + const - cf).max() <= 1e-12
    assert abs(float(np.mean(y[:T0] - cf[:T0]))) <= 1e-13, "a fit with a constant has mean-zero residuals"


def test_the_refit_on_a_repeated_control_still_projects():
    """Edge: a selected set of rank two in three columns fits as its two columns do."""
    y, X = _panel(6)
    X[:, 3] = X[:, 0]
    _, _, cf_dup = rf_est._ols(y[:T0], X[:T0], [0, 1, 3], X)
    _, _, cf = rf_est._ols(y[:T0], X[:T0], [0, 1], X)
    assert np.abs(cf_dup - cf).max() <= 1e-12


# ----------------------------------------------------------------------
# Rung 4: which controls are constant, and what is refused
# ----------------------------------------------------------------------
def test_a_control_is_dropped_only_when_it_takes_one_value_before_treatment():
    y, X = _panel(0)
    X[:, 5] = 1e15                                  # one value, at a large level
    X[:T0, 6] = -3.5                                # one value before treatment, moving after
    X[:, 7] = 1.0 + 2.0 ** -46 * np.round(X[:, 7] * GRID)   # moving by 1e-11 of its level
    _, beta, _, _, meta = rf_select(y, X, T0, **FOREST)
    assert meta["dropped_constant"] == [5, 6]
    assert 7 in meta["importance_order"]
    assert beta[5] == 0.0 and beta[6] == 0.0


@pytest.mark.parametrize("level", [0.0, 1e12])
def test_a_pool_with_no_pre_treatment_variation_is_refused_at_any_level(level):
    y, X = _panel(0, n_donors=3)
    X[:T0, :] = 1.0
    with pytest.raises(MlsynthConfigError, match="pre-treatment variation"):
        rf_select(y + level, X + level, T0, **FOREST)


@pytest.mark.parametrize("where", ["donor", "outcome"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_value_that_is_not_finite_is_refused(where, bad):
    y, X = _panel(0)
    if where == "donor":
        X[3, 2] = bad
    else:
        y[4] = bad
    with pytest.raises(MlsynthDataError, match="finite"):
        rf_select(y, X, T0, **FOREST)


def test_a_range_too_wide_to_subtract_is_refused():
    y, X = _panel(0)
    X[:, 1] = np.where(np.arange(T0 + N_POST) % 2 == 0, 1.5e308, -1.5e308)
    with pytest.raises(MlsynthDataError, match="finite"):
        rf_select(y, X, T0, **FOREST)


# ----------------------------------------------------------------------
# Rung 3: the property, over levels, units and settings
# ----------------------------------------------------------------------
@settings(max_examples=12, deadline=None, derandomize=True,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    level=st.integers(min_value=-(2 ** 36), max_value=2 ** 36),
    power=st.integers(min_value=-300, max_value=300),
    split=st.sampled_from(["temporal", "random"]),
    importance=st.sampled_from(["permutation", "oob"]),
    fit_seed=st.integers(min_value=0, max_value=5),
)
def test_the_fit_is_the_same_at_any_level_and_unit(seed, level, power, split, importance, fit_seed):
    """Property: ``(series + level) * 2**power`` gives the same donors, ranking and slopes."""
    y, X = _panel(seed, n_donors=5, t0=12)
    kw = dict(SMALL, split=split, importance=importance, seed=fit_seed)
    base = rf_select(y, X, 12, **kw)
    s = 2.0 ** power
    fit = rf_select((y + level) * s, (X + level) * s, 12, **kw)
    _assert_same_fit(fit, base, level=float(level), power=power)


# ----------------------------------------------------------------------
# The standard error
# ----------------------------------------------------------------------
def _errors(seed: int, n: int = T0 + N_POST) -> np.ndarray:
    """A first-order moving-average series on the grid."""
    u = np.random.default_rng(seed).standard_normal(n + 1)
    return np.round((u[1:] + 0.6 * u[:-1]) * GRID) / GRID


@pytest.mark.parametrize("power", [-300, -40, -27, -10, 10, 40, 300])
def test_the_standard_error_carries_the_unit(power):
    y, cf = _panel(0)[0], np.zeros(T0 + N_POST)
    cf[:] = y - _errors(7)
    att0, se0, ci0, p0 = rf_ate_inference(y, cf, T0)
    s = 2.0 ** power
    att, se, ci, p = rf_ate_inference(y * s, cf * s, T0)
    assert se0 > 0.0
    assert (att, se, ci, p) == (att0 * s, se0 * s, (ci0[0] * s, ci0[1] * s), p0)


@settings(max_examples=25, deadline=None, derandomize=True,
          suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n=st.integers(min_value=8, max_value=30),
    q=st.sampled_from([1, 2]),
    power=st.integers(min_value=-300, max_value=300),
)
def test_the_moving_average_fit_carries_the_unit(seed, n, q, power):
    """Property: the fit's scaling is unit-free and its residuals carry the unit."""
    e = _errors(seed, n)
    s = 2.0 ** power
    scale0, resid0 = rf_inf._ma_fit(e, q)
    scale, resid = rf_inf._ma_fit(e * s, q)
    assert scale == scale0
    assert np.array_equal(resid, resid0 * s)


OTHER_ERROR_UNITS = [0.001, 1.0 / 3.0, 7.0, 100.0]


def _real_errors(seed: int, n: int = 30) -> np.ndarray:
    """A first-order moving-average series with all its digits, off any grid."""
    u = 0.3 * np.random.default_rng(seed).standard_normal(n + 1)
    return u[1:] + 0.6 * u[:-1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_fitted_error_series_has_largest_entry_one_and_lies_on_the_grid(seed):
    e = _real_errors(seed)
    w, top = rf_inf._working_errors(e)
    assert top == np.abs(e).max()
    assert np.abs(w).max() == 1.0
    assert np.array_equal(w / STEP, np.round(w / STEP)), "multiples of the step"
    assert np.abs(w - e / top).max() <= STEP / 2.0


@pytest.mark.parametrize("unit", OTHER_ERROR_UNITS + [2.0 ** -300, 2.0 ** 300])
def test_the_fitted_error_series_is_the_same_numbers_in_any_units(unit):
    """Dollars or cents, the likelihood fit is handed the same numbers."""
    for seed in range(12):
        for e in (_errors(seed), _real_errors(seed)):
            w0, top0 = rf_inf._working_errors(e)
            w, top = rf_inf._working_errors(e * unit)
            assert np.array_equal(w, w0), (seed, unit)
            assert top == pytest.approx(top0 * unit, rel=1e-15)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    values=st.lists(st.integers(min_value=-4096, max_value=4096), min_size=4, max_size=40)
    .filter(lambda v: len(set(v)) > 1),
    unit=st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_the_fitted_error_series_does_not_depend_on_the_unit(values, unit):
    """Property: for an error series on a ``2**-10`` grid, any unit gives the
    same fitted numbers bit for bit.

    A fitted value is ``p / q`` for integers with ``q <= 4096``, so times
    ``2**22`` it sits at least ``1 / (2 q) >= 2**-13`` from a rounding
    boundary; storing the series in another unit moves it by at most
    ``2**-28``."""
    e = np.array(values, dtype=float) / GRID
    w0, _ = rf_inf._working_errors(e)
    w, _ = rf_inf._working_errors(e * unit)
    assert np.array_equal(w, w0)


@pytest.mark.parametrize("unit", OTHER_ERROR_UNITS)
@pytest.mark.parametrize("q", [1, 2])
def test_the_moving_average_fit_is_the_same_in_units_that_are_not_powers_of_two(unit, q):
    """The fit's scaling is the same number and its residuals carry the unit.

    On the code before this test the scaling moved by a median of ``2e-6``
    and, on short series, by more than itself."""
    for seed in range(12):
        for e in (_errors(seed), _real_errors(seed)):
            scale0, resid0 = rf_inf._ma_fit(e, q)
            scale, resid = rf_inf._ma_fit(e * unit, q)
            assert scale == scale0, (seed, unit, q)
            assert np.allclose(resid, resid0 * unit, rtol=1e-14, atol=0.0)


@settings(max_examples=25, deadline=None, derandomize=True,
          suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n=st.integers(min_value=8, max_value=40),
    q=st.sampled_from([1, 2]),
    unit=st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_the_moving_average_fit_does_not_depend_on_the_unit(seed, n, q, unit):
    """Property: in any unit the scaling is the same number."""
    e = _errors(seed, n)
    scale0, resid0 = rf_inf._ma_fit(e, q)
    scale, resid = rf_inf._ma_fit(e * unit, q)
    assert scale == scale0
    assert np.allclose(resid, resid0 * unit, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("unit", OTHER_ERROR_UNITS)
def test_the_standard_error_carries_a_unit_that_is_not_a_power_of_two(unit):
    y = _panel(0)[0]
    cf = y - _real_errors(7, T0 + N_POST)
    att0, se0, ci0, p0 = rf_ate_inference(y, cf, T0)
    att, se, ci, p = rf_ate_inference(y * unit, cf * unit, T0)
    assert se0 > 0.0
    assert se == pytest.approx(se0 * unit, rel=1e-12)
    assert att == pytest.approx(att0 * unit, rel=1e-12)
    assert p == pytest.approx(p0, rel=1e-10)
    assert ci[0] == pytest.approx(ci0[0] * unit, rel=1e-10)
    assert ci[1] == pytest.approx(ci0[1] * unit, rel=1e-10)


def test_a_small_error_series_is_fitted_not_taken_for_constant():
    e = _errors(11) * 2.0 ** -40
    scale, resid = rf_inf._ma_fit(e, 1)
    assert not np.array_equal(resid, e), "the fallback returns the series itself"
    assert scale != 1.0


@pytest.mark.parametrize("power", [-300, 0, 300])
def test_a_constant_error_series_falls_back_in_any_units(power):
    flat = np.full(12, 2.0 * 2.0 ** power)
    scale, resid = rf_inf._ma_fit(flat, 1)
    assert scale == 1.0 and np.array_equal(resid, flat)
    nearly = flat * (1.0 + 1e-7 * np.arange(12) / 12.0)
    scale, resid = rf_inf._ma_fit(nearly, 1)
    assert scale == 1.0 and np.array_equal(resid, nearly)


def test_the_standard_error_does_not_move_with_the_level():
    """The gap ``y - counterfactual`` is formed at the level, so it carries the
    level's rounding; the standard error agrees to that rounding's size."""
    y, X = _panel(0)
    _, _, _, cf0, _ = _base(0)
    att0, se0, _, _ = rf_ate_inference(y, cf0, T0)
    for level in (1e6, 1e8):
        _, _, _, cf, _ = rf_select(y + level, X + level, T0, **FOREST)
        att, se, _, _ = rf_ate_inference(y + level, cf, T0)
        assert abs(att - att0) <= 8.0 * np.spacing(level)
        assert abs(se / se0 - 1.0) <= 1e-4


# ----------------------------------------------------------------------
# Through the estimator
# ----------------------------------------------------------------------
def _frame(y: np.ndarray, X: np.ndarray) -> pd.DataFrame:
    T = y.shape[0]
    rows = [{"unit": "treated", "time": t, "y": y[t], "d": int(t >= T0)} for t in range(T)]
    for j in range(X.shape[1]):
        rows += [{"unit": f"d{j}", "time": t, "y": X[t, j], "d": 0} for t in range(T)]
    return pd.DataFrame(rows)


def _pda(y: np.ndarray, X: np.ndarray):
    cfg = PDAConfig(df=_frame(y, X), outcome="y", treat="d", unitid="unit", time="time",
                    method="rf", rf_n_estimators=40, rf_seed=0, display_graphs=False)
    return PDA(cfg).fit().fits["rf"]


@pytest.mark.parametrize("level,power", [(1e8, 0), (0.0, -30), (0.0, 130)])
def test_pda_reports_the_same_donors_and_effect_at_a_level_and_in_other_units(level, power):
    y, X = _panel(1)
    y[T0:] += 2.0
    s = 2.0 ** power
    base = _pda(y, X)
    fit = _pda((y + level) * s, (X + level) * s)
    assert fit.selected_donors == base.selected_donors
    assert fit.metadata["importance_order"] == base.metadata["importance_order"]
    assert fit.att == pytest.approx(base.att * s, rel=1e-6)
    assert set(fit.donor_weights) == set(base.donor_weights)
    for name, w in base.donor_weights.items():
        assert fit.donor_weights[name] == pytest.approx(w, rel=1e-9)


@pytest.mark.parametrize("level,unit", [(0.0, 0.001), (0.1, 100.0)])
def test_pda_reports_the_same_donors_in_units_that_are_not_powers_of_two(level, unit):
    y, X = _panel(1)
    y[T0:] += 2.0
    base = _pda(y, X)
    fit = _pda((y + level) * unit, (X + level) * unit)
    assert fit.selected_donors == base.selected_donors
    assert fit.metadata["importance_order"] == base.metadata["importance_order"]
    assert fit.att == pytest.approx(base.att * unit, rel=1e-9)
    for name, w in base.donor_weights.items():
        assert fit.donor_weights[name] == pytest.approx(w, rel=1e-8)
