"""The augsynth engine's plain SCM, with and without unit fixed effects.

Two settings follow GeoLift and augsynth:

* ``augment`` defaults to ``None``, plain simplex SCM, GeoLift's default
  ``model = "none"`` (augsynth ``progfunc = "none"``). It used to default to
  ``"ridge"``, GeoLift's ``model = "Ridge"``.
* ``fixed_effects=False`` fits raw levels. augsynth at ``fixedeff = FALSE``
  passes the panel to ``fit_ridgeaug_formatted``, which centres each period
  across the control units (``X_cent``); under the simplex constraint
  ``sum w = 1`` that centring cancels, ``(X1 - m) - (X0 - 1 m)'w = X1 - X0'w``,
  so the fit is the simplex fit on raw levels and the counterfactual is
  ``Y0 w``, with no intercept. The engine demeaned the plain-SCM path whatever
  the flag said ("the simplex path is the fixed-effect SCM already"), so
  ``fixed_effects=False`` returned the fixed-effects fit, while the conformal
  refit, which demeans only under the flag, tested a different estimator.

Reference values from augsynth 0.2.0 (``7a90ea4``), R 4.3.3: GeoLift's
walkthrough panel without Honolulu, Chicago treated, 75 pre-periods of 90,
``augsynth(Y ~ D, location, time, progfunc = "None", scm = TRUE, fixedeff)``.
augsynth solves its QP with osqp, so its weights carry osqp's tolerance
(about 1e-5), and the tolerances below are set from it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlsynth.config_models import GEOXConfig
from mlsynth.utils.conformal.ridge_inference import conformal_pvalue
from mlsynth.utils.geox_helpers.engines import resolve_engine
from mlsynth.utils.solvers.ridge_augment import simplex_qp

DATA = Path(__file__).resolve().parents[2] / "basedata" / "geolift_market_data.csv"
T0 = 75

# augsynth's weights above 1e-4, and its post-period mean ATT.
R_WEIGHTS = {
    False: {"atlanta": 0.004882, "austin": 0.151582, "cincinnati": 0.012327,
            "dallas": 0.196152, "miami": 0.160458, "minneapolis": 0.129278,
            "nashville": 0.284621, "portland": 0.05263, "saint paul": 0.00807},
    True: {"atlanta": 0.095102, "cincinnati": 0.09581, "dallas": 0.069892,
           "los angeles": 0.036557, "miami": 0.158279, "minneapolis": 0.172867,
           "nashville": 0.231509, "portland": 0.125072, "san antonio": 0.014911},
}
R_ATT = {False: -90.25685261, True: -64.54104707}
R_P_BLOCK = {False: 0.8555555556, True: 0.9888888889}


@pytest.fixture(scope="module")
def chicago():
    d = pd.read_csv(DATA)
    d = d[d.location != "honolulu"]
    wide = d.pivot(index="date", columns="location", values="Y").sort_index()
    donors = wide.drop(columns="chicago")
    return (wide["chicago"].to_numpy(float), donors.to_numpy(float),
            list(donors.columns))


def _fit(y, Y0, **kw):
    return resolve_engine("augsynth").fit_once(y, Y0, T0, T0, len(y) - 1, 1, **kw)


# ---------------------------------------------------------------- the default

def test_the_default_is_plain_scm():
    """GeoLift's default model = "none" is plain SCM, and so is GEOX's."""
    assert GEOXConfig.model_fields["augment"].default is None


def test_the_engine_default_is_plain_scm(chicago):
    y, Y0, _ = chicago
    fit = _fit(y, Y0)
    assert fit.extras["augment"] is None and fit.extras["lambda_"] is None


# ---------------------------------------------------------------- against augsynth

@pytest.mark.parametrize("fe", [False, True])
def test_the_fit_is_augsynths(chicago, fe):
    """Weights to osqp's tolerance and the ATT to what that tolerance moves."""
    y, Y0, names = chicago
    fit = _fit(y, Y0, augment=None, fixed_effects=fe)
    want = np.array([R_WEIGHTS[fe].get(n, 0.0) for n in names])
    np.testing.assert_allclose(fit.donor_weights, want, atol=1e-4)
    att = float(np.mean(y[T0:] - fit.counterfactual[T0:]))
    assert att == pytest.approx(R_ATT[fe], abs=5e-3)


def test_without_fixed_effects_it_is_not_the_fixed_effects_fit(chicago):
    """The two settings are different estimators: 26 units of ATT apart here."""
    y, Y0, _ = chicago
    off = _fit(y, Y0, augment=None, fixed_effects=False)
    on = _fit(y, Y0, augment=None, fixed_effects=True)
    gap = float(np.mean(on.counterfactual[T0:] - off.counterfactual[T0:]))
    assert abs(gap) > 20.0
    assert off.extras["intercept"] == 0.0


@pytest.mark.parametrize("fe", [False, True])
def test_the_conformal_refit_tests_the_fitted_estimator(chicago, fe):
    """The block p-value is deterministic, so it is augsynth's exactly."""
    y, Y0, _ = chicago
    p = conformal_pvalue(y, Y0, T0, ns=1000, seed=0, conformal_type="block",
                         fixed_effects=fe, refit="sc")
    assert p == pytest.approx(R_P_BLOCK[fe], abs=1e-9)


# ---------------------------------------------------------------- unit

def test_without_fixed_effects_the_weights_are_the_raw_simplex_fit(chicago):
    y, Y0, _ = chicago
    fit = _fit(y, Y0, augment=None, fixed_effects=False)
    w = simplex_qp(Y0[:T0], y[:T0])
    np.testing.assert_allclose(fit.donor_weights, w, atol=1e-10)
    np.testing.assert_allclose(fit.counterfactual, Y0 @ fit.donor_weights, rtol=0, atol=0)


# ---------------------------------------------------------------- properties

@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), T=st.integers(8, 40), J=st.integers(2, 12),
       level=st.floats(-1e3, 1e3), shift=st.floats(-1e3, 1e3))
def test_property_the_two_estimators(seed, T, J, level, shift):
    """Without fixed effects the counterfactual is a convex combination of the
    donors in every period (no intercept takes it outside their range). With
    them the fit matches shapes: shifting the treated unit's level moves the
    counterfactual by the same constant and leaves the weights."""
    rng = np.random.default_rng(seed)
    Y0 = level + rng.standard_normal((T, J)).cumsum(axis=0)
    y = Y0 @ rng.dirichlet(np.ones(J)) + rng.standard_normal(T) + shift
    n_pre = T - 3
    eng = resolve_engine("augsynth")
    off = eng.fit_once(y, Y0, n_pre, n_pre, T - 1, 1, augment=None, fixed_effects=False)
    span = np.abs(Y0).max() + 1.0
    assert off.extras["intercept"] == 0.0
    assert np.all(off.counterfactual >= Y0.min(axis=1) - 1e-9 * span)
    assert np.all(off.counterfactual <= Y0.max(axis=1) + 1e-9 * span)
    on = eng.fit_once(y, Y0, n_pre, n_pre, T - 1, 1, augment=None, fixed_effects=True)
    moved = eng.fit_once(y + 100.0, Y0, n_pre, n_pre, T - 1, 1, augment=None,
                         fixed_effects=True)
    np.testing.assert_allclose(moved.donor_weights, on.donor_weights, atol=1e-7)
    np.testing.assert_allclose(moved.counterfactual - on.counterfactual, 100.0,
                               atol=1e-6 * span)
