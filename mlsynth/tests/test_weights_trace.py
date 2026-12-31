"""The simplex helpers pass the solver's log on, and it changes nothing.

``simplex_qp``, ``solve_weights`` and ``lower_level_weights`` stand between an
estimator and the active set. Each takes ``trace`` and hands it to the solver, so
an estimator's log can hold the pivots of every fit it makes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.bilevel import BilevelProblem, lower_level_weights
from mlsynth.utils.solvers.active_set import TRACE_COLUMNS, solve_simplex_qp
from mlsynth.utils.solvers.ridge_augment import simplex_qp
from mlsynth.utils.weights import WeightConstraint, WeightObjective, solve_weights

SETTINGS = settings(max_examples=40, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])


def _panel(seed, m, J, level):
    r = np.random.default_rng(seed)
    B = level + r.standard_normal((m, J))
    return B, B @ r.dirichlet(np.ones(J)) + 0.3 * r.standard_normal(m)


def _lower(B, A, **kw):
    r = np.random.default_rng(0)
    prob = BilevelProblem(y1_pre=A, Y0_pre=B, X1=r.standard_normal(3),
                          X0=r.standard_normal((3, B.shape[1])))
    return lower_level_weights(prob, np.array([0.5, 0.2, 0.3]), 1e-6, **kw)


HELPERS = {
    "simplex_qp": lambda B, A, **kw: simplex_qp(B, A, **kw),
    "solve_weights": lambda B, A, **kw: solve_weights(B, A, **kw).weights,
    "lower_level_weights": _lower,
}


@pytest.mark.parametrize("name", sorted(HELPERS))
@SETTINGS
@given(seed=st.integers(0, 2**16), m=st.integers(2, 20), J=st.integers(1, 12),
       level=st.sampled_from([0.0, 100.0]))
def test_property_the_log_is_the_solves_own_and_changes_no_bit(name, seed, m, J, level):
    B, A = _panel(seed, m, J, level)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = HELPERS[name](B, A)
        logged = HELPERS[name](B, A, trace=rows.append)
    assert logged.tobytes() == plain.tobytes()
    assert tuple(rows[0]) == TRACE_COLUMNS
    assert rows[0]["event"] == "start" and rows[-1]["event"] in ("stop", "cap_reached")
    assert rows[-1]["free"] == np.count_nonzero(logged)


def test_solve_weights_logs_the_program_it_solves():
    """The ridge and the intercept are folded in before the solve; the log is of
    the folded program."""
    B, A = _panel(1, 15, 6, 10.0)
    rows, want = [], []
    solve_weights(B, A, WeightConstraint(intercept=True), WeightObjective(ridge=2.0),
                  trace=rows.append)
    Bs = np.vstack([B - B.mean(axis=0), np.sqrt(2.0) * np.eye(6)])
    As = np.concatenate([A - A.mean(), np.sqrt(2.0) * WeightObjective(ridge=2.0).target(6)])
    solve_simplex_qp(Bs, As, trace=want.append)
    assert [r["objective"] for r in rows] == pytest.approx([r["objective"] for r in want])


@pytest.mark.parametrize("con", [
    WeightConstraint(sum_to_one=False),
    WeightConstraint(nonneg=False),
    WeightConstraint(nonneg=False, sum_to_one=False),
])
def test_a_polyhedron_without_a_log_refuses_the_request(con):
    B, A = _panel(2, 12, 4, 0.0)
    with pytest.raises(MlsynthConfigError, match="no per-pivot log"):
        solve_weights(B, A, con, trace=[].append)


@pytest.mark.parametrize("name", sorted(HELPERS))
def test_a_trace_that_cannot_be_called_is_refused(name):
    B, A = _panel(3, 12, 4, 0.0)
    with pytest.raises(MlsynthConfigError, match="trace must be callable"):
        HELPERS[name](B, A, trace="yes")
