"""Tests for the QP front door: the record is right, the log is optional."""
from __future__ import annotations

import dataclasses
import logging
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from numba.extending import is_jitted
from scipy.optimize import linprog

from benchmarks.studies.qp_front_door import front_door as fd, kernels
from benchmarks.studies.qp_front_door.run import prop99
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.solvers import active_set, fastqp
from mlsynth.utils.solvers.active_set import solve_simplex_qp


def panel(seed, m=12, J=8, level=0.0, scale=1.0):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(m, J))
    A = B @ rng.dirichlet(np.ones(J)) + 0.5 * rng.normal(size=m)
    return scale * B + level, scale * A + level


def judge(B, A, w):
    """(objective, gap, rounding, certified, prices, verdict, ...) at ``w``."""
    return kernels.judge(B, B - A[:, None], w, fd.CERTIFIED)


def exact_gap(B, A, w):
    """g'w - min g in rational arithmetic, at w rescaled exactly to sum one."""
    m, J = B.shape
    F = [[Fraction(float(B[i, j])) - Fraction(float(A[i])) for j in range(J)]
         for i in range(m)]
    v = [Fraction(float(x)) for x in w]
    s = sum(v)
    v = [x / s for x in v]
    r = [sum(F[i][j] * v[j] for j in range(J)) for i in range(m)]
    g = [2 * sum(F[i][j] * r[i] for i in range(m)) for j in range(J)]
    return sum(a * b for a, b in zip(g, v)) - min(g), sum(x * x for x in r)


# --- smoke: Prop 99 --------------------------------------------------------
def test_prop99_record():
    B, A, names = prop99()
    s = fd.solve(B, A, names=names)
    w0 = solve_simplex_qp(B, A)
    assert s.outcome.status == "certified"
    assert s.outcome.uniqueness == "unique"
    np.testing.assert_allclose(s.result.weights, w0, atol=1e-9)
    assert s.problem.rank == 19 and s.problem.columns == 38
    assert len(s.result.support) == 6
    # 32 zeros reached from an interior start, at most one per step (NW p. 476)
    assert s.work.fewest_possible == 32
    assert s.work.iterations == 32
    gap, sse = exact_gap(B, A, s.result.weights)
    assert 0 <= gap <= Fraction(1, 10**9) * sse


# --- unit ------------------------------------------------------------------
@pytest.mark.parametrize("method", ["active_set", "projected_gradient"])
def test_every_method_fills_the_same_record(method):
    B, A = panel(0)
    s = fd.solve(B, A, method=method)
    assert s.identity.method == method
    assert {f.name for f in dataclasses.fields(s)} == {
        "identity", "problem", "outcome", "result", "quality", "repairs", "work"}
    assert s.result.bound <= s.result.objective
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.outcome.status = "certified"
    with pytest.raises(ValueError):
        s.result.weights[0] = 1.0


def test_prices_are_what_forcing_a_donor_in_costs():
    B, A = panel(3)
    s = fd.solve(B, A)
    off = [j for j in range(8) if j not in s.result.support]
    t = 1e-5
    for j in off:
        # best fit with weight t forced on donor j: w = t e_j + (1 - t) v
        v = solve_simplex_qp((1 - t) * B, A - t * B[:, j])
        f = np.sum((A - t * B[:, j] - (1 - t) * B @ v) ** 2)
        assert (f - s.result.objective) / t == pytest.approx(s.result.prices[j], rel=1e-2)
    assert np.allclose(s.result.prices[s.result.support], 0.0, atol=1e-9)


def test_cap_is_reported_and_its_gap_is_still_a_bound():
    B, A, _ = prop99()
    s = fd.solve(B, A, max_iter=5)
    best = fd.solve(B, A).result.objective
    assert s.outcome.status == "cap_reached"
    assert s.work.iterations == 5
    assert s.result.objective - s.result.gap <= best < s.result.objective


def test_projected_gradient_stops_at_its_cap_and_says_so():
    B, A, _ = prop99()
    s = fd.solve(B, A, method="projected_gradient", max_iter=50)
    assert (s.outcome.status, s.outcome.uniqueness) == ("cap_reached", "unknown")


def test_a_worse_point_is_refused():
    B, A, _ = prop99()
    w = np.array(fd.solve(B, A).result.weights)
    i, j = np.argsort(w)[-2:]
    w[i] += 1e-3
    w[j] -= 1e-3
    assert not judge(B, A, w)[3]


# --- the log ---------------------------------------------------------------
def test_silent_by_default(capfd, caplog):
    B, A = panel(1)
    with caplog.at_level(logging.DEBUG):
        s = fd.solve(B, A)
    out = capfd.readouterr()
    assert out.out == out.err == "" and not caplog.records
    assert s.work.trajectory is None


@pytest.mark.parametrize("method,line,extra", [("active_set", ("start", "pivot", "stop"), 2),
                                               ("projected_gradient", ("iter",), 0)])
def test_verbose_writes_every_row_to_stderr(capfd, monkeypatch, method, line, extra):
    for log in (fd.logger, active_set.logger):
        monkeypatch.setattr(log, "propagate", False)       # pytest's own root handler
    B, A = panel(1)
    s = fd.solve(B, A, method=method, verbose=True, names=list("abcdefgh"))
    err = capfd.readouterr().err
    assert sum(ln.startswith(line) for ln in err.splitlines()) == s.work.iterations + extra
    assert "certified" in err and "weights    b " in err
    assert not fd.logger.handlers and not active_set.logger.handlers     # taken off again


@pytest.mark.parametrize("method", ["active_set", "projected_gradient"])
def test_trajectory_has_its_methods_columns_and_changes_no_answer(method):
    B, A = panel(2)
    plain = fd.solve(B, A, method=method)
    s = fd.solve(B, A, method=method, trajectory=True)
    assert len(s.work.trajectory) == s.work.iterations + 2 * (method == "active_set")
    assert all(tuple(r) == fd.TRAJECTORY[method] for r in s.work.trajectory)
    assert s.work.trajectory[-1]["objective"] == pytest.approx(s.result.objective)
    np.testing.assert_array_equal(plain.result.weights, s.result.weights)


def test_prop99_trajectory_drops_one_state_a_pivot():
    B, A, _ = prop99()
    rows = fd.solve(B, A, trajectory=True).work.trajectory
    assert [len(r["dropped"]) for r in rows] == [0] + [1] * 32 + [0]
    assert rows[0]["free"] == 38 and rows[-1]["free"] == 6
    assert np.all(np.diff([r["objective"] for r in rows]) <= 1e-9 * rows[0]["objective"])


# --- compiled --------------------------------------------------------------
@pytest.mark.parametrize("m,J", [(1, 5), (12, 8), (30, 120)])
def test_no_solve_leaves_the_compiled_code(monkeypatch, m, J):
    def refuse(*a, **k):
        raise AssertionError("the call left the compiled loop")
    B, A = panel(6, m, J)
    want = np.sum((A - B @ solve_simplex_qp(B, A)) ** 2)
    monkeypatch.setattr(fastqp, "_library", refuse)
    monkeypatch.setattr(fastqp, "fista_warm_start", refuse)
    s = fd.solve(B, A, trajectory=True)
    assert s.outcome.status == "certified"
    assert s.result.objective == pytest.approx(want, rel=1e-8, abs=1e-12)
    for name in ("bound", "judge", "projected_gradient"):
        assert is_jitted(getattr(kernels, name))


# --- edge ------------------------------------------------------------------
def test_one_donor_is_closed_form():
    B, A = panel(0, J=1)
    s = fd.solve(B, A)
    assert s.identity.method == "closed_form" and s.outcome.status == "certified"
    assert s.result.weights[0] == 1.0 and s.outcome.uniqueness == "unique"


def test_duplicated_donor_is_a_face():
    B, A = panel(4)
    j = fd.solve(B, A).result.support[0]
    s = fd.solve(np.column_stack([B, B[:, j]]), A)
    assert s.outcome.status == "certified"
    assert s.outcome.uniqueness == "face"
    assert s.outcome.face_dimension == 1


def test_exact_fit_certifies():
    B, _ = panel(5)
    s = fd.solve(B, B[:, 2])
    assert s.outcome.status == "certified"
    assert s.result.weights[2] == pytest.approx(1.0)


def test_identical_donors_equal_to_target():
    B = np.ones((4, 3))
    s = fd.solve(B, np.ones(4))
    assert s.outcome.status == "certified" and s.outcome.uniqueness == "face"
    assert s.outcome.face_dimension == 2


def whole_number_panel(seed):
    r = np.random.default_rng(seed)
    B, A = panel(seed, int(r.integers(1, 16)), int(r.integers(2, 21)))
    return np.round(B), np.round(A)


def reach(B, A, w):
    """The most any weight can rise with the fit held, by linear programs."""
    n = w.size
    D = B - A[:, None]
    rows, rhs = np.vstack([D, np.ones(n)]), np.append(D @ w, 1.0)
    return max(-linprog(-np.eye(n)[k], A_eq=rows, b_eq=rhs, bounds=(0, 1)).fun - w[k]
               for k in range(n))


@pytest.mark.parametrize("seed", [37, 421, 727, 1441])
def test_a_weight_of_rounding_size_is_not_a_donor(seed):
    # Small whole-number panels with an exact fit left weights near 1e-17, which
    # read as support: two false faces and two refused optima.
    s = fd.solve(*whole_number_panel(seed))
    assert s.outcome.status == "certified"
    assert s.result.weights[s.result.support].min() > 1e-6
    if seed in (37, 421):
        assert s.outcome.uniqueness != "face"


def test_a_free_entry_at_zero_weight_is_a_face():
    # the target is donor 0; donors 1 and 2 straddle it, so the pair fits as well
    B = np.array([[0.0, 1.0, -1.0], [0.0, 1.0, -1.0]])
    c = judge(B, np.zeros(2), np.array([1.0, 0.0, 0.0]))
    # neither donor alone can enter, both together can: not settled here
    assert c[3] and c[5] == kernels.UNKNOWN
    # a stored copy of donor 0 can enter alone
    B = np.column_stack([B, B[:, 0]])
    c = judge(B, np.zeros(2), np.array([1.0, 0.0, 0.0, 0.0]))
    assert (c[5], c[6]) == (kernels.FACE, 2)


# --- failure ---------------------------------------------------------------
@pytest.mark.parametrize("B,A", [
    (np.ones((3, 0)), np.ones(3)), (np.ones((0, 2)), np.ones(0)),
    (np.ones((3, 2)), np.ones(4)), (np.ones(3), np.ones(3)),
    ([["a", "b"]], np.ones(1)), (np.array([[1.0, np.nan]]), np.ones(1)), (np.ones((1, 2)), np.array([np.inf]))])
def test_bad_data_raises(B, A):
    with pytest.raises(MlsynthDataError):
        fd.solve(B, A)


@pytest.mark.parametrize("kw", [{"method": "scip"}, {"max_iter": 0}, {"names": ["a"]}])
def test_bad_settings_raise(kw):
    with pytest.raises(MlsynthConfigError):
        fd.solve(*panel(0), **kw)


# --- properties ------------------------------------------------------------
designs = st.tuples(st.integers(0, 10**6), st.integers(1, 15), st.integers(1, 20))


@settings(max_examples=150, deadline=None)
@given(designs)
def test_certified_means_no_worse_than_the_library(d):
    B, A = panel(*d)
    s = fd.solve(B, A)
    assert s.outcome.status == "certified"
    f = np.sum((A - B @ solve_simplex_qp(B, A)) ** 2)
    assert s.result.objective <= f * (1 + 1e-8) + 1e-12
    assert s.quality.most_negative_weight == 0.0
    assert s.quality.sum_error <= 1e-12


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10**6))
def test_the_uniqueness_verdict_agrees_with_linear_programs(seed):
    B, A = whole_number_panel(seed)
    s = fd.solve(B, A)
    assert s.outcome.status == "certified"
    far = reach(B, A, s.result.weights)
    if s.outcome.uniqueness == "unique":
        assert far <= 1e-6
    elif s.outcome.uniqueness == "face":
        assert far > 1e-9


@settings(max_examples=80, deadline=None)
@given(designs, st.sampled_from([2.0**-20, 2.0**20]))
def test_units_do_not_change_the_answer(d, c):
    B, A = panel(*d)
    a, b = fd.solve(B, A), fd.solve(c * B, c * A)
    np.testing.assert_array_equal(a.result.weights, b.result.weights)
    assert a.outcome == b.outcome


@settings(max_examples=80, deadline=None)
@given(designs, st.integers(0, 10**6))
def test_the_bound_holds_at_any_feasible_point(d, seed):
    B, A = panel(*d)
    w = np.random.default_rng(seed).dirichlet(np.ones(B.shape[1]))
    f, gap, rounding = judge(B, A, w)[:3]
    assert f - gap - rounding <= fd.solve(B, A).result.objective * (1 + 1e-9)
