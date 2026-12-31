"""simplex_qp through the compiled loop: the same bits, the same verdict.

``ridge_augment.simplex_qp`` is the base solve of every augmented synthetic
control fit and of every fold of its penalty's cross-validation: 7,920 solves on
GeoLift's walkthrough, about 0.27 ms each, mostly the interpreter. It routes
through ``fastqp.solve``, ``active_set.solve_simplex_qp`` compiled operation by
operation, which returns the library's weights bit for bit. ``simplex_qp`` reads
the solver's verdict to decide whether to fall back to cvxpy, so the compiled
loop returns that verdict too, the library's info dict to the bit.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth.exceptions import MlsynthDataError, MlsynthEstimationError
from mlsynth.utils.solvers import active_set, fastqp
from mlsynth.utils.solvers import ridge_augment
from mlsynth.utils.solvers.ridge_augment import SimplexFallbackWarning, simplex_qp

SETTINGS = settings(max_examples=150, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])


@st.composite
def _problems(draw):
    m = draw(st.integers(2, 40))
    J = draw(st.one_of(st.integers(1, 40), st.integers(80, 95)))
    rng = np.random.default_rng(draw(st.integers(0, 10_000)))
    B = rng.standard_normal((m, J)) * draw(st.sampled_from([1e-4, 1.0, 37.0, 1e5]))
    B = B + draw(st.sampled_from([0.0, 1e3]))           # a shared level
    if draw(st.booleans()):
        B = np.asfortranarray(B)
    A = B[:, : max(1, J // 3)].mean(axis=1) + rng.standard_normal(m) * draw(
        st.sampled_from([1e-6, 0.5, 10.0]))
    start = draw(st.sampled_from(["none", "feasible", "infeasible"]))
    ws = None
    if start == "feasible":
        ws = rng.uniform(0, 1, J)
        ws /= ws.sum()
    elif start == "infeasible":
        ws = rng.standard_normal(J)
    return B, A, ws


def _no_library(*args, **kwargs):
    raise AssertionError("handed to the library: the compiled loop was not tested")


def _same_info(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert np.float64(a[k]).tobytes() == np.float64(b[k]).tobytes(), k


# ---------------------------------------------------------------- smoke

def test_smoke_simplex_qp_returns_the_library_weights():
    r = np.random.default_rng(0)
    B, A = r.standard_normal((30, 8)), r.standard_normal(30)
    w = simplex_qp(B, A)
    want = active_set.solve_simplex_qp(B, A)
    assert w.tobytes() == want.tobytes()
    assert abs(w.sum() - 1.0) < 1e-12 and w.min() >= 0.0


# ---------------------------------------------------------------- properties

@SETTINGS
@given(_problems())
def test_property_the_verdict_is_the_librarys_bit_for_bit(problem):
    """Weights and the info dict (pivots, converged, certified, kkt_error): the
    library's, to the bit, over layouts, scales, levels, pools that take the
    FISTA seed and every kind of start."""
    B, A, ws = problem
    w0, i0 = active_set.solve_simplex_qp(B, A, warm_start=ws, return_info=True)
    with pytest.MonkeyPatch.context() as mp:      # the compiled loop, not a hand-off
        mp.setattr(fastqp, "_library", _no_library)
        w1, i1 = fastqp.solve(B, A, warm_start=ws, return_info=True)
    assert w1.tobytes() == w0.tobytes()
    _same_info(i0, i1)


@SETTINGS
@given(_problems())
def test_property_simplex_qp_is_unchanged_by_the_compiled_path(problem):
    B, A, ws = problem
    with warnings.catch_warnings(), pytest.MonkeyPatch.context() as mp:
        warnings.simplefilter("error", SimplexFallbackWarning)
        mp.setattr(fastqp, "_library", _no_library)
        fast = simplex_qp(B, A, warm_start=ws)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fastqp, "KERNEL", False)
        slow = simplex_qp(B, A, warm_start=ws)
    assert fast.tobytes() == slow.tobytes()


#: Views numpy stores with gaps: what slicing a panel hands the solver.
_VIEWS = {
    "years of a column-ordered panel": lambda B, A: (np.asfortranarray(np.vstack([B, B]))[:len(B)], A),
    "some donors of a row-ordered panel": lambda B, A: (np.repeat(B, 2, axis=1)[:, ::2], A),
    "rows in reverse": lambda B, A: (B[::-1].copy()[::-1], A),
    "a target read off a table": lambda B, A: (B, np.column_stack([A, A])[:, 0]),
}


@SETTINGS
@given(_problems(), st.sampled_from(sorted(_VIEWS)))
def test_property_a_sliced_panel_stays_compiled_with_the_same_bits(problem, view):
    B, A, ws = problem
    if A.size < 2:                                # one period is the library's
        return
    Bv, Av = _VIEWS[view](B, A)
    np.testing.assert_array_equal(Bv, B)
    kept = Bv.copy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fastqp, "_library", _no_library)
        fast = simplex_qp(Bv, Av, warm_start=ws)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fastqp, "KERNEL", False)
        slow = simplex_qp(Bv, Av, warm_start=ws)
    assert fast.tobytes() == slow.tobytes()
    np.testing.assert_array_equal(Bv, kept)


# ---------------------------------------------------------------- routing

def test_simplex_qp_reaches_the_compiled_kernel(monkeypatch):
    seen, real = [], fastqp._core
    monkeypatch.setattr(fastqp, "_core", lambda *a: seen.append(1) or real(*a))
    r = np.random.default_rng(1)
    simplex_qp(r.standard_normal((25, 6)), r.standard_normal(25))
    assert seen == [1]


# ---------------------------------------------------------------- the verdict

def test_an_uncertified_point_is_reported_as_the_library_reports_it(monkeypatch):
    """A NaN in the design leaves the loop uncertified, with a NaN KKT error:
    the compiled loop returns the library's point and verdict, and with
    return_info neither warns. (Lowering CERTIFY_TOL is no way to make a point
    uncertified here: the library's release threshold reads it as well, so its
    loop pivots differently, while the kernel's threshold is the constant.)"""
    B = np.ones((6, 3))
    B[2, 1] = np.nan
    A = np.zeros(6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w0, i0 = active_set.solve_simplex_qp(B, A, return_info=True)
        monkeypatch.setattr(fastqp, "_library", _no_library)
        w1, i1 = fastqp.solve(B, A, return_info=True)
    assert w1.tobytes() == w0.tobytes()
    assert i1["converged"] is i0["converged"] is False
    assert i1["certified"] is i0["certified"] is False
    assert i1["pivots"] == i0["pivots"]
    assert np.isnan(i1["kkt_error"]) and np.isnan(i0["kkt_error"])


@pytest.mark.parametrize("certified", [True, False])
def test_simplex_qp_acts_on_the_compiled_verdict(certified, monkeypatch):
    """simplex_qp returns the compiled point when the verdict is converged, and
    otherwise goes to the cvxpy fallback and reports it."""
    r = np.random.default_rng(4)
    B, A = r.standard_normal((20, 5)), r.standard_normal(20)
    planted = np.full(5, 0.2)
    monkeypatch.setattr(fastqp, "solve", lambda *a, **k: (planted, {
        "pivots": 0, "converged": certified, "certified": certified, "kkt_error": 0.5}))
    if certified:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert simplex_qp(B, A) is planted
    else:
        with pytest.warns(SimplexFallbackWarning, match="did not certify"):
            w = simplex_qp(B, A)
        assert w is not planted
        assert w.tobytes() != planted.tobytes()
        assert abs(w.sum() - 1.0) < 1e-9 and w.min() >= 0.0


# ---------------------------------------------------------------- edges

@pytest.mark.parametrize("make", [
    lambda r: (r.standard_normal((10, 1)), r.standard_normal(10)),            # one donor
    lambda r: (r.standard_normal((1, 6)), r.standard_normal(1)),              # one period: the library's
    lambda r: (r.standard_normal((2, 6)), r.standard_normal(2)),              # two periods
    lambda r: (np.tile(r.standard_normal((12, 1)), (1, 4)), r.standard_normal(12)),  # identical donors
    lambda r: (r.standard_normal((12, 30))[:, ::2], r.standard_normal(12)),   # a strided view
    lambda r: (r.standard_normal((12, 5)).astype(np.float32), r.standard_normal(12)),  # float32
])
def test_edge_inputs_return_the_librarys_bits(make):
    B, A = make(np.random.default_rng(5))
    w0, i0 = active_set.solve_simplex_qp(np.asarray(B, float), A, return_info=True)
    w1, i1 = fastqp.solve(B, A, return_info=True)
    assert w1.tobytes() == w0.tobytes()
    _same_info(i0, i1)


def test_a_design_with_no_donors_raises_as_the_library_does():
    with pytest.raises(ValueError, match="no columns"):
        simplex_qp(np.zeros((5, 0)), np.zeros(5))


@pytest.mark.parametrize("compiled", [True, False])
def test_a_nonfinite_design_is_refused_not_returned(compiled, monkeypatch):
    """A NaN in the design leaves the active set uncertified (a NaN KKT error)
    on either path, and the fallback refuses the data: an error, never weights.

    The refusal is the fallback's own, before any solver sees the data: what a
    solver does with a NaN differs by version (cvxpy 1.9.4 raises ValueError
    while canonicalising; CI's Clarabel raised SolverError), so the contract
    cannot rest on either."""
    monkeypatch.setattr(fastqp, "KERNEL", compiled)
    B = np.ones((6, 3))
    B[2, 1] = np.nan
    w, info = fastqp.solve(B, np.zeros(6), return_info=True)
    assert info["converged"] is False and np.isnan(info["kkt_error"])
    with pytest.raises(MlsynthDataError, match="NaN or Inf"):
        simplex_qp(B, np.zeros(6))


@pytest.mark.parametrize("where", ["design", "target"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_the_fallback_refuses_nonfinite_data_before_any_solver(where, bad,
                                                               monkeypatch):
    import cvxpy as cp
    called = []
    monkeypatch.setattr(cp.Problem, "solve",
                        lambda self, *a, **k: called.append(k) or None)
    B, A = np.ones((6, 3)), np.zeros(6)
    if where == "design":
        B[2, 1] = bad
    else:
        A[4] = bad
    with pytest.raises(MlsynthDataError, match="NaN or Inf"):
        ridge_augment._simplex_qp_cvxpy(B, A)
    assert called == []


def _uncertifiable(monkeypatch):
    """Send every solve to the fallback: the active set reports no certificate."""
    real = fastqp.solve

    def never(B, A, **kw):
        kw.pop("return_info", None)
        w, info = real(B, A, return_info=True, **kw)
        return w, dict(info, converged=False, certified=False)

    monkeypatch.setattr(fastqp, "solve", never)


def test_a_solver_that_raises_hands_over_to_the_next(monkeypatch):
    """A solver that raises has not returned an optimum, so the chain moves on
    to SCS, as it does on a non-optimal status."""
    import cvxpy as cp
    _uncertifiable(monkeypatch)
    real = cp.Problem.solve
    tried = []

    def flaky(self, *a, solver=None, **k):
        tried.append(solver)
        if solver == cp.CLARABEL:
            raise cp.error.SolverError("Solver 'CLARABEL' failed.")
        return real(self, *a, solver=solver, **k)

    monkeypatch.setattr(cp.Problem, "solve", flaky)
    rng = np.random.default_rng(0)
    B, A = rng.normal(size=(12, 4)), rng.normal(size=12)
    with pytest.warns(SimplexFallbackWarning, match="CLARABEL: raised"):
        w = simplex_qp(B, A)
    assert tried == [cp.CLARABEL, cp.SCS]
    assert w.min() >= 0.0 and abs(w.sum() - 1.0) < 1e-12
    np.testing.assert_allclose(w, active_set.solve_simplex_qp(B, A), atol=1e-4)


def test_when_every_solver_raises_the_fit_raises(monkeypatch):
    import cvxpy as cp
    _uncertifiable(monkeypatch)

    def broken(self, *a, solver=None, **k):
        raise cp.error.SolverError(f"Solver {solver!r} failed.")

    monkeypatch.setattr(cp.Problem, "solve", broken)
    rng = np.random.default_rng(1)
    B, A = rng.normal(size=(12, 4)), rng.normal(size=12)
    with pytest.warns(SimplexFallbackWarning, match="SCS: raised"), \
            pytest.raises(MlsynthEstimationError, match="no solver returned"):
        simplex_qp(B, A)
