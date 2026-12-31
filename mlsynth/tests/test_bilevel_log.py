"""The bilevel search for the predictor weights V, logged trial by trial.

``solve_bilevel`` tries one V after another and scores each by a donor-weight fit.
``trace`` gets a row per trial and ``pivot_trace`` the pivots of its fit, just
before. What is pinned: the log moves no bit, its rows rebuild what the solver
returns, and a backend without a log says so.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.bilevel import (
    BilevelProblem, WEIGHTING_COLUMNS, lower_level_weights, solve_bilevel)
from mlsynth.utils.solvers.active_set import TRACE_COLUMNS
from mlsynth.utils.solvers.simplex import mspe

SETTINGS = settings(max_examples=30, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])


def problem(seed=0, K=3, J=5, T=10, feasible=False, noise=(0.5, 0.7)):
    r = np.random.default_rng(seed)
    Y = 20 + np.cumsum(r.standard_normal((T, J)), axis=0)
    w = r.dirichlet(np.ones(J))
    X = r.standard_normal((K, J))
    y = Y @ w + (0 if feasible else noise[0]) * r.standard_normal(T)
    x = X @ w + (0 if feasible else noise[1]) * r.standard_normal(K)
    return BilevelProblem(y1_pre=y, Y0_pre=Y, X1=x, X0=X)


def solve(prob, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_bilevel(prob, **kw)


def logged(prob, **kw):
    """The solution, its trial rows, and each trial's pivot rows."""
    trials, pivots, pending = [], [], []

    def close(row):
        trials.append(row)
        pivots.append(pending[:])
        pending.clear()
    sol = solve(prob, trace=close, pivot_trace=pending.append, **kw)
    assert pending == []
    return sol, trials, pivots


@SETTINGS
@given(seed=st.integers(0, 2**16), K=st.integers(1, 4), J=st.integers(1, 7),
       T=st.integers(2, 14), feasible=st.booleans(), refine=st.booleans())
@example(seed=0, K=3, J=5, T=10, feasible=True, refine=True)
@example(seed=0, K=3, J=5, T=10, feasible=False, refine=True)
@example(seed=1, K=3, J=5, T=10, feasible=False, refine=True)
def test_property_the_rows_rebuild_the_answer_and_move_no_bit(seed, K, J, T, feasible, refine):
    prob = problem(seed, K, J, T, feasible)
    plain = solve(prob, refine=refine)
    sol, rows, pivots = logged(prob, refine=refine)
    assert sol.V.tobytes() == plain.V.tobytes() and sol.W.tobytes() == plain.W.tobytes()
    assert (sol.upper_loss, sol.stage, sol.iterations) == (plain.upper_loss, plain.stage, plain.iterations)
    assert all(tuple(r) == WEIGHTING_COLUMNS for r in rows)
    assert [r["trial"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(r["seconds"] >= 0 for r in rows)
    for p in pivots:                            # one fit per trial, whole
        assert [q["event"] for q in p].count("start") == 1 and p[0]["event"] == "start"
        assert p[-1]["event"] in ("stop", "cap_reached") and tuple(p[0]) == TRACE_COLUMNS

    first = rows[0]
    assert (first["stage"], first["loss"], first["eps"]) == ("unconstrained", sol.lower_bound, None)
    if sol.stage == "unconstrained":
        assert [r["event"] for r in rows] == ["certified"]
        assert first["V"] == tuple(sol.V) and first["gap"] == 0.0
        assert first["best_loss"] == sol.upper_loss
        return
    assert first["event"] == "bound"
    assert first["V"] is first["best_loss"] is first["gap"] is None
    corners = [r for r in rows if r["stage"] == "corner"]
    assert [r["predictor"] for r in corners] == list(range(K))
    assert [r["loss"] for r in corners] == sol.metadata["corner_losses"]
    assert all(r["V"] == tuple(np.eye(K)[r["predictor"]]) for r in corners)

    lead = np.inf                               # the lead is over the V the search could return
    for r in rows[1:]:
        if r["event"] in ("corner", "start", "accepted"):
            lead = min(lead, r["loss"])
        assert r["best_loss"] == lead and r["gap"] == lead - sol.lower_bound
    assert lead == sol.upper_loss
    winner = next(r for r in rows[1:] if r["loss"] == lead and r["event"] != "probe")
    assert winner["V"] == tuple(sol.V) and winner["stage"] == sol.stage

    descent = [r for r in rows if r["stage"] == "tykhonov"]
    assert max([r["step"] for r in descent], default=0) == sol.iterations
    for r in rows[1:]:
        W = lower_level_weights(prob, np.array(r["V"]), r["eps"])
        assert mspe(prob.y1_pre, prob.Y0_pre, W) == r["loss"]


def test_the_descent_reads_step_by_step():
    """A step is its base, one probe per predictor, then the move it makes."""
    # Few panels take a step at all; this one takes several.
    sol, rows, _ = logged(problem(16, K=5, J=6, noise=(2.0, 2.0)))
    descent = [r for r in rows if r["stage"] == "tykhonov"]
    assert sum(r["event"] == "accepted" for r in descent) > 1
    assert descent[0]["event"] == "start" and descent[0]["step"] == 0
    held, best, run = descent[0]["V"], descent[0]["loss"], 0
    for i in range(1, sol.iterations + 1):
        base, *probes, move = [r for r in descent if r["step"] == i]
        assert base["event"] == "base" and base["V"] == held
        assert [r["event"] for r in probes] == ["probe"] * 5
        assert [r["predictor"] for r in probes] == [0, 1, 2, 3, 4]
        for r in probes:
            bump = np.subtract(r["V"], held)
            assert np.flatnonzero(bump).tolist() == [r["predictor"]]
        assert move["event"] == ("accepted" if move["loss"] < best - 1e-12 else "rejected")
        if move["event"] == "accepted":
            held, best, run = move["V"], move["loss"], run + 1
        ends = move["event"] == "rejected" or run == 8     # then the outcomes weigh half as much
        run = 0 if ends else run
        for later in (r for r in descent if r["step"] == i + 1):
            assert later["eps"] == base["eps"] * (0.5 if ends else 1)


def test_the_trials_come_while_it_runs(monkeypatch):
    from mlsynth.utils.bilevel import stages
    seen, rows, real = [], [], stages.simplex_qp
    monkeypatch.setattr(stages, "simplex_qp",
                        lambda *a, **k: seen.append(len(rows)) or real(*a, **k))
    solve(problem(1), trace=rows.append)
    assert seen == list(range(len(rows)))


def test_each_callback_stands_alone():
    trials, pivots = [], []
    solve(problem(1), trace=trials.append)
    solve(problem(1), pivot_trace=pivots.append)
    assert len(trials) == sum(p["event"] == "start" for p in pivots) > 3


def test_a_row_can_be_kept_and_changed_without_touching_the_search():
    def spoil(row):
        row.update(V=None, loss=-1.0, best_loss=-1.0)
    assert solve(problem(1), trace=spoil).V.tobytes() == solve(problem(1)).V.tobytes()


@pytest.mark.parametrize("method", ["mscmt", "regression", "penalized", "exact"])
@pytest.mark.parametrize("name", ["trace", "pivot_trace"])
def test_a_backend_without_a_log_refuses_the_request(method, name):
    with pytest.raises(MlsynthConfigError, match="no log"):
        solve_bilevel(problem(), method=method, **{name: [].append})


@pytest.mark.parametrize("name", ["trace", "pivot_trace"])
def test_a_trace_that_cannot_be_called_is_refused(name):
    with pytest.raises(MlsynthConfigError, match=f"{name} must be callable"):
        solve_bilevel(problem(), **{name: "yes"})
