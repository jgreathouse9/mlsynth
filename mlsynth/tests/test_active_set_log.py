"""The simplex active set's log: off by default, complete when asked for.

``trace`` receives one row per working-set change, after the change, between a
``start`` row and a last row holding the returned point. The rows replay: apply
each one's ``added``, ``dropped`` and ``capped`` to the start and the result is
the returned support. Neither ``trace`` nor ``verbose`` changes the answer.
"""
from __future__ import annotations

import logging
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.solvers import active_set as mod
from mlsynth.utils.solvers import fastqp
from mlsynth.utils.solvers.active_set import TRACE_COLUMNS, solve_simplex_qp


def design(seed, m=12, J=9):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(m, J)) + 3.0
    A = B @ rng.dirichlet(np.full(J, 0.5)) + 0.4 * rng.normal(size=m)
    return B, A, rng


def traced(B, A, **kw):
    rows = []
    w, info = solve_simplex_qp(B, A, return_info=True, trace=rows.append, **kw)
    return w, info, rows


def replay(rows):
    free, capped = set(rows[0]["added"]), set(rows[0]["capped"])
    assert (len(free), len(capped)) == (rows[0]["free"], rows[0]["at_cap"])
    for row in rows[1:]:
        for name in ("added", "dropped", "capped"):
            free -= set(row[name])
            capped -= set(row[name])
        free |= set(row["added"])
        capped |= set(row["capped"])
        assert (len(free), len(capped)) == (row["free"], row["at_cap"])
    return free, capped


def objective(B, A, w, linear=None):
    return float(np.sum((A - B @ w) ** 2) + (0.0 if linear is None else linear @ w))


# --- smoke and unit --------------------------------------------------------
def test_rows_replay_to_the_answer():
    B, A, _ = design(0)
    w, info, rows = traced(B, A)
    assert [tuple(r) for r in rows] == [TRACE_COLUMNS] * len(rows)
    assert rows[0]["event"] == "start" and rows[-1]["event"] == "stop"
    assert {r["event"] for r in rows[1:-1]} <= {"pivot"}
    assert len(rows) == info["pivots"] + 2
    assert [r["pivot"] for r in rows] == [*range(info["pivots"] + 1), info["pivots"]]
    assert replay(rows)[0] == set(np.flatnonzero(w > 0))
    assert rows[-1]["objective"] == pytest.approx(objective(B, A, w))
    assert rows[-1]["gap"] <= 1e-9 * rows[-1]["objective"]


def test_objective_and_gap_are_in_the_callers_units():
    B, A, rng = design(1)
    a = traced(B, A)[2]
    b = traced(64.0 * B, 64.0 * A)[2]
    for x, y in zip(a, b):
        assert y["objective"] == pytest.approx(4096.0 * x["objective"])
        assert y["gap"] == pytest.approx(4096.0 * x["gap"], abs=1e-6)


def test_a_warm_start_shows_in_the_first_row():
    B, A, _ = design(2)
    w, _, cold = traced(B, A)
    _, info, warm = traced(B, A, warm_start=w)
    assert set(warm[0]["added"]) == set(np.flatnonzero(w > 1e-9))
    assert len(warm) < len(cold) and info["converged"]


def test_the_cap_on_pivots_is_named():
    B, A, _ = design(3, J=20)
    w, info, rows = traced(B, A, max_iter=2)
    assert not info["converged"] and rows[-1]["event"] == "cap_reached"
    assert len(rows) == info["pivots"] + 2 == 4
    assert replay(rows)[0] == set(np.flatnonzero(w > 0))


def test_caps_are_in_the_rows():
    B, A, _ = design(4)
    w, info, rows = traced(B, A, upper=0.2)
    assert info["converged"]
    free, capped = replay(rows)
    assert capped == set(np.flatnonzero(w >= 0.2 - 1e-9)) and capped
    assert rows[-1]["gap"] <= 1e-8 * rows[-1]["objective"]


# --- the log ---------------------------------------------------------------
def test_silent_by_default(capfd, caplog):
    B, A, _ = design(5)
    with caplog.at_level(logging.DEBUG):
        solve_simplex_qp(B, A)
    out = capfd.readouterr()
    assert out.out == out.err == "" and not caplog.records


def test_verbose_logs_every_row(caplog):
    B, A, _ = design(5)
    rows = traced(B, A)[2]
    with caplog.at_level(logging.INFO, logger=mod.__name__):
        solve_simplex_qp(B, A, verbose=True)
    assert len(caplog.records) == len(rows)
    assert all(r.levelno == logging.INFO and r.name == mod.__name__ for r in caplog.records)


def test_verbose_reaches_stderr_with_no_logging_set_up_and_only_while_on():
    code = (
        "import numpy as np\n"
        "from mlsynth.utils.solvers.active_set import solve_simplex_qp as s\n"
        "r = np.random.default_rng(0); B = r.normal(size=(8, 5)); A = r.normal(size=8)\n"
        "s(B, A, verbose=True); import sys; print('END', file=sys.stderr)\n"
        "s(B, A)\n"
        "from mlsynth.utils.solvers.active_set import logger\n"
        "assert not logger.handlers and logger.level == 0\n")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code],
                         capture_output=True, text=True, check=True)
    before, after = out.stderr.split("END")
    assert "start" in before and "stop" in before
    assert out.stdout == "" and after.strip() == ""


# --- edge and failure ------------------------------------------------------
def test_one_donor_has_a_start_and_a_stop():
    B, A, _ = design(6, J=1)
    w, info, rows = traced(B, A)
    assert [r["event"] for r in rows] == ["start", "stop"]
    assert rows[-1]["free"] == 1 and rows[-1]["gap"] == 0.0


@pytest.mark.parametrize("kw", [{"verbose": 1}, {"verbose": None}, {"trace": []}])
def test_bad_logging_arguments_raise(kw):
    B, A, _ = design(0)
    with pytest.raises(MlsynthConfigError):
        solve_simplex_qp(B, A, **kw)


# --- properties ------------------------------------------------------------
@settings(max_examples=150, deadline=None)
@given(st.integers(0, 10**6), st.integers(1, 14), st.integers(1, 25),
       st.booleans(), st.sampled_from([None, 0.15, 0.4]), st.booleans())
def test_the_log_replays_and_changes_nothing(seed, m, J, priced, cap, copy):
    B, A, rng = design(seed, m, J)
    if copy:
        B = np.column_stack([B, B[:, 0]])
    J = B.shape[1]
    kw = {}
    if priced:
        kw["linear"] = rng.uniform(0.0, 1.0, J)
    if cap is not None and cap * J >= 1.0:
        kw["upper"] = cap
    w0, info0 = solve_simplex_qp(B, A, return_info=True, **kw)
    w, info, rows = traced(B, A, **kw)
    np.testing.assert_array_equal(w0, w)
    assert info0 == info
    assert len(rows) == info["pivots"] + 2
    free, capped = replay(rows)
    assert free | capped == set(np.flatnonzero(w > 0))
    assert rows[-1]["objective"] == pytest.approx(objective(B, A, w, kw.get("linear")),
                                                  rel=1e-6, abs=1e-9)
    best = rows[-1]["objective"]
    for row in rows:                          # the gap bounds the distance to the best
        assert row["gap"] >= 0.0
        assert row["objective"] - row["gap"] <= best + 1e-9 * (1.0 + abs(best))


# --- the compiled loop -----------------------------------------------------
def compiled(B, A, **kw):
    rows = []
    w, info = fastqp.solve(B, A, return_info=True, trace=rows.append, **kw)
    return w, info, rows


def forbid_the_library(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the call left the compiled loop")
    monkeypatch.setattr(fastqp, "_library", refuse)


def same_rows(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for name in TRACE_COLUMNS:
            if name in ("objective", "gap", "moved"):
                scale = 1.0 + abs(a[0]["objective"]) + a[0]["gap"]
                assert x[name] == pytest.approx(y[name], rel=1e-9, abs=1e-12 * scale)
            elif name != "seconds":
                assert x[name] == y[name]


@settings(max_examples=150, deadline=None)
@given(st.integers(0, 10**6), st.integers(2, 14), st.integers(1, 25),
       st.sampled_from([None, 0.15, 0.4]), st.booleans(), st.booleans(),
       st.sampled_from([None, 1, 3]))
def test_the_compiled_log_is_the_librarys(seed, m, J, cap, copy, fortran, max_iter):
    B, A, _ = design(seed, m, J)
    if copy:
        B = np.column_stack([B, B[:, 0]])
    kw = {"max_iter": max_iter}
    if cap is not None and cap * B.shape[1] >= 1.0:
        kw["upper"] = cap
    B = np.asfortranarray(B) if fortran else np.ascontiguousarray(B)
    w, info, rows = traced(B, A, **kw)
    w1, info1, rows1 = compiled(B, A, **kw)
    np.testing.assert_array_equal(w, w1)
    assert info == info1
    same_rows(rows, rows1)
    seconds = [r["seconds"] for r in rows1]
    assert seconds == sorted(seconds) and seconds[0] >= 0.0


@pytest.mark.parametrize("kw", [{}, {"max_iter": 3}, {"upper": 0.2}])
def test_logging_stays_in_the_compiled_loop(monkeypatch, caplog, kw):
    B, A, _ = design(5)
    want = traced(B, A, **kw)[2]
    forbid_the_library(monkeypatch)
    with caplog.at_level(logging.INFO, logger=mod.__name__):
        _, _, rows = compiled(B, A, verbose=True, **kw)
    same_rows(want, rows)
    assert len(caplog.records) == len(rows)


def test_compiled_lines_arrive_while_it_runs(monkeypatch):
    """Each line is written during the solve; the last names the ending, after it."""
    B, A, _ = design(5)
    done, live = [], []
    real = fastqp._core
    monkeypatch.setattr(fastqp, "_core", lambda *a: (real(*a), done.append(1))[0])
    monkeypatch.setattr(mod, "_say", lambda row: live.append(not done))
    fastqp.solve(B, A, verbose=True)
    assert len(live) > 2 and all(live[:-1]) and not live[-1]


def test_a_call_the_kernel_does_not_take_is_still_logged():
    B, A, rng = design(5)
    kw = {"linear": rng.uniform(size=9)}
    same_rows(traced(B, A, **kw)[2], compiled(B, A, **kw)[2])


def test_more_pivots_than_the_first_buffer():
    B, A, _ = design(7, m=60, J=79)
    want = traced(B, A)[2]
    assert len(want) > 2 * fastqp._FIRST_ROWS
    same_rows(want, compiled(B, A)[2])


def test_compiled_is_silent_by_default(capfd, caplog):
    B, A, _ = design(5)
    with caplog.at_level(logging.DEBUG):
        fastqp.solve(B, A)
    out = capfd.readouterr()
    assert out.out == out.err == "" and not caplog.records


@pytest.mark.parametrize("kw", [{"verbose": 1}, {"trace": []}])
def test_compiled_refuses_bad_logging_arguments(kw):
    B, A, _ = design(0)
    with pytest.raises(MlsynthConfigError):
        fastqp.solve(B, A, **kw)
