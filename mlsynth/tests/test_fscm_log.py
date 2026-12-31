"""FSCM's log: donor counts, the fits inside each, the pivots inside each fit.

Two switches, each off, coarse or full: ``verbose`` writes lines while the fit
runs, ``keep_log`` puts the same rows on the result. What is pinned here: neither
moves an answer, both are off by default, the three layers add up, and the rows
replay to the weights.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mlsynth import FSCM
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.fscm_helpers import log as fscm_log
from mlsynth.utils.fscm_helpers.log import (
    FIT_COLUMNS, PIVOT_COLUMNS, SIZE_COLUMNS, WEIGHTING_COLUMNS)

NAME = fscm_log.logger.name
SETTINGS = settings(max_examples=25, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])


def panel(seed=0, J=6, T0=12, T1=4, noise=0.4, support=3):
    r = np.random.default_rng(seed)
    Y = 50 + np.cumsum(r.standard_normal((T0 + T1, J)), axis=0)
    w = np.zeros(J)
    k = min(support, J)
    w[:k] = r.dirichlet(np.ones(k))
    y = Y @ w + noise * r.standard_normal(T0 + T1)
    y[T0:] -= 3.0
    rows = [("treated", 1990 + t, y[t], int(t >= T0), 0.5) for t in range(T0 + T1)]
    x = r.standard_normal(J)
    rows += [(f"d{j}", 1990 + t, Y[t, j], 0, x[j]) for j in range(J) for t in range(T0 + T1)]
    return pd.DataFrame(rows, columns=["unit", "year", "y", "D", "x"])


def fit(df, **kw):
    return FSCM({"df": df, "outcome": "y", "treat": "D", "unitid": "unit", "time": "year",
                 "display_graphs": False, **kw}).fit()


def same(a, b):
    assert a.weights_vector.tobytes() == b.weights_vector.tobytes()
    assert a.selected_donors == b.selected_donors and a.att == b.att
    if a.selection_path is not None:
        assert a.selection_path.order == b.selection_path.order
        for f in ("train_rmspe", "test_rmspe"):
            assert getattr(a.selection_path, f).tobytes() == getattr(b.selection_path, f).tobytes()


@pytest.fixture
def lines(monkeypatch):
    """The messages FSCM's logger writes, as (level, text), in order."""
    got = []

    class H(logging.Handler):
        def emit(self, rec):
            got.append((rec.levelno, rec.getMessage()))
    h = H()
    monkeypatch.setattr(fscm_log.logger, "propagate", False)
    fscm_log.logger.addHandler(h)
    yield got
    fscm_log.logger.removeHandler(h)


# --- smoke -----------------------------------------------------------------
def test_off_by_default(lines, capfd):
    res = fit(panel())
    assert res.solve_log is None and lines == []
    assert capfd.readouterr() == ("", "")


def test_full_log_has_the_three_layers():
    log = fit(panel(), keep_log="full").solve_log
    assert log.level == "full"
    for rows, cols in ((log.sizes, SIZE_COLUMNS), (log.fits, FIT_COLUMNS), (log.pivots, PIVOT_COLUMNS)):
        assert rows and all(tuple(r) == cols for r in rows)


# --- the layers agree with the result and with each other ------------------
@SETTINGS
@given(seed=st.integers(0, 2**16), J=st.integers(1, 7), T0=st.integers(4, 14),
       noise=st.sampled_from([0.0, 0.3, 2.0]), cap=st.sampled_from([None, 1, 3]),
       predictors=st.booleans(), select=st.booleans())
# Several donor counts whose lead does not move with the last one, every run.
@example(seed=0, J=6, T0=12, noise=2.0, cap=None, predictors=False, select=True)
@example(seed=1, J=6, T0=12, noise=2.0, cap=None, predictors=False, select=True)
@example(seed=0, J=6, T0=12, noise=2.0, cap=None, predictors=True, select=True)
def test_property_the_log_adds_up_and_moves_nothing(seed, J, T0, noise, cap, predictors, select):
    df = panel(seed, J=J, T0=T0, noise=noise)
    kw = dict(max_donors=cap, forward_selection=select)
    if predictors:
        kw["match_periods"] = [1990, 1990 + T0 - 1]
    plain, res = fit(df, **kw), fit(df, keep_log="full", **kw)
    same(plain, res)
    log, path, s = res.solve_log, res.selection_path, res.solve_summary
    if select:
        scored = [r for r in log.sizes if r["event"] == "scored"]
        assert [r["size"] for r in scored] == list(path.sizes)
        assert [r["donor"] for r in scored] == path.order
        assert [r["train_rmspe"] for r in scored] == list(path.train_rmspe)
        assert [r["cv_rmspe"] for r in scored] == list(path.test_rmspe)
        assert scored[-1]["best_size"] == path.optimal_size == s.chosen_size
        for r in scored:
            head = path.test_rmspe[:r["size"]]
            assert (r["best_size"], r["best_cv_rmspe"]) == (int(np.argmin(head)) + 1, head.min())
        assert (log.sizes[-1]["event"] == "saturated") == (path.saturated_at is not None)
    else:
        assert log.sizes == () and s.chosen_size is None
    assert s.pivots == log.pivots_total and s.fits == log.fits_total == plain.solve_summary.fits
    clock = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
    coarse = fit(df, keep_log=True, **kw)
    same(plain, coarse)
    assert coarse.solve_log.level == "coarse"
    assert coarse.solve_log.fits == coarse.solve_log.pivots == ()
    assert clock(coarse.solve_log.weightings) == clock(
        [r for r in log.weightings if r["event"] not in ("base", "probe")])
    assert clock(coarse.solve_log.sizes) == clock(log.sizes)
    assert [f["fit"] for f in log.fits] == list(range(1, len(log.fits) + 1))
    assert len(log.fits) == s.fits
    for r in log.sizes:                      # a size's work is the sum over its own fits
        mine = [f for f in log.fits if f["size"] == r["size"] and f["stage"] in ("scan", "cv")]
        assert (r["fits"], r["pivots"]) == (len(mine), sum(f["pivots"] for f in mine))
    for f in log.fits:
        rows = [p for p in log.pivots if p["fit"] == f["fit"]]
        assert rows[0]["event"] == "start" and rows[-1]["pivot"] == f["pivots"]
    # the predictor-weight search: a row for each of its fits, linked by number
    mine = [f for f in log.fits if f["stage"] == "predictor_weights"]
    assert bool(mine) == predictors and log.fits[:len(mine)] == tuple(mine)
    link = lambda rows: [(r["fit"], r["rmspe"], r["pivots"], r["seconds"]) for r in rows]
    assert link(mine) == link(log.weightings)
    if predictors:
        used = {n: v for n, v in res.metadata["V_weights"].items() if v}
        assert any(r["V"] == used for r in log.weightings)
        assert log.weightings[-1]["gap"] >= -1e-9


@pytest.mark.parametrize("kw", [{}, {"match_periods": [1990, 1996]}, {"forward_selection": False}])
def test_the_final_fits_pivots_replay_to_the_donors_it_weights(kw):
    res = fit(panel(3), keep_log="full", **kw)
    last = res.solve_log.fits[-1]
    assert last["stage"] == "final"
    on = set()
    for p in res.solve_log.pivots:
        if p["fit"] == last["fit"]:
            on = (on | set(p["added"])) - set(p["dropped"])
    assert on == {d for d, w in zip(res.selected_donors, res.weights_vector) if w > 0}


def test_the_scan_rows_name_every_candidate_and_the_winner_is_the_lowest():
    res = fit(panel(1), keep_log="full")
    donors, taken = {f"d{j}" for j in range(6)}, set()
    for r in res.solve_log.sizes:
        tried = {f["donor"]: f["rmspe"] for f in res.solve_log.fits
                 if f["stage"] == "scan" and f["size"] == r["size"]}
        assert set(tried) == donors - taken
        assert min(tried.values()) == r["train_rmspe"]
        if r["event"] == "scored":
            assert tried[r["donor"]] == r["train_rmspe"]
            taken.add(r["donor"])


def test_the_forecast_rows_rebuild_the_validation_score():
    res = fit(panel(2), keep_log="full")
    for r in res.solve_log.sizes:
        cv = [f for f in res.solve_log.fits if f["stage"] == "cv" and f["size"] == r["size"]]
        if r["event"] == "scored":
            assert [f["period"] for f in cv] == list(range(1996, 2002))
            assert np.sqrt(np.mean([f["error"] ** 2 for f in cv])) == pytest.approx(r["cv_rmspe"], rel=1e-14)


# --- the summary, there whether or not a log is kept -----------------------
def test_the_summary_says_why_it_stopped_and_how_close_it_was():
    capped = fit(panel(), max_donors=2).solve_summary
    assert (capped.stop_reason, capped.sizes_scored, capped.pivots) == ("max_donors", 2, None)
    full = fit(panel(4, J=3, noise=3.0, support=3))
    s = full.solve_summary
    order = np.argsort(full.selection_path.test_rmspe, kind="stable")
    assert s.runner_up_size == order[1] + 1
    assert s.margin == np.sort(full.selection_path.test_rmspe)[1] - s.cv_rmspe >= 0
    exact = fit(panel(5, noise=0.0, support=2)).solve_summary
    assert exact.stop_reason == "saturated"
    one = fit(panel(6, J=1)).solve_summary
    assert (one.stop_reason, one.runner_up_size, one.margin) == ("every_donor", None, None)
    assert fit(panel(), forward_selection=False).solve_summary.stop_reason == "no_selection"


def test_the_predictor_weights_step_is_timed_and_seen_at_either_level(lines):
    for level in ("coarse", "full"):
        lines.clear()
        s = fit(panel(), verbose=level, match_periods=[1990, 1996]).solve_summary
        words = [t.split()[0] for lv, t in lines if lv == logging.INFO]
        assert words[0] == "fscm" and words[words.index("size") - 1] == "predictor"
        # the bound, two corners, the descent's start and its moves; its probes only when full
        n = words.index("predictor") - 1
        assert set(words[1:n + 1]) == {"weighting"} and n >= 4
        probes = [t for lv, t in lines if lv == logging.DEBUG and t.split()[0] == "weighting"]
        assert bool(probes) == (level == "full")
        assert 0 < s.predictor_weights_seconds < s.seconds
    assert fit(panel(), match_periods=[1990]).solve_summary.predictor_weights_seconds > 0
    assert fit(panel()).solve_summary.predictor_weights_seconds is None


def test_the_weightings_name_their_predictors_and_score_in_rmspe():
    res = fit(panel(), keep_log="full", match_periods=[1990, 1996])
    rows = res.solve_log.weightings
    names = list(res.metadata["V_weights"])
    assert (rows[0]["event"], rows[0]["V"], rows[0]["best_rmspe"]) == ("bound", None, None)
    assert rows[0]["predictor"] in names
    corners = [r for r in rows if r["event"] == "corner"]
    assert [r["predictor"] for r in corners] == names == ["y[1990]", "y[1996]"]
    assert [r["V"] for r in corners] == [{n: 1.0} for n in names]
    sol = min(r["best_rmspe"] for r in rows[1:])
    assert rows[-1]["best_rmspe"] == sol and rows[-1]["gap"] == sol - rows[0]["rmspe"]
    assert corners[0]["rmspe"] == corners[0]["best_rmspe"]


# --- live ------------------------------------------------------------------
@pytest.mark.parametrize("level", [True, "coarse"])
def test_coarse_writes_one_line_per_size(lines, level):
    res = fit(panel(), verbose=level)
    assert res.solve_log is None                       # watching is not keeping
    n = res.solve_summary.sizes_scored + (res.solve_summary.stop_reason == "saturated")
    assert [t.split()[0] for _, t in lines] == ["fscm"] + ["size"] * n + ["done"]
    assert {lv for lv, _ in lines} == {logging.INFO}


def test_watching_and_keeping_take_their_own_levels(lines, monkeypatch):
    # A caller already listening at DEBUG: the level asked for decides, not theirs.
    monkeypatch.setattr(fscm_log.logger, "level", logging.DEBUG)
    log = fit(panel(), verbose="coarse", keep_log="full").solve_log
    assert log.fits and log.pivots and not {t.split()[0] for _, t in lines} & {"fit", "pivot"}
    lines.clear()
    log = fit(panel(), verbose="full", keep_log="coarse").solve_log
    assert log.fits == log.pivots == () and {"fit", "pivot"} <= {t.split()[0] for _, t in lines}


def test_full_writes_the_fits_and_pivots_under_each_size(lines):
    res = fit(panel(), verbose="full", keep_log="full")
    log = res.solve_log
    count = lambda word: sum(t.split()[0] == word for _, t in lines)
    assert count("size") == len(log.sizes)
    assert count("fit") == len(log.fits)
    assert count("pivot") == len(log.pivots)
    assert {lv for lv, t in lines if t.split()[0] in ("fit", "pivot")} == {logging.DEBUG}


def test_the_lines_come_while_it_runs(lines, monkeypatch):
    from mlsynth.utils.fscm_helpers import estimation
    seen, real = [], estimation.scan_candidates
    monkeypatch.setattr(estimation, "scan_candidates",
                        lambda *a, **k: seen.append(len(lines)) or real(*a, **k))
    fit(panel(), verbose=True)
    assert seen == list(range(1, len(seen) + 1))


def test_no_handler_of_the_callers_means_stderr_and_none_is_left(monkeypatch, capfd):
    monkeypatch.setattr(fscm_log.logger, "propagate", False)
    assert not fscm_log.logger.handlers
    fit(panel(), verbose=True)
    out, err = capfd.readouterr()
    assert out == "" and err.count("size") >= 1
    assert fscm_log.logger.handlers == [] and fscm_log.logger.level == logging.NOTSET


def test_a_fit_that_raises_leaves_the_logger_as_it_was(monkeypatch):
    from mlsynth.utils.fscm_helpers import estimation
    monkeypatch.setattr(fscm_log.logger, "propagate", False)
    monkeypatch.setattr(estimation, "scan_candidates", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        fit(panel(), verbose=True)
    assert fscm_log.logger.handlers == [] and fscm_log.logger.level == logging.NOTSET


# --- storing ---------------------------------------------------------------
def test_each_layer_comes_out_as_a_table(tmp_path):
    log = fit(panel(), keep_log="full", match_periods=[1990, 1996]).solve_log
    for layer, cols in (("sizes", SIZE_COLUMNS), ("fits", FIT_COLUMNS), ("pivots", PIVOT_COLUMNS),
                        ("weightings", WEIGHTING_COLUMNS)):
        frame = log.frame(layer)
        assert tuple(frame.columns) == cols and len(frame) == len(getattr(log, layer))
        frame.to_json(tmp_path / f"{layer}.json", orient="records")
    assert tuple(fit(panel(), keep_log=True).solve_log.frame("fits").columns) == FIT_COLUMNS


# --- failure ---------------------------------------------------------------
@pytest.mark.parametrize("field", ["verbose", "keep_log"])
@pytest.mark.parametrize("bad", ["loud", 2, None, "FULL"])
def test_an_unknown_level_is_refused(field, bad):
    with pytest.raises(MlsynthConfigError):
        fit(panel(), **{field: bad})


def test_an_unknown_layer_is_refused():
    with pytest.raises(MlsynthConfigError, match="sizes, fits, pivots or weightings"):
        fit(panel(), keep_log=True).solve_log.frame("nodes")
