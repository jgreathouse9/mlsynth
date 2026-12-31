"""FSCM's log: donor counts, the fits inside each, the pivots inside each fit.

FSCM solves problems inside problems. With predictors it first searches for the
predictor weights V, one donor-weight fit per V tried. The outer problem is the donor count, scored by
forecast error; each count needs one least-squares fit per candidate donor and
one per forecast origin; each fit takes several active-set pivots. The log keeps
that shape as four tables linked by ``size`` and ``fit``, at one of two levels:

* ``"coarse"``: one row per donor count, and one per V the search could take;
* ``"full"``: those, the V tried only for a slope, one row per fit, and one row
  per pivot.

``verbose`` writes the rows as lines while the fit runs and ``keep_log`` puts them
on the result; each takes its own level. A full log of a pool of N donors holds
up to N(N+1)/2 scan fits and N forecast fits per origin, each with its pivots.

Lines go through this module's logger: the coarse rows at INFO, the others at DEBUG.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import MlsynthConfigError
from ..bilevel import BilevelProblem, BilevelSolution, solve_bilevel
from ..solvers.active_set import TRACE_COLUMNS

logger = logging.getLogger(__name__)

LEVELS = ("coarse", "full")

#: One row per donor count tried. ``event`` is ``scored``, or ``saturated`` for a
#: last scan in which no donor improved the pre-period fit; that scan's ``donor``
#: and ``cv_rmspe`` are None. ``best_size`` and ``best_cv_rmspe`` are the lead so
#: far. ``fits`` and ``pivots`` are the scan's and the validation's together.
SIZE_COLUMNS: Tuple[str, ...] = (
    "event", "size", "donor", "train_rmspe", "cv_rmspe", "best_size",
    "best_cv_rmspe", "fits", "pivots", "seconds")

#: One row per fit. ``stage`` is ``predictor_weights`` (a V tried, whose own row
#: is in ``weightings``), ``scan`` (``donor`` is the candidate),
#: ``cv`` (``period`` is the one forecast and ``error`` its miss) or ``final``.
#: ``rmspe`` is over the pre-period, except on a ``cv`` fit with predictors: its
#: weights do not depend on the origin, so one fit serves them all, ``period`` is
#: None and ``rmspe`` is the validation score.
FIT_COLUMNS: Tuple[str, ...] = (
    "fit", "stage", "size", "donor", "period", "rmspe", "error", "pivots", "seconds")

#: One row per pivot: the fit it belongs to, then the active set's own columns
#: (:data:`mlsynth.utils.solvers.active_set.TRACE_COLUMNS`), donors by label.
PIVOT_COLUMNS: Tuple[str, ...] = ("fit",) + TRACE_COLUMNS

#: One row per V tried, in the order of the staged search. ``stage`` and ``event``
#: are those of :data:`mlsynth.utils.bilevel.log.WEIGHTING_COLUMNS`. ``predictor``
#: is a name and ``V`` maps names to weights, zeros left out. ``rmspe`` is the
#: pre-period outcome error; the first row's is the bound no V can beat,
#: ``best_rmspe`` is the lead so far and ``gap`` its distance above that bound.
WEIGHTING_COLUMNS: Tuple[str, ...] = (
    "fit", "stage", "event", "step", "predictor", "V", "eps", "rmspe",
    "best_rmspe", "gap", "pivots", "seconds")

#: Trials that only measure a slope: in the log when it is full.
_SLOPE = ("base", "probe")

_LAYERS = {"sizes": SIZE_COLUMNS, "fits": FIT_COLUMNS, "pivots": PIVOT_COLUMNS,
           "weightings": WEIGHTING_COLUMNS}


@dataclass(frozen=True)
class FSCMSolveSummary:
    """What the fit did and what its donor count is the best of.

    The count is the lowest validation score among the sizes scored, along the one
    path greedy took. It is not a claim about other donor sets of any size.

    Attributes
    ----------
    stop_reason : str
        ``saturated`` (no remaining donor improved the pre-period fit),
        ``max_donors`` (the cap), ``every_donor`` or ``no_selection``.
    sizes_scored : int
    chosen_size, cv_rmspe : the donor count and its validation score.
    runner_up_size, margin : the next best size, and how much worse it scored.
        None when only one size was scored.
    fits : int
        Least-squares fits, the bilevel solve for V counted as one.
    pivots : int or None
        Active-set pivots over those fits. None when no log was asked for.
    seconds : float
    predictor_weights_seconds : float or None
        The share spent choosing the predictor weights V; None without predictors.
    """

    stop_reason: str
    sizes_scored: int
    chosen_size: Optional[int]
    cv_rmspe: Optional[float]
    runner_up_size: Optional[int]
    margin: Optional[float]
    fits: int
    pivots: Optional[int]
    seconds: float
    predictor_weights_seconds: Optional[float] = None


@dataclass(frozen=True)
class FSCMLog:
    """The rows ``keep_log`` kept. ``fits`` and ``pivots`` are empty when coarse."""

    level: str
    sizes: Tuple[Dict[str, Any], ...]
    fits: Tuple[Dict[str, Any], ...]
    pivots: Tuple[Dict[str, Any], ...]
    fits_total: int
    pivots_total: int
    weightings: Tuple[Dict[str, Any], ...] = ()

    def frame(self, layer: str = "sizes") -> pd.DataFrame:
        """One layer (``sizes``, ``fits``, ``pivots`` or ``weightings``) as a table."""
        if layer not in _LAYERS:
            raise MlsynthConfigError(
                f"layer must be sizes, fits, pivots or weightings; got {layer!r}.")
        return pd.DataFrame(list(getattr(self, layer)), columns=list(_LAYERS[layer]))


def level_of(value: Any, field: str) -> Optional[str]:
    """``False``, ``True``, ``"coarse"`` or ``"full"`` as None or a level."""
    if value is False:
        return None
    if value is True:
        return "coarse"
    if isinstance(value, str) and value in LEVELS:
        return value
    raise MlsynthConfigError(
        f"{field} must be False, True, 'coarse' or 'full'; got {value!r}.")


class Recorder:
    """Collects the rows of one FSCM fit, and writes them as lines when asked.

    With neither switch on it counts fits and sizes and does nothing else: no
    solve is given a trace.
    """

    def __init__(self, verbose: Any, keep_log: Any, donors: Sequence[Any],
                 periods: Sequence[Any]) -> None:
        self.live, self.keep = level_of(verbose, "verbose"), level_of(keep_log, "keep_log")
        self.on = self.live is not None or self.keep is not None
        self.full = "full" in (self.live, self.keep)
        self.donors, self.periods = donors, periods
        self.sizes: List[Dict[str, Any]] = []
        self.fits: List[Dict[str, Any]] = []
        self.pivots: List[Dict[str, Any]] = []
        self.weightings: List[Dict[str, Any]] = []
        self.n_fits = self.n_pivots = 0
        self.start = time.perf_counter()
        self.best: Tuple[Optional[int], Optional[float]] = (None, None)
        self._size_from = (0, 0, self.start)
        self._fit: Dict[str, Any] = {}
        self.v_seconds: Optional[float] = None

    # -- fits -----------------------------------------------------------------
    def begin(self, stage: str, idx: Sequence[int], *, donor: Optional[int] = None,
              period: Optional[int] = None):
        """Open a fit over donors ``idx``; returns the solver's ``trace``, or None."""
        self.n_fits += 1
        if not self.on:
            return None
        labels = [self.donors[i] for i in idx]
        self._fit = dict(
            fit=self.n_fits, stage=stage, size=len(labels),
            donor=None if donor is None else self.donors[donor],
            period=None if period is None else self.periods[period],
            pivots=0, began=time.perf_counter())

        def trace(row: Dict[str, Any]) -> None:
            self._fit["pivots"] = row["pivot"]
            if self.full:
                row = {"fit": self._fit["fit"], **row}
                for name in ("added", "dropped", "capped"):
                    row[name] = tuple(labels[i] for i in row[name])
                self._out(self.pivots, row, _pivot_line)
        return trace

    def end(self, *, rmspe: Optional[float] = None, error: Optional[float] = None,
            seconds: Optional[float] = None) -> None:
        """Close the open fit with its score."""
        if not self.on:
            return
        f = self._fit
        self.n_pivots += f["pivots"]
        if self.full:
            row = {**f, "rmspe": rmspe, "error": error,
                   "seconds": time.perf_counter() - f["began"] if seconds is None else seconds}
            self._out(self.fits, {c: row[c] for c in FIT_COLUMNS}, _fit_line)

    def predictor_weights(self, prob: BilevelProblem) -> BilevelSolution:
        """Search for V, each V tried a fit of its own, and close with a line."""
        began, names, bound = time.perf_counter(), prob.predictor_names, None
        fit, everyone = None, range(len(self.donors))

        def pivot(row: Dict[str, Any]) -> None:
            nonlocal fit
            fit = fit or self.begin("predictor_weights", everyone)
            fit(row)

        def trial(row: Dict[str, Any]) -> None:
            nonlocal fit, bound
            if fit is None:                       # not traced, or a fit with no pivots
                self.begin("predictor_weights", everyone)
            fit = None
            if not self.on:
                return
            rmspe = float(np.sqrt(row["loss"]))
            bound = rmspe if bound is None else bound
            best = None if row["best_loss"] is None else float(np.sqrt(row["best_loss"]))
            row = {**row, "fit": self.n_fits, "rmspe": rmspe, "best_rmspe": best,
                   "gap": None if best is None else best - bound,
                   "predictor": None if row["predictor"] is None else names[row["predictor"]],
                   "V": None if row["V"] is None else {n: v for n, v in zip(names, row["V"]) if v},
                   "pivots": self._fit["pivots"]}
            self._out(self.weightings, {c: row[c] for c in WEIGHTING_COLUMNS},
                      _weighting_line, coarse=row["event"] not in _SLOPE)
            self.end(rmspe=rmspe, seconds=row["seconds"])

        solution = solve_bilevel(prob, trace=trial, pivot_trace=pivot if self.on else None)
        self.v_seconds = time.perf_counter() - began
        if self.live:
            logger.info("predictor weights  %s  %.3fs", solution.stage, self.v_seconds)
        return solution

    # -- donor counts -----------------------------------------------------------
    def size(self, k: int, donor: Optional[int], train: float, cv: Optional[float]) -> None:
        """Close donor count ``k``; ``donor`` and ``cv`` are None when it saturated."""
        if cv is not None and (self.best[1] is None or cv < self.best[1]):
            self.best = (k, cv)
        if not self.on:
            return
        fits, pivots, since = self._size_from
        now = time.perf_counter()
        self._size_from = (self.n_fits, self.n_pivots, now)
        self._out(self.sizes, dict(
            event="saturated" if cv is None else "scored", size=k,
            donor=None if donor is None else self.donors[donor],
            train_rmspe=train, cv_rmspe=cv, best_size=self.best[0],
            best_cv_rmspe=self.best[1], fits=self.n_fits - fits,
            pivots=self.n_pivots - pivots, seconds=now - since), _size_line, coarse=True)

    def scanning(self) -> None:
        """The donor counts start here: work before this belongs to none of them."""
        self._size_from = (self.n_fits, self.n_pivots, time.perf_counter())

    # -- the ends -----------------------------------------------------------------
    def header(self, mode: str, cap: int) -> None:
        if self.live:
            logger.info("fscm  %d donors  %s mode  up to %d donor counts",
                        len(self.donors), mode, cap)

    def finish(self, stop_reason: str, cv: Optional[np.ndarray]) -> FSCMSolveSummary:
        k = score = second = margin = None
        if cv is not None:
            order = np.argsort(cv, kind="stable")
            k, score = int(order[0]) + 1, float(cv[order[0]])
            if cv.size > 1:
                second, margin = int(order[1]) + 1, float(cv[order[1]] - cv[order[0]])
        s = FSCMSolveSummary(
            stop_reason=stop_reason, sizes_scored=0 if cv is None else int(cv.size),
            chosen_size=k, cv_rmspe=score, runner_up_size=second, margin=margin,
            fits=self.n_fits, pivots=self.n_pivots if self.on else None,
            seconds=time.perf_counter() - self.start,
            predictor_weights_seconds=self.v_seconds)
        if self.live:
            logger.info(
                "done  %s  chose %s of %d sizes  runner-up %s behind by %s  "
                "fits %d  pivots %d  %.3fs", s.stop_reason, k, s.sizes_scored, second,
                _num(margin), s.fits, s.pivots, s.seconds)
        return s

    def log(self) -> Optional[FSCMLog]:
        """What ``keep_log`` asked for."""
        if self.keep is None:
            return None
        return FSCMLog(level=self.keep, sizes=tuple(self.sizes), fits=tuple(self.fits),
                       pivots=tuple(self.pivots), weightings=tuple(self.weightings),
                       fits_total=self.n_fits,
                       pivots_total=self.n_pivots)

    def _out(self, rows, row, line, coarse=False) -> None:
        if self.keep == "full" or (coarse and self.keep):
            rows.append(row)
        if self.live == "full" or (coarse and self.live):
            line(row)


def _num(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.6g}"


def _size_line(r: Dict[str, Any]) -> None:
    logger.info(
        "size %3d  %-9s + %-20s pre-period %s  forecast %s  best %s (%s)  "
        "fits %d  pivots %d  %.3fs", r["size"], r["event"],
        "-" if r["donor"] is None else r["donor"], _num(r["train_rmspe"]),
        _num(r["cv_rmspe"]), r["best_size"], _num(r["best_cv_rmspe"]), r["fits"],
        r["pivots"], r["seconds"])


def _weighting_line(r: Dict[str, Any]) -> None:
    what = {"bound": "no V can beat this", "certified": "attains the bound"}.get(
        r["event"], r["predictor"])
    logger.log(
        logging.DEBUG if r["event"] in _SLOPE else logging.INFO,
        "weighting  %-9s %-20s rmspe %s  best %s  above bound %s  pivots %d  %.5fs",
        r["event"], what if what is not None else f"step {r['step']}", _num(r["rmspe"]),
        _num(r["best_rmspe"]), _num(r["gap"]), r["pivots"], r["seconds"])


def _fit_line(r: Dict[str, Any]) -> None:
    what = r["donor"] if r["donor"] is not None else r["period"]
    logger.debug("  fit %5d  %-17s size %3d  %-20s rmspe %s  error %s  pivots %s  %.5fs",
                 r["fit"], r["stage"], r["size"], "-" if what is None else what,
                 _num(r["rmspe"]), _num(r["error"]),
                 r["pivots"], r["seconds"])


def _pivot_line(r: Dict[str, Any]) -> None:
    logger.debug("    pivot %3d  fit %5d  %-11s free %3d  objective %.8g  gap %.2e  "
                 "added %s  dropped %s", r["pivot"], r["fit"], r["event"], r["free"],
                 r["objective"], r["gap"], list(r["added"]), list(r["dropped"]))


@contextmanager
def speaking(live: Optional[str]):
    """The level's lines show inside, on stderr when the caller has set up no
    handler, and the logger is left as it was."""
    if live is None:
        yield
        return
    want = logging.DEBUG if live == "full" else logging.INFO
    level, handler = logger.level, None
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    if not logger.isEnabledFor(want):
        logger.setLevel(want)
    try:
        yield
    finally:
        logger.setLevel(level)
        if handler is not None:
            logger.removeHandler(handler)
