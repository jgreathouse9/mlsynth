"""The log of the staged search for the predictor weights V.

The search tries one V after another; each trial is a donor-weight fit, scored by
the outcome fit it leaves. The log is one row per trial, in order, and the pivots
of the trial's fit come just before its row.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError

#: One row per V tried. ``stage`` and ``event`` are
#:
#: * ``unconstrained``: ``bound``, the outcome fit no V can beat, or
#:   ``certified`` when some V attains it and the search ends there;
#: * ``corner``: ``corner``, all weight on ``predictor``;
#: * ``tykhonov``: ``start``, then for each ``step`` its ``base``, one ``probe``
#:   per predictor (V with that entry raised, for the slope), and the move,
#:   ``accepted`` or ``rejected``.
#:
#: ``predictor`` is an index, and on the ``unconstrained`` row the predictor that
#: fit matches best. ``eps`` is the weight on the outcomes in the donor-weight fit.
#: ``loss`` is the mean squared outcome error; ``best_loss`` is the lowest among
#: the V the search could return (not a base, a probe or a rejected move), and
#: ``gap`` its distance above the bound. Both are None until there is one.
WEIGHTING_COLUMNS: Tuple[str, ...] = (
    "trial", "stage", "event", "step", "predictor", "V", "eps", "loss",
    "best_loss", "gap", "seconds")

#: Events whose V the search could return.
_HELD = ("certified", "corner", "start", "accepted")

Trace = Optional[Callable[[Dict[str, Any]], None]]


class TrialLog:
    """Turns the search's trials into rows for ``trace``; ``pivots`` goes to each fit."""

    def __init__(self, trace: Trace = None, pivot_trace: Trace = None) -> None:
        for name, f in (("trace", trace), ("pivot_trace", pivot_trace)):
            if f is not None and not callable(f):
                raise MlsynthConfigError(f"{name} must be callable or None; got {f!r}.")
        self._trace, self.pivots = trace, pivot_trace
        self._n = 0
        self._best = self._bound = None
        self._since = time.perf_counter()

    def trial(self, stage: str, event: str, loss: float, *, V: Optional[np.ndarray] = None,
              eps: Optional[float] = None, predictor: Optional[int] = None,
              step: Optional[int] = None) -> None:
        """One V was tried and its fit left ``loss``."""
        if self._trace is None:
            return
        loss = float(loss)
        if stage == "unconstrained":
            self._bound = loss
        if event in _HELD and (self._best is None or loss < self._best):
            self._best = loss
        self._n += 1
        now = time.perf_counter()
        seconds, self._since = now - self._since, now
        self._trace(dict(
            trial=self._n, stage=stage, event=event, step=step, predictor=predictor,
            V=None if V is None else tuple(float(v) for v in V), eps=eps, loss=loss,
            best_loss=self._best,
            gap=None if self._best is None else self._best - self._bound,
            seconds=seconds))
