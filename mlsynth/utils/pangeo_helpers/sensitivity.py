"""How large PANGEO's estimate is beside the largest gap that opened between the two sides when nothing was treated.

A reader who doubts parallel trends asks how badly they would have to fail for the result to go away. The held-out weeks
give a scale for the answer. Every run of ``X`` consecutive held-out periods, ``X`` the experiment's length, is a test in
which nothing was treated, and the assignment those weeks judged gives it a contrast: with ``w_k`` the pairs' weights,
normalised to sum to one, and ``e_ks`` pair ``k``'s error on the run starting at ``s`` (:mod:`.time_based`),

    E_s = sum_k w_k e_ks,        largest gap = max_s |E_s|.

``E_s`` is how far the treated markets moved away from the control ones over ``X`` periods for no reason. The report is
the estimate over the largest of them, ``|att| / max_s |E_s|``, and :meth:`DriftSensitivity.bounds`, the range the effect
lies in if the drift during the experiment was at most a stated multiple of the largest one seen. The two agree: no
effect is inside the range exactly when the multiple allowed is at least the one reported.

This is the reasoning of Rambachan and Roth (2023, "A More Credible Approach to Parallel Trends", Review of Economic
Studies 90(5), section 2.4.1, p. 2563), who allow the two sides to drift apart after the treatment by at most a multiple
of the most they did before it, and advise reporting the multiple at which the conclusion changes (section 6.1.3,
p. 2583). Two things differ. Their multiple is on the change from one period to the next, this one on the average gap
over a run as long as the experiment, so the two are not on one scale. And their interval adds sampling error to the
drift, where ``E_s`` already holds both.

It is a description and not a test. The largest of a few runs is itself a matter of luck, and an estimate with no effect
behind it is often larger. Measured rates are in ``benchmarks/studies/supergeo/sensitivity.py``. The test is the
sign-flip test, whose level rests on the coins and not on parallel trends.

The runs are those of the pairs in ``PangeoResults.held_out_designs`` under that design's own assignment. The design
returned read the held-out weeks when it was made (:mod:`.refit`), and its gaps there would be too small.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ...exceptions import MlsynthDataError
from .time_based import run_errors

_NAN = float("nan")


@dataclass(frozen=True)
class DriftSensitivity:
    """An estimate beside the largest gap seen over an untouched run as long as the experiment (module docstring).

    Attributes
    ----------
    level : str
        ``"program"`` or an arm label.
    att : float
        The pairs' weighted plain difference-in-differences contrast, ``RandomizationInference.att``.
    largest_gap : float
        The largest contrast, in absolute size, that the judged design's assignment gives on a held-out run of the
        experiment's length, on the outcome's scale. ``nan`` without a run.
    times_largest_gap : float
        ``|att| / largest_gap``. Infinite for an estimate against sides that never moved apart, ``nan`` without a run.
    windows : int
        Runs looked at. 0 when the held-out window is shorter than the experiment, or no period was held out.
    independent_windows : int
        Runs that do not overlap.
    """

    level: str
    att: float
    largest_gap: float
    times_largest_gap: float
    windows: int
    independent_windows: int

    def bounds(self, times: float = 1.0) -> Tuple[float, float]:
        """The range the effect lies in if the sides drifted apart during the experiment by at most ``times`` the largest
        gap seen before it: ``att -/+ times * largest_gap``. ``nan`` without a run.

        Raises
        ------
        MlsynthDataError
            If ``times`` is negative or not finite.
        """
        if not (math.isfinite(times) and times >= 0):
            raise MlsynthDataError(f"PANGEO sensitivity: times must be a finite number of at least 0, not {times}.")
        return self.att - times * self.largest_gap, self.att + times * self.largest_gap


def drift_sensitivity(level: str, att: float, gaps: np.ndarray, weights: np.ndarray, n_held_out: int,
                      horizon: int) -> DriftSensitivity:
    """The report for one level, from the pairs' ``gaps`` over the pre-period (:func:`.time_based.held_out_gaps`), their
    ``weights`` and the length of the experiment.

    Raises
    ------
    MlsynthDataError
        If the gaps or weights are malformed (:func:`.time_based.run_errors`).
    """
    errors = run_errors(gaps, weights, n_held_out, horizon)
    att, runs = float(att), errors.shape[1]
    if not runs:
        return DriftSensitivity(level, att, _NAN, _NAN, 0, 0)
    w = np.asarray(weights, dtype=float)
    largest = float(np.abs((w / w.sum()) @ errors).max())
    times = abs(att) / largest if largest > 0.0 else (math.inf if att != 0.0 else _NAN)
    return DriftSensitivity(level, att, largest, times, runs, int(n_held_out) // int(horizon))
