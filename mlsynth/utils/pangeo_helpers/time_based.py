"""Time-based noise for PANGEO: a minimum detectable effect and a test read from held-out weeks, not coin flips.

The sign-flip test's evidence is the pairs' coins, so at a 5% level it cannot reject with five pairs or fewer and its
minimum detectable effect is infinite there (:func:`.power._flip_regime`). This module takes its evidence from time.
Every run of ``X`` consecutive periods of the held-out window, which the design did not read, is a test in which
nothing was treated. The pairs are those of ``PangeoResults.held_out_designs``: when the design returned was made again
on every week (:mod:`.refit`), its own gaps were made small on the held-out weeks too and would understate the noise, so
the design those weeks judged stands in for it. With ``g_k`` pair ``k``'s gap (treated half less control half), its
error on the run starting at ``s`` is

    e_ks = mean(g_k[s : s + X]) - mean(g_k[: s]),

the plain difference-in-differences contrast the sign-flip test uses (``effects._pair_did_contrasts``), with the
periods before the run as its pre-period. With ``w_k`` the pairs' weights, normalised to sum to one,

    v_k = w_k^2 mean_s e_ks^2,    se = sqrt(sum_k v_k),    df = floor(n_B / X) (sum_k v_k)^2 / sum_k v_k^2,

for ``n_B`` held-out periods. The runs are as long as the experiment, so correlation between neighbouring periods is in
``e_ks`` already and no model of it is fitted. The degrees of freedom are the Welch-Satterthwaite approximation for a
sum of independent variance estimates, each on ``floor(n_B / X)`` degrees of freedom: the runs that do not overlap, since
overlapping ones repeat each other's periods. They reach ``K floor(n_B / X)`` when the ``K`` pairs contribute equally and
fall to ``floor(n_B / X)`` when one carries the variance.

The minimum detectable effect is ``(t_{df, 1 - alpha/2} + t_{df, power}) se``, and the test after the experiment compares
the estimate with the same ``se`` on the same ``df``.

What it assumes. Without the treatment, the gaps during the experiment would have moved about as much as they did over
the held-out periods, and the pairs' gaps move independently given the coins. A shock that reaches one half of a pair and
not the other, larger than any in the held-out periods, breaks the first: the test then rejects too often. The sign-flip
test needs neither assumption, since such a shock was as likely to fall on either half. Nothing here detects or corrects
the shock: on a treated market it cannot be told from the effect. Measured rates are in
benchmarks/studies/supergeo/time_based.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import t as tdist

from ...exceptions import MlsynthDataError

_NAN = float("nan")


@dataclass(frozen=True)
class TimeBasedNoise:
    """A level's noise over the held-out runs (module docstring).

    Attributes
    ----------
    se : float
        Standard error of the level's estimate at the horizon. ``nan`` without a run to measure it on, 0 when no
        pair's gap moved.
    df : float
        Its degrees of freedom; ``nan`` where ``se`` is ``nan`` or 0.
    windows : int
        Runs measured, ``n_B - X + 1``; 0 when the held-out window is shorter than the horizon, or no period was held
        out.
    independent_windows : int
        Runs that do not overlap, ``floor(n_B / X)``.
    """

    se: float
    df: float
    windows: int
    independent_windows: int


@dataclass(frozen=True)
class TimeBasedMDE:
    """The time-based minimum detectable effect at one horizon. It holds if the experiment's periods are no noisier than
    the held-out ones (module docstring); ``MDEPoint.mde_absolute``, from the coins, needs no such assumption.

    Attributes
    ----------
    mde_absolute : float
        ``multiplier * se``, on the outcome's scale; ``nan`` where the noise could not be measured.
    mde_pct : float
        The same as a percentage of the size of the treated baseline.
    multiplier : float
        ``t_{df, 1 - alpha/2} + t_{df, power}``.
    se, df, windows, independent_windows
        The noise it is built from (:class:`TimeBasedNoise`).
    """

    mde_absolute: float
    mde_pct: float
    multiplier: float
    se: float
    df: float
    windows: int
    independent_windows: int


@dataclass(frozen=True)
class TimeBasedInference:
    """The time-based test of no effect at one level, under the assumption :class:`TimeBasedMDE` states.

    Attributes
    ----------
    level : str
        ``"program"`` or an arm label.
    att : float
        The pairs' weighted plain difference-in-differences contrast, ``RandomizationInference.att``.
    ci_lower, ci_upper : float
        ``att -/+ t_{df, 1 - alpha/2} se``.
    p_value : float
        Two-sided, from ``att / se`` on ``df`` degrees of freedom.
    se, df, windows, independent_windows
        The noise over held-out runs as long as the experiment (:class:`TimeBasedNoise`). ``ci_lower``, ``ci_upper``
        and ``p_value`` are ``nan`` where it could not be measured.
    """

    level: str
    att: float
    ci_lower: float
    ci_upper: float
    p_value: float
    se: float
    df: float
    windows: int
    independent_windows: int


def run_errors(gaps: np.ndarray, weights: np.ndarray, n_held_out: int, horizon: int) -> np.ndarray:
    """``e_ks`` of the module docstring: every pair's error on every run of ``horizon`` consecutive periods among the
    last ``n_held_out``, pairs by runs. No runs when the held-out window is shorter than the horizon or nothing precedes
    it. The weights are checked here and used by the callers.

    ``gaps`` is pairs by pre-periods and ``weights`` the pairs' weights, in any unit. Each gap is taken about its first
    value before anything is summed, which changes no error and keeps the level out of the rounding (CLAUDE.md
    invariant 9).

    Raises
    ------
    MlsynthDataError
        If ``gaps`` is not a finite pairs-by-periods matrix, the weights are not one finite non-negative number per
        pair with a positive sum, or ``n_held_out`` is not between 0 and the periods held.
    """
    G = np.asarray(gaps, dtype=float)
    w = np.asarray(weights, dtype=float)
    if G.ndim != 2:
        raise MlsynthDataError(f"PANGEO time-based noise: gaps must be pairs by periods, not shape {G.shape}.")
    if w.shape != (G.shape[0],) or not (np.all(np.isfinite(w)) and np.all(w >= 0.0) and w.sum() > 0.0):
        raise MlsynthDataError("PANGEO time-based noise: weights must be one finite non-negative number per pair, "
                               "with a positive sum.")
    if not np.all(np.isfinite(G)):
        raise MlsynthDataError("PANGEO time-based noise: gaps must be finite.")
    X, n_B, T0 = int(horizon), int(n_held_out), G.shape[1]
    if not 0 <= n_B <= T0:
        raise MlsynthDataError(f"PANGEO time-based noise: {n_B} held-out periods of {T0}.")
    first = T0 - n_B
    if first < 1 or not 1 <= X <= n_B:       # nothing before the held-out periods to compare with, or no full run
        return np.empty((G.shape[0], 0))
    D = G - G[:, :1]
    starts = np.arange(first, T0 - X + 1)
    before = np.cumsum(D, axis=1)[:, starts - 1] / starts
    return sliding_window_view(D[:, first:], X, axis=1).mean(axis=2) - before


def window_noise(gaps: np.ndarray, weights: np.ndarray, n_held_out: int, horizon: int) -> TimeBasedNoise:
    """The noise of a ``horizon``-period estimate, from the last ``n_held_out`` periods of the pairs' ``gaps``
    (:func:`run_errors`, which refuses malformed input). Squares are taken after dividing by the largest error."""
    errors = run_errors(gaps, weights, n_held_out, horizon)
    runs = errors.shape[1]
    if not runs:
        return TimeBasedNoise(_NAN, _NAN, 0, 0)
    w, apart = np.asarray(weights, dtype=float), int(n_held_out) // int(horizon)
    size = np.abs(errors).max()
    if size == 0.0:
        return TimeBasedNoise(0.0, _NAN, runs, apart)
    v = (w / w.sum()) ** 2 * np.mean((errors / size) ** 2, axis=1)
    total = float(v.sum())
    df = float(apart * total ** 2 / np.sum(v ** 2))
    return TimeBasedNoise(float(size * np.sqrt(total)), df, runs, apart)


def held_out_gaps(pairs: Sequence[Any]) -> Tuple[np.ndarray, int]:
    """The pairs' pre-period gaps, pairs by periods, and how many of the last periods the design did not read.

    A pair's plain difference-in-differences residual, ``SupergeoPair.ratio_resid``, has one entry per held-out period.
    On a panel too short to hold any out it covers every period, which leaves :func:`window_noise` no run.
    """
    gaps = np.vstack([np.asarray(p.treatment_mean, dtype=float) - np.asarray(p.control_mean, dtype=float)
                      for p in pairs])
    return gaps, min(gaps.shape[1], *(int(np.asarray(p.ratio_resid).size) for p in pairs))


def time_based_mde(noise: TimeBasedNoise, *, alpha: float, power_target: float, baseline: float) -> TimeBasedMDE:
    """The effect the time-based test detects with probability ``power_target`` at two-sided level ``alpha``."""
    mult = float(tdist.ppf(1.0 - alpha / 2.0, noise.df) + tdist.ppf(power_target, noise.df))
    mde = mult * noise.se
    pct = 100.0 * mde / abs(baseline) if abs(baseline) > 1e-12 else _NAN
    return TimeBasedMDE(mde, pct, mult, noise.se, noise.df, noise.windows, noise.independent_windows)


def time_based_inference(level: str, att: float, noise: TimeBasedNoise, *, alpha: float) -> TimeBasedInference:
    """The test of no effect and the interval for ``att``, against the noise of runs as long as the experiment."""
    if not noise.df > 0:                     # no run, or gaps that never moved: no scale to judge the estimate by
        lower = upper = p = _NAN
    else:
        half = float(tdist.ppf(1.0 - alpha / 2.0, noise.df)) * noise.se
        lower, upper = att - half, att + half
        p = float(2.0 * tdist.sf(abs(att) / noise.se, noise.df))
    return TimeBasedInference(level, float(att), lower, upper, p, noise.se, noise.df, noise.windows,
                              noise.independent_windows)
