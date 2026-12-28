"""Trimmed Match power by simulation (PANGEO_ROADMAP.md, phase 5, "Estimators by simulation").

Trimmed Match (Chen and Au 2022, Annals of Applied Statistics 16(1), 1-20) estimates the incremental return on ad
spend (iROAS) as the root of the trimmed mean of the pairs' residuals, eq. (5.2), and its variance has no closed form.
This module measures its error on a frozen PANGEO design by simulation, on the residuals the closed form of
:mod:`.power` reads for the ratio: each pair's plain difference-in-differences residuals on the held-out window B,
``gap[B] - mean(gap[E])`` (``SupergeoPair.ratio_resid``), periods the design did not see.

What is simulated. At a horizon of X periods, every run of X consecutive held-out periods is one window j, and pair
k's contrast with no effect there is its residuals' mean over the window, d_kj. A budget B spent over the X periods on
the treated markets in proportion to their weight gives pair k the spend contrast B s_k / (X Omega_T), with
s_k = sum omega^2 / sum omega over its treated half (1 without weights) and Omega_T the program's treated weight
(``power._spend_share``). A common return theta then gives Trimmed Match the pairs

    Y_k = w_k (theta B s_k / (X Omega_T) + A_k d_kj),    X_k = w_k B s_k / (X Omega_T),

with w_k the pair's share of the level's weight, as in the effects, and A_k = +-1 its coin, which decides which half
is treated and so the sign of its contrast with no effect. The spend contrast is the frozen design's, the one the
closed form's ``spend_per_budget`` is built from. Trimmed Match is equivariant in both arguments: the residuals
Y_k - t X_k of eq. (5.2) are the same for the responses shifted by theta X_k at t + theta, and for the spend scaled by
c at t / c, so the estimate shifts by theta and scales by 1 / c. Its error is therefore

    TM(w A d_j, x) * X / (B g),    x_k = w_k s_k / sum_i w_i s_i,    g = sum_k w_k s_k / Omega_T,

which needs neither the return nor the budget: the simulation fits Trimmed Match to the responses w_k A_k d_kj against
the spend x, normalised to sum to one, and the estimate is the error on the scale of ``MDEPoint.ratio_se``. With no
trimming it is sum_k w_k A_k d_kj, the ratio's error, whose mean square over the coins is sum_k w_k^2 d_kj^2
(``TrimmedMatchPower.ratio_rmse``).

The draws. Every window takes the same coin patterns: each of the 2^K once when there are no more than ``draws`` of
them, so the root mean square is exact over the coins, else ``draws`` patterns of independent fair coins from
``numpy.random.default_rng(seed)``. The root mean square pools every window and draw; the median and the largest of
the windows' root mean squares are kept beside it.

The test. After the experiment the analysis reports Trimmed Match's interval at level 1 - alpha, eq. (5.7), and an
effect counts as detected when the interval excludes zero. The fits run at that level, and the same equivariance moves
each draw's interval [lo, hi] by theta, so with a common effect tau on the scale above the draw rejects when
lo > -tau or hi < -tau. The minimum detectable effect is the infimum of the tau >= 0 at which at least
``power_target`` of the windows and draws reject (:func:`_least_effect`), infinite when no tau does, and the minimum
detectable return is that effect over B g / X. With few pairs of unequal spend the interval can be the whole line,
the studentized trimmed mean staying below the critical value however far the return is, and a draw whose interval
is the whole line rejects at no effect. The share of draws whose interval excludes zero with no effect is the test's
rejection rate under the null, reported beside it: the trim chosen from the data and a normal critical value at few
pairs move it away from alpha (PANGEO_ROADMAP.md, phase 5, "Trimmed Match's test").

Units. Under the reference's rule an interval's ends are clipped to +-10^10 and an interval wider than 10^6 standard
errors becomes the estimate +- 3c standard errors (google/trimmed_match, ``core/math_util.h`` and
``core/estimator.cc``), constants in the units of the fit. The analysis fits in units of the return. Whenever the
estimate's magnitude plus 10^6 standard errors is below 10^10, an interval reaches the clip there only when it is
unbounded or wider than 10^6 standard errors, and is then replaced. The responses above carry the response's units,
in which a clipped interval can be kept (an unbounded one is, from a standard error of 2 x 10^4), so the fits take
them times 2^-e, with every |w_k d_kj| 2^-e at most b = 2 min x / (sqrt(K) (1 + max x / min x)). Each estimate then
lies between the least and the largest Y_k / x_k, so its magnitude is at most b / min x < 1, and each residual at it
is at most b (1 + max x / min x). The reference's standard error, the root of a winsorized sum of K squared residuals
over the untrimmed pairs' spend (at least 2 min x), is then at most one, the condition holds, and the clip acts as it
does in units of the return. The estimates and ends are multiplied back by 2^e. Powers of two scale exactly, so under
the paper's rule, which has no constant in the fit's units, the results are the same.

Cost. Where every pair has the same spend contrast (without weights, pairs with the same number of markets), the
draws of every window are fitted together by :func:`.trimmed_match.fit_trimmed_match_batch`, whose rows are the
per-draw fit exactly. Otherwise each draw is one :func:`.trimmed_match.fit_trimmed_match`, and a level costs windows
times draws fits per horizon. A design with one arm simulates its program once. The estimate, so the root mean square
error, does not depend on the fits' level: section 6 chooses the trim by the 50% interval, and the root involves no
threshold.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import Any, List, Mapping, Optional, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ...exceptions import MlsynthConfigError, MlsynthDataError
from .power import (
    PangeoPower,
    PowerCurve,
    TrimmedMatchPower,
    _pair_weight,
    _spend_share,
    _trimmed_with_budget,
    warn_if_in_sample,
)
from .trimmed_match import fit_trimmed_match, fit_trimmed_match_batch

#: Most responses (rows times pairs) one batched fit is given at once, which bounds its memory.
_BATCH_ELEMENTS = 1 << 22

_NAN = float("nan")


def _check_settings(draws, seed, trim_rate, max_trim_rate, rule) -> None:
    """The simulation's settings, refused before any fit: the fits would accept some of them and misread them."""
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise MlsynthConfigError(f"PANGEO power: draws must be a positive integer, not {draws!r}.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise MlsynthConfigError(f"PANGEO power: seed must be a non-negative integer, not {seed!r}.")
    if rule not in ("paper", "reference"):
        raise MlsynthConfigError(f"PANGEO power: rule must be 'paper' or 'reference', not {rule!r}.")
    for name, rate in (("max_trim_rate", max_trim_rate), ("trim_rate", trim_rate)):
        if rate is None and name == "trim_rate":
            continue
        if isinstance(rate, bool) or not isinstance(rate, (int, float, np.integer, np.floating)) \
                or not 0.0 <= rate < 0.5:
            raise MlsynthConfigError(f"PANGEO power: {name} must be a number in [0, 0.5), not {rate!r}.")
    if trim_rate is not None and trim_rate > max_trim_rate:
        raise MlsynthConfigError(f"trim_rate {trim_rate} exceeds max_trim_rate {max_trim_rate}.")


def _residuals(pairs: Sequence[Any]) -> Optional[np.ndarray]:
    """The pairs' held-out plain difference-in-differences residuals, one row each; a pair without them (no blank
    window) takes its centred full pre-period gap, as the closed form does. ``None`` when the rows' lengths differ,
    since their windows then share no calendar."""
    rows = []
    for p in pairs:
        r = np.asarray(p.ratio_resid, dtype=float)
        if r.size < 2:
            gap = np.asarray(p.treatment_mean, dtype=float) - np.asarray(p.control_mean, dtype=float)
            r = gap - gap.mean()
        rows.append(r)
    if len({r.size for r in rows}) != 1:
        return None
    return np.vstack(rows)


def _patterns(K: int, draws: int, seed: int):
    """The coin patterns, one row each, and whether they are all 2^K of them."""
    if 2 ** K <= draws:
        return np.array(list(itertools.product((-1.0, 1.0), repeat=K))), True
    return np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(draws, K)), False


def _scale_exponent(contrib: np.ndarray, x: np.ndarray) -> int:
    """The e for which the fits take the responses times 2^-e (module docstring, "Units"): with M the largest
    |w_k d_kj| and b = 2 min x / (sqrt(K) (1 + max x / min x)), the difference of their binary exponents plus one, so
    that M 2^-e <= b < 4 M 2^-e; 0 when every residual is zero."""
    big = float(np.max(np.abs(contrib)))
    if big == 0.0:
        return 0
    least, most = float(np.min(x)), float(np.max(x))
    b = 2.0 * least / (math.sqrt(x.size) * (1.0 + most / least))
    return math.frexp(big)[1] - math.frexp(b)[1] + 1


def _errors(level: str, contrib: np.ndarray, signs: np.ndarray, x: np.ndarray, fit: dict):
    """Trimmed Match's error and interval on every window (row of ``contrib``, the pairs' w_k d_kj) and coin pattern
    (row of ``signs``): the estimate and the interval's two ends, each of shape (windows, draws), in the units of
    ``contrib``. The fits take the responses times 2^-e (:func:`_scale_exponent`) and their results are multiplied back
    by 2^e, both exact. A fit's error names the level."""
    W, K = contrib.shape
    R = signs.shape[0]
    e = _scale_exponent(contrib, x)
    contrib = np.ldexp(contrib, -e)
    try:
        if np.all(x == x[0]):
            Y = (contrib[:, None, :] * signs[None, :, :]).reshape(W * R, K)
            step = max(1, _BATCH_ELEMENTS // K)
            fits = [fit_trimmed_match_batch(Y[i:i + step], x[0], **fit) for i in range(0, W * R, step)]
            est, lo, hi = (np.concatenate([getattr(f, a) for f in fits]) for a in ("estimate", "ci_lower", "ci_upper"))
        else:
            fits = [fit_trimmed_match(c * a, x, **fit) for c in contrib for a in signs]
            est, lo, hi = (np.array([getattr(f, a) for f in fits]) for a in ("estimate", "ci_lower", "ci_upper"))
    except (MlsynthDataError, MlsynthConfigError) as exc:
        raise type(exc)(f"Trimmed Match power at level {level!r}: {exc}") from exc
    return tuple(np.ldexp(v, e).reshape(W, R) for v in (est, lo, hi))


def _least_effect(lo: np.ndarray, hi: np.ndarray, power: float) -> float:
    """inf{tau >= 0 : at least ``power`` of the draws' intervals exclude -tau}; ``inf`` when no tau reaches it.

    A draw's interval with a common effect tau is its interval with none moved by tau, and the test rejects when it
    excludes zero: lo > -tau, or hi < -tau. As tau grows, a draw starts to reject once tau passes -lo, and a draw whose
    interval lies below zero stops once tau passes -hi, so the share of draws rejecting rises only at the values -lo.
    The infimum is therefore 0, when the share at zero reaches ``power``, or the least c among the values -lo >= 0
    whose share just above c, that of the draws with lo >= -c or hi < -c, reaches it. That c is approached from above
    and not attained, since the draw whose -lo it is does not reject at c itself. A draw whose interval is the whole
    line rejects at no effect: its -lo is the candidate +inf, whose share is that of every draw, so the infimum is
    infinite whenever no finite end reaches the power. ``abs`` reports an infimum at -lo = -0.0 as zero.
    """
    lo, hi = lo.ravel(), hi.ravel()
    if np.mean((lo > 0) | (hi < 0)) >= power:
        return 0.0
    u = np.sort(-lo)
    v = np.sort(-hi)
    cand = u[u >= 0]
    up = np.searchsorted(u, cand, side="right")                 # draws with lo >= -c
    down = v.size - np.searchsorted(v, cand, side="right")      # draws with hi < -c
    hit = np.flatnonzero((up + down) / lo.size >= power)
    return float(abs(cand[hit[0]])) if hit.size else float("inf")


def _simulate(level: str, pairs: Sequence[Any], horizons: Sequence[int], *, draws: int, seed: int, power: float,
              unit_weights: Optional[Mapping[Any, float]], fit: dict) -> List[TrimmedMatchPower]:
    """One level's :class:`TrimmedMatchPower` per horizon, without the minimum detectable return."""
    nothing = TrimmedMatchPower(0, 0, False, _NAN, _NAN, _NAN, _NAN)
    D = _residuals(pairs) if pairs else None
    if D is None:
        return [nothing for _ in horizons]
    K, n = D.shape
    w = np.array([_pair_weight(list(p.treatment) + list(p.control), unit_weights) for p in pairs])
    w = w / w.sum()
    s = np.array([_spend_share(list(p.treatment), unit_weights) for p in pairs])
    x = w * s / np.sum(w * s)
    signs, exact = _patterns(K, draws, seed) if K >= 2 else (None, False)
    out = []
    for X in horizons:
        if not 1 <= X <= n:
            out.append(nothing)
            continue
        contrib = w[:, None] * sliding_window_view(D, X, axis=1).mean(axis=-1)   # (K, windows): w_k d_kj
        W = contrib.shape[1]
        ratio_rmse = float(np.sqrt(np.mean(np.sum(contrib ** 2, axis=0))))
        if signs is None:
            out.append(TrimmedMatchPower(W, 0, False, _NAN, _NAN, _NAN, ratio_rmse))
            continue
        est, lo, hi = _errors(level, contrib.T, signs, x, fit)
        msq = np.mean(np.square(est), axis=1)
        per = np.sqrt(msq)
        out.append(TrimmedMatchPower(W, int(signs.shape[0]), exact, float(np.sqrt(np.mean(msq))),
                                     float(np.median(per)), float(np.max(per)), ratio_rmse,
                                     mde_absolute=_least_effect(lo, hi, power),
                                     null_rejection_rate=float(np.mean((lo > 0) | (hi < 0)))))
    return out


def _attach(curve: PowerCurve, sims: Sequence[TrimmedMatchPower], budget: Optional[float]) -> PowerCurve:
    points = [replace(pt, trimmed=_trimmed_with_budget(t, pt.post_periods, budget, curve.spend_per_budget))
              for pt, t in zip(curve.points, sims)]
    return replace(curve, points=points)


def simulate_trimmed_power(
    power: PangeoPower,
    arm_designs: Mapping[Any, Any],
    *,
    draws: int,
    unit_weights: Optional[Mapping[Any, float]] = None,
    trim_rate: Optional[float] = None,
    max_trim_rate: float = 0.25,
    rule: str = "paper",
    seed: int = 0,
) -> PangeoPower:
    """``power`` with Trimmed Match's error and the minimum detectable effect of its reported test at every horizon
    and level, by simulation (module docstring).

    Each point gets a :class:`.power.TrimmedMatchPower` as ``MDEPoint.trimmed``, with its minimum detectable return
    when ``power`` has a budget; ``metadata["trimmed_simulation"]`` records the settings. The test is at ``power``'s
    ``alpha`` and its minimum detectable effect at ``power``'s ``power_target``.

    Parameters
    ----------
    power : PangeoPower
        The closed-form analysis of ``arm_designs`` (:func:`.power.compute_pangeo_power`).
    arm_designs : mapping
        ``{arm_label: ArmDesign}``, the design ``power`` was computed from: a result's ``held_out_designs``.
    draws : int
        Coin patterns per window, at most; every pattern once when there are no more.
    unit_weights : mapping, optional
        ``{unit: weight}`` aggregation weights, as given to :func:`.power.compute_pangeo_power`.
    trim_rate, max_trim_rate, rule
        Trimmed Match's settings (:func:`.trimmed_match.fit_trimmed_match`).
    seed : int
        Seed of the drawn coin patterns.

    Raises
    ------
    MlsynthConfigError
        If ``draws`` is not a positive integer, ``seed`` not a non-negative integer, ``rule`` not ``"paper"`` or
        ``"reference"``, a trim rate outside [0, 0.5) or ``trim_rate`` above ``max_trim_rate``; or, naming the
        level, if a level's fits refuse the trim rate.
    MlsynthDataError
        If the design's arms are not the analysis's, a unit has no valid weight, or a level's fits fail (a fixed trim
        leaving fewer than two pairs), naming the level.
    """
    _check_settings(draws, seed, trim_rate, max_trim_rate, rule)
    if set(arm_designs) != set(power.arms):
        raise MlsynthDataError("PANGEO power: the design's arms are not the power analysis's.")
    warn_if_in_sample([p for d in arm_designs.values() for p in d.pairs], ("ratio_resid",))
    fit = dict(level=1.0 - power.alpha, trim_rate=trim_rate, max_trim_rate=max_trim_rate, rule=rule)
    kw = dict(draws=int(draws), seed=int(seed), power=power.power_target, unit_weights=unit_weights, fit=fit)
    horizons = [pt.post_periods for pt in power.program.points]
    program_sims = _simulate("program", [p for d in arm_designs.values() for p in d.pairs], horizons, **kw)
    arms = {}
    for arm, d in arm_designs.items():
        curve = power.arms[arm]
        sims = program_sims if len(arm_designs) == 1 else _simulate(
            str(arm), list(d.pairs), [pt.post_periods for pt in curve.points], **kw)
        arms[arm] = _attach(curve, sims, power.budget)
    metadata = {**power.metadata, "trimmed_simulation": {
        "draws": int(draws), "seed": int(seed), "trim_rate": trim_rate, "max_trim_rate": max_trim_rate,
        "rule": rule}}
    return replace(power, program=_attach(power.program, program_sims, power.budget), arms=arms,
                   metadata=metadata)
