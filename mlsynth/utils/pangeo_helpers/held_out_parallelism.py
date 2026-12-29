"""How parallel a design's groups are on the weeks the design did not read.

A pair's ``parallelism_r2`` (:mod:`.parallelism`) is measured on the weeks the pair was picked to match on. Out of many
possible groups the search keeps those whose halves ran together there, so the number is high whether or not they go on
doing so. The held-out weeks give the honest number, and this module puts three beside each other for every arm:

* ``r2_read``, on the weeks the design read,
* ``r2_held_out``, on the weeks it did not,
* ``r2_random``, on those same held-out weeks for groups of the same sizes whose markets are drawn at random.

All three are one quantity on windows of one length. With ``H`` held-out weeks, group ``g`` with sides of mean paths
``m_1, ..., m_k`` has a gap variance ``v_g`` and an average movement ``u_g`` on a window (:func:`.parallelism.gap_variance`
and :func:`.parallelism.movement`, about the window's own means), and an arm's

    R^2 = 1 - sum_g v_g / sum_g u_g

pools its groups, so that a group that hardly moves counts for little instead of dominating an average of ratios. The
length matters because a gap that drifts moves further over a longer window: ``r2_read`` is therefore taken over every
run of ``H`` consecutive weeks among those read, with ``v_g`` and ``u_g`` summed over the runs, and not over the whole
stretch at once, which is what each pair's ``parallelism_r2`` reports.

How much a window's paths move sets the scale of its R^2: weeks in which a season carries every market up and down
together raise it for any groups, random ones included. ``gap_left`` takes the season out. It is the groups' gap
variance over that of the random groups on the same held-out weeks, so 0 is parallel and 1 is no better than chance.

The groups are those of ``PangeoResults.held_out_designs``. When the design returned was made again on every week
(:mod:`.refit`) it left none out, and the design the held-out weeks judged stands in for it, as it does for the minimum
detectable effect and the time-based test. Under an automatic group size or ``exclude_pairs="cv"`` the held-out weeks
also chose among a handful of designs, which flatters the one they kept a little.

On weeks after the design, in ``benchmarks/studies/supergeo/held_out_parallelism.py``, the gap left was close to the
one on the held-out weeks and two to three times the one on the weeks read.

Random groups in closed form. Centre every market's path on the window, call the centred paths ``f_1, ..., f_n``, their
mean ``f`` and ``S^2 = sum_i |f_i - f|^2 / (n - 1)``. The mean of ``a`` markets drawn without replacement is ``f`` on
average, with squared distance from it ``S^2 (1/a - 1/n)``; two markets drawn without replacement have deviations from
``f`` whose product is ``-S^2 / n`` on average, since all ``n`` deviations sum to zero. For disjoint sides of ``a`` and
``b`` markets,

    E |m_a - m_b|^2 = S^2 (1/a - 1/n) + S^2 (1/b - 1/n) + 2 S^2 / n = S^2 (1/a + 1/b),
    E |m_a|^2       = |f|^2 + S^2 (1/a - 1/n).

These hold for equal market weights. With unequal ones a side's mean is a ratio of two random sums and has no such
form, so the two averages are taken over :data:`_DRAWS` seeded draws of each group size.

What the numbers do not say. The R^2 is about movement within a window; a gap that steps to another level between the
weeks read and the held-out ones does not lower it. That step is in the time-based noise (:mod:`.time_based`), whose
errors compare each held-out run with every week before it. And weeks before the test show how the groups moved then,
not how they will move during it.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ...exceptions import MlsynthDataError
from .parallelism import _wavg
from .setup import PangeoInputs
from .structures import HeldOutParallelism, PangeoResults

_NAN = float("nan")
_DRAWS = 4000
"""Draws of a random group per group size, for weighted markets only."""


def _centred(paths: np.ndarray) -> np.ndarray:
    """``paths`` about their own means over the last axis."""
    return paths - paths.mean(axis=-1, keepdims=True)


def _gap_and_movement(sides: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Gap variance and average movement of groups whose centred side paths are ``sides``, one array a side, summed
    over every other axis. A group of three has a quarter of its three squared distances, the cost it is chosen by."""
    gap = sum(float(np.sum((a - b) ** 2)) for a, b in combinations(sides, 2))
    return gap / (1.0 if len(sides) == 2 else 4.0), sum(float(np.sum(s ** 2)) for s in sides) / len(sides)


def sums(groups: Sequence[Sequence[np.ndarray]], Y: np.ndarray, weights: Optional[np.ndarray]) -> Tuple[float, float]:
    """``(gap variance, average movement)`` summed over ``groups``, each a list of its sides' rows in ``Y``."""
    parts = [_gap_and_movement([_centred(_wavg(Y, side, weights)) for side in g]) for g in groups]
    return sum(p[0] for p in parts), sum(p[1] for p in parts)


def _sums_over_runs(groups: Sequence[Sequence[np.ndarray]], Y: np.ndarray, weights: Optional[np.ndarray],
                    length: int) -> Tuple[float, float]:
    """:func:`sums` added up over every run of ``length`` consecutive periods of ``Y``; 0 and 0 when it has none."""
    if Y.shape[1] < length:
        return 0.0, 0.0
    parts = [_gap_and_movement([_centred(sliding_window_view(_wavg(Y, side, weights), length)) for side in g])
             for g in groups]
    return sum(p[0] for p in parts), sum(p[1] for p in parts)


def random_groups(sizes: Sequence[Tuple[int, ...]], Y: np.ndarray, weights: Optional[np.ndarray]) -> Tuple[float, float]:
    """What :func:`sums` is on average for groups whose sides have ``sizes`` markets, drawn at random without
    replacement from the rows of ``Y``: in closed form for equal weights, over seeded draws otherwise (module
    docstring)."""
    n = Y.shape[0]
    f = _centred(Y)
    if weights is None or np.ptp(weights) == 0.0:
        mean = f.mean(axis=0)
        shared, spread = float(mean @ mean), float(np.sum((f - mean) ** 2)) / (n - 1)
        gap = moved = 0.0
        for size in sizes:
            k, inverse = len(size), sum(1.0 / a for a in size)
            gap += spread * inverse * (1.0 if k == 2 else 0.5)      # three sides: 2 x inverse over 4
            moved += shared + spread * (inverse / k - 1.0 / n)
        return gap, moved
    rng = np.random.default_rng(0)
    sizes = [tuple(sorted(s)) for s in sizes]       # which side is listed first changes neither average
    by_size: Dict[Tuple[int, ...], Tuple[float, float]] = {}
    for size in sorted(set(sizes)):
        rows = np.argsort(rng.random((_DRAWS, n)), axis=1)[:, :sum(size)]
        w = weights[rows]
        sides, at = [], 0
        for a in size:
            part = slice(at, at + a)
            sides.append(np.einsum("ij,ijt->it", w[:, part], f[rows[:, part]]) / w[:, part].sum(axis=1, keepdims=True))
            at += a
        total = _gap_and_movement(sides)
        by_size[size] = (total[0] / _DRAWS, total[1] / _DRAWS)
    return sum(by_size[s][0] for s in sizes), sum(by_size[s][1] for s in sizes)


def _ratio(gap: float, over: float) -> float:
    """``gap / over``; ``nan`` where there is nothing to divide by."""
    return gap / over if over > 0.0 else _NAN


def held_out_parallelism(groups: Sequence[Sequence[np.ndarray]], Y: np.ndarray, weights: Optional[np.ndarray],
                         n_held_out: int) -> HeldOutParallelism:
    """The numbers for one arm (module docstring).

    Parameters
    ----------
    groups : sequence
        The arm's groups, each the rows of ``Y`` on every one of its sides.
    Y : np.ndarray
        The arm's markets by pre-periods, markets left out of the design included.
    weights : np.ndarray or None
        The markets' weights in a side's mean.
    n_held_out : int
        How many of the last periods the design did not read.

    Every number is the same if a market's level moves or all outcomes are rescaled.

    Raises
    ------
    MlsynthDataError
        If ``n_held_out`` is not between 1 and the periods of ``Y``.
    """
    H, T = int(n_held_out), Y.shape[1]
    if not 1 <= H <= T:
        raise MlsynthDataError(f"PANGEO held-out parallelism: {H} held-out periods of {T}.")
    Y = Y - Y[:, :1]        # changes no centred path, and a level far above the movement then costs no digits
    held = Y[:, T - H:]
    read = _sums_over_runs(groups, Y[:, :T - H], weights, H)
    ours = sums(groups, held, weights)
    chance = random_groups([tuple(len(s) for s in g) for g in groups], held, weights)
    return HeldOutParallelism(r2_read=1.0 - _ratio(*read), r2_held_out=1.0 - _ratio(*ours),
                              r2_random=1.0 - _ratio(*chance), gap_left=_ratio(ours[0], chance[0]), weeks=H)


def of_design(results: PangeoResults, inputs: PangeoInputs) -> Dict[Any, HeldOutParallelism]:
    """Every arm's :class:`.structures.HeldOutParallelism`, read off ``results.held_out_designs``; empty when no week
    was held out: the panel was too short, or nothing asked for was read from held-out weeks."""
    judged = results.validation
    n_held_out = int(results.metadata.get("n_holdout", 0) if judged is None else judged.n_holdout)
    if n_held_out < 1:
        return {}
    row = {u: i for i, u in enumerate(inputs.unit_names)}
    out: Dict[Any, HeldOutParallelism] = {}
    for arm, design in results.held_out_designs.items():
        rows = np.asarray(inputs.arm_units[arm])
        local = {int(i): j for j, i in enumerate(rows)}
        groups: List[List[np.ndarray]] = [
            [np.array([local[row[u]] for u in side]) for side in [p.treatment, *(p.controls or [p.control])]]
            for p in design.pairs]
        out[arm] = held_out_parallelism(groups, inputs.Y[rows], None if inputs.weights is None else inputs.weights[rows],
                                        n_held_out)
    return out
