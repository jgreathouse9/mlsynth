"""The resolution of a MAREX design's cost, and the gap its branch and bound stops at.

The rule is SYNDES's (:mod:`mlsynth.utils.syndes_helpers.noise`), applied to MAREX's cost: for a treated set
:math:`S` of a cluster, the treated fit plus the control fit,

.. math::

   f(S) = g(S) + h(C(S)), \\qquad g(S) = \\min_{w \\in \\Delta} \\|A - B_S w\\|^2 + a_S^\\top w,

with :math:`h` the same over the control pool :math:`C(S)`, the cluster's markets outside :math:`S` and outside the
donors its markets exclude, and :math:`a`, :math:`b` the linear penalties. The design-noise study
(``benchmarks/studies/design_noise/``) found MAREX's slow branch-and-bound solves on GeoLift and Walmart spent their
lifts separating near-ties, and its noise 8 to 17 percent of its cost.

Neighbours. The admissible one-swap neighbours of :math:`S` with a control pool; a neighbour that leaves no control
market has no cost and is left out.

Refits. :math:`B`'s rows are the window's :math:`T` periods and, below them, any covariate rows. A MAREX cost is a
sum over rows, not a mean, so a refit that leaves out a block of :math:`L` periods weights the :math:`T - L` periods
left by :math:`T / (T - L)`: the periods keep the whole window's share of the cost next to the covariate rows, which
are in every fit at weight one, and next to the penalties, which are held. The standard error, the closest tenth and
the median are SYNDES's.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Set, Tuple

import numpy as np

from ...exceptions import MlsynthDataError
from ..syndes_helpers.noise import Accepts, DesignNoise, NoiseStop, design_noise
from .exact import side_fit


def _window(T, rows: int) -> int:
    """``T`` as an int, refused unless it is a positive integer no larger than ``rows``."""
    if isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, np.integer)) or not 1 <= int(T) <= rows:
        raise MlsynthDataError(
            f"The noise's window must be a positive whole number of periods, at most the {rows} rows of the "
            f"design's predictors; got {T!r}.")
    return int(T)


def marex_noise(B: np.ndarray, A: np.ndarray, T: int, S: Sequence[int], block: int, *,
                linear_treated: Optional[np.ndarray] = None, linear_control: Optional[np.ndarray] = None,
                donor_exclusion: Sequence[Tuple[int, int]] = (),
                accepts: Optional[Accepts] = None) -> Optional[DesignNoise]:
    """The noise of MAREX's cost at the treated set ``S`` of the markets ``B``'s columns, target ``A``, the first
    ``T`` of ``B``'s rows the window's periods and the rows below them covariates (module docstring). Blocks of
    ``block`` periods are left out. None when ``S`` has no control pool, or no admissible neighbour has one.

    Raises
    ------
    MlsynthDataError
        When ``T`` is not a whole number of periods in ``[1, rows]``, or ``block`` leaves fewer than two blocks.
    MlsynthConfigError
        When ``block`` is not a positive integer.
    """
    B, A = np.asarray(B, dtype=float), np.asarray(A, dtype=float)
    rows, n = B.shape
    T = _window(T, rows)
    lin_t = None if linear_treated is None else np.asarray(linear_treated, dtype=float)
    lin_c = None if linear_control is None else np.asarray(linear_control, dtype=float)
    excluded: Dict[int, Set[int]] = {}
    for i, j in donor_exclusion:
        excluded.setdefault(int(i), set()).add(int(j))

    def pool(S: Tuple[int, ...]):
        drop = set(S)
        for j in S:
            drop |= excluded.get(j, set())
        return [j for j in range(n) if j not in drop]

    def price(keep: np.ndarray, sets: np.ndarray) -> np.ndarray:
        w = np.ones(rows)
        w[:T] = 0.0
        w[keep] = T / len(keep)
        used = w > 0
        s = np.sqrt(w[used])
        Bw, Aw = B[used] * s[:, None], A[used] * s
        out = np.empty(len(sets))
        for k, row in enumerate(sets):
            S = tuple(int(i) for i in row)
            C = pool(S)
            if not C:
                out[k] = np.inf
                continue
            out[k] = (side_fit(Bw, Aw, list(S), None if lin_t is None else lin_t[list(S)])[0]
                      + side_fit(Bw, Aw, C, None if lin_c is None else lin_c[C])[0])
        return out

    return design_noise(T, n, S, block, price, accepts)


def noise_stop(B: np.ndarray, A: np.ndarray, T: int, block: int, *,
               linear_treated: Optional[np.ndarray] = None, linear_control: Optional[np.ndarray] = None,
               donor_exclusion: Sequence[Tuple[int, int]] = (),
               accepts: Optional[Accepts] = None) -> NoiseStop:
    """The stop of one cluster's branch and bound: :func:`marex_noise` estimated once, at the first design it is
    given (:class:`~mlsynth.utils.syndes_helpers.noise.NoiseStop`). The block is checked against the window's ``T``
    periods when the stop is built, before any search.

    Raises
    ------
    MlsynthDataError, MlsynthConfigError
        As :func:`marex_noise`.
    """
    B = np.asarray(B, dtype=float)
    T = _window(T, B.shape[0])

    def estimate(_periods, S, _lam, L, ok):
        return marex_noise(B, A, T, S, L, linear_treated=linear_treated, linear_control=linear_control,
                           donor_exclusion=donor_exclusion, accepts=ok)
    # NoiseStop checks the block against its window's rows, the T period rows: covariate rows are no periods.
    return NoiseStop(B[:T], 0.0, block, accepts, estimate=estimate)
