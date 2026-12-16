"""Banded dynamic time warping distance between every pair of markets.

The distance behind GEOX's ``dtw`` ranking, which is the one GeoLift takes from
``MarketMatching::best_matches(warping_limit = 1)``: the ``symmetric2`` step
pattern, an absolute local cost, and a Sakoe-Chiba band of half-width 1, so
period ``i`` of one market may align with periods ``i - 1``, ``i`` or ``i + 1``
of the other. With :math:`d(i, j) = |y_{a,i} - y_{b,j}|`,

.. math::

    D(0, 0) = d(0, 0), \\qquad
    D(i, j) = \\min\\{D(i-1, j-1) + 2 d(i, j),\\;
                     D(i-1, j) + d(i, j),\\; D(i, j-1) + d(i, j)\\}

over the cells with :math:`|i - j| \\le 1`, and the distance is
:math:`D(T-1, T-1)`, unnormalised.

No closed form. The recurrence is a shortest path through a band of three
diagonals, so a pair costs :math:`O(T)`: three running cells and one pass over
the periods. Two forms compute it, and both build each cell from the same
operands in the same order as the full table, so they agree with it and with
each other to the last bit (``tests/test_geox_dtw.py``).

* Compiled (numba, the ``fast`` extra): one pass per unordered pair. The
  recurrence is symmetric in the two markets, so the pair below the diagonal is
  a copy.
* Array (NumPy, used when numba is absent): the three cells are carried as
  ``N x N`` arrays and every ordered pair advances one period per step.

Timing, one thread, the distance matrix alone:

==========================  ========  ========
markets x periods           compiled  array
==========================  ========  ========
40 x 90 (GeoLift's panel)   0.4 ms    2.5 ms
210 x 365                   50 ms     185 ms
1000 x 365                  1.2 s     9.7 s
==========================  ========  ========

The reference's ``best_matches`` takes 7.8 s on the 40 x 90 panel, one thread
(``benchmarks/studies/geolift_dtw/``).
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - the suite runs with numba installed
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

#: Compiled code is cached on disk only under this module name.
CANONICAL_NAME = "mlsynth.utils.geox_helpers.dtw"
_CACHE = __name__ == CANONICAL_NAME

#: Half-width of the Sakoe-Chiba band (GeoLift passes ``warping_limit = 1``).
BAND = 1


@njit(cache=_CACHE)
def _distances_compiled(paths: np.ndarray) -> np.ndarray:  # pragma: no cover - compiled
    """``paths`` is ``(N, T)``, one market per row, C-contiguous."""
    n_units, n_periods = paths.shape
    out = np.zeros((n_units, n_units))
    for a in range(n_units):
        x = paths[a]
        for b in range(a + 1, n_units):
            y = paths[b]
            # Row i of the table holds three live cells:
            # below = D(i, i-1), on = D(i, i), above = D(i, i+1).
            below = np.inf
            on = abs(x[0] - y[0])
            above = np.inf
            if n_periods > 1:
                above = on + abs(x[0] - y[1])
            for i in range(1, n_periods):
                xi = x[i]
                d = abs(xi - y[i - 1])
                new_below = min(below + 2.0 * d, on + d)
                d = abs(xi - y[i])
                new_on = min(min(on + 2.0 * d, above + d), new_below + d)
                if i + 1 < n_periods:
                    d = abs(xi - y[i + 1])
                    above = min(above + 2.0 * d, new_on + d)
                below = new_below
                on = new_on
            out[a, b] = on
            out[b, a] = on
    return out


def _distances_numpy(Y: np.ndarray) -> np.ndarray:
    """The same recurrence for all ordered pairs at once, ``Y`` being ``(T, N)``."""
    Y = np.asarray(Y, dtype=float)
    n_periods, n_units = Y.shape
    if n_periods == 0:
        return np.zeros((n_units, n_units))

    def cost(i: int, j: int) -> np.ndarray:
        return np.abs(Y[i][:, None] - Y[j][None, :])

    unreachable = np.full((n_units, n_units), np.inf)
    below = unreachable
    on = cost(0, 0)
    above = on + cost(0, 1) if n_periods > 1 else unreachable
    for i in range(1, n_periods):
        d = cost(i, i - 1)
        new_below = np.minimum(below + 2.0 * d, on + d)
        d = cost(i, i)
        new_on = np.minimum(np.minimum(on + 2.0 * d, above + d), new_below + d)
        if i + 1 < n_periods:
            d = cost(i, i + 1)
            above = np.minimum(above + 2.0 * d, new_on + d)
        below, on = new_below, new_on
    return on


def banded_dtw_distances(Y: np.ndarray) -> np.ndarray:
    """DTW distance between every pair of columns of ``Y``, band half-width 1.

    Parameters
    ----------
    Y : np.ndarray
        Outcomes, shape ``(n_periods, n_units)``: rows are periods, columns are
        markets. Finite; the caller checks.

    Returns
    -------
    np.ndarray
        Shape ``(n_units, n_units)``; entry ``[a, b]`` is the distance between
        markets ``a`` and ``b``. Symmetric, zero on the diagonal, and at most
        the cost of the unwarped path, ``d(0, 0) + 2 sum_{i > 0} d(i, i)``.
    """
    Y = np.asarray(Y, dtype=float)
    if not HAVE_NUMBA:  # pragma: no cover - the suite runs with numba installed
        return _distances_numpy(Y)
    if Y.shape[0] == 0:
        return np.zeros((Y.shape[1], Y.shape[1]))
    return _distances_compiled(np.ascontiguousarray(Y.T))
