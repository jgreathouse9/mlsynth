"""The resolution of a SYNDES design's cost, and the gap its exact search stops at.

A design's cost is a mean over the estimation window's periods, so it moves with the window: two designs whose costs
differ by less than the window's own variation in that difference are designs the window cannot tell apart. On the
slow two-way solves the branch and bound spends its nodes proving an optimum against such designs
(``benchmarks/studies/design_noise/``: on six of eight 40-unit panels the root bound was already within two noises of
the incumbent), and this module measures how close they are. The rule is the one PANGEO used first
(:mod:`mlsynth.utils.pangeo_helpers.noise`, roadmap phase 5g, item 2; PANGEO now measures far designs its restarts
return, since its swap estimate was off in both directions), applied to the two-way cost (:func:`two_way_noise`) and
to the per-unit cost (:func:`per_unit_noise`).

Neighbours. The design's neighbours are the designs one swap away, a treated unit traded for a control, the
admissible ones only (:func:`swaps`), and of those the ones with a finite cost: a per-unit design in which a
treated unit has no donor left is not a design. There are at most :math:`K(N - K)` of them. The difference
:math:`D = f(S') - f(S)` is priced on the whole window.

Standard error. The window's first :math:`B L` periods are cut into :math:`B = \\lfloor T / L \\rfloor` blocks of
:math:`L` consecutive periods, the trailing :math:`T - BL` periods kept in every fit. Leaving out block :math:`b`, the
cost of the design and of each neighbour is refit on the periods left, at the whole window's penalty
:math:`\\lambda`. The cost is a mean over periods, so a refit on :math:`T - L` periods is on the window's scale and
needs no rescaling. That gives :math:`B` recomputations :math:`d_b` of each difference, and the jackknife standard
error

.. math::

   \\mathrm{se}(D) = \\Big(\\frac{B - 1}{B} \\sum_b (d_b - \\bar d)^2\\Big)^{1/2},

the spread of the recomputations scaled by :math:`(B - 1) / B` (for a mean it is the sample's :math:`s / \\sqrt B`).
Blocks of consecutive periods keep a block's serial dependence inside it.

The design's noise is the median of those standard errors over the closest tenth of its neighbours (the
:math:`\\max(1, \\lceil N / 10 \\rceil)` with the smallest :math:`|D|`, ties in swap order): the neighbours the search
has to rule out. Only those are refit.

The stop. The search's prune is relaxed to :math:`(1 - r)` times the incumbent, :math:`r = 2\\,\\mathrm{noise} /
f(S_0)` (:data:`NOISE_SES` noises), with :math:`S_0` the first design the solve holds (:class:`NoiseStop`), so the
design returned lies within :math:`1 / (1 - r)` of the optimum.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Optional, Sequence, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError

#: The stop: the search's prune is relaxed by this many noises, the smallest difference the window resolves.
NOISE_SES = 2

Accepts = Callable[[Tuple[int, ...]], bool]

#: The costs of a ``(n, K)`` block of designs, fitted on the window's periods ``keep`` (all ``T`` of them, or every
#: period but one block's).
Price = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class DesignNoise:
    """The noise of a design cost at ``design``.

    ``cost`` is the design's cost :math:`f(S)` on the whole window, ``se`` its noise (the median jackknife standard
    error over the closest tenth of its neighbours), and ``rtol`` the stop's relative gap, ``NOISE_SES * se / cost``
    (zero when the cost is zero, where no design is better). ``block`` periods a block, ``blocks`` of them,
    ``neighbours`` admissible one-swap neighbours with a cost, ``closest`` of them refit.
    """

    design: Tuple[int, ...]
    cost: float
    se: float
    rtol: float
    block: int
    blocks: int
    neighbours: int
    closest: int


def check_block(block, T: int) -> int:
    """``block`` as an int, refused unless it is a positive integer that leaves at least two blocks of ``T`` periods.

    Raises
    ------
    MlsynthConfigError
        When ``block`` is not a positive integer (a bool is refused).
    MlsynthDataError
        When ``T // block < 2``: the jackknife needs two blocks.
    """
    if isinstance(block, (bool, np.bool_)) or not isinstance(block, (int, np.integer)) or int(block) < 1:
        raise MlsynthConfigError(
            f"noise_stop_block (the periods a block leaves out) must be a positive integer; got {block!r}.")
    block = int(block)
    if T // block < 2:
        raise MlsynthDataError(
            f"noise_stop_block={block} leaves fewer than two blocks in a window of {T} periods; the jackknife needs "
            "at least two blocks. Use a smaller block.")
    return block


def swaps(S: Sequence[int], N: int, accepts: Optional[Accepts] = None) -> np.ndarray:
    """Every admissible design one swap from ``S``, a treated unit traded for a control, each sorted, in the order
    (treated, control): a ``(n, K)`` array."""
    S = tuple(sorted(int(i) for i in S))
    inside = set(S)
    rows = []
    for i in S:
        for j in range(N):
            if j in inside:
                continue
            row = tuple(sorted([x for x in S if x != i] + [j]))
            if accepts is None or accepts(row):
                rows.append(row)
    return np.asarray(rows, dtype=np.int64).reshape(len(rows), len(S))


def jackknife_se(d: np.ndarray) -> np.ndarray:
    """``((B - 1) / B * sum_b (d_b - mean)^2)^(1/2)`` per column of the ``(B, n)`` recomputations ``d``.

    Raises
    ------
    MlsynthDataError
        With fewer than two blocks.
    """
    d = np.asarray(d, dtype=float)
    B = d.shape[0]
    if B < 2:
        raise MlsynthDataError(f"The jackknife needs at least two blocks; got {B}.")
    return np.sqrt((B - 1) / B * ((d - d.mean(axis=0)) ** 2).sum(axis=0))


def closest(D: np.ndarray, N: int) -> np.ndarray:
    """The indices of the ``max(1, ceil(N / 10))`` differences with the smallest ``|D|``, ties in their order."""
    return np.argsort(np.abs(np.asarray(D, dtype=float)), kind="stable")[:max(1, math.ceil(N / 10))]


def _costs(Y: np.ndarray, sets: np.ndarray, lam: float) -> np.ndarray:
    from .exact import _price_exactly
    from .gram import TwoWayProblem
    return np.asarray(_price_exactly(TwoWayProblem.from_panel(Y, lam=lam), sets)[0], dtype=float)


def _unit_costs(Y: np.ndarray, sets: np.ndarray, lam: float,
                excluded: Optional[Dict[int, FrozenSet[int]]]) -> np.ndarray:
    from .per_unit_exact import UnitFits, _price
    fits = UnitFits(Y, lam, excluded)
    return np.asarray([_price(fits, tuple(int(i) for i in S)) for S in sets], dtype=float)


def design_noise(T: int, N: int, S: Sequence[int], block: int, price: Price,
                 accepts: Optional[Accepts] = None) -> Optional[DesignNoise]:
    """The noise of the cost ``price`` gives, at design ``S`` of ``N`` units on a window of ``T`` periods, blocks of
    ``block`` periods left out (module docstring). ``price(keep, sets)`` fits on the periods ``keep``: the whole
    window first, then every period but one block's. None when ``S`` has no cost, or no admissible neighbour with
    one."""
    T, N = int(T), int(N)
    block = check_block(block, T)
    S = tuple(sorted(int(i) for i in S))
    nb = swaps(S, N, accepts)
    if not len(nb):
        return None
    design = np.asarray(S, dtype=np.int64)[None]
    full = price(np.arange(T), np.vstack([design, nb]))
    priced = np.isfinite(full[1:])
    if not np.isfinite(full[0]) or not priced.any():
        return None
    nb, D = nb[priced], full[1:][priced] - full[0]
    near = closest(D, N)
    sets = np.vstack([design, nb[near]])
    B = T // block
    d = np.empty((B, near.size))
    for b in range(B):
        keep = np.r_[0:b * block, (b + 1) * block:T]
        v = price(keep, sets)
        d[b] = v[1:] - v[0]
    se = float(np.median(jackknife_se(d)))
    cost = float(full[0])
    return DesignNoise(design=S, cost=cost, se=se, rtol=NOISE_SES * se / cost if cost > 0.0 else 0.0,
                       block=block, blocks=B, neighbours=len(nb), closest=int(near.size))


def two_way_noise(Y: np.ndarray, S: Sequence[int], lam: float, block: int,
                  accepts: Optional[Accepts] = None) -> Optional[DesignNoise]:
    """The noise of the two-way cost of design ``S`` on the ``(T, N)`` window ``Y`` at penalty ``lam``, blocks of
    ``block`` periods left out (module docstring). None when ``S`` has no admissible neighbour."""
    Y = np.asarray(Y, dtype=float)
    return design_noise(*Y.shape, S, block, lambda keep, sets: _costs(Y[keep], sets, lam), accepts)


def per_unit_noise(Y: np.ndarray, S: Sequence[int], lam: float, block: int,
                   accepts: Optional[Accepts] = None,
                   excluded: Optional[Dict[int, FrozenSet[int]]] = None) -> Optional[DesignNoise]:
    """The noise of the per-unit cost of design ``S`` on the ``(T, N)`` window ``Y`` at penalty ``lam``, each unit
    ``i`` barred from the donors ``excluded[i]`` in every fit, blocks of ``block`` periods left out (module
    docstring). None when ``S`` has no cost, or no admissible neighbour with one."""
    Y = np.asarray(Y, dtype=float)
    return design_noise(*Y.shape, S, block, lambda keep, sets: _unit_costs(Y[keep], sets, lam, excluded), accepts)


class NoiseStop:
    """The stop's relative gap, estimated once, at the first design it is given.

    Called with a design, it returns ``r = NOISE_SES * noise / f(S0)`` for the first design ``S0`` it estimated at
    (``estimate``, :func:`two_way_noise` by default, called as ``estimate(Y, S, lam, block, accepts)``), and keeps
    it, so every size of a solve stops at the same gap. Called with None (a search that holds no design yet), or at
    a design without an admissible neighbour, it returns zero, the exact search, and estimates at the next design it
    is given. :attr:`noise` is the estimate, or None.

    Raises
    ------
    MlsynthConfigError, MlsynthDataError
        When built with a block that is not a positive integer or that leaves fewer than two blocks
        (:func:`check_block`).
    """

    def __init__(self, Y: np.ndarray, lam: float, block: int, accepts: Optional[Accepts] = None,
                 estimate: Optional[Callable[..., Optional[DesignNoise]]] = None):
        self.Y = np.asarray(Y, dtype=float)
        self.lam, self.accepts, self.estimate = float(lam), accepts, estimate
        self.block = check_block(block, self.Y.shape[0])
        self.noise: Optional[DesignNoise] = None

    def __call__(self, S: Optional[Sequence[int]]) -> float:
        if self.noise is None and S is not None:
            estimate = two_way_noise if self.estimate is None else self.estimate
            self.noise = estimate(self.Y, S, self.lam, self.block, self.accepts)
        return 0.0 if self.noise is None else self.noise.rtol
