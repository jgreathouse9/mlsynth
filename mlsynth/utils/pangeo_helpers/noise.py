"""The resolution of a PANGEO design's cost, and the gap the exact search stops at (roadmap phase 5g, item 2).

A design's cost is a sum over the estimation window's periods, so it moves with the window: two designs whose costs
differ by less than the window's own variation in that difference are designs the window cannot tell apart. The
search spends most of its nodes proving an optimum against such neighbours (the roadmap's design-time RCA), and this
module measures how close they are.

Neighbours. The design's neighbours are the designs one two-market swap away: for two of its groups :math:`G_i, G_j`
and markets :math:`a \\in G_i`, :math:`b \\in G_j`, the groups :math:`G_i - a + b` and :math:`G_j - b + a`, each the
size it was (:func:`swaps`). There are :math:`\\sum_{i < j} m_i m_j` of them. The difference
:math:`D = c(G_i') + c(G_j') - c(G_i) - c(G_j)` is read from the pool, every group at its best split.

Standard error. Each group keeps the split it has on the whole window. The window's first :math:`B \\cdot L` periods are
cut into :math:`B = \\lfloor T / L \\rfloor` blocks of :math:`L` consecutive periods (``block``), the trailing
:math:`T - BL` periods kept in every fit. Leaving out block :math:`b`, each group's gap is refit on the periods left,
its level removed there, and its residual sum of squares scaled to the whole window, by :math:`T / (T - L)` (by the
weights' total over the periods left, for ``weighted``; an ``r2`` cost is a ratio of two such sums and is not
scaled). That gives :math:`B` recomputations :math:`d_b` of the difference, and the jackknife standard error

.. math::

   \\mathrm{se}(D) = \\Big(\\frac{B - 1}{B} \\sum_b (d_b - \\bar d)^2\\Big)^{1/2},

each block left out in turn, the spread of the recomputations scaled by :math:`(B - 1) / B` (for a mean it is the
sample's :math:`s / \\sqrt B`). Blocks of consecutive periods keep a block's serial dependence inside it. A covariate
term does not vary with the periods, so it shifts every :math:`d_b` by the same amount and the refit leaves it out.

The design's noise is the median of those standard errors over the closest tenth of its neighbours (the
:math:`\\max(1, \\lceil N / 10 \\rceil)` with the smallest :math:`|D|`, ties in swap order): the neighbours the
search has to rule out. On four GeoLift A/A studies (the first 60 daily periods, blocks of seven, 32 markets, Q = 2,
each at its optimum) it was 1.9 to 2.9% of the cost, and the closest tenth's differences a median of 2.0 to 2.6 of
their standard errors.

Every refit is computed from the centred data in two passes (CLAUDE.md invariant 9): the markets' paths with their
levels removed, the gap formed from them, and its level removed again over the periods left before the squares are
summed. The refit is never formed from block totals of the full-window residuals, :math:`(S - s_2) - s_1^2 / (T -
L)`, which subtracts a block's share of the sum of squares from the whole.

The stop (:func:`.columns.solve_exact`, ``noise_block``) raises the search's absolute gap to :data:`NOISE_SES` noises.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import columns

#: The stop: the search's absolute gap is raised to this many noises, the smallest difference the window resolves.
NOISE_SES = 2

_OBJECTIVES = ("ss_res", "r2", "weighted")
#: The R^2 denominator below which a cost is the residual alone, as :func:`.parallelism.split_cost` scores it.
_EPS = 1e-12


@dataclass(frozen=True)
class DesignNoise:
    """A design's noise (:func:`design_noise`).

    Attributes
    ----------
    se : float
        The median jackknife standard error of the cost difference over the closest tenth of the design's
        neighbours; NaN with no neighbours (a design of one group) or when a block leaves a refit with no weight.
    block : int
        Periods per block left out.
    blocks : int
        Blocks, ``T // block``.
    neighbours : int
        Two-market swaps.
    closest : int
        Neighbours the median is over.
    """

    se: float
    block: int
    blocks: int
    neighbours: int
    closest: int


def check_block(block, T: int, objective: str = "ss_res") -> int:
    """``block`` as an int, refused unless it is a positive integer leaving at least two blocks of ``T`` periods
    under an objective with a time path."""
    if isinstance(block, (bool, np.bool_)) or not isinstance(block, (int, np.integer)) or block < 1:
        raise MlsynthConfigError(f"noise_block must be a positive integer (periods per block); got {block!r}.")
    if objective not in _OBJECTIVES:
        raise MlsynthConfigError(
            f"noise_block needs a cost summed over periods; objective={objective!r} is a squared difference of "
            f"totals, which the refit cannot leave a block out of (objective must be one of {list(_OBJECTIVES)}).")
    if T // int(block) < 2:
        raise MlsynthDataError(
            f"noise_block={int(block)} leaves fewer than two blocks in a window of {T} periods; the jackknife needs "
            f"at least two blocks.")
    return int(block)


def _gaps(pool: columns.ColumnPool, rows, A: np.ndarray, u: np.ndarray):
    """Each group's gap on its split, formed from the centred paths ``A`` (one row per pool position), and the sum of
    its halves' mean paths, both ``(len(rows), T)``."""
    rows = np.asarray(rows, dtype=np.int64)
    G = np.zeros((rows.size, A.shape[1]))
    P = np.zeros((rows.size, A.shape[1]))
    for i, r in enumerate(rows):
        pos = pool.members[r][pool.members[r] >= 0]
        mask = int(pool.side_a[r])
        ina = np.array([(mask >> p) & 1 for p in range(pos.size)], dtype=bool)
        uu = u[pos]
        a = (uu[ina] / uu[ina].sum()) @ A[pos[ina]]
        b = (uu[~ina] / uu[~ina].sum()) @ A[pos[~ina]]
        G[i], P[i] = a - b, a + b
    return G, P


def _ssr(X: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
    """Each row's residual sum of squares about its level (weighted, with ``w``, whose total is positive), in two
    passes."""
    if w is None:
        R = X - X.mean(axis=1, keepdims=True)
        return np.einsum("ij,ij->i", R, R)
    R = X - (X @ w / float(w.sum()))[:, None]
    return np.einsum("ij,ij,j->i", R, R, w)


def refit_costs(pool: columns.ColumnPool, rows: Sequence[int], Ypre: np.ndarray, block: int, *,
                objective: str = "ss_res", weights: Optional[np.ndarray] = None,
                unit_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """``(len(rows), T // block)``: each group's cost on its whole-window split, refit on the periods outside each
    block and scaled to the whole window, without the covariate term (module docstring). ``Ypre`` and
    ``unit_weights`` are indexed by panel row, as :func:`.columns.score_columns` takes them."""
    Y = np.asarray(Ypre, dtype=float)[pool.unit_indices]
    T = Y.shape[1]
    block = check_block(block, T, objective)
    w = np.asarray(weights, dtype=float) if objective == "weighted" else None
    if w is None:
        A = Y - Y.mean(axis=1, keepdims=True)
    else:
        A = Y - (Y @ w / float(w.sum()))[:, None]
    u = np.ones(Y.shape[0]) if unit_weights is None else np.asarray(unit_weights, dtype=float)[pool.unit_indices]
    G, P = _gaps(pool, rows, A, u)
    B = T // block
    out = np.empty((G.shape[0], B))
    for b in range(B):
        keep = np.ones(T, dtype=bool)
        keep[b * block:(b + 1) * block] = False
        if objective == "r2":                      # a ratio, as split_cost scores it on the periods left
            s = _ssr(G[:, keep], None)
            moved = 0.25 * (s + _ssr(P[:, keep], None))    # the halves' average movement (columns, "The R^2 cost")
            out[:, b] = np.where(moved > _EPS, s / np.where(moved > _EPS, moved, 1.0), s)
        elif w is None:
            out[:, b] = _ssr(G[:, keep], None) * (T / keep.sum())
        else:
            wk = w[keep]
            Wk = float(wk.sum())
            out[:, b] = _ssr(G[:, keep], wk) * (float(w.sum()) / Wk) if Wk > 0.0 else np.nan
    return out


def swaps(rows: Sequence[int], n: int) -> np.ndarray:
    """``(N, 4)``: every two-market swap between two groups of a design, as rows of a complete pool of ``n``
    markets (:func:`.columns.column_index`): the two groups' rows before (``oi, oj``) and after (``ri, rj``). A swap
    keeps each group's size, so the rows are in any pool that holds the design's."""
    groups = [_members(int(r), n) for r in rows]
    out = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            for a in groups[i]:
                for b in groups[j]:
                    gi = sorted([x for x in groups[i] if x != a] + [b])
                    gj = sorted([x for x in groups[j] if x != b] + [a])
                    out.append((int(rows[i]), int(rows[j]), columns.column_index(gi, n),
                                columns.column_index(gj, n)))
    return np.asarray(out, dtype=np.int64).reshape(-1, 4)


def _members(row: int, n: int):
    """The group at ``row`` of a complete pool of ``n`` markets: the inverse of :func:`.columns.column_index`."""
    m = 2
    while row >= math.comb(n, m):
        row -= math.comb(n, m)
        m += 1
    out, x = [], 0
    for k in range(m, 0, -1):
        while math.comb(n - x - 1, k - 1) <= row:
            row -= math.comb(n - x - 1, k - 1)
            x += 1
        out.append(x)
        x += 1
    return out


def jackknife_se(d: np.ndarray):
    """The jackknife standard error of a statistic from its ``B`` leave-one-out recomputations, the last axis of
    ``d``: one per row of a two-dimensional ``d``."""
    d = np.asarray(d, dtype=float)
    B = d.shape[-1]
    return np.sqrt((B - 1) / B * ((d - d.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1))


def design_noise(pool: columns.ColumnPool, rows: Sequence[int], Ypre: np.ndarray, block: int, *,
                 objective: str = "ss_res", weights: Optional[np.ndarray] = None,
                 unit_weights: Optional[np.ndarray] = None) -> DesignNoise:
    """The noise of the design at ``rows`` of a complete ``pool`` (module docstring). ``Ypre``, ``weights`` and
    ``unit_weights`` are those the pool was scored with."""
    Y = np.asarray(Ypre)
    T = Y.shape[1]
    block = check_block(block, T, objective)
    if not pool.complete:
        raise ValueError("design_noise needs a complete pool, every group at its column_index row.")
    sw = swaps(rows, pool.unit_indices.size)
    B = T // block
    if sw.shape[0] == 0:
        return DesignNoise(math.nan, block, B, 0, 0)
    used, inv = np.unique(sw, return_inverse=True)
    inv = inv.reshape(sw.shape)
    R = refit_costs(pool, used, Y, block, objective=objective, weights=weights, unit_weights=unit_weights)
    D = pool.cost[sw[:, 2]] + pool.cost[sw[:, 3]] - pool.cost[sw[:, 0]] - pool.cost[sw[:, 1]]
    d = R[inv[:, 2]] + R[inv[:, 3]] - R[inv[:, 0]] - R[inv[:, 1]]
    se = jackknife_se(d)
    k = max(1, math.ceil(D.size / 10))
    near = np.argsort(np.abs(D), kind="stable")[:k]
    return DesignNoise(float(np.median(se[near])), block, B, int(D.size), k)
