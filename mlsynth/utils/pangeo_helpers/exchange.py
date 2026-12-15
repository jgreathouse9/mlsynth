"""Exchange dominance of group pairs, for the proof's tree (:mod:`.vtree`).

Two disjoint groups :math:`G` and :math:`H` of a pool are a dominated pair when another split of their union
:math:`U = G \\cup H` into two groups of the pool, :math:`G'` and :math:`H'`, costs less:
:math:`c(G') + c(H') < c(G) + c(H)`. Exchanging :math:`G` and :math:`H` for :math:`G'` and :math:`H'` in a design
leaves an exact cover of the same units by as many groups, at a lower cost, so no optimal design holds a dominated
pair, and the tree drops a child that forms one with a group of its path (:mod:`.vtree`, Exchange dominance, where
the argument that this keeps every answer is made with the tree's other rules).

Flags. :func:`partners` flags pairs among the in-budget pairs: disjoint pairs whose reduced costs' positive parts sum
below a cut (the path budget's threshold at the incumbent's target, module docstring of :mod:`.vtree`), the only pairs
that can sit on one path of the tree. A pair is flagged when another in-budget pair of the same union beats it with
certainty: the upper bound of the other pair's summed upper costs below the lower bound of this pair's summed lower
costs, each a rigorous bound on the exact sum of two numbers computed in floating point (:func:`.vtree._up`,
:func:`.vtree._low`). Each group's interval holds its exact cost (:class:`.columns.ColumnPool`), so a flagged pair is
dominated in exact arithmetic. Keeping the alternatives to in-budget pairs loses nothing the tree can use: a design
below the target holding :math:`G` and :math:`H`, exchanged for a cheaper :math:`G'` and :math:`H'`, is a design below
the target, and its groups pass the budget. So each union keeps its cheapest in-budget split, and every split dearer
with certainty is flagged.

The pairs of one union all have the union's lowest unit in one of their groups, the group whose lowest unit is the
union's. The flags are found one lowest unit at a time: each group with lowest unit u is paired with the groups whose
lowest unit is above u, in ascending order of reduced cost until the cut, and the pairs are bucketed by a hash of
their union and found in a table that stays in cache, one bucket at a time. The tables of one unit's pairs are
independent of the others'.

Estimate. Whether the flags pay depends on how many pairs they flag: on four 32-market GeoLift windows about half the
in-budget pairs are dominated, on seasonal panels a few percent, where a union is formed by one in-budget pair
almost always. :func:`estimate` draws pairs evenly over the pairs within the cut in ascending order of reduced cost,
keeps those in budget, and tests each by the groups with the union's lowest unit that fit inside the union, the rest
looked up by its mask. It returns the share of the drawn in-budget pairs that are dominated and an estimate of the
number of in-budget pairs, from which the tree decides whether to make the flags and when.

The compiled kernels are in :mod:`.vtree` (:func:`.vtree._xflag`, :func:`.vtree._xdraw`), since the tree calls them
while it runs; this module holds the functions that call them from Python and the results' types.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import vtree


@dataclass(frozen=True)
class Partners:
    """The flagged pairs of a pool, as each group's list of the groups it forms a flagged pair with.

    Attributes
    ----------
    ptr : np.ndarray
        int64, one more than the groups: group i's partners are ``idx[ptr[i]:ptr[i + 1]]``.
    idx : np.ndarray
        int32, the partners, ascending within each group's list; each flagged pair is in both groups' lists.
    pairs : int
        The in-budget pairs examined.
    unions : int
        Their distinct unions.
    dominated : int
        The pairs flagged.
    """

    ptr: np.ndarray
    idx: np.ndarray
    pairs: int
    unions: int
    dominated: int


@dataclass(frozen=True)
class Estimate:
    """The share of dominated pairs among pairs drawn evenly over the pairs within the cut.

    Attributes
    ----------
    drawn : int
        Pairs drawn, at most as many as asked for and as there are pairs within the cut (disjoint or not).
    in_budget : int
        The drawn pairs that are in budget: disjoint, with the reduced cost of the group with the higher lowest unit
        below the cut less the other's, as the flags take them.
    dominated : int
        Of those, the pairs another in-budget pair of the same union beats with certainty.
    pairs : float
        The in-budget pairs estimated: the pairs within the cut times the share of drawn pairs in budget.
    """

    drawn: int
    in_budget: int
    dominated: int
    pairs: float

    @property
    def share(self) -> float:
        """The dominated share of the drawn in-budget pairs; 0 when none was drawn."""
        return self.dominated / self.in_budget if self.in_budget else 0.0


def lowest_units(members: np.ndarray) -> np.ndarray:
    """Each group's lowest unit, from members padded with -1 (-1 for a group with no unit)."""
    mem = np.ascontiguousarray(members, dtype=np.int64)
    if mem.ndim != 2 or mem.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    return vtree._xlowest(mem)


def partners(masks, rcp, cost_lo, cost_up, lowest, n: int, cut: float) -> Partners:
    """The flagged pairs of the groups with mask rows ``masks`` (:func:`.vtree._group_masks`), reduced costs' positive
    parts ``rcp``, cost bounds ``cost_lo`` and ``cost_up``, and lowest units ``lowest`` (:func:`lowest_units`), over
    ``n`` units: among the disjoint pairs with ``rcp`` below ``cut`` less the other's (taken from the group with the
    lower lowest unit), each pair another such pair of its union beats with certainty (module docstring, Flags)."""
    gm = np.ascontiguousarray(masks, dtype=np.uint64)
    K = gm.shape[0]
    if K < 2:
        return Partners(np.zeros(K + 1, np.int64), np.zeros(0, np.int32), 0, 0, 0)
    pairs, unions, nd, di, dj = vtree._xflag(gm, np.ascontiguousarray(rcp, dtype=float),
                                             np.ascontiguousarray(cost_lo, dtype=float),
                                             np.ascontiguousarray(cost_up, dtype=float),
                                             np.ascontiguousarray(lowest, dtype=np.int64), int(n), float(cut))
    ptr, idx = vtree._xlists(K, di, dj)
    owner = np.repeat(np.arange(K), np.diff(ptr))
    return Partners(ptr, idx[np.lexsort((idx, owner))], int(pairs), int(unions), int(nd))


def estimate(masks, rcp, cost_lo, cost_up, lowest, n: int, cut: float, samples: int) -> Estimate:
    """The share of dominated pairs among at most ``samples`` pairs drawn evenly over the pairs within ``cut``, and
    the in-budget pairs estimated (module docstring, Estimate); the arguments as for :func:`partners`. Drawing as
    many pairs as there are within the cut draws each once."""
    gm = np.ascontiguousarray(masks, dtype=np.uint64)
    N, drawn, took, dom, _ = vtree._xdraw(gm, np.ascontiguousarray(rcp, dtype=float),
                                          np.ascontiguousarray(cost_lo, dtype=float),
                                          np.ascontiguousarray(cost_up, dtype=float),
                                          np.ascontiguousarray(lowest, dtype=np.int64), int(n), float(cut),
                                          int(samples))
    if took == 0:
        return Estimate(int(drawn), 0, 0, 0.0)
    return Estimate(int(drawn), int(took), int(dom), float(N) * int(took) / int(drawn))
