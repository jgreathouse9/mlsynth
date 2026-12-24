"""PANGEO's proof past the storage cap: the designs with a group above the cutoff, searched one band of reduced
costs at a time.

The streamed path (:mod:`.streamed`) stores the groups whose rigorous reduced cost at the root's duals is at most
:math:`w_0 = U - L`, with the cutoff U lowered until at most ``max_columns`` of them remain. A search of those
groups to its end settles the designs made of them and no other, so where U is below the design in hand the arm's
bound stops at U, whatever the tree could do (issue 1393: on two 89-market arms of 625 million groups, 24.8 and
34.4 million lie at or below the incumbent's threshold against a cap of 20 million, and the gaps reported, 0.69% and
3.6%, were the cap's). This module searches the designs the stored groups leave out, in cases that each fit the
cap.

The cases
---------
Write :math:`r_g` for a group's rigorous reduced cost at the root's duals and L for the root's bound. A design D
with at least k groups has a lower cost of at least :math:`L + \\sum_{g \\in D} \\max(r_g, 0)` (the Lagrangian
argument of :mod:`.columns`, with every dual feasibility error already inside L). Fix a target z and let
:math:`T = z - L`. A design below z then has :math:`\\sum_{g \\in D} \\max(r_g, 0) < T`, and its largest reduced
cost :math:`r_1` lies in exactly one of the ranges

.. math:: r_1 \\le w_0, \\qquad a_1 < r_1 \\le a_2, \\quad \\dots, \\quad a_{m-1} < r_1 \\le a_m,
          \\qquad w_0 = a_1 < \\dots < a_m,\\ a_m \\ge T.

The first range is the stored pool, which the caller has searched. In a range :math:`(a, b]` with
:math:`2a \\ge T`, the design's other groups have reduced costs that sum to less than
:math:`T - r_1 < T - a \\le a`, so each of them is at or below :math:`T - a` and none of them is in the range: the
design holds exactly one group of the band :math:`(a, b]`, and its others are stored groups at or below
:math:`T - a`.

That case is an exact cover over one more unit. Give every band group the extra unit :math:`u^*` and no other
group: a cover of the arm's units and :math:`u^*` by the case's groups holds exactly one band group, and the covers
are the case's designs, at the same costs. With the multiplier a on :math:`u^*` a band group's reduced cost is
:math:`r_g - a > 0`, the others' are unchanged, and the root bound of the case is :math:`L + a`: the tree starts a
closer to the target, with a pool of the groups at or below :math:`T - a` and the band's. :func:`.vtree.search`
searches it as it searches any pool (:func:`case`).

A band whose lower edge is below half the allowance can hold two groups of one design, and the argument above
fails. The stage therefore never targets more than :math:`L + 2 w_0` (:func:`first_target`): where the design in
hand costs more, the cases prove that no design costs less than :math:`L + 2 w_0`, which doubles the distance from
L that the cutoff alone proves, and a design found below that target becomes the target.

Edges and storage
-----------------
The groups between the cutoff's threshold and the target's are collected once, by the set join seeded with the
places of the groups the pool already holds (:func:`.set_join.collect`, ``seen``), so no stored group is scored
again (CLAUDE.md invariant 12); at most ``cap`` of them are held, and more than that ends the stage with nothing
collected. Each case takes the highest upper edge whose pool, the stored groups at or below :math:`T - a` and the
band's, holds at most ``cap`` groups (:func:`next_edge`). The base shrinks as a rises, so the bands widen. A design
a case finds lowers the target for the cases after it, which need then reach no higher than the new target's
threshold; the cases before it stand, since they were searched below a higher target.

Rounding
--------
The band a group belongs to is read from one number, the reduced cost the pass's kernel gives it, which is the same
double in the pool and in the store. Thresholds are rounded up, so a base holds at least the groups the argument
needs. A band group's shifted reduced cost is ``r - a`` rounded to nearest and then one step down, at most the
exact difference, and never negative because r > a makes the exact difference positive. The case's base bound is
L + a in exact rational arithmetic rounded down. The pair is the path budget :func:`.vtree.search` takes, which
trusts it to be a lower bound.

What the stage returns
----------------------
:class:`BandProof`. Its ``lower`` and ``reach`` state what was proved: every design of the arm whose largest
reduced cost is above :math:`w_0` and at most ``reach`` has a lower cost of at least ``lower``; a design whose
largest reduced cost is above ``reach`` has a lower cost above L + ``reach``. ``closed`` says the cases reached the
threshold of the design returned or handed in, so with the caller's search of the pool that design is the arm's
optimum.

Measured on the two 89-market arms above with the prototype of this module (issue 1393; one thread): one case of
5,418,323 groups and 10 nodes in 4 s, and two cases of 20,000,000 and 14,360,594 groups, 243 and 288 nodes, in 227 s
and 113 s. Both ended with no design below the incumbent, which is then optimal.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError
from . import columns, set_join, vtree
from .columns import ColumnPool, RootLP, _down, _up

logger = logging.getLogger(__name__)


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so
    the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # pragma: no cover - pytest's caplog installs a handler
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)


class BandProof(NamedTuple):
    """What the cases past the cutoff proved (:func:`prove`).

    ``status`` is ``"proved"`` when every case to the target's threshold was searched to its end; ``"node_limit"``
    when the nodes or the group visits ran out first; ``"no_room"`` when the stored groups a case needs leave no
    room under the cap for a band; ``"not_collected"`` when the groups past the cutoff were not collected (no set
    join for the arm's objective, or more of them than the cap); ``"off"`` when the cutoff's threshold already
    reaches the target's, or is not above zero.

    ``reach`` is the reduced cost up to which the cases were searched to their end (the cutoff's threshold when
    none was), ``target`` the bound a design had to beat in the last case, and ``lower`` the least lower cost a
    design in a searched case can have (``inf`` when no case was searched). ``closed`` is True when the status is
    ``"proved"`` and the target was the bound of the design handed in or of one found here: no design of the arm
    with a group past the cutoff then beats that design.

    ``chosen`` is the design found, as :meth:`.columns.ColumnPool.candidates` gives one, with ``upper`` its rigorous
    upper bound and ``cost`` its computed cost; all three are None when no case found a design below the target.
    ``cases`` counts the cases searched to their end, ``groups`` the groups collected past the cutoff, ``nodes``
    the groups the cases' trees placed and ``work`` their group visits, each case's own groups counted once as it
    is built."""

    status: str
    closed: bool
    target: float
    reach: float
    lower: float
    chosen: Optional[List[dict]]
    upper: Optional[Fraction]
    cost: Optional[float]
    cases: int
    groups: int
    nodes: int
    work: int


@dataclass(frozen=True)
class CasePool:
    """A case's groups as :func:`.vtree.search` reads a pool: the units (the arm's and the extra one), the members
    (ascending positions padded with -1) and the rigorous bounds on each group's cost."""

    unit_indices: np.ndarray
    members: np.ndarray
    cost_lo: np.ndarray
    cost_up: np.ndarray

    def __len__(self) -> int:
        return int(self.cost_lo.size)


def first_target(L: float, w0: float, upper: Fraction) -> Tuple[float, bool]:
    """The bound the first case's designs must beat, and whether it is the design's own: ``upper`` rounded up
    where that is at most L + 2 ``w0``, else L + 2 ``w0`` rounded down. Either way the target's allowance above L
    is at most 2 ``w0`` in exact arithmetic, so every band's lower edge, ``w0`` or more, is at least half of it
    (module docstring)."""
    own = _up(Fraction(upper))
    most = _down(Fraction(L) + 2 * Fraction(w0))
    return (own, True) if own <= most else (most, False)


def next_edge(store_rc: np.ndarray, a: float, top: float, room: int) -> Optional[float]:
    """The upper edge of the case above ``a``: ``top`` when the groups of ``store_rc`` (ascending reduced costs, none
    above ``top``) in (a, top] number at most ``room``; else the largest reduced cost b among them with at most
    ``room`` groups in (a, b], so that the next distinct value would not fit; None when ``room`` is less than one
    or more groups share the lowest value above ``a`` than fit."""
    i0 = int(np.searchsorted(store_rc, a, "right"))
    if store_rc.size - i0 <= room:
        return float(top)
    if room < 1:
        return None
    j = int(np.searchsorted(store_rc, store_rc[i0 + room], "left"))      # the rows below the first that does not fit
    return float(store_rc[j - 1]) if j > i0 else None


def case(pool: ColumnPool, sroot: RootLP, store, root: RootLP, a: float, base_thr: float, i0: int, i1: int):
    """The pool, root and path budget of the case whose band is the rows ``i0`` to ``i1`` of ``store`` (a
    collection as :func:`.set_join.collect` returns one, in ascending order of reduced cost; the rows' reduced
    costs are above ``a``), with the rows of ``pool`` it takes: those of reduced cost at most ``base_thr``, in the
    pool's order, followed by the band's.

    The members gain one column. A band group holds the extra unit, position n, after its last member, so its row
    stays ascending; no other group holds it. The root is ``root``'s duals with the multiplier ``a`` on the extra
    unit. The budget is each stored group's reduced cost, each band group's less ``a`` rounded down, and the base
    L + ``a`` rounded down (module docstring, "Rounding")."""
    n = int(pool.unit_indices.size)
    base = np.flatnonzero(sroot.reduced_costs <= base_thr)
    nb, nband, w = int(base.size), int(i1 - i0), int(pool.members.shape[1])
    members = np.full((nb + nband, w + 1), -1, np.int32)
    members[:nb, :w] = pool.members[base]
    band = store[0][i0:i1]
    members[nb:, :w] = band
    members[nb + np.arange(nband), (band >= 0).sum(axis=1)] = n
    r = np.empty(nb + nband)
    r[:nb] = sroot.reduced_costs[base]
    r[nb:] = np.nextafter(store[6][i0:i1] - float(a), -np.inf)
    lo = np.concatenate([pool.cost_lo[base], store[2][i0:i1]])
    up = np.concatenate([pool.cost_up[base], store[3][i0:i1]])
    bound = _down(Fraction(float(root.bound)) + Fraction(float(a)))
    croot = RootLP(np.append(np.asarray(root.pi, dtype=float), float(a)), root.sigma, r, bound, bound, 0,
                   nb + nband)
    return CasePool(np.arange(n + 1), members, lo, up), croot, (r, bound), base


def _count(name: str, value, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < least:
        raise MlsynthConfigError(f"{name} must be an integer of at least {least}; got {value!r}.")
    return int(value)


def _design(pool: ColumnPool, store, scorer, base: np.ndarray, i0: int, rows: np.ndarray):
    """A case's design, given as rows of its pool: the candidates, their rigorous upper bound and computed cost."""
    nb = int(base.size)
    low = base[rows[rows < nb]]
    high = i0 + (rows[rows >= nb] - nb)
    one = ColumnPool(scorer.unit_indices, store[0][high], store[1][high],
                     columns._split_shape(store[0][high], store[4][high], scorer.max_size), False, store[2][high],
                     store[3][high])
    upper = sum((Fraction(float(x)) for x in np.concatenate([pool.cost_up[low], store[3][high]])), Fraction(0))
    cost = math.fsum(float(x) for x in np.concatenate([pool.cost[low], store[1][high]]))
    return pool.candidates(low) + one.candidates(), upper, cost


def prove(scorer, root: RootLP, pool: ColumnPool, sroot: RootLP, k: int, upper: Fraction, w0: float, cap: int,
          node_limit: int, work_limit: Optional[int] = None, threads: Optional[int] = None, progress=None,
          verbose: bool = False) -> BandProof:
    """Search the designs with a group past the cutoff for one below ``upper`` (module docstring).

    ``pool`` and ``sroot`` are the survivors at the threshold ``w0`` and the root restricted to them
    (:func:`.streamed.survivors` at ``root``'s duals on ``scorer``), and ``upper`` is a bound no design made of the
    pool's groups alone is below: the caller's search of the pool has ended. A pool that is not the survivors' (no
    places, or a group above ``w0``) is refused, since the cases take the groups below a band from it; that no
    design of it beats ``upper`` is the caller's to have proved.

    ``cap`` bounds the groups collected past the cutoff and each case's pool. ``node_limit`` and ``work_limit``
    (None for no work limit) are shared by the cases in turn: each is given what the ones before left, and a case's
    own groups count as that many visits when it is built, so a work limit also bounds the cases built. With no
    node or no group visit to spend, nothing is collected and the status is ``"node_limit"``. ``threads``
    and ``progress`` go to each case's tree (:func:`.vtree.search`). ``verbose`` (off by default, when nothing is
    emitted) logs the collection (the set join's walk, through its own logger), then one line a case as its search
    ends, then the outcome."""
    cap = _count("cap", cap, 1)
    nodes_left = _count("node_limit", node_limit, 0)
    work_left = vtree.check_work_limit("work_limit", work_limit)
    threads = vtree.check_threads("threads", threads)
    w0 = float(w0)
    if math.isnan(w0) or w0 == math.inf:
        raise MlsynthConfigError(f"The cutoff's threshold must be a number or -inf; got {w0!r}.")
    if pool.full_rows is None or len(pool) != np.asarray(sroot.reduced_costs).size or (
            len(pool) and float(np.max(sroot.reduced_costs)) > w0):
        raise MlsynthConfigError("The band cases need the survivors at the cutoff's threshold and their reduced "
                                 "costs: a pool with its places whose groups are all at or below that threshold.")
    if verbose:
        _ensure_handler()
    t0 = time.perf_counter()
    upper = Fraction(upper)
    L = Fraction(float(root.bound))

    def done(status, closed, target, reach, lower, found, cases, groups, nodes, work):
        if verbose:
            logger.info("bands: %s, %d cases, reach %.10g of %.10g, target %.10g, %d nodes, %d group visits, %.2f s",
                        status, cases, reach, _up(Fraction(target) - L), target, nodes, work,
                        time.perf_counter() - t0)
        chosen, up, cost = found if found is not None else (None, None, None)
        return BandProof(status, closed, float(target), float(reach), float(lower), chosen, up, cost, int(cases),
                         int(groups), int(nodes), int(work))

    if w0 == -math.inf:
        return done("off", False, _up(upper), w0, math.inf, None, 0, 0, 0, 0)
    target, own = first_target(float(root.bound), w0, upper)
    top = _up(Fraction(target) - L)
    if top <= w0:
        return done("off", False, target, w0, math.inf, None, 0, 0, 0, 0)
    if nodes_left < 1 or (work_left is not None and work_left < 1):
        return done("node_limit", False, target, w0, math.inf, None, 0, 0, 0, 0)
    geo = scorer.join()
    store = None
    if geo is not None:
        try:
            store = set_join.collect(geo, scorer, root.pi, root.sigma, top, limit=cap, verbose=verbose,
                                     seen=pool.full_rows)
        finally:
            geo.release()
    if store is None:
        if verbose:
            logger.info("bands: the groups past the cutoff are not collected: %s",
                        "the set join does not apply to this arm" if geo is None else
                        f"more than {cap} of them at or below the target's threshold {top:.10g}")
        return done("not_collected", False, target, w0, math.inf, None, 0, 0, 0, 0)
    order = np.argsort(store[6], kind="stable")
    store = tuple(x[order] for x in store)
    rcs = store[6]
    groups = int(rcs.size - np.searchsorted(rcs, w0, "right"))
    pool_rc = np.sort(np.asarray(sroot.reduced_costs, dtype=float))
    if verbose:
        logger.info("bands: target %.10g%s, reduced costs (%.10g, %.10g]; %d groups past the cutoff, %d stored at "
                    "or below it, cap %d, %.2f s", target, "" if own else f" of the design's {float(upper):.10g}",
                    w0, top, groups, len(pool), cap, time.perf_counter() - t0)
    a, lower, found, cases, nodes, work, status = w0, math.inf, None, 0, 0, 0, "proved"
    while a < top:
        i0 = int(np.searchsorted(rcs, a, "right"))
        i1 = int(np.searchsorted(rcs, top, "right"))
        if i1 == i0:                                        # no group between a and the target's threshold
            a = top
            break
        base_thr = _up(Fraction(target) - L - Fraction(a))
        room = cap - int(np.searchsorted(pool_rc, base_thr, "right"))
        b = next_edge(rcs[:i1], a, top, room)
        if b is None:
            status = "no_room"
            break
        i1 = int(np.searchsorted(rcs, b, "right"))
        size = cap - room + (i1 - i0)
        if nodes_left < 1 or (work_left is not None and work_left <= size):
            status = "node_limit"
            break
        t1 = time.perf_counter()
        cpool, croot, budget, base = case(pool, sroot, store, root, a, base_thr, i0, i1)
        if work_left is not None:
            work_left -= size
        work += size
        res = vtree.search(cpool, croot, np.arange(size), k, target, nodes_left, progress=progress,
                           work_limit=work_left, threads=threads, budget=budget)
        nodes_left -= int(res.nodes)
        nodes += int(res.nodes)
        work += int(res.work)
        if work_left is not None:
            work_left -= int(res.work)
        if res.rows.size:
            found = _design(pool, store, scorer, base, i0, np.asarray(res.rows, dtype=np.int64))
            target, own = float(res.upper), True
            top = min(top, _up(Fraction(target) - L))
        if verbose:
            logger.info("band case %d: reduced costs (%.10g, %.10g], %d groups (%d at or below %.10g and %d in the "
                        "band), root gap %.6g: %s, %d nodes, %d group visits, %s, %.2f s", cases + 1, a, b, size,
                        size - (i1 - i0), base_thr, i1 - i0, float(Fraction(target) - L - Fraction(a)), res.status,
                        res.nodes, res.work, f"design found at {res.upper:.10g}" if res.rows.size else
                        f"no design below {target:.10g}", time.perf_counter() - t1)
        del cpool, croot, budget, base
        if res.status != "proved":
            status = "node_limit"
            break
        lower = min(lower, float(res.lower))
        cases += 1
        a = b
    return done(status, status == "proved" and own, target, a, lower, found, cases, groups, nodes, work)
