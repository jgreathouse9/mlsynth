"""MAREX's exact backend above the candidate limit: a certified branch and bound.

The exact backend prices every admissible treated set of a cluster
(:func:`~mlsynth.utils.marex_helpers.exact.search_cluster`). Above
``CANDIDATE_LIMIT`` sets that stops being affordable, and the standard,
penalized and unit-penalized designs are searched here instead. The search
returns the same optimum, and a certificate of it.

Nodes. A node fixes some markets into the treated set (``I``), some out of it
(``O``), and leaves the rest free (``F``); its subtree is every admissible
treated set of size ``m`` that contains ``I`` and avoids ``O``. A node is either
priced set by set, exactly as the enumeration prices a cluster, or bounded and
split on one free market into a child that includes it and one that excludes
it. It is bounded only when pricing its subtree would cost more than the bound
(:data:`PRICE_SECONDS` per set against :func:`lift_seconds`); the costs decide
where the search spends time, never what it proves.

The bound (:func:`node_bound`). Below any node,

    f(S) = min ||B w||^2 + a'w  +  min ||B v||^2 + b'v,

with ``B`` the centred markets, ``w`` on the simplex over ``S`` and ``v`` over
the controls. A bound over the subtree must see the products ``w w'``: the
point that spreads the weights evenly over every market is an average of
designs and scores exactly zero, since the centred markets sum to zero. The
persp+N relaxation keeps one semidefinite block per side,
``M = [[1, x'], [x, X]] >= 0`` with ``x`` the side's weights on the markets it
can use, and adds

- ``X >= 0`` entrywise and ``X 1 = x``, ``1'x = 1``: the products of
  ``x >= 0`` and of the simplex;
- for every free market, the perspective ``X_jj z_j >= x_j^2`` as the 2x2 block
  ``[[z_j, x_j], [x_j, X_jj]] >= 0`` (``1 - z_j`` on the control side) and
  ``x_j <= z_j``, with ``0 <= z <= 1`` and ``sum_F z = m - |I|``.

Every constraint holds at ``X = x x'`` for a design, so the relaxation's
minimum is a lower bound on the subtree. The semidefinite block with the
perspective blocks is the form of Dong, Chen and Linderoth, eq. (24) of Wei,
Gómez and Küçükyavuz (2022), and, with ``X 1 = x``, the primal of the
best-diagonal program of Zheng, Sun and Li (2014); the perspective is that of
Frangioni and Gentile (2006) and Günlük and Linderoth (2010). ``X >= 0`` is the
entrywise half of the doubly nonnegative relaxation of Burer's (2009)
completely positive form, which those forms lack and which carries most of the
bound. The indicators never enter a semidefinite block, so each block has one
row more than the markets its side can use. The study behind the choice is
``benchmarks/studies/marex_bnb``.

One block when two will not fit. The two fits share nothing once ``S`` is
named, and a design's controls lie inside ``O + F``, where a fit is no worse
than over any subset, so

    min over the subtree of f  >=  min over the subtree of g  +  h(O + F):

the treated block's bound plus the control floor, certified like a fitted set
(:func:`certified_control_floor`), is also a bound. It is weaker, by one to two
points of the optimum at the root, and needs about half the memory, so the
search uses it at a node whose two blocks would not fit in ``MEMORY_SHARE`` of
the memory, where it would otherwise refuse. Measured with either form at every
node, every search closed on the same design: the one block lost twice the time
on GeoLift with ten of forty markets treated, tied at forty to fifty markets
elsewhere, and won by a factor of 3.8 at eighty.

The certificate of a bound. The solver's multipliers are read, clipped to their
signs (each 2x2 multiplier made semidefinite by :func:`_psd2`), and the
Lagrangian they define is assembled in exact arithmetic from the exact Gram
matrix of the data. It is linear in the lifted variables, ``const + <S, M> +
c'z``. A design has ``tr M = 1 + |x|^2 <= 2`` per side and ``z`` in
``{0 <= z <= 1, sum z = r}``, so

    f(S) >= const + 2 min(0, lambda_min(S)) per side + (the r smallest c_j),

with ``lambda_min`` bounded below exactly by :func:`lambda_min_lower`. This is
the rigorous bound of Jansson, Chaykin and Keil (2007) for semidefinite
programs, with exact arithmetic in place of their interval arithmetic: any
multipliers give a valid bound, and accurate ones a tight one. A node whose
solve fails keeps the bound it had: its parent's, or the monotone bound
``g(I | F) + h(O | F)`` (a fit over more markets is no worse), certified the
same way as a fitted set.

Pricing and the certificate of the search. A subtree priced set by set uses the
certificate's own machinery (:class:`~mlsynth.utils.marex_helpers.certify.ExactData`):
each set's treated fit is bounded below in floating point with its rounding
bounded, plus the control fit over every market the subtree's controls can use.
A set whose bound is under the incumbent is fitted, and its objective
bracketed exactly. Everything the search discards is discarded on a certified
lower bound above a certified upper bound, so the search is exact and its
certificate comes with it: ``lower <= f* <= f(design) <= upper``, with the sets
whose exact lower bound does not clear ``upper`` listed as unresolved, as
:func:`~mlsynth.utils.marex_helpers.certify.certify_cluster` lists them.

The work limit. The search charges its work in the cost model's seconds: a
set priced at ``price_seconds``, a bound at ``lift_seconds(k)``. It does not
start a pricing or a bound that would take its work past ``work_limit``. A
search stopped there returns the best design it found, and its certificate's
lower bound is the least of the bounds of the nodes it left open, so the
certificate still brackets the optimum; ``open`` counts those nodes, and a
search with none open has proved its design optimal. Only a search stopped
before it found any design raises.

Memory. An interior-point solver carries, for a semidefinite block of order
``s``, a dense scaling block of ``(s (s + 1) / 2)^2`` entries (Goulart and Chen,
Clarabel, sec. 2.5; Todd 2001, Theorem 5.3), so a bound's memory grows as the fourth power of the markets on a
side (:func:`lift_bytes`, fitted to Clarabel), and the work limit, which charges a
bound when it is started, cannot stop one that never returns. Before each bound
the search estimates both blocks, and the treated block alone when they exceed
``MEMORY_SHARE`` of the memory the process may use (:func:`available_memory`); it
raises only if that one block does too. A child uses fewer markets than its
parent, so in practice only the root is refused, before any work is done.

The loop. The queue, the work's ledger and the handling of the limit are the
loop SYNDES's searches use too (:mod:`~mlsynth.utils.search_skeleton`, #846):
this module hands it the plan for a node, the pricing and the bound. Equal keys
go to the node pushed first, and the limit is read before each charge.

Restrictions. Forced and forbidden units start the root's ``I`` and ``O``;
stratum quotas and forced units decide how many sets a node holds
(:func:`~mlsynth.utils.marex_helpers.exact.count_candidates`, which drops a node
with none); a market included at a node sends its conflict partners out of the
treated set; and every set priced passes the cluster's filter. Donor exclusions
shrink a design's control pool, which can only raise its control fit, so every
bound stays valid without them, and every fitted set's controls honour them.

What this does not search. The weakly-targeted design couples the two fits
through the synthetic treated unit, and the bound above splits them, so above
the limit that design is still refused.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthEstimationError
from ..search_skeleton import (Bound, Deferred, Ledger, NodeQueue, Price,
                               cheaper_to_price, check_work_limit, run)
from ..syndes_helpers.exact import SubsetFilter
from . import dualbound
from .certify import ClusterCertificate, Dyadic, ExactData, round_down, round_up
from .exact import (ClusterDesign, SearchNotClosed, _TopK, _chunks,
                    count_candidates, side_fit)
from .formulation import carries_weight

#: Seconds to price one treated set; with :func:`lift_seconds` it decides where
#: the search spends time, never what it proves.
PRICE_SECONDS = 1e-6

#: The work a search may do, in the cost model's seconds, before it stops and
#: returns its best design with the bracket it reached. Every search the docs
#: report closes well inside it: Walmart with eight treated does 145 seconds of
#: it, and the BLS panel with 80 markets and six treated
#: (``benchmarks/studies/bnb_scale``) at most about 450 (11 bounds and 169
#: million sets).
WORK_LIMIT = 600.0

#: The solver of the persp+N relaxation.
SOLVER = "CLARABEL"

logger = logging.getLogger(__name__)

#: Above this many markets on a node's larger side, the node's persp+N bound is
#: found by its regularized dual (:mod:`~mlsynth.utils.marex_helpers.dualbound`)
#: instead of Clarabel. One root bound on the 30-city panel of
#: ``benchmarks/studies/marex_bnb`` took Clarabel 11.9 s at 54 markets and
#: 27.2 s at 60, and the dual 17.6 s and 19.7 s; past 60 Clarabel's cost grows
#: about as ``k^5`` (103 s at 80, more than 16 minutes at 120) and the dual's
#: about as ``k^2`` (30 s at 80, 59 s at 120). A child the dual bounds starts
#: from its parent's multipliers at about a quarter of that.
DUAL_ABOVE = 56

#: The parents' multipliers kept for their children's warm starts: twice this
#: many entries, one per child, the oldest dropped first. A child whose parent's
#: were dropped starts cold.
STARTS_KEPT = 64


def larger_side(I: Sequence[int], O: Sequence[int], F: Sequence[int]) -> int:
    """The markets on a node's larger side, ``n - min(|I|, |O|)``: what decides
    between Clarabel and the dual."""
    return max(len(I) + len(F), len(O) + len(F))


def dual_seconds(k: int, warm: bool) -> float:
    """Seconds for one bound by the regularized dual over ``k`` markets.

    Fitted to the root bounds of the 30-city panel at 40 to 120 markets (11.9,
    14.3, 17.6, 19.7, 30.4 and 58.8 s at 40, 48, 54, 60, 80 and 120), within 6%
    of each; a warm start costs a quarter (14.2 s against 58.7 s at 120).
    """
    cold = 6.0 + (k / 16.5) ** 2
    return cold / 4.0 if warm else cold


def lift_seconds(k: int) -> float:
    """Seconds for one persp+N bound whose treated side uses ``k`` markets.

    About a second to build the problem and a cubic term in the block size,
    fitted to Clarabel on GeoLift's 40 markets.
    """
    return 1.0 + 3.0 * (k / 40.0) ** 3


#: Peak bytes of one persp+N bound per entry of its block's scaling matrix, and
#: the fixed part. An interior-point method carries, for a semidefinite block of
#: order ``s``, a dense scaling block of ``(s (s + 1) / 2)^2`` entries in the
#: system it factors each step (Goulart and Chen, Clarabel, sec. 2.5; the Schur
#: complement of Todd 2001, Theorem 5.3), so a side using ``k`` markets, a
#: block of order ``k + 1``, holds ``((k + 1) (k + 2) / 2)^2`` of them. Clarabel
#: fixes the factor's sparsity before its first factorization (sec. 3.3), so the
#: peak is set by the problem's size and an estimate made before launch can be
#: trusted. Fitted to one root bound of Clarabel through CVXPY, measured in a
#: fresh process: on the treated block alone, 61, 129, 219, 393 and 642 MB at
#: 40, 50, 60, 70 and 80 markets (59.2 bytes an entry and 19 MB fixed by least
#: squares), and on both blocks 112, 220, 483 and 859 MB at 40, 50, 60 and 70;
#: the rounded constants are within 7% of each. At 150 markets that is about
#: 15 GB on both blocks and 7.4 GB on one; at 210, about 56 and 28.
LIFT_BYTES_PER_ENTRY = 60.0
LIFT_BASE_BYTES = 20 * 2 ** 20

#: The share of the memory available to the process (:func:`available_memory`)
#: one bound may take; the rest is left for the search, the data and the system.
MEMORY_SHARE = 0.75

#: Where Linux states the memory limit of the process's control group: cgroup v2,
#: then v1. ``max`` (v2) and v1's near-``2**63`` value mean no limit.
CGROUP_LIMIT_FILES = ("/sys/fs/cgroup/memory.max",
                      "/sys/fs/cgroup/memory/memory.limit_in_bytes")


def lift_bytes(k_treated: int, k_control: Optional[int] = None) -> float:
    """Peak bytes of one persp+N bound whose treated side uses ``k_treated``
    markets and, with its control block, whose control side uses ``k_control``."""
    sides = (k_treated,) if k_control is None else (k_treated, k_control)
    entries = sum(((k + 1) * (k + 2) / 2) ** 2 for k in sides)
    return LIFT_BASE_BYTES + LIFT_BYTES_PER_ENTRY * entries


def _physical_memory() -> Optional[int]:
    """The machine's physical memory in bytes, or ``None`` where the system does
    not report it."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):  # pragma: no cover - platform without sysconf
        return None


def available_memory() -> Optional[int]:
    """The memory this process may use, in bytes: the tightest of its control
    group's limit and the machine's physical memory, or ``None`` when neither is
    known."""
    limits = []
    physical = _physical_memory()
    if physical is not None:
        limits.append(physical)
    for path in CGROUP_LIMIT_FILES:
        try:
            with open(path) as fh:
                text = fh.read().strip()
        except OSError:
            continue
        if text.isdigit():
            limits.append(int(text))
    return min(limits) if limits else None


def check_memory(need: float, n_markets: int,
                 available: Optional[float] = None) -> None:
    """Refuse a bound that needs more than ``MEMORY_SHARE`` of the memory available.

    Raises
    ------
    MlsynthConfigError
        Naming the bound's estimate, the share it may take, and the remedies.
    """
    if available is None:
        return
    allowed = MEMORY_SHARE * available
    if need > allowed:
        raise MlsynthConfigError(
            f"MAREX exact search: one bound of the branch and bound over {n_markets} "
            f"markets needs about {need / 2 ** 30:.1f} GB, above the "
            f"{allowed / 2 ** 30:.1f} GB this process may give it, and its memory "
            "grows as the fourth power of the markets. Search fewer markets at once: "
            "split the design into clusters (cluster=...), restrict the markets that "
            "can be treated, or use a machine with more memory.")


# ----------------------------------------------------------------------
# exact linear algebra
# ----------------------------------------------------------------------


def _float(D: Dyadic) -> np.ndarray:
    """The dyadic matrix ``D`` rounded to doubles; past the largest double,
    an infinity."""
    scale = 1 << D.e

    def one(x: int) -> float:
        try:
            return float(Fraction(int(x), scale))
        except OverflowError:
            return math.inf if int(x) > 0 else -math.inf
    flat = [one(x) for x in D.N.ravel()]
    return np.array(flat, dtype=float).reshape(D.N.shape)


def _from_fractions(rows: Sequence[Sequence[Fraction]]) -> Dyadic:
    """The matrix of rationals ``rows``, every one a dyadic rational, exactly."""
    flat = [q for row in rows for q in row]
    e = max((q.denominator.bit_length() - 1 for q in flat), default=0)
    N = np.array([int(q.numerator) << (e - (q.denominator.bit_length() - 1))
                  for q in flat], dtype=object)
    return Dyadic(N.reshape(len(rows), len(rows[0])), e)


def lambda_min_lower(D: Dyadic, tries: int = 40) -> Optional[Fraction]:
    """An exact lower bound on the smallest eigenvalue of the symmetric ``D``.

    A floating-point Cholesky factor ``L`` of ``D - sigma I``, with ``sigma``
    just under the floating-point smallest eigenvalue, is exact as a dyadic
    matrix, so the residual ``R = D - sigma I - L L'`` is computed exactly. Then
    ``lambda_min(D) >= sigma + lambda_min(R) >= sigma - max_i sum_j |R_ij|`` by
    Weyl's and Gershgorin's theorems, whatever rounding produced ``L``. Returns
    ``None`` when no factor is found.
    """
    S = _float(D)
    k = S.shape[0]
    if not np.all(np.isfinite(S)):
        return None
    lam = float(np.linalg.eigvalsh(S)[0])
    size = float(np.abs(S).sum(axis=1).max()) or 1.0
    step = max(abs(lam) * 1e-12, 64 * k * np.finfo(float).eps * size)
    for _ in range(tries):
        sigma = lam - step
        try:
            L = np.linalg.cholesky(S - sigma * np.eye(k))
        except np.linalg.LinAlgError:
            step *= 4.0
            continue
        Ld = Dyadic.of(L)
        R = D - Dyadic.of(sigma * np.eye(k)) - Ld @ Ld.T
        row = max(sum(abs(int(v)) for v in R.N[i]) for i in range(k))
        return Fraction(sigma) - Fraction(row, 1 << R.e)
    return None


def _psd2(L: np.ndarray) -> Tuple[float, float, float]:
    """A 2x2 symmetric matrix made positive semidefinite: the diagonal clipped
    at zero and the off-diagonal shrunk. Any semidefinite multiplier keeps the
    certificate valid.

    ``b^2 <= a c`` is checked in exact arithmetic: ``b`` is clipped to
    ``sqrt(a) sqrt(c)`` and moved toward zero the few units in the last place
    that rounding can put it over. The two square roots are taken apart because
    the product ``a c`` can be subnormal, where it carries too few digits for
    its square root to land within a few units of the bound. Should the few
    units not suffice, ``b = 0`` is semidefinite.
    """
    a = max(float(L[0, 0]), 0.0)
    b = float(L[0, 1] + L[1, 0]) / 2.0
    c = max(float(L[1, 1]), 0.0)
    if Fraction(b) ** 2 <= Fraction(a) * Fraction(c):
        return a, b, c
    b = math.copysign(math.sqrt(a) * math.sqrt(c), b)
    for _ in range(8):
        if Fraction(b) ** 2 <= Fraction(a) * Fraction(c):
            return a, b, c
        b = math.nextafter(b, 0.0)
    return a, 0.0, c   # pragma: no cover - sqrt(a) sqrt(c) is within 3 units


# ----------------------------------------------------------------------
# the node bound
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class NodeBound:
    """A node's certified persp+N bound.

    ``lower`` is an exact lower bound on the objective of every design in the
    node's subtree, ``relaxation`` the solver's value of the relaxation and
    ``z`` its indicators on the free markets. All three are ``None`` when the
    solve or its certificate failed.
    """

    lower: Optional[Fraction]
    relaxation: Optional[float]
    z: Optional[Dict[int, float]]


_UNBOUNDED = NodeBound(lower=None, relaxation=None, z=None)


class _Side:
    """One side's semidefinite block and the constraints whose multipliers
    certify it."""

    def __init__(self, cp, U: List[int], z, pos: Dict[int, int], control: bool):
        k = len(U)
        self.U, self.k, self.control = U, k, control
        self.M = cp.Variable((k + 1, k + 1), symmetric=True)
        x, X = self.M[0, 1:], self.M[1:, 1:]
        self.c00 = self.M[0, 0] == 1
        self.cnn = X >= 0
        self.csum = cp.sum(x) == 1
        self.crow = X @ np.ones(k) == x
        self.free = [(i, pos[j]) for i, j in enumerate(U) if j in pos]
        self.clin, self.cper = [], []
        for i, f in self.free:
            ind = (1 - z[f]) if control else z[f]
            self.clin.append(ind - x[i] >= 0)
            self.cper.append(cp.bmat([
                [cp.reshape(ind, (1, 1)), cp.reshape(x[i], (1, 1))],
                [cp.reshape(x[i], (1, 1)), cp.reshape(X[i, i], (1, 1))]]) >> 0)
        self.constraints = ([self.M >> 0, self.c00, self.cnn, self.csum,
                             self.crow] + self.clin + self.cper)


def _duals_finite(sides: List[_Side]) -> bool:
    for s in sides:
        for con in [s.c00, s.cnn, s.csum, s.crow] + s.clin + s.cper:
            d = con.dual_value
            if d is None or not np.all(np.isfinite(np.asarray(d, dtype=float))):
                return False
    return True


@dataclass(frozen=True)
class _SideDuals:
    """One side's multipliers, as a solver returned them, and what they price.

    ``U`` are the markets the side can use, ``free`` the pairs ``(i, f)`` of a
    position in ``U`` and the market's position among the free markets,
    ``control`` whether the side's indicator is ``1 - z``, and ``lin`` its
    penalty vector over the cluster. ``y0``, ``alpha``, ``beta``, ``H``, ``mu``
    and ``Lam`` multiply ``M_00 = 1``, ``1'x = 1``, ``X 1 = x``, ``X >= 0``,
    ``ind_j - x_j >= 0`` and the 2x2 perspective blocks; any values will do.
    """

    U: List[int]
    free: List[Tuple[int, int]]
    control: bool
    lin: Optional[np.ndarray]
    y0: float
    alpha: float
    beta: np.ndarray
    H: np.ndarray
    mu: List[float]
    Lam: List[np.ndarray]


def _certificate(G: Dyadic, scale: Fraction, r: int, n_free: int,
                 sides: Sequence[_SideDuals]) -> Optional[Fraction]:
    """A lower bound on every design of a node, from any multipliers.

    Each multiplier is first made to have its constraint's sign (``H``, ``mu``
    clipped at zero, each 2x2 block made semidefinite), so every subtracted term
    is zero or positive at a design; the Lagrangian is then linear in the lifted
    variables, ``const + <S, M> + c'z`` per side in units of ``scale``, and is
    bounded below over the designs exactly. ``None`` when a smallest eigenvalue
    could not be bounded.
    """
    const = Fraction(0)
    cz = [Fraction(0)] * n_free
    for s in sides:
        U = s.U
        k = len(U)
        H = np.clip((s.H + s.H.T) / 2.0, 0.0, None)
        H = np.triu(H) + np.triu(H, 1).T
        const += Fraction(s.y0) + Fraction(s.alpha)
        S = [[Fraction(0)] * (k + 1) for _ in range(k + 1)]
        S[0][0] = -Fraction(s.y0)
        for a in range(k):
            for b in range(k):
                S[a + 1][b + 1] = (G.frac(U[a], U[b]) / scale - Fraction(H[a, b])
                                   - (Fraction(s.beta[a]) + Fraction(s.beta[b])) / 2)
        xc = [-Fraction(s.alpha) + Fraction(s.beta[a]) for a in range(k)]
        if s.lin is not None:
            xc = [xc[a] + Fraction(float(s.lin[U[a]])) / scale for a in range(k)]
        for (i, f), mu_raw, L in zip(s.free, s.mu, s.Lam):
            mu = Fraction(max(float(mu_raw), 0.0))
            a_, b_, c_ = (Fraction(v) for v in _psd2(np.asarray(L, float)))
            xc[i] += mu - 2 * b_
            S[i + 1][i + 1] -= c_
            if s.control:                       # the indicator is 1 - z
                const -= mu + a_
                cz[f] += mu + a_
            else:                               # the indicator is z
                cz[f] -= mu + a_
        for a in range(k):
            S[0][a + 1] = S[a + 1][0] = xc[a] / 2
        lam = lambda_min_lower(_from_fractions(S))
        if lam is None:
            return None
        const += 2 * min(Fraction(0), lam)
    if n_free:
        const += sum(sorted(cz)[:r])
    return const * scale


def node_bound(
    data: ExactData,
    m: int,
    I: Sequence[int],
    O: Sequence[int],
    F: Sequence[int],
    linear_treated: Optional[np.ndarray] = None,
    linear_control: Optional[np.ndarray] = None,
    *,
    control_block: bool = True,
) -> NodeBound:
    """The certified persp+N bound of the node ``(I, O, F)`` with ``m`` treated.

    With ``control_block`` the relaxation keeps a semidefinite block per side.
    Without it, the treated side's block alone, certified, plus the certified
    floor under every control fit the node allows: a design's controls lie
    inside ``O + F``, and a fit over fewer markets is no better, so
    ``min (g + h) >= min g + h(O + F)`` (:func:`certified_control_floor`). That
    bound is weaker and needs about half the memory. ``I``, ``O`` and ``F``
    partition the cluster's markets; the penalty vectors are indexed by them. A
    node that leaves no market for the controls holds no design and gets no
    bound.
    """
    import cvxpy as cp

    I, O, F = list(I), list(O), list(F)
    if not O + F:
        return _UNBOUNDED
    G = data.gram
    gmax = max(G.frac(i, i) for i in range(data.n))
    if not 0 < gmax < Fraction(np.finfo(float).max):
        return _UNBOUNDED
    scale = Fraction(2) ** round(math.log2(gmax))
    Gs = data.Gf / float(scale)
    r = m - len(I)
    pos = {j: i for i, j in enumerate(F)}
    z = cp.Variable(len(F)) if F else None
    cons = [] if z is None else [z >= 0, z <= 1, cp.sum(z) == r]
    sides = [_Side(cp, sorted(I + F), z, pos, control=False)]
    lins = [None if linear_treated is None else np.asarray(linear_treated, float)]
    if control_block:
        sides.append(_Side(cp, sorted(O + F), z, pos, control=True))
        lins.append(None if linear_control is None else np.asarray(linear_control, float))
    obj = 0
    for s, lin in zip(sides, lins):
        X, x = s.M[1:, 1:], s.M[0, 1:]
        obj = obj + cp.trace(Gs[np.ix_(s.U, s.U)] @ X)
        if lin is not None:
            obj = obj + (lin[s.U] / float(scale)) @ x
        cons += s.constraints
    problem = cp.Problem(cp.Minimize(obj), cons)
    try:
        problem.solve(solver=SOLVER)
    except (cp.error.SolverError, ArithmeticError, ValueError,
            np.linalg.LinAlgError):
        return _UNBOUNDED
    if problem.value is None or not np.isfinite(problem.value) \
            or not _duals_finite(sides):
        return _UNBOUNDED
    duals = [_SideDuals(
        U=s.U, free=s.free, control=s.control, lin=lin,
        y0=-float(s.c00.dual_value), alpha=-float(s.csum.dual_value),
        beta=-np.asarray(s.crow.dual_value, dtype=float).reshape(s.k),
        H=np.asarray(s.cnn.dual_value, dtype=float).reshape(s.k, s.k),
        mu=[float(c.dual_value) for c in s.clin],
        Lam=[np.asarray(c.dual_value, dtype=float) for c in s.cper])
        for s, lin in zip(sides, lins)]
    lower = _certificate(G, scale, r, len(F), duals)
    if lower is None:
        return _UNBOUNDED
    floor = (Fraction(0) if control_block
             else certified_control_floor(data, sorted(O + F), linear_control))
    zv = np.asarray(z.value, dtype=float) if z is not None else np.zeros(0)
    return NodeBound(lower=lower + floor,
                     relaxation=float(problem.value) * float(scale) + float(floor),
                     z={j: float(zv[pos[j]]) for j in F})


def dual_node_bound(
    data: ExactData,
    m: int,
    I: Sequence[int],
    O: Sequence[int],
    F: Sequence[int],
    linear_treated: Optional[np.ndarray] = None,
    linear_control: Optional[np.ndarray] = None,
    *,
    scale: Fraction,
    start: Optional[tuple] = None,
    verbose: bool = False,
) -> Tuple[NodeBound, Optional[tuple]]:
    """The certified persp+N bound of a node by the regularized dual.

    Returns the bound and ``(multipliers, sides)``, the start a child inherits;
    ``start`` is a parent's. The multipliers go through :func:`_certificate`
    exactly as a Clarabel solve's do, so the bound is exact for the stored data
    whatever the dual reached. ``scale`` is the dual's unit
    (:func:`~mlsynth.utils.marex_helpers.dualbound.scale_near`).
    """
    I, O, F = list(I), list(O), list(F)
    if not O + F:
        return _UNBOUNDED, None
    sides = dualbound.sides_of(I, O, F)
    sf = float(scale)
    lins = tuple(None if lin is None else np.asarray(lin, float) / sf
                 for lin in (linear_treated, linear_control))
    th0 = None if start is None else dualbound.inherit(start[0], start[1], sides)
    r = m - len(I)
    th, z = dualbound.solve(data.Gf / sf, sides, lins, len(F), r, start=th0, scale=sf,
                            verbose=verbose)
    if not np.all(np.isfinite(th)):
        return _UNBOUNDED, None
    duals = [_SideDuals(U=list(s.U), free=list(s.free), control=s.control, lin=lin,
                        y0=y0, alpha=al, beta=beta, H=H, mu=mu, Lam=Lam)
             for s, lin, (y0, al, beta, H, mu, Lam)
             in zip(sides, (linear_treated, linear_control), dualbound.multipliers(th, sides))]
    lower = _certificate(data.gram, scale, r, len(F), duals)
    if lower is None:
        return _UNBOUNDED, None
    return (NodeBound(lower=lower, relaxation=float(lower),
                      z={j: float(z[f]) for f, j in enumerate(F)}), (th, sides))


class _Starts:
    """Children's warm starts, by node, at most ``2 * STARTS_KEPT``."""

    def __init__(self):
        self._kept: "OrderedDict[tuple, tuple]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._kept)

    def put(self, key: tuple, value: tuple) -> None:
        self._kept[key] = value
        self._kept.move_to_end(key)
        while len(self._kept) > 2 * STARTS_KEPT:
            self._kept.popitem(last=False)

    def get(self, key: tuple) -> Optional[tuple]:
        return self._kept.get(key)

    def pop(self, key: tuple) -> None:
        self._kept.pop(key, None)


def certified_control_floor(data: ExactData, cols: Sequence[int],
                            linear: Optional[np.ndarray] = None) -> Fraction:
    """A certified lower bound on every control fit inside ``cols``: the fit over
    ``cols`` itself, by the exact lower end of its value at the solver's weights
    (:meth:`~mlsynth.utils.marex_helpers.certify.ExactData.interval`)."""
    cols = list(cols)
    lin = None if linear is None else np.asarray(linear, float)
    _, v = side_fit(data.B, data.A, cols, None if lin is None else lin[cols])
    return data.interval(cols, v, lin)[0]


# ----------------------------------------------------------------------
# the search
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BranchResult:
    """What the branch and bound returns for one cluster.

    ``designs`` are the ``top_k`` best, best first; ``certificate`` brackets the
    best one; ``lifts`` counts the persp+N bounds computed and ``priced`` the
    sets priced one at a time. ``work`` is the work done in the cost model's
    seconds, the quantity ``work_limit`` caps, and ``open`` counts the nodes
    the limit left open whose bound does not clear the design: none when the
    search closed.
    """

    designs: List[ClusterDesign]
    certificate: ClusterCertificate
    lifts: int
    priced: int
    work: float
    open: int

    @property
    def closed(self) -> bool:
        """Whether the search proved its design optimal."""
        return self.open == 0


def branch_and_bound(
    B: np.ndarray,
    A: np.ndarray,
    sizes: Sequence[int],
    *,
    filt: SubsetFilter,
    linear_treated: Optional[np.ndarray] = None,
    linear_control: Optional[np.ndarray] = None,
    donor_exclusion: Sequence[Tuple[int, int]] = (),
    top_k: int = 1,
    price_seconds: float = PRICE_SECONDS,
    lift_seconds: Callable[[int], float] = lift_seconds,
    work_limit: float = WORK_LIMIT,
    verbose: bool = False,
    noise: Optional[Callable[[Tuple[int, ...]], float]] = None,
) -> BranchResult:
    """The ``top_k`` best designs of one cluster by a certified branch and bound.

    Takes :func:`~mlsynth.utils.marex_helpers.exact.search_cluster`'s arguments
    for the separable designs, less its candidate limit, and the costs that
    decide where it spends time.

    ``noise`` is the stop at the resolution of the cost
    (:func:`~mlsynth.utils.marex_helpers.noise.noise_stop`): asked once, with
    the search's first incumbent, it returns a relative gap ``r``, and from then
    on a node or a set is discarded once its bound reaches ``(1 - r)`` times the
    cut, so the design returned lies within ``1 / (1 - r)`` of the optimum. The
    smallest bound discarded that way enters the certificate's lower bound.
    None, the default, is the exact search.

    Raises
    ------
    MlsynthConfigError
        For a ``work_limit`` that is not a positive finite number, or a
        ``noise`` stop with ``top_k`` other than one.
    MlsynthDataError
        For a panel with a NaN or an infinite value.
    MlsynthEstimationError
        When no admissible design exists.
    SearchNotClosed
        When the work limit is reached before any design is found.
    """
    check_work_limit(work_limit)
    if noise is not None and top_k != 1:
        raise MlsynthConfigError(
            f"The noise stop returns the one design within its gap of the optimum; "
            f"it does not keep a pool (top_k={top_k}). Use top_k=1.")
    data = ExactData(B, A)
    B, A, n = data.B, data.A, data.n
    lin_t = None if linear_treated is None else np.asarray(linear_treated, float)
    lin_c = None if linear_control is None else np.asarray(linear_control, float)
    excluded: Dict[int, set] = {}
    for i, j in donor_exclusion:
        excluded.setdefault(int(i), set()).add(int(j))
    partners: Dict[int, set] = {}
    for i, j in filt.conflict_pairs:
        partners.setdefault(int(i), set()).add(int(j))
        partners.setdefault(int(j), set()).add(int(i))

    best = _TopK(top_k)
    brackets: Dict[Tuple[int, ...], Tuple[Fraction, Fraction]] = {}
    floors: Dict[Tuple[int, ...], Fraction] = {}
    refused: set = set()
    # ``keep`` is 1 - r once the stop is asked (1 for the exact search), and
    # ``relaxed`` the smallest bound it discarded under the cut.
    state = {"lifts": 0, "priced": 0, "admissible": False, "scale": None,
             "asked": noise is None, "keep": Fraction(1), "relaxed": None}
    memory = available_memory()
    starts = _Starts()
    clock = time.perf_counter()
    if verbose:
        dualbound.ensure_handler(logger)

    def form(I, O, F) -> Tuple[bool, int]:
        """Whether the node's bound keeps the control block, and the markets on
        the block the cost model charges for: both blocks when they fit in
        ``MEMORY_SHARE`` of the memory, else the treated block alone."""
        kt, kc = len(I) + len(F), len(O) + len(F)
        if memory is None or lift_bytes(kt, kc) <= MEMORY_SHARE * memory:
            return True, max(kt, kc)
        return False, kt
    ledger = Ledger(work_limit)

    def pool(S: Sequence[int]) -> List[int]:
        drop = set(S)
        for j in S:
            drop |= excluded.get(j, set())
        return [j for j in range(n) if j not in drop]

    def fit_lower(cols: Sequence[int], linear) -> Tuple[Fraction, np.ndarray]:
        cols = list(cols)
        _, w = side_fit(B, A, cols, None if linear is None else linear[cols])
        return data.interval(cols, w, linear)[0], w

    def control_floor(cols: Tuple[int, ...]) -> Fraction:
        """A certified lower bound on every control fit inside ``cols``."""
        if cols not in floors:
            floors[cols] = fit_lower(cols, lin_c)[0]
        return floors[cols]

    def threshold() -> Optional[Fraction]:
        """A certified upper bound on every design kept, once ``top_k`` are.

        A set whose certified lower bound is above it is worse than ``top_k``
        designs already found, so it is not among the ``top_k`` best; and it is
        strictly worse than the best design the search will return, whose
        objective can only be lower than the best one's now.
        """
        if len(best.items) < best.k:
            return None
        return max(brackets[d.treated][1] for d in best.items)

    def relaxed(bound: Fraction) -> None:
        if state["relaxed"] is None or bound < state["relaxed"]:
            state["relaxed"] = bound

    def clears(bound: Fraction) -> bool:
        """Whether a bound discards its node or set: above the cut, or, under
        the stop, above ``keep`` times it, the smallest such bound kept for
        the certificate."""
        cut = threshold()
        if cut is None:
            return False
        if bound > cut:
            return True
        if bound > cut * state["keep"]:
            relaxed(bound)
            return True
        return False

    def fit(S: Tuple[int, ...], h_floor: Fraction) -> None:
        if S in brackets or S in refused:
            return
        cols = list(S)
        g, w = side_fit(B, A, cols, None if lin_t is None else lin_t[cols])
        if not carries_weight(w):
            # A set treats the markets it weights: one its fit gives no weight
            # treats fewer than it holds and is not a design of its size.
            refused.add(S)
            return
        lo_g, hi_g = data.interval(cols, w, lin_t)
        if clears(lo_g + h_floor):
            return
        control = pool(S)
        if not control:
            return
        h, v = side_fit(B, A, control, None if lin_c is None else lin_c[control])
        lo_h, hi_h = data.interval(control, v, lin_c)
        brackets[S] = (lo_g + lo_h, hi_g + hi_h)
        best.offer(ClusterDesign(value=g + h, treated=S, control=tuple(control),
                                 w=w, v=v))
        if not state["asked"]:
            state["asked"] = True
            r = Fraction(float(noise(best.items[0].treated)))
            state["keep"] = 1 - r
            if verbose:
                logger.info("noise stop at the first design: r = %.6g", float(r))

    def price(m: int, sub: SubsetFilter, O: Tuple[int, ...], F: Tuple[int, ...]
              ) -> None:
        """Every set of a subtree, priced and fitted under the incumbent."""
        h_floor = control_floor(tuple(sorted(O + F)))
        h_down = round_down(h_floor)
        for block in _chunks(n, [m], sub):
            state["priced"] += len(block)
            priced = np.nextafter(data.treated_bounds(block, lin_t) + h_down, -np.inf)
            for i in np.argsort(priced, kind="stable"):
                cut = threshold()
                if cut is not None and priced[i] > round_up(cut * state["keep"]):
                    if priced[i] <= round_up(cut):
                        # the rest of the block lies at or above this bound
                        relaxed(Fraction(float(priced[i])))
                    break
                fit(tuple(int(j) for j in block[i]), h_floor)

    def dual_scale(m: int) -> Fraction:
        """The dual's unit, fixed at the first node it bounds so children's
        multipliers stay in their parent's units: a power of two near the best
        design's objective, or near a greedy design's before there is one."""
        if state["scale"] is None:
            cut = threshold()
            level = float(cut) if cut is not None else 0.0
            if not level > 0:
                S: List[int] = []
                for _ in range(m):
                    S.append(min((j for j in range(n) if j not in S),
                                 key=lambda j: side_fit(B, A, S + [j], None if lin_t is None
                                                        else lin_t[S + [j]])[0]))
                rest = pool(S)
                level = side_fit(B, A, S, None if lin_t is None else lin_t[S])[0]
                if rest:
                    level += side_fit(B, A, rest, None if lin_c is None else lin_c[rest])[0]
            if not level > 0:
                level = float(np.trace(data.Gf)) / n or 1.0
            state["scale"] = dualbound.scale_near(level)
        return state["scale"]

    def conflicted(I: Sequence[int]) -> bool:
        chosen = set(I)
        return any(partners.get(j, set()) & chosen for j in chosen)

    def bound_node(bound, m, I, O, F, sub, k):
        h_floor = control_floor(tuple(sorted(O + F)))
        g_floor, w = fit_lower(sorted(I + F), lin_t)
        bound = max(bound, g_floor + h_floor)
        if clears(bound):
            return None
        node = (m, I, O, F)
        big = larger_side(I, O, F)
        use_dual = big > DUAL_ABOVE
        start = starts.get(node) if use_dual else None
        charge = dual_seconds(big, warm=start is not None) if use_dual else lift_seconds(k)
        if ledger.passes(charge):
            return Deferred(bound)
        t0 = time.perf_counter()
        here = None
        if use_dual:
            starts.pop(node)
            ledger.charge(charge)
            nb, here = dual_node_bound(data, m, I, O, F, lin_t, lin_c, scale=dual_scale(m),
                                       start=start, verbose=verbose)
        else:
            both, _ = form(I, O, F)
            if not both:
                check_memory(lift_bytes(len(I) + len(F)), n, available=memory)
            ledger.charge(charge)
            nb = node_bound(data, m, I, O, F, lin_t, lin_c, control_block=both)
        state["lifts"] += 1
        if verbose:
            logger.info(
                "bound %d (%s%s): in %d, out %d, free %d, lower %s, %.1f s; %.1f s elapsed",
                state["lifts"], "dual" if use_dual else "clarabel",
                ", warm" if start is not None else "", len(I), len(O), len(F),
                "none" if nb.lower is None else f"{float(nb.lower):.6g}",
                time.perf_counter() - t0, time.perf_counter() - clock)
        if nb.lower is not None:
            bound = max(bound, nb.lower)
        U = sorted(I + F)
        r = m - len(I)
        score = nb.z if nb.z is not None else {j: float(w[U.index(j)]) for j in F}
        guess = tuple(sorted(I + tuple(sorted(F, key=lambda k: (-score[k], k))[:r])))
        if sub.accepts(guess):
            fit(guess, h_floor)
        if clears(bound):
            return None
        j = max(F, key=lambda k: (score[k], -k))
        out = partners.get(j, set())
        children = [(m, tuple(sorted(I + (j,))),
                     tuple(sorted(O + tuple(k for k in F if k in out))),
                     tuple(k for k in F if k != j and k not in out)),
                    (m, I, tuple(sorted(O + (j,))), tuple(k for k in F if k != j))]
        if here is not None:
            for child in children:
                starts.put(child, here)
        return [(bound, child) for child in children]

    def over_budget(I, F, r) -> bool:
        """Whether even the ``r`` cheapest free markets put the node's forced
        markets over the total-cost budget, so no set below it is admissible."""
        if filt.costs is None:
            return False
        least = float(filt.costs[list(I)].sum()) + float(np.sort(filt.costs[list(F)])[:r].sum())
        return least > filt.budget + 1e-9

    def plan(bound, node):
        """Drop a node its key clears or that holds no admissible design;
        price one cheaper to price than to bound; bound any other."""
        m, I, O, F = node
        if clears(bound):
            return None
        r = m - len(I)
        if r < 0 or r > len(F) or conflicted(I):
            return None
        if over_budget(I, F, r):
            return None
        sub = dataclasses.replace(filt, forced_in=frozenset(I), forbidden=frozenset(O))
        count = count_candidates(n, [m], sub)
        if not count:
            return None
        state["admissible"] = True
        if len(O) + len(F) - r < 1:              # every set treats every market
            return None
        _, k = form(I, O, F)
        big = larger_side(I, O, F)
        seconds = (dual_seconds(big, warm=starts.get((m, I, O, F)) is not None)
                   if big > DUAL_ABOVE else lift_seconds(k))
        if count < 2 or cheaper_to_price(count, price_seconds, seconds):
            return Price(cost=count * price_seconds, deferrable=True,
                         run=lambda: price(m, sub, O, F))
        return Bound(run=lambda ledger: bound_node(bound, m, I, O, F, sub, k))

    # equal keys go to the node pushed first: each size's root in order, and a
    # split's child that includes its market before the one that excludes it
    queue = NodeQueue(last_first=False)
    forced = tuple(sorted(filt.forced_in))
    forbidden = tuple(sorted(filt.forbidden))
    if not set(forced) & set(forbidden):
        rest = tuple(j for j in range(n) if j not in filt.forced_in
                     and j not in filt.forbidden)
        for m in sizes:
            queue.push(Fraction(0), (int(m), forced, forbidden, rest))
    run(queue, ledger, plan=plan, check_before_pop=False)

    left = [entry[0] for entry in queue.open()]   # the bounds of the nodes left open
    if left and not best.items:
        raise SearchNotClosed(
            f"The branch and bound reached its work limit ({work_limit:g} modelled "
            f"seconds) before it found an admissible design. Narrow the design "
            f"with restrictions, clusters or a smaller treated count, or raise "
            f"work_limit.")
    if not best.items:
        if not state["admissible"]:
            raise MlsynthEstimationError(
                "No admissible treated set exists in this cluster under the "
                "cardinality and the active restrictions.")
        raise MlsynthEstimationError(
            "No admissible design exists in this cluster: every treated set "
            "the restrictions allow leaves no control market or has a market "
            "its fit gives no weight. A treated market must carry weight; "
            "Abadie and Zhao count the nonzero treated weights.")
    top = best.items[0]
    lower, upper = brackets[top.treated]
    unresolved = []
    for S, (lo, _) in brackets.items():
        if S != top.treated and lo <= upper:
            unresolved.append(S)
            lower = min(lower, lo)
    still_open = [b for b in left if not clears(b)]
    lower = min([lower] + still_open
                + ([] if state["relaxed"] is None else [state["relaxed"]]))
    certificate = ClusterCertificate(lower=round_down(lower), upper=round_up(upper),
                                     unresolved=tuple(sorted(unresolved)),
                                     fitted=len(brackets))
    return BranchResult(designs=list(best.items), certificate=certificate,
                        lifts=state["lifts"], priced=state["priced"],
                        work=ledger.spent, open=len(still_open))
