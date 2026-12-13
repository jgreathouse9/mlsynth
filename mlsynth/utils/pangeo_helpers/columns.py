"""PANGEO's exact design without handing every candidate group to the MIP.

The exact program (:mod:`.mip`) chooses an exact cover of an arm's units by groups of 2 to 2Q units, each group
costing its best split (:func:`.parallelism.best_split`). There are :math:`\\sum_{m=2}^{2Q}\\binom{n}{m}` groups. This
module scores all of them in compiled code, bounds the optimum from below by the root linear program, and gives the
MIP only the groups that bound cannot rule out. Every design whose exact cost is at most the returned design's is
in the last MIP; that MIP's optimum is HiGHS's, on the computed costs, to its tolerances.

Scoring. A split of a group into halves A and B has gap :math:`g = \\bar Y_A - \\bar Y_B = \\sum_i c_i y_i`, with
:math:`c_i = u_i / U_A` on A and :math:`-u_i / U_B` on B (:math:`u` the unit weights, :math:`U` their sums over a half).
Its cost is the residual sum of squares of fitting a level to that gap,
:math:`\\min_\\delta \\|g - \\delta\\mathbf 1\\|^2` (weighted: :math:`\\min_\\delta \\sum_t w_t (g_t - \\delta)^2`), a
least squares problem, and it is computed the way least squares problems are solved. Each unit's level is removed
first (the two-pass algorithm: Bjorck, "Numerical Methods in Matrix Computations", Springer, 2015, eqs. 2.1.28 to
2.1.31; Chan, Golub and LeVeque, "Algorithms for computing the sample variance", Amer. Statist. 37 (1983) 241-247),
the split's gap is formed directly from the centred paths, its level is removed again, and its squares are summed.
The cost is never formed as :math:`c^\\top A^\\top A c` from the cross-product matrix: that is the method of normal
equations, whose error grows with the square of the conditioning (Golub and Van Loan, "Matrix Computations", 4th
ed., sections 5.3.2 and 5.3.7; Bjorck, "Numerical Methods for Least Squares Problems", SIAM, 1996, section 2.2.1).
On panels whose units share a large common factor and run nearly parallel in clusters, it gave the costs that decide
the design relative errors near 0.4, some negative, and a design above the exact optimum on 14 of 16 panels.
Removing the levels is exact for the cost: a constant added to a
unit's path moves the gap by a constant, which the fitted level absorbs, and a constant added to a covariate for every
unit leaves each difference of half means unchanged, since the weights c sum to zero. The covariate term is the
weighted squared difference of the halves' arm-centred covariate means, formed directly; the R^2 denominator is half
A's level-removed residual, formed the same way; the supergeo_total cost is the square of a difference of totals (Chen,
Doudchenko, Jiang, Stein and Ying, arXiv:2301.12044, eq. 3).

Every split's exact cost (in exact arithmetic on the panel's doubles) is also bounded from below and above. The gap's
error is at most :math:`k_1(m) \\sum_p |c_p| \\|A_p\\|_2`, from the error of a dot product, of the weights and of the
centring (Rump, "Verification methods: rigorous results using floating-point arithmetic", Acta Numerica 19 (2010)
287-449, Theorem 2.1); the level fit is an orthogonal projection, which does not lengthen that error; and the sum of
squares and the mean carry their own :math:`\\gamma_{T+6}` and :math:`\\gamma_{2T+4}` terms. That theorem's product
bounds hold provided no underflow occurs; below the normal range a product, quotient or square carries an absolute
error of at most :math:`\\eta / 2`, :math:`\\eta = 2^{-1074}`, and no relative one (Rump 2010, eq. 2.3 on p. 302,
:math:`a \\circ b = \\mathrm{fl}(a \\circ b)(1 + \\varepsilon) + \\delta`, :math:`\\varepsilon\\delta = 0`). Three
squares that form a cost bound carry that error with no relative term to cover it: the residual sum of squares
(its :math:`T` squares, :math:`2T\\eta` in all, the rest covering the two quotients; the final square and scaling add
:math:`\\eta` of their own; the weighted form rounds :math:`w_t d_t` before the second :math:`d_t` multiplies it, an
error of at most :math:`|d_t|\\eta / 2` that the gap's error term :math:`e_r \\ge k_1 |d_t| \\sqrt{w_{\\max}} / 2`
covers whenever it is not below :math:`\\eta`), the square of the
difference of totals, and each covariate's :math:`\\omega_j v_j^2`, whose error the weight multiplies. Each adds
:math:`\\eta` to an upper bound or subtracts it from a lower one. That is exact when the result is subnormal, since
addition then does not round (eq. 2.4), and rounds away when it is normal, where :math:`\\delta = 0`, so at normal
scales the bounds are the same doubles as without it. The other operations need no term. Sums are exact below the
normal range (eq. 2.4), so the error a :math:`\\gamma_k` term bounds is zero when its argument is subnormal; when the
argument :math:`X` is normal, each :math:`\\gamma_k` is taken at least one step past the one the error needs, a
margin of at least :math:`uX \\ge \\eta / 2`. Two
places keep a term all the same: the Lagrangian bound's summation error is two products whose margin falls below
:math:`\\eta` when the sum is under :math:`2\\lambda` (:math:`\\lambda = 2^{-1022}`, the smallest normal number), and
the search's pruning test subtracts :math:`r\\sigma`, a product that is a term of the bound itself, not of its error
(:mod:`.cover`). Measured on panels scaled by :math:`2^s` from :math:`s = -505` to
:math:`-570`, all four objectives, the bounds of 6,343 groups failed to bracket the exact cost without the three
terms and of none with them (jgreathouse9/mlsynth#1170). A group's
lower bound is the least over its splits, its upper bound that of
the split chosen. Groups come out in the enumeration's order, by size and then lexicographically, and splits are tried
in :func:`.parallelism.best_split`'s order with the first minimum kept; splits that tie in exact arithmetic are
separated by rounding.

Bound. Let :math:`\\pi` be duals for the cover rows and :math:`\\sigma \\ge 0` one for the row
:math:`\\sum_G x_G \\ge k`. For every design :math:`x`, :math:`c^\\top x = \\pi^\\top \\mathbf 1 + \\sigma k +
\\sum_G \\bar c_G x_G + \\sigma(\\mathbf 1^\\top x - k)` with reduced costs :math:`\\bar c_G = c_G - \\sum_{i \\in G}
\\pi_i - \\sigma`, so

.. math::

   c^\\top x \\;\\ge\\; L + \\max(\\bar c_H, 0) \\quad\\text{for every group } H \\text{ in } x,\\qquad
   L = \\pi^\\top \\mathbf 1 + \\sigma k + \\sum_G \\min(\\bar c_G, 0),

for any duals: the Lagrangian bound of the set-partitioning program with :math:`x \\in [0, 1]` (Conforti,
Cornuejols and Zambelli, "Integer Programming", Springer GTM 271, 2014, Proposition 8.1, p. 322, with Remark 8.6,
p. 324, for the cover rows, which are equalities and take multipliers of either sign; Lubbecke and Desrosiers,
"Selected topics in column generation", Oper. Res. 53 (2005) 1007-1023, section 2.1). A group with
:math:`\\bar c_H > z - L` is in no design cheaper than :math:`z`, which is reduced-cost fixing (Conforti et al.,
section 9.2, p. 372; the argument is their Exercise 9.18, p. 385). The duals come from the root LP, solved by
column generation over the scored groups. The LP's duals need not be accurate, since the bound holds for any duals,
provided it is evaluated rigorously (Jansson, "Rigorous lower and upper bounds in linear programming", SIAM J. Optim.
14 (2004) 914-935; Neumaier and Shcherbina, "Safe bounds in linear and mixed-integer linear programming", Math.
Program. 99 (2004) 283-296): the reduced costs are formed from the costs' lower bounds less their own rounding, and
L is summed with its rounding subtracted and rounded down. The search compares the margin z - L exactly, with z the
sum of the design's upper bounds. The row :math:`\\sum_G x_G \\ge k` holds with
:math:`k = \\max(\\kappa_{\\min}, \\lceil n / 2Q \\rceil)`: summing the cover rows with multiplier :math:`1/2Q` gives
:math:`\\sum_G (|G| / 2Q) x_G = n / 2Q`, and rounding up both sides is a Chvatal-Gomory cut (Chvatal, "Edmonds
polytopes and a hierarchy of combinatorial problems", Discrete Math. 4 (1973) 305-337). When 2Q does not divide n
the LP without it covers the arm with :math:`n / 2Q` of the cheap largest groups; on 20 units at Q = 3 the cut
raised the bound from 0.796 to 1.086 against the optimum 1.393, and the MIP proof ran 2.4 times faster with the row
in it.

Search. Before any MIP, the exact-cover search of :mod:`.cover` enumerates designs depth first, pruned by the same
Lagrangian bound, and a search that ends under its node cap proves its design optimal with a certified gap; no MIP
runs. A search stopped by the cap is followed by the search of the first MIP's window and the proof from the
better design (:func:`solve_exact`). A proof stopped by its cap is followed by the iterative cutoff
(:func:`_certify`), which proves the design or, when its node budget runs out, returns it with the gap it certified;
only with that budget at 0 does a capped proof leave the work to the MIP loop below, which runs as it would without
the search.
The first MIP takes the groups of least reduced cost (``FIRST_PER_UNIT`` per unit, at least ``FIRST_MIN``)
and the groups of a fixed design (:func:`seed_partition`), so it has a design. The best design's cost :math:`z` is the
optimum when every group left out has :math:`\\bar c > z - L`. Otherwise the next MIP takes the groups up to the
smaller of :math:`z - L` and the reduced cost of the ``GROWTH``-times-larger set, so a first design far above the
optimum does not admit almost every group at once: 24 geos at Q = 3 handed 189,950 of 190,026 groups to the second
MIP, 795 s, when the margin went straight to :math:`z - L`. The search ends when the margin reaches :math:`z - L` or
the MIP has every group.
"""
from __future__ import annotations

import logging
import math
import threading
import time
import warnings
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import comb
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from ...exceptions import MlsynthConfigError, MlsynthEstimationError
from ..solvers.dual_simplex import solve_boxed_lp
from . import cover, mip, noise, popmusic, vtree
from .structures import PangeoCertifiedGapWarning

try:  # numba is the optional ``fast`` extra; without it the same code runs as Python
    from numba import njit
except ImportError:  # pragma: no cover - the suite runs with numba installed
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

#: Compiled code is cached on disk only under this module name: a cache written under one
#: import name fails to load under another (see tbr_helpers.design.exact.fastfloor).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.columns"
_CACHE = __name__ == CANONICAL_NAME

#: The most groups scored for one arm: 20 million groups of six take about 1 GB.
MAX_COLUMNS = 20_000_000
#: The first MIP's groups: this many per unit, and at least FIRST_MIN.
FIRST_PER_UNIT = 10
FIRST_MIN = 200
#: A MIP that does not prove its design optimal is followed by one over at most GROWTH times as many groups.
GROWTH = 4
#: Column generation starts from the seed design and the cheapest SEED_PER_UNIT * n groups, and adds at most
#: BATCH_PER_UNIT * n groups a round.
SEED_PER_UNIT = 3
BATCH_PER_UNIT = 5
#: The proof search after the first MIP separates clique cuts over its groups for at most CLIQUE_ROUNDS LPs
#: (0 turns them off), adding the CLIQUE_PER_ROUND most violated a round.
CLIQUE_ROUNDS = 10
CLIQUE_PER_ROUND = 60
#: A clique counts as violated when the LP point exceeds its right-hand side 1 by more than this.
_VIOLATION = 1e-6
#: Reduced costs within this share of the largest cost count as zero.
_RTOL = 1e-9
#: An LP weight at or below this is HiGHS's zero; the root keeps only the groups above it (RootLP.primal_x).
PRIMAL_TOL = 1e-12
_EPS = 1e-12
_U = 2.0 ** -53                      # the unit roundoff of IEEE double precision
#: The underflow unit of IEEE double precision, the smallest positive subnormal (Rump 2010, eq. 2.3).
_ETA = 2.0 ** -1074
_OBJECTIVES = {"ss_res": 0, "r2": 1, "weighted": 2, "supergeo_total": 3}


@dataclass(frozen=True)
class ColumnPool:
    """Every group of an arm with its best split.

    Attributes
    ----------
    unit_indices : np.ndarray
        The arm's units (rows of the panel).
    members : np.ndarray
        ``(N, min(2Q, n))`` positions into ``unit_indices``, ascending, padded with -1.
    cost : np.ndarray
        Length-N best-split costs.
    side_a : np.ndarray
        Length-N bit masks over a row's positions: bit p set when position p is in half A.
    complete : bool
        True when every group's cost is finite; a group with a non-finite cost is dropped, as the enumeration drops
        it, and the pool then no longer holds every group at :func:`column_index`.
    cost_lo, cost_up : np.ndarray
        Rigorous bounds on each group's exact cost (the cost in exact arithmetic on the panel's doubles): the least
        lower bound over its splits, and the upper bound of the split chosen.
    full_rows : np.ndarray, optional
        For a pool of some of the arm's groups (:func:`.streamed.survivors`), each group's row of the complete pool
        (:func:`column_index`), ascending; None for a pool of every group, whose rows are those.
    """

    unit_indices: np.ndarray
    members: np.ndarray
    cost: np.ndarray
    side_a: np.ndarray
    complete: bool
    cost_lo: np.ndarray
    cost_up: np.ndarray
    full_rows: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(self.cost.size)

    def candidates(self, rows: Optional[Sequence[int]] = None) -> List[dict]:
        """The groups as :func:`.parallelism.enumerate_candidate_pairs` returns them, all of them or ``rows``."""
        rows = range(len(self)) if rows is None else rows
        out = []
        for j in rows:
            pos = self.members[j][self.members[j] >= 0]
            mask = int(self.side_a[j])
            in_a = np.array([(mask >> p) & 1 for p in range(pos.size)], dtype=bool)
            units = self.unit_indices[pos]
            out.append({"members": units, "score": float(self.cost[j]),
                        "side_a": units[in_a].astype(int), "side_b": units[~in_a].astype(int)})
        return out


@dataclass(frozen=True)
class RootLP:
    """The root LP over every group, solved by column generation.

    Attributes
    ----------
    pi : np.ndarray
        Duals of the cover rows.
    sigma : float
        Dual of the row ``sum(x) >= k``, at least 0.
    reduced_costs : np.ndarray
        Rigorous lower bounds on every group's exact reduced cost at those duals.
    bound : float
        The Lagrangian bound at those duals, a rigorous lower bound on every design's exact cost.
    lp_value : float
        The LP optimum over the groups generated.
    rounds : int
        LPs solved.
    pool_size : int
        Groups in the last LP.
    primal_members, primal_x : np.ndarray or None
        The last LP's optimum: the members of the groups it gives positive weight (one row each, padded with -1, in
        the arm's positions) and their weights. Column generation stops when no group has negative reduced cost, so
        this is an optimum of the LP over every group. The LP-guided strata read it (:func:`.strata.affinity`).
    """

    pi: np.ndarray
    sigma: float
    reduced_costs: np.ndarray
    bound: float
    lp_value: float
    rounds: int
    pool_size: int
    primal_members: Optional[np.ndarray] = None
    primal_x: Optional[np.ndarray] = None


def count_columns(n: int, max_size: int) -> int:
    """The number of groups of 2 to min(2Q, n) units out of n."""
    return sum(comb(n, m) for m in range(2, min(2 * max_size, n) + 1))


def column_index(group: Sequence[int], n: int) -> int:
    """The row of a group (ascending positions) in a complete pool of n units: the groups of fewer units first, then
    the lexicographic rank among groups of its size (the combinatorial number system; Knuth, "The Art of Computer
    Programming", vol. 4A, section 7.2.1.3)."""
    m = len(group)
    index = sum(comb(n, k) for k in range(2, m))
    prev = -1
    for i, g in enumerate(group):
        for j in range(prev + 1, g):
            index += comb(n - 1 - j, m - 1 - i)
        prev = g
    return index


def feasible(n: int, max_size: int, min_pairs: int) -> bool:
    """Whether an exact cover with at least ``min_pairs`` groups exists: n >= 2, n even when Q = 1 (every group is a
    pair), and min_pairs <= n // 2, the most groups a design can have."""
    return n >= 2 and not (max_size == 1 and n % 2) and min_pairs <= n // 2


def seed_partition(n: int) -> List[Tuple[int, ...]]:
    """A design with n // 2 groups when one exists: consecutive pairs, the last three units a triple when n is odd."""
    pairs = [(i, i + 1) for i in range(0, n - 3 if n % 2 else n, 2)]
    return pairs + ([(n - 3, n - 2, n - 1)] if n % 2 else [])


def min_groups(n: int, max_size: int, min_pairs: int) -> int:
    """The fewest groups a design can have: ``min_pairs``, and ceil(n / 2Q) since no group exceeds 2Q units."""
    return max(int(min_pairs), -(-n // (2 * max_size)))


def _up(F: Fraction) -> float:
    """The least double at or above the rational F."""
    f = float(F)
    return f if Fraction(f) >= F else math.nextafter(f, math.inf)


def _cutoff(z_up: Fraction, gap=(0.0, 0.0)) -> Fraction:
    """The cutoff below which a search must still look, for an incumbent of rigorous upper bound ``z_up``: z_up with
    no gap, else the gap target (:func:`.cover.gap_target`) of its double upper bound, the double the searches
    prune against."""
    if not (gap[0] > 0.0 or gap[1] > 0.0):
        return Fraction(z_up)
    return Fraction(float(cover.gap_target(_up(Fraction(z_up)), float(gap[0]), float(gap[1]))))


def _down(F: Fraction) -> float:
    """The greatest double at or below the rational F."""
    f = float(F)
    return f if Fraction(f) <= F else math.nextafter(f, -math.inf)


def _gamma(k: int) -> float:
    """gamma_k = k u / (1 - k u), rounded up (Rump 2010, Theorem 2.1; Higham, Accuracy and Stability, Lemma 3.1)."""
    U = Fraction(_U)
    return _up(k * U / (1 - k * U))


def _gap_slack(m: int) -> float:
    """The slack c of the spend-gap rule for a group of ``m`` markets, 4 gamma_{m+2} (:func:`_split_gap_ok`)."""
    return 4.0 * _gamma(m + 2)


def _k1(m: int) -> float:
    """The factor bounding a split's residual error by sum_p |c_p| ||A_p||: gamma_m for the dot products, gamma_{m+1}
    for the weights c = u / U, u / (1 - u) for the centred data, inflated by gamma_{2m+4} for evaluating the bound."""
    U = Fraction(_U)
    g = lambda k: k * U / (1 - k * U)
    return _up((g(m) + (g(m + 1) + U / (1 - U)) / (1 - g(m + 1))) * (1 + g(2 * m + 4)))


@njit(cache=_CACHE)
def _traj(pos, m, c, A, Nu, w, use_w, W, sw, k1, g_s, g_mu, r):
    """The level-removed residual sum of squares of the gap r = sum_p c_p A_p, computed from the centred data, and
    rigorous lower and upper bounds on its exact value. See the module docstring."""
    T = A.shape[1]
    for t in range(T):
        r[t] = 0.0
    abs_cn = 0.0
    for p in range(m):
        cp = c[p]
        row = A[pos[p]]
        for t in range(T):
            r[t] += cp * row[t]
        abs_cn += abs(cp) * Nu[pos[p]]
    S = 0.0
    if use_w:
        for t in range(T):
            S += w[t] * r[t]
        mu = S / W
    else:
        for t in range(T):
            S += r[t]
        mu = S / T
    s = 0.0
    for t in range(T):
        d = r[t] - mu
        if use_w:
            s += w[t] * d * d
        else:
            s += d * d
    e_r = k1 * abs_cn * sw
    rbar = abs_cn * (1.0 + 2.0 * k1)
    e_mu = g_mu * g_mu * rbar * rbar * sw * sw
    # the T squares of s may underflow, each by eta / 2; the rest of e_s covers the quotients below (module docstring)
    e_s = (T * _ETA) * 2.0
    q_up = np.sqrt((s + e_s) / (1.0 - g_s))
    q2 = s / (1.0 + g_s) - e_mu - e_s
    q_lo = np.sqrt(q2) if q2 > 0.0 else 0.0
    lo = q_lo - e_r
    lo = ((lo * lo - _ETA) * (1.0 - 8.0 * _U) - _ETA) if lo > 0.0 else 0.0
    up = ((q_up + e_r) * (q_up + e_r) + _ETA) * (1.0 + 8.0 * _U) + _ETA
    return s, max(lo, 0.0), up


@njit(cache=_CACHE)
def _covterm(pos, m, c, Cc, sc, om, k1, g_c):
    """The weighted squared standardized difference of the halves' covariate means, computed as a combination of
    the arm-centred covariates, and rigorous bounds on its exact value."""
    M = Cc.shape[1]
    s = 0.0
    lo = 0.0
    up = 0.0
    for j in range(M):
        d = 0.0
        a = 0.0
        for p in range(m):
            v = Cc[pos[p], j]
            d += c[p] * v
            a += abs(c[p]) * abs(v)
        e = k1 * a
        v = d / sc[j]
        s += om[j] * v * v
        ad = abs(d)
        if ad > e:
            vl = (ad - e) / sc[j] - _ETA
            if vl > 0.0:
                lo += om[j] * (vl * vl - _ETA) - _ETA
        vu = (ad + e) / sc[j] + _ETA
        up += om[j] * (vu * vu + _ETA) + _ETA
    return s, lo * (1.0 - g_c), up * (1.0 + g_c)


@njit(cache=_CACHE)
def _split_gap_ok(spend, g, m, mask, tau, c):
    """Whether the split of the group ``g[:m]`` (indices into ``spend``) whose positions set in ``mask`` are half A
    keeps its halves' spend within ``tau``: |S_A - S_B| <= tau (S_A + S_B). Each half's spend is summed in the
    order of ``g``, and the test is fl(|S_A - S_B| / (S_A + S_B)) <= fl(tau + c), true when neither half spends.

    For nonnegative finite spends whose sums stay below 2**1022 and a slack c = 4 gamma_{m+2}
    (:func:`_gap_slack`), the test never refuses a split whose exact gap is at most tau < 1, and it admits none
    whose exact gap passes tau + 2c. Each half's sum is within gamma_m of its exact value (sums of nonnegative
    terms; additions whose result is subnormal are exact), and the subtraction, addition, division and the
    threshold's addition each round once: the computed ratio is at most (1 + u)^2 (tau + gamma_m) /
    ((1 - u)(1 - gamma_m)) for an exact gap at most tau, below (tau + c)(1 - u), and the exact gap of an admitted
    split is at most (tau + c)(1 + u)^2 (1 + gamma_m) / (1 - u)^2 + gamma_m <= tau + 2c. A quotient in the
    subnormal range is below every threshold, so its absolute rounding does not change the answer."""
    SA = 0.0
    SB = 0.0
    for p in range(m):
        if (mask >> p) & 1:
            SA += spend[g[p]]
        else:
            SB += spend[g[p]]
    T = SA + SB
    if T == 0.0:
        return True
    return abs(SA - SB) / T <= tau + c


@njit(cache=_CACHE)
def _score_group(g, m, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu,
                 g_c, gam, apart, sep, spend, tau, blocked, c, posA, cA, r, sel):
    best = np.inf
    best_lo = np.inf
    best_up = np.inf
    best_mask = 0
    seen = False                             # a split admitted (every split without sep and without a gap)
    for size_a in range(1, min(Q, m - 1) + 1):
        if m - size_a > Q:
            continue
        k = size_a - 1                       # half A is position 0 and k of positions 1..m-1, lexicographic
        for j in range(k):
            sel[j] = j + 1
        while True:
            mask = 1
            for j in range(k):
                mask |= 1 << sel[j]
            ok = True
            if sep:                          # no border between a market of half A and one of half B
                for p in range(m):
                    if (mask >> p) & 1:
                        for q in range(m):
                            if not (mask >> q) & 1 and apart[g[p], g[q]]:
                                ok = False
            if ok and tau >= 0.0:                # the halves' spend within tau of the group's
                ok = _split_gap_ok(spend, g, m, mask, tau, 4.0 * gam[m + 2])
            if not ok:
                j = k - 1
                while j >= 0 and sel[j] == m - k + j:
                    j -= 1
                if j < 0:
                    break
                sel[j] += 1
                for i in range(j + 1, k):
                    sel[i] = sel[i - 1] + 1
                continue
            seen = True
            UA = 0.0
            UB = 0.0
            for p in range(m):
                if (mask >> p) & 1:
                    UA += u[g[p]]
                else:
                    UB += u[g[p]]
            for p in range(m):
                if (mask >> p) & 1:
                    c[p] = u[g[p]] / UA
                else:
                    c[p] = -u[g[p]] / UB
            if obj == 3:
                d = 0.0
                a = 0.0
                e = 0.0
                for p in range(m):
                    if (mask >> p) & 1:
                        d += tot[g[p]]
                    else:
                        d -= tot[g[p]]
                    a += abs(tot[g[p]])
                    e += tot_err[g[p]]
                e = (e + gam[m + 1] * a) * (1.0 + 4.0 * _U)
                s = d * d
                ad = abs(d)
                lo = max(((ad - e) * (ad - e) - _ETA) * (1.0 - 4.0 * _U) - _ETA, 0.0) if ad > e else 0.0
                up = ((ad + e) * (ad + e) + _ETA) * (1.0 + 4.0 * _U) + _ETA
            else:
                s, lo, up = _traj(g, m, c, A, Nu, w, use_w, W, sw, k1t[m], g_s, g_mu, r)
                if obj == 1:
                    na = 0
                    for p in range(m):
                        if (mask >> p) & 1:
                            posA[na] = g[p]
                            cA[na] = c[p]
                            na += 1
                    st, st_lo, st_up = _traj(posA, na, cA, A, Nu, w, False, W, 1.0, k1t[na], g_s, g_mu, r)
                    if st > 1e-12:
                        s = s / st                  # = 1 - R^2, as split_cost scores it
                    if st_lo > 1e-12:
                        lo = lo / st_up * (1.0 - 4.0 * _U)
                        up = up / st_lo * (1.0 + 4.0 * _U)
                    elif st_up > 1e-12:            # the exact ss_tot may lie on either side of the threshold
                        lo = min(lo / st_up * (1.0 - 4.0 * _U), lo)
                        up = max(up / 1e-12 * (1.0 + 4.0 * _U), up)
            if has_cov:
                cs, clo, cup = _covterm(g, m, c, Cc, sc, om, k1t[m], g_c)
                s += cs
                lo = (lo + clo) * (1.0 - 2.0 * _U)
                up = (up + cup) * (1.0 + 2.0 * _U)
            if lo < best_lo:
                best_lo = lo
            if s < best:
                best = s
                best_up = up
                best_mask = mask
            j = k - 1
            while j >= 0 and sel[j] == m - k + j:
                j -= 1
            if j < 0:
                break
            sel[j] += 1
            for i in range(j + 1, k):
                sel[i] = sel[i - 1] + 1
    if not seen:                             # every split puts bordering markets apart or breaks the gap
        return blocked, blocked, blocked, 0
    return best, best_lo, best_up, best_mask


@njit(cache=_CACHE)
def _score_all(n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c,
               gam, apart, sep, spend, tau, blocked, N):
    hi = min(2 * Q, n)
    width = max(hi, 1)
    members = np.full((N, width), -1, np.int32)
    cost = np.empty(N)
    cost_lo = np.empty(N)
    cost_up = np.empty(N)
    side_a = np.zeros(N, np.int32)
    g = np.empty(width, np.int64)
    c = np.empty(width)
    posA = np.empty(width, np.int64)
    cA = np.empty(width)
    r = np.empty(A.shape[1])
    sel = np.empty(width, np.int64)
    row = 0
    for m in range(2, hi + 1):
        for j in range(m):
            g[j] = j
        while True:
            s, lo, up, mk = _score_group(g, m, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot,
                                         tot_err, k1t, g_s, g_mu, g_c, gam, apart, sep, spend, tau, blocked, c, posA,
                                         cA, r, sel)
            for j in range(m):
                members[row, j] = g[j]
            cost[row] = s
            cost_lo[row] = lo
            cost_up[row] = up
            side_a[row] = mk
            row += 1
            j = m - 1
            while j >= 0 and g[j] == n - m + j:
                j -= 1
            if j < 0:
                break
            g[j] += 1
            for i in range(j + 1, m):
                g[i] = g[i - 1] + 1
    return members, cost, cost_lo, cost_up, side_a


def _prepare(Y, objective, weights, cov, cov_scales, cov_weights, width):
    """The arm's centred paths and the constants of the error bounds (module docstring)."""
    n, T = Y.shape
    use_w = objective == "weighted"
    w = np.ones(T)
    W = float(T)
    if use_w:
        w = np.ascontiguousarray(weights, dtype=float)
        if w.shape != (T,) or not np.isfinite(w).all() or (w < 0).any() or float(w.sum()) <= _EPS:
            raise ValueError("objective='weighted' needs T finite, nonnegative weights summing to more than 1e-12.")
        W = float(w.sum())
        mu = (Y @ w) / W
    else:
        mu = Y.mean(axis=1)
    A = np.ascontiguousarray(Y - mu[:, None])        # the levels removed first: the two-pass algorithm
    Nu = np.sqrt(np.einsum("ij,ij->i", A, A)) * (1.0 + _gamma(T + 3))
    sw = math.sqrt(float(w.max())) * (1.0 + 4.0 * _U) if use_w and T else 1.0
    tot = Y.sum(axis=1)
    tot_err = _gamma(max(T, 1)) * np.abs(Y).sum(axis=1) * (1.0 + _gamma(T + 1))
    if cov is None:
        Cc, sc, om, has_cov = np.zeros((n, 1)), np.ones(1), np.zeros(1), False
    else:
        C = np.asarray(cov, dtype=float)
        Cc = np.ascontiguousarray(C - C.mean(axis=0))   # a shift common to every unit leaves the difference exact
        sc = np.asarray(cov_scales, dtype=float)
        om = np.ones(C.shape[1]) if cov_weights is None else np.asarray(cov_weights, dtype=float)
        has_cov = True
    k1t = np.array([_k1(m) for m in range(width + 1)])
    gam = np.array([_gamma(k) for k in range(width + 3)])
    return dict(A=A, Nu=Nu, w=w, use_w=use_w, W=W, sw=sw, Cc=Cc, sc=sc, om=om, has_cov=has_cov, tot=tot,
                tot_err=tot_err, k1t=k1t, g_s=_gamma(T + 6), g_mu=_gamma(2 * T + 4), g_c=_gamma(Cc.shape[1] + 8),
                gam=gam)


#: What the compiled scorer returns for a group with no split that keeps bordering markets apart, before
#: :func:`blocked_cost` is known: no cost is negative.
_UNSPLIT = -1.0


def blocked_cost(n: int, largest: float) -> float:
    """The cost of a group with no split that keeps bordering markets out of opposite halves, in an arm of ``n``
    markets whose other groups' rigorous upper bounds are at most ``largest``: the least power of two above
    ``2 (n // 2 + 1) largest``, so between twice and four times ``(n // 2 + 1) largest``. A design has at most
    ``n // 2`` groups, so every design of groups that split costs less than any design holding a blocked group, and
    the exact optimum holds one only when no design avoids it. 1 when no group splits (``largest`` 0); infinite past
    the largest double.

    The power is taken above the exact product. A floating-point product can round up onto a power of two (``6 *
    (1/3)`` is ``2 - 2**-53`` and rounds to ``2.0``); that power is already above the exact product, so it is the
    answer, not the next one."""
    k = 2 * (n // 2 + 1)
    x = k * float(largest)
    if not x > 0.0:
        return 1.0
    if not math.isfinite(x):
        return math.inf
    m, e = math.frexp(x)
    if m == 0.5 and k * Fraction(largest) < Fraction(x):
        e -= 1
    return math.ldexp(1.0, e) if e <= 1023 else math.inf


def _split_shape(members: np.ndarray, side_a: np.ndarray, Q: int) -> np.ndarray:
    """``side_a`` with a blocked group's mask 0 replaced by its first split's: the first ``max(1, m - Q)`` positions
    in half A, so it reads as a split of 1 to Q markets a side."""
    out = np.asarray(side_a, dtype=np.int32).copy()
    zero = np.flatnonzero(out == 0)
    if zero.size:
        m = (members[zero] >= 0).sum(axis=1)
        out[zero] = (1 << np.maximum(1, m - Q)) - 1
    return out


def _borders_by_position(borders, idx: np.ndarray, n_rows: int):
    """``(apart, sep)`` for the compiled scorer: the arm's rows of ``borders`` (a boolean matrix over the panel's
    rows), or a 1 by 1 placeholder and False without it."""
    if borders is None:
        return np.zeros((1, 1), dtype=np.bool_), False
    B = np.asarray(borders, dtype=bool)
    if B.shape != (n_rows, n_rows):
        raise ValueError(f"borders must be {n_rows} by {n_rows}, one row and column per panel row; got {B.shape}.")
    return np.ascontiguousarray(B[np.ix_(idx, idx)]), True


#: The most an arm's spends may sum to under ``spend_gap``: every half's sum then stays below 2**1021 and every
#: group's below 2**1022, where the rule's error bound holds (:func:`_split_gap_ok`).
SPEND_LIMIT = 2.0 ** 1020


def _spend_gap_by_position(spend_gap, idx: np.ndarray, n_rows: int):
    """``(spend, tau)`` for the compiled scorer: ``spend_gap``'s spends (one per panel row) at the arm's rows, and its
    tau; a placeholder and -1 (off) without it. The arm's rows must ascend, so each half is summed in ascending row
    order, as :func:`split_meets_gap` sums a design's halves."""
    if spend_gap is None:
        return np.zeros(1), -1.0
    spend, tau = spend_gap
    S = np.asarray(spend, dtype=float)
    if S.shape != (n_rows,):
        raise ValueError(f"spend_gap needs one spend per panel row, {n_rows}; got shape {S.shape}.")
    if not np.isfinite(S).all():
        raise ValueError("spend_gap's spends must be finite.")
    if (S < 0.0).any():
        raise ValueError("spend_gap's spends must be nonnegative.")
    if not math.fsum(S) <= SPEND_LIMIT:
        raise ValueError("spend_gap's spends must sum to at most 2**1020; rescale them (the rule reads ratios).")
    tau = float(tau)
    if not 0.0 <= tau < 1.0:
        raise ValueError(f"spend_gap's tau must be in [0, 1); got {tau!r}.")
    if np.any(np.diff(idx) <= 0):
        raise ValueError("With spend_gap the arm's rows must be ascending.")
    return np.ascontiguousarray(S[idx]), tau


def split_meets_gap(spend: np.ndarray, side_a, side_b, tau: float) -> bool:
    """Whether a split's halves (panel rows; ``spend`` one per panel row) keep their spend within ``tau`` by the
    scorer's rule (:func:`_split_gap_ok`), each half summed in ascending row order as the scorer sums an arm."""
    a = {int(u) for u in side_a}
    g = np.array(sorted(a | {int(u) for u in side_b}), dtype=np.int64)
    mask = sum(1 << p for p, u in enumerate(g) if int(u) in a)
    return bool(_split_gap_ok(np.asarray(spend, dtype=float), g, int(g.size), mask, float(tau),
                              _gap_slack(int(g.size))))


def score_columns(
    unit_indices, Ypre: np.ndarray, max_size: int, objective: str = "ss_res",
    weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None, borders: Optional[np.ndarray] = None,
    spend_gap: Optional[Tuple[np.ndarray, float]] = None,
) -> ColumnPool:
    """Every group of 2 to 2Q of ``unit_indices`` with its best split, its cost, and rigorous lower and upper bounds
    on the exact cost, as :func:`.parallelism.enumerate_candidate_pairs` scores them. The arguments are that
    function's; ``Ypre``, ``cov`` and ``unit_weights`` are indexed by panel row.

    ``borders`` (a boolean matrix over the panel's rows, True where two markets share a border) keeps bordering
    markets out of opposite halves: each group's split is the cheapest of those with no border between its halves,
    and its lower bound the least over those splits. A group with no such split costs :func:`blocked_cost`, exactly
    (its bounds equal it), and reads as its first split; the pool stays complete.

    ``spend_gap`` ``(spend, tau)`` (``spend`` one nonnegative spend per panel row, summing to at most
    :data:`SPEND_LIMIT`; ``tau`` in [0, 1)) admits only splits whose halves' spend are within ``tau`` of the group's,
    |S_A - S_B| <= tau (S_A + S_B), by :func:`_split_gap_ok`: never refusing one that meets it exactly, admitting
    none past tau + 2c. With ``borders`` too, a split must meet both, and a group with none costs
    :func:`blocked_cost` as above. The arm's rows must then ascend."""
    if objective not in _OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {sorted(_OBJECTIVES)}.")
    if objective == "weighted" and weights is None:
        raise ValueError("objective='weighted' requires weights.")
    idx = np.asarray(unit_indices, dtype=int)
    n = idx.size
    N = count_columns(n, max_size)
    if N > MAX_COLUMNS:
        raise MlsynthEstimationError(
            f"PANGEO: {n} units at max_supergeo_size={max_size} make {N:,} candidate groups, more than the "
            f"{MAX_COLUMNS:,} the exact design scores; use a smaller max_supergeo_size (the estimator falls back to its "
            f"clustering heuristic past this size).")
    Y = np.asarray(Ypre, dtype=float)[idx]
    width = max(min(2 * int(max_size), n), 1)
    k = _prepare(Y, objective, weights, None if cov is None else np.asarray(cov, float)[idx], cov_scales,
                 cov_weights, width)
    u = np.ones(n) if unit_weights is None else np.asarray(unit_weights, dtype=float)[idx]
    apart, sep = _borders_by_position(borders, idx, np.asarray(Ypre).shape[0])
    spend, tau = _spend_gap_by_position(spend_gap, idx, np.asarray(Ypre).shape[0])
    members, cost, cost_lo, cost_up, side_a = _score_all(
        n, int(max_size), _OBJECTIVES[objective], k["A"], k["Nu"], k["w"], k["use_w"], k["W"], k["sw"], k["Cc"],
        k["sc"], k["om"], k["has_cov"], u, k["tot"], k["tot_err"], k["k1t"], k["g_s"], k["g_mu"], k["g_c"],
        k["gam"], apart, sep, spend, tau, _UNSPLIT, N)
    if sep or tau >= 0.0:
        blocked = cost == _UNSPLIT
        split = side_a != 0                          # a split chosen: not blocked, and not every split overflowing
        M = blocked_cost(n, float(cost_up[split].max()) if split.any() else 0.0)
        cost[blocked] = cost_lo[blocked] = cost_up[blocked] = M
        side_a = _split_shape(members, side_a, int(max_size))
    finite = np.isfinite(cost)
    if not finite.all():
        members, cost, side_a = members[finite], cost[finite], side_a[finite]
        cost_lo, cost_up = cost_lo[finite], cost_up[finite]
    return ColumnPool(idx, members, cost, side_a, bool(finite.all()), cost_lo, cost_up)


def _reduced_costs(members: np.ndarray, cost: np.ndarray, pi: np.ndarray, sigma: float) -> np.ndarray:
    pad = np.append(np.asarray(pi, dtype=float), 0.0)     # position -1 (padding) reads the 0
    rc = cost - sigma
    for j in range(members.shape[1]):
        rc = rc - pad[members[:, j]]
    return rc


@dataclass(frozen=True, init=False)
class _Rows:
    """Values on some rows of the pool, read as an array over the whole pool that is -inf off those rows: indexing
    with an array of rows or a mask returns what that array would, and ``numpy.asarray`` builds it. A branch's
    search reads only its own groups, and an array over the 4.6 million groups of a 40-geo Q = 3 arm cost 25 ms
    per branch to fill."""

    rows: np.ndarray
    values: np.ndarray
    size: int

    def __init__(self, rows, values, size):
        rows = np.asarray(rows, dtype=np.int64)
        order = np.argsort(rows, kind="stable")
        object.__setattr__(self, "rows", rows[order])
        object.__setattr__(self, "values", np.asarray(values, dtype=float)[order])
        object.__setattr__(self, "size", int(size))

    @property
    def shape(self):
        return (self.size,)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        idx = idx.astype(np.int64)
        out = np.full(idx.shape, -np.inf)
        if self.rows.size:
            pos = np.minimum(np.searchsorted(self.rows, idx), self.rows.size - 1)
            hit = self.rows[pos] == idx
            out[hit] = self.values[pos[hit]]
        return out

    def __array__(self, dtype=None, copy=None):
        full = np.full(self.size, -np.inf)
        full[self.rows] = self.values
        return full if dtype is None else full.astype(dtype)


def _rc_lower(pool: ColumnPool, pi: np.ndarray, sigma: float, cost_lo: Optional[np.ndarray] = None,
              rows: Optional[np.ndarray] = None) -> np.ndarray:
    """Rigorous lower bounds on every group's exact reduced cost: cost_lo (the pool's, or lower bounds on shifted
    costs) minus its duals and sigma, less the rounding of that sum of width + 1 terms (Rump 2010, Theorem 2.1).
    With ``rows``, only those groups are computed, to the same doubles, and returned as a :class:`_Rows`, -inf on
    every other row, a lower bound on any reduced cost: a branch's search reads only the groups its LP keeps."""
    pad = np.append(np.asarray(pi, dtype=float), 0.0)     # position -1 (padding) reads the 0
    apad = np.abs(pad)
    lo = pool.cost_lo if cost_lo is None else cost_lo
    members = pool.members
    if rows is not None:
        lo, members = lo[rows], members[rows]
    rc = lo - sigma
    mag = np.abs(lo) + sigma
    for j in range(members.shape[1]):
        rc = rc - pad[members[:, j]]
        mag = mag + apad[members[:, j]]
    rc = rc - 2.0 * _gamma(pool.members.shape[1] + 3) * (mag + np.abs(rc))
    if rows is None:
        return rc
    return _Rows(rows, rc, len(pool))


def lagrangian_bound(pool: ColumnPool, pi: np.ndarray, sigma: float, k: int) -> Tuple[float, np.ndarray]:
    """The Lagrangian bound of the module docstring at duals ``pi`` and ``sigma`` (clipped at 0) for the row
    ``sum(x) >= k``, and every group's reduced cost, both as rigorous lower bounds: the reduced costs from the costs'
    lower bounds less their rounding, the duals summed by ``math.fsum`` (correctly rounded), the negative reduced
    costs summed with the error bound of Rump (2010), Theorem 2.1, and the total formed in rationals and rounded
    down. A lower bound on every design's exact cost, for any duals."""
    sigma = max(float(sigma), 0.0)
    rc = _rc_lower(pool, pi, sigma)
    neg = np.minimum(rc, 0.0)
    s2 = float(neg.sum())
    e2 = (_gamma(max(neg.size, 1)) * float(np.abs(neg).sum()) + _ETA) * (1.0 + _gamma(max(neg.size, 1))) + _ETA
    s1 = math.fsum(float(x) for x in pi)
    L = Fraction(s1) - abs(Fraction(s1)) * Fraction(_U) + Fraction(sigma) * k + Fraction(s2) - Fraction(e2)
    return _down(L), rc


def _linprog(c: np.ndarray, **kw):
    """``scipy.optimize.linprog`` with HiGHS; when it does not return an optimum, run it once more with presolve off,
    as :func:`.mip._run_highs` does for the MIP. HiGHS's presolve returned "Solve error" (status 4) on a feasible
    98-column, 28-market root master in every repeat and at any thread count, and the simplex solved it with presolve
    off (fixture root_master_solve_error.json)."""
    res = linprog(c, **kw)
    if res.status == 0:
        return res
    return linprog(c, options={"presolve": False}, **kw)


def _master(pool: ColumnPool, cols: np.ndarray, cost: np.ndarray, n: int, k: int):
    rows = pool.members[cols]
    r, c = np.nonzero(rows >= 0)
    A = sp.csr_matrix((np.ones(r.size), (rows[r, c], r)), shape=(n, cols.size))
    res = _linprog(cost[cols], A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size)), b_ub=[-float(k)],
                   bounds=(0, 1), method="highs")
    if res.status != 0:  # the seed design is in every master, so it is feasible and bounded: a failure is HiGHS's
        raise MlsynthEstimationError(f"PANGEO: the root LP did not solve ({res.message}).")
    return (np.asarray(res.eqlin.marginals, dtype=float), -float(res.ineqlin.marginals[0]), float(res.fun),
            np.asarray(res.x, dtype=float))


def _support(members: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The groups an LP optimum gives positive weight, and their weights."""
    keep = x > PRIMAL_TOL
    return np.asarray(members[keep]), np.asarray(x[keep], dtype=float)


def root_lp(pool: ColumnPool, k: int) -> RootLP:
    """The LP over every group with the row ``sum(x) >= k``, by column generation from the seed design and the
    cheapest groups, adding the groups of most negative reduced cost each round until none is negative. The pool must
    be complete and admit a design (:func:`feasible`). Costs are scaled by the power of two of
    :func:`.mip._cost_scale`, since HiGHS's tolerances are absolute."""
    n = pool.unit_indices.size
    scale = mip._cost_scale(pool.cost)
    cost = pool.cost * scale
    tol = _RTOL * max(1.0, float(np.abs(cost).max()))
    in_pool = np.zeros(len(pool), dtype=bool)
    in_pool[[column_index(g, n) for g in seed_partition(n)]] = True
    first = min(len(pool), SEED_PER_UNIT * n)
    in_pool[np.argpartition(cost, first - 1)[:first]] = True
    rounds = 0
    while True:
        cols = np.flatnonzero(in_pool)
        pi, sigma, value, x = _master(pool, cols, cost, n, k)
        rounds += 1
        rc = _reduced_costs(pool.members, cost, pi, max(sigma, 0.0))
        out = np.where(in_pool, np.inf, rc)
        entering = np.flatnonzero(out < -tol)
        if entering.size == 0:
            break
        take = min(entering.size, BATCH_PER_UNIT * n)
        in_pool[entering[np.argsort(out[entering], kind="stable")[:take]]] = True
    pi, sigma = pi / scale, sigma / scale
    bound, rc = lagrangian_bound(pool, pi, sigma, k)
    pm, px = _support(pool.members[cols], x)
    return RootLP(pi, max(sigma, 0.0), rc, bound, value / scale, rounds, int(cols.size), pm, px)


def _search(pool: ColumnPool, root: RootLP, k: int, Q: int, node_limit: int, progress=None,
            gap=(0.0, 0.0)) -> dict:
    """The start design, then the proof search over the groups its upper bound z cannot exclude (reduced cost at
    most z - L, or T - L for the gap target T of ``gap``, the relative and absolute gaps the search may stop at). Returns the status, the best design's rows, the lower bound when proved, the nodes, the groups
    searched and the seconds. Both searches report to ``progress`` (:func:`.cover.new_progress`)."""
    t = time.perf_counter()
    start = cover.start_design(pool, root, k, Q, progress=progress)
    if start.rows.size:
        z_up = sum((Fraction(float(pool.cost_up[j])) for j in start.rows), Fraction(0))
        best = _up(z_up)
        keep = np.flatnonzero(root.reduced_costs <= _up(_cutoff(z_up, gap) - Fraction(root.bound)))
    else:
        best, keep = np.inf, np.arange(len(pool))
    res = cover.search(pool, root, keep, k, Q, best, node_limit, progress=progress, rel_gap=gap[0], abs_gap=gap[1])
    rows = res.rows if res.rows.size else start.rows
    return dict(search=res.status, rows=rows, lower=res.lower, nodes=start.nodes + res.nodes, kept=keep.size,
                seconds=time.perf_counter() - t)


def _incidence(members: np.ndarray, n: int) -> np.ndarray:
    """The groups-by-units incidence of ``members`` (rows padded with -1), as booleans."""
    inc = np.zeros((members.shape[0], n), dtype=bool)
    for t in range(members.shape[1]):
        ok = members[:, t] >= 0
        inc[np.flatnonzero(ok), members[ok, t]] = True
    return inc


def _clique_rows(x: np.ndarray, members: np.ndarray, cap: int = CLIQUE_PER_ROUND) -> List[Tuple[int, ...]]:
    """Cliques of the conflict graph on the support of the LP point ``x`` that it violates: groups pairwise sharing a
    unit, at least three of them, no unit common to all (a cover row already holds those), with ``sum x > 1``.

    Finding a violated clique is a maximum-weight clique problem, strongly NP-hard, and a graph on m vertices can
    have 3^(m/3) maximal cliques (Moon and Moser, Israel J. Math. 3 (1965) 23-28, Theorem 1), so the support's cliques are not
    listed (Atamturk, Nemhauser and Savelsbergh, "Conflict graphs in solving integer programming problems", EJOR 121
    (2000) 40-55, p. 50). The separation is the root-vertex scheme of Hoffman and Padberg as Marzi, Rossi and Smriglio
    state it ("Computational study of separation algorithms for clique inequalities", Soft Comput. 23 (2019)
    3013-3027, section 2, Algorithms 1 and 2): the roots in order of nondecreasing degree; a root whose weight plus
    its remaining neighbours' weights cannot pass 1 is skipped (Algorithm 1, step 5); otherwise its clique is grown
    greedily, the heaviest remaining neighbour first (Algorithm 2 with f = x, ties to the lower index); then the root
    leaves the graph. Each root costs at most its degree times the clique's size, so a round is polynomial in the
    support; the cliques it returns are valid cuts whether or not they are the most violated. Returns at most ``cap``
    of them, distinct, most violated first, as row indices of ``members``."""
    supp = np.flatnonzero(x > _EPS)
    sets = [frozenset(int(u) for u in members[j][members[j] >= 0]) for j in supp]
    w = [float(x[j]) for j in supp]
    m = supp.size
    adj = [set() for _ in range(m)]
    for a in range(m):
        for b in range(a + 1, m):
            if sets[a] & sets[b]:
                adj[a].add(b)
                adj[b].add(a)
    alive = set(range(m))
    out = []
    for i in sorted(range(m), key=lambda a: (len(adj[a]), a)):
        near = adj[i] & alive
        if w[i] + math.fsum(w[j] for j in near) - 1.0 > _VIOLATION:
            R, cand = [i], set(near)
            while cand:
                j = min(cand, key=lambda v: (-w[v], v))
                R.append(j)
                cand &= adj[j]
            v = math.fsum(w[a] for a in R) - 1.0
            key = tuple(sorted(int(supp[a]) for a in R))
            if len(R) >= 3 and v > _VIOLATION and not frozenset.intersection(*(sets[a] for a in R)):
                out.append((-v, key))        # distinct: every clique holds its root, which then leaves the graph
        alive.discard(i)
    out.sort()
    return [K for _, K in out[:cap]]


def _lift(K: Sequence[int], members: np.ndarray, order: np.ndarray, inc: Optional[np.ndarray] = None) -> np.ndarray:
    """The clique ``K`` (row indices of ``members``) grown greedily over ``order``: a group joins only when it meets
    every member so far, those added before it included. A group that meets only the members of ``K`` can miss
    another added group, and two such groups can be in one design. Returns the members, ``K`` first."""
    if inc is None:
        inc = _incidence(members, int(members.max()) + 1)
    out = [int(j) for j in K]
    ok = np.ones(inc.shape[0], dtype=bool)
    for j in out:
        ok &= inc[:, inc[j]].any(axis=1)
    ok[out] = False
    for j in order:
        j = int(j)
        if ok[j]:
            out.append(j)
            ok &= inc[:, inc[j]].any(axis=1)
            ok[j] = False
    return np.asarray(out, dtype=np.int64)


def _lp(pool: ColumnPool, cols: np.ndarray, units: np.ndarray, kk: int, cliques):
    """The LP over the groups ``cols`` covering ``units`` once each, with ``sum(x) >= kk`` when kk > 0 and a row
    ``sum x <= 1`` for each clique's members among ``cols`` (cliques with fewer than two are left out). Costs are
    scaled by the power of two of :func:`.mip._cost_scale`, as :func:`root_lp` does. Returns the result (None when
    it has no solution), the cliques kept as pool rows, and the scale."""
    n = int(pool.unit_indices.size)
    rows = pool.members[cols]
    r, c = np.nonzero(rows >= 0)
    relabel = -np.ones(n, dtype=np.int64)
    relabel[units] = np.arange(units.size)
    A = sp.csr_matrix((np.ones(r.size), (relabel[rows[r, c]], r)), shape=(units.size, cols.size))
    ub = [-np.ones(cols.size)] if kk > 0 else []
    rhs = [-float(kk)] if kk > 0 else []
    kept = []
    for K in cliques:
        row = np.isin(cols, K)
        if row.sum() >= 2:
            ub.append(row.astype(float))
            rhs.append(1.0)
            kept.append(cols[row])
    scale = mip._cost_scale(pool.cost[cols])
    kw = dict(A_ub=sp.csr_matrix(np.array(ub)), b_ub=rhs) if ub else {}
    res = _linprog(pool.cost[cols] * scale, A_eq=A, b_eq=np.ones(units.size), bounds=(0, 1), method="highs", **kw)
    return (res if res.status == 0 else None), kept, scale


def _shifted(pool: ColumnPool, cliques, mu: np.ndarray, rows: Optional[np.ndarray] = None) -> np.ndarray:
    """Rigorous lower bounds on every group's shifted cost, cost_lo plus the duals of the cliques it is in: the
    float sum of at most m + 1 terms (m the most cliques a group is in) less twice its rounding (Higham 2002,
    Lemma 3.1).

    With ``rows``, only those groups are computed, to the same doubles (m still counts every group's cliques), and
    returned as a :class:`_Rows`, -inf on every other row, a lower bound on any shifted cost. A branch's search
    reads only its groups and its fixed group, and the whole pool cost each branch 89 ms at the 4.6 million groups
    of a 40-geo Q = 3 arm."""
    pairs = list(zip(cliques, mu))
    shift = np.zeros(len(pool))
    for K, m in pairs:
        shift[K] += float(m)
    members = np.concatenate([np.asarray(K, dtype=np.int64) for K, _ in pairs]) if pairs else np.zeros(0, np.int64)
    most = int(np.unique(members, return_counts=True)[1].max()) if members.size else 0
    gam = 2.0 * _gamma(most + 2)
    if rows is None:
        return (pool.cost_lo + shift) - gam * (np.abs(pool.cost_lo) + shift)
    rows = np.asarray(rows, dtype=np.int64)
    c, d = pool.cost_lo[rows], shift[rows]
    return _Rows(rows, (c + d) - gam * (np.abs(c) + d), len(pool))


@dataclass(frozen=True)
class _Duals:
    """A residual LP's duals, in the form cover.search reads: ``pi`` over every unit (0 on covered ones), ``sigma``,
    rigorous lower bounds on every pool row's reduced cost, and the LP's cliques (pool rows) with their duals
    ``mu >= 0`` and rigorous lower bounds on every row's shifted cost (None without cliques). A branch's bounds are
    :class:`_Rows` over its own groups, -inf elsewhere."""

    pi: np.ndarray
    sigma: float
    reduced_costs: np.ndarray
    cliques: tuple = ()
    mu: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cost_lo: Optional[np.ndarray] = None


def _residual_lp(pool: ColumnPool, cols: np.ndarray, units: np.ndarray, kk: int, cliques=()):
    """The LP of :func:`_lp` and its Lagrangian bound. With cliques ``K`` and their duals ``mu >= 0``, every design
    ``x`` over ``cols`` costs

    .. math::

       c^\\top x = \\sum_G \\tilde c_G x_G - \\sum_K \\mu_K + \\sum_K \\mu_K s_K, \\qquad
       \\tilde c_G = c_G + \\sum_{K \\ni G} \\mu_K,

    with slack :math:`s_K = 1 - \\sum_{G \\in K} x_G \\ge 0`, so the bound of the module docstring on the shifted
    costs, less :math:`\\sum \\mu`, bounds the cost (Conforti et al. 2014, Proposition 8.1, p. 322; the cuts are those
    of Marzi, Rossi and Smriglio 2019). It is evaluated as :func:`lagrangian_bound` does, the shifted costs and
    reduced costs from the costs' lower bounds less their rounding, and the duals' sum exact. Returns
    ``(duals, L, value)``: the :class:`_Duals`, the bound as a rational, and the LP's value; None when the LP
    has no solution."""
    cols = np.asarray(cols, dtype=np.int64)
    units = np.asarray(units, dtype=np.int64)
    if cols.size == 0:
        return None
    res, kept, scale = _lp(pool, cols, units, kk, cliques)
    if res is None:
        return None
    n = int(pool.unit_indices.size)
    pi = np.zeros(n)
    pi[units] = np.asarray(res.eqlin.marginals, dtype=float) / scale
    marg = -np.asarray(res.ineqlin.marginals, dtype=float) / scale if (kk > 0 or kept) else np.zeros(0)
    sigma = max(float(marg[0]), 0.0) if kk > 0 else 0.0
    mu = np.maximum(marg[1 if kk > 0 else 0:], 0.0)
    duals, L = _bound_from(pool, cols, units, kk, kept, pi, sigma, mu)
    return duals, L, float(res.fun) / scale


def _bound_from(pool: ColumnPool, cols: np.ndarray, units: np.ndarray, kk: int, kept, pi: np.ndarray,
                sigma: float, mu: np.ndarray, restrict: bool = False, shift_rows: Optional[np.ndarray] = None):
    """The :class:`_Duals` and rigorous Lagrangian bound of :func:`_residual_lp` for multipliers ``pi`` (on
    ``units``), ``sigma >= 0`` (on ``sum(x) >= kk``) and ``mu >= 0`` (one per clique in ``kept``) over the groups
    ``cols``. Any multipliers of those signs give a valid bound (Conforti et al. 2014, Proposition 8.1, p. 322, and
    Remark 8.6, p. 324); optimal ones give the LP's value.
    With ``restrict`` the reduced costs are computed over ``cols`` only (:func:`_rc_lower`), and with ``shift_rows``
    the shifted costs over those rows only (:func:`_shifted`), which must hold ``cols``. Returns ``(duals, L)``,
    L a rational."""
    lo = _shifted(pool, kept, mu, rows=shift_rows) if kept else None
    rc = _rc_lower(pool, pi, sigma, lo, rows=cols if restrict else None)
    neg = np.minimum(rc[cols], 0.0)
    s2 = float(neg.sum())
    g = _gamma(max(neg.size, 1))
    e2 = (g * float(np.abs(neg).sum()) + _ETA) * (1.0 + g) + _ETA     # as lagrangian_bound: two products
    s1 = math.fsum(float(x) for x in pi[units])
    L = Fraction(s1) - abs(Fraction(s1)) * Fraction(_U) + Fraction(sigma) * kk + Fraction(s2) - Fraction(e2) \
        - sum((Fraction(float(m)) for m in mu), Fraction(0))
    return _Duals(pi, sigma, rc, tuple(kept), mu if len(kept) else np.zeros(0), lo), L


def _separate_cliques(pool: ColumnPool, keep: np.ndarray, k: int, rounds: Optional[int] = None) -> tuple:
    """Clique cuts for the LP over the groups ``keep`` (:func:`_lp` with ``sum(x) >= k``): each round solves the LP
    with the cuts so far, takes the violated cliques of its support (:func:`_clique_rows`) and lifts each over the
    kept groups in order of LP value, then cost (:func:`_lift`). At most ``rounds`` LPs (``CLIQUE_ROUNDS`` when
    None); it stops when a round adds no new clique. Returns the cliques as arrays of pool rows; empty when the
    groups cannot cover the arm."""
    rounds = CLIQUE_ROUNDS if rounds is None else int(rounds)
    keep = np.asarray(keep, dtype=np.int64)
    n = int(pool.unit_indices.size)
    if rounds <= 0 or keep.size == 0:
        return ()
    mem = pool.members[keep]
    inc = _incidence(mem, n)
    if not inc.any(axis=0).all():
        return ()
    cliques, seen = [], set()
    for _ in range(rounds):
        res, _, _ = _lp(pool, keep, np.arange(n), k, [keep[K] for K in cliques])
        if res is None:
            break
        order = np.lexsort((pool.cost_lo[keep], -res.x))
        new = []
        for K in _clique_rows(res.x, mem):
            lifted = np.sort(_lift(K, mem, order, inc))
            key = tuple(lifted.tolist())
            if key not in seen:
                seen.add(key)
                new.append(lifted)
        if not new:
            break
        cliques += new
    return tuple(keep[K] for K in cliques)


def _parent_lp(pool: ColumnPool, keep: np.ndarray, k: int, cliques):
    """The LP over the groups ``keep`` in the boxed form of :func:`solve_boxed_lp`: a row per unit (= 1), the
    cardinality row ``k <= sum(x) <= max(|keep|, k)`` (its upper bound never binds, since every x is at most 1), and a
    row ``0 <= sum x <= 1`` for each clique with at least two members among ``keep``. Returns ``(A, rl, ru,
    cliques)``, the cliques those rows hold, as pool rows."""
    n = int(pool.unit_indices.size)
    mem = pool.members[keep]
    r, c = np.nonzero(mem >= 0)
    blocks = [sp.csr_matrix((np.ones(r.size), (mem[r, c], r)), shape=(n, keep.size)),
              sp.csr_matrix(np.ones((1, keep.size)))]
    rl, ru, kept = [np.ones(n), [float(k)]], [np.ones(n), [float(max(keep.size, k))]], []
    for K in cliques:
        row = np.isin(keep, K)
        if row.sum() >= 2:
            blocks.append(sp.csr_matrix(row[None, :].astype(float)))
            rl.append([0.0])
            ru.append([1.0])
            kept.append(keep[row])
    return sp.vstack(blocks, format="csc"), np.concatenate(rl), np.concatenate(ru), kept


def _branches(pool: ColumnPool, root: RootLP, keep: np.ndarray, k: int, cliques=(), best_up: float = np.inf):
    """Every branch of :func:`_iter_branches`, as a list."""
    return list(_iter_branches(pool, root, keep, k, cliques, best_up))


def _iter_branches(pool: ColumnPool, root: RootLP, keep: np.ndarray, k: int, cliques=(),
                   best_up: float = np.inf):
    """The first level of the search, each branch with its residual LP. The search branches on the unit with the
    fewest kept groups (ties to the first unit); a branch fixes one of them, and the cover problem left over (the
    other units, the kept groups disjoint from it, at least k - 1 groups) is an LP relaxation of its own, with the
    ``cliques`` restricted to the groups left (a clique holding the fixed group has none left).

    That LP is the parent LP (:func:`_parent_lp`) with bounds changed: the fixed group at 1 and every group meeting
    it at 0. A child changes bounds only, so its basis matrix is the parent's and the parent's optimal basis stays
    dual feasible (Koberstein, "The Dual Simplex Method", PhD thesis, Paderborn, 2005, chapter 1, p. 2): the parent is
    solved once by :func:`solve_boxed_lp`, and each child starts from its
    optimal basis and inverse, with no factorization. A child stops as soon as its bound reaches ``best_up``
    (Pan, Linear Programming Computation, 2nd ed., Springer, 2023, Lemma 8.3.4, p. 216: the dual objective does not
    decrease), so a branch the incumbent prunes costs no more LP
    work than that. The duals at the point it stops, restricted to the units and cliques left, give the Lagrangian
    bound of :func:`_residual_lp` (:func:`_bound_from`): valid at any iterate, the residual LP's value at the
    child's optimum. Costs are scaled by the power of two of :func:`.mip._cost_scale`, as :func:`root_lp` does.

    Yields ``(row, bound, rows_left, duals)`` per branch, the bound covering the fixed group's cost lower bound, in
    the order of that cost; a branch with no feasible residual has bound infinity and no duals. Each branch's LP
    is solved when the branch is drawn, so a caller that stops early solves no more, and holds only the branches
    it keeps: a branch's duals carry two arrays over the whole pool, 74 MB at the 4.6 million groups of a 40-geo
    Q = 3 arm, and that arm's 1,519 branches held at once passed 14 GB."""
    keep = np.asarray(keep, dtype=np.int64)
    if keep.size == 0:
        return
    n = int(pool.unit_indices.size)
    inc = _incidence(pool.members[keep], n)
    g0 = int(np.argmin(inc.sum(axis=0)))
    order = np.flatnonzero(inc[:, g0])[np.argsort(pool.cost_lo[keep[inc[:, g0]]], kind="stable")]
    if order.size == 0:
        return
    A, rl, ru, kept = _parent_lp(pool, keep, k, cliques)
    scale = mip._cost_scale(pool.cost[keep])
    c = pool.cost[keep] * scale
    parent = solve_boxed_lp(c, A, rl, ru, np.zeros(keep.size), np.ones(keep.size))
    cutoff = float(best_up) * scale if np.isfinite(best_up) else None
    kk = max(int(k) - 1, 0)
    in_left = np.zeros(len(pool), dtype=bool)          # a child's groups, as a mask over the pool
    for a in order:
        # The generator's frame keeps its locals between draws, and the branches below that yield before an LP
        # (a group covering the arm, no group left, an infeasible child) would leave the previous branch's duals
        # and LP result bound here while the caller searches the new branch: up to 74 MB and 37 MB at the 4.6
        # million groups of a 40-geo Q = 3 arm. They are dropped as each draw starts.
        duals = res = None
        j = int(keep[a])
        G = inc[a]
        left_mask = ~inc[:, G].any(axis=1)
        left = keep[left_mask]
        units = np.flatnonzero(~G)
        lo_j = Fraction(float(pool.cost_lo[j]))
        if units.size == 0:
            yield (j, _down(lo_j) if kk == 0 else np.inf, left, None)
            continue
        if left.size == 0 or parent.status == "infeasible":
            yield (j, np.inf, left, None)
            continue
        lo = np.zeros(keep.size)
        up = left_mask.astype(float)
        lo[a] = up[a] = 1.0
        res = solve_boxed_lp(c, A, rl, ru, lo, up, basis=parent.basis, cutoff=cutoff)
        if res.status == "infeasible":
            yield (j, np.inf, left, None)
            continue
        y = res.y / scale
        pi = np.zeros(n)
        pi[units] = y[units]
        sigma = max(float(y[n]), 0.0) if kk > 0 else 0.0
        use, mu = [], []
        in_left[left] = True
        for K, m in zip(kept, np.maximum(-y[n + 1:], 0.0)):
            K_left = K[in_left[K]]
            if K_left.size >= 2:
                use.append(K_left)
                mu.append(float(m))
        in_left[left] = False
        duals, L = _bound_from(pool, left, units, kk, use, pi, sigma, np.asarray(mu, dtype=float), restrict=True,
                               shift_rows=np.append(left, j))     # the search reads the fixed group's too
        yield (j, _down(L + lo_j), left, duals)


def _reopt_budget(pool: ColumnPool, keep: np.ndarray, cap: Optional[int] = None) -> int:
    """The plain stage's node budget in :func:`_search_gated`: the children's columns, summed over the first level
    of :func:`_branches` (each child's LP has one column per group it keeps), so the plain search gets about as many
    nodes as re-optimisation would solve LP columns. 0 when no group is kept.

    With ``cap`` the count stops once it reaches the cap and returns ``min(count, cap)``: in full it costs the
    branches times the kept groups, and over a nearly whole pool (2.39 million groups at 36 geos and Q = 3, with
    the tens of thousands of branches that brings) that ran past half an hour, for a budget the gate then cut to
    its node limit."""
    keep = np.asarray(keep, dtype=np.int64)
    if keep.size == 0:
        return 0
    inc = _incidence(pool.members[keep], int(pool.unit_indices.size))
    g0 = int(np.argmin(inc.sum(axis=0)))
    total = 0
    for a in np.flatnonzero(inc[:, g0]):
        total += int((~inc[:, inc[a]].any(axis=1)).sum())
        if cap is not None and total >= cap:
            return int(cap)
    return total


def _branch_bounds(pool: ColumnPool, root: RootLP, keep: np.ndarray, k: int, Q: int):
    """Each first-level branch's fixed row and rigorous lower bound on every design holding it (:func:`_branches`)."""
    return [(j, b) for j, b, _, _ in _branches(pool, root, keep, k)]


def _search_reopt(pool: ColumnPool, root: RootLP, keep, k: int, Q: int, best_up: float,
                  node_limit: int, progress=None, gap=(0.0, 0.0)) -> "cover.CoverSearch":
    """The proof search with duals re-optimised one level down: a branch whose residual bound reaches the
    incumbent is pruned, and each other branch is searched with its residual LP's duals (:func:`_branches`), the
    incumbent and the node budget carried from branch to branch. Measured from the optimum at Q = 2, it placed
    0.88 million nodes against 2.89 million at 40 geos and 6.15 million against 10.35 million at 50; a second level
    halved the nodes again but cost 1,900 LPs and lost. Returns a :class:`.cover.CoverSearch`: when proved, its
    lower bound holds for every design over ``keep``. Each branch's search reports to ``progress``, whose total
    also counts each branch's fixed group, as the node count does. With a ``gap`` (relative, absolute), branches
    and nodes are pruned against the incumbent's gap target (:func:`.cover.gap_target`), and the lower bound is the
    least of the last incumbent's target and the branches' bounds."""
    keep = np.asarray(keep, dtype=np.int64)
    if keep.size == 0:                       # no group fits under the target, so no design lies below it
        return cover.CoverSearch("proved", keep, float(best_up),
                                 float(cover.gap_target(float(best_up), float(gap[0]), float(gap[1]))), 0)
    n = int(pool.unit_indices.size)
    held = np.zeros(n, dtype=bool)
    mem = pool.members[keep]
    held[mem[mem >= 0]] = True
    if not held.all():                                # a unit no kept group covers: no design over keep
        return cover.CoverSearch("proved", np.zeros(0, np.int64), float(best_up), float(best_up), 0)
    best, rows_best, lowest, nodes, status = float(best_up), np.zeros(0, np.int64), np.inf, 0, "proved"
    cliques = _separate_cliques(pool, keep, k)
    rel, ab = float(gap[0]), float(gap[1])
    for j, bound, left, duals in _iter_branches(pool, root, keep, k, cliques, best_up=cover.gap_target(best, rel, ab)):
        if bound >= cover.gap_target(best, rel, ab):
            continue
        if nodes + 1 > node_limit:                    # the fixed group is a node of its own
            status = "node_limit"
            break
        res = cover.search(pool, duals, left, k, Q, best, node_limit - nodes - 1, fixed=(j,), progress=progress,
                           rel_gap=rel, abs_gap=ab)
        nodes += res.nodes + 1
        if progress is not None:
            progress[cover.P_TOTAL] += 1.0
        if res.rows.size and res.upper < best:
            best, rows_best = res.upper, res.rows
        lowest = min(lowest, res.lower)
        if res.status == "node_limit":
            status = "node_limit"
            break
    return cover.CoverSearch(status, rows_best, best, float(min(cover.gap_target(best, rel, ab), lowest)), int(nodes))


def _search_gated(pool: ColumnPool, root: RootLP, keep, k: int, Q: int, best_up: float,
                  node_limit: int, progress=None, gap=(0.0, 0.0)) -> "cover.CoverSearch":
    """The second proof search: the plain search (:func:`.cover.search` with the root's duals) for at most
    :func:`_reopt_budget` nodes and at most ``cover.PLAIN_STAGE_LIMIT``, then, if that does not prove, the re-optimised search (:func:`_search_reopt`) with
    the rest of the node limit and the better incumbent. Re-optimisation solves one LP per branch, so it pays when
    the plain search is long and the branches few; when the incumbent is far above the optimum the branches are
    many and the plain search proves first. Measured on one thread on a 20-market arm at Q = 3 with the incumbent
    at, 20% above and twice the optimum, the plain stage proved in 0.01, 0.05 and 0.52 s, where re-optimisation
    alone took 0.74, 4.3 and 77 s; on three 40-market arms at Q = 2, started from the first MIP's design, the gated
    search proved in 2.8, 3.4 and 1.6 s, where the plain search alone took 2.9, 3.8 and 2.1 s. The children's
    columns grow with the arm: 16.6 million on a 40-geo Q = 3 arm, where the plain stage spent 273 s and
    proved nothing, so the plain stage stops at ``cover.PLAIN_STAGE_LIMIT``. Returns a
    :class:`.cover.CoverSearch` whose ``stage`` says which stage ended it. Both stages report to ``progress`` and
    prune against the ``gap`` target."""
    keep = np.asarray(keep, dtype=np.int64)
    budget = min(_reopt_budget(pool, keep, cap=int(node_limit)), int(node_limit), int(cover.PLAIN_STAGE_LIMIT))
    best, rows, nodes = float(best_up), np.zeros(0, np.int64), 0
    if budget > 0:
        first = cover.search(pool, root, keep, k, Q, best, budget, progress=progress, rel_gap=gap[0], abs_gap=gap[1])
        if first.status == "proved" or budget >= node_limit:
            return replace(first, stage="plain")
        nodes = first.nodes
        if first.rows.size and first.upper < best:
            best, rows = first.upper, first.rows
    rest = _search_reopt(pool, root, keep, k, Q, best, max(int(node_limit) - nodes, 0), progress=progress, gap=gap)
    if rest.rows.size:
        rows = rest.rows
    return cover.CoverSearch(rest.status, rows, rest.upper, rest.lower, nodes + rest.nodes, stage="reoptimised")


def _incumbent(pool: ColumnPool, designs) -> Tuple[Optional[Fraction], Optional[np.ndarray]]:
    """The design of least rigorous upper bound among ``designs`` (arrays of pool rows), its bound the sum of its
    groups' cost_up in rationals: ``(upper, rows)``. Empty designs are skipped and a tie keeps the earlier;
    ``(None, None)`` when every design is empty."""
    best_z, best_rows = None, None
    for rows in designs:
        if len(rows) == 0:
            continue
        z = sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))
        if best_z is None or z < best_z:
            best_z, best_rows = z, rows
    return best_z, best_rows


def _start_rows(start: Sequence[dict], idx: np.ndarray, max_size: int, k: int) -> np.ndarray:
    """The pool rows of a start design, or raise: every group of 2 to ``2 * max_size`` markets of the arm ``idx``,
    every market in exactly one group, at least ``k`` groups."""
    pos = {int(u): p for p, u in enumerate(idx)}
    n = idx.size
    rows, seen = [], []
    for g in start:
        members = [int(u) for u in np.asarray(g["members"]).ravel()]
        unknown = sorted(set(members) - set(pos))
        if unknown:
            raise MlsynthConfigError(f"The start design names market(s) {unknown} that are not in the arm.")
        if not 2 <= len(members) <= 2 * max_size:
            raise MlsynthConfigError(
                f"A start group of {len(members)} markets is not a pair of halves of at most {max_size} each.")
        seen += members
        rows.append(column_index(tuple(sorted(pos[u] for u in members)), n))
    if sorted(seen) != sorted(pos):
        raise MlsynthConfigError("The start design does not cover every market of the arm exactly once.")
    if len(rows) < k:
        raise MlsynthConfigError(f"The start design has {len(rows)} pairs, fewer than the {k} min_pairs asks for.")
    return np.asarray(rows, dtype=np.int64)


def _search_window(pool: ColumnPool, root: RootLP, keep, k: int, Q: int, best_up: float, node_limit: int,
                   progress=None, gap=(0.0, 0.0)) -> "cover.CoverSearch":
    """The best design over the first window, the groups ``keep`` that the first MIP would hold (the groups of least
    reduced cost and the seed partition), by the gated search (:func:`_search_gated`), cheaper than ``best_up``: its
    rows when it finds one, none when it proves the window holds nothing cheaper. Measured against HiGHS on the same
    window, single-threaded, it found the same designs: 3.4 s against 11.6 s on a 50-geo Q = 2 seasonal arm, 0.43 s
    against 5.8 s at 40 geos, and under 0.01 s against 4.1 and 7.1 s on 36- and 40-geo Q = 3 arms, where it proved
    from the quick search's design that the window held nothing cheaper."""
    return _search_gated(pool, root, keep, k, Q, best_up, node_limit, progress=progress, gap=gap)


def _ran_out(cert: dict, node_limit: int, work_limit: Optional[int]) -> str:
    """Which of the certificate's limits ended its rounds, and how, for its warning. When the rounds ended because
    less was left of a limit than the last round used (``cert["unfit"]``, :func:`_fit_exponent`), that limit is
    named; else a round was stopped, by the work limit when the rounds reached it and by the node limit
    otherwise."""
    names = {"nodes": f"certify_node_limit ({int(node_limit):,} nodes)",
             "work": None if work_limit is None else f"certify_work_limit ({int(work_limit):,} group visits)"}
    if cert["unfit"] is not None:
        return f"{names[cert['unfit']]} left too little for a further round"
    which = "work" if work_limit is not None and cert["work"] >= work_limit else "nodes"
    return f"{names[which]} ran out"


def _search_from(pool: ColumnPool, root: RootLP, k: int, Q: int, node_limit: int, z_up: Fraction,
                 rows: Sequence[int], progress=None, gap=(0.0, 0.0), work_limit: Optional[int] = None,
                 threads: Optional[int] = None) -> dict:
    """The proof over the groups a design's upper bound z_up cannot exclude, with that design as the incumbent: the
    volume-bound tree (:func:`.vtree.search`, at most ``node_limit`` and ``cover.VOLUME_NODE_LIMIT`` nodes), which
    bounds every node by its own problem where the gated search (:func:`_search_gated`) bounds every node by the
    root's duals, and at most ``work_limit`` group visits (None for no limit; :func:`.vtree.search` counts them and
    the result reports them as ``work``). The design is returned as the best when the tree finds none cheaper. The
    tree reports to ``progress``. ``threads`` runs it as deterministic rounds on that many threads (None, the serial
    tree; :func:`.vtree.search`). Measured from the optimum on seasonal arms, single-threaded, against the gated search: 17.5 s
    against 573 s at 40 geos and Q = 3, 0.71 s against 12.6 s at 50 geos and Q = 2, 0.25 s against 2.9 s at 36 geos
    and Q = 3."""
    t = time.perf_counter()
    work_limit = vtree.check_work_limit("work_limit", work_limit)
    keep = np.flatnonzero(root.reduced_costs <= _up(_cutoff(z_up, gap) - Fraction(root.bound)))
    res = vtree.search(pool, root, keep, k, _up(z_up), min(int(node_limit), int(cover.VOLUME_NODE_LIMIT)),
                       progress=progress, rel_gap=gap[0], abs_gap=gap[1], work_limit=work_limit, threads=threads)
    found = res.rows if res.rows.size else np.asarray(rows, dtype=np.int64)
    return dict(search=res.status, rows=found, lower=res.lower, nodes=res.nodes, work=int(res.work), kept=keep.size,
                stage=res.stage, seconds=time.perf_counter() - t)


def _fit_exponent(hist: Sequence[Tuple[float, Tuple[int, int]]], lefts: Tuple[int, Optional[int]],
                  target: float) -> Tuple[Optional[float], Optional[str]]:
    """The exponent e of the next certify round's cutoff :math:`L (1 + s)^e`, sized from the two rounds before it.

    ``hist`` holds the finished rounds in order, each ``(e, (nodes, group visits))``; ``lefts`` what is left of the
    node budget and of the work budget (None for no work limit); ``target`` the exponent of the round the schedule
    would run next (a whole step, or the incumbent's cutoff when that is nearer). A round stopped by its budget
    certifies nothing (:func:`_certify`), so the round is sized to finish. For each budget with a limit whose use
    grew over the last two rounds, from :math:`a` at :math:`e_0` to :math:`b` at :math:`e_1`, the use at e is
    predicted by the exponential through the two, :math:`b\\,(b/a)^{(e - e_1)/(e_1 - e_0)}` (a prediction past
    the range of a double counts as past every budget).

    - With fewer than two finished rounds, or when every such budget is predicted to fit ``target`` (use at most
      what is left), the result is ``(target, None)``.
    - When less is left of a budget than its last count b, no round can finish (a round restarts the tree, so it
      costs at least the round below it, whatever it finds), and the result is ``(None, budget)``.
    - Otherwise each budget predicted not to fit gives the exponent at which it is predicted to use the share
      :math:`\\phi` (``cover.CERTIFY_FIT``) of what is left of it,
      :math:`e_1 + (e_1 - e_0) \\ln(\\phi\\,\\mathrm{left}/b) / \\ln(b/a)`, and the result is the lowest of them
      with the budget that gave it (``"nodes"`` or ``"work"``). It lies strictly between :math:`e_1` and ``target``.
    - Unless a budget's share is at most its last count, so that it has no such exponent above :math:`e_1`: the
      result is then ``(target, None)``, the whole step tried with what is left.

    The prediction is of a round that finds no design. A round whose cutoff is above the optimum finds it and
    ends once every design below it is excluded, which costs about what a round at the optimum's own cutoff
    would: less than predicted, and within the budget whenever the optimum is below the budget's critical cutoff.
    A fitted round finishes the same way when the optimum is below its cutoff, so the fitted round gives up a
    proof only when the optimum lies between its cutoff and the critical one, :math:`\\ln(1/\\phi)/\\ln(b/a)`
    whole steps apart; and where no cutoff fits the share, the whole step is the only round that can find it. On
    the 40-geo seasonal arm with 20,000 nodes the seventeenth step was predicted at 7,394 nodes with 5,870 left,
    found the optimum and proved it with 5,196.

    The prediction is exact where the use grows by a fixed ratio a step, and a whole step is then taken exactly
    when it fits. Elsewhere it can miss either way: a round predicted to fit can be stopped, and a whole step
    predicted not to fit might have fitted. The cutoff sought is the critical cost of a budget in Helmert,
    Lattimore, Lelis, Orseau and Sturtevant (Iterative Budgeted Exponential Search, IJCAI 2019; arXiv:1907.13062v1,
    Section 3, p. 3): the least limit a depth-first search does not finish within the budget. They find it by an
    exponential then a binary search over searches stopped at the budget (their Algorithm 2, p. 5), which assumes
    no law of growth and costs several stopped searches; the fit here reads it off two finished rounds and costs
    none."""
    if len(hist) < 2:
        return target, None
    (e0, used0), (e1, used1) = hist[-2:]
    span = e1 - e0
    fit, binding, whole = None, None, False
    for name, a, b, left in zip(("nodes", "work"), used0, used1, lefts):
        if left is None or not b > a > 0:
            continue
        try:
            need = b * (b / a) ** ((target - e1) / span)
        except OverflowError:                        # a steep ratio over a short span: past every budget
            need = math.inf
        if need <= left:
            continue
        if left < b:
            return None, name
        room = cover.CERTIFY_FIT * left
        if room <= b:
            whole = True
            continue
        e = e1 + span * math.log(room / b) / math.log(b / a)
        if fit is None or e < fit:
            fit, binding = e, name
    return (target, None) if whole or fit is None else (fit, binding)


def _certify(pool: ColumnPool, root: RootLP, k: int, Q: int, z_up: Fraction, rows: Sequence[int], node_limit: int,
             progress=None, gap=(0.0, 0.0), work_limit: Optional[int] = None,
             threads: Optional[int] = None) -> dict:
    """The iterative cutoff after a proof stopped by its cap: each round runs the volume-bound tree
    (:func:`.vtree.search`) below a cutoff :math:`U = L (1 + s)^e` (L the root bound, s ``cover.CERTIFY_STEP``),
    capped at the incumbent's upper bound ``z_up``, over the groups U cannot exclude (:math:`\\bar c \\le U - L`),
    each round with what the earlier ones left of ``node_limit`` nodes and of ``work_limit`` group visits (None for
    no work limit; :func:`.vtree.search`) (Lichau, Dupas and Francois, Ann. Oper. Res. 366 (2026), p. 1196, raise a
    cutoff the same way).

    The first two rounds are the whole steps e = 1 and e = 2. From the third on, the next whole step i (or the
    incumbent's cutoff, when that is nearer) is taken when the two rounds before it predict that it fits what is
    left of both budgets; otherwise the round searches below the fitted cutoff between the last one proved and
    that step (:func:`_fit_exponent`), after which the same whole step is next again, or, when no cutoff fits
    the share of what is left, tries the whole step all the same; and when less is left of a budget than the last
    round used, the rounds end with budget left. With a root bound of zero every cutoff is zero, and the rounds
    are whole steps.

    A round that ends with no design proves every design costs at least the lesser of U and the tree's lowest leaf
    lower bound: a pruned node's bound is at least the double at or above U, and a leaf it reached and kept no
    design from has its own lower bound. The next round starts from it. A round that ends with a design proves
    that design optimal, since it searched every design below U (the round capped at ``z_up`` is the plain proof),
    and ends the rounds; so does a round stopped by the budget, which keeps any design it found and leaves the
    bound of the last finished round. Each round costs more than the one before (at 120 geos and Q = 2 a 1% step
    took 12 to 14 times the nodes), so the bound proved rises fast while far below the optimum and stalls near it,
    and a whole step started with too little left would spend it all and prove nothing.

    With a ``gap`` (relative, absolute), the last round is the one whose cutoff reaches the incumbent's gap target
    T (:func:`_cutoff`): it searches below T with the gap (:func:`.vtree.search`), so a design within the gap
    ends the rounds; the rounds below it search exactly.

    When T is at or below the root bound L, the incumbent is proved with no round, whatever is left of the budgets
    (the closed form, CLAUDE.md invariant 8). L is a rigorous lower bound on every design's exact cost
    (:class:`RootLP`, ``bound``; weak duality of the Lagrangian relaxation), so no design lies below T <= L and
    the incumbent is within the gap of L. A round there searches below T, where nothing is, and returns T, under
    L; at T <= 0 the exponent log(T / L) it is predicted at is undefined. A proof that starts under such a target
    ends at its root, so the rounds meet one only after a proof stopped by its cap, when the design it found, or
    POPMUSIC's improvement of it, brings the target under L, under a gap the noise stop (:mod:`.noise`) widened.

    Returns ``search`` (``"proved"`` or ``"node_limit"``), the best design's ``rows``, ``lower`` (a rigorous lower
    bound on every design, rounded down; the root bound when no round finished), ``cutoff`` (the highest cutoff a
    finished round proved, or the root bound), ``rounds``, ``fitted`` (the rounds run below a fitted cutoff),
    ``unfit`` (``"nodes"`` or ``"work"`` when the rounds ended because less was left of that budget than the last
    round used, else None), ``nodes``, ``work`` (the rounds' group visits), ``kept`` (the last round's groups),
    ``stage="certify"`` and ``seconds``."""
    t = time.perf_counter()
    work_limit = vtree.check_work_limit("work_limit", work_limit)
    wleft = None if work_limit is None else work_limit
    L = Fraction(root.bound)
    step = 1 + Fraction(cover.CERTIFY_STEP)
    best_rows = np.asarray(rows, dtype=np.int64)
    best_up = Fraction(z_up)
    lower = cutoff = L
    left, nodes, work, rounds, kept, i = int(node_limit), 0, 0, 0, 0, 1
    hist: List[Tuple[float, Tuple[int, int]]] = []
    fitted, unfit = 0, None
    status = "node_limit"
    T = _cutoff(best_up, gap)               # a round that changes the incumbent ends the rounds: T holds for each
    if T <= L:
        status = "proved"                   # the closed form: the root bound closes the gap, and no round runs
    while status == "node_limit" and left > 0 and (wleft is None or wleft > 0):
        U = L * step ** i
        e = target = float(i)
        if L > 0:
            if U >= T:
                target = math.log(float(T / L)) / math.log(float(step))
            e, binding = _fit_exponent(hist, (left, wleft), target)
            if e is None:
                unfit = binding
                break
            if e < target:
                U = L * Fraction(float(step) ** e)
                fitted += 1
        last = U >= T
        if last:
            U = best_up
        keep = np.flatnonzero(root.reduced_costs <= _up(min(U, T) - L))
        rg = gap if last else (0.0, 0.0)
        res = vtree.search(pool, root, keep, k, _up(U), left, progress=progress, rel_gap=rg[0], abs_gap=rg[1],
                           work_limit=wleft, threads=threads)
        rounds += 1
        nodes += int(res.nodes)
        left -= int(res.nodes)
        work += int(res.work)
        if wleft is not None:
            wleft -= int(res.work)
        kept = int(keep.size)
        if res.rows.size:
            best_rows = np.asarray(res.rows, dtype=np.int64)
            best_up = sum((Fraction(float(pool.cost_up[j])) for j in best_rows), Fraction(0))
        if res.status != "proved":
            break
        if res.rows.size or last:
            status = "proved"
            lower = min(Fraction(float(res.lower)), best_up)
            cutoff = U
            break
        lower = cutoff = min(U, Fraction(float(res.lower)))
        hist.append((e, (int(res.nodes), int(res.work))))
        if e == target:
            i += 1
    return dict(search=status, rows=best_rows, lower=_down(lower), cutoff=_down(cutoff), rounds=rounds,
                fitted=fitted, unfit=unfit, nodes=nodes, work=work, kept=kept, stage="certify",
                seconds=time.perf_counter() - t)


logger = logging.getLogger(__name__)
#: With ``verbose`` on, the seconds between two lines of a running search's counters (:class:`_Watch`).
LOG_INTERVAL = 2.0
#: The name of the thread that logs them.
LOG_THREAD = "pangeo-exact-log"


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so
    the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # pragma: no cover - pytest's caplog installs a handler
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)


def _g(x) -> str:
    """A bound for the log: ten significant digits, or ``none`` when there is none (None or infinite)."""
    return "none" if x is None or not math.isfinite(float(x)) else f"{float(x):.10g}"


def _design(pool: "ColumnPool", rows) -> str:
    """A design for the log: its cost, or ``no design``."""
    rows = np.asarray(rows, dtype=np.int64)
    return f"design {math.fsum(float(pool.cost[j]) for j in rows):.10g}" if rows.size else "no design"


class _Watch:
    """The log of :func:`solve_exact` while a compiled search runs. The searches write their counters into a
    progress array (:func:`.cover.new_progress`) and release the GIL, so a thread reads them as they change: every
    ``interval`` seconds, one line naming the stage (:meth:`begin`) with the current search's nodes, every search's
    total, the nodes per second since the last line, the incumbent's upper bound, the lowest leaf bound, the depth
    and the root branches started. In a stage that runs POPMUSIC's subproblem trees (``subproblems``), those
    counters are the current subproblem tree's, its incumbent far below the design's, and the line says so. Nothing
    is logged while the total stands still."""

    def __init__(self, progress: np.ndarray, interval: float):
        self.progress = progress
        self.interval = float(interval)
        self.stage = "start"
        self.subproblems = False
        self._total = float(progress[cover.P_TOTAL])
        self._t0 = self._t = time.perf_counter()
        self._halt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def begin(self, stage: str, subproblems: bool = False) -> None:
        """Name the stage the next lines belong to, and whether its counters are a subproblem tree's."""
        self.stage = stage
        self.subproblems = bool(subproblems)

    def poll(self) -> bool:
        """One line of the counters when the total moved since the last; True when it logged."""
        p = self.progress.copy()
        total = float(p[cover.P_TOTAL])
        if total == self._total:
            return False
        now = time.perf_counter()
        rate = (total - self._total) / max(now - self._t, 1e-9)
        sub = "subproblem " if self.subproblems else ""
        inc = (f"no {sub}design yet" if not math.isfinite(p[cover.P_INCUMBENT])
               else f"{sub}incumbent {p[cover.P_INCUMBENT]:.10g}")
        logger.info("%s: %s%s nodes, %s in all, %s nodes/s, %s, lowest leaf %s, depth %d, root branches %d/%d, %.1f s",
                    self.stage, sub, f"{int(p[cover.P_NODES]):,}", f"{int(total):,}", f"{rate:,.0f}", inc,
                    _g(p[cover.P_LOWEST]), int(p[cover.P_DEPTH]), int(p[cover.P_ROOT_DONE]),
                    int(p[cover.P_ROOT_TOTAL]), now - self._t0)
        self._total, self._t = total, now
        return True

    def _run(self) -> None:
        while not self._halt.wait(self.interval):
            self.poll()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=LOG_THREAD, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        self._thread.join()


def solve_exact(
    unit_indices, Ypre: np.ndarray, max_size: int, *, objective: str = "ss_res",
    weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None, min_pairs: int = 1, backend: str = "auto",
    mip_rel_gap: float = 0.0, mip_abs_gap: float = 0.0, solve: Optional[Callable] = None,
    search_node_limit: Optional[int] = None, progress: Optional[np.ndarray] = None,
    certify_node_limit: Optional[int] = None, popmusic_node_limit: Optional[int] = None,
    start: Optional[Sequence[dict]] = None, borders: Optional[np.ndarray] = None, verbose: bool = False,
    noise_block: Optional[int] = None, spend_gap: Optional[Tuple[np.ndarray, float]] = None,
    search_work_limit: Optional[int] = None, certify_work_limit: Optional[int] = None,
    popmusic_work_limit: Optional[int] = None, search_threads: Optional[int] = None,
):
    """The exact-cover design of one arm: every group scored (:func:`score_columns`), the root bound
    (:func:`root_lp`), and the MIP (``solve``, :func:`.mip.solve_partition` by default) over the groups the bound
    cannot exclude, as in the module docstring. Returns ``(chosen, diagnostics)`` as ``solve_partition`` does, its
    diagnostics with ``n_candidate_pairs`` and ``columns_scored`` (every group), ``columns_solved`` (the groups in the
    last MIP), ``lagrangian_bound``, ``lp_value``, ``lp_rounds``, ``mip_solves``, ``score_seconds`` and
    ``lp_seconds``; ``solve_seconds`` is the MIPs' total. An arm with no design, or with a group of non-finite cost,
    goes to one MIP over every group, which reports it as it reports the full enumeration.

    Before any MIP, the exact-cover search (:mod:`.cover`) looks for the design and a proof that it is optimal, the
    proof placing at most ``search_node_limit`` groups (``cover.SEARCH_NODE_LIMIT`` when None; 0 skips the search)
    and the start design's search at most ``cover.START_NODE_LIMIT``. It runs only
    with ``backend="auto"``: a backend named explicitly is a request for that MIP, and gets it. A proof returns
    the design with no MIP: ``backend`` is ``"search"``, ``mip_solves`` 0, ``dual_bound`` a rigorous lower bound on
    the optimum, ``objective_upper`` one above the design's exact cost and ``mip_gap`` the gap between them relative
    to the design's cost, as the MIP path reports it (absolute when that cost is 0).
    By default the search is the start design's (:func:`.cover.start_design`), then the proof
    (:func:`_search_from`) from that design (or ``start``, when lower), improved first by POPMUSIC (below): the quick search past the start and
    the first window's search are off (``cover.SEARCH_QUICK_LIMIT`` and ``cover.WINDOW_NODE_LIMIT`` are 0; the
    measurement is :mod:`.cover`'s, Defaults). With those caps set, a quick search stopped by its cap is followed by
    the search of the first window (:func:`_search_window`: the groups the first MIP would hold, searched from the
    quick search's design), and the proof runs from the best of the three designs. When none holds a design, the
    proof runs from the first MIP's, improved the same way. A proof stopped by the cap
    leaves the MIP loop to run as without it, and is not run again.
    ``window_search`` reports the window search's status (``"off"`` with no window budget), and ``search_start``
    where a proved design's proof began: ``"staged"`` (the quick search), ``"first_window"``, ``"quick_design"``
    (the start's search, and the quick search's when it has a budget) or ``"first_mip"``. ``search`` reports which
    happened
    (``"proved"``, ``"node_limit"``, ``"certified"``, ``"off"``, or ``"unavailable"`` without numba) and
    ``search_nodes`` the groups the search placed.

    A proof stopped by its cap is followed by the iterative cutoff (:func:`_certify`), placing at most
    ``certify_node_limit`` groups (``cover.CERTIFY_NODE_LIMIT`` when None). When its rounds prove the design, it is
    returned as above. When they end first (a round was stopped by a limit, or no further round was predicted to
    fit what a limit left), the best design is returned with no MIP: ``search`` is ``"certified"``, ``status``
    ``"certified_gap"``, ``dual_bound`` the highest bound the rounds proved and ``mip_gap`` the gap from the
    design's upper bound to it, and a :class:`.structures.PangeoCertifiedGapWarning` names the arm's gap, the limit
    and which of the two ended the rounds. ``certify_rounds`` and ``certify_nodes`` report the rounds, and
    ``certify_fitted`` how many of them searched below a cutoff fitted to a budget. ``certify_node_limit=0`` leaves
    a capped proof to the MIP loop.

    The proof, POPMUSIC and the certificate each also stop at a work limit, whichever of their two limits comes
    first: ``search_work_limit``, ``popmusic_work_limit`` and ``certify_work_limit``, in group visits (the groups the
    volume tree's steps read, :func:`.vtree.search`; None, the default, for no work limit). A node's cost follows
    the groups still open at it, so the node limits alone do not bound a stage's time: on the Trimmed Match example
    data (174 geos, Q = 2) one window's proof ran at 8 nodes a second and another's at 1,100. A stage stopped by its
    work limit returns as one stopped by its node limit, and a limit of 0 places no node (unlike a node limit of 0,
    it does not skip the stage). ``proof_work``, ``start_popmusic_work``, ``probe_work`` and ``noise_work`` (with
    ``noise_block``), ``popmusic_work`` and ``certify_work`` report each stage's group visits when it ran, and
    ``search_work`` their total.

    ``search_threads`` (None, the default, for the serial tree) runs the proof and every certify round as
    deterministic rounds on that many threads (:func:`.vtree.search`). The round schedule is fixed whatever the
    count, so a solve returns the same design, bound and counts on 1 thread as on 8; it visits the tree in another
    order than the serial tree, so its node counts differ from the default's, and its design can where two tie.
    POPMUSIC's subproblem trees are small and stay serial.

    Before the rounds, POPMUSIC (:func:`.popmusic.improve`) lowers the capped proof's design, placing at most
    ``popmusic_node_limit`` groups (``cover.POPMUSIC_NODE_LIMIT`` when None; 0 skips it), its clusters by the arm's
    pretest paths centred on their means; the rounds then start from its design, which is the one returned when they
    run out. ``popmusic_start`` (the upper bound it started from), ``popmusic_passes``, ``popmusic_subproblems``,
    ``popmusic_improved`` and ``popmusic_nodes`` report it, and its nodes count in ``search_nodes``.

    POPMUSIC also improves the design every proof starts from, with the same budget and paths, and the proof starts
    from its design and upper bound: ``start_popmusic_start``, ``start_popmusic_upper``, ``start_popmusic_passes``,
    ``start_popmusic_subproblems``, ``start_popmusic_improved`` and ``start_popmusic_nodes`` report it, and its nodes
    count in ``search_nodes``. The start designs come out of capped searches: on size-mixed panels (75 airports,
    Q = 2) the best of them was 18 to 92% above the optimum, which POPMUSIC reached on each of seven within 16,000 to
    246,000 nodes. When a capped proof keeps the design POPMUSIC returned, POPMUSIC does not run again after it: it is
    deterministic and would return that design.

    ``start`` is a design to start from (groups as ``candidates`` returns them, covering every market of the arm once,
    each of at most ``2 * max_size`` markets, at least the pairs ``min_pairs`` asks for): it joins the quick search's
    and the first window's designs as a candidate incumbent, and the proof runs from the best of them, the start on
    a tie (``search_start`` is ``"start_design"`` when that is the start). ``start_upper`` reports its rigorous upper bound.
    A MIP backend named explicitly, or a search switched off, does not use it.

    ``borders`` (:func:`score_columns`) keeps bordering markets out of opposite halves of one group, and
    ``spend_gap`` (:func:`score_columns`) keeps each group's halves' spend within its tau. A group with no such split
    costs :func:`blocked_cost`, so the design holds one only when no design avoids it (with a gap asked for, or a
    proof stopped by its cap, only when the search found none that does).

    ``mip_rel_gap`` and ``mip_abs_gap`` bind the search as they bind the MIP: every search stage prunes against
    the incumbent's gap target :math:`z - \\max(r |z|, a)` (:func:`.cover.gap_target`) and keeps only the groups whose
    reduced cost is below it, so a proof ends once no design below the target remains, with ``dual_bound`` the
    least of the target and the lowest leaf bound, or the root bound when that is higher (a target under the
    root bound proves nothing the root had not), and ``mip_gap`` at most the gap asked for. Both 0, the default,
    is the exact search. POPMUSIC is a local improvement and searches exactly.

    ``noise_block`` (None by default, the stop off) stops the proof and the certificate at the design cost's
    resolution (:mod:`.noise`). Once POPMUSIC has improved the design the proof starts from, the probe runs the proof
    from it at the gap asked for, on :data:`.noise.NOISE_PROBE` times the group visits POPMUSIC took on it, no more
    than one restart's share of ``popmusic_work_limit`` and no more than ``search_work_limit`` (:mod:`.noise`, The
    order). A probe that proves the design ends the run, which is then the exact solve visit for visit, the noise not
    measured; ``probe_work`` reports its visits. When it runs out, four restarts kick the design POPMUSIC returned by
    2, 4, 8 and 16 random two-market swaps and improve each by POPMUSIC, on a quarter of POPMUSIC's node and work
    budgets each (:func:`.noise.restarts`, on ``search_threads`` threads when set); the cheapest of the start, the
    restarts' designs and the probe's (a tie keeps the earlier) starts the proof. The far designs are the other
    designs the restarts returned, each once, whose cost is
    no further above the design's than the root bound is below it, and the noise is the median of the jackknife standard
    errors of their cost differences from the design, leaving out blocks of ``noise_block`` periods
    (:func:`.noise.design_noise`). The absolute gap of the proof and the certificate is raised to
    :data:`.noise.NOISE_SES` noises (a larger ``mip_abs_gap`` is kept). ``noise_se``, ``noise_gap`` (that absolute gap:
    the design returned is within it of the optimum, since the proof's bounds are rigorous whatever the noise is),
    ``noise_block``, ``noise_blocks``, ``noise_restarts``, ``noise_designs`` (far designs), ``noise_improved`` (a
    restart's design started the proof), ``noise_nodes`` and ``noise_work`` (the restarts' nodes and group visits,
    counted in ``search_nodes`` and ``search_work``) and ``noise_seconds`` report it, and ``noise_stopped`` is True when
    the proof or the certificate proved the design within the noise's gap and its bounds do not also prove it within the
    gap asked for. With no far design (one group, the restarts all returning the design or designs past the band,
    POPMUSIC off) or no estimate, ``noise_se`` is NaN and the gap is the one asked for. On a small arm POPMUSIC's
    clusters re-cover most of the markets exactly and the restarts often return the optimum, so the search stays exact
    there. A design proved before the restarts (by the quick search, the first MIP or the probe) is returned without
    them: the noise could only widen the gap of a proof that has ended or does not run, and the restarts cost up to a
    whole POPMUSIC budget, so ``noise_se`` is NaN, ``noise_restarts`` 0 and ``noise_gap`` the absolute gap asked for.
    Where the probe runs out the stop costs the run without it plus the probe's visits, on every panel measured, and
    can cost more than the exact solve. With no search (a
    MIP backend named explicitly, or ``search_node_limit=0``) there is no noise. A block that leaves fewer than two
    blocks of the window raises :class:`~mlsynth.exceptions.MlsynthDataError` before anything is scored, and
    ``objective="supergeo_total"``, a squared difference of totals, :class:`~mlsynth.exceptions.MlsynthConfigError`.

    ``progress`` (:func:`.cover.new_progress`) receives every search's counts while it runs; its total ends equal to
    ``search_nodes``. A caller that wants to watch reads the array from another thread.

    ``verbose`` (False by default, when nothing is emitted) logs the solve through this module's logger, at INFO,
    to stderr when no handler is configured (CLAUDE.md invariant 10): a line as each stage ends (the scoring, the
    root LP, the quick and window searches, POPMUSIC, the proof, the certificate, each MIP) and one for the result,
    and while a search runs, a line of its counters every ``LOG_INTERVAL`` seconds (:class:`_Watch`), read from
    ``progress`` or from an array of its own. The log changes nothing the solve returns."""
    if search_node_limit is None:
        search_node_limit = cover.SEARCH_NODE_LIMIT
    if isinstance(search_node_limit, bool) or not isinstance(search_node_limit, (int, np.integer)) \
            or search_node_limit < 0:
        raise MlsynthConfigError(
            f"search_node_limit must be a non-negative integer (0 skips the search); got {search_node_limit!r}.")
    if certify_node_limit is None:
        certify_node_limit = cover.CERTIFY_NODE_LIMIT
    if isinstance(certify_node_limit, bool) or not isinstance(certify_node_limit, (int, np.integer)) \
            or certify_node_limit < 0:
        raise MlsynthConfigError(
            f"certify_node_limit must be a non-negative integer (0 leaves a capped proof to the MIP loop); "
            f"got {certify_node_limit!r}.")
    if popmusic_node_limit is None:
        popmusic_node_limit = cover.POPMUSIC_NODE_LIMIT
    if isinstance(popmusic_node_limit, bool) or not isinstance(popmusic_node_limit, (int, np.integer)) \
            or popmusic_node_limit < 0:
        raise MlsynthConfigError(
            f"popmusic_node_limit must be a non-negative integer (0 skips POPMUSIC); got {popmusic_node_limit!r}.")
    works = tuple(vtree.check_work_limit(name, value) for name, value in (
        ("search_work_limit", search_work_limit), ("certify_work_limit", certify_work_limit),
        ("popmusic_work_limit", popmusic_work_limit)))
    threads = vtree.check_threads("search_threads", search_threads)
    cover._check_progress(progress)
    probe_share = 0
    if noise_block is not None:
        noise_block = noise.check_block(noise_block, np.asarray(Ypre).shape[1], objective)
        probe_share = noise.check_probe(noise.NOISE_PROBE)
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be True or False; got {verbose!r}.")
    args = (unit_indices, Ypre, max_size, objective, weights, cov, cov_scales, cov_weights, unit_weights, min_pairs,
            backend, mip_rel_gap, mip_abs_gap, solve, search_node_limit, certify_node_limit, popmusic_node_limit,
            start, borders, noise_block, probe_share, spend_gap, works, threads)
    if not verbose:
        return _exact(*args, progress, None)
    t = time.perf_counter()
    _ensure_handler()
    prog = cover.new_progress() if progress is None else progress
    watch = _Watch(prog, LOG_INTERVAL)
    watch.start()
    try:
        chosen, d = _exact(*args, prog, watch)
    finally:
        watch.stop()
    logger.info("result: design %s, lower bound %s, gap %s, %s, search %s, %s nodes, %d MIPs, %.2f s",
                _g(d.get("objective_value")), _g(d.get("dual_bound")), _g(d.get("mip_gap")), d.get("status"),
                d.get("search"), f"{int(d.get('search_nodes', 0)):,}", int(d.get("mip_solves", 0)),
                time.perf_counter() - t)
    return chosen, d


def _exact(unit_indices, Ypre, max_size, objective, weights, cov, cov_scales, cov_weights, unit_weights, min_pairs,
           backend, mip_rel_gap, mip_abs_gap, solve, search_node_limit, certify_node_limit, popmusic_node_limit,
           start, borders, noise_block, probe_share, spend_gap, works, threads, progress, watch: Optional[_Watch]):
    """:func:`solve_exact` on its checked arguments, its budgets resolved (``works`` the proof's, the certificate's
    and POPMUSIC's work limits, ``threads`` the proof's and the certificate's thread count, ``probe_share`` the
    checked :data:`.noise.NOISE_PROBE`, 0 with the stop off); ``watch`` (a :class:`_Watch`, None when silent) names
    each stage for the counters' lines and logs each stage's result."""
    say = logger.info if watch is not None else (lambda *a: None)
    begin = watch.begin if watch is not None else (lambda stage, subproblems=False: None)
    solve = mip.solve_partition if solve is None else solve
    kw = dict(return_diagnostics=True, backend=backend, mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap)
    t0 = time.perf_counter()
    pool = score_columns(unit_indices, Ypre, max_size, objective=objective, weights=weights, cov=cov,
                         cov_scales=cov_scales, cov_weights=cov_weights, unit_weights=unit_weights, borders=borders,
                         spend_gap=spend_gap)
    idx = pool.unit_indices
    n = idx.size
    extra = dict(n_candidate_pairs=len(pool), columns_scored=len(pool), score_seconds=time.perf_counter() - t0)
    say("scored %s groups of up to %d markets over %d markets, %.2f s", f"{len(pool):,}", 2 * max_size, n,
        extra["score_seconds"])
    if not (pool.complete and feasible(n, max_size, min_pairs)):
        chosen, d = solve(pool.candidates(), idx, min_pairs=min_pairs, **kw)
        # Not covered: a non-finite group holds a unit with a NaN path, which no design covers, so the
        # MIP above raises; a panel whose groups overflow only in part would reach here.
        d.update(extra, columns_solved=len(pool), lagrangian_bound=None,  # pragma: no cover
                 lp_value=None, lp_rounds=0, mip_solves=1, lp_seconds=0.0)
        return chosen, d  # pragma: no cover
    k = min_groups(n, max_size, min_pairs)
    start_rows = np.zeros(0, dtype=np.int64)
    if start is not None:
        start_rows = _start_rows(start, idx, max_size, k)
    t1 = time.perf_counter()
    root = root_lp(pool, k)
    lp_seconds = time.perf_counter() - t1
    L, rc = root.bound, root.reduced_costs               # rigorous lower bounds
    say("root LP: bound %.10g, LP value %.10g, %d rounds, %.2f s", L, root.lp_value, root.rounds, lp_seconds)
    seed = np.array([column_index(g, n) for g in seed_partition(n)])
    count = min(len(pool), max(FIRST_MIN, FIRST_PER_UNIT * n))        # the first window: the first MIP's groups
    delta = float(np.partition(rc, count - 1)[count - 1])
    pos = {int(u): p for p, u in enumerate(idx)}
    info = dict(search="off", search_nodes=0, search_start=None, search_work=0)
    search_work, certify_work, popmusic_work = works

    def count_work(key: str, work: int):
        """Adds a tree stage's group visits to ``info[key]`` and to the total, ``search_work``."""
        info[key] = info.get(key, 0) + int(work)
        info["search_work"] += int(work)
    if start_rows.size:
        info["start_upper"] = _up(sum((Fraction(float(pool.cost_up[j])) for j in start_rows), Fraction(0)))
        say("start design: upper bound %.10g", info["start_upper"])
    quick_rows = np.zeros(0, dtype=np.int64)          # the quick search's best design, when it found one
    gap = (mip_rel_gap, mip_abs_gap)                  # the searches' gap, checked before the first search

    def proved(found: dict, solves: int, mip_secs: float):
        """The design a finished search proved, reported as the MIP path reports one (its gap relative to the
        design's cost, absolute when that cost is 0)."""
        rows = found["rows"]
        if noise_block is not None and "noise_se" not in info:
            unmeasured()                              # proved before the proof began: no restarts
        chosen = pool.candidates(rows)
        upper = _up(sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0)))
        lower = min(max(found["lower"], L), upper)    # a gap search's own bound is its target; the root's is rigorous too
        z = math.fsum(float(pool.cost[j]) for j in rows)
        if noise_block is not None:
            # the noise ended the run when a proof closed the gap the noise widened past the one asked for (``gap``,
            # set by ``polish``) and its bounds do not also close the gap asked for. Both are needed: an exact proof
            # leaves upper - lower a few ulps above an asked gap of 0, and a proof under the widened gap can end at a
            # root bound that closes the asked gap too
            asked = max(float(mip_abs_gap), float(mip_rel_gap) * abs(float(upper)))
            info["noise_stopped"] = bool(found["search"] == "proved" and gap[1] > asked
                                         and float(upper) - float(lower) > asked)
        d = dict(path="exact_search", backend="search", solver_name="exact-cover search", status="optimal",
                 presolve_retry=False, mip_rel_gap_requested=float(mip_rel_gap),
                 mip_abs_gap_requested=float(mip_abs_gap), gap_enforced=True,
                 mip_gap=(upper - lower) / abs(z) if z != 0 else upper - lower, dual_bound=float(lower),
                 node_count=float(info["search_nodes"]), solve_seconds=mip_secs + found["seconds"])
        d.update({**extra, **info}, columns_solved=int(found["kept"]), lagrangian_bound=float(L),
                 lp_value=root.lp_value, lp_rounds=root.rounds, mip_solves=solves, lp_seconds=lp_seconds,
                 objective_value=z, objective_upper=upper, n_selected_pairs=len(chosen))
        return chosen, d

    polished = {}                                    # the design POPMUSIC returned on the proof's start

    def centred() -> np.ndarray:
        """The arm's pretest paths centred on their means, one row a market of the pool: POPMUSIC's clusters."""
        paths = np.asarray(Ypre, dtype=float)[idx]
        return paths - paths.mean(axis=1, keepdims=True)

    def improve_start(z_from: Fraction, rows_from: np.ndarray):
        """POPMUSIC on the proof's start: the design and upper bound the proof starts from, reported as
        ``start_popmusic_*``, its nodes counted in ``search_nodes``. A zero budget returns the start."""
        if popmusic_node_limit <= 0:
            return z_from, rows_from
        begin("POPMUSIC on the proof's start", subproblems=True)
        pm = popmusic.improve(pool, root, k, max_size, rows_from, centred(),
                              int(popmusic_node_limit), progress=progress, work_limit=popmusic_work)
        count_work("start_popmusic_work", pm["work"])
        say("POPMUSIC on the proof's start: %.10g -> %.10g, %d passes, %d subproblems, %s nodes",
            float(pm["start_upper"]), float(pm["upper"]), pm["passes"], pm["subproblems"], f"{pm['nodes']:,}")
        info["search_nodes"] += pm["nodes"]
        info.update(start_popmusic_start=float(pm["start_upper"]), start_popmusic_upper=float(pm["upper"]),
                    start_popmusic_passes=pm["passes"], start_popmusic_subproblems=pm["subproblems"],
                    start_popmusic_improved=pm["improved"], start_popmusic_nodes=pm["nodes"])
        rows = np.asarray(pm["rows"], dtype=np.int64)
        polished["rows"] = sorted(rows.tolist())
        return pm["upper"], rows

    def polish(z_from: Fraction, rows_from: np.ndarray):
        """The proof's start: improved by POPMUSIC (``improve_start``); with the stop, the probe (``probe``), which
        returns as ``found`` when it proved the design, and otherwise the restarts the noise is measured on and the
        gap the proof and the certificate close (``stop``), the proof starting from the cheapest of the restarts'
        incumbent and the probe's design (a tie keeps the restarts'). Returns ``(z, rows, found)``, ``found`` None
        unless the probe proved."""
        nonlocal gap
        z_from, rows_from = improve_start(z_from, rows_from)
        found = probe(z_from, rows_from)
        if found is not None and found["search"] == "proved":
            return z_from, rows_from, found
        gap, z, rows = stop(z_from, rows_from)
        if found is not None:
            z_p, rows_p = _incumbent(pool, [rows, np.asarray(found["rows"], dtype=np.int64)])
            if rows_p is not rows:
                say("the proof starts from the probe's %s", _design(pool, rows_p))
            z, rows = z_p, rows_p
        return z, rows, None

    def probe(z_from: Fraction, rows_from: np.ndarray) -> Optional[dict]:
        """With the stop, the proof before the restarts (:mod:`.noise`, The order): from POPMUSIC's design, at the gap
        asked for, on :data:`.noise.NOISE_PROBE` times the group visits POPMUSIC took on it, at most one restart's
        work budget and the proof's. Reported as ``probe_work``, its nodes counted in ``search_nodes``. None when
        it does not run: the stop off, a share of 0, or POPMUSIC visiting no group (switched off, or an arm of at
        most :data:`.popmusic.ALPHA` markets, where the restarts visit none either)."""
        budget = probe_share * int(info.get("start_popmusic_work", 0))
        if popmusic_work is not None:
            budget = min(budget, max(1, int(popmusic_work) // noise.NOISE_RESTARTS))
        if search_work is not None:
            budget = min(budget, int(search_work))
        if budget <= 0:
            return None
        begin("probe")
        found = _search_from(pool, root, k, max_size, int(search_node_limit), z_from, rows_from,
                             progress=progress, gap=gap, work_limit=budget, threads=threads)
        count_work("probe_work", found["work"])
        info["search_nodes"] += found["nodes"]
        say("probe on %s group visits: %s, %s nodes, %s, %.2f s", f"{budget:,}", found["search"],
            f"{found['nodes']:,}", _design(pool, found["rows"]), found["seconds"])
        return found

    def prove(z_from: Fraction, rows_from: np.ndarray, start: str) -> dict:
        """The proof from the design at ``rows_from`` (upper bound ``z_from``) at the gap ``polish`` set, reported
        as ``proof_work``, its nodes counted in ``search_nodes``."""
        begin("proof")
        found = _search_from(pool, root, k, max_size, int(search_node_limit), z_from, rows_from,
                             progress=progress, gap=gap, work_limit=search_work, threads=threads)
        count_work("proof_work", found["work"])
        say("proof from the %s design (%.10g): %s, %s nodes over %s groups, %.2f s", start, float(z_from),
            found["search"], f"{found['nodes']:,}", f"{found['kept']:,}", found["seconds"])
        info["search_nodes"] += found["nodes"]
        return found

    def unmeasured():
        """The stop's report for a design proved before any restart (by the quick search, the first MIP or the
        probe): no restarts, since the noise could only widen the gap of a proof that has ended or does not run.
        ``noise_se`` is NaN, ``noise_gap`` the absolute gap asked for and the counts 0."""
        info.update(noise_se=math.nan, noise_gap=float(mip_abs_gap), noise_block=noise_block,
                    noise_blocks=np.asarray(Ypre).shape[1] // noise_block, noise_restarts=0, noise_designs=0,
                    noise_improved=False, noise_stopped=False, noise_nodes=0, noise_work=0, noise_seconds=0.0)
        say("noise: not measured, the design was proved before the restarts; absolute gap %.6g", float(mip_abs_gap))

    def stop(z_from: Fraction, rows_from: np.ndarray):
        """The gap the proof and the certificate close, and the design they start from: the gap asked for and the
        design at ``rows_from`` (upper bound ``z_from``) without ``noise_block``. With it, the restarts from the
        design (:func:`.noise.restarts`, on POPMUSIC's budget), the cheapest of the design and theirs (a tie keeps
        the design), and the gap with its absolute part raised to NOISE_SES noises of that design, measured on the
        other designs (:func:`.noise.design_noise`), reported as ``noise_*``; the restarts' nodes count in
        ``search_nodes`` and their group visits in ``search_work``. Returns ``(gap, z, rows)``."""
        if noise_block is None:
            return gap, z_from, rows_from
        R = noise.NOISE_RESTARTS
        begin("restarts for the noise", subproblems=True)
        rs = noise.restarts(
            pool, root, k, max_size, rows_from, centred(), node_limit=int(popmusic_node_limit),
            work_limit=popmusic_work, threads=threads, progress=progress,
            report=lambda r, kick, x, nodes, work, secs: say(
                "noise restart %d of %d: kicked by %d swaps, POPMUSIC to %s, %s nodes, %.2f s", r + 1, R, kick,
                _design(pool, x), f"{nodes:,}", secs))
        count_work("noise_work", rs.work)
        info["search_nodes"] += rs.nodes
        z, rows = z_from, rows_from
        z_new, rows_new = _incumbent(pool, [rows_from, *rs.designs])
        if rows_new is not rows_from:
            z, rows = z_new, rows_new
        nz = noise.design_noise(pool, rows, [rows_from, *rs.designs], Ypre, noise_block, bound=L,
                                objective=objective, weights=weights, unit_weights=unit_weights)
        ab = max(float(mip_abs_gap), noise.NOISE_SES * nz.se) if np.isfinite(nz.se) else float(mip_abs_gap)
        info.update(noise_se=nz.se, noise_gap=ab, noise_block=nz.block, noise_blocks=nz.blocks,
                    noise_restarts=len(rs.designs), noise_designs=nz.designs, noise_improved=rows is not rows_from,
                    noise_stopped=False, noise_nodes=rs.nodes, noise_seconds=rs.seconds)
        say("noise: %.6g, the median standard error over %d far designs of %d restarts, %d blocks of %d periods; "
            "absolute gap %.6g%s", nz.se, nz.designs, len(rs.designs), nz.blocks, nz.block, ab,
            f"; the proof starts from a restart's {_design(pool, rows)}" if rows is not rows_from else "")
        return (mip_rel_gap, ab), z, rows

    def finish(found: dict, solves: int, mip_secs: float, start: str):
        """After a proof stopped by its cap: POPMUSIC on its design, then the iterative cutoff from POPMUSIC's,
        which proves the design (reported as :func:`proved` reports one) or runs out and returns it with the gap it
        certified, warning. POPMUSIC is deterministic, so it is skipped when the proof kept the design POPMUSIC
        returned on its start: it would return that design again."""
        z_c, rows_c = _incumbent(pool, [np.asarray(found["rows"], dtype=np.int64)])
        if popmusic_node_limit > 0 and sorted(np.asarray(rows_c).tolist()) != polished.get("rows"):
            begin("POPMUSIC on the capped proof's design", subproblems=True)
            pm = popmusic.improve(pool, root, k, max_size, rows_c, centred(),
                                  int(popmusic_node_limit), progress=progress, work_limit=popmusic_work)
            count_work("popmusic_work", pm["work"])
            say("POPMUSIC on the capped proof's design: %.10g -> %.10g, %d passes, %d subproblems, %s nodes",
                float(pm["start_upper"]), float(pm["upper"]), pm["passes"], pm["subproblems"], f"{pm['nodes']:,}")
            info["search_nodes"] += pm["nodes"]
            info.update(popmusic_start=float(pm["start_upper"]), popmusic_passes=pm["passes"],
                        popmusic_subproblems=pm["subproblems"], popmusic_improved=pm["improved"],
                        popmusic_nodes=pm["nodes"])
            z_c, rows_c = pm["upper"], np.asarray(pm["rows"], dtype=np.int64)
        begin("certificate")
        cert = _certify(pool, root, k, max_size, z_c, rows_c, int(certify_node_limit), progress=progress, gap=gap,
                        work_limit=certify_work, threads=threads)
        count_work("certify_work", cert["work"])
        say("certificate: %s, %d rounds, %s nodes, lower bound %.10g, %.2f s", cert["search"], cert["rounds"],
            f"{cert['nodes']:,}", float(cert["lower"]), cert["seconds"])
        info["search_nodes"] += cert["nodes"]
        info.update(certify_rounds=cert["rounds"], certify_nodes=cert["nodes"], certify_fitted=cert["fitted"])
        if cert["search"] == "proved":
            info.update(search="proved", search_start=start)
            return proved(cert, solves, mip_secs)
        info["search"] = "certified"
        chosen, d = proved(cert, solves, mip_secs)
        d.update(status="certified_gap")
        limit = _ran_out(cert, certify_node_limit, certify_work)
        warnings.warn(
            f"PANGEO: the exact design of an arm of {n} markets is returned within a certified gap of "
            f"{d['mip_gap']:.2%} of its cost (dual bound {d['dual_bound']:.6g}): {limit} before the proof "
            f"finished.",
            PangeoCertifiedGapWarning, stacklevel=3)
        return chosen, d
    if backend != "auto":
        pass                                          # a MIP backend asked for by name
    elif search_node_limit > 0 and not cover._NUMBA:
        info["search"] = "unavailable"   # pragma: no cover - the suite runs with numba installed
    elif search_node_limit > 0:
        cover.check_gap(mip_rel_gap, mip_abs_gap)
        quick = min(int(cover.SEARCH_QUICK_LIMIT), int(search_node_limit))
        begin("quick search")
        found = _search(pool, root, k, max_size, quick, progress=progress, gap=gap)
        say("quick search: %s, %s nodes over %s groups, %s, %.2f s", found["search"], f"{found['nodes']:,}",
            f"{found['kept']:,}", _design(pool, found["rows"]), found["seconds"])
        info.update(search=found["search"], search_nodes=found["nodes"])
        quick_rows = np.asarray(found["rows"], dtype=np.int64)
        if found["search"] == "proved":
            info["search_start"] = "staged"
            return proved(found, 0, 0.0)
        # the first window, searched from the quick search's design instead of solved by a MIP, and the proof from
        # the better of the two designs: at Q = 2 the window can hold the optimum where the quick design is 8.7%
        # above it (a 50-geo arm), and at Q = 3 the quick design can be the optimum where the window's best is 920.
        # Off by default (cover.WINDOW_NODE_LIMIT 0): POPMUSIC on the proof's start does what the window did there
        window_rows = np.zeros(0, dtype=np.int64)
        info["window_search"] = "off"
        if min(int(cover.WINDOW_NODE_LIMIT), int(search_node_limit)) > 0:
            window = np.union1d(np.flatnonzero(rc <= delta), seed)
            z_q, _ = _incumbent(pool, [quick_rows])
            begin("window search")
            found_w = _search_window(pool, root, window, k, max_size, _up(z_q) if z_q is not None else np.inf,
                                     min(int(cover.WINDOW_NODE_LIMIT), int(search_node_limit)), progress=progress,
                                     gap=gap)
            say("window search over %s groups: %s, %s nodes, %s", f"{window.size:,}", found_w.status,
                f"{found_w.nodes:,}", _design(pool, found_w.rows))
            info.update(search_nodes=info["search_nodes"] + found_w.nodes, window_search=found_w.status)
            window_rows = np.asarray(found_w.rows, dtype=np.int64)
        z_from, rows_from = _incumbent(pool, [start_rows, window_rows, quick_rows])   # a tie keeps the start
        if rows_from is not None:
            start = ("first_window" if rows_from is window_rows else "quick_design" if rows_from is quick_rows
                     else "start_design")
            z_from, rows_from, found = polish(z_from, rows_from)
            if found is None:
                found = prove(z_from, rows_from, start)
            info["second_search"] = found["stage"]
            if found["search"] == "proved":
                info.update(search="proved", search_start=start)
                return proved(found, 0, 0.0)
            if certify_node_limit > 0:
                return finish(found, 0, 0.0, start)

    def upper(chosen) -> Fraction:
        """A rigorous upper bound on a design's exact cost: the sum of its groups' cost_up, in rationals."""
        rows = [column_index(tuple(sorted(pos[int(u)] for u in c["members"])), n) for c in chosen]
        return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))

    best = last = None
    solves, mip_seconds = 0, 0.0
    while True:
        keep = np.union1d(np.flatnonzero(rc <= delta), seed)
        begin("MIP")
        chosen, d = solve(pool.candidates(keep), idx, min_pairs=k, **kw)
        solves += 1
        mip_seconds += float(d["solve_seconds"])
        say("MIP %d over %s groups: %.10g (%s), %.2f s", solves, f"{keep.size:,}", d["objective_value"],
            d.get("status"), float(d["solve_seconds"]))
        last = d
        if best is None or d["objective_value"] < best[1]["objective_value"]:
            best = (chosen, d, upper(chosen))
        margin = best[2] - Fraction(L)                 # exact: every group left out has rc_lo > delta
        if margin <= Fraction(delta) or keep.size >= len(pool):
            break
        if solves == 1 and info["search"] == "node_limit" and "second_search" not in info:
            # the proof from the first MIP's design, when the quick search stopped before holding any design
            mip_rows = np.asarray([column_index(tuple(sorted(pos[int(u)] for u in c["members"])), n)
                                   for c in best[0]], dtype=np.int64)
            z_from, rows_from, found = polish(*_incumbent(pool, [mip_rows]))
            if found is None:
                found = prove(z_from, rows_from, "first_mip")
            info["second_search"] = found["stage"]
            if found["search"] == "proved":
                info.update(search="proved", search_start="first_mip")
                return proved(found, solves, mip_seconds)
            if certify_node_limit > 0:
                return finish(found, solves, mip_seconds, "first_mip")
        # at most GROWTH times the groups, and never past z - L: a first design far above the optimum would
        # otherwise admit almost every group at once
        count = min(len(pool), count * GROWTH)
        delta = min(_up(margin), float(np.partition(rc, count - 1)[count - 1]))
    chosen, d, z_up = best
    if noise_block is not None and info["search"] != "off" and "noise_se" not in info:
        unmeasured()            # a search ran and the first MIP proved its design before any proof: no restarts
    z = d["objective_value"]
    d = dict(d)
    if d is not last and last.get("dual_bound") is not None:
        # the last MIP held every design cheaper than this one, so its bound bounds the optimum
        d["dual_bound"] = last["dual_bound"]
        d["mip_gap"] = (abs(z - last["dual_bound"]) / abs(z)) if z != 0 else last.get("mip_gap")
    d.update({**extra, **info}, columns_solved=int(keep.size), lagrangian_bound=float(L), lp_value=root.lp_value,
             lp_rounds=root.rounds, mip_solves=solves, solve_seconds=mip_seconds, lp_seconds=lp_seconds,
             objective_value=float(z), objective_upper=_up(z_up), n_selected_pairs=len(chosen))
    return chosen, d
