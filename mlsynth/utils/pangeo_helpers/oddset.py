"""Odd-set cuts at PANGEO's root LP: a tighter bound for the stored exact path, formed once and only when asked.

The cut. Let S be a set of markets with :math:`|S|` odd. In an exact cover x the groups' intersections with S sum
to :math:`|S|`, so at least one group meets S in an odd number of markets:

.. math:: \\sum_{G : |G \\cap S| \\text{ odd}} x_G \\ge 1.

For pairs (Q = 1) a pair meets S oddly exactly when it has one end in S, and the cut is the odd-set constraint
:math:`x(\\delta(S)) \\ge 1` of Edmonds' description of the perfect matching polytope (Edmonds, "Maximum matching
and a polyhedron with 0,1-vertices", J. Res. NBS 69B (1965) 125-130; the polyhedron is the paper's title result,
and its page was not checked here). The argument above needs nothing from it: it is the parity of a sum.

Separation. An LP point x violates the cut of S by the most it can, 1, when no group of its support meets S
oddly: when :math:`a_G^\\top s \\equiv 0 \\pmod 2` for every support group G, with :math:`a_G` and s the 0/1 vectors
of G and S over the markets, and :math:`|S|` is odd. Those s are the odd vectors of the null space over GF(2) of
the matrix whose rows are the support's :math:`a_G`. :func:`odd_sets` reduces those rows to their reduced row
echelon form over GF(2) (a row's pivot its lowest market), reads the null space's basis off its free columns, keeps
the odd basis vectors and makes each even one odd by adding the odd one of fewest markets, and returns at most
``cap`` of them, smallest first. The support of a basic LP point has at most n + 1 + c groups (n markets, the count
row, c cuts), and the elimination holds each row as a Python integer, so that a row operation is one XOR.

The bound. With multipliers :math:`\\pi` on the cover rows, :math:`\\sigma \\ge 0` on the count row
:math:`\\sum_G x_G \\ge k` and :math:`\\mu_S \\ge 0` on the cuts, every exact cover x of at least k groups costs

.. math:: c^\\top x = \\sum_u \\pi_u + \\sigma \\textstyle\\sum_G x_G + \\sum_S \\mu_S \\sum_{G \\text{ odd in } S} x_G
          + \\sum_G \\bar c_G x_G \\ge \\sum_u \\pi_u + \\sigma k + \\sum_S \\mu_S + \\sum_G \\min(0, \\bar c_G),

with :math:`\\bar c_G = c_G - \\pi^\\top a_G - \\sigma - \\sum_{S : G \\text{ odd in } S} \\mu_S`: weak duality of
the Lagrangian relaxation, a lower bound at any multipliers of the right signs (Neumaier and Shcherbina, "Safe
bounds in linear and mixed-integer linear programming", Math. Program. A 99 (2004) 283-296, section 3,
eqs. (2)-(5), pp. 286-287, the bounds :math:`0 \\le x \\le 1` the variable bounds there). It is evaluated as the
root's is (:func:`.columns.lagrangian_bound`): each reduced cost from the cost's lower bound, less the rounding of
its sum of at most width + c + 2 terms (Rump, "Verification methods: rigorous results using floating-point
arithmetic", Acta Numerica 19 (2010), Theorem 2.1), the negative ones summed with the same theorem's bound, the
cut multipliers summed exactly in rationals, and the total rounded down. With no cut multiplier positive it is the
root's bound, to the bit.

Scope. A design costing below U uses only groups whose root reduced cost is at most :math:`U - L` (L the root's
bound): each of its groups' reduced cost is at most its cost less L. So the cut LP needs only the scope
:math:`K = \\{G : \\bar c^{\\text{root}}_G \\le U - L\\}`, with the incumbent's groups (which lie in it, and keep the
master feasible), and its bound :math:`L_K`, the sum of the negative reduced costs taken over K alone, holds for
every design whose groups all lie in K, so for every design below U: the only designs the start's POPMUSIC, the
proof and the certificate look for. Pricing skips the rows outside K and the bound pass reads K alone. U is the
first asker's incumbent (:class:`LazyCuts`); an ask above it gets no cut root.

The filter. A group of a design below a cutoff T has root reduced cost at most T - L and cut reduced cost at most
T - L_K, so both pairs exclude groups and a group is kept only when both admit it:
:math:`\\max(\\bar c^{\\text{root}}_G, \\bar c^{\\text{cut}}_G + L_K - L) \\le T - L`, one vector read at the root's
bound (:func:`combined_filter`), with :math:`L_K - L` and the sum rounded down so that a group both admit passes.
The vector is a filter, not a path budget: the shift :math:`L_K - L` is the bound's, counted once along a path, and
summing it a group would overcount. The proof and the certificate budget their paths with the cut pair
(:math:`\\bar c^{\\text{cut}}`, :math:`L_K`) and start the volume tree from the root's duals.

The master. One HiGHS model (``highspy``), its columns and cut rows added in place and each solve warm-started from
the last basis, when highspy is installed (``MASTER``); otherwise the restricted master is solved afresh by
``scipy.optimize.linprog`` each time. Both return a basic optimum; any of their duals give a valid bound, so a
master that fails to solve ends the phase at the last duals it returned.
"""
from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from ...exceptions import MlsynthConfigError
from . import columns, mip

try:  # numba is the optional ``fast`` extra; without it the same code runs as Python
    from llvmlite import ir as _ir
    from numba import njit, types as _types
    from numba.extending import intrinsic as _intrinsic

    @_intrinsic
    def _cttz(typingctx, x):
        """The count of trailing zeros of a nonzero uint64, the index of its lowest set bit: one instruction (LLVM's
        ``cttz``, flagged as never given zero, since the passes call it only on a nonzero word)."""
        def codegen(context, builder, signature, args):  # pragma: no cover - runs at compile time, cached after
            return builder.cttz(args[0], _ir.Constant(_ir.IntType(1), 1))
        return _types.uint64(_types.uint64), codegen
except ImportError:  # pragma: no cover - the suite runs with numba installed
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

    def _cttz(x):
        x = int(x)
        return (x & -x).bit_length() - 1

try:
    import highspy
    _HIGHSPY = True
except ImportError:  # pragma: no cover - the extra is installed where the HiGHS master is tested
    _HIGHSPY = False

#: Compiled code is cached on disk only under this module name (as in :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.oddset"
_CACHE = __name__ == CANONICAL_NAME

#: Odd sets added a separation, at most.
PER_ROUND = 32
#: Cut rounds on the restricted master between two pricing passes, at most, and alternations of the two, at most.
#: They bound the phase's LPs; on the 40 OSD draws at 28 markets and the 12 trajectory arms none was reached.
ROUNDS = 20
OUTER = 20
#: The restricted master: "highspy" (one model, warm-started) when highspy is installed, else "linprog".
MASTER = "highspy" if _HIGHSPY else "linprog"
#: What :meth:`LazyCuts.report` can say of the cuts on the stored path: never asked for (``"not_run"``), no odd set
#: separates the root's LP point (``"none"``), the cut bound does not beat the root's (``"no_gain"``), the master
#: returned no optimum at its first solve (``"lp_failed"``), or the cut root raised the bound (``"raised"``).
#: With the option off, :func:`.columns.solve_exact` reports ``"off"``.
STATUSES = ("not_run", "none", "no_gain", "lp_failed", "raised")

_ONE = np.uint64(1)
_M1 = np.uint64(0x5555555555555555)
_M2 = np.uint64(0x3333333333333333)
_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_H01 = np.uint64(0x0101010101010101)
#: Eight skip flags, all set, read as one 64-bit word: a numpy bool is one byte holding 0 or 1.
_EIGHT_SKIPPED = np.uint64(0x0101010101010101)


def words(n: int) -> int:
    """The 64-bit words a set of n markets takes, at least one."""
    return max(1, -(-int(n) // 64))


def group_words(members: np.ndarray, n: int) -> np.ndarray:
    """(m, words(n)) uint64: bit u of row i is set when market u is a member of row i of ``members`` (padded -1)."""
    members = np.asarray(members, dtype=np.int64)
    out = np.zeros((members.shape[0], words(n)), dtype=np.uint64)
    r, c = np.nonzero(members >= 0)
    if r.size:
        u = members[r, c]
        np.bitwise_or.at(out, (r, u >> 6), np.left_shift(_ONE, (u & 63).astype(np.uint64)))
    return out


def _popcount(x: np.ndarray) -> np.ndarray:
    """The set bits of each uint64 of an array (the SWAR count; an array's integer products wrap)."""
    x = np.asarray(x, dtype=np.uint64)
    x = x - ((x >> _ONE) & _M1)
    x = (x & _M2) + ((x >> np.uint64(2)) & _M2)
    x = (x + (x >> np.uint64(4))) & _M4
    return (x * _H01) >> np.uint64(56)


def _odd_bits(x: np.ndarray) -> np.ndarray:
    """The parity of the set bits of each uint64 of an array, as bool."""
    x = np.array(x, dtype=np.uint64, copy=True)
    for s in (32, 16, 8, 4, 2, 1):
        x ^= x >> np.uint64(s)
    return (x & _ONE).astype(bool)


def odd_sets(members: np.ndarray, n: int, cap: int = PER_ROUND) -> np.ndarray:
    """The odd sets of markets that no row of ``members`` (an LP point's support, padded -1) meets oddly, at most
    ``cap``, as a (count, words(n)) uint64 array smallest first: the null space over GF(2) of the rows' 0/1 market
    vectors, from their reduced row echelon form (a row's pivot its lowest market, each pivot cleared from every
    other row), its basis one vector a free market f (f, and each pivot market whose row holds f); the odd basis
    vectors, and each even one plus the odd one of fewest markets (the first in the basis), that one first and the
    others in basis order up to ``cap`` in all, sorted by size, stably."""
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1:
        raise MlsynthConfigError(f"odd_sets: cap must be a positive integer; got {cap!r}.")
    n = int(n)
    W = words(n)
    # Each row is a Python integer, bit u its market u, so a row operation is one XOR of two integers. The rows are
    # reduced as they arrive (Gaussian elimination over GF(2)): a row's lowest market that is a pivot is cleared by
    # that pivot's row until its lowest market is new, which becomes its pivot. Back substitution, pivots in
    # decreasing order, then clears each pivot from the rows of lower pivots (only they can hold it: a row holds no
    # market below its pivot), and leaves the reduced row echelon form: each row holds its pivot and no other. Any
    # elimination that reaches that form gives the same pivots and the same basis. The pivots are the markets that
    # are the lowest market of some nonzero vector of the row space (such a vector's lowest market is the lowest
    # pivot among the rows it sums), which depends on the rows' span alone. For a free market f the basis vector is
    # the only vector of the null space that meets the free markets in f alone: a null-space vector d meeting no
    # free market has d_p = d . r_p = 0 for the row r_p of each pivot p.
    piv: dict = {}
    for g in np.asarray(members, dtype=np.int64).tolist():
        r = 0
        for u in g:
            if u >= 0:
                r |= 1 << u
        while r:
            c = (r & -r).bit_length() - 1
            p = piv.get(c)
            if p is None:
                piv[c] = r
                break
            r ^= p
    order = sorted(piv)
    for i in range(len(order) - 1, 0, -1):
        q = order[i]
        rq = piv[q]
        for p in order[:i]:
            if (piv[p] >> q) & 1:
                piv[p] ^= rq
    free = [f for f in range(n) if f not in piv]
    if not free:
        return np.zeros((0, W), dtype=np.uint64)
    B = []
    for f in free:
        s = 1 << f
        for c in order:
            if (piv[c] >> f) & 1:
                s |= 1 << c
        B.append(s)
    size = [s.bit_count() for s in B]
    odd = [i for i in range(len(B)) if size[i] % 2 == 1]
    if not odd:
        return np.zeros((0, W), dtype=np.uint64)
    first = min(odd, key=size.__getitem__)
    rest = [i for i in range(len(B)) if i != first][:cap - 1]
    out = [B[first]] + [B[i] if size[i] % 2 == 1 else B[i] ^ B[first] for i in rest]
    out.sort(key=int.bit_count)
    mask = (1 << 64) - 1
    return np.array([[(s >> (64 * w)) & mask for w in range(W)] for s in out], dtype=np.uint64).reshape(-1, W)


def parities(gwords: np.ndarray, sets: np.ndarray) -> np.ndarray:
    """(count, m) bool: True where row i of the group words meets set c in an odd number of markets."""
    gwords, sets = np.asarray(gwords, dtype=np.uint64), np.asarray(sets, dtype=np.uint64)
    return _odd_bits(np.bitwise_xor.reduce(sets[:, None, :] & gwords[None, :, :], axis=2))


def cut_words(sets: np.ndarray, n: int) -> np.ndarray:
    """(n, words(count)) uint64: bit c of market u's words is set when u is in set c, so that a group's parity in
    every set at once is the XOR of its members' words. The (count, n) membership bits are shifted to their place in
    their word and ORed down each block of 64 cuts, one reduction a word."""
    sets = np.asarray(sets, dtype=np.uint64)
    count = sets.shape[0]
    u = np.arange(int(n))
    bit = (sets[:, u >> 6] >> (u & 63).astype(np.uint64)) & _ONE
    placed = bit << (np.arange(count) & 63).astype(np.uint64)[:, None]
    out = np.zeros((int(n), words(count)), dtype=np.uint64)
    for w in range(out.shape[1]):
        out[:, w] = np.bitwise_or.reduce(placed[64 * w:64 * w + 64], axis=0)
    return out


@functools.lru_cache(maxsize=None)
def _prefilter_slack(K: int) -> float:
    """g = 5 gamma_{K+5} of the prefilter of :func:`_price_cut_pass` at K cuts (:func:`.columns._gamma`, rounded up).
    It is formed in exact rationals (4 microseconds) once for each K, since a fit prices at the same few counts of
    cuts pass after pass."""
    return 5.0 * columns._gamma(K + 5)


def _skip_words(skip: np.ndarray) -> np.ndarray:
    """The skip flags of every whole word of eight groups, read as one 64-bit word each (:data:`_EIGHT_SKIPPED`):
    a view, so flags set in place in ``skip`` reach it. The caller forms it once and :func:`_price_cut_pass` reads
    it; a view formed inside the compiled pass costs 0.13 s more to compile in a fresh numba cache."""
    return skip[:skip.size - skip.size % 8].view(np.uint64)


def _prefilter_args(mu) -> tuple:
    """(M, g) for the prefilter of :func:`_price_cut_pass`: M the sum of the K cut duals ``mu`` (each positive),
    correctly rounded (``math.fsum``), and g = 5 gamma_{K+5} (:func:`_prefilter_slack`)."""
    mu = np.asarray(mu, dtype=float).reshape(-1)
    return math.fsum(mu.tolist()), _prefilter_slack(mu.size)


@njit(cache=_CACHE)
def _price_cut_pass(members, cost, scale, pi, sigma, bits, mu, skip, flags, ntol, keep, buf_i, buf_v, mbar,
                    g):  # pragma: no cover - compiled
    """:func:`.columns._price_pass` at the cut duals: each group's cost (times the power of two ``scale``, an exact
    product) less sigma and its members' duals, less the mu of every cut whose set it meets oddly, the parities of
    every cut at once from the XOR of its members' cut words (:func:`cut_words`) and the mu subtracted over the set
    bits alone, in increasing order of cut. The same buffer keeps the ``keep`` least below ``ntol`` in order of row.
    Returns the rows, their reduced costs, and how many groups were priced past the prefilter.

    The skip flags are read eight at a time, as one 64-bit word (``flags``, the view :func:`_skip_words` forms of
    ``skip``, against :data:`_EIGHT_SKIPPED`), and a word of eight skipped groups is passed in one test; the
    groups of any other word, and of the tail past the last whole word, are tested one flag at a time, in order of
    row, so the groups priced and their order are those of a scan of one flag at a time. Where the scope leaves a
    few hundred of half a million groups to price, the scan of one flag at a time was the pass's whole cost
    (0.19 ms a call before the prefilter, 1.0 ms with its count carried through that loop), and the words take it
    to 0.05 ms.

    The prefilter skips a group before its parities. Let r_0 be its reduced cost before the cuts as computed here,
    S the exact sum of the duals of the cuts it meets oddly, M the exact sum of all K duals (S <= M, each positive),
    ``mbar`` the correctly rounded M (:func:`_prefilter_args`), and lambda = min(ntol, threshold) the value its
    reduced cost must fall below to enter. Subtracting j <= K duals from r_0 in turn is a recursive sum of j + 1
    terms, so the computed result r satisfies r >= r_0 - S - gamma_K (|r_0| + S) >= r_0 - M - gamma_K (|r_0| + M)
    (Rump 2010, Theorem 2.1). The test r_0 - mbar >= lambda + g T, with T = |r_0| + mbar + |lambda| and
    g = 5 gamma_{K+5}, holds in floating point only when, exactly, r_0 - mbar - lambda >= (g - gamma_5 (1 + g)) T: each
    side is at most four operations on terms of magnitude at most T. With M <= mbar (1 + 2u) that gives
    r_0 - M - gamma_K (|r_0| + M) - lambda >= (g - gamma_5 (1 + g) - 2u - gamma_K (1 + 2u)) T >= 0, as gamma_5,
    gamma_K and 2u are each at most gamma_{K+5}. So r >= lambda: a skipped group would not have entered, and the pass
    returns what the pass without the test returns, to the bit. The suite checks both statements, the second
    against exact rationals on groups a few ulps from the boundary."""
    cap = buf_v.size
    nb = 0
    full = 0
    thr = np.inf
    W = bits.shape[1]
    par = np.zeros(W, dtype=np.uint64)
    one = np.uint64(1)
    n = cost.size
    for b in range((n + 7) // 8):
        if b < flags.size and flags[b] == _EIGHT_SKIPPED:
            continue
        for j in range(8 * b, min(8 * b + 8, n)):
            if skip[j]:
                continue
            r = cost[j] * scale - sigma
            for t in range(members.shape[1]):
                u = members[j, t]
                if u >= 0:
                    r = r - pi[u]
            lim = ntol if ntol < thr else thr
            if r - mbar >= lim + g * (abs(r) + mbar + abs(lim)):
                continue
            full += 1
            for w in range(W):
                par[w] = np.uint64(0)
            for t in range(members.shape[1]):
                u = members[j, t]
                if u >= 0:
                    for w in range(W):
                        par[w] ^= bits[u, w]
            for w in range(W):
                x = par[w]
                while x:
                    r = r - mu[64 * w + np.int64(_cttz(x))]
                    x = x & (x - one)
            if r < ntol and r < thr:
                buf_i[nb] = j
                buf_v[nb] = r
                nb += 1
                if nb == cap:
                    o = np.argsort(buf_v[:nb], kind="mergesort")[:keep]
                    buf_i[:keep] = buf_i[o]
                    buf_v[:keep] = buf_v[o]
                    nb = keep
                    thr = buf_v[keep - 1]
    o = np.argsort(buf_v[:nb], kind="mergesort")[:keep]
    return buf_i[o], buf_v[o], full


@njit(cache=_CACHE)
def _rc_cut_pass(members, lo, pi, sigma, bits, mu, c2, rows, every, out):  # pragma: no cover - compiled
    """:func:`.columns._rc_pass` at the cut duals: ``out[i]`` for row i (``every``) or row ``rows[i]``, the cut mu
    a group meets oddly subtracted after its members' duals as further terms of the same recursive sum, each adding
    its magnitude to the sum the rounding bound reads, so ``c2`` is 2 gamma of width + count + 3 (Rump 2010,
    Theorem 2.1). The mu are walked over the set parity bits alone, in increasing order of cut (the lowest set bit
    of each word in turn, :func:`_cttz`). With no cut, the operations and their order are
    :func:`.columns._rc_pass`'s."""
    W = bits.shape[1]
    par = np.zeros(W, dtype=np.uint64)
    one = np.uint64(1)
    for i in range(out.size):
        j = i if every else rows[i]
        r = lo[j] - sigma
        mg = abs(lo[j]) + sigma
        for w in range(W):
            par[w] = np.uint64(0)
        for t in range(members.shape[1]):
            u = members[j, t]
            if u >= 0:
                r = r - pi[u]
                mg = mg + abs(pi[u])
                for w in range(W):
                    par[w] ^= bits[u, w]
        for w in range(W):
            x = par[w]
            while x:
                c = 64 * w + np.int64(_cttz(x))
                r = r - mu[c]
                mg = mg + mu[c]
                x = x & (x - one)
        out[i] = r - c2 * (mg + abs(r))


@njit(cache=_CACHE)
def _lowest_set_bits(xs, out):  # pragma: no cover - compiled
    """``out[i]`` the index of the lowest set bit of the nonzero word ``xs[i]``, as the passes find it
    (:func:`_cttz`)."""
    for i in range(xs.size):
        out[i] = np.int64(_cttz(xs[i]))


_NO_ROWS = np.zeros(0, dtype=np.int64)


def cut_bound(pool, rows: Optional[np.ndarray], pi, sigma: float, k: int, sets: np.ndarray, mu):
    """The cut Lagrangian bound of the module docstring over the pool rows ``rows`` (None for every row), at duals
    ``pi``, ``sigma`` (clipped at 0) and ``mu`` on ``sets`` (each clipped at 0; only the positive ones enter), and
    those rows' rigorous cut reduced costs, as :func:`.columns.lagrangian_bound` forms the root's: a lower bound,
    rounded down, on the exact cost of every design of at least k groups whose groups all lie in ``rows``."""
    n = int(pool.unit_indices.size)
    pi = np.asarray(pi, dtype=float)
    sigma = max(float(sigma), 0.0)
    mu = np.asarray(mu, dtype=float).reshape(-1)
    act = mu > 0
    mua = np.ascontiguousarray(mu[act])
    bits = cut_words(np.asarray(sets, dtype=np.uint64).reshape(-1, words(n))[act], n)
    c2 = 2.0 * columns._gamma(pool.members.shape[1] + mua.size + 3)
    lo = np.asarray(pool.cost_lo, dtype=float)
    if rows is None:
        rc = np.empty(pool.members.shape[0])
        _rc_cut_pass(pool.members, lo, pi, sigma, bits, mua, c2, _NO_ROWS, True, rc)
    else:
        rows = np.asarray(rows, dtype=np.int64)
        rc = np.empty(rows.size)
        _rc_cut_pass(pool.members, lo, pi, sigma, bits, mua, c2, rows, False, rc)
    neg = np.minimum(rc, 0.0)
    s2 = float(neg.sum())
    g = columns._gamma(max(neg.size, 1))
    e2 = (g * float(np.abs(neg).sum()) + columns._ETA) * (1.0 + g) + columns._ETA
    s1 = math.fsum(float(x) for x in pi)
    L = (Fraction(s1) - abs(Fraction(s1)) * Fraction(columns._U) + Fraction(sigma) * k + Fraction(s2)
         - Fraction(e2) + sum((Fraction(float(m)) for m in mua), Fraction(0)))
    return columns._down(L), rc


def combined_filter(rc_root: np.ndarray, root_bound: float, rc_cut: np.ndarray, bound: float,
                    rows: Optional[np.ndarray]) -> np.ndarray:
    """The filter of the module docstring, read at the root's bound: on ``rows`` (None for every row)
    :math:`\\max(\\bar c^{\\text{root}}, \\bar c^{\\text{cut}} + d)` with :math:`d \\le L_K - L` and the sum each
    rounded down (one step below the nearest double, which is at or below the exact value, at a power of two
    too), so a group both pairs admit at a threshold passes; elsewhere the root's reduced cost."""
    d = np.nextafter(float(Fraction(float(bound)) - Fraction(float(root_bound))), -np.inf)
    out = np.array(rc_root, dtype=float, copy=True)
    shifted = np.nextafter(np.asarray(rc_cut, dtype=float) + d, -np.inf)
    if rows is None:
        np.maximum(out, shifted, out=out)
    else:
        rows = np.asarray(rows, dtype=np.int64)
        out[rows] = np.maximum(out[rows], shifted)
    return out


@dataclass(frozen=True)
class CutRoot:
    """The cut LP over a scope of the pool, its bound, and the vectors the stored path's stages read.

    Attributes
    ----------
    bound : float
        The cut Lagrangian bound over the scope (:func:`cut_bound`), rounded down: a lower bound on every design
        below the scope's incumbent, above the root's.
    sigma : float
        The cut LP's count dual, at least 0: with ``bound`` the bound on a design of at least k + 1 groups is
        ``bound + sigma`` (:func:`.columns._count_plan`).
    pi, mu : np.ndarray
        The cut LP's cover duals and cut duals (one a set of ``sets``), in the costs' units.
    sets : np.ndarray
        The odd sets of the master, a (count, words) uint64 array.
    reduced_costs : np.ndarray
        Rigorous cut reduced costs on the scope's rows, the root's elsewhere (rows no consumer reads): the path
        budget of the proof and the certificate, with ``bound``.
    filter : np.ndarray
        :func:`combined_filter`: the groups both pairs admit, read at the root's bound.
    threshold : float
        The scope: the rows of root reduced cost at most this, and the incumbent's (inf for every row).
    scope, cuts, active, rounds, passes : int
        Rows in the scope, sets in the master, sets with positive mu, master solves, pricing passes.
    lp_value, seconds : float
        The cut LP's value in the costs' units, and the phase's wall time.
    """

    bound: float
    sigma: float
    pi: np.ndarray
    mu: np.ndarray
    sets: np.ndarray
    reduced_costs: np.ndarray
    filter: np.ndarray
    threshold: float
    scope: int
    cuts: int
    active: int
    rounds: int
    passes: int
    lp_value: float
    seconds: float


class _LinprogMaster:
    """The restricted master solved afresh by ``scipy.optimize.linprog`` (HiGHS) at every solve: n cover rows equal
    to 1, the count row at least k, one row a set at least 1, columns in [0, 1]."""

    def __init__(self, pool, scale: float, n: int, k: int):
        self.pool, self.scale, self.n, self.k = pool, float(scale), int(n), int(k)
        self.cols = np.zeros(0, dtype=np.int64)
        self.sets = np.zeros((0, words(n)), dtype=np.uint64)
        self._gw = np.zeros((0, words(n)), dtype=np.uint64)

    def add_cols(self, new) -> None:
        new = np.asarray(new, dtype=np.int64)
        self.cols = np.concatenate([self.cols, new])
        self._gw = np.vstack([self._gw, group_words(self.pool.members[new], self.n)])

    def add_cuts(self, sets) -> None:
        self.sets = np.vstack([self.sets, np.asarray(sets, dtype=np.uint64)])

    def release(self) -> None:
        """Nothing to release: scipy's HiGHS is its own copy, with a scheduler of its own."""

    def solve(self):
        """(pi, sigma, mu, value, x) at a basic optimum in the scaled costs, or None when HiGHS returns none."""
        rows = self.pool.members[self.cols]
        r, c = np.nonzero(rows >= 0)
        A = sp.csr_matrix((np.ones(r.size), (rows[r, c], r)), shape=(self.n, self.cols.size))
        par = parities(self._gw, self.sets).astype(float)
        ub = sp.csr_matrix(np.vstack([-np.ones((1, self.cols.size)), -par]))
        rhs = np.concatenate([[-float(self.k)], -np.ones(par.shape[0])])
        res = columns._linprog(self.pool.cost[self.cols] * self.scale, A_eq=A, b_eq=np.ones(self.n), A_ub=ub,
                               b_ub=rhs, bounds=(0, 1), method="highs")
        if res.status != 0:
            return None
        marg = -np.asarray(res.ineqlin.marginals, dtype=float)
        return (np.asarray(res.eqlin.marginals, dtype=float), float(marg[0]), np.maximum(marg[1:], 0.0),
                float(res.fun), np.asarray(res.x, dtype=float))


class _HighsMaster:
    """The restricted master in one HiGHS model (highspy): columns and cut rows are added in place and each solve
    starts from the last basis. A solve that does not end optimal is repeated from scratch, then with presolve on;
    a third failure returns None. Each run asks HiGHS for one thread, and takes the process's scheduler as it is
    where another model sized it first (:meth:`_run`); a scheduler the master's own run sized is reset when the
    master is done (:meth:`release`)."""

    def __init__(self, pool, scale: float, n: int, k: int):
        self.pool, self.scale, self.n = pool, float(scale), int(n)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("presolve", "off")
        h.setOptionValue("threads", 1)
        self._threads, self._owns = 1, None
        inf = highspy.kHighsInf
        h.addRows(n + 1, np.r_[np.ones(n), float(k)], np.r_[np.ones(n), inf], 0, np.zeros(n + 1, np.int32),
                  np.zeros(0, np.int32), np.zeros(0))
        self.h, self._inf = h, inf
        self.cols = np.zeros(0, dtype=np.int64)
        self.sets = np.zeros((0, words(n)), dtype=np.uint64)
        self._words, self._worded = [np.zeros((0, words(n)), dtype=np.uint64)], 0

    def _kept_words(self):
        """The group words of every column, in the order the columns were added. Each column is worded once: the
        columns added since the last call are worded here, and the kept blocks are joined into one."""
        if self._worded < self.cols.size:
            self._words.append(group_words(self.pool.members[self.cols[self._worded:]], self.n))
            self._worded = self.cols.size
        if len(self._words) > 1:
            self._words = [np.concatenate(self._words)]
        return self._words[0]

    def add_cols(self, new) -> None:
        """Append columns, each with its cover rows, the count row and the cut rows whose sets it meets oddly. With
        a cut in the model the parities need the columns' group words, which are formed here and kept; before the
        first cut none are formed, and that cut forms them (:meth:`_kept_words`). No column is worded twice, and a
        master that never takes a cut words none."""
        new = np.asarray(new, dtype=np.int64)
        mem = self.pool.members[new]
        m, width = mem.shape
        K = self.sets.shape[0]
        E = np.full((m, width + 1 + K), -1, dtype=np.int64)
        E[:, :width] = mem
        E[:, width] = self.n
        if K:
            gw = group_words(mem, self.n)
            par = parities(gw, self.sets).T
            E[:, width + 1:] = np.where(par, self.n + 1 + np.arange(K), -1)
        ok = E >= 0
        cnt = ok.sum(axis=1)
        starts = np.zeros(m, np.int32)
        starts[1:] = np.cumsum(cnt)[:-1]
        idx = E[ok].astype(np.int32)
        self.h.addCols(m, self.pool.cost[new] * self.scale, np.zeros(m), np.ones(m), idx.size, starts, idx,
                       np.ones(idx.size))
        self.cols = np.concatenate([self.cols, new])
        if K:  # a cut was added, so every earlier column is worded (_kept_words) and these follow them in order
            self._words.append(gw)
            self._worded = self.cols.size

    def add_cuts(self, sets) -> None:
        """Append cut rows (each at least 1) over the columns that meet their sets oddly, from the kept words."""
        sets = np.asarray(sets, dtype=np.uint64)
        par = parities(self._kept_words(), sets)
        r, c = np.nonzero(par)
        starts = np.searchsorted(r, np.arange(sets.shape[0])).astype(np.int32)
        self.h.addRows(sets.shape[0], np.ones(sets.shape[0]), np.full(sets.shape[0], self._inf), c.size, starts,
                       c.astype(np.int32), np.ones(c.size))
        self.sets = np.vstack([self.sets, sets])

    def _run(self) -> None:
        """One HiGHS run of the model. HiGHS keeps one task scheduler a process, sized by the threads option of the
        first run in the process, and refuses a run whose option names another count: ``Highs::run`` returns
        ``kError`` before any work and leaves no model status (HiGHS 1.7.2 and 1.16.1). The master asks for one
        thread, the faster of 1 and HiGHS's default 0: on the 30 easy OSD fits, at a scheduler of one thread, the
        cut phase took 189 to 193 ms at 1 against 194 to 210 ms at 0, three processes each. Where another model sized
        the scheduler first (a caller's, or the partition MIP's at HiGHS's default), every run at 1 was refused and
        the cut root ended ``lp_failed``; the master then takes the scheduler as it is (threads 0) and runs again,
        once, and keeps that option for the model's later runs. Before its first run the master notes whether any
        scheduler exists; where none does, its run sizes one, and :meth:`release` resets it."""
        if self._owns is None:
            count = getattr(highspy.Highs, "getThreadSchedulerNumThreads", None)  # not bound in highspy 1.7.2
            self._owns = count is not None and count() == 0
        status = self.h.run()
        if (self._threads == 1 and status == highspy.HighsStatus.kError
                and self.h.getModelStatus() == highspy.HighsModelStatus.kNotset):
            self._threads = 0
            self.h.setOptionValue("threads", 0)
            self.h.run()

    def release(self) -> None:
        """Leave HiGHS's scheduler as the master found it. Where no scheduler existed at the master's first run, that
        run sized one at one thread, and every later HiGHS model in the process would run on it: the
        22-market partition MIP took 1.88 to 2.14 s there against 1.63 to 1.73 s at HiGHS's default of four
        threads, three processes each, and a model asking for more threads is refused (:meth:`_run`). That
        scheduler is reset (``Highs::resetGlobalScheduler``, blocking), so the next model sizes it as it would have
        without the cuts. A scheduler another model sized is left alone; so is every scheduler where highspy cannot
        report its size."""
        if self._owns:
            highspy.Highs.resetGlobalScheduler(True)
        self._owns = False

    def solve(self):
        """(pi, sigma, mu, value, x) at a basic optimum in the scaled costs, or None."""
        ok = highspy.HighsModelStatus.kOptimal
        self._run()
        if self.h.getModelStatus() != ok:
            self.h.clearSolver()
            self._run()
            if self.h.getModelStatus() != ok:
                self.h.setOptionValue("presolve", "on")
                self.h.clearSolver()
                self._run()
                self.h.setOptionValue("presolve", "off")
        if self.h.getModelStatus() != ok:
            return None
        s = self.h.getSolution()
        y = np.asarray(s.row_dual, dtype=float)
        n = self.n
        return (y[:n].copy(), float(y[n]), np.maximum(y[n + 1:], 0.0),
                float(self.h.getInfo().objective_function_value), np.asarray(s.col_value, dtype=float))


def _new_master(pool, scale: float, n: int, k: int):
    """The restricted master ``MASTER`` names."""
    if MASTER == "highspy":
        return _HighsMaster(pool, scale, n, k)
    return _LinprogMaster(pool, scale, n, k)


def _quiet(*args) -> None:
    """The log of a phase asked for no log."""


def cut_root(pool, k: int, root, z_up=None, rows: Sequence[int] = (), log: Optional[Callable] = None,
             report: Optional[dict] = None) -> Optional[CutRoot]:
    """The cut LP of the module docstring over the scope of ``root`` (the stored path's root LP of ``pool``, at k
    groups) at the incumbent ``z_up`` with rows ``rows`` (None: no incumbent, every row in the scope), started from
    the root's last master (its columns in the scope) and the incumbent's rows, or from the seed design when the
    root carries no master: odd sets separated from the master's point and added (at most ``ROUNDS`` rounds), then
    the groups of negative cut reduced cost priced in, alternated at most ``OUTER`` times until neither finds
    anything. None when no odd set separates the root's LP point, when the cut bound does not beat the root's, or
    when the master fails at its first solve; ``report`` (a dict) receives the outcome (``status``, one of
    :data:`STATUSES`), the sets and the seconds. ``log`` receives a line a round."""
    t0 = time.perf_counter()
    say = _quiet if log is None else log
    rep = {} if report is None else report
    rep.update(status="none", cuts=0, seconds=0.0)
    rc_root = np.asarray(root.reduced_costs, dtype=float)
    if rc_root.shape != (len(pool),):
        raise MlsynthConfigError(f"The cut root reads one root reduced cost a pool group: got shape {rc_root.shape} "
                                 f"for {len(pool)} groups.")
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if z_up is not None and rows.size == 0:
        raise MlsynthConfigError("The cut root at an incumbent needs the incumbent's rows: they keep the master "
                                 "feasible.")
    n = int(pool.unit_indices.size)
    if root.primal_members is None:
        rep["seconds"] = time.perf_counter() - t0
        return None
    new = odd_sets(root.primal_members, n, PER_ROUND)
    if new.shape[0] == 0:
        rep["seconds"] = time.perf_counter() - t0
        return None
    scale = mip._cost_scale(pool.cost) if root.cost_scale is None else float(root.cost_scale)
    tol = (columns._RTOL * max(1.0, float(np.abs(pool.cost).max()) * scale) if root.price_tol is None
           else float(root.price_tol))
    if z_up is None:
        thr, scope, skip = np.inf, None, np.zeros(len(pool), dtype=bool)
    else:
        thr = columns._up(Fraction(z_up) - Fraction(float(root.bound)))
        inside = rc_root <= thr
        inside[rows] = True
        scope, skip = np.flatnonzero(inside), ~inside
    if root.master_columns is None:
        start = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    else:
        start = np.asarray(root.master_columns, dtype=np.int64)
        start = start[~skip[start]]
    start = np.union1d(start, rows)
    skip[start] = True
    flags = _skip_words(skip)
    M = _new_master(pool, scale, n, k)
    M.add_cols(start)
    keep = columns.BATCH_PER_UNIT * n
    seen = set()
    last = None
    solves = passes = 0

    def solve():
        nonlocal last, solves
        sol = M.solve()
        solves += 1
        if sol is None:
            return False
        last = sol + (M.sets.shape[0],)
        return True

    def support():
        return odd_sets(pool.members[M.cols[last[4] > columns.PRIMAL_TOL]], n, PER_ROUND)

    ok = True
    for _ in range(OUTER):
        for _ in range(ROUNDS):
            add = [i for i in range(new.shape[0]) if new[i].tobytes() not in seen]
            if not add:
                break
            seen.update(new[i].tobytes() for i in add)
            M.add_cuts(new[add])
            ok = solve()
            if not ok:
                break
            new = support()
            say("odd-set cuts: round %d, %d sets, %d groups, LP %.10g, %.3f s", solves, M.sets.shape[0],
                M.cols.size, last[3] / scale, time.perf_counter() - t0)
        if not ok:
            break
        priced = False
        while True:
            pi, sigma, mu = last[0], max(last[1], 0.0), last[2]
            act = mu > 0
            bits = cut_words(M.sets[:mu.size][act], n)
            mua = np.ascontiguousarray(mu[act])
            mbar, g = _prefilter_args(mua)
            entering, _, _ = _price_cut_pass(pool.members, pool.cost, scale, pi, sigma, bits, mua, skip, flags, -tol,
                                             keep, np.empty(2 * keep, dtype=np.int64), np.empty(2 * keep), mbar, g)
            passes += 1
            if entering.size == 0:
                break
            priced = True
            skip[entering] = True
            M.add_cols(entering)
            ok = solve()
            if not ok:
                break
            say("odd-set cuts: round %d, %d sets, %d groups, LP %.10g, %.3f s", solves, M.sets.shape[0],
                M.cols.size, last[3] / scale, time.perf_counter() - t0)
        if not ok or not priced:
            break
        new = support()
        if all(new[i].tobytes() in seen for i in range(new.shape[0])):
            break
    M.release()
    rep["cuts"] = int(M.sets.shape[0])
    if last is None:
        rep.update(status="lp_failed", seconds=time.perf_counter() - t0)
        return None
    pi, sigma, mu = last[0] / scale, max(last[1], 0.0) / scale, last[2] / scale
    sets = M.sets[:last[5]]
    bound, rc_scope = cut_bound(pool, scope, pi, sigma, k, sets, mu)
    if not bound > root.bound:
        rep.update(status="no_gain", seconds=time.perf_counter() - t0)
        say("odd-set cuts: bound %.10g, not above the root's %.10g, %.3f s", bound, root.bound,
            time.perf_counter() - t0)
        return None
    if scope is None:
        rc_cut = rc_scope
    else:
        rc_cut = rc_root.copy()
        rc_cut[scope] = rc_scope
    filt = combined_filter(rc_root, root.bound, rc_scope, bound, scope)
    seconds = time.perf_counter() - t0
    rep.update(status="raised", seconds=seconds)
    size = len(pool) if scope is None else int(scope.size)
    say("odd-set cuts: bound %.10g from the root's %.10g, %d sets (%d active), %s of %s groups in scope, %d LPs, "
        "%.3f s", bound, root.bound, sets.shape[0], int((mu > 0).sum()), f"{size:,}", f"{len(pool):,}", solves,
        seconds)
    return CutRoot(bound=bound, sigma=sigma, pi=pi, mu=mu, sets=sets, reduced_costs=rc_cut, filter=filt,
                   threshold=thr, scope=size, cuts=int(sets.shape[0]),
                   active=int((mu > 0).sum()), rounds=solves, passes=passes, lp_value=last[3] / scale,
                   seconds=seconds)


class LazyCuts:
    """The cut root of one arm, formed on the first ask (:func:`cut_root`) at that ask's incumbent, and served to
    every later ask at or below it: the stored path's incumbent only falls, so the first asker's scope holds every
    later one's designs. An ask above the scope, or any ask when no cut root was formed, gets None, and the asker
    reads the root LP."""

    def __init__(self, pool, k: int, root, log: Optional[Callable] = None):
        self._pool, self._k, self._root, self._log = pool, int(k), root, log
        self._asked = False
        self._made: Optional[CutRoot] = None
        self._report: dict = {}
        self.start = "plain"

    def at(self, z_up=None, rows: Sequence[int] = ()) -> Optional[CutRoot]:
        """The cut root at the incumbent ``z_up`` with rows ``rows`` (None: no incumbent), or None."""
        if not self._asked:
            self._asked = True
            self._made = cut_root(self._pool, self._k, self._root, z_up, rows, log=self._log, report=self._report)
        if self._made is None:
            return None
        if z_up is not None and columns._up(Fraction(z_up) - Fraction(float(self._root.bound))) > self._made.threshold:
            return None
        return self._made

    def report(self) -> dict:
        """The cuts' diagnostics on the stored path's result: ``odd_set_status`` (:data:`STATUSES`),
        ``odd_set_cuts`` (the master's sets, 0 when none was separated or nothing asked), ``odd_set_bound`` and
        ``odd_set_scope`` (the cut root's bound and scope, None without one), ``odd_set_seconds`` and
        ``odd_set_start`` (``"reranked"`` when the start search ranked its window by the filter)."""
        made = self._made
        return dict(odd_set_status=self._report.get("status", "not_run"),
                    odd_set_cuts=int(self._report.get("cuts", 0)),
                    odd_set_bound=None if made is None else float(made.bound),
                    odd_set_scope=None if made is None else int(made.scope),
                    odd_set_seconds=float(self._report.get("seconds", 0.0)), odd_set_start=self.start)
