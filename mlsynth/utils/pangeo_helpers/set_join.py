"""The set join: the streamed path's passes over every group, answered from the sets' mean rows.

Past the column limit, :mod:`.streamed` reads every group of 2 to 2Q markets once per pass: the root LP's seed and
each of its pricing rounds keep the few groups of least cost or most negative reduced cost, the bound's pass sums the
negative reduced costs, and the survivors are the groups of reduced cost below a threshold. At 60 markets and Q = 3
that is 56,048,997 groups a pass. Each pass asks for the groups below a line, and under ``ss_res`` the line is a
distance.

The identity. With unit weights, a group's cost is the least, over its splits into halves A and B of at most Q
markets, of :math:`\\| m_A - m_B \\|^2`, the squared distance between the halves' mean rows of the cost
(:mod:`.side_means`, whose principal coordinates carry every such distance). At duals :math:`\\pi, \\sigma` a group's
reduced cost is its cost less :math:`\\sigma + \\pi(G)`, and :math:`\\pi(G) = \\pi(A) + \\pi(B)`. So a group has reduced
cost at most :math:`\\theta` exactly when one of its splits has

.. math::

   \\| m_A - m_B \\|^2 \\;\\le\\; \\theta + \\sigma + w(A) + w(B), \\qquad w(S) = \\pi(S):

a range join over the sets of 1 to Q markets under a power distance (each set a point with a weight). Pricing asks
for the keep least values :math:`\\| m_A - m_B \\|^2 - w(A) - w(B)` instead, a nearest-pair query under the same
distance.

The join. One k-d tree per set size (:func:`.side_means.set_geometry`, shared with the side-means start) and a
dual-tree walk over pairs of nodes (Gray and Moore, "N-body problems in statistical learning", NIPS 13, 2001,
section 3): a pair of nodes is skipped when the squared distance between their boxes, less the largest weight in each
node, exceeds the line. The box distance sums, over the tree's coordinates alone, terms each no larger than the
corresponding term between any two of their sets, so it is a lower bound on every pair's distance (Friedman, Bentley
and Finkel, ACM Trans. Math. Softw. 3 (1977) 209-226, p. 217, eqs. 14-15), and in floating point too: rounding is
monotone, and a sum of fewer nonnegative terms is no larger. Within a pair of leaves each set is first tested
against the other leaf's box, and the other leaf's sets are taken by weight, largest first (:func:`_leaf_order`), so
the walk stops at the first set whose line falls below that box distance. Pricing walks nearest pair first and holds
the keep least values found; its bar, the keep-th held value, prunes like the line (:func:`_topk`).

What the join returns is a superset: each union of a disjoint pair within the line, named by its place in the
enumeration (:func:`.columns.column_index`, formed from the two sets' members by the combinatorial number system,
:func:`_place`, so the masks can span any number of words). A group whose halves can be drawn several ways is met
once for each split that passes, so the walk keeps the places it has met and holds each once, and the limit counts
groups, not the splits that reach them; the places are then put in enumeration order. Every one of them is then
scored by the pass's own kernel, and kept, summed or ranked by the pass's own rule. So the join decides which
groups are read, never a value: the root LP, its bound, the counts and the survivors are the pass's to the last bit.

One bit a place. A place is its group's rank among the arm's groups: below their count, and shared by no two
groups. An array with a bit for each place therefore answers whether a place was met by reading one word, with no
slot to share, nothing to probe, and nothing to move when the buffers grow. The geometry keeps that array
(:func:`_borrow`): allocated at the first walk, lent to one walk at a time, and clear between walks, a walk that
ended clearing the words of the places it held and one that stopped past its limit the whole array. A walk that
does not end (its report raised, it was interrupted) leaves bits set that nothing lists: the array is marked from
the moment it is lent until its walk hands it back clear (:func:`_return`), and a marked array is never lent
again. A caller whose
walks are done gives it back (:meth:`Geometry.release`; the survivors' collection is a solve's last walk), so the
pool and the search that follow do not carry it. It is kept
where it is no larger than the hash set of a walk at its limit (:func:`_one_bit_fits`): at the default limit, arms
of up to 476, 108 and 57 markets in halves of at most two, three and four (254 MB at 108 markets, 78 MB at 89,
7 MB at 60). Timed against the walk with the low-bit hash set it replaced, the two interleaved on one core, a walk
is level with it while it holds few groups (0.998 +/- 0.003 and 0.999 +/- 0.003 of its seconds at 5 and 54
thousand groups held, 60 markets; 0.995 +/- 0.005 at 54 thousand, 89 markets, the caches emptied before each walk)
and shorter as it holds more (0.951 +/- 0.010 at 0.57 million and 0.826 +/- 0.006 at 2.8 million, 60 markets;
0.873 +/- 0.016 at 6.4 million, 89 markets): on a walk's recorded lookups replayed alone, the bits cost 0.25 s
where a hash set cost 0.82 to 0.88 s (6.4 million held).

The hash set. An arm with more places keeps the places a walk has met in a hash set (open addressing, linear
probing, at least half the slots empty), as does a walk begun while another holds the geometry's bits, and one
whose bit array cannot be allocated. The places a
walk meets are not scattered: groups that share their first markets are consecutive in the enumeration, so they
arrive as runs of consecutive integers, and once the groups of five and six markets are met those runs span many
times the set's slots. A slot that keeps consecutive places in consecutive slots then sends runs a table size apart
to one block of slots, and each lookup reads to the end of what they filled. :func:`_slot` mixes every bit of the
place (two rounds of xor-shift and multiply, a last xor-shift) before cutting it to the table, which leaves a place
where random slots would: on a simulated 89-market arm with market levels a factor of 7 apart and 60% of the groups
within the line, a walk to its limit with the hash set read 30 million slots past the first for 49 million lookups,
where low-bit slots read 69.5 billion and took about four times as long (89 to 110 s against 26 to 27 s, four runs
each, back to back on one core; on a quieter machine the hash set's walk took 21 to 22 s and the same walk with
one bit a place 13.6 to 13.8 s, three runs each). The mix gives up the low-bit slot's one advantage, that places
near each other in the enumeration read slots near each other: where the low-bit slot did not pile up, the mixed
one costs 0.07% and 0.70% more of a walk's seconds on a 120-market arm at 0.5 and 3.6 million groups held (2.9 +/-
1.3 ms of 4.2 s and 58 +/- 21 ms of 8.2 s, the hash set's lookups replayed alone).

What a walk reports. Asked to report, each tree pair's walk counts its work (:class:`TreeWalk`): the node pairs
popped and those cut by their boxes, the set pairs compared, those within the line, the groups new and met before,
and, for a hash set, the slots its lookups read past their first. With ``verbose``, :func:`collect` logs one line a
tree pair as its walk ends and one line with its answer (CLAUDE.md invariant 10); silent, it emits nothing and its
walks keep no counts (:func:`_join`). The counts show what a threshold costs: at one every group passes, on a
30-market arm, the boxes cut no node pair and nine set pairs in ten reach a group met before.

The limit. A walk learns that its collection is past :data:`JOIN_LIMIT` only by holding that many groups: it stops
at the first group over (:func:`_join`), and the pass then answers. Where a count the streamed path already holds
shows the collection past the limit, no walk starts (:func:`.streamed._past_limit`). The streamed path's cutoff
gives its walk a limit of its own, a little past the column cap (:func:`.streamed.cutoff_for`).

The margin. The join must not lose a group the pass keeps, so its line carries a margin that covers every rounding
between the panel and its comparison (CLAUDE.md invariant 9), bounded from the magnitudes of the data before they
are centred: a large shared factor cancels in the coordinates but not in their rounding. :class:`Bounds` gives it,
with :math:`\\gamma_k = k u / (1 - k u)` (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., 2002,
Lemma 3.1 and eq. 3.4 on p. 63) for every sum and product. For every split (A, B) of a group, with c its exact cost
and :math:`\\tilde d` the distance the join computes,

.. math::

   \\tilde d \\le c + F_{\\mathrm{fwd}}, \\qquad \\tilde d \\ge c - F_{\\mathrm{rev}},

and the scorer's computed cost and lower bound of a split lie within :math:`W_{sc}` of its exact cost. The first,
with the rounding of the line and of the scorer's rigorous reduced cost, gives the collection's margin; both give
pricing's, since its bar is a value it holds and every value in the pass's keep least lies within twice the margin of
it (:meth:`Bounds.price`). The tests check both inequalities against exact rational arithmetic on panels built to
break them: without the margin, every group at its own threshold is lost on the panels with a shared factor of 1e8.

The largest cost. The seed's pass also reports the largest cost of any group, which sets the LP's cost scale. A
group of m >= 3 markets costs at most 3/4 of its largest pair: averaged over the splits of one shape (p, q), the cost
is :math:`m / (2pq)` times the mean of the group's pairwise costs (the variance of a mean drawn without replacement,
Cochran, Sampling Techniques, 3rd ed., 1977, Theorem 2.2), and :math:`m / (2pq) \\le 3/4` for m >= 3. So the largest
cost is the largest pair's whenever the margin separates the two (:func:`largest_cost`); otherwise the pass runs.

Where it applies (:func:`applies`): ``ss_res`` with no period weights, covariates, unit weights other than one,
borders or spend gap, and rows with at least one principal direction. Elsewhere, and where a join would hold more
than its limit of groups (:data:`JOIN_LIMIT` unless the caller gives another), the pass runs.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from itertools import combinations
from typing import Callable, NamedTuple, Optional, Tuple

import numpy as np
from numba import njit

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import side_means as sm, strata

#: Compiled code is cached on disk only under this module name (see :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.set_join"
_CACHE = __name__ == CANONICAL_NAME

#: The most groups one join holds before the pass takes its work back. Each held group costs three 64-bit integers
#: in the buffers (they double as they fill) and, for the places met, two to four slots of the hash set (the set is
#: twice the buffers' size) or the arm's bit array, used only where it is no larger (:data:`SET_BITS`): at most 80
#: bytes a group, so a join at the limit holds under 1.4 GB. The cutoff's join has a limit of its own
#: (:func:`.streamed.cutoff_for`).
JOIN_LIMIT = 1 << 24
#: The bits of a hash set a walk spends on each group it holds at its limit, at the least: two slots of 64, the set
#: being twice the buffers' size. An arm with at most this many places for each group of the limit keeps one bit a
#: place in the set's stead (:func:`_one_bit_fits`), so the bit array is never the larger of the two.
SET_BITS = 128
#: The groups a join's first buffers hold (rounded up to a power of two); they double, within the walk, as it finds
#: more.
FIRST_CAP = 1 << 16
#: What a tree pair's walk counts (:func:`_join`), in the order of its work array.
WORK = ("node_pairs", "cut", "compared", "within", "repeats", "probes")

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


_U = 2.0 ** -53
#: Every bound quantity below is a sum, product or square root of at most 1e9 nonnegative doubles along any one chain,
#: so its relative rounding is below gamma_{1e9} < 1.2e-7 (Higham, Lemma 3.1); each is inflated by this factor.
_INF = 1.0 + 1e-6


def _gam(k: int) -> float:
    return k * _U / (1.0 - k * _U)


def applies(objective: str, weights, cov, unit_weights, borders, spend_gap) -> bool:
    """Whether a group's cost is the least distance between its halves' plain mean rows, over every split: ``ss_res``
    with no period weights, covariates, borders or spend gap, and unit weights absent or all one."""
    plain = unit_weights is None or bool(np.all(np.asarray(unit_weights, dtype=float) == 1.0))
    return (objective == "ss_res" and weights is None and cov is None and plain and borders is None
            and spend_gap is None)


def _binom(n: int, kmax: int) -> np.ndarray:
    """C(a, b) for a <= n and b <= kmax, as int64: a group's place needs no b above its size, at most 2Q."""
    B = np.zeros((n + 1, kmax + 1), np.int64)
    for a in range(n + 1):
        for b in range(min(a, kmax) + 1):
            B[a, b] = math.comb(a, b)
    return B


# ------------------------------------------------------------------------------------------------- the margin

class Bounds:
    """The constants of the join's margin for one arm (none depends on the duals), from the exact arrays the
    coordinates are computed from: the rows ``X`` (:func:`.strata.cost_rows`), their centring ``Xc``, the kept
    singular vectors ``V`` and the markets' coordinates ``C`` (:func:`.side_means.principal_rows`).

    The forward error. The difference of two sets' coordinates is ``(H g) V + Delta``, with ``H g`` the exact
    level-removed gap of the split and ``||Delta|| <= d_err``: each market's level is computed with error at most
    gamma_{T+1} mean|y| and enters along ``1' V``; the centring's two subtractions err by u |X| and u |Xc|; the product
    ``Xc V`` by gamma_T |Xc| |V| (Higham, eq. 3.4) and a set's mean by gamma_Q max ||C_i||. With ``dev`` an upper bound
    on ``||V'V - I||_F`` (so sigma_max(V)^2 <= 1 + dev), and g = gamma_{d+3} for the computed squared distance,

        d~ <= (1 + g)(sigma_max sqrt(c) + d_err)^2 <= c + (g + (1 + g) dev) cmax + (1 + g)(2 s_V sqrt(cmax) d_err
        + d_err^2) = c + f_fwd,

    cmax bounding every split's exact cost (the largest pair's upper bound: a split's cost is the squared distance
    of two convex combinations of the markets' rows).

    The reverse error. ``Xc_i = (Xc_i V) V' + R_i`` for any V, with ``R_i`` holding the dropped directions and V's
    departure from orthonormality, bounded from its computed value and that value's rounding: sqrt(c) <= s_V
    (||dP|| + Z) + a, so d~ >= c - f_rev with f_rev = (g + dev) cmax + 2 sqrt(cmax)(a + s_V Z).

    The scorer's error. :func:`.columns._lo_at` and :func:`.columns._up_at` give a split of computed cost s the bounds
    lo <= c <= up; in real arithmetic up - lo <= 2 g_s s / (1 - g_s^2) + 2 e_s / (1 - g_s) + e_mu + 4 e_r a_s + e_r^2,
    a_s = sqrt((s + e_s) / (1 - g_s)), each term nondecreasing in s, e_r and e_mu, plus the rounding of the two
    evaluations (32 u (a_s + e_r)^2 + 8 eta); ``w_sc`` is that at the largest s and the largest e_r and e_mu any split
    can have."""

    def __init__(self, Y, X, Xc, V, C, Q, consts, pair_up):
        n, T = Y.shape
        self.Q = int(Q)
        d = V.shape[1]
        aV = np.abs(V)
        G = V.T @ V
        eG = _gam(T) * (aV.T @ aV) * (1.0 + _gam(T))
        dev = (np.linalg.norm(G - np.eye(d)) * (1.0 + _U) + np.linalg.norm(eG)) * _INF
        sV = math.sqrt(1.0 + dev) * (1.0 + 4.0 * _U)
        norms = lambda M: np.sqrt(np.einsum("ij,ij->i", M, M))  # noqa: E731
        off = _gam(T + 1) * np.abs(Y).mean(axis=1) * _INF                 # |level - computed level| per market
        oneV = (np.linalg.norm(V.sum(axis=0)) + _gam(T) * np.linalg.norm(aV.sum(axis=0))) * _INF * _INF
        epseta = 1.001 * _U * norms(np.abs(X) + np.abs(Xc)) * _INF       # the centring's two roundings
        zeta = _gam(T) * norms(np.abs(Xc) @ aV) * (1.0 + _gam(T)) * _INF  # the product Xc V
        xi = _gam(Q) * float(norms(C).max()) * _INF                       # a set's mean
        self.d_err = 2.0 * (float(off.max()) * oneV + sV * float(epseta.max()) + float(zeta.max()) + xi) * _INF
        F = Xc - C @ V.T
        eF = _gam(d + 2) * (np.abs(Xc) + np.abs(C) @ aV.T) * (1.0 + _gam(d + 1))
        rho = float(((norms(F) + norms(eF)) * _INF + sV * zeta).max()) * _INF
        O = float((off * math.sqrt(T) + epseta).max()) * _INF
        Z = 2.0 * (float(zeta.max()) + xi) * _INF
        a = 2.0 * (rho + O) * _INF
        cmax = float(pair_up) * _INF
        g = _gam(d + 3)
        self.cmax, self.dev, self.s_v = cmax, dev, sV
        self.f_fwd = ((g + (1.0 + g) * dev) * cmax
                      + (1.0 + g) * (2.0 * sV * math.sqrt(cmax) * self.d_err + self.d_err ** 2)) * _INF
        self.f_rev = ((g + dev) * cmax + 2.0 * math.sqrt(cmax) * (a + sV * Z)) * _INF
        self.d_max = (1.0 + g) * (sV * math.sqrt(cmax) + self.d_err) ** 2 * _INF    # every computed distance
        Nu, sw, k1t, g_s, g_mu, eta = consts
        k1 = float(np.max(k1t[2:])) if k1t.size > 2 else float(np.max(k1t))
        acn = 2.0 * (1.0 + _gam(2 * Q + 2)) * float(np.max(Nu)) * _INF   # sum_p |c_p| Nu_p: the c_p sum to 1 and -1
        e_r = k1 * acn * sw * _INF
        rbar = acn * (1.0 + 2.0 * k1)
        e_mu = g_mu * g_mu * rbar * rbar * sw * sw * _INF
        e_s = 2.0 * T * eta
        smax = (1.0 + g_s) * ((math.sqrt(cmax) + e_r) ** 2 + e_mu + e_s) * _INF
        a_s = math.sqrt((smax + e_s) / (1.0 - g_s)) * _INF
        self.s_max = smax
        self.w_sc = (2.0 * g_s * smax / (1.0 - g_s * g_s) + 2.0 * e_s / (1.0 - g_s) + e_mu + 4.0 * e_r * a_s
                     + e_r * e_r + 32.0 * _U * (a_s + e_r) ** 2 + 8.0 * eta) * _INF
        self.g_k = _gam(4 * Q + 8)

    def _pi(self, pi) -> float:
        """The sum of the 2Q largest |pi|: the most the duals of a group's markets can add."""
        a = np.sort(np.abs(np.asarray(pi, dtype=float)))[::-1]
        return float(a[:2 * self.Q].sum()) * _INF

    def collect(self, thr: float, sigma: float, pi, gwidth: float = _gam(9)) -> float:
        """The margin of the join at the line fl(thr + sigma): every group whose rigorous reduced cost (the pass's,
        :func:`.columns._rc_lower`'s formula) is at most ``thr`` has a split the join emits. The reduced cost's own
        rounding is at most 5.01 gwidth (cmax + |sigma| + the duals' 2Q largest), and the line's, summed from at most
        4Q + 8 terms in any order, gamma_{4Q+8} of their magnitudes."""
        Pi = self._pi(pi)
        e_rc = 5.01 * gwidth * (self.cmax + abs(sigma) + Pi)
        num = self.f_fwd + e_rc + self.w_sc + self.g_k * (abs(thr) + abs(sigma) + 2.0 * Pi)
        return num / (1.0 - self.g_k) * _INF

    def price(self, sigma: float, pi, scale: float, tol: float, T: float, vmax: float) -> float:
        """The margin of pricing, in the join's units (values divided by ``scale``). A held value is a split's
        computed distance less its sets' weights, within E of the pass's value of its group (shifted by sigma and
        divided by scale) in both directions; so the bar T, the keep-th held value, is at least the pass's keep-th
        less E, and a join at T + 2 marg with margin marg >= E holds every group the pass keeps."""
        Pis = self._pi(pi) / scale * (1.0 + 2.0 * _U)
        s = self.d_max + self.s_max
        E = (max(self.f_fwd, self.f_rev) + self.w_sc
             + self.g_k * (2.0 * s + (abs(sigma) + abs(tol)) / scale + 3.0 * Pis)) * _INF
        mag = (abs(T) if math.isfinite(T) else s) + (abs(vmax) if math.isfinite(vmax) else 0.0) + 2.0 * Pis
        return (E + self.g_k * mag) / (1.0 - self.g_k) * _INF


# ------------------------------------------------------------------------------------------------ the geometry

class Geometry:
    """An arm's sets, their coordinates, trees and margin constants, built once (:func:`geometry`).

    ``sets`` is the :class:`.side_means.SetGeometry`; ``P``, ``masks`` and ``mem`` its coordinates, masks and members
    in tree order; ``bounds`` the :class:`Bounds`; ``pair_max`` the largest computed cost of a pair and
    ``cmax_bound`` an upper bound on the computed cost of any larger group (:func:`largest_cost`); ``places`` the
    arm's groups of 2 to 2Q markets, the length of the enumeration a place indexes.

    The geometry also keeps the walks' bit array (:func:`_borrow`): one bit a place, allocated at the first walk
    that uses it, every bit clear between walks, lent to one walk at a time, and given up on :meth:`release`.
    ``_lent`` marks the array from the moment a walk is lent it until that walk hands it back clear
    (:func:`_return`); an array still marked is never lent again. The array is scratch space, not content: a
    pickled or copied geometry starts without it."""

    def __init__(self, n, Q, sets, bounds, pair_max, cmax_bound):
        self.n, self.Q, self.sets, self.bounds = int(n), int(Q), sets, bounds
        self.P, self.masks, self.mem = sets.P, sets.masks, sets.members
        self.binom = _binom(self.n, 2 * self.Q)
        self.pair_max, self.cmax_bound = float(pair_max), float(cmax_bound)
        self.depth = int(sets.depth)
        self.places = sum(math.comb(self.n, k) for k in range(2, min(2 * self.Q, self.n) + 1))
        self._bits: Optional[np.ndarray] = None
        self._walking = threading.Lock()
        self._lent = False

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_bits"] = None
        del state["_walking"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._walking = threading.Lock()

    def release(self) -> None:
        """Lets go of the walks' bit array, for a caller whose walks are done: its memory (78 MB on an 89-market
        arm in halves of three, at most 268 MB at the default limit) goes back, and the next walk to borrow
        allocates a new one. A walk that holds the array keeps it to its end: the geometry forgets the array, the
        walk does not."""
        self._bits = None

    def weights(self, pi):
        """Each set's weight pi(S) in tree order, each node's largest, and each leaf's sets by weight, largest
        first."""
        pi = np.asarray(pi, dtype=float)
        W = np.zeros(self.mem.shape[0])
        for c in range(self.mem.shape[1]):
            ok = self.mem[:, c] >= 0
            W[ok] += pi[self.mem[ok, c]]
        s = self.sets
        return W, _node_max(W, s.ns, s.ne), _leaf_order(W, s.ns, s.ne, s.left)


def geometry(Y: np.ndarray, Q: int, scorer) -> Optional[Geometry]:
    """The :class:`Geometry` of the arm whose rows are ``Y`` (one per market, the scorer's) and whose scorer is
    ``scorer``, or None when the rows have no principal direction (every cost zero), where the pass runs."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or Y.shape[0] != scorer.n:
        raise MlsynthConfigError(f"The set join needs one row per market of the scorer's arm: got "
                                 f"{Y.shape[0] if Y.ndim else 0} rows for {scorer.n} markets.")
    if not np.all(np.isfinite(Y)):
        raise MlsynthDataError("The set join needs finite rows.")
    n = Y.shape[0]
    X = strata.cost_rows(Y, "ss_res")
    Xc, V, C = sm.principal_rows(X)
    if V is None or n < 2:
        return None
    table = sm.set_table(n, Q)
    sets = sm.set_geometry(sm.set_means(C, table, np.ones(n)), table)
    pairs = np.array(list(combinations(range(n), 2)), dtype=np.int64)
    R = np.full((pairs.shape[0], scorer.width), -1, np.int64)
    R[:, :2] = pairs
    cost, _, up, _ = scorer.score_rows(R)
    bounds = Bounds(Y, X, Xc, V, C, Q, scorer.bound_constants, float(np.max(up)))
    pair_max = float(np.max(cost))
    cmax_bound = 0.75 * bounds.cmax * (1.0 + 4.0 * _U) + bounds.w_sc
    return Geometry(n, Q, sets, bounds, pair_max, cmax_bound)


def largest_cost(geo: Geometry) -> Optional[float]:
    """The largest computed cost of any group, the seed pass's: the largest pair's, when every larger group's
    computed cost is certainly below it (at most 3/4 of the largest exact pair cost plus the scorer's error, the
    module docstring); None otherwise."""
    return geo.pair_max if geo.cmax_bound < geo.pair_max else None


# ------------------------------------------------------------------------------------------------- the kernels

@njit(cache=_CACHE)
def _node_max(W, ns, ne):
    out = np.empty(ns.size)
    for k in range(ns.size):
        m = -np.inf
        for p in range(ns[k], ne[k]):
            if W[p] > m:
                m = W[p]
        out[k] = m
    return out


@njit(cache=_CACHE)
def _leaf_order(W, ns, ne, left):
    """Each leaf's sets by weight, largest first (a stable sort): within a pair of leaves the line th + W[p] + W[q]
    falls along the order, so the inner loop stops at the first q whose line is below p's distance to the box."""
    od = np.arange(W.size)
    for k in range(ns.size):
        if left[k] < 0:
            o = np.argsort(-W[ns[k]:ne[k]], kind="mergesort")
            for i in range(o.size):
                od[ns[k] + i] = ns[k] + o[i]
    return od


@njit(cache=_CACHE, inline="always")
def _pointbox(P, p, lo, hi, b, r):
    """The squared distance from set p to node b's box on the first r coordinates: at most the computed distance to
    any set in the box (each term at most that coordinate's, rounding monotone, fewer nonnegative terms)."""
    s = 0.0
    for c in range(r):
        x = P[p, c]
        g = 0.0
        if x < lo[b, c]:
            g = lo[b, c] - x
        elif x > hi[b, c]:
            g = x - hi[b, c]
        s += g * g
    return s


@njit(cache=_CACHE, inline="always")
def _boxgap(lo, hi, a, b, r):
    """The squared distance between nodes a's and b's boxes on the first r coordinates (as :func:`_pointbox`)."""
    s = 0.0
    for c in range(r):
        g = 0.0
        if lo[a, c] > hi[b, c]:
            g = lo[a, c] - hi[b, c]
        elif lo[b, c] > hi[a, c]:
            g = lo[b, c] - hi[a, c]
        s += g * g
    return s


@njit(cache=_CACHE, inline="always")
def _overlap(masks, p, q):
    for w in range(masks.shape[1]):
        if masks[p, w] & masks[q, w]:
            return True
    return False


@njit(cache=_CACHE)
def _dist(P, p, q):
    """The squared distance between sets p and q as the join computes it: coordinate differences, squared, summed in
    order."""
    s = 0.0
    for c in range(P.shape[1]):
        x = P[p, c] - P[q, c]
        s += x * x
    return s


@njit(cache=_CACHE)
def _merge(mem, p, q, buf):
    """The members of the disjoint sets p and q (each ascending, padded with -1), ascending into buf; their count."""
    w = mem.shape[1]
    i = 0
    j = 0
    m = 0
    while True:
        a = mem[p, i] if i < w else -1
        b = mem[q, j] if j < w else -1
        if a < 0 and b < 0:
            break
        if b < 0 or (a >= 0 and a < b):
            buf[m] = a
            i += 1
        else:
            buf[m] = b
            j += 1
        m += 1
    return m


@njit(cache=_CACHE)
def _place(buf, m, n, binom):
    """:func:`.columns.column_index` of the group buf[:m] (ascending): the groups of fewer markets, then its
    lexicographic rank among the groups of its size (the combinatorial number system: Knuth, The Art of Computer
    Programming 4A, 2011, section 7.2.1.3, eq. (20), with the ranks counted from the first group)."""
    idx = 0
    for k in range(2, m):
        idx += binom[n, k]
    prev = -1
    for t in range(m):
        g = buf[t]
        for j in range(prev + 1, g):
            idx += binom[n - 1 - j, m - 1 - t]
        prev = g
    return idx


@njit(cache=_CACHE, inline="always")
def _slot(key, mask):
    """The first slot of a place in a hash set of mask + 1 slots: the low bits of the place after two rounds of
    xor-shift and multiply and a last xor-shift (the constants of :func:`.vtree._hash`).

    The places a walk holds are not scattered. Groups that share their first markets are consecutive in the
    enumeration, so they arrive in runs of consecutive integers, and the groups of five and six markets fill
    stretches of the enumeration many times the set's size. A slot that kept consecutive places in consecutive
    slots (the place's high bits folded onto its low ones) is a perfect hash while every place is below the set's
    size, and fails once they are not: runs a table size apart land in the same block of slots, and each lookup
    reads on to the end of what they filled. Two such runs, a quarter of the slots each, left a place an eighth of
    the table from its first slot on average (16,384 slots at 2^17), where random slots leave it 0.5 and this mix
    0.49; on a 30-market arm with every group within the line a lookup read 988 slots past its first, 0.49 with
    this one. The tests hold the slot to what random slots give, on runs of consecutive places in any arrangement.

    Every operation wraps modulo 2^64, in the Python body as in the compiled one: ``np.multiply`` on unsigned
    scalars wraps without the warning their ``*`` raises."""
    h = np.uint64(key)
    h = np.multiply(h ^ (h >> np.uint64(30)), np.uint64(0xBF58476D1CE4E5B9))
    h = np.multiply(h ^ (h >> np.uint64(27)), np.uint64(0x94D049BB133111EB))
    h = h ^ (h >> np.uint64(31))
    return np.int64(h & np.uint64(mask))


@njit(cache=_CACHE)
def _rehash(oi, nout, size):
    """A hash set of ``size`` slots (a power of two, -1 empty) holding the places ``oi[:nout]``."""
    tab = np.full(size, -1, np.int64)
    mask = size - 1
    for i in range(nout):
        h = _slot(oi[i], mask)
        while tab[h] >= 0:
            h = (h + 1) & mask
        tab[h] = oi[i]
    return tab


@njit(cache=_CACHE)
def _grow(a):
    """``a`` copied into an array twice its size."""
    b = np.empty(2 * a.size, np.int64)
    b[:a.size] = a
    return b


@njit(cache=_CACHE)
def _clear(bits, places):
    """Clears the word of each of ``places`` in the bit array: every bit a walk set, given the places it held."""
    for i in range(places.size):
        bits[places[i] >> 6] = 0


@njit(cache=_CACHE)
def _seed(bits, places):
    """Sets the bit of each of ``places``: the walk then meets those groups as met before and holds none of them."""
    for i in range(places.size):
        bits[places[i] >> 6] |= np.uint64(1) << np.uint64(places[i] & 63)


def _places_held(seen, places: int) -> Optional[np.ndarray]:
    """``seen`` as the places a walk is seeded with (int64), None for none. Refused unless a one-dimensional array of
    integers from 0 to ``places`` - 1: a bit is set at each, so a place outside the arm would write outside the
    array."""
    if seen is None:
        return None
    held = np.asarray(seen)
    if held.ndim != 1:
        raise MlsynthConfigError(f"The places held must be a one-dimensional array; got {held.ndim} dimensions.")
    if held.dtype == np.bool_ or not np.issubdtype(held.dtype, np.integer):
        raise MlsynthConfigError(f"The places held must be integers; got {held.dtype}.")
    held = np.ascontiguousarray(held, dtype=np.int64)
    if held.size and (int(held.min()) < 0 or int(held.max()) >= places):
        raise MlsynthConfigError(f"The places held must be from 0 to {places - 1}, the arm's groups; got "
                                 f"{int(held.min())} to {int(held.max())}.")
    return held if held.size else None


@njit(cache=_CACHE, inline="always")
def _tally(work, npairs, ncut, ncmp, nin, nrep, npr):
    """Adds a walk's counts to its work array, in :data:`WORK`'s order: both of :func:`_join`'s returns report
    through it when the walk was given one."""
    work[0] += npairs
    work[1] += ncut
    work[2] += ncmp
    work[3] += nin
    work[4] += nrep
    work[5] += npr


@njit(cache=_CACHE)
def _join(P, W, Wn, od, masks, mem, binom, n, lo, hi, ns, ne, left, right, r, ra, rb, th, marg, oi, op, oq, tab,
          bits, nout, limit, stack, work):
    """The disjoint set pairs (p in tree ra, q in tree rb, p before q when ra == rb) with computed distance at most
    th + W[p] + marg + W[q]: each union's place, the first time the walk meets it, appended to ``oi`` from ``nout``
    with the pair in ``op``, ``oq``. Full buffers double. Returns ``(nout, oi, op, oq, tab)``, with ``nout`` =
    ``limit + 1`` as soon as one more union than the limit is met. ``stack`` bounds the walk: each step pops one
    node pair and pushes at most three, descending one level of one tree, so at most 4 depth + 3 are pending.

    The places met are kept in one of two ways, and the caller hands the walk one and None for the other. ``bits``
    is the arm's bit array, a bit for each place: a place is its group's rank in the enumeration, so no two groups
    share a bit, a lookup reads one word and nothing is ever moved. ``tab`` is a hash set of the places (twice the
    buffers' size, so at least half its slots are empty; it doubles with them), for arms whose places are too many
    for a bit each (:func:`_one_bit_fits`). The kernel compiled for each has only its own code: numba decides the
    tests on ``bits`` when it compiles the call.

    The walk adds what it did to ``work`` (:data:`WORK`): the node pairs it popped and those cut by their boxes,
    the set pairs whose distance it began, those within the line, those whose union it had met before, and the
    slots its hash set's lookups read past their first, the placing after a growth included (none with ``bits``).
    With ``work`` None it keeps no counts, and the kernel compiled for that call has none in it: numba decides the
    two tests on ``work`` when it compiles the call, and the counters, then read by nothing, are removed. The
    counts cost time where a walk is short: on a 60-market arm at its root's duals, walks of 0.2 and 0.5 s (54 and
    570 thousand groups) took 1.01 to 1.02 of their seconds with the counts kept and 1.00 to 1.01 without, over
    runs of 200 to 300 rounds, each paired in one process with the kernel as it was before it counted (a second
    compiled copy of that kernel read 0.99 to 1.00 of the first)."""
    d = P.shape[1]
    npairs = 0
    ncut = 0
    ncmp = 0
    nin = 0
    nrep = 0
    npr = 0
    buf = np.empty(2 * mem.shape[1], np.int64)
    s1 = np.empty(stack, np.int64)
    s2 = np.empty(stack, np.int64)
    sf = np.empty(stack, np.bool_)
    s1[0] = ra
    s2[0] = rb
    sf[0] = ra == rb
    top = 1
    while top > 0:
        top -= 1
        a = s1[top]
        b = s2[top]
        same = sf[top]
        npairs += 1
        if _boxgap(lo, hi, a, b, r) > th + Wn[a] + Wn[b] + marg:
            ncut += 1
            continue
        la = left[a] < 0
        lb = left[b] < 0
        if la and lb:
            for i in range(ns[a], ne[a]):
                p = od[i]
                wp = th + W[p] + marg
                pb = _pointbox(P, p, lo, hi, b, r)
                if pb > wp + Wn[b]:              # every line of the leaf is below p's distance to its box
                    continue
                j0 = i + 1 if same else ns[b]
                for j in range(j0, ne[b]):
                    q = od[j]
                    bound = wp + W[q]
                    if bound < pb:               # and so is every later one: the leaf's weights fall
                        break
                    if _overlap(masks, p, q):
                        continue
                    ncmp += 1
                    s = 0.0
                    c = 0
                    while c < d:
                        x = P[p, c] - P[q, c]
                        s += x * x
                        c += 1
                        if s > bound:
                            break
                    if s <= bound:
                        nin += 1
                        pl = _place(buf, _merge(mem, p, q, buf), n, binom)
                        if bits is not None:
                            word = pl >> 6
                            bit = np.uint64(1) << np.uint64(pl & 63)
                            met = (bits[word] & bit) != 0
                        else:
                            mask = tab.size - 1
                            h = _slot(pl, mask)
                            while tab[h] >= 0 and tab[h] != pl:
                                h = (h + 1) & mask
                                npr += 1
                            met = tab[h] == pl
                        if met:                      # met before, through another split
                            nrep += 1
                            continue
                        if nout == limit:
                            if work is not None:
                                _tally(work, npairs, ncut, ncmp, nin, nrep, npr)
                            return limit + 1, oi, op, oq, tab
                        if nout == oi.size:
                            oi = _grow(oi)
                            op = _grow(op)
                            oq = _grow(oq)
                            if bits is None:
                                tab = _rehash(oi, nout, 2 * oi.size)
                                mask = tab.size - 1
                                h = _slot(pl, mask)
                                while tab[h] >= 0:
                                    h = (h + 1) & mask
                                    npr += 1
                        if bits is not None:
                            bits[word] |= bit
                        else:
                            tab[h] = pl
                        oi[nout] = pl
                        op[nout] = p
                        oq[nout] = q
                        nout += 1
            continue
        if same:
            l, rr = left[a], right[a]
            s1[top], s2[top], sf[top] = l, l, True
            s1[top + 1], s2[top + 1], sf[top + 1] = l, rr, False
            s1[top + 2], s2[top + 2], sf[top + 2] = rr, rr, True
            top += 3
        elif (not la) and (lb or (ne[a] - ns[a]) >= (ne[b] - ns[b])):
            s1[top], s2[top], sf[top] = left[a], b, False
            s1[top + 1], s2[top + 1], sf[top + 1] = right[a], b, False
            top += 2
        else:
            s1[top], s2[top], sf[top] = a, left[b], False
            s1[top + 1], s2[top + 1], sf[top + 1] = a, right[b], False
            top += 2
    if work is not None:
        _tally(work, npairs, ncut, ncmp, nin, nrep, npr)
    return nout, oi, op, oq, tab


@njit(cache=_CACHE)
def _rows(mem, op, oq, width):
    R = np.full((op.size, width), -1, np.int64)
    buf = np.empty(2 * mem.shape[1], np.int64)
    for i in range(op.size):
        m = _merge(mem, op[i], oq[i], buf)
        for t in range(m):
            R[i, t] = buf[t]
    return R


@njit(cache=_CACHE)
def _hmax(hv, nh):
    m = -np.inf
    for i in range(nh):
        if hv[i] > m:
            m = hv[i]
    return m


@njit(cache=_CACHE)
def _topk(P, W, Wn, od, masks, mem, binom, n, lo, hi, ns, ne, left, right, r, ra, rb, vmax, marg, hv, hm, nh, keep,
          stack):
    """The keep distinct unions of least value s - W[p] - W[q] below vmax, held in (hv, hm = places, nh) across calls,
    by a walk nearest pair first whose bar is the held keep-th value. Any bar is safe (:meth:`Bounds.price` needs only
    that the held values are values of distinct groups); a tighter one finds a lower bar sooner."""
    d = P.shape[1]
    buf = np.empty(2 * mem.shape[1], np.int64)
    T = vmax if nh < keep else min(vmax, _hmax(hv, nh))
    s1 = np.empty(stack, np.int64)
    s2 = np.empty(stack, np.int64)
    sf = np.empty(stack, np.bool_)
    s1[0] = ra
    s2[0] = rb
    sf[0] = ra == rb
    top = 1
    while top > 0:
        top -= 1
        a = s1[top]
        b = s2[top]
        same = sf[top]
        if _boxgap(lo, hi, a, b, r) - Wn[a] - Wn[b] > T + marg:
            continue
        la = left[a] < 0
        lb = left[b] < 0
        if la and lb:
            for i in range(ns[a], ne[a]):
                p = od[i]
                pb = _pointbox(P, p, lo, hi, b, r)
                if pb > T + W[p] + Wn[b] + marg:
                    continue
                j0 = i + 1 if same else ns[b]
                for j in range(j0, ne[b]):
                    q = od[j]
                    bound = T + W[p] + W[q] + marg
                    if bound < pb:
                        break
                    if _overlap(masks, p, q):
                        continue
                    s = 0.0
                    c = 0
                    while c < d:
                        x = P[p, c] - P[q, c]
                        s += x * x
                        c += 1
                        if s > bound:
                            break
                    if s > bound:
                        continue
                    val = s - W[p] - W[q]
                    if val >= T:
                        continue
                    mk = _place(buf, _merge(mem, p, q, buf), n, binom)
                    found = -1
                    for h in range(nh):
                        if hm[h] == mk:
                            found = h
                            break
                    if found >= 0:
                        if val < hv[found]:
                            hv[found] = val
                            if nh == keep:
                                T = min(vmax, _hmax(hv, nh))
                    elif nh < keep:
                        hv[nh] = val
                        hm[nh] = mk
                        nh += 1
                        if nh == keep:
                            T = min(vmax, _hmax(hv, nh))
                    else:
                        jj = 0
                        for h in range(1, nh):
                            if hv[h] > hv[jj]:
                                jj = h
                        hv[jj] = val
                        hm[jj] = mk
                        T = min(vmax, _hmax(hv, nh))
            continue
        if same:
            l, rr = left[a], right[a]
            s1[top], s2[top], sf[top] = l, rr, False
            s1[top + 1], s2[top + 1], sf[top + 1] = rr, rr, True
            s1[top + 2], s2[top + 2], sf[top + 2] = l, l, True
            top += 3
        else:
            if (not la) and (lb or (ne[a] - ns[a]) >= (ne[b] - ns[b])):
                c1a, c1b, c2a, c2b = left[a], b, right[a], b
            else:
                c1a, c1b, c2a, c2b = a, left[b], a, right[b]
            g1 = _boxgap(lo, hi, c1a, c1b, r) - Wn[c1a] - Wn[c1b]
            g2 = _boxgap(lo, hi, c2a, c2b, r) - Wn[c2a] - Wn[c2b]
            if g1 <= g2:                         # the nearer pair on top: walked first
                s1[top], s2[top], sf[top] = c2a, c2b, False
                s1[top + 1], s2[top + 1], sf[top + 1] = c1a, c1b, False
            else:
                s1[top], s2[top], sf[top] = c1a, c1b, False
                s1[top + 1], s2[top + 1], sf[top + 1] = c2a, c2b, False
            top += 2
    return nh


@njit(cache=_CACHE)
def _neg_sums(rc):
    """The bound pass's two sums, in enumeration order: the negative reduced costs and their magnitudes."""
    s2 = 0.0
    sabs = 0.0
    for i in range(rc.size):
        x = rc[i]
        if x < 0.0:
            s2 += x
            sabs += -x
    return s2, sabs


# ------------------------------------------------------------------------------------------------ the queries

def _stack(geo: Geometry) -> int:
    return 4 * geo.depth + 8


class TreeWalk(NamedTuple):
    """One tree pair's walk, as :func:`_join_all` reports it when the walk ends: ``sizes``, the markets in a set of
    each tree; the kernel's counts (:data:`WORK`); ``new``, the groups it found that no walk before it had;
    ``held``, the groups held after it; ``stopped``, whether it met one group more than the limit; and its
    ``seconds``. A set pair within the line is new, met before, or (once, where the walk stopped) the one that did
    not fit: ``within == new + repeats + stopped``. ``probes`` is None for a walk that kept one bit a place, which
    has no slots to read."""

    sizes: Tuple[int, int]
    node_pairs: int
    cut: int
    compared: int
    within: int
    repeats: int
    probes: Optional[int]
    new: int
    held: int
    stopped: bool
    seconds: float


def _walk_line(w: TreeWalk) -> str:
    """The log line of one tree pair's walk."""
    kept = "one bit a place" if w.probes is None else f"{w.probes} slots read past the first"
    return (f"set join: sets of {w.sizes[0]} and {w.sizes[1]} markets, {w.node_pairs} node pairs, {w.cut} cut by "
            f"their boxes, {w.compared} set pairs compared, {w.within} within the line, {w.new} groups new, "
            f"{w.repeats} met before, {kept}, {w.held} held"
            f"{', stopped past its limit' if w.stopped else ''}, {w.seconds:.2f} s")


def _first_cap() -> int:
    """The first buffers' size: :data:`FIRST_CAP` rounded up to a power of two."""
    return 1 << max(int(FIRST_CAP) - 1, 0).bit_length()


def _one_bit_fits(places: int, limit: int) -> bool:
    """Whether a bit for each of an arm's ``places`` takes no more memory than the hash set of a walk that holds
    ``limit`` groups: that set has two 64-bit slots a group at the least (:data:`SET_BITS`), and never fewer than
    twice the first buffers. At the default limit the bit array is then at most 268 MB (2^28 bytes, that set's own
    size), which covers arms of up to 476, 108 and 57 markets in halves of at most two, three and four. The rule
    also bounds the one thing a bit walk does that is not counted in groups, zeroing the array after a walk that
    stopped: the array has no more words than that hash set has slots, each of which the set's walk had to write
    empty before using."""
    return places <= SET_BITS * max(int(limit), _first_cap())


def _borrow(geo: Geometry, limit: int) -> Optional[np.ndarray]:
    """The arm's bit array for one walk, every bit clear, or None for a walk that keeps a hash set: where a bit a
    place does not fit (:func:`_one_bit_fits`), while another walk on this geometry holds the array, or where the
    array cannot be allocated (``MemoryError``; a hash set grows with the groups a walk holds, so the walk can
    still answer). The array is allocated at the first walk that borrows it and kept for the next (CLAUDE.md
    invariant 12): zeroed memory is paid for once, where a new array for each walk cost 15 ms of a 0.34 s walk on
    an 89-market arm (78 MB).

    The array is marked (``geo._lent``) before its walk can set a bit, and only :func:`_return`, after a walk that
    left every bit clear, takes the mark off. Bits set therefore imply the mark, whatever stops a walk and
    wherever: an array found marked here was left by a walk that did not hand it back clear, and the geometry lets
    go of it before the next one is made, so the two are never held together. The borrower gets the array read or
    made here, not what the geometry holds a moment later: a release from another thread in between leaves this
    walk its array. The lock taken here goes back with the array (:func:`_return`), or at once where none is
    lent."""
    if not _one_bit_fits(geo.places, limit) or not geo._walking.acquire(blocking=False):
        return None
    try:
        bits = geo._bits
        if bits is None or geo._lent:
            geo._bits = None
            bits = geo._bits = np.zeros((geo.places + 63) >> 6, np.uint64)
        geo._lent = True
        return bits
    except BaseException as error:
        geo._walking.release()
        if isinstance(error, MemoryError):
            return None
        raise


def _return(geo: Geometry, clear: bool) -> None:
    """Hands back the array :func:`_borrow` lent, and the lock taken with it. ``clear`` says the walk ended with
    every bit clear again: the mark comes off, and the array stays for the next walk. Otherwise the walk did not
    end (its report raised, it was interrupted, memory ran out) and bits are set that nothing lists: the geometry
    lets go of the array, and the mark stays on, so that array is not lent again even where this call is itself
    interrupted."""
    if clear:
        geo._lent = False
    else:
        geo._bits = None
    geo._walking.release()


def _join_all(geo: Geometry, W, Wn, od, th: float, marg: float, limit: int,
              report: Optional[Callable[[TreeWalk], None]] = None, seen: Optional[np.ndarray] = None):
    """Every union of a disjoint set pair within the line, once, in enumeration order: (places, rows), or None when
    the unions number more than ``limit``. One walk of each tree pair: the buffers grow within it (:func:`_join`),
    and it stops at the first union past the limit. ``report`` is called with each tree pair's :class:`TreeWalk` as
    its walk ends, the one that stopped included; with no report a walk keeps no counts (:func:`_join`).

    The walk borrows the geometry's bit array where a bit a place fits (:func:`_borrow`) and hands it back as it
    ends (:func:`_return`): clear after a walk that returned, with groups or stopped past its limit; let go of
    after one that did not return, and the next walk then allocates one. An interruption between two of these
    steps can at worst leave the lock taken, after which every walk on the geometry keeps a hash set: on no path
    is an array lent with a bit set.

    ``seen`` (:func:`_places_held`; None for none) are places the caller holds already: the unions returned are
    those not among them, and the limit counts those alone (:func:`_walk`)."""
    limit = max(int(limit), 0)
    bits = _borrow(geo, limit)
    clear = False
    try:
        got = _walk(geo, W, Wn, od, th, marg, limit, report, bits, seen)
        clear = True
        return got
    finally:
        if bits is not None:
            _return(geo, clear)


def _walk(geo: Geometry, W, Wn, od, th: float, marg: float, limit: int,
          report: Optional[Callable[[TreeWalk], None]], bits: Optional[np.ndarray],
          seen: Optional[np.ndarray] = None):
    """:func:`_join_all`'s walks, with ``bits`` the borrowed bit array (returned clear) or None for a hash set.

    ``seen`` are places held already. With a bit a place their bits are set before the first walk
    (:func:`_seed`), so the kernel meets each as met before: its buffers hold none of them, and its limit is the
    caller's. A hash set cannot be seeded, since it is rebuilt from the walk's own buffers each time they grow
    (:func:`_rehash`); that walk is given room for the held places as well, holds them, and drops them here before
    a row is built, returning None when the rest number more than the limit. Either way the answer is the unseeded
    walk's unions that are not among ``seen``, in the same order, or None when those number more than ``limit``.
    A :class:`TreeWalk` reported by a hash-set walk counts the held places among its new groups."""
    s = geo.sets
    cap = _first_cap()
    oi = np.empty(cap, np.int64)
    op = np.empty(cap, np.int64)
    oq = np.empty(cap, np.int64)
    tab = None if bits is not None else np.full(2 * cap, -1, np.int64)
    room = limit
    if seen is not None:
        if bits is not None:
            _seed(bits, seen)
        else:
            room = limit + int(seen.size)
    nout = 0
    for a in range(s.roots.size):
        for b in range(a, s.roots.size):
            work = np.zeros(len(WORK), np.int64) if report is not None else None
            before, t0 = nout, time.perf_counter()
            nout, oi, op, oq, tab = _join(geo.P, W, Wn, od, geo.masks, geo.mem, geo.binom, geo.n, s.lo, s.hi, s.ns,
                                          s.ne, s.left, s.right, s.r, s.roots[a], s.roots[b], float(th), float(marg),
                                          oi, op, oq, tab, bits, nout, room, _stack(geo), work)
            if report is not None:
                held = min(int(nout), room)
                sizes = tuple(int(np.count_nonzero(geo.mem[s.ns[s.roots[t]]] >= 0)) for t in (a, b))
                counts = [int(x) for x in work]
                if bits is not None:
                    counts[WORK.index("probes")] = None
                report(TreeWalk(sizes, *counts, held - int(before), held, bool(nout > room),
                                time.perf_counter() - t0))
            if nout > room:
                if bits is not None:
                    bits.fill(0)
                return None
    o = np.argsort(oi[:nout], kind="stable")
    places, p, q = oi[:nout][o], op[:nout][o], oq[:nout][o]
    if bits is not None:
        _clear(bits, places)
        if seen is not None:
            _clear(bits, seen)
    elif seen is not None:
        new = ~np.isin(places, seen)
        places, p, q = places[new], p[new], q[new]
        if places.size > limit:
            return None
    width = max(min(2 * geo.Q, geo.n), 1)
    return places, _rows(geo.mem, p, q, width)


def _rigorous_rc(R, lo, pi, sigma, gwidth):
    """The pass's rigorous reduced cost of each row, its operations in its order (:func:`.columns._score_pass`)."""
    rc = lo - sigma
    mag = np.abs(lo) + sigma
    for j in range(R.shape[1]):
        ok = R[:, j] >= 0
        rc[ok] = rc[ok] - pi[R[ok, j]]
        mag[ok] = mag[ok] + np.abs(pi[R[ok, j]])
    return rc - 2.0 * gwidth * (mag + np.abs(rc))


def collect(geo: Geometry, scorer, pi, sigma: float, thr: float, limit: Optional[int] = None,
            verbose: bool = False, seen=None):
    """The groups whose rigorous reduced cost at ``pi``, ``sigma`` is at most ``thr``, as the pass's collection
    returns them (:func:`.streamed.survivors`): ``(members int32, cost, lo, up, side, full rows, reduced costs)`` in
    enumeration order; None past ``limit`` (:data:`JOIN_LIMIT` when None) groups.

    ``seen`` (None for none) are the places (full rows) of groups the caller holds already, in any order: the
    collection is then the groups at or below ``thr`` that are not among them, ``limit`` counts those alone, and
    none of the held groups is scored again (CLAUDE.md invariant 12). With the places of every group at or below a
    lower threshold, as a collection at that threshold and these duals returns them, the answer is the groups
    above it and at or below ``thr``. Places that are not the arm's are refused (:func:`_places_held`).

    ``verbose`` (off by default, when nothing is emitted) logs through this module's logger, at INFO, one line a
    tree pair as its walk ends (:func:`_walk_line`: the node pairs popped and cut, the set pairs compared and within
    the line, the groups new and met before, what kept the places met (one bit a place, or a hash set and the
    slots its lookups read past their first), the groups held, the seconds), then one line with the answer: the
    groups kept, or that the walk stopped past its limit and the pass answers."""
    limit = JOIN_LIMIT if limit is None else int(limit)
    held = _places_held(seen, geo.places)
    pi = np.asarray(pi, dtype=float)
    W, Wn, od = geo.weights(pi)
    th = float(thr) + float(sigma)
    marg = geo.bounds.collect(float(thr), float(sigma), pi, scorer.gwidth)
    report = None
    if verbose:
        _ensure_handler()
        t0 = time.perf_counter()

        def report(w: TreeWalk) -> None:
            logger.info(_walk_line(w))
    got = _join_all(geo, W, Wn, od, th, marg, limit, report, held)
    if got is None:
        if verbose:
            logger.info("set join: more than %d groups within the line at threshold %.10g: the pass answers, %.2f s",
                        limit, float(thr), time.perf_counter() - t0)
        return None
    full, R = got
    cost, lo, up, side = scorer.score_rows(R)
    rc = _rigorous_rc(R, lo, pi, sigma, scorer.gwidth)
    keep = rc <= thr
    if verbose:
        logger.info("set join: %d groups at or below threshold %.10g, %.2f s", int(np.count_nonzero(keep)),
                    float(thr), time.perf_counter() - t0)
    return (np.ascontiguousarray(R[keep], dtype=np.int32), cost[keep], lo[keep], up[keep],
            side[keep].astype(np.int32), full[keep], rc[keep])


def bound_terms(geo: Geometry, scorer, pi, sigma: float, limit: Optional[int] = None, verbose: bool = False):
    """The bound pass's sums (``(s2, sabs)``: the negative rigorous reduced costs and their magnitudes, summed in
    enumeration order, as the pass sums them), or None past ``limit``. ``verbose`` logs the collection's walk
    (:func:`collect`)."""
    got = collect(geo, scorer, pi, sigma, 0.0, limit, verbose)
    if got is None:
        return None
    return _neg_sums(got[6])


def price(geo: Geometry, scorer, pi, sigma: float, scale: float, keep: int, tol: float, mode: int,
          limit: Optional[int] = None):
    """The groups a pricing pass keeps, as rows (ascending members padded with -1): mode 0, the ``keep`` cheapest by
    computed cost; mode 1, the ``keep`` of most negative value s scale - sigma - pi(G) below -``tol``; ties to the
    earlier group, as the pass's heap keeps them (:func:`.columns._heap_add`). None past ``limit``."""
    limit = JOIN_LIMIT if limit is None else int(limit)
    pi = np.asarray(pi, dtype=float)
    if mode == 1:
        sc, sg, tl, pz = float(scale), float(sigma), float(tol), pi
        W, Wn, od = geo.weights(pi / sc)
        vmax = (sg - tl) / sc
    else:
        sc, sg, tl, pz = 1.0, 0.0, 0.0, np.zeros(geo.n)
        W, Wn, od = geo.weights(pz)
        vmax = np.inf
    b = geo.bounds
    s = geo.sets
    hv = np.empty(max(int(keep), 1))
    hm = np.zeros(max(int(keep), 1), np.int64)
    nh = 0
    m0 = b.price(sg, pz, sc, tl, vmax, vmax)
    for a in range(s.roots.size):
        for c in range(a, s.roots.size):
            nh = _topk(geo.P, W, Wn, od, geo.masks, geo.mem, geo.binom, geo.n, s.lo, s.hi, s.ns, s.ne, s.left,
                       s.right, s.r, s.roots[a], s.roots[c], float(vmax), m0, hv, hm, nh, int(keep), _stack(geo))
    T = vmax if nh < keep else min(vmax, float(hv[:nh].max()))
    marg = b.price(sg, pz, sc, tl, T, vmax)
    got = _join_all(geo, W, Wn, od, T + 2.0 * marg, marg, limit)
    if got is None:
        return None
    full, R = got
    cost, _, _, _ = scorer.score_rows(R)
    if mode == 1:
        v = cost * sc - sg
        for j in range(R.shape[1]):
            ok = R[:, j] >= 0
            v[ok] = v[ok] - pi[R[ok, j]]
        ok = v < -tl
        R, v, full = R[ok], v[ok], full[ok]
    else:
        v = cost
    o = np.lexsort((full, v))[:int(keep)]
    return R[o]
