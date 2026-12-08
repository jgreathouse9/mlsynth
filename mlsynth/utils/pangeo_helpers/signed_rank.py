"""Wilcoxon's signed-rank test, two-sided, compiled.

The test asks whether paired differences d_1, ..., d_n are symmetric about zero. Zero differences are dropped
(Wilcoxon's treatment); the c nonzero ones are ranked by magnitude, tied magnitudes taking the average of the ranks
they span, and the statistic is T, the sum of the ranks of the positive differences. Under the null each nonzero
difference is equally likely to carry either sign, so T is distributed as the sum of a random subset of the ranks.

The null distribution is chosen by scipy's ``method="auto"`` rule for ``scipy.stats.wilcoxon`` (scipy 1.18,
``scipy.stats._wilcoxon._wilcoxon_nd``), so that the p-value is scipy's:

* more than 50 differences: the normal approximation;
* otherwise, with no ties and no zeros: the exact distribution, from the counts of the 2^n subsets of 1..n by
  their sum (the recursion on the largest rank, which enters a subset or does not), two-sided as twice the
  smaller tail, at most 1;
* otherwise, with at most 13 differences: every one of the 2^c sign flips of the ranks, two-sided as twice the
  smaller tail, at most 1, each tail taking the sums within 100 machine epsilons of T relative to T;
* otherwise: the normal approximation.

The normal approximation centres T at c (c + 1) / 4 and scales it by
sqrt((c (c + 1) (2c + 1) - sum_g (t_g^3 - t_g) / 2) / 24), with t_g the size of tie group g among the nonzero
magnitudes, and has no continuity correction (scipy's default ``correction=False``); the p-value is
erfc(|z| / sqrt 2).

Ranks are half-integers and their sums are exact in double precision, so T is exact in every regime, and the
exact counts are integers below 2^50.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - the suite runs with numba installed; its absence is tested in a subprocess
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

EXACT_MAX = 50
FLIP_MAX = 13
_FLIP_RTOL = 100.0 * np.finfo(np.float64).eps


@njit(cache=True)
def _ranks(a):
    """Average ranks (1-based) of ``a`` and the tie term sum_g (t_g^3 - t_g)."""
    n = a.size
    order = np.argsort(a)
    r = np.empty(n)
    tie = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        t = j - i + 1.0
        tie += t * t * t - t
        i = j + 1
    return r, tie


@njit(cache=True)
def _flip_tails(r, t, rtol):
    """Sums of the ranks over all 2^c sign flips: how many are at most, and at least, T within the tolerance."""
    c = r.size
    gamma = abs(rtol * t)
    le = 0
    ge = 0
    for mask in range(1 << c):
        s = 0.0
        for k in range(c):
            if mask >> k & 1:
                s += r[k]
        if s <= t + gamma:
            le += 1
        if s >= t - gamma:
            ge += 1
    return le, ge


@lru_cache(maxsize=None)
def _cumulative(n: int) -> np.ndarray:
    """Cumulative counts: entry k is the number of subsets of 1..n whose sum is at most k."""
    c = np.zeros(n * (n + 1) // 2 + 1, dtype=np.int64)
    c[0] = 1
    for r in range(1, n + 1):
        c[r:r * (r + 1) // 2 + 1] += c[:r * (r - 1) // 2 + 1].copy()
    out = np.cumsum(c)
    out.flags.writeable = False
    return out


def exact_counts(n: int) -> np.ndarray:
    """Counts of the subsets of 1..n by their sum, k = 0 .. n (n + 1) / 2; refused past 50."""
    if n > EXACT_MAX:
        raise ValueError(f"exact counts are kept for at most {EXACT_MAX} differences, not {n}")
    cum = _cumulative(n)
    return np.diff(cum, prepend=0)


def _normal(t: float, c: int, tie: float) -> float:
    se = math.sqrt((c * (c + 1) * (2 * c + 1) - tie / 2) / 24)
    return math.erfc(abs((t - c * (c + 1) / 4) / se) / math.sqrt(2))


def signed_rank_p(d) -> float:
    """Two-sided p-value of Wilcoxon's signed-rank test on the differences ``d``; NaN when every one is zero."""
    d = np.asarray(d, dtype=np.float64)
    n = d.size
    nz = d[d != 0]
    c = nz.size
    if c == 0:
        return math.nan
    r, tie = _ranks(np.abs(nz))
    t = float(r[nz > 0].sum())
    if n > EXACT_MAX:
        return _normal(t, c, tie)
    if tie == 0.0 and c == n:
        cum = _cumulative(n)
        k = int(t)
        below = int(cum[k])
        above = int(cum[-1]) - (int(cum[k - 1]) if k > 0 else 0)
        return min(1.0, 2.0 * min(below, above) / 2.0 ** n)
    if n <= FLIP_MAX:
        le, ge = _flip_tails(r, t, _FLIP_RTOL)
        return min(1.0, 2.0 * min(le, ge) / 2.0 ** c)
    return _normal(t, c, tie)
