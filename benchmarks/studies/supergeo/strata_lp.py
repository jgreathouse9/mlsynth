"""LP-guided strata: strata that keep together the markets the root LP groups together.

Clustered strata (`strata.balanced_kmeans`) gather markets with similar paths, and anticlustered strata
(`strata_anti.py`) spread them out; neither looks at which markets form cheap groups, and on the planted design
neither keeps the good groups whole (PANGEO_ROADMAP.md, phase 4b). The root LP does look: its optimum x puts weight
on the groups a cheap design is made of. Two markets that share LP weight belong in one stratum.

1. `lp_weights`: the root LP's primal x, from the master LP (`columns._master`'s program, HiGHS, costs scaled by
   `mip._cost_scale`) over the groups whose reduced cost at the root's duals is near zero, which holds the LP's
   optimal basis, widened by the 20n groups of least reduced cost. Its value is the root LP's value.
2. `affinity`: A_ij, the LP weight of the groups holding both i and j.
3. `lp_strata`: strata of the given sizes maximising the affinity kept inside them, sum over pairs in one stratum of
   A_ij, by Kernighan-Lin passes over pairs of strata (`kl_partition`) from the balanced k-means strata. Swapping i
   (stratum a) with j (stratum b) changes the kept affinity by (A_i(b) - A_ij) - A_i(a) + (A_j(a) - A_ij) - A_j(b),
   A_i(c) the affinity between i and the markets of stratum c (A_ii = 0) (`swap_gain`). Single swaps alone stall on a
   group split two and two (measured: 75% of planted groups kept whole on a 64-market panel at s = 2)."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sps
from scipy.optimize import linprog

from mlsynth.utils.pangeo_helpers import mip, strata


def lp_weights(pool, root, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """The root LP's primal over the pool: (x, rows), the groups with positive weight and their weights."""
    n = int(pool.unit_indices.size)
    scale = mip._cost_scale(pool.cost)
    rc = np.asarray(root.reduced_costs, dtype=float)
    tol = 1e-6 * max(1.0, float(np.abs(pool.cost).max()))
    near = np.flatnonzero(rc <= tol)
    extra = np.argpartition(rc, min(20 * n, rc.size) - 1)[:min(20 * n, rc.size)]
    cols = np.union1d(near, extra)
    members = pool.members[cols]
    r, c = np.nonzero(members >= 0)
    A = sps.csr_matrix((np.ones(r.size), (members[r, c], r)), shape=(n, cols.size))
    res = linprog(pool.cost[cols] * scale, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size)),
                  b_ub=[-float(k)], bounds=(0, 1), method="highs")
    if res.status != 0:  # pragma: no cover - the near-zero reduced costs hold the root's optimal basis
        raise RuntimeError(f"the LP over the root's near-optimal groups did not solve ({res.message})")
    x = np.asarray(res.x, dtype=float)
    keep = x > 1e-12
    return x[keep], cols[keep]


def affinity(pool, x, rows, n: int) -> np.ndarray:
    """A_ij: the LP weight of the groups holding both i and j, zero on the diagonal."""
    A = np.zeros((n, n))
    for w, j in zip(x, rows):
        m = pool.members[j][pool.members[j] >= 0]
        A[np.ix_(m, m)] += w
    np.fill_diagonal(A, 0.0)
    return A


def kept(A, lab) -> float:
    """The affinity kept inside the strata: sum over pairs in one stratum of A_ij."""
    lab = np.asarray(lab)
    same = lab[:, None] == lab[None, :]
    return float(A[same].sum()) / 2.0


def swap_gain(A, lab, i, j) -> float:
    """The change in kept affinity from swapping markets i and j (in different strata)."""
    a, b = lab[i], lab[j]
    in_a, in_b = lab == a, lab == b
    return float((A[i, in_b].sum() - A[i, j]) - A[i, in_a].sum() + (A[j, in_a].sum() - A[i, j]) - A[j, in_b].sum())


def move_gain(A, lab, i, b) -> float:
    """The change in kept affinity from moving market i into stratum b: A_i(b) - A_i(a), a its own stratum (A_ii = 0)."""
    a = lab[i]
    return float(A[i, lab == b].sum() - A[i, lab == a].sum())


def _move_pass(A, lab, k, lo, hi, tol) -> bool:
    """Each market in turn moves to the stratum that gains most, when one gains and the sizes stay in [lo, hi]."""
    cnt = np.bincount(lab, minlength=k)
    moved = False
    for i in range(lab.size):
        a = lab[i]
        if cnt[a] <= lo:
            continue
        best, best_b = tol, -1
        for b in range(k):
            if b != a and cnt[b] < hi:
                g = move_gain(A, lab, i, b)
                if g > best:
                    best, best_b = g, b
        if best_b >= 0:
            lab[i] = best_b
            cnt[a] -= 1; cnt[best_b] += 1
            moved = True
    return moved


def _kl_pass(A, lab, a, b, tol) -> bool:
    """One Kernighan-Lin pass between strata a and b: swap the best unlocked pair in turn, allowing losses, and keep
    the prefix of swaps with the largest total gain when it is positive. True when it kept any."""
    P = list(np.flatnonzero(lab == a))
    R = list(np.flatnonzero(lab == b))
    inP = {int(v): True for v in P}
    D = {}
    for v in P + R:
        own = lab == lab[v]
        other = lab == (b if lab[v] == a else a)
        D[int(v)] = float(A[v, other].sum() - A[v, own].sum())
    freeP, freeR = set(int(v) for v in P), set(int(v) for v in R)
    swaps, total, best_total, best_len = [], 0.0, 0.0, 0
    while freeP and freeR:
        g_best, pr = -np.inf, None
        for p in freeP:
            for r in freeR:
                g = D[p] + D[r] - 2.0 * A[p, r]
                if g > g_best:
                    g_best, pr = g, (p, r)
        p, r = pr
        freeP.discard(p); freeR.discard(r)
        for x in freeP:
            D[x] += 2.0 * A[x, p] - 2.0 * A[x, r]
        for x in freeR:
            D[x] += 2.0 * A[x, r] - 2.0 * A[x, p]
        swaps.append(pr)
        total += g_best
        if total > best_total + tol:
            best_total, best_len = total, len(swaps)
    for p, r in swaps[:best_len]:
        lab[p], lab[r] = b, a
    return best_len > 0


def kl_partition(A, start, sizes: Sequence[int], *, lo: Optional[int] = None, hi: Optional[int] = None) -> np.ndarray:
    """Strata keeping the most affinity A, from the labels ``start`` (of the given sizes), by Kernighan-Lin passes
    over every pair of strata until none gains (Kernighan and Lin's bisection heuristic applied pairwise). A pass
    can take swaps that lose affinity on the way to a larger gain, so it moves a group split two and two across a
    pair of strata, which no single swap does.

    With ``lo`` and ``hi`` the sizes may change within [lo, hi]: passes of single moves (`move_gain`) alternate with
    the swap passes, so the result is a local optimum over moves within the bounds and over swaps. Without them, or
    with lo = hi = the sizes, every stratum keeps its size."""
    lab = np.asarray(start).copy()
    k = len(sizes)
    tol = 1e-12 * (1.0 + float(np.abs(A).sum()))
    if lo is not None or hi is not None:
        cnt = np.bincount(lab, minlength=k)
        lo = int(cnt.min()) if lo is None else int(lo)
        hi = int(cnt.max()) if hi is None else int(hi)
        if lo < 1 or lo > hi or cnt.min() < lo or cnt.max() > hi:
            raise ValueError(f"The size bounds [{lo}, {hi}] must be positive and hold the start's sizes {cnt.tolist()}.")
    while True:
        moved = False
        for a in range(k):
            for b in range(a + 1, k):
                moved |= _kl_pass(A, lab, a, b, tol)
        if lo is not None and lo < hi:
            moved |= _move_pass(A, lab, k, lo, hi, tol)
        if not moved:
            return lab


def lp_strata(pool, root, k: int, X, sizes: Sequence[int], *, seed: int = 0, lo: Optional[int] = None,
              hi: Optional[int] = None) -> np.ndarray:
    """Strata that keep the root LP's groups together, from the balanced k-means strata on X in the given sizes;
    with ``lo`` and ``hi`` the sizes may change within [lo, hi] (`kl_partition`)."""
    n = int(pool.unit_indices.size)
    sizes = [int(s) for s in sizes]
    if sum(sizes) != n or min(sizes) < 1:
        raise ValueError(f"The sizes {sizes} must be positive and cover the {n} units once.")
    x, rows = lp_weights(pool, root, k)
    A = affinity(pool, x, rows, n)
    start = np.asarray(strata.balanced_kmeans(X, sizes, seed=seed)[0])
    return kl_partition(A, start, sizes, lo=lo, hi=hi)
