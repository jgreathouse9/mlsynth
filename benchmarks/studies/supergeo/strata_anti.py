"""Anticlustering strata: each stratum a miniature of the arm, the opposite of balanced k-means.

PANGEO's automatic strata come from balanced k-means on the rows the cost uses (`strata.balanced_kmeans`), which
minimises the within-stratum sum of squares W, so each stratum holds markets with similar paths. A cheap PANGEO group
pairs two halves whose mean paths cancel, and its markets are often far apart (PANGEO_ROADMAP.md, phase 4c, "The cause
is the cost"; phase 4b, "Strata on a planted design"). Anticlustering turns the k-means criterion around: it
maximises W over partitions into strata of the given sizes, so every stratum spreads over the arm the way the arm
does, and complementary markets can meet inside one (the anticlustering problem of Papenberg and Klau, Psychol.
Methods 26 (2021), cited in the roadmap at phase 4c).

The search is an exchange method: from a seeded random partition into the sizes, take each market in turn and make
the swap with a market of another stratum that raises W most, when one raises it; repeat until a full sweep makes no
swap, so the result is a local maximum over single swaps. `restarts` seeded starts, the largest W kept.
A swap of market i (stratum a) with market j (stratum b), d = x_j - x_i, changes W by
    -[(2 S_a.d + |d|^2) / n_a + (|d|^2 - 2 S_b.d) / n_b],
S the strata's row sums and n their sizes (W = sum_i |x_i|^2 - sum_c |S_c|^2 / n_c; the first term does not move).
The rows are centred on their mean first, which leaves W unchanged and keeps S small."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from mlsynth.utils.pangeo_helpers import strata


def swap_gain(X, S, cnt, lab, i, j) -> float:
    """The change in W from swapping markets i and j (in different strata), from the strata's row sums S."""
    a, b = int(lab[i]), int(lab[j])
    d = X[j] - X[i]
    dd = float(d @ d)
    return -((2.0 * float(S[a] @ d) + dd) / cnt[a] + (dd - 2.0 * float(S[b] @ d)) / cnt[b])


def _exchange(X, lab, k):
    S = np.stack([X[lab == c].sum(axis=0) for c in range(k)])
    cnt = np.bincount(lab, minlength=k).astype(float)
    n = X.shape[0]
    tol = 1e-12 * (1.0 + float((X * X).sum()))
    while True:
        moved = False
        for i in range(n):
            best, best_j = tol, -1
            for j in range(n):
                if lab[j] != lab[i]:
                    g = swap_gain(X, S, cnt, lab, i, j)
                    if g > best:
                        best, best_j = g, j
            if best_j >= 0:
                a, b = lab[i], lab[best_j]
                S[a] += X[best_j] - X[i]
                S[b] += X[i] - X[best_j]
                lab[i], lab[best_j] = b, a
                moved = True
        if not moved:
            return lab


def anticluster(X, sizes: Sequence[int], *, seed: int = 0, restarts: int = 5) -> Tuple[np.ndarray, float]:
    """Strata of the given sizes maximising the within-stratum sum of squares W of the rows X: (labels, W)."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    sizes = [int(s) for s in sizes]
    if sum(sizes) != n or min(sizes) < 1:
        raise ValueError(f"The sizes {sizes} must be positive and cover the {n} units once.")
    k = len(sizes)
    Xc = X - X.mean(axis=0)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(max(1, int(restarts))):
        lab = rng.permutation(np.repeat(np.arange(k), sizes))
        if k > 1:
            lab = _exchange(Xc, lab, k)
        W = strata.within(X, lab)
        if best is None or W > best[1]:
            best = (lab.copy(), W)
    return best
