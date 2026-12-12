"""Dominated share of disjoint in-gap pairs by the pair's reduced-cost sum (as a share of the gap)."""
import os, sys, itertools, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np
from numba import njit
from arm import build
n = int(sys.argv[1]); d = build(n)
mem = d["members"]; cost = d["cost"]; rc = d["rc"]; L = float(d["L"]); z = float(d["z"]); gap = z - L
size = (mem >= 0).sum(1)
C4 = np.full((n, n, n, n), np.inf)
q = mem[size == 4]; cq = cost[size == 4]
for p in itertools.permutations(range(4)):
    C4[q[:, p[0]], q[:, p[1]], q[:, p[2]], q[:, p[3]]] = cq
keep = np.flatnonzero((rc <= gap * (1 + 1e-9)) & (size == 4))
K = mem[keep]; rk = rc[keep]; ck = cost[keep]
SPL = np.array([[0] + list(c) + [i for i in range(1, 8) if i not in c] for c in itertools.combinations(range(1, 8), 3)], np.int64)
@njit(cache=True)
def scan(K, ck, rk, C4, SPL, gap, nb):
    m = K.shape[0]; tot = np.zeros(nb, np.int64); dom = np.zeros(nb, np.int64)
    u = np.empty(8, np.int64)
    for a in range(m):
        for b in range(a + 1, m):
            s = rk[a] + rk[b]
            if s > gap: continue
            dis = True
            for i in range(4):
                for j in range(4):
                    if K[a, i] == K[b, j]: dis = False
            if not dis: continue
            bin_ = min(nb - 1, int(nb * max(s, 0.0) / gap))
            tot[bin_] += 1
            u[:4] = K[a]; u[4:] = K[b]
            best = np.inf
            for t in range(SPL.shape[0]):
                v = C4[u[SPL[t, 0]], u[SPL[t, 1]], u[SPL[t, 2]], u[SPL[t, 3]]] + C4[u[SPL[t, 4]], u[SPL[t, 5]], u[SPL[t, 6]], u[SPL[t, 7]]]
                if v < best: best = v
            if best < (ck[a] + ck[b]) * (1 - 1e-12): dom[bin_] += 1
    return tot, dom
tot, dom = scan(K, ck, rk, C4, SPL, gap, 10)
print(f"n={n}: pairs fitting the gap by rc-sum decile of the gap; dominated share")
for i in range(10):
    print(f"  {i/10:.1f}-{(i+1)/10:.1f}: {tot[i]:8d} pairs, {dom[i]:7d} dominated ({100*dom[i]/max(tot[i],1):5.1f}%)")
