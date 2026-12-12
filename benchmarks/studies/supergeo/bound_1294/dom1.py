"""Pair dominance: two disjoint groups G, H of an optimal design satisfy c_G + c_H = best re-partition of their union
into two groups. Count the in-gap disjoint pairs that fail this strictly (so no optimal design holds both)."""
import os, sys, itertools, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np
from numba import njit
from arm import build
n = int(sys.argv[1]); d = build(n)
mem = d["members"]; cost = d["cost"]; rc = d["rc"]; L = float(d["L"]); z = float(d["z"]); gap = z - L
size = (mem >= 0).sum(1)
# dense cost table for quads
C4 = np.full((n, n, n, n), np.inf)
q = mem[size == 4]; cq = cost[size == 4]
for p in itertools.permutations(range(4)):
    C4[q[:, p[0]], q[:, p[1]], q[:, p[2]], q[:, p[3]]] = cq
keep = np.flatnonzero((rc <= gap * (1 + 1e-9)) & (size == 4))
print(f"n={n} L={L:.6f} z={z:.6f} gap={gap:.6f}; in-gap groups {int((rc <= gap*(1+1e-9)).sum())}, quads {keep.size}")
K = mem[keep]; rk = rc[keep]; ck = cost[keep]
# the 35 splits of 8 positions into 4+4 (position 0 on the left)
SPL = np.array([[0] + list(c) + [i for i in range(1, 8) if i not in c] for c in itertools.combinations(range(1, 8), 3)], np.int64)
@njit(cache=True)
def scan(K, ck, rk, C4, SPL, gap):
    m = K.shape[0]; tot = 0; fit = 0; dom_all = 0; dom_fit = 0
    u = np.empty(8, np.int64)
    for a in range(m):
        for b in range(a + 1, m):
            dis = True
            for i in range(4):
                for j in range(4):
                    if K[a, i] == K[b, j]: dis = False
            if not dis: continue
            tot += 1
            f = rk[a] + rk[b] <= gap
            if f: fit += 1
            u[:4] = K[a]; u[4:] = K[b]
            best = np.inf
            for s in range(SPL.shape[0]):
                v = C4[u[SPL[s, 0]], u[SPL[s, 1]], u[SPL[s, 2]], u[SPL[s, 3]]] + C4[u[SPL[s, 4]], u[SPL[s, 5]], u[SPL[s, 6]], u[SPL[s, 7]]]
                if v < best: best = v
            cur = ck[a] + ck[b]
            if best < cur * (1 - 1e-12):
                dom_all += 1
                if f: dom_fit += 1
    return tot, fit, dom_all, dom_fit
t = time.time(); r = scan(K, ck, rk, C4, SPL, gap); print("disjoint pairs %d, fitting the gap %d, dominated %d (%.1f%%), dominated among fitting %d (%.1f%%)  [%.1fs]" % (r[0], r[1], r[2], 100*r[2]/r[0], r[3], 100*r[3]/max(r[1],1), time.time()-t))
