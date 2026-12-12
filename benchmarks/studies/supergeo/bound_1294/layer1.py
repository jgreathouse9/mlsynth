"""Layer-cake bound: any design D has sum_G rc_G = integral over tau of #{G in D: rc_G > tau}, and at most nu(tau)
of a design's groups have rc <= tau, nu the largest number of disjoint groups among those with rc <= tau. So
cost(D) >= L + sum_{m=1..K} tau_m, tau_m the least tau with nu(tau) >= m (K groups in a design)."""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from arm import build
n = int(sys.argv[1]); d = build(n)
mem = d["members"]; cost = d["cost"]; rc = np.maximum(d["rc"], 0.0); L = float(d["L"]); z = float(d["z"]); gap = z - L
size = (mem >= 0).sum(1)
keep = np.flatnonzero(rc <= gap * (1 + 1e-9)); order = keep[np.argsort(rc[keep])]
K = n // 4
def nu(m):
    """max packing among the m cheapest (by rc) groups"""
    g = order[:m]; rows = mem[g].ravel(); cols = np.repeat(np.arange(m), 4); ok = rows >= 0
    A = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, m))
    r = milp(-np.ones(m), constraints=LinearConstraint(A, -np.inf, 1), integrality=np.ones(m), bounds=Bounds(0, 1))
    return int(round(-r.fun))
t = time.time(); taus = []; lo = 1
for mth in range(1, K + 1):
    # least prefix size with nu >= mth, by bisection (nu is monotone in the prefix)
    a, b = lo, order.size
    if nu(b) < mth: taus.append(np.inf); continue
    while a < b:
        c = (a + b) // 2
        if nu(c) >= mth: b = c
        else: a = c + 1
    lo = a; taus.append(rc[order[a - 1]])
    print(f"  m={mth}: prefix {a} groups, tau_m = {taus[-1]:.6f}", flush=True)
s = float(np.sum(taus))
print(f"n={n}: gap {gap:.6f}; layer-cake sum {s:.6f} = {100*s/gap:.1f}% of the gap  [{time.time()-t:.1f}s]")
