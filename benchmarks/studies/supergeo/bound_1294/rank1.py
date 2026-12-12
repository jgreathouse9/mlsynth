"""Rank cuts on low-reduced-cost pools. For a set S of groups, every design holds at most nu(S) groups of S (nu the
largest number of disjoint groups in S), so x(S) <= nu(S). S is a prefix of the groups in reduced-cost order at the
current LP duals; nu by an exact packing MIP. Loop: LP with the cuts, new duals, new prefixes."""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from arm import build
n = int(sys.argv[1]); ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
d = build(n)
mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0; k = int(d["k"])
keep = np.flatnonzero(rc0 <= gap * (1 + 1e-9)); M = keep.size
mk = mem[keep]; c = cost[keep]
rows = mk.ravel(); cols = np.repeat(np.arange(M), mk.shape[1]); ok = rows >= 0
A = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, M))
K = n // 4
def nu(idx, lim=60):
    r = milp(-np.ones(idx.size), constraints=LinearConstraint(A[:, idx], -np.inf, 1), integrality=np.ones(idx.size),
             bounds=Bounds(0, 1), options={"time_limit": lim})
    return int(np.floor(-r.mip_dual_bound + 1e-6)) if hasattr(r, "mip_dual_bound") and r.mip_dual_bound is not None else int(round(-r.fun))
cuts = []   # (mask over the M groups, rhs): x(S) <= rhs
T0 = time.time()
for rnd in range(ROUNDS):
    if cuts:
        G = sp.csr_matrix(np.array([m for m, _ in cuts], float)); h = np.array([r for _, r in cuts], float)
    else:
        G = None; h = None
    res = linprog(c, A_ub=G, b_ub=h, A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs")
    x = res.x; pi = res.eqlin.marginals; mu = res.ineqlin.marginals if cuts else np.zeros(0)
    rc = c - A.T @ pi - (G.T @ mu if cuts else 0.0)
    print(f"round {rnd}: LP {res.fun:.6f}  closes {100*(res.fun-L0)/gap:5.1f}% of the gap; cuts {len(cuts)} (active {int((mu < -1e-9).sum())}); frac groups {int((x>1e-7).sum())}  [{time.time()-T0:.0f}s]", flush=True)
    order = np.argsort(rc, kind="stable")
    xs = np.cumsum(x[order])
    # candidate prefixes: for m = K-1, K-2, ...: the largest prefix whose packing number is at most m, when the LP point holds more than m there
    added = 0; lo = 1
    for m in range(1, K + 1):
        a, b = lo, M
        if nu(order[:b]) < m: break
        while a < b:
            mid = (a + b) // 2
            if nu(order[:mid]) >= m: b = mid
            else: a = mid + 1
        lo = a                      # the least prefix with nu >= m; prefix a-1 has nu <= m-1
        if a - 1 >= 1 and xs[a - 2] > (m - 1) + 1e-6:
            mask = np.zeros(M, bool); mask[order[:a - 1]] = True
            cuts.append((mask, m - 1)); added += 1
            print(f"    cut: {a-1:5d} cheapest groups hold at most {m-1} of a design; the LP point has {xs[a-2]:.3f} there", flush=True)
    if added == 0:
        print("no violated prefix cut"); break
