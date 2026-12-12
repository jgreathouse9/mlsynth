"""Branching rule against the growth of the proof tree: the library's rule (the market with the fewest groups, one
child a group) against Ryan and Foster's (two markets together or apart), both bounded by the node LP with
reduced-cost fixing, proving that no design costs less than the root bound plus a share of the gap.
python rf_tree.py <n> <share> [share ...]   (reads arm_<n>_0_2.npz from the working directory; see arm.py)"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
n = int(sys.argv[1]); d = dict(np.load(f"arm_{n}_0_2.npz", allow_pickle=True))
mem = d["members"]; cost = d["cost"]; L0 = float(d["L"]); z = float(d["z"]); rc0 = d["rc"]; gap = z - L0
sys.setrecursionlimit(100000)
def lp(c, I, openg, unc):
    A = sp.csr_matrix(I[openg][:, unc].T.astype(float))
    if (np.asarray(A.sum(1)).ravel() == 0).any(): return None
    r = linprog(c[openg], A_eq=A, b_eq=np.ones(unc.size), bounds=(0, None), method="highs")
    if r.status != 0: return None
    return r.fun, c[openg] - A.T @ r.eqlin.marginals, r.x
for share in map(float, sys.argv[2:]):
    target = (L0 + share * gap) * (1 - 1e-9)
    keep = np.flatnonzero(rc0 <= share * gap * (1 + 1e-9)); c = cost[keep]; mk = mem[keep]
    I = np.zeros((keep.size, n), bool)
    for j in range(mk.shape[1]):
        ok = mk[:, j] >= 0; I[np.flatnonzero(ok), mk[ok, j]] = True
    cnt = {"x": 0, "rf": 0}
    def xnode(openg, unc, base):                       # the library's rule
        cnt["x"] += 1
        r = lp(c, I, openg, unc)
        if r is None or base + r[0] >= target: return
        openg = openg[base + r[0] + np.maximum(r[1], 0) < target]
        k = I[openg][:, unc].sum(0); j = int(np.argmin(k))
        if k[j] == 0: return
        for g in openg[I[openg, unc[j]]]:
            cu = unc[~I[g, unc]]
            if cu.size: xnode(openg[~(I[openg] & I[g]).any(1)], cu, base + c[g])
    def rfnode(openg):                                 # together / apart on the pair nearest one half
        cnt["rf"] += 1
        r = lp(c, I, openg, np.arange(n))
        if r is None or r[0] >= target: return
        openg = openg[r[0] + np.maximum(r[1], 0) < target]
        x = r[2][r[0] + np.maximum(r[1], 0) < target]; s = x > 1e-9
        if np.all(np.abs(x[s] - 1) < 1e-7): return     # an integral LP below the target cannot occur at share <= 1
        Is = I[openg[s]].astype(float); P = Is.T @ (Is * x[s][:, None]); np.fill_diagonal(P, 0)
        i, j = np.unravel_index(np.argmin(np.abs(P - 0.5)), P.shape)
        both = I[openg, i] & I[openg, j]; one = I[openg, i] ^ I[openg, j]
        rfnode(openg[~one]); rfnode(openg[~both])
    t = time.time(); xnode(np.arange(keep.size), np.arange(n), 0.0); tx = time.time() - t
    t = time.time(); rfnode(np.arange(keep.size)); tr = time.time() - t
    print(f"n={n} share {share}: {keep.size} groups; library rule {cnt['x']} nodes ({tx:.1f}s); "
          f"Ryan-Foster {cnt['rf']} nodes ({tr:.1f}s)", flush=True)
