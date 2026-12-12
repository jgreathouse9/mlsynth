"""Proof tree bounded by an LP at every node, with the pair relaxation's duals carried exactly.
Identity, for any arrays U[H, i] (i outside H):  cost(D) = sum_H c'_H + sum_{pairs G,H in D} rho_GH,
  c'_H = c_H + sum_i U[H, i],   rho_GH = -(U_H(G) + U_G(H)).
A node with chosen groups F prices each open group G at  chat_G = c'_G + sum_{H in F} rho_GH  (exact for the pairs it
forms with F), and drops only the pair terms among groups still to be chosen, which is valid when those rho >= 0.
python lift_tree.py <n> <probe 0|1> <mode: plain|lift> [cut share]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
n = int(sys.argv[1]); PR = int(sys.argv[2]); MODE = sys.argv[3]; CUT = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
d = dict(np.load(f"arm_{n}_0_2.npz")); mem = d["members"]; cost = d["cost"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
q = np.load(f"rltd_{n}_{PR}.npz"); keep = q["keep"]; compat = q["compat"]; U = q["U"]
C = keep.size; mk = mem[keep]; c = cost[keep]
inc = np.zeros((C, n), bool)
for j in range(mk.shape[1]):
    ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = True
incf = inc.astype(float)
if MODE == "plain": U = np.zeros_like(U)
BOTH = MODE == "both"
UG = U @ incf.T                      # UG[H, G] = U_H(G)
rho = -(UG + UG.T)
m = rho[compat].min() if compat.any() else 0.0
if m < 0:                            # repair: lower every entry so every allowed pair's rho is >= 0
    sz = inc.sum(1).min(); U = np.where(~inc, U + m / (2 * sz) * (1 + 1e-9), 0.0); UG = U @ incf.T; rho = -(UG + UG.T)
    print(f"repair: min rho was {m:.2e}, now {rho[compat].min():.2e}")
cp = c + U.sum(1)
A = sp.csc_matrix(incf.T)
target = (L0 + CUT * gap) * (1 - 1e-9)
res = linprog(cp, A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs")
print(f"n={n} mode={MODE}: {C} groups; root bound {res.fun:.6f} = {100*(res.fun-L0)/gap:.1f}% of the gap; target {target:.6f}", flush=True)
stats = dict(nodes=0, lps=0, maxdepth=0, leaves=0); bydepth = {}
def node(openg, unc, base, chat, depth, pbase=0.0):
    stats["nodes"] += 1; stats["maxdepth"] = max(stats["maxdepth"], depth); bydepth[depth] = bydepth.get(depth, 0) + 1
    if openg.size == 0: return
    Aeq = A[unc][:, openg]
    if (np.asarray(Aeq.sum(1)).ravel() == 0).any(): return
    r = linprog(chat[openg], A_eq=Aeq, b_eq=np.ones(unc.size), bounds=(0, None), method="highs"); stats["lps"] += 1
    if r.status != 0 or base + r.fun >= target: return
    rc = chat[openg] - Aeq.T @ r.eqlin.marginals
    km = base + r.fun + np.maximum(rc, 0) < target
    if BOTH:
        r2 = linprog(c[openg], A_eq=Aeq, b_eq=np.ones(unc.size), bounds=(0, None), method="highs"); stats["lps"] += 1
        if r2.status != 0 or pbase + r2.fun >= target: return
        rc2 = c[openg] - Aeq.T @ r2.eqlin.marginals
        km &= pbase + r2.fun + np.maximum(rc2, 0) < target
        if pbase + r2.fun > base + r.fun: rc = rc2
    openg = openg[km]; rc = rc[km]
    cnt = inc[openg][:, unc].sum(0)
    j = int(np.argmin(cnt))
    if cnt[j] == 0: return
    u = unc[j]; has = inc[openg, u]
    kids = openg[has][np.argsort(rc[has], kind="stable")]
    for g in kids:
        child_unc = unc[~inc[g, unc]]
        if child_unc.size == 0:
            stats["leaves"] += 1; print("  design found below the target:", base + chat[g]); continue
        node(openg[compat[g, openg]], child_unc, base + chat[g], chat + rho[g], depth + 1, pbase + c[g])
sys.setrecursionlimit(10000); t = time.time()
node(np.arange(C), np.arange(n), 0.0, cp.copy(), 0)
print(f"nodes {stats['nodes']}, LPs {stats['lps']}, max depth {stats['maxdepth']}, designs below target {stats['leaves']}, {time.time()-t:.1f}s; by depth {dict(sorted(bydepth.items()))}")
