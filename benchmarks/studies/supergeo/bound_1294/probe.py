"""Probing to a fixed point, then the LP tree on what is left.
For each group H still alive, the LP over the groups that can share a design with H (disjoint from it, alive, and not
already excluded with it) bounds every design holding H: V_H = c_H + LP. H is dead when V_H reaches the target z.
At that LP's duals, a group G with V_H + rc_G >= z cannot share a design below z with H: the pair is excluded, in
both directions. Sweeps repeat until nothing changes. The tree then keeps, at a node, only groups not excluded with
any group on its path.
python probe.py <n> [max_sweeps] [tree: 0|1]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
import xc2
n = int(sys.argv[1]); SWEEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20; TREE = int(sys.argv[3]) if len(sys.argv) > 3 else 1
CUT = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0       # cutoff as a share of the gap above L (1 = the optimum)
d = dict(np.load(f"arm_{n}_0_2.npz"))
mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
target = (L0 + CUT * gap) * (1 - 1e-9)
keep = np.flatnonzero(rc0 <= (target - L0)); M = keep.size
mk = mem[keep]; c = cost[keep]
rows = mk.ravel(); cols = np.repeat(np.arange(M), mk.shape[1]); ok = rows >= 0
A = sp.csc_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, M))
inc = np.zeros((M, n), bool); inc[cols[ok], rows[ok]] = True
compat = (inc.astype(np.float32) @ inc.T.astype(np.float32)) == 0          # disjoint
alive = np.ones(M, bool)
T0 = time.time(); nlp = 0
print(f"n={n}: cutoff L + {CUT:.2f} gap = {target:.6f}; {M} groups fit", flush=True)
def cond_lp(H):
    """LP over the groups allowed with H on the markets outside H. Returns (value incl. c_H, allowed ids, rc) or None."""
    global nlp
    allowed = np.flatnonzero(alive & compat[H]); unc = np.flatnonzero(~inc[H])
    if allowed.size == 0: return None
    Aeq = A[unc][:, allowed]
    if (np.asarray(Aeq.sum(1)).ravel() == 0).any(): return None
    res = linprog(c[allowed], A_eq=Aeq, b_eq=np.ones(unc.size), bounds=(0, None), method="highs"); nlp += 1
    if res.status != 0: return None
    rc = c[allowed] - Aeq.T @ res.eqlin.marginals
    return c[H] + res.fun, allowed, rc
for sw in range(SWEEPS):
    killed = 0; pairs = 0; a0 = int(alive.sum()); p0 = int(compat[alive][:, alive].sum()) // 2
    for H in np.flatnonzero(alive):
        if not alive[H]: continue
        r = cond_lp(H)
        if r is None or r[0] >= target:
            alive[H] = False; compat[H, :] = False; compat[:, H] = False; killed += 1; continue
        V, allowed, rc = r
        bad = allowed[V + np.maximum(rc, 0) >= target]
        if bad.size:
            compat[H, bad] = False; compat[bad, H] = False; pairs += bad.size
    p1 = int(compat[alive][:, alive].sum()) // 2
    print(f"sweep {sw}: alive {a0} -> {int(alive.sum())} ({killed} killed); allowed pairs {p0} -> {p1}; LPs {nlp}  [{time.time()-T0:.0f}s]", flush=True)
    if killed == 0 and pairs == 0: break
    if not alive.any(): break
if not alive.any():
    print("every group is dead: no design below the cutoff"); sys.exit()
# root LP over the survivors
al = np.flatnonzero(alive)
res = linprog(c[al], A_eq=A[:, al], b_eq=np.ones(n), bounds=(0, None), method="highs")
print(f"root LP over the survivors: {res.fun if res.status == 0 else np.inf:.6f} ({100*((res.fun if res.status==0 else np.inf)-L0)/gap:.1f}% of the gap)")
np.savez(os.environ.get("PROBE_OUT", f"probe_{n}.npz"), alive=alive, compat=compat, keep=keep)
if not TREE: sys.exit()
stats = dict(nodes=0, lps=0, maxdepth=0)
def node(openg, unc, base, depth):
    stats["nodes"] += 1; stats["maxdepth"] = max(stats["maxdepth"], depth)
    if openg.size == 0: return
    Aeq = A[unc][:, openg]
    if (np.asarray(Aeq.sum(1)).ravel() == 0).any(): return
    res = linprog(c[openg], A_eq=Aeq, b_eq=np.ones(unc.size), bounds=(0, None), method="highs"); stats["lps"] += 1
    if res.status != 0 or base + res.fun >= target: return
    rc = c[openg] - Aeq.T @ res.eqlin.marginals
    km = base + res.fun + np.maximum(rc, 0) < target
    openg = openg[km]; rc = rc[km]
    cnt = inc[openg][:, unc].sum(0)
    j = int(np.argmin(cnt))
    if cnt[j] == 0: return
    u = unc[j]; has = inc[openg, u]
    kids = openg[has][np.argsort(rc[has], kind="stable")]
    for g in kids:
        child_unc = unc[~inc[g, unc]]
        if child_unc.size == 0: continue
        node(openg[compat[g, openg]], child_unc, base + c[g], depth + 1)
sys.setrecursionlimit(10000); t = time.time()
node(al, np.arange(n), 0.0, 0)
print(f"tree on the survivors with the pair exclusions: nodes {stats['nodes']}, LPs {stats['lps']}, max depth {stats['maxdepth']}, {time.time()-t:.1f}s; total LPs incl. probing {nlp + stats['lps']}")
