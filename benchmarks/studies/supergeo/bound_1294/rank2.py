"""Design-free pool cuts with a wider separation. A cut is x(S) <= r for a pool S whose largest packing is r (found
by xc.max_packing). Candidates each round, at the LP's duals: (a) prefixes of the reduced-cost order for every
target; (b) the same with one support group (or a pair) left out of the pool first."""
import os, sys, time, itertools
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
from arm import build
import xc
n = int(sys.argv[1]); ROUNDS = int(sys.argv[2]); PER = int(sys.argv[3]); MODE = sys.argv[4] if len(sys.argv) > 4 else "ab"
d = build(n)
mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
keep = np.flatnonzero(rc0 <= gap * (1 + 1e-9)); M = keep.size
mk = mem[keep]; c = cost[keep]; masks = xc.group_masks(mk); sizes = (mk >= 0).sum(1)
rows = mk.ravel(); cols = np.repeat(np.arange(M), mk.shape[1]); ok = rows >= 0
A = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, M))
K = n // 4; NL = 5 * 10**7
calls = [0, 0.0]
def reach(idx, target):
    t = time.time(); b, nodes, comp = xc.max_packing(masks[idx], sizes[idx], n, target, NL); calls[0] += 1; calls[1] += time.time() - t
    return (b >= target) if comp else True      # an unfinished search is read as "reachable" (no cut)
def longest_free(order, target):
    """Largest prefix length p of ``order`` whose pool has no packing of ``target`` groups (0 if none)."""
    if not reach(order, target): return order.size
    a, b = 0, order.size                       # prefix a: free; prefix b: reachable
    while b - a > 1:
        mid = (a + b) // 2
        if reach(order[:mid], target): b = mid
        else: a = mid
    return a
cuts = []; seen = set(); T0 = time.time()
for rnd in range(ROUNDS):
    if cuts:
        G = sp.csr_matrix(np.array([m for m, _ in cuts], float)); h = np.array([r for _, r in cuts], float)
    else: G = h = None
    res = linprog(c, A_ub=G, b_ub=h, A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs")
    x = res.x; pi = res.eqlin.marginals; mu = res.ineqlin.marginals if cuts else np.zeros(0)
    rc = c - A.T @ pi - (G.T @ mu if cuts else 0.0)
    print(f"round {rnd}: LP {res.fun:.6f}  closes {100*(res.fun-L0)/gap:5.1f}% of the gap; cuts {len(cuts)} (active {int((mu < -1e-9).sum())}); support {int((x>1e-7).sum())}; oracle {calls[0]} calls {calls[1]:.1f}s  [{time.time()-T0:.0f}s]", flush=True)
    order = np.argsort(rc, kind="stable"); sup = np.flatnonzero(x > 1e-7)
    cand = []
    def consider(order_, target, dropped_w):
        p = longest_free(order_, target)
        if p == 0: return
        S = order_[:p]; viol = x[S].sum() - (target - 1)
        if viol > 1e-4:
            key = (tuple(np.sort(S)), target - 1)
            if key not in seen:
                tau = rc[order_[p]] if p < order_.size else np.inf
                cand.append((viol * max(tau, 1e-9), viol, tau, S, target - 1, key))
    if "a" in MODE:
        for tgt in range(K, max(K - 4, 0), -1): consider(order, tgt, 0.0)
    if "b" in MODE:
        light = sup[np.argsort(x[sup])]
        for g in light:
            if x[g] >= 1 - 1e-4: break
            consider(order[order != g], K, x[g])
        if "2" in MODE:
            for g1, g2 in itertools.combinations(light[:12], 2):
                if x[g1] + x[g2] >= 1 - 1e-4: continue
                o = order[(order != g1) & (order != g2)]; consider(o, K, x[g1] + x[g2])
    if not cand: print("no violated cut found"); break
    cand.sort(key=lambda t: -t[0])
    for sc, viol, tau, S, r, key in cand[:PER]:
        mask = np.zeros(M, bool); mask[S] = True; cuts.append((mask, r)); seen.add(key)
