"""Root cut loop for any arm size (multi-word masks): packing-number cuts on prefixes of the reduced-cost order,
with and without one light support group left out. LP by HiGHS over the groups within the gap to the best design."""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
import xc2
n = int(sys.argv[1]); ROUNDS = int(sys.argv[2]); PER = int(sys.argv[3]); MODE = sys.argv[4]; NL = int(float(sys.argv[5])) if len(sys.argv) > 5 else 2 * 10**6
TGTS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
d = dict(np.load(f"arm_{n}_0_2.npz"))
mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
keep = np.flatnonzero(rc0 <= gap * (1 + 1e-9)); M = keep.size
mk = mem[keep]; c = cost[keep]; masks = xc2.group_masks(mk, n); sizes = (mk >= 0).sum(1)
rows = mk.ravel(); cols = np.repeat(np.arange(M), mk.shape[1]); ok = rows >= 0
A = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, M))
K = -(-n // 4)
calls = [0, 0.0, 0]
def reach(idx, target):
    t = time.time(); b, nodes, comp = xc2.max_packing(masks[idx], sizes[idx], n, target, NL); calls[0] += 1; calls[1] += time.time() - t
    if not comp: calls[2] += 1
    return (b >= target) if comp else True
def longest_free(order, target, hi):
    """Largest prefix p <= hi with no packing of ``target`` groups (bisection; packing numbers grow with the prefix)."""
    a, b = 0, hi
    if not reach(order[:hi], target): return hi
    while b - a > 1:
        mid = (a + b) // 2
        if reach(order[:mid], target): b = mid
        else: a = mid
    return a
cuts = []; seen = set(); T0 = time.time()
print(f"n={n}: {M} groups within the gap; L {L0:.6f}, best design {z:.6f}, gap {gap:.6f}; K = {K}", flush=True)
for rnd in range(ROUNDS + 1):
    if cuts:
        r_, c_ = [], []
        for i, (S, _) in enumerate(cuts): r_.append(np.full(S.size, i)); c_.append(S)
        G = sp.csr_matrix((np.ones(sum(s.size for s in c_)), (np.concatenate(r_), np.concatenate(c_))), shape=(len(cuts), M)); h = np.array([r for _, r in cuts], float)
    else: G = h = None
    t = time.time(); res = linprog(c, A_ub=G, b_ub=h, A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs"); tlp = time.time() - t
    x = res.x; pi = res.eqlin.marginals; mu = res.ineqlin.marginals if cuts else np.zeros(0)
    rc = c - A.T @ pi - (G.T @ mu if cuts else 0.0)
    print(f"round {rnd}: LP {res.fun:.6f}  closes {100*(res.fun-L0)/gap:5.1f}% of the gap; cuts {len(cuts)} (active {int((mu < -1e-9).sum())}); support {int((x>1e-7).sum())}; oracle {calls[0]} calls ({calls[2]} unfinished) {calls[1]:.1f}s; LP {tlp:.1f}s  [{time.time()-T0:.0f}s]", flush=True)
    if rnd == ROUNDS: break
    order = np.argsort(rc, kind="stable"); sup = np.flatnonzero(x > 1e-7)
    HI = min(M, int(sys.argv[7]) if len(sys.argv) > 7 else 4000)
    cand = []
    def consider(order_, target):
        p = longest_free(order_, target, min(HI, order_.size))
        if p == 0: return
        S = order_[:p]; viol = x[S].sum() - (target - 1)
        if viol > 1e-4:
            key = (tuple(np.sort(S)), target - 1)
            if key not in seen:
                tau = rc[order_[p]] if p < order_.size else rc[order_[-1]]
                cand.append((viol * max(tau, 1e-9), viol, tau, S, target - 1, key))
    if "a" in MODE:
        for tgt in range(K, max(K - TGTS, 0), -1): consider(order, tgt)
    if "b" in MODE:
        light = sup[np.argsort(x[sup])]
        for g in light[:int(sys.argv[8]) if len(sys.argv) > 8 else 1000]:
            if x[g] >= 1 - 1e-4: break
            consider(order[order != g], K)
    if not cand: print("no violated cut found"); break
    cand.sort(key=lambda t: -t[0])
    for sc, viol, tau, S, r, key in cand[:PER]:
        cuts.append((np.sort(S), r)); seen.add(key)
        print(f"    cut: pool of {S.size} groups (rc below {tau:.4f}) holds at most {r} of a design's {K}; LP point has {viol + r:.3f}", flush=True)
