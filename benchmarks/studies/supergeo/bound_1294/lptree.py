"""A proof tree bounded by an LP at every node, with packing-number cuts. Baseline: no cuts. ROOT: cuts found at the
root kept as rows below it. LOCAL r: r rounds of prefix cuts separated at every node (and inherited by its subtree).
Proof from the optimum z: a node is closed when its LP reaches z (1 - 1e-9).
python lptree.py <n> <mode: none|root|local> [rounds] [per]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
from arm import build
import xc
n = int(sys.argv[1]); MODE = sys.argv[2]; ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1; PER = int(sys.argv[4]) if len(sys.argv) > 4 else 3
MINGAP = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0     # separate only when the node's gap to z exceeds this share of the root gap
d = build(n)
mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
keep = np.flatnonzero(rc0 <= gap * (1 + 1e-9)); M = keep.size
mk = mem[keep]; c = cost[keep]; masks = xc.group_masks(mk); sizes = (mk >= 0).sum(1)
rows = mk.ravel(); cols = np.repeat(np.arange(M), mk.shape[1]); ok = rows >= 0
A = sp.csc_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, M))
target = z * (1 - 1e-9); NL = 2 * 10**6
stats = dict(nodes=0, lps=0, oracle=0, oracle_t=0.0, lp_t=0.0, cuts=0, maxdepth=0, sep_nodes=0)
def reach(idx, tgt, nrem):
    t = time.time(); b, nodes, comp = xc.max_packing(masks[idx], sizes[idx], n, tgt, NL); stats["oracle"] += 1; stats["oracle_t"] += time.time() - t
    return (b >= tgt) if comp else True
def solve(openg, unc, cuts):
    """LP over the open groups, cover rows of the uncovered markets, cuts as (member set array over M, rhs)."""
    Aeq = A[unc][:, openg]
    if cuts:
        G = sp.csr_matrix(np.array([m[openg] for m, _ in cuts], float)); h = np.array([r for _, r in cuts], float)
    else: G = h = None
    t = time.time(); res = linprog(c[openg], A_ub=G, b_ub=h, A_eq=Aeq, b_eq=np.ones(len(unc)), bounds=(0, None), method="highs"); stats["lps"] += 1; stats["lp_t"] += time.time() - t
    if res.status != 0: return None
    pi = res.eqlin.marginals; mu = res.ineqlin.marginals if cuts else np.zeros(0)
    rc = c[openg] - Aeq.T @ pi - (G.T @ mu if cuts else 0.0)
    return res.fun, res.x, rc
def separate(openg, x, rc, Krem):
    order = np.argsort(rc, kind="stable"); xs = x[order]
    out = []
    for tgt in range(Krem, max(Krem - PER, 0), -1):
        og = openg[order]
        if not reach(og, tgt, 0): p = og.size
        else:
            a, b = 0, og.size
            while b - a > 1:
                mid = (a + b) // 2
                if reach(og[:mid], tgt, 0): b = mid
                else: a = mid
            p = a
        if p == 0: continue
        if xs[:p].sum() > tgt - 1 + 1e-6:
            m = np.zeros(M, bool); m[og[:p]] = True; out.append((m, tgt - 1))
    return out
def node(openg, unc, base, cuts, depth, Krem):
    stats["nodes"] += 1; stats["maxdepth"] = max(stats["maxdepth"], depth)
    if openg.size == 0: return
    r = solve(openg, unc, cuts)
    if r is None: return
    val, x, rc = r
    if base + val >= target: return
    do_sep = MODE == "local" or (MODE == "root" and depth == 0)
    if do_sep and (target - base - val) > MINGAP * gap:
        stats["sep_nodes"] += 1
        for _ in range(ROUNDS):
            new = separate(openg, x, rc, Krem)
            if not new: break
            cuts = cuts + new; stats["cuts"] += len(new)
            r = solve(openg, unc, cuts)
            if r is None: return
            val, x, rc = r
            if base + val >= target: return
    if depth == 0: print(f"root: LP with cuts {base + val:.6f} ({100*(val - L0)/gap:.1f}% of the gap), {len(cuts)} cuts", flush=True)
    # reduced-cost fixing
    keepm = base + val + np.maximum(rc, 0) < target
    openg = openg[keepm]
    # branch: uncovered market with fewest open groups
    cnt = np.asarray(A[unc][:, openg].sum(1)).ravel()
    j = int(np.argmin(cnt))
    if cnt[j] == 0: return
    u = unc[j]
    has = np.asarray(A[u, openg].todense()).ravel() > 0
    kids = openg[has]; kids = kids[np.argsort(rc[keepm][has], kind="stable")]
    for g in kids:
        gm = masks[g]
        child_open = openg[(masks[openg] & gm) == 0]
        child_unc = np.array([v for v in unc if not (int(gm) >> int(v)) & 1], dtype=np.int64)
        if child_unc.size == 0: continue                      # a design; it costs at least z
        ccuts = [(m, rr - (1 if m[g] else 0)) for m, rr in cuts]
        node(child_open, child_unc, base + c[g], ccuts, depth + 1, Krem - 1)
sys.setrecursionlimit(10000)
T0 = time.time()
node(np.arange(M), np.arange(n), 0.0, [], 0, n // 4)
print(f"n={n} mode={MODE} rounds={ROUNDS} per={PER} mingap={MINGAP}: nodes {stats['nodes']}, LPs {stats['lps']}, cuts {stats['cuts']}, nodes separated {stats['sep_nodes']}, oracle calls {stats['oracle']} ({stats['oracle_t']:.1f}s), LP time {stats['lp_t']:.1f}s, max depth {stats['maxdepth']}, total {time.time()-T0:.1f}s")
