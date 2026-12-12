"""Proof tree with the pair-product relaxation solved again at every node (the ceiling for any node bound that
approximates it). python rlt_tree.py <n> <probe 0|1> [cut share] [solver]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp, highspy
n = int(sys.argv[1]); PR = int(sys.argv[2]); CUT = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; SOLVER = sys.argv[4] if len(sys.argv) > 4 else "ipm"
d = dict(np.load(f"arm_{n}_0_2.npz")); mem = d["members"]; cost = d["cost"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
q = np.load(f"rltd_{n}_{PR}.npz"); keep = q["keep"]; compat = q["compat"]
C = keep.size; mk = mem[keep]; c = cost[keep]; W4 = mk.shape[1]
inc = np.zeros((C, n), bool)
for j in range(W4):
    ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = True
target = (L0 + CUT * gap) * (1 - 1e-9)
stats = dict(nodes=0, lps=0, maxdepth=0, lptime=0.0); bydepth = {}
def rlt(openg, unc):
    """value and group reduced costs of the pair relaxation over the open groups on the uncovered markets"""
    m = openg.size; nu = unc.size; pos = np.full(n, -1); pos[unc] = np.arange(nu)
    I = inc[openg][:, unc]; cs = compat[openg][:, openg]
    PA, PB = np.nonzero(np.triu(cs, 1)); P = PA.size
    out = ~I; rr, uu = np.nonzero(out); ne = rr.size; rowid = np.full((m, nu), -1, np.int64); rowid[rr, uu] = nu + np.arange(ne)
    ri, ci, vv = [], [], []
    g, u = np.nonzero(I); ri.append(u); ci.append(g); vv.append(np.ones(g.size))
    ri.append(rowid[rr, uu]); ci.append(rr); vv.append(-np.ones(ne))
    mo = mk[openg]
    for (X, Y) in ((PA, PB), (PB, PA)):
        for j in range(W4):
            m_ = mo[X, j]; ok = m_ >= 0
            ri.append(rowid[Y[ok], pos[m_[ok]]]); ci.append(m + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
    R = nu + ne
    A = sp.csc_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(R, m + P))
    b = np.r_[np.ones(nu), np.zeros(ne)]; cc = np.r_[c[openg], np.zeros(P)]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("solver", SOLVER); h.setOptionValue("threads", 1)
    if SOLVER == "ipm": h.setOptionValue("run_crossover", "off")
    lp = highspy.HighsLp(); lp.num_col_ = m + P; lp.num_row_ = R; lp.col_cost_ = cc; lp.col_lower_ = np.zeros(m + P); lp.col_upper_ = np.full(m + P, highspy.kHighsInf)
    lp.row_lower_ = b; lp.row_upper_ = b
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp); h.run(); st = h.getModelStatus()
    if st != highspy.HighsModelStatus.kOptimal: return None
    y = np.array(h.getSolution().row_dual); red = cc[:m] - (A[:, :m].T @ y)
    return b @ y, red
def node(openg, unc, base, depth):
    stats["nodes"] += 1; stats["maxdepth"] = max(stats["maxdepth"], depth); bydepth[depth] = bydepth.get(depth, 0) + 1
    if openg.size == 0: return
    if (inc[openg][:, unc].sum(0) == 0).any(): return
    t = time.time(); r = rlt(openg, unc); stats["lps"] += 1; stats["lptime"] += time.time() - t
    if r is None or base + r[0] >= target: return
    v, rc = r
    km = base + v + np.maximum(rc, 0) < target
    openg = openg[km]; rc = rc[km]
    cnt = inc[openg][:, unc].sum(0)
    j = int(np.argmin(cnt))
    if cnt[j] == 0: return
    u = unc[j]; has = inc[openg, u]
    kids = openg[has][np.argsort(rc[has], kind="stable")]
    for g in kids:
        child_unc = unc[~inc[g, unc]]
        if child_unc.size == 0: print("  design below target", base + c[g]); continue
        node(openg[compat[g, openg]], child_unc, base + c[g], depth + 1)
    if depth <= 1: print(f"  depth {depth} node done: nodes so far {stats['nodes']}, LP time {stats['lptime']:.0f}s", flush=True)
sys.setrecursionlimit(10000); t0 = time.time()
node(np.arange(C), np.arange(n), 0.0, 0)
print(f"n={n} cut {CUT}: nodes {stats['nodes']}, LPs {stats['lps']}, max depth {stats['maxdepth']}, {time.time()-t0:.0f}s; by depth {dict(sorted(bydepth.items()))}")
