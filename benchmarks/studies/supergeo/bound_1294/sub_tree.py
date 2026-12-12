"""Proof tree whose node bound is the subset lift (rows for the s open groups cheapest at the node LP, against every
open group), solved again at every node the plain LP does not prune.
python sub_tree.py <n> <probe 0|1> <s> [cut share] [solver]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp, highspy
from scipy.optimize import linprog
n = int(sys.argv[1]); PR = int(sys.argv[2]); S = int(sys.argv[3]); CUT = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; SOLVER = sys.argv[5] if len(sys.argv) > 5 else "ipm"
d = dict(np.load(f"arm_{n}_0_2.npz")); mem = d["members"]; cost = d["cost"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
q = np.load(f"rltd_{n}_{PR}.npz"); keep = q["keep"]; compat = q["compat"]
C = keep.size; mk = mem[keep]; c = cost[keep]; W4 = mk.shape[1]
inc = np.zeros((C, n), bool)
for j in range(W4):
    ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = True
A0 = sp.csc_matrix(inc.astype(float).T)
target = (L0 + CUT * gap) * (1 - 1e-9)
stats = dict(nodes=0, lps=0, lifts=0, maxdepth=0, lifttime=0.0, liftpruned=0); bydepth = {}
def lift(openg, unc, order):
    """subset lift over openg (sorted so that the first s are lifted) on markets unc: value, group reduced costs"""
    og = openg[order]; m = og.size; s = min(S, m); nu = unc.size; pos = np.full(n, -1); pos[unc] = np.arange(nu)
    I = inc[og][:, unc]; cp = compat[og][:, og]
    cs = cp[:, :s].copy(); cs[:s, :s] = np.triu(cp[:s, :s], 1).T
    PA, PB = np.nonzero(cs); P = PA.size; out = ~I; mo = mk[og]
    rr, uu = np.nonzero(out[:s]); ne = rr.size; rowE = np.full((s, nu), -1, np.int64); rowE[rr, uu] = np.arange(ne)
    r2, u2 = np.nonzero(out[s:]); nc = r2.size; rowC = np.full((m - s, nu), -1, np.int64); rowC[r2, u2] = np.arange(nc)
    ri, ci, vv = [], [], []; base = nu
    ri.append(base + np.arange(ne)); ci.append(rr); vv.append(-np.ones(ne))
    for j in range(W4):
        m_ = mo[PA, j]; ok = m_ >= 0
        ri.append(base + rowE[PB[ok], pos[m_[ok]]]); ci.append(m + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
    ins = PA < s
    for j in range(W4):
        m_ = mo[PB, j]; ok = (m_ >= 0) & ins
        ri.append(base + rowE[PA[ok], pos[m_[ok]]]); ci.append(m + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
    base2 = nu + ne
    ri.append(base2 + np.arange(nc)); ci.append(s + r2); vv.append(-np.ones(nc))
    for j in range(W4):
        m_ = mo[PB, j]; ok = (m_ >= 0) & ~ins
        ri.append(base2 + rowC[PA[ok] - s, pos[m_[ok]]]); ci.append(m + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
    g, u = np.nonzero(I); ri.append(u); ci.append(g); vv.append(np.ones(g.size))
    R = nu + ne + nc
    A = sp.csc_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(R, m + P))
    inf = highspy.kHighsInf
    lo = np.r_[np.ones(nu), np.zeros(ne), np.full(nc, -inf)]; up = np.r_[np.ones(nu), np.zeros(ne), np.zeros(nc)]
    cc = np.r_[c[og], np.zeros(P)]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("solver", SOLVER); h.setOptionValue("threads", 1)
    if SOLVER == "ipm": h.setOptionValue("run_crossover", "off")
    lp = highspy.HighsLp(); lp.num_col_ = m + P; lp.num_row_ = R; lp.col_cost_ = cc; lp.col_lower_ = np.zeros(m + P); lp.col_upper_ = np.full(m + P, inf)
    lp.row_lower_ = lo; lp.row_upper_ = up
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp); h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal: return None
    y = np.array(h.getSolution().row_dual); red = cc[:m] - (A[:, :m].T @ y)
    val = float(np.r_[np.ones(nu), np.zeros(ne + nc)] @ y)
    back = np.empty(m); back[order] = red
    return val, back
def node(openg, unc, base, depth):
    stats["nodes"] += 1; stats["maxdepth"] = max(stats["maxdepth"], depth); bydepth[depth] = bydepth.get(depth, 0) + 1
    if openg.size == 0: return
    Aeq = A0[unc][:, openg]
    if (np.asarray(Aeq.sum(1)).ravel() == 0).any(): return
    r = linprog(c[openg], A_eq=Aeq, b_eq=np.ones(unc.size), bounds=(0, None), method="highs"); stats["lps"] += 1
    if r.status != 0 or base + r.fun >= target: return
    rc = c[openg] - Aeq.T @ r.eqlin.marginals
    km = base + r.fun + np.maximum(rc, 0) < target
    openg = openg[km]; rc = rc[km]
    if S > 0 and openg.size > 1:
        t = time.time(); L = lift(openg, unc, np.argsort(rc, kind="stable")); stats["lifts"] += 1; stats["lifttime"] += time.time() - t
        if L is not None:
            if base + L[0] >= target: stats["liftpruned"] += 1; return
            km = base + L[0] + np.maximum(L[1], 0) < target
            openg = openg[km]; rc = L[1][km]
    cnt = inc[openg][:, unc].sum(0)
    j = int(np.argmin(cnt))
    if cnt[j] == 0: return
    u = unc[j]; has = inc[openg, u]
    kids = openg[has][np.argsort(rc[has], kind="stable")]
    for g in kids:
        child_unc = unc[~inc[g, unc]]
        if child_unc.size == 0: print("  design below target", base + c[g]); continue
        node(openg[compat[g, openg]], child_unc, base + c[g], depth + 1)
    if depth <= 1: print(f"  depth {depth} done: nodes {stats['nodes']}, lifts {stats['lifts']} ({stats['lifttime']:.0f}s), pruned by lift {stats['liftpruned']}", flush=True)
sys.setrecursionlimit(10000); t0 = time.time()
node(np.arange(C), np.arange(n), 0.0, 0)
print(f"n={n} s={S} cut {CUT}: nodes {stats['nodes']}, LPs {stats['lps']}, lifts {stats['lifts']}, pruned by lift {stats['liftpruned']}, max depth {stats['maxdepth']}, {time.time()-t0:.0f}s (lift {stats['lifttime']:.0f}s); by depth {dict(sorted(bydepth.items()))}")
