"""Solve the pair-product relaxation and save its duals: U[H, i] for market i outside H (0 inside), and pi.
python rlt_duals.py <n> <solver> <time_limit>      env USE_PROBE=1 for the probing survivors"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp, highspy
n = int(sys.argv[1]); SOLVER = sys.argv[2]; TL = float(sys.argv[3])
d = dict(np.load(f"arm_{n}_0_2.npz")); mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
PR = os.environ.get("USE_PROBE") == "1"
if PR:
    p = np.load(f"probe_{n}.npz"); al = np.flatnonzero(p["alive"]); keep = p["keep"][al]; compat = p["compat"][al][:, al]
else:
    keep = np.flatnonzero(rc0 <= gap * (1 - 1e-9)); r = rc0[keep]
    mk = mem[keep]; inc = np.zeros((keep.size, n), np.float32)
    for j in range(mk.shape[1]):
        ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = 1
    compat = ((inc @ inc.T) == 0) & (np.maximum(r, 0)[:, None] + np.maximum(r, 0)[None, :] <= gap * (1 - 1e-9))
C = keep.size; mk = mem[keep]; c = cost[keep]
inc = np.zeros((C, n), bool)
for j in range(mk.shape[1]):
    ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = True
PA, PB = np.nonzero(np.triu(compat, 1)); P = PA.size
out = ~inc; cnt = out.sum(1); start = n + np.r_[0, np.cumsum(cnt)[:-1]]
rowid = np.full((C, n), -1, np.int64); rr, uu = np.nonzero(out); rowid[rr, uu] = start[rr] + (np.cumsum(out, 1)[rr, uu] - 1)
R = n + int(cnt.sum())
ri, ci, vv = [], [], []
g, u = np.nonzero(inc); ri.append(u); ci.append(g); vv.append(np.ones(g.size))
ri.append(rowid[rr, uu]); ci.append(rr); vv.append(-np.ones(rr.size))
for (X, Y) in ((PA, PB), (PB, PA)):
    for j in range(mk.shape[1]):
        m_ = mk[X, j]; ok = m_ >= 0
        ri.append(rowid[Y[ok], m_[ok]]); ci.append(C + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
A = sp.csc_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(R, C + P))
b = np.r_[np.ones(n), np.zeros(R - n)]; cc = np.r_[c, np.zeros(P)]
print(f"n={n}: {C} groups, {P} pairs, {R} rows", flush=True)
h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("solver", SOLVER); h.setOptionValue("threads", 1); h.setOptionValue("time_limit", TL)
if SOLVER == "ipm": h.setOptionValue("run_crossover", "off")
lp = highspy.HighsLp(); lp.num_col_ = C + P; lp.num_row_ = R; lp.col_cost_ = cc; lp.col_lower_ = np.zeros(C + P); lp.col_upper_ = np.full(C + P, highspy.kHighsInf)
lp.row_lower_ = b; lp.row_upper_ = b
lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
h.passModel(lp); t = time.time(); h.run(); v = h.getInfo().objective_function_value
y = np.array(h.getSolution().row_dual)
red = cc - A.T @ y
print(f"objective {v:.6f} = {100*(v-L0)/gap:.1f}% of the gap; {time.time()-t:.0f}s; b'y {b @ y:.6f}; min reduced cost groups {red[:C].min():.2e}, pairs {red[C:].min() if P else 0:.2e}", flush=True)
U = np.zeros((C, n)); U[rr, uu] = y[rowid[rr, uu]]
np.savez(f"rltd_{n}_{int(PR)}.npz", U=U, pi=y[:n], keep=keep, compat=compat, obj=v)
