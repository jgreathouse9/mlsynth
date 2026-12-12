"""The pair-product (first-level RLT) relaxation over the groups and pairs that survive probing."""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp, highspy
n = int(sys.argv[1]); SOLVER = sys.argv[2] if len(sys.argv) > 2 else "ipm"
d = dict(np.load(f"arm_{n}_0_2.npz")); p = np.load(f"probe_{n}.npz")
mem = d["members"]; cost = d["cost"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
al = np.flatnonzero(p["alive"]); keep = p["keep"][al]; compat = p["compat"][al][:, al]
C = al.size; mk = mem[keep]; c = cost[keep]
inc = np.zeros((C, n), bool)
for j in range(mk.shape[1]):
    ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = True
PA, PB = np.nonzero(np.triu(compat, 1)); P = PA.size
print(f"n={n}: {C} groups, {P} pairs", flush=True)
# rows: cover (n); for each H, each i not in H: sum_{G ni i, pair(G,H)} w - x_H = 0
out = ~inc; cnt = out.sum(1); start = n + np.r_[0, np.cumsum(cnt)[:-1]]
rowid = np.full((C, n), -1, np.int64); rr, uu = np.nonzero(out); rowid[rr, uu] = start[rr] + (np.cumsum(out, 1)[rr, uu] - 1)
R = n + int(cnt.sum())
ri, ci, vv = [], [], []
g, u = np.nonzero(inc); ri.append(u); ci.append(g); vv.append(np.ones(g.size))                 # cover
ri.append(rowid[rr, uu]); ci.append(rr); vv.append(-np.ones(rr.size))                            # -x_H
for (X, Y) in ((PA, PB), (PB, PA)):                                                               # w_GH in H's block rows for the units of G
    for j in range(mk.shape[1]):
        m_ = mk[X, j]; ok = m_ >= 0
        ri.append(rowid[Y[ok], m_[ok]]); ci.append(C + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
A = sp.csc_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(R, C + P))
b = np.r_[np.ones(n), np.zeros(R - n)]; cc = np.r_[c, np.zeros(P)]
print(f"LP: {R} rows, {C + P} columns, {A.nnz} nonzeros", flush=True)
h = highspy.Highs(); h.setOptionValue("output_flag", True); h.setOptionValue("solver", SOLVER); h.setOptionValue("threads", 1)
if SOLVER == "ipm": h.setOptionValue("run_crossover", "off")
h.setOptionValue("time_limit", float(sys.argv[3]) if len(sys.argv) > 3 else 1800.0)
lp = highspy.HighsLp(); lp.num_col_ = C + P; lp.num_row_ = R; lp.col_cost_ = cc; lp.col_lower_ = np.zeros(C + P); lp.col_upper_ = np.full(C + P, highspy.kHighsInf)
lp.row_lower_ = b; lp.row_upper_ = b
lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
h.passModel(lp); t = time.time(); h.run(); info = h.getInfo()
print(f"status {h.modelStatusToString(h.getModelStatus())}; objective {info.objective_function_value:.6f} = {100*(info.objective_function_value - L0)/gap:.1f}% of the gap; {time.time()-t:.0f}s")
