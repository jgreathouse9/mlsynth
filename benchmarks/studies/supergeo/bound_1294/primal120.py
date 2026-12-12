"""Search for a better design: set-partitioning IP over the groups with root reduced cost <= theta (HiGHS MIP).
python primal120.py <n> <theta> <time_limit> <threads>"""
import os, sys, time
import numpy as np, scipy.sparse as sp, highspy
n = int(sys.argv[1]); TH = float(sys.argv[2]); TL = float(sys.argv[3]); NT = int(sys.argv[4])
d = dict(np.load(f"arm_{n}_0_2.npz")); mem = d["members"]; cost = d["cost"]; rc = d["rc"]; L0 = float(d["L"]); z = float(d["z"])
keep = np.flatnonzero(rc <= TH); C = keep.size; mk = mem[keep]; c = cost[keep]
rows = mk.ravel(); cols = np.repeat(np.arange(C), mk.shape[1]); ok = rows >= 0
A = sp.csc_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, C))
print(f"n={n}: {C} groups with rc <= {TH}; L {L0:.6f}, incumbent {z:.6f}", flush=True)
h = highspy.Highs(); h.setOptionValue("output_flag", True); h.setOptionValue("threads", NT); h.setOptionValue("time_limit", TL)
h.setOptionValue("objective_bound", z - 1e-6); h.setOptionValue("mip_rel_gap", 0.0)
lp = highspy.HighsLp(); lp.num_col_ = C; lp.num_row_ = n; lp.col_cost_ = c; lp.col_lower_ = np.zeros(C); lp.col_upper_ = np.ones(C)
lp.row_lower_ = np.ones(n); lp.row_upper_ = np.ones(n)
lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
lp.integrality_ = [highspy.HighsVarType.kInteger] * C
h.passModel(lp); t = time.time(); h.run(); info = h.getInfo()
x = np.array(h.getSolution().col_value)
sel = keep[x > 0.5]
print(f"status {h.modelStatusToString(h.getModelStatus())}; objective {info.objective_function_value:.6f}; dual bound {info.mip_dual_bound:.6f}; {time.time()-t:.0f}s; groups {sel.size}")
if sel.size and abs(cost[sel].sum() - info.objective_function_value) < 1e-6:
    cov = np.sort(mem[sel].ravel()); cov = cov[cov >= 0]
    print("exact cover:", np.array_equal(cov, np.arange(n)), "cost", repr(float(cost[sel].sum())), "max rc", rc[sel].max(), "sum rc", rc[sel].sum())
    np.save(f"design_{n}_th{TH}.npy", sel)
