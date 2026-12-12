"""Pair-product relaxation lifted on a subset: full rows (equalities) for the s cheapest groups H against every group G
of the pool. Pairs inside the subset are one symmetric variable; a pair (G outside, H inside) is one variable capped
by   sum_{H in subset, H ni j, allowed} w_GH <= x_G   for each market j outside G.
python part_rlt.py <n> <s1,s2,...> [solver] [time_limit]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp, highspy
n = int(sys.argv[1]); SS = [int(v) for v in sys.argv[2].split(",")]; SOLVER = sys.argv[3] if len(sys.argv) > 3 else "ipm"
TL = float(sys.argv[4]) if len(sys.argv) > 4 else 1800.0
d = dict(np.load(f"arm_{n}_0_2.npz")); mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
if os.environ.get("USE_PROBE") == "1":
    p = np.load(f"probe_{n}.npz"); al = np.flatnonzero(p["alive"]); keep = p["keep"][al]; compat = p["compat"][al][:, al]
else:
    keep = np.flatnonzero(rc0 <= gap * (1 - 1e-9)); r = rc0[keep]
    mk = mem[keep]; inc = np.zeros((keep.size, n), np.float32)
    for j in range(mk.shape[1]):
        ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = 1
    compat = ((inc @ inc.T) == 0) & (np.maximum(r, 0)[:, None] + np.maximum(r, 0)[None, :] <= gap * (1 - 1e-9))
order = np.argsort(rc0[keep], kind="stable"); keep = keep[order]; compat = compat[order][:, order]
C = keep.size; mk = mem[keep]; c = cost[keep]; W4 = mk.shape[1]
inc = np.zeros((C, n), bool)
for j in range(W4):
    ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = True
for s in SS:
    s = min(s, C); t = time.time()
    # pairs: (a, b) with b < s (b in subset), a > b if a < s else any a >= s
    cs = compat[:, :s].copy(); cs[:s, :s] = np.triu(compat[:s, :s], 1).T          # a > b inside
    PA, PB = np.nonzero(cs); P = PA.size                                            # PB in subset; PA either
    out = ~inc
    # equality rows for H in subset
    rr, uu = np.nonzero(out[:s]); ne = rr.size; rowE = np.full((s, n), -1, np.int64); rowE[rr, uu] = np.arange(ne)
    # cap rows for G outside subset
    r2, u2 = np.nonzero(out[s:]); nc = r2.size; rowC = np.full((C - s, n), -1, np.int64); rowC[r2, u2] = np.arange(nc)
    ri, ci, vv = [], [], []
    base = n
    # x_H in equality rows
    ri.append(base + np.arange(ne)); ci.append(rr); vv.append(-np.ones(ne))
    # w_{A,B} in B's rows for the markets of A  (B in subset always)
    for j in range(W4):
        m_ = mk[PA, j]; ok = m_ >= 0
        ri.append(base + rowE[PB[ok], m_[ok]]); ci.append(C + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
    # A inside subset: w in A's rows for the markets of B
    ins = PA < s
    for j in range(W4):
        m_ = mk[PB, j]; ok = (m_ >= 0) & ins
        ri.append(base + rowE[PA[ok], m_[ok]]); ci.append(C + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
    # A outside: cap rows of A for the markets of B
    base2 = n + ne
    ri.append(base2 + np.arange(nc)); ci.append(s + r2); vv.append(-np.ones(nc))
    for j in range(W4):
        m_ = mk[PB, j]; ok = (m_ >= 0) & ~ins
        ri.append(base2 + rowC[PA[ok] - s, m_[ok]]); ci.append(C + np.flatnonzero(ok)); vv.append(np.ones(int(ok.sum())))
    g, u = np.nonzero(inc); ri.append(u); ci.append(g); vv.append(np.ones(g.size))
    R = n + ne + nc
    A = sp.csc_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(R, C + P))
    inf = highspy.kHighsInf
    lo = np.r_[np.ones(n), np.zeros(ne), np.full(nc, -inf)]; up = np.r_[np.ones(n), np.zeros(ne), np.zeros(nc)]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("solver", SOLVER); h.setOptionValue("threads", 1); h.setOptionValue("time_limit", TL)
    if SOLVER == "ipm": h.setOptionValue("run_crossover", "off")
    lp = highspy.HighsLp(); lp.num_col_ = C + P; lp.num_row_ = R; lp.col_cost_ = np.r_[c, np.zeros(P)]
    lp.col_lower_ = np.zeros(C + P); lp.col_upper_ = np.full(C + P, inf); lp.row_lower_ = lo; lp.row_upper_ = up
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp); h.run(); v = h.getInfo().objective_function_value
    print(f"subset {s:5d} of {C}: {P:7d} pairs, {R:6d} rows: {v:.6f} = {100*(v-L0)/gap:5.1f}% of the gap  [{time.time()-t:.0f}s] {h.modelStatusToString(h.getModelStatus())}", flush=True)
