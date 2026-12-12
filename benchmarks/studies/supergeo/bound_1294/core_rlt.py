"""Pair-product relaxation with pair variables only inside a core S (the s cheapest groups by root reduced cost).
For H in S and market i outside H:   x_H - sum_{G ni i, G outside S, G allowed with H} x_G  <=  sum_{G in S, G ni i, allowed} w_GH  <=  x_H.
python core_rlt.py <n> <s1,s2,...> [solver]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp, highspy
n = int(sys.argv[1]); SS = [int(v) for v in sys.argv[2].split(",")]; SOLVER = sys.argv[3] if len(sys.argv) > 3 else "ipm"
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
C = keep.size; mk = mem[keep]; c = cost[keep]
inc = np.zeros((C, n), bool)
for j in range(mk.shape[1]):
    ok = mk[:, j] >= 0; inc[np.flatnonzero(ok), mk[ok, j]] = True
incf = inc.astype(np.float64)
for s in SS:
    s = min(s, C); t = time.time()
    cs = compat[:s, :s]; PA, PB = np.nonzero(np.triu(cs, 1)); P = PA.size
    out = ~inc[:s]; rr, uu = np.nonzero(out); nr = rr.size
    rowid = np.full((s, n), -1, np.int64); rowid[rr, uu] = np.arange(nr)
    # W block: rows (H,i), columns pairs
    ri, ci = [], []
    for (X, Y) in ((PA, PB), (PB, PA)):
        for j in range(mk.shape[1]):
            m_ = mk[X, j]; ok = m_ >= 0
            ri.append(rowid[Y[ok], m_[ok]]); ci.append(np.flatnonzero(ok))
    W = sp.csr_matrix((np.ones(sum(a.size for a in ri)), (np.concatenate(ri), np.concatenate(ci))), shape=(nr, P))
    # upper: W w - x_H <= 0 ; lower: W w - x_H + sum_{G outside S, allowed with H, G ni i} x_G >= 0
    XH = sp.csr_matrix((-np.ones(nr), (np.arange(nr), rr)), shape=(nr, C))
    # outside-core term: for each H in S: allowed outside groups
    oi, oj = [], []
    for H in range(s):
        G = s + np.flatnonzero(compat[H, s:])
        if G.size == 0: continue
        gi, ui = np.nonzero(inc[G])              # ui never in H since G is disjoint from H
        oi.append(rowid[H, ui]); oj.append(G[gi])
    if oi:
        O = sp.csr_matrix((np.ones(sum(a.size for a in oi)), (np.concatenate(oi), np.concatenate(oj))), shape=(nr, C))
    else:
        O = sp.csr_matrix((nr, C))
    cover = sp.csr_matrix(incf.T)
    A = sp.vstack([sp.hstack([cover, sp.csr_matrix((n, P))]), sp.hstack([XH, W]), sp.hstack([XH + O, W])], format="csc")
    inf = highspy.kHighsInf
    lo = np.r_[np.ones(n), np.full(nr, -inf), np.zeros(nr)]; up = np.r_[np.ones(n), np.zeros(nr), np.full(nr, inf)]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("solver", SOLVER); h.setOptionValue("threads", 1)
    if SOLVER == "ipm": h.setOptionValue("run_crossover", "off")
    lp = highspy.HighsLp(); lp.num_col_ = C + P; lp.num_row_ = A.shape[0]; lp.col_cost_ = np.r_[c, np.zeros(P)]
    lp.col_lower_ = np.zeros(C + P); lp.col_upper_ = np.full(C + P, inf); lp.row_lower_ = lo; lp.row_upper_ = up
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp); h.run(); v = h.getInfo().objective_function_value
    print(f"core {s:5d} of {C}: {P:7d} pairs, {A.shape[0]:6d} rows: {v:.6f} = {100*(v-L0)/gap:5.1f}% of the gap  [{time.time()-t:.0f}s] {h.modelStatusToString(h.getModelStatus())}", flush=True)
