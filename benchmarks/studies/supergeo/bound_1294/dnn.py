"""Pair-product relaxation with the lifted matrix [[1,x'],[x,X]] positive semidefinite (Lovasz-Schrijver N+ with the
RLT equalities), by SCS. Pool: probing survivors if probe_{n}.npz exists and USE_PROBE=1, else groups and disjoint
pairs whose root reduced costs fit in the gap.
python dnn.py <n> <max_iters> <eps> [psd 0|1]"""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp, scs
n = int(sys.argv[1]); ITERS = int(sys.argv[2]); EPS = float(sys.argv[3]); PSD = int(sys.argv[4]) if len(sys.argv) > 4 else 1
d = dict(np.load(f"arm_{n}_0_2.npz")); mem = d["members"]; cost = d["cost"]; rc0 = d["rc"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
if os.environ.get("USE_PROBE") == "1":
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
print(f"n={n}: {C} groups, {P} pairs, psd={PSD}", flush=True)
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
Aeq = sp.csc_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(R, C + P))
beq = np.r_[np.ones(n), np.zeros(R - n)]
N = C + P
Anon = -sp.identity(N, format="csc"); bnon = np.zeros(N)
blocks = [Aeq, Anon]; bs = [beq, bnon]; cone = {"z": R, "l": N}
if PSD:
    m = C + 1
    # svec index of (i, j), i >= j, column-major lower triangle
    def idx(i, j): return j * m - j * (j - 1) // 2 + (i - j)
    r2 = np.sqrt(2.0)
    rows = [np.array([idx(G + 1, 0) for G in range(C)]), np.array([idx(G + 1, G + 1) for G in range(C)]), idx(PB + 1, PA + 1)]
    cols = [np.arange(C), np.arange(C), C + np.arange(P)]
    vals = [-r2 * np.ones(C), -np.ones(C), -r2 * np.ones(P)]
    S = m * (m + 1) // 2
    Apsd = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(S, N))
    bpsd = np.zeros(S); bpsd[0] = 1.0
    blocks.append(Apsd); bs.append(bpsd); cone["s"] = [m]
A = sp.vstack(blocks, format="csc"); b = np.concatenate(bs); cc = np.r_[c, np.zeros(P)]
print(f"rows {A.shape[0]}, columns {N}, nnz {A.nnz}", flush=True)
t = time.time()
solver = scs.SCS({"A": A, "b": b, "c": cc}, cone, eps_abs=EPS, eps_rel=EPS, max_iters=ITERS, verbose=True, acceleration_lookback=20)
sol = solver.solve()
info = sol["info"]
print(f"status {info['status']}; pobj {info['pobj']:.6f} ({100*(info['pobj']-L0)/gap:.1f}%), dobj {info['dobj']:.6f} ({100*(info['dobj']-L0)/gap:.1f}%); res_pri {info['res_pri']:.2e} res_dual {info['res_dual']:.2e}; iters {info['iter']}; {time.time()-t:.0f}s")
np.savez(f"dnn_{n}_{PSD}.npz", x=sol["x"], y=sol["y"], s=sol["s"])
