"""Row-and-column generation for the pair-product (first-level RLT) relaxation, Q = 2.

Rows of the full LP (rlt_scale.py): cover sum_{G ni i} x_G = 1; cardinality sum x >= k; for each group H, its block
  (H, i), i not in H: sum_{G ni i, G in Pair(H)} w_GH - x_H = 0, and its cardinality row sum_G w_GH - (k-1) x_H >= 0.
Surrogate of H's block (the sum of its rows over i not in H; G is disjoint from H, so each w_GH appears |G| times):
  sum_G |G| w_GH - (n - |H|) x_H = 0.
Restricted LP: cover, cardinality, every group's cardinality row, the full block for H in S, the surrogate for H not
in S; pair columns in a working set; artificials at cost M on every row. It is a relaxation of the full LP over the
pairs in the set. If its solution has x_H = 0 for every H outside S, the surrogate forces w_GH = 0 for those H, every
row of their blocks holds, and the solution is feasible for the full LP: optimal for it once no pair prices out.
Each round: solve (HiGHS dual simplex), price every pair with the row duals (zero for absent rows), add the most
negative (cap ENTER), add the full block of every H outside S whose block rows are violated by more than VTOL.
Bound B(y) = sum_r (y_r>0 ? y_r lhs_r : y_r rhs_r) + sum_v min(r_v, 0): valid for the restricted-row relaxation,
so below the full LP's value (floats; not claimed rigorous). Pairs are enumerated here (prototype scale); pricing
reads only per-pair dual lookups, so it streams at scale.
Log, one line per round as it ends: RND, OBJ, ART, BOUND, S (full blocks), ROWS, PAIRS (working set), POS (pairs
> 1e-9), XPOS (groups > 1e-9), XOUT (of them outside S), +P, +S, T_LP, TIME.
python -u rlt_rowgen.py <worktree> <n> <reference> <log> [ENTER=2000] [M=100] [SEED_S=root|none]"""
import os, sys, time, logging
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v_] = "1"
wt, n_s, REF, LOGP = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
kw = dict(a.split("=", 1) for a in sys.argv[5:])
ENTER, BIGM, SEED_S = int(kw.get("ENTER", 2000)), float(kw.get("M", 100)), kw.get("SEED_S", "root")
PRICE_TOL, VTOL = 1e-9, 1e-7
log = logging.getLogger("rowgen"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="w"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
info = log.info
here = os.path.join(wt, "benchmarks/studies/supergeo/rlt_ipm")
sys.argv = ["rlt_scale.py", wt, n_s, "none", "1"]
src = open(os.path.join(here, "rlt_scale.py")).read().split("# row ids:")[0]   # groups and pairs only
g = {}; T0 = time.perf_counter(); exec(compile(src, "rlt_scale.py", "exec"), g)
import numpy as np, scipy.sparse as sp, highspy
n, k, C, P, z, L = g["n"], g["k"], g["C"], g["P"], g["z"], g["L"]
inc, c, PA, PB, rootx = g["inc"], g["c"], g["PA"], g["PB"], None
size = inc.sum(axis=1).astype(float)
INF = highspy.kHighsInf

# full row set: [cover n][card 1][cardH C][surr C][block rows sum cnt]
out_mask = ~inc; cnt = out_mask.sum(axis=1)
r_cov, r_card, r_cH, r_sur = 0, n, n + 1, n + 1 + C
r_blk = n + 1 + 2 * C
bstart = r_blk + np.r_[0, np.cumsum(cnt)[:-1]]
rowid = np.full((C, n), -1, np.int64)
rr, uu = np.nonzero(out_mask)
rowid[rr, uu] = bstart[rr] + (np.cumsum(out_mask, axis=1)[rr, uu] - 1)
R = r_blk + int(cnt.sum())
blk_owner = np.empty(R - r_blk, np.int64); blk_owner[rowid[rr, uu] - r_blk] = rr
R_, C_, V_ = [], [], []
gr, gu = np.nonzero(inc)
R_ += [gu, np.full(C, r_card), r_cH + np.arange(C), r_sur + np.arange(C), rowid[rr, uu]]
C_ += [gr, np.arange(C), np.arange(C), np.arange(C), rr]
V_ += [np.ones(gr.size), np.ones(C), np.full(C, -(k - 1.0)), -(n - size), -np.ones(rr.size)]
pc = C + np.arange(P); mem = g["mem"]; W = mem.shape[1]
for s in range(W):
    ub = mem[PB, s]; v = ub >= 0
    R_.append(rowid[PA[v], ub[v]]); C_.append(pc[v]); V_.append(np.ones(int(v.sum())))
    ua = mem[PA, s]; v = ua >= 0
    R_.append(rowid[PB[v], ua[v]]); C_.append(pc[v]); V_.append(np.ones(int(v.sum())))
R_ += [r_cH + PA, r_cH + PB, r_sur + PA, r_sur + PB]; C_ += [pc, pc, pc, pc]
V_ += [np.ones(P), np.ones(P), size[PB], size[PA]]
A = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(R, C + P))
A.sum_duplicates(); del R_, C_, V_
AT = A.T.tocsr()
lhs = np.zeros(R); rhs = np.zeros(R)
lhs[:n] = rhs[:n] = 1.0; lhs[r_card] = k; rhs[r_card] = np.inf; rhs[r_cH:r_cH + C] = np.inf
eqr = lhs == rhs
cost = np.r_[c, np.zeros(P)]
A_blk = A[r_blk:]                      # block rows, for the separation
t_build = time.perf_counter() - T0

inS = np.zeros(C, bool)
if SEED_S == "root":
    root = g["root"]
    if root.primal_x is not None:
        key = {tuple(sorted(int(u) for u in row if u >= 0)): j for j, row in enumerate(g["mem"])}
        for row, xv in zip(np.asarray(root.primal_members), np.asarray(root.primal_x, float)):
            j = key.get(tuple(sorted(int(u) for u in row if u >= 0)))
            if j is not None and xv > 1e-9:
                inS[j] = True
inW = np.zeros(P, bool)


def rows_now():
    blk = np.flatnonzero(inS[blk_owner]) + r_blk
    sur = r_sur + np.flatnonzero(~inS)
    return np.r_[np.arange(r_sur), sur, blk]


def solve(rows, cols, bigm, basis=None):
    M_ = A[rows][:, np.r_[np.arange(C), C + cols]].tocsc()
    m = rows.size; e = np.flatnonzero(eqr[rows])
    ART = sp.hstack([sp.identity(m, format="csc"),
                     sp.csc_matrix((-np.ones(e.size), (e, np.arange(e.size))), shape=(m, e.size))]).tocsc()
    M_ = sp.hstack([M_, ART]).tocsc(); nc = M_.shape[1]; na = m + e.size
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    h.setOptionValue("solver", "simplex")
    lp = highspy.HighsLp(); lp.num_col_ = nc; lp.num_row_ = m
    lp.col_cost_ = np.r_[cost[:C], np.zeros(cols.size), np.full(na, bigm)]
    lp.col_lower_ = np.zeros(nc); lp.col_upper_ = np.r_[np.ones(C + cols.size), np.full(na, INF)]
    lp.row_lower_ = lhs[rows]; lp.row_upper_ = np.where(np.isinf(rhs[rows]), INF, rhs[rows])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = M_.indptr; lp.a_matrix_.index_ = M_.indices; lp.a_matrix_.value_ = M_.data
    h.passModel(lp); t = time.perf_counter(); h.run(); dt = time.perf_counter() - t
    sol = h.getSolution(); xv = np.asarray(sol.col_value, float)
    y = np.zeros(R); y[rows] = np.asarray(sol.row_dual, float)
    return (h.modelStatusToString(h.getModelStatus()), float(h.getInfo().objective_function_value),
            xv[:C], xv[C:C + cols.size], float(xv[C + cols.size:].sum()), y, dt, int(h.getInfo().simplex_iteration_count))


info(f"rowgen: {n} markets, Q = 2, groups {C:,}, pairs {P:,}, full rows {R:,}; group LP L {L:.10f}, z {z:.10f}, "
     f"reference RLT {REF:.10f}; ENTER {ENTER}, M {BIGM:g}, seed S {SEED_S} ({int(inS.sum())} groups); build {t_build:.1f} s")
info(f"{'RND':>4} {'OBJ':>14} {'ART':>8} {'BOUND':>14} {'S':>5} {'ROWS':>7} {'PAIRS':>7} {'POS':>6} {'XPOS':>5} "
     f"{'XOUT':>5} {'+P':>5} {'+S':>4} {'ITS':>6} {'T_LP':>6} {'TIME':>7}")
best = -np.inf; bigm = BIGM; t0 = time.perf_counter(); tlp = 0.0; status = "round limit"
for rnd in range(2000):
    rows = rows_now(); cols = np.flatnonzero(inW)
    st, obj, xg, xw, art, y, dt, its = solve(rows, cols, bigm); tlp += dt
    one = np.isinf(rhs); yy = np.where(one, np.maximum(y, 0.0), y)
    r = cost - AT @ yy
    B = float(np.sum(np.where(yy > 0, yy * lhs, yy * np.where(one, 0.0, rhs))) + np.sum(np.minimum(r, 0.0)))
    best = max(best, B)
    rw = r[C:]
    cand = np.flatnonzero((~inW) & (rw < -PRICE_TOL))
    go = cand[np.argsort(rw[cand], kind="stable")[:ENTER]]
    full = np.zeros(C + P); full[:C] = xg; full[C + cols] = xw
    viol = np.abs(A_blk @ full)
    vg = np.zeros(C); np.maximum.at(vg, blk_owner, viol)
    newS = np.flatnonzero((~inS) & (vg > VTOL))
    xpos = xg > 1e-9
    info(f"{rnd:>4} {obj:14.10f} {art:8.1e} {B:14.10f} {int(inS.sum()):>5} {rows.size:>7,} {cols.size:>7,} "
         f"{int((xw > 1e-9).sum()):>6,} {int(xpos.sum()):>5} {int((xpos & ~inS).sum()):>5} {go.size:>5} {newS.size:>4} "
         f"{its:>6} {dt:6.2f} {time.perf_counter() - t0:7.1f}" + ("" if st == "Optimal" else f" [{st}]"))
    if go.size == 0 and newS.size == 0:
        if art > 1e-7:
            bigm *= 10; continue
        status = "optimal for the full LP (no pair prices out, no block violated, artificials zero)"; break
    inW[go] = True; inS[newS] = True
info(f"status: {status}; objective {obj:.10f}, reference {REF:.10f}, difference {obj - REF:.2e}; best bound {best:.10f}")
info(f"final: S {int(inS.sum())} of {C:,} groups full ({int(inS.sum()) / C:.1%}); rows {rows.size:,} of {R:,} "
     f"({rows.size / R:.1%}); pairs {int(inW.sum()):,} of {P:,} ({inW.sum() / P:.2%}, {inW.sum() / rows.size:.2f} a row); "
     f"rounds {rnd + 1}; LP time {tlp:.1f} s; total {time.perf_counter() - t0:.1f} s")
