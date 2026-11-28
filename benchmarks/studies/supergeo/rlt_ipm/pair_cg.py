"""Round-based pair generation for the pair-product (first-level RLT) relaxation: the restricted LP is solved to a
tolerance by an interior point with no change of support inside the solve, then every pair is priced, the most
negative enter, and pairs that stay at zero with a positive reduced cost for AGE rounds leave (no library change).

Why (the scaling test of sparse_ipm_rca.py, 24 markets, seed 0): pricing after every interior-point step fills the
support with pairs that end at zero. At convergence 3,166 of the 13,449 support pairs were positive (3,680 of 21,618
with twice the pairs), and HiGHS's vertex of the same LPs has 3,072 to 3,600 positive pairs while the pairs grow from
16,832 to 43,635: the solution stays the same size and the support grows with the pool. Removal inside the interior
point was a cause of its stall (C3, C4 of the stall RCA), so here support changes happen only between solves.

Restricted LP: the group columns, the pairs in the support, and artificial columns at cost M (+e_r on every row,
-e_r on the equality rows), so it is feasible for any support and its duals are bounded by M (the unreduced LP has
no strictly feasible point and an unbounded dual optimal set). Solved by HiGHS's interior point without crossover,
to an optimality tolerance eps that follows the gap: eps = clip(0.1 * (objective - best bound) / |objective|, 1e-8,
1e-3), tightened 100x when no pair prices out. After each solve, with duals y (clipped to the sign each row allows):
  bound   B(y) = sum_r (y_r > 0 ? y_r lhs_r : y_r rhs_r) + sum_v min(c_v - A_v'y, 0) over every group and pair: a
          valid lower bound on the full LP at any y (floats; rigour not claimed in this measurement);
  enter   pairs outside the support with reduced cost below -PRICE_TOL, most negative first, at most ENTER * m;
  leave   a pair whose value is below max(1e-6, 10 eps) and whose reduced cost is positive ages by one round (else
          its age returns to 0) and leaves at AGE; a pair that re-enters after leaving stays for good.
Stop: eps at 1e-8, no pair prices out, artificials below 1e-7 in total. If artificials remain then, M grows 10x.
Log (to <log_path>, one line per round, written as the round ends): RND round; EPS the solve's tolerance; RMP_OBJ
its objective; ART the artificials' total; BOUND B(y); SUPP pairs in the support during the solve; POS of them
above 1e-9; IN, OUT, REIN pairs entering, leaving and re-entering after it; T_RMP the solve's seconds; TIME.
python -u pair_cg.py <worktree> <n> <reference_value> <log_path> [init] [enter] [age] [M] [max_rounds]
(GROUP_GAP_FACTOR, PAIR_GAP_FACTOR and PANEL_SEED as rlt_scale.py)"""
import os, sys, time, logging
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v_] = "1"
wt, n_s, REF, LOGP = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
arg = lambda i, d: float(sys.argv[i]) if len(sys.argv) > i else d
INIT, ENTER, AGE, BIGM, MAXR = arg(5, 0.5), arg(6, 0.1), int(arg(7, 2)), arg(8, 100.0), int(arg(9, 300))
PRICE_TOL = 1e-7

log = logging.getLogger("pair_cg"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="w"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
info = log.info

sys.argv = ["rlt_scale.py", wt, n_s, "none", "1"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rlt_scale.py")).read()
src = src.split('if SOLVER == "clarabel":')[0]
g = {}; exec(compile(src, "rlt_scale.py", "exec"), g)
import numpy as np, scipy.sparse as sp, highspy
A, lhs, rhs, cost, C, P, z, L = g["A"].tocsc(), g["lhs"], g["rhs"], g["cost"], g["C"], g["P"], g["z"], g["L"]
rc0 = g["rc"]; PA, PB = g["PA"], g["PB"]
m = A.shape[0]; eq = lhs == rhs; one = ~eq; n_eq = int(eq.sum())
INF = highspy.kHighsInf
A_x = A[:, :C]; A_w = A[:, C:]
ART = sp.hstack([sp.identity(m, format="csc"),
                 sp.csc_matrix((-np.ones(n_eq), (np.flatnonzero(eq), np.arange(n_eq))), shape=(m, n_eq))]).tocsc()
n_art = m + n_eq
rhs_fin = np.where(np.isinf(rhs), 0.0, rhs)


def bound_and_rc(y):
    yy = np.where(one, np.maximum(y, 0.0), y)
    r = cost - A.T @ yy
    return float(np.sum(np.where(yy > 0, yy * lhs, yy * rhs_fin)) + np.sum(np.minimum(r, 0.0))), r


def solve_rmp(S_idx, eps, bigm):
    M_ = sp.hstack([A_x, A_w[:, S_idx], ART]).tocsc()
    nc = M_.shape[1]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    h.setOptionValue("solver", "ipm"); h.setOptionValue("run_crossover", "off")
    h.setOptionValue("ipm_optimality_tolerance", float(eps))
    lp = highspy.HighsLp(); lp.num_col_ = nc; lp.num_row_ = m
    lp.col_cost_ = np.r_[cost[:C], np.zeros(S_idx.size), np.full(n_art, bigm)]
    lp.col_lower_ = np.zeros(nc); lp.col_upper_ = np.r_[np.ones(C + S_idx.size), np.full(n_art, INF)]
    lp.row_lower_ = lhs; lp.row_upper_ = np.where(np.isinf(rhs), INF, rhs)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = M_.indptr; lp.a_matrix_.index_ = M_.indices; lp.a_matrix_.value_ = M_.data
    h.passModel(lp); t = time.perf_counter(); h.run(); dt = time.perf_counter() - t
    sol = h.getSolution(); x = np.asarray(sol.col_value, float); y = np.asarray(sol.row_dual, float)
    return (h.modelStatusToString(h.getModelStatus()), float(h.getInfo().objective_function_value), x[:C],
            x[C:C + S_idx.size], float(x[C + S_idx.size:].sum()), y, dt, int(h.getInfo().ipm_iteration_count))


info("Problem")
info(f"  Name                  : pair-product relaxation, seasonal panel seed {g['PANEL_SEED']}, {g['n']} markets, Q = 2 "
     f"(group factor {g['GROUP_GAP_FACTOR']:g}, pair factor {g['PAIR_GAP_FACTOR']:g})")
info(f"  Constraints           : {m:,} ({n_eq:,} equality, {m - n_eq:,} >=)")
info(f"  Scalar variables      : groups {C:,}, pairs {P:,} ({P / m:.2f} per row), artificials {n_art:,} at cost {BIGM:g}")
info(f"  Group LP bound L      : {L:.10e}; optimum z {z:.10e}; reference LP value {REF:.10e}")
info("Optimizer")
info(f"  Restricted LP         : HiGHS interior point, no crossover, tolerance following the gap")
info(f"  Support rules         : start {min(P, int(INIT * m)):,} pairs (smallest rc_G + rc_H); enter rc < -{PRICE_TOL:g} "
     f"(cap {max(1, int(ENTER * m)):,} a round); leave after {AGE} rounds at zero with rc > 0; re-entrants stay")
info(f"{'RND':>4} {'EPS':>8} {'RMP_OBJ':>16} {'ART':>8} {'BOUND':>16} {'SUPP':>7} {'POS':>6} {'IN':>6} {'OUT':>6} "
     f"{'REIN':>5} {'IPM':>4} {'T_RMP':>6} {'TIME':>7}")

in_S = np.zeros(P, bool); in_S[np.argsort(rc0[PA] + rc0[PB], kind="stable")[:min(P, int(INIT * m))]] = True
age = np.zeros(P, np.int32); left_once = np.zeros(P, bool); permanent = np.zeros(P, bool); ever = in_S.copy()
eps = 1e-3; best = -np.inf; peak = 0; t0 = time.perf_counter(); t_rmp = 0.0; status = "UNKNOWN (round limit)"
bigm = BIGM; npos = 0
for rnd in range(MAXR + 1):
    S_idx = np.flatnonzero(in_S); peak = max(peak, S_idx.size)
    st, obj, xg, xw, art, y, dt, nit = solve_rmp(S_idx, eps, bigm); t_rmp += dt
    B, r = bound_and_rc(y); best = max(best, B)
    rw = r[C:]
    npos = int((xw > 1e-9).sum())
    cand = np.flatnonzero((~in_S) & (rw < -PRICE_TOL))
    n_in = n_out = n_re = 0
    done = False
    if cand.size == 0:
        if eps > 1e-8:
            eps_next = max(1e-8, eps / 100)
        elif art > 1e-7:
            eps_next = eps; bigm *= 10
        else:
            eps_next = eps; done = True
    else:
        go = cand[np.argsort(rw[cand], kind="stable")[:max(1, int(ENTER * m))]]
        n_re = int(left_once[go].sum()); permanent[go[left_once[go]]] = True
        gapr = (obj - best) / max(1.0, abs(obj))
        eps_next = float(min(1e-3, max(1e-8, 0.1 * gapr)))
    if not done and st == "Optimal":
        stale = (xw < max(1e-6, 10 * eps)) & (rw[S_idx] > 0)
        age[S_idx] = np.where(stale, age[S_idx] + 1, 0)
        out = S_idx[(age[S_idx] >= AGE) & (~permanent[S_idx])]
        in_S[out] = False; left_once[out] = True; age[out] = 0; n_out = int(out.size)
    if cand.size:
        in_S[go] = True; ever[go] = True; n_in = int(go.size)
    info(f"{rnd:>4} {eps:8.1e} {obj:16.9e} {art:8.1e} {B:16.9e} {S_idx.size:>7,} {npos:>6,} {n_in:>6,} {n_out:>6,} "
         f"{n_re:>5,} {nit:>4} {dt:6.1f} {time.perf_counter() - t0:7.1f}"
         + ("" if st == "Optimal" else f"  [{st}]"))
    if done:
        status = "OPTIMAL (restricted LP at 1e-8, no pair prices out, artificials zero)"
        break
    eps = eps_next
info("")
info(f"Solution status : {status}")
info(f"Objective       : {obj:.10e}; bound B(y) {B:.10e} (best {best:.10e}); reference {REF:.10e}; best is "
     f"{(REF - best) / REF:.2e} below it")
info(f"Support         : {S_idx.size:,} pairs at the end ({npos:,} above 1e-9), peak {peak:,} of {P:,} "
     f"({peak / P:.1%}; {peak / m:.2f} per row); {int(ever.sum()):,} pairs ever in the support; rows {m:,}")
info(f"Rounds          : {rnd + 1} restricted solves and full pricing passes; {t_rmp:.1f} s in the restricted LPs, "
     f"{time.perf_counter() - t0:.1f} s in all; artificial cost {bigm:g}")
