"""The pair-product (first-level RLT) relaxation's bound by cuts in the group variables: Benders decomposition with
the pair variables as the subproblem, so no pair variable and no pair row is ever in the LP that is solved for the
bound (no library change).

The pair relaxation (rlt_scale.py): groups x, pairs w over the disjoint pairs that fit in the gap,
  cover, cardinality (rows in x alone);
  sum_{G ni i, G in Pair(H)} w_GH = x_H   every H, every unit i not in H        (multiplier y_{H,i}, free)
  sum_{G in Pair(H)} w_GH >= (k - 1) x_H  every H                               (multiplier u_H >= 0)
  w >= 0.
For fixed x the rows in w are a feasibility system. A pair touching a group with x_H = 0 is zero (it sits in a row of
H whose right-hand side is 0), so the system only involves the pairs among the groups positive at x. By Farkas it is
infeasible iff some (y, u) has, for every such pair, sum_{i in G} y_{H,i} + sum_{i in H} y_{G,i} + u_G + u_H <= 0, and
sum_H x_H alpha_H > 0 with alpha_H = sum_{i not in H} y_{H,i} + (k - 1) u_H; then sum_H alpha_H x_H <= 0 cuts x off.
The cut is valid for the pair relaxation once the multipliers satisfy the pair inequality for every pair, also the
pairs touching groups outside the support of x. Lifting for a group H' outside it: u_{H'} = 0 and
y_{H',i} = min(0, min over the support's partners G ni i of t_G / |G|), t_G = -(sum_{j in H'} y_{G,j} + u_G); then the
pair inequality holds against every support partner (the units of G sum to at most t_G) and among lifted groups
(their multipliers are nonpositive). This is the scheme of Bonami and Minoux (Discrete Optim. 2 (2005), section 2.5:
master in the original variables, a cone LP per block finding a violated cut), with one coupled subproblem in place
of their block-diagonal ones. The cut-generating LP maximises the violation under a normalisation (Fischetti,
Salvagnin and Zanette, Math. Program. B 124 (2010), section 2): NORM=l1 bounds the multipliers' absolute sum by 1
(their minimal-infeasible-subsystem choice), NORM=box bounds each by 1.

Master: min c'x, cover = 1, sum x >= k, 0 <= x <= 1, cuts; HiGHS, re-solved from the previous basis. Its value is a
lower bound on the pair relaxation's at every round (and on the optimum, by the elimination lemma); the loop ends
when no cut is violated, at the pair relaxation's value. INOUT=<lam> (0 < lam < 1; default off) separates
x_sep = lam * x_out + (1 - lam) * x_in in place of the master's point x_out, with x_in a point of the projection
(the optimal design to start: an integer design costing at most z, with its products, is feasible for the pair
relaxation); when x_sep has no violated cut it becomes x_in. c'x_in is then an upper bound on the pair relaxation's
value and the master's a lower bound, and the loop ends when they meet. (The in-out scheme as commonly described;
its source is not among the study's readings. Sherali and Lunday, Ann. Oper. Res. 210 (2013) 57-72, abstract, select
cuts another way, by a small perturbation of the subproblem's right-hand side; not tried here.) CHECK=1 solves the
pair LP once and asserts every cut on its solution (a test of the derivation, not part of the method).
Log (<log_path>, one line per round): RND; BOUND the master's value; CLOSED its share of the gap between the group
LP and the optimum; OF_REF its share of the pair relaxation's gain; POS groups positive at the master's point; PAIRS
the fitting pairs among them; VIOL the cut-generating LP's value; NNZ the cut's nonzeros; T_SEP, T_MAS, TIME.
python -u benders_pairs.py <worktree> <n> <reference_value> <log_path> [max_rounds] [time_limit_s]
(NORM=l1|box; SEP_SOLVER=simplex|ipm, the cut-generating LP's solver, ipm without crossover; CHECK=1; INOUT=<lam>; SAVE_CUTS=<npz> writes the cuts in order, the kept groups' pool rows and the
master's value before each cut, every 25 rounds and at the end, for cut_tree.py; GROUP_GAP_FACTOR, PAIR_GAP_FACTOR,
PANEL_SEED and Z_UPPER as rlt_scale.py)
The groups come from rlt_scale.py's build up to its pair listing, and the pairs a round needs (among the groups
positive at the separated point, and between them and every group for the lifting) are tested as they are needed,
so the loop runs at sizes where the pairs cannot be listed."""
import os, sys, time, logging
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v_] = "1"
wt, n_s, REF, LOGP = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]   # REF "nan": value not known
MAXR = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
TLIM = float(sys.argv[6]) if len(sys.argv) > 6 else 3600.0
NORM = os.environ.get("NORM", "l1"); CHECK = os.environ.get("CHECK", "0") == "1"
INOUT = float(os.environ.get("INOUT", "0")); SAVE = os.environ.get("SAVE_CUTS", "")
SEP = os.environ.get("SEP_SOLVER", "simplex")
VTOL = 1e-8 if SEP == "simplex" else 1e-6                # an interior-point solution leaves a violation near 1e-7

log = logging.getLogger("benders_pairs"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="w"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
info = log.info

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rlt_scale.py")).read()
src_build = src.split("# pairs: disjoint")[0]             # the groups only: no pair is listed and no pair LP built
sys.argv = ["rlt_scale.py", wt, n_s, "none", "1"]
g = {}; exec(compile(src_build, "rlt_scale.py", "exec"), g)
import numpy as np, scipy.sparse as sp, highspy
c, C, n, k, z, L, rc = g["c"], g["C"], g["n"], g["k"], g["z"], g["L"], g["rc"]
mem, inc = g["mem"], g["inc"]
W = mem.shape[1]; size = inc.sum(axis=1).astype(float); incf = inc.astype(np.float32)
PGAP = g["PAIR_GAP_FACTOR"] * g["gap"]
INF = highspy.kHighsInf


def fits(rows, cols):
    """Which of the groups ``rows`` pair with which of ``cols``: disjoint, reduced costs fitting in the gap."""
    return ((incf[rows] @ incf[cols].T) == 0) & ((rc[rows, None] + rc[None, cols]) <= PGAP)


def quiet():
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    return h


def separate(xs):
    """The cut-generating LP over the groups positive at xs. Returns (violation, alpha over every group, pairs)."""
    Pp = np.flatnonzero(xs > 1e-9); p = Pp.size
    ai, bi = np.nonzero(np.triu(fits(Pp, Pp))); nq = ai.size
    rows, cols, vals = [], [], []
    q = np.arange(nq)
    for s in range(W):
        ua = mem[Pp[ai], s]; v = ua >= 0                 # units of G_a enter block b
        rows.append(q[v]); cols.append(bi[v] * n + ua[v]); vals.append(np.ones(int(v.sum())))
        ub = mem[Pp[bi], s]; v = ub >= 0                 # units of G_b enter block a
        rows.append(q[v]); cols.append(ai[v] * n + ub[v]); vals.append(np.ones(int(v.sum())))
    My = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nq, p * n))
    Mu = sp.csr_matrix((np.ones(2 * nq), (np.r_[q, q], np.r_[ai, bi])), shape=(nq, p))
    outm = (~inc[Pp]).ravel()                            # (a, i) with i not in G_a: the y that exist
    wy = (xs[Pp][:, None] * (~inc[Pp])).ravel()          # objective on y
    wu = (k - 1.0) * xs[Pp]
    h = quiet(); lp = highspy.HighsLp()
    if SEP == "ipm":
        h.setOptionValue("solver", "ipm"); h.setOptionValue("run_crossover", "off")
    if NORM == "l1":                                     # columns [y+ | y- | u], one normalisation row
        Acon = sp.vstack([sp.hstack([My, -My, Mu]),
                          sp.csr_matrix(np.ones((1, 2 * p * n + p)))]).tocsc()
        lp.num_col_ = 2 * p * n + p; lp.num_row_ = nq + 1
        lp.col_cost_ = -np.r_[wy, -wy, wu]
        lp.col_lower_ = np.zeros(lp.num_col_)
        lp.col_upper_ = np.r_[np.where(outm, INF, 0.0), np.where(outm, INF, 0.0), np.full(p, INF)]
        lp.row_lower_ = np.full(nq + 1, -INF); lp.row_upper_ = np.r_[np.zeros(nq), 1.0]
    else:                                                # columns [y | u], each in a box
        Acon = sp.hstack([My, Mu]).tocsc()
        lp.num_col_ = p * n + p; lp.num_row_ = nq
        lp.col_cost_ = -np.r_[wy, wu]
        lp.col_lower_ = np.r_[np.where(outm, -1.0, 0.0), np.zeros(p)]
        lp.col_upper_ = np.r_[np.where(outm, 1.0, 0.0), np.ones(p)]
        lp.row_lower_ = np.full(nq, -INF); lp.row_upper_ = np.zeros(nq)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = Acon.indptr; lp.a_matrix_.index_ = Acon.indices; lp.a_matrix_.value_ = Acon.data
    h.passModel(lp); h.run()
    sol = np.asarray(h.getSolution().col_value, float)
    if NORM == "l1":
        y = (sol[:p * n] - sol[p * n:2 * p * n]).reshape(p, n); u = sol[2 * p * n:]
    else:
        y = sol[:p * n].reshape(p, n); u = sol[p * n:]
    y = np.where(~inc[Pp], y, 0.0); u = np.maximum(u, 0.0)
    # the pair inequality on the support's pairs, exactly: every pair row holds at least four entries of y, so
    # lowering each by a quarter of the worst excess restores it (an interior-point solution leaves a small one)
    exc = My @ y.ravel() + Mu @ u
    worst = float(exc.max()) if exc.size else 0.0
    assert worst <= 1e-5, worst
    if worst > 0:
        y = np.where(~inc[Pp], y - worst / 4.0, 0.0)
    viol = float((xs[Pp][:, None] * y).sum() + (k - 1.0) * (xs[Pp] * u).sum())
    alpha = np.zeros(C)
    # lifting: groups outside the support
    S_all = incf.astype(float) @ y.T + u[None, :]        # S_all[H', a] = sum_{j in H'} y_{a,j} + u_a
    val = np.where(fits(np.arange(C), Pp), np.minimum(0.0, -S_all / size[Pp][None, :]), 0.0)
    for i in range(n):                                   # y_{H',i}: the least over the support's partners holding i
        a_i = np.flatnonzero(inc[Pp, i])
        if a_i.size:
            alpha += val[:, a_i].min(axis=1)
    alpha[Pp] = y.sum(axis=1) + (k - 1.0) * u
    return viol, alpha, nq, p


# master
mh = quiet(); lp = highspy.HighsLp()
A0 = sp.vstack([sp.csr_matrix(incf.T), sp.csr_matrix(np.ones((1, C)))]).tocsc()
lp.num_col_ = C; lp.num_row_ = n + 1; lp.col_cost_ = c.astype(float)
lp.col_lower_ = np.zeros(C); lp.col_upper_ = np.ones(C)
lp.row_lower_ = np.r_[np.ones(n), float(k)]; lp.row_upper_ = np.r_[np.ones(n), INF]
lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
lp.a_matrix_.start_ = A0.indptr; lp.a_matrix_.index_ = A0.indices; lp.a_matrix_.value_ = A0.data
mh.passModel(lp)

x_in = None
if INOUT > 0:                                            # the optimal design, as a 0/1 vector over the kept groups
    cols_ = g["columns"]; idx_ = g["idx"]
    chosen, _ = cols_.solve_exact(idx_, g["Y"], g["Q"])
    pos = {int(u_): q_ for q_, u_ in enumerate(idx_)}
    key = {tuple(sorted(int(v_) for v_ in row if v_ >= 0)): j for j, row in enumerate(mem)}
    x_in = np.zeros(C)
    for grp in chosen:
        x_in[key[tuple(sorted(pos[int(u_)] for u_ in grp["members"]))]] = 1.0
    assert abs(float(c @ x_in) - z) <= 1e-6 * max(1.0, z), (float(c @ x_in), z)

x_full = None
if CHECK:                                                # the pair LP's own solution, to test every cut on
    sys.argv = ["rlt_scale.py", wt, n_s, "ipm", "5400"]
    g2 = {}; exec(compile(src.replace('say(f"{SOLVER} {dict(extra)}', 'XFULL = xv[:C].copy()\nsay(f"{SOLVER} {dict(extra)}'),
                          "rlt_scale.py", "exec"), g2)
    x_full = g2["XFULL"]

info("Problem")
info(f"  Name                  : pair-product relaxation by cuts in the group variables, seasonal panel seed "
     f"{g['PANEL_SEED']}, {n} markets, Q = 2 (group factor {g['GROUP_GAP_FACTOR']:g}, pair factor {g['PAIR_GAP_FACTOR']:g})")
info(f"  Master                : {C:,} groups, {n + 1} rows; no pair is listed")
info(f"  Group LP bound L      : {L:.10e}; design cost z {z:.10e} ({g['Z_SOURCE']}); pair relaxation's value "
     f"{REF:.10e} ({(REF - L) / (z - L):.1%} of the gap)")
info(f"  Cut-generating LP     : normalisation {NORM}, HiGHS {SEP}; lifting by the closed form; "
     f"{'cuts checked on the pair LP solution' if CHECK else 'no check'}; "
     f"{'in-out with lam ' + format(INOUT, 'g') if INOUT > 0 else 'separation at the master point'}")
info(f"{'RND':>5} {'BOUND':>14} {'CLOSED':>7} {'OF_REF':>7} {'POS':>5} {'PAIRS':>7} {'VIOL':>9} {'NNZ':>6} "
     f"{'T_SEP':>6} {'T_MAS':>6} {'TIME':>7}")
t0 = time.perf_counter(); status = "UNKNOWN (round limit)"; ncuts = 0; cuts = []; before = []


def save():
    if SAVE:
        np.savez(SAVE, alpha=np.array(cuts).reshape(len(cuts), C), keep=np.asarray(g["keep"], np.int64),
                 value_before=np.array(before), L=L, z=z, n=n, k=k)


for rnd in range(MAXR + 1):
    t = time.perf_counter(); mh.run(); tm = time.perf_counter() - t
    assert mh.modelStatusToString(mh.getModelStatus()) == "Optimal", mh.modelStatusToString(mh.getModelStatus())
    xs = np.asarray(mh.getSolution().col_value, float); val = float(mh.getInfo().objective_function_value)
    x_sep = xs if x_in is None else INOUT * xs + (1.0 - INOUT) * x_in
    t = time.perf_counter(); viol, alpha, nq, p = separate(x_sep); ts = time.perf_counter() - t
    nnz = int((np.abs(alpha) > 1e-12).sum())
    up = "" if x_in is None else f"  in {float(c @ x_in):.6f}"
    info(f"{rnd:>5} {val:14.9f} {(val - L) / (z - L):7.1%} {(val - L) / (REF - L):7.1%} {p:>5} {nq:>7,} {viol:9.2e} "
         f"{nnz:>6} {ts:6.2f} {tm:6.2f} {time.perf_counter() - t0:7.1f}{up}")
    if viol <= VTOL:
        if x_in is None:
            status = "OPTIMAL (no violated cut: the master's point extends to the pair relaxation)"; break
        x_in = x_sep
        if float(c @ x_in) - val <= 1e-7 * max(1.0, abs(val)):
            status = "OPTIMAL (the in point's cost meets the master's value)"; break
        continue
    if time.perf_counter() - t0 > TLIM:
        status = "UNKNOWN (time limit)"; break
    if x_full is not None:
        lhs_full = float(alpha @ x_full)
        assert lhs_full <= 1e-6, f"cut violated by the pair LP's solution: {lhs_full}"
    idx = np.flatnonzero(np.abs(alpha) > 1e-12)
    mh.addRow(-INF, 0.0, int(idx.size), idx.astype(np.int32), alpha[idx]); ncuts += 1
    cuts.append(alpha.copy()); before.append(val)
    if ncuts % 25 == 0:
        save()
save()
info("")
info(f"Solution status : {status}")
info(f"Bound           : {val:.10e}; pair relaxation {REF:.10e} ({(val - L) / (REF - L):.1%} of its gain; "
     f"{(val - L) / (z - L):.1%} of the gap to the optimum)")
info(f"Cuts            : {ncuts}; rounds {rnd + 1}; {time.perf_counter() - t0:.1f} s")
