"""Disaggregated trust-region bundle on the block Lagrangian of the pair (RLT-1) relaxation, 40 markets, Q = 2.

Same split and oracle as rlt_ipm/rlt_lag.py: for multipliers mu on the copy equalities u_{G|H} = u_{H|G}, block H is
  v_H(mu) = min d_H(mu).y  s.t.  y covers the units outside H exactly, sum y >= k - 1, y >= 0,
and Lag(mu) = min (c + v(mu)).x over the group LP (cover, sum x >= k, 0 <= x <= 1, x_H = 0 for an infeasible block).
Lag(mu) <= RLT LP for every mu; max Lag = RLT LP.

Each v_H is concave and piecewise linear, so every block solution y^j gives a cut v_H(mu) <= d_H(mu).y^j, valid for
all mu. The master keeps one cut set per block (disaggregated) and maximises the group LP's dual over the model:
  max  sum pi + k sigma - sum rho
  s.t. pi(H) + sigma - rho_H - t_H <= c_H                   (every feasible block H)
       t_H - d_H(mu).y^j <= 0                               (every cut j of block H)
       mu = mu_hat + p - q,  0 <= p, q <= D,  sigma, rho >= 0
minus the l1 proximal term w sum (p + q): an LP. (The box alone, Liu 2019's form, failed here: a pair no cut
involves is free in the master and sits at a corner of the box, so every trial point moves all 199,142 coordinates by
D, and D shrank to 1e-7 in 60 null steps with no gain.) The penalty keeps such a pair at the centre. Serious step
when Lag(mu) - Lag(mu_hat) >= M (model value - Lag(mu_hat)), with model value net of the penalty; w falls by 0.7
after a serious step with ratio >= 0.5, doubles after NULLS null steps in a row, and halves when the step
is zero (that only bounds the aggregate subgradient's entries by w).
Master in highspy, kept across iterations (rows added, column bounds moved, simplex warm start). Blocks solved by
persistent highspy models with only their costs changed. Single-threaded. Progress per iteration to stdout (run with
python -u, redirected), JSON every iteration.
python -I -u rlt_bundle_l1.py <worktree> <out.json> <iterations> <w0> [seconds]   (box D = 1)"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
wt, outp, ITERS, W0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); D0 = 1.0
SECONDS = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9
sys.path.insert(0, wt)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp
import highspy
from fractions import Fraction
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs
n, Q, z, RLT = 40, 2, 4.889056, 4.623153
M, NULLS = 0.1, 10
T0 = time.perf_counter()
def say(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)

panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
L = float(root.bound)
zf = Fraction(z) * (1 + Fraction(1, 10**9))
keep = np.flatnonzero(root.reduced_costs <= columns._up(zf - Fraction(root.bound)))
rc = np.asarray(root.reduced_costs, float)[keep]; c = np.asarray(pool.cost, float)[keep]
mem = pool.members[keep]; C = keep.size
inc = columns._incidence(mem, n).astype(bool)
gap = z * (1 + 1e-9) - L
disj = ~(inc.astype(np.int32) @ inc.T.astype(np.int32)).astype(bool)
np.fill_diagonal(disj, False)
fit = disj & ((rc[:, None] + rc[None, :]) <= gap)
iu, ju = np.nonzero(np.triu(fit))
P = iu.size
pid = -np.ones((C, C), np.int64); pid[iu, ju] = np.arange(P); pid[ju, iu] = np.arange(P)
say(f"{C:,} groups, {P:,} pairs (rlt2.py: 199,142); k {k}; group LP bound L {L:.6f}")

INF = highspy.kHighsInf


def quiet(h):
    h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)


class Block:
    def __init__(self, h):
        self.part = np.flatnonzero(fit[h]); self.pp = pid[h, self.part]
        self.sign = np.where(self.part < h, 1.0, -1.0)
        out_units = np.flatnonzero(~inc[h]); m = out_units.size; p = self.part.size
        self.ok = p > 0
        if not self.ok:
            return
        A = sp.csc_matrix(np.vstack([inc[self.part][:, out_units].T.astype(float), np.ones((1, p))]))
        lp = highspy.HighsLp(); lp.num_col_ = p; lp.num_row_ = m + 1
        lp.col_cost_ = np.zeros(p); lp.col_lower_ = np.zeros(p); lp.col_upper_ = np.full(p, INF)
        lp.row_lower_ = np.r_[np.ones(m), k - 1.0]; lp.row_upper_ = np.r_[np.ones(m), INF]
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        self.h = highspy.Highs(); quiet(self.h); self.h.passModel(lp)
        self.h.run()
        self.ok = self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        self.idx = np.arange(p, dtype=np.int32)

    def solve(self, mu):
        d = self.sign * mu[self.pp]
        self.h.changeColsCost(d.size, self.idx, d)
        self.h.run()
        assert self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        y = np.asarray(self.h.getSolution().col_value)
        return float(d @ y), y


t = time.perf_counter()
blocks = [Block(h) for h in range(C)]
feas = np.array([b.ok for b in blocks]); F = np.flatnonzero(feas); Cf = F.size
say(f"{Cf:,} feasible blocks of {C:,}; built in {time.perf_counter() - t:.1f} s")

# the group LP Lag(mu) solves: min (c + v).x, cover = 1, sum x >= k, 0 <= x <= 1 on feasible blocks
A_cov = sp.csc_matrix(np.vstack([inc[F].T.astype(float), np.ones((1, Cf))]))
g_lp = highspy.HighsLp(); g_lp.num_col_ = Cf; g_lp.num_row_ = n + 1
g_lp.col_cost_ = c[F]; g_lp.col_lower_ = np.zeros(Cf); g_lp.col_upper_ = np.ones(Cf)
g_lp.row_lower_ = np.r_[np.ones(n), float(k)]; g_lp.row_upper_ = np.r_[np.ones(n), INF]
g_lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
g_lp.a_matrix_.start_ = A_cov.indptr; g_lp.a_matrix_.index_ = A_cov.indices; g_lp.a_matrix_.value_ = A_cov.data
G = highspy.Highs(); quiet(G); G.passModel(g_lp)
gidx = np.arange(Cf, dtype=np.int32)


def evaluate(mu):
    v = np.empty(Cf); ys = []
    for j, h in enumerate(F):
        v[j], y = blocks[h].solve(mu); ys.append(y)
    G.changeColsCost(Cf, gidx, c[F] + v); G.run()
    assert G.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return float(G.getInfo().objective_function_value), ys


# master columns: p (P) | q (P) | pi (n) | sigma | rho (Cf) | t (Cf)
o_pi = 2 * P; o_sig, o_rho = o_pi + n, o_pi + n + 1; o_t = o_rho + Cf
NC = o_t + Cf
mlp = highspy.HighsLp(); mlp.num_col_ = NC; mlp.num_row_ = Cf
mlp.sense_ = highspy.ObjSense.kMaximize
cost = np.zeros(NC); cost[o_pi:o_pi + n] = 1.0; cost[o_sig] = k; cost[o_rho:o_rho + Cf] = -1.0
lo = np.full(NC, -INF); up = np.full(NC, INF)
cost[:2 * P] = -W0; lo[:2 * P] = 0.0; up[:2 * P] = D0; lo[o_sig] = 0.0; lo[o_rho:o_rho + Cf] = 0.0
mlp.col_cost_ = cost; mlp.col_lower_ = lo; mlp.col_upper_ = up
rows, cols, vals = [], [], []
for j, h in enumerate(F):
    for i in np.flatnonzero(inc[h]):
        rows.append(j); cols.append(o_pi + i); vals.append(1.0)
    rows += [j, j, j]; cols += [o_sig, o_rho + j, o_t + j]; vals += [1.0, -1.0, -1.0]
R1 = sp.csc_matrix((vals, (rows, cols)), shape=(Cf, NC))
mlp.row_lower_ = np.full(Cf, -INF); mlp.row_upper_ = c[F].copy()
mlp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
mlp.a_matrix_.start_ = R1.indptr; mlp.a_matrix_.index_ = R1.indices; mlp.a_matrix_.value_ = R1.data
MS = highspy.Highs(); quiet(MS); MS.setOptionValue("solver", "simplex"); MS.passModel(mlp)
seen = [set() for _ in range(Cf)]; ncuts = 0
cut_pp, cut_cf = [], []      # per master row past R1: pair ids, coefficients sign*y


def add_cuts(ys):
    """one cut t_H - d_H(mu).y <= 0 per block, skipping a y the block already has"""
    global ncuts
    starts, idxs, vls, rhs = [], [], [], []; nz = 0
    for j, h in enumerate(F):
        y = ys[j]; s = np.flatnonzero(y > 1e-12)
        key = tuple(np.round(y[s], 9)) + tuple(s)
        if key in seen[j]:
            continue
        seen[j].add(key); b = blocks[h]
        starts.append(nz)
        cf = b.sign[s] * y[s]; cut_pp.append(b.pp[s]); cut_cf.append(cf); rhs.append(float(cf @ mu_hat[b.pp[s]]))
        idxs.append(np.r_[b.pp[s], P + b.pp[s], o_t + j].astype(np.int32)); vls.append(np.r_[-cf, cf, 1.0])
        nz += 2 * s.size + 1
    if not starts:
        return 0
    m = len(starts)
    MS.addRows(m, np.full(m, -INF), np.array(rhs), nz, np.array(starts, np.int32), np.concatenate(idxs),
               np.concatenate(vls))
    ncuts += m
    return m


mu_hat = np.zeros(P); D = D0; w = W0
t = time.perf_counter(); f_hat, ys = evaluate(mu_hat); t_or = time.perf_counter() - t
add_cuts(ys)
say(f"Lag(0) {f_hat:.6f} (column LP {L:.6f}); oracle pass {t_or:.2f} s")
hist = []; nulls = 0; t_start = time.perf_counter()
for it in range(ITERS):
    t = time.perf_counter()
    MS.run(); st = MS.getModelStatus()
    assert st == highspy.HighsModelStatus.kOptimal, MS.modelStatusToString(st)
    model = float(MS.getInfo().objective_function_value)
    sol = np.asarray(MS.getSolution().col_value); step = sol[:P] - sol[P:2 * P]; mu = mu_hat + step
    model = model + w * float(np.abs(sol[:2 * P]).sum())      # the cut model's value at mu, penalty removed
    pen_model = model - w * float(np.abs(sol[:2 * P]).sum())
    t_ms = time.perf_counter() - t
    pred = pen_model - f_hat
    t = time.perf_counter(); f, ys = evaluate(mu); t_or = time.perf_counter() - t
    added = add_cuts(ys)
    ratio = (f - f_hat) / pred if pred > 0 else 0.0
    if pred > 0 and f - f_hat >= M * pred:
        kind = "serious"; mu_hat = mu; f_hat = f; nulls = 0
        if ratio >= 0.5:
            w *= 0.7
        nr = len(cut_pp)            # recentre: cut rows hold d(mu_hat).y on the right
        MS.changeRowsBounds(nr, np.arange(Cf, Cf + nr, dtype=np.int32), np.full(nr, -INF),
                            np.array([float(cf @ mu_hat[pp]) for pp, cf in zip(cut_pp, cut_cf)]))
    else:
        kind = "null"; nulls += 1
        if nulls >= NULLS:
            w *= 2; nulls = 0
    MS.changeColsCost(2 * P, np.arange(2 * P, dtype=np.int32), np.full(2 * P, -w))
    el = time.perf_counter() - t_start
    rec = dict(it=it, kind=kind, value=f, best=f_hat, model=model, pred=pred, ratio=ratio, w=w,
               step_l1=float(np.abs(step).sum()), step_nnz=int((np.abs(step) > 1e-12).sum()),
               closed=(f_hat - L) / (z - L), of_rlt=(f_hat - L) / (RLT - L), cuts=ncuts, added=added,
               master_s=t_ms, oracle_s=t_or, iters=int(MS.getInfo().simplex_iteration_count), seconds=el)
    hist.append(rec)
    say(f"it {it:4d} {kind:7s}: Lag {f:.6f}, best {f_hat:.6f} ({rec['of_rlt']:6.1%} of RLT's rise), model {model:.6f}, "
        f"w {w:.4g}, |step| {rec['step_l1']:.3g} on {rec['step_nnz']:,}, cuts {ncuts:,} (+{added}), master {t_ms:.1f} s, oracle {t_or:.1f} s")
    json.dump(dict(n=n, z=z, L=L, rlt=RLT, pairs=P, blocks=Cf, w0=W0, hist=hist), open(outp, "w"), indent=1)
    if pred < 1e-7 * max(1.0, abs(f_hat)):
        # a zero step proves only that an aggregate subgradient has every entry below w; relax the penalty
        if w < 1e-6:
            say("model gap below tolerance at w < 1e-6: stop"); break
        w *= 0.5; nulls = 0
        MS.changeColsCost(2 * P, np.arange(2 * P, dtype=np.int32), np.full(2 * P, -w))
    if el > SECONDS:
        say("time limit"); break
say(f"done: best {f_hat:.6f}, {(f_hat - L) / (RLT - L):.1%} of RLT's rise, {(f_hat - L) / (z - L):.1%} of the gap")
