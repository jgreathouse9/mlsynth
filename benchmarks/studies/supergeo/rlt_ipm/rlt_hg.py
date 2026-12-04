"""Dual ascent on the pair-product (first-level RLT) relaxation with sequential complementary splits (no library change).

The relaxation is rlt2.py's: group variables x over the kept groups, and for each kept disjoint pair (G, H) that fits in
the gap two copies u_{G|H} (block H) and u_{H|G} (block G) with u_{G|H} = u_{H|G}. Block H, per unit of x_H:
  min sum_G d_{G|H} u_{G|H}  s.t.  sum_{G ni i} u_{G|H} = x_H (i not in H),  sum_G u_{G|H} >= (k - 1) x_H,  u >= 0.
Every step rewrites the objective by an identity or a weak-duality inequality that holds on the relaxation's feasible
set, keeps every cost nonnegative, and moves a nonnegative LP value into the constant K, so K is a lower bound after
every step and never falls (the scheme of Hahn and Grant / Adams, Guignard, Hahn and Hightower, EJOR 180 (2007) 983-996,
Steps 2a, 3b, 3c on p. 990, here derived for this relaxation):
  (2a) distribute: c_H x_H = sum_G c_H |G| / (n - |H|) u_{G|H} (the block's cover rows summed), so c_H moves onto
       block H's copies and c_H becomes 0.
  (3b) split, then solve, one block at a time: before block H is solved, each pair's two copies are pooled and block H
       takes the share p of the pool if the partner block has not been solved in this pass, else all of it (the pair
       equality u_{G|H} = u_{H|G}). Block H's LP value v_H (>= 0) moves to c_H and its copies keep their reduced costs.
  (3c) the master LP over x with costs c: its value moves into K and c becomes its reduced costs.
Groups whose block is infeasible have x_H = 0 in the relaxation and are dropped. Floats: reduced costs below 0 by
rounding are clipped to 0 and the clipped total is reported; rigour is not claimed in this measurement.
python -u rlt_hg.py <worktree> <n> <Q> <passes> <p> <out.json>"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
wt, n, Q, PASSES, P, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
sys.path.insert(0, wt); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp
from fractions import Fraction
from scipy.optimize import linprog
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs
REF = {(40, 2): (4.889056, 4.623153), (20, 4): (0.586983, 0.586983)}   # (optimum, RLT LP value) from rlt2.log
z, RLT = REF[(n, Q)]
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
rc = np.asarray(root.reduced_costs, float)[keep]; c = np.asarray(pool.cost, float)[keep].copy()
mem = pool.members[keep]; C = keep.size
inc = columns._incidence(mem, n).astype(bool)
size = inc.sum(axis=1).astype(float)
gap = z * (1 + 1e-9) - L
disj = ~(inc.astype(np.int32) @ inc.T.astype(np.int32)).astype(bool)
np.fill_diagonal(disj, False)
fit = disj & ((rc[:, None] + rc[None, :]) <= gap)
part = [np.flatnonzero(fit[h]) for h in range(C)]
off = np.zeros(C + 1, np.int64); off[1:] = np.cumsum([p.size for p in part])
pos = [dict(zip(p.tolist(), range(p.size))) for p in part]
mi = np.concatenate([np.array([off[g] + pos[g][h] for g in part[h]], np.int64) for h in range(C)])  # flat mirror
Ablk = [sp.csr_matrix(inc[part[h]][:, ~inc[h]].T.astype(float)) for h in range(C)]
say(f"n={n} Q={Q} k={k}: {C:,} groups, {int(fit.sum()) // 2:,} pairs; group LP {L:.6f}, RLT {RLT:.6f}, optimum {z:.6f}")


def block(h, dh):
    A = Ablk[h]
    res = linprog(dh, A_ub=-np.ones((1, dh.size)), b_ub=[-(k - 1.0)], A_eq=A, b_eq=np.ones(A.shape[0]),
                  bounds=(0, None), method="highs-ds")
    if res.status != 0:
        return None, None
    alpha = np.asarray(res.eqlin.marginals); m_ub = float(res.ineqlin.marginals[0])
    return float(res.fun), dh - A.T @ alpha + m_ub


# groups with an infeasible block are 0 in the relaxation: find them once with zero costs
alive = np.array([part[h].size > 0 and block(h, np.zeros(part[h].size))[0] is not None for h in range(C)])
d = np.zeros(off[-1])
A_cov = sp.csr_matrix(inc[alive].T.astype(float)); card = sp.csr_matrix(-np.ones((1, int(alive.sum()))))
K = 0.0; clipped = 0.0; hist = []; t0 = time.perf_counter()


def master():
    """(3c): the master LP's value moves into K and c becomes its reduced costs."""
    global K, clipped
    g = linprog(c[alive], A_ub=card, b_ub=[-float(k)], A_eq=A_cov, b_eq=np.ones(n), bounds=(0, None), method="highs-ds")
    assert g.status == 0, g.message
    pi = np.asarray(g.eqlin.marginals); m_ub = float(g.ineqlin.marginals[0])
    cbar = c[alive] - A_cov.T @ pi + m_ub
    neg = cbar < 0; clipped += float(-cbar[neg].sum()); cbar[neg] = 0.0
    c[alive] = cbar; K += float(g.fun)
    return g


g = master()
say(f"{int((~alive).sum())} groups with an infeasible block dropped; start bound {K:.6f}")
for it in range(PASSES):
    # (2a) master costs onto the blocks; the groups whose cost was already 0 go first (Adams, Step 3b)
    order = np.concatenate([np.flatnonzero(alive & (c <= 1e-12)), np.flatnonzero(alive & (c > 1e-12))])
    for h in np.flatnonzero(alive & (c > 0)):
        d[off[h]:off[h + 1]] += c[h] * size[part[h]] / (n - size[h])
        c[h] = 0.0
    # (3b) split, then solve, block by block
    solved = np.zeros(C, bool); vsum = 0.0
    for h in order:
        s_, e_ = off[h], off[h + 1]; mid = mi[s_:e_]
        pool_ = d[s_:e_] + d[mid]
        share = np.where(solved[part[h]] | ~alive[part[h]], 1.0, P)
        d[s_:e_] = share * pool_; d[mid] = (1.0 - share) * pool_
        v, r = block(h, d[s_:e_])
        assert v is not None and v >= -1e-9, (h, v)
        neg = r < 0; clipped += float(-r[neg].sum()); r[neg] = 0.0
        d[s_:e_] = r; c[h] += max(v, 0.0); vsum += max(v, 0.0); solved[h] = True
    g = master()
    el = time.perf_counter() - t0
    rec = dict(it=it, bound=K, closed=(K - L) / (z - L), of_rlt=(K - L) / (RLT - L), seconds=el, block_sum=vsum,
               master=float(g.fun), clipped=clipped, support=int((g.x > 1e-9).sum()))
    hist.append(rec)
    say(f"pass {it:3d}: bound {K:.6f} (closes {rec['closed']:.1%} of the gap, {rec['of_rlt']:.1%} of RLT's); "
        f"master {g.fun:.6f}, blocks {vsum:.4f}, support {rec['support']}, clipped {clipped:.2e}; {el:.0f} s")
    json.dump(dict(n=n, Q=Q, z=z, L=L, rlt=RLT, p=P, hist=hist), open(outp, "w"), indent=1)
