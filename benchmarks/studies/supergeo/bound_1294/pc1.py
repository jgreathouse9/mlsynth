"""The packing Lagrangian. For any multipliers pi, every design D costs sum(pi) + sum_{G in D} (c_G - pi(G)), and
the groups of D with negative reduced cost are disjoint, so
    B(pi) = sum(pi) + min over packings P of the groups with rc < 0 of sum_{G in P} rc_G
is a lower bound (equivalently: min over partial designs of cost plus pi_i for each market left uncovered).
The inner problem is an exact maximum-weight packing on the negative pool, here by HiGHS; pi by subgradient steps
(a market left uncovered by the minimiser has its multiplier raised, a covered one is unchanged; Polyak step to z)."""
import os, sys, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from arm import build
n = int(sys.argv[1]); ITERS = int(sys.argv[2]); LAM = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
d = build(n)
mem = d["members"]; cost = d["cost"]; L0 = float(d["L"]); z = float(d["z"]); gap = z - L0
pi = d["root_pi"].copy(); sig = float(d["root_sigma"])
# fold the cardinality multiplier into the unit multipliers is not exact; use rc from pi alone and add sigma*k handled by all-quads: skip sigma (bound valid for any pi)
C = mem.shape[0]; W = mem.shape[1]
valid = mem >= 0; safe = np.where(valid, mem, 0)
def rcs(pi):
    return cost - (pi[safe] * valid).sum(1)
def oracle(pi, tl=60):
    rc = rcs(pi); neg = np.flatnonzero(rc < -1e-12); m = neg.size
    if m == 0: return 0.0, neg, np.zeros(0, bool), 0.0, True
    rows = mem[neg].ravel(); cols = np.repeat(np.arange(m), W); ok = rows >= 0
    A = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, m))
    t = time.time()
    r = milp(rc[neg], constraints=LinearConstraint(A, -np.inf, 1), integrality=np.ones(m), bounds=Bounds(0, 1), options={"time_limit": tl, "mip_rel_gap": 0.0})
    dt = time.time() - t
    lb = r.mip_dual_bound if r.mip_dual_bound is not None else r.fun      # a valid lower bound on the min even when not finished
    return float(lb), neg, (r.x > 0.5), dt, r.status == 0
best = -np.inf; T0 = time.time(); lam = LAM; stall = 0; tot_t = 0.0
for it in range(ITERS):
    val, neg, sel, dt, fin = oracle(pi); tot_t += dt
    B = pi.sum() + val
    if B > best + 1e-12: best = B; best_pi = pi.copy(); stall = 0
    else:
        stall += 1
        if stall >= 10: lam *= 0.7; stall = 0; pi = best_pi.copy(); continue
    covered = np.zeros(n, bool)
    if sel.any(): covered[mem[neg][sel].ravel()[mem[neg][sel].ravel() >= 0]] = True
    g = (~covered).astype(float)
    if it % 10 == 0 or it == ITERS - 1:
        print(f"it {it:4d}: B {B:.6f} best {best:.6f} ({100*(best-L0)/gap:5.1f}% of the gap)  negative pool {neg.size:5d}  packing {int(sel.sum())} groups, {int(g.sum())} uncovered  oracle {dt*1e3:7.1f} ms {'':s}{'' if fin else 'UNFINISHED'}  lam {lam:.3f} [{time.time()-T0:.0f}s]", flush=True)
    if g.sum() == 0: print("minimiser is a design: B is the optimum", B); break
    pi = pi + lam * (z - B) / g.sum() * g
print(f"best {best:.6f}: {100*(best-L0)/gap:.1f}% of the gap; oracle time {tot_t:.1f}s")
np.save(f"pc_pi_{n}.npy", best_pi)
