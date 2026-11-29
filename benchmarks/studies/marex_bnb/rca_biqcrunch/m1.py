"""RCA m1: decompose Clarabel and the dual on GeoLift, 4 treated (root)."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","RAYON_NUM_THREADS"): os.environ[v]="1"
import sys, time, math, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))
import numpy as np, cvxpy as cp
from fractions import Fraction
from benchmarks.studies.marex_bnb import biqcrunch as bq
from benchmarks.studies.marex_bnb.panels import geolift
from mlsynth.utils.marex_helpers import branch
from mlsynth.utils.marex_helpers.certify import ExactData
B, A = geolift(); data = ExactData(B, A); n = data.n; m = 4; OPT = 554320.0
# --- Clarabel: iterations, solve time, and its multipliers -----------------
stats, captured = {}, {}
orig_solve = cp.Problem.solve
def solve(self, *a, **k):
    t = time.perf_counter(); out = orig_solve(self, *a, **k); stats["wall"] = time.perf_counter() - t
    st = self.solver_stats; stats.update(iters=st.num_iters, solve_time=st.solve_time, setup=st.setup_time,
                                         n_var=self.size_metrics.num_scalar_variables,
                                         n_eq=self.size_metrics.num_scalar_eq_constr, n_leq=self.size_metrics.num_scalar_leq_constr)
    return out
cp.Problem.solve = solve
orig_cert = branch._certificate
def cert(G, scale, r, nf, sides):
    captured.update(scale=scale, sides=sides); return orig_cert(G, scale, r, nf, sides)
branch._certificate = cert
t0 = time.perf_counter(); nb = branch.node_bound(data, m, [], [], list(range(n))); total = time.perf_counter() - t0
cp.Problem.solve = orig_solve; branch._certificate = orig_cert
print(f"clarabel: total {total:.2f} s, cvxpy solve() {stats['wall']:.2f} s, Clarabel solve {stats['solve_time']}, iters {stats['iters']}, "
      f"vars {stats['n_var']}, eq {stats['n_eq']}, ineq {stats['n_leq']}; certified/opt {float(nb.lower)/OPT:.4f}")
print(f"  per Clarabel iteration {stats['wall']/stats['iters']*1e3:.1f} ms; outside the solve (build + certificate) {total-stats['wall']:.2f} s")
# --- the dual: per-evaluation cost breakdown at the scale used --------------
S0, u = bq.incumbent(B, A, m); scale = Fraction(2) ** round(math.log2(u)); Gs = data.Gf / float(scale)
lay = bq.Layout(n); P = lay.per_side
# map Clarabel's multipliers into the dual's layout (rescaled from Clarabel's scale to ours)
f = float(captured["scale"] / scale)        # values in Clarabel's units times f = our units
th = np.zeros(2 * P)
for side, sd in enumerate(captured["sides"]):
    H = np.clip((sd.H + sd.H.T) / 2, 0, None)
    Lam = [np.asarray(L, float) for L in sd.Lam]
    b = np.array([(L[0, 1] + L[1, 0]) / 2 for L in Lam]); c = np.array([max(L[1, 1], 0.0) for L in Lam])
    c = np.maximum(c, bq.C_MIN)
    vec = np.concatenate([[sd.y0, sd.alpha], sd.beta, H[lay.iu], np.clip(sd.mu, 0, None), b, c])
    th[side * P:(side + 1) * P] = vec * f
print(f"dual at Clarabel's multipliers (a = b^2/c): float bound/opt {bq.float_bound(th, Gs, lay, m)*float(scale)/OPT:.4f}, "
      f"certified/opt {float(bq.exact_bound(th, data, scale, lay, m))/OPT:.4f}")
for rho in (1e-1, 1e-2, 1e-3, 1e-4):
    v, g = bq.value_grad(th, Gs, lay, m, rho)
    print(f"  regularized value at Clarabel's multipliers, rho {rho:g}: {v*float(scale)/OPT:.4f} of opt, |grad|_inf {np.abs(g).max():.3g}")
np.save("/tmp/rca_biqcrunch_theta_clarabel.npy", th)
# timing of one evaluation, by part
x = th.copy(); N = 300
def tm(fn):
    t = time.perf_counter()
    for _ in range(N): fn()
    return (time.perf_counter() - t) / N * 1e3
S, const, cz, _ = bq._side_parts(Gs, x[:P], lay, False)
print(f"per evaluation: value_grad {tm(lambda: bq.value_grad(x, Gs, lay, m, 1e-3)):.3f} ms; "
      f"_side_parts x2 {2*tm(lambda: bq._side_parts(Gs, x[:P], lay, False)):.3f} ms; eigh x2 {2*tm(lambda: np.linalg.eigh(S)):.3f} ms; "
      f"_zmin {tm(lambda: bq._zmin(cz, m, 1e-3)):.3f} ms")
