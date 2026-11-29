"""RCA m2: certified-bound trajectories against evaluations, by schedule and start, GeoLift m=4.
python -u m2.py <variant>"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sys, time, math, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))
import numpy as np
from fractions import Fraction
from scipy.optimize import minimize
from benchmarks.studies.marex_bnb import biqcrunch as bq
from benchmarks.studies.marex_bnb.panels import geolift
from mlsynth.utils.marex_helpers.certify import ExactData
B, A = geolift(); data = ExactData(B, A); n = data.n; m = 4; OPT = 554320.0
S0, u = bq.incumbent(B, A, m); scale = float(Fraction(2) ** round(math.log2(u))); Gs = data.Gf / scale
lay = bq.Layout(n); P = lay.per_side; bnds = lay.bounds() * 2
TH_CLAR = np.load("/tmp/rca_biqcrunch_theta_clarabel.npy")
def start():
    th = np.zeros(2 * P)
    for side in (0, 1):
        o = side * P + 2 + lay.k + lay.k * (lay.k + 1) // 2 + 2 * lay.k; th[o:o + lay.k] = 1.0
    return th
name = sys.argv[1]
variants = {
    "V0_schedule": dict(rhos=[10, 1, 1e-1, 1e-2, 1e-3, 1e-4], it=5000, x0=start()),
    "V1_cold_1e-3": dict(rhos=[1e-3], it=30000, x0=start()),
    "V2_cold_1e-4": dict(rhos=[1e-4], it=30000, x0=start()),
    "V3_handoff_1e-4": dict(rhos=[1e-4], it=5000, x0=TH_CLAR.copy()),
    "V4_short_schedule": dict(rhos=[1e-1, 1e-2, 1e-3, 1e-4], it=2000, x0=start()),
}
v = variants[name]; th = v["x0"]; ev = [0]; t0 = time.perf_counter(); hits = {}
marks = [0.90, 0.95, 0.97, 0.975, 0.978, 0.980, 0.984]
def note(x, tag):
    b = bq.float_bound(x, Gs, lay, m) * scale / OPT
    for mk in marks:
        if b >= mk and mk not in hits: hits[mk] = (ev[0], time.perf_counter() - t0)
    return b
note(th, "start")
for rho in v["rhos"]:
    k = [0]
    def f(x, rho=rho):
        ev[0] += 1; val, g = bq.value_grad(x, Gs, lay, m, rho); return -val, -g
    def cb(x):
        k[0] += 1
        if k[0] % 50 == 0: note(x, "")
    res = minimize(f, th, jac=True, method="L-BFGS-B", bounds=bnds, callback=cb,
                   options=dict(maxiter=v["it"], maxcor=20, ftol=1e-16, gtol=1e-14))
    th = res.x; b = note(th, "end")
    print(f"{name} rho {rho:7.0e} iters {res.nit:6d} evals {ev[0]:6d} {time.perf_counter()-t0:7.1f} s bound/opt {b:.4f} "
          f"active H bounds {np.mean(th[np.r_[[i for s in (0,1) for i in range(s*P+2+lay.k, s*P+2+lay.k+lay.k*(lay.k+1)//2)]]]<=0):.2f} {res.message[:24]}", flush=True)
print(f"{name} first reached: " + ", ".join(f"{mk:.3f} at {e} evals / {s:.1f} s" for mk, (e, s) in sorted(hits.items())), flush=True)
