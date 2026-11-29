"""RCA m3: short schedule (rho 0.1..1e-4, 2000 iterations a stage) with (a) maxcor 50, (b) oracle diagonal scaling
by Clarabel's multiplier magnitudes. GeoLift m=4."""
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
TH = np.load("/tmp/rca_biqcrunch_theta_clarabel.npy")
def start():
    th = np.zeros(2 * P)
    for side in (0, 1):
        o = side * P + 2 + lay.k + lay.k * (lay.k + 1) // 2 + 2 * lay.k; th[o:o + lay.k] = 1.0
    return th
def run(name, s, maxcor):
    phi = start() / s; ev = [0]; t0 = time.perf_counter()
    b2 = [((None if lo is None else lo / si), (None if hi is None else hi / si)) for (lo, hi), si in zip(bnds, s)]
    for rho in (1e-1, 1e-2, 1e-3, 1e-4):
        def f(y, rho=rho):
            ev[0] += 1; val, g = bq.value_grad(y * s, Gs, lay, m, rho); return -val, -g * s
        res = minimize(f, phi, jac=True, method="L-BFGS-B", bounds=b2,
                       options=dict(maxiter=2000, maxcor=maxcor, ftol=1e-16, gtol=1e-14))
        phi = res.x
        print(f"{name} rho {rho:7.0e} evals {ev[0]:6d} {time.perf_counter()-t0:6.1f} s bound/opt "
              f"{bq.float_bound(phi * s, Gs, lay, m) * scale / OPT:.4f} {res.message[:20]}", flush=True)
one = np.ones(2 * P)
run("base maxcor20", one, 20)
run("maxcor50", one, 50)
sc = np.abs(TH); sc = np.maximum(sc, 1e-3 * np.median(sc[sc > 0]))
run("oracle-scaled", sc, 20)
