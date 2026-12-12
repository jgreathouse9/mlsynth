"""E1: the midpoint shortlist as a start design. For every pair of markets, its K nearest disjoint pairs by midpoint
distance on the cost's rows; the groups they form (each at its best split); an exact cover over that list by HiGHS
(time limit), with no LP over every group and no enumeration of all groups.
python knn_cover.py <markets> <K> [reference cost] [seconds]"""
import os, sys, time, itertools, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np, scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from sklearn.neighbors import NearestNeighbors
from mlsynth.utils.pangeo_helpers import strata, make_seasonal_sales_panel, prepare_pangeo_inputs
n, K = int(sys.argv[1]), int(sys.argv[2]); ref = float(sys.argv[3]) if len(sys.argv) > 3 else None
LIM = float(sys.argv[4]) if len(sys.argv) > 4 else 120.0
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); X = strata.cost_rows(inp.Y[idx][:, :42], "ss_res")
t = time.time()
pairs = np.array(list(itertools.combinations(range(n), 2))); M = (X[pairs[:, 0]] + X[pairs[:, 1]]) / 2
nb = NearestNeighbors(n_neighbors=min(K + 2 * n, len(pairs))).fit(M).kneighbors(M, return_distance=False)
quads = set()
for p in range(len(pairs)):
    a, b = pairs[p]; got = 0
    for r in nb[p][1:]:
        c, d = pairs[r]
        if c in (a, b) or d in (a, b): continue
        quads.add(tuple(sorted((a, b, c, d)))); got += 1
        if got == K: break
Qa = np.array(sorted(quads)); P = X[Qa]
cost = np.min([((P[:, 0] + P[:, i] - P[:, j] - P[:, k]) ** 2).sum(1) / 4 for i, j, k in ((1, 2, 3), (2, 1, 3), (3, 1, 2))], axis=0)
tl = time.time() - t
A = sp.csc_matrix((np.ones(Qa.size), (Qa.ravel(), np.repeat(np.arange(len(Qa)), 4))), shape=(n, len(Qa)))
r = milp(cost, constraints=LinearConstraint(A, 1, 1), integrality=np.ones(len(Qa)), bounds=Bounds(0, 1),
         options={"time_limit": LIM, "disp": False})
val = float(cost @ np.round(r.x)) if r.x is not None else float("nan")
print(f"n {n} K {K}: {len(Qa):,} groups listed in {tl:.1f}s; cover {val:.6f} ({r.message.split('.')[0]}; dual bound "
      f"{r.mip_dual_bound if getattr(r, "mip_dual_bound", None) is not None else float("nan"):.4f}) in {time.time() - t:.1f}s"
      + (f"; {val / ref:.3f} of the reference {ref}" if ref else ""), flush=True)
