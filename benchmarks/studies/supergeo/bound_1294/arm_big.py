"""Larger arms: keep only the groups whose root reduced cost is within 1.5 gaps of the best design known."""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs
Z = {60: 5.7595746451645775, 80: 6.260567565706034, 120: 8.928026, 50: 5.405856}
n = int(sys.argv[1]); seed = 0; Q = 2
t = time.time()
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); print("scored", len(pool), time.time() - t, flush=True)
k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k); print("root", float(root.bound), time.time() - t, flush=True)
z = Z[n]; L = float(root.bound); rc = np.asarray(root.reduced_costs, float)
keep = np.flatnonzero(rc <= 1.5 * (z - L))
np.savez(f"arm_{n}_{seed}_{Q}.npz", Y=Y[idx], members=np.asarray(pool.members)[keep], cost=np.asarray(pool.cost, float)[keep],
         k=k, L=L, rc=rc[keep], z=z, n=n, root_pi=np.asarray(root.pi, float), root_sigma=float(root.sigma))
print("saved", keep.size, "groups; L", L, "z", z, "gap", z - L, time.time() - t)
