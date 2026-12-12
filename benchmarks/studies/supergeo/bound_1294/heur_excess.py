"""Step B of the roadmap issue: how far the library's start design and POPMUSIC design sit above the proved optimum.
Runs columns.solve_exact with every default and verbose logging; the log carries the start design's cost, the cost
after POPMUSIC, and the proof. python heur_excess.py <n>"""
import os, sys, time, logging
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(name)s: %(message)s")
n = int(sys.argv[1]); Q = 2
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
t = time.time()
chosen, diag = columns.solve_exact(idx, Y, Q, verbose=True)
print(f"n={n}: {time.time()-t:.0f}s")
for k in sorted(diag):
    v = diag[k]
    if np.ndim(v) == 0: print("  ", k, v)
