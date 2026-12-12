"""Design search: the library's volume tree over the groups with root reduced cost <= theta, from a cutoff.
python primal_tree.py <n> <theta1,theta2,...> <cutoff> <node_limit>"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs
n = int(sys.argv[1]); TH = [float(v) for v in sys.argv[2].split(",")]; CUT = float(sys.argv[3]); NL = int(sys.argv[4]); Q = 2
t = time.time()
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
rc = np.asarray(root.reduced_costs, float); L = float(root.bound); cost = np.asarray(pool.cost, float)
print(f"n={n}: pool {len(pool)}, L {L:.6f}, {time.time()-t:.0f}s", flush=True)
best = CUT
for th in TH:
    keep = np.flatnonzero(rc <= th); t1 = time.time()
    res = vtree.search(pool, root, keep, k, best, NL)
    print(f"theta {th}: {keep.size} groups; status {res.status}; nodes {res.nodes}; {time.time()-t1:.0f}s; fields {[f for f in dir(res) if not f.startswith('_')][:20]}", flush=True)
    for f in ("cost", "best", "upper", "value", "lower", "cover", "groups"):
        if hasattr(res, f):
            v = getattr(res, f); print("   ", f, v if np.ndim(v) == 0 else np.asarray(v)[:40], flush=True)
    for f in ("upper", "cost", "best", "value"):
        if hasattr(res, f) and np.ndim(getattr(res, f)) == 0 and getattr(res, f) is not None and float(getattr(res, f)) < best:
            best = float(getattr(res, f)); print("   improved to", best, flush=True); break
