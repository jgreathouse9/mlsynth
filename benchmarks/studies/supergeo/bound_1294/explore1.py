import os, sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
import warnings; warnings.filterwarnings("ignore")
import numpy as np, time
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs
n = int(sys.argv[1])
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, 2); k = columns.min_groups(n, 2, 1); root = columns.root_lp(pool, k)
t=time.time(); chosen, diag = columns.solve_exact(idx, Y, 2); print("solve", time.time()-t, diag["objective_value"], diag.get("backend"))
print(type(chosen), chosen[:2] if hasattr(chosen,'__getitem__') else chosen)
rc = np.asarray(root.reduced_costs, float); cost = np.asarray(pool.cost,float); mem = np.asarray(pool.members)
L = float(root.bound); z = diag["objective_value"]
print("L", L, "z", z, "gap", z-L)
# optimal design's groups
des = []
for g in chosen:
    u = sorted(list(g["treated"]) + list(g["control"])) if isinstance(g, dict) and "treated" in g else g
    des.append(u)
print(des[:3])
np.save(f"design_{n}.npy", np.array(des, dtype=object), allow_pickle=True)
# rc histogram
for tau in (0.001,0.005,0.01,0.02,0.05,0.1,0.2,0.4,z-L):
    print("rc<=%.3f: %d groups" % (tau, (rc<=tau).sum()))
print("support", root.support_members.shape if hasattr(root,'support_members') else None)
print([a for a in dir(root) if not a.startswith('_')])
