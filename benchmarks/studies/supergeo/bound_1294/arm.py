"""Build a seasonal arm: paths, pool, column LP, optimum. Cached to npz."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs
OPT = {20: 5.0738116454316975, 24: 4.533603317537888, 30: 4.383420575945047, 40: 4.889056469467156, 60: 5.7595746451645775, 80: 6.260567565706034}

def build(n, seed=0, Q=2):
    f = f"arm_{n}_{seed}_{Q}.npz"
    if os.path.exists(f):
        return dict(np.load(f, allow_pickle=True))
    panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
    inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
    idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
    pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
    if seed == 0 and n in OPT and Q == 2:
        z = OPT[n]
    elif n <= 60:
        z = float(columns.solve_exact(idx, Y, Q)[1]["objective_value"])
    else:
        z = np.nan
    d = dict(Y=Y[idx], members=np.asarray(pool.members), cost=np.asarray(pool.cost, float), k=k,
             L=float(root.bound), rc=np.asarray(root.reduced_costs, float), z=z, n=n)
    for a in ("pi", "sigma", "duals", "x", "primal"):
        if hasattr(root, a):
            try: d["root_" + a] = np.asarray(getattr(root, a), float)
            except Exception: pass
    np.savez(f, **d)
    return d

if __name__ == "__main__":
    n = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    d = build(n, seed)
    print({k: (v.shape if hasattr(v, "shape") and v.ndim else v) for k, v in d.items()})
    print("gap", 1 - d["L"] / d["z"])
