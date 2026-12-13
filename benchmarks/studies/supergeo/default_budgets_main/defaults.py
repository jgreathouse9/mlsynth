"""solve_exact at the estimator's default budgets. python defaults.py <markets> <Q> <seed> [threads]"""
import os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, make_seasonal_sales_panel, prepare_pangeo_inputs
n, Q, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); th = int(sys.argv[4]) if len(sys.argv) > 4 else None
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
t = time.time()
_, d = columns.solve_exact(idx, Y, Q, search_node_limit=config.DESIGN_SEARCH_NODE_LIMIT,
                           popmusic_node_limit=config.DESIGN_POPMUSIC_NODE_LIMIT, certify_node_limit=config.DESIGN_CERTIFY_NODE_LIMIT,
                           search_work_limit=config.DESIGN_SEARCH_WORK_LIMIT, popmusic_work_limit=config.DESIGN_POPMUSIC_WORK_LIMIT,
                           certify_work_limit=config.DESIGN_CERTIFY_WORK_LIMIT, search_threads=th, verbose=True, noise_block=(int(os.environ['NOISE']) if os.environ.get('NOISE') else None))
print(f"RESULT n {n} Q {Q} seed {seed} threads {th} noise {os.environ.get('NOISE')} se {d.get('noise_se')} noise_gap {d.get('noise_gap')}: {d['status']}, design {d['objective_value']:.6f}, bound {d['dual_bound']:.6f}, "
      f"gap {100 * (d['objective_value'] / d['dual_bound'] - 1):.3f}%, {d['search_nodes']:,} nodes, {time.time() - t:.1f} s", flush=True)
