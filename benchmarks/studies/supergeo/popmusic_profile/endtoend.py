"""Does POPMUSIC's result carry to the end of the solve? python endtoend.py <markets> <seed> <generator seed>

``columns.solve_exact`` at the estimator's default budgets with ``popmusic.SEED`` set to the generator seed: the
design after the start's POPMUSIC, the proof's nodes and seconds, the status and the whole solve's seconds.
"""
import os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, popmusic, make_seasonal_sales_panel, prepare_pangeo_inputs
n, seed, gen = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
popmusic.SEED = gen
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
t = time.time()
_, d = columns.solve_exact(idx, Y, 2, search_node_limit=config.DESIGN_SEARCH_NODE_LIMIT,
                           popmusic_node_limit=config.DESIGN_POPMUSIC_NODE_LIMIT,
                           certify_node_limit=config.DESIGN_CERTIFY_NODE_LIMIT,
                           search_work_limit=config.DESIGN_SEARCH_WORK_LIMIT,
                           popmusic_work_limit=config.DESIGN_POPMUSIC_WORK_LIMIT,
                           certify_work_limit=config.DESIGN_CERTIFY_WORK_LIMIT)
L = float(d["lagrangian_bound"]); pm = float(d["start_popmusic_upper"])
print(f"n {n} seed {seed} generator seed {gen}: after POPMUSIC {pm:.6f} ({100 * (pm / L - 1):.2f}% above the root "
      f"bound), end {d['objective_value']:.6f}, bound {d['dual_bound']:.6f}, {d['status']}, search {d['search']}, "
      f"{d['search_nodes']:,} nodes, {time.time() - t:.1f} s", flush=True)
