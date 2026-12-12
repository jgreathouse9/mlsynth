"""solve_exact with the estimator's budgets, verbose, with the tree start on (default) or off.
python run.py <markets> <seed> <on|off>"""
import os, sys, time, logging
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
import warnings; warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, cover, make_seasonal_sales_panel, prepare_pangeo_inputs
n, seed, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
if mode == "off": cover.TREE_START_MIN_UNITS = 10**9
t0 = time.time()
class H(logging.Handler):
    def emit(self, r): print(f"[{time.time()-t0:7.1f}s] {r.getMessage()}", flush=True)
lg = logging.getLogger("mlsynth.utils.pangeo_helpers"); lg.setLevel(logging.INFO); lg.addHandler(H()); lg.propagate = False
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
f = config.PANGEOConfig.model_fields
kw = {k: f[k].default for k in ("search_node_limit", "popmusic_node_limit", "certify_node_limit")}
print(f"[{0:7.1f}s] seasonal n {n} seed {seed}, tree start {mode}, budgets {kw}", flush=True)
d, info = columns.solve_exact(idx, Y, 2, verbose=True, **kw)
print(f"[{time.time()-t0:7.1f}s] END n {n} seed {seed} tree start {mode}: design {info['objective_value']:.6f} bound "
      f"{info.get('dual_bound')} gap {info.get('mip_gap')} status {info.get('status')} start {info.get('search_start')} "
      f"tree_start_upper {info.get('tree_start_upper')} total {time.time()-t0:.1f}s", flush=True)
