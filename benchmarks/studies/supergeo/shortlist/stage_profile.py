"""Where solve_exact's time goes with the estimator's default budgets: its verbose log, each line stamped."""
import os, sys, time, logging, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, make_seasonal_sales_panel, prepare_pangeo_inputs
n = int(sys.argv[1]); t0 = time.time()
class H(logging.Handler):
    def emit(self, r):
        print(f"[{time.time() - t0:7.1f}s] {r.name.split('.')[-1]}: {r.getMessage()[:230]}", flush=True)
lg = logging.getLogger("mlsynth.utils.pangeo_helpers"); lg.setLevel(logging.INFO); lg.addHandler(H()); lg.propagate = False
warnings.simplefilter("ignore")
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
f = config.PANGEOConfig.model_fields
kw = {k: f[k].default for k in ("search_node_limit", "popmusic_node_limit", "certify_node_limit") if k in f}
print("budgets", kw, flush=True)
d, info = columns.solve_exact(idx, Y, 2, verbose=True, **kw)
print(f"[{time.time() - t0:7.1f}s] done: cost {info['objective_value']:.6f} bound {info.get('dual_bound')} gap {info.get('mip_gap')}")
