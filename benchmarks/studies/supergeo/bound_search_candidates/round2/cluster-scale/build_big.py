import sys, os, pickle, time
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound')
import numpy as np
from benchmarks.studies.supergeo import bound_search as bs
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, prepare_pangeo_inputs
n = int(sys.argv[1]); fac = sys.argv[2]; Q = int(sys.argv[3])
t = time.time()
df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0, factor=fac)
inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
Y = np.asarray(inp.Y, dtype=float)[np.asarray(inp.arm_units["A"])][:, :42]
inst = bs._instance(f'seasonal:{n}:{fac}:{Q}', Y, Q, 1, opt=(float('nan'), float('nan')))  # no optimum: unscored
pickle.dump(inst, open(f'cache/big_{n}_{fac}_{Q}.pkl', 'wb'), protocol=4)
print(n, fac, Q, len(inst.cost), inst.root_bound, f'{time.time()-t:.1f}s', flush=True)
