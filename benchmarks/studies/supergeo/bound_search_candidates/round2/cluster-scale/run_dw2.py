import sys, time, numpy as np
import load
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound/benchmarks/studies/supergeo/bound_search_candidates/round1/dw')
from dw import dw_bound
from lpx import lp_primal, dense_S
inst = load.get(sys.argv[1]); L = inst.root_bound
t = time.time(); cols, x, _ = lp_primal(inst); S = dense_S(inst, 20, cols, x); print('setup', time.time()-t, flush=True)
def lg(it, v, best, lpv, el): print(it, f'{(v-L)/L:.5f}L best {(best-L)/L:.5f}L master {(lpv-L)/L:.5f}L {el:.1f}s', flush=True)
best, _, _ = dw_bound(inst, S, iters=400, alpha=0.5, time_limit=float(sys.argv[2]), box=0.05, log=lg)
print('final', (best - L) / L, flush=True)
