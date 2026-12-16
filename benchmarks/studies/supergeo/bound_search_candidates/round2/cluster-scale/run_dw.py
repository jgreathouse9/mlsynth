import sys, time, pickle, numpy as np
import load
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound/benchmarks/studies/supergeo/bound_search_candidates/round1/dw')
import cand_dw
for p in sys.argv[1:]:
    inst = pickle.load(open(p, 'rb')) if p.endswith('.pkl') else load.get(p)
    t = time.time(); v = cand_dw.bound(inst)
    print(f'{inst.name} DW(s=20) bound-L = {(v-inst.root_bound)/inst.root_bound:.5f}L  {time.time()-t:.1f}s', flush=True)
