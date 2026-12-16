import numpy as np, time
from load import get
for arm in ['seasonal:60:rw','seasonal:60:ar1','seasonal:40:rw:3','seasonal:40:rw']:
    t=time.time(); inst=get(arm)
    rc=np.maximum(inst.reduced_costs,0); L=inst.root_bound
    print(arm, 'n',inst.n,'Q',inst.Q,'k',inst.k,'N',len(rc),'L',L, 'neg', inst.reduced_costs[inst.reduced_costs<0].sum(), f'{time.time()-t:.1f}s', flush=True)
    for f in [0.001,0.002,0.005,0.01,0.02,0.05,0.1]:
        c=np.sum(rc<=f*L); print(f'  rc<= {f} L: {c} groups, {c/inst.n:.1f}/market', flush=True)
