import time, numpy as np
from load import bs, bench
for arm in bs.BENCH:
    t=time.time(); I = bench(arm)
    print(arm, 'n',I.n,'Q',I.Q,'k',I.k,'N',len(I.cost),'L',I.root_bound, 'maxcost', I.cost.max(), '%.1fs'%(time.time()-t), flush=True)
