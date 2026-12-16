import sys, time, os
import comb
from load import bs, bench
comb.LOG = open(sys.argv[1], 'w', buffering=1)
comb.BUDGET = float(sys.argv[2])
for arm in sys.argv[3:]:
    I = bench(arm); t=time.time()
    comb.log('ARM', arm, 'L', I.root_bound)
    b = comb.bound(I)
    comb.log('RESULT', arm, 'L', I.root_bound, 'bound', b, 'rel', (b-I.root_bound)/abs(I.root_bound), '%.1fs'%(time.time()-t))
