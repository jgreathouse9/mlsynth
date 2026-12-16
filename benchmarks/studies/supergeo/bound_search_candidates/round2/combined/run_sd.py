import sys, time, os
os.environ['SD_DEBUG']='1'
from load import bs, bench
import shape_disjunction2 as sd
for arm in sys.argv[1:]:
    I = bench(arm); t=time.time()
    b = sd.bound(I)
    print(arm, 'L', I.root_bound, 'bound', b, 'rel', (b-I.root_bound)/I.root_bound, '%.1fs'%(time.time()-t), flush=True)
