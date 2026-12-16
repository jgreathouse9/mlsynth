import sys, time, numpy as np
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/bound_round2/combined')
from load import bs, bench
import dw as r1dw, lpx
arm = sys.argv[1]; f = open(sys.argv[2], 'w', buffering=1)
I = bench(arm)
s = min(I.n, {2: 20, 3: 17}.get(I.Q, 16))
cols, x, _ = lpx.lp_primal(I); S = lpx.dense_S(I, s, cols, x)
f.write('S %s\n' % sorted(S.tolist()))
r1dw.dw_bound(I, S, iters=200, alpha=0.5, time_limit=45, box=0.05, log=lambda it, v, b, lpv, t: f.write('it %d cur %.9g best %.9g lp %.9g %.1fs\n' % (it, v, b, lpv, t)))
