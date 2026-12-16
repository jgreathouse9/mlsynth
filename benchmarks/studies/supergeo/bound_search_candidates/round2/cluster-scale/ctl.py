"""Control: S = every market at the root duals (the proof's own reduced-cost enumeration)."""
import numpy as np, time, sys
from load import get
from rsearch import Searcher
arm = sys.argv[1]; tmax = float(sys.argv[2]) if len(sys.argv) > 2 else 60
inst = get(arm); L = inst.root_bound; n = inst.n
log = open(f'ctl_{arm.replace(":","_")}.log', 'a', buffering=1)
def P(s): print(s, flush=True); log.write(s + '\n')
rcp = np.maximum(inst.reduced_costs, 0.0)
t0 = time.time()
cap = 0.2 * L
sel = np.flatnonzero(rcp < cap)
mem = inst.members[sel]
tm = np.zeros(sel.size, np.uint64)
for c in range(mem.shape[1]):
    v = mem[:, c]; ok = v >= 0
    tm[ok] |= (np.uint64(1) << v[ok].astype(np.uint64))
S = Searcher(tm, rcp[sel], n, 2 * inst.Q)
P(f'{arm} setup {time.time()-t0:.2f}s groups {sel.size}')
theta = 0.002 * L; proved = 0.0
while time.time() - t0 < tmax and theta <= cap:
    t = time.time()
    ok, nd = S.prove(theta, 10**9)
    P(f'  theta={theta/L:.4f}L ok={ok} nodes={nd} {time.time()-t:.2f}s total {time.time()-t0:.1f}s')
    if not ok: break
    proved = theta; theta *= 1.15
P(f'{arm} proved theta={proved/L:.4f}L')
