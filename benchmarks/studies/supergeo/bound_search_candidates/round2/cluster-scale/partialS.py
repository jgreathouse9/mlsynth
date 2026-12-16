"""(d) at the root duals: keep the cover rows of a dense S (|S| = s), traces weighted by min rc+ over the groups
that project to them, searched with a cutoff. Bound L + theta. Measures proved theta against s, 20 s each."""
import numpy as np, time, sys
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound/benchmarks/studies/supergeo/bound_search_candidates/round1/dw')
from load import get
from rsearch import Searcher
from lpx import lp_primal, dense_S
arm = sys.argv[1]; sizes = [int(x) for x in sys.argv[2:]]
inst = get(arm); L = inst.root_bound; n = inst.n
log = open(f'partialS_{arm.replace(":","_")}.log', 'a', buffering=1)
def P(s): print(s, flush=True); log.write(s + '\n')
rcp = np.maximum(inst.reduced_costs, 0.0)
cols, x, _ = lp_primal(inst)
cap = 0.2 * L
sel = np.flatnonzero(rcp < cap)
for s in sizes:
    S = dense_S(inst, s, cols, x) if s < n else np.arange(n)
    pos = np.full(n, -1, np.int64); pos[S] = np.arange(s)
    mem = inst.members[sel]
    tm = np.zeros(sel.size, np.uint64)
    for c in range(mem.shape[1]):
        v = mem[:, c]; ok = v >= 0
        p = np.where(ok, pos[np.maximum(v, 0)], -1); ok2 = p >= 0
        tm[ok2] |= (np.uint64(1) << p[ok2].astype(np.uint64))
    keep = tm != 0
    tmk, wk = tm[keep], rcp[sel][keep]
    o = np.lexsort((wk, tmk)); tmk, wk = tmk[o], wk[o]
    first = np.ones(tmk.size, bool); first[1:] = tmk[1:] != tmk[:-1]
    tmk, wk = tmk[first], wk[first]
    sz = np.zeros(tmk.size, np.int64)
    for i in range(s): sz += ((tmk >> np.uint64(i)) & np.uint64(1)).astype(np.int64)
    Sr = Searcher(tmk, wk, s, 2 * inst.Q)
    t0 = time.time(); theta = 0.002 * L; proved = 0; last = 0
    while theta <= cap and time.time() - t0 + 3.5 * last < 20:
        t = time.time(); ok, nd = Sr.prove(theta, 10**12); last = time.time() - t
        if not ok: break
        proved = theta; theta *= 1.15
    P(f'{arm} s={s} traces={tmk.size} singletons<={np.sort(wk[sz==1])[:3]/L if (sz==1).any() else None} proved={proved/L:.4f}L nodes={Sr.nodes} {time.time()-t0:.1f}s')
