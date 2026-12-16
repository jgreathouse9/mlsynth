"""Control on any arm (n <= 128): S = all at root duals, cutoff search; also partial S."""
import numpy as np, time, sys, pickle
import load
from rsearch2 import Searcher2
path = sys.argv[1]; tmax = float(sys.argv[2]); s_arg = int(sys.argv[3]) if len(sys.argv) > 3 else 0
inst = pickle.load(open(path, 'rb')) if path.endswith('.pkl') else __import__('load').get(path)
L = inst.root_bound; n = inst.n
log = open('ctl2.log', 'a', buffering=1)
def P(s): print(s, flush=True); log.write(s + '\n')
rcp = np.maximum(inst.reduced_costs, 0.0)
t0 = time.time()
r = min(rcp.size - 1, 300 * n); cap = float(np.partition(rcp, r)[r])
sel = np.flatnonzero(rcp < cap)
if s_arg and s_arg < n:
    sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound/benchmarks/studies/supergeo/bound_search_candidates/round1/dw')
    from lpx import lp_primal, dense_S
    cols, x, _ = lp_primal(inst); S = dense_S(inst, s_arg, cols, x)
else:
    S = np.arange(n)
pos = np.full(n + 1, -1, np.int64); pos[S] = np.arange(S.size)
mp = pos[np.where(inst.members[sel] >= 0, inst.members[sel], n)]
Sr = Searcher2(mp, rcp[sel], S.size, 2 * inst.Q)
P(f'{inst.name} s={S.size} setup {time.time()-t0:.2f}s traces {Sr.ntraces} cap {cap/L:.4f}L')
theta = 0.002 * L; proved = 0.0; last = 0
while theta <= cap and time.time() - t0 + 3.5 * last < tmax:
    t = time.time(); ok, nd = Sr.prove(theta, 10**12); last = time.time() - t
    P(f'  theta={theta/L:.4f}L ok={ok} nodes={nd} {last:.2f}s total {time.time()-t0:.1f}s')
    if not ok: break
    proved = theta; theta *= 1.15
P(f'{inst.name} s={S.size} proved theta={proved/L:.4f}L bound={L+proved} L={L} {time.time()-t0:.1f}s')
