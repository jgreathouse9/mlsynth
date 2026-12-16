"""(a) at the root duals: markets partitioned into m disjoint clusters; each group's rc+ split over the clusters it
meets in proportion to its members there (any split with shares summing to rc+ is valid: cost(D) >= L +
sum_j sum_{G in D} share_j(G), and the groups of D meeting cluster j have traces partitioning it). Each cluster's
least trace cover is searched with a cutoff; the bound is L + sum of the proved thetas. 20 s per cluster."""
import numpy as np, time, sys
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound/benchmarks/studies/supergeo/bound_search_candidates/round1/dw')
import load
from rsearch2 import Searcher2
from lpx import lp_primal
arm = sys.argv[1]; m = int(sys.argv[2]); tper = float(sys.argv[3])
inst = load.get(arm); L = inst.root_bound; n = inst.n
log = open('clusters_a.log', 'a', buffering=1)
def P(s): print(s, flush=True); log.write(s + '\n')
rcp = np.maximum(inst.reduced_costs, 0.0)
cols, x, _ = lp_primal(inst)
Wm = np.zeros((n, n))
for g, xv in zip(cols, x):
    if xv > 1e-9:
        mm = inst.members[g]; mm = mm[mm >= 0]
        for a in mm:
            for b in mm:
                if a != b: Wm[a, b] += xv
left = list(range(n)); clusters = []
size = int(np.ceil(n / m))
while left:
    sub = np.array(left)
    S = [int(sub[np.argmax(Wm[np.ix_(sub, sub)].sum(1))])]
    while len(S) < min(size, len(left)):
        cand = [u for u in left if u not in S]
        sc = Wm[np.ix_(cand, S)].sum(1); S.append(int(cand[int(np.argmax(sc))]))
    clusters.append(np.array(S)); left = [u for u in left if u not in S]
r = min(rcp.size - 1, 300 * n); cap = float(np.partition(rcp, r)[r])
sel = np.flatnonzero(rcp < cap)
mem = inst.members[sel]; gsz = (mem >= 0).sum(1)
tot = 0.0
for j, S in enumerate(clusters):
    pos = np.full(n + 1, -1, np.int64); pos[S] = np.arange(S.size)
    mp = pos[np.where(mem >= 0, mem, n)]
    inS = (mp >= 0).sum(1)
    w = rcp[sel] * inS / gsz
    w = np.maximum(w * (1 - 2.0**-50), 0.0)   # exploration: rounded toward zero
    Sr = Searcher2(mp, w, S.size, 2 * inst.Q)
    t0 = time.time(); theta = 1e-4 * L; proved = 0; last = 0
    while time.time() - t0 + 3.5 * last < tper:
        t = time.time(); ok, nd = Sr.prove(theta, 10**12); last = time.time() - t
        if not ok: break
        proved = theta; theta *= 1.15
    tot += proved
    P(f'{arm} m={m} cluster {j} |S|={S.size} proved {proved/L:.5f}L nodes {Sr.nodes} {time.time()-t0:.1f}s')
P(f'{arm} m={m} total gain {tot/L:.5f}L')
