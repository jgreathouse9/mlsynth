"""Prototype: S = every market, root duals. Search exact covers by groups of rc+ <= theta, prune by
acc + sum of per-market shares h_i(U) >= theta, memo on uncovered mask. Count nodes."""
import numpy as np, time, sys
from load import get
arm = sys.argv[1]; fr = [float(x) for x in sys.argv[2:]]
inst = get(arm); L = inst.root_bound; n = inst.n
rcp = np.maximum(inst.reduced_costs, 0.0)
log = open(f'proto1_{arm.replace(":","_")}.log', 'w', buffering=1)
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
for f in fr:
    theta = f * L
    sel = np.flatnonzero(rcp < theta)
    gm, gr, gsz = [], [], []
    for g in sel:
        row = inst.members[g]; row = row[row >= 0]
        m = 0
        for u in row: m |= 1 << int(u)
        gm.append(m); gr.append(float(rcp[g])); gsz.append(row.size)
    by = [[] for _ in range(n)]
    for j in np.argsort(gr):
        m = gm[j]
        for u in range(n):
            if m >> u & 1: by[u].append(j)
    memo = {}
    nodes = [0]
    best = [theta]
    full = (1 << n) - 1
    def search(U, acc):
        # returns lower bound on completion cost of U (exact if < budget)
        nodes[0] += 1
        if U == 0: return 0.0
        budget = best[0] - acc
        lb = memo.get(U)
        if lb is not None and lb >= budget: return lb
        # shares and branching market
        hs = 0.0; bi = -1; bc = 10**9; feas_i = None
        x = U
        while x:
            b = x & -x; i = b.bit_length() - 1; x ^= b
            h = theta; cnt = 0; fl = []
            for j in by[i]:
                if gm[j] & ~U: continue
                if gr[j] >= budget: break
                cnt += 1; fl.append(j)
                v = gr[j] / gsz[j]
                if v < h: h = v
            if cnt == 0:
                memo[U] = max(memo.get(U, 0.0), budget); return budget
            hs += min(h, theta / 4)
            if cnt < bc: bc, bi, feas_i = cnt, i, fl
        if hs >= budget:
            memo[U] = max(memo.get(U, 0.0), hs); return hs
        res = np.inf
        for j in feas_i:
            if gr[j] >= best[0] - acc: break
            v = gr[j] + search(U & ~gm[j], acc + gr[j])
            if v < res: res = v
            if acc + v < best[0]: best[0] = acc + v
        out = max(res, best[0] - acc) if res >= best[0] - acc else res
        memo[U] = max(memo.get(U, 0.0), min(out, res))
        return res
    t = time.time()
    v = search(full, 0.0)
    P(f'{arm} theta={f}L groups={len(sel)} nodes={nodes[0]} memo={len(memo)} best={best[0]/L:.5f}L found={best[0]<theta} {time.time()-t:.2f}s')
