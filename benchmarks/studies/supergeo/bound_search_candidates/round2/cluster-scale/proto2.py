"""S = every market, root duals. f(U, b): min completion cost of U by groups of rc+ < theta if < b, else a LB >= b.
Prune with shares h_i(U). Memo: U -> (lb, exact)."""
import numpy as np, time, sys
from load import get
arm = sys.argv[1]; fr = [float(x) for x in sys.argv[2:]]
inst = get(arm); L = inst.root_bound; n = inst.n
rcp = np.maximum(inst.reduced_costs, 0.0)
log = open(f'proto2_{arm.replace(":","_")}.log', 'a', buffering=1)
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
for f in fr:
    theta = f * L
    sel = np.flatnonzero(rcp < theta)
    sel = sel[np.argsort(rcp[sel])]
    gm = []; gr = []; gsz = []
    for g in sel:
        row = inst.members[g]; row = row[row >= 0]
        m = 0
        for u in row: m |= 1 << int(u)
        gm.append(m); gr.append(float(rcp[g])); gsz.append(row.size)
    by = [[] for _ in range(n)]
    for j in range(len(gm)):
        for u in range(n):
            if gm[j] >> u & 1: by[u].append(j)
    memo = {}; nodes = [0]; choice = {}
    def f_(U, b):
        if U == 0: return 0.0
        e = memo.get(U)
        if e is not None:
            lb, ex = e
            if ex or lb >= b: return lb
        nodes[0] += 1
        hs = 0.0; bc = 10**9; feas_i = None
        x = U
        while x:
            bb = x & -x; i = bb.bit_length() - 1; x ^= bb
            h = theta / 4; fl = []
            for j in by[i]:
                if gm[j] & ~U: continue
                if gr[j] >= b: break
                fl.append(j)
                v = gr[j] / gsz[j]
                if v < h: h = v
            if not fl:
                memo[U] = (b, False); return b
            hs += h
            if len(fl) < bc: bc, feas_i = len(fl), fl
        if hs >= b:
            memo[U] = (hs, False); return hs
        res = np.inf; arg = -1
        for j in feas_i:
            bj = min(b, res) - gr[j]
            if bj <= 0: break
            c = f_(U & ~gm[j], bj)
            if c >= bj: continue
            v = gr[j] + c
            if v < res: res = v; arg = j
        if res < b:
            memo[U] = (res, True); choice[U] = arg; return res
        memo[U] = (b, False); return b
    arg_found = lambda U: U in choice
    t = time.time()
    full = (1 << n) - 1
    v = f_(full, theta)
    msg = f'{arm} theta={f}L groups={len(sel)} nodes={nodes[0]} memo={len(memo)} val={v/L:.5f}L found={arg_found(full)} {time.time()-t:.2f}s'
    if arg_found(full):
        U = full; des = []
        while U:
            if U not in choice:
                print('missing', bin(U).count('1'), memo.get(U)); break
            j = choice[U]; des.append(int(sel[j])); U &= ~gm[j]
        msg += f' design_rc={rcp[des].sum()/L:.5f}L cost={inst.cost[des].sum()} L={L} ng={len(des)}'
    P(msg)
