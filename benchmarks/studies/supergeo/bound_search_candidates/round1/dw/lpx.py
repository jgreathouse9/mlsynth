import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
def lp_primal(inst, cap=None):
    """Root LP primal over the groups of smallest reduced cost (exploration only, not part of a bound)."""
    n = inst.n
    cap = cap or 60 * n
    cols = np.argpartition(inst.reduced_costs, cap)[:cap]
    rows = inst.members[cols]
    r, c = np.nonzero(rows >= 0)
    A = sp.csr_matrix((np.ones(r.size), (rows[r, c], r)), shape=(n, cols.size))
    sc = 1.0 / np.abs(inst.cost[cols]).max()
    res = linprog(inst.cost[cols] * sc, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size)), b_ub=[-float(inst.k)], bounds=(0, 1), method='highs')
    return cols, res.x, res.fun / sc
def dense_S(inst, s, cols, x, seed_unit=None):
    """Greedy: grow S to maximise LP weight of support groups with >= 2 members in S."""
    n = inst.n
    Wm = np.zeros((n, n))
    for g, xv in zip(cols, x):
        if xv <= 1e-9: continue
        m = inst.members[g]; m = m[m >= 0]
        for a in m:
            for b in m:
                if a != b: Wm[a, b] += xv
    S = [int(np.argmax(Wm.sum(1))) if seed_unit is None else seed_unit]
    while len(S) < s:
        sc = Wm[:, S].sum(1); sc[S] = -1
        S.append(int(np.argmax(sc)))
    return np.array(S)


def soft_S(inst, s, cols, x, M=None, frac=0.5):
    """Greedy dense S over co-membership weighted by LP support plus near-zero reduced-cost groups."""
    n = inst.n
    M = M or 100 * n
    idx = np.argpartition(inst.reduced_costs, M)[:M]
    rc = np.maximum(inst.reduced_costs[idx], 0)
    tau = np.median(rc) + 1e-300
    wt = np.exp(-rc / tau)
    Wm = np.zeros((n, n))
    def add(g, xv):
        m = inst.members[g]; m = m[m >= 0]
        for a in m:
            for b in m:
                if a != b: Wm[a, b] += xv
    for g, xv in zip(cols, x):
        if xv > 1e-9: add(g, xv)
    tot = Wm.sum()
    W2 = np.zeros((n, n)); Wm, W2 = W2, Wm
    for g, xv in zip(idx, wt): add(g, xv)
    Wm = W2 / max(tot, 1e-300) + frac * Wm / max(Wm.sum(), 1e-300)
    S = [int(np.argmax(Wm.sum(1)))]
    while len(S) < s:
        sc = Wm[:, S].sum(1); sc[S] = -1
        S.append(int(np.argmax(sc)))
    return np.array(S)
