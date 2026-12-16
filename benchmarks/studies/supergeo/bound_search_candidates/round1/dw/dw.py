"""Dantzig-Wolfe column generation for the partial Lagrangian dual that keeps S's exact-cover rows.

Master: convex combination of S-cover patterns (sets of groups whose S-traces partition S) plus single groups
inside S^c; rows: convexity, S^c cover, cardinality. Pricing: the cover DP. The bound is evaluated rigorously
(lag.evalS) at the duals of each master, and the best is kept: a Lagrangian bound is valid at any multipliers.
"""
import sys, time
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/bound_round1/lagrangian-decomp')
import pk
from lag import evalS


def dw_bound(inst, S, iters=60, alpha=0.5, log=None, time_limit=None, pi0=None, sig0=None, box=0.2):
    n, k = inst.n, inst.k
    S = np.asarray(sorted(S), np.int64)
    Sc = np.setdiff1d(np.arange(n), S)
    posc = np.full(n, -1, np.int64); posc[Sc] = np.arange(Sc.size)
    m = Sc.size
    mem = inst.members
    posS = np.full(n, -1, np.int64); posS[S] = np.arange(S.size)
    tr = pk.traces_of(mem, posS)
    empty = np.flatnonzero(tr == 0)
    scale = 1.0 / max(1e-300, float(np.abs(inst.cost).max()))
    pat_cost, pat_cnt, pat_card = [], [], []      # pattern columns
    grp = []                                      # empty-trace group columns (indices)
    grp_set = set()
    pi = np.asarray(inst.pi if pi0 is None else pi0, float).copy(); sig = float(inst.sigma if sig0 is None else sig0)
    center_pi, center_sig = pi.copy(), sig
    best, bestpi, bestsig = -np.inf, pi.copy(), sig
    big = 10.0 * (np.abs(inst.cost).max() * n) * scale + 10.0
    t0 = time.perf_counter()
    for it in range(iters):
        ev_pi = pi; ev_sig = sig
        v, g, gs, ch = evalS(inst, S, ev_pi, ev_sig, True)
        if v > best:
            best, bestpi, bestsig = v, ev_pi.copy(), ev_sig
        # pattern from the DP: the chosen groups with nonempty trace
        chg = np.array([c for c in ch if tr[c] != 0], np.int64)
        cnt = np.zeros(m)
        for gi in chg:
            row = mem[gi]; row = row[row >= 0]
            for u in row:
                if posc[u] >= 0: cnt[posc[u]] += 1
        pat_cost.append(float(inst.cost[chg].sum()) * scale); pat_cnt.append(cnt); pat_card.append(chg.size)
        # empty-trace groups of negative reduced cost at these duals (most negative 5m)
        pad = np.append(ev_pi, 0.0)
        r = inst.cost[empty] - ev_sig - pad[mem[empty]].sum(1)
        cand = empty[np.argsort(r)[:5 * max(m, 1)]]
        for c in cand:
            if c not in grp_set and r[np.searchsorted(empty, c)] < 0:
                grp_set.add(int(c)); grp.append(int(c))
        # master
        P = len(pat_cost); G = len(grp)
        ncol = P + G + 2 * m + 1                  # artificials: +/- per S^c row, and convexity slack none
        c = np.zeros(ncol)
        c[:P] = pat_cost
        c[P:P + G] = inst.cost[grp] * scale if G else []
        delta = box * ((np.abs(center_pi[Sc]).mean() if m else 1.0) + 1e-300)
        c[P + G:P + G + m] = (center_pi[Sc] + delta) * scale       # s+ : dual pi_i <= center + delta
        c[P + G + m:P + G + 2 * m] = -(center_pi[Sc] - delta) * scale  # s- : dual pi_i >= center - delta
        c[-1] = big                                 # artificial for card row
        rows, cols, vals = [], [], []
        for j in range(P):
            rows.append(0); cols.append(j); vals.append(1.0)
            nz = np.flatnonzero(pat_cnt[j])
            rows += list(1 + nz); cols += [j] * nz.size; vals += list(pat_cnt[j][nz])
        for jj, gi in enumerate(grp):
            row = mem[gi]; row = row[row >= 0]
            for u in row:
                rows.append(1 + posc[u]); cols.append(P + jj); vals.append(1.0)
        for i in range(m):
            rows += [1 + i, 1 + i]; cols += [P + G + i, P + G + m + i]; vals += [1.0, -1.0]
        Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(1 + m, ncol))
        beq = np.ones(1 + m)
        aub = np.zeros(ncol); aub[:P] = -np.array(pat_card, float); aub[P:P + G] = -1.0; aub[-1] = -1.0
        res = linprog(c, A_eq=Aeq, b_eq=beq, A_ub=aub[None, :], b_ub=[-float(k)], bounds=(0, None), method='highs')
        if res.status != 0:
            break
        mu = res.eqlin.marginals / scale
        new_pi = ev_pi.copy(); new_pi[Sc] = mu[1:]
        new_sig = max(0.0, -res.ineqlin.marginals[0] / scale)
        lpv = res.fun / scale
        # smoothing toward the best (Wentges)
        hit = np.abs(new_pi[Sc] - center_pi[Sc]) >= 0.999 * delta
        center_pi, center_sig = bestpi.copy(), bestsig
        if m and hit.mean() > 0.2:
            box *= 1.5
        pi = alpha * bestpi + (1 - alpha) * new_pi
        sig = alpha * bestsig + (1 - alpha) * new_sig
        if log is not None:
            log(it, v, best, lpv, time.perf_counter() - t0)
        if lpv - best <= 1e-7 * abs(best):
            break
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
    return best, bestpi, bestsig
