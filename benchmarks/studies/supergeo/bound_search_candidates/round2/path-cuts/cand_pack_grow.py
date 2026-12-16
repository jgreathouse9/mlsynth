"""Candidate: the closure of the packing (stable-set) inequalities over the cheapest groups, as a Lagrangian bound.

Validity. Let F be any set of groups (here the nF of least root reduced cost; any choice is valid). For any duals
pi (free) and sigma >= 0, and any design D (an exact cover by pool groups with |D| >= k),
    c(D) >= sum_{g in D} clo_g = sum pi + sigma |D| + sum_{g in D} rc_g
         >= sum pi + sigma k + sum_{g in D cap F} rc_g + sum_{g in D minus F} rc_g
         >= sum pi + sigma k + minpack_F(rc) + sum_{g not in F} min(rc_g, 0),
with rc_g = clo_g - pi(g) - sigma, because D cap F is a set of pairwise disjoint groups of F (a packing) and every
term of the last sum is at most 0. minpack_F(w) is the least sum of w over packings of F (the empty one gives 0).
So the bound holds at every (pi, sigma) and the multiplier search (Dantzig-Wolfe over packing columns of F and
single groups outside F, HiGHS) needs no rigour. Its optimum over (pi, sigma) is the LP over every group with
x restricted to F lying in conv(packings of F), i.e. the column LP plus every valid packing inequality on F.

Rounding.
- rc_g: columns._rc_lower (cost_lo less duals, less Rump's bound on the sum): a lower bound on the exact reduced
  cost.
- On F the weights are moved down onto the dyadic grid h = 2^(E-45), E the exponent of max|rc| over F's negative
  groups; then every packing's sum (at most n/2 terms) is exact in doubles, and minpack2 returns the exact least
  grid sum (it prunes a subtree only when its float bound clears the incumbent by delta, far above that bound's
  rounding; pack2.py). Grid weights are below the rc's, so the value is below minpack_F(rc).
- The negative sum outside F carries Rump's bound; sum pi is fsum less u|s|; the total is formed in Fractions and
  rounded down (columns._down).
Failures (a solver error, a packing search over its node limit, n > 63) fall back to the root bound; the result is
max(root bound, best value found). Scale: HiGHS sees costs divided by max|cost|; nothing adds a constant.
"""
import sys, os, time, math
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from pack2 import minpack2

BUDGET = float(os.environ.get('PACK_BUDGET', '45'))
NODE_LIMIT = int(os.environ.get('PACK_NODES', '3000000'))
NF_ENV = os.environ.get('PACK_NF')


def _masks(members):
    m = np.zeros(members.shape[0], np.uint64)
    for p in range(members.shape[1]):
        col = members[:, p]; ok = col >= 0
        m[ok] |= (np.uint64(1) << col[ok].astype(np.uint64))
    return m


def _cover_u(gm, w, n):
    """u >= 0 with sum_{i in g} u_i >= -w_g (+ margin) for every negative g: the packing LP's dual, made feasible."""
    neg = np.flatnonzero(w < 0)
    u = np.zeros(n)
    if neg.size == 0:
        return u
    rows, cols = [], []
    for r, g in enumerate(neg):
        m = int(gm[g])
        for i in range(n):
            if (m >> i) & 1:
                rows.append(r); cols.append(i)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(neg.size, n))
    sc = float(np.abs(w[neg]).max())
    try:
        res = linprog(np.ones(n), A_ub=-A, b_ub=w[neg] / sc, bounds=(0, None), method='highs')
        if res.status == 0:
            u = np.maximum(res.x, 0.0) * sc
    except Exception:
        u = np.zeros(n)
    # repair: each negative group's cover, with a margin
    for g in neg:
        m = int(gm[g]); idx = [i for i in range(n) if (m >> i) & 1]
        s = sum(u[i] for i in idx)
        need = -w[g] * (1 + 1e-7) - s
        if need > -1e-9 * abs(w[g]):
            u[idx[0]] += max(need, 0.0) + 1e-7 * abs(w[g])
    return u


def bound(inst):
    L = float(inst.root_bound)
    try:
        v = _bound(inst)
    except Exception:
        return L
    if v is None or not math.isfinite(v):
        return L
    return max(L, v)


def _bound(inst):
    from mlsynth.utils.pangeo_helpers import columns
    T0 = time.perf_counter()
    n, k = int(inst.n), int(inst.k)
    if n > 63:
        return None
    members = np.ascontiguousarray(inst.members, dtype=np.int64)
    pool = columns.ColumnPool(np.arange(n), members, np.asarray(inst.cost, float), np.asarray(inst.side_a),
                              True, np.asarray(inst.cost_lo, float), np.asarray(inst.cost_up, float))
    N = members.shape[0]
    rc0 = np.asarray(inst.reduced_costs, float)
    nF = int(NF_ENV) if NF_ENV else (300 if inst.Q == 2 else 500)
    order = np.argsort(rc0, kind='stable')
    cost = np.asarray(inst.cost, float)
    cmax = float(np.abs(cost).max())
    if not (cmax > 0 and math.isfinite(cmax)):
        return None
    best = -math.inf
    packs = []
    outs = None
    while True:
        nF = min(nF, N)
        t_start = time.perf_counter()
        b, packs, outs, conv = _dw(inst, columns, pool, members, order, nF, cost, cmax, packs, outs, T0)
        best = max(best, b)
        el = time.perf_counter() - T0
        # grow F while the last round converged and its cost (about 4x per doubling) fits in the budget
        if not conv or nF >= N or el + 4.0 * (time.perf_counter() - t_start) > BUDGET:
            break
        nF *= 2
    return best


def _dw(inst, columns, pool, members, order, nF, cost, cmax, packs, outs, T0):
    n, k = int(inst.n), int(inst.k)
    N = members.shape[0]
    F = np.sort(order[:nF])
    inF = np.zeros(N, bool); inF[F] = True
    gmF = _masks(members[F]); szF = (members[F] >= 0).sum(1).astype(np.float64)
    scale = 1.0 / cmax
    bigM = 10.0 * float(np.abs(inst.cost_up).max())
    if outs is None:
        outs = [int(g) for g in order[nF:nF + 50 * n]]
    else:
        outs = [g for g in outs if not inF[g]]
    inouts = np.zeros(N, bool); inouts[outs] = True
    best = -math.inf
    gam = columns._gamma
    conv = False
    for it in range(1000):
        # master
        rows, cidx, cc, cnt = [], [], [], []
        col = 0
        for (m, c, ng) in packs:
            for i in range(n):
                if (m >> i) & 1:
                    rows.append(i); cidx.append(col)
            cc.append(c); cnt.append(ng); col += 1
        npk = col
        sub = members[outs]
        r_, c_ = np.nonzero(sub >= 0)
        rows += list(sub[r_, c_]); cidx += list(r_ + col)
        cc += list(cost[outs]); cnt += [1] * len(outs); col += len(outs)
        rows += list(range(n)); cidx += list(range(col, col + n)); cc += [bigM] * n; cnt += [0] * n; col += n
        Aeq = sp.csr_matrix((np.ones(len(rows)), (rows, cidx)), shape=(n, col))
        Aub = sp.vstack([sp.csr_matrix(-np.asarray(cnt, float)[None, :]),
                         sp.csr_matrix((np.ones(npk), (np.zeros(npk, int), np.arange(npk))), shape=(1, col))])
        res = linprog(np.asarray(cc) * scale, A_eq=Aeq, b_eq=np.ones(n), A_ub=Aub, b_ub=[-float(k), 1.0],
                      bounds=(0, None), method='highs')
        if res.status != 0:
            break
        pi = np.asarray(res.eqlin.marginals, float) / scale
        sigma = max(-float(res.ineqlin.marginals[0]) / scale, 0.0)
        rho = -float(res.ineqlin.marginals[1]) / scale
        if not (np.all(np.isfinite(pi)) and math.isfinite(sigma)):
            break
        rc = columns._rc_lower(pool, pi, sigma)
        wF = rc[F].copy()
        negF = wF < 0
        val = None
        if negF.any():
            E = math.frexp(float(np.abs(wF[negF]).max()))[1]
            h = math.ldexp(1.0, E - 45)
            wg = np.where(negF, np.floor(wF / h) * h, 1.0)
            u = _cover_u(gmF, wg, n)
            delta = max(math.ldexp(1.0, E - 30), math.ldexp(float(u.sum()) + float(np.abs(wg[negF]).sum()), -40))
            v, nodes, sel = minpack2(gmF, wg, szF, u, n, delta, NODE_LIMIT)
            if v <= 0:
                val = v
        else:
            v, sel, val = 0.0, np.full(n, -1), 0.0
        if val is not None:
            out_neg = np.minimum(rc[~inF], 0.0)
            s2 = float(out_neg.sum()); m2 = max(out_neg.size, 1)
            e2 = (gam(m2) * float(np.abs(out_neg).sum()) + columns._ETA) * (1.0 + gam(m2)) + columns._ETA
            s1 = math.fsum(float(x) for x in pi)
            Lf = (Fraction(s1) - abs(Fraction(s1)) * Fraction(columns._U) + Fraction(sigma) * k + Fraction(val)
                  + Fraction(s2) - Fraction(e2))
            best = max(best, columns._down(Lf))
        if time.perf_counter() - T0 > BUDGET or val is None:
            break
        added = 0
        if val is not None and val + rho < -1e-9 * max(abs(res.fun) / scale, 1e-300):
            chosen = [int(F[g]) for g in sel if g >= 0]
            if chosen:
                m = 0
                for g in chosen:
                    for p in members[g]:
                        if p >= 0:
                            m |= 1 << int(p)
                packs.append((m, float(cost[chosen].sum()), len(chosen))); added += 1
        cand = np.flatnonzero((rc < 0) & ~inF & ~inouts)
        if cand.size:
            cand = cand[np.argsort(rc[cand])[:5 * n]]
            outs += [int(g) for g in cand]; inouts[cand] = True; added += cand.size
        if added == 0:
            conv = True
            break
    return best, packs, outs, conv
