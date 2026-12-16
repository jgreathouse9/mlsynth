"""Closure of the cheap-group packing (stable-set) inequalities: LP over every group with x_F in conv(packings of F),
F = groups of root rc < tau. Dantzig-Wolfe: packing columns of F (priced exactly by pack.minpack) plus single groups
outside F (priced over the full pool). Rigorous Lagrangian at every master's duals:
  c(D) >= sum pi + sigma k + minpack_F(c_lo - pi(g) - sigma) + sum_{g not in F} min(0, rc_g)."""
from common import *
from pack import minpack
from dfs import solve
import scipy.sparse as sp
from scipy.optimize import linprog

def rc_all(inst, pi, sigma):
    pe = np.append(np.asarray(pi, float), 0.0)
    return inst.cost_lo - pe[inst.members].sum(1) - sigma

def run(arm, nF, iters=200, tlim=120):
    inst = bench(arm)
    n, k = inst.n, inst.k
    L = inst.root_bound
    rc0 = inst.reduced_costs
    order = np.argsort(rc0)
    F = np.sort(order[:nF])
    inF = np.zeros(rc0.size, bool); inF[F] = True
    tau = rc0[order[nF]]
    gmF = masks(inst.members[F]); szF = (inst.members[F] >= 0).sum(1).astype(float)
    sizes = (inst.members >= 0).sum(1)
    # threshold reference at this F
    vthr, nd = solve(gmF, np.maximum(rc0[F], 0), szF, n, k, max(inst.sigma, 0), 2*inst.Q, max(tau, 0), 50_000_000)
    log(f'{arm} |F|={nF} tau={tau:.4g} L={L:.6g} threshold bound L+min(tau,OPT_F)={L+vthr:.6g} (nodes {nd})')
    scale = 1.0 / max(np.abs(inst.cost).max(), 1e-300)
    bigM = 10.0 * max(float(np.abs(inst.cost_up).max()), 1e-300)
    packs = []   # list of (mask int, cost, ngroups)
    outs = list(np.flatnonzero((rc0 < np.quantile(rc0, min(1.0, 50*n/rc0.size))) & ~inF))
    best = L; t0 = time.time()
    for it in range(iters):
        cols_c = []; rows = []; cidx = []; cnt = []
        ncol = 0
        for (m, c, ng) in packs:
            for i in range(n):
                if (m >> i) & 1: rows.append(i); cidx.append(ncol)
            cols_c.append(c); cnt.append(ng); ncol += 1
        npk = ncol
        for g in outs:
            for p in inst.members[g]:
                if p >= 0: rows.append(p); cidx.append(ncol)
            cols_c.append(inst.cost[g]); cnt.append(1); ncol += 1
        for i in range(n):
            rows.append(i); cidx.append(ncol); cols_c.append(bigM); cnt.append(0); ncol += 1
        Aeq = sp.csr_matrix((np.ones(len(rows)), (rows, cidx)), shape=(n, ncol))
        Aub = sp.vstack([sp.csr_matrix(-np.array(cnt, float)[None, :]),
                         sp.csr_matrix((np.ones(npk), (np.zeros(npk, int), np.arange(npk))), shape=(1, ncol))])
        res = linprog(np.array(cols_c) * scale, A_eq=Aeq, b_eq=np.ones(n), A_ub=Aub, b_ub=[-k, 1.0],
                      bounds=(0, None), method='highs')
        if res.status != 0:
            log('master fail', res.message); break
        pi = res.eqlin.marginals / scale; sigma = max(-res.ineqlin.marginals[0] / scale, 0.0); rho = -res.ineqlin.marginals[1] / scale
        rc = rc_all(inst, pi, sigma)
        wF = rc[F]
        v, nodes, sel = minpack(gmF, wF, szF, n, 20_000_000)
        if v > 0:
            log('pack node limit'); break
        negout = np.minimum(rc[~inF], 0).sum()
        lag = math.fsum(pi) + sigma * k + v + negout
        best = max(best, lag)
        if it % 5 == 0 or it < 5:
            log(f'  it {it} master {res.fun/scale:.6g} lag {lag:.6g} best {best:.6g} packs {len(packs)} outs {len(outs)} '
                f'minpack {v:.3g} nodes {nodes} negF {(wF<0).sum()} rho {rho:.3g} {time.time()-t0:.1f}s')
        added = 0
        if v + rho < -1e-9 * max(1, abs(res.fun / scale)):
            chosen = [F[g] for g in sel if g >= 0]
            m = 0
            for g in chosen:
                for p in inst.members[g]:
                    if p >= 0: m |= 1 << int(p)
            packs.append((m, float(inst.cost[chosen].sum()), len(chosen))); added += 1
        cand = np.flatnonzero((rc < -1e-12) & ~inF)
        if cand.size:
            cand = cand[np.argsort(rc[cand])[:5*n]]
            have = set(outs); new = [g for g in cand if g not in have]
            outs += new; added += len(new)
        if added == 0 or time.time() - t0 > tlim:
            break
    log(f'{arm} |F|={nF} final: L={L:.6g} packing-closure best lag={best:.6g} (+{best-L:.4g}) threshold +{vthr:.4g} it={it} {time.time()-t0:.1f}s')
    return best

if __name__ == '__main__':
    arm = sys.argv[1]
    for nF in map(int, sys.argv[2:]):
        run(arm, nF)
