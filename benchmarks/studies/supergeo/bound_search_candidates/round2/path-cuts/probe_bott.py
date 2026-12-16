from common import *
from dfs import solve
for arm in sys.argv[1:]:
    inst = bench(arm)
    rc = inst.reduced_costs; L = inst.root_bound; gap = inst.opt_up - L
    rcp = np.maximum(rc, 0.0)
    log(arm, 'gap', gap)
    for f in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        tau = f * gap
        F = np.flatnonzero(rcp < tau)
        gm = masks(inst.members[F]); sz = (inst.members[F] >= 0).sum(1).astype(np.float64)
        t = time.time()
        v, nodes = solve(gm, rcp[F], sz, inst.n, inst.k, max(inst.sigma, 0.0), 2 * inst.Q, tau, 50_000_000)
        log('  tau=%.2f gap |F|=%d  min(tau,OPT_F)=%.4g (%.1f%% of gap) nodes=%d  %.2fs' % (f, F.size, v, 100*v/gap, nodes, time.time()-t))
        if v < 0 or time.time() - t > 60: break
