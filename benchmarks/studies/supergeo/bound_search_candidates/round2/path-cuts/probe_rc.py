from common import *
for arm in sys.argv[1:]:
    t=time.time(); inst = bench(arm)
    rc = inst.reduced_costs; L = inst.root_bound; gap = inst.opt_up - L
    log(arm, 'n', inst.n, 'k', inst.k, 'N', rc.size, 'L', L, 'gap', gap, 'gap%', gap/inst.opt_up, 'load', round(time.time()-t,1))
    log('  negsum', np.minimum(rc,0).sum(), 'sigma', inst.sigma)
    for f in [1e-9, 1e-3, 0.01, 0.03, 0.1, 0.3, 1.0]:
        log('  rc < %.3g*gap: %d groups' % (f, (rc < f*gap).sum()))
