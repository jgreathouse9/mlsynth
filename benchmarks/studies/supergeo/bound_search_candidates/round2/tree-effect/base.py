import sys, time
from common import *
log = Log(os.path.join(HERE, 'base.log'))
for arm in (sys.argv[1:] or ARMS):
    t = time.perf_counter()
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    log(arm, 'n', Y.shape[0], 'Q', Q, 'k', k, 'groups', len(pool), 'L', root.bound, 'UB', float(z_from), 'setup %.1fs' % (time.perf_counter()-t))
    keep = np.flatnonzero(root.reduced_costs <= columns._up(columns._cutoff(z_from) - Fraction(root.bound)))
    log('  root survivors', keep.size)
    for r in range(2):
        f = main_proof(pool, root, k, Q, z_from, rows_from)
        z = sum(Fraction(float(pool.cost_up[j])) for j in f['rows'])
        log('  main proof', f['search'], 'nodes', f['nodes'], 'work', f['work'], 'kept', f['kept'], '%.3fs' % f['seconds'], 'opt_up', float(z))
