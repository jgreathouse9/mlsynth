import sys, time, json
from common import *
import leaves as LV
log = Log(os.path.join(HERE, 'run2.log'))
arms = sys.argv[1].split(',') if len(sys.argv) > 1 else ARMS
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
for arm in arms:
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]
    UB = columns._up(z_from)
    P, lv, dsec = LV.disjunction(pool, root, n, k, Q, UB)
    cl = LV.count_leaves(pool, root, n, k, Q, z_from)
    log(arm, 'sigma', root.sigma, 'L', root.bound, 'UB', UB, 'count leaves', [(g, round((Lg - root.bound) / (UB - root.bound), 4), kk.size) for g, Lg, kk in cl])
    T = {x: [] for x in ('main', 'count', 'union', 'leaf')}
    R = {}
    for rep in range(reps):
        f = main_proof(pool, root, k, Q, z_from, rows_from)
        zm = columns._incumbent(pool, [np.asarray(f['rows'], np.int64)])[0]
        T['main'].append(f['seconds']); R['main'] = dict(nodes=f['nodes'], work=f['work'], kept=f['kept'])
        o = LV.count_proofs(pool, root, n, k, Q, z_from, rows_from, log=log if rep == 0 else None)
        T['count'].append(o['seconds']); R['count'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'])
        o = LV.union_proof(P, pool, root, lv, k, z_from, rows_from)
        T['union'].append(o['seconds']); R['union'] = dict(nodes=o['nodes'], work=o['work'], kept=o['kept'], same=bool(o['z'] == zm), st=o['status'])
        o = LV.leaf_proofs(P, pool, root, lv, z_from, rows_from, Q, budget='leaf')
        T['leaf'].append(o['seconds']); R['leaf'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'])
    for x in T:
        log('  ', x, R[x], 'sec', ['%.4f' % s for s in sorted(T[x])])
    log('   disjunction seconds %.3f' % dsec)
