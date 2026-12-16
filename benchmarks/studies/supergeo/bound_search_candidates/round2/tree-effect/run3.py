import sys, time, json
from common import *
import leaves as LV
log = Log(os.path.join(HERE, 'run3.log'))
arms = sys.argv[1].split(',') if len(sys.argv) > 1 else ARMS
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
for arm in arms:
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]; N = len(pool)
    sizes = (pool.members >= 0).sum(axis=1)
    UB = columns._up(z_from)
    T = {x: [] for x in ('main', 'split', 'rdisj', 'rleaf', 'runion')}
    R = {}
    for rep in range(reps):
        f = main_proof(pool, root, k, Q, z_from, rows_from)
        zm = columns._incumbent(pool, [np.asarray(f['rows'], np.int64)])[0]
        T['main'].append(f['seconds']); R['main'] = dict(nodes=f['nodes'], work=f['work'], kept=f['kept'])
        o = LV.split_proofs(pool, root, n, k, Q, z_from, rows_from, sizes)
        T['split'].append(o['seconds']); R['split'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'], per=o['per'])
        P, lv, keep0, ds = LV.disjunction_restricted(pool, root, n, k, Q, z_from)
        T['rdisj'].append(ds)
        lvf = LV.lift(lv, keep0, N)
        Pf = types_ = None
        key_full = np.zeros(N, np.int64); key_full[keep0] = P.key
        from types import SimpleNamespace
        Pf = SimpleNamespace(nkeys=P.nkeys, key=key_full, Qc=P.Qc)
        live = [l for l in lvf if l['bound'] <= UB]
        union = np.zeros(N, bool)
        for l in lvf:
            union[LV.survivors(Pf, l, z_from)] = True
        union &= np.isin(np.arange(N), keep0)
        R['rdisj'] = dict(leaves=len(lv), live=len(live), disj=min(l['bound'] for l in lv) if lv else None,
                          closed_vs_UB=(min(l['bound'] for l in lv) - root.bound) / (UB - root.bound) if lv else None,
                          root_surv=int(keep0.size), union=int(union.sum()),
                          sum_leaves=int(sum(np.intersect1d(LV.survivors(Pf, l, z_from), keep0).size for l in lvf)))
        o = LV.leaf_proofs(Pf, pool, root, lvf, z_from, rows_from, Q, budget='leaf')
        T['rleaf'].append(o['seconds']); R['rleaf'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'])
        o = LV.union_proof(Pf, pool, root, lvf, k, z_from, rows_from)
        T['runion'].append(o['seconds']); R['runion'] = dict(nodes=o['nodes'], work=o['work'], kept=o['kept'], same=bool(o['z'] == zm), st=o['status'])
    log(arm, 'L', root.bound, 'UB', UB)
    for x in T:
        log('  ', x, R[x], 'sec', ['%.4f' % s for s in sorted(T[x])])
