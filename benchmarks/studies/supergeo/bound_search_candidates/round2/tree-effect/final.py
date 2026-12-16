import sys, time, json
from types import SimpleNamespace
from common import *
import leaves as LV
log = Log(os.path.join(HERE, 'final.log'))
arms = sys.argv[1].split(',') if len(sys.argv) > 1 else ARMS
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
allres = {}
for arm in arms:
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]; N = len(pool)
    UB = columns._up(z_from)
    T = {x: [] for x in ('main', 'split', 'split2', 'full')}
    R = {}
    for rep in range(reps):
        f = main_proof(pool, root, k, Q, z_from, rows_from)
        zm = columns._incumbent(pool, [np.asarray(f['rows'], np.int64)])[0]
        T['main'].append(f['seconds']); R['main'] = dict(nodes=f['nodes'], work=f['work'], kept=f['kept'], z=float(zm))
        t = time.perf_counter()
        sizes = (pool.members >= 0).sum(axis=1)
        o = LV.split_proofs(pool, root, n, k, Q, z_from, rows_from, sizes)
        T['split'].append(time.perf_counter() - t); R['split'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'], per=o['per'])
        t = time.perf_counter()
        sizes = (pool.members >= 0).sum(axis=1)
        o = LV.split2_proofs(pool, root, n, k, Q, z_from, rows_from, sizes)
        T['split2'].append(time.perf_counter() - t); R['split2'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'], per=o['per'], lp=o['lp_seconds'])
        t = time.perf_counter()
        P, lv, keep0, ds = LV.disjunction_restricted(pool, root, n, k, Q, z_from)
        lvf = LV.lift(lv, keep0, N)
        key_full = np.zeros(N, np.int64); key_full[keep0] = P.key
        Pf = SimpleNamespace(nkeys=P.nkeys, key=key_full, Qc=P.Qc)
        o = LV.leaf_proofs(Pf, pool, root, lvf, z_from, rows_from, Q, budget='leaf')
        T['full'].append(time.perf_counter() - t)
        R['full'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'], disj_s=ds,
                         leaves=len(lv), live=sum(1 for l in lvf if l['bound'] <= UB),
                         kept=[p['kept'] for p in o['per']], fallbacks=sum(1 for l in lv if 'fallback' in l))
    log(arm, 'n', n, 'Q', Q, 'k', k, 'N', N, 'L', root.bound, 'UB', UB, 'sigma', root.sigma)
    for x in T:
        R[x]['sec_sorted'] = sorted(T[x]); R[x]['min'] = min(T[x]); R[x]['median'] = float(np.median(T[x]))
        log('  %-6s min %.4f med %.4f  ratio(min) %.3f ratio(med) %.3f' % (x, R[x]['min'], R[x]['median'], R[x]['min'] / R['main']['min'], R[x]['median'] / R['main']['median']),
            {kk: v for kk, v in R[x].items() if kk not in ('sec_sorted', 'min', 'median')})
    allres[arm] = R
    json.dump(allres, open(os.path.join(HERE, 'final.json'), 'w'), default=float, indent=1)
