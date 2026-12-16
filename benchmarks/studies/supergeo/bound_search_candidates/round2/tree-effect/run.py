import sys, time, json
from common import *
import leaves as LV
log = Log(os.path.join(HERE, 'run.log'))
arms = sys.argv[1].split(',') if len(sys.argv) > 1 else ARMS
variants = sys.argv[2].split(',') if len(sys.argv) > 2 else ['root', 'leaf', 'leaf_notable']
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
res_all = {}
for arm in arms:
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]
    UB = columns._up(z_from)
    P, lv, dsec = LV.disjunction(pool, root, n, k, Q, UB)
    live = [l for l in lv if l['bound'] <= UB]
    disj = min(l['bound'] for l in lv)
    rootkeep = np.flatnonzero(root.reduced_costs <= columns._up(columns._cutoff(z_from) - Fraction(root.bound)))
    union = np.zeros(len(pool), bool)
    for l in lv:
        union[LV.survivors(P, l, z_from)] = True
    log(arm, 'n', n, 'Q', Q, 'k', k, 'L', root.bound, 'UB', UB, 'disj bound', disj,
        'leaves', len(lv), 'live', len(live), 'disj %.2fs' % dsec)
    log('  survivors root', rootkeep.size, 'union', int(union.sum()), 'union-not-in-root', int((union & ~np.isin(np.arange(len(pool)), rootkeep)).sum()),
        'sum over leaves', sum(LV.survivors(P, l, z_from).size for l in lv))
    for l in sorted(lv, key=lambda l: l['bound']):
        log('   leaf', l['kind'], l['g'], {int(a): int(b) for a, b in (l['val'] or {}).items() if b} if l['kind'] == 'vec' else '',
            'bound %.10g' % l['bound'], 'gapclosed-vs-UB %.3f' % ((l['bound'] - root.bound) / (UB - root.bound)),
            'surv', LV.survivors(P, l, z_from).size)
    r = dict(arm=arm, L=root.bound, UB=UB, disj=disj, root_surv=int(rootkeep.size), union=int(union.sum()),
             disj_seconds=dsec, live=len(live))
    # main, then variants, interleaved, reps times
    times = {'main': []}
    for v in variants: times[v] = []
    for rep in range(reps):
        f = main_proof(pool, root, k, Q, z_from, rows_from)
        zm = columns._incumbent(pool, [np.asarray(f['rows'], np.int64)])[0]
        times['main'].append(f['seconds'])
        r['main'] = dict(nodes=f['nodes'], work=f['work'], status=f['search'], z=float(zm))
        for v in variants:
            o = LV.leaf_proofs(P, pool, root, lv, z_from, rows_from, Q, budget=v, log=log if rep == 0 else None)
            times[v].append(o['seconds'])
            r[v] = dict(nodes=o['nodes'], work=o['work'], status=o['status'], z=float(o['z']),
                        same_opt=bool(o['z'] == zm))
    for key in times:
        r.setdefault(key, {})['seconds'] = sorted(times[key])
        log('  ', key, r[key])
    res_all[arm] = r
    json.dump(r, open(os.path.join(HERE, 'res_' + arm.replace(':', '_') + '.json'), 'w'), default=float, indent=1)
