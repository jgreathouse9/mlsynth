import sys, time, json
from common import *
import leaves as LV
log = Log(os.path.join(HERE, 'final2.log'))
arms = sys.argv[1].split(',')
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PROBE = int(os.environ.get('PROBE', '0'))
log('PROBE', PROBE)
allres = {}
for arm in arms:
    t = time.perf_counter()
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]; N = len(pool)
    log(arm, 'setup %.1fs' % (time.perf_counter() - t), 'n', n, 'Q', Q, 'k', k, 'N', N, 'L', root.bound, 'UB', columns._up(z_from), 'sigma', root.sigma)
    T = {'main': [], 'split2': []}; R = {}
    for rep in range(reps):
        f = main_proof(pool, root, k, Q, z_from, rows_from)
        zm = columns._incumbent(pool, [np.asarray(f['rows'], np.int64)])[0]
        T['main'].append(f['seconds']); R['main'] = dict(nodes=f['nodes'], work=f['work'], kept=f['kept'], z=float(zm), st=f['search'])
        t = time.perf_counter()
        o = LV.split2_proofs(pool, root, n, k, Q, z_from, rows_from, None, probe=PROBE)
        T['split2'].append(time.perf_counter() - t)
        R['split2'] = dict(nodes=o['nodes'], work=o['work'], same=bool(o['z'] == zm), st=o['status'], per=o['per'], lp=o['lp_seconds'])
        log('   rep', rep, 'main %.4f split2 %.4f' % (T['main'][-1], T['split2'][-1]))
    for x in T:
        R[x]['sec_sorted'] = sorted(T[x]); R[x]['min'] = min(T[x]); R[x]['median'] = float(np.median(T[x]))
        log('  %-6s min %.4f med %.4f ratio(min) %.3f ratio(med) %.3f' % (x, R[x]['min'], R[x]['median'], R[x]['min'] / R['main']['min'], R[x]['median'] / R['main']['median']),
            {kk: v for kk, v in R[x].items() if kk not in ('sec_sorted', 'min', 'median')})
    allres[arm] = R
    json.dump(allres, open(os.path.join(HERE, 'final2_%s.json' % arms[0].replace(':', '_')), 'w'), default=float, indent=1)
