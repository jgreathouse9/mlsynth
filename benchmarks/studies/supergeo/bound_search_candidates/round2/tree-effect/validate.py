"""Every prototype proof against brute force on small panels at path scales 1, 1e-6 and 1e6, from the seed
partition's design (far above the optimum, so the trees work): the returned design's upper bound must lie in the
brute-force bracket [opt_lo, opt_up] and equal main's proof's cost bit for bit."""
import sys, time
from types import SimpleNamespace
from common import *
import leaves as LV
log = Log(os.path.join(HERE, 'validate.log'))
count = int(sys.argv[1]) if len(sys.argv) > 1 else 150
rng = np.random.default_rng(12345)
bad = 0; done = 0; acted = 0
for i in range(count):
    n = int(rng.integers(6, 13)); Q = int(rng.integers(2, 4)); kind = bs.KINDS[i % 4]
    mp = 1 if rng.random() < 0.7 else int(rng.integers(2, n // 2 + 1))
    seed = int(rng.integers(0, 2**31))
    Y0 = bs._panel(n, kind, seed)
    for scale in (1.0, 1e-6, 1e6):
        Y = Y0 * scale
        pool = columns.score_columns(np.arange(n), Y, Q)
        k = columns.min_groups(n, Q, mp)
        if not columns.feasible(n, Q, mp):
            continue
        root = columns.root_lp(pool, k)
        olo = bs._brute(pool.members, pool.cost_lo, n, k); oup = bs._brute(pool.members, pool.cost_up, n, k)
        # start: the seed partition if it has >= k groups, else every group design is found by main's tree from inf
        seedrows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)])
        if seedrows.size >= k:
            z0, r0 = columns._incumbent(pool, [seedrows])
        else:
            continue
        f = main_proof(pool, root, k, Q, z0, r0)
        zm = columns._incumbent(pool, [np.asarray(f['rows'], np.int64)])[0]
        o2 = LV.split2_proofs(pool, root, n, k, Q, z0, r0, None)
        try:
            P, lv, keep0, ds = LV.disjunction_restricted(pool, root, n, k, Q, z0)
            N = len(pool)
            lvf = LV.lift(lv, keep0, N)
            key_full = np.zeros(N, np.int64); key_full[keep0] = P.key
            Pf = SimpleNamespace(nkeys=P.nkeys, key=key_full, Qc=P.Qc)
            o3 = LV.leaf_proofs(Pf, pool, root, lvf, z0, r0, Q, budget='leaf')
            o4 = LV.leaf_proofs(Pf, pool, root, lvf, z0, r0, Q, budget='leaf_notable')
        except Exception as e:
            log('ERROR full', i, scale, type(e).__name__, e); bad += 1; continue
        done += 1
        if o2['nodes'] != f['nodes']:
            acted += 1
        for name, o in (('split2', o2), ('full', o3), ('full_notable', o4)):
            z = float(o['z'])
            ok = (o['status'] == 'proved' and f['search'] == 'proved' and o['z'] == zm and olo <= z <= oup)
            if not ok:
                bad += 1
                log('MISMATCH', name, i, n, Q, kind, mp, scale, 'z', z, 'main', float(zm), 'bracket', olo, oup, o['status'])
    if i % 10 == 9:
        log('progress', i + 1, 'checks', done, 'bad', bad, 'split2 acted', acted)
log('DONE instances', count, 'checks', done, 'bad', bad, 'split2 acted (nodes differ from main)', acted)
