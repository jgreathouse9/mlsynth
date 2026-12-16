import time
from types import SimpleNamespace
from common import *
import leaves as LV, shape_disjunction2 as SD
for arm in ('seasonal:36:rw:3', 'geolift:15', 'geolift:5', 'seasonal:60:rw'):
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]
    base = columns._down(Fraction(root.bound) + Fraction(float(root.sigma)))
    keep = np.flatnonzero(root.reduced_costs <= columns._up(columns._cutoff(z_from) - Fraction(base)))
    sub = SimpleNamespace(members=pool.members[keep], side_a=pool.side_a[keep], Q=Q, cost_lo=pool.cost_lo[keep], n=n, k=k+1, reduced_costs=root.reduced_costs[keep], root_bound=root.bound)
    P = SD._Pool(sub)
    for M, rounds in ((keep.size, 1), (400, 4), (800, 3), (1500, 3)):
        rc = root.reduced_costs[keep]
        P.cols = np.sort(np.argpartition(rc, min(M, rc.size) - 1)[:min(M, rc.size)])
        t = time.perf_counter()
        b, pi, lam, sig, rct = LV.leaf_duals(P, 'tail', k + 1, rounds=rounds, add=max(200, M // 2))
        print(arm, 'cols', M, 'rounds', rounds, 'sec %.4f' % (time.perf_counter() - t), 'bound', b, 'UB', columns._up(z_from), 'dead', b > columns._up(z_from), flush=True)
