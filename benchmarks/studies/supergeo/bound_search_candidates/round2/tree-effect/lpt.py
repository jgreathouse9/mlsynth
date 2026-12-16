import time
from types import SimpleNamespace
from common import *
import leaves as LV, shape_disjunction2 as SD
import scipy.sparse as sp
from scipy.optimize import linprog
for arm in ('seasonal:36:rw:3', 'geolift:15'):
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]
    base = columns._down(Fraction(root.bound) + Fraction(float(root.sigma)))
    keep = np.flatnonzero(root.reduced_costs <= columns._up(columns._cutoff(z_from) - Fraction(base)))
    for rep in range(3):
        t = time.perf_counter()
        sub = SimpleNamespace(members=pool.members[keep], side_a=pool.side_a[keep], Q=Q, cost_lo=pool.cost_lo[keep], n=n, k=k+1, reduced_costs=root.reduced_costs[keep], root_bound=root.bound)
        P = SD._Pool(sub); P.cols = np.arange(keep.size)
        t1 = time.perf_counter()
        memb = P.members; rr, cc = np.nonzero(memb >= 0)
        A = sp.csr_matrix((np.ones(rr.size), (memb[rr, cc], rr)), shape=(n, keep.size))
        c = P.lo / P.lo.max()
        t2 = time.perf_counter()
        for meth in ('highs', 'highs-ds', 'highs-ipm'):
            ta = time.perf_counter()
            res = linprog(c, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, keep.size)), b_ub=[-float(k+1)], bounds=(0, 1), method=meth)
            print(arm, rep, meth, 'lp %.4f' % (time.perf_counter() - ta), res.status, end=' | ')
        t3 = time.perf_counter()
        print(arm, 'keep', keep.size, 'pool %.4f build %.4f' % (t1 - t, t2 - t1))
