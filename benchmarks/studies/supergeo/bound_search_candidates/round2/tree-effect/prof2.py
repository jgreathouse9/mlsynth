import sys, time
from common import *
import leaves as LV
import scipy.optimize as so
for arm in sys.argv[1:]:
    Y, Q, k, pool, root, z_from, rows_from = setup(arm)
    n = Y.shape[0]; UB = columns._up(z_from)
    acc = [0.0, 0]
    orig = LV.linprog
    def lp(*a, **kw):
        t = time.perf_counter(); r = orig(*a, **kw); acc[0] += time.perf_counter() - t; acc[1] += 1; return r
    LV.linprog = lp
    for rep in range(2):
        acc[:] = [0.0, 0]
        t = time.perf_counter(); P, lv, d = LV.disjunction(pool, root, n, k, Q, UB); tt = time.perf_counter() - t
        print(arm, 'total %.3f lp %.3f (%d calls)' % (tt, acc[0], acc[1]), flush=True)
    LV.linprog = orig
