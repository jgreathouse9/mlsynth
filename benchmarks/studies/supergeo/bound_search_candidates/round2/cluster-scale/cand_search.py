"""Control candidate: the root-dual reduced-cost enumeration (every market's cover row kept, S = all).

cost(D) >= L + sum_{G in D} max(rc_G, 0) for every design D (rc the rigorous reduced-cost lower bounds and L the
rigorous Lagrangian bound at the same duals, which already holds every negative rc). The search proves
sum_{G in D} max(rc_G, 0) >= theta for every exact cover D, for theta on a growing schedule, under a time budget;
the bound is L + the largest theta proved. This is the proof's own tree restricted to paths below theta, a proof
strategy, kept as the control a relaxation has to beat per second.
"""
import os, sys, time, math
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from rsearch2 import Searcher2

BUDGET = float(os.environ.get('CAND_TIME', '40'))


def _down(F):
    f = float(F)
    return f if Fraction(f) <= F else math.nextafter(f, -math.inf)


def bound(inst):
    L = float(inst.root_bound)
    try:
        return max(L, _bound(inst, L))
    except Exception:
        return L


def _bound(inst, L):
    n = inst.n
    if n > 128 or not math.isfinite(L):
        return L
    t0 = time.perf_counter()
    rcp = np.maximum(np.asarray(inst.reduced_costs, float), 0.0)
    N = rcp.size
    r = min(N - 1, int(os.environ.get('CAND_LIST', '3000')) * n)
    cap = float(np.partition(rcp, r)[r])          # theta never passes cap, so the list holds every rc+ < theta
    sel = np.flatnonzero(rcp < cap)
    pos = rcp[rcp > 0]
    if pos.size == 0 or cap <= 0:
        return L
    theta = float(np.partition(pos, min(pos.size - 1, n))[min(pos.size - 1, n)])
    mem = np.asarray(inst.members[sel], np.int64)
    S = Searcher2(mem, rcp[sel], n, min(2 * inst.Q, n), memo_log2=23)
    proved = 0.0
    last = 0.0
    rate = None
    while theta <= cap:
        el = time.perf_counter() - t0
        if el + 3.5 * last > BUDGET:
            break
        t = time.perf_counter()
        left = BUDGET - el
        limit = 10**12 if rate is None else max(1000, int(rate * left))   # a hard cap: a stopped search is False
        ok, nd = S.prove(theta, limit)
        last = time.perf_counter() - t
        if last > 0.05:
            rate = nd / last
        if not ok:
            break
        proved = theta
        theta *= 1.15
    return _down(Fraction(L) + Fraction(proved))
