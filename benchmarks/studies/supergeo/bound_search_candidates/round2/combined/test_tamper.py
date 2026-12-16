"""The checker must refuse tampered certificates, and its leaf values must match a pure-Python Fraction recomputation."""
import sys, copy, json, math, itertools
from fractions import Fraction
import numpy as np
import comb, checker
from load import bs
comb.BUDGET = 5.0
res = dict(instances=0, refused={}, accepted_bad={}, slow_mismatch=0, slow_checked=0)

def expect_fail(name, inst, cert):
    try:
        checker.check(inst, cert)
        res['accepted_bad'][name] = res['accepted_bad'].get(name, 0) + 1
    except AssertionError:
        res['refused'][name] = res['refused'].get(name, 0) + 1

def slow_leaf(inst, cert, lf):
    """Pure Python: q by Fraction, r by Fraction, the S-cover minimum by recursion over the lowest uncovered market."""
    e = cert['e']; h = Fraction(2) ** e
    n = inst.n; S = set(lf['S']) if lf['withS'] else set()
    mem = inst.members; clo = inst.cost_lo
    cls, base = comb.classes(inst)
    P = lf['P']
    if lf['kind'] == 'tail':
        lam = lambda c: lf['Lam']; allowed = lambda c: True; const = lf['Lam'] * lf['val']
    else:
        vv = {int(c): m for c, m in lf['val'].items()}
        lam = lambda c: lf['Lam'][c]; allowed = lambda c: vv.get(c, 0) > 0
        const = sum(lf['Lam'][c] * m for c, m in vv.items() if m > 0)
    best = {}; neg = 0
    for g in range(len(clo)):
        c = int(cls[g])
        if not allowed(c): continue
        qg = math.floor(Fraction(float(clo[g])) / h); qg = min(qg, 2 ** 41)
        mm = [int(u) for u in mem[g] if u >= 0]
        r = qg - lam(c) - sum(P[u] for u in mm if u not in S)
        t = frozenset(u for u in mm if u in S)
        if not t: neg += min(r, 0)
        elif r < best.get(t, math.inf): best[t] = r
    Ssorted = sorted(S)
    from functools import lru_cache
    @lru_cache(None)
    def f(rem):
        if not rem: return 0
        lo = min(rem); out = math.inf
        for t, w in best.items():
            if lo in t and t <= rem:
                out = min(out, w + f(rem - t))
        return out
    fs = f(frozenset(Ssorted))
    if fs == math.inf: return math.inf
    return (sum(P[u] for u in range(n) if u not in S) + const + fs + neg) * h

def main(suite):
  for inst in suite:
    cert = {}
    comb.bound(inst, cert)
    if not cert: continue
    res['instances'] += 1
    v = checker.check(inst, cert)
    # slow recomputation of every leaf (n <= 12)
    vals = [slow_leaf(inst, cert, lf) for lf in cert['leaves']]
    res['slow_checked'] += 1
    if min(vals) != v: res['slow_mismatch'] += 1
    # tampering
    c = copy.deepcopy(cert); h = Fraction(2) ** c['e']; c['value'] = str(Fraction(c['value']) + h); expect_fail('claim_up_one_grid', inst, c)
    vecs = [i for i, lf in enumerate(cert['leaves']) if lf['kind'] == 'vec']
    if vecs:
        c = copy.deepcopy(cert); del c['leaves'][vecs[0]]; expect_fail('drop_vec_leaf', inst, c)
        c = copy.deepcopy(cert); lf = c['leaves'][vecs[0]]; k0 = next(iter(lf['val'])); lf['val'][k0] = int(lf['val'][k0]) + 1
        c['leaves'][vecs[0]] = lf; c['leaves'] = [x for x in c['leaves']]; expect_fail('alter_vec_counts', inst, c)
    tails = [i for i, lf in enumerate(cert['leaves']) if lf['kind'] == 'tail']
    if tails:
        c = copy.deepcopy(cert); c['leaves'][tails[0]]['Lam'] = -1; expect_fail('negative_sigma', inst, c)
        c = copy.deepcopy(cert); c['leaves'][tails[0]]['val'] = int(c['leaves'][tails[0]]['val']) + 1; expect_fail('tail_shifted_up', inst, c)
    c = copy.deepcopy(cert); c['e'] = c['e'] - 1; expect_fail('grid_exponent_changed', inst, c) if True else None
  return res

if __name__ == '__main__':
    main(bs.small_suite(int(sys.argv[1]), int(sys.argv[2])))
    print(json.dumps(res))
