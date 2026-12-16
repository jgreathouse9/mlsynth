"""Small panels with |S| < n forced (S of 4..8 markets, grown by 2), so the partial path, the trace minima and the
empty-trace sums are exercised; harness verdict + checker + pure-Python recomputation on each."""
import sys, json
from fractions import Fraction
import comb, checker
from load import bs
import test_tamper as tt   # reuses slow_leaf (module runs its own loop at import: guarded below)
comb.BUDGET = 5.0
out = open(sys.argv[3], 'w', buffering=1)
for sz in (4, 6):
    comb.S_BY_Q = {2: sz, 3: sz, 4: sz}
    comb.S_CAP = {2: sz + 2, 3: sz + 2, 4: sz + 2}
    comb.GROW_MIN = 0.0
    suite = [i for i in bs.small_suite(int(sys.argv[1]), int(sys.argv[2])) if i.n > sz]
    tt.res.update(instances=0, refused={}, accepted_bad={}, slow_mismatch=0, slow_checked=0)
    inv = 0
    for inst in suite:
        b = comb.bound(inst)
        inv += bs.check(inst, b) == 'invalid'
    r = tt.main(suite)
    out.write(json.dumps(dict(S=sz, suite=len(suite), invalid=inv, **r)) + '\n')
