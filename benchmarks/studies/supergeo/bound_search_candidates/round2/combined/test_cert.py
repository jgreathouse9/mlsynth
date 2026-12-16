"""Certificates on small panels: the checker recomputes every leaf exactly; report checker/producer agreement,
the harness's validity verdict and times."""
import sys, time, json, math
from fractions import Fraction
import comb, checker
from load import bs
count = int(sys.argv[1]); seed = int(sys.argv[2]); out = open(sys.argv[3], 'w', buffering=1)
comb.BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 20.0
suite = bs.small_suite(count, seed)
bad = 0
for inst in suite:
    cert = {}
    t = time.perf_counter(); b = comb.bound(inst, cert); tb = time.perf_counter() - t
    t = time.perf_counter()
    try:
        v = checker.check(inst, cert) if cert else None
        err = None
    except AssertionError as e:
        v, err = None, str(e)
    tc = time.perf_counter() - t
    verdict = bs.check(inst, b)
    agree = (v is not None and cert.get('value') is not None and v == Fraction(cert['value']))
    if verdict == 'invalid' or err or (cert and not agree):
        bad += 1
    out.write(json.dumps(dict(inst=inst.name, verdict=verdict, closed_vs_L=(b - inst.root_bound) / max(abs(inst.root_bound), 1e-300),
                              cert=bool(cert), agree=agree, err=err, leaves=len(cert.get('leaves', [])),
                              t_bound=round(tb, 3), t_check=round(tc, 3))) + '\n')
out.write('BAD %d of %d\n' % (bad, len(suite)))
