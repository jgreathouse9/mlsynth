"""Produce a certificate per bench arm, save it, and time the exact checker on it."""
import sys, time, json
from fractions import Fraction
import comb, checker
from load import bs, bench
out = open(sys.argv[1], 'w', buffering=1)
for arm in sys.argv[2:]:
    I = bench(arm)
    cert = {}
    t = time.perf_counter(); b = comb.bound(I, cert); tb = time.perf_counter() - t
    json.dump(cert, open('cert_%s.json' % arm.replace(':', '_'), 'w'))
    cert2 = json.load(open('cert_%s.json' % arm.replace(':', '_')))
    t = time.perf_counter()
    try:
        v = checker.check(I, cert2); err = None
    except AssertionError as e:
        v, err = None, str(e)
    tc = time.perf_counter() - t
    out.write(json.dumps(dict(arm=arm, bound=b, L=I.root_bound, cert_value=None if v is None else float(v),
                              agree=(v is not None and cert2.get('value') is not None and v == Fraction(cert2['value'])),
                              err=err, leaves=len(cert2.get('leaves', [])), withS=sum(l['withS'] for l in cert2.get('leaves', [])),
                              t_bound=round(tb, 2), t_check=round(tc, 2))) + '\n')
