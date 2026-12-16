"""Robustness: small panels at path scales 1e-6, 1e6 (and 1e-150, 1e150), near-duplicate halves (root bound near 0),
large shared levels; every bound checked by the harness's check() and every certificate by the checker."""
import sys, time, json
import numpy as np
from fractions import Fraction
import comb, checker
from load import bs
out = open(sys.argv[1], 'w', buffering=1)
comb.BUDGET = float(sys.argv[2])
scales = [float(x) for x in sys.argv[3].split(',')]
count = int(sys.argv[4])
rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 7)
tot = dict(invalid=0, errors=0, cert_bad=0, n=0, fallback=0)
for i in range(count):
    n = int(rng.integers(6, 13)); Q = int(rng.integers(2, 5)); kind = ['rw', 'ar1', 'iid', 'level', 'dup'][i % 5]
    T = int(rng.choice([3, 8, 24]))
    sd = int(rng.integers(0, 2**31))
    if kind == 'dup':
        r2 = np.random.default_rng(sd)
        base = r2.normal(size=(n // 2 + 1, T)) * 1e5
        Y = np.vstack([base, base + 1e-7 * r2.normal(size=base.shape)])[:n]
    else:
        Y = bs._panel(n, kind, sd, T=max(T, 4) if kind in ('rw', 'ar1') else T)
    mp = 1 if rng.random() < 0.6 else int(rng.integers(2, n // 2 + 1))
    for sc in scales:
        try:
            inst = bs._instance(f'scale:{kind}:{n}:{Q}:{sc}:{sd}', Y * sc, Q, mp)
        except Exception as e:
            out.write(json.dumps(dict(skip=str(e)[:100], kind=kind, scale=sc)) + '\n'); continue
        tot['n'] += 1
        cert = {}
        try:
            b = comb.bound(inst, cert)
        except Exception as e:
            tot['errors'] += 1; out.write(json.dumps(dict(inst=inst.name, error=repr(e))) + '\n'); continue
        v = bs.check(inst, b)
        tot['invalid'] += v == 'invalid'
        if not cert:
            tot['fallback'] += 1
            cv = None
        else:
            try:
                cv = checker.check(inst, cert); ok = cert.get('value') is None or cv == Fraction(cert['value'])
            except AssertionError as e:
                ok = False; cv = str(e)
            tot['cert_bad'] += not ok
        rel = (b - inst.root_bound) / max(abs(inst.root_bound), 1e-300)
        out.write(json.dumps(dict(inst=inst.name, verdict=v, L=inst.root_bound, b=b, rel=rel, cert=bool(cert), cv=str(cv)[:200] if cert else None, claimed=cert.get("value") if cert else None)) + "\n")
out.write('TOTAL ' + json.dumps(tot) + '\n')
