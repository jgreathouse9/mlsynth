"""Validity of a candidate on small panels with paths scaled by 1e-6 and 1e6 (and 1), via the harness's evaluate."""
import sys, numpy as np, json
import load
from benchmarks.studies.supergeo import bound_search as bs
cand = bs.load_candidate(sys.argv[1]); cnt = int(sys.argv[2]) if len(sys.argv) > 2 else 60
log = open('scale_test.log', 'a', buffering=1)
for sc in (1e-6, 1.0, 1e6):
    rng = np.random.default_rng(7); small = []
    for i in range(cnt):
        n = int(rng.integers(6, 13)); Q = int(rng.integers(2, 4)); kind = bs.KINDS[i % 4]
        mp = 1 if rng.random() < 0.7 else int(rng.integers(2, n // 2 + 1))
        Y = bs._panel(n, kind, int(rng.integers(0, 2**31))) * sc
        small.append(bs._instance(f'scaled{sc}:{n}:{Q}:{kind}:{i}', Y, Q, mp))
    out = bs.evaluate(cand, small, [])
    s = f'{sys.argv[1].split("/")[-1]} scale {sc}: invalid {out["invalid"]} suspect {out["suspect"]} errors {out["errors"]} first {out["first_error"] or out["first_invalid"]}'
    print(s, flush=True); log.write(s + '\n')
