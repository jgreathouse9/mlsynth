"""Step A of #1322: the certify rounds on an n-market Q = 2 arm, with the round sized from the measured growth.

Usage: python certify_fit.py <markets> <node budget> [log file] [fitted|fixed]

Runs ``columns._certify`` from the root bound with no design in hand (the incumbent is passed as a number: the
rounds below it depend on it only through the cap), and writes one line a round, as it finishes, to the log:
the cutoff's exponent e in L (1.01)^e, the cutoff, the nodes and group visits the round used, its status and its
seconds. The last line is the certificate returned. ``fixed`` replaces the fit by the whole step every round,
which is the schedule before the change.
"""
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import math
import warnings
from fractions import Fraction

import numpy as np

warnings.filterwarnings("ignore")
from mlsynth.utils.pangeo_helpers import columns, cover, make_seasonal_sales_panel, prepare_pangeo_inputs, vtree

#: The library's design on each arm (the 120-market one is POPMUSIC's, not proved).
Z = {40: 4.989770, 60: 5.801359, 80: 6.260568, 120: 8.991419}
n, budget = int(sys.argv[1]), int(sys.argv[2])
log = open(sys.argv[3] if len(sys.argv) > 3 else f"certify_fit_{n}_{budget}.log", "w", buffering=1)
Q, t0 = 2, time.time()
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"])
Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q)
k = columns.min_groups(n, Q, 1)
root = columns.root_lp(pool, k)
L = float(root.bound)
print(f"n {n} groups {len(pool)} L {L:.6f} incumbent {Z[n]} budget {budget:,} "
      f"{'fixed steps' if sys.argv[4:5] == ['fixed'] else 'fit ' + str(cover.CERTIFY_FIT)} "
      f"setup {time.time() - t0:.1f}s", file=log)

real = vtree.search


def search(pool, root, keep, k, best_up, node_limit, **kw):
    t = time.time()
    res = real(pool, root, keep, k, best_up, node_limit, **kw)
    e = math.log(best_up / L) / math.log(1 + cover.CERTIFY_STEP)
    print(f"round e {e:.4f} cutoff {best_up:.6f} (+{100 * (best_up / L - 1):.3f}%) kept {len(keep):,} "
          f"nodes {int(res.nodes):,} of {int(node_limit):,} work {int(res.work):,} {res.status} "
          f"{time.time() - t:.1f}s", file=log)
    return res


vtree.search = search
if sys.argv[4:5] == ["fixed"]:
    columns._fit_exponent = lambda hist, lefts, target: (target, None)
t = time.time()
out = columns._certify(pool, root, k, Q, Fraction(Z[n]), np.zeros(0, np.int64), budget)
print(f"certificate {out['search']} lower {out['lower']:.6f} (+{100 * (out['lower'] / L - 1):.3f}%) rounds "
      f"{out['rounds']} fitted {out['fitted']} unfit {out['unfit']} nodes {out['nodes']:,} work {out['work']:,} "
      f"{time.time() - t:.1f}s", file=log)
