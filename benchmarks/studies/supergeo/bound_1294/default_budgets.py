"""Step A of #1322: ``columns.solve_exact`` on an n-market Q = 2 arm with default budgets.

Usage: python default_budgets.py <markets> [log file] [estimator|library]

``estimator`` (the default) passes ``PANGEOConfig``'s default node and work budgets (``pangeo_helpers.config``);
``library`` passes none, so ``solve_exact`` uses its own (``cover.SEARCH_NODE_LIMIT`` and the rest). The log has
one line a certify round and then the warning and the diagnostics: the design's cost, the bound the rounds proved
and the certified gap. The fixed 1% schedule's bound on the same run is the highest whole step among the rounds
that finished.
"""
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import math
import warnings

import numpy as np

from mlsynth.utils.pangeo_helpers import columns, config, cover, make_seasonal_sales_panel, prepare_pangeo_inputs, vtree

n = int(sys.argv[1])
log = open(sys.argv[2] if len(sys.argv) > 2 else f"default_budgets_{n}.log", "w", buffering=1)
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"])
Y = inp.Y[:, :42]
real, stage = vtree.search, {"certify": False}
certify = columns._certify


def search(pool, root, keep, k, best_up, node_limit, **kw):
    t = time.time()
    res = real(pool, root, keep, k, best_up, node_limit, **kw)
    if stage["certify"]:
        L = float(root.bound)
        e = math.log(best_up / L) / math.log(1 + cover.CERTIFY_STEP)
        print(f"round e {e:.4f} cutoff {best_up:.6f} (+{100 * (best_up / L - 1):.3f}%) nodes {int(res.nodes):,} of "
              f"{int(node_limit):,} work {int(res.work):,} {res.status} {time.time() - t:.1f}s", file=log)
    return res


def rounds(*a, **kw):
    stage["certify"] = True
    try:
        return certify(*a, **kw)
    finally:
        stage["certify"] = False


vtree.search, columns._certify = search, rounds
t = time.time()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    budgets = {} if sys.argv[3:4] == ["library"] else dict(
        search_node_limit=config.DESIGN_SEARCH_NODE_LIMIT, popmusic_node_limit=config.DESIGN_POPMUSIC_NODE_LIMIT,
        certify_node_limit=config.DESIGN_CERTIFY_NODE_LIMIT, search_work_limit=config.DESIGN_SEARCH_WORK_LIMIT,
        popmusic_work_limit=config.DESIGN_POPMUSIC_WORK_LIMIT, certify_work_limit=config.DESIGN_CERTIFY_WORK_LIMIT)
    _, d = columns.solve_exact(idx, Y, 2, **budgets)
for w in caught:
    print("warning:", str(w.message), file=log)
keys = ("status", "search", "objective_value", "objective_upper", "dual_bound", "mip_gap", "lagrangian_bound",
        "certify_rounds", "certify_fitted", "certify_nodes", "certify_work", "search_nodes", "search_work")
print({k: d.get(k) for k in keys}, file=log)
print(f"seconds {time.time() - t:.1f}", file=log)
