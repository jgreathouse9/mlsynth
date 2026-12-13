"""A cap on one subproblem's group visits (jgreathouse9/mlsynth#1330), against POPMUSIC as it is.

python capsweep.py <markets> <seed> <start|tree> <cap in millions of visits> ...   (0 is no cap)

The arm and its two start designs are profile.py's. For each cap, ``popmusic.improve`` runs with the estimator's
default budgets, and every subproblem's tree is given at most the cap in group visits (through a wrapper on
``vtree.search`` that lowers the work limit it is handed; the library is not changed). A tree stopped by the cap
without a cheaper cover is recorded by POPMUSIC as searched, as a tree stopped by ``SUB_LIMIT`` is. One line a cap.
"""
import os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, cover, popmusic, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs

n, seed, start = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
CAPS = [int(x) for x in sys.argv[4:]] or [0, 50, 100, 200, 400]
Q, t0 = 2, time.time()
def say(msg): print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
L = float(root.bound)
if start == "start":
    r = cover.start_design(pool, root, k, Q)
else:
    rc = np.asarray(root.reduced_costs, dtype=float); count = min(rc.size, 200 * n)
    r = vtree.search(pool, root, np.flatnonzero(rc <= np.partition(rc, count - 1)[count - 1]), k, np.inf, 200_000)
rows0 = np.asarray(r.rows, dtype=np.int64); z0 = float(columns._incumbent(pool, [rows0])[0])
say(f"n {n} seed {seed}: root bound {L:.6f}, {start} design {z0:.6f}")
paths = np.asarray(Y, dtype=float)[idx]; paths = paths - paths.mean(axis=1, keepdims=True)
real = vtree.search
for cap in CAPS:
    recs = []
    def search(*a, cap=cap, **kw):
        if cap:
            given = kw.get("work_limit")
            kw["work_limit"] = cap * 1_000_000 if given is None else min(int(given), cap * 1_000_000)
        res = real(*a, **kw)
        took = bool(res.rows.size) and float(res.upper) < float(a[4])
        recs.append((int(res.work), took, res.status != "proved", int(a[0].unit_indices.size)))
        return res
    vtree.search = search
    try:
        pm = popmusic.improve(pool, root, k, Q, rows0, paths, config.DESIGN_POPMUSIC_NODE_LIMIT,
                              work_limit=config.DESIGN_POPMUSIC_WORK_LIMIT)
    finally:
        vtree.search = real
    W = sum(x[0] for x in recs) or 1
    last = max((i for i, x in enumerate(recs) if x[1]), default=-1)
    z = float(pm["upper"])
    say(f"cap {cap:4d}M: {z0:.6f} -> {z:.6f} ({100 * (1 - z / z0):.2f}% removed, {100 * (z / L - 1):.2f}% above the "
        f"root bound), {pm['passes']} passes to size {pm['trace'][-1][0]}, {pm['subproblems']} subproblems, "
        f"{pm['improved']} covers, {sum(x[2] for x in recs)} stopped ({sum(x[1] and x[2] for x in recs)} of them took "
        f"a cover), {pm['nodes']:,} nodes, {pm['work'] / 1e9:.2f}e9 visits, "
        f"{100 * sum(x[0] for x in recs[last + 1:]) / W:.0f}% after the last cover, {pm['seconds']:.1f} s")
