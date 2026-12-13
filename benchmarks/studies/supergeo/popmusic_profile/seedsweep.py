"""How much of POPMUSIC's result is the order its clusters are drawn in.

python seedsweep.py <markets> <seed> [generator seeds]

From the library's start design (profile.py's arm), ``popmusic.improve`` runs with each generator seed (``seed=``,
the library's is 0) at the estimator's default budgets, and again at a quarter of both budgets. One line a run; the
last lines give the spread over the seeds at the full budget and the best of the quarter-budget runs, which
together cost one full run.
"""
import os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, cover, popmusic, make_seasonal_sales_panel, prepare_pangeo_inputs

n, seed = int(sys.argv[1]), int(sys.argv[2])
GEN = [int(x) for x in sys.argv[3:]] or [0, 1, 2, 3]
Q, t0 = 2, time.time()
def say(msg): print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
L = float(root.bound); r = cover.start_design(pool, root, k, Q)
rows0 = np.asarray(r.rows, dtype=np.int64)
if not rows0.size:
    say(f"n {n} seed {seed}: the start design's search found no design; nothing to run"); sys.exit(0)
z0 = float(columns._incumbent(pool, [rows0])[0])
say(f"n {n} seed {seed}: root bound {L:.6f}, start design {z0:.6f} ({100 * (z0 / L - 1):.2f}% above)")
paths = np.asarray(Y, dtype=float)[idx]; paths = paths - paths.mean(axis=1, keepdims=True)
out = {}
for part in (1, 4):
    for g in GEN:
        pm = popmusic.improve(pool, root, k, Q, rows0, paths, config.DESIGN_POPMUSIC_NODE_LIMIT // part,
                              work_limit=config.DESIGN_POPMUSIC_WORK_LIMIT // part, seed=g)
        z = float(pm["upper"]); out[(part, g)] = 100 * (z / L - 1)
        say(f"budget 1/{part}, generator seed {g}: {z:.6f} ({out[(part, g)]:.2f}% above the root bound), "
            f"{pm['improved']} covers, to size {pm['trace'][-1][0]}, {pm['seconds']:.1f} s")
full = [out[(1, g)] for g in GEN]; quarter = [out[(4, g)] for g in GEN]
say(f"full budget over generator seeds: {' '.join(f'{x:.2f}%' for x in full)}; range {max(full) - min(full):.2f} points")
say(f"quarter budgets: {' '.join(f'{x:.2f}%' for x in quarter)}; best {min(quarter):.2f}% against the library's "
    f"{out[(1, GEN[0])]:.2f}%")
