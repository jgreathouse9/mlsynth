"""The library's volume tree (`vtree.search`) on the node_lp.py arms, proving from the optimum z found there (best_up = z(1+1e-9)).
Each arm runs at 50 steps with and without reduced-cost fixing, and at 0 steps (the root duals).
python -I node_lp_vtree.py <worktree> <node_lp.py results dir> <out.json>"""
import os, sys, json, glob, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, sys.argv[1])
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from fractions import Fraction
from mlsynth.utils.pangeo_helpers import columns, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs
out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[2], "r_*_1.json"))):
    r = json.load(open(f)); n, Q, seed, z = r["n"], r["Q"], r["seed"], r["z"]
    panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
    inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
    idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
    pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
    up = z * (1 + 1e-9)
    keep = np.flatnonzero(root.reduced_costs <= columns._up(Fraction(up) - Fraction(root.bound)))
    row = {}
    for it, fix in ((50, True), (50, False), (0, False)):
        t = time.perf_counter(); res = vtree.search(pool, root, keep, k, up, 10**8, iterations=it, fix=fix)
        row[f"it{it}_fix{int(fix)}"] = dict(nodes=res.nodes, s=time.perf_counter() - t, status=res.status)
    out[f"{n}_{Q}_{seed}"] = dict(A=r["A"]["nodes"], B=r["B"]["nodes"], **row)
    print(f"{n} {Q} {seed}", out[f"{n}_{Q}_{seed}"], flush=True)
json.dump(out, open(sys.argv[3], "w"), indent=1)
