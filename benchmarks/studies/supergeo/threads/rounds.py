"""The proof in deterministic rounds on threads, against the serial tree (rounds_lib).

python rounds.py <markets> <seed> <incumbent upper bound> <B> <cap> <old|new> <threads ...>

``old`` runs the two defective rules of the root-cause analysis (README), ``new`` the corrected ones.
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
import warnings; warnings.simplefilter("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rounds_lib
from mlsynth.utils.pangeo_helpers import columns, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs
n, seed, z, B, CAP, rules = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
THREADS = [int(x) for x in sys.argv[7:]] or [1, 4]
rule = dict(path_rule="candidates", allow_rule="candidates") if rules == "old" else {}
t0 = time.time()
def say(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, 2); k = columns.min_groups(n, 2, 1); root = columns.root_lp(pool, k)
zup = float(np.nextafter(z, np.inf)); keep = np.flatnonzero(np.asarray(root.reduced_costs) <= zup - root.bound)
say(f"n {n} seed {seed}: root bound {root.bound:.6f}, incumbent {z:.6f}, {keep.size:,} groups kept, B {B}, cap {CAP:,}, {rules} rules")
rounds_lib.rounds(pool, root, keep[:50], k, zup, 1, 1, **rule)          # compile
t = time.time(); r = vtree.search(pool, root, keep, k, zup, 10**9); ser = time.time() - t
say(f"serial: {r.status}, {r.nodes:,} nodes, design {r.upper:.6f}, {ser:.2f} s")
for th in THREADS:
    t = time.time(); o = rounds_lib.rounds(pool, root, keep, k, zup, B, CAP, threads=th, **rule); wall = time.time() - t
    say(f"rounds, {th} threads: design {o['upper']:.6f}, {o['nodes']:,} nodes ({o['nodes'] / max(r.nodes, 1):.2f} of serial), wall "
        f"{wall:.2f} s ({ser / wall:.2f}x serial), {o['rounds']:,} rounds, {o['tasks']:,} tasks, {o['capped']:,} capped, "
        f"{o['busy'] / wall:.2f} threads busy, nodes off their task's unit: path {o['mis_path']:,}, allow {o['mis_allow']:,}")
