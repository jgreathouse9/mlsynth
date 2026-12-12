"""Does clustering predict the shortlist? For an arm with a proved optimum: strata by balanced k-means on the cost
rows; the share of the optimal design's groups and of the LP shortlist (groups the root bound cannot exclude at the
optimum) that lie inside one stratum; and the cost of the best design that stays inside the strata.
python market_strata.py <markets>"""
import os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, strata, make_seasonal_sales_panel, prepare_pangeo_inputs
n = int(sys.argv[1]); Q = 2
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
t = time.time(); design, info = columns.solve_exact(idx, Y, Q); te = time.time() - t
z = float(info["objective_value"])
groups = [tuple(sorted(int(u) for u in (list(g["side_a"]) + list(g["side_b"])))) if isinstance(g, dict) else tuple(sorted(g)) for g in design]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
L = float(root.bound); rc = np.asarray(root.reduced_costs)
keep = np.flatnonzero(rc <= (z - L) * (1 + 1e-9)); mem = np.asarray(pool.members)[keep]
print(f"n {n}: optimum {z:.6f} ({info.get('status')}, {te:.1f}s), root bound {L:.6f}, {len(pool):,} groups, "
      f"LP shortlist {keep.size:,} ({100 * keep.size / len(pool):.2f}%); design sizes "
      f"{sorted(len(g) for g in groups)}", flush=True)
pos = {int(u): i for i, u in enumerate(idx)}
X = strata.cost_rows(Y[idx], "ss_res")
for ks in (2, 3, 4, 6):
    sizes = strata.split_sizes(n, -(-n // ks))
    lab, W = strata.balanced_kmeans(X, sizes, seed=0)
    inside_d = sum(len({lab[pos[u]] for u in g}) == 1 for g in groups)
    lm = np.where(mem >= 0, lab[np.clip(mem, 0, None)], -1)
    first = lm[:, 0][:, None]
    inside_s = int(np.all((lm == first) | (lm < 0), axis=1).sum())
    allm = np.asarray(pool.members); la = np.where(allm >= 0, lab[np.clip(allm, 0, None)], -1)
    inside_all = int(np.all((la == la[:, 0][:, None]) | (la < 0), axis=1).sum())
    t = time.time(); tot = 0.0
    for j in range(len(sizes)):
        tot += float(columns.solve_exact(idx[lab == j], Y, Q)[1]["objective_value"])
    print(f"  {len(sizes)} strata of {sizes[0]}: optimal design's groups inside a stratum {inside_d}/{len(groups)}; "
          f"LP shortlist inside {inside_s:,}/{keep.size:,} ({100 * inside_s / keep.size:.1f}%); all groups inside "
          f"{inside_all:,} ({100 * inside_all / len(pool):.1f}%); best design inside the strata {tot:.6f} "
          f"({tot / z:.3f} of the optimum), {time.time() - t:.1f}s", flush=True)
