"""A quad (A, B) of two pairs costs the squared distance between the pairs' midpoints on the cost rows. For each quad
of the proved optimum: the rank of its partner half among every pair disjoint from the other half, by midpoint
distance. python midpoint.py <markets>"""
import os, sys, itertools, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, strata, make_seasonal_sales_panel, prepare_pangeo_inputs
n = int(sys.argv[1]); Q = 2
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
design, info = columns.solve_exact(idx, Y, Q); z = float(info["objective_value"])
print(type(design), repr(design[0])[:300])
pos = {int(u): i for i, u in enumerate(idx)}; X = strata.cost_rows(Y[idx], "ss_res")
pairs = np.array(list(itertools.combinations(range(n), 2))); M = (X[pairs[:, 0]] + X[pairs[:, 1]]) / 2
ranks = []; tot = 0.0
for g in design:
    A = [pos[int(u)] for u in g["side_a"]] if isinstance(g, dict) else [pos[int(u)] for u in g[0]]
    B = [pos[int(u)] for u in g["side_b"]] if isinstance(g, dict) else [pos[int(u)] for u in g[1]]
    if len(A) != 2 or len(B) != 2: print("  shape", len(A), len(B)); continue
    a = X[A].mean(0); b = X[B].mean(0); c = float((a - b) @ (a - b)); tot += c
    for H, m_, O in ((A, a, B), (B, b, A)):
        ok = ~np.isin(pairs, H).any(1); d = ((M[ok] - m_) ** 2).sum(1)
        ranks.append(int((d < c * (1 - 1e-12)).sum()) + 1)
ranks = np.array(ranks)
print(f"n {n}: optimum {z:.6f}, sum of the quads' midpoint distances {tot:.6f}; {len(pairs):,} pairs; partner-half rank "
      f"among disjoint pairs: median {int(np.median(ranks))}, 90% {int(np.quantile(ranks, .9))}, max {ranks.max()}; "
      f"a list of the K nearest partners per pair holds every optimal quad at K = {ranks.max()}: "
      f"{len(pairs) * ranks.max() // 2:,} quads against {len(pairs) * (len(pairs)) // 2:,} pair-pairs")
