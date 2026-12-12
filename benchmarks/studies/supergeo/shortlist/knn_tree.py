"""E1 with the library's tree: the midpoint shortlist (K nearest disjoint pairs of every pair) searched by
vtree.search from the root LP's duals, against the same search over the groups the library's quick search keeps.
python knn_tree.py <markets> <node limit> <K> [<K> ...]"""
import os, sys, time, itertools, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from sklearn.neighbors import NearestNeighbors
from mlsynth.utils.pangeo_helpers import columns, strata, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs
n, LIMIT = int(sys.argv[1]), int(float(sys.argv[2])); Q = 2
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]; X = strata.cost_rows(Y[idx], "ss_res")
t = time.time(); pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
print(f"n {n}: {len(pool):,} groups scored and root LP in {time.time() - t:.1f}s, bound {float(root.bound):.6f}", flush=True)
pairs = np.array(list(itertools.combinations(range(n), 2))); M = (X[pairs[:, 0]] + X[pairs[:, 1]]) / 2
for K in map(int, sys.argv[3:]):
    t = time.time()
    nb = NearestNeighbors(n_neighbors=min(K + 2 * n, len(pairs))).fit(M).kneighbors(M, return_distance=False)
    quads = set()
    for p in range(len(pairs)):
        a, b = pairs[p]; got = 0
        for r in nb[p][1:]:
            c, d = pairs[r]
            if c in (a, b) or d in (a, b): continue
            quads.add(tuple(sorted((int(a), int(b), int(c), int(d))))); got += 1
            if got == K: break
    keep = np.array(sorted(columns.column_index(g, n) for g in quads), dtype=np.int64); tl = time.time() - t
    t = time.time(); r = vtree.search(pool, root, keep, k, np.inf, LIMIT)
    print(f"  K {K}: {keep.size:,} groups listed in {tl:.1f}s; tree {r.status}, {int(r.nodes):,} nodes, design "
          f"{r.upper:.6f} in {time.time() - t:.1f}s", flush=True)
rc = np.asarray(root.reduced_costs)
for m in (380_985, 100_000, 30_000):
    keep = np.sort(np.argsort(rc, kind="stable")[:m]); t = time.time(); r = vtree.search(pool, root, keep, k, np.inf, LIMIT)
    print(f"  the {m:,} groups of least reduced cost: tree {r.status}, {int(r.nodes):,} nodes, design {r.upper:.6f} in "
          f"{time.time() - t:.1f}s", flush=True)
