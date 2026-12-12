"""A start design by matchings alone (differencing), and its descent. No group is enumerated and no LP is solved.

A group {a, b | c, d} costs |(x_a + x_b) - (x_c + x_d)|^2 / 4 on the cost's rows: the squared distance between its
halves' midpoints, and also |(x_a - x_c) + (x_b - x_d)|^2 / 4, two differences that cancel.
Start: pair the markets by a minimum-weight perfect matching on squared distance (the optimal pairs design), take
each pair as a difference, and match the differences on min(|d1 + d2|^2, |d1 - d2|^2) / 4.
Descent, each step an exact matching, so the cost never rises: (H) keep the halves and re-match them on midpoint
distance; (D) keep each group's cross pairs (a, c), (b, d) or (a, d), (b, c) as differences and re-match the
differences. H and D alternate over both ways of crossing until a full round changes nothing.
python differencing.py <markets> [reference cost]"""
import os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np, networkx as nx
from mlsynth.utils.pangeo_helpers import strata, make_seasonal_sales_panel, prepare_pangeo_inputs
n = int(sys.argv[1]); ref = float(sys.argv[2]) if len(sys.argv) > 2 else None
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); X = strata.cost_rows(inp.Y[idx][:, :42], "ss_res")
def matching(W):
    m = W.shape[0]; G = nx.Graph()
    G.add_weighted_edges_from((i, j, float(W[i, j])) for i in range(m) for j in range(i + 1, m))
    return sorted(tuple(sorted(e)) for e in nx.min_weight_matching(G))
def sq(A, B): return ((A[:, None, :] - B[None, :, :]) ** 2).sum(2)
def cost(q): return sum(float(((X[a] + X[b] - X[c] - X[d]) ** 2).sum()) / 4 for a, b, c, d in q)
def by_differences(diffs):                       # diffs: (a, c) pairs on opposite sides -> groups (a, b | c, d)
    d = np.array([X[a] - X[c] for a, c in diffs]); plus = sq(d, -d); minus = sq(d, d)
    out = []
    for i, j in matching(np.minimum(plus, minus) / 4):
        (a, c), (b, e) = diffs[i], diffs[j]
        out.append((a, b, c, e) if plus[i, j] <= minus[i, j] else (a, e, c, b))
    return out
def by_halves(halves):                           # halves: (a, b) pairs on one side -> groups (a, b | c, d)
    m = np.array([(X[a] + X[b]) / 2 for a, b in halves])
    return [halves[i] + halves[j] for i, j in matching(sq(m, m))]
t = time.time()
pairs = matching(sq(X, X)); q = by_differences(pairs); c0 = cost(q); t0 = time.time() - t
log = [f"start {c0:.6f} ({t0:.2f}s)"]; rounds = 0
while True:
    before = cost(q); rounds += 1
    for cross in (0, 1):
        q = by_halves([(a, b) for a, b, c, d in q] + [(c, d) for a, b, c, d in q])
        cand = by_differences([p for a, b, c, d in q for p in (((a, c), (b, d)) if cross == 0 else ((a, d), (b, c)))])
        if cost(cand) <= cost(q): q = cand
    if cost(q) >= before * (1 - 1e-12): break
print(f"n {n}: differencing start {c0:.6f} in {t0:.2f}s; after {rounds} rounds of matchings {cost(q):.6f} in "
      f"{time.time() - t:.2f}s" + (f"; {c0 / ref:.3f} and {cost(q) / ref:.3f} of the reference {ref}" if ref else ""))
assert sorted(u for g in q for u in g) == list(range(n))
