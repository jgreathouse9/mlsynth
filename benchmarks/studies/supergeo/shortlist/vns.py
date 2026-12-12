"""Variable neighbourhood search against POPMUSIC, both from the volume tree's design (quads only: n a multiple of 4).

python vns.py <markets> <seed> <seconds> [neighbours] [largest shake]

Start: the design ``vtree.search`` returns with no incumbent and 200,000 nodes over the midpoint list (K = 5), as in
first_search.py. From it:
POPMUSIC  ``popmusic.improve`` with the estimator's default budget (1,000,000 nodes).
VNS       descent to a local optimum of N2 (every pair of groups, their 8 markets re-partitioned exactly, 35
          partitions) and N3 (triples among each group's nearest groups by midpoint, 12 markets, 5,775 partitions),
          then shakes: a random group and s - 1 of its nearest groups have their markets dealt at random into
          quads, and the descent runs from the groups that changed. A shake that ends below the incumbent is kept
          and s returns to 2; otherwise the incumbent is restored and s grows by one, back to 2 past the largest.
          This is the basic scheme of Hansen and Mladenovic (shake, local search, move or not).
Each improvement is written as it is found: seconds since the search began, then the cost.
"""
import os, sys, time, itertools, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, popmusic, strata, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs
n, seed, LIMIT = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 6
SMAX = int(sys.argv[5]) if len(sys.argv) > 5 else 5
Q, K, t0 = 2, 5, time.time()
def say(msg): print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
say(f"n {n} seed {seed}: scored {len(pool):,} groups and root LP, bound {float(root.bound):.6f}")
X = strata.cost_rows(Y[idx], "ss_res")
from sklearn.neighbors import NearestNeighbors
pairs = np.array(list(itertools.combinations(range(n), 2))); M = (X[pairs[:, 0]] + X[pairs[:, 1]]) / 2
order = NearestNeighbors(n_neighbors=min(K + 2 * n, len(pairs))).fit(M).kneighbors(M, return_distance=False)
quads = set()
for p in range(len(pairs)):
    a, b = pairs[p]; got = 0
    for r in order[p][1:]:
        c, d = pairs[r]
        if c in (a, b) or d in (a, b): continue
        quads.add(tuple(sorted((int(a), int(b), int(c), int(d))))); got += 1
        if got == K: break
keep = np.array(sorted(columns.column_index(g, n) for g in quads), dtype=np.int64)
r = vtree.search(pool, root, keep, k, np.inf, 200_000)
say(f"tree over the midpoint list of {keep.size:,}: {r.status}, design {r.upper:.6f}")
rows0 = np.asarray(r.rows, dtype=np.int64)

t = time.time(); paths = np.asarray(Y, dtype=float)[idx]
pm = popmusic.improve(pool, root, k, Q, rows0, paths - paths.mean(axis=1, keepdims=True),
                      config.PANGEOConfig.model_fields["popmusic_node_limit"].default)
say(f"POPMUSIC: {float(pm['start_upper']):.6f} -> {float(pm['upper']):.6f}, {pm['passes']} passes, "
    f"{pm['subproblems']} subproblems, {pm['nodes']:,} nodes, {time.time() - t:.1f} s")

SPL = ((1, 2, 3), (2, 1, 3), (3, 1, 2))
def tables(m):                                   # 4-subsets of range(m), and the partitions of range(m) into quads
    subs = list(itertools.combinations(range(m), 4)); pos = {s: i for i, s in enumerate(subs)}; parts = []
    def rec(left, acc):
        if not left: parts.append(acc); return
        f = left[0]
        for rest in itertools.combinations(left[1:], 3):
            s = (f,) + rest; rec(tuple(u for u in left if u not in s), acc + [pos[s]])
    rec(tuple(range(m)), [])
    return np.array(subs), np.array(parts)
T = {8: tables(8), 12: tables(12)}
def quad(u):                                     # a quad's cost and its best split (a, b | c, d)
    P = X[list(u)]; s = [float(((P[0] + P[i] - P[j] - P[l]) ** 2).sum()) / 4 for i, j, l in SPL]
    b = int(np.argmin(s)); i, j, l = SPL[b]
    return s[b], (u[0], u[i], u[j], u[l])
def resolve(units):                              # the exact re-partition of 8 or 12 markets into quads
    subs, parts = T[len(units)]; P = X[np.asarray(units)][subs]
    s = np.array([((P[:, 0] + P[:, i] - P[:, j] - P[:, l]) ** 2).sum(1) / 4 for i, j, l in SPL])
    best = s.min(0); tot = best[parts].sum(1); b = int(tot.argmin())
    return float(tot[b]), [quad(tuple(units[x] for x in subs[si])) for si in parts[b]]
def descend(q, c, dirty):                        # N2 then N3 over the groups in ``dirty``, to a fixed point
    while dirty:
        mid = np.array([X[list(g)].mean(0) for g in q])
        near = np.argsort(((mid[:, None] - mid[None]) ** 2).sum(2), axis=1)[:, 1:NB + 1]
        combos = [(i, j) for i, j in itertools.combinations(range(len(q)), 2) if i in dirty or j in dirty]
        combos += sorted({tuple(sorted((i, a, b))) for i in range(len(q)) for a, b in itertools.combinations(near[i], 2)
                          if i in dirty or a in dirty or b in dirty})
        dirty = set()
        for cb in combos:
            old = sum(c[i] for i in cb); new, groups = resolve([u for i in cb for u in q[i]])
            if new < old * (1 - 1e-12):
                for i, (ci, g) in zip(cb, groups): q[i], c[i] = g, ci
                dirty.update(cb)
    return q, c
def pool_cost(q): return float(sum(pool.cost[columns.column_index(sorted(g), n)] for g in q))
q = []; c = []
for g in pool.candidates(rows0):
    pos = [int(np.searchsorted(idx, u)) for u in g["members"]]; ci, gi = quad(tuple(pos)); q.append(gi); c.append(ci)
assert abs(sum(c) - pool_cost(q)) < 1e-8 * sum(c) and abs(sum(c) - float(r.upper)) < 1e-6 * sum(c)
rng = np.random.default_rng(0); t = time.time()
q, c = descend(q, c, set(range(len(q)))); best = sum(c)
say(f"VNS descent: {float(r.upper):.6f} -> {best:.6f}, {time.time() - t:.1f} s")
s, shakes, kept = 2, 0, 0
while time.time() - t < LIMIT:
    mid = np.array([X[list(g)].mean(0) for g in q]); g0 = int(rng.integers(len(q)))
    near = np.argsort(((mid - mid[g0]) ** 2).sum(1))[1:NB + 1]
    cb = [g0] + [int(x) for x in rng.choice(near, size=min(s - 1, NB), replace=False)]
    units = rng.permutation([u for i in cb for u in q[i]]); q2, c2 = list(q), list(c)
    for j, i in enumerate(cb): c2[i], q2[i] = quad(tuple(int(u) for u in units[4 * j:4 * j + 4]))
    q2, c2 = descend(q2, c2, set(cb)); shakes += 1
    if sum(c2) < best * (1 - 1e-12):
        q, c, best, s, kept = q2, c2, sum(c2), 2, kept + 1
        say(f"VNS {time.time() - t:6.1f} s: {best:.6f} (shake {shakes})")
    else:
        s = s + 1 if s < SMAX else 2
assert sorted(u for g in q for u in g) == list(range(n)) and abs(best - pool_cost(q)) < 1e-8 * best
say(f"VNS end: {best:.6f} after {shakes} shakes ({kept} kept), {time.time() - t:.1f} s; POPMUSIC {float(pm['upper']):.6f}")
