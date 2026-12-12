"""The proof as a queue of subtrees on threads, a subtree that reaches its node cap split into its children.

python split2.py <markets> <seed> <incumbent upper bound> <cap> <threads ...>

A task is a list of groups fixed in order (a path from the root). It is searched by vtree.search on the arm less
those groups' markets, with as many groups fewer, below the best bound known when it starts less the fixed groups'
cost, for at most <cap> nodes. A task that proves its subtree is done (its design, when it found one, lowers the
shared bound). A task stopped by the cap is discarded and replaced by its children: the groups holding the unit in
the fewest of its groups, in order of reduced cost at the root's duals. Tasks are taken in depth-first order (the
serial tree's), by the ranks of their groups along the path. The root is split without being searched.
Reported per thread count: the design, nodes placed (those of discarded tasks included) against the serial tree's,
wall seconds against the serial tree's, tasks run and tasks split.
"""
import os, sys, time, threading, heapq
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import warnings; warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, cover, vtree, popmusic, make_seasonal_sales_panel, prepare_pangeo_inputs
n, seed, z, CAP = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
THREADS = [int(x) for x in sys.argv[5:]] or [1, 4]
t0 = time.time()
def say(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]; Q = 2
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
rc = np.asarray(root.reduced_costs); zup = float(np.nextafter(z, np.inf)); pi = np.asarray(root.pi, dtype=float)
keep = np.flatnonzero(rc <= zup - root.bound); MEM = pool.members[keep]
say(f"n {n} seed {seed}: root bound {root.bound:.6f}, incumbent {z:.6f}, {keep.size:,} groups kept, cap {CAP:,}")
t = time.time(); r = vtree.search(pool, root, keep, k, zup, 10**9); ser = time.time() - t
say(f"serial: {r.status}, {r.nodes:,} nodes, design {r.upper:.6f}, {ser:.2f} s")
def inside(path):                                  # the kept groups disjoint from the path's groups, and its units
    used = np.zeros(n + 1, dtype=bool)
    for j in path: used[pool.members[j][pool.members[j] >= 0]] = True
    ok = ~(used[MEM] & (MEM >= 0)).any(axis=1)
    return ok, np.flatnonzero(~used[:n])
def children(path):
    ok, U = inside(path); m = MEM[ok]; rows = keep[ok]
    cnt = np.bincount(m[m >= 0], minlength=n).astype(float); cnt[~np.isin(np.arange(n), U)] = np.inf
    u = int(np.argmin(cnt)); kids = rows[(m == u).any(axis=1)]
    return [int(j) for j in kids[np.argsort(rc[kids], kind="stable")]]
def search(path, best_up):
    ok, U = inside(path); rows = keep[ok]; m = MEM[ok]
    if U.size == 0: return "leaf", 0, float(sum(pool.cost_up[j] for j in path))
    pos = np.full(n + 1, -1, dtype=np.int64); pos[U] = np.arange(U.size); m2 = np.where(m >= 0, pos[m], -1)
    sub = columns.ColumnPool(np.arange(U.size), m2, pool.cost[rows], pool.side_a[rows], True, pool.cost_lo[rows], pool.cost_up[rows])
    cut = best_up - float(sum(pool.cost_lo[j] for j in path))
    if cut <= 0 or len(sub) == 0: return "proved", 0, np.inf
    res = vtree.search(sub, popmusic._Duals(pi[U], float(max(root.sigma, 0.0))), np.arange(len(sub)), max(k - len(path), 0), cut, CAP)
    up = float(res.upper) + float(sum(pool.cost_up[j] for j in path)) if res.rows.size else np.inf
    return res.status, int(res.nodes), up
for th in THREADS:
    best = [zup]; cv = threading.Condition(); heap = []; busy = [0]; st = dict(nodes=0, run=0, split=0)
    for i, j in enumerate(children([])): heapq.heappush(heap, ((i,), [j]))
    def worker():
        while True:
            with cv:
                while not heap and busy[0]: cv.wait()
                if not heap: cv.notify_all(); return
                key, path = heapq.heappop(heap); busy[0] += 1; b = best[0]
            status, nodes, up = search(path, b)
            kids = children(path) if status == "node_limit" else []
            with cv:
                st["nodes"] += nodes; st["run"] += 1
                if up < best[0]: best[0] = up
                if status == "node_limit":
                    st["split"] += 1
                    for i, j in enumerate(kids): heapq.heappush(heap, (key + (i,), path + [j]))
                busy[0] -= 1; cv.notify_all()
    t = time.time(); ts = [threading.Thread(target=worker) for _ in range(th)]
    for x in ts: x.start()
    for x in ts: x.join()
    wall = time.time() - t
    say(f"queue, {th} threads: design {best[0]:.6f}, {st['nodes']:,} nodes ({st['nodes'] / max(r.nodes, 1):.2f} of serial), "
        f"wall {wall:.2f} s ({ser / wall:.2f}x serial), {st['run']:,} tasks run, {st['split']:,} split")
