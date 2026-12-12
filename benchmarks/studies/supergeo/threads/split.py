"""The proof split at the root into its children's subtrees, run on threads (the compiled tree releases the GIL).

python split.py <markets> <seed> <incumbent upper bound> <threads ...>

Serial: vtree.search over the groups the incumbent cannot exclude (the library's proof). Split: the root's branching
unit is the one in the fewest of those groups; each group holding it is one task, the arm less that group's markets
searched by vtree.search with one group fewer, below the incumbent less the group's cost. Tasks run in order of
reduced cost on a thread pool; a task starts from the best bound known when it starts and reports its design when it
ends. Per task: nodes and seconds. Then the totals against the serial tree.
"""
import os, sys, time, threading
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import warnings; warnings.simplefilter("ignore")
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, cover, vtree, popmusic, make_seasonal_sales_panel, prepare_pangeo_inputs
n, seed, z = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); THREADS = [int(x) for x in sys.argv[4:]] or [1, 4]
t0 = time.time()
def say(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]; Q = 2
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
rc = np.asarray(root.reduced_costs); zup = float(np.nextafter(z, np.inf))
keep = np.flatnonzero(rc <= zup - root.bound)
say(f"n {n} seed {seed}: root bound {root.bound:.6f}, incumbent {z:.6f}, {keep.size:,} groups kept")
t = time.time(); r = vtree.search(pool, root, keep, k, zup, 10**9); ser = time.time() - t
say(f"serial: {r.status}, {r.nodes:,} nodes, design {r.upper:.6f}, {ser:.2f} s")
mem = pool.members[keep]; cnt = np.bincount(mem[mem >= 0], minlength=n); u = int(np.argmin(cnt))
kids = keep[(mem == u).any(axis=1)]; kids = kids[np.argsort(rc[kids], kind="stable")]
say(f"root unit {u}: {kids.size} children")
def task(j, best_up):
    G = pool.members[j][pool.members[j] >= 0]; U = np.setdiff1d(np.arange(n), G)
    inside = ~np.isin(mem, G).any(axis=1); rows = keep[inside]; m = mem[inside]
    pos = np.full(n + 1, -1, dtype=np.int64); pos[U] = np.arange(U.size); m2 = np.where(m >= 0, pos[m], -1)
    sub = columns.ColumnPool(np.arange(U.size), m2, pool.cost[rows], pool.side_a[rows], True, pool.cost_lo[rows], pool.cost_up[rows])
    cut = best_up - float(pool.cost_lo[j])
    t = time.time()
    res = vtree.search(sub, popmusic._Duals(np.asarray(root.pi)[U], float(max(root.sigma, 0.0))), np.arange(len(sub)), k - 1, cut, 10**9)
    up = float(res.upper) + float(pool.cost_up[j]) if res.rows.size else np.inf
    return int(res.nodes), time.time() - t, up
for th in THREADS:
    best = [zup]; lock = threading.Lock(); out = [None] * kids.size
    def run(i):
        with lock: b = best[0]
        nodes, secs, up = task(int(kids[i]), b)
        with lock:
            if up < best[0]: best[0] = up
        out[i] = (nodes, secs)
    t = time.time()
    with ThreadPoolExecutor(th) as ex: list(ex.map(run, range(kids.size)))
    wall = time.time() - t; nodes = np.array([o[0] for o in out]); secs = np.array([o[1] for o in out])
    top = np.sort(nodes)[::-1]
    say(f"split, {th} threads: design {best[0]:.6f}, {nodes.sum():,} nodes ({nodes.sum() / max(r.nodes, 1):.2f} of serial), "
        f"wall {wall:.2f} s ({ser / wall:.2f}x serial), task seconds summed {secs.sum():.2f}, longest task {secs.max():.2f} s, "
        f"largest tasks' share of nodes {top[0] / nodes.sum():.2f}, {top[:5].sum() / nodes.sum():.2f} (top 5), "
        f"tasks with nodes {int((nodes > 0).sum())}/{kids.size}")
