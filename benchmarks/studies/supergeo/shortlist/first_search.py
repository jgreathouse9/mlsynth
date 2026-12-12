"""The volume tree as the first search, against solve_exact's default stages, end to end.

python first_search.py <seasonal|grouped> <markets> <seed> <baseline|tree>[_stages] [K]

baseline  ``columns.solve_exact`` with the estimator's default budgets; its stage lines, stamped.
tree      every group scored and the root LP, then ``vtree.search`` with no incumbent and 200,000 nodes over the
          midpoint list (the K nearest disjoint pairs of every pair, K = 5 by default) and over the groups of least
          reduced cost, as many as the list; then ``solve_exact`` with the same budgets from the cheaper of the two
          designs (``start=``). solve_exact scores the groups and solves the root LP again; NET is the total less
          that repeat.
Panels: ``seasonal`` is make_seasonal_sales_panel (T = 60, design window 42). ``grouped`` is the grouped factor model
of strata_twins.py (4 communities, spread 0.25, masking 1.0, design window 52).
With ``_stages`` the run stops early: ``tree_stages`` after the tree's two designs, ``baseline_stages`` after
solve_exact's first POPMUSIC (a whole default run at 120 markets takes about 1,100 s and is not repeated).
Each line is written as its stage ends: seconds since the start, then the stage.
"""
import os, sys, time, math, itertools, logging, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, strata, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs
kind, n, seed, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
K = int(sys.argv[5]) if len(sys.argv) > 5 else 5
STAGES = mode.endswith("_stages")                  # stop after the first stages: the tree's designs, or POPMUSIC
mode = mode.replace("_stages", "")
Q, NODES, t0 = 2, 200_000, time.time()
def say(msg): print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)
class H(logging.Handler):
    def emit(self, r):
        m = r.getMessage()
        if " nodes/s" not in m: say(m[:240])
        if STAGES and m.startswith("POPMUSIC on the proof's start: ") and "->" in m:
            say("END stages only"); os._exit(0)
lg = logging.getLogger("mlsynth.utils.pangeo_helpers"); lg.setLevel(logging.INFO); lg.addHandler(H()); lg.propagate = False
if kind == "seasonal":
    panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
    inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
    idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
else:
    rng = np.random.default_rng(seed); r_, KC, TD, BURN = 4, 4, 52, 200
    e = rng.standard_normal((r_ + 2, 2 * TD + BURN)); F = np.zeros_like(e)
    for t in range(1, F.shape[1]): F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, BURN:]; z = np.repeat(np.arange(KC), n // KC)
    lam = rng.normal(0, math.sqrt(9 / r_), (KC, r_))[z] + rng.normal(0, 0.25 * 1.5, (n, r_))
    Y = (lam @ F[:r_] + rng.normal(0, 1.0 * 1.5, (n, 2)) @ F[r_:] + rng.standard_normal((n, 2 * TD)))[:, :TD]
    idx = np.arange(n)
f = config.PANGEOConfig.model_fields
kw = {k: f[k].default for k in ("search_node_limit", "popmusic_node_limit", "certify_node_limit")}
say(f"{kind} n {n} seed {seed} mode {mode} budgets {kw}")
start, repeat = None, 0.0
if mode == "tree":
    pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
    repeat = time.time() - t0
    say(f"TREE scored {len(pool):,} groups and root LP, bound {float(root.bound):.6f}")
    X = strata.cost_rows(Y[idx], "ss_res")
    pairs = np.array(list(itertools.combinations(range(n), 2))); M = (X[pairs[:, 0]] + X[pairs[:, 1]]) / 2
    order = np.argsort(((M[:, None, :] - M[None, :, :]) ** 2).sum(2), axis=1) if len(pairs) <= 2000 else None
    if order is None:
        from sklearn.neighbors import NearestNeighbors
        order = NearestNeighbors(n_neighbors=min(K + 2 * n, len(pairs))).fit(M).kneighbors(M, return_distance=False)
    quads = set()
    for p in range(len(pairs)):
        a, b = pairs[p]; got = 0
        for r in order[p][1:]:
            c, d = pairs[r]
            if c in (a, b) or d in (a, b): continue
            quads.add(tuple(sorted((int(a), int(b), int(c), int(d))))); got += 1
            if got == K: break
    lists = {"midpoint": np.array(sorted(columns.column_index(g, n) for g in quads), dtype=np.int64)}
    lists["reduced cost"] = np.sort(np.argsort(np.asarray(root.reduced_costs), kind="stable")[:lists["midpoint"].size])
    best = None
    for name, keep in lists.items():
        r = vtree.search(pool, root, keep, k, np.inf, NODES)
        say(f"TREE {name} list of {keep.size:,}: {r.status}, {int(r.nodes):,} nodes, design {r.upper:.6f}")
        if r.rows.size and (best is None or r.upper < best[0]): best = (r.upper, pool.candidates(r.rows))
    start = best[1] if best else None
    del pool
    if STAGES:
        say("END stages only"); sys.exit(0)
d, info = columns.solve_exact(idx, Y, Q, verbose=True, start=start, **kw)
tot = time.time() - t0
say(f"END {kind} n {n} seed {seed} mode {mode}: design {info['objective_value']:.6f} bound "
    f"{info.get('dual_bound', float('nan'))} gap {info.get('mip_gap')} status {info.get('status')} search "
    f"{info.get('search')} total {tot:.1f}s NET {tot - (repeat if mode == 'tree' else 0):.1f}s")
