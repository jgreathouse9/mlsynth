"""Where POPMUSIC's nodes go and where its improvements come from (jgreathouse9/mlsynth#1325).

python profile.py <markets> <seed> <start|tree> [out.json]

Runs ``popmusic.improve`` with the estimator's default budgets (1,000,000 nodes, 5e9 group visits) on a seasonal
Q = 2 arm (or, with FREIGHT=<cargo_data_parallel.csv>, on the n largest airports' freight), from one of two designs:
start   ``cover.start_design``, the design the exact path hands POPMUSIC by default;
tree    ``vtree.search`` with no incumbent and 200,000 nodes over the 200 n groups of least reduced cost.
Every subproblem is recorded through wrappers on ``popmusic.cluster`` and ``vtree.search`` (the library is not
changed): its pass (the cluster size asked for), its markets and groups, the node cap it was given, the nodes and
group visits it used, its seconds, how it ended, and the cost it removed when its cover was taken. One line is
written per pass as it ends; the table per size and the totals follow, and the records go to ``out.json``.
"""
import json, os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, config, cover, popmusic, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs

n, seed, start = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
out = sys.argv[4] if len(sys.argv) > 4 else None
Q, t0 = 2, time.time()
def say(msg): print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)
FREIGHT = os.environ.get("FREIGHT")
if FREIGHT:
    # The airport freight arm: ``data/RawData/cargo_data_parallel.csv`` of github.com/jgreathouse9/GSUmetricspolicy
    # (monthly freight and mail by airport, December 2006 to July 2024; values written as "3,266k" or "1.2m"). The
    # n airports with every month present and the largest mean, in millions, every month in the window; the seed
    # is not used.
    import pandas as pd
    def value(x):
        x = str(x).replace(",", "").strip(); unit = {"k": 1e3, "m": 1e6, "b": 1e9}
        try:
            return float(x[:-1]) * unit[x[-1].lower()] if x and x[-1].lower() in unit else float(x)
        except ValueError:
            return np.nan
    raw = pd.read_csv(FREIGHT)
    raw["v"] = raw["freight_mail_value"].map(value); raw["t"] = pd.to_datetime(raw["month_year"], format="%B %Y")
    wide = raw.pivot_table(index="airport", columns="t", values="v").sort_index(axis=1)
    wide = wide[wide.notna().all(axis=1)]
    wide = wide.loc[wide.mean(axis=1).sort_values(ascending=False).index[:n]].sort_index()
    assert len(wide) == n, f"only {len(wide)} airports with a complete series"
    idx, Y = np.arange(n), wide.to_numpy(dtype=float) / 1e6
else:
    panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
    inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
    idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
say(f"n {n} seed {seed}: {len(pool):,} groups, root bound {float(root.bound):.6f}")
if start == "start":
    r = cover.start_design(pool, root, k, Q)
else:
    rc = np.asarray(root.reduced_costs, dtype=float); count = min(rc.size, 200 * n)
    r = vtree.search(pool, root, np.flatnonzero(rc <= np.partition(rc, count - 1)[count - 1]), k, np.inf, 200_000)
rows0 = np.asarray(r.rows, dtype=np.int64)
assert rows0.size, "no design to start from"
z0 = float(columns._incumbent(pool, [rows0])[0])
say(f"{start} design: {z0:.6f} ({100 * (z0 / float(root.bound) - 1):.2f}% above the root bound), {r.nodes:,} nodes")

recs, calls, state = [], {}, dict(dim=None, t=time.time())
real_cluster, real_search = popmusic.cluster, vtree.search
def cluster(cent, sizes, at, dim):
    if dim != state["dim"]:
        flush(state["dim"]); state["dim"] = dim
    calls[dim] = calls.get(dim, 0) + 1
    return real_cluster(cent, sizes, at, dim)
def search(sub, duals, keep, floor, best_up, limit, **kw):
    t = time.perf_counter(); res = real_search(sub, duals, keep, floor, best_up, limit, **kw)
    took = bool(res.rows.size) and float(res.upper) < float(best_up)
    recs.append(dict(dim=state["dim"], markets=int(sub.unit_indices.size), groups=int(len(sub)), cap=int(limit),
                     nodes=int(res.nodes), work=int(res.work), seconds=time.perf_counter() - t, status=res.status,
                     took=took, removed=float(best_up) - float(res.upper) if took else 0.0, at=time.time() - state["t"]))
    return res
def flush(dim):
    if dim is None: return
    rs = [x for x in recs if x["dim"] == dim]
    say(f"pass {dim:3d}: {len(rs):3d} subproblems, {calls.get(dim, 0) - len(rs):3d} skipped, "
        f"{sum(x['nodes'] for x in rs):9,} nodes, {sum(x['seconds'] for x in rs):6.1f} s, "
        f"{sum(x['status'] != 'proved' for x in rs):2d} stopped by a cap, {sum(x['took'] for x in rs):2d} covers, "
        f"cost removed {sum(x['removed'] for x in rs):.6f}")
popmusic.cluster, vtree.search = cluster, search
paths = np.asarray(Y, dtype=float)[idx]; state["t"] = time.time()
try:
    pm = popmusic.improve(pool, root, k, Q, rows0, paths - paths.mean(axis=1, keepdims=True),
                          config.DESIGN_POPMUSIC_NODE_LIMIT, work_limit=config.DESIGN_POPMUSIC_WORK_LIMIT)
finally:
    popmusic.cluster, vtree.search = real_cluster, real_search
flush(state["dim"])
tot = sum(x["nodes"] for x in recs); sec = sum(x["seconds"] for x in recs)
took = [x for x in recs if x["took"]]
paying = {x["dim"] for x in took}
dead = sum(x["nodes"] for x in recs if x["dim"] not in paying)
lost = sum(x["nodes"] for x in recs if not x["took"])
capped = [x for x in recs if x["status"] != "proved"]
last = max((i for i, x in enumerate(recs) if x["took"]), default=None)
after = sum(x["nodes"] for x in recs[last + 1:]) if last is not None else tot
say(f"POPMUSIC: {float(pm['start_upper']):.6f} -> {float(pm['upper']):.6f} "
    f"({100 * (1 - float(pm['upper']) / float(pm['start_upper'])):.2f}% removed; "
    f"{100 * (float(pm['upper']) / float(root.bound) - 1):.2f}% above the root bound), {pm['passes']} passes, "
    f"{pm['subproblems']} subproblems, {pm['skipped']} skipped, {pm['improved']} covers, {pm['nodes']:,} nodes, "
    f"{pm['work']:,} visits, {pm['seconds']:.1f} s")
say(f"nodes: {tot:,} in all; {dead:,} ({100 * dead / max(tot, 1):.1f}%) at sizes that took no cover; "
    f"{lost:,} ({100 * lost / max(tot, 1):.1f}%) in subproblems that took no cover; "
    f"{sum(x['nodes'] for x in capped):,} ({100 * sum(x['nodes'] for x in capped) / max(tot, 1):.1f}%) in "
    f"{len(capped)} subproblems stopped by a cap ({sum(x['took'] for x in capped)} of them took a cover); "
    f"{after:,} ({100 * after / max(tot, 1):.1f}%) after the last cover")
if took:
    say(f"covers: first at {took[0]['at']:.1f} s (size {took[0]['dim']}), last at {took[-1]['at']:.1f} s (size "
        f"{took[-1]['dim']}); sizes that paid: {sorted(paying)}")
if out:
    json.dump(dict(markets=n, seed=seed, start=start, root=float(root.bound), start_cost=z0,
                   end_cost=float(pm["upper"]), calls={str(a): b for a, b in calls.items()}, subproblems=recs,
                   trace=[list(map(int, x)) for x in pm["trace"]], seconds=float(pm["seconds"])), open(out, "w"))
