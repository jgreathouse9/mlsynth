"""Conflict fixing in the volume tree against the library's tree, proofs from the optimum.

Usage: python dualfix.py <markets> [table 0|1] [node limit]

The library drops a group G at a node when L + rc_G reaches the target (reduced-cost fixing). With G forced in,
every group that shares a market with G is out, so the Lagrangian bound at the same multipliers is
L + max(rc_G, 0) + N_G, N_G the sum of -rc_H over the groups H != G with rc_H < 0 that clash with G. The patched
tree drops G when that reaches the target, raises L by -rc_G for each dropped group of negative reduced cost,
repeats until no group goes, and prunes the node when the raised L reaches the target. The patch is applied to the
source of ``vtree._tree`` at run time; its tests use a relative slack of 1e-12, not the library's rounding bounds,
so its node counts are a measurement and its proofs are not certificates.
"""
import inspect, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from numba import njit
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs, vtree

n = int(sys.argv[1]); TAB = int(sys.argv[2]) if len(sys.argv) > 2 else 1; Q = 2
LIMIT = int(float(sys.argv[3])) if len(sys.argv) > 3 else 10**8
OLD = """            nopen[d] = m
        for u in range(n):
            cnt[u] = 0
"""
NEW = """            nopen[d] = m
        changed = True
        while changed:
            changed = False
            nn = 0
            for i in range(nopen[d]):
                if rcl[i] < 0.0:
                    act[nn] = buf[off[d] + i]
                    rcv[nn] = rcl[i]
                    nn += 1
            m = 0
            gain = 0.0
            for i in range(nopen[d]):
                j = buf[off[d] + i]
                lo = rcl[i]
                add = lo if lo > 0.0 else 0.0
                for q in range(nn):
                    h = act[q]
                    if h != j:
                        for w in range(Wd):
                            if gm[j, w] & gm[h, w] != np.uint64(0):
                                add -= rcv[q]
                                break
                if (L + add + f_lo) * (1.0 - 1e-12) >= tgt:
                    if lo < 0.0:
                        gain -= lo
                        changed = True
                    continue
                buf[off[d] + m] = j
                rcl[m] = lo
                m += 1
            nopen[d] = m
            L += gain
        if (L + f_lo) * (1.0 - 1e-12) >= tgt:
            ncand[d] = 0
            if d == 0:
                break
            d -= 1
            continue
        for u in range(n):
            cnt[u] = 0
"""
src = inspect.getsource(vtree._tree.py_func)
assert src.count(OLD) == 1
GATE = "        if fix:      "                 # the library's fixing compacts the groups and not their reduced costs,
assert src.count(GATE) == 1                    # and the rule below contains it: switch it off in the patched tree
src = src[src.index("def _tree"):].replace(OLD, NEW).replace(GATE, "        if False:    ")
ns = dict(vars(vtree)); exec(src, ns)
patched = njit(nogil=True)(ns["_tree"]); library = vtree._tree

t0 = time.time()
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
t = time.time(); design, info = columns.solve_exact(idx, Y, Q); t_exact = time.time() - t
z = float(info["objective_upper"])
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
L = float(root.bound)
keep = np.flatnonzero(np.asarray(root.reduced_costs) <= (z - L) * (1 + 1e-9))
print(f"n {n}: {len(pool):,} groups, root bound {L:.6f}, optimum {z:.6f} (gap {100 * (1 - L / z):.2f}%), "
      f"{keep.size:,} groups within the gap; solve_exact {t_exact:.1f}s, status {info.get('status')}, "
      f"search {info.get('search')}, nodes {info.get('search_nodes')}", flush=True)
kw = dict(table_entries=None if TAB else 0)
for name, fn in (("warm", library), ("warm", patched)):          # compile both before timing
    vtree._tree = fn; vtree.search(pool, root, keep[:50], k, z, 10, **kw)
for name, fn in (("library tree", library), ("conflict fixing", patched)):
    vtree._tree = fn
    for up, what in ((z * (1 + 1e-12), "proof from the optimum"), (z * 1.05, "from 5% above the optimum")):
        kp = np.flatnonzero(np.asarray(root.reduced_costs) <= (up - L) * (1 + 1e-9))
        t = time.time(); r = vtree.search(pool, root, kp, k, up, LIMIT, **kw)
        print(f"  {name:16s} {what}: {r.status}, nodes {int(r.nodes):,}, group visits {int(r.work):,}, "
              f"upper {r.upper:.6f}, {time.time() - t:.3f}s", flush=True)
