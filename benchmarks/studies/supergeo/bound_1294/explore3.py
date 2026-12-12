import numpy as np, sys
from arm import build
n = int(sys.argv[1]); d = build(n)
mem = d["members"]; rc = d["rc"]; cost = d["cost"]; L = float(d["L"]); z = float(d["z"])
des = np.load(f"design_{n}.npy", allow_pickle=True)
key = {tuple(sorted(int(v) for v in m if v >= 0)): i for i, m in enumerate(mem)}
ids = [key[tuple(sorted(int(v) for v in g["members"]))] for g in des]
r = np.sort(rc[ids]); print("optimal design's reduced costs, sorted:", np.round(r, 4), "sum", r.sum(), "gap", z - L)
print("ranks of its groups in rc order:", np.sort(np.argsort(np.argsort(rc))[ids]))
print("costs:", np.round(np.sort(cost[ids]), 3))
