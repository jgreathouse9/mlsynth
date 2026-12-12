import numpy as np, time, sys
from arm import build
import xc
n = int(sys.argv[1]); d = build(n); mem = d["members"]; rc = d["rc"]; gap = d["z"] - d["L"]
keep = np.flatnonzero(rc <= gap); order = keep[np.argsort(rc[keep])]
masks = xc.group_masks(mem); sizes = (mem >= 0).sum(1); K = n // 4
for m in (20, 41, 60, 100, 138, 139, 200, 300, 600, 1403):
    if m > order.size: break
    g = order[:m]
    for tgt in (K - 2, K - 1, K):
        t = time.time(); b, nodes, comp = xc.max_packing(masks[g], sizes[g], n, tgt, 10**8); t1 = time.time() - t
        print(m, "target", tgt, "reached" if b >= tgt else "no", nodes, comp, f"{t1*1e3:.2f}ms")
