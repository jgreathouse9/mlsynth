"""Exact minimum-weight packing over a small group set, with conservative pruning (see cand_pack.py's docstring).
w must be on a dyadic grid so every packing's sum is exact in doubles; then the returned value is the exact
minimum over packings of the grid weights. Two pruning bounds, both lower bounds on what a subtree can add:
 A: -(sum of u_i over undecided markets) for a u >= 0 with sum_{i in g} u_i >= -w_g for every negative g;
 B: sum over undecided markets of min(0, min w_g/|g|) over still-feasible groups through it.
A subtree is pruned only if fl(st_val + lb) >= best + delta, delta far above the rounding of the bound itself."""
import numpy as np
from numba import njit

@njit(cache=True)
def minpack2(gm, w, sz, u, n, delta, node_limit):
    NF = gm.size
    cnt = np.zeros(n, np.int64)
    for g in range(NF):
        m = gm[g]
        for i in range(n):
            if (m >> np.uint64(i)) & np.uint64(1):
                cnt[i] += 1
                break
    start = np.zeros(n + 1, np.int64)
    for i in range(n):
        start[i + 1] = start[i] + cnt[i]
    lst = np.empty(start[n], np.int64)
    fill = start[:-1].copy()
    order = np.argsort(w)
    for t in range(NF):
        g = order[t]
        m = gm[g]
        for i in range(n):
            if (m >> np.uint64(i)) & np.uint64(1):
                lst[fill[i]] = g
                fill[i] += 1
                break
    best = 0.0
    bestsel = np.zeros(n, np.int64) - 1
    sel = np.zeros(n, np.int64) - 1
    st_dec = np.zeros(n + 2, np.uint64)
    st_val = np.zeros(n + 2)
    st_mkt = np.zeros(n + 2, np.int64)
    st_pos = np.zeros(n + 2, np.int64)
    nodes = 0
    d = 0
    full = (np.uint64(1) << np.uint64(n)) - np.uint64(1) if n < 64 else ~np.uint64(0)
    st_mkt[0] = -1
    while d >= 0:
        if st_mkt[d] == -1:
            nodes += 1
            if nodes > node_limit:
                return 1.0, nodes, bestsel
            dec = st_dec[d]
            if st_val[d] < best:
                best = st_val[d]
                for t in range(n):
                    bestsel[t] = sel[t] if t < d else -1
            if dec == full:
                d -= 1
                continue
            ua = 0.0
            for i in range(n):
                if not ((dec >> np.uint64(i)) & np.uint64(1)):
                    ua += u[i]
            if st_val[d] - ua * (1.0 + 1e-9) >= best + delta:
                d -= 1
                continue
            lb = 0.0
            for i in range(n):
                if (dec >> np.uint64(i)) & np.uint64(1):
                    continue
                mn = 0.0
                for j in range(i + 1):
                    if (dec >> np.uint64(j)) & np.uint64(1):
                        continue
                    for t in range(start[j], start[j + 1]):
                        g = lst[t]
                        if w[g] >= 0.0:
                            break
                        m = gm[g]
                        if ((m >> np.uint64(i)) & np.uint64(1)) and not (m & dec):
                            v = w[g] / sz[g]
                            if v < mn:
                                mn = v
                lb += mn
            if st_val[d] + lb * (1.0 + 1e-9) >= best + delta:
                d -= 1
                continue
            low = 0
            while (dec >> np.uint64(low)) & np.uint64(1):
                low += 1
            st_mkt[d] = low
            st_pos[d] = start[low]
        i = st_mkt[d]
        dec = st_dec[d]
        moved = False
        while st_pos[d] <= start[i + 1]:
            if st_pos[d] == start[i + 1]:
                st_pos[d] += 1
                st_dec[d + 1] = dec | (np.uint64(1) << np.uint64(i))
                st_val[d + 1] = st_val[d]
                st_mkt[d + 1] = -1
                sel[d] = -1
                d += 1
                moved = True
                break
            g = lst[st_pos[d]]
            st_pos[d] += 1
            if w[g] >= 0.0:
                st_pos[d] = start[i + 1]
                continue
            if gm[g] & dec:
                continue
            st_dec[d + 1] = dec | gm[g]
            st_val[d + 1] = st_val[d] + w[g]
            st_mkt[d + 1] = -1
            sel[d] = g
            d += 1
            moved = True
            break
        if not moved:
            st_mkt[d] = -1
            d -= 1
    return best, nodes, bestsel
