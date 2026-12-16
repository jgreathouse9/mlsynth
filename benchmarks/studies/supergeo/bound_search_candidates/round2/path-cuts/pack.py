"""Exact minimum-weight packing (min sum of w over pairwise disjoint groups; w may be any sign, only negative
groups can help) by branch and bound over markets: the lowest undecided market is covered by one of its
candidate groups or left out. Bound: sum over undecided markets of the most negative w_g/|g| among still-feasible
groups containing it (an underestimate of what is left). Returns (value, nodes, chosen-mask list)."""
import numpy as np
from numba import njit

@njit(cache=True)
def minpack(gm, w, sz, n, node_limit):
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
        # a group is listed under its lowest market only (branch on the lowest undecided market)
        for i in range(n):
            if (m >> np.uint64(i)) & np.uint64(1):
                lst[fill[i]] = g
                fill[i] += 1
                break
    # share per market (for the bound): most negative w/|g| over groups containing it, computed per node lazily
    best = 0.0
    bestsel = np.zeros(n, np.int64) - 1
    sel = np.zeros(n, np.int64) - 1
    st_dec = np.zeros(n + 2, np.uint64)   # decided markets (covered or left out)
    st_val = np.zeros(n + 2)
    st_mkt = np.zeros(n + 2, np.int64)
    st_pos = np.zeros(n + 2, np.int64)
    nodes = 0
    d = 0
    st_dec[0] = np.uint64(0); st_val[0] = 0.0; st_mkt[0] = -1
    full = (np.uint64(1) << np.uint64(n)) - np.uint64(1) if n < 64 else ~np.uint64(0)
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
            # bound
            lb = 0.0
            for i in range(n):
                if (dec >> np.uint64(i)) & np.uint64(1):
                    continue
                mn = 0.0
                for j in range(n):
                    if j > i:
                        break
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
            if st_val[d] + lb >= best:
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
                # leave market i out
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
