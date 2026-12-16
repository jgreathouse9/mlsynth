"""Exact min-sum exact cover over a small group set F with a cutoff (branch and bound, numba).
value(D) = sum_{g in D} w_g + sigma*(|D|-k), |D| >= k required; returns min(cutoff, min_D value) plus node count.
Pruning: partial + per-market lower bound (sum over uncovered markets of min w_g/|g| over still-feasible g) +
sigma*max(0, count + ceil(r/(2Q)) - k) >= cutoff. Floats: the bound is used with w rounded down and the final
value compared conservatively by the caller (see bound.py)."""
import numpy as np
from numba import njit

@njit(cache=True)
def _popc(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c

@njit(cache=True)
def solve(gm, w, sz, n, k, sigma, maxg, cutoff, node_limit):
    # gm: uint64 masks of F's groups, w: weights >= 0, sz: sizes
    NF = gm.size
    full = (np.uint64(1) << np.uint64(n)) - np.uint64(1) if n < 64 else ~np.uint64(0)
    # per-market lists
    cnt = np.zeros(n, np.int64)
    for g in range(NF):
        m = gm[g]
        for i in range(n):
            if (m >> np.uint64(i)) & np.uint64(1):
                cnt[i] += 1
    start = np.zeros(n + 1, np.int64)
    for i in range(n):
        start[i + 1] = start[i] + cnt[i]
    lst = np.empty(start[n], np.int64)
    fill = start[:-1].copy()
    # sort each list by w ascending: insert in global order of w
    order = np.argsort(w)
    for t in range(NF):
        g = order[t]
        m = gm[g]
        for i in range(n):
            if (m >> np.uint64(i)) & np.uint64(1):
                lst[fill[i]] = g
                fill[i] += 1
    best = cutoff
    # explicit stack DFS
    depth_max = n
    st_mask = np.zeros(depth_max + 1, np.uint64)
    st_val = np.zeros(depth_max + 1)
    st_cnt = np.zeros(depth_max + 1, np.int64)
    st_mkt = np.zeros(depth_max + 1, np.int64)
    st_pos = np.zeros(depth_max + 1, np.int64)
    nodes = 0
    d = 0
    st_mask[0] = np.uint64(0); st_val[0] = 0.0; st_cnt[0] = 0; st_mkt[0] = -1
    per = np.empty(n)
    while d >= 0:
        if st_mkt[d] == -1:
            nodes += 1
            if nodes > node_limit:
                return -1.0, nodes
            cov = st_mask[d]
            if cov == full:
                v = st_val[d] + sigma * (st_cnt[d] - k) if st_cnt[d] >= k else np.inf
                if v < best:
                    best = v
                d -= 1
                continue
            # choose market with fewest feasible groups; compute LB
            lb = 0.0
            bi = -1; bc = 1 << 60
            r = 0
            dead = False
            for i in range(n):
                if (cov >> np.uint64(i)) & np.uint64(1):
                    continue
                r += 1
                c = 0; mn = np.inf
                for t in range(start[i], start[i + 1]):
                    g = lst[t]
                    if gm[g] & cov:
                        continue
                    if w[g] / sz[g] < mn:
                        mn = w[g] / sz[g]
                    c += 1
                if c == 0:
                    dead = True
                    break
                lb += mn
                if c < bc:
                    bc = c; bi = i
            if dead:
                d -= 1
                continue
            need = (r + maxg - 1) // maxg
            pen = sigma * (st_cnt[d] + need - k)
            if pen < 0.0:
                pen = 0.0
            if st_val[d] + lb + pen >= best:
                d -= 1
                continue
            st_mkt[d] = bi
            st_pos[d] = start[bi]
        # advance at depth d
        i = st_mkt[d]
        cov = st_mask[d]
        moved = False
        while st_pos[d] < start[i + 1]:
            g = lst[st_pos[d]]
            st_pos[d] += 1
            if gm[g] & cov:
                continue
            nv = st_val[d] + w[g]
            if nv >= best:
                break  # lists sorted by w ascending
            st_mask[d + 1] = cov | gm[g]
            st_val[d + 1] = nv
            st_cnt[d + 1] = st_cnt[d] + 1
            st_mkt[d + 1] = -1
            d += 1
            moved = True
            break
        if not moved:
            st_mkt[d] = -1
            d -= 1
    return best, nodes
