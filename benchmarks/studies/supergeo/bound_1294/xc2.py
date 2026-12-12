"""Exact packing oracle for pools of groups held as multi-word bit masks (any n). ``max_packing`` answers: do
``target`` disjoint groups exist in the pool? Depth-first on the free market with the fewest groups that still fit;
a market may be left uncovered (it leaves the free set); a branch is abandoned when the groups placed plus the
free markets over the smallest group size cannot reach the target."""
import numpy as np
from numba import njit

@njit(cache=True)
def _pc(x):
    c = 0
    while x:
        x &= x - np.uint64(1); c += 1
    return c

@njit(cache=True)
def max_packing(masks, sizes, n, target, node_limit):
    """(best reached, nodes, complete). ``best >= target`` means a packing of ``target`` groups exists; with
    ``complete`` and ``best < target`` none does."""
    m, W = masks.shape
    minsz = 1 << 30
    for i in range(m):
        if sizes[i] < minsz: minsz = sizes[i]
    if m == 0: return 0, 0, True
    cnt = np.zeros(n, np.int64)
    for i in range(m):
        for w in range(W):
            x = masks[i, w]; u = 64 * w
            while x:
                if x & np.uint64(1): cnt[u] += 1
                x >>= np.uint64(1); u += 1
    start = np.zeros(n + 1, np.int64)
    for u in range(n): start[u + 1] = start[u] + cnt[u]
    lst = np.empty(start[n], np.int64); pos = start[:n].copy()
    for i in range(m):
        for w in range(W):
            x = masks[i, w]; u = 64 * w
            while x:
                if x & np.uint64(1):
                    lst[pos[u]] = i; pos[u] += 1
                x >>= np.uint64(1); u += 1
    best = 0; nodes = 0
    D = n + 2
    free = np.zeros((D, W), np.uint64)
    mk = np.full(D, -1, np.int64); it = np.zeros(D, np.int64); cntd = np.zeros(D, np.int64)
    for u in range(n): free[0, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
    d = 0
    while d >= 0:
        if mk[d] == -1:
            nodes += 1
            if nodes > node_limit: return best, nodes, False
            if cntd[d] > best:
                best = cntd[d]
                if best >= target: return best, nodes, True
            rem = 0
            for w in range(W): rem += _pc(free[d, w])
            if cntd[d] + rem // minsz < target:
                d -= 1; continue
            bu = -1; bc = 1 << 60
            for u in range(n):
                if free[d, u >> 6] >> np.uint64(u & 63) & np.uint64(1):
                    c = 0
                    for q in range(start[u], start[u + 1]):
                        g = lst[q]; fit = True
                        for w in range(W):
                            if masks[g, w] & ~free[d, w] != np.uint64(0):
                                fit = False; break
                        if fit: c += 1
                    if c < bc:
                        bc = c; bu = u
                        if c == 0: break
            if bu < 0:
                d -= 1; continue
            mk[d] = bu; it[d] = start[bu]
        u = mk[d]
        advanced = False
        while it[d] < start[u + 1]:
            g = lst[it[d]]; it[d] += 1
            fit = True
            for w in range(W):
                if masks[g, w] & ~free[d, w] != np.uint64(0):
                    fit = False; break
            if fit:
                for w in range(W): free[d + 1, w] = free[d, w] & ~masks[g, w]
                cntd[d + 1] = cntd[d] + 1; mk[d + 1] = -1
                d += 1; advanced = True
                break
        if advanced: continue
        if it[d] == start[u + 1]:
            it[d] += 1
            for w in range(W): free[d + 1, w] = free[d, w]
            free[d + 1, u >> 6] &= ~(np.uint64(1) << np.uint64(u & 63))
            cntd[d + 1] = cntd[d]; mk[d + 1] = -1
            d += 1
            continue
        d -= 1
    return best, nodes, True

def group_masks(mem, n):
    W = (n + 63) // 64
    m = np.zeros((mem.shape[0], W), np.uint64)
    for j in range(mem.shape[1]):
        ok = np.flatnonzero(mem[:, j] >= 0); u = mem[ok, j]
        np.bitwise_or.at(m, (ok, u >> 6), np.uint64(1) << (u & 63).astype(np.uint64))
    return m
