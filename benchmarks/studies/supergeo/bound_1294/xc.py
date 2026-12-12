"""Exact packing oracle on small pools of groups held as 64-bit masks (n <= 64): the largest number of disjoint
groups, with an early exit at a target, by depth-first search on the uncovered market with the fewest groups, a
market being allowed to stay uncovered (skip) while enough markets remain."""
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
    """Largest number of disjoint groups among ``masks`` (each of ``sizes`` markets), stopping once ``target`` is
    reached, and abandoning any branch that cannot reach it (so the value returned is exact only when it is at least
    ``target``; otherwise it says no packing of ``target`` groups exists). Returns (best, nodes, complete)."""
    m = masks.size
    full = np.uint64(0)
    for u in range(n): full |= np.uint64(1) << np.uint64(u)
    minsz = 64
    for i in range(m):
        if sizes[i] < minsz: minsz = sizes[i]
    # per-market lists
    cnt = np.zeros(n, np.int64)
    for i in range(m):
        for u in range(n):
            if masks[i] >> np.uint64(u) & np.uint64(1): cnt[u] += 1
    start = np.zeros(n + 1, np.int64)
    for u in range(n): start[u + 1] = start[u] + cnt[u]
    lst = np.empty(start[n], np.int64); pos = start[:n].copy()
    for i in range(m):
        for u in range(n):
            if masks[i] >> np.uint64(u) & np.uint64(1):
                lst[pos[u]] = i; pos[u] += 1
    best = 0; nodes = 0
    D = n + 2
    free = np.zeros(D, np.uint64)      # markets neither covered nor skipped
    cov = np.zeros(D, np.uint64)       # markets covered
    mk = np.zeros(D, np.int64); it = np.zeros(D, np.int64); cntd = np.zeros(D, np.int64)
    d = 0; free[0] = full; cov[0] = np.uint64(0); cntd[0] = 0
    mk[0] = -1
    while d >= 0:
        if mk[d] == -1:
            nodes += 1
            if nodes > node_limit: return best, nodes, False
            if cntd[d] > best:
                best = cntd[d]
                if best >= target: return best, nodes, True
            # bound: every further group needs at least one free market... groups use only free markets
            rem = _pc(free[d])
            if cntd[d] + rem // minsz <= best or cntd[d] + rem // minsz < target:
                d -= 1; continue
            # choose the free market with the fewest groups inside free
            bu = -1; bc = 1 << 60
            f = free[d]
            for u in range(n):
                if f >> np.uint64(u) & np.uint64(1):
                    c = 0
                    for q in range(start[u], start[u + 1]):
                        g = masks[lst[q]]
                        if g & ~f == np.uint64(0): c += 1
                    if c < bc:
                        bc = c; bu = u
                        if c == 0: break
            if bu < 0:
                d -= 1; continue
            mk[d] = bu; it[d] = start[bu] - 1     # it = start-1 means "skip the market" tried first? try groups first
            it[d] = start[bu]
        u = mk[d]
        f = free[d]
        advanced = False
        while it[d] < start[u + 1]:
            g = masks[lst[it[d]]]; it[d] += 1
            if g & ~f == np.uint64(0):
                free[d + 1] = f & ~g; cov[d + 1] = cov[d] | g; cntd[d + 1] = cntd[d] + 1; mk[d + 1] = -1
                d += 1; advanced = True
                break
        if advanced: continue
        if it[d] == start[u + 1]:                 # last: leave the market uncovered
            it[d] += 1
            free[d + 1] = f & ~(np.uint64(1) << np.uint64(u)); cov[d + 1] = cov[d]; cntd[d + 1] = cntd[d]; mk[d + 1] = -1
            d += 1
            continue
        d -= 1
    return best, nodes, True

def group_masks(mem):
    m = np.zeros(mem.shape[0], np.uint64)
    for j in range(mem.shape[1]):
        ok = mem[:, j] >= 0
        m[ok] |= np.uint64(1) << mem[ok, j].astype(np.uint64)
    return m
