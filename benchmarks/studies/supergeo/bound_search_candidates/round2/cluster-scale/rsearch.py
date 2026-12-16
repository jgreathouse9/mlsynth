"""Exact-cover search with a cutoff over S's traces (S may be every market).

prove(U, b): True only if every exact cover of the uncovered set U by traces costs at least b (weights rho+ >= 0,
in exact arithmetic). Traces with rho+ >= b need not be listed. Branch on the uncovered market with the fewest
traces of weight < b that fit; prune when the sum of the markets' shares h_i(U) = min over fitting traces of
rho+/|t| (capped at b/maxsz) reaches b. Budgets passed to children are rounded up, so a child's claim plus the
trace's weight bounds the parent's in exact arithmetic. A memo keeps, per U, the largest b proved (a valid lower
bound on U's least cover); node cap -> False (unsure), which is always safe.
"""
import numpy as np
from numba import njit

ETA = 5e-324
C4 = 2.0 ** -51


@njit(inline='always')
def dn(s):
    return s - (abs(s) * C4 + ETA)


@njit(inline='always')
def up(s):
    return s + (abs(s) * C4 + ETA)


@njit(cache=True)
def _hash(key, mask):
    x = key * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    return np.int64(x & np.uint64(mask))


@njit(cache=True)
def _memo_get(keys, vals, key, hmask):
    i = _hash(key, hmask)
    for _ in range(8):
        k = keys[i]
        if k == key:
            return vals[i]
        if k == 0:
            return -1.0
        i = (i + 1) & hmask
    return -1.0


@njit(cache=True)
def _memo_put(keys, vals, key, v, hmask):
    i = _hash(key, hmask)
    i0 = i
    for _ in range(8):
        k = keys[i]
        if k == key:
            if v > vals[i]:
                vals[i] = v
            return
        if k == 0:
            keys[i] = key
            vals[i] = v
            return
        i = (i + 1) & hmask
    keys[i0] = key
    vals[i0] = v


@njit(cache=True)
def _prove(U, b, tm, tw, tsh, lptr, lidx, s, maxsz, keys, vals, hmask, cnt, limit, cand, depth):
    if U == np.uint64(0):
        return b <= 0.0
    if b <= 0.0:
        return True
    m = _memo_get(keys, vals, U, hmask)
    if m >= b:
        return True
    cnt[0] += 1
    if cnt[0] > limit:
        return False
    cap = dn(b / maxsz)
    hs = 0.0
    best_i = -1
    best_c = 1 << 30
    for i in range(s):
        if not (U >> np.uint64(i)) & np.uint64(1):
            continue
        h = cap
        c = 0
        for p in range(lptr[i], lptr[i + 1]):
            j = lidx[p]
            if tw[j] >= b:
                break
            if tm[j] & ~U:
                continue
            c += 1
            if tsh[j] < h:
                h = tsh[j]
        if c == 0:
            _memo_put(keys, vals, U, b, hmask)
            return True
        hs = dn(hs + h)
        if c < best_c:
            best_c = c
            best_i = i
    if hs >= b:
        _memo_put(keys, vals, U, b, hmask)
        return True
    # collect candidates for best_i into this depth's slice of cand
    base = depth * cand.shape[1]
    nc = 0
    for p in range(lptr[best_i], lptr[best_i + 1]):
        j = lidx[p]
        if tw[j] >= b:
            break
        if tm[j] & ~U:
            continue
        cand[depth, nc] = j
        nc += 1
    for q in range(nc):
        j = cand[depth, q]
        if not _prove(U & ~tm[j], up(b - tw[j]), tm, tw, tsh, lptr, lidx, s, maxsz, keys, vals, hmask, cnt,
                      limit, cand, depth + 1):
            return False
    _memo_put(keys, vals, U, b, hmask)
    return True


class Searcher:
    """Holds the traces (masks over S, weights rho+ sorted ascending) and the memo across calls."""

    def __init__(self, tm, tw, s, maxsz, memo_log2=22):
        o = np.argsort(tw, kind='stable')
        self.tm = np.ascontiguousarray(tm[o]).astype(np.uint64)
        self.tw = np.ascontiguousarray(tw[o]).astype(np.float64)
        sz = np.zeros(self.tm.size, np.int64)
        for i in range(s):
            sz += ((self.tm >> np.uint64(i)) & np.uint64(1)).astype(np.int64)
        self.tsh = _shares(self.tw, sz)
        self.s, self.maxsz = s, maxsz
        lists = [np.flatnonzero((self.tm >> np.uint64(i)) & np.uint64(1)) for i in range(s)]
        self.lptr = np.zeros(s + 1, np.int64)
        self.lptr[1:] = np.cumsum([l.size for l in lists])
        self.lidx = np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, np.int64)
        self.keys = np.zeros(1 << memo_log2, np.uint64)
        self.vals = np.zeros(1 << memo_log2, np.float64)
        self.hmask = (1 << memo_log2) - 1
        maxc = max(1, int(np.diff(self.lptr).max()) if s else 1)
        self.cand = np.zeros((s + 2, maxc), np.int64)
        self.nodes = 0

    def prove(self, b, limit):
        cnt = np.zeros(1, np.int64)
        full = np.uint64((1 << self.s) - 1) if self.s < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
        ok = _prove(full, float(b), self.tm, self.tw, self.tsh, self.lptr, self.lidx, self.s, self.maxsz,
                    self.keys, self.vals, self.hmask, cnt, int(limit), self.cand, 0)
        self.nodes += int(cnt[0])
        return bool(ok), int(cnt[0])


@njit(cache=True)
def _shares(tw, sz):
    out = np.empty(tw.size)
    for j in range(tw.size):
        out[j] = dn(tw[j] / sz[j])
        if out[j] < 0.0:
            out[j] = 0.0
    return out
