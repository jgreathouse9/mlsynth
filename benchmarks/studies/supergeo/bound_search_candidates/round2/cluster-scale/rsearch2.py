"""Two-word (n <= 128) version of rsearch: same rules, masks as (lo, hi) uint64 pairs."""
import numpy as np
from numba import njit
from rsearch import dn, up, _shares

M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


@njit(cache=True)
def _h2(a, b, mask):
    x = a * np.uint64(0x9E3779B97F4A7C15) ^ (b + np.uint64(0x632BE59BD9B4E019)) * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(31)
    return np.int64(x & np.uint64(mask))


@njit(cache=True)
def _get(k0, k1, vals, a, b, hm):
    i = _h2(a, b, hm)
    for _ in range(8):
        if k0[i] == a and k1[i] == b:
            return vals[i]
        if k0[i] == 0 and k1[i] == 0:
            return -1.0
        i = (i + 1) & hm
    return -1.0


@njit(cache=True)
def _put(k0, k1, vals, a, b, v, hm):
    i = _h2(a, b, hm); i0 = i
    for _ in range(8):
        if k0[i] == a and k1[i] == b:
            if v > vals[i]:
                vals[i] = v
            return
        if k0[i] == 0 and k1[i] == 0:
            k0[i] = a; k1[i] = b; vals[i] = v
            return
        i = (i + 1) & hm
    k0[i0] = a; k1[i0] = b; vals[i0] = v


@njit(cache=True)
def _prove2(Ua, Ub, b, ta, tb, tw, tsh, lptr, lidx, s, maxsz, k0, k1, vals, hm, cnt, limit, cand, depth):
    if Ua == 0 and Ub == 0:
        return b <= 0.0
    if b <= 0.0:
        return True
    if _get(k0, k1, vals, Ua, Ub, hm) >= b:
        return True
    cnt[0] += 1
    if cnt[0] > limit:
        return False
    cap = dn(b / maxsz)
    hs = 0.0
    bi = -1; bc = 1 << 30
    for i in range(s):
        if i < 64:
            if not (Ua >> np.uint64(i)) & np.uint64(1):
                continue
        else:
            if not (Ub >> np.uint64(i - 64)) & np.uint64(1):
                continue
        h = cap; c = 0
        for p in range(lptr[i], lptr[i + 1]):
            j = lidx[p]
            if tw[j] >= b:
                break
            if (ta[j] & ~Ua) or (tb[j] & ~Ub):
                continue
            c += 1
            if tsh[j] < h:
                h = tsh[j]
        if c == 0:
            _put(k0, k1, vals, Ua, Ub, b, hm)
            return True
        hs = dn(hs + h)
        if c < bc:
            bc = c; bi = i
    if hs >= b:
        _put(k0, k1, vals, Ua, Ub, b, hm)
        return True
    nc = 0
    for p in range(lptr[bi], lptr[bi + 1]):
        j = lidx[p]
        if tw[j] >= b:
            break
        if (ta[j] & ~Ua) or (tb[j] & ~Ub):
            continue
        cand[depth, nc] = j; nc += 1
    for q in range(nc):
        j = cand[depth, q]
        if not _prove2(Ua & ~ta[j], Ub & ~tb[j], up(b - tw[j]), ta, tb, tw, tsh, lptr, lidx, s, maxsz, k0, k1,
                       vals, hm, cnt, limit, cand, depth + 1):
            return False
    _put(k0, k1, vals, Ua, Ub, b, hm)
    return True


class Searcher2:
    def __init__(self, members_pos, w, s, maxsz, memo_log2=22):
        """members_pos: (N, W) positions in S (-1 pad / outside S). w: weights rho+ >= 0."""
        N = members_pos.shape[0]
        ta = np.zeros(N, np.uint64); tb = np.zeros(N, np.uint64); sz = np.zeros(N, np.int64)
        for c in range(members_pos.shape[1]):
            v = members_pos[:, c]
            lo = (v >= 0) & (v < 64); hi = v >= 64
            ta[lo] |= np.uint64(1) << v[lo].astype(np.uint64)
            tb[hi] |= np.uint64(1) << (v[hi] - 64).astype(np.uint64)
            sz += (v >= 0)
        keep = sz > 0
        ta, tb, w, sz, mp = ta[keep], tb[keep], np.asarray(w, float)[keep], sz[keep], members_pos[keep]
        # dedupe traces, keep the least weight
        o = np.lexsort((w, tb, ta))
        ta, tb, w, sz, mp = ta[o], tb[o], w[o], sz[o], mp[o]
        f = np.ones(ta.size, bool); f[1:] = (ta[1:] != ta[:-1]) | (tb[1:] != tb[:-1])
        ta, tb, w, sz, mp = ta[f], tb[f], w[f], sz[f], mp[f]
        o = np.argsort(w, kind='stable')
        self.ta, self.tb, self.tw, sz, mp = ta[o], tb[o], w[o], sz[o], mp[o]
        self.tsh = _shares(self.tw, sz)
        self.s, self.maxsz = s, maxsz
        r, c = np.nonzero(mp >= 0)
        mk = mp[r, c]
        o = np.lexsort((r, mk))
        self.lidx = r[o].astype(np.int64)
        self.lptr = np.zeros(s + 1, np.int64)
        np.add.at(self.lptr, mk + 1, 1); self.lptr = np.cumsum(self.lptr)
        self.k0 = np.zeros(1 << memo_log2, np.uint64); self.k1 = np.zeros(1 << memo_log2, np.uint64)
        self.vals = np.zeros(1 << memo_log2); self.hm = (1 << memo_log2) - 1
        self.cand = np.zeros((s + 2, max(1, int(np.diff(self.lptr).max()))), np.int64)
        self.nodes = 0
        self.ntraces = self.tw.size

    def prove(self, b, limit):
        cnt = np.zeros(1, np.int64)
        s = self.s
        Ua = np.uint64((1 << min(s, 64)) - 1) if s < 64 else M64
        Ub = np.uint64((1 << (s - 64)) - 1) if s > 64 else np.uint64(0)
        if s == 128: Ub = M64
        ok = _prove2(Ua, Ub, float(b), self.ta, self.tb, self.tw, self.tsh, self.lptr, self.lidx, s, self.maxsz,
                     self.k0, self.k1, self.vals, self.hm, cnt, int(limit), self.cand, 0)
        self.nodes += int(cnt[0])
        return bool(ok), int(cnt[0])
