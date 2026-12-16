"""Exact checker of a combined-bound certificate.

A certificate (a dict, JSON-serialisable) holds:
    e        the grid exponent, h = 2^e;
    leaves   per leaf: kind ('vec' with val {class: count} | 'tail' with val g0), withS and S (the kept markets
             whose cover rows the leaf keeps; S is empty when withS is false), P (n integers; entries on the kept
             markets are ignored),
             Lam (a list of integers per class for 'vec', one integer Sig >= 0 for 'tail');
    value    the claimed bound, a rational string.
The checker reads from the instance only members, side_a, cost_lo, n, Q, k, and recomputes everything else:

0. The pool is complete: the member masks are distinct, each has its row's size, and there are C(n, m) of each size
   m = 2..min(2Q, n). The premise it cannot check is that cost_lo is a rigorous lower bound on each group's exact
   best-split cost (the scorer's error bounds).

1. The grid: q_G = floor(cost_lo_G / h) clamped to 2^41, then lowered until ldexp(q_G, e) <= cost_lo_G. Both sides
   are doubles and ldexp of an integer of magnitude at most 2^41 by an exponent in [-1074, 982] is exact (no overflow, and the
   result's lowest bit is at or above 2^-1074), so the comparison is exact: q_G h <= cost_lo_G for every group.
2. The classes (size, smaller half of side_a) and the leaf cover: every class-count vector at every group count from
   k to g_last must be a 'vec' leaf, and a single tail must start at g_last + 1 (or g_last >= n // 2).
3. Each leaf's value in integers: r_G = q_G - Lam_cls - sum of P over G's members outside S, in int64 after the
   bounds |q|, |P|, |Lam| <= 2^41 are checked (|r| < 2^45 for 2Q <= 14), the empty-trace negative sum in Python
   integers (split into 32-bit halves so numpy's int64 sums cannot overflow), the least r per trace, and the exact
   cover DP over S by a push recursion of its own (int64; sums of at most |S| terms of |w| < 2^45).
4. The bound is h times the least leaf integer; the certificate holds when it is at least the claimed value.
"""
import math
from fractions import Fraction
import numpy as np

try:
    from numba import njit
except ImportError:                                  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

LIM = 2 ** 41
BIG = np.int64(1) << np.int64(62)


def _enum(n, g, items):
    """All {class: count} with counts >= 0 over items [(class, size)], sum g, weighted sum n (own recursion)."""
    items = sorted(items)
    out = []

    def rec(i, gl, nl, cur):
        if i == len(items):
            if gl == 0 and nl == 0:
                out.append({c: m for c, m in cur if m > 0})
            return
        c, sz = items[i]
        for m in range(gl + 1):
            if sz * m > nl:
                break
            rec(i + 1, gl - m, nl - sz * m, cur + [(c, m)])

    rec(0, g, n, [])
    return out


@njit(cache=False)
def _push_dp(tr_list, tr_w, starts, s):
    """f[mask] by pushing: from each reachable mask, its lowest unset bit b is covered by a trace in b's list
    (traces whose lowest bit is b) disjoint from mask."""
    nt = 1 << s
    full = nt - 1
    f = np.full(nt, BIG, np.int64)
    f[0] = 0
    for mask in range(nt - 1):
        fm = f[mask]
        if fm >= BIG:
            continue
        free = full & ~mask
        b = 0
        while not (free >> b) & 1:
            b += 1
        for j in range(starts[b], starts[b + 1]):
            t = tr_list[j]
            if t & mask:
                continue
            v = fm + tr_w[j]
            nm = mask | t
            if v < f[nm]:
                f[nm] = v
    return f


def _bigsum(x):
    """Exact Python-integer sum of an int64 array (32-bit halves so no partial sum can overflow)."""
    x = np.asarray(x, np.int64)
    if x.size == 0:
        return 0
    hi = x >> 32
    lo = x & 0xFFFFFFFF
    return int(hi.sum()) * (1 << 32) + int(lo.sum())


def check(inst, cert):
    """The certified bound (Fraction; math.inf when every leaf is empty) if the certificate holds, else raises
    AssertionError naming the failed condition."""
    n, Q, k = int(inst.n), int(inst.Q), int(inst.k)
    mem = np.asarray(inst.members, np.int64)
    W = mem.shape[1]
    assert 2 * Q <= 14 and n <= 62
    # the pool must be complete: every group of 2..min(2Q, n) markets exactly once (the leaves' sums run over it)
    valid = mem >= 0
    size0 = valid.sum(axis=1)
    assert np.all(mem[valid] < n), 'member out of range'
    masks = np.bitwise_or.reduce(np.where(valid, np.left_shift(np.int64(1), np.where(valid, mem, 0)), 0), axis=1)
    assert np.unique(masks).size == mem.shape[0], 'a group repeats or repeats a market'
    assert np.all(np.bitwise_count(masks.astype(np.uint64)) == size0) if hasattr(np, 'bitwise_count') else True
    for m in range(2, min(2 * Q, n) + 1):
        assert int((size0 == m).sum()) == math.comb(n, m), f'pool incomplete at size {m}'
    assert size0.min() >= 2 and size0.max() <= 2 * Q
    clo = np.asarray(inst.cost_lo, float)
    assert np.all(np.isfinite(clo)), 'cost_lo not finite'
    e = int(cert['e'])
    assert -1074 <= e <= 982, 'grid exponent out of range'   # 2^41 * 2^982 < 2^1024: no ldexp overflows
    # 1. the grid
    x = np.minimum(np.ldexp(clo, -e), float(LIM))
    assert np.all(x >= -LIM), 'cost below the grid range'
    q = np.floor(x)
    for _ in range(4):
        bad = np.ldexp(q, e) > clo
        if not bad.any():
            break
        q[bad] -= 1
    assert not (np.ldexp(q, e) > clo).any(), 'grid rounding'
    q = q.astype(np.int64)
    assert np.abs(q).max() <= LIM
    # 2. classes and leaf cover
    size = (mem >= 0).sum(axis=1)
    sa = np.asarray(inst.side_a, np.int64)
    na = np.zeros(mem.shape[0], np.int64)
    for p in range(W):
        na += ((sa >> p) & 1) * (mem[:, p] >= 0)
    base = 2 * Q + 1
    cls = size * base + np.minimum(na, size - na)
    present = sorted(set(int(c) for c in np.unique(cls)))
    items = [(c, c // base) for c in present]
    vec = set()
    tails = []
    for lf in cert['leaves']:
        if lf['kind'] == 'tail':
            tails.append(int(lf['val']))
        else:
            vec.add(tuple(sorted((int(c), int(m)) for c, m in lf['val'].items() if int(m) > 0)))
    assert len(tails) <= 1, 'more than one tail'
    g_last = tails[0] - 1 if tails else n // 2
    assert not tails or tails[0] >= k
    for g in range(k, g_last + 1):
        for v in _enum(n, g, items):
            assert tuple(sorted(v.items())) in vec, f'leaf missing: g={g} {v}'
    # 3. each leaf
    vals = []
    for lf in cert['leaves']:
        Sl = np.asarray(sorted(int(i) for i in lf['S']), np.int64) if lf['withS'] else np.zeros(0, np.int64)
        assert Sl.size <= 26 and (Sl.size == 0 or (Sl.min() >= 0 and Sl.max() < n)) and len(set(Sl.tolist())) == Sl.size
        s = int(Sl.size)
        inS = np.zeros(n + 1, bool)
        inS[Sl] = True                                          # index n (padding) stays False
        P = np.asarray([int(p) for p in lf['P']], dtype=object)
        assert P.size == n and all(abs(int(p)) <= LIM for p in P)
        P = P.astype(np.int64)
        Pout = np.append(np.where(inS[:n], 0, P), 0)            # padding reads 0
        lam = np.zeros(int(cls.max()) + 1, np.int64)
        allowed = np.zeros(int(cls.max()) + 1, bool)
        if lf['kind'] == 'tail':
            sig = int(lf['Lam'])
            assert 0 <= sig <= LIM, 'tail multiplier negative or out of range'
            lam[:] = sig
            allowed[:] = True
            const = sig * int(lf['val'])
        else:
            Lam = [int(t) for t in lf['Lam']]
            const = 0
            for c, m in lf['val'].items():
                c, m = int(c), int(m)
                if m > 0:
                    assert abs(Lam[c]) <= LIM
                    allowed[c] = True
                    lam[c] = Lam[c]
                    const += Lam[c] * m
        sel = allowed[cls]
        r = q[sel] - lam[cls[sel]]
        msel = mem[sel]
        idx = np.where(msel >= 0, msel, n)
        for j in range(W):
            r = r - Pout[idx[:, j]]
        if s:
            posS = np.full(n + 1, -1, np.int64)
            posS[Sl] = np.arange(s)
            bit = np.where(posS[idx] >= 0, np.left_shift(np.int64(1), np.maximum(posS[idx], 0)), 0)
            tr = np.bitwise_or.reduce(bit, axis=1)
        else:
            tr = np.zeros(r.size, np.int64)
        empty = tr == 0
        neg = _bigsum(np.minimum(r[empty], 0))
        if s:
            tt, rr = tr[~empty], r[~empty]
            order = np.lexsort((rr, tt))
            tt, rr = tt[order], rr[order]
            first = np.r_[True, tt[1:] != tt[:-1]]
            ut, uw = tt[first], rr[first]                       # least r per trace
            low = np.zeros(ut.size, np.int64)
            for b in range(s - 1, -1, -1):
                low[(ut >> b) & 1 == 1] = b
            o = np.argsort(low, kind='stable')
            ut, uw, low = ut[o], uw[o], low[o]
            starts = np.searchsorted(low, np.arange(s + 1)).astype(np.int64)
            f = _push_dp(ut, uw, starts, s)
            fS = int(f[(1 << s) - 1])
            if fS >= int(BIG):
                vals.append(math.inf)
                continue
        else:
            fS = 0
        outS = [u for u in range(n) if not inS[u]]
        tot = sum(int(P[u]) for u in outS) + const + fS + neg
        vals.append(Fraction(tot) * Fraction(2) ** e)
    low = min(vals) if vals else math.inf
    if cert.get('value') is not None:
        assert low >= Fraction(cert['value']), f'claimed {cert["value"]} above the recomputed {low}'
    return low
