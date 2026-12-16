"""Exact integer kernels for the leaf Lagrangian of the combined bound.

Every quantity that enters a bound is an integer multiple of one power of two h = 2^e: the groups' cost lower bounds
rounded down to the grid (q_G h <= cost_lo_G, checked exactly), and the multipliers chosen on the grid. The leaf value
is then h times an integer computed exactly in int64 (magnitudes bounded below, chunked sums), so it needs no rounding
argument at all: the float duals only steer which grid point is evaluated.
"""
import numpy as np
from numba import njit

INF = np.int64(1) << np.int64(62)
CHUNK = 1 << 16


@njit(cache=False)
def traces(members, posS):
    N, W = members.shape
    out = np.zeros(N, np.int64)
    for g in range(N):
        t = 0
        for j in range(W):
            u = members[g, j]
            if u < 0:
                break
            p = posS[u]
            if p >= 0:
                t |= 1 << p
        out[g] = t
    return out


@njit(cache=False)
def group_pass(members, q, cls, lam, allowed, P, posS, trace, s, need_arg):
    """Integer reduced costs r_G = q_G - lam[cls_G] - sum_{u in G, u not in S} P_u over allowed groups.
    Returns w[2^s] (least r per nonempty trace, INF if none), arg[2^s], the chunk sums of min(r, 0) over
    empty-trace groups (each chunk < 2^16 terms of |r| < 2^46, so < 2^62), and the empty-trace groups with r < 0."""
    N, W = members.shape
    nt = 1 << s
    w = np.full(nt, INF, np.int64)
    arg = np.full(nt, -1, np.int64)
    nch = N // CHUNK + 1
    neg = np.zeros(nch, np.int64)
    negsel = np.zeros(N if need_arg else 1, np.bool_)
    for g in range(N):
        c = cls[g]
        if not allowed[c]:
            continue
        r = q[g] - lam[c]
        for j in range(W):
            u = members[g, j]
            if u < 0:
                break
            if posS[u] < 0:
                r -= P[u]
        t = trace[g]
        if t == 0:
            if r < 0:
                neg[g // CHUNK] += r
                if need_arg:
                    negsel[g] = True
        elif r < w[t]:
            w[t] = r
            arg[t] = g
    return w, arg, neg, negsel


@njit(cache=False)
def cover_dp(w, s, maxsz):
    """f[mask] = least sum of w over exact covers of mask by traces of at most maxsz positions (int64, exact; INF
    when none). choice[mask] = the trace holding mask's lowest bit."""
    nt = 1 << s
    f = np.full(nt, INF, np.int64)
    choice = np.zeros(nt, np.int64)
    f[0] = 0
    idx = np.empty(64, np.int64)
    bits = np.empty(64, np.int64)
    for mask in range(1, nt):
        low = mask & (-mask)
        rest = mask ^ low
        nb = 0
        x = rest
        while x:
            b = x & (-x)
            bits[nb] = b
            nb += 1
            x ^= b
        best = INF
        bc = 0
        kmax = min(maxsz - 1, nb)
        for k in range(0, kmax + 1):
            for i in range(k):
                idx[i] = i
            while True:
                t = low
                for i in range(k):
                    t |= bits[idx[i]]
                wt = w[t]
                if wt < INF:
                    fr = f[mask ^ t]
                    if fr < INF:
                        v = wt + fr
                        if v < best:
                            best = v
                            bc = t
                i = k - 1
                while i >= 0 and idx[i] == nb - k + i:
                    i -= 1
                if i < 0:
                    break
                idx[i] += 1
                for j in range(i + 1, k):
                    idx[j] = idx[j - 1] + 1
        f[mask] = best
        choice[mask] = bc
    return f, choice


@njit(cache=False)
def cover_dp2(w, s, maxsz):
    """cover_dp by a depth-first enumeration of the traces holding mask's lowest bit (each trace built by one OR
    from its parent): the same f and the same minima, fewer operations per trace."""
    nt = 1 << s
    f = np.full(nt, INF, np.int64)
    choice = np.zeros(nt, np.int64)
    f[0] = 0
    bits = np.empty(64, np.int64)
    tval = np.empty(16, np.int64)
    nxt = np.empty(16, np.int64)
    dmax = maxsz - 1
    for mask in range(1, nt):
        low = mask & (-mask)
        rest = mask ^ low
        nb = 0
        x = rest
        while x:
            b = x & (-x)
            bits[nb] = b
            nb += 1
            x ^= b
        best = INF
        bc = 0
        wt = w[low]
        if wt < INF:
            fr = f[rest]
            if fr < INF:
                best = wt + fr
                bc = low
        sp = 0
        tval[0] = low
        nxt[0] = 0
        while sp >= 0:
            i = nxt[sp]
            if i < nb and sp < dmax:
                nxt[sp] = i + 1
                t = tval[sp] | bits[i]
                wt = w[t]
                if wt < INF:
                    fr = f[mask ^ t]
                    if fr < INF:
                        v = wt + fr
                        if v < best:
                            best = v
                            bc = t
                sp += 1
                tval[sp] = t
                nxt[sp] = i + 1
            else:
                sp -= 1
        f[mask] = best
        choice[mask] = bc
    return f, choice
