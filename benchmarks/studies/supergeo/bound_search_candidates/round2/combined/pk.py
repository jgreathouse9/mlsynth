"""Partial Lagrangian kernels: keep the exact-cover rows of a market subset S, dualize the rest.

All arithmetic that enters a bound is rounded down step by step (dn_add): for doubles a, b with exact sum e,
fl(a+b) - fl(|fl(a+b)| 2^-51) - eta <= e, since |e - fl(a+b)| <= u |fl(a+b)|(1+u) and the final subtraction's own
rounding is at most u times its result (4u - u - u(1+4u) > 0).
"""
import numpy as np
from numba import njit

ETA = 5e-324
C4 = 2.0 ** -51


@njit(inline='always')
def dn(s):
    return s - (abs(s) * C4 + ETA) if s == s else s


@njit(cache=False)
def group_pass(members, cost_lo, pi, sigma, posS, s, need_arg):
    """For each group: r = cost_lo - sigma - sum_{i not in S} pi_i (rounded down), trace over S.
    Returns w[2^s] (min r per trace, +inf if none), arg[2^s] best group per trace, negsum over empty-trace groups
    (sum of min(r, 0), rounded down), and a mask of empty-trace groups with r < 0 (if need_arg)."""
    N, W = members.shape
    nt = 1 << s
    w = np.full(nt, np.inf)
    arg = np.full(nt, -1, np.int64)
    neg = 0.0
    negsel = np.zeros(N if need_arg else 1, np.bool_)
    for g in range(N):
        r = cost_lo[g] - sigma
        r = dn(r)
        t = 0
        for j in range(W):
            u = members[g, j]
            if u < 0:
                break
            p = posS[u]
            if p >= 0:
                t |= 1 << p
            else:
                r = dn(r - pi[u])
        if t == 0:
            if r < 0:
                neg = dn(neg + r)
                if need_arg:
                    negsel[g] = True
        elif r < w[t]:
            w[t] = r
            arg[t] = g
    return w, arg, neg, negsel


@njit(cache=False)
def cover_dp(w, s, maxsz):
    """f[mask] = least sum of w over exact covers of mask by traces of size <= maxsz (each sum rounded down).
    choice[mask] = trace used for the lowest bit."""
    nt = 1 << s
    f = np.full(nt, np.inf)
    choice = np.zeros(nt, np.int64)
    f[0] = 0.0
    idx = np.empty(32, np.int64)
    bits = np.empty(32, np.int64)
    for mask in range(1, nt):
        low = mask & (-mask)
        rest = mask ^ low
        # list bits of rest
        nb = 0
        x = rest
        while x:
            b = x & (-x)
            bits[nb] = b
            nb += 1
            x ^= b
        best = np.inf
        bc = 0
        # enumerate subsets of bits of size 0..maxsz-1 via combination stack
        kmax = min(maxsz - 1, nb)
        for k in range(0, kmax + 1):
            # combinations of nb choose k
            for i in range(k):
                idx[i] = i
            while True:
                t = low
                for i in range(k):
                    t |= bits[idx[i]]
                wt = w[t]
                if wt < np.inf:
                    fr = f[mask ^ t]
                    if fr < np.inf:
                        v = dn(wt + fr)
                        if v < best:
                            best = v
                            bc = t
                # next combination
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
def sum_dn(x):
    s = 0.0
    for v in x:
        s = dn(s + v)
    return s


@njit(cache=False)
def trace_pass(members, r, posS, s):
    """Per trace over S: least r and its group; sum of negative r over empty-trace groups (rounded down)."""
    N, W = members.shape
    nt = 1 << s
    w = np.full(nt, np.inf)
    arg = np.full(nt, -1, np.int64)
    neg = 0.0
    for g in range(N):
        t = 0
        for j in range(W):
            u = members[g, j]
            if u < 0:
                break
            p = posS[u]
            if p >= 0:
                t |= 1 << p
        if t == 0:
            if r[g] < 0:
                neg = dn(neg + r[g])
        elif r[g] < w[t]:
            w[t] = r[g]
            arg[t] = g
    return w, arg, neg


@njit(cache=False)
def comp_a(cost_lo, sigma, b):
    """a = cost_lo - sigma - b, rounded down, so a + b <= cost_lo - sigma exactly."""
    a = np.empty_like(b)
    for g in range(b.size):
        a[g] = dn(dn(cost_lo[g] - sigma) - b[g])
    return a


@njit(cache=False)
def traces_of(members, posS):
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
