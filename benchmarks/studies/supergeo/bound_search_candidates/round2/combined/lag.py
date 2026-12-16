import sys, math, time
from fractions import Fraction
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound')
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/bound_round1/lagrangian-decomp')
import numpy as np
import pk


def down_frac(F):
    f = float(F)
    return f if Fraction(f) <= F else math.nextafter(f, -math.inf)


def evalS(inst, S, pi, sigma, want_grad=False):
    """Rigorous partial-Lagrangian value keeping S's cover rows; optionally the subgradient."""
    n = inst.n
    sigma = max(float(sigma), 0.0)
    posS = np.full(n, -1, np.int64)
    S = np.asarray(sorted(S), np.int64)
    posS[S] = np.arange(S.size)
    s = S.size
    w, arg, neg, negsel = pk.group_pass(inst.members, inst.cost_lo, pi, sigma, posS, s, want_grad)
    f, choice = pk.cover_dp(w, s, inst.members.shape[1])
    full = (1 << s) - 1
    dp = f[full]
    out = np.ones(n, bool); out[S] = False
    pis = pk.sum_dn(pi[out])
    sk = sigma * inst.k
    sk = sk - (abs(sk) * 2.0 ** -51 + 5e-324)
    val = pk.dn(pk.dn(pk.dn(pis + sk) + dp) + neg)
    if not want_grad:
        return val
    # recover chosen groups
    chosen = []
    m = full
    while m:
        t = choice[m]
        chosen.append(arg[t]); m ^= t
    chosen = np.array(chosen + list(np.flatnonzero(negsel)), np.int64)
    cnt = np.zeros(n)
    mem = inst.members[chosen]
    for row in mem:
        cnt[row[row >= 0]] += 1
    g = 1.0 - cnt
    g[S] = 0.0
    gs = inst.k - chosen.size
    return val, g, gs, chosen
