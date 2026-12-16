"""Candidate (v2): a disjunction on the design's split shapes (its number of groups of each split shape (|Ha|, |Hb|), the
chosen split side_a fixing each group's shape), else as v1:, each leaf bounded by a
rigorous Lagrangian.

Validity. Every design D has an integer group count g(D) >= k and an integer size vector v(D) (v_s = its number of
groups of s markets, s = 2..2Q) with sum_s v_s = g and sum_s s v_s = n. Let V_g be the finite set of such vectors at
group count g. The designs are covered by the leaves {v(D) = v} for v in V_g, g = k..g_last, and the tail
{g(D) >= g_last + 1}. On a leaf {v(D) = v}, for any duals pi (free) and lambda_s (free),
    cost(D) >= sum_G clo_G x_G = pi(N) + sum_s lambda_s v_s + sum_G rc_G x_G >= pi(N) + lambda.v + sum_G min(rc_G, 0)
with rc_G = clo_G - pi(G) - lambda_|G| and clo_G a rigorous lower bound on the group's exact cost (any split), since
x is 0/1, covers each market once and has exactly v_s groups of size s. On the tail, the same with the row
sum x >= g_last + 1 and sigma >= 0 (the root's form). So the minimum over leaves of these bounds is a lower bound on
every design. An empty V_g contributes nothing. Rounding: each rc_G carries Rump's (2010, Thm 2.1) bound, the
negative sum another, the total is formed in Fractions and rounded down (as columns.lagrangian_bound).

The duals of each leaf come from a restricted LP (HiGHS) with a few rounds of pricing over every group; they need
not be optimal for the bound to hold. A leaf whose restricted LP is infeasible is bounded at the root's duals with
lambda_s = sigma, which is the root bound L (valid on every leaf).

Best-first: the leaf of least bound is split while it is a tail (into V_g and the next tail) and time remains.
"""
import math, time, os
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

M_COLS = 20000
PER_SIZE = 2000
PRICE_ROUNDS = 4
ADD_PER_ROUND = 4000
TBUDGET = 50.0
DEBUG = bool(os.environ.get('SD_DEBUG'))


def _vectors(n, g, items):
    """Every integer vector over keys with sum g and weighted sum n; items = [(key, weight)]."""
    out = []
    items = sorted(items, key=lambda t: -t[1])
    W = [w for _, w in items]

    def rec(i, left_g, left_n, cur):
        if i == len(items) - 1:
            if left_n == W[i] * left_g:
                out.append(dict(zip([k for k, _ in items], cur + [left_g])))
            return
        for c in range(left_g + 1):
            rn, rg = left_n - W[i] * c, left_g - c
            if rn < W[-1] * rg:
                break
            if rn > W[i + 1] * rg:
                continue
            rec(i + 1, rg, rn, cur + [c])

    rec(0, g, n, [])
    return out


class _Pool:
    def __init__(self, inst):
        from mlsynth.utils.pangeo_helpers import columns
        self.columns = columns
        self.inst = inst
        self.members = np.ascontiguousarray(inst.members, dtype=np.int64)
        self.size = (self.members >= 0).sum(axis=1)
        sa = np.asarray(inst.side_a, np.int64)
        na = np.zeros(sa.size, np.int64)
        for p in range(self.members.shape[1]):
            na += ((sa >> p) & 1) * (self.members[:, p] >= 0)
        nb = self.size - na
        hi, lo_ = np.maximum(na, nb), np.minimum(na, nb)
        self.Qc = inst.Q
        self.key = hi * (inst.Q + 1) + lo_          # shape code; its size is c // (Q+1) + c % (Q+1)
        self.nkeys = (inst.Q + 1) ** 2
        self.keys = sorted(set(int(c) for c in np.unique(self.key)))
        self.items = [(c, c // (inst.Q + 1) + c % (inst.Q + 1)) for c in self.keys]
        self.lo = np.asarray(inst.cost_lo, float)
        self.n, self.k, self.Q = inst.n, inst.k, inst.Q
        rc = np.asarray(inst.reduced_costs, float)
        N = rc.size
        keep = np.zeros(N, bool)
        M = min(M_COLS, N - 1)
        keep[np.argpartition(rc, M)[:M]] = True
        for s in self.keys:
            idx = np.flatnonzero(self.key == s)
            if idx.size == 0:
                continue
            m = min(PER_SIZE, idx.size)
            keep[idx[np.argpartition(rc[idx], m - 1)[:m]]] = True
        self.cols = np.flatnonzero(keep)

    def rc(self, pi, lam_by_size):
        """Rigorous lower bounds on every group's reduced cost: clo - pi(G) - lam_|G| less a Rump bound."""
        pad = np.append(np.asarray(pi, float), 0.0)
        lam = lam_by_size[self.key]
        r = self.lo - lam
        mag = np.abs(self.lo) + np.abs(lam)
        for j in range(self.members.shape[1]):
            p = pad[self.members[:, j]]
            r = r - p
            mag = mag + np.abs(p)
        return r - 2.0 * self.columns._gamma(self.members.shape[1] + 3) * (mag + np.abs(r))

    def lagr(self, pi, const_terms, rc):
        """pi(N) + sum of (Fraction) const terms + sum min(rc, 0), rounded down rigorously."""
        c = self.columns
        neg = np.minimum(rc, 0.0)
        s2 = float(neg.sum())
        e2 = (c._gamma(max(neg.size, 1)) * float(np.abs(neg).sum()) + c._ETA) * (1.0 + c._gamma(max(neg.size, 1))) \
            + c._ETA
        s1 = math.fsum(float(x) for x in pi)
        L = Fraction(s1) - abs(Fraction(s1)) * Fraction(c._U) + Fraction(s2) - Fraction(e2)
        for t in const_terms:
            L += t
        return c._down(L)

    def solve_leaf(self, kind, val, deadline):
        """kind 'vec': val = {size: count}; kind 'tail': val = least group count. Returns a rigorous bound."""
        n = self.n
        sizes = np.arange(self.nkeys)
        cols = self.cols
        best = -math.inf
        for rd in range(PRICE_ROUNDS):
            memb = self.members[cols]
            rr, cc = np.nonzero(memb >= 0)
            A = sp.csr_matrix((np.ones(rr.size), (memb[rr, cc], rr)), shape=(n, cols.size))
            c = self.lo[cols]
            sz = self.key[cols]
            if kind == 'vec':
                S = sorted(val)
                B = sp.csr_matrix(np.array([(sz == s).astype(float) for s in S]))
                res = linprog(c, A_eq=sp.vstack([A, B]), b_eq=np.concatenate([np.ones(n), [val[s] for s in S]]),
                              bounds=(0, 1), method='highs')
            else:
                res = linprog(c, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size)), b_ub=[-float(val)],
                              bounds=(0, 1), method='highs')
            if res.status != 0:
                break
            pi = np.asarray(res.eqlin.marginals[:n], float)
            lam = np.zeros(sizes.size)
            if kind == 'vec':
                for s, m in zip(S, res.eqlin.marginals[n:]):
                    lam[s] = float(m)
                for s in range(2, 2 * self.Q + 1):     # sizes absent from the leaf: forbid via a huge lambda
                    if s not in val or val[s] == 0:
                        pass
                const = [Fraction(float(lam[s])) * val[s] for s in S]
            else:
                sig = max(-float(res.ineqlin.marginals[0]), 0.0)
                lam[:] = sig
                const = [Fraction(sig) * int(val)]
            rc = self.rc(pi, lam)
            if kind == 'vec':
                # a size the leaf holds 0 of: its groups have x = 0 on the leaf, so their rc does not enter
                for s in self.keys:
                    if val.get(s, 0) == 0:
                        rc[self.key == s] = 0.0
            b = self.lagr(pi, const, rc)
            best = max(best, b)
            if DEBUG:
                print('   leaf', kind, val, 'round', rd, 'lp', res.fun, 'bound', b, 'cols', cols.size, flush=True)
            if time.perf_counter() > deadline:
                break
            neg = np.flatnonzero(rc < -1e-9 * max(1.0, abs(b)))
            if neg.size == 0:
                break
            neg = neg[np.argsort(rc[neg])[:ADD_PER_ROUND]]
            cols = np.union1d(cols, neg)
        if best == -math.inf:
            best = float(self.inst.root_bound)   # root duals are valid on every leaf
        return best


def bound(inst):
    t0 = time.perf_counter()
    deadline = t0 + TBUDGET
    P = _Pool(inst)
    n, k, Q = inst.n, inst.k, inst.Q
    sizes = list(range(2, 2 * Q + 1))
    gmax = n // 2
    leaves = [('tail', k, None)]
    vals = {('tail', k): float(inst.root_bound)}
    while time.perf_counter() < deadline:
        key = min(vals, key=vals.get)
        if key[0] != 'tail':
            break
        g = key[1]
        if g > gmax:
            break
        del vals[key]
        for v in _vectors(n, g, P.items):
            vals[('vec', g, tuple(sorted(v.items())))] = P.solve_leaf('vec', {s: c for s, c in v.items()}, deadline)
        if g + 1 <= gmax:
            vals[('tail', g + 1)] = P.solve_leaf('tail', g + 1, deadline)
        if DEBUG:
            print('expanded', g, 'min', min(vals.values()), 'leaves', len(vals), '%.1fs' % (time.perf_counter() - t0),
                  flush=True)
    return max(min(vals.values()), float(inst.root_bound)) if vals else float(inst.root_bound)
