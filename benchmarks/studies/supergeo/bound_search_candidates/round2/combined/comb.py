"""The combined bound: a disjunction on the design's split-shape vector, each leaf bounded by a partial Lagrangian
that keeps the exact-cover rows of a dense market subset S (the cluster DP), on an exact integer grid.

Validity (any multipliers). Let cls(G) be a fixed class of each group (its size and its smaller half under the
scorer's chosen split side_a) and v(D) a design's class-count vector. Every design D has g(D) >= k groups and
sum_c v_c(D) = g(D), sum_c size_c v_c(D) = n. The leaves are {v(D) = v} for every such v at g = k..g_last, and the
tail {g(D) >= g_last + 1} (empty when g_last >= n // 2). On a leaf, for integers P_u (u outside S) and Lam_c (free),
with h = 2^e and integers q_G, q_G h <= cost_lo_G <= exact cost of G:
    cost(D) >= h sum_{G in D} q_G = h [ sum_{u not in S} P_u + sum_c Lam_c v_c + sum_{G in D} r_G ],
    r_G = q_G - Lam_cls(G) - sum_{u in G \\ S} P_u,
because D covers each market once and has v_c groups of class c. The groups of D that meet S have traces that
partition S, so their r sum is at least f(S), the least sum over exact covers of S by traces of allowed groups (each
trace weighted by its least r); the others sum to at least sum_{G subset of complement of S, allowed} min(r_G, 0).
Groups of a class with v_c = 0 are not in D and are excluded. On the tail the same holds with Lam_c = Sig >= 0 for
every class and sum_c Sig v_c replaced by Sig (g_last + 1), since g(D) >= g_last + 1. All of it is integer arithmetic
(kern.py), exact. The bound is the least leaf value, rounded down to a double, and max with the root bound L.
"""
import math, os, sys, time
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kern

QMAX_BITS = 41           # |q|, |P|, |Lam| <= 2^41: r < 2^45 for Q <= 7, chunk sums < 2^61, DP sums < 2^51
LOG = None


def log(*a):
    if LOG is not None:
        LOG.write(' '.join(str(x) for x in a) + '\n')
        LOG.flush()


def vectors(n, g, items):
    """Every integer vector over keys with sum g and weighted sum n; items = [(key, weight)]. (round-1 _vectors)"""
    out = []
    items = sorted(items, key=lambda t: -t[1])
    W = [w for _, w in items]
    keys = [k for k, _ in items]
    if not items:
        return out

    def rec(i, left_g, left_n, cur):
        if i == len(items) - 1:
            if left_n == W[i] * left_g:
                out.append(dict(zip(keys, cur + [left_g])))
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


def classes(inst):
    """Each group's class: size * (2Q+1) + the smaller half of its chosen split (side_a; 0 when side_a is 0)."""
    mem = np.asarray(inst.members, np.int64)
    size = (mem >= 0).sum(axis=1)
    sa = np.asarray(inst.side_a, np.int64)
    na = np.zeros(sa.size, np.int64)
    for p in range(mem.shape[1]):
        na += ((sa >> p) & 1) * (mem[:, p] >= 0)
    lo = np.minimum(na, size - na)
    base = 2 * inst.Q + 1
    return (size * base + lo).astype(np.int64), base


class Grid:
    """The integer grid h = 2^e and q_G = floor(cost_lo_G / h) clamped to [.., 2^41], with q_G h <= cost_lo_G
    checked exactly (ldexp of an integer below 2^53 by e >= -1074 is exact, and so is a double comparison)."""

    def __init__(self, inst):
        clo = np.asarray(inst.cost_lo, float)
        if not np.all(np.isfinite(clo)):
            raise ValueError('non-finite cost_lo')
        top = float(np.abs(clo).max()) if clo.size else 0.0
        ref = max(16.0 * abs(float(inst.lp_value)), 16.0 * abs(float(inst.root_bound)),
                  2.0 * float(np.abs(inst.pi).max()) if len(inst.pi) else 0.0, top * 2.0 ** -20)
        if not math.isfinite(ref):
            raise ValueError('non-finite reference scale')
        if ref == 0.0:
            ref = 1.0
        e = math.frexp(ref)[1] - QMAX_BITS + 1          # ref < 2^(e + 40)
        e = max(e, -1074)
        if e > 982:                                     # 2^41 2^e must stay finite
            raise ValueError('grid exponent above 982')
        self.e = e
        lim = float(2 ** QMAX_BITS)
        x = np.ldexp(clo, -e)
        x = np.minimum(x, lim)                         # clamping down keeps q h <= cost_lo
        if np.any(x < -lim):
            raise ValueError('cost_lo below the grid range')
        q = np.floor(x)
        bad = np.ldexp(q, e) > clo
        while np.any(bad):                              # never taken for normal results; kept exact regardless
            q[bad] -= 1
            bad = np.ldexp(q, e) > clo
        self.q = q.astype(np.int64)
        self.h = Fraction(2) ** e

    def to_int(self, x):
        """Float multipliers to grid integers, clipped to |.| <= 2^41 (any integers are valid multipliers)."""
        x = np.asarray(x, float)
        x = np.where(np.isfinite(x), x, 0.0)
        y = np.rint(np.ldexp(x, -self.e))
        lim = float(2 ** QMAX_BITS)
        return np.clip(y, -lim, lim).astype(np.int64)


class Ctx:
    def __init__(self, inst, S):
        self.inst = inst
        self.n, self.Q, self.k = inst.n, inst.Q, inst.k
        self.members = np.ascontiguousarray(inst.members, np.int64)
        self.cls, self.base = classes(inst)
        self.ncls = int(self.cls.max()) + 1
        self.keys = sorted(set(int(c) for c in np.unique(self.cls)))
        self.items = [(c, c // self.base) for c in self.keys]
        self.grid = Grid(inst)
        self.set_S(S)

    def set_S(self, S):
        n = self.n
        self.S = np.asarray(sorted(int(i) for i in S), np.int64)
        self.posS = np.full(n, -1, np.int64)
        self.posS[self.S] = np.arange(self.S.size)
        self.s = int(self.S.size)
        self.trace = kern.traces(self.members, self.posS)
        self.Sc = np.setdiff1d(np.arange(n), self.S)

    def evaluate(self, leaf, P, Lam, need_arg=False):
        """Exact value (Fraction, or None when the leaf is empty) of the leaf at integer multipliers P (length n;
        entries on S are ignored) and Lam (per class; for a tail, one Sig >= 0 applied to every class)."""
        kind, val = leaf
        allowed = np.zeros(self.ncls, np.bool_)
        lam = np.zeros(self.ncls, np.int64)
        if kind == 'tail':
            sig = max(int(Lam), 0)
            allowed[self.keys] = True
            lam[:] = sig
            const = sig * int(val)
        else:
            const = 0
            for c, m in val.items():
                if m > 0:
                    allowed[c] = True
                    lam[c] = int(Lam[c])
                    const += int(Lam[c]) * int(m)
        P = np.asarray(P, np.int64)
        w, arg, neg, negsel = kern.group_pass(self.members, self.grid.q, self.cls, lam, allowed, P, self.posS,
                                              self.trace, self.s, need_arg)
        f, choice = kern.cover_dp2(w, self.s, self.members.shape[1])
        full = (1 << self.s) - 1
        if f[full] >= kern.INF:
            return None, None
        tot = sum(int(P[u]) for u in self.Sc) + const + int(f[full]) + sum(int(x) for x in neg)
        value = Fraction(tot) * self.grid.h
        if not need_arg:
            return value, None
        chosen = []
        m = full
        while m:
            t = choice[m]
            chosen.append(int(arg[t]))
            m ^= t
        return value, (np.array(chosen, np.int64), np.flatnonzero(negsel))


def lp_scale(c):
    top = float(np.abs(c).max()) if len(c) else 0.0
    if top == 0.0 or not math.isfinite(top):
        return 1.0
    return math.ldexp(1.0, min(-math.frexp(top)[1], 1023))   # max |c| scale in [0.5, 1)


class LeafDW:
    """Dantzig-Wolfe ascent of one leaf's multipliers. Master rows: convexity, S^c cover (equality, boxed duals),
    class counts (equality, free duals) or the count row (>= g0). Columns: S-cover patterns from the DP and
    single groups inside S^c. Each iteration evaluates the exact leaf value at the rounded duals."""

    def __init__(self, ctx, leaf, pi0, lam0, box=0.05, alpha=0.5):
        self.ctx, self.leaf = ctx, leaf
        self.kind, self.val = leaf
        I = ctx.inst
        self.scale = lp_scale(I.cost_lo)
        self.pi = np.asarray(pi0, float).copy()
        self.lam = np.asarray(lam0, float).copy()   # per class (tail: all equal sigma)
        self.center = self.pi.copy()
        self.lcenter = self.lam.copy()
        self.box, self.alpha = box, alpha
        self.best = None
        self.bestpi, self.bestlam = self.pi.copy(), self.lam.copy()
        self.pat_cost, self.pat_cnt, self.pat_cls = [], [], []
        self.grp, self.grp_set = [], set()
        self.rows = [c for c, m in self.val.items() if m > 0] if self.kind == 'vec' else []
        self.done = False
        self.iters = 0
        self.stall = 0
        self.lpv = None

    def _ints(self, pi, lam):
        g = self.ctx.grid
        P = g.to_int(pi)
        if self.kind == 'tail':
            L = int(g.to_int([max(float(lam.max()) if lam.size else 0.0, 0.0)])[0])
        else:
            L = g.to_int(lam)
        return P, L

    def step(self):
        ctx, I = self.ctx, self.ctx.inst
        n, Sc, m = ctx.n, ctx.Sc, ctx.Sc.size
        P, L = self._ints(self.pi, self.lam)
        v, ch = ctx.evaluate(self.leaf, P, L, need_arg=True)
        self.iters += 1
        if v is None:                               # no cover of S by allowed traces: the leaf is empty
            self.best = math.inf
            self.cur = math.inf
            self.bestP, self.bestL = P, L
            self.done = True
            return
        self.cur = v
        if self.best is None or v > self.best:
            self.best, self.bestpi, self.bestlam = v, self.pi.copy(), self.lam.copy()
            self.bestP, self.bestL = P, L
        chosen, negsel = ch
        posc = np.full(n, -1, np.int64)
        posc[Sc] = np.arange(m)
        mem = ctx.members
        cnt = np.zeros(m)
        ccls = {}
        for gi in chosen:
            row = mem[gi]
            row = row[row >= 0]
            for u in row:
                if posc[u] >= 0:
                    cnt[posc[u]] += 1
            c = int(ctx.cls[gi])
            ccls[c] = ccls.get(c, 0) + 1
        self.pat_cost.append(float(I.cost_lo[chosen].sum()) * self.scale)
        self.pat_cnt.append(cnt)
        self.pat_cls.append(ccls)
        # S^c groups of negative reduced cost at the current duals (from the exact pass), most negative first
        if negsel.size:
            pad = np.append(self.pi, 0.0)
            lamv = self.lam[ctx.cls[negsel]] if self.kind == 'vec' else np.full(negsel.size, max(self.lam.max(), 0))
            r = I.cost_lo[negsel] - lamv - pad[mem[negsel]].sum(1)
            for c in negsel[np.argsort(r)[:5 * max(m, 1)]]:
                if int(c) not in self.grp_set:
                    self.grp_set.add(int(c))
                    self.grp.append(int(c))
        self._master()

    def _master(self):
        ctx, I = self.ctx, self.ctx.inst
        n, Sc, m = ctx.n, ctx.Sc, ctx.Sc.size
        sc = self.scale
        Pn, G = len(self.pat_cost), len(self.grp)
        rows = self.rows
        R = len(rows)
        rix = {c: i for i, c in enumerate(rows)}
        tail = self.kind == 'tail'
        # columns: patterns, groups, s+ / s- per S^c row, +/- per class row, card artificial
        ncol = Pn + G + 2 * m + 2 * R + (1 if tail else 0)
        c = np.zeros(ncol)
        c[:Pn] = self.pat_cost
        if G:
            c[Pn:Pn + G] = I.cost_lo[self.grp] * sc
        cen = self.center[Sc] * sc
        delta = self.box * (float(np.abs(cen).mean()) if m else 1.0) + 1e-12
        c[Pn + G:Pn + G + m] = cen + delta
        c[Pn + G + m:Pn + G + 2 * m] = -(cen - delta)
        big = 10.0 * n + 10.0
        for i, cl in enumerate(rows):                 # class duals boxed around the centre too
            cl_c = self.lcenter[cl] * sc
            dl = self.box * ((float(np.abs(cen).mean()) if m else 0.0) + abs(cl_c)) + 1e-12
            c[Pn + G + 2 * m + 2 * i] = cl_c + dl
            c[Pn + G + 2 * m + 2 * i + 1] = -(cl_c - dl)
        if tail:
            c[-1] = big
        ri, ci, vv = [], [], []
        mem = ctx.members
        posc = np.full(n, -1, np.int64)
        posc[Sc] = np.arange(m)
        for j in range(Pn):
            ri.append(0); ci.append(j); vv.append(1.0)
            nz = np.flatnonzero(self.pat_cnt[j])
            ri += list(1 + nz); ci += [j] * nz.size; vv += list(self.pat_cnt[j][nz])
            for cl, cn in self.pat_cls[j].items():
                if cl in rix:
                    ri.append(1 + m + rix[cl]); ci.append(j); vv.append(float(cn))
        for jj, gi in enumerate(self.grp):
            row = mem[gi]
            row = row[row >= 0]
            for u in row:
                ri.append(1 + posc[u]); ci.append(Pn + jj); vv.append(1.0)
            cl = int(ctx.cls[gi])
            if cl in rix:
                ri.append(1 + m + rix[cl]); ci.append(Pn + jj); vv.append(1.0)
        for i in range(m):
            ri += [1 + i, 1 + i]; ci += [Pn + G + i, Pn + G + m + i]; vv += [1.0, -1.0]
        for i in range(R):
            ri += [1 + m + i, 1 + m + i]; ci += [Pn + G + 2 * m + 2 * i, Pn + G + 2 * m + 2 * i + 1]; vv += [1.0, -1.0]
        Aeq = sp.csr_matrix((vv, (ri, ci)), shape=(1 + m + R, ncol))
        beq = np.concatenate([np.ones(1 + m), [float(self.val[cl]) for cl in rows]])
        kw = dict(A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs')
        if tail:
            aub = np.zeros(ncol)
            cardj = [sum(d.values()) for d in self.pat_cls]
            aub[:Pn] = -np.array(cardj, float)
            aub[Pn:Pn + G] = -1.0
            aub[-1] = -1.0
            kw.update(A_ub=aub[None, :], b_ub=[-float(self.val)])
        try:
            res = linprog(c, **kw)
        except Exception:
            self.done = True
            return
        if res.status != 0 or res.eqlin is None:
            self.done = True
            return
        mu = np.asarray(res.eqlin.marginals, float) / sc
        if not np.all(np.isfinite(mu)):
            self.done = True
            return
        new_pi = self.pi.copy()
        new_pi[Sc] = mu[1:1 + m]
        new_lam = self.lam.copy()
        if tail:
            new_lam[:] = max(0.0, -float(res.ineqlin.marginals[0]) / sc)
        else:
            for i, cl in enumerate(rows):
                new_lam[cl] = mu[1 + m + i]
        lpv = res.fun / sc
        self.lpv = lpv
        hit = np.abs(new_pi[Sc] - self.center[Sc]) >= 0.999 * delta / sc
        self.center = self.bestpi.copy()
        self.lcenter = self.bestlam.copy()
        if m and hit.mean() > 0.2:
            self.box *= 1.5
        a = self.alpha
        self.pi = a * self.bestpi + (1 - a) * new_pi
        self.lam = a * self.bestlam + (1 - a) * new_lam
        b = float(self.best)
        if lpv - b <= 1e-7 * max(abs(b), abs(lpv)):
            self.done = True
        key = (float(self.cur), lpv)
        self.stall = self.stall + 1 if key == getattr(self, 'last_key', None) else 0
        self.last_key = key
        if self.stall >= 3:                        # the master returns the same point: no further progress
            self.done = True


# ---------------------------------------------------------------------------------------------------------------
# leaf duals from a restricted LP (the round-1 shape candidate's, with scaled costs and caught failures)

def float_rc(ctx, pi, lamv):
    """Float reduced costs of every group (steering only, never enters a bound)."""
    pad = np.append(np.asarray(pi, float), 0.0)
    r = np.asarray(ctx.inst.cost_lo, float) - lamv[ctx.cls]
    for j in range(ctx.members.shape[1]):
        r = r - pad[ctx.members[:, j]]
    return r


def leaf_lp(ctx, leaf, base_cols, rounds=4, add=4000):
    """Duals (pi, lam per class) of the leaf's LP restricted to base_cols plus priced groups, or None."""
    I = ctx.inst
    n = ctx.n
    kind, val = leaf
    clo = np.asarray(I.cost_lo, float)
    sc = lp_scale(clo)
    cols = base_cols
    if kind == 'vec':
        allowedc = np.zeros(ctx.ncls, bool)
        for c, m in val.items():
            if m > 0:
                allowedc[c] = True
        cols = cols[allowedc[ctx.cls[cols]]]
    out = None
    for rd in range(rounds):
        memb = ctx.members[cols]
        rr, cc = np.nonzero(memb >= 0)
        A = sp.csr_matrix((np.ones(rr.size), (memb[rr, cc], rr)), shape=(n, cols.size))
        c = clo[cols] * sc
        try:
            if kind == 'vec':
                S_ = [cl for cl, m in val.items() if m > 0]
                B = sp.csr_matrix(np.array([(ctx.cls[cols] == cl).astype(float) for cl in S_]))
                res = linprog(c, A_eq=sp.vstack([A, B]), b_eq=np.concatenate([np.ones(n), [val[cl] for cl in S_]]),
                              bounds=(0, 1), method='highs')
            else:
                res = linprog(c, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size)), b_ub=[-float(val)],
                              bounds=(0, 1), method='highs')
        except Exception:
            break
        if res.status != 0 or res.eqlin is None:
            break
        mg = np.asarray(res.eqlin.marginals, float) / sc
        if not np.all(np.isfinite(mg)):
            break
        pi = mg[:n]
        lam = np.zeros(ctx.ncls)
        if kind == 'vec':
            for cl, mu in zip(S_, mg[n:]):
                lam[cl] = mu
        else:
            s_ = -float(res.ineqlin.marginals[0]) / sc
            lam[:] = max(s_, 0.0) if math.isfinite(s_) else 0.0
        out = (pi, lam)
        r = float_rc(ctx, pi, lam)
        if kind == 'vec':
            r[~allowedc[ctx.cls]] = 0.0
        tol = 1e-9 * max(abs(res.fun / sc), float(np.abs(clo).max()) * 1e-12, 1e-300)
        neg = np.flatnonzero(r < -tol)
        if neg.size == 0:
            break
        neg = neg[np.argsort(r[neg])[:add]]
        cols = np.union1d(cols, neg)
    return out


class Leaf:
    def __init__(self, leaf):
        self.leaf = leaf
        self.value = None            # exact Fraction (or math.inf for an empty leaf)
        self.mult = None             # (P, Lam) integers giving self.value
        self.withS = False
        self.S_used = []
        self.level = None
        self.dw = None
        self.duals = None


S_BY_Q = {2: 20, 3: 17, 4: 16}
S_CAP = {2: 22, 3: 19, 4: 18}        # the largest S a converged leaf grows to
GROW = 2
GROW_MIN = 0.3                       # grow only with this share of the budget left


def choose_S(inst, s):
    n = inst.n
    if s >= n:
        return np.arange(n)
    try:
        sys.path.insert(0, HERE)
        from lpx import dense_S
        rc = np.asarray(inst.reduced_costs, float)
        N = rc.size
        cap = min(60 * n, N - 1)
        cols = np.argpartition(rc, cap)[:cap]
        rows = inst.members[cols]
        r, c = np.nonzero(rows >= 0)
        A = sp.csr_matrix((np.ones(r.size), (rows[r, c], r)), shape=(n, cols.size))
        sc = lp_scale(inst.cost_lo[cols])
        res = linprog(inst.cost_lo[cols] * sc, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size)),
                      b_ub=[-float(inst.k)], bounds=(0, 1), method='highs')
        if res.status == 0:
            return np.asarray(dense_S(inst, s, cols, res.x), np.int64)
    except Exception:
        pass
    return np.arange(s)


def _bound(inst, budget, cert=None):
    t0 = time.perf_counter()
    deadline = t0 + budget
    L = float(inst.root_bound)
    n, k, Q = inst.n, inst.k, inst.Q
    s = min(n, S_BY_Q.get(Q, 16))
    s_cap = min(n, S_CAP.get(Q, 16))
    S_big = choose_S(inst, s_cap)                   # the greedy order: every level's S is a prefix of it
    ctx0 = Ctx(inst, [])
    ctxs = {}

    def ctx_at(sz):
        if sz not in ctxs:
            ctxs[sz] = Ctx(inst, S_big[:sz]) if s_cap < n else Ctx(inst, np.arange(n))
        return ctxs[sz]
    S = S_big[:s]
    g = ctx0.grid
    rc = np.asarray(inst.reduced_costs, float)
    N = rc.size
    M = min(20000, N - 1)
    keep = np.zeros(N, bool)
    keep[np.argpartition(rc, M)[:M]] = True
    for c in ctx0.keys:
        idx = np.flatnonzero(ctx0.cls == c)
        mm = min(2000, idx.size)
        keep[idx[np.argpartition(rc[idx], mm - 1)[:mm]]] = True
    base_cols = np.flatnonzero(keep)
    root_pi = np.asarray(inst.pi, float)
    root_sig = max(float(inst.sigma), 0.0)

    def cheap(lf):
        d = leaf_lp(ctx0, lf.leaf, base_cols)
        cands = []
        if d is not None:
            cands.append(d)
        cands.append((root_pi, np.full(ctx0.ncls, root_sig)))
        best = None
        for pi, lam in cands:
            P = g.to_int(pi)
            if lf.leaf[0] == 'tail':
                Lm = int(g.to_int([max(float(lam.max()), 0.0)])[0])
            else:
                Lm = g.to_int(lam)
            v, _ = ctx0.evaluate(lf.leaf, P, Lm)
            v = math.inf if v is None else v
            if best is None or v > best:
                best, lf.value, lf.mult, lf.duals = v, v, (P, Lm), (pi, lam)
        log('cheap', lf.leaf[0], lf.leaf[1] if lf.leaf[0] == 'tail' else sorted(lf.leaf[1].items()),
            float(lf.value), '%.2fs' % (time.perf_counter() - t0))

    leaves = []
    gmax = n // 2

    def expand(tail_lf):
        g0 = tail_lf.leaf[1]
        leaves.remove(tail_lf)
        for v in vectors(n, g0, ctx0.items):
            lf = Leaf(('vec', {c: m for c, m in v.items()}))
            cheap(lf)
            leaves.append(lf)
        if g0 + 1 <= gmax:
            lf = Leaf(('tail', g0 + 1))
            cheap(lf)
            leaves.append(lf)

    root = Leaf(('tail', k))
    root.value = Fraction(0) if False else None
    leaves.append(root)
    cheap(root)
    # phase A: expand tails while the least leaf is a tail (cheap bounds only), a quarter of the budget
    while time.perf_counter() < t0 + 0.25 * budget:
        lf = min(leaves, key=lambda x: x.value)
        if lf.leaf[0] != 'tail' or lf.leaf[1] > gmax:
            break
        expand(lf)
    # phase B: advance the cluster DW of the least leaf
    while time.perf_counter() < deadline and leaves:
        lf = min(leaves, key=lambda x: x.value)
        if lf.value == math.inf:
            break
        if lf.dw is None:
            pi, lam = lf.duals
            lf.level = min(s, n)
            lf.dw = LeafDW(ctx_at(lf.level), lf.leaf, pi, lam)
        elif lf.dw.done:
            if lf.leaf[0] == 'tail' and lf.leaf[1] <= gmax and time.perf_counter() < deadline:
                expand(lf)
                continue
            nxt = lf.level + GROW
            el = time.perf_counter() - t0
            if s_cap < n and nxt <= s_cap and deadline - time.perf_counter() > GROW_MIN * budget:
                lf.level = nxt                       # a larger S, warm-started at the converged duals
                lf.dw = LeafDW(ctx_at(nxt), lf.leaf, lf.dw.bestpi, lf.dw.bestlam)
                log('grow', nxt, '%.2fs' % el)
            else:
                break
        lf.dw.step()
        b = lf.dw.best
        if b is not None and b > lf.value:
            lf.value = b
            lf.withS = True
            lf.S_used = [int(i) for i in lf.dw.ctx.S]
            lf.mult = (lf.dw.bestP, lf.dw.bestL)
        log('dw', lf.leaf[0], lf.leaf[1] if lf.leaf[0] == 'tail' else sorted(lf.leaf[1].items()), 'it', lf.dw.iters,
            'cur', float(lf.dw.cur) if getattr(lf.dw, 'cur', None) is not None else None, 'val', float(lf.value), 'lp', lf.dw.lpv, 'min', float(min(x.value for x in leaves)),
            '%.2fs' % (time.perf_counter() - t0))
    if not leaves:
        return L
    low = min(x.value for x in leaves)
    if cert is not None:
        cert.update(e=g.e, S=[int(i) for i in S], k=k, n=n, Q=Q,
                    leaves=[dict(kind=x.leaf[0], val=(int(x.leaf[1]) if x.leaf[0] == 'tail' else
                                                      {int(c): int(m) for c, m in x.leaf[1].items()}),
                                 withS=bool(x.withS), S=(x.S_used if x.withS else []), P=[int(p) for p in x.mult[0]],
                                 Lam=(int(x.mult[1]) if x.leaf[0] == 'tail' else [int(l) for l in x.mult[1]]),
                                 value=(None if x.value == math.inf else str(x.value)))
                            for x in leaves],
                    value=(None if low == math.inf else str(low)))
    if low == math.inf:
        return L
    return max(L, float(_down(low)))


def _down(F):
    f = float(F)
    return f if Fraction(f) <= F else math.nextafter(f, -math.inf)


BUDGET = float(os.environ.get('COMB_BUDGET', '50'))


def bound(inst, cert=None):
    try:
        return _bound(inst, BUDGET, cert)
    except Exception as e:                     # any failure falls back to the root bound, valid everywhere
        log('fallback', type(e).__name__, e)
        return float(inst.root_bound)
