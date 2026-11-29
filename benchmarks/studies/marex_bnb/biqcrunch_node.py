"""The regularized dual of ``biqcrunch.py`` at any node of the branch and bound,
warm-started from a parent's multipliers.

A node fixes the markets ``I`` into the treated set, ``O`` out of it, and leaves
``F`` free; ``r = m - |I|`` of the free markets are still to be treated. The
library's persp+N bound at the node (``branch.node_bound``) keeps a block for
the treated side over ``I + F`` and one for the control side over ``O + F``,
with the perspective rows and ``ind - x >= 0`` only on the free markets and the
indicators ``z`` over ``F`` with ``sum z = r``. The multipliers here are exactly
those ``branch._certificate`` takes for that node, so every bound reported is
the library's own exact certificate.

A child drops one market from ``F``: into ``I`` (it leaves the control side and
stops being free on the treated side) or into ``O`` (the mirror). Its
multipliers are the parent's restricted to the markets it keeps, which is the
warm start (``inherit``).

    python -m benchmarks.studies.marex_bnb.biqcrunch_node children <n>
    python -m benchmarks.studies.marex_bnb.biqcrunch_node search <n> [work_limit]
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from benchmarks.studies.marex_bnb import biqcrunch as bq
from mlsynth.utils.marex_helpers import branch
from mlsynth.utils.marex_helpers.certify import ExactData


@dataclass
class Side:
    """One side's markets, its free markets and their positions."""

    U: List[int]               # the markets the side can use, sorted
    free: List[Tuple[int, int]]  # (position in U, position in F)
    control: bool

    @property
    def k(self):
        return len(self.U)

    @property
    def nf(self):
        return len(self.free)

    @property
    def size(self):
        return 2 + self.k + self.k * (self.k + 1) // 2 + 3 * self.nf

    def split(self, th):
        k, nf, nh = self.k, self.nf, self.k * (self.k + 1) // 2
        o = 0
        y0, al = th[0], th[1]; o = 2
        beta = th[o:o + k]; o += k
        h = th[o:o + nh]; o += nh
        mu = th[o:o + nf]; o += nf
        b = th[o:o + nf]; o += nf
        c = th[o:o + nf]
        return y0, al, beta, h, mu, b, c

    def bounds(self):
        k, nf, nh = self.k, self.nf, self.k * (self.k + 1) // 2
        return ([(None, None)] * (2 + k) + [(0.0, None)] * nh + [(0.0, None)] * nf
                + [(None, None)] * nf + [(bq.C_MIN, None)] * nf)

    def start(self):
        th = np.zeros(self.size)
        th[self.size - self.nf:] = 1.0        # c = 1
        return th


def sides_of(I, O, F) -> Tuple[Side, Side]:
    pos = {j: f for f, j in enumerate(F)}
    out = []
    for control, U in ((False, sorted(list(I) + list(F))), (True, sorted(list(O) + list(F)))):
        out.append(Side(U=U, free=[(i, pos[j]) for i, j in enumerate(U) if j in pos], control=control))
    return out[0], out[1]


def _parts(Gs, th, s: Side, nF: int):
    k = s.k
    y0, al, beta, h, mu, b, c = s.split(th)
    H = np.zeros((k, k))
    H[np.triu_indices(k)] = h
    H = H + np.triu(H, 1).T
    a = b * b / c
    fi = np.array([i for i, _ in s.free], dtype=int)
    ff = np.array([f for _, f in s.free], dtype=int)
    S = np.empty((k + 1, k + 1))
    S[0, 0] = -y0
    blk = Gs[np.ix_(s.U, s.U)] - H - (beta[:, None] + beta[None, :]) / 2
    blk[fi, fi] -= c
    S[1:, 1:] = blk
    xc = -al + beta
    xc[fi] += mu - 2 * b
    S[0, 1:] = S[1:, 0] = xc / 2
    const = y0 + al
    cz = np.zeros(nF)
    if s.control:
        const -= float(np.sum(mu + a))
        cz[ff] += mu + a
    else:
        cz[ff] -= mu + a
    return S, const, cz, (fi, ff, a, b, c)


def value_grad(th_all, Gs, sides, nF, r, rho):
    total, cz_sum, store = 0.0, np.zeros(nF), []
    o = 0
    for s in sides:
        th = th_all[o:o + s.size]; o += s.size
        S, const, cz, extra = _parts(Gs, th, s, nF)
        w, V = np.linalg.eigh(S)
        neg = np.minimum(w, 0.0)
        total += const - float(neg @ neg) / (2 * rho)
        store.append((th, (V * (-neg / rho)) @ V.T, extra))
        cz_sum += cz
    if nF:
        psi, z = bq._zmin(cz_sum, r, rho)
        total += psi
    else:
        z = np.zeros(0)
    g_all = np.zeros_like(th_all)
    o = 0
    for s, (th, D, (fi, ff, a, b, c)) in zip(sides, store):
        k, nf = s.k, s.nf
        Db, d0 = D[1:, 1:], D[0, 1:]
        g = np.zeros(s.size)
        g[0] = 1.0 - D[0, 0]
        g[1] = 1.0 - d0.sum()
        p = 2
        g[p:p + k] = -Db.sum(axis=1) + d0; p += k
        Gh = -2 * Db
        Gh[np.diag_indices(k)] = -np.diag(Db)
        nh = k * (k + 1) // 2
        g[p:p + nh] = Gh[np.triu_indices(k)]; p += nh
        zf = z[ff]
        dz = (-1.0 + zf) if s.control else (-zf)
        g[p:p + nf] = d0[fi] + dz; p += nf
        da, db, dc = dz, -2 * d0[fi], -np.diag(Db)[fi]
        g[p:p + nf] = db + da * 2 * b / c; p += nf
        g[p:p + nf] = dc - da * b * b / (c * c)
        g_all[o:o + s.size] = g; o += s.size
    return total, g_all, z


def float_bound(th_all, Gs, sides, nF, r):
    out, cz_sum, o = 0.0, np.zeros(nF), 0
    for s in sides:
        S, const, cz, _ = _parts(Gs, th_all[o:o + s.size], s, nF); o += s.size
        out += const + 2 * min(0.0, float(np.linalg.eigvalsh(S)[0]))
        cz_sum += cz
    return out + (float(np.sort(cz_sum)[:r].sum()) if nF else 0.0)


def exact_bound(th_all, data, scale, sides, nF, r) -> Optional[Fraction]:
    duals, o = [], 0
    for s in sides:
        y0, al, beta, h, mu, b, c = s.split(th_all[o:o + s.size]); o += s.size
        k = s.k
        H = np.zeros((k, k)); H[np.triu_indices(k)] = h; H = H + np.triu(H, 1).T
        Lam = [np.array([[b[q] ** 2 / c[q], b[q]], [b[q], c[q]]]) for q in range(s.nf)]
        duals.append(branch._SideDuals(U=s.U, free=s.free, control=s.control, lin=None, y0=float(y0),
                                       alpha=float(al), beta=np.asarray(beta, float), H=H,
                                       mu=[float(v) for v in mu], Lam=Lam))
    return branch._certificate(data.gram, scale, r, nF, duals)


def inherit(th_parent, parent_sides, child_sides) -> np.ndarray:
    """The parent's multipliers restricted to the child's markets; new entries at
    their starting values (there are none when the child only fixes a free market,
    beyond the side that drops it)."""
    out, op = [], 0
    for ps, cs in zip(parent_sides, child_sides):
        pth = th_parent[op:op + ps.size]; op += ps.size
        y0, al, beta, h, mu, b, c = ps.split(pth)
        kp = ps.k
        Hp = np.zeros((kp, kp)); Hp[np.triu_indices(kp)] = h
        idx = {j: i for i, j in enumerate(ps.U)}
        keep = [idx[j] for j in cs.U]
        Hc = Hp[np.ix_(keep, keep)]
        Hc = np.triu(Hc) + np.triu(Hc.T, 1)          # the parent's upper triangle, reindexed
        pfree = {ps.U[i]: q for q, (i, _) in enumerate(ps.free)}
        th = cs.start()
        th[0], th[1] = y0, al
        p = 2
        th[p:p + cs.k] = beta[keep]; p += cs.k
        th[p:p + cs.k * (cs.k + 1) // 2] = Hc[np.triu_indices(cs.k)]; p += cs.k * (cs.k + 1) // 2
        for q, (i, _) in enumerate(cs.free):
            pq = pfree.get(cs.U[i])
            if pq is not None:
                th[p + q], th[p + cs.nf + q], th[p + 2 * cs.nf + q] = mu[pq], b[pq], c[pq]
        out.append(th)
    return np.concatenate(out)


SCHEDULE_COLD = ((1e-1, 2000), (1e-2, 2000), (1e-3, 2000), (1e-4, 2000))


def solve_node(data, Gs, scale, m, I, O, F, *, theta0=None, schedule=SCHEDULE_COLD, log=None):
    """The certified bound at a node: (bound, multipliers, z, evaluations, seconds)."""
    sides = sides_of(I, O, F)
    nF, r = len(F), m - len(I)
    th = theta0 if theta0 is not None else np.concatenate([s.start() for s in sides])
    bnds = sides[0].bounds() + sides[1].bounds()
    ev, t0, z = [0], time.perf_counter(), np.zeros(nF)
    for rho, it in schedule:
        def f(x, rho=rho):
            ev[0] += 1
            v, g, _ = value_grad(x, Gs, sides, nF, r, rho)
            return -v, -g
        res = minimize(f, th, jac=True, method="L-BFGS-B", bounds=bnds,
                       options=dict(maxiter=it, maxcor=20, ftol=1e-16, gtol=1e-14))
        th = res.x
        if log:
            log(f"      rho {rho:7.0e} iters {res.nit:5d} evals {ev[0]:6d} {time.perf_counter() - t0:7.1f} s "
                f"float bound {float_bound(th, Gs, sides, nF, r) * float(scale):.6g}")
    z = value_grad(th, Gs, sides, nF, r, schedule[-1][0])[2]
    lower = exact_bound(th, data, scale, sides, nF, r)
    return lower, th, z, ev[0], time.perf_counter() - t0


def setup(n: int, m: int = 5):
    B, _ = bq.cities()
    B = B[:, :n]
    A = B.mean(axis=1)
    data = ExactData(B, A)
    S0, u = bq.incumbent(B, A, m)
    scale = Fraction(2) ** round(math.log2(u))
    return B, A, data, data.Gf / float(scale), scale, u


def children(n: int, m: int = 5, out=print):
    """Root cold, then both children of the library's branching choice, cold and
    warm-started with three schedules."""
    B, A, data, Gs, scale, u = setup(n, m)
    F0 = list(range(n))
    out(f"# children: cities, {n} stores, m {m}, greedy design {u:.6g}")
    lo, th, z, ev, s = solve_node(data, Gs, scale, m, [], [], F0)
    out(f"root cold: certified {float(lo):.6g}, {ev} evaluations, {s:.1f} s")
    j = int(np.argmax(z))
    parent = sides_of([], [], F0)
    kids = {"in": ([j], [], [k for k in F0 if k != j]), "out": ([], [j], [k for k in F0 if k != j])}
    out(f"branching market {j} (z = {z[j]:.3f})")
    schedules = {"warm 1e-4 x2000": ((1e-4, 2000),), "warm 1e-3,1e-4 x1000": ((1e-3, 1000), (1e-4, 1000)),
                 "warm 1e-4 x500": ((1e-4, 500),)}
    for name, (I, O, F) in kids.items():
        lo_c, _, _, ev_c, s_c = solve_node(data, Gs, scale, m, I, O, F)
        out(f"  child {name}: cold certified {float(lo_c):.6g}, {ev_c} evaluations, {s_c:.1f} s")
        th0 = inherit(th, parent, sides_of(I, O, F))
        out(f"    inherited multipliers before any step: certified "
            f"{float(exact_bound(th0, data, scale, sides_of(I, O, F), len(F), m - len(I))):.6g}")
        for sname, sch in schedules.items():
            lo_w, _, _, ev_w, s_w = solve_node(data, Gs, scale, m, I, O, F, theta0=th0.copy(), schedule=sch)
            out(f"    {sname}: certified {float(lo_w):.6g}, {ev_w} evaluations, {s_w:.1f} s")


# ----------------------------------------------------------------------
# the library's branch and bound with this bound at its nodes
# ----------------------------------------------------------------------


def search(n: int, m: int = 5, work_limit: float = 20000.0, warm=((1e-3, 1000), (1e-4, 1000)),
           seconds_model=None, out=print):
    """``branch.branch_and_bound`` on the panel with ``node_bound`` replaced by
    the warm-started dual and ``lift_seconds`` by this bound's measured cost."""
    B, A, data, Gs, scale, u = setup(n, m)
    cache: Dict[Tuple, Tuple] = {}
    stats = dict(bounds=0, seconds=0.0, t0=time.perf_counter())

    def key(I, O, F):
        return (tuple(sorted(I)), tuple(sorted(O)), tuple(sorted(F)))

    def parent_of(I, O, F):
        for j in I:
            k = key([x for x in I if x != j], O, list(F) + [j])
            if k in cache:
                return k
        for j in O:
            k = key(I, [x for x in O if x != j], list(F) + [j])
            if k in cache:
                return k
        return None

    def node_bound(dat, mm, I, O, F, lin_t=None, lin_c=None, *, control_block=True):
        I, O, F = list(I), list(O), list(F)
        if not O + F:
            return branch._UNBOUNDED
        pk = parent_of(I, O, F)
        if pk is None:
            lo, th, z, ev, s = solve_node(data, Gs, scale, mm, I, O, F)
            how = "cold"
        else:
            pth, psides = cache[pk]
            th0 = inherit(pth, psides, sides_of(I, O, F))
            lo, th, z, ev, s = solve_node(data, Gs, scale, mm, I, O, F, theta0=th0, schedule=warm)
            how = "warm"
        cache[key(I, O, F)] = (th, sides_of(I, O, F))
        stats["bounds"] += 1
        stats["seconds"] += s
        out(f"{time.perf_counter() - stats['t0']:8.1f}s BND {stats['bounds']:4d} {how} in {len(I)} out {len(O)} "
            f"free {len(F)} certified {float(lo) if lo is not None else float('nan'):.6g} {ev:5d} evals {s:6.1f} s")
        if lo is None:
            return branch._UNBOUNDED
        return branch.NodeBound(lower=lo, relaxation=float(lo), z={j: float(z[f]) for f, j in enumerate(F)})

    real = (branch.node_bound, branch.lift_seconds, branch.run, branch._TopK)
    branch.node_bound = node_bound
    if seconds_model is not None:
        branch.lift_seconds = seconds_model
    real_run = branch.run

    def run(queue, ledger, *, plan, check_before_pop):
        def p(k, node):
            if time.perf_counter() - stats.get("last", 0) > 60:
                stats["last"] = time.perf_counter()
                out(f"{time.perf_counter() - stats['t0']:8.1f}s tick open {len(queue)} least open "
                    f"{float(k):.6g} work {ledger.spent:.0f}/{ledger.limit:.0f}")
            return plan(k, node)
        return real_run(queue, ledger, plan=p, check_before_pop=check_before_pop)
    branch.run = run

    class TopK(bq_TopK := real[3]):
        def offer(self, d):
            before = self.cutoff
            super().offer(d)
            if self.cutoff < before:
                out(f"{time.perf_counter() - stats['t0']:8.1f}s INC {self.cutoff:.6g} {list(d.treated)}")
    branch._TopK = TopK
    from mlsynth.utils.syndes_helpers.exact import SubsetFilter
    try:
        t0 = time.perf_counter()
        res = branch.branch_and_bound(data.B, data.A, [m], filt=SubsetFilter(), work_limit=work_limit)
        cert = res.certificate
        out(f"# done in {time.perf_counter() - t0:.1f} s: design {list(res.designs[0].treated)} "
            f"value {res.designs[0].value:.6g}, certified [{float(cert.lower):.6g}, {float(cert.upper):.6g}], "
            f"closed {res.closed}, open {res.open}, bounds {stats['bounds']} ({stats['seconds']:.0f} s), "
            f"sets priced {res.priced}, modelled work {res.work:.0f}")
    finally:
        branch.node_bound, branch.lift_seconds, branch.run, branch._TopK = real


def main(argv):
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    log = lambda s: print(s, flush=True)   # noqa: E731
    if argv[0] == "children":
        children(int(argv[1]), out=log)
    else:
        n = int(argv[1])
        wl = float(argv[2]) if len(argv) > 2 else 20000.0
        per_k = float(argv[3]) if len(argv) > 3 else None
        model = None if per_k is None else (lambda k, c=per_k: c * (k / 120.0) ** 1.5)
        search(n, work_limit=wl, seconds_model=model, out=log)


if __name__ == "__main__":
    main(sys.argv[1:])
