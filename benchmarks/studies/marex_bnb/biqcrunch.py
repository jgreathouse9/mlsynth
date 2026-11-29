"""The persp+N root bound by the regularized dual of Krislock, Malick and Roupin.

The library bounds a node of MAREX's branch and bound by the persp+N relaxation
(``mlsynth/utils/marex_helpers/branch.py``), solved by Clarabel. Clarabel's
Newton system carries a dense block for each side's semidefinite matrix, so a
bound over ``k`` markets costs about ``k^5`` to ``k^6`` (``node_solvers.log``),
and at 120 markets one root bound runs for tens of minutes.

Krislock, Malick and Roupin (2014, Mathematical Programming 143:61-86, Prop. 2)
bound Max-Cut's semidefinite relaxation by adding ``(alpha/2) ||X||_F^2`` to it
and dualizing every constraint. The inner minimum over the semidefinite cone is
then closed-form, ``-(1/(2 alpha)) ||[S]_-||_F^2`` with ``S`` the dual slack, so
the dual function is differentiable and one evaluation costs one
eigendecomposition. They maximize it by quasi-Newton and lower ``alpha``.

Here the same is done to the library's persp+N bound at the root. The
multipliers are exactly the ones ``branch._certificate`` takes (``y0``,
``alpha``, ``beta``, ``H``, ``mu``, the 2x2 perspective blocks), per side, and
the indicators ``z`` are smoothed the same way. The regularized function only
steers the multipliers: every number reported is ``branch._certificate`` on
them, the library's own exact bound, so the regularization's own error never
enters a reported bound.

    python -m benchmarks.studies.marex_bnb.biqcrunch geolift 4
    python -m benchmarks.studies.marex_bnb.biqcrunch cities 5 120 [--clarabel]

The perspective block's multiplier ``[[a, b], [b, c]] >= 0`` is eliminated in
``a``: ``a`` only lowers the bound (it enters the indicator's coefficient with
the sign that makes the minimum over ``z`` smaller), so its best value is the
least the cone allows, ``a = b^2 / c``. What is left, ``-b^2 / c`` in ``(b, c)``
with ``c > 0``, is concave (the perspective of a square is convex), so the dual
stays concave. A first version parametrized the block as ``a = p^2``,
``c = q^2``, ``b = p q t``; it covers the cone but has a saddle at ``p = q = 0``,
and L-BFGS-B stopped there at the trivial bound. ``H >= 0``, ``mu >= 0`` and
``c >= C_MIN`` are bounds handed to L-BFGS-B.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional

import numpy as np
from scipy.optimize import minimize

from mlsynth.utils.marex_helpers import branch
from mlsynth.utils.marex_helpers.certify import ExactData


# ----------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------


def _ar1(rng, n, phi, sd, burn=100):
    x = np.zeros(n + burn)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + rng.normal(0, sd)
    return x[burn:]


def cities(n_cities: int = 30, seed: int = 0, T: int = 180):
    """The three-cities DGP of ``supergeo/strata_cities.py`` at 30 cities of 3 to 5
    stores (city ``c`` uses spec ``c % 3``), as ``(B, A)``: stores as columns, their
    mean as the target."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    N = _ar1(rng, T, 0.8, 1.0)
    spec = [dict(k=1, A=6.0, beta=(0.1, 0.1), sigma=lambda: 1.0),
            dict(k=2, A=2.0, beta=(0.4, 1.2), sigma=lambda: 1.5),
            dict(k=3, A=1.0, beta=(0.2, 0.2), sigma=lambda: rng.uniform(0.5, 2.0))]
    cols = []
    for c in range(n_cities):
        s = spec[c % 3]
        ns = int(rng.integers(3, 6))
        F = np.stack([_ar1(rng, T, 0.7, 1.0) for _ in range(s["k"])])
        W = 10 * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 2 * np.pi)) + _ar1(rng, T, 0.6, 2.0)
        E = np.zeros(T)
        for u in range(T):
            E[u] = (0.7 * E[u - 1] if u else 0.0) + (rng.normal(5, 2) if rng.random() < 0.05 else 0.0)
        phase = rng.uniform(0, 2 * np.pi)
        for i in range(ns):
            ty = int(i >= ns // 2)
            lam = rng.normal(1.0 if ty == 0 else -0.5, 0.2, s["k"]) * 3
            y = (rng.normal(100, 20) + rng.normal(1, 0.3) * N + lam @ F + rng.normal(s["beta"][ty], 0.05) * W
                 + rng.normal(s["A"], 0.5) * np.sin(2 * np.pi * t / 52 + phase + rng.normal(0, 0.3))
                 + rng.normal(1.0, 0.3) * np.cos(2 * np.pi * t / 4.33 + rng.uniform(0, 2 * np.pi))
                 + rng.normal(1, 0.2) * E + _ar1(rng, T, 0.3, s["sigma"]()))
            if c % 3 == 2:
                y = y + rng.normal(0.05, 0.03) * t + (3.0 if ty == 0 else 8.0) * ((t % 13) < 2)
            cols.append(y)
    B = np.stack(cols, axis=1)
    return B, B.mean(axis=1)


# ----------------------------------------------------------------------
# the regularized dual at the root
# ----------------------------------------------------------------------


#: The least ``c`` of a perspective multiplier, so ``a = b^2 / c`` stays finite.
C_MIN = 1e-12


@dataclass
class Layout:
    """Where each side's multipliers sit in the parameter vector. At the root
    both sides use every market and every market is free."""

    k: int

    @property
    def iu(self):
        return np.triu_indices(self.k)

    @property
    def per_side(self) -> int:
        k = self.k
        return 2 + k + k * (k + 1) // 2 + 3 * k   # y0, alpha, beta, H, mu, b, c

    def split(self, th):
        k = self.k
        nh = k * (k + 1) // 2
        o = 0
        y0, al = th[o], th[o + 1]; o += 2
        beta = th[o:o + k]; o += k
        h = th[o:o + nh]; o += nh
        mu = th[o:o + k]; o += k
        b = th[o:o + k]; o += k
        c = th[o:o + k]; o += k
        return y0, al, beta, h, mu, b, c

    def bounds(self):
        k = self.k
        nh = k * (k + 1) // 2
        return ([(None, None)] * (2 + k) + [(0.0, None)] * nh + [(0.0, None)] * k
                + [(None, None)] * k + [(C_MIN, None)] * k)


def _sym(h, k, iu):
    H = np.zeros((k, k))
    H[iu] = h
    return H + np.triu(H, 1).T


def _side_parts(Gs, th, lay: Layout, control: bool):
    """S (k+1 square), the constant and the indicator coefficients of one side."""
    k, iu = lay.k, lay.iu
    y0, al, beta, h, mu, b, c = lay.split(th)
    H = _sym(h, k, iu)
    a = b * b / c
    S = np.empty((k + 1, k + 1))
    S[0, 0] = -y0
    blk = Gs - H - (beta[:, None] + beta[None, :]) / 2
    blk[np.diag_indices(k)] -= c
    S[1:, 1:] = blk
    xc = -al + beta + mu - 2 * b
    S[0, 1:] = S[1:, 0] = xc / 2
    const = y0 + al
    if control:
        const -= float(np.sum(mu + a))
        cz = mu + a
    else:
        cz = -(mu + a)
    return S, const, cz, (H, a, b, c)


def _capped_projection(v, r):
    """Euclidean projection of ``v`` onto {z in [0,1]^n, sum z = r}, exactly.

    ``sum clip(v - tau, 0, 1)`` is piecewise linear and nonincreasing in ``tau``
    with breakpoints at ``v_i`` and ``v_i - 1``; the root is found on the segment
    that brackets ``r``, so the result is feasible however large ``v`` is.
    """
    bps = np.unique(np.concatenate([v, v - 1.0]))
    total = lambda tau: float(np.clip(v - tau, 0.0, 1.0).sum())   # noqa: E731
    lo, hi = 0, bps.size - 1               # total(bps[lo]) >= r >= total(bps[hi])
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if total(bps[mid]) >= r:
            lo = mid
        else:
            hi = mid
    a, b = bps[lo], bps[hi]
    ta, tb = total(a), total(b)
    tau = a if ta == tb else a + (ta - r) * (b - a) / (ta - tb)
    z = np.clip(v - tau, 0.0, 1.0)
    return z


def _zmin(cz, r, rho):
    """min over z in [0,1]^n, sum z = r of cz'z + (rho/2)|z|^2, and its z: the
    projection of -cz/rho onto the capped simplex."""
    z = _capped_projection(-cz / rho, r)
    return float(cz @ z + rho / 2 * z @ z), z


def value_grad(th_all, Gs, lay: Layout, r: int, rho: float):
    """The regularized dual function (to be maximized) and its gradient."""
    k, iu, P = lay.k, lay.iu, lay.per_side
    total, cz_sum, grads, Ds, parts = 0.0, np.zeros(k), [], [], []
    for side in (0, 1):
        th = th_all[side * P:(side + 1) * P]
        S, const, cz, extra = _side_parts(Gs, th, lay, control=bool(side))
        w, V = np.linalg.eigh(S)
        neg = np.minimum(w, 0.0)
        total += const - float(neg @ neg) / (2 * rho)
        D = (V * (-neg / rho)) @ V.T              # the inner minimizer (-S)_+ / rho
        cz_sum += cz
        Ds.append(D); parts.append((th, extra))
    psi, z = _zmin(cz_sum, r, rho)
    total += psi
    g_all = np.zeros_like(th_all)
    for side in (0, 1):
        th, (H, a, b, c) = parts[side]
        D = Ds[side]
        y0, al, beta, h, mu, b_, c_ = lay.split(th)
        Db = D[1:, 1:]
        d0 = D[0, 1:]                              # d <D,S> / d xc = D[0, a+1]
        g = np.zeros(P)
        o = 0
        g[o] = 1.0 - D[0, 0]
        g[o + 1] = 1.0 - d0.sum(); o += 2
        g[o:o + k] = -Db.sum(axis=1) + d0; o += k
        Gh = -2 * Db
        Gh[np.diag_indices(k)] = -np.diag(Db)
        nh = k * (k + 1) // 2
        g[o:o + nh] = Gh[iu]; o += nh
        dz = (-1.0 + z) if side else (-z)          # d(const + cz'z)/d(mu or a)
        g[o:o + k] = d0 + dz; o += k
        da, db, dc = dz, -2 * d0, -np.diag(Db)
        g[o:o + k] = db + da * 2 * b_ / c_
        g[o + k:o + 2 * k] = dc - da * b_ * b_ / (c_ * c_)
        g_all[side * P:(side + 1) * P] = g
    return total, g_all


def float_bound(th_all, Gs, lay: Layout, r: int) -> float:
    """The unregularized certificate in floating point (for tracking only)."""
    P, out, cz_sum = lay.per_side, 0.0, np.zeros(lay.k)
    for side in (0, 1):
        S, const, cz, _ = _side_parts(Gs, th_all[side * P:(side + 1) * P], lay, bool(side))
        out += const + 2 * min(0.0, float(np.linalg.eigvalsh(S)[0]))
        cz_sum += cz
    return out + float(np.sort(cz_sum)[:r].sum())


def exact_bound(th_all, data: ExactData, scale: Fraction, lay: Layout, r: int) -> Optional[Fraction]:
    """``branch._certificate`` on the multipliers: the library's exact bound."""
    k, P = lay.k, lay.per_side
    U = list(range(k))
    sides = []
    for side in (0, 1):
        y0, al, beta, h, mu, b, c = lay.split(th_all[side * P:(side + 1) * P])
        H = _sym(h, k, lay.iu)
        Lam = [np.array([[b[i] ** 2 / c[i], b[i]], [b[i], c[i]]]) for i in range(k)]
        sides.append(branch._SideDuals(U=U, free=[(i, i) for i in range(k)], control=bool(side), lin=None,
                                       y0=float(y0), alpha=float(al), beta=np.asarray(beta, float), H=H,
                                       mu=[float(v) for v in mu], Lam=Lam))
    return branch._certificate(data.gram, scale, r, k, sides)


def incumbent(B, A, m):
    """A design by greedy selection on the treated fit, and its objective: the
    scale the dual is solved in. Any positive scale keeps the bound valid."""
    from mlsynth.utils.marex_helpers.exact import side_fit
    n = B.shape[1]
    S: List[int] = []
    for _ in range(m):
        S.append(min((j for j in range(n) if j not in S),
                      key=lambda j: side_fit(B, A, S + [j])[0]))
    rest = [j for j in range(n) if j not in S]
    return S, side_fit(B, A, S)[0] + side_fit(B, A, rest)[0]


def solve(B, A, m, *, rho0=0.1, rho_min=1e-4, shrink=0.1, maxiter=2000, log=print, certify_every=True,
          log_every=500):
    """Run the continuation; return rows (rho, iterations, evaluations, seconds, float bound, exact bound).

    The Gram matrix is divided by a power of two near a design's objective, so
    the optimum is about 1 in the dual's units. The library's own scale (the
    largest diagonal entry) put GeoLift's optimum at 6.5e-5 of it, about 15,000
    times below the entries of the matrix, and L-BFGS-B's line search failed at a
    bound of -0.06 in those units; scaled to the optimum, the same multipliers
    reached 0.980 of it.

    The schedule (rho 0.1 to 1e-4, 2,000 iterations a stage) is the one the
    root-cause analysis in ``results/rca_biqcrunch.md`` measured: on GeoLift
    with four treated it reaches 0.9765 of the optimum in 11.5 s, where rho
    from 10 with 5,000 iterations a stage took 46.6 s to reach 0.9787. The
    stages at rho 10 and 1 ended below zero and gave the next stage nothing.
    """
    data = ExactData(B, A)
    n = data.n
    S0, u = incumbent(B, A, m)
    scale = Fraction(2) ** round(math.log2(u))
    log(f"  incumbent {u:.6g} (greedy {sorted(S0)}), dual scale 2^{round(math.log2(u))}")
    Gs = data.Gf / float(scale)
    lay = Layout(n)
    th = np.zeros(2 * lay.per_side)
    for side in (0, 1):                           # c = 1: inside its bound
        o = side * lay.per_side + 2 + lay.k + lay.k * (lay.k + 1) // 2 + 2 * lay.k
        th[o:o + lay.k] = 1.0
    bnds = lay.bounds() * 2
    rows, rho, t0, evals = [], rho0, time.perf_counter(), [0]
    while rho >= rho_min * 0.999:
        def f(x, rho=rho):
            evals[0] += 1
            v, g = value_grad(x, Gs, lay, m, rho)
            return -v, -g
        it = [0]

        def every(xk, rho=rho):
            it[0] += 1
            if it[0] % log_every == 0:
                log(f"    rho {rho:8.1e}  iter {it[0]:5d}  {time.perf_counter() - t0:8.1f} s  "
                    f"float bound {float_bound(xk, Gs, lay, m) * float(scale):.6g}")
        res = minimize(f, th, jac=True, method="L-BFGS-B", bounds=bnds, callback=every,
                       options=dict(maxiter=maxiter, maxcor=20, ftol=1e-15, gtol=1e-12))
        th = res.x
        fb = float_bound(th, Gs, lay, m) * float(scale)
        eb = exact_bound(th, data, scale, lay, m) if certify_every else None
        row = (rho, int(res.nit), evals[0], time.perf_counter() - t0, fb, None if eb is None else float(eb))
        rows.append(row)
        log(f"  rho {rho:8.1e}  iters {res.nit:5d}  evals {evals[0]:6d}  {row[3]:8.1f} s  "
            f"float bound {fb:.6g}  certified {row[5] if row[5] is None else f'{row[5]:.6g}'}")
        rho *= shrink
    return rows


def clarabel(B, A, m):
    data = ExactData(B, A)
    t0 = time.perf_counter()
    nb = branch.node_bound(data, m, [], [], list(range(data.n)))
    return (None if nb.lower is None else float(nb.lower)), time.perf_counter() - t0


def optimum(B, A, m):
    """The exact optimum by the library's enumeration (only where it is affordable)."""
    from mlsynth.utils.marex_helpers.exact import search_cluster
    from mlsynth.utils.syndes_helpers.exact import SubsetFilter
    t0 = time.perf_counter()
    d = search_cluster(B, A, [m], filt=SubsetFilter())[0]
    return float(d.value), time.perf_counter() - t0


def main(argv: List[str]):
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    name, m = argv[0], int(argv[1])
    if name == "geolift":
        from benchmarks.studies.marex_bnb.panels import geolift
        B, A = geolift()
    else:
        n = int(argv[2])
        B, _ = cities()
        B = B[:, :n]
        A = B.mean(axis=1)
    print(f"# {name}, {B.shape[1]} markets, {B.shape[0]} periods, m = {m}", flush=True)
    if "--optimum" in argv:
        v, s = optimum(B, A, m)
        print(f"optimum {v:.6g} ({s:.1f} s)", flush=True)
    if "--clarabel" in argv:
        v, s = clarabel(B, A, m)
        print(f"clarabel certified {v if v is None else f'{v:.6g}'} ({s:.1f} s)", flush=True)
    if "--no-dual" not in argv:
        solve(B, A, m, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main(sys.argv[1:])
