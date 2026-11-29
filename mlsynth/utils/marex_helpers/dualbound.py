"""The persp+N node bound by its regularized dual, for nodes too large for an
interior-point solve.

``branch.node_bound`` solves the persp+N relaxation of a node with Clarabel. An
interior-point step factors a dense system whose size grows with the square of
each semidefinite block, so one bound over ``k`` markets costs about ``k^5`` to
``k^6``: 3.7 s at 40 markets, 27 s at 60, 103 s at 80, and more than 16 minutes
at 120 (``benchmarks/studies/marex_bnb/results/biqcrunch_cities_n*.log``).

Krislock, Malick and Roupin (2014, Mathematical Programming 143:61-86, Prop. 2)
add ``(rho/2) |M|_F^2`` to a semidefinite relaxation and dualize every
constraint. The minimum over the semidefinite cone is then closed-form,

    min over M >= 0 of <S, M> + (rho/2) |M|_F^2 = -(1 / (2 rho)) |S_-|_F^2,

with ``S`` the dual slack and ``S_-`` its negative part, so the dual function is
differentiable and one evaluation is one eigendecomposition per side. Here it is
maximized by L-BFGS-B over exactly the multipliers ``branch._certificate`` takes
(``y0``, ``alpha``, ``beta``, ``H``, ``mu`` and the 2x2 perspective blocks), with
``rho`` lowered by ten each stage. The regularized value only steers the
multipliers: the bound a node receives is ``branch._certificate`` on them, the
library's exact certificate, so the regularization's own error never enters it.

The perspective multiplier ``[[a, b], [b, c]] >= 0`` is eliminated in ``a``.
``a`` only lowers the bound, so its best value is the least the cone allows,
``a = b^2 / c``, and ``-b^2 / c`` is concave in ``(b, c)`` with ``c > 0`` (the
perspective of a square is convex). A parametrization ``a = p^2``, ``c = q^2``,
``b = p q t`` also covers the cone, but it has a saddle at ``p = q = 0`` where
L-BFGS-B stopped at the trivial bound. The indicators ``z`` over the free
markets (``sum z = r``) are smoothed the same way; their step is the Euclidean
projection onto the capped simplex (:func:`capped_projection`).

Scale. The dual is solved in units of a power of two near a design's objective
(:func:`scale_near`), so the optimum is about 1. In units of the Gram matrix's
largest entry, GeoLift's optimum sits 15,000 times below the matrix's entries,
and L-BFGS-B's line search failed at a bound of -0.06 in those units.

Schedule and warm start. A node with no parent starts cold and runs ``rho`` from
0.1 to 1e-4 with 2,000 iterations a stage (:data:`SCHEDULE_COLD`). A child starts
from its parent's multipliers restricted to its own markets (:func:`inherit`)
and runs ``rho`` 1e-3 then 1e-4 with 1,000 iterations each
(:data:`SCHEDULE_WARM`), about a quarter of the cold cost. The schedule was set
by the root-cause analysis in ``benchmarks/studies/marex_bnb/results/
rca_biqcrunch.md``: a schedule from ``rho = 10`` took four times as long for the
same bound.

Against Clarabel, on the same nodes, the bound is 1 to 3% weaker. Its number of
evaluations stays near 8,400 from 40 to 120 markets, so its time grows only with
the cost of an eigendecomposition; ``branch`` uses it above
``branch.DUAL_ABOVE`` markets, where it is the faster of the two.
"""
from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ...exceptions import MlsynthConfigError

logger = logging.getLogger(__name__)

#: The least ``c`` of a perspective multiplier, so ``a = b^2 / c`` stays finite.
C_MIN = 1e-12

#: ``(rho, iterations)`` per stage for a node with no parent's multipliers.
SCHEDULE_COLD = ((1e-1, 2000), (1e-2, 2000), (1e-3, 2000), (1e-4, 2000))

#: ``(rho, iterations)`` per stage for a node started from its parent's.
SCHEDULE_WARM = ((1e-3, 1000), (1e-4, 1000))


def ensure_handler(log: logging.Logger) -> None:
    """With ``verbose`` on and no handler configured anywhere, write to stderr."""
    if log.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def scale_near(level: float) -> Fraction:
    """The power of two nearest ``level`` (in the logarithm)."""
    if not (math.isfinite(level) and level > 0):
        raise MlsynthConfigError(
            f"The dual bound's scale needs a positive, finite level; got {level!r}.")
    return Fraction(2) ** round(math.log2(level))


# ----------------------------------------------------------------------
# a node's two sides and their multipliers
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Side:
    """One side of a node: its markets ``U`` (sorted), the pairs (position in
    ``U``, position in ``F``) of its free markets, and whether it is the control
    side, whose indicator is ``1 - z``.

    Its multipliers are laid out as ``y0, alpha, beta (k), H (upper triangle,
    k (k + 1) / 2), mu (nf), b (nf), c (nf)``.
    """

    U: Tuple[int, ...]
    free: Tuple[Tuple[int, int], ...]
    control: bool

    @property
    def k(self) -> int:
        return len(self.U)

    @property
    def nf(self) -> int:
        return len(self.free)

    @property
    def size(self) -> int:
        return 2 + self.k + self.k * (self.k + 1) // 2 + 3 * self.nf

    def split(self, th: np.ndarray):
        k, nf, nh = self.k, self.nf, self.k * (self.k + 1) // 2
        o = 2 + k
        return (th[0], th[1], th[2:o], th[o:o + nh], th[o + nh:o + nh + nf],
                th[o + nh + nf:o + nh + 2 * nf], th[o + nh + 2 * nf:o + nh + 3 * nf])

    def bounds(self) -> list:
        nh = self.k * (self.k + 1) // 2
        return ([(None, None)] * (2 + self.k) + [(0.0, None)] * (nh + self.nf)
                + [(None, None)] * self.nf + [(C_MIN, None)] * self.nf)

    def start(self) -> np.ndarray:
        th = np.zeros(self.size)
        th[self.size - self.nf:] = 1.0
        return th


def sides_of(I: Sequence[int], O: Sequence[int], F: Sequence[int]) -> Tuple[Side, Side]:
    """The treated side over ``I + F`` and the control side over ``O + F``."""
    pos = {int(j): f for f, j in enumerate(F)}
    out = []
    for control, U in ((False, sorted(map(int, list(I) + list(F)))),
                       (True, sorted(map(int, list(O) + list(F))))):
        out.append(Side(U=tuple(U), free=tuple((i, pos[j]) for i, j in enumerate(U) if j in pos),
                        control=control))
    return out[0], out[1]


def size_of(sides) -> int:
    return sum(s.size for s in sides)


def start_of(sides) -> np.ndarray:
    return np.concatenate([s.start() for s in sides])


def bounds_of(sides) -> list:
    return [b for s in sides for b in s.bounds()]


def _sym(h: np.ndarray, k: int) -> np.ndarray:
    H = np.zeros((k, k))
    H[np.triu_indices(k)] = h
    return H + np.triu(H, 1).T


def multipliers(th: np.ndarray, sides) -> List[tuple]:
    """Per side ``(y0, alpha, beta, H, mu, Lam)``, ``Lam`` the 2x2 perspective
    multipliers with ``a = b^2 / c``: what ``branch._certificate`` takes."""
    out, o = [], 0
    for s in sides:
        y0, al, beta, h, mu, b, c = s.split(th[o:o + s.size])
        o += s.size
        Lam = [np.array([[b[q] ** 2 / c[q], b[q]], [b[q], c[q]]]) for q in range(s.nf)]
        out.append((float(y0), float(al), np.asarray(beta, float), _sym(h, s.k),
                    [float(v) for v in mu], Lam))
    return out


def inherit(th_parent: np.ndarray, parent, child) -> np.ndarray:
    """A parent's multipliers restricted to a child's markets.

    A child fixes free markets in or out, so each of its sides uses a subset of
    the parent's same side and frees a subset of its free markets; every entry is
    carried by market, and nothing new needs a value.
    """
    out, op = [], 0
    for ps, cs in zip(parent, child):
        y0, al, beta, h, mu, b, c = ps.split(th_parent[op:op + ps.size])
        op += ps.size
        idx = {j: i for i, j in enumerate(ps.U)}
        keep = [idx[j] for j in cs.U]
        Hc = _sym(h, ps.k)[np.ix_(keep, keep)]
        pfree = {ps.U[i]: q for q, (i, _) in enumerate(ps.free)}
        th = cs.start()
        th[0], th[1] = y0, al
        p = 2
        th[p:p + cs.k] = beta[keep]
        p += cs.k
        nh = cs.k * (cs.k + 1) // 2
        th[p:p + nh] = Hc[np.triu_indices(cs.k)]
        p += nh
        for q, (i, _) in enumerate(cs.free):
            pq = pfree[cs.U[i]]
            th[p + q], th[p + cs.nf + q], th[p + 2 * cs.nf + q] = mu[pq], b[pq], c[pq]
        out.append(th)
    return np.concatenate(out)


# ----------------------------------------------------------------------
# the regularized dual
# ----------------------------------------------------------------------


def capped_projection(v: np.ndarray, r: int) -> np.ndarray:
    """The Euclidean projection of ``v`` onto ``{z in [0, 1]^n : sum z = r}``.

    ``sum clip(v - tau, 0, 1)`` is piecewise linear and nonincreasing in ``tau``,
    with breakpoints at ``v_i`` and ``v_i - 1``; the root is found on the segment
    that brackets ``r``, so the result is feasible however large ``v`` is. A
    bisection on ``tau`` lost feasibility at coefficients near 1e12 and let the
    dual grow without bound.
    """
    v = np.asarray(v, dtype=float)
    bps = np.unique(np.concatenate([v, v - 1.0]))

    def total(tau):
        return float(np.clip(v - tau, 0.0, 1.0).sum())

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
    return np.clip(v - tau, 0.0, 1.0)


def _parts(Gs, th, s: Side, lin, nF: int):
    k = s.k
    y0, al, beta, h, mu, b, c = s.split(th)
    a = b * b / c
    fi = np.fromiter((i for i, _ in s.free), dtype=int, count=s.nf)
    ff = np.fromiter((f for _, f in s.free), dtype=int, count=s.nf)
    U = list(s.U)
    S = np.empty((k + 1, k + 1))
    S[0, 0] = -y0
    blk = Gs[np.ix_(U, U)] - _sym(h, k) - (beta[:, None] + beta[None, :]) / 2
    blk[fi, fi] -= c
    S[1:, 1:] = blk
    xc = -al + beta
    if lin is not None:
        xc = xc + lin[U]
    xc[fi] += mu - 2 * b
    S[0, 1:] = S[1:, 0] = xc / 2
    const = y0 + al
    cz = np.zeros(nF)
    if s.control:
        const -= float(np.sum(mu + a))
        cz[ff] += mu + a
    else:
        cz[ff] -= mu + a
    return S, const, cz, (fi, ff, b, c)


def value_grad(th_all, Gs, sides, lins, nF: int, r: int, rho: float):
    """The regularized dual function, its gradient, and the indicators.

    ``Gs`` and ``lins`` (one penalty vector over the cluster, or ``None``, per
    side) are in the dual's units.
    """
    total, cz_sum, store, o = 0.0, np.zeros(nF), [], 0
    for s, lin in zip(sides, lins):
        th = th_all[o:o + s.size]
        o += s.size
        S, const, cz, extra = _parts(Gs, th, s, lin, nF)
        w, V = np.linalg.eigh(S)
        neg = np.minimum(w, 0.0)
        total += const - float(neg @ neg) / (2 * rho)
        store.append(((V * (-neg / rho)) @ V.T, extra))   # the inner minimizer
        cz_sum += cz
    z = np.zeros(nF)
    if nF:
        z = capped_projection(-cz_sum / rho, r)
        total += float(cz_sum @ z + rho / 2 * z @ z)
    g_all, o = np.zeros_like(th_all), 0
    for s, (D, (fi, ff, b, c)) in zip(sides, store):
        k, nf, nh = s.k, s.nf, s.k * (s.k + 1) // 2
        Db, d0 = D[1:, 1:], D[0, 1:]
        g = np.empty(s.size)
        g[0] = 1.0 - D[0, 0]
        g[1] = 1.0 - d0.sum()
        g[2:2 + k] = -Db.sum(axis=1) + d0
        Gh = -2 * Db
        Gh[np.diag_indices(k)] = -np.diag(Db)
        p = 2 + k
        g[p:p + nh] = Gh[np.triu_indices(k)]
        p += nh
        dz = (z[ff] - 1.0) if s.control else -z[ff]      # d(const + cz'z) / d(mu or a)
        g[p:p + nf] = d0[fi] + dz
        g[p + nf:p + 2 * nf] = -2 * d0[fi] + dz * 2 * b / c
        g[p + 2 * nf:p + 3 * nf] = -np.diag(Db)[fi] - dz * b * b / (c * c)
        g_all[o:o + s.size] = g
        o += s.size
    return total, g_all, z


def float_bound(th_all, Gs, sides, lins, nF: int, r: int) -> float:
    """The certificate in floating point, for the log only."""
    out, cz_sum, o = 0.0, np.zeros(nF), 0
    for s, lin in zip(sides, lins):
        S, const, cz, _ = _parts(Gs, th_all[o:o + s.size], s, lin, nF)
        o += s.size
        out += const + 2 * min(0.0, float(np.linalg.eigvalsh(S)[0]))
        cz_sum += cz
    return out + (float(np.sort(cz_sum)[:r].sum()) if nF else 0.0)


def maximize(th0: np.ndarray, fun: Callable, bounds: list, maxiter: int) -> np.ndarray:
    """L-BFGS-B on ``-fun``; ``fun`` returns ``(value, gradient)``."""
    def neg(x):
        v, g = fun(x)
        return -v, -g
    res = minimize(neg, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=maxiter, maxcor=20, ftol=1e-16, gtol=1e-14))
    return res.x


def solve(Gs, sides, lins, nF: int, r: int, *, start: Optional[np.ndarray] = None,
          scale: float = 1.0, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Maximize the regularized dual; return the multipliers and the indicators.

    Cold from :meth:`Side.start` on :data:`SCHEDULE_COLD`, or from ``start`` on
    :data:`SCHEDULE_WARM`. With ``verbose``, one INFO line per stage.
    """
    if verbose:
        ensure_handler(logger)
    th = start_of(sides) if start is None else np.asarray(start, dtype=float).copy()
    schedule = SCHEDULE_COLD if start is None else SCHEDULE_WARM
    bnds = bounds_of(sides)
    t0 = time.perf_counter()
    for rho, iters in schedule:
        th = maximize(th, lambda x, rho=rho: value_grad(x, Gs, sides, lins, nF, r, rho)[:2],
                      bnds, iters)
        if not np.all(np.isfinite(th)):
            break
        if verbose:
            logger.info("dual bound: rho %.0e, %d markets, bound %.6g, %.1f s",
                        rho, max(s.k for s in sides),
                        float_bound(th, Gs, sides, lins, nF, r) * scale, time.perf_counter() - t0)
    if not np.all(np.isfinite(th)):
        return th, np.zeros(nF)
    z = value_grad(th, Gs, sides, lins, nF, r, schedule[-1][0])[2]
    return th, z
