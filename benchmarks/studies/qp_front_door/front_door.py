"""One entry point, one record and one log for a convex regression QP.

The problem is least squares over the simplex, the synthetic control program:

    minimise f(w) = ||A - B w||^2   subject to   w >= 0,  sum(w) = 1.

:func:`solve` checks the data, picks a solver, runs it, and passes the point it
returns to :func:`certify`, which never sees the solver. Every method fills the
same :class:`Record`; each has its own trajectory columns (:data:`TRAJECTORY`).
``SOURCES.md`` holds the page behind each step. A spike for issue #1065: no
estimator calls it.
"""
from __future__ import annotations

import dataclasses
import logging
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError

logger = logging.getLogger(__name__)

_EPS = float(np.finfo(float).eps)
#: ``certified``: the gap is at most this share of the objective, plus rounding.
CERTIFIED = 1e-9
#: A weight at or below this is rounding left by the solve, and is set to zero.
#: The weights sum to one, so this is a share of the total.
DUST = 1e-13
#: ``solved``: the same test at a looser share.
SOLVED = 1e-4

#: What one row of each method's trajectory holds.
TRAJECTORY: Dict[str, Tuple[str, ...]] = {
    "active_set": ("iteration", "seconds", "action", "column", "step", "free",
                   "rank", "objective", "gap"),
    "projected_gradient": ("iteration", "seconds", "step", "momentum", "moved",
                           "support", "objective", "gap"),
}


# --------------------------------------------------------------------------- #
# The record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Identity:
    """Who solved it: the method, why it was picked, and its settings."""
    method: str
    reason: str
    settings: Dict[str, Any]


@dataclass(frozen=True)
class Problem:
    """What was solved. ``rank`` is of ``B``, with LAPACK's cutoff."""
    kind: str
    rows: int
    columns: int
    rank: int
    largest: float
    smallest: float


@dataclass(frozen=True)
class Outcome:
    """How it ended.

    ``status`` is ``certified``, ``solved``, ``cap_reached`` or ``inaccurate``.
    ``uniqueness`` is ``unique``, ``face`` (weights can move at no cost, in
    ``face_dimension`` directions) or ``unknown``, the verdict for a point that
    is not certified and for a flat direction the bounds may block.
    """
    status: str
    uniqueness: str
    face_dimension: Optional[int]


@dataclass(frozen=True)
class Result:
    """The answer. ``prices[j]`` is the rate at which the best objective rises
    as weight is forced onto column ``j``; zero on the support."""
    weights: np.ndarray
    support: np.ndarray
    objective: float
    bound: float
    gap: float
    prices: np.ndarray


@dataclass(frozen=True)
class Quality:
    """How far to trust it. ``rounding`` bounds the floating-point error of
    ``gap``; ``condition`` is of the least squares problem on the support."""
    relative_gap: float
    rounding: float
    most_negative_weight: float
    sum_error: float
    condition: float
    smallest_price: float


@dataclass(frozen=True)
class Repairs:
    """What was changed in the solver's point before it was certified: the
    largest weight set to zero, and how far the sum was from one."""
    clipped: float
    rescaled: float


@dataclass(frozen=True)
class Work:
    """The cost. ``fewest_possible`` is the least number of steps an active-set
    run can take from its start to this support, one constraint a step."""
    iterations: int
    fewest_possible: Optional[int]
    solve_seconds: float
    record_seconds: float
    trajectory: Optional[Tuple[Dict[str, Any], ...]]


@dataclass(frozen=True)
class Record:
    identity: Identity
    problem: Problem
    outcome: Outcome
    result: Result
    quality: Quality
    repairs: Repairs
    work: Work

    def summary(self, names: Optional[Sequence[str]] = None) -> str:
        """The record as text, the same layout for every method."""
        p, o, r, q, w = self.problem, self.outcome, self.result, self.quality, self.work
        label = (lambda j: str(names[j])) if names is not None else (lambda j: f"#{j}")
        face = f" (dimension {o.face_dimension})" if o.uniqueness == "face" else ""
        least = "" if w.fewest_possible is None else f" (fewest possible {w.fewest_possible})"
        lines = [
            f"problem    {p.kind}: {p.rows} rows, {p.columns} columns, rank {p.rank}, "
            f"entries {p.smallest:g} to {p.largest:g}",
            f"method     {self.identity.method} ({self.identity.reason})",
            f"status     {o.status}; weights {o.uniqueness}{face}",
            f"objective  {r.objective:.10g}",
            f"bound      {r.bound:.10g}   gap {r.gap:.2e}, {q.relative_gap:.1e} of the "
            f"objective, rounding {q.rounding:.1e}",
            f"quality    lowest weight {q.most_negative_weight:.1e}, sum off by "
            f"{q.sum_error:.1e}, condition {q.condition:.3g}, "
            f"smallest price {q.smallest_price:.3g}",
            f"repairs    clipped {self.repairs.clipped:.1e}, rescaled "
            f"{self.repairs.rescaled:.1e}",
            f"work       {w.iterations} iterations{least}, "
            f"{1e3 * w.solve_seconds:.2f} ms solving, {1e3 * w.record_seconds:.2f} ms "
            f"certifying",
            "weights    " + ", ".join(
                f"{label(j)} {r.weights[j]:.3f}"
                for j in r.support[np.argsort(-r.weights[r.support])]),
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# The certificate
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Certificate:
    objective: float
    gap: float
    rounding: float
    gradient: np.ndarray
    certified: bool


def certify(B: np.ndarray, A: np.ndarray, w: np.ndarray) -> Certificate:
    """How far ``w`` can be from the best, from the data and ``w`` alone.

    A convex function lies above its tangent, so for every feasible ``y``,
    ``f(y) >= f(w) + g'(y - w)`` with ``g`` the gradient at ``w``. The right side
    is smallest at a vertex, which gives ``best >= f(w) - (g'w - min g)``. The
    bracket is the gap. It holds at any feasible ``w``, a poor one included.

    On the simplex ``A - B w = -D w`` with ``D = B - A 1'``, and ``D`` is used
    because it carries no common level. ``rounding`` is the standard bound on
    the inner products that form the gap.
    """
    D = B - A[:, None]
    r = D @ w
    g = 2.0 * (D.T @ r)
    f = float(r @ r)
    gap = max(0.0, float(g @ w - g.min()))
    size = 2.0 * float((np.abs(D).T @ (np.abs(D) @ w)).max())
    rounding = 4.0 * (D.shape[0] + D.shape[1] + 4) * _EPS * size
    return Certificate(f, gap, rounding, g, bool(gap <= CERTIFIED * f + rounding))


def _uniqueness(D: np.ndarray, w: np.ndarray, cert: Certificate):
    """Whether another weight vector does as well, and the support's condition.

    Two minimisers have the same fit ``D w``: were the fits different, the point
    halfway would do better. So they share one gradient, and both put weight
    only where the price is zero. Their difference then sums to zero, lives on
    those columns, and is sent to zero by ``D``. No such direction: unique. One
    that lives on the support alone can be followed both ways: a face.
    """
    if not cert.certified:
        return "unknown", None, _null(D[:, w > 0])[1]
    prices = cert.gradient - cert.gradient @ w
    # a price is zero up to the certified gap: sum w_j (price) is within it
    size = 2.0 * np.linalg.norm(D, axis=0) * np.sqrt(cert.objective)
    zero = (w > 0) | (prices <= 1e-9 * size + cert.rounding)
    flat_support, condition = _null(D[:, w > 0])
    flat, _ = _null(D[:, zero]) if zero.sum() > (w > 0).sum() else (flat_support, 0.0)
    if flat == 0:
        return "unique", 0, condition
    if flat_support == flat or _can_enter(D[:, zero], w[zero]):
        return "face", flat, condition
    return "unknown", None, condition


def _null(M: np.ndarray) -> Tuple[int, float]:
    """Flat directions of a block on the sum-to-zero plane, and its condition."""
    n = M.shape[1]
    if n == 1:
        return 0, 1.0
    s = np.linalg.svd(M[:, :-1] - M[:, -1:], compute_uv=False)
    cut = max(M.shape) * _EPS * max(s[0], float(np.abs(M).max()))
    rank = int(np.count_nonzero(s > cut))
    return n - 1 - rank, float(s[0] / s[rank - 1]) if rank else 1.0


def _can_enter(M: np.ndarray, w: np.ndarray) -> bool:
    """Whether a zero weight with zero price has a column the support copies.

    Enough for a face, not needed for one; the other cases read ``unknown``.
    """
    on = np.flatnonzero(w > 0)
    P = np.vstack([M[:, on], np.ones(on.size)])
    for j in np.flatnonzero(w == 0):
        q = np.append(M[:, j], 1.0)
        v = np.linalg.lstsq(P, q, rcond=None)[0]
        if np.linalg.norm(P @ v - q) <= 1e-12 * np.linalg.norm(q):
            return True
    return False


# --------------------------------------------------------------------------- #
# The solvers: each takes D and returns (w, iterations, finished, fewest)
# --------------------------------------------------------------------------- #
def _active_set(D: np.ndarray, max_iter: int, emit: Optional[Callable]):
    """The primal active-set method, one constraint added or dropped a step.

    The free block is solved through its column differences, so the sum stays
    one and no cross-product matrix is formed.
    """
    m, n = D.shape
    w = np.full(n, 1.0 / n)
    free = np.ones(n, dtype=bool)
    norms = np.linalg.norm(D, axis=0)
    for it in range(1, max_iter + 1):
        idx = np.flatnonzero(free)
        target, rank = np.ones(1), 0
        if idx.size > 1:
            F = D[:, idx]
            v, _, rank, _ = np.linalg.lstsq(
                F[:, :-1] - F[:, -1:], -(F @ w[idx]), rcond=None)
            target = w[idx] + np.append(v, -v.sum())
        action, column, step = "stop", -1, 1.0
        low = np.flatnonzero(target < 0.0)
        if low.size:                              # a weight reaches zero first
            cur = w[idx]
            ratio = cur[low] / (cur[low] - target[low])
            k = int(np.argmin(ratio))
            step, column = float(ratio[k]), int(idx[low[k]])
            w = w.copy()
            w[idx] = np.maximum(cur + step * (target - cur), 0.0)
            w[column] = 0.0
            free[column] = False
            action = "drop"
            r = D @ w
            g = 2.0 * (D.T @ r)
        else:                                     # best on this working set
            w = np.zeros(n)
            w[idx] = target
            r = D @ w
            g = 2.0 * (D.T @ r)
            price = g - g @ w
            # each price against its own terms, plus their rounding
            tol = (2e-12 * norms * np.linalg.norm(r)
                   + 8.0 * (m + n) * _EPS * norms * float(norms @ w))
            out = np.flatnonzero(~free)
            if out.size:
                k = int(out[np.argmin(price[out] / np.maximum(tol[out], 1e-300))])
                if price[k] < -tol[k]:
                    free[k] = True
                    action, column = "add", k
        if emit is not None:
            emit((action, column, step, int(free.sum()), int(rank), float(r @ r),
                  max(0.0, float(g @ w - g.min()))))
        if action == "stop":
            return w, it, True, n - int(free.sum())
    return w, max_iter, False, None


def _project(v: np.ndarray) -> np.ndarray:
    """The nearest point of the simplex, by sorting."""
    u = np.sort(v)[::-1]
    c = (np.cumsum(u) - 1.0) / np.arange(1, v.size + 1)
    return np.maximum(v - c[np.flatnonzero(u > c)[-1]], 0.0)


def _projected_gradient(D: np.ndarray, max_iter: int, emit: Optional[Callable]):
    """Accelerated projected gradient, stopped by the gap."""
    n = D.shape[1]
    top = float(np.linalg.norm(D, 2)) ** 2
    step = 1.0 / (2.0 * top) if top > 0.0 else 1.0
    w = y = np.full(n, 1.0 / n)
    t = 1.0
    for it in range(1, max_iter + 1):
        new = _project(y - step * 2.0 * (D.T @ (D @ y)))
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        momentum = (t - 1.0) / t_new
        y = new + momentum * (new - w)
        moved, w, t = float(np.linalg.norm(new - w)), new, t_new
        r = D @ w
        g = 2.0 * (D.T @ r)
        f, gap = float(r @ r), max(0.0, float(g @ w - g.min()))
        if emit is not None:
            emit((step, float(momentum), moved, int(np.count_nonzero(w)), f, gap))
        if gap <= 0.5 * CERTIFIED * f:
            return w, it, True, None
    return w, max_iter, False, None


_SOLVERS = {"active_set": (_active_set, lambda n: 50 * n),
            "projected_gradient": (_projected_gradient, lambda n: 2000)}


# --------------------------------------------------------------------------- #
# The front door
# --------------------------------------------------------------------------- #
def _check(B, A, method, max_iter, names):
    try:
        B, A = np.array(B, dtype=float), np.array(A, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MlsynthDataError(f"B and A must be numeric: {exc}") from exc
    if B.ndim != 2 or A.ndim != 1 or B.shape[0] != A.size or 0 in B.shape:
        raise MlsynthDataError(
            f"B must be a non-empty matrix with one row per entry of A; got shapes "
            f"{B.shape} and {A.shape}.")
    if not (np.isfinite(B).all() and np.isfinite(A).all()):
        raise MlsynthDataError("B and A must be finite.")
    if method != "auto" and method not in _SOLVERS:
        raise MlsynthConfigError(
            f"Unknown method {method!r}; expected 'auto' or one of {sorted(_SOLVERS)}.")
    if max_iter is not None and max_iter < 1:
        raise MlsynthConfigError(f"max_iter must be at least 1; got {max_iter}.")
    if names is not None and len(names) != B.shape[1]:
        raise MlsynthConfigError(
            f"names must hold one name per column: {B.shape[1]}, got {len(names)}.")
    return B, A


def _emitter(method, rows: Optional[List[dict]], verbose, names):
    """One callback per iteration, or ``None`` when nobody is listening."""
    if rows is None and not verbose:
        return None
    columns, start, count = TRAJECTORY[method], time.perf_counter(), [0]

    def emit(values):
        count[0] += 1
        row = dict(zip(columns, (count[0], time.perf_counter() - start) + values))
        if rows is not None:
            rows.append(row)
        if verbose:
            shown = dict(row)
            if names is not None and shown.get("column", -1) >= 0:
                shown["column"] = names[shown["column"]]
            logger.info("iter %4d  %s", count[0], "  ".join(
                f"{k} {v:.6g}" if isinstance(v, float) else f"{k} {v}"
                for k, v in shown.items() if k != "iteration"))
    return emit


def solve(B, A, *, method: str = "auto", max_iter: Optional[int] = None,
          names: Optional[Sequence[str]] = None, trajectory: bool = False,
          verbose: bool = False) -> Record:
    """Fit simplex weights and say what was found.

    ``trajectory`` keeps every iteration on the record; ``verbose`` logs each as
    it happens. Both are off by default and neither changes the answer.
    """
    B, A = _check(B, A, method, max_iter, names)
    handler = None
    level = logger.level
    if verbose:
        if not logger.hasHandlers():
            handler = logging.StreamHandler(sys.stderr)
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    try:
        record = _run(B, A, method, max_iter, names, trajectory, verbose)
        if verbose:
            logger.info("%s", record.summary(names))
        return record
    finally:
        logger.setLevel(level)
        if handler is not None:
            logger.removeHandler(handler)


def _run(B, A, method, max_iter, names, trajectory, verbose) -> Record:
    m, n = B.shape
    D = B - A[:, None]
    rows: Optional[List[dict]] = [] if trajectory else None
    t0 = time.perf_counter()
    if n == 1:
        method, reason, cap = "closed_form", "one column takes all the weight", None
        raw, iterations, finished, fewest = np.ones(1), 0, True, None
    else:
        reason = "asked for"
        if method == "auto":
            method, reason = "active_set", "exact, and dense at this size"
        run, default = _SOLVERS[method]
        cap = max_iter if max_iter is not None else default(n)
        raw, iterations, finished, fewest = run(
            D, cap, _emitter(method, rows, verbose, names))
    t1 = time.perf_counter()

    dust = raw <= DUST
    w = np.where(dust, 0.0, raw)
    clipped = float(np.abs(raw[dust]).max(initial=0.0))
    total = float(w.sum())
    w = w / total
    cert = certify(B, A, w)
    if cert.certified:
        status = "certified"
    elif not finished:
        status = "cap_reached"
    else:                                         # pragma: no cover - a finished run that fails its certificate; no input found that does
        status = "solved" if cert.gap <= SOLVED * cert.objective else "inaccurate"
    verdict, dimension, condition = _uniqueness(D, w, cert)
    prices = cert.gradient - cert.gradient @ w
    on = w > 0
    prices[on] = 0.0
    support = np.flatnonzero(on)
    for a in (w, prices, support):
        a.setflags(write=False)
    problem = Problem("least squares on the simplex", m, n,
                      int(np.linalg.matrix_rank(B)),
                      float(np.abs(B).max()), float(np.abs(B).min()))
    t2 = time.perf_counter()
    return Record(
        Identity(method, reason, {"max_iter": cap, "certified": CERTIFIED}),
        problem, Outcome(status, verdict, dimension),
        Result(w, support, cert.objective, cert.objective - cert.gap, cert.gap, prices),
        Quality(cert.gap / cert.objective if cert.objective > 0 else 0.0,
                cert.rounding, min(0.0, float(w.min())), abs(float(w.sum()) - 1.0),
                condition, float(prices[~on].min()) if (~on).any() else float("nan")),
        Repairs(clipped, abs(total - 1.0)),
        Work(iterations, fewest, t1 - t0, t2 - t1,
             None if rows is None else tuple(rows)))
