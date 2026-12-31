"""One entry point, one record and one log for a convex regression QP.

The problem is least squares over the simplex, the synthetic control program:

    minimise f(w) = ||A - B w||^2   subject to   w >= 0,  sum(w) = 1.

:func:`solve` checks the data, picks a solver, runs it, and passes the point it
returns to ``kernels.judge``, which never sees the solver. Both run compiled: the
active set is the library's ``fastqp``, the rest is ``kernels.py``. Every method fills
the same :class:`Record`; each has its own trajectory columns (:data:`TRAJECTORY`).
``SOURCES.md`` holds the page behind each step. A spike for issue #1065: no
estimator calls it.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from benchmarks.studies.qp_front_door import kernels
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.solvers import fastqp
from mlsynth.utils.solvers.active_set import TRACE_COLUMNS

logger = logging.getLogger(__name__)

#: From this many columns the active set starts from the support a short
#: projected gradient run names, once it has held for ``PATIENCE`` iterations.
SEEDED = 80
PATIENCE = 100
#: ``certified``: the gap is at most this share of the objective, plus rounding.
CERTIFIED = 1e-9
#: A weight at or below this is rounding left by the solve, and is set to zero.
#: The weights sum to one, so this is a share of the total.
DUST = 1e-13
#: ``solved``: the same test at a looser share.
SOLVED = 1e-4

#: What one row of each method's trajectory holds.
TRAJECTORY: Dict[str, Tuple[str, ...]] = {
    "active_set": TRACE_COLUMNS,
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
# The solvers: each takes the data and returns (w, iterations, finished, fewest)
# --------------------------------------------------------------------------- #
def _active_set(B, A, D, max_iter, rows, verbose):
    """The library's compiled active set, seeded when the pool is wide."""
    n = B.shape[1]
    seed = None
    if n >= SEEDED:
        seed = kernels.projected_gradient(D, 400, CERTIFIED, PATIENCE, kernels.OFF)[0]
    if B.shape[0] == 1:                           # the compiled loop starts at two rows,
        B, A = np.vstack([B, np.zeros(n)]), np.append(A, 0.0)      # and 0 = 0 adds nothing
    w, info = fastqp.solve(B, A, warm_start=seed, max_iter=max_iter, return_info=True,
                           verbose=verbose, trace=None if rows is None else rows.append)
    fewest = n - int(np.count_nonzero(w > DUST)) if info["converged"] and seed is None else None
    return w, info["pivots"], info["converged"], fewest


def _projected_gradient(B, A, D, max_iter, rows, verbose):
    log = kernels.LIVE if verbose else (kernels.OFF if rows is None else kernels.ROWS)
    with _speaking() if verbose else nullcontext():
        w, iterations, finished, table = kernels.projected_gradient(
            D, max_iter, CERTIFIED, 0, log)
    if rows is not None:
        for it in range(1, iterations + 1):
            v = table[it].tolist()
            rows.append(dict(zip(TRAJECTORY["projected_gradient"], (
                it, v[0] - table[0, 0], v[1], v[2], v[3], int(v[4]), v[5], v[6]))))
    return w, iterations, finished, None


_SOLVERS = {"active_set": (_active_set, lambda n: 50 * n),
            "projected_gradient": (_projected_gradient, lambda n: 2000)}


# --------------------------------------------------------------------------- #
# The front door
# --------------------------------------------------------------------------- #
def _check(B, A, method, max_iter, names):
    try:
        B, A = np.array(B, dtype=float, order="C"), np.array(A, dtype=float)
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


@contextmanager
def _speaking():
    """INFO lines show inside, on stderr when no handler is set up."""
    level, handler = logger.level, None
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.setLevel(level)
        if handler is not None:
            logger.removeHandler(handler)


def solve(B, A, *, method: str = "auto", max_iter: Optional[int] = None,
          names: Optional[Sequence[str]] = None, trajectory: bool = False,
          verbose: bool = False) -> Record:
    """Fit simplex weights and say what was found.

    ``trajectory`` keeps every iteration on the record; ``verbose`` logs each as
    it happens. Both are off by default and neither changes the answer.
    """
    B, A = _check(B, A, method, max_iter, names)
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
        raw, iterations, finished, fewest = run(B, A, D, cap, rows, verbose)
    t1 = time.perf_counter()

    dust = raw <= DUST
    w = np.where(dust, 0.0, raw)
    clipped = float(np.abs(raw[dust]).max(initial=0.0))
    total = float(w.sum())
    w = w / total
    (f, gap, rounding, certified, prices, verdict, flat, condition, rank, largest,
     smallest) = kernels.judge(B, D, w, CERTIFIED)
    if certified:
        status = "certified"
    elif not finished:
        status = "cap_reached"
    else:                                         # pragma: no cover - a finished run that fails its certificate; no input found that does
        status = "solved" if gap <= SOLVED * f else "inaccurate"
    support = np.flatnonzero(w > 0)
    smallest_price = float(np.delete(prices, support).min(initial=np.inf))
    for a in (w, prices, support):
        a.setflags(write=False)
    t2 = time.perf_counter()
    record = Record(
        Identity(method, reason, {"max_iter": cap, "certified": CERTIFIED}),
        Problem("least squares on the simplex", m, n, int(rank), largest, smallest),
        Outcome(status, ("unknown", "unique", "face")[verdict],
                int(flat) if verdict != kernels.UNKNOWN else None),
        Result(w, support, f, f - gap, gap, prices),
        Quality(gap / f if f > 0 else 0.0, rounding, min(0.0, float(w.min())),
                abs(float(w.sum()) - 1.0), condition, smallest_price),
        Repairs(clipped, abs(total - 1.0)),
        Work(iterations, fewest, t1 - t0, t2 - t1, None if rows is None else tuple(rows)))
    if verbose:
        with _speaking():
            logger.info("%s", record.summary(names))
    return record
