"""Exact simplex-constrained least squares via a primal active-set method.

Pure-NumPy, warm-startable, and PSD-safe: the free-set subproblem is a
rank-revealing QR least squares (LAPACK ``gelsy``), so a rank-deficient donor
Gram (``J > T0`` or collinear donors) is handled without an epsilon-I fudge.
Intended as a drop-in for the cvxpy ``simplex_qp`` that avoids the per-call
canonicalisation overhead in the hot conformal / market-selection loops.

``gelsy`` is called directly (see :func:`_gelsy_lstsq`) instead of through
``scipy.linalg.lstsq``. The free sets here are small enough that the wrapper's
fixed per-call cost exceeded the LAPACK work it wrapped.

A cold solve seeds itself. Starting from the uniform point, the active set has
to shed one donor per pivot until only the support is left, so its work scales
with the *pool* and not with the support it ends on: on factor panels the pivot
count runs 0.6 to 0.9 times ``J`` from ``J = 20`` to ``J = 320``, while the
support grows 7 to 43. A Gram-collapsed FISTA warm start
(:func:`mlsynth.utils.solvers.accelerate.fista_warm_start`) names that support
up front and the same pivot counts drop to 0 or 1. So for a pool of at least
``ACCEL_MIN_DONORS``, with no warm start from the caller, the seed is computed
here -- once, for every caller -- instead of at a call site. It is speed only:
the exact active set still determines the weights, and a seed it cannot use is
discarded. Pass ``accelerate=False`` to force the cold path.

The correctness contract -- cvxpy parity, a solver-independent KKT certificate,
and a fuzzed differential test -- is pinned in
``tests/test_simplex_active_set.py``; the LAPACK call's bit-identity to the
scipy path is pinned in ``tests/test_active_set_lapack.py``.
"""
from __future__ import annotations

import logging
import time
import warnings
from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy.linalg import get_lapack_funcs

from ...exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from .accelerate import ACCEL_MIN_DONORS, fista_warm_start

logger = logging.getLogger(__name__)

#: One row of :func:`solve_simplex_qp`'s log. ``event`` is ``start``, ``pivot``,
#: then ``stop`` or ``cap_reached``. ``added``, ``dropped`` and ``capped`` are the
#: donors that became free, went to zero and went to their caps since the row
#: before; ``moved`` is half the total change in the weights, the share of weight
#: that changed hands. ``objective`` and ``gap`` are in the caller's units; the
#: best objective is at least ``objective - gap``, up to rounding.
TRACE_COLUMNS: Tuple[str, ...] = (
    "event", "pivot", "seconds", "added", "dropped", "capped", "free", "at_cap",
    "moved", "objective", "gap")

# Workspace size and LAPACK handle per free-set shape. The active set solves a
# sequence of small systems whose shapes repeat across pivots, units and
# placebo draws, so the query is done once per shape and reused.
_GELSY_CACHE: Dict[Tuple[int, int], Tuple[object, int]] = {}

#: With a linear term, a direction of the free set's difference block whose
#: singular value is at most this times ``max(M.shape)`` times the largest
#: counts as null: LAPACK's own rank convention, below which a singular value
#: is rounding. A coarser rule discards directions that still move the
#: objective. Moving along a direction with singular value ``sigma`` changes
#: the fit at first order, by ``2 t sigma |u'r|``, long before its curvature
#: ``sigma^2`` is resolvable: a rule of ``sqrt(eps)``, chosen on curvature
#: alone, left near-copies of a market up to 7.2e-9 above the optimum, and one
#: of 1e-6 left 4 of 400 near-collinear designs above it.
_LINEAR_RANK_EPS: float = float(np.finfo(float).eps)


class SimplexQPNotOptimal(MlsynthEstimationError, ValueError):
    """The active set returned a point that fails the program's optimality conditions.

    An estimation failure, and a ``ValueError`` as well, which is what callers
    such as :mod:`mlsynth.utils.bilevel.penalized` catch and translate.
    """


class SimplexQPUncertifiedWarning(RuntimeWarning):
    """solve_simplex_qp returned weights its certificate does not accept.

    Raised only for a caller that did not ask for the diagnostics
    (``return_info=False``); one that did reads ``info["converged"]`` and
    ``info["kkt_error"]`` and decides (``agents_solvers.md``, rule 1).
    """


#: The certificate's threshold on :func:`simplex_kkt_error`. The returned
#: points of 1,200 solves (centred factor designs with 1 to 4 factors, 2 to 60
#: rows, 2 to 40 donors, scales 1e-8 to 1e8, and a level up to 1e8 on 30% of
#: them) scored at most 1.3e-16. A CLARABEL reference optimum moved 1e-6 along
#: a direction that keeps it on the simplex and changes the fit scored at
#: least 9.7e-10 on 277 of those designs. The threshold sits six decades above
#: the first and one below the second.
CERTIFY_TOL: float = 1e-10


def simplex_kkt_error(B: np.ndarray, A: np.ndarray, w: np.ndarray,
                      linear: Optional[np.ndarray] = None,
                      upper: Optional[np.ndarray] = None) -> float:
    """How far ``w`` is from the KKT conditions of ``min ||A - B w||^2 + linear'w``
    on the simplex, relative to the size of the terms the conditions are made of.

    The program is read in difference form, ``D = B - A 1'`` against a zero
    target, which on the simplex is the same objective (``A - B w = -D w``)
    with the target's level removed (``agents_solvers.md``, rule 5). With
    ``g = D'D w + linear / 2``, the conditions are stationarity on the support
    (``g_i`` equal to one multiplier ``nu`` wherever ``w_i > 0``) and dual
    feasibility off it (``g_i >= nu``). With caps ``upper``, a weight at its cap
    satisfies ``g_i <= nu`` instead, the multiplier of ``w_i <= u_i`` being
    ``nu - g_i >= 0``; when no weight lies strictly between its bounds, ``nu`` is
    the midpoint of the interval the pinned conditions leave. The error is the larger of
    ``||g_S - nu||`` and the most negative ``g_i - nu`` off the support,
    divided by ``||D||_F (||D||_F ||w|| + ||linear|| / 2)``, the size of
    ``g``'s terms (rule 2; the scaling of :func:`lsq.kkt_backward_error`, with
    the Frobenius norm bounding the largest singular value). It is unchanged by
    a rescaling of ``(B, A)``, of ``linear`` with it, and by a common level.
    """
    B = np.asarray(B, dtype=float)
    A = np.asarray(A, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    D = B - A[:, None]
    g = D.T @ (D @ w)
    size_lin = 0.0
    if linear is not None:
        linear = np.asarray(linear, dtype=float).ravel()
        g = g + 0.5 * linear
        size_lin = 0.5 * float(np.linalg.norm(linear))
    if upper is None:
        on = w > 1e-9
        if not on.any():                          # pragma: no cover - w sums to one
            on = w >= w.max()
        nu = float(g[on].mean())
        stat = float(np.linalg.norm(g[on] - nu))
        neg = 0.0 if on.all() else max(0.0, -float((g[~on] - nu).min()))
    else:
        u = np.broadcast_to(np.asarray(upper, dtype=float), w.shape)
        cap = w >= u - 1e-9
        zero = (w <= 1e-9) & ~cap
        on = ~cap & ~zero
        if on.any():
            nu = float(g[on].mean())
            stat = float(np.linalg.norm(g[on] - nu))
        else:
            lo_nu = float(g[cap].max()) if cap.any() else -np.inf
            hi_nu = float(g[zero].min()) if zero.any() else np.inf
            nu = (lo_nu + hi_nu) / 2.0 if np.isfinite(lo_nu) and np.isfinite(hi_nu) else (
                lo_nu if np.isfinite(lo_nu) else hi_nu)
            stat = 0.0
        neg = max(0.0, -float((g[zero] - nu).min())) if zero.any() else 0.0
        neg = max(neg, float((g[cap] - nu).max())) if cap.any() else neg
    fro = float(np.linalg.norm(D))
    size = fro * fro * float(np.linalg.norm(w)) + size_lin
    return max(stat, neg) / size if size > 0.0 else max(stat, neg)


def _unit_problem(B: np.ndarray, A: np.ndarray, linear: Optional[np.ndarray]):
    """The same program on unit-scale data with no target level.

    ``D = B - A 1'`` against a zero target is the objective on the simplex, and
    dividing ``D`` by a power of two near its root mean column energy puts it
    in the units the pivot loop's tests assume. The power of two makes the
    division exact, so a caller whose data differ by a power of two gets the
    same bits, and the linear term is divided by the square, as the objective
    is. Rules 3 and 5 of ``agents_solvers.md``: the loop's tolerances are then
    relative to the data without being rewritten.
    """
    D = B - A[:, None]
    energy = float(np.mean(np.einsum("ij,ij->j", D, D)))
    scale = 1.0
    if energy > 0.0 and np.isfinite(energy):
        # The nearest power of two, so data already at unit scale are left as
        # they are: the mantissa from frexp lies in [1/2, 1), and comparing it
        # with sqrt(1/2) rounds the exponent without a logarithm, so the choice
        # is the same for data that differ by a power of two.
        mantissa, exponent = np.frexp(np.sqrt(energy))
        scale = float(np.ldexp(1.0, int(exponent) - int(mantissa < np.sqrt(0.5))))
    lin = None if linear is None else linear / (scale * scale)
    return D / scale, np.zeros(D.shape[0]), lin


class _Trace:
    """Turns the pivot loop's state into rows, by comparing it with the last one.

    The loop calls it once at the top of each pass, where every pivot returns,
    so no branch reports for itself and none can be left out.
    """

    def __init__(self, B, A, linear, upper, sink, verbose):
        self.D = B - A[:, None]
        self.linear, self.upper = linear, upper
        self.sink, self.verbose = sink, verbose
        self.start = time.perf_counter()
        self.w = None
        self.state = np.zeros(B.shape[1], dtype=int)   # 0 at zero, 1 free, 2 at cap

    def _gap(self, g, w):
        """``g'w`` less the smallest ``g'y`` over the feasible set: a convex
        objective lies above its tangent (Boyd and Vandenberghe, Convex
        Optimization, 2004, (3.2), p. 69), so the best is no further below. The
        smallest is at one donor, or with caps fills them in order of ``g``.
        """
        if self.upper is None:
            low = float(g.min())
        else:
            order = np.argsort(g, kind="stable")
            u = self.upper[order]
            low = float(g[order] @ np.clip(1.0 - (np.cumsum(u) - u), 0.0, u))
        return max(0.0, float(g @ w) - low)

    def row(self, event, pivot, w, free, capped):
        state = np.where(capped, 2, np.where(free, 1, 0))
        new = state != self.state
        r = self.D @ w
        f, g = float(r @ r), 2.0 * (self.D.T @ r)
        if self.linear is not None:
            f, g = f + float(self.linear @ w), g + self.linear
        moved = 0.0 if self.w is None else 0.5 * float(np.abs(w - self.w).sum())
        named = [tuple(np.flatnonzero(new & (state == k)).tolist()) for k in (1, 0, 2)]
        row: Dict[str, Any] = dict(zip(TRACE_COLUMNS, (
            event, int(pivot), time.perf_counter() - self.start, *named,
            int((state == 1).sum()), int((state == 2).sum()), moved, f,
            self._gap(g, w))))
        self.w, self.state = w.copy(), state
        if self.sink is not None:
            self.sink(row)
        if self.verbose:
            _say(row)


def _say(row: Dict[str, Any]) -> None:
    """One row as a log line; the compiled loop (``fastqp``) writes the same."""
    logger.info(
        "%-11s pivot %4d  free %4d  capped %3d  objective %.10g  gap %.3e  "
        "moved %.4f  added %s  dropped %s  capped %s  %.4fs",
        row["event"], row["pivot"], row["free"], row["at_cap"], row["objective"],
        row["gap"], row["moved"], _short(row["added"]), _short(row["dropped"]),
        _short(row["capped"]), row["seconds"])


def _short(names: Tuple[int, ...]) -> str:
    """The donors on a log line, or how many when there are more than eight."""
    return "[%s]" % ",".join(map(str, names)) if len(names) <= 8 else f"[{len(names)} donors]"


@contextmanager
def _speaking():
    """INFO lines show inside, on stderr when the caller has set up no handler
    (CLAUDE.md invariant 10), and the logger is left as it was."""
    level, handler = logger.level, None
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    if not logger.isEnabledFor(logging.INFO):
        logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.setLevel(level)
        if handler is not None:
            logger.removeHandler(handler)


def _check_logging(verbose, trace) -> None:
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be a bool; got {verbose!r}.")
    if trace is not None and not callable(trace):
        raise MlsynthConfigError(f"trace must be callable; got {trace!r}.")


def _gelsy_lstsq(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``lstsq(M, b, lapack_driver="gelsy")[0]``, without the wrapper overhead.

    Bit-identical to :func:`scipy.linalg.lstsq` under the same driver -- it is
    the same LAPACK routine on the same bytes. What is skipped is per-call
    Python work that dominates at these sizes: ``asarray_chkfinite`` over both
    arguments, the generic argument validation, and a fresh workspace query
    every call. On the Prop 99 free sets that is 1.7x at the first pivot and
    4.3x by the time the support has formed, since the wrapper's cost is fixed
    while LAPACK's shrinks with the system.

    ``b`` is copied into a ``max(m, n)``-tall buffer because gelsy returns the
    solution in that argument's storage and needs room for the longer of the
    two; ``M`` is passed with ``overwrite_a=0`` so the caller's array survives.
    """
    m, n = M.shape
    key = (m, n)
    entry = _GELSY_CACHE.get(key)
    if entry is None:
        gelsy, = get_lapack_funcs(("gelsy",), (M, b))
        minmn = min(m, n)
        # LAPACK's documented floor for nrhs = 1, times four so the blocked
        # path has room; the array is tiny at synthetic-control sizes.
        lwork = max(minmn + 3 * n + 1, 2 * minmn + 1) * 4
        entry = (gelsy, lwork)
        _GELSY_CACHE[key] = entry
    gelsy, lwork = entry
    rhs = np.zeros((max(m, n), 1))
    rhs[:m, 0] = b
    x = gelsy(M, rhs, np.zeros(n, dtype=np.int32), 1e-12, lwork,
              overwrite_a=0, overwrite_b=1)[1]
    return x[:n, 0]


def _linear_split(M: np.ndarray, q: np.ndarray):
    """A free block's numerical range, and a linear term's two parts on it.

    One thin SVD of the difference block ``M`` and one rank rule: a direction
    whose singular value is at most ``_LINEAR_RANK_EPS * max(M.shape)`` of the
    largest is null. Returns the kept factors ``(U, s, Vt)``, the shift ``u`` with
    ``M'u = q`` on the kept directions, and the term's null part ``qn``, its
    projection off the kept right singular vectors.

    ``qn`` is that projection and not the residual ``q - M'u``. The two agree in
    exact arithmetic, but the residual carries rounding of size
    ``eps |M| |u|``, and ``|u|`` grows as one over the smallest kept singular
    value; read as a direction, that noise cycled the loop (#782). With the
    projection, keeping every direction above rounding is safe, and a coarser
    rule only loses accuracy (see ``_LINEAR_RANK_EPS``).
    """
    U, sv, Vt = np.linalg.svd(M, full_matrices=False)
    cut = _LINEAR_RANK_EPS * max(M.shape) * sv[0]
    rank = int(np.count_nonzero(sv > cut)) if sv[0] > 0 else 0
    U, sv, Vt = U[:, :rank], sv[:rank], Vt[:rank]
    qr = Vt @ q
    return U, sv, Vt, U @ (qr / sv), q - Vt.T @ qr


def _solve_on_range(U: np.ndarray, sv: np.ndarray, Vt: np.ndarray,
                    b: np.ndarray) -> np.ndarray:
    """``argmin ||M v - b||`` over the kept directions of :func:`_linear_split`.

    The same factors and so the same rank as the shift: a second rule here
    keeps directions the shift dropped, or drops ones it kept, and the two then
    describe different subproblems.
    """
    return Vt.T @ ((U.T @ b) / sv)


def _assert_optimal_with_linear(B, A, w, linear, tol, upper=None):
    """Check the returned point against the conditions, when a linear term is set.

    The pivot loop tests primal feasibility of the free set and dual
    feasibility of the pinned variables. It never tests stationarity on the
    free variables, because it takes the free-set subproblem to have solved
    them exactly. With a linear term that rests on the subproblem's null
    direction being handled right: the term's part along a null direction of
    the free block is not reachable by the residual shift, and the loop must
    follow it as a ray to a bound.

    Twice that has failed and this guard is what turned the failure into a
    raise. A free set wider than the design has rows made the subproblem
    unbounded before the ray branch existed (#625). A free set holding two
    markets that agree to 1e-12 made it nearly so, and the ray was then read
    from rounding noise and pointed the wrong way, so the loop cycled to its
    pivot limit on a 12-by-3 panel (#782). The null part is now a projection on
    the singular vectors of the free block, under one rank rule, and on 400
    near-collinear designs the guard no longer fires; it stays, so that a point
    the loop wrongly accepts raises and is never returned.
    """
    g = 2.0 * (B.T @ (B @ w - A)) + linear
    cap = np.zeros(w.shape, dtype=bool) if upper is None else w >= upper - tol
    on = (w > tol) & ~cap
    if not on.any():                          # pragma: no cover - every weight at a bound:
        return                                # the certificate on the caller's data decides
    nu = float(g[on].mean())
    # Scale by the curvature, not by the gradient. A fit that is close to exact
    # has a gradient near zero, and dividing by it turns rounding noise into an
    # apparent violation: on a 4-by-12 design whose treated unit lies in the
    # donor span the gradient is around 1e-17 and the reading came out at
    # 1.5e-04 for a point attaining the optimum. The sum-to-one constraint
    # annihilates the donors' common level, so that direction comes out of the
    # scale too, leaving a quantity the program is invariant with.
    core = B - B.mean(axis=1, keepdims=True)
    scale = 2.0 * float(np.einsum("ij,ij->j", core, core).max(initial=0.0))
    scale = max(scale, 1e-300)
    stat = float(np.abs(g[on] - nu).max()) / scale
    low = ~on & ~cap
    dual = 0.0 if not low.any() else -min(0.0, float((g[low] - nu).min()) / scale)
    if cap.any():
        dual = max(dual, max(0.0, float((g[cap] - nu).max()) / scale))
    if max(stat, dual) > 1e-6:
        raise SimplexQPNotOptimal(
            f"linear term: the active set did not reach the minimiser on this "
            f"design (stationarity {stat:.2e}, dual feasibility {dual:.2e}). "
            f"The program has a minimum on the simplex for any design and "
            f"term, so this is a failure of the solver and not of the data; "
            f"the point is withheld instead of returned as weights."
        )


def solve_simplex_qp(
    B: np.ndarray,
    A: np.ndarray,
    *,
    warm_start: Optional[np.ndarray] = None,
    linear: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: Optional[int] = None,
    return_info: bool = False,
    accelerate: bool = True,
    upper=None,
    verbose: bool = False,
    trace: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """Minimise ``||A - B w||^2`` over ``w >= 0, sum(w) == 1``, and ``w <= upper``.

    Parameters
    ----------
    B : np.ndarray, shape (m, J)
        Donor / design matrix (e.g. pre-period donor outcomes).
    A : np.ndarray, shape (m,)
        Target vector (e.g. the treated unit's pre-period outcomes).
    linear : np.ndarray, shape (J,), optional
        Coefficients of a linear term, minimising ``||A - B w||^2 + linear' w``.
        On the non-negative orthant an L1 penalty is linear, so this is the
        weighted non-negative lasso; Abadie and L'Hour's penalised SCM is the
        case where ``linear`` prices each donor by its distance from the treated
        unit. ``None`` leaves the plain least-squares program untouched, bit for
        bit.

        It is carried here and not folded into ``A`` because folding needs
        ``linear`` to lie in ``range(B')``. Zou and Hastie (2005, Lemma 1)
        identify that as a rank condition -- their augmented design has full
        column rank and that is what makes their transformation exact -- and a
        wide donor block does not meet it: on Proposition 99, 19 by 38 with rank
        19, 40 percent of the centred penalty lies outside the row space. On
        each free set the term splits along one thin SVD of the free block:
        its part in the range of the block folds into the residual, and its
        part along directions the block cannot resolve (singular values at the
        level of rounding) is a ray the loop follows to a bound. The
        inner solve keeps its residual form and never forms normal equations.
    warm_start : np.ndarray, shape (J,), optional
        A feasible initial weight vector (e.g. the solution of a neighbouring
        problem in a conformal / market-selection sweep) used to seed the
        active set. Must lie on the simplex; ignored if infeasible.
    tol : float
        KKT / feasibility tolerance.
    max_iter : int, optional
        Cap on active-set pivots; defaults to a small multiple of ``J``.
    return_info : bool
        If ``True`` also return a diagnostics dict: ``pivots``, ``converged``,
        ``certified`` and ``kkt_error``.
    accelerate : bool
        Whether a cold solve on a pool of at least ``ACCEL_MIN_DONORS`` may seed
        itself with a FISTA warm start (default ``True``). Set ``False`` for the
        cold path -- it changes the work, not the weights.
    upper : float or np.ndarray, shape (J,), optional
        Caps on the weights, the capped simplex ``{0 <= w <= u, sum(w) = 1}``;
        a scalar caps every donor. ``None`` leaves the program untouched, bit for
        bit, and so do caps of one or more, which cannot bind on the simplex.
        The caps must be finite, nonnegative and sum to at least one, or the set
        is empty. The loop is the bounded-variable active set (Nocedal and
        Wright, Numerical Optimization, 2nd ed., Sect. 16.5, for bound
        constraints in an active-set method): a weight is pinned at zero, pinned
        at its cap, or free; the free set solves the same least squares toward
        the target less the capped donors' part, with total one less their caps;
        a weight at its cap is released when its reduced gradient is above the
        free set's multiplier; and a step stops at whichever bound it meets
        first. At a vertex, where no weight is free, the multiplier is only
        bounded, by the interval the pinned weights' conditions leave; the
        vertex is optimal when that interval is nonempty, and is otherwise left
        by releasing the capped weight and the weight at zero that violate it
        most. It is the hull of the shared-slope design problem at a fixed
        total (``benchmarks/studies/tbr_bnb``, #965): ``min ||y - X w||^2`` over
        ``0 <= w <= hi, sum(w) = s`` is this program in ``v = w / s`` with
        ``B = s X`` and ``upper = hi / s``.
    verbose : bool
        Log each pivot as it happens, at INFO on this module's logger, to stderr
        when no handler is set up. Off, nothing is written.
    trace : callable, optional
        Called with each row as a dict (:data:`TRACE_COLUMNS`), for instance a
        list's ``append``: one at the start, one per pivot, one for the returned
        point. Neither this nor ``verbose`` changes the weights.

    Returns
    -------
    np.ndarray, shape (J,)
        The optimal weights, or ``(w, info)`` when ``return_info=True``.
    """
    B = np.asarray(B, dtype=float)
    A = np.asarray(A, dtype=float).ravel()
    if B.ndim != 2:
        raise ValueError("B must be a 2-D (m, J) matrix.")
    m, J = B.shape
    if A.shape[0] != m:
        raise ValueError(f"len(A)={A.shape[0]} must equal B's row count {m}.")
    if J == 0:
        raise ValueError("B has no columns: at least one donor is required.")
    if linear is not None:
        # Validated here, with B and A, and not beside the pricing shift it
        # feeds: a single donor is forced to weight 1 whatever the linear term
        # says, so a check further down would let a malformed one through on
        # exactly the input where it changes no number.
        linear = np.asarray(linear, dtype=float).ravel()
        if linear.shape != (J,):
            raise ValueError(
                f"linear must have one coefficient per donor: expected ({J},), "
                f"got {linear.shape}."
            )
        if not np.all(np.isfinite(linear)):
            raise ValueError("linear must be finite.")
    if upper is not None:
        u_cap = np.asarray(upper, dtype=float)
        u_cap = np.full(J, float(u_cap)) if u_cap.ndim == 0 else u_cap.ravel()
        if u_cap.shape != (J,):
            raise ValueError(
                f"upper must hold one cap per donor: expected ({J},), got {u_cap.shape}.")
        if not np.all(np.isfinite(u_cap)):
            raise ValueError("upper must be finite.")
        if np.any(u_cap < 0):
            raise ValueError("upper must be nonnegative.")
        if u_cap.sum() < 1.0:
            raise ValueError(
                f"upper must sum to at least one for the capped simplex to hold a "
                f"point; it sums to {u_cap.sum():.6g}.")
        # A cap of one or more cannot bind on the simplex, so all-loose caps are
        # the uncapped program and take its path, bit for bit.
        upper = None if np.all(u_cap >= 1.0) else u_cap

    _check_logging(verbose, trace)
    if not verbose:
        log = None if trace is None else _Trace(B, A, linear, upper, trace, False)
        return _solve(B, A, warm_start, linear, tol, max_iter, return_info,
                      accelerate, upper, log)
    with _speaking():
        return _solve(B, A, warm_start, linear, tol, max_iter, return_info,
                      accelerate, upper, _Trace(B, A, linear, upper, trace, True))


def _solve(B, A, warm_start, linear, tol, max_iter, return_info, accelerate,
           upper, log):
    """:func:`solve_simplex_qp` on checked arguments; ``log`` is a
    :class:`_Trace` or ``None``."""
    J = B.shape[1]
    # The caller's data, for the certificate; the loop works on the same program
    # in unit scale and difference form.
    B_in, A_in, linear_in = B, A, linear
    B, A, linear = _unit_problem(B, A, linear)

    def _finish(w, pivots, converged):
        w = np.maximum(np.asarray(w, dtype=float), 0.0)
        total = w.sum()
        if total > 0:
            w = w / total
        if upper is not None:
            w = np.minimum(w, upper)              # the normalisation's rounding
        if linear is not None:
            _assert_optimal_with_linear(B, A, w, linear, tol, upper)
        # ``converged`` means certified on the caller's data (rule 2): the
        # loop's own last test checked the point it believed it was at.
        if log is not None:
            at_cap = np.zeros(J, dtype=bool) if upper is None else (w >= upper - tol) & (w > 0.0)
            log.row("stop" if converged else "cap_reached", pivots, w, w > 0.0, at_cap)
        kkt = simplex_kkt_error(B_in, A_in, w, linear_in, upper)
        certified = kkt <= CERTIFY_TOL
        converged = bool(converged) and certified
        if return_info:
            return w, {"pivots": int(pivots), "converged": converged,
                       "certified": certified, "kkt_error": kkt}
        if not converged:
            warnings.warn(SimplexQPUncertifiedWarning(
                f"solve_simplex_qp: the returned weights are not certified "
                f"(KKT error {kkt:.2e} against {CERTIFY_TOL:.0e}, after {pivots} "
                f"pivots); pass return_info=True to read the outcome."),
                stacklevel=2)
        return w

    if J == 1:
        if log is not None:
            log.row("start", 0, np.ones(1), np.ones(1, dtype=bool), np.zeros(1, dtype=bool))
        return _finish(np.array([1.0]), 0, True)

    if max_iter is None:
        max_iter = 50 * J
    # The release test's terms (see the full-step block): moduli of the data,
    # a relative threshold never looser than the certificate, and the rounding
    # bound gamma_{J+1} with u = eps / 2.
    absB = np.abs(B)
    absA = np.abs(A)
    lin_abs = 0.0 if linear is None else 0.5 * np.abs(linear)
    rel = min(tol, 0.1 * CERTIFY_TOL)
    noise = (J + 1) * 0.5 * float(np.finfo(float).eps)
    fro2 = float(np.sum(B * B))
    lin_half = 0.0 if linear is None else 0.5 * float(np.linalg.norm(linear))

    # Feasible start: a valid warm start (on the simplex) seeds the active set;
    # otherwise the uniform point. A wide pool with nothing from the caller
    # seeds itself, since the uniform point costs a pivot per donor.
    if warm_start is None and accelerate and J >= ACCEL_MIN_DONORS:
        warm_start = fista_warm_start(B, A)
    w = None
    if warm_start is not None:
        ws = np.asarray(warm_start, dtype=float).ravel()
        if (ws.shape == (J,) and np.all(np.isfinite(ws))
                and ws.min() >= -tol and abs(ws.sum() - 1.0) <= 1e-6
                and (upper is None or np.all(ws <= upper + tol))):
            w = np.clip(ws, 0.0, None)
            w = w / w.sum()
            if upper is not None:
                w = np.minimum(w, upper)
    if w is None:
        # The uniform point, or with caps the point proportional to them, which
        # lies in the capped simplex whenever the caps sum to at least one.
        w = np.full(J, 1.0 / J) if upper is None else upper / upper.sum()
    active = w <= tol                             # variables pinned at the 0 bound
    # variables pinned at their caps; none without caps
    capped = np.zeros(J, dtype=bool) if upper is None else (w >= upper - tol) & ~active
    if upper is not None:
        w[capped] = upper[capped]

    pivots = 0
    converged = False
    f_stop, w_stop = np.inf, None                 # the point of the last checked release
    for _ in range(max_iter):
        if log is not None:
            log.row("pivot" if pivots else "start", pivots, w, ~active & ~capped, capped)
        free = np.where(~active & ~capped)[0]
        if free.size == 0 and capped.any():
            # A vertex of the capped simplex: every weight at zero or at its cap,
            # the caps of the capped ones summing to one. No free weight fixes
            # the sum-to-one multiplier nu; the KKT conditions only bound it,
            # max g over the capped weights <= nu <= min g over the weights at
            # zero that can rise (a cap of zero fixes a weight, which then
            # carries no sign condition). The vertex is optimal iff that
            # interval is nonempty, under the release test's rounding terms;
            # otherwise moving mass from the capped weight with the largest
            # gradient to the rising one with the smallest lowers the objective
            # at rate g_i - g_j, the steepest of these pair moves (each has
            # the same length), so both are released and the free-set solve on
            # the pair takes the step. Unpinning one capped weight instead fixed
            # nu at that weight's own gradient, released another against it,
            # stepped zero and cycled to the pivot cap. Derived here from the
            # KKT conditions (Nocedal and Wright, Numerical Optimization, 2nd
            # ed., Thm 12.1) of the capped simplex, inside the active-set
            # method of their Sect. 16.5.
            rv = B @ w - A
            gv = B.T @ rv if linear is None else B.T @ rv + 0.5 * linear
            sv = rel * (absB.T @ np.abs(rv) + lin_abs) + noise * (absB.T @ (absB @ w + absA))
            floor_v = noise * (fro2 * float(np.linalg.norm(w)) + lin_half)
            ci = np.where(capped)[0]
            ri = np.where(active & (upper > tol))[0]
            if ri.size:
                i = int(ci[int(np.argmax(gv[ci]))])
                j = int(ri[int(np.argmin(gv[ri]))])
                if gv[i] - gv[j] > sv[i] + sv[j] + floor_v:
                    capped[i] = False
                    active[j] = False
                    pivots += 1
                    continue
            converged = True
            break
        if free.size == 0:  # pragma: no cover - with no weight capped, all at zero would sum below J tol, under one for tol < 1/J
            active[int(np.argmax(w))] = False     # never pin every variable
            free = np.where(~active & ~capped)[0]
        BF = B[:, free]
        nF = free.size
        # With caps the free set carries what the capped donors leave: a total of
        # one less their caps, toward the target less their part of the fit.
        if capped.any():
            t_free = 1.0 - float(upper[capped].sum())
            A_free = A - B[:, capped] @ upper[capped]
        else:
            t_free, A_free = 1.0, A
        # Equality-constrained LSQ on the free set: min ||BF wF - A||^2 s.t.
        # 1' wF = 1, solved on the null space of 1' so we factor BF *directly*
        # instead of the normal equations BF'BF (which would square the
        # condition number). lstsq tolerates a rank-deficient BF (|free| > T0,
        # collinear donors), so no epsilon-I is needed.
        if nF == 1:
            wF = np.array([t_free])
        else:
            # Null space of 1' via the difference basis Z[:, j] = e_j - e_{nF-1}.
            # Then BF @ Z = BF[:, :-1] - BF[:, -1:] and the uniform particular
            # solution gives BF @ wF0 = mean(BF) -- both without forming Z or a
            # matmul. Rank-revealing QR (LAPACK gelsy) is ~3x faster than SVD
            # lstsq and robust to a rank-deficient system (collinear free donors).
            M = BF[:, :nF - 1] - BF[:, nF - 1:nF]
            rhs = A - BF.mean(axis=1) if not capped.any() else A_free - t_free * BF.mean(axis=1)
            if linear is not None:
                # In v the objective gains (Z' l_F)' v, so stationarity reads
                # M'M v = M' rhs - Z' l_F / 2. Shifting the residual by any u
                # with M'u = Z' l_F / 2 reproduces that exactly, which keeps the
                # solve a least squares on M and never forms M'M. Z is the
                # difference basis, so Z' l_F is l_F[:-1] - l_F[-1].
                lF = linear[free]
                q = 0.5 * (lF[:nF - 1] - lF[nF - 1])
                # R^(nF-1) splits as range(M') + null(M): the shift u folds the
                # first part into the residual, and qn is the second, both
                # under one rank rule (see _linear_split).
                Uk, sk, Vk, u, qn = _linear_split(M, q)
                # A nonzero null part means the subproblem is unbounded. Moving
                # v along -qn leaves M v fixed, so the quadratic does not
                # change, while the linear term falls by 2||qn||^2 per unit
                # step. The minimum is therefore not interior to this free set
                # and the loop must reach a bound instead of solving for one.
                # Relative to the term itself, with no floor (rule 3): on the
                # unit-scale problem ``q`` is small, and ``max(1, |q|)`` there
                # made the test absolute and hid the ray (#829, #960).
                if np.linalg.norm(qn) > tol * float(np.linalg.norm(q)):
                    # Z maps the ray into weight space, where it sums to zero
                    # and so stays on the hyperplane. The simplex is compact,
                    # so some coordinate blocks: step to the first one and pin
                    # it, which is the same move the loop makes for an
                    # infeasible full step.
                    d = np.empty(nF)
                    d[:nF - 1] = -qn
                    d[nF - 1] = float(qn.sum())
                    # A ray has a direction and no length; measured in weight
                    # units, the ratio test below compares it with ``tol``.
                    d = d / float(np.abs(d).max())
                    cur = w[free]
                    blocking = d < -tol
                    up = (d > tol) if upper is not None else np.zeros(nF, dtype=bool)
                    if blocking.any() or up.any():
                        ratios = np.where(
                            blocking, cur / np.maximum(-d, tol), np.inf)
                        if up.any():
                            ratios = np.minimum(ratios, np.where(
                                up, (upper[free] - cur) / np.maximum(d, tol), np.inf))
                        cur = cur + float(ratios.min()) * d
                        w = np.zeros(J)
                        w[free] = np.maximum(cur, 0.0)
                        if upper is not None:
                            w[capped] = upper[capped]
                            top = free[cur >= upper[free] - tol]
                            w[top] = upper[top]
                            capped[top] = True
                        hit = free[cur <= tol]
                        if hit.size == 0 and (upper is None or not np.any(cur >= upper[free] - tol)):
                            hit = free[[int(np.argmin(cur))]]  # pragma: no cover - numerical
                        active[hit] = True
                        pivots += 1
                        continue
                v = _solve_on_range(Uk, sk, Vk, rhs - u)
            else:
                v = _gelsy_lstsq(M, rhs)
            wF = np.empty(nF)
            wF[:nF - 1] = t_free / nF + v
            wF[nF - 1] = t_free / nF - v.sum()

        if wF.min() >= -tol and (upper is None or np.all(wF <= upper[free] + tol)):
            # Full step to the free-set optimum.
            w = np.zeros(J)
            w[free] = np.maximum(wF, 0.0)
            if upper is not None:
                w[free] = np.minimum(w[free], upper[free])
                w[capped] = upper[capped]
            # A free weight that solved past a bound, within tol, is pinned there
            # and the free set solved again. Clamping it alone left the other
            # weights at the values its presence gave them: on a SparseSC inner
            # solve (#934) a donor solved to -7.67e-10, and the clamped point
            # failed the certificate at 2.92e-10 where the re-solved one scored
            # 2.7e-17 (rules 2 and 8). The clamped point, rescaled onto the
            # simplex, is the feasible point the next solve steps from.
            low = wF < 0.0
            high = (wF > upper[free]) if upper is not None else np.zeros(nF, dtype=bool)
            if low.any() or high.any():
                active[free[low]] = True
                if upper is not None:
                    capped[free[high]] = True
                    room = 1.0 - float(w[capped].sum())
                    rest = ~active & ~capped
                    if rest.any() and w[rest].sum() > 0.0:
                        w[rest] *= room / float(w[rest].sum())
                else:
                    w = w / float(w.sum())
                pivots += 1
                continue
            # The gradient in residual form, B'(B w - A) plus half the price,
            # not G w - c: the Gram adds an error of eps |B|'|B| |w| that, on a
            # design whose rows differ in scale by 1e6, is the size of the
            # small rows' whole contribution (rule 6; #960).
            r = B @ w - A
            g = B.T @ r if linear is None else B.T @ r + 0.5 * linear
            nu = float(g[free].mean())            # sum-to-one multiplier (g_i == nu on free)
            # A variable pinned at its cap is optimal iff g_i <= nu, so its
            # reduced gradient is nu - g_i; the two pinned sets are tested as one.
            pinned = active | capped
            if pinned.any():
                # Dual feasibility: a pinned variable is optimal iff its reduced
                # gradient g_i >= nu. Release the most-violating one if any.
                ai = np.where(pinned)[0]
                reduced = np.where(capped[ai], nu - g[ai], g[ai] - nu)
                # Each reduced gradient against the size of its own terms
                # (rule 3): g_i is B_i'r plus half the price, so its size is
                # |B_i|'|r| + |l_i| / 2, and its rounding is bounded by
                # gamma_{J+1} |B_i|'(|B| w + |A|) (Higham, Accuracy and Stability
                # of Numerical Algorithms, 2nd ed., Lemma 3.1: a dot product of
                # n terms errs by at most n u times the sum of their moduli). A
                # threshold on the data's norm let the rows of a small-unit
                # covariate go unfit next to an 8.7e3 row, and 64 eps in place
                # of the bound hid a release of 2.5e-15 under a threshold of
                # 2.6e-15 (#960); one at tol on the whole gradient left
                # near-copies priced 1e-11 apart on the dearer copy.
                #
                # Below the rounding of the free-set solve itself no release
                # can act: that solve is backward stable on the whole of D, so
                # it resolves a reduced gradient only to about gamma_{J+1}
                # times the certificate's size, ||D||_F^2 ||w|| + ||l|| / 2.
                # Without that floor a SYNDES contrast whose columns ran from 1
                # down to 1e-25 released a donor at a reduced gradient of 1e-16
                # against a threshold of 1e-27, the solve pinned it again at
                # once, and the loop cycled to its pivot cap.
                size = rel * (absB.T @ np.abs(r) + lin_abs) + noise * (absB.T @ (absB @ w + absA))
                floor = noise * (fro2 * float(np.linalg.norm(w)) + lin_half)
                thr = size[ai] + float(size[free].mean()) + floor
                k = int(np.argmin(reduced / thr))
                if reduced[k] < -thr[k]:
                    active[ai[k]] = False
                    capped[ai[k]] = False
                    pivots += 1
                    continue
            # Inside the rounding bound the sign of a reduced gradient is
            # unknown, and the bound is a worst case: on the Walmart covariate
            # rows (#960) stopping there left 17 of 429 solves above the
            # Gram-form loop's objective, beyond rounding, by up to 6.4 times.
            # So a negative one is still released, and the release is judged
            # by the objective, which the residual form computes to its own
            # rounding: a release is kept only if the next stop point is lower
            # by more than that rounding, and otherwise the loop returns the
            # point it released from. Keeping a release that bought nothing
            # would move the answer along a face of minimisers by rounding
            # noise, which changes with the units, and the answer with it.
            # Every kept release lowers the objective, so no stop point
            # repeats and the extra pivots are finite.
            k = int(np.argmin(reduced)) if pinned.any() else -1
            if w_stop is not None or (k >= 0 and reduced[k] < 0.0):
                f = float(r @ r)
                f_err = float(r @ r) + 2.0 * float(np.abs(r) @ (absB @ w + absA))
                if linear is not None:
                    f += float(linear @ w)
                    f_err += float(np.abs(linear) @ w)
                if w_stop is not None and not f < f_stop - noise * f_err:
                    w = w_stop                    # the last release bought nothing
                elif k >= 0 and reduced[k] < 0.0:
                    f_stop, w_stop = f, w.copy()
                    active[ai[k]] = False
                    capped[ai[k]] = False
                    pivots += 1
                    continue
            converged = True
            break

        # Blocking constraint: line-search toward wF until a free variable hits 0.
        cur = w[free]
        direction = wF - cur
        blocking = direction < -tol
        ratios = np.where(blocking, cur / np.maximum(-direction, tol), np.inf)
        if upper is not None:
            # a step stops at whichever bound it meets first: zero or the cap
            uF = upper[free]
            rising = direction > tol
            ratios_up = np.where(rising, (uF - cur) / np.maximum(direction, tol), np.inf)
            step = min(1.0, float(ratios.min()), float(ratios_up.min()))
        else:
            step = min(1.0, float(ratios.min()))
        cur = cur + step * direction
        w = np.zeros(J)
        w[free] = np.maximum(cur, 0.0)
        hit = free[cur <= tol]
        if upper is not None:
            w[capped] = upper[capped]
            top = free[cur >= uF - tol]
            w[top] = upper[top]
            capped[top] = True
            if hit.size == 0 and top.size == 0:   # pragma: no cover - numerical safety: a step that
                j = int(np.argmin(np.minimum(ratios, ratios_up)))  # moves no coordinate onto a bound
                if ratios_up[j] < ratios[j]:
                    capped[free[j]] = True
                    w[free[j]] = upper[free[j]]
                else:
                    hit = free[[j]]
        elif hit.size == 0:                       # numerical safety
            hit = free[[int(np.argmin(cur))]]
        active[hit] = True
        pivots += 1

    if log is not None and not converged:         # the last pivot had no pass after it
        log.row("pivot", pivots, w, ~active & ~capped, capped)
    return _finish(w, pivots, converged)


# When these constants were set, the pivot loop released a pinned donor when its
# reduced gradient fell below ``tol * (1 + max|g|)``. On a face the fit is exact,
# so ``max|g|`` vanished and that threshold floored at ``tol`` in absolute terms,
# while a ridge set relative to the design's energy carries a signal that scales
# with the design. Below the threshold the selection did not happen and the
# answer came from pivot order, which is what the rule exists to remove.
# Normalising the design first puts the two in the same units, and the ratio of
# these constants then decided whether the selection resolved. Since #960 the
# release test is relative to each donor's own terms with no floor, and the
# selection resolves at any ridge above rounding, so the ratio is now a margin.
# The signal the ridge creates is ``lam`` times the distance to the face's
# shortest point, and that distance runs to 1e-2, so the ratio had to cover it:
# 1e4 held on a 5-, a 38- and a 31-dimensional face under both seeding rules,
# where 1e2 left the widest one 2.8e-3 off. The ratio is bought from ``tol`` and not from the ridge, because the ridge has a
# ceiling of its own -- above roughly 1e-7 it starts to move a problem that
# already had one minimiser, which is the penalty it must not become.
_LEAST_NORM_RIDGE: float = 1e-8
_LEAST_NORM_TOL: float = 1e-12


def solve_simplex_qp_least_norm(
    B: np.ndarray,
    A: np.ndarray,
    *,
    ridge: float = _LEAST_NORM_RIDGE,
    tol: float = _LEAST_NORM_TOL,
    warm_start: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``solve_simplex_qp``, with the tie broken by the smallest ``||w||``.

    ``min ||A - B w||^2`` over the simplex has a unique minimiser only when the
    design restricted to the solution's weakly-active set, with the sum-to-one
    row appended, has full column rank (:func:`minnorm.simplex_optimum_is_unique`
    decides it). When it does not, the minimisers are a face and which point of
    that face a solver returns is a property of its pivot order, not of the
    panel -- relabelling the donors moves the answer.

    A vanishing ridge selects the least-norm point of that face, and Zou &
    Hastie (2005, Lemma 1) turn it into a design augmentation, so the same
    active set solves it: stacking ``sqrt(lambda) I`` under ``B`` and zeros
    under ``A`` adds exactly ``lambda ||w||^2`` to the objective.

    The ridge has to clear the pivot loop's own release threshold. A pinned
    donor is released when its reduced gradient falls below ``tol * (1 +
    max|g|)``; on a face the fit is exact, ``max|g|`` vanishes, and the
    threshold floors at ``tol`` in absolute terms. A ridge set relative to the
    design's energy carries a signal that scales with the design, so under the
    threshold the selection does not happen and the answer comes from pivot
    order, which is the dependence the rule exists to remove. Dividing
    ``(B, A)`` by the root mean column energy leaves the argmin untouched and
    puts both in the same units; ``ridge`` is then absolute, and the ratio
    ``ridge / tol`` is what decides whether the selection resolves. Measured
    against a two-stage reference on a 5-, a 38- and a 31-dimensional face
    across four decades of design scale, a ratio of 100 selects and 10 does not.

    The ridge's size is free over seven decades once that ratio holds: every
    value from 1e-11 to 1e-5 returns the same weights, and at 1e-8 the fit it
    gives up is 2e-18 of ``||A||^2``. The answer begins to move at 1e-4, which
    is what separates this selection rule from a penalty.

    This is the term Tian, Lee & Panchenko's ``fn_W`` carries as
    ``Dmat <- ZJ %*% V %*% t(ZJ) + (10^-7) * diag(J)``; their constant is
    absolute and calibrated to the sd-scaled columns their script builds, and
    the two land on the same point where that scaling holds.

    On the simplex ``||w - c*1||^2 = ||w||^2 - 2c + J c^2``, so the centre of
    the ridge only shifts the objective by a constant: least norm and least
    distance to the uniform weights are the same selection.

    ``warm_start`` is passed to ``solve_simplex_qp`` as it is: the augmentation
    adds rows, not columns, so a point of the simplex is a feasible start for the
    augmented program, and a start off the simplex is ignored there. Where the
    plain program has one minimiser the start changes only the work; where it
    has a face, the tie-break resolves to its own accuracy and the start can
    land elsewhere within it (6.6e-6 apart on a 4-by-19 design, each answer
    1.5e-4 from a two-stage reference), holding the same fit and norm contract.
    Along SparseSC's 4,000-solve sweep on the Basque panel it cut the solve from
    627 to 94 microseconds, and every warm answer equalled the cold one to the
    last bit (#934).

    The problem is solved in difference form, ``D = B - A 1'`` against a zero
    target. On the simplex ``A - B w = -(B - A 1') w`` exactly, so the answer is
    unchanged, and the ridge's scale is then the design's variation about the
    target, not its level. Sized by the raw ``B``, the ridge grew with the level
    squared: at levels of 1e4 to 1e6 it outweighed the fit, and the loss returned
    exceeded the optimum by up to 800 percent, silently (#942; agents_solvers.md,
    rule 5).

    Raises
    ------
    MlsynthDataError
        If ``B`` or ``A`` has a non-finite entry.
    """
    B = np.asarray(B, dtype=float)
    A = np.asarray(A, dtype=float).ravel()
    if not (np.all(np.isfinite(B)) and np.all(np.isfinite(A))):
        raise MlsynthDataError("solve_simplex_qp_least_norm needs a finite design and target.")
    J = B.shape[1]
    D = B - A[:, None]
    scale = float(np.mean(np.sum(D * D, axis=0)))
    if scale <= 0.0:
        # Every donor equals the target: every feasible point is a minimiser of a
        # constant objective, and the plain solver's answer is as good as any.
        return solve_simplex_qp(B, A, warm_start=warm_start)
    # Scaling ``D`` leaves the argmin untouched, so dividing it by its root mean
    # column energy costs nothing and makes ``lam`` absolute -- which is the
    # footing the release threshold above is on.
    root = np.sqrt(scale)
    lam = float(ridge)
    return solve_simplex_qp(
        np.vstack([D / root, np.sqrt(lam) * np.eye(J)]),
        np.zeros(D.shape[0] + J),
        tol=tol,
        warm_start=warm_start,
    )
