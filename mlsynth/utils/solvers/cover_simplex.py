"""A persistent simplex for cover linear programs whose columns are added and whose rows come and go.

The programs are

.. math::

    \\min_x\\; c^\\top x \\quad \\text{s.t.}\\quad \\sum_{j \\ni i} x_j = 1 \\;(i = 1..n), \\qquad
    \\sum_j k_j x_j \\ge k, \\qquad r_l \\le S x \\le r_u, \\qquad l \\le x \\le u,

a cover row for each of ``n`` units (column ``j`` covers the units in its member list, each with coefficient one),
one count row, and side rows ``S`` (cuts, cliques, budget rows) that may be bounded on one side only. Every
column is boxed. PANGEO's root master, its cut master, its tail and clique programs and its branch programs are
all of this form, and each is solved many times as columns are priced in, rows are separated and bounds are
branched on.

:class:`CoverLP` holds one such program and one basis across those solves. Its matrix lives in the engine's own
arrays (a fixed-width member list, a count coefficient and a dense block of side coefficients for each column,
grown by doubling), so a change to the program is an append, or for a deleted row a closing up, and a solve starts
from the basis the last one ended at. Two iterations run over that one state, each where its feasibility survives
the change:

* The primal simplex after columns are added. The old basis stays primal feasible with the new columns nonbasic
  at zero (Pan, Linear Programming Computation, 2nd ed., Springer 2023, section 7.3.2, p. 180), so the bounded
  primal simplex continues from it (Pan, Algorithm 8.1.1 with the step (8.15)-(8.16), pp. 202-204: an entering
  variable that reaches its other bound first changes bound and the basis stays). Pricing is partial: a
  candidate list holds the columns just added, and each iteration prices that list only; when the list empties,
  one pass over every column refills it with the ``CANDIDATES`` most violated, and a pass that finds none is the
  proof of optimality (multiple pricing, Pan, section 12.1 (B), p. 343). The multipliers are updated at each
  basis change by ``y' = y + (d_q / alpha_rq) rho_r`` with ``rho_r`` row ``r`` of the basis inverse, which is the
  recurrence that suits partial pricing because no reduced cost has to be carried (Pan, equations (4.34)-(4.36),
  p. 114, and the remark that follows them). An iteration then costs a product with the inverse and a pass over
  the list, whatever the number of columns.
* The dual simplex after rows are added, bounds are changed or the count is changed, and from the slack basis.
  A row added to an optimal basis enters with its logical basic, and the basis stays dual feasible with that
  row alone infeasible (Pan, section 7.3.4, tableau (7.10), p. 185); a changed bound leaves the reduced costs
  as they were. The rules are those of :mod:`~mlsynth.utils.solvers.dual_simplex` (dual steepest edge and the
  bound flipping ratio test of Pan, section 8.4, pp. 220-221, with Harris' tolerance), whose docstring gives
  their sources, with four changes. The breakpoints of the ratio test come off a heap in order only as far as
  the slope carries, where that module sorts them all. A row bounded on one side only has a logical that cannot
  change bound, so it ends the ratio test where it is met. When the dual objective stalls, the costs of the
  nonbasic columns are perturbed away from a zero reduced cost, which leaves the multipliers where they were and
  so cannot make a one-sided row dual infeasible; at the optimum of the perturbed program the costs are restored
  and the primal iteration finishes from that basis, which is primal feasible. And that module's pivot element
  test, which compares the pivot as its row solve and as its column solve give it, has nothing to compare here:
  with the inverse held explicitly both are the same row of the same matrix, summed in the same order.
  The dual iteration's passes over the columns (the reduced costs when it starts or refactors, and at each step
  the bound, the pivot row and the update) run over the live columns only, those whose bounds are not both zero.
  A column fixed at zero adds a zero to the bound, cannot enter and cannot change bound, so leaving it out moves
  no number; a branch and bound that has fixed most of its columns at zero then pays, at each step, for the
  columns that are left. The live columns are held as maximal runs of consecutive columns, read from the bounds
  when the dual iteration first runs in a solve, and a run's two ends are unsigned integers. A pass then indexes
  every array by a loop variable that cannot be negative, as a pass over every column does. Numba adjusts a
  signed index it cannot show to be non-negative at each array access (``numba.np.arrayobj.fix_integer_index``,
  numba 0.68.1), which a column number read from a list is: a dual solve of 1,089 columns with none fixed, 49
  steps from the slack basis, took 1.19 times as long over a list of the live columns and 1.00 times over runs
  (the medians of 40 rounds of 15 solves, one process, one thread).

Degeneracy in the primal iteration is met by Bland's smallest-index choices, used only while steps leave the
objective where it was: after ``STALL_AFTER`` such steps in a row and until a step moves it (Dantzig and Thapa,
Linear Programming 2: Theory and Extensions, Springer 2003, Rule 5.2 and Theorem 5.2, p. 158: cycling is
impossible when the smallest-index choices are made at every pivot that would leave the objective unchanged).
The primal ratio test takes the largest pivot among the rows within ``RATIO_TIE`` of the smallest ratio, the
second pass of Harris' rule (Pan, Rule 4.7.1, p. 112) with a tie window in place of its bound relaxation: the
bases of a cover program have entries that are ratios of small integers, so a pivot is either zero or far from
it, and a step that lands the leaving variable on its bound keeps the basic values consistent with the basis
between refactorizations.

The basis inverse is dense, updated at each basis change by the elementary row transformation (Pan, equation
(3.21), p. 76) and refactored every ``REFACTOR_EVERY`` changes. The refactorization inverts the basis by Gaussian
elimination with partial pivoting, rows exchanged so that each pivot is the largest entry left in its column (Pan,
sect. 4.3, pp. 101-102: the factorization of a basis exists once its rows are rearranged, a zero pivot being the
case that calls for it; Bjorck, Numerical Methods for Least Squares Problems, SIAM 1996, sect. 2.5, p. 73, and
p. 78 for the bound ``2^(m-1)`` on the growth of the entries under that choice of pivot). It runs in compiled
loops (:func:`_invert`), and no BLAS or LAPACK routine is called anywhere in this module. Such a routine rounds as
the machine's kernel does (OpenBLAS selects one by the CPU), the optimal face of a cover program often holds more
than one vertex, and the vertex the iteration ends at follows that rounding: with ``numpy.linalg.inv`` in this
place the root program of one 20-market arm took 22 iterations in its third round under one OpenBLAS kernel and 23
under another, and ended at different multipliers of the same value. The loops give the same bits under every
kernel and compiled for a generic CPU, which the tests check in fresh processes. Rows are appended by bordering
the inverse: with ``a_B``
the new row's coefficients on the basic variables, the inverse of the bordered basis has ``a_B B^-1`` as its new
row and ``-1`` on the diagonal, the elimination that produces tableau (7.10). A row whose logical is basic is
deleted by the same step undone (:meth:`CoverLP.delete_rows`): the inverse loses that logical's row and the row's
column, and no entry is recomputed. Between refactorizations the
basic values, the multipliers and (in the dual iteration) the reduced costs are carried by recurrences, so
before either iteration declares an optimum it checks them against the program itself, without the inverse: the
rows of ``A x - s = 0``, zero reduced costs on the basic variables, and the signs of the nonbasic reduced costs.
A check that fails refactors the basis and the iteration goes on. A reduced cost counts as zero
within ``DUAL_TOL`` plus ``DUAL_REL_TOL`` times the size of the terms it is the difference of, so costs that
share a large level are not pivoted on their rounding (CLAUDE.md invariant 9; the tests check the final basis in
rational arithmetic at levels up to 1e9).

Every stop returns multipliers of the right sign and the bound they give. For multipliers ``y`` on the rows
(``pi`` on the cover rows, ``sigma >= 0`` on the count row, ``mu`` on the side rows), weak duality over the boxes
gives ``L(y) = sum_j min(l_j d_j, u_j d_j) + sum_i min(r_l,i y_i, r_u,i y_i)`` with ``d = c - A'y``, a lower bound
on the optimum for any ``y`` whose side-row signs keep it finite (the dual (5.8) of the bounded program, Pan, p.
121, with the bound duals eliminated). The engine computes it in floating point; a caller whose decision rests
on it evaluates it rigorously from the multipliers.

With ``verbose`` the engine logs one line an iteration through :mod:`logging` while it runs (CLAUDE.md invariant
10). The compiled iterations write a record an iteration into a buffer of ``TRACE_ROWS`` rows and return when it
is full; the lines are logged and the iteration resumes from the state it left, so the numbers are those of a
silent solve bit for bit. Without ``verbose`` the buffer has no rows and nothing is written.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError

try:  # numba is the optional ``fast`` extra; without it the same functions run as plain Python
    from numba import njit
    _NUMBA = True
except ImportError:  # pragma: no cover - the suite runs with numba installed
    _NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

logger = logging.getLogger(__name__)

#: Compiled code is cached on disk only under this module name.
CANONICAL_NAME = "mlsynth.utils.solvers.cover_simplex"
_CACHE = __name__ == CANONICAL_NAME

#: Primal feasibility tolerance, absolute and relative to the bound's size (as in ``dual_simplex``).
PRIMAL_TOL = 1e-9
PRIMAL_REL_TOL = 1e-9
#: Dual feasibility tolerance: a reduced cost within it of zero has no sign.
DUAL_TOL = 1e-7
#: Its part relative to the terms a reduced cost is the difference of, ``max|c| + (largest column 1-norm) max|y|``:
#: 64 units of rounding, so that costs sharing a large level are not pivoted on rounding.
DUAL_REL_TOL = 64.0 * np.finfo(float).eps
#: The smallest entry a ratio test accepts as a pivot.
PIVOT_TOL = 1e-7
#: Ratios within this of the smallest (relative to one plus it) tie in the primal ratio test.
RATIO_TIE = 1e-12
#: A primal step this short leaves the objective where it was.
DEGENERATE_STEP = 1e-12
#: Basis changes between refactorizations.
REFACTOR_EVERY = 100
#: Steps without progress before the anti-cycling rule of each iteration takes over.
STALL_AFTER = 3 * REFACTOR_EVERY
#: The dual's cost perturbation: a fixed part and a part relative to the cost, times a factor in [0.5, 1).
PERTURB_ABS = 100.0 * DUAL_TOL
PERTURB_REL = 1e-5
#: A ray proves infeasibility only when its value exceeds this share of the sum of its terms' sizes.
INFEASIBILITY_MARGIN = 1e-9
#: Columns a full pricing pass puts on the candidate list.
CANDIDATES = 64
#: Hand-overs between the two iterations within one solve before the solve restarts from the slack basis.
MAX_SWITCHES = 20
#: Column capacity and side-row capacity at construction; both double when full.
FIRST_COLUMNS = 64
FIRST_ROWS = 4
#: Iteration records the compiled iterations hold before handing them to the log.
TRACE_ROWS = 256
TRACE_COLS = 12

# Return codes of the compiled iterations.
_OPTIMAL, _LIMIT, _INFEASIBLE, _CUTOFF, _TRACE, _SWITCH, _TROUBLE, _UNPROVEN = 0, 1, 2, 3, 4, 5, 6, 7
# Slots of the integer state.
(I_MODE, I_ENTRY, I_PIT, I_DIT, I_SINCE, I_REFAC, I_NCAND, I_DEGEN, I_PBLAND, I_STAGE, I_DBLAND, I_LASTRISE, I_TN,
 I_SWITCH, I_LIMIT, I_EVERY, I_STALL, I_K, I_USECUT, I_FULL, I_NLIVE, I_SCAN, I_NRUN, _NI) = range(24)
# Slots of the float state and of the parameters.
F_OBJ, F_BEST, _NF = range(3)
(P_PTOL, P_PREL, P_DTOL, P_DREL, P_PIV, P_TIE, P_DEGEN, P_PABS, P_PRELC, P_MARGIN, P_CMAX, P_COLNORM, P_CUTOFF,
 _NP) = range(14)
_INF = np.inf


# --- compiled pieces ------------------------------------------------------------------------------------------------
# Variables are coded as one integer: a column j is j, the logical of row i (its activity) is -(i + 1). Rows are
# the n cover rows, then the count row n, then the side rows n + 1 + t. The form is A x - s = 0 with the row
# activities s as logical variables boxed by the row bounds, so the logical of row i has column -e_i and reduced
# cost y_i. A status is 0 (nonbasic at lower), 1 (nonbasic at upper) or 2 (basic).
#
# Every kernel is compiled for one signature, which the tests count in a fresh process. Numba compiles a kernel
# again for each new type an argument arrives with, and a Python constant has a type of its own there
# (``Literal[int](0)``, ``Literal[bool](True)``), which a variable that starts as a constant carries into the first
# typing of a call. So no argument of a kernel is a constant or a variable that starts as one: those values are
# written ``np.int64(...)`` and ``np.bool_(...)``. A column number is passed signed for the same reason, by the
# dual passes too, whose loop variables are unsigned. What a second copy costs is the first solve of a process
# with an empty cache, which waits for every copy to compile: 0.64 s for two copies of ``_consistent`` (a flag
# passed as ``True`` and as ``False``) against 0.34 s for one, 0.23 s for three copies of ``_sift_down`` against
# 0.08 s, and 0.19 s for two of ``_pivot_inverse`` against 0.09 s (the least of 12 rounds, the two forms compiled
# back to back in each, numba 0.68.1, one thread).


@njit(cache=_CACHE)
def _dot(mem, cnt, side, n, nside, width, j, v):  # pragma: no cover - compiled; checked through the engine tests
    ju = np.uint64(j)                                      # a column, never negative: indexed with no adjustment
    s = cnt[ju] * v[n]
    for t in range(width):
        i = mem[ju, t]
        if i < 0:
            break
        s += v[i]
    for t in range(nside):
        s += side[ju, t] * v[n + 1 + t]
    return s


@njit(cache=_CACHE)
def _axpy_col(mem, cnt, side, n, nside, width, j, w, out):  # pragma: no cover - compiled; checked through tests
    ju = np.uint64(j)                                      # as in _dot
    out[n] += w * cnt[ju]
    for t in range(width):
        i = mem[ju, t]
        if i < 0:
            break
        out[i] += w
    for t in range(nside):
        out[n + 1 + t] += w * side[ju, t]


@njit(cache=_CACHE)
def _ftran(mem, cnt, side, n, nside, width, code, Binv, out):  # pragma: no cover - compiled; checked through tests
    m = out.shape[0]
    if code < 0:
        i = -code - 1
        for r in range(m):
            out[r] = -Binv[r, i]
        return
    c = cnt[code]
    for r in range(m):
        s = c * Binv[r, n]
        for t in range(width):
            i = mem[code, t]
            if i < 0:
                break
            s += Binv[r, i]
        for t in range(nside):
            s += side[code, t] * Binv[r, n + 1 + t]
        out[r] = s


@njit(cache=_CACHE)
def _invert(B, inv):  # pragma: no cover - compiled; checked through the engine tests
    # inv = B^-1 by Gaussian elimination with partial pivoting on [B | I], then back substitution. B is
    # overwritten. False when a column has no nonzero pivot left (or holds a NaN where the pivot would be).
    m = B.shape[0]
    for i in range(m):
        for j in range(m):
            inv[i, j] = 0.0
        inv[i, i] = 1.0
    for k in range(m):
        p = k
        big = abs(B[k, k])
        for i in range(k + 1, m):
            a = abs(B[i, k])
            if a > big:
                big = a
                p = i
        if not (big > 0.0):
            return False
        if p != k:
            for j in range(m):
                t = B[k, j]
                B[k, j] = B[p, j]
                B[p, j] = t
                t = inv[k, j]
                inv[k, j] = inv[p, j]
                inv[p, j] = t
        piv = B[k, k]
        for i in range(k + 1, m):
            f = B[i, k]
            if f != 0.0:
                f /= piv
                for j in range(k + 1, m):
                    B[i, j] -= f * B[k, j]
                for j in range(m):
                    inv[i, j] -= f * inv[k, j]
    for k in range(m - 1, -1, -1):
        piv = B[k, k]
        for j in range(m):
            inv[k, j] /= piv
        for i in range(k):
            f = B[i, k]
            if f != 0.0:
                for j in range(m):
                    inv[i, j] -= f * inv[k, j]
    return True


@njit(cache=_CACHE)
def _border(on_basis, Binv, out):  # pragma: no cover - compiled; checked through the engine tests
    # Rows m0.. of out, columns ..m0: on_basis times Binv, each entry summed in the order of the basis rows.
    k, m0 = on_basis.shape
    for r in range(k):
        for c in range(m0):
            out[m0 + r, c] = 0.0
        for i in range(m0):
            a = on_basis[r, i]
            if a != 0.0:
                for c in range(m0):
                    out[m0 + r, c] += a * Binv[i, c]


@njit(cache=_CACHE)
def _inner(a, b, n):  # pragma: no cover - compiled; checked through the engine tests
    s = 0.0
    for j in range(n):
        s += a[j] * b[j]
    return s


@njit(cache=_CACHE)
def _refactor(mem, cnt, side, n, nside, width, basic, Binv):  # pragma: no cover - compiled; checked through tests
    m = basic.shape[0]
    B = np.zeros((m, m))
    for r in range(m):
        code = basic[r]
        if code < 0:
            B[-code - 1, r] = -1.0
        else:
            B[n, r] = cnt[code]
            for t in range(width):
                i = mem[code, t]
                if i < 0:
                    break
                B[i, r] = 1.0
            for t in range(nside):
                B[n + 1 + t, r] = side[code, t]
    inv = np.empty((m, m))
    if not _invert(B, inv):
        return False
    for i in range(m):
        for k in range(m):
            if not (abs(inv[i, k]) <= 1e12):
                return False
    for i in range(m):
        for k in range(m):
            Binv[i, k] = inv[i, k]
    return True


@njit(cache=_CACHE)
def _multipliers(costs, basic, Binv, y):  # pragma: no cover - compiled; checked through the engine tests
    m = y.shape[0]
    for i in range(m):
        y[i] = 0.0
    for r in range(m):
        code = basic[r]
        if code >= 0:
            c = costs[code]
            if c != 0.0:
                for i in range(m):
                    y[i] += c * Binv[r, i]
    for r in range(m):
        if basic[r] < 0:
            y[-basic[r] - 1] = 0.0


@njit(cache=_CACHE)
def _basic_solution(mem, cnt, side, n, nside, width, ncols, clo, cup, cstat, rlo, rup, rstat, Binv,
                    xB):  # pragma: no cover - compiled; checked through the engine tests
    m = xB.shape[0]
    rhs = np.zeros(m)
    for j in range(ncols):
        st = cstat[j]
        if st == 2:
            continue
        v = cup[j] if st == 1 else clo[j]
        if v != 0.0:
            _axpy_col(mem, cnt, side, n, nside, width, j, v, rhs)
    for i in range(m):
        st = rstat[i]
        if st != 2:
            rhs[i] -= rup[i] if st == 1 else rlo[i]
    for r in range(m):
        s = 0.0
        for k in range(m):
            s += Binv[r, k] * rhs[k]
        xB[r] = -s


@njit(cache=_CACHE)
def _objective(cost, ncols, clo, cup, cstat, basic, xB):  # pragma: no cover - compiled; checked through tests
    s = 0.0
    for j in range(ncols):
        st = cstat[j]
        if st == 1:
            s += cost[j] * cup[j]
        elif st == 0 and clo[j] != 0.0:
            s += cost[j] * clo[j]
    for r in range(basic.shape[0]):
        if basic[r] >= 0:
            s += cost[basic[r]] * xB[r]
    return s


@njit(cache=_CACHE)
def _basic_bounds(basic, clo, cup, rlo, rup, blo, bup):  # pragma: no cover - compiled; checked through tests
    for r in range(basic.shape[0]):
        code = basic[r]
        if code >= 0:
            blo[r] = clo[code]
            bup[r] = cup[code]
        else:
            blo[r] = rlo[-code - 1]
            bup[r] = rup[-code - 1]


@njit(cache=_CACHE)
def _dual_tolerance(y, pars):  # pragma: no cover - compiled; checked through the engine tests
    ymax = 0.0
    for i in range(y.shape[0]):
        a = abs(y[i])
        if a > ymax:
            ymax = a
    return pars[P_DTOL] + pars[P_DREL] * (pars[P_CMAX] + pars[P_COLNORM] * ymax)


@njit(cache=_CACHE)
def _boxmin(lo, up, d, tol):  # pragma: no cover - compiled; checked through the engine tests
    """``min(lo * d, up * d)`` over a box that may be infinite on a side; a ``d`` within ``tol`` of zero on an
    infinite side counts as zero."""
    if d > 0.0:
        if lo == -_INF:
            return 0.0 if d <= tol else -_INF
        return lo * d
    if d < 0.0:
        if up == _INF:
            return 0.0 if d >= -tol else -_INF
        return up * d
    return 0.0


@njit(cache=_CACHE)
def _live_runs(ncols, clo, cup, runs):  # pragma: no cover - compiled; checked through the engine tests
    """The live columns, those whose bounds are not both zero, as maximal runs of consecutive columns, in order:
    run ``k`` is the columns from ``runs[k, 0]`` up to and not including ``runs[k, 1]``. Returns the number of runs
    and the number of live columns. A column fixed at zero is in no run: its term ``min(l d, u d)`` of the bound
    is zero whatever its reduced cost ``d``, its value is zero whatever its status, and with ``l = u`` it is no
    candidate to enter or to change bound. ``runs`` needs a row for every second column and one more, and is
    unsigned (see the module docstring)."""
    nr = 0
    nl = 0
    inside = False
    for j in range(ncols):
        if clo[j] != 0.0 or cup[j] != 0.0:
            if not inside:
                runs[nr, 0] = j
                inside = True
            nl += 1
        elif inside:
            runs[nr, 1] = j
            nr += 1
            inside = False
    if inside:
        runs[nr, 1] = ncols
        nr += 1
    return nr, nl


@njit(cache=_CACHE)
def _lagrangian(mem, cnt, side, n, nside, width, ncols, runs, nruns, cost, clo, cup, rlo, rup,
                y):  # pragma: no cover - compiled; checked through the engine tests
    """The multipliers a solve returns and the bound ``L(y)`` of the module docstring they give.

    First, in the caller's ``y``, a multiplier that is negative on a row with no upper bound, or positive on a row
    with no lower bound, is set to zero. The term of such a row is unbounded below, and a solve stops with one
    inside its dual tolerance, so without this the bound would be minus infinity.

    Then the bound, its column terms summed over the first ``nruns`` runs of ``runs``. A negative ``nruns`` says
    the bounds were not read into runs (no dual iteration ran in the solve): the one run of every column is
    written to ``runs`` and summed. With no run the sum has no column term, which is how the solve of an
    infeasible program, whose bound is infinite, calls this for its multipliers alone. The sum starts at a
    positive zero and a column fixed at zero adds a zero of either sign, so it is the same float over the live
    runs and over every column."""
    for i in range(y.shape[0]):
        if (rup[i] == _INF and y[i] < 0.0) or (rlo[i] == -_INF and y[i] > 0.0):
            y[i] = 0.0
    if nruns < 0:
        runs[0, 0] = 0
        runs[0, 1] = ncols
        nruns = 1
    s = 0.0
    for blk in range(nruns):
        for ju in range(runs[blk, 0], runs[blk, 1]):
            s += _boxmin(clo[ju], cup[ju], cost[ju] - _dot(mem, cnt, side, n, nside, width, np.int64(ju), y), 0.0)
    for i in range(y.shape[0]):
        s += _boxmin(rlo[i], rup[i], y[i], 0.0)
    return s


@njit(cache=_CACHE)
def _close_side(side, ncols, nside, keep):  # pragma: no cover - compiled; checked through the engine tests
    """Move each column's coefficients on the side rows ``keep`` marks to the front, in order, and zero what is
    left behind them."""
    first = 0
    while first < nside and keep[first]:
        first += 1
    for j in range(ncols):
        w = first
        for t in range(first + 1, nside):
            if keep[t]:
                side[j, w] = side[j, t]
                w += 1
        for t in range(w, nside):
            side[j, t] = 0.0


@njit(cache=_CACHE)
def _append(members, n, width, mem, start):  # pragma: no cover - compiled; checked through the engine tests
    """Copy member lists into ``mem`` from row ``start``, compacted to the front: 0, or 1 for a unit out of range,
    2 for a unit listed twice."""
    for r in range(members.shape[0]):
        c = 0
        for t in range(width):
            i = members[r, t]
            if i == -1:
                continue
            if i < 0 or i >= n:
                return 1
            for u in range(c):
                if mem[start + r, u] == i:
                    return 2
            mem[start + r, c] = i
            c += 1
        for t in range(c, width):
            mem[start + r, t] = -1
    return 0


@njit(cache=_CACHE)
def _fill(mem, cnt, side, n, nside, width, ncols, cost, clo, cup, cstat, y, dtol, cand, score,
          K):  # pragma: no cover - compiled; checked through the engine tests
    """One pass over every column: the ``K`` with the most violated reduced costs go on the candidate list (a
    heap on the violation, least at the root). Returns how many were found, at most ``K``."""
    k = 0
    for j in range(ncols):
        st = cstat[j]
        if st == 2 or clo[j] == cup[j]:
            continue
        dj = cost[j] - _dot(mem, cnt, side, n, nside, width, j, y)
        v = -dj if st == 0 else dj
        if v <= dtol:
            continue
        if k < K:
            pos = k
            k += 1
            while pos > 0:
                par = (pos - 1) // 2
                if score[par] > v:
                    score[pos] = score[par]
                    cand[pos] = cand[par]
                    pos = par
                else:
                    break
            score[pos] = v
            cand[pos] = j
        elif v > score[0]:
            pos = 0
            while True:
                c = 2 * pos + 1
                if c >= K:
                    break
                if c + 1 < K and score[c + 1] < score[c]:
                    c += 1
                if score[c] < v:
                    score[pos] = score[c]
                    cand[pos] = cand[c]
                    pos = c
                else:
                    break
            score[pos] = v
            cand[pos] = j
    return k


@njit(cache=_CACHE)
def _consistent(mem, cnt, side, n, nside, width, ncols, cost, clo, cup, cstat, rlo, rup, rstat, basic, xB, y, dtol,
                ptol, signs):  # pragma: no cover - compiled; checked through the engine tests
    """Whether the multipliers and the basic values still satisfy the systems that define them, computed from
    the program and not from the inverse: the reduced costs of the basic variables within ``dtol`` of zero, and
    every row of ``A x - s = 0`` within ``ptol``. With ``signs``, also whether every nonbasic variable that can
    move has a reduced cost of the sign its bound calls for; the dual iteration asks, because it carries its
    reduced costs by a recurrence, and the primal iteration does not, because its last pricing pass computed
    them from the multipliers."""
    m = xB.shape[0]
    act = np.zeros(m)
    for r in range(m):
        code = basic[r]
        if code >= 0:
            if abs(cost[code] - _dot(mem, cnt, side, n, nside, width, code, y)) > dtol:
                return False
            _axpy_col(mem, cnt, side, n, nside, width, code, xB[r], act)
        else:
            if abs(y[-code - 1]) > dtol:
                return False
            act[-code - 1] -= xB[r]
    for j in range(ncols):
        st = cstat[j]
        if st == 2:
            continue
        v = cup[j] if st == 1 else clo[j]
        if v != 0.0:
            _axpy_col(mem, cnt, side, n, nside, width, j, v, act)
    for i in range(m):
        st = rstat[i]
        if st != 2:
            act[i] -= rup[i] if st == 1 else rlo[i]
    for i in range(m):
        if not (abs(act[i]) <= ptol):
            return False
    if signs:
        for j in range(ncols):
            st = cstat[j]
            if st == 2 or clo[j] == cup[j]:
                continue
            dj = cost[j] - _dot(mem, cnt, side, n, nside, width, j, y)
            if (st == 0 and dj < -dtol) or (st == 1 and dj > dtol):
                return False
        for i in range(m):
            st = rstat[i]
            if st == 2 or rlo[i] == rup[i]:
                continue
            if (st == 0 and y[i] < -dtol) or (st == 1 and y[i] > dtol):
                return False
    return True


@njit(cache=_CACHE)
def _pivot_inverse(Binv, alpha, r):  # pragma: no cover - compiled; checked through the engine tests
    m = alpha.shape[0]
    inv = 1.0 / alpha[r]
    for k in range(m):
        Binv[r, k] *= inv
    for i in range(m):
        if i != r:
            a = alpha[i]
            if a != 0.0:
                for k in range(m):
                    Binv[i, k] -= a * Binv[r, k]


@njit(cache=_CACHE)
def _primal(n, nside, width, ncols, mem, cnt, side, cost, clo, cup, cstat, rlo, rup, rstat, basic, Binv, xB, y,
            cand, ints, flts, pars, trace):  # pragma: no cover - compiled; checked through the engine tests
    m = xB.shape[0]
    primal_tol = pars[P_PTOL]
    primal_rel = pars[P_PREL]
    pivot_tol = pars[P_PIV]
    tie = pars[P_TIE]
    limit = ints[I_LIMIT]
    every = ints[I_EVERY]
    stall_after = ints[I_STALL]
    K = ints[I_K]
    tcap = trace.shape[0]
    alpha = np.empty(m)
    rat = np.empty(m)
    mag = np.empty(m)
    blo = np.empty(m)
    bup = np.empty(m)
    score = np.empty(max(K, 1))
    _basic_bounds(basic, clo, cup, rlo, rup, blo, bup)
    if ints[I_ENTRY] == 1:
        ints[I_ENTRY] = 0
        ints[I_DEGEN] = 0
        ints[I_PBLAND] = 0
        flts[F_OBJ] = _objective(cost, ncols, clo, cup, cstat, basic, xB)
    while True:
        dtol = _dual_tolerance(y, pars)
        bland = ints[I_PBLAND] == 1
        found = False
        q = np.int64(0)
        dq = 0.0
        best = 0.0
        if bland:
            for j in range(ncols):
                st = cstat[j]
                if st == 2 or clo[j] == cup[j]:
                    continue
                dj = cost[j] - _dot(mem, cnt, side, n, nside, width, j, y)
                if (st == 0 and dj < -dtol) or (st == 1 and dj > dtol):
                    found = True
                    q = j
                    dq = dj
                    break
            if not found:
                for i in range(m):
                    st = rstat[i]
                    if st == 2 or rlo[i] == rup[i]:
                        continue
                    if (st == 0 and y[i] < -dtol) or (st == 1 and y[i] > dtol):
                        found = True
                        q = -i - 1
                        dq = y[i]
                        break
        else:
            keep = 0
            for t in range(ints[I_NCAND]):
                j = cand[t]
                st = cstat[j]
                if st == 2 or clo[j] == cup[j]:
                    continue
                dj = cost[j] - _dot(mem, cnt, side, n, nside, width, j, y)
                if (st == 0 and dj < -dtol) or (st == 1 and dj > dtol):
                    cand[keep] = j
                    keep += 1
                    if abs(dj) > best:
                        best = abs(dj)
                        found = True
                        q = j
                        dq = dj
            ints[I_NCAND] = keep
            for i in range(m):
                st = rstat[i]
                if st == 2 or rlo[i] == rup[i]:
                    continue
                if ((st == 0 and y[i] < -dtol) or (st == 1 and y[i] > dtol)) and abs(y[i]) > best:
                    best = abs(y[i])
                    found = True
                    q = -i - 1
                    dq = y[i]
        if not found:
            if not bland:
                ints[I_FULL] += 1
                keep = _fill(mem, cnt, side, n, nside, width, ncols, cost, clo, cup, cstat, y, dtol, cand, score, K)
                ints[I_NCAND] = keep
                if keep > 0:
                    continue
            # No column and no row prices out: optimal once the numbers are those of the basis.
            if ints[I_SINCE] > 0 and not _consistent(mem, cnt, side, n, nside, width, ncols, cost, clo, cup, cstat,
                                                     rlo, rup, rstat, basic, xB, y, dtol, primal_tol,
                                                     np.bool_(False)):
                if not _refactor(mem, cnt, side, n, nside, width, basic, Binv):
                    return _TROUBLE
                ints[I_SINCE] = 0
                ints[I_REFAC] += 1
                _multipliers(cost, basic, Binv, y)
                _basic_solution(mem, cnt, side, n, nside, width, ncols, clo, cup, cstat, rlo, rup, rstat, Binv, xB)
                flts[F_OBJ] = _objective(cost, ncols, clo, cup, cstat, basic, xB)
                continue
            for r in range(m):
                if xB[r] < blo[r] - (primal_tol + primal_rel * abs(blo[r])) or \
                        xB[r] > bup[r] + (primal_tol + primal_rel * abs(bup[r])):
                    return _SWITCH
            return _OPTIMAL
        if ints[I_PIT] + ints[I_DIT] >= limit:
            return _LIMIT
        if tcap > 0 and ints[I_TN] >= tcap:
            return _TRACE
        # The entering variable rises from its lower bound (d < 0) or falls from its upper (d > 0).
        _ftran(mem, cnt, side, n, nside, width, q, Binv, alpha)
        sig = 1.0 if dq < 0.0 else -1.0
        if q >= 0:
            wq = cup[q] - clo[q]
            at_upper = cstat[q] == 1
        else:
            wq = rup[-q - 1] - rlo[-q - 1]
            at_upper = rstat[-q - 1] == 1
        tmin = _INF
        for i in range(m):
            a = sig * alpha[i]
            mag[i] = 0.0
            if a > pivot_tol:
                if blo[i] == -_INF:
                    continue
                s = xB[i] - blo[i]
            elif a < -pivot_tol:
                if bup[i] == _INF:
                    continue
                s = bup[i] - xB[i]
                a = -a
            else:
                continue
            if s < 0.0:
                s = 0.0
            mag[i] = a
            rat[i] = s / a
            if rat[i] < tmin:
                tmin = rat[i]
        r = np.int64(-1)
        if tmin < _INF:
            edge = tmin + tie * (1.0 + tmin)
            if bland:
                bi = -1
                for i in range(m):
                    if mag[i] > 0.0 and rat[i] <= edge:
                        idx = basic[i] if basic[i] >= 0 else ncols - basic[i] - 1
                        if r < 0 or idx < bi:
                            bi = idx
                            r = i
            else:
                bm = 0.0
                for i in range(m):
                    if mag[i] > bm and rat[i] <= edge:
                        bm = mag[i]
                        r = i
        flags = 2.0 if bland else 0.0
        if r < 0 or wq <= rat[r]:
            if wq == _INF:
                return _TROUBLE                           # an unbounded ray: every column is boxed, so rounding
            step = wq
            for i in range(m):
                xB[i] -= sig * step * alpha[i]
            if q >= 0:
                cstat[q] = 0 if at_upper else 1
            else:
                rstat[-q - 1] = 0 if at_upper else 1
            p = q
            pivot = 0.0
            flags += 1.0
        else:
            step = rat[r]
            pivot = alpha[r]
            p = basic[r]
            for i in range(m):
                xB[i] -= sig * step * alpha[i]
            if q >= 0:
                xB[r] = (cup[q] if at_upper else clo[q]) + sig * step
            else:
                xB[r] = (rup[-q - 1] if at_upper else rlo[-q - 1]) + sig * step
            theta = dq / pivot
            for i in range(m):
                y[i] += theta * Binv[r, i]
            _pivot_inverse(Binv, alpha, r)
            leaves_at = 0 if sig * pivot > 0.0 else 1
            if p >= 0:
                cstat[p] = leaves_at
            else:
                rstat[-p - 1] = leaves_at
            basic[r] = q
            if q >= 0:
                cstat[q] = 2
                blo[r] = clo[q]
                bup[r] = cup[q]
            else:
                rstat[-q - 1] = 2
                blo[r] = rlo[-q - 1]
                bup[r] = rup[-q - 1]
            for k in range(m):
                if basic[k] < 0:
                    y[-basic[k] - 1] = 0.0
            ints[I_SINCE] += 1
        flts[F_OBJ] += sig * step * dq
        ints[I_PIT] += 1
        if step <= pars[P_DEGEN]:
            ints[I_DEGEN] += 1
            if ints[I_DEGEN] >= stall_after:
                ints[I_PBLAND] = 1
        else:
            ints[I_DEGEN] = 0
            ints[I_PBLAND] = 0
        if ints[I_SINCE] >= every:
            if not _refactor(mem, cnt, side, n, nside, width, basic, Binv):
                return _TROUBLE
            ints[I_SINCE] = 0
            ints[I_REFAC] += 1
            _multipliers(cost, basic, Binv, y)
            _basic_solution(mem, cnt, side, n, nside, width, ncols, clo, cup, cstat, rlo, rup, rstat, Binv, xB)
            flts[F_OBJ] = _objective(cost, ncols, clo, cup, cstat, basic, xB)
            flags += 4.0
        if tcap > 0:
            k = ints[I_TN]
            trace[k, 0] = 0.0
            trace[k, 1] = ints[I_PIT] + ints[I_DIT]
            trace[k, 2] = flts[F_OBJ]
            trace[k, 3] = step
            trace[k, 4] = dq
            trace[k, 5] = q
            trace[k, 6] = p
            trace[k, 7] = pivot
            trace[k, 8] = ints[I_NCAND]
            trace[k, 9] = flags
            trace[k, 10] = 0.0
            trace[k, 11] = 0.0
            ints[I_TN] = k + 1


@njit(cache=_CACHE)
def _wrong_sign(rlo, rup, rstat, y, dtol):  # pragma: no cover - compiled; checked through the engine tests
    """Whether a nonbasic row bounded on one side only has a multiplier of the wrong sign past ``dtol``. No bound
    change repairs it, as it does for a boxed variable: a step of the primal iteration does."""
    for i in range(y.shape[0]):
        st = rstat[i]
        if st == 2 or (rlo[i] > -_INF and rup[i] < _INF):
            continue
        if (st == 0 and y[i] < -dtol) or (st == 1 and y[i] > dtol):
            return True
    return False


@njit(cache=_CACHE)
def _dual_reset(n, nside, width, ncols, mem, cnt, side, work, clo, cup, cstat, rlo, rup, rstat, basic, Binv, xB, y,
                dc, runs, ints, pars):  # pragma: no cover - compiled; checked through the engine tests
    """Everything the dual iteration carries, from the basis: the multipliers of the working costs, the reduced
    costs of the live columns, each boxed nonbasic variable at the bound its reduced cost calls for, and the basic
    values. A row bounded on one side only can keep a multiplier of the wrong sign, which no bound change repairs
    (:func:`_wrong_sign`)."""
    m = xB.shape[0]
    _multipliers(work, basic, Binv, y)
    dtol = _dual_tolerance(y, pars)
    scan = 0
    for blk in range(ints[I_NRUN]):
        for ju in range(runs[blk, 0], runs[blk, 1]):
            scan += 1
            if cstat[ju] == 2:
                dc[ju] = 0.0
                continue
            dj = work[ju] - _dot(mem, cnt, side, n, nside, width, np.int64(ju), y)
            dc[ju] = dj
            if clo[ju] < cup[ju]:
                if dj > dtol:
                    cstat[ju] = 0
                elif dj < -dtol:
                    cstat[ju] = 1
    ints[I_SCAN] += scan
    for i in range(m):
        st = rstat[i]
        if st == 2 or rlo[i] == rup[i]:
            continue
        if rlo[i] > -_INF and rup[i] < _INF:
            if y[i] > dtol:
                rstat[i] = 0
            elif y[i] < -dtol:
                rstat[i] = 1
    _basic_solution(mem, cnt, side, n, nside, width, ncols, clo, cup, cstat, rlo, rup, rstat, Binv, xB)


@njit(cache=_CACHE)
def _row_norms(Binv, beta):  # pragma: no cover - compiled; checked through the engine tests
    m = beta.shape[0]
    for i in range(m):
        s = 0.0
        for k in range(m):
            s += Binv[i, k] * Binv[i, k]
        beta[i] = s


@njit(cache=_CACHE)
def _sift_down(heap, hn, pos, key):  # pragma: no cover - compiled; checked through the engine tests
    while True:
        c = 2 * pos + 1
        if c >= hn:
            break
        if c + 1 < hn:
            a = heap[c + 1]
            b = heap[c]
            if key[a] < key[b] or (key[a] == key[b] and a < b):
                c += 1
        a = heap[c]
        b = heap[pos]
        if key[a] < key[b] or (key[a] == key[b] and a < b):
            heap[c] = b
            heap[pos] = a
            pos = c
        else:
            break


@njit(cache=_CACHE)
def _dual(n, nside, width, ncols, mem, cnt, side, cost, clo, cup, cstat, rlo, rup, rstat, basic, Binv, xB, y, dc,
          work, beta, ray, runs, ints, flts, pars,
          trace):  # pragma: no cover - compiled; checked through the engine tests
    # Every pass over the columns runs over the live ones, run by run (see _live_runs), and adds its visits to
    # ints[I_SCAN]. A column in no run has no reduced cost kept in ``dc``. The loop variable ``ju`` of a pass is
    # unsigned and indexes every array; where the column is used as a number (kept as a candidate, compared with
    # the entering variable's code, which is negative for a logical) or handed to another kernel it is
    # ``np.int64(ju)``.
    m = xB.shape[0]
    if ints[I_NRUN] < 0:                                  # the first entry of this solve: read the bounds
        nr, nl = _live_runs(ncols, clo, cup, runs)
        ints[I_NRUN] = nr
        ints[I_NLIVE] = nl
    nr = ints[I_NRUN]
    nl = ints[I_NLIVE]
    primal_tol = pars[P_PTOL]
    primal_rel = pars[P_PREL]
    pivot_tol = pars[P_PIV]
    limit = ints[I_LIMIT]
    every = ints[I_EVERY]
    stall_after = ints[I_STALL]
    use_cut = ints[I_USECUT] == 1
    cutoff = pars[P_CUTOFF]
    tcap = trace.shape[0]
    N = nl + m
    blo = np.empty(m)
    bup = np.empty(m)
    delta = np.zeros(m)
    rho = np.empty(m)
    aq = np.empty(m)
    abar = np.zeros(m)
    alc = np.zeros(ncols)
    cidx = np.empty(N, dtype=np.int64)
    heap = np.empty(N, dtype=np.int64)
    ratio = np.empty(N)
    cmag = np.empty(N)
    cwid = np.empty(N)
    cd = np.empty(N)
    if ints[I_ENTRY] == 1:
        ints[I_ENTRY] = 0
        ints[I_STAGE] = 0
        ints[I_DBLAND] = 0
        ints[I_LASTRISE] = ints[I_DIT]
        flts[F_BEST] = -_INF
        for j in range(ncols):
            work[j] = cost[j]
        _row_norms(Binv, beta)
        _dual_reset(n, nside, width, ncols, mem, cnt, side, work, clo, cup, cstat, rlo, rup, rstat, basic, Binv,
                    xB, y, dc, runs, ints, pars)
    _basic_bounds(basic, clo, cup, rlo, rup, blo, bup)
    while True:
        infeas = 0.0
        for r in range(m):
            v = xB[r]
            dl = 0.0
            if v < blo[r] - (primal_tol + primal_rel * abs(blo[r])):
                dl = v - blo[r]
            elif v > bup[r] + (primal_tol + primal_rel * abs(bup[r])):
                dl = v - bup[r]
            delta[r] = dl
            infeas += abs(dl)
        if infeas == 0.0:
            # No basic value is out of its bounds: optimal for the working costs once the numbers are those of
            # the basis.
            if ints[I_SINCE] > 0 and not _consistent(mem, cnt, side, n, nside, width, ncols, work, clo, cup, cstat,
                                                     rlo, rup, rstat, basic, xB, y, _dual_tolerance(y, pars),
                                                     primal_tol, np.bool_(True)):
                if not _refactor(mem, cnt, side, n, nside, width, basic, Binv):
                    return _TROUBLE
                ints[I_SINCE] = 0
                ints[I_REFAC] += 1
                _row_norms(Binv, beta)
                _dual_reset(n, nside, width, ncols, mem, cnt, side, work, clo, cup, cstat, rlo, rup, rstat, basic,
                            Binv, xB, y, dc, runs, ints, pars)
                continue
            if ints[I_STAGE] == 1:
                # The optimum of the perturbed program: the true costs come back and the primal iteration finishes.
                ints[I_STAGE] = 0
                _multipliers(cost, basic, Binv, y)
                return _SWITCH
            if _wrong_sign(rlo, rup, rstat, y, _dual_tolerance(y, pars)):
                # The basis is primal feasible and one row's multiplier is past the tolerance on the wrong side: the
                # Harris ratio test allows that much a step, and steps add up. The primal iteration moves that row.
                return _SWITCH
            return _OPTIMAL
        if ints[I_PIT] + ints[I_DIT] >= limit:
            return _LIMIT
        if tcap > 0 and ints[I_TN] >= tcap:
            return _TRACE
        dtol = _dual_tolerance(y, pars)
        stage = ints[I_STAGE]
        z = 0.0
        scan = 0
        for blk in range(nr):
            for ju in range(runs[blk, 0], runs[blk, 1]):
                scan += 1
                z += _boxmin(clo[ju], cup[ju], dc[ju], dtol)
        ints[I_SCAN] += scan
        for i in range(m):
            z += _boxmin(rlo[i], rup[i], y[i], dtol)
        if use_cut:
            zt = z
            if stage == 1:
                zt = 0.0
                scan = 0
                for blk in range(nr):
                    for ju in range(runs[blk, 0], runs[blk, 1]):
                        scan += 1
                        zt += _boxmin(clo[ju], cup[ju], dc[ju] - (work[ju] - cost[ju]), dtol)
                ints[I_SCAN] += scan
                for i in range(m):
                    zt += _boxmin(rlo[i], rup[i], y[i], dtol)
            if zt >= cutoff:
                return _CUTOFF
        best = flts[F_BEST]
        if z > best + 1e-12 * (1.0 + (abs(best) if best > -_INF else 0.0)):
            flts[F_BEST] = z
            ints[I_LASTRISE] = ints[I_DIT]
        elif ints[I_DIT] - ints[I_LASTRISE] >= stall_after:
            if stage == 0:
                # Perturb the nonbasic columns away from a zero reduced cost; the multipliers do not move.
                scan = 0
                for blk in range(nr):
                    for ju in range(runs[blk, 0], runs[blk, 1]):
                        scan += 1
                        u = (np.int64(ju) + 1) * 0.6180339887498949   # a Weyl sequence: no generator state to carry
                        u -= math.floor(u)
                        if cstat[ju] != 2 and clo[ju] < cup[ju]:
                            xi = (pars[P_PABS] + pars[P_PRELC] * abs(cost[ju])) * 0.5 * (1.0 + u)
                            if cstat[ju] == 1:
                                xi = -xi
                            work[ju] = cost[ju] + xi
                            dc[ju] += xi
                ints[I_SCAN] += scan
                ints[I_STAGE] = 1
                flts[F_BEST] = -_INF
                ints[I_LASTRISE] = ints[I_DIT]
                continue
            ints[I_DBLAND] = 1
        bland = ints[I_DBLAND] == 1
        r = np.int64(-1)
        if bland:
            bi = -1
            for i in range(m):
                if delta[i] != 0.0:
                    idx = basic[i] if basic[i] >= 0 else ncols - basic[i] - 1
                    if r < 0 or idx < bi:
                        bi = idx
                        r = i
        else:
            bv = -1.0
            for i in range(m):
                if delta[i] != 0.0:
                    v = delta[i] * delta[i] / beta[i]
                    if v > bv:
                        bv = v
                        r = i
        p = basic[r]
        for k in range(m):
            rho[k] = Binv[r, k]
        sgn = 1.0 if delta[r] > 0.0 else -1.0
        nc = np.int64(0)
        scan = 0
        for blk in range(nr):
            for ju in range(runs[blk, 0], runs[blk, 1]):
                scan += 1
                st = cstat[ju]
                if st == 2:
                    alc[ju] = 0.0
                    continue
                a = _dot(mem, cnt, side, n, nside, width, np.int64(ju), rho)
                alc[ju] = a
                if clo[ju] < cup[ju]:
                    at = sgn * a
                    if (st == 0 and at > pivot_tol) or (st == 1 and at < -pivot_tol):
                        cidx[nc] = np.int64(ju)
                        cmag[nc] = abs(a)
                        cwid[nc] = cup[ju] - clo[ju]
                        cd[nc] = dc[ju]
                        nc += 1
        ints[I_SCAN] += scan
        for i in range(m):
            st = rstat[i]
            if st == 2 or rlo[i] == rup[i]:
                continue
            at = -sgn * rho[i]
            if (st == 0 and at > pivot_tol) or (st == 1 and at < -pivot_tol):
                cidx[nc] = -i - 1
                cmag[nc] = abs(rho[i])
                cwid[nc] = rup[i] - rlo[i]
                cd[nc] = y[i]
                nc += 1
        pick = -1
        for t in range(nc):
            ratio[t] = abs(cd[t]) / cmag[t]
        if nc > 0:
            if bland:
                mn = _INF
                for t in range(nc):
                    if ratio[t] < mn:
                        mn = ratio[t]
                for t in range(nc):
                    if ratio[t] <= mn + 1e-12:
                        pick = t
                        break
            else:
                # The breakpoints in order of ratio, only as far as the slope carries.
                for t in range(nc):
                    heap[t] = t
                for pos in range(nc // 2 - 1, -1, -1):
                    _sift_down(heap, nc, pos, ratio)
                hn = nc
                slope = abs(delta[r])
                stop = False
                while hn > 0:
                    top = heap[0]
                    slope -= cwid[top] * cmag[top]
                    if slope <= primal_tol:
                        stop = True
                        break
                    hn -= 1
                    heap[0] = heap[hn]
                    _sift_down(heap, hn, np.int64(0), ratio)
                if stop:
                    tmax = _INF
                    for h in range(hn):
                        o = heap[h]
                        v = (abs(cd[o]) + dtol) / cmag[o]
                        if v < tmax:
                            tmax = v
                    bm = -1.0
                    for h in range(hn):
                        o = heap[h]
                        if ratio[o] <= tmax and (cmag[o] > bm or (cmag[o] == bm and o < pick)):
                            bm = cmag[o]
                            pick = o
        if pick < 0:
            # No nonbasic variable can repair row r. The direction is a ray once its components of the wrong sign
            # on one-sided rows are dropped; it proves infeasibility when its value is positive past rounding.
            for i in range(m):
                v = sgn * rho[i]
                if (rup[i] == _INF and v < 0.0) or (rlo[i] == -_INF and v > 0.0):
                    v = 0.0
                ray[i] = v
            s = 0.0
            sa = 0.0
            scan = 0
            for blk in range(nr):
                for ju in range(runs[blk, 0], runs[blk, 1]):
                    scan += 1
                    t1 = _boxmin(clo[ju], cup[ju], -_dot(mem, cnt, side, n, nside, width, np.int64(ju), ray),
                                 0.0)
                    s += t1
                    sa += abs(t1)
            ints[I_SCAN] += scan
            for i in range(m):
                t1 = _boxmin(rlo[i], rup[i], ray[i], 0.0)
                s += t1
                sa += abs(t1)
            if s > pars[P_MARGIN] * sa:
                return _INFEASIBLE
            if ints[I_SINCE] > 0:
                if not _refactor(mem, cnt, side, n, nside, width, basic, Binv):
                    return _TROUBLE
                ints[I_SINCE] = 0
                ints[I_REFAC] += 1
                _row_norms(Binv, beta)
                _dual_reset(n, nside, width, ncols, mem, cnt, side, work, clo, cup, cstat, rlo, rup, rstat, basic,
                            Binv, xB, y, dc, runs, ints, pars)
                continue
            return _UNPROVEN
        q = cidx[pick]
        dq = cd[pick]
        _ftran(mem, cnt, side, n, nside, width, q, Binv, aq)
        tstep = dq / aq[r]
        nflip = 0
        for k in range(m):
            abar[k] = 0.0
        scan = 0
        for blk in range(nr):
            for ju in range(runs[blk, 0], runs[blk, 1]):
                scan += 1
                st = cstat[ju]
                if st == 2 or np.int64(ju) == q:
                    continue
                a = alc[ju]
                if a != 0.0:
                    dc[ju] -= tstep * a
                if clo[ju] < cup[ju]:
                    if st == 0 and dc[ju] < -dtol:
                        cstat[ju] = 1
                        _axpy_col(mem, cnt, side, n, nside, width, np.int64(ju), cup[ju] - clo[ju], abar)
                        nflip += 1
                    elif st == 1 and dc[ju] > dtol:
                        cstat[ju] = 0
                        _axpy_col(mem, cnt, side, n, nside, width, np.int64(ju), clo[ju] - cup[ju], abar)
                        nflip += 1
        ints[I_SCAN] += scan
        for i in range(m):
            st = rstat[i]
            if st == 2 or -i - 1 == q:
                continue
            y[i] += tstep * rho[i]
            if rlo[i] > -_INF and rup[i] < _INF and rlo[i] < rup[i]:
                if st == 0 and y[i] < -dtol:
                    rstat[i] = 1
                    abar[i] -= rup[i] - rlo[i]
                    nflip += 1
                elif st == 1 and y[i] > dtol:
                    rstat[i] = 0
                    abar[i] += rup[i] - rlo[i]
                    nflip += 1
        if nflip > 0:
            for i in range(m):
                s = 0.0
                for k in range(m):
                    s += Binv[i, k] * abar[k]
                xB[i] -= s
        target = bup[r] if delta[r] > 0.0 else blo[r]
        thp = (xB[r] - target) / aq[r]
        if q >= 0:
            xq = (cup[q] if cstat[q] == 1 else clo[q]) + thp
        else:
            xq = (rup[-q - 1] if rstat[-q - 1] == 1 else rlo[-q - 1]) + thp
        for i in range(m):
            xB[i] -= thp * aq[i]
        xB[r] = xq
        # Dual steepest edge weights (the squared row norms of the inverse), then the inverse.
        beta_r = 0.0
        for k in range(m):
            beta_r += rho[k] * rho[k]
        for i in range(m):
            if i != r:
                tau = 0.0
                for k in range(m):
                    tau += Binv[i, k] * rho[k]
                rq = aq[i] / aq[r]
                beta[i] = max(beta[i] - 2.0 * rq * tau + rq * rq * beta_r, 1e-12)
        beta[r] = max(beta_r / (aq[r] * aq[r]), 1e-12)
        _pivot_inverse(Binv, aq, r)
        leaves_at = 1 if delta[r] > 0.0 else 0
        if p >= 0:
            cstat[p] = leaves_at
            dc[p] = -tstep
        else:
            rstat[-p - 1] = leaves_at
            y[-p - 1] = -tstep
        basic[r] = q
        if q >= 0:
            cstat[q] = 2
            dc[q] = 0.0
            blo[r] = clo[q]
            bup[r] = cup[q]
        else:
            rstat[-q - 1] = 2
            y[-q - 1] = 0.0
            blo[r] = rlo[-q - 1]
            bup[r] = rup[-q - 1]
        ints[I_DIT] += 1
        ints[I_SINCE] += 1
        flags = (2.0 if bland else 0.0) + (8.0 if stage == 1 else 0.0)
        if ints[I_SINCE] >= every:
            if not _refactor(mem, cnt, side, n, nside, width, basic, Binv):
                return _TROUBLE
            ints[I_SINCE] = 0
            ints[I_REFAC] += 1
            _row_norms(Binv, beta)
            _dual_reset(n, nside, width, ncols, mem, cnt, side, work, clo, cup, cstat, rlo, rup, rstat, basic,
                        Binv, xB, y, dc, runs, ints, pars)
            flags += 4.0
        if tcap > 0:
            k = ints[I_TN]
            trace[k, 0] = 1.0
            trace[k, 1] = ints[I_PIT] + ints[I_DIT]
            trace[k, 2] = z
            trace[k, 3] = tstep
            trace[k, 4] = infeas
            trace[k, 5] = q
            trace[k, 6] = p
            trace[k, 7] = aq[r]
            trace[k, 8] = nc
            trace[k, 9] = flags
            trace[k, 10] = nflip
            trace[k, 11] = thp
            ints[I_TN] = k + 1


def _iterate(n, nside, width, ncols, mem, cnt, side, cost, clo, cup, cstat, rlo, rup, rstat, basic, Binv, xB, y,
             dc, work, beta, ray, cand, runs, ints, flts, pars, trace):
    """Run the iteration ``ints[I_MODE]`` names until it stops, handing over to the other when it asks.

    This loop is plain Python and the two iterations it calls are compiled. It runs once a solve and calls an
    iteration once, or once more for each hand-over, so compiling it saves nothing at run time; compiled, it
    linked both iterations into one more library, and the first solve on a machine (an empty numba cache) took
    11.2 s to compile against 9.2 s without it (three runs each, alternating, one thread)."""
    while True:
        if ints[I_MODE] == 0:
            code = _primal(n, nside, width, ncols, mem, cnt, side, cost, clo, cup, cstat, rlo, rup, rstat, basic,
                           Binv, xB, y, cand, ints, flts, pars, trace)
        else:
            code = _dual(n, nside, width, ncols, mem, cnt, side, cost, clo, cup, cstat, rlo, rup, rstat, basic, Binv,
                         xB, y, dc, work, beta, ray, runs, ints, flts, pars, trace)
        if code != _SWITCH:
            return code
        ints[I_SWITCH] += 1
        if ints[I_SWITCH] > MAX_SWITCHES:
            return _TROUBLE
        ints[I_MODE] = 1 - ints[I_MODE]
        ints[I_ENTRY] = 1


#: The compiled functions, by name: each is one Python function (numba's ``py_func``), and the tests run the engine
#: on those to check the compiled code against its source.
KERNELS = ("_dot", "_axpy_col", "_ftran", "_invert", "_border", "_inner", "_refactor", "_multipliers",
           "_basic_solution", "_objective", "_basic_bounds", "_dual_tolerance", "_boxmin", "_live_runs",
           "_lagrangian", "_close_side", "_append", "_fill", "_consistent", "_pivot_inverse", "_primal",
           "_wrong_sign", "_dual_reset", "_row_norms", "_sift_down", "_dual")


# --- the engine -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CoverLPResult:
    """One solve of a :class:`CoverLP`.

    ``status`` is ``"optimal"``; ``"infeasible"`` (``ray`` then holds row multipliers whose bound under zero costs
    is positive, a Farkas certificate); ``"cutoff"`` (the dual iteration's bound reached the cutoff); or
    ``"iteration_limit"`` (the limit was reached, or the dual iteration met a row it could not repair whose ray did
    not prove infeasibility past rounding).

    ``x`` is the point the solve stopped at, inside its boxes, and ``objective`` its cost; it satisfies the rows
    when the status is ``"optimal"``. ``pi`` (cover rows), ``sigma`` (count row, never negative) and ``mu`` (side
    rows, never negative on a row with no upper bound and never positive on one with no lower bound) are the
    multipliers, and ``bound`` the lower bound they give by weak duality, computed in floating point (infinite when
    the program is infeasible). ``iterations`` counts basis changes and bound changes of the entering variable,
    ``primal_iterations`` and ``dual_iterations`` its two parts. ``pricing_passes`` counts the passes over
    every column that refill the primal iteration's candidate list (the last of them is the one that found
    nothing to price; a step under Bland's rule scans the columns in order and is not counted);
    ``refactorizations`` the times the basis was inverted afresh. ``columns_scanned`` counts the columns the dual
    iteration's passes visited: one pass each time it starts or refactors (the reduced costs), three a step (the
    bound, the pivot row and the update), and one more for a perturbation, for the bound of the true costs at a
    step taken under a cutoff with the costs perturbed, and for a ray; a pass visits the columns whose bounds are
    not both zero. ``method`` is the iteration the solve began with and ``cold`` whether it began from the slack
    basis."""

    status: str
    x: np.ndarray
    pi: np.ndarray
    sigma: float
    mu: np.ndarray
    objective: float
    bound: float
    iterations: int
    primal_iterations: int
    dual_iterations: int
    refactorizations: int
    pricing_passes: int
    columns_scanned: int
    method: str
    cold: bool
    ray: Optional[np.ndarray] = None


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger,
    so the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)


def _var(code: float) -> str:
    code = int(code)
    return f"x{code}" if code >= 0 else f"r{-code - 1}"


def _real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise MlsynthConfigError(f"{name} must be a number; got {value!r}.")
    return float(value)


def _vector(values, size: int, name: str) -> np.ndarray:
    """``values`` as a float vector of ``size`` entries (a scalar is repeated)."""
    try:
        out = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MlsynthConfigError(f"{name} must be numbers; got {values!r}.") from exc
    if out.ndim == 0:
        out = np.full(size, float(out))
    if out.shape != (size,):
        raise MlsynthConfigError(f"{name} must have {size} entries; got shape {out.shape}.")
    return np.ascontiguousarray(out)


class CoverLP:
    """A cover linear program and its basis, kept across solves (see the module docstring for the method).

    ``rows`` is the number of units, each covered exactly once; ``count`` the right-hand side of the count row
    ``sum_j count_j x_j >= count``; ``width`` the most units a column covers. Columns are added with
    :meth:`add_columns`, side rows with :meth:`add_rows` and deleted with :meth:`delete_rows`; :meth:`set_bounds`
    and :meth:`set_count` change bounds; :meth:`solve` solves the program as it stands, from the basis the last
    solve ended at.

    With ``verbose`` (off by default) every iteration logs one INFO line through :mod:`logging` as it runs, and
    every solve one more; ``name`` starts each line.

    Raises :class:`MlsynthConfigError` when ``rows`` or ``width`` is not a positive integer, ``count`` is not a
    number or ``verbose`` is not a bool, and :class:`MlsynthDataError` when ``count`` is not finite."""

    def __init__(self, rows: int, count: float, width: int, *, verbose: bool = False, name: str = "cover LP"):
        for value, label in ((rows, "rows"), (width, "width")):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise MlsynthConfigError(f"{label} must be a positive integer; got {value!r}.")
        if not isinstance(verbose, (bool, np.bool_)):
            raise MlsynthConfigError(f"verbose must be a bool; got {verbose!r}.")
        if not isinstance(name, str):
            raise MlsynthConfigError(f"name must be a string; got {name!r}.")
        count = _real(count, "count")
        if not math.isfinite(count):
            raise MlsynthDataError(f"count must be finite; got {count!r}.")
        n = int(rows)
        self._n, self._width, self._nside, self._ncols = n, int(width), 0, 0
        self._verbose, self._name = bool(verbose), name
        ccap = FIRST_COLUMNS
        self._mem = np.full((ccap, self._width), -1, dtype=np.int64)
        self._cnt = np.zeros(ccap)
        self._side = np.zeros((ccap, FIRST_ROWS))
        self._cost = np.zeros(ccap)
        self._clo = np.zeros(ccap)
        self._cup = np.zeros(ccap)
        self._cstat = np.zeros(ccap, dtype=np.int8)
        self._dc = np.zeros(ccap)
        self._work = np.zeros(ccap)
        self._cand = np.zeros(max(ccap, CANDIDATES), dtype=np.int64)
        self._runs = np.zeros((ccap // 2 + 1, 2), dtype=np.uint64)       # the live runs of the solve in hand
        m = n + 1
        self._rlo = np.ones(m)
        self._rup = np.ones(m)
        self._rlo[n], self._rup[n] = count, np.inf
        self._sidemax = np.zeros(FIRST_ROWS)
        self._cmax = 0.0
        self._cntmax = 0.0
        self._ints = np.zeros(_NI, dtype=np.int64)
        self._flts = np.zeros(_NF)
        self._pars = np.zeros(_NP)
        self._batches = 0
        self._reset_basis()
        if self._verbose:
            _ensure_handler()

    # ---- state ------------------------------------------------------------------------------------------------

    def _reset_basis(self) -> None:
        """The slack basis: every row's logical basic, every column nonbasic at its lower bound."""
        m = self._n + 1 + self._nside
        self._rstat = np.full(m, 2, dtype=np.int8)
        self._basic = -(np.arange(m, dtype=np.int64) + 1)
        self._Binv = -np.eye(m)
        self._xB = np.zeros(m)
        self._y = np.zeros(m)
        self._beta = np.ones(m)
        self._ray = np.zeros(m)
        self._cstat[:] = 0
        self._ints[I_SINCE] = 0
        self._ints[I_NCAND] = 0
        self._primal_feasible = False
        self._dual_feasible = True

    @property
    def n_columns(self) -> int:
        """The number of columns."""
        return self._ncols

    @property
    def n_rows(self) -> int:
        """The number of rows: the cover rows, the count row and the side rows."""
        return self._n + 1 + self._nside

    @property
    def batches(self) -> int:
        """How many times the last solve handed iteration records to the log before it returned."""
        return self._batches

    def basis(self) -> tuple:
        """The basis the last solve stopped at: the basic variables by row position (a column ``j`` as ``j``, the
        logical of row ``i`` as ``-(i + 1)``), and the status of each column and of each row's logical (0 nonbasic
        at its lower bound, 1 at its upper, 2 basic)."""
        return self._basic.copy(), self._cstat[:self._ncols].copy(), self._rstat.copy()

    def _point(self) -> np.ndarray:
        nc = self._ncols
        x = np.where(self._cstat[:nc] == 1, self._cup[:nc], self._clo[:nc])
        structural = self._basic >= 0
        x[self._basic[structural]] = self._xB[structural]
        return np.clip(x, self._clo[:nc], self._cup[:nc])

    # ---- changes ----------------------------------------------------------------------------------------------

    def add_columns(self, members, cost, *, upper=None, count=None, side=None) -> None:
        """Append columns, nonbasic at zero. ``members`` is an integer array with a row for each column listing
        the units it covers, padded with ``-1`` to ``width`` entries; ``cost`` their costs; ``upper`` their upper
        bounds (one by default; the lower bound is zero); ``count`` their coefficients in the count row (one by
        default); ``side`` their coefficients in the side rows, one row of it for each side row (required once
        the program has side rows).

        Raises :class:`MlsynthConfigError` for a wrong shape or type and :class:`MlsynthDataError` for a unit that
        does not exist or is listed twice, a cost or coefficient that is not finite, or an upper bound that is
        negative or not finite. A refused call changes nothing."""
        try:
            members = np.asarray(members)
        except (TypeError, ValueError) as exc:  # pragma: no cover - numpy accepts any nested sequence
            raise MlsynthConfigError(f"members must be an integer array; got {members!r}.") from exc
        if members.ndim != 2 or members.shape[1] != self._width or members.dtype.kind not in "iu":
            raise MlsynthConfigError(f"members must be an integer array with {self._width} entries a column; got "
                                     f"shape {members.shape} and dtype {members.dtype}.")
        k = int(members.shape[0])
        cost = _vector(cost, k, "cost")
        upper = np.ones(k) if upper is None else _vector(upper, k, "upper")
        count = np.ones(k) if count is None else _vector(count, k, "count")
        if side is None:
            if self._nside and k:
                raise MlsynthConfigError(f"side is required: the program has {self._nside} side rows.")
            side = np.zeros((self._nside, k))
        else:
            try:
                side = np.asarray(side, dtype=float)
            except (TypeError, ValueError) as exc:
                raise MlsynthConfigError(f"side must be numbers; got {side!r}.") from exc
            if side.shape != (self._nside, k):
                raise MlsynthConfigError(f"side must have shape ({self._nside}, {k}); got {side.shape}.")
        if not np.all(np.isfinite(cost)):
            raise MlsynthDataError("cost must be finite.")
        if not np.all(np.isfinite(upper)) or np.any(upper < 0):
            raise MlsynthDataError("upper must be finite and not negative.")
        if not np.all(np.isfinite(count)):
            raise MlsynthDataError("count coefficients must be finite.")
        if not np.all(np.isfinite(side)):
            raise MlsynthDataError("side coefficients must be finite.")
        if k == 0:
            return
        a, b = self._ncols, self._ncols + k
        self._reserve_columns(b)
        code = _append(np.ascontiguousarray(members, dtype=np.int64), self._n, self._width, self._mem, a)
        if code:
            self._mem[a:b] = -1
            raise MlsynthDataError("members lists a unit outside 0..rows-1." if code == 1
                                   else "members lists a unit twice in one column.")
        self._cnt[a:b] = count
        self._side[a:b, :self._nside] = side.T
        self._cost[a:b] = cost
        self._clo[a:b] = 0.0
        self._cup[a:b] = upper
        self._cstat[a:b] = 0
        nc = int(self._ints[I_NCAND])
        self._cand[nc:nc + k] = np.arange(a, b)
        self._ints[I_NCAND] = nc + k
        self._cmax = max(self._cmax, float(np.abs(cost).max()))
        self._cntmax = max(self._cntmax, float(np.abs(count).max()))
        if self._nside:
            np.maximum(self._sidemax[:self._nside], np.abs(side).max(axis=1), out=self._sidemax[:self._nside])
        self._ncols = b

    def _reserve_columns(self, need: int) -> None:
        cap = self._cost.shape[0]
        if need <= cap:
            return
        while cap < need:
            cap *= 2
        nc = self._ncols

        def grown(old, fill=0):
            new = np.full((cap,) + old.shape[1:], fill, dtype=old.dtype)
            new[:nc] = old[:nc]
            return new

        self._mem = grown(self._mem, -1)
        self._cnt, self._side, self._cost = grown(self._cnt), grown(self._side), grown(self._cost)
        self._clo, self._cup, self._cstat = grown(self._clo), grown(self._cup), grown(self._cstat)
        self._dc, self._work = grown(self._dc), grown(self._work)
        cand = np.zeros(max(cap, CANDIDATES), dtype=np.int64)
        cand[:self._ints[I_NCAND]] = self._cand[:self._ints[I_NCAND]]
        self._cand = cand
        self._runs = np.zeros((cap // 2 + 1, 2), dtype=np.uint64)       # nothing to carry: read afresh each solve

    def add_rows(self, coef, lower, upper) -> None:
        """Append side rows ``lower <= coef @ x <= upper``, one row of ``coef`` for each, with a coefficient for
        every column the program has. A bound may be infinite on one side. Each new row's logical enters the
        basis, so a basis that was optimal stays dual feasible and the next solve is a dual one.

        Raises :class:`MlsynthConfigError` for a wrong shape or type and :class:`MlsynthDataError` for a
        coefficient that is not finite, a ``lower`` above its ``upper``, a bound that is not a number, or a row
        with no bound at all. A refused call changes nothing."""
        try:
            coef = np.asarray(coef, dtype=float)
        except (TypeError, ValueError) as exc:
            raise MlsynthConfigError(f"coef must be numbers; got {coef!r}.") from exc
        if coef.ndim == 1:
            coef = coef[None, :]
        if coef.ndim != 2 or coef.shape[1] != self._ncols:
            raise MlsynthConfigError(f"coef must have a coefficient for each of the {self._ncols} columns; got "
                                     f"shape {coef.shape}.")
        k = int(coef.shape[0])
        lower, upper = _vector(lower, k, "lower"), _vector(upper, k, "upper")
        if not np.all(np.isfinite(coef)):
            raise MlsynthDataError("coef must be finite.")
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
            raise MlsynthDataError("each row needs lower <= upper, and neither may be NaN.")
        if np.any(np.isinf(lower) & np.isinf(upper)) or np.any(lower == np.inf) or np.any(upper == -np.inf):
            raise MlsynthDataError("each row needs a finite lower or a finite upper bound.")
        if k == 0:
            return
        t0, t1, nc, m0 = self._nside, self._nside + k, self._ncols, self._n + 1 + self._nside
        if t1 > self._side.shape[1]:
            cap = self._side.shape[1]
            while cap < t1:
                cap *= 2
            side = np.zeros((self._side.shape[0], cap))
            side[:, :t0] = self._side[:, :t0]
            self._side = side
            sidemax = np.zeros(cap)
            sidemax[:t0] = self._sidemax[:t0]
            self._sidemax = sidemax
        self._side[:nc, t0:t1] = coef.T
        self._sidemax[t0:t1] = np.abs(coef).max(axis=1) if nc else 0.0
        # Border the inverse: the new logicals are basic, and the new rows of the inverse are a_B B^-1.
        on_basis = np.zeros((k, m0))
        structural = self._basic >= 0
        on_basis[:, structural] = coef[:, self._basic[structural]]
        Binv = np.zeros((m0 + k, m0 + k))
        Binv[:m0, :m0] = self._Binv
        _border(on_basis, self._Binv, Binv)
        Binv[m0:, m0:] = -np.eye(k)
        self._Binv = Binv
        self._basic = np.concatenate([self._basic, -(m0 + np.arange(k, dtype=np.int64)) - 1])
        self._rlo = np.concatenate([self._rlo, lower])
        self._rup = np.concatenate([self._rup, upper])
        self._rstat = np.concatenate([self._rstat, np.full(k, 2, dtype=np.int8)])
        self._xB = np.concatenate([self._xB, np.zeros(k)])
        self._y = np.concatenate([self._y, np.zeros(k)])
        self._beta = np.ones(m0 + k)
        self._ray = np.zeros(m0 + k)
        self._nside = t1
        self._primal_feasible = False

    def delete_rows(self, rows) -> None:
        """Delete side rows whose logicals are basic. ``rows`` names them by position among the side rows as they
        stand (``0`` is the first one added that is still there; the rows after a deleted one move down), each
        once. A row can go whenever its logical is basic, which :meth:`basis` shows as status 2; a row that is
        slack at the point the last solve returned is one of them. The point, the multipliers and the reduced
        costs of what remains are those of before, so the basis stays as feasible as it was on both sides: after
        an optimal solve, the next one takes no iteration.

        The reason is the shape of the basis. With the deleted row and its logical's basis position moved last,
        the basis matrix is ``[[B', 0], [b, -1]]``: the logical's column is minus a unit vector on that row, and
        ``B'`` is the basis of the program without the row. Its inverse is ``[[B'^-1, 0], [b B'^-1, -1]]``, as
        multiplying the two shows, so ``B'^-1`` is the inverse held with that position's row and that row's
        column removed: the bordering of :meth:`add_rows` undone, with no entry recomputed. A basic logical has a
        zero multiplier, so no reduced cost moves, and the basic values that remain solve the equations they
        solved before. For a row that is slack at an optimum this is the theorem that dropping a constraint
        inactive at an optimal solution leaves that solution optimal (Pan, Linear Programming Computation, 2nd
        ed., Springer 2023, Definition 5.3.3 and Theorem 5.3.6, p. 128, and section 7.3.3, p. 182); the condition
        used here, a basic logical, holds for every such row and at any basis, optimal or not.

        Raises :class:`MlsynthConfigError` when ``rows`` is not a list of distinct positions of side rows, or
        names a row whose logical is not basic. A refused call changes nothing."""
        try:
            rows = np.atleast_1d(np.asarray(rows))
        except (TypeError, ValueError) as exc:               # a ragged nested list, which numpy will not shape
            raise MlsynthConfigError(f"rows must be a list of integers; got {rows!r}.") from exc
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise MlsynthConfigError(f"rows must be a list of integers; got {rows!r}.")
        if rows.size == 0:
            return
        n, t0, m0 = self._n, self._nside, self.n_rows
        if np.any(rows < 0) or np.any(rows >= t0):
            raise MlsynthConfigError(f"rows must be positions among the {t0} side rows, from 0; got {rows!r}.")
        rows = rows.astype(np.int64)
        keep_side = np.ones(t0, dtype=np.bool_)
        keep_side[rows] = False
        t1 = int(keep_side.sum())
        if t0 - t1 != rows.size:
            raise MlsynthConfigError(f"rows lists a side row twice; got {rows!r}.")
        pressed = rows[self._rstat[n + 1 + rows] != 2]
        if pressed.size:
            raise MlsynthConfigError(f"rows may name only side rows whose logical is basic; side row "
                                     f"{int(pressed[0])} is not.")
        keep_row = np.ones(m0, dtype=np.bool_)
        keep_row[n + 1:] = keep_side
        logical = self._basic < 0
        keep_pos = np.ones(m0, dtype=np.bool_)
        keep_pos[logical] = keep_row[-self._basic[logical] - 1]
        self._Binv = np.ascontiguousarray(self._Binv[keep_pos][:, keep_row])
        basic = self._basic[keep_pos]
        logical = basic < 0
        row = -basic[logical] - 1
        basic[logical] = -(row - np.cumsum(~keep_row)[row]) - 1    # numbered lower by the deleted rows before it
        self._basic = basic
        self._xB = self._xB[keep_pos]
        self._y, self._rlo, self._rup = self._y[keep_row], self._rlo[keep_row], self._rup[keep_row]
        self._rstat = self._rstat[keep_row]
        self._beta = np.ones(m0 - rows.size)
        self._ray = np.zeros(m0 - rows.size)
        _close_side(self._side, self._ncols, t0, keep_side)
        self._sidemax[:t1] = self._sidemax[:t0][keep_side]
        self._sidemax[t1:t0] = 0.0
        self._nside = t1

    def set_bounds(self, columns, lower, upper) -> None:
        """Set the bounds of ``columns`` to ``[lower, upper]``, finite, as a branch does. The reduced costs are
        unchanged, so the next solve is a dual one.

        Raises :class:`MlsynthConfigError` for a column that does not exist or a wrong shape, and
        :class:`MlsynthDataError` for bounds that are not finite or a ``lower`` above its ``upper``."""
        try:
            columns = np.atleast_1d(np.asarray(columns))
        except (TypeError, ValueError) as exc:               # a ragged nested list, which numpy will not shape
            raise MlsynthConfigError(f"columns must be integers; got {columns!r}.") from exc
        if columns.ndim != 1 or (columns.size and columns.dtype.kind not in "iu") or \
                np.any(columns < 0) or np.any(columns >= self._ncols):
            raise MlsynthConfigError(f"columns must be integers in 0..{self._ncols - 1}; got {columns!r}.")
        lower, upper = _vector(lower, columns.size, "lower"), _vector(upper, columns.size, "upper")
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(lower > upper):
            raise MlsynthDataError("bounds must be finite with lower <= upper.")
        if columns.size == 0:
            return
        columns = columns.astype(np.int64)
        self._clo[columns] = lower
        self._cup[columns] = upper
        self._primal_feasible = False

    def set_count(self, count: float) -> None:
        """Set the right-hand side of the count row. The next solve is a dual one.

        Raises :class:`MlsynthConfigError` when ``count`` is not a number and :class:`MlsynthDataError` when it is
        not finite."""
        count = _real(count, "count")
        if not math.isfinite(count):
            raise MlsynthDataError(f"count must be finite; got {count!r}.")
        self._rlo[self._n] = count
        self._primal_feasible = False

    # ---- solve ------------------------------------------------------------------------------------------------

    def _run(self, trace: np.ndarray) -> int:
        return int(_iterate(self._n, self._nside, self._width, self._ncols, self._mem, self._cnt, self._side,
                            self._cost, self._clo, self._cup, self._cstat, self._rlo, self._rup, self._rstat,
                            self._basic, self._Binv, self._xB, self._y, self._dc, self._work, self._beta, self._ray,
                            self._cand, self._runs, self._ints, self._flts, self._pars, trace))

    def _log(self, trace: np.ndarray) -> None:
        for k in range(int(self._ints[I_TN])):
            rec = trace[k]
            flags = int(rec[9])
            notes = "".join(text for bit, text in ((1, " bound change"), (2, " bland"), (4, " refactored"),
                                                   (8, " perturbed")) if flags & bit)
            if rec[0] == 0.0:
                logger.info("%s: primal it %d obj %.12g step %.4g d %.4g in %s out %s pivot %.4g list %d%s",
                            self._name, int(rec[1]), rec[2], rec[3], rec[4], _var(rec[5]), _var(rec[6]), rec[7],
                            int(rec[8]), notes)
            else:
                logger.info("%s: dual it %d bound %.12g step %.4g infeasibility %.4g in %s out %s pivot %.4g "
                            "breakpoints %d flips %d primal step %.4g%s", self._name, int(rec[1]), rec[2], rec[3],
                            rec[4], _var(rec[5]), _var(rec[6]), rec[7], int(rec[8]), int(rec[10]), rec[11], notes)
        self._ints[I_TN] = 0

    def solve(self, *, cutoff: Optional[float] = None, max_iterations: Optional[int] = None) -> CoverLPResult:
        """Solve the program as it stands, from the basis the last solve ended at: by the primal iteration when
        that basis is still primal feasible (only columns were added since), by the dual iteration when it is
        still dual feasible (rows were added, or bounds or the count changed), and from the slack basis by the
        dual iteration otherwise.

        ``max_iterations`` stops the solve after that many iterations (None: ``100 * (rows + columns) + 1000``, a
        cap on a solve that should never reach it); the next call goes on from where it stopped, or from the
        slack basis when a dual solve stopped while its costs were perturbed. ``cutoff`` stops
        a dual solve as soon as its bound reaches it, as a branch whose bound reaches the incumbent needs no
        optimum (the dual objective does not decrease: Pan, Linear Programming Computation, 2nd ed., Lemma 8.3.4,
        p. 216); the primal iteration ignores it, since its objective is no lower bound.

        Raises :class:`MlsynthConfigError` for a negative or non-integer ``max_iterations`` or a ``cutoff`` that
        is not a number, and :class:`MlsynthEstimationError` if the basis is singular to rounding even from the
        slack basis."""
        if max_iterations is not None and (isinstance(max_iterations, bool) or
                                           not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0):
            raise MlsynthConfigError(f"max_iterations must be a non-negative integer or None; got "
                                     f"{max_iterations!r}.")
        if cutoff is not None:
            cutoff = _real(cutoff, "cutoff")
            if math.isnan(cutoff):
                raise MlsynthConfigError("cutoff must be a number or None; got NaN.")
        m, nc = self.n_rows, self._ncols
        ints, pars = self._ints, self._pars
        cold = not (self._primal_feasible or self._dual_feasible)
        if cold:
            self._reset_basis()
        cold = cold or bool(not self._primal_feasible and ints[I_SINCE] == 0 and np.all(self._basic < 0))
        ints[I_MODE] = 0 if self._primal_feasible else 1
        method = "primal" if self._primal_feasible else "dual"
        ints[I_ENTRY] = 1
        ints[I_PIT] = ints[I_DIT] = ints[I_REFAC] = ints[I_TN] = ints[I_SWITCH] = ints[I_FULL] = ints[I_SCAN] = 0
        ints[I_NRUN] = -1                         # the live runs are not read yet: the dual iteration reads them
        ints[I_LIMIT] = 100 * (m + nc) + 1000 if max_iterations is None else int(max_iterations)
        ints[I_EVERY], ints[I_STALL], ints[I_K] = REFACTOR_EVERY, STALL_AFTER, CANDIDATES
        ints[I_USECUT] = cutoff is not None
        pars[P_PTOL], pars[P_PREL], pars[P_DTOL], pars[P_DREL] = PRIMAL_TOL, PRIMAL_REL_TOL, DUAL_TOL, DUAL_REL_TOL
        pars[P_PIV], pars[P_TIE], pars[P_DEGEN] = PIVOT_TOL, RATIO_TIE, DEGENERATE_STEP
        pars[P_PABS], pars[P_PRELC], pars[P_MARGIN] = PERTURB_ABS, PERTURB_REL, INFEASIBILITY_MARGIN
        pars[P_CMAX] = self._cmax
        pars[P_COLNORM] = self._width + self._cntmax + float(self._sidemax[:self._nside].sum())
        pars[P_CUTOFF] = 0.0 if cutoff is None else cutoff
        if self._cand.shape[0] < CANDIDATES:
            self._cand = np.concatenate([self._cand, np.zeros(CANDIDATES - self._cand.shape[0], dtype=np.int64)])
        trace = np.zeros((TRACE_ROWS if self._verbose else 0, TRACE_COLS))
        self._batches = 0
        restarted = False
        while True:
            code = self._run(trace)
            if code == _TRACE:
                self._batches += 1
                self._log(trace)
                continue
            if code == _TROUBLE:
                # A basis singular to rounding, or numbers that left the method's invariants: once, from the slack
                # basis, whose inverse is exact.
                if restarted:
                    raise MlsynthEstimationError(
                        f"{self._name}: the basis is singular to rounding even from the slack basis "
                        f"({m} rows, {nc} columns).")
                restarted, cold = True, True
                self._reset_basis()
                ints[I_MODE], ints[I_ENTRY] = 1, 1
                continue
            break
        if self._verbose:
            self._log(trace)
        dual_stop = ints[I_MODE] == 1
        true_costs = ints[I_STAGE] == 0 or not dual_stop
        if code == _OPTIMAL:
            self._primal_feasible = self._dual_feasible = True
        elif dual_stop:
            self._primal_feasible, self._dual_feasible = False, bool(true_costs)
        else:
            self._primal_feasible, self._dual_feasible = True, False
        status = {_OPTIMAL: "optimal", _LIMIT: "iteration_limit", _INFEASIBLE: "infeasible", _CUTOFF: "cutoff",
                  _UNPROVEN: "iteration_limit"}[code]
        x = self._point()
        y = self._y.copy()
        runs = self._runs
        infeasible = status == "infeasible"
        # One call zeroes in ``y`` the multipliers no bound can carry and sums the bound, over the runs the dual
        # iteration read, or over every column (-1) when it did not run. An infeasible program has no sum to make.
        bound = float(_lagrangian(self._mem, self._cnt, self._side, self._n, self._nside, self._width, nc, runs,
                                  0 if infeasible else int(ints[I_NRUN]), self._cost, self._clo, self._cup,
                                  self._rlo, self._rup, y))
        if infeasible:
            bound = np.inf
        n = self._n
        result = CoverLPResult(
            status=status, x=x, pi=y[:n].copy(), sigma=float(y[n]), mu=y[n + 1:].copy(),
            objective=float(_inner(self._cost, x, nc)), bound=bound, iterations=int(ints[I_PIT] + ints[I_DIT]),
            primal_iterations=int(ints[I_PIT]), dual_iterations=int(ints[I_DIT]),
            refactorizations=int(ints[I_REFAC]), pricing_passes=int(ints[I_FULL]),
            columns_scanned=int(ints[I_SCAN]), method=method, cold=bool(cold),
            ray=self._ray.copy() if status == "infeasible" else None)
        if self._verbose:
            # The live count is the dual iteration's when it ran, and read for the line when it did not.
            nlive = int(ints[I_NLIVE]) if ints[I_NRUN] >= 0 else int(_live_runs(nc, self._clo, self._cup, runs)[1])
            logger.info("%s: solve %s from a %s basis by the %s method: objective %.12g, bound %.12g, %d primal and "
                        "%d dual steps, %d refactorizations, %d full pricing passes, %d rows, %d columns, %d live, "
                        "%d dual column visits",
                        self._name, status, "slack" if cold else "kept", method, result.objective, bound,
                        result.primal_iterations, result.dual_iterations, result.refactorizations,
                        result.pricing_passes, m, nc, nlive, result.columns_scanned)
        return result
