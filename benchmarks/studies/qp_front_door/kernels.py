"""The compiled half of the front door: the certificate, the uniqueness verdict
and the projected gradient. The active set is ``mlsynth.utils.solvers.fastqp``.
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit, objmode

EPS = float(np.finfo(float).eps)
#: Uniqueness verdicts.
UNKNOWN, UNIQUE, FACE = 0, 1, 2
#: What a solver is asked to log: nothing, rows, or rows and a line as each ends.
OFF, ROWS, LIVE = 0, 1, 2


@njit(cache=True)
def bound(D, w):
    """The objective, its gradient, the gap and the gap's rounding at ``w``.

    A convex function lies above its tangent, so for every feasible ``y``,
    ``f(y) >= f(w) + g'(y - w)``. The right side is smallest at a vertex, which
    gives ``best >= f(w) - (g'w - min g)``. The bracket is the gap; it holds at
    any feasible ``w``. ``rounding`` is the standard bound on the inner products
    that form it.
    """
    m, n = D.shape
    r = np.dot(D, w)
    g = 2.0 * np.dot(D.T, r)
    gap = max(0.0, np.dot(g, w) - g.min())
    size = np.zeros(n)
    for i in range(m):
        row = 0.0
        for j in range(n):
            row += abs(D[i, j]) * w[j]
        for j in range(n):
            size[j] += abs(D[i, j]) * row
    return np.dot(r, r), g, gap, 8.0 * (m + n + 4) * EPS * size.max()


@njit(cache=True)
def _block(D, columns):
    out = np.empty((D.shape[0], columns.size))
    for k in range(columns.size):
        out[:, k] = D[:, columns[k]]
    return out


@njit(cache=True)
def _flat(M):
    """Flat directions of a block on the sum-to-zero plane, and its condition."""
    m, n = M.shape
    if n == 1:
        return 0, 1.0
    F = np.empty((m, n - 1))
    for k in range(n - 1):
        F[:, k] = M[:, k] - M[:, n - 1]
    s = np.linalg.svd(F, False)[1]
    cut = max(m, n) * EPS * max(s[0], np.abs(M).max())
    rank = 0
    for x in s:
        rank += x > cut
    return n - 1 - rank, (s[0] / s[rank - 1] if rank else 1.0)


@njit(cache=True)
def _one_can_enter(M, w):
    """Whether a zero weight's column is one the support copies. Enough for a
    face, not needed for one; the other cases read ``unknown``."""
    m = M.shape[0]
    on = np.flatnonzero(w > 0)
    P = np.ones((m + 1, on.size))
    P[:m] = _block(M, on)
    q = np.ones(m + 1)
    for j in np.flatnonzero(w == 0):
        q[:m] = M[:, j]
        v = np.linalg.lstsq(P, q)[0]
        if np.linalg.norm(np.dot(P, v) - q) <= 1e-12 * np.linalg.norm(q):
            return True
    return False


@njit(cache=True)
def judge(B, D, w, share):
    """Everything the record says about ``w``, from the data and ``w`` alone.

    Two minimisers have the same fit ``D w``: were the fits different, the point
    halfway would do better. So they share one gradient, and both put weight
    only where the price is zero. Their difference then sums to zero, lives on
    those columns, and is sent to zero by ``D``. No such direction: unique. One
    that lives on the support alone can be followed both ways: a face.
    """
    m, n = D.shape
    f, g, gap, rounding = bound(D, w)
    certified = gap <= share * f + rounding
    price = g - np.dot(g, w)
    on = np.flatnonzero(w > 0)
    M = _block(D, on)
    flat, condition = _flat(M)
    verdict = UNKNOWN
    if certified:
        zero = np.zeros(n, dtype=np.bool_)
        for j in range(n):
            size = 2.0 * np.sqrt((D[:, j] ** 2).sum() * f)
            zero[j] = w[j] > 0 or price[j] <= 1e-9 * size + rounding
        wide = np.flatnonzero(zero)
        free = flat
        if wide.size > on.size:
            M = _block(D, wide)
            free = _flat(M)[0]
        if free == 0:
            verdict = UNIQUE
        elif free == flat or _one_can_enter(M, w[wide]):
            verdict, flat = FACE, free
    price[on] = 0.0
    big = np.abs(B)
    return (f, gap, rounding, certified, price, verdict, flat, condition,
            np.linalg.matrix_rank(B), big.max(), big.min())


@njit(cache=True)
def _project(v):
    """The nearest point of the simplex, by sorting."""
    u = np.sort(v)[::-1]
    total, level = 0.0, 0.0
    for k in range(v.size):
        total += u[k]
        c = (total - 1.0) / (k + 1)
        if u[k] > c:
            level = c
    return np.maximum(v - level, 0.0)


@njit(cache=True)
def projected_gradient(D, max_iter, share, patience, log):
    """Accelerated projected gradient, stopped by the gap, or, with a positive
    ``patience``, once the support has held that many iterations: the form that
    seeds the active set. Rows hold a clock reading, the step, the momentum, the
    distance moved, the support's size, the objective and the gap.
    """
    n = D.shape[1]
    top = np.linalg.norm(D, 2) ** 2
    step = 1.0 / (2.0 * top) if top > 0.0 else 1.0
    w = np.full(n, 1.0 / n)
    y, t, held = w, 1.0, 0
    rows = np.zeros((max_iter + 1 if log else 1, 7))
    for it in range(1, max_iter + 1):
        new = _project(y - step * 2.0 * np.dot(D.T, np.dot(D, y)))
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        momentum = (t - 1.0) / t_new
        y = new + momentum * (new - w)
        same = ((new > 0) == (w > 0)).all() and (new == 0).any()
        held = held + 1 if same else 0
        moved = np.linalg.norm(new - w)
        w, t = new, t_new
        if patience > 0:
            if held >= patience:
                return w, it, True, rows
            continue
        r = np.dot(D, w)
        g = 2.0 * np.dot(D.T, r)
        f, gap = np.dot(r, r), max(0.0, np.dot(g, w) - g.min())
        if log:
            row = rows[it]
            row[1:] = np.array([step, momentum, moved, float((w > 0).sum()), f, gap])
            with objmode():
                _tell(log, it, row, rows)
        if gap <= 0.5 * share * f:
            return w, it, True, rows
    return w, max_iter, False, rows


def _tell(log, it, row, rows):
    """A row's clock reading (the first fills row 0, the start), and its line."""
    row[0] = time.perf_counter()
    if it == 1:
        rows[0, 0] = row[0]
    if log == LIVE:
        from benchmarks.studies.qp_front_door import front_door
        front_door.logger.info(
            "iter %5d  step %.3g  momentum %.3f  moved %.3e  support %d  objective %.10g  "
            "gap %.3e  %.4fs", it, *row[1:4], int(row[4]), row[5], row[6], row[0] - rows[0, 0])
