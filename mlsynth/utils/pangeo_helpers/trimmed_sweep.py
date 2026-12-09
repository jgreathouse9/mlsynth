"""Trimmed Match's estimates, standard errors and intervals for every trim count in one compiled sweep.

Chen and Au ("Robust causal inference for incremental return on ad spend with randomized paired geo experiments",
Ann. Appl. Stat. 16(1) (2022) 1-20) estimate the iROAS theta from per-pair differences (Y_i, X_i) as a root of the
trimmed sum of the residuals e_i(theta) = Y_i - theta X_i (eq. 5.2), choosing among roots by D (eq. 5.3, 5.4), and
report the hull of the thetas whose studentized trimmed mean T satisfies |T| <= c (eq. 5.7). Their Lemma 2: the
residuals' order changes only where two of them cross, at theta_ij = (Y_j - Y_i) / (X_j - X_i), so between crossings
the trimmed sum is linear in theta and |T| <= c is one quadratic inequality.

:func:`sweep` walks theta from -inf to +inf through the crossings in increasing order (sorted once,
:func:`_radix_argsort`), keeping the residuals in order by swapping adjacent pairs, as google/trimmed_match's C++
core does. A pair is swapped at its crossing when it is adjacent there; a pair kept apart at its crossing by pairs
whose computed crossings rounded later is swapped the moment it becomes adjacent (the kinetic sorted list of Basch,
Guibas and Hershberger, J. Algorithms 31 (1999) 1-28, with each event time clamped to the present), so the order is
always reached through adjacent transpositions and every pair crosses at most once, x ascending to x descending.

For trim m only four ranks matter: a swap across rank m - 1 or n - m - 1 changes the body (ranks m .. n - m - 1),
and one at rank m or n - m - 2 also changes a winsorizing end. Each such swap closes trim m's segment, the theta
range over which its body and ends were fixed, in O(1): the body's sums are carried as running sums and updated by
the two residuals that traded places. A closed segment is screened with rigorous rounding bounds (Rump, "Verification
methods: rigorous results using floating-point arithmetic", Acta Numerica 19 (2010) 287-449, Theorem 2.1 and
eqs. 2.3-2.4; Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM, 2002, Lemma 3.1). Only a
segment the screen cannot decide is recomputed from the current order: the body's sums directly, the winsorized
moments in two passes about their mean, never the one-pass sum(w^2) - sum(w)^2 / n (Chan, Golub and LeVeque, Amer.
Statist. 37 (1983) 241-247), and the body's spend by an error-free sum (Shewchuk, Discrete Comput. Geom. 18 (1997)
305-363) when its float sum cannot decide whether it is zero. A candidate root is evaluated where it is found, from
the segment's order, which an insertion pass turns into the residuals' stable order at the candidate in O(n).

Four cases sit beside a segment's root. A crossing within twice the verification band of the root is evaluated
as a candidate, since the trimmed sum can verify there while the root itself lies just past the segment's end. A
body whose responses and spends both sum to zero is flat, D's candidates on it are the stretch's finite ends and
the points inside it where a pair of ranks k and n - 1 - k sums to zero (the kinks of D), and while a trim stays flat
every swap inside it ends one stretch and starts the next. Crossings that round to one theta can leave a body that
exists only between them, a sliver, whose candidate is that theta. And the data are scaled to unit size by powers of
two before the sweep, which leaves every comparison unchanged and maps each theta back by one exact multiplication,
so the decisions do not depend on the data's magnitude and the moments neither overflow nor underflow.

The running sums are a screen only; every number returned comes from a direct computation on the segment's order.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - the suite runs with numba installed
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

#: Compiled code is cached on disk only under this module name (see :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.trimmed_sweep"
_CACHE = __name__ == CANONICAL_NAME

U = 2.0 ** -53
#: The allowance for a product's underflow (Rump 2010, eq. 2.3): the least normal double, which exceeds the least
#: subnormal 2^-1074 that suffices, so every bound stays valid, and keeps the screens' arithmetic off the
#: processor's subnormal path, which costs a fifth of a fit at 87 pairs.
ETA = 2.0 ** -1022
#: A root within this of a segment's end, relative to the end's size, belongs to the segment: rounding of the end.
INSIDE_TOL = 1e-10
#: A candidate is a root where the trimmed sum is within this of the untrimmed terms' size (eq. 5.2).
VERIFY_TOL = 1e-8
#: Two values of D within this of the untrimmed terms' mean size are a tie, broken to the smaller root (eq. 5.4).
D_TIE = 1e-9
#: Columns of the running sums per trim: body sums of Y, X, |Y|, |X|; of the centred dY, dX, dY^2, dX dY, dX^2;
#: and the magnitudes added into each centred sum.
RUN_WIDTH = 14


@njit(cache=_CACHE)
def _gamma(j):
    """gamma_j = j u / (1 - j u) (Higham, Lemma 3.1), rounded up by its own four roundings."""
    g = j * U
    return g / (1.0 - g) * (1.0 + 4.0 * U)


@njit(cache=_CACHE)
def _radix_argsort(v):
    """The stable order of v, -0.0 before 0.0: a least-significant-digit radix sort on the doubles' bits, 11
    bits a pass. Flipping a negative's bits and setting a positive's sign bit makes the unsigned order the
    numeric one; a pass whose digit every key shares is skipped, since it would only copy the order."""
    n = v.size
    keys = v.view(np.uint64).copy()
    top = np.uint64(1) << np.uint64(63)
    for i in range(n):
        k = keys[i]
        keys[i] = ~k if k & top else k | top
    idx = np.arange(n)
    tmp = np.empty(n, np.int64)
    cnt = np.empty(2049, np.int64)
    mask = np.uint64(2047)
    for shift in range(0, 66, 11):
        sh = np.uint64(shift)
        cnt[:] = 0
        for i in range(n):
            cnt[((keys[idx[i]] >> sh) & mask) + 1] += 1
        if n == 0 or cnt[1:].max() == n:
            continue
        for d in range(2048):
            cnt[d + 1] += cnt[d]
        for i in range(n):
            d = (keys[idx[i]] >> sh) & mask
            tmp[cnt[d]] = idx[i]
            cnt[d] += 1
        idx, tmp = tmp, idx
    return idx


@njit(cache=_CACHE)
def _fsum_sign_body(v, order, m):
    """The sum of v over ranks m .. n - m - 1 from Shewchuk's non-overlapping partials (as ``math.fsum``):
    exactly zero when the exact sum is, and of the exact sum's sign otherwise."""
    n = order.size
    parts = np.empty(n + 2)
    count = 0
    for j in range(m, n - m):
        z = v[order[j]]
        i = 0
        for q in range(count):
            w = parts[q]
            if abs(z) < abs(w):
                z, w = w, z
            hi = z + w
            lo = w - (hi - z)
            if lo != 0.0:
                parts[i] = lo
                i += 1
            z = hi
        parts[i] = z
        count = i + 1
    t = 0.0
    for q in range(count):
        t += parts[q]
    return t


@njit(cache=_CACHE)
def _hull(qa, qb, qc, lo, hi):
    """The least and greatest t in [lo, hi] with qa t^2 - 2 qb t + qc >= 0; (inf, -inf) when there is none.

    The roots are taken as u / qa and qc / u, u = qb + sign(qb) sqrt(qb^2 - qa qc), which never subtracts
    numbers of like size (Higham, section 1.8)."""
    disc = qb * qb - qa * qc
    s = np.sqrt(disc) if disc > 0 else 0.0
    u = qb + s if qb >= 0 else qb - s
    ra = u / qa if qa != 0 else np.nan
    rb = qc / u if u != 0 else ra
    r1 = min(ra, rb)
    r2 = max(ra, rb)
    p1 = np.nan
    q1 = np.nan
    p2 = np.nan
    q2 = np.nan
    if qa > 0:
        if disc < 0:
            p1 = -np.inf
            q1 = np.inf
        else:
            p1 = -np.inf
            q1 = r1
            p2 = r2
            q2 = np.inf
    elif qa < 0:
        if disc >= 0:
            p1 = r1
            q1 = r2
    elif qb == 0:
        if qc >= 0:
            p1 = -np.inf
            q1 = np.inf
    elif qb > 0:
        p1 = -np.inf
        q1 = qc / (2.0 * qb)
    else:
        p1 = qc / (2.0 * qb)
        q1 = np.inf
    least = np.inf
    most = -np.inf
    if not np.isnan(p1):
        a = max(p1, lo)
        b = min(q1, hi)
        if a <= b:
            least = min(least, a)
            most = max(most, b)
    if not np.isnan(p2):
        a = max(p2, lo)
        b = min(q2, hi)
        if a <= b:
            least = min(least, a)
            most = max(most, b)
    return least, most


#: The splitter of Dekker's Split for doubles, 2^27 + 1 (Rump 2010, Algorithm 10.3).
_SPLITTER = 134217729.0


@njit(cache=_CACHE, inline="always")
def _two_product(a, b):
    """(p, e) with p = fl(a b) and p + e = a b exactly: the rounding error of a product is itself a double
    (Rump 2010, eq. 3.1), recovered here from the halves of Dekker's Split (Rump 2010, Algorithm 10.3), whose
    products are exact, when no product underflows and |a|, |b| stay below 2^996."""
    p = a * b
    t = _SPLITTER * a
    ah = t - (t - a)
    al = a - ah
    t = _SPLITTER * b
    bh = t - (t - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


@njit(cache=_CACHE)
def _grow(parts, count, z):
    """Add z to the non-overlapping partials parts[:count], exactly, as :func:`_fsum_sign_body` and
    ``math.fsum`` keep them (Shewchuk 1997); returns the new count, at most count + 1."""
    i = 0
    for q in range(count):
        w = parts[q]
        if abs(z) < abs(w):
            z, w = w, z
        hi = z + w
        lo = w - (hi - z)
        if lo != 0.0:
            parts[i] = lo
            i += 1
        z = hi
    parts[i] = z
    return i + 1


@njit(cache=_CACHE)
def _exact_q(a, b, order, m, c):
    """H S_ab - B_a B_b of (5.7)'s quadratic, of the exact value's sign, exactly zero when it is, and within a
    few units in the last place of it otherwise: S_ab = sum (w_a - mean w_a)(w_b - mean w_b) over the n
    winsorized values of a and b in ``order`` (ranks below m read rank m's, above n - m - 1 rank n - m - 1's),
    B the body sums (ranks m .. n - m - 1), and H = fl(c^2) (n - 2m) / (n - 2m - 1) with the ratio exact.

    With K1 = n (n - 2m), K2 = n - 2m and K3 = n (n - 2m - 1), K3 (H S_ab - B_a B_b) is
    c^2 K1 sum w_a w_b - c^2 K2 (sum w_a)(sum w_b) - K3 B_a B_b, a polynomial in the data that error-free
    products and sums evaluate exactly: every product is split into two doubles by :func:`_two_product` and
    every sum carried as Shewchuk's non-overlapping partials (:func:`_grow`), whose sum, added from the
    smallest, has the exact value's sign; one division by K3 follows. The data are first scaled by powers of
    two to unit size, which is exact; the result is exact when, after that, no product of a partial falls
    below 2^-969, which holds while the data's nonzero magnitudes stay above 2^-430 of their largest. A nonzero
    value below the least subnormal is returned as the least subnormal of its sign."""
    n = order.size
    big_a = 0.0
    big_b = 0.0
    for j in range(n):
        big_a = max(big_a, abs(a[order[j]]))
        big_b = max(big_b, abs(b[order[j]]))
    ea = math.frexp(big_a)[1] if big_a > 0 else 0
    eb = math.frexp(big_b)[1] if big_b > 0 else 0
    wa = np.empty(n)
    wb = np.empty(n)
    for j in range(n):
        r = m if j < m else (n - m - 1 if j > n - m - 1 else j)
        wa[j] = math.ldexp(a[order[r]], -ea)
        wb[j] = math.ldexp(b[order[r]], -eb)
    k2 = float(n - 2 * m)
    k1 = n * k2
    k3 = n * (k2 - 1.0)
    cc = c * c
    # sum w_a w_b, sum w_a, sum w_b and the body sums, as partials
    pp = np.empty(2 * n + 2)
    np_ = 0
    sa = np.empty(n + 2)
    nsa = 0
    sb = np.empty(n + 2)
    nsb = 0
    ba = np.empty(n + 2)
    nba = 0
    bb = np.empty(n + 2)
    nbb = 0
    for j in range(n):
        p, e = _two_product(wa[j], wb[j])
        np_ = _grow(pp, np_, p)
        np_ = _grow(pp, np_, e)
        nsa = _grow(sa, nsa, wa[j])
        nsb = _grow(sb, nsb, wb[j])
        if m <= j <= n - m - 1:
            nba = _grow(ba, nba, wa[j])
            nbb = _grow(bb, nbb, wb[j])
    out = np.empty(4 * np_ + 8 * nsa * nsb + 4 * nba * nbb + 2)
    no = 0
    for q in range(np_):
        h, l = _two_product(k1, pp[q])
        for v in (h, l):
            p, e = _two_product(cc, v)
            no = _grow(out, no, p)
            no = _grow(out, no, e)
    for i in range(nsa):
        for q in range(nsb):
            h, l = _two_product(sa[i], sb[q])
            for v in (h, l):
                p2, e2 = _two_product(-k2, v)
                for u in (p2, e2):
                    p, e = _two_product(cc, u)
                    no = _grow(out, no, p)
                    no = _grow(out, no, e)
    for i in range(nba):
        for q in range(nbb):
            h, l = _two_product(ba[i], bb[q])
            for v in (h, l):
                p, e = _two_product(-k3, v)
                no = _grow(out, no, p)
                no = _grow(out, no, e)
    t = 0.0
    for q in range(no):
        t += out[q]
    v = math.ldexp(t / k3, ea + eb)
    if v == 0.0 and t != 0.0:
        # below the least subnormal: keep the sign, the one thing the caller decides from it
        return math.copysign(5e-324, t)
    return v


@njit(cache=_CACHE)
def _coef_bound(n, h, big_a, big_b):
    """A bound on the rounding of H S_ab - B_a B_b as the sweep and the closed form compute it: two-pass centred
    moments (each centred value within gamma_{n+2} 2 max|w| of exact, each of the n products at most 4 max|w_a|
    max|w_b|), H to gamma_3, the body sums to gamma_n n max|w|, and the final product and difference."""
    return _gamma(2 * n + 16) * (32.0 * h * n + 8.0 * n * n) * big_a * big_b + 64.0 * n * n * ETA


@njit(cache=_CACHE)
def _coefs(y, x, order, m, c, qa, qb, qc):
    """(5.7)'s coefficients (qa, qb, qc) with the signs that decide the interval's infinite ends made exact.

    The quadratic qa t^2 - 2 qb t + qc >= 0 holds as t -> +/- infinity by the sign of qa, then (qa = 0) of qb,
    then (qb = 0 too) of qc. A float coefficient within its rounding bound (:func:`_coef_bound`) of zero is
    replaced by :func:`_exact_q`, which has the exact sign and is exactly zero when the coefficient is; qb is
    checked only when qa is exactly zero, and qc only when qb is too, so a coefficient no end depends on is
    left as computed."""
    n = order.size
    h = c * c * (n - 2 * m) / (n - 2 * m - 1)
    by = 0.0
    bx = 0.0
    for j in range(m, n - m):
        by = max(by, abs(y[order[j]]))
        bx = max(bx, abs(x[order[j]]))
    if abs(qa) <= _coef_bound(n, h, bx, bx):
        qa = _exact_q(x, x, order, m, c)
        if qa == 0.0:
            if abs(qb) <= _coef_bound(n, h, bx, by):
                qb = _exact_q(x, y, order, m, c)
            if qb == 0.0 and abs(qc) <= _coef_bound(n, h, by, by):
                qc = _exact_q(y, y, order, m, c)
    return qa, qb, qc


@njit(cache=_CACHE)
def _coefs_rows(ys, xs, m, c, qa, qb, qc):
    """:func:`_coefs` on every row of ``ys`` and ``xs``, each row already in rank order, in place."""
    order = np.arange(ys.shape[1])
    for r in range(ys.shape[0]):
        qa[r], qb[r], qc[r] = _coefs(ys[r], xs[r], order, m, c, qa[r], qb[r], qc[r])


@njit(cache=_CACHE)
def _threshold_up(c, n, m, s):
    """A double at least H s, H = c^2 (n - 2m) / (n - 2m - 1), for s >= 0: H in floating point is within gamma_3
    of H, and the product and the two operations after it round once each; 4 eta covers the products'
    underflow (Rump 2010, eq. 2.3)."""
    h = c * c * (n - 2 * m) / (n - 2 * m - 1)
    return (h * s) * (1.0 + 8.0 * U) + 4.0 * ETA


@njit(cache=_CACHE)
def _exact(y, x, order, m):
    """The body's sums of Y, X, |Y| and |X| in the current order, added directly."""
    n = order.size
    sy = 0.0
    sx = 0.0
    ay = 0.0
    ax = 0.0
    for j in range(m, n - m):
        v = order[j]
        sy += y[v]
        sx += x[v]
        ay += abs(y[v])
        ax += abs(x[v])
    return sy, sx, ay, ax


@njit(cache=_CACHE)
def _winsorized(y, x, order, m):
    """The winsorized residual coordinates' centred second moments (S_xx, S_xy, S_yy), in two passes: the
    means, then the products of the deviations from them."""
    n = order.size
    lo_i = order[m]
    hi_i = order[n - m - 1]
    my = 0.0
    mx = 0.0
    for j in range(n):
        v = lo_i if j < m else (hi_i if j > n - m - 1 else order[j])
        my += y[v]
        mx += x[v]
    my /= n
    mx /= n
    sxx = 0.0
    sxy = 0.0
    syy = 0.0
    for j in range(n):
        v = lo_i if j < m else (hi_i if j > n - m - 1 else order[j])
        dy = y[v] - my
        dx = x[v] - mx
        sxx += dx * dx
        sxy += dx * dy
        syy += dy * dy
    return sxx, sxy, syy


@njit(cache=_CACHE)
def _central(dy, dx, order, m, run, k):
    """Trim k's centred running sums, reset from the current order: the body's sums of dY, dX, dY^2, dX dY and
    dX^2, with dY and dX the data less their means, and the magnitudes of the terms in each."""
    n = order.size
    for q in range(4, RUN_WIDTH):
        run[k, q] = 0.0
    for j in range(m, n - m):
        v = order[j]
        run[k, 4] += dy[v]
        run[k, 5] += dx[v]
        run[k, 6] += dy[v] * dy[v]
        run[k, 7] += dx[v] * dy[v]
        run[k, 8] += dx[v] * dx[v]
        run[k, 9] += abs(dy[v])
        run[k, 10] += abs(dx[v])
        run[k, 11] += dy[v] * dy[v]
        run[k, 12] += abs(dx[v] * dy[v])
        run[k, 13] += dx[v] * dx[v]


@njit(cache=_CACHE)
def _upd(run, k, dy, dx, i_in, i_out):
    """Trim k's centred running sums after pair i_in enters its body and i_out leaves it; the magnitudes grow
    by both, since the sums' rounding is that of every term ever added or subtracted."""
    run[k, 4] += dy[i_in] - dy[i_out]
    run[k, 5] += dx[i_in] - dx[i_out]
    run[k, 6] += dy[i_in] * dy[i_in] - dy[i_out] * dy[i_out]
    run[k, 7] += dx[i_in] * dy[i_in] - dx[i_out] * dy[i_out]
    run[k, 8] += dx[i_in] * dx[i_in] - dx[i_out] * dx[i_out]
    run[k, 9] += abs(dy[i_in]) + abs(dy[i_out])
    run[k, 10] += abs(dx[i_in]) + abs(dx[i_out])
    run[k, 11] += dy[i_in] * dy[i_in] + dy[i_out] * dy[i_out]
    run[k, 12] += abs(dx[i_in] * dy[i_in]) + abs(dx[i_out] * dy[i_out])
    run[k, 13] += dx[i_in] * dx[i_in] + dx[i_out] * dx[i_out]


@njit(cache=_CACHE, inline="always")  # inlined with _close
def _wins(dy, dx, order, m, run, k, t, g, n):
    """(A, eA, D, eD) at t from trim k's running sums: A = sum (w_i - c)^2 and D = sum (w_i - c) over the n
    winsorized residuals w_i, c = mean(Y) - t mean(X) the residuals' centre, with |A - A_exact| <= eA and
    |D - D_exact| <= eD.

    The winsorized residuals are the body's and m more copies of each end's, so each sum is the body's running
    sum plus m times the two ends' terms. A sum of squares about any centre is at least the one about the mean,
    so S_w <= A, and S_w = A - D^2 / n exactly. Each running sum errs by at most gamma_N times the magnitudes of
    every term added into it, N the terms ever added (Rump 2010, Theorem 2.1, any order of summation); the
    centring, the products and the evaluation at t round a bounded number of times more, and g =
    gamma_{6n + 64 + updates} covers all of them, the slack of the earlier bound's midpoint allowance included.
    2 |t| |dX dY| <= dY^2 + t^2 dX^2 bounds the cross terms; (2n + 8) eta (1 + |t|)^2 covers underflow."""
    lo_i = order[m]
    hi_i = order[n - m - 1]
    wyy = run[k, 6] + m * (dy[lo_i] * dy[lo_i] + dy[hi_i] * dy[hi_i])
    wxy = run[k, 7] + m * (dx[lo_i] * dy[lo_i] + dx[hi_i] * dy[hi_i])
    wxx = run[k, 8] + m * (dx[lo_i] * dx[lo_i] + dx[hi_i] * dx[hi_i])
    myy = run[k, 11] + m * (dy[lo_i] * dy[lo_i] + dy[hi_i] * dy[hi_i])
    mxy = run[k, 12] + m * (abs(dx[lo_i] * dy[lo_i]) + abs(dx[hi_i] * dy[hi_i]))
    mxx = run[k, 13] + m * (dx[lo_i] * dx[lo_i] + dx[hi_i] * dx[hi_i])
    a = (wyy - 2.0 * t * wxy) + t * (t * wxx)
    ea = g * (myy + 2.0 * abs(t) * mxy + t * (t * mxx)) + (2 * n + 8) * ETA * (1.0 + abs(t)) ** 2
    sdy = run[k, 4] + m * (dy[lo_i] + dy[hi_i])
    sdx = run[k, 5] + m * (dx[lo_i] + dx[hi_i])
    ady = run[k, 9] + m * (abs(dy[lo_i]) + abs(dy[hi_i]))
    adx = run[k, 10] + m * (abs(dx[lo_i]) + abs(dx[hi_i]))
    d = sdy - t * sdx
    ed = g * (ady + abs(t) * adx) + 2.0 * ETA
    return a, ea, d, ed


@njit(cache=_CACHE, inline="always")  # scalar arguments: reaching it costs a tenth of reaching _close
def _far_bounds(sy, sx, ay, ax, dy0, dx0, dy1, dx1, lo, hi, n, nup):
    """(b_sq, s_far) on [lo, hi] for a trim whose order is fixed there: b_sq at most the least B(t)^2 and s_far
    at least the most S_w(t), from the trimmed sums (sy, sx, ay, ax) and the centred data of the two
    winsorizing ends, (dy0, dx0) at rank m and (dy1, dx1) at rank n - m - 1. b_sq < 0 when B may vanish there.

    Every winsorized residual lies between the two ends' residuals, and a sum of squares about any centre is
    at least the one about the mean, so S_w(t) <= n max(w_0(t)^2, w_1(t)^2), with w the centred residual
    dY - t dX; |w| is convex in t, so its most on the segment is at an end. Each |w| at an end errs by at most
    g = gamma_{6n + 64 + updates} times |dY| + |t| |dX| plus 2 eta, as in :func:`_wins`, and the square and
    the product by n round twice more, and eta covers the square's underflow (Rump 2010, Theorem 2.1 and
    eq. 2.3). B is linear, so where its signs at the ends agree with certainty its least magnitude is at an
    end, as in the hull screen of :func:`_close`.
    S_w <= n max w^2 is looser than :func:`_wins`'s A, by the spread of the body, but needs no moment."""
    g = _gamma(6 * n + 64 + nup)
    ba = sy - lo * sx
    ea = g * (ay + abs(lo) * ax) + 2.0 * ETA
    bb = sy - hi * sx
    eb = g * (ay + abs(hi) * ax) + 2.0 * ETA
    if not ((ba > ea and bb > eb) or (ba < -ea and bb < -eb)):
        return -1.0, 0.0
    b_low = min(abs(ba) - ea, abs(bb) - eb)
    w = 0.0
    for t in (lo, hi):
        w = max(w, abs(dy0 - t * dx0) + g * (abs(dy0) + abs(t) * abs(dx0)) + 2.0 * ETA,
                abs(dy1 - t * dx1) + g * (abs(dy1) + abs(t) * abs(dx1)) + 2.0 * ETA)
    return b_low * b_low * (1.0 - 4.0 * U) - ETA, n * (w * w + ETA) * (1.0 + 4.0 * U)


@njit(cache=_CACHE)
def _evaluate(y, x, order, m, t, e, srt, vtol):
    """At candidate t: whether the trimmed sum vanishes (within ``vtol`` of the untrimmed terms' size,
    sum |Y_i| + |t X_i| over the body), D of eq. (5.3), that size's mean over the body, and
    google/trimmed_match's standard error (its ``CalculateStandardError``: the winsorized residuals' sum of
    squares over n (sum of the body's spend / n)^2, over n, square-rooted).

    The residuals' stable order (by value, then pair index) is reached from the segment's order by insertion,
    O(n) when that order is sorted at t up to ties."""
    n = order.size
    for i in range(n):
        e[i] = y[i] - t * x[i]
        srt[i] = order[i]
    for i in range(1, n):
        v = srt[i]
        q = i - 1
        while q >= 0 and (e[srt[q]] > e[v] or (e[srt[q]] == e[v] and srt[q] > v)):
            srt[q + 1] = srt[q]
            q -= 1
        srt[q + 1] = v
    s = 0.0
    size_y = 0.0
    size_x = 0.0
    d = 0.0
    ss = 0.0
    cost = 0.0
    for i in range(m, n - m):
        v = srt[i]
        s += e[v]
        size_y += abs(y[v])
        size_x += abs(x[v])
        d += abs(e[v] + e[srt[n - 1 - i]])
        ss += e[v] * e[v]
        cost += x[v]
    size = size_y + abs(t) * size_x
    lo_e = e[srt[m]]
    hi_e = e[srt[n - 1 - m]]
    ss = m * (lo_e * lo_e + hi_e * hi_e) + ss
    mean_cost = cost / n
    se = np.inf if mean_cost == 0.0 else np.sqrt(ss / (mean_cost * mean_cost * n) / n)
    return abs(s) <= vtol * size, d / (n - 2 * m), size / (n - 2 * m), se


@njit(cache=_CACHE)
def _append(y, x, order, m, cand, ck, count, t, k, e, srt, vtol):
    """Record candidate t of trim k with its evaluation, if the buffer has room; the count grows either way."""
    if count < ck.size:
        ok, d, size, se = _evaluate(y, x, order, m, t, e, srt, vtol)
        cand[count, 0] = t
        cand[count, 1] = 1.0 if ok else 0.0
        cand[count, 2] = d
        cand[count, 3] = size
        cand[count, 4] = se
        ck[count] = k
    return count + 1


@njit(cache=_CACHE)
def _flat(y, x, order, m, lo, hi, cand, ck, count, k, e, srt, vtol):
    """Candidates on [lo, hi], a stretch over which the residuals' order is fixed and the trimmed sum vanishes
    identically: every t there is a root, so D (eq. 5.3) decides, and D is linear between its ends and the
    points where a body pair's e_i + e_{n-1-i} changes sign."""
    n = order.size
    for end in (lo, hi):
        if np.isfinite(end):
            count = _append(y, x, order, m, cand, ck, count, end, k, e, srt, vtol)
    for i in range(m, n - m):
        a = order[i]
        b = order[n - 1 - i]
        s2 = x[a] + x[b]
        if s2 != 0.0:
            kink = (y[a] + y[b]) / s2
            if lo <= kink <= hi:
                count = _append(y, x, order, m, cand, ck, count, kink, k, e, srt, vtol)
    return count


@njit(cache=_CACHE)
def _is_flat(y, x, order, m, run, nup, k):
    """Whether trim k's body has spend and response summing exactly to zero, so the trimmed sum vanishes for
    every t: screened by the running sums' bounds, decided by error-free sums."""
    g = _gamma(6 * order.size + 64 + nup[k])
    if abs(run[k, 1]) > g * run[k, 3] + 2.0 * ETA or abs(run[k, 0]) > g * run[k, 2] + 2.0 * ETA:
        return False
    return _fsum_sign_body(x, order, m) == 0.0 and _fsum_sign_body(y, order, m) == 0.0


@njit(cache=_CACHE)
def _near(y, x, order, m, lo, hi, cs, cand, ck, count, k, e, srt, vtol):
    """The crossings in [lo, hi] (cs sorted) as candidates: the trimmed sum is evaluated at each, and those at which
    it verifies are kept by :func:`_choose`. A crossing close to a segment's root can verify where the root itself
    lies just past the segment's end."""
    if not lo <= hi:
        return count
    i = np.searchsorted(cs, lo, side="left")
    last = np.nan
    while i < cs.size and cs[i] <= hi:
        if cs[i] != last:
            last = cs[i]
            count = _append(y, x, order, m, cand, ck, count, last, k, e, srt, vtol)
        i += 1
    return count


@njit(cache=_CACHE, inline="always")  # called once per segment closed: inlining it and _wins saves a tenth of the sweep
def _close(y, x, dy, dx, order, ms, k, lo, hi, run, nup, crit, cmax, hulls, cand, ck, count, e, srt, counts,
           screen, lj, flat, cs, vtol, rlo, roots, hull_on):
    """Trim k's segments ending at hi: roots on [rlo, hi], over which its body was fixed (when ``roots``), and the
    hull on [lo, hi], over which its winsorizing ends were fixed too (when ``hull_on``). A swap at a winsorizing
    end alone leaves the body and its trimmed sum unchanged, so it closes the second segment only.

    Roots: the trimmed sum B(t) = sy - t sx is linear here, so it has a root inside only if its signs at the
    ends differ or an end is within its rounding of zero. Hull: the segment holds no t with |T| <= c when the
    least B^2 on it exceeds H times the most S_w can be, S_w <= A (:func:`_wins`), convex in t, so largest at an
    end (the test of :func:`_threshold_up`). Where |T| <= c holds at an end with certainty, from a lower bound on
    S_w = A - D^2 / n and an upper one on B^2, that end is the hull's end on this segment, and no moment is
    needed; the least end is needed only until the hull has one. Anything else is recomputed from the order."""
    n = order.size
    m = ms[k]
    counts[2] += 1
    if roots:
        counts[3] += 1
    # crossings within twice the verification band of a root are evaluated: any at which it verifies is in it
    near = 2.0 * abs(vtol)
    g = _gamma(6 * n + 64 + nup[k])
    fin = np.isfinite(lo) and np.isfinite(hi)
    root_hit = roots
    hull_exact = hull_on and not np.isnan(cmax[k])
    if screen:
        if roots and not (np.isinf(rlo) and np.isinf(hi)):
            # the ends widened as a root is accepted below; widening rounds once more, inside g
            wl = rlo - INSIDE_TOL * (1.0 + abs(rlo))
            wh = hi + INSIDE_TOL * (1.0 + abs(hi))
            bl = run[k, 1] if np.isinf(rlo) else run[k, 0] - wl * run[k, 1]
            el = g * run[k, 3] if np.isinf(rlo) else g * (run[k, 2] + abs(wl) * run[k, 3]) + 2.0 * ETA
            bh = -run[k, 1] if np.isinf(hi) else run[k, 0] - wh * run[k, 1]
            eh = g * run[k, 3] if np.isinf(hi) else g * (run[k, 2] + abs(wh) * run[k, 3]) + 2.0 * ETA
            root_hit = abs(bl) <= el or abs(bh) <= eh or (bl > 0) != (bh > 0)
            if not root_hit:
                # a crossing at which the trimmed sum verifies: |B| - near size is linear on each side of 0,
                # so it is least at an end or at 0
                if np.isinf(rlo) or np.isinf(hi):
                    root_hit = abs(run[k, 1]) <= (near + g) * run[k, 3]
                if not root_hit:
                    for t in (rlo, hi, 0.0):
                        if np.isfinite(t) and rlo <= t <= hi:
                            b = abs(run[k, 0] - t * run[k, 1])
                            if b <= (near + g) * (run[k, 2] + abs(t) * run[k, 3]) + 2.0 * ETA:
                                root_hit = True
        if hull_exact and fin:
            hull_exact = False
            al, eal, dl, edl = _wins(dy, dx, order, m, run, k, lo, g, n)
            ah, eah, dh, edh = _wins(dy, dx, order, m, run, k, hi, g, n)
            ba = run[k, 0] - lo * run[k, 1]
            ea = g * (run[k, 2] + abs(lo) * run[k, 3]) + 2.0 * ETA
            bb = run[k, 0] - hi * run[k, 1]
            eb = g * (run[k, 2] + abs(hi) * run[k, 3]) + 2.0 * ETA
            b_low = 0.0
            if (ba > ea and bb > eb) or (ba < -ea and bb < -eb):
                b_low = min(abs(ba) - ea, abs(bb) - eb)
            s_up = max(al + eal, ah + eah)
            b_sq = b_low * b_low * (1.0 - 4.0 * U) - ETA
            for j in range(crit.shape[1]):
                c = crit[k, j]
                if np.isnan(c) or b_sq > _threshold_up(c, n, m, s_up):
                    continue  # no t on the segment has |T| <= c
                h_low = c * c * (n - 2 * m) / (n - 2 * m - 1) * (1.0 - 8.0 * U)
                for side in range(2):
                    if side == 0 and hulls[k, j, 0] < np.inf:
                        continue
                    if side == 0:
                        a_, ea_, d_, ed_, b_ = al, eal, dl, edl, abs(ba) + ea
                    else:
                        a_, ea_, d_, ed_, b_ = ah, eah, dh, edh, abs(bb) + eb
                    s_low = (a_ - ea_) - (abs(d_) + ed_) ** 2 / n * (1.0 + 4.0 * U)
                    sure = s_low > 0 and h_low * s_low * (1.0 - 4.0 * U) - b_ * b_ * (1.0 + 4.0 * U) \
                        - 4.0 * ETA >= 0
                    if not sure:
                        hull_exact = True
                if hull_exact:
                    break
                lj[j] = True
            if not hull_exact:
                for j in range(crit.shape[1]):
                    if lj[j]:
                        hulls[k, j, 0] = min(hulls[k, j, 0], lo)
                        hulls[k, j, 1] = max(hulls[k, j, 1], hi)
                        lj[j] = False
            else:
                lj[:] = False
    if not (root_hit or hull_exact):
        return count
    counts[0] += 1
    sy, sx, ay, ax = _exact(y, x, order, m)
    run[k, 0] = sy
    run[k, 1] = sx
    run[k, 2] = ay
    run[k, 3] = ax
    _central(dy, dx, order, m, run, k)
    nup[k] = 0
    if root_hit:
        if not abs(sx) > _gamma(n + 8) * ax:
            sx = _fsum_sign_body(x, order, m)
            sy = _fsum_sign_body(y, order, m)
        if sx != 0.0:
            t = sy / sx
            if rlo - INSIDE_TOL * (1.0 + abs(rlo)) <= t <= hi + INSIDE_TOL * (1.0 + abs(hi)):
                count = _append(y, x, order, m, cand, ck, count, t, k, e, srt, vtol)
            # |sy - u sx| <= near (ay + |u| ax) with |u| <= |t| + |u - t| bounds |u - t|
            slack = abs(sx) - near * ax
            if slack > 0:
                w = near * (ay + abs(t) * ax) / slack * (1.0 + 8.0 * U)
                count = _near(y, x, order, m, max(rlo, t - w), min(hi, t + w), cs, cand, ck, count, k, e, srt,
                              vtol)
            else:
                count = _near(y, x, order, m, rlo, hi, cs, cand, ck, count, k, e, srt, vtol)
        elif sy == 0.0:
            # flat[k] is re-decided at every change of the body, so a body whose exact sums vanish is flagged and
            # its stretches emitted at the swaps; this is the guard should the flag ever be wrong
            if not flat[k]:  # pragma: no cover - unreachable while flat[k] tracks the body's exact sums
                count = _flat(y, x, order, m, rlo, hi, cand, ck, count, k, e, srt, vtol)
        elif ax > 0:
            count = _near(y, x, order, m, rlo, hi, cs, cand, ck, count, k, e, srt, vtol)
    if hull_exact:
        wxx, wxy, wyy = _winsorized(y, x, order, m)
        sy = run[k, 0]
        sx = run[k, 1]
        for j in range(crit.shape[1]):
            c = crit[k, j]
            if np.isnan(c):
                continue
            h = c * c * (n - 2 * m) / (n - 2 * m - 1)
            qa, qb, qc = _coefs(y, x, order, m, c, h * wxx - sx * sx, h * wxy - sx * sy, h * wyy - sy * sy)
            least, most = _hull(qa, qb, qc, lo, hi)
            hulls[k, j, 0] = min(hulls[k, j, 0], least)
            hulls[k, j, 1] = max(hulls[k, j, 1], most)
    return count


@njit(cache=_CACHE)
def _sweep_into(y, x, ms, crit, cand, ck, screen, vtol):
    n = y.size
    K = ms.size
    cmax = np.full(K, np.nan)
    for k in range(K):
        for j in range(crit.shape[1]):
            if not np.isnan(crit[k, j]) and (np.isnan(cmax[k]) or crit[k, j] > cmax[k]):
                cmax[k] = crit[k, j]
    dy = y - y.mean()
    dx = x - x.mean()
    # theta -> -inf: residuals in increasing x, then y, then index
    order = np.argsort(x, kind="mergesort")
    for r in range(1, n):
        v = order[r]
        q = r - 1
        while q >= 0 and x[order[q]] == x[v] and (y[order[q]] > y[v] or (y[order[q]] == y[v] and order[q] > v)):
            order[q + 1] = order[q]
            q -= 1
        order[q + 1] = v
    pos = np.empty(n, np.int64)
    for r in range(n):
        pos[order[r]] = r
    # the trim each rank's swap concerns: body ends (m - 1, n - m - 1) and winsorizing ends (m, n - m - 2)
    body_l = np.full(n, -1, np.int64)
    body_r = np.full(n, -1, np.int64)
    win_l = np.full(n, -1, np.int64)
    win_r = np.full(n, -1, np.int64)
    run = np.zeros((K, RUN_WIDTH))
    nup = np.zeros(K, np.int64)
    for k in range(K):
        m = ms[k]
        if m > 0:
            body_l[m - 1] = k
            body_r[n - m - 1] = k
            if not np.isnan(cmax[k]):
                win_l[m] = k
                win_r[n - m - 2] = k
        a, b, c, d = _exact(y, x, order, m)
        run[k, 0] = a
        run[k, 1] = b
        run[k, 2] = c
        run[k, 3] = d
        _central(dy, dx, order, m, run, k)
    hulls = np.empty((K, crit.shape[1], 2))
    hulls[:, :, 0] = np.inf
    hulls[:, :, 1] = -np.inf
    counts = np.zeros(5, np.int64)
    count = 0
    e = np.empty(n)
    srt = np.empty(n, np.int64)
    # every crossing, oriented so that x[ci] < x[cj]: before it ci is below cj, after it above
    npair = 0
    for a in range(n):
        for b in range(a + 1, n):
            if x[a] != x[b]:
                npair += 1
    ct = np.empty(npair)
    ci = np.empty(npair, np.int64)
    cj = np.empty(npair, np.int64)
    q = 0
    for a in range(n):
        for b in range(a + 1, n):
            if x[a] != x[b]:
                i0, j0 = (a, b) if x[a] < x[b] else (b, a)
                ct[q] = (y[j0] - y[i0]) / (x[j0] - x[i0])
                ci[q] = i0
                cj[q] = j0
                q += 1
    seq = _radix_argsort(ct)
    cs = ct[seq]
    seg = np.full(K, -np.inf)
    rseg = np.full(K, -np.inf)
    # a flat trim's candidates depend on the order inside its body, which changes at every swap: while a trim is
    # flat, each swap ends one of its stretches (sub[k] is the stretch's start)
    flat = np.zeros(K, np.bool_)
    sub = np.full(K, -np.inf)
    nflat = 0
    for k in range(K):
        if _is_flat(y, x, order, ms[k], run, nup, k):
            flat[k] = True
            nflat += 1
    sliver = np.zeros(K, np.bool_)
    held = np.empty(K, np.int64)
    nheld = 0
    touch = np.empty(4, np.int64)
    stack = np.empty(2 * n + 4, np.int64)
    lj = np.zeros(max(crit.shape[1], 1), np.bool_)
    for ev in range(npair):
        qe = seq[ev]
        now = ct[qe]
        a = ci[qe]
        r = pos[a]
        if r + 1 < n and order[r + 1] == cj[qe]:
            top = 1
            stack[0] = r
            while top > 0:
                top -= 1
                r = stack[top]
                a = order[r]
                b = order[r + 1]
                if not x[a] < x[b]:
                    continue
                if (y[b] - y[a]) / (x[b] - x[a]) > now:
                    continue
                if nflat:
                    for k in range(K):
                        if flat[k] and sub[k] < now:
                            count = _flat(y, x, order, ms[k], sub[k], now, cand, ck, count, k, e, srt, vtol)
                            sub[k] = now
                touch[0] = body_l[r]
                touch[1] = body_r[r]
                touch[2] = win_l[r]
                touch[3] = win_r[r]
                for qq in range(4):
                    k = touch[qq]
                    if k < 0:
                        continue
                    if qq < 2:
                        # a body change: the trimmed sum changes, so both of trim k's segments close
                        if rseg[k] < now:
                            count = _close(y, x, dy, dx, order, ms, k, seg[k], now, run, nup, crit, cmax, hulls,
                                           cand, ck, count, e, srt, counts, screen, lj, flat, cs, vtol, rseg[k],
                                           True, seg[k] < now)
                            seg[k] = now
                            rseg[k] = now
                        elif not sliver[k]:
                            # a second body change at this theta: the body between them has no segment
                            sliver[k] = True
                            held[nheld] = k
                            nheld += 1
                    elif seg[k] < now:
                        # a winsorizing end alone: the body and its trimmed sum are unchanged, so only the
                        # segment the interval is screened on closes. Most such segments lie far from every
                        # interval, which four end values and the trimmed sums prove without the moments
                        far = False
                        if screen and seg[k] > -np.inf:
                            m = ms[k]
                            i0 = order[m]
                            i1 = order[n - m - 1]
                            b_sq, s_far = _far_bounds(run[k, 0], run[k, 1], run[k, 2], run[k, 3], dy[i0], dx[i0],
                                                      dy[i1], dx[i1], seg[k], now, n, nup[k])
                            far = b_sq > 0.0
                            for j in range(crit.shape[1]):
                                c = crit[k, j]
                                if far and not np.isnan(c) and not b_sq > _threshold_up(c, n, m, s_far):
                                    far = False
                        if far:
                            counts[2] += 1
                            counts[4] += 1
                        else:
                            count = _close(y, x, dy, dx, order, ms, k, seg[k], now, run, nup, crit, cmax, hulls,
                                           cand, ck, count, e, srt, counts, screen, lj, flat, cs, vtol, rseg[k],
                                           False, True)
                        seg[k] = now
                order[r] = b
                order[r + 1] = a
                pos[b] = r
                pos[a] = r + 1
                counts[1] += 1
                k = body_l[r]
                if k >= 0:  # a enters the body at rank m, b leaves for rank m - 1
                    run[k, 0] += y[a] - y[b]
                    run[k, 1] += x[a] - x[b]
                    run[k, 2] += abs(y[a]) + abs(y[b])
                    run[k, 3] += abs(x[a]) + abs(x[b])
                    nup[k] += 2
                    _upd(run, k, dy, dx, a, b)
                k = body_r[r]
                if k >= 0:  # b enters the body at rank n - m - 1, a leaves for rank n - m
                    run[k, 0] += y[b] - y[a]
                    run[k, 1] += x[b] - x[a]
                    run[k, 2] += abs(y[a]) + abs(y[b])
                    run[k, 3] += abs(x[a]) + abs(x[b])
                    nup[k] += 2
                    _upd(run, k, dy, dx, b, a)
                for qq in range(2):
                    k = body_l[r] if qq == 0 else body_r[r]
                    if k >= 0:
                        # 1e-6 exceeds the running sums' gamma for any count of updates below 1e9: a body this
                        # test passes over is not flat
                        f = abs(run[k, 1]) <= 1e-6 * run[k, 3] + 2.0 * ETA
                        f = f and _is_flat(y, x, order, ms[k], run, nup, k)
                        if f != flat[k]:
                            nflat += 1 if f else -1
                            flat[k] = f
                            sub[k] = now
                if r > 0:
                    stack[top] = r - 1
                    top += 1
                if r + 2 < n:
                    stack[top] = r + 1
                    top += 1
        if nheld and (ev + 1 == npair or ct[seq[ev + 1]] > now):
            # the crossings that rounded to this theta are all made: the trimmed sum, evaluated at it
            for h in range(nheld):
                k = held[h]
                sliver[k] = False
                count = _append(y, x, order, ms[k], cand, ck, count, now, k, e, srt, vtol)
            nheld = 0
    for k in range(K):
        if flat[k]:
            count = _flat(y, x, order, ms[k], sub[k], np.inf, cand, ck, count, k, e, srt, vtol)
        count = _close(y, x, dy, dx, order, ms, k, seg[k], np.inf, run, nup, crit, cmax, hulls, cand, ck, count,
                       e, srt, counts, screen, lj, flat, cs, vtol, rseg[k], True, True)
    return count, hulls, counts


@njit(cache=_CACHE)
def _choose(cand, ck, K):
    """Per trim, over its verified candidates in increasing order with those within INSIDE_TOL of the last kept
    one merged into it (one root found from both sides of a segment's end): the least D, ties within D_TIE of
    the terms' mean size to the smaller (eq. 5.4); its se; the least and greatest kept; and which are kept."""
    est = np.full(K, np.nan)
    se = np.full(K, np.nan)
    cmin = np.full(K, np.inf)
    cmax = np.full(K, -np.inf)
    keep = np.zeros(ck.size, np.bool_)
    last = np.full(K, np.nan)
    best_d = np.zeros(K)
    best_size = np.zeros(K)
    for q in np.argsort(cand[:, 0], kind="mergesort"):
        if cand[q, 1] == 0.0:
            continue
        k = ck[q]
        t = cand[q, 0]
        if not np.isnan(last[k]) and not abs(t - last[k]) > INSIDE_TOL * max(abs(t), abs(last[k])):
            continue
        last[k] = t
        keep[q] = True
        cmin[k] = min(cmin[k], t)
        cmax[k] = max(cmax[k], t)
        d = cand[q, 2]
        size = cand[q, 3]
        if np.isnan(est[k]) or d < best_d[k] - D_TIE * max(size, best_size[k]):
            est[k] = t
            se[k] = cand[q, 4]
            best_d[k] = d
            best_size[k] = size
    return est, se, cmin, cmax, keep


@njit(cache=_CACHE)
def _exponent(v):
    """e with max |v| in [2^(e-1), 2^e), 0 when v is zero."""
    big = 0.0
    for i in range(v.size):
        big = max(big, abs(v[i]))
    return math.frexp(big)[1] if big > 0 else 0


@njit(cache=_CACHE)
def sweep(y, x, ms, crit, screen=True, buffer=0, vtol=VERIFY_TOL):
    """Every trim count's fit from one sweep.

    ``ms`` are distinct trim counts, each with n - 2m >= 2; ``crit[k]`` holds trim ``ms[k]``'s thresholds c,
    NaN-padded (all NaN: no interval). Returns, per trim, the estimate of eq. (5.4) (NaN where no root
    verifies), google/trimmed_match's standard error at it, the least and greatest verified roots, the hull of
    |T| <= c per threshold (``hulls[k, j]``, (inf, -inf) where none; the interval is this hull widened to the
    roots), then the verified roots of every trim in increasing order with their trims' indices, and the counts
    (segments recomputed, swaps, segments closed, root segments closed, hull segments rejected from
    their ends alone). The data are first scaled to unit size by powers of two,
    exactly, so the outputs are equivariant under such scalings. ``screen=False`` recomputes every segment;
    ``buffer`` sets the first size of the candidate buffer, which is enlarged and the sweep rerun when it
    overflows; ``vtol`` is the verification tolerance (:data:`VERIFY_TOL`)."""
    # Y and X scaled by powers of two to unit size, exactly: theta scales by 2^(ey - ex), every comparison the
    # sweep makes is invariant, and the squares in the moments stay far from overflow and underflow
    ey = _exponent(y)
    ex = _exponent(x)
    ys = np.ldexp(y, -ey)
    xs = np.ldexp(x, -ex)
    size = buffer if buffer > 0 else 8 * ms.size + 16
    while True:
        cand = np.empty((size, 5))
        ck = np.empty(size, np.int64)
        count, hulls, counts = _sweep_into(ys, xs, ms, crit, cand, ck, screen, vtol)
        if count <= size:
            break
        size = count
    cand = cand[:count]
    ck = ck[:count]
    est, se, cmin, cmax, keep = _choose(cand, ck, ms.size)
    sel = np.flatnonzero(keep)
    vals = cand[sel, 0]
    ks = ck[sel]
    o = np.argsort(ks, kind="mergesort")
    o = o[np.argsort(vals[o], kind="mergesort")]
    r = ey - ex
    return (np.ldexp(est, r), np.ldexp(se, r), np.ldexp(cmin, r), np.ldexp(cmax, r), np.ldexp(hulls, r),
            np.ldexp(vals[o], r), ks[o], counts)
