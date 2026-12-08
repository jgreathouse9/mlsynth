"""Trimmed Match on matched-pair differences (Chen and Au 2022).

Chen, A. and Au, T. C. (2022). Robust causal inference for incremental return on
ad spend with randomized paired geo experiments. Annals of Applied Statistics
16(1), 1-20. Equation numbers below are the published version's.

A paired geo experiment gives, for pair i, the treatment-minus-control
difference in response Y_i and in spend X_i, eq. (3.1). For a candidate iROAS
theta the residual eps_i(theta) = Y_i - theta X_i, eq. (3.2), is the difference
of the two geos' responses with the ad effect removed; at the true iROAS the
residuals are independent and symmetric about zero (Proposition 2). Trimmed
Match solves for the theta at which the trimmed mean of the residuals is zero,
eq. (5.2), trimming m = ceil(n lambda) pairs from each end, eq. (5.1).

The residuals' order changes only where two of them cross, at
theta_ij = (Y_j - Y_i) / (X_j - X_i) (Lemma 2 of the appendix). Between
neighbouring crossings the order is fixed, so the trimmed mean is linear there
and its root is the ratio of the untrimmed sums, eq. (5.5). The search orders
the residuals once inside every such piece; a piece whose ratio falls inside it
holds a root, and several roots are decided by the symmetric norm D of eq.
(5.3), eq. (5.4). With no trimming every piece has the same body, and the root
is the closed form sum Y / sum X of eq. (3.3).

The interval inverts the studentized trimmed mean T of eq. (5.6): it is the
least interval holding every theta with |T(theta)| <= c, eq. (5.7). Inside a
piece, |T| <= c is the quadratic inequality
H sum (w - wbar)^2 - (sum of the body)^2 >= 0, with w the winsorized residuals
and H = c^2 (n - 2m) / (n - 2m - 1) (the appendix's section A.2 states the
reduction and omits the details). Its coefficients are formed from centred
winsorized data, two passes, not from raw sums of squares. Most pieces lie
far from the interval: where the body's sum keeps one sign on a piece and its
least square exceeds H times the larger end of every pair's spread, |T| > c
holds on the whole piece, and the sweep skips that piece's winsorized
moments (:func:`_certified`). The bounds carry their rounding, so a skipped
piece holds no point of the interval in exact arithmetic.

Two rules choose the trim rate and the threshold:

- ``"paper"``: c is the 1 - alpha/2 quantile of Student's t with n - 2m - 1
  degrees of freedom (section 5.2), and the trim rate minimises the width of
  the 50% interval (section 6, alpha_0 = 0.5), over m = 0, 1, ... with
  m / n <= ``max_trim_rate`` and at least two pairs left.
- ``"reference"``: google/trimmed_match (commit 0be8552). c is a normal
  quantile; the grid is rates i / n with i trimmed as ceil(rate * n) in double
  precision, the grid capped at min(0.5 - 1/n, max_trim_rate, 0.30); the rate
  chosen is the first whose standard error is within 1 + 0.25 / sqrt(n) of the
  least; and an interval wider than 1e6 standard errors, or unbounded, is
  replaced by the estimate plus or minus 3 c standard errors. The reference
  breaks ties by perturbing the data by 2^-40; the search here handles ties
  exactly, so the two agree to the perturbation's size.

When every pair has the same spend difference, as in a power simulation whose
coins change the responses while the budget fixes the spend, no two residuals
cross and one order holds on the whole line. :func:`fit_trimmed_match_batch`
fits many draws of the responses at once in that case, with the same kernels
and the same result per draw as :func:`fit_trimmed_match`.
"""

from __future__ import annotations

import math
from typing import List, Literal, Optional, Sequence, Tuple, get_args

import numpy as np
from scipy import stats

from ...exceptions import MlsynthConfigError, MlsynthDataError
from .structures import TrimCandidate, TrimmedMatchBatch, TrimmedMatchFit

Rule = Literal["paper", "reference"]
_RULES = get_args(Rule)

#: Section 6: the trim rate minimises the width of the 100(1 - alpha_0)%
#: interval, alpha_0 = 0.5.
SELECTION_LEVEL = 0.5

# google/trimmed_match constants (core/estimator.cc, core/math_util.h,
# estimator.py), used under rule="reference" only.
_REF_MAX_TRIM = 0.30
_REF_SE_SLACK = 0.25
_REF_EXTREME_WIDTH = 1e6
_REF_NORMAL_MULTIPLIER = 3.0
_REF_BOUND = 1e10
_REF_MIN_SPEND = 1e-10

#: Elements per block of ordered pieces, bounding the sweep's memory.
_BLOCK = 1 << 20
#: Relative slack when testing whether a piece's ratio lies inside the piece;
#: a root on a shared end is found from both sides and merged.
_INSIDE_TOL = 1e-10
#: A candidate is a root when the trimmed sum of its residuals, evaluated
#: directly, is within this fraction of the untrimmed terms' size.
_VERIFY_TOL = 1e-8
#: Relative size below which two values of D of (5.3) are a tie (``_choose``).
_D_TIE = 1e-9
#: The unit roundoff and the underflow unit (the smallest positive subnormal) of IEEE double
#: precision (Rump 2010, eq. 2.3), for the bounds of the sweep's skip test (``_certified``).
_U = 2.0 ** -53
_ETA = 2.0 ** -1074

_FINITE = "Response and spend differences must be finite."


# --------------------------------------------------------------------------
# order statistics: (5.1), (5.3), (5.6)
# --------------------------------------------------------------------------

def trimmed_mean(eps: np.ndarray, m: int) -> float:
    """Trimmed mean of eq. (5.1): drop the m smallest and m largest."""
    e = np.sort(np.asarray(eps, dtype=float))
    n = e.size
    return float(e[m:n - m].sum() / (n - 2 * m))


def symmetric_norm(eps: np.ndarray, m: int) -> float:
    """D of eq. (5.3): mean of |eps_(i) + eps_(n-i+1)| over the untrimmed ranks."""
    e = np.sort(np.asarray(eps, dtype=float))
    n = e.size
    body = e[m:n - m]
    return float(np.abs(body + body[::-1]).sum() / (n - 2 * m))


def studentized_trimmed_mean(eps: np.ndarray, m: int) -> float:
    """T of eq. (5.6): the trimmed mean over its winsorized standard error.

    Returns 0 when the winsorized residuals are all equal and the trimmed mean
    is zero, and an infinity of the trimmed mean's sign when only the spread is
    zero.
    """
    e = np.sort(np.asarray(eps, dtype=float))
    n = e.size
    body = e[m:n - m]
    w = np.concatenate([np.full(m, e[m]), body, np.full(m, e[n - m - 1])])
    ss = float(np.sum((w - w.mean()) ** 2))
    tm = float(body.sum() / (n - 2 * m))
    if ss == 0.0:
        return 0.0 if tm == 0.0 else math.copysign(math.inf, tm)
    return tm / math.sqrt(ss / (n - 2 * m) / (n - 2 * m - 1))


# --------------------------------------------------------------------------
# input checks and the two rules' small pieces
# --------------------------------------------------------------------------

def _check_rule(rule) -> None:
    """Refuse a rule other than the two: each function below would apply the paper's to it."""
    if not isinstance(rule, str) or rule not in _RULES:
        raise MlsynthConfigError(f"rule must be 'paper' or 'reference', not {rule!r}.")


def _validate(y, x, rule: Rule = "paper") -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    if y.size != x.size:
        raise MlsynthDataError(
            f"Response and spend differences must have the same length; got {y.size} and {x.size}.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise MlsynthDataError(_FINITE)
    if y.size < 2:
        raise MlsynthDataError("Trimmed Match needs at least two pairs.")
    floor = _REF_MIN_SPEND if rule == "reference" else 0.0
    if float(np.max(np.abs(x))) <= floor:
        raise MlsynthDataError(
            "Every pair's spend difference is zero, so the iROAS is not identified.")
    return y, x


def _check_trim_rate(trim_rate: Optional[float], max_trim_rate: float) -> None:
    if trim_rate is not None and trim_rate > max_trim_rate:
        raise MlsynthConfigError(
            f"trim_rate {trim_rate} exceeds max_trim_rate {max_trim_rate}.")


def _check_trim(n: int, m: int) -> None:
    if n - 2 * m < 2:
        raise MlsynthDataError(
            f"Trimming {m} pairs from each end of {n} leaves fewer than two pairs; "
            "the interval (5.6) needs at least two pairs untrimmed.")


def critical_value(level: float, n: int, m: int, rule: Rule) -> float:
    """Threshold c on |T|: Student t with n - 2m - 1 df (paper), normal (reference).

    Any other ``rule`` raises ``MlsynthConfigError``.
    """
    _check_rule(rule)
    if rule == "reference":
        return float(stats.norm.ppf(0.5 + 0.5 * level))
    return float(stats.t.ppf(0.5 + 0.5 * level, n - 2 * m - 1))


def trim_count(rate: float, n: int, rule: Rule) -> int:
    """Pairs trimmed from each end, m = ceil(n * rate), eq. (5.1).

    Under ``"paper"`` the product is rounded to nine decimals first, so a rate
    such as 0.07 with n = 100 trims 7 pairs, not the 8 that 0.07's binary value
    gives. Under ``"reference"`` it is the reference's ``ceil(rate * n)`` in
    double precision, which trims 8 pairs a side for the candidate 7/50 at
    n = 50. Any other ``rule`` raises ``MlsynthConfigError``.
    """
    _check_rule(rule)
    if rule == "reference":
        return int(math.ceil(rate * n))
    return int(math.ceil(round(n * rate, 9)))


def reference_std_error(y, x, m: int, theta: float) -> float:
    """The reference implementation's standard error of the estimate.

    google/trimmed_match ``TrimmedMatch::CalculateStandardError``: with the
    residuals at ``theta`` in increasing order, the winsorized sum of squares of
    the residuals over (n * (sum of the untrimmed pairs' spend / n)^2), divided
    by n, square-rooted. Its source cites eq. (8.2) of an earlier version of the
    paper; the published version has no such equation.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    res = y - theta * x
    order = np.argsort(res, kind="stable")
    return float(_reference_se_sorted(res[order][None, :], x[order][None, :], m)[0])


def _reference_se_sorted(r: np.ndarray, dx: np.ndarray, m: int) -> np.ndarray:
    """:func:`reference_std_error` row-wise, from residuals in increasing order.

    ``dx`` holds each residual's pair's spend difference. The squares of
    scalars are products: a scalar ``** 2`` goes through the C library's
    ``pow``, which misrounds some squares (0.09% of random doubles here),
    while an array's ``** 2`` and a product are correctly rounded.
    """
    n = r.shape[1]
    lo, hi = m, n - 1 - m
    ss = m * (r[:, lo] * r[:, lo] + r[:, hi] * r[:, hi]) + np.sum(r[:, lo:hi + 1] ** 2, axis=1)
    mean_cost = np.sum(dx[:, lo:hi + 1], axis=1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(ss / (mean_cost * mean_cost * n) / n)
    return np.where(mean_cost == 0.0, math.inf, se)


# --------------------------------------------------------------------------
# the sweep over Lemma 2's pieces
# --------------------------------------------------------------------------

def _breakpoints(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Distinct finite theta_ij over pairs with different spend, increasing."""
    i, j = np.triu_indices(y.size, 1)
    dx = x[j] - x[i]
    keep = dx != 0
    t = (y[j] - y[i])[keep] / dx[keep]
    return np.unique(t[np.isfinite(t)])


def _piece_orders(y, x, bps, start, stop):
    """Residual order inside pieces start..stop-1 (piece k ends at bps[k])."""
    n_pieces = bps.size + 1
    rows = []
    for k in range(start, stop):
        if k == 0:
            # theta -> -inf: eps ~ |theta| x, increasing in x, then in y
            rows.append(None)
        elif k == n_pieces - 1:
            rows.append(None)
        else:
            rows.append(k)
    out = np.empty((stop - start, y.size), dtype=np.intp)
    interior = [r for r in range(stop - start) if rows[r] is not None]
    if interior:
        ks = np.array([rows[r] for r in interior])
        lo, hi = bps[ks - 1], bps[ks]
        mid = lo + (hi - lo) / 2.0
        eps = y[None, :] - mid[:, None] * x[None, :]
        out[interior] = np.argsort(eps, axis=1, kind="stable")
    for r in range(stop - start):
        k = start + r
        if rows[r] is None and k == 0:
            out[r] = np.lexsort((y, x))
        elif rows[r] is None:
            # theta -> +inf: eps ~ -theta x, decreasing in x, then y
            out[r] = np.lexsort((y, -x))
    return out


def _body_sums(vs: np.ndarray, ms: Sequence[int]) -> List[np.ndarray]:
    """Row sums of the untrimmed ranks for each m, from the middle out.

    Every addition is of untrimmed values, so no trimmed value enters a sum and
    is later subtracted out.
    """
    n = vs.shape[1]
    top = max(ms)
    centre = vs[:, top:n - top].sum(axis=1)
    if top == 0:
        return [centre for _ in ms]
    outer = vs[:, :top] + vs[:, n - 1:n - 1 - top:-1]
    tail = np.cumsum(outer[:, ::-1], axis=1)[:, ::-1]
    return [centre if m == top else centre + tail[:, m] for m in ms]


def _hull_rows(qa, qb, qc, lo, hi):
    """Least and greatest theta in [lo, hi] with qa t^2 - 2 qb t + qc >= 0.

    Row-wise; NaN where no point of the piece qualifies.
    """
    rows = qa.size
    p1 = np.full(rows, np.nan)
    q1 = np.full(rows, np.nan)
    p2 = np.full(rows, np.nan)
    q2 = np.full(rows, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        disc = qb * qb - qa * qc
        s = np.sqrt(np.where(disc > 0, disc, 0.0))
        u = np.where(qb >= 0, qb + s, qb - s)
        ra = u / qa
        rb = np.where(u != 0, qc / u, ra)
        r1 = np.minimum(ra, rb)
        r2 = np.maximum(ra, rb)

        pos = qa > 0
        neg = qa < 0
        lin = qa == 0
        # convex: everywhere, or outside the roots
        whole = (pos & (disc < 0)) | (lin & (qb == 0) & (qc >= 0))
        p1[whole], q1[whole] = -np.inf, np.inf
        split = pos & (disc >= 0)
        p1[split], q1[split] = -np.inf, r1[split]
        p2[split], q2[split] = r2[split], np.inf
        # concave: between the roots
        cap = neg & (disc >= 0)
        p1[cap], q1[cap] = r1[cap], r2[cap]
        # linear
        root = qc / (2.0 * qb)
        down = lin & (qb > 0)
        p1[down], q1[down] = -np.inf, root[down]
        up = lin & (qb < 0)
        p1[up], q1[up] = root[up], np.inf

        least = np.full(rows, np.inf)
        most = np.full(rows, -np.inf)
        for p, q in ((p1, q1), (p2, q2)):
            a = np.maximum(p, lo)
            b = np.minimum(q, hi)
            ok = ~np.isnan(p) & (a <= b)
            least = np.where(ok, np.minimum(least, a), least)
            most = np.where(ok, np.maximum(most, b), most)
    return least, most


def _hull_at(c, n, m, sxx, sxy, syy, yb, xb, lo, hi):
    """The hull in [lo, hi] of |T| <= c, eq. (5.7), on pieces with m trimmed, row-wise.

    |T| <= c is H sum (w - wbar)^2 - (sum of the body)^2 >= 0 with
    H = c^2 (n - 2m) / (n - 2m - 1), a quadratic in theta whose coefficients
    are the winsorized moments ``sxx``, ``sxy``, ``syy`` and the body sums
    ``yb``, ``xb``.
    """
    h = c * c * (n - 2 * m) / (n - 2 * m - 1)
    return _hull_rows(h * sxx - xb * xb, h * sxy - xb * yb, h * syy - yb * yb, lo, hi)


def _winsorized_moments(ys, xs, m):
    """Centred second moments of the winsorized response and spend, row-wise."""
    n = ys.shape[1]
    wy = ys.copy()
    wx = xs.copy()
    if m:
        wy[:, :m] = ys[:, m:m + 1]
        wy[:, n - m:] = ys[:, n - m - 1:n - m]
        wx[:, :m] = xs[:, m:m + 1]
        wx[:, n - m:] = xs[:, n - m - 1:n - m]
    wy -= wy.mean(axis=1, keepdims=True)
    wx -= wx.mean(axis=1, keepdims=True)
    return (wx * wx).sum(axis=1), (wx * wy).sum(axis=1), (wy * wy).sum(axis=1)


# --------------------------------------------------------------------------
# the skip test: pieces with no theta of |T| <= c
# --------------------------------------------------------------------------

def _rounding(n: int) -> float:
    """k = gamma_{6n+48} = (6n + 48) u / (1 - (6n + 48) u), rounded up: the skip test's relative slack.

    gamma_j bounds the relative error of j roundings (Higham, "Accuracy and Stability of Numerical
    Algorithms", 2nd ed., SIAM, 2002, Lemma 3.1; Rump, "Verification methods: rigorous results using
    floating-point arithmetic", Acta Numerica 19 (2010) 287-449, Theorem 2.1).
    """
    g = (6 * n + 48) * _U
    return g / (1.0 - g) * (1.0 + 4.0 * _U)


def _spread(y: np.ndarray, x: np.ndarray) -> Tuple[float, float, float]:
    """S_xx, S_xy, S_yy: every pair's centred second moments, which bound the winsorized ones.

    Centred about the computed means. A sum of squares about any centre is at least the one about
    the mean, so the rounding of the means can only enlarge S(t) = S_yy - 2t S_xy + t^2 S_xx.
    """
    yc = y - y.mean()
    xc = x - x.mean()
    return float(xc @ xc), float(xc @ yc), float(yc @ yc)


def _spread_up(spread, lo, hi, n):
    """A double at least the winsorized residuals' centred sum of squares S_w on [lo, hi], row-wise.

    Inside a piece the residuals' order is fixed (Lemma 2), and winsorizing clamps each residual to
    the range of the body's, which never lengthens the distance between two of them. A centred sum of
    squares is the sum of the squared pairwise distances over 2n, so S_w(t) <= S(t), the all-pair
    spread from ``spread`` (:func:`_spread`), for every m. S is convex in t, so its larger end bounds
    it on the piece.

    Three allowances are added to S evaluated at the ends. (i) The centred data and the three sums of
    n products formed from them err by at most gamma_{n+2} times the sums of the terms' magnitudes
    (Rump 2010, Theorem 2.1, for any order of summation), and 2|t||Y_i X_i| <= Y_i^2 + t^2 X_i^2 puts
    the magnitudes of S_xy's terms under S_yy + t^2 S_xx; evaluating S at t rounds three times more.
    (ii) The sweep orders a piece at its midpoint, and a pair whose crossing rounds onto an end is out
    of order there by at most |X_i - X_j| gamma_3 |t| <= 2 gamma_3 |t| S_xx^(1/2). Each order
    statistic is then within that of the sorted one, so sqrt(S_w) moves by at most sqrt(n) times it,
    and S_w by at most (6 sqrt(n) gamma_3 + 4n gamma_3^2) (S_yy + t^2 S_xx). (iii) Below the normal
    range a product errs by at most eta / 2 more and a sum not at all (Rump 2010, eq. 2.3 and 2.4), at
    most (2n + 8) eta (1 + |t|)^2 in all. With k = :func:`_rounding`, k (S_yy + t^2 S_xx) covers (i),
    (ii) and the rounding of this bound's own evaluation, since 4n + 33 - 18 sqrt(n) > 0. An infinite
    end, or a bound that overflows, gives +inf.
    """
    sxx, sxy, syy = spread
    k = _rounding(n)
    fin = np.isfinite(lo) & np.isfinite(hi)
    ends = []
    with np.errstate(over="ignore", invalid="ignore"):
        for t in (np.where(fin, lo, 0.0), np.where(fin, hi, 0.0)):
            tt = t * (t * sxx)
            ends.append((syy - 2.0 * t * sxy) + tt + k * (syy + tt)
                        + (2 * n + 8) * _ETA * (1.0 + np.abs(t)) ** 2)
        up = np.maximum(ends[0], ends[1])
    return np.where(fin & np.isfinite(up), up, np.inf)


def _body_down(yb, xb, ay, ax, lo, hi, n):
    """A double at most the least B(t)^2 on [lo, hi], B(t) = yb - t xb the body's sum, row-wise.

    ``yb`` and ``xb`` are a piece's body sums from :func:`_body_sums`, and ``ay`` and ``ax`` the same
    sums of |Y_i| and |X_i|. B is linear in t, so where it has one strict sign at both ends its least
    magnitude on the piece is at an end. A body sum of N terms, added in any order, errs by at most
    gamma_{N-1} times the sum of their magnitudes (Rump 2010, Theorem 2.1), and evaluating B at t
    rounds twice more, with eta / 2 for a product below the normal range (eq. 2.3). The computed B(t)
    is so within gamma_{N+1} (ay + |t| ax) + eta of the exact one, and k (ay + |t| ax) + 2 eta,
    k = :func:`_rounding`, bounds that with room for the rounding of |B| less the bound and of its
    square; eta less covers the square's underflow. Where B may vanish on the piece, an end is
    infinite or the square overflows, the bound is 0.
    """
    k = _rounding(n)
    fin = np.isfinite(lo) & np.isfinite(hi)
    sign, low = [], []
    with np.errstate(over="ignore", invalid="ignore"):
        for t in (np.where(fin, lo, 0.0), np.where(fin, hi, 0.0)):
            b = yb - t * xb
            e = k * (ay + np.abs(t) * ax) + 2.0 * _ETA
            sign.append(np.where(b > e, 1, np.where(b < -e, -1, 0)))
            low.append(np.abs(b) - e)
        least = np.minimum(low[0], low[1])
        sq = least * least - _ETA
    certain = fin & (sign[0] != 0) & (sign[0] == sign[1]) & np.isfinite(sq)
    return np.where(certain, sq, 0.0)


def _threshold_up(c, n, m, s):
    """A double at least H s, H = c^2 (n - 2m) / (n - 2m - 1), for s >= 0, row-wise.

    H in floating point is within gamma_3 of H, and the product and the two operations after it round
    once each: 1 + 8u covers the six relative errors and 4 eta the products' underflow (Rump 2010,
    eq. 2.3). An overflow gives +inf.
    """
    h = c * c * (n - 2 * m) / (n - 2 * m - 1)
    with np.errstate(over="ignore"):
        return (h * s) * (1.0 + 8.0 * _U) + 4.0 * _ETA


def _certified(yb, xb, ay, ax, s_up, lo, hi, c, n, m):
    """Pieces on which |T| > c everywhere, row-wise: their winsorized moments are not needed.

    |T| <= c is H S_w - B^2 >= 0 (:func:`_hull_at`). A piece whose least B^2 exceeds H times the most
    S_w can take on it has no such theta. :func:`_body_down` bounds the first from below and
    :func:`_threshold_up` the second from above, given ``s_up`` from :func:`_spread_up`, so the
    comparison holds in exact arithmetic. A larger c only raises H, so a piece certified at a trim's
    largest threshold is certified at all of them.
    """
    return _body_down(yb, xb, ay, ax, lo, hi, n) > _threshold_up(c, n, m, s_up)


def _scan_rows(ys, xs, lo, hi, ms, crits, roots, flats, hulls, spread):
    """Accumulate roots, flat-piece candidates and interval hulls over rows.

    A row that :func:`_certified` clears at a trim's largest threshold adds nothing to that trim's
    hulls, and its winsorized moments are skipped.
    """
    n = ys.shape[1]
    yb_all = _body_sums(ys, ms)
    xb_all = _body_sums(xs, ms)
    if any(crits):
        ay_all = _body_sums(np.abs(ys), ms)
        ax_all = _body_sums(np.abs(xs), ms)
        s_up = _spread_up(spread, lo, hi, n)
    # each end's own rounding: a tolerance from the larger end would admit
    # roots far past a small one (by 100 at the end 0 of a piece that starts
    # at -1e12)
    tol_lo = _INSIDE_TOL * (1.0 + np.abs(lo))
    tol_hi = _INSIDE_TOL * (1.0 + np.abs(hi))
    for k, m in enumerate(ms):
        yb, xb = yb_all[k], xb_all[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = yb / xb
        ok = (xb != 0) & (r >= lo - tol_lo) & (r <= hi + tol_hi)
        roots[k].extend(r[ok].tolist())
        flat = np.flatnonzero((xb == 0) & (yb == 0))
        for f in flat:
            for end in (lo[f], hi[f]):
                if np.isfinite(end):
                    flats[k].append(float(end))
            for i in range(m, n - m):
                sx = xs[f, i] + xs[f, n - 1 - i]
                if sx != 0:
                    kink = (ys[f, i] + ys[f, n - 1 - i]) / sx
                    if lo[f] <= kink <= hi[f]:
                        flats[k].append(float(kink))
        if not crits[k]:
            continue
        keep = ~_certified(yb, xb, ay_all[k], ax_all[k], s_up, lo, hi, max(crits[k]), n, m)
        if not keep.any():
            continue
        sxx, sxy, syy = _winsorized_moments(ys[keep], xs[keep], m)
        for j, c in enumerate(crits[k]):
            least, most = _hull_at(c, n, m, sxx, sxy, syy, yb[keep], xb[keep], lo[keep], hi[keep])
            hulls[k][j][0] = min(hulls[k][j][0], float(least.min()))
            hulls[k][j][1] = max(hulls[k][j][1], float(most.max()))


def _sweep(y, x, ms, crits):
    """One pass over the pieces of Lemma 2 for every trim count in ``ms``.

    Returns, per m: candidate roots of (5.2) (unverified, possibly repeated),
    the candidates on pieces where the trimmed mean vanishes identically, and
    for each critical value in ``crits`` the hull (lo, hi) of |T| <= c.
    """
    n = y.size
    bps = _breakpoints(y, x)
    n_pieces = bps.size + 1
    lo_all = np.concatenate([[-np.inf], bps])
    hi_all = np.concatenate([bps, [np.inf]])
    roots = [[] for _ in ms]
    flats = [[] for _ in ms]
    hulls = [[[np.inf, -np.inf] for _ in cs] for cs in crits]
    spread = _spread(y, x)
    step = max(1, _BLOCK // max(n, 1))
    for start in range(0, n_pieces, step):
        stop = min(n_pieces, start + step)
        order = _piece_orders(y, x, bps, start, stop)
        _scan_rows(y[order], x[order], lo_all[start:stop], hi_all[start:stop],
                   ms, crits, roots, flats, hulls, spread)
        _scan_breakpoints(y, x, bps[start:stop], ms, roots)
    return roots, flats, hulls


def _scan_breakpoints(y, x, bps, ms, roots):
    """Breakpoints at which the trimmed mean, evaluated directly, vanishes.

    Crossings that differ by less than their rounding error merge into one
    breakpoint, and a root inside the merged sliver would be missed by the
    pieces on either side. Evaluating the trimmed mean at the breakpoint itself
    finds it; on data without such slivers this adds only roots the pieces
    already found.
    """
    if bps.size == 0:
        return
    eps = y[None, :] - bps[:, None] * x[None, :]
    order = np.argsort(eps, axis=1, kind="stable")
    sums = _body_sums(np.take_along_axis(eps, order, axis=1), ms)
    ay = _body_sums(np.abs(y)[order], ms)
    ax = _body_sums(np.abs(x)[order], ms)
    for k in range(len(ms)):
        size = ay[k] + np.abs(bps) * ax[k]
        roots[k].extend(bps[np.abs(sums[k]) <= _VERIFY_TOL * size].tolist())


def _body_size(y, x, m, t) -> float:
    """sum (|Y_i| + |t X_i|) over the pairs untrimmed at t.

    The rounding of the trimmed mean (5.2) and of D (5.3) at t is relative to
    this, the untrimmed terms only. A scale over every pair, trimmed ones
    included, is set by the pairs trimming exists to discard: one pair 1e12
    times the others makes it 1e12 times too loose.
    """
    e = y - t * x
    body = np.argsort(e, kind="stable")[m:y.size - m]
    return float(np.abs(y[body]).sum() + abs(t) * np.abs(x[body]).sum())


def _merge(values: np.ndarray) -> np.ndarray:
    """Sorted, with values within 1e-10 of their own magnitude merged.

    A root on a piece's end is found from both sides; the two copies differ by
    rounding only. Only verified roots are merged, so a merge never folds a
    root into a candidate that is not one.
    """
    if values.size == 0:
        return values
    v = np.sort(values)
    keep = [v[0]]
    for t in v[1:]:
        if abs(t - keep[-1]) > _INSIDE_TOL * max(abs(t), abs(keep[-1])):
            keep.append(t)
    return np.asarray(keep)


def _verified(y, x, m, cands: np.ndarray) -> np.ndarray:
    """Candidates at which the trimmed mean, evaluated directly, vanishes.

    "Vanishes" is relative to the untrimmed terms' size,
    sum (|Y_i| + |theta X_i|) over the body, which bounds the sum's rounding.
    """
    out = []
    n = y.size
    for t in cands:
        e = y - t * x
        body = np.argsort(e, kind="stable")[m:n - m]
        if abs(float(e[body].sum())) <= _VERIFY_TOL * _body_size(y, x, m, t):
            out.append(t)
    return np.asarray(out, dtype=float)


def _candidates(y, x, m, roots, flats) -> np.ndarray:
    return _merge(_verified(y, x, m, np.unique(np.asarray(list(roots) + list(flats), dtype=float))))


def _choose(y, x, m, cands: np.ndarray) -> float:
    """Eq. (5.4): the candidate with the least D; ties to the smallest.

    Two values of D within 1e-9 of the untrimmed terms' mean size,
    sum (|Y_i| + |theta X_i|) / (n - 2m) over the pairs untrimmed at theta, are
    a tie: D is a mean of n - 2m such terms, each with a rounding error of a few
    ulps of its size, and a difference below that does not order the two roots.
    """
    if cands.size == 0:
        raise MlsynthDataError(
            f"The trimmed mean (5.2) has no root with {m} pairs trimmed from each "
            "end: the untrimmed pairs' spend sums to zero on every piece where "
            "their response does not (Theorem 1's condition fails).")
    width = y.size - 2 * m
    best = float(cands[0])
    best_d = symmetric_norm(y - best * x, m)
    best_size = _body_size(y, x, m, best) / width
    for t in cands[1:]:
        d = symmetric_norm(y - t * x, m)
        size = _body_size(y, x, m, t) / width
        if d < best_d - _D_TIE * max(size, best_size):
            best, best_d, best_size = float(t), d, size
    return best


def _closed_form_ok(x: np.ndarray, m: int) -> bool:
    return m == 0 and math.fsum(x) != 0.0


# --------------------------------------------------------------------------
# public: roots, estimate, interval
# --------------------------------------------------------------------------

def _zeros_piecewise(y, x, m) -> np.ndarray:
    roots, flats, _ = _sweep(y, x, [m], [[]])
    return _candidates(y, x, m, roots[0], flats[0])


def trimmed_mean_zeros(y, x, m: int) -> np.ndarray:
    """The roots of eq. (5.2) that eq. (5.4) chooses between, increasing.

    Isolated roots, and on a piece where the trimmed mean is identically zero,
    the piece's finite ends and the points inside it where D of (5.3) bends.
    Raises :class:`MlsynthDataError` when there is none.
    """
    y, x = _validate(y, x)
    _check_trim(y.size, m)
    if _closed_form_ok(x, m):
        return np.array([math.fsum(y) / math.fsum(x)])
    cands = _zeros_piecewise(y, x, m)
    if cands.size == 0:
        _choose(y, x, m, cands)
    return cands


def estimate_iroas(y, x, m: int) -> float:
    """The Trimmed Match estimate with m pairs trimmed from each end, eq. (5.4).

    With m = 0 it is the empirical iROAS sum Y / sum X of eq. (3.3), computed
    in closed form.
    """
    y, x = _validate(y, x)
    _check_trim(y.size, m)
    if _closed_form_ok(x, m):
        return math.fsum(y) / math.fsum(x)
    return _choose(y, x, m, _zeros_piecewise(y, x, m))


def _interval_piecewise(y, x, m, c) -> Tuple[float, float]:
    roots, flats, hulls = _sweep(y, x, [m], [[c]])
    lo, hi = hulls[0][0]
    for t in _candidates(y, x, m, roots[0], flats[0]):
        lo, hi = min(lo, float(t)), max(hi, float(t))
    return lo, hi


def _interval_closed_form(y, x, c) -> Tuple[float, float]:
    """Eq. (5.7) with no trimming: one quadratic over the whole line."""
    n = y.size
    ys, xs = y[None, :], x[None, :]
    sxx, sxy, syy = _winsorized_moments(ys, xs, 0)
    yb, xb = math.fsum(y), math.fsum(x)
    least, most = _hull_at(c, n, 0, sxx, sxy, syy, yb, xb, np.array([-np.inf]), np.array([np.inf]))
    theta = yb / xb
    return min(float(least[0]), theta), max(float(most[0]), theta)


def confidence_interval(y, x, m: int, c: float) -> Tuple[float, float]:
    """Eq. (5.7): the least interval holding every theta with |T(theta)| <= c.

    Either end is infinite when |T| <= c holds arbitrarily far out, which
    happens when the spend differences are small or of mixed sign relative to
    their spread.
    """
    y, x = _validate(y, x)
    _check_trim(y.size, m)
    if _closed_form_ok(x, m):
        return _interval_closed_form(y, x, c)
    return _interval_piecewise(y, x, m, c)


# --------------------------------------------------------------------------
# the fit
# --------------------------------------------------------------------------

def _fit_grid(y, x, ms, crits):
    """Estimate and hulls for every m in ``ms`` from one sweep.

    Returns a list, per m, of (estimate or None, [(lo, hi) per critical value]).
    """
    out = []
    if all(_closed_form_ok(x, m) for m in ms):
        for m, cs in zip(ms, crits):
            th = math.fsum(y) / math.fsum(x)
            out.append((th, [_interval_closed_form(y, x, c) for c in cs]))
        return out
    roots, flats, hulls = _sweep(y, x, ms, crits)
    for k, m in enumerate(ms):
        cands = _candidates(y, x, m, roots[k], flats[k])
        if cands.size == 0:
            out.append((None, []))
            continue
        th = _choose(y, x, m, cands)
        ivs = []
        for lo, hi in hulls[k]:
            ivs.append((min(lo, float(cands.min())), max(hi, float(cands.max()))))
        out.append((th, ivs))
    return out


def _wilcoxon(eps: np.ndarray) -> Optional[float]:
    if not np.any(eps != 0):
        return None
    p = float(stats.wilcoxon(eps).pvalue)
    return p if math.isfinite(p) else None


def _trimmed_pairs(eps: np.ndarray, m: int) -> List[int]:
    if m == 0:
        return []
    order = np.argsort(eps, kind="stable")
    return sorted(int(i) for i in np.concatenate([order[:m], order[eps.size - m:]]))


def _reference_interval(theta, lo, hi, se, c):
    """The reference's interval, elementwise: clipped to +/- 1e10, and an interval
    wider than 1e6 standard errors replaced by the estimate +/- 3 c standard errors."""
    lo, hi = np.maximum(lo, -_REF_BOUND), np.minimum(hi, _REF_BOUND)
    wide = hi - lo > _REF_EXTREME_WIDTH * se
    half = se * c * _REF_NORMAL_MULTIPLIER
    return np.where(wide, theta - half, lo), np.where(wide, theta + half, hi)


def fit_trimmed_match(
    y,
    x,
    *,
    level: float = 0.90,
    trim_rate: Optional[float] = None,
    max_trim_rate: float = 0.25,
    rule: Rule = "paper",
) -> TrimmedMatchFit:
    """Trimmed Match on pair differences: estimate, interval and trim rate.

    Parameters
    ----------
    y, x : array-like
        Per-pair treatment-minus-control response and spend, eq. (3.1).
    level : float
        Confidence level of the reported interval.
    trim_rate : float, optional
        A fixed trim rate lambda; None chooses it from the data.
    max_trim_rate : float
        Largest trim rate the data-driven choice considers.
    rule : {"paper", "reference"}
        Chen and Au's rules, or google/trimmed_match's (module docstring).
        Any other value raises ``MlsynthConfigError``, before the data are
        checked, since the data's checks depend on the rule.
    """
    _check_rule(rule)
    y, x = _validate(y, x, rule)
    n = y.size
    _check_trim_rate(trim_rate, max_trim_rate)
    if rule == "reference":
        return _fit_reference(y, x, level, trim_rate, max_trim_rate)

    if trim_rate is not None:
        m = trim_count(trim_rate, n, "paper")
        _check_trim(n, m)
        c = critical_value(level, n, m, "paper")
        (th, ivs), = _fit_grid(y, x, [m], [[c]])
        if th is None:
            _choose(y, x, m, np.empty(0))
        lo, hi = ivs[0]
        cands = [TrimCandidate(trim_rate=trim_rate, trimmed_per_side=m, estimate=th,
                               ci_lower=lo, ci_upper=hi)]
        rate, data_driven = trim_rate, False
    else:
        ms, crits = _paper_search(n, level, max_trim_rate)
        grid = _fit_grid(y, x, ms, crits)
        cands = []
        for m, (th, ivs) in zip(ms, grid):
            if th is None:
                continue
            (slo, shi), (lo, hi) = ivs
            cands.append(TrimCandidate(trim_rate=m / n, trimmed_per_side=m, estimate=th,
                                       ci_lower=lo, ci_upper=hi, selection_width=shi - slo))
        if not cands:
            _choose(y, x, ms[0], np.empty(0))
        best = cands[0]
        for cand in cands[1:]:
            if cand.selection_width < best.selection_width:
                best = cand
        m, th, lo, hi = best.trimmed_per_side, best.estimate, best.ci_lower, best.ci_upper
        c = critical_value(level, n, m, "paper")
        rate, data_driven = best.trim_rate, True

    eps = y - th * x
    return TrimmedMatchFit(
        estimate=th, ci_lower=lo, ci_upper=hi, level=level, critical_value=c,
        rule="paper", trim_rate=rate, trimmed_per_side=m, max_trim_rate=max_trim_rate,
        data_driven=data_driven, std_error=None, n_pairs=n, candidates=cands,
        epsilons=eps.tolist(), trimmed_pairs=_trimmed_pairs(eps, m),
        wilcoxon_p=_wilcoxon(eps))


def _paper_search(n: int, level: float, max_trim_rate: float):
    """Section 6's grid: every m with m / n <= max_trim_rate and two pairs left.

    Each m carries two thresholds: the 50% interval's, whose width chooses m,
    and the reporting level's.
    """
    ms = [m for m in range(n) if m / n <= max_trim_rate and n - 2 * m >= 2]
    crits = [[critical_value(SELECTION_LEVEL, n, m, "paper"),
              critical_value(level, n, m, "paper")] for m in ms]
    return ms, crits


def _reference_grid(n: int, trim_rate: Optional[float], max_trim_rate: float):
    """The reference's trim rates and the m each trims: the fixed rate, or i / n up to its cap."""
    cap = min(0.5 - 1.0 / n, max_trim_rate)
    cap = _REF_MAX_TRIM if cap >= _REF_MAX_TRIM else max(cap, 0.0)
    if trim_rate is not None:
        if trim_rate > cap:
            raise MlsynthConfigError(
                f"trim_rate {trim_rate} exceeds the reference's cap of {cap} for "
                f"{n} pairs (min(0.5 - 1/n, max_trim_rate, 0.30)).")
        rates = [trim_rate]
    else:
        rates = []
        for i in range(int(math.ceil(cap * n)) + 1):
            rate = i / n
            if rate > cap:
                break
            rates.append(rate)
    ms = [trim_count(r, n, "reference") for r in rates]
    for m in ms:
        _check_trim(n, m)
    return rates, ms


def _fit_reference(y, x, level, trim_rate, max_trim_rate) -> TrimmedMatchFit:
    n = y.size
    rates, ms = _reference_grid(n, trim_rate, max_trim_rate)
    c = critical_value(level, n, 0, "reference")
    uniq = sorted(set(ms))
    grid = dict(zip(uniq, _fit_grid(y, x, uniq, [[c] for _ in uniq])))
    cands = []
    for rate, m in zip(rates, ms):
        th, ivs = grid[m]
        if th is None:
            _choose(y, x, m, np.empty(0))
        se = reference_std_error(y, x, m, th)
        lo, hi = (float(v) for v in _reference_interval(th, ivs[0][0], ivs[0][1], se, c))
        cands.append(TrimCandidate(trim_rate=rate, trimmed_per_side=m, estimate=th,
                                   ci_lower=lo, ci_upper=hi, std_error=se))
    if trim_rate is not None:
        best = cands[0]
    else:
        least = min(cd.std_error for cd in cands)
        best = next(cd for cd in cands if cd.std_error <= (1.0 + _REF_SE_SLACK / math.sqrt(n)) * least)
    eps = y - best.estimate * x
    return TrimmedMatchFit(
        estimate=best.estimate, ci_lower=best.ci_lower, ci_upper=best.ci_upper,
        level=level, critical_value=c, rule="reference", trim_rate=best.trim_rate,
        trimmed_per_side=best.trimmed_per_side, max_trim_rate=max_trim_rate,
        data_driven=trim_rate is None, std_error=best.std_error, n_pairs=n,
        candidates=cands, epsilons=eps.tolist(),
        trimmed_pairs=_trimmed_pairs(eps, best.trimmed_per_side), wilcoxon_p=_wilcoxon(eps))


# --------------------------------------------------------------------------
# many draws that share one spend difference
# --------------------------------------------------------------------------

def _batch_inputs(Y, x) -> Tuple[np.ndarray, float]:
    try:
        Y = np.asarray(Y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MlsynthDataError(
            f"The responses must be a numeric array, one row per draw: {exc}") from exc
    if Y.ndim != 2:
        raise MlsynthDataError(
            "The responses must be a two-dimensional array, one row per draw and one "
            f"column per pair; got {Y.ndim} dimension(s).")
    what = ("The batched fit takes one spend difference shared by every pair, a real "
            f"number; got {x!r}.")
    if np.ndim(x) != 0:
        raise MlsynthDataError(what)
    try:
        x = float(x)
    except (TypeError, ValueError) as exc:
        raise MlsynthDataError(what) from exc
    return Y, x


def _batch_grid(Y, ys, xrow, ms, crits):
    """:func:`_fit_grid` on every row of ``Y`` at once, every pair's spend ``xrow[0]``.

    ``ys`` is ``Y`` with each row sorted. Returns ``(est, ok, ivs)``: ``est``
    and ``ok`` of shape (len(ms), rows), and ``ivs[k][j]`` the arrays
    (lo, hi) at ``crits[k][j]``. ``ok[k, r]`` is False where row r's root at
    ``ms[k]`` fails the direct check of :func:`_verified`, the case
    :func:`_fit_grid` reports as None.

    With one spend difference the residuals Y_i - theta x keep the order of Y
    for every theta, since rounding a difference with a common term is
    monotone, so the sorted rows are the residuals' order on the one piece
    there is. On it the root of (5.2) is the ratio of the body sums (5.5), and
    the direct check sums that piece's body residuals in the same order as
    :func:`_verified`.
    """
    R, n = Y.shape
    est = np.empty((len(ms), R))
    ok = np.ones((len(ms), R), dtype=bool)
    ivs = [[None] * len(cs) for cs in crits]
    lo, hi = np.full(R, -np.inf), np.full(R, np.inf)
    xs = np.broadcast_to(xrow, Y.shape)
    if all(_closed_form_ok(xrow, m) for m in ms):
        # m = 0 the only trim: eq. (3.3) with exact sums, as _interval_closed_form
        xb = math.fsum(xrow)
        yb = np.array([math.fsum(row) for row in Y], dtype=float)
        sxx, sxy, syy = _winsorized_moments(Y, xs, 0)
        for k, cs in enumerate(crits):
            est[k] = yb / xb
            for j, c in enumerate(cs):
                least, most = _hull_at(c, n, 0, sxx, sxy, syy, yb, xb, lo, hi)
                ivs[k][j] = (np.minimum(least, est[k]), np.maximum(most, est[k]))
        return est, ok, ivs
    yb_all, xb_all = _body_sums(ys, ms), _body_sums(xs, ms)
    for k, m in enumerate(ms):
        yb, xb = yb_all[k], xb_all[k]
        body = slice(m, n - m)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            r = yb / xb
            e = ys[:, body] - r[:, None] * xs[:, body]
            size = np.abs(ys[:, body]).sum(axis=1) + np.abs(r) * np.abs(xs[:, body]).sum(axis=1)
            ok[k] = np.abs(e.sum(axis=1)) <= _VERIFY_TOL * size
        est[k] = r
        if crits[k]:
            sxx, sxy, syy = _winsorized_moments(ys, xs, m)
            for j, c in enumerate(crits[k]):
                least, most = _hull_at(c, n, m, sxx, sxy, syy, yb, xb, lo, hi)
                ivs[k][j] = (np.minimum(least, r), np.maximum(most, r))
    return est, ok, ivs


def _raise_no_root(Y, xrow, fails, ms) -> None:
    """Raise the error the first failing row's fit raises: no root at ``ms[k]`` where ``fails[k, r]``."""
    rows = np.flatnonzero(fails.any(axis=0))
    if rows.size:
        r = int(rows[0])
        _choose(Y[r], xrow, ms[int(np.argmax(fails[:, r]))], np.empty(0))


def _frozen(values, dtype=np.float64) -> np.ndarray:
    out = np.array(values, dtype=dtype)
    out.setflags(write=False)
    return out


def fit_trimmed_match_batch(
    Y,
    x,
    *,
    level: float = 0.90,
    trim_rate: Optional[float] = None,
    max_trim_rate: float = 0.25,
    rule: Rule = "paper",
) -> TrimmedMatchBatch:
    """Trimmed Match on every row of ``Y``, with one spend difference shared by every pair.

    Row r of ``Y`` holds one draw of the pairs' response differences, eq.
    (3.1), and every pair of every draw has the spend difference ``x``: a
    power simulation's case, where the coins change the responses and the
    budget fixes the spend. Row r of the result is
    ``fit_trimmed_match(Y[r], np.full(n, x), ...)`` exactly, and an input on
    which the rows' fits would raise raises the error the first of them would.

    Lemma 2's breakpoints theta_ij = (Y_j - Y_i) / (X_j - X_i) need two pairs
    with different spend, so with one spend difference there are none: the
    residuals Y_i - theta x keep the order of Y on the whole line, the trimmed
    mean (5.2) is linear there, its root is the ratio of the untrimmed sums
    (5.5), and the interval (5.7) is the hull of one quadratic. Each row is
    sorted once, and every m's sums, winsorized moments and interval are
    formed for all rows together, by the kernels :func:`fit_trimmed_match`
    applies to its one piece; the critical values are computed once per m,
    not once per row. As there, a root is kept only when the trimmed sum of
    its residuals, evaluated directly, vanishes to the untrimmed terms'
    rounding, and when m = 0 is the only trim the estimate is the closed form
    sum Y / sum X of eq. (3.3) with exact sums.

    Parameters
    ----------
    Y : array-like, shape (R, n)
        One row of per-pair response differences per draw. R may be 0.
    x : float
        The spend difference of every pair.
    level, trim_rate, max_trim_rate, rule
        As for :func:`fit_trimmed_match`.

    Raises
    ------
    MlsynthDataError
        ``Y`` is not a numeric two-dimensional array, ``x`` is not one real
        number, or the rows' fits would raise one.
    MlsynthConfigError
        ``rule`` is neither ``"paper"`` nor ``"reference"``, whatever the
        data; or the rows' fits would raise one: a fixed trim rate above
        ``max_trim_rate``, or above the reference's cap.
    """
    _check_rule(rule)
    Y, x = _batch_inputs(Y, x)
    R, n = Y.shape
    xrow = np.full(n, x)
    kw = dict(level=level, trim_rate=trim_rate, max_trim_rate=max_trim_rate, rule=rule)
    # the rows' fits check, in their order: the rule, the first row with the
    # shared inputs, the other arguments, then each later row's responses
    _validate(Y[0] if R else np.zeros(n), xrow, rule)
    _check_trim_rate(trim_rate, max_trim_rate)
    if rule == "reference":
        rates, ms = _reference_grid(n, trim_rate, max_trim_rate)
    elif trim_rate is not None:
        ms = [trim_count(trim_rate, n, "paper")]
        _check_trim(n, ms[0])
    else:
        ms, crits = _paper_search(n, level, max_trim_rate)
    bad = np.flatnonzero(~np.all(np.isfinite(Y), axis=1))
    if bad.size:
        # one row at a time, the rows before the first non-finite one are
        # fitted first, so an error among them comes first
        fit_trimmed_match_batch(Y[:bad[0]], x, **kw)
        raise MlsynthDataError(_FINITE)

    ys = np.sort(Y, axis=1)
    cols = np.arange(R)
    std_error = None
    if rule == "reference":
        c = critical_value(level, n, 0, "reference")
        uniq = sorted(set(ms))
        est, ok, ivs = _batch_grid(Y, ys, xrow, uniq, [[c] for _ in uniq])
        idx = [uniq.index(m) for m in ms]
        _raise_no_root(Y, xrow, ~ok[idx], ms)
        xs = np.broadcast_to(xrow, Y.shape)
        se_at = [_reference_se_sorted(ys - est[k][:, None] * xs, xs, m) for k, m in enumerate(uniq)]
        th = est[idx]
        se = np.array([se_at[k] for k in idx]).reshape(len(ms), R)
        bounds = [_reference_interval(est[k], ivs[k][0][0], ivs[k][0][1], se_at[k], c) for k in idx]
        least = se.min(axis=0)
        best = np.argmax(se <= (1.0 + _REF_SE_SLACK / math.sqrt(n)) * least, axis=0)
        estimate = th[best, cols]
        ci_lower = np.array([b[0] for b in bounds]).reshape(len(ms), R)[best, cols]
        ci_upper = np.array([b[1] for b in bounds]).reshape(len(ms), R)[best, cols]
        crit = np.full(R, c)
        rate = np.asarray(rates, dtype=float)[best]
        trimmed = np.asarray(ms)[best]
        std_error = _frozen(se[best, cols])
    elif trim_rate is not None:
        c = critical_value(level, n, ms[0], "paper")
        est, ok, ivs = _batch_grid(Y, ys, xrow, ms, [[c]])
        _raise_no_root(Y, xrow, ~ok, ms)
        estimate, (ci_lower, ci_upper) = est[0], ivs[0][0]
        crit, rate, trimmed = np.full(R, c), np.full(R, trim_rate), np.full(R, ms[0])
    else:
        est, ok, ivs = _batch_grid(Y, ys, xrow, ms, crits)
        _raise_no_root(Y, xrow, ~ok.any(axis=0)[None, :], ms)
        # section 6: the first m whose 50% interval is strictly narrowest
        best = np.full(R, -1)
        narrowest = np.full(R, np.inf)
        for k in range(len(ms)):
            width = ivs[k][0][1] - ivs[k][0][0]
            take = ok[k] & ((best < 0) | (width < narrowest))
            best[take] = k
            narrowest[take] = width[take]
        estimate = est[best, cols]
        ci_lower = np.array([ivs[k][1][0] for k in range(len(ms))]).reshape(len(ms), R)[best, cols]
        ci_upper = np.array([ivs[k][1][1] for k in range(len(ms))]).reshape(len(ms), R)[best, cols]
        crit = np.asarray([cs[1] for cs in crits])[best]
        trimmed = np.asarray(ms)[best]
        rate = trimmed / n
    return TrimmedMatchBatch(
        estimate=_frozen(estimate), ci_lower=_frozen(ci_lower), ci_upper=_frozen(ci_upper),
        critical_value=_frozen(crit), trim_rate=_frozen(rate),
        trimmed_per_side=_frozen(trimmed, np.int64), std_error=std_error, level=level,
        rule=rule, max_trim_rate=max_trim_rate, data_driven=trim_rate is None, n_pairs=n,
        spend_difference=x)
