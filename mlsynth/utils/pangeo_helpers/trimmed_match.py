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
and its root is the ratio of the untrimmed sums, eq. (5.5). The compiled
sweep of :mod:`.trimmed_sweep` walks the crossings once, in sorted order, for
every trim at the same time, carries each trim's sums across the swaps, and
recomputes a piece exactly only where a screen with rigorous rounding bounds
cannot decide it; a piece whose ratio falls inside it holds a root, and several
roots are decided by the symmetric norm D of eq. (5.3), eq. (5.4). With no trimming every piece has the same body, and the root
is the closed form sum Y / sum X of eq. (3.3).

The interval inverts the studentized trimmed mean T of eq. (5.6): it is the
least interval holding every theta with |T(theta)| <= c, eq. (5.7). Inside a
piece, |T| <= c is the quadratic inequality
H sum (w - wbar)^2 - (sum of the body)^2 >= 0, with w the winsorized residuals
and H = c^2 (n - 2m) / (n - 2m - 1) (the appendix's section A.2 states the
reduction and omits the details). Its coefficients are formed from centred
winsorized data, two passes, not from raw sums of squares. Most pieces lie
far from the interval: where the body's sum keeps one sign on a piece and its
least square exceeds H times the most the winsorized spread can be on it,
|T| > c holds on the whole piece, and the sweep skips that piece's winsorized
moments. The bounds carry their rounding, so a skipped piece holds no point of
the interval in exact arithmetic.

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
from functools import lru_cache
from typing import List, Literal, Optional, Sequence, Tuple, get_args

import numpy as np
from scipy import stats

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import signed_rank, trimmed_sweep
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

#: A candidate is a root when the trimmed sum of its residuals, evaluated
#: directly, is within this fraction of the untrimmed terms' size.
_VERIFY_TOL = trimmed_sweep.VERIFY_TOL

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
        return _quantile(0.5 + 0.5 * level, None)
    return _quantile(0.5 + 0.5 * level, n - 2 * m - 1)


@lru_cache(maxsize=4096)
def _quantile(q: float, df: Optional[int]) -> float:
    """The q quantile of the standard normal (``df`` None) or of Student t with ``df`` degrees of freedom, kept
    once computed: a fit asks for the same few thresholds at every trim, and every draw of a power study asks
    again."""
    return float(stats.norm.ppf(q) if df is None else stats.t.ppf(q, df))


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


def _sum(a: np.ndarray) -> np.ndarray:
    """Row sums added left to right, as the compiled sweep adds them, so that a sum here and the same sum
    there round alike."""
    if a.shape[1] == 0:  # pragma: no cover - every sum taken here covers a body of at least two pairs
        return np.zeros(a.shape[0])
    return np.cumsum(a, axis=1)[:, -1]


def _reference_se_sorted(r: np.ndarray, dx: np.ndarray, m: int) -> np.ndarray:
    """:func:`reference_std_error` row-wise, from residuals in increasing order.

    ``dx`` holds each residual's pair's spend difference. The squares of
    scalars are products: a scalar ``** 2`` goes through the C library's
    ``pow``, which misrounds some squares (0.09% of random doubles here),
    while an array's ``** 2`` and a product are correctly rounded.
    """
    n = r.shape[1]
    lo, hi = m, n - 1 - m
    ss = m * (r[:, lo] * r[:, lo] + r[:, hi] * r[:, hi]) + _sum(r[:, lo:hi + 1] ** 2)
    mean_cost = _sum(dx[:, lo:hi + 1]) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(ss / (mean_cost * mean_cost * n) / n)
    return np.where(mean_cost == 0.0, math.inf, se)


# --------------------------------------------------------------------------
# one piece's interval, row-wise: the closed form and the batched fit
# --------------------------------------------------------------------------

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


def _hull_at(c, n, m, sxx, sxy, syy, yb, xb, lo, hi, ys, xs):
    """The hull in [lo, hi] of |T| <= c, eq. (5.7), on pieces with m trimmed, row-wise.

    |T| <= c is H sum (w - wbar)^2 - (sum of the body)^2 >= 0 with
    H = c^2 (n - 2m) / (n - 2m - 1), a quadratic in theta whose coefficients
    are the winsorized moments ``sxx``, ``sxy``, ``syy`` and the body sums
    ``yb``, ``xb``. The rows ``ys`` and ``xs``, in rank order, give the
    coefficients whose signs decide an infinite end exactly
    (:func:`.trimmed_sweep._coefs`).
    """
    h = c * c * (n - 2 * m) / (n - 2 * m - 1)
    qa = np.array(h * sxx - xb * xb, dtype=float).reshape(-1)
    qb = np.array(h * sxy - xb * yb, dtype=float).reshape(-1)
    qc = np.array(h * syy - yb * yb, dtype=float).reshape(-1)
    # only qa can start the exact check (qb and qc are checked when qa is exactly zero); twice the kernel's
    # bound over the whole row is a superset of its rows, and the kernel checks each again
    big = np.max(np.abs(xs), axis=1)
    j = 2 * n + 16
    gamma = j * trimmed_sweep.U / (1.0 - j * trimmed_sweep.U) * (1.0 + 4.0 * trimmed_sweep.U)
    bound = gamma * (32.0 * h * n + 8.0 * n * n) * big * big + 64.0 * n * n * trimmed_sweep.ETA
    near = np.flatnonzero(np.abs(qa) <= 2.0 * bound)
    if near.size:
        sa, sb, sc = qa[near], qb[near], qc[near]
        trimmed_sweep._coefs_rows(np.ascontiguousarray(ys[near]), np.ascontiguousarray(xs[near]), m, float(c),
                                  sa, sb, sc)
        qa[near], qb[near], qc[near] = sa, sb, sc
    return _hull_rows(qa, qb, qc, lo, hi)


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
    wy -= (_sum(wy) / n)[:, None]
    wx -= (_sum(wx) / n)[:, None]
    return _sum(wx * wx), _sum(wx * wy), _sum(wy * wy)


def _closed_form_ok(x: np.ndarray, m: int) -> bool:
    return m == 0 and math.fsum(x) != 0.0


# --------------------------------------------------------------------------
# public: roots, estimate, interval
# --------------------------------------------------------------------------

def _no_root(m: int) -> None:
    raise MlsynthDataError(
        f"The trimmed mean (5.2) has no root with {m} pairs trimmed from each "
        "end: the untrimmed pairs' spend sums to zero on every piece where "
        "their response does not (Theorem 1's condition fails).")


def _grid(y, x, ms, crits):
    """:func:`.trimmed_sweep.sweep` on lists: ``crits[k]`` holds trim ``ms[k]``'s thresholds."""
    width = max([len(cs) for cs in crits] + [1])
    crit = np.full((len(ms), width), np.nan)
    for k, cs in enumerate(crits):
        crit[k, :len(cs)] = cs
    return trimmed_sweep.sweep(y, x, np.asarray(ms, dtype=np.int64), crit, vtol=_VERIFY_TOL)


def _zeros_piecewise(y, x, m) -> np.ndarray:
    vals = _grid(y, x, [m], [[]])[5]
    return np.array(vals, dtype=float)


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
        _no_root(m)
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
    est = float(_grid(y, x, [m], [[]])[0][0])
    if math.isnan(est):
        _no_root(m)
    return est


def _interval_piecewise(y, x, m, c) -> Tuple[float, float]:
    _, _, cmin, cmax, hulls, *_ = _grid(y, x, [m], [[c]])
    return min(float(hulls[0, 0, 0]), float(cmin[0])), max(float(hulls[0, 0, 1]), float(cmax[0]))


def _interval_closed_form(y, x, c) -> Tuple[float, float]:
    """Eq. (5.7) with no trimming: one quadratic over the whole line."""
    n = y.size
    ys, xs = y[None, :], x[None, :]
    sxx, sxy, syy = _winsorized_moments(ys, xs, 0)
    yb, xb = math.fsum(y), math.fsum(x)
    least, most = _hull_at(c, n, 0, sxx, sxy, syy, yb, xb, np.array([-np.inf]), np.array([np.inf]), ys, xs)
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
    """Estimate, intervals and standard error for every m in ``ms`` from one sweep.

    Returns a list, per m, of (estimate or None, [(lo, hi) per critical value],
    :func:`reference_std_error` at the estimate or None).
    """
    out = []
    if all(_closed_form_ok(x, m) for m in ms):
        for m, cs in zip(ms, crits):
            th = math.fsum(y) / math.fsum(x)
            out.append((th, [_interval_closed_form(y, x, c) for c in cs], reference_std_error(y, x, m, th)))
        return out
    est, se, cmin, cmax, hulls, *_ = _grid(y, x, ms, crits)
    for k, cs in enumerate(crits):
        if math.isnan(est[k]):
            out.append((None, [], None))
            continue
        ivs = [(min(float(hulls[k, j, 0]), float(cmin[k])), max(float(hulls[k, j, 1]), float(cmax[k])))
               for j in range(len(cs))]
        out.append((float(est[k]), ivs, float(se[k])))
    return out


def _wilcoxon(eps: np.ndarray) -> Optional[float]:
    """Two-sided signed-rank p-value of the residuals (:func:`.signed_rank.signed_rank_p`); None when all are 0."""
    p = signed_rank.signed_rank_p(eps)
    return None if math.isnan(p) else p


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
        (th, ivs, _), = _fit_grid(y, x, [m], [[c]])
        if th is None:
            _no_root(m)
        lo, hi = ivs[0]
        cands = [TrimCandidate(trim_rate=trim_rate, trimmed_per_side=m, estimate=th,
                               ci_lower=lo, ci_upper=hi)]
        rate, data_driven = trim_rate, False
    else:
        ms, crits = _paper_search(n, level, max_trim_rate)
        grid = _fit_grid(y, x, ms, crits)
        cands = []
        for m, (th, ivs, _) in zip(ms, grid):
            if th is None:
                continue
            (slo, shi), (lo, hi) = ivs
            cands.append(TrimCandidate(trim_rate=m / n, trimmed_per_side=m, estimate=th,
                                       ci_lower=lo, ci_upper=hi, selection_width=shi - slo))
        if not cands:
            _no_root(ms[0])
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
    if all(_closed_form_ok(x, m) for m in uniq):
        (th0, ((lo0, hi0),), se0), = _fit_grid(y, x, uniq, [[c]])
        th, raw_lo, raw_hi, se = (np.full(len(ms), v) for v in (th0, lo0, hi0, se0))
    else:
        # the sweep's arrays read directly, one row per trim: the interval (5.7) is the hull of |T| <= c with
        # the roots it was found from
        est, se_all, cmin, cmax, hulls, *_ = _grid(y, x, uniq, [[c]] * len(uniq))
        idx = np.searchsorted(uniq, ms)
        th = est[idx]
        if np.isnan(th).any():
            _no_root(ms[int(np.flatnonzero(np.isnan(th))[0])])
        raw_lo = np.minimum(hulls[idx, 0, 0], cmin[idx])
        raw_hi = np.maximum(hulls[idx, 0, 1], cmax[idx])
        se = se_all[idx]
    lo, hi = _reference_interval(th, raw_lo, raw_hi, se, c)
    cands = [TrimCandidate(trim_rate=rate, trimmed_per_side=m, estimate=e, ci_lower=a, ci_upper=b, std_error=s)
             for rate, m, e, a, b, s in zip(rates, ms, th.tolist(), lo.tolist(), hi.tolist(), se.tolist())]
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

    ``ys`` is ``Y`` with each row sorted. Returns ``(est, ok, ivs, se)``: ``est``,
    ``ok`` and ``se`` of shape (len(ms), rows), and ``ivs[k][j]`` the arrays
    (lo, hi) at ``crits[k][j]``. ``ok[k, r]`` is False where row r's root at
    ``ms[k]`` fails the direct check, the case :func:`_fit_grid` reports as None,
    and ``se`` is :func:`reference_std_error` at the root.

    With one spend difference the residuals Y_i - theta x keep the order of Y
    for every theta, since rounding a difference with a common term is
    monotone, so the sorted rows are the residuals' order on the one piece
    there is. On it the root of (5.2) is the ratio of the body sums (5.5). Each
    row is scaled to unit size by powers of two and every sum is added left to
    right, as :func:`.trimmed_sweep.sweep` does for one row, so the two give the
    same numbers.
    """
    R, n = Y.shape
    est = np.empty((len(ms), R))
    ok = np.ones((len(ms), R), dtype=bool)
    se = np.empty((len(ms), R))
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
            se[k] = _reference_se_sorted(ys - est[k][:, None] * xs, xs, 0)
            for j, c in enumerate(cs):
                least, most = _hull_at(c, n, 0, sxx, sxy, syy, yb, xb, lo, hi, Y, xs)
                ivs[k][j] = (np.minimum(least, est[k]), np.maximum(most, est[k]))
        return est, ok, ivs, se
    big = np.max(np.abs(ys), axis=1) if n else np.zeros(R)
    ey = np.where(big > 0, np.frexp(big)[1], 0)
    ex = int(np.frexp(abs(float(xrow[0])))[1]) if n and xrow[0] != 0 else 0
    ysc = np.ldexp(ys, -ey[:, None])
    xsc = np.broadcast_to(np.ldexp(xrow, -ex), Y.shape)
    back = (ey - ex)[None, :]
    for k, m in enumerate(ms):
        body = slice(m, n - m)
        yb, xb = _sum(ysc[:, body]), _sum(xsc[:, body])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            r = yb / xb
            e = ysc - r[:, None] * xsc
            size = _sum(np.abs(ysc[:, body])) + np.abs(r) * _sum(np.abs(xsc[:, body]))
            ok[k] = np.abs(_sum(e[:, body])) <= _VERIFY_TOL * size
        est[k] = r
        se[k] = _reference_se_sorted(e, xsc, m)
        if crits[k]:
            sxx, sxy, syy = _winsorized_moments(ysc, xsc, m)
            for j, c in enumerate(crits[k]):
                least, most = _hull_at(c, n, m, sxx, sxy, syy, yb, xb, lo, hi, ysc, xsc)
                ivs[k][j] = (np.ldexp(np.minimum(least, r), back[0]), np.ldexp(np.maximum(most, r), back[0]))
    return np.ldexp(est, back), ok, ivs, np.ldexp(se, back)


def _raise_no_root(Y, xrow, fails, ms) -> None:
    """Raise the error the first failing row's fit raises: no root at ``ms[k]`` where ``fails[k, r]``."""
    rows = np.flatnonzero(fails.any(axis=0))
    if rows.size:
        r = int(rows[0])
        _no_root(ms[int(np.argmax(fails[:, r]))])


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
        est, ok, ivs, se_at = _batch_grid(Y, ys, xrow, uniq, [[c] for _ in uniq])
        idx = [uniq.index(m) for m in ms]
        _raise_no_root(Y, xrow, ~ok[idx], ms)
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
        est, ok, ivs, _ = _batch_grid(Y, ys, xrow, ms, [[c]])
        _raise_no_root(Y, xrow, ~ok, ms)
        estimate, (ci_lower, ci_upper) = est[0], ivs[0][0]
        crit, rate, trimmed = np.full(R, c), np.full(R, trim_rate), np.full(R, ms[0])
    else:
        est, ok, ivs, _ = _batch_grid(Y, ys, xrow, ms, crits)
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
