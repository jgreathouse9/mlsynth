"""Tests for the Trimmed Match core (Chen and Au 2022, AOAS 16(1) 1-20).

The oracle below solves (5.2)-(5.4) and the interval (5.7) in exact rational
arithmetic: it enumerates the breakpoints theta_ij of Lemma 2, orders the
residuals inside each piece exactly, and keeps every root of the trimmed mean
with its symmetric norm D. The float implementation is checked against it, and
against the reference implementation's own test fixtures (google/trimmed_match,
``core/estimator_test.cc`` and ``estimator_test.py``) under ``rule="reference"``.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from scipy import stats

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import trimmed_match as core
from mlsynth.utils.pangeo_helpers import trimmed_sweep as sweep_mod
from mlsynth.utils.pangeo_helpers.trimmed_match import (
    confidence_interval,
    critical_value,
    estimate_iroas,
    fit_trimmed_match,
    reference_std_error,
    studentized_trimmed_mean,
    symmetric_norm,
    trim_count,
    trimmed_mean,
    trimmed_mean_zeros,
)


# --------------------------------------------------------------------------
# exact oracle
# --------------------------------------------------------------------------

def _pieces(Y, X):
    """Breakpoints of Lemma 2 and one exact interior point per piece."""
    n = len(Y)
    bps = sorted({(Y[j] - Y[i]) / (X[j] - X[i])
                  for i in range(n) for j in range(i + 1, n) if X[i] != X[j]})
    if not bps:
        return [(None, None, Fraction(0))]
    out = [(None, bps[0], bps[0] - 1)]
    out += [(a, b, (a + b) / 2) for a, b in zip(bps, bps[1:])]
    out.append((bps[-1], None, bps[-1] + 1))
    return out


def _inside(r, lo, hi):
    return (lo is None or r >= lo) and (hi is None or r <= hi)


def _exact_d(Y, X, m, t):
    e = sorted(Y[i] - t * X[i] for i in range(len(Y)))
    n = len(e)
    return sum(abs(e[i] + e[n - 1 - i]) for i in range(m, n - m)) / (n - 2 * m)


def _oracle_roots(y, x, m):
    """Every root of (5.2) (isolated) and, on flat pieces, the D candidates."""
    Y = [Fraction(v) for v in y]
    X = [Fraction(v) for v in x]
    n = len(Y)
    roots, flat = set(), set()
    for lo, hi, t in _pieces(Y, X):
        order = sorted(range(n), key=lambda i: (Y[i] - t * X[i], i))
        body = order[m:n - m]
        yb = sum(Y[i] for i in body)
        xb = sum(X[i] for i in body)
        if xb != 0:
            r = yb / xb
            if _inside(r, lo, hi):
                roots.add(r)
        elif yb == 0:
            for end in (lo, hi):
                if end is not None:
                    flat.add(end)
            for k in range(m, n - m):
                a, b = order[k], order[n - 1 - k]
                sx = X[a] + X[b]
                if sx != 0:
                    kink = (Y[a] + Y[b]) / sx
                    if _inside(kink, lo, hi):
                        flat.add(kink)
    return roots, flat, Y, X


def _exact_q(Y, X, m, H, t):
    """H * sum (w - wbar)^2 - S1^2 at rational t: |T(t)| <= c iff q >= 0."""
    n = len(Y)
    e = sorted(Y[i] - t * X[i] for i in range(n))
    w = [e[m]] * m + e[m:n - m] + [e[n - m - 1]] * m
    wbar = sum(w) / n
    s1 = sum(e[m:n - m])
    return H * sum((v - wbar) ** 2 for v in w) - s1 * s1, \
        H * sum((v - wbar) ** 2 for v in w) + s1 * s1


def _q_scale(Y, X, m, H, t):
    """The size of q's terms at t: what rounding in q is relative to.

    q at an interval's end vanishes only to the rounding of its terms. At a
    tangent end, where q has a double root, q and its value-size from _exact_q
    both shrink quadratically in the distance from the root, so the endpoint
    is checked against this instead.
    """
    n = len(Y)
    order = sorted(range(n), key=lambda i: (Y[i] - t * X[i], i))
    w = [order[m]] * m + order[m:n - m] + [order[n - m - 1]] * m
    terms = [abs(Y[i]) + abs(t * X[i]) for i in w]
    body = sum(abs(Y[i]) + abs(t * X[i]) for i in order[m:n - m])
    return H * sum(v * v for v in terms) + body * body


def _exact_feasible_at_infinity(Y, X, m, H, sign):
    """Whether q >= 0 as theta -> sign * infinity, from the exact coefficients."""
    n = len(Y)
    # limit order: theta -> -inf sorts by x ascending, +inf by x descending,
    # ties by y ascending
    key = (lambda i: (X[i], Y[i])) if sign < 0 else (lambda i: (-X[i], Y[i]))
    order = sorted(range(n), key=key)
    yw = [Y[order[m]]] * m + [Y[i] for i in order[m:n - m]] + [Y[order[n - m - 1]]] * m
    xw = [X[order[m]]] * m + [X[i] for i in order[m:n - m]] + [X[order[n - m - 1]]] * m
    ym, xm = sum(yw) / n, sum(xw) / n
    sxx = sum((v - xm) ** 2 for v in xw)
    sxy = sum((u - ym) * (v - xm) for u, v in zip(yw, xw))
    syy = sum((u - ym) ** 2 for u in yw)
    yb = sum(Y[i] for i in order[m:n - m])
    xb = sum(X[i] for i in order[m:n - m])
    a = H * sxx - xb * xb
    b = H * sxy - xb * yb
    c = H * syy - yb * yb
    if a != 0:
        return a > 0
    if b != 0:
        return (b < 0) if sign > 0 else (b > 0)
    return c >= 0


# --------------------------------------------------------------------------
# strategies
# --------------------------------------------------------------------------

def _panel(min_n=2, max_n=9, lo=-20, hi=20):
    """Integer pair deltas: many ties, collinear triples and flat pieces."""
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(
        st.lists(st.integers(lo, hi), min_size=n, max_size=n),
        st.lists(st.integers(lo, hi), min_size=n, max_size=n)))


#: Zero, or a magnitude in [1e-3, 1e3]. A value far below the rounding
#: resolution of the others (1e-112 beside 1) acts as zero in floating point:
#: the answer is exact for data within that distance, and ties between roots
#: that the tiny value breaks in exact arithmetic come out either way. Exact
#: ties themselves are the integer panels' domain, checked against the oracle.
_VALUE = st.one_of(st.just(0.0), st.floats(1e-3, 1e3), st.floats(-1e3, -1e-3))


def _float_panel(min_n=3, max_n=12):
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(
        st.lists(_VALUE, min_size=n, max_size=n),
        st.lists(_VALUE, min_size=n, max_size=n)))


def _outlier_panel(min_n=3, max_n=9):
    """Integer panels with one pair's response or spend scaled by 1e12.

    One pair far larger than the rest is the case trimming exists for, and any
    tolerance taken relative to every pair's size, trimmed ones included, is
    1e12 times too loose on it. The response is then scaled by 1e-12, 1 or 1e12
    so that the iROAS itself spans those magnitudes.
    """
    def build(args):
        (y, x), i, which, s = args
        y = [float(v) for v in y]
        x = [float(v) for v in x]
        i %= len(y)
        if which == "y":
            y[i] *= 1e12
        elif which == "x":
            x[i] *= 1e12
        return [v * s for v in y], x
    return st.tuples(_panel(min_n, max_n), st.integers(0, 8), st.sampled_from(["y", "x", "none"]),
                     st.sampled_from([1e-12, 1.0, 1e12])).map(build)


def _body_size(Y, X, m, t):
    """sum (|Y_i| + |t X_i|) over the untrimmed pairs at t: the rounding scale of (5.2)."""
    n = len(Y)
    order = sorted(range(n), key=lambda i: (Y[i] - t * X[i], i))
    return sum(abs(Y[i]) + abs(t * X[i]) for i in order[m:n - m])


_SETTINGS = dict(max_examples=150, deadline=None,
                 suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])


def _m_for(n, data):
    return data.draw(st.integers(0, max(0, (n - 2) // 2)), label="m")


# --------------------------------------------------------------------------
# the order-statistic functions (5.1), (5.3), (5.6)
# --------------------------------------------------------------------------

class TestOrderStatistics:
    def test_trimmed_mean_drops_m_each_side(self):
        eps = np.array([100.0, -50.0, 1.0, 2.0, 3.0])
        assert trimmed_mean(eps, 0) == pytest.approx(56.0 / 5)
        assert trimmed_mean(eps, 1) == pytest.approx(2.0)

    def test_symmetric_norm_is_5_3(self):
        eps = np.array([-3.0, -1.0, 0.0, 2.0, 7.0])
        # sorted: -3 -1 0 2 7; m=1 body i=2..4 (1-based): |e2+e4|,|e3+e3|,|e4+e2|
        assert symmetric_norm(eps, 1) == pytest.approx((1.0 + 0.0 + 1.0) / 3)
        assert symmetric_norm(eps, 0) == pytest.approx((4 + 1 + 0 + 1 + 4) / 5)

    def test_studentized_is_5_6(self):
        rng = np.random.default_rng(0)
        eps = rng.standard_t(3, 11)
        m = 2
        e = np.sort(eps)
        n = e.size
        w = np.concatenate([[e[m]] * m, e[m:n - m], [e[n - m - 1]] * m])
        sigma2 = np.sum((w - w.mean()) ** 2) / (n - 2 * m)
        expect = e[m:n - m].mean() / math.sqrt(sigma2 / (n - 2 * m - 1))
        assert studentized_trimmed_mean(eps, m) == pytest.approx(expect, rel=1e-12)

    def test_studentized_of_constant_residuals_is_nan_or_zero(self):
        assert studentized_trimmed_mean(np.zeros(5), 1) == 0.0


# --------------------------------------------------------------------------
# point estimate (5.2)-(5.5)
# --------------------------------------------------------------------------

class TestEstimate:
    def test_no_trim_is_the_empirical_ratio_3_3(self):
        y = np.array([1.0, 10.0, 3.0, 8.0])
        x = np.array([1.0, 5.0, 2.0, 5.0])
        assert estimate_iroas(y, x, 0) == 22.0 / 13.0

    def test_closed_form_agrees_with_the_piecewise_search_at_m0(self):
        rng = np.random.default_rng(3)
        y, x = rng.normal(size=9), rng.normal(1.0, 0.5, size=9)
        assert core._zeros_piecewise(y, x, 0)[0] == pytest.approx(y.sum() / x.sum(), rel=1e-12)
        lo, hi = confidence_interval(y, x, 0, 1.7)
        glo, ghi = core._interval_piecewise(y, x, 0, 1.7)
        assert (glo, ghi) == pytest.approx((lo, hi), rel=1e-10)

    def test_one_trim_on_the_reference_example(self):
        y = np.array([1.0, 10.0, 3.0, 8.0])
        x = np.array([1.0, 5.0, 2.0, 5.0])
        assert estimate_iroas(y, x, 1) == pytest.approx(11.0 / 7.0, rel=1e-12)

    def test_equal_spend_gives_trimmed_mean_ratio(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 50.0])
        x = np.full(5, 2.0)
        assert estimate_iroas(y, x, 1) == pytest.approx(3.0 / 2.0)

    def test_outlier_trimmed_away(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(1.0, 2.0, 15)
        y = 3.0 * x + rng.normal(0, 0.01, 15)
        y_bad = y.copy()
        y_bad[4] += 1e6
        assert estimate_iroas(y_bad, x, 2) == pytest.approx(3.0, abs=0.05)
        assert abs(estimate_iroas(y_bad, x, 0) - 3.0) > 1e3

    @pytest.mark.parametrize("d", [1e-17, 3e-17])
    def test_a_root_inside_a_sliver_of_merged_crossings(self, d):
        # the crossings at 1 - d and 1 + d both round to 1.0, so the pieces on
        # either side have the bodies {-d, -d} and {d, d}, neither with a root;
        # the root 1 lies in the sliver between them, and only the trimmed mean
        # evaluated at the breakpoint itself finds it
        y = np.array([-d, -d, d, d, -1.0, -1.0])
        x = np.array([0.0, 0.0, 0.0, 0.0, -1.0, -1.0])
        crossings = {(y[j] - y[i]) / (x[j] - x[i]) for i in range(6) for j in range(i + 1, 6) if x[i] != x[j]}
        assert crossings == {1.0}
        assert estimate_iroas(y, x, 2) == 1.0
        assert trimmed_mean_zeros(y, x, 2).tolist() == [1.0]

    def test_exactly_tied_d_goes_to_the_smaller_root(self):
        # two roots whose D are equal in exact arithmetic; in floating point the
        # larger root's D comes out smaller, so only the tie rule picks the
        # smaller root, as eq. (5.4)'s tie-break states
        y = [-2.0, -0.6666666666666666, 2.0, -1.6666666666666665]
        x = [-2.0, 1.0, -1.0, 3.0]
        roots, flat, Y, X = _oracle_roots(y, x, 1)
        ds = {r: _exact_d(Y, X, 1, r) for r in roots | flat}
        tied = sorted(r for r, d in ds.items() if d == min(ds.values()))
        assert len(tied) == 2
        yf, xf = np.array(y), np.array(x)
        small, large = (core.symmetric_norm(yf - float(t) * xf, 1) for t in tied)
        assert large < small
        assert estimate_iroas(yf, xf, 1) == pytest.approx(float(tied[0]), rel=1e-12, abs=0.0)

    @settings(**_SETTINGS)
    @given(_panel(), st.data())
    def test_zeros_match_the_exact_oracle(self, panel, data):
        y, x = panel
        n = len(y)
        m = _m_for(n, data)
        assume(any(v != 0 for v in x))
        roots, flat, _, _ = _oracle_roots(y, x, m)
        assume(not flat)
        if not roots:
            with pytest.raises(MlsynthDataError):
                trimmed_mean_zeros(np.array(y, float), np.array(x, float), m)
            return
        got = trimmed_mean_zeros(np.array(y, float), np.array(x, float), m)
        want = sorted(float(r) for r in roots)
        assert len(got) == len(want)
        assert np.allclose(got, want, rtol=1e-9, atol=1e-9)

    @settings(**_SETTINGS)
    @given(_panel(), st.data())
    def test_estimate_minimises_d_over_every_root(self, panel, data):
        y, x = panel
        n = len(y)
        m = _m_for(n, data)
        assume(any(v != 0 for v in x))
        roots, flat, Y, X = _oracle_roots(y, x, m)
        cands = roots | flat
        assume(cands)
        theta = estimate_iroas(np.array(y, float), np.array(x, float), m)
        t = Fraction(theta)
        best = min(_exact_d(Y, X, m, r) for r in cands)
        scale = 1 + sum(abs(v) for v in Y) + abs(t) * sum(abs(v) for v in X)
        # a root of (5.2) ...
        e = sorted(Y[i] - t * X[i] for i in range(n))
        assert abs(sum(e[m:n - m])) <= 1e-9 * scale
        # ... whose D is the least over all roots (5.4)
        assert _exact_d(Y, X, m, t) <= best + 1e-9 * scale

    @settings(**_SETTINGS)
    @given(_float_panel(), st.data())
    def test_equivariances(self, panel, data):
        y, x = (np.array(v) for v in panel)
        n = y.size
        m = _m_for(n, data)
        assume(np.abs(x).max() > 1e-3)
        try:
            th = estimate_iroas(y, x, m)
        except MlsynthDataError:
            return
        scale = 1 + np.abs(y).sum() + abs(th) * np.abs(x).sum()
        perm = np.random.default_rng(n).permutation(n)
        # order of the pairs is immaterial
        assert estimate_iroas(y[perm], x[perm], m) == pytest.approx(th, rel=1e-7, abs=1e-7)
        # (Y, X) -> (-Y, -X) negates every residual: same roots, same D
        assert estimate_iroas(-y, -x, m) == pytest.approx(th, rel=1e-7, abs=1e-7)
        # Y -> Y + kX shifts the estimate by k
        k = data.draw(st.integers(-5, 5), label="k")
        shifted = estimate_iroas(y + k * x, x, m)
        e = np.sort(y + k * x - shifted * x)
        assert abs(e[m:n - m].sum()) <= 1e-7 * scale * (1 + abs(k))
        assert shifted == pytest.approx(th + k, rel=1e-6, abs=1e-6 * scale)
        # Y -> aY scales it by a
        assert estimate_iroas(4.0 * y, x, m) == pytest.approx(4.0 * th, rel=1e-7, abs=1e-7)


def _check_hull(y, x, data, relative=False):
    """The interval is the hull of |T| <= c, against exact arithmetic.

    ``relative`` drops the absolute floor of 1 on the tolerances, which only
    integer panels have a right to: on a panel scaled by 1e-12 it would accept
    any endpoint. The endpoint is then checked against the size of q's terms.
    """
    n = len(y)
    m = data.draw(st.integers(0, (n - 2) // 2), label="m")
    assume(any(v != 0 for v in x))
    c = data.draw(st.sampled_from([0.6745, 1.645, 2.5]), label="c")
    yf, xf = np.array(y, float), np.array(x, float)
    try:
        theta = estimate_iroas(yf, xf, m)
    except MlsynthDataError:
        return
    lo, hi = confidence_interval(yf, xf, m, c)
    assert lo <= theta <= hi
    Y = [Fraction(v) for v in y]
    X = [Fraction(v) for v in x]
    H = Fraction(c * c) * (n - 2 * m) / (n - 2 * m - 1)
    # unbounded exactly when the exact quadratic is feasible at infinity
    assert (lo == -math.inf) == _exact_feasible_at_infinity(Y, X, m, H, -1)
    assert (hi == math.inf) == _exact_feasible_at_infinity(Y, X, m, H, +1)
    span = 1 + max(abs(v) for v in y) + max(abs(v) for v in x)
    for end, side in ((lo, -1), (hi, +1)):
        if not math.isfinite(end):
            continue
        q, size = _exact_q(Y, X, m, H, Fraction(end))
        # an endpoint is on the boundary |T| = c ...
        if relative:
            assert abs(q) <= 1e-10 * _q_scale(Y, X, m, H, Fraction(end))
        else:
            assert abs(q) <= 1e-7 * (size + 1)
        # ... and nothing beyond it satisfies |T| <= c
        step = 1e-6 * ((abs(end) + abs(theta) or 1.0) if relative else abs(end) + span)
        for k in (1, 3, 10, 100, 1e4, 1e8):
            q_out, size_out = _exact_q(Y, X, m, H, Fraction(end + side * k * step))
            assert q_out < 1e-9 * size_out


class TestOutlyingPairs:
    """Roots and the choice among them when one pair dwarfs the rest."""

    @pytest.mark.parametrize("y, x, m, want", [
        # an inside-tolerance taken from the far end of the piece (-1e12, 0)
        # admitted 0.5, and a merge tolerance of 1e-10 sum|Y| / sum|X| = 50
        # folded the true root 1 into it
        ([1e12, 0, 0, 0, 1], [0, 0, 0, 1, 1], 1, 1.0),
        ([1e12, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1], 1, 1.0),
        ([0, 0, 0, 0, 0, 1e-12, 1e-12, 0], [0, 0, 0, 0, 1, 0, 0, 1], 1, 1e-12),
        # roots at -1e-12 and 0 with D 6.7e-13 and 0: a merge with an absolute
        # floor of 1 takes them for one root and keeps the wrong one
        ([-1, 0, 0, 0, 0, 0, 0, 1e-12], [0, 0, 0, 0, 1, 1, 1, -3], 1, 0.0),
        # roots at -1 and 0 with D 2/3 and 0: a tie scale over every pair,
        # 1e-9 * 1e12 / 6, calls them tied and takes the smaller
        ([0, 0, 0, 0, -1e12, 0, 1, 0], [0, 0, 0, 1, 0, 1, -3, 1], 1, 0.0),
    ])
    def test_the_root_beside_an_outlier(self, y, x, m, want):
        y, x = np.array(y, float), np.array(x, float)
        assert estimate_iroas(y, x, m) == pytest.approx(want, rel=1e-12, abs=0.0)
        assert np.any(np.isclose(trimmed_mean_zeros(y, x, m), want, rtol=1e-12, atol=0.0))

    @pytest.mark.parametrize("y, x", [
        ([1e12, 0, 0, 1], [0, 0, 1, 0]),
        # 1e-12 is not a root: the body's residuals sum to 1e-12 against a size
        # of 1e-12; a verification scale over every pair, 1 + 1e-12, passes it
        ([1, 0, 0, 0, 1e-12, 0], [0, 0, 0, 0, 0, 1]),
    ])
    def test_no_root_beside_an_outlier(self, y, x):
        # the body's response sums to zero nowhere its spend does not: Theorem 1
        # fails on every piece, and the outlier must not make a candidate pass
        with pytest.raises(MlsynthDataError, match="no root"):
            estimate_iroas(np.array(y, float), np.array(x, float), 1)

    @settings(**_SETTINGS)
    @given(_outlier_panel(), st.data())
    def test_estimate_beside_an_outlier(self, panel, data):
        y, x = panel
        n = len(y)
        m = _m_for(n, data)
        assume(any(v != 0 for v in x))
        roots, flat, Y, X = _oracle_roots(y, x, m)
        cands = roots | flat
        yf, xf = np.array(y), np.array(x)
        if not cands:
            # no exact root; a returned value is a root to rounding, one that
            # data perturbed below the verification tolerance would have
            try:
                t = Fraction(estimate_iroas(yf, xf, m))
            except MlsynthDataError:
                return
            e = sorted(Y[i] - t * X[i] for i in range(n))
            assert abs(sum(e[m:n - m])) <= 1e-8 * _body_size(Y, X, m, t)
            return
        t = Fraction(estimate_iroas(yf, xf, m))
        e = sorted(Y[i] - t * X[i] for i in range(n))
        size = _body_size(Y, X, m, t)
        # a root of (5.2), to the rounding of the untrimmed terms ...
        assert abs(sum(e[m:n - m])) <= 1e-9 * size
        # ... whose D is the least over all roots (5.4), to the same scale
        best = min(_exact_d(Y, X, m, r) for r in cands)
        assert _exact_d(Y, X, m, t) <= best + 1e-9 * size / (n - 2 * m)

    @settings(**_SETTINGS)
    @given(_outlier_panel(), st.data())
    def test_interval_beside_an_outlier(self, panel, data):
        y, x = panel
        _check_hull(y, x, data, relative=True)


# --------------------------------------------------------------------------
# interval (5.6)-(5.7)
# --------------------------------------------------------------------------

class TestInterval:
    @settings(**_SETTINGS)
    @given(_panel(min_n=3), st.data())
    def test_interval_is_the_hull_of_the_t_region(self, panel, data):
        y, x = panel
        _check_hull(y, x, data)

    def test_reference_four_pairs_no_trim(self):
        # google/trimmed_match core/estimator_test.cc TrimmedMatch1: 1.250, 1.905
        y = np.array([1.0, 10.0, 3.0, 8.0])
        x = np.array([1.0, 5.0, 2.0, 5.0])
        lo, hi = confidence_interval(y, x, 0, 1.64485363)
        assert (lo, hi) == pytest.approx((1.250, 1.905), abs=5e-4)

    def test_reference_four_pairs_one_trim(self):
        # estimator_test.py trim rate 0.20 -> (-29.374, 1.619) to three places;
        # estimator_test.cc states -29.375 at a looser tolerance
        y = np.array([1.0, 10.0, 3.0, 8.0])
        x = np.array([1.0, 5.0, 2.0, 5.0])
        lo, hi = confidence_interval(y, x, 1, 1.64485363)
        assert (lo, hi) == pytest.approx((-29.374, 1.619), abs=5e-4)

    def test_mixed_sign_spend_gives_unbounded_interval(self):
        y = np.array([1.0, -2.0, 3.0, -4.0, 0.5])
        x = np.array([1.0, -1.0, 1.0, -1.0, 0.1])
        lo, hi = confidence_interval(y, x, 0, 1.645)
        assert lo == -math.inf or hi == math.inf

    # panels where a coefficient of (5.7)'s quadratic is exactly zero, or of the other sign than its
    # float value, so a float sign put an infinite end where the exact interval has none
    @pytest.mark.parametrize("y, x, m, c", [
        ([0, 0, 1], [3, 13, 19], 0, 2.5),
        ([5, -6, 2], [-1, -3, -1], 0, 2.5),
        ([0, 4, 4], [6, 2, 2], 0, 2.5),
        ([4, 6, 0], [3, 1, 1], 0, 2.5),
        ([-1, 3, -1, -1, 2, -3], [7, -1, 4, -3, 4, 11], 1, 1.5),
        ([2, 4, 4, -1, -4, 3], [10, 8, 3, 3, -3, 0], 1, 1.5),
        ([2, 0, 3, 3, -2, 2], [-3, 4, 8, 4, -1, 7], 1, 1.5),
    ])
    def test_infinite_ends_follow_the_exact_coefficients(self, y, x, m, c):
        n = len(y)
        lo, hi = confidence_interval(np.array(y, float), np.array(x, float), m, c)
        Y = [Fraction(v) for v in y]
        X = [Fraction(v) for v in x]
        H = Fraction(c * c) * (n - 2 * m) / (n - 2 * m - 1)
        assert (lo == -math.inf) == _exact_feasible_at_infinity(Y, X, m, H, -1)
        assert (hi == math.inf) == _exact_feasible_at_infinity(Y, X, m, H, +1)

    @pytest.mark.parametrize("y, x, m, c", [
        ([0, 0, 1], [3, 13, 19], 0, 2.5),
        ([4, 6, 0], [3, 1, 1], 0, 2.5),
        ([-1, 3, -1, -1, 2, -3], [7, -1, 4, -3, 4, 11], 1, 1.5),
    ])
    def test_a_fit_reports_the_exact_ends(self, y, x, m, c):
        # the fit's grid reaches the same intervals as confidence_interval
        yf, xf = np.array(y, float), np.array(x, float)
        (_, ivs, _), = core._fit_grid(yf, xf, [m], [[c]])
        assert ivs[0] == confidence_interval(yf, xf, m, c)


# --------------------------------------------------------------------------
# (5.7)'s coefficients, exactly signed
# --------------------------------------------------------------------------

def _exact_coef(a, b, m, H):
    """H S_ab - (body sum of a)(body sum of b) in exact arithmetic, on data already in rank order."""
    n = len(a)
    wa = [a[m]] * m + a[m:n - m] + [a[n - m - 1]] * m
    wb = [b[m]] * m + b[m:n - m] + [b[n - m - 1]] * m
    ma, mb = sum(wa) / n, sum(wb) / n
    s = sum((u - ma) * (v - mb) for u, v in zip(wa, wb))
    return H * s - sum(a[m:n - m]) * sum(b[m:n - m])


#: Ill-conditioned columns: a large shared level plus small differences, so the coefficient cancels. The
#: differences stay within _exact_q's domain, nonzero magnitudes above 2^-430 of the largest (1e-30 beside 1e8).
_LEVEL = st.sampled_from([0.0, 1.0, 3.0, 1e3, 1e8])
_SMALL = st.one_of(st.just(0.0), st.integers(-4, 4).map(float),
                   st.floats(-1e-6, 1e-6).filter(lambda v: v == 0.0 or abs(v) >= 1e-30))


def _ill_columns():
    return st.integers(3, 9).flatmap(lambda n: st.tuples(
        _LEVEL, _LEVEL, st.lists(_SMALL, min_size=n, max_size=n), st.lists(_SMALL, min_size=n, max_size=n)))


class TestExactCoefficients:
    @settings(**_SETTINGS)
    @given(_ill_columns(), st.data())
    def test_property_exact_q_has_the_exact_sign_and_value(self, cols, data):
        la, lb, da, db = cols
        n = len(da)
        m = _m_for(n, data)
        c = data.draw(st.sampled_from([0.6745, 1.645, 2.5, 3.0]), label="c")
        a = np.array([la + v for v in da])
        b = np.array([lb + v for v in db])
        same = data.draw(st.booleans(), label="same")
        if same:
            b = a.copy()
        H = Fraction(c * c) * (n - 2 * m) / (n - 2 * m - 1)
        want = _exact_coef([Fraction(v) for v in a], [Fraction(v) for v in b], m, H)
        got = sweep_mod._exact_q(a, b, np.arange(n), m, c)
        assert (got > 0) - (got < 0) == (want > 0) - (want < 0)
        if abs(want) >= Fraction(2.0 ** -1000):
            assert abs(Fraction(got) - want) <= Fraction(2.0 ** -50) * abs(want)
        elif want != 0 and abs(want) < Fraction(5e-324) / 2:
            # below the least subnormal: its sign survives
            assert abs(got) == 5e-324

    def test_exact_q_keeps_the_sign_of_a_value_below_the_least_subnormal(self):
        # 5.8e-238 squared is near 1e-475: the coefficient underflows, its sign must not
        a = np.array([0.0, 0.0, 5.831129578778639e-238])
        want = _exact_coef([Fraction(v) for v in a], [Fraction(v) for v in a], 0, Fraction(0.6745 * 0.6745) * 3 / 2)
        assert want < 0
        assert sweep_mod._exact_q(a, a, np.arange(3), 0, 0.6745) == -5e-324

    def test_exact_q_reads_ranks_through_the_order(self):
        a = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
        b = np.array([1.0, 0.0, 2.0, 7.0, 1.0])
        order = np.argsort(a, kind="stable")
        H = Fraction(2.5 * 2.5) * 3 / 2
        want = _exact_coef([Fraction(a[i]) for i in order], [Fraction(b[i]) for i in order], 1, H)
        assert Fraction(sweep_mod._exact_q(a, b, order, 1, 2.5)) == pytest.approx(want, rel=1e-15)

    def test_coefs_keep_a_float_coefficient_outside_its_rounding_bound(self):
        y = np.array([1.0, 2.0, 7.0])
        x = np.array([1.0, 5.0, 2.0])
        q = sweep_mod._coefs(y, x, np.arange(3), 0, 2.5, -3.25, 1.5, 2.75)
        assert q == (-3.25, 1.5, 2.75)

    def test_coefs_zero_a_cancelled_qa_then_sign_qb(self):
        # Y = [0, 0, 1], X = [3, 13, 19], m = 0, c = 2.5: qa is exactly zero, qb is 135/4
        y = np.array([0.0, 0.0, 1.0])
        x = np.array([3.0, 13.0, 19.0])
        qa, qb, qc = sweep_mod._coefs(y, x, np.arange(3), 0, 2.5, 1e-13, -1e-13, 1e-13)
        assert qa == 0.0 and qb > 0
        H = Fraction(2.5 * 2.5) * 3 / 2
        Y, X = [Fraction(v) for v in y], [Fraction(v) for v in x]
        assert _exact_coef(X, X, 0, H) == 0
        assert Fraction(qb) == pytest.approx(_exact_coef(X, Y, 0, H), rel=1e-15)
        # qc is consulted only when qb is zero too: left as given
        assert qc == 1e-13

    def test_coefs_reach_qc_when_qa_and_qb_vanish(self):
        # one pair: every centred moment is zero, so qa, qb and qc are minus the squared body sums
        y = np.array([0.0, 0.0])
        x = np.array([0.0, 0.0])
        assert sweep_mod._coefs(y, x, np.arange(2), 0, 2.5, 1e-307, -1e-307, 1e-307) == (0.0, 0.0, 0.0)

    @settings(**_SETTINGS)
    @given(_panel(min_n=3, max_n=7, lo=-6, hi=12), st.data())
    def test_property_ends_follow_the_exact_coefficients(self, panel, data):
        y, x = panel
        n = len(y)
        m = data.draw(st.integers(0, (n - 3) // 2), label="m")
        c = data.draw(st.sampled_from([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]), label="c")
        try:
            lo, hi = confidence_interval(np.array(y, float), np.array(x, float), m, c)
        except MlsynthDataError:
            return
        Y = [Fraction(v) for v in y]
        X = [Fraction(v) for v in x]
        H = Fraction(c * c) * (n - 2 * m) / (n - 2 * m - 1)
        assert (lo == -math.inf) == _exact_feasible_at_infinity(Y, X, m, H, -1)
        assert (hi == math.inf) == _exact_feasible_at_infinity(Y, X, m, H, +1)


# --------------------------------------------------------------------------
# critical values, trim counts, reference standard error
# --------------------------------------------------------------------------

class TestRules:
    def test_paper_critical_value_is_student_t(self):
        assert critical_value(0.9, 20, 3, "paper") == pytest.approx(stats.t.ppf(0.95, 13))

    def test_reference_critical_value_is_normal(self):
        assert critical_value(0.9, 20, 3, "reference") == pytest.approx(stats.norm.ppf(0.95))

    @settings(max_examples=150, deadline=None)
    @given(st.lists(st.tuples(st.sampled_from([0.5, 0.8, 0.9, 0.95, 0.99]), st.integers(3, 60),
                              st.integers(0, 3), st.sampled_from(["paper", "reference"])),
                    min_size=1, max_size=12))
    def test_property_critical_values_are_scipys_in_any_call_order(self, calls):
        for level, n, m, rule in calls:
            want = (stats.norm.ppf(0.5 + 0.5 * level) if rule == "reference"
                    else stats.t.ppf(0.5 + 0.5 * level, n - 2 * m - 1))
            got = critical_value(level, n, m, rule)
            assert got == float(want) or (math.isnan(got) and math.isnan(want))

    def test_paper_trim_count_is_ceil_n_lambda(self):
        assert trim_count(0.07, 100, "paper") == 7
        assert trim_count(0.071, 100, "paper") == 8
        assert trim_count(0.0, 100, "paper") == 0

    def test_reference_trim_count_reproduces_float_ceil(self):
        # the reference computes ceil(rate * n) in double precision: 7/50 * 50
        # is 7.000000000000001, so its candidate rate 0.14 trims 8 pairs a side
        assert trim_count(7 / 50, 50, "reference") == 8
        assert trim_count(7 / 50, 50, "paper") == 7

    def test_reference_std_error_by_its_formula(self):
        y = np.array([1.0, 10.0, 3.0, 8.0])
        x = np.array([1.0, 5.0, 2.0, 5.0])
        th = 22.0 / 13.0
        assert reference_std_error(y, x, 0, th) == pytest.approx(0.138, abs=5e-4)
        assert reference_std_error(y, x, 1, 11.0 / 7.0) == pytest.approx(0.041, abs=5e-4)


# --------------------------------------------------------------------------
# the full fit: trim-rate rules and reference reproduction
# --------------------------------------------------------------------------

_TM2_Y = [552, -710, -961, -1218, -1293, -1824, 1816, 2073, -2416, -2559, 2603, 3073,
          3288, 3137, 4016, 3905, 4032, -4649, 5397, -6054, 6451, 7735, 8507, -9186,
          9700, 9987, -11255, -13828, -14950, 20957, -38666, 43407]
_TM2_X = [89143, -111084, -163240, -201668, -213271, -311807, 313531, 350041, -425882,
          -439139, 431609, 509310, 554237, 548335, 677060, 654552, 686768, -812570,
          940149, -1019919, 1086827, 1333913, 1458086, -1550027, 1676807, 1692128,
          -1927924, -2341819, -2533673, 3570161, -6614810, 7440206]


class TestFitReference:
    """rule="reference" against google/trimmed_match's own fixtures."""

    y4 = np.array([1.0, 10.0, 3.0, 8.0])
    x4 = np.array([1.0, 5.0, 2.0, 5.0])

    def test_zero_body_spend_has_infinite_std_error(self):
        # the reference divides by the body's mean spend; at zero its double
        # division gives inf, the wide-interval fallback cannot fire, and the
        # interval stays at the clip bounds
        fit = fit_trimmed_match([0.0, 0.0], [1.0, -1.0], rule="reference")
        assert fit.std_error == math.inf
        assert (fit.ci_lower, fit.ci_upper) == (-1e10, 1e10)

    def test_four_pairs_data_driven(self):
        fit = fit_trimmed_match(self.y4, self.x4, level=0.9, max_trim_rate=0.25,
                                rule="reference")
        assert fit.estimate == pytest.approx(11.0 / 7.0)
        assert fit.trim_rate == 0.25
        assert fit.std_error == pytest.approx(0.041, abs=5e-4)
        assert (fit.ci_lower, fit.ci_upper) == pytest.approx((-29.374, 1.619), abs=1e-3)
        assert [c.trim_rate for c in fit.candidates] == [0.0, 0.25]
        assert [c.estimate for c in fit.candidates] == pytest.approx([1.692, 1.571], abs=5e-4)
        assert [c.std_error for c in fit.candidates] == pytest.approx([0.138, 0.041], abs=5e-4)
        assert sorted(fit.trimmed_pairs) == [0, 1]

    def test_four_pairs_fixed_rate(self):
        fit = fit_trimmed_match(self.y4, self.x4, level=0.9, trim_rate=0.20,
                                max_trim_rate=0.25, rule="reference")
        assert fit.estimate == pytest.approx(11.0 / 7.0)
        assert fit.trimmed_per_side == 1
        assert not fit.data_driven
        assert len(fit.candidates) == 1

    def test_readme_five_pairs(self):
        fit = fit_trimmed_match([1, 10, 3, 8, 5], [1, 5, 2, 5, 3], level=0.8,
                                rule="reference")
        assert fit.estimate == pytest.approx(1.60, abs=5e-3)
        assert (fit.ci_lower, fit.ci_upper) == pytest.approx((1.52, 1.66), abs=5e-3)

    def test_thirty_two_pairs_no_trim(self):
        fit = fit_trimmed_match(_TM2_Y, _TM2_X, level=0.9, trim_rate=0.0,
                                max_trim_rate=0.30, rule="reference")
        assert fit.estimate == pytest.approx(0.005811, abs=5e-7)
        assert fit.std_error == pytest.approx(0.000117, abs=5e-7)
        assert (fit.ci_lower, fit.ci_upper) == pytest.approx((0.005233, 0.006389), abs=5e-7)

    def test_thirty_two_pairs_one_trim(self):
        fit = fit_trimmed_match(_TM2_Y, _TM2_X, level=0.9, trim_rate=1 / 32,
                                max_trim_rate=0.30, rule="reference")
        assert fit.estimate == pytest.approx(0.005815, abs=5e-7)
        assert fit.std_error == pytest.approx(0.000134, abs=5e-7)
        assert (fit.ci_lower, fit.ci_upper) == pytest.approx((0.005155, 0.006475), abs=5e-7)

    def test_thirty_two_pairs_data_driven(self):
        fit = fit_trimmed_match(_TM2_Y, _TM2_X, level=0.9, max_trim_rate=0.30,
                                rule="reference")
        want = [(0, 0.00581123, 0.000117108), (0.03125, 0.005815, 0.000133689),
                (0.0625, 0.00582772, 0.000094), (0.09375, 0.00583428, 0.000073),
                (0.125, 0.00583461, 0.000062), (0.15625, 0.00583399, 0.000061),
                (0.1875, 0.00583305, 0.000030), (0.21875, 0.00583258, 0.000031),
                (0.25, 0.005832, 0.000029), (0.28125, 0.00585823, 0.000069)]
        assert len(fit.candidates) == len(want)
        for cand, (rate, est, se) in zip(fit.candidates, want):
            assert cand.trim_rate == pytest.approx(rate)
            assert cand.estimate == pytest.approx(est, abs=5e-7)
            assert cand.std_error == pytest.approx(se, abs=5e-7)
        assert fit.trim_rate == pytest.approx(0.1875)
        assert fit.estimate == pytest.approx(0.005833, abs=5e-7)
        assert (fit.ci_lower, fit.ci_upper) == pytest.approx((0.005684, 0.005982), abs=5e-7)

    @pytest.mark.parametrize("y, x, want", [
        ([1, 2, 3, 4, 5], [1, 1, 1, 1, 1], 3.0),
        ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], 1.0),
        ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1], 1.0),
    ])
    def test_ties(self, y, x, want):
        assert fit_trimmed_match(y, x, rule="reference").estimate == pytest.approx(want)
        assert fit_trimmed_match(y, x, rule="paper").estimate == pytest.approx(want)

    def test_reference_falls_back_on_an_unbounded_interval(self):
        y = np.array([1.0, -2.0, 3.0, -4.0, 0.5, 2.0])
        x = np.array([1.0, -1.0, 1.0, -1.0, 0.1, 0.3])
        fit = fit_trimmed_match(y, x, level=0.9, trim_rate=0.0, rule="reference")
        half = 3.0 * stats.norm.ppf(0.95) * fit.std_error
        assert (fit.ci_lower, fit.ci_upper) == pytest.approx(
            (fit.estimate - half, fit.estimate + half))


    def test_each_candidate_is_its_own_trims_fit_where_two_rates_trim_alike(self):
        # at 50 pairs the reference's ceil(rate * n) trims 8 for both 7/50 and 8/50, so the grid repeats a trim
        # count and each candidate has to be looked up by its count
        rng = np.random.default_rng(11)
        x = rng.gamma(2.0, 1.0, 50) - 0.3
        y = 2.0 * x + rng.standard_t(3, 50)
        fit = fit_trimmed_match(y, x, level=0.9, max_trim_rate=0.25, rule="reference")
        counts = [c.trimmed_per_side for c in fit.candidates]
        assert len(counts) > len(set(counts))
        for c in fit.candidates:
            # to rounding: a root found in another segment's order can differ by an ulp; neighbouring trims differ
            # by far more
            assert c.estimate == pytest.approx(estimate_iroas(y, x, c.trimmed_per_side), rel=1e-13, abs=0)
        assert len({c.estimate for c in fit.candidates}) > len(fit.candidates) // 2

    def test_the_interval_holds_the_estimate_where_the_hull_alone_misses_it(self):
        # y = 2x/7 plus noise at 1e-11 of x: T jumps across zero between pieces, so the hull of |T| <= c starts
        # above the root, by 0.65 standard errors at a width of 125 (inside the reference's 1e6 standard-error
        # fallback); the interval is that hull widened to the roots it was found from
        x = np.array([-20.602978515510905, -11.474067573693095, 9.99287566693982,
                      -36.207302016223096, 6.217121340322902, -9.35925517748381,
                      1.7584332295626677, -1.2181226916585342, 3.2522479163195888,
                      11.170007134978528, -12.203022162883121])
        y = np.array([-5.8865652901380665, -3.278305021045983, 2.8551073334240598,
                      -10.344943433198024, 1.7763203829585905, -2.674072907851694,
                      0.5024094941452281, -0.3480350547610515, 0.9292136903686471,
                      3.1914306099783745, -3.4865777608209347])
        level = 2.0 * stats.norm.cdf(0.0916) - 1.0
        fit = fit_trimmed_match(y, x, level=level, trim_rate=0.1, rule="reference")
        assert fit.trimmed_per_side == 2
        lo, hi = core._grid(y, x, [2], [[fit.critical_value]])[4][0, 0]
        assert fit.estimate < lo < hi and hi - lo < 1e6 * fit.std_error
        assert fit.ci_lower <= fit.estimate <= fit.ci_upper
        assert fit.ci_upper == hi


class TestFitPaper:
    def test_default_rule_is_paper_and_reports_t_interval(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(1, 3, 20)
        y = 2.0 * x + rng.standard_t(2, 20) * 0.3
        fit = fit_trimmed_match(y, x)
        assert fit.rule == "paper"
        assert fit.level == 0.9
        m = fit.trimmed_per_side
        assert fit.critical_value == pytest.approx(stats.t.ppf(0.95, 20 - 2 * m - 1))
        lo, hi = confidence_interval(y, x, m, fit.critical_value)
        assert (fit.ci_lower, fit.ci_upper) == pytest.approx((lo, hi))
        assert fit.std_error is None

    @settings(**_SETTINGS)
    @given(st.integers(6, 16), st.integers(0, 10_000))
    def test_paper_selection_minimises_the_fifty_percent_width(self, n, seed):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0.5, 2.0, n)
        y = 1.5 * x + rng.standard_t(2, n)
        fit = fit_trimmed_match(y, x, max_trim_rate=0.25)
        widths = {c.trimmed_per_side: c.selection_width for c in fit.candidates}
        chosen = fit.trimmed_per_side
        assert widths[chosen] == min(widths.values())
        assert all(widths[m] > widths[chosen] for m in widths if m < chosen)
        # each width is the 50% interval of (5.7) at that trim
        for c in fit.candidates:
            m = c.trimmed_per_side
            lo, hi = confidence_interval(y, x, m, stats.t.ppf(0.75, n - 2 * m - 1))
            assert c.selection_width == pytest.approx(hi - lo)
            assert c.trim_rate == m / n

    def test_grid_respects_max_trim_rate_and_two_left(self):
        y = np.arange(10.0)
        x = np.ones(10) + np.arange(10) * 0.1
        fit = fit_trimmed_match(y, x, max_trim_rate=0.3)
        assert [c.trimmed_per_side for c in fit.candidates] == [0, 1, 2, 3]
        fit = fit_trimmed_match(y[:5], x[:5], max_trim_rate=0.45)
        assert [c.trimmed_per_side for c in fit.candidates] == [0, 1]

    def test_fixed_trim_rate(self):
        y = np.array([1.0, 10.0, 3.0, 8.0, 5.0, 4.0])
        x = np.array([1.0, 5.0, 2.0, 5.0, 3.0, 2.5])
        fit = fit_trimmed_match(y, x, trim_rate=0.2)
        assert fit.trimmed_per_side == 2
        assert fit.trim_rate == 0.2
        assert fit.estimate == pytest.approx(estimate_iroas(y, x, 2))

    def test_epsilons_trimmed_pairs_and_wilcoxon(self):
        rng = np.random.default_rng(11)
        x = rng.uniform(1, 2, 12)
        y = x + rng.normal(0, 0.2, 12)
        y[3] += 30.0
        y[8] -= 25.0
        fit = fit_trimmed_match(y, x, trim_rate=1 / 12)
        eps = y - fit.estimate * x
        assert fit.epsilons == pytest.approx(list(eps))
        assert sorted(fit.trimmed_pairs) == [3, 8]
        assert fit.wilcoxon_p == pytest.approx(stats.wilcoxon(eps).pvalue)

    def test_an_outlier_pair_makes_the_chosen_trim_positive(self):
        rng = np.random.default_rng(11)
        x = rng.uniform(1, 3, 16)
        y = 2.0 * x + rng.normal(0, 0.05, 16)
        y[4] += 40.0
        fit = fit_trimmed_match(y, x)
        assert fit.trimmed_per_side >= 1
        assert 4 in fit.trimmed_pairs
        widths = {c.trimmed_per_side: c.selection_width for c in fit.candidates}
        assert widths[fit.trimmed_per_side] == min(widths.values())
        assert widths[fit.trimmed_per_side] < widths[0]
        assert fit.estimate == pytest.approx(2.0, abs=0.05)
        # the widths are of the 50% interval, not of the reported one
        for c in fit.candidates:
            m = c.trimmed_per_side
            lo, hi = confidence_interval(y, x, m, stats.t.ppf(0.75, 16 - 2 * m - 1))
            assert c.selection_width == pytest.approx(hi - lo)
            assert c.selection_width < c.ci_upper - c.ci_lower

    def test_two_pairs(self):
        fit = fit_trimmed_match([1.0, 3.0], [1.0, 1.0])
        assert fit.estimate == 2.0
        assert fit.trimmed_per_side == 0
        assert fit.ci_lower < 2.0 < fit.ci_upper


#: Values that are not one of the two rules: near misses, other text, and objects that are not text,
#: among them numpy arrays, which compare to a string elementwise.
_NOT_A_RULE = st.one_of(
    st.sampled_from(["Paper", "REFERENCE", "Reference", " paper", "reference\n", "papers", "ref",
                     "google", "normal", ""]),
    st.text(max_size=12),
    st.none(), st.booleans(), st.integers(), st.floats(), st.binary(max_size=8),
    st.lists(st.sampled_from(["paper", "reference"]), max_size=3),
    st.lists(st.sampled_from(["paper", "reference"]), max_size=3).map(np.array),
    st.sampled_from(["paper", "reference"]).map(np.array),
).filter(lambda r: not (isinstance(r, str) and r in ("paper", "reference")))


class TestFailures:
    @pytest.mark.parametrize("rule", ["Reference", "PAPER", "google", "", "paper ", None, 1, b"paper",
                                      np.array("paper")],
                             ids=["capitalised", "upper-case", "other", "empty", "padded", "none", "int",
                                  "bytes", "zero-d-array"])
    def test_unknown_rule(self, rule):
        """Failure: a rule other than 'paper' or 'reference' is refused and named, not fitted as the paper's."""
        y, x = [1.0, 10.0, 3.0, 8.0], [1.0, 5.0, 2.0, 5.0]
        for call in (lambda: fit_trimmed_match(y, x, rule=rule),
                     lambda: critical_value(0.9, 20, 3, rule),
                     lambda: trim_count(0.1, 20, rule)):
            with pytest.raises(MlsynthConfigError, match=re.escape(repr(rule))) as info:
                call()
            assert "'paper' or 'reference'" in str(info.value)

    def test_the_rule_is_checked_before_the_data(self):
        """Failure: the data's checks depend on the rule (the reference's spend floor), so the rule is checked first."""
        for y, x in (([1.0], [0.0]), ([1.0, 2.0], [1.0]), ([np.nan, 1.0], [1.0, 1.0])):
            with pytest.raises(MlsynthConfigError, match="'Reference'"):
                fit_trimmed_match(y, x, rule="Reference")

    @settings(**_SETTINGS)
    @given(_NOT_A_RULE, st.lists(st.floats(), max_size=6), st.lists(st.floats(), max_size=6),
           st.floats(), st.integers(-5, 50), st.integers(-5, 50), st.floats())
    def test_property_an_unknown_rule_is_refused_whatever_the_data(self, rule, y, x, level, n, m, rate):
        """Property: at each entry point and on every input, an unknown rule raises MlsynthConfigError naming it."""
        for call in (lambda: fit_trimmed_match(y, x, rule=rule),
                     lambda: critical_value(level, n, m, rule),
                     lambda: trim_count(rate, n, rule)):
            with pytest.raises(MlsynthConfigError) as info:
                call()
            assert repr(rule) in str(info.value)

    def test_length_mismatch(self):
        with pytest.raises(MlsynthDataError, match="same length"):
            fit_trimmed_match([1.0, 2.0], [1.0])

    def test_non_finite(self):
        with pytest.raises(MlsynthDataError, match="finite"):
            fit_trimmed_match([1.0, np.nan, 2.0], [1.0, 1.0, 1.0])

    def test_one_pair(self):
        with pytest.raises(MlsynthDataError, match="two pairs"):
            fit_trimmed_match([1.0], [1.0])

    def test_zero_spend(self):
        with pytest.raises(MlsynthDataError, match="spend"):
            fit_trimmed_match([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])

    def test_too_much_trimming_for_n(self):
        with pytest.raises(MlsynthDataError, match="two pairs"):
            fit_trimmed_match([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 1.0, 3.0], trim_rate=0.3,
                              max_trim_rate=0.45)

    def test_trim_rate_above_max(self):
        with pytest.raises(MlsynthConfigError, match="max_trim_rate"):
            fit_trimmed_match(np.arange(10.0), np.ones(10), trim_rate=0.3,
                              max_trim_rate=0.25)

    @pytest.mark.parametrize("kw", [
        dict(trim_rate=0.0),
        dict(),
        dict(rule="reference", trim_rate=0.0),
        dict(rule="reference"),
    ], ids=["paper-fixed", "paper-chosen", "reference-fixed", "reference-chosen"])
    def test_no_root(self, kw):
        # body spend sums to zero on every piece and response does not
        y = np.array([1.0, 1.0, 1.0])
        x = np.array([-1.0, 0.0, 1.0])
        with pytest.raises(MlsynthDataError, match="no root"):
            fit_trimmed_match(y, x, **kw)

    def test_no_root_from_the_zeros(self):
        with pytest.raises(MlsynthDataError, match="no root"):
            trimmed_mean_zeros([1.0, 1.0, 1.0], [-1.0, 0.0, 1.0], 0)

    def test_reference_trim_rate_above_its_cap(self):
        # the reference caps the rate at 0.30 whatever max_trim_rate says
        with pytest.raises(MlsynthConfigError, match="cap"):
            fit_trimmed_match(np.arange(10.0), np.arange(10.0) % 3 + 1.0, trim_rate=0.35,
                              max_trim_rate=0.45, rule="reference")


# --------------------------------------------------------------------------
# PANGEO's analysis: Trimmed Match on each level's supergeo pairs
# --------------------------------------------------------------------------
# A level's pair k has the within-pair difference-in-differences of response
# dY_k and of spend dS_k, and a weight wn_k fixed before the coins. Trimmed
# Match sees Y_k = wn_k dY_k and X_k = wn_k dS_k: a coin flip negates both, so
# the residual Y_k - theta X_k is symmetric about zero at the true iROAS
# (Proposition 2), and with no trimming the estimate is PANGEO's ratio
# sum wn dY / sum wn dS.

from mlsynth import PANGEO  # noqa: E402
from mlsynth.utils.pangeo_helpers import effects  # noqa: E402
from mlsynth.utils.pangeo_helpers.structures import TrimmedMatchFit  # noqa: E402


def _level_case(seed, K, theta=2.0):
    rng = np.random.default_rng(seed)
    w = rng.gamma(1.0, 1.0, K) + 0.1
    dS = 5.0 + rng.normal(size=K)
    dY = theta * dS + rng.normal(size=K)
    return dY, dS, w / w.sum()


def _level(dY, dS, wn, alpha=0.1, *, trim_rate=None, max_trim_rate=0.25, rule="paper", level="program"):
    return effects._trimmed_inference(level, dY, dS, wn, alpha, trim_rate=trim_rate,
                                      max_trim_rate=max_trim_rate, rule=rule)


_LEVEL_SETTINGS = dict(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


class TestLevelInference:
    @settings(**_LEVEL_SETTINGS)
    @given(st.integers(0, 10_000), st.integers(2, 12), st.sampled_from([0.05, 0.1, 0.2]),
           st.sampled_from(["paper", "reference"]))
    def test_a_level_is_the_core_on_its_weighted_contrasts(self, seed, K, alpha, rule):
        dY, dS, wn = _level_case(seed, K)
        got = _level(dY, dS, wn, alpha, rule=rule)
        want = fit_trimmed_match(wn * dY, wn * dS, level=1.0 - alpha, max_trim_rate=0.25, rule=rule)
        assert got == want
        assert got.level == pytest.approx(1.0 - alpha) and got.rule == rule

    @settings(**_LEVEL_SETTINGS)
    @given(st.integers(0, 10_000), st.integers(2, 10), st.sampled_from([0.05, 0.1, 0.2]))
    def test_no_trimming_is_pangeos_ratio(self, seed, K, alpha):
        dY, dS, wn = _level_case(seed, K)
        got = _level(dY, dS, wn, alpha, trim_rate=0.0)
        signs, exact = effects._sign_patterns(K, rng=np.random.default_rng(0))
        ratio = effects._ratio_inference("program", dY, dS, wn, signs, alpha, exact=exact)
        assert got.trimmed_per_side == 0
        assert got.estimate == pytest.approx(ratio.iroas, rel=1e-12)

    @settings(**_LEVEL_SETTINGS)
    @given(st.integers(0, 10_000), st.integers(3, 12), st.data())
    def test_the_order_of_the_pairs_does_not_matter(self, seed, K, data):
        dY, dS, wn = _level_case(seed, K)
        perm = np.array(data.draw(st.permutations(range(K)), label="perm"))
        a = _level(dY, dS, wn)
        b = _level(dY[perm], dS[perm], wn[perm])
        assert b.estimate == pytest.approx(a.estimate, rel=1e-9, abs=1e-12)
        assert (b.ci_lower, b.ci_upper) == pytest.approx((a.ci_lower, a.ci_upper), rel=1e-9, abs=1e-12)
        assert b.trimmed_per_side == a.trimmed_per_side
        assert sorted(int(perm[i]) for i in b.trimmed_pairs) == a.trimmed_pairs

    def test_a_heavier_pair_counts_more(self):
        dY, dS, wn = _level_case(3, 9)
        equal = _level(dY, dS, np.full(9, 1.0 / 9), trim_rate=0.0)
        assert equal.estimate == pytest.approx(dY.sum() / dS.sum(), rel=1e-12)
        assert _level(dY, dS, wn, trim_rate=0.0).estimate == pytest.approx((wn @ dY) / (wn @ dS), rel=1e-12)
        assert abs((wn @ dY) / (wn @ dS) - dY.sum() / dS.sum()) > 1e-6

    def test_two_pairs_leave_nothing_to_trim(self):
        dY, dS, wn = _level_case(4, 2)
        got = _level(dY, dS, wn)
        assert got.trimmed_per_side == 0 and len(got.candidates) == 1 and got.n_pairs == 2

    def test_one_pair_is_refused_naming_the_level(self):
        with pytest.raises(MlsynthDataError, match="'B'.*at least two pairs"):
            _level(np.array([1.0]), np.array([1.0]), np.array([1.0]), level="B")

    def test_no_spend_change_is_refused_naming_the_level(self):
        dY, _, wn = _level_case(5, 6)
        with pytest.raises(MlsynthDataError, match="'program'.*spend difference is zero"):
            _level(dY, np.zeros(6), wn)

    def test_a_rate_past_the_reference_cap_is_refused_naming_the_level(self):
        dY, dS, wn = _level_case(6, 10)
        with pytest.raises(MlsynthConfigError, match="'A'.*cap"):
            _level(dY, dS, wn, trim_rate=0.35, max_trim_rate=0.45, rule="reference", level="A")


# --- PANGEO end to end ----------------------------------------------------------------------------------------------

#: One treated market's post-period sales are raised by this much per period,
#: an effect its spend does not explain: the pair it sits in is an outlier.
_SHOCK = 60.0
_THETA = 1.5


def _paired_panel():
    from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
    d = make_seasonal_sales_panel(units_per_arm=16, arms=("A", "B"), T=104, seed=1, n_post=8)
    d["spend"] = 10.0 + np.random.default_rng(1).normal(size=len(d))
    pop = {u: float(v) for u, v in zip(sorted(d.unit.unique()), np.random.default_rng(2).uniform(1.0, 5.0, 32))}
    d["pop"] = d.unit.map(pop)
    return d


def _cfg(d, **kw):
    cfg = dict(df=d, outcome="sales", arm="arm", unitid="unit", time="time", post_col="post_col",
               max_supergeo_size=2, compute_power=False, display_graphs=False)
    cfg.update(kw)
    return cfg


@pytest.fixture(scope="module")
def tm_fit():
    """A design, then the experiment it planned: spend raised in every treated market by a market-specific amount,
    sales by _THETA times that, and one treated market's sales by _SHOCK more. Population-weighted, so the pairs
    carry unequal weights."""
    d = _paired_panel()
    des = PANGEO(_cfg(d.copy(), weight_col="pop")).fit()
    treated = sorted(u for u, a in des.assignment.items() if a == "treatment")
    rng = np.random.default_rng(5)
    bump = {u: float(rng.uniform(1.0, 9.0)) for u in sorted(d.unit.unique())}
    post_t = (d.post_col == 1) & d.unit.isin(treated)
    d.loc[post_t, "spend"] += d.loc[post_t, "unit"].map(bump)
    d.loc[post_t, "sales"] += _THETA * d.loc[post_t, "unit"].map(bump)
    d.loc[(d.post_col == 1) & (d.unit == treated[0]), "sales"] += _SHOCK
    res = PANGEO(_cfg(d, weight_col="pop", spend_col="spend", trimmed_match=True)).fit()
    return d, res, treated[0]


def _program_pairs(res):
    return [p for arm in res.arm_designs for p in res.arm_designs[arm].pairs]


class TestPangeoTrimmedMatch:
    def test_every_level_gets_a_trimmed_match_fit(self, tm_fit):
        _, res, _ = tm_fit
        e = res.effects
        assert set(e.trimmed) == {"program"} | {str(a) for a in res.arm_designs}
        for key, fit in e.trimmed.items():
            assert isinstance(fit, TrimmedMatchFit)
            assert np.isfinite(fit.estimate) and fit.ci_lower <= fit.estimate <= fit.ci_upper
            assert fit.level == pytest.approx(1.0 - e.alpha) and fit.rule == "paper" and fit.data_driven
        assert e.trimmed["program"].n_pairs == len(_program_pairs(res))

    def test_with_no_trimming_every_level_is_the_ratio(self, tm_fit):
        _, res, _ = tm_fit
        for key, fit in res.effects.trimmed.items():
            first = fit.candidates[0]
            assert first.trimmed_per_side == 0
            assert first.estimate == pytest.approx(res.effects.ratio[key].iroas, rel=1e-12)

    def test_the_outlying_pair_is_trimmed_and_the_ratio_is_not(self, tm_fit):
        _, res, shocked = tm_fit
        fit, ratio = res.effects.trimmed["program"], res.effects.ratio["program"]
        k = next(i for i, p in enumerate(_program_pairs(res)) if shocked in p.treatment)
        assert fit.trimmed_per_side >= 1 and k in fit.trimmed_pairs
        assert abs(fit.estimate - _THETA) < 0.25 < abs(ratio.iroas - _THETA)

    def test_the_program_level_is_the_core_on_its_pairs_contrasts(self, tm_fit):
        """Rebuilt pair by pair from the frame, so a program level that paired a response contrast with another
        pair's spend contrast, or weighted one and not the other, would differ."""
        d, res, _ = tm_fit
        pre, post = d[d.post_col == 0], d[d.post_col == 1]

        def m(frame, col, units):
            f = frame[frame.unit.isin(units)]
            return (f[col] * f["pop"]).groupby(f.time).sum().div(f["pop"].groupby(f.time).sum()).mean()

        def did(col, t, c):
            return (m(post, col, t) - m(pre, col, t)) - (m(post, col, c) - m(pre, col, c))

        dY, dS, w = [], [], []
        for p in _program_pairs(res):
            t, c = list(p.treatment), list(p.control)
            dY.append(did("sales", t, c))
            dS.append(did("spend", t, c))
            w.append(float(d.loc[d.unit.isin(t + c)].groupby("unit")["pop"].first().sum()))
        wn = np.asarray(w, float) / sum(w)
        want = fit_trimmed_match(wn * np.asarray(dY), wn * np.asarray(dS), level=1.0 - res.effects.alpha)
        got = res.effects.trimmed["program"]
        assert len(set(w)) > 1 and want.trimmed_per_side >= 1
        assert got.estimate == pytest.approx(want.estimate, rel=1e-9)
        assert (got.ci_lower, got.ci_upper) == pytest.approx((want.ci_lower, want.ci_upper), rel=1e-8)
        assert got.trimmed_pairs == want.trimmed_pairs

    def test_the_trim_settings_reach_every_level(self, tm_fit):
        d, res, _ = tm_fit
        got = PANGEO(_cfg(d, weight_col="pop", spend_col="spend", trimmed_match=True, trim_rate=0.1,
                          max_trim_rate=0.2, trim_rule="reference", power_alpha=0.2)).fit().effects
        assert set(got.trimmed) == set(res.effects.trimmed)
        for fit in got.trimmed.values():
            assert (fit.rule, fit.trim_rate, fit.max_trim_rate, fit.data_driven) == ("reference", 0.1, 0.2, False)
            assert fit.level == pytest.approx(0.8)

    def test_the_summary_has_a_row_per_level(self, tm_fit):
        _, res, _ = tm_fit
        t = res.effects.trimmed_summary()
        assert list(t.index) == ["program"] + [str(a) for a in res.arm_designs]
        assert t.index.name == "level"
        assert {"iroas", "ci_lower", "ci_upper", "level_conf", "trim_rate", "trimmed_per_side", "n_pairs",
                "wilcoxon_p"} <= set(t.columns)
        assert t.loc["program", "iroas"] == res.effects.trimmed["program"].estimate


class TestPangeoTrimmedMatchConfig:
    @pytest.mark.parametrize("kw", [dict(trim_rate=0.1), dict(max_trim_rate=0.3), dict(trim_rule="reference")])
    def test_trim_settings_need_trimmed_match(self, kw):
        with pytest.raises(MlsynthConfigError, match="need trimmed_match"):
            PANGEO(_cfg(_paired_panel(), spend_col="spend", **kw))

    def test_a_fixed_rate_above_the_maximum_is_refused(self):
        with pytest.raises(MlsynthConfigError, match="max_trim_rate"):
            PANGEO(_cfg(_paired_panel(), spend_col="spend", trimmed_match=True, trim_rate=0.3, max_trim_rate=0.2))

    @pytest.mark.parametrize("kw, bound", [(dict(trim_rate=0.5), "less than 0.5"),
                                           (dict(trim_rate=-0.1), "greater than or equal to 0"),
                                           (dict(max_trim_rate=0.5), "less than 0.5"),
                                           (dict(max_trim_rate=-0.1), "greater than or equal to 0")])
    def test_rates_outside_zero_to_one_half_are_refused(self, kw, bound):
        """Refused by the field's own range, not by a later check: trim_rate = 0.5 also exceeds the default
        max_trim_rate, and that refusal would not tell the user the rate itself is out of range."""
        (name,) = kw
        with pytest.raises(MlsynthConfigError, match=rf"{name}\s+Input should be {bound}"):
            PANGEO(_cfg(_paired_panel(), spend_col="spend", trimmed_match=True, **kw))
