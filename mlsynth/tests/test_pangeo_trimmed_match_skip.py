"""Tests for the Trimmed Match sweep's infeasibility test (Chen and Au 2022, AOAS 16(1) 1-20).

Inside a piece of Lemma 2, |T(theta)| <= c is H S_w(theta) - B(theta)^2 >= 0, with B the body's sum,
S_w the winsorized residuals' centred sum of squares and H = c^2 (n - 2m) / (n - 2m - 1). The sweep
skips the winsorized moments of a piece whose least B^2 exceeds H times the most S_w can take there,
which the all-pair spread at the piece's ends bounds. Each of the three bounds is checked as an
enclosure against exact rational arithmetic on the panel's doubles, over integer, float, outlying,
scaled (subnormal to overflow) and levelled panels; the skip is checked to leave the sweep's output
unchanged, and to skip most pieces on a panel whose spends all differ.
"""

from __future__ import annotations

import math
from fractions import Fraction
from unittest import mock

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth.utils.pangeo_helpers import trimmed_match as core

_SETTINGS = dict(max_examples=150, deadline=None,
                 suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])


# --------------------------------------------------------------------------
# panels
# --------------------------------------------------------------------------

def _int_panel(min_n=3, max_n=9, lo=-20, hi=20):
    """Integer pair deltas: ties, collinear triples, zero spends."""
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(
        st.lists(st.integers(lo, hi), min_size=n, max_size=n),
        st.lists(st.integers(lo, hi), min_size=n, max_size=n)))


#: Zero, or a magnitude in [1e-3, 1e3]: values whose products round.
_VALUE = st.one_of(st.just(0.0), st.floats(1e-3, 1e3), st.floats(-1e3, -1e-3))


def _float_panel(min_n=3, max_n=9):
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(
        st.lists(_VALUE, min_size=n, max_size=n),
        st.lists(_VALUE, min_size=n, max_size=n)))


def _floats(panel):
    y, x = panel
    return [float(v) for v in y], [float(v) for v in x]


def _scaled(args):
    (y, x), (sy, sx) = args
    return [float(v) * sy for v in y], [float(v) * sx for v in x]


def _levelled(args):
    (y, x), (ly, lx) = args
    return [float(v) + ly for v in y], [float(v) + lx for v in x]


def _outlier(args):
    """One pair's response or spend times 1e12, the response then scaled by 1e-12, 1 or 1e12."""
    (y, x), i, which, s = args
    y, x = _floats((y, x))
    i %= len(y)
    if which == "y":
        y[i] *= 1e12
    else:
        x[i] *= 1e12
    return [v * s for v in y], x


#: (response scale, spend scale): squares below the normal range (2^-540, and subnormal responses at
#: 2^-1060) and sums of squares near or past overflow (2^500).
_SCALES = [(2.0 ** -540, 1.0), (2.0 ** -540, 2.0 ** -300), (2.0 ** 500, 2.0 ** 300), (2.0 ** 500, 1.0)]
_TINY = [(2.0 ** -1060, 1.0), (2.0 ** -540, 2.0 ** -300)]
#: A shared level on the responses, the spends or both: residuals far larger than their differences.
_LEVELS = [(2.0 ** 40, 0.0), (0.0, 2.0 ** 40), (2.0 ** 40, 2.0 ** 40), (2.0 ** 30, 2.0 ** 30)]

_PANELS = st.one_of(
    _int_panel().map(_floats),
    _float_panel(),
    st.tuples(_int_panel(), st.sampled_from(_SCALES)).map(_scaled),
    st.tuples(_float_panel(), st.sampled_from(_TINY)).map(_scaled),
    st.tuples(_int_panel(), st.sampled_from(_LEVELS)).map(_levelled),
    st.tuples(_int_panel(), st.integers(0, 8), st.sampled_from(["y", "x"]),
              st.sampled_from([1e-12, 1.0, 1e12])).map(_outlier),
)


def _arrays(panel):
    y, x = panel
    return np.array(y, dtype=float), np.array(x, dtype=float)


def _grid(n, data):
    """Distinct trims with zero to two thresholds each."""
    ms = sorted(data.draw(st.sets(st.integers(0, (n - 2) // 2), min_size=1), label="ms"))
    crits = [data.draw(st.lists(st.sampled_from([0.6745, 1.645, 2.5, 6.0]), max_size=2), label="crits")
             for _ in ms]
    return ms, crits


# --------------------------------------------------------------------------
# exact arithmetic on the panel's doubles
# --------------------------------------------------------------------------

def _pieces(y, x):
    """The sweep's pieces, from its own functions: ends and residual orders."""
    bps = core._breakpoints(y, x)
    lo = np.concatenate([[-np.inf], bps])
    hi = np.concatenate([bps, [np.inf]])
    return lo, hi, core._piece_orders(y, x, bps, 0, bps.size + 1)


def _exact(v):
    return [Fraction(float(a)) for a in v]


def _end(v):
    return Fraction(float(v)) if math.isfinite(v) else None


def _moments(Y, X, order, m):
    """The body sums and the winsorized centred moments, in the piece's order."""
    n = len(order)
    ys = [Y[i] for i in order]
    xs = [X[i] for i in order]
    wy = [ys[m]] * m + ys[m:n - m] + [ys[n - m - 1]] * m
    wx = [xs[m]] * m + xs[m:n - m] + [xs[n - m - 1]] * m
    my, mx = sum(wy) / n, sum(wx) / n
    sxx = sum((v - mx) ** 2 for v in wx)
    sxy = sum((u - my) * (v - mx) for u, v in zip(wy, wx))
    syy = sum((u - my) ** 2 for u in wy)
    return sum(ys[m:n - m]), sum(xs[m:n - m]), sxx, sxy, syy


def _spread_at(Y, X, t):
    """Every pair's residuals' centred sum of squares at t."""
    e = [a - t * b for a, b in zip(Y, X)]
    mean = sum(e) / len(e)
    return sum((v - mean) ** 2 for v in e)


def _least_square(yb, xb, lo, hi):
    """The least (yb - t xb)^2 over [lo, hi], an end None where the piece is unbounded."""
    if xb == 0:
        return yb * yb
    root = yb / xb
    if (lo is None or root >= lo) and (hi is None or root <= hi):
        return Fraction(0)
    return min((yb - t * xb) ** 2 for t in (lo, hi) if t is not None)


def _sorted_at(Y, X, order, t):
    """Whether the piece's order sorts the residuals at t."""
    e = [Y[i] - t * X[i] for i in order]
    return all(a <= b for a, b in zip(e, e[1:]))


def _mid(lo, hi):
    """The midpoint at which the sweep orders a piece (``_piece_orders``)."""
    return lo + (hi - lo) / 2.0


# --------------------------------------------------------------------------
# the three bounds
# --------------------------------------------------------------------------

class TestBodyBound:
    """``_body_down``: a double at most the least B^2 on the piece."""

    @settings(**_SETTINGS)
    @given(panel=_PANELS)
    def test_it_is_at_most_the_least_square_of_the_body_sum(self, panel):
        y, x = _arrays(panel)
        n = y.size
        lo, hi, order = _pieces(y, x)
        ms = list(range((n - 2) // 2 + 1))
        ys, xs = y[order], x[order]
        yb, xb, ay, ax = (core._body_sums(v, ms) for v in (ys, xs, np.abs(ys), np.abs(xs)))
        Y, X = _exact(y), _exact(x)
        for k, m in enumerate(ms):
            low = core._body_down(yb[k], xb[k], ay[k], ax[k], lo, hi, n)
            for r in range(lo.size):
                body = order[r][m:n - m]
                want = _least_square(sum(Y[i] for i in body), sum(X[i] for i in body),
                                     _end(lo[r]), _end(hi[r]))
                assert math.isfinite(low[r]) and Fraction(float(low[r])) <= want, (r, m, low[r], float(want))

    def test_an_infinite_end_gives_zero(self):
        one = np.ones(2)
        low = core._body_down(10.0 * one, one, 10.0 * one, one,
                              np.array([-np.inf, 1.0]), np.array([0.0, np.inf]), 3)
        assert low.tolist() == [0.0, 0.0]

    def test_a_body_sum_that_changes_sign_on_the_piece_gives_zero(self):
        # B(t) = 1 - t on [0, 2] is 1 at 0 and -1 at 2
        one = np.ones(1)
        assert core._body_down(one, one, one, one, np.zeros(1), 2.0 * one, 3)[0] <= 0.0

    def test_it_is_the_end_nearer_zero(self):
        # B(t) = 4 - t on [1, 3] is 3 at 1 and 1 at 3
        one = np.ones(1)
        low = core._body_down(4.0 * one, one, 4.0 * one, one, one, 3.0 * one, 3)[0]
        assert 1.0 - 1e-10 <= low <= 1.0

    def test_an_overflowing_square_gives_zero(self):
        one = np.ones(1)
        assert core._body_down(1e200 * one, 0.0 * one, 1e200 * one, 0.0 * one, one, 2.0 * one, 3)[0] == 0.0


class TestSpreadBound:
    """``_spread_up``: a double at least the winsorized residuals' spread at either end."""

    @settings(**_SETTINGS)
    @given(panel=_PANELS)
    def test_it_is_at_least_every_winsorized_spread_at_the_ends(self, panel):
        y, x = _arrays(panel)
        n = y.size
        lo, hi, order = _pieces(y, x)
        up = core._spread_up(core._spread(y, x), lo, hi, n)
        Y, X = _exact(y), _exact(x)
        for r in range(lo.size):
            assert not math.isnan(up[r])
            if not (math.isfinite(lo[r]) and math.isfinite(hi[r])):
                assert up[r] == math.inf
                continue
            if up[r] == math.inf:
                continue
            bound = Fraction(float(up[r]))
            ends = (Fraction(float(lo[r])), Fraction(float(hi[r])))
            for t in ends:
                assert _spread_at(Y, X, t) <= bound
            # the winsorized spread, wherever the piece's order is the residuals' at its midpoint
            if not _sorted_at(Y, X, order[r], Fraction(float(_mid(lo[r], hi[r])))):
                continue
            for m in range((n - 2) // 2 + 1):
                _, _, sxx, sxy, syy = _moments(Y, X, order[r], m)
                for t in ends:
                    assert syy - 2 * t * sxy + t * t * sxx <= bound, (r, m, float(t))

    @settings(**_SETTINGS)
    @given(panel=_PANELS, t=st.floats(allow_nan=False, allow_infinity=False))
    def test_it_bounds_the_all_pair_spread_at_any_theta(self, panel, t):
        y, x = _arrays(panel)
        up = core._spread_up(core._spread(y, x), np.array([t]), np.array([t]), y.size)[0]
        assert not math.isnan(up)
        if up != math.inf:
            assert _spread_at(_exact(y), _exact(x), Fraction(t)) <= Fraction(float(up))

    @settings(**_SETTINGS)
    @given(panel=st.tuples(_int_panel(), st.sampled_from(_LEVELS)).map(_levelled))
    def test_the_spread_is_centred_so_a_shared_level_adds_nothing(self, panel):
        # tightness: moments about zero would carry the level's square; the centred ones are within
        # the mean's rounding (n delta^2, under 2e-7 here) of the exact centred moments
        y, x = _arrays(panel)
        n = y.size
        Y, X = _exact(y), _exact(x)
        my, mx = sum(Y) / n, sum(X) / n
        want = (sum((v - mx) ** 2 for v in X), sum((u - my) * (v - mx) for u, v in zip(Y, X)),
                sum((u - my) ** 2 for u in Y))
        room = Fraction(1, 10 ** 6) * (want[0] + want[2])
        for got, w in zip(core._spread(y, x), want):
            assert abs(Fraction(got) - w) <= room, (got, float(w))

    @settings(**_SETTINGS)
    @given(panel=_int_panel())
    def test_on_integer_panels_every_piece_is_sorted_at_its_midpoint(self, panel):
        # the premise the winsorized check above filters on holds on every integer panel, so the
        # filter does not empty that check
        y, x = _arrays(_floats(panel))
        lo, hi, order = _pieces(y, x)
        Y, X = _exact(y), _exact(x)
        for r in range(1, lo.size - 1):
            assert _sorted_at(Y, X, order[r], Fraction(float(_mid(lo[r], hi[r]))))

    def test_an_infinite_end_gives_infinity(self):
        up = core._spread_up((1.0, 0.0, 1.0), np.array([-np.inf, 1.0]), np.array([0.0, np.inf]), 3)
        assert up.tolist() == [math.inf, math.inf]

    def test_it_is_the_larger_end(self):
        # S(t) = 1 + t^2 on [1, 3] is 2 at 1 and 10 at 3
        up = core._spread_up((1.0, 0.0, 1.0), np.array([1.0]), np.array([3.0]), 3)[0]
        assert 10.0 <= up <= 10.0 * (1.0 + 1e-10)

    def test_an_overflowing_spread_gives_infinity(self):
        up = core._spread_up((1e300, 1e300, 1e300), np.array([-1e10]), np.array([1e10]), 3)[0]
        assert up == math.inf


class TestThreshold:
    """``_threshold_up``: a double at least H s."""

    @settings(**_SETTINGS)
    @given(c=st.floats(0.01, 100.0), n=st.integers(3, 10 ** 6), data=st.data(),
           s=st.one_of(st.just(0.0), st.floats(0.0, 1e-300), st.floats(1e-300, 1e300),
                       st.floats(1e300, 1.7e308)))
    def test_it_is_at_least_h_times_the_spread(self, c, n, data, s):
        m = data.draw(st.integers(0, (n - 2) // 2), label="m")
        got = core._threshold_up(c, n, m, np.array([s]))[0]
        assert not math.isnan(got)
        if got != math.inf:
            assert Fraction(c) ** 2 * (n - 2 * m) / (n - 2 * m - 1) * Fraction(s) <= Fraction(float(got))

    def test_it_is_close_to_h_times_the_spread(self):
        got = core._threshold_up(2.0, 10, 2, np.array([3.0]))[0]
        assert 4.0 * 6 / 5 * 3.0 <= got <= 4.0 * 6 / 5 * 3.0 * (1.0 + 1e-14)


# --------------------------------------------------------------------------
# the skip in the sweep
# --------------------------------------------------------------------------

def _spy(name):
    """Patch ``core.<name>`` with a wrapper recording each call's arguments and result."""
    real = getattr(core, name)
    calls = []

    def wrapper(*args):
        out = real(*args)
        calls.append((args, out))
        return out
    return mock.patch.object(core, name, side_effect=wrapper), calls


def _no_skip(yb, *args):
    return np.zeros(yb.shape, dtype=bool)


class TestSweep:
    @settings(**_SETTINGS)
    @given(panel=_PANELS, data=st.data())
    def test_a_skipped_piece_has_no_theta_with_t_at_most_c(self, panel, data):
        # end to end, against the trim's largest threshold from the grid, not the one the sweep passed
        y, x = _arrays(panel)
        n = y.size
        ms, crits = _grid(n, data)
        patch, calls = _spy("_certified")
        with patch:
            core._sweep(y, x, ms, crits)
        lo_all, hi_all, order = _pieces(y, x)
        Y, X = _exact(y), _exact(x)
        assert len(calls) == sum(1 for cs in crits if cs)
        for args, out in calls:
            m = args[-1]
            c = max(crits[ms.index(m)])
            H = Fraction(c) ** 2 * (n - 2 * m) / (n - 2 * m - 1)
            for r in np.flatnonzero(out):
                lo, hi = lo_all[r], hi_all[r]
                assert math.isfinite(lo) and math.isfinite(hi)
                if not _sorted_at(Y, X, order[r], Fraction(float(_mid(lo, hi)))):
                    continue
                yb, xb, sxx, sxy, syy = _moments(Y, X, order[r], m)
                a, b, q0 = xb * xb - H * sxx, xb * yb - H * sxy, yb * yb - H * syy
                pts = [Fraction(float(lo)), Fraction(float(hi))]
                if a > 0 and pts[0] < b / a < pts[1]:
                    pts.append(b / a)
                assert min(a * t * t - 2 * b * t + q0 for t in pts) > 0, (r, m, c)

    @settings(**_SETTINGS)
    @given(panel=_PANELS, data=st.data())
    def test_the_sweep_gives_the_skip_test_what_its_bounds_assume(self, panel, data):
        # per piece: the body's sums of the responses and spends and of their magnitudes, in the
        # piece's order and within their rounding (gamma_{N-1} <= N u, Rump 2010, Theorem 2.1); a
        # spread at least every pair's at the ends; and the trim's largest threshold
        y, x = _arrays(panel)
        n = y.size
        ms, crits = _grid(n, data)
        patch, calls = _spy("_certified")
        with patch:
            core._sweep(y, x, ms, crits)
        lo_all, _, order = _pieces(y, x)
        Y, X = _exact(y), _exact(x)
        for (yb, xb, ay, ax, s_up, lo, hi, c, _, m), _ in calls:
            assert c == max(crits[ms.index(m)])
            start = int(np.flatnonzero(lo_all == lo[0])[0])
            room = (n - 2 * m) * Fraction(2) ** -53
            for r in range(lo.size):
                body = order[start + r][m:n - m]
                for sums, mags, V in ((yb, ay, Y), (xb, ax, X)):
                    total = sum(V[i] for i in body)
                    size = sum(abs(V[i]) for i in body)
                    assert abs(Fraction(float(sums[r])) - total) <= room * size, (r, m)
                    assert abs(Fraction(float(mags[r])) - size) <= room * size, (r, m)
                if math.isfinite(lo[r]) and math.isfinite(hi[r]) and s_up[r] != math.inf:
                    for t in (lo[r], hi[r]):
                        assert _spread_at(Y, X, Fraction(float(t))) <= Fraction(float(s_up[r])), (r, t)

    @settings(**_SETTINGS)
    @given(panel=_PANELS, data=st.data())
    def test_skipping_leaves_the_sweep_unchanged(self, panel, data):
        y, x = _arrays(panel)
        n = y.size
        ms, crits = _grid(n, data)
        block = data.draw(st.sampled_from([core._BLOCK, 2 * n, 3 * n]), label="block")
        with mock.patch.object(core, "_BLOCK", block):
            got = core._sweep(y, x, ms, crits)
            with mock.patch.object(core, "_certified", side_effect=_no_skip):
                want = core._sweep(y, x, ms, crits)
        assert got == want

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(seed=st.integers(0, 2 ** 32 - 1), n=st.integers(3, 40), kind=st.integers(0, 4),
           rule=st.sampled_from(["paper", "fixed"]))
    def test_skipping_leaves_the_fit_unchanged_on_larger_panels(self, seed, n, kind, rule):
        rng = np.random.default_rng(seed)
        if kind == 0:      # heavy tails, three spend values
            y = rng.standard_t(2, n) * 10.0 ** rng.integers(-3, 6)
            x = rng.choice([1.0, 2.0, 3.0], n)
        elif kind == 1:    # every spend differs
            y = rng.standard_normal(n) * 10.0 ** rng.integers(-3, 6)
            x = rng.lognormal(0.0, 0.5, n)
        elif kind == 2:    # an outlying pair and mixed-sign spend
            y = rng.standard_normal(n)
            y[rng.integers(n)] *= 1e12
            x = rng.standard_normal(n)
        elif kind == 3:    # a large shared level, small differences
            y = 1e8 + rng.standard_normal(n) * 1e-2
            x = 1.0 + rng.integers(0, 3, n) * 1e-6
        else:              # small integers
            y = rng.integers(-4, 5, n).astype(float)
            x = rng.integers(-2, 4, n).astype(float)
        if rule == "paper":
            ms, crits = core._paper_search(n, 0.9, 0.25)
        else:
            m = min(core.trim_count(0.1, n, "paper"), (n - 2) // 2)
            ms, crits = [m], [[core.critical_value(0.5, n, m, "paper"), core.critical_value(0.9, n, m, "paper")]]
        got = core._fit_grid(y, x, ms, crits)
        with mock.patch.object(core, "_certified", side_effect=_no_skip):
            want = core._fit_grid(y, x, ms, crits)
        assert got == want

    def test_most_pieces_are_skipped_when_every_spend_differs(self):
        rng = np.random.default_rng(0)
        n = 40
        y = rng.standard_t(2, n) * 1e4
        x = rng.lognormal(0.0, 0.5, n)
        ms, crits = core._paper_search(n, 0.9, 0.25)
        patch, calls = _spy("_winsorized_moments")
        with patch:
            core._sweep(y, x, ms, crits)
        pieces = core._breakpoints(y, x).size + 1
        rows = sum(args[0].shape[0] for args, _ in calls)
        assert rows <= 0.5 * pieces * len(ms)

    def test_a_block_whose_pieces_are_all_skipped_adds_nothing(self):
        # with two pieces a block, a block holding neither infinite piece can be certified whole
        rng = np.random.default_rng(1)
        n = 12
        y = rng.standard_t(2, n) * 1e3
        x = rng.lognormal(0.0, 0.5, n)
        ms, crits = [0, 2], [[0.6745], [0.6745, 1.645]]
        patch, calls = _spy("_certified")
        with mock.patch.object(core, "_BLOCK", 2 * n):
            with patch:
                got = core._sweep(y, x, ms, crits)
            with mock.patch.object(core, "_certified", side_effect=_no_skip):
                want = core._sweep(y, x, ms, crits)
        assert any(out.all() for _, out in calls)
        assert got == want
