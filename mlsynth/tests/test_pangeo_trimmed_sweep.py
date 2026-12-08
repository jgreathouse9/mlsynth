"""Tests for the compiled Trimmed Match sweep (``mlsynth/utils/pangeo_helpers/trimmed_sweep.py``).

The sweep walks theta from -inf to +inf through the crossings theta_ij = (Y_j - Y_i) / (X_j - X_i), keeping the
residuals Y_i - theta X_i in order by swapping adjacent pairs, and for each trim m it closes a segment whenever a
swap changes its body (ranks m .. n - m - 1) or its winsorizing ends (ranks m and n - m - 1). On each segment it
looks for a root of the trimmed sum and the hull of |T| <= c (Chen and Au 2022, AOAS 16(1) 1-20, eqs. 5.2, 5.4
and 5.7). The public functions built on it are checked against exact rational arithmetic in
``test_pangeo_trimmed_match.py``; this file checks the sweep's own parts: its sort, the screen that skips a
segment's exact moments, the running sums' rounding bounds, the trims sharing one sweep, the exact sum that
decides a body whose spend cancels, and the candidate at a breakpoint where several crossings round together.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from mlsynth.utils.pangeo_helpers import trimmed_match as core
from mlsynth.utils.pangeo_helpers import trimmed_sweep as ks

_SETTINGS = dict(max_examples=150, deadline=None,
                 suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])


# --------------------------------------------------------------------------
# panels
# --------------------------------------------------------------------------

def _int_panel(min_n=3, max_n=9, lo=-20, hi=20):
    """Integer pair deltas: ties, collinear triples, zero spends, crossings shared by several pairs."""
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(
        st.lists(st.integers(lo, hi), min_size=n, max_size=n),
        st.lists(st.integers(lo, hi), min_size=n, max_size=n)))


#: Zero, or a magnitude in [1e-3, 1e3]: values whose products round.
_VALUE = st.one_of(st.just(0.0), st.floats(1e-3, 1e3), st.floats(-1e3, -1e-3))


def _float_panel(min_n=3, max_n=12):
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


#: (response scale, spend scale): squares below the normal range and sums of squares near or past overflow.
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


def _crit(crits):
    width = max([len(c) for c in crits] + [1])
    out = np.full((len(crits), width), np.nan)
    for k, c in enumerate(crits):
        out[k, :len(c)] = c
    return out


def _run(y, x, ms, crits, **kw):
    return ks.sweep(y, x, np.asarray(ms, dtype=np.int64), _crit(crits), **kw)


def _same(a, b):
    """Two sweeps' outputs agree: estimates, se, candidate sets, hulls (to rounding of a hull end)."""
    ea, sa, lo_a, hi_a, ha, va, ka, _ = a
    eb, sb, lo_b, hi_b, hb, vb, kb, _ = b
    np.testing.assert_array_equal(ea, eb)
    np.testing.assert_array_equal(sa, sb)
    np.testing.assert_array_equal(lo_a, lo_b)
    np.testing.assert_array_equal(hi_a, hi_b)
    np.testing.assert_array_equal(va, vb)
    np.testing.assert_array_equal(ka, kb)
    np.testing.assert_allclose(ha, hb, rtol=1e-9, atol=0)


# --------------------------------------------------------------------------
# the sort of the crossings
# --------------------------------------------------------------------------

_ANY_DOUBLE = st.one_of(st.floats(allow_nan=False), st.sampled_from([0.0, -0.0, math.inf, -math.inf,
                                                                      5e-324, -5e-324, 1.7e308]))


class TestRadixArgsort:
    @settings(**_SETTINGS)
    @given(st.lists(_ANY_DOUBLE, max_size=60))
    def test_it_is_the_stable_order_with_negative_zero_first(self, values):
        v = np.array(values, dtype=float)
        got = ks._radix_argsort(v)
        # the stable order of (value, -0.0 before 0.0, index)
        want = np.lexsort((np.arange(v.size), ~np.signbit(v), v))
        np.testing.assert_array_equal(got, want)

    def test_one_key_and_none(self):
        assert ks._radix_argsort(np.array([3.5])).tolist() == [0]
        assert ks._radix_argsort(np.empty(0)).tolist() == []

    def test_a_digit_shared_by_every_key_is_skipped_without_reordering(self):
        # keys equal in their low 44 bits: four passes see one digit, which must leave the order alone
        v = np.array([4.0, 1.0, 2.0, 1.0, 3.0])
        assert ks._radix_argsort(v).tolist() == [1, 3, 2, 4, 0]


def _flat_candidates(y, x, m):
    """Exact: on every piece where trim m's body sums to zero in response and spend, its finite ends and the
    points inside it where a pair of ranks k, n - 1 - k sums to zero (the kinks of D)."""
    Y, X = [Fraction(v) for v in y], [Fraction(v) for v in x]
    n = len(Y)
    bps = sorted({(Y[j] - Y[i]) / (X[j] - X[i]) for i in range(n) for j in range(i + 1, n) if X[i] != X[j]})
    if not bps:
        return set()
    pieces = [(None, bps[0], bps[0] - 1)] + [(a, b, (a + b) / 2) for a, b in zip(bps, bps[1:])]
    pieces.append((bps[-1], None, bps[-1] + 1))
    out = set()
    for lo, hi, t in pieces:
        order = sorted(range(n), key=lambda i: (Y[i] - t * X[i], i))
        body = order[m:n - m]
        if sum(X[i] for i in body) != 0 or sum(Y[i] for i in body) != 0:
            continue
        out |= {e for e in (lo, hi) if e is not None}
        for k in range(m, n - m):
            a, b = order[k], order[n - 1 - k]
            if X[a] + X[b] != 0:
                kink = (Y[a] + Y[b]) / (X[a] + X[b])
                if (lo is None or kink >= lo) and (hi is None or kink <= hi):
                    out.add(kink)
    return out


def _assert_flat_candidates_kept(y, x, ms):
    out = _run(np.array(y, dtype=float), np.array(x, dtype=float), ms, [[] for _ in ms])
    vals, kk = out[5], out[6]
    for k, m in enumerate(ms):
        got = vals[kk == k]
        for want in _flat_candidates(y, x, m):
            assert np.any(np.abs(got - float(want)) <= 1e-12 * abs(float(want))), (m, float(want), got)


# --------------------------------------------------------------------------
# the sweep
# --------------------------------------------------------------------------

class TestSweep:
    def test_smoke(self):
        y = np.array([1.0, 2.5, -0.5, 3.0, 2.0, 0.7])
        x = np.array([0.5, 1.0, -0.2, 1.4, 0.9, 0.4])
        est, se, lo, hi, hulls, vals, kk, counts = _run(y, x, [0, 1, 2], [[1.645], [1.645], [1.645]])
        assert np.isfinite(est).all() and np.isfinite(se).all()
        assert (lo <= est).all() and (est <= hi).all()
        assert (hulls[:, 0, 0] <= est).all() and (est <= hulls[:, 0, 1]).all()
        assert counts[1] == 15  # every pair of six with distinct spends crosses once

    def test_it_agrees_with_the_public_estimate_and_interval(self):
        rng = np.random.default_rng(0)
        x = rng.lognormal(0, 1, 30)
        y = 2 * x + rng.standard_t(3, 30)
        est, se, lo, hi, hulls, *_ = _run(y, x, [3], [[1.645]])
        # the root is sy / sx from sums in the segment's order, so it can differ from another order's by an ulp
        assert est[0] == pytest.approx(core.estimate_iroas(y, x, 3), rel=1e-13, abs=0)
        assert se[0] == pytest.approx(core.reference_std_error(y, x, 3, est[0]), rel=1e-13, abs=0)
        ci = (min(hulls[0, 0, 0], lo[0]), max(hulls[0, 0, 1], hi[0]))
        assert ci == pytest.approx(core.confidence_interval(y, x, 3, 1.645), rel=1e-12, abs=0)

    def test_no_root_gives_nan(self):
        # every body's spend is zero while its response is not
        y = np.array([1.0, 2.0, 3.0, 4.0])
        x = np.array([0.0, 0.0, 0.0, 0.0])
        est, se, lo, hi, hulls, vals, kk, _ = _run(y, x, [0, 1], [[1.0], []])
        assert np.isnan(est).all() and np.isnan(se).all() and vals.size == 0

    def test_two_pairs(self):
        y = np.array([1.0, 3.0])
        x = np.array([1.0, 1.0])
        est, *_ = _run(y, x, [0], [[]])
        assert est[0] == 2.0

    def test_a_flat_piece_gives_its_ends_and_kinks(self):
        # equal spend: the body's spend never cancels; a zero response and spend everywhere is flat
        y = np.array([0.0, 0.0, 0.0, 0.0])
        x = np.array([0.0, 0.0, 0.0, 0.0])
        est, se, lo, hi, hulls, vals, kk, _ = _run(y, x, [1], [[]])
        assert np.isnan(est[0])  # no crossing: one unbounded piece, no finite end to offer
        y = np.array([-1.0, 1.0, 0.0, 0.0, 2.0])
        x = np.array([1.0, -1.0, 0.0, 0.0, 1.0])
        want = core.trimmed_mean_zeros(y, x, 1)
        est, se, lo, hi, hulls, vals, kk, _ = _run(y, x, [1], [[]])
        np.testing.assert_array_equal(vals[kk == 0], want)

    def test_the_exact_sum_decides_a_body_whose_spend_cancels(self):
        # 0.1 + 0.2 - 0.3 is 2^-54 in binary, not 0: the root is sum Y / sum X in exact arithmetic,
        # at 1.4e17 here; a float sum gives 2^-54 or 0 depending on the order of addition
        y = np.array([1.0, 1.0, 1.0, 5.0])
        x = np.array([0.1, 0.2, -0.3, 0.0])
        X = sum(Fraction(v) for v in x)
        Y = sum(Fraction(v) for v in y)
        assert X != 0
        est, *_ = _run(y, x, [0], [[]])
        assert est[0] == float(Y / X)

    def test_a_root_inside_a_sliver_of_merged_crossings(self):
        # every crossing rounds to 1.0: the body that has the root exists only between them
        d = 1e-17
        y = np.array([-d, -d, d, d, -1.0, -1.0])
        x = np.array([0.0, 0.0, 0.0, 0.0, -1.0, -1.0])
        est, se, lo, hi, hulls, vals, kk, _ = _run(y, x, [2], [[]])
        assert est[0] == 1.0 and vals.tolist() == [1.0]

    def test_most_segments_are_skipped_when_every_spend_differs(self):
        rng = np.random.default_rng(3)
        n = 60
        x = rng.lognormal(0, 1, n)
        y = 2 * x + rng.standard_t(3, n)
        ms, crits = core._paper_search(n, 0.9, 0.25)
        *_, counts = _run(y, x, ms, crits)
        closes, exact = counts[2], counts[0]
        assert closes > 0 and exact < closes / 10

    @settings(**_SETTINGS)
    @given(_PANELS, st.data())
    def test_the_root_search_does_not_depend_on_the_intervals_asked_for(self, panel, data):
        # a swap at a winsorizing end leaves the body, and so the trimmed sum, unchanged: it closes the segment
        # the interval is screened on, not the one the roots are searched on
        y, x = _arrays(panel)
        ms, crits = _grid(y.size, data)
        with_ivs = _run(y, x, ms, crits)
        without = _run(y, x, ms, [[] for _ in ms])
        assert with_ivs[7][3] == without[7][3]
        np.testing.assert_array_equal(with_ivs[0], without[0])
        np.testing.assert_array_equal(with_ivs[1], without[1])

    @settings(**_SETTINGS)
    @given(_PANELS, st.data())
    def test_all_trims_in_one_sweep_equal_each_alone(self, panel, data):
        y, x = _arrays(panel)
        ms, crits = _grid(y.size, data)
        together = _run(y, x, ms, crits)
        for k, (m, cs) in enumerate(zip(ms, crits)):
            est, se, lo, hi, hulls, vals, kk, _ = _run(y, x, [m], [cs])
            np.testing.assert_array_equal(together[0][k], est[0])
            np.testing.assert_array_equal(together[1][k], se[0])
            np.testing.assert_array_equal(together[5][together[6] == k], vals)
            if cs:
                np.testing.assert_allclose(together[4][k, :len(cs)], hulls[0, :len(cs)], rtol=1e-9, atol=0)

    @settings(**_SETTINGS)
    @given(_PANELS, st.data())
    def test_the_screen_changes_nothing(self, panel, data):
        # with the screen off every segment's sums and moments are recomputed in full; the screen may only
        # skip segments whose answer it has proved
        y, x = _arrays(panel)
        ms, crits = _grid(y.size, data)
        _same(_run(y, x, ms, crits), _run(y, x, ms, crits, screen=False))

    @settings(**_SETTINGS)
    @given(_PANELS, st.data())
    def test_a_full_candidate_buffer_is_rerun_larger(self, panel, data):
        y, x = _arrays(panel)
        ms, crits = _grid(y.size, data)
        _same(_run(y, x, ms, crits), _run(y, x, ms, crits, buffer=1))

    @settings(**_SETTINGS)
    @given(_int_panel().map(_floats), st.sampled_from([(2.0 ** 500, 2.0 ** 300), (2.0 ** -540, 1.0),
                                                       (2.0 ** 300, 2.0 ** -300), (1.0, 2.0 ** 500)]),
           st.data())
    def test_scaling_by_powers_of_two_scales_theta(self, panel, scale, data):
        # Y -> a Y and X -> b X with a, b powers of two maps every theta to (a / b) theta exactly: the sweep
        # works on the data scaled to unit size, so its decisions cannot depend on the scale
        y, x = _arrays(panel)
        a, b = scale
        ms, crits = _grid(y.size, data)
        one = _run(y, x, ms, crits)
        big = _run(a * y, b * x, ms, crits)
        r = a / b
        np.testing.assert_array_equal(big[0], r * one[0])
        np.testing.assert_array_equal(big[1], r * one[1])
        np.testing.assert_array_equal(big[4], r * one[4])
        np.testing.assert_array_equal(big[5], r * one[5])
        np.testing.assert_array_equal(big[6], one[6])

    def test_far_hull_segments_never_reach_their_moments(self):
        # a winsorizing-end swap far from every interval is rejected from four end values and the trimmed sums,
        # counted in counts[4]; with the screen off none is
        rng = np.random.default_rng(3)
        n = 60
        x = rng.lognormal(0, 1, n)
        y = 2 * x + rng.standard_t(3, n)
        ms, crits = core._paper_search(n, 0.9, 0.25)
        *_, on = _run(y, x, ms, crits)
        *_, off = _run(y, x, ms, crits, screen=False)
        hull_only = on[2] - on[3]
        assert on[4] > hull_only / 2 and off[4] == 0
        assert on[2] == off[2]

    def test_a_larger_threshold_keeps_its_interval_beside_a_smaller_one(self):
        # the far gate rejects a hull segment only if it is far from every threshold's interval: each
        # threshold's hull is the one it has alone
        rng = np.random.default_rng(3)
        n = 60
        x = rng.lognormal(0, 1, n)
        y = 2 * x + rng.standard_t(3, n)
        ms = [0, 3, 6, 9]
        both = _run(y, x, ms, [[0.6745, 6.0]] * len(ms))
        for j, c in enumerate([0.6745, 6.0]):
            alone = _run(y, x, ms, [[c]] * len(ms))
            np.testing.assert_allclose(both[4][:, j], alone[4][:, 0], rtol=1e-9, atol=0)

    def test_the_screen_off_recomputes_every_segment(self):
        rng = np.random.default_rng(3)
        x = rng.lognormal(0, 1, 30)
        y = 2 * x + rng.standard_t(3, 30)
        *_, on = _run(y, x, [0, 3, 6], [[1.645], [1.645], []])
        *_, off = _run(y, x, [0, 3, 6], [[1.645], [1.645], []], screen=False)
        assert off[0] == off[2] == on[2] and on[0] < on[2]

    # panels on which a weakened screen skips a segment it has not proved, each found by a search over
    # integer, levelled and near-cancelling panels: a magnitude sum that shrinks as pairs come and go, a body
    # that turns flat mid-sweep, the kinks of D inside a flat stretch, and a root within INSIDE_TOL past a
    # segment's end while the body's responses are 1e-11
    @pytest.mark.parametrize("y, x, ms, crits", [
        ([2.00000001, -1e-08, -2.99999999, 0.0, -3.00000001, -1e-08, -3.00000001, 1.00000001, 3.0],
         [2.0, 0.0, -3.0, 0.0, -3.0, 0.0, -3.0, 1.0, 3.0], [0, 2, 3], [[6.0], [2.5, 1.645], [0.6745]]),
        ([0.0, 0.0, 0.0, 0.0, -1e-15, 1e-15, -1e-15, 1e-15, 1e-15, 0.0, 0.0, 0.0],
         [1.0, 1.0, -3.0, 1.0, 0.0, -1.0, 2.0, -1.0, -1.0, -1.0, -1.0, -2.0], [3, 4], [[2.5], [0.6745]]),
        ([-0.8, -0.7, 0.5, -0.3, 0.5, -0.2, 0.2], [-1.0, -1.0, 1.0, -1.0, 1.0, -0.0, -1.0], [0, 1, 2],
         [[2.5], [2.5, 1.645], [2.5, 6.0]]),
        ([1e-11, 1.0, 3e-11, -1e-11, 3e-11, 3e-11, -1.0], [-1.0, -2.0, -2.0, 0.0, -2.0, 1.0, 2.0], [0, 1],
         [[1.645, 0.6745], [6.0, 0.6745]]),
        # the same within a root segment that a winsorizing-end swap no longer closes: the body changes at a
        # crossing whose root lies within INSIDE_TOL past it
        ([1e-11, -2.0, 1e-11, -3e-11, 1.0, 2e-11, 1e-11], [-2.0, -1.0, 1.0, 2.0, 2.0, -2.0, 0.0], [0, 1, 2],
         [[], [], []]),
    ])
    def test_the_screen_changes_nothing_on_found_panels(self, y, x, ms, crits):
        y, x = np.array(y), np.array(x)
        _same(_run(y, x, ms, crits), _run(y, x, ms, crits, screen=False))

    @pytest.mark.parametrize("y, x, ms", [
        # a body that turns flat during the sweep, and kinks of D inside a flat stretch
        ([0.0, 0.0, 0.0, 0.0, -1e-15, 1e-15, -1e-15, 1e-15, 1e-15, 0.0, 0.0, 0.0],
         [1.0, 1.0, -3.0, 1.0, 0.0, -1.0, 2.0, -1.0, -1.0, -1.0, -1.0, -2.0], [3, 4]),
        ([-0.8, -0.7, 0.5, -0.3, 0.5, -0.2, 0.2], [-1.0, -1.0, 1.0, -1.0, 1.0, -0.0, -1.0], [0, 1, 2]),
    ])
    def test_flat_stretches_offer_their_ends_and_kinks(self, y, x, ms):
        _assert_flat_candidates_kept(y, x, ms)

    @settings(**_SETTINGS)
    @given(_int_panel(lo=-3, hi=3), st.data())
    def test_flat_stretches_offer_their_ends_and_kinks_over_integer_panels(self, panel, data):
        y, x = _floats(panel)
        ms, _ = _grid(len(y), data)
        _assert_flat_candidates_kept(y, x, ms)

    def test_a_d_tie_is_within_a_mean_term_not_the_whole_body(self):
        # the least root, -2.00000001, has a larger exact D than the estimate, by more than D_TIE times the body's
        # mean term but less than D_TIE times its whole size: a tolerance n - 2m times looser calls them tied and
        # takes the least root
        y = np.array([-5.99999999, -6.0, 6.0, 1.99999999, -1e-08, -6.0, -6.00000001, 1e-08, -4.0])
        x = np.array([3.0, 3.0, -3.0, -1.0, 0.0, 3.0, 3.0, 0.0, 2.0])
        n = y.size
        est, se, lo, hi, hulls, vals, kk, _ = _run(y, x, [0, 1], [[], []])
        Y, X = [Fraction(v) for v in y], [Fraction(v) for v in x]

        def d(m, t):
            e = sorted(Y[i] - Fraction(t) * X[i] for i in range(n))
            return sum(abs(e[i] + e[n - 1 - i]) for i in range(m, n - m)) / (n - 2 * m)

        for k, m in enumerate([0, 1]):
            least = vals[kk == k].min()
            assert least < est[k] and d(m, est[k]) < d(m, least)

    def test_tied_residuals_are_trimmed_in_index_order(self):
        # residuals tied at the root: the se's winsorized ends are those of argsort(kind="stable")
        y = np.array([6.0, 5.999999999998, 3.999999999999, 3.999999999998, 2.000000000002, 1.999999999998,
                      3.999999999999, 3.999999999998, 1000004.0, 4.000000000002])
        x = np.array([3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0])
        ms = [0, 1, 3]
        est, se, *_ = _run(y, x, ms, [[], [], []])
        for k, m in enumerate(ms):
            assert se[k] == pytest.approx(core.reference_std_error(y, x, m, est[k]), rel=1e-13, abs=0)

    def test_moments_past_overflow_keep_the_interval(self):
        # (Y, X) at 1e150 and 1e90: the winsorized moments' squares pass 1.8e308 unscaled
        y = np.array([0, 0, 0, 0, 0, 1, 0, 0, 1.0])
        x = np.array([0, 0, 0, 0, 0, 0, 1, -1, 2.0])
        a, b = 2.0 ** 500, 2.0 ** 300
        ms, crits = [0, 1], [[], [0.6745]]
        unit = _run(y, x, ms, crits)
        far = _run(a * y, b * x, ms, crits)
        assert np.isfinite(unit[4][1, 0]).all()
        np.testing.assert_array_equal(far[4][1, 0], (a / b) * unit[4][1, 0])

    @settings(**_SETTINGS)
    @given(_PANELS, st.data())
    def test_the_estimate_is_the_public_one(self, panel, data):
        y, x = _arrays(panel)
        # subnormal data: the unscaled rule loses its roots to underflow, the sweep scales them to unit size
        assume(np.all((y == 0) | (np.abs(y) >= 2.0 ** -1000)) and np.all((x == 0) | (np.abs(x) >= 2.0 ** -1000)))
        ms, _ = _grid(y.size, data)
        est, *_ = _run(y, x, ms, [[] for _ in ms])
        for k, m in enumerate(ms):
            try:
                want = core.estimate_iroas(y, x, m)
            except core.MlsynthDataError:
                assert np.isnan(est[k])
                continue
            if m == 0 and math.fsum(x) != 0.0:
                continue  # the public function's closed form; the sweep has no closed-form branch
            assert est[k] == pytest.approx(want, rel=1e-12, abs=0)  # sy / sx summed in another order


# --------------------------------------------------------------------------
# the running sums' bounds
# --------------------------------------------------------------------------

def _exact_winsorized(Y, X, order, m, t):
    """The winsorized residuals' centred sum of squares at t, and the body's sum, in the given order."""
    n = len(order)
    e = [Y[i] - t * X[i] for i in order]
    w = [e[m]] * m + e[m:n - m] + [e[n - m - 1]] * m
    mean = sum(w) / n
    return sum((v - mean) ** 2 for v in w), sum(e[m:n - m])


class TestBounds:
    def test_the_underflow_allowance_is_a_normal_number(self):
        # Every bound adds a multiple of ETA for the underflow of its products (Rump 2010, eq. 2.3), which the
        # least subnormal 2^-1074 covers; a larger allowance keeps each bound valid. Below the least normal the
        # screens' sums and products run on the processor's subnormal path, a fifth of a fit's time at 87 pairs.
        assert ks.ETA >= 2.0 ** -1074
        assert ks.ETA >= np.finfo(np.float64).tiny
        for k in (2, 4, 2 * 500 + 8):
            assert k * ks.ETA >= np.finfo(np.float64).tiny

    @settings(**_SETTINGS)
    @given(_PANELS, st.data())
    def test_the_winsorized_spread_is_enclosed_after_any_body_changes(self, panel, data):
        y, x = _arrays(panel)
        n = y.size
        m = data.draw(st.integers(0, (n - 2) // 2), label="m")
        order = np.array(data.draw(st.permutations(range(n)), label="order"), dtype=np.int64)
        dy, dx = y - y.mean(), x - x.mean()
        run = np.zeros((1, ks.RUN_WIDTH))
        a, b, c, d = ks._exact(y, x, order, m)
        run[0, :4] = a, b, c, d
        ks._central(dy, dx, order, m, run, 0)
        nup = 0
        # swaps across the body's ends, as the sweep makes them
        for _ in range(data.draw(st.integers(0, 6), label="swaps")):
            if m == 0:
                break
            r = data.draw(st.sampled_from([m - 1, n - m - 1]), label="rank")
            i, j = order[r], order[r + 1]
            if r == m - 1:  # j leaves the body for rank m - 1, i enters at rank m
                ks._upd(run, 0, dy, dx, i, j)
            else:  # i leaves the body for rank n - m, j enters at rank n - m - 1
                ks._upd(run, 0, dy, dx, j, i)
            order[r], order[r + 1] = j, i
            nup += 2
        # the magnitudes cover every term ever added, so at least the current body's
        body = order[m:n - m]
        for col, terms in ((9, np.abs(dy[body])), (10, np.abs(dx[body])), (11, dy[body] ** 2),
                           (12, np.abs(dx[body] * dy[body])), (13, dx[body] ** 2)):
            assert run[0, col] >= math.fsum(terms) * (1.0 - 4.0 * n * ks.U)
        t = data.draw(st.sampled_from([-3.5, -1.0, 0.0, 0.25, 2.0, 1e3]), label="t")
        g = ks._gamma(6 * n + 64 + nup)
        A, eA, D, eD = ks._wins(dy, dx, order, m, run, 0, t, g, n)
        S, _ = _exact_winsorized([Fraction(v) for v in y], [Fraction(v) for v in x], order, m, Fraction(t))
        # D, the winsorized sum of the centred residuals, is enclosed too
        idx = [order[m]] * m + list(order[m:n - m]) + [order[n - m - 1]] * m
        D_exact = sum(Fraction(dy[i]) - Fraction(t) * Fraction(dx[i]) for i in idx)
        if math.isfinite(D + eD):
            assert abs(Fraction(D) - D_exact) <= Fraction(eD)
        if math.isfinite(A + eA):
            assert Fraction(A + eA) >= S
        lower = (A - eA) - (abs(D) + eD) ** 2 / n * (1.0 + 4.0 * ks.U)
        if math.isfinite(lower):
            assert Fraction(lower) <= S

    @settings(**_SETTINGS)
    @given(_PANELS, st.data())
    def test_the_far_bounds_enclose_the_segment_in_exact_arithmetic(self, panel, data):
        # on a segment between two crossings the order is fixed: b_sq is at most the least B^2 on it and s_far
        # at least the most S_w, both in exact arithmetic on the data
        y, x = _arrays(panel)
        n = y.size
        m = data.draw(st.integers(0, (n - 2) // 2), label="m")
        Y, X = [Fraction(v) for v in y], [Fraction(v) for v in x]
        ts = sorted({(Y[j] - Y[i]) / (X[j] - X[i]) for i in range(n) for j in range(i + 1, n) if X[i] != X[j]})
        pts = [ts[0] - 4 if ts else Fraction(-4)] + ts + [ts[-1] + 4 if ts else Fraction(4)]
        s = data.draw(st.integers(0, len(pts) - 2), label="segment")
        a, b = pts[s], pts[s + 1]
        lo, hi = float(a + (b - a) / 3), float(a + 2 * (b - a) / 3)
        assume(a < Fraction(lo) < Fraction(hi) < b)
        mid = (Fraction(lo) + Fraction(hi)) / 2
        order = np.array(sorted(range(n), key=lambda i: (Y[i] - mid * X[i], i)), dtype=np.int64)
        dy, dx = y - y.mean(), x - x.mean()
        sy, sx, ay, ax = ks._exact(y, x, order, m)
        i0, i1 = order[m], order[n - m - 1]
        b_sq, s_far = ks._far_bounds(sy, sx, ay, ax, dy[i0], dx[i0], dy[i1], dx[i1], lo, hi, n, 0)
        assume(b_sq > 0)  # B may vanish on the segment: no bound is claimed
        for t in (Fraction(lo), Fraction(hi)):
            S, B = _exact_winsorized(Y, X, order, m, t)
            assert B * B >= Fraction(b_sq)
            if math.isfinite(s_far):
                assert S <= Fraction(s_far)

    def test_the_far_spread_covers_ends_whose_squares_underflow(self):
        # end residuals of 1e-170, whose squares are below the least subnormal, beside a trimmed sum of 1
        b_sq, s_far = ks._far_bounds(1.0, 0.0, 1.0, 0.0, 1e-170, 0.0, -1e-170, 0.0, 0.0, 1.0, 4, 0)
        assert b_sq > 0 and Fraction(s_far) >= 4 * Fraction(1e-170) ** 2

    @settings(**_SETTINGS)
    @given(st.floats(-8.0, 8.0), st.floats(-8.0, 8.0), st.floats(-4.0, 4.0), st.floats(0.0, 4.0),
           st.integers(-4, 4), st.integers(-4, 4), st.integers(3, 60))
    def test_the_far_spread_covers_each_end_residual_exactly(self, dx0, dx1, lo, width, k0, k1, n):
        # S_w <= n max w^2 over the two ends and the segment's ends: s_far bounds that in exact arithmetic,
        # also where dY - t dX cancels to a few units in the last place and its rounding is all of it
        hi = lo + width
        dy0 = float(np.nextafter(lo * dx0, np.inf * k0)) if k0 else lo * dx0
        dy1 = float(np.nextafter(hi * dx1, np.inf * k1)) if k1 else hi * dx1
        b_sq, s_far = ks._far_bounds(1.0, 0.0, 1.0, 0.0, dy0, dx0, dy1, dx1, lo, hi, n, 0)
        assert b_sq > 0
        most = max((Fraction(dy) - Fraction(t) * Fraction(dx)) ** 2
                   for t in (lo, hi) for dy, dx in ((dy0, dx0), (dy1, dx1)))
        assert Fraction(s_far) >= n * most

    def test_the_far_bounds_refuse_a_sign_change(self):
        # B = 1 - t changes sign on [0, 2]: no lower bound on B^2 away from zero
        assert ks._far_bounds(1.0, 1.0, 1.0, 1.0, 0.5, 0.5, -0.5, -0.5, 0.0, 2.0, 4, 0)[0] < 0

    @pytest.mark.parametrize("qb, qc, want", [
        (-1.0, 2.0, (-1.0, 5.0)),      # 2t + 2 >= 0: t >= -1
        (1.0, 2.0, (-5.0, 1.0)),       # -2t + 2 >= 0: t <= 1
        (0.0, 1.0, (-5.0, 5.0)),       # 1 >= 0 everywhere
        (0.0, -1.0, (math.inf, -math.inf)),  # -1 >= 0 nowhere
    ])
    def test_the_hull_of_a_linear_inequality(self, qb, qc, want):
        # qa = 0: H S_xx equals the body's squared spend, so the quadratic in t is linear
        assert ks._hull(0.0, qb, qc, -5.0, 5.0) == want

    @settings(**_SETTINGS)
    @given(st.integers(0, 10_000), st.floats(0.5, 8.0), st.integers(2, 40), st.integers(0, 15))
    def test_the_threshold_is_at_least_h_times_the_spread(self, seed, c, n, m):
        m = min(m, (n - 3) // 2) if n >= 3 else 0
        if n - 2 * m - 1 <= 0:
            return
        s = float(np.random.default_rng(seed).lognormal(0, 3))
        H = Fraction(c) ** 2 * (n - 2 * m) / (n - 2 * m - 1)
        assert Fraction(ks._threshold_up(c, n, m, s)) >= H * Fraction(s)
