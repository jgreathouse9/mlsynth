"""Tests for the compiled Wilcoxon signed-rank p-value (``mlsynth/utils/pangeo_helpers/signed_rank.py``).

The p-value is two-sided, drops zero differences (Wilcoxon's treatment) and ranks the rest by magnitude with
ties averaged. It chooses its null distribution by scipy's ``method="auto"`` rule (scipy 1.18,
``scipy.stats._wilcoxon._wilcoxon_nd``): more than 50 differences, the normal approximation with the tie
correction and no continuity correction; otherwise, with no ties and no zeros, the exact distribution; with ties
or zeros and at most 13 differences, every one of the 2^n sign flips; and otherwise the normal approximation.

Each regime is checked against an oracle written here from the definition, in exact rational arithmetic where
the regime is exact, and against scipy itself where the installed scipy follows that rule.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest
import scipy
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import stats

from mlsynth.utils.pangeo_helpers import signed_rank as sr
from mlsynth.utils.pangeo_helpers.trimmed_match import _wilcoxon

_SETTINGS = dict(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_SCIPY_AUTO = tuple(int(v) for v in scipy.__version__.split(".")[:2]) >= (1, 15)
needs_scipy_auto = pytest.mark.skipif(not _SCIPY_AUTO, reason="scipy's method='auto' rule differs before 1.15")


# --------------------------------------------------------------------------
# oracles
# --------------------------------------------------------------------------

def _ranks(d):
    """Average ranks of |d| over the nonzero entries, as Fractions, with each entry's sign."""
    nz = [Fraction(v) for v in d if v != 0]
    mags = sorted(abs(v) for v in nz)
    first = {}
    count = Counter(mags)
    for i, v in enumerate(mags):
        first.setdefault(v, i)
    return [(Fraction(2 * first[abs(v)] + count[abs(v)] + 1, 2), v > 0) for v in nz]


def _enumerated_p(d):
    """Two-sided p over every sign flip of every entry (zeros included), in exact arithmetic."""
    rk = _ranks(d)
    t = sum(r for r, pos in rk if pos)
    zeros = len(d) - len(rk)
    le = ge = 0
    for signs in itertools.product((False, True), repeat=len(rk)):
        s = sum(r for (r, _), pos in zip(rk, signs) if pos)
        le += s <= t
        ge += s >= t
    total = 2 ** len(rk)
    return min(1.0, float(2 * Fraction(min(le, ge) * 2 ** zeros, total * 2 ** zeros)))


def _normal_p(d):
    """The normal approximation with the tie correction and no continuity correction."""
    rk = _ranks(d)
    c = len(rk)
    t = float(sum(r for r, pos in rk if pos))
    tie = sum(k ** 3 - k for k in Counter(abs(Fraction(v)) for v in d if v != 0).values())
    se = math.sqrt((c * (c + 1) * (2 * c + 1) - tie / 2) / 24)
    return math.erfc(abs((t - c * (c + 1) / 4) / se) / math.sqrt(2))


def _exact_counts(n):
    """Number of sign vectors of 1..n whose positive ranks sum to k, by the recursion on the largest rank."""
    c = [1]
    for r in range(1, n + 1):
        nxt = c + [0] * r
        for k, v in enumerate(c):
            nxt[k + r] += v
        c = nxt
    return c


def _exact_p(d):
    n = len(d)
    t = int(sum(r for r, pos in _ranks(d) if pos))
    c = _exact_counts(n)
    return min(1.0, 2 * min(sum(c[:t + 1]), sum(c[t:])) / 2 ** n)


def _distinct(n, rng):
    """n differences with distinct nonzero magnitudes and random signs."""
    mags = rng.permutation(np.arange(1, n + 1)) + rng.uniform(0, 0.5, n)
    return mags * rng.choice([-1.0, 1.0], n)


# --------------------------------------------------------------------------
# smoke
# --------------------------------------------------------------------------

def test_smoke_a_float_in_the_unit_interval():
    p = sr.signed_rank_p(np.array([1.0, -2.0, 3.5, 4.0, -0.5]))
    assert isinstance(p, float) and 0.0 <= p <= 1.0


# --------------------------------------------------------------------------
# each regime against its oracle
# --------------------------------------------------------------------------

class TestRegimes:
    @pytest.mark.parametrize("n", [1, 2, 5, 13, 14, 20, 33, 50])
    def test_exact_without_ties_or_zeros(self, n):
        rng = np.random.default_rng(n)
        for _ in range(5):
            d = _distinct(n, rng)
            assert sr.signed_rank_p(d) == pytest.approx(_exact_p(d), rel=1e-13, abs=0)

    @pytest.mark.parametrize("n", [1, 3, 8, 13])
    def test_sign_flips_with_ties_or_zeros_up_to_13(self, n):
        rng = np.random.default_rng(100 + n)
        for _ in range(5):
            d = rng.integers(-3, 4, n).astype(float)
            if not np.any(d):
                d[0] = 1.0
            assert sr.signed_rank_p(d) == pytest.approx(_enumerated_p(d), rel=1e-13, abs=0)

    @pytest.mark.parametrize("n", [14, 20, 50, 51, 120])
    def test_normal_with_ties_or_zeros_past_13(self, n):
        rng = np.random.default_rng(200 + n)
        for _ in range(5):
            d = rng.integers(-4, 5, n).astype(float)
            assert sr.signed_rank_p(d) == pytest.approx(_normal_p(d), rel=1e-12, abs=0)

    @pytest.mark.parametrize("n", [51, 60, 200])
    def test_normal_past_50_without_ties(self, n):
        d = _distinct(n, np.random.default_rng(300 + n))
        assert sr.signed_rank_p(d) == pytest.approx(_normal_p(d), rel=1e-12, abs=0)

    def test_the_boundary_at_50_differences(self):
        rng = np.random.default_rng(5)
        d50, d51 = _distinct(50, rng), _distinct(51, rng)
        assert sr.signed_rank_p(d50) == pytest.approx(_exact_p(d50), rel=1e-13, abs=0)
        assert sr.signed_rank_p(d51) == pytest.approx(_normal_p(d51), rel=1e-12, abs=0)
        assert _exact_p(d50) != pytest.approx(_normal_p(d50), rel=1e-6)

    def test_the_boundary_at_13_differences(self):
        d13 = np.array([1, 1, 2, -3, 4, 5, -6, 7, 8, 9, -10, 11, 12], dtype=float)
        d14 = np.append(d13, 13.0)
        assert sr.signed_rank_p(d13) == pytest.approx(_enumerated_p(d13), rel=1e-13, abs=0)
        assert sr.signed_rank_p(d14) == pytest.approx(_normal_p(d14), rel=1e-12, abs=0)
        assert _enumerated_p(d13) != pytest.approx(_normal_p(d13), rel=1e-6)

    def test_a_zero_alone_moves_a_larger_sample_off_the_exact_law(self):
        d = np.array([0.0] + [float(v) for v in range(1, 16)])
        d[[2, 5, 9]] *= -1
        assert sr.signed_rank_p(d) == pytest.approx(_normal_p(d), rel=1e-12, abs=0)
        assert _normal_p(d) != pytest.approx(_exact_p(d[1:]), rel=1e-6)

    def test_a_zero_in_a_small_sample_leaves_the_flips_equal_to_the_exact_law(self):
        d = np.array([0.0, 1.0, -2.0, 3.0, 4.0, 5.0])
        assert sr.signed_rank_p(d) == pytest.approx(_exact_p(d[1:]), rel=1e-13, abs=0)

    def test_ties_are_averaged_not_ordered(self):
        d = np.array([2.0, -2.0, 2.0, 5.0, 7.0, -9.0, 11.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0])
        assert sr.signed_rank_p(d) == pytest.approx(_normal_p(d), rel=1e-12, abs=0)


# --------------------------------------------------------------------------
# against scipy
# --------------------------------------------------------------------------

@needs_scipy_auto
class TestScipy:
    @pytest.mark.parametrize("seed", range(12))
    def test_matches_scipy_auto(self, seed):
        rng = np.random.default_rng(seed)
        for n in (3, 9, 13, 14, 30, 50, 51, 90):
            for d in (_distinct(n, rng), rng.integers(-4, 5, n).astype(float), rng.normal(0, 1, n)):
                if not np.any(d):
                    continue
                assert sr.signed_rank_p(d) == pytest.approx(float(stats.wilcoxon(d).pvalue), rel=1e-12, abs=0)

    @settings(**_SETTINGS)
    @given(st.lists(st.integers(-6, 6), min_size=1, max_size=60).filter(any))
    def test_property_matches_scipy_on_integer_differences(self, d):
        d = np.asarray(d, dtype=float)
        assert sr.signed_rank_p(d) == pytest.approx(float(stats.wilcoxon(d).pvalue), rel=1e-12, abs=0)


# --------------------------------------------------------------------------
# invariants
# --------------------------------------------------------------------------

class TestInvariants:
    @settings(**_SETTINGS)
    @given(st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=1, max_size=70).filter(any))
    def test_property_sign_flip_and_scale(self, d):
        d = np.asarray(d)
        p = sr.signed_rank_p(d)
        assert 0.0 <= p <= 1.0
        assert sr.signed_rank_p(-d) == pytest.approx(p, rel=1e-12, abs=0)
        assert sr.signed_rank_p(4.0 * d) == p

    @settings(**_SETTINGS)
    @given(st.lists(st.integers(-6, 6), min_size=1, max_size=60).filter(any), st.randoms())
    def test_property_order_does_not_matter(self, d, r):
        d = list(d)
        p = sr.signed_rank_p(np.asarray(d, dtype=float))
        r.shuffle(d)
        assert sr.signed_rank_p(np.asarray(d, dtype=float)) == pytest.approx(p, rel=1e-12, abs=0)

    def test_all_positive_is_the_smallest_exact_p(self):
        n = 10
        assert sr.signed_rank_p(np.arange(1.0, n + 1)) == pytest.approx(2.0 / 2 ** n, rel=1e-15, abs=0)

    def test_a_symmetric_sample_has_p_one(self):
        assert sr.signed_rank_p(np.array([1.0, -1.0, 2.0, -2.0, 3.0, -3.0])) == 1.0


# --------------------------------------------------------------------------
# edge cases and the caller
# --------------------------------------------------------------------------

class TestEdges:
    def test_all_zero_has_no_p(self):
        assert math.isnan(sr.signed_rank_p(np.zeros(5)))
        assert _wilcoxon(np.zeros(5)) is None

    def test_empty_has_no_p(self):
        assert math.isnan(sr.signed_rank_p(np.zeros(0)))

    def test_one_difference(self):
        assert sr.signed_rank_p(np.array([3.0])) == 1.0

    def test_negative_zero_is_a_zero(self):
        d = np.array([-0.0, 1.0, 2.0, -3.0, 4.0])
        assert sr.signed_rank_p(d) == sr.signed_rank_p(np.array([0.0, 1.0, 2.0, -3.0, 4.0]))

    def test_the_caller_returns_the_compiled_p(self):
        d = np.array([1.0, -2.0, 3.5, 4.0, -0.5, 6.0])
        assert _wilcoxon(d) == sr.signed_rank_p(d)

    def test_counts_match_the_recursion(self):
        for n in (0, 1, 7, 25, 50):
            assert list(sr.exact_counts(n)) == _exact_counts(n)

    def test_counts_past_50_are_refused(self):
        with pytest.raises(ValueError, match="50"):
            sr.exact_counts(51)


def test_without_numba_the_p_value_and_the_fit_are_the_same():
    # numba is the optional ``fast`` extra: without it the module imports and runs as Python, with the same answers
    import subprocess
    import sys

    code = """
import sys
sys.modules["numba"] = None
import numpy as np
from mlsynth.utils.pangeo_helpers import signed_rank as sr
from mlsynth.utils.pangeo_helpers.trimmed_match import _wilcoxon, fit_trimmed_match
rng = np.random.default_rng(0)
d = rng.standard_t(3, 30)
x = rng.lognormal(0, 1, 30)
fit = fit_trimmed_match(2 * x + d, x, level=0.9, trim_rate=0.1)
print(repr(_wilcoxon(d)), repr(fit.estimate))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match

    rng = np.random.default_rng(0)
    d = rng.standard_t(3, 30)
    x = rng.lognormal(0, 1, 30)
    fit = fit_trimmed_match(2 * x + d, x, level=0.9, trim_rate=0.1)
    assert float(out[0]) == pytest.approx(_wilcoxon(d), rel=1e-12, abs=0)
    assert float(out[1]) == pytest.approx(fit.estimate, rel=1e-12, abs=0)
