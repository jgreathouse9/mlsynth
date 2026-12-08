"""Tests for the batched Trimmed Match fit with one spend difference.

``fit_trimmed_match_batch(Y, x)`` fits Trimmed Match (Chen and Au 2022) to
every row of ``Y`` with every pair's spend difference equal to ``x``. The
contract is with the per-row fit: each row's estimate, interval, critical
value, trim and standard error equal ``fit_trimmed_match(Y[r], np.full(n, x))``'s
exactly, under both rules and for a chosen or a fixed trim rate, and an input
that makes the per-row fits raise makes the batch raise the same error, the
first row's that the rows would raise one at a time.
"""

from __future__ import annotations

import math
import re
from unittest import mock

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import trimmed_match as core
from mlsynth.utils.pangeo_helpers.structures import TrimmedMatchBatch
from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match, fit_trimmed_match_batch

_FLOAT_FIELDS = ("estimate", "ci_lower", "ci_upper", "critical_value", "trim_rate")


def _rowwise(Y, x, **kw):
    """The per-row fits, or the first error a loop over the rows raises."""
    Y = np.asarray(Y, dtype=float)
    fits = []
    try:
        for row in Y:
            fits.append(fit_trimmed_match(row, np.full(Y.shape[1], x), **kw))
    except (MlsynthDataError, MlsynthConfigError) as exc:
        return None, exc
    return fits, None


def _assert_rows_equal(batch, fits):
    """Every row's numbers are the per-row fit's, exactly (0.0 and -0.0 count as equal)."""
    assert isinstance(batch, TrimmedMatchBatch)
    assert batch.estimate.shape == (len(fits),)
    for name in _FLOAT_FIELDS:
        got = getattr(batch, name)
        want = np.asarray([getattr(f, name) for f in fits], dtype=float)
        assert got.dtype == np.float64
        assert np.array_equal(got, want, equal_nan=True), (name, got, want)
    want_m = np.asarray([f.trimmed_per_side for f in fits], dtype=np.int64)
    assert batch.trimmed_per_side.dtype == np.int64
    assert np.array_equal(batch.trimmed_per_side, want_m)
    if batch.rule == "paper":
        assert batch.std_error is None
        assert all(f.std_error is None for f in fits)
    else:
        want_se = np.asarray([f.std_error for f in fits], dtype=float)
        assert np.array_equal(batch.std_error, want_se, equal_nan=True), (batch.std_error, want_se)


def _check(Y, x, **kw):
    """The batch against the per-row fits: the same numbers, or the same error."""
    fits, exc = _rowwise(Y, x, **kw)
    if exc is not None:
        with pytest.raises(type(exc), match=re.escape(str(exc))):
            fit_trimmed_match_batch(Y, x, **kw)
        return None
    batch = fit_trimmed_match_batch(Y, x, **kw)
    _assert_rows_equal(batch, fits)
    return batch


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def _heavy(R=12, n=30, seed=3):
    """Student t with two degrees of freedom: outlying pairs in most rows."""
    return np.random.default_rng(seed).standard_t(2, (R, n))


def _ties(R=12, n=12, seed=5):
    """Small integers: many tied responses."""
    return np.random.default_rng(seed).integers(-4, 5, (R, n)).astype(float)


def _outlying(R=12, n=15, seed=9):
    """One pair per row 1e12 times the others, the case trimming exists for."""
    rng = np.random.default_rng(seed)
    Y = rng.normal(2.0, 0.1, (R, n))
    Y[np.arange(R), rng.integers(0, n, R)] *= 1e12
    return Y


_DATA = {"heavy": _heavy, "ties": _ties, "outlying": _outlying}

_KW = {
    "paper-chosen": dict(),
    "paper-fixed": dict(trim_rate=0.1),
    "paper-untrimmed": dict(trim_rate=0.0),
    "paper-only-untrimmed": dict(max_trim_rate=0.0),
    "paper-level": dict(level=0.8, max_trim_rate=0.4),
    "reference-chosen": dict(rule="reference"),
    "reference-fixed": dict(rule="reference", trim_rate=0.1),
    "reference-untrimmed": dict(rule="reference", trim_rate=0.0),
    "reference-capped": dict(rule="reference", max_trim_rate=0.45),
}

_SPENDS = [1.0, -2.5, 0.37, 1e-3, 1e6]


class _OneElement:
    """A one-element array whose float() is its element, as numpy's arrays were before 2.5."""

    ndim = 1
    shape = (1,)

    def __float__(self) -> float:
        return 2.0


# --------------------------------------------------------------------------
# smoke
# --------------------------------------------------------------------------

class TestSmoke:
    def test_one_finite_fit_per_row(self):
        """Smoke: one finite estimate per draw, inside its interval, with the fit's settings recorded."""
        Y = _heavy(R=5, n=20)
        batch = fit_trimmed_match_batch(Y, 2.0)
        assert isinstance(batch, TrimmedMatchBatch)
        for name in _FLOAT_FIELDS:
            assert getattr(batch, name).shape == (5,)
        assert batch.trimmed_per_side.shape == (5,)
        assert np.all(np.isfinite(batch.estimate))
        assert np.all(batch.ci_lower <= batch.estimate)
        assert np.all(batch.estimate <= batch.ci_upper)
        assert (batch.level, batch.rule, batch.max_trim_rate) == (0.9, "paper", 0.25)
        assert batch.data_driven is True
        assert batch.n_pairs == 20
        assert batch.spend_difference == 2.0
        assert batch.std_error is None

    def test_arrays_are_read_only(self):
        """Unit: the result is frozen, its arrays included."""
        batch = fit_trimmed_match_batch(_heavy(R=3, n=10), 1.0, rule="reference")
        for name in _FLOAT_FIELDS + ("trimmed_per_side", "std_error"):
            with pytest.raises(ValueError):
                getattr(batch, name)[0] = 0
        with pytest.raises(Exception):
            batch.estimate = np.zeros(3)


# --------------------------------------------------------------------------
# the contract: each row is the per-row fit
# --------------------------------------------------------------------------

class TestEqualsThePerRowFit:
    @pytest.mark.parametrize("x", _SPENDS)
    @pytest.mark.parametrize("kw", list(_KW.values()), ids=list(_KW))
    @pytest.mark.parametrize("data", list(_DATA), ids=list(_DATA))
    def test_each_row_is_the_per_row_fit(self, data, kw, x):
        """Unit: estimate, interval, critical value, trim and standard error equal the per-row fit's."""
        assert _check(_DATA[data](), x, **kw) is not None

    def test_the_data_choose_different_trims(self):
        """Unit: the fixtures exercise the selection: the rows choose more than one trim."""
        for data in ("heavy", "ties"):
            for kw in (dict(), dict(rule="reference")):
                batch = fit_trimmed_match_batch(_DATA[data](), 1.0, **kw)
                assert len(set(batch.trimmed_per_side.tolist())) >= 2, (data, kw)

    def test_with_nothing_to_trim_the_sums_are_exact(self):
        """Unit: with m = 0 the only trim, the estimate is fsum(Y) / fsum(x), eq. (3.3).

        Sorted and summed in floating point, 1e16, 1 and -1e16 total 0; the
        closed form's exact sum is 1, which the per-row fit reports.
        """
        Y = np.array([[1e16, 1.0, -1e16], [3.0, 1.0, 2.0]])
        batch = _check(Y, 1.0)
        assert batch.estimate[0] == 1.0 / 3.0
        assert batch.trimmed_per_side.tolist() == [0, 0]
        Y5 = np.array([[1e16, 1.0, -1e16, 0.0, 0.0]])
        for kw in (dict(max_trim_rate=0.0), dict(trim_rate=0.0), dict(rule="reference", trim_rate=0.0)):
            assert _check(Y5, 1.0, **kw).estimate[0] == 0.2

    @pytest.mark.parametrize("scale", [2.0 ** 520, 2.0 ** -560], ids=["past-overflow", "below-normal"])
    @pytest.mark.parametrize("kw", list(_KW.values()), ids=list(_KW))
    def test_rows_far_from_unit_size(self, kw, scale):
        """Edge: responses whose squares overflow or underflow; each row is scaled as the per-row fit scales it."""
        batch = _check(_heavy() * scale, 1.0, **kw)
        assert np.isfinite(batch.ci_lower).any() and np.isfinite(batch.ci_upper).any()

    def test_ties_in_the_selection_width_go_to_the_least_trim(self):
        """Unit: trimming one or two pairs a side leaves the same constant body; the first is chosen."""
        Y = np.array([[-100.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 100.0]])
        batch = _check(Y, 1.0)
        assert batch.trimmed_per_side.tolist() == [1]
        assert batch.trim_rate.tolist() == [1 / 8]
        assert batch.estimate.tolist() == [5.0]
        assert batch.ci_lower.tolist() == batch.ci_upper.tolist() == [5.0]

    @pytest.mark.parametrize("kw", list(_KW.values()), ids=list(_KW))
    def test_constant_rows(self, kw):
        """Edge: every response equal, in integers and in a value binary cannot hold."""
        for value in (5.0, 0.1, -3.7):
            Y = np.full((3, 9), value)
            Y[1] *= 2.0
            _check(Y, 1.0, **kw)
            _check(Y, 0.3, **kw)

    def test_the_selection_uses_the_fifty_percent_interval(self):
        """Unit: rows whose 50% and 90% intervals are narrowest at different trims choose by the 50% one."""
        rng = np.random.default_rng(1)
        Y = rng.standard_t(1.5, (200, 25))
        batch = _check(Y, 1.0)
        widths90 = {}
        for r in range(Y.shape[0]):
            fit = fit_trimmed_match(Y[r], np.ones(25))
            widths90[r] = min(fit.candidates, key=lambda c: c.ci_upper - c.ci_lower).trimmed_per_side
        assert any(widths90[r] != batch.trimmed_per_side[r] for r in widths90)


# --------------------------------------------------------------------------
# properties over the domain
# --------------------------------------------------------------------------

_SETTINGS = dict(max_examples=150, deadline=None,
                 suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])

_VALUE = st.one_of(st.just(0.0), st.floats(1e-3, 1e3), st.floats(-1e3, -1e-3))


@st.composite
def _batches(draw, min_rows=1, max_rows=5, min_n=1, max_n=10):
    """Y, x and the fit's arguments, valid and invalid alike."""
    R = draw(st.integers(min_rows, max_rows), label="R")
    n = draw(st.integers(min_n, max_n), label="n")
    kind = draw(st.sampled_from(["int", "float", "outlying"]), label="kind")
    if kind == "int":
        cells = st.integers(-20, 20).map(float)
    else:
        cells = _VALUE
    Y = np.array(draw(st.lists(st.lists(cells, min_size=n, max_size=n),
                               min_size=R, max_size=R)), dtype=float).reshape(R, n)
    if kind == "outlying" and R and n:
        i = draw(st.integers(0, n - 1), label="outlier")
        Y[:, i] *= 1e12
        Y *= draw(st.sampled_from([1e-12, 1.0, 1e12]), label="scale")
    poison = draw(st.sampled_from([None] * 7 + [np.nan, np.inf, -np.inf]), label="poison")
    if poison is not None and R and n:
        Y[draw(st.integers(0, R - 1), label="row"), draw(st.integers(0, n - 1), label="col")] = poison
    x = draw(st.one_of(st.sampled_from([1.0, -1.0, 2.5, -0.37, 1e-3, 1e6, 0.0, 1e-11]),
                       st.floats(1e-3, 1e3), st.floats(-1e3, -1e-3)), label="x")
    rule = draw(st.sampled_from(["paper", "reference"]), label="rule")
    max_trim_rate = draw(st.sampled_from([0.0, 0.1, 0.25, 0.3, 0.45, 0.5]), label="max_trim_rate")
    trim_rate = draw(st.one_of(st.none(), st.sampled_from([0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.5])),
                     label="trim_rate")
    level = draw(st.sampled_from([0.5, 0.8, 0.9, 0.95, 0.999]), label="level")
    return Y, x, dict(rule=rule, max_trim_rate=max_trim_rate, trim_rate=trim_rate, level=level)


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


class TestProperties:
    @settings(**_SETTINGS)
    @given(_batches(min_rows=0), _NOT_A_RULE,
           st.sampled_from(["as drawn", "one-dimensional", "ragged", "spend vector"]))
    def test_an_unknown_rule_is_refused_whatever_the_data(self, case, rule, mangle):
        """Property: on every input, malformed ones included, an unknown rule raises MlsynthConfigError naming it."""
        Y, x, kw = case
        if mangle == "one-dimensional":
            Y = Y.ravel()
        elif mangle == "ragged":
            Y = [list(row) for row in Y] + [[1.0]]
        elif mangle == "spend vector":
            x = [x, x]
        kw["rule"] = rule
        with pytest.raises(MlsynthConfigError) as info:
            fit_trimmed_match_batch(Y, x, **kw)
        assert repr(rule) in str(info.value)

    @settings(**_SETTINGS)
    @given(_batches())
    def test_every_row_is_the_per_row_fit_over_the_domain(self, case):
        """Property: on every input the batch gives the per-row fits' numbers or raises their error."""
        Y, x, kw = case
        _check(Y, x, **kw)

    @settings(**_SETTINGS)
    @given(_batches(min_n=2), st.randoms(use_true_random=False))
    def test_a_row_does_not_depend_on_the_rows_beside_it(self, case, rnd):
        """Property: a row's result is the same alone, in the batch, and in the batch reordered."""
        Y, x, kw = case
        try:
            whole = fit_trimmed_match_batch(Y, x, **kw)
        except (MlsynthDataError, MlsynthConfigError):
            return
        perm = list(range(Y.shape[0]))
        rnd.shuffle(perm)
        shuffled = fit_trimmed_match_batch(Y[perm], x, **kw)
        for name in _FLOAT_FIELDS + ("trimmed_per_side",) + (("std_error",) if kw["rule"] == "reference" else ()):
            got = getattr(whole, name)
            assert np.array_equal(getattr(shuffled, name), got[perm], equal_nan=True), name
            for r in range(Y.shape[0]):
                alone = getattr(fit_trimmed_match_batch(Y[r:r + 1], x, **kw), name)
                assert np.array_equal(alone, got[r:r + 1], equal_nan=True), (name, r)

    @settings(**_SETTINGS)
    @given(_batches(min_n=2), st.sampled_from([0.0, 1e-16, 1e-15, 1e-14]))
    def test_rows_that_fail_verification_fail_as_the_per_row_fit_does(self, case, tol):
        """Property: with roots held to a tolerance at or near their rounding, the rows still agree.

        Below the default tolerance some trims' roots fail the direct check, so
        a chosen trim skips them, a fixed one raises, and a row with none left
        raises; the batch makes the same choices and raises the same error. A
        tolerance of 0 accepts only an exactly zero trimmed sum; the others sit
        at the sum's rounding, where the size the check is scaled by decides.
        """
        Y, x, kw = case
        with mock.patch.object(core, "_VERIFY_TOL", tol):
            _check(Y, x, **kw)


# --------------------------------------------------------------------------
# edges
# --------------------------------------------------------------------------

class TestEdges:
    @pytest.mark.parametrize("kw", list(_KW.values()), ids=list(_KW))
    def test_no_rows(self, kw):
        """Edge: a batch of no draws returns empty arrays and still records the fit's settings."""
        batch = fit_trimmed_match_batch(np.empty((0, 10)), 1.0, **kw)
        for name in _FLOAT_FIELDS:
            assert getattr(batch, name).shape == (0,)
            assert getattr(batch, name).dtype == np.float64
        assert batch.trimmed_per_side.shape == (0,)
        assert batch.trimmed_per_side.dtype == np.int64
        assert batch.n_pairs == 10
        if kw.get("rule") == "reference":
            assert batch.std_error.shape == (0,)
        else:
            assert batch.std_error is None

    def test_one_row(self):
        """Edge: a single draw is the per-row fit."""
        _check(_heavy(R=1), 1.0)

    @pytest.mark.parametrize("kw", list(_KW.values()), ids=list(_KW))
    def test_two_pairs(self, kw):
        """Edge: two pairs leave nothing to trim: the closed form, or a fixed trim refused."""
        Y = np.array([[1.0, 3.0], [-2.0, 7.5], [4.0, 4.0]])
        batch = _check(Y, 1.0, **kw)
        if kw.get("trim_rate"):
            # refused by the rows' fits and the batch alike, which _check asserts
            assert batch is None
            return
        assert batch.trimmed_per_side.tolist() == [0, 0, 0]
        assert batch.estimate.tolist() == [2.0, 2.75, 4.0]

    def test_an_outlying_pair_is_trimmed(self):
        """Edge: one pair 1e6 times the rest is trimmed and the estimate is the others' iROAS."""
        rng = np.random.default_rng(2)
        Y = 2.0 * 1.5 + rng.normal(0.0, 0.05, (4, 16))
        Y[:, 3] = 1e6
        batch = _check(Y, 1.5)
        assert np.all(batch.trimmed_per_side >= 1)
        assert np.allclose(batch.estimate, 2.0, atol=0.05)

    def test_negative_spend(self):
        """Edge: a negative spend difference (a go-dark test) negates the estimate."""
        Y = _heavy(R=6, n=14)
        up = _check(Y, 2.0)
        down = _check(Y, -2.0)
        assert np.allclose(down.estimate, -up.estimate, rtol=1e-12, atol=0.0)
        assert np.array_equal(down.trimmed_per_side, up.trimmed_per_side)

    def test_accepts_lists_and_numpy_scalars(self):
        """Edge: nested lists and a numpy scalar spend difference are read as arrays."""
        Y = _ties(R=3, n=6)
        a = fit_trimmed_match_batch(Y.tolist(), np.float64(2.0))
        b = fit_trimmed_match_batch(Y, 2.0)
        assert np.array_equal(a.estimate, b.estimate)
        assert a.spend_difference == 2.0 and type(a.spend_difference) is float


# --------------------------------------------------------------------------
# failures
# --------------------------------------------------------------------------

class TestFailures:
    @pytest.mark.parametrize("rule", ["Reference", "google", "", None, np.array("paper")],
                             ids=["capitalised", "other", "empty", "none", "zero-d-array"])
    def test_unknown_rule(self, rule):
        """Failure: a rule other than 'paper' or 'reference' is refused and named, with draws, none, or malformed ones."""
        for Y in (_ties(R=2, n=5), np.empty((0, 5)), np.arange(5.0)):
            with pytest.raises(MlsynthConfigError, match=re.escape(repr(rule))) as info:
                fit_trimmed_match_batch(Y, 1.0, rule=rule)
            assert "'paper' or 'reference'" in str(info.value)

    @pytest.mark.parametrize("Y", [np.arange(5.0), np.zeros((2, 3, 4)), 3.0],
                             ids=["one-dimensional", "three-dimensional", "scalar"])
    def test_responses_must_be_a_matrix(self, Y):
        """Failure: the responses are one row per draw; anything else is refused."""
        with pytest.raises(MlsynthDataError, match="two-dimensional"):
            fit_trimmed_match_batch(Y, 1.0)

    def test_ragged_or_non_numeric_responses(self):
        """Failure: rows of different lengths, or text, are refused as data, not as a numpy error."""
        with pytest.raises(MlsynthDataError, match="numeric"):
            fit_trimmed_match_batch([[1.0, 2.0], [1.0]], 1.0)
        with pytest.raises(MlsynthDataError, match="numeric"):
            fit_trimmed_match_batch([["a", "b"]], 1.0)

    @pytest.mark.parametrize("x", [np.ones(3), [1.0, 2.0], np.array([2.0]), _OneElement(), "a", None],
                             ids=["array", "list", "one-element", "one-element-float", "text", "none"])
    def test_one_spend_difference(self, x):
        """Failure: the spend difference is one number shared by every pair."""
        with pytest.raises(MlsynthDataError, match="one spend difference"):
            fit_trimmed_match_batch(_ties(R=2, n=3), x)

    def test_non_finite(self):
        """Failure: a non-finite response in any row, or a non-finite spend, is refused."""
        Y = _ties(R=4, n=6)
        Y[2, 3] = np.nan
        with pytest.raises(MlsynthDataError, match="finite"):
            fit_trimmed_match_batch(Y, 1.0)
        with pytest.raises(MlsynthDataError, match="finite"):
            fit_trimmed_match_batch(_ties(R=2, n=6), math.inf)

    def test_one_pair(self):
        """Failure: one pair per draw is too few, with or without draws."""
        for Y in (np.ones((3, 1)), np.empty((0, 1))):
            with pytest.raises(MlsynthDataError, match="two pairs"):
                fit_trimmed_match_batch(Y, 1.0)

    def test_zero_spend(self):
        """Failure: no spend difference identifies no iROAS; under the reference rule, nor does 1e-11."""
        with pytest.raises(MlsynthDataError, match="spend"):
            fit_trimmed_match_batch(_ties(R=2, n=5), 0.0)
        with pytest.raises(MlsynthDataError, match="spend"):
            fit_trimmed_match_batch(_ties(R=2, n=5), 1e-11, rule="reference")
        fit_trimmed_match_batch(_ties(R=2, n=5), 1e-11)

    def test_trim_rate_above_max(self):
        """Failure: a fixed trim rate above max_trim_rate is a configuration error, rows or not."""
        for Y in (_ties(R=2, n=10), np.empty((0, 10))):
            with pytest.raises(MlsynthConfigError, match="max_trim_rate"):
                fit_trimmed_match_batch(Y, 1.0, trim_rate=0.3, max_trim_rate=0.25)

    def test_reference_trim_rate_above_its_cap(self):
        """Failure: the reference caps the trim rate at 0.30 whatever max_trim_rate says."""
        with pytest.raises(MlsynthConfigError, match="cap"):
            fit_trimmed_match_batch(_ties(R=2, n=10), 1.0, trim_rate=0.35, max_trim_rate=0.45,
                                    rule="reference")

    def test_too_much_trimming(self):
        """Failure: a fixed trim that leaves fewer than two pairs is refused."""
        with pytest.raises(MlsynthDataError, match="two pairs"):
            fit_trimmed_match_batch(_ties(R=2, n=4), 1.0, trim_rate=0.5, max_trim_rate=0.5)

    @pytest.mark.parametrize("kw", [
        dict(trim_rate=0.1), dict(), dict(rule="reference", trim_rate=0.1), dict(rule="reference"),
    ], ids=["paper-fixed", "paper-chosen", "reference-fixed", "reference-chosen"])
    def test_no_root_is_reported(self, kw):
        """Failure: a root that fails the direct check is not reported; the batch raises the row's error."""
        Y = _heavy(R=3, n=12)
        with mock.patch.object(core, "_VERIFY_TOL", -1.0):
            fits, exc = _rowwise(Y, 1.0, **kw)
            assert fits is None and "no root" in str(exc)
            with pytest.raises(MlsynthDataError, match=re.escape(str(exc))):
                fit_trimmed_match_batch(Y, 1.0, **kw)

    def test_an_earlier_row_fails_before_a_later_non_finite_row(self):
        """Failure: the rows fail in order; a row without a root before a NaN row raises its own error.

        One at a time, row 0's missing root is raised before row 2's NaN is
        read; the batch raises the same. Found by a 3,000-example run of the
        verification property, on rows [0, ..., 0], [0, ..., 0, 1, 1] and a NaN row.
        """
        Y = _heavy(R=3, n=12)
        Y[2, 0] = np.nan
        with pytest.raises(MlsynthDataError, match="finite"):
            fit_trimmed_match_batch(Y, 1.0)
        with mock.patch.object(core, "_VERIFY_TOL", -1.0):
            fits, exc = _rowwise(Y, 1.0)
            assert "no root" in str(exc)
            with pytest.raises(MlsynthDataError, match=re.escape(str(exc))):
                fit_trimmed_match_batch(Y, 1.0)
        Y = np.zeros((4, 13))
        Y[2, -2:] = 1.0
        Y[3, 0] = np.nan
        with mock.patch.object(core, "_VERIFY_TOL", 0.0):
            _check(Y, 1.0, max_trim_rate=0.1, level=0.5)

    def test_an_outlying_trimmed_pair_does_not_loosen_the_root_check(self):
        """Failure: the root check is relative to the untrimmed pairs, as the per-row fit's is.

        The three untrimmed residuals sum to -5.6e-17, 4.0e-17 of their own
        size: a check scaled by every pair, the two 1e12 pairs included, would
        pass it at 2.8e-29 of that size.
        """
        Y = np.array([[-1e12, 0.1, 0.2, 0.4, 1e12]])
        with mock.patch.object(core, "_VERIFY_TOL", 1e-17):
            fits, exc = _rowwise(Y, 1.0, trim_rate=0.2)
            assert fits is None and "no root with 1 pairs trimmed" in str(exc)
            with pytest.raises(MlsynthDataError, match=re.escape(str(exc))):
                fit_trimmed_match_batch(Y, 1.0, trim_rate=0.2)
        with mock.patch.object(core, "_VERIFY_TOL", 1e-16):
            _check(Y, 1.0, trim_rate=0.2)

    def test_the_closed_form_needs_no_check(self):
        """Unit: with m = 0 the only trim the estimate is the closed form, which is not re-checked."""
        Y = _heavy(R=3, n=12)
        with mock.patch.object(core, "_VERIFY_TOL", -1.0):
            _check(Y, 1.0, max_trim_rate=0.0)
