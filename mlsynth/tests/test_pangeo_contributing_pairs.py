"""PANGEO reports, before the coins, how many pairs carry the estimate's variance.

With pair weights ``w_k`` (fixed before the coins) and each pair's contrast standard deviation ``sd_k`` on the
held-out window (``MDEPoint.pair_sd``), the count is ``(sum_k (w_k sd_k)^2)^2 / sum_k (w_k sd_k)^4``: ``K`` when every
pair contributes equally to the variance of the weighted estimate, near 1 when one pair carries it. The inverted
sign-flip interval is exact for a constant effect; when effects vary across pairs it can under-cover their weighted
average, and it does so mostly at small counts (benchmarks/studies/supergeo/inference_signflip_warning.py: share of
designs covering below 0.93 at a nominal 0.95, 0.40 under 1.5 contributing pairs, 0.11 at 3 to 4, 0.02 at 6 or more).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.exceptions import MlsynthDataError
from mlsynth.tests.test_pangeo_few_pairs_power import _design
from mlsynth.utils.pangeo_helpers import power as pw


def _count(w, sd):
    v = (np.asarray(w, float) * np.asarray(sd, float)) ** 2
    return float(v.sum() ** 2 / np.sum(v ** 2))


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_smoke_every_point_reports_a_count_between_one_and_k():
    sds = [1.0, 2.0, 0.5, 3.0, 1.5, 0.8, 2.2]
    power = pw.compute_pangeo_power(_design(sds), post_periods=[2, 4])
    for pt in power.program.points:
        assert math.isfinite(pt.contributing_pairs)
        assert 1.0 <= pt.contributing_pairs <= len(sds)


# --- unit -----------------------------------------------------------------------------------------------------------

def test_the_count_is_the_documented_formula_on_the_pairs_weights_and_noise():
    sds, sizes = [1.0, 2.0, 0.5, 3.0, 1.5, 0.8, 2.2], [1, 3, 2, 1, 4, 1, 2]
    power = pw.compute_pangeo_power(_design(sds, sizes=sizes), post_periods=[3])
    pt = power.program.points[0]
    w = np.array(sizes, float) * 2          # both halves' markets
    assert pt.contributing_pairs == pytest.approx(_count(w / w.sum(), pt.pair_sd), rel=1e-12)


def test_equal_weights_and_noise_count_every_pair():
    power = pw.compute_pangeo_power(_design([1.3] * 9), post_periods=[2])
    assert power.program.points[0].contributing_pairs == pytest.approx(9.0, rel=1e-12)


def test_one_dominant_pair_counts_near_one():
    power = pw.compute_pangeo_power(_design([100.0] + [0.1] * 7), post_periods=[2])
    assert power.program.points[0].contributing_pairs < 1.01


def test_the_count_uses_the_pairs_weights():
    sds = [1.0] * 8
    even = pw.compute_pangeo_power(_design(sds), post_periods=[2]).program.points[0].contributing_pairs
    big = pw.compute_pangeo_power(_design(sds, sizes=[20, 1, 1, 1, 1, 1, 1, 1]),
                                  post_periods=[2]).program.points[0].contributing_pairs
    assert even == pytest.approx(8.0) and big < 2.0


def test_each_arm_counts_its_own_pairs():
    sds = [1.0, 5.0, 1.0, 1.0, 1.0, 1.0]
    power = pw.compute_pangeo_power(_design(sds, arms=2), post_periods=[2])
    for arm, curve in power.arms.items():
        k = int(arm[-1])
        mine = sds[k::2]
        assert curve.points[0].contributing_pairs == pytest.approx(
            _count(np.full(len(mine), 1.0 / len(mine)), curve.points[0].pair_sd))
    assert power.arms["arm1"].points[0].contributing_pairs < power.arms["arm0"].points[0].contributing_pairs


def test_the_summary_carries_the_programs_count():
    power = pw.compute_pangeo_power(_design([1.0, 2.0, 0.5, 3.0, 1.5, 0.8, 2.2]), post_periods=[2, 5])
    table = power.summary()
    assert list(table["program_contributing_pairs"]) == [pt.contributing_pairs for pt in power.program.points]


# --- properties -----------------------------------------------------------------------------------------------------

_sds = st.lists(st.floats(0.01, 100.0), min_size=1, max_size=12)


@settings(max_examples=60, deadline=None)
@given(sd=_sds, w=st.lists(st.floats(0.01, 100.0), min_size=12, max_size=12))
def test_property_the_count_lies_between_one_and_the_number_of_pairs(sd, w):
    c = pw._contributing_pairs(np.asarray(w[:len(sd)]), np.asarray(sd))
    assert 1.0 - 1e-9 <= c <= len(sd) + 1e-9


@settings(max_examples=60, deadline=None)
@given(sd=_sds, scale=st.floats(1e-3, 1e3), wscale=st.floats(1e-3, 1e3), seed=st.integers(0, 1000))
def test_property_the_count_is_free_of_units_and_pair_order(sd, scale, wscale, seed):
    sd = np.asarray(sd)
    w = np.random.default_rng(seed).uniform(0.1, 5.0, sd.size)
    base = pw._contributing_pairs(w, sd)
    perm = np.random.default_rng(seed + 1).permutation(sd.size)
    assert pw._contributing_pairs(wscale * w, scale * sd) == pytest.approx(base, rel=1e-9)
    assert pw._contributing_pairs(w[perm], sd[perm]) == pytest.approx(base, rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(K=st.integers(1, 12), s=st.floats(0.01, 100.0))
def test_property_equal_contributions_count_every_pair(K, s):
    assert pw._contributing_pairs(np.full(K, 1.0 / K), np.full(K, s)) == pytest.approx(K, rel=1e-9)


# --- edge -----------------------------------------------------------------------------------------------------------

def test_a_single_pair_counts_one():
    power = pw.compute_pangeo_power(_design([2.0]), post_periods=[2])
    assert power.program.points[0].contributing_pairs == pytest.approx(1.0)


def test_a_level_without_noise_has_no_count():
    power = pw.compute_pangeo_power(_design([0.0] * 6), post_periods=[2])
    assert math.isnan(power.program.points[0].contributing_pairs)


def test_a_pair_without_noise_does_not_count():
    assert pw._contributing_pairs(np.full(4, 0.25), np.array([1.0, 1.0, 1.0, 0.0])) == pytest.approx(3.0)


def test_extreme_scales_do_not_overflow():
    w = np.full(3, 1.0 / 3)
    assert pw._contributing_pairs(w, np.array([1e200, 1e200, 1e200])) == pytest.approx(3.0)
    assert pw._contributing_pairs(w, np.array([1e-200, 1e-200, 1e-200])) == pytest.approx(3.0)


# --- failure --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("w, sd", [
    (np.ones(3), np.ones(2)),
    (np.ones(2), np.array([1.0, -1.0])),
    (np.ones(2), np.array([1.0, np.nan])),
    (np.array([1.0, -1.0]), np.ones(2)),
])
def test_malformed_weights_or_noise_are_refused(w, sd):
    with pytest.raises(MlsynthDataError, match="contributing pairs"):
        pw._contributing_pairs(w, sd)


def test_smoke_a_fitted_design_reports_the_count_at_every_level():
    from mlsynth.tests.test_pangeo_power_weights import _fit
    res, _ = _fit(units_per_arm=26)
    for curve in (res.power.program, *res.power.arms.values()):
        for pt in curve.points:
            assert 1.0 <= pt.contributing_pairs <= curve.n_pairs
    assert "program_contributing_pairs" in res.power.summary().columns
