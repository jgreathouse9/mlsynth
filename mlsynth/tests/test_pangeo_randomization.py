"""TDD for design-based (randomization) inference on the PANGEO realized ATT.

PANGEO's realized-effect path (``results.effects``) reports an Augmented-DiD
ATT with a model-based prediction-variance SE. That is the *analysis*-model
inference. Because treatment is randomized *within* each supergeo pair, the
design also supports assumption-light **design-based** inference, which this
adds alongside the ADID numbers:

* a two-sided **permutation (randomization) p-value** -- recompute the
  (weighted) mean of the antisymmetric within-pair DiD contrasts under every
  within-pair sign flip (exact for small pair counts, Monte-Carlo with a fixed
  seed otherwise), and compare to the observed statistic; and
* the **matched-pair (pair-clustered) SE** ``sqrt(sum wn_k^2 (d_k - att)^2) *
  K/(K-1)`` with a ``t_{K-1}`` interval -- the analytic companion that respects
  the pairing and reduces to ``sd(d_k)/sqrt(K)`` under equal weights.

These test the pure inference on hand-built pair records (so the permutation
distribution is known exactly) and the end-to-end plumbing through PANGEO.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.utils.pangeo_helpers import effects
from mlsynth.utils.pangeo_helpers.effects import _randomization_inference
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel


def _rec(dt_treat, dt_ctrl, w=1.0):
    """A pair whose DiD contrast is ``dt_treat - dt_ctrl`` by construction:
    pre means are 0 on both sides, post means are the given changes."""
    return {
        "YT_pre": np.zeros(4), "YC_pre": np.zeros(4),
        "YT_post": np.full(3, float(dt_treat)),
        "YC_post": np.full(3, float(dt_ctrl)),
        "weight": float(w),
    }


class TestRandomizationPure:
    def test_uniform_positive_effect_exact_pvalue(self):
        # 4 pairs, each DiD contrast = +10, equal weights. Statistic
        # 2.5*sum(s_k); |stat| >= observed (10) only for all-+ / all-- => 2/16.
        recs = [_rec(10, 0) for _ in range(4)]
        r = _randomization_inference("program", recs, 0.05,
                                     rng=np.random.default_rng(0))
        assert r.att == pytest.approx(10.0)
        assert r.exact is True
        assert r.n_pairs == 4
        assert r.p_permutation == pytest.approx(2.0 / 16.0)

    def test_cancelling_effects_give_pvalue_one(self):
        recs = [_rec(10, 0), _rec(0, 10), _rec(10, 0), _rec(0, 10)]
        r = _randomization_inference("program", recs, 0.05,
                                     rng=np.random.default_rng(0))
        assert r.att == pytest.approx(0.0)
        assert r.p_permutation == pytest.approx(1.0)

    def test_matched_pair_se_matches_sd_over_sqrt_k_equal_weights(self):
        d = [8.0, 10.0, 12.0, 10.0]
        recs = [_rec(x, 0) for x in d]
        r = _randomization_inference("program", recs, 0.05,
                                     rng=np.random.default_rng(0))
        expected = np.std(d, ddof=1) / np.sqrt(len(d))
        assert r.se_pair == pytest.approx(expected)
        assert r.df == len(d) - 1

    def test_large_k_switches_to_monte_carlo_and_is_deterministic(self):
        recs = [_rec(5, 0) for _ in range(16)]  # 2^16 -> Monte-Carlo path
        r1 = _randomization_inference("p", recs, 0.05, rng=np.random.default_rng(0))
        r2 = _randomization_inference("p", recs, 0.05, rng=np.random.default_rng(0))
        assert r1.exact is False
        assert r1.n_perm == r2.n_perm
        assert r1.p_permutation == r2.p_permutation  # fixed seed -> identical


def _weighted(d, w):
    return [_rec(x, 0, v) for x, v in zip(d, w)]


class TestDrawnPatternsHoldTheObservedAssignment:
    """Past ``effects.EXACT_SIGN_PATTERNS`` pairs the test draws its sign patterns. A Monte Carlo randomization test
    keeps its level when the observed assignment is one of the patterns and the others are drawn uniformly
    (Ritzwoller, Romano and Shaikh, arXiv 2406.09521v2, Remark 2.1), so the pair-level test's first pattern is the
    observed assignment, as it is for the program-level test, and its p-value is at least ``1 / n_perm``."""

    def test_an_estimate_no_drawn_pattern_reaches_has_one_count(self):
        # 40 pairs, every contrast +1: a drawn pattern reaches the observed mean only as all +1 or all -1, which has
        # probability 2^-39 a draw. The observed assignment is the one pattern counted.
        r = _randomization_inference("program", [_rec(1, 0) for _ in range(40)], 0.05, rng=np.random.default_rng(0))
        assert not r.exact and r.n_perm == effects.DRAWN_SIGN_PATTERNS == 20000
        assert r.p_permutation == 1.0 / r.n_perm
        assert not (r.ci_lower_inverted <= 0.0 <= r.ci_upper_inverted)

    def test_the_p_value_and_the_interval_are_those_of_the_draws_with_the_observed_assignment_first(self):
        rng = np.random.default_rng(5)
        d, w = 1.5 + rng.normal(size=17), rng.gamma(2.0, 1.0, 17)
        wn = w / w.sum()
        r = _randomization_inference("program", _weighted(d, w), 0.1, rng=np.random.default_rng(3))
        signs, exact = effects._patterns_with_identity(17, rng=np.random.default_rng(3))
        assert not exact and np.all(signs[0] == 1.0) and signs.shape == (effects.DRAWN_SIGN_PATTERNS, 17)
        reach = np.abs(signs @ (wn * d)) >= abs(float(wn @ d)) - 1e-12
        assert reach[0] and r.p_permutation == reach.sum() / reach.size
        lo, hi = effects._inverted_interval(d, wn, signs, 0.1)
        assert (r.ci_lower_inverted, r.ci_upper_inverted) == pytest.approx((lo, hi), rel=1e-12)

    def test_the_first_drawn_size_is_fifteen_pairs(self):
        at = _randomization_inference("program", [_rec(1, 0) for _ in range(14)], 0.05, rng=np.random.default_rng(0))
        past = _randomization_inference("program", [_rec(1, 0) for _ in range(15)], 0.05, rng=np.random.default_rng(0))
        assert at.exact and at.n_perm == 2 ** 14 and at.p_permutation == 2.0 / 2 ** 14
        assert not past.exact and past.n_perm == effects.DRAWN_SIGN_PATTERNS
        assert past.p_permutation >= 1.0 / past.n_perm

    def test_contrasts_that_are_all_zero_count_every_drawn_pattern(self):
        r = _randomization_inference("program", [_rec(0, 0) for _ in range(20)], 0.05, rng=np.random.default_rng(0))
        assert r.p_permutation == 1.0

    @settings(max_examples=30, deadline=None)
    @given(K=st.integers(15, 28), shift=st.floats(-50.0, 50.0), seed=st.integers(0, 10_000),
           alpha=st.sampled_from([0.01, 0.05, 0.1, 0.2]), spread=st.floats(0.0, 2.0))
    def test_a_drawn_test_never_reports_a_p_value_of_zero(self, K, shift, seed, alpha, spread):
        """Over contrasts of one sign or mixed signs, equal or unequal weights: the p-value is at least 1 / n_perm,
        and zero is outside the inverted interval exactly when the p-value is at most alpha."""
        rng = np.random.default_rng(seed)
        d = shift + rng.normal(size=K)
        w = np.exp(spread * rng.normal(size=K))
        r = _randomization_inference("program", _weighted(d, w), alpha, rng=np.random.default_rng(seed))
        assert 1.0 / r.n_perm <= r.p_permutation <= 1.0
        assert (r.ci_lower_inverted <= 0.0 <= r.ci_upper_inverted) == (r.p_permutation > alpha)
        assert r.ci_lower_inverted <= r.att <= r.ci_upper_inverted


class TestRandomizationPlumbing:
    def _fit(self):
        df = make_seasonal_sales_panel(
            units_per_arm=6, arms=("A",), T=40, n_post=8, seed=0)
        return PANGEO(PANGEOConfig(
            df=df, outcome="sales", arm="arm", unitid="unit", time="time",
            post_col="post_col", max_supergeo_size=2, fast=True,
            compute_power=False, display_graphs=False)).fit()

    def test_effects_carry_randomization(self):
        res = self._fit()
        rand = res.effects.randomization
        assert "program" in rand
        prog = rand["program"]
        assert prog.n_pairs == sum(len(d.pairs)
                                   for d in res.arm_designs.values())
        assert 0.0 <= prog.p_permutation <= 1.0
        assert prog.exact is True  # few pairs -> exact enumeration

    def test_randomization_summary_table(self):
        res = self._fit()
        tbl = res.effects.randomization_summary()
        assert isinstance(tbl, pd.DataFrame)
        assert "p_permutation" in tbl.columns
        assert "program" in tbl.index
