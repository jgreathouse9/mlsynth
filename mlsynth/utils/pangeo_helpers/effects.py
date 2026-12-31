"""Realized ATT estimation for a PANGEO design with post-period data.

PANGEO is a *design* method: with only pre-treatment history it returns the
supergeo pairs and the treatment/control assignment. If the experiment has
since run -- i.e. the panel carries a ``post_col`` marking post-treatment
periods -- the **same design** (built on the pre-period alone) is scored
against the realized post outcomes here, with inference following the
**Augmented Difference-in-Differences** estimator of Li & Van den Bulte
(2022, *Marketing Science* 42(4):746-767).

The estimator and its inference
-------------------------------

For a treated supergeo aggregate :math:`y^{T}_t` and a control supergeo
aggregate :math:`y^{C}_t`, the counterfactual is the regression projection

.. math::

   y^{T}_t = \\delta_1 + \\delta_2\\, y^{C}_t + e_t ,
   \\qquad t = 1,\\dots,T_1 ,

fit by least squares on the **pre-period** (their eq. 2.4, the *augmented*
DiD: the scale :math:`\\delta_2` is free, not fixed at 1). Writing
:math:`x_t = (1, y^{C}_t)'` and
:math:`\\hat\\delta` for the OLS estimate, the per-period treatment effect is
:math:`\\hat u_t = y^{T}_t - x_t'\\hat\\delta` and the ATT is
:math:`\\hat\\Delta = T_2^{-1}\\sum_{t=T_1+1}^{T}\\hat u_t`.

Li & Van den Bulte show (Propositions 3.1-3.3; Web Appendix C) that
:math:`\\sqrt{T_2}(\\hat\\Delta-\\Delta)\\to N(0,\\Sigma_1+\\Sigma_2)`, which
gives the **prediction-variance** standard error (their C.13)

.. math::

   \\widehat{\\operatorname{Var}}(\\hat\\Delta)
   = \\hat\\omega^2\\Big[\\,\\bar x_{\\text{post}}'
       \\big(\\textstyle\\sum_{t=1}^{T_1} x_t x_t'\\big)^{-1}
       \\bar x_{\\text{post}} \\;+\\; \\tfrac{1}{T_2}\\,\\Big] ,

where :math:`\\bar x_{\\text{post}}` is the post-period mean of :math:`x_t`
and :math:`\\hat\\omega^2` is the residual variance, estimated over the long
pre-period (a Newey-West/Bartlett long-run variance with lag
:math:`\\lfloor T_1^{1/4}\\rfloor` to allow serial correlation; lag 0 is the
i.i.d. case :math:`\\hat\\sigma^2_e=\\hat e'\\hat e/(T_1-k)`). The two terms
are the coefficient-estimation variance (Σ₁) and the post-period averaging
variance (Σ₂). The CI is :math:`\\hat\\Delta\\pm z_{1-\\alpha/2}\\,\\text{SE}`.

Why this estimator suits the supergeo gap
-----------------------------------------

The theory explicitly admits **trend and unit-root (integrated) common
factors** (Li & Van den Bulte Assumptions C2/C3, Prop 3.3). The
augmentation :math:`\\delta_2` makes treated-on-control a *cointegrating*
regression, scaling out a shared integrated or trending factor; and the
prediction-variance term automatically inflates
when the post-period control drifts outside its pre-period range, pricing
the extrapolation uncertainty. The validity condition is that the
**residual** :math:`e_t` be (weakly dependent) stationary. The arm and
**program** ATTs apply this single-treated-unit estimator to the supergeo aggregate at each level, each
pair weighted by its markets' total weight (a weight fixed before its coin); the program number is the headline.

A design of groups of three (``supergeos_per_group=3``) is read the same way, with each group's control path the mean
of its two untreated supergeos' paths. Its tests recompute the same statistics under the assignments of its own
lottery, one supergeo treated in three (:mod:`.one_of_three`), in the place of the coin's sign flips.

The optional time trend
-----------------------

``trend=True`` (``att_trend``, off by default) adds :math:`\\gamma\\, t` to the
regression. It is not part of the published method: with a trend common to
both series, "one does not need to know or estimate the specific nonlinear
trend in the outcome variable" (Li & Van den Bulte 2022, after Proposition
3.2), because the control average carries it. What the option removes is a
steady drift of the treated aggregate away from its fitted control aggregate,
which the design works to leave small. Its price is one more coefficient,
extrapolated past the pre-period: with independent errors, over a pre-period
of :math:`T` weeks and a test of :math:`P`, it adds
:math:`3(T+P)^2/(T(T^2-1))` to the :math:`1/T+1/P` of the plain
contrast's variance, a standard error 24% larger at :math:`T=52`,
:math:`P=8`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import itertools
from typing import Any, Dict, List, Optional

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, t as _t

from ...exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from . import one_of_three as _three
from .covariate_effects import AdjustedOutcome, CovariateAdjustment
from .parallelism import _wavg
from .strata_effects import (NationalLift, StrataEffects, StrataLift, combine_strata, stratum_df,
                             stratum_std_error)
from .structures import PangeoFewPairsWarning, PangeoStrataWarning, TrimmedMatchFit
from .sensitivity import DriftSensitivity, drift_sensitivity
from .time_based import TimeBasedInference, held_out_gaps, time_based_inference, window_noise
from .trimmed_match import _wilcoxon, fit_trimmed_match


@dataclass(frozen=True)
class AttEstimate:
    """An augmented-DiD ATT (Li & Van den Bulte 2022) at one level.

    Attributes
    ----------
    level : str
        ``"program"`` or an arm label.
    att : float
        Augmented-DiD ATT on the (population-weighted) outcome scale.
    att_pct : float
        ATT as a percentage of the size of the post-period counterfactual level, ``100 att / |baseline|``: it has
        the sign of ``att`` on an outcome whose level is negative.
    baseline : float
        Mean post-period counterfactual outcome used for ``att_pct``
        (the predicted treated series absent treatment).
    se : float
        Time-series prediction-variance standard error (Li & Van den Bulte,
        Appendix A.1), reported for reference. It sets neither the interval
        nor the p-value: on a designed panel it under-states the estimate's
        variability, since the design is chosen on the window the regression
        is fitted on and the error keeps serial correlation the pre-period
        cannot measure (PANGEO_ROADMAP.md, phase 5f, item 4).
    ci_lower, ci_upper : float
        The effects theta not rejected at ``alpha`` by the sign-flip test
        whose statistic is the ADID estimate (:func:`_adid_flip_inference`):
        exact over the coins, whatever the design. Infinite on a side the
        test cannot reject.
    ci_lower_pct, ci_upper_pct : float
        The same interval as a percentage of the size of ``baseline``, in the same order.
    p_value : float
        Sign-flip p-value of no effect in any pair: the share of coin flips,
        the ADID refitted under each, whose estimate is at least as far from
        zero as the observed one.
    n_post : int
        Number of post-treatment periods averaged.
    scale : float
        Fitted augmentation coefficient :math:`\\hat\\delta_2` (1.0 if the
        augmentation is disabled, i.e. plain DiD).
    observed : np.ndarray
        Observed treated supergeo aggregate over pre + post periods.
    counterfactual : np.ndarray
        Augmented-DiD counterfactual prediction of the treated aggregate over
        the same periods; the gap in the post window is the per-period effect.
    control : np.ndarray
        The control supergeo aggregate over the same periods: the series the
        counterfactual is fitted on.
    pair_weights : np.ndarray
        Each pair's share of the level, summing to one, in the order of the
        level's pairs: the weights of ``observed`` and ``control``.
    n_perm : int
        Number of sign patterns the test used.
    exact : bool
        Whether every one of the ``2**K`` patterns was enumerated (``K <= 14``).
    ci_is_interval : bool
        Whether the accepted set is one interval. When it is not, the bounds
        are its outermost points.
    """

    level: str
    att: float
    att_pct: float
    baseline: float
    se: float
    ci_lower: float
    ci_upper: float
    ci_lower_pct: float
    ci_upper_pct: float
    p_value: float
    n_post: int
    scale: float
    observed: np.ndarray = field(default_factory=lambda: np.empty(0))
    counterfactual: np.ndarray = field(default_factory=lambda: np.empty(0))
    n_perm: int = 0
    exact: bool = True
    ci_is_interval: bool = True
    control: np.ndarray = field(default_factory=lambda: np.empty(0))
    pair_weights: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass(frozen=True)
class AdidFlip:
    """The sign-flip test on the ADID estimate (:func:`_adid_flip_inference`)."""

    att: float
    p_value: float
    ci_lower: float
    ci_upper: float
    is_interval: bool
    breakpoints: np.ndarray


@dataclass(frozen=True)
class RatioInference:
    """Incremental return on ad spend at one level, with its confidence set from the sign-flip test.

    Pair k's response contrast ``dY_k`` and spend contrast ``dS_k`` are within-pair difference-in-differences of the
    outcome and of spend, weighted by ``wn_k`` (fixed before the coins). Under the hypothesis that every pair's
    incremental response is theta times its incremental spend, ``dY_k - theta dS_k`` carries no effect, and the
    sign-flip test on it is exact over the coins (Ritzwoller, Romano and Shaikh, arXiv 2406.09521v2, Theorem 2.1).
    The confidence set is the thetas it does not reject (:func:`_ratio_inference`).

    Attributes
    ----------
    level : str
        ``"program"`` or an arm label.
    iroas : float
        ``incremental_response / incremental_spend``; ``nan`` when the spend contrast is zero.
    incremental_response, incremental_spend : float
        ``sum_k wn_k dY_k`` and ``sum_k wn_k dS_k``.
    ci_lower, ci_upper : float
        The outermost ratios the test does not reject at ``alpha``; infinite on a side the set reaches.
    bounded : bool
        Whether both ends are finite. The set reaches infinity when more than ``alpha`` of the coin patterns move
        spend at least as much as the observed assignment, so a test whose spend contrast is weak against its own
        flips cannot bound the ratio.
    is_interval : bool
        Whether the set is one interval. When it is not, the bounds are its outermost points.
    p_value : float
        Sign-flip p-value of a ratio of zero, which is the test of no effect on the response.
    n_perm : int
        Number of sign patterns.
    exact : bool
        Whether every pattern was enumerated.
    breakpoints : np.ndarray
        The roots where the count of patterns changes.
    """

    level: str
    iroas: float
    incremental_response: float
    incremental_spend: float
    ci_lower: float
    ci_upper: float
    bounded: bool
    is_interval: bool
    p_value: float
    n_perm: int
    exact: bool
    breakpoints: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass(frozen=True)
class LiftInference:
    """The lift at one level, the treated halves' response over what they would have shown untreated, with its
    confidence set from the sign-flip test.

    Pair k's treated half has the difference-in-differences counterfactual ``c_k = mean YC_post + mean YT_pre -
    mean YC_pre``: its own pre-period level moved by the control half's change. Its response contrast is
    ``d_k = mean YT_post - c_k``, the contrast every PANGEO analysis uses. If treatment multiplies the treated
    half's post-period outcome by ``phi = 1 + lift``, then ``d_k - (phi - 1) c_k = phi d0_k``, with ``d0_k`` the
    contrast untreated, which the coin negates. The sign-flip test of a lift on ``d_k - lift c_k`` is then exact
    over the coins (Ritzwoller, Romano and Shaikh, arXiv 2406.09521v2, Theorem 2.1), as for the return on spend
    with ``c_k`` in the place of the spend contrast (:class:`RatioInference`, :func:`_lift_inference`).

    Attributes
    ----------
    level : str
        ``"program"``, an arm label, or ``"stratum=<label>"``.
    lift : float
        ``incremental_response / counterfactual_response``, a fraction: 0.05 is a lift of 5%. ``nan`` when the
        counterfactual response is zero.
    incremental_response, counterfactual_response : float
        ``sum_k wn_k d_k`` and ``sum_k wn_k c_k``.
    ci_lower, ci_upper : float
        The outermost lifts the test does not reject at ``alpha``; infinite on a side the set reaches.
    bounded : bool
        Whether both ends are finite.
    is_interval : bool
        Whether the set is one interval. When it is not, the bounds are its outermost points.
    p_value : float
        Sign-flip p-value of a lift of zero, the test of no effect on the response.
    n_perm : int
        Number of sign patterns.
    exact : bool
        Whether every pattern was enumerated.
    breakpoints : np.ndarray
        The roots where the count of patterns changes.
    """

    level: str
    lift: float
    incremental_response: float
    counterfactual_response: float
    ci_lower: float
    ci_upper: float
    bounded: bool
    is_interval: bool
    p_value: float
    n_perm: int
    exact: bool
    breakpoints: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass(frozen=True)
class RandomizationInference:
    """Design-based (randomization) inference for one level's realized ATT.

    Because treatment is randomized within each supergeo pair, the sharp null
    of no effect can be tested without a model: recompute the (weighted) mean
    of the antisymmetric within-pair DiD contrasts under every within-pair sign
    flip and compare to the observed statistic.

    Attributes
    ----------
    level : str
        ``"program"`` or an arm label.
    att : float
        Design-based point estimate: the pair-weighted mean (weights fixed
        before the coins: each pair's markets' total weight) of the
        within-pair DiD contrasts ``d_k = (\\bar y^T_{post}-\\bar y^T_{pre}) -
        (\\bar y^C_{post}-\\bar y^C_{pre})`` (model-free; flips sign exactly
        when a pair's treatment assignment flips).
    se_pair : float
        Matched-pair (pair-clustered) standard error
        ``sqrt(sum wn_k^2 (d_k-att)^2 * K/(K-1))``; reduces to
        ``sd(d_k)/sqrt(K)`` under equal weights. ``nan`` for a single pair.
        Below the standard error in expectation when the weights are unequal
        (PANGEO_ROADMAP.md, phase 5f), so the interval uses ``se_loo``.
    se_loo : float
        Leave-one-out standard error, ``sqrt(sum_k wn_k^2 (d_k - m_k)^2)``
        with ``m_k`` the weighted mean of the other pairs' contrasts
        (:func:`_loo_variance`). Its square is at least the variance of
        ``att`` in expectation over the coins, for any weights fixed before
        them. ``nan`` for a single pair, or when one pair carries all the
        weight.
    n_effective : float
        Effective number of pairs, ``1 / sum_k wn_k^2``: ``K`` at equal
        weights, fewer as the weights spread. Below
        :data:`FEW_EFFECTIVE_PAIRS` the fit raises a
        ``PangeoFewPairsWarning``.
    ci_lower, ci_upper : float
        ``att +/- t_{K-1} * se_loo`` interval.
    p_permutation : float
        Two-sided randomization p-value: fraction of within-pair sign flips
        whose ``|statistic| >= |observed|``. The observed assignment is one of
        the patterns, so it is at least ``2 / 2**K`` with every pattern
        enumerated and ``1 / n_perm`` with drawn ones.
    n_pairs : int
        Number of supergeo pairs (K) -- the randomization units.
    df : int
        Degrees of freedom ``K-1`` for the matched-pair t interval.
    exact : bool
        ``True`` if all ``2**K`` sign flips were enumerated; ``False`` past
        ``EXACT_SIGN_PATTERNS`` pairs, where the patterns are the observed
        assignment and drawn ones.
    n_perm : int
        Number of sign patterns evaluated.
    ci_lower_inverted, ci_upper_inverted : float
        The interval from inverting the sign-flip test: the effects theta for
        which the test of "every pair's effect is theta" is not rejected at
        ``alpha``, computed exactly from the same sign patterns as
        ``p_permutation`` (:func:`_inverted_interval`). Infinite on a side the
        test cannot reject at this level (with 5 pairs or fewer at 5%,
        the whole line). It covers the effect at its nominal level when the
        effect is the same in every pair, at any weights and any number of
        pairs. When effects vary it is read as an interval for their
        weighted average, and it can under-cover that average when one or
        two pairs carry most of the variance and their effects depart from
        it (benchmarks/studies/supergeo/inference_signflip_small.py;
        PANGEO_ROADMAP.md, phase 5f item 2). ``0 in [ci_lower_inverted,
        ci_upper_inverted]`` exactly when ``p_permutation > alpha``.
    """

    level: str
    att: float
    se_pair: float
    ci_lower: float
    ci_upper: float
    p_permutation: float
    n_pairs: int
    df: int
    exact: bool
    n_perm: int
    ci_lower_inverted: float = float("nan")
    ci_upper_inverted: float = float("nan")
    se_loo: float = float("nan")
    n_effective: float = float("nan")


@dataclass(frozen=True)
class PangeoEffects:
    """Realized ATT for a PANGEO design scored against post-period data.

    Attributes
    ----------
    program : AttEstimate
        Headline program-level ATT (pooled across all arms).
    arms : dict
        ``{arm_label: AttEstimate}``.
    pair_att : dict
        ``{arm_label: [per-pair ATT, ...]}`` (point estimates).
    n_post : int
        Number of post periods.
    weighted : bool
        Whether a population weight was used in the aggregation.
    alpha : float
        Significance level for the intervals.
    ratio : dict
        ``{"program"|arm_label: RatioInference}``, the incremental return on
        ad spend; empty unless the fit was given ``spend_col``.
    randomization : dict
        ``{"program"|arm_label: RandomizationInference}`` -- the design-based
        (permutation + matched-pair) companion to the model-based ADID SE.
    trimmed : dict
        ``{"program"|arm_label: TrimmedMatchFit}``, the Trimmed Match iROAS
        (Chen and Au 2022) on the same pairs as ``ratio``; empty unless the fit
        was given ``trimmed_match=True`` (:func:`_trimmed_inference`).
        ``trimmed_pairs`` are positions in the level's pair order: an arm's
        ``arm_designs[arm].pairs``, and for the program every arm's pairs in
        ``arm_designs`` order.
    strata : StrataEffects or None
        The ratio on each stratum's pairs and, with ``trimmed_match``, Trimmed Match on them and the national return
        built from the strata (:mod:`.strata_effects`). ``None`` unless the design was given ``strata`` and the fit
        ``spend_col``.
    lift : dict
        ``{"program"|arm_label: LiftInference}``, the lift of the treated halves over their counterfactual, on every
        fit with post-period data.
    trimmed_lift : dict
        ``{"program"|arm_label: TrimmedMatchFit}``, Trimmed Match on the lift: each pair enters as
        ``(wn_k d_k, wn_k c_k)``, so with no trimming the estimate is ``lift``'s. Its ``estimate`` and interval are
        fractions. Empty without ``trimmed_match``.
    strata_lift : StrataLift or None
        The lift on each stratum's pairs, weighted by the strata's counterfactual response and, with
        ``trimmed_match``, Trimmed Match on them and the national lift. ``None`` unless the design was given
        ``strata``.
    time_based : dict
        ``{"program"|arm_label: TimeBasedInference}``, the test of no effect against the pairs' own movement over
        held-out runs as long as the experiment (:mod:`.time_based`), on the same contrast as ``randomization``. It can
        reject at any number of pairs, and assumes the experiment's periods are no noisier than the held-out ones.
    sensitivity : dict
        ``{"program"|arm_label: DriftSensitivity}``, the same contrast beside the largest gap the sides opened over a
        held-out run as long as the experiment, when nothing was treated (:mod:`.sensitivity`).
    covariate_adjustment : CovariateAdjustment or None
        The slopes fitted and what was taken off, when the fit was given ``adjust_covariates``: every number above
        is then read on the adjusted outcome (:mod:`.covariate_effects`). ``None`` without.
    """

    program: AttEstimate
    arms: Dict[Any, AttEstimate]
    pair_att: Dict[Any, List[float]]
    n_post: int
    weighted: bool
    alpha: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    randomization: Dict[str, RandomizationInference] = field(default_factory=dict)
    ratio: Dict[str, RatioInference] = field(default_factory=dict)
    trimmed: Dict[str, TrimmedMatchFit] = field(default_factory=dict)
    strata: Optional[StrataEffects] = None
    lift: Dict[str, LiftInference] = field(default_factory=dict)
    trimmed_lift: Dict[str, TrimmedMatchFit] = field(default_factory=dict)
    strata_lift: Optional[StrataLift] = None
    time_based: Dict[str, TimeBasedInference] = field(default_factory=dict)
    covariate_adjustment: Optional[CovariateAdjustment] = None
    sensitivity: Dict[str, DriftSensitivity] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """Tidy table of the program and per-arm ATT estimates."""
        rows = [_att_row(self.program)]
        rows += [_att_row(c) for c in self.arms.values()]
        return pd.DataFrame(rows).set_index("level")

    def ratio_summary(self) -> pd.DataFrame:
        """Tidy table of the incremental return on ad spend per level (empty without ``spend_col``)."""
        rows = [{"level": r.level, "iroas": r.iroas, "incremental_response": r.incremental_response,
                 "incremental_spend": r.incremental_spend, "ci_lower": r.ci_lower, "ci_upper": r.ci_upper,
                 "bounded": r.bounded, "is_interval": r.is_interval, "p_value": r.p_value, "n_perm": r.n_perm}
                for key in ["program"] + [str(a) for a in self.arms]
                if (r := self.ratio.get(key)) is not None]
        return pd.DataFrame(rows).set_index("level") if rows else pd.DataFrame()

    def trimmed_summary(self) -> pd.DataFrame:
        """Tidy table of the Trimmed Match iROAS per level (empty without ``trimmed_match``)."""
        rows = [{"level": key, "iroas": f.estimate, "ci_lower": f.ci_lower, "ci_upper": f.ci_upper,
                 "level_conf": f.level, "trim_rate": f.trim_rate, "trimmed_per_side": f.trimmed_per_side,
                 "n_pairs": f.n_pairs, "wilcoxon_p": f.wilcoxon_p}
                for key in ["program"] + [str(a) for a in self.arms]
                if (f := self.trimmed.get(key)) is not None]
        return pd.DataFrame(rows).set_index("level") if rows else pd.DataFrame()

    def lift_summary(self) -> pd.DataFrame:
        """Tidy table of the lift per level, in percent (empty without post-period data)."""
        rows = [{"level": r.level, "lift_pct": 100.0 * r.lift, "ci_lower_pct": 100.0 * r.ci_lower,
                 "ci_upper_pct": 100.0 * r.ci_upper, "incremental_response": r.incremental_response,
                 "counterfactual_response": r.counterfactual_response, "bounded": r.bounded,
                 "is_interval": r.is_interval, "p_value": r.p_value, "n_perm": r.n_perm}
                for key in ["program"] + [str(a) for a in self.arms]
                if (r := self.lift.get(key)) is not None]
        return pd.DataFrame(rows).set_index("level") if rows else pd.DataFrame()

    def trimmed_lift_summary(self) -> pd.DataFrame:
        """Tidy table of the Trimmed Match lift per level, in percent (empty without ``trimmed_match``)."""
        rows = [{"level": key, "lift_pct": 100.0 * f.estimate, "ci_lower_pct": 100.0 * f.ci_lower,
                 "ci_upper_pct": 100.0 * f.ci_upper, "level_conf": f.level, "trim_rate": f.trim_rate,
                 "trimmed_per_side": f.trimmed_per_side, "n_pairs": f.n_pairs, "wilcoxon_p": f.wilcoxon_p}
                for key in ["program"] + [str(a) for a in self.arms]
                if (f := self.trimmed_lift.get(key)) is not None]
        return pd.DataFrame(rows).set_index("level") if rows else pd.DataFrame()

    def time_based_summary(self) -> pd.DataFrame:
        """Tidy table of the time-based test per level, under the assumption :mod:`.time_based` states."""
        rows = [asdict(r) for key in ["program"] + [str(a) for a in self.arms]
                if (r := self.time_based.get(key)) is not None]
        return pd.DataFrame(rows).set_index("level") if rows else pd.DataFrame()

    def sensitivity_summary(self) -> pd.DataFrame:
        """Tidy table of each level's estimate beside the largest gap seen when nothing was treated
        (:mod:`.sensitivity`)."""
        rows = [asdict(s) for key in ["program"] + [str(a) for a in self.arms]
                if (s := self.sensitivity.get(key)) is not None]
        return pd.DataFrame(rows).set_index("level") if rows else pd.DataFrame()

    def randomization_summary(self) -> pd.DataFrame:
        """Tidy table of the design-based (permutation) inference per level."""
        rows = []
        for key in ["program"] + [str(a) for a in self.arms]:
            r = self.randomization.get(key)
            if r is None:
                continue
            rows.append({
                "level": r.level, "att": r.att, "se_pair": r.se_pair,
                "se_loo": r.se_loo, "n_effective": r.n_effective,
                "ci_lower": r.ci_lower, "ci_upper": r.ci_upper,
                "ci_lower_inverted": r.ci_lower_inverted,
                "ci_upper_inverted": r.ci_upper_inverted,
                "p_permutation": r.p_permutation, "n_pairs": r.n_pairs,
                "exact": r.exact,
            })
        return pd.DataFrame(rows).set_index("level")


def _att_row(e: AttEstimate) -> Dict[str, Any]:
    return {
        "level": e.level, "att": e.att, "att_pct": e.att_pct, "se": e.se,
        "ci_lower": e.ci_lower, "ci_upper": e.ci_upper,
        "ci_lower_pct": e.ci_lower_pct, "ci_upper_pct": e.ci_upper_pct,
        "p_value": e.p_value, "scale": e.scale, "n_post": e.n_post,
    }


def _hac_lag(n: int) -> int:
    """Newey-West truncation lag, Li & Van den Bulte's ``O(T^{1/4})`` rule."""
    return max(0, int(np.floor(n ** 0.25)))


def _lr_variance(resid: np.ndarray, k: int) -> float:
    """Newey-West/Bartlett long-run variance of the (mean-zero) residuals.

    Lag 0 reduces to the degrees-of-freedom-corrected residual variance
    ``e'e/(T-k)`` -- the i.i.d. case in Li & Van den Bulte C.13.
    """
    n = resid.size
    g0 = float(resid @ resid) / max(n - k, 1)
    lag = _hac_lag(n)
    if lag == 0 or n <= k + 1:
        return g0
    omega = g0
    for j in range(1, lag + 1):
        w = 1.0 - j / (lag + 1)
        gj = float(resid[j:] @ resid[:-j]) / max(n - k, 1)
        omega += 2.0 * w * gj
    return max(omega, 1e-18)


def adid_counterfactual(
    YT: np.ndarray, YC: np.ndarray, n_pre: int,
    augment: bool = True, trend: bool = False,
) -> np.ndarray:
    """Treated-series counterfactual from the (augmented) DiD fit.

    Fit ``yT = d1 [+ d2*yC] [+ g*t]`` on the first ``n_pre`` periods and
    return the predicted *treated* trajectory over all periods -- the line
    PANGEO plots against the observed treated aggregate. For plain DiD the
    counterfactual is ``yC + (d1 [+ g*t])``; for augmented DiD it is the
    projection ``d1 + d2*yC [+ g*t]`` directly.
    """
    n = YT.size
    t = np.arange(n, dtype=float)
    cols = [np.ones(n)] + ([YC] if augment else []) + ([t] if trend else [])
    X = np.column_stack(cols)
    y = YT if augment else YT - YC
    XE = X[:n_pre]
    # Least squares through QR, as :func:`_adid` does, so the line drawn here
    # and the ATT reported there come from one beta. Forming XE'XE would square
    # the conditioning, which on the three-column design (constant, control
    # aggregate, trend) costs about two orders of accuracy; lstsq also returns a
    # minimum-norm solution on a rank-deficient design, so no fallback is needed.
    beta = np.linalg.lstsq(XE, y[:n_pre], rcond=None)[0]
    yhat = X @ beta
    return yhat if augment else YC + yhat


def _adid(
    YT: np.ndarray, YC: np.ndarray, n_pre: int, n_post: int,
    augment: bool, trend: bool, alpha: float,
    extra: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Li & Van den Bulte augmented-DiD ATT + prediction-variance CI.

    Regress the treated aggregate on a constant, the (optionally augmented)
    control aggregate and a (optional) linear trend over the pre-period;
    project the counterfactual onto the post-period; return the ATT, SE, CI
    and p-value. ``extra``, ``(n_pre + n_post, q)``, holds further regressors,
    the same whichever half is treated (:mod:`.covariate_effects`); they are
    the last columns, so the control aggregate's coefficient keeps its place.
    """
    t = np.arange(n_pre + n_post, dtype=float)
    if augment:
        cols = [np.ones_like(t), YC]
        y = YT.astype(float)
    else:                                   # plain DiD: regress the gap
        cols = [np.ones_like(t)]
        y = (YT - YC).astype(float)
    if trend:
        cols.append(t)
    X = np.column_stack(cols)
    if extra is not None:
        X = np.column_stack([X, np.asarray(extra, dtype=float)])
    k = X.shape[1]

    Xpre, ypre = X[:n_pre], y[:n_pre]
    Xpost, ypost = X[n_pre:], y[n_pre:]
    beta, *_ = np.linalg.lstsq(Xpre, ypre, rcond=None)
    e = ypre - Xpre @ beta                  # pre-period residuals
    u = ypost - Xpost @ beta                # per-period post effects
    att = float(u.mean())

    omega2 = _lr_variance(e, k)             # pre-period (long-run) residual var
    xbar = Xpost.mean(axis=0)
    # Σ₁ needs xbar' (X'X)^-1 xbar at the post-period mean, which sits outside
    # the fitting window. With Xpre = QR that is R^-T xbar squared, so the
    # Gram matrix is never formed and the conditioning stays at cond(X).
    _, R = np.linalg.qr(Xpre)
    z = np.linalg.solve(R.T, xbar)
    pred_term = float(z @ z)                                 # Σ₁ contribution
    var = omega2 * (pred_term + 1.0 / n_post)                # + Σ₂ contribution
    se = float(np.sqrt(max(var, 0.0)))

    z = norm.ppf(1.0 - alpha / 2.0)
    if se > 0:
        p_value = float(2.0 * (1.0 - norm.cdf(abs(att) / se)))
    else:
        p_value = 0.0 if att != 0 else 1.0
    scale = float(beta[1]) if augment else 1.0
    # Percent ATT is relative to the post-period counterfactual prediction
    # (cf. mlsynth.utils.resultutils.effects.calculate): the counterfactual
    # treated series is y^T_t - u_t, so its post mean is mean(y^T_post) - att.
    baseline = float(YT[n_pre:].mean() - att)
    cf = X @ beta if augment else (YC + X @ beta)   # treated counterfactual
    return {"att": att, "se": se, "ci_lower": att - z * se,
            "ci_upper": att + z * se, "p_value": p_value, "scale": scale,
            "baseline": baseline, "counterfactual": cf}


def _pair_records(arm_design, pos, Y_post, weights, Y_pre=None):
    """Per-pair full-pre treated/control aggregates, post values and weight.

    The pre-period paths are the design's own (``treatment_mean``, ``control_mean``); with ``Y_pre``, an outcome
    matrix ``(N, T_pre)`` adjusted for covariates, they are rebuilt from it the way the design built them.

    A pair's weight is the total ``weights`` value of all its markets, both
    halves (its market count when ``weights`` is None). It is fixed before the
    pair's coin decides which half is treated, so neither the weights nor the
    estimand move with the coins; the design-based variance results of
    PANGEO_ROADMAP.md, phase 5f, all assume weights fixed this way.

    A group of three (``SupergeoPair.controls``) needs ``Y_pre``. Its record also holds the paths of its three
    supergeos, the treated one first (``parts_pre``, ``parts_post``), and its control path is the mean of the two
    untreated supergeos' paths, each supergeo counted once whatever its number of markets."""
    recs = []
    for p in arm_design.pairs:
        if p.controls is not None:
            parts = [[pos[u] for u in side] for side in (p.treatment, *p.controls)]
            pre, post = (np.vstack([_wavg(Y, i, weights) for i in parts]) for Y in (Y_pre, Y_post))
            members = sum(parts, [])
            recs.append({"YT_pre": pre[0], "YC_pre": pre[1:].mean(axis=0), "YT_post": post[0],
                         "YC_post": post[1:].mean(axis=0), "parts_pre": pre, "parts_post": post,
                         "weight": float(len(members) if weights is None else weights[members].sum())})
            continue
        t_idx = [pos[u] for u in p.treatment]
        c_idx = [pos[u] for u in p.control]
        recs.append({
            "YT_pre": (np.asarray(p.treatment_mean, dtype=float) if Y_pre is None
                       else _wavg(Y_pre, t_idx, weights)),
            "YC_pre": (np.asarray(p.control_mean, dtype=float) if Y_pre is None
                       else _wavg(Y_pre, c_idx, weights)),
            "YT_post": _wavg(Y_post, t_idx, weights),
            "YC_post": _wavg(Y_post, c_idx, weights),
            "weight": (float(weights[t_idx + c_idx].sum()) if weights is not None
                       else float(len(t_idx) + len(c_idx))),
        })
    return recs


def _stack(recs):
    """Stack a level's pairs into ``(P, .)`` matrices and normalised weights."""
    w = np.array([r["weight"] for r in recs], dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(recs), 1.0 / len(recs))
    YT = np.hstack([np.vstack([r["YT_pre"] for r in recs]),
                    np.vstack([r["YT_post"] for r in recs])])
    YC = np.hstack([np.vstack([r["YC_pre"] for r in recs]),
                    np.vstack([r["YC_post"] for r in recs])])
    return w, YT, YC


def _patterns_with_identity(k: int, *, rng):
    """:func:`_sign_patterns` with the observed assignment (all +1) as the first drawn pattern past
    ``exact_max_k`` pairs: the Monte Carlo sign-flip test keeps its level only with the identity among the draws
    (Ritzwoller, Romano and Shaikh, Remark 2.1). Enumerated patterns already hold it."""
    signs, exact = _sign_patterns(k, rng=rng)
    if not exact:
        signs[0] = 1.0
    return signs, exact


def _of_three(recs) -> bool:
    """Whether the level's groups hold three supergeos, one of them treated (:mod:`.one_of_three`)."""
    return "parts_pre" in recs[0]


def _part_levels(recs):
    """Per group of three, each supergeo's pre-period mean and its change to the post-period mean, ``(K, 3)`` each, the
    treated supergeo first."""
    pre = np.array([r["parts_pre"].mean(axis=1) for r in recs])
    return pre, np.array([r["parts_post"].mean(axis=1) for r in recs]) - pre


def _shares(w: np.ndarray) -> np.ndarray:
    """Weights that sum to one; equal ones when none has weight."""
    return w / w.sum() if w.sum() > 0 else np.full(w.size, 1.0 / w.size)


def _design_matrix(YC: np.ndarray, n_total: int, augment: bool, trend: bool, extra: Optional[np.ndarray] = None):
    """Stack the ADID regressors ``[1, (y^C), (t), (extra)]`` for one or many series.

    ``YC`` is ``(n_total,)`` for a single series or ``(P, n_total)`` for a
    batch; returns ``X`` of shape ``(..., n_total, k)`` and the response
    transform (``y = y^T`` when augmenting, else the gap ``y^T - y^C``).
    ``extra``, ``(n_total, q)``, is shared by every series of a batch.
    """
    t = np.arange(n_total, dtype=float)
    more = [] if extra is None else list(np.asarray(extra, dtype=float).T)
    if YC.ndim == 1:
        cols = [np.ones(n_total)] + ([YC] if augment else []) \
            + ([t] if trend else []) + more
        return np.column_stack(cols)
    P = YC.shape[0]
    ones = np.ones((P, n_total))
    tt = np.broadcast_to(t, (P, n_total))
    cols = [ones] + ([YC] if augment else []) + ([tt] if trend else []) \
        + [np.broadcast_to(z, (P, n_total)) for z in more]
    return np.stack(cols, axis=2)


def _adid_att_batch(YT, YC, n_pre, augment, trend, extra=None) -> np.ndarray:
    """Vectorised ATT point estimate for a batch of ``(P, T)`` pairs.

    A single batched OLS -- no Python loop over pairs. ``np.linalg.qr`` stacks,
    so each pair is factorised at once and the triangular system solved
    together, which matches :func:`_adid` term for term instead of only up to
    the difference between a QR fit and the normal equations.
    """
    X = _design_matrix(YC, YT.shape[1], augment, trend, extra)     # (P, T, k)
    y = YT if augment else YT - YC                          # (P, T)
    Xpre, ypre = X[:, :n_pre, :], y[:, :n_pre]
    Xpost, ypost = X[:, n_pre:, :], y[:, n_pre:]
    Q, R = np.linalg.qr(Xpre)                               # (P,T,k), (P,k,k)
    Qty = np.einsum("ptk,pt->pk", Q, ypre)
    beta = np.linalg.solve(R, Qty[..., None])[..., 0]       # (P, k)
    u = ypost - np.einsum("ptk,pk->pt", Xpost, beta)
    return u.mean(axis=1)


def _pair_did_contrasts(recs):
    """Antisymmetric within-pair DiD contrast ``d_k`` and weight per pair.

    ``d_k = (mean post treated - mean pre treated) - (mean post control -
    mean pre control)``. Swapping which supergeo is treated negates ``d_k``
    exactly, which is what makes the sign-flip randomization test valid.
    """
    d, w = [], []
    for r in recs:
        dt = float(r["YT_post"].mean() - r["YT_pre"].mean())
        dc = float(r["YC_post"].mean() - r["YC_pre"].mean())
        d.append(dt - dc)
        w.append(float(r["weight"]))
    return np.asarray(d), np.asarray(w)


def _weighted_contrast(recs) -> float:
    """The level's weighted within-pair difference-in-differences, the estimate ``randomization`` reports."""
    return float(_stack(recs)[0] @ _pair_did_contrasts(recs)[0])


def _counterfactual_responses(recs):
    """Per pair, the treated half's difference-in-differences counterfactual post mean,
    ``c_k = mean YC_post + (mean YT_pre - mean YC_pre)``: its own pre-period level moved by the control half's
    change. ``d_k + c_k`` is the treated half's post mean, with ``d_k`` from :func:`_pair_did_contrasts`."""
    return np.asarray([float(r["YC_post"].mean() + (r["YT_pre"].mean() - r["YC_pre"].mean())) for r in recs])


EXACT_SIGN_PATTERNS = 14
"""Pairs up to which the sign-flip tests enumerate all ``2^K`` coin patterns; past it they use
``DRAWN_SIGN_PATTERNS``."""

DRAWN_SIGN_PATTERNS = 20000
"""Patterns a sign-flip test uses past ``EXACT_SIGN_PATTERNS`` pairs. The first is the observed assignment and the
others are drawn (:func:`_patterns_with_identity`), so no p-value there is below ``1 / DRAWN_SIGN_PATTERNS``."""


def _sign_patterns(k: int, *, rng, exact_max_k: int = EXACT_SIGN_PATTERNS, n_mc: int = DRAWN_SIGN_PATTERNS):
    """The sign patterns ``s in {+-1}^K`` of the randomization test: ``(signs, exact)``.

    Enumerated exactly for ``K <= exact_max_k`` (``2**K`` patterns), else
    Monte-Carlo sampled with the supplied (seeded) ``rng``.
    """
    if k <= exact_max_k:
        return np.array(list(itertools.product((-1.0, 1.0), repeat=k))), True
    return rng.choice((-1.0, 1.0), size=(n_mc, k)), False


def _inverted_interval(d: np.ndarray, wn: np.ndarray, signs: np.ndarray, alpha: float):
    """The thetas the sign-flip test does not reject at ``alpha``: ``(lo, hi)``.

    The test of "every pair's effect is theta" counts a pattern s when
    ``|sum_k wn_k s_k (d_k - theta)| >= |sum_k wn_k (d_k - theta)|`` and
    rejects when the share counted is at most ``alpha``. With
    ``A_s = sum_k wn_k s_k d_k``, ``B_s = sum_k wn_k s_k`` and
    ``att = sum_k wn_k d_k``, squaring both sides gives
    ``f_s(theta) = (B_s^2 - 1) theta^2 - 2 (A_s B_s - att) theta + A_s^2 - att^2
    >= 0``. The weights are non-negative and sum to one, so ``|B_s| <= 1`` and
    ``f_s`` is concave: each pattern counts on an interval between its two
    roots, or on the whole line when ``|B_s| = 1`` (then ``s`` is constant on
    the weighted pairs, ``A_s = B_s att`` and ``f_s`` is zero). At the estimate
    ``f_s(att) = (A_s - att B_s)^2 >= 0``, so every pattern's interval holds
    ``att``. The count is therefore nondecreasing up to ``att`` and
    nonincreasing after it, and the accepted set ``{count > alpha n}`` is one
    interval whose ends are order statistics of the roots: with
    ``m = floor(alpha n) + 1``, ``lo`` is the m-th smallest left root and
    ``hi`` the m-th largest right root (CLAUDE.md invariant 8: no grid, no
    bisection, no search). Both ends are accepted.
    """
    d = np.asarray(d, dtype=float)
    wn = np.asarray(wn, dtype=float)
    return _interval_from(signs @ (wn * d), signs @ wn, float(wn @ d), alpha)


def _interval_from(A: np.ndarray, B: np.ndarray, att: float, alpha: float):
    """:func:`_inverted_interval` from the assignments' two sums: the statistic is ``A_s - theta B_s`` under
    assignment s, and ``att - theta`` under the one that was run. The argument there uses only ``|B_s| <= 1`` and
    ``A_s = B_s att`` where ``|B_s| = 1``, and both hold for groups of three (:mod:`.one_of_three`), whose ``B_s`` lies
    between ``-1/2`` and 1 and is 1 only when every group with weight keeps its treated supergeo."""
    n = A.size
    qa = B * B - 1.0
    qb = -2.0 * (A * B - att)
    qc = A * A - att * att
    whole = np.abs(qa) <= 1e-12               # |B_s| = 1: f_s is zero, the pattern always counts
    root = np.sqrt(np.maximum(qb * qb - 4.0 * qa * qc, 0.0))
    den = np.where(whole, -1.0, 2.0 * qa)
    r1, r2 = (-qb - root) / den, (-qb + root) / den
    lo = np.where(whole, -np.inf, np.minimum(np.minimum(r1, r2), att))   # att is inside in exact arithmetic
    hi = np.where(whole, np.inf, np.maximum(np.maximum(r1, r2), att))
    m = int(np.floor(alpha * n)) + 1          # count > alpha n  <=>  count >= m
    if m > n:
        return att, att
    return float(np.sort(lo)[m - 1]), float(np.sort(hi)[n - m])


FEW_EFFECTIVE_PAIRS = 20
"""Effective pairs below which the fit warns. In simulation (benchmarks/studies/supergeo/inference_se.py, log in
inference_se_results/coverage.log) the leave-one-out t interval's median coverage at a nominal 0.95 was 0.914 at 7.9
effective pairs, 0.936 at 10.2 and 0.939 at 15.7, and 0.942 or more from 20.8 up; below about 6 its lower quartile
fell under 0.90."""


def _loo_variance(d: np.ndarray, wn: np.ndarray) -> float:
    """The leave-one-out variance ``sum_k wn_k^2 (d_k - m_k)^2``, ``m_k`` the weighted mean of the other contrasts.

    In expectation over the coins it is the variance of ``att = sum_k wn_k d_k`` plus non-negative terms, for any
    weights fixed before the coins (PANGEO_ROADMAP.md, phase 5f; derivation and exact-enumeration test in
    benchmarks/studies/supergeo/inference_se.py). It does not depend on a common shift of the contrasts, so they
    are taken about their middle element first, which leaves differences of nearby floats exact (Sterbenz), and
    each ``m_k`` is summed over the other pairs directly: ``(att - wn_k d_k) / (1 - wn_k)`` cancels when one pair
    carries nearly all the weight (CLAUDE.md invariant 9). O(K^2), against the O(2^K) sign patterns beside it.
    ``nan`` when a pair with weight has no weight left to be centred on.
    """
    d = np.asarray(d, dtype=float)
    wn = np.asarray(wn, dtype=float)
    x = d - d[np.argsort(d)[d.size // 2]]
    W = np.where(np.eye(d.size, dtype=bool), 0.0, wn[None, :])     # row k: the other pairs' weights
    rest = W.sum(axis=1)
    live = wn > 0
    m = np.zeros(d.size)
    with np.errstate(divide="ignore", invalid="ignore"):          # no weight left: 0 / 0, nan
        m[live] = (W[live] @ x) / rest[live]
    return float(np.sum(wn[live] ** 2 * (x[live] - m[live]) ** 2))


def _randomization_inference(level, recs, alpha, *, rng) -> RandomizationInference:
    """Permutation p-value + matched-pair (pair-clustered) SE for one level.

    The patterns are every one of the ``2^K`` up to ``EXACT_SIGN_PATTERNS`` pairs, and past it the observed
    assignment with ``DRAWN_SIGN_PATTERNS - 1`` drawn ones (:func:`_patterns_with_identity`). A randomization test
    on patterns drawn uniformly keeps its level when the observed assignment is one of them (Ritzwoller, Romano
    and Shaikh, "Randomization Inference: Theory and Applications", arXiv 2406.09521v2, Remark 2.1, with the
    p-value of their equation (5)); drawn without it, the count can be zero and the test then rejects at every
    level. The p-value is therefore at least ``1 / n_perm``.

    Groups of three take their own lottery's assignments in the patterns' place (:mod:`.one_of_three`): every one of
    the ``3^K`` up to ``one_of_three.EXACT_GROUPS`` groups. The two standard errors carry over. They read only the
    groups' contrasts and weights, and the leave-one-out variance is at least the estimate's in expectation for any
    contrasts drawn independently across groups."""
    d, w = _pair_did_contrasts(recs)
    k = d.size
    wsum = w.sum()
    wn = w / wsum if wsum > 0 else np.full(k, 1.0 / k)
    att = float(wn @ d)

    coef = wn * d
    obs = abs(float(coef.sum()))
    if _of_three(recs):
        J, exact = _three.assignments(k, rng=rng, draws=DRAWN_SIGN_PATTERNS)
        A = _three.sums(_part_levels(recs)[1], wn, J)
        null_abs, slack = np.abs(A), 1e-9 * float(np.abs(coef).sum())      # relative: the draw run counts itself
        inv_lo, inv_hi = _interval_from(A, _three.kept(wn, J), att, alpha)
    else:
        signs, exact = _patterns_with_identity(k, rng=rng)
        null_abs, slack = np.abs(signs @ coef), 1e-12
        inv_lo, inv_hi = _inverted_interval(d, wn, signs, alpha)
    n_perm = int(null_abs.size)
    p_perm = float((null_abs >= obs - slack).sum() / n_perm)

    n_eff = float(1.0 / np.sum(wn ** 2))
    if k > 1:
        se = float(np.sqrt(np.sum(wn ** 2 * (d - att) ** 2) * k / (k - 1)))
        se_loo = float(np.sqrt(_loo_variance(d, wn)))
        df = k - 1
        tcrit = float(_t.ppf(1.0 - alpha / 2.0, df))
        ci_lower, ci_upper = att - tcrit * se_loo, att + tcrit * se_loo
    else:
        se, se_loo, df = float("nan"), float("nan"), 0
        ci_lower, ci_upper = float("nan"), float("nan")
    if n_eff < FEW_EFFECTIVE_PAIRS * (1.0 - 1e-9):      # 1 / sum wn^2 rounds below K at K equal weights
        warnings.warn(
            f"PANGEO: {str(level)!r} has {n_eff:.1f} effective pairs (1 / sum of squared weights), fewer than "
            f"{FEW_EFFECTIVE_PAIRS}; the t interval (ci_lower, ci_upper) may under-cover there. The interval from "
            "inverting the sign-flip test (ci_lower_inverted, ci_upper_inverted) is exact at any number of pairs "
            "when the effect is the same in every pair.", PangeoFewPairsWarning, stacklevel=3)

    return RandomizationInference(
        level=str(level), att=att, se_pair=se, ci_lower=ci_lower,
        ci_upper=ci_upper, p_permutation=p_perm, n_pairs=int(k), df=int(df),
        exact=bool(exact), n_perm=n_perm, ci_lower_inverted=inv_lo,
        ci_upper_inverted=inv_hi, se_loo=se_loo, n_effective=n_eff,
    )


def _adid_flip_inference(MT: np.ndarray, MC: np.ndarray, wn: np.ndarray, signs: np.ndarray, n_pre: int,
                         augment: bool, trend: bool, alpha: float, extra: Optional[np.ndarray] = None) -> AdidFlip:
    """The sign-flip test whose statistic is the ADID estimate, and the interval from inverting it.

    ``MT`` and ``MC`` are the pairs' treated and control half paths ``(K, T)``, ``wn`` their weights, fixed before
    the coins, and ``signs`` the patterns ``(B, K)``: ``+1`` keeps a pair's assignment, ``-1`` swaps its halves.
    Under the hypothesis that every pair's effect is theta, theta sits on the treated halves' post-period values,
    and every coin outcome is equally likely; the test refits the ADID under each pattern and compares the estimates'
    distances from theta, so it has its nominal size for any design fixed before the coins (Ritzwoller, Romano and
    Shaikh, arXiv 2406.09521v2, Theorem 2.1; with drawn patterns, Remark 2.1, the identity among them).

    Closed form (CLAUDE.md invariant 8). The pre-period does not depend on theta, so neither does pattern s's fit,
    and its estimate is linear: ``att_s(theta) = a_s + b_s theta`` with ``b_s = -u_s + (1 - u_s) c_s``, where
    ``u_s`` is the weight share of pairs kept and ``c_s`` the fit's control coefficient (1 for plain DiD). The
    pattern counts when ``(a_s + b_s theta)^2 >= (att - theta)^2``, a quadratic in theta whose roots bound where it
    counts: between them when ``|b_s| < 1``, outside them when ``|b_s| > 1``. At ``theta = att`` the inequality
    reads ``(a_s + b_s att)^2 >= 0``, so the estimate is always accepted; the accepted set ``{count > alpha B}``
    comes from sorting the roots, and need not be one interval when some ``|b_s| > 1``.

    ``extra``, ``(T, q)``, holds further regressors of every refit. They must be the same whichever halves are
    treated; the fit stays one that reads theta only through the post-period, so the closed form is unchanged.
    """
    MT = np.asarray(MT, dtype=float)
    MC = np.asarray(MC, dtype=float)
    wn = np.asarray(wn, dtype=float)
    signs = np.asarray(signs, dtype=float)
    keep = np.vstack([np.ones(signs.shape[1], dtype=bool), signs > 0])        # row 0: the observed assignment
    WT, WC = keep * wn, (~keep) * wn
    YT, YC = WT @ MT + WC @ MC, WT @ MC + WC @ MT                            # (B + 1, T)
    return _refit_inference(YT, YC, WT[1:].sum(axis=1), 1.0, n_pre, augment, trend, alpha, extra)


def _adid_three_inference(parts: np.ndarray, wn: np.ndarray, J: np.ndarray, n_pre: int, augment: bool, trend: bool,
                          alpha: float) -> AdidFlip:
    """:func:`_adid_flip_inference` for groups of three: the ADID refitted under every assignment in ``J``
    (:func:`.one_of_three.assignments`). ``parts``, ``(K, 3, T)``, holds each group's supergeo paths, the treated one
    first. Under an assignment the treated path averages the supergeos it treats and the control path each group's
    other two. An effect theta on a supergeo that was treated then reaches the control path through half of its group's
    weight, so ``b_s = -u_s + (1 - u_s) c_s / 2``."""
    parts = np.asarray(parts, dtype=float)
    wn = np.asarray(wn, dtype=float)
    T = parts.shape[2]
    J = np.vstack([np.zeros((1, J.shape[1]), dtype=J.dtype), J])              # row 0: the assignment that was run
    hot = np.stack([J == j for j in range(3)], axis=2) * wn[:, None]          # (B + 1, K, 3)
    flat = parts.reshape(-1, T)
    YT = hot.reshape(len(J), -1) @ flat
    YC = (wn[:, None] - hot).reshape(len(J), -1) @ flat / 2.0
    return _refit_inference(YT, YC, _three.treated_share(wn, J[1:]), 0.5, n_pre, augment, trend, alpha, None)


def _refit_inference(YT: np.ndarray, YC: np.ndarray, u: np.ndarray, spill: float, n_pre: int, augment: bool,
                     trend: bool, alpha: float, extra: Optional[np.ndarray]) -> AdidFlip:
    """The refits and their inversion for :func:`_adid_flip_inference`: ``YT`` and ``YC`` hold the treated and control
    paths under the assignment that was run (row 0) and under each assignment tested, ``u`` the weight share of groups
    each of those keeps, and ``spill`` the share of a group's weight its treated half or supergeo has on the control
    path once another takes its place (1 in a pair, 1/2 in a group of three): ``b_s = -u_s + (1 - u_s) spill c_s``."""
    T = YT.shape[1]
    X = _design_matrix(YC, T, augment, trend, extra)
    y = YT if augment else YT - YC
    Q, R = np.linalg.qr(X[:, :n_pre, :])
    beta = np.linalg.solve(R, np.einsum("ptk,pt->pk", Q, y[:, :n_pre])[..., None])[..., 0]
    a_all = (y[:, n_pre:] - np.einsum("ptk,pk->pt", X[:, n_pre:, :], beta)).mean(axis=1)
    att, a = float(a_all[0]), a_all[1:]
    c = beta[1:, 1] if augment else np.ones(a.size)
    b = -u + (1.0 - u) * spill * c
    n = a.size
    p_value = float(np.mean(np.abs(a) >= abs(att) - 1e-9 * (1.0 + abs(att))))

    qa, qb, qc = b * b - 1.0, 2.0 * (a * b + att), a * a - att * att
    lo, hi, is_interval, pts = _accepted_set(qa, qb, qc, alpha, b * b + 1.0, 2.0 * (np.abs(a * b) + abs(att)),
                                             a * a + att * att)
    return AdidFlip(att, p_value, lo, hi, is_interval, pts)


def _accepted_set(qa: np.ndarray, qb: np.ndarray, qc: np.ndarray, alpha: float, sa: np.ndarray, sb: np.ndarray,
                  sc: np.ndarray):
    """The thetas where more than ``alpha`` of the patterns count, pattern s counting where
    ``qa_s theta^2 + qb_s theta + qc_s >= 0``: ``(lo, hi, is_interval, breakpoints)``.

    Each pattern counts between its roots (``qa < 0``), outside them (``qa > 0``: two rays, or the whole line when
    there are none), on a ray (``qa = 0``), or everywhere or nowhere (``qa = qb = 0``). The count is a step function
    whose steps sit at the roots, so it is read off the sorted roots exactly: on each open piece between consecutive
    roots and at each root (CLAUDE.md invariant 8). ``lo`` and ``hi`` are the outermost accepted points, infinite
    where the set reaches infinity, and nan when no theta is accepted; ``is_interval`` says whether the accepted set
    is one interval. ``sa``, ``sb`` and ``sc`` are the sizes of the terms each coefficient is the difference of: a
    coefficient within 1e-12 of its terms is zero, so the classification does not depend on the data's units.
    """
    n = qa.size
    los, his = [], []
    lin = np.abs(qa) <= 1e-12 * sa
    flat = lin & (np.abs(qb) <= 1e-12 * sb)
    always = flat & (qc >= -1e-12 * sc)
    up, down = lin & ~flat & (qb > 0), lin & ~flat & (qb < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = -qc / qb
        root = np.sqrt(np.maximum(qb * qb - 4.0 * qa * qc, 0.0))
        r1, r2 = (-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)
    lo_r, hi_r = np.minimum(r1, r2), np.maximum(r1, r2)
    disc = qb * qb - 4.0 * qa * qc
    concave = ~lin & (qa < 0) & (disc >= 0)
    convex = ~lin & (qa > 0)
    whole = always | (convex & (disc < 0))
    los += [np.full(int(whole.sum()), -np.inf), cut[up], np.full(int(down.sum()), -np.inf), lo_r[concave]]
    his += [np.full(int(whole.sum()), np.inf), np.full(int(up.sum()), np.inf), cut[down], hi_r[concave]]
    split = convex & (disc >= 0)                                             # two rays
    los += [np.full(int(split.sum()), -np.inf), hi_r[split]]
    his += [lo_r[split], np.full(int(split.sum()), np.inf)]
    los, his = np.sort(np.concatenate(los)), np.sort(np.concatenate(his))
    pts = np.unique(np.concatenate([los[np.isfinite(los)], his[np.isfinite(his)]]))

    def count(x):
        return np.searchsorted(los, x, side="right") - np.searchsorted(his, x, side="left")

    need = alpha * n
    if pts.size == 0:                        # no roots: the count is the same everywhere
        if count(np.array([0.0]))[0] > need:
            return -np.inf, np.inf, True, pts
        return float("nan"), float("nan"), True, pts
    mids = np.concatenate([[pts[0] - 1.0], 0.5 * (pts[1:] + pts[:-1]), [pts[-1] + 1.0]])
    seg_ok, pt_ok = count(mids) > need, count(pts) > need
    pieces = []
    for i in range(pts.size + 1):
        lo_i = -np.inf if i == 0 else pts[i - 1]
        hi_i = np.inf if i == pts.size else pts[i]
        if seg_ok[i]:
            pieces.append([lo_i, hi_i])
        if i < pts.size and pt_ok[i]:
            pieces.append([pts[i], pts[i]])
    merged = []
    for lo_i, hi_i in pieces:
        if merged and lo_i <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi_i)
        else:
            merged.append([lo_i, hi_i])
    if not merged:                           # pragma: no cover - the callers' estimate counts in every pattern
        return float("nan"), float("nan"), True, pts
    return float(merged[0][0]), float(merged[-1][1]), len(merged) == 1, pts


def _ratio_inference(level, dY: np.ndarray, dS: np.ndarray, wn: np.ndarray, signs: np.ndarray, alpha: float,
                     *, exact: bool = True) -> RatioInference:
    """The incremental return on ad spend and the ratios the sign-flip test does not reject.

    With ``A = sum wn dY``, ``C = sum wn dS`` and, under pattern s, ``A_s = sum wn s dY`` and ``C_s = sum wn s dS``,
    the test of theta counts pattern s when ``|A_s - theta C_s| >= |A - theta C|``, that is when
    ``(C_s^2 - C^2) theta^2 - 2 (A_s C_s - A C) theta + A_s^2 - A^2 >= 0``. Sorting the roots gives the accepted set
    in closed form (:func:`_accepted_set`; CLAUDE.md invariant 8). At ``theta = A / C`` every pattern counts, so the
    estimate is always inside. Far from it the theta^2 terms decide, so the set reaches infinity when more than
    ``alpha`` of the patterns have ``|C_s| >= |C|``; and a pattern with ``|C_s| > |C|`` counts on two rays, so the
    set can have a hole. No source covers the ratio (PANGEO_ROADMAP.md, phase 5f, item 5); the test is the exact
    sign-flip test applied to the adjusted contrasts, which needs only that the coins are fair and the weights
    fixed before them.
    """
    dY = np.asarray(dY, dtype=float)
    dS = np.asarray(dS, dtype=float)
    wn = np.asarray(wn, dtype=float)
    signs = np.asarray(signs, dtype=float)
    return _ratio_from(level, wn * dY, wn * dS, float(wn @ dY), float(wn @ dS), signs @ (wn * dY), signs @ (wn * dS),
                       alpha, exact=exact)


def _ratio_from(level, wY: np.ndarray, wS: np.ndarray, A: float, C: float, As: np.ndarray, Cs: np.ndarray,
                alpha: float, *, exact: bool) -> RatioInference:
    """:func:`_ratio_inference` from the assignments' sums: ``A`` and ``C`` under the one that was run, ``As`` and
    ``Cs`` under each one tested. ``wY`` and ``wS`` are the terms ``A`` and ``C`` add up."""
    scale_c = float(np.abs(wS).sum())
    iroas = A / C if abs(C) > 1e-12 * max(scale_c, 1e-300) else float("nan")
    p_value = float(np.mean(np.abs(As) >= abs(A) - 1e-9 * (1.0 + float(np.abs(wY).sum()))))
    qa, qb, qc = Cs * Cs - C * C, -2.0 * (As * Cs - A * C), As * As - A * A
    lo, hi, is_interval, pts = _accepted_set(qa, qb, qc, alpha, Cs * Cs + C * C, 2.0 * (np.abs(As * Cs) + abs(A * C)),
                                             As * As + A * A)
    return RatioInference(level=str(level), iroas=float(iroas), incremental_response=A, incremental_spend=C,
                          ci_lower=lo, ci_upper=hi, bounded=bool(np.isfinite(lo) and np.isfinite(hi)),
                          is_interval=bool(is_interval), p_value=p_value, n_perm=int(As.size),
                          exact=bool(exact), breakpoints=pts)


def _three_ratio(level, dY: np.ndarray, dS: np.ndarray, wn: np.ndarray, alpha: float, *, rng) -> RatioInference:
    """:func:`_ratio_inference` for groups of three: ``dY`` and ``dS``, ``(K, 3)``, hold the change of every supergeo's
    response and spend, the treated one first. At the true return theta, ``dY - theta dS`` is the change each supergeo
    would have shown whoever was treated, so its contrast under every assignment is as likely as the one observed."""
    J, exact = _three.assignments(wn.size, rng=rng, draws=DRAWN_SIGN_PATTERNS)
    wY, wS = wn * _three.contrasts(dY)[:, 0], wn * _three.contrasts(dS)[:, 0]
    return _ratio_from(level, wY, wS, float(wY.sum()), float(wS.sum()), _three.sums(dY, wn, J), _three.sums(dS, wn, J),
                       alpha, exact=exact)


def _level_ratio(level, recs, dS: np.ndarray, alpha: float, *, rng) -> RatioInference:
    """One level's return on ad spend with its test, from the pairs' spend contrasts ``dS``, or from the changes of a
    group of three's supergeos (:func:`_spend_contrasts`)."""
    dY, w = _pair_did_contrasts(recs)
    if _of_three(recs):
        return _three_ratio(level, _part_levels(recs)[1], dS, _shares(w), alpha, rng=rng)
    signs, exact = _patterns_with_identity(w.size, rng=rng)
    return _ratio_inference(level, dY, dS, _shares(w), signs, alpha, exact=exact)


def _as_lift(r: RatioInference) -> LiftInference:
    """A :class:`RatioInference` computed on ``(d, c)``, under the lift's names."""
    return LiftInference(level=r.level, lift=r.iroas, incremental_response=r.incremental_response,
                         counterfactual_response=r.incremental_spend, ci_lower=r.ci_lower, ci_upper=r.ci_upper,
                         bounded=r.bounded, is_interval=r.is_interval, p_value=r.p_value, n_perm=r.n_perm,
                         exact=r.exact, breakpoints=r.breakpoints)


def _lift_inference(level, d: np.ndarray, c: np.ndarray, wn: np.ndarray, signs: np.ndarray, alpha: float,
                    *, exact: bool = True) -> LiftInference:
    """The lift ``sum wn d / sum wn c`` and the lifts the sign-flip test does not reject.

    Under a lift ``theta`` every pair's ``d_k - theta c_k`` is ``(1 + theta) d0_k``, which the coin negates
    (:class:`LiftInference`), so this is :func:`_ratio_inference` with the counterfactual responses ``c`` in the
    place of the spend contrasts: the same quadratic per pattern, the same closed-form set. The p-value is the
    ratio's at zero, which depends on ``d`` alone.
    """
    return _as_lift(_ratio_inference(level, d, c, wn, signs, alpha, exact=exact))


def _level_lift(level, recs, alpha: float, *, rng) -> LiftInference:
    """One level's lift with its test.

    For groups of three the lift is a return too, on a spend made of the response. Let supergeo j of a group have
    pre-period mean ``q_j`` and change ``x_j``, supergeo 0 the treated one, and let a lift theta multiply the treated
    supergeo's post-period mean ``m`` by ``1 + theta``, so ``x_0 = (1 + theta) m - q_0``. Put ``S_0 = q_0`` and
    ``S_j = -x_j`` for the other two. At the true lift ``x_j - theta S_j`` is then ``1 + theta`` times the change
    supergeo j shows when nobody is treated, for all three supergeos, so its contrasts are equally likely under every
    assignment; and the contrast of ``S`` is ``q_0 + (x_1 + x_2) / 2``, the treated supergeo's counterfactual."""
    d, w = _pair_did_contrasts(recs)
    if _of_three(recs):
        pre, change = _part_levels(recs)
        spend = np.column_stack([pre[:, 0], -change[:, 1:]])
        return _as_lift(_three_ratio(level, change, spend, _shares(w), alpha, rng=rng))
    signs, exact = _patterns_with_identity(w.size, rng=rng)
    return _lift_inference(level, d, _counterfactual_responses(recs), _shares(w), signs, alpha, exact=exact)


def _trimmed_inference(level, dY: np.ndarray, dS: np.ndarray, wn: np.ndarray, alpha: float, *,
                       trim_rate: Optional[float], max_trim_rate: float, rule: str,
                       lift: bool = False) -> TrimmedMatchFit:
    """Trimmed Match (Chen and Au 2022) on one level's pairs, at level ``1 - alpha``.

    Pair k enters as Y_k = wn_k dY_k and X_k = wn_k dS_k, the contrasts of :func:`_ratio_inference` with the weight
    applied to both. A coin flip negates dY_k and dS_k together and leaves wn_k alone, so the residual
    Y_k - theta X_k is symmetric about zero at the true iROAS under the paper's Assumptions 0 and 1 (Proposition 2).
    The contrasts are differences-in-differences, not the paper's post-period differences; the argument is the same,
    since the pre-period part is fixed before the coin and flips with it. With no trimming the estimate is
    sum wn dY / sum wn dS, the ratio's. A failure names the level it happened at.

    With ``lift``, ``dS`` holds the counterfactual responses ``c_k`` and the estimate is the lift: a coin flip
    negates ``d_k - theta c_k`` at the true lift (:class:`LiftInference`), which is the symmetry Proposition 2
    needs. A failure then also names the lift.
    """
    try:
        return fit_trimmed_match(wn * dY, wn * dS, level=1.0 - alpha, trim_rate=trim_rate,
                                 max_trim_rate=max_trim_rate, rule=rule)
    except (MlsynthDataError, MlsynthConfigError) as exc:
        what = "Trimmed Match on the lift" if lift else "Trimmed Match"
        raise type(exc)(f"{what} at level {level!r}: {exc}") from exc


def _strata_effects(labels, dY: np.ndarray, dS: np.ndarray, w: np.ndarray, alpha: float, *, rng,
                    pooled: Optional[TrimmedMatchFit], trim_rate: Optional[float], max_trim_rate: float,
                    rule: str, lift: bool = False) -> StrataEffects:
    """The ratio on each stratum's pairs and, given the pooled (program) Trimmed Match fit, Trimmed Match on them,
    each stratum's signed-rank test at the pooled estimate, and the national return (:func:`.combine_strata`).

    ``labels``, ``dY``, ``dS`` and ``w`` are the program's pairs in program order: stratum label, response and spend
    contrasts, and weight. A stratum's pairs enter with their weights normalised within the stratum, which moves
    neither the ratio nor Trimmed Match (both are unchanged by one common rescaling of every pair). Its spend share
    is ``sum_{k in r} w_k dS_k / sum_k w_k dS_k``. A stratum Trimmed Match refuses is warned about and recorded in
    ``unfit``, and leaves the national return unreported. With ``lift``, ``dS`` holds the counterfactual
    responses and the failures name the lift (:func:`_strata_lift`).
    """
    strata = list(dict.fromkeys(labels))
    total = float(w @ dS)
    n_pairs, share, ratio, fits, se, wil, unfit = {}, {}, {}, {}, {}, {}, {}
    for s in strata:
        k = np.array([i for i, lab in enumerate(labels) if lab == s])
        ws = w[k] / w[k].sum() if w[k].sum() > 0 else np.full(k.size, 1.0 / k.size)
        name = f"stratum={s}"
        signs, exact = _patterns_with_identity(k.size, rng=rng)
        ratio[s] = _ratio_inference(name, dY[k], dS[k], ws, signs, alpha, exact=exact)
        n_pairs[s] = int(k.size)
        share[s] = float(w[k] @ dS[k]) / total if total != 0.0 else float("nan")
        if pooled is None:
            continue
        wil[s] = _wilcoxon(ws * dY[k] - pooled.estimate * ws * dS[k])
        try:
            fits[s] = _trimmed_inference(name, dY[k], dS[k], ws, alpha, trim_rate=trim_rate,
                                         max_trim_rate=max_trim_rate, rule=rule, lift=lift)
        except (MlsynthDataError, MlsynthConfigError) as exc:
            unfit[s] = str(exc)
            national_name = "national lift" if lift else "national return"
            warnings.warn(f"PANGEO: no Trimmed Match fit in stratum {s!r} ({exc}); the {national_name} built from "
                          "the strata is not reported.", PangeoStrataWarning, stacklevel=2)
            continue
        se[s] = stratum_std_error(fits[s])
    national = None
    if pooled is not None and not unfit:
        national = combine_strata([share[s] for s in strata], [fits[s].estimate for s in strata],
                                  [se[s] for s in strata], [stratum_df(fits[s]) for s in strata], 1.0 - alpha)
    return StrataEffects(strata=strata, n_pairs=n_pairs, spend_share=share, ratio=ratio, trimmed=fits,
                         std_error=se, wilcoxon_p=wil, unfit=unfit, national=national)


def _strata_lift(labels, d: np.ndarray, c: np.ndarray, w: np.ndarray, alpha: float, *, rng,
                 pooled: Optional[TrimmedMatchFit], trim_rate: Optional[float], max_trim_rate: float,
                 rule: str) -> StrataLift:
    """The lift on each stratum's pairs and, given the pooled (program) Trimmed Match fit on the lift, Trimmed Match
    on them, each stratum's signed-rank test at the pooled lift, and the national lift.

    :func:`_strata_effects` on ``(d, c)``: the counterfactual responses take the place of the spend contrasts, so a
    stratum's share is ``sum_{k in r} w_k c_k / sum_k w_k c_k``, the shares add the strata's lifts up to the
    program's, and the national lift is ``sum_r s_r lift_r`` with the interval of :func:`.combine_strata`.
    """
    e = _strata_effects(labels, d, c, w, alpha, rng=rng, pooled=pooled, trim_rate=trim_rate,
                        max_trim_rate=max_trim_rate, rule=rule, lift=True)
    n = e.national
    national = None if n is None else NationalLift(lift=n.iroas, std_error=n.std_error, df=n.df,
                                                   ci_lower=n.ci_lower, ci_upper=n.ci_upper, level=n.level)
    return StrataLift(strata=e.strata, n_pairs=e.n_pairs, response_share=e.spend_share,
                      ratio={s: _as_lift(r) for s, r in e.ratio.items()}, trimmed=e.trimmed,
                      std_error=e.std_error, wilcoxon_p=e.wilcoxon_p, unfit=e.unfit, national=national)


def _spend_contrasts(arm_design, pos, S_pre, S_post, weights):
    """Per pair: the within-pair difference-in-differences of spend, treated half minus control half, post mean
    minus pre mean, each half aggregated as the outcome is (``_pair_records``). Per group of three, the change of each
    supergeo's spend, the treated one first: a row of three."""
    out = []
    for p in arm_design.pairs:
        if p.controls is not None:
            out.append([float(_wavg(S_post, i, weights).mean() - _wavg(S_pre, i, weights).mean())
                        for i in ([pos[u] for u in side] for side in (p.treatment, *p.controls))])
            continue
        t_idx = [pos[u] for u in p.treatment]
        c_idx = [pos[u] for u in p.control]
        dt = float(_wavg(S_post, t_idx, weights).mean() - _wavg(S_pre, t_idx, weights).mean())
        dc = float(_wavg(S_post, c_idx, weights).mean() - _wavg(S_pre, c_idx, weights).mean())
        out.append(dt - dc)
    return np.asarray(out)


def _aggregate(level, recs, alpha, augment, trend, *, rng, extra=None) -> AttEstimate:
    w, MT, MC = _stack(recs)
    n_pre = recs[0]["YT_pre"].size
    n_post = recs[0]["YT_post"].size
    YT = w @ MT                              # pair-weighted aggregates (weights fixed before the coins)
    YC = w @ MC

    r = _adid(YT, YC, n_pre, n_post, augment, trend, alpha, extra)
    if _of_three(recs):
        J, exact = _three.assignments(w.size, rng=rng, draws=DRAWN_SIGN_PATTERNS)
        parts = np.stack([np.hstack([r["parts_pre"], r["parts_post"]]) for r in recs])
        flip, n_perm = _adid_three_inference(parts, w, J, n_pre, augment, trend, alpha), len(J)
    else:
        signs, exact = _patterns_with_identity(w.size, rng=rng)
        flip, n_perm = _adid_flip_inference(MT, MC, w, signs, n_pre, augment, trend, alpha, extra), len(signs)
    baseline = r["baseline"]                 # mean post-period counterfactual
    # A percent of the size of the level: an effect keeps its sign and the interval its order on an outcome whose
    # level is negative (power._percent takes the same form for the MDE).
    pct = (lambda x: x / abs(baseline) * 100.0) if abs(baseline) > 1e-12 \
        else (lambda x: float("nan"))
    return AttEstimate(
        level=level, att=r["att"], att_pct=pct(r["att"]), baseline=baseline,
        se=r["se"], ci_lower=flip.ci_lower, ci_upper=flip.ci_upper,
        ci_lower_pct=pct(flip.ci_lower), ci_upper_pct=pct(flip.ci_upper),
        p_value=flip.p_value, n_post=int(n_post), scale=r["scale"],
        observed=YT, counterfactual=r["counterfactual"],
        n_perm=int(n_perm), exact=bool(exact), ci_is_interval=bool(flip.is_interval),
        control=YC, pair_weights=w,
    )


def build_effect_report(effects: "PangeoEffects"):
    """Map the realized program-level ATT to a standard ``EffectResult``.

    Resolves a PANGEO :class:`DesignResult` to the observational report family:
    the program Augmented-DiD ATT, its counterfactual/gap path, and the CI are
    packed into the standardized sub-models so ``report`` satisfies the same
    flat read-contract (``att``, ``counterfactual``, ``gap``, ``att_ci``) as any
    effect estimator. The richer per-pair / design-based numbers stay on
    :attr:`PangeoResults.effects`.
    """
    from ...config_models import (
        BaseEstimatorResults, EffectsResults, InferenceResults,
        TimeSeriesResults,
    )

    p = effects.program
    observed = np.asarray(p.observed, dtype=float)
    counterfactual = np.asarray(p.counterfactual, dtype=float)
    gap = observed - counterfactual
    return BaseEstimatorResults(
        effects=EffectsResults(
            att=p.att, att_percent=p.att_pct, att_std_err=p.se,
            additional_effects={"scale_delta2": p.scale},
        ),
        time_series=TimeSeriesResults(
            observed_outcome=observed, counterfactual_outcome=counterfactual,
            estimated_gap=gap, intervention_time=int(observed.size - p.n_post),
        ),
        inference=InferenceResults(
            p_value=p.p_value, ci_lower=p.ci_lower, ci_upper=p.ci_upper,
            standard_error=p.se, confidence_level=1.0 - effects.alpha,
            method="Augmented DiD prediction-variance (Li & Van den Bulte "
                   "2022); design-based permutation on .randomization",
        ),
    )


def compute_pangeo_effects(
    results, inputs, Y_post: np.ndarray, *, alpha: float = 0.05,
    augment: bool = True, trend: bool = False,
    spend: Optional["tuple[np.ndarray, np.ndarray]"] = None,
    trimmed_match: bool = False,
    trim_rate: Optional[float] = None,
    max_trim_rate: float = 0.25,
    trim_rule: str = "paper",
    adjusted: Optional[AdjustedOutcome] = None,
) -> PangeoEffects:
    """Augmented-DiD ATT (Li & Van den Bulte 2022) for a design scored on
    post outcomes, at the program and arm levels.

    Parameters
    ----------
    results : PangeoResults
        The frozen design (pairs + assignment) built on the pre-period. The time-based test reads its noise from
        ``results.held_out_designs``.
    inputs : PangeoInputs
        Pre-period inputs (supplies unit order and population weights).
    Y_post : np.ndarray
        Post-period outcomes, shape ``(N, T_post)``, rows aligned with
        ``inputs.unit_names``.
    alpha : float
        Significance level for the CIs / p-values.
    augment : bool
        Free augmentation coefficient ``delta_2`` on the control aggregate
        (the *augmented* DiD). ``False`` forces ``delta_2 = 1`` (plain DiD).
    trend : bool
        Add a linear time trend to the regression (module docstring). Off by default, as published.
    spend : (np.ndarray, np.ndarray), optional
        Pre- and post-period spend, shapes ``(N, T_pre)`` and ``(N, T_post)``,
        rows aligned with ``inputs.unit_names``. When given, the incremental
        return on ad spend is reported per level (``PangeoEffects.ratio``).
    trimmed_match : bool
        Also report Trimmed Match per level: on the lift (``PangeoEffects.trimmed_lift``) and, with ``spend``, on
        the iROAS (``PangeoEffects.trimmed``).
    trim_rate, max_trim_rate, trim_rule
        Trimmed Match's fixed trim rate (None chooses it per level), the largest rate the choice considers, and
        ``"paper"`` or ``"reference"`` (:func:`.trimmed_match.fit_trimmed_match`).
    adjusted : AdjustedOutcome, optional
        The outcome adjusted for time-varying covariates (:func:`.covariate_effects.adjust_for_covariates`). Every
        number is then read on it in the outcome's place, its regressors enter each augmented DiD, and what it did
        is reported on ``PangeoEffects.covariate_adjustment``. Spend is read as it is.

    Raises
    ------
    MlsynthEstimationError
        With ``adjusted``: the pre-period has fewer periods than the augmented DiD has coefficients.
    """
    pos = {u: i for i, u in enumerate(inputs.unit_names)}
    weights = inputs.weights
    n_post = int(Y_post.shape[1])

    Y_pre, extra, plain = None, None, None
    if adjusted is not None:
        plain = {arm: _pair_records(d, pos, Y_post, weights) for arm, d in results.arm_designs.items()}
        Y_post, Y_pre, extra = adjusted.Y_post, adjusted.Y_pre, adjusted.regressors
        k = 1 + int(augment) + int(trend) + (0 if extra is None else extra.shape[1])
        if Y_pre.shape[1] < k:
            raise MlsynthEstimationError(
                f"PANGEO: the pre-period has {Y_pre.shape[1]} periods and the augmented DiD {k} coefficients (a "
                f"constant{', the control aggregate' if augment else ''}{', a trend' if trend else ''} and "
                f"{k - 1 - int(augment) - int(trend)} covariate means). Set adjust_mean_regressor=False, adjust "
                "for fewer covariates, or use a longer pre-period.")
    of_three = any(p.controls is not None for d in results.arm_designs.values() for p in d.pairs)
    if of_three:
        Y_pre = np.asarray(inputs.Y, dtype=float)
    by_arm = {arm: _pair_records(d, pos, Y_post, weights, Y_pre)
              for arm, d in results.arm_designs.items()}
    all_recs = [r for recs in by_arm.values() for r in recs]

    pair_att: Dict[Any, List[float]] = {}
    for arm, recs in by_arm.items():
        _, MT, MC = _stack(recs)
        pair_att[arm] = _adid_att_batch(
            MT, MC, recs[0]["YT_pre"].size, augment, trend, extra).tolist()

    flips = np.random.default_rng(1)        # the ADID test's drawn patterns past 14 pairs (seeded)
    program = _aggregate("program", all_recs, alpha, augment, trend, rng=flips, extra=extra)
    arms = {arm: _aggregate(str(arm), recs, alpha, augment, trend, rng=flips, extra=extra)
            for arm, recs in by_arm.items()}

    # Design-based (randomization) companion inference. Deterministic: exact
    # sign enumeration for small pair counts, else a fixed-seed Monte Carlo.
    rng = np.random.default_rng(0)
    randomization = {"program": _randomization_inference(
        "program", all_recs, alpha, rng=rng)}
    for arm, recs in by_arm.items():
        randomization[str(arm)] = _randomization_inference(
            str(arm), recs, alpha, rng=rng)

    # The same contrasts against the pairs' own movement over held-out runs as long as the experiment.
    time_based: Dict[str, TimeBasedInference] = {}
    sensitivity: Dict[str, DriftSensitivity] = {}
    # The pairs are those the held-out weeks judged, which did not read them: the returned design's own gaps over weeks
    # it was made on understate the noise (:mod:`.refit`).
    judged = results.held_out_designs
    judged_recs = {arm: _pair_records(d, pos, Y_post, weights, Y_pre) for arm, d in judged.items()}
    for level, arms_in in [("program", list(judged)), *((str(arm), [arm]) for arm in judged)]:
        gaps, n_held_out = held_out_gaps([p for arm in arms_in for p in judged[arm].pairs])
        recs = [r for arm in arms_in for r in judged_recs[arm]]
        if adjusted is not None:             # the adjusted pairs' own movement
            gaps = np.vstack([r["YT_pre"] - r["YC_pre"] for r in recs])
        shares, att = np.array([r["weight"] for r in recs]), randomization[level].att
        time_based[level] = time_based_inference(level, att, window_noise(gaps, shares, n_held_out, n_post), alpha=alpha)
        sensitivity[level] = drift_sensitivity(level, att, gaps, shares, n_held_out, n_post)

    # The lift: the treated halves' response over their counterfactual, on the same pairs as everything above.
    lift: Dict[str, LiftInference] = {}
    trimmed_lift: Dict[str, TrimmedMatchFit] = {}
    lift_rng = np.random.default_rng(4)      # the lift's drawn patterns past 14 pairs (seeded)
    for level, recs in [("program", all_recs)] + [(str(arm), recs) for arm, recs in by_arm.items()]:
        d, w = _pair_did_contrasts(recs)
        c = _counterfactual_responses(recs)
        wn = _shares(w)
        lift[level] = _level_lift(level, recs, alpha, rng=lift_rng)
        if trimmed_match:
            trimmed_lift[level] = _trimmed_inference(level, d, c, wn, alpha, trim_rate=trim_rate,
                                                     max_trim_rate=max_trim_rate, rule=trim_rule, lift=True)
    labels = [p.stratum for d_ in results.arm_designs.values() for p in d_.pairs]
    stratified = any(lab is not None for lab in labels)
    strata_lift: Optional[StrataLift] = None
    if stratified:
        d, w = _pair_did_contrasts(all_recs)
        strata_lift = _strata_lift(labels, d, _counterfactual_responses(all_recs), w, alpha,
                                   rng=np.random.default_rng(5), pooled=trimmed_lift.get("program"),
                                   trim_rate=trim_rate, max_trim_rate=max_trim_rate, rule=trim_rule)

    ratio: Dict[str, RatioInference] = {}
    trimmed: Dict[str, TrimmedMatchFit] = {}
    strata: Optional[StrataEffects] = None
    if spend is not None:
        S_pre, S_post = (np.asarray(x, dtype=float) for x in spend)
        dS_by = {arm: _spend_contrasts(d, pos, S_pre, S_post, weights) for arm, d in results.arm_designs.items()}
        levels = [("program", all_recs, np.concatenate([dS_by[a] for a in by_arm]))] + \
            [(str(arm), recs, dS_by[arm]) for arm, recs in by_arm.items()]
        ratio_rng = np.random.default_rng(2)  # the ratio's drawn patterns past 14 pairs (seeded)
        for level, recs, dS in levels:
            dY, w = _pair_did_contrasts(recs)
            wn = _shares(w)
            ratio[level] = _level_ratio(level, recs, dS, alpha, rng=ratio_rng)
            if trimmed_match:
                trimmed[level] = _trimmed_inference(level, dY, dS, wn, alpha, trim_rate=trim_rate,
                                                    max_trim_rate=max_trim_rate, rule=trim_rule)
        if stratified:
            dY, w = _pair_did_contrasts(all_recs)
            strata = _strata_effects(labels, dY, levels[0][2], w, alpha, rng=np.random.default_rng(3),
                                     pooled=trimmed.get("program"), trim_rate=trim_rate,
                                     max_trim_rate=max_trim_rate, rule=trim_rule)

    report = None
    metadata_adjust: Dict[str, Any] = {}
    if adjusted is not None:
        taken = {"program": [r for recs in plain.values() for r in recs], **{str(a): recs for a, recs in plain.items()}}
        report = replace(adjusted.report, mean_adjustment={
            level: float(_weighted_contrast(recs) - randomization[level].att) for level, recs in taken.items()})
        metadata_adjust = {"adjust_covariates": list(report.covariates),
                           "adjust_mean_regressors": list(report.mean_regressors)}

    return PangeoEffects(
        covariate_adjustment=report,
        ratio=ratio,
        trimmed=trimmed,
        strata=strata,
        lift=lift,
        trimmed_lift=trimmed_lift,
        strata_lift=strata_lift,
        program=program, arms=arms, pair_att=pair_att, n_post=n_post,
        weighted=weights is not None, alpha=alpha,
        metadata={
            "estimator": "Augmented DiD (Li & Van den Bulte 2022); "
                         "supergeo aggregate per level, each pair weighted by its markets' "
                         "total weight (fixed before the coins)",
            "inference": ("permutation test on the ADID estimate (refitted for every "
                          "assignment of one supergeo in three) for the p-value and "
                          "interval; the time-series prediction-variance SE reported "
                          "beside it; plus the within-group contrasts' permutation "
                          "p-value, inverted interval and leave-one-out SE (see "
                          ".randomization)" if of_three else
                          "sign-flip test on the ADID estimate (refitted per "
                          "coin flip) for the p-value and interval; the time-series "
                          "prediction-variance SE reported beside it; plus the "
                          "within-pair contrasts' sign-flip p-value, inverted "
                          "interval and leave-one-out SE (see .randomization)"),
            "augment": augment, "trend": trend, **metadata_adjust,
        },
        randomization=randomization,
        time_based=time_based, sensitivity=sensitivity,
    )
