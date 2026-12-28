"""Program- and arm-level power / MDE analysis for a PANGEO design.

Once a PANGEO design is frozen, the minimum detectable effect (MDE) after
``X`` post-treatment periods is a closed-form function of the *pre-period
parallelism the design achieved*. Each pair's noise below is the gap
residual the design minimises, measured on the held-out window. The two
are the same quantity only up to the pair weights: the design sums the
pairs' costs unweighted, while the program variance weights each pair by
the square of its share of the level's weight.

For a supergeo pair the no-effect gap
:math:`g_t = \\bar Y^T_t - \\bar Y^C_t` sits on its parallel-trends line
:math:`\\delta_p = \\overline{g}_{\\text{pre}}`; its per-period residual
variance is

.. math::

   \\sigma_p^2 = \\text{ss\\_res}_p / (T_0 - 1)
   \\qquad (\\text{ss\\_res}_p = \\text{pair.gap\\_variance}),

the noise an ``X``-period difference-in-differences ATT must overcome. The
estimator :math:`\\hat\\tau_p = \\overline{g}_{\\text{post}} - \\delta_p`
has variance

.. math::

   \\operatorname{Var}(\\hat\\tau_p)
   = \\sigma_p^2\\,\\big[f(X,\\rho) + f(T_0,\\rho)\\big],

where :math:`f(n,\\rho) = \\operatorname{Var}(\\text{mean of } n
\\text{ serially-correlated periods})/\\sigma^2` is the variance-inflation
factor of an AR(1) process. Consecutive weeks are correlated, so ``X`` post
weeks are worth far fewer than ``X`` independent draws -- the trap a naive
i.i.d. power calculation falls into. :math:`\\rho` is estimated from the
pooled pre-period gap residuals of the chosen pairs.

The **program** ATT is the weighted average of the pair ATTs, each pair
weighted by the total ``weight_col`` value of all its markets, both halves (its
market count without one), as in the effects; its MDE is the headline number a
program owner reports. Per-arm curves are
also returned. Pairs are treated as independent across the program, so the
arm count multiplies the effective sample size -- which is *why* pooling to
the program level detects far smaller effects than any one small arm could.
Cross-pair common shocks within an arm are ignored (a mild optimism; a
placebo-in-time engine would absorb them).

The MDE is the effect at which the test PANGEO reports after the experiment,
the sign-flip test of no effect (``effects._randomization_inference``),
rejects with probability ``power_target``. With every coin pattern enumerated
(up to ``effects.EXACT_SIGN_PATTERNS`` pairs) that test's p-value is at least
:math:`2/2^K` at a level of :math:`K` pairs, so the level's ``power_model``
takes one of three forms (:func:`_flip_regime`):

- ``"undetectable"`` when :math:`\\alpha 2^K < 2`: the test never rejects, and
  every MDE is infinite;
- ``"same_sign"`` when :math:`2 \\le \\alpha 2^K < 4`: the test rejects exactly
  when every pair's contrast has one sign, so on independent Gaussian
  contrasts with standard deviations :math:`\\mathrm{sd}_k` its power at an
  effect :math:`\\tau` is
  :math:`\\prod_k \\Phi(\\tau/\\mathrm{sd}_k) + \\prod_k \\Phi(-\\tau/\\mathrm{sd}_k)`, and
  the MDE is the root of that power at ``power_target``
  (:func:`_same_sign_power`);
- ``"t"`` otherwise: :math:`t_{K-1,1-\\alpha/2} + t_{K-1,\\text{power}}` standard
  errors.

Past that many pairs the test's patterns are the observed assignment and
``effects.DRAWN_SIGN_PATTERNS - 1`` drawn ones, so its p-value is at least one
over their number: the form is ``"undetectable"`` when :math:`\\alpha` times
that number is below 1 (a level under 0.00005) and ``"t"`` otherwise.

The two closed forms are exact under the Gaussian model of the pairs' noise.
The third is an approximation, measured against the test itself
(benchmarks/studies/supergeo/power_flip.py; PANGEO_ROADMAP.md, phase 5): on
Gaussian contrasts with equal weights it is within 5% of the test's own
multiplier from 7 pairs and within 1.5% from 10, and on held-out windows of a
real design within 4% at the median from 7 to 45 pairs. The normal multiplier
:math:`z_{1-\\alpha/2} + z_{\\text{power}}` overstates the test's power at few
pairs: at the normal MDE the test's median power on those windows was 0.51 at
6 pairs, 0.66 at 7, 0.73 at 10, 0.77 at 14 and 0.78 at 20. With unequal
weights the test's multiplier depends on how each pair's noise scales with its
weight, which the t form does not see: on Gaussian contrasts it fell below the
normal multiplier when every pair had the same noise, and rose to about the
:math:`t_{n_{\\text{eff}}-1}` quantiles when each pair's noise variance was
inversely proportional to its weight.

A design of groups of three (``supergeos_per_group=3``) treats one supergeo of
each group, and its test lists :math:`3^K` assignments that have no mirror
images (:mod:`.one_of_three`). Its p-value is at least :math:`1/3^K`, so the
form is ``"undetectable"`` below :math:`\\alpha 3^K = 1` and ``"t"`` from there,
with :math:`2K - 2` degrees of freedom in place of :math:`K - 1`
(:func:`_t_df`).

Given a budget, each MDE is also stated as a minimum detectable incremental
return on ad spend (iROAS; PANGEO_ROADMAP.md, phase 5). The reported return
is :math:`\\sum_k w_k d^{Y}_k / \\sum_k w_k d^{S}_k` (``effects._ratio_inference``),
each pair's contrasts weighted means over its halves' markets. A budget
:math:`B` spent over the ``X`` post periods on the treated markets in
proportion to their aggregation weight (equally without ``weight_col``)
makes the denominator a constant of the frozen design,

.. math::

   C = \\frac{B\\,g}{X}, \\qquad
   g = \\frac{\\sum_k w_k \\big(\\sum_{m\\in T_k}\\omega_m^2 / \\sum_{m\\in T_k}\\omega_m\\big)}
            {\\sum_{m\\in T}\\omega_m},

with :math:`T_k` pair :math:`k`'s treated markets and :math:`T` every treated
market of the program, so each arm is charged its share of the one budget.
A common return :math:`\\theta` moves every pair's outcome contrast by
:math:`\\theta` times its spend contrast, so the estimate's error is the
numerator's noise over :math:`C`, and the minimum detectable return is the
MDE of the numerator over :math:`C`. The ratio's test at zero is the
sign-flip test of the outcome contrasts (``effects._ratio_inference``), so the
minimum detectable return takes the level's ``power_model`` too; in the
same-sign form a common return moves pair :math:`k`'s outcome contrast by its
spend contrast, proportional to its treated half's spend share :math:`s_k`, so
the numerator :math:`N` reaches pair :math:`k` as
:math:`N s_k / \\sum_j w_j s_j`. The numerator's contrasts are plain
difference-in-differences whatever the ATT's model (``att_augment``,
``att_trend``), so its MDE takes each pair's plain difference-in-differences
residual on the held-out window (``SupergeoPair.ratio_resid``) and the serial
correlation pooled from those residuals, in the variance above; the ATT's MDE
keeps the ATT model's residuals. This is the closed form
:math:`\\operatorname{Var}(\\widehat\\theta)=\\sum_k D_k^2/B^2` of Chen,
Doudchenko, Jiang, Stein and Ying (2023), arXiv:2301.12044v1, section 2,
eq. (3), p. 8, under a common return and a fixed budget (their Assumptions 1
to 3), in this estimator's units. :math:`g` is ``spend_per_budget`` on each
curve.

Trimmed Match has no closed form for its variance. With ``power_simulations``
its error is measured by simulation on the same held-out residuals
(:mod:`.trimmed_power`) and attached to each point as ``MDEPoint.trimmed``, on
the scale of ``ratio_se``. Its test is the one the analysis reports, Trimmed
Match's interval at level :math:`1-\\alpha`, which rejects when it excludes
zero; its minimum detectable effect is the least common effect at which the
simulated intervals exclude zero in ``power_target`` of the windows and draws,
and its minimum detectable return is that effect over the same denominator
:math:`C`.

Each point also carries a minimum detectable effect that does not come from the
coins (``MDEPoint.time_based``, :mod:`.time_based`). It takes its noise and its
degrees of freedom from runs of held-out periods as long as the experiment, so
it is finite at any number of pairs, and it assumes the experiment's periods
are no noisier than those. It changes none of the numbers above, and the
automatic choice of Q does not read it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, t as tdist

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import one_of_three as _three
from .effects import DRAWN_SIGN_PATTERNS, EXACT_SIGN_PATTERNS
from .structures import PangeoInSampleNoiseWarning
from .time_based import TimeBasedMDE, held_out_gaps, time_based_mde, window_noise


@dataclass(frozen=True)
class TrimmedMatchPower:
    """Trimmed Match's error at one horizon and level, by simulation on the held-out window (:mod:`.trimmed_power`).

    Attributes
    ----------
    windows : int
        Runs of ``post_periods`` consecutive held-out periods simulated, ``n_B - X + 1`` for a held-out window of
        ``n_B`` periods; 0 when the window is shorter than the horizon or the level has no pairs.
    draws : int
        Coin patterns simulated on each window: all ``2^K`` of the level's ``K`` pairs when there are no more than
        ``power_simulations`` of them (``exact``), else that many drawn. 0 when nothing was simulated: fewer than
        two pairs, or no window.
    exact : bool
        True when every coin pattern was simulated once, so the root mean squares are exact over the coins.
    rmse : float
        Root mean square of Trimmed Match's error over every window and draw, on the scale of
        ``MDEPoint.ratio_se``: the error of the iROAS times the denominator ``budget * spend_per_budget / X``.
    rmse_median : float
        The median of the windows' root mean square errors.
    rmse_max : float
        The largest of the windows' root mean square errors.
    ratio_rmse : float
        The ratio's root mean square error over the same windows, exact over the coins: the ratio is Trimmed Match
        with no trimming, and its error on window ``j`` is ``sum_k w_k A_k d_kj``, whose mean square over the coins
        is ``sum_k w_k^2 d_kj^2``. Defined for a single pair.
    mde_iroas : float
        Trimmed Match's minimum detectable return at the analysis's budget, ``mde_absolute * X / (budget *
        spend_per_budget)``; ``nan`` without a budget, infinite where ``mde_absolute`` is.
    mde_absolute : float
        The minimum detectable effect of the test the analysis reports, Trimmed Match's interval at level
        ``1 - alpha``, on the scale of ``rmse``: the least common effect at which at least ``power_target`` of the
        windows and draws give an interval that excludes zero, approached from above where it is not attained.
        Infinite when no effect does, as when the interval is the whole line in too many draws (few pairs of unequal
        spend). ``nan`` when nothing was simulated.
    null_rejection_rate : float
        The share of the windows and draws whose interval excludes zero with no effect: the test's rejection rate
        under the null, which ``alpha`` names and the trim chosen from the data can raise. ``nan`` when nothing was
        simulated.
    """

    windows: int
    draws: int
    exact: bool
    rmse: float
    rmse_median: float
    rmse_max: float
    ratio_rmse: float
    mde_iroas: float = float("nan")
    mde_absolute: float = float("nan")
    null_rejection_rate: float = float("nan")


@dataclass(frozen=True)
class MDEPoint:
    """Minimum detectable effect at one post-period horizon.

    Attributes
    ----------
    post_periods : int
        Number of post-treatment periods (``X``) assumed.
    mde_absolute : float
        MDE on the per-unit outcome scale, ``multiplier * se``; infinite when
        the level's test cannot reject (``PowerCurve.power_model`` is
        ``"undetectable"``).
    mde_pct : float
        MDE as a percentage of the size of the baseline outcome level, ``100 mde_absolute / |baseline|``: not
        negative on an outcome whose level is.
    se : float
        Standard error of the ``X``-period ATT under the design.
    mde_iroas : float
        Minimum detectable incremental return on ad spend at the power
        analysis's budget, ``ratio_mde_absolute * X / (budget *
        spend_per_budget)``; ``nan`` without a budget.
    ratio_se : float
        Standard error of the reported return's numerator, the pairs'
        weighted plain difference-in-differences contrast of the outcome,
        from the plain difference-in-differences residuals on the held-out
        window (``SupergeoPair.ratio_resid``). Equal to ``se`` when the ATT is
        plain difference-in-differences without a trend.
    ratio_mde_absolute : float
        That numerator's MDE on the outcome scale, ``ratio_multiplier *
        ratio_se``.
    trimmed : TrimmedMatchPower or None
        Trimmed Match's error and minimum detectable return at this horizon,
        by simulation; ``None`` unless the analysis was given
        ``power_simulations``.
    multiplier : float
        Standard errors in the MDE: the effect at which the reported
        sign-flip test reaches the target power, over ``se``, in the form the
        level's ``power_model`` names (module docstring); infinite when the
        test cannot reject.
    ratio_multiplier : float
        The same for the ratio's numerator, over ``ratio_se``. Equal to
        ``multiplier`` in the ``"t"`` form, which depends on the pair count
        alone.
    pair_sd : tuple of float
        Each pair's contrast standard deviation at this horizon, in the
        level's pair order: the noise the same-sign form is computed from.
        ``se`` is the root of their squares' sum weighted by the squared pair
        weights.
    contributing_pairs : float
        How many pairs carry the variance of the level's estimate, counted
        before the coins (:func:`_contributing_pairs`):
        ``(sum_k (w_k sd_k)^2)^2 / sum_k (w_k sd_k)^4`` over the pair weights
        and ``pair_sd``. It is ``n_pairs`` when every pair contributes
        equally and near 1 when one pair carries the variance; ``nan`` for a
        level without noise. The inverted sign-flip interval is exact for a
        constant effect at any count. When effects vary across pairs it can
        under-cover their weighted average, mostly at small counts: in
        simulation the share of designs covering below 0.93 at a nominal
        0.95 was 0.40 under 1.5 contributing pairs, 0.26 at 1.5 to 2, 0.22
        at 2 to 2.5, 0.17 at 2.5 to 3, 0.11 at 3 to 4, 0.06 at 4 to 6 and
        0.02 at 6 or more (docs/pangeo.rst, "Inference";
        benchmarks/studies/supergeo/inference_signflip_warning.py).
    time_based : TimeBasedMDE or None
        The minimum detectable effect of the time-based test
        (:mod:`.time_based`), finite at any number of pairs, under the
        assumption that the experiment's periods are no noisier than the
        held-out ones; ``None`` for a level with no treated market.
    """

    post_periods: int
    mde_absolute: float
    mde_pct: float
    se: float
    mde_iroas: float = float("nan")
    ratio_se: float = float("nan")
    ratio_mde_absolute: float = float("nan")
    trimmed: Optional[TrimmedMatchPower] = None
    multiplier: float = float("nan")
    ratio_multiplier: float = float("nan")
    pair_sd: Tuple[float, ...] = ()
    contributing_pairs: float = float("nan")
    time_based: Optional[TimeBasedMDE] = None


@dataclass(frozen=True)
class PowerCurve:
    """MDE-vs-horizon curve at one aggregation level (program or arm).

    Attributes
    ----------
    level : str
        ``"program"`` or an arm label.
    baseline : float
        Treated-group baseline outcome level; ``mde_pct`` is a percent of its size.
    n_treated : int
        Number of treated geos contributing.
    n_pairs : int
        Number of supergeo pairs contributing.
    points : list of MDEPoint
        One entry per post-period horizon.
    spend_per_budget : float
        The level's spend contrast per unit of budget per post period,
        :math:`g` of the module docstring: a budget ``B`` spent over ``X``
        periods gives the reported return the denominator ``B g / X``.
        ``nan`` for a level with no treated market.
    power_model : str
        The form of the reported test's power at the level's ``n_pairs`` and
        the analysis's ``alpha`` (module docstring, :func:`_flip_regime`):
        ``"undetectable"`` (the test cannot reject, and every MDE is
        infinite), ``"same_sign"`` (the closed form over the pairs' noise) or
        ``"t"`` (t quantiles with ``n_pairs - 1`` degrees of freedom, or
        ``2 n_pairs - 2`` in a design of groups of three: :func:`_t_df`).
    supergeos_per_group : int
        2 for pairs, 3 for groups of three.
    """

    level: str
    baseline: float
    n_treated: int
    n_pairs: int
    points: List[MDEPoint]
    spend_per_budget: float = float("nan")
    power_model: str = "t"
    supergeos_per_group: int = 2

    def mde_pct_by_horizon(self) -> Dict[int, float]:
        """``{post_periods: mde_pct}`` for quick lookup."""
        return {pt.post_periods: pt.mde_pct for pt in self.points}


@dataclass(frozen=True)
class PangeoPower:
    """Power / MDE analysis attached to :class:`PangeoResults`.

    Attributes
    ----------
    program : PowerCurve
        Headline program-level MDE curve (pooled across all arms).
    arms : dict
        ``{arm_label: PowerCurve}`` -- per-arm MDE curves.
    alpha : float
        Two-sided significance level assumed.
    power_target : float
        Target power the MDEs are computed at (default 0.80).
    post_periods : list of int
        Horizons evaluated.
    serial_correlation : float
        Pooled lag-1 (AR(1)) autocorrelation of the gap residuals used to
        inflate the variance for serial dependence.
    ratio_serial_correlation : float
        The same, pooled from the plain difference-in-differences residuals
        behind ``MDEPoint.ratio_se``.
    budget : float or None
        The budget the minimum detectable returns (``MDEPoint.mde_iroas``)
        are stated at: the total change in spend over the post periods,
        across every treated market of the program; ``None`` without one.
    metadata : dict
        ``"multiplier"``: the normal multiplier ``z_{1-alpha/2} + z_power``,
        for comparison (the ATT's and the ratio's minimum detectable effects
        take each point's ``multiplier`` and ``ratio_multiplier``, and Trimmed
        Match's is that of its simulated interval); ``"variance_model"``: the
        variance model, in words.
    """

    program: PowerCurve
    arms: Dict[Any, PowerCurve]
    alpha: float
    power_target: float
    post_periods: List[int]
    serial_correlation: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    budget: Optional[float] = None
    ratio_serial_correlation: float = float("nan")

    def summary(self) -> pd.DataFrame:
        """Tidy table of MDE (% of baseline) by horizon: program + each arm, the program's contributing pairs
        (``MDEPoint.contributing_pairs``), the time-based MDE of each level
        (``MDEPoint.time_based``), and the minimum detectable return on spend beside each when the
        analysis has a budget. With the Trimmed Match simulation, the program's
        simulated root mean square error, minimum detectable effect and rejection rate with no effect and, with a
        budget, each level's Trimmed Match minimum detectable return."""
        trimmed = self._simulated()
        data: Dict[str, Any] = {
            "post_periods": list(self.post_periods),
            "program_mde_pct": [pt.mde_pct for pt in self.program.points],
            "program_mde_abs": [pt.mde_absolute for pt in self.program.points],
            "program_se": [pt.se for pt in self.program.points],
            "program_contributing_pairs": [pt.contributing_pairs for pt in self.program.points],
            "program_time_based_mde_pct": [_time_based_pct(pt) for pt in self.program.points],
            "program_time_based_mde_abs": [float("nan") if pt.time_based is None else pt.time_based.mde_absolute
                                           for pt in self.program.points],
        }
        if trimmed:
            data["program_trimmed_rmse"] = [pt.trimmed.rmse for pt in self.program.points]
            data["program_trimmed_mde_abs"] = [pt.trimmed.mde_absolute for pt in self.program.points]
            data["program_trimmed_null_rejection_rate"] = [
                pt.trimmed.null_rejection_rate for pt in self.program.points]
        if self.budget is not None:
            data["program_mde_iroas"] = [pt.mde_iroas for pt in self.program.points]
            if trimmed:
                data["program_trimmed_mde_iroas"] = [pt.trimmed.mde_iroas for pt in self.program.points]
        for arm, curve in self.arms.items():
            data[f"arm_{arm}_mde_pct"] = [pt.mde_pct for pt in curve.points]
            data[f"arm_{arm}_time_based_mde_pct"] = [_time_based_pct(pt) for pt in curve.points]
            if self.budget is not None:
                data[f"arm_{arm}_mde_iroas"] = [pt.mde_iroas for pt in curve.points]
                if trimmed:
                    data[f"arm_{arm}_trimmed_mde_iroas"] = [pt.trimmed.mde_iroas for pt in curve.points]
        return pd.DataFrame(data).set_index("post_periods")

    def _simulated(self) -> bool:
        """Whether every point carries the Trimmed Match simulation."""
        return all(pt.trimmed is not None for c in (self.program, *self.arms.values()) for pt in c.points)

    def budget_for_iroas(self, iroas: float, post_periods: int, level: str = "program",
                         estimator: str = "ratio") -> float:
        """The budget at which ``iroas`` is the minimum detectable return at horizon ``post_periods``: for the
        ratio, ``ratio_mde_absolute * X / (iroas * spend_per_budget)``; for Trimmed Match (``estimator="trimmed"``),
        the same with the simulated ``trimmed.mde_absolute`` in place of ``ratio_mde_absolute``. It needs no budget
        on the analysis; ``nan`` for a horizon not evaluated, a level with no treated market, or a Trimmed Match
        test the simulation could not measure; infinite where the test detects no effect (for the ratio,
        ``power_model`` ``"undetectable"``; for Trimmed Match, an infinite ``trimmed.mde_absolute``), since no budget
        makes it detect a return.

        Raises
        ------
        MlsynthConfigError
            If ``iroas`` is not finite and positive, ``estimator`` is not ``"ratio"`` or ``"trimmed"``, or
            ``estimator="trimmed"`` on an analysis without the simulation (``power_simulations``).
        """
        iroas = float(iroas)
        if not (np.isfinite(iroas) and iroas > 0.0):
            raise MlsynthConfigError(f"PANGEO power: iroas must be finite and positive, not {iroas!r}.")
        if estimator not in ("ratio", "trimmed"):
            raise MlsynthConfigError(f"PANGEO power: estimator must be 'ratio' or 'trimmed', not {estimator!r}.")
        if estimator == "trimmed" and not self._simulated():
            raise MlsynthConfigError(
                "PANGEO power: the Trimmed Match budget needs the simulation; set power_simulations (e.g. 200).")
        curve = self.program if level == "program" else self.arms[level]
        pt = next((p for p in curve.points if p.post_periods == post_periods), None)
        if pt is None:
            return float("nan")
        mde = pt.ratio_mde_absolute if estimator == "ratio" else pt.trimmed.mde_absolute
        return float(mde * pt.post_periods / (iroas * curve.spend_per_budget))

    def power_for_effect(
        self, effect_pct: float, post_periods: int, level: str = "program",
    ) -> float:
        """Power to detect a ``effect_pct`` % effect at horizon ``post_periods``.

        The power of the reported sign-flip test in the level's
        ``power_model`` (:func:`_flip_power`): 0 when the test cannot reject,
        the same-sign closed form over the point's ``pair_sd``, or the
        shifted t with :func:`_t_df` degrees of freedom. ``nan`` for a
        horizon not evaluated or a point without noise.
        """
        curve = self.program if level == "program" else self.arms[level]
        pt = next((p for p in curve.points if p.post_periods == post_periods),
                  None)
        if pt is None or not pt.se > 0:
            return float("nan")
        effect_abs = abs(effect_pct) / 100.0 * abs(curve.baseline)     # a percent of the level's size (_percent)
        return _flip_power(effect_abs, curve.n_pairs, self.alpha, pt.pair_sd, pt.se, curve.supergeos_per_group)


def _time_based_pct(pt: MDEPoint) -> float:
    """The point's time-based MDE as a percentage of baseline, ``nan`` for a level with no treated market."""
    return float("nan") if pt.time_based is None else pt.time_based.mde_pct


def _contributing_pairs(w: np.ndarray, sd: np.ndarray) -> float:
    """The pairs that carry the variance of ``sum_k w_k d_k``: ``(sum_k v_k^2)^2 / sum_k v_k^4`` with
    ``v_k = w_k sd_k``, the inverse Herfindahl index of the pairs' shares ``v_k^2 / sum_j v_j^2`` of that variance.
    Between 1 and the number of pairs with noise, unchanged by rescaling ``w`` or ``sd`` and by reordering the pairs;
    ``nan`` when no pair has noise. ``v`` is divided by its largest entry first, so neither power overflows or
    underflows.

    Raises
    ------
    MlsynthDataError
        If ``w`` and ``sd`` differ in length, or either holds a negative or non-finite value.
    """
    w = np.asarray(w, dtype=float)
    sd = np.asarray(sd, dtype=float)
    if w.shape != sd.shape:
        raise MlsynthDataError(f"PANGEO contributing pairs: {w.size} weights for {sd.size} pair noises.")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(sd)) and np.all(w >= 0.0) and np.all(sd >= 0.0)):
        raise MlsynthDataError("PANGEO contributing pairs: weights and pair noises must be finite and non-negative.")
    v = w * sd
    top = float(v.max()) if v.size else 0.0
    if not top > 0.0:
        return float("nan")
    v2 = (v / top) ** 2
    return float(v2.sum() ** 2 / np.sum(v2 ** 2))


def _flip_regime(n_pairs: int, alpha: float, supergeos: int = 2) -> str:
    """The form of the reported sign-flip test's power at ``n_pairs`` pairs and level ``alpha``.

    With every pattern enumerated (``n_pairs <= EXACT_SIGN_PATTERNS``) the test rejects when at most
    ``floor(alpha 2^K)`` of the ``2^K`` patterns reach the observed statistic ``|sum_k w_k d_k|``
    (``effects._inverted_interval``). Patterns come with their mirror images, which reach the same value, and the
    observed assignment and its mirror always reach it, so the count is even and at least 2. Below
    ``floor(alpha 2^K) = 2`` the test never rejects (``"undetectable"``). Below 4 it rejects exactly when the count
    is 2, which is when every contrast ``d_k`` has one sign (``"same_sign"``): then any other pattern flips some but
    not all of the terms ``w_k d_k``, which share a sign, and lowers the absolute sum; and with both signs present,
    the pattern that makes every term positive and its mirror reach past the observed sum. Otherwise the form is
    ``"t"``.

    Past the enumeration limit the patterns are the observed assignment and ``DRAWN_SIGN_PATTERNS - 1`` drawn ones
    (``effects._patterns_with_identity``), so the count is at least 1 and the test rejects when it is at most
    ``floor(alpha DRAWN_SIGN_PATTERNS)``: below 1 it never rejects (``"undetectable"``), and otherwise the form is
    ``"t"``.

    With ``supergeos=3``, one supergeo of each group is treated and the assignments number ``3^K``
    (:mod:`.one_of_three`). They have no mirror images, so the observed one is the only one sure to reach its own
    statistic: the test can reject as soon as ``floor(alpha 3^K) = 1``, from three groups up at 5%, and the form is
    ``"t"`` from there.
    """
    if supergeos == 3:
        draws = 3 ** n_pairs if n_pairs <= _three.EXACT_GROUPS else DRAWN_SIGN_PATTERNS
        return "t" if int(np.floor(alpha * draws)) >= 1 else "undetectable"
    if n_pairs > EXACT_SIGN_PATTERNS:
        return "t" if int(np.floor(alpha * DRAWN_SIGN_PATTERNS)) >= 1 else "undetectable"
    m = int(np.floor(alpha * 2 ** n_pairs))
    if m < 2:
        return "undetectable"
    return "same_sign" if m < 4 else "t"


def _t_df(n_pairs: int, supergeos: int) -> int:
    """Degrees of freedom of the ``"t"`` form: ``K - 1`` for pairs, ``2K - 2`` for groups of three, whose test reads
    two contrasts a group. The second is a fit to the test's own power, not a theorem. At a level of 5% and a power
    of 80%, over 3 to 20 groups of equal weight, the test needs 0.99 to 1.08 times the effect this form gives, and
    0.88 to 1.10 times with uneven weights and supergeos of one and two markets
    (benchmarks/studies/supergeo/power_one_of_three.py, whose log has other levels and powers)."""
    return 2 * n_pairs - 2 if supergeos == 3 else n_pairs - 1


def _same_sign_power(tau: float, sd: Sequence[float]) -> float:
    """``prod_k Phi(tau / sd_k) + prod_k Phi(-tau / sd_k)``: the chance that every pair's contrast has one sign.

    The power of the sign-flip test in its same-sign form (:func:`_flip_regime`) when pair ``k``'s contrast is
    Gaussian with mean ``tau`` and standard deviation ``sd_k``, independently across pairs. A pair with
    ``sd_k = 0`` has contrast ``tau`` exactly, of the sign of ``tau``; at ``tau = 0`` its contrast is zero, every
    pattern reaches the observed statistic with that pair flipped as well, and the test cannot reject.
    """
    sd = np.asarray(sd, dtype=float)
    tau = float(tau)
    noisy = sd > 0
    z = tau / np.where(noisy, sd, 1.0)
    up = np.where(noisy, norm.cdf(z), float(tau > 0))
    down = np.where(noisy, norm.cdf(-z), float(tau < 0))
    return float(np.prod(up) + np.prod(down))


def _flip_multiplier(n_pairs: int, alpha: float, power: float, sd: Sequence[float], se: float,
                     supergeos: int = 2) -> float:
    """Standard errors in the MDE of the reported sign-flip test: the effect at which its power is ``power``, over
    ``se``, in the form :func:`_flip_regime` gives.

    ``"undetectable"``: infinite. ``"t"``: ``t_{K-1}(1 - alpha/2) + t_{K-1}(power)``. ``"same_sign"``: the root of
    :func:`_same_sign_power` at ``power`` over the pairs' standard deviations ``sd``, solved in units of ``se`` so
    the multiplier does not depend on the scale. The power rises with ``|tau|``: its derivative is
    ``sum_k phi(tau/sd_k)/sd_k (prod_{j != k} Phi(tau/sd_j) - prod_{j != k} Phi(-tau/sd_j)) >= 0`` for ``tau >= 0``.
    So the root is unique, and ``2 max_k sd_k Phi^{-1}(power^(1/K))`` brackets it, where the first product alone
    exceeds ``power``. Zero when the test's size ``2 / 2^K`` already reaches ``power``, or no pair has noise.
    Groups of three (``supergeos=3``) take ``2K - 2`` degrees of freedom in the ``"t"`` form (:func:`_t_df`).
    """
    model = _flip_regime(n_pairs, alpha, supergeos)
    if model == "undetectable":
        return float("inf")
    if model == "t":
        df = _t_df(n_pairs, supergeos)
        return float(tdist.ppf(1.0 - alpha / 2.0, df) + tdist.ppf(power, df))
    if not se > 0:
        return 0.0
    rel = np.asarray(sd, dtype=float) / se
    if _same_sign_power(0.0, rel) >= power:
        return 0.0
    hi = 2.0 * float(np.max(rel)) * float(norm.ppf(power ** (1.0 / n_pairs)))
    return float(brentq(lambda m: _same_sign_power(m, rel) - power, 0.0, hi, xtol=1e-13))


def _flip_power(tau: float, n_pairs: int, alpha: float, sd: Sequence[float], se: float,
                supergeos: int = 2) -> float:
    """The reported sign-flip test's power at an effect ``tau``, in the form :func:`_flip_regime` gives: 0 when it
    cannot reject, :func:`_same_sign_power` over the pairs' ``sd``, or ``F(tau/se - q) + F(-tau/se - q)`` with
    ``F`` the t distribution with :func:`_t_df` degrees of freedom and ``q`` its ``1 - alpha/2`` quantile. ``se`` is
    positive."""
    model = _flip_regime(n_pairs, alpha, supergeos)
    if model == "undetectable":
        return 0.0
    if model == "same_sign":
        return _same_sign_power(tau, sd)
    df = _t_df(n_pairs, supergeos)
    q = float(tdist.ppf(1.0 - alpha / 2.0, df))
    z = float(tau) / se
    return float(tdist.cdf(z - q, df) + tdist.cdf(-z - q, df))


def _times(multiplier: float, se: float) -> float:
    """``multiplier * se``, infinite with an infinite multiplier whatever ``se`` (``inf * 0`` is ``nan``)."""
    return float("inf") if multiplier == float("inf") else float(multiplier * se)


def _variance_inflation(n: int, rho: float) -> float:
    """``Var(mean of n serially-correlated periods) / sigma^2``.

    For an AR(1) process with lag-1 correlation ``rho`` this is
    ``(1 + 2 * sum_{k=1}^{n-1} (1 - k/n) rho^k) / n`` (``= 1/n`` when
    ``rho = 0``).
    """
    if n <= 0:
        return 0.0
    if n == 1 or abs(rho) < 1e-12:
        return 1.0 / n
    k = np.arange(1, n)
    s = float(np.sum((1.0 - k / n) * rho ** k))
    return (1.0 + 2.0 * s) / n


def _ar1_sums(r: np.ndarray) -> Tuple[float, float]:
    """One residual series' lag-1 cross product and sum of squares; ``(0, 0)`` for fewer than two periods."""
    r = np.asarray(r, dtype=float)
    if r.size < 2:
        return 0.0, 0.0
    return float(r[:-1] @ r[1:]), float(r @ r)


def _ar1_rho(num: float, den: float) -> float:
    """The pooled lag-1 autocorrelation from the summed cross products and squares, kept within +-0.99; 0 when the
    series carry no variance."""
    if den <= 1e-12:
        return 0.0
    return float(np.clip(num / den, -0.99, 0.99))


def _pooled_ar1_rho(residual_series: Sequence[np.ndarray]) -> float:
    """Pooled lag-1 autocorrelation across the pairs' gap residuals."""
    num = 0.0
    den = 0.0
    for r in residual_series:
        a, b = _ar1_sums(r)
        num += a
        den += b
    return _ar1_rho(num, den)


def _outcome_mde(w: np.ndarray, sigma2: np.ndarray, pre_factor: np.ndarray, post_factor: float, alpha: float,
                 power_target: float, supergeos: int = 2) -> Tuple[float, float, float, np.ndarray]:
    """One horizon's absolute MDE, standard error, multiplier and pair standard deviations.

    Pair ``k``'s contrast has variance ``sigma2_k (post_factor + pre_factor_k)``: its one-period noise over the
    post-period mean and the pre-period mean (:func:`_variance_inflation`). The level's standard error is
    ``sqrt(sum_k w_k^2 var_k)`` over the weight shares ``w``, and the MDE is :func:`_flip_multiplier` standard
    errors. The reported curve (:func:`_build_curve`) and the score before the coins (:func:`mde_before_coins`)
    both read it here.
    """
    var_p = sigma2 * (post_factor + pre_factor)
    var = float(np.sum(w ** 2 * var_p))
    se = float(np.sqrt(var))
    pair_sd = np.sqrt(var_p)
    mult = _flip_multiplier(int(w.size), alpha, power_target, pair_sd, se, supergeos)
    return _times(mult, se), se, mult, pair_sd


def _percent(mde_abs: float, baseline: float) -> float:
    """An absolute MDE as a percent of the size of the baseline level, ``100 mde / |baseline|``; ``nan`` at a zero
    baseline.

    An MDE is a magnitude and so is its percent, whatever the sign of the outcome's level (a net margin or a change
    on the year before sits below zero). Every rule that ranks designs by the percent reads a smaller one as a more
    sensitive design (``pipeline._select_row``). Divided by the signed level, the percent was negative on such an
    outcome and the ranking ran backwards: the automatic size took the design with the largest MDE, and the
    one-standard-error rule, whose error is a share of the score, found no design within it of the best. The
    time-based MDE takes the same form (``time_based.time_based_mde``).
    """
    return (mde_abs / abs(baseline) * 100.0) if abs(baseline) > 1e-12 else float("nan")


def _check_level(alpha: float, power_target: float) -> None:
    for name, value in (("alpha", alpha), ("power_target", power_target)):
        if not 0.0 < float(value) < 1.0:
            raise MlsynthConfigError(f"PANGEO power: {name} must lie strictly between 0 and 1, not {value!r}.")


def mde_before_coins(pairs: Sequence[Mapping[str, Any]], *, post_periods: Sequence[int], alpha: float,
                     power_target: float) -> List[Tuple[float, float]]:
    """A level's MDE at each horizon for a design before its coins are drawn: ``(mde_absolute, mde_pct)`` per
    horizon, in the order of ``post_periods``.

    The reported curve (:func:`compute_pangeo_power`) reads pair ``k``'s noise from the held-out residual of the
    half its coin treats, fitted on the other half, and its baseline from that half's level. Under the augmented
    DiD (treated regressed on control) the residual of half A on half B is not the residual of B on A, so the
    reported MDE is a function of the coins. A design is chosen before its coins: the sign-flip test's size is
    stated for a design fixed before them (``effects._adid_flip_inference``), and a choice that read the coins
    would return a different design under another seed. The score here is the same computation at each pair's
    noise averaged over its coin.

    Derivation. Pair ``k``'s coin is fair and independent of the others (``pipeline._coin_flips``). Write
    ``s_kA^2`` and ``s_kB^2`` for its one-period noise variance with half A treated and with half B treated. Given
    the coins the level's variance is ``sum_k w_k^2 s_k^2 f_k``, with ``f_k`` the horizon's inflation and ``w``
    fixed before the coins (:func:`_pair_weight`); its mean over the coins is that sum at
    ``s_k^2 = (s_kA^2 + s_kB^2) / 2``, by linearity. The serial correlation is pooled over both orientations of
    every pair, and the baseline is the mean of each pair's two halves' levels, the mean over the coin of the
    treated half's level. The multiplier is :func:`_flip_multiplier` at the square roots of the averaged pair
    variances: with seven or more pairs at ``alpha = 0.05`` it depends on the pair count alone, and at six it is
    the same-sign form at those standard deviations.

    Each of ``pairs`` is a mapping with ``resid`` (the pair's two held-out residual series, one per orientation),
    ``weight`` (finite and positive), ``baseline`` (the two halves' pre-period levels, in the order of ``resid``)
    and ``T0`` (pre-periods). The two orientations enter through sums of two terms, and a pair's two terms are
    added to each other before they are added to the other pairs', so the result is the same floats whichever
    orientation is listed first: a choice between designs with equal scores cannot turn on the coins. No pairs:
    ``nan`` at every horizon.

    Raises
    ------
    MlsynthConfigError
        If ``alpha`` or ``power_target`` is not strictly between 0 and 1.
    MlsynthDataError
        If a pair's weight is not finite and positive.
    """
    _check_level(alpha, power_target)
    post_periods = [int(X) for X in post_periods]
    if not pairs:
        return [(float("nan"), float("nan")) for _ in post_periods]
    w = np.array([float(p["weight"]) for p in pairs], dtype=float)
    if not np.all(np.isfinite(w) & (w > 0.0)):
        raise MlsynthDataError(f"PANGEO power: a pair's weight must be finite and positive; got {w.tolist()!r}.")
    w = w / w.sum()
    sigma2 = np.empty(w.size)
    baselines = np.empty(w.size)
    num = den = 0.0
    for k, p in enumerate(pairs):
        first, second = (np.asarray(r, dtype=float) for r in p["resid"])
        (n1, d1), (n2, d2) = _ar1_sums(first), _ar1_sums(second)
        num += n1 + n2
        den += d1 + d2
        sigma2[k] = (float(first @ first) / max(first.size - 1, 1)
                     + float(second @ second) / max(second.size - 1, 1)) / 2.0
        baselines[k] = (float(p["baseline"][0]) + float(p["baseline"][1])) / 2.0
    rho = _ar1_rho(num, den)
    baseline = float(w @ baselines)
    pre_factor = np.array([_variance_inflation(int(p["T0"]), rho) for p in pairs])
    out = []
    for X in post_periods:
        mde_abs = _outcome_mde(w, sigma2, pre_factor, _variance_inflation(X, rho), alpha, power_target)[0]
        out.append((float(mde_abs), float(_percent(mde_abs, baseline))))
    return out


def _build_curve(
    level: str, pairs: List[dict], post_periods: Sequence[int],
    rho: float, alpha: float, power_target: float, treated_weight: float, ratio_rho: float,
) -> PowerCurve:
    n_treated = int(sum(p["n_t"] for p in pairs))
    if n_treated == 0:
        return PowerCurve(level, float("nan"), 0, 0,
                          [MDEPoint(int(X), float("nan"), float("nan"),
                                    float("nan")) for X in post_periods],
                          power_model=_flip_regime(0, alpha))
    K = len(pairs)
    supergeos = getattr(pairs[0]["pair"], "n_supergeos", 2)      # a record without the count is a pair
    w = np.array([p["weight"] for p in pairs], dtype=float)
    w = w / w.sum()
    spend_share = np.array([p["spend_share"] for p in pairs], dtype=float)
    spend_per_budget = float(w @ spend_share) / treated_weight
    # A common return moves pair k's outcome contrast by its spend contrast, s_k / sum_j w_j s_j of the numerator.
    spend_rel = spend_share / float(w @ spend_share)
    sigma2 = np.array([p["sigma2"] for p in pairs], dtype=float)
    T0 = np.array([p["T0"] for p in pairs], dtype=float)
    baselines = np.array([p["baseline"] for p in pairs], dtype=float)
    baseline = float(w @ baselines)

    ratio_sigma2 = np.array([p["ratio_sigma2"] for p in pairs], dtype=float)
    pre_factor = np.array([_variance_inflation(int(t), rho) for t in T0])
    ratio_pre_factor = np.array([_variance_inflation(int(t), ratio_rho) for t in T0])
    gaps, n_held_out = held_out_gaps([p["pair"] for p in pairs])
    points: List[MDEPoint] = []
    for X in post_periods:
        post_factor = _variance_inflation(int(X), rho)
        mde_abs, se, mult, pair_sd = _outcome_mde(w, sigma2, pre_factor, post_factor, alpha, power_target, supergeos)
        mde_pct = _percent(mde_abs, baseline)
        ratio_var_p = ratio_sigma2 * (_variance_inflation(int(X), ratio_rho) + ratio_pre_factor)
        ratio_se = float(np.sqrt(np.sum(w ** 2 * ratio_var_p)))
        ratio_mult = _flip_multiplier(K, alpha, power_target, np.sqrt(ratio_var_p) / spend_rel, ratio_se,
                                      supergeos)
        points.append(MDEPoint(int(X), mde_abs, mde_pct, se, ratio_se=ratio_se,
                               ratio_mde_absolute=_times(ratio_mult, ratio_se), multiplier=mult,
                               ratio_multiplier=ratio_mult, pair_sd=tuple(float(v) for v in pair_sd),
                               contributing_pairs=_contributing_pairs(w, pair_sd),
                               time_based=time_based_mde(window_noise(gaps, w, n_held_out, int(X)), alpha=alpha,
                                                         power_target=power_target, baseline=baseline)))
    return PowerCurve(level, baseline, n_treated, K, points, spend_per_budget,
                      power_model=_flip_regime(K, alpha, supergeos), supergeos_per_group=supergeos)


def _spend_share(treated: Sequence[Any], unit_weights: Optional[Mapping[Any, float]]) -> float:
    """A pair's spend contrast per unit of spend per weight: the treated half's weighted mean of a spend proportional
    to each market's weight, ``sum omega^2 / sum omega`` (1 without weights)."""
    return sum(_pair_weight([u], unit_weights) ** 2 for u in treated) / _pair_weight(treated, unit_weights)


def _check_budget(budget: float) -> float:
    budget = float(budget)
    if not (np.isfinite(budget) and budget > 0.0):
        raise MlsynthConfigError(f"PANGEO power: budget must be finite and positive, not {budget!r}.")
    return budget


def _trimmed_with_budget(t: Optional[TrimmedMatchPower], post_periods: int, budget: Optional[float],
                         spend_per_budget: float) -> Optional[TrimmedMatchPower]:
    """``t`` with Trimmed Match's minimum detectable return at ``budget``, ``mde_absolute * X / (budget *
    spend_per_budget)``: ``nan`` without a budget, ``None`` for a point without the simulation."""
    if t is None:
        return None
    if budget is None:
        return replace(t, mde_iroas=float("nan"))
    return replace(t, mde_iroas=float(t.mde_absolute * post_periods / (budget * spend_per_budget)))


def power_with_budget(power: PangeoPower, budget: float) -> PangeoPower:
    """``power`` with every MDE also stated as a minimum detectable return on spend at ``budget``: the total change
    in spend over the post periods across the program's treated markets, spent in proportion to their aggregation
    weight (module docstring).

    Raises
    ------
    MlsynthConfigError
        If ``budget`` is not finite and positive.
    """
    budget = _check_budget(budget)

    def curve(c: PowerCurve) -> PowerCurve:
        points = [replace(pt, mde_iroas=float(pt.ratio_mde_absolute * pt.post_periods
                                              / (budget * c.spend_per_budget)),
                          trimmed=_trimmed_with_budget(pt.trimmed, pt.post_periods, budget, c.spend_per_budget))
                  for pt in c.points]
        return replace(c, points=points)

    return replace(power, program=curve(power.program), arms={a: curve(c) for a, c in power.arms.items()},
                   budget=budget)


def _pair_weight(units: Sequence[Any], unit_weights: Optional[Mapping[Any, float]]) -> float:
    """A pair's weight in its level: the total weight of its markets, both halves, or their count. Fixed before
    the pair's coin, as in the effects (``effects._pair_records``)."""
    if unit_weights is None:
        return float(len(units))
    total = 0.0
    for u in units:
        if u not in unit_weights:
            raise MlsynthDataError(f"PANGEO power: unit {u!r} has no aggregation weight.")
        v = float(unit_weights[u])
        if not (np.isfinite(v) and v > 0.0):
            raise MlsynthDataError(
                f"PANGEO power: unit {u!r} has aggregation weight {v!r}; weights must be finite and positive.")
        total += v
    return total


def warn_if_in_sample(pairs: Sequence[Any], fields: Sequence[str]) -> None:
    """Warn (:class:`.structures.PangeoInSampleNoiseWarning`) when a pair's ``fields`` hold no residuals from weeks its
    design did not read. A field with one residual for every pre-period is such a case: a design that held no week out
    leaves its in-sample residuals there."""
    if any(not 2 <= np.size(getattr(p, name)) < np.size(p.treatment_mean) for p in pairs for name in fields):
        warnings.warn(
            "PANGEO power: some pairs carry no residuals from weeks their design did not read, so their noise is "
            "measured on weeks it was matched on, and the minimum detectable effect comes out too small. A result's "
            "held_out_designs are the ones judged on held-out weeks, when any were held out.",
            PangeoInSampleNoiseWarning, stacklevel=3)


def compute_pangeo_power(
    arm_designs: Dict[Any, Any],
    *,
    post_periods: Optional[Sequence[int]] = None,
    alpha: float = 0.05,
    power_target: float = 0.80,
    unit_weights: Optional[Mapping[Any, float]] = None,
    budget: Optional[float] = None,
) -> PangeoPower:
    """Program- and arm-level MDE curves for a frozen PANGEO design.

    Each pair enters a level's variance with the weight the effects give it
    (``effects._pair_records``): the total ``unit_weights`` value of its
    markets, both halves, or their count when ``unit_weights`` is
    ``None``. The MDE is then the MDE of the reported ATT, including the
    population-weighted one under ``weight_col``.

    Parameters
    ----------
    arm_designs : dict
        ``{arm_label: ArmDesign}`` whose pairs carry residuals from held-out
        weeks: a result's ``held_out_designs``. ``arm_designs`` of a result
        made on every week have none, and the noise is then measured on weeks
        the design was matched on, with a ``PangeoInSampleNoiseWarning``.
    post_periods : sequence of int, optional
        Horizons to evaluate (default ``range(2, 13)`` = 2..12).
    alpha : float
        Two-sided significance level (default 0.05).
    power_target : float
        Target power (default 0.80).
    unit_weights : mapping, optional
        ``{unit: weight}`` aggregation weights (the ``weight_col`` values),
        each finite and positive. ``None`` weights every unit equally.
    budget : float, optional
        Total change in spend over the post periods across the program's
        treated markets. With it, every MDE is also stated as a minimum
        detectable return on spend (:func:`power_with_budget`).

    Raises
    ------
    MlsynthDataError
        If a treated unit has no weight, or a weight is not finite and
        positive.
    MlsynthConfigError
        If ``alpha`` or ``power_target`` is not strictly between 0 and 1, or
        ``budget`` is given and is not finite and positive.
    """
    _check_level(alpha, power_target)
    warn_if_in_sample([p for d in arm_designs.values() for p in d.pairs], ("holdout_resid", "ratio_resid"))
    if post_periods is None:
        post_periods = list(range(2, 13))
    post_periods = [int(X) for X in post_periods]
    mult = float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power_target))

    residual_series: List[np.ndarray] = []
    ratio_series: List[np.ndarray] = []
    by_arm: Dict[Any, List[dict]] = {}
    for arm, d in arm_designs.items():
        rows: List[dict] = []
        for p in d.pairs:
            T0 = int(np.asarray(p.treatment_mean).size)
            # Held-out blank-window residuals (honest, out-of-sample). Fall
            # back to the full-pre residuals, with the warning above, only if
            # no blank was reserved.
            # Each residual falls back on its own: the ratio's is plain DiD, which on the full pre-period is the
            # centred gap.
            gap = np.asarray(p.treatment_mean) - np.asarray(p.control_mean)
            resid = np.asarray(p.holdout_resid, dtype=float)
            if resid.size < 2:
                resid = gap - gap.mean()
            ratio = np.asarray(p.ratio_resid, dtype=float)
            if ratio.size < 2:
                ratio = gap - gap.mean()
            residual_series.append(resid)
            ratio_series.append(ratio)
            sigma2 = float(resid @ resid) / max(resid.size - 1, 1)
            rows.append({
                "arm": arm,
                "pair": p,
                "sigma2": sigma2,
                "ratio_sigma2": float(ratio @ ratio) / max(ratio.size - 1, 1),
                "n_t": len(p.treatment),
                "spend_share": _spend_share(list(p.treatment), unit_weights),
                "weight": _pair_weight(list(p.treatment) + list(p.control), unit_weights),
                "baseline": float(np.asarray(p.treatment_mean).mean()),
                "T0": T0,
            })
        by_arm[arm] = rows

    rho = _pooled_ar1_rho(residual_series)
    ratio_rho = _pooled_ar1_rho(ratio_series)
    all_pairs = [r for rows in by_arm.values() for r in rows]
    # The budget is the program's: it is spread over every treated market, so each level's spend contrast is over
    # the program's treated weight.
    treated_weight = sum(_pair_weight(list(p.treatment), unit_weights)
                         for d in arm_designs.values() for p in d.pairs)

    program = _build_curve("program", all_pairs, post_periods, rho, alpha, power_target, treated_weight, ratio_rho)
    arms = {arm: _build_curve(str(arm), rows, post_periods, rho, alpha, power_target, treated_weight, ratio_rho)
            for arm, rows in by_arm.items()}

    power = PangeoPower(
        program=program,
        arms=arms,
        alpha=alpha,
        power_target=power_target,
        post_periods=post_periods,
        serial_correlation=rho,
        ratio_serial_correlation=ratio_rho,
        metadata={
            "multiplier": mult,
            "variance_model": "AR(1) serial-correlation-corrected DiD; "
                              "program pooling with each pair weighted by its markets' total weight; "
                              "pairs independent across program.",
        },
    )
    return power if budget is None else power_with_budget(power, budget)
