"""PANGEO's analysis per stratum, and the national return built from the strata (roadmap phase 6b).

A stratified design keeps every supergeo pair inside one stratum, and the pairs' coins are independent, so each
stratum's pairs are an experiment of their own. With spend, :func:`.effects.compute_pangeo_effects` reports the ratio
on each stratum's pairs; with Trimmed Match also Trimmed Match (Chen and Au 2022) on them, and the national return

    theta = sum_r s_r theta_r,   s_r = X_r / sum_r X_r,

where ``X_r = sum_{k in r} w_k dS_k`` is stratum r's weighted incremental spend. For the ratio, ``sum_r s_r theta_r``
is the program's ratio exactly. For Trimmed Match it is a return of its own: each stratum's estimate trims that
stratum's outlying pairs, and the national figure weights the strata by the spend they received.

The national interval (:func:`combine_strata`) combines the strata's own intervals. Stratum r's interval inverts the
studentized trimmed mean at threshold ``c_r``, so its half-width over ``c_r`` is a standard error,
``se_r = (hi_r - lo_r) / (2 c_r)`` (:func:`stratum_std_error`). The strata are independent, so
``se = sqrt(sum_r s_r^2 se_r^2)``, and the quantile is Student t with the Welch-Satterthwaite degrees of freedom
``(sum_r v_r)^2 / sum_r (v_r^2 / df_r)``, ``v_r = s_r^2 se_r^2``, ``df_r = n_r - 2 m_r - 1`` (:func:`stratum_df`).

The interval is mlsynth's construction; no paper read for it (PANGEO_ROADMAP.md, phase 6b) gives an interval for a
spend-weighted sum of trimmed estimates across strata. The variance adds over strata because the strata's coins are
independent, and it holds the shares fixed, so the interval is conditional on the spend the design delivered. That
is this module's choice: Chen and Au's spend difference ``X_i = (S_i1 - S_i2) A_i`` moves with the coin (Table 1,
p. 6). Wang and Hansen (arXiv 2406.10473v4, section 4.2, eq. (12)) aggregate a stratified ratio estimator's
variance the same way, as the strata's variances with squared weights. Reading ``se_r`` off the inverted interval
has no source; it follows their finding (section 4.3) that a Wald interval with its variance taken at the estimate
under-covers when clusters are few, where inverting a test with the variance taken under the null does better. The
Welch-Satterthwaite degrees of freedom are given by their formula; the approximation's original papers were not
read, and are not cited.

In simulation (PANGEO_ROADMAP.md, phase 6b) this interval covered the national return at about the rate the strata's
intervals cover theirs. Two alternatives were measured and set aside: a normal interval on the reference
implementation's standard errors under-covered (0.73-0.82 at nominal 0.90), and a bootstrap of pairs within strata
covered but was about four times as wide when one pair was an outlier (2.6 against 0.6), because a resampled
outlier appears more often than the trim removes.

The lift (:class:`StrataLift`) is the same analysis with each pair's counterfactual response ``c_k`` in the place
of its spend contrast: stratum r's share is ``C_r / sum_r C_r`` with ``C_r = sum_{k in r} w_k c_k``, and the
national lift is ``sum_r s_r lift_r``, the program's lift exactly for the ratio. The interval is the same
construction, conditional on the strata's counterfactual responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .structures import TrimmedMatchFit

if TYPE_CHECKING:  # pragma: no cover - typing only; effects imports this module
    from .effects import LiftInference, RatioInference


@dataclass(frozen=True)
class NationalIroas:
    """The national return as the spend-weighted sum of the strata's Trimmed Match estimates.

    Attributes
    ----------
    iroas : float
        ``sum_r s_r theta_r``.
    std_error : float
        ``sqrt(sum_r s_r^2 se_r^2)``; infinite when a stratum's interval is unbounded.
    df : float
        Welch-Satterthwaite degrees of freedom; ``nan`` when ``std_error`` is infinite, ``inf`` when it is zero.
    ci_lower, ci_upper : float
        ``iroas -/+ t_{df} std_error`` at ``level``; the whole line when a stratum's interval is unbounded.
    level : float
        Confidence level of the interval.
    """

    iroas: float
    std_error: float
    df: float
    ci_lower: float
    ci_upper: float
    level: float


@dataclass(frozen=True)
class StrataEffects:
    """The analysis on each stratum's pairs, and the national return built from the strata.

    Attributes
    ----------
    strata : list
        Stratum labels in the order their first pair appears among the program's pairs (each arm's
        ``arm_designs[arm].pairs`` in ``arm_designs`` order). A label is the stratum column's value, or the tuple of
        values from broad to fine for several columns.
    n_pairs : dict
        ``{stratum: number of supergeo pairs}``, every arm's pairs in the stratum.
    spend_share : dict
        ``{stratum: s_r}``, the stratum's weighted incremental spend over the program's; ``nan`` when the program's
        is zero.
    ratio : dict
        ``{stratum: RatioInference}`` on the stratum's pairs, at level ``"stratum=<label>"``. ``sum_r s_r`` times
        the strata's ratios is the program's ratio.
    trimmed : dict
        ``{stratum: TrimmedMatchFit}`` on the stratum's pairs; ``trimmed_pairs`` are positions among them. Empty
        without ``trimmed_match``; a stratum whose fit was refused is in ``unfit`` instead.
    std_error : dict
        ``{stratum: se_r}``, the half-width of the stratum's interval over its critical value
        (:func:`stratum_std_error`).
    wilcoxon_p : dict
        ``{stratum: p}``, the signed-rank test of symmetry about zero of the stratum's residuals at the pooled
        (program) Trimmed Match estimate. Small where the stratum's return differs from the pooled one. Approximate,
        since the pooled estimate is estimated from these pairs too; ``None`` when every residual is zero.
    unfit : dict
        ``{stratum: reason}`` for the strata Trimmed Match refused (fewer than two pairs, no spend change, a trim
        rate past what the stratum's pairs allow). Each was also warned about (``PangeoStrataWarning``).
    national : NationalIroas or None
        The national return and its interval (:func:`combine_strata`). ``None`` without ``trimmed_match``, or when a
        stratum is in ``unfit``.
    """

    strata: List[Any]
    n_pairs: Dict[Any, int]
    spend_share: Dict[Any, float]
    ratio: Dict[Any, "RatioInference"]
    trimmed: Dict[Any, TrimmedMatchFit] = field(default_factory=dict)
    std_error: Dict[Any, float] = field(default_factory=dict)
    wilcoxon_p: Dict[Any, Optional[float]] = field(default_factory=dict)
    unfit: Dict[Any, str] = field(default_factory=dict)
    national: Optional[NationalIroas] = None

    def summary(self) -> pd.DataFrame:
        """Tidy table with a row per stratum: share, pairs, the ratio and Trimmed Match with their intervals."""
        rows = []
        for s in self.strata:
            r, f = self.ratio[s], self.trimmed.get(s)
            rows.append({
                "stratum": s, "spend_share": self.spend_share[s], "n_pairs": self.n_pairs[s],
                "ratio_iroas": r.iroas, "ratio_ci_lower": r.ci_lower, "ratio_ci_upper": r.ci_upper,
                "iroas": f.estimate if f else math.nan, "ci_lower": f.ci_lower if f else math.nan,
                "ci_upper": f.ci_upper if f else math.nan, "std_error": self.std_error.get(s, math.nan),
                "df": stratum_df(f) if f else math.nan, "wilcoxon_p_pooled": self.wilcoxon_p.get(s),
            })
        return _by_stratum(rows)


@dataclass(frozen=True)
class NationalLift:
    """The national lift as the counterfactual-weighted sum of the strata's Trimmed Match lifts.

    Attributes
    ----------
    lift : float
        ``sum_r s_r lift_r``, a fraction: 0.05 is 5%.
    std_error : float
        ``sqrt(sum_r s_r^2 se_r^2)``; infinite when a stratum's interval is unbounded.
    df : float
        Welch-Satterthwaite degrees of freedom; ``nan`` when ``std_error`` is infinite, ``inf`` when it is zero.
    ci_lower, ci_upper : float
        ``lift -/+ t_{df} std_error`` at ``level``; the whole line when a stratum's interval is unbounded.
    level : float
        Confidence level of the interval.
    """

    lift: float
    std_error: float
    df: float
    ci_lower: float
    ci_upper: float
    level: float


@dataclass(frozen=True)
class StrataLift:
    """The lift on each stratum's pairs, and the national lift built from the strata.

    Attributes
    ----------
    strata : list
        Stratum labels, ordered as in :class:`StrataEffects`.
    n_pairs : dict
        ``{stratum: number of supergeo pairs}``.
    response_share : dict
        ``{stratum: s_r}``, the stratum's weighted counterfactual response over the program's; ``nan`` when the
        program's is zero.
    ratio : dict
        ``{stratum: LiftInference}`` on the stratum's pairs, at level ``"stratum=<label>"``. ``sum_r s_r`` times
        the strata's lifts is the program's lift.
    trimmed : dict
        ``{stratum: TrimmedMatchFit}``, Trimmed Match on the stratum's lift; ``trimmed_pairs`` are positions among
        its pairs. Empty without ``trimmed_match``; a stratum whose fit was refused is in ``unfit`` instead.
    std_error : dict
        ``{stratum: se_r}``, the half-width of the stratum's interval over its critical value.
    wilcoxon_p : dict
        ``{stratum: p}``, the signed-rank test of symmetry about zero of the stratum's residuals
        ``wn_k (d_k - lift c_k)`` at the pooled (program) Trimmed Match lift. Small where the stratum's lift differs
        from the pooled one; ``None`` when every residual is zero.
    unfit : dict
        ``{stratum: reason}`` for the strata Trimmed Match refused, each also warned about (``PangeoStrataWarning``).
    national : NationalLift or None
        The national lift and its interval. ``None`` without ``trimmed_match``, or when a stratum is in ``unfit``.
    """

    strata: List[Any]
    n_pairs: Dict[Any, int]
    response_share: Dict[Any, float]
    ratio: Dict[Any, "LiftInference"]
    trimmed: Dict[Any, TrimmedMatchFit] = field(default_factory=dict)
    std_error: Dict[Any, float] = field(default_factory=dict)
    wilcoxon_p: Dict[Any, Optional[float]] = field(default_factory=dict)
    unfit: Dict[Any, str] = field(default_factory=dict)
    national: Optional[NationalLift] = None

    def summary(self) -> pd.DataFrame:
        """Tidy table with a row per stratum: share, pairs, the ratio lift and Trimmed Match lift with their
        intervals, all lifts in percent."""
        rows = []
        for s in self.strata:
            r, f = self.ratio[s], self.trimmed.get(s)
            rows.append({
                "stratum": s, "response_share": self.response_share[s], "n_pairs": self.n_pairs[s],
                "ratio_lift_pct": 100.0 * r.lift, "ratio_ci_lower_pct": 100.0 * r.ci_lower,
                "ratio_ci_upper_pct": 100.0 * r.ci_upper,
                "lift_pct": 100.0 * f.estimate if f else math.nan,
                "ci_lower_pct": 100.0 * f.ci_lower if f else math.nan,
                "ci_upper_pct": 100.0 * f.ci_upper if f else math.nan,
                "std_error_pct": 100.0 * self.std_error.get(s, math.nan),
                "df": stratum_df(f) if f else math.nan, "wilcoxon_p_pooled": self.wilcoxon_p.get(s),
            })
        return _by_stratum(rows)


def _by_stratum(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """The summary rows indexed by stratum label; a tuple label (nested strata) stays one label, not a MultiIndex."""
    out = pd.DataFrame(rows)
    out.index = pd.Index(out.pop("stratum").tolist(), name="stratum", tupleize_cols=False)
    return out


def stratum_std_error(fit: TrimmedMatchFit) -> float:
    """``(ci_upper - ci_lower) / (2 critical_value)``: the standard error the stratum's interval implies. Infinite
    when the interval is unbounded."""
    return (fit.ci_upper - fit.ci_lower) / (2.0 * fit.critical_value)


def stratum_df(fit: TrimmedMatchFit) -> int:
    """``n - 2m - 1``: the degrees of freedom of the stratum's studentized trimmed mean (eq. 5.7)."""
    return fit.n_pairs - 2 * fit.trimmed_per_side - 1


def combine_strata(shares: Sequence[float], estimates: Sequence[float], std_errors: Sequence[float],
                   dfs: Sequence[int], level: float) -> NationalIroas:
    """The national return ``sum s_r theta_r`` and its Welch-Satterthwaite t interval at ``level``."""
    s = np.asarray(shares, dtype=float)
    theta = float(s @ np.asarray(estimates, dtype=float))
    v = s ** 2 * np.asarray(std_errors, dtype=float) ** 2
    total = float(v.sum())
    if not math.isfinite(total):
        return NationalIroas(iroas=theta, std_error=math.inf, df=math.nan, ci_lower=-math.inf, ci_upper=math.inf,
                             level=level)
    if total == 0.0:
        return NationalIroas(iroas=theta, std_error=0.0, df=math.inf, ci_lower=theta, ci_upper=theta, level=level)
    df = total ** 2 / float(np.sum(v ** 2 / np.asarray(dfs, dtype=float)))
    se = math.sqrt(total)
    half = float(stats.t.ppf(0.5 + 0.5 * level, df)) * se
    return NationalIroas(iroas=theta, std_error=se, df=df, ci_lower=theta - half, ci_upper=theta + half, level=level)
