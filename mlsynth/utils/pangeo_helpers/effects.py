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

   y^{T}_t = \\delta_1 + \\delta_2\\, y^{C}_t + \\gamma\\, t + e_t ,
   \\qquad t = 1,\\dots,T_1 ,

fit by least squares on the **pre-period** (the *augmented* DiD: the scale
:math:`\\delta_2` is free rather than forced to 1, and a linear time trend
:math:`\\gamma t` is included). Writing :math:`x_t = (1, y^{C}_t, t)'` and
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
regression, scaling out a shared integrated factor; the trend term absorbs
deterministic drift; and the prediction-variance term automatically inflates
when the post-period control drifts outside its pre-period range, pricing
the extrapolation uncertainty. The validity condition is that the
**residual** :math:`e_t` be (weakly dependent) stationary -- which the
augmentation + trend deliver. The arm and **program** ATTs apply this
single-treated-unit estimator to the supergeo aggregate at each level, each
pair weighted by its markets' total weight (a weight fixed before its coin); the program number is the headline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm, t as _t

from .parallelism import _wavg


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
        ATT as a percentage of the post-period counterfactual level.
    baseline : float
        Mean post-period counterfactual outcome used for ``att_pct``
        (the predicted treated series absent treatment).
    se : float
        Prediction-variance standard error (Li & Van den Bulte C.13).
    ci_lower, ci_upper : float
        Confidence interval for the absolute ATT.
    ci_lower_pct, ci_upper_pct : float
        The same interval as a percentage of baseline.
    p_value : float
        Two-sided normal p-value for the null of no effect.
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
        ``sqrt(sum wn_k^2 (d_k-att)^2) * K/(K-1)``; reduces to
        ``sd(d_k)/sqrt(K)`` under equal weights. ``nan`` for a single pair.
    ci_lower, ci_upper : float
        ``att +/- t_{K-1} * se_pair`` interval.
    p_permutation : float
        Two-sided randomization p-value: fraction of within-pair sign flips
        whose ``|statistic| >= |observed|``.
    n_pairs : int
        Number of supergeo pairs (K) -- the randomization units.
    df : int
        Degrees of freedom ``K-1`` for the matched-pair t interval.
    exact : bool
        ``True`` if all ``2**K`` sign flips were enumerated; ``False`` if the
        null distribution was Monte-Carlo sampled (large K).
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
        pairs, and erred on the conservative side when effects varied
        (PANGEO_ROADMAP.md, phase 5f). ``0 in [ci_lower_inverted,
        ci_upper_inverted]`` exactly when ``p_permutation > alpha``.
    inverted_is_interval : bool
        Whether the accepted set is one interval. When it is not, the two
        bounds are its outermost points.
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
    inverted_is_interval: bool = True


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
    randomization : dict
        ``{"program"|arm_label: RandomizationInference}`` -- the design-based
        (permutation + matched-pair) companion to the model-based ADID SE.
    """

    program: AttEstimate
    arms: Dict[Any, AttEstimate]
    pair_att: Dict[Any, List[float]]
    n_post: int
    weighted: bool
    alpha: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    randomization: Dict[str, RandomizationInference] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """Tidy table of the program and per-arm ATT estimates."""
        rows = [_att_row(self.program)]
        rows += [_att_row(c) for c in self.arms.values()]
        return pd.DataFrame(rows).set_index("level")

    def randomization_summary(self) -> pd.DataFrame:
        """Tidy table of the design-based (permutation) inference per level."""
        rows = []
        for key in ["program"] + [str(a) for a in self.arms]:
            r = self.randomization.get(key)
            if r is None:
                continue
            rows.append({
                "level": r.level, "att": r.att, "se_pair": r.se_pair,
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
    augment: bool = True, trend: bool = True,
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
) -> Dict[str, float]:
    """Li & Van den Bulte augmented-DiD ATT + prediction-variance CI.

    Regress the treated aggregate on a constant, the (optionally augmented)
    control aggregate and a (optional) linear trend over the pre-period;
    project the counterfactual onto the post-period; return the ATT, SE, CI
    and p-value.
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


def _pair_records(arm_design, pos, Y_post, weights):
    """Per-pair full-pre treated/control aggregates, post values and weight.

    A pair's weight is the total ``weights`` value of all its markets, both
    halves (its market count when ``weights`` is None). It is fixed before the
    pair's coin decides which half is treated, so neither the weights nor the
    estimand move with the coins; the design-based variance results of
    PANGEO_ROADMAP.md, phase 5f, all assume weights fixed this way."""
    recs = []
    for p in arm_design.pairs:
        t_idx = [pos[u] for u in p.treatment]
        c_idx = [pos[u] for u in p.control]
        recs.append({
            "YT_pre": np.asarray(p.treatment_mean, dtype=float),
            "YC_pre": np.asarray(p.control_mean, dtype=float),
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


def _design_matrix(YC: np.ndarray, n_total: int, augment: bool, trend: bool):
    """Stack the ADID regressors ``[1, (y^C), (t)]`` for one or many series.

    ``YC`` is ``(n_total,)`` for a single series or ``(P, n_total)`` for a
    batch; returns ``X`` of shape ``(..., n_total, k)`` and the response
    transform (``y = y^T`` when augmenting, else the gap ``y^T - y^C``).
    """
    t = np.arange(n_total, dtype=float)
    if YC.ndim == 1:
        cols = [np.ones(n_total)] + ([YC] if augment else []) \
            + ([t] if trend else [])
        return np.column_stack(cols)
    P = YC.shape[0]
    ones = np.ones((P, n_total))
    tt = np.broadcast_to(t, (P, n_total))
    cols = [ones] + ([YC] if augment else []) + ([tt] if trend else [])
    return np.stack(cols, axis=2)


def _adid_att_batch(YT, YC, n_pre, augment, trend) -> np.ndarray:
    """Vectorised ATT point estimate for a batch of ``(P, T)`` pairs.

    A single batched OLS -- no Python loop over pairs. ``np.linalg.qr`` stacks,
    so each pair is factorised at once and the triangular system solved
    together, which matches :func:`_adid` term for term instead of only up to
    the difference between a QR fit and the normal equations.
    """
    X = _design_matrix(YC, YT.shape[1], augment, trend)     # (P, T, k)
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


def _sign_patterns(k: int, *, rng, exact_max_k: int = 14, n_mc: int = 20000):
    """The sign patterns ``s in {+-1}^K`` of the randomization test: ``(signs, exact)``.

    Enumerated exactly for ``K <= exact_max_k`` (``2**K`` patterns), else
    Monte-Carlo sampled with the supplied (seeded) ``rng``.
    """
    if k <= exact_max_k:
        return np.array(list(itertools.product((-1.0, 1.0), repeat=k))), True
    return rng.choice((-1.0, 1.0), size=(n_mc, k)), False


def _inverted_interval(d: np.ndarray, wn: np.ndarray, signs: np.ndarray, alpha: float):
    """The thetas the sign-flip test does not reject: ``(lo, hi, is_interval)``.

    The test of "every pair's effect is theta" counts a pattern s when
    ``|sum_k wn_k s_k (d_k - theta)| >= |sum_k wn_k (d_k - theta)|`` and
    rejects when the share counted is at most ``alpha``. With
    ``A_s = sum_k wn_k s_k d_k``, ``B_s = sum_k wn_k s_k`` and
    ``att = sum_k wn_k d_k``, squaring both sides gives the quadratic
    inequality ``(B_s^2 - 1) theta^2 - 2 (A_s B_s - att) theta + A_s^2 - att^2
    >= 0``, so each pattern counts on a set bounded by at most two roots, and
    the count is a step function of theta. Sorting the roots gives it exactly
    (CLAUDE.md invariant 8): no grid, no bisection. ``|B_s| <= 1`` because the
    weights are non-negative and sum to one, so each set is an interval
    (bounded unless ``|B_s| = 1``). The bounds are the outermost accepted
    points; ``is_interval`` says whether the accepted set is connected.
    """
    d = np.asarray(d, dtype=float)
    wn = np.asarray(wn, dtype=float)
    A = signs @ (wn * d)
    B = signs @ wn
    att = float(wn @ d)
    n = A.size
    qa = B * B - 1.0
    qb = -2.0 * (A * B - att)
    qc = A * A - att * att
    scale = 1.0 + float(np.max(np.abs(d))) if d.size else 1.0
    lo = np.full(n, np.inf)                 # each pattern counts on [lo, hi]; lo > hi means never
    hi = np.full(n, -np.inf)
    lin = np.abs(qa) <= 1e-12
    quad = ~lin
    disc = qb * qb - 4.0 * qa * qc
    real = quad & (disc >= 0.0)
    root = np.sqrt(np.where(real, disc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = (-qb - root) / (2.0 * qa)
        r2 = (-qb + root) / (2.0 * qa)
    lo[real] = np.minimum(r1, r2)[real]       # qa < 0: the quadratic is >= 0 between its roots
    hi[real] = np.maximum(r1, r2)[real]
    flat = lin & (np.abs(qb) <= 1e-12 * scale)
    always = flat & (qc >= -1e-12 * scale * scale)
    lo[always], hi[always] = -np.inf, np.inf
    slope = lin & ~flat
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = -qc / qb
    up = slope & (qb > 0)
    lo[up], hi[up] = cut[up], np.inf
    down = slope & (qb < 0)
    lo[down], hi[down] = -np.inf, cut[down]
    live = lo <= hi
    los, his = np.sort(lo[live]), np.sort(hi[live])
    pts = np.unique(np.concatenate([los[np.isfinite(los)], his[np.isfinite(his)]]))

    def count(x):
        return np.searchsorted(los, x, side="right") - np.searchsorted(his, x, side="left")

    need = alpha * n
    if pts.size == 0:
        ok_all = bool(count(np.array([0.0]))[0] > need)
        return (-np.inf, np.inf, True) if ok_all else (att, att, True)
    mids = np.concatenate([[pts[0] - 1.0], 0.5 * (pts[1:] + pts[:-1]), [pts[-1] + 1.0]])
    seg_ok = count(mids) > need             # open pieces: (-inf, p0), (p0, p1), ..., (p_last, inf)
    pt_ok = count(pts) > need
    acc = []                                # accepted pieces in order, as (lo, hi)
    for i in range(pts.size + 1):
        a = -np.inf if i == 0 else pts[i - 1]
        b = np.inf if i == pts.size else pts[i]
        if seg_ok[i]:
            acc.append([a, b])
        if i < pts.size and pt_ok[i]:
            acc.append([pts[i], pts[i]])
    merged = []
    for a, b in acc:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:                          # pragma: no cover - the estimate always counts every pattern
        return att, att, True
    return float(merged[0][0]), float(merged[-1][1]), len(merged) == 1


def _randomization_inference(level, recs, alpha, *, rng) -> RandomizationInference:
    """Permutation p-value + matched-pair (pair-clustered) SE for one level."""
    d, w = _pair_did_contrasts(recs)
    k = d.size
    wsum = w.sum()
    wn = w / wsum if wsum > 0 else np.full(k, 1.0 / k)
    att = float(wn @ d)

    coef = wn * d
    obs = abs(float(coef.sum()))
    signs, exact = _sign_patterns(k, rng=rng)
    null_abs = np.abs(signs @ coef)
    n_perm = int(null_abs.size)
    p_perm = float((null_abs >= obs - 1e-12).sum() / n_perm)
    inv_lo, inv_hi, inv_one = _inverted_interval(d, wn, signs, alpha)

    if k > 1:
        se = float(np.sqrt(np.sum(wn ** 2 * (d - att) ** 2) * k / (k - 1)))
        df = k - 1
        tcrit = float(_t.ppf(1.0 - alpha / 2.0, df))
        ci_lower, ci_upper = att - tcrit * se, att + tcrit * se
    else:
        se, df, ci_lower, ci_upper = float("nan"), 0, float("nan"), float("nan")

    return RandomizationInference(
        level=str(level), att=att, se_pair=se, ci_lower=ci_lower,
        ci_upper=ci_upper, p_permutation=p_perm, n_pairs=int(k), df=int(df),
        exact=bool(exact), n_perm=n_perm, ci_lower_inverted=inv_lo,
        ci_upper_inverted=inv_hi, inverted_is_interval=bool(inv_one),
    )


def _aggregate(level, recs, alpha, augment, trend) -> AttEstimate:
    w, MT, MC = _stack(recs)
    n_pre = recs[0]["YT_pre"].size
    n_post = recs[0]["YT_post"].size
    YT = w @ MT                              # pair-weighted aggregates (weights fixed before the coins)
    YC = w @ MC

    r = _adid(YT, YC, n_pre, n_post, augment, trend, alpha)
    baseline = r["baseline"]                 # mean post-period counterfactual
    pct = (lambda x: x / baseline * 100.0) if abs(baseline) > 1e-12 \
        else (lambda x: float("nan"))
    return AttEstimate(
        level=level, att=r["att"], att_pct=pct(r["att"]), baseline=baseline,
        se=r["se"], ci_lower=r["ci_lower"], ci_upper=r["ci_upper"],
        ci_lower_pct=pct(r["ci_lower"]), ci_upper_pct=pct(r["ci_upper"]),
        p_value=r["p_value"], n_post=int(n_post), scale=r["scale"],
        observed=YT, counterfactual=r["counterfactual"],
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
    augment: bool = True, trend: bool = True,
) -> PangeoEffects:
    """Augmented-DiD ATT (Li & Van den Bulte 2022) for a design scored on
    post outcomes, at the program and arm levels.

    Parameters
    ----------
    results : PangeoResults
        The frozen design (pairs + assignment) built on the pre-period.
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
        Include a linear time-trend regressor.
    """
    pos = {u: i for i, u in enumerate(inputs.unit_names)}
    weights = inputs.weights
    n_post = int(Y_post.shape[1])

    by_arm = {arm: _pair_records(d, pos, Y_post, weights)
              for arm, d in results.arm_designs.items()}
    all_recs = [r for recs in by_arm.values() for r in recs]

    pair_att: Dict[Any, List[float]] = {}
    for arm, recs in by_arm.items():
        _, MT, MC = _stack(recs)
        pair_att[arm] = _adid_att_batch(
            MT, MC, recs[0]["YT_pre"].size, augment, trend).tolist()

    program = _aggregate("program", all_recs, alpha, augment, trend)
    arms = {arm: _aggregate(str(arm), recs, alpha, augment, trend)
            for arm, recs in by_arm.items()}

    # Design-based (randomization) companion inference. Deterministic: exact
    # sign enumeration for small pair counts, else a fixed-seed Monte Carlo.
    rng = np.random.default_rng(0)
    randomization = {"program": _randomization_inference(
        "program", all_recs, alpha, rng=rng)}
    for arm, recs in by_arm.items():
        randomization[str(arm)] = _randomization_inference(
            str(arm), recs, alpha, rng=rng)

    return PangeoEffects(
        program=program, arms=arms, pair_att=pair_att, n_post=n_post,
        weighted=weights is not None, alpha=alpha,
        metadata={
            "estimator": "Augmented DiD (Li & Van den Bulte 2022); "
                         "supergeo aggregate per level, each pair weighted by its markets' "
                         "total weight (fixed before the coins)",
            "inference": "model-based prediction-variance SE (C.13) with "
                         "Newey-West long-run residual variance; plus "
                         "design-based within-pair permutation p-value and "
                         "matched-pair (pair-clustered) SE (see .randomization)",
            "augment": augment, "trend": trend,
        },
        randomization=randomization,
    )
