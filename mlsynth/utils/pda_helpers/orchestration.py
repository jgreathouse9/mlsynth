"""Run the requested PDA variant(s) and assemble typed per-method fits."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .structures import FS, HCW, L2, LASSO, RF, PDAInputs, PDAMethodFit
from .l2 import fit_l2, l2_ate_inference
from .lasso import (
    MBIC_CONST,
    fit_lasso,
    lasso_ate_inference,
    lasso_cv_alpha,
    lasso_mbic_alpha,
)
from .fs import forward_select, fs_ate_inference
from .hcw import fit_hcw, hcw_ate_inference, rolling_origin_holdout
from .rf import rf_select, rf_ate_inference
from ..inferutils import pda_prediction_intervals
from ..conformal import resample_cumulative_paths
from .inference import cumulative_supt_band

# Map config method strings to internal keys.
_NORMALIZE = {"l2": L2, "L2": L2, "LASSO": LASSO, "lasso": LASSO, "fs": FS,
              "FS": FS, "hcw": HCW, "HCW": HCW, "rf": RF, "RF": RF}


def _build_refit(method, X, T0, *, tau, l2_standardize, fs_intercept, lasso_alpha,
                 lasso_criterion="cv",
                 hcw_criterion="AICc", hcw_nvmax=None, hcw_backend="fw",
                 rf_kwargs=None):
    """A bootstrap refit callback for the engine: ``y_boot -> (cf, support_idx)``.

    Each variant refits on the bootstrap pre-period at *fixed* tuning parameters
    (the L2 penalty ``tau``, the LASSO penalty ``lasso_alpha``; forward selection
    re-runs its deterministic greedy search), per Jiang et al. (2025). The LASSO
    refit also has to keep the fit conventions of the criterion that chose the
    penalty, since the modified-BIC path drops the intercept and scales the
    donors the way ``glmnet`` does.
    """
    if method == L2:
        def refit(y_boot):
            beta, _, cf, _ = fit_l2(y_boot, X, T0, tau=tau, standardize=l2_standardize)
            return cf, np.where(np.abs(beta) > 1e-8)[0]
    elif method == LASSO:
        intercept, standardize = _lasso_conventions(lasso_criterion)

        def refit(y_boot):
            beta, _, cf, support = fit_lasso(y_boot, X, T0, alpha=lasso_alpha,
                                             intercept=intercept,
                                             standardize=standardize)
            return cf, np.where(support)[0]
    elif method == FS:
        def refit(y_boot):
            sel_idx, _, _, cf = forward_select(y_boot, X, T0, intercept=fs_intercept)
            return cf, np.asarray(sel_idx, dtype=int)
    elif method == HCW:
        def refit(y_boot):
            sel_idx, _, _, cf = fit_hcw(y_boot, X, T0, criterion=hcw_criterion,
                                        nvmax=hcw_nvmax, backend=hcw_backend)
            return cf, np.asarray(sel_idx, dtype=int)
    elif method == RF:
        # The selection is re-run on the resampled pre-period at the same seed,
        # so the replicate carries the variability of the selection step too.
        kw = dict(rf_kwargs or {})
        kw.pop("n_seeds", None)

        def refit(y_boot):
            sel_idx, _, _, cf, _ = rf_select(y_boot, X, T0, **kw)
            return cf, np.asarray(sel_idx, dtype=int)
    else:  # pragma: no cover - guarded by resolve_methods
        raise ValueError(f"Unknown PDA method: {method!r}")
    return refit


def _lasso_conventions(lasso_criterion: str) -> tuple:
    """``(intercept, standardize)`` for a LASSO penalty rule.

    Cross-validation follows Li & Bell (2017) and fits an intercept on the raw
    donors. The modified BIC follows ``fsPDA``'s ``lasso.BIC``, whose call is
    ``glmnet(..., standardize = TRUE, intercept = FALSE)``; the criterion scores
    that fit, so the estimate has to be that fit.
    """
    if lasso_criterion == "mbic":
        return False, True
    return True, False


def _fits_a_constant(method: str, *, fs_intercept: bool,
                     lasso_criterion: str) -> bool:
    """Whether a variant's point estimator fits a constant.

    The prediction intervals studentize by the sandwich variance of the fitted
    regression, and the constant is one of its regressors when the fit has one
    (:func:`mlsynth.utils.inferutils._prediction_variance`). L2 relaxation,
    HCW and the random-forest variant always fit one. Forward selection fits
    one when ``fs_intercept`` is set. The LASSO fits one under
    cross-validation and none under the modified BIC
    (:func:`_lasso_conventions`).
    """
    if method == FS:
        return bool(fs_intercept)
    if method == LASSO:
        return bool(_lasso_conventions(lasso_criterion)[0])
    return True


def resolve_methods(method: str, methods: Optional[List[str]]) -> List[str]:
    """Internal method keys to run (explicit ``methods`` win over ``method``)."""
    chosen = methods if methods else [method]
    return [_NORMALIZE.get(m, m) for m in chosen]


def _weights_dict(beta: np.ndarray, labels: np.ndarray) -> Dict[Any, float]:
    return {labels[i]: float(round(beta[i], 4)) for i in range(len(beta)) if abs(beta[i]) > 1e-8}


def run_pda(
    inputs: PDAInputs, methods: List[str], tau: Optional[float], alpha: float,
    fs_intercept: bool = False, lrvar_lag: Optional[int] = None,
    l2_standardize: bool = True, l2_tau_grid: Optional[Sequence[float]] = None,
    lasso_criterion: str = "cv", lasso_mbic_const: float = MBIC_CONST,
    hcw_criterion: str = "AICc", hcw_nvmax: Optional[int] = None,
    hcw_backend: str = "fw", hcw_holdout: Optional[int] = None,
    rf_kwargs: Optional[Dict[str, Any]] = None,
    prediction_intervals: bool = False, cumulative_band: bool = False,
    pi_n_boot: int = 999, pi_dependent: bool = True,
    pi_seed: Optional[int] = 0,
    cumulative_method: str = "bootstrap", cumulative_block: int = 0,
    cumulative_n_sim: int = 2000,
) -> Dict[str, PDAMethodFit]:
    """Fit each requested PDA variant with its own paper's inference.

    When ``prediction_intervals`` is set, Jiang et al. (2025) bootstrap
    prediction intervals (per-period treatment effect and counterfactual) are
    attached to each variant via :func:`mlsynth.utils.inferutils.pda_prediction_intervals`.
    """
    y, X, T0 = inputs.y, inputs.X, inputs.T0
    labels = inputs.donor_labels
    fits: Dict[str, PDAMethodFit] = {}

    for m in methods:
        meta: Dict[str, Any] = {}
        selected = None
        lasso_alpha = None
        if m == L2:
            beta, intercept, cf, tau_used = fit_l2(
                y, X, T0, tau=tau, standardize=l2_standardize,
                tau_grid=l2_tau_grid)
            att, se, ci, p = l2_ate_inference(y, cf, T0, alpha=alpha)
            meta["tau"] = tau_used
            support_idx = np.where(np.abs(beta) > 1e-8)[0]
        elif m == LASSO:
            use_intercept, standardize = _lasso_conventions(lasso_criterion)
            if lasso_criterion == "mbic":
                lasso_alpha = lasso_mbic_alpha(y, X, T0, const=lasso_mbic_const)
            beta, intercept, cf, support = fit_lasso(
                y, X, T0, alpha=lasso_alpha, intercept=use_intercept,
                standardize=standardize)
            att, se, ci, p = lasso_ate_inference(
                y, X, cf, support, T0, alpha=alpha, lrvar_lag=lrvar_lag)
            support_idx = np.where(support)[0]
            selected = [labels[i] for i in support_idx]
            meta["criterion"] = lasso_criterion
            if lasso_criterion == "mbic":
                meta["alpha"] = lasso_alpha
                meta["const"] = lasso_mbic_const
        elif m == FS:
            sel_idx, beta, intercept, cf = forward_select(y, X, T0, intercept=fs_intercept)
            att, se, ci, p = fs_ate_inference(y, cf, T0, alpha=alpha, lrvar_lag=lrvar_lag)
            support_idx = np.asarray(sel_idx, dtype=int)
            selected = [labels[i] for i in sel_idx]
        elif m == HCW:
            select_stats: dict = {}
            sel_idx, beta, intercept, cf = fit_hcw(
                y, X, T0, criterion=hcw_criterion, nvmax=hcw_nvmax,
                backend=hcw_backend, select_stats=select_stats)
            att, se, ci, p = hcw_ate_inference(y, cf, T0, alpha=alpha, lrvar_lag=lrvar_lag)
            support_idx = np.asarray(sel_idx, dtype=int)
            selected = [labels[i] for i in sel_idx]
            meta["criterion"] = hcw_criterion
            meta["certified_optimal"] = select_stats.get("certified")
            meta["optimality_gap"] = select_stats.get("optimality_gap")
            meta["constant_donors"] = [
                labels[i] for i in select_stats.get("constant_donors", [])]
        elif m == RF:
            sel_idx, beta, intercept, cf, rf_meta = rf_select(
                y, X, T0, **dict(rf_kwargs or {}))
            att, se, ci, p = rf_ate_inference(y, cf, T0, alpha=alpha)
            support_idx = np.asarray(sel_idx, dtype=int)
            selected = [labels[i] for i in sel_idx]
            meta.update(rf_meta)
            meta["importance_order"] = [labels[i] for i in rf_meta["importance_order"]]
            meta["selected"] = selected
            meta["dropped_constant"] = [labels[i] for i in rf_meta["dropped_constant"]]
        else:
            raise ValueError(f"Unknown PDA method: {m!r}")

        pis = None
        cum_band = None
        resampled_band = cumulative_band and cumulative_method == "resample"
        # Both paths refit the estimator, so the LASSO penalty has to be pinned
        # before either runs -- a refit that re-tunes is a different estimator.
        if (prediction_intervals or resampled_band) and m == LASSO \
                and lasso_alpha is None:
            lasso_alpha = lasso_cv_alpha(y, X, T0)
            meta["alpha"] = lasso_alpha

        refit_kw = dict(
            tau=meta.get("tau", tau), l2_standardize=l2_standardize,
            fs_intercept=fs_intercept, lasso_alpha=lasso_alpha,
            lasso_criterion=lasso_criterion, hcw_criterion=hcw_criterion,
            hcw_nvmax=hcw_nvmax, hcw_backend=hcw_backend,
            rf_kwargs=rf_kwargs)

        if prediction_intervals:
            pis = pda_prediction_intervals(
                y, X, T0, counterfactual=cf, support=support_idx,
                refit=_build_refit(m, X, T0, **refit_kw),
                intercept=_fits_a_constant(
                    m, fs_intercept=fs_intercept,
                    lasso_criterion=lasso_criterion),
                alpha=alpha, n_boot=pi_n_boot, seed=pi_seed,
                dependent=pi_dependent, cumulative_block=cumulative_block)

        if cumulative_band:
            if resampled_band:
                # _build_refit closes over the pre-period length, so an origin in
                # place of T0 gives the fit trained strictly before that origin.
                def refit_at(origin, _m=m):
                    return _build_refit(_m, X, origin, **refit_kw)(y)[0]

                paths = resample_cumulative_paths(
                    y, refit_at, T0, int(y.size - T0),
                    block=cumulative_block, n_sim=cumulative_n_sim,
                    seed=pi_seed)
                cum_band = cumulative_supt_band(
                    (y - cf)[T0:], paths, alpha=alpha, method="resample")
            else:
                cum_band = cumulative_supt_band(
                    (y - cf)[T0:], pis["error_paths"], alpha=alpha)

        holdout = None
        if m == HCW and hcw_holdout is not None:
            # fit_hcw's counterfactual spans every period, so a refit at an
            # origin predicts the window after it without any reindexing.
            def _fit_at(y_in, X_in, origin):
                return fit_hcw(y_in, X_in, int(origin), criterion=hcw_criterion,
                               nvmax=hcw_nvmax, backend=hcw_backend)[3]

            holdout = rolling_origin_holdout(y, X, T0, int(hcw_holdout), _fit_at)

        fits[m] = PDAMethodFit(
            name=m, beta=beta, intercept=intercept, counterfactual=cf,
            gap=y - cf, att=att, att_se=se, ci=ci, p_value=p,
            donor_weights=_weights_dict(beta, labels),
            selected_donors=selected, prediction_intervals=pis,
            cumulative_band=cum_band, holdout=holdout, metadata=meta,
        )
    return fits
