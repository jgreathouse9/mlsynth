"""NumPy-first FSCM engine: forward selection + rolling-origin CV.

Implements Cerulli (2024) with two matching modes:

* **Trajectory mode** (no covariates and no special predictors): the SCM
  weights match the treated unit's pre-treatment *outcome trajectory*.
* **Predictor mode** (covariates and/or ``match_periods`` given): the weights
  match Abadie's *predictor* specification, with the predictor-weight matrix
  ``V`` and donor weights jointly determined by the **bilevel optimization**
  of Malo et al. (2024) -- ``V`` is solved once on the full donor pool and then
  reused through forward selection (see :mod:`.bilevel`).

In both modes the donor pool is grown greedily and the donor *count* is chosen
by rolling-origin cross-validation; the final weights are refit on the full
pre-period over the selected donors. All optimization is self-contained -- the
simplex problems are solved by the FISTA primitive in :mod:`.solvers.simplex`,
not by ``Opt.SCopt``.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple, Union

import warnings

import numpy as np

from ...exceptions import MlsynthEstimationError
from ...config_models import (
    EffectsResults,
    FitDiagnosticsResults,
    MethodDetailsResults,
    TimeSeriesResults,
    WeightsResults,
)
from ..bilevel import BilevelProblem, lower_level_weights, solve_bilevel
from ..solvers.active_set import solve_simplex_qp
from ..weights import solve_weights
from .log import Recorder, speaking
from .structures import FSCMInputs, FSCMResults, FSCMSelectionPath

_EPS = 1e-12
_LOWER_EPS = 1e-6   # non-Archimedean tie-break for the lower-level problem


# --------------------------------------------------------------------------- #
# Predictor block (predictor mode)
# --------------------------------------------------------------------------- #
def _predictor_block(inputs: FSCMInputs) -> Tuple[np.ndarray, np.ndarray]:
    """Standardized ADH predictor block over the full donor pool.

    Returns ``Pt`` (P,) for the treated unit and ``Pd`` (P, N) for all donors,
    z-scored row-wise across donors so the optimized ``V`` is scale-free.
    """
    rows_t, rows_d = [], []
    if inputs.has_covariates:
        rows_t.append(inputs.cov_treated)            # (P_c,)
        rows_d.append(inputs.cov_donors.T)           # (P_c, N)
    if inputs.has_match_periods:
        rows_t.append(inputs.y[inputs.match_idx])    # (P_l,)
        rows_d.append(inputs.Y[inputs.match_idx, :]) # (P_l, N)
    Praw_t = np.concatenate(rows_t)
    Praw_d = np.vstack(rows_d)
    center = Praw_d.mean(axis=1)
    scale = Praw_d.std(axis=1) + _EPS
    Pt = (Praw_t - center) / scale
    Pd = (Praw_d - center[:, None]) / scale[:, None]
    return Pt, Pd


def _predictor_names(inputs: FSCMInputs) -> List[Any]:
    return list(inputs.covariate_names) + [f"y[{p}]" for p in inputs.match_periods]


# --------------------------------------------------------------------------- #
# Weight fitting and scoring
# --------------------------------------------------------------------------- #
def _fit_weights(
    inputs: FSCMInputs,
    idx: List[int],
    fit_slice: slice,
    *,
    Pt: Optional[np.ndarray],
    Pd: Optional[np.ndarray],
    v: Optional[np.ndarray],
    trace=None,
) -> np.ndarray:
    """Solve donor weights for subset ``idx``.

    Predictor mode solves the bilevel lower-level problem for the fixed global
    ``V`` over the full pre-period; trajectory mode matches the outcome over
    ``fit_slice``. Both reach the exact simplex minimiser: the predictor path
    through ``simplex_qp`` in :mod:`..bilevel.stages`, this one through
    :func:`~mlsynth.utils.weights.solve_weights`.
    """
    if Pt is not None:
        subprob = BilevelProblem(
            y1_pre=inputs.y[: inputs.T0],
            Y0_pre=inputs.Y[: inputs.T0][:, idx],
            X1=Pt, X0=Pd[:, idx],
        )
        return lower_level_weights(subprob, v, _LOWER_EPS, trace=trace)
    return np.asarray(
        solve_weights(inputs.Y[fit_slice][:, idx], inputs.y[fit_slice],
                      trace=trace).weights,
        dtype=float,
    )


def scan_candidates(
    X_pre: np.ndarray,
    y_pre: np.ndarray,
    selected: List[int],
    candidates: List[int],
    *,
    warm: Optional[np.ndarray] = None,
    certify: bool = False,
    log: Optional[Recorder] = None,
):
    """Score every candidate donor and return the best.

    Each candidate is solved exactly by the active-set QP, not by the
    FISTA primitive. Two reasons, and the second is the one that matters.

    Accuracy. FISTA exhausts its iteration budget on these designs and returns
    an optimum that is slightly too high, by up to 9.3e-05 in RMSPE on Prop 99.
    Once a fit saturates there is no true improvement left to mask that error,
    and the reported path rises -- which cannot happen to the real optimum,
    since the ``k``-donor simplex is the face of the ``(k+1)``-donor simplex
    where the new weight is zero.

    Speed. A forward scan is a chain of neighbouring problems, so each
    candidate starts from the incumbent weights padded with a zero for the new
    donor, which is feasible by construction. That is the warm-start pattern
    the active set collapses on, and it makes the exact solve faster than the
    approximate one it replaces.

    The RMSPE is formed from the residual directly. Expanding it in Gram space
    as ``y'y - 2 w'A'y + w'A'A w`` cancels catastrophically once the fit is
    close, which is exactly the regime the scan ends in.

    ``certify`` re-solves the winning set through
    :func:`~mlsynth.utils.weights.solve_weights` and appends the resulting
    :class:`WeightSolution` to the return, carrying the optimality certificate,
    the uniqueness verdict and the identification check. The weights are the
    same either way; only the diagnostics are added.

    It is off by default because the layer costs a fixed 0.2 ms per call for the
    certificate and the face null space, which is 6.1x the primitive at two
    donors and 1.0x at thirty-eight. A losing candidate needs a score and
    nothing else, so paying that per candidate would add roughly 0.15 s to a
    0.57 s Proposition 99 fit for diagnostics nothing reads. Paying it for the
    winner is ``J`` calls against ``J^2/2``.

    ``log`` takes one row per candidate and changes nothing.
    """
    if not candidates:
        raise MlsynthEstimationError("scan_candidates got no candidate donors.")
    clash = sorted(set(selected) & set(candidates))
    if clash:
        raise MlsynthEstimationError(
            f"candidate donors {clash} are already selected."
        )
    start = None if warm is None else np.concatenate([np.asarray(warm, float), [0.0]])
    best_j, best_r, best_w = None, np.inf, None
    for j in candidates:
        idx = list(selected) + [j]
        trace = None if log is None else log.begin("scan", idx, donor=j)
        w = np.asarray(solve_simplex_qp(X_pre[:, idx], y_pre, warm_start=start,
                                        trace=trace), dtype=float)
        r = float(np.sqrt(np.mean((y_pre - X_pre[:, idx] @ w) ** 2)))
        if log is not None:
            log.end(rmspe=r)
        if r < best_r:
            best_j, best_r, best_w = j, r, w
    if certify:
        return best_j, best_r, best_w, solve_weights(
            X_pre[:, list(selected) + [best_j]], y_pre)
    return best_j, best_r, best_w


def rolling_origin_rmspe_exact(
    Y: np.ndarray, y: np.ndarray, idx: List[int], origins: np.ndarray,
    log: Optional[Recorder] = None,
) -> float:
    """Expanding-window one-step-ahead RMSPE, solved exactly.

    The windows are nested, so each origin's solution seeds the next -- the
    same warm-start chain the scan uses, on the other axis.
    """
    origins = np.asarray(origins, dtype=int)
    if origins.size == 0:
        raise MlsynthEstimationError(
            "rolling_origin_rmspe_exact got no origins."
        )
    errs, w = [], None
    for t in origins:
        trace = None if log is None else log.begin("cv", idx, period=t)
        w = np.asarray(solve_simplex_qp(Y[:t][:, idx], y[:t], warm_start=w,
                                        trace=trace), dtype=float)
        miss = y[t] - Y[t, idx] @ w
        if log is not None:
            log.end(error=float(miss))
        errs.append(miss ** 2)
    return float(np.sqrt(np.mean(errs)))


def _outcome_rmspe(
    inputs: FSCMInputs, idx: List[int], weights: np.ndarray, eval_slice: slice
) -> float:
    """RMSPE of the synthetic outcome over ``eval_slice``."""
    resid = inputs.y[eval_slice] - inputs.Y[eval_slice][:, idx] @ weights
    return float(np.sqrt(np.mean(resid ** 2)))


def _rolling_origin_rmspe(
    inputs: FSCMInputs,
    idx: List[int],
    origins: np.ndarray,
    *,
    Pt: Optional[np.ndarray],
    Pd: Optional[np.ndarray],
    v: Optional[np.ndarray],
    log: Recorder,
) -> float:
    """Expanding-window, one-step-ahead forecast RMSPE over ``origins``.

    In predictor mode the predictor block is fixed, so the weights do not
    depend on the origin and are reused; in trajectory mode the weights are
    refit on ``[0, t)`` at each origin ``t``.
    """
    if Pt is not None:
        w = _fit_weights(inputs, idx, slice(0, inputs.T0), Pt=Pt, Pd=Pd, v=v,
                         trace=log.begin("cv", idx))
        errs = [(inputs.y[t] - inputs.Y[t, idx] @ w) ** 2 for t in origins]
        score = float(np.sqrt(np.mean(errs)))
        log.end(rmspe=score)
        return score
    return rolling_origin_rmspe_exact(inputs.Y, inputs.y, idx, origins, log)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _forward_select(
    inputs: FSCMInputs,
    origins: np.ndarray,
    cap: int,
    *,
    Pt, Pd, v,
    log: Optional[Recorder] = None,
) -> Tuple[List[int], FSCMSelectionPath]:
    """Greedy forward selection scored on in-sample fit, sized by rolling CV."""
    if log is None:
        log = Recorder(False, False, inputs.donor_labels, inputs.time_index.labels)
    log.scanning()
    full_pre = slice(0, inputs.T0)
    remaining = list(range(inputs.n_donors))
    selected: List[int] = []
    order: List[Any] = []
    train_rmspe: List[float] = []
    test_rmspe: List[float] = []
    saturated_at: Optional[int] = None

    Xp = yp = warm = None
    if Pt is None:
        Xp, yp = inputs.Y[:inputs.T0], inputs.y[:inputs.T0]

    for _ in range(cap):
        if Pt is None:
            # A forward scan is a chain of neighbouring problems: each candidate
            # starts from the incumbent padded with a zero for the new donor,
            # which is feasible by construction.
            best_j, best_score, warm = scan_candidates(
                Xp, yp, selected, remaining, warm=warm, log=log)
            best_idx_list = selected + [best_j]
        else:
            best_j, best_score, best_idx_list = None, np.inf, None
            for j in remaining:
                cand = selected + [j]
                w = _fit_weights(inputs, cand, full_pre, Pt=Pt, Pd=Pd, v=v,
                                 trace=log.begin("scan", cand, donor=j))
                score = _outcome_rmspe(inputs, cand, w, full_pre)
                log.end(rmspe=score)
                if score < best_score:
                    best_j, best_score, best_idx_list = j, score, cand
        # Stop before recording a step that buys nothing in sample. Every
        # remaining candidate then scores identically and puts zero on the donor
        # it adds, so they are one model under many labels and the pick among
        # them is evaluation order. The out-of-sample score does not follow: the
        # rolling CV refits on shorter windows where the donor is not rejected,
        # so it keeps moving. That is the reason to stop and not to continue --
        # those numbers vary with the tie-break and not with the panel, and
        # optimal_size is their argmin.
        if train_rmspe and train_rmspe[-1] - best_score <= 1e-12:
            saturated_at = len(train_rmspe)
            log.size(saturated_at + 1, None, best_score, None)
            break

        selected.append(best_j)
        remaining.remove(best_j)
        order.append(inputs.donor_labels[best_j])
        train_rmspe.append(best_score)
        test_rmspe.append(
            _rolling_origin_rmspe(inputs, best_idx_list, origins, Pt=Pt, Pd=Pd, v=v,
                                  log=log)
        )
        log.size(len(selected), best_j, best_score, test_rmspe[-1])

    test_arr = np.asarray(test_rmspe)
    optimal_size = int(np.argmin(test_arr)) + 1
    if saturated_at is not None and optimal_size >= saturated_at:
        warnings.warn(
            f"FSCM: the donor count was chosen at the point the scan saturated "
            f"(size {optimal_size} of {saturated_at} kept). The in-sample score "
            f"stops improving there, so the donors after it were picked from a "
            f"set that scores identically and the cross-validation numbers at "
            f"this size depend on which of them was reached first. Treat the "
            f"count as a lower bound and check the selection path.",
            UserWarning,
            stacklevel=3,
        )
    path = FSCMSelectionPath(
        sizes=np.arange(1, len(train_rmspe) + 1),
        order=order,
        train_rmspe=np.asarray(train_rmspe),
        test_rmspe=test_arr,
        optimal_size=optimal_size,
        saturated_at=saturated_at,
    )
    return selected[:optimal_size], path


def _stop_reason(path: Optional[FSCMSelectionPath], cap: int, N: int) -> str:
    if path is None:
        return "no_selection"
    if path.saturated_at is not None:
        return "saturated"
    return "max_donors" if cap < N else "every_donor"


def run_fscm(
    inputs: FSCMInputs,
    *,
    forward_selection: bool = True,
    cv_split: float = 0.5,
    max_donors: Optional[int] = None,
    verbose: Union[bool, str] = False,
    keep_log: Union[bool, str] = False,
) -> FSCMResults:
    """Synthetic control via the Malo et al. (2024) bilevel solver.

    Parameters
    ----------
    inputs : FSCMInputs
        Prepared NumPy panel.
    forward_selection : bool, default True
        If True, run Cerulli's forward selection with rolling-origin OOS
        validation to choose a donor subset (each candidate fit by the bilevel
        solver). If False, take the full bilevel solve over all donors with no
        selection.
    cv_split : float, default 0.5
        Sets the first rolling origin (forward selection only): forecasting
        begins at period ``round(T0 * cv_split)`` and sweeps to the pre-period
        end.
    max_donors : int, optional
        Cap on the number of forward-selection steps (default: all donors).
    verbose, keep_log : bool, "coarse" or "full"
        Write the log's lines while the fit runs, and put its rows on the
        result (:mod:`.log`). True is ``"coarse"``. Neither moves a number.
    """
    log = Recorder(verbose, keep_log, inputs.donor_labels, inputs.time_index.labels)
    with speaking(log.live):
        return _run(inputs, forward_selection, cv_split, max_donors, log)


def _run(
    inputs: FSCMInputs,
    forward_selection: bool,
    cv_split: float,
    max_donors: Optional[int],
    log: Recorder,
) -> FSCMResults:
    """:func:`run_fscm`, with its log open."""
    T0, N = inputs.T0, inputs.n_donors
    full_pre = slice(0, T0)

    start = int(round(T0 * cv_split))
    start = min(max(start, 2), T0 - 1)
    origins = np.arange(start, T0)

    cap = N if max_donors is None else min(int(max_donors), N)
    log.header("predictor" if inputs.has_predictors else "trajectory",
               cap if forward_selection else 0)

    # Predictor mode: solve the bilevel problem once on the full pool for V.
    bilevel_sol = None
    if inputs.has_predictors:
        Pt, Pd = _predictor_block(inputs)
        prob = BilevelProblem(
            y1_pre=inputs.y[:T0], Y0_pre=inputs.Y[:T0],
            X1=Pt, X0=Pd, predictor_names=_predictor_names(inputs),
        )
        bilevel_sol = log.predictor_weights(lambda: solve_bilevel(prob))
        v = bilevel_sol.V
    else:
        Pt = Pd = v = None

    if forward_selection:
        sel_idx, path = _forward_select(inputs, origins, cap, Pt=Pt, Pd=Pd, v=v, log=log)
        w_sel = _fit_weights(inputs, sel_idx, full_pre, Pt=Pt, Pd=Pd, v=v,
                             trace=log.begin("final", sel_idx))
        active_idx, active_w = sel_idx, w_sel
    else:
        # Full bilevel solve over all donors; report the weight-bearing ones.
        path = None
        all_idx = list(range(N))
        w_full = _fit_weights(inputs, all_idx, full_pre, Pt=Pt, Pd=Pd, v=v,
                              trace=log.begin("final", all_idx))
        sel_idx, w_sel = all_idx, w_full
        nz = np.where(w_full > 1e-4)[0]
        active_idx = nz.tolist()
        active_w = w_full[nz]

    counterfactual = inputs.Y[:, sel_idx] @ w_sel
    gap = inputs.y - counterfactual
    att = float(np.mean(gap[T0:])) if inputs.T2 > 0 else float("nan")

    donor_weights = {label: 0.0 for label in inputs.donor_labels}
    for i, w in zip(sel_idx, w_sel):
        donor_weights[inputs.donor_labels[i]] = float(w)

    pre_resid = gap[:T0]
    ss_tot = np.sum((inputs.y[:T0] - inputs.y[:T0].mean()) ** 2)
    diagnostics = {
        "pre_rmse": float(np.sqrt(np.mean(pre_resid ** 2))),
        "pre_r_squared": float(1.0 - np.sum(pre_resid ** 2) / (ss_tot + _EPS)),
        "n_donors_available": int(N),
    }
    log.end(rmspe=diagnostics["pre_rmse"])
    summary = log.finish(_stop_reason(path, cap, N), None if path is None else path.test_rmspe)
    if path is not None:
        diagnostics["cv_rmspe_at_optimum"] = float(path.test_rmspe[path.optimal_size - 1])
        diagnostics["cv_rmspe_full_pool"] = float(path.test_rmspe[-1])
        diagnostics["n_cv_origins"] = int(origins.size)

    metadata = {
        "forward_selection": forward_selection,
        "matching_mode": "predictor" if inputs.has_predictors else "trajectory",
        "solver": "bilevel" if inputs.has_predictors else "simplex:active-set",
        "covariates": list(inputs.covariate_names),
        "match_periods": list(inputs.match_periods),
    }
    if forward_selection:
        metadata["cv_method"] = "rolling_origin"
        metadata["cv_origins"] = origins.tolist()
    if bilevel_sol is not None:
        metadata["V_weights"] = dict(zip(_predictor_names(inputs), np.round(v, 4).tolist()))
        metadata["bilevel_stage"] = bilevel_sol.stage
        diagnostics["bilevel_upper_loss"] = bilevel_sol.upper_loss
        diagnostics["bilevel_lower_bound"] = bilevel_sol.lower_bound
        diagnostics["bilevel_gap"] = bilevel_sol.gap

    labels = np.asarray(inputs.time_index.labels)
    T = inputs.T
    return FSCMResults(
        inputs=inputs,
        selected_donors=[inputs.donor_labels[i] for i in active_idx],
        weights_vector=np.asarray(active_w),
        selection_path=path,
        solve_summary=summary,
        solve_log=log.log(),
        diagnostics=diagnostics,
        metadata=metadata,
        effects=EffectsResults(att=att),
        time_series=TimeSeriesResults(
            observed_outcome=np.asarray(inputs.y, dtype=float),
            counterfactual_outcome=np.asarray(counterfactual, dtype=float),
            estimated_gap=np.asarray(gap, dtype=float),
            time_periods=labels,
            intervention_time=(labels[T0] if T0 < T else None),
        ),
        weights=WeightsResults(
            donor_weights={str(k): float(v) for k, v in donor_weights.items()},
            summary_stats={"constraint": "simplex (non-negative, sum to 1)"},
        ),
        fit_diagnostics=FitDiagnosticsResults(
            rmse_pre=diagnostics["pre_rmse"],
            r_squared_pre=diagnostics["pre_r_squared"],
            additional_metrics=diagnostics,
        ),
        method_details=MethodDetailsResults(method_name="FSCM", is_recommended=True),
    )
