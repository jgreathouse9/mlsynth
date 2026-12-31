"""Driver for the bilevel SCM solver.

Two interchangeable backends solve the same optimistic bilevel program
(minimise pre-treatment outcome fit, subject to ``W`` minimising the
``V``-weighted predictor discrepancy on the donor simplex):

* ``"malo"`` (default) -- Malo et al. (2024): the staged corner search of
  :mod:`stages`, short-circuiting as soon as an optimal solution is certified
  (the optimum is typically a corner found in the early stages).
* ``"mscmt"`` -- Becker & Kloessner (2018): a global differential-evolution
  search over ``log10(V)`` with the simplex inner solve (:mod:`mscmt`).
* ``"penalized"`` -- Abadie & L'Hour (2021): fixes ``Gamma = I`` and adds a
  pairwise matching penalty, with ``lambda`` chosen by leave-one-out CV. It
  yields a unique, sparse ``W`` (:mod:`penalized`), sidestepping the ``V``
  non-identification that makes malo and mscmt disagree.
* ``"exact"`` -- Abadie & Shang (2026): the exact optimum over every ``W``
  some diagonal (or positive definite) ``V`` selects, found by a search over
  the faces of the donor hull, with the selecting ``V`` reported as a
  canonical member of its set (:mod:`exact`).

The first two share the Section 3.1 / MSCMT Eq. 13 global-optimum certificate
and the same lower bound, so they agree exactly whenever the unconstrained
outcome optimum is predictor-feasible; they differ when the optimal ``V`` is
interior. The penalized backend resolves that ambiguity by construction.
"""

from __future__ import annotations

import numpy as np

from .exact import solve_exact
from .mscmt import solve_mscmt
from .regression_v import solve_regression
from .penalized import solve_penalized
from ..solvers.simplex import mspe
from .stages import (
    _lower_level_weights,
    corner_solutions,
    tykhonov_refine,
    unconstrained_feasibility,
    warn_on_gap,
)
from .structure import BilevelProblem, BilevelSolution


def _weighted_predictor_loss(prob: BilevelProblem, V: np.ndarray, W: np.ndarray) -> float:
    """Lower-level loss ``L_W = sum_k V_k (X1_k - X0_k W)^2``."""
    resid = prob.X1 - prob.X0 @ W
    return float(np.sum(V * resid ** 2))


def solve_bilevel(
    prob: BilevelProblem,
    *,
    method: str = "malo",
    **kwargs,
) -> BilevelSolution:
    """Solve the bilevel SCM problem (Eq. 6-7), dispatching on ``method``.

    Parameters
    ----------
    prob : BilevelProblem
        Outcome and predictor matrices.
    method : {"malo", "mscmt", "regression", "penalized", "exact"}
        Which backend to use. ``"malo"`` (default) runs the staged corner
        search; ``"mscmt"`` runs the global differential-evolution outer
        search; ``"regression"`` uses Stata ``synth``'s default closed-form
        regression rule (no outer search); ``"penalized"`` runs the
        Abadie-L'Hour penalized estimator
        with leave-one-out ``lambda`` selection; ``"exact"`` solves the
        program exactly by the Abadie-Shang search. The default preserves the
        historical behaviour of every existing caller.
    **kwargs
        Backend-specific options. For ``"malo"``: ``feas_tol``,
        ``eps_corner``, ``refine``, ``refine_gap_tol``. For ``"mscmt"``:
        ``lb``, ``maxiter``, ``popsize``, ``tol``, ``seed``, ``polish``,
        ``feas_tol``. For ``"penalized"``: ``lam`` (default ``"loo"``),
        ``lam_grid``, ``max_iter``, ``tol`` (see
        :func:`mlsynth.utils.bilevel.penalized.solve_penalized`). For
        ``"exact"``: ``v_class``, ``ranges``, ``face_counts``, ``max_cells``
        (see :func:`mlsynth.utils.bilevel.exact.solve_exact`).

    Returns
    -------
    BilevelSolution
    """
    method = str(method).lower()
    if method == "regression":
        return solve_regression(prob, **kwargs)
    if method == "mscmt":
        return solve_mscmt(prob, **kwargs)
    if method == "penalized":
        return solve_penalized(prob, **kwargs)
    if method == "exact":
        return solve_exact(prob, **kwargs)
    if method == "malo":
        return _solve_malo(prob, **kwargs)
    raise ValueError(
        f"Unknown bilevel method {method!r}; expected 'malo', 'mscmt', "
        f"'regression', 'penalized' or 'exact'."
    )


_GAP_WARN_FACTOR = 10.0


def _solve_malo(
    prob: BilevelProblem,
    *,
    feas_tol: float = 1e-8,
    eps_corner: float = 1e-6,
    refine: bool = True,
    refine_gap_tol: float = 1e-3,
    gap_warn_factor: float = _GAP_WARN_FACTOR,
) -> BilevelSolution:
    """Malo et al. (2024) staged corner-search backend.

    Parameters
    ----------
    prob : BilevelProblem
        Outcome and predictor matrices.
    feas_tol : float
        Tolerance for the Section 3.1 feasibility certificate.
    eps_corner : float
        Non-Archimedean tie-breaker for the corner lower-level problems.
    refine : bool
        Whether to run the Tykhonov descent when a gap remains.
    refine_gap_tol : float
        Skip refinement if the corner gap above the lower bound is below this
        fraction of the lower bound (the paper notes corners are usually
        optimal, so refinement rarely fires).
    gap_warn_factor : float
        Emit a :class:`RuntimeWarning` when the predictor-constrained outcome
        loss exceeds the unconstrained outcome lower bound by more than this
        factor -- a sign the predictors are weakly matchable / the predictor
        weights ``V`` are poorly identified. Set to ``np.inf`` to silence.
    """
    if prob.n_predictors == 0:
        raise ValueError(
            "malo backend needs at least one predictor; for outcome-only "
            "matching use the penalized backend."
        )
    # Stage 1: unconstrained feasibility (Section 3.1).
    W_unc, V_unc, lower_bound, is_optimal = unconstrained_feasibility(prob, feas_tol=feas_tol)
    if is_optimal:
        return BilevelSolution(
            V=V_unc, W=W_unc,
            upper_loss=mspe(prob.y1_pre, prob.Y0_pre, W_unc),
            lower_loss=_weighted_predictor_loss(prob, V_unc, W_unc),
            lower_bound=lower_bound, stage="unconstrained", iterations=0,
            metadata={"certified": True},
        )

    # Stage 2: corner solutions (Section 3.2).
    V_c, W_c, upper_c, corner_losses = corner_solutions(prob, eps=eps_corner)
    V_best, W_best, upper_best, stage, iters = V_c, W_c, upper_c, "corner", 0

    # Stage 3: Tykhonov descent (Section 3.3), only if a meaningful gap remains.
    rel_gap = (upper_best - lower_bound) / max(abs(lower_bound), 1.0)
    if refine and rel_gap > refine_gap_tol:
        V_r, W_r, upper_r, iters = tykhonov_refine(prob, V_c)
        if upper_r < upper_best:
            V_best, W_best, upper_best, stage = V_r, W_r, upper_r, "tykhonov"

    gap = float(upper_best - lower_bound)
    warn_on_gap(gap, lower_bound, gap_warn_factor, stacklevel=3)
    return BilevelSolution(
        V=V_best, W=W_best,
        upper_loss=float(upper_best),
        lower_loss=_weighted_predictor_loss(prob, V_best, W_best),
        lower_bound=lower_bound, stage=stage, iterations=iters,
        metadata={
            "corner_losses": [float(x) for x in corner_losses],
            "unconstrained_upper": float(mspe(prob.y1_pre, prob.Y0_pre, W_unc)),
            "gap": gap,
            "relative_gap": gap / max(abs(lower_bound), 1e-12),
        },
    )


def lower_level_weights(prob: BilevelProblem, V: np.ndarray, eps: float = 1e-6, *,
                        trace=None) -> np.ndarray:
    """Public wrapper: donor weights for fixed predictor weights ``V``.

    ``trace``, when given, is called with each row of the active set's log."""
    return _lower_level_weights(prob, np.asarray(V, dtype=float), eps, trace=trace)
