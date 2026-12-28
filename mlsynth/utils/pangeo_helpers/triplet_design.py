"""PANGEO's design with one supergeo treated in three, from the prepared panel to the result.

Chen, Doudchenko, Jiang, Stein and Ying ("Supergeo design: generalized matching for geographic experiments",
arXiv:2301.12044v1, section 5) propose supergeo triplets with one supergeo of each group treated as the way to spend on
fewer markets than half. Here each group's three supergeos are chosen on their pre-period trajectories, as PANGEO's pairs
are, by the exact search of :mod:`.triplets`; the draw treats one of each group's three, each with probability 1/3; and
the result is the pairs' (:class:`.structures.PangeoResults`), so the effects, the power analysis and the plot read it
the same way. A group's control path is the mean of its two untreated supergeos' paths, which is what makes the
difference in differences unbiased over the draw: every supergeo stands in the control twice for each time it is treated,
at half the weight.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import strata as _strata
from .parallelism import _wavg, cost_name, option_name, relative_gap
from .pipeline import _check_seed, _holdout_resid, _period_weights, _windows
from .power import compute_pangeo_power
from .setup import PangeoInputs
from .structures import ArmDesign, MipSolveReport, PangeoResults, SupergeoPair
from .triplets import solve_triplets


def _draws(sizes: Sequence[int], seed: int) -> List[np.ndarray]:
    """Which supergeo of every group is treated: for ``sizes`` groups an arm, one array of 0, 1 and 2 an arm, each
    equally likely and independent of the others. One generator, seeded once, deals every arm in turn."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 3, size=int(k)) for k in sizes]


def _build_group(group: dict, treated: int, Y: np.ndarray, names, weights: Optional[np.ndarray], e_idx: np.ndarray,
                 b_idx: np.ndarray, augment: bool, trend: bool) -> SupergeoPair:
    """The chosen group as the result carries it, its supergeo ``treated`` first."""
    sides = [group["parts"][treated], *(p for j, p in enumerate(group["parts"]) if j != treated)]
    means = np.vstack([_wavg(Y, side, weights) for side in sides])
    a, b = means[0], means[1:].mean(axis=0)
    flat = means[:, e_idx] - means[:, e_idx].mean(axis=1, keepdims=True)
    named = [[names[i] for i in side] for side in sides]
    gap_var = float(sum(((flat[i] - flat[j]) ** 2).sum() for i, j in ((0, 1), (0, 2), (1, 2))) / 4.0)
    return SupergeoPair(
        treatment=named[0], control=named[1] + named[2], controls=named[1:], treated_part=int(treated),
        gap_variance=gap_var,
        parallelism_r2=float(1.0 - relative_gap(gap_var, *means[:, e_idx])),
        treatment_mean=a, control_mean=b,
        gap_level=float((a - b)[b_idx].mean()),
        holdout_resid=_holdout_resid(a, b, e_idx, b_idx, augment, trend),
        ratio_resid=_holdout_resid(a, b, e_idx, b_idx, False, False),
        first_half_treated=bool(treated == 0),
    )


def run_triplets(inputs: PangeoInputs, *, max_supergeo_size: int, min_pairs: int = 1, objective: str = "trajectory",
                 recency_decay: float = 0.97, frac_E: float = 0.7, compute_power: bool = True,
                 power_target: float = 0.80, power_alpha: float = 0.05,
                 power_post_periods: Optional[Sequence[int]] = None, att_augment: bool = True, att_trend: bool = False,
                 assignment_seed: int = 0, verbose: bool = False) -> PangeoResults:
    """Design every arm of ``inputs`` in groups of three supergeos and draw the treated one of each.

    ``max_supergeo_size`` (1 or 2) is the most markets a supergeo holds and ``min_pairs`` the fewest groups an arm is
    split into. The other arguments are the pairs' (:func:`.pipeline.run_pangeo`), and mean the same here. The
    configuration refuses the options this path does not read.

    Raises :class:`MlsynthConfigError` or :class:`MlsynthDataError`, naming the arm, when no design fits it."""
    seed = _check_seed(assignment_seed)
    objective = cost_name(objective)
    Y, names, weights = inputs.Y, inputs.unit_names, inputs.weights
    e_idx, b_idx, holdout = _windows(Y.shape[1], frac_E)
    rows = _strata.cost_rows(Y[:, e_idx], objective, weights=_period_weights(objective, e_idx.size, recency_decay))

    chosen: Dict = {}
    diagnostics: Dict = {}
    for arm, idx in inputs.arm_units.items():
        try:
            chosen[arm], diagnostics[arm] = solve_triplets(
                idx, rows[idx], max_supergeo_size, min_groups=min_pairs,
                unit_weights=None if weights is None else weights[idx], verbose=verbose)
        except (MlsynthConfigError, MlsynthDataError) as exc:
            raise type(exc)(f"PANGEO: arm {arm!r}: {exc}") from exc

    arm_designs, assignment = {}, {}
    for (arm, groups), J in zip(chosen.items(), _draws([len(g) for g in chosen.values()], seed)):
        pairs = [_build_group(g, int(j), Y, names, weights, e_idx, b_idx, att_augment, att_trend)
                 for g, j in zip(groups, J)]
        pairs.sort(key=lambda p: p.gap_variance)
        treated, control = ([u for p in pairs for u in side(p)] for side in (lambda p: p.treatment, lambda p: p.control))
        assignment.update({u: "treatment" for u in treated})
        assignment.update({u: "control" for u in control})
        r2 = [p.parallelism_r2 for p in pairs if np.isfinite(p.parallelism_r2)]
        arm_designs[arm] = ArmDesign(
            arm=arm, pairs=pairs, n_units=int(inputs.arm_units[arm].size),
            total_gap_variance=float(sum(p.gap_variance for p in pairs)),
            mean_parallelism_r2=float(np.mean(r2)) if r2 else np.nan, treatment_units=treated, control_units=control)

    unproved = [arm for arm, d in diagnostics.items() if d["status"] != "optimal"]
    metadata = {
        "n_arms": len(inputs.arm_units),
        "arm_sizes": {a: int(idx.size) for a, idx in inputs.arm_units.items()},
        "max_supergeo_size": int(max_supergeo_size),
        "T_pre": int(Y.shape[1]),
        "solver": "exact search over groups of three supergeos" + (
            f"; not proved the cheapest in {len(unproved)} of {len(diagnostics)} arms" if unproved else ""),
        "heuristic_arms": unproved,
        "solver_diagnostics": diagnostics,
        "objective": option_name(objective),
        "recency_decay": recency_decay if objective == "weighted" else None,
        "frac_E": frac_E,
        "n_estimation": int(e_idx.size),
        "n_holdout": int(b_idx.size) if holdout else 0,
        "att_augment": att_augment,
        "att_trend": att_trend,
    }
    power = compute_pangeo_power(
        arm_designs, post_periods=power_post_periods, alpha=power_alpha, power_target=power_target,
        unit_weights=None if weights is None else dict(zip(names, map(float, weights)))) if compute_power else None
    return PangeoResults(
        arm_designs=arm_designs, max_supergeo_size=int(max_supergeo_size), supergeos_per_group=3,
        assignment=assignment, selected_units=[u for u, side in assignment.items() if side == "treatment"],
        time_labels=inputs.time_labels, metadata=metadata, power=power, assignment_seed=seed,
        mip_reports={arm: MipSolveReport.from_diagnostics(d) for arm, d in diagnostics.items()},
    )
