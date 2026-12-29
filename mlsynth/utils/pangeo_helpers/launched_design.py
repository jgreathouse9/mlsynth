"""The launched design (:mod:`.launched`) on the analysis run's panel, as the result every other step reads.

The groups and the treated supergeos are the table's. Their paths, gaps and parallelism are measured on every pre-period
week of the panel at hand, which holds weeks the design run did not have. Which of the weeks the design read is not known
here, so its pairs claim no residuals from weeks it did not read; the noise of held-out weeks comes from the design
:func:`.refit.design` has judged.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .launched import join_strata, place
from .parallelism import option_name
from .pipeline import _build_pair, _estimand
from .setup import PangeoInputs
from .structures import ArmDesign, PangeoResults, SupergeoPair
from .triplet_design import _build_group


def _left_out(arm: Any, n_units: int, groups: List[SupergeoPair], excluded: List[Any]) -> Dict[str, Any]:
    """How many pairs the design left out, and what the estimate then refers to. One market of an odd arm in pairs is
    the one no design could hold, and restates nothing."""
    kept = n_units - len(excluded)
    pairs = all(p.controls is None and len(p.treatment) == len(p.control) == 1 for p in groups)
    dropped = n_units // 2 - len(groups) if pairs else 0
    if not excluded or (pairs and dropped == 0):
        return dict(excluded_pairs=0, estimand=None)
    return dict(excluded_pairs=dropped, estimand=_estimand(
        arm, kept, f"{dropped} pairs ({len(excluded)} markets)" if pairs else f"{len(excluded)} markets"))


def read_launched(inputs: PangeoInputs, table: pd.DataFrame, *, objective: str, frac_E: float, att_augment: bool,
                  att_trend: bool) -> PangeoResults:
    """The design of ``table`` on ``inputs``. The other arguments are the caller's settings, recorded on the metadata.

    Raises :class:`MlsynthDataError`, naming the market, the group or the arm, when the table does not fit the panel."""
    Y, names, weights = inputs.Y, inputs.unit_names, inputs.weights
    every = np.arange(Y.shape[1])
    arms: Dict[Any, ArmDesign] = {}
    assignment: Dict[Any, str] = {}
    merged: Dict[Any, Dict[Any, List[Any]]] = {}
    for arm, placed in place(table, names, inputs.arm_of).items():
        strata, sizes = [None] * len(placed.groups), {}
        if inputs.cells:
            strata, sizes, joined = join_strata(inputs.cells[arm], placed.groups, inputs.small_strata == "merge")
            if joined:
                merged[arm] = joined
        pairs = []
        for (_, parts, treated), stratum in zip(placed.groups, strata):
            if len(parts) == 3:
                pairs.append(_build_group({"parts": parts}, treated, Y, names, weights, every, every, att_augment,
                                          att_trend))
                continue
            pairs.append(_build_pair(
                {"side_a": parts[treated], "side_b": parts[1 - treated], "stratum": stratum}, Y, names, every.size,
                inputs.covariates, inputs.covariate_scales, inputs.covariate_names, e_idx=every, b_idx=every,
                unit_weights=weights, att_augment=att_augment, att_trend=att_trend, first_half_treated=treated == 0,
                points=inputs.coordinates))
        pairs.sort(key=lambda p: p.gap_variance)
        for p in pairs:
            assignment.update({u: "treatment" for u in p.treatment})
            assignment.update({u: "control" for u in p.control})
        r2 = [p.parallelism_r2 for p in pairs if np.isfinite(p.parallelism_r2)]
        excluded = [names[i] for i in sorted(placed.excluded)]
        n = int(inputs.arm_units[arm].size)
        arms[arm] = ArmDesign(
            arm=arm, pairs=pairs, n_units=n, total_gap_variance=float(sum(p.gap_variance for p in pairs)),
            mean_parallelism_r2=float(np.mean(r2)) if r2 else np.nan,
            treatment_units=[u for p in pairs for u in p.treatment], control_units=[u for p in pairs for u in p.control],
            excluded_units=excluded, stratum_sizes=sizes, **_left_out(arm, n, pairs, excluded))
    groups = [p for d in arms.values() for p in d.pairs]
    largest = max(len(side) for p in groups for side in (p.treatment, *(p.controls or [p.control])))
    apart = [p.centroid_distance_km for p in groups if p.centroid_distance_km is not None]
    return PangeoResults(
        arm_designs=arms, max_supergeo_size=largest, supergeos_per_group=groups[0].n_supergeos, assignment=assignment,
        selected_units=[u for u, side in assignment.items() if side == "treatment"], time_labels=inputs.time_labels,
        design_source="launched", excluded_units=[u for d in arms.values() for u in d.excluded_units],
        merged_strata=merged, metadata={
            "n_arms": len(arms),
            "arm_sizes": {a: d.n_units for a, d in arms.items()},
            "max_supergeo_size": largest,
            "T_pre": int(every.size),
            "solver": "none: the groups and the treated halves are launched_design's",
            "heuristic_arms": [],
            "solver_diagnostics": {},
            "strata": list(inputs.strata_names) if inputs.cells else None,
            "merged_strata": {arm: dict(record) for arm, record in merged.items()},
            "objective": option_name(objective),
            "covariates": list(inputs.covariate_names) if inputs.covariates is not None else None,
            "coordinates": list(inputs.coordinate_names) if inputs.coordinates is not None else None,
            "mean_centroid_distance_km": float(np.mean(apart)) if apart else None,
            "frac_E": frac_E,
            "n_estimation": int(every.size),
            "n_holdout": 0,
            "att_augment": att_augment,
            "att_trend": att_trend,
        })
