"""The series a PANGEO design is read on.

At each level, the program and each arm, three series describe a design: the treated aggregate, the control
aggregate, and the augmented-DiD prediction of the first from the second (Li & Van den Bulte 2022). The treated
aggregate against its prediction is the picture of how parallel the design's halves ran before the experiment and,
once the experiment has run, of the effect.

Both fits return them on ``PangeoResults.series``. The two builders below read one set of pair records
(:func:`.effects._pair_records`), so a pair has the same share in a design-only fit and in a fit with post rows:
its markets' total weight, both halves. A design-only fit is the case of no post period, and its series are the
other fit's cut to the pre-period.
"""

from __future__ import annotations

import numpy as np

from ...exceptions import MlsynthDataError
from .effects import _pair_records, _stack, adid_counterfactual
from .structures import LevelSeries, PangeoSeries


def _level(level: str, recs, n_pre: int, augment: bool, trend: bool) -> LevelSeries:
    """One level's series from its pairs' records."""
    w, paths_t, paths_c = _stack(recs)
    treated, control = w @ paths_t, w @ paths_c
    return LevelSeries(level=level, treated=treated, control=control, pair_weights=w,
                       counterfactual=adid_counterfactual(treated, control, n_pre, augment, trend))


def design_series(results, inputs, *, augment: bool, trend: bool) -> PangeoSeries:
    """The series of a design with no post period.

    Parameters
    ----------
    results : PangeoResults
        The design.
    inputs : PangeoInputs
        The pre-period panel it was made on, with the unit weights.
    augment, trend : bool
        The form of the augmented DiD, as ``att_augment`` and ``att_trend`` set it for the effects.

    Raises
    ------
    MlsynthDataError
        An arm has no pair.
    """
    pos = {u: i for i, u in enumerate(inputs.unit_names)}
    panel = np.asarray(inputs.Y, dtype=float)
    no_post = np.empty((panel.shape[0], 0))
    # Groups of three are rebuilt from the panel, as the effects rebuild them; pairs keep the design's own paths.
    of_three = any(p.controls is not None for d in results.arm_designs.values() for p in d.pairs)
    by_arm = {}
    for arm, design in results.arm_designs.items():
        if not design.pairs:
            raise MlsynthDataError(f"PANGEO: arm {arm!r} has no pair, so it has no series.")
        by_arm[arm] = _pair_records(design, pos, no_post, inputs.weights, panel if of_three else None)
    n_pre = int(panel.shape[1])
    return PangeoSeries(
        program=_level("program", [r for recs in by_arm.values() for r in recs], n_pre, augment, trend),
        arms={arm: _level(str(arm), recs, n_pre, augment, trend) for arm, recs in by_arm.items()},
        time_labels=np.asarray(inputs.time_labels), n_pre=n_pre)


def realized_series(effects, time_labels, n_pre: int) -> PangeoSeries:
    """The series of a design with post rows: those its effects were computed on.

    With ``adjust_covariates`` they are of the adjusted outcome, as the effects are.

    Parameters
    ----------
    effects : PangeoEffects
        The fit's effects.
    time_labels : array-like
        The label of every period, the pre-period's and then the post-period's.
    n_pre : int
        The pre-periods.
    """
    def level(e) -> LevelSeries:
        return LevelSeries(level=e.level, treated=e.observed, control=e.control,
                           counterfactual=e.counterfactual, pair_weights=e.pair_weights)
    return PangeoSeries(program=level(effects.program), arms={arm: level(e) for arm, e in effects.arms.items()},
                        time_labels=np.asarray(time_labels), n_pre=int(n_pre))
