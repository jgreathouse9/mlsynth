"""Helpers for PANGEO -- parallel-trends supergeo experimental design.

PANGEO keeps the Supergeo (Chen et al. 2023) set-partitioning MIP but
replaces its scalar sum-matching objective with a **difference-in-
differences parallelism** score on the full pre-period trajectory: within
each treatment arm it partitions the geos into supergeo pairs whose
treatment/control halves run as parallel as possible before treatment,
so a later DiD/synthetic-control analysis enjoys clean parallel trends.

Module layout:

* :mod:`.parallelism` -- DiD pre-period gap-variance / R^2 scoring and
  admissible-pair enumeration.
* :mod:`.mip` -- the cvxpy/HiGHS set-partitioning MIP.
* :mod:`.columns` -- every candidate group scored in compiled code, the root
  LP bound, and the groups it cannot exclude handed to the MIP.
* :mod:`.setup` -- historical-panel ingestion + per-arm pools.
* :mod:`.pipeline` -- :func:`run_pangeo` dispatcher.
* :mod:`.refit` -- the design judged on held-out weeks, then the one returned,
  made on every pre-period week.
* :mod:`.launched` -- the design an experiment ran, read from its table.
* :mod:`.launched_design` -- that design on the analysis run's panel.
* :mod:`.held_out_parallelism` -- how parallel the groups are on weeks the
  design did not read.
* :mod:`.time_based` -- the MDE and test read from held-out weeks, not coins.
* :mod:`.sensitivity` -- the estimate beside the largest gap seen over an
  untreated run of the experiment's length.
* :mod:`.simulation` -- seasonal factor-model sales generator.
* :mod:`.structures` -- :class:`PangeoResults`, :class:`ArmDesign`,
  :class:`SupergeoPair`.
"""

from __future__ import annotations

from .effects import (
    AttEstimate,
    PangeoEffects,
    adid_counterfactual,
    compute_pangeo_effects,
)
from .parallelism import (
    covariate_imbalance,
    enumerate_candidate_pairs,
    gap_variance,
    parallelism_r2,
)
from .pipeline import run_pangeo
from .power import (
    MDEPoint,
    PangeoPower,
    PowerCurve,
    TrimmedMatchPower,
    compute_pangeo_power,
)
from .sensitivity import DriftSensitivity
from .series import design_series, realized_series
from .setup import PangeoInputs, build_post_matrix, prepare_pangeo_inputs
from .simulation import make_seasonal_sales_panel
from .structures import (
    ArmDesign,
    HeldOutParallelism,
    LevelSeries,
    PangeoResults,
    PangeoSeries,
    SupergeoPair,
    ValidationDesign,
)
from .time_based import TimeBasedInference, TimeBasedMDE
from .trimmed_power import simulate_trimmed_power

__all__ = [
    "ArmDesign",
    "AttEstimate",
    "HeldOutParallelism",
    "DriftSensitivity",
    "LevelSeries",
    "MDEPoint",
    "PangeoEffects",
    "PangeoInputs",
    "PangeoPower",
    "PangeoResults",
    "PangeoSeries",
    "PowerCurve",
    "SupergeoPair",
    "TimeBasedInference",
    "TimeBasedMDE",
    "TrimmedMatchPower",
    "ValidationDesign",
    "build_post_matrix",
    "adid_counterfactual",
    "compute_pangeo_effects",
    "compute_pangeo_power",
    "covariate_imbalance",
    "design_series",
    "enumerate_candidate_pairs",
    "gap_variance",
    "make_seasonal_sales_panel",
    "parallelism_r2",
    "prepare_pangeo_inputs",
    "realized_series",
    "run_pangeo",
    "simulate_trimmed_power",
]
