"""Panel ingestion for the PANGEO design estimator.

Pivots a historical (pre-treatment) long panel into a wide
``units x time`` outcome matrix and records each unit's treatment-arm
eligibility from a single categorical ``arm`` column (values ``A``, ``B``,
... ). The design is run independently within each arm, and, when ``strata``
are named, within each stratum of each arm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ...exceptions import MlsynthConfigError, MlsynthDataError
from ..datautils import geoex_dataprep
from .distance import chord_coordinates


@dataclass(frozen=True)
class PangeoInputs:
    """Preprocessed pre-treatment panel for PANGEO.

    Attributes
    ----------
    Y : np.ndarray
        Pre-period outcomes, shape ``(N, T)``; rows = units in
        ``unit_names`` order.
    unit_names : list
        Length-``N`` unit identifiers.
    time_labels : np.ndarray
        Length-``T`` time labels.
    arm_of : dict
        ``{unit_name: arm_label}``.
    arm_units : dict
        ``{arm_label: np.ndarray of row indices}`` (the arm's geo pool).
    covariates : np.ndarray or None
        Baseline covariate matrix, shape ``(N, M)`` aligned with
        ``unit_names`` rows (``None`` if no covariates requested).
    covariate_names : list
        Length-``M`` covariate column names (empty if none).
    covariate_scales : np.ndarray or None
        Length-``M`` cross-unit standard deviations used to standardize the
        covariate imbalance (``None`` if no covariates).
    weights : np.ndarray or None
        Length-``N`` per-unit aggregation weights (e.g. population) aligned
        with ``unit_names`` (``None`` = equal weights). Used for both the
        supergeo mean trajectory in the design and the downstream ATT.
    coordinates : np.ndarray or None
        Each unit's point on the unit sphere, shape ``(N, 3)`` aligned with
        ``unit_names`` (:func:`.distance.chord_coordinates` of its latitude
        and longitude). ``None`` when no coordinates were given.
    coordinate_names : list
        The latitude column and the longitude column (empty if none).
    distance_weight : float
        The weight of the distance term in a pair's cost (:mod:`.distance`).
        At 0, the default and the value without coordinates, the distances
        are reported and the cost is unchanged.
    weight_name : str or None
        Name of the weight column (``None`` if equal weights).
    strata_names : list
        The strata columns, from broad to fine (empty without strata).
    stratum_of : dict
        ``{unit_name: stratum_label}``: the label of the one strata column, or
        the tuple of labels from broad to fine of several (empty without
        strata).
    cells : dict
        ``{arm_label: {stratum_label: np.ndarray of row indices}}``: each
        arm's units cut at the finest strata column, a partition of
        ``arm_units[arm]`` (empty without strata). No supergeo pair crosses a
        cell.
    merged_strata : dict
        ``{arm_label: {merged_label: [stratum_label, ...]}}``: the strata of an
        arm too small to hold a pair and the strata they were merged into, the
        merged label being the tuple of the labels it took in (empty until
        ``run_pangeo`` merges them under ``small_strata="merge"``).
    small_strata : str
        ``"raise"`` or ``"merge"``: whether a cell of one unit was refused at
        setup or is left for ``run_pangeo`` to merge.
    """

    Y: np.ndarray
    unit_names: List[Any]
    time_labels: np.ndarray
    arm_of: Dict[Any, Any]
    arm_units: Dict[Any, np.ndarray]
    covariates: Optional[np.ndarray] = None
    covariate_names: List[str] = field(default_factory=list)
    covariate_scales: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    weight_name: Optional[str] = None
    coordinates: Optional[np.ndarray] = None
    coordinate_names: List[str] = field(default_factory=list)
    distance_weight: float = 0.0
    strata_names: List[str] = field(default_factory=list)
    stratum_of: Dict[Any, Any] = field(default_factory=dict)
    cells: Dict[Any, Dict[Any, np.ndarray]] = field(default_factory=dict)
    merged_strata: Dict[Any, Dict[Any, List[Any]]] = field(default_factory=dict)
    small_strata: str = "raise"


def _cut_into_cells(df, unitid, strata, unit_names, arm_units, min_units, refuse_small=True):
    """Each unit's stratum label and each arm's cells, from the strata columns ``strata`` (broad to fine).

    A label is the value of the one column, or the tuple of the columns' values. Refused: a label missing, a label
    changing within a unit, a finer label under two broader ones (the columns must nest, so that "inside a state" is
    also "inside its region"), and, with ``refuse_small``, a cell of an arm with fewer than ``min_units`` units, which
    cannot hold a pair."""
    if df[strata].isna().any().any():
        raise MlsynthDataError(f"Strata column(s) {strata} hold missing labels.")
    per_unit = df.groupby(unitid, observed=True)[strata]
    if (per_unit.nunique() > 1).any().any():
        raise MlsynthDataError("A strata column varies within a unit over time.")
    first = per_unit.first()
    paths = {u: tuple(first.loc[u]) for u in unit_names}
    for depth in range(1, len(strata)):
        above: Dict[Any, tuple] = {}
        for path in paths.values():
            if above.setdefault(path[depth], path[:depth]) != path[:depth]:
                raise MlsynthDataError(
                    f"Label {path[depth]!r} of strata column {strata[depth]!r} sits under more than one label of "
                    f"{strata[depth - 1]!r}; the strata columns must nest (qualify the label if two places share "
                    f"a name).")
    stratum_of = {u: (path[0] if len(strata) == 1 else path) for u, path in paths.items()}
    cells: Dict[Any, Dict[Any, np.ndarray]] = {}
    for arm, idx in arm_units.items():
        rows: Dict[Any, list] = {}
        for i in idx:
            rows.setdefault(stratum_of[unit_names[int(i)]], []).append(int(i))
        cells[arm] = {label: np.array(r, dtype=int) for label, r in rows.items()}
    small = [(arm, label) for arm, c in cells.items() for label, r in c.items() if r.size < min_units]
    if small and refuse_small:
        raise MlsynthConfigError(
            f"Strata {small} (arm, stratum) have fewer than {min_units} units; cannot form a supergeo pair. Pass "
            f"small_strata='merge' to merge each into the stratum under the same parent it costs least to join.")
    return stratum_of, cells


def _read_coordinates(df: pd.DataFrame, unitid: str, coordinates: Sequence[str], unit_names) -> np.ndarray:
    """Each unit's point on the unit sphere, rows in ``unit_names`` order, from the latitude and longitude columns
    ``coordinates`` (degrees). Refused: a column that is absent or not numeric, a missing or non-finite value, a
    position that changes within a unit, a latitude outside -90 to 90 and a longitude outside -180 to 180."""
    names = list(coordinates)
    if len(names) != 2 or names[0] == names[1]:
        raise MlsynthConfigError(f"coordinates names two columns, the latitude then the longitude, not {names!r}.")
    for col in names:
        if col not in df.columns:
            raise MlsynthDataError(f"Coordinate column {col!r} missing.")
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            raise MlsynthDataError(f"Coordinate column {col!r} must be numeric: degrees of latitude or longitude.")
    values = df[names].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise MlsynthDataError(f"Coordinate column(s) {names} hold missing or non-finite values.")
    per_unit = df.groupby(unitid, observed=True)
    moved = [col for col in names if per_unit[col].nunique().max() > 1]
    if moved:
        raise MlsynthDataError(f"Coordinate column(s) {moved} varies within a unit over time; a market has one "
                               "position.")
    where = per_unit[names].first().loc[unit_names].to_numpy(dtype=float)
    lat, lon = where[:, 0], where[:, 1]
    if (np.abs(lat) > 90.0).any() or (np.abs(lon) > 180.0).any():
        raise MlsynthDataError(
            f"coordinates are read as degrees: {names[0]!r} a latitude from -90 to 90 and {names[1]!r} a longitude "
            "from -180 (west) to 180 (east).")
    return chord_coordinates(lat, lon)


def prepare_pangeo_inputs(
    df: pd.DataFrame,
    outcome: str,
    arm: str,
    unitid: str,
    time: str,
    min_units_per_arm: int = 2,
    covariates: Optional[List[str]] = None,
    standardize_covariates: bool = True,
    weight_col: Optional[str] = None,
    strata: Optional[Sequence[str]] = None,
    small_strata: str = "raise",
    coordinates: Optional[Sequence[str]] = None,
    distance_weight: float = 0.0,
) -> PangeoInputs:
    """Pivot a historical panel into :class:`PangeoInputs`.

    Parameters
    ----------
    df : pd.DataFrame
        Balanced pre-treatment long panel; one row per ``(unit, time)``.
    outcome : str
        Historical outcome column (e.g. sales).
    arm : str
        Single categorical column naming each geo's eligible treatment arm
        (e.g. values ``A``/``B``/``C``). Units are designed within their arm.
    unitid, time : str
        Unit-id and time column names.
    min_units_per_arm : int
        Minimum geos required per arm to form at least one supergeo pair.
    covariates : list of str, optional
        Baseline covariate columns to balance across supergeo halves. Each
        unit's covariate value is its mean over the panel (so a column that
        varies over time is reduced to a per-unit baseline level).
    standardize_covariates : bool
        Divide each covariate's imbalance by its cross-unit std (default).
        With ``False`` the raw scale is used (``scales = 1``).
    weight_col : str, optional
        Per-unit aggregation weight column (e.g. population), constant within
        a unit. Makes the supergeo aggregate a weighted average; ``None``
        (default) gives equal weights.
    strata : sequence of str, optional
        Columns naming each unit's stratum, from broad to fine (one column, or
        regions then states within them), constant within a unit. Each arm is
        cut at the finest column into cells, and no supergeo pair crosses a
        cell. The columns must nest, and every cell needs
        ``min_units_per_arm`` units unless ``small_strata`` is ``"merge"``.
    small_strata : {"raise", "merge"}
        ``"raise"`` (default) refuses a cell of fewer than
        ``min_units_per_arm`` units; ``"merge"`` keeps it for ``run_pangeo``,
        which merges it into a sibling on the estimation window
        (:func:`.strata.merge_small_cells`).
    coordinates : sequence of str, optional
        The latitude column and the longitude column, in degrees, constant
        within a unit. With them each pair reports the distance between its
        halves, and with a positive ``distance_weight`` each pair's cost
        gains the distance term of :mod:`.distance`.
    distance_weight : float
        The term's weight, 0 or more. At 0 (default) the distances are
        reported and no cost changes. Read only with ``coordinates``.
    """
    if small_strata not in ("raise", "merge"):
        raise ValueError(f"small_strata must be 'raise' or 'merge', not {small_strata!r}.")
    if not (isinstance(distance_weight, (int, float)) and not isinstance(distance_weight, bool)
            and math.isfinite(distance_weight) and distance_weight >= 0.0):
        raise MlsynthConfigError(f"distance_weight must be a finite number, 0 or more, not {distance_weight!r}.")
    if coordinates is None and distance_weight != 0.0:
        raise MlsynthConfigError("distance_weight needs the markets' coordinates: pass coordinates=[latitude column, "
                                 "longitude column].")
    for col in (outcome, arm, unitid, time):
        if col not in df.columns:
            raise MlsynthDataError(f"Required column {col!r} missing.")
    if weight_col is not None and weight_col not in df.columns:
        raise MlsynthDataError(f"Weight column {weight_col!r} missing.")
    for col in covariates or []:
        if col not in df.columns:
            raise MlsynthDataError(f"Covariate column {col!r} missing.")
    strata = list(strata) if strata is not None else []
    for col in strata:
        if col not in df.columns:
            raise MlsynthDataError(f"Strata column {col!r} missing.")

    # geoex_dataprep refuses a duplicate or absent unit-period and a missing or
    # non-finite outcome, and returns the (T, N) outcome matrix.
    panel = geoex_dataprep(df, unitid, time, outcome)
    time_labels = np.asarray(panel["time_labels"])
    unit_names = sorted(panel["Ywide"].columns)
    if len(unit_names) < 2:
        raise MlsynthDataError("PANGEO needs at least 2 units.")
    Y = np.ascontiguousarray(panel["Ywide"][unit_names].to_numpy(dtype=float).T)

    # Arm membership is time-invariant per unit.
    arm_by_unit = df.groupby(unitid, observed=True)[arm].agg(lambda s: s.iloc[0])
    if df.groupby(unitid, observed=True)[arm].nunique().max() > 1:
        raise MlsynthDataError("The arm column varies within a unit over time.")
    arm_of = {u: arm_by_unit.loc[u] for u in unit_names}

    arm_units: Dict[Any, np.ndarray] = {}
    for i, u in enumerate(unit_names):
        arm_units.setdefault(arm_of[u], []).append(i)
    arm_units = {a: np.array(idx, dtype=int) for a, idx in arm_units.items()}

    small = [a for a, idx in arm_units.items() if idx.size < min_units_per_arm]
    if small:
        raise MlsynthConfigError(
            f"Arm(s) {small} have fewer than {min_units_per_arm} units; "
            "cannot form a supergeo pair."
        )

    stratum_of: Dict[Any, Any] = {}
    cells: Dict[Any, Dict[Any, np.ndarray]] = {}
    if strata:
        stratum_of, cells = _cut_into_cells(df, unitid, strata, unit_names, arm_units, min_units_per_arm,
                                            refuse_small=small_strata == "raise")

    cov = None
    cov_names: List[str] = []
    cov_scales = None
    if covariates:
        if df[covariates].isna().any().any():
            raise MlsynthDataError("Covariate column(s) contain NaN values.")
        cov_names = list(covariates)
        baseline = df.groupby(unitid, observed=True)[cov_names].mean()
        cov = baseline.loc[unit_names].to_numpy(dtype=float)  # (N, M)
        if standardize_covariates:
            scales = cov.std(axis=0, ddof=0)
            cov_scales = np.where(scales > 1e-12, scales, 1.0)
        else:
            cov_scales = np.ones(cov.shape[1])

    points = None if coordinates is None else _read_coordinates(df, unitid, coordinates, unit_names)

    weights = None
    if weight_col is not None:
        if df[weight_col].isna().any():
            raise MlsynthDataError("Weight column contains NaN values.")
        wser = df.groupby(unitid, observed=True)[weight_col].mean().loc[unit_names]
        weights = wser.to_numpy(dtype=float)
        if np.any(weights <= 0):
            raise MlsynthConfigError("Weight column must be strictly positive.")

    return PangeoInputs(
        Y=Y, unit_names=list(unit_names), time_labels=time_labels,
        arm_of=arm_of, arm_units=arm_units,
        covariates=cov, covariate_names=cov_names, covariate_scales=cov_scales,
        weights=weights, weight_name=weight_col,
        coordinates=points, coordinate_names=[] if coordinates is None else list(coordinates),
        distance_weight=0.0 if coordinates is None else float(distance_weight),
        strata_names=strata, stratum_of=stratum_of, cells=cells,
        small_strata=small_strata,
    )


def build_post_matrix(
    post_df: pd.DataFrame, inputs: PangeoInputs, outcome: str,
    unitid: str, time: str,
) -> "tuple[np.ndarray, np.ndarray]":
    """Read the post-treatment rows into a ``(N, T_post)`` outcome matrix
    aligned with ``inputs.unit_names``.

    Returns ``(Y_post, post_time_labels)``. Every design unit must appear in
    the post period. The rows are cut to the design's units and read through
    ``geoex_dataprep``, which refuses a duplicate or absent unit-period and a
    missing or non-finite outcome among them; a unit outside the design is
    ignored.
    """
    if outcome not in post_df.columns:
        raise MlsynthDataError(f"Required column {outcome!r} missing in post.")
    present = set(post_df[unitid].unique())
    missing = [u for u in inputs.unit_names if u not in present]
    if missing:
        raise MlsynthDataError(
            f"{len(missing)} design unit(s) absent from the post period."
        )
    design_rows = post_df[post_df[unitid].isin(inputs.unit_names)]
    panel = geoex_dataprep(design_rows, unitid, time, outcome)
    Y_post = np.ascontiguousarray(
        panel["Ywide"][list(inputs.unit_names)].to_numpy(dtype=float).T)
    return Y_post, np.asarray(panel["time_labels"])
