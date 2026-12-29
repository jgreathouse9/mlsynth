"""Orchestration for the PANGEO design estimator.

For each treatment arm: enumerate admissible supergeo pairs over the arm's
geos (scored by pre-period DiD parallelism), solve the set-partitioning
MIP to choose the exact-cover design of minimum total non-parallelism,
and assemble the per-arm supergeo pairs with their treatment/control
halves.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ...exceptions import MlsynthDataError
from . import budget as _budget
from . import distance as _distance
from . import columns as _columns
from . import effects as _effects
from .columns import score_columns, solve_exact
from .mip import solve_partition
from .pairs import choose_drop, exclusion_cap, holdout_criterion, pair_family, solve_pairs
from .parallelism import (
    _wavg,
    cost_name,
    gap_variance,
    option_name,
    parallelism_r2,
)
from . import power as _power
from .power import compute_pangeo_power
from .setup import PangeoInputs
from . import strata as _strata
from . import side_means as _side_means
from . import streamed as _streamed
from .structures import (ArmDesign, AutomaticStrataReport, BudgetLimitsReport, MipSolveReport, PangeoExcludedUnitWarning,
                         PangeoNoDesignError, PangeoResults, StrataPriceReport, SupergeoPair)

# The most markets one neighbourhood re-solve of the automatic strata holds (never more than two strata): 32, the
# size at which re-solving neighbourhoods across the strata of 16 cut the twin test's in-sample cost at masking 2.0
# from 1.160 to 1.113 times the exact whole-arm design, at about 1.3 times the time (roadmap, phase 4b).
NEIGHBOURHOOD = 32

# The most markets an automatic stratum holds unless max_stratum_size says otherwise. At the union limit (74 markets
# at Q = 2) a 160-market arm did not finish in 7,000 s, every re-solve of two strata near the limit of the exact
# path; with strata of 16 it took 77 s, and 212 markets 195 s, the neighbourhood re-solves lowering the in-sample
# cost by 2.9% and 5.3% (roadmap, phase 4b). On the twin test's panels strata of 16 also gave the lowest mean
# held-out cost (1.049 times the exact whole-arm design at masking 2.0, against 1.055 with strata of 22).
STRATUM = 16

# Upper bound on Q for automatic selection (bounds the candidate-pair
# enumeration when no Q is supplied; pass Q explicitly for large arms).
_AUTO_Q_CAP = 6


def _windows(T0: int, frac_E: float):
    """The estimation window E (where the split is optimised) and the held-out blank window B: ``(e_idx, b_idx,
    holdout)``. A panel too short to hold out uses every period for both."""
    n_E = int(round(frac_E * T0))
    if n_E < 2 or (T0 - n_E) < 2:
        return np.arange(T0), np.arange(T0), False
    return np.arange(n_E), np.arange(n_E, T0), True


def _period_weights(objective: str, n_E: int, recency_decay: float):
    """The recency weights of ``objective="weighted"`` over the estimation window, normalised to sum to its length;
    ``None`` for every other objective."""
    if objective != "weighted":
        return None
    raw = recency_decay ** (n_E - 1 - np.arange(n_E))
    return raw / raw.sum() * n_E


def _covariate_weights(inputs: PangeoInputs, covariate_weights):
    """Each covariate's weight in the cost, 1 unless named; ``None`` without covariates."""
    if inputs.covariates is None:
        return None
    cw = covariate_weights or {}
    return np.array([float(cw.get(name, 1.0)) for name in inputs.covariate_names])


def _cost_covariates(inputs: PangeoInputs, covariate_weights):
    """The covariate columns, scales and weights a pair's cost reads, ``(cov, scales, weights)``: the baseline
    covariates, and after them the three columns of the distance term when the inputs carry coordinates and a
    positive ``distance_weight`` (:func:`.distance.cost_columns`). All ``None`` with neither. The baseline
    covariates' own names, scales and reported differences stay ``inputs.covariate_*``."""
    cov, scales, w = inputs.covariates, inputs.covariate_scales, _covariate_weights(inputs, covariate_weights)
    if inputs.coordinates is None or not inputs.distance_weight > 0.0:
        return cov, scales, w
    points, s_d, w_d = _distance.cost_columns(inputs.coordinates, inputs.distance_weight)
    if cov is None:
        return points, s_d, w_d
    return np.hstack([cov, points]), np.concatenate([scales, s_d]), np.concatenate([w, w_d])


def _merge_small_strata(inputs: PangeoInputs, *, objective: str, frac_E: float, recency_decay: float,
                        covariate_weights) -> PangeoInputs:
    """The inputs with every cell too small to hold a pair merged into its least costly relative, on the rows the
    cost uses over the estimation window (:mod:`.strata`), and the merges recorded in ``merged_strata``. The inputs
    themselves when no cell is too small. ``stratum_of`` keeps the labels the strata columns give."""
    if not any(rows.size < 2 for cells in inputs.cells.values() for rows in cells.values()):
        return inputs
    objective = cost_name(objective)
    e_idx, _, _ = _windows(inputs.Y.shape[1], frac_E)
    cov, cov_scales, cov_w = _cost_covariates(inputs, covariate_weights)
    X = _strata.cost_rows(
        inputs.Y[:, e_idx], objective, weights=_period_weights(objective, e_idx.size, recency_decay),
        cov=cov, cov_scales=cov_scales, cov_weights=cov_w)
    cells, merged = {}, {}
    for arm, arm_cells in inputs.cells.items():
        cells[arm], record = _strata.merge_small_cells(arm_cells, X, depth=len(inputs.strata_names))
        if record:
            merged[arm] = record
    return dataclasses.replace(inputs, cells=cells, merged_strata=merged)


def _stratum_cap(max_supergeo_size: int, max_stratum_size: Optional[int]) -> int:
    """The most markets an automatic stratum holds: ``max_stratum_size``, or ``STRATUM`` when it is None, held to the
    largest size whose union with another of the same size the exact path scores (so every pair of strata can be
    re-solved), or, when no union of two strata of two markets fits, to the largest size that fits alone; never
    below 2."""
    def fits(n):
        return _columns.count_columns(n, max_supergeo_size) <= _columns.MAX_COLUMNS

    cap = 2
    if fits(4):
        while fits(2 * (cap + 1)):
            cap += 1
    else:
        while fits(cap + 1):
            cap += 1
    return max(2, min(cap, STRATUM if max_stratum_size is None else max_stratum_size))


def _automatic_sizes(idx, max_supergeo_size: int, max_stratum_size: Optional[int], min_pairs: int,
                     where: str) -> List[int]:
    """The automatic strata's sizes for the markets ``idx``: the fewest of at most :func:`_stratum_cap` markets, as
    equal as they can be. Raises when they cannot hold ``min_pairs`` pairs."""
    from ...exceptions import MlsynthConfigError

    sizes = _strata.split_sizes(int(idx.size), _stratum_cap(max_supergeo_size, max_stratum_size))
    fewest = sum(_columns.min_groups(s, max_supergeo_size, 1) for s in sizes)
    if min_pairs > fewest:
        raise MlsynthConfigError(
            f"min_pairs={min_pairs} exceeds the {fewest} pairs the automatic strata of {where} ({sizes} markets, "
            f"at max_supergeo_size={max_supergeo_size}) are sure to hold; lower min_pairs or raise max_stratum_size.")
    return sizes


def _design_on_automatic_strata(idx, exact, X, halves, max_supergeo_size: int, max_stratum_size: Optional[int],
                                min_pairs: int, where: str, affinity: Optional[np.ndarray] = None):
    """One arm's or stratum's design on automatic strata: ``(chosen, diagnostics, report)``.

    The markets ``idx`` are split into the fewest strata of at most :func:`_stratum_cap` markets, as equal as they
    can be, by balanced k-means on their rows of ``X`` (the rows the cost uses on the estimation window,
    :func:`.strata.cost_rows`); each stratum is designed by ``exact``, and passes of exact re-solves of pairs of
    strata keep a union's design when it costs less in sample (:func:`.strata.resolve_pairs`) and the design keeps
    ``min_pairs`` pairs. ``halves`` are the rows on the two halves of the estimation window: the strata fitted on each
    give the report's stability. The design carries no certificate (PANGEO_ROADMAP.md, phase 4b, "The twin test,
    measured": after the re-solves, random strata of the same sizes end within 1 to 3 points of these). Sweeps of
    exact re-solves over neighbourhoods of at most ``NEIGHBOURHOOD`` markets then let pairs cross the strata
    (:func:`.strata.resolve_neighbourhoods`).

    With ``affinity`` (the root LP's affinity of the markets ``idx``, :func:`.strata.affinity`), the k-means strata
    are a start: Kernighan-Lin passes move markets between them, in the same sizes, to keep the most affinity inside
    them (:func:`.strata.kl_partition`), so the markets the LP groups together share a stratum. On 64-market planted
    designs these strata gave the exact design before any re-solve where the cheap groups join dissimilar markets,
    and after the re-solves the cheapest or within 0.02 of the cheapest of four kinds of strata elsewhere
    (PANGEO_ROADMAP.md, phase 4b, "LP-guided strata on the planted design"). The report's ``stability`` is then None."""
    from ...exceptions import MlsynthConfigError

    if affinity is not None and np.shape(affinity) != (idx.size, idx.size):
        raise MlsynthConfigError(
            f"The affinity of {where} must be {idx.size} by {idx.size}, one row per market; got {np.shape(affinity)}.")
    cap = _stratum_cap(max_supergeo_size, max_stratum_size)
    sizes = _automatic_sizes(idx, max_supergeo_size, max_stratum_size, min_pairs, where)
    lab, W = _strata.balanced_kmeans(X[idx], sizes, seed=0)
    if affinity is None:
        first = _strata.balanced_kmeans(halves[0][idx], sizes, seed=0)[0]
        second = _strata.balanced_kmeans(halves[1][idx], sizes, seed=0)[0]
        method, stability, share = "kmeans", _strata.rand_agreement(first, second), None
    else:
        lab = _strata.kl_partition(affinity, lab, sizes)
        W = _strata.within(X[idx], lab)
        method, stability = "lp_affinity", None
        share = _strata.kept(affinity, lab) / (float(affinity.sum()) / 2.0)   # > 0: every LP group joins 2+ markets
    blocks = [[int(u) for u in idx[lab == j]] for j in range(len(sizes))]
    designs = [exact(b) for b in blocks]
    blocks, designs, rec = _strata.resolve_pairs(
        blocks, designs, exact,
        fits=lambda m: _columns.count_columns(m, max_supergeo_size) <= _columns.MAX_COLUMNS,
        min_groups=min_pairs)
    limit = min(NEIGHBOURHOOD, 2 * cap)
    while limit > cap and _columns.count_columns(limit, max_supergeo_size) > _columns.MAX_COLUMNS:
        limit -= 1                                  # no larger neighbourhood than the exact path scores
    chosen, hood = _strata.resolve_neighbourhoods(
        [g for d in designs for g in d], X, exact, limit, min_groups=min_pairs)
    report = AutomaticStrataReport(
        sizes=list(sizes), within_ss=float(W), stability=stability, method=method, affinity_kept=share,
        passes=int(rec["passes"]), moves=int(rec["moves"]), cost_start=float(rec["cost_start"]),
        cost_after_pairs=float(rec["cost"]), neighbourhood_sweeps=int(hood["sweeps"]),
        neighbourhood_moves=int(hood["moves"]), cost=float(hood["cost"]))
    diagnostics = {"path": "automatic_strata", "strata_sizes": [len(b) for b in blocks],
                   "skipped_unions": int(rec["skipped"]), "excluded_units": [], "strata_method": method}
    return chosen, diagnostics, report


def _with_strata_price(call: dict) -> PangeoResults:
    """The design :func:`run_pangeo` was asked for, with ``strata_price``: each arm designed again across all its
    markets, at the Q the stratified design used and every other setting the same, and both designs' costs."""
    from ...exceptions import MlsynthConfigError

    inputs = call.pop("inputs")
    if not inputs.cells:
        raise MlsynthConfigError("compare_unstratified compares a stratified design with one across all markets; "
                                 "it needs strata.")
    call = {**call, "compare_unstratified": False}
    res = run_pangeo(inputs, **call)
    across = dataclasses.replace(inputs, cells={}, merged_strata={}, strata_names=[], stratum_of={})
    plain = run_pangeo(across, **{**call, "max_supergeo_size": res.max_supergeo_size, "compute_q_sweep": False})
    n_E, n_B = int(res.metadata["n_estimation"]), int(res.metadata["n_holdout"])
    T = int(res.metadata["T_pre"])
    e = np.arange(n_E)
    b = np.arange(n_E, n_E + n_B) if n_B else np.arange(T)

    def cost(design, window):
        return math.fsum(gap_variance(p.treatment_mean[window], p.control_mean[window]) for p in design.pairs)

    price = {}
    for arm, design in res.arm_designs.items():
        other = plain.arm_designs[arm]
        rep = plain.mip_reports.get(arm)
        price[arm] = StrataPriceReport(
            q=int(res.max_supergeo_size),
            stratified_cost=cost(design, e), unstratified_cost=cost(other, e),
            stratified_holdout_cost=cost(design, b), unstratified_holdout_cost=cost(other, b),
            stratified_pairs=len(design.pairs), unstratified_pairs=len(other.pairs),
            stratified_mde_pct=_mean_program_mde(res) if res.power is not None else None,
            unstratified_mde_pct=_mean_program_mde(plain) if plain.power is not None else None,
            unstratified_gap=None if rep is None or rep.proven_gap is None else float(rep.proven_gap))
    metadata = {**res.metadata, "strata_price": {arm: dataclasses.asdict(r) for arm, r in price.items()}}
    return res.model_copy(update={"strata_price": price, "metadata": metadata})


def _holdout_resid(yT, yC, e_idx, b_idx, augment, trend):
    """Held-out (DiD or augmented-DiD) residual on the blank window B.

    Fit the same counterfactual model the realised effect uses -- plain DiD
    (``yT - yC = d1 [+ g*t]``) or augmented DiD (``yT = d1 + d2*yC [+ g*t]``)
    -- on the estimation window E, then return the residual on B. Keeping the
    power model identical to the evaluation model makes the planning MDE and
    the realised SE use the same noise.
    """
    n = yT.size
    t = np.arange(n, dtype=float)
    cols = [np.ones(n)] + ([yC] if augment else []) + ([t] if trend else [])
    X = np.column_stack(cols)
    y = yT if augment else yT - yC
    XE = X[e_idx]
    # The same QR route the effects module uses, so a residual computed here
    # and an ATT reported there rest on the same fit.
    beta = np.linalg.lstsq(XE, y[e_idx], rcond=None)[0]
    return y[b_idx] - X[b_idx] @ beta


def _check_borders(borders, n: int) -> np.ndarray:
    """``borders`` as a boolean matrix: one row and column per panel market, symmetric."""
    from ...exceptions import MlsynthConfigError

    B = np.asarray(borders, dtype=bool)
    if B.shape != (n, n):
        raise MlsynthConfigError(f"borders must be {n} by {n}, one row and column per panel market; got {B.shape}.")
    if not np.array_equal(B, B.T):
        raise MlsynthConfigError("borders must be symmetric: two markets share a border or they do not.")
    return B


def _proved(diagnostics: dict, rel_gap: float, abs_gap: float) -> bool:
    """Whether a design is a proved optimum at zero gap (the automatic strata's design reports no status): then a
    group it holds with a border between its halves is one no design avoids (:func:`.columns.blocked_cost`)."""
    return diagnostics.get("status") == "optimal" and rel_gap == 0.0 and abs_gap == 0.0


def _check_halves_apart(chosen, borders, unit_names, where: str, proved: bool, q: int) -> None:
    """Raise when a group of ``chosen`` puts two markets that share a border in opposite halves: no design avoids it
    (``proved``), :class:`.structures.PangeoNoDesignError`; else the search did not find one that does,
    ``MlsynthEstimationError``."""
    if borders is None:
        return
    from ...exceptions import MlsynthEstimationError

    for g in chosen:
        for a in np.asarray(g["side_a"], dtype=int):
            for b in np.asarray(g["side_b"], dtype=int):
                if borders[a, b]:
                    pair = f"{unit_names[a]!r} and {unit_names[b]!r}"
                    if proved:
                        raise PangeoNoDesignError(
                            f"PANGEO: no design of {where} at max_supergeo_size={q} keeps every pair's halves apart: "
                            f"each puts two markets that share a border in opposite halves of one pair (the optimum "
                            f"puts {pair} there). Drop separate_halves, or allow larger halves (max_supergeo_size).")
                    raise MlsynthEstimationError(
                        f"PANGEO did not find a design of {where} that keeps every pair's halves apart: the design "
                        f"found puts {pair}, which share a border, in opposite halves of one pair, and it is not "
                        f"proved optimal at zero gap. Raise the search's node limits, set mip_rel_gap and "
                        f"mip_abs_gap to 0, or design the arm whole (max_stratum_size, certify_past_column_limit).")


def _check_spend_gap_input(spend_gap, n: int) -> Tuple[np.ndarray, float]:
    """``spend_gap`` as ``(spend, tau)``: one finite, nonnegative spend per panel market, summing to at most
    :data:`.columns.SPEND_LIMIT`, and ``tau`` in [0, 1)."""
    from ...exceptions import MlsynthConfigError, MlsynthDataError

    spend, tau = spend_gap
    S = np.asarray(spend, dtype=float)
    if S.shape != (n,):
        raise MlsynthConfigError(f"spend_gap needs one spend per panel market, {n}; got shape {S.shape}.")
    tau = float(tau)
    if not 0.0 <= tau < 1.0:
        raise MlsynthConfigError(f"max_pair_spend_gap must be in [0, 1); got {tau!r}.")
    if not np.isfinite(S).all():
        raise MlsynthDataError("The design's spends must be finite.")
    if (S < 0.0).any():
        raise MlsynthDataError("The design's spends must not be negative.")
    if not math.fsum(S) <= _columns.SPEND_LIMIT:
        raise MlsynthDataError("The design's spends sum past 2**1020, too large to compare halves; rescale spend_col "
                               "(max_pair_spend_gap reads ratios).")
    return S, tau


def _check_spend_gaps(chosen, spend_gap, unit_names, where: str, proved: bool, q: int) -> None:
    """Raise when a group of ``chosen`` splits with its halves' spend further apart than ``spend_gap``'s tau allows
    (:func:`.columns.split_meets_gap`): no design meets it (``proved``), :class:`.structures.PangeoNoDesignError`;
    else the search did not find one that does, ``MlsynthEstimationError``."""
    if spend_gap is None:
        return
    from ...exceptions import MlsynthEstimationError

    spend, tau = spend_gap
    for g in chosen:
        if _columns.split_meets_gap(spend, g["side_a"], g["side_b"], tau):
            continue
        sa, sb = (math.fsum(float(spend[int(u)]) for u in g[k]) for k in ("side_a", "side_b"))
        halves = " | ".join(", ".join(repr(unit_names[int(u)]) for u in g[k]) for k in ("side_a", "side_b"))
        split = f"{halves} (spend {sa:.6g} | {sb:.6g}, gap {abs(sa - sb) / (sa + sb):.3g})"
        if proved:
            raise PangeoNoDesignError(
                f"PANGEO: no design of {where} at max_supergeo_size={q} keeps every pair's halves' spend within "
                f"max_pair_spend_gap={tau}: each holds a group with no split that does (the optimum splits {split}). "
                f"Raise max_pair_spend_gap, or allow larger halves (max_supergeo_size).")
        raise MlsynthEstimationError(
            f"PANGEO did not find a design of {where} that keeps every pair's halves' spend within "
            f"max_pair_spend_gap={tau}: the design found splits {split}, and it is not proved optimal at zero gap. "
            f"Raise the search's node limits, set mip_rel_gap and mip_abs_gap to 0, or design the arm whole "
            f"(max_stratum_size, certify_past_column_limit).")


def _check_budget_input(budget, inputs, max_supergeo_size, exclude_pairs, checked: bool):
    """``budget`` as ``(spend, limits)``: one finite, nonnegative spend per panel market and a
    :class:`.budget.BudgetLimits`, None when no limit is set. The limits act on each arm as one problem, so strata and
    exclusion are refused. Unless ``checked`` (an inner design of the Q sweep, checked by the outer call), a cap or a
    floor no design of some arm can meet raises ``MlsynthConfigError`` (:func:`.budget.check_reachable`); an arm of
    pairs with an odd count leaves one market out, which the automatic choice of Q may use."""
    from ...exceptions import MlsynthConfigError

    spend, limits = budget
    if not limits.active:
        return None
    S = np.asarray(spend, dtype=float)
    if S.shape != (inputs.Y.shape[0],):
        raise MlsynthConfigError(f"budget needs one spend per panel market, {inputs.Y.shape[0]}; got shape {S.shape}.")
    if not np.all(np.isfinite(S)) or np.any(S < 0.0):
        raise MlsynthDataError("The design's spends must be finite and nonnegative.")
    for name, on in (("strata", bool(inputs.cells)), ("exclude_pairs", exclude_pairs != 0)):
        if on:
            raise MlsynthConfigError(f"{limits.named()} limit each arm's cut as one problem and are not built with "
                                     f"{name}.")
    if not checked:
        for arm, idx in inputs.arm_units.items():
            leave = idx.size % 2 == 1 and max_supergeo_size in (None, 1)
            _budget.check_reachable(S[idx], limits, leave_one_out=leave, where=f"arm {arm!r}")
    return S, limits


def _warn_excluded(arm, n_units: int, excluded) -> None:
    """Name each market left out of an arm's design, as a PangeoExcludedUnitWarning."""
    for unit in excluded:
        warnings.warn(
            f"PANGEO: arm {arm!r} has an odd number of units ({n_units}); {unit!r} is left out of "
            "the design so the rest pair at the least cost (results.excluded_units).",
            PangeoExcludedUnitWarning, stacklevel=3)


def _estimand(arm, markets: int, left_out: str) -> str:
    """What the estimate refers to when a design leaves markets out: the ``markets`` it kept."""
    return (f"the return (or effect) of the {markets} included markets of arm {arm!r}, weighted as the estimator "
            f"weights them; {left_out} are excluded at design time")


def _warn_pairs_excluded(arm, n_units: int, kept: int, dropped: int, excluded) -> str:
    """Warn that an arm's pairs were excluded at design time, and return the estimand it restates."""
    estimand = _estimand(arm, 2 * kept, f"{dropped} pairs ({len(excluded)} markets)")
    warnings.warn(
        f"PANGEO: arm {arm!r} excludes {dropped} of {n_units // 2} pairs at design time "
        f"({len(excluded)} of {n_units} markets left out, results.excluded_units). The estimate is {estimand}, "
        "not the full arm's, and differs from it when the return varies with market size: on the supergeo "
        "study's public panel, dropping 19 of 87 pairs moved the ratio by -0.15 when the return rose with size "
        "(PANGEO_ROADMAP.md, phase 5).",
        PangeoExcludedUnitWarning, stacklevel=3)
    return estimand


def _check_exclusion_scope(inputs, max_supergeo_size, mip_backend, borders, spend_gap, exclusion_spend,
                           exclude_pairs) -> None:
    """Exclusion is built for the pairs path on whole arms: refuse the rest (the config refuses it first)."""
    from ...exceptions import MlsynthConfigError
    if max_supergeo_size != 1 or mip_backend != "auto":
        raise MlsynthConfigError("exclude_pairs needs max_supergeo_size=1 and mip_backend='auto'.")
    for name, on in (("strata", bool(inputs.cells)), ("separate_halves", borders is not None),
                     ("max_pair_spend_gap", spend_gap is not None)):
        if on:
            raise MlsynthConfigError(f"exclude_pairs is not built with {name}.")
    if isinstance(exclude_pairs, dict) and set(exclude_pairs) != set(inputs.arm_units):
        raise MlsynthConfigError(f"exclude_pairs names the arms {sorted(map(str, exclude_pairs))}, not the panel's "
                                 f"{sorted(map(str, inputs.arm_units))}.")
    if exclude_pairs == "cv" and exclusion_spend is None:
        raise MlsynthConfigError("exclude_pairs='cv' needs the spend (exclusion_spend, from spend_col).")
    if exclusion_spend is not None and np.shape(exclusion_spend) != inputs.Y.shape:
        raise MlsynthDataError(
            f"exclusion_spend has shape {np.shape(exclusion_spend)}, not the panel's {inputs.Y.shape}.")


def _coin_flips(sizes: Sequence[int], seed: int):
    """One fair coin per supergeo pair, per arm: for arm sizes ``sizes`` (pairs
    per arm, in the panel's arm order), a list of boolean arrays, the k-th entry
    of the a-th array True when the k-th pair of arm a treats the half holding
    its first unit.

    The supergeo design randomizes within each pair, independently across
    pairs (Chen, Doudchenko, Jiang, Stein and Ying, "Supergeo design:
    generalized matching for geographic experiments", arXiv:2301.12044,
    section 3); that draw is the randomization the sign-flip test in
    ``effects.py`` inverts. One generator, seeded once, deals every arm's coins
    in turn, so two arms are not dealt the same sequence.
    """
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 2, size=int(k)).astype(bool) for k in sizes]


def _check_seed(seed) -> int:
    """The coins' seed, an integer (not a bool) from 0 to 2^63 - 1, or raise."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2 ** 63:
        from ...exceptions import MlsynthConfigError
        raise MlsynthConfigError(
            f"assignment_seed must be an integer from 0 to 2^63 - 1, not {seed!r}.")
    return int(seed)


def _orient(pair: dict, first_half_treated: bool) -> dict:
    """The pair with ``side_a`` the treated half: the half holding the pair's
    first unit (its lowest index) when ``first_half_treated``, the other half
    otherwise. The score is a function of the unordered split and is kept."""
    a, b = np.asarray(pair["side_a"]), np.asarray(pair["side_b"])
    first_in_a = a.min() < b.min()
    if first_in_a != bool(first_half_treated):
        a, b = b, a
    return {**pair, "side_a": a, "side_b": b}


def _build_pair(
    pair: dict, Y: np.ndarray, unit_names, T0: int,
    cov: Optional[np.ndarray] = None, cov_scales: Optional[np.ndarray] = None,
    cov_names=None, unit_weights: Optional[np.ndarray] = None,
    e_idx: Optional[np.ndarray] = None, b_idx: Optional[np.ndarray] = None,
    att_augment: bool = True, att_trend: bool = False,
    first_half_treated: bool = True,
    points: Optional[np.ndarray] = None,
) -> SupergeoPair:
    side_a, side_b = pair["side_a"], pair["side_b"]
    mean_a = _wavg(Y[:, :T0], side_a, unit_weights)   # full pre (for plotting)
    mean_b = _wavg(Y[:, :T0], side_b, unit_weights)
    gap = mean_a - mean_b
    # Design metrics are read off the estimation window E (what the split was
    # optimised on). The counterfactual gap level and the residual reservoir
    # come from the held-out blank window B -- it is excluded from the
    # optimisation (so the residuals are honest) and is the pre window closest
    # to the post period (so the level is not contaminated by gap drift).
    e_idx = np.arange(T0) if e_idx is None else e_idx
    b_idx = np.arange(T0) if b_idx is None else b_idx
    gap_level = float(gap[b_idx].mean())
    # Held-out reservoir for the power analysis: the residual of the *same*
    # counterfactual model the realised effect uses (plain DiD or augmented
    # DiD), fit on E and evaluated on the blank window B -- so the planning
    # MDE and the realised SE are built from the same noise.
    holdout_resid = _holdout_resid(mean_a, mean_b, e_idx, b_idx,
                                   att_augment, att_trend)
    # The reported return on ad spend divides plain DiD contrasts whatever the
    # ATT's model, so its minimum detectable value takes the plain DiD residual.
    ratio_resid = _holdout_resid(mean_a, mean_b, e_idx, b_idx, False, False)
    covariate_smd: Dict[str, float] = {}
    if cov is not None:
        smd = (_wavg(cov, side_a, unit_weights)
               - _wavg(cov, side_b, unit_weights)) / cov_scales
        covariate_smd = {name: float(v) for name, v in zip(cov_names, smd)}
    centroid_distance_km = None
    if points is not None:
        centroid_distance_km = _distance.EARTH_RADIUS_KM * _distance.centroid_distance(
            points, side_a, side_b, unit_weights)
    return SupergeoPair(
        treatment=[unit_names[i] for i in side_a],
        control=[unit_names[i] for i in side_b],
        gap_variance=float(gap_variance(mean_a[e_idx], mean_b[e_idx])),
        parallelism_r2=float(parallelism_r2(mean_a[e_idx], mean_b[e_idx])),
        treatment_mean=mean_a,
        control_mean=mean_b,
        covariate_smd=covariate_smd,
        centroid_distance_km=centroid_distance_km,
        gap_level=gap_level,
        holdout_resid=holdout_resid,
        ratio_resid=ratio_resid,
        first_half_treated=bool(first_half_treated),
        stratum=pair.get("stratum"),
    )


def run_pangeo(
    inputs: PangeoInputs,
    *,
    max_supergeo_size: Optional[int] = None,
    min_pairs: int = 1,
    fast: Optional[bool] = None,
    fast_candidates: int = 5,
    objective: str = "trajectory",
    recency_decay: float = 0.97,
    frac_E: float = 0.7,
    covariate_weights: Optional[Dict[str, float]] = None,
    compute_power: bool = True,
    power_target: float = 0.80,
    power_alpha: float = 0.05,
    power_post_periods: Optional[Sequence[int]] = None,
    att_augment: bool = True,
    att_trend: bool = False,
    q_selection: str = "mde_min",
    q_min_pairs: int = 1,
    q_pair_search: bool = False,
    compute_q_sweep: bool = False,
    mip_backend: str = "auto",
    mip_rel_gap: float = 0.0,
    mip_abs_gap: float = 0.0,
    assignment_seed: int = 0,
    certify_node_limit: Optional[int] = None,
    popmusic_node_limit: Optional[int] = None,
    noise_stop_block: Optional[int] = None,
    search_node_limit: Optional[int] = None,
    search_work_limit: Optional[int] = None,
    certify_work_limit: Optional[int] = None,
    popmusic_work_limit: Optional[int] = None,
    search_threads: Optional[int] = None,
    count_split: bool = True,
    odd_set_cuts: bool = True,
    max_stratum_size: Optional[int] = None,
    seed_exact_search: bool = True,
    compare_unstratified: bool = False,
    certify_past_column_limit: bool = True,
    verbose: bool = False,
    borders: Optional[np.ndarray] = None,
    spend_gap: Optional[Tuple[np.ndarray, float]] = None,
    exclude_pairs: Union[int, str, Dict[Any, int]] = 0,
    exclusion_method: str = "nested",
    max_excluded_share: float = 0.25,
    exclusion_spend: Optional[np.ndarray] = None,
    budget: Optional[Tuple[np.ndarray, "_budget.BudgetLimits"]] = None,
    budget_checked: bool = False,
    pools: Optional[dict] = None,
) -> PangeoResults:
    """Design parallel supergeo pairs within each arm.

    Parameters
    ----------
    inputs : PangeoInputs
        Preprocessed pre-treatment panel.
    max_supergeo_size : int, optional
        Q -- the maximum size of either supergeo within a pair. If ``None``
        (the default), Q is **selected automatically**: every feasible Q in
        ``1..min(ceil(smallest_arm/2), 6)`` is designed and the one
        minimising the program-level MDE is returned (see
        :func:`_auto_select_q`). The sweep is recorded in
        ``results.metadata["q_sweep"]``.
    min_pairs : int
        Minimum number of supergeo pairs per arm. With strata
        (``inputs.cells``) each stratum of an arm is designed on its own, and
        a ``min_pairs`` above the fewest pairs the strata are sure to hold
        between them is refused.
    objective : {"trajectory", "r2", "weighted", "supergeo_total"}
        Per-pair cost minimised by the MIP; ``"ss_res"`` is the earlier name
        of ``"trajectory"`` and means the same (see
        :func:`mlsynth.utils.pangeo_helpers.parallelism.split_cost`, and
        :func:`mlsynth.utils.pangeo_helpers.parallelism.supergeo_total` for
        the paper's objective: pairs in closed form, sorted by their totals,
        and groups, each half at most Q markets, on the exact path).
    mip_backend : {"auto", "mlsynth", "highspy", "cvxpy"}
        Backend of the exact-cover MIP (see
        :func:`mlsynth.utils.pangeo_helpers.mip.solve_partition`).
    mip_rel_gap, mip_abs_gap : float
        Relative and absolute gaps the exact path must close, 0 by default:
        the exact-cover search stops once its design is within them of the
        bound it proved, and the MIP solves to them; each arm's solve is
        reported in ``results.mip_reports``.
    certify_node_limit : int, optional
        Nodes the exact path may place after a proof stopped by its cap, in
        the iterative cutoff (:func:`mlsynth.utils.pangeo_helpers.columns.solve_exact`);
        ``cover.CERTIFY_NODE_LIMIT`` when None, 0 to leave a capped proof to
        the MIP loop.
    popmusic_node_limit : int, optional
        Nodes POPMUSIC (:mod:`mlsynth.utils.pangeo_helpers.popmusic`) may
        place improving the design after a proof stopped by its cap, before
        the iterative cutoff; ``cover.POPMUSIC_NODE_LIMIT`` when None, 0 to
        skip it.
    search_node_limit : int, optional
        Nodes the exact path's proof may place, and past the column limit
        any quick search past the start design's search (at most
        ``cover.STREAMED_QUICK_LIMIT``, 0 by default, or
        ``cover.STREAMED_CUT_START_LIMIT`` when the cutoff cuts a group of the
        start design); the start design's search keeps its own cap
        (``cover.START_NODE_LIMIT``).
        ``cover.SEARCH_NODE_LIMIT`` when None, 0 to skip the start design's
        search and the proof.
    search_work_limit, certify_work_limit, popmusic_work_limit : int, optional
        Group visits the exact path's proof, iterative cutoff and POPMUSIC may
        make (:func:`mlsynth.utils.pangeo_helpers.vtree.search` counts them),
        each stage stopping at whichever of its node and work limits comes
        first; None for no work limit.
    search_threads : int, optional
        Threads for the exact path's proof and certify rounds, run as
        deterministic rounds (:func:`mlsynth.utils.pangeo_helpers.vtree.search`):
        the result is the same for every count. None for the serial tree.
    count_split : bool
        Split the exact path's proof at its root by the group count where
        the root LP shows the split can pay
        (:func:`mlsynth.utils.pangeo_helpers.columns.solve_exact`); the
        design and its proof are those of the unsplit proof. Each arm's
        ``mip_reports`` entry names the decision.
    odd_set_cuts : bool
        Tighten the stored exact path's root bound with odd-set cuts
        (:mod:`mlsynth.utils.pangeo_helpers.oddset`) for POPMUSIC, the proof
        and the certificate; the design and its proof are those of the root
        LP alone, and the streamed path reads the root LP alone. Each arm's
        ``mip_reports`` entry carries ``odd_set_status``, ``odd_set_cuts``
        and ``odd_set_bound``.
    q_pair_search : bool
        With the size chosen automatically (``max_supergeo_size=None``), design
        each size at rising floors on the pair count as well, and choose
        among all of those designs (:func:`_sweep_designs`). False, the
        default, designs each size once. Refused with a size given, with
        strata and with ``max_stratum_size``
        (:class:`~mlsynth.exceptions.MlsynthConfigError`).
    pools : dict, optional
        A dict the stored exact path keeps each arm's scored groups in
        (``columns.solve_exact(pools=...)``): an arm with no entry is scored
        into it, and one with an entry is solved on it. The caller passes one
        dict to every call that differs only in ``min_pairs`` (CLAUDE.md
        invariant 12) and a new one when the size, the panel or a scoring
        argument changes. None, the default, scores at every call.
    noise_stop_block : int, optional
        With an integer, the exact path's proof and certify rounds stop at
        the design cost's resolution, estimated by leaving out blocks of this
        many estimation periods
        (:func:`mlsynth.utils.pangeo_helpers.columns.solve_exact`,
        ``noise_block``; :mod:`mlsynth.utils.pangeo_helpers.noise`); each
        arm's ``mip_reports`` entry carries ``noise_se`` and ``noise_gap``.
        None, the default, leaves the search exact. The streamed search past
        the column limit and pairs do not take it.
    max_stratum_size : int, optional
        The most markets the exact path designs as one arm or stratum (None:
        no limit but ``columns.MAX_COLUMNS``). A larger one is designed on
        automatic strata (:func:`_design_on_automatic_strata`); past
        ``columns.MAX_COLUMNS`` see ``certify_past_column_limit``. Pairs are
        never split.
    seed_exact_search : bool
        When ``max_stratum_size`` splits an arm or stratum the exact path can
        design whole, the split's design starts the exact search, and the
        better of the two is returned with the search's certificate (True,
        default); False returns the split's design alone, with none. Past
        ``columns.MAX_COLUMNS`` see ``certify_past_column_limit``.
    certify_past_column_limit : bool
        Past ``columns.MAX_COLUMNS``, search the groups the root bound cannot
        exclude at a first design's cost without storing the rest
        (:func:`.streamed.solve_streamed`): a design never worse than the
        first, with a certified gap (True, default). The first design is the
        side-means start's, with no strata, where :func:`.side_means.applies`
        holds and ``max_stratum_size`` is None; otherwise, and where that
        start finds no design, it is the automatic strata's. False returns
        the automatic strata's design uncertified.
    verbose : bool
        Log the exact path's progress (:func:`.columns.solve_exact`, each
        stratum's solve included) and the streamed solver's (:mod:`.streamed`).
    borders : np.ndarray, optional
        A symmetric boolean matrix over the panel's markets (rows of
        ``inputs.Y``), True where two share a border. With it no pair puts two
        such markets in opposite halves (:func:`.columns.score_columns`): pairs
        go to the matcher (the sorted closed form does not see borders), and a
        design that still holds one raises
        :class:`.structures.PangeoNoDesignError` when proved optimal at zero
        gap (no design avoids it) and ``MlsynthEstimationError`` otherwise (the
        search did not find one that does); the automatic choice of Q skips a
        Q with no such design.
    exclude_pairs : int, "cv" or dict
        Pairs of each arm left out at design time (:func:`.pairs.solve_pairs`), or ``"cv"`` for the count of least
        held-out criterion (:func:`.pairs.holdout_criterion`, :func:`.pairs.choose_drop`) among the designs that
        drop 0 to :func:`.pairs.exclusion_cap` pairs. Pairs only (``max_supergeo_size=1``, ``mip_backend="auto"``),
        on whole arms (no strata, ``borders`` or ``spend_gap``). 0 excludes none. ``{arm: count}`` gives each arm its
        own count, which is how the design on every week drops the counts the held-out weeks chose (:mod:`.refit`).
    exclusion_method : str
        ``"nested"`` or ``"optimal"`` (:mod:`.pairs`).
    max_excluded_share : float
        The cap's share of each arm's pairs (:func:`.pairs.exclusion_cap`).
    exclusion_spend : ndarray, optional
        Spend, one row per panel market and one column per period of ``inputs.Y``: the held-out window's columns
        divide the criterion. Needed by ``"cv"``; with a count, the criterion is reported when it is given.
    spend_gap : tuple, optional
        ``(spend, tau)``: one nonnegative spend per panel market (rows of
        ``inputs.Y``) and ``tau`` in [0, 1). Every group is split only where
        its halves' spend S_A and S_B meet |S_A - S_B| <= tau (S_A + S_B)
        (:func:`.columns.score_columns`), so whatever its coin each pair's
        treated half holds between (1 - tau) / 2 and (1 + tau) / 2 of the
        pair's spend. Pairs under the sorted closed form keep the sorted
        pairing when every pair meets it, and go to the matcher otherwise. A
        design that still breaks it raises
        :class:`.structures.PangeoNoDesignError` when proved optimal at zero
        gap and ``MlsynthEstimationError`` otherwise; the automatic choice of
        Q skips a Q with no such design.
    budget : tuple, optional
        ``(spend, limits)``: one nonnegative spend per panel market (rows of
        ``inputs.Y``, summed over the design window) and a
        :class:`.budget.BudgetLimits` on each arm's go-dark cut. Each arm is
        designed without the limits, and the design is kept when it meets
        them; otherwise the arm is re-designed by
        :func:`.budget.design_within_limits`. ``results.budget_limits`` reports
        each arm. A cap or floor no design of an arm meets raises
        ``MlsynthConfigError``; limits no design meets at this Q raise
        :class:`.structures.PangeoNoDesignError`, and the automatic choice of Q
        skips that Q. Not built with strata, exclusion, or arms past the exact
        path's size (``MAX_COLUMNS``, ``max_stratum_size``).
    budget_checked : bool
        Set by the Q sweep for its inner designs, whose reachability the outer
        call checked.
    compare_unstratified : bool
        With strata, also design every arm across all its markets, at the Q
        the stratified design used and every other setting the same, and
        report both designs in ``results.strata_price``
        (:class:`.structures.StrataPriceReport`). The design returned is the
        stratified one. False (default) skips the second design.
    fast : bool, optional
        Deprecated: passing it raises a DeprecationWarning and changes
        nothing. Every arm is designed by the exact path, except an arm or
        stratum past ``max_stratum_size``, which is designed on automatic
        strata (reported in ``results.automatic_strata``), or with more
        candidate groups than ``columns.MAX_COLUMNS``, which the streamed
        search designs (``certify_past_column_limit``). An arm left with the
        automatic strata's design alone has no certificate and is listed in
        ``metadata["heuristic_arms"]``.
    assignment_seed : int
        Seed of the fair coin drawn in each pair, after the pairs are chosen,
        to decide which half is treated (:func:`_coin_flips`). The pairs do
        not depend on it; the labels, and everything computed from them, do.
    recency_decay : float
        Geometric recency-weight decay for ``objective="weighted"``:
        period ``t`` gets weight ``recency_decay**(T0-1-t)`` (recent
        periods up-weighted), normalised to sum to ``T0``.
    frac_E : float
        Fraction of the pre-period used as the **estimation window** E that
        the split is optimised over; the remaining tail is the **blank**
        window B, held out so its gap residuals are an honest, out-of-sample
        estimate of the parallel-trends noise. B powers the MDE (and so the
        automatic choice of Q), and ``exclude_pairs="cv"`` and
        ``compare_unstratified`` judge on it. The sign-flip test needs no
        blank window: its reference distribution comes from the coins
        (Ritzwoller, Romano and Shaikh, arXiv 2406.09521v2, Theorem 2.1), and
        the ATT regression reads every pre-period. The split is the one
        LEXSCM and SPCD make, whose conformal intervals rest on it; PANGEO
        reports none. Falls back to the full pre for both windows when the
        panel is too short to leave two periods in each (:func:`_windows`).
    covariate_weights : dict, optional
        ``{covariate_name: weight}`` on the standardized SMD^2 imbalance
        penalty (default 1.0 each). Only used when ``inputs.covariates`` is
        present.
    compute_power : bool
        Attach a program- and arm-level MDE / power analysis to the result
        (see :mod:`mlsynth.utils.pangeo_helpers.power`).
    power_target : float
        Target power for the stored MDE (default 0.80).
    power_alpha : float
        Two-sided significance level for the MDE (default 0.05).
    power_post_periods : sequence of int, optional
        Post-period horizons to evaluate (default ``range(2, 13)`` = 2..12).
    """
    call = dict(locals())
    objective = cost_name(objective)
    assignment_seed = _check_seed(assignment_seed)
    if compare_unstratified:
        return _with_strata_price(call)
    if fast is not None:
        from .config import _FAST_DEPRECATED
        warnings.warn(_FAST_DEPRECATED, DeprecationWarning, stacklevel=2)
        fast = None                     # the exact path runs whatever its value; inner designs do not warn again
    # A stratum too small to hold a pair is merged here, where the estimation window is known and before the Q
    # sweep reads the strata's sizes (setup let it through only under small_strata="merge").
    inputs = _merge_small_strata(inputs, objective=objective, frac_E=frac_E, recency_decay=recency_decay,
                                 covariate_weights=covariate_weights)
    if spend_gap is not None:
        spend_gap = _check_spend_gap_input(spend_gap, inputs.Y.shape[0])
    if budget is not None:
        budget = _check_budget_input(budget, inputs, max_supergeo_size, exclude_pairs, budget_checked)
    if exclude_pairs != 0:
        _check_exclusion_scope(inputs, max_supergeo_size, mip_backend, borders, spend_gap, exclusion_spend,
                               exclude_pairs)
    # The count by arm, under design_units' name for it (strata are refused, so an arm is designed whole).
    left_out_of = {f"arm {arm!r}": exclude_pairs[arm] if isinstance(exclude_pairs, dict) else exclude_pairs
                   for arm in inputs.arm_units}
    _check_pair_search(q_pair_search, inputs, max_supergeo_size, max_stratum_size)
    if max_supergeo_size is None:
        return _auto_select_q(
            inputs, min_pairs=min_pairs, fast=fast,
            noise_stop_block=noise_stop_block,
            pair_search=bool(q_pair_search),
            fast_candidates=fast_candidates, objective=objective,
            recency_decay=recency_decay, frac_E=frac_E,
            covariate_weights=covariate_weights,
            compute_power=compute_power, power_target=power_target,
            power_alpha=power_alpha, power_post_periods=power_post_periods,
            att_augment=att_augment, att_trend=att_trend,
            q_selection=q_selection, q_min_pairs=q_min_pairs,
            mip_backend=mip_backend, mip_rel_gap=mip_rel_gap,
            mip_abs_gap=mip_abs_gap, assignment_seed=assignment_seed,
            certify_node_limit=certify_node_limit,
            popmusic_node_limit=popmusic_node_limit,
            search_node_limit=search_node_limit,
            search_work_limit=search_work_limit,
            certify_work_limit=certify_work_limit,
            popmusic_work_limit=popmusic_work_limit,
            search_threads=search_threads,
            count_split=count_split,
            odd_set_cuts=odd_set_cuts,
            max_stratum_size=max_stratum_size,
            seed_exact_search=seed_exact_search,
            certify_past_column_limit=certify_past_column_limit,
            verbose=verbose, borders=borders, spend_gap=spend_gap, budget=budget,
        )
    if max_supergeo_size < 1:
        from ...exceptions import MlsynthConfigError
        raise MlsynthConfigError("max_supergeo_size (Q) must be >= 1.")
    if borders is not None:
        borders = _check_borders(borders, inputs.Y.shape[0])

    Y = inputs.Y
    T0 = Y.shape[1]                     # all observed periods are pre-period
    unit_names = inputs.unit_names

    e_idx, b_idx, holdout = _windows(T0, frac_E)
    weights = _period_weights(objective, e_idx.size, recency_decay)

    cov_names = inputs.covariate_names
    uw = inputs.weights
    # What the cost reads: the baseline covariates and, with coordinates, the distance term's three columns.
    cov, cov_scales, cov_w = _cost_covariates(inputs, covariate_weights)

    # Pairs on the exact path are a minimum-weight perfect matching: solved in
    # closed form (sorted totals) for the paper's objective without covariates,
    # by the blossom matcher for every other cost; an explicit MIP backend
    # keeps the MIP (pairs.py; CLAUDE.md invariant 8, closed forms first).
    pairs_path = max_supergeo_size == 1 and mip_backend == "auto"
    # Sorted totals pair neighbours in that order whatever the map, so with borders pairs go to the matcher.
    closed_form = pairs_path and objective == "supergeo_total" and cov is None and borders is None
    gap_matched = []                    # where the sorted pairing broke max_pair_spend_gap and the matcher paired

    rows_cache = []
    work_limits = dict(search_work_limit=search_work_limit, certify_work_limit=certify_work_limit,
                       popmusic_work_limit=popmusic_work_limit, search_threads=search_threads,
                       count_split=count_split)

    def cost_rows():
        """The rows the cost uses on the estimation window and on its two halves, built on first use."""
        if not rows_cache:
            def rows(window):
                return _strata.cost_rows(
                    Y[:, window], objective, weights=_period_weights(objective, window.size, recency_decay),
                    cov=cov, cov_scales=cov_scales, cov_weights=cov_w)
            h = e_idx.size // 2
            rows_cache.append((rows(e_idx), (rows(e_idx[:h]), rows(e_idx[h:]))))
        return rows_cache[0]

    def _closed_totals(idx):
        """Each market's total over the estimation window, the closed form's scalar."""
        Ypre = Y[:, e_idx]
        return np.array([float(Ypre[[u]].sum()) for u in idx])

    def design_units(idx, where):
        """One arm's units, or one stratum's: ``(chosen, diagnostics, MIP report or None, automatic-strata report or
        None, heuristic)``, heuristic when the design carries no certificate."""
        if exclude_pairs != 0:
            return (*_excluding(idx, where), None, None, False)
        if closed_form:
            chosen, diag = solve_pairs(None, idx, totals=_closed_totals(idx), min_pairs=cell_min_pairs)
            # The sorted pairing is the cheapest of all designs, so of those within the gap whenever it is one.
            if spend_gap is None or all(_columns.split_meets_gap(spend_gap[0], c["side_a"], c["side_b"], spend_gap[1])
                                        for c in chosen):
                return chosen, diag, None, None, False
            gap_matched.append(where)
        if pairs_path:
            candidates = score_columns(
                idx, Y[:, e_idx], max_supergeo_size,
                objective=objective, weights=weights,
                cov=cov, cov_scales=cov_scales, cov_weights=cov_w,
                unit_weights=uw, borders=borders, spend_gap=spend_gap,
            ).candidates()
            return (*solve_pairs(candidates, idx, min_pairs=cell_min_pairs), None, None, False)
        too_many = _columns.count_columns(int(idx.size), max_supergeo_size) > _columns.MAX_COLUMNS
        start, auto = None, None
        if (too_many
                or (max_stratum_size is not None and idx.size > max_stratum_size)):
            # More groups than the exact path scores, or more markets than the caller allows. Past the limit the
            # streamed search runs, from the side-means start where it applies and from automatic strata elsewhere;
            # without that search the strata's design is returned, with no certificate. Within the limit the strata's
            # design seeds the exact search below. Each stratum is designed exactly by ``exact`` and the strata are
            # repaired by exact re-solves (roadmap, phase 4b).
            def exact(units):
                return solve_exact(
                    np.asarray(sorted(units), dtype=int), Y[:, e_idx], max_supergeo_size,
                    noise_block=noise_stop_block,
                    objective=objective, weights=weights,
                    cov=cov, cov_scales=cov_scales, cov_weights=cov_w,
                    unit_weights=uw, min_pairs=1, backend=mip_backend,
                    mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap,
                    solve=solve_partition, certify_node_limit=certify_node_limit,
                    popmusic_node_limit=popmusic_node_limit, search_node_limit=search_node_limit,
                    borders=borders, spend_gap=spend_gap, verbose=verbose, odd_set_cuts=odd_set_cuts,
                    **work_limits)[0]

            X, halves = cost_rows()
            streaming = too_many and certify_past_column_limit
            prepared, A = None, None
            if streaming:
                _automatic_sizes(idx, max_supergeo_size, max_stratum_size, cell_min_pairs, where)
                # The root LP first: the search below reuses it, and its duals choose the side-means start's design,
                # or its optimum groups the markets the strata keep together.
                prepared = _streamed.prepare(
                    idx, Y[:, e_idx], max_supergeo_size, min_pairs=cell_min_pairs, objective=objective,
                    weights=weights, cov=cov, cov_scales=cov_scales, cov_weights=cov_w, unit_weights=uw,
                    verbose=verbose, borders=borders, spend_gap=spend_gap)
            if streaming and max_stratum_size is None and _side_means.applies(objective, borders, spend_gap):
                # Where a split costs the squared distance between its halves' mean rows, the cheapest groups are
                # unions of sets of markets whose mean rows lie near each other (side_means.py): the start is
                # searched for over those groups, with no strata. A max_stratum_size asks for the strata.
                ia = np.asarray(idx)
                start, start_reports[where] = _side_means.start(
                    prepared, X[ia], np.asarray(Y[:, e_idx], dtype=float)[ia],
                    None if uw is None else np.asarray(uw, dtype=float)[ia], popmusic_node_limit=popmusic_node_limit,
                    popmusic_work_limit=popmusic_work_limit, verbose=verbose)
                diag = {"strata_sizes": [], "skipped_unions": 0, "strata_method": None, "start_method": "side_means"}
            if start is None:
                if streaming:
                    A = _strata.affinity(prepared.root.primal_members, prepared.root.primal_x, int(idx.size))
                start, diag, auto = _design_on_automatic_strata(
                    idx, exact, X, halves, max_supergeo_size, max_stratum_size, cell_min_pairs, where, affinity=A)
                diag = dict(diag, start_method="automatic_strata")
            if streaming:
                # The first design, the side-means start's or the strata's, starts a search over every group the root
                # bound cannot exclude at its cost, scored as it is enumerated and kept only when it survives
                # (streamed.py): never worse than the first design, and certified.
                chosen, sdiag = _streamed.solve_streamed(
                    idx, Y[:, e_idx], max_supergeo_size, start=start, min_pairs=cell_min_pairs,
                    objective=objective, weights=weights, cov=cov, cov_scales=cov_scales, cov_weights=cov_w,
                    unit_weights=uw, search_node_limit=search_node_limit,
                    popmusic_node_limit=popmusic_node_limit, certify_node_limit=certify_node_limit,
                    verbose=verbose, prepared=prepared, start_searched=diag["start_method"] == "side_means",
                    **work_limits)
                sdiag = dict(sdiag, strata_sizes=diag["strata_sizes"], skipped_unions=diag["skipped_unions"],
                             excluded_units=[], strata_method=diag["strata_method"],
                             start_method=diag["start_method"])
                streamed_where.append(where)
                return chosen, sdiag, MipSolveReport.from_diagnostics(sdiag), auto, False
            if too_many or not seed_exact_search:
                return start, diag, None, auto, True
        # Every group scored in compiled code; the MIP sees only the
        # groups the root LP's Lagrangian bound cannot exclude (columns.py).
        chosen, diag = solve_exact(
            idx, Y[:, e_idx], max_supergeo_size,
            noise_block=noise_stop_block,
            pools=pools,
            objective=objective, weights=weights,
            cov=cov, cov_scales=cov_scales, cov_weights=cov_w,
            unit_weights=uw, min_pairs=cell_min_pairs, backend=mip_backend,
            mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap,
            solve=solve_partition, certify_node_limit=certify_node_limit,
            popmusic_node_limit=popmusic_node_limit, search_node_limit=search_node_limit, start=start,
            borders=borders, spend_gap=spend_gap, verbose=verbose, odd_set_cuts=odd_set_cuts, **work_limits)
        if start is not None:
            # The search can only improve on its start; a path that does not use it (a MIP backend named, the
            # search switched off) is held to it here, so the split never returns more than it found.
            z, z_start = math.fsum(float(g["score"]) for g in chosen), float(auto.cost)
            diag = dict(diag, start_kept=bool(z_start < z - 1e-12 * max(1.0, abs(z))))
            if diag["start_kept"]:
                chosen = start
                diag["objective_value"] = z_start
                if diag.get("dual_bound") is not None:
                    diag["mip_gap"] = (z_start - float(diag["dual_bound"])) / abs(z_start) if z_start else 0.0
        return chosen, diag, MipSolveReport.from_diagnostics(diag), auto, False

    def _excluding(idx, where):
        """The pairs of ``idx`` less the excluded ones: the count given, or the held-out criterion's choice."""
        n, asked = int(idx.size), left_out_of[where]
        cap = exclusion_cap(n, cell_min_pairs, max_excluded_share)
        if asked != "cv" and asked > cap:
            from ...exceptions import MlsynthConfigError
            raise MlsynthConfigError(
                f"PANGEO: exclude_pairs={asked} for {where}, past the cap of {cap} of its {n // 2} pairs "
                f"(max_excluded_share={max_excluded_share}, min_pairs={cell_min_pairs}).")
        if closed_form:
            source = dict(candidates=None, totals=_closed_totals(idx))
        else:
            source = dict(candidates=score_columns(
                idx, Y[:, e_idx], max_supergeo_size, objective=objective, weights=weights, cov=cov,
                cov_scales=cov_scales, cov_weights=cov_w, unit_weights=uw).candidates(), totals=None)
        curve = []
        if asked == "cv" or (exclusion_spend is not None and holdout):
            if not holdout:
                raise MlsynthDataError(
                    f"PANGEO: exclude_pairs='cv' for {where} needs a held-out window, and the panel's {T0} periods "
                    f"are too few to hold one out at frac_E={frac_E}.")
            family = pair_family(source["candidates"], idx, totals=source["totals"], min_pairs=cell_min_pairs,
                                 max_drop=cap, method=exclusion_method)
            y = Y[:, b_idx].sum(axis=1)
            sp = exclusion_spend[:, b_idx].sum(axis=1)
            curve = [holdout_criterion(chosen, y, sp) for chosen, _ in family]
            k = choose_drop(curve) if asked == "cv" else int(asked)
            chosen, diag = family[k]
        else:
            chosen, diag = solve_pairs(source["candidates"], idx, totals=source["totals"],
                                       min_pairs=cell_min_pairs, drop_pairs=int(asked),
                                       method=exclusion_method)
        return chosen, dict(diag, exclusion_criterion=[float(c) for c in curve])

    def _budget_fits_the_exact_path(idx, arm):
        """The limits re-solve an arm whole, so an arm the exact path splits into automatic strata is refused."""
        if pairs_path:
            return
        from ...exceptions import MlsynthConfigError

        stratified = _columns.count_columns(int(idx.size), max_supergeo_size) > _columns.MAX_COLUMNS
        if stratified or (max_stratum_size is not None and idx.size > max_stratum_size):
            # Inside the Q sweep this Q is skipped (PangeoNoDesignError); asked for, it is refused.
            raise (PangeoNoDesignError if budget_checked else MlsynthConfigError)(
                f"PANGEO: {budget[1].named()} re-design arm {arm!r} whole, and its {idx.size} markets at "
                f"max_supergeo_size={max_supergeo_size} go to automatic strata (max_stratum_size={max_stratum_size}, "
                f"or more groups than MAX_COLUMNS); lower max_supergeo_size or drop max_stratum_size.")

    def _within_budget(idx, arm, chosen, diag, report):
        """The arm's design kept when it meets the limits, else re-designed with them; and its report."""
        spend, limits = budget
        cost_free = math.fsum(float(g["score"]) for g in chosen)
        binding = _budget.broken_limits(chosen, spend, limits)
        if binding:
            chosen, diag = _budget.design_within_limits(
                idx, Y[:, e_idx], max_supergeo_size, spend, limits, min_pairs=cell_min_pairs,
                backend=mip_backend, mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap, where=f"arm {arm!r}",
                objective=objective, weights=weights, cov=cov, cov_scales=cov_scales, cov_weights=cov_w,
                unit_weights=uw, borders=borders, spend_gap=spend_gap)
            report = MipSolveReport.from_diagnostics(diag)
        most, least, sd = _budget.design_cut(chosen, spend)
        rep = BudgetLimitsReport(
            budget_cap=limits.cap, budget_floor=limits.floor, max_cut_sd=limits.max_sd, most=most, least=least,
            sd=sd, binding=binding, cost=math.fsum(float(g["score"]) for g in chosen), cost_unconstrained=cost_free)
        return chosen, diag, report, rep

    arm_designs = {}
    assignment = {}
    budget_reports = {}
    solver_diagnostics = {}
    mip_reports = {}
    stratum_reports = {}
    chosen_by_arm = {}
    fell_back = []
    heuristic_strata = []
    streamed_where = []
    automatic = {}
    start_reports = {}                  # the side-means starts tried, by design_units' ``where``
    start_designs = {}
    stratified = bool(inputs.cells)
    cell_min_pairs = 1 if stratified else min_pairs
    for arm, idx in inputs.arm_units.items():
        if not stratified:
            if budget is not None:
                _budget_fits_the_exact_path(idx, arm)
            chosen, solver_diagnostics[arm], report, auto, heuristic = design_units(idx, f"arm {arm!r}")
            if budget is not None:
                chosen, solver_diagnostics[arm], report, budget_reports[arm] = _within_budget(
                    idx, arm, chosen, solver_diagnostics[arm], report)
            _check_halves_apart(chosen, borders, unit_names, f"arm {arm!r}",
                                _proved(solver_diagnostics[arm], mip_rel_gap, mip_abs_gap), max_supergeo_size)
            _check_spend_gaps(chosen, spend_gap, unit_names, f"arm {arm!r}",
                              _proved(solver_diagnostics[arm], mip_rel_gap, mip_abs_gap), max_supergeo_size)
            if auto is not None:
                automatic[arm] = auto
            if f"arm {arm!r}" in start_reports:
                start_designs[arm] = start_reports.pop(f"arm {arm!r}")
            if report is not None:
                mip_reports[arm] = report
            if heuristic:
                fell_back.append(arm)
        else:
            # The cost is a sum over pairs and the strata share no market, so the arm's design among those whose
            # pairs stay inside the strata is each stratum's own design, as long as the arm's row sum(x) >=
            # min_pairs cannot bind: it holds for every such design when min_pairs is at most the fewest pairs the
            # strata hold between them (roadmap, phase 4b).
            cells = inputs.cells[arm]
            fewest = sum(_fewest_pairs(int(rows.size), max_supergeo_size, pairs_path) for rows in cells.values())
            if min_pairs > fewest:
                from ...exceptions import MlsynthConfigError
                raise MlsynthConfigError(
                    f"min_pairs={min_pairs} exceeds the {fewest} pairs the strata of arm {arm!r} are sure to hold "
                    f"between them at max_supergeo_size={max_supergeo_size}; with strata, min_pairs can be met only "
                    f"stratum by stratum. Lower min_pairs or drop the strata.")
            chosen, by_stratum, reports, left_out = [], {}, {}, []
            for label, rows in cells.items():
                part, by_stratum[label], report, auto, heuristic = design_units(
                    rows, f"stratum {label!r} of arm {arm!r}")
                _check_halves_apart(part, borders, unit_names, f"stratum {label!r} of arm {arm!r}",
                                    _proved(by_stratum[label], mip_rel_gap, mip_abs_gap), max_supergeo_size)
                _check_spend_gaps(part, spend_gap, unit_names, f"stratum {label!r} of arm {arm!r}",
                                  _proved(by_stratum[label], mip_rel_gap, mip_abs_gap), max_supergeo_size)
                chosen += [{**c, "stratum": label} for c in part]
                left_out += list(by_stratum[label].get("excluded_units", []))
                if auto is not None:
                    automatic[(arm, label)] = auto
                if f"stratum {label!r} of arm {arm!r}" in start_reports:
                    start_designs[(arm, label)] = start_reports.pop(f"stratum {label!r} of arm {arm!r}")
                if report is not None:
                    reports[label] = report
                if heuristic:
                    heuristic_strata.append((arm, label))
            solver_diagnostics[arm] = {"strata": by_stratum, "excluded_units": left_out}
            if reports:
                stratum_reports[arm] = reports
            if any(a == arm for a, _ in heuristic_strata):
                fell_back.append(arm)
        # Pairs in a canonical order (by first unit) so the k-th coin goes to
        # the same pair whatever order the solver returned them in.
        chosen_by_arm[arm] = sorted(chosen, key=lambda c: int(np.min(c["members"])))

    coins = dict(zip(chosen_by_arm, _coin_flips(
        [len(c) for c in chosen_by_arm.values()], assignment_seed)))
    for arm, idx in inputs.arm_units.items():
        pairs = [_build_pair(_orient(p, coin), Y, unit_names, T0, inputs.covariates,
                             inputs.covariate_scales, cov_names,
                             e_idx=e_idx, b_idx=b_idx, unit_weights=uw,
                             att_augment=att_augment, att_trend=att_trend,
                             first_half_treated=bool(coin), points=inputs.coordinates)
                 for p, coin in zip(chosen_by_arm[arm], coins[arm])]
        # Sort pairs by quality (most parallel first) for readability.
        pairs.sort(key=lambda p: p.gap_variance)

        treatment_units, control_units = [], []
        for p in pairs:
            treatment_units.extend(p.treatment)
            control_units.extend(p.control)
            for u in p.treatment:
                assignment[u] = "treatment"
            for u in p.control:
                assignment[u] = "control"

        r2s = [p.parallelism_r2 for p in pairs if np.isfinite(p.parallelism_r2)]
        excluded = [unit_names[i] for i in
                    solver_diagnostics[arm].get("excluded_units", [])]
        dropped = int(solver_diagnostics[arm].get("drop_pairs", 0))
        estimand = None
        if dropped:
            estimand = _warn_pairs_excluded(arm, int(idx.size), len(pairs), dropped, excluded)
        else:
            _warn_excluded(arm, int(idx.size), excluded)
        arm_designs[arm] = ArmDesign(
            arm=arm,
            pairs=pairs,
            n_units=int(idx.size),
            total_gap_variance=float(sum(p.gap_variance for p in pairs)),
            mean_parallelism_r2=float(np.mean(r2s)) if r2s else np.nan,
            treatment_units=treatment_units,
            control_units=control_units,
            excluded_units=excluded,
            stratum_sizes=({label: int(rows.size) for label, rows in inputs.cells[arm].items()}
                           if stratified else {}),
            excluded_pairs=dropped,
            exclusion_criterion=list(solver_diagnostics[arm].get("exclusion_criterion", [])),
            estimand=estimand,
        )

    located = inputs.coordinates is not None
    metadata = {
        "n_arms": len(inputs.arm_units),
        "arm_sizes": {a: int(idx.size) for a, idx in inputs.arm_units.items()},
        "max_supergeo_size": max_supergeo_size,
        "T_pre": T0,
        "solver": ("automatic strata, each designed exactly (more candidate groups than MAX_COLUMNS or more "
                   "markets than max_stratum_size)"
                   if fell_back else
                   "the side-means start or automatic strata, then the exact-cover search over the groups the root "
                   "bound keeps, scored as they are enumerated (more candidate groups than MAX_COLUMNS)"
                   if streamed_where else
                   "sorted pairing (closed form)" + (", and Edmonds blossom matching where its pairs break "
                                                     "max_pair_spend_gap" if gap_matched else "") if closed_form
                   else "Edmonds blossom matching" if pairs_path
                   else "cvxpy/HiGHS set-partitioning MIP"),
        "fast_candidates": None,
        "separate_halves": borders is not None,
        "separate_threshold": None,                # the estimator's: the pipeline is given the pairs, not the rule
        "separated_pairs": None if borders is None else int(np.triu(borders, 1).sum()),
        "max_pair_spend_gap": None if spend_gap is None else float(spend_gap[1]),
        "automatic_strata": {key: dataclasses.asdict(rep) for key, rep in automatic.items()},
        "start_designs": {key: dataclasses.asdict(rep) for key, rep in start_designs.items()},
        "heuristic_arms": list(fell_back),
        "streamed": list(streamed_where),
        "strata": list(inputs.strata_names) if stratified else None,
        "heuristic_strata": list(heuristic_strata),
        "merged_strata": {arm: dict(record) for arm, record in inputs.merged_strata.items()},
        "solver_diagnostics": solver_diagnostics,
        "objective": option_name(objective),
        "mip_backend": mip_backend,
        "recency_decay": recency_decay if objective == "weighted" else None,
        "covariates": list(cov_names) if inputs.covariates is not None else None,
        "coordinates": list(inputs.coordinate_names) if located else None,
        "distance_weight": float(inputs.distance_weight) if located else None,
        "distance_scale_km": (_distance.EARTH_RADIUS_KM * _distance.distance_scale(inputs.coordinates)
                              if located else None),
        "mean_centroid_distance_km": (float(np.mean([p.centroid_distance_km for d in arm_designs.values()
                                                     for p in d.pairs])) if located else None),
        "frac_E": frac_E,
        "n_estimation": int(e_idx.size),
        "n_holdout": int(b_idx.size) if holdout else 0,
        "att_augment": att_augment,
        "att_trend": att_trend,
    }

    power = None
    if compute_power:
        power = compute_pangeo_power(
            arm_designs, post_periods=power_post_periods,
            alpha=power_alpha, power_target=power_target,
            unit_weights=(None if uw is None
                          else dict(zip(inputs.unit_names, map(float, uw)))),
        )

    if compute_q_sweep:
        # Diagnostic-only sweep in fixed-Q mode: run the full Q sweep so the
        # user can audit their chosen Q against the Pareto/1-SE alternatives,
        # without changing the honoured (fixed) Q. Inner designs never recurse.
        run_kwargs = dict(
            noise_stop_block=noise_stop_block,
            min_pairs=min_pairs, fast=fast, fast_candidates=fast_candidates,
            objective=objective, recency_decay=recency_decay, frac_E=frac_E,
            covariate_weights=covariate_weights, power_target=power_target,
            power_alpha=power_alpha, power_post_periods=power_post_periods,
            att_augment=att_augment, att_trend=att_trend,
            mip_backend=mip_backend, mip_rel_gap=mip_rel_gap,
            mip_abs_gap=mip_abs_gap, assignment_seed=assignment_seed,
            certify_node_limit=certify_node_limit,
            popmusic_node_limit=popmusic_node_limit,
            search_node_limit=search_node_limit,
            search_work_limit=search_work_limit,
            certify_work_limit=certify_work_limit,
            popmusic_work_limit=popmusic_work_limit,
            search_threads=search_threads,
            count_split=count_split,
            odd_set_cuts=odd_set_cuts,
            certify_past_column_limit=certify_past_column_limit,
            verbose=verbose, borders=borders, spend_gap=spend_gap,
            budget=budget, budget_checked=True,
        )
        metadata["q_sweep"], _ = _sweep_designs(
            inputs, q_upper=_q_upper(inputs), run_kwargs=run_kwargs)

    selected_units = [u for u, s in assignment.items() if s == "treatment"]
    return PangeoResults(
        arm_designs=arm_designs,
        max_supergeo_size=max_supergeo_size,
        assignment=assignment,
        selected_units=selected_units,
        time_labels=inputs.time_labels,
        metadata=metadata,
        power=power,
        assignment_seed=assignment_seed,
        excluded_units=[u for d in arm_designs.values() for u in d.excluded_units],
        mip_reports=mip_reports,
        stratum_reports=stratum_reports,
        merged_strata={arm: dict(record) for arm, record in inputs.merged_strata.items()},
        automatic_strata=dict(automatic),
        start_designs=dict(start_designs),
        budget_limits=budget_reports,
    )


def _mean_program_mde(result: PangeoResults) -> float:
    """Mean program-level MDE (% of baseline) across horizons, as reported: at the coins drawn. ``inf`` if
    unavailable. The automatic choice of Q scores a design before its coins (:func:`_design_mde`).
    """
    if result.power is None:
        return float("inf")
    vals = [pt.mde_pct for pt in result.power.program.points
            if np.isfinite(pt.mde_pct)]
    return float(np.mean(vals)) if vals else float("inf")


def _both_resids(pair, e_idx, b_idx, augment: bool, trend: bool):
    """A pair's held-out residual in each of its two orientations: the half its coin treats fitted on the other
    half, and the reverse (:func:`_holdout_resid`). The first is the pair's stored ``holdout_resid``. With fewer
    than two held-out periods a residual carries no variance, and both fall back on the pair's gap over the whole
    pre-period, centred, as the reported power does; the two gaps are each other's negation."""
    a = np.asarray(pair.treatment_mean, dtype=float)
    b = np.asarray(pair.control_mean, dtype=float)
    first = _holdout_resid(a, b, e_idx, b_idx, augment, trend)
    if first.size < 2:
        gap = a - b
        return gap - gap.mean(), -(gap - gap.mean())
    return first, _holdout_resid(b, a, e_idx, b_idx, augment, trend)


def _rows_before_coins(result: PangeoResults, unit_weights) -> List[dict]:
    """The program's pairs as :func:`.power.mde_before_coins` reads them: each pair's two held-out residuals, its
    weight, its two halves' pre-period levels and its pre-period count.

    ``unit_weights`` maps each unit to its aggregation weight (``None``: every unit 1). A pair's weight is the
    correctly rounded sum of its units' (``math.fsum``), which does not depend on the order the units are listed
    in, so it is the same whichever half the coin treats.
    """
    md = result.metadata
    rows = []
    for design in result.arm_designs.values():
        for p in design.pairs:
            T0 = int(np.asarray(p.treatment_mean).size)
            e_idx, b_idx, _ = _windows(T0, md["frac_E"])
            units = list(p.treatment) + list(p.control)
            rows.append({
                "resid": _both_resids(p, e_idx, b_idx, md["att_augment"], md["att_trend"]),
                "weight": math.fsum(_power._pair_weight([u], unit_weights) for u in units),
                "baseline": (float(np.asarray(p.treatment_mean).mean()), float(np.asarray(p.control_mean).mean())),
                "T0": T0,
            })
    return rows


def _design_mde(result: PangeoResults, unit_weights) -> float:
    """The automatic choice's score for a design (lower is better): its mean program MDE (% of baseline) across
    horizons before its coins are drawn (:func:`.power.mde_before_coins`), ``inf`` when no horizon has a finite
    one or the design carries no power analysis.

    The score is a function of the design alone. The reported MDE (:func:`_mean_program_mde`) reads each pair's
    noise and baseline from the half its coin treats, and choosing by it made the design returned depend on
    ``assignment_seed``: of 60 simulated and store-sales panels of 24 markets, the size chosen changed across ten
    seeds on 23. The sign-flip test's size is stated for a design fixed before the coins
    (``effects._adid_flip_inference``).
    """
    if result.power is None:
        return float("inf")
    points = _power.mde_before_coins(
        _rows_before_coins(result, unit_weights), post_periods=result.power.post_periods,
        alpha=result.power.alpha, power_target=result.power.power_target)
    vals = [pct for _, pct in points if np.isfinite(pct)]
    return float(np.mean(vals)) if vals else float("inf")


def _select_q(sweep, *, method: str = "mde_min", q_min_pairs: int = 1):
    """The size ``q`` of the row :func:`_select_row` chooses, or ``None`` when no row is feasible."""
    row = _select_row(sweep, method=method, q_min_pairs=q_min_pairs)
    return None if row is None else row["q"]


def _select_row(sweep, *, method: str = "mde_min", q_min_pairs: int = 1):
    """Choose a design from a completed sweep of ``{q, feasible, n_program_pairs,
    mean_program_mde_pct, mde_se}`` rows, one a design. Returns the chosen row
    or ``None`` if none is feasible. A sweep has one row a size, or with the
    pair-count search (:func:`_sweep_designs`) one a size and floor; the rules
    read a row's score and pair count and are the same for both.

    * ``"mde_min"`` -- the feasible row of smallest program MDE (historical),
      the first of those that tie: the smallest size, then the lowest floor.
    * ``"pareto_1se"`` -- treat the choice as a two-objective one (minimise MDE,
      maximise pair count ``K``). Keep the Pareto-efficient rows on
      ``(MDE down, K up)``, then a 1-SE tie-break: among the frontier (subject
      to ``K >= q_min_pairs`` when any such row qualifies) take the *largest K*
      whose MDE is within one SE of the frontier's best MDE. This spends pairs
      on power only when the power gain exceeds its own sampling noise.
    """
    feas = [r for r in sweep
            if r.get("feasible") and r.get("mean_program_mde_pct") is not None]
    if not feas:
        return None
    if method == "mde_min":
        return min(feas, key=lambda r: r["mean_program_mde_pct"])
    if method != "pareto_1se":
        from ...exceptions import MlsynthConfigError
        raise MlsynthConfigError(
            f"Unknown q_selection {method!r}; use 'mde_min' or 'pareto_1se'."
        )

    def _dominated(a) -> bool:
        # a is dominated if some other row is >= on K and <= on MDE (strictly
        # better on at least one axis).
        for o in feas:
            if o is a:
                continue
            if (o["n_program_pairs"] >= a["n_program_pairs"]
                    and o["mean_program_mde_pct"] <= a["mean_program_mde_pct"]
                    and (o["n_program_pairs"] > a["n_program_pairs"]
                         or o["mean_program_mde_pct"] < a["mean_program_mde_pct"])):
                return True
        return False

    frontier = [r for r in feas if not _dominated(r)]
    best = min(frontier, key=lambda r: r["mean_program_mde_pct"])
    se = best.get("mde_se")
    threshold = best["mean_program_mde_pct"] + (se if se else 0.0)
    within = [r for r in frontier if r["mean_program_mde_pct"] <= threshold]
    floored = [r for r in within if r["n_program_pairs"] >= q_min_pairs]
    eligible = floored or within
    return max(eligible, key=lambda r: r["n_program_pairs"])


def _fewest_pairs(n: int, max_supergeo_size: int, pairs_path: bool) -> int:
    """A number of pairs every design of ``n`` markets holds: all of them on the pairs path (one market left out of
    an odd count), and at least ceil(n / 2Q) otherwise, since no pair holds more than 2Q markets."""
    return n // 2 if pairs_path else _columns.min_groups(n, max_supergeo_size, 1)


def _q_upper(inputs: PangeoInputs) -> int:
    """Upper bound on Q for the sweep: the range over which Q meaningfully
    trades matching granularity against pair count for the smallest arm (the
    smallest stratum, when the design has strata),
    stopped at the largest Q at which the largest arm's candidate groups fit
    within ``columns.MAX_COLUMNS``, so that every Q the sweep designs is
    designed by the exact path (a larger Q would be designed on automatic
    strata, with no certificate, and would be compared with exact designs).
    Q = 1 is always kept."""
    sizes = ([int(rows.size) for cells in inputs.cells.values() for rows in cells.values()] if inputs.cells
             else [int(idx.size) for idx in inputs.arm_units.values()])
    q = max(1, min((min(sizes) + 1) // 2, _AUTO_Q_CAP))
    biggest = max(sizes)
    while q > 1 and _columns.count_columns(biggest, q) > _columns.MAX_COLUMNS:
        q -= 1
    return q


def _detectable_pairs(alpha: float) -> Optional[int]:
    """The fewest pairs at which the reported sign-flip test can reject at level ``alpha``: the least K with
    ``floor(alpha 2^K) >= 2`` (:func:`.power._flip_regime`; 6 at 5%, 5 at 10%, 8 at 1%). A program of fewer pairs
    has an infinite MDE, whatever its design.

    ``None`` when the test rejects at no count. Past ``effects.EXACT_SIGN_PATTERNS`` pairs the test's form is the same at every
    count (its patterns are the observed assignment and drawn ones, a fixed number of them), so the first count
    past the limit answers for all the larger ones: a level below one over that number is rejected at no count,
    and every design's MDE is infinite."""
    for k in range(1, _effects.EXACT_SIGN_PATTERNS + 2):
        if _power._flip_regime(k, alpha) != "undetectable":
            return k
    return None


def _last_floor(sizes: Sequence[int], q: int) -> int:
    """The last floor on the pair count the pair-count search designs size ``q`` at, over arms of ``sizes`` markets:
    ``min(n_min // 2, (n_max + 1 - q) // 2)``.

    No arm holds more than ``n // 2`` pairs, which gives the first term. For the second, count markets: in a design
    of ``n`` markets with at least ``f`` groups, the other ``f - 1`` groups take two markets or more each, so a
    group holds at most ``n - 2 (f - 1)``, and a half of it, which leaves the other half a market, at most
    ``n - 2 f + 1``. Past ``f = (n + 1 - q) / 2`` that is below ``q`` in every arm: the cap ``q`` on a half excludes
    no design, the designs are those of the smaller size ``n_max - 2 f + 1``, and that size's own floors reach them.
    The count holds for any cost; ``tests/test_pangeo_pair_count_search.py`` checks it against a listing of every
    multiset of group sizes and against the exact solve."""
    return min(min(sizes) // 2, (max(sizes) + 1 - q) // 2)


def _first_floor(min_pairs: int, q: int, n_arms: int, detect: int) -> int:
    """The first floor on the pair count the pair-count search designs size ``q`` at: ``max(min_pairs, detect)``
    for one arm past pairs, with ``detect`` the fewest detectable pairs (:func:`_detectable_pairs`), else
    ``min_pairs``.

    With one arm the program's pairs are the arm's. The cheapest design at a floor below ``detect`` either holds
    fewer than ``detect`` pairs, and has an infinite MDE, or holds that many, and is then the cheapest design at
    floor ``detect`` too, since it is feasible there and no design there is cheaper. Starting at ``detect`` loses
    neither. Pairs alone (``q = 1``) hold every pair the arm can at any floor. With several arms the floor holds in
    each and the program's count is their sum, which a common floor does not pin, so they start where asked."""
    return min_pairs if (q == 1 or n_arms > 1) else max(min_pairs, detect)


def _check_pair_search(pair_search, inputs: PangeoInputs, max_supergeo_size, max_stratum_size) -> None:
    """Refuse the pair-count search where its floors cannot act: with a size given (there is no sweep), with strata
    (a floor is met stratum by stratum, so it cannot bind) and with ``max_stratum_size`` (automatic strata hold
    only the pairs they are sure to)."""
    from ...exceptions import MlsynthConfigError

    if not isinstance(pair_search, (bool, np.bool_)):
        raise MlsynthConfigError(f"q_pair_search must be True or False; got {pair_search!r}.")
    if not pair_search:
        return
    if max_supergeo_size is not None:
        raise MlsynthConfigError(
            f"q_pair_search searches the pair count while the group size is chosen automatically; "
            f"max_supergeo_size={max_supergeo_size} names the size. Leave max_supergeo_size unset, or set "
            f"min_pairs for a floor at that size.")
    if inputs.cells:
        raise MlsynthConfigError(
            "q_pair_search raises a floor on each arm's pair count, and with strata a floor is met stratum by "
            "stratum; drop the strata or the search.")
    if max_stratum_size is not None:
        raise MlsynthConfigError(
            f"q_pair_search raises a floor on each arm's pair count, and max_stratum_size={max_stratum_size} designs "
            f"an arm on automatic strata, which hold only the pairs they are sure to; drop one of the two.")


def _sweep_designs(inputs: PangeoInputs, *, q_upper: int, run_kwargs: dict, refused: Optional[list] = None,
                   pair_search: bool = False):
    """Design every feasible Q in ``1..q_upper``; return ``(sweep, results)``.

    ``sweep`` is the list of diagnostic rows, one a design (its size ``q``,
    the floor ``min_pairs`` it was designed at, feasibility, pair count, mean
    program MDE, its small-sample SE, and the randomization-inference p-value
    floor). ``results`` maps each feasible ``(q, min_pairs)`` to its
    ``PangeoResults``.
    A row's MDE is the design's before its coins are drawn (:func:`_design_mde`),
    so the rows, and a choice made from them, do not depend on the seed; the
    MDE a design reports is at the coins drawn and can differ from its row.
    Power is always computed here (the sweep needs the MDE); the inner designs
    never recurse into a sweep of their own. A Q with no design that keeps
    the halves apart (``borders``) or within ``max_pair_spend_gap``
    (:class:`.structures.PangeoNoDesignError`) is infeasible, and its error is
    appended to ``refused`` when given.

    Without ``pair_search`` each size is designed once, at the floor asked
    for (``run_kwargs["min_pairs"]``). That design is the size's cheapest,
    which tends to hold few and large groups, while the MDE's multiplier
    falls as the pair count rises: at 24 markets and sizes up to 6 the
    cheapest designs of sizes 3 to 6 held 2 to 4 pairs, whose MDE is infinite
    at 5%. With ``pair_search`` each size is designed at rising floors
    instead: from :func:`_first_floor`, each next floor one past the fewest
    pairs an arm of the last design held, up to :func:`_last_floor`. With one
    arm these are all the designs that can win when a design with no more
    pairs and no lower cost than another is never preferred: the design at a
    floor is the cheapest of those with at least that many pairs, so a design
    left out has a cheaper one with at least as many pairs among the rows.
    The score is held-out, so that ordering is the search's premise, not a
    theorem about the score. A floor with no design ends its size's path and
    is a row marked infeasible. A size whose first floor is past its last
    contributes no row: every design it could add is a smaller size's. A
    size's groups are scored once for all its floors (``pools``, CLAUDE.md
    invariant 12). Where the program's arms together cannot hold a detectable
    count of pairs (:func:`_detectable_pairs`; an arm of ``n`` markets holds at
    most ``n // 2``), or no count is detectable at the level, every design's
    MDE is infinite, no floor can help, and the sweep is the one without the
    search.
    """
    from ...exceptions import MlsynthEstimationError

    sweep = []
    results = {}
    unit_weights = (None if inputs.weights is None
                    else dict(zip(inputs.unit_names, map(float, inputs.weights))))
    asked = int(run_kwargs.get("min_pairs", 1))
    sizes = [int(idx.size) for idx in inputs.arm_units.values()]
    detect = _detectable_pairs(run_kwargs["power_alpha"]) if pair_search else 0
    search = bool(pair_search) and detect is not None and detect <= sum(n // 2 for n in sizes)
    for q in range(1, q_upper + 1):
        floor = _first_floor(asked, q, len(sizes), detect) if search else asked
        last = _last_floor(sizes, q) if search else asked
        pools = {} if search else None
        while floor <= last:
            try:
                # The sweep's designs are candidates; only the one returned names its
                # excluded markets (_auto_select_q re-warns for it).
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
                    cand = run_pangeo(
                        inputs, max_supergeo_size=q, compute_power=True,
                        compute_q_sweep=False, pools=pools, **{**run_kwargs, "min_pairs": floor},
                    )
            except (MlsynthEstimationError, PangeoNoDesignError) as err:
                if isinstance(err, PangeoNoDesignError) and refused is not None:
                    refused.append(err)
                sweep.append({"q": q, "min_pairs": floor, "feasible": False, "n_program_pairs": 0,
                              "mean_program_mde_pct": None, "mde_se": None,
                              "rand_floor": None})
                break
            results[(q, floor)] = cand
            mde = _design_mde(cand, unit_weights)
            n_pairs = cand.power.program.n_pairs if cand.power else 0
            b = int(cand.metadata.get("n_holdout", 0) or 0)
            # SD-of-SD small-sample SE of the MDE: relative SE ~ 1/sqrt(2(B-1)).
            mde_se = (mde / np.sqrt(2.0 * (b - 1))
                      if (b > 1 and np.isfinite(mde)) else None)
            sweep.append({
                "q": q, "min_pairs": floor, "feasible": True, "n_program_pairs": n_pairs,
                "mean_program_mde_pct": mde,
                "mde_se": float(mde_se) if mde_se is not None else None,
                "rand_floor": 2.0 / 2 ** n_pairs if n_pairs else None,
            })
            # One past the fewest pairs an arm holds, and past this floor at the least: the floors rise strictly,
            # so the path ends. Without the search that is past the one floor asked for.
            floor = max(floor, min(len(design.pairs) for design in cand.arm_designs.values())) + 1
    return sweep, results


def _auto_select_q(
    inputs: PangeoInputs,
    *,
    pair_search: bool = False,
    min_pairs: int,
    fast: Optional[bool] = None,
    fast_candidates: int = 5,
    objective: str,
    recency_decay: float,
    frac_E: float,
    covariate_weights: Optional[Dict[str, float]],
    compute_power: bool,
    power_target: float,
    power_alpha: float,
    power_post_periods: Optional[Sequence[int]],
    att_augment: bool = True,
    att_trend: bool = False,
    q_selection: str = "mde_min",
    q_min_pairs: int = 1,
    mip_backend: str = "auto",
    mip_rel_gap: float = 0.0,
    mip_abs_gap: float = 0.0,
    assignment_seed: int = 0,
    certify_node_limit: Optional[int] = None,
    popmusic_node_limit: Optional[int] = None,
    noise_stop_block: Optional[int] = None,
    search_node_limit: Optional[int] = None,
    search_work_limit: Optional[int] = None,
    certify_work_limit: Optional[int] = None,
    popmusic_work_limit: Optional[int] = None,
    search_threads: Optional[int] = None,
    count_split: bool = True,
    odd_set_cuts: bool = True,
    max_stratum_size: Optional[int] = None,
    seed_exact_search: bool = True,
    certify_past_column_limit: bool = True,
    verbose: bool = False,
    borders: Optional[np.ndarray] = None,
    spend_gap: Optional[Tuple[np.ndarray, float]] = None,
    budget: Optional[Tuple[np.ndarray, "_budget.BudgetLimits"]] = None,
) -> PangeoResults:
    """Choose Q automatically from a sweep over feasible sizes.

    Designs every feasible ``Q`` in ``1..min(ceil(smallest_arm/2), 6)`` --
    the range over which Q meaningfully trades off matching granularity (and
    hence absolute residual variance) against pair count -- and picks one via
    :func:`_select_row` (``q_selection``: ``"mde_min"`` or ``"pareto_1se"``).
    Infeasible Q (no exact cover, e.g. ``Q=1`` for an odd-sized arm) are
    skipped. The full sweep -- each Q's pair count, mean program MDE and its
    SE, and the ``2/2**pairs`` randomization p-value floor -- is stored in
    ``metadata["q_sweep"]`` so the choice is auditable.

    With ``pair_search`` the sweep holds each size's designs at rising floors
    on the pair count (:func:`_sweep_designs`) and the same rule chooses among
    them. ``metadata["q_pair_floor"]`` is the floor the design returned was
    designed at: the fit at ``max_supergeo_size=q_selected`` and
    ``min_pairs=q_pair_floor`` is that design. The score is read on the
    held-out window, and the lowest of several scores is an optimistic
    estimate of its own design's, more so the more rows are compared.
    """
    from ...exceptions import MlsynthEstimationError

    run_kwargs = dict(
        noise_stop_block=noise_stop_block,
        min_pairs=min_pairs, fast=fast, fast_candidates=fast_candidates,
        objective=objective, recency_decay=recency_decay, frac_E=frac_E,
        covariate_weights=covariate_weights, power_target=power_target,
        power_alpha=power_alpha, power_post_periods=power_post_periods,
        att_augment=att_augment, att_trend=att_trend,
        mip_backend=mip_backend, mip_rel_gap=mip_rel_gap,
        mip_abs_gap=mip_abs_gap, assignment_seed=assignment_seed,
        certify_node_limit=certify_node_limit,
        popmusic_node_limit=popmusic_node_limit,
        search_node_limit=search_node_limit,
        search_work_limit=search_work_limit,
        certify_work_limit=certify_work_limit,
        popmusic_work_limit=popmusic_work_limit,
        search_threads=search_threads,
        count_split=count_split,
        odd_set_cuts=odd_set_cuts,
        max_stratum_size=max_stratum_size,
        seed_exact_search=seed_exact_search,
        certify_past_column_limit=certify_past_column_limit,
        verbose=verbose, borders=borders, spend_gap=spend_gap,
        budget=budget, budget_checked=True,
    )
    refused = []
    sweep, results = _sweep_designs(
        inputs, q_upper=_q_upper(inputs), run_kwargs=run_kwargs, refused=refused, pair_search=pair_search)

    row = _select_row(sweep, method=q_selection, q_min_pairs=q_min_pairs)
    if row is None:
        if refused and not results:
            # No Q has a design at all, and some for want of one that keeps the halves apart or the spend within
            # max_pair_spend_gap: that is the reason.
            raise refused[-1]
        raise MlsynthEstimationError(
            "PANGEO: no feasible Q found for automatic selection; pass "
            "max_supergeo_size explicitly."
        )
    q_selected = row["q"]
    best = results[(q_selected, row["min_pairs"])]
    for arm, design in best.arm_designs.items():
        _warn_excluded(arm, design.n_units, design.excluded_units)
    metadata = {**best.metadata, "q_auto_selected": True,
                "q_selected": q_selected, "q_selection": q_selection,
                "q_pair_search": bool(pair_search), "q_pair_floor": row["min_pairs"],
                "q_sweep": sweep}
    power = best.power if compute_power else None
    return best.model_copy(update={"metadata": metadata, "power": power})
