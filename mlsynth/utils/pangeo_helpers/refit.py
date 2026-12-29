"""PANGEO's returned design, made on every pre-period week after the held-out weeks have made the choices.

A design is a choice of groups and of each group's split; the coins that treat one half of each come after it. The
pre-period is split in two (``frac_E``, :func:`.pipeline._windows`): a design made on the first part is judged on the
second, which it did not read. The held-out weeks answer three questions about a handful of finished designs, the group
size, the floor on the pair count and the number of pairs left out, and one about the design judged, its minimum
detectable effect. They cannot choose the groups themselves: 44 markets pair in about 6e26 ways, and the pairing that
does best on a few weeks is, among that many, the luckiest one.

Those answers given, no week need be kept from the solver, so :func:`design` runs it once more on all of them, with the
size, the floor and the counts chosen. This is model selection by validation followed by a refit on all the data
(scikit-learn's ``GridSearchCV(refit=True)``); the sign-flip test asks only that the design be fixed before the coins
(``effects._adid_flip_inference``), whichever weeks it read.

The judged design is not thrown away. The returned design read every week, so its own gaps over any of them understate
the noise to come, and two numbers need noise measured on weeks a design did not read: the minimum detectable effect and
the time-based test after the experiment (:mod:`.time_based`). Both are taken from the judged design, which is kept on
``PangeoResults.validation``. They describe a design made the same way on fewer weeks, not the returned one.

Each of the two designs describes itself. The returned one held no week out, so its pairs carry no held-out residuals
(:func:`_without_held_out_residuals`) and its metadata say so (``n_holdout`` is 0); the judged one's residuals and
windows are on ``validation``.
"""

from __future__ import annotations

import dataclasses
import logging
import warnings
from typing import Any, Callable, Dict, Optional

import numpy as np

from .pipeline import _merge_small_strata, _windows
from .power import compute_pangeo_power
from .setup import PangeoInputs
from .structures import ArmDesign, PangeoExcludedUnitWarning, PangeoResults, ValidationDesign

logger = logging.getLogger(__name__)

_EVERY_WEEK = 1.0
"""The ``frac_E`` that holds nothing out, so that every week serves the design (:func:`.pipeline._windows`)."""


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so
    the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)


def _announce(options: Dict[str, Any], k: int, of: int, what: str) -> None:
    """With ``verbose`` on, the line that opens a solve, ahead of the solver's own."""
    if options.get("verbose"):
        _ensure_handler()
        logger.info("PANGEO design %d of %d: %s", k, of, what)


def _is_judged(options: Dict[str, Any], for_the_test: bool) -> bool:
    """Whether anything the caller asked for is read from held-out weeks: the group size or its sweep, the power
    analysis, the strata's price, the exclusion's criterion or count, or the time-based test (``for_the_test``)."""
    exclusion = options.get("exclude_pairs", 0)
    return bool(for_the_test or options.get("max_supergeo_size") is None or options.get("compute_power")
                or options.get("compute_q_sweep") or options.get("compare_unstratified") or exclusion == "cv"
                or (exclusion != 0 and options.get("exclusion_spend") is not None))


def _second_options(options: Dict[str, Any], judged: PangeoResults) -> Dict[str, Any]:
    """The options of the solve on every week: the caller's, with what the held-out weeks chose written in and what
    is read from them switched off. Options the solver does not take (groups of three take fewer) are left out."""
    chosen = {
        "frac_E": _EVERY_WEEK,
        "max_supergeo_size": judged.max_supergeo_size,
        "min_pairs": judged.metadata.get("q_pair_floor", options["min_pairs"]),
        "q_pair_search": False,
        "compute_power": False,
        "compute_q_sweep": False,
        "compare_unstratified": False,
    }
    if options.get("exclude_pairs") == "cv":
        chosen["exclude_pairs"] = {arm: d.excluded_pairs for arm, d in judged.arm_designs.items()}
    return {**options, **{k: v for k, v in chosen.items() if k in options}}


def design(solve: Callable[..., PangeoResults], inputs: PangeoInputs, options: Dict[str, Any], *,
           refit: bool = True, for_the_test: bool = False,
           launched: Optional[Callable[[PangeoInputs], PangeoResults]] = None) -> PangeoResults:
    """The design :meth:`mlsynth.PANGEO.fit` returns (module docstring).

    Parameters
    ----------
    solve : callable
        :func:`.pipeline.run_pangeo` or :func:`.triplet_design.run_triplets`: one design on one window.
    inputs : PangeoInputs
        The prepared pre-period panel.
    options : dict
        ``solve``'s keyword arguments, as the caller asked for them.
    refit : bool
        Make the returned design on every week. ``False`` returns the judged design itself.
    for_the_test : bool
        A post-period follows, so the time-based test needs noise from held-out weeks.
    launched : callable, optional
        Reads the design the experiment ran off the panel (:func:`.launched_design.read_launched`). That design is
        returned, whatever ``refit`` says, and at most the judged one is solved for (:func:`_as_launched`).

    Returns
    -------
    PangeoResults
        One solve serves where the panel is too short to hold weeks out, where ``refit`` is off, and where nothing is
        read from held-out weeks; ``validation`` is then ``None``.
    """
    if launched is not None:
        return _as_launched(solve, inputs, options, launched(inputs), for_the_test=for_the_test)
    T0 = int(inputs.Y.shape[1])
    e_idx, b_idx, holdout = _windows(T0, options["frac_E"])
    every = f"made on all {T0} pre-periods"
    first = every if not holdout else (
        f"made on the first {e_idx.size} of {T0} pre-periods, judged on the last {b_idx.size}")
    if not (refit and holdout):
        _announce(options, 1, 1, first)
        only = solve(inputs, **options)
        return only.model_copy(update={"metadata": {
            **only.metadata, "refit_design": bool(refit)}})
    # Strata too small to design are merged here, on the first part of the weeks, whatever is judged. Merged on every
    # week they could come out otherwise: a size or a floor chosen for the first might not fit the second, and a design
    # run with nothing to judge would group the markets differently from the analysis run that reads its experiment.
    inputs = _merge_small_strata(inputs, objective=options["objective"], frac_E=options["frac_E"],
                                 recency_decay=options["recency_decay"],
                                 covariate_weights=options.get("covariate_weights"))
    if not _is_judged(options, for_the_test):
        _announce(options, 1, 1, every)
        only = solve(inputs, **{**options, "frac_E": _EVERY_WEEK})
        return only.model_copy(update={
            "arm_designs": _without_held_out_residuals(only.arm_designs),
            "metadata": {**only.metadata, "frac_E": options["frac_E"], "refit_design": True}})
    _announce(options, 1, 2, first)
    with warnings.catch_warnings():               # the markets left out are the returned design's to name
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        judged = solve(inputs, **options)
    _announce(options, 2, 2, f"{every}, max_supergeo_size={judged.max_supergeo_size}; this one is returned")
    final = solve(inputs, **_second_options(options, judged))
    return _joined(judged, final)


def _as_launched(solve: Callable[..., PangeoResults], inputs: PangeoInputs, options: Dict[str, Any],
                 final: PangeoResults, *, for_the_test: bool) -> PangeoResults:
    """The launched design ``final``, with the noise of held-out weeks from a design made the way it was.

    Which weeks the launched design read is not known, so its own gaps cannot stand for weeks it did not. The judged
    design is solved for as ever, when something asked for reads it. What the held-out weeks would choose was settled at
    the launch and is written in: the size when none is given, with the pair count as its floor under
    ``q_pair_search``, and the pairs left out in place of ``"cv"``. On a panel too short to hold weeks out nothing is
    solved, and the power analysis reads the launched groups' own gaps, with its warning that they are in-sample."""
    arms, settled = final.arm_designs, {}
    if options["max_supergeo_size"] is None:
        settled = {"max_supergeo_size": final.max_supergeo_size, "compute_q_sweep": False}
        if options.get("q_pair_search"):
            settled.update(q_pair_search=False, min_pairs=min(len(d.pairs) for d in arms.values()))
    if options.get("exclude_pairs") == "cv":
        settled["exclude_pairs"] = {arm: d.excluded_pairs for arm, d in arms.items()}
    options = {**options, **{k: v for k, v in settled.items() if k in options}}
    e_idx, b_idx, holdout = _windows(int(inputs.Y.shape[1]), options["frac_E"])
    judges = bool(holdout) and _is_judged(options, for_the_test)
    groups = sum(len(d.pairs) for d in final.arm_designs.values())
    _announce(options, 1, 1 + judges, f"the {groups} groups of launched_design are read; this one is returned")
    if judges:
        _announce(options, 2, 2, f"made on the first {e_idx.size} of {inputs.Y.shape[1]} pre-periods, judged on the "
                                 f"last {b_idx.size} for the noise of weeks a design did not read")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=PangeoExcludedUnitWarning)     # about a design nobody ran
            judged = solve(inputs, **options)
        final = _joined(judged, final)
        # the judged design's cost at each number of pairs left out did not choose the launched one's
        final.arm_designs.update({arm: dataclasses.replace(d, exclusion_criterion=[])
                                  for arm, d in final.arm_designs.items()})
    else:
        final = final.model_copy(update={"arm_designs": _without_held_out_residuals(final.arm_designs)})
        if options.get("compute_power"):
            final = final.model_copy(update={"power": compute_pangeo_power(
                final.arm_designs, post_periods=options["power_post_periods"], alpha=options["power_alpha"],
                power_target=options["power_target"], unit_weights=None if inputs.weights is None else dict(
                    zip(inputs.unit_names, map(float, inputs.weights))))})
    return final.model_copy(update={"metadata": {**final.metadata, "refit_design": None}})


def _without_held_out_residuals(arm_designs: Dict[Any, ArmDesign]) -> Dict[Any, ArmDesign]:
    """``arm_designs``, made on every week, with no residuals under the names of the held-out ones. A solve that holds
    nothing out fills ``holdout_resid`` and ``ratio_resid`` with residuals on the weeks it read. Read as held-out ones
    they put the minimum detectable effect at 0.23 to 0.33 times the judged design's, on twelve simulated panels of 52
    markets: a factor of 0.28 to 0.57 because the groups were matched on those weeks, and one of 0.54 to 0.80 because
    each pair's regression was fitted on them."""
    none = dict(holdout_resid=np.empty(0), ratio_resid=np.empty(0))
    return {arm: dataclasses.replace(d, pairs=[dataclasses.replace(p, **none) for p in d.pairs])
            for arm, d in arm_designs.items()}


def _joined(judged: PangeoResults, final: PangeoResults) -> PangeoResults:
    """The design on every week, carrying what the held-out weeks said: the judged design, its power analysis, the
    sweep and the choice made from it, the strata's price and each arm's exclusion criterion."""
    told = {k: v for k, v in judged.metadata.items() if k.startswith("q_") or k in ("strata_price", "frac_E")}
    arms = {arm: dataclasses.replace(d, exclusion_criterion=judged.arm_designs[arm].exclusion_criterion)
            for arm, d in _without_held_out_residuals(final.arm_designs).items()}
    return final.model_copy(update={
        "arm_designs": arms,
        "power": judged.power,
        "strata_price": judged.strata_price,
        "metadata": {**final.metadata, **told, "refit_design": True},
        "validation": ValidationDesign(
            arm_designs=judged.arm_designs, max_supergeo_size=int(judged.max_supergeo_size),
            n_estimation=int(judged.metadata["n_estimation"]), n_holdout=int(judged.metadata["n_holdout"]),
            mip_reports=judged.mip_reports),
    })
