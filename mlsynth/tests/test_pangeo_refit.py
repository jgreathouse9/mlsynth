"""PANGEO makes the design it returns on every pre-period week (``refit_design``), and its ATT carries no trend unless
asked (``att_trend``).

The pre-period is split in two (``frac_E``). A design made on the first part is judged on the second, which it never
read: that chooses the group size, the floor on the pair count and the number of pairs left out, and gives the minimum
detectable effect. Those choices made, the same solver runs once more on every pre-period week, and that design is
returned. The judged design is kept on ``results.validation``: the noise it measured on weeks it did not read stands
behind ``results.power`` and behind the time-based test after the experiment, because the returned design read every
week and its gaps over any of them understate the noise to come.

``refit_design=False`` returns the judged design itself, which is what every fit returned before the option.
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, pipeline, refit as refit_module, triplet_design
from mlsynth.utils.pangeo_helpers.power import compute_pangeo_power
from mlsynth.utils.pangeo_helpers.structures import (
    PangeoExcludedUnitWarning, PangeoInSampleNoiseWarning, ValidationDesign)
from mlsynth.utils.pangeo_helpers.time_based import time_based_inference, window_noise
from mlsynth.utils.pangeo_helpers.trimmed_power import simulate_trimmed_power

T0 = 40
SEEN = 28                                                 # round(0.7 * 40)


def _panel(n=8, seed=1, post=0, arms=("A",), T=T0, **columns):
    d = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T + post, seed=seed)
    d["post"] = (d["time"].rank(method="dense") > T).astype(int)
    for name, make in columns.items():
        d[name] = make(d)
    return d


def _fit(d, loud=False, **kw):
    cfg = {"df": d, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "display_graphs": False, **kw}
    with warnings.catch_warnings():
        if not loud:
            warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _pairs(res):
    designs = res if isinstance(res, dict) else res.arm_designs
    return [p for d in designs.values() for p in d.pairs]


def _groups(res):
    """The design's groups with their halves (or supergeos), whichever the coins treat."""
    return {frozenset(map(frozenset, [p.treatment, *(p.controls or [p.control])])) for p in _pairs(res)}


def _wide(d):
    pre = d[d["post"] == 0]
    return pre.pivot(index="unit", columns="time", values="sales").sort_index()


def _cost(groups, wide):
    """The design's cost on ``wide``'s weeks, written out apart from the library: each pair's squared movement of its
    gap about the gap's mean, summed; for a group of three, its three gaps' over four."""
    total = 0.0
    for sides in map(tuple, groups):
        for a, b in itertools.combinations(sides, 2):
            gap = wide.loc[sorted(a)].mean().to_numpy() - wide.loc[sorted(b)].mean().to_numpy()
            total += float(((gap - gap.mean()) ** 2).sum()) / (1.0 if len(sides) == 2 else 4.0)
    return total


def _cheapest(wide, q):
    """The cheapest design of halves of at most ``q``, by trying every one."""
    units = list(wide.index)
    split = {}
    for size in range(2, 2 * q + 1):
        for g in itertools.combinations(units, size):
            split[g] = min(_cost([(a, tuple(u for u in g if u not in a))], wide)
                           for k in range(max(1, size - q), min(q, size - 1) + 1)
                           for a in itertools.combinations(g, k) if g[0] in a)

    @functools.lru_cache(maxsize=None)
    def best(left):
        if not left:
            return 0.0
        return min((split[g] + best(tuple(u for u in left if u not in g))
                    for g in split if g[0] == left[0] and set(g) <= set(left)), default=math.inf)

    return best(tuple(units))


@pytest.fixture
def solves(monkeypatch):
    """Every design the library makes, as ``(function, frac_E, max_supergeo_size)``, the sweep's among them."""
    seen = []

    def spy(module, name):
        real = getattr(module, name)

        def call(inputs, **kw):
            seen.append((name, kw.get("frac_E"), kw.get("max_supergeo_size")))
            return real(inputs, **kw)
        monkeypatch.setattr(module, name, call)

    from mlsynth.estimators import pangeo as estimator
    spy(estimator, "run_pangeo")
    spy(estimator, "run_triplets")
    return seen


# --- smoke -----------------------------------------------------------------------------------------------------------

def test_smoke_a_default_fit_returns_a_design_on_every_week_and_keeps_the_judged_one():
    d = _panel(14)
    res = _fit(d)
    v = res.validation
    assert isinstance(v, ValidationDesign)
    assert (v.n_estimation, v.n_holdout) == (SEEN, T0 - SEEN)
    assert v.max_supergeo_size == res.max_supergeo_size == res.metadata["q_selected"]
    assert res.metadata["refit_design"] is True
    assert (res.metadata["n_estimation"], res.metadata["n_holdout"]) == (T0, 0)
    assert res.metadata["frac_E"] == 0.7
    for designs in (res.arm_designs, v.arm_designs):
        members = sorted(u for p in _pairs(designs) for u in [*p.treatment, *p.control])
        assert members == sorted(set(d["unit"]) - set(designs["A"].excluded_units))
    assert math.isfinite(res.power.program.points[0].mde_pct)


# --- unit: which design comes back -----------------------------------------------------------------------------------

@pytest.mark.parametrize("q, seed", [(1, 1), (1, 4), (1, 9), (2, 0), (2, 1), (2, 2)])
def test_the_returned_design_is_the_cheapest_on_every_week_and_the_judged_one_on_the_first(q, seed):
    d = _panel(8, seed=seed)
    res, wide = _fit(d, max_supergeo_size=q), _wide(d)
    first = wide.iloc[:, :SEEN]
    assert _cost(_groups(res), wide) == pytest.approx(_cheapest(wide, q), rel=1e-9)
    assert _cost(_groups(res.validation.arm_designs), first) == pytest.approx(_cheapest(first, q), rel=1e-9)
    assert _groups(res) != _groups(res.validation.arm_designs), "the two agree, so this panel tells nothing apart"


def test_the_switch_returns_the_judged_design_itself():
    d = _panel(14)
    new, old = _fit(d), _fit(d, refit_design=False)
    assert old.validation is None
    assert old.metadata["refit_design"] is False
    assert (old.metadata["n_estimation"], old.metadata["n_holdout"]) == (SEEN, T0 - SEEN)
    assert _groups(old) == _groups(new.validation.arm_designs)
    assert old.held_out_designs is old.arm_designs
    assert new.held_out_designs is new.validation.arm_designs
    for a, b in zip(_pairs(old), _pairs(new.validation.arm_designs)):
        np.testing.assert_array_equal(a.holdout_resid, b.holdout_resid)


def test_the_choices_and_the_mde_are_the_judged_designs():
    d = _panel(14)
    new, old = _fit(d), _fit(d, refit_design=False)
    assert new.metadata["q_sweep"] == old.metadata["q_sweep"]
    assert new.metadata["q_selected"] == old.metadata["q_selected"]
    assert new.metadata["q_auto_selected"] is True
    assert new.metadata["q_pair_floor"] == old.metadata["q_pair_floor"]
    assert [p.mde_pct for p in new.power.program.points] == [p.mde_pct for p in old.power.program.points]
    assert [p.time_based.se for p in new.power.program.points] == [p.time_based.se for p in old.power.program.points]


def test_the_returned_pairs_diagnostics_read_every_week():
    d = _panel(8)
    res, wide = _fit(d, max_supergeo_size=2), _wide(d)
    for p in _pairs(res):
        gap = wide.loc[p.treatment].mean().to_numpy() - wide.loc[p.control].mean().to_numpy()
        assert p.gap_variance == pytest.approx(float(((gap - gap.mean()) ** 2).sum()), rel=1e-9)
        assert p.gap_level == pytest.approx(gap.mean(), rel=1e-9)
        assert p.treatment_mean.size == T0
    assert res.arm_designs["A"].total_gap_variance == pytest.approx(_cost(_groups(res), wide), rel=1e-9)


def test_the_floor_the_pair_search_chose_holds_in_the_returned_design():
    d = _panel(16, seed=0)
    res = _fit(d, q_pair_search=True)
    floor = res.metadata["q_pair_floor"]
    assert floor > 1, "the search chose no floor, so this panel cannot tell a design at the floor from one without"
    assert len(res.arm_designs["A"].pairs) >= floor
    at = _fit(d, max_supergeo_size=res.metadata["q_selected"], min_pairs=floor)
    assert _groups(res) == _groups(at)


def test_the_floor_reaches_the_second_solve(monkeypatch):
    """The cheapest design may meet the floor unasked; the second solve is told it all the same."""
    seen = []
    real = pipeline.run_pangeo

    def spy(inputs, **kw):
        seen.append((kw["min_pairs"], kw["max_supergeo_size"], kw["q_pair_search"]))
        return real(inputs, **kw)
    monkeypatch.setattr("mlsynth.estimators.pangeo.run_pangeo", spy)
    res = _fit(_panel(16, seed=0), q_pair_search=True)
    assert seen == [(1, None, True), (res.metadata["q_pair_floor"], res.metadata["q_selected"], False)]


def test_the_seed_labels_the_returned_design_as_one_solve_would():
    """The coins are dealt over the returned pairs from the seed, so the analysis run reads the experiment's."""
    d = _panel(8)
    res = _fit(d, max_supergeo_size=2, assignment_seed=11)
    again = _fit(d, max_supergeo_size=2, assignment_seed=11, compute_power=False)
    assert res.assignment == again.assignment
    coins = np.random.default_rng(11).integers(0, 2, size=len(_pairs(res))).astype(bool)
    by_first = sorted(_pairs(res), key=lambda p: min([*p.treatment, *p.control]))
    assert [p.first_half_treated for p in by_first] == list(coins)
    assert res.selected_units == [u for u, s in res.assignment.items() if s == "treatment"]


def test_an_analysis_run_reads_the_design_runs_groups_and_coins():
    d = _panel(8, post=6)
    design = _fit(d[d["post"] == 0], max_supergeo_size=2)
    analysis = _fit(d, max_supergeo_size=2, post_col="post")
    assert design.assignment == analysis.assignment and analysis.effects is not None


# --- unit: how many solves ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw, expected", [
    (dict(max_supergeo_size=2, compute_power=False), [1.0]),                          # nothing to judge
    (dict(max_supergeo_size=2), [0.7, 1.0]),                                          # the minimum detectable effect
    (dict(compute_power=False), [0.7, 1.0]),                                          # the group size
    (dict(max_supergeo_size=2, compute_power=False, compute_q_sweep=True), [0.7, 1.0]),
    (dict(max_supergeo_size=2, compute_power=False, refit_design=False), [0.7]),
    (dict(max_supergeo_size=2, refit_design=False), [0.7]),
])
def test_a_second_design_is_made_only_when_something_is_judged(solves, kw, expected):
    _fit(_panel(8), **kw)
    assert [f for _, f, _ in solves] == expected


def test_an_analysis_run_judges_for_the_time_based_test(solves):
    d = _panel(8, post=6)
    res = _fit(d, max_supergeo_size=2, compute_power=False, post_col="post")
    assert [f for _, f, _ in solves] == [0.7, 1.0]
    assert res.power is None and math.isfinite(res.effects.time_based["program"].se)


def test_a_post_column_with_no_post_rows_judges_nothing(solves):
    _fit(_panel(8), max_supergeo_size=2, compute_power=False, post_col="post")
    assert [f for _, f, _ in solves] == [1.0]


def test_a_design_with_nothing_to_judge_carries_no_judged_design():
    res = _fit(_panel(8), max_supergeo_size=2, compute_power=False)
    assert res.validation is None and res.power is None
    assert (res.metadata["n_estimation"], res.metadata["n_holdout"]) == (T0, 0)
    assert res.metadata["frac_E"] == 0.7 and res.metadata["refit_design"] is True


# --- unit: each design describes itself ------------------------------------------------------------------------------
#
# The returned design read every week. Its pairs carried residuals on those weeks under the names of the held-out ones
# (``holdout_resid``, ``ratio_resid``), and its metadata the judged design's windows. ``compute_pangeo_power`` on
# ``results.arm_designs``, which had reproduced ``results.power`` until the second solve, then gave a minimum detectable
# effect of 0.23 to 0.33 times the reported one on twelve panels of 52 markets, with nothing said.

def _in_sample(record):
    return [w for w in record if issubclass(w.category, PangeoInSampleNoiseWarning)]


@pytest.mark.parametrize("kw", [{}, {"supergeos_per_group": 3}])
@pytest.mark.parametrize("judged", [True, False])
def test_the_returned_pairs_carry_no_held_out_residual(kw, judged):
    res = _fit(_panel(9), max_supergeo_size=2, compute_power=judged, **kw)
    assert (res.validation is not None) is judged
    assert all(p.holdout_resid.size == p.ratio_resid.size == 0 for p in _pairs(res))
    if judged:
        assert all(p.holdout_resid.size == p.ratio_resid.size == T0 - SEEN for p in _pairs(res.validation.arm_designs))


def test_power_read_from_the_judged_design_is_the_reported_one_and_says_nothing():
    res = _fit(_panel(14), max_supergeo_size=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        again = compute_pangeo_power(res.held_out_designs)
    assert not _in_sample(record)
    assert [p.mde_absolute for p in again.program.points] == [p.mde_absolute for p in res.power.program.points]


def test_power_read_from_the_returned_design_says_its_noise_is_in_sample():
    res = _fit(_panel(14), max_supergeo_size=1)
    with pytest.warns(PangeoInSampleNoiseWarning, match="held_out_designs"):
        naive = compute_pangeo_power(res.arm_designs)
    # What the warning is about: the number is under the honest one.
    assert naive.program.points[0].se < res.power.program.points[0].se


@pytest.mark.parametrize("name", ["holdout_resid", "ratio_resid"])
@pytest.mark.parametrize("size, in_sample", [(0, True), (1, True), (2, False), (T0 - 1, False), (T0, True)])
def test_either_residual_missing_or_as_long_as_the_pre_period_is_in_sample(name, size, in_sample):
    """A residual series of fewer than two weeks is not used, and one as long as the pre-period was read on it all."""
    res = _fit(_panel(14), max_supergeo_size=1)
    arm = res.held_out_designs["A"]
    pairs = [dataclasses.replace(arm.pairs[0], **{name: np.linspace(-1.0, 1.0, size)}), *arm.pairs[1:]]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        compute_pangeo_power({"A": dataclasses.replace(arm, pairs=pairs)})
    assert bool(_in_sample(record)) is in_sample


def test_the_simulated_power_of_the_returned_design_says_so_too():
    res = _fit(_panel(14), max_supergeo_size=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        simulate_trimmed_power(res.power, res.held_out_designs, draws=8)
    assert not _in_sample(record)
    with pytest.warns(PangeoInSampleNoiseWarning, match="held_out_designs"):
        simulate_trimmed_power(res.power, res.arm_designs, draws=8)


def test_a_fit_that_holds_weeks_out_never_warns_of_in_sample_noise():
    d = _panel(8, post=4, ads=lambda d: d["sales"] * 0.01 + 1.0)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _fit(d, loud=True, post_col="post", compute_q_sweep=True, spend_col="ads", power_simulations=8)
    assert not _in_sample(record)


def test_a_fit_with_no_week_held_out_warns_that_its_mde_is_in_sample():
    with pytest.warns(PangeoInSampleNoiseWarning):
        _fit(_panel(8, T=5), loud=True, max_supergeo_size=1)


# --- unit: the noise of the tests ------------------------------------------------------------------------------------

def _noise(pairs, wide, X):
    """The time-based noise from the pairs' groups and the outcome, apart from the library's records."""
    G = np.vstack([wide.loc[p.treatment].mean().to_numpy() - wide.loc[p.control].mean().to_numpy() for p in pairs])
    return window_noise(G, np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float), T0 - SEEN, X)


@pytest.mark.parametrize("arms", [("A",), ("A", "B")])
def test_the_time_based_test_takes_its_noise_from_the_judged_design(arms):
    d = _panel(10, seed=2, post=6, arms=arms)
    res = _fit(d, max_supergeo_size=2, post_col="post")
    wide = _wide(d)
    judged = _noise(_pairs(res.validation.arm_designs), wide, 6)
    own = _noise(_pairs(res), wide, 6)
    got = res.effects.time_based["program"]
    assert got.se == pytest.approx(judged.se, rel=1e-9) and got.df == pytest.approx(judged.df, rel=1e-9)
    assert own.se < 0.9 * judged.se, "the returned design's own noise is not understated here, so nothing is tested"
    assert got.att == res.effects.randomization["program"].att
    want = time_based_inference("program", got.att, judged, alpha=0.05)
    assert got.p_value == pytest.approx(want.p_value, rel=1e-6)
    for arm in arms:
        assert res.effects.time_based[arm].se == pytest.approx(
            _noise(res.validation.arm_designs[arm].pairs, wide, 6).se, rel=1e-9)


def test_the_time_based_noise_is_measured_on_the_adjusted_outcome():
    """With a covariate the outcome follows, the judged design's noise is read after the adjustment, as the estimate
    is: far below the noise of the outcome as it stands."""
    d = _panel(10, seed=2, post=6)
    rng = np.random.default_rng(0)
    d["rain"] = rng.normal(size=len(d))
    d["sales"] = d["sales"] + 3.0 * d["sales"].std() * d["rain"]
    kw = dict(max_supergeo_size=2, post_col="post")
    plain, adjusted = _fit(d, **kw), _fit(d, adjust_covariates=["rain"], **kw)
    assert _groups(plain.validation.arm_designs) == _groups(adjusted.validation.arm_designs)
    assert adjusted.effects.time_based["program"].se < 0.2 * plain.effects.time_based["program"].se


def test_weighted_markets_weight_the_judged_noise():
    d = _panel(10, seed=2, post=6, pop=lambda d: d["unit"].astype("category").cat.codes % 4 + 1.0)
    res = _fit(d, max_supergeo_size=2, post_col="post", weight_col="pop")
    pop = d.groupby("unit")["pop"].first()
    wide = _wide(d)

    def mean(units):
        w = pop[units].to_numpy()
        return w @ wide.loc[units].to_numpy() / w.sum()
    pairs = _pairs(res.validation.arm_designs)
    G = np.vstack([mean(p.treatment) - mean(p.control) for p in pairs])
    w = np.array([pop[p.treatment].sum() + pop[p.control].sum() for p in pairs])
    assert res.effects.time_based["program"].se == pytest.approx(window_noise(G, w, T0 - SEEN, 6).se, rel=1e-9)


def test_the_simulated_power_reads_the_judged_residuals():
    d = _panel(14, spend=lambda d: 1.0 + 0.01 * d["sales"])
    kw = dict(max_supergeo_size=1, power_simulations=20, power_post_periods=[4], spend_col="spend")
    new, old = _fit(d, **kw), _fit(d, refit_design=False, **kw)
    a, b = (r.power.program.points[0].trimmed for r in (new, old))
    assert a is not None and repr(a) == repr(b)              # repr: a field without a budget is nan


def test_the_sign_flip_test_and_the_estimate_read_the_returned_design():
    d = _panel(8, post=6)
    res = _fit(d, max_supergeo_size=2, post_col="post")
    wide = d.pivot(index="unit", columns="time", values="sales").sort_index()
    pairs = _pairs(res)
    w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float)
    gap = np.vstack([wide.loc[p.treatment].mean() - wide.loc[p.control].mean() for p in pairs])
    did = w @ (gap[:, T0:].mean(axis=1) - gap[:, :T0].mean(axis=1)) / w.sum()
    assert res.effects.randomization["program"].att == pytest.approx(did, rel=1e-9)


# --- unit: the options that read the held-out weeks ----------------------------------------------------------------

def _spend(d):
    return 5.0 + 0.02 * d["sales"].abs()


def test_the_cross_validated_count_is_the_judged_designs_and_the_pairs_are_formed_on_every_week():
    d = _panel(16, seed=1, arms=("A", "B"), spend=_spend)
    kw = dict(max_supergeo_size=1, spend_col="spend", exclude_pairs="cv", compute_power=False)
    new, old = _fit(d, **kw), _fit(d, refit_design=False, **kw)
    counts = {a: x.excluded_pairs for a, x in old.arm_designs.items()}
    assert len(set(counts.values())) == 2, f"both arms leave out the same count ({counts}): the arms are not told apart"
    for arm, design in new.arm_designs.items():
        assert design.excluded_pairs == counts[arm]
        assert design.exclusion_criterion == old.arm_designs[arm].exclusion_criterion
        one = _fit(d[d["arm"] == arm], max_supergeo_size=1, exclude_pairs=counts[arm], compute_power=False)
        assert _groups({arm: design}) == _groups(one)
        assert (design.estimand is None) == (counts[arm] == 0)


def test_a_fixed_count_keeps_its_held_out_curve():
    d = _panel(16, seed=1, spend=_spend)
    kw = dict(max_supergeo_size=1, spend_col="spend", exclude_pairs=1, compute_power=False)
    new, old = _fit(d, **kw), _fit(d, refit_design=False, **kw)
    assert new.arm_designs["A"].exclusion_criterion == old.arm_designs["A"].exclusion_criterion != []
    assert new.arm_designs["A"].excluded_pairs == 1


def test_the_strata_price_compares_the_judged_designs():
    d = _panel(12, region=lambda d: d["unit"].map(lambda u: "n" if int(u[1:]) < 6 else "s"))
    kw = dict(max_supergeo_size=2, strata="region", compute_power=False)
    new, old = _fit(d, compare_unstratified=True, **kw), _fit(d, compare_unstratified=True, refit_design=False, **kw)
    assert new.strata_price == old.strata_price != {}
    assert new.metadata["strata_price"] == old.metadata["strata_price"]
    assert _groups(new) == _groups(_fit(d, **kw))
    region = d.groupby("unit")["region"].first()
    assert all(region[[*p.treatment, *p.control]].nunique() == 1 for p in _pairs(new))


def test_small_strata_are_merged_once_for_both_designs(monkeypatch):
    """Which strata a design may not cross is settled on the weeks the choices were made on: merged again on every
    week they could come out in other sizes, and a floor or a group size chosen for the first would not fit."""
    d = _panel(9, region=_regions)
    merged = []
    real = pipeline._merge_small_strata

    def spy(inputs, **kw):
        out = real(inputs, **kw)
        merged.append((kw["frac_E"], out.merged_strata != inputs.merged_strata))
        return out
    monkeypatch.setattr(pipeline, "_merge_small_strata", spy)
    monkeypatch.setattr(refit_module, "_merge_small_strata", spy)
    res = _fit(d, max_supergeo_size=2, strata="region", small_strata="merge")
    assert [f for f, changed in merged if changed] == [0.7]
    assert res.merged_strata == res.metadata["merged_strata"] != {}
    sizes = [x.stratum_sizes for x in (res.arm_designs["A"], res.validation.arm_designs["A"])]
    assert sizes[0] == sizes[1]


def _regions(d):
    """Region ``s`` holds one market, which ``small_strata="merge"`` joins to a neighbour; ``n`` holds four."""
    return d["unit"].map(lambda u: "s" if u == "A8" else "n" if int(u[1:]) < 4 else "w")


@pytest.mark.parametrize("seed", [14, 29])
def test_the_groups_are_the_same_whether_or_not_anything_was_judged(seed):
    """On these panels the lone market joins one region on the first 70% of the weeks and another on all of them. The
    design run and the analysis run must join it the same way, or the analysis would read another design's groups."""
    d = _panel(9, seed=seed, post=6, region=_regions)
    kw = dict(max_supergeo_size=2, strata="region", small_strata="merge")
    design = _fit(d[d["post"] == 0], compute_power=False, **kw)
    power, analysis = _fit(d[d["post"] == 0], **kw), _fit(d, compute_power=False, post_col="post", **kw)
    assert design.validation is None and power.validation is not None and analysis.validation is not None
    assert design.merged_strata == power.merged_strata == analysis.merged_strata != {}
    assert design.assignment == power.assignment == analysis.assignment


def test_the_log_says_which_design_is_being_made(caplog):
    """With ``verbose`` on, one line opens each solve, ahead of the solver's own; off, nothing is written."""
    name = "mlsynth.utils.pangeo_helpers.refit"
    d = _panel(8, seed=1)
    with caplog.at_level("DEBUG", logger=name):
        _fit(d, max_supergeo_size=1)
        assert [r for r in caplog.records if r.name == name] == []
        _fit(d, max_supergeo_size=1, verbose=True)
        two = [r.getMessage() for r in caplog.records if r.name == name]
        caplog.clear()
        _fit(d, max_supergeo_size=1, verbose=True, compute_power=False)
        _fit(d, max_supergeo_size=1, verbose=True, refit_design=False)
        one = [r.getMessage() for r in caplog.records if r.name == name]
    T, n_e = d["time"].nunique(), int(round(0.7 * d["time"].nunique()))
    assert two == [f"PANGEO design 1 of 2: made on the first {n_e} of {T} pre-periods, judged on the last {T - n_e}",
                   f"PANGEO design 2 of 2: made on all {T} pre-periods, max_supergeo_size=1; this one is returned"]
    assert one == [f"PANGEO design 1 of 1: made on all {T} pre-periods",
                   f"PANGEO design 1 of 1: made on the first {n_e} of {T} pre-periods, judged on the last {T - n_e}"]


def test_the_log_reaches_stderr_without_logging_set_up(capfd):
    """No handler configured: the module attaches its own, once."""
    import logging
    log = logging.getLogger("mlsynth.utils.pangeo_helpers.refit")
    saved, log.handlers, log.propagate = (log.handlers, log.propagate, log.level), [], False
    try:
        for _ in range(2):
            _fit(_panel(8, seed=1), max_supergeo_size=1, verbose=True, compute_power=False)
        assert len(log.handlers) == 1
        assert capfd.readouterr().err.count("PANGEO design 1 of 1") == 2
    finally:
        log.handlers, log.propagate = saved[0], saved[1]
        log.setLevel(saved[2])


def test_a_market_left_out_is_named_once_and_for_the_returned_design():
    d = _panel(9, seed=0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = _fit(d, loud=True, max_supergeo_size=1)
    told = [str(w.message) for w in seen if issubclass(w.category, PangeoExcludedUnitWarning)]
    assert len(told) == 1 and repr(res.excluded_units[0]) in told[0]
    assert res.excluded_units != res.validation.arm_designs["A"].excluded_units, "the two leave out the same market"


# --- groups of three -------------------------------------------------------------------------------------------------

def test_groups_of_three_are_designed_on_every_week_and_judged_on_the_held_out():
    d = _panel(9, post=6)
    kw = dict(max_supergeo_size=2, supergeos_per_group=3, post_col="post")
    new, old = _fit(d, **kw), _fit(d, refit_design=False, **kw)
    alone = _fit(d[d["post"] == 0], max_supergeo_size=2, supergeos_per_group=3, compute_power=False)
    assert _groups(new.validation.arm_designs) == _groups(old) != _groups(new) == _groups(alone)
    assert new.supergeos_per_group == 3
    assert new.effects.time_based["program"].se == old.effects.time_based["program"].se
    assert [p.mde_pct for p in new.power.program.points] == [p.mde_pct for p in old.power.program.points]


def test_groups_of_three_with_nothing_to_judge_are_designed_once(solves):
    _fit(_panel(9), max_supergeo_size=1, supergeos_per_group=3, compute_power=False)
    assert solves == [("run_triplets", 1.0, 1)]


# --- the trend -------------------------------------------------------------------------------------------------------

def test_the_att_is_the_published_augmented_did_unless_a_trend_is_asked_for():
    """Li and Van den Bulte (2022), eq. (2.4): the treated average on a constant and the control average, fitted
    before the experiment, no trend."""
    d = _panel(8, post=6)
    res = _fit(d, max_supergeo_size=2, post_col="post")
    wide = d.pivot(index="unit", columns="time", values="sales").sort_index()
    pairs = _pairs(res)
    w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float) / 8.0
    y, x = (sum(wi * wide.loc[side(p)].mean().to_numpy() for wi, p in zip(w, pairs))
            for side in (lambda p: p.treatment, lambda p: p.control))
    slope, level = np.polyfit(x[:T0], y[:T0], 1)
    att = float((y[T0:] - level - slope * x[T0:]).mean())
    assert res.effects.program.att == pytest.approx(att, rel=1e-6)
    assert res.effects.metadata["trend"] is False and res.metadata["att_trend"] is False
    asked = _fit(d, max_supergeo_size=2, post_col="post", att_trend=True)
    assert asked.effects.metadata["trend"] is True
    assert asked.effects.program.att != pytest.approx(att, rel=1e-3)


def test_the_noise_behind_the_mde_carries_no_trend_either():
    d = _panel(8)
    p = _pairs(_fit(d, max_supergeo_size=2).validation.arm_designs)[0]
    y, x = p.treatment_mean, p.control_mean
    slope, level = np.polyfit(x[:SEEN], y[:SEEN], 1)
    np.testing.assert_allclose(p.holdout_resid, y[SEEN:] - level - slope * x[SEEN:], rtol=1e-6, atol=1e-9)


def test_every_default_agrees():
    """The configuration's defaults and those of the functions behind it, so a caller of either gets one method."""
    import inspect
    from mlsynth.utils.pangeo_helpers import covariate_effects, effects
    assert PANGEOConfig.model_fields["att_trend"].default is False
    assert PANGEOConfig.model_fields["refit_design"].default is True
    default = lambda f, name: inspect.signature(f).parameters[name].default
    for f, name in ((pipeline.run_pangeo, "att_trend"), (pipeline._auto_select_q, "att_trend"),
                    (pipeline._build_pair, "att_trend"), (triplet_design.run_triplets, "att_trend"),
                    (effects.compute_pangeo_effects, "trend"), (effects.adid_counterfactual, "trend"),
                    (covariate_effects.adjust_for_covariates, "trend")):
        assert default(f, name) is False, f"{f.__name__}({name})"


def test_the_series_of_a_design_without_the_setting_carry_no_trend(monkeypatch):
    """The plot draws the result's series, so the default is asserted where the line is computed."""
    import matplotlib.pyplot as plt
    from mlsynth.utils.pangeo_helpers import adid_counterfactual, plotter
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    res = _fit(_panel(8), max_supergeo_size=2, compute_power=False)
    level = res.series.arms["A"]
    no_trend, with_trend = (adid_counterfactual(level.treated, level.control, T0, True, trend)
                            for trend in (False, True))
    np.testing.assert_allclose(level.counterfactual, no_trend, rtol=1e-12, atol=0)
    assert np.abs(no_trend - with_trend).max() > 1e-6
    drawn = plotter.plot_pangeo(res).axes[0].get_lines()[1].get_ydata()
    np.testing.assert_array_equal(drawn, level.counterfactual)
    plt.close("all")


# --- edge ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("T, frac_E", [(5, 0.9), (3, 0.7), (40, 0.99)])
def test_a_panel_too_short_to_hold_out_is_designed_once_on_every_week(solves, T, frac_E):
    res = _fit(_panel(8, T=T), max_supergeo_size=2, frac_E=frac_E)
    assert [f for _, f, _ in solves] == [frac_E]
    assert res.validation is None
    assert (res.metadata["n_estimation"], res.metadata["n_holdout"]) == (T, 0)


def test_two_markets_leave_one_design():
    d = _panel(2)
    res = _fit(d, max_supergeo_size=1)
    assert _groups(res) == _groups(res.validation.arm_designs) == {frozenset({frozenset({"A0"}), frozenset({"A1"})})}


# --- failure ---------------------------------------------------------------------------------------------------------

def test_a_switch_that_is_not_a_bool_is_refused():
    with pytest.raises(MlsynthConfigError, match="refit_design"):
        _fit(_panel(8), refit_design="sometimes")


def test_a_failure_of_the_second_solve_is_reported(monkeypatch):
    real = pipeline.run_pangeo

    def fails_on_every_week(inputs, **kw):
        if kw["frac_E"] == 1.0:
            raise MlsynthEstimationError("PANGEO: no design on every week.")
        return real(inputs, **kw)
    monkeypatch.setattr("mlsynth.estimators.pangeo.run_pangeo", fails_on_every_week)
    with pytest.raises(MlsynthEstimationError, match="no design on every week"):
        _fit(_panel(8), max_supergeo_size=2)


def test_a_count_for_an_arm_the_panel_does_not_hold_is_refused():
    inputs = pipeline_inputs(_panel(8))
    with pytest.raises(MlsynthConfigError, match="exclude_pairs names"):
        pipeline.run_pangeo(inputs, max_supergeo_size=1, exclude_pairs={"B": 1}, compute_power=False)


def pipeline_inputs(d):
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs
    return prepare_pangeo_inputs(d[d["post"] == 0], "sales", "arm", "unit", "time")


# --- properties ------------------------------------------------------------------------------------------------------

_quick = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@_quick
@given(seed=st.integers(0, 10_000), n=st.integers(2, 10), q=st.integers(1, 3), T=st.integers(3, 40),
       frac=st.floats(0.05, 0.95), three=st.booleans())
def test_property_no_judged_design_is_cheaper_on_every_week(seed, n, q, T, frac, three):
    """The judged design is one of those the second solve chooses from, so on every week it costs no less. Both split
    all the markets, one left out of an odd arm of pairs."""
    if three:
        n, q = max(n, 3), 2                               # supergeos of one market need a number three divides
    d = _panel(n, seed=seed, T=T)
    kw = dict(supergeos_per_group=3) if three else {}
    res = _fit(d, max_supergeo_size=q, frac_E=frac, **kw)
    wide = _wide(d)
    if res.validation is None:
        assert res.metadata["n_holdout"] == 0
        return
    ours, judged = (_cost(_groups(x), wide) for x in (res, res.validation.arm_designs))
    assert ours <= judged * (1 + 1e-9) + 1e-9
    for designs in (res.arm_designs, res.validation.arm_designs):
        used = sorted(u for p in _pairs(designs) for u in [*p.treatment, *p.control])
        assert len(used) == len(set(used)) == n - len(designs["A"].excluded_units)


@_quick
@given(seed=st.integers(0, 10_000), n=st.integers(4, 10), q=st.integers(1, 2), arms=st.integers(1, 2),
       lone=st.integers(0, 1), frac=st.floats(0.2, 0.9), objective=st.sampled_from(["ss_res", "r2", "weighted"]))
def test_property_what_is_judged_never_moves_the_groups_or_the_coins(seed, n, q, arms, lone, frac, objective):
    """A design run and an analysis run ask for different things from the held-out weeks. The design is one."""
    d = _panel(n, seed=seed, post=3, arms=("A", "B")[:arms], T=24)
    number = d["unit"].str[1:].astype(int)
    d["region"] = np.where(number < lone, "s", np.where(number <= n // 2, "n", "w"))
    kw = dict(max_supergeo_size=q, frac_E=frac, objective=objective, strata="region", small_strata="merge")
    pre = d[d["post"] == 0]
    runs = [_fit(pre, compute_power=False, **kw), _fit(pre, **kw), _fit(pre, compute_q_sweep=True, **kw),
            _fit(d, compute_power=False, post_col="post", **kw), _fit(d, post_col="post", **kw)]
    assert all(r.assignment == runs[0].assignment and _groups(r) == _groups(runs[0]) for r in runs)


@_quick
@given(seed=st.integers(0, 10_000), n=st.integers(2, 9), q=st.integers(1, 2), a=st.floats(0.1, 0.9),
       b=st.floats(0.1, 0.9))
def test_property_at_a_size_given_the_returned_groups_do_not_depend_on_the_split(seed, n, q, a, b):
    d = _panel(n, seed=seed, T=20)
    x, y = (_fit(d, max_supergeo_size=q, frac_E=f, compute_power=False) for f in (a, b))
    assert _groups(x) == _groups(y) and x.assignment == y.assignment


@_quick
@given(seed=st.integers(0, 10_000), n=st.integers(3, 10), T=st.integers(6, 40), frac=st.floats(0.2, 0.9),
       three=st.booleans(), refit=st.booleans(), power=st.booleans())
def test_property_every_design_describes_its_own_weeks(seed, n, T, frac, three, refit, power):
    """Whichever way the fit was run, the windows given with a design are that design's: its cost is the cost over its
    ``n_estimation`` weeks, and its pairs carry one held-out residual for each of its ``n_holdout`` weeks, taken on
    weeks it did not read."""
    d = _panel(n, seed=seed, T=T)
    kw = dict(supergeos_per_group=3) if three else {}
    res = _fit(d, max_supergeo_size=2, frac_E=frac, refit_design=refit, compute_power=power, **kw)
    described = [(res.arm_designs, res.metadata["n_estimation"], res.metadata["n_holdout"])]
    if res.validation is not None:
        described.append((res.validation.arm_designs, res.validation.n_estimation, res.validation.n_holdout))
    wide = _wide(d)
    short = min(int(round(frac * T)), T - int(round(frac * T))) < 2     # no split is possible: pipeline._windows
    for designs, n_E, n_B in described:
        assert n_E + n_B == T
        cost = _cost(_groups(designs), wide.iloc[:, :n_E])
        assert designs["A"].total_gap_variance == pytest.approx(cost, rel=1e-8, abs=1e-9)
        for p in [] if short else _pairs(designs):
            assert p.holdout_resid.size == p.ratio_resid.size == n_B
            if n_B:
                gap = p.treatment_mean - p.control_mean
                np.testing.assert_allclose(p.ratio_resid, gap[n_E:] - gap[:n_E].mean(), atol=1e-8)
    if res.power is not None and not short:
        assert ([p.se for p in compute_pangeo_power(res.held_out_designs).program.points]
                == [p.se for p in res.power.program.points])
