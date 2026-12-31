"""The series PANGEO draws are on the result, and they are the estimator's own.

A design-only fit (no ``post_col``) drew each arm's treated aggregate against its augmented-DiD counterfactual and
kept neither: the two lines were computed inside the plot and returned to nobody. The plot also weighted the pairs by
their market counts whatever ``weight_col`` said, so under unit weights its line was not the aggregate the effects
are read on. The ladder below is the root-cause analysis that found both (``agents/agents_tests.md``):

* rung 0, smoke: a design-only fit returns its series;
* rung 1, the result: the plot draws what the result holds and computes nothing;
* rung 2, units: the aggregates are the pairs' paths under the pairs' shares, the shares are the markets' total
  weights, and the counterfactual is the augmented-DiD fit;
* rung 3, the invariant: over drawn options the design-only series are the series of the fit with post rows, cut to
  the pre-period;
* rung 4, edges and failures.
"""

from __future__ import annotations

import dataclasses
import itertools
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthDataError
from mlsynth.utils.pangeo_helpers import (
    LevelSeries,
    PangeoSeries,
    adid_counterfactual,
    design_series,
    make_seasonal_sales_panel,
    prepare_pangeo_inputs,
)
from mlsynth.utils.pangeo_helpers.plotter import plot_pangeo

T_PRE, T_POST = 40, 6
BASE = {"outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "display_graphs": False,
        "compute_power": False}


@pytest.fixture(autouse=True)
def _no_window(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    yield
    plt.close("all")


def _panel(units: int = 6, arms=("A", "B"), seed: int = 0, largest: float = 1.0, T: int = T_PRE,
           n_post: int = T_POST) -> pd.DataFrame:
    """A seasonal panel with a unit weight ``pop``; the first market's weight is ``largest`` times its draw."""
    df = make_seasonal_sales_panel(units_per_arm=units, arms=arms, T=T, n_post=n_post, seed=seed)
    names = sorted(df["unit"].unique())
    w = dict(zip(names, np.random.default_rng(seed + 1).uniform(1.0, 2.0, len(names))))
    w[names[0]] *= largest
    return df.assign(pop=df["unit"].map(w))


def _pre(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["post_col"] == 0].drop(columns="post_col")


def _design_only(df: pd.DataFrame, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO({"df": _pre(df), **BASE, "max_supergeo_size": 2, **options}).fit()


def _with_post(df: pd.DataFrame, launched, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO({"df": df, "post_col": "post_col", "launched_design": launched, **BASE,
                       "max_supergeo_size": 2, **options}).fit()


def _paths(design, side: str) -> np.ndarray:
    return np.vstack([np.asarray(getattr(p, side), dtype=float) for p in design.pairs])


def _drawn(fig):
    """Each arm's drawn lines, in the order the arms were drawn: (treated, counterfactual)."""
    return [tuple(np.asarray(line.get_ydata(), dtype=float) for line in ax.get_lines()[:2]) for ax in fig.axes]


# ----------------------------------------------------------------------
# Rung 0: smoke
# ----------------------------------------------------------------------

def test_a_design_only_fit_returns_its_series():
    res = _design_only(_panel())
    assert res.effects is None and res.report is None
    series = res.series
    assert isinstance(series, PangeoSeries)
    assert list(series.arms) == list(res.arm_designs)
    assert series.n_pre == T_PRE and series.n_post == 0
    assert np.array_equal(series.time_labels, res.time_labels)
    for level in (series.program, *series.arms.values()):
        assert isinstance(level, LevelSeries)
        for path in (level.treated, level.control, level.counterfactual, level.gap):
            assert path.shape == (T_PRE,) and np.isfinite(path).all()
    assert series.program.level == "program"
    assert [s.level for s in series.arms.values()] == [str(a) for a in res.arm_designs]


# ----------------------------------------------------------------------
# Rung 1: the plot draws what the result holds
# ----------------------------------------------------------------------

@pytest.mark.parametrize("post", [False, True])
def test_the_plot_draws_the_series_on_the_result(post):
    df = _panel()
    res = _design_only(df)
    if post:
        res = _with_post(df, res)
    fig = plot_pangeo(res)
    assert isinstance(fig, matplotlib.figure.Figure)
    lines = _drawn(fig)
    assert len(lines) == len(res.series.arms)
    for (treated, counterfactual), level in zip(lines, res.series.arms.values()):
        assert np.array_equal(treated, level.treated)
        assert np.array_equal(counterfactual, level.counterfactual)


def test_the_plot_computes_nothing_of_its_own():
    """Hand the plot series no fit produced: it draws those, so no line on it is its own arithmetic."""
    res = _design_only(_panel())
    planted = dataclasses.replace(res.series, arms={
        arm: dataclasses.replace(s, treated=s.treated + 100.0, counterfactual=s.counterfactual - 100.0)
        for arm, s in res.series.arms.items()})
    lines = _drawn(plot_pangeo(res.model_copy(update={"series": planted})))
    for (treated, counterfactual), level in zip(lines, planted.arms.values()):
        assert np.array_equal(treated, level.treated)
        assert np.array_equal(counterfactual, level.counterfactual)


def test_the_plot_marks_where_the_post_period_starts():
    df = _panel()
    design = _design_only(df)
    for res, marked in ((design, False), (_with_post(df, design), True)):
        ax = plot_pangeo(res).axes[0]
        marks = [line for line in ax.get_lines()[2:] if len(set(np.asarray(line.get_xdata(), dtype=float))) == 1]
        assert bool(marks) is marked
        if marked:
            assert float(marks[0].get_xdata()[0]) == res.series.n_pre - 0.5


def test_the_plot_opens_a_window_only_when_asked(monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    res = _design_only(_panel())
    for kwargs, windows in (({}, 1), ({"show": False}, 0), ({"save": str(tmp_path / "design.png")}, 0)):
        shown.clear()
        assert isinstance(plot_pangeo(res, **kwargs), matplotlib.figure.Figure)
        assert len(shown) == windows, kwargs
    assert (tmp_path / "design.png").exists()


def test_the_plot_prints_nothing_and_logs_where_it_saved(tmp_path, capsys, caplog):
    path = tmp_path / "design.png"
    with caplog.at_level("INFO", logger="mlsynth.utils.pangeo_helpers.plotter"):
        plot_pangeo(_design_only(_panel()), save=str(path))
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert [r.getMessage() for r in caplog.records] == [f"Plot saved to: {path}"]


# ----------------------------------------------------------------------
# Rung 2: units
# ----------------------------------------------------------------------

@pytest.mark.parametrize("options", [{}, {"weight_col": "pop"}])
def test_the_aggregates_are_the_pairs_paths_under_the_pairs_shares(options):
    res = _design_only(_panel(largest=8.0), **options)
    for arm, design in res.arm_designs.items():
        level = res.series.arms[arm]
        assert level.pair_weights.shape == (len(design.pairs),)
        assert np.isclose(level.pair_weights.sum(), 1.0, rtol=0, atol=1e-12) and (level.pair_weights > 0).all()
        assert np.allclose(level.treated, level.pair_weights @ _paths(design, "treatment_mean"), rtol=1e-12, atol=0)
        assert np.allclose(level.control, level.pair_weights @ _paths(design, "control_mean"), rtol=1e-12, atol=0)


def _share(raw) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    return raw / raw.sum()


def test_a_pairs_share_is_its_markets_total_weight():
    df = _panel(largest=8.0)
    res = _design_only(df, weight_col="pop")
    pop = df.groupby("unit")["pop"].first()
    for arm, design in res.arm_designs.items():
        by_weight = _share([pop.loc[list(p.treatment) + list(p.control)].sum() for p in design.pairs])
        by_count = _share([len(p.treatment) + len(p.control) for p in design.pairs])
        assert np.allclose(res.series.arms[arm].pair_weights, by_weight, rtol=1e-12, atol=0)
    # The check can fail: on this panel a count-weighted aggregate is another line.
    first = next(iter(res.arm_designs))
    design, level = res.arm_designs[first], res.series.arms[first]
    counted = _share([len(p.treatment) + len(p.control) for p in design.pairs]) @ _paths(design, "treatment_mean")
    assert np.abs(counted - level.treated).max() > 1e-3


def test_without_unit_weights_a_pairs_share_is_its_market_count():
    res = _design_only(_panel(largest=8.0))
    for arm, design in res.arm_designs.items():
        by_count = _share([len(p.treatment) + len(p.control) for p in design.pairs])
        assert np.allclose(res.series.arms[arm].pair_weights, by_count, rtol=1e-12, atol=0)


@pytest.mark.parametrize("options", [{}, {"weight_col": "pop"}])
def test_a_group_of_three_is_read_against_its_two_untreated_supergeos(options):
    df = _panel(largest=8.0)
    res = _design_only(df, supergeos_per_group=3, max_supergeo_size=1, **options)
    wide = _pre(df).pivot(index="unit", columns="time", values="sales")
    pop = df.groupby("unit")["pop"].first()
    weighted = "weight_col" in options

    def path(units):
        return np.average(wide.loc[list(units)].to_numpy(), axis=0, weights=pop.loc[list(units)] if weighted else None)

    for arm, design in res.arm_designs.items():
        groups = design.pairs
        assert all(g.controls is not None and len(g.controls) == 2 for g in groups)
        members = [list(g.treatment) + [u for side in g.controls for u in side] for g in groups]
        share = _share([pop.loc[m].sum() if weighted else len(m) for m in members])
        level = res.series.arms[arm]
        assert np.allclose(level.pair_weights, share, rtol=1e-12, atol=0)
        treated = share @ np.vstack([path(g.treatment) for g in groups])
        control = share @ np.vstack([np.mean([path(side) for side in g.controls], axis=0) for g in groups])
        assert np.allclose(level.treated, treated, rtol=1e-10, atol=0)
        assert np.allclose(level.control, control, rtol=1e-10, atol=0)


def test_the_counterfactual_is_the_augmented_did_fit_the_options_name():
    df = _panel()
    fits = {}
    for augment, trend in itertools.product([True, False], repeat=2):
        res = _design_only(df, att_augment=augment, att_trend=trend)
        for level in (res.series.program, *res.series.arms.values()):
            expect = adid_counterfactual(level.treated, level.control, T_PRE, augment, trend)
            assert np.allclose(level.counterfactual, expect, rtol=1e-12, atol=0)
        fits[augment, trend] = res.series.program.counterfactual
    # The four fits are four lines, so a flag that is not passed on shows.
    for a, b in itertools.combinations(fits, 2):
        assert np.abs(fits[a] - fits[b]).max() > 1e-6


def test_the_program_level_pools_every_arms_pairs():
    df = _panel(largest=8.0)
    res = _design_only(df, weight_col="pop")
    pop = df.groupby("unit")["pop"].first()
    pairs = [p for d in res.arm_designs.values() for p in d.pairs]
    share = _share([pop.loc[list(p.treatment) + list(p.control)].sum() for p in pairs])
    program = res.series.program
    assert np.allclose(program.pair_weights, share, rtol=1e-12, atol=0)
    assert np.allclose(program.treated, share @ np.vstack([p.treatment_mean for p in pairs]), rtol=1e-12, atol=0)
    assert np.allclose(program.control, share @ np.vstack([p.control_mean for p in pairs]), rtol=1e-12, atol=0)


def test_the_gap_is_the_treated_aggregate_less_its_counterfactual():
    level = _design_only(_panel()).series.program
    assert np.array_equal(level.gap, level.treated - level.counterfactual)
    assert np.abs(level.gap).max() > 0


# ----------------------------------------------------------------------
# Rung 3: the invariant, over the options
# ----------------------------------------------------------------------

def _same_over_the_pre_period(design_level, realized_level, n_pre):
    assert np.allclose(design_level.pair_weights, realized_level.pair_weights, rtol=1e-12, atol=0)
    for name in ("treated", "control", "counterfactual"):
        a, b = getattr(design_level, name), getattr(realized_level, name)[:n_pre]
        assert np.allclose(a, b, rtol=1e-10, atol=1e-10), name


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.data())
def test_the_design_only_series_are_the_realized_series_over_the_pre_period(data):
    """One line in both fits. The fit with post rows reads the same pairs with the same shares and regresses on the same
    rows, so its series over the pre-period are the known answer for the design-only fit's."""
    seed = data.draw(st.integers(0, 40), label="seed")
    of_three = data.draw(st.booleans(), label="groups of three")
    options = {"att_augment": data.draw(st.booleans(), label="augment"),
               "att_trend": data.draw(st.booleans(), label="trend")}
    if of_three:
        options.update(supergeos_per_group=3, max_supergeo_size=1)
    else:
        options["max_supergeo_size"] = data.draw(st.sampled_from([1, 2]), label="Q")
    largest = 1.0
    if data.draw(st.booleans(), label="unit weights"):
        options["weight_col"] = "pop"
        largest = data.draw(st.sampled_from([1.0, 3.0, 8.0]), label="largest market")
    df = _panel(units=6, seed=seed, largest=largest)
    design = _design_only(df, **options)
    realized = _with_post(df, design, **options)

    assert design.series.n_pre == realized.series.n_pre == T_PRE
    assert realized.series.n_post == T_POST
    _same_over_the_pre_period(design.series.program, realized.series.program, T_PRE)
    for arm in design.arm_designs:
        _same_over_the_pre_period(design.series.arms[arm], realized.series.arms[arm], T_PRE)


# ----------------------------------------------------------------------
# The fit with post rows carries the same container
# ----------------------------------------------------------------------

def test_with_post_rows_the_series_are_the_effects_own():
    df = _panel(largest=8.0)
    res = _with_post(df, _design_only(df, weight_col="pop"), weight_col="pop")
    series, effects = res.series, res.effects
    assert series.n_pre == T_PRE and series.n_post == T_POST
    assert np.array_equal(series.time_labels, np.sort(df["time"].unique()))
    for level, estimate in ((series.program, effects.program),
                            *((series.arms[a], effects.arms[a]) for a in res.arm_designs)):
        assert level.level == estimate.level
        assert np.array_equal(level.treated, estimate.observed)
        assert np.array_equal(level.counterfactual, estimate.counterfactual)
        assert level.control.shape == level.treated.shape == (T_PRE + T_POST,)
        assert np.isclose(float(level.gap[T_PRE:].mean()), estimate.att, rtol=0, atol=1e-9)


def test_with_post_rows_the_control_aggregate_covers_the_post_period():
    df = _panel(largest=8.0)
    res = _with_post(df, _design_only(df, weight_col="pop"), weight_col="pop")
    wide = df.pivot(index="unit", columns="time", values="sales")
    pop = df.groupby("unit")["pop"].first()
    for arm, design in res.arm_designs.items():
        halves = np.vstack([np.average(wide.loc[list(p.control)].to_numpy(), axis=0, weights=pop.loc[list(p.control)])
                            for p in design.pairs])
        expect = res.series.arms[arm].pair_weights @ halves
        assert np.allclose(res.series.arms[arm].control, expect, rtol=1e-10, atol=0)


# ----------------------------------------------------------------------
# The series as a table
# ----------------------------------------------------------------------

@pytest.mark.parametrize("post", [False, True])
def test_the_table_holds_every_level_and_period(post):
    df = _panel()
    res = _design_only(df)
    if post:
        res = _with_post(df, res)
    series = res.series
    table = series.to_frame()
    periods = T_PRE + (T_POST if post else 0)
    assert list(table.columns) == ["level", "time", "period", "post", "treated", "control", "counterfactual", "gap"]
    assert len(table) == (1 + len(series.arms)) * periods
    assert list(dict.fromkeys(table["level"])) == ["program", *(s.level for s in series.arms.values())]
    for level in (series.program, *series.arms.values()):
        rows = table[table["level"] == level.level]
        assert np.array_equal(rows["time"].to_numpy(), series.time_labels)
        assert np.array_equal(rows["period"].to_numpy(), np.arange(periods))
        assert np.array_equal(rows["post"].to_numpy(), (np.arange(periods) >= series.n_pre).astype(int))
        for name in ("treated", "control", "counterfactual", "gap"):
            assert np.array_equal(rows[name].to_numpy(), getattr(level, name))


# ----------------------------------------------------------------------
# Rung 4: edges and failures
# ----------------------------------------------------------------------

def test_one_arm_of_one_pair():
    res = _design_only(_panel(units=2, arms=("A",)), max_supergeo_size=1)
    level = res.series.arms["A"]
    assert np.array_equal(level.pair_weights, [1.0])
    pair = res.arm_designs["A"].pairs[0]
    assert np.allclose(level.treated, pair.treatment_mean, rtol=1e-12, atol=0)
    assert np.allclose(level.control, pair.control_mean, rtol=1e-12, atol=0)
    # With one arm the program is that arm.
    for name in ("treated", "control", "counterfactual", "pair_weights"):
        assert np.array_equal(getattr(res.series.program, name), getattr(level, name))


def test_a_short_record():
    res = _design_only(_panel(T=6, n_post=2))
    assert res.series.n_pre == 6
    for level in (res.series.program, *res.series.arms.values()):
        assert level.treated.shape == level.counterfactual.shape == (6,)
        assert np.isfinite(level.counterfactual).all()


def test_the_series_cannot_be_reassigned():
    series = _design_only(_panel()).series
    with pytest.raises(dataclasses.FrozenInstanceError):
        series.n_pre = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        series.program.treated = np.zeros(T_PRE)


def test_an_arm_with_no_pair_is_refused():
    df = _pre(_panel())
    res = _design_only(_panel())
    inputs = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    emptied = {arm: dataclasses.replace(d, pairs=[]) if arm == "B" else d for arm, d in res.arm_designs.items()}
    with pytest.raises(MlsynthDataError, match="arm 'B' has no pair"):
        design_series(res.model_copy(update={"arm_designs": emptied}), inputs, augment=True, trend=False)


def test_the_plot_refuses_a_result_without_series():
    res = _design_only(_panel()).model_copy(update={"series": None})
    with pytest.raises(MlsynthDataError, match="series"):
        plot_pangeo(res)
    assert not plt.get_fignums()


def test_a_result_with_no_arm_draws_nothing():
    res = _design_only(_panel())
    assert plot_pangeo(res.model_copy(update={"arm_designs": {}, "series": None})) is None
