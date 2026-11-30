"""PANGEO with imposed strata: supergeo pairs never cross a stratum the user names.

``strata`` names one column, or several ordered from broad to fine (regions, states within them). The finest level
cuts each arm into cells, and every cell is designed as the arm would be: the cost is a sum over groups and a cover of
the arm is a cover of each cell, so the arm's problem separates and the cells' optima add up to the optimum of the
constrained design (benchmarks/studies/supergeo/PANGEO_ROADMAP.md, phase 4b). The tests pin that separation against
designing each cell as an arm of its own, the labels on the result, and every refusal: a missing or varying or
missing-valued label, a finer label under two broader ones, a cell too small to pair, and a ``min_pairs`` that could
bind across cells.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import pipeline as ppipe
from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs, run_pangeo
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport, PangeoExcludedUnitWarning, PangeoResults


def _panel(n, T=24, seed=0, arms=("A",)):
    return make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)


def _label(df, col, by_unit):
    """``df`` with column ``col`` holding ``by_unit[unit]`` on every row of the unit."""
    out = df.copy()
    out[col] = out["unit"].map(by_unit)
    return out


def _halves(n, names=("north", "south")):
    """The first half of an arm's units in one stratum, the rest in the other."""
    return {f"A{i}": names[0] if i < n // 2 else names[1] for i in range(n)}


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return PANGEO(cfg).fit()


def _groups(res):
    """The design as a set of pairs, each a set of its two halves (whichever is treated)."""
    return {frozenset((frozenset(p.treatment), frozenset(p.control)))
            for d in res.arm_designs.values() for p in d.pairs}


def _cost(res):
    return sum(d.total_gap_variance for d in res.arm_designs.values())


# --------------------------------------------------------------------------- smoke

def test_a_stratified_design_keeps_every_pair_inside_one_stratum():
    regions = _halves(12)
    res = _fit(_label(_panel(12), "region", regions), strata="region")
    assert isinstance(res, PangeoResults)
    pairs = res.arm_designs["A"].pairs
    assert pairs and np.isfinite(_cost(res))
    for p in pairs:
        assert {regions[u] for u in p.treatment + p.control} == {p.stratum}, "a pair crosses a stratum"
    assert set(res.assignment) == set(regions), "every market of an even stratum is assigned"


# --------------------------------------------------------------------------- the separation

@pytest.mark.parametrize("q", [1, 2])
def test_each_stratum_is_designed_as_an_arm_of_its_own(q):
    regions = _halves(12)
    df = _label(_panel(12, seed=3), "region", regions)
    stratified = _fit(df, strata="region", max_supergeo_size=q)
    as_arms = _fit(df.assign(arm=df["region"]), max_supergeo_size=q)
    assert _groups(stratified) == _groups(as_arms), "the strata's designs are not the cells' own designs"
    assert _cost(stratified) == pytest.approx(_cost(as_arms), rel=1e-12)


def test_one_stratum_is_the_unstratified_design():
    df = _label(_panel(10, seed=1), "region", {f"A{i}": "all" for i in range(10)})
    one, none = _fit(df, strata="region"), _fit(df)
    assert _groups(one) == _groups(none)
    assert _cost(one) == pytest.approx(_cost(none), rel=1e-12)
    assert {p.stratum for p in one.arm_designs["A"].pairs} == {"all"}
    assert {p.stratum for p in none.arm_designs["A"].pairs} == {None}


def test_strata_none_is_no_strata():
    df = _label(_panel(8), "region", _halves(8))
    assert _groups(_fit(df, strata=None)) == _groups(_fit(df))


def test_the_closed_form_pairs_are_sorted_inside_each_stratum():
    regions = _halves(12)
    df = _label(_panel(12, seed=8), "region", regions)
    kw = {"objective": "supergeo_total", "max_supergeo_size": 1}
    stratified, as_arms = _fit(df, strata="region", **kw), _fit(df.assign(arm=df["region"]), **kw)
    assert _groups(stratified) == _groups(as_arms)
    assert stratified.metadata["solver"] == "sorted pairing (closed form)"
    assert all({regions[u] for u in p.treatment + p.control} == {p.stratum} for p in stratified.arm_designs["A"].pairs)


def test_stratifying_costs_at_least_the_unstratified_optimum():
    df = _label(_panel(12, seed=5), "region", _halves(12))
    assert _cost(_fit(df, strata="region")) >= _cost(_fit(df)) * (1 - 1e-12), "a constraint lowered the optimum"


def test_the_design_follows_the_labels_not_the_row_order_or_the_label_names():
    regions = {f"A{i}": "north" if i % 3 else "south" for i in range(12)}        # strata interleaved in unit order
    df = _label(_panel(12, seed=2), "region", regions)
    base = _fit(df, strata="region")
    for p in base.arm_designs["A"].pairs:
        assert {regions[u] for u in p.treatment + p.control} == {p.stratum}
    shuffled = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert _groups(_fit(shuffled, strata="region")) == _groups(base), "the design depends on the row order"
    renamed = df.assign(region=df["region"].map({"north": "zz", "south": "aa"}))
    assert _groups(_fit(renamed, strata="region")) == _groups(base), "the design depends on the labels' names"


def test_no_pair_crosses_an_arm_or_a_stratum_with_several_arms():
    df = _panel(8, arms=("A", "B"), seed=4)
    regions = {u: ("east" if int(u[1:]) < 4 else "west") for u in df["unit"].unique()}
    res = _fit(_label(df, "region", regions), strata="region")
    for arm, design in res.arm_designs.items():
        assert design.stratum_sizes == {"east": 4, "west": 4}
        for p in design.pairs:
            units = p.treatment + p.control
            assert {u[0] for u in units} == {arm} and {regions[u] for u in units} == {p.stratum}


# --------------------------------------------------------------------------- nested columns

def _nested(n=12):
    state = {f"A{i}": ("TX", "OK", "NY")[i * 3 // n] for i in range(n)}
    region = {u: "south" if s in ("TX", "OK") else "north" for u, s in state.items()}
    return state, region


def test_nested_columns_cut_the_arm_at_the_finest_level():
    state, region = _nested()
    df = _label(_label(_panel(12, seed=6), "state", state), "region", region)
    nested, finest = _fit(df, strata=["region", "state"]), _fit(df, strata="state")
    assert _groups(nested) == _groups(finest)
    assert {p.stratum for p in nested.arm_designs["A"].pairs} == {("south", "TX"), ("south", "OK"), ("north", "NY")}
    assert nested.arm_designs["A"].stratum_sizes == {("south", "TX"): 4, ("south", "OK"): 4, ("north", "NY"): 4}
    assert nested.metadata["strata"] == ["region", "state"] and finest.metadata["strata"] == ["state"]


def test_a_one_column_list_is_the_column():
    df = _label(_panel(8), "region", _halves(8))
    a, b = _fit(df, strata=["region"]), _fit(df, strata="region")
    assert _groups(a) == _groups(b)
    assert {p.stratum for p in a.arm_designs["A"].pairs} == {"north", "south"}


# --------------------------------------------------------------------------- what the result reports

def test_the_result_reports_every_stratum():
    df = _label(_panel(12), "region", _halves(12))
    res = _fit(df, strata="region")
    design = res.arm_designs["A"]
    assert design.stratum_sizes == {"north": 6, "south": 6} and sum(design.stratum_sizes.values()) == design.n_units
    assert set(res.stratum_reports["A"]) == {"north", "south"}
    assert all(isinstance(r, MipSolveReport) for r in res.stratum_reports["A"].values())
    assert "A" not in res.mip_reports, "a stratified arm has one report per stratum, not one for the arm"
    diag = res.metadata["solver_diagnostics"]["A"]
    assert set(diag["strata"]) == {"north", "south"}
    by_stratum = {s: sum(p.gap_variance for p in design.pairs if p.stratum == s) for s in ("north", "south")}
    for s, r in res.stratum_reports["A"].items():
        assert r.objective_value == pytest.approx(by_stratum[s], rel=1e-9), "a stratum's report is another's"
    plain = _fit(df)
    assert plain.stratum_reports == {} and plain.arm_designs["A"].stratum_sizes == {} and plain.metadata["strata"] is None
    assert "A" in plain.mip_reports


def test_automatic_q_is_bounded_by_the_smallest_stratum():
    df = _label(_panel(12), "region", {f"A{i}": ("a", "b", "c")[i // 4] for i in range(12)})
    whole = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    cut = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time", strata=["region"])
    assert ppipe._q_upper(whole) == 6 and ppipe._q_upper(cut) == 2, "Q's range ignores the strata"


# --------------------------------------------------------------------------- edge cases

def test_a_stratum_of_two_markets_is_one_pair():
    regions = {f"A{i}": "tiny" if i < 2 else "rest" for i in range(8)}
    res = _fit(_label(_panel(8), "region", regions), strata="region")
    tiny = [p for p in res.arm_designs["A"].pairs if p.stratum == "tiny"]
    assert len(tiny) == 1 and set(tiny[0].treatment + tiny[0].control) == {"A0", "A1"}


def test_odd_strata_each_leave_one_market_out_of_the_pairs():
    regions = _halves(10)                                                         # two strata of five
    df = _label(_panel(10, seed=7), "region", regions)
    with pytest.warns(PangeoExcludedUnitWarning):
        res = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                      "max_supergeo_size": 1, "strata": "region", "compute_power": False,
                      "display_graphs": False}).fit()
    out = res.arm_designs["A"].excluded_units
    assert len(out) == 2 and {regions[u] for u in out} == {"north", "south"}, "one market out per odd stratum"
    assert set(res.assignment) == set(regions) - set(out)
    assert res.excluded_units == out


def test_a_stratum_past_the_column_limit_is_split_alone_and_is_named(monkeypatch):
    from mlsynth.utils.pangeo_helpers import columns
    from mlsynth.utils.pangeo_helpers.structures import PangeoHeuristicFallbackWarning
    regions = {f"A{i}": "big" if i < 8 else "small" for i in range(12)}
    df = _label(_panel(12), "region", regions)
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(8, 2) - 1)   # 8 markets are too many, 4 are not
    with warnings.catch_warnings():
        warnings.simplefilter("error", PangeoHeuristicFallbackWarning)
        res = _fit(df, strata="region", certify_past_column_limit=False)
    assert res.metadata["heuristic_strata"] == [("A", "big")] and res.metadata["heuristic_arms"] == ["A"]
    assert set(res.automatic_strata) == {("A", "big")}
    assert set(res.stratum_reports["A"]) == {"small"}, "only the stratum the exact path designed has a report"
    for p in res.arm_designs["A"].pairs:
        assert {regions[u] for u in p.treatment + p.control} == {p.stratum}
    assert set(res.assignment) == set(regions)
    exact = _fit(df.assign(arm=df["region"]))                                      # the small stratum, as an arm
    small = {frozenset((frozenset(p.treatment), frozenset(p.control)))
             for p in res.arm_designs["A"].pairs if p.stratum == "small"}
    assert small == {frozenset((frozenset(p.treatment), frozenset(p.control))) for p in exact.arm_designs["small"].pairs}


def test_an_unstratified_split_names_the_arm(monkeypatch):
    from mlsynth.utils.pangeo_helpers import columns
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(8, 2) - 1)
    res = _fit(_panel(8), certify_past_column_limit=False)
    assert set(res.automatic_strata) == {"A"}
    assert res.metadata["heuristic_arms"] == ["A"] and res.metadata["heuristic_strata"] == []
    assert res.stratum_reports == {} and res.mip_reports == {}


def test_inputs_hold_the_cells_of_every_arm():
    df = _panel(6, arms=("A", "B"))
    regions = {u: ("x" if int(u[1:]) % 2 else "y") for u in df["unit"].unique()}
    inp = prepare_pangeo_inputs(df=_label(df, "region", regions), outcome="sales", arm="arm", unitid="unit",
                                time="time", strata=["region"])
    assert inp.strata_names == ["region"]
    for arm, idx in inp.arm_units.items():
        cells = inp.cells[arm]
        assert sorted(np.concatenate(list(cells.values())).tolist()) == sorted(idx.tolist()), "cells do not partition"
        for label, rows in cells.items():
            assert {regions[inp.unit_names[i]] for i in rows} == {label}
    plain = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    assert plain.strata_names == [] and plain.cells == {} and plain.stratum_of == {}


# --------------------------------------------------------------------------- refusals

def test_a_missing_strata_column_is_refused():
    with pytest.raises(MlsynthDataError, match="region"):
        _fit(_panel(8), strata="region")


def test_a_missing_label_is_refused():
    regions = _halves(8)
    regions["A3"] = np.nan
    with pytest.raises(MlsynthDataError, match="region"):
        _fit(_label(_panel(8), "region", regions), strata="region")


def test_a_label_that_changes_within_a_market_is_refused():
    df = _label(_panel(8), "region", _halves(8))
    df.loc[(df["unit"] == "A0") & (df["time"] >= 10), "region"] = "south"
    with pytest.raises(MlsynthDataError, match="varies within a unit"):
        _fit(df, strata="region")


def test_a_finer_label_under_two_broader_ones_is_refused():
    state, region = _nested()
    region["A0"] = "north"                                                        # TX now sits in both regions
    df = _label(_label(_panel(12), "state", state), "region", region)
    with pytest.raises(MlsynthDataError, match="more than one"):
        _fit(df, strata=["region", "state"])


def test_a_stratum_of_one_market_is_refused_and_named():
    regions = {f"A{i}": "lonely" if i == 0 else "rest" for i in range(9)}
    with pytest.raises(MlsynthConfigError, match="lonely"):
        _fit(_label(_panel(9), "region", regions), strata="region")


def test_min_pairs_that_could_bind_across_strata_is_refused():
    df = _label(_panel(12), "region", _halves(12))        # two strata of six at Q = 2: each holds ceil(6 / 4) = 2 pairs
    assert len(_fit(df, strata="region", min_pairs=4).arm_designs["A"].pairs) >= 4
    with pytest.raises(MlsynthConfigError, match="min_pairs"):
        _fit(df, strata="region", min_pairs=5)
    pairs_only = _fit(df, strata="region", min_pairs=6, max_supergeo_size=1)       # pairs: three in each stratum
    assert len(pairs_only.arm_designs["A"].pairs) == 6
    with pytest.raises(MlsynthConfigError, match="min_pairs"):
        _fit(df, strata="region", min_pairs=7, max_supergeo_size=1)


def test_min_pairs_counts_the_pairs_an_odd_stratum_holds():
    df = _label(_panel(10, seed=7), "region", _halves(10))                        # two strata of five: two pairs each
    assert len(_fit(df, strata="region", min_pairs=4, max_supergeo_size=1).arm_designs["A"].pairs) == 4
    with pytest.raises(MlsynthConfigError, match="min_pairs"):
        _fit(df, strata="region", min_pairs=5, max_supergeo_size=1)


@pytest.mark.parametrize("bad", [[], ["region", "region"], [3], 3, ""])
def test_the_config_refuses_a_malformed_strata_value(bad):
    df = _label(_panel(8), "region", _halves(8))
    with pytest.raises(MlsynthConfigError):
        _fit(df, strata=bad)


def test_run_pangeo_reads_the_cells_from_the_inputs():
    regions = _halves(8)
    df = _label(_panel(8), "region", regions)
    inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time", strata=["region"])
    res = run_pangeo(inp, max_supergeo_size=2, compute_power=False)
    assert all({regions[u] for u in p.treatment + p.control} == {p.stratum} for p in res.arm_designs["A"].pairs)


# --------------------------------------------------------------------------- properties

@st.composite
def _stratified_panels(draw):
    n = draw(st.integers(8, 12))
    k = draw(st.integers(1, 3))
    cut = sorted(draw(st.lists(st.integers(2, n - 2), min_size=k - 1, max_size=k - 1, unique=True)))
    edges = [0] + cut + [n]
    sizes = [b - a for a, b in zip(edges, edges[1:])]
    if min(sizes) < 2:
        sizes = [n]
    order = draw(st.permutations(list(range(n))))
    labels, at = {}, 0
    for s, size in enumerate(sizes):
        for i in order[at:at + size]:
            labels[f"A{i}"] = f"s{s}"
        at += size
    return n, labels, draw(st.integers(0, 50)), draw(st.sampled_from([1, 2]))


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_stratified_panels())
def test_property_strata_partition_the_arm_and_separate_its_design(case):
    n, labels, seed, q = case
    df = _label(_panel(n, T=16, seed=seed), "region", labels)
    res = _fit(df, strata="region", max_supergeo_size=q)
    design = res.arm_designs["A"]
    seen = []
    for p in design.pairs:
        units = p.treatment + p.control
        assert {labels[u] for u in units} == {p.stratum}, "a pair crosses a stratum"
        seen += units
    assert len(seen) == len(set(seen)), "a market sits in two pairs"
    left_out = set(labels) - set(seen)
    assert left_out == set(design.excluded_units)
    sizes = pd.Series(labels).value_counts()
    assert len(left_out) == (int((sizes % 2 == 1).sum()) if q == 1 else 0), "one market out per odd stratum of pairs"
    assert design.stratum_sizes == sizes.to_dict()
    as_arms = _fit(df.assign(arm=df["region"]), max_supergeo_size=q)
    assert _cost(res) == pytest.approx(_cost(as_arms), rel=1e-9), "the strata's costs are not the cells' optima"
