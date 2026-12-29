"""An analysis run reads the design that was launched (``launched_design``), instead of making one again.

A run with ``post_col`` used to make the design again from the pre-period rows it was given and read the effect off it.
That is the design the experiment ran only when every row it reads is as it was: weeks that arrive between the design and
the launch are pre-period rows too, and with them the groups and the treated halves come out otherwise. On 24 simulated
panels of 48 markets, designed on 48 weeks and launched four weeks later, half the panels had 18 or more markets change
sides and the median estimate was 0.25 of the true effect, with nothing said
(``benchmarks/studies/supergeo/launched.py``).

``results.design_table`` is the design as a table, one row a market, and ``launched_design`` takes it back. Without it an
analysis run warns that the design was made again (``PangeoRemadeDesignWarning``).
"""
from __future__ import annotations

import dataclasses
import io
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, pipeline, triplet_design
from mlsynth.utils.pangeo_helpers.launched import join_strata, read_table
from mlsynth.utils.pangeo_helpers.structures import (
    PangeoExcludedUnitWarning,
    PangeoInSampleNoiseWarning,
    PangeoRemadeDesignWarning,
)

DESIGNED, LAUNCHED, END = 36, 40, 44                      # weeks the design read; pre-period weeks at launch; weeks in all


def _panel(n=8, seed=1, arms=("A",), T=END, launch=LAUNCHED, **columns):
    d = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)
    d["week"] = d["time"].rank(method="dense").astype(int)
    d["post"] = (d["week"] > launch).astype(int)
    for name, make in columns.items():
        d[name] = make(d)
    return d


def _fit(d, loud=False, **kw):
    cfg = {"df": d, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "display_graphs": False,
           "max_supergeo_size": 2, "compute_power": False, **kw}
    with warnings.catch_warnings():
        if not loud:
            warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _designed(d, weeks=DESIGNED, **kw):
    """The design run: the first ``weeks`` weeks and no post-period."""
    return _fit(d[d["week"] <= weeks], **kw)


def _sides(res):
    """The groups, each its treated markets and its untreated supergeos."""
    return {(frozenset(p.treatment), frozenset(map(frozenset, p.controls or [p.control])))
            for a in res.arm_designs.values() for p in a.pairs}


def _table(groups, arm="A", excluded=(), part=True):
    """A hand-made table: ``groups`` a list of (treated markets, untreated supergeo, ...)."""
    rows = [dict(unit=u, arm=arm, group=g, part=k, status="treatment" if k == 0 else "control")
            for g, parts in enumerate(groups, 1) for k, side in enumerate(parts) for u in side]
    rows += [dict(unit=u, arm=arm, group=None, part=None, status="excluded") for u in excluded]
    t = pd.DataFrame(rows)
    return t if part else t.drop(columns="part")


def _contrast(d, groups):
    """The pairs' weighted difference-in-differences contrast, written out apart from the library."""
    w = d.pivot(index="unit", columns="time", values="sales")
    pre = w.loc[:, d.groupby("time")["post"].first().to_numpy() == 0]
    post = w.loc[:, d.groupby("time")["post"].first().to_numpy() == 1]
    size = np.array([len(a) + len(b) for a, b in groups], dtype=float)
    each = [(post.loc[list(a)].mean() - post.loc[list(b)].mean()).mean()
            - (pre.loc[list(a)].mean() - pre.loc[list(b)].mean()).mean() for a, b in groups]
    return float(np.dot(size / size.sum(), each))


@pytest.fixture
def solves(monkeypatch):
    """The ``max_supergeo_size`` of every design the library solves for."""
    seen = []
    for module, name in ((pipeline, "run_pangeo"), (triplet_design, "run_triplets")):
        real = getattr(module, name)

        def spy(inputs, *a, _real=real, **kw):
            seen.append(kw.get("max_supergeo_size"))
            return _real(inputs, *a, **kw)
        monkeypatch.setattr(module, name, spy)
        monkeypatch.setattr(f"mlsynth.estimators.pangeo.{name}", spy)
    return seen


def _same_effects(a, b):
    """Every number of the three tests, on both results."""
    for of in (lambda e: e.program, lambda e: e.randomization["program"], lambda e: e.time_based["program"]):
        x, y = of(a.effects), of(b.effects)
        for f in dataclasses.fields(x):
            u, v = getattr(x, f.name), getattr(y, f.name)
            if isinstance(u, float):
                np.testing.assert_allclose(u, v, rtol=1e-9, atol=1e-9, err_msg=f.name)
            elif isinstance(u, (int, str)):
                assert u == v, f.name


# --- the incident ------------------------------------------------------------------------------------------------

def _walks(seed, n=12):
    """Markets that each wander on their own, so every week more changes which of them match best."""
    rng = np.random.default_rng(seed)
    d = _panel(n=n)
    paths = 200.0 + rng.normal(size=(n, END)).cumsum(axis=1)
    d["sales"] = [paths[i, w - 1] for i, w in zip(d["unit"].rank(method="dense").astype(int) - 1, d["week"])]
    return d


def _moved(seed):
    d = _panel(seed=seed)
    a, b = _designed(d), _fit(d, post_col="post")
    return d, a, b


def test_weeks_between_the_design_and_the_launch_move_the_design_made_again():
    """The incident, small: on these panels the design made again is not the one launched, and nothing it returns says
    so but the warning."""
    moved = [s for s in range(4) if _moved(s)[1].assignment != _moved(s)[2].assignment]
    assert moved
    d = _panel(seed=moved[0])
    with pytest.warns(PangeoRemadeDesignWarning, match=rf"{LAUNCHED} pre-periods.*launched_design"):
        res = _fit(d, loud=True, post_col="post")
    assert res.design_source == "solved"


def _why_sides_moved(d, a, b):
    """(launched groups the design made again does not hold, launched groups it holds with the other half treated)."""
    halves = lambda r: {frozenset((frozenset(p.treatment), frozenset(p.control))): frozenset(p.treatment)
                        for p in r.arm_designs["A"].pairs}
    was, now = halves(a), halves(b)
    return [g for g in was if g not in now], [g for g in was if g in now and was[g] != now[g]]


def test_the_two_causes_new_groups_and_coins_dealt_by_position():
    """Why markets changed sides. The cheapest design is cheapest by little, so a few weeks more make another one so, and
    its groups are tossed afresh. And the k-th coin goes to the k-th group in the order of their first markets, so a
    group that did not change can be dealt another's coin once the ones before it have. Neither moves a design read
    back."""
    regrouped, dealt_another = 0, 0
    for seed in range(12):
        d = _walks(seed, n=8)
        a = _designed(d, max_supergeo_size=1)
        out, flipped = _why_sides_moved(d, a, _fit(d, post_col="post", max_supergeo_size=1))
        regrouped, dealt_another = regrouped + len(out), dealt_another + len(flipped)
        assert _why_sides_moved(d, a, _designed(d, max_supergeo_size=1)) == ([], [])      # the solve itself is steady
        assert _why_sides_moved(d, a, _fit(d, post_col="post", max_supergeo_size=1, launched_design=a)) == ([], [])
    assert regrouped > 0 and dealt_another > 0


@pytest.mark.parametrize("give", [lambda r: r, lambda r: r.design_table,
                                  lambda r: pd.read_csv(io.StringIO(r.design_table.to_csv(index=False)))],
                         ids=["results", "table", "csv"])
def test_smoke_the_launched_design_is_the_one_analysed(give):
    """Whichever way the design is handed over, the effect is read off its groups and its treated halves."""
    for seed in range(4):
        d, a, _ = _moved(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error", PangeoRemadeDesignWarning)
            res = _fit(d, loud=True, post_col="post", launched_design=give(a))
        assert res.assignment == a.assignment and _sides(res) == _sides(a)
        assert res.design_source == "launched" and a.design_source == "solved"
        assert set(res.selected_units) == set(a.selected_units)
        want = _contrast(d, [(p.treatment, p.control) for p in a.arm_designs["A"].pairs])
        assert res.effects.randomization["program"].att == pytest.approx(want, rel=1e-9)
        assert np.isfinite(res.effects.program.att) and res.report is not None


def test_a_planted_effect_is_found_with_the_launched_design_and_lost_without_it():
    """What the option is for: the launched markets gain 30, and only the launched design finds it."""
    with_it, without = [], []
    for seed in range(6):
        d = _walks(seed)
        a = _designed(d)
        on = d["unit"].isin(a.selected_units) & (d["post"] == 1)
        d.loc[on, "sales"] += 30.0
        with_it.append(_fit(d, post_col="post", launched_design=a).effects.program.att)
        without.append(_fit(d, post_col="post").effects.program.att)
    assert np.median(with_it) == pytest.approx(30.0, rel=0.1)
    assert np.median(without) < 20.0


# --- with nothing changed since, the two are one -------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(),
    dict(max_supergeo_size=1),
    dict(n=9, max_supergeo_size=1),
    dict(max_supergeo_size=None),
    dict(arms=("A", "B")),
    dict(weight_col="size", size=lambda d: d["unit"].map({u: 1.0 + i for i, u in enumerate(sorted(d["unit"].unique()))})),
    dict(n=9, supergeos_per_group=3, max_supergeo_size=1),
    dict(n=12, strata="region", region=lambda d: np.where(d["unit"].rank(method="dense") <= 6, "N", "S")),
    dict(refit_design=False),
    dict(objective="r2"),
    dict(spend_col="spend", spend=lambda d: 5.0 + d["sales"] * 0.1 + d["post"]),
], ids=["halves_of_two", "pairs", "odd_pairs", "automatic_size", "two_arms", "weighted", "groups_of_three", "strata",
        "judged_design_returned", "r2", "spend"])
def test_on_the_weeks_the_design_read_the_launched_design_gives_the_same_result(kw):
    """The equivalence: designed and analysed on the same pre-period, handing the design over changes no number."""
    kw = dict(kw)
    make = {k: kw.pop(k) for k in ("n", "arms", "size", "region", "spend") if k in kw}
    d = _panel(**make)
    made = _fit(d, post_col="post", compute_power=True, **kw)
    given_back = _fit(d, post_col="post", compute_power=True, launched_design=made, **kw)
    assert _sides(given_back) == _sides(made) and given_back.assignment == made.assignment
    assert given_back.excluded_units == made.excluded_units
    if kw.get("refit_design", True):
        _same_effects(given_back, made)
    for arm, design in made.arm_designs.items():
        got = given_back.arm_designs[arm]
        assert got.stratum_sizes == design.stratum_sizes and got.n_units == design.n_units
        assert got.estimand == design.estimand and got.excluded_pairs == design.excluded_pairs
        by_first = lambda pairs: sorted(pairs, key=lambda p: min(p.treatment + p.control))
        for p, q in zip(by_first(got.pairs), by_first(design.pairs)):
            assert (p.treatment, p.control, p.controls, p.stratum) == (q.treatment, q.control, q.controls, q.stratum)
            assert (p.first_half_treated, p.treated_part) == (q.first_half_treated, q.treated_part)
            if kw.get("refit_design", True):
                assert p.gap_variance == pytest.approx(q.gap_variance, rel=1e-9)
                assert p.parallelism_r2 == pytest.approx(q.parallelism_r2, rel=1e-9)
    if kw.get("strata"):
        assert set(given_back.effects.strata_lift.strata) == set(made.effects.strata_lift.strata) == {"N", "S"}
    if kw.get("spend_col"):
        assert given_back.effects.ratio["program"].iroas == pytest.approx(made.effects.ratio["program"].iroas)
        assert given_back.spend_balance.program.treated == pytest.approx(made.spend_balance.program.treated)


def test_merged_strata_keep_their_merged_labels():
    """A launched group may cross strata that were merged to hold it; the strata it joins are reported as one."""
    region = {f"{i}": r for i, r in enumerate(["N"] * 5 + ["S"] + ["W"] * 4)}
    d = _panel(n=10, region=lambda d: (d["unit"].rank(method="dense").astype(int) - 1).astype(str).map(region))
    kw = dict(strata="region", small_strata="merge", max_supergeo_size=2)
    made = _fit(d, post_col="post", **kw)
    assert made.merged_strata["A"]
    got = _fit(d, post_col="post", launched_design=made, **kw)
    assert [p.stratum for p in got.arm_designs["A"].pairs] == [p.stratum for p in made.arm_designs["A"].pairs]
    assert got.merged_strata == made.merged_strata
    assert got.arm_designs["A"].stratum_sizes == made.arm_designs["A"].stratum_sizes


def test_a_launched_group_across_strata_is_refused_unless_strata_may_be_merged():
    d = _panel(n=8, region=lambda d: np.where(d["unit"].rank(method="dense") <= 4, "N", "S"))
    u = sorted(d["unit"].unique())
    t = _table([([u[0]], [u[1]]), ([u[3]], [u[4]]), ([u[6]], [u[7]])], excluded=[u[2], u[5]])
    with pytest.raises(MlsynthDataError, match="group 2.*crosses the strata"):
        _fit(d, post_col="post", launched_design=t, strata="region")
    res = _fit(d, post_col="post", launched_design=t, strata="region", small_strata="merge")
    assert {p.stratum for p in res.arm_designs["A"].pairs} == {("N", "S")}
    assert res.arm_designs["A"].stratum_sizes == {("N", "S"): 8}


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_property_strata_are_joined_as_connected_components(data):
    """The strata one group touches are one stratum, and so are two such sets that meet, in whatever order the groups
    come; every market is counted once."""
    k = data.draw(st.integers(1, 6))
    sizes = data.draw(st.lists(st.integers(1, 3), min_size=k, max_size=k))
    rows = np.split(np.arange(sum(sizes)), np.cumsum(sizes)[:-1])
    cells = {f"s{i}": r for i, r in enumerate(rows)}
    touched = data.draw(st.lists(st.sets(st.integers(0, k - 1), min_size=1, max_size=3), min_size=1, max_size=5))
    groups = [(g, [np.array([rows[i][0] for i in sorted(t)])], 0) for g, t in enumerate(touched)]
    labels, counts, merged = join_strata(cells, groups, merge=True)
    parts = [{i} for i in range(k)]                                           # the components, by hand
    for t in touched:
        parts = [p for p in parts if not p & t] + [set().union(*(p for p in parts if p & t))]
    want = {i: f"s{i}" if len(p) == 1 else tuple(f"s{j}" for j in sorted(p)) for p in parts for i in p}
    assert labels == [want[min(t)] for t in touched]
    assert counts == {want[min(p)]: sum(sizes[i] for i in p) for p in parts}
    assert merged == {want[min(p)]: [f"s{i}" for i in sorted(p)] for p in parts if len(p) > 1}


# --- the table ---------------------------------------------------------------------------------------------------

def test_the_table_holds_one_row_a_market():
    """Columns, statuses, group numbers across arms, and the market left out."""
    res = _designed(_panel(n=9, arms=("A", "B")), max_supergeo_size=1)
    t = res.design_table
    assert list(t.columns) == ["unit", "arm", "group", "part", "status"]
    assert len(t) == 18 and t["unit"].is_unique
    assert dict(zip(t["unit"], t["status"])) == {**res.assignment, **{u: "excluded" for u in res.excluded_units}}
    kept = t[t["status"] != "excluded"]
    assert sorted(kept["group"].unique()) == list(range(1, 9))
    assert (kept.groupby("group")["arm"].nunique() == 1).all()
    assert t.loc[t["status"] == "excluded", ["group", "part"]].isna().all().all()


def test_categorical_columns_read_as_plain_ones():
    """A table with categorical columns has the categories of every group in each group's rows, and may have ones no row
    uses. None of them is a supergeo or a group."""
    plain = pd.DataFrame({
        "unit": ["a", "b", "c", "d", "e", "f", "g"], "arm": ["A"] * 7, "group": ["one"] * 3 + ["two"] * 3 + [None],
        "part": ["one-left", "one-right", "one-right", "two-left", "two-right", "two-left", None],
        "status": ["treatment", "control", "control", "control", "treatment", "control", "excluded"]})
    t = plain.astype({c: "category" for c in ("arm", "group", "part", "status")})
    t["group"] = t["group"].cat.add_categories("three")
    groups, out = read_table(t)
    assert (groups, out) == read_table(plain)
    assert [(g.treated, g.untreated) for g in groups] == [(("a",), (("b", "c"),)), (("e",), (("d", "f"),))]


def test_the_table_of_a_group_of_three_keeps_its_untreated_supergeos_apart():
    res = _designed(_panel(n=9), supergeos_per_group=3, max_supergeo_size=2)
    for (_, g), p in zip(res.design_table.groupby("group"), [p for a in res.arm_designs.values() for p in a.pairs]):
        parts = {k: sorted(v["unit"]) for k, v in g.groupby("part")}
        assert sorted(parts) == [0, 1, 2]
        assert parts.pop(p.treated_part) == sorted(p.treatment)
        assert sorted(parts.values()) == sorted(sorted(c) for c in p.controls)


def test_a_hand_made_design_of_pairs_needs_no_part_or_arm():
    """Two halves are told apart by their status, and the arm is the panel's."""
    d = _panel(n=6)
    u = sorted(d["unit"].unique())
    groups = [([u[5]], [u[0]]), ([u[1], u[2]], [u[3]])]
    t = _table(groups, excluded=[u[4]], part=False).drop(columns="arm")
    res = _fit(d, post_col="post", launched_design=t)
    assert _sides(res) == {(frozenset(a), frozenset([frozenset(b)])) for a, b in groups}
    assert res.excluded_units == [u[4]] and res.arm_designs["A"].n_units == 6
    assert {p.first_half_treated for p in res.arm_designs["A"].pairs if p.treatment == [u[5]]} == {False}
    assert res.effects.randomization["program"].att == pytest.approx(_contrast(d, groups), rel=1e-9)


def test_the_estimand_is_restated_when_more_than_an_odd_market_is_left_out():
    d = _panel(n=8)
    u = sorted(d["unit"].unique())
    pairs = [([u[0]], [u[1]]), ([u[2]], [u[3]])]
    got = _fit(d, post_col="post", launched_design=_table(pairs, excluded=u[4:])).arm_designs["A"]
    assert got.excluded_pairs == 2 and "4 included markets" in got.estimand
    pooled = _fit(d, post_col="post", launched_design=_table(
        [([u[0], u[1]], [u[2], u[3]]), ([u[4]], [u[5]])], excluded=u[6:])).arm_designs["A"]
    assert "6 included markets" in pooled.estimand


# --- what is solved, and what is judged ---------------------------------------------------------------------------

def test_only_the_judged_design_is_solved_for(solves):
    """The time-based test needs noise from held-out weeks, so one design is still made; at the launched design's size
    when none is asked for, with no sweep over sizes."""
    d = _panel()
    a = _designed(d)
    size = max(len(s) for p in a.arm_designs["A"].pairs for s in (p.treatment, p.control))
    solves.clear()
    res = _fit(d, post_col="post", launched_design=a, max_supergeo_size=None, compute_power=True)
    assert solves == [size] and res.max_supergeo_size == size
    assert res.validation.n_holdout == 12 and res.held_out_designs is res.validation.arm_designs
    assert res.power is not None and np.isfinite(res.effects.time_based["program"].se)
    assert all(p.holdout_resid.size == 0 for p in res.arm_designs["A"].pairs)
    assert res.mip_reports == {} and "launched_design" in res.metadata["solver"]
    assert res.assignment_seed is None and res.metadata["refit_design"] is None


@pytest.fixture
def asked(monkeypatch):
    """The options of every pairs design the library solves for."""
    seen, real = [], pipeline.run_pangeo
    monkeypatch.setattr("mlsynth.estimators.pangeo.run_pangeo", lambda inputs, **kw: seen.append(kw) or real(inputs, **kw))
    return seen


def test_the_number_of_groups_was_settled_at_the_launch(asked):
    """A search over pair counts chose the launched design's; the judged one is held to as many groups."""
    d = _panel()
    u = sorted(d["unit"].unique())
    t = _table([([a], [b]) for a, b in zip(u[::2], u[1::2])])
    res = _fit(d, post_col="post", launched_design=t, max_supergeo_size=None, q_pair_search=True)
    (options,) = asked
    assert options["min_pairs"] == 4 and options["q_pair_search"] is False and options["max_supergeo_size"] == 1
    assert len(res.validation.arm_designs["A"].pairs) == 4
    asked.clear()
    _fit(d, post_col="post", launched_design=t, max_supergeo_size=2, q_pair_search=False)
    assert asked[0]["min_pairs"] == 1 and asked[0]["max_supergeo_size"] == 2             # what the caller fixed stays


def test_the_size_is_the_larger_halves_whichever_was_treated(asked):
    d = _panel()
    u = sorted(d["unit"].unique())
    for launched in ([(u[:1], u[1:4]), (u[4:5], u[5:])], [(u[1:4], u[:1]), (u[5:], u[4:5])]):
        asked.clear()
        res = _fit(d, post_col="post", launched_design=_table(launched), max_supergeo_size=None)
        assert asked[0]["max_supergeo_size"] == res.max_supergeo_size == 3


def test_the_pairs_left_out_were_settled_at_the_launch(asked):
    """``exclude_pairs="cv"`` chose how many pairs to leave out; the judged design leaves out as many, and its cost at
    the other counts is not told as the launched one's."""
    d = _panel(n=12, spend=lambda d: 0.05 * d["sales"])
    u = sorted(d["unit"].unique())
    t = _table([([a], [b]) for a, b in zip(u[:8:2], u[1:8:2])], excluded=u[8:])
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        res = _fit(d, loud=True, post_col="post", launched_design=t, max_supergeo_size=1, spend_col="spend",
                   exclude_pairs="cv", max_excluded_share=0.5)
    assert not [w for w in told if issubclass(w.category, PangeoExcludedUnitWarning)]    # the judged design's markets
    (options,) = asked
    assert options["exclude_pairs"] == {"A": 2} == {k: a.excluded_pairs for k, a in res.arm_designs.items()}
    assert res.validation.arm_designs["A"].excluded_pairs == 2
    assert res.arm_designs["A"].exclusion_criterion == []


def test_the_launched_design_is_kept_when_the_judged_one_is_what_a_fit_returns(solves):
    d = _panel()
    a = _designed(d)
    res = _fit(d, post_col="post", launched_design=a, refit_design=False)
    assert _sides(res) == _sides(a) and res.validation is not None


def test_a_panel_too_short_to_hold_weeks_out_solves_nothing(solves):
    """Five weeks, none held out: the launched groups' own gaps are all there is, and the power says so."""
    d = _panel(T=7, launch=5)
    u = sorted(d["unit"].unique())
    t = _table([([a], [b]) for a, b in zip(u[::2], u[1::2])])
    solves.clear()
    with pytest.warns(PangeoInSampleNoiseWarning):
        res = _fit(d, loud=True, post_col="post", launched_design=t, compute_power=True)
    assert solves == [] and res.validation is None
    assert all(p.holdout_resid.size == p.ratio_resid.size == 0 for p in res.arm_designs["A"].pairs)
    assert res.power is not None and np.isnan(res.effects.time_based["program"].se)
    assert res.effects.randomization["program"].att == pytest.approx(
        _contrast(d, [([a], [b]) for a, b in zip(u[::2], u[1::2])]), rel=1e-9)
    assert _fit(d, post_col="post", launched_design=t).power is None


def test_a_post_column_with_no_post_rows_warns_of_nothing_and_reads_the_design():
    d = _panel(T=LAUNCHED)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PangeoRemadeDesignWarning)
        _fit(d, loud=True, post_col="post")
        a = _designed(d)
        res = _fit(d, loud=True, post_col="post", launched_design=a)
    assert _sides(res) == _sides(a) and res.effects is None and res.validation is None


def test_the_log_names_the_launched_design(caplog):
    d = _panel()
    a = _designed(d)
    with caplog.at_level("INFO", logger="mlsynth.utils.pangeo_helpers.refit"):
        _fit(d, post_col="post", launched_design=a)
        assert not caplog.records
        _fit(d, post_col="post", launched_design=a, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name.endswith("refit")]
    k = len(a.arm_designs["A"].pairs)
    assert f"the {k} groups of launched_design are read; this one is returned" in lines[0]
    assert "judged on the last 12" in lines[1] and len(lines) == 2


# --- what is refused ---------------------------------------------------------------------------------------------

U = [f"m{i}" for i in range(6)]
GOOD = _table([([U[0]], [U[1]]), ([U[2]], [U[3]])], excluded=U[4:])


def _bad(**change):
    t = GOOD.copy().astype(object)
    for (row, col), v in change.pop("at", {}).items():
        t.loc[row, col] = v
    return t


@pytest.mark.parametrize("table, says", [
    ("treated.csv", "DataFrame"),
    (GOOD.drop(columns="status"), "status"),
    (GOOD.drop(columns="group"), "group"),
    (GOOD.drop(columns="unit"), "unit"),
    (GOOD.assign(treated=1), "treated"),
    (GOOD.iloc[:0], "no market"),
    (GOOD.iloc[4:], "every market is excluded"),
    (pd.concat([GOOD, GOOD.iloc[:1]]), "m0.*more than one row"),
    (_bad(at={(0, "status"): "treated"}), "'treated'"),
    (_bad(at={(0, "unit"): None}), "names no market"),
    (_bad(at={(0, "group"): None}), "m0.*no group"),
    (_bad(at={(0, "part"): None}), "m0.*no part"),
    (_bad(at={(4, "group"): 1}), "m4.*excluded"),
    (_bad(at={(1, "status"): "treatment"}), "group 1"),
    (_bad(at={(0, "status"): "control"}), "group 1"),
    (_bad(at={(1, "part"): 0}), "group 1"),
    (_table([([U[0]], [U[1], U[2]])], excluded=U[3:]).assign(part=[0, 1, 0, None, None, None]),
     "group 1.*both treated and control"),
    (_bad(at={(0, "arm"): "B"}), "group 1.*arm"),
    (_bad(at={(0, "arm"): None}), "m0.*no arm"),
    (GOOD[GOOD["unit"] != "m1"], "group 1"),
    (_table([([U[0]], [U[1]], [U[2]], [U[3]])]), "group 1"),
    (_table([([U[0]], [U[1]], [U[2]]), ([U[3]], [U[4]])]), "group 2"),
], ids=["not_a_table", "no_status", "no_group", "no_unit", "unknown_column", "empty", "all_excluded", "market_twice",
        "unknown_status", "unnamed_market", "no_group_label", "no_part_label", "excluded_in_a_group", "two_treated", "none_treated",
        "one_part_only", "part_on_both_sides", "two_arms", "no_arm_label", "half_missing", "four_supergeos", "mixed_sizes"])
def test_a_malformed_table_is_refused_when_the_config_is_made(table, says):
    with pytest.raises(MlsynthConfigError, match=says):
        PANGEO(dict(df=_panel(n=6), outcome="sales", arm="arm", unitid="unit", time="time", post_col="post",
                    launched_design=table))


def test_the_option_needs_a_post_column():
    with pytest.raises(MlsynthConfigError, match="launched_design.*post_col"):
        _fit(_panel(n=6), launched_design=GOOD)


@pytest.mark.parametrize("per_group", [2, 3])
def test_the_groups_have_as_many_supergeos_as_the_config_says(per_group):
    other = _table([([U[0]], [U[1]], [U[2]])], excluded=U[3:]) if per_group == 2 else GOOD
    with pytest.raises(MlsynthConfigError, match=f"supergeos_per_group={5 - per_group}"):
        _fit(_panel(n=6), post_col="post", launched_design=other, supergeos_per_group=per_group, max_supergeo_size=1)


def _own(d, **kw):
    u = sorted(d["unit"].unique())
    return u, _table([([u[0]], [u[1]]), ([u[2]], [u[3]])], excluded=u[4:], **kw)


@pytest.mark.parametrize("case, says", [
    ("a_market_the_table_does_not_place", "does not place"),
    ("a_launched_market_the_panel_does_not_hold", "ghost.*group 2"),
    ("another_arm", "arm"),
    ("an_arm_with_no_group", "'B'.*no group"),
    ("an_arm_the_panel_does_not_hold", "arm"),
    ("numbers_for_text", "dtype"),
])
def test_a_table_that_does_not_fit_the_panel_is_refused_by_name(case, says):
    d = _panel(n=6)
    u, t = _own(d)
    if case == "a_market_the_table_does_not_place":
        t = t[t["unit"] != u[5]]
        says = f"{u[5]}.*{says}|{says}.*{u[5]}"
    elif case == "a_launched_market_the_panel_does_not_hold":
        t.loc[t["unit"] == u[2], "unit"] = "ghost"
        t = pd.concat([t, t.iloc[-1:].assign(unit=u[2])])
    elif case == "another_arm":
        t["arm"] = "B"
    elif case == "an_arm_with_no_group":
        d = _panel(n=6, arms=("A", "B"))
        a, b = (sorted(d.loc[d["arm"] == x, "unit"].unique()) for x in "AB")
        t = pd.concat([_table([([a[0]], [a[1]])], excluded=a[2:]), _table([], arm="B", excluded=b)])
    elif case == "an_arm_the_panel_does_not_hold":
        t = pd.concat([t, _table([(["x"], ["y"])], arm="C").assign(group=9)])
        says = "x.*group 9"
    else:
        d["unit"] = d["unit"].map({v: f"0{i}" for i, v in enumerate(u)})
        t["unit"] = t["unit"].map({v: i for i, v in enumerate(u)})
    with pytest.raises(MlsynthDataError, match=says):
        _fit(d, post_col="post", launched_design=t)


def test_a_market_left_out_may_leave_the_panel():
    """An excluded market is read by nothing, so its closing after the launch refuses nothing."""
    d = _panel(n=6)
    u, t = _own(d)
    res = _fit(d[d["unit"] != u[5]], post_col="post", launched_design=t)
    assert res.excluded_units == [u[4]] and res.arm_designs["A"].n_units == 5


def test_every_default_agrees():
    assert PANGEOConfig.model_fields["launched_design"].default is None
    assert PANGEOConfig(df=_panel(), outcome="sales", arm="arm", unitid="unit", time="time",
                        launched_design=None).launched_design is None


def test_the_callers_table_is_not_written_to():
    d = _panel(n=6)
    _, t = _own(d)
    before = t.copy()
    _fit(d, post_col="post", launched_design=t)
    pd.testing.assert_frame_equal(t, before)


# --- properties --------------------------------------------------------------------------------------------------

@st.composite
def _designs(draw):
    """A panel and any design of it: any split of its markets into groups with halves of any sizes, some left out."""
    n = draw(st.integers(2, 10))
    order = draw(st.permutations(range(n)))
    sizes, left = [], n
    while left >= 2:
        a = draw(st.integers(1, min(3, left - 1)))
        b = draw(st.integers(1, min(3, left - a)))
        sizes.append((a, b))
        left -= a + b
        if draw(st.booleans()) and left:
            break
    it = iter(order)
    groups = [([next(it) for _ in range(a)], [next(it) for _ in range(b)]) for a, b in sizes]
    return n, groups, list(it), draw(st.integers(0, 10 ** 6)), draw(st.randoms(use_true_random=False))


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_designs())
def test_property_any_design_goes_out_and_comes_back(case):
    """The table is the design: whatever the groups, reading the table returned gives the same groups, sides and left-out
    markets; row order and the names of groups and parts say nothing; and the estimate is the launched groups' own."""
    n, groups, out, seed, rnd = case
    d = _panel(n=n, seed=seed % 50, T=9, launch=6)
    u = sorted(d["unit"].unique())
    groups = [([u[i] for i in a], [u[i] for i in b]) for a, b in groups]
    t = _table(groups, excluded=[u[i] for i in out])
    first = _fit(d, post_col="post", launched_design=t, max_supergeo_size=1)
    assert _sides(first) == {(frozenset(a), frozenset([frozenset(b)])) for a, b in groups}
    assert set(first.excluded_units) == {u[i] for i in out}
    assert first.effects.randomization["program"].att == pytest.approx(_contrast(d, groups), rel=1e-7, abs=1e-7)
    names = {g: f"g{rnd.random()}-{g}" for g in range(1, len(groups) + 1)}
    other = first.design_table.astype(object).sample(frac=1.0, random_state=seed % 2 ** 32)
    other["part"] = [None if s == "excluded" else ("x" if k else "y") for s, k in zip(other["status"], other["part"].fillna(0))]
    other["group"] = [names.get(g) if s != "excluded" else None for s, g in zip(other["status"], other["group"])]
    again = _fit(d, post_col="post", launched_design=other, max_supergeo_size=1)
    pd.testing.assert_frame_equal(again.design_table, first.design_table)
    assert again.assignment == first.assignment


@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 60), n=st.integers(4, 9), q=st.integers(1, 2), extra=st.integers(0, 6), three=st.booleans())
def test_property_no_week_that_arrives_later_moves_the_launched_design(seed, n, q, extra, three):
    """However many weeks pass before the launch, the assignment analysed is the design run's."""
    n = max(n, 6) // 3 * 3 if three else n
    kw = dict(max_supergeo_size=q, supergeos_per_group=3 if three else 2)
    d = _panel(n=n, seed=seed, T=24 + extra, launch=20 + extra)
    a = _designed(d, weeks=20, **kw)
    res = _fit(d, post_col="post", launched_design=a.design_table, **kw)
    assert res.assignment == a.assignment and _sides(res) == _sides(a)
    pd.testing.assert_frame_equal(
        res.design_table.sort_values("unit").reset_index(drop=True)[["unit", "arm", "part", "status"]],
        a.design_table.sort_values("unit").reset_index(drop=True)[["unit", "arm", "part", "status"]])
