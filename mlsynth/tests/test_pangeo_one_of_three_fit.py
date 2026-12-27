"""PANGEO with one supergeo treated in three (``supergeos_per_group=3``), from the panel to the result."""
import itertools
import logging
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel

T0 = 30


def frame(n=12, seed=0, post=0, effect=0.0, arms=("A",), only=None):
    """A long panel of ``n`` markets an arm; with ``post``, that many later weeks, ``only``'s markets lifted by effect."""
    d = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T0 + 6, seed=seed)
    when = sorted(d["time"].unique())
    d = d[d["time"].isin(when[:T0 + post])].copy()
    d["post"] = d["time"].isin(when[T0:]).astype(int)
    d["ads"] = 5.0 + 0.01 * d["sales"]
    d["pop"] = d["unit"].astype("category").cat.codes % 4 + 1.0
    if only is not None:
        hit = d["unit"].isin(only) & (d["post"] == 1)
        d.loc[hit, "sales"] += effect
        d.loc[hit, "ads"] += 10.0
    return d


def fit(d, **kw):
    kw = {"max_supergeo_size": 2, "supergeos_per_group": 3, "display_graphs": False, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO({"df": d, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", **kw}).fit()


def wide(d):
    return d.pivot(index="unit", columns="time", values="sales").sort_index()


def group_parts(p):
    return [list(p.treatment), *map(list, p.controls)]


# ---------------------------------------------------------------- smoke

def test_a_design_of_groups_of_three():
    d = frame(13)
    r = fit(d, min_pairs=3)
    design = r.arm_designs["A"]
    markets = sorted(d["unit"].unique())
    assert sorted(u for p in design.pairs for s in group_parts(p) for u in s) == markets
    assert len(design.pairs) >= 3 and design.excluded_units == []
    for p in design.pairs:
        assert len(p.controls) == 2 and p.n_supergeos == 3
        assert all(1 <= len(s) <= 2 for s in group_parts(p))
        assert sorted(p.control) == sorted(sum(p.controls, []))
        firsts = sorted(group_parts(p), key=lambda s: markets.index(min(s, key=markets.index)))
        assert firsts[p.treated_part] == list(p.treatment)
        assert p.first_half_treated == (p.treated_part == 0)
    assert r.assignment == {u: "treatment" if u in design.treatment_units else "control" for u in markets}
    assert r.selected_units == design.treatment_units
    assert r.supergeos_per_group == 3 and r.max_supergeo_size == 2
    assert r.mip_reports["A"].status == "optimal" and r.mip_reports["A"].proven_gap <= 1e-9
    assert "groups of three" in r.metadata["solver"]
    assert np.isfinite(r.power.program.points[0].mde_pct) and r.power.program.supergeos_per_group == 3


def test_pairs_say_two_and_carry_no_third_supergeo():
    r = fit(frame(8), supergeos_per_group=2)
    assert r.supergeos_per_group == 2
    assert all(p.controls is None and p.treated_part is None and p.n_supergeos == 2 for p in r.arm_designs["A"].pairs)
    same = fit(frame(8))
    default = PANGEO({"df": frame(8), "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                      "max_supergeo_size": 2, "display_graphs": False}).fit()
    assert default.assignment == r.assignment and same.supergeos_per_group == 3


def test_an_experiment_is_read_from_the_same_draw():
    plan = fit(frame(12), min_pairs=4, assignment_seed=3)
    d = frame(12, post=6, effect=40.0, only=plan.selected_units)
    r = fit(d, min_pairs=4, assignment_seed=3, post_col="post", spend_col="ads", power_budget=100.0)
    assert r.assignment == plan.assignment
    e = r.effects
    assert e.program.exact and e.program.n_perm == 3 ** 4
    assert e.program.ci_lower <= e.program.att <= e.program.ci_upper
    assert e.randomization["program"].n_perm == 81 and e.lift["program"].n_perm == 81 and e.ratio["program"].n_perm == 81
    assert r.report.att == e.program.att and r.report.counterfactual.size == T0 + 6
    assert "one supergeo in three" in e.metadata["inference"]
    assert r.spend_balance.program.n_pairs == 4
    assert np.isfinite(r.power.program.points[0].mde_iroas)
    assert e.time_based["program"].att == e.randomization["program"].att


# ---------------------------------------------------------------- the numbers against their definitions

@pytest.mark.parametrize("weight", [None, "pop"])
def test_every_field_is_the_quantity_it_names(weight):
    d = frame(11, seed=2)
    r = fit(d, weight_col=weight, min_pairs=2)
    Y = wide(d)
    w = d.groupby("unit")["pop"].first() if weight else pd.Series(1.0, index=Y.index)
    n_E = r.metadata["n_estimation"]
    total = 0.0
    for p in r.arm_designs["A"].pairs:
        means = [np.average(Y.loc[s].to_numpy(), axis=0, weights=w.loc[s]) for s in group_parts(p)]
        np.testing.assert_allclose(p.treatment_mean, means[0], rtol=1e-12)
        np.testing.assert_allclose(p.control_mean, (means[1] + means[2]) / 2, rtol=1e-12)
        flat = [(m[:n_E] - m[:n_E].mean()) for m in means]
        cost = sum(((flat[i] - flat[j]) ** 2).sum() for i, j in ((0, 1), (0, 2), (1, 2))) / 4
        assert p.gap_variance == pytest.approx(cost, rel=1e-9)
        total += cost
    assert r.arm_designs["A"].total_gap_variance == pytest.approx(total, rel=1e-9)
    assert r.mip_reports["A"].objective_value == pytest.approx(total, rel=1e-9)


def designs(units, q):
    """Every design of an arm: its groups of three supergeos of at most ``q`` markets."""
    if not units:
        yield []
        return
    first, rest = units[0], units[1:]
    for size in range(2, 3 * q):
        for more in itertools.combinations(rest, size):
            group = (first, *more)
            left = [u for u in rest if u not in more]
            cuts = {frozenset(map(frozenset, c)) for c in (
                (group[:1] + a, b, tuple(u for u in more if u not in a and u not in b))
                for na in range(q) for a in itertools.combinations(more, na)
                for nb in range(1, q + 1) for b in itertools.combinations([u for u in more if u not in a], nb))
                if all(1 <= len(s) <= q for s in c)}
            for cut in cuts:
                for tail in designs(left, q):
                    yield [cut, *tail]


@pytest.mark.parametrize("n,q,objective", [(6, 1, "ss_res"), (6, 2, "ss_res"), (7, 2, "weighted")])
def test_no_other_design_costs_less(n, q, objective):
    d = frame(n, seed=5)
    r = fit(d, max_supergeo_size=q, objective=objective, recency_decay=0.9)
    Y = wide(d).to_numpy()
    names = list(wide(d).index)
    n_E = r.metadata["n_estimation"]
    v = np.ones(n_E) if objective == "ss_res" else 0.9 ** np.arange(n_E - 1, -1, -1)
    v = v / v.mean() if objective == "weighted" else v

    def cost(cut):
        m = [Y[list(s)][:, :n_E].mean(axis=0) for s in cut]
        out = 0.0
        for a, b in itertools.combinations(m, 2):
            g = a - b
            out += float(v @ (g - (v @ g) / v.sum()) ** 2)
        return out / 4
    best = min(sum(map(cost, x)) for x in designs(list(range(n)), q))
    mine = sum(cost([[names.index(u) for u in s] for s in group_parts(p)]) for p in r.arm_designs["A"].pairs)
    assert mine == pytest.approx(best, rel=1e-9)


@pytest.mark.parametrize("weight", [None, "pop"])
@pytest.mark.parametrize("draw", [0, 1, 2])
def test_a_group_counts_by_all_its_markets_whichever_supergeo_is_treated(weight, draw):
    """A weight read from the treated supergeo would move with the draw, and the test would lose its size."""
    plan = fit(frame(14, seed=7), min_pairs=4, weight_col=weight, assignment_seed=draw)
    d = frame(14, seed=7, post=6, effect=40.0, only=plan.selected_units)
    r = fit(d, min_pairs=4, weight_col=weight, assignment_seed=draw, post_col="post", att_augment=False,
            att_trend=False)
    pairs = r.arm_designs["A"].pairs
    assert any(len({len(s) for s in group_parts(p)}) > 1 for p in pairs)
    Y = wide(d).to_numpy()
    at = {u: i for i, u in enumerate(wide(d).index)}
    w = d.groupby("unit")["pop"].first() if weight else pd.Series(1.0, index=list(at))

    def change(side):
        path = np.average(Y[[at[u] for u in side]], axis=0, weights=w.loc[side])
        return path[T0:].mean() - path[:T0].mean()
    did = [change(p.treatment) - (change(p.controls[0]) + change(p.controls[1])) / 2 for p in pairs]
    size = [w.loc[p.treatment + p.control].sum() for p in pairs]
    assert r.effects.randomization["program"].att == pytest.approx(np.average(did, weights=size), rel=1e-9)


def test_an_effect_on_parallel_markets_is_read_exactly():
    """Markets that move together: every estimate returns the planted effect, whatever the sizes of the supergeos."""
    t = np.arange(T0 + 6)
    rows = [{"unit": f"m{i:02d}", "arm": "A", "time": int(k), "sales": 100 + 10 * i + 5 * np.sin(k / 3), "ads": 20.0,
             "post": int(k >= T0)} for i in range(10) for k in t]
    d = pd.DataFrame(rows)
    plan = fit(d[d["post"] == 0], min_pairs=3)
    hit = d["unit"].isin(plan.selected_units) & (d["post"] == 1)
    d.loc[hit, "sales"] += 8.0
    d.loc[hit, "ads"] += 4.0
    r = fit(d, min_pairs=3, post_col="post", spend_col="ads", att_augment=False, att_trend=False)
    assert r.effects.program.att == pytest.approx(8.0, abs=1e-9)
    assert r.effects.randomization["program"].att == pytest.approx(8.0, abs=1e-9)
    assert r.effects.ratio["program"].iroas == pytest.approx(2.0, abs=1e-9)
    assert r.effects.program.p_value == pytest.approx(1 / 3 ** len(r.arm_designs["A"].pairs))


# ---------------------------------------------------------------- the draw

def test_each_supergeo_is_treated_one_time_in_three_and_the_design_never_moves():
    d = frame(9)
    first = fit(d, max_supergeo_size=1, compute_power=False)
    cut = sorted(sorted(map(tuple, group_parts(p))) for p in first.arm_designs["A"].pairs)
    counts = np.zeros((3, 3))
    joint = set()
    from mlsynth.utils.pangeo_helpers.triplet_design import _draws
    for seed in range(3000):
        J = _draws([3], seed)[0]
        joint.add(tuple(J))
        counts[np.arange(3), J] += 1
    assert np.abs(counts / 3000 - 1 / 3).max() < 0.035 and len(joint) == 27
    for seed in (1, 2, 3):
        r = fit(d, max_supergeo_size=1, compute_power=False, assignment_seed=seed)
        assert sorted(sorted(map(tuple, group_parts(p))) for p in r.arm_designs["A"].pairs) == cut
        order = sorted(r.arm_designs["A"].pairs, key=lambda p: min(sum(group_parts(p), [])))
        assert [p.treated_part for p in order] == list(_draws([3], seed)[0])


def test_the_draws_of_two_arms_are_independent():
    """One group in each of two arms: the nine pairs of draws come equally often, so neither arm tells of the other."""
    from mlsynth.utils.pangeo_helpers.triplet_design import _draws
    counts = np.zeros((3, 3))
    for seed in range(3000):
        a, b = _draws([1, 1], seed)
        counts[a[0], b[0]] += 1
    assert np.abs(counts / 3000 - 1 / 9).max() < 0.03


def test_two_arms_are_designed_and_drawn_apart():
    d = frame(9, arms=("A", "B"))
    r = fit(d, max_supergeo_size=1, assignment_seed=4)
    assert set(r.arm_designs) == {"A", "B"} == set(r.mip_reports)
    alone = fit(d[d["arm"] == "A"], max_supergeo_size=1, assignment_seed=4)
    assert alone.arm_designs["A"].treatment_units == r.arm_designs["A"].treatment_units
    parts = [[p.treated_part for p in sorted(r.arm_designs[a].pairs, key=lambda p: min(sum(group_parts(p), [])))]
             for a in "AB"]
    from mlsynth.utils.pangeo_helpers.triplet_design import _draws
    assert parts == [list(J) for J in _draws([3, 3], 4)]


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(3, 14), st.integers(0, 50), st.integers(1, 4), st.integers(0, 100))
def test_any_arm_is_split_whole_into_groups_with_one_supergeo_treated(n, seed, floor, draw):
    d = frame(n, seed=seed)
    if 3 * floor > n:
        with pytest.raises(MlsynthConfigError, match="arm 'A'.*min_pairs"):
            fit(d, min_pairs=floor, compute_power=False)
        return
    r = fit(d, min_pairs=floor, assignment_seed=draw, compute_power=False)
    again = fit(d.sample(frac=1.0, random_state=seed), min_pairs=floor, assignment_seed=draw, compute_power=False)
    pairs = r.arm_designs["A"].pairs
    assert len(pairs) >= floor
    assert sorted(u for p in pairs for s in group_parts(p) for u in s) == sorted(d["unit"].unique())
    assert again.assignment == r.assignment
    assert all(p.gap_variance >= 0 and p.holdout_resid.size == r.metadata["n_holdout"] for p in pairs)


# ---------------------------------------------------------------- what is refused

BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time", supergeos_per_group=3, max_supergeo_size=2)
REFUSED = {
    "q_pair_search": True, "compute_q_sweep": True, "objective": "r2", "covariates": ["ads"], "strata": "pop",
    "coordinates": ["ads", "pop"], "max_stratum_size": 10, "noise_stop_block": 4, "mip_backend": "highspy",
    "mip_rel_gap": 0.01, "certify_work_limit": 5, "seed_exact_search": False, "count_split": False,
    "odd_set_cuts": False, "certify_past_column_limit": False, "q_selection": "pareto_1se", "search_threads": 2,
    "adjacency": pd.DataFrame(1.0, index=["A1", "A2"], columns=["A1", "A2"])}
TOGETHER = {
    "max_pair_spend_gap": dict(max_pair_spend_gap=0.1, spend_col="ads"),
    "budget_cap": dict(budget_cap=5.0, spend_col="ads"),
    "trimmed_match": dict(trimmed_match=True, post_col="post"),
    "power_simulations": dict(power_simulations=50),
    "adjust_covariates": dict(adjust_covariates=["ads"], post_col="post")}


@pytest.mark.parametrize("name", [*REFUSED, *TOGETHER])
def test_an_option_not_built_for_three_is_refused_by_name(name):
    given_ = TOGETHER.get(name) or {name: REFUSED[name]}
    with pytest.raises(Exception, match=f"supergeos_per_group=3.*{name}"):
        PANGEOConfig(df=frame(6), **{**BASE, **given_})
    with pytest.raises(MlsynthConfigError):
        PANGEO({"df": frame(6), **BASE, **given_})


def test_every_option_is_either_built_for_three_or_refused():
    """An option added later is refused until someone names it here and in the configuration."""
    from mlsynth.utils.pangeo_helpers.config import _WITH_THREE
    assert _WITH_THREE <= set(PANGEOConfig.model_fields)
    assert set(REFUSED) & _WITH_THREE == {"objective"} and not set(TOGETHER) & _WITH_THREE


@pytest.mark.parametrize("q", [None, 3])
def test_the_size_of_a_supergeo_is_given_and_at_most_two(q):
    with pytest.raises(Exception, match="max_supergeo_size.*1 or 2"):
        PANGEOConfig(df=frame(6), **{**BASE, "max_supergeo_size": q})


@pytest.mark.parametrize("value", [1, 4, True, "3", 2.5, None])
def test_groups_hold_two_or_three_supergeos(value):
    with pytest.raises(Exception, match="supergeos_per_group"):
        PANGEOConfig(df=frame(6), **{**BASE, "supergeos_per_group": value})


def test_an_option_at_its_default_is_not_refused():
    PANGEOConfig(df=frame(6), **{**BASE, "mip_backend": "auto", "trimmed_match": False, "exclude_pairs": 0})


def test_an_arm_that_no_design_fits_is_named():
    d = pd.concat([frame(9), frame(4).assign(arm="B", unit=lambda x: "z" + x["unit"].astype(str))])
    with pytest.raises(MlsynthConfigError, match="arm 'B'.*3 divides"):
        fit(d, max_supergeo_size=1)
    small = d[~((d["arm"] == "B") & d["unit"].isin(sorted(d.loc[d["arm"] == "B", "unit"].unique())[2:]))]
    with pytest.raises(MlsynthDataError, match="arm 'B'.*at least 3"):
        fit(small)


def test_a_solver_failure_is_reported(monkeypatch):
    from mlsynth.utils.pangeo_helpers import triplet_design
    monkeypatch.setattr(triplet_design, "solve_triplets", lambda *a, **k: 1 / 0)
    with pytest.raises(MlsynthEstimationError, match="division by zero"):
        fit(frame(6))


# ---------------------------------------------------------------- the search's log and its limit

def test_the_search_is_silent_unless_asked(caplog, capsys):
    with caplog.at_level(logging.DEBUG, logger="mlsynth"):
        fit(frame(9))
        assert not caplog.records
        fit(frame(9), verbose=True)
    assert any("triplet" in m.getMessage() for m in caplog.records)
    assert capsys.readouterr().out == ""


def test_a_search_stopped_at_its_limit_says_so(monkeypatch):
    """One visit of work ends the search in its first window; seed 2's panel needs more than that window."""
    from mlsynth.utils.pangeo_helpers import triplets
    d = frame(18, seed=2)
    best = fit(d).mip_reports["A"]
    monkeypatch.setattr(triplets, "WORK_LIMIT", 1)
    r = fit(d)
    rep = r.mip_reports["A"]
    assert best.status == "optimal" and rep.status == "certified_gap"
    assert 0 <= rep.dual_bound <= best.objective_value <= rep.objective_value and rep.proven_gap > 0
    assert "not proved" in r.metadata["solver"] and r.metadata["heuristic_arms"] == ["A"]


def test_the_plot_draws_a_design_of_three(monkeypatch):
    seen = []
    monkeypatch.setattr("mlsynth.estimators.pangeo.plot_pangeo", lambda r, **k: seen.append(r))
    from mlsynth.utils.pangeo_helpers.plotter import plot_pangeo
    r = fit(frame(9), display_graphs=True)
    assert seen == [r]
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    plot_pangeo(r)
    import matplotlib.pyplot as plt
    drawn = plt.gcf().axes[0].lines[0].get_ydata()
    pairs = r.arm_designs["A"].pairs
    w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float)
    np.testing.assert_allclose(drawn, w @ np.vstack([p.treatment_mean for p in pairs]) / w.sum(), rtol=1e-12)
    plt.close("all")
