"""Tests of the lost-markets study (lost_markets.py, PANGEO_ROADMAP.md phase 8).

A design is a list of groups, each two disjoint halves of markets. A scenario is a set of lost markets; a recovery
rule turns the design into what is left. The MDE is power.py's closed form: weights are market counts, normalised;
sigma^2 is a group's gap residual about its design-window level, held out (the TP periods after the design window)
or in sample; the AR(1) factor is pooled once on the base design's held-out residuals and held fixed.
"""
import itertools
import json
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import lost_markets as lm
from mlsynth.utils.pangeo_helpers.power import _pooled_ar1_rho, _variance_inflation


def _panel(seed, n, T=24):
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(size=T))
    return 100.0 + rng.uniform(0.5, 3.0, size=(n, 1)) * common + rng.normal(size=(n, T))


def _design(seed, n):
    """Markets shuffled and cut into groups of four (two against two), the last group taking any remainder of two or
    three markets as one against the rest."""
    order = [int(u) for u in np.random.default_rng(seed + 1).permutation(n)]
    cuts = list(range(0, n - n % 4, 4))
    groups = [(tuple(order[c:c + 2]), tuple(order[c + 2:c + 4])) for c in cuts]
    rest = order[n - n % 4:]
    if len(rest) >= 2:
        groups.append(((rest[0],), tuple(rest[1:])))
    return groups


def _lost(data, design, size):
    """``size`` distinct markets of the design (a market left out of it cannot be lost from it)."""
    units = sorted(u for a, b in design for u in a + b)
    return frozenset(data.draw(st.lists(st.sampled_from(units), min_size=size, max_size=size, unique=True)))


def _groups(Y, design, TD):
    return [lm.group(Y, a, b, TD) for a, b in design]


def _toy(K, s2=1.0, weight=4.0, level=10.0):
    """K groups alike in every quantity the MDE reads."""
    return [lm.Group(a=(2 * k,), b=(2 * k + 1,), weight=weight, ss=1.0, s2_in=s2, s2_out=s2,
                     resid=np.zeros(3), level=level) for k in range(K)]


# -- the closed form ------------------------------------------------------------------------------------------------

def test_the_multiplier_is_a_two_sided_five_percent_test_at_eighty_percent_power():
    assert lm.MULT == pytest.approx(1.959964 + 0.841621, abs=1e-6)


def test_a_group_reads_its_level_and_fit_on_the_design_window_and_holds_out_the_rest():
    TD, TP = 6, 4
    Y = np.zeros((3, TD + TP))
    Y[0] = [5, 7, 6, 8, 6, 4, 50, 52, 51, 49]          # market 0 against markets 1 and 2
    Y[1] = [1, 2, 1, 2, 1, 2, 30, 30, 30, 30]
    Y[2] = [1, 0, 1, 0, 1, 0, 30, 30, 30, 30]
    g = lm.group(Y, (0,), (1, 2), TD)
    gap = Y[0] - Y[1:].mean(0)
    delta = gap[:TD].mean()
    e, r = gap[:TD] - delta, gap[TD:] - delta
    assert g.units == frozenset({0, 1, 2}) and g.weight == 3.0
    assert g.ss == pytest.approx(e @ e) and g.s2_in == pytest.approx(e @ e / (TD - 1))
    assert np.allclose(g.resid, r)                       # about the design-window level, not the held-out mean
    assert g.s2_out == pytest.approx(r @ r / (TP - 1))
    assert g.level == pytest.approx(Y[:, :TD].mean())    # the design window only


def test_the_factor_pools_rho_on_the_held_out_residuals_and_adds_both_windows():
    Y, TD = _panel(3, 12), 16
    G = _groups(Y, _design(3, 12), TD)
    rho, fac = lm.design_factor(G, TD, Y.shape[1] - TD)
    assert rho == pytest.approx(_pooled_ar1_rho([g.resid for g in G]))
    assert fac == pytest.approx(_variance_inflation(Y.shape[1] - TD, rho) + _variance_inflation(TD, rho))


def test_the_mde_weighs_groups_by_market_count_and_the_level_by_the_same_weights():
    G = [lm.Group(a=(0,), b=(1,), weight=2.0, ss=0.0, s2_in=4.0, s2_out=1.0, resid=np.zeros(2), level=10.0),
         lm.Group(a=(2, 3, 4), b=(5, 6, 7), weight=6.0, ss=0.0, s2_in=1.0, s2_out=9.0, resid=np.zeros(2),
                  level=30.0)]
    w = np.array([0.25, 0.75])
    for key, s2 in (("s2_out", np.array([1.0, 9.0])), ("s2_in", np.array([4.0, 1.0]))):
        want = 100.0 * lm.MULT * math.sqrt(float(np.sum(w ** 2 * s2)) * 0.5) / float(w @ [10.0, 30.0])
        assert lm.mde(G, 0.5, key) == pytest.approx(want)


@settings(max_examples=40, deadline=None)
@given(K=st.integers(3, 12), k=st.integers(1, 2), s2=st.floats(0.1, 10.0), level=st.floats(1.0, 1e3))
def test_on_equal_groups_dropping_k_of_k_raises_the_mde_by_the_root_of_k_over_k_minus_k(K, k, s2, level):
    G = _toy(K, s2=s2, level=level)
    assert lm.mde(G[k:], 0.3) / lm.mde(G, 0.3) == pytest.approx(math.sqrt(K / (K - k)), rel=1e-12)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 14))
def test_the_mde_does_not_depend_on_the_order_of_the_groups(seed, n):
    Y, TD = _panel(seed, n), 16
    G = _groups(Y, _design(seed, n), TD)
    perm = np.random.default_rng(seed).permutation(len(G))
    for key in lm.KEYS:
        assert lm.mde([G[i] for i in perm], 0.7, key) == pytest.approx(lm.mde(G, 0.7, key), rel=1e-12)


# -- the recovery rules ---------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 14), size=st.integers(1, 2), data=st.data())
def test_no_recovery_keeps_a_lost_market_and_unaffected_groups_pass_through(seed, n, size, data):
    Y, TD = _panel(seed, n), 16
    design = _design(seed, n)
    G = _groups(Y, design, TD)
    lost = _lost(data, design, size)
    _, fac = lm.design_factor(G, TD, Y.shape[1] - TD)
    untouched = [g for g in G if g.units.isdisjoint(lost)]
    dropped = lm.drop(G, lost)
    assert dropped == untouched                         # the same objects, in design order
    for H in (lm.keep_rest(G, lost, Y, TD), lm.choose(G, lost, Y, TD, fac)):
        assert all(h.units.isdisjoint(lost) for h in H)
        assert all(any(h is g for h in H) for g in untouched)
        for h in H:
            if not any(h is g for g in untouched):      # a repaired group: its parent minus the lost markets
                parent = [g for g in G if not g.units.isdisjoint(lost) and h.units == g.units - lost]
                assert len(parent) == 1 and set(h.a) == set(parent[0].a) - lost


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 14), size=st.integers(1, 2), data=st.data())
def test_the_chosen_repair_is_no_worse_in_sample_than_dropping_or_keeping(seed, n, size, data):
    Y, TD = _panel(seed, n), 16
    design = _design(seed, n)
    G = _groups(Y, design, TD)
    lost = _lost(data, design, size)
    _, fac = lm.design_factor(G, TD, Y.shape[1] - TD)
    best = lm.mde(lm.choose(G, lost, Y, TD, fac), fac, "s2_in")
    for H in (lm.drop(G, lost), lm.keep_rest(G, lost, Y, TD)):
        if H:
            assert best <= lm.mde(H, fac, "s2_in") * (1 + 1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 14), size=st.integers(1, 2), data=st.data())
def test_the_choice_reads_only_the_design_window(seed, n, size, data):
    Y, TD = _panel(seed, n), 16
    design = _design(seed, n)
    lost = _lost(data, design, size)
    Z = Y.copy()
    Z[:, TD:] = np.random.default_rng(seed + 7).normal(scale=50.0, size=(n, Y.shape[1] - TD)) + 100.0
    picks = []
    for P in (Y, Z):
        G = _groups(P, design, TD)
        picks.append([h.units for h in lm.choose(G, lost, P, TD, 0.4)])
    assert picks[0] == picks[1]


def test_keeping_the_rest_drops_a_group_whose_half_lost_its_only_market():
    Y, TD = _panel(0, 6), 16
    G = _groups(Y, [((0,), (1, 2)), ((3, 4), (5,))], TD)
    H = lm.keep_rest(G, frozenset({0, 4}), Y, TD)
    assert len(H) == 1 and H[0].a == (3,) and H[0].b == (5,)


def test_the_choice_keeps_a_quiet_rest_and_drops_a_noisy_one():
    """Market 3 carries all the noise. Losing it leaves a quiet group, which the choice keeps; losing its partner 2
    leaves 3 alone on its half, and the choice drops the group."""
    TD, T = 16, 24
    rng = np.random.default_rng(5)
    Y = 100.0 + rng.normal(scale=0.1, size=(9, T))
    Y[3] += rng.normal(scale=20.0, size=T)
    G = _groups(Y, [((0, 1), (2, 3)), ((4,), (5,)), ((6,), (7, 8))], TD)
    assert [h.units for h in lm.choose(G, frozenset({3}), Y, TD, 0.3)] == [
        frozenset({0, 1, 2}), G[1].units, G[2].units]
    assert lm.choose(G, frozenset({2}), Y, TD, 0.3) == G[1:]


def test_the_choice_skips_a_repair_that_leaves_no_group():
    Y, TD = _panel(2, 6), 16
    G = _groups(Y, [((0, 1), (2,)), ((3,), (4, 5))], TD)
    H = lm.choose(G, frozenset({0, 5}), Y, TD, 0.5)
    assert H and all(h.units.isdisjoint({0, 5}) for h in H)


# -- scenarios and the study ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("n,size,count", [(5, 1, 5), (5, 2, 10), (32, 2, 496)])
def test_scenarios_are_every_single_market_or_every_pair(n, size, count):
    sc = lm.scenarios(range(n), size)
    assert len(sc) == count == len(set(sc)) and all(len(s) == size for s in sc)


def test_evaluate_reports_every_recovery_and_window_against_the_base_design():
    Y, TD = _panel(11, 12), 16
    design = _design(11, 12)
    out = lm.evaluate(Y, design, TD)
    G = _groups(Y, design, TD)
    rho, fac = lm.design_factor(G, TD, Y.shape[1] - TD)
    assert out["groups"] == 3 and out["markets"] == 12 and out["rho"] == pytest.approx(rho)
    assert out["mde_out"] == pytest.approx(lm.mde(G, fac, "s2_out"))
    assert out["floor_single"] == pytest.approx(math.sqrt(3 / 2)) and out["floor_pair"] == pytest.approx(math.sqrt(3))
    for name, size in (("single", 1), ("pair", 2)):
        for rec in lm.RECOVERIES:
            for key in ("out", "in"):
                lo, hi = out[f"{name}_{rec}_{key}_median"], out[f"{name}_{rec}_{key}_worst"]
                assert 0 < lo <= hi and np.isfinite(hi)
        # the worst held-out scenario under drop, recomputed by hand
        base = lm.mde(G, fac, "s2_out")
        ratios = [lm.mde(lm.drop(G, frozenset(s)), fac, "s2_out") / base for s in lm.scenarios(range(12), size)]
        assert out[f"{name}_drop_out_worst"] == pytest.approx(max(ratios))
        assert out[f"{name}_drop_out_median"] == pytest.approx(float(np.median(ratios)))
        worst = lm.scenarios(range(12), size)[int(np.argmax(ratios))]
        assert out[f"{name}_drop_out_worst_markets_lost"] == sum(
            len(g.units) for g in G if not g.units.isdisjoint(worst))


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), c=st.floats(1e-3, 1e3))
def test_the_ratios_do_not_depend_on_the_units_of_the_outcome(seed, c):
    Y, TD = _panel(seed, 10), 16
    design = _design(seed, 10)
    a, b = lm.evaluate(Y, design, TD), lm.evaluate(c * Y, design, TD)
    for k, v in a.items():
        assert b[k] == pytest.approx(v, rel=1e-8, abs=1e-12)


def test_a_study_solves_its_design_on_the_design_window_and_evaluates_it():
    from benchmarks.studies.supergeo import aa_study as aa
    data = aa.load("geolift")
    out = lm.run_study("geolift", 0, data=data)
    assert out["source"] == "geolift" and out["study"] == 0 and out["search"] == "proved"
    Y = aa.study_panel("geolift", 0, data=data)
    TD = aa.WINDOWS["geolift"][0]
    assert [(tuple(a), tuple(b)) for a, b in out["design"]] == aa.design(Y, TD)
    assert out["single_drop_out_worst"] == pytest.approx(lm.evaluate(Y, aa.design(Y, TD), TD)["single_drop_out_worst"])
    assert out["markets"] == aa.N_MARKETS and out["groups"] == aa.N_MARKETS // 4
    assert out["single_drop_out_worst"] >= out["single_drop_out_median"] > 0


def test_main_writes_one_line_per_study_and_summarizes_them(tmp_path):
    log, summary = tmp_path / "geolift.jsonl", tmp_path / "summary.log"
    lm.main(["lost_markets.py", "", str(log), "geolift", "0", "2"])
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["study"] for r in rows] == [0, 1]
    lm.main(["lost_markets.py", "--summary", str(summary), str(log)])
    text = summary.read_text()
    assert "geolift" in text and "studies 2" in text and "single_drop_out_worst" in text


def test_summarize_gives_median_quartiles_and_max_per_source():
    rows = [{"source": "s", "study": i, "x": float(i)} for i in range(5)]
    s = lm.summarize(rows)["s"]
    assert s["studies"] == 5 and s["x"] == (2.0, 1.0, 3.0, 4.0)


# -- failures -------------------------------------------------------------------------------------------------------

def test_an_empty_design_has_no_mde():
    with pytest.raises(ValueError, match="no groups"):
        lm.mde([], 1.0)


def test_an_unknown_variance_is_refused():
    with pytest.raises(ValueError, match="key"):
        lm.mde(_toy(3), 1.0, "s2")


@pytest.mark.parametrize("a,b", [((), (1,)), ((0,), ()), ((0, 1), (1, 2))])
def test_a_group_needs_two_disjoint_nonempty_halves(a, b):
    with pytest.raises(ValueError, match="halves"):
        lm.group(_panel(0, 4), a, b, 16)


@pytest.mark.parametrize("TD", [1, 23, 24])
def test_a_group_needs_two_periods_on_each_side_of_the_split(TD):
    with pytest.raises(ValueError, match="periods"):
        lm.group(_panel(0, 4), (0,), (1,), TD)


def test_a_lost_market_outside_the_design_is_refused():
    Y, TD = _panel(0, 6), 16
    G = _groups(Y, [((0,), (1,)), ((2,), (3,)), ((4,), (5,))], TD)
    for fn in (lambda: lm.drop(G, {9}), lambda: lm.keep_rest(G, {9}, Y, TD), lambda: lm.choose(G, {9}, Y, TD, 1.0)):
        with pytest.raises(ValueError, match="not in the design"):
            fn()


def test_a_choice_with_nothing_left_is_refused():
    Y, TD = _panel(0, 4), 16
    G = _groups(Y, [((0,), (1,)), ((2,), (3,))], TD)
    with pytest.raises(ValueError, match="leaves no group"):
        lm.choose(G, frozenset({0, 2}), Y, TD, 1.0)


def test_evaluate_needs_three_groups_so_every_pair_leaves_one():
    Y, TD = _panel(0, 4), 16
    with pytest.raises(ValueError, match="three groups"):
        lm.evaluate(Y, [((0,), (1,)), ((2,), (3,))], TD)


def test_evaluate_refuses_groups_that_share_a_market():
    Y, TD = _panel(0, 6), 16
    with pytest.raises(ValueError, match="more than one group"):
        lm.evaluate(Y, [((0,), (1,)), ((1,), (2,)), ((4,), (5,))], TD)


def test_an_unknown_source_is_refused():
    with pytest.raises(ValueError, match="source"):
        lm.run_study("nowhere", 0)
