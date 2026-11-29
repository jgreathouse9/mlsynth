"""PANGEO past the column limit: automatic strata by balanced k-means, designed exactly, repaired by exact re-solves.

An arm, or an imposed stratum, with more candidate groups than the exact path scores (``columns.MAX_COLUMNS``), or with
more markets than ``max_stratum_size``, is split into strata of near-equal size by balanced k-means on the rows the cost
uses (Malinen and Franti's assignment of markets to size slots), with restarts from a fixed seed and the lowest
within-stratum sum of squares kept. Each stratum is designed exactly; passes over pairs of strata then solve each
union exactly and keep it when it lowers the in-sample cost, splitting its groups back into two strata. The design
carries no certificate, and the result reports the strata (benchmarks/studies/supergeo/PANGEO_ROADMAP.md, phase 4b,
"The twin test, measured").
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns
from mlsynth.utils.pangeo_helpers import pipeline as ppipe
from mlsynth.utils.pangeo_helpers import strata as pstrata
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import (AutomaticStrataReport, PangeoExcludedUnitWarning,
                                                     PangeoHeuristicFallbackWarning, PangeoResults)


def _panel(n, T=24, seed=0, arms=("A",)):
    return make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)


def _communities(k, m, T=30, seed=0, sep=8.0):
    """k communities of m markets, each a shared path plus small noise, far apart: the strata to recover."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(k):
        base = rng.normal(0, sep, T).cumsum()
        for i in range(m):
            y = 100 + base + rng.normal(0, 0.3, T)
            rows += [(f"c{c}m{i}", t, float(y[t]), "A") for t in range(T)]
    return pd.DataFrame(rows, columns=["unit", "time", "sales", "arm"])


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        warnings.simplefilter("error", PangeoHeuristicFallbackWarning)
        return PANGEO(cfg).fit()


def _groups(res):
    return {frozenset((frozenset(p.treatment), frozenset(p.control)))
            for d in res.arm_designs.values() for p in d.pairs}


def _cost(res):
    return sum(d.total_gap_variance for d in res.arm_designs.values())


def _limit(n, q=2):
    """MAX_COLUMNS at which strata of up to ``n`` markets, and unions of two, are what the exact path scores."""
    return columns.count_columns(2 * n, q)


# --------------------------------------------------------------------------- sizes

@pytest.mark.parametrize("n,cap,expected", [(16, 4, [4, 4, 4, 4]), (17, 4, [4, 4, 3, 3, 3]), (5, 8, [5]),
                                            (9, 4, [3, 3, 3]), (2, 2, [2])])
def test_split_sizes_are_as_few_and_as_equal_as_the_cap_allows(n, cap, expected):
    assert pstrata.split_sizes(n, cap) == expected


@given(n=st.integers(2, 400), cap=st.integers(2, 80))
def test_property_split_sizes(n, cap):
    sizes = pstrata.split_sizes(n, cap)
    assert sum(sizes) == n and max(sizes) <= cap and max(sizes) - min(sizes) <= 1
    assert len(sizes) == -(-n // cap), "more strata than the cap needs"
    assert sizes == sorted(sizes, reverse=True)


@pytest.mark.parametrize("n,cap", [(1, 4), (4, 1), (0, 3)])
def test_split_sizes_refuses_a_cell_or_cap_that_cannot_hold_a_pair(n, cap):
    with pytest.raises(ValueError):
        pstrata.split_sizes(n, cap)


# --------------------------------------------------------------------------- balanced k-means

def test_balanced_kmeans_recovers_separated_communities_with_the_sizes_asked():
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0]])
    truth = np.repeat(np.arange(3), 6)
    X = centres[truth] + rng.normal(0, 1, (18, 2))
    perm = rng.permutation(18)
    lab, W = pstrata.balanced_kmeans(X[perm], [6, 6, 6], seed=0)
    assert np.bincount(lab).tolist() == [6, 6, 6]
    for j in range(3):
        assert len(set(truth[perm][lab == j])) == 1, "a stratum mixes two communities"
    assert W == pytest.approx(pstrata.within(X[perm], lab), rel=1e-12)


def test_balanced_kmeans_gives_each_label_its_size_even_when_the_data_disagree():
    X = np.concatenate([np.zeros((9, 1)), np.full((1, 1), 100.0)])
    lab, _ = pstrata.balanced_kmeans(X, [5, 5], seed=0)
    assert np.bincount(lab).tolist() == [5, 5]


def test_balanced_kmeans_is_deterministic_for_a_seed():
    X = np.random.default_rng(4).normal(size=(20, 3))
    a = pstrata.balanced_kmeans(X, [7, 7, 6], seed=3)
    b = pstrata.balanced_kmeans(X, [7, 7, 6], seed=3)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]


def test_more_restarts_never_raise_the_objective():
    X = np.random.default_rng(9).normal(size=(24, 2))
    W1 = pstrata.balanced_kmeans(X, [8, 8, 8], seed=0, restarts=1)[1]
    W20 = pstrata.balanced_kmeans(X, [8, 8, 8], seed=0, restarts=20)[1]
    assert W20 <= W1 + 1e-12


def test_the_best_restart_is_kept_not_the_first():
    X = np.random.default_rng(0).normal(size=(24, 2))       # the first start ends at W = 13.03, a later one 12.86
    W1 = pstrata.balanced_kmeans(X, [8, 8, 8], seed=0, restarts=1)[1]
    W20 = pstrata.balanced_kmeans(X, [8, 8, 8], seed=0, restarts=20)[1]
    assert W20 < W1 * (1 - 1e-6), "the restarts after the first were drawn and thrown away"


def test_one_stratum_is_the_whole_cell():
    X = np.random.default_rng(1).normal(size=(5, 2))
    lab, W = pstrata.balanced_kmeans(X, [5], seed=0)
    assert lab.tolist() == [0] * 5 and W == pytest.approx(pstrata.within(X, lab))


def test_balanced_kmeans_refuses_sizes_that_do_not_add_up():
    with pytest.raises(ValueError, match="sizes"):
        pstrata.balanced_kmeans(np.zeros((5, 1)), [3, 3], seed=0)


@settings(max_examples=60, deadline=None)
@given(n=st.integers(4, 24), k=st.integers(1, 4), seed=st.integers(0, 50), d=st.integers(1, 3))
def test_property_balanced_kmeans_is_a_fixed_point_with_the_sizes_asked(n, k, seed, d):
    assume(n >= 2 * k)
    X = np.random.default_rng(seed).normal(size=(n, d)) * 10
    sizes = pstrata.split_sizes(n, -(-n // k))
    lab, W = pstrata.balanced_kmeans(X, sizes, seed=seed, restarts=3)
    assert sorted(np.bincount(lab, minlength=len(sizes)).tolist()) == sorted(sizes)
    assert W == pytest.approx(pstrata.within(X, lab), rel=1e-9, abs=1e-9)
    # Lloyd's steps stop where the slot assignment to the strata's own centroids changes nothing
    C = np.stack([X[lab == j].mean(axis=0) for j in range(len(sizes))])
    again = pstrata._assign(X, C, np.bincount(lab, minlength=len(sizes)).tolist())
    cost = lambda lb: float(((X - C[lb]) ** 2).sum())
    assert cost(again) == pytest.approx(cost(lab), rel=1e-9, abs=1e-9)


# --------------------------------------------------------------------------- agreement

def test_rand_agreement():
    assert pstrata.rand_agreement([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0
    assert pstrata.rand_agreement([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(2 / 6)
    assert pstrata.rand_agreement([0, 1], [0, 0]) == 0.0


@given(a=st.lists(st.integers(0, 3), min_size=2, max_size=20), data=st.data())
def test_property_rand_agreement_is_symmetric_and_in_the_unit_interval(a, data):
    b = data.draw(st.lists(st.integers(0, 3), min_size=len(a), max_size=len(a)))
    r = pstrata.rand_agreement(a, b)
    assert 0.0 <= r <= 1.0 and r == pstrata.rand_agreement(b, a)
    assert pstrata.rand_agreement(a, a) == 1.0


# --------------------------------------------------------------------------- the split back and the passes

def _g(*members, score=0.0):
    return {"members": np.array(members), "score": score}


def test_split_back_keeps_groups_whole_and_near_the_old_sizes():
    A, B = [0, 1, 2, 3], [4, 5, 6, 7]
    groups = [_g(0, 1), _g(2, 4), _g(3, 5, 6, 7)]
    ga, gb = pstrata.split_back(groups, A, B, slack=2)
    assert sorted(map(id, ga + gb)) == sorted(map(id, groups))
    size = lambda gs: sum(len(g["members"]) for g in gs)
    assert abs(size(ga) - size(gb)) <= 2
    assert groups[0] in ga


def test_split_back_moves_the_smallest_group_to_even_the_sizes():
    A, B = [0, 1, 2, 3, 4, 5], [6, 7]
    groups = [_g(2, 3, 4, 5), _g(0, 1), _g(6, 7)]          # the group that moves is not the first
    ga, gb = pstrata.split_back(groups, A, B, slack=2)
    assert [g["members"].tolist() for g in gb] == [[6, 7], [0, 1]], "the smallest group of the larger side moves"
    assert sorted(map(id, ga + gb)) == sorted(map(id, groups))


def test_split_back_stops_when_a_move_would_not_narrow_the_gap():
    ga, gb = pstrata.split_back([_g(0, 1, 2, 3, 4, 5)], [0, 1, 2, 3, 4, 5], [6], slack=2)
    assert len(ga) == 1 and gb == []


def _line(values):
    """A toy solver on scalars: units sorted by value and paired in order, each pair scored (difference)^2."""
    def solve(units):
        u = sorted(units, key=lambda i: values[i])
        return [{"members": np.array(u[i:i + 2]), "score": float((values[u[i]] - values[u[i + 1]]) ** 2)}
                for i in range(0, len(u) - 1, 2)]
    return solve


def test_the_passes_lower_the_cost_and_never_raise_it():
    values = [0.0, 10.0, 0.1, 10.1, 20.0, 30.0, 20.1, 30.1]
    blocks = [[0, 1, 2, 3], [4, 5, 6, 7]]
    blocks = [[0, 1, 4, 5], [2, 3, 6, 7]]          # each start stratum straddles two clumps
    solve = _line(values)
    designs = [solve(b) for b in blocks]
    start = sum(g["score"] for d in designs for g in d)
    out_blocks, out_designs, rec = pstrata.resolve_pairs(blocks, designs, solve, fits=lambda m: m <= 8)
    end = sum(g["score"] for d in out_designs for g in d)
    assert end < start and rec["moves"] >= 1 and rec["cost_start"] == pytest.approx(start)
    assert rec["cost"] == pytest.approx(end)
    assert sorted(u for b in out_blocks for u in b) == list(range(8))
    for b, d in zip(out_blocks, out_designs):
        assert sorted(u for g in d for u in g["members"]) == sorted(b)


def test_a_union_that_does_not_fit_is_not_solved():
    values = [0.0, 10.0, 0.1, 10.1]
    calls = []
    base = _line(values)

    def solve(units):
        calls.append(len(units))
        return base(units)

    blocks = [[0, 1], [2, 3]]
    designs = [base(b) for b in blocks]
    _, _, rec = pstrata.resolve_pairs(blocks, designs, solve, fits=lambda m: m <= 3)
    assert calls == [] and rec["moves"] == 0 and rec["skipped"] == 1


def test_a_move_that_would_leave_too_few_groups_is_refused():
    values = [0.0, 0.1, 0.2, 0.3]
    solve = lambda units: [{"members": np.array(sorted(units)), "score": 0.0}]   # one group of everything
    blocks = [[0, 1], [2, 3]]
    designs = [[{"members": np.array([0, 1]), "score": 1.0}], [{"members": np.array([2, 3]), "score": 1.0}]]
    _, out, rec = pstrata.resolve_pairs(blocks, designs, solve, fits=lambda m: True, min_groups=2)
    assert rec["moves"] == 0 and sum(len(d) for d in out) == 2


def test_the_passes_stop_when_a_pass_gains_less_than_the_tolerance():
    values = list(np.arange(8.0))
    solve = _line(values)
    blocks = [[0, 1, 2, 3], [4, 5, 6, 7]]
    designs = [solve(b) for b in blocks]
    _, _, rec = pstrata.resolve_pairs(blocks, designs, solve, fits=lambda m: True, passes=6)
    assert rec["passes"] == 1 and rec["moves"] == 0


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(values=st.lists(st.floats(-100, 100, allow_nan=False, width=32), min_size=8, max_size=16), seed=st.integers(0, 9))
def test_property_the_passes_partition_the_units_and_never_raise_the_cost(values, seed):
    n = len(values) - len(values) % 4
    values = values[:n]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    blocks = [perm[i:i + 4] for i in range(0, n, 4)]
    solve = _line(values)
    designs = [solve(b) for b in blocks]
    start = sum(g["score"] for d in designs for g in d)
    out_b, out_d, rec = pstrata.resolve_pairs(blocks, designs, solve, fits=lambda m: m <= 8)
    assert sorted(u for b in out_b for u in b) == list(range(n))
    assert sum(g["score"] for d in out_d for g in d) <= start + 1e-9
    for b, d in zip(out_b, out_d):
        assert sorted(u for g in d for u in g["members"]) == sorted(b)
        assert len(b) <= 8


# --------------------------------------------------------------------------- the cap

def test_the_cap_leaves_room_for_a_union_of_two_strata(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(6))
    assert ppipe._stratum_cap(2, None) == 6
    assert ppipe._stratum_cap(2, 4) == 4
    assert ppipe._stratum_cap(2, 10) == 6


def test_with_no_room_for_unions_the_cap_is_what_fits_alone(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(3, 2))
    assert ppipe._stratum_cap(2, None) == 3


# --------------------------------------------------------------------------- the estimator

def test_an_arm_past_the_limit_is_designed_on_automatic_strata_without_a_warning(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    res = _fit(_panel(16))
    assert isinstance(res, PangeoResults)
    rep = res.automatic_strata["A"]
    assert isinstance(rep, AutomaticStrataReport)
    assert sum(rep.sizes) == 16 and max(rep.sizes) <= 4 and len(rep.sizes) == 4
    assert rep.cost <= rep.cost_start + 1e-9 and np.isfinite(rep.within_ss)
    assert 0.0 <= rep.stability <= 1.0 and rep.passes >= 1
    assert rep.cost == pytest.approx(_cost(res), rel=1e-9)
    assert set(res.assignment) == {f"A{i}" for i in range(16)}, "Q = 2 covers every market"
    assert res.metadata["heuristic_arms"] == ["A"] and "automatic strata" in res.metadata["solver"]
    assert res.metadata["automatic_strata"]["A"]["sizes"] == rep.sizes
    assert res.mip_reports == {}


def test_automatic_strata_recover_communities_and_cost_no_more_than_designing_them(monkeypatch):
    df = _communities(4, 4)
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    res = _fit(df)
    monkeypatch.undo()
    truth = df.assign(region=df["unit"].str.slice(0, 2))
    ref = _fit(truth, strata="region")
    assert _cost(res) <= _cost(ref) * (1 + 1e-9) + 1e-9
    assert res.automatic_strata["A"].stability == pytest.approx(1.0)


def test_an_imposed_stratum_past_the_limit_is_split_inside_it(monkeypatch):
    regions = {f"A{i}": "big" if i < 12 else "small" for i in range(16)}
    df = make_seasonal_sales_panel(units_per_arm=16, arms=("A",), T=24, seed=1)
    df["region"] = df["unit"].map(regions)
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    res = _fit(df, strata="region")
    assert set(res.automatic_strata) == {("A", "big")}
    assert res.metadata["heuristic_strata"] == [("A", "big")]
    assert set(res.stratum_reports["A"]) == {"small"}
    for p in res.arm_designs["A"].pairs:
        assert {regions[u] for u in p.treatment + p.control} == {p.stratum}


def test_max_stratum_size_splits_an_arm_the_exact_path_could_design(monkeypatch):
    res = _fit(_panel(12), max_stratum_size=4)
    rep = res.automatic_strata["A"]
    assert max(rep.sizes) <= 4 and sum(rep.sizes) == 12
    exact = _fit(_panel(12))
    assert exact.automatic_strata == {} and _cost(exact) <= _cost(res) * (1 + 1e-9) + 1e-9


def test_a_cell_within_both_limits_is_designed_exactly(monkeypatch):
    res = _fit(_panel(8), max_stratum_size=8)
    assert res.automatic_strata == {} and res.metadata["heuristic_arms"] == []


def test_the_split_reads_only_the_estimation_window(monkeypatch):
    seen = []
    real = pstrata.cost_rows

    def spy(Y, objective, **kw):
        seen.append(Y.shape[1])
        return real(Y, objective, **kw)

    monkeypatch.setattr(pstrata, "cost_rows", spy)
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    _fit(_panel(12, T=30), frac_E=0.5)
    assert seen and max(seen) == 15, "the split read periods past the estimation window"
    assert sorted(set(seen)) == [7, 8, 15], "the two halves for the stability figure are the window's halves"


def test_the_split_is_deterministic(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    a, b = _fit(_panel(16, seed=2)), _fit(_panel(16, seed=2))
    assert _groups(a) == _groups(b)
    assert a.automatic_strata["A"] == b.automatic_strata["A"]


def test_min_pairs_holds_through_the_passes(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    res = _fit(_panel(16), min_pairs=4)
    assert len(res.arm_designs["A"].pairs) >= 4


def test_min_pairs_the_strata_cannot_hold_is_refused(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    with pytest.raises(MlsynthConfigError, match="min_pairs"):
        _fit(_panel(16), min_pairs=9)        # strata of 4 at Q = 2 hold at least 1 pair each: 4 in all


@pytest.mark.parametrize("bad", [0, 1, -3, 2.5])
def test_max_stratum_size_must_hold_a_pair(bad):
    with pytest.raises(MlsynthConfigError, match="max_stratum_size"):
        _fit(_panel(8), max_stratum_size=bad)


@pytest.mark.parametrize("bad", [True, False])
def test_a_bool_is_not_a_stratum_size(bad):
    with pytest.raises(MlsynthConfigError, match="not a bool"):
        _fit(_panel(8), max_stratum_size=bad)


def test_pairs_are_never_split(monkeypatch):
    """The pairs path designs any arm with the matcher, so ``max_stratum_size`` does not split it."""
    res = _fit(_panel(12), max_supergeo_size=1, max_stratum_size=4)
    assert res.automatic_strata == {}


# --------------------------------------------------------------------------- property, end to end

@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(n=st.integers(9, 18), cap=st.integers(3, 6), seed=st.integers(0, 4))
def test_property_automatic_strata_cover_the_arm_and_cost_no_more_than_their_start(n, cap, seed):
    res = _fit(_panel(n, seed=seed), max_stratum_size=cap)
    rep = res.automatic_strata["A"]
    assert sum(rep.sizes) == n and max(rep.sizes) <= cap
    assert rep.cost <= rep.cost_start + 1e-9
    assert rep.cost == pytest.approx(_cost(res), rel=1e-9)
    assert set(res.assignment) == {f"A{i}" for i in range(n)}


def test_one_market_has_no_pair_to_disagree_on():
    assert pstrata.rand_agreement([0], [3]) == 1.0


def test_max_stratum_size_none_is_no_limit():
    res = _fit(_panel(8), max_stratum_size=None)
    assert res.automatic_strata == {}


def test_automatic_q_passes_max_stratum_size_to_every_design():
    res = _fit(_panel(12), max_supergeo_size=None, max_stratum_size=4)
    assert res.metadata.get("q_auto_selected")
    if res.metadata["q_selected"] > 1:
        assert max(res.automatic_strata["A"].sizes) <= 4
    seen = []
    real = ppipe._design_on_automatic_strata

    def spy(idx, exact, X, halves, q, cap, *a, **kw):
        seen.append((q, cap))
        return real(idx, exact, X, halves, q, cap, *a, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ppipe, "_design_on_automatic_strata", spy)
        _fit(_panel(12), max_supergeo_size=None, max_stratum_size=4)
    assert seen and all(cap == 4 for _, cap in seen) and {q for q, _ in seen} >= {2}


def test_the_stability_is_the_agreement_of_the_strata_fitted_on_the_two_halves(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    df = _panel(16, T=30, seed=5)
    res = _fit(df, frac_E=0.6)
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs
    inp = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time")
    e = np.arange(18)
    h = e.size // 2
    rows = [pstrata.cost_rows(inp.Y[:, w], "ss_res") for w in (e[:h], e[h:])]
    idx = inp.arm_units["A"]
    sizes = res.automatic_strata["A"].sizes
    labs = [pstrata.balanced_kmeans(r[idx], sizes, seed=0)[0] for r in rows]
    assert res.automatic_strata["A"].stability == pytest.approx(pstrata.rand_agreement(*labs))
    assert res.automatic_strata["A"].stability < 1.0, "a noisy panel's halves should not agree everywhere"
