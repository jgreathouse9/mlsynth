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



@pytest.fixture(autouse=True)
def _strata_start(monkeypatch):
    """These tests are about the automatic strata: past the column limit the side-means start would replace them as
    the streamed search's start (side_means.py), so it is switched off here."""
    from mlsynth.utils.pangeo_helpers import side_means
    monkeypatch.setattr(side_means, "applies", lambda *a, **kw: False)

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
    res = _fit(_panel(16), certify_past_column_limit=False)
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
    res = _fit(df, certify_past_column_limit=False)        # the k-means strata (the streamed path uses LP strata)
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
    res = _fit(df, strata="region", certify_past_column_limit=False)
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
    _fit(_panel(12, T=30), frac_E=0.5, refit_design=False)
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


@pytest.mark.parametrize("certify", [True, False])
def test_min_pairs_the_strata_cannot_hold_is_refused(monkeypatch, certify):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    with pytest.raises(MlsynthConfigError, match="min_pairs=9 exceeds the 4 pairs the automatic strata"):
        _fit(_panel(16), min_pairs=9,        # strata of 4 at Q = 2 hold at least 1 pair each: 4 in all
             certify_past_column_limit=certify)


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
    assert _cost(res) <= rep.cost * (1 + 1e-9) + 1e-9, "the seeded search returned more than the split found"
    assert "A" in res.mip_reports, "an arm the exact path fits was not searched"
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
    res = _fit(df, frac_E=0.6, refit_design=False, certify_past_column_limit=False)   # k-means strata: the stability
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


# --------------------------------------------------------------------------- the split seeds the exact search

def _Y(n=12, T=24, seed=0):
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs
    inp = prepare_pangeo_inputs(_panel(n, T=T, seed=seed), "sales", "arm", "unit", "time")
    return inp.Y[:, :int(round(0.7 * T))]


def test_a_start_design_is_never_lost_by_the_exact_search():
    Y = _Y()
    idx = np.arange(12)
    best, _ = columns.solve_exact(idx, Y, 2)
    opt = sum(g["score"] for g in best)
    chosen, d = columns.solve_exact(idx, Y, 2, start=best, search_node_limit=1, certify_node_limit=0,
                                    popmusic_node_limit=0)
    assert sum(g["score"] for g in chosen) <= opt * (1 + 1e-12) + 1e-12
    assert d["start_upper"] >= opt - 1e-9


def test_the_proof_starts_from_the_start_design_when_it_is_the_best_held():
    Y = _Y(14, seed=3)
    idx = np.arange(14)
    best, _ = columns.solve_exact(idx, Y, 2)
    # one node: the quick search and the first window hold no design, so the start is the only incumbent
    _, d = columns.solve_exact(idx, Y, 2, start=best, search_node_limit=1)
    assert d["search_start"] == "start_design", d["search_start"]


@pytest.mark.parametrize("bad,match", [
    (lambda g: g[:-1], "every market"),                                            # a market left out
    (lambda g: g + [g[0]], "every market"),                                        # a market twice
    (lambda g: [{**g[0], "members": np.array([0, 1, 2, 3, 4])}] + g[1:], "group"),   # too large for Q = 2
    (lambda g: [{**g[0], "members": np.array([0, 99])}] + g[1:], "market"),        # not in the arm
])
def test_a_malformed_start_design_is_refused(bad, match):
    Y = _Y()
    best, _ = columns.solve_exact(np.arange(12), Y, 2)
    with pytest.raises(MlsynthConfigError, match=match):
        columns.solve_exact(np.arange(12), Y, 2, start=bad(list(best)))


def test_a_start_design_with_fewer_pairs_than_min_pairs_is_refused():
    Y = _Y(8)
    one = [{"members": np.arange(4), "side_a": np.array([0, 1]), "side_b": np.array([2, 3]), "score": 0.0},
           {"members": np.arange(4, 8), "side_a": np.array([4, 5]), "side_b": np.array([6, 7]), "score": 0.0}]
    with pytest.raises(MlsynthConfigError, match="min_pairs"):
        columns.solve_exact(np.arange(8), Y, 2, start=one, min_pairs=3)


def test_a_split_of_an_arm_that_fits_seeds_the_exact_search_and_is_certified():
    res = _fit(_panel(16), max_stratum_size=4)
    rep = res.automatic_strata["A"]
    assert "A" in res.mip_reports, "the exact search did not run"
    assert res.metadata["heuristic_arms"] == []
    assert _cost(res) <= rep.cost * (1 + 1e-12) + 1e-12, "the seeded search returned more than its start"
    alone = _fit(_panel(16))
    assert _cost(res) <= _cost(alone) * (1 + 1e-9) + 1e-9 or res.mip_reports["A"].status == "certified_gap"


def test_the_split_design_is_kept_when_the_exact_search_returns_more(monkeypatch):
    real, found = ppipe.solve_exact, []

    def worse(units, *a, start=None, **kw):
        if start is None:
            return real(units, *a, **kw)
        chosen, d = real(units, *a, **kw)
        found.append(d["objective_value"])
        # a deliberately poor design: the seed partition's groups of consecutive markets
        return [{"members": np.asarray(units[i:i + 2]), "side_a": np.asarray(units[i:i + 1]),
                 "side_b": np.asarray(units[i + 1:i + 2]), "score": 1e9} for i in range(0, len(units), 2)], d

    monkeypatch.setattr(ppipe, "solve_exact", worse)
    res = _fit(_panel(16, seed=1), max_stratum_size=4)
    rep = res.automatic_strata["A"]
    assert found and found[-1] < 0.9 * rep.cost, "where the search finds the split itself, the two costs are one number"
    assert _cost(res) == pytest.approx(rep.cost, rel=1e-9)
    d = res.metadata["solver_diagnostics"]["A"]
    assert d["start_kept"] is True and d["objective_value"] == pytest.approx(rep.cost, rel=1e-12)
    mip = res.mip_reports["A"]
    if mip.dual_bound is not None:
        assert mip.proven_gap == pytest.approx((rep.cost - mip.dual_bound) / rep.cost, rel=1e-9, abs=1e-12), \
            "the certified gap was not recomputed for the design kept"


def test_the_split_is_handed_to_the_exact_search(monkeypatch):
    seen = []
    real = ppipe.solve_exact

    def spy(units, *a, start=None, **kw):
        seen.append(start is not None)
        return real(units, *a, start=start, **kw)

    monkeypatch.setattr(ppipe, "solve_exact", spy)
    _fit(_panel(16), max_stratum_size=4)
    assert seen[-1] is True, "the whole-arm search ran without the split as its start"


def test_automatic_q_passes_seed_exact_search_to_every_design():
    res = _fit(_panel(12), max_supergeo_size=None, max_stratum_size=4, seed_exact_search=False)
    if res.metadata["q_selected"] > 1:
        assert res.mip_reports == {}, "the Q sweep's designs ran the exact search despite seed_exact_search=False"
    seen = []
    real = ppipe.solve_exact

    def spy(units, *a, start=None, **kw):
        seen.append(start is not None)
        return real(units, *a, start=start, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ppipe, "solve_exact", spy)
        _fit(_panel(12), max_supergeo_size=None, max_stratum_size=4, seed_exact_search=False)
    assert not any(seen), "a design in the sweep handed its split to the exact search"


def test_seed_exact_search_false_returns_the_split_alone():
    res = _fit(_panel(16), max_stratum_size=4, seed_exact_search=False)
    assert res.mip_reports == {} and res.metadata["heuristic_arms"] == ["A"]
    assert _cost(res) == pytest.approx(res.automatic_strata["A"].cost, rel=1e-9)


def test_past_the_limit_the_split_is_the_design_whatever_seed_exact_search_says(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    for flag in (True, False):
        res = _fit(_panel(16), seed_exact_search=flag, certify_past_column_limit=False)
        assert res.mip_reports == {} and res.metadata["heuristic_arms"] == ["A"]


def test_max_stratum_size_inside_imposed_strata_splits_each_stratum_alone():
    regions = {f"A{i}": "north" if i < 8 else "south" for i in range(16)}
    df = _panel(16)
    df["region"] = df["unit"].map(regions)
    res = _fit(df, strata="region", max_stratum_size=4, seed_exact_search=False)
    assert set(res.automatic_strata) == {("A", "north"), ("A", "south")}
    for p in res.arm_designs["A"].pairs:
        assert {regions[u] for u in p.treatment + p.control} == {p.stratum}


# --------------------------------------------------------------------------- neighbourhood re-solves across the strata

def _pairs_of(order, values):
    return [{"members": np.array(order[i:i + 2]), "score": float((values[order[i]] - values[order[i + 1]]) ** 2)}
            for i in range(0, len(order), 2)]


def test_a_neighbourhood_reaches_a_partner_in_another_stratum():
    # three strata of four; every good partner sits in a different stratum from its market
    values = [0.0, 10.0, 20.0, 30.0, 0.1, 10.1, 20.1, 30.1, 40.0, 50.0, 40.1, 50.1]
    groups = _pairs_of([0, 1, 2, 3], values) + _pairs_of([4, 5, 6, 7], values) + _pairs_of([8, 9, 10, 11], values)
    X = np.asarray(values)[:, None]
    out, rec = pstrata.resolve_neighbourhoods(groups, X, _line(values), limit=6)
    opt = sum(g["score"] for g in _line(values)(list(range(12))))
    assert sum(g["score"] for g in out) == pytest.approx(opt, abs=1e-9)
    assert rec["moves"] >= 1 and rec["cost"] == pytest.approx(opt, abs=1e-9)
    assert rec["cost_start"] == pytest.approx(sum(g["score"] for g in groups))


def test_no_neighbourhood_is_larger_than_the_limit():
    values = list(np.random.default_rng(0).normal(size=24) * 10)
    seen = []
    base = _line(values)

    def solve(units):
        seen.append(len(units))
        return base(units)

    groups = _pairs_of(list(np.random.default_rng(1).permutation(24)), values)
    pstrata.resolve_neighbourhoods(groups, np.asarray(values)[:, None], solve, limit=8)
    assert seen and max(seen) <= 8


def test_a_neighbourhood_move_below_min_pairs_is_refused():
    values = [0.0, 0.1, 5.0, 5.1]
    groups = _pairs_of([0, 2, 1, 3], values)
    solve = lambda units: [{"members": np.array(sorted(units)), "score": 0.0}]
    out, rec = pstrata.resolve_neighbourhoods(groups, np.asarray(values)[:, None], solve, limit=4, min_groups=2)
    assert len(out) == 2 and rec["moves"] == 0


def test_the_sweeps_stop_when_one_finds_nothing_and_at_the_cap():
    values = list(np.arange(8.0))
    groups = _pairs_of(list(range(8)), values)
    _, rec = pstrata.resolve_neighbourhoods(groups, np.asarray(values)[:, None], _line(values), limit=4)
    assert rec["sweeps"] == 1 and rec["moves"] == 0
    values = list(np.random.default_rng(3).normal(size=20) * 10)
    groups = _pairs_of(list(np.random.default_rng(4).permutation(20)), values)
    _, rec = pstrata.resolve_neighbourhoods(groups, np.asarray(values)[:, None], _line(values), limit=6,
                                            max_sweeps=1)
    assert rec["sweeps"] == 1


def test_the_neighbourhoods_are_deterministic():
    values = list(np.random.default_rng(5).normal(size=16) * 10)
    groups = _pairs_of(list(np.random.default_rng(6).permutation(16)), values)
    X = np.asarray(values)[:, None]
    a, _ = pstrata.resolve_neighbourhoods(groups, X, _line(values), limit=6)
    b, _ = pstrata.resolve_neighbourhoods(groups, X, _line(values), limit=6)
    assert [g["members"].tolist() for g in a] == [g["members"].tolist() for g in b]


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(values=st.lists(st.floats(-100, 100, allow_nan=False, width=32), min_size=6, max_size=20),
       seed=st.integers(0, 9), limit=st.integers(4, 10))
def test_property_the_neighbourhoods_partition_the_units_and_never_raise_the_cost(values, seed, limit):
    n = len(values) - len(values) % 2
    values = values[:n]
    groups = _pairs_of(list(np.random.default_rng(seed).permutation(n)), values)
    out, rec = pstrata.resolve_neighbourhoods(groups, np.asarray(values)[:, None], _line(values), limit=limit)
    assert sorted(int(u) for g in out for u in g["members"]) == list(range(n))
    assert sum(g["score"] for g in out) <= sum(g["score"] for g in groups) + 1e-9
    assert rec["cost"] <= rec["cost_start"] + 1e-9


def test_the_split_runs_the_neighbourhoods_and_reports_them(monkeypatch):
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    res = _fit(_panel(16, seed=1), certify_past_column_limit=False)   # the strata's design is the answer
    rep = res.automatic_strata["A"]
    assert rep.neighbourhood_sweeps >= 1
    assert rep.cost <= rep.cost_after_pairs + 1e-9 <= rep.cost_start + 2e-9
    assert rep.cost == pytest.approx(_cost(res), rel=1e-9)


def test_the_neighbourhood_limit_is_the_smaller_of_its_constant_and_two_strata(monkeypatch):
    seen = []
    real = pstrata.resolve_neighbourhoods

    def spy(groups, X, solve, limit, **kw):
        seen.append(limit)
        return real(groups, X, solve, limit, **kw)

    monkeypatch.setattr(pstrata, "resolve_neighbourhoods", spy)
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    _fit(_panel(16))
    assert seen == [min(ppipe.NEIGHBOURHOOD, 8)]                 # two strata of 4 are the smaller
    seen.clear()
    monkeypatch.setattr(ppipe, "NEIGHBOURHOOD", 5)
    _fit(_panel(16))
    assert seen == [5], "the neighbourhood was not held to NEIGHBOURHOOD below two strata"


def _twin(seed, n, mask, TD=52):
    """The twin test's grouped factor panel (benchmarks/studies/supergeo/strata_twins.py), one window long."""
    import math
    rng = np.random.default_rng(seed)
    r, M, K = 4, 2, 4
    e = rng.standard_normal((r + M, TD + 200))
    F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, 200:]
    z = np.repeat(np.arange(K), n // K)
    lam = rng.normal(0, math.sqrt(9 / r), (K, r))[z] + rng.normal(0, 0.375, (n, r))
    Y = lam @ F[:r] + rng.normal(0, mask * 1.5, (n, M)) @ F[r:] + rng.standard_normal((n, TD)) + 100
    return pd.DataFrame([(f"m{i}", t, float(Y[i, t]), "A") for i in range(n) for t in range(TD)],
                        columns=["unit", "time", "sales", "arm"])


def test_the_neighbourhoods_lower_what_the_pair_passes_left():
    # seed 14: the pair passes end at 456.95, three neighbourhood moves take the design to 391.02. The strata read
    # the root LP's point, which another optimal vertex changes; this panel gives the same passes under the
    # library's simplex and under scipy's master.
    res = _fit(_twin(14, 32, 2.0), max_stratum_size=8, seed_exact_search=False)
    rep = res.automatic_strata["A"]
    assert rep.neighbourhood_moves >= 1
    assert rep.cost < rep.cost_after_pairs * (1 - 1e-3), "the neighbourhoods moved nothing"
    assert rep.cost_after_pairs <= rep.cost_start
    assert rep.cost == pytest.approx(_cost(res), rel=1e-9)


def test_the_neighbourhoods_keep_min_pairs(monkeypatch):
    seen = []
    real = pstrata.resolve_neighbourhoods

    def spy(groups, X, solve, limit, **kw):
        seen.append(kw.get("min_groups"))
        return real(groups, X, solve, limit, **kw)

    monkeypatch.setattr(pstrata, "resolve_neighbourhoods", spy)
    monkeypatch.setattr(columns, "MAX_COLUMNS", _limit(4))
    _fit(_panel(16), min_pairs=4)
    assert seen == [4]


def test_a_neighbourhood_never_holds_more_groups_than_the_exact_path_scores(monkeypatch):
    seen = []
    real = pstrata.resolve_neighbourhoods

    def spy(groups, X, solve, limit, **kw):
        seen.append(limit)
        return real(groups, X, solve, limit, **kw)

    monkeypatch.setattr(pstrata, "resolve_neighbourhoods", spy)
    monkeypatch.setattr(columns, "MAX_COLUMNS", 10)          # strata of 3, and no union of two fits
    _fit(_panel(12))
    assert seen and columns.count_columns(seen[0], 2) <= 10


def test_by_default_an_automatic_stratum_holds_at_most_stratum_markets():
    assert ppipe.STRATUM == 16
    assert ppipe._stratum_cap(2, None) == 16, "the default cap is the union limit (74 at Q = 2), hours past 148"
    assert ppipe._stratum_cap(3, None) == 16
    assert ppipe._stratum_cap(4, None) == 16                    # two strata of 16 make 32, what Q = 4 scores


def test_max_stratum_size_raises_the_cap_past_the_default_within_the_union_limit():
    assert ppipe._stratum_cap(2, 30) == 30
    assert ppipe._stratum_cap(2, 200) == 74
    assert ppipe._stratum_cap(2, 8) == 8
