"""PANGEO with imposed strata: a stratum too small to hold a pair, merged into a sibling (``small_strata="merge"``).

A stratum of an arm with one market cannot hold a supergeo pair. By default it is refused; with
``small_strata="merge"`` it joins the stratum under the same parent whose within-stratum sum of squares W it raises
least (Ward's increase), on the rows the design's cost uses: each market's estimation-window path with its level
removed and its covariates stacked in with the objective's weights. Only when it has no sibling under its parent does
it go up a level. The merged stratum is then an imposed stratum like any other, so the design equals the one obtained
by naming the merged strata directly (benchmarks/studies/supergeo/PANGEO_ROADMAP.md, phase 4b).
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import pipeline as ppipe
from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs, run_pangeo
from mlsynth.utils.pangeo_helpers import strata as pstrata
from mlsynth.utils.pangeo_helpers.columns import score_columns
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import PangeoExcludedUnitWarning, PangeoResults


def _panel(n, T=24, seed=0, arms=("A",)):
    return make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)


def _label(df, col, by_unit):
    out = df.copy()
    out[col] = out["unit"].map(by_unit)
    return out


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 1,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return PANGEO(cfg).fit()


def _groups(res):
    return {frozenset((frozenset(p.treatment), frozenset(p.control)))
            for d in res.arm_designs.values() for p in d.pairs}


def _cost(res):
    return sum(d.total_gap_variance for d in res.arm_designs.values())


def _one_lonely(n=9):
    """Arm A cut into north (4), south (4) and a stratum of one market, 'island'."""
    return {f"A{i}": "north" if i < 4 else "south" if i < 8 else "island" for i in range(n)}


def _cells(sizes, X=None, depth=1):
    """Cells over consecutive rows: ``sizes`` maps label -> size, in order."""
    out, start = {}, 0
    for label, k in sizes.items():
        out[label] = np.arange(start, start + k)
        start += k
    return out


# --------------------------------------------------------------------------- the rows the cost uses

@pytest.mark.parametrize("objective", ["ss_res", "weighted", "supergeo_total"])
@pytest.mark.parametrize("with_cov", [False, True])
def test_the_rows_reproduce_every_pair_cost(objective, with_cov):
    rng = np.random.default_rng(3)
    n, T = 7, 11
    Y = rng.normal(size=(n, T)) * 5 + rng.normal(size=(n, 1)) * 40 + 100
    w = 0.9 ** np.arange(T)[::-1] if objective == "weighted" else None
    cov = rng.normal(size=(n, 2)) * 3 if with_cov else None
    sc = np.array([2.0, 0.5]) if with_cov else None
    om = np.array([3.0, 0.25]) if with_cov else None
    X = pstrata.cost_rows(Y, objective, weights=w, cov=cov, cov_scales=sc, cov_weights=om)
    assert X.shape[0] == n
    pool = score_columns(np.arange(n), Y, 1, objective=objective, weights=w, cov=cov, cov_scales=sc, cov_weights=om)
    for c in pool.candidates():
        a, b = c["members"]
        d = float(((X[a] - X[b]) ** 2).sum())
        assert d == pytest.approx(c["score"], rel=1e-9, abs=1e-9), "a pair's cost is not the squared row distance"


def test_the_rows_remove_each_markets_level():
    Y = np.arange(12, dtype=float).reshape(3, 4) + np.array([[0.0], [100.0], [-7.0]])
    X = pstrata.cost_rows(Y, "ss_res")
    np.testing.assert_allclose(X.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(X[0], X[1], atol=1e-12)   # the same path at another level is the same row


def test_the_rows_refuse_an_unknown_objective():
    with pytest.raises(ValueError, match="objective"):
        pstrata.cost_rows(np.ones((2, 3)), "nonsense")


# --------------------------------------------------------------------------- Ward's increase

def test_wards_increase_is_the_rise_in_the_within_sum_of_squares():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 3))
    a, b = np.arange(4), np.arange(4, 9)

    def W(rows):
        return float(((X[rows] - X[rows].mean(axis=0)) ** 2).sum())

    both = np.concatenate([a, b])
    assert pstrata.ward_increase(X, a, b) == pytest.approx(W(both) - W(a) - W(b), rel=1e-12)
    assert pstrata.ward_increase(X, a, b) == pytest.approx(pstrata.ward_increase(X, b, a), rel=1e-12)


# --------------------------------------------------------------------------- the merge

def test_no_small_cell_is_no_merge():
    cells = _cells({"n": 3, "s": 2})
    X = np.arange(5, dtype=float)[:, None]
    out, merged = pstrata.merge_small_cells(cells, X, depth=1)
    assert merged == {}
    assert list(out) == ["n", "s"]
    for k in cells:
        np.testing.assert_array_equal(out[k], cells[k])


def test_a_lonely_market_joins_the_stratum_whose_W_it_raises_least():
    # big: 10 markets at 0; small: 2 markets at 9.5; the lonely market at 4.5, so 4.5 from big's centroid and 5.0
    # from small's. The nearest centroid is big's; Ward's increase n / (n + 1) d^2 is smaller for small
    # (2/3 * 25 = 16.7 against 10/11 * 20.25 = 18.4).
    X = np.concatenate([np.zeros(10), np.full(2, 9.5), [4.5]])[:, None]
    cells = {"big": np.arange(10), "small": np.arange(10, 12), "lonely": np.array([12])}
    out, merged = pstrata.merge_small_cells(cells, X, depth=1)
    assert merged == {("small", "lonely"): ["small", "lonely"]}
    np.testing.assert_array_equal(np.sort(out[("small", "lonely")]), [10, 11, 12])
    np.testing.assert_array_equal(out["big"], np.arange(10))
    assert pstrata.ward_increase(X, cells["small"], cells["lonely"]) < pstrata.ward_increase(
        X, cells["big"], cells["lonely"])


def test_a_lonely_market_stays_under_its_parent_while_it_has_a_sibling():
    # (R1, a) is alone; its sibling (R1, b) is far, (R2, c) is next to it.
    X = np.array([[0.0], [100.0], [101.0], [0.1], [0.2]])
    cells = {("R1", "a"): np.array([0]), ("R1", "b"): np.array([1, 2]), ("R2", "c"): np.array([3, 4])}
    out, merged = pstrata.merge_small_cells(cells, X, depth=2)
    assert merged == {(("R1", "a"), ("R1", "b")): [("R1", "a"), ("R1", "b")]}
    np.testing.assert_array_equal(out[("R2", "c")], [3, 4])


def test_a_lonely_market_alone_under_its_parent_goes_up_a_level():
    X = np.array([[0.0], [100.0], [101.0], [0.1], [0.2]])
    cells = {("R1", "a"): np.array([0]), ("R2", "b"): np.array([1, 2]), ("R2", "c"): np.array([3, 4])}
    out, merged = pstrata.merge_small_cells(cells, X, depth=2)
    assert merged == {(("R1", "a"), ("R2", "c")): [("R1", "a"), ("R2", "c")]}
    np.testing.assert_array_equal(out[("R2", "b")], [1, 2])


def test_a_merged_stratum_keeps_only_the_path_its_members_share():
    # (R1, a) is alone under R1 and joins (R2, c), the nearer of R2's strata, which stands first; the merged stratum
    # spans R1 and R2, so (R2, d), alone and nearer to it, still joins (R2, b), its only sibling left under R2.
    X = np.array([[0.5], [0.6], [0.0], [50.0], [51.0], [1.0]])
    cells = {("R2", "c"): np.array([0, 1]), ("R1", "a"): np.array([2]), ("R2", "b"): np.array([3, 4]),
             ("R2", "d"): np.array([5])}
    out, merged = pstrata.merge_small_cells(cells, X, depth=2)
    assert merged == {(("R2", "c"), ("R1", "a")): [("R2", "c"), ("R1", "a")],
                      (("R2", "b"), ("R2", "d")): [("R2", "b"), ("R2", "d")]}


def test_two_lonely_markets_can_merge_with_each_other():
    X = np.array([[0.0], [0.1], [50.0], [51.0]])
    cells = {"x": np.array([0]), "y": np.array([1]), "z": np.array([2, 3])}
    out, merged = pstrata.merge_small_cells(cells, X, depth=1)
    assert merged == {("x", "y"): ["x", "y"]}
    assert set(out) == {("x", "y"), "z"}


def test_a_merged_cell_keeps_merging_until_it_holds_a_pair():
    # three lonely markets and nothing else: the first two merge, the pair is big enough, the third joins it.
    X = np.array([[0.0], [1.0], [2.0]])
    cells = {"x": np.array([0]), "y": np.array([1]), "z": np.array([2])}
    out, merged = pstrata.merge_small_cells(cells, X, depth=1)
    assert len(out) == 1 and all(v.size >= 2 for v in out.values())
    (label, rows), = out.items()
    assert set(rows.tolist()) == {0, 1, 2}
    assert merged == {label: ["x", "y", "z"]}
    assert label == ("x", "y", "z")


def test_the_merge_is_deterministic_and_ignores_the_order_of_rows_inside_cells():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(8, 2))
    cells = {"p": np.array([0, 1, 2]), "q": np.array([3]), "r": np.array([4, 5, 6, 7])}
    shuffled = {"p": np.array([2, 0, 1]), "q": np.array([3]), "r": np.array([7, 4, 6, 5])}
    a = pstrata.merge_small_cells(cells, X, depth=1)
    b = pstrata.merge_small_cells(shuffled, X, depth=1)
    assert a[1] == b[1]
    assert {k: sorted(v.tolist()) for k, v in a[0].items()} == {k: sorted(v.tolist()) for k, v in b[0].items()}


def test_a_lonely_market_with_no_other_cell_is_refused():
    with pytest.raises(MlsynthConfigError, match="no other stratum"):
        pstrata.merge_small_cells({"x": np.array([0])}, np.zeros((1, 1)), depth=1)


def _nested_cells(draw):
    """Cells under two levels, at least one of one market, over rows 0..n-1, and their rows X."""
    parents = draw(st.integers(1, 3))
    labels, sizes = [], []
    for p in range(parents):
        for c in range(draw(st.integers(1, 3))):
            labels.append((f"R{p}", f"S{p}{c}"))
            sizes.append(draw(st.integers(1, 4)))
    if len(labels) < 2:
        labels.append(("R0", "Sx"))
        sizes.append(draw(st.integers(1, 4)))
    if 1 not in sizes:
        sizes[draw(st.integers(0, len(sizes) - 1))] = 1
    n = sum(sizes)
    X = np.array(draw(st.lists(st.floats(-50, 50, allow_nan=False, width=32), min_size=2 * n, max_size=2 * n)),
                 dtype=float).reshape(n, 2)
    cells, start = {}, 0
    for label, k in zip(labels, sizes):
        cells[label] = np.arange(start, start + k)
        start += k
    return cells, X


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(case=st.composite(_nested_cells)())
def test_property_the_merge_partitions_the_rows_into_cells_that_hold_a_pair(case):
    cells, X = case
    out, merged = pstrata.merge_small_cells(cells, X, depth=2)
    rows = sorted(int(r) for v in out.values() for r in v)
    assert rows == list(range(X.shape[0])), "the merge lost or duplicated a market"
    assert all(v.size >= 2 for v in out.values()), "a cell still cannot hold a pair"
    originals = [lab for labs in merged.values() for lab in labs]
    assert len(originals) == len(set(originals)), "a stratum went into two merged strata"
    for label, labs in merged.items():
        assert label == tuple(labs) and len(labs) >= 2
        assert sorted(int(r) for lab in labs for r in cells[lab]) == sorted(out[label].tolist())
        assert any(cells[lab].size < 2 for lab in labs), "a merge took in no stratum too small to pair"
        assert labs == [lab for lab in cells if lab in labs], "the merged label is not in the strata's order"
    for label in cells:
        if label not in originals:
            np.testing.assert_array_equal(out[label], cells[label])
    assert list(out) == sorted(out, key=lambda k: list(cells).index(k if k in cells else k[0]))


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(case=st.composite(_nested_cells)())
def test_property_one_lonely_market_joins_its_least_costly_nearest_relative(case):
    cells, X = case
    small = [lab for lab, v in cells.items() if v.size < 2]
    if len(small) != 1:
        return
    lonely, = small
    out, merged = pstrata.merge_small_cells(cells, X, depth=2)
    (label, labs), = merged.items()
    partner, = [lab for lab in labs if lab != lonely]
    others = [lab for lab in cells if lab != lonely]
    siblings = [lab for lab in others if lab[0] == lonely[0]]
    pool = siblings or others
    assert partner in pool, "the market left its parent while it had a sibling"
    best = min(pstrata.ward_increase(X, cells[lab], cells[lonely]) for lab in pool)
    assert pstrata.ward_increase(X, cells[partner], cells[lonely]) <= best + 1e-9 * max(1.0, best), \
        "the partner does not raise W least"


# --------------------------------------------------------------------------- the estimator

def test_a_lonely_stratum_is_merged_and_named():
    regions = _one_lonely()
    res = _fit(_label(_panel(9), "region", regions), strata="region", small_strata="merge")
    assert isinstance(res, PangeoResults)
    assert len(res.merged_strata["A"]) == 1
    (label, labs), = res.merged_strata["A"].items()
    assert "island" in labs and len(labs) == 2
    assert res.metadata["merged_strata"] == res.merged_strata
    sizes = res.arm_designs["A"].stratum_sizes
    assert label in sizes and "island" not in sizes and sum(sizes.values()) == 9
    for p in res.arm_designs["A"].pairs:
        members = p.treatment + p.control
        if p.stratum == label:
            assert {regions[u] for u in members} <= set(labs)
        else:
            assert {regions[u] for u in members} == {p.stratum}


def test_the_merged_design_is_the_design_of_the_merged_strata_named_directly():
    regions = _one_lonely()
    df = _label(_panel(9), "region", regions)
    res = _fit(df, strata="region", small_strata="merge")
    (label, labs), = res.merged_strata["A"].items()
    direct = {u: ("+".join(labs) if r in labs else r) for u, r in regions.items()}
    ref = _fit(_label(df, "region2", direct), strata="region2")
    assert _groups(res) == _groups(ref)
    assert _cost(res) == pytest.approx(_cost(ref), rel=1e-12)


@pytest.mark.parametrize("q", [1, 2])
def test_the_merge_sees_the_estimation_window_and_the_objectives_terms(monkeypatch, q):
    seen = {}
    real = pstrata.cost_rows

    def spy(Y, objective, **kw):
        seen.update(shape=Y.shape, objective=objective, **kw)
        return real(Y, objective, **kw)

    monkeypatch.setattr(pstrata, "cost_rows", spy)
    df = _label(_panel(9, T=30), "region", _one_lonely())
    df["pop"] = df["unit"].map({f"A{i}": float(i) for i in range(9)})
    _fit(df, strata="region", small_strata="merge", max_supergeo_size=q, frac_E=0.5, objective="weighted",
         covariates=["pop"], covariate_weights={"pop": 2.0})
    assert seen["shape"] == (9, 15), "the merge read more than the estimation window"
    assert seen["objective"] == "weighted"
    assert seen["weights"] is not None and len(seen["weights"]) == 15
    assert seen["cov"] is not None and seen["cov_weights"].tolist() == [2.0]


def test_on_a_panel_too_short_to_hold_out_the_merge_reads_every_period(monkeypatch):
    seen = {}
    real = pstrata.cost_rows

    def spy(Y, objective, **kw):
        seen["shape"] = Y.shape
        return real(Y, objective, **kw)

    monkeypatch.setattr(pstrata, "cost_rows", spy)
    _fit(_label(_panel(9, T=24), "region", _one_lonely()), strata="region", small_strata="merge", frac_E=0.99)
    assert seen["shape"] == (9, 24)


def test_the_merge_never_crosses_an_arm():
    df = _panel(6, arms=("A", "B"))
    lab = {**{f"A{i}": "north" if i < 5 else "south" for i in range(6)},
           **{f"B{i}": "north" if i < 2 else "south" for i in range(6)}}
    res = _fit(_label(df, "region", lab), strata="region", small_strata="merge")
    assert set(res.merged_strata) == {"A"}
    assert res.arm_designs["B"].stratum_sizes == {"north": 2, "south": 4}
    for arm, d in res.arm_designs.items():
        for p in d.pairs:
            assert {u[0] for u in p.treatment + p.control} == {arm}


def test_automatic_q_designs_the_merged_strata(monkeypatch):
    regions = _one_lonely(9)
    res = _fit(_label(_panel(9), "region", regions), strata="region", small_strata="merge",
               max_supergeo_size=None)
    assert res.metadata.get("q_auto_selected")
    assert len(res.merged_strata["A"]) == 1
    sizes = []
    real = ppipe._q_upper

    def spy(inputs):
        sizes.extend(int(r.size) for c in inputs.cells.values() for r in c.values())
        return real(inputs)

    monkeypatch.setattr(ppipe, "_q_upper", spy)
    _fit(_label(_panel(9), "region", regions), strata="region", small_strata="merge", max_supergeo_size=None)
    assert sizes and min(sizes) >= 2, "Q's upper limit was read before the merge"


def test_min_pairs_is_checked_against_the_merged_strata():
    df = _label(_panel(9), "region", _one_lonely())
    # merged strata of 4 and 5 (or 5 and 4) hold 2 + 2 pairs at Q = 1
    assert _fit(df, strata="region", small_strata="merge", min_pairs=4)
    with pytest.raises(MlsynthConfigError, match="min_pairs"):
        _fit(df, strata="region", small_strata="merge", min_pairs=5)


def test_without_a_lonely_stratum_merge_changes_nothing():
    regions = {f"A{i}": "north" if i < 4 else "south" for i in range(8)}
    df = _label(_panel(8), "region", regions)
    a = _fit(df, strata="region", small_strata="merge")
    b = _fit(df, strata="region")
    assert a.merged_strata == {} and a.metadata["merged_strata"] == {}
    assert _groups(a) == _groups(b)


def test_inputs_record_the_merge_for_run_pangeo_called_directly():
    df = _label(_panel(9), "region", _one_lonely())
    inputs = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", strata=["region"], small_strata="merge")
    assert inputs.cells["A"]["island"].size == 1 and inputs.merged_strata == {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        res = run_pangeo(inputs, max_supergeo_size=1, compute_power=False)
    assert len(res.merged_strata["A"]) == 1
    assert inputs.cells["A"]["island"].size == 1, "the caller's inputs were changed"


# --------------------------------------------------------------------------- refusals

def test_by_default_a_lonely_stratum_is_refused_and_the_merge_is_offered():
    df = _label(_panel(9), "region", _one_lonely())
    with pytest.raises(MlsynthConfigError, match="small_strata='merge'"):
        _fit(df, strata="region")


def test_merge_without_strata_is_refused():
    with pytest.raises(MlsynthConfigError, match="small_strata"):
        _fit(_panel(8), small_strata="merge")


@pytest.mark.parametrize("bad", ["drop", "Merge", None, 1])
def test_an_unknown_small_strata_value_is_refused(bad):
    df = _label(_panel(8), "region", {f"A{i}": "n" if i < 4 else "s" for i in range(8)})
    with pytest.raises(MlsynthConfigError):
        _fit(df, strata="region", small_strata=bad)


def test_setup_refuses_an_unknown_small_strata_value():
    df = _label(_panel(8), "region", {f"A{i}": "n" if i < 4 else "s" for i in range(8)})
    with pytest.raises(ValueError, match="small_strata"):
        prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", strata=["region"], small_strata="drop")


# --------------------------------------------------------------------------- the property, end to end

@st.composite
def _lonely_panels(draw):
    n = draw(st.integers(5, 10))
    k = draw(st.integers(2, 4))
    labels = [f"s{draw(st.integers(0, k - 1))}" for _ in range(n)]
    labels[draw(st.integers(0, n - 1))] = "lonely"
    if labels.count("lonely") == n:
        labels[0] = "s0"
    return n, {f"A{i}": lab for i, lab in enumerate(labels)}, draw(st.integers(0, 3))


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(case=_lonely_panels())
def test_property_the_merged_design_keeps_pairs_inside_merged_strata_and_equals_naming_them(case):
    n, regions, seed = case
    df = _label(_panel(n, seed=seed), "region", regions)
    counts = pd.Series(regions).value_counts()
    res = _fit(df, strata="region", small_strata="merge")
    merged = res.merged_strata.get("A", {})
    assert bool(merged) == bool((counts < 2).any())
    home = {}
    for label, labs in merged.items():
        for lab in labs:
            home[lab] = label
    for u, r in regions.items():
        home.setdefault(r, r)
    for p in res.arm_designs["A"].pairs:
        assert {home[regions[u]] for u in p.treatment + p.control} == {p.stratum}
    direct = {u: "+".join(merged[home[r]]) if home[r] in merged else r for u, r in regions.items()}
    ref = _fit(_label(df, "region2", direct), strata="region2")
    assert _cost(res) == pytest.approx(_cost(ref), rel=1e-12, abs=1e-12)
