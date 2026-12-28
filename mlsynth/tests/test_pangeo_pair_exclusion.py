"""PANGEO's pair exclusion (``exclude_pairs``): some of an arm's pairs are left out of the experiment at design time.

Trimmed Match Design (Chen, Longfils and Remy, arXiv:2105.07060, 2021, section 3) forms the pairs, drops the worst,
and chooses how many to drop by a cross-validated cost-adjusted RMSE. The supergeo study measured both halves of
that (benchmarks/studies/supergeo/exclusion.py and exclusion_cv.py; PANGEO_ROADMAP.md, phase 5) and the bias it
brings when the return varies with market size (hetero_iroas.py). The option is off by default, and with it on:

* the k pairs dropped are either the worst of the full optimal pairing (``"nested"``, Trimmed Match Design's rule)
  or those of the least-cost k-matching, re-paired (``"optimal"``); under the supergeo paper's objective both come
  from the closed form over the sorted totals, and under every other cost from the blossom matcher;
* ``exclude_pairs="cv"`` chooses the count per arm on the held-out window: the designs formed on the estimation
  window, scored by sqrt(sum_k D_k^2) over the kept markets' spend on the held-out window, the fewest dropped
  among ties;
* the count is capped (``max_excluded_share``) and refused when it leaves fewer than ``min_pairs``;
* the result names the pairs dropped, the markets left out, the criterion by count, and the estimand: the
  included markets' spend-weighted return, not the full panel's.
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
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import pairs as ppairs
from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
from mlsynth.utils.pangeo_helpers.structures import PangeoExcludedUnitWarning
from mlsynth.utils.pangeo_helpers.pairs import _check_drop
from mlsynth.utils.pangeo_helpers.pipeline import _check_exclusion_scope


# --- helpers -------------------------------------------------------------------------------------------------------

def _k_matching_cost(W, k):
    """The least cost of k disjoint pairs of the markets of W, by enumeration."""
    n = len(W)
    best = np.inf
    for chosen in itertools.combinations(range(n), 2 * k):
        best = min(best, _perfect(W, chosen))
    return best


def _perfect(W, units):
    units = tuple(units)
    if not units:
        return 0.0
    i, rest = units[0], units[1:]
    return min(W[i][j] + _perfect(W, tuple(u for u in rest if u != j)) for j in rest)


def _candidates(W, idx):
    """Every pair of the markets ``idx`` with its score from W, in the contract of ``solve_pairs``."""
    out = []
    for a, b in itertools.combinations(range(len(idx)), 2):
        out.append({"members": np.array([idx[a], idx[b]]), "score": float(W[a, b]),
                    "side_a": np.array([idx[a]]), "side_b": np.array([idx[b]])})
    return out


def _cost(chosen):
    return float(sum(c["score"] for c in chosen))


def _kept_units(chosen):
    return sorted(int(u) for c in chosen for u in c["members"])


def _sym(rng, n):
    A = rng.uniform(0.0, 10.0, (n, n))
    W = (A + A.T) / 2
    np.fill_diagonal(W, 0.0)
    return W


def _long(Y, S=None, arms=None):
    n, T = Y.shape
    df = pd.DataFrame({"unit": np.repeat([f"u{i:02d}" for i in range(n)], T),
                       "time": np.tile(np.arange(T), n), "sales": Y.ravel(),
                       "arm": np.repeat(["A"] * n if arms is None else list(arms), T)})
    if S is not None:
        df["spend"] = S.ravel()
    return df


def _panel(seed, n, T=20):
    rng = np.random.default_rng(seed)
    return 100 + rng.normal(0, 8, (n, 1)) + rng.normal(0, 1, (n, T)).cumsum(axis=1)


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 1,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = PANGEO(cfg).fit()
    return res, caught


# --- smoke ---------------------------------------------------------------------------------------------------------

def test_a_fixed_count_drops_that_many_pairs_and_names_the_estimand():
    df = _long(_panel(0, 12))
    res, caught = _fit(df, objective="supergeo_total", exclude_pairs=2, max_excluded_share=0.5)
    d = res.arm_designs["A"]
    assert len(d.pairs) == 4 and d.excluded_pairs == 2
    assert len(d.excluded_units) == 4
    out = set(d.excluded_units)
    assert out.isdisjoint(d.treatment_units) and out.isdisjoint(d.control_units)
    assert out.isdisjoint(res.assignment)
    assert "8 included markets" in d.estimand
    msgs = [str(w.message) for w in caught if issubclass(w.category, PangeoExcludedUnitWarning)]
    assert any("2 of 6 pairs" in m and "size" in m for m in msgs)


def test_the_cross_validated_count_is_the_least_held_out_criterion():
    rng = np.random.default_rng(3)
    Y = _panel(3, 16, T=30)
    S = rng.uniform(1.0, 2.0, Y.shape)
    res, _ = _fit(_long(Y, S), objective="supergeo_total", spend_col="spend", exclude_pairs="cv",
                  max_excluded_share=0.5)
    d = res.arm_designs["A"]
    curve = np.asarray(d.exclusion_criterion)
    assert curve.shape == (5,) and np.isfinite(curve).all()
    assert d.excluded_pairs == int(np.argmin(curve))
    assert len(d.pairs) == 8 - d.excluded_pairs


# --- units: the pairs module ---------------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(n=st.integers(2, 9), seed=st.integers(0, 10_000))
def test_no_exclusion_is_the_design_without_the_option(n, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(10, 10 + n)
    z = rng.normal(0, 5, n)
    a = ppairs.solve_pairs(None, idx, totals=z)
    for method in ("nested", "optimal"):
        b = ppairs.solve_pairs(None, idx, totals=z, drop_pairs=0, method=method)
        assert [list(c["members"]) for c in a[0]] == [list(c["members"]) for c in b[0]]
        assert a[1]["excluded_units"] == b[1]["excluded_units"]
    W = _sym(rng, n)
    c = ppairs.solve_pairs(_candidates(W, idx), idx)
    d = ppairs.solve_pairs(_candidates(W, idx), idx, drop_pairs=0, method="optimal")
    assert _cost(c[0]) == _cost(d[0]) and c[1]["excluded_units"] == d[1]["excluded_units"]


@settings(max_examples=40, deadline=None)
@given(n=st.integers(2, 9), seed=st.integers(0, 10_000), data=st.data())
def test_optimal_exclusion_keeps_the_least_cost_k_matching(n, seed, data):
    """Re-paired after dropping, the k pairs kept cost the least of every k-matching, in closed form and by the
    matcher."""
    rng = np.random.default_rng(seed)
    drop = data.draw(st.integers(0, n // 2 - 1))
    kept = n // 2 - drop
    idx = np.arange(n)
    z = rng.normal(0, 5, n)
    Wz = (z[:, None] - z[None, :]) ** 2
    chosen, diag = ppairs.solve_pairs(None, idx, totals=z, drop_pairs=drop, method="optimal")
    assert len(chosen) == kept
    assert _cost(chosen) == pytest.approx(_k_matching_cost(Wz, kept), rel=1e-9, abs=1e-9)
    W = _sym(rng, n)
    chosen, diag = ppairs.solve_pairs(_candidates(W, idx), idx, drop_pairs=drop, method="optimal")
    assert len(chosen) == kept
    assert _cost(chosen) == pytest.approx(_k_matching_cost(W, kept), rel=1e-9, abs=1e-9)
    assert diag["certificate_violation"] <= diag["certificate_tolerance"]


@settings(max_examples=40, deadline=None)
@given(n=st.integers(2, 10), seed=st.integers(0, 10_000), data=st.data())
def test_nested_exclusion_keeps_the_cheapest_pairs_of_the_full_pairing(n, seed, data):
    rng = np.random.default_rng(seed)
    drop = data.draw(st.integers(0, n // 2 - 1))
    idx = np.arange(n)
    for kind in ("closed", "matcher"):
        if kind == "closed":
            z = rng.normal(0, 5, n)
            full, _ = ppairs.solve_pairs(None, idx, totals=z)
            got, _ = ppairs.solve_pairs(None, idx, totals=z, drop_pairs=drop, method="nested")
        else:
            cand = _candidates(_sym(rng, n), idx)
            full, _ = ppairs.solve_pairs(cand, idx)
            got, _ = ppairs.solve_pairs(cand, idx, drop_pairs=drop, method="nested")
        full_set = {tuple(sorted(map(int, c["members"]))) for c in full}
        got_set = {tuple(sorted(map(int, c["members"]))) for c in got}
        assert got_set <= full_set and len(got_set) == len(full_set) - drop
        dropped = [c["score"] for c in full if tuple(sorted(map(int, c["members"]))) not in got_set]
        assert not dropped or min(dropped) >= max(c["score"] for c in got)


@settings(max_examples=40, deadline=None)
@given(n=st.integers(2, 11), seed=st.integers(0, 10_000), data=st.data())
def test_the_closed_form_and_the_matcher_agree_on_the_paper_objective(n, seed, data):
    rng = np.random.default_rng(seed)
    drop = data.draw(st.integers(0, n // 2 - 1))
    idx = np.arange(n)
    z = rng.normal(0, 5, n)
    Wz = (z[:, None] - z[None, :]) ** 2
    for method in ("optimal", "nested"):
        a, _ = ppairs.solve_pairs(None, idx, totals=z, drop_pairs=drop, method=method)
        b, _ = ppairs.solve_pairs(_candidates(Wz, idx), idx, drop_pairs=drop, method=method)
        assert _cost(a) == pytest.approx(_cost(b), rel=1e-9, abs=1e-9)


@settings(max_examples=40, deadline=None)
@given(n=st.integers(2, 11), seed=st.integers(0, 10_000), data=st.data())
def test_the_markets_left_out_are_every_market_in_no_kept_pair(n, seed, data):
    rng = np.random.default_rng(seed)
    drop = data.draw(st.integers(0, n // 2 - 1))
    idx = np.arange(100, 100 + n)
    for method in ("optimal", "nested"):
        chosen, diag = ppairs.solve_pairs(None, idx, totals=rng.normal(0, 5, n), drop_pairs=drop, method=method)
        kept = _kept_units(chosen)
        assert sorted(diag["excluded_units"]) == sorted(set(map(int, idx)) - set(kept))
        assert len(diag["excluded_units"]) == n - 2 * (n // 2 - drop)
        assert diag["drop_pairs"] == drop and diag["exclusion_method"] == method


def test_the_family_holds_every_count_up_to_the_cap():
    rng = np.random.default_rng(1)
    idx = np.arange(12)
    z = rng.normal(0, 5, 12)
    fam = ppairs.pair_family(None, idx, totals=z, max_drop=3, method="optimal")
    assert [len(c) for c, _ in fam] == [6, 5, 4, 3]
    for k, (c, _) in enumerate(fam):
        one, _ = ppairs.solve_pairs(None, idx, totals=z, drop_pairs=k, method="optimal")
        assert _cost(c) == pytest.approx(_cost(one))


def test_the_criterion_is_the_root_sum_of_squared_differences_over_kept_spend():
    chosen = [{"members": np.array([0, 1]), "side_a": np.array([0]), "side_b": np.array([1])},
              {"members": np.array([2, 3]), "side_a": np.array([2]), "side_b": np.array([3])}]
    y = np.array([5.0, 2.0, 1.0, 5.0, 100.0])
    s = np.array([1.0, 1.0, 2.0, 0.0, 50.0])
    assert ppairs.holdout_criterion(chosen, y, s) == pytest.approx(np.sqrt(9.0 + 16.0) / 4.0)
    assert ppairs.holdout_criterion(chosen, y, np.zeros(5)) == np.inf


def test_the_count_chosen_is_the_least_criterion_and_the_fewest_among_ties():
    assert ppairs.choose_drop([3.0, 2.0, 2.0, 5.0]) == 1
    assert ppairs.choose_drop([np.inf, 4.0, np.inf]) == 1
    with pytest.raises(MlsynthDataError, match="no count"):
        ppairs.choose_drop([np.inf, np.inf])


@pytest.mark.parametrize("n, min_pairs, share, expected", [
    (12, 1, 0.25, 1), (12, 1, 0.5, 3), (12, 5, 0.5, 1), (12, 6, 0.5, 0), (13, 1, 0.5, 3), (200, 1, 0.25, 25)])
def test_the_cap_is_the_share_of_pairs_and_keeps_min_pairs(n, min_pairs, share, expected):
    assert ppairs.exclusion_cap(n, min_pairs, share) == expected


# --- edges ---------------------------------------------------------------------------------------------------------

def test_a_single_pair_cannot_drop_any():
    with pytest.raises(MlsynthConfigError, match="every pair"):
        ppairs.solve_pairs(None, np.arange(2), totals=np.array([1.0, 2.0]), drop_pairs=1)


def test_an_odd_arm_leaves_one_more_market_out():
    z = np.array([0.0, 0.1, 5.0, 5.2, 9.0, 30.0, 9.1])
    chosen, diag = ppairs.solve_pairs(None, np.arange(7), totals=z, drop_pairs=1, method="optimal")
    assert len(chosen) == 2 and len(diag["excluded_units"]) == 3
    assert 5 in diag["excluded_units"]


def test_the_default_leaves_the_design_unchanged():
    df = _long(_panel(5, 10))
    a, _ = _fit(df, objective="supergeo_total")
    b, _ = _fit(df, objective="supergeo_total", exclude_pairs=0)
    da, db = a.arm_designs["A"], b.arm_designs["A"]
    assert [p.treatment + p.control for p in da.pairs] == [p.treatment + p.control for p in db.pairs]
    assert da.excluded_pairs == 0 and da.exclusion_criterion == [] and da.estimand is None
    assert PANGEOConfig.model_fields["exclude_pairs"].default == 0


def test_a_fixed_count_reports_the_held_out_curve_when_spend_is_given():
    rng = np.random.default_rng(4)
    Y = _panel(4, 12, T=30)
    res, _ = _fit(_long(Y, rng.uniform(1, 2, Y.shape)), spend_col="spend", exclude_pairs=1,
                  max_excluded_share=0.5)
    d = res.arm_designs["A"]
    assert d.excluded_pairs == 1 and len(d.exclusion_criterion) == 4


def test_the_trajectory_objective_excludes_through_the_matcher():
    res, _ = _fit(_long(_panel(6, 10)), objective="ss_res", exclude_pairs=1, exclusion_method="optimal",
                  max_excluded_share=0.5)
    d = res.arm_designs["A"]
    assert len(d.pairs) == 4 and d.excluded_pairs == 1


# --- failures ------------------------------------------------------------------------------------------------------

def _cfg(**kw):
    cfg = {"df": _long(_panel(0, 8)), "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
           "max_supergeo_size": 1}
    cfg.update(kw)
    return cfg


@pytest.mark.parametrize("bad", [-1, True, 1.5, "all", None])
def test_the_count_is_a_non_negative_integer_or_cv(bad):
    with pytest.raises(MlsynthConfigError, match="exclude_pairs"):
        PANGEO(_cfg(exclude_pairs=bad))


@pytest.mark.parametrize("share", [0.0, 1.0, -0.2, 1.5, float("nan")])
def test_the_cap_is_a_share_strictly_between_zero_and_one(share):
    with pytest.raises(MlsynthConfigError, match="max_excluded_share"):
        PANGEO(_cfg(exclude_pairs=1, max_excluded_share=share))


@pytest.mark.parametrize("extra, match", [
    ({"max_supergeo_size": None}, "max_supergeo_size=1"),
    ({"max_supergeo_size": 2}, "max_supergeo_size=1"),
    ({"mip_backend": "cvxpy"}, "mip_backend"),
    ({"strata": "arm"}, "strata"),
    ({"spend_col": "sales2", "max_pair_spend_gap": 0.3}, "max_pair_spend_gap"),
])
def test_exclusion_is_refused_where_it_is_not_built(extra, match):
    cfg = _cfg(exclude_pairs=1, **extra)
    if "spend_col" in extra:
        cfg["df"] = cfg["df"].assign(sales2=1.0)
    with pytest.raises(MlsynthConfigError, match=match):
        PANGEO(cfg)


def test_exclusion_with_separate_halves_is_refused():
    names = [f"u{i:02d}" for i in range(8)]
    adj = pd.DataFrame(0.0, index=names, columns=names)
    with pytest.raises(MlsynthConfigError, match="separate_halves"):
        PANGEO(_cfg(exclude_pairs=1, adjacency=adj, separate_halves=True))


def test_the_cross_validated_count_needs_spend():
    with pytest.raises(MlsynthConfigError, match="spend_col"):
        PANGEO(_cfg(exclude_pairs="cv"))


def test_the_settings_need_the_option():
    with pytest.raises(MlsynthConfigError, match="exclude_pairs"):
        PANGEO(_cfg(exclusion_method="optimal"))
    with pytest.raises(MlsynthConfigError, match="exclude_pairs"):
        PANGEO(_cfg(max_excluded_share=0.4))


def test_a_count_past_the_cap_is_refused_at_fit():
    with pytest.raises(MlsynthConfigError, match="max_excluded_share"):
        _fit(_long(_panel(0, 12)), exclude_pairs=3, max_excluded_share=0.25)


def test_the_cross_validated_count_needs_a_held_out_window():
    rng = np.random.default_rng(0)
    Y = _panel(0, 8, T=4)
    with pytest.raises(MlsynthDataError, match="held-out"):
        _fit(_long(Y, rng.uniform(1, 2, Y.shape)), spend_col="spend", exclude_pairs="cv", max_excluded_share=0.5)


def test_no_held_out_spend_is_reported():
    Y = _panel(0, 8, T=30)
    with pytest.raises(MlsynthDataError, match="no count"):
        _fit(_long(Y, np.zeros_like(Y)), spend_col="spend", exclude_pairs="cv", max_excluded_share=0.5)


# --- failures for direct callers of the helpers (the config refuses these first) ------------------------------------

@pytest.mark.parametrize("drop", [-1, True, 1.5, "2"])
def test_solve_pairs_refuses_a_count_that_is_not_a_non_negative_integer(drop):
    with pytest.raises(MlsynthConfigError, match="non-negative integer"):
        _check_drop(8, drop, 1, "nested")


def test_solve_pairs_refuses_an_unknown_method():
    with pytest.raises(MlsynthConfigError, match="exclusion method"):
        _check_drop(8, 1, 1, "greedy")


class _Inputs:
    def __init__(self, cells=None, shape=(6, 5)):
        self.cells = cells or []
        self.Y = np.zeros(shape)


@pytest.mark.parametrize("kw, match", [
    (dict(max_supergeo_size=2), "max_supergeo_size=1"),
    (dict(mip_backend="cvxpy"), "mip_backend"),
    (dict(inputs=_Inputs(cells=[("a",)])), "strata"),
    (dict(borders=np.zeros((6, 6))), "separate_halves"),
    (dict(spend_gap=1.0), "max_pair_spend_gap"),
    (dict(exclude_pairs="cv"), "needs the spend"),
])
def test_run_pangeo_refuses_exclusion_outside_its_scope(kw, match):
    args = dict(inputs=_Inputs(), max_supergeo_size=1, mip_backend="auto", borders=None, spend_gap=None,
                exclusion_spend=None, exclude_pairs=1)
    args.update(kw)
    with pytest.raises(MlsynthConfigError, match=match):
        _check_exclusion_scope(**args)


def test_run_pangeo_refuses_spend_of_the_wrong_shape():
    with pytest.raises(MlsynthDataError, match="shape"):
        _check_exclusion_scope(_Inputs(), 1, "auto", None, None, np.zeros((6, 4)), 1)


def test_solve_pairs_refuses_a_count_that_leaves_fewer_than_min_pairs():
    with pytest.raises(MlsynthConfigError, match="fewer than min_pairs=2"):
        _check_drop(8, 3, 2, "nested")


# --- the rules the mutation run asked for ---------------------------------------------------------------------------

def test_the_dynamic_program_keeps_the_earlier_pair_on_a_tie():
    # every neighbour pair of 0, 1, 2, 3 costs 1: a strict improvement is needed to pair, so the first is kept
    assert ppairs._sorted_k_pairs(np.array([0.0, 1.0, 2.0, 3.0]), [1]) == [[(0, 1)]]


def _all_pairs(n, score):
    return [{"members": np.array([a, b]), "score": float(score), "side_a": np.array([a]), "side_b": np.array([b])}
            for a, b in itertools.combinations(range(n), 2)]


def test_the_matcher_keeps_the_count_asked_when_scores_are_negative():
    # with every pair saving 1, an unpriced dummy-dummy pair would let the matcher keep a third pair
    (chosen, diag), = ppairs.pair_family(_all_pairs(6, -1.0), np.arange(6), drops=[1], method="optimal")
    assert len(chosen) == 2 and len(diag["excluded_units"]) == 2


def test_the_criterion_is_undefined_below_the_spend_tolerance():
    chosen = [{"members": np.array([0, 1]), "side_a": np.array([0]), "side_b": np.array([1])}]
    y = np.array([3.0, 1.0])
    assert ppairs.holdout_criterion(chosen, y, np.array([1e-12, 0.0])) == float("inf")
    assert ppairs.holdout_criterion(chosen, y, np.array([1.0, 1.0])) == pytest.approx(1.0)


def test_the_curve_is_scored_on_the_held_out_window_and_its_spend():
    rng = np.random.default_rng(11)
    Y = _panel(11, 12, T=30)
    S = rng.uniform(0.5, 3.0, Y.shape)
    res, _ = _fit(_long(Y, S), objective="supergeo_total", spend_col="spend", exclude_pairs=1,
                  max_excluded_share=0.5, exclusion_method="optimal")
    d, judged = res.arm_designs["A"], res.held_out_designs["A"]      # the curve is the judged design's
    assert res.metadata["solver_diagnostics"]["A"]["exclusion_method"] == "optimal"
    b = np.arange(res.validation.n_estimation, Y.shape[1])
    assert res.validation.n_holdout == b.size > 0
    row = {f"u{i:02d}": i for i in range(Y.shape[0])}
    y, s = Y[:, b].sum(axis=1), S[:, b].sum(axis=1)
    chosen = [{"members": np.array([row[u] for u in p.treatment + p.control]),
               "side_a": np.array([row[u] for u in p.treatment]),
               "side_b": np.array([row[u] for u in p.control])} for p in judged.pairs]
    assert d.exclusion_criterion[1] == pytest.approx(ppairs.holdout_criterion(chosen, y, s), rel=1e-12)


def test_run_pangeo_checks_its_own_scope():
    from mlsynth.utils.pangeo_helpers.pipeline import run_pangeo
    from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs
    inp = prepare_pangeo_inputs(_long(_panel(0, 12)), "sales", "arm", "unit", "time")
    with pytest.raises(MlsynthConfigError, match="max_supergeo_size=1"):
        run_pangeo(inp, max_supergeo_size=2, compute_power=False, exclude_pairs=1)
