"""PANGEO's go-dark budget limits: ``budget_cap``, ``budget_floor`` and ``max_cut_sd``, each on one arm's cut.

Pair k's halves spend S_k+ and S_k- over the design window (``spend_col``'s pre-period rows), and its coin treats
one of them, so a go-dark cuts B(A) = sum_k S_k(A_k). Over every assignment the cut ranges over
[sum_k min(S_k+, S_k-), sum_k max(S_k+, S_k-)] and has standard deviation sqrt(sum_k g_k^2) / 2, g_k = S_k+ - S_k-.
Each limit is one linear row over the columns (group, split) of the exact-cover program:

    budget_cap   sum_k max(S_k+, S_k-) x_k <= cap
    budget_floor sum_k min(S_k+, S_k-) x_k >= floor
    max_cut_sd   sum_k g_k^2 x_k <= 4 max_cut_sd^2

A design that is optimal without the limits and meets them is optimal with them, so the design is solved without
them first and kept when it meets them; only one that breaks a limit is re-solved through the exact-cover program
with the rows. The oracle is brute force: every partition of the arm into groups, every split of each group.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import budget
from mlsynth.utils.pangeo_helpers import mip as pmip
from mlsynth.utils.pangeo_helpers import pipeline
from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs
from mlsynth.utils.pangeo_helpers.parallelism import best_split, score_split
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import (
    BudgetLimitsReport,
    PangeoExcludedUnitWarning,
    PangeoHeuristicFallbackWarning,
    PangeoNoDesignError,
)

L = budget.BudgetLimits


# --------------------------------------------------------------------------- the limits

@pytest.mark.parametrize("kw", [dict(cap=-1.0), dict(floor=-0.5), dict(max_sd=-2.0), dict(cap=float("nan")),
                                dict(floor=float("inf")), dict(max_sd=float("nan")), dict(cap=1.0, floor=2.0)])
def test_limits_out_of_their_domain_are_refused(kw):
    with pytest.raises(ValueError):
        L(**kw)


def test_no_limit_is_inactive_and_any_limit_is_active():
    assert not L().active
    assert L(cap=1.0).active and L(floor=0.0).active and L(max_sd=0.0).active


def test_the_cut_of_a_design_by_hand():
    spend = np.array([5.0, 1.0, 2.0, 2.0, 4.0])
    chosen = [{"side_a": [0], "side_b": [1]}, {"side_a": [2, 3], "side_b": [4]}]
    most, least, sd = budget.design_cut(chosen, spend)
    assert (most, least) == (5.0 + 4.0, 1.0 + 4.0)               # pair 2's halves spend 4 and 4
    assert sd == pytest.approx(math.hypot(4.0, 0.0) / 2.0)


def test_each_limit_is_broken_by_hand():
    spend = np.array([5.0, 1.0, 3.0, 3.0])
    chosen = [{"side_a": [0], "side_b": [1]}, {"side_a": [2], "side_b": [3]}]   # most 8, least 4, sd 2
    assert budget.broken_limits(chosen, spend, L(cap=8.0, floor=4.0, max_sd=2.0)) == ()
    assert budget.broken_limits(chosen, spend, L(cap=7.9)) == ("budget_cap",)
    assert budget.broken_limits(chosen, spend, L(floor=4.1)) == ("budget_floor",)
    assert budget.broken_limits(chosen, spend, L(max_sd=1.9)) == ("max_cut_sd",)
    assert budget.broken_limits(chosen, spend, L(cap=7.0, floor=7.0, max_sd=0.0)) == (
        "budget_cap", "budget_floor", "max_cut_sd")


def test_a_cap_below_half_the_spend_is_refused_naming_the_value_it_needs():
    spend = np.array([1.0, 2.0, 3.0, 4.0])
    budget.check_reachable(spend, L(cap=5.0, floor=5.0), leave_one_out=False, where="arm 'A'")   # S / 2 = 5
    with pytest.raises(MlsynthConfigError, match=r"budget_cap.*arm 'A'.*at least 5"):
        budget.check_reachable(spend, L(cap=4.99), leave_one_out=False, where="arm 'A'")
    with pytest.raises(MlsynthConfigError, match=r"budget_floor.*at most 5"):
        budget.check_reachable(spend, L(floor=5.01), leave_one_out=False, where="arm 'A'")


def test_an_odd_arm_of_pairs_leaves_out_the_market_that_lowers_the_cut_most():
    spend = np.array([1.0, 2.0, 3.0, 4.0, 10.0])                   # S = 20
    budget.check_reachable(spend, L(cap=5.0), leave_one_out=True, where="arm 'A'")      # (20 - 10) / 2
    with pytest.raises(MlsynthConfigError, match=r"at least 5"):
        budget.check_reachable(spend, L(cap=4.9), leave_one_out=True, where="arm 'A'")
    budget.check_reachable(spend, L(floor=9.5), leave_one_out=True, where="arm 'A'")    # (20 - 1) / 2
    with pytest.raises(MlsynthConfigError, match=r"at most 9.5"):
        budget.check_reachable(spend, L(floor=9.6), leave_one_out=True, where="arm 'A'")


# --------------------------------------------------------------------------- one split's score

@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(2, 6), st.integers(1, 3), st.integers(0, 10 ** 6),
       st.sampled_from(["ss_res", "r2", "weighted", "supergeo_total"]))
def test_the_best_split_is_the_least_score_over_the_splits(m, Q, seed, objective):
    if m > 2 * Q:
        return
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(m, 9)).cumsum(axis=1)
    w = rng.uniform(0.5, 2.0, 9) if objective == "weighted" else None
    members = np.arange(m)
    s, _, _ = best_split(members, Y, Q, objective=objective, weights=w)
    scores = [score_split(Y, A, B, objective=objective, weights=w) for A, B in _splits(list(members), Q)]
    assert s == min(scores)


# --------------------------------------------------------------------------- brute force

def _splits(group, Q):
    """Every split of ``group`` into halves of 1 to Q markets, the first market in half A."""
    first, rest = group[0], group[1:]
    for k in range(0, len(rest) + 1):
        for combo in itertools.combinations(rest, k):
            A = [first, *combo]
            B = [u for u in rest if u not in combo]
            if 1 <= len(A) <= Q and 1 <= len(B) <= Q:
                yield A, B


def _designs(units, Q, leave_one_out):
    """Every design of ``units``: groups of 2 to 2Q markets, each with a split, and with ``leave_one_out`` one
    market in no group."""
    if not units:
        yield []
        return
    first, rest = units[0], units[1:]
    if leave_one_out:
        for d in _designs(rest, Q, False):
            yield d
    for size in range(1, 2 * Q):
        for combo in itertools.combinations(rest, size):
            left = [u for u in rest if u not in combo]
            for A, B in _splits([first, *combo], Q):
                for d in _designs(left, Q, leave_one_out):
                    yield [(A, B)] + d


def _halves_spend(spend, A, B):
    return math.fsum(spend[u] for u in A), math.fsum(spend[u] for u in B)


def _meets(design, spend, lim, rtol=1e-9):
    hs = [_halves_spend(spend, A, B) for A, B in design]
    most = math.fsum(max(h) for h in hs)
    least = math.fsum(min(h) for h in hs)
    sd = math.hypot(*(a - b for a, b in hs)) / 2.0
    tol = rtol * max(1.0, math.fsum(spend))
    return ((lim.cap is None or most <= lim.cap + tol) and (lim.floor is None or least >= lim.floor - tol)
            and (lim.max_sd is None or sd <= lim.max_sd + tol))


def _optimum(Y, Q, spend, lim, objective, min_pairs=1):
    n = Y.shape[0]
    best = None
    for d in _designs(list(range(n)), Q, Q == 1 and n % 2 == 1):
        if len(d) < min_pairs or not _meets(d, spend, lim):
            continue
        c = math.fsum(score_split(Y, A, B, objective=objective) for A, B in d)
        best = c if best is None else min(best, c)
    return best


@st.composite
def _cases(draw, n_max=8):
    Q = draw(st.integers(1, 2))
    n = draw(st.integers(2, n_max if Q == 1 else 6))
    seed = draw(st.integers(0, 10 ** 6))
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 8)).cumsum(axis=1) + rng.normal(size=(n, 1)) * 3.0
    spend = rng.uniform(1.0, 20.0, n).round(2)
    S = math.fsum(spend)
    which = draw(st.sampled_from(["cap", "floor", "sd", "all"]))
    u = draw(st.floats(0.0, 1.0))
    lim = {"cap": L(cap=S * (0.5 + 0.2 * u)), "floor": L(floor=S * (0.3 + 0.2 * u)),
           "sd": L(max_sd=S * 0.15 * u),
           "all": L(cap=S * (0.5 + 0.2 * u), floor=S * (0.3 + 0.2 * u), max_sd=S * 0.2 * u)}[which]
    objective = draw(st.sampled_from(["ss_res", "supergeo_total"]))
    return Y, Q, spend, lim, objective


def _solve(Y, Q, spend, lim, objective, **kw):
    n = Y.shape[0]
    return budget.design_within_limits(np.arange(n), Y, Q, spend, lim, objective=objective, **kw)


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_cases())
def test_the_design_within_the_limits_is_the_cheapest_that_meets_them(case):
    Y, Q, spend, lim, objective = case
    best = _optimum(Y, Q, spend, lim, objective)
    if best is None:
        with pytest.raises(PangeoNoDesignError):
            _solve(Y, Q, spend, lim, objective)
        return
    chosen, diag = _solve(Y, Q, spend, lim, objective)
    design = [(list(c["side_a"]), list(c["side_b"])) for c in chosen]
    assert _meets(design, spend, lim)
    assert math.fsum(c["score"] for c in chosen) == pytest.approx(best, rel=1e-9, abs=1e-9)
    assert diag["objective_value"] == pytest.approx(best, rel=1e-9, abs=1e-9)
    covered = sorted(int(u) for c in chosen for u in c["members"]) + sorted(diag["excluded_units"])
    assert sorted(covered) == list(range(Y.shape[0]))


def test_twelve_markets_of_pairs_against_every_matching():
    rng = np.random.default_rng(7)
    Y = rng.normal(size=(12, 8)).cumsum(axis=1)
    spend = rng.uniform(1.0, 20.0, 12).round(2)
    S = math.fsum(spend)
    for lim in (L(cap=0.55 * S), L(floor=0.45 * S), L(max_sd=0.05 * S), L(cap=0.6 * S, max_sd=0.1 * S)):
        best = _optimum(Y, 1, spend, lim, "ss_res")
        chosen, _ = _solve(Y, 1, spend, lim, "ss_res")
        assert math.fsum(c["score"] for c in chosen) == pytest.approx(best, rel=1e-9)


def test_min_pairs_counts_groups_not_the_market_left_out():
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(5, 8)).cumsum(axis=1)
    spend = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    chosen, diag = _solve(Y, 2, spend, L(cap=100.0), "ss_res", min_pairs=2)
    assert len(chosen) == 2
    with pytest.raises(PangeoNoDesignError):
        _solve(Y, 2, spend, L(cap=100.0), "ss_res", min_pairs=3)


def test_min_pairs_on_an_odd_arm_of_pairs_does_not_count_the_market_left_out():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(5, 8)).cumsum(axis=1)
    spend = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    chosen, diag = _solve(Y, 1, spend, L(cap=100.0), "ss_res", min_pairs=2)
    assert len(chosen) == 2 and len(diag["excluded_units"]) == 1
    with pytest.raises(PangeoNoDesignError):
        _solve(Y, 1, spend, L(cap=100.0), "ss_res", min_pairs=3)


def test_no_design_meets_a_spread_of_zero_when_no_split_spends_alike():
    Y = np.random.default_rng(0).normal(size=(4, 8))
    spend = np.array([1.0, 2.0, 4.0, 8.0])
    with pytest.raises(PangeoNoDesignError, match="max_cut_sd"):
        _solve(Y, 1, spend, L(max_sd=0.0), "ss_res")


def test_the_columns_keep_every_split_no_other_split_of_its_group_beats_on_cost_and_gap():
    rng = np.random.default_rng(4)
    Y = rng.normal(size=(6, 8)).cumsum(axis=1)
    spend = rng.uniform(1.0, 20.0, 6)
    cols = budget.split_columns(np.arange(6), Y, 2, spend)
    by_group = {}
    for c in cols:
        by_group.setdefault(tuple(sorted(int(u) for u in c["members"])), []).append(c)
    for g, cs in by_group.items():
        allsplits = [(score_split(Y, A, B), abs(math.fsum(spend[A]) - math.fsum(spend[B])))
                     for A, B in _splits(list(g), 2)]
        kept = {(c["score"], abs(math.fsum(spend[c["side_a"]]) - math.fsum(spend[c["side_b"]]))) for c in cs}
        for s, gap in allsplits:                       # every split is kept or beaten on both
            assert (s, gap) in kept or any(ks <= s and kg <= gap for ks, kg in kept)
        for ks, kg in kept:                            # no kept split is beaten on both by another kept one
            assert not any((s2, g2) != (ks, kg) and s2 <= ks and g2 <= kg for s2, g2 in kept)


def test_the_columns_respect_borders_and_the_gap_per_pair():
    rng = np.random.default_rng(5)
    Y = rng.normal(size=(5, 8)).cumsum(axis=1)
    spend = np.array([1.0, 1.05, 3.0, 3.1, 9.0])
    B = np.zeros((5, 5), bool)
    B[0, 2] = B[2, 0] = True
    cols = budget.split_columns(np.arange(5), Y, 2, spend, borders=B, spend_gap=(spend, 0.1))
    for c in cols:
        A, Bh = list(c["side_a"]), list(c["side_b"])
        assert not any(B[a, b] for a in A for b in Bh)
        sa, sb = math.fsum(spend[A]), math.fsum(spend[Bh])
        assert abs(sa - sb) <= 0.1 * (sa + sb) + 1e-12


@pytest.mark.parametrize("backend", [
    pytest.param("highspy", marks=pytest.mark.skipif(not pmip._highspy_available(), reason="highspy is not installed")),
    "cvxpy", "mlsynth",
])
def test_the_backends_honor_a_row(backend):
    cands = [{"members": np.array([0, 1]), "score": 1.0, "side_a": np.array([0]), "side_b": np.array([1])},
             {"members": np.array([2, 3]), "score": 1.0, "side_a": np.array([2]), "side_b": np.array([3])},
             {"members": np.array([0, 2]), "score": 2.0, "side_a": np.array([0]), "side_b": np.array([2])},
             {"members": np.array([1, 3]), "score": 2.0, "side_a": np.array([1]), "side_b": np.array([3])}]
    free = pmip.solve_partition(cands, np.arange(4), backend=backend)
    assert sorted(tuple(c["members"]) for c in free) == [(0, 1), (2, 3)]
    rows = [(np.array([1.0, 1.0, 0.0, 0.0]), 1.0)]     # at most one of the cheap pairs
    held = pmip.solve_partition(cands, np.arange(4), backend=backend, rows=rows)
    assert sorted(tuple(c["members"]) for c in held) == [(0, 2), (1, 3)]
    with pytest.raises(pmip.MipInfeasibleError):
        pmip.solve_partition(cands, np.arange(4), backend=backend, rows=rows + [(np.array([0, 0, 1.0, 1.0]), 1.0)])


@pytest.mark.parametrize("row", [(np.ones(3), 1.0), (np.array([1.0, np.nan, 0.0, 0.0]), 1.0),
                                 (np.ones(4), float("inf"))])
def test_a_row_of_the_wrong_length_or_not_finite_is_refused(row):
    cands = [{"members": np.array([0, 1]), "score": 1.0, "side_a": np.array([0]), "side_b": np.array([1])}] * 4
    with pytest.raises(MlsynthConfigError, match="row"):
        pmip.solve_partition(cands, np.arange(2), rows=[row])


def test_a_row_of_zeros_with_a_bound_of_zero_holds_every_design():
    cands = [{"members": np.array([0, 1]), "score": 1.0, "side_a": np.array([0]), "side_b": np.array([1])}]
    assert len(pmip.solve_partition(cands, np.arange(2), rows=[(np.zeros(1), 0.0)])) == 1


def test_an_arm_with_no_markets_is_reachable():
    budget.check_reachable([], L(cap=0.0, floor=0.0), leave_one_out=False, where="arm 'A'")


# --------------------------------------------------------------------------- the estimator

def _panel(n, T=20, seed=0, arms=("A",)):
    d = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)
    rng = np.random.default_rng(seed + 11)
    level = {u: float(rng.uniform(1.0, 50.0)) for u in d["unit"].unique()}
    d["spend"] = d["unit"].map(level).astype(float)
    return d


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False, "spend_col": "spend"}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        warnings.simplefilter("ignore", PangeoHeuristicFallbackWarning)
        return PANGEO(cfg).fit()


def _halves(res):
    return {arm: sorted(tuple(sorted((tuple(sorted(p.treatment)), tuple(sorted(p.control))))) for p in d.pairs)
            for arm, d in res.arm_designs.items()}


@pytest.mark.parametrize("Q", [1, 2])
def test_smoke_a_cap_the_plain_design_breaks_is_met(Q):
    df = _panel(10, seed=1)
    plain = _fit(df, max_supergeo_size=Q)
    rep = plain.spend_balance.arms["A"]
    cap = (rep.total / 2.0 + rep.most) / 2.0
    res = _fit(df, max_supergeo_size=Q, budget_cap=cap)
    assert res.spend_balance.arms["A"].most <= cap * (1 + 1e-9)
    report = res.budget_limits["A"]
    assert isinstance(report, BudgetLimitsReport)
    assert report.binding == ("budget_cap",)
    assert report.cost >= report.cost_unconstrained
    assert report.most == pytest.approx(res.spend_balance.arms["A"].most)
    assert report.budget_cap == cap and report.budget_floor is None and report.max_cut_sd is None


@pytest.mark.parametrize("Q", [1, 2])
def test_a_design_that_meets_the_limits_is_kept_unchanged(Q):
    df = _panel(10, seed=2)
    plain = _fit(df, max_supergeo_size=Q)
    rep = plain.spend_balance.arms["A"]
    res = _fit(df, max_supergeo_size=Q, budget_cap=rep.most, budget_floor=rep.least, max_cut_sd=rep.sd)
    assert _halves(res) == _halves(plain)
    assert res.budget_limits["A"].binding == ()
    assert res.metadata["solver_diagnostics"]["A"].get("path") != "budget_mip"     # never re-solved
    assert res.budget_limits["A"].cost == res.budget_limits["A"].cost_unconstrained


def test_a_floor_and_a_spread_the_plain_design_breaks_are_met():
    df = _panel(10, seed=3)
    rep = _fit(df).spend_balance.arms["A"]
    floor = (rep.least + rep.total / 2.0) / 2.0
    res = _fit(df, budget_floor=floor)
    assert res.spend_balance.arms["A"].least >= floor * (1 - 1e-9)
    assert res.budget_limits["A"].binding == ("budget_floor",)
    res = _fit(df, max_cut_sd=rep.sd / 2.0)
    assert res.spend_balance.arms["A"].sd <= rep.sd / 2.0 * (1 + 1e-9)
    assert res.budget_limits["A"].binding == ("max_cut_sd",)


def test_an_odd_arm_of_pairs_under_the_closed_form_objective_meets_a_cap():
    df = _panel(9, seed=4)
    plain = _fit(df, max_supergeo_size=1, objective="supergeo_total")
    rep = plain.spend_balance.arms["A"]
    cap = (rep.total / 2.0 + rep.most) / 2.0
    res = _fit(df, max_supergeo_size=1, objective="supergeo_total", budget_cap=cap)
    assert res.spend_balance.arms["A"].most <= cap * (1 + 1e-9)
    assert len(res.excluded_units) == 1


def test_each_arm_is_held_to_the_limits_on_its_own():
    df = _panel(8, seed=5, arms=("A", "B"))
    plain = _fit(df)
    arms = plain.spend_balance.arms
    cap = max((r.total / 2.0 + r.most) / 2.0 for r in arms.values())   # binds on the arm it comes from
    res = _fit(df, budget_cap=cap)
    assert set(res.budget_limits) == {"A", "B"}
    for arm, r in res.spend_balance.arms.items():
        assert r.most <= cap * (1 + 1e-9)
        assert res.budget_limits[arm].binding == (("budget_cap",) if arms[arm].most > cap else ())
    assert any(res.budget_limits[a].binding for a in arms)


def test_the_automatic_choice_of_q_designs_within_the_limits():
    df = _panel(8, seed=6)
    rep = _fit(df).spend_balance.arms["A"]
    cap = (rep.total / 2.0 + rep.most) / 2.0
    res = _fit(df, max_supergeo_size=None, compute_power=True, budget_cap=cap)
    assert res.spend_balance.arms["A"].most <= cap * (1 + 1e-9)


def test_an_odd_arm_whose_cap_only_pairs_can_meet_chooses_pairs():
    df = _panel(9, seed=9)
    by = df.groupby("unit")["spend"].sum()
    s = sorted(float(v) for v in by)
    S = math.fsum(s)

    def most_of_sorted_pairs(rest):
        return math.fsum(max(rest[i], rest[i + 1]) for i in range(0, len(rest), 2))

    least_most = min(most_of_sorted_pairs(s[:k] + s[k + 1:]) for k in range(len(s)))
    assert least_most < S / 2.0
    cap = (least_most + S / 2.0) / 2.0                 # below half the arm: only an arm of pairs leaving one out
    res = _fit(df, max_supergeo_size=None, compute_power=True, budget_cap=cap)
    assert res.max_supergeo_size == 1
    assert res.spend_balance.arms["A"].most <= cap * (1 + 1e-9)


def test_a_cap_below_half_the_arms_spend_is_refused():
    df = _panel(8, seed=7)
    S = _fit(df).spend_balance.arms["A"].total
    with pytest.raises(MlsynthConfigError, match=r"budget_cap"):
        _fit(df, budget_cap=S / 2.0 * 0.99)


def test_a_spread_no_design_meets_is_reported():
    df = _panel(6, seed=8)
    with pytest.raises(PangeoNoDesignError, match="max_cut_sd"):
        _fit(df, max_cut_sd=0.0)


@pytest.mark.parametrize("kw, match", [
    (dict(budget_cap=10.0, spend_col=None), "spend_col"),
    (dict(budget_floor=1.0, spend_col=None), "spend_col"),
    (dict(max_cut_sd=1.0, spend_col=None), "spend_col"),
    (dict(budget_cap=1.0, budget_floor=2.0), "budget_floor"),
    (dict(budget_cap=-1.0), "budget_cap"),
    (dict(max_cut_sd=float("nan")), "max_cut_sd"),
    (dict(budget_cap=100.0, exclude_pairs=1), "exclude_pairs"),
])
def test_limits_the_config_refuses(kw, match):
    with pytest.raises(Exception, match=match):
        _fit(_panel(8), **kw)


def test_limits_with_strata_are_refused_by_the_config():
    from mlsynth.config_models import PANGEOConfig

    df = _panel(8)
    df["region"] = (df["unit"].astype("category").cat.codes % 2).astype(str)
    with pytest.raises(Exception, match="not built with strata"):
        PANGEOConfig(df=df, outcome="sales", arm="arm", unitid="unit", time="time", spend_col="spend",
                     budget_cap=1e9, strata="region")


def test_limits_on_an_arm_split_into_automatic_strata_are_refused():
    with pytest.raises(MlsynthConfigError, match="max_stratum_size"):
        _fit(_panel(10), budget_cap=1e9, max_stratum_size=6)


def test_without_limits_the_result_has_no_budget_report():
    assert _fit(_panel(6)).budget_limits == {}


# --------------------------------------------------------------------------- the pipeline, called directly

def _inputs(n=8, seed=0, **kw):
    df = _panel(n, seed=seed)
    return df, prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", **kw)


def _spend(df, inputs):
    by = df.groupby("unit")["spend"].sum()
    return np.array([float(by[u]) for u in inputs.unit_names])


def _run(inputs, budget, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return pipeline.run_pangeo(inputs, max_supergeo_size=kw.pop("max_supergeo_size", 2), compute_power=False,
                                   budget=budget, **kw)


def test_limits_none_of_which_is_set_leave_the_design_without_a_report():
    df, inputs = _inputs()
    assert _run(inputs, (_spend(df, inputs), L())).budget_limits == {}


def test_a_spend_of_the_wrong_length_is_refused():
    df, inputs = _inputs()
    with pytest.raises(MlsynthConfigError, match="one spend per panel market"):
        _run(inputs, (_spend(df, inputs)[:-1], L(cap=1e9)))


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_a_spend_negative_or_not_finite_is_refused(bad):
    df, inputs = _inputs()
    S = _spend(df, inputs)
    S[0] = bad
    with pytest.raises(MlsynthDataError, match="finite and nonnegative"):
        _run(inputs, (S, L(cap=1e9)))


def test_the_pipeline_refuses_limits_with_strata_or_exclusion():
    df = _panel(8)
    df["region"] = (df["unit"].astype("category").cat.codes % 2).astype(str)
    inputs = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", strata=["region"])
    with pytest.raises(MlsynthConfigError, match="strata"):
        _run(inputs, (_spend(df, inputs), L(cap=1e9)))
    df, inputs = _inputs()
    with pytest.raises(MlsynthConfigError, match="exclude_pairs"):
        _run(inputs, (_spend(df, inputs), L(cap=1e9)), max_supergeo_size=1, exclude_pairs=1)


def test_inside_the_q_sweep_an_arm_past_the_exact_path_skips_the_q():
    df, inputs = _inputs(10)
    with pytest.raises(PangeoNoDesignError, match="max_stratum_size"):
        _run(inputs, (_spend(df, inputs), L(cap=1e9)), max_stratum_size=6, budget_checked=True)


def test_the_diagnostic_q_sweep_designs_within_the_limits():
    df, inputs = _inputs(8, seed=6)
    S = _spend(df, inputs)
    plain = _run(inputs, (S, L(cap=1e12)))
    most = plain.budget_limits["A"].most
    cap = (math.fsum(S) / 2.0 + most) / 2.0
    res = _run(inputs, (S, L(cap=cap)), compute_q_sweep=True)
    assert res.budget_limits["A"].most <= cap * (1 + 1e-9)
    assert any(row["feasible"] for row in res.metadata["q_sweep"])


def test_a_floor_above_the_cap_is_refused_by_the_config():
    from mlsynth.config_models import PANGEOConfig

    with pytest.raises(Exception, match="budget_floor=2.0 is above budget_cap=1.0"):
        PANGEOConfig(df=_panel(8), outcome="sales", arm="arm", unitid="unit", time="time", spend_col="spend",
                     budget_cap=1.0, budget_floor=2.0)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), weighted=st.booleans())
def test_a_splits_score_adds_its_covariate_imbalance(seed, weighted):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(4, 6))
    cov = rng.normal(size=(4, 3))
    scales = rng.uniform(0.5, 2.0, size=3)
    w = rng.uniform(0.1, 1.0, size=3) if weighted else None
    A, B = [0, 2], [1, 3]
    smd = (cov[A].mean(axis=0) - cov[B].mean(axis=0)) / scales
    by_hand = float(np.sum((np.ones(3) if w is None else w) * smd ** 2))
    plain = score_split(Y, A, B)
    with_cov = score_split(Y, A, B, cov=cov, cov_scales=scales, cov_weights=w)
    assert with_cov - plain == pytest.approx(by_hand, rel=1e-12, abs=1e-12)


# --------------------------------------------------------------------------- pairs decided in closed form

def _pairs_brute(spend):
    """The least most, the greatest least and the least sd over every pairing (one market left out when odd)."""
    n = len(spend)
    best = [math.inf, -math.inf, math.inf]
    for d in _designs(list(range(n)), 1, n % 2 == 1):
        hs = [_halves_spend(spend, A, B) for A, B in d]
        most, least = math.fsum(max(h) for h in hs), math.fsum(min(h) for h in hs)
        sd = math.hypot(*(a - b for a, b in hs)) / 2.0
        best = [min(best[0], most), max(best[1], least), min(best[2], sd)]
    return tuple(best)


@settings(max_examples=150, deadline=None)
@given(st.lists(st.floats(0.0, 100.0, allow_nan=False), min_size=1, max_size=9))
def test_the_pairs_bounds_are_the_best_over_every_pairing(spend):
    spend = np.array(spend)
    got = budget.pairs_bounds(spend)
    want = _pairs_brute(spend)
    for g, w in zip(got, want):
        assert g == pytest.approx(w, rel=1e-12, abs=1e-12)


def test_the_pairs_bounds_by_hand():
    assert budget.pairs_bounds([1.0, 2.0, 3.0, 10.0]) == (12.0, 4.0, pytest.approx(math.hypot(1.0, 7.0) / 2))
    most, least, sd = budget.pairs_bounds([1.0, 2.0, 3.0, 4.0, 10.0])
    assert (most, least) == (6.0, 6.0)               # leave out 10: {1,2},{3,4}; leave out 1: {2,3},{4,10}
    assert sd == pytest.approx(math.hypot(1.0, 1.0) / 2)


@pytest.mark.parametrize("spend", [[], [5.0]])
def test_the_pairs_bounds_of_no_pair_are_zero(spend):
    assert budget.pairs_bounds(spend) == (0.0, 0.0, 0.0)


def _no_mip(*a, **k):
    raise AssertionError("the MIP ran on a limit the closed form decides")


@pytest.mark.parametrize("n, lim", [(6, "cap"), (6, "floor"), (6, "sd"), (7, "cap"), (7, "floor"), (7, "sd")])
def test_pairs_that_cannot_meet_a_limit_are_refused_without_the_mip(monkeypatch, n, lim):
    rng = np.random.default_rng(n)
    Y = rng.normal(size=(n, 8)).cumsum(axis=1)
    spend = rng.uniform(1.0, 20.0, n)
    most, least, sd = budget.pairs_bounds(spend)
    limits = {"cap": L(cap=most * 0.99), "floor": L(floor=least * 1.01), "sd": L(max_sd=sd * 0.99)}[lim]
    monkeypatch.setattr(pmip, "solve_partition", _no_mip)
    name = {"cap": "budget_cap", "floor": "budget_floor", "sd": "max_cut_sd"}[lim]
    with pytest.raises(PangeoNoDesignError, match=name):
        _solve(Y, 1, spend, limits, "ss_res")


def test_reachable_pairs_still_go_to_the_mip():
    rng = np.random.default_rng(4)
    Y = rng.normal(size=(6, 8)).cumsum(axis=1)
    spend = rng.uniform(1.0, 20.0, 6)
    most, _, _ = budget.pairs_bounds(spend)
    chosen, diag = _solve(Y, 1, spend, L(cap=most * 1.0001), "ss_res")
    assert diag["path"] == "budget_mip" and _meets([(c["side_a"], c["side_b"]) for c in chosen], spend,
                                                    L(cap=most * 1.0001))


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(2, 8), st.integers(0, 10_000), st.floats(0.9, 1.1), st.floats(0.9, 1.1), st.floats(0.9, 1.1),
       st.sampled_from(["cap", "floor", "sd", "all"]))
def test_the_closed_form_refuses_pairs_only_when_no_pairing_meets_the_limits(n, seed, a, b, c, which):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 6)).cumsum(axis=1)
    spend = rng.uniform(0.0, 10.0, n).round(1)
    most, least, sd = budget.pairs_bounds(spend)
    kw = {"cap": dict(cap=most * a), "floor": dict(floor=least * b), "sd": dict(max_sd=sd * c),
          "all": dict(cap=most * a, floor=min(least * b, most * a), max_sd=sd * c)}[which]
    lim = L(**kw)
    feasible = any(_meets(d, spend, lim) for d in _designs(list(range(n)), 1, n % 2 == 1))
    if feasible:
        chosen, _ = _solve(Y, 1, spend, lim, "ss_res")
        assert _meets([(g["side_a"], g["side_b"]) for g in chosen], spend, lim)
    else:
        with pytest.raises(PangeoNoDesignError):
            _solve(Y, 1, spend, lim, "ss_res")


def test_the_refusal_names_only_the_limits_no_pairing_meets(monkeypatch):
    spend = np.array([1.0, 2.0, 3.0, 10.0])                     # most 12, least 4
    Y = np.random.default_rng(0).normal(size=(4, 6))
    monkeypatch.setattr(pmip, "solve_partition", _no_mip)
    with pytest.raises(PangeoNoDesignError) as e:
        _solve(Y, 1, spend, L(cap=11.0, floor=3.0), "ss_res")
    assert "budget_cap=11.0" in str(e.value) and "budget_floor" not in str(e.value)
    assert L(cap=1.0, floor=0.5).named(only=("budget_floor",)) == "budget_floor=0.5"


@pytest.mark.parametrize("n", [6, 7])
def test_limits_exactly_at_the_pairs_bounds_are_met(n):
    rng = np.random.default_rng(20 + n)
    Y = rng.normal(size=(n, 8)).cumsum(axis=1)
    spend = rng.uniform(1.0, 20.0, n)
    most, least, sd = budget.pairs_bounds(spend)
    for lim in (L(cap=most), L(floor=least), L(max_sd=sd)):
        chosen, diag = _solve(Y, 1, spend, lim, "ss_res")
        assert diag["path"] == "budget_mip" and _meets([(g["side_a"], g["side_b"]) for g in chosen], spend, lim)
