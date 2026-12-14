"""PANGEO's ``max_pair_spend_gap``: no pair's halves spend further apart than a share tau of the pair's spend.

Pair k's halves spend S_k+ and S_k- over the design window (``spend_col``'s pre-period rows, as the spend balance
reads them), and its coin treats one of them, so a go-dark cuts S_k+ or S_k-. With ``max_pair_spend_gap`` tau every
pair keeps |S_k+ - S_k-| <= tau (S_k+ + S_k-): whatever its coin, the treated half holds between (1 - tau) / 2 and
(1 + tau) / 2 of the pair's spend, and so does the design's treated share.

Each group of the design is split only where its halves meet the gap, by one compiled rule beside
``separate_halves``'s borders (both hold when both are set), and a group with no such split costs
:func:`.columns.blocked_cost`, so every exact path (the sorted pairing when it meets the gap, the matcher for pairs,
the in-memory search, the automatic strata, the streamed search past the column limit) works on the same problem as
without the setting. The rule sums each half's spend in floating point and compares |S_A - S_B| / (S_A + S_B) with
tau + c, c = 4 gamma_{m+2} for a group of m markets: it never refuses a split whose exact gap is at most tau, and it
admits none whose exact gap passes tau + 2c.

The oracle is the rule against exact rational arithmetic, and brute force on small arms (every split of every
group, every partition of the arm into groups) for the designs.
"""

from __future__ import annotations

import itertools
import re
import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns, pipeline, streamed
from mlsynth.utils.pangeo_helpers import mip as pmip
from mlsynth.utils.pangeo_helpers.pairs import solve_pairs
from mlsynth.utils.pangeo_helpers.parallelism import split_cost
from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import (
    PangeoCertifiedGapWarning,
    PangeoExcludedUnitWarning,
    PangeoHeuristicFallbackWarning,
    PangeoNoDesignError,
)


# --------------------------------------------------------------------------- the rule

def _ok(spend, g, mask, tau):
    """The compiled rule on the split of the group ``g`` (panel rows) whose positions set in ``mask`` are half A."""
    g = np.asarray(g, dtype=np.int64)
    return bool(columns._split_gap_ok(np.asarray(spend, dtype=float), g, int(g.size), int(mask), float(tau),
                                      columns._gap_slack(int(g.size))))


def _halves_of(g, mask):
    g = list(g)
    return ([u for p, u in enumerate(g) if (mask >> p) & 1], [u for p, u in enumerate(g) if not (mask >> p) & 1])


def _exact_gap(spend, A, B):
    """|S_A - S_B| / (S_A + S_B) in exact arithmetic on the spends' doubles; 0 when neither half spends."""
    SA = sum((Fraction(float(spend[u])) for u in A), Fraction(0))
    SB = sum((Fraction(float(spend[u])) for u in B), Fraction(0))
    return abs(SA - SB) / (SA + SB) if SA + SB else Fraction(0)


def test_the_slack_is_four_gammas_of_the_group_size_plus_two():
    for m in (2, 5, 12):
        c = columns._gap_slack(m)
        assert c == 4.0 * columns._gamma(m + 2)
        assert Fraction(c) >= 4 * (m + 2) * Fraction(1, 2 ** 53)


def test_a_pair_by_hand():
    spend = [3.0, 1.0]                                   # |3 - 1| / 4 = 0.5
    assert _ok(spend, [0, 1], 0b01, 0.5) and _ok(spend, [0, 1], 0b10, 0.5)
    assert not _ok(spend, [0, 1], 0b01, 0.49) and not _ok(spend, [0, 1], 0b10, 0.49)


def test_halves_of_two_markets_by_hand():
    spend = [1.0, 2.0, 4.0, 3.0]
    assert _ok(spend, [0, 1, 2, 3], 0b1001, 0.2)         # {0, 3} 4 | {1, 2} 6: 2 / 10
    assert not _ok(spend, [0, 1, 2, 3], 0b1001, 0.19)
    assert _ok(spend, [0, 1, 2, 3], 0b0011, 0.4)         # {0, 1} 3 | {2, 3} 7: 4 / 10
    assert not _ok(spend, [0, 1, 2, 3], 0b0011, 0.39)


def test_halves_that_spend_alike_meet_a_gap_of_zero():
    assert _ok([2.0, 1.0, 1.0], [0, 1, 2], 0b001, 0.0)


def test_a_pair_where_neither_half_spends_meets_any_gap():
    assert _ok([0.0, 0.0], [0, 1], 0b01, 0.0)


def test_a_half_without_spend_beside_one_with_spend_meets_no_gap_below_one():
    assert not _ok([0.0, 5.0], [0, 1], 0b01, 0.999)


def test_the_rule_reads_spend_by_row():
    spend = np.array([100.0, 3.0, 50.0, 1.0])
    assert not _ok(spend, [0, 1], 0b01, 0.5)              # 100 | 3
    assert _ok(spend, [1, 3], 0b01, 0.5)                  # 3 | 1


def test_a_split_within_the_gap_whose_ratio_rounds_past_it_is_admitted():
    """0.1 + 0.2 rounds up to 0.30000000000000004, so the halves {0.1, 0.2} | {0.3} have an exact gap of 4.6e-17 and
    a computed one of 9.3e-17. Under tau 5e-17 the slack admits the split the exact gap allows."""
    spend = np.array([0.1, 0.2, 0.3])
    assert _exact_gap(spend, [0, 1], [2]) <= Fraction(5e-17)
    assert _ok(spend, [0, 1, 2], 0b011, 5e-17)
    assert columns.split_meets_gap(spend, [0, 1], [2], 5e-17)


_SPEND = st.one_of(st.just(0.0), st.integers(0, 50).map(float),
                   st.floats(0.0, 2.0 ** 1016, allow_nan=False, allow_infinity=False))


@st.composite
def _split_and_tau(draw):
    """A split of up to 12 markets and a tau: free, or placed at the split's exact gap, or a few slacks below it,
    then moved by a few ulps, so the rule is tried on both sides of its boundary."""
    m = draw(st.integers(2, 12))
    spend = draw(st.lists(_SPEND, min_size=m, max_size=m))
    mask = draw(st.integers(1, 2 ** m - 2))
    A, B = _halves_of(range(m), mask)
    rho = _exact_gap(spend, A, B)
    how = draw(st.sampled_from(["free", "at", "below"]))
    if how == "free":
        tau = draw(st.floats(0.0, 1.0, exclude_max=True))
    else:
        k = 0 if how == "at" else draw(st.sampled_from([1, 2, 3, 5, 100]))
        tau = float(max(rho - k * Fraction(columns._gap_slack(m)), Fraction(0)))
        ulps = draw(st.integers(-3, 3))
        for _ in range(abs(ulps)):
            tau = math.nextafter(tau, math.inf if ulps > 0 else -math.inf)
    assume(0.0 <= tau < 1.0)
    return np.array(spend, dtype=float), m, mask, tau


@settings(max_examples=3000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_split_and_tau())
def test_the_rule_never_refuses_a_split_within_the_gap_and_admits_none_past_its_slack(case):
    spend, m, mask, tau = case
    g = np.arange(m)
    A, B = _halves_of(range(m), mask)
    rho = _exact_gap(spend, A, B)
    ok = _ok(spend, g, mask, tau)
    if rho <= Fraction(tau):
        assert ok
    if ok:
        assert rho <= Fraction(tau) + 2 * Fraction(columns._gap_slack(m))
    assert _ok(spend, g, (2 ** m - 1) ^ mask, tau) == ok           # whichever half is A


def test_the_check_on_a_design_is_the_rule_on_its_rows_in_ascending_order():
    spend = np.array([5.0, 1.0, 2.0, 7.0, 3.0])
    for A, B in (([3], [1]), ([4, 0], [2, 1]), ([1, 4], [3])):
        g = sorted(A + B)
        mask = sum(1 << p for p, u in enumerate(g) if u in A)
        for tau in (0.0, 0.2, 0.5, 0.75):
            assert columns.split_meets_gap(spend, A, B, tau) == _ok(spend, g, mask, tau)
            assert columns.split_meets_gap(spend, np.array(A), np.array(B), tau) == _ok(spend, g, mask, tau)


def test_the_check_sums_each_half_in_ascending_row_order():
    """Rows 0 and 1 spend 1 and row 2 spends 2^53: summed in ascending row order the half {0, 1, 2} spends 2^53 + 2,
    and summed from row 2 first it spends 2^53, each 1 lost to rounding. Against row 3 at 2^52 the two orders give
    ratios two ulps apart, and a tau between them admits one and refuses the other. The check sums as the scorer sums
    an arm, in ascending row order, whatever order the halves are given in."""
    spend = np.array([1.0, 1.0, 2.0 ** 53, 2.0 ** 52])
    tau = float(Fraction(1, 3) - Fraction(columns._gap_slack(4)))
    for _ in range(8):
        tau = math.nextafter(tau, -1.0)
    apart = []
    for _ in range(16):
        if _ok(spend, [0, 1, 2, 3], 0b0111, tau) != _ok(spend, [2, 0, 1, 3], 0b0111, tau):
            apart.append(tau)
        tau = math.nextafter(tau, 1.0)
    assert apart                                          # the orders disagree there
    for tau in apart:
        for A in ([2, 0, 1], [0, 1, 2], [1, 2, 0]):
            assert columns.split_meets_gap(spend, A, [3], tau) == _ok(spend, [0, 1, 2, 3], 0b0111, tau)


# --------------------------------------------------------------------------- brute force

def _splits(m, Q):
    """Every split of m positions with position 0 in half A and both halves of 1 to Q positions."""
    for size_a in range(1, min(Q, m - 1) + 1):
        if m - size_a > Q:
            continue
        for rest in itertools.combinations(range(1, m), size_a - 1):
            A = (0,) + rest
            yield A, tuple(p for p in range(m) if p not in A)


def _admitted(group, A, B, spend, tau, borders):
    """Whether the split of ``group`` (panel rows) with positions A in half A meets the gap, and keeps bordering
    markets apart when ``borders`` is given."""
    a, b = [group[p] for p in A], [group[p] for p in B]
    if borders is not None and any(borders[x, y] for x in a for y in b):
        return False
    return columns.split_meets_gap(spend, a, b, tau)


def _best(Y, group, Q, spend, tau, borders):
    """The cheapest admitted split of ``group``: (cost, A, B), or None."""
    best = None
    for A, B in _splits(len(group), Q):
        if _admitted(group, A, B, spend, tau, borders):
            s = split_cost(Y[[group[a] for a in A]].mean(axis=0), Y[[group[b] for b in B]].mean(axis=0))
            if best is None or s < best[0]:
                best = (s, A, B)
    return best


def _partitions(items, Q):
    """Every partition of ``items`` into groups of 2 to 2Q."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for size in range(1, min(2 * Q, len(items))):
        for others in itertools.combinations(rest, size):
            left = [x for x in rest if x not in others]
            for p in _partitions(left, Q):
                yield [(first,) + others] + p


def _optimum(Y, Q, spend, tau, borders):
    """The cheapest design whose every group has an admitted split, or None when none does."""
    n = Y.shape[0]
    memo = {}
    best = None
    for p in _partitions(list(range(n)), Q):
        total = 0.0
        for g in p:
            if g not in memo:
                memo[g] = _best(Y, g, Q, spend, tau, borders)
            if memo[g] is None:
                break
            total += memo[g][0]
        else:
            if best is None or total < best:
                best = total
    return best


def _broken(chosen, spend, tau, borders):
    """The groups of ``chosen`` whose split breaks the gap, or puts bordering markets in opposite halves."""
    out = []
    for c in chosen:
        a, b = [int(u) for u in c["side_a"]], [int(u) for u in c["side_b"]]
        if not columns.split_meets_gap(spend, a, b, tau) or (
                borders is not None and any(borders[x, y] for x in a for y in b)):
            out.append(c)
    return out


@st.composite
def _arms(draw, n_min=2, n_max=7, q_max=3):
    n = draw(st.integers(n_min, n_max))
    Q = draw(st.integers(1, q_max))
    seed = draw(st.integers(0, 10 ** 6))
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 10)).cumsum(axis=1) + rng.normal(size=(n, 1)) * 3.0
    kind = draw(st.sampled_from(["levels", "small", "zeros"]))
    S = {"levels": rng.uniform(1.0, 50.0, n), "small": rng.integers(0, 4, n).astype(float),
         "zeros": np.zeros(n)}[kind]
    tau = draw(st.sampled_from([0.0, 0.1, 0.3, 0.6, 0.95]))
    B = None
    if draw(st.booleans()):
        U = np.triu(rng.random((n, n)) < 0.3, 1)
        B = U | U.T
    return Y, Q, S, tau, B


def _blocked(pool, Q, spend, tau, borders):
    """The rows of ``pool`` whose group has no admitted split."""
    out = []
    for j in range(len(pool)):
        g = [int(pool.unit_indices[p]) for p in pool.members[j] if p >= 0]
        if not any(_admitted(g, A, B, spend, tau, borders) for A, B in _splits(len(g), Q)):
            out.append(j)
    return np.array(out, dtype=int)


# --------------------------------------------------------------------------- the pool

@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms())
def test_each_group_takes_its_cheapest_split_within_the_gap(arm):
    Y, Q, S, tau, B = arm
    n = Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y, Q, borders=B, spend_gap=(S, tau))
    assert pool.complete and len(pool) == columns.count_columns(n, Q)
    blocked = set(_blocked(pool, Q, S, tau, B).tolist())
    split = [j for j in range(len(pool)) if j not in blocked]
    M = columns.blocked_cost(n, float(pool.cost_up[split].max()) if split else 0.0)
    for j, cand in enumerate(pool.candidates()):
        g = [int(u) for u in cand["members"]]
        assert 1 <= len(cand["side_a"]) <= Q and 1 <= len(cand["side_b"]) <= Q   # a split of the right shape
        assert sorted(cand["side_a"].tolist() + cand["side_b"].tolist()) == g
        if j in blocked:
            assert pool.cost[j] == pool.cost_lo[j] == pool.cost_up[j] == M
            continue
        s, _, _ = _best(Y, g, Q, S, tau, B)
        assert not _broken([cand], S, tau, B)
        assert pool.cost[j] == pytest.approx(s, rel=1e-9, abs=1e-12)
        assert pool.cost_lo[j] <= pool.cost[j] <= pool.cost_up[j]
        # the lower bound is the least over the splits admitted, not over every split
        assert pool.cost_lo[j] >= pool.cost[j] - 1e-9 * max(1.0, abs(pool.cost[j]))


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(), st.sampled_from(["ss_res", "r2", "weighted", "supergeo_total"]))
def test_a_gap_every_split_meets_leaves_the_pool_as_it_is(arm, objective):
    """No spend at all, or spends within a factor of two of each other under tau 0.95 (no split of halves of at most
    three markets passes 5/7): every split is admitted."""
    Y, Q, _, _, _ = arm
    n = Y.shape[0]
    w = np.linspace(0.5, 1.5, Y.shape[1]) if objective == "weighted" else None
    plain = columns.score_columns(np.arange(n), Y, Q, objective=objective, weights=w)
    for S, tau in ((np.zeros(n), 0.0), (1.0 + np.random.default_rng(n).random(n), 0.95)):
        pool = columns.score_columns(np.arange(n), Y, Q, objective=objective, weights=w, spend_gap=(S, tau))
        for f in ("members", "cost", "cost_lo", "cost_up", "side_a"):
            np.testing.assert_array_equal(getattr(pool, f), getattr(plain, f))
        assert pool.complete == plain.complete


def test_a_pair_whose_halves_spend_too_far_apart_is_blocked():
    Y = np.random.default_rng(0).normal(size=(4, 8))
    S = np.array([1.0, 9.0, 5.0, 5.0])                   # every pair with market 0 passes 0.5; no other does
    pool = columns.score_columns(np.arange(4), Y, 1, spend_gap=(S, 0.5))
    plain = columns.score_columns(np.arange(4), Y, 1)
    rows = [columns.column_index(p, 4) for p in ((0, 1), (0, 2), (0, 3))]
    others = [j for j in range(len(pool)) if j not in rows]
    M = columns.blocked_cost(4, float(pool.cost_up[others].max()))
    assert all(pool.cost[j] == M for j in rows)
    np.testing.assert_array_equal(pool.cost[others], plain.cost[others])


def test_a_gap_of_zero_admits_halves_that_spend_alike():
    Y = np.random.default_rng(5).normal(size=(4, 8))
    S = np.array([2.0, 3.0, 2.0, 1.0])
    pool = columns.score_columns(np.arange(4), Y, 1, spend_gap=(S, 0.0))
    plain = columns.score_columns(np.arange(4), Y, 1)
    j = columns.column_index((0, 2), 4)                  # 2 | 2, the one pair that spends alike
    assert pool.cost[j] == plain.cost[j]
    rest = [r for r in range(len(pool)) if r != j]
    assert (pool.cost[rest] == columns.blocked_cost(4, float(pool.cost_up[j]))).all()


def test_a_triple_is_scored_on_its_one_split_within_the_gap():
    """Spends 1, 1, 2: of the triple's splits {0} | {1, 2} and {0, 2} | {1} have gap 0.5, {0, 1} | {2} none."""
    Y = np.random.default_rng(4).normal(size=(3, 9)).cumsum(axis=1)
    S = np.array([1.0, 1.0, 2.0])
    pool = columns.score_columns(np.arange(3), Y, 2, spend_gap=(S, 0.4))
    j = columns.column_index((0, 1, 2), 3)
    (cand,) = pool.candidates([j])
    assert sorted(cand["side_a"].tolist()) == [0, 1] and cand["side_b"].tolist() == [2]
    assert pool.cost[j] == pytest.approx(split_cost(Y[[0, 1]].mean(axis=0), Y[[2]].mean(axis=0)), rel=1e-12)


def test_the_scorer_admits_a_split_within_the_gap_whose_ratio_rounds_past_it():
    """The triple 0.1, 0.2, 0.3 under tau 5e-17: every pair is past the gap, and the triple's one split within it,
    {0.1, 0.2} | {0.3}, computes a ratio of twice its exact gap, which the slack admits."""
    Y = np.random.default_rng(4).normal(size=(3, 9)).cumsum(axis=1)
    pool = columns.score_columns(np.arange(3), Y, 2, spend_gap=(np.array([0.1, 0.2, 0.3]), 5e-17))
    j = columns.column_index((0, 1, 2), 3)
    (cand,) = pool.candidates([j])
    assert sorted([sorted(cand["side_a"].tolist()), sorted(cand["side_b"].tolist())]) == [[0, 1], [2]]
    assert pool.cost[j] == pytest.approx(split_cost(Y[[0, 1]].mean(axis=0), Y[[2]].mean(axis=0)), rel=1e-12)



@pytest.mark.parametrize("skip", [True, False], ids=["skipping", "every-split"])
def test_a_group_of_four_admits_its_splits_within_the_gap_whose_ratio_rounds_past_it(skip, monkeypatch):
    """The spends 0.1, 0.2, 0.3 and 0 at Q = 3 under tau 5e-17. The group of all four has seven splits, so the scorer
    that skips splits scores it (:data:`columns.SKIP_MIN_SPLITS`). Its two splits within the gap, {0.1, 0.2} | {0.3, 0}
    and {0.1, 0.2, 0} | {0.3}, compute a ratio of twice their exact gap, which only the slack admits; every other split
    is past the gap. Either scorer takes the cheaper of the two."""
    monkeypatch.setattr(columns, "SKIP_SPLITS", skip)
    Y = np.random.default_rng(4).normal(size=(4, 9)).cumsum(axis=1)
    pool = columns.score_columns(np.arange(4), Y, 3, spend_gap=(np.array([0.1, 0.2, 0.3, 0.0]), 5e-17))
    j = columns.column_index((0, 1, 2, 3), 4)
    (cand,) = pool.candidates([j])
    halves = sorted([sorted(cand["side_a"].tolist()), sorted(cand["side_b"].tolist())])
    costs = {((0, 1), (2, 3)): split_cost(Y[[0, 1]].mean(axis=0), Y[[2, 3]].mean(axis=0)),
             ((0, 1, 3), (2,)): split_cost(Y[[0, 1, 3]].mean(axis=0), Y[[2]].mean(axis=0))}
    best = min(costs, key=costs.get)
    assert halves == sorted([list(best[0]), list(best[1])])
    assert pool.cost[j] == pytest.approx(costs[best], rel=1e-12)

def test_a_split_must_meet_the_gap_and_keep_bordering_markets_apart():
    """The triple again, with a border between markets 1 and 2. Only {0} | {1, 2} keeps them together, and its gap
    is 0.5: under 0.6 it is the triple's split, under 0.4 the triple has none (and the pair 1-2 none at all)."""
    Y = np.random.default_rng(4).normal(size=(3, 9)).cumsum(axis=1)
    S = np.array([1.0, 1.0, 2.0])
    B = np.zeros((3, 3), dtype=bool)
    B[1, 2] = B[2, 1] = True
    j = columns.column_index((0, 1, 2), 3)
    pool = columns.score_columns(np.arange(3), Y, 2, spend_gap=(S, 0.6), borders=B)
    (cand,) = pool.candidates([j])
    assert cand["side_a"].tolist() == [0] and sorted(cand["side_b"].tolist()) == [1, 2]
    assert pool.cost[j] == pytest.approx(split_cost(Y[[0]].mean(axis=0), Y[[1, 2]].mean(axis=0)), rel=1e-12)
    pool = columns.score_columns(np.arange(3), Y, 2, spend_gap=(S, 0.4), borders=B)
    split = [columns.column_index(p, 3) for p in ((0, 1), (0, 2))]
    M = columns.blocked_cost(3, float(pool.cost_up[split].max()))
    assert pool.cost[j] == pool.cost[columns.column_index((1, 2), 3)] == M


def test_the_pool_reads_the_spend_by_panel_row():
    """An arm of panel rows 3, 5, 6, 8: positions 1 and 2 are rows 5 and 6, which spend 1 and 9, the one pair past
    0.7. Read by position, rows 0 to 3 would block positions 0-1 and 1-2."""
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(9, 8)).cumsum(axis=1)
    idx = np.array([3, 5, 6, 8])
    S = np.array([1.0, 9.0, 1.0, 5.0, 2.0, 1.0, 9.0, 2.0, 5.0])
    pool = columns.score_columns(idx, Y, 1, spend_gap=(S, 0.7))
    j = columns.column_index((1, 2), 4)
    rest = [r for r in range(len(pool)) if r != j]
    assert pool.cost[j] == columns.blocked_cost(4, float(pool.cost_up[rest].max()))
    np.testing.assert_array_equal(pool.cost[rest], columns.score_columns(idx, Y, 1).cost[rest])


@pytest.mark.parametrize("spend, tau, match", [
    (np.ones(3), 0.5, "one spend per panel row"),
    (np.array([1.0, -1.0, 1.0, 1.0]), 0.5, "nonnegative"),
    (np.array([1.0, np.nan, 1.0, 1.0]), 0.5, "finite"),
    (np.array([1.0, np.inf, 1.0, 1.0]), 0.5, "finite"),
    (np.full(4, 2.0 ** 1019), 0.5, r"2\*\*1020"),
    (np.ones(4), -0.1, "tau"),
    (np.ones(4), 1.0, "tau"),
    (np.ones(4), float("nan"), "tau"),
])
def test_a_spend_gap_out_of_its_domain_is_refused(spend, tau, match):
    with pytest.raises(ValueError, match=match):
        columns.score_columns(np.arange(4), np.zeros((4, 6)), 1, spend_gap=(spend, tau))


def test_a_total_just_inside_the_limit_is_accepted():
    pool = columns.score_columns(np.arange(4), np.zeros((4, 6)), 1, spend_gap=(np.full(4, 2.0 ** 1018), 0.5))
    assert pool.complete


def test_markets_out_of_ascending_order_are_refused_with_a_gap():
    with pytest.raises(ValueError, match="ascending"):
        columns.score_columns(np.array([1, 0, 2, 3]), np.zeros((4, 6)), 1, spend_gap=(np.ones(4), 0.5))
    columns.score_columns(np.array([1, 0, 2, 3]), np.zeros((4, 6)), 1)           # without one, any order


# --------------------------------------------------------------------------- designs

@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=2, n_max=7, q_max=3))
def test_the_exact_design_is_the_cheapest_within_the_gap(arm):
    Y, Q, S, tau, B = arm
    n = Y.shape[0]
    if not columns.feasible(n, Q, 1):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, _ = columns.solve_exact(np.arange(n), Y, Q, borders=B, spend_gap=(S, tau))
    best = _optimum(Y, Q, S, tau, B)
    if best is None:
        assert _broken(chosen, S, tau, B)        # no design meets the gap: the one returned shows it
    else:
        assert not _broken(chosen, S, tau, B)
        assert math.fsum(c["score"] for c in chosen) == pytest.approx(best, rel=1e-9, abs=1e-12)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=2, n_max=8, q_max=1))
def test_the_pairs_matcher_keeps_every_pair_within_the_gap(arm):
    """An odd arm leaves out the market whose absence makes the cheapest design, over every market it could leave."""
    Y, _, S, tau, B = arm
    n = Y.shape[0]
    idx = np.arange(n)
    chosen, _ = solve_pairs(columns.score_columns(idx, Y, 1, borders=B, spend_gap=(S, tau)).candidates(), idx)
    outs = [()] if n % 2 == 0 else [(u,) for u in range(n)]
    best = None
    for out in outs:
        keep = [u for u in range(n) if u not in out]
        Bk = None if B is None else B[np.ix_(keep, keep)]
        z = _optimum(Y[keep], 1, S[keep], tau, Bk)
        if z is not None and (best is None or z < best):
            best = z
    if best is None:
        assert _broken(chosen, S, tau, B)
    else:
        assert not _broken(chosen, S, tau, B)
        assert math.fsum(c["score"] for c in chosen) == pytest.approx(best, rel=1e-9, abs=1e-12)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=4, n_max=9, q_max=2))
def test_the_streamed_search_finds_the_stored_design(arm):
    Y, _, S, tau, B = arm
    Q, n = 2, Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y, Q, borders=B, spend_gap=(S, tau))
    start = pool.candidates([columns.column_index(g, n) for g in columns.seed_partition(n)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        stored, _ = columns.solve_exact(np.arange(n), Y, Q, borders=B, spend_gap=(S, tau))
        chosen, _ = streamed.solve_streamed(np.arange(n), Y, Q, start=start, borders=B, spend_gap=(S, tau))
    z, z_stored = (math.fsum(c["score"] for c in d) for d in (chosen, stored))
    assert z == pytest.approx(z_stored, rel=1e-9, abs=1e-12)
    assert bool(_broken(chosen, S, tau, B)) == bool(_broken(stored, S, tau, B))
    for c in chosen:
        assert 1 <= len(c["side_a"]) <= Q and 1 <= len(c["side_b"]) <= Q


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=4, n_max=10, q_max=2))
def test_the_streamed_scorer_scores_as_the_pool(arm):
    Y, _, S, tau, B = arm
    Q, n = 2, Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y, Q, borders=B, spend_gap=(S, tau))
    sc = streamed.Scorer(np.arange(n), Y, Q, borders=B, spend_gap=(S, tau))
    groups = [tuple(int(p) for p in r if p >= 0) for r in pool.members]
    cost, lo, up = sc.score(groups)
    np.testing.assert_array_equal(cost, pool.cost)
    np.testing.assert_array_equal(lo, pool.cost_lo)
    np.testing.assert_array_equal(up, pool.cost_up)
    root = columns.root_lp(pool, columns.min_groups(n, Q, 1))
    sr = streamed.stream_root(sc, columns.min_groups(n, Q, 1))
    assert sr.lp_value == pytest.approx(root.lp_value, rel=1e-7, abs=1e-9)


def test_the_streamed_scorer_reads_the_spend_by_panel_row():
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(9, 8)).cumsum(axis=1)
    idx = np.array([3, 5, 6, 8])
    S = np.array([1.0, 9.0, 1.0, 5.0, 2.0, 1.0, 9.0, 2.0, 5.0])
    sc = streamed.Scorer(idx, Y, 1, spend_gap=(S, 0.7))
    pool = columns.score_columns(idx, Y, 1, spend_gap=(S, 0.7))
    np.testing.assert_array_equal(sc.score([(0, 1), (1, 2), (2, 3)])[0],
                                  pool.cost[[columns.column_index(p, 4) for p in ((0, 1), (1, 2), (2, 3))]])
    assert sc.blocked == pool.cost[columns.column_index((1, 2), 4)]


def test_the_scorer_without_a_gap_is_unchanged():
    Y = np.random.default_rng(3).normal(size=(6, 8))
    assert streamed.Scorer(np.arange(6), Y, 2).blocked == math.inf


# --------------------------------------------------------------------------- the estimator

def _panel(n, T=24, seed=0, arms=("A",), n_post=0):
    """A seasonal panel with a spend column: each market spends at its own level, with noise per period."""
    d = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed, n_post=n_post)
    rng = np.random.default_rng(seed + 101)
    level = {u: float(rng.uniform(1.0, 50.0)) for u in d["unit"].unique()}
    d["spend"] = d["unit"].map(level).to_numpy(dtype=float) * rng.uniform(0.8, 1.2, size=len(d))
    return d


def _with_levels(df, levels):
    """``df`` with each market spending its level in every period, in the order of the sorted market labels."""
    labels = sorted(df["unit"].unique())
    out = df.copy()
    out["spend"] = out["unit"].map(dict(zip(labels, levels))).astype(float)
    return out


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False, "spend_col": "spend"}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        warnings.simplefilter("ignore", PangeoHeuristicFallbackWarning)
        return PANGEO(cfg).fit()


def _spend_by_market(df):
    pre = df[df["post_col"] == 0] if "post_col" in df.columns else df
    return {u: math.fsum(g["spend"]) for u, g in pre.groupby("unit")}


def _gaps(res, by_market):
    """Each pair's exact gap |S_T - S_C| / (S_T + S_C), over every arm."""
    return [_exact_gap(by_market, p.treatment, p.control) for d in res.arm_designs.values() for p in d.pairs]


def _within(res, by_market, tau, Q=3):
    """Every pair's exact gap is at most tau plus the most the rule admits past it for groups of up to 2Q."""
    return all(g <= Fraction(tau) + 2 * Fraction(columns._gap_slack(2 * Q)) for g in _gaps(res, by_market))


def _halves(res):
    return {arm: sorted(tuple(sorted((tuple(sorted(p.treatment)), tuple(sorted(p.control))))) for p in d.pairs)
            for arm, d in res.arm_designs.items()}


def _twinned(df, by=None, seed=0):
    """``df`` with each market spending a constant level, the markets of each arm (and of each value of column ``by``)
    in twins: levels 1.5^k and 1.02 * 1.5^k dealt by a seeded shuffle, with one level alone when the count is odd.
    A twin pair's gap is 0.01, and two markets that are not twins are at least 0.19 apart, so a design of pairs within
    a gap of 0.05 exists whatever the outcomes, and pairs chosen without the spend almost never meet it."""
    rng = np.random.default_rng(seed)
    level = {}
    for _, g in df.groupby(["arm"] + ([by] if by else [])):
        units = sorted(g["unit"].unique())
        levels = [1.5 ** (i // 2) * (1.02 if i % 2 else 1.0) for i in range(len(units))]
        level.update(zip(units, map(float, rng.permutation(levels))))
    out = df.copy()
    out["spend"] = out["unit"].map(level).astype(float)
    return out


def _check_against_plain(df, tau=0.05, **kw):
    """The plain design breaks ``tau`` on ``df``'s spend, and the design with it keeps every pair within it."""
    by = _spend_by_market(df)
    plain = _fit(df, **kw)
    assert not _within(plain, by, tau)
    res = _fit(df, max_pair_spend_gap=tau, **kw)
    assert _within(res, by, tau)
    assert res.metadata["max_pair_spend_gap"] == tau
    return plain, res, tau


def test_smoke_every_pair_keeps_its_halves_spend_within_the_gap():
    df = _panel(12)
    by = _spend_by_market(df)
    res = _fit(df, max_pair_spend_gap=0.2)
    assert _gaps(res, by) and _within(res, by, 0.2)
    rep = res.spend_balance.arms["A"]
    assert rep.largest_gap <= 0.2 + 1e-12
    assert 0.4 - 1e-12 <= rep.share_least <= rep.share_most <= 0.6 + 1e-12      # (1 -+ tau) / 2
    assert res.metadata["max_pair_spend_gap"] == 0.2


def test_the_exact_path_moves_off_the_plain_design():
    plain, res, _ = _check_against_plain(_twinned(_panel(12, seed=1)))
    assert _halves(res) != _halves(plain)
    assert res.mip_reports["A"].status == "optimal"


def test_the_sorted_pairing_is_kept_when_it_meets_the_gap():
    df = _panel(10, seed=2)
    by = _spend_by_market(df)
    plain = _fit(df, max_supergeo_size=1, objective="supergeo_total")
    tau = float(max(_gaps(plain, by))) * (1.0 + 1e-9)
    res = _fit(df, max_supergeo_size=1, objective="supergeo_total", max_pair_spend_gap=tau)
    assert _halves(res) == _halves(plain)
    assert res.metadata["solver_diagnostics"]["A"]["path"] == "closed_form_sorted_pairs"
    assert res.metadata["solver"] == "sorted pairing (closed form)"


def test_pairs_under_the_closed_form_objective_go_to_the_matcher_when_the_sorted_pairing_breaks_the_gap():
    _, res, _ = _check_against_plain(_twinned(_panel(10, seed=2)), max_supergeo_size=1,
                                     objective="supergeo_total")
    assert res.metadata["solver_diagnostics"]["A"]["path"] == "blossom_matching"
    assert "blossom" in res.metadata["solver"]


def test_pairs_under_a_trajectory_cost_keep_every_pair_within_the_gap():
    _check_against_plain(_twinned(_panel(10, seed=3)), max_supergeo_size=1)


def test_an_odd_arm_of_pairs_keeps_every_pair_within_the_gap():
    _, res, _ = _check_against_plain(_twinned(_panel(9, seed=4)), max_supergeo_size=1)
    assert len(res.arm_designs["A"].excluded_units) == 1


def test_an_odd_arm_under_the_closed_form_objective_keeps_every_pair_within_the_gap():
    _, res, _ = _check_against_plain(_twinned(_panel(9, seed=4)), max_supergeo_size=1,
                                     objective="supergeo_total")
    assert len(res.arm_designs["A"].excluded_units) == 1


def test_automatic_strata_keep_every_pair_within_the_gap():
    _check_against_plain(_twinned(_panel(12, seed=5)), max_stratum_size=6, seed_exact_search=False)


def test_the_search_seeded_by_strata_keeps_every_pair_within_the_gap():
    _check_against_plain(_twinned(_panel(12, seed=5)), max_stratum_size=6)


def test_the_streamed_search_past_the_column_limit_keeps_every_pair_within_the_gap(monkeypatch):
    n = 10
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, 2) - 1)
    _, res, _ = _check_against_plain(_twinned(_panel(n, seed=6)))
    assert res.metadata["solver_diagnostics"]["A"]["path"] == "streamed"


# The cross-version CI jobs do not install highspy; its case runs where it is.
_BACKENDS = ["cvxpy", "highspy"] if pmip._highspy_available() else ["cvxpy"]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_named_mip_backend_keeps_every_pair_within_the_gap(backend):
    _check_against_plain(_twinned(_panel(8, seed=7)), mip_backend=backend)


def test_the_strata_of_an_arm_each_keep_their_pairs_within_the_gap():
    df = _panel(12, seed=8)
    region = {u: ("north" if i < 6 else "south") for i, u in enumerate(sorted(df["unit"].unique()))}
    df["region"] = df["unit"].map(region)
    _check_against_plain(_twinned(df, by="region"), strata="region")


def test_a_stratum_with_no_design_within_the_gap_is_named():
    """North's markets spend in twins, south's at 1, 10, 100 and 1000: every pair of south is past 0.1."""
    df = _panel(8, seed=14)
    labels = sorted(df["unit"].unique())
    df["region"] = df["unit"].map({u: ("north" if i < 4 else "south") for i, u in enumerate(labels)})
    df = _with_levels(df, [1.0, 1.02, 1.5, 1.53, 1.0, 10.0, 100.0, 1000.0])
    with pytest.raises(PangeoNoDesignError, match="no design of stratum 'south' of arm 'A' at max_supergeo_size=1"):
        _fit(df, strata="region", max_supergeo_size=1, max_pair_spend_gap=0.1)
    res = _fit(df[df["region"] == "north"], strata="region", max_supergeo_size=1, max_pair_spend_gap=0.1)
    assert _within(res, _spend_by_market(df), 0.1, Q=1)


def test_two_arms_each_keep_their_pairs_within_the_gap():
    _check_against_plain(_twinned(_panel(8, seed=10, arms=("A", "B"))))


def test_a_gap_with_separate_halves_keeps_both():
    df = _panel(12, seed=11)
    labels = sorted(df["unit"].unique())
    W = np.triu(np.random.default_rng(0).random((12, 12)) < 0.3, 1).astype(float)
    adj = pd.DataFrame(W + W.T, index=labels, columns=labels)
    by = _spend_by_market(df)
    res = _fit(df, adjacency=adj, separate_halves=True, max_pair_spend_gap=0.3)
    assert _within(res, by, 0.3)
    assert res.border_share["A"].across_halves == 0.0


def test_a_gap_every_design_meets_leaves_the_design_as_it_is():
    df = _panel(12, seed=11)
    for kw in ({}, {"max_supergeo_size": 1, "objective": "supergeo_total"}, {"max_supergeo_size": 1}):
        assert _halves(_fit(df, max_pair_spend_gap=0.99, **kw)) == _halves(_fit(df, **kw))


def test_by_default_the_spend_does_not_change_the_design():
    df = _panel(12, seed=1)
    res = _fit(df)
    assert res.metadata["max_pair_spend_gap"] is None
    assert _halves(res) == _halves(_fit(df.drop(columns="spend"), spend_col=None))


def _ladder(n=8):
    """Markets spending 1, 2, ..., n: every design of pairs holds a pair at least 1/3 apart (the pair with market 1,
    whose nearest is market 2), while halves of two markets balance ({1, 4} | {2, 3} spend 5 each)."""
    return _with_levels(_panel(n, seed=12), [float(k) for k in range(1, n + 1)])


def test_the_q_sweep_skips_a_q_where_no_design_meets_the_gap():
    df = _ladder()
    by = _spend_by_market(df)
    res = _fit(df, max_supergeo_size=None, max_pair_spend_gap=0.3)
    rows = {row["q"]: row for row in res.metadata["q_sweep"]}
    assert rows[1]["feasible"] is False and any(r["feasible"] for q, r in rows.items() if q > 1)
    assert res.metadata["q_selected"] > 1
    assert _within(res, by, 0.3)


def test_the_q_sweep_designs_every_q_within_the_gap():
    df = _ladder()
    by = _spend_by_market(df)
    res = _fit(df, max_supergeo_size=None, max_pair_spend_gap=0.3)
    for q in sorted(row["q"] for row in res.metadata["q_sweep"] if row["feasible"]):
        assert _within(_fit(df, max_pair_spend_gap=0.3, max_supergeo_size=q), by, 0.3)


def test_the_diagnostic_q_sweep_designs_with_the_gap(monkeypatch):
    """compute_q_sweep designs every Q beside the one asked for; each of those designs meets the gap too, and a Q
    where none does is reported infeasible without stopping the design asked for."""
    df = _ladder()
    seen = []
    inner = pipeline.run_pangeo

    def spy(*args, **kw):
        seen.append(kw.get("spend_gap"))
        return inner(*args, **kw)

    monkeypatch.setattr(pipeline, "run_pangeo", spy)
    res = _fit(df, max_pair_spend_gap=0.3, compute_q_sweep=True)
    rows = {row["q"]: row for row in res.metadata["q_sweep"]}
    assert rows[1]["feasible"] is False and rows[2]["feasible"] is True
    assert seen and all(s is not None and s[1] == 0.3 for s in seen)


def test_a_q_sweep_where_no_q_meets_the_gap_raises_the_gap():
    df = _with_levels(_panel(4, seed=13), [1.0, 10.0, 100.0, 1000.0])
    with pytest.raises(PangeoNoDesignError, match="max_pair_spend_gap"):
        _fit(df, max_supergeo_size=None, max_pair_spend_gap=0.1)


# --------------------------------------------------------------------------- failures

def test_a_single_pair_whose_halves_spend_too_far_apart_cannot_meet_the_gap():
    df = _with_levels(_panel(2), [1.0, 9.0])
    with pytest.raises(MlsynthDataError, match="no design of arm 'A' at max_supergeo_size=1"):
        _fit(df, max_supergeo_size=1, max_pair_spend_gap=0.5)


def test_the_error_with_no_design_is_the_constraints():
    df = _with_levels(_panel(2), [1.0, 9.0])
    with pytest.raises(PangeoNoDesignError):
        _fit(df, max_supergeo_size=1, max_pair_spend_gap=0.5)
    assert issubclass(PangeoNoDesignError, MlsynthDataError)


def test_a_market_far_from_every_other_in_spend_cannot_be_paired():
    df = _with_levels(_panel(6), [100.0, 1.0, 1.1, 1.2, 1.3, 1.4])
    label = sorted(df["unit"].unique())[0]
    with pytest.raises(MlsynthDataError, match=re.escape(repr(label))):
        _fit(df, max_supergeo_size=1, max_pair_spend_gap=0.5)


def test_a_gap_of_zero_with_distinct_spends_has_no_design_at_any_q():
    df = _with_levels(_panel(6), [1.0, 2.0 ** 0.5, 3.0 ** 0.5, 5.0 ** 0.5, 7.0 ** 0.5, 11.0 ** 0.5])
    for q in (1, 2, 3):
        with pytest.raises(MlsynthDataError, match="no design of arm 'A'"):
            _fit(df, max_supergeo_size=q, max_pair_spend_gap=0.0)


def test_a_design_not_proved_says_the_search_stopped_short(monkeypatch):
    """Past the column limit without the certified search, the strata's design carries no proof: a pair past the gap
    left in it is reported as a design the search did not find, not as one that cannot exist."""
    df = _with_levels(_panel(10), [float(2 ** k) for k in range(10)])
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(10, 2) - 1)
    with pytest.raises(MlsynthEstimationError, match="did not find"):
        _fit(df, max_pair_spend_gap=0.0, certify_past_column_limit=False)


def test_a_gap_left_open_says_the_search_stopped_short():
    df = _with_levels(_panel(6), [float(2 ** k) for k in range(6)])
    with pytest.raises(MlsynthEstimationError, match="did not find"):
        _fit(df, max_pair_spend_gap=0.0, mip_rel_gap=0.5)


def test_the_setting_needs_spend():
    with pytest.raises(MlsynthConfigError, match="max_pair_spend_gap needs spend_col"):
        PANGEO({"df": _panel(4), "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                "max_pair_spend_gap": 0.3})


@pytest.mark.parametrize("tau", [-0.1, 1.0, 1.5, "half", "0.5", True, False, float("nan"), float("inf")])
def test_the_setting_is_a_share_below_one(tau):
    """A number in [0, 1): a string or a bool is not read as one (False would pass as a gap of zero)."""
    with pytest.raises(MlsynthConfigError, match="max_pair_spend_gap"):
        PANGEO({"df": _panel(4), "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                "spend_col": "spend", "max_pair_spend_gap": tau})


def test_the_setting_defaults_off():
    assert PANGEOConfig.model_fields["max_pair_spend_gap"].default is None


def test_a_spend_total_past_the_limit_is_refused():
    df = _panel(4)
    df["spend"] = 2.0 ** 1016                           # 24 periods each: past 2**1020 over the arm
    with pytest.raises(MlsynthDataError, match=r"2\*\*1020"):
        _fit(df, max_supergeo_size=1, max_pair_spend_gap=0.5)


def _inputs(n=4):
    return prepare_pangeo_inputs(df=_panel(n), outcome="sales", arm="arm", unitid="unit", time="time")


@pytest.mark.parametrize("spend_gap, error, match", [
    ((np.ones(3), 0.5), MlsynthConfigError, "one spend per panel market"),
    ((np.ones(4), 1.0), MlsynthConfigError, "max_pair_spend_gap"),
    ((np.ones(4), -0.5), MlsynthConfigError, "max_pair_spend_gap"),
    ((np.array([1.0, -1.0, 1.0, 1.0]), 0.5), MlsynthDataError, "negative"),
    ((np.array([1.0, np.nan, 1.0, 1.0]), 0.5), MlsynthDataError, "finite"),
    ((np.full(4, 2.0 ** 1019), 0.5), MlsynthDataError, r"2\*\*1020"),
])
def test_a_spend_gap_out_of_its_domain_is_refused_by_the_pipeline(spend_gap, error, match):
    with pytest.raises(error, match=match):
        pipeline.run_pangeo(_inputs(), max_supergeo_size=1, compute_power=False, spend_gap=spend_gap)
    with pytest.raises(error, match=match):                     # before the Q sweep designs anything
        pipeline.run_pangeo(_inputs(), max_supergeo_size=None, compute_power=False, spend_gap=spend_gap)
