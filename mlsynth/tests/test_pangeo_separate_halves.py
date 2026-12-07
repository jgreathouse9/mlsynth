"""PANGEO's ``separate_halves``: no pair puts two markets that share a border in opposite halves.

A border between the treated and the control half of one pair separates treatment from control whatever the pair's
coin, so with ``separate_halves`` every group of the design is split only where no border crosses between its halves.
A group with no such split costs :func:`.columns.blocked_cost`, more than any design of groups that have one, so every
exact path (the matcher for pairs, the in-memory search, the automatic strata, the streamed search past the column
limit) works on the same problem as without the setting, and the design keeps a group with a border between its halves
only when no design avoids one: the estimator then raises.

The oracle is brute force on small arms: every split of every group, every partition of the arm into groups.
"""

from __future__ import annotations

import itertools
import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns, pipeline, streamed
from mlsynth.utils.pangeo_helpers import mip as pmip
from mlsynth.utils.pangeo_helpers.pairs import solve_pairs
from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs
from mlsynth.utils.pangeo_helpers.parallelism import split_cost
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import (
    PangeoCertifiedGapWarning,
    PangeoExcludedUnitWarning,
    PangeoHeuristicFallbackWarning,
    PangeoNoDesignError,
)


# --------------------------------------------------------------------------- brute force

def _splits(m, Q):
    """Every split of m positions with position 0 in half A and both halves of 1 to Q positions."""
    for size_a in range(1, min(Q, m - 1) + 1):
        if m - size_a > Q:
            continue
        for rest in itertools.combinations(range(1, m), size_a - 1):
            A = (0,) + rest
            yield A, tuple(p for p in range(m) if p not in A)


def _apart(group, A, B, borders):
    return not any(borders[group[a], group[b]] for a in A for b in B)


def _best(Y, group, Q, borders):
    """The cheapest split of ``group`` (panel rows) with no border between its halves: (cost, A, B), or None."""
    best = None
    for A, B in _splits(len(group), Q):
        if _apart(group, A, B, borders):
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
    for size in range(1, min(2 * Q, len(items)) ):
        for others in itertools.combinations(rest, size):
            left = [x for x in rest if x not in others]
            for p in _partitions(left, Q):
                yield [(first,) + others] + p


def _optimum(Y, Q, borders):
    """The cheapest design whose every group splits with no border between its halves, or None when none does."""
    n = Y.shape[0]
    memo = {}
    best = None
    for p in _partitions(list(range(n)), Q):
        total = 0.0
        for g in p:
            if g not in memo:
                memo[g] = _best(Y, g, Q, borders)
            if memo[g] is None:
                break
            total += memo[g][0]
        else:
            if best is None or total < best:
                best = total
    return best


def _crossing(chosen, borders):
    """The (a, b) with a border between them in opposite halves of one group of ``chosen``."""
    return [(int(a), int(b)) for g in chosen for a in g["side_a"] for b in g["side_b"] if borders[a, b]]


@st.composite
def _arms(draw, n_min=2, n_max=7, q_max=3):
    n = draw(st.integers(n_min, n_max))
    Q = draw(st.integers(1, q_max))
    seed = draw(st.integers(0, 10 ** 6))
    density = draw(st.sampled_from([0.0, 0.2, 0.5, 0.8, 1.0]))
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, 10)).cumsum(axis=1) + rng.normal(size=(n, 1)) * 3.0
    U = np.triu(rng.random((n, n)) < density, 1)
    return Y, Q, U | U.T


def _blocked(pool, borders, Q):
    """The rows of ``pool`` whose group has no split without a border between its halves."""
    out = []
    for j in range(len(pool)):
        g = [int(pool.unit_indices[p]) for p in pool.members[j] if p >= 0]
        if not any(_apart(g, A, B, borders) for A, B in _splits(len(g), Q)):
            out.append(j)
    return np.array(out, dtype=int)


# --------------------------------------------------------------------------- the blocked cost

def test_the_blocked_cost_is_a_power_of_two_above_any_design_of_groups_that_split():
    for n, largest in [(2, 1.0), (7, 3.5), (100, 1e-300), (61, 2.0 ** 40)]:
        M = columns.blocked_cost(n, largest)
        assert math.frexp(M)[0] == 0.5                                # a power of two
        assert Fraction(M) > (n // 2) * Fraction(largest)             # more than any design of at most n // 2 groups
        assert Fraction(M) <= 4 * (n // 2 + 1) * Fraction(largest)


@settings(max_examples=300, deadline=None)
@given(n=st.integers(2, 10 ** 6), largest=st.floats(1e-300, 1e300))
@example(n=4, largest=1 / 3)
def test_the_blocked_cost_bounds_every_design_over_the_whole_domain(n, largest):
    M = columns.blocked_cost(n, largest)
    assert math.frexp(M)[0] == 0.5 and Fraction(M) > (n // 2) * Fraction(largest)
    assert Fraction(M) <= 4 * (n // 2 + 1) * Fraction(largest)
    exact = 2 * (n // 2 + 1) * Fraction(largest)
    assert Fraction(M) / 2 <= exact < Fraction(M)                    # the least power of two above the product


def test_a_product_that_rounds_up_onto_a_power_of_two_takes_that_power():
    # 6 fl(1/3) is 2 - 2**-53 exactly and rounds to 2.0 in floating point. The least power of two above the
    # exact product is 2, inside four times (n // 2 + 1) largest; 4 is not.
    n, largest = 4, 1 / 3
    assert 6 * Fraction(largest) < 2 and 6 * largest == 2.0
    M = columns.blocked_cost(n, largest)
    assert M == 2.0
    assert Fraction(M) > (n // 2) * Fraction(largest)
    assert Fraction(M) <= 4 * (n // 2 + 1) * Fraction(largest)


def test_a_product_exactly_on_a_power_of_two_takes_the_next():
    # 2 (n // 2 + 1) largest = 2 * 2 * 0.5 = 2 exactly, and the least power of two strictly above 2 is 4.
    assert columns.blocked_cost(2, 0.5) == 4.0


def test_a_finite_product_at_or_past_the_largest_power_of_two_is_infinite():
    # 2 (n // 2 + 1) largest = 4 * 1.5 * 2**1021 = 1.5 * 2**1023 is finite, and the least power of two above it,
    # 2**1024, is past the largest double.
    assert math.isfinite(4 * (1.5 * 2.0 ** 1021))
    assert columns.blocked_cost(2, 1.5 * 2.0 ** 1021) == math.inf
    assert columns.blocked_cost(2, 2.0 ** 1021) == math.inf          # exactly 2**1023: the power above is 2**1024


@settings(max_examples=400, deadline=None)
@given(n=st.integers(2, 10 ** 6), p=st.integers(-1000, 1023), ulps=st.integers(-4, 4))
def test_the_blocked_cost_is_the_least_power_of_two_above_the_product_at_every_rounding_boundary(n, p, ulps):
    # largest within a few ulps of 2**p / k, so the float product k * largest lands on, just below or just above
    # the power 2**p, the place where rounding can carry it across; up to 2**1023, where the next power is past
    # the largest double.
    k = 2 * (n // 2 + 1)
    largest = 2.0 ** p / k
    for _ in range(abs(ulps)):
        largest = math.nextafter(largest, math.inf if ulps > 0 else 0.0)
    assume(0.0 < largest < math.inf)
    exact = k * Fraction(largest)
    M = columns.blocked_cost(n, largest)
    if exact >= 2 ** 1023:
        assert M == math.inf
    else:
        assert Fraction(M) / 2 <= exact < Fraction(M)


def test_with_no_group_that_splits_the_blocked_cost_is_one():
    assert columns.blocked_cost(6, 0.0) == 1.0


def test_a_blocked_cost_past_the_largest_double_is_infinite():
    assert columns.blocked_cost(10, 1e308) == math.inf
    assert columns.blocked_cost(10, math.inf) == math.inf


# --------------------------------------------------------------------------- the pool

@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(), st.sampled_from(["ss_res", "r2", "weighted"]))
def test_with_no_border_the_pool_is_the_plain_pool(arm, objective):
    Y, Q, _ = arm
    n = Y.shape[0]
    w = np.linspace(0.5, 1.5, Y.shape[1]) if objective == "weighted" else None
    plain = columns.score_columns(np.arange(n), Y, Q, objective=objective, weights=w)
    none = columns.score_columns(np.arange(n), Y, Q, objective=objective, weights=w,
                                 borders=np.zeros((n, n), dtype=bool))
    for f in ("members", "cost", "cost_lo", "cost_up", "side_a"):
        np.testing.assert_array_equal(getattr(none, f), getattr(plain, f))
    assert none.complete == plain.complete


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms())
def test_each_group_takes_its_cheapest_split_with_no_border_between_its_halves(arm):
    Y, Q, B = arm
    n = Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y, Q, borders=B)
    assert pool.complete and len(pool) == columns.count_columns(n, Q)      # every group, at its row
    blocked = set(_blocked(pool, B, Q).tolist())
    split = [j for j in range(len(pool)) if j not in blocked]
    M = columns.blocked_cost(n, float(pool.cost_up[split].max()) if split else 0.0)
    for j, cand in enumerate(pool.candidates()):
        g = [int(u) for u in cand["members"]]
        m = len(g)
        assert 1 <= len(cand["side_a"]) <= Q and 1 <= len(cand["side_b"]) <= Q   # a split of the right shape
        assert sorted(cand["side_a"].tolist() + cand["side_b"].tolist()) == g
        if j in blocked:
            assert pool.cost[j] == pool.cost_lo[j] == pool.cost_up[j] == M
            continue
        s, A, Bh = _best(Y, g, Q, B)
        assert not _crossing([cand], B)                                 # the chosen split has no border across
        assert pool.cost[j] == pytest.approx(s, rel=1e-9, abs=1e-12)
        assert pool.cost_lo[j] <= pool.cost[j] <= pool.cost_up[j]
        # the lower bound is the least over the splits allowed, not over every split
        assert pool.cost_lo[j] >= pool.cost[j] - 1e-9 * max(1.0, abs(pool.cost[j]))


def test_a_pair_that_shares_a_border_is_blocked():
    Y = np.random.default_rng(0).normal(size=(4, 8))
    B = np.zeros((4, 4), dtype=bool)
    B[0, 1] = B[1, 0] = True
    pool = columns.score_columns(np.arange(4), Y, 1, borders=B)
    plain = columns.score_columns(np.arange(4), Y, 1)
    row = columns.column_index((0, 1), 4)
    others = [j for j in range(len(pool)) if j != row]
    assert pool.cost[row] == columns.blocked_cost(4, float(pool.cost_up[others].max()))
    np.testing.assert_array_equal(pool.cost[others], plain.cost[others])


def test_a_triple_is_scored_on_its_one_allowed_split():
    """Markets 0-1 border; of the triple's three splits only {0, 1} | {2} keeps them together."""
    Y = np.random.default_rng(4).normal(size=(3, 9)).cumsum(axis=1)
    B = np.zeros((3, 3), dtype=bool)
    B[0, 1] = B[1, 0] = True
    pool = columns.score_columns(np.arange(3), Y, 2, borders=B)
    j = columns.column_index((0, 1, 2), 3)
    (cand,) = pool.candidates([j])
    assert sorted(cand["side_a"].tolist()) == [0, 1] and cand["side_b"].tolist() == [2]
    assert pool.cost[j] == pytest.approx(split_cost(Y[[0, 1]].mean(axis=0), Y[[2]].mean(axis=0)), rel=1e-12)


def test_the_pool_reads_the_borders_by_panel_row():
    """An arm of panel rows 3, 5, 6, 8: the borders are read at those rows, not at positions 0..3."""
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(9, 8)).cumsum(axis=1)
    idx = np.array([3, 5, 6, 8])
    B = np.zeros((9, 9), dtype=bool)
    B[5, 6] = B[6, 5] = True                       # positions 1 and 2
    B[0, 1] = B[1, 0] = True                       # rows outside the arm
    pool = columns.score_columns(idx, Y, 1, borders=B)
    j = columns.column_index((1, 2), 4)
    rest = [r for r in range(len(pool)) if r != j]
    assert pool.cost[j] == columns.blocked_cost(4, float(pool.cost_up[rest].max()))
    np.testing.assert_array_equal(pool.cost[rest], columns.score_columns(idx, Y, 1).cost[rest])


def test_borders_of_the_wrong_shape_are_refused():
    Y = np.zeros((4, 6))
    with pytest.raises(ValueError, match="borders"):
        columns.score_columns(np.arange(4), Y, 2, borders=np.zeros((3, 3), dtype=bool))


# --------------------------------------------------------------------------- designs

@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=2, n_max=7, q_max=3))
def test_the_exact_design_is_the_cheapest_that_keeps_every_pair_apart(arm):
    Y, Q, B = arm
    n = Y.shape[0]
    if not columns.feasible(n, Q, 1):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, diag = columns.solve_exact(np.arange(n), Y, Q, borders=B)
    best = _optimum(Y, Q, B)
    if best is None:
        assert _crossing(chosen, B)               # no design keeps every pair apart: the one returned shows it
    else:
        assert not _crossing(chosen, B)
        assert math.fsum(c["score"] for c in chosen) == pytest.approx(best, rel=1e-9, abs=1e-12)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=2, n_max=8, q_max=1))
def test_the_pairs_matcher_keeps_every_pair_apart(arm):
    """An odd arm leaves out the market whose absence makes the cheapest design, over every market it could leave."""
    Y, _, B = arm
    n = Y.shape[0]
    idx = np.arange(n)
    chosen, _ = solve_pairs(columns.score_columns(idx, Y, 1, borders=B).candidates(), idx)
    outs = [()] if n % 2 == 0 else [(u,) for u in range(n)]
    best = None
    for out in outs:
        keep = [u for u in range(n) if u not in out]
        z = _optimum(Y[keep], 1, B[np.ix_(keep, keep)])
        if z is not None and (best is None or z < best):
            best = z
    if best is None:
        assert _crossing(chosen, B)
    else:
        assert not _crossing(chosen, B)
        assert math.fsum(c["score"] for c in chosen) == pytest.approx(best, rel=1e-9, abs=1e-12)


def _streamed_design(Y, Q, B, start, max_columns=None):
    n = Y.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        return streamed.solve_streamed(np.arange(n), Y, Q, start=start, borders=B, max_columns=max_columns)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=4, n_max=9, q_max=2))
def test_the_streamed_search_finds_the_stored_design(arm):
    Y, Q, B = arm
    Q = 2
    n = Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y, Q, borders=B)
    start = pool.candidates([columns.column_index(g, n) for g in columns.seed_partition(n)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        stored, _ = columns.solve_exact(np.arange(n), Y, Q, borders=B)
    chosen, diag = _streamed_design(Y, Q, B, start)
    z, z_stored = (math.fsum(c["score"] for c in d) for d in (chosen, stored))
    assert z == pytest.approx(z_stored, rel=1e-9, abs=1e-12)
    assert bool(_crossing(chosen, B)) == bool(_crossing(stored, B))
    for c in chosen:                                       # every group a split of the right shape
        assert 1 <= len(c["side_a"]) <= Q and 1 <= len(c["side_b"]) <= Q


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_arms(n_min=4, n_max=10, q_max=2))
def test_the_streamed_root_is_the_stored_root(arm):
    Y, _, B = arm
    Q, n = 2, Y.shape[0]
    k = columns.min_groups(n, Q, 1)
    pool = columns.score_columns(np.arange(n), Y, Q, borders=B)
    root = columns.root_lp(pool, k)
    sc = streamed.Scorer(np.arange(n), Y, Q, borders=B)
    sr = streamed.stream_root(sc, k)
    np.testing.assert_array_equal(sc.score([tuple(int(p) for p in r if p >= 0) for r in pool.members])[0],
                                  pool.cost)
    # the same LP (its value; the rounds can differ when blocked groups tie and the two seedings break ties apart)
    assert sr.lp_value == pytest.approx(root.lp_value, rel=1e-7, abs=1e-9)
    assert sr.bound <= root.lp_value * (1 + 1e-9) + 1e-12


def test_survivors_with_a_blocked_group_carry_a_split_of_the_right_shape():
    """The seed design's first pair shares a border, so its cost lifts the cutoff past the blocked cost and the
    blocked groups survive; each still reads as a split of 1 to Q markets a side."""
    rng = np.random.default_rng(2)
    n, Q = 6, 2
    Y = rng.normal(size=(n, 10)).cumsum(axis=1)
    B = np.zeros((n, n), dtype=bool)
    B[0, 1] = B[1, 0] = True
    sc = streamed.Scorer(np.arange(n), Y, Q, borders=B)
    root = streamed.stream_root(sc, columns.min_groups(n, Q, 1))
    pool, _ = streamed.survivors(sc, root, streamed.threshold(root, Fraction(4 * float(sc.blocked))))
    assert len(pool) == columns.count_columns(n, Q)
    for c in pool.candidates():
        assert 1 <= len(c["side_a"]) <= Q and 1 <= len(c["side_b"]) <= Q


def test_the_scorer_without_borders_is_unchanged():
    Y = np.random.default_rng(3).normal(size=(6, 8))
    assert streamed.Scorer(np.arange(6), Y, 2).blocked == math.inf


# --------------------------------------------------------------------------- the estimator

def _panel(n, T=24, seed=0, arms=("A",)):
    return make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        warnings.simplefilter("ignore", PangeoHeuristicFallbackWarning)
        return PANGEO(cfg).fit()


def _halves(res):
    return {arm: sorted(tuple(sorted((tuple(sorted(p.treatment)), tuple(sorted(p.control))))) for p in d.pairs)
            for arm, d in res.arm_designs.items()}


def _across(res, adj):
    """The bordering markets in opposite halves of one pair, over every arm."""
    return [(a, b) for d in res.arm_designs.values() for p in d.pairs for a in p.treatment for b in p.control
            if adj.loc[a, b] > 0]


def _against(res, labels):
    """A map whose only borders are between the halves of ``res``'s pairs: the plain design breaks every one."""
    adj = pd.DataFrame(0.0, index=labels, columns=labels)
    for d in res.arm_designs.values():
        for p in d.pairs:
            for a in p.treatment:
                for b in p.control:
                    adj.loc[a, b] = adj.loc[b, a] = 1.0
    return adj


def _check_against_plain(df, **kw):
    labels = sorted(df["unit"].unique())
    plain = _fit(df, **kw)
    adj = _against(plain, labels)
    assert _across(plain, adj)
    res = _fit(df, adjacency=adj, separate_halves=True, **kw)
    assert _across(res, adj) == []
    assert all(r.across_halves == 0.0 for r in res.border_share.values())
    return plain, res, adj


def test_smoke_a_separated_design_has_no_border_between_the_halves_of_a_pair():
    df = _panel(12)
    labels = sorted(df["unit"].unique())
    rng = np.random.default_rng(0)
    W = np.triu(rng.random((12, 12)) < 0.3, 1).astype(float)
    adj = pd.DataFrame(W + W.T, index=labels, columns=labels)
    res = _fit(df, adjacency=adj, separate_halves=True)
    assert _across(res, adj) == []
    rep = res.border_share["A"]
    assert rep.across_halves == 0.0 and np.isfinite(rep.expected)
    assert res.metadata["separate_halves"] is True


def test_the_exact_path_moves_off_the_plain_designs_borders():
    plain, res, _ = _check_against_plain(_panel(12, seed=1))
    assert _halves(res) != _halves(plain)
    assert res.mip_reports["A"].status == "optimal"


def test_pairs_under_the_closed_form_objective_go_to_the_matcher():
    """Sorted totals pair neighbours in that order whatever the map; with the setting the matcher sees the borders."""
    _check_against_plain(_panel(10, seed=2), max_supergeo_size=1, objective="supergeo_total")


def test_pairs_under_a_trajectory_cost_keep_every_pair_apart():
    _check_against_plain(_panel(10, seed=3), max_supergeo_size=1)


def test_an_odd_arm_of_pairs_keeps_every_pair_apart():
    _, res, _ = _check_against_plain(_panel(9, seed=4), max_supergeo_size=1)
    assert len(res.arm_designs["A"].excluded_units) == 1


def test_automatic_strata_keep_every_pair_apart():
    _check_against_plain(_panel(12, seed=5), max_stratum_size=6, seed_exact_search=False)


def test_the_search_seeded_by_strata_keeps_every_pair_apart():
    _check_against_plain(_panel(12, seed=5), max_stratum_size=6)


def test_the_streamed_search_past_the_column_limit_keeps_every_pair_apart(monkeypatch):
    n = 10
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, 2) - 1)
    _, res, _ = _check_against_plain(_panel(n, seed=6))
    assert res.metadata["solver_diagnostics"]["A"]["path"] == "streamed"


# The cross-version CI jobs do not install highspy; its case runs where it is.
_BACKENDS = ["cvxpy", "highspy"] if pmip._highspy_available() else ["cvxpy"]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_named_mip_backend_keeps_every_pair_apart(backend):
    _check_against_plain(_panel(8, seed=7), mip_backend=backend)


def test_the_strata_of_an_arm_each_keep_their_pairs_apart():
    df = _panel(12, seed=8)
    region = {u: ("north" if i < 6 else "south") for i, u in enumerate(sorted(df["unit"].unique()))}
    df["region"] = df["unit"].map(region)
    _check_against_plain(df, strata="region")


def test_the_q_sweep_designs_every_q_with_the_pairs_apart():
    df = _panel(8, seed=9)
    labels = sorted(df["unit"].unique())
    adj = _against(_fit(df, max_supergeo_size=1), labels)
    res = _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=None)
    assert _across(res, adj) == []
    for q in sorted({row["q"] for row in res.metadata["q_sweep"]}):
        assert _across(_fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=q), adj) == []


def test_the_diagnostic_q_sweep_designs_with_the_borders(monkeypatch):
    """compute_q_sweep designs every Q beside the one asked for; each of those designs sees the borders too."""
    df = _panel(8, seed=9)
    labels = sorted(df["unit"].unique())
    adj = _against(_fit(df, max_supergeo_size=1), labels)
    seen = []
    inner = pipeline.run_pangeo

    def spy(*args, **kw):
        seen.append(kw.get("borders"))
        return inner(*args, **kw)

    monkeypatch.setattr(pipeline, "run_pangeo", spy)
    res = _fit(df, adjacency=adj, separate_halves=True, compute_q_sweep=True)
    assert _across(res, adj) == [] and len(res.metadata["q_sweep"]) >= 2
    assert seen and all(b is not None and b.any() for b in seen)


def test_two_arms_each_keep_their_pairs_apart():
    _check_against_plain(_panel(8, seed=10, arms=("A", "B")))


def test_with_no_border_the_design_is_the_plain_design():
    df = _panel(12, seed=11)
    labels = sorted(df["unit"].unique())
    zero = pd.DataFrame(0.0, index=labels, columns=labels)
    for kw in ({}, {"max_supergeo_size": 1, "objective": "supergeo_total"}, {"max_supergeo_size": 1}):
        assert _halves(_fit(df, adjacency=zero, separate_halves=True, **kw)) == _halves(_fit(df, **kw))


def test_by_default_the_map_does_not_change_the_design():
    df = _panel(12, seed=1)
    labels = sorted(df["unit"].unique())
    plain = _fit(df)
    adj = _against(plain, labels)
    assert _halves(_fit(df, adjacency=adj)) == _halves(plain)
    assert plain.metadata["separate_halves"] is False


def test_a_single_pair_whose_markets_share_a_border_cannot_be_kept_apart():
    df = _panel(2)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], index=labels, columns=labels)
    with pytest.raises(MlsynthDataError, match="no design of arm 'A'"):
        _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=1)


def test_a_market_bordering_every_other_cannot_be_paired():
    df = _panel(6)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(0.0, index=labels, columns=labels)
    adj.loc[labels[0], labels[1:]] = 1.0
    adj.loc[labels[1:], labels[0]] = 1.0
    with pytest.raises(MlsynthDataError, match=labels[0]):
        _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=1)


def test_a_map_where_every_market_borders_every_other_has_no_design_at_any_q():
    df = _panel(6)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(1.0, index=labels, columns=labels)
    for q in (1, 2, 3):
        with pytest.raises(MlsynthDataError, match="no design of arm 'A'"):
            _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=q)


def test_a_design_not_proved_says_the_search_stopped_short(monkeypatch):
    """Past the column limit without the certified search, the strata's design carries no proof: a border between
    halves left in it is reported as a design the search did not find, not as one that cannot exist."""
    df = _panel(10)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(1.0, index=labels, columns=labels)
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(10, 2) - 1)
    with pytest.raises(MlsynthEstimationError, match="did not find"):
        _fit(df, adjacency=adj, separate_halves=True, certify_past_column_limit=False)


def test_a_gap_left_open_says_the_search_stopped_short():
    df = _panel(6)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(1.0, index=labels, columns=labels)
    with pytest.raises(MlsynthEstimationError, match="did not find"):
        _fit(df, adjacency=adj, separate_halves=True, mip_rel_gap=0.5)


def test_the_setting_needs_a_map():
    with pytest.raises(MlsynthConfigError, match="separate_halves needs adjacency"):
        PANGEO({"df": _panel(4), "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                "separate_halves": True})


def test_the_setting_is_a_bool():
    df = _panel(4)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(0.0, index=labels, columns=labels)
    with pytest.raises(MlsynthConfigError, match="separate_halves"):
        PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "adjacency": adj,
                "separate_halves": "yes"})


def test_the_setting_defaults_off():
    assert PANGEOConfig.model_fields["separate_halves"].default is False


def test_borders_of_the_wrong_shape_are_refused_by_the_pipeline():
    df = _panel(4)
    est = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                  "max_supergeo_size": 1, "compute_power": False, "display_graphs": False})
    inputs = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
    with pytest.raises(MlsynthConfigError, match="borders"):
        pipeline.run_pangeo(inputs, max_supergeo_size=1, compute_power=False, borders=np.zeros((3, 3), bool))
    with pytest.raises(MlsynthConfigError, match="borders"):
        pipeline.run_pangeo(inputs, max_supergeo_size=1, compute_power=False,
                            borders=np.triu(np.ones((4, 4), bool), 1))
    assert est is not None


# --------------------------------------------------------------------------- a Q with no design

def _map_with_gaps(labels, apart):
    """Every two markets of ``labels`` share a border, except the pairs of positions in ``apart``."""
    n = len(labels)
    W = np.ones((n, n)) - np.eye(n)
    for i, j in apart:
        W[i, j] = W[j, i] = 0.0
    return pd.DataFrame(W, index=labels, columns=labels)


def _no_pairs_map(labels):
    """Six markets where only 0-2, 1-2, 3-5 and 4-5 share no border. Market 2 can pair with one of 0 and 1, not both,
    so no design of pairs keeps every pair's halves apart, while halves {0, 1} | {2} and {3, 4} | {5} do."""
    return _map_with_gaps(labels, [(0, 2), (1, 2), (3, 5), (4, 5)])


def test_the_automatic_q_skips_a_q_where_no_design_keeps_the_halves_apart():
    df = _panel(6)
    adj = _no_pairs_map(sorted(df["unit"].unique()))
    res = _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=None)
    rows = {row["q"]: row["feasible"] for row in res.metadata["q_sweep"]}
    assert rows == {1: False, 2: True, 3: True}
    assert res.metadata["q_selected"] in (2, 3) and res.max_supergeo_size == res.metadata["q_selected"]
    assert _across(res, adj) == []


def test_the_diagnostic_q_sweep_reports_a_q_where_no_design_keeps_the_halves_apart():
    """compute_q_sweep designs every Q beside the one asked for; a Q where no design keeps the halves apart is
    reported infeasible, and the design asked for is returned."""
    df = _panel(6)
    adj = _no_pairs_map(sorted(df["unit"].unique()))
    res = _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=2, compute_q_sweep=True)
    rows = {row["q"]: row["feasible"] for row in res.metadata["q_sweep"]}
    assert rows == {1: False, 2: True, 3: True}
    assert res.max_supergeo_size == 2 and _across(res, adj) == []


def test_the_automatic_q_skips_a_q_where_a_stratum_has_no_design():
    df = _panel(12, seed=8)
    labels = sorted(df["unit"].unique())
    df["region"] = df["unit"].map({u: ("north" if i < 6 else "south") for i, u in enumerate(labels)})
    adj = pd.DataFrame(0.0, index=labels, columns=labels)
    adj.loc[labels[:6], labels[:6]] = _no_pairs_map(labels[:6]).to_numpy()
    res = _fit(df, adjacency=adj, separate_halves=True, strata="region", max_supergeo_size=None)
    rows = {row["q"]: row["feasible"] for row in res.metadata["q_sweep"]}
    assert rows[1] is False and rows[2] is True
    assert res.metadata["q_selected"] > 1 and _across(res, adj) == []


def test_a_q_where_no_design_keeps_the_halves_apart_raises_the_no_design_error():
    df = _panel(6)
    adj = _no_pairs_map(sorted(df["unit"].unique()))
    with pytest.raises(PangeoNoDesignError, match="no design of arm 'A' at max_supergeo_size=1 keeps every pair's"):
        _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=1)
    assert issubclass(PangeoNoDesignError, MlsynthDataError)


@pytest.mark.parametrize("q", [2, 3])
def test_the_error_names_the_q_it_was_designed_at(q):
    df = _panel(6)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(1.0, index=labels, columns=labels)
    with pytest.raises(PangeoNoDesignError, match=f"no design of arm 'A' at max_supergeo_size={q} "):
        _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=q)


def test_a_stratum_with_no_design_is_named_with_its_q():
    df = _panel(12, seed=8)
    labels = sorted(df["unit"].unique())
    df["region"] = df["unit"].map({u: ("north" if i < 6 else "south") for i, u in enumerate(labels)})
    adj = pd.DataFrame(0.0, index=labels, columns=labels)
    adj.loc[labels[6:], labels[6:]] = 1.0
    with pytest.raises(PangeoNoDesignError, match="no design of stratum 'south' of arm 'A' at max_supergeo_size=2 "):
        _fit(df, adjacency=adj, separate_halves=True, strata="region", max_supergeo_size=2)


def test_the_automatic_q_with_no_design_at_any_q_raises_the_borders():
    df = _panel(6)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(1.0, index=labels, columns=labels)
    with pytest.raises(PangeoNoDesignError, match="keeps every pair's halves apart"):
        _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=None)


def test_a_single_bordering_pair_under_the_automatic_q_raises_the_borders():
    """Two markets that share a border: the sweep holds Q = 1 alone, and it has no design."""
    df = _panel(2)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], index=labels, columns=labels)
    with pytest.raises(PangeoNoDesignError, match="no design of arm 'A' at max_supergeo_size=1"):
        _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=None)


def test_under_the_automatic_q_a_design_not_proved_is_not_a_proof():
    """With a gap left open no Q's design is proved, so none is reported as having no design: the sweep finds no Q,
    and says so, without the borders' error."""
    df = _panel(6)
    labels = sorted(df["unit"].unique())
    adj = pd.DataFrame(1.0, index=labels, columns=labels)
    with pytest.raises(MlsynthEstimationError, match="no feasible Q") as info:
        _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=None, mip_rel_gap=0.5)
    assert not isinstance(info.value, MlsynthDataError)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(n=st.integers(2, 7), seed=st.integers(0, 10 ** 6),
       density=st.sampled_from([0.0, 0.3, 0.6, 0.8, 1.0]))
@example(n=6, seed=0, density=-1.0)   # the map of _no_pairs_map: Q = 1 has no design, Q = 2 and 3 do
def test_the_automatic_q_designs_exactly_the_qs_that_have_a_design(n, seed, density):
    """Over random maps the sweep marks a Q feasible exactly when a fit at that Q returns, chooses among those Qs and
    returns the fit at the Q it chose; when no Q has a design it raises the borders' error, as each fit does."""
    df = _panel(n, seed=seed % 7)
    labels = sorted(df["unit"].unique())
    if density < 0.0:
        adj = _no_pairs_map(labels)
    else:
        U = np.triu(np.random.default_rng(seed).random((n, n)) < density, 1).astype(float)
        adj = pd.DataFrame(U + U.T, index=labels, columns=labels)
    fixed = {}
    for q in range(1, (n + 1) // 2 + 1):
        try:
            fixed[q] = _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=q)
        except PangeoNoDesignError:
            fixed[q] = None
    if all(r is None for r in fixed.values()):
        with pytest.raises(PangeoNoDesignError):
            _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=None)
        return
    res = _fit(df, adjacency=adj, separate_halves=True, max_supergeo_size=None)
    assert {row["q"]: row["feasible"] for row in res.metadata["q_sweep"]} == {q: r is not None for q, r in fixed.items()}
    q = res.metadata["q_selected"]
    assert fixed[q] is not None and _halves(res) == _halves(fixed[q])
    assert _across(res, adj) == []
