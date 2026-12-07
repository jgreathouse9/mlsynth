"""Tests for SYNDES two-way's stop at the resolution of its design cost (PANGEO roadmap, phase 5g, item 3).

Contract. With ``noise_stop_block=L`` the two-way branch and bound stops once its incumbent is within two noises of
the optimum. The noise is estimated once, at the first design the solve holds, as PANGEO estimates it: the design's
one-swap neighbours (a treated unit traded for a control, admissible ones only), their cost differences on the whole
window, and for the closest tenth of them the differences again with each block of ``L`` consecutive periods left
out and the fits redone at the window's penalty; the jackknife standard error of each, and the median over the
closest tenth. The search prunes a node once its certified bound reaches ``(1 - r)`` times the incumbent, with
``r = 2 noise / f(S0)``, so the design it returns lies within ``1 / (1 - r)`` of the optimum, and its bound stays a
bound. Off by default; the solve is then the exact search it was.

The levels:

- the neighbours, the jackknife and the closest tenth (unit, property);
- the noise equals its recomputation by hand, refits hold the window's penalty, and its share of the cost does not
  depend on the outcome's scale (unit, property);
- the search with a relaxation returns a design within it of the optimum, a valid bound, and the exact search when
  the relaxation is zero (unit, property);
- the solve estimates the noise once, at its first design, reports it on the design, and leaves an enumerated size
  exact (smoke, unit, edge);
- the estimator passes the block through, and the config refuses it where there is no two-way search (failure).
"""
from __future__ import annotations

import functools
import math
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.syndes_helpers import branch, noise
from mlsynth.utils.syndes_helpers.branch import CERTIFY_RTOL, branch_and_bound
from mlsynth.utils.syndes_helpers.exact import (
    SubsetFilter,
    _price_exactly,
    solve_synthetic_design_exact,
    solve_synthetic_design_exact_pool,
)
from mlsynth.utils.syndes_helpers.gram import BoundEngine, TwoWayProblem
from mlsynth.utils.syndes_helpers.noise import (
    NOISE_SES,
    DesignNoise,
    NoiseStop,
    check_block,
    closest,
    jackknife_se,
    swaps,
    two_way_noise,
)

SETTINGS = dict(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])

#: Every node bounded, every surviving node lifted: the costs that make the search do the most bounding.
EAGER = dict(price_seconds=1.0, bound_seconds=lambda n: 0.0, lift_seconds=lambda n: 0.0)


def _panel(N=10, T=14, rank=3, noise_sd=0.35, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((T, rank)) @ rng.standard_normal((rank, N))
            + noise_sd * rng.standard_normal((T, N)))


def _shock(N=14, T=12, seed=0):
    """Unit noise around one common shock: costs the window resolves poorly, so the stop has room."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, N)) + 2.0 * rng.standard_normal((T, 1))


def _values(Y, sets, lam):
    return np.asarray(_price_exactly(TwoWayProblem.from_panel(Y, lam=lam), np.asarray(sets, dtype=np.int64))[0])


def _optimum(Y, K, lam):
    sets = np.array(list(combinations(range(Y.shape[1]), K)), dtype=np.int64)
    return float(_values(Y, sets, lam).min())


def _search(Y, K, r=None, **kw):
    problem = TwoWayProblem.from_panel(Y)
    stop = None if r is None else (lambda S: r)
    return branch_and_bound(problem, BoundEngine.from_problem(problem), K, kw.pop("filt", SubsetFilter()),
                            noise=stop, **kw)


# ---------------------------------------------------------------------------------------------- neighbours


class TestSwaps:
    @given(N=st.integers(3, 9), data=st.data())
    @settings(**SETTINGS)
    def test_each_trades_one_treated_unit_for_one_control(self, N, data):
        K = data.draw(st.integers(1, N - 1))
        S = tuple(sorted(data.draw(st.permutations(range(N)))[:K]))
        nb = swaps(S, N)
        assert nb.shape == (K * (N - K), K)
        assert len({tuple(r) for r in nb}) == K * (N - K)
        for row in nb:
            assert list(row) == sorted(row)
            assert len(set(row) - set(S)) == 1 and len(set(S) - set(row)) == 1

    def test_the_order_is_treated_then_control(self):
        assert swaps((1, 3), 4).tolist() == [[0, 3], [2, 3], [0, 1], [1, 2]]

    def test_only_admissible_neighbours_are_kept(self):
        nb = swaps((0, 1), 5, accepts=lambda s: 4 not in s)
        assert nb.tolist() == [[1, 2], [1, 3], [0, 2], [0, 3]]

    def test_no_admissible_neighbour_is_an_empty_block(self):
        nb = swaps((0, 1), 4, accepts=lambda s: False)
        assert nb.shape == (0, 2)


class TestJackknife:
    @given(x=st.lists(st.floats(-1e3, 1e3), min_size=2, max_size=30))
    @settings(**SETTINGS)
    def test_it_is_the_standard_error_of_a_mean(self, x):
        x = np.asarray(x)
        B = x.size
        loo = (x.sum() - x) / (B - 1)
        expected = x.std(ddof=1) / math.sqrt(B)
        assert jackknife_se(loo[:, None])[0] == pytest.approx(expected, rel=1e-9, abs=1e-9)

    def test_it_is_per_column(self):
        d = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
        se = jackknife_se(d)
        assert se[1] == 0.0
        assert se[0] == pytest.approx(math.sqrt(2 / 3 * 8))

    def test_one_block_is_refused(self):
        with pytest.raises(MlsynthDataError, match="two blocks"):
            jackknife_se(np.ones((1, 3)))

    def test_it_matches_pangeos(self):
        from mlsynth.utils.pangeo_helpers.noise import NOISE_SES as PANGEO_SES
        from mlsynth.utils.pangeo_helpers.noise import jackknife_se as pangeo_se
        d = np.random.default_rng(3).standard_normal((9, 4))
        np.testing.assert_allclose(jackknife_se(d), pangeo_se(d.T), rtol=1e-14)   # its blocks are columns
        assert NOISE_SES == PANGEO_SES == 2


class TestClosest:
    def test_the_closest_tenth_by_absolute_difference(self):
        D = np.array([0.5, -0.1, 0.3, 0.2, -0.05])
        assert closest(D, 10).tolist() == [4]
        assert closest(D, 11).tolist() == [4, 1]

    def test_ties_keep_swap_order(self):
        assert closest(np.array([0.2, -0.2, 0.2]), 25).tolist() == [0, 1, 2]

    @given(D=st.lists(st.floats(-10, 10), min_size=1, max_size=40), N=st.integers(2, 60))
    @settings(**SETTINGS)
    def test_it_holds_the_smallest_differences(self, D, N):
        D = np.asarray(D)
        idx = closest(D, N)
        assert idx.size == min(D.size, max(1, math.ceil(N / 10)))
        rest = np.setdiff1d(np.arange(D.size), idx)
        if rest.size:
            assert np.abs(D[idx]).max() <= np.abs(D[rest]).min()


class TestCheckBlock:
    def test_a_block_is_returned_as_an_int(self):
        assert check_block(np.int64(3), 9) == 3

    @pytest.mark.parametrize("bad", [0, -2, 1.5, "7", True, None])
    def test_a_block_that_is_not_a_positive_integer_is_refused(self, bad):
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            check_block(bad, 20)

    def test_fewer_than_two_blocks_are_refused(self):
        with pytest.raises(MlsynthDataError, match="two blocks"):
            check_block(6, 11)
        assert check_block(5, 10) == 5


# ---------------------------------------------------------------------------------------------- the noise


class TestDesignNoise:
    """The noise of any cost, priced on the periods each fit keeps."""

    def test_the_price_is_handed_the_whole_window_then_each_blocks_periods(self):
        T, N, L = 11, 6, 3
        Y, seen = _shock(N=N, T=T), []

        def price(keep, sets):
            seen.append(np.asarray(keep).tolist())
            return _values(Y[keep], sets, 0.3)
        noise.design_noise(T, N, (0, 1), L, price)
        assert seen[0] == list(range(T))
        assert seen[1:] == [[t for t in range(T) if not b * L <= t < (b + 1) * L] for b in range(T // L)]

    def test_the_two_way_noise_is_the_design_noise_of_the_two_way_cost(self):
        Y, S = _shock(N=10, T=12), (2, 5)
        got = noise.design_noise(12, 10, S, 3, lambda keep, sets: _values(Y[keep], sets, 0.4))
        assert got == two_way_noise(Y, S, 0.4, 3)

    def test_a_block_the_window_cannot_hold_is_refused(self):
        with pytest.raises(MlsynthDataError, match="fewer than two blocks"):
            noise.design_noise(5, 6, (0,), 3, lambda keep, sets: np.zeros(len(sets)))


class TestTwoWayNoise:
    def test_it_is_its_recomputation_by_hand(self):
        Y, S, L = _shock(N=12, T=12), (0, 3, 7), 2
        lam = 0.4
        got = two_way_noise(Y, S, lam, L)
        nb = swaps(S, 12)
        full = _values(Y, np.vstack([np.array(S)[None], nb]), lam)
        D = full[1:] - full[0]
        near = np.argsort(np.abs(D), kind="stable")[:2]
        sets = np.vstack([np.array(S)[None], nb[near]])
        d = []
        for b in range(6):
            keep = np.r_[0:2 * b, 2 * b + 2:12]
            v = _values(Y[keep], sets, lam)
            d.append(v[1:] - v[0])
        d = np.asarray(d)
        se = np.sqrt(5 / 6 * ((d - d.mean(0)) ** 2).sum(0))
        assert isinstance(got, DesignNoise)
        assert got.design == S
        assert got.cost == pytest.approx(full[0], rel=1e-12)
        assert got.se == pytest.approx(float(np.median(se)), rel=1e-9)
        assert got.rtol == pytest.approx(NOISE_SES * got.se / got.cost, rel=1e-12)
        assert (got.block, got.blocks, got.neighbours, got.closest) == (2, 6, 27, 2)

    def test_the_last_periods_past_the_blocks_are_in_every_refit(self):
        Y, S = _shock(N=10, T=11), (1, 2)
        a = two_way_noise(Y, S, 0.3, 5)
        Y2 = Y.copy()
        Y2[10] += 3.0                      # the trailing period: in every refit, so in no block's difference
        b = two_way_noise(Y2, S, 0.3, 5)
        assert a.blocks == b.blocks == 2
        assert a.se != b.se                # it moves the costs, and with them the differences

    @given(c=st.floats(1e-3, 1e3), seed=st.integers(0, 50))
    @settings(**SETTINGS)
    def test_its_share_of_the_cost_does_not_depend_on_scale(self, c, seed):
        Y = _shock(N=9, T=10, seed=seed)
        a = two_way_noise(Y, (0, 4), 0.5, 2)
        b = two_way_noise(c * Y, (0, 4), 0.5 * c * c, 2)
        assert b.rtol == pytest.approx(a.rtol, rel=1e-6)

    def test_no_admissible_neighbour_means_no_noise(self):
        assert two_way_noise(_shock(N=6, T=8), (0, 1), 0.5, 2, accepts=lambda s: False) is None

    def test_a_design_of_zero_cost_relaxes_nothing(self):
        Y = _shock(N=5, T=8)
        Y[:, 1] = Y[:, 0]                  # unit 1 is unit 0: the contrast between them is zero
        got = two_way_noise(Y, (0,), 0.0, 2)
        assert got.cost == pytest.approx(0.0, abs=1e-12)
        assert got.rtol <= branch.PRUNE_RTOL      # at rounding level: no wider than the exact search's own prune

    def test_the_noise_is_the_median_over_the_closest(self, monkeypatch):
        seen = []

        def fixed(d):
            seen.append(np.asarray(d).shape)
            return np.array([10.0, 1.0, 2.0])
        monkeypatch.setattr(noise, "jackknife_se", fixed)
        got = two_way_noise(_shock(N=21, T=8), (0, 5), 0.5, 2)
        assert seen == [(4, 3)]            # four blocks, the closest three of 21 units' neighbours
        assert got.se == 2.0

    def test_a_cost_of_exactly_zero_gives_a_gap_of_zero(self):
        got = two_way_noise(np.full((8, 5), 3.0), (0, 2), 0.0, 2)
        assert got.cost == 0.0 and got.se == 0.0
        assert got.rtol == 0.0


class TestNoiseStop:
    def test_it_estimates_once_and_keeps_the_first(self, monkeypatch):
        calls = []
        real = noise.two_way_noise

        def spy(*a, **k):
            calls.append(a[1])
            return real(*a, **k)
        monkeypatch.setattr(noise, "two_way_noise", spy)
        stop = NoiseStop(_shock(N=8, T=8), 0.5, 2)
        r1 = stop((0, 1, 2))
        r2 = stop((3, 4, 5))
        assert r1 == r2 == stop.noise.rtol
        assert calls == [(0, 1, 2)]
        assert stop.noise.design == (0, 1, 2)

    def test_without_a_design_it_relaxes_nothing_and_waits(self):
        stop = NoiseStop(_shock(N=8, T=8), 0.5, 2)
        assert stop(None) == 0.0
        assert stop.noise is None
        assert stop((0, 1)) > 0.0

    def test_without_a_neighbour_it_relaxes_nothing(self):
        stop = NoiseStop(_shock(N=6, T=8), 0.5, 2, accepts=lambda s: False)
        assert stop((0, 1)) == 0.0
        assert stop.noise is None

    def test_a_short_window_is_refused_when_built(self):
        with pytest.raises(MlsynthDataError, match="two blocks"):
            NoiseStop(_shock(N=6, T=8), 0.5, 5)

    @given(calls=st.lists(st.one_of(st.none(), st.sampled_from([(0, 1), (2, 5), (1, 3), (4, 6)])),
                          min_size=1, max_size=6),
           seed=st.integers(0, 20))
    @settings(**SETTINGS)
    def test_any_sequence_of_calls_answers_zero_then_the_first_estimate(self, calls, seed):
        Y = _shock(N=7, T=8, seed=seed)
        stop = NoiseStop(Y, 0.5, 2)
        first = next((S for S in calls if S is not None), None)
        want = None if first is None else two_way_noise(Y, first, 0.5, 2).rtol
        seen = False
        for S in calls:
            seen = seen or S is not None
            assert stop(S) == (want if seen else 0.0)
        assert (stop.noise is None) == (first is None)
        if first is not None:
            assert stop.noise.design == first


# ---------------------------------------------------------------------------------------------- the search


class TestRelaxedSearch:
    def test_no_relaxation_is_the_exact_search(self):
        Y = _panel(N=10, T=14, seed=1)
        a, b = _search(Y, 4, **EAGER), _search(Y, 4, r=0.0, **EAGER)
        assert tuple(a.treated) == tuple(b.treated)
        assert (a.value, a.lower, a.nodes, a.lifts, a.certified) == (b.value, b.lower, b.nodes, b.lifts, b.certified)
        assert b.rtol == branch.PRUNE_RTOL

    def test_the_relaxation_is_asked_once_with_the_first_incumbent(self):
        Y, seen = _panel(N=10, T=14, seed=2), []
        problem = TwoWayProblem.from_panel(Y)

        def stop(S):
            seen.append(None if S is None else tuple(int(i) for i in S))
            return 0.05
        out = branch_and_bound(problem, BoundEngine.from_problem(problem), 4, SubsetFilter(), noise=stop, **EAGER)
        assert len(seen) == 1 and seen[0] is not None and len(seen[0]) == 4
        assert out.rtol == 0.05

    def test_with_no_admissible_seed_it_is_asked_without_one(self):
        Y, seen = _panel(N=8, T=12, seed=3), []
        problem = TwoWayProblem.from_panel(Y)
        cut = _optimum(Y, 3, problem.lam) * 0.5          # below the optimum: no design beats it

        def stop(S):
            seen.append(S)
            return 0.0
        out = branch_and_bound(problem, BoundEngine.from_problem(problem), 3, SubsetFilter(), noise=stop,
                               cutoff=cut, **EAGER)
        assert seen == [None]
        assert out.treated is None

    def test_a_relaxation_of_one_returns_the_best_seed_at_the_root(self):
        Y = _shock(N=14, T=12, seed=4)
        out = _search(Y, 5, r=1.0, **EAGER)
        assert out.nodes <= 1
        assert out.certified and out.lower <= out.value

    def test_the_lift_aims_at_the_relaxed_target(self, monkeypatch):
        targets = []
        real = branch.lift

        def spy(*a, target=None, **k):
            targets.append(target)
            return real(*a, target=target, **k)
        monkeypatch.setattr(branch, "lift", spy)
        Y = _shock(N=12, T=12, seed=5)
        out = _search(Y, 5, r=0.02, **EAGER)
        assert targets, "no node was lifted"
        problem = TwoWayProblem.from_panel(Y)
        alpha = BoundEngine.from_problem(problem).alpha
        costs = _values(Y, np.array(list(combinations(range(12), 5))), problem.lam)
        # each target is 4 alpha / (f(S) (1 - r)) for an incumbent S the search held: a design's
        # cost, at or above the final value, not that cost moved by the gap
        for t in targets:
            assert t is not None
            held = 4.0 * alpha / (t * (1 - 0.02))
            assert held >= out.value * (1 - 1e-12)
            assert np.min(np.abs(costs - held)) <= 1e-9 * held

    def test_its_certificate_reads_the_relaxed_gap(self):
        Y = _shock(N=14, T=12, seed=6)
        out = _search(Y, 5, r=0.3, **EAGER)
        assert out.certified
        assert out.value - out.lower <= 0.3 * out.value * (1 + 1e-12)
        assert out.value - out.lower > CERTIFY_RTOL * out.value     # it did stop short of a proof

    @given(seed=st.integers(0, 10_000), K=st.integers(2, 5), r=st.floats(0.0, 0.6))
    @settings(**SETTINGS)
    def test_the_design_is_within_the_relaxation_of_the_optimum(self, seed, K, r):
        Y = _shock(N=9, T=10, seed=seed)
        lam = TwoWayProblem.from_panel(Y).lam
        opt = _optimum(Y, K, lam)
        out = _search(Y, K, r=r, **EAGER)
        assert out.lower <= opt * (1 + 1e-9) + 1e-12
        assert out.value >= opt * (1 - 1e-9)
        assert out.value <= opt / (1 - r) * (1 + 1e-9) + 1e-12
        if out.certified:
            assert out.value - out.lower <= max(r, CERTIFY_RTOL) * out.value * (1 + 1e-9) + 1e-12


# ---------------------------------------------------------------------------------------------- the solve


def _branching(Y, K, **kw):
    return solve_synthetic_design_exact(Y, K, candidate_limit=1, **kw)


NOISE_KEYS = ("noise_se", "noise_gap", "noise_block", "noise_blocks", "noise_neighbours")


class TestSolve:
    def test_the_stop_is_off_by_default(self):
        raw = _branching(_shock(seed=7), 5).raw_results
        assert all(raw[k] is None for k in NOISE_KEYS)

    def test_the_design_carries_its_noise_and_lies_within_its_gap(self):
        Y = _shock(seed=8)
        exact = _branching(Y, 5)
        stopped = _branching(Y, 5, noise_block=2)
        raw = stopped.raw_results
        assert raw["noise_block"] == 2 and raw["noise_blocks"] == 6 and raw["noise_neighbours"] == 5 * 9
        assert raw["noise_se"] > 0.0
        assert raw["noise_gap"] > 0.0
        assert raw["certified"]
        assert stopped.objective_value <= exact.objective_value / (1 - raw["noise_gap"]) * (1 + 1e-9)
        assert raw["lower_bound"] <= exact.objective_value * (1 + 1e-9)

    def test_the_gap_is_two_noises_over_the_first_designs_cost(self, monkeypatch):
        seen = []
        real = noise.two_way_noise

        def spy(*a, **k):
            out = real(*a, **k)
            seen.append(out)
            return out
        monkeypatch.setattr(noise, "two_way_noise", spy)
        raw = _branching(_shock(seed=9), 5, noise_block=3).raw_results
        assert len(seen) == 1
        assert raw["noise_se"] == seen[0].se
        assert raw["noise_gap"] == pytest.approx(2 * seen[0].se / seen[0].cost, rel=1e-12)

    def test_an_enumerated_size_stays_exact_and_reports_no_noise(self):
        Y = _shock(N=9, seed=10)
        a = solve_synthetic_design_exact(Y, 3)
        b = solve_synthetic_design_exact(Y, 3, noise_block=2)
        assert tuple(a.selected_unit_indices) == tuple(b.selected_unit_indices)
        assert all(b.raw_results[k] is None for k in NOISE_KEYS)

    def test_every_size_shares_one_estimate(self, monkeypatch):
        calls = []
        real = noise.two_way_noise

        def spy(*a, **k):
            calls.append(a[1])
            return real(*a, **k)
        monkeypatch.setattr(noise, "two_way_noise", spy)
        design = solve_synthetic_design_exact(_shock(N=10, seed=11), None, candidate_limit=1, noise_block=2)
        assert len(calls) == 1
        assert design.raw_results["noise_gap"] > 0.0

    def test_with_every_size_the_estimate_comes_before_any_search(self, monkeypatch):
        """At the swap search's design, which bounds every size, not at the first size's seed."""
        events = []
        real_noise, real_bnb = noise.two_way_noise, branch.branch_and_bound

        def spy_noise(*a, **k):
            events.append(("noise", a[1]))
            return real_noise(*a, **k)

        def spy_bnb(*a, **k):
            events.append(("search", None))
            return real_bnb(*a, **k)
        monkeypatch.setattr(noise, "two_way_noise", spy_noise)
        monkeypatch.setattr(branch, "branch_and_bound", spy_bnb)
        solve_synthetic_design_exact(_shock(N=10, seed=11), None, candidate_limit=1, noise_block=2)
        assert events[0][0] == "noise" and events[1][0] == "search"
        assert [e for e, _ in events].count("noise") == 1

    def test_a_short_window_is_refused_before_any_search(self, monkeypatch):
        monkeypatch.setattr(branch, "branch_and_bound", lambda *a, **k: pytest.fail("searched"))
        with pytest.raises(MlsynthDataError, match="two blocks"):
            _branching(_shock(T=12), 5, noise_block=7)

    def test_an_invalid_block_is_refused(self):
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            _branching(_shock(), 5, noise_block=0)

    def test_restrictions_keep_the_neighbours_admissible(self):
        from mlsynth.utils.syndes_helpers.restrictions import DesignRestrictions
        Y = _shock(seed=12)
        rest = DesignRestrictions(forbidden=[0, 1, 2])
        design = _branching(Y, 4, noise_block=2, restrictions=rest)
        assert not set(design.selected_unit_indices) & {0, 1, 2}
        assert design.raw_results["noise_neighbours"] == 4 * (14 - 4 - 3)

    def test_each_design_of_a_pool_carries_its_noise(self):
        pool = solve_synthetic_design_exact_pool(_shock(seed=13), 5, top_K=2, candidate_limit=1, noise_block=2)
        assert len(pool) == 2
        assert all(d.raw_results["noise_gap"] is not None for d in pool)


# ---------------------------------------------------------------------------------------------- the estimator


def _frame(Y, n_post=3):
    T, N = Y.shape
    rng = np.random.default_rng(0)
    post = rng.standard_normal((n_post, N)) + Y[-1]
    full = np.vstack([Y, post])
    return pd.DataFrame([{"unit": f"u{j:02d}", "time": t, "y": float(full[t, j]), "post": int(t >= T)}
                         for j in range(N) for t in range(T + n_post)])


def _cfg(Y, **over):
    cfg = {"df": _frame(Y), "outcome": "y", "unitid": "unit", "time": "time", "K": 5,
           "mode": "two_way_global", "post_col": "post", "run_inference": False}
    cfg.update(over)
    return cfg


class TestEstimator:
    def test_it_reaches_the_design(self, monkeypatch):
        from mlsynth import SYNDES
        import mlsynth.estimators.syndes as est
        monkeypatch.setattr(est, "solve_synthetic_design_exact",
                            functools.partial(solve_synthetic_design_exact, candidate_limit=1))
        res = SYNDES(_cfg(_shock(seed=14), noise_stop_block=2)).fit()
        raw = res.design.raw_results
        assert raw["noise_block"] == 2 and raw["noise_gap"] > 0.0
        assert np.isfinite(res.design.objective_value)

    def test_the_config_takes_the_stop_off_by_default(self):
        from mlsynth.utils.syndes_helpers.config import SYNDESConfig
        assert SYNDESConfig(**_cfg(_shock())).noise_stop_block is None
        assert SYNDESConfig(**_cfg(_shock(), noise_stop_block=7)).noise_stop_block == 7

    @pytest.mark.parametrize("bad", [0, -2, 1.5, "7", True])
    def test_a_block_that_is_not_a_positive_integer_is_refused(self, bad):
        from mlsynth import SYNDES
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            SYNDES(_cfg(_shock(), noise_stop_block=bad))

    @pytest.mark.parametrize("over", [dict(backend="mip"), dict(mode="one_way_global")])
    def test_the_stop_is_refused_without_a_two_way_search(self, over):
        from mlsynth import SYNDES
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            SYNDES(_cfg(_shock(), noise_stop_block=2, **over))
