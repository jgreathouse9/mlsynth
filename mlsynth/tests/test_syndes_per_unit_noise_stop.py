"""Tests for SYNDES per-unit's stop at the resolution of its design cost (PANGEO roadmap, phase 5g, item 3).

Contract. With ``noise_stop_block=L`` the per-unit branch and bound stops once its incumbent is within two noises of
the optimum: the two-way search's rule (:mod:`mlsynth.utils.syndes_helpers.noise`) on the per-unit cost
``f(S) = (1/K) sum_{i in S} phi_i(S^c)``. The search runs exact until its work reaches ``NOISE_AFTER`` modelled
seconds (the design-noise study's probe), and the noise is then estimated once, at the design it holds (or at the
first it finds after), from the design's one-swap neighbours that have a cost, with every unit's donor exclusions
in every refit; a search that closes or stops sooner never estimates it. The search
discards a node once its bound reaches ``(1 - r)`` times the incumbent, ``r = 2 noise / f(S0)``, so the design it
returns lies within ``1 / (1 - r)`` of the optimum; the smallest bound it discarded that way enters the lower bound,
which stays a bound. Off by default; the search is then the exact search it was.

The levels:

- the per-unit noise equals its recomputation by hand, holds the donor exclusions in every refit, leaves out the
  neighbours without a pool, and its share of the cost does not depend on the outcome's scale (unit, edge,
  property);
- the stop asks the estimate it is built with (unit);
- the search with a relaxation returns a design within it of the optimum and a valid bound, stopped or not at its
  work limit, and the exact search when the relaxation is zero (unit, property);
- it asks for the relaxation once its work reaches the point, at the design it then holds, and never when it
  closes or stops sooner (unit, property);
- the solve reports the estimate on the design, refuses a block the window cannot hold before it searches, and
  keeps restrictions in the neighbours (smoke, unit, edge, failure);
- the estimator passes the block to the per-unit exact solve, and the config accepts it there (failure).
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
from mlsynth.utils.syndes_helpers import noise, per_unit_exact
from mlsynth.utils.syndes_helpers.exact import SubsetFilter
from mlsynth.utils.syndes_helpers.noise import NOISE_SES, DesignNoise, NoiseStop, per_unit_noise, swaps
from mlsynth.utils.syndes_helpers.per_unit_exact import (
    WORK_LIMIT,
    UnitFits,
    _price,
    solve_per_unit_exact,
    solve_per_unit_exact_pool,
)

SETTINGS = dict(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _shock(N=12, T=12, seed=0):
    """Unit noise around one common shock: costs the window resolves poorly, so the stop has room."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, N)) + 2.0 * rng.standard_normal((T, 1))


def _costs(Y, sets, lam, excluded=None):
    fits = UnitFits(Y, lam, excluded)
    return np.array([_price(fits, tuple(int(i) for i in S)) for S in sets])


def _optimum(Y, K, lam):
    return float(_costs(Y, combinations(range(Y.shape[1]), K), lam).min())


def _search(Y, K, r=None, lam=0.3, filt=None, work_limit=WORK_LIMIT, after=0.0):
    """The search, exact without ``r``; with it, relaxed by ``r`` from the point ``after`` (at once by default)."""
    stop = None if r is None else (lambda S: r)
    return per_unit_exact._search(UnitFits(Y, lam), K, filt or SubsetFilter(), work_limit, noise=stop,
                                  noise_after=after)


def _seed(Y, K, lam):
    """The search's first design without restrictions: the K best root fits."""
    fits = UnitFits(Y, lam)
    return tuple(sorted(int(u) for u in np.argsort(fits.root_value, kind="stable")[:K]))


# ---------------------------------------------------------------------------------------------- the noise


class TestPerUnitNoise:
    def test_it_is_its_recomputation_by_hand(self):
        Y, S, L, lam = _shock(N=12, T=12), (0, 3, 7), 2, 0.4
        got = per_unit_noise(Y, S, lam, L)
        nb = swaps(S, 12)
        full = _costs(Y, np.vstack([np.array(S)[None], nb]), lam)
        D = full[1:] - full[0]
        near = np.argsort(np.abs(D), kind="stable")[:2]
        sets = np.vstack([np.array(S)[None], nb[near]])
        d = []
        for b in range(6):
            keep = np.r_[0:2 * b, 2 * b + 2:12]
            v = _costs(Y[keep], sets, lam)
            d.append(v[1:] - v[0])
        d = np.asarray(d)
        se = np.sqrt(5 / 6 * ((d - d.mean(0)) ** 2).sum(0))
        assert isinstance(got, DesignNoise)
        assert got.design == S
        assert got.cost == pytest.approx(full[0], rel=1e-12)
        assert got.se == pytest.approx(float(np.median(se)), rel=1e-9)
        assert got.rtol == pytest.approx(NOISE_SES * got.se / got.cost, rel=1e-12)
        assert (got.block, got.blocks, got.neighbours, got.closest) == (2, 6, 27, 2)

    def test_it_is_not_the_two_way_noise(self):
        Y, S = _shock(N=12, T=12, seed=1), (0, 3, 7)
        a, b = per_unit_noise(Y, S, 0.4, 2), noise.two_way_noise(Y, S, 0.4, 2)
        assert a.cost != pytest.approx(b.cost, rel=1e-3)

    def test_donor_exclusions_hold_in_every_refit(self):
        Y, S, L, lam = _shock(N=10, T=12, seed=2), (0, 3, 6), 3, 0.4
        excl = {0: frozenset({1, 2}), 3: frozenset({4, 5}), 6: frozenset({7})}
        got = per_unit_noise(Y, S, lam, L, excluded=excl)
        nb = swaps(S, 10)
        full = _costs(Y, np.vstack([np.array(S)[None], nb]), lam, excl)
        D = full[1:] - full[0]
        near = np.argsort(np.abs(D), kind="stable")[:1]
        sets = np.vstack([np.array(S)[None], nb[near]])
        d = []
        for b in range(4):
            keep = np.r_[0:3 * b, 3 * b + 3:12]
            v = _costs(Y[keep], sets, lam, excl)
            d.append(v[1:] - v[0])
        d = np.asarray(d)
        se = np.sqrt(3 / 4 * ((d - d.mean(0)) ** 2).sum(0))
        assert got.cost == pytest.approx(full[0], rel=1e-12)
        assert got.se == pytest.approx(float(np.median(se)), rel=1e-9)
        assert got.cost != pytest.approx(per_unit_noise(Y, S, lam, L).cost, rel=1e-6)   # the exclusions bind

    def test_a_neighbour_without_a_pool_is_left_out(self):
        # unit 2's donors are 0 and 1 alone, so the neighbour that treats 0, 1 and 2 leaves it none
        Y = _shock(N=6, T=8, seed=3)
        excl = {2: frozenset({3, 4, 5})}
        got = per_unit_noise(Y, (0, 1, 3), 0.4, 2, excluded=excl)
        assert got.neighbours == 3 * 3 - 1
        assert np.isfinite(got.se) and np.isfinite(got.rtol)

    def test_with_only_neighbours_without_a_pool_there_is_no_noise(self):
        Y = _shock(N=6, T=8, seed=3)
        excl = {2: frozenset({3, 4, 5})}
        assert per_unit_noise(Y, (0, 1, 3), 0.4, 2, accepts=lambda s: s == (0, 1, 2), excluded=excl) is None

    def test_a_design_without_a_pool_has_no_noise(self):
        Y = _shock(N=6, T=8, seed=3)
        assert per_unit_noise(Y, (0, 1, 2), 0.4, 2, excluded={2: frozenset({3, 4, 5})}) is None

    def test_no_admissible_neighbour_means_no_noise(self):
        assert per_unit_noise(_shock(N=6, T=8), (0, 1), 0.5, 2, accepts=lambda s: False) is None

    @given(c=st.floats(1e-3, 1e3), seed=st.integers(0, 50))
    @settings(**SETTINGS)
    def test_its_share_of_the_cost_does_not_depend_on_scale(self, c, seed):
        Y = _shock(N=8, T=10, seed=seed)
        a = per_unit_noise(Y, (0, 4), 0.5, 2)
        b = per_unit_noise(c * Y, (0, 4), 0.5 * c * c, 2)
        assert b.rtol == pytest.approx(a.rtol, rel=1e-5, abs=1e-12)

    def test_a_cost_of_exactly_zero_gives_a_gap_of_zero(self):
        got = per_unit_noise(np.full((8, 5), 3.0), (0, 2), 0.0, 2)
        assert got.cost == 0.0 and got.se == 0.0
        assert got.rtol == 0.0

    def test_a_short_window_is_refused(self):
        with pytest.raises(MlsynthDataError, match="two blocks"):
            per_unit_noise(_shock(N=6, T=8), (0, 1), 0.5, 5)


class TestStopWithAnEstimate:
    def test_it_asks_the_estimate_it_is_built_with(self):
        Y, S = _shock(N=8, T=8, seed=4), (0, 1, 2)
        stop = NoiseStop(Y, 0.5, 2, estimate=per_unit_noise)
        assert stop(S) == per_unit_noise(Y, S, 0.5, 2).rtol
        assert stop.noise.cost == pytest.approx(per_unit_noise(Y, S, 0.5, 2).cost)

    def test_by_default_it_is_the_two_way_estimate(self):
        Y, S = _shock(N=8, T=8, seed=4), (0, 1, 2)
        assert NoiseStop(Y, 0.5, 2)(S) == noise.two_way_noise(Y, S, 0.5, 2).rtol


# ---------------------------------------------------------------------------------------------- the search


class TestRelaxedSearch:
    def test_no_relaxation_is_the_exact_search(self):
        Y = _shock(N=12, T=12, seed=5)
        a, b = _search(Y, 5), _search(Y, 5, r=0.0)
        assert a.treated == b.treated
        assert (a.value, a.lower_bound, a.nodes, a.closed) == (b.value, b.lower_bound, b.nodes, b.closed)
        assert a.rtol == b.rtol == 0.0

    def test_asked_at_once_it_is_asked_at_the_seed(self):
        Y, seen = _shock(N=12, T=12, seed=6), []

        def stop(S):
            seen.append(tuple(S))
            return 0.05
        out = per_unit_exact._search(UnitFits(Y, 0.3), 5, SubsetFilter(), WORK_LIMIT, noise=stop, noise_after=0.0)
        assert seen == [_seed(Y, 5, 0.3)]
        assert out.rtol == 0.05

    def test_asked_at_once_without_an_admissible_seed_it_is_asked_at_the_first_incumbent(self):
        Y, seen = _shock(N=10, T=12, seed=7), []
        seed = _seed(Y, 4, 0.3)
        filt = SubsetFilter.build(None, None, None, [np.array(seed)], N=10)
        costs = {S: c for S, c in zip(combinations(range(10), 4),
                                      _costs(Y, combinations(range(10), 4), 0.3))}

        def stop(S):
            seen.append(tuple(S))
            return 0.0
        out = per_unit_exact._search(UnitFits(Y, 0.3), 4, filt, WORK_LIMIT, noise=stop, noise_after=0.0)
        assert len(seen) == 1 and seen[0] != seed and len(seen[0]) == 4
        assert costs[seen[0]] >= out.value - 1e-12              # a design the search held
        assert out.treated != seed

    def test_a_relaxation_of_one_returns_the_seed_at_the_root(self):
        Y = _shock(N=12, T=12, seed=8)
        out = _search(Y, 5, r=1.0)
        assert out.nodes == 1
        assert out.treated == _seed(Y, 5, 0.3)
        assert out.closed and out.lower_bound <= out.value

    def test_its_lower_bound_takes_the_bounds_it_discarded(self):
        Y = _shock(N=12, T=12, seed=9)
        out = _search(Y, 6, r=0.3)
        opt = _optimum(Y, 6, 0.3)
        assert out.closed
        assert out.lower_bound <= opt * (1 + 1e-12)
        assert out.value - out.lower_bound <= 0.3 * out.value * (1 + 1e-12)
        assert out.value - out.lower_bound > 1e-9 * out.value        # it did stop short of a proof

    def test_the_stop_spends_fewer_nodes(self):
        Y = _shock(N=14, T=12, seed=10)
        assert _search(Y, 7, r=0.2).nodes < _search(Y, 7).nodes

    @given(seed=st.integers(0, 10_000), K=st.integers(2, 6), r=st.floats(0.0, 0.6),
           limit=st.sampled_from([1e-3, 0.02, WORK_LIMIT]), after=st.sampled_from([0.0, 2e-3, 0.01, 1.0]))
    @settings(**SETTINGS)
    def test_the_design_is_within_the_relaxation_of_the_optimum(self, seed, K, r, limit, after):
        Y = _shock(N=9, T=10, seed=seed)
        opt = _optimum(Y, K, 0.3)
        out = _search(Y, K, r=r, work_limit=limit, after=after)
        assert out.lower_bound <= opt * (1 + 1e-9) + 1e-12
        assert out.value >= opt * (1 - 1e-9)
        if out.closed:
            assert out.value <= opt / (1 - r) * (1 + 1e-9) + 1e-12
            assert out.value - out.lower_bound <= r * out.value * (1 + 1e-9) + 1e-12


class TestWhereItIsAsked:
    """The search runs exact until its work reaches the point, then asks once, at the design it holds."""

    @pytest.mark.parametrize("N, K, seed, share, moved", [(14, 7, 18, 0.5, True), (12, 5, 6, 0.3, False)])
    def test_it_is_asked_once_at_the_design_held_when_its_work_reaches_the_point(self, N, K, seed, share, moved):
        Y, seen = _shock(N=N, T=12, seed=seed), []
        after = share * _search(Y, K).work
        held = _search(Y, K, work_limit=after)        # the exact search stopped at the point
        assert not held.closed
        assert (held.treated != _seed(Y, K, 0.3)) is moved     # the first case can tell the point from the seed

        def stop(S):
            seen.append(tuple(S))
            return 0.05
        out = per_unit_exact._search(UnitFits(Y, 0.3), K, SubsetFilter(), WORK_LIMIT, noise=stop,
                                     noise_after=after)
        assert seen == [held.treated]
        assert out.rtol == 0.05 and out.closed

    def test_a_search_that_closes_before_the_point_is_never_asked(self):
        Y = _shock(N=12, T=12, seed=5)
        exact = _search(Y, 5)
        out = per_unit_exact._search(UnitFits(Y, 0.3), 5, SubsetFilter(), WORK_LIMIT,
                                     noise=lambda S: pytest.fail("asked"), noise_after=2.0 * exact.work)
        assert (out.treated, out.value, out.lower_bound, out.nodes, out.closed, out.rtol) == \
            (exact.treated, exact.value, exact.lower_bound, exact.nodes, exact.closed, 0.0)

    def test_a_search_stopped_before_the_point_is_never_asked(self):
        Y = _shock(N=14, T=12, seed=18)
        limit = 0.3 * _search(Y, 7).work
        exact = _search(Y, 7, work_limit=limit)
        out = per_unit_exact._search(UnitFits(Y, 0.3), 7, SubsetFilter(), limit,
                                     noise=lambda S: pytest.fail("asked"), noise_after=limit)
        assert not out.closed and out.rtol == 0.0
        assert (out.treated, out.lower_bound, out.nodes) == (exact.treated, exact.lower_bound, exact.nodes)

    @given(seed=st.integers(0, 10_000), K=st.integers(2, 6), share=st.floats(0.0, 2.0))
    @settings(**SETTINGS)
    def test_it_is_asked_at_most_once_and_only_past_the_point(self, seed, K, share):
        Y, seen = _shock(N=9, T=10, seed=seed), []
        exact = _search(Y, K)
        after = share * exact.work
        out = per_unit_exact._search(UnitFits(Y, 0.3), K, SubsetFilter(), WORK_LIMIT,
                                     noise=lambda S: seen.append(tuple(S)) or 0.1, noise_after=after)
        assert len(seen) <= 1
        if seen:
            assert seen == [_search(Y, K, work_limit=after).treated]
            assert out.rtol == 0.1
        else:
            assert out.rtol == 0.0 and (out.treated, out.nodes) == (exact.treated, exact.nodes)


# ---------------------------------------------------------------------------------------------- the solve


NOISE_KEYS = ("noise_se", "noise_gap", "noise_block", "noise_blocks", "noise_neighbours")


@pytest.fixture
def asked_at_once(monkeypatch):
    """The solve's stop asked at the search's first design: these panels close well inside the default point."""
    monkeypatch.setattr(per_unit_exact, "NOISE_AFTER", 0.0)


class TestSolve:
    def test_the_point_is_the_studys_probe(self):
        assert per_unit_exact.NOISE_AFTER == 1.0

    def test_a_search_that_closes_within_the_point_estimates_nothing(self, monkeypatch):
        monkeypatch.setattr(per_unit_exact, "per_unit_noise", lambda *a, **k: pytest.fail("estimated"))
        Y = _shock(seed=11)
        exact, stopped = solve_per_unit_exact(Y, 5), solve_per_unit_exact(Y, 5, noise_block=2)
        assert exact.raw_results["work"] < per_unit_exact.NOISE_AFTER
        assert all(stopped.raw_results[k] is None for k in NOISE_KEYS)
        assert list(stopped.selected_unit_indices) == list(exact.selected_unit_indices)
        assert stopped.raw_results["n_nodes"] == exact.raw_results["n_nodes"]
        assert stopped.raw_results["certified"]

    def test_the_noise_is_estimated_at_the_design_held_at_the_point(self, monkeypatch):
        seen = []
        real = noise.per_unit_noise

        def spy(*a, **k):
            out = real(*a, **k)
            seen.append(out)
            return out
        monkeypatch.setattr(per_unit_exact, "per_unit_noise", spy)
        Y, K = _shock(N=14, seed=18), 7
        lam = per_unit_exact.estimate_lambda(Y)
        after = 0.5 * per_unit_exact._search(UnitFits(Y, lam), K, SubsetFilter(), WORK_LIMIT).work
        held = per_unit_exact._search(UnitFits(Y, lam), K, SubsetFilter(), after)
        monkeypatch.setattr(per_unit_exact, "NOISE_AFTER", after)
        raw = solve_per_unit_exact(Y, K, noise_block=2).raw_results
        assert [n.design for n in seen] == [held.treated]
        assert raw["noise_se"] == seen[0].se

    def test_the_stop_is_off_by_default(self):
        raw = solve_per_unit_exact(_shock(seed=11), 5).raw_results
        assert all(raw[k] is None for k in NOISE_KEYS)

    @pytest.mark.usefixtures("asked_at_once")
    def test_the_design_carries_its_noise_and_lies_within_its_gap(self):
        Y = _shock(N=14, seed=12)
        exact = solve_per_unit_exact(Y, 7)
        stopped = solve_per_unit_exact(Y, 7, noise_block=2)
        raw = stopped.raw_results
        assert raw["noise_block"] == 2 and raw["noise_blocks"] == 6 and raw["noise_neighbours"] == 7 * 7
        assert raw["noise_se"] > 0.0 and raw["noise_gap"] > 0.0
        assert raw["certified"] and stopped.solve_outcome.status == "optimal"
        assert stopped.objective_value <= exact.objective_value / (1 - raw["noise_gap"]) * (1 + 1e-9)
        assert raw["lower_bound"] <= exact.objective_value * (1 + 1e-9)
        assert stopped.solve_outcome.dual_bound == raw["lower_bound"]
        assert raw["n_nodes"] < exact.raw_results["n_nodes"]

    @pytest.mark.usefixtures("asked_at_once")
    def test_asked_at_once_the_gap_is_two_noises_over_the_seeds_cost(self, monkeypatch):
        seen = []
        real = noise.per_unit_noise

        def spy(*a, **k):
            out = real(*a, **k)
            seen.append(out)
            return out
        monkeypatch.setattr(per_unit_exact, "per_unit_noise", spy)
        Y = _shock(seed=13)
        lam = per_unit_exact.estimate_lambda(Y)
        raw = solve_per_unit_exact(Y, 5, noise_block=3).raw_results
        assert len(seen) == 1
        assert seen[0].design == _seed(Y, 5, lam)
        assert raw["noise_se"] == seen[0].se
        assert raw["noise_gap"] == pytest.approx(2 * seen[0].se / seen[0].cost, rel=1e-12)

    def test_a_short_window_is_refused_before_any_search(self, monkeypatch):
        monkeypatch.setattr(per_unit_exact, "_search", lambda *a, **k: pytest.fail("searched"))
        with pytest.raises(MlsynthDataError, match="two blocks"):
            solve_per_unit_exact(_shock(T=12), 5, noise_block=7)

    @pytest.mark.parametrize("bad", [0, -2, 1.5, "7", True])
    def test_an_invalid_block_is_refused(self, bad):
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            solve_per_unit_exact(_shock(), 5, noise_block=bad)

    @pytest.mark.usefixtures("asked_at_once")
    def test_restrictions_keep_the_neighbours_admissible(self):
        from mlsynth.utils.syndes_helpers.restrictions import DesignRestrictions
        design = solve_per_unit_exact(_shock(seed=14), 4, noise_block=2,
                                      restrictions=DesignRestrictions(forbidden=[0, 1, 2]))
        assert not set(design.selected_unit_indices) & {0, 1, 2}
        assert design.raw_results["noise_neighbours"] == 4 * (12 - 4 - 3)

    @pytest.mark.usefixtures("asked_at_once")
    def test_donor_exclusions_reach_the_estimate(self, monkeypatch):
        from mlsynth.utils.syndes_helpers.restrictions import DesignRestrictions
        seen = []
        real = noise.per_unit_noise

        def spy(*a, **k):
            seen.append(k.get("excluded"))
            return real(*a, **k)
        monkeypatch.setattr(per_unit_exact, "per_unit_noise", spy)
        rest = DesignRestrictions(donor_exclusion=[(0, 5), (0, 6), (3, 1)])
        solve_per_unit_exact(_shock(seed=15), 4, noise_block=2, restrictions=rest)
        assert seen == [{0: frozenset({5, 6}), 3: frozenset({1})}]

    @pytest.mark.usefixtures("asked_at_once")
    def test_each_design_of_a_pool_carries_its_noise(self):
        pool = solve_per_unit_exact_pool(_shock(seed=16), 5, top_K=2, noise_block=2)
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
           "mode": "per_unit", "post_col": "post", "run_inference": False}
    cfg.update(over)
    return cfg


class TestEstimator:
    @pytest.mark.usefixtures("asked_at_once")
    def test_it_reaches_the_design(self):
        from mlsynth import SYNDES
        res = SYNDES(_cfg(_shock(seed=17), noise_stop_block=2)).fit()
        raw = res.design.raw_results
        assert raw["noise_block"] == 2 and raw["noise_gap"] > 0.0
        assert np.isfinite(res.design.objective_value)

    def test_without_it_the_design_reports_no_noise(self):
        from mlsynth import SYNDES
        raw = SYNDES(_cfg(_shock(seed=17))).fit().design.raw_results
        assert all(raw[k] is None for k in NOISE_KEYS)

    @pytest.mark.parametrize("over", [dict(backend="mip"), dict(mode="one_way_global")])
    def test_the_stop_is_refused_without_an_exact_two_way_or_per_unit_search(self, over):
        from mlsynth import SYNDES
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            SYNDES(_cfg(_shock(), noise_stop_block=2, **over))
