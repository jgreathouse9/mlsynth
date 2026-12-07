"""Tests for MAREX's stop at the resolution of its design cost (PANGEO roadmap, phase 5g, item 3).

Contract. With ``noise_stop_block=L`` MAREX's branch and bound (the exact backend above its candidate limit) stops
once its incumbent is within two noises of the optimum: SYNDES's rule (:mod:`mlsynth.utils.syndes_helpers.noise`) on
MAREX's cost, the treated fit plus the control fit, ``g(S) + h(C(S))``. The noise is estimated once, at the search's
first incumbent, from the design's admissible one-swap neighbours that have a control pool, each fit holding the
donor exclusions and the linear penalties. A refit leaves out a block of ``L`` consecutive periods and weights the
periods left by ``T / (T - L)``, so the periods keep the whole window's share of the cost next to the covariate
rows, which are in every fit at weight one. The search discards a node or a set once its bound reaches ``(1 - r)``
times the incumbent, ``r = 2 noise / f(S0)``, so the design it returns lies within ``1 / (1 - r)`` of the optimum;
the smallest bound it discarded that way enters the certificate's lower bound, which stays a bound. Off by default;
the search is then the exact search it was.

The levels:

- the MAREX noise equals its recomputation by hand, weights the periods and not the covariate rows, holds the donor
  exclusions and the penalties in every refit, leaves out the neighbours without a control pool, and its share of
  the cost does not depend on the outcome's scale (unit, edge, property);
- the search with a relaxation returns a design within it of the optimum and a certificate that brackets the
  optimum, stopped or not at its work limit, and the exact search when the relaxation is zero (unit, property);
- it asks for the relaxation once, at its first incumbent, and refuses a pool of designs (unit, failure);
- the exact solve builds the stop before it searches, reports the estimate on the cluster's search summary, and
  leaves a cluster it enumerates exact (smoke, unit, edge, failure);
- the estimator passes the block through, and the config refuses it where there is no branch and bound to stop
  (smoke, failure).
"""
from __future__ import annotations

import itertools
import logging
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import MAREX
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.tests.test_marex_branch import (ALWAYS_LIFT, NEVER_LIFT, UNIT_COSTS, _brute, _close, _objective,
                                            _pool, _problem)
from mlsynth.tests.test_marex_exact_backend import _cfg, _panel
from mlsynth.utils.marex_helpers import branch as branch_mod
from mlsynth.utils.marex_helpers import exact as exact_mod
from mlsynth.utils.marex_helpers import noise as marex_noise_mod
from mlsynth.utils.marex_helpers.branch import branch_and_bound
from mlsynth.utils.marex_helpers.config import MAREXConfig
from mlsynth.utils.marex_helpers.exact import side_fit
from mlsynth.utils.marex_helpers.noise import marex_noise, noise_stop
from mlsynth.utils.syndes_helpers.exact import SubsetFilter
from mlsynth.utils.syndes_helpers.noise import NOISE_SES, DesignNoise, NoiseStop, swaps

SETTINGS = dict(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _shock(n=9, T=12, seed=0, covariates=0):
    """Markets around one common shock, the target their mean: costs the window resolves poorly, so the stop has
    room. ``covariates`` rows below the ``T`` periods."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((T, n)) + 2.0 * rng.standard_normal((T, 1))
    if covariates:
        B = np.vstack([B, rng.uniform(0, 3, (covariates, n))])
    return B, B.mean(axis=1)


def _cost(B, A, S, lin_t=None, lin_c=None, donors=()):
    f = _objective(B, A, S, lin_t, lin_c, donors)
    return math.inf if f is None else f


def _weighted(B, A, T, keep, reweight=True):
    """``B`` and ``A`` with the periods ``keep`` weighted by ``T / len(keep)`` (by one without ``reweight``) and the
    rows below ``T`` at one."""
    w = np.zeros(B.shape[0])
    w[np.asarray(keep)] = T / len(keep) if reweight else 1.0
    w[T:] = 1.0
    rows = w > 0
    return B[rows] * np.sqrt(w[rows])[:, None], A[rows] * np.sqrt(w[rows])


def _by_hand(B, A, T, S, L, lin_t=None, lin_c=None, donors=(), accepts=None, reweight=True):
    """The noise of ``S``, recomputed from its definition."""
    n = B.shape[1]
    nb = swaps(S, n, accepts)
    full = np.array([_cost(B, A, s, lin_t, lin_c, donors) for s in [tuple(S)] + [tuple(r) for r in nb]])
    has = np.isfinite(full[1:])
    nb, D = nb[has], full[1:][has] - full[0]
    near = np.argsort(np.abs(D), kind="stable")[:max(1, math.ceil(n / 10))]
    sets = [tuple(S)] + [tuple(nb[i]) for i in near]
    nblocks = T // L
    d = []
    for b in range(nblocks):
        keep = np.r_[0:b * L, (b + 1) * L:T]
        Bw, Aw = _weighted(B, A, T, keep, reweight)
        v = np.array([_cost(Bw, Aw, s, lin_t, lin_c, donors) for s in sets])
        d.append(v[1:] - v[0])
    d = np.asarray(d)
    se = np.sqrt((nblocks - 1) / nblocks * ((d - d.mean(0)) ** 2).sum(0))
    return full[0], float(np.median(se)), int(has.sum()), len(near)


def _search(B, A, sizes, r=None, **kw):
    kw.setdefault("filt", SubsetFilter())
    stop = None if r is None else (lambda S: r)
    return branch_and_bound(B, A, sizes, noise=stop, **kw)


# ---------------------------------------------------------------------------------------------- the noise


class TestMarexNoise:
    def test_it_is_its_recomputation_by_hand(self):
        B, A = _shock(n=10, T=12)
        S, L = (1, 4, 7), 3
        got = marex_noise(B, A, 12, S, L)
        cost, se, nb, near = _by_hand(B, A, 12, S, L)
        assert isinstance(got, DesignNoise)
        assert got.design == S
        assert got.cost == pytest.approx(cost, rel=1e-9)
        assert got.se == pytest.approx(se, rel=1e-6)
        assert got.rtol == pytest.approx(NOISE_SES * got.se / got.cost, rel=1e-12)
        assert (got.block, got.blocks, got.neighbours, got.closest) == (3, 4, nb, near) == (3, 4, 21, 1)

    def test_it_holds_the_penalties_and_the_exclusions_in_every_refit(self):
        B, A = _shock(n=10, T=12, seed=3)
        rng = np.random.default_rng(3)
        lin_t, lin_c = rng.uniform(0, 2, 10), rng.uniform(0, 2, 10)
        donors = ((1, 5), (4, 8))
        S, L = (1, 4), 2
        got = marex_noise(B, A, 12, S, L, linear_treated=lin_t, linear_control=lin_c, donor_exclusion=donors)
        cost, se, nb, near = _by_hand(B, A, 12, S, L, lin_t, lin_c, donors)
        assert got.cost == pytest.approx(cost, rel=1e-9)
        assert got.se == pytest.approx(se, rel=1e-6)
        assert got.neighbours == nb
        plain = marex_noise(B, A, 12, S, L)
        assert plain.se != pytest.approx(got.se, rel=1e-6)

    def test_the_covariate_rows_are_in_every_refit_at_weight_one(self):
        B, A = _shock(n=9, T=10, seed=5, covariates=3)
        S, L = (0, 2), 2
        got = marex_noise(B, A, 10, S, L)
        cost, se, _, _ = _by_hand(B, A, 10, S, L)
        assert got.cost == pytest.approx(cost, rel=1e-9)
        assert got.se == pytest.approx(se, rel=1e-6)
        periods = marex_noise(B[:10], A[:10], 10, S, L)
        assert periods.se != pytest.approx(got.se, rel=1e-6)

    def test_the_periods_left_carry_the_whole_windows_weight(self):
        # With the period rows unweighted, a refit's periods lose a share of the cost to the covariate rows and
        # the penalties; the noise is then not the recomputation's.
        B, A = _shock(n=9, T=10, seed=6, covariates=2)
        lin = np.random.default_rng(6).uniform(0, 4, 9)
        S, L = (3, 5), 5
        got = marex_noise(B, A, 10, S, L, linear_treated=lin, linear_control=lin)
        _, se, _, _ = _by_hand(B, A, 10, S, L, lin, lin)
        _, unweighted, _, _ = _by_hand(B, A, 10, S, L, lin, lin, reweight=False)
        assert got.se == pytest.approx(se, rel=1e-6)
        assert unweighted != pytest.approx(se, rel=1e-3)

    def test_the_last_periods_past_the_blocks_are_in_every_refit(self):
        B, A = _shock(n=8, T=11, seed=2)
        a = marex_noise(B, A, 11, (1, 2), 5)
        B2 = B.copy()
        B2[10, 3] += 4.0
        b = marex_noise(B2, B2.mean(axis=1), 11, (1, 2), 5)
        assert a.blocks == b.blocks == 2
        assert a.se != b.se

    def test_a_neighbour_without_a_control_pool_is_left_out(self):
        B, A = _shock(n=5, T=8, seed=1)
        donors = ((0, 1), (0, 2), (0, 3), (0, 4))   # market 0 treated leaves no control
        got = marex_noise(B, A, 8, (1,), 2, donor_exclusion=donors)
        assert got.neighbours == 3                # 1 -> 2, 3, 4; 1 -> 0 has no pool
        assert got.neighbours == _by_hand(B, A, 8, (1,), 2, donors=donors)[2]

    def test_a_design_without_a_control_pool_has_no_noise(self):
        B, A = _shock(n=4, T=8, seed=1)
        assert marex_noise(B, A, 8, (0,), 2, donor_exclusion=((0, 1), (0, 2), (0, 3))) is None

    def test_no_admissible_neighbour_means_no_noise(self):
        B, A = _shock(n=6, T=8)
        assert marex_noise(B, A, 8, (0, 1), 2, accepts=lambda s: False) is None

    def test_the_neighbours_are_the_admissible_ones(self):
        B, A = _shock(n=8, T=10, seed=4)
        filt = SubsetFilter(forbidden=frozenset({5, 6}))
        got = marex_noise(B, A, 10, (0, 1), 2, accepts=filt.accepts)
        assert got.neighbours == 2 * 4            # 0 or 1 traded for 2, 3, 4 or 7
        assert got.neighbours == _by_hand(B, A, 10, (0, 1), 2, accepts=filt.accepts)[2]

    @given(c=st.floats(1e-3, 1e3), seed=st.integers(0, 50), cov=st.integers(0, 2), linear=st.booleans())
    @settings(**SETTINGS)
    def test_its_share_of_the_cost_does_not_depend_on_scale(self, c, seed, cov, linear):
        B, A = _shock(n=8, T=10, seed=seed, covariates=cov)
        lin = np.random.default_rng(seed).uniform(0, 2, 8) if linear else None
        a = marex_noise(B, A, 10, (0, 4), 2, linear_treated=lin, linear_control=lin)
        lin2 = None if lin is None else c * c * lin
        b = marex_noise(c * B, c * A, 10, (0, 4), 2, linear_treated=lin2, linear_control=lin2)
        assert b.rtol == pytest.approx(a.rtol, rel=1e-5)

    @pytest.mark.parametrize("T", [0, 13, 2.5, True])
    def test_a_window_the_rows_cannot_hold_is_refused(self, T):
        B, A = _shock(n=6, T=12)
        # The message names the window, not the block: True read as one period fails later, on the block.
        with pytest.raises(MlsynthDataError, match="whole number of periods"):
            marex_noise(B, A, T, (0,), 2)

    def test_a_block_the_window_cannot_hold_is_refused(self):
        B, A = _shock(n=6, T=6, covariates=4)
        with pytest.raises(MlsynthDataError, match="fewer than two blocks"):
            marex_noise(B, A, 6, (0,), 4)


class TestNoiseStop:
    def test_it_estimates_the_marex_noise_once_at_the_first_design(self):
        B, A = _shock(n=8, T=10, seed=7, covariates=1)
        lin = np.random.default_rng(7).uniform(0, 1, 8)
        stop = noise_stop(B, A, 10, 2, linear_treated=lin, linear_control=lin, donor_exclusion=((0, 5),))
        assert isinstance(stop, NoiseStop)
        r = stop((0, 3))
        want = marex_noise(B, A, 10, (0, 3), 2, linear_treated=lin, linear_control=lin,
                           donor_exclusion=((0, 5),))
        assert stop.noise == want and r == want.rtol
        assert stop((1, 2)) == r and stop.noise.design == (0, 3)

    def test_it_keeps_the_neighbours_the_filter_admits(self):
        B, A = _shock(n=8, T=10, seed=7)
        ok = lambda S: 4 not in S                # noqa: E731
        stop = noise_stop(B, A, 10, 2, accepts=ok)
        stop((0, 3))
        assert stop.noise == marex_noise(B, A, 10, (0, 3), 2, accepts=ok)
        assert stop.noise.neighbours == 2 * 5     # (0, 3) has 2 x 6 swaps, 2 of them into market 4

    def test_a_block_the_window_cannot_hold_is_refused_when_it_is_built(self):
        B, A = _shock(n=6, T=6, covariates=4)
        with pytest.raises(MlsynthDataError, match="fewer than two blocks"):
            noise_stop(B, A, 6, 4)

    @pytest.mark.parametrize("block", [0, -1, 2.0, True])
    def test_a_block_that_is_not_a_positive_integer_is_refused(self, block):
        B, A = _shock(n=6, T=12)
        with pytest.raises(MlsynthConfigError, match="positive integer"):
            noise_stop(B, A, 12, block)


# ---------------------------------------------------------------------------------------------- the search


class TestRelaxedSearch:
    def test_a_relaxation_of_zero_is_the_exact_search(self):
        B, A = _shock(n=9, T=12, seed=1)
        a = _search(B, A, [3], **ALWAYS_LIFT)
        b = _search(B, A, [3], r=0.0, **ALWAYS_LIFT)
        assert [d.treated for d in a.designs] == [d.treated for d in b.designs]
        assert (a.lifts, a.priced, a.open) == (b.lifts, b.priced, b.open)
        assert a.certificate == b.certificate

    def test_the_stop_is_off_by_default(self, monkeypatch):
        calls = []
        real = marex_noise_mod.marex_noise
        monkeypatch.setattr(marex_noise_mod, "marex_noise", lambda *a, **k: calls.append(1) or real(*a, **k))
        B, A = _shock(n=8, T=10)
        _search(B, A, [3], **ALWAYS_LIFT)
        assert calls == []

    def test_it_is_asked_once_at_the_first_incumbent(self, monkeypatch):
        offers, asked = [], []
        real = branch_mod._TopK

        class Spy(real):
            def offer(self, d):
                offers.append(d.treated)
                return super().offer(d)
        monkeypatch.setattr(branch_mod, "_TopK", Spy)

        def stop(S):
            asked.append((S, len(offers)))
            return 0.0                    # the exact search from here, so it offers more designs
        B, A = _shock(n=9, T=12, seed=7)  # a panel whose exact search offers eight designs
        branch_and_bound(B, A, [3], filt=SubsetFilter(), noise=stop, **NEVER_LIFT)
        assert len(offers) > 1
        assert asked == [(offers[0], 1)]

    def test_the_relaxation_is_logged_with_verbose_on(self, caplog):
        B, A = _shock(n=9, T=12, seed=7)
        with caplog.at_level(logging.INFO, logger=branch_mod.__name__):
            _search(B, A, [3], r=0.125, verbose=True, **NEVER_LIFT)
        lines = [r.getMessage() for r in caplog.records if r.name == branch_mod.__name__]
        assert sum("noise stop" in s for s in lines) == 1
        assert any("r = 0.125" in s for s in lines)

    def test_the_stop_is_silent_by_default(self, caplog, capsys):
        B, A = _shock(n=9, T=12, seed=7)
        with caplog.at_level(logging.DEBUG):
            _search(B, A, [3], r=0.125, **NEVER_LIFT)
        assert not [r for r in caplog.records if r.name == branch_mod.__name__]
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""

    @pytest.mark.parametrize("costs", [ALWAYS_LIFT, NEVER_LIFT], ids=["bounded", "priced"])
    def test_a_relaxation_of_one_returns_the_first_incumbent(self, monkeypatch, costs):
        offers = []
        real = branch_mod._TopK

        class Spy(real):
            def offer(self, d):
                offers.append(d.treated)
                return super().offer(d)
        monkeypatch.setattr(branch_mod, "_TopK", Spy)
        B, A = _shock(n=9, T=12, seed=7)
        _search(B, A, [3], **costs)
        assert len(offers) > 1                    # the exact search improves on its first design here
        offers.clear()
        fits, asked = [], []
        real_fit = branch_mod.side_fit
        monkeypatch.setattr(branch_mod, "side_fit", lambda *a, **k: (fits.append(bool(asked)), real_fit(*a, **k))[1])
        res = branch_and_bound(B, A, [3], filt=SubsetFilter(), noise=lambda S: asked.append(S) or 1.0, **costs)
        assert offers == [res.designs[0].treated]
        # Every set after the first design goes on its bound, unfitted: on the priced path the exact search fits
        # seven more here, each a solve.
        assert not any(fits)
        assert res.closed
        assert res.certificate.lower <= _brute(B, A, [3])[0][0] * (1 + 1e-12)

    def test_the_stop_saves_bounds_on_a_panel_it_cannot_resolve(self):
        B, A = _shock(n=10, T=12, seed=4)
        exact = _search(B, A, [4], **ALWAYS_LIFT)
        stopped = _search(B, A, [4], r=0.3, **ALWAYS_LIFT)
        assert stopped.lifts < exact.lifts
        assert stopped.designs[0].value <= exact.designs[0].value / (1 - 0.3) * (1 + 1e-12)

    @pytest.mark.parametrize("costs", [ALWAYS_LIFT, NEVER_LIFT], ids=["bounded", "priced"])
    def test_a_design_above_the_optimum_keeps_a_lower_bound_under_it(self, costs):
        # The stop returns a design dearer than the optimum; the bound it discarded under its cut is the one that
        # keeps the certificate's lower bound under the optimum.
        hits = 0
        for seed in range(40):
            B, A = _shock(n=9, T=10, seed=seed)
            best = _brute(B, A, [3])[0][0]
            res = _search(B, A, [3], r=0.3, **costs)
            if res.designs[0].value > best * (1 + 1e-9):
                hits += 1
                assert res.certificate.lower <= best * (1 + 1e-12)
        assert hits > 0

    def test_a_pool_of_designs_is_refused(self):
        B, A = _shock(n=8, T=10)
        with pytest.raises(MlsynthConfigError, match="top_k"):
            _search(B, A, [3], r=0.1, top_k=2, **ALWAYS_LIFT)

    @given(seed=st.integers(0, 10**6), n=st.integers(5, 9), m=st.integers(1, 3), r=st.sampled_from([0.05, 0.15,
           0.3, 0.6]), linear=st.booleans(), donor=st.booleans(), forced=st.booleans(), lift=st.booleans())
    @settings(**SETTINGS)
    def test_the_design_is_within_the_relaxation_of_the_optimum(self, seed, n, m, r, linear, donor, forced, lift):
        m = min(m, n - 2)
        B, A = _shock(n=n, T=10, seed=seed)
        rng = np.random.default_rng(seed + 1)
        lin_t = rng.uniform(0, 2, n) if linear else None
        lin_c = rng.uniform(0, 2, n) if linear else None
        donors = ((0, n - 1),) if donor else ()
        filt = SubsetFilter(forced_in=frozenset({1}) if forced else frozenset())
        truth = _brute(B, A, [m], filt, lin_t, lin_c, donors)
        if not truth:
            return
        best = truth[0][0]
        res = _search(B, A, [m], r=r, filt=filt, linear_treated=lin_t, linear_control=lin_c,
                      donor_exclusion=donors, **(ALWAYS_LIFT if lift else NEVER_LIFT))
        d, c = res.designs[0], res.certificate
        assert res.closed
        assert filt.accepts(d.treated)
        assert _close(_cost(B, A, d.treated, lin_t, lin_c, donors), d.value)
        assert d.value <= best / (1 - r) * (1 + 1e-9) + 1e-12
        assert c.lower <= best * (1 + 1e-12) + 1e-300
        assert d.value <= c.upper * (1 + 1e-12)
        assert c.lower >= (1 - r) * c.upper * (1 - 1e-9) - 1e-12

    @given(seed=st.integers(0, 10**6), n=st.integers(6, 9), m=st.integers(2, 3), r=st.sampled_from([0.05, 0.3]),
           limit=st.floats(0.5, 20.0))
    @settings(**SETTINGS)
    def test_the_certificate_brackets_the_optimum_at_any_limit(self, seed, n, m, r, limit):
        B, A = _shock(n=n, T=10, seed=seed)
        best = _brute(B, A, [m])[0][0]
        try:
            res = _search(B, A, [m], r=r, work_limit=limit, **UNIT_COSTS)
        except exact_mod.SearchNotClosed:
            return
        d, c = res.designs[0], res.certificate
        assert c.lower <= best * (1 + 1e-12) + 1e-300
        assert best <= d.value * (1 + 1e-12) and d.value <= c.upper * (1 + 1e-12)
        if res.closed:
            assert d.value <= best / (1 - r) * (1 + 1e-9) + 1e-12


# ---------------------------------------------------------------------------------------------- the solve


def _low_limit(monkeypatch, limit=10):
    monkeypatch.setattr(exact_mod, "CANDIDATE_LIMIT", limit)


class TestSolve:
    def test_the_estimate_is_on_the_clusters_search_summary(self, monkeypatch):
        df, T0 = _panel(J=9)
        _low_limit(monkeypatch)
        res = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, noise_stop_block=2))).fit()
        nz = res.search.noise
        assert isinstance(nz, DesignNoise)
        assert nz.block == 2 and nz.blocks == T0 // 2
        assert 0.0 < nz.rtol == pytest.approx(NOISE_SES * nz.se / nz.cost, rel=1e-12)
        assert len(nz.design) == 3

    def test_the_design_is_within_the_relaxation_of_the_exact_one(self, monkeypatch):
        df, T0 = _panel(J=9)
        want = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3))).fit()
        _low_limit(monkeypatch)
        got = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, noise_stop_block=2, certify=True))).fit()
        r = got.search.noise.rtol
        assert got.globres.objective <= want.globres.objective / (1 - r) * (1 + 1e-9)
        assert got.certificate.lower <= want.globres.objective * (1 + 1e-12)

    def test_the_noise_is_estimated_on_the_clusters_markets_and_periods(self, monkeypatch):
        seen = []
        real = marex_noise_mod.noise_stop

        def spy(B, A, T, block, **kw):
            seen.append((B.shape, T, block))
            return real(B, A, T, block, **kw)
        monkeypatch.setattr(marex_noise_mod, "noise_stop", spy)
        df, T0 = _panel(J=9, covariate=True)
        _low_limit(monkeypatch)
        MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, noise_stop_block=2, covariates=["x"]))).fit()
        assert seen == [((T0 + 1, 9), T0, 2)]

    def test_the_stop_is_built_on_the_searchs_own_problem(self, monkeypatch):
        stops, searches = [], []
        real_stop, real_search = marex_noise_mod.noise_stop, branch_mod.branch_and_bound

        def stop_spy(*a, **k):
            stops.append((a, k))
            return real_stop(*a, **k)

        def search_spy(*a, **k):
            searches.append((a, k))
            return real_search(*a, **k)
        monkeypatch.setattr(marex_noise_mod, "noise_stop", stop_spy)
        monkeypatch.setattr(branch_mod, "branch_and_bound", search_spy)
        df, T0 = _panel(J=9)
        labels = [f"u{j}" for j in range(9)]
        adj = pd.DataFrame(0.0, index=labels, columns=labels)
        for a, b in [("u0", "u4"), ("u1", "u5")]:
            adj.loc[a, b] = adj.loc[b, a] = 1.0
        _low_limit(monkeypatch)
        MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, design="penalized", lambda1=0.3, lambda2=0.1,
                                 not_to_be_treated=["u8"], adjacency=adj, spillover_threshold=0.5,
                                 exclude_bordering_donors=True, noise_stop_block=2))).fit()
        (sa, sk), (ba, bk) = stops[0], searches[0]
        assert sa[0] is ba[0] and sa[1] is ba[1]
        for name in ("linear_treated", "linear_control", "donor_exclusion"):
            assert sk[name] is bk[name]
        assert sk["linear_treated"] is not None and len(sk["donor_exclusion"]) > 0
        assert sk["accepts"] == bk["filt"].accepts
        assert not sk["accepts"]((8, 0, 1))
        assert bk["noise"] is not None

    def test_a_cluster_it_enumerates_is_exact_and_estimates_nothing(self):
        df, T0 = _panel(J=9)
        want = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3))).fit()
        got = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, noise_stop_block=2))).fit()
        assert got.search.noise is None
        assert got.globres.objective == want.globres.objective

    def test_without_the_block_nothing_is_estimated(self, monkeypatch):
        df, T0 = _panel(J=9)
        _low_limit(monkeypatch)
        res = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3))).fit()
        assert res.search.noise is None

    @pytest.mark.parametrize("searched", [True, False], ids=["branch-and-bound", "enumerated"])
    def test_a_block_the_window_cannot_hold_is_refused_before_the_search(self, monkeypatch, searched):
        def never(*a, **k):
            raise AssertionError("searched")
        df, T0 = _panel(J=9)
        if searched:
            _low_limit(monkeypatch)
        monkeypatch.setattr(branch_mod, "branch_and_bound", never)
        monkeypatch.setattr(exact_mod, "search_cluster", never)
        with pytest.raises(MlsynthDataError, match="fewer than two blocks"):
            MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, noise_stop_block=T0))).fit()


    def test_a_direct_search_refuses_a_budget_across_clusters(self):
        Y = np.random.default_rng(0).normal(size=(9, 14)) + 20.0     # markets by periods
        clusters = np.repeat([0, 1], [4, 5])
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            exact_mod.solve_design_exact(Y, 10, clusters, m_eq=1, noise_stop_block=2,
                                         market_costs=np.ones(9), max_total_cost=6.0)

    def test_a_direct_search_refuses_a_pool(self):
        Y = np.random.default_rng(0).normal(size=(9, 14)) + 20.0
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            exact_mod.solve_design_exact_pool(Y, 10, np.zeros(9, dtype=int), m_eq=1, top_K=2,
                                              noise_stop_block=2)

    def test_two_clusters_report_the_noise_that_bounds_the_whole_design(self, monkeypatch):
        df, T0 = _panel(J=10, region_sizes=[5, 5])     # units u0..u9, the panel's indices 0..9
        _low_limit(monkeypatch, limit=5)                # each cluster's 10 sets go to the branch and bound
        res = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=2, cluster="region", noise_stop_block=2))).fit()
        per = [c.search.noise for c in res.clusters.values()]
        assert all(isinstance(nz, DesignNoise) for nz in per)
        assert res.search.noise == max(per, key=lambda nz: nz.rtol)
        # each cluster's design in the panel's own unit indices: one cluster's markets each
        assert sorted(frozenset(nz.design) <= frozenset(range(5)) for nz in per) == [False, True]
        assert all(frozenset(nz.design) <= frozenset(range(5)) or frozenset(nz.design) <= frozenset(range(5, 10))
                   for nz in per)


class TestConfig:
    def test_the_default_is_off(self):
        df, T0 = _panel(J=9)
        assert MAREXConfig(**_cfg(df, T0, "exact", m_eq=3)).noise_stop_block is None

    @pytest.mark.parametrize("over, match", [
        (dict(backend="mip"), "backend='exact'"),
        (dict(backend="exact", top_K=2), "top_K"),
        (dict(backend="exact", design="weakly_targeted", beta=1.0), "weakly_targeted"),
    ])
    def test_it_is_refused_where_there_is_no_branch_and_bound_to_stop(self, over, match):
        df, T0 = _panel(J=9)
        backend = over.pop("backend")
        with pytest.raises(MlsynthConfigError, match=match):
            MAREXConfig(**_cfg(df, T0, backend, m_eq=3, noise_stop_block=2, **over))

    @pytest.mark.parametrize("block", [0, -2, 2.5, True, "2"])
    def test_a_block_that_is_not_a_positive_integer_is_refused(self, block):
        df, T0 = _panel(J=9)
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            MAREX(_cfg(df, T0, "exact", m_eq=3, noise_stop_block=block))

    def test_a_budget_across_clusters_is_refused(self):
        df, T0 = _panel(J=9, region_sizes=[4, 5])
        with pytest.raises(MlsynthConfigError, match="noise_stop_block"):
            MAREXConfig(**_cfg(df.assign(cost=1.0), T0, "exact", m_eq=1, cluster="region",
                               market_cost_col="cost", max_total_cost=6.0, noise_stop_block=2))

    def test_a_budget_in_one_cluster_is_kept(self):
        df, T0 = _panel(J=9)
        cfg = MAREXConfig(**_cfg(df.assign(cost=1.0, region=0), T0, "exact", m_eq=1, cluster="region",
                                 market_cost_col="cost", max_total_cost=6.0, noise_stop_block=2))
        assert cfg.noise_stop_block == 2
