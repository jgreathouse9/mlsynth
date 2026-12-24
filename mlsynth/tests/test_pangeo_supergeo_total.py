"""PANGEO with the supergeo paper's objective (roadmap phase 0b).

``objective="supergeo_total"`` scores a split by the squared difference of the
halves' totals over the estimation window (Chen, Doudchenko, Jiang, Stein and
Ying, "Supergeo design: generalized matching for geographic experiments",
arXiv:2301.12044, the objective of their eq. 3 with sums, no level shift, no
trajectory). With pairs (Q = 1) the design is a matching, and under this
objective the matching that pairs neighbours in sorted order of the totals is
optimal, which gives the MIP an exact oracle. With groups (Q >= 2, each half
at most Q markets) the problem is NP-hard already for groups of three (their
Theorem 5), so there is no closed form; the oracle is the exhaustive optimum
over every partition, in exact rational arithmetic.

Layers per agents/agents_tests.md: the score (unit and property), the MIP
against the oracle (property and fixed instances), the groups against the
exhaustive oracle (property, fixed instances, edges, the streamed and
automatic-strata paths, the Q sweep), the backend routing, the configuration
and estimation failures, and an end-to-end smoke test.
"""

from __future__ import annotations

import itertools
from fractions import Fraction as Fr
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns
from mlsynth.utils.pangeo_helpers import mip as pmip
from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs, run_pangeo
from mlsynth.utils.pangeo_helpers.parallelism import best_split, enumerate_candidate_pairs

# The cross-version CI jobs do not install highspy; its cases run where it is.
HAS_HIGHSPY = pmip._highspy_available()
BACKENDS = ["cvxpy", "highspy"] if HAS_HIGHSPY else ["cvxpy"]
needs_highspy = pytest.mark.skipif(not HAS_HIGHSPY, reason="highspy is not installed")


def _long(Y: np.ndarray) -> pd.DataFrame:
    """A one-arm long panel from a units x periods matrix."""
    n, T = Y.shape
    return pd.DataFrame({
        "unit": np.repeat([f"u{i:02d}" for i in range(n)], T),
        "time": np.tile(np.arange(T), n),
        "sales": Y.ravel(),
        "arm": "A",
    })


def _design(Y, frac_E=0.7, backend="cvxpy"):
    inp = prepare_pangeo_inputs(_long(Y), "sales", "arm", "unit", "time")
    res = run_pangeo(inp, max_supergeo_size=1, fast=False,
                     objective="supergeo_total", frac_E=frac_E,
                     compute_power=False, mip_backend=backend)
    return inp, res


def _sorted_pairing_cost(z: np.ndarray) -> float:
    """The optimal pairing's cost: neighbours in sorted order."""
    s = np.sort(z)
    return float(((s[1::2] - s[0::2]) ** 2).sum())


def _pairs_of(res, inp):
    pos = {name: i for i, name in enumerate(inp.unit_names)}
    return sorted(tuple(sorted(pos[u] for u in p.treatment + p.control))
                  for p in res.arm_designs["A"].pairs)


def _totals(Y, res):
    return Y[:, :res.metadata["n_estimation"]].sum(axis=1)


# ----------------------------------------------------------------------
# Layer 1: the score
# ----------------------------------------------------------------------

class TestScore:
    def test_a_pair_scores_the_squared_difference_of_totals(self):
        Y = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 5.0]])
        score, a, b = best_split(np.array([0, 1]), Y, max_size=1,
                                 objective="supergeo_total")
        assert score == pytest.approx((6.0 - 9.0) ** 2)
        assert sorted(a + b) == [0, 1]

    def test_the_level_is_balanced_not_removed(self):
        """Two parallel paths a level apart are a perfect DiD pair and a poor
        supergeo pair: the paper's objective balances the level."""
        base = np.array([1.0, 3.0, 2.0, 5.0])
        Y = np.vstack([base, base + 2.0])
        ss, _, _ = best_split(np.array([0, 1]), Y, max_size=1, objective="ss_res")
        tot, _, _ = best_split(np.array([0, 1]), Y, max_size=1,
                               objective="supergeo_total")
        assert ss == pytest.approx(0.0, abs=1e-12)
        assert tot == pytest.approx((2.0 * 4) ** 2)

    def test_unit_weights_do_not_enter_the_score(self):
        Y = np.array([[1.0, 2.0], [4.0, 4.0]])
        w = np.array([10.0, 0.5])
        s1, _, _ = best_split(np.array([0, 1]), Y, max_size=1,
                              objective="supergeo_total")
        s2, _, _ = best_split(np.array([0, 1]), Y, max_size=1,
                              objective="supergeo_total", unit_weights=w)
        assert s1 == s2 == pytest.approx(25.0)

    @settings(max_examples=100, deadline=None)
    @given(seed=st.integers(0, 10**9), T=st.integers(1, 8),
           c=st.floats(-50, 50), k=st.floats(0.1, 10))
    def test_score_invariants(self, seed, T, c, k):
        """A pair's score is (z_i - z_j)^2: symmetric, unchanged by a common
        shift of every period, scaled by k^2 when the data are."""
        Y = np.random.default_rng(seed).normal(100, 20, (2, T))
        f = lambda M, m: best_split(m, M, max_size=1,
                                    objective="supergeo_total")[0]
        s = f(Y, np.array([0, 1]))
        z = Y.sum(axis=1)
        assert s == pytest.approx((z[0] - z[1]) ** 2, rel=1e-9, abs=1e-9)
        assert f(Y, np.array([1, 0])) == pytest.approx(s, rel=1e-9, abs=1e-9)
        assert f(Y + c, np.array([0, 1])) == pytest.approx(s, rel=1e-6, abs=1e-6)
        assert f(k * Y, np.array([0, 1])) == pytest.approx(k * k * s, rel=1e-9,
                                                           abs=1e-9)


# ----------------------------------------------------------------------
# Layer 3: the MIP against the sorted-pairing oracle
# ----------------------------------------------------------------------

# HiGHS stops at its default relative MIP gap, 1e-4; the base runs as shipped.
HIGHS_REL_GAP = 1e-4


class TestAgainstTheOracle:
    @settings(max_examples=40, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(seed=st.integers(0, 10**9), half=st.integers(1, 7),
           T=st.integers(2, 12), backend=st.sampled_from(BACKENDS))
    def test_the_mip_reaches_the_sorted_pairing(self, seed, half, T, backend):
        """Every unit is in exactly one pair, and the design's cost is the
        sorted pairing's, within HiGHS's default gap; the sorted pairing is
        optimal, so it is also a lower bound."""
        Y = np.random.default_rng(seed).lognormal(4, 0.6, (2 * half, T))
        inp, res = _design(Y, backend=backend)
        pairs = _pairs_of(res, inp)
        assert sorted(u for p in pairs for u in p) == list(range(2 * half))
        assert all(len(p) == 2 for p in pairs)
        z = _totals(Y, res)
        cost = float(sum((z[i] - z[j]) ** 2 for i, j in pairs))
        best = _sorted_pairing_cost(z)
        assert best - 1e-9 * (1 + best) <= cost <= best * (1 + HIGHS_REL_GAP) + 1e-9
        diag = res.metadata["solver_diagnostics"]["A"]
        assert diag["objective_value"] == pytest.approx(cost, rel=1e-6, abs=1e-6)

    def test_a_fixed_instance_gives_the_sorted_pairs(self):
        z = np.array([10.0, 31.0, 12.0, 50.0, 29.0, 47.0])
        Y = np.column_stack([z / 2, z / 2])
        inp, res = _design(Y, frac_E=0.99)
        assert res.metadata["n_estimation"] == 2
        assert _pairs_of(res, inp) == [(0, 2), (1, 4), (3, 5)]

    def test_only_the_estimation_window_is_balanced(self):
        """Totals over the estimation window decide the pairs; the held-out
        tail does not enter (here it would pair the units the other way)."""
        e = np.array([[10.0], [11.0], [20.0], [21.0]])
        tail = np.array([[0.0], [100.0], [100.0], [0.0]])
        Y = np.hstack([np.repeat(e, 7, axis=1), np.repeat(tail, 3, axis=1)])
        inp, res = _design(Y, frac_E=0.7)
        assert res.metadata["n_estimation"] == 7
        assert _pairs_of(res, inp) == [(0, 1), (2, 3)]

    def test_two_units_make_one_pair(self):
        inp, res = _design(np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]))
        assert _pairs_of(res, inp) == [(0, 1)]

    def test_equal_totals_cost_nothing(self):
        Y = np.tile(np.array([2.0, 5.0, 1.0]), (4, 1))
        inp, res = _design(Y)
        assert res.metadata["solver_diagnostics"]["A"]["objective_value"] == \
            pytest.approx(0.0, abs=1e-9)

    def test_an_odd_arm_has_no_cover(self):
        """As shipped, PANGEO covers every unit, so pairs on an odd arm are
        infeasible and the MIP reports it."""
        Y = np.random.default_rng(0).normal(100, 10, (5, 6))
        with pytest.raises(MlsynthEstimationError):
            _design(Y)


# ----------------------------------------------------------------------
# Groups (Q >= 2) against the exhaustive oracle
# ----------------------------------------------------------------------

def _exact_totals(Y, n_E):
    """Each unit's total over the estimation window, exactly (as rationals)."""
    return [sum((Fr(float(v)) for v in Y[i, :n_E]), Fr(0)) for i in range(Y.shape[0])]


def _group_score(z, g, Q):
    """The least (Z_A - Z_B)^2 over the splits of ``g`` whose halves have at
    most Q units each, exactly."""
    m, tot = len(g), sum((z[i] for i in g), Fr(0))
    best = None
    for a in range(max(1, m - Q), min(Q, m - 1) + 1):
        for A in itertools.combinations(g, a):
            d = 2 * sum((z[i] for i in A), Fr(0)) - tot
            if best is None or d * d < best:
                best = d * d
    return best


def _exhaustive_optimum(z, Q):
    """The least total score over every partition of the units into groups of
    2 to 2Q, each split into halves of at most Q: the lowest unit not yet
    covered opens a group with every set of 1 to 2Q - 1 later units."""
    n = len(z)
    full = (1 << n) - 1

    @lru_cache(maxsize=None)
    def best(mask):
        if mask == full:
            return Fr(0)
        i = next(j for j in range(n) if not (mask >> j) & 1)
        rest = [j for j in range(i + 1, n) if not (mask >> j) & 1]
        out = None
        for k in range(1, min(2 * Q - 1, len(rest)) + 1):
            for others in itertools.combinations(rest, k):
                g = (i,) + others
                tail = best(mask | sum(1 << j for j in g))
                if tail is not None:
                    v = _group_score(z, g, Q) + tail
                    if out is None or v < out:
                        out = v
        return out

    return best(0)


def _groups_design(Y, Q, frac_E=0.7, **kw):
    inp = prepare_pangeo_inputs(_long(Y), "sales", "arm", "unit", "time")
    res = run_pangeo(inp, max_supergeo_size=Q, objective="supergeo_total",
                     frac_E=frac_E, compute_power=False, **kw)
    return inp, res


def _design_halves(res, inp):
    pos = {name: i for i, name in enumerate(inp.unit_names)}
    return [([pos[u] for u in p.treatment], [pos[u] for u in p.control])
            for p in res.arm_designs["A"].pairs]


def _exact_cost(z, halves):
    return sum(((sum((z[i] for i in a), Fr(0)) - sum((z[i] for i in b), Fr(0))) ** 2
                for a, b in halves), Fr(0))


def _rounding_slack(Y, n_E, Q):
    """Twice the widest rigorous interval of a group's cost times the most
    groups a design holds: the design and the optimum can each be off by at
    most that much in floating point."""
    n = Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y[:, :n_E], Q, objective="supergeo_total")
    width = float(np.max(np.asarray(pool.cost_up) - np.asarray(pool.cost_lo)))
    return Fr(2 * (n // 2) * width)


def _panel(kind, seed, n, T):
    rng = np.random.default_rng(seed)
    if kind == "benign":
        return rng.normal(100.0, 10.0, (n, T))
    if kind == "large_level":                       # a large shared level and small differences
        return 1e6 + rng.normal(0.0, 1e-3, (n, T))
    return rng.integers(0, 4, (n, T)).astype(float)  # small integers: many ties and zero-cost groups


class TestGroups:
    @settings(max_examples=45, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(seed=st.integers(0, 10**9), n=st.integers(2, 9), Q=st.integers(2, 3),
           T=st.integers(3, 9),
           kind=st.sampled_from(["benign", "large_level", "integers"]))
    def test_groups_reach_the_exhaustive_optimum(self, seed, n, Q, T, kind):
        """Every unit is covered once, every half has at most Q units, and the
        design's exact cost is the exhaustive optimum's, up to the rounding
        the scorer's intervals bound."""
        Y = _panel(kind, seed, n, T)
        inp, res = _groups_design(Y, Q)
        halves = _design_halves(res, inp)
        assert sorted(u for a, b in halves for u in a + b) == list(range(n))
        assert all(1 <= len(a) <= Q and 1 <= len(b) <= Q for a, b in halves)
        n_E = res.metadata["n_estimation"]
        z = _exact_totals(Y, n_E)
        opt = _exhaustive_optimum(z, Q)
        cost = _exact_cost(z, halves)
        assert opt <= cost <= opt + _rounding_slack(Y, n_E, Q)
        assert res.metadata["objective"] == "supergeo_total"

    def test_groups_beat_pairs_on_a_planted_instance(self):
        """Totals 1, 2, 3, 4, 6, 10 split exactly into {1, 2 | 3} and
        {4, 6 | 10} at no cost; the best pairing costs 1 + 1 + 16 per unit
        of the window's length squared."""
        z = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 10.0])
        Y = np.repeat(z[:, None], 10, axis=1)
        inp, res = _groups_design(Y, 2)
        halves = _design_halves(res, inp)
        assert sorted(tuple(sorted(a + b)) for a, b in halves) == [(0, 1, 2), (3, 4, 5)]
        n_E = res.metadata["n_estimation"]
        assert _exact_cost(_exact_totals(Y, n_E), halves) == 0
        inp1, res1 = _design(Y)                     # pairs, the same panel
        pairs_cost = _exact_cost(_exact_totals(Y, n_E), _design_halves(res1, inp1))
        assert pairs_cost == 18 * n_E ** 2

    def test_only_the_estimation_window_is_balanced(self):
        """The held-out tail would make {0, 1 | 2} and {3, 4 | 5} costly; the
        window's totals make them free, and they are the design."""
        e = np.array([[1.0], [2.0], [3.0], [4.0], [6.0], [10.0]])
        tail = np.array([[50.0], [0.0], [0.0], [0.0], [50.0], [0.0]])
        Y = np.hstack([np.repeat(e, 7, axis=1), np.repeat(tail, 3, axis=1)])
        inp, res = _groups_design(Y, 2)
        assert res.metadata["n_estimation"] == 7
        halves = _design_halves(res, inp)
        assert sorted(tuple(sorted(a + b)) for a, b in halves) == [(0, 1, 2), (3, 4, 5)]

    @pytest.mark.parametrize("n", [2, 3, 5])
    def test_small_and_odd_arms(self, n):
        """Two units make one pair, three one group split one against two,
        five a pair and a group of three: groups cover an odd arm."""
        Y = np.random.default_rng(n).normal(100.0, 10.0, (n, 8))
        inp, res = _groups_design(Y, 2)
        halves = _design_halves(res, inp)
        assert sorted(u for a, b in halves for u in a + b) == list(range(n))
        z = _exact_totals(Y, res.metadata["n_estimation"])
        assert _exact_cost(z, halves) <= _exhaustive_optimum(z, 2) + _rounding_slack(
            Y, res.metadata["n_estimation"], 2)

    def test_equal_totals_cost_nothing(self):
        Y = np.tile(np.array([2.0, 5.0, 1.0, 4.0]), (6, 1))
        inp, res = _groups_design(Y, 2)
        assert _exact_cost(_exact_totals(Y, res.metadata["n_estimation"]),
                           _design_halves(res, inp)) == 0

    def test_the_streamed_path_gives_the_stored_design(self, monkeypatch):
        """Past the stored pool's limit the arm is scored as it is enumerated
        (streamed.py); the paper's objective reaches the same optimum there."""
        Y = np.random.default_rng(11).normal(100.0, 10.0, (9, 10))
        inp, stored = _groups_design(Y, 2)
        monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(9, 2) - 1)
        inp2, streamed = _groups_design(Y, 2, certify_past_column_limit=True)
        assert stored.metadata["solver_diagnostics"]["A"]["path"] == "exact_search"
        assert streamed.metadata["solver_diagnostics"]["A"]["path"] == "streamed"
        z = _exact_totals(Y, stored.metadata["n_estimation"])
        assert _exact_cost(z, _design_halves(streamed, inp2)) == _exact_cost(z, _design_halves(stored, inp))

    def test_automatic_strata_design_every_stratum_on_the_paper_objective(self, monkeypatch):
        Y = np.random.default_rng(12).normal(100.0, 10.0, (10, 10))
        monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(10, 2) - 1)
        inp, res = _groups_design(Y, 2, certify_past_column_limit=False)
        assert res.metadata["solver_diagnostics"]["A"]["path"] == "automatic_strata"
        halves = _design_halves(res, inp)
        assert sorted(u for a, b in halves for u in a + b) == list(range(10))
        assert all(len(a) <= 2 and len(b) <= 2 for a, b in halves)
        z = _exact_totals(Y, res.metadata["n_estimation"])
        assert _exact_cost(z, halves) >= _exhaustive_optimum(z, 2)

    def test_the_q_sweep_designs_every_q_on_the_paper_objective(self):
        Y = np.random.default_rng(13).normal(100.0, 10.0, (6, 16))
        inp = prepare_pangeo_inputs(_long(Y), "sales", "arm", "unit", "time")
        res = run_pangeo(inp, max_supergeo_size=None, objective="supergeo_total",
                         compute_power=True)
        sweep = res.metadata["q_sweep"]
        assert {r["q"] for r in sweep} >= {1, 2}
        assert res.max_supergeo_size in {r["q"] for r in sweep}

    def test_a_covariate_enters_the_group_cost(self):
        """With a covariate the cost adds its imbalance; the design covers
        the arm and its cost is finite."""
        rng = np.random.default_rng(14)
        Y = rng.normal(100.0, 10.0, (8, 10))
        df = _long(Y)
        df["x"] = np.repeat(rng.normal(0.0, 1.0, 8), 10)
        inp = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", covariates=["x"])
        res = run_pangeo(inp, max_supergeo_size=2, objective="supergeo_total",
                         compute_power=False)
        covered = [u for p in res.arm_designs["A"].pairs for u in p.treatment + p.control]
        assert sorted(covered) == sorted(inp.unit_names)
        assert np.isfinite(res.metadata["solver_diagnostics"]["A"]["objective_value"])


# ----------------------------------------------------------------------
# The MIP backend
# ----------------------------------------------------------------------

class TestBackend:
    @pytest.mark.parametrize("backend, used", [
        ("cvxpy", "cvxpy"), ("mlsynth", "mlsynth"),
        pytest.param("highspy", "highspy", marks=needs_highspy)])
    def test_the_backend_asked_for_is_the_one_used(self, backend, used,
                                                   monkeypatch):
        calls = []
        for name in ("_solve_partition_cvxpy", "_solve_partition_highspy", "_solve_partition_mlsynth"):
            real = getattr(pmip, name)
            monkeypatch.setattr(pmip, name, (lambda real, name: lambda *a, **k:
                                             calls.append(name) or real(*a, **k))(real, name))
        Y = np.random.default_rng(1).normal(100, 10, (6, 8))
        inp, res = _design(Y, backend=backend)
        assert calls == [f"_solve_partition_{used}"]
        assert res.metadata["solver_diagnostics"]["A"]["backend"] == used
        assert res.metadata["mip_backend"] == backend

    def test_the_mips_auto_backend_is_the_librarys(self):
        """With pairs, PANGEO's auto path is the closed form (test_pangeo_pairs.py); the MIP's own auto rule
        is pinned here, on solve_partition, where it lives."""
        Y = np.random.default_rng(1).normal(100, 10, (6, 8))
        idx = np.arange(6)
        cands = enumerate_candidate_pairs(idx, Y, 1, objective="supergeo_total")
        _, diag = pmip.solve_partition(cands, idx, return_diagnostics=True, backend="auto")
        assert diag["backend"] == "mlsynth" and diag["solver_name"] == "mlsynth"

    def test_auto_is_highspy_where_installed_without_numba(self, monkeypatch):
        """Without numba the library's solver runs as plain Python, so ``auto`` keeps the reference solvers."""
        monkeypatch.setattr(pmip, "_COMPILED", False)
        Y = np.random.default_rng(1).normal(100, 10, (6, 8))
        idx = np.arange(6)
        cands = enumerate_candidate_pairs(idx, Y, 1, objective="supergeo_total")
        _, diag = pmip.solve_partition(cands, idx, return_diagnostics=True, backend="auto")
        assert diag["backend"] == ("highspy" if HAS_HIGHSPY else "cvxpy")

    def test_auto_falls_back_to_cvxpy_without_numba_and_highspy(self, monkeypatch):
        monkeypatch.setattr(pmip, "_COMPILED", False)
        monkeypatch.setattr(pmip, "_highspy_available", lambda: False)
        Y = np.random.default_rng(2).normal(100, 10, (4, 6))
        idx = np.arange(4)
        cands = enumerate_candidate_pairs(idx, Y, 1, objective="supergeo_total")
        _, diag = pmip.solve_partition(cands, idx, return_diagnostics=True, backend="auto")
        assert diag["backend"] == "cvxpy"

    def test_highspy_asked_for_but_missing_is_reported(self, monkeypatch):
        monkeypatch.setattr(pmip, "_highspy_available", lambda: False)
        with pytest.raises(MlsynthConfigError):
            _design(np.random.default_rng(2).normal(100, 10, (4, 6)),
                    backend="highspy")

    @needs_highspy
    def test_cvxpy_and_highspy_agree(self):
        Y = np.random.default_rng(3).lognormal(4, 0.5, (8, 10))
        _, a = _design(Y, backend="cvxpy")
        _, b = _design(Y, backend="highspy")
        va = a.metadata["solver_diagnostics"]["A"]["objective_value"]
        vb = b.metadata["solver_diagnostics"]["A"]["objective_value"]
        assert va == pytest.approx(vb, rel=HIGHS_REL_GAP)


# ----------------------------------------------------------------------
# Layer 4: configuration, failures, smoke
# ----------------------------------------------------------------------

def _cfg(df, **kw):
    base = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time",
                display_graphs=False, objective="supergeo_total",
                max_supergeo_size=1, fast=False)
    base.update(kw)
    return base


class TestConfig:
    def test_defaults_are_unchanged(self):
        f = PANGEOConfig.model_fields
        assert f["objective"].default == "ss_res"
        assert f["mip_backend"].default == "auto"
        assert f["fast"].default is None

    @pytest.mark.parametrize("override", [
        {"mip_backend": "gurobi"},
        {"max_supergeo_size": 2, "noise_stop_block": 2},
        {"max_supergeo_size": 1, "noise_stop_block": 2},
    ])
    def test_unsupported_combinations_are_rejected(self, override):
        """An unknown backend, and the noise stop, which needs a cost summed
        over periods (the squared difference of totals is not one)."""
        df = _long(np.random.default_rng(0).normal(100, 10, (4, 6)))
        with pytest.raises(MlsynthConfigError):
            PANGEO(_cfg(df, **override))

    @pytest.mark.parametrize("override", [
        {"max_supergeo_size": 2},
        {"max_supergeo_size": 3},
        {"max_supergeo_size": None},
        {"max_supergeo_size": None, "compute_q_sweep": True},
    ])
    def test_groups_automatic_q_and_the_sweep_are_accepted(self, override):
        df = _long(np.random.default_rng(0).normal(100, 10, (4, 6)))
        cfg = PANGEO(_cfg(df, **override)).config
        assert cfg.objective == "supergeo_total"

    @settings(max_examples=60, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(q=st.sampled_from([None, 1, 2, 3, 4, 6]),
           sweep=st.booleans(), noise=st.sampled_from([None, 2, 3]),
           backend=st.sampled_from(["auto", "cvxpy", "highspy", "gurobi"]))
    def test_totals_are_accepted_wherever_ss_res_is_but_the_noise_stop(
            self, q, sweep, noise, backend):
        """Over the configuration's domain the paper's objective is accepted
        exactly where the default objective is, except with the noise stop."""
        df = _long(np.random.default_rng(0).normal(100, 10, (4, 6)))
        kw = dict(max_supergeo_size=q, compute_q_sweep=sweep,
                  noise_stop_block=noise, mip_backend=backend)

        def accepted(objective):
            try:
                PANGEOConfig(df=df, outcome="sales", arm="arm", unitid="unit",
                             time="time", objective=objective, **kw)
                return True
            except Exception:
                return False

        assert accepted("supergeo_total") == (accepted("ss_res") and noise is None)

    def test_run_pangeo_designs_groups(self):
        inp = prepare_pangeo_inputs(
            _long(np.random.default_rng(0).normal(100, 10, (5, 6))),
            "sales", "arm", "unit", "time")
        res = run_pangeo(inp, max_supergeo_size=2,
                         objective="supergeo_total", compute_power=False)
        covered = [u for p in res.arm_designs["A"].pairs
                   for u in p.treatment + p.control]
        assert sorted(covered) == sorted(inp.unit_names)

    def test_run_pangeo_rejects_an_unknown_backend(self):
        inp = prepare_pangeo_inputs(
            _long(np.random.default_rng(0).normal(100, 10, (4, 6))),
            "sales", "arm", "unit", "time")
        with pytest.raises(MlsynthConfigError):
            run_pangeo(inp, max_supergeo_size=1, fast=False,
                       compute_power=False, mip_backend="gurobi")


def test_smoke_end_to_end():
    Y = np.random.default_rng(5).lognormal(4, 0.5, (10, 20))
    res = PANGEO(_cfg(_long(Y), mip_backend="cvxpy")).fit()
    d = res.arm_designs["A"]
    covered = [u for p in d.pairs for u in p.treatment + p.control]
    assert len(covered) == len(set(covered)) == 10
    assert all(len(p.treatment) == len(p.control) == 1 for p in d.pairs)
    assert res.metadata["objective"] == "supergeo_total"
    assert res.metadata["solver_diagnostics"]["A"]["backend"] == "cvxpy"
    assert np.isfinite(res.metadata["solver_diagnostics"]["A"]["objective_value"])


def test_the_backend_reaches_every_design_of_the_q_sweep(monkeypatch):
    """Automatic Q designs every feasible Q; each one uses the backend asked for."""
    used = []
    real = pmip.solve_partition
    monkeypatch.setattr("mlsynth.utils.pangeo_helpers.pipeline.solve_partition",
                        lambda *a, **k: used.append(k.get("backend")) or real(*a, **k))
    Y = np.random.default_rng(6).normal(100, 10, (6, 12))
    inp = prepare_pangeo_inputs(_long(Y), "sales", "arm", "unit", "time")
    res = run_pangeo(inp, max_supergeo_size=None, fast=False, compute_power=True,
                     mip_backend="cvxpy")
    assert len(used) >= 2 and set(used) == {"cvxpy"}
    assert res.metadata["mip_backend"] == "cvxpy"
