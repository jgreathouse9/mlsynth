"""Tests of the design-noise study (measure.py)."""
import itertools
import json
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from benchmarks.studies.design_noise import measure as ms
from mlsynth.exceptions import MlsynthDataError

SLOW = settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# ---------------------------------------------------------------- neighbours, jackknife, closest tenth


@given(st.integers(3, 12).flatmap(lambda N: st.tuples(st.just(N), st.integers(1, N - 1))))
def test_the_neighbours_are_every_one_swap_and_nothing_else(nk):
    N, K = nk
    S = tuple(range(0, 2 * K, 2))[:K] if 2 * K <= N else tuple(range(K))
    nb = ms.swaps(S, N)
    assert len(nb) == K * (N - K) == len(set(nb))
    for s in nb:
        assert s == tuple(sorted(s)) and len(s) == K
        assert len(set(s) - set(S)) == 1 and len(set(S) - set(s)) == 1


@given(st.lists(st.floats(-1e3, 1e3), min_size=2, max_size=30))
def test_the_jackknife_of_leave_one_out_means_is_the_standard_error_of_the_mean(x):
    x = np.asarray(x)
    B = x.size
    loo = (x.sum() - x) / (B - 1)
    se = ms.jackknife_se(loo[:, None])[0]
    assert se == pytest.approx(np.std(x, ddof=1) / math.sqrt(B), rel=1e-9, abs=1e-9)


def test_the_jackknife_needs_two_blocks():
    with pytest.raises(ValueError, match="two"):
        ms.jackknife_se(np.zeros((1, 3)))


def test_the_closest_tenth_is_by_size_of_difference_with_ties_in_swap_order():
    D = np.array([5.0, -0.1, 0.3, 0.1, -0.3, 2.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
    assert list(ms.closest(D, 12)) == [1, 3]                 # ceil(12 / 10) = 2: |-0.1| then |0.1|
    assert list(ms.closest(D, 25)) == [1, 3, 2]              # three: then 0.3 before -0.3, in swap order
    assert list(ms.closest(D, 5)) == [1]                     # at least one


@given(st.integers(2, 60), st.integers(1, 10), st.integers(0, 4), st.data())
def test_a_left_out_block_reweights_the_periods_kept_to_the_whole_window(T, L, extra, data):
    if T // L < 2:
        with pytest.raises(MlsynthDataError, match="block"):
            ms.period_weights(T + extra, T, L, 0)
        return
    b = data.draw(st.integers(0, T // L - 1))
    w = ms.period_weights(T + extra, T, L, b)
    assert w.shape == (T + extra,)
    assert (w[b * L:(b + 1) * L] == 0).all()
    assert np.allclose(np.delete(w[:T], np.s_[b * L:(b + 1) * L]), T / (T - L))
    assert w[:T].sum() == pytest.approx(T)
    assert (w[T:] == 1.0).all()                              # covariate rows: in every refit, unweighted


# ---------------------------------------------------------------- the patched searches


def _marex_panel(seed, J=8, T=12):
    rng = np.random.default_rng(seed)
    B = np.cumsum(rng.normal(size=(T, 2)), 0) @ rng.uniform(0.5, 1.5, (2, J)) + rng.normal(size=(T, J)) + 10
    return B, B.mean(1)


def test_a_patch_whose_text_is_not_there_exactly_once_is_refused():
    with pytest.raises(ValueError, match="once"):
        ms.patched("mlsynth.utils.marex_helpers.branch", (("no such line", "x"),))


def test_the_marex_copy_prunes_on_the_relaxed_cut_and_matches_the_library_at_zero():
    from mlsynth.utils.marex_helpers.branch import branch_and_bound
    from mlsynth.utils.syndes_helpers.exact import SubsetFilter
    mod = ms.patched(*ms.MAREX_PATCH)
    assert all(mod.__source__.count(new) == 1 for _, new in ms.MAREX_PATCH[1])
    assert mod.RTOL == 0
    B, A = _marex_panel(1)
    lib = branch_and_bound(B, A, [3], filt=SubsetFilter())
    got = ms.Marex(B, A, T=B.shape[0], m=3, block=1).search(0.0, 600.0)
    assert got.design == tuple(lib.designs[0].treated) and got.value == lib.designs[0].value


def test_the_per_unit_copy_matches_the_library_at_zero():
    from mlsynth.utils.syndes_helpers.per_unit_exact import solve_per_unit_exact
    Y = _marex_panel(2, J=9)[0]
    lib = solve_per_unit_exact(Y, 3)
    got = ms.PerUnit(Y, 3, block=1).search(0.0, 120.0)
    assert got.design == tuple(sorted(int(i) for i in lib.selected_unit_indices))
    assert got.value == pytest.approx(lib.objective_value, rel=1e-12)


def test_the_marex_copy_relaxes_its_node_bound_where_the_search_lifts():
    from mlsynth.utils.syndes_helpers.exact import SubsetFilter
    mod = ms.patched(*ms.MAREX_PATCH)
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(10, 12)) + rng.normal(size=(10, 1)) * 2.0
    lifts = []
    for r in (0, Fraction(99, 100)):                       # lifts made cheap, so the search bounds nodes
        mod.RTOL = r
        try:
            res = mod.branch_and_bound(Y, Y.mean(1), [4], filt=SubsetFilter(), price_seconds=1.0,
                                       lift_seconds=lambda k: 1e-6)
        finally:
            mod.RTOL = 0
        lifts.append(res.lifts)
    assert lifts[0] > 1 and lifts[1] < lifts[0]


def test_the_two_way_rtol_is_restored_even_when_the_search_raises():
    from mlsynth.utils.syndes_helpers import branch
    before = branch.PRUNE_RTOL
    with pytest.raises(RuntimeError):
        with ms.prune_rtol(0.3):
            assert branch.PRUNE_RTOL == 0.3
            raise RuntimeError("boom")
    assert branch.PRUNE_RTOL == before


def _adapter(kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "marex":
        B, A = _marex_panel(seed)
        return ms.Marex(B, A, T=B.shape[0], m=3, block=2)
    Y = np.cumsum(rng.normal(size=(12, 2)), 0) @ rng.uniform(0.5, 1.5, (2, 8)) + rng.normal(size=(12, 8))
    return ms.TwoWay(Y, 3, block=2) if kind == "two_way" else ms.PerUnit(Y, 3, block=2)


@SLOW
@given(st.sampled_from(["two_way", "marex", "per_unit"]), st.integers(0, 10_000), st.floats(0.0, 0.6))
def test_the_relaxed_search_returns_a_design_within_its_factor_of_the_optimum(kind, seed, r):
    a = _adapter(kind, seed)
    exact, stop = a.search(0.0, 1e6), a.search(r, 1e6)
    assert exact.certified
    tol = 1e-9 * abs(exact.value)
    assert exact.value - tol <= stop.value <= exact.value / (1.0 - r) + tol


@pytest.mark.parametrize("kind,J,T,K", [("two_way", 20, 12, 6), ("marex", 16, 12, 5), ("per_unit", 12, 10, 4)])
def test_a_large_relaxation_stops_sooner_or_at_a_worse_design_where_the_exact_search_goes_on(kind, J, T, K):
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(T, J)) + rng.normal(size=(T, 1)) * 2.0     # a common shock and no structure
    a = {"two_way": lambda: ms.TwoWay(Y, K, 2), "per_unit": lambda: ms.PerUnit(Y, K, 2),
         "marex": lambda: ms.Marex(Y, Y.mean(1), T=T, m=K, block=2)}[kind]()
    exact, stop = a.search(0.0, 1e6), a.search(0.99, 1e6)
    assert stop.nodes < exact.nodes or stop.value > exact.value * (1 + 1e-9)


# ---------------------------------------------------------------- noise at a design


@pytest.mark.parametrize("kind", ["two_way", "marex", "per_unit"])
def test_the_noise_is_the_median_jackknife_error_of_the_closest_tenth(kind):
    a = _adapter(kind, 7)
    S = a.search(0.0, 1e6).design
    nz = ms.noise_at(a, S)
    nb = ms.swaps(S, a.N)
    full = a.price([S] + nb)
    D = full[1:] - full[0]
    near = ms.closest(D, a.N)
    B = a.T // a.block
    d = np.array([(lambda v: v[1:] - v[0])(a.price([S] + [nb[i] for i in near], b)) for b in range(B)])
    se = ms.jackknife_se(d)
    assert nz["noise"] == pytest.approx(float(np.median(se)), rel=1e-12)
    assert nz["f"] == pytest.approx(full[0], rel=1e-12) and nz["neighbours"] == len(nb)
    assert np.allclose(nz["closest_D"], D[near]) and np.allclose(nz["closest_z"], D[near] / se)


def test_a_refit_leaves_the_block_out_at_the_whole_windows_penalty_and_scale():
    from mlsynth.utils.marex_helpers.exact import side_fit
    from mlsynth.utils.syndes_helpers.exact import _price_exactly
    from mlsynth.utils.syndes_helpers.gram import TwoWayProblem
    from mlsynth.utils.syndes_helpers.per_unit_exact import UnitFits, _price
    S, b = (0, 2, 5), 1
    a = _adapter("two_way", 3)
    keep = np.r_[0:2, 4:12]
    want = _price_exactly(TwoWayProblem.from_panel(a.Y[keep], lam=a.problem.lam), np.array([S]))[0][0]
    assert a.price([S], b)[0] == pytest.approx(want, rel=1e-12)
    a = _adapter("per_unit", 3)
    assert a.price([S], b)[0] == pytest.approx(_price(UnitFits(a.Y[keep], a.lam), S), rel=1e-12)
    B, A = _marex_panel(4)
    a = ms.Marex(B, A, T=10, m=3, block=2)                 # two covariate rows below the ten periods
    w = np.r_[np.full(2, 1.25), [0, 0], np.full(6, 1.25), [1.0, 1.0]] ** 0.5
    k = w > 0
    Bk, Ak = B[k] * w[k, None], A[k] * w[k]
    C = [j for j in range(B.shape[1]) if j not in S]
    assert a.price([S], b)[0] == pytest.approx(side_fit(Bk, Ak, list(S))[0] + side_fit(Bk, Ak, C)[0], rel=1e-12)


def test_the_marex_refit_with_no_block_left_out_is_the_design_cost():
    from mlsynth.utils.marex_helpers.exact import side_fit
    B, A = _marex_panel(4)
    a = ms.Marex(B, A, T=10, m=3, block=2)                 # two covariate rows below the ten periods
    S = (0, 3, 5)
    C = [j for j in range(B.shape[1]) if j not in S]
    assert a.price([S])[0] == pytest.approx(side_fit(B, A, list(S))[0] + side_fit(B, A, C)[0], rel=1e-12)


@SLOW
@given(st.sampled_from(["two_way", "marex", "per_unit"]), st.floats(1e-2, 1e3))
def test_the_noise_relative_to_the_cost_does_not_depend_on_the_outcome_units(kind, c):
    a = _adapter(kind, 11)
    S = (0, 2, 5)
    b = ms.scaled(a, c)
    n1, n2 = ms.noise_at(a, S), ms.noise_at(b, S)
    assert n2["noise"] / n2["f"] == pytest.approx(n1["noise"] / n1["f"], rel=1e-5)


# ---------------------------------------------------------------- the run's bookkeeping


class _Fake:
    """Costs ``c_i`` summed over the design, moved by ``e[b, i]`` with block ``b`` left out; the search returns the
    best design at its full limit, a worse one under it, and nothing under ``first``."""
    N, T, block = 6, 8, 2

    def __init__(self, first=1.0):
        rng = np.random.default_rng(0)
        self.c = np.array([1.0, 2.0, 10.0, 12.5, 20.0, 30.0])
        self.e = rng.normal(scale=0.3, size=(4, 6))
        self.first, self.limits = first, []

    def price(self, sets, b=None):
        c = self.c if b is None else self.c + self.e[b]
        return np.array([c[list(s)].sum() for s in sets])

    def search(self, r, limit):
        self.limits.append(limit)
        if limit < self.first:
            raise ms.NoDesign("none yet")
        S = (0, 1) if limit >= 100 else (2, 3)
        return ms.Search(design=S, value=float(self.c[list(S)].sum()), work=min(limit, 3.0), nodes=1 + int(r == 0),
                         certified=limit >= 100, seconds=0.25)


def test_the_stop_uses_the_probe_designs_noise_and_its_time_counts_probe_and_noise():
    a = _Fake()
    row = ms.run(a, limit=100.0)
    assert row["probe"]["design"] == [2, 3] and row["exact"]["design"] == [0, 1]
    at = row["noise_probe"]
    assert row["stop"]["rtol"] == pytest.approx(ms.NOISE_SES * at["noise"] / at["f"], rel=1e-12)
    assert row["noise_probe"]["noise"] != pytest.approx(row["noise_optimum"]["noise"])
    total = row["probe"]["seconds"] + row["noise_probe"]["seconds"] + row["stop"]["seconds"]
    assert row["stop"]["total_seconds"] == pytest.approx(total, rel=1e-12)
    assert row["stop"]["rel_above"] == pytest.approx(row["stop"]["value"] / row["exact"]["value"] - 1)
    json.loads(json.dumps(row))


def test_the_probe_doubles_its_limit_until_a_design_comes_back():
    a = _Fake(first=4.0)
    s, limit = ms.probe(a, 100.0)
    assert limit == 4.0 and a.limits == [1.0, 2.0, 4.0] and s.design == (2, 3)


def test_a_probe_that_finds_nothing_within_the_limit_is_reported():
    with pytest.raises(ms.NoDesign):
        ms.probe(_Fake(first=1e9), 16.0)


@pytest.mark.parametrize("backend,name", [("two_way", "noise_k8"), ("marex", "walmart_m6"),
                                          ("per_unit", "noise_n20_k10_s0"), ("per_unit", "geolift_k10")])
def test_each_backend_names_its_instances_and_their_blocks(backend, name):
    (got, a, limit), = list(ms.instances(backend, [name]))
    assert got == name and limit > 0 and a.T // a.block >= 2


@pytest.mark.parametrize("kind", ["two_way", "per_unit"])
def test_the_syndes_searches_hold_a_design_before_any_work(kind):
    s = _adapter(kind, 0).search(0.0, 1e-9)
    assert len(s.design) == 3 and not s.certified and math.isfinite(s.value)


def test_a_marex_search_with_no_design_by_its_limit_is_reported():
    with pytest.raises(ms.NoDesign, match="work limit"):
        _adapter("marex", 0).search(0.0, 1e-9)
    assert ms.patched(*ms.MAREX_PATCH).RTOL == 0            # restored on the way out


def test_an_unknown_instance_is_refused():
    with pytest.raises(ValueError, match="instance"):
        list(ms.instances("marex", ["zillow_m3"]))
