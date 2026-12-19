"""PANGEO's LP-guided strata past the column limit.

The root LP's optimum x puts weight on the groups a cheap design is made of; two markets that share LP weight belong
in one stratum. The affinity A_ij is the LP weight of the groups holding both i and j, and the strata keep the most
of it, by Kernighan-Lin passes over pairs of strata from the balanced k-means strata (:func:`.strata.kl_partition`).
Past the column limit the streamed root LP's last master gives x, so the strata cost no extra LP, and the streamed
search reuses that root (PANGEO_ROADMAP.md, phase 4b, "LP-guided strata on the planted design").
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, pipeline, strata, streamed
from mlsynth.utils.pangeo_helpers.structures import AutomaticStrataReport, PangeoCertifiedGapWarning
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel

Q = 2
BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time")


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _sizes(n, k):
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


def _rand_A(seed, n):
    rng = np.random.default_rng(seed)
    A = np.triu(rng.uniform(0, 1, (n, n)), 1)
    return A + A.T


def _blocks(G, size, w_in=1.0, w_out=0.05, seed=0):
    """G cliques of ``size`` markets (weight w_in inside), light random weight between them, shuffled."""
    n = G * size
    rng = np.random.default_rng(seed)
    A = np.triu(rng.uniform(0, w_out, (n, n)), 1)
    A = A + A.T
    for g in range(G):
        b = np.arange(g * size, (g + 1) * size)
        A[np.ix_(b, b)] = w_in
    np.fill_diagonal(A, 0.0)
    perm = rng.permutation(n)
    return A[np.ix_(perm, perm)], perm // size


# ---------------------------------------------------------------- the root LP's primal

@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12))
def test_the_streamed_root_keeps_its_last_lp_primal(seed, n):
    Y = _panel(seed, n)
    k = columns.min_groups(n, Q, 1)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    sr = streamed.stream_root(sc, k)
    m, x = sr.primal_members, sr.primal_x
    assert m.shape[0] == x.size and np.all(x > 0) and np.all(x <= 1 + 1e-9)
    cover = np.zeros(n)
    for w, row in zip(x, m):
        cover[row[row >= 0]] += w
    np.testing.assert_allclose(cover, 1.0, atol=1e-7)                       # every market covered once
    assert x.sum() >= k - 1e-7
    cost = sc.score([tuple(int(u) for u in row[row >= 0]) for row in m])[0]
    assert float(cost @ x) == pytest.approx(sr.lp_value, rel=1e-6, abs=1e-9)  # it is the LP's optimum


def test_the_stored_root_keeps_its_primal_too():
    Y = _panel(4, 10)
    pool = columns.score_columns(np.arange(10), Y, Q)
    root = columns.root_lp(pool, columns.min_groups(10, Q, 1))
    m, x = root.primal_members, root.primal_x
    assert m.shape[0] == x.size > 0
    rows = [columns.column_index(tuple(int(u) for u in r[r >= 0]), 10) for r in m]
    assert float(pool.cost[rows] @ x) == pytest.approx(root.lp_value, rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------- affinity

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12))
def test_the_affinity_is_symmetric_and_sums_to_the_lp_mass(seed, n):
    sr = streamed.stream_root(streamed.Scorer(np.arange(n), _panel(seed, n), Q), columns.min_groups(n, Q, 1))
    A = strata.affinity(sr.primal_members, sr.primal_x, n)
    assert A.shape == (n, n) and np.allclose(A, A.T) and np.all(np.diag(A) == 0) and np.all(A >= 0)
    size = (sr.primal_members >= 0).sum(axis=1)
    assert A.sum() / 2 == pytest.approx(float(sr.primal_x @ (size * (size - 1) / 2)), rel=1e-9)


def test_the_affinity_of_one_group_joins_its_markets_only():
    A = strata.affinity(np.array([[0, 2, -1, -1]]), np.array([0.5]), 4)
    expect = np.zeros((4, 4)); expect[0, 2] = expect[2, 0] = 0.5
    np.testing.assert_array_equal(A, expect)


@pytest.mark.parametrize("members,x,n,match", [
    (np.array([[0, 1]]), np.array([0.5, 0.5]), 3, "one weight per group"),
    (np.array([[0, 3]]), np.array([1.0]), 3, "markets 0 to 2"),
    (np.array([[0, 1]]), np.array([-0.1]), 3, "non-negative"),
])
def test_the_affinity_refuses_inconsistent_inputs(members, x, n, match):
    with pytest.raises(ValueError, match=match):
        strata.affinity(members, x, n)


# ---------------------------------------------------------------- Kernighan-Lin

@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(6, 24), k=st.integers(2, 4))
def test_the_swap_gain_is_the_change_in_kept_affinity(seed, n, k):
    k = min(k, n // 2)
    A = _rand_A(seed, n)
    rng = np.random.default_rng(seed)
    lab = rng.permutation(np.repeat(np.arange(k), _sizes(n, k)))
    i, j = rng.choice(n, 2, replace=False)
    if lab[i] == lab[j]:
        return
    after = lab.copy(); after[i], after[j] = lab[j], lab[i]
    assert strata.swap_gain(A, lab, i, j) == pytest.approx(strata.kept(A, after) - strata.kept(A, lab), abs=1e-9)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 32), k=st.sampled_from([1, 2, 3, 4]))
def test_kl_keeps_the_sizes_never_loses_and_ends_where_no_swap_gains(seed, n, k):
    k = min(k, n // 2)
    A = _rand_A(seed, n)
    sizes = _sizes(n, k)
    start = np.random.default_rng(seed).permutation(np.repeat(np.arange(k), sizes))
    lab = strata.kl_partition(A, start, sizes)
    assert sorted(np.bincount(lab, minlength=k).tolist()) == sorted(sizes)
    assert np.array_equal(np.bincount(lab, minlength=k), np.bincount(start, minlength=k))   # each stratum's size
    assert strata.kept(A, lab) >= strata.kept(A, start) - 1e-9
    for i in range(n):
        for j in range(i + 1, n):
            if lab[i] != lab[j]:
                assert strata.swap_gain(A, lab, i, j) <= 1e-9


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), G=st.sampled_from([2, 4, 6]))
def test_kl_bisection_keeps_every_clique_whole(seed, G):
    """A clique split two and two gains nothing from any single swap; a Kernighan-Lin pass moves it."""
    A, block = _blocks(G, 4, seed=seed)
    n = A.shape[0]
    start = np.random.default_rng(seed).permutation(np.repeat(np.arange(2), n // 2))
    lab = strata.kl_partition(A, start, [n // 2] * 2)
    for g in range(G):
        assert len(set(lab[block == g].tolist())) == 1


def test_kl_rejoins_cliques_split_two_and_two():
    A, block = _blocks(2, 4, w_out=0.0)
    start = np.zeros(8, dtype=int)
    for g in range(2):                                  # each clique split two and two
        start[np.flatnonzero(block == g)[2:]] = 1
    lab = strata.kl_partition(A, start, [4, 4])
    assert strata.kept(A, lab) == pytest.approx(12.0)   # both cliques whole: 6 + 6


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 24), k=st.sampled_from([2, 3, 4]))
def test_a_pass_gains_what_it_claims(seed, n, k):
    """The gain a Kernighan-Lin pass reports is the change in kept affinity it makes, never negative."""
    k = min(k, n // 2)
    A = _rand_A(seed, n)
    lab = np.random.default_rng(seed).permutation(np.repeat(np.arange(k), _sizes(n, k)))
    before = strata.kept(A, lab)
    gain = strata._kl_pass(A, lab, 0, 1, 0.0)
    assert gain >= 0.0
    assert strata.kept(A, lab) - before == pytest.approx(gain, abs=1e-9)


@pytest.mark.parametrize("start,sizes", [
    (np.array([0, 0, 0, 0, 1, 1]), [3, 3]),       # wrong sizes
    (np.array([0, 0, 0, 1, 1, 2]), [3, 3]),       # a label past the strata
    (np.array([0, 0, 1, 1]), [3, 3]),             # too few markets
])
def test_kl_refuses_a_start_out_of_its_sizes_each_way(start, sizes):
    with pytest.raises(ValueError, match="sizes"):
        strata.kl_partition(_rand_A(0, start.size), start, sizes)


def test_kl_refuses_a_start_out_of_its_sizes():
    with pytest.raises(ValueError, match="sizes"):
        strata.kl_partition(_rand_A(0, 6), np.array([0, 0, 0, 0, 1, 1]), [3, 3])


# ---------------------------------------------------------------- the strata design

def _arm(n, seed=0):
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=24, seed=seed)
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs
    inp = prepare_pangeo_inputs(df=df, **BASE)
    e = pipeline._windows(inp.Y.shape[1], 0.7)[0]
    Y = inp.Y[:, e][np.asarray(inp.arm_units["A"])]
    return Y


def test_the_strata_design_on_an_affinity_keeps_at_least_the_kmeans_strata(monkeypatch):
    n = 12
    Y = _arm(n)
    idx = np.arange(n)
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q) - 1)
    sr = streamed.stream_root(streamed.Scorer(idx, Y, Q), columns.min_groups(n, Q, 1))
    A = strata.affinity(sr.primal_members, sr.primal_x, n)
    X = strata.cost_rows(Y, "ss_res")
    halves = (strata.cost_rows(Y[:, :8], "ss_res"), strata.cost_rows(Y[:, 8:], "ss_res"))

    def exact(units):
        return columns.solve_exact(np.asarray(sorted(units)), Y, Q)[0]

    _, diag, rep = pipeline._design_on_automatic_strata(idx, exact, X, halves, Q, None, 1, "A", affinity=A)
    sizes = rep.sizes
    km = strata.balanced_kmeans(X, sizes, seed=0)[0]
    assert isinstance(rep, AutomaticStrataReport)
    assert rep.method == "lp_affinity" and rep.stability is None
    assert rep.affinity_kept >= strata.kept(A, km) / (A.sum() / 2) - 1e-12
    assert 0.0 <= rep.affinity_kept <= 1.0 + 1e-12
    assert diag["strata_method"] == "lp_affinity"
    lab = strata.kl_partition(A, km, sizes)                          # the strata the report describes
    assert rep.within_ss == pytest.approx(strata.within(X, lab), rel=1e-12)
    assert rep.affinity_kept == pytest.approx(strata.kept(A, lab) / (A.sum() / 2), rel=1e-12)
    _, _, rep_k = pipeline._design_on_automatic_strata(idx, exact, X, halves, Q, None, 1, "A")
    assert rep_k.method == "kmeans" and rep_k.affinity_kept is None and 0.0 <= rep_k.stability <= 1.0


def test_the_strata_design_refuses_an_affinity_of_the_wrong_size():
    Y = _arm(8)
    X = strata.cost_rows(Y, "ss_res")
    with pytest.raises(MlsynthConfigError, match="affinity"):
        pipeline._design_on_automatic_strata(np.arange(8), None, X, (X, X), Q, 4, 1, "A", affinity=np.zeros((7, 7)))


# ---------------------------------------------------------------- the estimator past the limit

def _fit(n, **kw):
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=24, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        return PANGEO(dict(df=df, **BASE, max_supergeo_size=Q, compute_power=False, **kw)).fit()


def test_past_the_limit_the_strata_follow_the_root_lp_and_the_root_is_solved_once(monkeypatch):
    n = 12
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q) - 1)
    from mlsynth.utils.pangeo_helpers import side_means          # the strata start, not the side-means start
    monkeypatch.setattr(side_means, "applies", lambda *a, **kw: False)
    calls = []
    real = streamed.stream_root

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(streamed, "stream_root", counted)
    res = _fit(n)
    d = res.metadata["solver_diagnostics"]["A"]
    assert d["path"] == "streamed" and d["strata_method"] == "lp_affinity"
    assert len(calls) == 1
    rep = res.automatic_strata["A"]
    assert rep.method == "lp_affinity" and rep.stability is None and 0.0 <= rep.affinity_kept <= 1.0 + 1e-12
    assert res.metadata["automatic_strata"]["A"]["method"] == "lp_affinity"
    assert d["objective_value"] <= rep.cost + 1e-9                  # never worse than the strata's design


def test_switched_off_past_the_limit_the_strata_are_kmeans(monkeypatch):
    n = 12
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q) - 1)

    def boom(*a, **kw):
        raise AssertionError("no root LP is solved when the streamed search is off")

    monkeypatch.setattr(streamed, "stream_root", boom)
    res = _fit(n, certify_past_column_limit=False)
    rep = res.automatic_strata["A"]
    assert rep.method == "kmeans" and rep.affinity_kept is None and 0.0 <= rep.stability <= 1.0


def test_a_prepared_root_gives_the_same_design_as_a_fresh_one():
    n = 10
    Y = _panel(2, n)
    idx = np.arange(n)
    k = columns.min_groups(n, Q, 1)
    pool = columns.score_columns(idx, Y, Q)
    start = pool.candidates([columns.column_index(g, n) for g in columns.seed_partition(n)])
    prepared = streamed.prepare(idx, Y, Q, min_pairs=1)
    assert prepared.k == k and prepared.scorer.n == n and prepared.seconds >= 0.0
    a, da = streamed.solve_streamed(idx, Y, Q, start=start, max_columns=200)
    b, db = streamed.solve_streamed(idx, Y, Q, start=start, max_columns=200, prepared=prepared)
    assert [sorted(g["members"]) for g in a] == [sorted(g["members"]) for g in b]
    assert da["dual_bound"] == db["dual_bound"] and da["lp_value"] == db["lp_value"]
    assert db["lp_seconds"] == prepared.seconds


def test_a_prepared_root_for_other_markets_is_refused():
    Y = _panel(2, 10)
    prepared = streamed.prepare(np.arange(8), Y, Q, min_pairs=1)
    pool = columns.score_columns(np.arange(10), Y, Q)
    start = pool.candidates([columns.column_index(g, 10) for g in columns.seed_partition(10)])
    with pytest.raises(MlsynthConfigError, match="prepared"):
        streamed.solve_streamed(np.arange(10), Y, Q, start=start, prepared=prepared)


def test_min_pairs_the_strata_cannot_hold_is_refused_before_the_root(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("the root LP was solved before the strata's min_pairs check")

    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(8, Q))     # strata of 4
    monkeypatch.setattr(streamed, "stream_root", boom)
    with pytest.raises(MlsynthConfigError, match="min_pairs=9 exceeds the 4 pairs the automatic strata"):
        _fit(16, min_pairs=9)
