"""PANGEO past the column limit (:mod:`.streamed`): the root LP by streamed column generation, elimination at a
cutoff, and the exact path's search, POPMUSIC and certificate on the groups that survive.

A design that costs at most the cutoff uses only groups whose rigorous reduced cost is at most cutoff - L, so a
certificate over the survivors bounds every such design, and every other design costs more than the cutoff: the
arm's lower bound is the smaller of the two. The oracle is the stored path (:func:`.columns.score_columns`,
:func:`.columns.root_lp`, the plain cover search to its proof) on arms small enough to score whole.
"""
from __future__ import annotations

import logging
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, popmusic, side_means, streamed
from mlsynth.utils.pangeo_helpers.structures import PangeoCertifiedGapWarning

Q = 2


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _stored(Y, n, k):
    pool = columns.score_columns(np.arange(n), Y, Q)
    return pool, columns.root_lp(pool, k)


def _optimum(pool, root, k):
    res = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10 ** 9)
    assert res.status == "proved"
    return sum((Fraction(float(pool.cost_up[j])) for j in res.rows), Fraction(0)), \
        sum((Fraction(float(pool.cost_lo[j])) for j in res.rows), Fraction(0))


def _seed_start(Y, n):
    pool = columns.score_columns(np.arange(n), Y, Q)
    rows = [columns.column_index(g, n) for g in columns.seed_partition(n)]
    return pool.candidates(rows)


def _cost(groups):
    return sum(float(g["score"]) for g in groups)


# ---------------------------------------------------------------- the streamed root LP

@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12))
@example(seed=7462, n=11)    # a master whose duals are not unique: in tuple order it took 4 rounds to the stored 3
def test_streamed_root_matches_the_stored_root(seed, n):
    Y = _panel(seed, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    sr = streamed.stream_root(sc, k)
    assert sc.groups == len(pool) == columns.count_columns(n, Q)
    assert sr.lp_value == pytest.approx(root.lp_value, rel=1e-7, abs=1e-9)
    assert sr.rounds == root.rounds          # the same seeds and batches: column generation takes the same rounds
    # the bound is the stored formula at the streamed duals, to the last bit
    L_same_duals, _ = columns.lagrangian_bound(pool, sr.pi, sr.sigma, k)
    assert sr.bound == pytest.approx(L_same_duals, rel=1e-12, abs=1e-12)   # summed in another order
    assert Fraction(sr.bound) <= _optimum(pool, root, k)[1]


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_the_master_lists_groups_in_the_stored_pool_order(data):
    """The streamed master's columns come in :func:`.columns.column_index` order, as the stored root's do."""
    n = data.draw(st.integers(4, 12), label="n")
    group = st.lists(st.integers(0, n - 1), min_size=2, max_size=2 * Q, unique=True).map(lambda g: tuple(sorted(g)))
    rows = data.draw(st.sets(group, min_size=1, max_size=30), label="rows")
    listed = streamed._in_pool_order(rows)
    assert sorted(listed) == sorted(rows)
    index = [columns.column_index(g, n) for g in listed]
    assert index == sorted(index)


def test_a_smaller_group_comes_before_a_larger_one_that_precedes_it_in_tuple_order():
    assert streamed._in_pool_order({(0, 2), (0, 1, 2), (0, 1)}) == [(0, 1), (0, 2), (0, 1, 2)]


def test_streamed_root_reports_rounds_and_its_last_lp():
    Y = _panel(3, 10)
    sr = streamed.stream_root(streamed.Scorer(np.arange(10), Y, Q), columns.min_groups(10, Q, 1))
    assert sr.rounds >= 1 and sr.pool_size >= 5
    assert sr.reduced_costs.size == 0          # nothing stored: the reduced costs are streamed


# ---------------------------------------------------------------- survivors

@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 12), frac=st.floats(0.0, 1.5))
def test_survivors_are_the_stored_pool_below_the_threshold(seed, n, frac):
    Y = _panel(seed, n)
    k = columns.min_groups(n, Q, 1)
    pool, _ = _stored(Y, n, k)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    sr = streamed.stream_root(sc, k)
    rc_all = columns._rc_lower(pool, sr.pi, sr.sigma)
    thr = float(np.quantile(rc_all, min(frac, 1.0))) if frac <= 1.0 else float(rc_all.max()) + 1.0
    keep = np.flatnonzero(rc_all <= thr)
    assert streamed.count_at(sc, sr, thr) == keep.size
    sp, sroot = streamed.survivors(sc, sr, thr)
    assert len(sp) == keep.size and sp.complete is False
    np.testing.assert_array_equal(sp.full_rows, keep)
    np.testing.assert_array_equal(sp.members, pool.members[keep])
    for name in ("cost", "cost_lo", "cost_up", "side_a"):
        np.testing.assert_array_equal(getattr(sp, name), getattr(pool, name)[keep])
    np.testing.assert_array_equal(sroot.reduced_costs, rc_all[keep])
    assert sroot.bound == sr.bound
    for j in range(min(len(sp), 25)):
        g = tuple(int(u) for u in sp.members[j] if u >= 0)
        assert sp.full_rows[j] == columns.column_index(g, n)


def test_survivors_at_minus_infinity_are_empty():
    Y = _panel(1, 8)
    sc = streamed.Scorer(np.arange(8), Y, Q)
    sr = streamed.stream_root(sc, columns.min_groups(8, Q, 1))
    sp, sroot = streamed.survivors(sc, sr, -np.inf)
    assert len(sp) == 0 and sroot.reduced_costs.size == 0


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 12), cap=st.integers(1, 600))
def test_cutoff_keeps_the_survivors_under_the_cap(seed, n, cap):
    Y = _panel(seed, n)
    k = columns.min_groups(n, Q, 1)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    sr = streamed.stream_root(sc, k)
    z = Fraction(sr.bound) + 5
    cut, count = streamed.cutoff_for(sc, sr, z, cap)
    assert count <= cap
    assert Fraction(sr.bound) <= cut <= z
    assert count == 0 or count == streamed.count_at(sc, sr, streamed.threshold(sr, cut))
    if streamed.count_at(sc, sr, streamed.threshold(sr, z)) <= cap:
        assert cut == z                                       # no guess when the incumbent's cutoff fits
    else:                                                     # the largest step that fits: one more does not
        step = (z - Fraction(sr.bound)) / streamed.CUTOFF_STEPS
        if count:
            assert streamed.count_at(sc, sr, streamed.threshold(sr, cut + step)) > cap


def test_cutoff_refuses_a_cap_below_one():
    Y = _panel(2, 8)
    sc = streamed.Scorer(np.arange(8), Y, Q)
    sr = streamed.stream_root(sc, columns.min_groups(8, Q, 1))
    with pytest.raises(MlsynthConfigError, match="max_columns"):
        streamed.cutoff_for(sc, sr, Fraction(sr.bound) + 1, 0)


def _counting_passes(monkeypatch, sc):
    seen = []
    real = sc.run

    def run(mode, *a, **k):
        if mode == 3:
            seen.append(len(k["edges"]))
        return real(mode, *a, **k)

    monkeypatch.setattr(sc, "run", run)
    return seen


@pytest.mark.parametrize("cap", [10 ** 9, 100])
def test_the_survivors_at_the_cutoff_are_collected_with_its_count(monkeypatch, cap):
    """Where the counting pass answers (the set join off), the survivors at the cutoff's threshold take the count
    the cutoff found: one counting pass over the evenly spaced cutoffs, the last of them z, whether z's survivors
    fit the cap or not, and none after."""
    n = 10
    Y = _panel(4, n)
    sc = streamed.Scorer(np.arange(n), Y, Q, join=False)
    sr = streamed.stream_root(sc, columns.min_groups(n, Q, 1))
    z = Fraction(sr.bound) + 5
    seen = _counting_passes(monkeypatch, sc)
    cut, count = streamed.cutoff_for(sc, sr, z, cap)
    assert (cut == z) == (cap == 10 ** 9) and count > 0
    sp, _ = streamed.survivors(sc, sr, streamed.threshold(sr, cut))
    assert len(sp) == count
    assert seen == [streamed.CUTOFF_STEPS + 1]


def test_a_count_at_other_duals_is_counted_again():
    """Where the counting pass answers (the set join off), the counts are kept for the duals they were found at: the
    same threshold at other duals is counted afresh."""
    n = 9
    Y = _panel(6, n)
    k = columns.min_groups(n, Q, 1)
    pool, _ = _stored(Y, n, k)
    sc = streamed.Scorer(np.arange(n), Y, Q, join=False)
    sr = streamed.stream_root(sc, k)
    other = streamed.RootLP(sr.pi * 0.5, sr.sigma, sr.reduced_costs, sr.bound, sr.lp_value, sr.rounds, sr.pool_size)
    thr = float(np.median(columns._rc_lower(pool, sr.pi, sr.sigma)))
    assert streamed.count_at(sc, sr, thr) == int(np.sum(columns._rc_lower(pool, sr.pi, sr.sigma) <= thr))
    want = int(np.sum(columns._rc_lower(pool, other.pi, other.sigma) <= thr))
    assert want != streamed.count_at(streamed.Scorer(np.arange(n), Y, Q, join=False), sr, thr)
    assert streamed.count_at(sc, other, thr) == want
    sp, _ = streamed.survivors(sc, other, thr)
    assert len(sp) == want


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), qs=st.lists(st.tuples(st.sampled_from(["count", "survivors", "cutoff"]),
                                                         st.floats(0.0, 1.0)), min_size=1, max_size=6),
       join=st.booleans())
def test_counts_cutoffs_and_survivors_in_any_order_are_the_stored_answers(seed, qs, join):
    """The scorer keeps the counts it has found between calls: whatever the order of the queries and their
    thresholds, with the set join on or off, each count and each survivor pool is the stored pool's at the
    threshold it asks."""
    n = 9
    Y = _panel(seed, n)
    k = columns.min_groups(n, Q, 1)
    pool, _ = _stored(Y, n, k)
    sc = streamed.Scorer(np.arange(n), Y, Q, join=join)
    sr = streamed.stream_root(sc, k)
    rc_all = columns._rc_lower(pool, sr.pi, sr.sigma)
    for kind, frac in qs:
        thr = float(np.quantile(rc_all, frac))
        if kind == "count":
            assert streamed.count_at(sc, sr, thr) == int(np.sum(rc_all <= thr))
        elif kind == "cutoff":
            z = Fraction(sr.bound) + Fraction(thr)
            cut, count = streamed.cutoff_for(sc, sr, z, 40)
            assert count == int(np.sum(rc_all <= streamed.threshold(sr, cut))) if count else cut == Fraction(sr.bound)
        else:
            sp, _ = streamed.survivors(sc, sr, thr)
            np.testing.assert_array_equal(sp.full_rows, np.flatnonzero(rc_all <= thr))


# ---------------------------------------------------------------- POPMUSIC on a survivor pool

def test_popmusic_subproblem_keeps_only_survivors():
    n = 10
    Y = _panel(4, n)
    k = columns.min_groups(n, Q, 1)
    pool, _ = _stored(Y, n, k)
    sc = streamed.Scorer(np.arange(n), Y, Q)
    sr = streamed.stream_root(sc, k)
    rc_all = columns._rc_lower(pool, sr.pi, sr.sigma)
    thr = float(np.median(rc_all))
    sp, _ = streamed.survivors(sc, sr, thr)
    units = np.array([0, 2, 3, 5, 7, 8])
    sub, rows = popmusic.subproblem(sp, units, Q)
    full_sub, full_rows = popmusic.subproblem(pool, units, Q)
    inside = np.isin(full_rows, sp.full_rows)
    np.testing.assert_array_equal(sp.full_rows[rows], full_rows[inside])
    np.testing.assert_array_equal(sub.members, full_sub.members[inside])
    np.testing.assert_array_equal(sub.cost, full_sub.cost[inside])


# ---------------------------------------------------------------- the solve

def _check_design(chosen, n, k):
    members = sorted(int(u) for g in chosen for u in g["members"])
    assert members == list(range(n))
    assert len(chosen) >= k


@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 12), cap=st.integers(30, 800), bands=st.booleans())
@example(seed=0, n=11, cap=30, bands=True)        # the cases past the cutoff raise the bound above it
def test_streamed_bounds_hold_the_optimum(seed, n, cap, bands):
    Y = _panel(seed, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    opt_up, opt_lo = _optimum(pool, root, k)
    start = _seed_start(Y, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=cap, band_proof=bands)
    _check_design(chosen, n, k)
    assert d["path"] == "streamed"
    assert Fraction(d["dual_bound"]) <= opt_lo                  # a lower bound on the arm, not on the survivors
    assert opt_lo <= Fraction(d["objective_upper"])
    assert d["objective_value"] <= _cost(start) + 1e-9 * max(1.0, abs(_cost(start)))
    assert d["columns_kept"] <= cap and d["columns_scored"] == columns.count_columns(n, Q)
    if d["band_proof"] == "off":                                # the survivors alone: the bound stops at the cutoff
        assert Fraction(d["dual_bound"]) <= Fraction(d["cutoff"])
    else:                                                       # the cases past it (:mod:`.bands`) start from there
        assert bands and d["dual_bound"] >= d["cutoff"]
    assert d["status"] in ("optimal", "certified_gap")


def test_streamed_proves_the_optimum_when_every_group_survives():
    n = 10
    Y = _panel(7, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    opt_up, _ = _optimum(pool, root, k)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), max_columns=10 ** 6)
    assert d["status"] == "optimal" and d["search"] == "proved"
    assert d["objective_upper"] <= columns._up(opt_up)          # both rounded up to a double
    _check_design(chosen, n, k)


def test_streamed_warns_with_the_gap_when_the_certificate_runs_out():
    n = 12
    Y = _panel(11, n)
    with pytest.warns(PangeoCertifiedGapWarning, match="certified gap"):
        _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), max_columns=10 ** 6,
                                       search_node_limit=1, popmusic_node_limit=0, certify_node_limit=1)
    assert d["status"] == "certified_gap" and d["mip_gap"] > 0


def test_streamed_keeps_the_start_when_no_survivor_design_exists():
    n = 10
    Y = _panel(5, n)
    start = _seed_start(Y, n)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=1)
    assert sorted(map(tuple, (sorted(map(int, g["members"])) for g in chosen))) == \
        sorted(map(tuple, (sorted(map(int, g["members"])) for g in start)))
    assert d["search"] == "no_survivor_design"
    assert d["dual_bound"] == pytest.approx(d["lagrangian_bound"])


def _quick_spy(mp):
    """Record what each quick search over the survivors returned: its status, how many rows, and its node limit."""
    seen = []
    real = columns._search

    def spy(pool, root, k, Q_, limit, **kw):
        out = real(pool, root, k, Q_, limit, **kw)
        seen.append((out["search"], int(np.asarray(out["rows"]).size), int(limit)))
        return out
    mp.setattr(columns, "_search", spy)
    return seen


def _same_groups(a, b):
    def key(design):
        return sorted(tuple(sorted(int(u) for u in g["members"])) for g in design)
    return key(a) == key(b)


def test_survivors_proved_to_hold_no_design_put_the_bound_at_the_cutoff(monkeypatch):
    """A cap below the count at the start's threshold lowers the cutoff under every design, and the quick search
    proves that the survivors hold none. Every design then has a group above the cutoff, so it costs more than the
    cutoff: that is the arm's bound, not the root's L, which is what a search that proved less already gives
    (``test_a_proof_over_the_survivors_above_the_cutoff_is_not_an_optimum``). The proof past the cutoff
    (``band_proof``, tested in ``test_pangeo_bands.py``) is off here: this is the bound the survivors give."""
    n = 12
    Y = _panel(0, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    _, opt_lo = _optimum(pool, root, k)
    start = _seed_start(Y, n)
    seen = _quick_spy(monkeypatch)
    with pytest.warns(PangeoCertifiedGapWarning):
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=40, band_proof=False)
    assert d["search"] == "no_survivor_design" and d["columns_kept"] > 0
    assert seen[0][:2] == ("proved", 0)                          # the search of the survivors ended, with no design
    assert d["lagrangian_bound"] < d["cutoff"] < d["start_upper"]
    assert d["dual_bound"] == d["cutoff"]
    assert Fraction(d["dual_bound"]) <= opt_lo                    # and the cutoff is below the arm's optimum
    assert d["status"] == "certified_gap" and _same_groups(chosen, start)
    assert d["mip_gap"] == pytest.approx((d["objective_upper"] - d["cutoff"]) / d["objective_value"], rel=1e-9)


@pytest.mark.parametrize("limit, status", [(0, None), (1, "node_limit")])
def test_survivors_not_searched_to_the_end_leave_the_bound_at_the_root(monkeypatch, limit, status):
    """The same arm with the quick search off, or stopped at its first node: nothing says the survivors hold no
    design, so a design may still cost less than the cutoff and the bound stays the root's."""
    n = 12
    Y = _panel(0, n)
    start = _seed_start(Y, n)
    seen = _quick_spy(monkeypatch)
    with pytest.warns(PangeoCertifiedGapWarning):
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=40, search_node_limit=limit)
    assert d["search"] == "no_survivor_design" and d["columns_kept"] > 0
    assert [s[0] for s in seen] == ([] if status is None else [status])
    assert d["lagrangian_bound"] < d["cutoff"]
    assert d["dual_bound"] == d["lagrangian_bound"]
    assert _same_groups(chosen, start)


def test_a_quick_search_cut_short_by_the_cut_start_switch_leaves_the_bound_at_the_root(monkeypatch):
    n = 12
    Y = _panel(0, n)
    monkeypatch.setattr(cover, "STREAMED_CUT_START_LIMIT", 1)
    seen = _quick_spy(monkeypatch)
    with pytest.warns(PangeoCertifiedGapWarning):
        _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), max_columns=40)
    assert seen == [("node_limit", 0, 1)] and d["search"] == "no_survivor_design"
    assert d["dual_bound"] == d["lagrangian_bound"] < d["cutoff"]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(6, 12), cap=st.integers(1, 200),
       limit=st.sampled_from([None, None, 0, 1, 2, 5]))
@example(seed=0, n=12, cap=40, limit=None)        # proved to hold none: the cutoff
@example(seed=0, n=12, cap=40, limit=1)           # stopped at its first node: the root's bound
@example(seed=5, n=10, cap=1, limit=None)         # no survivor at all: the cutoff is the root's bound
def test_with_no_survivor_design_the_bound_is_the_cutoff_exactly_when_the_search_proved_it(seed, n, cap, limit):
    """Over arms, caps and quick-search budgets, with the proof past the cutoff off (``band_proof``): the bound
    never passes the arm's optimum; and where the survivors give no design, it is the cutoff when the quick search
    ended having found none, and the root's bound when the search was off or stopped at its limit."""
    Y = _panel(seed, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    _, opt_lo = _optimum(pool, root, k)
    start = _seed_start(Y, n)
    kw = {} if limit is None else dict(search_node_limit=limit)
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        seen = _quick_spy(mp)
        chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=start, max_columns=cap, band_proof=False, **kw)
    assert Fraction(d["dual_bound"]) <= opt_lo
    assert d["lagrangian_bound"] <= d["dual_bound"] <= d["cutoff"]
    if d["search"] == "no_survivor_design":
        proved = bool(seen) and seen[0][:2] == ("proved", 0)
        assert d["dual_bound"] == (d["cutoff"] if proved else d["lagrangian_bound"])
        assert _same_groups(chosen, start)
        if not d["columns_kept"]:
            assert not seen and d["cutoff"] == d["lagrangian_bound"]


@pytest.mark.parametrize("bad, match", [
    (lambda s: s[:-1], "cover every market"),
    (lambda s: s + [{"members": np.array([99, 98]), "score": 0.0, "side_a": np.array([99]),
                     "side_b": np.array([98])}], "not in the arm"),
])
def test_streamed_refuses_a_bad_start(bad, match):
    n = 8
    Y = _panel(6, n)
    with pytest.raises(MlsynthConfigError, match=match):
        streamed.solve_streamed(np.arange(n), Y, Q, start=bad(_seed_start(Y, n)))


@pytest.mark.parametrize("kw, match", [
    (dict(max_columns=0), "max_columns"),
    (dict(certify_node_limit=-1), "certify_node_limit"),
    (dict(search_node_limit=True), "search_node_limit"),
])
def test_streamed_refuses_bad_limits(kw, match):
    n = 8
    Y = _panel(6, n)
    with pytest.raises(MlsynthConfigError, match=match):
        streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), **kw)


# ---------------------------------------------------------------- logging (CLAUDE.md invariant 10)

def test_streamed_is_silent_by_default(caplog):
    n = 8
    Y = _panel(2, n)
    with caplog.at_level(logging.DEBUG, logger=streamed.__name__):
        streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n))
    assert not [r for r in caplog.records if r.name == streamed.__name__]


def test_streamed_logs_each_round_and_stage_when_verbose(caplog):
    n = 8
    Y = _panel(2, n)
    with caplog.at_level(logging.INFO, logger=streamed.__name__):
        streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), verbose=True)
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == streamed.__name__)
    assert "round 1" in text and "bound L" in text and "survivors" in text and "result" in text


# ---------------------------------------------------------------- the pipeline past the column limit

from mlsynth import PANGEO                                                       # noqa: E402
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, pipeline     # noqa: E402
from mlsynth.utils.pangeo_helpers.config import PANGEOConfig                      # noqa: E402

BASE = dict(outcome="sales", arm="arm", unitid="unit", time="time")


def _fit(n, **kw):
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=24, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        return PANGEO(dict(df=df, **BASE, max_supergeo_size=Q, compute_power=False, **kw)).fit()


def test_config_certifies_past_the_limit_by_default():
    df = make_seasonal_sales_panel(units_per_arm=8, arms=("A",), T=24, seed=0)
    cfg = PANGEOConfig(df=df, **BASE)
    assert cfg.certify_past_column_limit is True and cfg.verbose is False


def test_past_the_limit_the_arm_is_certified_from_its_strata_design(monkeypatch):
    n = 12
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q) - 1)
    # The strata's start: the side-means start, which takes its place under ss_res, has its own tests
    # (test_pangeo_side_means.py).
    monkeypatch.setattr(side_means, "applies", lambda *a, **kw: False)
    res = _fit(n)
    d = res.metadata["solver_diagnostics"]["A"]
    assert d["path"] == "streamed"
    assert res.metadata["heuristic_arms"] == [] and res.metadata["streamed"] == ["arm 'A'"]
    assert "exact-cover search" in res.metadata["solver"]
    assert set(res.automatic_strata) == {"A"}                     # the start design is still reported
    assert d["objective_value"] <= res.automatic_strata["A"].cost + 1e-9
    assert d["dual_bound"] <= d["objective_upper"]
    assert d["columns_kept"] <= columns.MAX_COLUMNS
    rep = res.mip_reports["A"]
    assert rep.dual_bound == d["dual_bound"] and rep.search == d["search"]


def test_past_the_limit_the_bound_holds_the_exact_optimum(monkeypatch):
    n = 12
    _, d_exact = columns.solve_exact(np.arange(n), *_arm_window(n), Q)
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q) - 1)
    d = _fit(n).metadata["solver_diagnostics"]["A"]
    assert d["dual_bound"] <= d_exact["objective_upper"] + 1e-9
    assert d["objective_value"] >= d_exact["dual_bound"] - 1e-9


def _arm_window(n):
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=24, seed=0)
    inp = prepare_pangeo_inputs(df=df, **BASE)
    e = pipeline._windows(inp.Y.shape[1], 1.0)[0]             # nothing is judged, so the design reads every week
    return (inp.Y[:, e][np.asarray(inp.arm_units["A"])],)


def test_switched_off_past_the_limit_the_strata_design_is_returned(monkeypatch):
    n = 12
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q) - 1)
    res = _fit(n, certify_past_column_limit=False)
    assert res.metadata["solver_diagnostics"]["A"]["path"] == "automatic_strata"
    assert res.metadata["heuristic_arms"] == ["A"]


def test_within_the_limit_nothing_streams(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("an arm the exact path scores was streamed")
    monkeypatch.setattr(streamed, "solve_streamed", boom)
    res = _fit(8)
    assert res.metadata["solver_diagnostics"]["A"].get("path") != "streamed"


def test_verbose_reaches_the_streamed_solver(monkeypatch, caplog):
    n = 12
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(n, Q) - 1)
    with caplog.at_level(logging.INFO, logger=streamed.__name__):
        _fit(n, verbose=True)
    assert any("result" in r.getMessage() for r in caplog.records if r.name == streamed.__name__)


def test_an_imposed_stratum_past_the_limit_is_certified_inside_it(monkeypatch):
    regions = {f"A{i}": "big" if i < 12 else "small" for i in range(16)}
    df = make_seasonal_sales_panel(units_per_arm=16, arms=("A",), T=24, seed=1)
    df["region"] = df["unit"].map(regions)
    monkeypatch.setattr(columns, "MAX_COLUMNS", columns.count_columns(12, Q) - 1)   # 12 too many, 4 not
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        res = PANGEO(dict(df=df, **BASE, max_supergeo_size=Q, compute_power=False, strata="region")).fit()
    assert res.metadata["heuristic_strata"] == [] and res.metadata["heuristic_arms"] == []
    assert len(res.metadata["streamed"]) == 1 and "big" in res.metadata["streamed"][0]
    assert set(res.stratum_reports["A"]) == {"big", "small"}
    assert res.stratum_reports["A"]["big"].search in ("proved", "certified", "node_limit", "no_survivor_design")
    for p in res.arm_designs["A"].pairs:
        assert {regions[u] for u in p.treatment + p.control} == {p.stratum}


# ---------------------------------------------------------------- every stage, and the edges of the inputs

def test_scorer_refuses_an_unknown_objective_and_weighted_without_weights():
    Y = _panel(1, 6)
    with pytest.raises(ValueError, match="Unknown objective"):
        streamed.Scorer(np.arange(6), Y, Q, objective="nope")
    with pytest.raises(ValueError, match="requires weights"):
        streamed.Scorer(np.arange(6), Y, Q, objective="weighted")


def test_threshold_of_minus_infinity_keeps_nothing():
    Y = _panel(1, 6)
    sr = streamed.stream_root(streamed.Scorer(np.arange(6), Y, Q), columns.min_groups(6, Q, 1))
    assert streamed.threshold(sr, -np.inf) == -np.inf


def test_streamed_refuses_more_pairs_than_a_design_can_hold():
    n = 8
    Y = _panel(6, n)
    with pytest.raises(MlsynthConfigError, match="min_pairs"):
        streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), min_pairs=n)


def test_the_proof_finishes_after_a_capped_quick_search(monkeypatch, caplog):
    n = 10
    Y = _panel(7, n)
    monkeypatch.setattr(cover, "STREAMED_QUICK_LIMIT", 1)
    with caplog.at_level(logging.INFO, logger=streamed.__name__):
        _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), verbose=True)
    assert d["search"] == "proved" and d["status"] == "optimal" and d["search_start"] in ("start_design",
                                                                                         "quick_design")
    assert any("proof search" in r.getMessage() for r in caplog.records)


def test_popmusic_and_the_certificate_run_after_a_capped_proof(caplog):
    n = 12
    Y = _panel(11, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    _, opt_lo = _optimum(pool, root, k)
    with caplog.at_level(logging.INFO, logger=streamed.__name__), warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), search_node_limit=2,
                                       popmusic_node_limit=10 ** 5, certify_node_limit=10 ** 6, verbose=True)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "POPMUSIC" in text and "certificate" in text
    assert d["popmusic_nodes"] >= 0 and d["certify_rounds"] >= 1
    assert 0 <= d["certify_fitted"] <= d["certify_rounds"]
    assert Fraction(d["dual_bound"]) <= opt_lo


def test_the_certificates_fitted_rounds_are_reported(monkeypatch):
    """The rounds the certificate ran below a fitted cutoff (:func:`columns._certify`) reach the diagnostics."""
    n = 12
    Y = _panel(11, n)
    real = columns._certify
    monkeypatch.setattr(columns, "_certify", lambda *a, **kw: {**real(*a, **kw), "fitted": 2})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), search_node_limit=2,
                                       popmusic_node_limit=10 ** 5, certify_node_limit=10 ** 6)
    assert d["certify_fitted"] == 2


def test_the_start_is_kept_when_the_search_returns_a_dearer_design(monkeypatch):
    """The guard behind "never worse than the start": a search that hands back a design dearer than the start (here
    the seed partition, from a search replaced to return it) leaves the start as the design."""
    n = 12
    Y = _panel(0, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    best = pool.candidates(cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10 ** 9).rows)
    seed_rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)

    def dear(sp, sroot, *a, **kw):                     # every group survives, so full rows are pool rows
        return dict(search="proved", rows=np.searchsorted(sp.full_rows, seed_rows), lower=sroot.bound, nodes=1,
                    kept=len(sp), seconds=0.0)
    monkeypatch.setattr(columns, "_search", dear)
    chosen, d = streamed.solve_streamed(np.arange(n), Y, Q, start=best, max_columns=10 ** 6)
    assert d["objective_value"] == pytest.approx(_cost(best), rel=1e-12)
    assert sorted(sorted(map(int, g["members"])) for g in chosen) == \
        sorted(sorted(map(int, g["members"])) for g in best)


def test_verbose_sets_the_logger_to_info_when_it_has_no_level():
    old = streamed.logger.level
    try:
        streamed.logger.setLevel(logging.NOTSET)
        n = 8
        Y = _panel(2, n)
        streamed.solve_streamed(np.arange(n), Y, Q, start=_seed_start(Y, n), verbose=True)
        assert streamed.logger.level == logging.INFO
    finally:
        streamed.logger.setLevel(old)
        for h in list(streamed.logger.handlers):
            streamed.logger.removeHandler(h)


def test_a_proof_over_the_survivors_above_the_cutoff_is_not_an_optimum():
    """With the cutoff below every design (the optimum's own bound, cut by a small cap), the survivors' optimum
    lies above it: from the survivors alone the arm's bound is the cutoff and the design is reported with a gap,
    not as optimal. The cases past the cutoff (``band_proof``, on by default) are what can go further: the bound
    they give is at least the cutoff, and the design is reported optimal only when they proved it."""
    n = 12
    Y = _panel(0, n)
    k = columns.min_groups(n, Q, 1)
    pool, root = _stored(Y, n, k)
    best = pool.candidates(cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10 ** 9).rows)
    with pytest.warns(PangeoCertifiedGapWarning):
        _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=best, max_columns=60, band_proof=False)
    assert d["cutoff"] < d["start_upper"]
    assert d["status"] == "certified_gap"
    assert d["dual_bound"] == pytest.approx(d["cutoff"], rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoCertifiedGapWarning)
        _, on = streamed.solve_streamed(np.arange(n), Y, Q, start=best, max_columns=60)
    assert on["band_proof"] != "off" and on["dual_bound"] >= d["dual_bound"]
    assert (on["status"] == "optimal") == (on["band_proof"] == "proved" and on["mip_gap"] < 1e-9)
    assert on["objective_upper"] == d["objective_upper"]         # the start is the optimum either way
