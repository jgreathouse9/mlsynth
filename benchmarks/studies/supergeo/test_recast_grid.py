from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import covariate_paths as cp
from benchmarks.studies.supergeo import cover_branch as cb
from benchmarks.studies.supergeo import recast_grid as rg
from benchmarks.studies.supergeo.test_covariate_paths import _small
from mlsynth.utils.pangeo_helpers import columns
from mlsynth.utils.geox_helpers.simulate import simulate_recast_panel

DAYS = {"A1": (90, 15), "A2": (90, 15), "A4": (30, 15)}


def test_a_panel_has_three_series_over_every_market_in_both_windows():
    XD, XH, z = rg.recast_panel(0, n=8, scenario="A1")
    assert XD.shape == (8, 90, 3) and XH.shape == (8, 15, 3)
    assert np.isfinite(XD).all() and np.isfinite(XH).all() and (XD > 0).all() and (XH > 0).all()
    assert z.shape == (8,) and (z == 0).all()


@pytest.mark.parametrize("scenario", rg.SCENARIOS)
def test_each_series_is_the_recast_panel_of_its_own_seed(scenario):
    XD, XH, _ = rg.recast_panel(3, n=6, scenario=scenario)
    for j in range(3):
        wide, _, _, pre = simulate_recast_panel(scenario, 0.0, rg.series_seed(3, j), n_control=5)
        Y = wide.to_numpy().T
        assert pre == DAYS[scenario][0]
        assert np.array_equal(XD[:, :, j], Y[:, :pre]) and np.array_equal(XH[:, :, j], Y[:, pre:])


def test_the_three_series_are_different_draws():
    XD, _, _ = rg.recast_panel(1, n=6)
    assert not np.array_equal(XD[:, :, 0], XD[:, :, 1])
    assert not np.array_equal(XD[:, :, 1], XD[:, :, 2])


def test_the_same_seed_gives_the_same_panel_and_another_seed_another():
    a, b, c = rg.recast_panel(2, n=6), rg.recast_panel(2, n=6), rg.recast_panel(5, n=6)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_series_seeds_never_collide_across_panels():
    seeds = {rg.series_seed(s, j) for s in range(200) for j in range(3)}
    assert len(seeds) == 600


def test_the_outlier_scenario_inflates_one_market():
    base, _, _ = rg.recast_panel(4, n=10, scenario="A1")
    out, _, _ = rg.recast_panel(4, n=10, scenario="A2")
    ratio = out[:, :, 0].mean(axis=1) / base[:, :, 0].mean(axis=1)
    assert np.sum(~np.isclose(ratio, 1.0)) == 1 and ratio.max() == pytest.approx(5.0)


def test_the_short_scenario_has_thirty_design_days():
    XD, XH, _ = rg.recast_panel(0, n=6, scenario="A4")
    assert XD.shape[1] == 30 and XH.shape[1] == 15


def test_the_smallest_panel_has_four_markets():
    XD, _, _ = rg.recast_panel(0, n=4)
    assert XD.shape[0] == 4


def test_extra_arguments_from_the_study_are_ignored():
    """``covariate_paths.panel`` is called with ``k``; a generator standing in for it takes and ignores it."""
    a = rg.recast_panel(0, n=6, k=4)
    b = rg.recast_panel(0, n=6)
    assert np.array_equal(a[0], b[0])


@pytest.mark.parametrize("scenario", ["A3", "B1", "", "a1"])
def test_a_scenario_outside_the_grid_is_refused(scenario):
    with pytest.raises(ValueError, match="scenario"):
        rg.recast_panel(0, n=6, scenario=scenario)


@pytest.mark.parametrize("n", [3, 0, -2])
def test_fewer_than_four_markets_are_refused(n):
    with pytest.raises(ValueError, match="markets"):
        rg.recast_panel(0, n=n)


@pytest.mark.parametrize("seed", [-1, 10_000_000])
def test_a_seed_outside_the_range_is_refused(seed):
    with pytest.raises(ValueError, match="seed"):
        rg.recast_panel(seed, n=6)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, rg.MAX_SEED), st.integers(4, 30), st.sampled_from(rg.SCENARIOS))
def test_every_panel_in_the_domain_is_its_three_recast_draws(seed, n, scenario):
    XD, XH, z = rg.recast_panel(seed, n=n, scenario=scenario)
    pre, post = DAYS[scenario]
    assert XD.shape == (n, pre, 3) and XH.shape == (n, post, 3) and z.shape == (n,)
    assert np.isfinite(XD).all() and (XD > 0).all() and (XH > 0).all()
    j = seed % 3
    wide, _, _, _ = simulate_recast_panel(scenario, 0.0, rg.series_seed(seed, j), n_control=n - 1)
    assert np.array_equal(XD[:, :, j], wide.to_numpy().T[:, :pre])


@settings(max_examples=40, deadline=None)
@given(st.integers(-5, rg.MAX_SEED + 5), st.integers(-2, 8), st.text(max_size=3))
def test_the_generator_returns_a_panel_or_raises_value_error(seed, n, scenario):
    """Over every argument, invalid ones included: a panel when all three are in range, else ValueError."""
    ok = 0 <= seed <= rg.MAX_SEED and n >= 4 and scenario in rg.SCENARIOS
    if ok:
        assert rg.recast_panel(seed, n=n, scenario=scenario)[0].shape[0] == n
    else:
        with pytest.raises(ValueError):
            rg.recast_panel(seed, n=n, scenario=scenario)



def _case(seed, eps, n=8):
    S, W = _small(seed, n=n)
    t = cp.column_table(S, W)
    zK = cp.design_cost(S, columns.solve_exact(np.arange(n), np.ascontiguousarray(S), cp.Q)[0])
    return S, W, t, zK, (1 + eps) * zK * (1 + 1e-12) + 1e-12


def test_highs_proves_the_budget_optimum_of_a_small_panel():
    S, W, t, zK, cap = _case(4, 0.02)
    rec = rg.highs_case(t, cap, time_limit=60.0)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, 0.02))
    assert rec["status"] == "optimal" and rec["weather"] == pytest.approx(opt, rel=1e-9)
    assert rec["bound"] == pytest.approx(opt, rel=1e-9) and rec["gap"] == pytest.approx(0.0, abs=1e-9)
    assert rec["columns"] == len(t["members"]) and rec["seconds"] >= 0


def test_a_highs_result_cut_off_with_a_design_keeps_its_bound_and_gap():
    res = SimpleNamespace(status=1, fun=5.0, mip_dual_bound=4.0, mip_node_count=17)
    rec = rg.highs_record(res, 2.5, 10)
    assert rec == {"status": "time_limit", "weather": 5.0, "bound": 4.0, "gap": pytest.approx(0.2),
                   "mip_nodes": 17, "seconds": 2.5, "columns": 10}


def test_a_highs_result_cut_off_before_any_design_has_no_weather_and_no_gap():
    res = SimpleNamespace(status=1, fun=None, mip_dual_bound=3.0, mip_node_count=0)
    rec = rg.highs_record(res, 1.0, 10)
    assert rec["status"] == "time_limit" and rec["weather"] is None and rec["gap"] is None
    assert rec["bound"] == 3.0


def test_a_highs_result_without_a_dual_bound_reports_none():
    res = SimpleNamespace(status=2, fun=None)
    rec = rg.highs_record(res, 0.1, 4)
    assert rec["status"] == "infeasible" and rec["bound"] is None and rec["mip_nodes"] is None


@pytest.mark.parametrize("code,name", [(0, "optimal"), (1, "time_limit"), (2, "infeasible"), (3, "unbounded"),
                                       (4, "other"), (9, "other")])
def test_every_highs_status_has_a_name(code, name):
    assert rg.highs_record(SimpleNamespace(status=code, fun=None), 0.0, 1)["status"] == name


@pytest.mark.parametrize("limit", [0.0, -3.0, float("nan")])
def test_highs_refuses_a_nonpositive_time_limit(limit):
    S, W, t, zK, cap = _case(0, 0.02)
    with pytest.raises(ValueError, match="time_limit"):
        rg.highs_case(t, cap, time_limit=limit)


@settings(max_examples=8, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.02, 0.05, 0.1]))
def test_highs_and_the_branch_and_bound_agree_on_every_small_panel(seed, eps):
    """The grid's two solvers, cross-validated: on panels small enough to prove, both reach the same optimum."""
    S, W, t, zK, cap = _case(seed, eps)
    rec = rg.highs_case(t, cap, time_limit=60.0)
    out = cb.branch_and_bound(lambda cons, trace: cb.table_node(t, cap, cons), cap)
    assert rec["status"] == "optimal" and out["proved"]
    assert rec["weather"] == pytest.approx(out["weather"], rel=1e-9, abs=1e-9)


def test_the_bespoke_case_proves_the_optimum_and_records_its_search():
    S, W, t, zK, cap = _case(4, 0.02)
    events, lines = [], []
    rec = rg.bespoke_case(S, W, t, cap, time_limit=600.0, trace=events.append, log=lambda *r: lines.append(r))
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, 0.02))
    assert rec["proved"] and rec["stopped"] is None and rec["weather"] == pytest.approx(opt, rel=1e-9)
    assert rec["gap"] == pytest.approx(0.0, abs=1e-9) and rec["root_gap"] >= rec["gap"]
    assert rec["kept_groups"] <= len(t["members"]) and 1 <= len(lines) <= rec["nodes"]
    assert rec["sales"] <= cap * (1 + 1e-12)
    assert sum(e["event"] == "node" for e in events) == rec["nodes"]
    assert any(e["event"] == "filter" for e in events)


def test_a_bespoke_case_out_of_time_reports_its_stop_and_a_valid_bound():
    S, W, t, zK, cap = _case(4, 0.02)
    full = rg.bespoke_case(S, W, t, cap, time_limit=600.0)
    ticks = iter(range(10**6))
    rec = rg.bespoke_case(S, W, t, cap, time_limit=1.0, clock=lambda: float(next(ticks)))
    if full["nodes"] > 1:
        assert rec["stopped"] == "time_limit" and rec["nodes"] < full["nodes"]
    assert rec["bound"] <= full["weather"] * (1 + 1e-9) <= rec["weather"] * (1 + 2e-9)


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
def test_the_bespoke_case_refuses_a_nonpositive_time_limit(limit):
    S, W, t, zK, cap = _case(0, 0.02)
    with pytest.raises(ValueError, match="time_limit"):
        rg.bespoke_case(S, W, t, cap, time_limit=limit)


@settings(max_examples=8, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.02, 0.05, 0.1]))
def test_the_bespoke_case_and_highs_agree_on_every_small_panel(seed, eps):
    S, W, t, zK, cap = _case(seed, eps)
    a = rg.bespoke_case(S, W, t, cap, time_limit=600.0)
    b = rg.highs_case(t, cap, time_limit=60.0)
    assert a["proved"] and b["status"] == "optimal"
    assert a["weather"] == pytest.approx(b["weather"], rel=1e-9, abs=1e-9)


def test_highs_is_silent_unless_asked(capfd):
    S, W, t, zK, cap = _case(1, 0.05)
    rg.highs_case(t, cap, time_limit=60.0)
    assert "HiGHS" not in capfd.readouterr().out
    rg.highs_case(t, cap, time_limit=60.0, disp=True)
    assert "HiGHS" in capfd.readouterr().out


def test_highs_is_asked_for_a_zero_gap_within_the_limit(monkeypatch):
    import scipy.optimize
    real, seen = scipy.optimize.milp, []

    def spy(*args, **kw):
        seen.append(dict(kw["options"]))
        return real(*args, **kw)
    monkeypatch.setattr(scipy.optimize, "milp", spy)
    S, W, t, zK, cap = _case(2, 0.05)
    rg.highs_case(t, cap, time_limit=37.0)
    assert seen == [{"mip_rel_gap": 0.0, "time_limit": 37.0, "disp": False, "presolve": True}]


def test_highs_presolves_unless_told_not_to(monkeypatch):
    import scipy.optimize
    real, seen = scipy.optimize.milp, []

    def spy(*args, **kw):
        seen.append(kw["options"]["presolve"])
        return real(*args, **kw)
    monkeypatch.setattr(scipy.optimize, "milp", spy)
    S, W, t, zK, cap = _case(2, 0.05)
    rg.highs_case(t, cap, time_limit=37.0)
    rg.highs_case(t, cap, time_limit=37.0, presolve=False)
    rg.highs_case(t, cap, time_limit=37.0, presolve=True)
    assert seen == [True, False, True]


@settings(max_examples=8, deadline=None)
@given(st.integers(0, 2**16), st.sampled_from([0.01, 0.02, 0.05, 0.1]))
def test_highs_without_presolve_reaches_the_optimum_it_reaches_with_it(seed, eps):
    S, W, t, zK, cap = _case(seed, eps)
    a = rg.highs_case(t, cap, time_limit=60.0)
    b = rg.highs_case(t, cap, time_limit=60.0, presolve=False)
    assert a["status"] == b["status"] == "optimal"
    assert a["weather"] == pytest.approx(b["weather"], rel=1e-9, abs=1e-9)
    assert b["gap"] == pytest.approx(0.0, abs=1e-9) and b["columns"] == a["columns"]


def test_the_grid_has_one_highs_arm_that_presolves_and_one_that_does_not():
    assert rg.HIGHS_ARMS == {"highs": True, "highs-presolve-off": False}
    assert rg.SOLVERS == ("capped", "bespoke", "highs", "highs-presolve-off")


def test_the_root_record_is_the_first_node():
    S, W, t, zK, cap = _case(4, 0.02)
    events = []
    rec = rg.bespoke_case(S, W, t, cap, time_limit=600.0, trace=events.append)
    first = next(e for e in events if e["event"] == "node" and e["node"] == 1)
    assert rec["nodes"] > 1 and rec["root_bound"] == first["node_bound"]
    assert rec["root_gap"] > rec["gap"]


# ---- the capped tree as the grid's arm

def test_the_capped_case_proves_the_optimum_and_records_its_stages():
    S, W, t, zK, cap = _case(4, 0.02)
    events = []
    rec = rg.capped_case(S, W, t, cap, time_limit=600.0, trace=events.append)
    opt = sum(t["weather"][j] for j in cp.budget_design(t, zK, 0.02))
    assert rec["proved"] and rec["stopped"] is None and rec["weather"] == pytest.approx(opt, rel=1e-9)
    assert rec["gap"] == pytest.approx(0.0, abs=1e-9) and rec["root_gap"] >= rec["gap"]
    assert rec["bound"] <= opt * (1 + 1e-12) and rec["sales"] <= cap * (1 + 1e-12)
    assert rec["kept_groups"] <= len(t["members"]) and rec["nodes"] >= 0
    assert rec["seconds"] >= rec["root_seconds"] + rec["finder_seconds"] + rec["proof_seconds"] - 1e-6
    assert events[0]["event"] == "root" and events[-1]["event"] == "proof"
    assert "design" not in rec


def test_the_capped_record_counts_the_finders_tries_and_nodes(monkeypatch):
    from benchmarks.studies.supergeo import capped_tree as ct
    S, W, t, zK, cap = _case(4, 0.02)
    real, events = ct.solve, []
    monkeypatch.setattr(ct, "solve", lambda *a, **k: real(*a, alpha=4, delta=2, sub_limit=1, tries=3, **k))
    rec = rg.capped_case(S, W, t, cap, time_limit=600.0, trace=events.append)
    tried = [e for e in events if e["event"] == "try" and not e.get("deep")]
    assert rec["finder_tries"] == len(tried) > rec["finder_moves"] >= 1
    assert rec["finder_nodes"] == sum(e["nodes"] for e in tried) >= 1
    assert rec["proved"]


def test_the_capped_record_carries_the_deep_pass_and_the_proof_runs(monkeypatch):
    from benchmarks.studies.supergeo import capped_tree as ct
    S, W, t, zK, cap = _case(4, 0.02)
    real = ct.solve
    marks = {"deep_limit": 77, "deep_seconds": 1.5, "deep_weather": 2.5, "deep_moves": 3, "deep_nodes": 4,
             "deep_improved": 5, "deep_stopped": "stopped", "proof_runs": 2, "proof_nodes_all": 6}
    monkeypatch.setattr(ct, "solve", lambda *a, **k: {**real(*a, **k), **marks})
    rec = rg.capped_case(S, W, t, cap, time_limit=600.0)
    assert {k: rec[k] for k in marks} == marks


def test_the_capped_case_runs_the_deep_pass_of_the_solvers_default():
    from benchmarks.studies.supergeo import capped_tree as ct
    S, W, t, zK, cap = _case(4, 0.02)
    rec = rg.capped_case(S, W, t, cap, time_limit=600.0)
    assert rec["deep_limit"] == ct.DEEP_LIMIT and rec["proof_runs"] in (1, 2) and rec["proved"]
    assert rec["nodes"] <= rec["proof_nodes_all"] and rec["deep_seconds"] <= rec["proof_seconds"]


def test_a_capped_case_out_of_time_reports_its_stop_and_the_roots_bound():
    S, W, t, zK, cap = _case(4, 0.02)
    full = rg.capped_case(S, W, t, cap, time_limit=600.0)
    ticks = iter(range(10**6))
    rec = rg.capped_case(S, W, t, cap, time_limit=1.0, clock=lambda: float(next(ticks)))
    assert not rec["proved"] and rec["stopped"] == "time_limit"
    assert rec["bound"] == rec["root_bound"] <= full["weather"] * (1 + 1e-9) <= rec["weather"] * (1 + 2e-9)
    assert rec["gap"] == pytest.approx((rec["weather"] - rec["bound"]) / abs(rec["weather"]))


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
def test_the_capped_case_refuses_a_nonpositive_time_limit(limit):
    S, W, t, zK, cap = _case(4, 0.02)
    with pytest.raises(ValueError, match="time_limit"):
        rg.capped_case(S, W, t, cap, time_limit=limit)


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(0, 40), eps=st.sampled_from([0.01, 0.05, 0.2, 1.0]))
def test_the_capped_case_and_highs_agree_on_every_small_panel(seed, eps):
    S, W, t, zK, cap = _case(seed, eps)
    a = rg.capped_case(S, W, t, cap, time_limit=600.0)
    b = rg.highs_case(t, cap, time_limit=60.0)
    assert a["proved"] and b["status"] == "optimal"
    assert a["weather"] == pytest.approx(b["weather"], rel=1e-9, abs=1e-9)


def test_the_capped_records_root_gap_is_the_roots_and_its_gap_the_returned_designs():
    S, W, t, zK, cap = _case(10, 0.5)                           # the root's design is not the optimum here
    rec = rg.capped_case(S, W, t, cap, time_limit=600.0)
    assert rec["proved"] and rec["root_weather"] > rec["weather"] * (1 + 1e-6)
    assert rec["gap"] == pytest.approx(0.0, abs=1e-9)
    assert rec["root_gap"] == pytest.approx((rec["root_weather"] - rec["root_bound"]) / rec["root_weather"])
    assert rec["root_gap"] > 1e-6
