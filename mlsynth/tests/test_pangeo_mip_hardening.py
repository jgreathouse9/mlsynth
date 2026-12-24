"""PANGEO's exact-cover MIP, hardened: gaps of zero by default, one retry with presolve off, and the solve reported.

HiGHS stops a MIP at a relative gap of 1e-4 by default and reports "optimal". On a 20-market instance with one
outlying market (the supergeo study's default-gap instance) both backends returned 281,977,490 against the optimum
281,971,264, the proven gap 2.2e-5 and HiGHS's own dual bound at the optimum. HiGHS's presolve returned "Solve
error" on a feasible 14-market LP master (fixture presolve_failure_master.json) and the simplex solved it with
presolve off. The solve's status, its retry and its proven gap are reported on the result (PangeoResults.mip_reports)
and in the metadata.
"""
from __future__ import annotations

import itertools
import json
import pathlib

import cvxpy as cp
import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, mip
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport

pytestmark = pytest.mark.skipif(not mip._highspy_available(), reason="highspy not installed")

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "pangeo" / "presolve_failure_master.json"

# The supergeo study's default-gap instance: 20 markets, one outlier, every group of 2 to 4 with its best split.
DEFAULT_GAP_Z = np.array([58.0, 50.0, 68.0, 22.0, 76.0, 22.0, 67.0, 77.0, 77.0, 3.0, 33.0, 60.0, 27.0, 7.0, 55.0,
                          39.0, 11.0, 9.0, 53.0, 17022.0])
DEFAULT_GAP_OPT = 281971264.0


def _group_cost(z, g):
    S = z[list(g)].sum()
    return min((2 * z[list(A)].sum() - S) ** 2 for r in range(1, len(g)) for A in itertools.combinations(g, r))


def _candidates(z, sizes=(2, 3, 4)):
    n = len(z)
    return [dict(members=list(g), score=float(_group_cost(z, g)), side_a=[g[0]], side_b=list(g[1:]))
            for k in sizes for g in itertools.combinations(range(n), k)]


def _brute(cands, n):
    by_first = {}
    for c in cands:
        by_first.setdefault(min(c["members"]), []).append(c)
    best = [np.inf]

    def go(left, acc):
        if acc >= best[0]:
            return
        if not left:
            best[0] = acc
            return
        i = min(left)
        for c in by_first.get(i, []):
            if set(c["members"]) <= left:
                go(left - set(c["members"]), acc + c["score"])

    go(frozenset(range(n)), 0.0)
    return best[0]


def _objective(chosen):
    return sum(c["score"] for c in chosen)


# --- the gap -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["mlsynth", "highspy", "cvxpy"])
def test_the_default_gap_instance_is_solved_to_its_optimum(backend):
    """Smoke and unit: with the default gaps (0) every backend returns the optimum, and the diagnostics say the gap
    asked for was 0 and was enforced."""
    cands = _candidates(DEFAULT_GAP_Z)
    chosen, d = mip.solve_partition(cands, np.arange(20), return_diagnostics=True, backend=backend)
    assert _objective(chosen) == DEFAULT_GAP_OPT
    assert d["status"] == "optimal"
    assert d["mip_rel_gap_requested"] == 0.0 and d["mip_abs_gap_requested"] == 0.0
    assert d["gap_enforced"] is True
    assert d["presolve_retry"] is False


@pytest.mark.parametrize("backend", ["mlsynth", "highspy", "cvxpy"])
def test_a_stated_gap_is_applied_and_reported(backend):
    """Unit: a stated relative gap is passed to the solver and echoed; the design costs no more than the optimum
    times (1 + gap) and the proven gap reported is within it."""
    cands = _candidates(DEFAULT_GAP_Z)
    chosen, d = mip.solve_partition(cands, np.arange(20), return_diagnostics=True, backend=backend,
                                    mip_rel_gap=1e-4)
    assert d["mip_rel_gap_requested"] == 1e-4
    assert DEFAULT_GAP_OPT <= _objective(chosen) <= DEFAULT_GAP_OPT * (1 + 1e-4)
    assert d["mip_gap"] is not None and d["mip_gap"] <= 1e-4 + 1e-12


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**9), n=st.integers(4, 9), spread=st.sampled_from([1.0, 1e3, 1e6]),
       backend=st.sampled_from(["mlsynth", "highspy", "cvxpy"]))
def test_the_partition_is_the_brute_force_optimum(seed, n, spread, backend):
    """Property: over random panels with costs spread over up to six decades, the partition's objective equals the
    least exact cover by brute force, on every backend, with the proven gap at most the requested 0."""
    rng = np.random.default_rng(seed)
    z = rng.normal(100.0, 20.0, n) * rng.choice([1.0, spread], n, p=[0.8, 0.2])
    cands = _candidates(z)
    chosen, d = mip.solve_partition(cands, np.arange(n), return_diagnostics=True, backend=backend)
    want, got = _brute(cands, n), _objective(chosen)
    # The proven gap covers the distance from the optimum. It is 0, except that the library's solver can stop within
    # the rounding of the largest cost and says so.
    assert want * (1 - 1e-9) - 1e-9 <= got <= want * (1 + 1e-9) + d["mip_gap"] * got + 1e-9
    assert d["mip_gap"] * got <= 1e-13 * max(c["score"] for c in cands) + 1e-9 * want + 1e-9
    assert sorted(u for c in chosen for u in c["members"]) == list(range(n))


# --- the retry -----------------------------------------------------------------------------------------------------

def _fixture_master():
    """The supergeo study's node master: partition rows (= 1), subset-row cuts (<= 1), artificial singletons."""
    import highspy
    fx = json.loads(FIXTURE.read_text())
    cols = [tuple(c) for c in fx["cols"]]; costs = [float.fromhex(c) for c in fx["costs"]]
    cuts = [tuple(c) for c in fx["cuts"]]; n = fx["n"]; big = float.fromhex(fx["big"])
    # No "threads" option: HiGHS's scheduler is global, and asking for a thread count other than the one it was
    # started with makes run() fail with the status "Not Set" once another test has solved first.
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    C = len(cols); m = C + n; nr = n + len(cuts)
    lp = highspy.HighsLp(); lp.num_col_, lp.num_row_ = m, nr
    lp.col_cost_ = np.concatenate([np.asarray(costs, float), np.full(n, big)])
    lp.col_lower_ = np.zeros(m); lp.col_upper_ = np.full(m, np.inf)
    rl = np.ones(nr); ru = np.ones(nr); rl[n:] = -np.inf
    lp.row_lower_ = rl; lp.row_upper_ = ru
    bypair = {}
    for t, S in enumerate(cuts):
        a, b, c = sorted(S)
        for p in ((a, b), (a, c), (b, c)):
            bypair.setdefault(p, []).append(t)
    start = np.zeros(m + 1, np.int32); idx = []
    for j, col in enumerate(cols):
        rows = list(col); hit = set()
        for a in range(len(col)):
            for b in range(a + 1, len(col)):
                hit.update(bypair.get((col[a], col[b]), ()))
        rows.extend(n + t for t in sorted(hit))
        idx.extend(rows); start[j + 1] = start[j] + len(rows)
    for i in range(n):
        idx.append(i); start[C + i + 1] = start[C + i] + 1
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = np.array(idx, np.int32); lp.a_matrix_.value_ = np.ones(len(idx))
    h.passModel(lp)
    return h


def test_a_model_presolve_cannot_solve_is_solved_without_it():
    """Unit: on the study's fixture HiGHS's presolve returns 'Solve error'; the run retries once with presolve off
    and solves it, and says it retried."""
    h = _fixture_master()
    status, retried = mip._run_highs(h)
    assert status == "Optimal" and retried is True
    assert h.getInfo().objective_function_value == pytest.approx(17969091942.9903, rel=1e-6)


def test_an_optimal_first_run_is_not_retried():
    import highspy
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    x = h.addVariable(lb=0.0, ub=1.0); h.addConstr(x >= 0.5); h.changeObjectiveSense(highspy.ObjSense.kMinimize)
    h.changeColCost(0, 1.0)
    status, retried = mip._run_highs(h)
    assert status == "Optimal" and retried is False


def test_the_highspy_partition_runs_through_the_retry(monkeypatch):
    """Unit: the highspy backend solves through _run_highs and reports its retry."""
    calls = []
    real = mip._run_highs

    def spy(h):
        status, _ = real(h)
        calls.append(status)
        return status, True

    monkeypatch.setattr(mip, "_run_highs", spy)
    cands = _candidates(DEFAULT_GAP_Z[:8])
    chosen, d = mip.solve_partition(cands, np.arange(8), return_diagnostics=True, backend="highspy")
    assert calls == ["Optimal"] and d["presolve_retry"] is True


def test_the_cvxpy_partition_retries_with_presolve_off(monkeypatch):
    """Unit: on the cvxpy path a first solve that is not optimal is repeated once with presolve off; the solver's
    options carry the gaps both times."""
    seen = []
    real = cp.Problem.solve

    def solve(self, *a, **kw):
        seen.append(dict(kw))
        out = real(self, *a, **kw)
        if len(seen) == 1:
            self._status = "solver_error"
        return out

    monkeypatch.setattr(cp.Problem, "solve", solve)
    cands = _candidates(DEFAULT_GAP_Z[:8])
    chosen, d = mip.solve_partition(cands, np.arange(8), return_diagnostics=True, backend="cvxpy")
    assert len(seen) == 2 and d["presolve_retry"] is True and d["status"] == "optimal"
    assert seen[0]["mip_rel_gap"] == 0.0 and seen[1]["mip_rel_gap"] == 0.0
    assert seen[1]["presolve"] == "off" and seen[0].get("presolve", "on") != "off"


def test_an_infeasible_cover_is_reported_after_the_retry(monkeypatch):
    """Failure: an arm no exact cover exists for raises MlsynthEstimationError naming the obstruction, after the
    retry with presolve off."""
    calls = []
    real = mip._run_highs

    def spy(h):
        out = real(h)
        calls.append(out)
        return out

    monkeypatch.setattr(mip, "_run_highs", spy)
    cands = [dict(members=[0, 1], score=1.0, side_a=[0], side_b=[1]),
             dict(members=[1, 2], score=1.0, side_a=[1], side_b=[2])]
    with pytest.raises(MlsynthEstimationError, match="structurally uncoverable|no exact cover"):
        mip.solve_partition(cands, np.arange(3), backend="highspy")
    assert len(calls) == 1 and calls[0][1] is True and calls[0][0] != "Optimal"


# --- the options per solver ----------------------------------------------------------------------------------------

def test_the_gap_options_per_cvxpy_solver():
    """Unit: HiGHS and SCIP take both gaps (and presolve off on the retry); GLPK_MI and CBC cannot be given them
    through cvxpy, and the report says the gap was not enforced."""
    opts, ok = mip._cvxpy_options("HIGHS", 1e-3, 2.0, presolve=False)
    assert ok and opts == {"mip_rel_gap": 1e-3, "mip_abs_gap": 2.0, "presolve": "off"}
    opts, ok = mip._cvxpy_options("SCIP", 1e-3, 2.0, presolve=True)
    assert ok and opts == {"scip_params": {"limits/gap": 1e-3, "limits/absgap": 2.0}}
    opts, ok = mip._cvxpy_options("SCIP", 0.0, 0.0, presolve=False)
    assert ok and opts["scip_params"]["presolving/maxrounds"] == 0
    for name in ("GLPK_MI", "CBC"):
        opts, ok = mip._cvxpy_options(name, 0.0, 0.0, presolve=True)
        assert opts == {} and ok is False


@pytest.mark.parametrize("bad", [dict(mip_rel_gap=-1e-3), dict(mip_rel_gap=1.0), dict(mip_rel_gap=float("nan")),
                                 dict(mip_abs_gap=-1.0), dict(mip_abs_gap=float("inf"))])
def test_a_bad_gap_is_refused_by_the_solver(bad):
    cands = _candidates(DEFAULT_GAP_Z[:6])
    with pytest.raises(MlsynthConfigError, match="mip_"):
        mip.solve_partition(cands, np.arange(6), **bad)


# --- the result ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def panel():
    return make_seasonal_sales_panel(units_per_arm=6, arms=("A", "B"), T=60, seed=0)


def _fit(panel, **kw):
    cfg = dict(df=panel, outcome="sales", arm="arm", unitid="unit", time="time", display_graphs=False,
               compute_power=False, **kw)
    return PANGEO(cfg).fit()


def test_the_solve_is_reported_on_the_result(panel):
    """Smoke: a MIP-path fit carries one MipSolveReport per arm, optimal with the gaps asked for and the proven gap,
    and the metadata carries the same diagnostics."""
    res = _fit(panel, max_supergeo_size=2, fast=False)
    assert set(res.mip_reports) == {"A", "B"}
    for arm, r in res.mip_reports.items():
        assert isinstance(r, MipSolveReport)
        assert r.status == "optimal" and r.requested_rel_gap == 0.0 and r.requested_abs_gap == 0.0
        assert r.gap_enforced and r.presolve_retry is False and r.backend in ("highspy", "cvxpy", "search")
        assert r.proven_gap is not None and r.proven_gap <= 1e-9
        d = res.metadata["solver_diagnostics"][arm]
        assert d["status"] == r.status and d["mip_gap"] == r.proven_gap


def test_a_stated_gap_reaches_the_solver_from_the_config(panel):
    res = _fit(panel, max_supergeo_size=2, fast=False, mip_rel_gap=0.05, mip_abs_gap=0.5)
    for r in res.mip_reports.values():
        assert r.requested_rel_gap == 0.05 and r.requested_abs_gap == 0.5


def test_the_pairs_path_reports_nothing_and_the_default_path_reports_every_arm(panel):
    """Edge: the pairs path solves no MIP and reports none; the default (exact) path reports every arm."""
    assert _fit(panel, max_supergeo_size=1).mip_reports == {}
    res = _fit(panel, max_supergeo_size=2)
    assert set(res.mip_reports) == set(res.arm_designs)


def test_the_automatic_q_keeps_its_design_s_reports(panel):
    """Unit: with Q chosen automatically the chosen design keeps its reports (none when the chosen Q is 1, the pairs
    path), and a fixed Q with the diagnostic sweep beside it reports the gaps asked for. Whether the sweep's own
    designs were solved at those gaps is asserted on the calls below: on this panel the automatic sweep chooses
    Q = 1, so its reports are empty and cannot show it."""
    res = _fit(panel, max_supergeo_size=None, fast=False, mip_rel_gap=0.05)
    q = res.max_supergeo_size
    if q == 1:
        assert res.mip_reports == {}
    else:  # pragma: no cover - this panel's automatic sweep chooses Q = 1
        assert set(res.mip_reports) == {"A", "B"}
        assert all(r.requested_rel_gap == 0.05 for r in res.mip_reports.values())
    swept = _fit(panel, max_supergeo_size=2, fast=False, mip_rel_gap=0.05, compute_q_sweep=True)
    assert all(r.requested_rel_gap == 0.05 for r in swept.mip_reports.values())


def _sweep_calls(panel, mp, stop, **kw):
    """The keyword arguments of the designs the Q sweep runs (the pipeline's inner run_pangeo calls), recorded by a
    spy. With ``stop`` the spy raises at the sweep's first design, which ends the fit there (the sweep's designs all
    take the same keyword arguments, so the first one shows them); otherwise each call runs as it was made."""
    from mlsynth.utils.pangeo_helpers import pipeline
    seen, real = [], pipeline.run_pangeo

    def spy(*args, **kwargs):
        seen.append(kwargs)
        if stop:
            raise _SweepReached
        return real(*args, **kwargs)

    mp.setattr(pipeline, "run_pangeo", spy)
    if not stop:
        return _fit(panel, **kw), seen
    with pytest.raises(MlsynthEstimationError) as err:
        _fit(panel, **kw)
    assert isinstance(err.value.__cause__, _SweepReached), err.value
    return None, seen


class _SweepReached(Exception):
    """Raised by the spy at the sweep's first design."""


def _gaps_of(call):
    return call.get("mip_rel_gap", "absent"), call.get("mip_abs_gap", "absent")


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("gaps", [dict(mip_rel_gap=0.05), dict(mip_abs_gap=0.5),
                                  dict(mip_rel_gap=0.05, mip_abs_gap=0.5)])
def test_the_sweep_solves_every_design_at_the_gaps_asked_for(panel, monkeypatch, gaps, fixed):
    """Unit: the gaps asked for reach every design the Q sweep runs, under automatic Q and under the diagnostic
    sweep beside a fixed Q, and the sweep's rows are the Qs it designed."""
    kw = dict(max_supergeo_size=2, compute_q_sweep=True) if fixed else dict(max_supergeo_size=None)
    res, seen = _sweep_calls(panel, monkeypatch, False, fast=False, **kw, **gaps)
    qs = sorted(c["max_supergeo_size"] for c in seen)
    assert qs[:2] == [1, 2] and len(set(qs)) == len(qs), qs
    want = (gaps.get("mip_rel_gap", 0.0), gaps.get("mip_abs_gap", 0.0))
    assert all(_gaps_of(c) == want for c in seen), [_gaps_of(c) for c in seen]
    assert [row["q"] for row in res.metadata["q_sweep"]] == qs


@settings(max_examples=12, deadline=None)
@given(rel=st.floats(0.0, 0.99, allow_nan=False), absolute=st.floats(0.0, 1e6, allow_nan=False),
       fixed=st.booleans())
def test_property_every_gap_asked_for_reaches_the_sweep(panel, rel, absolute, fixed):
    """Property: for every admissible pair of gaps, the sweep's designs are run at exactly those gaps (the spy stops
    the fit at the sweep's first design)."""
    kw = dict(max_supergeo_size=2, compute_q_sweep=True) if fixed else dict(max_supergeo_size=None)
    with pytest.MonkeyPatch.context() as mp:
        _, seen = _sweep_calls(panel, mp, True, fast=False, mip_rel_gap=rel, mip_abs_gap=absolute, **kw)
    assert len(seen) == 1 and seen[0]["max_supergeo_size"] == 1
    assert _gaps_of(seen[0]) == (rel, absolute)


@pytest.mark.parametrize("bad", [dict(mip_rel_gap=-0.1), dict(mip_rel_gap=1.0), dict(mip_rel_gap=float("nan")),
                                 dict(mip_abs_gap=-1.0), dict(mip_abs_gap=float("inf"))])
def test_a_bad_gap_is_refused_by_the_config(panel, bad):
    cfg = dict(df=panel, outcome="sales", arm="arm", unitid="unit", time="time", display_graphs=False, **bad)
    with pytest.raises(MlsynthConfigError):
        PANGEO(cfg)


def test_an_infeasible_cover_on_cvxpy_names_the_retry():
    """Failure: on the cvxpy path an arm with no exact cover is solved twice (the second time with presolve off) and
    then raises MlsynthEstimationError naming the retry and the obstruction."""
    cands = [dict(members=[0, 1], score=1.0, side_a=[0], side_b=[1]),
             dict(members=[1, 2], score=1.0, side_a=[1], side_b=[2])]
    with pytest.raises(MlsynthEstimationError, match="after a retry with presolve off.*(uncoverable|no exact cover)"):
        mip.solve_partition(cands, np.arange(3), backend="cvxpy")


# --- the cost scale ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["mlsynth", "highspy", "cvxpy"])
@pytest.mark.parametrize("scale", [1e-14, 1e-12, 1e-6, 1e3, 1e6])
def test_the_optimum_is_found_at_any_cost_scale(backend, scale):
    """Unit: HiGHS's tolerances are absolute, so multiplying the default-gap instance's costs by 1e-12 made it return
    a design 368 dearer in the original units (1e-14: 5,028,716 dearer), with both gaps at 0. The costs are scaled by
    a power of two before the solve, so the design is the optimum at every scale, and the objective is reported in
    the caller's units."""
    cands = [dict(c, score=c["score"] * scale) for c in _candidates(DEFAULT_GAP_Z)]
    chosen, d = mip.solve_partition(cands, np.arange(20), return_diagnostics=True, backend=backend)
    assert _objective(chosen) == pytest.approx(DEFAULT_GAP_OPT * scale, rel=1e-12)
    assert d["objective_value"] == pytest.approx(_objective(chosen), rel=1e-12)
    assert d["dual_bound"] is None or d["dual_bound"] <= d["objective_value"] * (1 + 1e-9)


@settings(max_examples=200, deadline=None)
@given(c=st.lists(st.floats(0.0, 1e300, allow_nan=False, allow_subnormal=False), min_size=1, max_size=20))
@example(c=[1e-300])                               # below 2^-993, where the exponent is capped
@example(c=[2.0 ** -994])                          # the last cost the band reaches
def test_the_cost_scale_is_a_power_of_two_into_the_band(c):
    """Property: the factor is a power of two (exact in floating point); the largest cost times it lies in
    [2^29, 2^30) wherever a finite power of two puts it there, and the factor is 2^1023 below that, the largest
    cost then landing under 2^29; all-zero costs are left alone."""
    import math
    c = np.array(c)
    f = mip._cost_scale(c)
    m, e = math.frexp(f)
    assert m == 0.5
    if c.max() == 0.0:
        assert f == 1.0
    elif 30 - math.frexp(c.max())[1] <= 1023:
        assert 2.0 ** 29 <= c.max() * f < 2.0 ** 30
    else:
        assert f == 2.0 ** 1023 and c.max() * f < 2.0 ** 29


def test_the_absolute_gap_is_scaled_with_the_costs(monkeypatch):
    """Unit: the absolute gap is in the caller's units, so HiGHS is given it times the cost scale."""
    import highspy
    seen = {}
    real = highspy.Highs.setOptionValue

    def spy(self, name, value):
        seen[name] = value
        return real(self, name, value)

    monkeypatch.setattr(highspy.Highs, "setOptionValue", spy)
    cands = [dict(c, score=c["score"] * 1e-6) for c in _candidates(DEFAULT_GAP_Z[:8])]
    f = mip._cost_scale(np.array([c["score"] for c in cands]))
    mip.solve_partition(cands, np.arange(8), backend="highspy", mip_abs_gap=3.0)
    assert seen["mip_abs_gap"] == 3.0 * f and seen["mip_rel_gap"] == 0.0
