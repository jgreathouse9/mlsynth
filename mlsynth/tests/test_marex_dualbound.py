"""The persp+N bound by its regularized dual (``marex_helpers.dualbound``) and
the branch and bound's use of it above ``branch.DUAL_ABOVE`` markets."""
import itertools
import logging
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.marex_helpers import branch as branch_mod
from mlsynth.utils.marex_helpers import dualbound as db
from mlsynth.utils.marex_helpers.certify import ExactData
from mlsynth.utils.marex_helpers.exact import side_fit
from mlsynth.utils.syndes_helpers.exact import SubsetFilter


def _panel(seed, T=12, n=7, rank=2):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(T, rank)) @ rng.normal(size=(rank, n)) + 0.5 * rng.normal(size=(T, n))
    return B, B.mean(axis=1)


def _node(seed, n, m):
    rng = np.random.default_rng(seed)
    perm = [int(x) for x in rng.permutation(n)]
    ni = int(rng.integers(0, m))
    no = int(rng.integers(0, n - m))
    return sorted(perm[:ni]), sorted(perm[ni:ni + no]), sorted(perm[ni + no:])


def _lin(seed, n, on):
    if not on:
        return None, None
    rng = np.random.default_rng(seed + 7)
    return rng.uniform(0, 0.5, n), rng.uniform(0, 0.5, n)


def _subtree_min(B, A, m, I, O, F, lin_t=None, lin_c=None):
    best = np.inf
    for extra in itertools.combinations(F, m - len(I)):
        S = sorted(list(I) + list(extra))
        C = [j for j in range(B.shape[1]) if j not in S]
        g = side_fit(B, A, S, None if lin_t is None else lin_t[S])[0]
        h = side_fit(B, A, C, None if lin_c is None else lin_c[C])[0]
        best = min(best, g + h)
    return best


def _bound(B, A, m, I, O, F, lin_t=None, lin_c=None, start=None, verbose=False):
    data = ExactData(B, A)
    scale = db.scale_near(float(np.trace(data.Gf)) / data.n)
    return branch_mod.dual_node_bound(data, m, I, O, F, lin_t, lin_c, scale=scale,
                                      start=start, verbose=verbose)


# ------------------------------------------------------------------ smoke
def test_the_root_bound_is_certified_finite_and_positive():
    B, A = _panel(0)
    nb, start = _bound(B, A, 3, [], [], list(range(7)))
    assert nb.lower is not None and isinstance(nb.lower, Fraction)
    assert 0 < float(nb.lower) <= _subtree_min(B, A, 3, [], [], list(range(7))) * (1 + 1e-12)
    assert set(nb.z) == set(range(7))
    assert start is not None


# ---------------------------------------------------- unit: the dual function
@given(seed=st.integers(0, 10_000), rho=st.sampled_from([1e-1, 1e-2, 1e-4]), linear=st.booleans())
@settings(max_examples=40, deadline=None)
def test_the_gradient_is_the_derivative_of_the_dual(seed, rho, linear):
    B, A = _panel(seed % 50, n=6)
    data = ExactData(B, A)
    Gs = data.Gf / float(np.max(np.diag(data.Gf)))
    I, O, F = _node(seed, 6, 3)
    lt, lc = _lin(seed, 6, linear)
    sides = db.sides_of(I, O, F)
    rng = np.random.default_rng(seed)
    th = db.start_of(sides) + 0.2 * rng.normal(size=db.size_of(sides))
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in db.bounds_of(sides)])
    th = np.where(lo >= 0, np.abs(th) + 0.3, th)
    lins = (None if lt is None else lt, None if lc is None else lc)
    r = 3 - len(I)
    d = rng.normal(size=th.size)
    h = 1e-6
    v, g, _ = db.value_grad(th, Gs, sides, lins, len(F), r, rho)
    fd = (db.value_grad(th + h * d, Gs, sides, lins, len(F), r, rho)[0]
          - db.value_grad(th - h * d, Gs, sides, lins, len(F), r, rho)[0]) / (2 * h)
    assert fd == pytest.approx(g @ d, rel=1e-4, abs=1e-6)


@given(n=st.integers(1, 12), r=st.integers(0, 12), exp=st.integers(-3, 14), seed=st.integers(0, 10_000))
@settings(max_examples=150, deadline=None)
def test_the_indicator_step_is_the_projection_onto_the_capped_simplex(n, r, exp, seed):
    r = min(r, n)
    v = np.random.default_rng(seed).normal(size=n) * 10.0 ** exp
    z = db.capped_projection(v, r)
    assert np.all(z >= 0) and np.all(z <= 1)
    assert abs(z.sum() - r) <= 1e-9 * max(1.0, r)
    # optimality: z = clip(v - tau, 0, 1) for one tau, so v - z is constant where 0 < z < 1
    inner = (z > 1e-12) & (z < 1 - 1e-12)
    if inner.sum() >= 2:
        d = (v - z)[inner]
        assert np.ptp(d) <= 1e-9 * max(1.0, np.abs(v).max())
    # and nothing outside violates it: z_i = 0 only below the shift, 1 only above
    if inner.any():
        tau = float(np.mean((v - z)[inner]))
        assert np.all(v[z <= 1e-12] <= tau + 1e-9 * max(1.0, np.abs(v).max()))
        assert np.all(v[z >= 1 - 1e-12] >= tau + 1 - 1e-9 * max(1.0, np.abs(v).max()))


def test_inherit_moves_each_market_s_multipliers_to_its_new_position():
    parent = db.sides_of([], [], [0, 1, 2, 3])
    th = np.arange(db.size_of(parent), dtype=float)
    child = db.sides_of([2], [], [0, 1, 3])       # market 2 forced in
    out = db.inherit(th, parent, child)
    p_t, c_t = parent[0], child[0]
    _, _, beta_p, h_p, mu_p, b_p, c_p = p_t.split(th[:p_t.size])
    _, _, beta_c, h_c, mu_c, b_c, c_c = c_t.split(out[:c_t.size])
    assert list(beta_c) == list(beta_p)            # the treated side keeps every market
    assert list(mu_c) == [mu_p[0], mu_p[1], mu_p[3]]   # market 2 is no longer free
    _, _, beta_pc, *_ = parent[1].split(th[p_t.size:])
    _, _, beta_cc, *_ = child[1].split(out[c_t.size:])
    assert list(beta_cc) == [beta_pc[0], beta_pc[1], beta_pc[3]]   # it left the control side
    Hp = np.zeros((4, 4)); Hp[np.triu_indices(4)] = h_p
    Hc = np.zeros((4, 4)); Hc[np.triu_indices(4)] = h_c
    assert Hc[1, 3] == Hp[1, 3] and Hc[0, 2] == Hp[0, 2]
    _, _, _, h_pc, *_ = parent[1].split(th[p_t.size:])
    _, _, _, h_cc, *_ = child[1].split(out[c_t.size:])
    Hpc = np.zeros((4, 4)); Hpc[np.triu_indices(4)] = h_pc
    Hcc = np.zeros((3, 3)); Hcc[np.triu_indices(3)] = h_cc
    assert Hcc[1, 2] == Hpc[1, 3] and Hcc[0, 2] == Hpc[0, 3]   # markets 1 and 3, 0 and 3


# --------------------------------------- unit: validity over the whole domain
@given(seed=st.integers(0, 10_000), n=st.integers(4, 8), m=st.integers(1, 3), linear=st.booleans(),
       warm=st.booleans())
@settings(max_examples=40, deadline=None)
def test_the_bound_never_exceeds_the_subtree_minimum(seed, n, m, linear, warm):
    m = min(m, n - 1)
    B, A = _panel(seed % 60, n=n)
    I, O, F = _node(seed, n, m)
    lt, lc = _lin(seed, n, linear)
    start = None
    if warm:
        _, start = _bound(B, A, m, [], [], list(range(n)), lt, lc)
    nb, _ = _bound(B, A, m, I, O, F, lt, lc, start=start)
    truth = _subtree_min(B, A, m, I, O, F, lt, lc)
    assert nb.lower is not None
    assert float(nb.lower) <= truth * (1 + 1e-12) + 1e-12


@pytest.mark.parametrize("linear", [False, True])
def test_the_bound_is_as_tight_as_clarabel_s_on_a_small_panel(linear):
    B, A = _panel(3, T=15, n=8)
    lt, lc = _lin(3, 8, linear)
    if linear:
        lt, lc = 20 * lt, 20 * lc          # penalties that move the optimum
    data = ExactData(B, A)
    ref = branch_mod.node_bound(data, 2, [], [], list(range(8)), lt, lc)
    nb, _ = _bound(B, A, 2, [], [], list(range(8)), lt, lc)
    assert float(nb.lower) >= 0.95 * float(ref.lower)


def test_a_warm_start_begins_at_the_parent_s_multipliers_on_the_warm_schedule(monkeypatch):
    B, A = _panel(15)
    _, start = _bound(B, A, 2, [], [], list(range(7)))
    seen = []
    real = db.maximize

    def spy(th0, fun, bounds, maxiter):
        seen.append((th0.copy(), maxiter))
        return real(th0, fun, bounds, maxiter)

    monkeypatch.setattr(db, "maximize", spy)
    child = db.sides_of([3], [], [0, 1, 2, 4, 5, 6])
    _bound(B, A, 2, [3], [], [0, 1, 2, 4, 5, 6], start=start)
    assert [it for _, it in seen] == [it for _, it in db.SCHEDULE_WARM]
    assert np.array_equal(seen[0][0], db.inherit(start[0], start[1], child))


# ---------------------------------------------------------------- edge cases
def test_a_node_holding_one_set_is_bounded_at_or_below_its_objective():
    B, A = _panel(1)
    nb, _ = _bound(B, A, 3, [0, 1], [2, 3, 4, 6], [5])     # one free market, one to choose
    truth = _subtree_min(B, A, 3, [0, 1], [2, 3, 4, 6], [5])
    assert float(nb.lower) <= truth * (1 + 1e-12)


def test_a_node_with_no_free_market_is_bounded():
    B, A = _panel(2)
    nb, _ = _bound(B, A, 2, [0, 1], [2, 3, 4, 5, 6], [])
    truth = _subtree_min(B, A, 2, [0, 1], [2, 3, 4, 5, 6], [])
    assert nb.lower is not None and float(nb.lower) <= truth * (1 + 1e-12)


def test_a_node_that_leaves_no_control_market_is_unbounded():
    B, A = _panel(2, n=4)
    nb, start = _bound(B, A, 4, [0, 1, 2, 3], [], [])
    assert nb.lower is None and start is None


def test_a_panel_every_design_fits_exactly_gets_a_unit_and_the_optimum_zero(monkeypatch_dual_everywhere):
    """Every market is the target, so the greedy design's objective is zero and the
    dual's unit falls back past it; the search still returns the optimum, zero."""
    A = np.linspace(1.0, 2.0, 10)
    B = np.tile(A[:, None], (1, 6))
    res = _search(B, A, [2], **ALWAYS_BOUND)
    assert res.closed and res.designs[0].value == pytest.approx(0.0, abs=1e-12)


def test_collinear_markets_get_a_valid_bound():
    B, A = _panel(4, n=6)
    B = np.column_stack([B, B[:, 1], 2 * B[:, 2]])
    A = B.mean(axis=1)
    nb, _ = _bound(B, A, 2, [], [], list(range(8)))
    assert float(nb.lower) <= _subtree_min(B, A, 2, [], [], list(range(8))) * (1 + 1e-12)


def test_scale_near_is_a_power_of_two_near_its_level():
    for level in (1e-9, 0.3, 1.0, 554320.0, 3e18):
        s = db.scale_near(level)
        assert isinstance(s, Fraction)
        assert (s.denominator == 1 and s.numerator & (s.numerator - 1) == 0) or \
            (s.numerator == 1 and s.denominator & (s.denominator - 1) == 0)
        assert 0.5 <= float(s) / level <= 2.0


def test_scale_near_refuses_a_level_that_is_not_positive_and_finite():
    for level in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(MlsynthConfigError, match="positive"):
            db.scale_near(level)


# ------------------------------------------------------------------ failures
def test_a_dual_whose_eigenvalues_fail_leaves_the_node_unbounded(monkeypatch):
    B, A = _panel(5)
    real = branch_mod.lambda_min_lower
    monkeypatch.setattr(branch_mod, "lambda_min_lower", lambda D, *a, **k: None)
    nb, _ = _bound(B, A, 2, [], [], list(range(7)))
    assert nb.lower is None
    monkeypatch.setattr(branch_mod, "lambda_min_lower", real)


def test_non_finite_multipliers_leave_the_node_unbounded(monkeypatch):
    B, A = _panel(6)
    monkeypatch.setattr(db, "maximize", lambda *a, **k: np.full(a[0].size, np.nan))
    nb, _ = _bound(B, A, 2, [], [], list(range(7)))
    assert nb.lower is None


# ---------------------------------------------------- the branch and bound
def _search(B, A, sizes, **kw):
    return branch_mod.branch_and_bound(B, A, sizes, filt=SubsetFilter(), **kw)


def _brute(B, A, sizes, lt=None, lc=None):
    n = B.shape[1]
    return min(_subtree_min(B, A, m, [], [], list(range(n)), lt, lc) for m in sizes)


ALWAYS_BOUND = dict(price_seconds=1.0)   # every node with more than one set is bounded


@given(seed=st.integers(0, 10_000), n=st.integers(5, 8), m=st.integers(1, 3), linear=st.booleans())
@settings(max_examples=20, deadline=None)
def test_with_the_dual_at_every_node_the_search_is_exact(seed, n, m, linear):
    m = min(m, n - 2)
    B, A = _panel(seed % 60, n=n)
    lt, lc = _lin(seed, n, linear)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(branch_mod, "DUAL_ABOVE", 0)
        res = branch_mod.branch_and_bound(B, A, [m], filt=SubsetFilter(), linear_treated=lt,
                                          linear_control=lc, **ALWAYS_BOUND)
    truth = _brute(B, A, [m], lt, lc)
    assert res.closed
    assert res.designs[0].value == pytest.approx(truth, rel=1e-9, abs=1e-12)
    assert float(res.certificate.lower) <= truth * (1 + 1e-12)


@pytest.fixture
def monkeypatch_dual_everywhere(monkeypatch):
    monkeypatch.setattr(branch_mod, "DUAL_ABOVE", 0)
    yield


def test_nodes_above_the_switch_use_the_dual_and_below_it_clarabel(monkeypatch):
    calls = []
    real_dual, real_lift = branch_mod.dual_node_bound, branch_mod.node_bound

    def spy_dual(*a, **k):
        calls.append(("dual", len(a[4]) + len(a[2]), len(a[4]) + len(a[3])))
        return real_dual(*a, **k)

    def spy_lift(*a, **k):
        calls.append(("clarabel", len(a[4]) + len(a[2]), len(a[4]) + len(a[3])))
        return real_lift(*a, **k)

    monkeypatch.setattr(branch_mod, "dual_node_bound", spy_dual)
    monkeypatch.setattr(branch_mod, "node_bound", spy_lift)
    # a node's larger side holds n - min(|I|, |O|) markets: 7 of 8 once one is in and one out
    monkeypatch.setattr(branch_mod, "DUAL_ABOVE", 7)
    B, A = _panel(8, n=8)
    _search(B, A, [3], **ALWAYS_BOUND)
    assert any(c[0] == "dual" for c in calls) and any(c[0] == "clarabel" for c in calls)
    for kind, kt, kc in calls:
        assert (kind == "dual") == (max(kt, kc) > 7)


def test_a_child_of_a_dual_node_starts_from_its_parent_s_multipliers(monkeypatch, monkeypatch_dual_everywhere):
    starts = []
    real = branch_mod.dual_node_bound

    def spy(*a, **k):
        starts.append(k.get("start") is not None)
        return real(*a, **k)

    monkeypatch.setattr(branch_mod, "dual_node_bound", spy)
    B, A = _panel(9, n=8)
    _search(B, A, [3], **ALWAYS_BOUND)
    assert starts[0] is False            # the root has no parent
    assert len(starts) > 1 and all(starts[1:])


def test_the_starts_kept_are_capped(monkeypatch, monkeypatch_dual_everywhere):
    monkeypatch.setattr(branch_mod, "STARTS_KEPT", 1)
    sizes = []
    real = branch_mod._Starts.put

    def spy(self, key, value):
        real(self, key, value)
        sizes.append(len(self))

    monkeypatch.setattr(branch_mod._Starts, "put", spy)
    B, A = _panel(10, n=8)
    res = _search(B, A, [3], **ALWAYS_BOUND)
    assert sizes and max(sizes) <= 2           # one parent: both its children
    assert res.closed and res.designs[0].value == pytest.approx(_brute(B, A, [3]), rel=1e-9)


def test_a_dual_node_is_charged_the_dual_s_cost(monkeypatch, monkeypatch_dual_everywhere):
    charged = []
    real = branch_mod.Ledger.charge

    def spy(self, seconds):
        charged.append(seconds)
        real(self, seconds)

    monkeypatch.setattr(branch_mod.Ledger, "charge", spy)
    B, A = _panel(11, n=8)
    _search(B, A, [3], **ALWAYS_BOUND)
    assert branch_mod.dual_seconds(8, warm=False) in charged
    assert any(c == branch_mod.dual_seconds(kk, warm=True) for c in charged for kk in range(1, 9))


def test_the_dual_s_unit_is_fixed_once_per_search(monkeypatch, monkeypatch_dual_everywhere):
    calls = []
    real = db.scale_near

    def spy(level):
        calls.append(level)
        return real(level)

    monkeypatch.setattr(db, "scale_near", spy)
    B, A = _panel(16, n=8)
    _search(B, A, [3], **ALWAYS_BOUND)
    assert len(calls) == 1


def test_a_large_node_is_priced_or_bounded_by_the_dual_s_cost(monkeypatch):
    seen = []
    real = branch_mod.cheaper_to_price

    def spy(size, price_seconds, bound_seconds, *a, **k):
        seen.append(bound_seconds)
        return real(size, price_seconds, bound_seconds, *a, **k)

    monkeypatch.setattr(branch_mod, "cheaper_to_price", spy)
    monkeypatch.setattr(branch_mod, "DUAL_ABOVE", 0)
    B, A = _panel(17, n=8)
    _search(B, A, [3], **ALWAYS_BOUND)
    assert seen[0] == branch_mod.dual_seconds(8, warm=False)      # the root: no parent
    assert all(b in {branch_mod.dual_seconds(k, w) for k in range(1, 9) for w in (False, True)}
               for b in seen)


def test_the_dual_s_cost_model_is_cheaper_warm_and_grows_with_the_markets():
    for k in (10, 40, 120, 300):
        assert 0 < branch_mod.dual_seconds(k, warm=True) < branch_mod.dual_seconds(k, warm=False)
        assert branch_mod.dual_seconds(k + 10, warm=False) > branch_mod.dual_seconds(k, warm=False)


def test_the_switch_sits_where_the_measured_costs_cross():
    """Clarabel's root bound took 11.9 s at 54 markets and 27.2 s at 60; the dual's,
    17.6 s and 19.7 s (benchmarks/studies/marex_bnb/results/biqcrunch_cities_n*.log)."""
    assert 54 <= branch_mod.DUAL_ABOVE < 60


# ------------------------------------------------------------------ verbose
def test_the_dual_is_silent_by_default(caplog, capsys):
    B, A = _panel(12)
    with caplog.at_level(logging.DEBUG, logger=db.__name__):
        _bound(B, A, 2, [], [], list(range(7)))
    assert not [r for r in caplog.records if r.name == db.__name__]
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_the_dual_logs_each_stage_with_verbose_on(caplog):
    B, A = _panel(12)
    with caplog.at_level(logging.INFO, logger=db.__name__):
        _bound(B, A, 2, [], [], list(range(7)), verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.name == db.__name__]
    assert len(lines) >= len(db.SCHEDULE_COLD)
    assert all("rho" in s and "bound" in s for s in lines)
    # a caller's handler exists (caplog's), so the dual adds none of its own
    assert not logging.getLogger(db.__name__).handlers


def test_verbose_attaches_a_handler_when_none_is_configured(capsys):
    logger = logging.getLogger(db.__name__)
    saved = (logger.handlers[:], logger.propagate, logging.getLogger().handlers[:])
    logger.handlers.clear()
    logging.getLogger().handlers.clear()
    try:
        B, A = _panel(13)
        _bound(B, A, 2, [], [], list(range(7)), verbose=True)
        assert "rho" in capsys.readouterr().err
    finally:
        logger.handlers[:] = saved[0]
        logger.propagate = saved[1]
        logging.getLogger().handlers[:] = saved[2]


def test_the_search_logs_each_bound_with_verbose_on(caplog, monkeypatch_dual_everywhere):
    B, A = _panel(14, n=7)
    with caplog.at_level(logging.INFO, logger=branch_mod.__name__):
        _search(B, A, [2], verbose=True, **ALWAYS_BOUND)
    lines = [r.getMessage() for r in caplog.records if r.name == branch_mod.__name__]
    assert any("bound" in s and "dual" in s for s in lines)


def test_the_search_is_silent_by_default(caplog, capsys, monkeypatch_dual_everywhere):
    B, A = _panel(14, n=7)
    with caplog.at_level(logging.DEBUG):
        _search(B, A, [2], **ALWAYS_BOUND)
    assert not [r for r in caplog.records if r.name in (branch_mod.__name__, db.__name__)]
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


# ---------------------------------------------------------------- end to end
from mlsynth import MAREX  # noqa: E402
from mlsynth.config_models import MAREXConfig  # noqa: E402
from mlsynth.utils.marex_helpers import exact as exact_mod  # noqa: E402
from mlsynth.tests.test_marex_branch import _cfg, _panel as _marex_panel  # noqa: E402


@pytest.mark.parametrize("over", [
    dict(),
    dict(design="penalized", lambda1=0.5, lambda2=0.5),
    dict(design="unit_penalized", xi=0.3),
])
def test_e2e_marex_with_the_dual_returns_the_enumeration_s_design(monkeypatch, over):
    df, T0 = _marex_panel(J=9)
    want = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, **over))).fit()
    monkeypatch.setattr(exact_mod, "CANDIDATE_LIMIT", 10)
    monkeypatch.setattr(branch_mod, "DUAL_ABOVE", 0)
    got = MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, **over))).fit()
    assert set(map(str, got.assignment["treated"])) == set(map(str, want.assignment["treated"]))
    assert got.globres.objective == pytest.approx(want.globres.objective, rel=1e-9)


def test_e2e_marex_exact_backend_logs_its_bounds_with_verbose_on(monkeypatch, caplog):
    df, T0 = _marex_panel(J=9)
    monkeypatch.setattr(exact_mod, "CANDIDATE_LIMIT", 10)
    monkeypatch.setattr(branch_mod, "DUAL_ABOVE", 0)
    monkeypatch.setattr(branch_mod, "cheaper_to_price", lambda *a, **k: False)   # bound, not price
    with caplog.at_level(logging.INFO):
        MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3, verbose=True))).fit()
    names = {r.name for r in caplog.records}
    assert branch_mod.__name__ in names and db.__name__ in names


def test_e2e_marex_exact_backend_is_silent_by_default(monkeypatch, caplog, capsys):
    df, T0 = _marex_panel(J=9)
    monkeypatch.setattr(exact_mod, "CANDIDATE_LIMIT", 10)
    monkeypatch.setattr(branch_mod, "DUAL_ABOVE", 0)
    with caplog.at_level(logging.DEBUG):
        MAREX(MAREXConfig(**_cfg(df, T0, "exact", m_eq=3))).fit()
    assert not [r for r in caplog.records if r.name in (branch_mod.__name__, db.__name__)]
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""
