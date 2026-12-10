"""PANGEO's column-generation LPs retry once with presolve off when HiGHS does not return an optimum.

The supergeo study's branch and bound built a 98-column, 28-market root master (fixture
root_master_solve_error.json) on which HiGHS with presolve on returns status 4, "Solve error", in every repeat and at
any thread count, and with presolve off solves it to 500943768.66096747. The MIP path already retried (mip._run_highs);
the root master and the clique LP raised or gave up. Both now go through columns._linprog, which retries.
"""
from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy.optimize import linprog

from mlsynth.exceptions import MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "pangeo" / "root_master_solve_error.json"
OPT = 500943768.66096747


def _fixture():
    fx = json.loads(FIXTURE.read_text())
    cols = fx["cols"]
    width = max(len(c) for c in cols)
    members = -np.ones((len(cols), width), dtype=np.int64)
    for i, c in enumerate(cols):
        members[i, : len(c)] = c
    cost = np.array([float.fromhex(x) for x in fx["costs"]])
    pool = SimpleNamespace(members=members, cost=cost, unit_indices=np.arange(fx["n"]))
    return pool, cost, fx["n"], fx["k"]


def _matrix(pool, n):
    rows = pool.members
    r, c = np.nonzero(rows >= 0)
    return sp.csr_matrix((np.ones(r.size), (rows[r, c], r)), shape=(n, rows.shape[0]))


def test_fixture_reproduces_the_presolve_failure():
    """The fixture is the failure: presolve on gives a non-optimal status, presolve off the optimum."""
    pool, cost, n, k = _fixture()
    A = _matrix(pool, n)
    kw = dict(A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cost.size)), b_ub=[-float(k)], bounds=(0, 1), method="highs")
    on = linprog(cost, **kw)
    off = linprog(cost, options={"presolve": False}, **kw)
    if on.status == 0:  # pragma: no cover - only if a later HiGHS fixes its presolve on this LP
        pytest.skip("this HiGHS solves the fixture with presolve on")
    assert off.status == 0 and off.fun == pytest.approx(OPT, rel=1e-9)


def test_master_solves_the_fixture():
    """Smoke: the root master solves the captured LP, and its solution is a feasible cover of value OPT."""
    pool, cost, n, k = _fixture()
    pi, sigma, value, x = columns._master(pool, np.arange(cost.size), cost, n, k)
    assert value == pytest.approx(OPT, rel=1e-9)
    assert np.allclose(_matrix(pool, n) @ x, 1.0, atol=1e-7)
    assert x.sum() >= k - 1e-7 and np.all(x >= -1e-9) and np.all(x <= 1 + 1e-9)
    assert pi.shape == (n,) and np.isfinite(pi).all() and np.isfinite(sigma)
    # Strong duality: the duals price the optimum.
    assert pi.sum() + sigma * k == pytest.approx(value, rel=1e-7)


class _Flaky:
    """linprog that fails with status 4 while presolve is on and records each call's options."""

    def __init__(self, fail_always=False):
        self.calls = []
        self.fail_always = fail_always

    def __call__(self, c, **kw):
        opts = dict(kw.get("options") or {})
        self.calls.append(opts)
        if self.fail_always or opts.get("presolve", True):
            return SimpleNamespace(status=4, message="Solve error", fun=None, x=None)
        return linprog(c, **kw)


def _small():
    # Two markets, groups {0}, {1}, {0, 1}: an LP with a unique optimum x = (0, 0, 1) of value 1.
    members = np.array([[0, -1], [1, -1], [0, 1]], dtype=np.int64)
    cost = np.array([2.0, 2.0, 1.0])
    return SimpleNamespace(members=members, cost=cost, unit_indices=np.arange(2)), cost


def test_linprog_retries_once_with_presolve_off(monkeypatch):
    flaky = _Flaky()
    monkeypatch.setattr(columns, "linprog", flaky)
    res = columns._linprog(np.array([1.0, 2.0]), A_eq=np.ones((1, 2)), b_eq=[1.0], bounds=(0, 1), method="highs")
    assert res.status == 0 and res.fun == pytest.approx(1.0)
    assert flaky.calls == [{}, {"presolve": False}]


def test_linprog_does_not_retry_an_optimum(monkeypatch):
    calls = []

    def spy(c, **kw):
        calls.append(kw.get("options"))
        return linprog(c, **kw)

    monkeypatch.setattr(columns, "linprog", spy)
    res = columns._linprog(np.array([1.0, 2.0]), A_eq=np.ones((1, 2)), b_eq=[1.0], bounds=(0, 1), method="highs")
    assert res.status == 0 and calls == [None]


def test_master_retries(monkeypatch):
    pool, cost = _small()
    flaky = _Flaky()
    monkeypatch.setattr(columns, "linprog", flaky)
    _, _, value, x = columns._master(pool, np.arange(3), cost, 2, 1)
    assert value == pytest.approx(1.0) and np.allclose(x, [0, 0, 1])
    assert flaky.calls[-1] == {"presolve": False}


def test_master_reports_a_failed_retry(monkeypatch):
    """Failure: when the retry fails too, the master raises with HiGHS's message, it does not return garbage."""
    pool, cost = _small()
    monkeypatch.setattr(columns, "linprog", _Flaky(fail_always=True))
    with pytest.raises(MlsynthEstimationError, match="root LP did not solve.*Solve error"):
        columns._master(pool, np.arange(3), cost, 2, 1)


def test_clique_lp_retries(monkeypatch):
    pool, cost = _small()
    flaky = _Flaky()
    monkeypatch.setattr(columns, "linprog", flaky)
    res, kept, scale = columns._lp(pool, np.arange(3), np.arange(2), 0, [])
    assert res is not None and res.fun / scale == pytest.approx(1.0)
    assert flaky.calls[-1] == {"presolve": False}


def test_clique_lp_none_when_the_retry_fails(monkeypatch):
    pool, cost = _small()
    monkeypatch.setattr(columns, "linprog", _Flaky(fail_always=True))
    res, _, _ = columns._lp(pool, np.arange(3), np.arange(2), 0, [])
    assert res is None


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(2, 6).flatmap(lambda n: st.tuples(
    st.just(n),
    st.lists(st.lists(st.integers(0, n - 1), min_size=1, max_size=n, unique=True), min_size=0, max_size=12),
    st.lists(st.floats(0.0, 1e6, allow_nan=False), min_size=n + 12, max_size=n + 12),
    st.booleans())))
def test_linprog_matches_plain_highs(args):
    """Property: on any cover LP (singletons always present, so it is feasible), _linprog returns the optimum plain
    HiGHS returns when that succeeds, and an optimum whenever either presolve setting finds one."""
    n, groups, costs, presolve_fails = args
    cols = [[i] for i in range(n)] + [sorted(g) for g in groups]
    c = np.array(costs[: len(cols)])
    r = [u for g in cols for u in g]
    j = [i for i, g in enumerate(cols) for _ in g]
    A = sp.csr_matrix((np.ones(len(r)), (r, j)), shape=(n, len(cols)))
    kw = dict(A_eq=A, b_eq=np.ones(n), bounds=(0, 1), method="highs")
    plain = linprog(c, **kw)
    if presolve_fails:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(columns, "linprog", _Flaky())
            got = columns._linprog(c, **kw)
    else:
        got = columns._linprog(c, **kw)
    assert plain.status == 0 and got.status == 0
    assert got.fun == pytest.approx(plain.fun, rel=1e-9, abs=1e-6)
