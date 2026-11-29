"""The regularized dual's gradient, and the validity of what it certifies."""
import itertools

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.marex_bnb import biqcrunch as bq
from mlsynth.utils.marex_helpers.certify import ExactData


def _panel(seed, T=12, n=7):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(T, 2)) @ rng.normal(size=(2, n)) + 0.5 * rng.normal(size=(T, n))
    return B, B.mean(axis=1)


def _setup(B, A):
    data = ExactData(B, A)
    Gs = data.Gf / float(np.max(np.diag(data.Gf)))
    lay = bq.Layout(data.n)
    return Gs, lay


@given(seed=st.integers(0, 10_000), rho=st.sampled_from([1e-1, 1e-2]))
@settings(max_examples=20, deadline=None)
def test_gradient_matches_finite_differences(seed, rho):
    B, A = _panel(seed % 50, n=5)
    Gs, lay = _setup(B, A)
    rng = np.random.default_rng(seed)
    th = rng.normal(scale=0.3, size=2 * lay.per_side)
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in lay.bounds() * 2])
    hi = np.array([b[1] if b[1] is not None else np.inf for b in lay.bounds() * 2])
    th = np.clip(th, np.maximum(lo, -0.9), np.minimum(hi, 0.9)) + (lo >= 0) * 0.3   # interior of the bounds
    v, g = bq.value_grad(th, Gs, lay, 2, rho)
    d = rng.normal(size=th.size)
    h = 1e-6
    fd = (bq.value_grad(th + h * d, Gs, lay, 2, rho)[0] - bq.value_grad(th - h * d, Gs, lay, 2, rho)[0]) / (2 * h)
    assert fd == pytest.approx(g @ d, rel=1e-4, abs=1e-6)


def _optimum(B, A, m):
    from mlsynth.utils.marex_helpers.exact import search_cluster
    from mlsynth.utils.syndes_helpers.exact import SubsetFilter
    return search_cluster(B, A, [m], filt=SubsetFilter())[0].value


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_certified_bound_is_below_the_optimum_and_positive(seed):
    B, A = _panel(seed)
    rows = bq.solve(B, A, 2, rho0=1e-2, rho_min=1e-5, maxiter=500, log=lambda s: None)
    opt = _optimum(B, A, 2)
    certified = [r[5] for r in rows if r[5] is not None]
    assert certified, "no stage certified"
    assert max(certified) <= opt * (1 + 1e-12)
    assert max(certified) > 0     # the bound cuts off the averaged point


def test_dual_reaches_clarabel_on_a_small_panel():
    B, A = _panel(3, T=15, n=8)
    ref, _ = bq.clarabel(B, A, 2)
    rows = bq.solve(B, A, 2, rho0=1e-2, rho_min=1e-7, maxiter=3000, log=lambda s: None)
    best = max(r[5] for r in rows if r[5] is not None)
    assert best >= 0.95 * ref
