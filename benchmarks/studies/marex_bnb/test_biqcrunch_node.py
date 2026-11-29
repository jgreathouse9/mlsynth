"""The node dual: gradient, validity at random nodes, and the warm start."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.marex_bnb import biqcrunch_node as bn
from mlsynth.utils.marex_helpers.certify import ExactData


def _panel(seed, T=12, n=7):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(T, 2)) @ rng.normal(size=(2, n)) + 0.5 * rng.normal(size=(T, n))
    return B, B.mean(axis=1)


def _node(seed, n, m):
    rng = np.random.default_rng(seed)
    perm = [int(x) for x in rng.permutation(n)]
    ni = int(rng.integers(0, m))
    no = int(rng.integers(0, n - m))
    return sorted(perm[:ni]), sorted(perm[ni:ni + no]), sorted(perm[ni + no:])


@given(seed=st.integers(0, 10_000))
@settings(max_examples=25, deadline=None)
def test_gradient_matches_finite_differences_at_any_node(seed):
    B, A = _panel(seed % 40, n=6)
    data = ExactData(B, A)
    Gs = data.Gf / float(np.max(np.diag(data.Gf)))
    I, O, F = _node(seed, 6, 3)
    sides = bn.sides_of(I, O, F)
    rng = np.random.default_rng(seed)
    th = np.concatenate([s.start() for s in sides]) + 0.2 * rng.normal(size=sum(s.size for s in sides))
    bnds = sides[0].bounds() + sides[1].bounds()
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in bnds])
    th = np.where(lo >= 0, np.abs(th) + 0.3, th)
    d = rng.normal(size=th.size)
    h = 1e-6
    r = 3 - len(I)
    v, g, _ = bn.value_grad(th, Gs, sides, len(F), r, 1e-2)
    fd = (bn.value_grad(th + h * d, Gs, sides, len(F), r, 1e-2)[0]
          - bn.value_grad(th - h * d, Gs, sides, len(F), r, 1e-2)[0]) / (2 * h)
    assert fd == pytest.approx(g @ d, rel=1e-4, abs=1e-6)


def _subtree_min(B, A, m, I, O, F):
    from itertools import combinations
    from mlsynth.utils.marex_helpers.exact import side_fit
    best = np.inf
    for extra in combinations(F, m - len(I)):
        S = sorted(I + list(extra))
        rest = [j for j in range(B.shape[1]) if j not in S]
        best = min(best, side_fit(B, A, S)[0] + side_fit(B, A, rest)[0])
    return best


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_node_bound_is_below_the_subtree_minimum_and_warm_start_is_valid(seed):
    B, A = _panel(seed)
    data = ExactData(B, A)
    scale = bn.Fraction(2) ** 0
    Gs = data.Gf
    m = 3
    lo_root, th, z, _, _ = bn.solve_node(data, Gs, scale, m, [], [], list(range(7)),
                                         schedule=((1e-2, 300), (1e-4, 300)))
    j = int(np.argmax(z))
    for I, O in (([j], []), ([], [j])):
        F = [k for k in range(7) if k != j]
        th0 = bn.inherit(th, bn.sides_of([], [], list(range(7))), bn.sides_of(I, O, F))
        lo0 = bn.exact_bound(th0, data, scale, bn.sides_of(I, O, F), len(F), m - len(I))
        lo, _, _, _, _ = bn.solve_node(data, Gs, scale, m, I, O, F, theta0=th0, schedule=((1e-4, 300),))
        truth = _subtree_min(B, A, m, I, O, F)
        assert float(lo0) <= truth * (1 + 1e-12)
        assert float(lo) <= truth * (1 + 1e-12)
