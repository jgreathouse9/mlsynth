import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import resolve_survivor as rs


def _g(m, c):
    return {"members": list(m), "score": float(c)}


def _solver(costs):
    """Exact solver over a fixed menu of groups: the cheapest exact cover of the units by menu groups."""
    from itertools import combinations

    def solve(units):
        units = sorted(units)
        menu = [(m, c) for m, c in costs.items() if set(m) <= set(units)]
        best = None
        for r in range(1, len(menu) + 1):
            for pick in combinations(menu, r):
                cov = sorted(u for m, _ in pick for u in m)
                if cov == units:
                    tot = sum(c for _, c in pick)
                    if best is None or tot < best[0]:
                        best = (tot, [_g(m, c) for m, c in pick])
        return best[1]
    return solve


def test_neighbourhood_follows_the_weights_not_the_order():
    groups = [_g((0, 1), 5), _g((2, 3), 5), _g((4, 5), 5)]
    W = np.zeros((6, 6))
    W[0, 4] = W[4, 0] = W[1, 5] = W[5, 1] = 1.0
    nb = rs.neighbourhood(groups, W, 0, limit=4)
    assert nb == [0, 2]


def test_resolve_finds_the_cross_group_saving():
    costs = {(0, 1): 5, (2, 3): 5, (4, 5): 5, (0, 4): 1, (1, 5): 1, (2, 3, 4, 5): 9, (0, 1, 2, 3): 9}
    groups = [_g((0, 1), 5), _g((2, 3), 5), _g((4, 5), 5)]
    W = np.zeros((6, 6))
    W[0, 4] = W[4, 0] = W[1, 5] = W[5, 1] = 1.0
    out, rec = rs.resolve(groups, W, _solver(costs), limit=4)
    assert rec["cost"] == pytest.approx(7.0) and rec["solves"] >= 1
    assert sorted(u for g in out for u in g["members"]) == list(range(6))


def test_zero_weights_still_take_the_group_itself_and_stop():
    groups = [_g((0, 1), 5), _g((2, 3), 5)]
    out, rec = rs.resolve(groups, np.zeros((4, 4)), _solver({(0, 1): 5, (2, 3): 5}), limit=4)
    assert rec["cost"] == pytest.approx(10.0) and rec["moves"] == 0


def test_weights_must_cover_every_market():
    with pytest.raises(ValueError, match="market"):
        rs.resolve([_g((0, 5), 1)], np.zeros((4, 4)), lambda u: [], limit=4)


def test_survivor_weights_are_zero_above_the_incumbent():
    members = np.array([[0, 1, -1, -1], [1, 2, -1, -1]])
    W = rs.survivor_weights(members, np.array([0.0, 5.0]), slack=2.0, n=3)
    assert W[0, 1] == pytest.approx(1.0) and W[1, 2] == 0.0 and np.allclose(W, W.T)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10**6))
def test_resolve_never_raises_the_cost_and_keeps_the_markets(seed):
    rng = np.random.default_rng(seed)
    n = 8
    costs = {(i, j): float(rng.uniform(1, 9)) for i in range(n) for j in range(i + 1, n)}
    groups = [_g((2 * k, 2 * k + 1), costs[(2 * k, 2 * k + 1)]) for k in range(n // 2)]
    W = rng.uniform(0, 1, (n, n))
    W = W + W.T
    out, rec = rs.resolve(groups, W, _solver(costs), limit=4)
    assert rec["cost"] <= rec["cost_start"] + 1e-12
    assert sorted(u for g in out for u in g["members"]) == list(range(n))
