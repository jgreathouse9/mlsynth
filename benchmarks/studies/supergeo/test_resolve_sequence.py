import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import resolve_sequence as sq
from benchmarks.studies.supergeo import resolve_survivor as rs
from benchmarks.studies.supergeo.test_resolve_survivor import _g, _solver


def _markets(groups):
    return sorted(u for g in groups for u in g["members"])


def _step(W, solve):
    return lambda groups: rs.resolve(groups, W, solve, limit=4, min_groups=1)


def test_chain_of_no_steps_returns_the_start():
    start = [_g((0, 1), 1.0), _g((2, 3), 1.0)]
    groups, recs = sq.chain(start, [])
    assert groups == start and recs == []


def test_chain_records_one_entry_per_step_and_ends_at_the_last_cost():
    costs = {(0, 1): 5.0, (2, 3): 5.0, (0, 2): 1.0, (1, 3): 1.0}
    W = [[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]]
    import numpy as np
    W = np.asarray(W, float)
    start = [_g((0, 1), 5.0), _g((2, 3), 5.0)]
    groups, recs = sq.chain(start, [_step(W, _solver(costs)), _step(W, _solver(costs))])
    assert len(recs) == 2
    assert recs[0]["cost"] == pytest.approx(2.0)
    assert recs[1]["cost_start"] == pytest.approx(recs[0]["cost"])
    assert sum(g["score"] for g in groups) == pytest.approx(2.0)


def test_chain_refuses_a_step_that_drops_a_market():
    start = [_g((0, 1), 1.0), _g((2, 3), 1.0)]
    with pytest.raises(ValueError, match="markets"):
        sq.chain(start, [lambda gs: (gs[:1], {"cost_start": 2.0, "cost": 1.0})])


def test_chain_refuses_a_step_that_raises_the_cost():
    start = [_g((0, 1), 1.0), _g((2, 3), 1.0)]
    worse = [_g((0, 1), 2.0), _g((2, 3), 1.0)]
    with pytest.raises(ValueError, match="cost"):
        sq.chain(start, [lambda gs: (worse, {"cost_start": 2.0, "cost": 3.0})])


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(0.1, 10.0), min_size=6, max_size=6), st.integers(1, 3))
def test_any_chain_of_resolves_keeps_the_markets_and_never_raises_the_cost(c, steps):
    import numpy as np
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    costs = dict(zip(pairs, c))
    start = [_g((0, 1), costs[(0, 1)]), _g((2, 3), costs[(2, 3)])]
    W = np.ones((4, 4)) - np.eye(4)
    groups, recs = sq.chain(start, [_step(W, _solver(costs))] * steps)
    assert _markets(groups) == [0, 1, 2, 3]
    total = sum(g["score"] for g in groups)
    assert total <= costs[(0, 1)] + costs[(2, 3)] + 1e-12
    assert total == pytest.approx(min(costs[(0, 1)] + costs[(2, 3)], costs[(0, 2)] + costs[(1, 3)],
                                      costs[(0, 3)] + costs[(1, 2)]))
    assert len(recs) == steps
