import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import survivor_cut as sc


def test_split_share_counts_groups_across_strata():
    members = np.array([[0, 1, -1, -1], [0, 2, -1, -1], [2, 3, 4, 5]])
    lab = np.array([0, 0, 1, 1, 1, 1])
    assert sc.split_share(members, np.array([0, 1, 2]), lab) == pytest.approx(1 / 3)
    assert sc.split_share(members, np.array([0, 2]), lab) == 0.0


def test_split_share_of_no_survivors_is_zero():
    assert sc.split_share(np.zeros((0, 4), dtype=int), np.array([], dtype=int), np.zeros(3, dtype=int)) == 0.0


def test_split_share_refuses_a_market_without_a_stratum():
    with pytest.raises(ValueError, match="stratum"):
        sc.split_share(np.array([[0, 3, -1, -1]]), np.array([0]), np.array([0, 0, 1]))


@settings(max_examples=60, deadline=None)
@given(st.integers(4, 12), st.integers(0, 10**6))
def test_one_stratum_splits_nothing_and_singletons_split_everything(n, seed):
    rng = np.random.default_rng(seed)
    members = np.full((20, 4), -1)
    for r in range(20):
        k = rng.integers(2, 5)
        members[r, :k] = rng.choice(n, k, replace=False)
    keep = np.arange(20)
    assert sc.split_share(members, keep, np.zeros(n, dtype=int)) == 0.0
    assert sc.split_share(members, keep, np.arange(n)) == 1.0
