"""The clustering-start RCA's instruments (kstart_rca.py): kept share, SIM and the strata penalty."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import kstart_rca as kr


def test_kept_share_counts_whole_groups():
    groups = [np.array([0, 1]), np.array([2, 3, 4]), np.array([5, 6])]
    assert kr.kept_share(groups, [0, 0, 1, 1, 1, 2, 2]) == 1.0
    assert kr.kept_share(groups, [0, 1, 1, 1, 1, 2, 2]) == pytest.approx(2 / 3)
    assert kr.kept_share(groups, [0, 1, 0, 1, 0, 1, 0]) == 0.0


def test_sim_by_hand():
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    # pairs at distance 0 against the mean over all six pairs, 4 / 6
    assert kr.sim([np.array([0, 1]), np.array([2, 3])], X) == pytest.approx(0.0)
    assert kr.sim([np.array([0, 2]), np.array([1, 3])], X) == pytest.approx(1.0 / (4 / 6))


@settings(max_examples=200, deadline=None)
@given(st.integers(4, 12), st.integers(0, 10_000), st.floats(0.1, 100.0))
def test_sim_ignores_scale_and_the_labels_ignore_order(n, seed, c):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3))
    perm = rng.permutation(n)
    groups = [perm[i:i + 2] for i in range(0, n - n % 2, 2)]
    assert kr.sim(groups, c * X) == pytest.approx(kr.sim(groups, X), rel=1e-9)
    lab = rng.integers(0, 3, size=n)
    assert kr.kept_share(groups, lab) == kr.kept_share(groups, 7 - lab)   # relabelling keeps the share
    assert kr.kept_share(groups, np.zeros(n, dtype=int)) == 1.0          # one stratum keeps every group


def test_random_labels_have_the_sizes():
    lab = kr.random_labels([5, 5, 4], np.random.default_rng(0))
    assert sorted(np.bincount(lab).tolist()) == [4, 5, 5]


def test_one_stratum_has_no_penalty_and_cut_strata_pay():
    from benchmarks.studies.supergeo import kstart as ks
    idx, Y = ks.panel("rw", 16, 0)
    _, tr = kr.b_trace(idx, Y, 2)
    whole, _ = kr.strata_cost(idx, Y, 2, np.zeros(16, dtype=int))
    assert whole == pytest.approx(tr["z"], rel=1e-9)
    cut, status = kr.strata_cost(idx, Y, 2, np.arange(16) % 2)
    assert cut >= tr["z"] * (1 - 1e-9) and status == ["optimal"]
