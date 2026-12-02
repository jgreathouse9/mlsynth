"""Tests of the planted-design simulation harness (strata_planted.py)."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import strata_planted as sp
from mlsynth.utils.pangeo_helpers import effects


@settings(max_examples=30, deadline=None)
@given(G=st.integers(1, 6), seed=st.integers(0, 10_000), s=st.floats(0.0, 4.0))
def test_planted_design_costs_zero_without_noise(G, seed, s):
    YD, YH, planted = sp.panel(4 * G, seed, s, 0.0)
    groups = sp.as_groups(planted)
    assert sorted(u for g in groups for u in g["members"]) == list(range(4 * G))
    scale = max(1.0, float((YD ** 2).sum()))
    assert sp.cost(YD, groups) <= 1e-20 * scale * YD.shape[1]
    assert sp.cost(YH, groups) <= 1e-20 * scale * YH.shape[1]


@settings(max_examples=20, deadline=None)
@given(G=st.integers(2, 6), seed=st.integers(0, 10_000), sigma=st.floats(0.1, 3.0))
def test_noise_makes_planted_cost_positive(G, seed, sigma):
    YD, _, planted = sp.panel(4 * G, seed, 1.0, sigma)
    assert sp.cost(YD, sp.as_groups(planted)) > 0.0


def test_dial_spreads_partners():
    sims = [np.mean([sp.similarity(sp.panel(32, k, s, 0.0)[0], sp.panel(32, k, s, 0.0)[2]) for k in range(3)])
            for s in (0.0, 0.5, 2.0)]
    assert sims[0] == pytest.approx(0.0, abs=1e-12)
    assert sims[0] < sims[1] < sims[2]


@pytest.mark.parametrize("n", [0, 2, 6, 10])
def test_panel_refuses_sizes_not_divisible_by_four(n):
    with pytest.raises(ValueError, match="multiple of 4"):
        sp.panel(n, 0, 1.0, 1.0)


def test_kept_and_found():
    planted = [((0, 1), (2, 3)), ((4, 5), (6, 7))]
    assert sp.kept(planted, np.array([0, 0, 0, 0, 1, 1, 1, 1])) == 1.0
    assert sp.kept(planted, np.array([0, 0, 0, 1, 1, 1, 1, 0])) == 0.0
    assert sp.kept(planted, np.array([0, 0, 0, 0, 1, 1, 0, 1])) == 0.5
    groups = [{"members": [0, 1, 2, 3]}, {"members": [4, 5]}, {"members": [6, 7]}]
    assert sp.found(planted, groups) == 0.5


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), delta=st.floats(-3.0, 3.0))
def test_additive_effect_shifts_both_estimates_exactly(seed, delta):
    YD, YH, planted = sp.panel(16, seed, 1.0, 1.0)
    groups = sp.as_groups(planted)
    coins = np.random.default_rng(seed).integers(0, 2, size=len(groups)).astype(bool)
    r0 = sp.records(YD, YH[:, :sp.TP], groups, coins, 0.0)
    r1 = sp.records(YD, YH[:, :sp.TP], groups, coins, delta)
    a0 = effects._aggregate("p", r0, 0.05, True, True, rng=np.random.default_rng(1)); a1 = effects._aggregate("p", r1, 0.05, True, True, rng=np.random.default_rng(1))
    i0 = effects._randomization_inference("p", r0, 0.05, rng=np.random.default_rng(0))
    i1 = effects._randomization_inference("p", r1, 0.05, rng=np.random.default_rng(0))
    assert a1.att == pytest.approx(a0.att + delta, abs=1e-8)
    assert a1.se == pytest.approx(a0.se, rel=1e-8, abs=1e-10)
    assert i1.att == pytest.approx(i0.att + delta, abs=1e-10)
    assert i1.se_pair == pytest.approx(i0.se_pair, rel=1e-8, abs=1e-12)


def test_coin_puts_side_a_on_treatment_when_true():
    YD, YH, planted = sp.panel(8, 0, 1.0, 1.0)
    g = sp.as_groups(planted)
    rec = sp.records(YD, YH, g[:1], [True], 0.0)[0]
    assert np.allclose(rec["YT_pre"], YD[list(g[0]["side_a"])].mean(axis=0))
    rec = sp.records(YD, YH, g[:1], [False], 0.0)[0]
    assert np.allclose(rec["YT_pre"], YD[list(g[0]["side_b"])].mean(axis=0))


def test_evaluate_smoke(monkeypatch):
    monkeypatch.setattr(sp, "REPS", 20)
    YD, YH, planted = sp.panel(16, 3, 0.5, 1.0)
    out = sp.evaluate(YD, YH[:, :sp.TP], sp.as_groups(planted), 0)
    for k in ("ri", "adid"):
        assert np.isfinite(out[k]["rmse"]) and out[k]["rmse"] > 0
        assert 0.0 <= out[k]["cover"] <= 1.0
        assert set(out[k]["rej"]) == {0.0, *sp.DELTAS}
