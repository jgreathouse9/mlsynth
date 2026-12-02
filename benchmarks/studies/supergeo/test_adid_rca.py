"""Tests of the ADID RCA study (adid_rca.py)."""
import itertools

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from benchmarks.studies.supergeo import adid_rca as ar
from benchmarks.studies.supergeo import strata_planted as sp
from mlsynth.utils.pangeo_helpers import effects


@pytest.mark.parametrize("seed,s,sigma", [(0, 0.0, 0.5), (3, 1.0, 2.0)])
def test_the_panel_is_the_planted_harness_panel(seed, s, sigma):
    Y, lam, planted = ar.panel(16, seed, s, sigma)
    YD, YH, pl = sp.panel(16, seed, s, sigma)
    assert np.array_equal(Y[:, :sp.TD], YD) and np.array_equal(Y[:, sp.TD:], YH) and planted == pl


def test_a_bad_market_count_is_refused():
    with pytest.raises(ValueError, match="multiple of 4"):
        ar.panel(10, 0, 0.0, 1.0)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 1000))
def test_the_aggregate_weights_give_the_harness_aggregates(seed):
    Y, _, planted = ar.panel(16, seed, 1.0, 1.0)
    coins = np.random.default_rng(seed).integers(0, 2, len(planted)).astype(bool)
    wT, wC = ar.aggregate_weights(16, planted, coins)
    recs = sp.records(Y[:, :sp.TD], Y[:, sp.TD:sp.TD + sp.TP], sp.as_groups(planted), coins, 0.0)
    w, MT, MC = effects._stack(recs)
    assert np.allclose(wT @ Y[:, :sp.TD + sp.TP], w @ MT) and np.allclose(wC @ Y[:, :sp.TD + sp.TP], w @ MC)


def test_the_oracle_recovers_a_known_projection():
    """Equal aggregate loadings and no noise: the treated aggregate is the control one, slope 1, intercept 0."""
    lam = np.random.default_rng(0).normal(size=(4, ar.R))
    lam[1] = lam[0]
    w = np.array([1.0, 0, 0, 0]); v = np.array([0, 1.0, 0, 0])
    b = ar.population_beta(lam, w, v, 0.0, length=2000)
    assert b == pytest.approx([0.0, 1.0], abs=1e-9)


@settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 1000), sigma=st.sampled_from([0.5, 2.0]))
def test_the_estimate_splits_exactly_into_the_two_terms(seed, sigma):
    Y, lam, planted = ar.panel(16, seed, 1.0, sigma)
    coins = np.random.default_rng(seed).integers(0, 2, len(planted)).astype(bool)
    r = ar.draw(Y, lam, planted, coins, sigma, seed=seed)
    assert r["att"] == pytest.approx(r["A"] + r["B"], abs=1e-10)
    assert r["att_batch"] == pytest.approx(r["att"], abs=1e-9)
    assert 0.0 < r["p_flip"] <= 1.0 and r["se"] > 0 and r["se_lag0"] > 0


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 1000))
def test_the_flip_test_rejects_a_true_null_at_most_alpha_over_every_coin_outcome(seed):
    Y, _, planted = ar.panel(16, seed, 2.0, 2.0)                       # 4 groups, 16 coin outcomes
    T = sp.TD + sp.TP
    ps = [ar.flip_pvalue(Y[:, :T], planted, np.array(c, bool), sp.TD)[0]
          for c in itertools.product((False, True), repeat=len(planted))]
    for alpha in (0.125, 0.25, 0.5):
        assert np.mean(np.asarray(ps) <= alpha) <= alpha + 1e-12


def test_the_summary_reports_every_design():
    rows = []
    for arm, k in (("planted", 0.0), ("exactD", 1.0)):
        for i in range(4):
            rows.append(dict(arm=arm, att=0.1 * i + k, se=0.2, se_lag0=0.2, p_flip=0.5, A=0.05, B=0.05, om=0.1,
                             pt=0.1, v_pre=0.1, v_post=0.2, ac1=0.0))
    out = ar.summarize(rows)
    assert set(out) == {"planted", "exactD"} and out["planted"]["draws"] == 4
    assert out["exactD"]["size_z"] == 1.0 and out["planted"]["size_flip"] == 0.0
