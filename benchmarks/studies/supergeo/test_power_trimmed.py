"""Tests of the power of Trimmed Match's reported test (power_trimmed.py)."""
import itertools

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy.optimize import brentq
from scipy.stats import nct, norm, t as tdist

from benchmarks.studies.supergeo import power_flip as pf
from benchmarks.studies.supergeo import power_trimmed as pt
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match

_RULES = st.sampled_from(["paper", "reference"])


def _signs(K):
    return np.array(list(itertools.product((-1.0, 1.0), repeat=K)))


def _heavy(seed, pairs, periods):
    rng = np.random.default_rng(seed)
    return rng.standard_t(3, size=(pairs, periods)) * rng.uniform(0.5, 3.0, size=(pairs, 1))


# --- the intervals and the identity the power rests on ----------------------------------------------------------------

@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(2, 12), rule=_RULES, alpha=st.sampled_from([0.05, 0.2]),
       trim=st.sampled_from([None, 0.0, 0.1]))
def test_the_batched_intervals_are_the_librarys_fit_row_by_row(seed, K, rule, alpha, trim):
    """trimmed_intervals is fit_trimmed_match at the analysis's level 1 - alpha on every row, each pair's spend 1/K;
    a fixed trim the fits refuse (fewer than two pairs left, or past the reference's cap) is refused alike."""
    Y = np.random.default_rng(seed).standard_t(2, size=(5, K))
    try:
        fit_trimmed_match(Y[0], np.full(K, 1.0 / K), level=1.0 - alpha, rule=rule, trim_rate=trim)
    except (MlsynthConfigError, MlsynthDataError) as exc:
        with pytest.raises(type(exc)):
            pt.trimmed_intervals(Y, 1.0 / K, alpha=alpha, rule=rule, trim_rate=trim)
        return
    est, lo, hi, m = pt.trimmed_intervals(Y, 1.0 / K, alpha=alpha, rule=rule, trim_rate=trim)
    for r, y in enumerate(Y):
        f = fit_trimmed_match(y, np.full(K, 1.0 / K), level=1.0 - alpha, rule=rule, trim_rate=trim)
        assert est[r] == pytest.approx(f.estimate, rel=1e-9, abs=1e-12)
        assert lo[r] == pytest.approx(f.ci_lower, rel=1e-9, abs=1e-12)
        assert hi[r] == pytest.approx(f.ci_upper, rel=1e-9, abs=1e-12)
        assert m[r] == f.trimmed_per_side


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 14), tau=st.floats(-20.0, 20.0), rule=_RULES)
def test_an_effect_on_every_pair_moves_the_estimate_and_the_interval_by_it(seed, K, tau, rule):
    """Responses shifted by tau times the spend shift the estimate and both ends by tau: the identity that gives the
    power at every effect from the draws without one (module docstring)."""
    Y = np.random.default_rng(seed).standard_t(2, size=(8, K))
    x = 1.0 / K
    est0, lo0, hi0, m0 = pt.trimmed_intervals(Y, x, alpha=0.05, rule=rule)
    est1, lo1, hi1, m1 = pt.trimmed_intervals(Y + tau * x, x, alpha=0.05, rule=rule)
    size = np.abs(Y).sum(axis=1) + abs(tau)
    assert np.all(m1 == m0)
    assert np.all(np.abs(est1 - est0 - tau) <= 1e-9 * size)
    for a, b in ((lo0, lo1), (hi0, hi1)):
        fin = np.isfinite(a)
        assert np.array_equal(fin, np.isfinite(b)) and np.array_equal(a[~fin], b[~fin])
        assert np.all(np.abs(b[fin] - a[fin] - tau) <= 1e-9 * size[fin])


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), K=st.integers(3, 12), rule=_RULES, step=st.integers(0, 40))
def test_power_is_the_share_of_refits_whose_interval_excludes_zero(seed, K, rule, step):
    """power_at on the draws without the effect counts the draws whose own fit, with every pair's return tau, puts
    zero outside its interval: the test the analysis reports, refitted. tau sits on a grid away from the ends."""
    Y = np.random.default_rng(seed).normal(size=(30, K))
    x = 1.0 / K
    _, lo, hi, _ = pt.trimmed_intervals(Y, x, alpha=0.1, rule=rule)
    ends = np.concatenate([-lo, -hi])
    tau = 0.25 * step
    if np.any(np.abs(ends[np.isfinite(ends)] - tau) < 1e-6):
        return
    rejects = []
    for y in Y + tau * x:
        f = fit_trimmed_match(y, np.full(K, x), level=0.9, rule=rule)
        rejects.append(f.ci_lower > 0 or f.ci_upper < 0)
    assert pf.power_at(lo, hi, tau) == pytest.approx(float(np.mean(rejects)))


# --- Gaussian contrasts ------------------------------------------------------------------------------------------------

def _nct_multiplier(K, alpha, power):
    """With no trim and equal spend the interval is the t interval on the pairs' responses, so the test's power at
    an effect of delta root mean squares is P(|T| > t_{K-1, 1-alpha/2}), T noncentral t with K - 1 degrees of
    freedom and noncentrality delta."""
    c = tdist.ppf(1.0 - alpha / 2.0, K - 1)

    def gap(d):
        return nct.sf(c, K - 1, d) + nct.cdf(-c, K - 1, d) - power

    top = 1.0
    while gap(top) < 0:
        top *= 2.0
    return brentq(gap, 0.0, top, xtol=1e-10)


@pytest.mark.parametrize("K", [3, 6, 12])
def test_with_no_trim_the_paper_rules_test_is_the_t_test(K):
    """The closed form (CLAUDE.md invariant 8): the multiplier is the noncentral t's, and the size is alpha."""
    out = pt.gaussian(K, 0.05, 0.8, R=40_000, seed=K, rule="paper", trim_rate=0.0)
    assert out["m"] == 0
    assert out["mult"] == pytest.approx(_nct_multiplier(K, 0.05, 0.8), rel=0.02)
    assert abs(out["size"] - 0.05) < 4.0 * np.sqrt(0.05 * 0.95 / 40_000)


def test_the_size_is_the_share_of_draws_whose_interval_excludes_zero():
    out = pt.gaussian(8, 0.05, 0.8, R=3_000, seed=1, rule="paper")
    Y = np.random.default_rng(1).normal(size=(3_000, 8))
    est, lo, hi, _ = pt.trimmed_intervals(Y, 1.0 / 8, alpha=0.05, rule="paper")
    assert out["rmse"] == pytest.approx(float(np.sqrt(np.mean(est ** 2))), rel=1e-12)
    assert out["size"] == float(np.mean((lo > 0) | (hi < 0)))
    assert out["power_at_normal"] == pf.power_at(lo, hi, out["normal"] * out["rmse"])


def test_choosing_the_trim_from_the_data_raises_the_rejection_rate_with_no_effect():
    """The measured direction at K = 8 (0.10 under the paper's rule, 0.20 under the reference's, against 0.05 at a
    trim rate of 0 under the paper's), well clear of the draws' noise."""
    paper = pt.gaussian(8, 0.05, 0.8, R=10_000, seed=3, rule="paper")
    fixed = pt.gaussian(8, 0.05, 0.8, R=10_000, seed=3, rule="paper", trim_rate=0.0)
    reference = pt.gaussian(8, 0.05, 0.8, R=10_000, seed=3, rule="reference")
    assert fixed["size"] < 0.06 < 0.08 < paper["size"] < 0.15 < reference["size"]


def test_gaussian_reports_the_normal_and_the_t_multiplier_at_the_median_trim():
    out = pt.gaussian(20, 0.05, 0.8, R=2_000, seed=4, rule="paper")
    dof = 20 - 2 * out["m"] - 1
    assert out["normal"] == pytest.approx(norm.ppf(0.975) + norm.ppf(0.8), rel=1e-12)
    assert out["t_approx"] == pytest.approx(tdist.ppf(0.975, dof) + tdist.ppf(0.8, dof), rel=1e-12)
    assert (out["K"], out["rule"], out["trim"], out["draws"]) == (20, "paper", "data", 2_000)
    assert pt.gaussian(20, 0.05, 0.8, R=50, seed=4, rule="paper", trim_rate=0.1)["trim"] == "0.1"
    assert out["rmse"] == pytest.approx(float(np.sqrt(20.0)), rel=0.05)


# --- held-out windows ---------------------------------------------------------------------------------------------------

def test_held_out_windows_give_a_row_per_subset():
    D = _heavy(4, 12, 30)
    rows = pt.held_out(D, X=4, sizes=(6, 12), subsets=3, coins=64, alpha=0.05, power=0.8, seed=0, rule="paper")
    assert [(r["K"], r["subset"]) for r in rows] == [(6, 0), (6, 1), (6, 2), (12, 0), (12, 1), (12, 2)]
    for r in rows:
        assert r["windows"] == 27 and r["rule"] == "paper"
        assert r["exact"] == (r["K"] == 6) and r["draws"] == 27 * 64
        assert r["rmse"] > 0 and r["mult"] > 0
        assert 0 <= r["size"] <= 1 and 0 <= r["power_at_normal"] <= 1


def test_the_subsets_and_their_spread_are_the_sign_flip_studys():
    """The same seed draws the same subsets as power_flip.held_out, so the two tests are compared on the same pairs:
    the ratio's spread over the coins, sqrt(mean_j sum_k w_k^2 h_kj^2), is its standard error, row by row."""
    D = _heavy(5, 18, 20)
    kw = dict(X=3, sizes=(6, 15), subsets=2, coins=64, alpha=0.05, power=0.8, seed=7)
    mine = pt.held_out(D, rule="paper", **kw)
    theirs = pf.held_out(D, **kw)
    assert [r["ratio_rmse"] for r in mine] == pytest.approx([r["se"] for r in theirs], rel=1e-12)
    assert [r["k_eff"] for r in mine] == pytest.approx([r["k_eff"] for r in theirs], rel=1e-12)


@pytest.mark.parametrize("rule", ["paper", "reference"])
def test_a_subset_of_every_pair_with_every_coin_is_its_fits(rule):
    """With the subset every pair and every coin pattern drawn, a row is fixed by the windows alone: its fields are
    those of the fits of every window under every pattern, the responses each window's contrasts over K."""
    D = _heavy(8, 5, 9)
    (r,) = pt.held_out(D, X=2, sizes=(5,), subsets=1, coins=32, alpha=0.05, power=0.8, seed=3, rule=rule)
    H = pf.window_contrasts(D, 2)
    Y = (H[:, None, :] * _signs(5)[None, :, :]).reshape(-1, 5) / 5
    est, lo, hi, m = pt.trimmed_intervals(Y, 0.2, alpha=0.05, rule=rule)
    rmse = float(np.sqrt(np.mean(est ** 2)))
    z = pf.normal_multiplier(0.05, 0.8)
    assert r["exact"] and (r["windows"], r["draws"]) == (H.shape[0], 32 * H.shape[0])
    assert r["rmse"] == pytest.approx(rmse, rel=1e-12)
    assert r["m"] == int(np.median(m)) and 0 < np.mean(m) < 1
    assert r["mult"] == pytest.approx(pf.required_multiplier(lo, hi, rmse, 0.8), rel=1e-12)
    assert r["size"] == pf.power_at(lo, hi, 0.0)
    assert r["power_at_normal"] == pf.power_at(lo, hi, z * rmse)


def test_with_no_trim_and_every_coin_the_trimmed_spread_is_the_ratios():
    D = _heavy(6, 9, 12)
    rows = pt.held_out(D, X=2, sizes=(5, 9), subsets=2, coins=512, alpha=0.05, power=0.8, seed=2, rule="paper",
                       max_trim_rate=0.0)
    for r in rows:
        assert r["exact"] and r["m"] == 0
        assert r["rmse"] == pytest.approx(r["ratio_rmse"], rel=1e-9)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 1_000), scale=st.sampled_from([1e-3, 0.5, 7.0, 1e4]), rule=_RULES)
def test_the_multiplier_and_the_size_do_not_depend_on_the_outcomes_scale(seed, scale, rule):
    D = _heavy(seed, 10, 9)
    kw = dict(X=3, sizes=(7,), subsets=2, coins=128, alpha=0.05, power=0.8, seed=seed, rule=rule)
    base = pt.held_out(D, **kw)
    scaled = pt.held_out(scale * D, **kw)
    for a, b in zip(base, scaled):
        assert b["rmse"] == pytest.approx(scale * a["rmse"], rel=1e-7)
        assert b["mult"] == pytest.approx(a["mult"], rel=1e-7)
        assert (b["size"], b["power_at_normal"], b["m"]) == (a["size"], a["power_at_normal"], a["m"])


# --- the summary -------------------------------------------------------------------------------------------------------

def test_the_held_out_summary_takes_quartiles_by_rule_and_pairs():
    rows = [{"K": K, "rule": rule, "subset": s, "mult": 2.0 + s, "size": 0.01 * s, "power_at_normal": 0.5 + 0.1 * s}
            for rule in ("paper", "reference") for K in (6, 8) for s in range(5)]
    out = pt.held_out_summary(rows, normal=2.0)
    assert [(r["rule"], r["K"], r["subsets"]) for r in out] == [
        ("paper", 6, 5), ("paper", 8, 5), ("reference", 6, 5), ("reference", 8, 5)]
    for r in out:
        assert r["mult_normal"] == pytest.approx((1.5, 2.0, 2.5))
        assert r["size"] == pytest.approx((0.01, 0.02, 0.03))
        assert r["power_at_normal"] == pytest.approx((0.6, 0.7, 0.8))


# --- failure -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("K", [0, 1])
def test_a_test_needs_two_pairs(K):
    with pytest.raises(ValueError, match="two pairs"):
        pt.gaussian(K, 0.05, 0.8, R=10, seed=0, rule="paper")
    with pytest.raises(ValueError, match="two pairs"):
        pt.held_out(_heavy(0, 4, 6), X=2, sizes=(K,), subsets=1, coins=8, alpha=0.05, power=0.8, seed=0,
                    rule="paper")


def test_a_subset_larger_than_the_pairs_is_refused():
    with pytest.raises(ValueError, match="at least that many pairs"):
        pt.held_out(_heavy(0, 4, 6), X=2, sizes=(5,), subsets=1, coins=8, alpha=0.05, power=0.8, seed=0,
                    rule="paper")


def test_a_window_longer_than_the_held_out_periods_is_refused():
    with pytest.raises(ValueError, match="held-out periods"):
        pt.held_out(_heavy(0, 4, 6), X=7, sizes=(3,), subsets=1, coins=8, alpha=0.05, power=0.8, seed=0,
                    rule="paper")
