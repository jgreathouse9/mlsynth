"""PANGEO's analysis per stratum, and the national return built from the strata (roadmap phase 6b).

A stratified design keeps every supergeo pair inside one stratum, so each stratum is an experiment of its own: its
pairs' coins are independent of every other stratum's. With ``spend_col`` the analysis reports the ratio on each
stratum's pairs; with ``trimmed_match`` also Trimmed Match (Chen and Au 2022) on them, and the national return as the
spend-weighted sum of the strata's,

    theta = sum_r s_r theta_r,   s_r = X_r / sum_r X_r,

with ``X_r`` the stratum's weighted incremental spend. For the ratio the sum is exactly the program's ratio. For
Trimmed Match the interval combines the strata's own intervals: each one's half-width over its critical value is a
standard error, the national standard error is ``sqrt(sum s_r^2 se_r^2)``, and the quantile is Student t with the
Welch-Satterthwaite degrees of freedom. Each stratum's residuals at the pooled (program) estimate get a signed-rank
test of symmetry, which is small where the stratum's return differs from the pooled one.
"""

from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from scipy import stats

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import effects
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.strata_effects import (
    NationalIroas,
    StrataEffects,
    combine_strata,
    stratum_df,
    stratum_std_error,
)
from mlsynth.utils.pangeo_helpers.structures import (
    PangeoExcludedUnitWarning,
    PangeoFewPairsWarning,
    PangeoStrataWarning,
    TrimmedMatchFit,
)
from mlsynth.utils.pangeo_helpers.trimmed_match import _wilcoxon, fit_trimmed_match

_PROPS = dict(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# --------------------------------------------------------------------------------------------------------------------
# combine_strata: the national estimate and interval from the strata's estimates and standard errors
# --------------------------------------------------------------------------------------------------------------------

def _t(level, df):
    return float(stats.t.ppf(0.5 + 0.5 * level, df))


@st.composite
def _strata_inputs(draw, min_r=1, max_r=6):
    r = draw(st.integers(min_r, max_r))
    raw = draw(st.lists(st.floats(0.05, 10.0), min_size=r, max_size=r))
    shares = np.asarray(raw) / sum(raw)
    est = np.asarray(draw(st.lists(st.floats(-50.0, 50.0), min_size=r, max_size=r)))
    se = np.asarray(draw(st.lists(st.floats(0.01, 20.0), min_size=r, max_size=r)))
    dfs = np.asarray(draw(st.lists(st.integers(1, 40), min_size=r, max_size=r)))
    level = draw(st.sampled_from([0.8, 0.9, 0.95]))
    return shares, est, se, dfs, level


class TestCombineStrata:
    def test_a_hand_example(self):
        """Two strata, shares 0.5 each, standard errors 1 and 2, 3 and 7 degrees of freedom:
        v = (0.25, 1.0), df = 1.25^2 / (0.25^2/3 + 1/7)."""
        got = combine_strata([0.5, 0.5], [1.0, 3.0], [1.0, 2.0], [3, 7], 0.9)
        df = 1.25 ** 2 / (0.25 ** 2 / 3 + 1.0 / 7)
        half = _t(0.9, df) * math.sqrt(1.25)
        assert isinstance(got, NationalIroas)
        assert got.iroas == pytest.approx(2.0, rel=1e-15)
        assert got.std_error == pytest.approx(math.sqrt(1.25), rel=1e-15)
        assert got.df == pytest.approx(df, rel=1e-12)
        assert (got.ci_lower, got.ci_upper) == pytest.approx((2.0 - half, 2.0 + half), rel=1e-12)
        assert got.level == 0.9

    @settings(**_PROPS)
    @given(_strata_inputs())
    def test_the_estimate_is_the_share_weighted_sum(self, case):
        shares, est, se, dfs, level = case
        got = combine_strata(shares, est, se, dfs, level)
        assert got.iroas == pytest.approx(float(shares @ est), rel=1e-12, abs=1e-12)
        assert got.std_error == pytest.approx(math.sqrt(float(np.sum(shares ** 2 * se ** 2))), rel=1e-12)

    @settings(**_PROPS)
    @given(_strata_inputs())
    def test_satterthwaite_lies_between_the_fewest_and_the_total_degrees_of_freedom(self, case):
        shares, est, se, dfs, level = case
        got = combine_strata(shares, est, se, dfs, level)
        assert dfs.min() * (1 - 1e-12) <= got.df <= dfs.sum() * (1 + 1e-12)

    @settings(**_PROPS)
    @given(_strata_inputs())
    def test_the_interval_is_the_t_quantile_times_the_standard_error(self, case):
        shares, est, se, dfs, level = case
        got = combine_strata(shares, est, se, dfs, level)
        half = _t(level, got.df) * got.std_error
        assert got.ci_lower == pytest.approx(got.iroas - half, rel=1e-12, abs=1e-12)
        assert got.ci_upper == pytest.approx(got.iroas + half, rel=1e-12, abs=1e-12)

    @settings(**_PROPS)
    @given(_strata_inputs(), st.floats(-100.0, 100.0))
    def test_a_common_shift_moves_the_interval_by_the_shift(self, case, delta):
        shares, est, se, dfs, level = case
        a = combine_strata(shares, est, se, dfs, level)
        b = combine_strata(shares, est + delta, se, dfs, level)
        assert b.iroas - a.iroas == pytest.approx(delta, abs=1e-9)
        assert b.ci_upper - b.ci_lower == pytest.approx(a.ci_upper - a.ci_lower, rel=1e-9, abs=1e-9)

    @settings(**_PROPS)
    @given(_strata_inputs(min_r=1, max_r=1))
    def test_one_stratum_keeps_its_own_t_interval(self, case):
        shares, est, se, dfs, level = case
        got = combine_strata(shares, est, se, dfs, level)
        half = _t(level, int(dfs[0])) * float(se[0])
        assert got.df == pytest.approx(float(dfs[0]), rel=1e-12)
        assert (got.ci_lower, got.ci_upper) == pytest.approx((est[0] - half, est[0] + half), rel=1e-12, abs=1e-12)

    def test_an_unbounded_stratum_leaves_the_national_interval_unbounded(self):
        got = combine_strata([0.4, 0.6], [1.0, 2.0], [0.5, math.inf], [5, 5], 0.9)
        assert got.iroas == pytest.approx(1.6)
        assert got.std_error == math.inf and math.isnan(got.df)
        assert (got.ci_lower, got.ci_upper) == (-math.inf, math.inf)

    def test_a_stratum_with_no_variance_adds_none(self):
        """A zero standard error adds nothing to the variance or to the Satterthwaite sums."""
        got = combine_strata([0.5, 0.5], [1.0, 3.0], [0.0, 2.0], [3, 7], 0.9)
        assert got.std_error == pytest.approx(1.0) and got.df == pytest.approx(7.0)

    def test_no_variance_anywhere_is_a_point(self):
        got = combine_strata([0.5, 0.5], [1.0, 3.0], [0.0, 0.0], [3, 7], 0.9)
        assert got.std_error == 0.0 and got.df == math.inf
        assert got.ci_lower == got.ci_upper == got.iroas == 2.0


# --------------------------------------------------------------------------------------------------------------------
# A stratum's standard error and degrees of freedom from its Trimmed Match fit
# --------------------------------------------------------------------------------------------------------------------

def _case(seed, n, theta=2.0, spread=1.0):
    rng = np.random.default_rng(seed)
    x = 5.0 + rng.normal(size=n)
    return theta * x + spread * rng.normal(size=n), x


class TestStratumStandardError:
    @settings(**_PROPS)
    @given(st.integers(0, 10_000), st.integers(4, 14), st.sampled_from(["paper", "reference"]))
    def test_the_half_width_over_the_critical_value(self, seed, n, rule):
        y, x = _case(seed, n)
        f = fit_trimmed_match(y, x, level=0.9, rule=rule)
        assume(math.isfinite(f.ci_lower) and math.isfinite(f.ci_upper))
        assert stratum_std_error(f) == pytest.approx((f.ci_upper - f.ci_lower) / (2 * f.critical_value), rel=1e-15)
        assert stratum_df(f) == f.n_pairs - 2 * f.trimmed_per_side - 1

    @settings(**_PROPS)
    @given(st.integers(0, 10_000), st.integers(4, 14))
    def test_one_stratum_has_the_width_of_its_own_paper_interval(self, seed, n):
        y, x = _case(seed, n)
        f = fit_trimmed_match(y, x, level=0.9)
        assume(math.isfinite(f.ci_lower) and math.isfinite(f.ci_upper))
        got = combine_strata([1.0], [f.estimate], [stratum_std_error(f)], [stratum_df(f)], 0.9)
        assert got.ci_upper - got.ci_lower == pytest.approx(f.ci_upper - f.ci_lower, rel=1e-10)

    def test_an_unbounded_interval_has_an_infinite_standard_error(self):
        f = fit_trimmed_match(np.array([1.0, -2.0]), np.array([1.0, 1.5]), level=0.9)
        assert f.ci_upper == math.inf and stratum_std_error(f) == math.inf

    def test_a_perfect_fit_has_none(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        f = fit_trimmed_match(2.0 * x, x, level=0.9)
        assert stratum_std_error(f) == 0.0 and stratum_df(f) == 3


# --------------------------------------------------------------------------------------------------------------------
# The analysis per stratum, on synthetic pair contrasts
# --------------------------------------------------------------------------------------------------------------------

def _pairs(seed, labels, thetas=None):
    """Per pair: response and spend contrasts and a weight; stratum r's pairs respond with thetas[r]."""
    rng = np.random.default_rng(seed)
    k = len(labels)
    th = np.array([(thetas or {}).get(s, 2.0) for s in labels])
    dS = 5.0 + rng.normal(size=k)
    dY = th * dS + rng.normal(size=k)
    w = rng.gamma(1.0, 1.0, k) + 0.1
    return dY, dS, w


def _strata(labels, dY, dS, w, alpha=0.1, *, trimmed_match=True, trim_rate=None, max_trim_rate=0.25,
            rule="paper", seed=2):
    wn = w / w.sum()
    pooled = (effects._trimmed_inference("program", dY, dS, wn, alpha, trim_rate=trim_rate,
                                         max_trim_rate=max_trim_rate, rule=rule) if trimmed_match else None)
    return effects._strata_effects(labels, dY, dS, w, alpha, rng=np.random.default_rng(seed), pooled=pooled,
                                   trim_rate=trim_rate, max_trim_rate=max_trim_rate, rule=rule), pooled


@st.composite
def _labelled(draw, min_per=3):
    sizes = draw(st.lists(st.integers(min_per, 9), min_size=1, max_size=3))
    labels = [s for s, n in zip(("north", "south", "west"), sizes) for _ in range(n)]
    order = draw(st.permutations(range(len(labels))))
    return [labels[i] for i in order], draw(st.integers(0, 10_000))


def _index(labels, s):
    return np.array([k for k, lab in enumerate(labels) if lab == s])


class TestStrataLevels:
    @settings(**_PROPS)
    @given(_labelled(min_per=1))
    def test_the_shares_add_the_strata_ratios_up_to_the_program_ratio(self, case):
        labels, seed = case
        dY, dS, w = _pairs(seed, labels)
        got, _ = _strata(labels, dY, dS, w, trimmed_match=False)
        assert sum(got.spend_share.values()) == pytest.approx(1.0, rel=1e-12)
        national = sum(got.spend_share[s] * got.ratio[s].iroas for s in got.strata)
        assert national == pytest.approx((w @ dY) / (w @ dS), rel=1e-10)

    @settings(**_PROPS)
    @given(_labelled())
    def test_each_stratum_is_the_core_on_its_own_pairs(self, case):
        labels, seed = case
        dY, dS, w = _pairs(seed, labels)
        got, pooled = _strata(labels, dY, dS, w)
        assert got.strata == list(dict.fromkeys(labels))
        for s in got.strata:
            k = _index(labels, s)
            ws = w[k] / w[k].sum()
            assert got.n_pairs[s] == k.size
            assert got.spend_share[s] == pytest.approx((w[k] @ dS[k]) / (w @ dS), rel=1e-12)
            assert got.trimmed[s] == fit_trimmed_match(ws * dY[k], ws * dS[k], level=0.9, max_trim_rate=0.25)
            assert got.ratio[s].iroas == pytest.approx((ws @ dY[k]) / (ws @ dS[k]), rel=1e-12)
            assert got.ratio[s].incremental_spend == pytest.approx(ws @ dS[k], rel=1e-12)
            assert got.ratio[s].level == f"stratum={s}"
            assert got.std_error[s] == stratum_std_error(got.trimmed[s])
            assert got.wilcoxon_p[s] == _wilcoxon(ws * dY[k] - pooled.estimate * ws * dS[k])

    @settings(**_PROPS)
    @given(_labelled())
    def test_the_national_return_combines_the_strata(self, case):
        labels, seed = case
        dY, dS, w = _pairs(seed, labels)
        got, _ = _strata(labels, dY, dS, w)
        want = combine_strata([got.spend_share[s] for s in got.strata], [got.trimmed[s].estimate for s in got.strata],
                              [got.std_error[s] for s in got.strata], [stratum_df(got.trimmed[s]) for s in got.strata],
                              0.9)
        np.testing.assert_equal(dataclasses.asdict(got.national), dataclasses.asdict(want))  # nan == nan
        assert got.unfit == {}

    @settings(**_PROPS)
    @given(_labelled(), st.data())
    def test_the_order_of_the_pairs_does_not_matter(self, case, data):
        labels, seed = case
        dY, dS, w = _pairs(seed, labels)
        perm = np.array(data.draw(st.permutations(range(len(labels))), label="perm"))
        a, _ = _strata(labels, dY, dS, w)
        b, _ = _strata([labels[i] for i in perm], dY[perm], dS[perm], w[perm])
        assert set(b.strata) == set(a.strata)
        for s in a.strata:
            assert b.spend_share[s] == pytest.approx(a.spend_share[s], rel=1e-12)
            assert b.ratio[s].iroas == pytest.approx(a.ratio[s].iroas, rel=1e-12)
            assert b.trimmed[s].estimate == pytest.approx(a.trimmed[s].estimate, rel=1e-9, abs=1e-12)
        assert b.national.iroas == pytest.approx(a.national.iroas, rel=1e-9, abs=1e-12)
        assert (b.national.ci_lower, b.national.ci_upper) == pytest.approx(
            (a.national.ci_lower, a.national.ci_upper), rel=1e-9, abs=1e-12)

    def test_a_stratum_off_the_pooled_return_is_flagged(self):
        """Returns of 1 and 3 in two strata of 9 pairs: the pooled return near 2 leaves every residual of a stratum
        on one side, and the signed-rank test rejects symmetry in both. At one common return it does not."""
        labels = ["north"] * 9 + ["south"] * 9
        dY, dS, w = _pairs(4, labels, {"north": 1.0, "south": 3.0})
        got, pooled = _strata(labels, dY, dS, w)
        assert 1.5 < pooled.estimate < 2.5
        assert max(got.wilcoxon_p.values()) < 0.01
        assert abs(got.trimmed["north"].estimate - 1.0) < 0.3 and abs(got.trimmed["south"].estimate - 3.0) < 0.3
        same, _ = _strata(labels, *_pairs(4, labels))
        assert min(same.wilcoxon_p.values()) > 0.05

    def test_without_trimmed_match_only_the_ratio(self):
        labels = ["north"] * 4 + ["south"] * 4
        got, _ = _strata(labels, *_pairs(5, labels), trimmed_match=False)
        assert set(got.ratio) == {"north", "south"}
        assert got.trimmed == {} and got.std_error == {} and got.wilcoxon_p == {} and got.unfit == {}
        assert got.national is None

    def test_the_trim_settings_reach_every_stratum(self):
        labels = ["north"] * 8 + ["south"] * 8
        got, _ = _strata(labels, *_pairs(6, labels), alpha=0.2, trim_rate=0.125, max_trim_rate=0.2, rule="reference")
        for fit in got.trimmed.values():
            assert (fit.rule, fit.trim_rate, fit.max_trim_rate, fit.data_driven) == ("reference", 0.125, 0.2, False)
            assert fit.level == pytest.approx(0.8)
        assert got.national.level == pytest.approx(0.8)

    def test_one_stratum_is_the_program(self):
        labels = ["all"] * 10
        dY, dS, w = _pairs(7, labels)
        got, pooled = _strata(labels, dY, dS, w)
        assert got.spend_share == {"all": 1.0}
        assert got.trimmed["all"] == pooled
        assert got.national.iroas == pooled.estimate


    def test_a_stratum_of_weightless_markets_counts_its_pairs_equally(self):
        """Weights of zero in every market of a stratum (a population of zero) leave its pairs equally weighted
        within it, as the program level does, and give it no share of the national spend."""
        labels = ["north"] * 6 + ["empty"] * 5
        dY, dS, w = _pairs(12, labels)
        w[6:] = 0.0
        got, _ = _strata(labels, dY, dS, w)
        assert got.unfit == {} and got.spend_share["empty"] == 0.0
        assert got.trimmed["empty"] == fit_trimmed_match(np.full(5, 0.2) * dY[6:], np.full(5, 0.2) * dS[6:], level=0.9,
                                                         max_trim_rate=0.25)
        assert got.national.iroas == pytest.approx(got.trimmed["north"].estimate, rel=1e-12)


class TestStrataLevelsUnfit:
    def test_a_one_pair_stratum_is_reported_and_leaves_no_national_return(self):
        labels = ["north"] * 6 + ["tiny"] + ["south"] * 6
        dY, dS, w = _pairs(8, labels)
        with pytest.warns(PangeoStrataWarning, match=r"'tiny'.*at least two pairs.*national"):
            got, _ = _strata(labels, dY, dS, w)
        assert set(got.unfit) == {"tiny"} and "at least two pairs" in got.unfit["tiny"]
        assert set(got.trimmed) == {"north", "south"} and "tiny" not in got.std_error
        assert got.national is None
        assert got.ratio["tiny"].iroas == pytest.approx(dY[6] / dS[6], rel=1e-12)
        assert got.wilcoxon_p["tiny"] is not None

    def test_a_stratum_too_small_for_the_reference_trim_rate_is_reported(self):
        labels = ["north"] * 8 + ["small"] * 3
        with pytest.warns(PangeoStrataWarning, match=r"'small'.*cap"):
            got, _ = _strata(labels, *_pairs(9, labels), trim_rate=0.2, rule="reference")
        assert set(got.unfit) == {"small"} and got.national is None

    def test_a_stratum_whose_spend_did_not_move_is_reported(self):
        labels = ["north"] * 5 + ["flat"] * 4
        dY, dS, w = _pairs(10, labels)
        dS[5:] = 0.0
        with pytest.warns(PangeoStrataWarning, match=r"'flat'.*spend difference is zero"):
            got, _ = _strata(labels, dY, dS, w)
        assert got.spend_share["flat"] == 0.0 and set(got.unfit) == {"flat"}

    def test_no_spend_anywhere_leaves_the_shares_undefined(self):
        labels = ["north"] * 4 + ["south"] * 4
        dY, dS, w = _pairs(11, labels)
        got, _ = _strata(labels, dY, np.zeros_like(dS), w, trimmed_match=False)
        assert all(math.isnan(v) for v in got.spend_share.values())


# --------------------------------------------------------------------------------------------------------------------
# PANGEO end to end: a stratified design, then an experiment whose return differs by region
# --------------------------------------------------------------------------------------------------------------------

_THETAS = {"north": 1.0, "south": 3.0}


def _region(n, arms=("A",), names=("north", "south")):
    return {f"{a}{i}": (names[0] if i < n // 2 else names[1]) for a in arms for i in range(n)}


def _panel(n=32, arms=("A",)):
    d = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=60, seed=3, n_post=8)
    d["spend"] = 10.0 + np.random.default_rng(1).normal(size=len(d))
    units = sorted(d.unit.unique())
    pop = dict(zip(units, np.random.default_rng(2).uniform(1.0, 5.0, len(units))))
    d["pop"] = d.unit.map(pop)
    d["region"] = d.unit.map(_region(n, arms))
    return d


def _cfg(d, **kw):
    cfg = dict(df=d, outcome="sales", arm="arm", unitid="unit", time="time", post_col="post_col",
               max_supergeo_size=1, compute_power=False, display_graphs=False, weight_col="pop")
    cfg.update(kw)
    return cfg


def _fit(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoFewPairsWarning)
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return PANGEO(cfg).fit()


def _experiment(d, thetas=_THETAS, **design):
    """The design on the pre-period, then spend raised in every treated market by a market-specific amount and
    sales by its region's return times that."""
    des = _fit(_cfg(d.copy(), **design))
    treated = sorted(u for u, a in des.assignment.items() if a == "treatment")
    rng = np.random.default_rng(5)
    bump = {u: float(rng.uniform(1.0, 9.0)) for u in sorted(d.unit.unique())}
    region = d.groupby("unit")["region"].first().to_dict()
    post_t = (d.post_col == 1) & d.unit.isin(treated)
    d.loc[post_t, "spend"] += d.loc[post_t, "unit"].map(bump)
    d.loc[post_t, "sales"] += d.loc[post_t, "unit"].map(lambda u: thetas.get(region[u], 2.0) * bump[u])
    return d


@pytest.fixture(scope="module")
def strata_fit():
    d = _experiment(_panel(), strata="region")
    return d, _fit(_cfg(d, strata="region", spend_col="spend", trimmed_match=True))


def _pairs_of(res, s):
    return [p for arm in res.arm_designs for p in res.arm_designs[arm].pairs if p.stratum == s]


class TestPangeoStrata:
    def test_every_stratum_has_a_ratio_and_a_trimmed_match_fit(self, strata_fit):
        _, res = strata_fit
        got = res.effects.strata
        assert isinstance(got, StrataEffects)
        assert got.strata == ["north", "south"]
        for s in got.strata:
            assert got.n_pairs[s] == len(_pairs_of(res, s)) == 8
            assert isinstance(got.trimmed[s], TrimmedMatchFit)
            assert got.trimmed[s].level == pytest.approx(1.0 - res.effects.alpha)
            assert got.ratio[s].level == f"stratum={s}"

    def test_the_returns_planted_in_each_region(self, strata_fit):
        _, res = strata_fit
        got = res.effects.strata
        for s, theta in _THETAS.items():
            assert abs(got.trimmed[s].estimate - theta) < 0.3, s
            assert got.trimmed[s].ci_lower < theta < got.trimmed[s].ci_upper, s
        truth = sum(got.spend_share[s] * theta for s, theta in _THETAS.items())
        assert got.national.ci_lower < truth < got.national.ci_upper
        assert got.national.iroas == pytest.approx(sum(got.spend_share[s] * got.trimmed[s].estimate
                                                       for s in got.strata), rel=1e-12)

    def test_a_stratum_is_the_core_on_its_own_pairs(self, strata_fit):
        """Rebuilt pair by pair from the frame: a stratum fitted on another stratum's pairs, on the program's, or
        with its weights on one contrast and not the other, would differ."""
        d, res = strata_fit
        pre, post = d[d.post_col == 0], d[d.post_col == 1]

        def m(frame, col, units):
            f = frame[frame.unit.isin(units)]
            return (f[col] * f["pop"]).groupby(f.time).sum().div(f["pop"].groupby(f.time).sum()).mean()

        def did(col, t, c):
            return (m(post, col, t) - m(pre, col, t)) - (m(post, col, c) - m(pre, col, c))

        total = sum(float(d.loc[d.unit.isin(p.treatment + p.control)].groupby("unit")["pop"].first().sum())
                    * did("spend", p.treatment, p.control) for s in _THETAS for p in _pairs_of(res, s))
        for s in _THETAS:
            dY, dS, w = [], [], []
            for p in _pairs_of(res, s):
                dY.append(did("sales", p.treatment, p.control))
                dS.append(did("spend", p.treatment, p.control))
                w.append(float(d.loc[d.unit.isin(p.treatment + p.control)].groupby("unit")["pop"].first().sum()))
            dY, dS, w = (np.asarray(v, float) for v in (dY, dS, w))
            wn = w / w.sum()
            want = fit_trimmed_match(wn * dY, wn * dS, level=1.0 - res.effects.alpha)
            got = res.effects.strata.trimmed[s]
            assert len(set(w)) > 1
            assert got.estimate == pytest.approx(want.estimate, rel=1e-9)
            assert (got.ci_lower, got.ci_upper) == pytest.approx((want.ci_lower, want.ci_upper), rel=1e-8)
            assert res.effects.strata.ratio[s].iroas == pytest.approx((wn @ dY) / (wn @ dS), rel=1e-9)
            assert res.effects.strata.spend_share[s] == pytest.approx((w @ dS) / total, rel=1e-9)

    def test_the_shares_give_back_the_program_ratio(self, strata_fit):
        _, res = strata_fit
        got = res.effects.strata
        assert sum(got.spend_share[s] * got.ratio[s].iroas for s in got.strata) == pytest.approx(
            res.effects.ratio["program"].iroas, rel=1e-10)

    def test_each_region_rejects_the_pooled_return(self, strata_fit):
        _, res = strata_fit
        assert max(res.effects.strata.wilcoxon_p.values()) < 0.05
        assert abs(res.effects.trimmed["program"].estimate - 2.0) < 0.5

    def test_the_summary_has_a_row_per_stratum(self, strata_fit):
        _, res = strata_fit
        got = res.effects.strata
        t = got.summary()
        assert list(t.index) == ["north", "south"] and t.index.name == "stratum"
        assert {"spend_share", "n_pairs", "ratio_iroas", "ratio_ci_lower", "ratio_ci_upper", "iroas", "ci_lower",
                "ci_upper", "std_error", "df", "wilcoxon_p_pooled"} <= set(t.columns)
        assert t.loc["south", "iroas"] == got.trimmed["south"].estimate
        assert t.loc["north", "df"] == stratum_df(got.trimmed["north"])
        assert t.loc["north", "wilcoxon_p_pooled"] == got.wilcoxon_p["north"]

    def test_the_trim_settings_reach_every_stratum(self, strata_fit):
        d, _ = strata_fit
        got = _fit(_cfg(d, strata="region", spend_col="spend", trimmed_match=True, trim_rate=0.125,
                        max_trim_rate=0.2, trim_rule="reference", power_alpha=0.2)).effects.strata
        for fit in got.trimmed.values():
            assert (fit.rule, fit.trim_rate, fit.max_trim_rate, fit.data_driven) == ("reference", 0.125, 0.2, False)
            assert fit.level == pytest.approx(0.8)
        assert got.national.level == pytest.approx(0.8)


class TestPangeoStrataEdges:
    def test_an_unstratified_design_has_no_strata(self, strata_fit):
        d, _ = strata_fit
        res = _fit(_cfg(d, spend_col="spend", trimmed_match=True))
        assert res.effects.strata is None and set(res.effects.trimmed) == {"program", "A"}

    def test_without_spend_there_are_no_strata(self, strata_fit):
        d, _ = strata_fit
        assert _fit(_cfg(d, strata="region")).effects.strata is None

    def test_spend_without_trimmed_match_gives_the_ratio_per_stratum(self, strata_fit):
        d, res = strata_fit
        got = _fit(_cfg(d, strata="region", spend_col="spend")).effects.strata
        assert set(got.ratio) == {"north", "south"} and got.national is None and got.trimmed == {}
        for s in got.strata:
            assert got.ratio[s].iroas == res.effects.strata.ratio[s].iroas

    def test_a_region_pools_every_arm(self):
        d = _experiment(_panel(n=16, arms=("A", "B")), strata="region")
        res = _fit(_cfg(d, strata="region", spend_col="spend", trimmed_match=True))
        got = res.effects.strata
        assert got.strata == ["north", "south"]
        for s in got.strata:
            arms = {arm for arm in res.arm_designs for p in res.arm_designs[arm].pairs if p.stratum == s}
            assert arms == {"A", "B"} and got.n_pairs[s] == len(_pairs_of(res, s)) == 8

    def test_nested_strata_are_keyed_by_their_tuple(self):
        d = _panel(n=32)
        d["state"] = d.unit.map({f"A{i}": f"S{i // 8}" for i in range(32)})
        d = _experiment(d, strata=["region", "state"])
        got = _fit(_cfg(d, strata=["region", "state"], spend_col="spend", trimmed_match=True)).effects.strata
        assert sorted(got.strata) == [("north", "S0"), ("north", "S1"), ("south", "S2"), ("south", "S3")]
        assert all(got.n_pairs[s] == 4 for s in got.strata) and got.national is not None
        t = got.summary()
        assert not isinstance(t.index, pd.MultiIndex) and t.index.tolist() == got.strata

    def test_a_one_pair_region_is_reported_with_a_warning(self):
        d = _panel(n=18)
        d["region"] = d.unit.map({f"A{i}": ("tiny" if i >= 16 else "north" if i < 8 else "south")
                                  for i in range(18)})
        d = _experiment(d, strata="region")
        with pytest.warns(PangeoStrataWarning, match="'tiny'"):
            res = PANGEO(_cfg(d, strata="region", spend_col="spend", trimmed_match=True)).fit()
        got = res.effects.strata
        assert set(got.unfit) == {"tiny"} and got.national is None and got.n_pairs["tiny"] == 1
        assert not got.ratio["tiny"].bounded

