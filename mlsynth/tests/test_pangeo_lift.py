"""PANGEO's lift in percent (PANGEO_ROADMAP.md, phase 6b, the follow-up to the strata analysis).

Every PANGEO contrast is a within-pair difference-in-differences. Under it, the treated half of pair k has the
counterfactual post-period mean

    c_k = mean YC_post + mean YT_pre - mean YC_pre,

its own pre-period level moved by the control half's change, and the response contrast is d_k = mean YT_post - c_k.
If treatment multiplies the treated half's post-period outcome by phi = 1 + lift, then

    d_k - (phi - 1) c_k = phi d0_k,

with d0_k the contrast the pair would have shown untreated, which the coin negates. So the lift enters every analysis
the iROAS has, with c_k in the place of the spend contrast: the ratio sum wn d / sum wn c with its sign-flip set,
Trimmed Match on (wn d, wn c), and the strata weighted by their share of the counterfactual response.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import effects
from mlsynth.utils.pangeo_helpers.effects import LiftInference
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.strata_effects import (
    NationalLift,
    StrataLift,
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

_PROPS = dict(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _signs(K):
    return np.array(list(itertools.product((1.0, -1.0), repeat=K)))


def _rec(t_pre, t_post, c_pre, c_post, weight=1.0):
    return {"YT_pre": np.asarray(t_pre, float), "YT_post": np.asarray(t_post, float),
            "YC_pre": np.asarray(c_pre, float), "YC_post": np.asarray(c_post, float), "weight": float(weight)}


@st.composite
def _halves(draw):
    """Two halves' untreated pre- and post-period paths."""
    n_pre, n_post = draw(st.integers(1, 6)), draw(st.integers(1, 6))
    f = st.floats(0.5, 200.0)
    a = [np.array(draw(st.lists(f, min_size=n, max_size=n))) for n in (n_pre, n_post)]
    b = [np.array(draw(st.lists(f, min_size=n, max_size=n))) for n in (n_pre, n_post)]
    return a, b


# --------------------------------------------------------------------------------------------------------------------
# The counterfactual response of a pair's treated half
# --------------------------------------------------------------------------------------------------------------------

class TestCounterfactual:
    def test_a_hand_example(self):
        """Treated pre mean 11, control pre mean 5 and post mean 8: c = 8 + 11 - 5 = 14, and d = 17 - 14 = 3."""
        rec = _rec([10, 12], [15, 17, 19], [4, 6], [8, 8, 8])
        d, _ = effects._pair_did_contrasts([rec])
        assert effects._counterfactual_responses([rec]).tolist() == [14.0]
        assert d.tolist() == [3.0]

    @settings(**_PROPS)
    @given(_halves())
    def test_the_contrast_and_the_counterfactual_add_to_the_treated_post_mean(self, h):
        """d_k is computed on its own; c_k = mean YT_post - d_k holds only for the difference-in-differences form."""
        (tp, tq), (cp, cq) = h
        rec = _rec(tp, tq, cp, cq)
        d, _ = effects._pair_did_contrasts([rec])
        c = effects._counterfactual_responses([rec])
        assert d[0] + c[0] == pytest.approx(tq.mean(), rel=1e-12, abs=1e-12)

    def test_one_value_per_pair_in_pair_order(self):
        recs = [_rec([1.0], [2.0], [1.0], [1.0]), _rec([5.0], [9.0], [2.0], [3.0])]
        assert effects._counterfactual_responses(recs).tolist() == [1.0, 6.0]

    @settings(**_PROPS)
    @given(_halves(), st.floats(0.2, 3.0))
    def test_a_multiplicative_effect_leaves_a_residual_the_coin_negates(self, h, phi):
        """With half a treated, d - (phi - 1) c = phi d0; with half b treated it is -phi d0. This is what makes the
        sign-flip test and Trimmed Match valid for the lift."""
        (ap, aq), (bp, bq) = h

        def resid(t, c):
            rec = _rec(t[0], phi * t[1], c[0], c[1])
            d, _ = effects._pair_did_contrasts([rec])
            return d[0] - (phi - 1.0) * effects._counterfactual_responses([rec])[0]

        tol = 1e-12 * 4.0 * phi * max(np.abs(np.concatenate([ap, aq, bp, bq])).max(), 1.0) * 10
        d0 = (aq.mean() - ap.mean()) - (bq.mean() - bp.mean())
        assert resid((ap, aq), (bp, bq)) == pytest.approx(phi * d0, abs=tol)
        assert resid((bp, bq), (ap, aq)) == pytest.approx(-phi * d0, abs=tol)


# --------------------------------------------------------------------------------------------------------------------
# The lift and its sign-flip set at one level
# --------------------------------------------------------------------------------------------------------------------

def _case(seed, K, lift=0.1, noise=1.0):
    rng = np.random.default_rng(seed)
    w = rng.gamma(1.0, 1.0, K) + 0.1
    c = 50.0 + 10.0 * rng.normal(size=K)
    d = lift * c + noise * rng.normal(size=K)
    return d, c, w / w.sum()


def _lift(d, c, w, signs, alpha, level="program", exact=True):
    return effects._lift_inference(level, d, c, w, signs, alpha, exact=exact)


class TestLiftInference:
    def test_the_lift_is_incremental_over_counterfactual_response(self):
        d, c, w = _case(0, 6)
        r = _lift(d, c, w, _signs(6), 0.1)
        assert isinstance(r, LiftInference) and r.level == "program"
        assert r.incremental_response == pytest.approx(w @ d, rel=1e-12)
        assert r.counterfactual_response == pytest.approx(w @ c, rel=1e-12)
        assert r.lift == pytest.approx((w @ d) / (w @ c), rel=1e-12)
        assert r.ci_lower <= r.lift <= r.ci_upper and r.bounded
        assert r.n_perm == 64 and r.exact

    @settings(**_PROPS)
    @given(seed=st.integers(0, 10_000), K=st.integers(1, 8), alpha=st.sampled_from([0.05, 0.1, 0.2]),
           lift=st.sampled_from([-0.2, 0.0, 0.05, 0.5]), noise=st.sampled_from([0.3, 3.0, 30.0]))
    def test_it_is_the_ratio_test_with_the_counterfactual_in_the_place_of_spend(self, seed, K, alpha, lift, noise):
        d, c, w = _case(seed, K, lift=lift, noise=noise)
        s = _signs(K)
        r = _lift(d, c, w, s, alpha, level="B", exact=False)
        q = effects._ratio_inference("B", d, c, w, s, alpha, exact=False)
        np.testing.assert_equal(
            (r.level, r.lift, r.incremental_response, r.counterfactual_response, r.ci_lower, r.ci_upper, r.bounded,
             r.is_interval, r.p_value, r.n_perm, r.exact),
            (q.level, q.iroas, q.incremental_response, q.incremental_spend, q.ci_lower, q.ci_upper, q.bounded,
             q.is_interval, q.p_value, q.n_perm, q.exact))
        np.testing.assert_array_equal(r.breakpoints, q.breakpoints)

    @settings(**_PROPS)
    @given(seed=st.integers(0, 10_000), K=st.integers(2, 8), a=st.floats(1e-3, 1e4))
    def test_the_lift_does_not_depend_on_the_outcome_units(self, seed, K, a):
        d, c, w = _case(seed, K)
        s = _signs(K)
        x, y = _lift(d, c, w, s, 0.1), _lift(a * d, a * c, w, s, 0.1)
        assert y.lift == pytest.approx(x.lift, rel=1e-9)
        for u, v in ((x.ci_lower, y.ci_lower), (x.ci_upper, y.ci_upper)):
            assert v == u if not np.isfinite(u) else v == pytest.approx(u, rel=1e-7, abs=1e-12)
        assert (x.bounded, x.is_interval, x.p_value) == (y.bounded, y.is_interval, y.p_value)

    @settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(seed=st.integers(0, 10_000), K=st.integers(3, 7), phi=st.floats(0.5, 2.0),
           alpha=st.sampled_from([0.1, 0.2]))
    def test_over_every_coin_outcome_the_true_lift_is_rejected_at_most_alpha(self, seed, K, phi, alpha):
        """Each pair has two halves with their own untreated paths; the coin picks the treated one, whose post-period
        outcome treatment multiplies by phi. Over every coin outcome the set built from the pairs' contrasts misses
        phi - 1 at most alpha of the time."""
        rng = np.random.default_rng(seed)
        halves = [[(rng.uniform(5, 50) + rng.normal(size=4), rng.uniform(5, 50) + rng.normal(size=3))
                   for _ in range(2)] for _ in range(K)]
        weights = rng.gamma(1.0, 1.0, K) + 0.1
        s = _signs(K)
        missed = 0
        for coins in s:
            recs = []
            for (a, b), coin, wk in zip(halves, coins, weights):
                t, c = (a, b) if coin > 0 else (b, a)
                recs.append(_rec(t[0], phi * t[1], c[0], c[1], wk))
            d, w = effects._pair_did_contrasts(recs)
            r = _lift(d, effects._counterfactual_responses(recs), w / w.sum(), s, alpha)
            missed += not (r.ci_lower <= phi - 1.0 <= r.ci_upper)
        assert missed / len(s) <= alpha + 1e-12

    @pytest.mark.parametrize("K", [1, 2, 3, 4])
    def test_too_few_pairs_for_the_level_give_the_whole_line(self, K):
        d, c, w = _case(1, K)
        r = _lift(d, c, w, _signs(K), 0.05)
        assert math.isfinite(r.lift)
        assert r.ci_lower == -np.inf and r.ci_upper == np.inf and not r.bounded

    def test_no_counterfactual_response_gives_no_lift(self):
        d, c, w = _case(2, 6)
        c = c - (w @ c)                                  # weighted counterfactual exactly zero
        r = _lift(d, c, w, _signs(6), 0.1)
        assert np.isnan(r.lift) and not r.bounded

    def test_many_pairs_draw_the_patterns_with_the_observed_assignment_among_them(self):
        K = 18
        d, c, w = _case(4, K, lift=0.5)
        signs, exact = effects._patterns_with_identity(K, rng=np.random.default_rng(0))
        r = _lift(d, c, w, signs, 0.05, exact=exact)
        assert not r.exact and r.n_perm == 20_000 and r.p_value >= 1.0 / r.n_perm
        assert r.ci_lower <= r.lift <= r.ci_upper

    def test_trimmed_match_on_the_lift_names_the_lift_and_the_level_when_it_fails(self):
        with pytest.raises(MlsynthDataError, match=r"lift at level 'B'.*at least two pairs"):
            effects._trimmed_inference("B", np.array([1.0]), np.array([10.0]), np.array([1.0]), 0.1, trim_rate=None,
                                       max_trim_rate=0.25, rule="paper", lift=True)

    def test_trimmed_match_on_the_return_keeps_its_message(self):
        with pytest.raises(MlsynthDataError, match=r"^Trimmed Match at level 'B'.*at least two pairs"):
            effects._trimmed_inference("B", np.array([1.0]), np.array([10.0]), np.array([1.0]), 0.1, trim_rate=None,
                                       max_trim_rate=0.25, rule="paper")


# --------------------------------------------------------------------------------------------------------------------
# The lift per stratum, and the national lift built from the strata
# --------------------------------------------------------------------------------------------------------------------

def _pairs(seed, labels, lifts=None):
    """Per pair: response contrast, counterfactual response and weight; stratum r's pairs lift by lifts[r]."""
    rng = np.random.default_rng(seed)
    k = len(labels)
    lift = np.array([(lifts or {}).get(s, 0.1) for s in labels])
    c = 40.0 + 8.0 * rng.normal(size=k)
    d = lift * c + rng.normal(size=k)
    w = rng.gamma(1.0, 1.0, k) + 0.1
    return d, c, w


def _strata(labels, d, c, w, alpha=0.1, *, trimmed_match=True, trim_rate=None, max_trim_rate=0.25, rule="paper",
            seed=2):
    wn = w / w.sum()
    pooled = (effects._trimmed_inference("program", d, c, wn, alpha, trim_rate=trim_rate,
                                         max_trim_rate=max_trim_rate, rule=rule, lift=True)
              if trimmed_match else None)
    return effects._strata_lift(labels, d, c, w, alpha, rng=np.random.default_rng(seed), pooled=pooled,
                                trim_rate=trim_rate, max_trim_rate=max_trim_rate, rule=rule), pooled


@st.composite
def _labelled(draw, min_per=3):
    sizes = draw(st.lists(st.integers(min_per, 9), min_size=1, max_size=3))
    labels = [s for s, n in zip(("north", "south", "west"), sizes) for _ in range(n)]
    order = draw(st.permutations(range(len(labels))))
    return [labels[i] for i in order], draw(st.integers(0, 10_000))


def _index(labels, s):
    return np.array([k for k, lab in enumerate(labels) if lab == s])


class TestStrataLift:
    @settings(**_PROPS)
    @given(_labelled(min_per=1))
    def test_the_shares_add_the_strata_lifts_up_to_the_program_lift(self, case):
        labels, seed = case
        d, c, w = _pairs(seed, labels)
        got, _ = _strata(labels, d, c, w, trimmed_match=False)
        assert isinstance(got, StrataLift)
        assert sum(got.response_share.values()) == pytest.approx(1.0, rel=1e-12)
        national = sum(got.response_share[s] * got.ratio[s].lift for s in got.strata)
        assert national == pytest.approx((w @ d) / (w @ c), rel=1e-10)

    @settings(**_PROPS)
    @given(_labelled())
    def test_each_stratum_is_the_core_on_its_own_pairs(self, case):
        labels, seed = case
        d, c, w = _pairs(seed, labels)
        got, pooled = _strata(labels, d, c, w)
        assert got.strata == list(dict.fromkeys(labels))
        for s in got.strata:
            k = _index(labels, s)
            ws = w[k] / w[k].sum()
            assert got.n_pairs[s] == k.size
            assert got.response_share[s] == pytest.approx((w[k] @ c[k]) / (w @ c), rel=1e-12)
            assert got.trimmed[s] == fit_trimmed_match(ws * d[k], ws * c[k], level=0.9, max_trim_rate=0.25)
            assert isinstance(got.ratio[s], LiftInference)
            assert got.ratio[s].lift == pytest.approx((ws @ d[k]) / (ws @ c[k]), rel=1e-12)
            assert got.ratio[s].counterfactual_response == pytest.approx(ws @ c[k], rel=1e-12)
            assert got.ratio[s].level == f"stratum={s}"
            assert got.std_error[s] == stratum_std_error(got.trimmed[s])
            assert got.wilcoxon_p[s] == _wilcoxon(ws * d[k] - pooled.estimate * ws * c[k])

    @settings(**_PROPS)
    @given(_labelled())
    def test_the_national_lift_combines_the_strata(self, case):
        labels, seed = case
        d, c, w = _pairs(seed, labels)
        got, _ = _strata(labels, d, c, w)
        want = combine_strata([got.response_share[s] for s in got.strata],
                              [got.trimmed[s].estimate for s in got.strata],
                              [got.std_error[s] for s in got.strata],
                              [stratum_df(got.trimmed[s]) for s in got.strata], 0.9)
        assert isinstance(got.national, NationalLift)
        np.testing.assert_equal((got.national.lift, got.national.std_error, got.national.df, got.national.ci_lower,
                                 got.national.ci_upper, got.national.level),
                                (want.iroas, want.std_error, want.df, want.ci_lower, want.ci_upper, want.level))
        assert got.unfit == {}

    def test_a_stratum_off_the_pooled_lift_is_flagged(self):
        """Lifts of 5% and 30% in two strata of 9 pairs: at the pooled lift every residual of a stratum sits on one
        side, and the signed-rank test rejects symmetry in both. At one common lift it does not."""
        labels = ["north"] * 9 + ["south"] * 9
        got, pooled = _strata(labels, *_pairs(4, labels, {"north": 0.05, "south": 0.30}))
        assert 0.1 < pooled.estimate < 0.25
        assert max(got.wilcoxon_p.values()) < 0.01
        assert abs(got.trimmed["north"].estimate - 0.05) < 0.03 and abs(got.trimmed["south"].estimate - 0.30) < 0.03
        same, _ = _strata(labels, *_pairs(4, labels))
        assert min(same.wilcoxon_p.values()) > 0.05

    def test_without_trimmed_match_only_the_ratio(self):
        labels = ["north"] * 4 + ["south"] * 4
        got, _ = _strata(labels, *_pairs(5, labels), trimmed_match=False)
        assert set(got.ratio) == {"north", "south"}
        assert got.trimmed == {} and got.std_error == {} and got.wilcoxon_p == {} and got.unfit == {}
        assert got.national is None

    def test_a_one_pair_stratum_is_reported_and_leaves_no_national_lift(self):
        labels = ["north"] * 6 + ["tiny"] + ["south"] * 6
        d, c, w = _pairs(8, labels)
        with pytest.warns(PangeoStrataWarning, match=r"'tiny'.*lift.*at least two pairs.*national lift"):
            got, _ = _strata(labels, d, c, w)
        assert set(got.unfit) == {"tiny"} and "at least two pairs" in got.unfit["tiny"]
        assert set(got.trimmed) == {"north", "south"} and got.national is None
        assert got.ratio["tiny"].lift == pytest.approx(d[6] / c[6], rel=1e-12)

    def test_the_summary_is_in_percent(self):
        labels = ["north"] * 6 + ["south"] * 6
        got, _ = _strata(labels, *_pairs(9, labels))
        t = got.summary()
        assert list(t.index) == ["north", "south"] and t.index.name == "stratum"
        assert {"response_share", "n_pairs", "ratio_lift_pct", "ratio_ci_lower_pct", "ratio_ci_upper_pct",
                "lift_pct", "ci_lower_pct", "ci_upper_pct", "std_error_pct", "df",
                "wilcoxon_p_pooled"} <= set(t.columns)
        f = got.trimmed["south"]
        assert t.loc["south", "lift_pct"] == pytest.approx(100.0 * f.estimate, rel=1e-15)
        assert (t.loc["south", "ci_lower_pct"], t.loc["south", "ci_upper_pct"]) == pytest.approx(
            (100.0 * f.ci_lower, 100.0 * f.ci_upper), rel=1e-15)
        assert t.loc["north", "ratio_lift_pct"] == pytest.approx(100.0 * got.ratio["north"].lift, rel=1e-15)
        assert t.loc["north", "std_error_pct"] == pytest.approx(100.0 * got.std_error["north"], rel=1e-15)
        assert t.loc["north", "response_share"] == got.response_share["north"]
        assert t.loc["north", "df"] == stratum_df(got.trimmed["north"])


# --------------------------------------------------------------------------------------------------------------------
# PANGEO end to end: a design, then an experiment whose effect multiplies the treated markets' sales
# --------------------------------------------------------------------------------------------------------------------

_PHI = 1.10
#: One treated market's post-period sales are raised by this much per period on top of the lift: the pair it sits in
#: is an outlier.
_SHOCK = 8.0


def _paired_panel():
    d = make_seasonal_sales_panel(units_per_arm=16, arms=("A", "B"), T=104, seed=1, n_post=8)
    d["spend"] = 10.0 + np.random.default_rng(1).normal(size=len(d))
    pop = {u: float(v) for u, v in zip(sorted(d.unit.unique()), np.random.default_rng(2).uniform(1.0, 5.0, 32))}
    d["pop"] = d.unit.map(pop)
    return d


def _cfg(d, **kw):
    cfg = dict(df=d, outcome="sales", arm="arm", unitid="unit", time="time", post_col="post_col",
               max_supergeo_size=2, compute_power=False, display_graphs=False, weight_col="pop")
    cfg.update(kw)
    return cfg


def _fit(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoFewPairsWarning)
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return PANGEO(cfg).fit()


def _multiply(d, treated, phi):
    post_t = (d.post_col == 1) & d.unit.isin(treated)
    d.loc[post_t, "sales"] *= d.loc[post_t, "unit"].map(phi) if isinstance(phi, pd.Series) else phi
    return d


@pytest.fixture(scope="module")
def lift_fits():
    """A design, then the experiment it planned: every treated market's post-period sales multiplied by _PHI. The
    clean fit has nothing else; the shocked one also raises one treated market's sales by _SHOCK. No spend."""
    d = _paired_panel()
    des = _fit(_cfg(d.copy()))
    treated = sorted(u for u, a in des.assignment.items() if a == "treatment")
    clean = _multiply(d.copy(), treated, _PHI)
    shocked = clean.copy()
    shocked.loc[(shocked.post_col == 1) & (shocked.unit == treated[0]), "sales"] += _SHOCK
    return (clean, _fit(_cfg(clean, trimmed_match=True)), shocked, _fit(_cfg(shocked, trimmed_match=True)),
            treated[0])


def _program_pairs(res):
    return [p for arm in res.arm_designs for p in res.arm_designs[arm].pairs]


def _rebuilt(d, res):
    """Per program pair, rebuilt from the frame: response contrast, counterfactual response, weight."""
    pre, post = d[d.post_col == 0], d[d.post_col == 1]

    def m(frame, units):
        f = frame[frame.unit.isin(units)]
        return (f["sales"] * f["pop"]).groupby(f.time).sum().div(f["pop"].groupby(f.time).sum()).mean()

    dd, cc, ww = [], [], []
    for p in _program_pairs(res):
        t, c = list(p.treatment), list(p.control)
        cf = m(post, c) + m(pre, t) - m(pre, c)
        dd.append(m(post, t) - cf)
        cc.append(cf)
        ww.append(float(d.loc[d.unit.isin(t + c)].groupby("unit")["pop"].first().sum()))
    return np.asarray(dd), np.asarray(cc), np.asarray(ww)


class TestPangeoLift:
    def test_every_level_reports_the_lift(self, lift_fits):
        _, res, _, _, _ = lift_fits
        e = res.effects
        assert set(e.lift) == {"program"} | {str(a) for a in res.arm_designs}
        for key, r in e.lift.items():
            assert isinstance(r, LiftInference) and r.level == key
            assert r.ci_lower <= r.lift <= r.ci_upper

    def test_the_planted_lift(self, lift_fits):
        _, res, _, _, _ = lift_fits
        r = res.effects.lift["program"]
        assert abs(r.lift - (_PHI - 1.0)) < 0.03
        assert r.ci_lower < _PHI - 1.0 < r.ci_upper and r.p_value < 0.05
        assert r.ci_lower > 0.0

    def test_the_program_level_is_the_core_on_its_pairs(self, lift_fits):
        """Rebuilt pair by pair from the frame, population-weighted, so a program level that took the control half's
        post mean, or the treated half's, as the counterfactual would differ."""
        clean, res, _, _, _ = lift_fits
        d, c, w = _rebuilt(clean, res)
        wn = w / w.sum()
        got = res.effects.lift["program"]
        assert len(set(w)) > 1
        assert got.lift == pytest.approx((wn @ d) / (wn @ c), rel=1e-9)
        assert got.counterfactual_response == pytest.approx(wn @ c, rel=1e-9)
        assert got.incremental_response == pytest.approx(wn @ d, rel=1e-9)
        want = fit_trimmed_match(wn * d, wn * c, level=1.0 - res.effects.alpha)
        tm = res.effects.trimmed_lift["program"]
        assert tm.estimate == pytest.approx(want.estimate, rel=1e-9)
        assert (tm.ci_lower, tm.ci_upper) == pytest.approx((want.ci_lower, want.ci_upper), rel=1e-8)
        if w.size <= 14:
            signs, _ = effects._patterns_with_identity(w.size, rng=np.random.default_rng(0))
            want = effects._lift_inference("program", d, c, wn, signs, res.effects.alpha)
            assert (got.ci_lower, got.ci_upper, got.p_value) == pytest.approx(
                (want.ci_lower, want.ci_upper, want.p_value), rel=1e-8)

    def test_every_level_gets_a_trimmed_match_fit_on_the_lift(self, lift_fits):
        _, res, _, _, _ = lift_fits
        e = res.effects
        assert set(e.trimmed_lift) == set(e.lift)
        for key, fit in e.trimmed_lift.items():
            assert isinstance(fit, TrimmedMatchFit)
            assert fit.ci_lower <= fit.estimate <= fit.ci_upper
            assert fit.level == pytest.approx(1.0 - e.alpha)
            assert fit.candidates[0].trimmed_per_side == 0
            assert fit.candidates[0].estimate == pytest.approx(e.lift[key].lift, rel=1e-12)

    def test_the_outlying_pair_is_trimmed_and_the_ratio_is_not(self, lift_fits):
        _, _, _, res, shocked = lift_fits
        fit, ratio = res.effects.trimmed_lift["program"], res.effects.lift["program"]
        k = next(i for i, p in enumerate(_program_pairs(res)) if shocked in p.treatment)
        assert fit.trimmed_per_side >= 1 and k in fit.trimmed_pairs
        assert abs(fit.estimate - (_PHI - 1.0)) < 0.03 < abs(ratio.lift - (_PHI - 1.0))

    def test_without_spend_there_is_no_return_on_spend(self, lift_fits):
        _, res, _, _, _ = lift_fits
        e = res.effects
        assert e.ratio == {} and e.trimmed == {} and e.strata is None and e.strata_lift is None

    def test_without_trimmed_match_only_the_ratio(self, lift_fits):
        clean, res, _, _, _ = lift_fits
        e = _fit(_cfg(clean)).effects
        assert e.trimmed_lift == {} and e.trimmed_lift_summary().empty
        assert e.lift["program"].lift == res.effects.lift["program"].lift

    def test_with_spend_both_are_reported(self, lift_fits):
        clean, res, _, _, _ = lift_fits
        e = _fit(_cfg(clean, spend_col="spend", trimmed_match=True)).effects
        assert set(e.trimmed) == set(e.trimmed_lift) == set(e.ratio) == set(e.lift)
        assert e.trimmed_lift["program"] == res.effects.trimmed_lift["program"]
        assert e.lift["program"].lift == res.effects.lift["program"].lift

    def test_the_trim_settings_reach_every_lift_level(self, lift_fits):
        clean, res, _, _, _ = lift_fits
        got = _fit(_cfg(clean, trimmed_match=True, trim_rate=0.1, max_trim_rate=0.2, trim_rule="reference",
                        power_alpha=0.2)).effects
        assert set(got.trimmed_lift) == set(res.effects.trimmed_lift)
        for fit in got.trimmed_lift.values():
            assert (fit.rule, fit.trim_rate, fit.max_trim_rate, fit.data_driven) == ("reference", 0.1, 0.2, False)
            assert fit.level == pytest.approx(0.8)

    def test_the_summaries_are_in_percent(self, lift_fits):
        _, res, _, _, _ = lift_fits
        e = res.effects
        levels = ["program"] + [str(a) for a in res.arm_designs]
        t = e.lift_summary()
        assert list(t.index) == levels and t.index.name == "level"
        assert {"lift_pct", "ci_lower_pct", "ci_upper_pct", "incremental_response", "counterfactual_response",
                "bounded", "is_interval", "p_value", "n_perm"} <= set(t.columns)
        r = e.lift["A"]
        assert t.loc["A", "lift_pct"] == pytest.approx(100.0 * r.lift, rel=1e-15)
        assert (t.loc["A", "ci_lower_pct"], t.loc["A", "ci_upper_pct"]) == pytest.approx(
            (100.0 * r.ci_lower, 100.0 * r.ci_upper), rel=1e-15)
        assert t.loc["A", "counterfactual_response"] == r.counterfactual_response
        u = e.trimmed_lift_summary()
        assert list(u.index) == levels and u.index.name == "level"
        assert {"lift_pct", "ci_lower_pct", "ci_upper_pct", "level_conf", "trim_rate", "trimmed_per_side",
                "n_pairs", "wilcoxon_p"} <= set(u.columns)
        f = e.trimmed_lift["program"]
        assert u.loc["program", "lift_pct"] == pytest.approx(100.0 * f.estimate, rel=1e-15)
        assert u.loc["program", "trimmed_per_side"] == f.trimmed_per_side


class TestPangeoLiftConfig:
    def test_trimmed_match_needs_the_post_period(self):
        d = _paired_panel()
        with pytest.raises(MlsynthConfigError, match="trimmed_match needs post_col"):
            PANGEO(_cfg(d[d.post_col == 0].drop(columns="post_col"), post_col=None, trimmed_match=True))

    @pytest.mark.parametrize("kw", [dict(trim_rate=0.1), dict(max_trim_rate=0.3), dict(trim_rule="reference")])
    def test_trim_settings_still_need_trimmed_match(self, kw):
        with pytest.raises(MlsynthConfigError, match="need trimmed_match"):
            PANGEO(_cfg(_paired_panel(), **kw))

    def test_trimmed_match_without_spend_is_accepted(self):
        PANGEO(_cfg(_paired_panel(), trimmed_match=True))


# --------------------------------------------------------------------------------------------------------------------
# A stratified design: the lift per region and nationally, with no spend at all
# --------------------------------------------------------------------------------------------------------------------

_LIFTS = {"north": 0.05, "south": 0.20}


def _region_panel(n=32):
    """A stationary common factor: on the default random-walk factor single-market pairs leave placebo lifts of 4 to
    7% per region, which would hide the planted ones."""
    d = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=104, seed=1, n_post=8, factor="ar1")
    units = sorted(d.unit.unique())
    d["pop"] = d.unit.map(dict(zip(units, np.random.default_rng(2).uniform(1.0, 5.0, len(units)))))
    d["region"] = d.unit.map({f"A{i}": ("north" if i < n // 2 else "south") for i in range(n)})
    return d


@pytest.fixture(scope="module")
def strata_fit():
    d = _region_panel()
    des = _fit(_cfg(d.copy(), strata="region", max_supergeo_size=1))
    treated = sorted(u for u, a in des.assignment.items() if a == "treatment")
    phi = d.groupby("unit")["region"].first().map(lambda r: 1.0 + _LIFTS[r])
    d = _multiply(d, treated, phi)
    return d, _fit(_cfg(d, strata="region", max_supergeo_size=1, trimmed_match=True))


class TestPangeoStrataLift:
    def test_every_region_has_a_lift(self, strata_fit):
        _, res = strata_fit
        got = res.effects.strata_lift
        assert isinstance(got, StrataLift) and res.effects.strata is None
        assert got.strata == ["north", "south"]
        for s, lift in _LIFTS.items():
            assert got.n_pairs[s] == 8
            assert got.ratio[s].level == f"stratum={s}"
            assert abs(got.trimmed[s].estimate - lift) < 4.0 * got.std_error[s], s

    def test_the_national_lift(self, strata_fit):
        _, res = strata_fit
        got = res.effects.strata_lift
        truth = sum(got.response_share[s] * lift for s, lift in _LIFTS.items())
        assert abs(got.national.lift - truth) < 4.0 * got.national.std_error
        assert got.national.ci_lower > 0.0
        assert got.national.lift == pytest.approx(sum(got.response_share[s] * got.trimmed[s].estimate
                                                      for s in got.strata), rel=1e-12)

    def test_the_shares_give_back_the_program_lift(self, strata_fit):
        _, res = strata_fit
        got = res.effects.strata_lift
        assert sum(got.response_share[s] * got.ratio[s].lift for s in got.strata) == pytest.approx(
            res.effects.lift["program"].lift, rel=1e-10)

    def test_a_region_is_the_core_on_its_own_pairs(self, strata_fit):
        d, res = strata_fit
        dd, cc, ww = _rebuilt(d, res)
        labels = [p.stratum for p in _program_pairs(res)]
        for s in _LIFTS:
            k = np.array([i for i, lab in enumerate(labels) if lab == s])
            ws = ww[k] / ww[k].sum()
            want = fit_trimmed_match(ws * dd[k], ws * cc[k], level=1.0 - res.effects.alpha)
            got = res.effects.strata_lift.trimmed[s]
            assert got.estimate == pytest.approx(want.estimate, rel=1e-9)
            assert (got.ci_lower, got.ci_upper) == pytest.approx((want.ci_lower, want.ci_upper), rel=1e-8)
            assert res.effects.strata_lift.response_share[s] == pytest.approx((ww[k] @ cc[k]) / (ww @ cc), rel=1e-9)

    def test_an_unstratified_design_has_no_strata_lift(self, strata_fit):
        d, _ = strata_fit
        assert _fit(_cfg(d, max_supergeo_size=1)).effects.strata_lift is None
