"""PANGEO's spend balance: how the treated halves' spend over the design window varies with the coins.

Given ``spend_col``, the design reads each market's spend summed over the pre-period rows. Pair k's halves spend
S_k+ and S_k-; each pair's fair coin treats one of them, so the treated halves' spend is B0 + sum_k A_k g_k / 2, with
B0 = sum_k (S_k+ + S_k-) / 2, g_k = S_k+ - S_k- and A_k = +-1 independent. Over the coins its mean is half the
designed markets' spend, its range is [sum_k min(S_k+, S_k-), sum_k max(S_k+, S_k-)] and its standard deviation is
sqrt(sum_k g_k^2) / 2. A go-dark test cuts the treated markets' whole spend, so this is the cut's base, and a cut
that varies with the coins breaks the supergeo paper's fixed-budget assumption.

The tests pin the hand-worked cases, the report against an enumeration of every assignment, the program as the arms
combined, which markets and rows the spend is read from, and every refusal.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import spend as spend_mod
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import PangeoExcludedUnitWarning, SpendBalance, SpendBalanceReport


# --------------------------------------------------------------------------- fixtures

def _panel(n=8, arms=("A",), T=24, seed=0, n_post=0):
    """A seasonal panel with a spend column: each market spends at its own level, with noise per period."""
    d = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed, n_post=n_post)
    rng = np.random.default_rng(seed + 101)
    level = {u: float(rng.uniform(1.0, 50.0)) for u in d["unit"].unique()}
    d["spend"] = d["unit"].map(level).to_numpy(dtype=float) * rng.uniform(0.8, 1.2, size=len(d))
    return d


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 1,
           "compute_power": False, "display_graphs": False, "spend_col": "spend"}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return PANGEO(cfg).fit()


def _pre_spend(df):
    """Each market's spend summed over the pre-period rows, computed from the frame."""
    pre = df[df["post_col"] == 0] if "post_col" in df.columns else df
    return {u: math.fsum(g["spend"]) for u, g in pre.groupby("unit")}


def _halves(res, arm, by_market):
    """``(treated, control)`` spend per pair of an arm, from its pairs as drawn."""
    return [(math.fsum(by_market[u] for u in p.treatment), math.fsum(by_market[u] for u in p.control))
            for p in res.arm_designs[arm].pairs]


def _enumerate(halves):
    """The treated spend under every assignment: each pair treats either half."""
    return np.array([math.fsum(h[c] for h, c in zip(halves, pick))
                     for pick in itertools.product((0, 1), repeat=len(halves))])


# --------------------------------------------------------------------------- smoke

def test_a_design_with_spend_reports_its_spend_balance():
    df = _panel(8, n_post=4)
    res = _fit(df, post_col="post_col")
    sb = res.spend_balance
    assert isinstance(sb, SpendBalance)
    assert set(sb.arms) == {"A"} and isinstance(sb.program, SpendBalanceReport)
    rep = sb.arms["A"]
    for v in (rep.total, rep.treated, rep.least, rep.most, rep.sd, rep.largest_gap):
        assert np.isfinite(v)
    assert rep.least <= rep.treated <= rep.most
    assert rep.n_pairs == 4 and rep.periods == 24


def test_spend_without_a_post_period_reports_only_the_balance():
    df = _panel(8)
    res = _fit(df)
    assert res.effects is None
    assert res.spend_balance.arms["A"].total == pytest.approx(math.fsum(_pre_spend(df).values()), rel=1e-12)


def test_no_spend_column_means_no_spend_balance():
    df = _panel(8).drop(columns="spend")
    assert _fit(df, spend_col=None).spend_balance is None


# --------------------------------------------------------------------------- unit: hand-worked

def test_two_pairs_by_hand():
    # Pair 1 spends 3 (treated) against 1, pair 2 spends 2 against 2.
    rep = spend_mod.spend_balance([(3.0, 1.0), (2.0, 2.0)], periods=5)
    assert rep.total == 8.0
    assert rep.treated == 5.0
    assert rep.least == 3.0 and rep.most == 5.0
    assert rep.sd == pytest.approx(1.0)                      # sqrt(2^2 + 0^2) / 2
    assert rep.largest_gap == pytest.approx(0.5)             # |3 - 1| / (3 + 1)
    assert rep.n_pairs == 2 and rep.periods == 5
    assert rep.share == pytest.approx(5 / 8)
    assert rep.share_least == pytest.approx(3 / 8) and rep.share_most == pytest.approx(5 / 8)
    assert rep.share_sd == pytest.approx(1 / 8)


def test_the_treated_half_is_the_one_the_coin_picked():
    # The same pairs with pair 1's coin the other way: only the realized spend moves.
    a = spend_mod.spend_balance([(3.0, 1.0), (2.0, 2.0)], periods=5)
    b = spend_mod.spend_balance([(1.0, 3.0), (2.0, 2.0)], periods=5)
    assert b.treated == 3.0
    for field in ("total", "least", "most", "sd", "largest_gap", "n_pairs", "periods"):
        assert getattr(a, field) == getattr(b, field)


def test_a_pair_with_no_spend_has_no_gap_and_one_half_without_spend_has_the_largest():
    assert spend_mod.spend_balance([(0.0, 0.0), (2.0, 2.0)], periods=1).largest_gap == 0.0
    assert spend_mod.spend_balance([(0.0, 4.0), (2.0, 2.0)], periods=1).largest_gap == 1.0


def test_no_spend_at_all_has_no_shares():
    rep = spend_mod.spend_balance([(0.0, 0.0), (0.0, 0.0)], periods=3)
    assert rep.total == 0.0 and rep.sd == 0.0 and rep.least == rep.most == 0.0
    for v in (rep.share, rep.share_least, rep.share_most, rep.share_sd):
        assert math.isnan(v)


def test_a_design_with_no_pairs_reports_zeros():
    rep = spend_mod.spend_balance([], periods=4)
    assert (rep.total, rep.treated, rep.least, rep.most, rep.sd, rep.largest_gap, rep.n_pairs) == (0, 0, 0, 0, 0,
                                                                                                       0, 0)


def test_the_program_is_the_arms_combined():
    a = [(3.0, 1.0), (2.0, 5.0)]
    b = [(7.0, 4.0)]
    arms = {"A": spend_mod.spend_balance(a, periods=6), "B": spend_mod.spend_balance(b, periods=6)}
    prog = spend_mod.combine(arms, periods=6)
    whole = spend_mod.spend_balance(a + b, periods=6)
    for field in ("total", "treated", "least", "most", "sd", "largest_gap", "n_pairs", "periods"):
        assert getattr(prog, field) == pytest.approx(getattr(whole, field))
    assert prog.sd == pytest.approx(math.hypot(arms["A"].sd, arms["B"].sd))


# --------------------------------------------------------------------------- properties

_spend = st.one_of(st.just(0.0), st.floats(0.0, 1e6, allow_nan=False, allow_infinity=False))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(halves=st.lists(st.tuples(_spend, _spend), min_size=1, max_size=8), periods=st.integers(1, 60))
def test_the_report_is_every_assignment_enumerated(halves, periods):
    rep = spend_mod.spend_balance(halves, periods=periods)
    every = _enumerate(halves)
    scale = 1e-12 * (1.0 + math.fsum(a + b for a, b in halves))
    assert rep.least == pytest.approx(every.min(), abs=scale)
    assert rep.most == pytest.approx(every.max(), abs=scale)
    assert rep.total / 2 == pytest.approx(every.mean(), abs=scale)
    assert rep.sd == pytest.approx(float(np.sqrt(np.mean((every - every.mean()) ** 2))), abs=scale)
    assert rep.treated == pytest.approx(math.fsum(t for t, _ in halves), abs=scale)
    assert rep.least <= rep.treated <= rep.most
    assert rep.periods == periods and rep.n_pairs == len(halves)
    gaps = [abs(t - c) / (t + c) if t + c > 0 else 0.0 for t, c in halves]
    assert rep.largest_gap == pytest.approx(max(gaps))


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(halves=st.lists(st.tuples(st.floats(0.01, 1e5), st.floats(0.01, 1e5)), min_size=1, max_size=8),
       c=st.floats(1e-3, 1e3))
def test_shares_do_not_depend_on_the_spends_unit(halves, c):
    a = spend_mod.spend_balance(halves, periods=4)
    b = spend_mod.spend_balance([(c * t, c * u) for t, u in halves], periods=4)
    for field in ("share", "share_least", "share_most", "share_sd", "largest_gap"):
        assert getattr(b, field) == pytest.approx(getattr(a, field), rel=1e-9, abs=1e-12)
    assert b.total == pytest.approx(c * a.total, rel=1e-9)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(halves=st.lists(st.tuples(_spend, _spend), min_size=1, max_size=8), split=st.integers(0, 8))
def test_combining_arms_is_pooling_their_pairs(halves, split):
    k = min(split, len(halves))
    arms = {"A": spend_mod.spend_balance(halves[:k], periods=3), "B": spend_mod.spend_balance(halves[k:], periods=3)}
    prog = spend_mod.combine(arms, periods=3)
    whole = spend_mod.spend_balance(halves, periods=3)
    scale = 1e-12 * (1.0 + math.fsum(a + b for a, b in halves))
    for field in ("total", "treated", "least", "most", "sd"):
        assert getattr(prog, field) == pytest.approx(getattr(whole, field), abs=scale)
    assert prog.largest_gap == whole.largest_gap and prog.n_pairs == whole.n_pairs


# --------------------------------------------------------------------------- the estimator: what is read

@pytest.mark.parametrize("Q", [1, 2])
def test_each_arm_reports_its_pairs_as_drawn(Q):
    df = _panel(10, arms=("A", "B"), n_post=4)
    res = _fit(df, post_col="post_col", max_supergeo_size=Q)
    by_market = _pre_spend(df)
    for arm in ("A", "B"):
        halves = _halves(res, arm, by_market)
        want = spend_mod.spend_balance(halves, periods=24)
        got = res.spend_balance.arms[arm]
        for field in ("total", "treated", "least", "most", "sd", "largest_gap", "n_pairs", "periods"):
            assert getattr(got, field) == pytest.approx(getattr(want, field), rel=1e-12)
        assert got.treated == pytest.approx(math.fsum(by_market[u] for u in res.arm_designs[arm].treatment_units),
                                            rel=1e-12)
    every = _halves(res, "A", by_market) + _halves(res, "B", by_market)
    prog = res.spend_balance.program
    assert prog.total == pytest.approx(math.fsum(a + b for a, b in every), rel=1e-12)
    assert prog.sd == pytest.approx(math.hypot(res.spend_balance.arms["A"].sd, res.spend_balance.arms["B"].sd))


def test_the_spend_is_read_on_the_pre_period_rows_only():
    df = _panel(8, n_post=4)
    a = _fit(df, post_col="post_col").spend_balance
    df2 = df.copy()
    df2.loc[df2["post_col"] == 1, "spend"] *= 1000.0
    b = _fit(df2, post_col="post_col").spend_balance
    assert b == a


def test_a_market_left_out_of_the_design_spends_nothing_in_it():
    df = _panel(7)                                           # odd: one market is left out of the pairs
    res = _fit(df)
    left = res.arm_designs["A"].excluded_units
    assert len(left) == 1
    by_market = _pre_spend(df)
    rep = res.spend_balance.arms["A"]
    assert rep.total == pytest.approx(math.fsum(v for u, v in by_market.items() if u not in left), rel=1e-12)
    assert rep.n_pairs == 3


def test_the_design_does_not_depend_on_spend():
    df = _panel(10, arms=("A", "B"))
    with_spend = _fit(df)
    without = _fit(df.drop(columns="spend"), spend_col=None)
    assert with_spend.assignment == without.assignment


# --------------------------------------------------------------------------- failures

def test_negative_spend_is_refused_naming_the_market():
    df = _panel(8)
    row = df.index[(df["unit"] == "A3") & (df["time"] == 5)][0]
    df.loc[row, "spend"] = -1.0
    with pytest.raises(MlsynthDataError, match=r"negative.*'A3'|'A3'.*negative"):
        _fit(df)


def test_negative_spend_after_the_design_period_is_not_read_by_the_design():
    df = _panel(8, n_post=4)
    df.loc[df.index[(df["post_col"] == 1) & (df["unit"] == "A3")], "spend"] = -1.0
    assert _fit(df, post_col="post_col").spend_balance is not None


def test_missing_spend_in_the_design_period_is_refused():
    df = _panel(8)
    df.loc[df.index[7], "spend"] = np.nan
    with pytest.raises(MlsynthDataError):
        _fit(df)


def test_a_missing_spend_column_is_refused_as_missing_from_the_panel():
    with pytest.raises(MlsynthDataError, match="'nope' is not a column of the panel"):
        _fit(_panel(8), spend_col="nope")


def test_spend_cannot_be_the_outcome():
    with pytest.raises(MlsynthConfigError, match="spend_col"):
        _fit(_panel(8), spend_col="sales")


def test_the_report_refuses_halves_with_negative_or_non_finite_spend():
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            spend_mod.spend_balance([(1.0, bad)], periods=2)
    with pytest.raises(ValueError):
        spend_mod.spend_balance([(1.0, 1.0)], periods=0)


def test_a_market_whose_spend_sums_past_the_largest_float_is_refused():
    df = _panel(8)
    df["spend"] = 1e307                                      # 24 periods: each market sums to 2.4e308
    with pytest.raises(MlsynthDataError, match="largest float"):
        _fit(df)


def test_markets_within_the_largest_float_but_past_it_together_are_refused():
    df = _panel(8)
    df["spend"] = 1e308 / 24                                 # each market sums to 1e308, the eight to 8e308
    with pytest.raises(MlsynthDataError, match="largest float"):
        _fit(df)


def test_the_report_refuses_halves_whose_spend_sums_past_the_largest_float():
    with pytest.raises(ValueError, match="largest float"):
        spend_mod.spend_balance([(1e308, 0.0), (1e308, 0.0)], periods=1)


def test_the_program_refuses_arms_whose_spend_sums_past_the_largest_float():
    arm = spend_mod.spend_balance([(1e308, 0.0)], periods=1)
    with pytest.raises(ValueError, match="largest float"):
        spend_mod.combine({"A": arm, "B": arm}, periods=1)


def test_the_spread_holds_gaps_whose_squares_leave_the_float_range():
    """The standard deviation scales the gaps (math.hypot): squaring them would give inf past 1.3e154 and 0 below
    1.5e-154."""
    big = spend_mod.spend_balance([(1e200, 0.0), (0.0, 1e200)], periods=1)
    assert big.sd == pytest.approx(math.sqrt(2.0) / 2.0 * 1e200, rel=1e-15)
    assert spend_mod.combine({"A": big, "B": big}, periods=1).sd == pytest.approx(1e200, rel=1e-15)
    small = spend_mod.spend_balance([(1e-200, 0.0)], periods=1)
    assert small.sd == 5e-201
    assert spend_mod.combine({"A": small, "B": small}, periods=1).sd == pytest.approx(math.sqrt(2.0) * 5e-201,
                                                                                    rel=1e-15)
