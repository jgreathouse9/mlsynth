"""Tests of the study of how many pairs to exclude (``exclusion_cv.py``): the rolling splits, the window totals,
Trimmed Match Design's cost-adjusted criterion in closed form, the choice of the count, each rule's curve and
outcome, and the summary. The README's numbers come from the example panel; these tests run on simulated
panels."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings, strategies as st

from . import exclusion
from . import exclusion_cv as cv

DAY = pd.Timedelta(days=1)
SHORT = dict(first="2020-02-01", stride=7, days=7)  # splits of the simulated panel, which ends on 2020-03-31
CURVES = ("cv", "in_v", "in_design", "test", "cv_kept")


def _frame(seed=0, n=16, start="2020-01-01", end="2020-03-31"):
    """A simulated daily panel of n geos in the example data's columns: lognormal levels, responses with 10%
    daily noise, spends near 1% of the level."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    level = rng.lognormal(3, 1, n)
    resp = level[:, None] * (1 + 0.1 * rng.standard_normal((n, len(dates))))
    cost = 0.01 * level[:, None] * rng.uniform(0.5, 1.5, (n, len(dates)))
    g, d = np.meshgrid(np.arange(n), dates, indexing="ij")
    return pd.DataFrame(dict(date=d.ravel(), geo=g.ravel(), response=resp.ravel(), cost=cost.ravel()))


def _split(R, seed):
    sp = cv.splits(R.columns, **SHORT)
    return sp[seed % len(sp)]


# --- the panels and the splits ------------------------------------------------------------------------------

def test_the_panels_are_geos_by_dates_of_response_and_spend():
    """Unit: one row per geo, sorted, one column per date, the response and the cost columns of the data."""
    df = _frame(n=4).sample(frac=1.0, random_state=1)
    R, S = cv.panels(df)
    assert list(R.index) == list(S.index) == [0, 1, 2, 3]
    assert list(R.columns) == list(S.columns) == list(pd.date_range("2020-01-01", "2020-03-31"))
    row = df[(df.geo == 2) & (df.date == pd.Timestamp("2020-01-05"))].iloc[0]
    assert R.loc[2, pd.Timestamp("2020-01-05")] == row.response
    assert S.loc[2, pd.Timestamp("2020-01-05")] == row.cost


def test_the_default_splits_of_the_example_year():
    """Unit: on the example data's dates, validation windows of 28 days from 2020-06-02 every 14 days, each with
    the 28-day test window after it, the last test window ending by 2020-12-29 and one more stride past it."""
    T = pd.Timestamp
    sp = cv.splits(pd.date_range("2020-01-01", "2020-12-29"))
    assert len(sp) == 12
    assert sp[0]["v"][0] == T("2020-06-02") and sp[-1]["v"][0] == T("2020-11-03")
    for a, b in zip(sp, sp[1:]):
        assert b["v"][0] - a["v"][0] == 14 * DAY
    for s in sp:
        (v0, v1), (t0, t1) = s["v"], s["t"]
        assert s["before_v"] == (T("2020-01-01"), v0 - DAY)
        assert v1 - v0 == 27 * DAY and t0 == v1 + DAY and t1 - t0 == 27 * DAY
        assert s["before_t"] == (T("2020-01-01"), t0 - DAY)
    assert sp[-1]["t"][1] <= T("2020-12-29") < sp[-1]["t"][1] + 14 * DAY


@settings(max_examples=200, deadline=None)
@given(lead=st.integers(-3, 40), stride=st.integers(1, 20), days=st.integers(1, 20), length=st.integers(1, 120),
       early=st.integers(0, 5))
def test_every_split_is_ordered_and_fits_and_the_next_would_not(lead, stride, days, length, early):
    """Property: over the first validation day, the stride, the window length and the panel's length (the panel
    may start before the design data), each split's design days end the day before its validation window, the
    validation window is ``days`` days, the test window the ``days`` days after it, and the validation windows
    start ``stride`` days apart from ``first``; every test window ends by the last date and the next would not.
    With no design day before the first validation window, or no room for a test window, splits raises."""
    start = pd.Timestamp("2020-01-01")
    dates = pd.date_range(start - early * DAY, start + (length - 1) * DAY)
    first = start + lead * DAY
    if lead < 1 or lead + 2 * days > length:
        with pytest.raises(ValueError):
            cv.splits(dates, first=first, stride=stride, days=days, start=start)
        return
    sp = cv.splits(dates, first=first, stride=stride, days=days, start=start)
    assert len(sp) == (length - lead - 2 * days) // stride + 1
    for j, s in enumerate(sp):
        v0 = first + j * stride * DAY
        assert s["before_v"] == (start, v0 - DAY)
        assert s["v"] == (v0, v0 + (days - 1) * DAY)
        assert s["t"] == (v0 + days * DAY, v0 + (2 * days - 1) * DAY)
        assert s["before_t"] == (start, v0 + (days - 1) * DAY)
        assert s["t"][1] <= dates[-1]
    assert sp[-1]["t"][1] + stride * DAY > dates[-1]


@pytest.mark.parametrize("kw, match", [
    (dict(days=0), "days"), (dict(days=-7), "days"), (dict(days=1.5), "days"), (dict(days=True), "days"),
    (dict(stride=0), "stride"), (dict(stride=2.0), "stride"), (dict(stride=False), "stride"),
    (dict(first="2020-01-01"), "no design day"), (dict(first="2019-12-01"), "no design day"),
    (dict(first="2020-03-20"), "no split fits"),
])
def test_splits_refuse_what_leaves_no_split(kw, match):
    """Failure: a window of no days, a stride of no days, a non-integer of either, a validation window starting
    on or before the design data's first day, and one too late for any test window raise ValueError naming it."""
    args = {**SHORT, **kw}
    with pytest.raises(ValueError, match=match):
        cv.splits(pd.date_range("2020-01-01", "2020-03-31"), **args)


def test_a_panel_missing_a_day_is_refused():
    """Failure: a day missing between the design data's first day and the last test window is reported, and a
    panel of no dates has no split."""
    dates = pd.date_range("2020-01-01", "2020-03-31")
    with pytest.raises(ValueError, match="2020-02-10"):
        cv.splits(dates.delete(40), **SHORT)
    cv.splits(dates.delete(len(dates) - 1), **SHORT)  # the 31st of March is in no window: not needed
    with pytest.raises(ValueError, match="no split fits"):
        cv.splits(pd.DatetimeIndex([]), **SHORT)


@pytest.mark.parametrize("col, value, match", [("response", np.nan, "response"), ("cost", np.inf, "cost")])
def test_a_missing_or_infinite_cell_is_refused(col, value, match):
    """Failure: a geo with no row on a day, or a non-finite response or cost, is reported with the geo and the
    day."""
    df = _frame(n=3)
    with pytest.raises(ValueError, match="geo 0 on 2020-01-06"):
        cv.panels(df.drop(df.index[5]))
    df.loc[(df.geo == 1) & (df.date == pd.Timestamp("2020-01-09")), col] = value
    with pytest.raises(ValueError, match=f"{match} is missing or not finite for geo 1 on 2020-01-09"):
        cv.panels(df)


def test_the_window_totals_read_their_own_days():
    """Unit: with every geo's value equal to its day number, each window's totals sum its own days, so the design
    data end the day before the validation window and the test window starts the day after it."""
    dates = pd.date_range("2020-01-01", "2020-03-31")
    P = pd.DataFrame([np.arange(len(dates), dtype=float)] * 2, columns=dates)
    s = cv.splits(dates, **SHORT)[0]  # validation 1 to 7 February (days 31 to 37), test 8 to 14 February
    assert list(cv.totals(P, s["before_v"])) == [float(sum(range(31)))] * 2
    assert list(cv.totals(P, s["v"])) == [float(sum(range(31, 38)))] * 2
    assert list(cv.totals(P, s["t"])) == [float(sum(range(38, 45)))] * 2
    assert list(cv.totals(P, s["before_t"])) == [float(sum(range(38)))] * 2


# --- the criterion and the choice ---------------------------------------------------------------------------

def test_the_criterion_by_hand():
    """Unit: sqrt(sum of the squared pair differences) over the kept geos' spend; a geo in no pair adds no
    spend."""
    y = np.array([1.0, 4.0, 2.0, 7.0, 100.0])
    s = np.array([1.0, 1.0, 2.0, 2.0, 1e6])
    assert cv.criterion(y, s, [(0, 1), (2, 3)]) == pytest.approx(np.sqrt(9 + 25) / 6, rel=1e-15)
    assert cv.criterion(y, s, [(2, 3)]) == pytest.approx(5 / 4, rel=1e-15)
    assert cv.criterion(y, s, [(0, 4)]) == pytest.approx(99 / (1 + 1e6), rel=1e-15)


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(2, 12), ey=st.integers(-40, 40), es=st.integers(-20, 40),
       data=st.data())
def test_the_criterion_scales_with_the_responses_and_against_the_spend(seed, n, ey, es, data):
    """Property: the criterion is the closed form on any disjoint pairs; responses times 2^ey and spends times
    2^es multiply it by 2^(ey - es) (es from -20 keeps every spend above the 1e-10 below which it is infinite);
    the order of the pairs and of the two geos in a pair does not matter."""
    rng = np.random.default_rng(seed)
    y, s = rng.normal(0, 10, n), rng.uniform(0.1, 5, n)
    perm = rng.permutation(n)
    pairs = [(int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(data.draw(st.integers(1, n // 2)))]
    c = cv.criterion(y, s, pairs)
    want = np.sqrt(sum((y[a] - y[b]) ** 2 for a, b in pairs)) / sum(s[a] + s[b] for a, b in pairs)
    assert c == pytest.approx(want, rel=1e-12)
    assert cv.criterion(y * 2.0 ** ey, s * 2.0 ** es, pairs) == pytest.approx(c * 2.0 ** (ey - es), rel=1e-12)
    assert cv.criterion(y, s, [(b, a) for a, b in reversed(pairs)]) == pytest.approx(c, rel=1e-12)


def test_a_pairing_with_almost_no_spend_is_never_chosen():
    """Edge: kept geos whose spend over the window is below Trimmed Match Design's 1e-10 give an infinite
    criterion (its design skips them); at 1e-10 the criterion is finite."""
    y = np.array([1.0, 2.0, 3.0, 5.0])
    assert cv.criterion(y, np.zeros(4), [(0, 1), (2, 3)]) == np.inf
    assert cv.criterion(y, np.array([1e-11, 1e-11, 9.0, 9.0]), [(0, 1)]) == np.inf
    assert cv.criterion(y, np.array([5e-11, 5e-11, 0.0, 0.0]), [(0, 1)]) == pytest.approx(1e10)


@pytest.mark.parametrize("curve, k", [
    ([3.0, 1.0, 1.0, 2.0], 1), ([np.inf, 2.0, np.inf, 2.0], 1), ([5.0], 0), ([2.0, 2.0, 2.0], 0),
    ([np.inf, np.inf, 0.0], 2),
])
def test_the_count_is_the_least_value_and_the_fewest_among_ties(curve, k):
    """Unit: the count dropped is the position of the least value, the first of equal ones (Trimmed Match
    Design's idxmin over pairings in order from none dropped)."""
    assert cv.choose(curve) == k


@settings(max_examples=200, deadline=None)
@given(c=st.lists(st.sampled_from([0.0, 0.5, 1.0, 2.0, np.inf]), min_size=1, max_size=12))
def test_the_count_is_the_first_least_value(c):
    """Property: over curves with repeated values, the count is the least position holding the least value; a
    curve of infinities alone raises."""
    if not np.isfinite(c).any():
        with pytest.raises(ValueError):
            cv.choose(c)
        return
    assert cv.choose(c) == min(i for i, v in enumerate(c) if v == min(c))


@pytest.mark.parametrize("curve", [[], [np.inf], [np.inf, np.inf]])
def test_no_finite_value_no_choice(curve):
    """Failure: with no pairing evaluated, or none with spend, no count is chosen: ValueError."""
    with pytest.raises(ValueError, match="no pairing"):
        cv.choose(curve)


# --- the families of designs --------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(0, 24), min_pairs=st.integers(1, 5),
       method=st.sampled_from(exclusion.METHODS))
def test_the_family_drops_none_up_to_all_but_min_pairs(seed, n, min_pairs, method):
    """Property: the designs drop 0, 1, ..., n // 2 - min_pairs pairs, each the study's design_excluding at that
    count; with fewer than min_pairs pairs to form, the family raises."""
    z = np.random.default_rng(seed).normal(size=n)
    if n // 2 < min_pairs:
        with pytest.raises(ValueError):
            cv.family(z, method, min_pairs)
        return
    F = cv.family(z, method, min_pairs)
    assert len(F) == n // 2 - min_pairs + 1
    for k, pairs in enumerate(F):
        assert len(pairs) == n // 2 - k
        assert pairs == exclusion.design_excluding(totals=z, drop_pairs=k, method=method)["pairs"]


# --- each rule's curve and outcome --------------------------------------------------------------------------

def _curves(R, S, s, method, min_pairs=2):
    return cv.split_curves(R, S, s, *cv.designs(R, s, method, min_pairs))


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(4, 14), method=st.sampled_from(exclusion.METHODS))
def test_each_curve_reads_its_designs_and_its_window(seed, n, method):
    """Property: G is the family formed on the responses before the validation window and F the one formed
    before the test window; cv is G scored on the validation window; in_v, in_design and test are F scored on
    the validation window, on every day before the test window, and on the test window; cv_kept is G scored on
    the test window."""
    R, S = cv.panels(_frame(seed, n))
    s = _split(R, seed)
    G = cv.family(cv.totals(R, s["before_v"]), method, 2)
    F = cv.family(cv.totals(R, s["before_t"]), method, 2)
    assert cv.designs(R, s, method, 2) == (G, F)
    c = cv.split_curves(R, S, s, G, F)

    def ref(designs, w):
        return [cv.criterion(cv.totals(R, s[w]), cv.totals(S, s[w]), p) for p in designs]

    want = dict(cv=ref(G, "v"), in_v=ref(F, "v"), in_design=ref(F, "before_t"), test=ref(F, "t"),
                cv_kept=ref(G, "t"))
    assert set(c) == set(CURVES)
    for r in CURVES:
        assert list(c[r]) == pytest.approx(want[r], rel=1e-12)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(4, 14), method=st.sampled_from(exclusion.METHODS),
       which=st.sampled_from(["v", "t"]))
@example(seed=0, n=4, method="optimal", which="t")
def test_no_rule_sees_the_test_window_and_the_cv_designs_never_see_the_validation_window(seed, n, method, which):
    """Property: rescaling responses and spends inside the test window leaves the curves of cv, in_v and
    in_design unchanged to the bit; inside the validation window, it leaves cv_kept unchanged (its designs are
    formed before the validation window and scored on the test window). The example is the panel on which the
    frame's copy, laid out by column, summed its rows in another order and moved the last bit."""
    R, S = cv.panels(_frame(seed, n))
    s = _split(R, seed)
    c = _curves(R, S, s, method)
    cols = (R.columns >= s[which][0]) & (R.columns <= s[which][1])
    rng = np.random.default_rng(seed + 1)
    R2, S2 = R.copy(), S.copy()
    R2.loc[:, cols] = R2.loc[:, cols].to_numpy() * rng.uniform(0.2, 5.0, (n, cols.sum()))
    S2.loc[:, cols] = S2.loc[:, cols].to_numpy() * rng.uniform(0.2, 5.0, (n, cols.sum()))
    c2 = _curves(R2, S2, s, method)
    unchanged = ("cv", "in_v", "in_design") if which == "t" else ("cv_kept",)
    for r in unchanged:
        assert np.array_equal(c[r], c2[r])


def test_each_rule_picks_from_its_own_curve():
    """Unit: cv, in_v, in_design and the oracle (on test) pick the least of their own curves, none drops no
    pair, and each ratio is the test curve at the count over its value with none dropped; cv_kept is the cv
    count scored on cv_kept's curve, not at that curve's own least value (here at another count)."""
    c = dict(cv=np.array([3.0, 2.0, 4.0]), in_v=np.array([1.0, 2.0, 3.0]), in_design=np.array([5.0, 4.0, 1.0]),
             test=np.array([2.0, 1.0, 3.0]), cv_kept=np.array([2.5, 1.5, 0.5]))
    k, rel = cv.outcome(c)
    assert k == dict(cv=1, in_v=0, in_design=2, none=0, oracle=1)
    assert rel == dict(cv=0.5, in_v=1.0, in_design=1.5, none=1.0, oracle=0.5, cv_kept=0.75)


@pytest.mark.parametrize("base", [0.0, np.inf])
def test_no_ratio_without_a_positive_finite_full_pairing_on_the_test_window(base):
    """Failure: with the full pairing's test criterion zero (every pair equal over the test window) or infinite
    (no spend), the ratios are undefined: ValueError."""
    c = dict(cv=np.ones(2), in_v=np.ones(2), in_design=np.ones(2), test=np.array([base, 1.0]), cv_kept=np.ones(2))
    with pytest.raises(ValueError, match="full pairing"):
        cv.outcome(c)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(4, 15), method=st.sampled_from(exclusion.METHODS),
       ey=st.integers(-20, 20), es=st.integers(-20, 20))
def test_the_oracle_bounds_every_rule_and_units_do_not_matter(seed, n, method, ey, es):
    """Property: none's ratio is 1 and the oracle's is at most that of every rule that drops from the same
    designs (cv, in_v, in_design, none); every count is between none and all but min_pairs; responses times 2^ey
    and spends times 2^es change no count and no ratio."""
    R, S = cv.panels(_frame(seed, n))
    s = _split(R, seed)
    k, rel = cv.outcome(_curves(R, S, s, method))
    assert k["none"] == 0 and rel["none"] == 1.0
    assert all(0 <= v <= n // 2 - 2 for v in k.values())
    for r in ("cv", "in_v", "in_design", "none"):
        assert rel["oracle"] <= rel[r]
    k2, rel2 = cv.outcome(_curves(R * 2.0 ** ey, S * 2.0 ** es, s, method))
    assert k2 == k
    assert rel2 == pytest.approx(rel, rel=1e-12)


# --- the study ----------------------------------------------------------------------------------------------

def test_the_study_on_a_simulated_panel():
    """Smoke: one row per split and method in order, each with every rule's count and a finite positive ratio;
    the summary has every method and rule."""
    R, S = cv.panels(_frame(3, 16))
    sp = cv.splits(R.columns, **SHORT)
    rows = cv.study(R, S, sp, min_pairs=3)
    assert [(r["v_start"], r["method"]) for r in rows] == [(s["v"][0], m) for s in sp for m in exclusion.METHODS]
    for r, (s, m) in zip(rows, [(s, m) for s in sp for m in exclusion.METHODS]):
        assert set(r["k"]) == set(cv.RULES) and set(r["test"]) == set(cv.RULES) | {"cv_kept"}
        assert all(np.isfinite(v) and v > 0 for v in r["test"].values())
        G, F = cv.designs(R, s, m, 3)
        assert r["shared"] == cv.shared(G, F, r["k"]["cv"])
    out = cv.summary(rows)
    assert set(out) == set(exclusion.METHODS)
    for m in exclusion.METHODS:
        assert set(out[m]["ratio"]) == set(cv.RULES) | {"cv_kept"} and set(out[m]["count"]) == set(cv.RULES)
        assert set(out[m]["above_none"]) == set(cv.RULES) | {"cv_kept"}
        assert set(out[m]["cv_against"]) == {"in_v", "in_design", "none", "cv_kept"}


def test_exactly_min_pairs_pairs_drop_none():
    """Edge: with exactly min_pairs pairs no rule can drop one, and every ratio of the final designs is 1."""
    R, S = cv.panels(_frame(5, 8))
    k, rel = cv.outcome(_curves(R, S, _split(R, 0), "nested", min_pairs=4))
    assert set(k.values()) == {0}
    assert all(rel[r] == 1.0 for r in cv.RULES)


def test_an_odd_count_of_geos_leaves_one_out_of_every_design():
    """Edge: with 11 geos the designs hold 5 pairs down to min_pairs, and the curves have one value per count."""
    R, S = cv.panels(_frame(6, 11))
    c = _curves(R, S, _split(R, 1), "optimal")
    assert all(len(c[r]) == 4 for r in CURVES)


def test_the_pairs_two_families_share_by_hand():
    """Unit: the pairs kept at a count that both families keep, and the pairs both full pairings hold."""
    G = [[(0, 1), (2, 3), (4, 5)], [(0, 1), (2, 3)], [(2, 3)]]
    F = [[(0, 1), (2, 4), (3, 5)], [(0, 1), (2, 4)], [(0, 1)]]
    assert cv.shared(G, F, 0) == (1, 1)
    assert cv.shared(G, F, 1) == (1, 1)
    assert cv.shared(G, F, 2) == (0, 1)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(4, 14), method=st.sampled_from(exclusion.METHODS),
       k=st.integers(0, 5))
def test_a_count_carries_over_when_the_order_of_the_totals_does_not_move(seed, n, method, k):
    """Property: with every geo's response constant over the days, the totals before the validation window and
    before the test window are proportional, the two families are the same, and every pair kept at a count is
    shared."""
    level = np.random.default_rng(seed).permutation(n) + 1.0
    dates = pd.date_range("2020-01-01", "2020-03-31")
    R = pd.DataFrame(np.repeat(level[:, None], len(dates), 1), columns=dates)
    G, F = cv.designs(R, _split(R, seed), method, 2)
    k = min(k, len(F) - 1)
    assert G == F
    assert cv.shared(G, F, k) == (len(F[k]), len(F[0]))


def test_too_few_geos_for_min_pairs_are_refused():
    """Failure: 10 geos form 5 pairs, fewer than the default min_pairs of 10 (Trimmed Match Design's): the
    study raises naming min_pairs."""
    R, S = cv.panels(_frame(7, 10))
    with pytest.raises(ValueError, match="min_pairs"):
        cv.study(R, S, cv.splits(R.columns, **SHORT))


def test_the_summary_takes_medians_and_counts_windows():
    """Unit: per method, the median and range of each ratio and count over the windows, the windows where each
    ratio is above none's 1, and for cv against each other rule the windows where its ratio is lower, equal and
    higher."""
    def row(k, test):
        return dict(v_start=None, method="nested", k=dict(zip(cv.RULES, k)),
                    test=dict(zip(cv.RULES + ("cv_kept",), test)))
    rows = [row((1, 0, 2, 0, 1), (0.5, 1.0, 0.5, 1.0, 0.5, 0.7)),
            row((0, 0, 3, 0, 2), (1.0, 1.0, 0.8, 1.0, 0.6, 1.2)),
            row((2, 1, 4, 0, 2), (0.6, 0.9, 1.1, 1.0, 0.4, 0.6))]
    out = cv.summary(rows)["nested"]
    assert out["ratio"]["cv"] == (0.6, 0.5, 1.0)
    assert out["ratio"]["in_design"] == (0.8, 0.5, 1.1)
    assert out["ratio"]["cv_kept"] == (0.7, 0.6, 1.2)
    assert out["count"]["in_design"] == (3, 2, 4)
    assert out["count"]["oracle"] == (2, 1, 2)
    assert out["above_none"] == dict(cv=0, in_v=0, in_design=1, none=0, oracle=0, cv_kept=1)
    assert out["cv_against"]["in_v"] == (2, 1, 0)
    assert out["cv_against"]["in_design"] == (1, 1, 1)
    assert out["cv_against"]["none"] == (2, 1, 0)
    assert out["cv_against"]["cv_kept"] == (2, 1, 0)
