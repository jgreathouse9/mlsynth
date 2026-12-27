"""The lottery that treats one supergeo of three: its tests, its power and its spend, against every assignment.

Every number here has an answer that can be listed. With K groups there are 3^K assignments, so a test's p-value, the
effects it accepts and how often its interval misses are counted by giving each supergeo of each group its turn as the
treated one and doing the arithmetic again from the supergeos' own sales.
"""
import itertools
import math
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy.stats import t as student

from mlsynth.exceptions import MlsynthDataError
from mlsynth.utils.pangeo_helpers import effects, one_of_three as three, power
from mlsynth.utils.pangeo_helpers.spend import combine, spend_balance
from mlsynth.utils.pangeo_helpers.structures import PangeoFewPairsWarning

T0, T1 = 14, 5
SLOW = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def panel(seed, k, level=50.0):
    """k groups' supergeo paths ``(k, 3, T0 + T1)`` without an effect, and the groups' weights."""
    rng = np.random.default_rng(seed)
    t = np.arange(T0 + T1)
    common = 6.0 * np.sin(t / 3.0) + rng.normal(size=t.size).cumsum()
    return (level * (1 + rng.random((k, 3, 1))) + common * (1 + 0.3 * rng.random((k, 3, 1)))
            + rng.normal(size=(k, 3, t.size)).cumsum(axis=2) * 0.7), rng.integers(3, 7, size=k).astype(float)


def observed(paths, J):
    """The paths with each group's treated supergeo first, the other two after it in their order."""
    return np.stack([np.concatenate([p[[j]], np.delete(p, j, axis=0)]) for p, j in zip(paths, J)])


def records(paths, w):
    """The records the effects read (``effects._pair_records``) for groups whose treated supergeo is the first."""
    rest = paths[:, 1:].mean(axis=1)
    return [{"YT_pre": p[0, :T0], "YT_post": p[0, T0:], "YC_pre": c[:T0], "YC_post": c[T0:], "weight": float(v),
             "parts_pre": p[:, :T0], "parts_post": p[:, T0:]} for p, c, v in zip(paths, rest, w)]


def every(k):
    return list(itertools.product(range(3), repeat=k))


def moved(paths, theta):
    """The paths had the first supergeos not been treated, when treatment adds ``theta`` a period."""
    out = paths.copy()
    out[:, 0, T0:] -= theta
    return out


def did(paths, w, J):
    """The weighted difference in differences when supergeo J_k of group k is the treated one."""
    x = paths[:, :, T0:].mean(axis=2) - paths[:, :, :T0].mean(axis=2)
    return sum(v * (x[g, j] - (x[g].sum() - x[g, j]) / 2.0) for g, (v, j) in enumerate(zip(w, J))) / w.sum()


def adid(paths, w, J, augment, trend):
    s = observed(paths, J)
    v = w / w.sum()
    return effects._adid(v @ s[:, 0], v @ s[:, 1:].mean(axis=1), T0, T1, augment, trend, 0.05)["att"]


# ---------------------------------------------------------------- the assignments

@pytest.mark.parametrize("k", [1, 2, 5, 9])
def test_every_assignment_is_listed_once_with_the_one_drawn_first(k):
    J, exact = three.assignments(k, rng=np.random.default_rng(0))
    assert exact and J.shape == (3 ** k, k)
    assert not J[0].any()
    assert len({tuple(j) for j in J}) == 3 ** k


def test_past_nine_groups_the_assignments_are_the_one_drawn_and_random_ones():
    J, exact = three.assignments(10, rng=np.random.default_rng(3))
    assert not exact and J.shape == (effects.DRAWN_SIGN_PATTERNS, 10)
    assert not J[0].any()
    share = np.stack([(J[1:] == j).mean(axis=0) for j in range(3)])
    assert np.abs(share - 1 / 3).max() < 0.02
    again, _ = three.assignments(10, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(J, again)


@SLOW
@given(st.integers(0, 10_000), st.integers(1, 4), st.floats(-20, 20))
def test_the_two_sums_give_the_estimate_under_every_assignment_and_effect(seed, k, theta):
    paths, w = panel(seed, k)
    v = w / w.sum()
    J, _ = three.assignments(k, rng=None)
    x = paths[:, :, T0:].mean(axis=2) - paths[:, :, :T0].mean(axis=2)
    A, B = three.sums(x, v, J), three.kept(v, J)
    want = [did(moved(paths, theta), w, j) for j in J]
    np.testing.assert_allclose(A - theta * B, want, atol=1e-9 * (1 + abs(theta) + np.abs(x).max()))


# ---------------------------------------------------------------- the difference in means

@SLOW
@given(st.integers(0, 10_000), st.integers(2, 5), st.sampled_from([0.05, 0.1, 0.3]))
def test_the_contrast_test_matches_a_count_over_every_assignment(seed, k, alpha):
    paths, w = panel(seed, k)
    paths[:, 0, T0:] += 3.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = effects._randomization_inference("program", records(paths, w), alpha, rng=np.random.default_rng(0))
    stats = np.array([did(paths, w, j) for j in every(k)])
    assert r.att == pytest.approx(stats[0], abs=1e-9)
    assert r.p_permutation == pytest.approx(np.mean(np.abs(stats) >= abs(stats[0]) * (1 - 1e-12)), abs=1e-12)
    assert r.exact and r.n_perm == 3 ** k and r.n_pairs == k and r.df == k - 1

    def share(theta):
        s = np.array([did(moved(paths, theta), w, j) for j in every(k)])
        return np.mean(np.abs(s) >= abs(s[0]) * (1 - 1e-9))
    lo, hi = r.ci_lower_inverted, r.ci_upper_inverted
    for end, out in ((lo, -1.0), (hi, 1.0)):
        if np.isfinite(end):
            step = 1e-5 * (1 + abs(end))
            assert share(end - out * step) > alpha >= share(end + out * step)
        else:
            assert share(out * 1e6) > alpha


def test_three_groups_can_reject_at_five_percent_and_two_cannot():
    paths = np.zeros((3, 3, T0 + T1)) + np.arange(3)[None, :, None]
    paths[:, 0, T0:] += 5.0
    with pytest.warns(PangeoFewPairsWarning):
        r = effects._randomization_inference("a", records(paths, np.ones(3)), 0.05, rng=None)
        s = effects._randomization_inference("a", records(paths[:2], np.ones(2)), 0.05, rng=None)
    assert r.p_permutation == pytest.approx(1 / 27) and np.isfinite(r.ci_lower_inverted)
    assert s.p_permutation == pytest.approx(1 / 9) and s.ci_lower_inverted == -np.inf


@pytest.mark.parametrize("level", [1.0, 1e6, 1e9])
def test_the_p_value_counts_the_drawn_assignment_at_any_size_of_sales(level):
    """A tolerance fixed in dollars drops the drawn assignment from its own count once sales are large."""
    for seed in range(20):
        paths, w = panel(seed, 6)
        paths[:, 0, T0:] += 80.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = effects._randomization_inference("a", records(paths * level, w), 0.05, rng=None)
        assert r.p_permutation == pytest.approx(1 / 3 ** 6, rel=1e-12)


# ---------------------------------------------------------------- the augmented estimate

@SLOW
@given(st.integers(0, 10_000), st.integers(2, 4), st.booleans(), st.booleans(), st.sampled_from([0.05, 0.12, 0.3]))
def test_the_adid_test_matches_a_refit_under_every_assignment(seed, k, augment, trend, alpha):
    paths, w = panel(seed, k)
    paths[:, 0, T0:] += 4.0
    est = effects._aggregate("a", records(paths, w), alpha, augment, trend, rng=None)
    fits = np.array([adid(paths, w, j, augment, trend) for j in every(k)])
    assert est.att == pytest.approx(fits[0], abs=1e-8)
    assert est.p_value == pytest.approx(np.mean(np.abs(fits) >= abs(fits[0]) - 1e-9 * (1 + abs(fits[0]))), abs=1e-12)
    assert est.exact and est.n_perm == 3 ** k

    def share(theta):
        s = np.array([adid(moved(paths, theta), w, j, augment, trend) for j in every(k)])
        return np.mean(np.abs(s) >= abs(s[0]) * (1 - 1e-9))
    for end, out in ((est.ci_lower, -1.0), (est.ci_upper, 1.0)):
        if np.isfinite(end):
            step = 1e-5 * (1 + abs(end))
            assert share(end - out * step) > alpha >= share(end + out * step)
        else:
            assert share(out * 1e7) > alpha


# ---------------------------------------------------------------- how often the intervals miss, over the whole lottery

@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.25])
@pytest.mark.parametrize("seed", [0, 1])
def test_no_interval_misses_more_often_than_it_says_over_every_assignment(alpha, seed):
    """Fix the sales every supergeo would have had, give each group's supergeos their turn, and count the misses."""
    k, effect, lift, back = 4, 7.0, 0.2, 2.5
    base, w = panel(seed, k)
    spent = panel(seed + 100, k, level=5.0)[0]
    miss = {"means": 0, "adid": 0, "lift": 0, "return": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for J in every(k):
            y = observed(base, J)
            added = y.copy()
            added[:, 0, T0:] += effect
            r = effects._randomization_inference("a", records(added, w), alpha, rng=None)
            miss["means"] += not r.ci_lower_inverted - 1e-9 <= effect <= r.ci_upper_inverted + 1e-9
            e = effects._aggregate("a", records(added, w), alpha, True, True, rng=None)
            miss["adid"] += not e.ci_lower - 1e-9 <= effect <= e.ci_upper + 1e-9
            grown = y.copy()
            grown[:, 0, T0:] *= 1 + lift
            g = effects._level_lift("a", records(grown, w), alpha, rng=None)
            miss["lift"] += not g.ci_lower - 1e-9 <= lift <= g.ci_upper + 1e-9
            s = observed(spent, J)
            s[:, 0, T0:] += 4.0
            paid = y.copy()
            paid[:, :, T0:] += back * (s[:, :, T0:].mean(axis=2) - s[:, :, :T0].mean(axis=2))[:, :, None]
            dS = s[:, :, T0:].mean(axis=2) - s[:, :, :T0].mean(axis=2)
            z = effects._level_ratio("a", records(paid, w), dS, alpha, rng=None)
            miss["return"] += not z.ci_lower - 1e-9 <= back <= z.ci_upper + 1e-9
    for name, count in miss.items():
        assert count <= alpha * 3 ** k + 1e-9, name


@SLOW
@given(st.integers(0, 10_000), st.integers(2, 4))
def test_the_lift_and_the_return_are_the_ratios_they_are_named_for(seed, k):
    paths, w = panel(seed, k)
    paths[:, 0, T0:] += 6.0
    v = w / w.sum()
    recs = records(paths, w)
    r = effects._level_lift("a", recs, 0.1, rng=None)
    d = np.array([z["YT_post"].mean() - z["YT_pre"].mean() - z["YC_post"].mean() + z["YC_pre"].mean() for z in recs])
    c = np.array([z["YC_post"].mean() - z["YC_pre"].mean() + z["YT_pre"].mean() for z in recs])
    assert r.lift == pytest.approx((v @ d) / (v @ c), rel=1e-9)
    dS = np.random.default_rng(seed).normal(size=(k, 3)) + np.array([5.0, 0, 0])
    q = effects._level_ratio("a", recs, dS, 0.1, rng=None)
    assert q.iroas == pytest.approx((v @ d) / (v @ (dS[:, 0] - dS[:, 1:].mean(axis=1))), rel=1e-9)
    assert q.ci_lower <= q.iroas <= q.ci_upper and r.ci_lower <= r.lift <= r.ci_upper
    assert r.p_value == q.p_value == pytest.approx(np.mean(np.abs([did(paths, w, j) for j in every(k)])
                                                           >= abs(v @ d) * (1 - 1e-9)))


# ---------------------------------------------------------------- power

def test_the_least_number_of_groups_that_can_reject():
    for alpha in (0.01, 0.04, 0.05, 0.1, 0.2, 0.34):
        for k in range(1, 12):
            draws = 3 ** k if k <= 9 else effects.DRAWN_SIGN_PATTERNS
            want = "t" if math.floor(alpha * draws + 1e-12) >= 1 else "undetectable"
            assert power._flip_regime(k, alpha, 3) == want, (alpha, k)
    assert power._flip_regime(2, 0.05, 3) == "undetectable" and power._flip_regime(3, 0.05, 3) == "t"


@pytest.mark.parametrize("k", [3, 4, 8, 20])
def test_the_multiplier_has_two_degrees_of_freedom_a_group_less_two(k):
    sd = np.ones(k)
    m = power._flip_multiplier(k, 0.05, 0.8, sd, 0.3, 3)
    assert m == pytest.approx(student.ppf(0.975, 2 * k - 2) + student.ppf(0.8, 2 * k - 2))
    assert power._flip_multiplier(2, 0.05, 0.8, np.ones(2), 0.3, 3) == math.inf
    at = power._flip_power(m * 0.3, k, 0.05, sd, 0.3, 3)
    assert at == pytest.approx(0.8, abs=5e-3)
    assert power._flip_power(1.0, 2, 0.05, np.ones(2), 0.3, 3) == 0.0


@pytest.mark.parametrize("k", [4, 6, 8])
def test_the_multiplier_is_the_tests_own_within_five_percent(k):
    """Draw supergeos with independent noise, run the test itself, and read its power at the multiplier."""
    rng = np.random.default_rng(k)
    n = 4000
    J, _ = three.assignments(k, rng=None)
    v = np.full(k, 1.0 / k)
    se = math.sqrt(1.5 / k)
    m = power._flip_multiplier(k, 0.05, 0.8, np.full(k, math.sqrt(1.5)), se, 3)
    B = three.kept(v, J)
    x = rng.normal(size=(n, k, 3))
    table = 1.5 * x - 0.5 * x.sum(axis=2, keepdims=True)
    hot = np.zeros((len(J), 3 * k))
    hot[np.arange(len(J))[:, None], 3 * np.arange(k) + J] = 1.0
    A = table.reshape(n, -1) @ hot.T / k

    def rejects(h):
        s = np.abs(A + h * se * B)
        return np.mean((s >= s[:, :1] * (1 - 1e-12)).mean(axis=1) <= 0.05)
    assert rejects(0.95 * m) < 0.83 and rejects(1.05 * m) > 0.77


# ---------------------------------------------------------------- the spend the draw treats

@SLOW
@given(st.lists(st.tuples(*[st.floats(0, 1e6)] * 3), min_size=1, max_size=4))
def test_the_spend_balance_matches_every_draw(groups):
    r = spend_balance(groups, 7)
    treated = np.array([math.fsum(g[j] for g, j in zip(groups, J)) for J in every(len(groups))])
    size = 1e-9 * (1.0 + r.total)
    assert r.total == pytest.approx(math.fsum(sum(groups, ())))
    assert r.treated == pytest.approx(treated[0])
    assert r.least == pytest.approx(treated.min()) and r.most == pytest.approx(treated.max())
    assert treated.mean() == pytest.approx(r.total / 3, abs=size)
    assert r.sd == pytest.approx(treated.std(), abs=size)
    assert r.n_pairs == len(groups) and r.periods == 7
    spread = max((max(g) - min(g)) / sum(g) if sum(g) > 0 else 0.0 for g in groups)
    assert r.largest_gap == pytest.approx(spread)
    both = combine({"a": r, "b": r}, 7)
    assert both.sd == pytest.approx(math.sqrt(2) * r.sd)


def test_the_spend_balance_refuses_groups_of_different_sizes_and_bad_spend():
    with pytest.raises(ValueError, match="same number"):
        spend_balance([(1.0, 2.0), (1.0, 2.0, 3.0)], 1)
    with pytest.raises(ValueError, match="non-negative"):
        spend_balance([(1.0, 2.0, -3.0)], 1)


def test_an_empty_level_is_refused():
    with pytest.raises(MlsynthDataError, match="at least one group"):
        three.assignments(0, rng=None)
