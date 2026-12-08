"""Tests of the prognostic-index pairs study (``prognostic.py``, roadmap phase 5b, the design half): the splits and
their information cut, the difference-in-differences change and the held-out score, each design (the totals'
sort, the trajectory matchings, the fitted index, the planted index, the oracle), the simulated panels, the
study's rows and summary, and the failures. The README's numbers come from the data panels and the simulation
grid; these tests run on small simulated panels."""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.utils.pangeo_helpers.pairs import sorted_pairing

from . import prognostic as pg

URATE = dict(X=3, L_R=3, L_E=12, stride=1)   # the 50-state panel's splits: 40 months, 23 splits
WEEKLY = dict(X=4, L_R=4, L_E=26, stride=4)  # the simulated weekly panels' splits: 104 weeks, 18 splits
BASE = ("total", "trajectory", "index", "loading", "oracle")


def _panel(seed, T=40, n=8):
    """T periods by n markets: lognormal levels with 10% noise, plus a common time effect."""
    rng = np.random.default_rng(seed)
    level = rng.lognormal(3, 1, n)
    return level[None, :] * (1 + 0.1 * rng.standard_normal((T, n))) + rng.normal(0, 5, (T, 1))


def _matchings(items):
    """Every perfect matching of the list ``items``, as lists of pairs."""
    if not items:
        yield []
        return
    for k in range(1, len(items)):
        for m in _matchings(items[1:k] + items[k + 1:]):
            yield [(items[0], items[k])] + m


def _is_pairing(pairs, n):
    """Pairs (i, j) with i < j that hold each of the n markets once."""
    seen = [u for p in pairs for u in p]
    return all(i < j for i, j in pairs) and sorted(seen) == list(range(n))


# --- the splits ---------------------------------------------------------------------------------------------

def test_the_splits_of_the_fifty_state_panel():
    """Unit: on 40 months with a 3-month test window, a 3-month reference window and a 12-month estimation
    window, the first test window starts at month 15 (its training window starts at month 9, whose features start
    at month 0) and the last at month 37; the training windows step back 3 months from the one that ends where the
    reference window starts, while their features start at month 0 or later."""
    sp = pg.splits(40, **URATE)
    assert [s["d"] for s in sp] == list(range(15, 38))
    assert sp[0] == dict(d=15, W=(15, 18), R=(12, 15), E=(0, 12), train=[9])
    assert sp[-1] == dict(d=37, W=(37, 40), R=(34, 37), E=(22, 34), train=[31, 28, 25, 22, 19, 16, 13, 10])


def test_the_splits_of_the_example_year():
    """Unit: on Trimmed Match Design's 364 example days with 28-day test and reference windows and a 56-day
    estimation window every 14 days, 15 splits from day 140 to day 336, the first trained on one window at day 84
    and the last on eight, from day 280 back to day 84."""
    sp = pg.splits(364, X=28, L_R=28, L_E=56, stride=14)
    assert [s["d"] for s in sp] == list(range(140, 337, 14))
    assert sp[0]["train"] == [84] and sp[0]["E"] == (56, 112)
    assert sp[-1]["train"] == list(range(280, 83, -28))


@settings(max_examples=400, deadline=None)
@given(T=st.integers(0, 120), X=st.integers(-2, 9), L_R=st.integers(-2, 9), L_E=st.integers(-2, 30),
       stride=st.integers(-2, 9))
def test_every_split_reads_only_its_past_and_the_next_would_not_fit(T, X, L_R, L_E, stride):
    """Property: over the window lengths, the stride and the panel's length, the first test window starts at the
    least period that leaves an estimation window and one training window, the starts step by the stride, every
    estimation window and every training window ends where the reference window starts or before, the training
    windows step back by the test window's length from the latest while their features start at period 0 or
    later, and the next split would not fit. A length or stride below 1 raises, as does a panel too short for one
    split."""
    kw = dict(X=X, L_R=L_R, L_E=L_E, stride=stride)
    if min(X, L_R, L_E, stride) < 1:
        with pytest.raises(ValueError, match="positive integer"):
            pg.splits(T, **kw)
        return
    d0 = max(4 * L_R + X, L_R + L_E)
    assert d0 - 1 - L_R - L_E < 0 or d0 - 1 - L_R - X - 3 * L_R < 0  # one period earlier leaves one of them out
    if d0 + X > T:
        with pytest.raises(ValueError, match="no split fits"):
            pg.splits(T, **kw)
        return
    sp = pg.splits(T, **kw)
    assert len(sp) == (T - X - d0) // stride + 1
    for j, s in enumerate(sp):
        d = d0 + j * stride
        assert (s["d"], s["W"], s["R"], s["E"]) == (d, (d, d + X), (d - L_R, d), (d - L_R - L_E, d - L_R))
        assert s["E"][0] >= 0 and s["W"][1] <= T
        train = s["train"]
        assert train[0] + X == s["R"][0]
        assert all(a - b == X for a, b in zip(train, train[1:]))
        assert train[-1] - 3 * L_R >= 0 > train[-1] - X - 3 * L_R
    assert sp[-1]["W"][1] + stride > T


@pytest.mark.parametrize("kw, name", [
    (dict(X=1.5), "X"), (dict(X=True), "X"), (dict(L_R=2.0), "L_R"), (dict(L_E=None), "L_E"),
    (dict(stride=np.float64(1.0)), "stride"), (dict(stride=False), "stride"),
])
def test_a_length_that_is_not_an_integer_is_refused(kw, name):
    """Failure: a window length or stride that is not an integer (a bool included) raises, naming it."""
    with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
        pg.splits(40, **{**URATE, **kw})


def test_numpy_integers_are_lengths():
    """Edge: numpy integers are accepted as the window lengths and the stride."""
    assert pg.splits(40, **{k: np.int64(v) for k, v in URATE.items()}) == pg.splits(40, **URATE)


# --- the change and the score -------------------------------------------------------------------------------

def test_the_change_by_hand():
    """Unit: a market's change is the test window's length times its mean there less its mean over the reference
    window: with Y[t, i] = (i + 1) t, over [4, 6) against [1, 4), 2 (4.5 - 2) (i + 1)."""
    Y = np.arange(8.0)[:, None] * np.arange(1.0, 4.0)[None, :]
    assert pg.change(Y, (1, 4), (4, 6)).tolist() == [5.0, 10.0, 15.0]


def test_the_score_by_hand():
    """Unit: the sum over the pairs of the squared difference of the two markets' changes."""
    delta = np.array([1.0, 4.0, 2.0, 7.0])
    assert pg.score(delta, [(0, 1), (2, 3)]) == 34.0
    assert pg.score(delta, [(0, 2), (1, 3)]) == 10.0


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10 ** 6), e=st.integers(-30, 30), j=st.integers(0, 22))
def test_the_change_ignores_market_levels_and_the_score_a_common_time_effect(seed, e, j):
    """Property: adding a level per market leaves every change as it was; adding a common time effect shifts every
    change by one amount, so no pairing's score moves; scaling the panel by 2^e scales the changes by 2^e and the
    scores by 4^e, exactly; neither the orientation of a pair nor the order of the pairs moves a score."""
    rng = np.random.default_rng(seed)
    Y = _panel(seed)
    s = pg.splits(40, **URATE)[j]
    delta = pg.change(Y, s["R"], s["W"])
    tol = 1e-12 * 3 * float(np.abs(Y).max() + 100.0)
    assert pg.change(Y + rng.normal(0, 50, 8), s["R"], s["W"]) == pytest.approx(delta, abs=tol)
    shifted = pg.change(Y + rng.normal(0, 50, (40, 1)), s["R"], s["W"])
    assert np.ptp(shifted - delta) <= 2 * tol
    perm = rng.permutation(8)
    pairs = [(int(perm[2 * k]), int(perm[2 * k + 1])) for k in range(4)]
    S = pg.score(delta, pairs)
    assert pg.score(shifted, pairs) == pytest.approx(S, rel=1e-9, abs=1e-9 * float(delta @ delta))
    assert np.array_equal(pg.change(Y * 2.0 ** e, s["R"], s["W"]), delta * 2.0 ** e)
    assert pg.score(delta * 2.0 ** e, pairs) == S * 4.0 ** e
    assert pg.score(delta, [(b, a) for a, b in pairs]) == S
    assert pg.score(delta, pairs[::-1]) == pytest.approx(S, rel=1e-14)


# --- the designs --------------------------------------------------------------------------------------------

def test_the_arms_present():
    """Unit: the totals, trajectory, index, loading and oracle designs always; the covariate trajectory design with
    covariates; the planted design with a mean path."""
    Y = _panel(0)
    s = pg.splits(40, **URATE)[0]
    assert set(pg.designs(Y, s)) == set(BASE)
    assert set(pg.designs(Y, s, cov=np.arange(8.0))) == {*BASE, "trajectory_cov"}
    assert set(pg.designs(Y, s, M=Y)) == {*BASE, "planted"}
    assert set(pg.designs(Y, s, cov=np.arange(8.0), M=Y)) == set(pg.ARMS)


def test_the_totals_design_pairs_neighbours_in_the_estimation_window_totals():
    """Unit: the totals design sorts the markets' totals over the estimation window and pairs neighbours; values
    before the window and after it do not enter."""
    rng = np.random.default_rng(5)
    Y = rng.normal(0, 100, (40, 4))
    s = pg.splits(40, **URATE)[5]
    assert s["E"] == (5, 17)
    Y[5:17] = 0.0
    Y[9] = [1.0, 10.0, 2.0, 11.0]
    assert pg.designs(Y, s)["total"] == [(0, 2), (1, 3)]


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), half=st.integers(1, 4), j=st.integers(0, 22), m=st.integers(0, 2))
def test_the_trajectory_designs_are_the_least_cost_pairings_of_the_estimation_window(seed, half, j, m):
    """Property: the trajectory cost of two markets is PANGEO's ss_res over the estimation window (the squared
    deviations of their gap from its mean), plus with m covariates the squared differences standardized by their
    population standard deviations; each trajectory design is the least-cost pairing of all those of up to 8
    markets, and the plain one ignores the covariates."""
    n = 2 * half
    Y = _panel(seed, n=n)
    cov = np.random.default_rng(seed + 1).normal(size=(n, m)) if m else None
    s = pg.splits(40, **URATE)[j]
    E = Y[s["E"][0]:s["E"][1]]
    W0 = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            g = E[:, i] - E[:, k]
            W0[i, k] = float(((g - g.mean()) ** 2).sum())
    Wc = W0 + (((cov[:, None, :] - cov[None, :, :]) / cov.std(axis=0)) ** 2).sum(-1) if m else W0
    for cv, W in ((None, W0), (cov, Wc)):
        got = pg.trajectory_costs(Y, s, cv)
        off = ~np.eye(n, dtype=bool)
        assert got[off] == pytest.approx(W[off], rel=1e-12, abs=1e-12 * float(W.max()))
    D = pg.designs(Y, s, cov=cov)
    best = lambda W: min(sum(W[a, b] for a, b in p) for p in _matchings(list(range(n))))  # noqa: E731
    assert sum(W0[a, b] for a, b in D["trajectory"]) == pytest.approx(best(W0), rel=1e-9, abs=1e-12)
    if m:
        assert sum(Wc[a, b] for a, b in D["trajectory_cov"]) == pytest.approx(best(Wc), rel=1e-9, abs=1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), half=st.integers(2, 4), j=st.integers(0, 22), m=st.integers(1, 2))
def test_on_parallel_paths_the_covariates_decide_the_covariate_design(seed, half, j, m):
    """Property: when the markets differ only in level, every gap is constant, every path cost is 0, and the
    covariate trajectory design is the pairing of least covariate penalty. On the panels above the path costs are
    large beside the penalty, so the pairing on the paths alone is often also the least-cost one with it, and only
    a panel whose paths tie can tell the two designs apart."""
    n = 2 * half
    rng = np.random.default_rng(seed)
    Y = rng.lognormal(3, 1, n)[None, :] + rng.normal(0, 5, (40, 1))
    cov = rng.normal(size=(n, m))
    s = pg.splits(40, **URATE)[j]
    assert np.abs(pg.trajectory_costs(Y, s)).max() < 1e-20
    P = (((cov[:, None, :] - cov[None, :, :]) / cov.std(axis=0)) ** 2).sum(-1)
    D = pg.designs(Y, s, cov=cov)
    best = min(sum(P[a, b] for a, b in p) for p in _matchings(list(range(n))))
    assert sum(P[a, b] for a, b in D["trajectory_cov"]) == pytest.approx(best, rel=1e-9)


def test_a_constant_covariate_adds_nothing():
    """Edge: a covariate equal in every market has a population standard deviation of 0, is standardized by 1
    instead, and adds nothing to any pair's cost."""
    Y = _panel(2)
    s = pg.splits(40, **URATE)[4]
    assert np.array_equal(pg.trajectory_costs(Y, s, np.full(8, 3.0)), pg.trajectory_costs(Y, s))


def test_the_features_by_hand():
    """Unit: at a window starting at period a, a market's level is its mean over [a - 2 L_R, a - L_R) and its
    change that level less its mean over the L_R periods before; with covariates the columns add each covariate,
    then each covariate times the level."""
    Y = np.arange(10.0)[:, None] ** 2 * np.array([1.0, 2.0])[None, :]
    assert pg.features(Y, 6, 2).tolist() == [[6.5, 6.0], [13.0, 12.0]]
    c = np.array([3.0, -1.0])
    assert pg.features(Y, 6, 2, c).tolist() == [[6.5, 6.0, 3.0, 19.5], [13.0, 12.0, -1.0, -13.0]]
    C = np.array([[3.0, 1.0], [-1.0, 2.0]])
    assert pg.features(Y, 6, 2, C).tolist() == [[6.5, 6.0, 3.0, 1.0, 19.5, 6.5], [13.0, 12.0, -1.0, 2.0, -13.0, 26.0]]


def test_the_training_rows_by_hand():
    """Unit: the training rows stack, newest window first and markets in order within a window, the features at
    each training window and the change over it against its own reference window, each less its mean over the
    markets in that window (a fixed effect per window): with Y[t, i] = (i + 1) t^2 and windows of one period, the
    split at period 7 trains on windows 5, 4 and 3, where the levels are 9, 4 and 1 times (i + 1), the changes 5,
    3 and 1 times it, and the targets 9, 7 and 5 times it."""
    Y = np.arange(12.0)[:, None] ** 2 * np.array([1.0, 2.0])[None, :]
    s = pg.splits(12, X=1, L_R=1, L_E=1, stride=1)[2]
    assert s["d"] == 7 and s["train"] == [5, 4, 3]
    F, y = pg.training(Y, s)
    assert F.tolist() == [[-4.5, -2.5], [4.5, 2.5], [-2.0, -1.5], [2.0, 1.5], [-0.5, -0.5], [0.5, 0.5]]
    assert y.tolist() == [-4.5, 4.5, -3.5, 3.5, -2.5, 2.5]


def test_the_index_is_the_fit_applied_at_the_split():
    """Unit: the index is the features at the split's test window times the least-squares slopes of the training
    rows, with and without covariates."""
    Y = _panel(3, n=10)
    c = np.random.default_rng(3).normal(size=10)
    s = pg.splits(40, **URATE)[9]
    for cov in (None, c):
        want = pg.features(Y, s["d"], 3, cov) @ pg.fit(*pg.training(Y, s, cov))
        assert np.array_equal(pg.index(Y, s, cov), want)
        assert pg.designs(Y, s, cov=cov)["index"] == sorted_pairing(want)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), j=st.integers(0, 22), with_cov=st.booleans())
def test_the_centred_fit_has_the_slopes_of_one_intercept_per_window(seed, j, with_cov):
    """Property: the slopes fitted on the rows centred within each training window are the slopes of the
    least-squares fit of the raw rows with one intercept per window, the fixed effects the docstring names."""
    rng = np.random.default_rng(seed)
    Y, c = _panel(seed, n=10), rng.normal(size=10)
    cov = c if with_cov else None
    s = pg.splits(40, **URATE)[j]
    L_R, X = 3, 3
    raw = np.vstack([pg.features(Y, a, L_R, cov) for a in s["train"]])
    y = np.concatenate([pg.change(Y, (a - L_R, a), (a, a + X)) for a in s["train"]])
    dummies = np.kron(np.eye(len(s["train"])), np.ones((10, 1)))
    want = np.linalg.lstsq(np.hstack([dummies, raw]), y, rcond=None)[0][len(s["train"]):]
    assert pg.fit(*pg.training(Y, s, cov)) == pytest.approx(want, rel=1e-7, abs=1e-9)


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 10 ** 6), rows=st.integers(5, 60), p=st.integers(1, 5))
def test_the_fit_recovers_an_exact_linear_index(seed, rows, p):
    """Property: when the targets are an exact linear function of features of full column rank, the least-squares
    fit returns its coefficients."""
    rng = np.random.default_rng(seed)
    F, beta = rng.normal(size=(rows, p)), rng.normal(size=p)
    assert pg.fit(F, F @ beta) == pytest.approx(beta, rel=1e-9, abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), j=st.integers(0, 22), with_cov=st.booleans())
def test_on_linear_trends_the_index_is_the_realized_change(seed, j, with_cov):
    """Property: on a noiseless panel of market-specific linear trends a + b t, every window's change is
    X (X + L_R) / (2 L_R) times the change feature (9 b with these windows), so the fit recovers that relation
    exactly: the index at the split equals the realized change, and the index design is the oracle's."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(100, 30, 10), rng.normal(0, 2, 10)
    Y = a[None, :] + b[None, :] * np.arange(40.0)[:, None]
    cov = rng.normal(size=10) if with_cov else None
    s = pg.splits(40, **URATE)[j]
    want = pg.change(Y, s["R"], s["W"])
    assert want == pytest.approx(9 * b, rel=1e-12, abs=1e-10)
    assert pg.index(Y, s, cov) == pytest.approx(want, rel=1e-8, abs=1e-8)
    D = pg.designs(Y, s, cov=cov)
    assert D["index"] == D["oracle"]


def test_the_planted_and_oracle_designs_sort_the_mean_and_the_realized_change():
    """Unit: the planted design sorts the mean path's change over the split's windows and pairs neighbours, the
    oracle the panel's own; with the panel as its own mean path the two coincide."""
    Y, M = _panel(4), _panel(5)
    s = pg.splits(40, **URATE)[11]
    D = pg.designs(Y, s, M=M)
    assert D["planted"] == sorted_pairing(pg.change(M, s["R"], s["W"]))
    assert D["oracle"] == sorted_pairing(pg.change(Y, s["R"], s["W"]))
    assert pg.designs(Y, s, M=Y)["planted"] == D["oracle"]


def test_the_loading_by_hand():
    """Unit: the loading is the first right singular vector of the training windows' changes, each window's row
    less its mean over the markets, signed so that its largest entry in absolute value is positive: with
    Y[t, i] = w_i t^2 every window's change is proportional to w = (1, 2, 4), so the loading is
    (-4, -1, 5) / sqrt(42), whatever each window's magnitude."""
    Y = np.arange(12.0)[:, None] ** 2 * np.array([1.0, 2.0, 4.0])[None, :]
    s = pg.splits(12, X=1, L_R=1, L_E=1, stride=1)[2]
    assert pg.loading(Y, s) == pytest.approx(np.array([-4.0, -1.0, 5.0]) / np.sqrt(42), rel=1e-12)
    assert pg.loading(-Y, s) == pytest.approx(np.array([-4.0, -1.0, 5.0]) / np.sqrt(42), rel=1e-12)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), j=st.integers(0, 22))
def test_on_one_factor_the_loading_design_is_the_oracle(seed, j):
    """Property: on a noiseless panel of a level per market plus a loading times a common factor, every window's
    change is the loading times a number of the window, of either sign; the loading is the centred loadings,
    normalized and signed, and its design is the oracle's at every split whose number is not 0."""
    rng = np.random.default_rng(seed)
    alpha, lam, f = rng.normal(100, 30, 10), rng.normal(1, 0.5, 10), rng.normal(0, 5, 40)
    Y = alpha[None, :] + f[:, None] * lam[None, :]
    s = pg.splits(40, **URATE)[j]
    v = (lam - lam.mean()) / np.linalg.norm(lam - lam.mean())
    v = v if v[np.argmax(np.abs(v))] > 0 else -v
    assert pg.loading(Y, s) == pytest.approx(v, rel=1e-8, abs=1e-10)
    D = pg.designs(Y, s)
    assert set(D["loading"]) == set(D["oracle"])


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), half=st.integers(1, 4), j=st.integers(0, 22))
def test_the_oracle_is_the_least_score_of_every_pairing(seed, half, j):
    """Property: pairing neighbours in the order of the realized changes gives the least score of all pairings of
    up to 8 markets (the exchange argument of ``pairs.py``), and no design scores below it."""
    n = 2 * half
    Y = _panel(seed, n=n)
    s = pg.splits(40, **URATE)[j]
    delta = pg.change(Y, s["R"], s["W"])
    D = pg.designs(Y, s, cov=np.arange(float(n)), M=_panel(seed + 1, n=n))
    least = pg.score(delta, D["oracle"])
    assert least == pytest.approx(min(pg.score(delta, m) for m in _matchings(list(range(n)))), rel=1e-12)
    for pairs in D.values():
        assert _is_pairing(pairs, n)
        assert pg.score(delta, pairs) >= least * (1 - 1e-12)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), j=st.integers(0, 22))
def test_no_design_reads_the_reference_or_test_window(seed, j):
    """Property: replacing every value from the reference window on (the reference window, the test window and
    every period after) leaves the totals, trajectory, index and loading designs as they were, with and without
    covariates; the planted design reads the mean path alone; the oracle is the sort of the new panel's change."""
    rng = np.random.default_rng(seed)
    Y, M, c = _panel(seed), _panel(seed + 1), rng.normal(size=8)
    s = pg.splits(40, **URATE)[j]
    Z = Y.copy()
    Z[s["R"][0]:] = rng.lognormal(3, 1, Z[s["R"][0]:].shape)
    D, D2 = pg.designs(Y, s, cov=c, M=M), pg.designs(Z, s, cov=c, M=M)
    for arm in ("total", "trajectory", "trajectory_cov", "index", "loading", "planted"):
        assert D2[arm] == D[arm], arm
    assert D2["oracle"] == sorted_pairing(pg.change(Z, s["R"], s["W"]))


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), j=st.integers(0, 22), e=st.integers(-20, 20))
def test_the_designs_ignore_a_common_time_effect_and_the_scale(seed, j, e):
    """Property: adding one amount to every market in each period, or scaling the panel by 2^e, leaves the totals,
    trajectory, index, loading and oracle designs as they were (centring within each training window removes the
    common shift there, and at the split it moves every market's index by one amount)."""
    rng = np.random.default_rng(seed)
    Y = _panel(seed)
    s = pg.splits(40, **URATE)[j]
    D = pg.designs(Y, s)
    for Z in (Y + rng.normal(0, 30, (40, 1)), Y * 2.0 ** e):
        assert pg.designs(Z, s) == D


def test_two_markets_have_one_pairing():
    """Edge: with two markets every design is the one pair, so every arm scores the same and every MDE ratio is 1."""
    Y, c, M = pg.simulate(2, 104, 1, growth_sd=0.1, rho=0.5, noise=1.0)
    rows = pg.study(Y, **WEEKLY, cov=c, M=M)
    assert all(len({r[a] for a in pg.ARMS}) == 1 for r in rows)
    assert all(v["min"] == v["max"] == 1.0 for v in pg.summary(rows).values())


def test_a_panel_constant_over_time_scores_zero_everywhere():
    """Edge: on markets constant over time every change is 0, the index fit has no signal (its minimum-norm
    solution is 0), every arm scores 0 and every MDE ratio is 1, a tie."""
    Y = np.tile(np.arange(1.0, 9.0), (40, 1))
    rows = pg.study(Y, **URATE, cov=np.arange(8.0) % 3, M=Y)
    assert all(r[a] == 0.0 for r in rows for a in pg.ARMS)
    s = pg.splits(40, **URATE)[0]
    assert np.array_equal(pg.index(Y, s), np.zeros(8))
    assert all(v == dict(median=1.0, min=1.0, max=1.0, above=0, splits=23) for v in pg.summary(rows).values())


# --- the simulated panels -----------------------------------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(1, 12), growth_sd=st.sampled_from([0.0, 0.1, 0.3]),
       rho=st.sampled_from([0.0, 0.5, 1.0]), size_sd=st.sampled_from([0.5, 1.0]),
       season=st.sampled_from([0.0, 0.2]))
def test_the_simulated_mean_path(seed, n, growth_sd, rho, size_sd, season):
    """Property: the mean path is a (1 + season sin(2 pi t / 52)) + a b t / 52 per market, with the size a its
    first period and the yearly growth b read off period 52; with rho = 1 the growth is 0.05 + growth_sd c exactly;
    the mean path and the covariate do not depend on the noise, and without noise the panel is its mean path; the
    same arguments give the same panel."""
    kw = dict(growth_sd=growth_sd, rho=rho, size_sd=size_sd, season=season)
    Y, c, M = pg.simulate(n, 60, seed, noise=1.0, **kw)
    assert Y.shape == M.shape == (60, n) and c.shape == (n,)
    a, b = M[0], M[52] / M[0] - 1
    t = np.arange(60.0)[:, None]
    want = a * (1 + season * np.sin(2 * np.pi * t / 52)) + a * b * t / 52
    assert M == pytest.approx(want, rel=1e-12, abs=1e-12 * float(np.abs(M).max()))
    if rho == 1.0:
        assert b == pytest.approx(0.05 + growth_sd * c, rel=1e-12, abs=1e-14)
    if growth_sd == 0.0:
        assert b == pytest.approx(np.full(n, 0.05), rel=1e-12)
    Y0, c0, M0 = pg.simulate(n, 60, seed, noise=0.0, **kw)
    assert np.array_equal(M0, M) and np.array_equal(c0, c) and np.array_equal(Y0, M0)
    Y1, c1, M1 = pg.simulate(n, 60, seed, noise=1.0, **kw)
    assert np.array_equal(Y1, Y) and np.array_equal(c1, c) and np.array_equal(M1, M)


def test_the_simulated_noise_is_scaled_autoregressive():
    """Unit: the noise is noise sqrt(a) times a stationary AR(1) series of coefficient phi and unit innovations:
    over 50 markets and 400 periods its lag-1 autocorrelation is within 0.03 of phi and its variance within 6% of
    1 / (1 - phi^2); the series starts at that variance (over 4,000 markets, within 8% at the first period)."""
    for phi in (0.0, 0.5, 0.8):
        Y, _, M = pg.simulate(50, 400, 9, growth_sd=0.1, rho=0.0, noise=2.0, phi=phi)
        e = (Y - M) / (2.0 * np.sqrt(M[0]))
        r = np.mean([np.corrcoef(e[1:, i], e[:-1, i])[0, 1] for i in range(50)])
        assert abs(r - phi) < 0.03
        assert e.var() == pytest.approx(1 / (1 - phi ** 2), rel=0.06)
    Y, _, M = pg.simulate(4000, 2, 9, growth_sd=0.1, rho=0.0, noise=1.0, phi=0.8)
    e0 = (Y[0] - M[0]) / np.sqrt(M[0])
    assert e0.var() == pytest.approx(1 / (1 - 0.8 ** 2), rel=0.08)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10 ** 6))
def test_without_growth_dispersion_the_planted_pairs_are_the_size_pairs(seed):
    """Property: with growth_sd = 0 every market's mean change at a split is its size times one number, so the
    planted design pairs neighbours in size wherever that number is not 0."""
    Y, _, M = pg.simulate(12, 104, seed, growth_sd=0.0, rho=0.0, noise=1.0)
    size_pairs = set(sorted_pairing(M[0]))
    for s in pg.splits(104, **WEEKLY):
        mult = pg.change(M, s["R"], s["W"]) / M[0]
        assert np.ptp(mult) <= 1e-9 * max(float(np.abs(mult).max()), 1e-6)
        if np.abs(mult).max() > 1e-6:
            assert set(pg.designs(Y, s, M=M)["planted"]) == size_pairs


@pytest.mark.parametrize("kw, match", [
    (dict(n=0), r"\bn must"), (dict(n=2.0), r"\bn must"), (dict(T=0), r"\bT must"), (dict(rho=1.5), "rho must"),
    (dict(rho=-1.01), "rho must"), (dict(phi=1.0), "phi must"), (dict(phi=-1.0), "phi must"),
    (dict(noise=-0.1), "noise must"), (dict(growth_sd=-0.1), "growth_sd must"), (dict(size_sd=-1.0), "size_sd must"),
    (dict(noise=np.nan), "noise must"),
])
def test_simulation_arguments_outside_their_range_are_refused(kw, match):
    """Failure: no markets or a count that is not an integer, no periods, a correlation outside [-1, 1], an AR
    coefficient outside (-1, 1) (the series would not be stationary) and a negative or missing noise, growth
    dispersion or size dispersion raise ValueError naming the argument."""
    args = dict(n=4, T=20, seed=0, growth_sd=0.1, rho=0.5, noise=1.0)
    with pytest.raises(ValueError, match=match):
        pg.simulate(**{**args, **kw})


# --- the study and the summary ------------------------------------------------------------------------------

def test_the_study_scores_every_arm_at_every_split():
    """Smoke and unit: one row per split in split order, with each arm's held-out score, the score of its design
    on the realized change; every score is finite and non-negative and the oracle's is the least."""
    Y, c, M = pg.simulate(12, 104, 3, growth_sd=0.1, rho=0.8, noise=1.0)
    rows = pg.study(Y, **WEEKLY, cov=c, M=M)
    sp = pg.splits(104, **WEEKLY)
    assert [r["d"] for r in rows] == [s["d"] for s in sp]
    for r, s in zip(rows, sp):
        assert list(r) == ["d", *pg.ARMS]
        D = pg.designs(Y, s, cov=c, M=M)
        delta = pg.change(Y, s["R"], s["W"])
        for arm in pg.ARMS:
            assert r[arm] == pg.score(delta, D[arm])
            assert np.isfinite(r[arm]) and r["oracle"] <= r[arm] * (1 + 1e-12)
    assert list(pg.study(Y, **WEEKLY)[0]) == ["d", *BASE]


@pytest.mark.parametrize("a, b, want", [(4.0, 1.0, 2.0), (1.0, 4.0, 0.5), (0.0, 0.0, 1.0), (3.0, 0.0, np.inf),
                                        (0.0, 2.0, 0.0)])
def test_the_mde_ratio(a, b, want):
    """Unit: the ratio of two designs' held-out MDEs is the square root of the ratio of their scores; two zero
    scores tie at 1, and a positive score against a zero one is infinitely worse."""
    assert pg.ratio(a, b) == want


def test_the_summary_by_hand():
    """Unit: per arm, in the rows' order, the median, least and greatest MDE ratio to the base arm over the splits,
    the number of splits where it is above 1 (worse than the base), and the number of splits."""
    rows = [dict(d=0, total=4.0, index=1.0, oracle=0.25), dict(d=1, total=4.0, index=9.0, oracle=1.0),
            dict(d=2, total=1.0, index=4.0, oracle=1.0)]
    S = pg.summary(rows)
    assert list(S) == ["total", "index", "oracle"]
    assert S["total"] == dict(median=1.0, min=1.0, max=1.0, above=0, splits=3)
    assert S["index"] == dict(median=1.5, min=0.5, max=2.0, above=2, splits=3)
    assert S["oracle"] == dict(median=0.5, min=0.25, max=1.0, above=0, splits=3)
    assert pg.summary(rows, base="index")["total"] == dict(median=np.sqrt(4 / 9), min=0.5, max=2.0, above=1,
                                                          splits=3)


@settings(max_examples=150, deadline=None)
@given(scores=st.lists(st.tuples(*[st.sampled_from([0.0, 0.25, 1.0, 2.0, 9.0])] * 3), min_size=1, max_size=9))
def test_the_summary_orders_and_counts(scores):
    """Property: over rows with zero and repeated scores, each arm's least ratio is at most its median and the
    median at most its greatest, the count above 1 is the number of rows whose ratio exceeds 1, and the base arm
    against itself is 1 at every row."""
    rows = [dict(d=k, total=a, index=b, oracle=c) for k, (a, b, c) in enumerate(scores)]
    for base in ("total", "index", "oracle"):
        S = pg.summary(rows, base=base)
        assert S[base] == dict(median=1.0, min=1.0, max=1.0, above=0, splits=len(rows))
        for arm, v in S.items():
            r = [pg.ratio(row[arm], row[base]) for row in rows]
            assert v["min"] <= v["median"] <= v["max"] and v["splits"] == len(rows)
            assert v["above"] == sum(x > 1 for x in r) and (v["min"], v["max"]) == (min(r), max(r))


def test_a_summary_of_nothing_or_of_an_unknown_base_is_refused():
    """Failure: a summary of no rows, or against an arm the rows do not hold, raises ValueError."""
    with pytest.raises(ValueError, match="no rows"):
        pg.summary([])
    with pytest.raises(ValueError, match="planted"):
        pg.summary([dict(d=0, total=1.0, index=2.0)], base="planted")


# --- failures -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape, match", [
    ((40,), "two-dimensional"), ((2, 40, 4), "two-dimensional"), ((40, 3), "even number"), ((40, 0), "even number"),
])
def test_a_panel_that_cannot_be_paired_is_refused(shape, match):
    """Failure: a panel that is not periods by markets, or whose markets do not form pairs (an odd count, or none),
    raises ValueError from the study and from the designs alike."""
    Y = np.ones(shape)
    with pytest.raises(ValueError, match=match):
        pg.study(Y, **URATE)
    with pytest.raises(ValueError, match=match):
        pg.designs(Y, pg.splits(40, **URATE)[0])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_non_finite_cell_is_refused_with_its_place(value):
    """Failure: a missing or infinite cell is reported with its period and market."""
    Y = _panel(0)
    Y[17, 3] = value
    with pytest.raises(ValueError, match="period 17, market 3"):
        pg.study(Y, **URATE)


@pytest.mark.parametrize("kw, match", [
    (dict(cov=np.ones(7)), "covariates"), (dict(cov=np.ones((8, 2, 1))), "covariates"),
    (dict(cov=np.r_[np.ones(7), np.nan]), "covariates"), (dict(M=np.ones((40, 6))), "mean path"),
    (dict(M=np.ones((39, 8))), "mean path"), (dict(M=np.full((40, 8), np.inf)), "mean path"),
])
def test_covariates_and_a_mean_path_must_match_the_panel(kw, match):
    """Failure: covariates not one row (or one value) per market, or not finite, and a mean path not the panel's
    shape, or not finite, raise ValueError naming them."""
    with pytest.raises(ValueError, match=match):
        pg.study(_panel(0), **URATE, **kw)


def test_a_panel_too_short_for_a_split_is_refused():
    """Failure (treatment at the start): a panel whose first test window would end past its last period has no
    split, and the study raises."""
    with pytest.raises(ValueError, match="no split fits"):
        pg.study(_panel(0, T=17), **URATE)
    assert len(pg.study(_panel(0, T=18), **URATE)) == 1
