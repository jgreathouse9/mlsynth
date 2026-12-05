"""PANGEO's border share: how much of an arm's shared border separates a treated market from a control market.

Given ``adjacency`` (a square matrix of border lengths between markets, indexed and columned by market), every arm
reports the share of the border between two of its designed markets that has a treated market on one side and a
control market on the other. Over the coins a border scores 1 between the two halves of one pair, 0 inside one half,
and 1/2 between two pairs, whose coins are independent; the expected share is the length-weighted mean of those
scores. The realized share reads the drawn coins. The tests pin the hand-worked cases, the expected share as the mean
of the realized share over every coin draw, the borders the measure leaves out (to excluded markets, to other arms,
to markets outside the panel, the diagonal), and every refusal of a malformed matrix.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import border
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import BorderShareReport, PangeoExcludedUnitWarning


# --------------------------------------------------------------------------- fixtures

def _panel(n, T=24, seed=0, arms=("A",)):
    return make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)


def _grid(labels, width, seed=0):
    """Markets on a grid of ``width`` columns, each border to the right and below of a random positive length."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    W = np.zeros((n, n))
    for i in range(n):
        for j in (i + 1, i + width):
            if j < n and (j != i + 1 or (i + 1) % width):
                W[i, j] = W[j, i] = rng.uniform(1.0, 10.0)
    return pd.DataFrame(W, index=list(labels), columns=list(labels))


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return PANGEO(cfg).fit()


def _share_from_assignment(res, adjacency, arm):
    """The realized share computed independently: borders between two of the arm's assigned markets."""
    design = res.arm_designs[arm]
    side = {u: "t" for u in design.treatment_units} | {u: "c" for u in design.control_units}
    cut = total = 0.0
    for a, b in itertools.combinations(side, 2):
        w = float(adjacency.loc[a, b])
        total += w
        cut += w * (side[a] != side[b])
    return cut / total


def _line(lengths):
    """Markets 0..n on a line, the border between i and i + 1 of length ``lengths[i]``."""
    n = len(lengths) + 1
    W = np.zeros((n, n))
    for i, w in enumerate(lengths):
        W[i, i + 1] = W[i + 1, i] = w
    return W


def _idx(*xs):
    return np.asarray(xs, dtype=int)


# --------------------------------------------------------------------------- smoke

def test_a_design_with_adjacency_reports_its_border_share():
    df = _panel(12)
    adj = _grid(sorted(df["unit"].unique()), width=4)
    res = _fit(df, adjacency=adj)
    rep = res.border_share["A"]
    assert isinstance(rep, BorderShareReport)
    for v in (rep.expected, rep.realized, rep.across_halves, rep.within_halves, rep.between_pairs):
        assert np.isfinite(v) and 0.0 <= v <= 1.0
    assert rep.n_borders == 17                                    # a 3 x 4 grid: 3 * 3 across + 2 * 4 down
    assert rep.total_border == pytest.approx(np.triu(adj.to_numpy(), 1).sum())


def test_no_adjacency_means_no_border_share():
    assert _fit(_panel(8)).border_share == {}


# --------------------------------------------------------------------------- unit: the hand-worked cases

def test_two_pairs_on_a_line():
    # 0 - 1 - 2 - 3 with lengths 1, 2, 3: pairs {0 | 1} and {2 | 3}.
    W = _line([1.0, 2.0, 3.0])
    rep = border.border_share([(_idx(0), _idx(1)), (_idx(2), _idx(3))], W)
    assert rep.across_halves == pytest.approx(4 / 6)              # 0-1 and 2-3 separate the halves of a pair
    assert rep.within_halves == 0.0
    assert rep.between_pairs == pytest.approx(2 / 6)              # 1-2 joins two pairs
    assert rep.expected == pytest.approx(4 / 6 + 1 / 6)
    assert rep.realized == pytest.approx(1.0)                     # treated {0, 2}: every border separates
    flipped = border.border_share([(_idx(0), _idx(1)), (_idx(3), _idx(2))], W)
    assert flipped.realized == pytest.approx(4 / 6)               # treated {0, 3}: 1-2 is control on both sides
    assert flipped.expected == pytest.approx(rep.expected)
    assert rep.total_border == pytest.approx(6.0) and rep.n_borders == 3


def test_a_border_inside_one_half_never_separates():
    # 0 - 1 - 2 - 3 with lengths 5, 1, 1: one pair {0, 1 | 2, 3}.
    W = _line([5.0, 1.0, 1.0])
    rep = border.border_share([(_idx(0, 1), _idx(2, 3))], W)
    assert rep.within_halves == pytest.approx(6 / 7)              # 0-1 and 2-3
    assert rep.across_halves == pytest.approx(1 / 7)              # 1-2
    assert rep.between_pairs == 0.0
    assert rep.expected == pytest.approx(1 / 7) and rep.realized == pytest.approx(1 / 7)


def test_the_parts_add_up_and_the_expectation_halves_the_between_part():
    W = _line([1.0, 2.0, 3.0, 4.0, 5.0])
    rep = border.border_share([(_idx(0, 2), _idx(1)), (_idx(4), _idx(3, 5))], W)
    assert rep.across_halves + rep.within_halves + rep.between_pairs == pytest.approx(1.0)
    assert rep.expected == pytest.approx(rep.across_halves + rep.between_pairs / 2)


def test_the_diagonal_is_not_a_border():
    W = _line([1.0, 2.0, 3.0])
    groups = [(_idx(0), _idx(1)), (_idx(2), _idx(3))]
    D = W + np.diag([7.0, 7.0, 7.0, 7.0])
    assert border.border_share(groups, D) == border.border_share(groups, W)


def test_a_border_to_a_market_outside_the_design_is_left_out():
    # Market 4 borders 3 with a long border but is in no pair (an odd arm's excluded market, or another arm's).
    W = _line([1.0, 2.0, 3.0, 50.0])
    rep = border.border_share([(_idx(0), _idx(1)), (_idx(2), _idx(3))], W)
    assert rep.total_border == pytest.approx(6.0) and rep.n_borders == 3
    assert rep == border.border_share([(_idx(0), _idx(1)), (_idx(2), _idx(3))], _line([1.0, 2.0, 3.0]))


def test_a_zero_length_entry_is_not_a_border():
    W = _line([1.0, 0.0, 3.0])
    rep = border.border_share([(_idx(0), _idx(1)), (_idx(2), _idx(3))], W)
    assert rep.n_borders == 2 and rep.between_pairs == 0.0 and rep.expected == pytest.approx(1.0)


# --------------------------------------------------------------------------- properties

@st.composite
def _designs(draw):
    """A symmetric matrix of non-negative border lengths with zeros, a design of 1-4 pairs over some of its
    markets (halves of 1-2 markets), and the markets left out of it."""
    G = draw(st.integers(1, 4))
    halves = [(draw(st.integers(1, 2)), draw(st.integers(1, 2))) for _ in range(G)]
    used = sum(a + b for a, b in halves)
    n = used + draw(st.integers(0, 2))
    lengths = draw(st.lists(st.sampled_from([0.0, 0.0, 0.5, 1.0, 2.5, 7.0]),
                            min_size=n * (n - 1) // 2, max_size=n * (n - 1) // 2))
    W = np.zeros((n, n))
    W[np.triu_indices(n, 1)] = lengths
    W = W + W.T
    order = draw(st.permutations(range(n)))
    groups, k = [], 0
    for a, b in halves:
        groups.append((np.asarray(order[k:k + a]), np.asarray(order[k + a:k + a + b])))
        k += a + b
    return W, groups


def _flip(groups, coins):
    return [(c, t) if f else (t, c) for (t, c), f in zip(groups, coins)]


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_designs())
def test_the_expected_share_is_the_mean_of_the_realized_share_over_every_coin_draw(design):
    W, groups = design
    rep = border.border_share(groups, W)
    if rep.n_borders == 0:
        assert np.isnan(rep.expected) and np.isnan(rep.realized) and rep.total_border == 0.0
        return
    draws = [border.border_share(_flip(groups, coins), W)
             for coins in itertools.product([False, True], repeat=len(groups))]
    assert rep.expected == pytest.approx(np.mean([d.realized for d in draws]), abs=1e-12)
    for d in draws:                                               # the coins move the realized share only
        assert (d.expected, d.across_halves, d.within_halves, d.between_pairs) == pytest.approx(
            (rep.expected, rep.across_halves, rep.within_halves, rep.between_pairs), abs=1e-12)
    for v in (rep.expected, rep.realized, rep.across_halves, rep.within_halves, rep.between_pairs):
        assert 0.0 <= v <= 1.0
    assert rep.across_halves + rep.within_halves + rep.between_pairs == pytest.approx(1.0)
    assert rep.expected == pytest.approx(rep.across_halves + rep.between_pairs / 2)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_designs(), st.data())
def test_the_share_ignores_labels_scale_and_flipping_every_coin(design, data):
    W, groups = design
    rep = border.border_share(groups, W)
    n = W.shape[0]
    perm = np.asarray(data.draw(st.permutations(range(n))))       # market i becomes market perm[i]
    Wp = np.empty_like(W)
    Wp[np.ix_(perm, perm)] = W
    relabelled = border.border_share([(perm[t], perm[c]) for t, c in groups], Wp)
    scaled = border.border_share(groups, 3.5 * W)
    all_flipped = border.border_share(_flip(groups, [True] * len(groups)), W)
    for other in (relabelled, scaled, all_flipped):
        assert other.n_borders == rep.n_borders
        assert (other.expected, other.realized, other.across_halves, other.within_halves,
                other.between_pairs) == pytest.approx((rep.expected, rep.realized, rep.across_halves,
                                                       rep.within_halves, rep.between_pairs), abs=1e-12,
                                                      nan_ok=True)


@st.composite
def _matrices(draw):
    """A valid adjacency matrix, and one defect (or none) planted in it."""
    n = draw(st.integers(2, 6))
    W = np.zeros((n, n))
    W[np.triu_indices(n, 1)] = draw(st.lists(st.sampled_from([0.0, 1.0, 2.5]), min_size=n * (n - 1) // 2,
                                             max_size=n * (n - 1) // 2))
    W = W + W.T
    labels = [f"m{i}" for i in range(n)]
    i, j = draw(st.permutations(range(n)))[:2]
    defect = draw(st.sampled_from([None, "negative", "asymmetric", "nan", "inf", "labels", "duplicate"]))
    if defect == "negative":
        W[i, j] = W[j, i] = -1.0
    elif defect == "asymmetric":
        W[i, j] = W[j, i] + 0.5
    elif defect == "nan":
        W[i, j] = W[j, i] = np.nan
    elif defect == "inf":
        W[i, j] = W[j, i] = np.inf
    cols = list(labels)
    if defect == "labels":
        cols[j] = "elsewhere"
    elif defect == "duplicate":
        labels[j] = cols[j] = labels[i]
    return pd.DataFrame(W, index=labels, columns=cols), defect


@settings(max_examples=300, deadline=None)
@given(_matrices())
def test_the_config_accepts_a_matrix_exactly_when_it_has_no_defect(case):
    adj, defect = case
    if defect is None:
        border.check_adjacency(adj)
    else:
        with pytest.raises(ValueError):
            border.check_adjacency(adj)


# --------------------------------------------------------------------------- the estimator

def test_the_realized_share_reads_the_assignment_and_the_expected_share_ignores_the_seed():
    df = _panel(12, seed=3)
    adj = _grid(sorted(df["unit"].unique()), width=4, seed=1)
    reps = []
    for seed in range(6):
        res = _fit(df, adjacency=adj, assignment_seed=seed)
        rep = res.border_share["A"]
        assert rep.realized == pytest.approx(_share_from_assignment(res, adj, "A"))
        reps.append(rep)
    assert len({round(r.expected, 12) for r in reps}) == 1
    assert len({round(r.realized, 12) for r in reps}) > 1


def test_an_odd_arm_leaves_its_excluded_market_out_of_the_measure():
    df = _panel(9, seed=2)
    labels = sorted(df["unit"].unique())
    adj = _grid(labels, width=3, seed=4)
    res = _fit(df, adjacency=adj, max_supergeo_size=1)
    (out,) = res.arm_designs["A"].excluded_units
    kept = [u for u in labels if u != out]
    rep = res.border_share["A"]
    assert rep.total_border == pytest.approx(np.triu(adj.loc[kept, kept].to_numpy(), 1).sum())
    assert rep.realized == pytest.approx(_share_from_assignment(res, adj, "A"))


def test_each_arm_is_measured_on_its_own_borders():
    df = _panel(8, arms=("A", "B"), seed=5)
    labels = sorted(df["unit"].unique())                          # A0..A7, B0..B7 on a 4-column grid
    adj = _grid(labels, width=4, seed=2)
    res = _fit(df, adjacency=adj)
    assert set(res.border_share) == {"A", "B"}
    for arm in ("A", "B"):
        mine = [u for u in labels if u.startswith(arm)]
        assert res.border_share[arm].total_border == pytest.approx(
            np.triu(adj.loc[mine, mine].to_numpy(), 1).sum())
        assert res.border_share[arm].realized == pytest.approx(_share_from_assignment(res, adj, arm))


def test_a_larger_map_is_accepted_and_its_other_markets_ignored():
    df = _panel(8)
    labels = sorted(df["unit"].unique())
    big = _grid(labels + [f"Z{i}" for i in range(4)], width=4, seed=6)
    res = _fit(df, adjacency=big)
    assert res.border_share["A"] == _fit(df, adjacency=big.loc[labels, labels]).border_share["A"]


def test_an_arm_with_no_border_between_its_markets_reports_no_share():
    df = _panel(8)
    labels = sorted(df["unit"].unique())
    rep = _fit(df, adjacency=pd.DataFrame(0.0, index=labels, columns=labels)).border_share["A"]
    assert rep.n_borders == 0 and rep.total_border == 0.0
    assert all(np.isnan(v) for v in (rep.expected, rep.realized, rep.across_halves, rep.within_halves,
                                      rep.between_pairs))


def test_a_single_pair_has_no_border_between_pairs():
    df = _panel(2)
    labels = sorted(df["unit"].unique())
    rep = _fit(df, adjacency=_grid(labels, width=2), max_supergeo_size=1).border_share["A"]
    assert rep.between_pairs == 0.0 and rep.expected == pytest.approx(1.0) and rep.realized == pytest.approx(1.0)


def test_integer_market_ids_are_matched():
    df = _panel(8)
    df["unit"] = df["unit"].str[1:].astype(int)
    adj = _grid(list(range(8)), width=4)
    rep = _fit(df, adjacency=adj).border_share["A"]
    assert rep.n_borders == 10


# --------------------------------------------------------------------------- refusals

def test_a_panel_market_missing_from_the_matrix_is_refused_before_the_design(monkeypatch):
    df = _panel(8)
    labels = sorted(df["unit"].unique())
    adj = _grid(labels, width=4).drop(index="A3", columns="A3")

    def _no_solve(**kw):
        raise AssertionError("the design ran before the adjacency was checked against the panel")

    monkeypatch.setattr("mlsynth.estimators.pangeo.run_pangeo", _no_solve)
    with pytest.raises(MlsynthDataError, match="A3"):
        _fit(df, adjacency=adj)


@pytest.mark.parametrize("defect, match", [
    ("negative", "negative"), ("asymmetric", "symmetric"), ("nan", "finite"), ("inf", "finite"),
    ("labels", "same markets"), ("duplicate", "more than once"), ("text", "numbers"),
])
def test_the_config_refuses_a_malformed_matrix_and_says_why(defect, match):
    df = _panel(4)
    labels = sorted(df["unit"].unique())
    adj = _grid(labels, width=2)
    if defect == "negative":
        adj.loc["A0", "A1"] = adj.loc["A1", "A0"] = -2.0
    elif defect == "asymmetric":
        adj.loc["A0", "A1"] += 1.0
    elif defect == "nan":
        adj.loc["A0", "A1"] = adj.loc["A1", "A0"] = np.nan
    elif defect == "inf":
        adj.loc["A0", "A1"] = adj.loc["A1", "A0"] = np.inf
    elif defect == "labels":
        adj.columns = ["A0", "A1", "A2", "Q9"]
    elif defect == "duplicate":
        adj.index = adj.columns = ["A0", "A1", "A2", "A2"]
    elif defect == "text":
        adj = adj.astype(object)
        adj.loc["A0", "A1"] = adj.loc["A1", "A0"] = "long"
    with pytest.raises(MlsynthConfigError, match=match):
        _fit(df, adjacency=adj)


def test_the_config_names_the_unequal_pair():
    labels = ["x", "y", "z"]
    adj = pd.DataFrame([[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], index=labels, columns=labels)
    with pytest.raises(ValueError, match=r"'y'.*'z'|'z'.*'y'"):
        border.check_adjacency(adj)


def test_the_config_refuses_a_matrix_that_is_not_a_dataframe():
    df = _panel(4)
    with pytest.raises(MlsynthConfigError):
        _fit(df, adjacency=np.eye(4))


def test_the_config_keeps_a_valid_matrix():
    df = _panel(4)
    adj = _grid(sorted(df["unit"].unique()), width=2)
    cfg = PANGEOConfig(df=df, outcome="sales", arm="arm", unitid="unit", time="time", adjacency=adj)
    assert cfg.adjacency is adj


def test_the_callers_matrix_is_left_as_given():
    df = _panel(8)
    labels = sorted(df["unit"].unique())
    adj = _grid(labels, width=4) + pd.DataFrame(np.eye(8), index=labels, columns=labels)
    before = adj.copy()
    _fit(df, adjacency=adj)
    pd.testing.assert_frame_equal(adj, before)
