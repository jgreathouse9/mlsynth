"""PANGEO's ``separate_threshold``: which entries of ``adjacency`` ``separate_halves`` reads as a border.

``separate_halves`` keeps two markets out of opposite halves of one pair when their ``adjacency`` entry is above
``separate_threshold``. At the default, 0, that is every positive entry: a table of border lengths, where a zero
means no border. A table of commuting flows has a positive entry for almost every two markets, and at 0 the rule
would keep almost every two markets apart; a threshold in the table's units names the flows that count.

The rule is one comparison, ``W > threshold`` (:func:`.border.kept_apart`), strict so that 0 is the rule the setting
had before the threshold. Everything after it (the scorer, the matcher, the streamed search) is
``separate_halves``'s own and is tested in ``test_pangeo_separate_halves.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers.border import kept_apart
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import (
    PangeoExcludedUnitWarning,
    PangeoHeuristicFallbackWarning,
    PangeoNoDesignError,
)


def _panel(n, T=24, seed=0):
    return make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T, seed=seed)


def _config(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    return cfg


def _fit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        warnings.simplefilter("ignore", PangeoHeuristicFallbackWarning)
        return PANGEO(_config(df, **kw)).fit()


def _halves(res):
    return sorted(tuple(sorted((tuple(sorted(p.treatment)), tuple(sorted(p.control)))))
                  for d in res.arm_designs.values() for p in d.pairs)


def _largest_across(res, flows):
    """The largest entry of ``flows`` between two markets in opposite halves of one pair."""
    return max(float(flows.loc[a, b]) for d in res.arm_designs.values() for p in d.pairs
               for a in p.treatment for b in p.control)


def _flows(labels, seed=0):
    """A dense symmetric table: every two markets exchange a positive flow, as commuting tables do."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    F = rng.lognormal(0.0, 1.5, size=(n, n))
    F = F + F.T
    np.fill_diagonal(F, 0.0)
    return pd.DataFrame(F, index=labels, columns=labels)


def _between_the_plain_halves(df, value=1.0):
    """The plain design, and a table whose only positive entries, all ``value``, lie between the halves of its
    pairs: the plain design breaks every one of them."""
    labels = sorted(df["unit"].unique())
    plain = _fit(df)
    adj = pd.DataFrame(0.0, index=labels, columns=labels)
    for d in plain.arm_designs.values():
        for p in d.pairs:
            for a in p.treatment:
                for b in p.control:
                    adj.loc[a, b] = adj.loc[b, a] = value
    return plain, adj


# --------------------------------------------------------------------------- smoke

def test_smoke_a_flow_table_with_a_threshold_keeps_the_large_flows_apart():
    df = _panel(12)
    labels = sorted(df["unit"].unique())
    flows = _flows(labels)
    off = flows.to_numpy()[np.triu_indices(len(labels), 1)]
    tau = float(np.quantile(off, 0.8))
    res = _fit(df, adjacency=flows, separate_halves=True, separate_threshold=tau)
    assert _largest_across(res, flows) <= tau
    assert res.metadata["separate_halves"] is True
    assert res.metadata["separate_threshold"] == tau
    assert res.metadata["separated_pairs"] == int((off > tau).sum())
    assert all(np.isfinite(d.total_gap_variance) for d in res.arm_designs.values())


# --------------------------------------------------------------------------- the rule

def test_the_rule_is_a_strict_comparison():
    W = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    assert np.array_equal(kept_apart(W, 0.0), W > 0)
    assert np.array_equal(kept_apart(W, 2.0), np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=bool))
    assert not kept_apart(W, 3.0).any()


@st.composite
def _tables(draw):
    n = draw(st.integers(1, 7))
    vals = draw(st.lists(st.floats(0.0, 1e12, allow_nan=False, allow_infinity=False, allow_subnormal=True),
                         min_size=n * n, max_size=n * n))
    W = np.array(vals).reshape(n, n)
    return np.maximum(W, W.T)


@settings(max_examples=300, deadline=None)
@given(W=_tables(), t=st.floats(0.0, 1e12, allow_nan=False), t2=st.floats(0.0, 1e12, allow_nan=False))
def test_the_rule_over_tables_and_thresholds(W, t, t2):
    # Over every symmetric non-negative table and threshold: a boolean matrix of the table's shape, symmetric, true
    # exactly where the entry is above the threshold; a higher threshold keeps no new pair apart; 0 is "positive";
    # nothing is above the largest entry.
    out = kept_apart(W, t)
    assert out.dtype == bool and out.shape == W.shape
    assert np.array_equal(out, out.T)
    assert np.array_equal(out, W > t)
    lo, hi = min(t, t2), max(t, t2)
    assert not (kept_apart(W, hi) & ~kept_apart(W, lo)).any()
    assert np.array_equal(kept_apart(W, 0.0), W > 0)
    assert not kept_apart(W, float(W.max())).any()


@pytest.mark.parametrize("bad", [-1.0, -1e-300, float("nan"), float("inf"), float("-inf")])
def test_the_rule_refuses_a_threshold_that_is_not_finite_and_non_negative(bad):
    with pytest.raises(MlsynthConfigError, match="separate_threshold"):
        kept_apart(np.zeros((2, 2)), bad)


# --------------------------------------------------------------------------- the estimator

def test_the_default_threshold_is_zero_and_is_the_rule_without_one():
    assert PANGEOConfig.model_fields["separate_threshold"].default == 0.0
    df = _panel(12)
    plain, adj = _between_the_plain_halves(df)
    before = _fit(df, adjacency=adj, separate_halves=True)
    at_zero = _fit(df, adjacency=adj, separate_halves=True, separate_threshold=0.0)
    assert _halves(before) == _halves(at_zero) != _halves(plain)
    assert before.metadata["separate_threshold"] == 0.0


def test_an_entry_at_the_threshold_is_not_kept_apart_and_one_above_it_is():
    df = _panel(12)
    plain, adj = _between_the_plain_halves(df, value=5.0)
    at = _fit(df, adjacency=adj, separate_halves=True, separate_threshold=5.0)
    assert _halves(at) == _halves(plain)
    assert at.metadata["separated_pairs"] == 0
    below = _fit(df, adjacency=adj, separate_halves=True, separate_threshold=float(np.nextafter(5.0, 0.0)))
    assert _halves(below) != _halves(plain)
    assert _largest_across(below, adj) == 0.0


def test_the_threshold_reaches_every_arm():
    df = make_seasonal_sales_panel(units_per_arm=8, arms=("A", "B"), T=24, seed=0)
    labels = sorted(df["unit"].unique())
    flows = _flows(labels, seed=1)
    tau = float(np.quantile(flows.to_numpy()[np.triu_indices(len(labels), 1)], 0.7))
    res = _fit(df, adjacency=flows, separate_halves=True, separate_threshold=tau)
    assert len(res.arm_designs) == 2
    assert _largest_across(res, flows) <= tau


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), q=st.floats(0.5, 0.95))
def test_no_pair_of_a_design_has_a_flow_above_the_threshold_between_its_halves(seed, q):
    # Over flow tables and thresholds at which a design exists: the design keeps every flow above the threshold out
    # of the space between a pair's halves, and counts the market pairs the threshold names.
    df = _panel(10)
    labels = sorted(df["unit"].unique())
    flows = _flows(labels, seed=seed)
    off = flows.to_numpy()[np.triu_indices(len(labels), 1)]
    tau = float(np.quantile(off, q))
    try:
        res = _fit(df, adjacency=flows, separate_halves=True, separate_threshold=tau)
    except PangeoNoDesignError:
        return                                           # no design keeps these apart: separate_halves's own refusal
    assert _largest_across(res, flows) <= tau
    assert res.metadata["separated_pairs"] == int((off > tau).sum())


# --------------------------------------------------------------------------- edge

def test_a_threshold_above_every_entry_keeps_nothing_apart():
    df = _panel(12)
    plain, adj = _between_the_plain_halves(df)
    res = _fit(df, adjacency=adj, separate_halves=True, separate_threshold=1e9)
    assert _halves(res) == _halves(plain)
    assert res.metadata["separated_pairs"] == 0


def test_a_table_with_no_design_at_zero_has_one_past_its_entries():
    # Every two markets exchange a flow: at 0 no pair can be formed, and past the largest flow every pair can.
    df = _panel(6)
    labels = sorted(df["unit"].unique())
    flows = _flows(labels)
    with pytest.raises(PangeoNoDesignError, match="no design of arm 'A'"):
        _fit(df, adjacency=flows, separate_halves=True)
    res = _fit(df, adjacency=flows, separate_halves=True, separate_threshold=float(flows.to_numpy().max()))
    assert _halves(res) == _halves(_fit(df))


def test_without_separate_halves_the_result_names_no_threshold():
    df = _panel(8)
    labels = sorted(df["unit"].unique())
    res = _fit(df, adjacency=_flows(labels))
    assert res.metadata["separate_halves"] is False
    assert res.metadata["separate_threshold"] is None
    assert res.metadata["separated_pairs"] is None


def test_the_count_is_over_the_panels_markets_only():
    # A table naming markets the panel lacks: their flows are not counted.
    df = _panel(8)
    labels = sorted(df["unit"].unique())
    wide = labels + ["elsewhere-1", "elsewhere-2"]
    flows = _flows(wide, seed=2)
    inner = flows.loc[labels, labels].to_numpy()[np.triu_indices(len(labels), 1)]
    tau = float(np.quantile(inner, 0.75))
    res = _fit(df, adjacency=flows, separate_halves=True, separate_threshold=tau)
    assert res.metadata["separated_pairs"] == int((inner > tau).sum())


def test_a_markets_flow_to_itself_is_neither_counted_nor_kept_apart():
    # Commuting tables carry the workers who live and work in one market on the diagonal, the largest entries of
    # the table. The diagonal is not a pair of markets.
    df = _panel(8)
    labels = sorted(df["unit"].unique())
    flows = _flows(labels, seed=3)
    off = flows.to_numpy()[np.triu_indices(len(labels), 1)]
    tau = float(np.quantile(off, 0.75))
    plain = _fit(df, adjacency=flows, separate_halves=True, separate_threshold=tau)
    stay = flows.copy()
    for u in labels:
        stay.loc[u, u] = 1e6
    res = _fit(df, adjacency=stay, separate_halves=True, separate_threshold=tau)
    assert _halves(res) == _halves(plain)
    assert res.metadata["separated_pairs"] == int((off > tau).sum())


# --------------------------------------------------------------------------- failure

@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "0.5", True, None])
def test_a_threshold_that_is_not_a_finite_non_negative_number_is_refused(bad):
    df = _panel(4)
    labels = sorted(df["unit"].unique())
    with pytest.raises(MlsynthConfigError, match="separate_threshold"):
        PANGEO(_config(df, adjacency=_flows(labels), separate_halves=True, separate_threshold=bad))


def test_a_threshold_without_separate_halves_is_refused():
    df = _panel(4)
    labels = sorted(df["unit"].unique())
    with pytest.raises(MlsynthConfigError, match="separate_threshold is read only with separate_halves"):
        PANGEO(_config(df, adjacency=_flows(labels), separate_threshold=2.0))


def test_an_integer_threshold_is_a_number():
    df = _panel(4)
    labels = sorted(df["unit"].unique())
    est = PANGEO(_config(df, adjacency=_flows(labels), separate_halves=True, separate_threshold=3))
    assert est.config.separate_threshold == 3.0
