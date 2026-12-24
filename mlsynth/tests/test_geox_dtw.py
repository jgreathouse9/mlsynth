"""GEOX's ``dtw`` option: neighbours ranked by a blend of DTW distance and correlation.

GeoLift's ``GeoLiftMarketSelection(dtw = w)`` ranks each market's neighbours by
``MarketMatching::best_matches`` when ``w > 0``: a dynamic time warping distance
under a Sakoe-Chiba band of half-width 1, a Pearson correlation, and a weighted
blend of the two ranks. GEOX takes the same weight.

Gold in ``benchmarks/studies/geolift_dtw/gold/`` is the output of GeoLift's own
``MarketSelection`` on ``basedata/geolift_market_data.csv`` (the study's
``reference.R``). The kernel is also held to a full-table dynamic programme that
shares no code with it, and the compiled and array forms to each other.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

from mlsynth import GEOX
from mlsynth.config_models import GEOXConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.geox_helpers import dtw as kernel
from mlsynth.utils.geox_helpers.candidates import generate_candidate_markets
from mlsynth.utils.geox_helpers.similarity import (
    rank_markets, rank_markets_by_correlation, rank_markets_by_dtw)

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "benchmarks" / "studies" / "geolift_dtw" / "gold"
PANEL = ROOT / "basedata" / "geolift_market_data.csv"
WEIGHTS = (0.25, 0.5, 0.75, 1)


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(PANEL)


@pytest.fixture(scope="module")
def wide(panel):
    out = panel.pivot(index="date", columns="location", values="Y").sort_index()
    return out[sorted(out.columns)]


def _gold(tag, weight):
    return pd.read_csv(GOLD / f"best_controls_{tag}_{weight}.csv",
                       header=None).to_numpy()


def _table(ranked):
    return np.column_stack([ranked.index.to_numpy(), ranked.to_numpy()])


def _full_table_dtw(x, y, band=1):
    """Banded symmetric2 DTW by the textbook full table, one pair at a time."""
    n, m = len(x), len(y)
    cost = np.full((n, m), np.inf)
    for i in range(n):
        for j in range(m):
            if abs(i - j) > band:
                continue
            d = abs(x[i] - y[j])
            if i == 0 and j == 0:
                cost[i, j] = d
                continue
            best = np.inf
            if i > 0 and j > 0:
                best = min(best, cost[i - 1, j - 1] + 2.0 * d)
            if i > 0:
                best = min(best, cost[i - 1, j] + d)
            if j > 0:
                best = min(best, cost[i, j - 1] + d)
            cost[i, j] = best
    return cost[n - 1, m - 1]


values = st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False)
panels = hnp.arrays(dtype=float, elements=values,
                    shape=st.tuples(st.integers(1, 12), st.integers(1, 6)))
KERNELS = pytest.mark.parametrize(
    "distances", [kernel.banded_dtw_distances, kernel._distances_numpy],
    ids=["dispatch", "numpy"])


def _frame(Y):
    return pd.DataFrame(Y, columns=[f"m{k}" for k in range(Y.shape[1])])


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------

class TestKernel:
    @KERNELS
    def test_smoke(self, distances):
        out = distances(np.array([[1.0, 2.0], [2.0, 2.0], [3.0, 5.0], [4.0, 1.0]]))
        assert out.shape == (2, 2)
        assert np.isfinite(out).all()

    def test_the_compiled_kernel_is_the_one_dispatched(self, monkeypatch):
        calls = []
        real = kernel._distances_compiled
        monkeypatch.setattr(kernel, "_distances_compiled", lambda paths: calls.append(paths.shape) or real(paths))
        monkeypatch.setattr(kernel, "_distances_numpy", lambda Y: pytest.fail("the numpy form ran"))
        kernel.banded_dtw_distances(np.array([[1.0, 2.0], [2.0, 2.0], [3.0, 5.0], [4.0, 1.0]]))
        assert calls == [(2, 4)]

    @KERNELS
    @settings(max_examples=60, deadline=None)
    @given(Y=panels)
    def test_equals_the_full_table_programme(self, distances, Y):
        ours = distances(Y)
        for a in range(Y.shape[1]):
            for b in range(Y.shape[1]):
                assert ours[a, b] == _full_table_dtw(Y[:, a], Y[:, b])

    @settings(max_examples=60, deadline=None)
    @given(Y=panels)
    def test_compiled_and_array_forms_agree_to_the_last_bit(self, Y):
        assert (kernel.banded_dtw_distances(Y) == kernel._distances_numpy(Y)).all()

    @KERNELS
    @settings(max_examples=60, deadline=None)
    @given(Y=panels)
    def test_symmetric_zero_on_the_diagonal_and_under_the_diagonal_path(
            self, distances, Y):
        ours = distances(Y)
        assert (ours == ours.T).all()
        assert (np.diag(ours) == 0).all()
        # the diagonal path lies inside the band: d(0,0) + 2 sum_{i>0} d(i,i)
        gap = np.abs(Y[:, :, None] - Y[:, None, :])
        diagonal_path = gap[0] + 2.0 * gap[1:].sum(axis=0)
        assert (ours <= diagonal_path * (1 + 1e-12)).all()

    @KERNELS
    def test_takes_the_warp_when_it_is_cheaper(self, distances):
        x = np.array([0.0, 10.0, 0.0, 0.0, 0.0])
        y = np.array([0.0, 0.0, 10.0, 0.0, 0.0])      # x delayed one period
        assert distances(np.column_stack([x, y]))[0, 1] == 0.0

    @KERNELS
    def test_a_delay_of_two_periods_is_outside_the_band(self, distances):
        x = np.array([0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
        y = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0])
        assert distances(np.column_stack([x, y]))[0, 1] > 0.0

    @KERNELS
    def test_one_period_is_the_one_cell(self, distances):
        row = np.array([1.0, 4.0, -2.0])
        assert (distances(row[None, :]) == np.abs(np.subtract.outer(row, row))).all()

    @KERNELS
    def test_one_market_and_no_markets(self, distances):
        assert distances(np.arange(5.0)[:, None]).tolist() == [[0.0]]
        assert distances(np.empty((4, 0))).shape == (0, 0)

    @KERNELS
    def test_no_periods_is_no_distance(self, distances):
        assert (distances(np.empty((0, 3))) == np.zeros((3, 3))).all()

    @KERNELS
    def test_input_is_not_modified_and_layout_does_not_matter(self, distances):
        rng = np.random.default_rng(3)
        Y = rng.normal(size=(9, 4))
        before = Y.copy()
        first = distances(Y)
        assert (Y == before).all()
        assert (distances(np.asfortranarray(Y)) == first).all()
        assert (distances(Y[::1, ::-1])[::-1, ::-1] == first).all()


# ---------------------------------------------------------------------------
# The ranking, against the R reference
# ---------------------------------------------------------------------------

class TestAgainstGeoLift:
    @pytest.mark.parametrize("weight", WEIGHTS)
    def test_table_equals_marketselection_cell_for_cell(self, wide, weight):
        ours = rank_markets_by_dtw(wide, float(weight))
        assert (_gold("all", weight) == _table(ours)).all()

    @pytest.mark.parametrize("weight", WEIGHTS)
    def test_ranks_are_formed_among_the_eligible_markets(self, wide, weight):
        """GeoLift drops ``exclude_markets`` before ranking, and the blend of two
        ranks moves when a market leaves, so the exclusion is not a filter on
        the full table."""
        pool = [c for c in wide.columns if c != "honolulu"]
        ours = rank_markets_by_dtw(wide, float(weight), eligible=pool)
        assert (ours.loc[pool].iloc[:, -1] == "honolulu").all()
        kept = ours.loc[pool].iloc[:, :-1]
        assert (_gold("excl", weight) == _table(kept)).all()

    def test_the_exclusion_changes_the_order_at_a_blended_weight(self, wide):
        pool = [c for c in wide.columns if c != "honolulu"]
        among = rank_markets_by_dtw(wide, 0.25, eligible=pool).loc[pool].iloc[:, :-1]
        filtered = np.array([[u for u in row if u != "honolulu"]
                             for row in rank_markets_by_dtw(wide, 0.25).loc[pool].to_numpy()])
        assert (among.to_numpy() != filtered).any()

    @pytest.mark.parametrize("tag,drop", [("all", ()), ("excl", ("honolulu",))])
    def test_weight_zero_is_the_correlation_ranking(self, wide, tag, drop):
        sub = wide[[c for c in wide.columns if c not in drop]]
        assert (_gold(tag, 0) == _table(rank_markets(sub, dtw=0.0))).all()


# ---------------------------------------------------------------------------
# The ranking's invariants
# ---------------------------------------------------------------------------

weights = st.floats(0.0, 1.0, exclude_min=True)


class TestRanking:
    def test_smoke(self, wide):
        ranked = rank_markets_by_dtw(wide, 0.5)
        assert ranked.shape == (40, 39)
        assert list(ranked.index) == list(wide.columns)
        assert list(ranked.columns) == list(range(1, 40))
        assert ranked.columns.name == "rank"

    @settings(max_examples=60, deadline=None)
    @given(Y=panels.filter(lambda a: a.shape[1] >= 2), weight=weights,
           data=st.data())
    def test_every_row_lists_every_other_market_once(self, Y, weight, data):
        frame = _frame(Y)
        pool = data.draw(st.one_of(st.none(), st.lists(
            st.sampled_from(list(frame.columns)), unique=True)))
        ranked = rank_markets_by_dtw(frame, weight, eligible=pool)
        for anchor, row in ranked.iterrows():
            assert sorted(row.tolist() + [anchor]) == sorted(frame.columns)

    @settings(max_examples=60, deadline=None)
    @given(Y=panels.filter(lambda a: a.shape[1] >= 3), weight=weights,
           data=st.data())
    def test_eligible_rows_equal_the_ranking_of_the_eligible_panel(
            self, Y, weight, data):
        frame = _frame(Y)
        pool = data.draw(st.lists(st.sampled_from(list(frame.columns)),
                                  unique=True, min_size=2))
        pool = [c for c in frame.columns if c in pool]          # column order
        alone = rank_markets_by_dtw(frame[pool], weight)
        among = rank_markets_by_dtw(frame, weight, eligible=pool)
        n = len(pool) - 1
        assert (among.loc[pool].iloc[:, :n].to_numpy() == alone.to_numpy()).all()
        outside = [c for c in frame.columns if c not in pool]
        for anchor in pool:                     # the rest trail, in column order
            assert among.loc[anchor].iloc[n:].tolist() == outside
        for anchor in outside:                  # an outsider ranks the pool first
            assert sorted(among.loc[anchor].iloc[:len(pool)]) == sorted(pool)

    @settings(max_examples=60, deadline=None)
    @given(Y=panels.filter(lambda a: a.shape[1] >= 2),
           power=st.integers(-8, 8))
    def test_weight_one_orders_by_distance_and_ignores_the_scale(self, Y, power):
        frame = _frame(Y)
        ranked = rank_markets_by_dtw(frame, 1.0)
        D = kernel.banded_dtw_distances(Y)
        for a, anchor in enumerate(frame.columns):
            row = [list(frame.columns).index(u) for u in ranked.loc[anchor]]
            assert (np.diff(D[a, row]) >= 0).all()
        scaled = rank_markets_by_dtw(frame * 2.0 ** power, 1.0)   # exact scaling
        assert (scaled.to_numpy() == ranked.to_numpy()).all()

    def test_ties_keep_column_order(self):
        base = [1.0, 3.0, 2.0, 5.0, 4.0]
        frame = pd.DataFrame({"a": base, "z": [v + 1 for v in base],
                              "b": [v + 1 for v in base]})
        assert rank_markets_by_dtw(frame, 0.5).loc["a"].tolist() == ["z", "b"]

    def test_a_constant_market_is_ranked_and_last_on_correlation(self, wide):
        """The reference drops a constant market from the table. Here its
        distance is measured like any other and its undefined correlation
        ranks last, as in the correlation ranking."""
        frame = wide.iloc[:, :6].astype(float)
        flat = frame.columns[2]
        frame[flat] = float(frame.iloc[:, 0].mean())
        ranked = rank_markets_by_dtw(frame, 1e-9)       # all but pure correlation
        for anchor in frame.columns:
            if anchor != flat:
                assert ranked.loc[anchor].iloc[-1] == flat
        assert sorted(ranked.loc[flat]) == sorted(c for c in frame if c != flat)

    def test_dispatch(self, wide):
        sub = wide.iloc[:, :8]
        assert rank_markets(sub).equals(rank_markets_by_correlation(sub))
        assert rank_markets(sub, dtw=0.0).equals(rank_markets_by_correlation(sub))
        assert rank_markets(sub, dtw=0.5).equals(rank_markets_by_dtw(sub, 0.5))
        pool = list(sub.columns[:5])
        assert rank_markets(sub, dtw=0.5, eligible=pool).equals(
            rank_markets_by_dtw(sub, 0.5, eligible=pool))

    def test_single_neighbour(self):
        frame = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [2.0, 1.0, 3.0]})
        ranked = rank_markets_by_dtw(frame, 1.0)
        assert ranked.loc["a"].tolist() == ["b"] and ranked.loc["b"].tolist() == ["a"]

    def test_no_eligible_markets_leaves_column_order(self):
        frame = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [2.0, 1.0, 3.0],
                              "c": [0.0, 5.0, 1.0]})
        ranked = rank_markets_by_dtw(frame, 1.0, eligible=[])
        assert ranked.loc["b"].tolist() == ["a", "c"]


class TestRankingFailures:
    @pytest.mark.parametrize("weight", [0.0, -0.1, 1.5, float("nan"), float("inf")])
    def test_weight_outside_the_dtw_branch(self, wide, weight):
        with pytest.raises(MlsynthConfigError, match="dtw"):
            rank_markets_by_dtw(wide, weight)

    @pytest.mark.parametrize("weight", [-0.1, 1.5, float("nan")])
    def test_dispatch_refuses_a_weight_outside_the_unit_interval(self, wide, weight):
        with pytest.raises(MlsynthConfigError, match="dtw"):
            rank_markets(wide, dtw=weight)

    def test_fewer_than_two_markets(self, wide):
        with pytest.raises(MlsynthDataError, match="at least 2"):
            rank_markets_by_dtw(wide.iloc[:, :1], 1.0)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_outcomes(self, wide, bad):
        frame = wide.iloc[:, :5].astype(float)
        frame.iloc[3, 1] = bad
        with pytest.raises(MlsynthDataError, match="finite"):
            rank_markets_by_dtw(frame, 1.0)

    def test_unknown_eligible_market(self, wide):
        with pytest.raises(MlsynthConfigError, match="atlantis"):
            rank_markets_by_dtw(wide, 1.0, eligible=["chicago", "atlantis"])


# ---------------------------------------------------------------------------
# The config field and the estimator
# ---------------------------------------------------------------------------

def _config(panel, **kw):
    args = dict(df=panel, unitid="location", time="date", outcome="Y",
                treatment_size=2, durations=[10], effect_sizes=[0.0, 0.2],
                n_backtests=1, n_draws=15, seed=0, n_validation_backtests=0)
    args.update(kw)
    return GEOXConfig(**args)


def _nominated(result):
    return {frozenset(c.units) for c in result.search.candidates}


class TestConfig:
    def test_default_is_the_correlation_ranking(self, panel):
        assert _config(panel).dtw == 0.0

    @pytest.mark.parametrize("weight", [0.0, 0.3, 1.0, 1])
    def test_accepts_the_unit_interval(self, panel, weight):
        assert _config(panel, dtw=weight).dtw == float(weight)

    @pytest.mark.parametrize("weight", [-0.01, 1.01, float("nan"), float("inf")])
    def test_refuses_a_weight_outside_it(self, panel, weight):
        with pytest.raises(MlsynthConfigError, match="dtw"):
            _config(panel, dtw=weight)


class TestEstimator:
    def test_smoke(self, panel):
        result = GEOX(_config(panel, dtw=1.0)).fit()
        assert result.selected_units is not None
        assert len(result.selected_units) == 2
        assert np.isfinite(result.search.winner.pre_rmspe)

    @pytest.mark.parametrize("weight,size", [(1, 4), (0.25, 5), (0.5, 3)])
    def test_nominates_the_regions_geolift_does(self, panel, weight, size):
        """Chicago forced in, honolulu out: the walkthrough's restrictions. The
        expected regions are built from R's ranked table the way GeoLift builds
        them, each anchor with its nearest ``size - 1`` neighbours."""
        gold = _gold("excl", weight)
        expected = {frozenset(row[:size]) for row in gold
                    if "chicago" in row[:size]}
        result = GEOX(_config(panel, dtw=float(weight), treatment_size=size,
                              to_be_treated=["chicago"],
                              not_to_be_treated=["honolulu"])).fit()
        assert _nominated(result) == expected

    def test_weight_zero_leaves_the_design_unchanged(self, panel):
        kw = dict(treatment_size=3, to_be_treated=["chicago"],
                  not_to_be_treated=["honolulu"])
        default = GEOX(_config(panel, **kw)).fit()
        zero = GEOX(_config(panel, dtw=0.0, **kw)).fit()
        assert _nominated(default) == _nominated(zero)
        assert default.selected_units == zero.selected_units

    def test_the_weight_changes_what_is_nominated(self, panel):
        kw = dict(treatment_size=4, to_be_treated=["chicago"],
                  not_to_be_treated=["honolulu"])
        assert (_nominated(GEOX(_config(panel, **kw)).fit())
                != _nominated(GEOX(_config(panel, dtw=1.0, **kw)).fit()))

    def test_size_ineligible_markets_leave_the_ranking_too(self, panel):
        """A market outside the size band is treated like an excluded one: the
        ranks are formed among the markets that can be treated."""
        sized = panel.copy()
        totals = sized.groupby("location")["Y"].transform("sum")
        sized["size"] = totals
        cut = float(np.sort(sized.groupby("location")["Y"].sum())[-6])
        result = GEOX(_config(sized, dtw=0.25, treatment_size=3,
                              size_col="size", max_size=cut)).fit()
        wide = sized.pivot(index="date", columns="location", values="Y").sort_index()
        small = [c for c in wide.columns if wide[c].sum() <= cut]
        expected = set(generate_candidate_markets(
            rank_markets_by_dtw(wide[small], 0.25), 3))
        assert _nominated(result) == expected
