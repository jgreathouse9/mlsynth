"""PANGEO's distance term: ``coordinates`` and ``distance_weight``.

With each market's latitude and longitude, a pair pays ``distance_weight (d / s_d)^2`` beside its trajectory cost,
``d`` the distance between its halves' centroids and ``s_d`` the root mean square distance of the panel's markets
from their own centroid. Positions are taken as points on the unit sphere, where the squared straight-line distance
between two centroids is a sum of three squared mean differences, so the term is the covariate penalty on three
columns with one scale and one weight (:mod:`.distance`), and every solver that takes covariates takes it.

The tests pin the geometry (unit vectors, the chord against the great-circle angle, the scale), the term's value
(the design is the cheapest under trajectory cost plus the term, against brute force and against the covariate
channel it is built from), what is reported (a pair's distance in kilometres, the scale, the weight, and no
coordinate among the covariates), and what is refused.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError, MlsynthDataError
from mlsynth.utils.pangeo_helpers import distance as dist
from mlsynth.utils.pangeo_helpers.pipeline import run_pangeo
from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import (
    PangeoExcludedUnitWarning,
    PangeoHeuristicFallbackWarning,
)

R = dist.EARTH_RADIUS_KM


def _panel(n, T=24, seed=0, where=None, **kw):
    """A one-arm panel with a latitude and a longitude a market, in the contiguous United States' ranges."""
    df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T, seed=seed, **kw)
    units = sorted(df["unit"].unique())
    if where is None:
        rng = np.random.default_rng(seed + 991)
        where = np.c_[rng.uniform(25.0, 49.0, len(units)), rng.uniform(-124.0, -67.0, len(units))]
    lat = dict(zip(units, np.asarray(where)[:, 0]))
    lon = dict(zip(units, np.asarray(where)[:, 1]))
    return df.assign(lat=df["unit"].map(lat).astype(float), lon=df["unit"].map(lon).astype(float))


def _config(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 1,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    return cfg


def _fit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        warnings.simplefilter("ignore", PangeoHeuristicFallbackWarning)
        return PANGEO(_config(df, **kw)).fit()


def _pairs(res):
    return [p for d in res.arm_designs.values() for p in d.pairs]


def _halves(res):
    return sorted(tuple(sorted((tuple(sorted(p.treatment)), tuple(sorted(p.control))))) for p in _pairs(res))


def _places(df):
    """Each market's unit vector, by name."""
    one = df.groupby("unit")[["lat", "lon"]].first()
    return dict(zip(one.index, dist.chord_coordinates(one["lat"].to_numpy(), one["lon"].to_numpy())))


def _scale(df):
    return dist.distance_scale(np.array(list(_places(df).values())))


def _trajectory(res):
    return sum(p.gap_variance for p in _pairs(res))


def _squared_distance(res, df):
    """The sum over pairs of the squared standardized distance between the halves' centroids, from the names."""
    at, s = _places(df), _scale(df)
    return sum(float(np.sum((np.mean([at[u] for u in p.treatment], axis=0)
                             - np.mean([at[u] for u in p.control], axis=0)) ** 2)) / s ** 2 for p in _pairs(res))


def _haversine(lat1, lon1, lat2, lon2):
    """The great-circle angle between two points, in radians."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * math.asin(min(1.0, math.sqrt(h)))


_LAT = st.floats(-90.0, 90.0, allow_nan=False)
_LON = st.floats(-180.0, 180.0, allow_nan=False)


# ---- smoke ---------------------------------------------------------------------------------------------------------

def test_a_fit_with_coordinates_reports_each_pairs_distance():
    df = _panel(8)
    res = _fit(df, coordinates=["lat", "lon"])
    pairs = _pairs(res)
    assert len(pairs) == 4
    assert all(p.centroid_distance_km is not None and np.isfinite(p.centroid_distance_km)
               and p.centroid_distance_km > 0 for p in pairs)
    assert res.metadata["coordinates"] == ["lat", "lon"]
    assert res.metadata["distance_weight"] == 0.0     # the default: the distances are reported, no cost changes
    assert _halves(res) == _halves(_fit(df))
    assert res.metadata["distance_scale_km"] == pytest.approx(R * _scale(df))
    assert res.metadata["mean_centroid_distance_km"] == pytest.approx(
        np.mean([p.centroid_distance_km for p in pairs]))


def test_a_fit_without_coordinates_reports_no_distance():
    res = _fit(_panel(8))
    assert all(p.centroid_distance_km is None for p in _pairs(res))
    assert res.metadata["coordinates"] is None
    assert res.metadata["distance_weight"] is None
    assert res.metadata["distance_scale_km"] is None
    assert res.metadata["mean_centroid_distance_km"] is None


# ---- the geometry --------------------------------------------------------------------------------------------------

def test_known_points_on_the_sphere():
    xyz = dist.chord_coordinates([0.0, 0.0, 90.0, -90.0, 0.0], [0.0, 90.0, 37.0, -12.0, 180.0])
    np.testing.assert_allclose(xyz, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [-1, 0, 0]], atol=1e-15)


@given(lat=_LAT, lon=_LON)
def test_every_position_is_a_unit_vector(lat, lon):
    xyz = dist.chord_coordinates([lat], [lon])
    assert xyz.shape == (1, 3)
    assert float(np.linalg.norm(xyz[0])) == pytest.approx(1.0, abs=1e-12)


@given(lat1=_LAT, lon1=_LON, lat2=_LAT, lon2=_LON)
def test_the_chord_is_twice_the_sine_of_half_the_great_circle_angle(lat1, lon1, lat2, lon2):
    xyz = dist.chord_coordinates([lat1, lat2], [lon1, lon2])
    chord = float(np.linalg.norm(xyz[0] - xyz[1]))
    assert chord == pytest.approx(2.0 * math.sin(_haversine(lat1, lon1, lat2, lon2) / 2.0), abs=1e-7)


@given(st.lists(st.tuples(_LAT, _LON), min_size=2, max_size=12))
def test_the_scale_is_the_root_mean_square_distance_from_the_centroid(points):
    xyz = dist.chord_coordinates([p[0] for p in points], [p[1] for p in points])
    s = dist.distance_scale(xyz)
    spread = float(np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1))))
    assert s == pytest.approx(spread if spread > 1e-12 else 1.0, rel=1e-12, abs=0.0)
    assert s > 0.0


def test_markets_in_one_place_have_scale_one():
    xyz = dist.chord_coordinates([40.0] * 5, [-100.0] * 5)
    assert dist.distance_scale(xyz) == 1.0


@given(st.lists(st.tuples(st.floats(-80.0, 80.0), st.floats(-170.0, 150.0)), min_size=2, max_size=10, unique=True),
       st.floats(0.0, 25.0))
def test_turning_the_map_about_the_pole_changes_no_distance(points, turn):
    lat = [p[0] for p in points]
    a = dist.chord_coordinates(lat, [p[1] for p in points])
    b = dist.chord_coordinates(lat, [p[1] + turn for p in points])
    assert dist.distance_scale(a) == pytest.approx(dist.distance_scale(b), rel=1e-9)
    np.testing.assert_allclose(np.linalg.norm(a[:, None] - a[None], axis=2),
                               np.linalg.norm(b[:, None] - b[None], axis=2), atol=1e-12)


def test_the_distance_between_centroids_weights_each_market():
    xyz = dist.chord_coordinates([30.0, 40.0, 45.0], [-90.0, -100.0, -80.0])
    plain = dist.centroid_distance(xyz, [0, 1], [2])
    assert plain == pytest.approx(float(np.linalg.norm((xyz[0] + xyz[1]) / 2 - xyz[2])))
    heavy = dist.centroid_distance(xyz, [0, 1], [2], unit_weights=np.array([3.0, 1.0, 5.0]))
    assert heavy == pytest.approx(float(np.linalg.norm((3 * xyz[0] + xyz[1]) / 4 - xyz[2])))
    assert heavy != pytest.approx(plain)


def test_the_cost_columns_carry_one_scale_and_one_weight():
    xyz = dist.chord_coordinates([30.0, 40.0, 45.0, 33.0], [-90.0, -100.0, -80.0, -117.0])
    cols, scales, weights = dist.cost_columns(xyz, 2.5)
    assert cols is xyz or np.array_equal(cols, xyz)
    np.testing.assert_array_equal(scales, np.full(3, dist.distance_scale(xyz)))
    np.testing.assert_array_equal(weights, np.full(3, 2.5))


# ---- what is reported ----------------------------------------------------------------------------------------------

def test_a_pairs_distance_is_the_straight_line_between_its_markets():
    df = _panel(8)
    at = _places(df)
    for p in _pairs(_fit(df, coordinates=["lat", "lon"])):
        (a,), (b,) = p.treatment, p.control
        assert p.centroid_distance_km == pytest.approx(R * float(np.linalg.norm(at[a] - at[b])), rel=1e-12)


def test_a_pair_of_two_cities_is_a_known_distance_apart():
    # New York and Los Angeles are 3,936 km apart along the great circle; the straight line is shorter by the
    # chord's factor sin(x)/x at half the angle, 3,873 km.
    df = _panel(2, where=[[40.7128, -74.0060], [34.0522, -118.2437]])
    (p,) = _pairs(_fit(df, coordinates=["lat", "lon"]))
    angle = _haversine(40.7128, -74.0060, 34.0522, -118.2437)
    assert R * angle == pytest.approx(3936.0, abs=2.0)
    assert p.centroid_distance_km == pytest.approx(2.0 * R * math.sin(angle / 2.0), rel=1e-9)
    assert p.centroid_distance_km == pytest.approx(3873.0, abs=2.0)


def test_a_half_of_two_markets_sits_at_their_centroid():
    df = _panel(8)
    at = _places(df)
    res = _fit(df, coordinates=["lat", "lon"], max_supergeo_size=2)
    assert any(len(p.treatment) + len(p.control) > 2 for p in _pairs(res))
    for p in _pairs(res):
        gap = np.mean([at[u] for u in p.treatment], axis=0) - np.mean([at[u] for u in p.control], axis=0)
        assert p.centroid_distance_km == pytest.approx(R * float(np.linalg.norm(gap)), rel=1e-12)


def test_a_weighted_design_reports_the_weighted_centroids():
    df = _panel(8)
    units = sorted(df["unit"].unique())
    pop = dict(zip(units, np.random.default_rng(5).uniform(1.0, 9.0, len(units))))
    df = df.assign(pop=df["unit"].map(pop))
    at = _places(df)
    res = _fit(df, coordinates=["lat", "lon"], max_supergeo_size=2, weight_col="pop")
    assert any(len(p.treatment) + len(p.control) > 2 for p in _pairs(res))
    for p in _pairs(res):
        ca = np.average([at[u] for u in p.treatment], axis=0, weights=[pop[u] for u in p.treatment])
        cb = np.average([at[u] for u in p.control], axis=0, weights=[pop[u] for u in p.control])
        assert p.centroid_distance_km == pytest.approx(R * float(np.linalg.norm(ca - cb)), rel=1e-12)


@pytest.mark.parametrize("weight", [0.0, 2.0])
def test_the_coordinates_are_not_listed_among_the_covariates(weight):
    # At a positive weight the cost reads three more columns; the report names the user's covariates and no others.
    df = _panel(8, covariates=True)
    kw = dict(coordinates=["lat", "lon"], distance_weight=weight)
    res = _fit(df, covariates=["population", "income"], **kw)
    assert res.metadata["covariates"] == ["population", "income"]
    for p in _pairs(res):
        assert sorted(p.covariate_smd) == ["income", "population"]
    alone = _fit(df, **kw)
    assert alone.metadata["covariates"] is None
    assert all(p.covariate_smd == {} for p in _pairs(alone))


def test_a_priced_designs_balance_is_read_on_the_users_columns_and_scales():
    # With the term priced, each reported difference is still the halves' covariate gap over the covariate's own
    # scale: the distance columns and their one scale stay out of it.
    df = _panel(8, covariates=True)
    res = _fit(df, coordinates=["lat", "lon"], distance_weight=2.0, covariates=["population", "income"])
    one = df.groupby("unit")[["population", "income"]].first()
    scale = one.std(ddof=0)
    for p in _pairs(res):
        gap = one.loc[p.treatment].mean() - one.loc[p.control].mean()
        for name in ("population", "income"):
            assert abs(p.covariate_smd[name]) == pytest.approx(abs(gap[name]) / scale[name], rel=1e-9)


def test_the_covariates_balance_is_the_one_reported_without_coordinates():
    # The same design read with and without coordinates has the same standardized differences: the coordinates'
    # columns and scale stay out of the covariates'.
    df = _panel(8, covariates=True)
    kw = dict(covariates=["population", "income"])
    plain = _fit(df, **kw)
    near = _fit(df, coordinates=["lat", "lon"], distance_weight=0.0, **kw)
    assert _halves(plain) == _halves(near)
    for p, q in zip(sorted(_pairs(plain), key=lambda x: sorted(x.treatment + x.control)),
                    sorted(_pairs(near), key=lambda x: sorted(x.treatment + x.control))):
        assert {k: abs(v) for k, v in p.covariate_smd.items()} == pytest.approx(
            {k: abs(v) for k, v in q.covariate_smd.items()})


# ---- the term's value ----------------------------------------------------------------------------------------------

def test_a_weight_of_zero_reports_distances_and_changes_no_design():
    df = _panel(10)
    plain = _fit(df)
    reported = _fit(df, coordinates=["lat", "lon"], distance_weight=0.0)
    assert _halves(plain) == _halves(reported)
    assert _trajectory(plain) == pytest.approx(_trajectory(reported), rel=1e-12)
    assert all(p.centroid_distance_km > 0 for p in _pairs(reported))
    assert reported.metadata["distance_weight"] == 0.0


def test_a_weight_of_zero_keeps_the_totals_closed_form():
    df = _panel(10)
    kw = dict(objective="supergeo_total", coordinates=["lat", "lon"])
    assert "closed form" in _fit(df, distance_weight=0.0, **kw).metadata["solver"]
    assert "closed form" not in _fit(df, distance_weight=1.0, **kw).metadata["solver"]
    assert "closed form" in _fit(df, **kw).metadata["solver"]


def _matchings(items):
    """Every way to pair off an even number of items."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for k, other in enumerate(rest):
        for tail in _matchings(rest[:k] + rest[k + 1:]):
            yield [(first, other)] + tail


def test_a_heavy_weight_pairs_each_market_with_its_nearest_matching():
    df = _panel(8)
    at = _places(df)
    units = sorted(at)
    best = min(_matchings(units), key=lambda m: sum(float(np.sum((at[a] - at[b]) ** 2)) for a, b in m))
    res = _fit(df, coordinates=["lat", "lon"], distance_weight=1e12)
    assert _halves(res) == sorted(tuple(sorted(((a,), (b,)))) for a, b in best)


@pytest.mark.parametrize("weight", [0.5, 20.0, 2000.0])
def test_the_design_is_the_cheapest_under_trajectory_cost_plus_the_term(weight):
    # Eight markets pair off 105 ways; the design returned is the least of trajectory cost + weight (d / s_d)^2.
    df = _panel(8)
    inputs = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time")
    from mlsynth.utils.pangeo_helpers.parallelism import score_split
    from mlsynth.utils.pangeo_helpers.pipeline import _windows
    e_idx, _, _ = _windows(inputs.Y.shape[1], 0.7)
    at, s = _places(df), _scale(df)
    pos = {u: i for i, u in enumerate(inputs.unit_names)}

    def cost(a, b):
        return (score_split(inputs.Y[:, e_idx], [pos[a]], [pos[b]])
                + weight * float(np.sum((at[a] - at[b]) ** 2)) / s ** 2)

    best = min(_matchings(sorted(at)), key=lambda m: sum(cost(a, b) for a, b in m))
    res = _fit(df, coordinates=["lat", "lon"], distance_weight=weight)
    assert _halves(res) == sorted(tuple(sorted(((a,), (b,)))) for a, b in best)
    assert _trajectory(res) + weight * _squared_distance(res, df) == pytest.approx(
        sum(cost(a, b) for a, b in best), rel=1e-9)


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("with_covariates", [False, True])
def test_the_term_is_the_covariate_penalty_on_the_three_columns(q, with_covariates):
    # The same fit, written by hand: three unstandardized covariates holding each market's unit vector over the
    # scale, each with the weight.
    weight = 7.0
    df = _panel(10, covariates=True)
    at, s = _places(df), _scale(df)
    hand = df.assign(**{f"c{k}": df["unit"].map({u: v[k] / s for u, v in at.items()}) for k in range(3)})
    if with_covariates:
        # Standardized by hand too, so that the two fits weigh the covariates the same.
        for name in ("population", "income"):
            per_unit = hand.groupby("unit")[name].first()
            hand[name] = hand["unit"].map(per_unit / per_unit.std(ddof=0))
            df = df.assign(**{name: hand[name]})
    extra = ["population", "income"] if with_covariates else []
    by_hand = _fit(hand, max_supergeo_size=q, covariates=extra + ["c0", "c1", "c2"], standardize_covariates=False,
                   covariate_weights={"c0": weight, "c1": weight, "c2": weight})
    built = _fit(df, max_supergeo_size=q, coordinates=["lat", "lon"], distance_weight=weight,
                 covariates=extra or None, standardize_covariates=False)
    assert _halves(built) == _halves(by_hand)
    assert _trajectory(built) == pytest.approx(_trajectory(by_hand), rel=1e-12)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), low=st.floats(0.0, 50.0), step=st.floats(0.5, 500.0))
def test_each_weights_design_is_no_worse_at_its_own_weight_than_anothers(seed, low, step):
    # Two exact optima, at two weights. Each is the cheapest at its own weight, so neither beats the other there;
    # it follows that the heavier weight's design has halves no farther apart and trajectories no closer.
    df = _panel(8, seed=seed)
    high = low + step
    a = _fit(df, coordinates=["lat", "lon"], distance_weight=low)
    b = _fit(df, coordinates=["lat", "lon"], distance_weight=high)
    ta, tb = _trajectory(a), _trajectory(b)
    da, db = _squared_distance(a, df), _squared_distance(b, df)
    slack = 1e-9 * (1.0 + ta + tb + high * (da + db))
    assert ta + low * da <= tb + low * db + slack
    assert tb + high * db <= ta + high * da + slack
    assert db <= da + slack / step
    assert ta <= tb + slack


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), turn=st.floats(1.0, 50.0), weight=st.floats(0.1, 200.0))
def test_turning_the_map_changes_no_design(seed, turn, weight):
    df = _panel(8, seed=seed)
    turned = df.assign(lon=df["lon"] + turn)
    a = _fit(df, coordinates=["lat", "lon"], distance_weight=weight)
    b = _fit(turned, coordinates=["lat", "lon"], distance_weight=weight)
    total_a = _trajectory(a) + weight * _squared_distance(a, df)
    total_b = _trajectory(b) + weight * _squared_distance(b, turned)
    assert total_a == pytest.approx(total_b, rel=1e-9)
    assert sorted(p.centroid_distance_km for p in _pairs(a)) == pytest.approx(
        sorted(p.centroid_distance_km for p in _pairs(b)), rel=1e-7)


def test_a_heavier_weight_brings_the_halves_nearer_on_groups_of_two():
    df = _panel(12)
    kw = dict(coordinates=["lat", "lon"], max_supergeo_size=2)
    far = _fit(df, distance_weight=0.0, **kw)
    near = _fit(df, distance_weight=1e6, **kw)
    assert near.metadata["mean_centroid_distance_km"] < far.metadata["mean_centroid_distance_km"]
    assert _trajectory(near) >= _trajectory(far)


def test_the_automatic_group_size_designs_every_size_with_the_term():
    # Twelve markets at a level of 0.10: six pairs is the fewest the test can reject with, so the pairs' row is
    # the one with a finite score.
    df = _panel(12)
    kw = dict(coordinates=["lat", "lon"], distance_weight=1e6, compute_power=True, power_alpha=0.10)
    swept = _fit(df, max_supergeo_size=None, **kw)
    q = int(swept.metadata["q_selected"])
    assert np.isfinite([r["mean_program_mde_pct"] for r in swept.metadata["q_sweep"] if r["q"] == q]).all()
    assert _halves(swept) == _halves(_fit(df, max_supergeo_size=q, **kw))
    assert swept.metadata["distance_weight"] == 1e6
    # At this weight the design of that size is not the plain one, so the sweep designed it with the term.
    assert _halves(swept) != _halves(_fit(df, max_supergeo_size=q, compute_power=True, power_alpha=0.10))


# ---- beside the other settings -------------------------------------------------------------------------------------

def test_markets_in_one_place_leave_the_design_alone():
    df = _panel(8, where=np.tile([[40.0, -100.0]], (8, 1)))
    res = _fit(df, coordinates=["lat", "lon"], distance_weight=1e9)
    assert _halves(res) == _halves(_fit(df))
    assert all(p.centroid_distance_km == 0.0 for p in _pairs(res))
    assert res.metadata["distance_scale_km"] == pytest.approx(R)


def test_the_term_holds_inside_strata():
    df = _panel(12)
    units = sorted(df["unit"].unique())
    region = dict(zip(units, ["east"] * 6 + ["west"] * 6))
    df = df.assign(region=df["unit"].map(region))
    res = _fit(df, coordinates=["lat", "lon"], distance_weight=1e12, strata=["region"])
    at = _places(df)
    for side in ("east", "west"):
        inside = [u for u in units if region[u] == side]
        best = min(_matchings(inside), key=lambda m: sum(float(np.sum((at[a] - at[b]) ** 2)) for a, b in m))
        want = sorted(tuple(sorted(((a,), (b,)))) for a, b in best)
        assert [h for h in _halves(res) if region[h[0][0]] == side] == want


def test_the_term_and_the_border_rule_hold_together():
    # The nearest matching's pairs are named as borders: the design keeps them apart and takes the nearest
    # matching among the rest.
    df = _panel(8)
    at = _places(df)
    units = sorted(at)

    def far(m):
        return sum(float(np.sum((at[a] - at[b]) ** 2)) for a, b in m)

    nearest = min(_matchings(units), key=far)
    table = pd.DataFrame(0.0, index=units, columns=units)
    for a, b in nearest:
        table.loc[a, b] = table.loc[b, a] = 1.0
    banned = {frozenset(p) for p in nearest}
    allowed = [m for m in _matchings(units) if not any(frozenset(p) in banned for p in m)]
    res = _fit(df, coordinates=["lat", "lon"], distance_weight=1e12, adjacency=table, separate_halves=True)
    assert _halves(res) == sorted(tuple(sorted(((a,), (b,)))) for a, b in min(allowed, key=far))


def test_two_markets_make_one_pair_with_its_distance():
    df = _panel(2)
    (p,) = _pairs(_fit(df, coordinates=["lat", "lon"], distance_weight=3.0))
    at = _places(df)
    a, b = sorted(at)
    assert p.centroid_distance_km == pytest.approx(R * float(np.linalg.norm(at[a] - at[b])))


def test_the_inputs_carry_the_positions_and_the_weight():
    df = _panel(8)
    inputs = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", coordinates=["lat", "lon"],
                                   distance_weight=1e12)
    assert inputs.coordinates.shape == (8, 3)
    np.testing.assert_allclose(np.linalg.norm(inputs.coordinates, axis=1), 1.0, atol=1e-12)
    assert inputs.coordinate_names == ["lat", "lon"]
    assert inputs.distance_weight == 1e12
    res = run_pangeo(inputs, max_supergeo_size=1, compute_power=False)
    assert _halves(res) == _halves(_fit(df, coordinates=["lat", "lon"], distance_weight=1e12))
    bare = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time")
    assert bare.coordinates is None and bare.coordinate_names == [] and bare.distance_weight == 0.0
    reported = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", coordinates=["lat", "lon"])
    assert reported.distance_weight == 0.0 and reported.coordinates is not None


def test_the_rows_of_the_positions_follow_the_units_order():
    df = _panel(6)
    inputs = prepare_pangeo_inputs(df.sample(frac=1.0, random_state=3), "sales", "arm", "unit", "time",
                                   coordinates=["lat", "lon"])
    at = _places(df)
    np.testing.assert_allclose(inputs.coordinates, [at[u] for u in inputs.unit_names], atol=1e-15)


def test_the_diagnostic_sweep_designs_every_size_with_the_term():
    # At a fixed size, compute_q_sweep designs every size for the record: the same rows the automatic size reads.
    df = _panel(12)
    kw = dict(coordinates=["lat", "lon"], distance_weight=1e6, compute_power=True, power_alpha=0.10)
    fixed = _fit(df, max_supergeo_size=1, compute_q_sweep=True, **kw)
    swept = _fit(df, max_supergeo_size=None, **kw)
    plain = _fit(df, max_supergeo_size=1, compute_q_sweep=True, compute_power=True, power_alpha=0.10)

    def rows(res):
        sweep = res.metadata["q_sweep"]
        return ([(r["q"], r["n_program_pairs"]) for r in sweep],
                np.array([np.nan if r["mean_program_mde_pct"] is None else r["mean_program_mde_pct"]
                          for r in sweep], dtype=float))

    assert rows(fixed)[0] == rows(swept)[0]
    assert np.isfinite(rows(fixed)[1]).any()
    np.testing.assert_allclose(rows(fixed)[1], rows(swept)[1], rtol=1e-9, equal_nan=True)
    assert not np.allclose(rows(fixed)[1], rows(plain)[1], rtol=1e-9, equal_nan=True)


def test_a_stratum_of_one_market_is_merged_by_trajectory_and_distance():
    # One market alone in its stratum, placed beside the stratum "near" and moving with the stratum "far". By
    # trajectories it joins "far"; with a heavy distance term it joins "near".
    df = _panel(9, T=30)
    units = sorted(df["unit"].unique())
    solo, near, far = units[0], units[1:5], units[5:]
    label = {solo: "solo", **{u: "near" for u in near}, **{u: "far" for u in far}}
    shape = df[df["unit"].isin(far)].groupby("time")["sales"].mean()
    df.loc[df["unit"] == solo, "sales"] = df.loc[df["unit"] == solo, "time"].map(shape).to_numpy()
    where = {solo: (40.5, -100.5), **{u: (40.0 + k, -100.0 - k) for k, u in enumerate(near)},
             **{u: (28.0 + k, -82.0 + k) for k, u in enumerate(far)}}
    df = df.assign(region=df["unit"].map(label), lat=df["unit"].map(lambda u: where[u][0]),
                   lon=df["unit"].map(lambda u: where[u][1]))
    kw = dict(strata=["region"], small_strata="merge", max_supergeo_size=2)

    def joined(res):
        ((merged, taken),) = res.metadata["merged_strata"]["A"].items()
        return sorted(t for t in taken if t != "solo")

    assert joined(_fit(df, **kw)) == ["far"]
    assert joined(_fit(df, coordinates=["lat", "lon"], distance_weight=0.0, **kw)) == ["far"]
    assert joined(_fit(df, coordinates=["lat", "lon"], distance_weight=1e12, **kw)) == ["near"]


def test_the_strata_price_is_read_with_the_term_on_both_designs():
    df = _panel(12)
    units = sorted(df["unit"].unique())
    df = df.assign(region=df["unit"].map(dict(zip(units, ["east"] * 6 + ["west"] * 6))))
    kw = dict(strata=["region"], compare_unstratified=True, coordinates=["lat", "lon"], distance_weight=1e12)
    res = _fit(df, **kw)
    at = _places(df)
    best = min(_matchings(units), key=lambda m: sum(float(np.sum((at[a] - at[b]) ** 2)) for a, b in m))
    from mlsynth.utils.pangeo_helpers.pipeline import _windows
    inputs = prepare_pangeo_inputs(df, "sales", "arm", "unit", "time")
    e_idx, _, _ = _windows(inputs.Y.shape[1], 0.7)
    pos = {u: i for i, u in enumerate(inputs.unit_names)}
    from mlsynth.utils.pangeo_helpers.parallelism import score_split
    across = sum(score_split(inputs.Y[:, e_idx], [pos[a]], [pos[b]]) for a, b in best)
    # The design across all markets is the nearest matching of the twelve, so its trajectory cost is that one's.
    assert res.strata_price["A"].unstratified_cost == pytest.approx(across, rel=1e-9)


# ---- what is refused -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [["lat"], ["lat", "lon", "lat"], ["lat", "lat"], [], "lat,lon"])
def test_coordinates_name_two_different_columns(bad):
    with pytest.raises(MlsynthConfigError, match="coordinates"):
        PANGEO(_config(_panel(4), coordinates=bad))


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "2", None, True])
def test_a_weight_that_is_no_finite_nonnegative_number_is_refused(bad):
    with pytest.raises(MlsynthConfigError, match="distance_weight"):
        PANGEO(_config(_panel(4), coordinates=["lat", "lon"], distance_weight=bad))


def test_a_weight_without_coordinates_is_refused():
    with pytest.raises(MlsynthConfigError, match="distance_weight is read only with coordinates"):
        PANGEO(_config(_panel(4), distance_weight=2.0))
    assert PANGEOConfig(**_config(_panel(4), distance_weight=0.0)).coordinates is None     # the default, written out


def test_a_missing_coordinate_column_is_named():
    with pytest.raises(MlsynthDataError, match="Coordinate column 'longitude' missing"):
        _fit(_panel(4), coordinates=["lat", "longitude"])


def test_a_missing_coordinate_value_is_refused():
    df = _panel(4)
    df.loc[df.index[3], "lat"] = np.nan
    with pytest.raises(MlsynthDataError, match="missing or non-finite"):
        _fit(df, coordinates=["lat", "lon"])


def test_an_infinite_coordinate_is_refused():
    df = _panel(4)
    df.loc[df["unit"] == df["unit"].iloc[0], "lon"] = np.inf
    with pytest.raises(MlsynthDataError, match="missing or non-finite"):
        _fit(df, coordinates=["lat", "lon"])


def test_a_market_that_moves_is_refused():
    df = _panel(4)
    df.loc[df.index[0], "lat"] += 1.0
    with pytest.raises(MlsynthDataError, match="varies within a unit"):
        _fit(df, coordinates=["lat", "lon"])


@pytest.mark.parametrize("column, value", [("lat", 91.0), ("lat", -90.5), ("lon", 181.0), ("lon", -200.0)])
def test_a_position_off_the_globe_is_refused(column, value):
    df = _panel(4)
    df.loc[df["unit"] == df["unit"].iloc[0], column] = value
    with pytest.raises(MlsynthDataError, match="degrees"):
        _fit(df, coordinates=["lat", "lon"])


def test_text_in_a_coordinate_column_is_refused():
    df = _panel(4)
    df["lat"] = df["lat"].astype(str)
    with pytest.raises(MlsynthDataError, match="numeric"):
        _fit(df, coordinates=["lat", "lon"])


@pytest.mark.parametrize("bad", [-0.5, float("nan"), float("inf")])
def test_the_setup_refuses_a_bad_weight(bad):
    with pytest.raises(MlsynthConfigError, match="distance_weight must be a finite number, 0 or more"):
        prepare_pangeo_inputs(_panel(4), "sales", "arm", "unit", "time", coordinates=["lat", "lon"],
                              distance_weight=bad)


def test_the_setup_refuses_a_weight_without_positions():
    with pytest.raises(MlsynthConfigError, match="needs the markets' coordinates"):
        prepare_pangeo_inputs(_panel(4), "sales", "arm", "unit", "time", distance_weight=2.0)


@pytest.mark.parametrize("bad", [["lat"], ["lat", "lon", "lat"], ["lat", "lat"]])
def test_the_setup_refuses_coordinates_that_are_not_two_columns(bad):
    with pytest.raises(MlsynthConfigError, match="coordinates names two columns"):
        prepare_pangeo_inputs(_panel(4), "sales", "arm", "unit", "time", coordinates=bad)


def test_latitudes_and_longitudes_of_unequal_length_are_refused():
    with pytest.raises(ValueError, match="one longitude for each latitude"):
        dist.chord_coordinates([1.0, 2.0], [3.0])
