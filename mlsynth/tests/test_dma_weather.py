"""The DMA weather covariates in ``basedata/markets/``: the builder ``build_dma_weather.py``, run offline on a fake
GHCN-Daily bucket, and the bundled files it produced.

The builder gives each Nielsen DMA one GHCN-Daily station and turns the station's daily records into a daily and a
weekly panel. The first half of this file runs every step of it on synthetic inputs: the fixed-width station and
inventory files, the station rule, the quality flags and units of the by-year Parquet files, the weekly aggregation,
and the whole pipeline end to end. The second half checks the bundled files against ``dma_metadata.csv`` and against
each other.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import zipfile
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings, strategies as st

_MARKETS = Path(__file__).resolve().parents[2] / "basedata" / "markets"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_dma_weather", _MARKETS / "build_dma_weather.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bw = _load_builder()

VALUE_COLUMNS = ["tmax_c", "tmin_c", "prcp_mm", "snow_mm", "snwd_mm"]
WEEKLY_COLUMNS = ["dma_code", "week_start", "tmax_c", "tmin_c", "prcp_mm", "rain_days", "snow_mm", "snwd_mm",
                  "n_tmax", "n_tmin", "n_prcp", "n_snow", "n_snwd"]


# ---------------------------------------------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------------------------------------------

def _station_line(sid, lat, lon, elev, state, name):
    return f"{sid:<11s} {lat:8.4f} {lon:9.4f} {elev:6.1f} {state:<2s} {name:<30s}"


def _inventory_line(sid, lat, lon, element, first, last):
    return f"{sid:<11s} {lat:8.4f} {lon:9.4f} {element:<4s} {first:4d} {last:4d}"


def _year_file(rows):
    """By-year Parquet bytes in the bucket's schema from (id, yyyymmdd, value, q_flag) rows."""
    ids, dates, values, flags = zip(*rows) if rows else ((), (), (), ())
    n = len(ids)
    table = pa.table({
        "ID": pa.array(ids, pa.string()), "DATE": pa.array(dates, pa.string()),
        "DATA_VALUE": pa.array(values, pa.int64()), "M_FLAG": pa.array([None] * n, pa.string()),
        "Q_FLAG": pa.array(flags, pa.string()), "S_FLAG": pa.array(["7"] * n, pa.string()),
        "OBS_TIME": pa.array([None] * n, pa.string()),
    })
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


class FakeSource:
    """The two calls the builder makes of the bucket, served from a dict."""

    def __init__(self, objects):
        self.objects = objects

    def get(self, key):
        return self.objects[key]

    def list(self, prefix):
        return sorted(k for k in self.objects if k.startswith(prefix))


# Three DMAs and nine stations. Each DMA is placed at its principal city. DMA 502 is the largest market, so it
# chooses first and takes USW0000AAAA, the first-order station nearest Beta; that station is also the nearest
# first-order station to Alpha, so DMA 501 falls back to the nearest other candidate, USC00000001 (the snow course
# one kilometre away is not a candidate: SNOTEL is not one of the two networks). Gamma lies 160 km north of DMA
# 503's centroid, and 503 takes USW0000GAMA beside the city; from the centroid it would have taken USW0000GAMB,
# after USW0000DDDD, which reports precipitation on too few days.
DMAS = pd.DataFrame({
    "dma_name": ["Alpha, IL", "Beta, IL", "Gamma, NC"], "dma_code": [501, 502, 503],
    "state": ["IL", "IL", "NC"], "latitude": [40.0, 40.0, 35.0], "longitude": [-90.0, -89.0, -80.0],
})
TV_HOMES = {501: 100_000, 502: 900_000, 503: 50_000}


def _place(gid, name, lat, lon, country, state, population, alternates=()):
    return str(gid), {"geonameid": gid, "name": name, "latitude": lat, "longitude": lon, "countrycode": country,
                      "population": population, "timezone": "America/Chicago", "admin1code": state,
                      "alternatenames": list(alternates)}


GEONAMES = dict([  # geonamescache's layout of GeoNames cities1000: geonameid -> record
    _place(1, "Alpha", 40.0, -90.0, "US", "IL", 50_000, ["Alpha City"]),
    _place(2, "Alpha", 41.5, -88.0, "US", "IL", 2_000),                # a smaller namesake in the same state
    _place(3, "Beta", 40.0, -89.0, "US", "IL", 200_000),
    _place(4, "Gamma", 36.45, -80.0, "US", "NC", 80_000),
    _place(5, "Gamma", 34.8, -80.0, "US", "SC", 500_000),              # larger, but in another state
    _place(6, "Gamma", 35.0, -80.0, "CA", "08", 900_000),              # not in the United States
])
PLACES = bw.places_from_geonames(GEONAMES)
STATIONS = [  # id, lat, lon, elevation, state, name, inventory (element, first, last)
    ("USW0000AAAA", 40.0, -89.6, 180.0, "IL", "AAAA AP", [("TMAX", 1990, 2000), ("PRCP", 1990, 2000)]),
    ("USC00000001", 40.1, -90.0, 170.0, "IL", "ONE COOP", [("TMAX", 1995, 2000), ("PRCP", 1995, 2000)]),
    ("USW0000DDDD", 35.1, -80.1, 200.0, "NC", "DDDD AP", [("TMAX", 1990, 2000), ("PRCP", 1990, 2000)]),
    ("USC00000002", 35.2, -80.2, 210.0, "NC", "TWO COOP", [("TMAX", 1990, 2000), ("PRCP", 1990, 2000)]),
    ("USW0000GAMA", 36.5, -80.0, 250.0, "NC", "GAMMA INTL AP", [("TMAX", 1990, 2000), ("PRCP", 1990, 2000)]),
    ("USW0000GAMB", 34.8, -80.0, 150.0, "SC", "GAMMA FLD", [("TMAX", 1990, 2000), ("PRCP", 1990, 2000)]),
    ("USS0000SNOW", 40.01, -90.0, 900.0, "IL", "SNOW COURSE", [("TMAX", 1990, 2000), ("PRCP", 1990, 2000)]),
    ("USC00000003", 40.05, -90.05, 175.0, "IL", "ENDS EARLY", [("TMAX", 1990, 1998), ("PRCP", 1990, 1998)]),
    ("CA000000004", 40.0, -90.0, 175.0, "", "NOT US", [("TMAX", 1990, 2000), ("PRCP", 1990, 2000)]),
]
START, END = date(2000, 1, 1), date(2000, 2, 29)
DAYS = [START + timedelta(days=k) for k in range(60)]


def _raw(i, k, element):
    """The synthetic GHCN value (bucket units) of station i on day k."""
    if element == "TMAX":
        return 100 + 10 * i + k % 7
    if element == "TMIN":
        return 20 + 10 * i + k % 5
    if element == "PRCP":
        return 30 if k % 3 == 0 else 0
    if element == "SNOW":
        return 5 if k % 10 == 0 else 0
    return 12


def _bucket():
    objects = {
        "ghcnd-version.txt": b"The current version of GHCN Daily is 3.35-upd-2000031518 (i.e, an update ...)\n",
        "ghcnd-stations.txt": "\n".join(_station_line(*s[:6]) for s in STATIONS).encode(),
        "ghcnd-inventory.txt": "\n".join(_inventory_line(s[0], s[1], s[2], e, a, b)
                                         for s in STATIONS for e, a, b in s[6]).encode(),
    }
    for element in bw.ELEMENTS:
        rows = []
        for i, s in enumerate(STATIONS):
            for k, d in enumerate(DAYS):
                if s[0] == "USW0000DDDD" and element == "PRCP" and k % 4 != 0:
                    continue                                   # reports on a quarter of the days
                flag = None
                value = _raw(i, k, element)
                if s[0] == "USC00000001" and element == "TMAX" and k == 4:
                    flag, value = "X", 999                     # failed the bounds check
                if s[0] == "USW0000GAMA" and element == "TMIN" and k == 6:
                    flag = ""                                  # a blank flag passed every check
                if s[0] == "USW0000GAMA" and element == "SNWD" and k == 8:
                    value = -9999                              # the format's missing value
                rows.append((s[0], d.strftime("%Y%m%d"), value, flag))
        rows.append(("USW0000GAMA", "19991231", 1, None))      # outside the period
        half = len(rows) // 2                                  # two part files per element-year
        objects[f"parquet/by_year/YEAR=2000/ELEMENT={element}/a.parquet"] = _year_file(rows[:half])
        objects[f"parquet/by_year/YEAR=2000/ELEMENT={element}/b.parquet"] = _year_file(rows[half:])
    return FakeSource(objects)


@lru_cache(maxsize=1)
def _built():
    return bw.build(_bucket(), DMAS, TV_HOMES, PLACES, start=START, workers=1)


# ---------------------------------------------------------------------------------------------------------------
# The builder, piece by piece
# ---------------------------------------------------------------------------------------------------------------

def test_parse_stations_reads_the_fixed_width_columns():
    text = ("USW00014819  41.7842  -87.7553  185.9 IL CHICAGO MIDWAY AP                      72534\n"
            "USC00111577  41.7372  -87.7772  189.0 IL CHICAGO MIDWAY AP 3SW                  72534\n")
    st_ = bw.parse_stations(text)
    assert list(st_["id"]) == ["USW00014819", "USC00111577"]
    assert st_.loc[0, "latitude"] == pytest.approx(41.7842) and st_.loc[0, "longitude"] == pytest.approx(-87.7553)
    assert st_.loc[0, "elevation_m"] == pytest.approx(185.9) and st_.loc[0, "state"] == "IL"
    assert st_.loc[1, "name"] == "CHICAGO MIDWAY AP 3SW"


def test_parse_inventory_reads_the_fixed_width_columns():
    text = ("USW00014819  41.7842  -87.7553 TMAX 1997 2026\n"
            "USW00014819  41.7842  -87.7553 PRCP 1998 2026\n")
    inv = bw.parse_inventory(text)
    assert list(inv["element"]) == ["TMAX", "PRCP"]
    assert list(inv["first_year"]) == [1997, 1998] and list(inv["last_year"]) == [2026, 2026]
    assert inv.loc[0, "latitude"] == pytest.approx(41.7842)


def test_parsers_take_empty_files():
    assert bw.parse_stations("").empty and bw.parse_inventory("\n").empty


def test_great_circle_one_degree_of_latitude():
    assert float(bw.great_circle_km(40.0, -90.0, 41.0, -90.0)) == pytest.approx(bw.EARTH_KM * np.pi / 180, rel=1e-12)


@given(st.floats(-89, 89), st.floats(-179, 179), st.floats(-89, 89), st.floats(-179, 179),
       st.floats(-89, 89), st.floats(-179, 179))
def test_great_circle_is_a_metric(a1, o1, a2, o2, a3, o3):
    d12, d21 = float(bw.great_circle_km(a1, o1, a2, o2)), float(bw.great_circle_km(a2, o2, a1, o1))
    assert d12 == pytest.approx(d21, abs=1e-6) and float(bw.great_circle_km(a1, o1, a1, o1)) == pytest.approx(0, abs=1e-6)
    assert 0 <= d12 <= np.pi * bw.EARTH_KM + 1e-6
    assert d12 <= float(bw.great_circle_km(a1, o1, a3, o3)) + float(bw.great_circle_km(a3, o3, a2, o2)) + 1e-6


def test_normalize_spells_names_one_way():
    assert bw.normalize("Wilkes-Barre/Scranton Intl AP") == "WILKES BARRE SCRANTON INTL AP"
    assert bw.normalize("Ft. Myers") == bw.normalize("Fort Myers") == "FT MYERS"
    assert bw.normalize("St. Louis") == bw.normalize("Saint Louis") == "ST LOUIS"
    assert bw.normalize("  Mount   Vernon ") == "MT VERNON"
    assert bw.normalize("Fortville") == "FORTVILLE"                    # only whole words are abbreviated
    assert bw.normalize("") == ""


@given(st.text(max_size=40))
def test_normalize_is_idempotent_and_plain(text):
    out = bw.normalize(text)
    assert bw.normalize(out) == out
    assert re.fullmatch(r"(?:[A-Z0-9]+(?: [A-Z0-9]+)*)?", out)


@pytest.mark.parametrize("name, city, state", [
    ("Tampa-St. Petersburg (Sarasota), FL", "TAMPA", "FL"),
    ("Ft. Myers-Naples, FL", "FT MYERS", "FL"),
    ("Wilkes Barre-Scranton, PA", "WILKES BARRE", "PA"),
    ("Tyler-Longview(Lufkin & Nacogdoches), TX", "TYLER", "TX"),
    ("Washington, DC (Hagerstown, MD)", "WASHINGTON", "DC"),
    ("Champaign & Springfield-Decatur, IL", "CHAMPAIGN", "IL"),
    ("Greenville-Spartanburg, SC-Asheville, NC-Anderson,SC", "GREENVILLE", "SC"),
    ("Davenport, IA-Rock Island-Moline, IL", "DAVENPORT", "IA"),
    ("Wichita-Hutchinson, KS Plus", "WICHITA", "KS"),
    ("Minot-Bismarck-Dickinson(Williston), ND", "MINOT", "ND"),
    ("Tri-Cities, TN-VA", "JOHNSON CITY", "TN"),
])
def test_principal_city_is_the_first_named_city_and_its_state(name, city, state):
    assert bw.principal_city(name) == (city, state)


def test_principal_city_needs_a_state_code():
    for name in ("Nowhere", "Lower, case"):
        with pytest.raises(ValueError, match="no state code"):
            bw.principal_city(name)


def test_places_are_the_us_records_of_the_gazetteer():
    assert list(PLACES.columns) == ["geonameid", "name", "state", "latitude", "longitude", "population",
                                    "alternatenames"]
    assert PLACES["geonameid"].tolist() == [1, 2, 3, 4, 5]
    assert PLACES.loc[0, "alternatenames"] == ("Alpha City",) and PLACES.loc[1, "alternatenames"] == ()
    assert bw.places_from_geonames({}).empty


def _wheel(records):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(bw.GEONAMES_MEMBER, json.dumps(records))
    return buf.getvalue()


def test_read_places_refuses_any_wheel_but_the_pinned_one():
    wheel = _wheel(GEONAMES)
    with pytest.raises(ValueError, match="sha256"):
        bw.read_places(wheel)
    pd.testing.assert_frame_equal(bw.read_places(wheel, sha256=hashlib.sha256(wheel).hexdigest()), PLACES)


def test_locate_city_takes_the_most_populous_namesake_in_the_state():
    assert bw.locate_city("ALPHA", "IL", PLACES)["geonameid"] == 1
    assert bw.locate_city("GAMMA", "NC", PLACES)["geonameid"] == 4      # not the larger Gamma in SC


def test_locate_city_falls_back_to_alternate_names():
    places = bw.places_from_geonames(dict([
        _place(10, "New York City", 40.71, -74.01, "US", "NY", 8_800_000, ["New York", "NYC"]),
        _place(11, "Columbia", 38.95, -92.33, "US", "MO", 1_000),
        _place(12, "Big Town", 38.0, -92.0, "US", "MO", 900_000, ["Columbia"]),
    ]))
    assert bw.locate_city("NEW YORK", "NY", places)["geonameid"] == 10
    assert bw.locate_city("COLUMBIA", "MO", places)["geonameid"] == 11   # a place of that name beats a larger alias


def test_locate_city_breaks_population_ties_by_geonameid():
    places = bw.places_from_geonames(dict([_place(8, "Delta", 1.0, 1.0, "US", "IN", 5),
                                           _place(7, "Delta", 2.0, 2.0, "US", "IN", 5)]))
    assert bw.locate_city("DELTA", "IN", places)["geonameid"] == 7


def test_locate_city_raises_naming_the_city_and_state():
    with pytest.raises(ValueError, match="EPSILON in IL"):
        bw.locate_city("EPSILON", "IL", PLACES)


def _locate_by_definition(city, state, places):
    """The lookup restated: among the state's places, those named the city, or when there are none, those listing it
    among their alternate names; of these the most populous, ties going to the smallest geonameid."""
    in_state = [p for p in places.itertuples(index=False) if p.state == state]
    named = [p for p in in_state if bw.normalize(p.name) == city]
    pool = named or [p for p in in_state if city in {bw.normalize(a) for a in p.alternatenames}]
    return min(pool, key=lambda p: (-p.population, p.geonameid)).geonameid if pool else None


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_locate_city_is_the_rule_over_random_gazetteers(data):
    words = ["Alpha", "alpha", "Fort Beta", "Ft. Beta", "Gamma-Delta", "Gamma Delta", "Other"]
    ids = data.draw(st.lists(st.integers(1, 50), max_size=8, unique=True))
    places = bw.places_from_geonames(dict(
        _place(gid, data.draw(st.sampled_from(words)), 0.0, 0.0, "US", data.draw(st.sampled_from(["IL", "IN"])),
               data.draw(st.integers(0, 3)), data.draw(st.lists(st.sampled_from(words), max_size=2)))
        for gid in ids))
    city, state = bw.normalize(data.draw(st.sampled_from(words))), data.draw(st.sampled_from(["IL", "IN", "OH"]))
    expected = _locate_by_definition(city, state, places)
    if expected is None:
        with pytest.raises(ValueError, match=f"{city} in {state}"):
            bw.locate_city(city, state, places)
    else:
        assert bw.locate_city(city, state, places)["geonameid"] == expected


def test_candidates_are_wban_or_coop_stations_with_both_elements_across_the_period():
    inv = bw.parse_inventory("\n".join([
        _inventory_line("USW00000001", 40, -90, "TMAX", 1990, 2026), _inventory_line("USW00000001", 40, -90, "PRCP", 1990, 2026),
        _inventory_line("USW00000002", 40, -90, "TMAX", 1990, 2026),                              # no PRCP
        _inventory_line("USC00000003", 40, -90, "TMAX", 2001, 2026), _inventory_line("USC00000003", 40, -90, "PRCP", 1990, 2026),
        _inventory_line("USC00000004", 40, -90, "TMAX", 1990, 2025), _inventory_line("USC00000004", 40, -90, "PRCP", 1990, 2026),
        _inventory_line("CA000000005", 40, -90, "TMAX", 1990, 2026), _inventory_line("CA000000005", 40, -90, "PRCP", 1990, 2026),
        _inventory_line("USC00000006", 41, -91, "TMAX", 1999, 2026), _inventory_line("USC00000006", 41, -91, "PRCP", 1999, 2026),
        _inventory_line("USS0000007A", 41, -91, "TMAX", 1990, 2026), _inventory_line("USS0000007A", 41, -91, "PRCP", 1990, 2026),
        _inventory_line("USR0000008B", 41, -91, "TMAX", 1990, 2026), _inventory_line("USR0000008B", 41, -91, "PRCP", 1990, 2026),
    ]))
    c = bw.candidate_stations(inv, first_year=1999, last_year=2026)
    assert sorted(c["id"]) == ["USC00000006", "USW00000001"]
    assert dict(zip(c["id"], c["first_order"])) == {"USC00000006": False, "USW00000001": True}


def test_candidate_order_puts_near_first_order_stations_first():
    cands = pd.DataFrame({"id": ["USC00000010", "USW00000030", "USW00000100", "USC00000060"],
                          "latitude": [40.0, 40.0, 40.0, 40.0], "longitude": [-90.0, -90.0, -90.0, -90.0],
                          "first_order": [False, True, True, False]})
    km = {"USC00000010": 10, "USW00000030": 30, "USW00000100": 100, "USC00000060": 60}
    cands["latitude"] = [40.0 + km[i] / (bw.EARTH_KM * np.pi / 180) for i in cands["id"]]
    assert bw.FIRST_ORDER_KM == 40.0
    assert bw.candidate_order(40.0, -90.0, cands) == ["USW00000030", "USC00000010", "USC00000060", "USW00000100"]
    assert bw.candidate_order(40.0, -90.0, cands, first_order_km=110.0) == [
        "USW00000030", "USW00000100", "USC00000010", "USC00000060"]


def _geo(n_st, lat0=40.0, step_km=10.0, first_order=None):
    first_order = first_order or [False] * n_st
    ids = [("USW" if f else "USC") + f"{k:08d}" for k, f in enumerate(first_order)]
    return pd.DataFrame({"id": ids, "latitude": [lat0 + (k + 1) * step_km / (bw.EARTH_KM * np.pi / 180)
                                                 for k in range(n_st)],
                         "longitude": -90.0, "first_order": first_order})


def test_assign_takes_the_first_qualifying_untaken_station():
    cands = _geo(3)
    dmas = pd.DataFrame({"dma_code": [1, 2], "dma_name": ["a", "b"], "latitude": [40.0, 40.0], "longitude": [-90.0, -90.0]})
    cov = {i: (1.0, 1.0) for i in cands["id"]}
    out = bw.assign_stations(dmas, cands, cov)
    assert list(out["station_id"]) == [cands["id"][0], cands["id"][1]]   # the second DMA may not reuse the first's
    assert out["distance_km"].tolist() == pytest.approx([10.0, 20.0])


def test_assign_skips_a_station_short_on_either_element():
    cands = _geo(3)
    dmas = pd.DataFrame({"dma_code": [1], "dma_name": ["a"], "latitude": [40.0], "longitude": [-90.0]})
    cov = {cands["id"][0]: (1.0, 0.94), cands["id"][1]: (0.94, 1.0), cands["id"][2]: (0.95, 0.95)}
    assert bw.assign_stations(dmas, cands, cov)["station_id"].tolist() == [cands["id"][2]]


def test_assign_raises_when_no_station_qualifies_within_the_tries():
    cands = _geo(bw.MAX_TRIED + 1)
    dmas = pd.DataFrame({"dma_code": [7], "dma_name": ["Lonely, KS"], "latitude": [40.0], "longitude": [-90.0]})
    cov = {i: (0.5, 0.5) for i in cands["id"]}
    cov[cands["id"].iloc[-1]] = (1.0, 1.0)                       # qualifies, but is the eleventh station
    with pytest.raises(ValueError, match="Lonely, KS"):
        bw.assign_stations(dmas, cands, cov)


def test_assign_raises_when_coverage_of_a_station_it_must_try_is_unknown():
    cands = _geo(2)
    dmas = pd.DataFrame({"dma_code": [7], "dma_name": ["a"], "latitude": [40.0], "longitude": [-90.0]})
    with pytest.raises(KeyError, match=cands["id"][0]):
        bw.assign_stations(dmas, cands, {cands["id"][1]: (1.0, 1.0)})


def _assign_by_definition(dmas, cands, cov, min_coverage, max_tried):
    """The station rule restated: each DMA in turn tries the untaken stations in its candidate order, at most
    max_tried of them, and takes the first whose TMAX and PRCP coverage both reach min_coverage."""
    taken, out = set(), []
    for _, d in dmas.iterrows():
        dist = bw.great_circle_km(d.latitude, d.longitude, cands["latitude"].to_numpy(), cands["longitude"].to_numpy())
        tier = [(not (f and k <= bw.FIRST_ORDER_KM), k, i) for i, f, k in zip(cands["id"], cands["first_order"], dist)]
        order = [i for _, _, i in sorted(tier)]
        tries = [i for i in order if i not in taken][:max_tried]
        ok = [i for i in tries if cov[i][0] >= min_coverage and cov[i][1] >= min_coverage]
        if not ok:
            return None
        taken.add(ok[0])
        out.append(ok[0])
    return out


@settings(max_examples=80, deadline=None)
@given(st.data())
def test_assignment_is_the_rule_over_random_geography(data):
    n_dma = data.draw(st.integers(1, 5))
    n_st = data.draw(st.integers(1, 16))
    coord = st.floats(-1.5, 1.5, allow_nan=False)
    dmas = pd.DataFrame({"dma_code": range(n_dma), "dma_name": [f"d{k}" for k in range(n_dma)],
                         "latitude": [40 + data.draw(coord) for _ in range(n_dma)],
                         "longitude": [-90 + data.draw(coord) for _ in range(n_dma)]})
    first = [data.draw(st.booleans()) for _ in range(n_st)]
    cands = pd.DataFrame({"id": [("USW" if f else "USC") + f"{k:08d}" for k, f in enumerate(first)],
                          "latitude": [40 + data.draw(coord) for _ in range(n_st)],
                          "longitude": [-90 + data.draw(coord) for _ in range(n_st)], "first_order": first})
    level = st.sampled_from([0.5, 0.94, 0.95, 1.0])
    cov = {i: (data.draw(level), data.draw(level)) for i in cands["id"]}
    expected = _assign_by_definition(dmas, cands, cov, bw.MIN_COVERAGE, bw.MAX_TRIED)
    if expected is None:
        with pytest.raises(ValueError):
            bw.assign_stations(dmas, cands, cov)
        return
    out = bw.assign_stations(dmas, cands, cov)
    assert out["station_id"].tolist() == expected
    assert out["station_id"].is_unique
    assert all(min(cov[i]) >= bw.MIN_COVERAGE for i in out["station_id"])


def _table(rows):
    return pq.read_table(io.BytesIO(_year_file(rows)))


def test_fill_values_scales_units_and_drops_flagged_and_missing_values():
    rows = {"USW0000AAAA": 0, "USC00000001": 1}
    tmax = np.full((2, 5), np.nan)
    used = bw.fill_values(_table([
        ("USW0000AAAA", "20000101", 251, None),      # tenths of a degree C
        ("USW0000AAAA", "20000102", 999, "X"),       # failed the bounds check
        ("USW0000AAAA", "20000103", 240, ""),        # a blank flag passed every check
        ("USW0000AAAA", "20000104", -9999, None),    # the format's missing value
        ("USC00000001", "20000105", -12, None),
        ("USC00000009", "20000101", 300, None),      # not a station being collected
        ("USC00000001", "19991231", 300, None),      # before the period
        ("USC00000001", "20000106", 300, None),      # after it
    ]), "TMAX", rows, date(2000, 1, 1), tmax)
    expected = np.full((2, 5), np.nan)
    expected[0, 0], expected[0, 2], expected[1, 4] = 25.1, 24.0, -1.2
    np.testing.assert_allclose(tmax, expected)
    assert used == 3
    snow = np.full((1, 2), np.nan)
    bw.fill_values(_table([("USW0000AAAA", "20000102", 30, None)]), "SNOW", {"USW0000AAAA": 0}, date(2000, 1, 1), snow)
    assert snow[0, 1] == 30.0                         # snowfall is in whole millimetres


def test_fill_values_takes_an_empty_file():
    out = np.full((1, 3), np.nan)
    assert bw.fill_values(_table([]), "PRCP", {"USW0000AAAA": 0}, date(2000, 1, 1), out) == 0
    assert np.isnan(out).all()


def test_fill_values_takes_a_file_with_nothing_usable_for_the_stations():
    out = np.full((1, 3), np.nan)
    table = _table([("USC00000009", "20000101", 300, None),        # another station
                    ("USW0000AAAA", "20000102", 999, "X"),         # flagged
                    ("USW0000AAAA", "20000103", -9999, None)])     # missing
    assert bw.fill_values(table, "TMAX", {"USW0000AAAA": 0}, date(2000, 1, 1), out) == 0
    assert np.isnan(out).all()


def test_end_is_the_last_full_month_before_the_version_date():
    assert bw.end_of_data("The current version of GHCN Daily is 3.35-upd-2026121118 (i.e, ...)") == date(2026, 11, 30)
    assert bw.end_of_data("The current version of GHCN Daily is 3.35-upd-2024030100 (...)") == date(2024, 2, 29)
    with pytest.raises(ValueError, match="version"):
        bw.end_of_data("no version here")


def _daily(values, first_day, codes=None):
    """A daily frame from {column: array (n_dma, n_days)}."""
    n_dma, n_days = next(iter(values.values())).shape
    codes = list(range(500, 500 + n_dma)) if codes is None else codes
    dates = pd.date_range(first_day, periods=n_days, freq="D")
    frame = pd.DataFrame({"dma_code": np.repeat(codes, n_days), "date": np.tile(dates, n_dma)})
    for c in VALUE_COLUMNS:
        frame[c] = values.get(c, np.full((n_dma, n_days), np.nan)).ravel().astype("float32")
    return frame


def test_weekly_needs_four_valid_days():
    tmax = np.full((1, 14), np.nan)
    tmax[0, [0, 2, 4, 6]] = [10.0, 12.0, 14.0, 16.0]
    tmax[0, [7, 9, 11]] = [20.0, 21.0, 22.0]
    wk = bw.weekly_frame(_daily({"tmax_c": tmax}, "2000-01-02"))
    assert list(wk.columns) == WEEKLY_COLUMNS
    assert wk["tmax_c"].iloc[0] == pytest.approx(13.0) and np.isnan(wk["tmax_c"].iloc[1])
    assert wk["n_tmax"].tolist() == [4, 3] and wk["n_snow"].tolist() == [0, 0]


def test_weekly_totals_are_seven_day_equivalents():
    prcp = np.full((1, 7), np.nan)
    prcp[0, :5] = [0.0, 3.0, 2.4, 2.5, 4.1]
    snow = np.zeros((1, 7))
    snow[0, 3] = 70.0
    wk = bw.weekly_frame(_daily({"prcp_mm": prcp, "snow_mm": snow}, "2000-01-02"))
    assert wk["prcp_mm"].iloc[0] == pytest.approx(12.0 / 5 * 7)
    assert wk["rain_days"].iloc[0] == pytest.approx(3 / 5 * 7)     # 3.0, 2.5 and 4.1 mm reach 2.5 mm
    assert wk["snow_mm"].iloc[0] == pytest.approx(70.0)


def test_weeks_run_sunday_to_saturday_and_drop_partial_weeks():
    tmax = np.arange(17, dtype=float)[None, :]                     # Saturday 2000-01-01 to Monday 2000-01-17
    wk = bw.weekly_frame(_daily({"tmax_c": tmax}, "2000-01-01"))
    assert wk["week_start"].tolist() == [pd.Timestamp("2000-01-02"), pd.Timestamp("2000-01-09")]
    assert wk["tmax_c"].tolist() == pytest.approx([4.0, 11.0])


def test_weekly_of_a_dma_without_data_is_empty_but_present():
    wk = bw.weekly_frame(_daily({"tmax_c": np.full((2, 7), np.nan)}, "2000-01-02", codes=[501, 502]))
    assert wk["dma_code"].tolist() == [501, 502]
    assert wk[["tmax_c", "rain_days"]].isna().all().all() and (wk["n_tmax"] == 0).all()


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_weekly_invariants_over_random_days(data):
    n_dma, n_days = data.draw(st.integers(1, 3)), data.draw(st.integers(7, 30))
    first_day = pd.Timestamp("2000-01-01") + pd.Timedelta(days=data.draw(st.integers(0, 6)))
    value = st.one_of(st.just(np.nan), st.floats(0, 60, allow_nan=False))
    arrays = {c: np.array([[data.draw(value) for _ in range(n_days)] for _ in range(n_dma)]) for c in VALUE_COLUMNS}
    daily = _daily(arrays, first_day)
    wk = bw.weekly_frame(daily)
    offset = (6 - first_day.weekday()) % 7
    n_weeks = (n_days - offset) // 7
    assert len(wk) == n_dma * n_weeks and (wk["week_start"].dt.dayofweek == 6).all()
    for (code, start), row in wk.set_index(["dma_code", "week_start"]).iterrows():
        days = daily[(daily["dma_code"] == code) & (daily["date"] >= start) & (daily["date"] < start + pd.Timedelta(days=7))]
        assert len(days) == 7
        for col, n_col in zip(VALUE_COLUMNS, ["n_tmax", "n_tmin", "n_prcp", "n_snow", "n_snwd"]):
            v = days[col].to_numpy(float)
            v = v[np.isfinite(v)]
            assert row[n_col] == v.size
            if v.size < bw.MIN_DAYS:
                assert np.isnan(row[col])
                continue
            scale = 7.0 if col in ("prcp_mm", "snow_mm") else 1.0
            assert row[col] == pytest.approx(scale * v.mean(), rel=1e-5, abs=1e-4)
            assert scale * v.min() - 1e-4 <= row[col] <= scale * v.max() + 1e-4
        p = days["prcp_mm"].to_numpy(float)
        p = p[np.isfinite(p)]
        if p.size >= bw.MIN_DAYS:
            assert row["rain_days"] == pytest.approx(7.0 * np.mean(p >= bw.RAIN_MM), rel=1e-5)
            assert 0.0 <= row["rain_days"] <= 7.0
        else:
            assert np.isnan(row["rain_days"])


# ---------------------------------------------------------------------------------------------------------------
# The pipeline end to end, on the fake bucket
# ---------------------------------------------------------------------------------------------------------------

def test_build_assigns_by_city_market_size_distance_and_coverage():
    stations, daily, weekly, meta = _built()
    assert dict(zip(stations["dma_code"], stations["station_id"])) == {
        501: "USC00000001", 502: "USW0000AAAA", 503: "USW0000GAMA"}
    assert stations["first_order"].tolist() == [False, True, True]
    by = stations.set_index("dma_code")
    assert by["city_geonameid"].tolist() == [1, 3, 4]                 # the larger Alpha; Gamma in NC, not SC
    row = by.loc[503]
    assert row["city"] == "Gamma" and row["city_state"] == "NC"
    assert (row["city_latitude"], row["city_longitude"]) == (36.45, -80.0)
    assert row["station_name"] == "GAMMA INTL AP" and row["station_state"] == "NC"
    assert row["station_elevation_m"] == 250.0
    assert row["distance_km"] == pytest.approx(float(bw.great_circle_km(36.45, -80.0, 36.5, -80.0)), abs=0.005)
    assert row["coverage_tmax"] == 1.0 and row["coverage_snwd"] == pytest.approx(59 / 60, abs=1e-4)
    assert meta["ghcn_version"] == "3.35-upd-2000031518"
    assert meta["start"] == "2000-01-01" and meta["end"] == "2000-02-29"


def test_build_daily_is_the_stations_records_in_plain_units():
    stations, daily, weekly, meta = _built()
    assert list(daily.columns) == ["dma_code", "date"] + VALUE_COLUMNS
    assert len(daily) == 3 * 60 and not daily.duplicated(["dma_code", "date"]).any()
    by = daily.set_index(["dma_code", "date"])
    i = [s[0] for s in STATIONS].index("USW0000GAMA")
    for k in (0, 6, 31, 59):
        r = by.loc[(503, pd.Timestamp(DAYS[k]))]
        assert r["tmax_c"] == pytest.approx(_raw(i, k, "TMAX") / 10)
        assert r["tmin_c"] == pytest.approx(_raw(i, k, "TMIN") / 10)
        assert r["prcp_mm"] == pytest.approx(_raw(i, k, "PRCP") / 10)
        assert r["snow_mm"] == pytest.approx(_raw(i, k, "SNOW"))
    assert np.isnan(by.loc[(501, pd.Timestamp(DAYS[4])), "tmax_c"])          # flagged
    assert np.isnan(by.loc[(503, pd.Timestamp(DAYS[8])), "snwd_mm"])         # -9999
    assert daily["date"].min() == pd.Timestamp(START) and daily["date"].max() == pd.Timestamp(END)


def test_build_weekly_is_the_weekly_frame_of_the_daily():
    stations, daily, weekly, meta = _built()
    pd.testing.assert_frame_equal(weekly, bw.weekly_frame(daily))
    assert weekly["week_start"].min() == pd.Timestamp("2000-01-02") and len(weekly) == 3 * 8


def test_build_raises_when_a_dma_has_no_tv_homes():
    with pytest.raises(ValueError, match="TV homes"):
        bw.build(_bucket(), DMAS, {501: 1, 502: 2}, PLACES, start=START, workers=1)


def test_build_raises_when_a_principal_city_is_not_in_the_gazetteer():
    without = PLACES[~((PLACES["name"] == "Gamma") & (PLACES["state"] == "NC"))]
    with pytest.raises(ValueError, match="GAMMA in NC"):
        bw.build(_bucket(), DMAS, TV_HOMES, without, start=START, workers=1)


def test_write_round_trips_with_the_provenance(tmp_path):
    stations, daily, weekly, meta = _built()
    bw.write(stations, daily, weekly, meta, tmp_path)
    back = pd.read_parquet(tmp_path / "dma_weather_daily.parquet")
    pd.testing.assert_frame_equal(back, daily, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "dma_weather_weekly.parquet"), weekly, check_dtype=False)
    crosswalk = pd.read_csv(tmp_path / "dma_weather_stations.csv")
    assert crosswalk["station_id"].tolist() == stations["station_id"].tolist()
    for name in ("dma_weather_daily.parquet", "dma_weather_weekly.parquet"):
        provenance = json.loads(pq.read_schema(tmp_path / name).metadata[b"mlsynth"])
        assert provenance["ghcn_version"] == "3.35-upd-2000031518" and "noaa-ghcn-pds" in provenance["source"]


# ---------------------------------------------------------------------------------------------------------------
# The bundled artifact
# ---------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _artifact(name):
    path = _MARKETS / name
    return pd.read_csv(path) if name.endswith(".csv") else pd.read_parquet(path)


def test_artifact_one_distinct_station_per_dma():
    meta, stations = _artifact("dma_metadata.csv"), _artifact("dma_weather_stations.csv")
    assert sorted(stations["dma_code"]) == sorted(meta["dma_code"]) and len(stations) == 206
    assert stations["station_id"].is_unique
    names = dict(zip(meta["dma_code"], meta["dma_name"]))
    assert all(names[c] == n for c, n in zip(stations["dma_code"], stations["dma_name"]))
    assert (stations["first_order"] == stations["station_id"].str.startswith("USW")).all()


def test_artifact_station_distances_are_from_the_principal_city():
    s = _artifact("dma_weather_stations.csv")
    km = bw.great_circle_km(s["city_latitude"].to_numpy(), s["city_longitude"].to_numpy(),
                            s["station_latitude"].to_numpy(), s["station_longitude"].to_numpy())
    np.testing.assert_allclose(s["distance_km"], km, atol=0.006)
    near = s["first_order"] & (s["distance_km"] <= bw.FIRST_ORDER_KM)
    assert near.mean() > 0.9                                   # mostly first-order stations near the city


def test_artifact_cities_are_the_principal_cities_of_the_dma_names():
    s = _artifact("dma_weather_stations.csv")
    assert s["city_geonameid"].is_unique
    for name, city, state in zip(s["dma_name"], s["city"], s["city_state"]):
        want_city, want_state = bw.principal_city(name)
        assert state == want_state
        assert bw.normalize(city) == want_city or (name, city) == ("New York, NY", "New York City")


def test_artifact_stations_meet_the_coverage_rule():
    s = _artifact("dma_weather_stations.csv")
    assert (s["coverage_tmax"] >= bw.MIN_COVERAGE).all() and (s["coverage_prcp"] >= bw.MIN_COVERAGE).all()
    for e in ("tmax", "tmin", "prcp", "snow", "snwd"):
        assert s[f"coverage_{e}"].between(0, 1).all()


def test_artifact_daily_is_a_complete_grid():
    d = _artifact("dma_weather_daily.parquet")
    assert list(d.columns) == ["dma_code", "date"] + VALUE_COLUMNS
    assert not d.duplicated(["dma_code", "date"]).any()
    days = pd.date_range("2000-01-01", d["date"].max(), freq="D")
    assert d["date"].min() == days[0] and d["date"].max().is_month_end
    assert len(d) == 206 * len(days)
    assert (d.groupby("dma_code")["date"].nunique() == len(days)).all()


def test_artifact_daily_values_are_physically_possible():
    d = _artifact("dma_weather_daily.parquet")
    assert d["tmax_c"].dropna().between(-45, 55).all() and d["tmin_c"].dropna().between(-50, 40).all()
    for c in ("prcp_mm", "snow_mm", "snwd_mm"):
        assert (d[c].dropna() >= 0).all()
    assert d["prcp_mm"].max() < 1100
    both = d[["tmax_c", "tmin_c"]].dropna()
    assert (both["tmin_c"] <= both["tmax_c"]).mean() > 0.999


def test_artifact_coverage_is_the_share_of_reported_days():
    d, s = _artifact("dma_weather_daily.parquet"), _artifact("dma_weather_stations.csv").set_index("dma_code")
    shares = d.groupby("dma_code")[VALUE_COLUMNS].agg(lambda x: x.notna().mean())
    for e, c in zip(("tmax", "tmin", "prcp", "snow", "snwd"), VALUE_COLUMNS):
        np.testing.assert_allclose(s.loc[shares.index, f"coverage_{e}"], shares[c], atol=5e-5)


def test_artifact_weekly_grid():
    w, d = _artifact("dma_weather_weekly.parquet"), _artifact("dma_weather_daily.parquet")
    assert list(w.columns) == WEEKLY_COLUMNS and not w.duplicated(["dma_code", "week_start"]).any()
    assert (w["week_start"].dt.dayofweek == 6).all() and w["week_start"].min() == pd.Timestamp("2000-01-02")
    assert (w["week_start"].max() + pd.Timedelta(days=6)) <= d["date"].max()
    assert (w["week_start"].max() + pd.Timedelta(days=13)) > d["date"].max()
    assert len(w) == 206 * w["week_start"].nunique()


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_artifact_weekly_rows_aggregate_their_days(data):
    w, d = _artifact("dma_weather_weekly.parquet"), _artifact("dma_weather_daily.parquet")
    row = w.iloc[data.draw(st.integers(0, len(w) - 1))]
    days = d[(d["dma_code"] == row["dma_code"]) & (d["date"] >= row["week_start"])
             & (d["date"] < row["week_start"] + pd.Timedelta(days=7))]
    assert len(days) == 7
    for col, n_col in zip(VALUE_COLUMNS, ["n_tmax", "n_tmin", "n_prcp", "n_snow", "n_snwd"]):
        v = days[col].to_numpy(float)
        v = v[np.isfinite(v)]
        assert row[n_col] == v.size
        scale = 7.0 if col in ("prcp_mm", "snow_mm") else 1.0
        if v.size >= bw.MIN_DAYS:
            assert row[col] == pytest.approx(scale * v.mean(), rel=1e-5, abs=1e-3)
        else:
            assert np.isnan(row[col])


def test_artifact_has_the_climate_gradient():
    d, meta = _artifact("dma_weather_daily.parquet"), _artifact("dma_metadata.csv")
    lat = d["dma_code"].map(dict(zip(meta["dma_code"], meta["latitude"])))
    july, january = d["date"].dt.month == 7, d["date"].dt.month == 1
    assert d.loc[july & (lat < 31), "tmax_c"].mean() > d.loc[july & (lat > 45), "tmax_c"].mean() + 3
    assert d.loc[january & (lat > 43), "snow_mm"].mean() > d.loc[january & (lat < 31), "snow_mm"].mean()


def test_artifact_names_its_source_and_version():
    for name in ("dma_weather_daily.parquet", "dma_weather_weekly.parquet"):
        provenance = json.loads(pq.read_schema(_MARKETS / name).metadata[b"mlsynth"])
        assert "noaa-ghcn-pds" in provenance["source"] and provenance["ghcn_version"].startswith("3.")
        assert provenance["start"] == "2000-01-01"


def test_weekly_refuses_an_incomplete_grid():
    daily = _daily({"tmax_c": np.ones((2, 7))}, "2000-01-02")
    with pytest.raises(ValueError, match="every DMA on every day"):
        bw.weekly_frame(daily.drop(index=3))
    with pytest.raises(ValueError, match="every DMA on every day"):
        bw.weekly_frame(daily[daily["date"] != pd.Timestamp("2000-01-04")])
