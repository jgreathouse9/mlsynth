"""Build daily and weekly weather for the Nielsen DMAs in ``basedata/markets/``.

Source
------
NOAA's Global Historical Climatology Network - Daily (GHCN-Daily), version 3: Menne, Durre, Vose, Gleason and
Houston (2012), "An overview of the Global Historical Climatology Network-Daily Database", Journal of Atmospheric and
Oceanic Technology 29, 897-910, doi:10.1175/JTECH-D-11-00103.1; dataset doi:10.7289/V5D21VHZ. It is read from the
copy NOAA's Open Data Dissemination program keeps on AWS, https://noaa-ghcn-pds.s3.amazonaws.com: the station list
``ghcnd-stations.txt``, the inventory ``ghcnd-inventory.txt``, the version stamp ``ghcnd-version.txt`` and the
by-year Parquet files ``parquet/by_year/YEAR=<year>/ELEMENT=<element>/``. The bucket's ``readme.txt`` defines the
formats (sections IV and VII), the element units (section III) and the quality flags used below.

Elements
--------
The five core elements, converted to plain units: TMAX and TMIN (tenths of a degree C in the source, stored in
degrees C), PRCP (tenths of a mm, stored in mm), SNOW and SNWD (mm). A value with a quality flag (a non-blank
Q_FLAG: it failed one of GHCN's checks) counts as missing, and so does the format's missing value, -9999.

Station for each DMA
--------------------
Each DMA is placed at its principal city, the city its Nielsen name lists first, in the state listed after it:
"Cleveland-Akron (Canton), OH" is Cleveland, Ohio, and "Davenport, IA-Rock Island-Moline, IL" is Davenport, Iowa.
The centroids in ``dma_metadata.csv`` are no substitute. Denver's lies 362 km from Denver, and the stations nearest
the centroids put Los Angeles in the Mojave and Portland, Oregon east of the Cascades. The city is the most populous
place of that name in the state in GeoNames (https://www.geonames.org), or, when no place has the name, the most
populous place listing it among its alternate names, which is how GeoNames files New York City. The places are
GeoNames' cities1000 file (every place of at least 1,000 people) as packaged in the PyPI wheel geonamescache 3.0.2,
whose SHA-256 is pinned below; only its data file is read. "Tri-Cities, TN-VA" names no single city and is placed at
Johnson City, the most populous of the three.

A candidate is a WBAN or COOP station (ID beginning ``USW`` or ``USC``; SNOTEL's mountain snowpack sites and RAWS's
fire-weather sites are left out) whose inventory has both TMAX and PRCP from the year before the period starts
through the year it ends. The DMAs choose in order of TV homes, largest first, using the Nielsen counts in
``tv.json`` of the ``simzou/nielsen-dma`` repository that ``dma_metadata.csv`` comes from, so a larger market gets
the first claim on a station two markets share. A DMA tries the candidates no larger market has taken: first the
first-order stations (WBAN numbers, IDs beginning ``USW``, mostly airports) within 40 km of its principal city,
nearest first, then every other candidate, nearest first. Forty kilometres reaches the major airports farthest from
their cities (Dulles lies 36 km from Washington, Denver International 31 km from Denver); a wider radius reaches the
next town's airport, and at 75 km Harrisonburg, Virginia takes Charlottesville's, across the Blue Ridge. A DMA takes
the first station it tries whose TMAX and PRCP are each reported on at least 95% of the period's days, and the build
fails if none of its first ten tries does. Distances are great-circle distances on a sphere of radius 6371 km.

Weeks
-----
Sunday to Saturday, from the first Sunday of the period to its last full week. A weekly value needs at least four
reported days. Temperatures and snow depth are the mean over the reported days; precipitation and snowfall are that
mean times seven, a seven-day total that does not count a missing day as dry; ``rain_days`` is seven times the share
of reported days with at least 2.5 mm of precipitation. The ``n_*`` columns count the reported days.

Outputs (regenerate by running this module)
-------------------------------------------
* ``dma_weather_stations.csv`` -- one row per DMA: its principal city with the city's position and GeoNames ID, its
  station, the station's position, elevation and distance from the city, whether it is first-order, and the share
  of the period's days each element is reported.
* ``dma_weather_daily.parquet`` -- DMA x day from 2000-01-01 through the last full month before the snapshot:
  ``tmax_c``, ``tmin_c``, ``prcp_mm``, ``snow_mm``, ``snwd_mm``; a missing day is NaN.
* ``dma_weather_weekly.parquet`` -- DMA x week as above, with ``rain_days`` and the ``n_*`` counts.

Both Parquet files carry the sources, the GHCN-Daily version, the period and the access date under the ``mlsynth``
key of their schema metadata. A run downloads the five elements' by-year files, about 2.4 GB for 2000-2026, and the
35 MB GeoNames wheel into ``--cache``, and reuses the by-year files there whose size matches the bucket's listing.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tempfile
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Mapping, Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BUCKET = "https://noaa-ghcn-pds.s3.amazonaws.com"
TV_HOMES_URL = ("https://raw.githubusercontent.com/simzou/nielsen-dma/"
                "56beb36900f961f5ba5d23490db34a254a6c181c/tv.json")
GEONAMES_WHEEL = ("https://files.pythonhosted.org/packages/48/c2/52f1b29de8839b4b55cd2641dfd722a6a94953d74fa82514e"
                  "26084a92318/geonamescache-3.0.2-py3-none-any.whl")
GEONAMES_SHA256 = "b830e8942f2d58c7e68782dcf4dff2ffe8c4104a35ee881ed1ad4023cefcdba4"
GEONAMES_MEMBER = "geonamescache/data/cities1000.json"
PLACE_COLUMNS = ["geonameid", "name", "state", "latitude", "longitude", "population", "alternatenames"]
PRINCIPAL_OVERRIDES = {"Tri-Cities, TN-VA": ("JOHNSON CITY", "TN")}   # names no single city (module docstring)
NETWORKS = ("USW", "USC")                                              # WBAN and COOP
_ABBREVIATIONS = {"FORT": "FT", "SAINT": "ST", "MOUNT": "MT"}
ELEMENTS = ("TMAX", "TMIN", "PRCP", "SNOW", "SNWD")
SCALE = {"TMAX": 0.1, "TMIN": 0.1, "PRCP": 0.1, "SNOW": 1.0, "SNWD": 1.0}
COLUMN = {"TMAX": "tmax_c", "TMIN": "tmin_c", "PRCP": "prcp_mm", "SNOW": "snow_mm", "SNWD": "snwd_mm"}
COUNT = {"tmax_c": "n_tmax", "tmin_c": "n_tmin", "prcp_mm": "n_prcp", "snow_mm": "n_snow", "snwd_mm": "n_snwd"}
TOTALS = ("prcp_mm", "snow_mm")
WEEKLY_COLUMNS = ["dma_code", "week_start", "tmax_c", "tmin_c", "prcp_mm", "rain_days", "snow_mm", "snwd_mm",
                  "n_tmax", "n_tmin", "n_prcp", "n_snow", "n_snwd"]
MISSING = -9999
START = date(2000, 1, 1)
EARTH_KM = 6371.0
FIRST_ORDER_KM = 40.0
MIN_COVERAGE = 0.95
MAX_TRIED = 10
POOL_PER_DMA = 40
MIN_DAYS = 4
RAIN_MM = 2.5
_KEY = re.compile(r"parquet/by_year/YEAR=\d{4}/ELEMENT=[A-Z0-9]{4}/[A-Za-z0-9_.-]+\.parquet")


class Source(Protocol):
    """The two calls the builder makes of the bucket."""

    def get(self, key: str) -> bytes: ...

    def list(self, prefix: str) -> list[str]: ...


def parse_stations(text: str) -> pd.DataFrame:
    """``ghcnd-stations.txt`` (readme section IV): id, latitude, longitude, elevation_m, state, name."""
    rows = [(s[0:11], float(s[12:20]), float(s[21:30]), float(s[31:37]), s[38:40].strip(), s[41:71].strip())
            for s in text.splitlines() if s.strip()]
    return pd.DataFrame(rows, columns=["id", "latitude", "longitude", "elevation_m", "state", "name"])


def parse_inventory(text: str) -> pd.DataFrame:
    """``ghcnd-inventory.txt`` (readme section VII): id, latitude, longitude, element, first_year, last_year."""
    rows = [(s[0:11], float(s[12:20]), float(s[21:30]), s[31:35], int(s[36:40]), int(s[41:45]))
            for s in text.splitlines() if s.strip()]
    return pd.DataFrame(rows, columns=["id", "latitude", "longitude", "element", "first_year", "last_year"])


def great_circle_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between points given in degrees, broadcasting over arrays.

    The atan2 form of the central angle (the spherical case of Vincenty's formula, Vincenty 1975, Survey Review 23,
    88-93) has no cancellation at any separation, unlike the arccosine of the dot product near zero or the haversine's
    arcsine near the antipode.
    """
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.subtract(lon2, lon1))
    cross = np.hypot(np.cos(p2) * np.sin(dl), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))
    dot = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return EARTH_KM * np.arctan2(cross, dot)


def normalize(name: str) -> str:
    """A place name in one spelling: upper case, every run of characters other than A-Z and 0-9 one space, and the
    words FORT, SAINT and MOUNT written FT, ST and MT, so "Ft. Myers" and "Fort Myers", or "Wilkes Barre" and
    "Wilkes-Barre", compare equal."""
    return " ".join(_ABBREVIATIONS.get(w, w) for w in re.sub(r"[^A-Z0-9]+", " ", name.upper()).split())


def principal_city(dma_name: str) -> tuple[str, str]:
    """The city a DMA's name lists first, normalized, and that city's state.

    The city is the text before the first hyphen, parenthesis, ampersand or slash in the part of the name before its
    first comma ("Tampa-St. Petersburg (Sarasota), FL" gives TAMPA); the state is the first two-letter code after
    that comma ("Greenville-Spartanburg, SC-Asheville, NC-Anderson,SC" gives SC). A name in
    ``PRINCIPAL_OVERRIDES`` takes its city from there. Raises ValueError when the name carries no state code.
    """
    if dma_name in PRINCIPAL_OVERRIDES:
        return PRINCIPAL_OVERRIDES[dma_name]
    head, _, tail = dma_name.partition(",")
    state = re.search(r"\b[A-Z]{2}\b", tail)
    if state is None:
        raise ValueError(f"no state code in the DMA name {dma_name!r}")
    return normalize(re.split(r"[-(&/]", head)[0]), state.group(0)


def places_from_geonames(cities: Mapping[str, Mapping]) -> pd.DataFrame:
    """The US places of a GeoNames cities file in geonamescache's layout (geonameid to record), in the file's order:
    geonameid, name, state (GeoNames' admin1 code, which for the United States is the postal state code), latitude,
    longitude, population and the tuple of alternate names."""
    rows = [(int(c["geonameid"]), c["name"], c["admin1code"], float(c["latitude"]), float(c["longitude"]),
             int(c["population"]), tuple(c["alternatenames"])) for c in cities.values() if c["countrycode"] == "US"]
    return pd.DataFrame(rows, columns=PLACE_COLUMNS)


def read_places(wheel: bytes, sha256: str = GEONAMES_SHA256) -> pd.DataFrame:
    """``places_from_geonames`` of the cities file inside a geonamescache wheel, once the wheel's SHA-256 is checked
    against ``sha256``. The package's code is never imported or run."""
    digest = hashlib.sha256(wheel).hexdigest()
    if digest != sha256:
        raise ValueError(f"the GeoNames wheel has sha256 {digest}, not the pinned {sha256}")
    with zipfile.ZipFile(io.BytesIO(wheel)) as z:
        return places_from_geonames(json.loads(z.read(GEONAMES_MEMBER)))


def locate_city(city: str, state: str, places: pd.DataFrame) -> pd.Series:
    """The place a normalized city name and a state code denote.

    Among the state's places, those whose name normalizes to ``city``, or, when none does, those listing it among
    their alternate names; of these the most populous, ties going to the smallest geonameid. Raises ValueError naming
    the city and the state when no place matches.
    """
    pool = places[(places["state"] == state).to_numpy(bool)]
    hit = pool[np.array([normalize(n) == city for n in pool["name"]], bool)]
    if hit.empty:
        hit = pool[np.array([city in {normalize(a) for a in alts} for alts in pool["alternatenames"]], bool)]
    if hit.empty:
        raise ValueError(f"no GeoNames place named {city} in {state}")
    return hit.sort_values(["population", "geonameid"], ascending=[False, True], kind="mergesort").iloc[0]


def locate_cities(dmas: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    """Each DMA's principal city as a GeoNames place, in the order of ``dmas``: dma_code, city, city_state,
    city_latitude, city_longitude, city_geonameid."""
    rows = []
    for code, name in zip(dmas["dma_code"], dmas["dma_name"]):
        city, state = principal_city(name)
        p = locate_city(city, state, places)
        rows.append((code, p["name"], state, float(p["latitude"]), float(p["longitude"]), int(p["geonameid"])))
    return pd.DataFrame(rows, columns=["dma_code", "city", "city_state", "city_latitude", "city_longitude",
                                       "city_geonameid"])


def candidate_stations(inventory: pd.DataFrame, first_year: int, last_year: int) -> pd.DataFrame:
    """WBAN and COOP stations whose inventory has TMAX and PRCP from ``first_year`` or earlier through ``last_year``
    or later: id, latitude, longitude, first_order."""
    inv = inventory[inventory["id"].str[:3].isin(NETWORKS) & inventory["element"].isin(["TMAX", "PRCP"])
                    & (inventory["first_year"] <= first_year) & (inventory["last_year"] >= last_year)]
    both = inv.groupby("id")["element"].nunique()
    out = (inv[inv["id"].isin(both.index[both == 2])].drop_duplicates("id")[["id", "latitude", "longitude"]]
           .reset_index(drop=True))
    out["first_order"] = out["id"].str.startswith("USW")
    return out


def candidate_order(lat: float, lon: float, cands: pd.DataFrame, first_order_km: float = FIRST_ORDER_KM) -> list[str]:
    """The order in which a DMA centred at (lat, lon) tries the candidates: first-order stations within
    ``first_order_km``, nearest first, then every other candidate, nearest first; ties go by station ID."""
    km = great_circle_km(lat, lon, cands["latitude"].to_numpy(float), cands["longitude"].to_numpy(float))
    near = cands["first_order"].to_numpy(bool) & (km <= first_order_km)
    order = pd.DataFrame({"id": cands["id"].to_numpy(), "far": ~near, "km": km})
    return order.sort_values(["far", "km", "id"], kind="mergesort")["id"].tolist()


def assign_stations(dmas: pd.DataFrame, cands: pd.DataFrame, coverage: Mapping[str, tuple[float, float]], *,
                    min_coverage: float = MIN_COVERAGE, max_tried: int = MAX_TRIED,
                    first_order_km: float = FIRST_ORDER_KM) -> pd.DataFrame:
    """One station per DMA, the DMAs choosing in the order of ``dmas`` (dma_code, dma_name, latitude, longitude).

    Each DMA tries, in its candidate order, at most ``max_tried`` stations no earlier DMA has taken, and takes the
    first whose (TMAX, PRCP) ``coverage`` both reach ``min_coverage``. Raises ValueError naming the DMA when none
    does, and KeyError when the coverage of a station it must try was not computed.
    """
    taken: set[str] = set()
    where = cands.set_index("id")[["latitude", "longitude"]]
    rows = []
    for d in dmas.itertuples(index=False):
        tries = [s for s in candidate_order(d.latitude, d.longitude, cands, first_order_km) if s not in taken]
        for s in tries[:max_tried]:
            if s not in coverage:
                raise KeyError(f"coverage of station {s}, which {d.dma_name} must try, was not computed")
            if min(coverage[s]) >= min_coverage:
                break
        else:
            raise ValueError(f"none of the first {max_tried} untaken candidates of {d.dma_name} reports TMAX and "
                             f"PRCP on {min_coverage:.0%} of the days")
        taken.add(s)
        km = float(great_circle_km(d.latitude, d.longitude, where.at[s, "latitude"], where.at[s, "longitude"]))
        rows.append((d.dma_code, s, km))
    return pd.DataFrame(rows, columns=["dma_code", "station_id", "distance_km"])


def _extract(table: pa.Table, element: str, rows: Mapping[str, int], start: date, n_days: int):
    """The (station row, day, value) triples of one by-year file that ``fill_values`` writes."""
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    if table.num_rows == 0:
        return empty
    t = table.filter(pc.is_in(table["ID"], value_set=pa.array(list(rows), pa.string())))
    passed = pc.fill_null(pc.equal(pc.utf8_trim_whitespace(t["Q_FLAG"]), ""), True)
    t = t.filter(pc.and_(passed, pc.not_equal(t["DATA_VALUE"], MISSING)))
    if t.num_rows == 0:
        return empty
    days = pc.cast(pc.cast(pc.strptime(t["DATE"], format="%Y%m%d", unit="s"), pa.date32()), pa.int32())
    day = days.to_numpy().astype(np.int64) - (start - date(1970, 1, 1)).days
    row = np.array([rows[s] for s in t["ID"].to_pylist()], np.int64)
    value = t["DATA_VALUE"].to_numpy().astype(float) * SCALE[element]
    inside = (day >= 0) & (day < n_days)
    return row[inside], day[inside], value[inside]


def fill_values(table: pa.Table, element: str, rows: Mapping[str, int], start: date, out: np.ndarray) -> int:
    """Write one by-year file's values of the stations in ``rows`` into ``out`` (station row x day from ``start``)
    in plain units, skipping values with a quality flag and the missing value; returns how many were written."""
    r, d, v = _extract(table, element, rows, start, out.shape[1])
    out[r, d] = v
    return int(r.size)


def _collect(source: Source, elements, rows: Mapping[str, int], start: date, end: date, out, workers: int) -> None:
    """Fill ``out[element]`` from every by-year file of ``elements`` over the period's years."""
    jobs = [(e, key) for e in elements for year in range(start.year, end.year + 1)
            for key in source.list(f"parquet/by_year/YEAR={year}/ELEMENT={e}/")]
    n_days = (end - start).days + 1

    def one(job):
        e, key = job
        table = pq.read_table(io.BytesIO(source.get(key)), columns=["ID", "DATE", "DATA_VALUE", "Q_FLAG"])
        return e, _extract(table, e, rows, start, n_days)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for e, (r, d, v) in pool.map(one, jobs):
            out[e][r, d] = v


def _version(text: str) -> re.Match:
    m = re.search(r"\d+\.\d+-(?:upd|por)-(\d{8})\d{2}", text)
    if m is None:
        raise ValueError(f"no GHCN-Daily version stamp in {text[:80]!r}")
    return m


def end_of_data(version_text: str) -> date:
    """The last day of the last full month before the update stamped in ``ghcnd-version.txt``."""
    stamp = datetime.strptime(_version(version_text).group(1), "%Y%m%d").date()
    return stamp.replace(day=1) - timedelta(days=1)


def weekly_frame(daily: pd.DataFrame) -> pd.DataFrame:
    """Sunday-to-Saturday weeks of a complete DMA x day frame (see the module docstring for the rules)."""
    daily = daily.sort_values(["dma_code", "date"], kind="mergesort")
    codes = daily["dma_code"].drop_duplicates().to_numpy()
    dates = pd.DatetimeIndex(daily["date"].drop_duplicates().sort_values())
    n_dma, n_days = len(codes), len(dates)
    if len(daily) != n_dma * n_days or (dates[-1] - dates[0]).days + 1 != n_days:
        raise ValueError("weekly_frame needs every DMA on every day of one consecutive period")
    offset = (6 - dates[0].weekday()) % 7
    n_weeks = max((n_days - offset) // 7, 0)
    span = slice(offset, offset + 7 * n_weeks)
    out = {"dma_code": np.repeat(codes, n_weeks), "week_start": np.tile(dates[span][::7].to_numpy(), n_dma)}
    for col in COUNT:
        v = daily[col].to_numpy(np.float64).reshape(n_dma, n_days)[:, span].reshape(n_dma, n_weeks, 7)
        ok = np.isfinite(v)
        n = ok.sum(-1)
        enough = n >= MIN_DAYS
        mean = np.where(ok, v, 0.0).sum(-1) / np.maximum(n, 1)
        out[col] = np.where(enough, mean * (7.0 if col in TOTALS else 1.0), np.nan).ravel().astype(np.float32)
        out[COUNT[col]] = n.ravel().astype(np.int8)
        if col == "prcp_mm":
            wet = (ok & (np.where(ok, v, 0.0) >= RAIN_MM)).sum(-1)
            out["rain_days"] = np.where(enough, 7.0 * wet / np.maximum(n, 1), np.nan).ravel().astype(np.float32)
    return pd.DataFrame(out)[WEEKLY_COLUMNS]


def build(source: Source, dma_metadata: pd.DataFrame, tv_homes: Mapping[int, int], places: pd.DataFrame, *,
          start: date = START, end: date | None = None, workers: int = 8, pool_per_dma: int = POOL_PER_DMA):
    """The station crosswalk, the daily and the weekly frames, and their provenance, from ``source``.

    ``dma_metadata`` holds dma_code and dma_name; ``tv_homes`` maps every dma_code to its TV homes, which order the
    DMAs' choice of stations; ``places`` is the gazetteer (``places_from_geonames``) that locates each DMA's
    principal city, where the DMA is placed. ``end`` defaults to the last full month before the snapshot.
    """
    version_text = source.get("ghcnd-version.txt").decode()
    version = _version(version_text).group(0)
    end = end_of_data(version_text) if end is None else end
    missing = [n for c, n in zip(dma_metadata["dma_code"], dma_metadata["dma_name"]) if c not in tv_homes]
    if missing:
        raise ValueError(f"no TV homes for {len(missing)} DMAs, e.g. {missing[:3]}")
    dmas = (dma_metadata.assign(tv_homes=dma_metadata["dma_code"].map(tv_homes))
            .sort_values(["tv_homes", "dma_code"], ascending=[False, True]).reset_index(drop=True))
    cities = locate_cities(dmas, places)
    at_city = pd.DataFrame({"dma_code": dmas["dma_code"].to_numpy(), "dma_name": dmas["dma_name"].to_numpy(),
                            "latitude": cities["city_latitude"].to_numpy(),
                            "longitude": cities["city_longitude"].to_numpy()})
    stations = parse_stations(source.get("ghcnd-stations.txt").decode()).set_index("id")
    cands = candidate_stations(parse_inventory(source.get("ghcnd-inventory.txt").decode()), start.year - 1, end.year)
    pool = sorted({s for d in at_city.itertuples(index=False)
                   for s in candidate_order(d.latitude, d.longitude, cands)[:pool_per_dma]})
    n_days = (end - start).days + 1
    at = {s: k for k, s in enumerate(pool)}
    first = {e: np.full((len(pool), n_days), np.nan, np.float32) for e in ("TMAX", "PRCP")}
    _collect(source, tuple(first), at, start, end, first, workers)
    share = {e: np.isfinite(first[e]).mean(1) for e in first}
    coverage = {s: (float(share["TMAX"][k]), float(share["PRCP"][k])) for s, k in at.items()}
    chosen = assign_stations(at_city, cands, coverage).sort_values("dma_code").reset_index(drop=True)
    ids = chosen["station_id"].tolist()
    values = {e: first[e][[at[s] for s in ids]] for e in first}
    rest = {e: np.full((len(ids), n_days), np.nan, np.float32) for e in ELEMENTS if e not in first}
    _collect(source, tuple(rest), {s: k for k, s in enumerate(ids)}, start, end, rest, workers)
    values.update(rest)
    dates = pd.date_range(start, end, freq="D")
    daily = pd.DataFrame({"dma_code": np.repeat(chosen["dma_code"].to_numpy(np.int32), n_days),
                          "date": np.tile(dates.to_numpy(), len(ids))})
    for e in ELEMENTS:
        daily[COLUMN[e]] = values[e].ravel()
    names = dict(zip(dma_metadata["dma_code"], dma_metadata["dma_name"]))
    city = cities.set_index("dma_code").loc[chosen["dma_code"]]
    crosswalk = pd.DataFrame({
        "dma_code": chosen["dma_code"].to_numpy(), "dma_name": [names[c] for c in chosen["dma_code"]],
        "city": city["city"].to_numpy(), "city_state": city["city_state"].to_numpy(),
        "city_latitude": city["city_latitude"].to_numpy(), "city_longitude": city["city_longitude"].to_numpy(),
        "city_geonameid": city["city_geonameid"].to_numpy(),
        "station_id": ids, "station_name": stations.loc[ids, "name"].to_numpy(),
        "station_state": stations.loc[ids, "state"].to_numpy(),
        "station_latitude": stations.loc[ids, "latitude"].to_numpy(),
        "station_longitude": stations.loc[ids, "longitude"].to_numpy(),
        "station_elevation_m": stations.loc[ids, "elevation_m"].to_numpy(),
        "distance_km": chosen["distance_km"].round(2).to_numpy(),
        "first_order": [s.startswith("USW") for s in ids]})
    for e in ELEMENTS:
        crosswalk[f"coverage_{e.lower()}"] = np.isfinite(values[e]).mean(1).round(4)
    meta = {"source": BUCKET, "dataset": "GHCN-Daily (Menne et al. 2012), doi:10.7289/V5D21VHZ",
            "ghcn_version": version, "start": start.isoformat(), "end": end.isoformat(),
            "places": f"GeoNames cities1000 (https://www.geonames.org) as packaged in {GEONAMES_WHEEL}, "
                      f"sha256 {GEONAMES_SHA256}",
            "tv_homes": TV_HOMES_URL, "accessed": date.today().isoformat(),
            "builder": "basedata/markets/build_dma_weather.py"}
    return crosswalk, daily, weekly_frame(daily), meta


def write(stations: pd.DataFrame, daily: pd.DataFrame, weekly: pd.DataFrame, meta: dict, out_dir) -> None:
    """``dma_weather_stations.csv`` and the two Parquet files, with ``meta`` under the ``mlsynth`` schema key."""
    out_dir = Path(out_dir)
    stations.to_csv(out_dir / "dma_weather_stations.csv", index=False)
    for frame, name in ((daily, "dma_weather_daily.parquet"), (weekly, "dma_weather_weekly.parquet")):
        table = pa.Table.from_pandas(frame, preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"mlsynth": json.dumps(meta).encode()})
        pq.write_table(table, out_dir / name, compression="zstd", compression_level=9)


class HttpSource:  # pragma: no cover - the network; build() runs offline in the tests on a fake source
    """The bucket over HTTPS, with by-year files kept in ``cache`` and reused while their size matches the listing."""

    def __init__(self, cache: Path, base: str = BUCKET):
        self.cache, self.base, self.sizes = Path(cache), base, {}

    def _fetch(self, url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=300) as r:
            return r.read()

    def list(self, prefix: str) -> list[str]:
        keys, token = [], None
        while True:
            query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
            xml = self._fetch(f"{self.base}/?{urllib.parse.urlencode(query)}").decode()
            for key, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", xml, flags=re.S):
                if _KEY.fullmatch(key):
                    keys.append(key)
                    self.sizes[key] = int(size)
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
            if m is None:
                return keys
            token = m.group(1)

    def get(self, key: str) -> bytes:
        if key not in self.sizes:                      # the station list, inventory and version: always fresh
            return self._fetch(f"{self.base}/{key}")
        path = self.cache / key
        if not (path.exists() and path.stat().st_size == self.sizes[key]):
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            part.write_bytes(self._fetch(f"{self.base}/{key}"))
            part.replace(path)
        return path.read_bytes()


def main(argv=None) -> None:  # pragma: no cover - command-line wiring of build() to the network
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    here = Path(__file__).resolve().parent
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "mlsynth-ghcn-cache")
    parser.add_argument("--out", type=Path, default=here)
    parser.add_argument("--end", type=date.fromisoformat, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    with urllib.request.urlopen(TV_HOMES_URL, timeout=60) as r:
        tv_homes = {int(k): int(v["TV Homes"]) for k, v in json.loads(r.read()).items()}
    wheel = args.cache / GEONAMES_WHEEL.rsplit("/", 1)[1]
    if not wheel.exists():
        wheel.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GEONAMES_WHEEL, timeout=300) as r:
            wheel.write_bytes(r.read())
    stations, daily, weekly, meta = build(HttpSource(args.cache), pd.read_csv(here / "dma_metadata.csv"), tv_homes,
                                          read_places(wheel.read_bytes()), end=args.end, workers=args.workers)
    write(stations, daily, weekly, meta, args.out)


if __name__ == "__main__":  # pragma: no cover
    main()
