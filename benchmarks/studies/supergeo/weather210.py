"""Observed daily weather for 210 U.S. cities: the panel the phase 5d study draws its markets' weather from.

The data are Lai and Dzombak's compiled daily records (SOURCES.md, ``lai2019cities``): KiltHub, version 6,
doi:10.1184/R1/7890488.v6, CC0. Each city's file holds its daily maximum and minimum temperature (degrees F) and daily
precipitation (inches), NA where missing; ``city_info.csv`` gives each city's name and its current station's latitude
and longitude, one row per station joined into the city's record.

``weather210_manifest.json`` lists the version's 212 files with their figshare ids, sizes and MD5s. :func:`fetch`
downloads them into the reference cache, which is not committed, and checks every file against its MD5; the data are
read only from files that passed. :func:`read` puts each city on one calendar of days as daily mean temperature
((max + min) / 2) and precipitation; :func:`standardize` removes each city's mean and divides each variable by one
pooled scale, which keeps every city's seasonal cycle and day-to-day movement; :func:`regions` groups the cities by
their coordinates.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

MANIFEST = Path(__file__).with_name("weather210_manifest.json")
CACHE = Path(__file__).resolve().parents[2] / "reference" / ".cache" / "weather210"
URL = "https://ndownloader.figshare.com/files/{id}"
VARIABLES = ("tavg", "prcp")
START, END = "2000-01-01", "2023-12-31"
N_INIT = 10


@dataclass(frozen=True)
class Weather:
    """The cities' daily weather: values[i, v, d] is city i's variable VARIABLES[v] on dates[d], NaN where missing."""
    ids: list
    names: list
    lat: np.ndarray
    lon: np.ndarray
    dates: pd.DatetimeIndex
    values: np.ndarray


@dataclass(frozen=True)
class Source:
    """What the study draws from: the standardized values (cities x VARIABLES x days, NaN where missing) and each
    city's region."""
    values: np.ndarray
    region: np.ndarray
    dates: pd.DatetimeIndex
    ids: list


def manifest():
    """The committed manifest: the dataset's DOI, version and article, and each file's name, id, size and MD5."""
    return json.loads(MANIFEST.read_text())


def _md5(data):
    return hashlib.md5(data).hexdigest()


def _get(url):  # pragma: no cover - the network; fetch takes another getter in the tests
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def fetch(directory=CACHE, files=None, *, get=_get):
    """Download every file of the manifest (``files``, the committed one by default) into directory and return it. A
    file already there whose MD5 matches is kept; any other is downloaded, checked against its MD5, and written only
    if it matches, so the directory holds no file that failed the check."""
    files = manifest() if files is None else files
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for f in files["files"]:
        path = directory / f["name"]
        if path.exists() and _md5(path.read_bytes()) == f["md5"]:
            continue
        data = get(URL.format(id=f["id"]))
        got = _md5(data)
        if got != f["md5"]:
            raise ValueError(f"{f['name']}: the download's MD5 {got} is not the manifest's {f['md5']}")
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return directory


def read(directory, start=START, end=END):
    """Each city of directory's city_info.csv, in order of first appearance, on the days start .. end: daily mean
    temperature (max + min) / 2, NaN when either is missing, and precipitation, NaN when missing or when the day is
    absent from the city's file."""
    dates = pd.date_range(start, end)
    if len(dates) == 0:
        raise ValueError(f"the start {start} must not be after the end {end}")
    directory = Path(directory)
    info = pd.read_csv(directory / "city_info.csv").drop_duplicates("ID")
    values = np.empty((len(info), len(VARIABLES), len(dates)))
    for i, cid in enumerate(info["ID"]):
        path = directory / f"{cid}.csv"
        if not path.exists():
            raise FileNotFoundError(f"city {cid} is in city_info.csv but {path} is missing")
        f = pd.read_csv(path, usecols=["Date", "tmax", "tmin", "prcp"], parse_dates=["Date"]).set_index("Date")
        f = f.reindex(dates)
        values[i, 0] = ((f["tmax"] + f["tmin"]) / 2).to_numpy(dtype=float)
        values[i, 1] = f["prcp"].to_numpy(dtype=float)
    return Weather(ids=list(info["ID"]), names=list(info["Name"]), lat=info["Lat"].to_numpy(dtype=float),
                   lon=info["Lon"].to_numpy(dtype=float), dates=dates, values=values)


def standardize(x):
    """x (cities x variables x days) less each city's mean of each variable over its observed days, divided by one
    scale per variable: the standard deviation of the centred values over every city and observed day. Each city's
    series is its own series moved and rescaled, so its seasonal cycle and daily movement stay, and a city's level or
    a variable's units do not change the result. Missing values stay missing. The centring is two passes (the mean,
    then the deviations from it), not a one-pass sum of squares."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 3:
        raise ValueError(f"the weather must have the shape (cities, variables, days), not {x.shape}")
    observed = ~np.isnan(x)
    if not observed.any(axis=2).all():
        raise ValueError("every city must have at least one observed day of every variable")
    centred = x - np.nanmean(x, axis=2, keepdims=True)
    scale = np.array([np.nanstd(centred[:, v]) for v in range(x.shape[1])])
    if not (scale > 0).all():
        raise ValueError("every variable must have a spread over the cities' observed days")
    return centred / scale[None, :, None]


def regions(lat, lon, k):
    """The cities grouped by place into k regions: k-means (scikit-learn, k-means++ starts, the best of N_INIT runs,
    seed 0) on latitude and longitude times the cosine of the city's latitude, a degree of longitude measured along
    its parallel; regions numbered in order of first appearance."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    ok = isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)) and 1 <= k <= len(lat)
    if not ok:
        raise ValueError(f"k must be an integer from 1 to the number of cities ({len(lat)}), not {k!r}")
    X = np.column_stack([lat, lon * np.cos(np.radians(lat))])
    labels = KMeans(n_clusters=k, n_init=N_INIT, random_state=0).fit(X).labels_
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=int)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inverse.ravel()]


def source(directory, k, *, start=START, end=END):
    """The study's source: the cities' standardized weather from start to end and their k regions."""
    w = read(directory, start, end)
    return Source(values=standardize(w.values), region=regions(w.lat, w.lon, k), dates=w.dates, ids=w.ids)
