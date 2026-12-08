"""The 210-city daily weather (weather210.py): the manifest of the version 6 files, the fetch that checks each file's
MD5 against it, the reader that turns a city's file into daily mean temperature and precipitation on a calendar of
days, the standardization that keeps each city's seasonal and daily movement, and the regions from the cities'
coordinates. Every test runs on files written here; none reads the network.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from . import weather210 as wx


def _md5(data):
    return hashlib.md5(data).hexdigest()


def _city_csv(rows):
    """A city's file in the dataset's layout: an unnamed row index, then Date, tmax, tmin and prcp, NA for missing."""
    lines = ['"","Date","tmax","tmin","prcp"']
    for i, (date, tmax, tmin, prcp) in enumerate(rows, start=1):
        lines.append(",".join([f'"{i}"', date] + ["NA" if v is None else repr(v) for v in (tmax, tmin, prcp)]))
    return "\n".join(lines) + "\n"


def _info_csv(cities):
    """city_info.csv: one row per station, so a city joined from two stations appears twice."""
    lines = ['"","Name","ID","Lat","Lon","Stn.Name","Stn.stDate","Stn.edDate"']
    for i, (name, cid, lat, lon) in enumerate(cities, start=1):
        lines.append(f'"{i}","{name}","{cid}",{lat},{lon},"STN {i}","1900-01-01","2023-12-31"')
    return "\n".join(lines) + "\n"


@pytest.fixture
def two_cities(tmp_path):
    """Two cities over 2000-01-01 .. 2000-01-05: A has every day and one NA precipitation; B misses 01-03 in its date
    column and has an NA maximum on 01-04. A appears twice in city_info, from two stations."""
    (tmp_path / "city_info.csv").write_text(_info_csv(
        [("Aville", "USW0000000A", 40.0, -100.0), ("Aville", "USW0000000A", 40.0, -100.0),
         ("Beetown", "USW0000000B", 30.0, -80.0)]))
    (tmp_path / "USW0000000A.csv").write_text(_city_csv(
        [("1999-12-31", 1.0, 1.0, 0.0), ("2000-01-01", 50.0, 30.0, 0.1), ("2000-01-02", 52.0, 32.0, None),
         ("2000-01-03", 54.0, 34.0, 0.0), ("2000-01-04", 56.0, 36.0, 0.3), ("2000-01-05", 58.0, 38.0, 0.0)]))
    (tmp_path / "USW0000000B.csv").write_text(_city_csv(
        [("2000-01-01", 70.0, 50.0, 1.0), ("2000-01-02", 72.0, 52.0, 0.0), ("2000-01-04", None, 54.0, 0.2),
         ("2000-01-05", 76.0, 56.0, 0.0), ("2000-01-06", 9.0, 9.0, 9.0)]))
    return tmp_path


# --- the manifest ---------------------------------------------------------------------------------------------------

def test_the_manifest_is_version_6_with_one_checked_file_per_city():
    m = wx.manifest()
    assert (m["doi"], m["version"], m["article"]) == ("10.1184/R1/7890488.v6", 6, 7890488)
    names = [f["name"] for f in m["files"]]
    assert len(names) == len(set(names)) == 212 and {"city_info.csv", "README.txt"} <= set(names)
    assert sum(n.endswith(".csv") and n != "city_info.csv" for n in names) == 210
    assert len({f["id"] for f in m["files"]}) == 212
    assert all(len(f["md5"]) == 32 and int(f["md5"], 16) >= 0 and f["size"] > 0 for f in m["files"])


# --- the fetch ------------------------------------------------------------------------------------------------------

def _files(**contents):
    data = {name: text.encode() for name, text in contents.items()}
    return data, {"files": [dict(name=n, id=i, size=len(b), md5=_md5(b)) for i, (n, b) in enumerate(data.items())]}


def test_the_fetch_downloads_each_file_once_and_checks_it(tmp_path):
    data, m = _files(**{"a.csv": "one", "b.csv": "two"})
    by_url = {wx.URL.format(id=f["id"]): data[f["name"]] for f in m["files"]}
    calls = []

    def get(url):
        calls.append(url)
        return by_url[url]

    assert wx.fetch(tmp_path / "cache", m, get=get) == tmp_path / "cache"
    assert sorted(calls) == sorted(by_url)
    assert {p.name: p.read_bytes() for p in (tmp_path / "cache").iterdir()} == data
    wx.fetch(tmp_path / "cache", m, get=get)
    assert len(calls) == 2


def test_the_fetch_replaces_a_file_whose_contents_do_not_match(tmp_path):
    data, m = _files(**{"a.csv": "one"})
    (tmp_path / "a.csv").write_bytes(b"stale")
    wx.fetch(tmp_path, m, get=lambda url: data["a.csv"])
    assert (tmp_path / "a.csv").read_bytes() == b"one"


def test_the_fetch_refuses_a_download_that_does_not_match_and_keeps_nothing(tmp_path):
    _, m = _files(**{"a.csv": "one"})
    with pytest.raises(ValueError, match="MD5"):
        wx.fetch(tmp_path, m, get=lambda url: b"tampered")
    assert not (tmp_path / "a.csv").exists()


def test_the_fetch_reads_the_committed_manifest_by_default(tmp_path, monkeypatch):
    _, m = _files(**{"a.csv": "one"})
    monkeypatch.setattr(wx, "manifest", lambda: m)
    wx.fetch(tmp_path, get=lambda url: b"one")
    assert (tmp_path / "a.csv").read_bytes() == b"one"


# --- the reader -----------------------------------------------------------------------------------------------------

def test_the_reader_puts_each_city_on_the_calendar(two_cities):
    w = wx.read(two_cities, "2000-01-01", "2000-01-05")
    assert w.ids == ["USW0000000A", "USW0000000B"] and w.names == ["Aville", "Beetown"]
    assert np.array_equal(w.lat, [40.0, 30.0]) and np.array_equal(w.lon, [-100.0, -80.0])
    assert list(w.dates) == list(pd.date_range("2000-01-01", "2000-01-05"))
    assert w.values.shape == (2, 2, 5) and wx.VARIABLES == ("tavg", "prcp")
    nan = np.nan
    np.testing.assert_array_equal(w.values[0], [[40.0, 42.0, 44.0, 46.0, 48.0], [0.1, nan, 0.0, 0.3, 0.0]])
    np.testing.assert_array_equal(w.values[1], [[60.0, 62.0, nan, nan, 66.0], [1.0, 0.0, nan, 0.2, 0.0]])


def test_the_reader_refuses_an_empty_calendar(two_cities):
    with pytest.raises(ValueError, match="start"):
        wx.read(two_cities, "2000-01-05", "2000-01-04")


def test_the_reader_refuses_a_city_without_its_file(two_cities):
    (two_cities / "USW0000000B.csv").unlink()
    with pytest.raises(FileNotFoundError, match="USW0000000B"):
        wx.read(two_cities, "2000-01-01", "2000-01-05")


# --- the standardization --------------------------------------------------------------------------------------------

def test_the_standardization_centres_each_city_and_scales_each_variable_by_one_number():
    x = np.array([[[1.0, 2.0, 3.0, np.nan], [0.0, 0.0, 4.0, 0.0]],
                  [[10.0, 14.0, 12.0, 16.0], [1.0, 1.0, 1.0, 1.0]]])
    z = wx.standardize(x)
    assert np.isnan(z[0, 0, 3]) and np.isfinite(np.delete(z.reshape(-1), 3)).all()
    assert np.allclose(np.nanmean(z, axis=2), 0.0)
    for v in range(2):
        assert np.nanstd(z[:, v]) == pytest.approx(1.0)
        centred = x[:, v] - np.nanmean(x[:, v], axis=1, keepdims=True)
        assert np.allclose(z[:, v], centred / np.nanstd(centred), equal_nan=True)


@pytest.mark.parametrize("x, match", [
    (np.ones((2, 2, 3)), "spread"),
    (np.full((1, 2, 3), np.nan), "observed"),
    (np.ones((2, 3)), "shape"),
])
def test_the_standardization_refuses_what_it_cannot_scale(x, match):
    with pytest.raises(ValueError, match=match):
        wx.standardize(x)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(1, 5), D=st.integers(2, 30), shift=st.floats(-1e3, 1e3),
       scale=st.floats(1e-2, 1e2), holes=st.floats(0.0, 0.3))
def test_the_standardization_keeps_each_citys_movement_and_ignores_units_property(seed, n, D, shift, scale, holes):
    """Each city's standardized series is its own series moved and rescaled, so its seasonal and daily shape stay;
    a city's level and a variable's units do not change it."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2, D)).cumsum(axis=2)
    x[:, :, 0] += 1.0  # no city flat
    x[rng.random(x.shape) < holes] = np.nan
    x[:, :, :2] = np.where(np.isnan(x[:, :, :2]), 0.5, x[:, :, :2])  # two observed days per city and variable
    x[:, :, 1] += 2.0
    z = wx.standardize(x)
    assert np.array_equal(np.isnan(z), np.isnan(x))
    moved = x + shift * rng.normal(size=(n, 1, 1))
    moved[:, 1] *= scale
    assert np.allclose(wx.standardize(moved), z, rtol=1e-6, atol=1e-6, equal_nan=True)
    for i in range(n):
        for v in range(2):
            ok = ~np.isnan(x[i, v])
            assert np.corrcoef(x[i, v, ok], z[i, v, ok])[0, 1] == pytest.approx(1.0)


# --- the regions ----------------------------------------------------------------------------------------------------

def test_the_regions_group_nearby_cities_numbered_by_first_appearance():
    lat = np.array([47.0, 33.0, 47.5, 33.5, 40.0, 46.5, 40.5])
    lon = np.array([-122.0, -84.0, -122.5, -84.5, -100.0, -121.5, -100.5])
    assert list(wx.regions(lat, lon, 3)) == [0, 1, 0, 1, 2, 0, 2]


def test_the_regions_measure_longitude_along_the_parallel(monkeypatch):
    """At latitude 60, a degree of longitude is half a degree of latitude, so the k-means sees longitude halved."""
    seen = []

    class Spy:
        def __init__(self, **kw):
            seen.append(kw)

        def fit(self, X):
            seen.append(X)
            self.labels_ = np.zeros(len(X), dtype=int)
            return self

    monkeypatch.setattr(wx, "KMeans", Spy)
    wx.regions(np.array([60.0, 60.0]), np.array([-10.0, 10.0]), 1)
    assert seen[0] == dict(n_clusters=1, n_init=wx.N_INIT, random_state=0)
    np.testing.assert_allclose(seen[1], [[60.0, -5.0], [60.0, 5.0]])


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(2, 20), data=st.data())
def test_the_regions_are_k_groups_numbered_by_first_appearance_property(seed, n, data):
    k = data.draw(st.integers(1, n))
    rng = np.random.default_rng(seed)
    lat, lon = rng.uniform(25, 48, size=n), rng.uniform(-124, -70, size=n)
    labels = wx.regions(lat, lon, k)
    _, first = np.unique(labels, return_index=True)
    assert sorted(set(labels.tolist())) == list(range(k)) and list(np.argsort(first)) == list(range(k))
    assert np.array_equal(wx.regions(lat, lon, k), labels)


@pytest.mark.parametrize("k", [0, 4, 1.5, True])
def test_the_regions_refuse_a_count_outside_one_to_the_cities(k):
    with pytest.raises(ValueError, match="k must be"):
        wx.regions(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), k)


# --- the source -----------------------------------------------------------------------------------------------------

def test_the_source_is_the_standardized_weather_and_the_regions(two_cities):
    src = wx.source(two_cities, 2, start="2000-01-01", end="2000-01-05")
    w = wx.read(two_cities, "2000-01-01", "2000-01-05")
    assert np.array_equal(src.values, wx.standardize(w.values), equal_nan=True)
    assert list(src.region) == [0, 1] and src.dates[0] == pd.Timestamp("2000-01-01") and src.ids == w.ids
    json.dumps(src.ids)
