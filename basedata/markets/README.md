# Market geographies (`basedata/markets/`)

Bundled market-area contiguity for spillover-aware experimental design
(e.g. `LEXSCM(..., adjacency=...)`), and observed daily and weekly weather for
the same markets.

## `dma_adjacency.csv`
A **206 × 206 symmetric 0/1 contiguity matrix** over US Nielsen Designated Market
Areas (DMAs), indexed and columned by DMA name (e.g. `"Atlanta, GA"`). Entry 1 ⇔
the two DMAs share a border. Ready to pass straight to `LEXSCM(adjacency=...)`:

```python
import pandas as pd
adj = pd.read_csv("basedata/markets/dma_adjacency.csv", index_col=0)
```

## `dma_metadata.csv`
Per-DMA `dma_name`, `dma_code` (Nielsen number), `state`, `latitude`,
`longitude` (centroids) — handy for filtering a region or building a
distance-based graph instead.

## Provenance
Derived from the public `simzou/nielsen-dma` TopoJSON via shared-arc contiguity;
see `build_dma_adjacency.py` (rerun it to regenerate). Six DMAs that the source
topology leaves arc-isolated (Erie, Harrisonburg, Lima, Miami-Fort Lauderdale,
Salisbury, Santa Barbara) are patched to their nearest centroids so the graph is
fully connected.

## Weather: `dma_weather_daily.parquet`, `dma_weather_weekly.parquet`, `dma_weather_stations.csv`

Observed weather for the same 206 DMAs, 2000-01-01 through 2026-11-30, from
NOAA's Global Historical Climatology Network - Daily (GHCN-Daily; Menne, Durre,
Vose, Gleason and Houston 2012, doi:10.1175/JTECH-D-11-00103.1; dataset
doi:10.7289/V5D21VHZ), version 3.35-upd-2026121118.

| File | Rows | Columns |
|---|---|---|
| `dma_weather_daily.parquet` | 2,025,186 (206 DMAs x 9,831 days) | `dma_code`, `date`, `tmax_c`, `tmin_c` (degrees C), `prcp_mm`, `snow_mm` (snowfall), `snwd_mm` (snow depth) |
| `dma_weather_weekly.parquet` | 289,224 (206 DMAs x 1,404 weeks) | `dma_code`, `week_start` (a Sunday), the same five variables, `rain_days`, and the counts `n_tmax`, `n_tmin`, `n_prcp`, `n_snow`, `n_snwd` |
| `dma_weather_stations.csv` | 206 | each DMA's principal city and station: the station's ID, name, position, elevation and distance from the city, whether it is first-order, and the share of days each variable is reported |

```python
import pandas as pd
weekly = pd.read_parquet("basedata/markets/dma_weather_weekly.parquet")
stations = pd.read_csv("basedata/markets/dma_weather_stations.csv")
```

A day the station did not report, or reported with a failed GHCN quality check,
is NaN. Weeks run Sunday to Saturday and need four reported days. Temperatures
and snow depth are the mean of the reported days; precipitation and snowfall are
that mean times seven, a seven-day total that does not count a missing day as
dry; `rain_days` is seven times the share of reported days with at least 2.5 mm.
The `n_*` columns count the reported days.

Each DMA's weather comes from one station near the city its Nielsen name lists
first, located in GeoNames: the nearest first-order station (WBAN, mostly
airports) within 40 km of that city that reports maximum temperature and
precipitation on at least 95% of days, or, when there is none, the nearest
station that does. Larger markets by TV homes choose first, and no two DMAs share
a station. The median station is 9.3 km from its city, and 194 of the 206 are
first-order stations within 40 km.

Snow is sparse. 103 stations report snowfall, and 109 report snow depth, on fewer
than 90% of days, and 10 never report snowfall. A NaN in `snow_mm` or `snwd_mm`
means not reported, not no snow: check `coverage_snow` and `coverage_snwd` in the
stations file before using them.

`build_dma_weather.py` rebuilds the three files. It downloads about 2.4 GB of
GHCN-Daily by-year files into a cache, and its module docstring states every
rule. `mlsynth/tests/test_dma_weather.py` tests the builder and these files. City
coordinates are GeoNames data (https://www.geonames.org), read from the PyPI
wheel geonamescache 3.0.2, pinned by its SHA-256.
