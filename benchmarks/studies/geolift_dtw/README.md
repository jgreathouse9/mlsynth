# GeoLift's market ranking at `dtw > 0`: a numpy port against the R

`GeoLiftMarketSelection` (Meta's GeoLift, R) starts by ranking each market's
neighbours, and nominates test regions from that ranking. It has two branches:

* `dtw = 0`, the default: a Pearson correlation of the outcome paths
  (`MarketCorrelations`). MarketMatching is not called.
* `dtw > 0`: `MarketMatching::best_matches(warping_limit = 1, dtw_emphasis = dtw)`,
  which blends a dynamic time warping distance with the correlation.

GEOX ports the first branch and everything downstream of the ranking. This study
ports the second branch and compares it with the R on the GeoLift panel the
repository ships (`basedata/geolift_market_data.csv`, 40 markets, 90 days).

## What the existing benchmark exercises

`benchmarks/cases/geox_augsynth_geolift.py` pins the walkthrough's call, which
leaves `dtw` at 0. MarketMatching is a dependency of the GeoLift package and is
never reached by that call, so the benchmark's reference path is already ported
end to end: section 3 of `run.py` shows GEOX's correlation ranking equal to R's
`MarketSelection(dtw = 0)` in every cell, with and without the excluded market.

## Result

`python benchmarks/studies/geolift_dtw/run.py`, against the frozen R output in
`gold/`:

| seam | agreement |
| --- | --- |
| raw DTW distance, 1,560 ordered pairs | identical |
| relative distance | 8.9e-16 at worst |
| correlation | 1.0e-15 at worst |
| ranked neighbour table, `dtw` in {0.25, 0.5, 0.75, 1}, all 40 markets | 6,400 of 6,400 cells |
| the same with honolulu excluded | 6,084 of 6,084 cells |
| `dtw = 0`, GEOX's `rank_markets_by_correlation` | 3,121 of 3,121 cells |

The weight changes what is nominated. For the walkthrough's configuration
(chicago forced in, honolulu out), the candidate regions at `dtw = 1` share one
set with those at `dtw = 0` at size 2 and none at sizes 3, 4 and 5.

Timing, one thread, this container, 40 markets over 90 periods:
`best_matches` takes 7.8 s at `dtw_emphasis = 1` and 8.0 s at 0.5 (R 4.3.3,
dtw 1.23-3); the port takes 6 ms. The reference runs one `dtw()` call per ordered
pair inside a data-frame loop. The port carries the three live diagonals of every
pair's alignment table as `N x N` arrays and advances all pairs one period per
step.

## What the port is

`port.py`, numpy and one `scipy.stats.rankdata` call:

1. `banded_dtw`: the `symmetric2` recurrence with an absolute local cost over the
   cells with `|i - j| <= 1`, for all ordered pairs at once. It forms each cell
   from the same operands as the full alignment table, so it equals an
   independent full-table programme exactly (`test_port.py`, a `hypothesis`
   property).
2. `pair_table`: the distance divided by the anchor's absolute total, and the
   correlation.
3. `rank_markets_by_dtw`: the two average-tie ranks, blended as
   `dtw * rank_distance + (1 - dtw) * rank_correlation`, sorted with ties in the
   markets' sorted order. It returns the layout of GEOX's
   `rank_markets_by_correlation`, so `generate_candidate_markets` takes it
   unchanged.

It is written from that description of the method. No line of MarketMatching or
of the dtw package is translated or vendored: `reference.R` sources both from
checkouts at run time, and `gold/` holds their output.

## Where a library version has to decide

`edge_cases.R` runs the R on two small panels.

* A constant market. At `dtw = 1` it leaves the table: no row of its own, and no
  cell in any other market's row. At `dtw = 0` it stays, in an order set by how
  missing correlations sort. The port raises, and GEOX's correlation ranking
  sorts such a market last.
* An exact scaled copy. `MarketCorrelations` drops the first column of each
  sorted row on the assumption that it is the anchor. When market `aaa` is twice
  market `bbb`, both correlate at exactly 1 with `aaa`, the tie keeps the data's
  order, and the row for `aaa` comes out as `aaa, ccc, ddd`: the anchor is listed
  as its own nearest neighbour and `bbb` is gone. GEOX removes the anchor by
  position, so it differs from the R here and lists `bbb` first.
* The weight's range. `best_matches` clamps `dtw_emphasis` to `[0, 1]`; the port
  refuses values outside `(0, 1]`.
* Unequal histories. `best_matches` joins each pair on date before measuring it,
  so a pair with gaps is measured on the dates both have. The port requires a
  balanced panel, which is what `dataprep` delivers.

## Licences

mlsynth is MIT. GeoLift-Legacy's `LICENSE.md` is MIT and its `DESCRIPTION` reads
`GPL (>= 2)`. MarketMatching is `GPL (>= 3)` and dtw is `GPL (>= 2)`. A
line-by-line translation of `calculate_distances` would be a derived work of
GPL code. The port here is an independent implementation of a published
recurrence and a rank blend, checked against the reference's output, and that
is the form a library version should take.

## Regenerating the gold

R is installed by the recipe in `agents/agents_r_environment.md`: apt for
`r-base-core r-base-dev r-cran-dplyr r-cran-tidyr r-cran-reshape2 r-cran-proxy`,
then `git clone` and `R CMD INSTALL` for `cran/dtw` at the commit below. GeoLift
and MarketMatching are not installed (their `bsts`, `Boom`, `CausalImpact` and
`augsynth` imports are not on this path); `reference.R` sources the functions it
needs from the checkouts.

| source | version | commit |
| --- | --- | --- |
| `facebookincubator/GeoLift-Legacy` | 2.7.5 | `5ec1b6ca380b7b2632a5b1208d31a9d0a0c449c4` |
| `cran/MarketMatching` | 1.2.1 | `5fe368e00a5ee62ca6ef20cf33ba150200a3a713` |
| `cran/dtw` | 1.23-3 | `5a4aef71e14a3df0115104f58ffcdc3652859f12` |

```
Rscript benchmarks/studies/geolift_dtw/reference.R \
    /path/to/GeoLift-Legacy /path/to/MarketMatching \
    basedata/geolift_market_data.csv benchmarks/studies/geolift_dtw/gold
```

## Not covered

The comparison stops at the ranked table. `GeoLiftMarketSelection` was not run
at `dtw > 0` here, so the designs it ranks from these neighbours are not pinned;
that needs GeoLift and augsynth installed and belongs to a benchmark case.
GeoLift arguments GEOX has no counterpart for (`X`, `normalize`, `model`,
`holdout`, the multi-cell functions) are outside this study.

## Recommendation

Add the weight to GEOX as a config field on its own branch, with `port.py`'s
three functions moved into `geox_helpers/similarity.py`, the `gold/` tables as
the test fixture, and the two edge cases above settled by raising or by sorting
last. A benchmark case that runs `GeoLiftMarketSelection(dtw = 1)` live and pins
its ranked designs is a separate piece of work.
