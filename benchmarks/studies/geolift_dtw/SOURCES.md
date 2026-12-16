# Sources: the GeoLift `dtw` study

One entry per source, in the form `agents/agents_citations.md` sets. All three
are code, read from a checkout at the commit given.

## geolift_legacy
- Reference: Esquerra, A., Cruces, N., et al. GeoLift, version 2.7.5.
  `github.com/facebookincubator/GeoLift-Legacy`, commit
  `5ec1b6ca380b7b2632a5b1208d31a9d0a0c449c4`.
- Read: `R/pre_test_power.R` lines 36-98 (`MarketSelection`), 122-150
  (`stochastic_market_selector`), 1609-2005 (`GeoLiftMarketSelection`);
  `R/auxiliary.R` lines 123-150 (`limit_test_markets`) and 500-528
  (`MarketCorrelations`); `DESCRIPTION`; `LICENSE.md`.
- Used for:
  - `MarketSelection` calls `MarketCorrelations` when `dtw == 0` and
    `MarketMatching::best_matches` otherwise, with `warping_limit = 1`,
    `dtw_emphasis = dtw` and `matches` set to the number of markets minus one
    (`R/pre_test_power.R`, lines 63-78).
  - `GeoLiftMarketSelection` defaults to `dtw = 0` (line 1627).
  - `MarketCorrelations` drops the column named `location_2` after sorting each
    row by descending correlation (`R/auxiliary.R`, lines 513-525).
  - The licence statements: MIT in `LICENSE.md`, `GPL (>= 2)` in `DESCRIPTION`.
- Checks: `MarketSelection` and `MarketCorrelations` were run from this checkout
  (`reference.R`, `edge_cases.R`); the behaviour on a constant market and on an
  exact scaled copy is what those runs printed.

## marketmatching
- Reference: Larsen, K. MarketMatching, version 1.2.1 (CRAN, 2024-01-31).
  `github.com/cran/MarketMatching`, commit
  `5fe368e00a5ee62ca6ef20cf33ba150200a3a713`.
- Read: `R/functions.R` lines 25-161 (`calculate_distances`), 186-208
  (`create_market_vectors`) and 313-575 (`best_matches`); `DESCRIPTION`.
- Used for:
  - The distance is `dtw(test, ref, window.type = sakoeChibaWindow,
    window.size = warping_limit)$distance`, divided by `abs(sum(test))` (lines
    76-80).
  - A pair is skipped when either series has zero variance or the series is no
    longer than `2 * warping_limit + 1` (lines 70-75).
  - The ranking: `rank(RelativeDistance)`, `rank(-Correlation)`, the blend
    `w * dist_rank + (1 - w) * corr_rank`, then `arrange` (lines 141-145).
  - `dtw_emphasis` is clamped to `[0, 1]` (lines 342-349).
  - The licence, `GPL (>= 3)`.
- Checks: `best_matches` was run from this checkout; `gold/best_matches_dtw1.csv`
  is its output.

## dtw
- Reference: Giorgino, T. dtw, version 1.23-3. `github.com/cran/dtw`, commit
  `5a4aef71e14a3df0115104f58ffcdc3652859f12`.
- Read: `R/dtw.R` lines 298-299 (the defaults), `R/stepPattern.R` lines 833-840
  (`symmetric2`), `R/window.R` lines 129-132 (`sakoeChibaWindow`),
  `R/globalCostMatrix.R` line 65 (the first cell); `DESCRIPTION`.
- Used for:
  - The default step pattern is `symmetric2`: weight 2 on the diagonal step and
    1 on the other two.
  - `sakoeChibaWindow` admits the cells with `abs(jw - iw) <= window.size`.
  - The first cell of the cumulative table is the local cost, unweighted.
  - The licence, `GPL (>= 2)`.
- Checks: the installed package produced the distances in
  `gold/best_matches_dtw1.csv`; the port also equals `dtw-python` 1.9.0 with
  `window_type="sakoechiba"` and `window_size=1` on six random walks of 37
  periods, to the last bit (run once in the session that wrote this study, not
  kept as a test, since `dtw-python` is not a dependency).
