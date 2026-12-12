# A shortlist before the search

Measurements for the first-suggestion step of the roadmap
(jgreathouse9/mlsynth#1322). Seasonal Q = 2 arms unless stated,
single-threaded.

## Where the time goes at 120 markets

`stage_profile.py 120`: `columns.solve_exact` with the estimator's default
budgets, its verbose log stamped.

| stage | seconds | design cost after it |
|---|---|---|
| score 8,502,550 groups | 10 | |
| root LP | 15 | bound 8.306 |
| quick search | 7 | 10.033 |
| POPMUSIC | 146 | 9.447 |
| proof search, stopped at 5,000,000 nodes | 687 | 9.007 |
| POPMUSIC | 214 | 9.005 |
| certify rounds | 66 | bound 8.606, gap 4.43% |

Inside the proof search the design fell from 9.447 to 9.097 in its first
100,000 nodes (10 s); the other 677 s lowered it by 1%.

## Strata of similar markets do not hold the optimum

`market_strata.py <n>`: balanced k-means on the cost's rows, the proved
optimum, and the root LP's shortlist (groups the root bound cannot exclude at
the optimum).

| markets | strata | optimal groups inside one stratum | LP shortlist inside | best design inside the strata / optimum |
|---|---|---|---|---|
| 60 | 2 of 30 | 3 of 15 | 18.2% | 1.504 |
| 60 | 4 of 15 | 0 of 15 | 4.8% | 2.632 |
| 80 | 2 of 40 | 2 of 20 | 19.2% | 1.290 |
| 80 | 4 of 20 | 1 of 20 | 4.5% | 1.920 |

The LP shortlist is 4,250 of 523,625 groups at 60 markets and 8,003 of
1,666,900 at 80.

## Twelve markets with known strata

`twelve.py <K> <seeds> <spread ...>`: the grouped factor model of
`strata_twins.py` without masking factors, 12 markets in K communities, 20
panels a row.

| true strata | spread | strata recovered exactly | optimum's groups inside a true stratum | cost inside the true strata / optimum | optimum's groups whose halves have the same strata make-up |
|---|---|---|---|---|---|
| 3 of 4 | 0.10 | 20 of 20 | 6.7% | 1.172 | 100% |
| 3 of 4 | 0.25 | 20 of 20 | 6.7% | 1.233 | 96.7% |
| 3 of 4 | 0.50 | 16 of 20 | 10.0% | 1.542 | 80.0% |
| 2 of 6 | 0.10 | 20 of 20 | 26.7% | 2.144 | 100% |
| 2 of 6 | 0.25 | 20 of 20 | 13.3% | 2.246 | 100% |
| 2 of 6 | 0.50 | 16 of 20 | 15.0% | 2.633 | 93.3% |

Balanced k-means recovers clear strata. The optimum does not stay inside
them: its groups cross strata with halves of the same make-up (one market of
stratum s and one of stratum t on each side), which balances the strata's
factors as well as a group inside one stratum does and leaves many more
groups to choose from.

## Halves, not markets

A group of two pairs costs the squared distance between the pairs' midpoints
on the cost's rows (`midpoint.py 60` reproduces the optimum, 5.759575, as the
sum). For each half of the optimal design at 60 markets, the rank of its
partner among the 1,770 pairs by midpoint distance: median 1, 90th percentile
3, largest 21. The 21 nearest partners of every pair are 18,585 groups and
hold the whole optimal design.
