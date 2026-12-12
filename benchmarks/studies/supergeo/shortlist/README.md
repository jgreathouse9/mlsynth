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

## Start designs without the LP

`differencing.py <n>`: the markets paired by a minimum-weight matching, each
pair a difference, the differences matched so they cancel
(`networkx.min_weight_matching`). `unions.py <n>`: from that start, exact
re-solves of every pair of groups and of triples of neighbouring groups.

| markets | differencing start | after re-solves of 2 and 3 groups | seconds |
|---|---|---|---|
| 60 | 1.717 of the optimum | 1.400 | 0.5 |
| 80 | 2.260 of the optimum | 1.662 | 1.3 |
| 120 | 1.851 of 9.004596 | 1.594 | 0.9 |

Re-matching the halves on midpoint distance, and re-matching the differences
under either crossing of a group, leave the differencing start unchanged at
all three sizes: it is a fixed point of the three matchings.

## The midpoint shortlist searched by the library's tree

`knn_tree.py 120 200000 3 5 10 21`: the K nearest disjoint pairs of every pair
form the list; `vtree.search` runs over it from the root LP's duals with no
incumbent and 200,000 nodes. Scoring and the root LP take 22 s before any row
of this table.

| list | groups | design at 200,000 nodes | tree seconds |
|---|---|---|---|
| K = 3 | 15,477 | 9.172721 | 12.4 |
| K = 5 | 24,715 | 9.158143 | 13.3 |
| K = 10 | 46,904 | 9.247044 | 13.8 |
| K = 21 | 93,339 | 9.176023 | 14.3 |
| least reduced cost | 380,985 | 9.193241 | 21.9 |
| least reduced cost | 100,000 | 9.244260 | 15.6 |
| least reduced cost | 30,000 | 9.101013 | 13.3 |

For comparison, `solve_exact`'s default stages on the same arm reach 10.033
after the quick search (32 s from the start) and 9.447 after POPMUSIC (178 s);
the run ends at 9.005 after 1,147 s. The volume tree as the first search gives
9.10 to 9.25 within 36 s of the start on every list tried. A list of 15,477
groups built from midpoints does as well as the 380,985 groups of least
reduced cost. One arm, one seed.

`knn_cover.py`: the same lists handed to HiGHS as an exact cover, with no LP
over every group. At 60 markets, K = 5 (5,736 groups) gives 1.017 of the
optimum at the 60 s limit; at 120 markets, K = 21 gives 13.127 at the 120 s
limit and K = 5 returned no design. The list is not the limit there; the
solver is.
