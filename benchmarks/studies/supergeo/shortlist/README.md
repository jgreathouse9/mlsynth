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

## The volume tree as the first search, more arms and seeds

`first_search.py <seasonal|grouped> <markets> <seed> <baseline|tree>[_stages]`.
`baseline` is `solve_exact` with the estimator's default budgets (5,000,000
search, 1,000,000 POPMUSIC, 500,000 certify nodes). `tree` runs `vtree.search`
with no incumbent and 200,000 nodes over the midpoint list (K = 5) and over
as many groups of least reduced cost, and hands the cheaper design to
`solve_exact` as `start=`. Seconds are single-threaded and count from the
start of the run, scoring and the root LP included; the tree-first totals
leave out the second scoring and root LP that `start=` repeats.

Arms the default budgets prove. Both orders return the same proved optimum on
every row.

| arm | seed | optimum | default order, s | tree first, s | tree's design (midpoint / reduced cost) |
|---|---|---|---|---|---|
| seasonal 60 | 0 | 5.759575 | 22.2 | 38.7 | |
| seasonal 60 | 1 | 2.715017 | 10.8 | 14.4 | |
| seasonal 60 | 2 | 4.677737 | 15.6 | 22.2 | |
| grouped 64 | 0 | 689.073015 | 10.8 | 15.5 | |
| grouped 64 | 1 | 657.775444 | 22.0 | 30.5 | |
| seasonal 80 | 0 | 6.260568 | 98.6 | 63.3 | 6.260568 / 6.513642 |
| seasonal 80 | 1 | 3.207087 | 64.5 | 60.2 | 3.362910 / 3.374611 |
| seasonal 80 | 2 | 5.069013 | 126.7 | 148.3 | 5.518454 / 5.546400 |

At 60 and 64 markets the tree's 25 s is more than the whole default run
saves. At 80 markets the result turns on whether the tree lands on the
optimum: on seed 0 it does, POPMUSIC then spends 98,267 nodes in place of
769,536, and the run is 35 s shorter; on seed 2 it does not, POPMUSIC spends
its whole 1,000,000 nodes from either start, and the tree's time is added.

Arms the default budgets do not prove (120 markets), first stages only. The
default order's design is the one after the quick search and the first
POPMUSIC; the tree's is the cheaper of its two lists.

| arm | seed | root bound | default: quick search | default: after POPMUSIC | at s | tree: midpoint list | tree: reduced cost list | at s |
|---|---|---|---|---|---|---|---|---|
| seasonal 120 | 0 | 8.306326 | 10.032800 | 9.446918 | 178 | 9.158143 | 9.405483 | 52 |
| seasonal 120 | 1 | 4.212842 | 5.124642 | 5.023765 | 169 | 4.967146 | 4.884859 | 50 |
| seasonal 120 | 2 | 6.050297 | 7.153425 | 7.130324 | 168 | 6.885698 | 6.801095 | 56 |
| grouped 120 | 0 | 1053.789747 | 1179.748145 | 1109.813744 | 424 | 1135.079331 | 1134.626817 | 49 |
| grouped 120 | 1 | 1044.026311 | 1170.735495 | 1105.404908 | 823 | none | 1117.728621 | 45 |

On the three seasonal arms the tree's design at about 50 s is below the
default order's design at about 170 s, by 3.1%, 2.8% and 4.6%. On grouped
seeds 0 and 1 POPMUSIC ends 2.2% and 1.1% below the tree, 375 s and 778 s later. The midpoint list and
the reduced-cost list of the same size each win on some arms (the reduced-cost list on four of five), and on grouped
seed 1 the tree found no design in the midpoint list within 200,000 nodes: the
gain comes from the tree, and the midpoint list is not a safe list alone.

## Halves of equal make-up as a constraint (E2)

`makeup.py <n> <K> <seeds> <spread ...>` on the grouped factor panels of
`twelve.py`: keep only the groups whose best split has the same count of
every stratum in both halves, and solve exactly over the kept groups. Cost is
relative to the whole arm's optimum, mean over panels with the worst panel in
brackets, then the panels where the constrained design is the optimum.

| markets | strata | spread | groups kept | true strata | k-means strata | k-means equals truth |
|---|---|---|---|---|---|---|
| 12 | 3 | 0.10 | 16.5% | 1.000, 20/20 | 1.000, 20/20 | 20/20 |
| 12 | 3 | 0.25 | 16.5% | 1.007 (1.141), 19/20 | 1.007 (1.141), 19/20 | 20/20 |
| 12 | 3 | 0.50 | 16.5% | 1.042 (1.484), 14/20 | 1.027 (1.204), 14/20 | 16/20 |
| 12 | 3 | 1.00 | 15.2% | 1.388 (2.563), 2/20 | 1.144 (1.748), 8/20 | 3/20 |
| 12 | 2 | 0.10 | 36.5% | 1.000, 20/20 | 1.000, 20/20 | 20/20 |
| 12 | 2 | 0.25 | 36.5% | 1.000, 20/20 | 1.000, 20/20 | 20/20 |
| 12 | 2 | 0.50 | 36.1% | 1.018 (1.264), 18/20 | 1.040 (1.264), 15/20 | 16/20 |
| 12 | 2 | 1.00 | 32.8% | 1.168 (1.556), 7/20 | 1.091 (1.389), 10/20 | 3/20 |
| 24 | 4 | 0.10 | 11.4% | 1.000, 10/10 | 1.000, 10/10 | 10/10 |
| 24 | 4 | 0.25 | 11.4% | 1.000, 10/10 | 1.000, 10/10 | 10/10 |
| 24 | 4 | 0.50 | 11.3% | 1.081 (1.152), 2/10 | 1.086 (1.240), 3/10 | 3/10 |
| 24 | 6 | 0.10 | 4.5% | 1.000, 10/10 | 1.000, 10/10 | 10/10 |
| 24 | 6 | 0.25 | 4.5% | 1.011 (1.056), 7/10 | 1.011 (1.056), 7/10 | 10/10 |
| 24 | 6 | 0.50 | 4.5% | 1.140 (1.259), 0/10 | 1.136 (1.395), 0/10 | 3/10 |

With strata as tight as a spread of 0.10 the constraint keeps 4.5% to 36.5%
of the groups and loses nothing on any panel. It starts to cost at a spread of
0.25 and at 0.50 it misses the optimum on most 24-market panels, by 8% to 14%
on average, whether the strata are the true ones or estimated. As a hard
constraint it is safe only when the strata are far better separated than the
within-stratum spread; the true strata do not rescue it, so the loss is in the
constraint, not in the clustering.

## POPMUSIC and variable neighbourhood search from the tree's design

`vns.py 120 <seed> 200`: from the tree's midpoint-list design, POPMUSIC with
its default 1,000,000 nodes, and a basic variable neighbourhood search (shake,
descend, move or not; Hansen and Mladenovic) for 200 s. The descent re-solves
exactly every pair of groups (8 markets, 35 partitions) and every triple among
a group's 6 nearest groups (12 markets, 5,775 partitions); a shake deals the
markets of 2 to 5 neighbouring groups at random into quads.

| seed | tree's design | at s | then POPMUSIC | at s | then VNS, 200 s | default order after its first POPMUSIC | at s |
|---|---|---|---|---|---|---|---|
| 0 | 9.158143 | 39 | 8.958669 | 199 | 9.158143 (441 shakes, none kept) | 9.446918 | 178 |
| 1 | 4.967146 | 34 | 4.938355 | 210 | 4.967146 (517 shakes, none kept) | 5.023765 | 169 |
| 2 | 6.885698 | 40 | 6.799366 | 227 | 6.885698 (539 shakes, none kept) | 7.130324 | 168 |

The tree's design is already optimal over every pair of its groups and every
near triple: the descent moves nothing, and no shake of up to 20 markets
followed by that descent ends below it. This agrees with POPMUSIC's own
record on this arm, where clusters of 16 to 56 markets improve nothing and the
first covers are taken at 64 markets. The improvements left are in
neighbourhoods of 64 markets and more, which only an exact re-cover searches,
so POPMUSIC stays and these VNS moves do not replace it.

The tree followed by POPMUSIC is the strongest start measured. On seed 0 it
reaches 8.958669 at 199 s; the default order is at 9.446918 at 178 s and ends
its whole run at 9.004596 after 1,147 s. On seeds 1 and 2 it is 1.7% and 4.6%
below the default order's design at a comparable time. Three seeds of one
panel family; the grouped panels have the tree's design only.
