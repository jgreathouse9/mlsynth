# Where POPMUSIC's work goes

For jgreathouse9/mlsynth#1325. `profile.py` runs `popmusic.improve` with the
estimator's default budgets (1,000,000 nodes, 5e9 group visits) and records
every subproblem through wrappers on `popmusic.cluster` and `vtree.search`; the
library is not changed. `table.py` prints the table per cluster size from a
record. Library at `main` a4c4c8e, Python 3.13.18, numpy 2.5.3, numba 0.68.1,
every thread count set to 1, four runs at a time on 4 cores (so the seconds are
those of a shared machine; nodes and visits are deterministic).

```
python profile.py <markets> <seed> <start|tree> results/<name>.json
FREIGHT=<cargo_data_parallel.csv> python profile.py 75 0 start results/air75_start.json
python table.py results/*.json > results/tables.md
```

Arms: seasonal Q = 2 at 90 and 120 markets, seeds 0 to 2, from the library's
start design (`cover.start_design`) and from the volume tree's design
(`vtree.search`, no incumbent, 200,000 nodes, the 200 n groups of least reduced
cost). The airport arm is the 75 airports with a complete monthly series and
the largest mean freight in `data/RawData/cargo_data_parallel.csv` of
github.com/jgreathouse9/GSUmetricspolicy, December 2006 to July 2024, every
month in the window. The earlier study's choice of 75 airports is not recorded,
and this arm is not it: POPMUSIC places 5,980 nodes here against 245,658 there.
On the airport arm the tree's start found no design in its 200,000 nodes, so
only the library's start was run.

## One row a run

| markets | seed | start | start cost | after POPMUSIC | removed | visits before the first cover | after the last | at sizes with no cover | sizes that paid | largest tree, nodes |
|---|---|---|---|---|---|---|---|---|---|---|
| 90 | 0 | start | 7.884968 | 7.436447 | 5.69% | 0.2% | 61.2% | 58.0% | 40, 64 | 193,152 |
| 90 | 0 | tree | 7.060507 | 7.047891 | 0.18% | 5.4% | 93.3% | 90.0% | 72 | 291,480 |
| 90 | 1 | start | 4.505255 | 3.866090 | 14.19% | 2.4% | 63.5% | 63.0% | 48, 56 | 155,528 |
| 90 | 1 | tree | 3.899586 | 3.899586 | 0.00% | 100.0% | 100.0% | 100.0% | none | 464,297 |
| 90 | 2 | start | 7.055323 | 6.286594 | 10.90% | 2.2% | 8.0% | 0.6% | 48, 56, 64 | 253,630 |
| 90 | 2 | tree | 6.253080 | 6.158283 | 1.52% | 47.3% | 20.9% | 47.3% | 72 | 174,769 |
| 120 | 0 | start | 10.032762 | 9.446918 | 5.84% | 5.3% | 5.3% | 3.8% | 64, 72 | 185,605 |
| 120 | 0 | tree | 9.158345 | 9.068709 | 0.98% | 19.5% | 33.1% | 9.1% | 80 | 164,725 |
| 120 | 1 | start | 5.124642 | 5.023765 | 1.97% | 0.0% | 99.9% | 99.9% | 16, 24 | 240,070 |
| 120 | 1 | tree | 4.884859 | 4.857365 | 0.56% | 26.0% | 54.6% | 62.5% | 72 | 88,277 |
| 120 | 2 | start | 7.153425 | 7.130324 | 0.32% | 28.4% | 0.0% | 8.2% | 72, 80 | 124,639 |
| 120 | 2 | tree | 6.801095 | 6.801095 | 0.00% | 100.0% | 100.0% | 100.0% | none | 178,249 |
| 75 airports | - | start | 8571399.03 | 8533024.73 | 0.45% | 0.8% | 65.7% | 65.5% | 24, 48 | 1,083 |

The airport arm's 8533024.727187 is its optimum (`solve_exact` proves it in
10.9 s); POPMUSIC used 293,760,401 of its 5e9 visits there and ended because
its sizes ran out.

## By cluster size, three seeds together

Share of visits is the mean over the three seeds of the size's share of its
run's visits; cost removed is the mean share of the start's cost.

90 markets, from the start design:

| size | subproblems | nodes | share of visits | covers | cost removed | largest tree | visits a subproblem |
|---|---|---|---|---|---|---|---|
| 16 to 32 | 158 | 1,158 | 0.1% | 0 | 0 | 28 | under 1M |
| 40 | 51 | 3,146 | 0.4% | 1 | 0.40% | 797 | 1M |
| 48 | 64 | 142,603 | 5.4% | 4 | 1.65% | 34,287 | 13M |
| 56 | 61 | 541,941 | 19.4% | 9 | 5.24% | 155,528 | 48M |
| 64 | 65 | 885,547 | 37.2% | 8 | 2.97% | 253,630 | 86M |
| 72 | 16 | 637,736 | 31.5% | 0 | 0 | 193,152 | 296M |
| 80 | 1 | 131,076 | 5.9% | 0 | 0 | 131,076 | 885M |

90 markets, from the tree's design:

| size | subproblems | nodes | share of visits | covers | cost removed | largest tree | visits a subproblem |
|---|---|---|---|---|---|---|---|
| 16 to 48 | 260 | 3,605 | 1.0% | 0 | 0 | 141 | 2M at most |
| 56 | 46 | 13,348 | 1.6% | 0 | 0 | 1,964 | 5M |
| 64 | 47 | 319,767 | 16.5% | 0 | 0 | 88,911 | 53M |
| 72 | 25 | 650,661 | 32.1% | 3 | 0.56% | 176,631 | 193M |
| 80 | 7 | 972,372 | 48.8% | 0 | 0 | 464,297 | 1,045M |

120 markets, from the start design:

| size | subproblems | nodes | share of visits | covers | cost removed | largest tree | visits a subproblem |
|---|---|---|---|---|---|---|---|
| 16, 24 | 150 | 774 | 0.1% | 2 | 0.65% | 25 | under 1M |
| 32 to 56 | 310 | 9,284 | 3.6% | 0 | 0 | 1,331 | 4M at most |
| 64 | 94 | 180,793 | 12.8% | 4 | 1.25% | 38,233 | 20M |
| 72 | 75 | 1,370,825 | 76.7% | 4 | 0.79% | 240,070 | 153M |
| 80 | 3 | 113,410 | 6.8% | 1 | 0.02% | 69,237 | 342M |

120 markets, from the tree's design:

| size | subproblems | nodes | share of visits | covers | cost removed | largest tree | visits a subproblem |
|---|---|---|---|---|---|---|---|
| 16 to 56 | 430 | 7,117 | 3.3% | 0 | 0 | 304 | 4M at most |
| 64 | 66 | 15,840 | 4.2% | 0 | 0 | 1,689 | 10M |
| 72 | 70 | 165,300 | 17.1% | 1 | 0.19% | 88,277 | 37M |
| 80 | 44 | 1,080,919 | 70.5% | 2 | 0.33% | 178,249 | 240M |
| 88 | 2 | 80,359 | 4.9% | 0 | 0 | 71,471 | 369M |

The table per run is in `results/tables.md`, the records in `results/*.json`,
the runs' output in `results/*.log`.

## Reading

1. The limit that ends POPMUSIC is the work limit. All twelve seasonal runs
   stop at 5e9 group visits after 373,595 to 925,205 of their 1,000,000 nodes.
   The one subproblem "stopped by a cap" in each run is the last one, cut by
   what was left of the budget. `SUB_LIMIT` (2,000,000 nodes) never binds: the
   largest tree placed 464,297.
2. The small sizes cost almost nothing. Sizes up to 40 at 90 markets take 0.5%
   of the visits from the start design and under 1% from the tree's; sizes up
   to 56 at 120 markets take 3.7% and 3.3%. Starting at a larger size
   (jgreathouse9/mlsynth#1327) can return at most that.
3. The work is at the two or three largest sizes the budget reaches, where one
   subproblem costs 50M to 1,000M visits: sizes 64 and up hold 75% of the
   visits at 90 markets from the start design and 97% from the tree's; sizes
   72 and up hold 84% and 93% at 120.
4. The covers are there too. From the start design the sizes that pay are 48
   to 64 at 90 markets and 64 to 72 at 120 (seed 1 at 120 is the exception:
   two covers at 16 and 24, then nothing). From the tree's design they are 72
   at 90 markets and 72 to 80 at 120: a better start moves the paying size up
   by one or two steps, to where a subproblem costs 4 to 10 times as much.
5. From the tree's design POPMUSIC removes little for its budget: 0.18%, 0%
   and 1.52% at 90 markets, 0.98%, 0.56% and 0% at 120. Two of six runs take no
   cover at all.
6. The budget runs out inside the paying sizes. A stop rule on passes without
   a cover (jgreathouse9/mlsynth#1328) would have fired in no run before the
   budget did: the passes without a cover are the cheap early ones. What the
   runs waste is work after the last cover (0 to 100%, median 58%) and work in
   single large trees that take nothing: seven subproblems of size 80 take 49%
   of the visits from the tree's design at 90 markets and no cover.
7. A cap on one subproblem's visits (jgreathouse9/mlsynth#1330) is the lever
   these tables point to, with the measure changed from nodes to visits: the
   node cap is 4 to 23 times above the largest tree a run placed, and visits are
   what the stage runs out of.

## A visit cap on one subproblem

`capsweep.py` gives every subproblem's tree at most a cap in group visits, with
the estimator's budgets otherwise unchanged. The design's distance above the
root bound after POPMUSIC, logs in `caps/`:

```
python capsweep.py <markets> <seed> <start|tree> 0 50 100 200 400
```

| markets | seed | start | no cap | 25M | 50M | 100M | 200M | 400M |
|---|---|---|---|---|---|---|---|---|
| 90 | 0 | start | 16.23% | | 11.53% | 10.39% | 14.64% | 16.22% |
| 90 | 1 | start | 10.49% | | 11.68% | 9.58% | 9.84% | 12.25% |
| 90 | 2 | start | 13.83% | | 13.40% | 10.90% | 13.00% | 11.20% |
| 90 | 3 | start | 11.69% | 12.85% | 14.96% | 12.35% | | |
| 90 | 4 | start | 13.91% | 11.40% | 9.69% | 9.97% | | |
| 90 | 5 | start | 17.66% | 10.90% | 11.43% | 8.32% | | |
| 90 | 0 | tree | 10.16% | | 8.37% | 8.37% | 8.10% | 8.10% |
| 90 | 1 | tree | 11.45% | | 11.45% | 11.45% | 11.41% | 10.74% |
| 90 | 2 | tree | 11.51% | | 12.83% | 9.60% | 12.83% | 13.22% |
| 90 | 3 | tree | 11.34% | 11.34% | 11.34% | 11.34% | | |
| 90 | 4 | tree | 7.14% | 9.40% | 9.18% | 9.18% | | |
| 90 | 5 | tree | 7.30% | 10.23% | 9.98% | 8.32% | | |
| 120 | 0 | start | 13.73% | | 7.89% | 13.31% | 14.17% | 13.41% |
| 120 | 1 | start | 19.25% | | 14.86% | 16.69% | 19.25% | 19.25% |
| 120 | 2 | start | 17.85% | | 14.89% | 16.00% | 18.22% | 18.22% |
| 120 | 4 | start | 16.82% | 17.91% | 14.85% | 17.21% | | |
| 120 | 5 | start | 14.19% | 13.12% | 15.40% | 19.32% | | |
| 120 | 0 | tree | 9.18% | | 6.75% | 9.43% | 9.43% | 9.77% |
| 120 | 1 | tree | 15.30% | | 14.58% | 15.31% | 15.31% | 15.30% |
| 120 | 2 | tree | 12.41% | | 12.41% | 12.41% | 12.41% | 12.41% |
| 120 | 3 | tree | 12.25% | 12.25% | 12.25% | 12.25% | | |
| 120 | 4 | tree | 11.45% | 11.45% | 11.45% | 11.45% | | |
| 120 | 5 | tree | 10.56% | 10.63% | 10.63% | 9.88% | | |

The 120-market seed 3 arm has no start design (`cover.start_design` finds none
in its 200,000 nodes) and is left out of the start rows.

On seeds 0 to 2 the 50M and 100M caps each win on 8 arms and lose on 2, and
the mean falls from 13.45% to 11.72% and 11.95%. On seeds 3 to 5, run after
those were seen, every cap wins on 3 and loses on 5 of 11. Over the 23 arms
the 50M cap wins 11 and loses 7; from the start design 8 and 3 (mean 15.06% to
12.78%), from the tree's design 3 and 4 (10.84% to 10.94%). The result on one
arm is not monotone in the cap (90 markets, seed 5, start: 17.66%, 10.90%,
11.43%, 8.32% at none, 25M, 50M, 100M).

## The order the clusters are drawn in

`seedsweep.py` runs POPMUSIC from the library's start design with four
generator seeds (`seed=`; the library's is 0) at the full budgets, and at a
quarter of both budgets. Logs in `seeds/`.

```
python seedsweep.py <markets> <seed>
```

| markets | seed | full budget, generator seeds 0 to 3 | range, points | best of four quarter budgets |
|---|---|---|---|---|
| 90 | 0 | 16.23%, 16.23%, 14.40%, 12.76% | 3.47 | 18.14% |
| 90 | 1 | 10.49%, 15.26%, 11.98%, 18.61% | 8.11 | 17.19% |
| 90 | 2 | 13.83%, 10.62%, 8.92%, 16.12% | 7.20 | 13.25% |
| 90 | 3 | 11.69%, 18.10%, 14.09%, 15.18% | 6.41 | 20.09% |
| 90 | 4 | 13.91%, 13.26%, 10.60%, 8.66% | 5.25 | 12.81% |
| 90 | 5 | 17.66%, 19.83%, 18.65%, 19.49% | 2.18 | 22.40% |
| 120 | 0 | 13.73%, 15.58%, 14.83%, 12.83% | 2.75 | 17.83% |
| 120 | 1 | 19.25%, 19.25%, 19.25%, 19.25% | 0.00 | 19.25% |
| 120 | 2 | 17.85%, 16.73%, 17.77%, 17.19% | 1.12 | 17.92% |
| 120 | 4 | 16.82%, 21.53%, 18.13%, 17.76% | 4.71 | 18.13% |
| 120 | 5 | 14.19%, 19.27%, 18.38%, 17.59% | 5.08 | 20.83% |

1. The generator seed alone moves the result by 0 to 8.11 points of gap,
   median 4.71. The visit cap's differences are inside that spread: a cap
   changes which clusters are drawn afterwards, and so does a seed. The cap is
   not shown to do more than redraw.
2. Splitting the budget does not pay. The best of four quarter-budget runs,
   which together cost one run, is worse than the library's single run on 8 of
   11 arms and better on 2: a quarter budget ends before the sizes that pay.
3. The best of four full-budget runs is at or below the library's run on every
   arm by construction, and below it on 5 of 11: 13.64% against 15.06% on
   average. It costs four times the work, and one run's wall time on four
   threads, since the compiled tree releases the GIL.
4. A comparison of two POPMUSIC rules on one generator seed cannot separate
   them unless they differ by more than about 5 points of gap. This applies to
   the cap above and to the single-seed comparisons behind the current rules.

## To the end of the solve

`endtoend.py` runs `columns.solve_exact` at the estimator's default budgets
with `popmusic.SEED` set, on the 90-market seed 1 arm, which the defaults
prove. Four runs at a time on 4 cores; logs in `endtoend/`.

| generator seed | after POPMUSIC | above the root bound | end of the solve | nodes | seconds |
|---|---|---|---|---|---|
| 0 | 3.866090 | 10.49% | 3.735048, proved | 2,398,843 | 194.7 |
| 1 | 4.032700 | 15.26% | 3.735048, proved | 2,722,070 | 216.2 |
| 2 | 3.917914 | 11.98% | 3.735048, proved | 2,647,203 | 208.1 |
| 3 | 4.149934 | 18.61% | 3.735048, proved | 2,884,074 | 222.4 |

Designs 8.11 points of gap apart after POPMUSIC end at the same proved optimum,
20% apart in nodes and 14% apart in seconds. The proof finds its own designs;
what POPMUSIC hands it decides little of the solve.

## Limits

One panel family at 90 and 120 markets, three seeds; the airport arm is a
reconstruction and is easy (0.93% above its root bound at the start). The
tables say where the work went, not what a changed rule would return: a cap or
another first size changes which clusters are drawn afterwards.
