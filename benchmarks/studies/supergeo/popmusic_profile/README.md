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

## Limits

One panel family at 90 and 120 markets, three seeds; the airport arm is a
reconstruction and is easy (0.93% above its root bound at the start). The
tables say where the work went, not what a changed rule would return: a cap or
another first size changes which clusters are drawn afterwards.
