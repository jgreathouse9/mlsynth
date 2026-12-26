# Supergeo base problem: certified search and branch, cut and price

An exploratory study, not a benchmark case or library code. Timings are
machine-dependent and were taken on one core.

## The problem

Chen, Doudchenko, Jiang, Stein and Ying (2023) partition `N` geos into
supergeos, groups of 2 to 4, and split each group into a treated side and a
control side. With `z_i` a geo's pretest total, a group `G` costs

    score(G) = min over non-empty proper A of (2 Z_A - Z_G)^2,

the squared imbalance of its best split, and a design minimises the sum over its
groups. It is a set-partitioning problem with one column per group: about 80
million columns at `N = 210`. It contains number partitioning, so it is strongly
NP-hard.

## Method

- Column generation over the set-partitioning master (`sg.py`), with exact
  pricing: a full scan of every group of 2 to 4 (`sg._scan`), or a
  meet-in-the-middle search that lists the signed halves of at most two geos,
  sorts them, and searches a window around each (`mitm.py`, `mitm_par.py`).
- The Lagrangian bound `sum(pi) + (N / lo) min(0, min reduced cost)`, valid for
  any duals, and reduced-cost elimination: a column whose reduced cost exceeds
  the gap between the incumbent and the bound cannot be in a better design.
- A parity cut for odd `N` (`parity.py`): halving and rounding the partition
  rows gives "at least one odd-size group", a Chvatal-Gomory cut over every row.
- Subset-row cuts on triples of rows (`sr.py`; Jepsen, Petersen, Spoorendonk and
  Pisinger 2008).
- An exact layer (`mitm_exact.py`, `exactnb.py`, `verify_nb.py`,
  `certify_exact.py`): floating point finds a superset under a proven rounding
  margin (Rump 2010, Sect. 2-3), and membership, the bound and the optimum are
  decided exactly, by `Fraction` or by error-free transformations (TwoSum,
  Dekker's TwoProduct, Shewchuk's expansions) in numba. The final optimum over
  the surviving columns is proven by an exact-cover search with
  fewest-fitting-columns branching.
- Branch and price with Ryan and Foster (1981) pair branching (`bnp.py`), and
  branch, cut and price (`bcp.py`): subset-row cuts at every node, and branching
  on the group of the fractional market with the fewest viable groups.

## Findings

1. Column generation is cheap; the bound is weak. On all 40 GeoLift markets
   (4 pretest weeks) the LP bound is 0.27 of the optimum. At `N = 210`
   (simulated, lognormal sizes) column generation converges in about 40 s and
   the bound is 2.8e-6 against a best design of 0.0039. A MIP over the 85,547
   surviving columns did not close that gap in 25 minutes.
2. The pretest optimum overfits. On GeoLift the certified optimum scored no
   better on the following 4 weeks than designs 100 to 10,000 times worse on the
   pretest.
3. The integrality gap has two kinds. Arithmetic cancellation (number
   partitioning) leaves 0.27 on GeoLift, and every violated subset-row cut lifts
   it only to 0.33. Parity (odd `N`, every geo near the same size) is closed
   exactly by the one parity cut: on the 27-geo panel the bound equals the
   optimum in 24 of 25 windows.
4. HiGHS's "Optimal" is optimal to about 1e-6. Over the 25 windows of the
   27-geo panel the exact search found HiGHS's design above the exact optimum in
   17, by up to 5e-5 relative. The certificate in `certify_exact.py` is exact
   from end to end, including the rescaling of the costs, which uses a power of
   4 so that `z * 2^k` is exact.
5. On small GeoLift subsets an outlier explains a weak root. On one 12-market
   subset a market 2.3 times any other has to sit one against three; the LP
   spreads it over two near-balanced groups whose leftovers cannot balance
   (root bound 0.004 of the optimum). Group branching on that market proves the
   optimum in 23 children, against 419 nodes of plain pair branching.

## Branch, cut and price on 12-market GeoLift subsets

Five subsets (seed 2026), every optimum checked against brute force over every
partition (`python -m benchmarks.studies.supergeo.scale 12 5`):

| subset | branch and price | branch, cut and price | root bound / optimum with cuts |
| --- | --- | --- | --- |
| 0 | 419 nodes, 44.1 s | 68 nodes, 17.1 s; 24 nodes, 6.3 s with a 2 s incumbent | 0.051 |
| 1 | 3 nodes, 0.5 s | 1 node, 0.2 s | 1.000 |
| 2 | 19 nodes, 2.0 s | 1 node, 0.3 s | 1.000 |
| 3 | 5 nodes, 0.9 s | 1 node, 0.7 s | 1.000 |
| 4 | 9 nodes, 1.1 s | 1 node, 0.5 s | 1.000 |

Without an incumbent every group of the outlier counts as viable, the count
exceeds the group-branching limit (64), and the search pair-branches until it
finds a design.

## Scaling to 16 and 20 markets

Three subsets each (seed 2026), branch, cut and price with a 2 s exact-repair
incumbent, every optimum checked against the exact certificate
(`python -m benchmarks.studies.supergeo.scale K 3 300`):

| K | subset | branch and price | branch, cut and price | root bound / optimum: plain, with cuts | group / pair branches |
| --- | --- | --- | --- | --- | --- |
| 16 | 0 | 3 nodes, 0.6 s | root, 2.6 s | 0.536, 1.000 | 0 / 0 |
| 16 | 1 | 121 nodes, 13.7 s | 35 nodes, 8.4 s | 0.246, 0.425 | 2 / 0 |
| 16 | 2 | 61 nodes, 6.3 s | 10 nodes, 4.4 s | 0.203, 0.671 | 1 / 0 |
| 20 | 0 | 1,337 nodes, 124.5 s | 346 nodes, 43.8 s | 0.055, 0.093 | 26 / 0 |
| 20 | 1 | 53 nodes, 6.0 s | 20 nodes, 6.1 s | 0.248, 0.401 | 3 / 0 |
| 20 | 2 | 161 nodes, 16.7 s | 55 nodes, 11.4 s | 0.222, 0.352 | 5 / 0 |

Branch, cut and price takes 2.7 to 3.9 times fewer nodes at 20 markets, and
group branching did all of its branching.

## Rank-1 cuts on 4 and 5 rows

Root bound over the exact optimum after separating to a fixed point, subset-row
cuts only against every family of `rank1.py` (3 rows with 1/2; 4 rows with 1/3
and with (2/3, 1/3, 1/3, 1/3); 5 rows with 1/3 and with 1/2)
(`python -m benchmarks.studies.supergeo.rank1_bounds`):

| instance | no cuts | subset-row cuts | every rank-1 family |
| --- | --- | --- | --- |
| 12 markets, subset 0 (outlier) | 0.004 | 0.051 | 1.000 (170 cuts, 1 s) |
| 16 markets, subset 0 | 0.536 | 1.000 | 1.000 |
| 16 markets, subset 1 | 0.246 | 0.425 | 0.702 (191 cuts, 3 s) |
| 16 markets, subset 2 | 0.203 | 0.671 | 0.961 (171 cuts, 2 s) |
| 20 markets, subset 0 | 0.055 | 0.093 | 0.173 (161 cuts, 4 s) |
| 20 markets, subset 1 | 0.248 | 0.401 | 0.634 (163 cuts, 1 s) |
| 20 markets, subset 2 | 0.222 | 0.352 | 0.426 (147 cuts, 2 s) |
| 40 markets (all GeoLift) | 0.273 | 0.326 | 0.357 (174 cuts, 13 s) |

The 4- and 5-row cuts close the coupling gap: the outlier subset, whose bound
subset-row cuts left at 0.051, becomes exact at the root. They close less of the
cancellation gap, and less as the number of markets grows: 0.31 of what
subset-row cuts left at 16 markets on average, 0.1 to 0.4 at 20, 0.05 at 40.

### Rank-1 cuts inside branch, cut and price

Every rank-1 family separated at every node (`BCP(families=rank1.FAMILIES)`)
against subset-row cuts alone, 2 s incumbent, optima checked against the exact
certificate (`python -m benchmarks.studies.supergeo.compare_cuts K 3`):

| instance | subset-row cuts | every rank-1 family |
| --- | --- | --- |
| 16 markets, subset 0 | root, 3.4 s | root, 3.4 s |
| 16 markets, subset 1 | 35 nodes, 10.9 s | 7 nodes, 6.8 s |
| 16 markets, subset 2 | 10 nodes, 4.1 s | 10 nodes, 5.5 s |
| 20 markets, subset 0 | 346 nodes, 43.0 s | 104 nodes, 84.4 s (850 cuts) |
| 20 markets, subset 1 | 20 nodes, 5.9 s | 5 nodes, 5.3 s |
| 20 markets, subset 2 | 55 nodes, 11.2 s | 21 nodes, 13.2 s (395 cuts) |

The rank-1 families cut nodes by up to 5 times. Time follows only when the cut
pool stays small: pricing evaluates every cut for every column, and separation
over row sets of 4 and 5 runs at every node, so on the hardest subset 850 cuts
made each node 6.5 times dearer than with subset-row cuts.

### Cut management

`BCP(..., purge_after=5, deep_depth=1, max_active=250)`: a cut is dropped after 5
LP solves with a zero dual, every family is separated only to depth 1 (subset-row
cuts below), and at most 250 cuts stay in the pool. Same subsets, optima checked
against the exact certificate:

| instance | subset-row cuts | rank-1 | rank-1 managed |
| --- | --- | --- | --- |
| 16 markets, subset 0 | root, 3.9 s | root, 3.3 s | root, 2.6 s |
| 16 markets, subset 1 | 35 nodes, 11.2 s | 7 nodes, 7.0 s | 7 nodes, 6.7 s |
| 16 markets, subset 2 | 10 nodes, 4.1 s | 10 nodes, 5.4 s | 10 nodes, 4.9 s |
| 20 markets, subset 0 | 346 nodes, 44.1 s | 104 nodes, 85.0 s (850 cuts) | 158 nodes, 44.7 s (largest pool 221) |
| 20 markets, subset 1 | 20 nodes, 5.9 s | 5 nodes, 5.4 s | 5 nodes, 5.0 s |
| 20 markets, subset 2 | 55 nodes, 12.1 s | 21 nodes, 13.5 s (395 cuts) | 21 nodes, 8.9 s (largest pool 184) |

Managed rank-1 cuts are the fastest or level on every instance and keep most of
the node reduction. On the hardest subset they give up part of it (158 nodes
against 104) for nodes six times cheaper, and match subset-row cuts in time with
under half their nodes.

### Tuning the depth limit and purge age

Grid over the depth to which every rank-1 family is separated (0, 1, 2, 3, every
depth) and the purge age (2, 5, 10, never), pool capped at 250, on 20-market
subsets 0 to 2; the best two and two baselines then on held-out subsets 3 to 5
(`python -m benchmarks.studies.supergeo.tune_cuts tune` / `validate`). All 75 runs
found the optimum the exact certificate gives.

| setting | tuning: time, nodes | held out: time, nodes |
| --- | --- | --- |
| every depth, purge 2 | 57.5 s, 130 | 42.6 s, 69 |
| depth 2, purge 2 | 58.7 s, 130 | 43.0 s, 69 |
| depth 1, purge 5 | 71.7 s, 184 | 46.2 s, 74 |
| subset-row cuts | 67.4 s, 421 | 46.5 s, 192 |
| every depth, never purge | 79.9 s, 130 | |
| depth 0, never purge | 118.8 s, 380 | |

The purge age sets the cost of a node: a cut dropped after 2 LP solves with a zero
dual is fastest at every depth, and never purging costs about 40% more time for
the same tree. The depth limit sets the tree: depth 0 loses the whole node
reduction and depth 1 about half of it, and from depth 2 the tree is the one
unrestricted separation gives. With purge age 2 no depth limit is needed
(`bcp.managed()`): 2.8 to 3.2 times fewer nodes than subset-row cuts, in 8 to 15%
less time. Per instance the time is mixed (held-out subset 3: 13.0 s against
9.2 s), so the gain is in total time and in nodes.

The managed property test found a defect in both searches: with integer sizes the
root LP can be 0, so the cost rescale fired at a later node while the incumbent
and the open bounds stayed in the old units (2/128 reported for an optimum of 2).
The scale is now fixed after the root.

## Starting heuristics

Cost of the starting design over the exact optimum
(`python -m benchmarks.studies.supergeo.heuristics`; `N = 210` left out for now):

| instance | pairs + repair 2 s | greedy | GRASP 2 s | GRASP + LP-guided MIP 1 s |
| --- | --- | --- | --- | --- |
| 12 markets, 5 subsets | 1 on all | 1 to 652 | 1 on all | 1 on all |
| 16 markets, 3 subsets | 1 on all | 4.5 to 4,813 | 1 on all | 1 on all |
| 20 markets, subset 0 | 1 | 197 | 1.026 | 1.026 |
| 20 markets, subset 1 | 1.064 | 1.064 | 1 | 1 |
| 20 markets, subset 2 | 1 | 4,480 | 1.274 | 1 |
| 40 markets (all GeoLift) | 53.7 | 932 | 2.14 | 2.14 |

The largest-first greedy alone is a poor design: the last markets it places are
forced together however badly they balance. Up to 20 markets the incumbent the
search already used was optimal on 10 of 11 instances, so the nodes in the
scaling tables above go to the proof, not the search for a design. At 40 markets
GRASP is 25 times closer to the optimum than pairs plus repair, and a 1 s MIP over
the root's columns did not improve it; the earlier restricted master over 5,000
low-reduced-cost columns found the 40-market optimum in 18 s. The cuts close less of the root gap
as `K` grows (all of it on four of five 12-market subsets; 0.09 to 0.40 of the
optimum at 20 markets), so the search depends more on the incumbent.

## Fifty markets: why branch, cut and price is slow

Two 50-market instances (`fifty.py`): the 50-state, 40-month panel of the SYNDES
benchmark (`basedata/urate_cps.csv`, months 34 to 37 summed) and 50 lognormal
sizes (seed 2026). Every run below used one thread per process, four processes
on four cores, 30 minutes; the profile ran alone. Measurements: `rca50.py`.
Certified optima: `fifty_optima.json`.

Incident. Both arms (subset-row cuts; `bcp.managed()`) hit the time limit on both
instances. The exact certificate solved both, in 24 s (lognormal) and 293 s
(50-state).

| instance | arm | nodes | incumbent / optimum | bound / optimum |
| --- | --- | --- | --- | --- |
| 50-state | subset-row | 3,371 | 48.9 | 0.758 |
| 50-state | tuned | 210 | 48.9 | 0.445 |
| lognormal | subset-row | 4,740 | optimum + 0.0621 | optimum - 0.0004 |
| lognormal | tuned | 166 | optimum + 0.0621 | optimum - 0.0009 |

Time to solve is nodes times time per node, and both factors are wrong.

Cause 1, the incumbent. The search starts from pairs plus repair (10 s), 48.9 times
the optimum on the 50-state panel. Best-first search finds a leaf only when a node
LP is integral, and in the four incident runs the incumbent never moved, so no node
with a bound below 48.9 times the optimum is pruned. GRASP is no better there
(55.7 times). The certificate found the optimum with a MIP over the columns that
survive reduced-cost elimination at the root.

Cause 2, no reduced-cost fixing. At the optimum's cost only 422 (50-state) and 486
(lognormal) of the 251,125 groups can be in a better design. The search still
prices all 251,125 at every LP (51% of a subset-row node) and keeps every column it
has priced in the master.

| start | universe | 50-state | lognormal |
| --- | --- | --- | --- |
| pairs + repair | every group | time limit, bound 0.758 | time limit |
| optimum | every group | time limit, 8,218 nodes, bound 0.973 | time limit, 4,849 nodes |
| pairs + repair | root survivors | time limit, 6,895 nodes, bound 0.868 | time limit, 18,682 nodes |
| optimum | root survivors | optimal, 9,059 nodes, 488 s | optimal, 22,405 nodes, 752 s |

Each cause is necessary: removing either one alone leaves both instances unsolved
at 30 minutes, and removing both solves both, at the certificate's optimum. The
fixed universe cuts the time per node 4.1 times (0.219 to 0.054 s, 50-state) and 11
times (0.371 to 0.034 s, lognormal); at the unrestricted rate the 9,059 nodes the
50-state search needs from the optimum take about 1,980 s, past the limit, where
the unrestricted run stopped with its bound at 0.973.

Cause 3, group branching on lognormal. `_viable` keeps a group when its loss is
below the incumbent. When one group carries nearly all of the cost (7,616 here),
almost every group passes: 179,257 of them, a median of 14,990 per market and over
64 on 49 of 50 markets, so group branching (at most 64 children) applies to one market and
the search branches on pairs (9,960 of 10,027 branches even over the survivors).
The reduced-cost test leaves 486 groups, at most 64 per market, on all 50. Its
effect on the node count is not measured yet. On the 50-state panel the two tests
agree (454 and 422 groups) and group branching already runs.

Cause 4, the tuned setting at 50 markets. A tuned node took 12.4 s against 1.15 s
(first 30 nodes, 50-state, alone):

| per node | subset-row | tuned |
| --- | --- | --- |
| separation | 0.001 s | 7.15 s |
| master LP | 0.30 s | 3.27 s, 2.47 s of it `Cut.coef` in Python (47 million calls) |
| pricing | 0.58 s | 1.67 s |
| branching | 0.15 s | 0.15 s |

Separation enumerates every row set of 4 and 5 among the fractional rows: 15,504
five-row sets at 20 markets, where the setting was tuned, and 2,118,760 at 50.

With causes 1 and 2 removed the tree still needs 9,059 and 22,405 LP nodes, at 34
to 54 ms each, where the certificate's exact search covers the same survivors in
7.5 million nodes in 7 s. The root LP is 0.135 of the 50-state optimum, so the LP
bound rises slowly under branching, and a node that costs a microsecond and
carries a weak bound wins over a node that costs 50 ms and carries the LP bound.

### After the fixes

Fixes 1 and 2 are in `bcp.py`: reduced-cost fixing at the root (`fix_columns`,
on by default) and a set-partitioning MIP over the fixed universe after the root
(`root_mip_seconds`, default 300; gap 0, since HiGHS's default relative gap of
1e-4 stops at a warm start that close). Same runs as the incident (four
processes on four cores, 30 minutes, pairs plus repair for 10 s first):

| instance | arm | before | after |
| --- | --- | --- | --- |
| 50-state | subset-row | time limit, incumbent 48.9 x optimum | optimal, 741 s, 8,968 nodes |
| lognormal | subset-row | time limit, incumbent optimum + 0.062 | optimal, 709 s, 23,020 nodes |
| 50-state | tuned | time limit | time limit (cause 4), bound 0.63 of the optimum |
| lognormal | tuned | time limit | time limit (cause 4) |

Both optima match the certificate. In every run the root MIP reached the
optimum, and the universe fell from 3,284 and 3,188 groups to 421 and 487.
Plunging dives were measured as the alternative to the MIP: 9.4 and 21.8 times
the 50-state optimum after 900 s, no improvement on lognormal.

The certificate's exact-cover search (`verify_nb`) over the root survivors, from
the same pairs-plus-repair start and with no MIP at all, is faster than either:

| instance | exact search | branch, cut and price after the fixes | certificate with the HiGHS MIP |
| --- | --- | --- | --- |
| 50-state | 40.9 s, 39.0 million nodes | 741 s | 293 s |
| lognormal | 18.0 s, 7.5 million nodes | 709 s | 24 s |

A search node costs about a microsecond and carries a weak bound; an LP node
costs 30 to 50 ms and carries the LP bound, and at 50 markets the cheap node
wins. The exact search holds a group as a 64-bit mask, so it stops at 62
markets; past that the LP tree is the route.

Three defects found on the way, each pre-existing:

- The cost rescale in `rank1.root_bound`, `sr.run`, `bcp` and `bnp` had no
  ceiling: an intermediate LP of 1.6e-30 (0 up to noise) scaled the costs by
  4^50, and HiGHS returned "Unknown". The rescale is now once and capped at
  costs of 1e10 (`rank1._rescale_power`).
- The artificials cost a fixed 1e7. After a rescale a column cost 9.3e9, a
  feasible root master covered a market artificially, the root was pruned as
  infeasible, and the search returned no design (sizes 6.1, 0.2, 7.9, 4.7, 2.4,
  7.7, 6.1, 1.0). The artificials now cost 1e3 times the dearest column, and
  when one is still in use a phase-1 LP decides between infeasible and "price
  too low" (`bnp.solve_feasible`).
- A test of the default MIP gap on 9 markets could not tell it from gap 0; the
  test now uses 20 markets, where it can.

Mutants (`tools/mutation/targets.toml`, targets `supergeo-bcp`, `supergeo-bnp`,
`supergeo-rank1`): 13 in all, 12 killed. `rescale-every-round` survives and is
recorded as equivalent: under the cap a second rescale cannot lift the costs past
1e10, so no test can see it.

## The staged certificate

`certify_exact.certify_staged` keeps the certificate's exact root bound and exact
elimination and drops the MIP. Each stage eliminates at the incumbent's exact cost
and runs the exact-cover search over the survivors, capped at 0.3, 1 and 3
million nodes; its best cover is the next incumbent, so the next stage has fewer
survivors. A final stage has no cap, and a stage that completes proves its
result. Alone on the machine, from a 1 s pairs-plus-repair start:

| instance | total | survivors by stage | search nodes | branch, cut and price | certificate with the MIP |
| --- | --- | --- | --- | --- | --- |
| 50-state | 8.0 s | 4,202, 941, 549 | 2.9 million | 260 s | 293 s |
| lognormal | 20.3 s | 4,308, 877, 509 | 1.5 million | 139.5 s | 24 s |

The search takes 3.4 s and 1.5 s of those totals. On lognormal most of the rest is
the exact elimination: one market of 1,182 against a median of 24.5 widens the
safe window to 188,825 groups at every stage.

Branch, cut and price needs about 8,000 LP nodes on these instances, set by the
root bound (0.135 of the 50-state optimum); a node costs about 30 ms after the
fixes (29.8 ms on the 50-state panel, 64% of it in the master LP). The exact
search's nodes cost about a microsecond with a weaker bound, and at 50 markets
that wins.

### Past 62 markets

`verify_nb` holds the uncovered set and each group as words of 63 bits above 62
markets (`_search_w`, the same tree as the one-word search). The staged
certificate on lognormal instances (seed 2026, 1 s heuristic), alone:

| markets | 3 capped stages | 6 capped stages | survivors by stage (6 stages) |
| --- | --- | --- | --- |
| 64 | 102 s | 119.6 s | 69,698, 2,107, 959, 917, 789 |
| 72 | 413 s | 521.9 s | 947,976, 25,256, 1,859, 1,346, 1,205, 1,194 |
| 80 | 566 s | 687.9 s | 138,889, 6,172, 1,883, 1,434, 1,408, 1,263, 1,104 |

After about three stages the incumbent is near the optimum: further stages shrink
the survivors little and each restarts the search, so they add time. What remains
is the proof, whose node count the weak bound sets. About half of the 72-market
time is outside the search: the exact costs (Fractions) of the first stage's
947,976 survivors and the arrays built from them. So staging should stop when the
survivors stop shrinking by more than about half, and the first stage's exact
bookkeeping is the next cost to cut.

### Float stages, automatic staging and heuristic time

At 72 markets the first stage's steps took: exact bound 24.0 s, window and exact
screening 22.8 s, exact costs in Fractions 102.6 s, search setup and 300,000 nodes
14.1 s. Capped stages now search on floating-point scores and only supply
incumbents; the final stage runs on exact costs and is the proof. Caps grow 3
times per stage, staging stops once the next survivors exceed `keep` times the
last stage's, and the heuristic gets max(1, N/24) s (at 72 markets 3 s leaves
62,899 first-stage survivors, 1 s 947,976). Alone, from the defaults:

| instance | before | keep 0.5 | keep 0.8 |
| --- | --- | --- | --- |
| 50-state | 8.0 s | 8.7 s | |
| lognormal 50 | 20.3 s | 21.8 s | |
| 64 | 102 s | 75.3 s | 89.4 s |
| 72 | 413 s | 266.6 s | 268.0 s |
| 80 | 566 s | 685.1 s | 590.6 s |

The heuristic runs for a time, so its design and the first stage's survivors vary
between runs (62,899 and 42,927 at 72 markets); differences of 15% are within
that. From 64 markets on, the final exact stage is most of the time (20 s, 160 s,
410 to 560 s), set by the 1,000 to 1,600 survivors it starts from and the weak
bound. `keep` stays 0.5.

### The exact stage on threads

`verify(..., workers=k)` cuts the exact-cover tree at the top into at least 64 k
subtrees, expanding the oldest node first and recording any complete cover met on
the way, then searches them in increasing order of node bound on k threads. The
subtree search is the serial one from a given node, compiled without the GIL, and
prunes on one shared double holding the incumbent's upper value. Two threads can
race on writing it and leave the larger of two values. Every value written is the
upper value of a recorded cover, so the race costs pruning and never a cover.
`certify_staged` runs its exact stage on min(4, CPU count) threads.

The final stage's search alone, on the inputs captured from one run of the
certificate at each size (lognormal instances, seed 2026; the 50-state panel),
4 cores, nothing else running:

| markets | survivors | this thread | 1 thread | 2 threads | 4 threads | nodes (serial, 4 threads) |
| --- | --- | --- | --- | --- | --- | --- |
| 50-state | 549 | 1.51 s | 1.75 s | 0.68 s | 0.38 s | 1.6, 1.2 million |
| 64 | 928 | 21.0 s | 16.0 s | 7.6 s | 3.75 s | 11.0, 10.9 million |
| 72 | 1,219 | 140.3 s | 114.9 s | 58.5 s | 32.7 s | 70.2, 73.4 million |
| 80 | 1,588 | 489.7 s | 422.2 s | 208.6 s | 79.7 s | 224, 159 million |

Every run proved the same optimum. One thread beats the serial walk at 64 markets
and above because the subtrees are searched in bound order. At 80 markets four
threads take 5.3 times less than one: a thread finds the better incumbent sooner
and the search visits 26% fewer nodes.

### Where the time goes at 72 markets

With the exact stage on four threads the 72-market certificate takes 113 to 129 s
(the heuristic varies between runs). A profile of one run (128.1 s):

| step | time |
| --- | --- |
| the safe window, five builds | 68.6 s |
| exact screening of the window (`members2`) | 9.9 s |
| exact stage's search | 33.2 s |
| capped stages' searches | 9.8 s |
| heuristic | 3.0 s |
| exact costs in Fractions | 0.6 s |

Exact rational arithmetic is no longer a cost: the capped stages search on
floating-point scores, so exact costs are computed only for the final stage's
survivors and the covers found. On 200,000 groups at 72 markets, exact costs as
Python integers over one common power of two (2^54) took 1.29 s, gmpy2's `mpq`
1.94 s and `Fraction` 10.73 s, with identical values; at 0.6 s a run, either
saves under a second.

The window is the cost. Its radius is set by the duals, not by the threshold: at
thresholds from 0 to 1.29 it holds 886,723 to 886,726 groups and takes 13.7 to
14.9 s to build, for 19 to 42,927 survivors. Each stage's threshold is at most the
last one's (the incumbent only improves), so each stage's survivors are a subset
of the last stage's and can be screened from them instead of from a new window.

### One window

The first stage now screens the window and each later stage screens the last
stage's rows (`_screen_rows`). On the 72-market run above the later stages'
screens took 0.1 s and 0.0 s (42,927 to 2,444 rows, 2,444 to 1,443) in place of
two window builds of 13.6 to 14.9 s each and their screens; the bound's window
and the first stage's stay (the bound's is built before m is known, and a window
at a lower threshold need not hold the first stage's survivors). The certificate
end to end from the defaults (heuristic max(1, N / 24) s, exact stage on four
threads), alone:

| instance | before (keep 0.5, one thread) | now | stages: survivors of rows screened |
| --- | --- | --- | --- |
| 50-state | 8.7 s | 5.2 s | 4,202 of 4,202; 941 of 4,202; 549 of 941 |
| 64 | 75.3 s | 28.1 s | 18,146 of 539,298; 1,586 of 18,146; 928 of 1,586 |
| 72 | 266.6 s | 79.5 s | 42,927 of 886,726; 2,444 of 42,927; 1,443 of 2,444 |
| 72, second run | | 78.6 s | 62,899 of 886,730; 3,079 of 62,899; 1,443 of 3,079; 1,219 of 1,443 |
| 80 | 685.1 s | 128.5 s | 56,426 of 1,200,904; 6,109 of 56,426; 2,202 of 6,109; 1,588 of 2,202 |

The same optima as before at every size. At 80 markets the exact stage is now
76.4 s of the 128.5 s, and the two window builds most of the rest.

### A stated gap, a balance standard, and 120 markets

`certify_staged(..., gap=g)` proves that no design costs less than (1 - g) times
the design it returns: it stops once the exact bound is within g, eliminates at
(1 - g) times the incumbent, and the exact stage searches below that. The result
reports `gap_proved` and `lb_proved`. `max_group_cost=t` allows only groups whose
imbalance is at most t, proves infeasibility when no partition meets it, and
reports the design's largest group cost. Both are exact; the docstrings give the
reasons and the citations (Mertens 1998 and 2001 on the random-cost landscape of
partitioning; Chen, Longfils and Remy on balance checks). The threaded search's
node limit now bounds the total over the threads (four threads on a 4e8 limit had
stopped at 1.6e9 nodes).

The exact proof's tree, estimated by random probes (Knuth 1975) at the best known
incumbent, and the gap the exact bound proves before the exact stage:

| markets | gap the bound proves | exact tree (nodes) | gap 1e-6 |
| --- | --- | --- | --- |
| 64 | 7.4e-8 | 4.9 million | no search |
| 80 | 8.2e-8 | 75 million | no search |
| 96 | 3.1e-7 | 8e9 | no search |
| 120 | 1.1e-6 | about 7e21 (at the start incumbent) | |

On lognormal panels the bound is within 1e-7 of the optimum and the exact proof
spends minutes (80 markets) to never (120) closing that sliver. At 120 markets
the certificate with g = 1e-6 took 147.4 s and proved a gap of 8.6e-7 from three
capped stages, with no exact search.

Similar-sized markets are the opposite case (120 draws of N(100, 10), seed 2026).
The bound is 1.8e-5 of the design, so no useful relative gap is provable (g =
1e-2 did not finish in 25 minutes). The design is nonetheless close to perfect in
absolute terms: its groups' halves differ by 0.12 median spacings between market
sizes (rms over 32 groups; 0.27 at the worst group), against 4.8 on the
lognormal panel. The optimum sits near zero, where near-perfect partitions are
plentiful (the easy phase of Mertens 2001), and a relative gap divides by it. For
such panels the certificate that means something is absolute: the design is
within its own cost, here 0.47 squared spacings, of perfect balance, since the
bound is at least 0.

`certify_staged(..., abs_gap=d)` proves the design within max(g UB, d) of the
optimum, d in the objective's units. Independent noise of standard deviation
sigma in each market's total adds N sigma^2 to any design's expected cost, which
sets the scale for d. On the similar-sized 120-market panel, from the defaults:

| d (squared median spacings) | time | design's cost | stages |
| --- | --- | --- | --- |
| 1.0 | 10.9 s | 0.471 | none (the heuristic's design is within d of 0) |
| 0.1 | 25.6 s | 0.0125 | one capped stage, 140,228 survivors |
| 0.01 | 35.2 s | 0.00298 | two capped stages, 156,339 and 14,593 survivors |

A tighter d sends the capped stages after a better design: at d = 0.01 the
design costs 160 times less than the heuristic's, its groups' halves differing
by 0.0097 median spacings (rms over 32 groups), and the bound (at least 0)
proves it within d with no exact stage.

### 120 markets: capped stages on threads, one window

Every step of the certificate at 120 markets, timed alone (lognormal panel with
gap 1e-6; similar-sized panel with absolute gap 0.01), before and after two
changes: the capped stages run on the threads of the exact stage
(`verify_rows(..., workers=)`), and one safe window serves the bound and the
first stage, built at a threshold guessed from the floating-point minimum
reduced cost (the stage builds its own when the exact one is above the guess).

| step | lognormal before | lognormal after | similar-sized before | after |
| --- | --- | --- | --- | --- |
| capped searches | 49.5 s | 10.3 s | 19.9 s | 2.2 s |
| safe window | 44.9 s (2 builds) | 27.7 s (1) | 0.3 s | 0.6 s (2) |
| exact screen | 14.8 s | 13.8 s | 0.4 s | 0.3 s |
| heuristic | 5.0 s | 5.0 s | 5.1 s | 5.0 s |
| root column generation | 2.5 s | 2.5 s | 2.6 s | 2.5 s |
| total | 117.6 s | 60.2 s | 28.5 s | 10.8 s |

On the captured first capped stage (563,453 rows, 300,000 nodes) one thread
took 21.0 s and four 6.1 s. Branching on the lowest uncovered market instead of
the market with the fewest fitting groups ran 17 to 35 times faster per node and
found no cover within the cap: it loses the early test for a market with no
fitting group, so the branching stays. On the similar-sized panel the guess fell
short and a second window was built, at 0.6 s in all.

What remains: on the lognormal panel the window (one thread, two passes over the
halves: count, then fill) and its exact screen (two passes over the same rows,
the bound's test and the stage's) are 69% of the run; on the similar-sized
panel the fixed heuristic budget (N / 24 s) is 46%.

### The window and the screen

The exact screen (`exactnb.members2`) now decides each row by a floating-point
evaluation of rc - theta with a proven error bound, 16 u (A^2 + P + |tau| +
|theta|) (Higham's summation bounds; the filter in front of an exact predicate of
Shewchuk 1997), and sends only the rows within the bound to the exact test. On
the 120-market window (3,768,084 rows) it decided every row at the first stage's
threshold and all but 120 at theta = 0 (the LP's own columns, rc near 0), in
0.04 s against 6.0 to 7.8 s, every decision matching the exact test. The window
is counted and filled in parallel (`mitm_exact._window_safe_par`): 3.8 s
against 14.5 s for the serial count and fill of its 24,088,508 rows (3,768,084
distinct; a group is emitted once per split that passes).

| 120 markets, alone | before | after |
| --- | --- | --- |
| lognormal, gap 1e-6: total | 60.2 s | 24.0 s |
| safe window | 27.7 s | 6.4 s |
| exact screen | 13.8 s | 0.1 s |
| capped searches | 10.3 s | 9.4 s |
| heuristic | 5.0 s | 5.0 s |
| root column generation | 2.5 s | 2.3 s |
| similar-sized, absolute gap 0.01: total | 10.8 s | 9.6 s |

From 117.6 s before the threaded capped stages to 24.0 s on the lognormal panel. What remains there
is the capped searches (39%), the window (27%, of which the de-duplication of the
24 million emitted rows is 2.2 s) and the fixed heuristic budget (21%); on the
similar-sized panel the heuristic is 53%.

### 180 markets of a simulated weekly panel

A simulated panel of 180 markets over 354 weeks, with the time-series structure of
an index-valued weekly panel: level near 100 (unit levels' sd 16), unit trends
(sd 19 points over the panel), seasonality at 35% of each series' variance whose
amplitude and phase differ by region (two regions, 30% and 70% of the markets:
amplitude 5.6 against 3.7, peak at 260 and 208 degrees), five persistent common
factors (variance shares 0.23, 0.16, 0.13, 0.06; lag-1 autocorrelation 0.89), and
AR(1) idiosyncratic noise (sd 3.8, coefficient 0.59) with Student-t innovations
(kurtosis of weekly changes 6.0, 2.2 moves beyond 4 sd per 1,000 unit-weeks).
Units are drawn jointly by a variance-corrected smoothed bootstrap and the factors
are AR(13) paths. The design input is each market's total over four weeks
(mean 405.7, sd 58.9).

The noise of a market's four-week total has sd 11.65 index points, 16.8 median
spacings between market totals, so noise adds N sigma^2 = 51,030 squared spacings
to any design's expected cost. The 7.5 s heuristic's design costs 0.82, 1.6e-5
of that.

| absolute gap d | time | design's cost | stages |
| --- | --- | --- | --- |
| 0.01 N sigma^2 (510) | 17.7 s | 0.82 | none |
| 0.001 N sigma^2 (51) | 17.7 s | 0.82 | none |
| 0.01 | 27.0 s | 0.0067 | one capped stage, 556,395 survivors |
| 0.001 | stopped after 10 minutes | | |

Any gap set from the noise is proved at once: the 17.7 s are root column
generation (9.7 s) and the heuristic's fixed budget (7.5 s). A design better than
the heuristic's changes the variance of the treated-minus-control comparison by
about one part in 60,000, so gaps below its cost do not bear on the experiment;
the run at d = 0.001 was stopped for that reason, not for the time.

### 235 markets: an odd count

The same simulator at 235 markets (seed 2026; two regions of 163 and 72; four-week
totals of mean 412.8 and sd 57.9; noise N sigma^2 = 65,247 in squared spacings).
An odd count with groups of 2 to 4 forces an odd number of triples, and a triple
splits one market against two, so it balances only where one total is near the
sum of two others. On markets of similar size few triples do: the cheapest here
is a market of 816.7 against two of 397.7 and 420.4, at a cost of 1.78, and the
root bound is 1.78.

The first run failed at every gap. The sorted start put its triple on the three
largest markets (814.3, 816.7, 819.6), at a cost of 658,491 of the start's
660,085; the heuristic's moves free groups near a chosen group's rank, never the
smallest markets that triple needs, and left 160,540 in one triple. The window's
threshold grows with the incumbent's distance to the bound, and the first window
needed 1,098,913,193 rows (32.8 GiB) on a machine with 15 GiB. Its size check ran
after the allocation, so the failure was a bare MemoryError. On the 180-market
panel (even, no triple) the same window held 8,913 rows.

Two changes:

- The odd-count start is the best design of one triple and pairs. For a fixed
  triple the rest pair best as sorted neighbours (the exchange argument), so the
  best such design is the least over every triple of its cost plus that pairing's;
  each triple is costed in O(1) from parity-split prefix sums of the neighbour
  gaps, O(n^3) in all. Here it costs 1,359 (against 660,085), and the heuristic
  takes it to 3.65.
- The window counts its rows before it allocates and raises `WindowTooLarge`,
  naming the rows, the memory, the incumbent and the bound.

| absolute gap d | time | design's cost | proved |
| --- | --- | --- | --- |
| 0.01 N sigma^2 (652) | 77.1 s | 263.1 | at once, from the bound |
| 0.001 N sigma^2 (65) | 78.3 s | 64.8 | at once, from the bound |
| 0.01 | stopped at the 25-minute limit | | no |

Root column generation is 71 to 73 s of each run, against 9.7 s at 180 markets
(phase 0c's third step profiles it). The bound is the cheapest triple's cost and
nothing more, so a gap below the heuristic's design needs a search.

### The root's master LP, kept

The root solved its master LP from scratch at every column generation iteration
(scipy's `linprog`, a new HiGHS model each time): 13.5 s of a 42.7 s root at 235
markets, 5.5 s of 13.2 s at 180. `_Master` keeps one HiGHS model for the root,
appends each iteration's columns, replaces the costs when the root rescales, and
re-solves from the last basis.

The choice of simplex decides whether keeping the model pays. Appended columns
leave the basis primal feasible but not dual feasible, and HiGHS's default is the
dual simplex, which first repairs dual feasibility. One solve at 235 markets, after
2,000 new columns at 22,699:

| solve | time | simplex iterations |
| --- | --- | --- |
| from scratch (`linprog`) | 0.72 s | 2,003 |
| kept model, dual simplex | 2.11 s | 5,659 |
| kept model, primal simplex | 0.47 s | 1,751 |
| kept model, primal, 6 new columns | 0.023 s | 69 |

Presolve on or off changed the from-scratch solve by less than its run-to-run
spread. With the primal simplex:

| markets | master, from scratch | master, kept | root, from scratch | root, kept |
| --- | --- | --- | --- | --- |
| 180 | 5.5 s | 1.6 s | 13.2 s | 9.9 s |
| 235 | 13.5 s | 3.2 s | 42.7 s | 33.9 s |

The LP value and the bound in the original units are the same (1.78035386 at
235); the duals can differ, since the master is degenerate, so the root's path and
its rescale can differ (scale 64 against 256 at 235, the same bound).

### Pricing from the window

Each root iteration priced by scanning every group of 2 to 4 markets (89.4 million
at 235) for a reduced cost below zero. The safe window lists the same groups
without the scan: every group of a size whose reduced cost can be at or below a
threshold, found by meet-in-the-middle over sorted half-sums. Its size depends on
the duals. Early in column generation they are large and the window holds most of
the groups; later it holds a few thousand. `_root_price` counts the window's rows
first, without allocating them, and prices from the window when they number at
most the groups over `WINDOW_RATIO` (50), from the scan otherwise. Both routes
return the same arrays element for element (rows, scores, reduced costs, order),
so the choice sets the time, never the columns or the bound.

The ratio comes from timing both routes at each iteration of the 235-market root:
at 28 groups per window row the window took 2.46 s against the scan's 2.10 s, at
47 it took 1.24 s against 1.50 s, and from 165 up 0.07 to 0.48 s against 1.3 to
2.1 s.

The count stops once it passes the limit. It first counted the sizes smallest
first and rebuilt the half-sums for each, 4.9 s over a root; groups of four
dominate the window, so it now builds the half-sums once and counts from the
largest size down, which usually passes the limit before a smaller size is
counted (0.9 s).

At 235 markets, steady state (numba compiled), one thread:

| root | time | scan route | window route | count | master |
| --- | --- | --- | --- | --- | --- |
| scan only, master from scratch | 45.8 s | 30.1 s, 17 calls | | | 15.2 s |
| window pricing, master from scratch | 32.0 s | 15.8 s, 8 calls | 1.0 s, 9 calls | 0.9 s | 13.7 s |
| window pricing, master kept | 23.2 s | 15.2 s, 8 calls | 2.3 s, 9 calls | 1.2 s | 3.4 s |

The bound is 1.78035386 on every row. The first eight iterations still scan, and
the scan is now two thirds of the root.

### A seeded first pool

The root's first eight iterations scan because their duals are far from the
optimum's. At 235 markets the optimum is plain: the market duals are within 2e-7
of 0, since every market sits in a group of four that balances almost exactly,
and the parity dual is 1.7803529, the cheapest triple's cost. The root bound is
that triple and nothing else.

`_seed_pool` starts column generation from that neighbourhood. To the sorted
neighbours' blocks it adds the starting design's groups (for an odd count, the
best triple and pairs) and the cheapest groups: every group of cost at most
theta = g 10^e, g the squared median spacing, for the least e from -12 at which
5N groups qualify. They come from the window at zero duals, costed exactly,
and the search for theta stops at WINDOW_CAP rows. Column generation still runs
to convergence, so the bound is unchanged.

The first pricing from the seeded pool lands just under the window's limit: 2.1
million rows against the groups / 50 limit of 2.5 million, whose count and
pricing took 8.5 s where the scan took 1.7 s. The ratio that limit came from was
timed on the pricing alone, without the count. The root now takes the window at
groups / 200 rows or fewer (at 235 markets, 6.85 s at a ratio of 50, 2.65 s at
200, 2.50 to 2.58 s at 400 and 1,000, 5.46 s with the scan alone).

Root, steady state, one thread, main against the seeded pool:

| markets | root, main | pricings | root, seeded | pricings |
| --- | --- | --- | --- | --- |
| 80 (subset of the 235) | 0.50 s | 9 | 0.05 s | 1 |
| 121 (subset of the 235) | 3.19 s | 12 | 0.55 s | 3 |
| 180 | 6.71 s | 14 | 0.36 s | 1 |
| 235 | 24.11 s | 17 | 3.15 s | 3 |

The bound is the same on every row. The certificate at 235 markets with the gap at
0.01 N sigma^2 took 10.7 s against 33.0 s (77.1 s before the kept master and the
window pricing), the same design and bound; the window for the stages is now
most of it (5.6 s).

Two candidates measured out:

- An early stop on the Lagrangian bound of column generation (Uchoa, Pessoa and
  Moreno, Theorem 2.8). Traced at 235 markets from the unseeded pool, the bound
  was below 0 for the first ten iterations, which were 25 of the root's 29 s, and
  came within 1e-4 of the LP value only at iteration 13 of 17. Stopping there
  saved 1.7 s.
- Wentges dual smoothing (Wentges, "Weighted Dantzig-Wolfe decomposition for
  linear mixed-integer programming", ITOR 4, 1997) toward market duals of 0, on
  top of the seeded pool. Pricing at the smoothed duals missed a negative column
  in three of five iterations at 235 markets, and each miss cost a pricing at the
  true duals: 4.92 s at a weight of 0.5 and 6.03 s at 0.9 against 4.02 s without;
  slower at 121 and 180 markets as well.

### Constructing the design

At 235 markets the bound is the cheapest triple's cost and the LP balances the
other 232 markets to within 1e-6. A first-moment count of designs (Mertens, "The
Easiest Hard Problem: Number Partitioning", 2003, Sec. V: the expected number of
designs of cost at most eps, the groups' imbalances taken as independent) puts
the optimum within about 1e-5 of the bound, and on subsamples of 31 to 51
markets solved exactly the count predicted the optimum's distance from the bound
to within a factor of 6. The design was the weak side: the heuristic stopped
near 3.5, 1.7 above the bound, and the absolute gap 0.01 timed out.

`construct.py` builds the design in two stages.

- Annealing over pairings. A four balances when it splits into two pairs with
  equal differences (a + d = b + c is a - b = c - d), so a design of fours and
  pairs is a pairing plus a coupling of the pairs. For a fixed pairing the best
  coupling is closed form: sort the pairs' absolute differences and couple
  neighbours, a DP choosing which pairs stay alone (`couple`; crossing or nested
  couples, and a lone pair inside a couple, never cost less, by exchange). The
  annealer searches pairings, each move scored exactly. For an odd count the
  cheapest triple is set aside first.
- Wide repair. Each step frees 10 to 15 groups of even size, 40 to 60 markets,
  and solves the set-partitioning MIP over every group of them that costs less
  than the freed total (a dearer one cannot be in a cheaper repair), by HiGHS
  with a node limit, so the result depends on the inputs and the seed only. After
  five steps without a cheaper repair the freed set grows by one group (Maher
  and Ronnberg, Mathematical Programming Computation 15, 2023: keep every column
  over the freed rows, enlarge the freed set on failure).

| markets | bound | lns_dp (default budget) | annealing, 2M moves | and 30 repair steps |
| --- | --- | --- | --- | --- |
| 121 (subset of the 235) | 66.041 | 66.572 (5 s) | 66.308 (4 s) | 66.055 (+156 s) |
| 180 | 0.000 | 0.825 (9 s) | 0.233 (6 s) | 0.111 (+102 s) |
| 235 | 1.780 | 3.466 (12 s) | 1.925 (10 s) | 1.875 (+216 s) |

`certify_staged` runs the constructor (`construct="auto"`) from 100 markets up,
when the heuristic's design misses the gap's target, and keeps the cheaper
design; the repair stops at the target. A gap set from the noise is met by the
heuristic and the constructor does not run. At 235 markets, default settings:

| absolute gap | time | design | proved by |
| --- | --- | --- | --- |
| 0.01 N sigma^2 (652) | 13.9 s | 263.06 | the bound, no constructor |
| 0.15 | 39.4 s | 1.92515 | the bound, from the annealed design |
| 0.1 | 192.8 s | 1.78763 | one stage, from the repaired design (1.8929) |
| 0.05 | 204.3 s | 1.78672 | one stage |
| 0.01 | 262.0 s | 1.78388 | two stages |

The bound is 1.78035 on every row. The design at 0.01 is 0.0035 above it.
With the constructor's design as the incumbent the stage's window is small
enough for the exact-cover search to find a design near the bound.

Wrong turns:

- Covers of the near-zero groups. With the duals at the optimum every group of
  cost at most theta has reduced cost at most theta, and every market lies in
  at least 6 groups of cost at most 1e-6; a design built only from them would
  be within 59 theta of the bound. The study's exact-cover search (3 million
  nodes at each theta from 1e-6 to 0.1), Knuth's Algorithm X with the
  fewest-candidates rule (2 million nodes) and HiGHS (600 s at 1e-6, 1e-4 and
  1e-3) found no cover. All costs are near 0, so the LP gives no direction.
- Polishing the annealed design with lns_dp (18 markets at a time) took it from
  1.9266 to 1.9247 in 1,000 steps. Near-optimal designs differ in many groups at
  once (Mertens, Sec. V: the low-cost configurations are nearly independent), so
  a repair needs many groups.
- Freeing groups near one another in pair-difference order did worse than
  random choice (0.082 against 0.045 above the triple after 10 minutes at a
  node limit of 300), and a node limit of 2,000 did worse than 300 for random
  choice (0.053).
- The first repair drew the dearest group by cost, which was the triple at
  almost every step: every group of the freed markets then cost less than the
  freed total, the MIP had about 100,000 columns, and a step took 100 s on 121
  markets with no improvement. Odd groups are now never freed.
- Dual smoothing and the Lagrangian early stop, from the same papers, are in
  "A seeded first pool".

### A reproducible design

Three runs of the certificate on that panel gave three designs, all within the
gap: the heuristic was seeded but stopped on the clock, so the steps it
completed depended on the machine's speed and load, and with the gap proved from
the heuristic's design that design is the result. Three designs certified as
equivalent tracked the population differently after the balanced weeks (mean
gap of the treated from the population, weeks 240 to 353: -0.56, +0.60 and -0.79
index points per market), so which one a run returned mattered.

The heuristic now runs a fixed number of steps, max(10, N // 2) by default, from
a seed (`heuristic_steps`, `seed`; the result records the steps that ran). Three
default runs on the 180-market panel, the third with three busy threads
competing for the machine, returned the same design (cost 0.825493, 90 steps).
In one session, alone, both arms run twice with every step timed, the time
budget took 21.7 and 22.2 s (82 and 84 steps) and the step budget 22.8 and
23.4 s: the 90 steps cost 1.1 to 1.5 s more, as documented (about N / 20 s
against N / 24 s). An earlier comparison, 24.1 s against the 17.7 s of the
table above, was across sessions: the root column generation, with identical
code and work (13 pricing scans, 16 LP solves), took 9.7 s in the earlier session
and 13.6 to 18.0 s in the later one (the old commit's root just as slow), and
the 120-market root moved from 2.3 to 2.6 s to 3.5 to 3.9 s, a slower host by
about 1.5 times. Timings in this README compare arms within one session.

### The heuristic stops when it stops paying

The fixed budget ran its N // 2 steps whatever they brought. On google/trimmed_match's
174 example geos in pairs (totals over 2020-01-01 to 2020-12-01), whose sorted
start is already optimal, the 87 steps were 5.4 of the certificate's 5.9 s.
Two rules now end the heuristic early, both counted in steps so the design stays
a function of the inputs and the seed (`lns.lns_dp`'s `patience` and `target`):

- a stall: `heuristic_patience` steps in a row without a cheaper design (30 by
  default);
- the bound: a design within the requested gap of the root LP bound b, at a cost
  at most max(b / (1 - g), b + d).

The result's `heuristic_stop` says which ended it ("budget", "stall", "bound").

The patience comes from per-step trajectories at four times the default budget,
seeds 0 and 1, on nine panels: the 50-state and 50-lognormal panels, two
120-market lognormal panels, two 120-market integer panels, the 174 geos in pairs
and in groups of 2 to 4, and the 180-market simulated panel. Inside the default
budget the longest run of steps without a cheaper design was 19 (the 180-market
panel, seed 0), so a patience of 30 leaves every one of those runs as it was; a
patience of 10 would have stopped that run at step 53 of 90 with a design 3.16
times as costly. Where the search keeps improving it improves to the end of a
budget four times the default (last improvement at step 596 to 706 of 696 to
720 on the 174 and 180-market panels), so the rules shorten easy runs and leave
the hard ones alone. The integer panels reach a design of cost 0, the root
bound, at step 12 to 22 of 60, and the bound rule stops them there.

End to end, one session, alone, the default against the rules (two runs each,
the same design and cost in every pair):

| panel | default | with the rules |
| --- | --- | --- |
| 174 geos in pairs, gap 0 | 5.15, 5.29 s (87 steps) | 2.05, 1.97 s (30 steps, stall) |
| 120 integer markets, gap 0 | 17.9, 16.9 s (60 steps) | 13.3, 15.5 s (22 steps, bound) |

On pairs the remaining 2.0 s are the root (about 0.2 s), 30 steps that cannot
improve, and the proof; the odd-set cuts of the roadmap's phase 0c step 2 would
make the bound equal the optimum at the root, and the bound rule would then stop
the heuristic before its first step.

### Reproducible threads

A run that needs search stages on several threads depended on thread timing as
well: each thread took the next subtree when free and pruned on the best design
any thread had found, so the incumbent a capped stage handed on, and the design
it led to, could differ from run to run. The stages now search their subtrees
in rounds by default (`deterministic=True`; `verify_nb._rounds`): within a
round each subtree prunes on the incumbent known when the round began and gets
its share of the node limit left, and the results merge in subtree order. The
search is then a function of its inputs, idle or under load.

A subtree cannot use a design found during its own round, and a round waits for
its slowest subtree, so rounds want many small subtrees. On the captured
80-market exact stage, four threads, in one session:

| schedule | subtrees a thread | subtrees a round, a thread | time | nodes |
| --- | --- | --- | --- | --- |
| dynamic | 64 | | 86.4 s | 157 million |
| dynamic | 1,024 | | 81.5 s | 138 million |
| rounds | 1,024 | 1 | 155.9 s | 147 million |
| rounds | 1,024 | 2 | 117.7 s | 156 million |
| rounds | 1,024 | 4 | 132.5 s | 184 million |
| rounds | 4,096 | 1 | 157.9 s | 132 million |
| rounds | 4,096 | 2 | 121.0 s | 137 million |
| rounds | 4,096 | 4 | 106.9 s | 153 million |
| rounds | 4,096 | 8 | 115.6 s | 175 million |

The default for rounds is the fastest of these, 4,096 subtrees a thread in
rounds of 4 a thread, 1.24 times the dynamic schedule. (In an earlier session,
rounds of 1 and of 4 over 64 subtrees a thread took 236 to 249 s and 376 s.)

A capped stage has a small node limit, and a round gives each subtree its share
of what is left; the search checks its count every 1,024 nodes, so a smaller
share is not honoured. Rounds therefore cut at most one subtree per 1,024 nodes
of the limit (and at least one a thread). Without that bound a capped stage of
2,000 nodes cut into 16,384 subtrees spent its budget on the frontier, found no
cover, and left the exact stage 1.28 million nodes from the start incumbent
against 1,216 with the bound (16 markets, four threads). The 120-market capped
stage (300,000 nodes, 292 subtrees) took 7.0 to 7.6 s in rounds against 4.0 s
dynamic, with the same cover as at every split tried. `deterministic=False`
gives the dynamic schedule; the timings in the sections above were taken on it.

A deterministic replacement was measured and rejected: the best partition into
runs of consecutive markets by size (a one-pass dynamic program) costs 70 to
1,000 times the heuristic's design on four of five panels (50-state 263.7
against 0.22; similar-sized 120: 691 against 0.47), because good supergeos join
large and small markets against medium ones.

### Groups within regions

`certify_staged(..., region=labels)` allows only groups whose markets share a
label, so a supergeo stays under common local conditions (seasons, weather).
The problem separates: one certificate per region on its own markets, the
design's cost and proven lower bound the sums over regions (the exact optimum
under the constraint), a relative gap holding for the sum when it holds in every
region, and the absolute gap shared in proportion to the regions' sizes. A
region with fewer than `lo` markets has no design, and the result proves it.

On the 180-market simulated panel, whose two regions (126 and 54 markets) differ
in seasonal amplitude and phase, with the absolute gap 0.001 N sigma^2 and four
threads, in one session:

| design | time | cost | supergeos | across regions | held-out sum of D_k^2, median (95th percentile) |
| --- | --- | --- | --- | --- | --- |
| national | 23.4 s | 0.83 | 47 | 29 | 277,600 (719,500) |
| by region | 13.3 s | 7.63 | 46 | 0 | 210,500 (494,200) |

D_k is the difference between supergeo k's halves (split as on the design
window) in a held-out four-week total, over the 27 windows from week 244, in
squared index points; the sum is the numerator of the iROAS estimate's variance
(PANGEO_ROADMAP.md, phase 5). The by-region design costs 9.2 times as much on
the design window, both far below the noise scale N sigma^2 = 51,030, and its
held-out variance is 24% lower (median of the per-window ratios 0.73), a minimum
detectable effect 13% lower: 29 of the national design's 47 supergeos join
markets whose seasons differ, and their halves drift apart after the design
window. The panel was simulated with region-specific seasons, so this measures
the case the constraint is for, on one panel.

## 210 markets

On the 210-market instance (`n210_duals.json`), from the best design found (the
steered repair, 221,075 in its units), the root bound is 7.3e-4 of the design and
85,547 groups survive the elimination with the market prices alone: 60,500 at
half the design's cost, 27,336 at a tenth, 8,291 at a hundredth. Subset-row cuts
raise the root bound from 160.92 to 161.99 before separation finds no more
violated cuts, so their duals cannot shrink the survivors by orders of
magnitude. The surviving groups have no band in size order (on the 50-state
panel their markets span a median of 26 of 49 rank positions): a group cancels a
large market with small ones. A proof at 210 is out of reach on these routes;
what moves there is the incumbent and the gap to the bound.

## Optimized Supergeo Design

Shaw (arXiv 2506.20499) generates candidate supergeos by PCA and hierarchical
clustering of covariates and chooses among them with a 30 s MILP that assigns
whole supergeos to treatment or control to minimise standardised mean
differences. It answers a different problem: no supergeo is split, and the
objective is arm-level balance across several covariates. Its guarantee is
qualitative (constants left unspecified). Two parts carry over: balancing effect
modifiers as well as the baseline, which here is a vector score per group
(min over splits of sum_k lambda_k (2 Z_A^k - Z_G^k)^2) and leaves the pricing,
fixing, exact search and certificate unchanged; and judging designs by the RMSE
of the effect estimate over simulated heterogeneous effects, since the pretest
optimum overfits. Similarity clustering does not carry over: the base problem's
good groups mix sizes.

## Pairs by Edmonds' blossom algorithm

A design of pairs costs the sum of its pairs' costs, so the best pairing of n
markets is a minimum-weight perfect matching on the complete graph of markets
(Edmonds 1965). `mlsynth/utils/pangeo_helpers/matching.py` (written here,
now PANGEO's pairs path) is the primal-dual blossom algorithm in its
O(n^3) form, in Numba, written from Lawler (1976, chapter 6) and Galil (1986,
section 3). It is a clean-room implementation: Blossom VI (Arkhipov and
Kolmogorov 2026) and networkx served only as reference solvers to compare
answers against, and no code was taken from either.

With an odd count, a dummy market joined to every market at cost 0 makes the
count even, and the market matched to it is the one left out. The rest is the
least-cost set of (n - 1) / 2 pairs, by the cardinality optimality of Edmonds'
intermediate matchings (Kaibel and Walter 2017).

`min_weight_matching(W)` returns the pairs, the market left out, the cost, and
the duals the algorithm ends with: one per market and one per odd set (a
blossom). The duals prove the pairing optimal by linear programming duality on
Edmonds' matching polytope. They are feasible, and their objective equals the
cost, so no pairing costs less. The call checks this in exact arithmetic
before it returns, and raises if the check fails. Integer costs whose sums are
exact in floating point get an exact certificate. Other costs get one exact to
rounding, with the tolerance stated on the result.

### The certificate check

The first check evaluated every pair in Python rationals and added each odd
set's dual into every pair inside it. With the scalar cost (z_a - z_b)^2 the
algorithm ends with about n / 2 nested odd sets, so that check ran in time
near n^3, and at 1000 markets it took 20 s against a 1.4 s solve.

The odd sets of Edmonds' algorithm are laminar: any two are nested or
disjoint. One vertex order lays each set out as an interval (Korte and Vygen
2018, section 2.2), so the dual sum over the sets holding a pair is a
two-dimensional cumulative sum. A floating pass, with a rounding bound that
counts the terms of each sum (Higham 2002, section 4.2), clears every pair
whose slack is plainly positive. Only the rest, close to n of them, are settled
in rationals, a floating-point filter in front of an exact test (Shewchuk
1997). The result equals the direct rational check, a property test compares
the two exactly, and a crossing family falls back to the direct check.

### Timings

One quiet session, one thread, best and worst of 3 to 5 runs. "Solve" is the
Numba solver alone; "check" is the exact certificate; Blossom VI is its
solver's own timer, on integer weights (the random costs as drawn; the 174 geos' costs capped at a greedy
matching's cost and rounded to a scale of 2^28, which keeps the optimum).

| instance | Numba solve | check before | check now | Blossom VI | networkx |
| --- | --- | --- | --- | --- | --- |
| Trimmed Match's 174 geos, pairs | 6.3-6.9 ms | 43-47 ms | 2.4-2.7 ms | 0.21-0.33 ms | 1.6 s |
| 174 markets, integer costs | 8.3-9.5 ms | 35-37 ms | 2.8-2.9 ms | 1.5-1.7 ms | 1.8 s |
| 400 markets, integer costs | 81-119 ms | 0.25-0.27 s | 12 ms | 14-19 ms | 24.5 s |
| 400 markets, scalar cost | 91-119 ms | 2.7-3.0 s | 39-44 ms | | |
| 1000 markets, integer costs | 1.20-1.23 s | 2.8-3.1 s | 76-79 ms | 0.15 s | |
| 1000 markets, scalar cost | 1.38-1.57 s | 19-20 s | 0.14-0.17 s | | |

Every cost equals the reference: the sorted pairing for the scalar cost, and
Blossom VI and networkx for integer costs. On the 174 geos the whole call,
certificate included, takes 9 to 11 ms against 0.72 to 0.83 s for PANGEO's
cvxpy MIP and 2.0 to 2.2 s for the staged certificate (after the stop rules).

The Numba solver is 5 to 26 times slower than Blossom VI's. Blossom VI starts
from an approximate fractional matching (Arkhipov and Kolmogorov 2026, appendix,
"Implementation remarks") and keeps the edges at its alternating trees in
priority queues, as Blossom V does (section 4), while this solver is the dense
O(n^3) form, which scans every slack in each dual step. It is 200 to 300 times
faster than networkx, the pure-Python form of the same algorithm.

References: Edmonds, "Paths, trees, and flowers", Canad. J. Math. 17 (1965)
449-467; Lawler, "Combinatorial Optimization: Networks and Matroids", 1976;
Galil, ACM Computing Surveys 18 (1986) 23-38; Arkhipov and Kolmogorov, "Blossom
VI: A practical minimum weight perfect matching algorithm", arXiv:2604.20351v2
(2026), code at github.com/Paul566/blossom-vi; Kaibel and Walter,
arXiv:1703.09505 (2017); Korte and Vygen, "Combinatorial Optimization", 6th ed., 2018; Higham, "Accuracy and
Stability of Numerical Algorithms", 2nd ed., 2002; Shewchuk, Discrete Comput.
Geom. 18 (1997) 305-363.

## Pair exclusion

A pairs design may leave some pairs out of the experiment: Trimmed Match Design
does, and its designs drop pairs in a nested sequence, the worst pair of one
pairing first. `exclusion.py` compares that with the cardinality-optimal
answer, which re-pairs at each count: for k pairs kept, the k disjoint pairs of
least total cost over every k-matching.

- Under `supergeo_total` the cost of a pair is the squared difference of two
  scalar totals, and some optimal k-matching pairs only neighbours in sorted
  order (an exchange argument: a pair spanning a market can be uncrossed at no
  extra cost). A dynamic program over the sorted order gives every k at once
  (`sorted_k_pairs`, 2.8 ms for all 88 values of k on the 174 geos).
- Under any other cost, Edmonds' matcher on the n markets and n - 2k dummy
  markets, each joined to every market at cost 0 and to the other dummies at a
  cost above any saving (`matched_k_pairs`, 11 to 259 ms per k). The two agree
  on scalar totals to 4e-16 relative.
- `design_excluding` builds a design after a stated exclusion: a number of
  pairs to drop, markets excluded by hand, either method. It raises when the
  exclusion leaves no design: the markets left form no pair, or fewer than
  `min_pairs`; the drop excludes every pair, or more pairs than the markets
  form; or the pairs kept number fewer than `min_pairs`.

### In sample

On google/trimmed_match's 174 example geos (totals over 2020-01-01 to
2020-12-01), the cost of nested trimming over the cost of the re-paired
optimum, and the number of the optimum's pairs not in the full pairing:

| pairs dropped | supergeo_total: nested / optimum | new pairs | ss_res: nested / optimum | new pairs |
| --- | --- | --- | --- | --- |
| 1 | 1.583 | 2 | 1.195 | 8 |
| 2 | 3.546 | 4 | 1.296 | 8 |
| 3 | 4.019 | 4 | 1.390 | 2 |
| 5 | 3.278 | 4 | 1.263 | 2 |
| 10 | 1.235 | 4 | 1.103 | 2 |
| 20 | 1.152 | 4 | 1.054 | 2 |
| 43 | 1.110 | 3 | 1.012 | 1 |
| 60 | 1.248 | 3 | 1.000 | 0 |
| 80 | 2.029 | 1 | 1.000 | 0 |

The optimum differs from trimming by two to four pairs under `supergeo_total`.
The cost ratio is largest at 2 to 5 pairs dropped (3.3 to 4.0), falls to 1.1 to
1.25 between 10 and 60, and rises to 2 near the end, where a few small pairs
are left. Under `ss_res` the ratio stays below 1.4 and the two designs coincide
from 50 pairs dropped.

### Held out

In-sample cost falls with every pair dropped, so it cannot choose how many to
drop. For five 28-day windows (starting 2020-08-04, 09-01, 09-29, 10-27 and
12-02), each design is formed on every day from 2020-01-01 to the day before
the window and evaluated on the window: the sum over pairs of the squared
difference of their window totals, sum D_k^2, which is B^2 times the variance
of the ratio estimator under a fixed budget B (Chen et al. 2023, eq. 3).
Medians over the windows, relative to the full pairing's cost (in brackets the
range over the windows):

| pairs dropped | in sample, optimum / nested | held out, optimum | held out, nested | optimum better held out |
| --- | --- | --- | --- | --- |
| 1 | 0.219 / 0.347 | 0.956 [0.31, 1.00] | 0.987 [0.57, 1.00] | 3 of 5 |
| 2 | 0.062 / 0.166 | 0.316 [0.02, 1.00] | 0.850 [0.42, 1.00] | 4 of 5 |
| 3 | 0.035 / 0.077 | 0.316 [0.01, 1.00] | 0.721 [0.39, 1.00] | 3 of 5 |
| 5 | 0.019 / 0.030 | 0.315 [0.01, 1.00] | 0.553 [0.15, 1.00] | 4 of 5 |
| 10 | 0.012 / 0.013 | 0.314 [0.01, 1.00] | 0.315 [0.01, 1.00] | 3 of 5 |
| 20 | 0.005 / 0.006 | 0.358 [0.01, 1.00] | 0.313 [0.01, 1.00] | 3 of 5 |
| 43 | 0.001 / 0.001 | 0.125 [0.01, 0.36] | 0.126 [0.01, 0.31] | 3 of 5 |
| 80 | 0.000 / 0.000 | 0.002 [0.00, 0.18] | 0.000 [0.00, 0.15] | 0 of 5 |

Three findings.

1. The in-sample cost overstates what exclusion buys by one to two orders of
   magnitude: ten pairs dropped leave 1.2% of the full pairing's cost in
   sample and 31% held out. A count chosen in sample drops too many pairs.
2. Re-pairing helps held out when a few pairs are dropped (median 0.32 against
   0.55 to 0.85 for 2 to 5 pairs, better in 3 or 4 windows of 5). From ten pairs
   on the two are equal in median and split the windows.
3. In one window of five the held-out cost does not fall until more than 30
   pairs are dropped: a pair matched well in sample diverges in that window,
   and no in-sample rule drops it. Five windows are a small sample, so these
   are the medians of a noisy quantity.

Exclusion also changes the estimand and the budget. The effect estimated is the
included geos' spend-weighted iROAS, which differs from the full panel's when
iROAS varies across geos (Chen et al. 2023, err_3). Under a fixed budget B the
same incremental spend goes to fewer geos, so the proportional heavy-up ratio r
grows; the variance formula holds only while each geo's response stays linear
in its spend over that larger change (Assumptions 1 and 4). The roadmap's phase
5 states the conditions under which exclusion is valid.

`python -m benchmarks.studies.supergeo.exclusion_tm <example_data_for_design.csv>`
prints both tables.

### Choosing the count

Trimmed Match Design chooses how many pairs to drop by cross-validation
(google/trimmed_match at commit 0be85523, `trimmed_match_design.py`). It pairs
the geos on the days before an evaluation window, orders the pairs by distance
and drops them from the farthest, keeping at least 10. For each budget it
recommends the count of least cost-adjusted RMSE, the first among ties: the
RMSE of the iROAS estimate over the share of the window's spend that the kept
geos carry (`util.create_output_table`). With `use_cross_validation=True`, its
default, the pairs are formed without the evaluation window, and the design it
recommends keeps those pairs; with `False` they are formed on both.

`exclusion_cv.py` asks which count, applied to which pairs, does best on days
no rule sees. A design is scored on a window by c = sqrt(sum over the kept pairs
of D_k^2) / S, D_k the pair's response difference over the window and S the
kept geos' spend in it. At a fixed budget B the ratio estimator's RMSE is
sqrt(sum D_k^2) / B (Chen et al. 2023, eq. 3), so c is Trimmed Match Design's
cost-adjusted RMSE up to a constant of the window. Each split has a validation
window V of 28 days and a test window T of the 28 days after it; V starts on
2020-06-02 and every 14 days after, twelve splits in all. Two families of
designs are formed on the response totals, one design for each count from 0 to
77 of the 87 pairs: G on the days before V and F on the days before T. Each rule
picks a count and a family, and its design is scored on T:

| rule | design | count |
| --- | --- | --- |
| `cv` | F | least c of G on V |
| `cv_kept` | G | the same (Trimmed Match Design's default) |
| `in_v` | F | least c of F on V (`use_cross_validation=False`) |
| `in_design` | F | least c of F on every day before T (in sample) |
| `none` | F | 0 |
| `oracle` | F | least c of F on T (hindsight) |

The ratio of each design's c on T to that of F's full pairing, as the median
over the twelve splits with the range in brackets, the splits where it is above
1, and the median count:

| rule | optimum: ratio | above 1 | count | nested: ratio | above 1 | count |
| --- | --- | --- | --- | --- | --- | --- |
| `cv` | 0.683 [0.09, 1.41] | 3 | 9 | 0.686 [0.09, 4.77] | 4 | 52 |
| `cv_kept` | 0.290 [0.07, 1.93] | 3 | 9 | 0.216 [0.06, 2.08] | 2 | 52 |
| `in_v` | 0.344 [0.09, 1.21] | 2 | 2 | 0.184 [0.06, 1.22] | 1 | 38 |
| `in_design` | 0.906 [0.09, 14.74] | 6 | 77 | 0.441 [0.09, 5.33] | 5 | 77 |
| `oracle` | 0.292 [0.08, 0.85] | 0 | 9 | 0.148 [0.06, 0.94] | 0 | 52 |

Three findings.

1. The count chosen in sample drops nearly every pair it may (66 to 77 of 77).
   On the test window it does worse than dropping none in 6 (optimum) and 5
   (nested) of the twelve splits, by up to 14.7 times.
2. A count does not carry from one pairing to another. Cross-validation
   chooses a count for the pairs formed before V. Applied to the pairs formed
   on all the data (`cv`), its median ratio is 0.68 under both methods; on the
   pairs it was chosen for (`cv_kept`), 0.29 and 0.22, lower than `cv` in 8 of
   the 12 splits under both. The two families' full pairings differ in 4 to 15
   of the 87 pairs, and at the large counts cross-validation picks they keep few
   pairs in common: 9 of 18 at 69 dropped, 3 of 10 at 77.
3. The best count moves from window to window: in hindsight it ranges from 1
   to 76 pairs (optimum) and from 4 to 77 (nested). `in_v` matches `cv_kept` in
   median (0.34 and 0.18 against 0.29 and 0.22) and has a smaller worst case
   (1.21 and 1.22 against 1.93 and 2.08). Each test window is the validation
   window of the split two on, so a split's oracle count is the `cv` count of
   the split two after it, and the twelve splits hold about six windows that do
   not overlap, too few to separate the two rules.

The study differs from Trimmed Match Design in two ways. Its criterion is the
ratio estimator's, in closed form; Trimmed Match Design simulates the Trimmed
Match estimator's RMSE, whose trimming discounts a pair that diverges. Its pairs
are sorted response totals (`exclusion.design_excluding`, both methods), where
Trimmed Match Design ranks the geos on response and spend, with weights 1 and
0.01, and drops pairs by that distance.

`python -m benchmarks.studies.supergeo.exclusion_cv <example_data_for_design.csv>`
prints each split's counts, ratios and shared pairs, and both summaries.

## Pairs on a prognostic index

Bai (2022) shows that among stratified randomizations that treat each unit with
probability one half, the mean squared error of the difference in means is
least when the units are paired as neighbours in the order of
g(x) = E[Y(1) + Y(0) | X = x] (Theorem 1, p. 3920), and that with a constant
effect that order is the order of E[Y(0) | X] (eq. 9, p. 3922), which data from
before the experiment can estimate. The totals design, PANGEO's closed form at
Q = 1 under `supergeo_total`, is that design with a market's total over the
estimation window in place of g. `prognostic.py` asks whether an index fitted
on the markets' own history pairs them better.

A split holds a test window W of X periods, a reference window R of the L_R
periods before it, and an estimation window E of the L_E periods before R.
Every design reads only the periods before R. PANGEO estimates by difference in
differences, so the outcome is a market's change,
Delta_i = |W| (mean over W of y_i - mean over R of y_i), and a design's score S
is the sum over its pairs of (Delta_a - Delta_b)^2. At a fixed budget B, the
estimate that divides the pairs' summed contrasts in change by B has variance
S / B^2 over the coins (phase 5's closed form, Chen et al. 2023 eq. 3, with each
market's change in place of its test-window response), so two designs of one
split compare by the ratio of their held-out MDEs, sqrt(S_design / S_total). The
designs, each a pairing of all the markets:

| design | pairs |
| --- | --- |
| `total` | neighbours in the order of the totals over E |
| `trajectory` | the least-cost pairing under PANGEO's default cost over E (`ss_res`), by the blossom matcher |
| `trajectory_cov` | the same cost plus PANGEO's covariate penalty (simulations only) |
| `index` | neighbours in the order of a fitted index of the change (below) |
| `loading` | neighbours in the order of the first right singular vector of earlier windows' changes, each window centred over the markets |
| `planted` | neighbours in the order of the mean path's change (simulations only) |
| `oracle` | neighbours in the order of the realized change, the least S of any pairing |

The index is a least-squares fit on earlier windows. Window j has the test
window [a_j, a_j + X) with a_j = d - L_R - X - jX, so the latest ends where R
starts, and the reference window [a_j - L_R, a_j); there are as many windows as
leave their features inside the panel. Its target is the window's change, and
its features come from before the window's reference: the level (the mean over
the L_R periods before it), the recent change (that level less the mean over
the L_R periods before those), and with covariates each covariate and its
product with the level. A fixed effect per window absorbs what moves every
market alike in that window. The index at the split is the features at d times
the slopes.

On the data panels (Trimmed Match's example year, 174 geos and 364 days, X =
L_R = 28, L_E = 56 and a split every 14 days; GeoLift's, 40 markets and 90 days,
X = 14, L_R = 7, L_E = 28, every 7; the 50-state panel, 40 months of state
unemployment, X = L_R = 3, L_E = 12, every month), the ratio to the totals as
the median over the splits, the range in brackets, and the splits where it is
above 1:

| panel | splits | trajectory | index | loading | oracle |
| --- | --- | --- | --- | --- | --- |
| Trimmed Match | 15 | 0.68 [0.07, 4.10], 4 | 3.77 [1.23, 12.95], 15 | 4.33 [0.96, 12.55], 14 | 0.25 [0.05, 0.75] |
| GeoLift | 5 | 1.00 [0.84, 1.12], 3 | 0.99 [0.74, 1.13], 2 | 1.16 [0.86, 1.24], 4 | 0.52 [0.40, 0.68] |
| 50 states | 23 | 1.01 [0.66, 1.40], 12 | 1.03 [0.77, 1.29], 13 | 1.04 [0.80, 1.43], 12 | 0.13 [0.07, 0.25] |

The simulated panels (`simulate`) run 104 weeks. Market i has size
a_i = 100 exp(z_i), a covariate c_i and a yearly growth
b_i = 0.05 + growth_sd (rho c_i + sqrt(1 - rho^2) u_i), with z, c and u
standard normal. Its mean path is a_i (1 + 0.2 sin(2 pi t / 52)) + a_i b_i t / 52,
and its noise is `noise` times sqrt(a_i) times a stationary AR(1) series with
coefficient 0.5. Splits have X = L_R = 4 and L_E = 26, one every 4 weeks, 18 per
panel, and each cell holds 10 panels, 180 splits. Median ratio to the totals at
40 / 80 markets:

| growth sd | rho | noise | trajectory | index | loading | planted | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 0.0 | 0.1 | 1.00 / 1.00 | 1.04 / 1.03 | 1.00 / 1.00 | 1.00 / 1.00 | 0.80 / 0.81 |
| 0.1 | 0.0 | 0.1 | 1.03 / 1.00 | 1.04 / 1.03 | 1.01 / 1.00 | 0.94 / 0.89 | 0.73 / 0.67 |
| 0.1 | 0.8 | 0.1 | 1.00 / 1.00 | 1.07 / 1.09 | 1.00 / 1.01 | 0.96 / 0.87 | 0.74 / 0.64 |
| 0.3 | 0.0 | 0.1 | 0.97 / 0.88 | 1.02 / 1.01 | 1.02 / 0.99 | 0.64 / 0.54 | 0.52 / 0.43 |
| 0.3 | 0.8 | 0.1 | 0.98 / 0.88 | 1.00 / 0.97 | 1.01 / 0.96 | 0.70 / 0.53 | 0.58 / 0.40 |
| 0.0 | 0.0 | 0.5 | 1.01 / 1.02 | 1.05 / 1.08 | 1.00 / 1.02 | 1.00 / 1.00 | 0.33 / 0.28 |
| 0.1 | 0.0 | 0.5 | 1.04 / 1.05 | 1.06 / 1.08 | 1.01 / 1.01 | 1.00 / 0.99 | 0.35 / 0.29 |
| 0.1 | 0.8 | 0.5 | 1.03 / 1.04 | 1.10 / 1.12 | 1.01 / 1.02 | 1.00 / 0.97 | 0.34 / 0.27 |
| 0.3 | 0.0 | 0.5 | 1.01 / 1.00 | 1.03 / 1.03 | 1.02 / 1.01 | 0.91 / 0.88 | 0.33 / 0.27 |
| 0.3 | 0.8 | 0.5 | 1.02 / 1.01 | 1.09 / 1.08 | 1.02 / 1.01 | 0.92 / 0.88 | 0.33 / 0.28 |
| 0.0 | 0.0 | 2.0 | 1.03 / 1.03 | 1.03 / 1.02 | 1.03 / 1.04 | 1.02 / 1.01 | 0.24 / 0.17 |
| 0.1 | 0.0 | 2.0 | 1.02 / 1.00 | 1.02 / 1.03 | 1.02 / 1.04 | 1.02 / 1.02 | 0.24 / 0.16 |
| 0.1 | 0.8 | 2.0 | 1.03 / 0.99 | 1.04 / 1.02 | 1.04 / 1.04 | 1.01 / 0.99 | 0.23 / 0.16 |
| 0.3 | 0.0 | 2.0 | 1.03 / 1.01 | 1.00 / 1.01 | 1.01 / 1.02 | 0.98 / 0.96 | 0.23 / 0.15 |
| 0.3 | 0.8 | 2.0 | 1.04 / 1.01 | 1.03 / 1.03 | 1.01 / 1.03 | 0.98 / 0.97 | 0.23 / 0.17 |

`trajectory_cov` is within 0.01 of `trajectory` in every cell. Four findings.

1. Neither fitted index beats the totals. On Trimmed Match's example year both
   lose at nearly every split (medians 3.77 and 4.33). On GeoLift, the 50-state
   panel and every simulated cell their medians lie between 0.96 and 1.16, and
   over the 5,400 simulated splits the index is above the totals in 3,296.
2. The slopes change sign from window to window. On the example year the
   slope of the realized change on the level at d is negative at 6 of the 15
   splits (d = 140 to 196, and 336) and positive at the other 9, and from d = 182
   on, one to three of the windows each split fits on have a negative slope. The
   totals' pairs do not depend on that sign; the fitted slopes do, so the
   index's order moves from split to split, with a rank correlation with the
   totals from -0.90 to +0.99. In the simulations the season does the same: the
   mean change at a split is a_i (S_d + b_i K), and S_d, the season's share,
   changes sign over the year.
3. On the example year the totals' pairs are costly to depart from. At d = 336
   the index's order has a rank correlation of 0.989 with the totals' and shares
   56 of their 87 pairs, and its S is 10.7 times theirs. The loading's order is
   unrelated to the totals' (rank correlations from -0.19 to +0.07). The size of
   a geo's change follows its size (rank correlation of |Delta| with the totals
   0.43 to 0.69 across the splits) and its sign does not (-0.36 to +0.11).
4. The order Bai's theorem names helps where growth is dispersed and the
   noise is low: the planted index reaches 0.53 to 0.70 at growth sd 0.3 and
   noise 0.1, where the oracle is 0.40 to 0.58. No fitted index reaches it. The
   trajectory matching gets part of it at 80 markets (0.88), and on the example
   year it is below the totals at 11 of 15 splits (median 0.68), and above them
   at the last three (2.31, 3.25 and 4.10).

No prognostic objective is built. Two directions remain open: choosing between
the totals and the trajectory matching on a past held-out window, as Trimmed
Match Design chooses its count by cross-validation, and matching on several
loadings at once.

`python -m benchmarks.studies.supergeo.prognostic data <example_data_for_design.csv>`
writes `prognostic_results/data.log` (2 s) and `... prognostic sim` writes
`prognostic_results/sim.log` (136 s, one thread), each line as it is computed.

## Odd-set cuts

Phase 0c's second step (roadmap): the rank-1 cut with multiplier 1/2 on an odd
set S of markets, sum over groups g of floor(|g ∩ S| / 2) x_g <= (|S| - 1) / 2. For
pairs it is Edmonds' blossom inequality, and the blossom inequalities make the
pairs LP exact. By the partition rows (sum_g |g ∩ S| x_g = |S|), the cut on an
odd S is equivalent to

    sum over groups g meeting S in an odd number of markets of x_g >= 1,

so separating it is finding the odd S of least such weight: a minimum odd cut
for pairs (polynomial, Padberg and Rao), a parity problem over hyperedges of 3
and 4 markets otherwise.

Measured with every group enumerated (no pricing), so the LP value is the bound:

| instance | cuts | share of the root gap closed |
| --- | --- | --- |
| pairs, google/trimmed_match's 174 geos | 4, one round | all of it: 0.3175 of the optimum to the optimum |
| groups of 2 to 4, 11 markets, every odd set (1,013) | all | 1.000 on each of 9 instances with a gap |
| groups of 2 to 4, 12 markets, every odd set (2,036) | all | 1.000 on each of 12 |
| groups of 2 to 4, 13 markets, every odd set (4,083) | all | median 1.000, least 0.714, over 11 |
| groups of 2 to 4, 30 lognormal markets, components and odd cycles of the fractional support | 8, one round | 0.015, then none found |
| the same, exact separation by integer program | 45 in 15 rounds, 253 s | 0.129 (0.208 to 0.310 of the optimum) |

The small instances are the study's four generators (`test_bcp.gen`, seeds 0 to
3); the 30-market instance is `lognormal(0, 1.3) * 100`, seed 1, optimum
0.238836 proved by `certify_staged`. Two other 30-market instances gave no
reading: uniform totals in [100, 110] (31 markets, seed 2), whose optimum
`certify_staged` did not prove in 15 minutes, and integer totals in [1, 30]
(seed 3), whose optimum is 0. The exact separation is the {0,1/2}-cut
separation by integer program of Koster, Zymolka and Kutschka ("Algorithms to
separate {0,1/2}-Chvatal-Gomory cuts", Algorithmica 55 (2009) 375-391), over the
markets the fractional groups cover, three sets a round, 10 s per solve.

The family is strong and its separation is the cost. On small instances the
whole family closes the gap; at 30 markets the exact separation found violated
cuts every round but each lifted the bound by about 0.4% of the gap by round 15,
and the solves reached their time limit. Carrying the cuts into the certificate
also needs a pricing kernel that subtracts the duals of cuts on sets of any size
(the rank-1 kernel stores at most five markets a cut). On this evidence the cuts
are not built for groups of 2 to 4. For pairs they close the gap at once, but
PANGEO solves pairs by sorting or by the blossom matcher, which needs no bound.

## Branch and bound on the budget arm

`cover_branch.py` solves the budget arm (least weather cost with sales at
most a cap) by Ryan-Foster branch and bound. Each node bounds the arm by
the Lagrangian dual g(mu) = min over covers of W + mu (K - cap), found by
a cutting plane over the covers known so far (`kelley`), with the library's
exact search (`columns.solve_exact`) as the subproblem. The branching is
Ryan and Foster's (1981): a pair of markets goes together or apart. A child inherits its parent's screened groups, the covers
the parent found, which are lines above the child's dual function, and
reduced-cost fixing against the incumbent. Each library solve starts from the
least-cost cover the node holds at that multiplier.

Results are in `cover_branch_results/` (one record per seed and cap; the
roadmap's covariate-paths entry has the measurements). To rerun the two
arms of the last comparison, with every thread count set to 1:

```bash
for a in "both 1 1" "lines 1 0"; do set -- $a
  CB_FILTERED=1 CB_WARM=1 CB_WARM_START=1 CB_WARM_LINES=$2 CB_WARM_CUT=$3 \
  python -u -m benchmarks.studies.supergeo.cover_branch st_$1.jsonl st_$1.log \
    28 4 100 benchmarks/studies/supergeo/traces/st_$1 6 13 &
done; wait
```

The arguments are the result file, the progress log, markets, communities,
the node limit, the trace directory (`-` for none) and the seeds.
`CB_WARM_START=0` gives the arm without start designs.

## One tree that carries the cap

`capped_tree.py` solves the same arm with one depth-first tree in place of a
tree of Lagrangian envelopes. Its columns are every split of every group the
cap's filter keeps, and the library's volume tree (`pangeo_helpers.vtree`)
enumerates the covers that could beat the incumbent on the cost W + mu K at
a fixed multiplier, with a target of U + mu cap, a cut on the sales a node
can still reach, and a design kept only when its sales are within the cap.
The module docstring derives each of the three and states how every sum a
decision rests on is rounded outward.

`solve` runs four stages:

1. The root of `cover_branch`: the multiplier, the root bound and a first
   design within the cap.
2. A finder: the library's POPMUSIC schedule with the same tree on each
   cluster's markets, four tries of 50,000 nodes a cluster. Tries after the
   first run on multipliers moved by a seeded draw of relative size 1e-6.
3. The proof: the tree over every kept column from the finder's design, on a
   thread of its own.
4. A deep pass beside the proof: the finder again with one try of 2,000,000
   nodes a cluster. A proof that ends proved stops the pass, and a pass that
   lowers the design stops the proof, which runs once more from the lower
   design. Each stops the other's search where it stands, and so does the
   time limit.

It returns "proved", "node_limit" or "time_limit" with the design, the bound
and the gap. Seconds are wall time, and two threads work while the pass and
the proof overlap; `deep_limit=None` gives a solve on one thread. Every
event (root, try, cluster, pass, proof run) goes to the `trace` callback.

Why the stages are what they are, each measured on one seed of the Recast
panels (`recast_panel`), one thread a library:

- Tries. The tree takes a node's children in order of reduced cost, so
  near-tied children change order under rounding. A change of 2e-15 relative
  in the table's costs moved A2 at 40 markets and the 1% cap from 105 proof
  nodes to 3,473,771 (41 s to 134 s): one cluster's search either found the
  optimum within 10,000 nodes or placed 2,000,000 and found nothing. Over
  six copies of each 40-market panel perturbed at 1e-13 relative, eleven of
  the twelve cells were stable and that cell had both outcomes, three copies
  each. Four short tries removed the slow outcome: the twelve 40-market
  cells took 166 s against 384 s with one try of 2,000,000 nodes.
- Deep pass. Short tries end some clusters short of a cover a deep search
  reaches. With the tries alone, A2 at 60 markets was unproved at 900 s at
  the 5% and 10% caps; with the pass beside the proof both prove (412 s and
  377 s).
- The pass beside the proof, not before it. Run before the proof, the pass
  took A1 at 75 markets and the 1% cap to 1,002 s, where the tries had
  reached the optimum and the proof alone takes about 340 s; side by side
  the cell proves in 609 to 644 s over three runs.
- Stopping in flight. One deep search took 160 s on A4 at 75 markets and
  the 2% cap. A pass that read its flag between clusters ran that cell to
  1,008 s under a limit of 900 s; with the search stopped where it stands it
  ends at 900.1 s.

Measured and not built, or built and removed:

- Cover inequalities on the sales row (a set of columns whose sales exceed
  the cap cannot all be chosen), carried in the Lagrangian with their own
  multipliers. At the root of A1 at 40 markets and the 1% cap the envelope's
  optimum is a mix of designs with sales exactly at the cap, and the most
  violated inequality had a violation of 1e-16. Below the root 18 of 62
  nodes had a violated one (up to 0.82); the rise in their bounds was not
  measured before this tree replaced the envelope tree.
- A root from one LP over the fractional covers within the cap. It was built
  for panels past 63 markets and removed once the exact root's masks took
  any width: at 60 markets it proved 5 of 11 cells against the exact root's
  10 of 12, and at 75 markets its gaps were 0.76% and 2.5% against 0.35%
  and 1.8%.
- A start from strata. Designs held to three automatic strata cost 6.5% to
  10.4% more sales than the sales optimum on three 60-market cells, so
  under caps of 1% to 5% no such design is within the cap.
- Root changes that hand the search other LP duals. Two LP changes halved
  the root (115 s to 57 s over the twelve 40-market cells) and every solve
  that finished reached the known optimum, but in 3 of 14 cells the proof's
  node count changed by a factor of 16 to 33,000, and two 60-market cells
  went from 245 s to 923 s. Dropping only the root's repeated screen LP,
  with every dual kept, still changed the start design in 2 of 14 cells
  (the same two 60-market cells: 821 s). Both are held.
- Four tries of 500,000 nodes in place of the one deep search left A2 at 60
  markets and the 5% cap unproved at 900 s.

What limits the cells that stay unproved is the bound, not the design: the
tree holds the multiplier fixed, so the gap the cap opens between the root
bound and the optimum is closed only by enumeration. A1 at 75 markets and
the 2% cap ends with a gap of 1.8% after 150 million proof nodes.

## The budget arm's solvers on Recast panels

`recast_grid.py` times the solvers of the budget arm on one grid of
simulated panels and writes one record a solve.

The panels come from the data-generating process of the Recast GeoLift
simulation study (`recast2026geolift` in `SOURCES.md`), through the
library's port `simulate_recast_panel`: lognormal market baselines, a linear
trend, a day-of-week season and AR(1) noise scaled by each market's
baseline. Scenario A1 is that study's default, A2 raises one market's level
fivefold, and A4 has 30 design days. A3 fixes the market count at 10 and is
left out. A panel here is three independent draws of one scenario, one for
sales and two for covariates; that construction is this study's.

A cell is a scenario, a market count, a seed and a cap: the cover of least
weather cost W whose sales cost K is at most (1 + eps) times the sales-only
optimum, for eps of 1, 2, 5 and 10%, over every split of every group of 2
to 4 markets (Q = 2). That is 304,590 columns at 40 markets, 1,567,335 at
60 and 3,851,700 at 75.

The solvers, by their label in the records:

- `capped`: `capped_tree.solve`, the section above.
- `bespoke`: `cover_branch.solve`, the tree of Lagrangian envelopes.
- `highs`: HiGHS 1.12.0 through `scipy.optimize.milp` (scipy 1.18.1) on
  every column, at a relative gap of zero, every other option at its
  default.
- `highs-presolve-off`: the same model with HiGHS's presolve off.
- `capped-one-search`, `capped-pass-unstopped` and `capped-lp`: records of
  three earlier versions of the capped tree (a finder of one try of
  2,000,000 nodes a cluster and no deep pass; a deep pass that read its
  flag between clusters; the LP root), kept as measured.

Conditions: seed 0, a limit of 900 s a solve, one process at a time on a
machine of 4 cores and 15 GB, with the thread counts of numba, OpenMP,
OpenBLAS and MKL set to 1. A solver's seconds are wall time and exclude what
every solver is handed: the column table (1.1 to 1.2 s at 40 markets, 4.5
to 6.7 s at 60, 9.7 to 13.7 s at 75) and the sales-only optimum (at most
0.5 s, 4.4 s and 18.6 s). HiGHS and `cover_branch` work on one thread. The
capped tree works on two while its deep pass and its proof overlap, so its
CPU seconds are at most its seconds plus the shorter of those two stages:
at most 41.5 s at 40 markets and 640.9 s over the proved cells at 60.
Identical work on this machine timed 10 to 20% apart between runs.

40 markets ("gap" is the relative gap left at 900 s):

| scenario | cap | capped tree | `cover_branch` | HiGHS | HiGHS, presolve off |
|---|---|---|---|---|---|
| A1 | 1% | 12 s | 314 s | 255 s | 48 s |
| A1 | 2% | 15 s | 142 s | 317 s | 178 s |
| A1 | 5% | 13 s | 333 s | 308 s | 216 s |
| A1 | 10% | 23 s | 280 s | 313 s | 246 s |
| A2 | 1% | 15 s | 58 s | 269 s | 154 s |
| A2 | 2% | 9 s | 101 s | 286 s | 216 s |
| A2 | 5% | 22 s | gap 0.07% | 299 s | 360 s |
| A2 | 10% | 31 s | gap 1.08% | 322 s | 334 s |
| A4 | 1% | 12 s | 229 s | no record | 213 s |
| A4 | 2% | 5 s | not run | not run | 173 s |
| A4 | 5% | 18 s | not run | not run | 287 s |
| A4 | 10% | 11 s | not run | not run | 226 s |

60 and 75 markets, the capped tree:

| scenario | cap | 60 markets | 75 markets |
|---|---|---|---|
| A1 | 1% | 64 s | 644 s |
| A1 | 2% | 86 s | gap 1.80% |
| A1 | 5% | 151 s | gap 0.84% |
| A1 | 10% | 141 s | 373 s |
| A2 | 1% | 88 s | gap 0.67% |
| A2 | 2% | 88 s | 274 s |
| A2 | 5% | 399 s | gap 1.32% |
| A2 | 10% | 398 s | gap 0.65% |
| A4 | 1% | 42 s | 298 s |
| A4 | 2% | 55 s | gap 2.36% |
| A4 | 5% | 74 s | gap 2.58% |
| A4 | 10% | gap 3.06% | gap 0.87% |

Reading:

- Every solved cell has one optimum: the weather costs the solvers report
  for a cell differ by at most 1.1e-13 relative.
- The capped tree proves all twelve 40-market cells in 5 to 31 s (median
  14 s), eleven of twelve at 60 markets in 42 to 399 s, and four of twelve
  at 75 markets in 274 to 644 s. No solve ran past 900.2 s. The cells left
  unproved end with gaps of 0.65% to 3.06% after 13 to 186 million proof
  nodes.
- `cover_branch` proves seven of the nine 40-market cells it ran in 58 to
  333 s and neither of the two 60-market cells it ran (A1 and A2 at the 1%
  cap: gaps of 0.05% and 2.16%).
- HiGHS's presolve is most of its solve on these models. With default
  options it took 219 to 241 s of each solve of 255 to 322 s at 40 markets,
  for a model reduced from 304,590 columns to about 174,000, and on A4 its
  memory passed 13 GB during presolve, where the run was stopped; A4 has no
  record under `highs` for that reason. With presolve off the twelve
  40-market cells solve in 48 to 360 s with peak resident memory of 3.8,
  3.8 and 4.2 GB on A1, A2 and A4. Ten of those twelve end at HiGHS's root
  node and the other two after 4 and 5 nodes.
- At 60 markets HiGHS does not fit in this machine's memory with presolve
  off either. On A1 at the 1% cap its memory passed 13 GB after 504 s of
  the solve, where the run was stopped: it was still at its root node with
  no design, and its bound was 0.44% below the optimum the capped tree
  proves in 64 s. The cell has no record under `highs-presolve-off`.
- A1 at the 10% cap with presolve off (246 s) overlapped a test run on
  another core; the same solve alone took 215 s.
- Six of the 75-market records under `capped` (the cells that end at the
  limit on A1 at 2% and 5%, A2 at 1%, 5% and 10%, and A4 at 5%) were
  measured before the deep pass stopped in flight. Each ended within 0.2 s
  of the limit, so they were not measured again.

To run a cell:

```
NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m benchmarks.studies.supergeo.recast_grid --scenarios A1 --markets 40 \
    --seeds 0 --eps 0.01 --solvers capped highs-presolve-off --time-limit 900 \
    --out benchmarks/studies/supergeo/cover_grid_results/A1
```

Records go to `cover_grid_results/<scenario>/grid.jsonl` with a parquet copy
beside it, and a rerun skips the cells already there. Each record carries
the commit it was measured at. Every event of a solve goes to the gitignored
`traces/cover_grid/<scenario>_<markets>_<seed>_<eps>_<solver>.*`: the capped
tree's and `cover_branch`'s events (`.jsonl`) and their progress sampled as
they run (`.progress`), the library's log under `cover_branch`
(`.library.log`), and HiGHS's own log (`.highs.log`).

## Tests

`python -m pytest benchmarks/studies/supergeo -q`. Brute force over every
partition (fixed instances and `hypothesis` properties) for branch and price
and branch, cut and price, with each of cuts and group branching switched off
in turn; exact-arithmetic oracles for the pricing window, the numba exact
kernel and the exact-cover search, including a constructed near tie (two covers
whose exact costs differ by 2 near 2^104 while their doubles are equal) and four
fuzzed witnesses (`mutant_witnesses.json`). `n210_duals.json` holds the `N = 210`
duals as exact hex doubles.

Mutation checks, run by hand during the study: the exact search's eight mutants
are killed except one equivalent (a dead end not detected backtracks at once);
the numba exact kernel's six are killed except one equivalent (zero elimination
skipped); the pricing window's six are killed except "split check removed"
(equivalent: membership is decided exactly) and "no rounding margin" (not shown
observable in 8,900 targeted cases; the proof needs the margin).

The matcher (`mlsynth/tests/test_pangeo_matching.py`) is checked against brute force over every
matching for up to 11 markets with an exact certificate, the sorted pairing
for the scalar cost, and networkx where it is installed; the fast certificate
check against the direct rational check on solved and tampered certificates.
Its targets `supergeo-matching` (15 mutants) and `supergeo-matching-check`
(10) are killed in full.

Pair exclusion (`test_exclusion.py`) is checked against brute force over every
k-matching for up to 9 markets at every k, signed costs included, the sorted
program against the matcher on up to 40 markets, and `design_excluding`'s
refusals over a property that draws markets excluded by hand, pairs dropped
past every pair, and `min_pairs` from 1 to 3. Its targets `supergeo-exclusion`
(23 mutants) and `supergeo-exclusion-tm` (4) are killed in full; the mutant
`dummies-pair-with-each-other-free` survived the first run, equivalent while
every cost is positive, and is killed by signed costs. The count study
(`test_exclusion_cv.py`) checks the rolling splits over a property of their
start, stride, length and the panel's span, each criterion curve against the
designs it should read and the window it should read them on, that no rule's
count moves when the test window's data change (and no count of the
cross-validated designs when the validation window's do), the criterion's
scaling in response and spend, and the oracle's bound on every rule. Its target
`supergeo-exclusion-cv` (24 mutants) is killed in full; the mutant
`cv-kept-at-its-own-best-count` survived the first run, where the hand-made
curves put the kept design's least value at the cross-validated count, and is
killed by a curve whose least value is at another count.

The prognostic study (`test_prognostic.py`) checks the splits over a property
of the window lengths, the stride and the panel's length, invalid values
included; the change and the score by hand, and their invariance to market
levels, a common time effect and a power-of-two scale; each trajectory design
against brute force over every pairing of up to 8 markets, with up to two
covariates; the index's features and training rows by hand, its centring
against the regression with one intercept per window, and its recovery of an
exact linear index and of the realized change on linear trends; the loading by
hand and on a one-factor panel; the oracle against brute force; that no design
but the planted and the oracle reads the reference or test window; and the
simulated panels' mean path and noise against their stated form. Its target
`supergeo-prognostic` (38 mutants) is killed in full; the mutant
`the-covariate-design-ignores-the-covariates` survived the first run, where the
path costs were large beside the covariate penalty, and is killed by a panel
whose paths are parallel, where every path cost is 0.

The capped tree (`test_capped_tree.py`) is checked against enumeration of
every cover within the cap on small panels: `search` at any multiplier,
`popmusic` (its cover stays within the cap and its weather cost never rises)
and `solve` with and without the deep pass, each over a `hypothesis`
property; the multipliers' bound on every cover; the sales cut, which fires
and changes no answer; panels at large levels; the stopping rules through
stand-in searches (the node limit, the flag, the time limit, which of the
proof and the pass stops the other, and what each records when it does); and
the refusals. Its target `supergeo-capped-tree` (94 mutants) is killed in
full.

The solver grid (`test_recast_grid.py`) checks the panels against the
library's draws series by series over a property of the seed, the market
count and the scenario, and the generator's refusals over a property that
draws invalid values of each; HiGHS, `cover_branch` and the capped tree
against one another on small panels over properties of the seed and the
cap, and HiGHS with presolve off against HiGHS with it on; the options
HiGHS is handed, and that the grid has one HiGHS arm that presolves and one
that does not; each solver's record field by field, with a solve cut off by
its time limit; and the refusals of a time limit that is not positive. Its
target `supergeo-recast-grid` (38 mutants) is killed in full.

## Running a script and the tests in one tree

pytest imports this package as `studies.supergeo` and `python -m` as
`benchmarks.studies.supergeo`, and numba's disk cache records the module name.
Point `NUMBA_CACHE_DIR` somewhere else for script runs.
