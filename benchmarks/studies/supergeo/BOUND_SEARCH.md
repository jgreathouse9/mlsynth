# Bound search: the brief

The task: a lower bound on PANGEO's exact design cost that is stronger than the
root LP's, at a cost a node of the proof's tree can pay. The harness that scores
a candidate is `bound_search.py`. This file is what a search session reads
first.

## The problem

An arm has `n` markets, each a path over `T` pretest periods, centred over time
(`inst.A`). A design covers the markets exactly by groups of 2 to `2Q` markets,
at least `k` groups. A group costs the level-removed squared gap of its best
split into two halves of at most `Q`: with half means `a` and `b`, the
residual sum of squares of `a - b` about its own mean. A design costs the sum of
its groups' costs. The root LP is the set-partitioning LP over every group, with
the row `sum x >= k`. Its rigorous Lagrangian bound `L` is `inst.root_bound`.

The proof's tree grows 12 to 14 times for each point of gap left between `L`
and the optimum (PANGEO_ROADMAP.md, phase 3b), so a point of gap closed is
worth an order of magnitude of nodes. A constant-factor speed-up is worth
about 0.27 points.

## The interface

```python
def bound(inst) -> float:
    ...
```

`inst` is an `Instance`: the paths `A`; every group's `members`, `cost`,
`cost_lo`, `cost_up` (rigorous bounds on its exact cost) and chosen split
`side_a`; the root LP's duals `pi`, `sigma`, its bound `root_bound`, its LP value
`lp_value`, and every group's rigorous reduced cost `reduced_costs`. The fields
`opt_lo` and `opt_up` bracket the optimum. A candidate must not read them; the
harness uses them to score.

```bash
python -m benchmarks.studies.supergeo.bound_search score path/to/candidate.py
```

The command prints JSON with three parts:

- Validity on 200 small panels with brute-forced optima (`invalid`, `suspect`,
  `errors`; `valid` is True only with no invalid instance and no error).
- Per bench arm, the share of the root gap closed, `(bound - L) / (opt - L)`.
- The seconds each arm took.

The bench is thirteen arms with proved optima, gaps from 5.8% to 31.6%. Their
records are in `bound_search_bench.parquet`.

## The bar

- Valid on every small panel. One invalid instance refutes the candidate.
- At least 2 points of gap closed on the seasonal arms. That is the reopening
  condition of phase 3c: a bound that closes a material share of the gap at a
  cost a node can pay.
- A per-instance certificate the solver can check in exact arithmetic, and a
  proof, before anything enters the library. The gate can only refute, never
  prove.

## What is already measured (start here, do not rediscover)

All of it is in PANGEO_ROADMAP.md, phase 3b, "The relaxation, measured".

- Semidefinite relaxations cannot help. A group's cost is a quadratic form, but
  every column-LP point maps to a point of any SDP built from positive
  semidefiniteness and constraints each group satisfies, at the same cost. The
  Peng-Wei form with nesting and triangle cuts sits 60 to 73% below the optimum,
  against 15 to 32% for the column LP. The generalized BQP inequalities of
  Barkel and Sotirov are implied by the column LP.
- Rank-1 Chvatal-Gomory and subset-row cuts close 2 to 9% of the gap at Q = 2,
  exact rank-1 separation 9%, tailing off. On a 20-market Q = 4 arm, subset-row
  cuts closed a quarter of the gap. Root clique cuts close 14% but nearly double
  the proof's nodes.
- An LP over pairs of disjoint groups closes 0.0% at 36 to 50 markets and 0.8%
  at 20 markets, Q = 4.
- The search over halves has the column LP's bound at the root. Requiring the
  halves to be a matching adds only odd-set inequalities.
- The iterative cutoff is a proof strategy, not a stronger bound.

Why the gap is large, measured. Under the clustering cost (within-group
scatter) the same column LP leaves 2 to 4%. Under PANGEO's cost it leaves 15 to
32%. A group split into halves `a` and `b` of `p` and `q` markets costs
`(p + q) / (pq)` times its between-halves scatter, `W(G) - W(a) - W(b) =
(pq / (p + q)) ||m_a - m_b||^2`, with `W` the within-cluster sum of squares and
`m` a half's mean path (checked to 1e-13 on every shape from 1|1 to 4|4). The
factor is 1 only for 2|2 splits: 2 for pairs, 3/2 for 1|2, 2/3 for 3|3, 1/2
for 4|4. So a design costs `W(groups) - W(halves)` only when every group is
split 2|2; in general it is that difference with each group's term weighted by
its shape. A group of four is cheap when its two pairs have
nearly equal sums, however far apart its markets are. Each market lies in a
median of 75 to 146 groups within the gap, and the root LP is fractional
everywhere, in one piece over the arm. That is the structure of vector number
partitioning, where no strong relaxation is known (Kojic 2010; Mertens'
complete Karmarkar-Karp has no vector form).

## What the sources rule out (round 2 reading, `BOUND_SEARCH_SOURCES.md`)

- Burer's completely positive reformulation (Math. Program. 120 (2009),
  Theorem 2.6, p. 484) is exact for PANGEO, but its doubly nonnegative
  relaxation in the market-assignment lift holds the column LP's point at the
  same cost (derived by hand for one group shape, not yet checked numerically;
  mixed shapes open). In the group lift it is at least RLT-2. The gap lies
  between the completely positive and doubly nonnegative cones.
- Lagrangian decomposition over time blocks or directions gives nothing between
  the column LP and the optimum: equal feasible sets give the optimum with
  full design subproblems, LP subproblems give the column LP (Guignard and Kim,
  Math. Program. 39 (1987), Corollaries 3.4 and 3.10, pp. 219 and 221).
- The Ky Fan bound, OPT >= (2/Q) times the k smallest centred Gram
  eigenvalues, is valid and dominated by the measured Peng-Wei SDP.
  Discrepancy lower bounds are about hereditary discrepancy, not an instance's.
  Random projections give bounds with high probability only.
- Logic-based Benders with halves as master and Edmonds matching as
  subproblem gives valid cuts, but its relaxed master is the column LP plus
  odd-set rows (Hooker 2024, p. 14).
- Usable tools: Piccialli, Sudoso and Wiegele (arXiv 2104.11542v3, Theorem
  4.3, p. 15) turn an approximately solved SDP into a bound checkable in exact
  arithmetic; Anstreicher's eigenvector disjunctive cuts (2022, Proposition
  2.1, p. 3) cut a point out of the DNN at one SDP per cut.

## Definition of done

The work is measured against the code as it began: origin/main at the start of
Tuesday 2026-12-15 (UTC), commit `7c2b2e501` (#1344, the last merge before that
day). `endpoint_bench.py` solves the same arms with that commit and with the
endpoint through the public estimator, `PANGEO(...).fit()` with `verbose` on,
each in its own worktree and process, one thread for every library, three
warm repeats interleaved between the two refs, and the load average recorded
with every run. It keeps both solver logs per run (`DIR/logs`) and writes
`DIR/REPORT.md`.

The work is done when, on a machine with nothing else running:

1. Every tier-1 arm (the 13 bound-search arms) and every tier-2 arm (seasonal
   Q = 3 at 52 to 60 markets) reads `same design` (both optimal, the same
   supergeo pairs) or `tie` (both optimal, different pairs, costs equal to a
   relative 1e-9). One `disagree` is a defect in one of the two refs.
2. No arm is slower at the endpoint than the baseline by more than the spread
   of the baseline's own repeats.
3. On the tier-3 arms (160 and 211 markets, solved to their limits), the
   endpoint's final design costs no more than the baseline's.

The report carries, per arm, the verdict, both medians and their ratio, the
statuses, the costs and the proof's node counts. A smoke run on two arms
(2 repeats, machine loaded) reads `same design` on both, at ratios 0.68 on
geolift:4 and 0.84 on seasonal:20:rw:4; that load makes these ratios
indicative only.

## Round 1 results

Six explorers, one adversarial verifier for each valid candidate that closed at
least 0.5% of a gap. The reports are in
`bound_search_candidates/round1/round1_reports.json`; the two candidates the
verifiers could not break are in `bound_search_candidates/round1/`.

Share of the root gap closed (%), as scored by the harness:

| arm | shape disjunction | cluster exact cover (DW) |
| --- | --- | --- |
| seasonal:40:rw | 0 | 23.5 |
| seasonal:60:ar1 | 0 | 3.5 |
| seasonal:60:rw | 0 | 3.1 |
| seasonal:32:rw:3 | 5.4 | 36.5 |
| seasonal:36:rw:3 | 0 | 21.1 |
| seasonal:40:rw:3 | 6.7 | 5.0 |
| seasonal:40:ar1:3 | 0 | 13.7 |
| seasonal:20:rw:4 | 17.3 | 81.4 |
| geolift:4 | 74.9 | 28.3 |
| geolift:6 | 63.8 | 22.0 |
| geolift:5 | 60.5 | 23.0 |
| geolift:15 | 68.9 | 18.4 |
| geolift:4:3 | 4.8 | 31.9 |
| seconds, largest arm | 4.3 | 45.7 |

- Shape disjunction (`shape/shape_disjunction2.py`). Every design has an
  integer vector of group counts by split shape (|H_a|, |H_b|). The candidate
  enumerates these vectors for each group count from k up, bounds each leaf by
  a rigorous Lagrangian with one multiplier per shape, and takes the least
  leaf. It closes exactly 0 wherever the root LP's shape vector is already
  integral: every Q = 2 seasonal arm (the k row binds with every group a
  quad), 36:rw:3 and 40:ar1:3. On GeoLift Q = 2 the LP uses 8.25 groups with
  one lone triple; at g = 8 every group must be a quad, and that leaf alone
  closes 75%. The dual-strengthening explorer found the same bound by group
  size. Verifier: not refuted, 3,646 extra small panels, no invalid value.
- Cluster exact cover (`dw/cand_dw.py`). Keep the exact-cover rows of a dense
  subset S of the LP support (16 to 20 markets), dualize the rest, solve the
  subproblem exactly by a bitmask DP over S's traces, and ascend the
  multipliers by Dantzig-Wolfe. Validity holds for any multipliers. The gain
  grows with |S|/n: a dense S at 16 markets closes 9%, a random one 0.4%, and
  the 2^s DP caps s near 20 at Q = 2, 17 at Q = 3 and 16 at Q = 4. So at 60
  markets it closes 3%. Verifier: not refuted, 1,920 extra small panels; the
  verifier's rescore gave 2.4% and 1.5% on the 60-market arms and 1.8% on
  40:rw:3. No exact-arithmetic certificate yet.
- Subset closure cuts (every rank of cover-row cut on one subset, solved
  exactly by a trace DP): valid values, at most the cluster bound, and
  closures of different subsets barely add (+0.3 points for a second and a
  third). Refuted on robustness: it raises when the root bound is near 0,
  because it scales costs by 1/L.
- Size profile plus a survivor-restricted cluster bound (dual
  strengthening): 48% on 20:rw:4, 5 to 11% on the other seasonal arms.
  Refuted on robustness: an artificial-column cost of `4U + 1` breaks HiGHS on
  panels with costs well below 1.
- Closed by argument, and measured at 0%:
  - Ky Fan and every projection-type constraint on M = sum x_G X_G. For any
    LP point, 0 <= M <= I by Cauchy-Schwarz and the cover rows, so the column
    LP already satisfies them.
  - Decompositions over directions of R^T, by PCA, factor or seasonal
    basis. LP value is superadditive in the costs, so block LPs sum to at most
    L (measured at 42 to 85% of L). An exact low-dimensional block is easy
    number partitioning, and its optimum sits below the LP's own cost there.
  - Partition and discrepancy theory: the instance bounds are either
    decomposable over groups (dominated by the LP) or spectral (never above L
    on 213 instances). The rest is typical-case or existential.
  - The half-partition hull and odd-set cuts on halves: 0.3% on seasonal
    Q = 2.

The finding the rounds agree on: the gap is not in a low-dimensional
projection of the panel and not in the halves' combinatorics. It sits in the
roughly 40 noise dimensions, where the LP picks many cheap, nearly cancelling
groups fractionally that conflict integrally. Only bounds that impose
integrality on a large share of the markets at once move it, and the exact
subproblem caps that share near 20 markets.

## Round 2 results

Reports, with each verifier's findings: `bound_search_candidates/round2/round2_reports.json`;
the candidates' code beside it.

- The closed-% metric cannot tell a relaxation from a partial proof. The
  cluster bound taken to S = every market, at the root duals, is an exact-cover
  search with a cutoff theta on the positive reduced costs: the proof's own tree
  cut at theta. It closes 89 to 99.9% of the gap on all 13 arms in at most 16 s,
  and no verifier broke it, but it buys the proof nothing. Against it, every
  cluster variant loses by one to two orders of magnitude per second: a partial
  S gives 0 below 40 markets at the root duals, disjoint clusters 0 to 0.0006 L,
  round 1's DW cluster 0.0076 L after 120 s (the cutoff search: 0.087 L in 9 s,
  60:rw). A group crossing the kept set leaves a near-zero trace on it. Every
  later candidate is scored against this control, as gap closed per second or
  as proof nodes saved, and on panels of 90 to 120 markets where the cutoff
  search stalls (0.038 L in 48 s at 90 markets, 0.016 L in 22 s at 120).
- Conflict packing (path cuts): the stable-set hull of the conflict graph over
  the groups of least root reduced cost (about 1% of groups have rc below the
  gap), kept exact inside a Lagrangian. 31 to 100% closed on all 13 arms, 31.5%
  and 36.2% on the 60-market arms, 12 to 48 s. Refuted on validity in the
  subnormal range: the dyadic grid step underflows to 0 when F's reduced costs
  are below about 1e-310, the weights become NaN and the packing value 0 (35 of
  54 such panels invalid). Fix: fail on h == 0 or any non-finite weight. The
  vector-valued families the direction proposed (pair-role conflicts, the split
  minimum, convex functions of the aggregate assignment) are dominated by the
  column LP or by round 1's closure, by argument.
- Combined (shape disjunction with the cluster DP in each leaf): valid, not
  refuted, robust at scales 1e-6 to 1e6, with a certificate of a few KB per arm
  that `checker.py` verifies in exact int64 in 0.2 to 11.8 s. 5.4 and 7.5% on the
  60-market arms; its value depends on the wall clock (budget 50 s), and under
  load the 60-market arms fall to exactly L.
- Tree effect (the user's goal). One branch at the proof's root on the group
  count, exactly k groups against at least k + 1 (`split2`), proves the same
  optimum bit for bit on every arm:

  | arm | proof nodes, main -> split2 | proof time ratio |
  | --- | --- | --- |
  | geolift:4 | 9,461 -> 22 | 0.22 |
  | geolift:5 | 326,037 -> 304 | 0.011 |
  | geolift:6 | 29,168 -> 210 | 0.10 |
  | geolift:15 | 303,951 -> 313 | 0.011 |
  | seasonal:40:rw | 5,062 -> 4,130 | 0.93 |
  | seasonal:60:ar1 | 30,122 -> 27,779 | 0.94 |
  | seasonal:60:rw | 65,011 -> 61,302 | 0.95 (work) |
  | seasonal:36:rw:3 | 3,025 -> 2,780 | 1.34 to 1.38 (a 35 ms LP) |
  | five other arms | identical tree | 0.96 to 1.08 (noise) |

  Exactly k groups at Q = 2 and n = 32 forces every group to be a quad, and the
  tree over quads reaches the quad-only LP bound. One LP with sum x >= k + 1 over
  the survivors closes the other side. The full shape-leaf version cuts GeoLift
  nodes by 99.9% but its LPs cost more than main's whole proof on the Q >= 3
  arms; the cluster bound (8 to 46 s) has no place in fixing.

## Round 3 directions

- Ship-path: the group-count split at the proof's root, gated so it never
  slows an arm (run it only where the root LP's group count is fractional, or
  warm-start the tail LP from the root basis), measured end to end by
  `endpoint_bench.py`.
- Re-score the bound candidates against the cutoff-search control, on 90- and
  120-market panels.
- Conflict packing with the underflow fix, scored per second against the control.
- From the reading: the ordered sweep DP with a growing hard set, and the
  completion-bounded DP.

## The certificate's cost, and the certificate first (90 markets, Q = 2)

Measured on the seasonal 90-market arms (seeds 0, 1 and 2 with a random-walk
factor, seed 0 with an AR(1) factor), the tree at origin/main 40311d208, one
thread for every library, three or four processes on four cores for every arm
including main's. Scripts: `S/certprof/{rounds,round6,sched,verify}.py` and
`S/certe2e/run.py` (S the session scratchpad); the proof's inputs are captured
from `PANGEO.fit()` by a spy on `columns._search_from`, and the replay of
`columns._certify` reproduces the library's rounds, nodes and lower bound
exactly on all three capped arms.

What a certificate round costs. Each round raises the cutoff by 1% of the root
bound L and places about 4.5 times the nodes of the round before (seed 2: 152,
785, 4,270, 18,052, 83,920, 373,597 nodes; the seventh step alone, 1,686,407
nodes and 120 s). Every round restarts from the root, so the earlier rounds are
redone: 19 to 33% of the certificate's time.

The node bound. Round 6 on seed 0, alone, by volume steps per node:

| steps | nodes | s | group visits per node |
| --- | --- | --- | --- |
| 50 (vtree.ITERATIONS) | 339,109 | 26.9 | 6.0k |
| 100 | 161,729 | 20.4 | 8.4k |
| 200 | 118,405 | 24.8 | 12.2k |
| 400 | 99,490 | 29.4 | 19.1k |
| 800 | 86,202 | 53.7 | 30.5k |
| 3,200 | 84,412 | 165.1 | 69.4k |

The tree's floor with a converged node bound is about 84k nodes, a quarter of
today's; the growth per 1% step is the same with 100 steps (5.1 to 5.2) as with
50 (4.6), so a tighter node bound is a constant factor on every tree and leaves
the growth, which the relaxation sets. The adaptive extension (steps past 50 in
windows of 25, up to 200, while the last window's rate could reach the target)
placed 204,626 nodes in 26.4 s: worse than a flat 100. The covered-set table is
large enough (no table: +20%; 2^22 entries: unchanged); reduced-cost fixing is
essential (off: 10 times the nodes, 3.5 times the time).

Rounds sized by growth (each predicted to place K = 16 times the nodes of the
round before) redo less but land coarser; to a given bound they are no faster
than the 1% steps. At the library's 500k-node certificate budget, 100 steps a
node and K = 16 inside today's solve order give a lower bound 0.4 to 0.6 points
higher in more time (seed 2: 483.6 s against 432.3 s; AR(1): 480.9 s against
454.4 s), so that change misses the bar.

The stall rule (option 3). Stopping the proof once 1.1M nodes pass with no
better design and handing the nodes to the certificate: seed 2 429.6 s against
432.3 s, the same design, gap 4.31% to 3.35%; AR(1) 457.6 s against 454.4 s,
gap 3.01% to 2.79%; on seeds 0 and 1 the rule never fires. A rule relative to
the nodes searched cannot work: seed 1 goes 308k nodes after its 45k-th without
a better design before it finds its optimum.

The certificate first. With the proof and POPMUSIC skipped
(`search_node_limit=1`, `popmusic_node_limit=0`) and the 4M nodes given to the
certificate rounds, a round whose cutoff passes the optimum finds it and proves
it. Main's defaults against the certificate first, with main's code (public
config only) and with 100 steps a node and K = 16 (prototype, `S/wt-cert`):

| arm | main defaults | certificate first, main | certificate first, prototype |
| --- | --- | --- | --- |
| seed 0 | 432.9 s, 6.885385, gap 1.36% | 303.8 s, 7.884968, gap 12.97% | 311.6 s, 6.885385, optimal |
| seed 1 | 153.8 s, 3.735048, optimal | 58.9 s, optimal | 70.8 s, optimal |
| seed 2 | 432.3 s, 6.126329, gap 4.31% | 292.2 s, 5.924848, gap 0.06% | 121.0 s, 5.924848, optimal |
| AR(1) | 454.4 s, 6.300787, gap 3.01% | 251.2 s, 7.054510, gap 12.08% | 275.7 s, 6.213055, optimal |

On seed 2 and AR(1) main's design is 3.4% and 1.4% above the optimum; both
optima were checked as exact covers of the 90 markets by 23 groups, proved by a
search just above their cost and by one just below it that finds nothing. The
proof searches every node whose bound is under the incumbent's cost, and with
the tree growing 4.5 times per 1% a start 3.4% above the optimum makes that
tree about 4.5^3.4, some 160 times, the one below the optimum. Where the rounds
do not reach the optimum the certificate first returns the start design (seed 0
and AR(1) with main's code: 13 to 15% worse than main's design), so a shipped
order needs a guard for the design.
