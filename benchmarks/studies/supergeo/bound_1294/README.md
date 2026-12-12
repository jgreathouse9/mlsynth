# A stronger lower bound for PANGEO's exact-cover proof: study scripts and measurements

Study scripts for issue #1294 (roadmap phase 5g item 6). They measure candidate
lower bounds, and candidate uses of a bound inside the proof tree, on the
seasonal arms the issue names. No library code is changed. The sources are in
`SOURCES.md` in this directory; the earlier record is `../PANGEO_ROADMAP.md`
and `../rlt_ipm/README.md`.

Outcome: no candidate passes gate 3 of the issue. Every bound measured here is
either weaker than the proof tree's own cutoff certificate at the time it
costs, or stronger and too slow to be solved at the nodes. The measurements
below say why, and which lever is left.

## Arms

`make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=0)`, design
window the first 42 periods, Q = 2. All runs single-threaded (OMP, OpenBLAS, MKL
and numba at 1 thread) on a 4-core container, up to four runs sharing the
cores, so times are upper bounds.

| markets | column LP (L) | optimum or best design (z) | gap z - L | gap in units of z / (n/4) |
| --- | --- | --- | --- | --- |
| 24 | 3.095260 | 4.533603 (proved) | 1.438 | 1.90 |
| 40 | 4.165353 | 4.889056 (proved) | 0.724 | 1.48 |
| 60 | 5.227440 | 5.759575 (proved) | 0.532 | 1.39 |
| 80 | 5.854112 | 6.260568 (proved) | 0.406 | 1.30 |
| 120 | 8.306326 | 8.928026 (best known) | 0.622 | 2.09 |

The last column divides the gap by the mean cost of a group in the design. On
the four arms with a proved optimum the gap is 1.3 to 1.9 groups' cost and
falls with the arm's size. At 120 markets the bound the tree has certified
(8.643596) is 1.13 groups' cost above L and the best design is 2.09 above it.

`arm.py <n>` builds an arm with every group and caches it as
`arm_<n>_0_2.npz` (24 and 40 markets). `arm_big.py <n>` keeps the groups whose
root reduced cost is within 1.5 gaps (60, 80, 120 markets). Every other script
reads those files from the working directory, so run them from one directory.

## Two identities the measurements rest on

Reduced costs. For duals pi of the column LP with value L, every design D
costs `L + sum_{G in D} rc_G`, with `rc_G = c_G - pi(G) >= 0`. A proof that no
design costs less than a cutoff c is a proof that no exact cover has reduced
costs summing to less than c - L.

Pair potentials. For any array U[H, i] over groups H and markets i outside H,

    cost(D) = sum_{H in D} c'_H + sum_{pairs {G, H} in D} rho_GH,
    c'_H = c_H + sum_{i not in H} U[H, i],
    rho_GH = -(U_H(G) + U_G(H)),     U_H(G) = sum_{i in G} U[H, i].

The column LP over the costs c' is a lower bound whenever rho_GH >= 0 for
every pair of disjoint groups that can share a design below the cutoff. The
largest such bound is the pair-product relaxation (first-level RLT, the N
operator of Lovasz and Schrijver for these equality rows): U is its dual on
the rows `sum_{G ni i} w_GH = x_H`, and rho is the reduced cost of w_GH. The
identity is exact, so a tree can charge a chosen group's pairs exactly and drop
only the pairs among groups still to be chosen (`lift_tree.py`).

## Scripts

| script | what it measures |
| --- | --- |
| `explore1.py`, `explore2.py`, `explore3.py` | the 40-market optimum, the singular values of the paths, and the reduced costs of the optimal design's groups |
| `dom1.py`, `dom2.py` | pairs of disjoint groups that a re-split of their eight markets beats (two-group local optimality) |
| `layer1.py` | the bound from packing numbers of reduced-cost prefixes at the root duals |
| `xc.py`, `xc2.py`, `xc_test.py` | an exact maximum-packing search over a set of groups (one machine word; any number of markets) |
| `rank1.py`, `rank2.py`, `rank3.py` | rank cuts `x(S) <= nu(S)` on reduced-cost prefixes S, separated by the packing search, the LP solved again each round |
| `pc1.py` | the Lagrangian bound that keeps packing integrality: multipliers on the cover rows, an exact minimum-weight packing as the subproblem |
| `lptree.py <n> none\|root\|local` | a proof tree bounded by HiGHS at every node, with the prefix rank cuts at the root or separated at every node |
| `probe.py <n> <sweeps> <tree> <cut share>` | probing to a fixed point: for each group H the LP given H; H is deleted when that bound reaches the cutoff, and pairs (G, H) are excluded by reduced cost; then the tree on the survivors |
| `rlt_surv.py`, `rlt_duals.py` | the pair-product relaxation over the groups and pairs that survive probing (or fit in the gap), and its duals U |
| `dnn.py <n> <iters> <eps> <psd>` | the same relaxation with the lifted matrix positive semidefinite (N+), by SCS |
| `core_rlt.py` | pair variables only inside the s cheapest groups, the rest aggregated |
| `part_rlt.py` | the subset lift: the product rows of the s cheapest groups against every group of the pool |
| `lift_tree.py <n> <probe> plain\|lift\|both` | the proof tree with the pair relaxation's root duals carried by the pair-potential identity |
| `rlt_tree.py` | the proof tree with the pair relaxation solved again at every node |
| `sub_tree.py <n> <probe> <s>` | the proof tree with the subset lift solved at every node the plain LP does not prune |
| `primal120.py`, `primal_tree.py` | design search over the groups below a reduced-cost threshold: HiGHS MIP, and the library's volume tree |
| `heur_excess.py <n>` | `columns.solve_exact` with every default: the start design's cost, the cost after POPMUSIC, and the proved optimum |

## Measurements

Shares are of the gap z - L closed. "Nodes" are nodes of a tree that proves
no design costs less than the optimum, unless a cutoff share is given.

### Root bounds

| bound | 24 | 40 | 60 | 80 | 120 |
| --- | --- | --- | --- | --- | --- |
| packing numbers of reduced-cost prefixes, root duals | 24.5% | 23.3% | | | |
| prefix rank cuts, LP solved again | 43.6% (115 cuts, 1 s) | 36.3% (9 cuts, 2 s); 37.4% at saturation | 25.6% (58 s) | 26.4% (95 s) | 13.3% (138 s) |
| packing Lagrangian, exact subproblem | 100.0% (100 iterations, 317 s) | | | | |
| pair-product relaxation | 86.8% | 63.5% (588 s IPM) | 52.0% (300 s PDLP) | | |
| the same, lifted matrix positive semidefinite | 87.2% (306 s) | | | | |
| probing to a fixed point: largest cutoff share at which every group dies, of those tried | 100% (678 LPs) | 75% (1,271 LPs, 3 s); not 80% | 50% (1,211 LPs, 11 s); not 60% | 50% (2,219 LPs, 34 s); not 60% | |

The pair-product relaxation over the probing survivors at 40 markets (527
groups, 43,911 pairs, 19,031 rows) has the value the roadmap reports for the
1,403 groups and 199,142 pairs that fit in the gap (63.5% against 63.3%): the
relaxation implies the exclusions.

At 120 markets the prefix rank cuts found: 104 groups of reduced cost zero
hold at most 25 disjoint groups of the 30 a design needs, 116 at most 26, 178
(below 0.0103) at most 27, 281 (below 0.0236) at most 28, and 582 (below
0.0478) at most 29.

### Lifting part of the relaxation

`core_rlt.py` keeps pair variables only among the s groups of least reduced
cost. `part_rlt.py` keeps the product rows of those s groups against every
group (pairs grow as s times the pool, not as its square).

| arm | lifted groups s | pairs | core only | subset lift |
| --- | --- | --- | --- | --- |
| 24 (419 groups) | 25 | 4,734 | 19.5% | 51.9% |
| 24 | 50 | 8,712 | 27.9% | 64.6% |
| 24 | 100 | 13,895 | 37.1% | 76.8% |
| 24 | 200 | 16,832 | 47.8% | 85.3% |
| 24 | 419 (all) | 16,832 | 86.8% | 86.8% |
| 40 (527 survivors) | 20 | 6,581 | | 36.8% (4 s) |
| 40 | 40 | 12,323 | | 46.6% (12 s) |
| 40 | 80 | 21,561 | | 54.7% (49 s) |
| 40 | 527 (all) | 43,911 | | 63.5% (588 s) |
| 60 (2,124 survivors) | 30 | 47,511 | | 34.0% |
| 60 | 2,124 (all) | 556,589 | | 52.0% |

Lifting as many groups as the LP has in its support keeps about two thirds of
the relaxation's gain. The core-only form loses strength in proportion to the
pairs it drops.

### Bounds inside the proof tree

LP-bounded trees (HiGHS at every node), proofs from the optimum.

| node bound | 24 markets, nodes | 40 markets, nodes |
| --- | --- | --- |
| plain LP | 383 | 2,285 |
| plain LP on the probing survivors, pair exclusions kept | | 1,970 (after 6,426 probing LPs) |
| prefix rank cuts at the root only (`lptree.py`, whose plain tree places 395) | 441 | |
| prefix rank cuts separated at every node (`lptree.py`) | 265 to 292 | 994 to 1,314 (11.6 to 18.1 s against 4.5 s) |
| root duals of the pair relaxation, pairs charged exactly (`lift`) | 485 | |
| the better of that and the plain LP (`both`) | 290 | |
| subset lift at every node, s = 25 / 60 (24 markets), s = 40 (40 markets) | 226 / 142 | 777 (81 s in the lifts) |
| pair relaxation at every node | 35 (137 s against 0.6 s) | |

Cutoff proofs: LPs used to prove that no design costs less than L plus a share
of the gap.

| arm, cutoff share | plain tree | probing alone | tree on the probing survivors (plus the probing LPs) |
| --- | --- | --- | --- |
| 40, 0.70 | 370 | 793 | |
| 40, 0.75 | 458 | 1,271 | |
| 60, 0.50 | 250 | 1,211 | |
| 60, 0.60 | 674 | stalls at 419 groups | 351 (+3,350) |
| 60, 0.70 | 1,623 | stalls at 747 groups | 1,398 (+5,476) |
| 80, 0.40 | 117 | 655 | |
| 80, 0.50 | 323 | 2,219 | |
| 80, 0.60 | 894 | stalls at 662 groups | 510 (+5,293) |

The plain tree's LPs grow by 2.5 to 2.8 times for each tenth of the gap at 60
and 80 markets. At 120 markets the issue's 13 times a percent of cutoff is 6.8
times for each tenth of the gap.

### Other measurements

- Two-group local optimality excludes 7.3% (24 markets) and 3.7% (40 markets)
  of the disjoint pairs that fit in the gap, and 0.3 to 1% of the cheapest
  pairs, where the tree works.
- The optimal 40-market design holds six groups of reduced cost zero and four
  with 0.073, 0.097, 0.183 and 0.370, which sum to the gap.
- Design search at 80 markets: the best design among the 818 groups of reduced
  cost at most 0.12 (30% of the gap) costs 6.434364, 2.8% above the optimum
  (540,481 nodes, 29 s); no design below 6.6 exists among the 440 groups at
  most 0.08. HiGHS MIP on the 2,046 groups at most 0.2 held a design at
  7.227722 after 87 s.
- Design search at 120 markets, from the best design known (8.928026): no
  cheaper design exists among the 470 groups of reduced cost at most 0.04
  (proved, 12,759 nodes), and none was met among the 792 groups at most 0.06
  in 4,000,000 nodes (314 s, stopped by the node cap). Larger pools were not
  run.

### The design side (step B of the roadmap issue)

`columns.solve_exact` with every default, single-threaded. The proof finishes
on all three arms, so the last column is against a proved optimum.

| markets | start design | after POPMUSIC | optimum | excess after POPMUSIC |
| --- | --- | --- | --- | --- |
| 40 | 5.511407 | 4.989770 | 4.889056 | 2.06% |
| 60 | 6.634120 | 5.801359 | 5.759575 | 0.73% |
| 80 | 7.129919 | 6.260568 | 6.260568 | 0.00% |

The excess falls with the arm's size and is zero at 80 markets. At 120
markets the defaults end at 8.991419 and the best design known is 8.928026,
0.7% below. The design side therefore accounts for little of the 120-market
gap, and the gap in units of a group's cost (first table) does not fall
monotonically with size: the 120-market arm's is near 2.

## What the measurements say

1. A bound from one level of conditioning (the pair relaxation, its
   semidefinite form, probing, rank cuts on prefixes) closes 50 to 87% of the
   gap at the root and falls as the arm grows. The tree certifies the same
   share with fewer LPs at every size measured, because its node bound is that
   conditioning applied along one path.
2. A root bound does not shorten a proof, however it is carried. With the
   pair relaxation's duals charged exactly on the chosen pairs the tree is no
   smaller (485 nodes against 383 at 24 markets, 290 with both bounds).
3. The one lever measured on the node count is a pair-consistent bound solved
   again at the nodes: 35 nodes against 383 with the full relaxation, 142
   against 383 and 777 against 1,970 with the subset lift. Its cost per node
   is four to five orders above the volume bound's.
4. Positive semidefiniteness adds 0.4 points to the pair relaxation at 24
   markets.

The face property of the N operator explains item 3: for a face F of the cube,
N(P ∩ F) = N(P) ∩ F (Liptak and Tuncel 2003, Lemma 1, p. 321; `SOURCES.md`),
so the relaxation at a node is the root relaxation with the chosen groups
fixed at one, and a tree bounded by it branches inside the lifted LP.

## A bound in market space (negative)

A split's cost is `c' K c`, with `K` the Gram matrix of the paths after each
market's level is removed and `c` the signed half weights (`1/|A|` on A,
`-1/|B|` on B); `market_sdp.py` checks this against the pool's costs. A design
is then the n-by-n matrix `Z = sum_g c_g c_g'`, positive semidefinite with zero
row sums, and the semidefinite relaxations of sum-of-squares clustering apply
(Peng and Wei, SIAM J. Optim. 18 (2007); Piccialli, Sudoso and Wiegele,
arXiv:2104.11542v3). Solved with Clarabel through cvxpy:

| markets | `market_sdp.py` (mixed shapes) | `market_sdp_quads.py` (all two against two) | column LP | optimum |
|---|---|---|---|---|
| 24 | 1.179 | 1.200; 1.203 with triangle inequalities | 3.095 | 4.534 |
| 40 | 1.894 | 1.931 | 4.165 | 4.889 |

The relaxation reaches under half of the column LP's bound. Clarabel reported
the 24-market solves as possibly inaccurate; the distance to the column LP is
far outside any solver tolerance. The clustering papers read for this
(listed in `SOURCES.md` when cited) test no instance with clusters of fewer
than about 11 points, and Chen et al. (arXiv:2301.12044v1, footnote to the MIP
formulation) report the assignment formulation as much harder to solve than
the covering one. The page-level locations in those clustering papers were
collected by a reader pass and have not been re-checked.

## Conflict fixing at the tree's nodes

`dualfix.py` adds one rule to the library's volume tree. With a group G forced
in, every group sharing a market with G is out, so the Lagrangian bound at the
node's multipliers is `L + max(rc_G, 0) + N_G`, with `N_G` the sum of `-rc_H`
over the clashing groups of negative reduced cost. G is dropped when that
reaches the target, `L` rises by `-rc_G` for each dropped group of negative
reduced cost, and the pass repeats. The idea is the dual fixing of the QUADS
preprint (arXiv:2611.37131v1) without its re-optimisation. Seasonal Q = 2 arms,
single-threaded, nodes placed:

| markets | library tree, proof from the optimum | with conflict fixing | library tree, from 5% above | with conflict fixing |
|---|---|---|---|---|
| 24 | 612 | 520 | 793 | 677 |
| 25 | 80 | 66 | 96 | 92 |
| 30 | 247 | 228 | 560 | 517 |
| 40 | 5,107 | 4,230 | 7,137 | 5,236 |
| 60 | 73,023 (3.9 s) | 59,934 (4.5 s) | 170,386 (9.5 s) | 136,975 (9.7 s) |

The rule removes 4 to 27% of the nodes and no time: the scan over the groups
of negative reduced cost costs what the saved nodes did. The volume
multipliers are close to LP-optimal at a node, where no group has a negative
reduced cost and the rule is the library's reduced-cost fixing. The patch
tests with a relative slack of 1e-12, not the library's rounding bounds. Both
trees find the optimum from 5% above it. A first version read the reduced
costs after the library's fixing had compacted the groups and not the costs;
it placed 30 nodes at 25 markets and returned "proved" at 5% above the optimum
without finding it.

## Growth of the tree with the cutoff: plain against pair-consistent

`sub_tree.py 40 1 <s> <share>` proves that no design costs less than the root
bound plus a share of the gap (one tenth of the gap is 1.48% of the root
bound). Nodes placed at 40 markets, on the probing survivors:

| share of the gap | plain LP tree (s = 0) | subset lift at every node (s = 40) | ratio |
|---|---|---|---|
| 0.4 | 45 | 1 | |
| 0.5 | 96 | 24 | 4.0 |
| 0.6 | 179 | 45 | 4.0 |
| 0.7 | 353 | 142 | 2.5 |
| 0.8 | 627 | 212 | 3.0 |
| 0.9 | 1,180 | 404 | 2.9 |
| 1.0 | 1,970 | 777 (107 s in the lifts against 5 s) | 2.5 |

Both trees grow by a factor of 1.7 to 2.1 per tenth of the gap from 0.5 on.
The pair-consistent bound divides the node count by 2.5 to 4 and leaves the
growth rate where it was, so it buys about one and a half tenths of the
gap at any budget, before its cost per node. At 120 markets, where a 1% step
multiplies the nodes by about 14, a factor of 3 is under half a percent of
bound.

## Branching rule and decision diagrams

`rf_tree.py` proves the same cutoffs at 40 markets with the node LP under two
branching rules: the library's (the market with the fewest groups, one child a
group) and Ryan and Foster's (two markets together or apart, on the pair whose
fractional co-membership is nearest one half).

| share of the gap | library rule, nodes | Ryan and Foster, nodes |
|---|---|---|
| 0.5 | 96 | 91 |
| 0.6 | 182 | 195 |
| 0.7 | 388 | 451 |
| 0.8 | 654 | 1,073 |
| 0.9 | 1,199 | 1,935 |
| 1.0 | 2,285 | 3,965 |

Ryan and Foster's tree grows faster.

A decision diagram whose paths are designs gives no bound above the column
LP: Karahalios and van Hoeve (Column Elimination for Capacitated Vehicle
Routing Problems, Section 5) state that the flow LP over the diagram equals
the column generation bound of the set partitioning model at termination and
is at most that before. That location was collected by a reader pass and has
not been re-checked at the page.
