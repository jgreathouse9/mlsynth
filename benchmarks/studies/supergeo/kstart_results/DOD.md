# Balanced-clustering starts: definition of done

Written and committed before any panel was run (adopted by the author on
2026-12-18). The study script is `../kstart.py`, its summary `../kstart_summary.py`.

## The question

Does a balanced-clustering start bring PANGEO's exact solve
(`columns.solve_exact`) to a good incumbent sooner, and if it does, does the
proved design arrive sooner? The first half is the smoke test; the second is
what would ship.

## Arms

Every start goes to `solve_exact(start=...)`, so the solve keeps the cheapest
of it and its own designs. Nothing in the library changes.

| arm | start |
| --- | --- |
| B | none: the library as it stands on main |
| K | balanced k-means strata (Malinen and Franti 2014, `strata.balanced_kmeans`) of at most 20 markets (`strata.split_sizes(n, 20)`), on the cost's rows (`strata.cost_rows(..., "ss_res")`), each stratum solved exactly by `solve_exact`; the union of their designs |
| L | the K strata moved by Kernighan-Lin passes to keep the most root-LP affinity inside them (`strata.affinity` on the root LP's primal, `strata.kl_partition`), each solved exactly |
| G | balanced k-means clusters of 2Q markets (`strata.split_sizes(n, 2Q)`), each cluster one group |
| O | the design B proved, as the start: the most any start can save |

## Panels

Cells: n = 24, 40 and 60 markets at Q = 2 and Q = 3 (six cells), 40 panels a
cell, and one cell of 10 panels at n = 90, Q = 2. A panel is shared by the two
Q of its n.

| generator | panel | design window |
| --- | --- | --- |
| rw | `make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed, factor="rw")` | first 42 periods |
| ar1 | the same, `factor="ar1"` | first 42 periods |
| planted | `strata_planted.panel(n, seed, s=0.25, sigma=1.0)`: planted groups of four whose markets lie close together, the case most favourable to clustering | its 52-period design window |
| geolift | n of the 40 GeoLift markets drawn at random (all 40 at n = 40), and a random window of 60 days, both from `seed` | the 60 days |

Seeds 0 to 9 of each generator at n = 24 and 40. GeoLift has 40 markets, so at
n = 60 its ten panels go to the others: rw seeds 0 to 13, ar1 and planted 0 to
12. At n = 90 (not a multiple of four, which `strata_planted` needs): rw and ar1
seeds 0 to 4. These two substitutions were fixed before any run.

## Measurements

Single-threaded, every library's thread count 1, one process per panel pinned
to one core, three lanes on three cores, each lane with its own numba cache
kept across its panels. Each process first runs the three builders on a
24-market panel and then solves the panel itself, untimed, so every timed
solve is warm (amendment 1). Then B, then K, L, G and O in
an order rotated by the seed. In the first stage (below) B runs again last
(B2), an A/A control on the order.

The incumbent's trajectory comes from the solve's own log (`verbose=True`, its
counter lines every 0.01 s, `columns.LOG_INTERVAL`; amendment 2): every full design the log
names (the start, the quick search's incumbent, POPMUSIC's result, the proof's
incumbent, the final design), each at the time its line was written. Lines of
POPMUSIC's subproblem trees and of the certificate's cutoff rounds name no full
design and are skipped. The incumbent at time t is the cheapest design named by
t.

An arm's clock starts when its own work starts: B's and O's at the call, K's,
L's and G's when their clustering starts, so their build time (clustering and
the strata's solves) is counted. L's whole-arm pool and root LP, which the
solve computes anyway and an integrated L would reuse, are recorded as
`shared_seconds` and left out of its clock in the primary figures; a secondary
figure charges them.

Per panel and arm:

1. Start quality: the start's cost over the optimum z*, and its build seconds.
2. t_e: seconds until the incumbent's cost is within e of z*, for
   e = 5%, 2%, 1% (primary) and 0.
3. The primal integral (Berthold 2013): the integral over [0, T_B] of the
   primal gap g(t) = (z(t) - z*) / max(z(t), z*), with g = 1 before any design
   and T_B the panel's B solve time.
4. T: seconds to the proved optimum, and the proof's nodes (`search_nodes`).
5. The check: every arm proves the same optimum (objective within 1e-9
   relative, status `optimal`). A panel where any arm stops short of a proof is
   reported apart and left out of the ratios; a cell where more than 10% of the
   panels stop short is reported as not answerable at the default budgets. A
   proved optimum that differs between arms is a defect, and the study stops.

Statistics, per cell and arm: the paired ratio arm / B on each panel, its
median, a 95% bootstrap interval of the median (4,000 resamples, seed 0), and
the share of panels where the arm is faster.

## Stages and stops

Stage 1 is the first ten panels of each cell, in the order rw 0, ar1 0,
planted 0, geolift 0, rw 1, ar1 1, planted 1, geolift 1, rw 2, ar1 2 (at
n = 60: rw 0, ar1 0, planted 0, rw 1, ar1 1, planted 1, rw 2, ar1 2, planted 2,
rw 3). The study stops after stage 1 if no K, L or G start is cheaper than B's
incumbent at the moment B's proof begins on any panel, and the oracle O saves
under 10% of T (median ratio above 0.90) in every cell. Otherwise stage 2 runs
every remaining panel.

## Verdicts, per arm

- Smoke fail: in no cell is the median ratio of t_1% at most 0.90 with the
  interval's upper end below 1. A negative result; the arm goes no further.
- Smoke pass, no ship: t_1% passes in some cell, and T does not pass the ship
  rule. A negative result, recorded with the reason.
- Ship: the median ratio of T is at most 0.90, the interval's upper end below 1,
  in the cells where the start stage takes the largest share, and no cell is
  slower (no interval wholly above 1), warm and, for a candidate, on an empty
  numba cache. "The start stage takes the largest share": in B's median stage
  times for the cell, the time before the proof (scoring, root LP, quick search,
  POPMUSIC on the start) exceeds the proof's and the certificate's. Where no
  cell qualifies, the rule applies to every cell where O's median ratio of T is
  at most 0.90 (the cells where a start can matter).

## Done when

1. Every cell has every arm on every panel it reaches (all of them, or stage 1
   on a stop), and the check above passes.
2. O's saving is reported for every cell.
3. Each arm has one of the three verdicts above.
4. The results (`kstart_results/`), a table per cell and a roadmap entry
   (positive or negative) are committed on this branch.

## Amendments before any study data

1. Warm-up. The first version warmed each process on a 24-market panel. On the
   smoke panel (rw, n = 40, Q = 2, seed 0, not study data) the timed B then took
   0.80 s and B2, the same solve at the end of the process, 0.30 s: B ran first
   and paid for loading code the small panel had not reached. Each process now
   solves the panel itself once, untimed, before B.
2. Log interval. Solves on the small cells take a few tenths of a second, so
   the counter lines come every 0.01 s instead of 0.05 s.

## Prior evidence

Starting from the optimum saved a median 27% of the proof's work on the bench
arms (6% on the hardest). On the 52-market Q = 3 arm the proof took 26.9 s from
the optimum and 35.6 s from a start 5% above it. On one 40-market panel
(seasonal, rw, Q = 2) strata of 20 came in at 1.5 times the optimum and
clusters taken as groups at 7.6 times, and the library's own start was the one
the proof began from every time.

## Stage 1 outcome

Stage 1 ran on the 50 panels of the five cells the exact solver reaches (records
in `stage1/`). Every arm proved the same optimum on every panel. The cell
n = 60, Q = 3 is out of reach: the 7 panels tried each raised
`MlsynthEstimationError: PANGEO: 60 units at max_supergeo_size=3 make 56,048,997
candidate groups, more than the 20,000,000 the exact design scores`.

The stop rule's two conditions. No K, L or G start was cheaper than B's
incumbent at the start of B's proof on any panel (0 of 50). O's median ratio of
T is at most 0.90 in two cells (0.845 at n = 40, Q = 2; 0.510 at n = 60,
Q = 2), so the oracle condition fails and the rule does not stop the study. On
stage 1's panels K, L and G are each a smoke fail.

At the author's request the study paused after stage 1 for a root-cause
analysis of the zero (`RCA.md`). On its evidence the author stopped the study
after stage 1: a decision made after the data, not by the rule above. The RCA
found that each K, L and G start loses the incumbent choice to the quick
search's design on every panel, so the solve with it is B's solve and stage 2
would measure only the time to build the start. Per cell tables:
`stage1/REPORT.md`.

Done, as the study stopped: every arm ran on every stage-1 panel the exact
solver reaches; O's saving is reported per cell; K, L and G are each a smoke
fail; the results and a roadmap entry (PANGEO_ROADMAP.md, phase 3c, item 3)
are on this branch.
