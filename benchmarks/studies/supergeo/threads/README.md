# The proof on threads, and the tree start at 90 markets

Seasonal Q = 2 arms, 4 cores. The volume tree is compiled with the GIL
released, so Python threads run several trees at once.

## The tree start at 90 markets (not shipped)

`tree_start_run.py <markets> <seed> <on|off>` on branch
`claude/pangeo-tree-start` (local): after the start design, the volume tree
with no incumbent over the 200 n groups of least reduced cost, 200,000 nodes;
POPMUSIC and the proof start from the cheaper design. Estimator's default
budgets, one thread.

| seed | result, both orders | off, s | on, s | after POPMUSIC, off | after POPMUSIC, on | proof nodes, off | proof nodes, on |
|---|---|---|---|---|---|---|---|
| 0 | 6.885385 proved | 535 | 540 | 7.350825 | 6.916447 | 3,980,461 | 3,755,785 |
| 1 | 3.735048 proved | 256 | 289 | 3.866090 | 3.875588 | 1,442,578 | 1,375,447 |
| 2 | 6.126329, gap 4.48% | 724 | 756 | 6.286594 | 6.158283 | 5,000,000 (cap) | 5,000,000 (cap) |

The result is the same on every seed and the run is 5 to 33 s longer. A
start 15 times closer to the optimum (seed 0) saves 6% of the proof's nodes:
the proof's cost is set by the gap between the root bound and the optimum.

## The proof split at the root (`split.py`)

Each group holding the root's branching unit is one task: the arm less that
group's markets, searched by `vtree.search` below the best bound known when
the task starts. Tasks share a bound only when one ends.

| arm, incumbent | serial | 1 thread | 2 threads | 4 threads | largest task's share of nodes |
|---|---|---|---|---|---|
| 60 seed 0, the optimum | 73,024 nodes, 4.3 s | 1.00x | 1.90x | | 0.24 |
| 80 seed 0, the optimum | 144,211 nodes, 13.2 s | 1.01x | 2.00x | 2.81x | 0.37 |
| 80 seed 2, 2.9% above | 459,730 nodes, 33.8 s | 0.89x | 1.02x (1.25 of the nodes) | 0.97x (1.48) | 0.92 |
| 90 seed 1, 3.5% above | 1,442,613 nodes, 158 s | 1.05x | 0.55x (3.25) | 0.53x (5.58) | 0.96 |

From the optimum the split places the serial tree's nodes and scales with the
threads until the largest subtree binds. From a design above the optimum the
first subtree holds the optimum and 92 to 96% of the nodes, and the other
threads search subtrees with a bound that subtree has not yet reported: more
nodes, no gain, and at 90 markets half the serial speed.

## A queue of subtrees, re-split at a node cap (`split2.py`)

A task stopped by its cap is discarded and replaced by its children; tasks
run in the serial tree's order; the bound is shared as each task ends.

| arm, incumbent | cap | threads | nodes against serial | speed against serial | tasks |
|---|---|---|---|---|---|
| 80 seed 2, 2.9% above | 2,000 | 1 | 1.62 | 0.41x | 16,596 |
| 80 seed 2, 2.9% above | 2,000 | 4 | 1.64 | 0.85x | 17,429 |
| 80 seed 2, 2.9% above | 10,000 | 4 | 1.54 | 2.03x | 3,308 |
| 80 seed 0, the optimum | 2,000 | 4 | 1.48 | 1.21x | 4,287 |

Sharing the bound often fixes the case the root split loses (2.03x where it
gave 0.97x). The prototype pays for it in Python: each task rebuilds a pool
and restarts from the root's duals, with no covered-set table carried over,
so it places about 1.5 times the nodes and one thread runs at 0.41x.

## Reading

Threads work, and the two requirements are measured: subtrees must see an
improved bound while they run, not when they end, and a subtree must start
inside the compiled tree (the path fixed, the parent's multipliers kept), not
from a rebuilt pool. An implementation with both would place close to the
serial tree's nodes; the 2.0x on 2 threads and 2.8x on 4 from the optimum are
what the root split already reaches without them.

## Deterministic rounds (`ptree.py`, `rounds_lib.py`, `rounds.py`)

The open tasks are kept in the serial tree's depth-first order. A task is a
path of groups and the candidates left at the path's end. Each round takes
the first B tasks and runs every one with the bound the round began with, for
at most `cap` nodes of its own. When the round ends the bounds are merged in
task order, and a task stopped by its cap is replaced, in place, by its
frontier: for each depth with candidates left, that path and those
candidates. A round's tasks and inputs depend on nothing a thread does, so
bound, design, nodes, rounds and tasks are the same for any thread count
(`test_rounds.py`, a property over 2 to 6 threads). The task kernel is
`vtree._tree` with the path forced, compiled from the library's source.

Corrected rules, 4 cores, against the serial `vtree.search` from the same
bound. Every run returns the serial tree's design.

| arm, bound | B | cap | nodes against serial | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|---|---|
| 80 seed 0, the optimum | 16 | 2,000 | 1.01 | | | 2.33x |
| 80 seed 2, 2.9% above | 16 | 2,000 | 1.00 | | | 2.61x |
| 80 seed 2, 2.9% above | 32 | 5,000 | 0.45 | 2.27x | 4.15x | 6.76x |
| 90 seed 1, 3.5% above | 16 | 2,000 | 0.97 | | | 2.64x |
| 90 seed 1, 3.5% above | 32 | 5,000 | 0.88 | 0.99x | 2.04x | 3.47x |
| 90 seed 1, 3.5% above | 64 | 5,000 | 0.83 | | | 3.90x |

Between 3.0 and 3.5 of the 4 threads are busy. Where the bound starts above
the optimum, wider rounds place fewer nodes than the serial tree, because a
round reaches the optimum's subtree sooner; that part of the gain is a
search-order effect and shows on one thread (2.27x at 80 markets, none at
90). From the optimum the rounds place the serial tree's nodes.

## Root cause of the wrong design

Incident. `rounds` (first version) on the seasonal 80-market Q = 2 arm,
seed 2, B = 32, cap = 5,000, 4 threads, bound 5.215931: returned 5.151180
after 354,146 nodes; the serial tree proves 5.069013 in 459,730. Commit
`fe87870`, Python 3.13.18, numpy 2.5.3, numba 0.68.1, 4 CPUs. The same code
with B = 16, cap = 2,000 returned the optimum on that arm, and on 90 markets
at both settings, so three of four configurations looked correct.

Reproduction, small. 20 markets (random-walk panel, seed 5), bound 5% above
the optimum, B = 1, cap = 5: 10.276317 for 10.200882
(`test_rounds.py::test_reproduction_...`). Over 40 seeds, 12 to 20 markets,
bounds 5% and 30% above, three (B, cap) settings, 720 runs:

| path rule | allow rule | wrong designs |
|---|---|---|
| candidates (old) | candidates (old) | 106 |
| open | candidates (old) | 98 |
| candidates (old) | open | 36 |
| open | open | 0 |

Chain. reported design <- merge of the tasks' bounds <- a task's search <-
the task as cut (path, candidates) <- the schedule (order, replacement) <-
the library's tree.

Candidates, each tested:

1. Merge keeps a worse bound. Cleared: the corrected rules return the
   optimum through the same merge.
2. The schedule drops tasks when it slices and re-inserts. Cleared, same
   evidence.
3. The covered-set table prunes against a subtree a capped task never
   finished. Cleared: with the table off every count in the table above is
   unchanged.
4. A design's bound differs by summation order. True and harmless: from the
   optimum's own bound the rounds report the same design one unit in the
   last place lower, since the groups' costs are summed along another path.
   45 of 360 runs, identical under all four rule pairs.
5. The allow rule (cause 1). A task's candidates were the groups holding
   the unit its node branched on when the task was cut. Re-run under a lower
   bound, the node's reduced-cost fixing drops more groups, the unit in the
   fewest groups can be another one, and the old rule kept only the saved
   candidates that also hold the new unit. Covers through the others were
   never searched.
6. The path rule (cause 2). The same at each forced step: the old rule
   took the path's group from the candidates of the unit branched on now,
   and dropped the whole task when the group did not hold it.
7. The node cap inside the path (fault 3, latent). With the cap checked at
   every depth, a task whose path is as long as its cap is handed back
   unchanged for ever, or dropped when the cap ends above the path's end. It
   played no part in the incident (cap 5,000, paths under 20 groups). A first
   correction that still counted the replayed nodes against the cap looped
   the same way and was caught by the cap-of-one test.

Causes: two, independent, each sufficient (rows 2 and 3 of the table), and
together they account for every wrong run (row 4). Why the unit changes:
only when the bound has moved. From a bound just below the optimum no
design is found, no node branches on another unit, and the old rules place
the corrected rules' nodes. This is why the runs from the optimum, and the
2-thread and 60-market checks, passed: the check had no power there.

The invariant nobody asserted: a task stands for the covers that extend its
path through one of its saved groups, whatever its node would branch on when
bounded again. The corrected rules take the forced group and the saved
candidates from the node's open groups.

Would it recur with the cause corrected: no wrong design in the 720 runs, in
120 property examples over panels, bounds, B, cap, threads and the table, or
on the three large arms. Absent the cause, would the failure have occurred:
an old-rules run with no node off its task's unit returns the optimum
(property, 60 examples).

Blast radius. The spike only; no library code. The timings first reported
for the rounds (2.7x to 3.6x, with 0.77 to 0.97 of the serial nodes) were
taken with the defect and are replaced by the table above: a run that loses
subtrees places fewer nodes, which read as a speedup.

The defects stay selectable (`path_rule`, `allow_rule`, `limit_rule` in
`ptree.kernel`), and each has a test that fails on it; they stand where
mutants would for library code.
