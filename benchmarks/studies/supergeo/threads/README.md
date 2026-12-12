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
