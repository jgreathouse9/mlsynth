## Related Links

- Follows jgreathouse9/mlsynth#1377 (the engine, `mlsynth/utils/solvers/cover_simplex.py`). This is step 2 of the build order agreed there: the root LP, stored and streamed, onto it.
- Docs: `docs/pangeo.rst` (the Bound step and the `verbose` paragraph).
- Reference the timing is against: `scipy.optimize.linprog(method="highs")`, the master this replaces (scipy 1.18.1, HiGHS 1.12.0).

## What

- `columns.root_lp` (the stored pool) and `streamed.stream_root` (past the column limit) keep one `CoverLP` for the whole column generation. A round adds its entering groups to the LP as it stands and the primal iteration continues from the basis the last round ended at.
- The streamed root scores each group once. Before, every group listed so far was scored again each round to rebuild the master.
- `root_lp` takes `verbose`. With it the LP logs one INFO line an iteration and the column generation one a round; `solve_exact(verbose=True)` passes it on. Nothing is emitted by default.
- A status other than `optimal` raises `MlsynthEstimationError` naming the status.
- Without numba the `scipy` master solves each round as before (`columns._master` stays; the count split's tail LP and the clique LP still use `_linprog`, steps 3 and 4).
- Ten tests held HiGHS's choice of optimal vertex. They are restated (see How).

## Why

- A verbose log with a line for every LP iteration needs a solver whose iterations are ours to log. HiGHS through scipy returns only the result.
- Each round's master was rebuilt and solved from nothing. Invariant 12 (compute once): the LP of round r + 1 is the LP of round r with columns added, and its last basis is primal feasible for it.
- Invariant 11: the reference is the scipy master, and the LP now takes about a tenth of its time.

## How

- The first solve starts from the slack basis by the dual iteration. Added columns keep the point feasible, so every later solve is the primal iteration alone (asserted: no later solve has a dual iteration).
- The columns enter the LP in pool-row order within a batch; the returned point and `master_columns` are listed by pool row, as the scipy master listed them, so the cut root and the strata read the same layout.
- Tried and not shipped: starting the LP from the seed design's basis (primal feasible, no dual phase). It ends at another vertex, and on GeoLift window 6 (32 markets, Q = 2) the solve took 44 times the work. The cause is not the proof: under that vertex the first start window already holds a design, so the start skips its cut rerank, the quick search ends 8.2% above the optimum instead of 3.7%, and POPMUSIC's two 24-market subproblem trees then place 635,452 and 57,496 nodes and find nothing (398M visits against 8.4M). A crossover confirmed it: the cost follows the start design, not the multipliers. The root starts from the slack basis.
- Another solver stops at another optimal vertex. At n = 2Qk markets the cover rows imply the count row (the group sizes sum to n and none passes 2Q, so the weights sum to at least k), so the count multiplier is any value on a segment of optimal roots: pi - d/(2Q), sigma + d. HiGHS returned sigma > 0 on 68 of 108 such arms, the engine on 2. The bound does not depend on it. The count split's gate does (`k_side` needs L + sigma above the cutoff), and so do the start heuristics, which read the multipliers and the primal point.
- Tried and not shipped: a closed-form bound for the k + 1 side from that segment (theta = the least rc/(2Q - |g|) over the short survivors; base = L + sigma + theta (2Q(k + 1) - n)). It is valid and moves 14 to 18 of the 108 arms from `no_gain` to `k_side`, for 0.2 to 0.7% less work and more seconds (13.01 s against 12.17 s on the engine's root). Recorded here as a negative result.
- The restated tests:
  - `test_pangeo_count_split.py`: the gate's fixtures SIGMA and OPEN are read at the far end of the segment through a helper, `_count_end`, that moves a root there and re-evaluates the bound with `lagrangian_bound`. OPEN moves from seed 0 to seed 4, where L + sigma stays under the cutoff at that end. The proof-equality test runs at both ends.
  - `test_pangeo_root_pricing.py`: the by-hand numpy loop solves its masters with scipy, so it is compared with the root on the scipy path (`_NUMBA` False), bit for bit as before. The engine path has its own check: each round's batch against `_price_numpy` at the multipliers the engine returned.
  - `test_pangeo_strata_split.py`: the twin panel moves from seed 3 to seed 14. The strata read the root's primal point; seed 3's neighbourhoods move only under HiGHS's vertex, seed 14's move under both (456.95 to 391.02, three moves).

## Verification

Cross-validation against the reference implementation, and timing against it (invariant 11). No estimator's numbers change: the optimum of every arm measured is the same design at the same cost.

- LP value: equal to scipy's LP over every group (presolve off) to 1e-9 relative, on fixed arms and over a `hypothesis` domain (n 4 to 12, Q 1 to 3, every admissible count).
- Bound: at or below the brute-force optimum, at or below the LP value, and within 1e-7 of the scipy LP's value.
- Point: covers each market once, holds at least k groups, costs the LP value, listed by pool row.
- Stored and streamed roots agree with each other on value and bound (property).
- The 98-column master on which HiGHS's presolve returns "Solve error" is solved to the same optimum.

Timing, one process, one thread, pinned to a core, nothing else running; paired by switching the master inside the process:

| Stored root (n:factor:Q) | groups | scipy master ms | engine ms | LP ratio | column generation ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20:rw:2 | 6,175 | 5.2 | 0.4 | 0.077 | 0.155 |
| 32:rw:2 | 41,416 | 35.7 | 2.8 | 0.078 | 0.156 |
| 40:rw:2 | 102,050 | 37.3 | 4.9 | 0.131 | 0.279 |
| 60:rw:2 | 523,625 | 103.1 | 11.0 | 0.107 | 0.278 |
| 60:ar1:2 | 523,625 | 50.4 | 7.1 | 0.141 | 0.400 |
| 24:rw:3 | 190,026 | 20.2 | 1.9 | 0.094 | 0.360 |
| 32:rw:3 | 1,148,984 | 49.7 | 5.2 | 0.105 | 0.649 |
| 36:rw:3 | 2,391,459 | 59.7 | 5.4 | 0.090 | 0.754 |
| 40:rw:3 | 4,598,438 | 122.3 | 10.9 | 0.089 | 0.822 |

The pricing passes are the same code in both columns, and on the large pools they are most of the root's time.

- Streamed root, sixteen arms (52 and 60 markets, Q = 3, seeds 0 to 3, two factor models): 18.25 s against 19.79 s (0.922). The LP: 0.235 s against 1.987 s. Slower on 2 of 16, both because the engine's multipliers took more pricing rounds (11 against 8, 9 against 8); a streamed pricing round is a pass over every group.
- `solve_exact` on twelve stored arms, four paired passes, order alternating: 18.79 s against 18.87 s (0.996); total work 1.0015; the same design on all twelve. Single arms move by a few percent both ways with the vertex (work 0.952 to 1.031), and the per-pass totals range from 0.890 to 1.048, so the claim is that the solve is level, not faster.
- Count-row arms (n = 2Qk; 108 arms, n 18 to 40, Q 2 and 3, 12 seeds): every optimum the same; total visits 0.993 of those under the scipy root.

First call on a machine (an empty numba cache), 28 markets, Q = 2, a fresh cache directory per process, two repetitions, same conditions:

| Call | scipy master | engine |
| --- | ---: | ---: |
| first `root_lp`, empty cache | 2.5, 2.6 s | 13.2, 14.2 s |
| first `solve_exact`, empty cache | 15.9, 17.2 s | 27.8, 28.0 s |
| first `root_lp` in a new process, cache on disk | 29 ms | 32 ms |
| first `solve_exact` in a new process, cache on disk | 0.23 s | 0.23 s |
| second `root_lp` in the process | 12 to 18 ms | 2.3 to 2.7 ms |
| second `solve_exact` in the process | 58 ms | 46 ms |

The engine's kernels compile once a machine and add 11 to 12 s to that one run; they are cached on disk after it. This is a cost the change adds. Cutting it (a Python-level driver in place of the compiled one, fewer small kernels) is engine work on its own branch, and the order of landing can put it ahead of this one.

Suites on this build: every `mlsynth/tests/test_pangeo*.py`, 3,923 passed and 14 skipped; the 62 other files that reach PANGEO or the engine (the supergeo studies, `test_cover_simplex.py`, `tools/tests`), 2,100 passed; two of those, the commit guard's tests, passed on a second run, the first having been made while a mutation run was alive on the machine, which is what the guard refuses. Every line the change adds to `columns.py` and `streamed.py` is run by the root's tests.

## Scope checks

A change to PANGEO's helpers (`pangeo_helpers/columns.py`, `pangeo_helpers/streamed.py`), their tests and `docs/pangeo.rst`. No config field, result field or estimator signature changes. The pinned timing benchmark against the reference is a benchmark case and goes on its own branch.

## Test Steps

```bash
python -m pytest mlsynth/tests/test_pangeo_root_engine.py -q -p no:cacheprovider
```

```bash
python -m pytest mlsynth/tests/test_pangeo_count_split.py mlsynth/tests/test_pangeo_root_pricing.py mlsynth/tests/test_pangeo_strata_split.py -q -p no:cacheprovider
```

```bash
python tools/mutation/run_mutants.py --target pangeo-root-own-lp
```

```bash
python tools/mutation/run_mutants.py --target pangeo-streamed-root-own-lp
```

`pangeo-root-own-lp`: 15 of 15 killed. `pangeo-streamed-root-own-lp`: 11 of 11 killed.

One kill was weak on the first run and is recorded: `a-batch-is-not-marked-as-in-the-lp` (the last entering group is added to the LP and not marked as in it) passed every engine test and died only in the no-numba test, by the target's 900 s timeout, because the scipy master never holds the unmarked group and the column generation does not end. Under the engine the group is in the LP and prices at zero, so the one thing the defect changes is the group count on the round's log line. The log tests now read each round line's arguments (the round, the groups the LP held, the groups entering) against the batches the LP was given, and the mutant dies there in the time one test file takes. A streamed counterpart, `the-streamed-rounds-forget-their-groups`, was added and is killed by the one-LP test's count.

## Other Notes

- Next in the build order: the cut master (step 3), then the tail and clique LPs started from the root's basis (step 4).
- `scipy.optimize.linprog` stays in `columns.py` for the no-numba path and for the two LPs of steps 3 and 4.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01LT3vkAke8tFp1LGfLnNaoU
