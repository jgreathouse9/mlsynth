# The exact path at the estimator's default budgets, on main

`defaults.py <markets> <Q> <seed> [threads]` runs `columns.solve_exact` on a
seasonal simulated arm (42 design periods of 60) at the estimator's default
node and work limits, with `verbose=True`, and prints a `RESULT` line.
`NOISE=<L>` in the environment passes `noise_block=L`. Each library's thread
count is set to one unless the environment says otherwise; `threads` is
`search_threads`. The logs in `logs/` are the runs below with the progress
lines removed.

Main at `781fcd5`, a four-core machine. The three serial runs without the
noise stop ran side by side, as did the three with it; the threaded run had
the machine to itself.

| arm | threads | noise_block | status | design | bound | gap, % of design | nodes | seconds |
|---|---|---|---|---|---|---|---|---|
| 40 markets, Q = 3 | serial | | optimal | 1.343221 | | | 304,363 | 29.1 |
| 80 markets, Q = 2 | serial | | optimal | 6.260568 | | | 1,113,745 | 79.8 |
| 120 markets, Q = 2 | serial | | certified_gap | 9.068801 | 8.605729 | 5.11 | 3,907,360 | 454.2 |
| 120 markets, Q = 2 | 4 | | certified_gap | 9.031512 | 8.605729 | 4.71 | 3,258,939 | 257.0 |
| 80 markets, Q = 2 | serial | 1 | optimal within the noise gap | 6.260568 | 4.914070 | 21.51 | 969,538 | 83.4 |
| 120 markets, Q = 2 | serial | 1 | optimal within the noise gap | 9.446918 | 8.173687 | 13.48 | 852,483 | 97.5 |
| 120 markets, Q = 2 | serial | 6 | optimal within the noise gap | 9.446918 | 6.966391 | 26.26 | 852,483 | 92.4 |

## Readings

1. The serial and the threaded tree return different designs at 120 markets
   (9.068801 and 9.031512) from the same start and the same certified bound.
   The rounds visit the tree in another order and both stop on the node
   limit. The threaded proof placed 1,583,398 nodes in 63 s where the serial
   one placed 2,125,914 in 222 s.
2. With `noise_block` the 120-market solve ends at the root. The estimate is
   0.637 with blocks of one week (absolute gap 1.273) and 1.240 with blocks
   of six (2.481). POPMUSIC's design, 9.446918, is 1.141 above the root bound
   8.306326, inside both gaps, so the proof places no node. The 97 s are the
   scoring (about 10 s), the root LP (about 10 s) and POPMUSIC, which runs to
   its work limit before the noise is estimated.
3. The stopped design is 4.2% dearer than the default solve's (9.446918
   against 9.068801). The difference, 0.378, is under one standard error of
   the cost difference between designs that far apart (0.48 to 0.52, measured
   on this arm in the comment of 2026-12-12 on issue 1322).
4. At 80 markets the stop saves nothing: POPMUSIC already holds the optimum
   and the proof it skips took 10.9 s in the run without the stop. The solve's time there is
   POPMUSIC's.
5. With the stop on, the bound reported is the design less the noise gap
   (8.173687 and 6.966391 at 120 markets), which is below the root LP bound
   the same solve printed (8.306326). The report could carry the larger of
   the two.

## Limits

One seed an arm, one machine, and runs that shared the machine: the serial
120-market solve took 409.6 s alone in another session's measurement, so the
serial and threaded times above are not a clean ratio.
