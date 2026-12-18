# Why the clustering starts never beat the library's incumbent

A root-cause analysis (CLAUDE.md `/rca`; `agents/agents_tests.md`, "Root-Cause Analysis") of stage 1 of the study
pre-registered in `DOD.md`. The instruments are `kstart_rca.py`; the ladder's tests are in `test_kstart_rca.py`;
the records are in `rca/` beside this file.

## The incident

The call. `kstart.py` stage 1, one process per panel:

```
columns.solve_exact(idx, Y, Q, start=start, verbose=True, **budgets)
```

with the estimator's budgets (`config.DESIGN_*`) and the default `gap=0`, once without a start (arm B) and once with
each start (`kstart.make_start`):

- K: balanced k-means strata (`strata.balanced_kmeans`, seed 0) of at most 20 markets (`strata.split_sizes(n, 20)`)
  on the cost's rows (`strata.cost_rows(Y[idx], "ss_res")`), each stratum solved exactly by `solve_exact`, the
  union of the strata's designs;
- L: the K strata moved by Kernighan-Lin passes (`strata.kl_partition`) on the root LP's affinity
  (`strata.affinity(root.primal_members, root.primal_x, n)`), then as K;
- G: balanced k-means clusters of 2Q markets, each cluster one group;
- O: B's proved design (the positive control).

What happened. On 50 of 50 stage-1 panels the start's cost (`start_upper`) was never below the cost of the design
B's proof started from (the log line `proof from the quick design (X): ...`). Over the 50 panels, start / z*:

| arm | min | median | max |
| --- | --- | --- | --- |
| K | 1.033 | 1.869 | 3.679 |
| L | 1.000 | 1.809 | 3.587 |
| G | 1.198 | 6.140 | 15.913 |
| O | 1.000 | 1.000 | 1.000 |

B's proof started at z* on 35 panels and at most 1.098 z* on the other 15. The cell n = 60, Q = 3 has no panels:
`solve_exact` raised `MlsynthEstimationError` on every one (56,048,997 candidate groups, against the stored pool's
limit of 20,000,000), so that cell is out of the exact solver's reach.

How it was observed. Each panel in its own process (`python -I -u`), pinned to one core (`taskset`), with
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` at 1, a numba cache per lane,
an untimed solve of the same panel first (amendment 1 of `DOD.md`), and the solve's log captured by a `logging`
handler inside the process, with no pipe. Three lanes on a 4-core machine, nothing else running.

Versions. Library code: main at 22e095d3d (the study branch changes no library file). Harness: `kstart.py` as of
07052c762, unchanged through 298392f1e (stage 1); `kstart_rca.py` from 01270edc1 to a3c381a5b (the RCA). Python 3.13.18, numpy 2.5.3, scipy 1.18.1, numba 0.68.1, highspy 1.16.1;
Intel Xeon at 2.30 GHz, 4 CPUs.

The data. The generators of `DOD.md`: `rw` and `ar1` (`make_seasonal_sales_panel`, T = 60, the first 42 periods),
`planted` (`strata_planted.panel(n, seed, 0.25, 1.0)`, 52 periods), `geolift` (n of the 40 GeoLift markets and a
60-day window drawn from the seed). The panels, per cell:

| cell | panels |
| --- | --- |
| 24, Q = 2 and 3; 40, Q = 2 and 3 | rw:0, ar1:0, planted:0, geolift:0, rw:1, ar1:1, planted:1, geolift:1, rw:2, ar1:2 |
| 60, Q = 2 | rw:0, ar1:0, planted:0, rw:1, ar1:1, planted:1, rw:2, ar1:2, planted:2, rw:3 |

The expectation. The study's hypothesis, not an oracle: a balanced-clustering start gives a good incumbent sooner.
The smoke signal of `DOD.md` is a K, L or G start below B's incumbent at the proof's start on some panel.

## The incident in small

rw, 24 markets, Q = 2, seed 0. B's quick search ends at the optimum, 4.5336. K's start costs 14.678, 3.24 times
it. The incumbent choice keeps the quick design, and the solve with K's start is the solve without one: the same
design, nodes and work. `test_rung_0_the_incident_small`.

## The chain

```
beats B (start cost < B's proof start)
  <- does the start take part        the incumbent choice, columns._incumbent over [start, window, quick]
  <- B's bar                         quick search (cover) -> POPMUSIC on its design -> the proof's start
  <- the start's cost                the sum over strata of each stratum's exact optimum
  <- the strata                      k-means (K), KL on the LP's affinity (L), clusters as groups (G); size 20
  <- the rows and the cost           strata.cost_rows; which groups the cost makes cheap
```

## Link 0: the metric

| # | Candidate | Result | Evidence |
| --- | --- | --- | --- |
| 0a | start and bar priced on different scales | cleared | O, given B's proved design, reads start / z* = 1.000000 on 50 of 50; K's start priced from the pool's `cost` equals the strata solves' sum to 4.4e-16, relative |
| 0b | B's proof start read from the wrong log line | cleared | an independent solve (`b_trace`) gives the same optimum on 50 of 50 within 1e-9; the proof start equals z* on 35 |
| 0c | a tie counted as a miss | by design | L ties the optimum on 3 panels where B's proof also starts at it; `_incumbent` keeps the earlier design on a tie and the start is listed first, so L's start is taken, and the proof's tree is B's: a tie changes nothing |

## Link 1: does the start take part

| # | Candidate | Result | Evidence |
| --- | --- | --- | --- |
| 1a | the start is discarded at the incumbent choice | this is what happens | K's start is taken on 0 of 50 panels, G's on 0, L's on 3 (the ties); the proof's tree (`search_nodes`, `search_work`, `proof_work`) is B's on 50 of 50 for K, L and G |

So each arm's time is B's time plus its build, and the build is all the stage-1 T ratios measured:

| cell | B's solve, median s | K build / B | L build and shared pool and LP / B | G build / B |
| --- | --- | --- | --- | --- |
| 24, Q = 2 | 0.029 | 0.58 | 1.16 | 0.18 |
| 24, Q = 3 | 0.149 | 0.18 | 0.93 | 0.03 |
| 40, Q = 2 | 0.230 | 0.19 | 0.43 | 0.05 |
| 40, Q = 3 | 3.690 | 0.03 | 0.79 | 0.00 |
| 60, Q = 2 | 3.655 | 0.02 | 0.10 | 0.01 |

The arms whose solve is B's read the same T ratio as B2, B's own solve repeated at the end of the process: at 24
markets, Q = 3, G reads 0.940 and B2 0.939. That is the order effect `DOD.md` records, not the start.

The invariant, over small panels and random starts: `test_rung_3_a_start_above_the_quick_design_changes_nothing`.

## Link 2: B's bar (cause 1)

| cell | panels | quick / z*, median (max) | quick at z* | proof start at z* | POPMUSIC improved | proof start / z*, max |
| --- | --- | --- | --- | --- | --- | --- |
| 24, Q = 2 | 10 | 1.0000 (1.0000) | 10 | 10 | 0 | 1.0000 |
| 24, Q = 3 | 10 | 1.0000 (1.0000) | 10 | 10 | 0 | 1.0000 |
| 40, Q = 2 | 10 | 1.0582 (1.3583) | 2 | 4 | 5 | 1.0574 |
| 40, Q = 3 | 10 | 1.0013 (1.0978) | 4 | 4 | 1 | 1.0978 |
| 60, Q = 2 | 10 | 1.0713 (1.1623) | 0 | 7 | 10 | 1.0115 |

| # | Candidate | Result | Evidence |
| --- | --- | --- | --- |
| 2a | the quick search alone reaches the optimum | holds at 24 markets | 20 of 20 panels |
| 2b | POPMUSIC closes most of the rest | holds at 40 and 60 | 40, Q = 2: 5 improved, 4 to z*; 60, Q = 2: 10 improved, 7 to z* |
| 2c | the proof starts far from the optimum, leaving room | fails | at most 1.098 z* (40, Q = 3), 1.057 (40, Q = 2), 1.012 (60, Q = 2) |

## Link 3: the start's cost (cause 2)

The strata of 20 against the optimum, on the 50 panels:

| cell | the optimum's group sizes | SIM | K kept | L kept | random kept | K penalty | L penalty | random penalty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24, Q = 2 | 4: 100% | 0.939 | 0.167 | 0.333 | 0.000 | 2.207 | 1.863 | 2.153 |
| 24, Q = 3 | 6: 100% | 0.984 | 0.000 | 0.250 | 0.000 | 2.151 | 2.059 | 2.642 |
| 40, Q = 2 | 4: 100% | 0.823 | 0.200 | 0.450 | 0.100 | 1.645 | 1.637 | 1.943 |
| 40, Q = 3 | 4: 3%, 5: 23%, 6: 74% | 0.963 | 0.000 | 0.214 | 0.000 | 1.930 | 2.066 | 2.314 |
| 60, Q = 2 | 4: 100% | 0.900 | 0.067 | 0.300 | 0.000 | 1.837 | 2.045 | 2.490 |

Medians over the cell. SIM is the mean squared distance between two markets of one of the optimum's groups over the
mean over all pairs of markets, on the cost's rows: near 0 the groups are tight clusters, near 1 their markets are
as far apart as markets drawn at random. Kept is the share of the optimum's groups whose markets share a stratum.
The penalty is the strata's design over the optimum. Random strata have the same sizes, three draws per panel.

| # | Candidate | Result | Evidence |
| --- | --- | --- | --- |
| 3a | the harness prices the start wrongly | cleared | the pool cross-check above, 4.4e-16 |
| 3b | a stratum's solve stops short of its optimum | cleared | every stratum solve returned `optimal` |
| 3c | the strata are too small | fails as an explanation | the size dial below: the penalty falls to 1 only when one stratum is the whole arm |
| 3d | the rows are a poor feature | partly | random strata pay 1.94 to 2.64 against K's 1.65 to 2.21; L, built from the root LP (the cost's own relaxation), pays 1.64 to 2.07; none of the three keeps most of the optimum |
| 3e | the optimum's groups are not local | holds | SIM 0.82 to 0.98; K keeps 0 to 20% of the optimum's groups, L 21 to 45%, random 0 to 10% |
| 3f | each cut is dear | holds | the cuts table below |
| 3g | the panels have no clusters to find | fails as an explanation | the planted dial below |
| 3h | the control: pairs only (Q = 1) | holds | the control table below |

The size dial (rw, 40 markets, seeds 0 to 3; sizes 20, 24 and 30 all split 40 markets into two strata of 20):

| Q | stratum size | K kept | L kept | random kept | K penalty | L penalty | random penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 8 | 0.05 | 0.20 | 0.00 | 5.29 | 3.80 | 10.19 |
| 2 | 12 | 0.05 | 0.25 | 0.00 | 4.36 | 5.70 | 7.46 |
| 2 | 16 | 0.10 | 0.35 | 0.00 | 4.32 | 4.52 | 4.72 |
| 2 | 20 to 30 | 0.15 | 0.25 | 0.10 | 1.72 | 1.65 | 2.01 |
| 2 | 40 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | 8 | 0.00 | 0.07 | 0.00 | 10.85 | 16.91 | 18.55 |
| 3 | 12 | 0.00 | 0.07 | 0.00 | 4.35 | 4.92 | 7.28 |
| 3 | 16 | 0.00 | 0.07 | 0.00 | 4.64 | 5.30 | 5.02 |
| 3 | 20 to 30 | 0.00 | 0.14 | 0.00 | 2.05 | 2.07 | 2.39 |
| 3 | 40 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

What the strata cut from the pool (`cuts`; rw, ar1 and geolift, seeds 0 and 1, strata of 20):

| cell | groups | share of all groups inside a stratum | share of the optimum's groups inside, median (range) | cheapest group inside its stratum over cheapest overall, per market, median (range over panels) | the optimum's groups' cost rank, median share of all groups |
| --- | --- | --- | --- | --- | --- |
| 24, Q = 2 | 12,926 | 0.121 | 0.167 (0.00 to 0.17) | 1.35 (1.15 to 2.11) | 0.85% |
| 40, Q = 2 | 102,050 | 0.121 | 0.150 (0.00 to 0.40) | 1.28 (1.10 to 1.61) | 0.094% |
| 40, Q = 3 | 4,598,438 | 0.026 | 0.071 (0.00 to 0.14) | 1.52 (1.25 to 1.71) | 0.018% |

The optimum's groups lie inside a stratum at about the rate any group does: k-means placement carries little of
which groups the optimum uses. The optimum's groups are among the cheapest in the pool (on rw and ar1 the median
rank is within the cheapest 0.004% to 0.96%; on geolift 0.67% to 7.1%), so a group lost to a cut is replaced by a
dearer one, and a market kept in its stratum pays a median 1.28 to 1.52 times its cheapest group.

The planted dial (`strata_planted`, 24 markets, Q = 2, strata of 12, sigma 1, seeds 0 to 5; s is the spread of
the planted groups' markets):

| s | SIM of the planted groups | SIM of the optimum | K kept, planted groups | K kept, the optimum's groups | K penalty | random penalty | quick search at z* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.217 | 0.789 | 1.000 | 0.500 | 1.038 | 1.593 | 6 of 6 |
| 0.1 | 0.235 | 0.839 | 1.000 | 0.333 | 1.055 | 1.554 | 6 of 6 |
| 0.25 | 0.303 | 0.837 | 1.000 | 0.333 | 1.087 | 1.506 | 6 of 6 |
| 0.5 | 0.455 | 0.765 | 0.500 | 0.333 | 1.139 | 1.458 | 6 of 6 |
| 1 | 0.772 | 0.865 | 0.333 | 0.250 | 1.482 | 1.693 | 6 of 6 |
| 2 | 1.080 | 1.080 | 0.000 | 0.000 | 2.116 | 2.916 | 6 of 6 |

With clusters planted, k-means finds them and the strata's design is within 4 to 9% of the optimum. The optimum
itself is a different, non-local design (SIM 0.79 at s = 0), and the quick search reaches it on every panel, so even
here no start beats B.

The control (Q = 1, pairs only; 40 markets, rw, ar1 and geolift, seeds 0 to 3, strata of 20):

| gen | SIM | K kept | L kept | random kept | K penalty | L penalty | random penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rw | 0.06 to 0.18 | 0.90 | 0.90 to 1.00 | 0.50 to 0.70 | 1.006 to 1.028 | 1.000 to 1.015 | 1.23 to 2.14 |
| ar1 | 0.10 to 0.17 | 0.90 | 0.90 to 1.00 | 0.40 to 0.60 | 1.006 to 1.227 | 1.000 to 1.007 | 1.21 to 1.99 |
| geolift | 0.17 to 0.21 | 0.90 to 1.00 | 0.90 to 1.00 | 0.40 to 0.60 | 1.000 to 1.047 | 1.000 to 1.022 | 1.20 to 2.29 |

At 24 markets the same contrast is `test_rung_2_pairs_are_local_and_larger_groups_are_not`: at Q = 1, kept 0.83 to
1.00, SIM 0.15 to 0.26, penalty 1.00 to 1.20; at Q = 2, kept 0 to 0.17, SIM 0.91 to 1.12, penalty 1.88 to 3.24.
(At Q = 1 the estimator pairs markets with the blossom matcher, `matching.py`, so this is a control for the
mechanism, not a case where a start is used.)

The mechanism. A pair's cost is the squared distance between the two markets' rows of `strata.cost_rows` (that
module's docstring), so at Q = 1 the cheapest pairs are the closest markets and k-means on those rows keeps them.
At Q of 2 or more a group's cost is the level-removed residual sum of squares of a signed combination
r = sum_p c_p A_p of its members' rows (`columns._traj`). A group of four split two against two is cheap when two
differences between its markets cancel, wherever the four markets lie, and there are far more groups of four than
pairs (C(n, 4) against C(n, 2), each group with three ways to split two against two). The optimum is built from the largest groups allowed (100% groups of 4 at
Q = 2), their markets are about as far apart as random markets, and strata built on distances cut them.

## The causes, counted

Cause 1 (a condition, not a root): B's incumbent at the proof's start is the optimum on 35 of 50 panels and within
9.8% of it on the other 15. No start can beat an optimum, so 35 panels are out of reach of any start.

Cause 2 (the root): the strata starts cost 1.03 to 3.68 times the optimum (K), because at Q of 2 or more the
optimum's groups are not local in the rows the strata are built on, and every group a stratum cuts is replaced by
a dearer one inside a stratum. On the 15 panels with room, the closest strata start missed B's proof start by 2.8%
(planted, 40 markets, Q = 2, seed 0: 1.056 z* against 1.028), the next by 12% and 27%.

The decomposition. Per panel, log(start / B's proof start) = log(start / z*) - log(B's proof start / z*). Summed
over the 50 panels:

| arm | log(start / B's proof start) | log(start / z*) | log(B's proof start / z*) | B's slack as a share of the start's distance |
| --- | --- | --- | --- | --- |
| K | 30.225 | 30.597 | 0.372 | 1.2% |
| L | 27.830 | 28.201 | 0.372 | 1.3% |
| G | 76.910 | 77.282 | 0.372 | 0.5% |
| best of K, L, G | 24.958 | 25.330 | 0.372 | 1.5% |

The miss is the starts' own distance from the optimum; B's slack, which works in the starts' favour, offsets 0.5 to
1.5% of it.

The counterfactuals, as counts of panels on which a start beats the bar:

| | panels |
| --- | --- |
| both causes (as measured) | 0 of 50 |
| without cause 1: the bar is the quick search's design (POPMUSIC off) | 0 of 50 (3 ties) |
| without cause 2: a start at the optimum (arm O) | 15 of 50 |
| without either | 24 of 50 |

## Confirmation

Cause 2. Would the failure have occurred without it? No: a start at the optimum beats B's proof start on 15 panels.
Will it recur if it is corrected and nothing else changes? No: a start inside B's slack beats it on those 15.

Cause 1. Would the failure have occurred without it? Yes: with the bar at the quick search's design, the strata
beat 0 of 50. So cause 1 does not explain the zero. It bounds what any start can gain, which is the next section.

The bottom is a premise nobody asserted before the arms were built: that cheap groups are made of similar markets.
It holds at Q = 1, by the construction of `cost_rows`, and fails at Q of 2 or more. The Q = 1 control is that
assertion, and it is now a test.

## What any start could save

A start at the optimum (arm O), T over B's T, median and 95% bootstrap interval on the log scale:

| cell | O / B | interval |
| --- | --- | --- |
| 24, Q = 2 | 0.968 | 0.888 to 1.016 |
| 24, Q = 3 | 0.904 | 0.862 to 1.033 |
| 40, Q = 2 | 0.845 | 0.791 to 0.961 |
| 40, Q = 3 | 0.984 | 0.910 to 1.097 |
| 60, Q = 2 | 0.510 | 0.378 to 0.804 |

Where B's proof starts at the optimum only after POPMUSIC, O's proof work is B's to the unit; the saving is
POPMUSIC's (ar1, 60 markets, Q = 2, seed 1: POPMUSIC's work 123.5 million against 3.9 million). So the time a start
can save is the quick search's and POPMUSIC's, it grows with n (3%, 15%, 49% at 24, 40 and 60 markets, Q = 2), and
a start saves it only if it lands below the quick search's design: 1.071 z* at the median at 60 markets, Q = 2.

## Blast radius

Downstream: none in the solve. A start that loses the incumbent choice leaves the solve unchanged (link 1), so
the arms cost only their build.

Sideways: `pipeline._design_on_automatic_strata`, the path for an arm too large for the exact solver, builds the
same strata as its first step (balanced k-means on `cost_rows`; Kernighan-Lin on the LP's affinity when it has
one). Cause 2 says that first design pays the same penalty, 1.6 to 2.2 times the optimum at strata of 20 on these
panels, before its exact re-solves of pairs of strata (`strata.resolve_pairs`) and its neighbourhood sweeps
(`strata.resolve_neighbourhoods`). Its docstring's twin test (random strata of the same sizes end within 1 to 3
points of the k-means strata after the re-solves; PANGEO_ROADMAP.md, phase 4b) agrees: the placement of the strata
carries little, and the re-solves carry the design. That path claims no certificate, so nothing there is wrong; its
quality rests on the re-solves, which this RCA did not measure.

## The tests and mutants

| Rung | Test | What it pins |
| --- | --- | --- |
| 0 | `test_rung_0_the_incident_small` | the incident at 24 markets |
| 2 | `test_rung_2_pairs_are_local_and_larger_groups_are_not` | the control: locality holds for pairs and fails for groups of four |
| 3 | `test_rung_3_a_start_above_the_quick_design_changes_nothing` | the property: a start above the quick design changes nothing, over small panels and random starts |
| 5 | 12 mutants on `kstart_rca.py` (`tools/mutation/targets.toml`, `supergeo-kstart-rca`), all killed | each instrument the ladder rests on: kept share, SIM, the strata cost, the stage parser, the market positions, the random placebo, the pool cross-check, the inside mask, the cheapest-group ratio, the cost ranks |

The library's incumbent choice, which rung 3 relies on, carries its own mutants on `columns.py`:
`pangeo-second-search-incumbent` (the dearer design kept; a tie taking the later design), `pangeo-first-window`
(the window design ignored) and `pangeo-strata-seed-columns` (the start design ignored).

## The records

In `rca/`, one JSON line per panel. Each can be rebuilt from the branch with `<root>` the repository:

```
python -I -u kstart_rca.py <root> panels <n> <Q> <the cell's panels above> panels.jsonl     # the 50 panels
python -I -u kstart_rca.py <root> dial_s 24 2 0,0.1,0.25,0.5,1,2 6 1.0 dial_s.jsonl
python -I -u kstart_rca.py <root> dial_size 40 2 rw 4 8,12,16,20,24,30,40 dial_size.jsonl
python -I -u kstart_rca.py <root> dial_size 40 3 rw 4 8,12,16,20,24,30,40 dial_size.jsonl
python -I -u kstart_rca.py <root> panels 40 1 rw:0,rw:1,rw:2,rw:3 q1.jsonl                      # and ar1, geolift
python -I -u kstart_rca.py <root> cuts <n> <Q> rw:0,rw:1,ar1:0,ar1:1,geolift:0,geolift:1 cuts.jsonl  # (24, 2), (40, 2), (40, 3)
```

and stage 1 (`stage1/`) with `python -I -u kstart.py <root> <gen> <n> <Q> <seed> 1 <out.jsonl>` per panel, under
the conditions of "How it was observed".
