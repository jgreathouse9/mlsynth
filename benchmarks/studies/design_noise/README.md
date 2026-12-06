# The resolution of SYNDES's and MAREX's design costs

PANGEO stops its exact design search once the gap is under two noises
(`mlsynth/utils/pangeo_helpers/noise.py`, phase 5g item 2 of
`benchmarks/studies/supergeo/PANGEO_ROADMAP.md`). The noise is how far the
difference between two designs' costs moves when the estimation window
changes, so two designs closer than two noises are designs the window cannot
tell apart. On PANGEO's slow GeoLift solves the search spent its nodes on that
proof, and the stop took them from 258 s to 39 s.

Phase 5g item 3 asks the same of the other exact backends, before building the
rule into them: where each one's slow solves spend their time, on a weak bound
or on proving an optimum against designs inside the noise. The backends are
SYNDES's two-way branch and bound (`syndes_helpers/branch.py`), its per-unit
branch and bound (`syndes_helpers/per_unit_exact.py`), and MAREX's branch and
bound for the standard design (`marex_helpers/branch.py`).

This is a study, not a benchmark case. Nothing here is pinned, and the timings
are machine-dependent.

## Answer

| backend | where a slow solve's time goes | the stop on the slow solves | designs above the optimum |
| --- | --- | --- | --- |
| SYNDES two-way | near-ties: on 6 of 8 panels the root bound is already within two noises | 11.7-42.7 s to 3.2-8.6 s | 0 to 0.32% |
| SYNDES per-unit | a weak bound and near-ties: the closest neighbours sit at z under 0.3, and the stop still branches | 9.9-37.1 s to 4.3-8.9 s | 0 to 0.91% |
| MAREX | near-ties on GeoLift and Walmart M8; Walmart M6's optimum is resolved, but its noise is as large as the step to its nearest neighbour | 34.1-183.6 s to 7.9-51.2 s | 2.1 to 11.6% |

The noise, as a share of the design's cost, is 0.16 to 1.9% in SYNDES's two-way
design, 1.0 to 4.2% in its per-unit design and 8 to 17% in MAREX's. PANGEO's
was 1.9 to 2.9% on its GeoLift studies. Every stopped design lies within
1 / (1 - r) of the optimum, as the stop guarantees, and within 1.4 noises of it.

The noise estimate costs 1.5 to 5.7 s for SYNDES at 40 units, and MAREX's probe
3.3 to 14.6 s. On the solves that were already fast (SYNDES under 5 s, MAREX's
Walmart M6 at 13.9 s), that is more than the search saves. The stop is a choice
for slow solves, as it is in PANGEO, where it is opt-in.

## The measurement

`measure.py` records, per instance (its docstring has the details):

- exact: the search as the library ships it, at its default work limit (SYNDES
  two-way 40 modelled seconds, per-unit 120, MAREX 600).
- probe: the same search under 1 modelled second, doubled until it returns a
  design S0. The stop estimates its noise there, the way PANGEO estimates it at
  the design its proof starts from. SYNDES's searches hold a design before
  their first node (the two-way restarts, the per-unit best root fits), so the
  first limit returns: the two-way probe after its first node, with the
  restarts' design, and the per-unit probe after 38 to 420 nodes, with the
  design its search had found by then. MAREX's has none until it has priced or
  lifted, so its probe doubles to 4, 8 or 16.
- noise, at S0 and at the exact optimum S*: the cost difference
  D = f(S') - f(S) to each one-swap neighbour S' (a treated unit traded for a
  control) on the whole window; for the closest tenth of the neighbours by
  |D|, D again with each block of L consecutive periods left out and the fits
  redone, and the jackknife standard error over the blocks. The noise is the
  median of those standard errors, as PANGEO defines it.
- stop: the search again with its prune relaxed by r = 2 noise(S0) / f(S0): a
  node goes once its bound reaches (1 - r) times the incumbent, so the design
  returned lies within 1 / (1 - r) of the optimum. Its time is charged with the
  probe's and the noise estimate's.

The relaxation is emulated without changing the library. SYNDES's two-way search
reads `PRUNE_RTOL` at the start of each search; the other two compare with the
incumbent in code, and run from a copy of the module with those comparisons
rewritten, checked to equal the library at r = 0 (`test_measure.py`).

A refit is on the whole window's scale. A SYNDES cost is a mean over periods,
so the periods left give it directly, and the two-way refit keeps the whole
window's penalty. A MAREX cost is a sum over rows, so the periods kept are
weighted by T / (T - L), and Walmart's four covariate rows stay in every refit
at weight one.

## Panels

| backend | instance | units | periods | block L | treated |
| --- | --- | ---: | ---: | ---: | ---: |
| two-way | geolift_k6, k8, k10 | 40 GeoLift markets | 90 days | 7 | 6, 8, 10 |
| two-way | noise_k8, k10 | 40, one common shock plus unit noise (`syndes_global_bnb/quality.py`, seed 0) | 30 | 1 | 8, 10 |
| two-way | factor_k6, k8, k10 | 40, rank-4 factor model plus noise (same file, seed 0) | 30 | 1 | 6, 8, 10 |
| MAREX | geolift_m8, m10 | 40 GeoLift markets (`marex_bnb/panels.py`) | 90 days | 7 | 8, 10 |
| MAREX | walmart_m6, m8 | 45 Walmart stores, plus 4 covariate rows | 100 weeks | 1 | 6, 8 |
| per-unit | geolift_k10 | 40 GeoLift markets | 90 days | 7 | 10 |
| per-unit | noise_n20_k10_s0-2, noise_n40_k10_s0-2 | 20 or 40, a common shock of scale 2 plus unit noise (`syndes_per_unit_exact/run.py`, seeds 0-2) | 30 | 1 | 10 |

These are the slow instances of the studies that built each search
(`syndes_global_bnb`, `marex_bnb`, `syndes_per_unit_exact`). Daily panels leave
a week out at a time, so the weekly cycle is across blocks and not inside them.

## Results

Times in seconds; the stop's total is the probe, the noise estimate at S0 and
the relaxed search. Nodes are the search's nodes (MAREX: bounds lifted). z is
D / se for the closest tenth of S*'s neighbours. "Above exact" is the stopped
design's cost over the exact search's.

SYNDES two-way:

| instance | noise, % of cost (S0 / S*) | closest z at S* | exact: s, nodes | stop: s (probe + noise + search), nodes | above exact | r |
| --- | --- | --- | --- | --- | ---: | ---: |
| geolift_k6 | 0.18 / 0.18 | 0.38, 0.37, 0.91, 0.96 | 3.4, 293 | 4.2 (0.9 + 2.6 + 0.7), 1 | 0.00% | 0.35% |
| geolift_k8 | 0.16 / 0.16 | 0.79, 1.44, 1.58, 1.72 | 13.0, 653 | 5.1 (0.8 + 3.7 + 0.6), 1 | 0.00% | 0.32% |
| geolift_k10 | 0.16 / 0.17 | 0.90, 1.34, 1.81, 1.61 | 11.7, 423 | 6.9 (0.5 + 5.7 + 0.7), 1 | 0.21% | 0.31% |
| noise_k8 | 1.86 / 1.59 | 0.68, 1.05, 1.24, 1.22 | 12.9, 1,814 | 3.4 (0.8 + 2.2 + 0.4), 1 | 0.27% | 3.71% |
| noise_k10 | 1.45 / 1.20 | 0.33, 0.63, 0.56, 1.20 | 22.9, 285 | 3.2 (0.5 + 2.4 + 0.3), 1 | 0.32% | 2.91% |
| factor_k6 | 0.23 / 0.20 | 1.19, 1.36, 1.08, 2.73 | 4.2, 96 | 5.2 (0.7 + 1.5 + 3.0), 77 | 0.08% | 0.47% |
| factor_k8 | 0.22 / 0.22 | 2.17, 1.97, 2.00, 2.27 | 40.0, 308 (work limit, not certified) | 8.6 (0.4 + 2.0 + 6.2), 1,066 | 0.08% | 0.44% |
| factor_k10 | 0.17 / 0.17 | 1.56, 1.92, 3.13, 2.70 | 42.7, 1,139 (work limit, not certified) | 3.7 (0.4 + 3.1 + 0.2), 1 | 0.00% | 0.35% |

MAREX:

| instance | noise, % of cost (S0 / S*) | closest z at S* | exact: s, lifts | stop: s (probe + noise + search), lifts | above exact | r |
| --- | --- | --- | --- | --- | ---: | ---: |
| geolift_m8 | 17.47 / 14.31 | 0.37, 0.70, 1.39, 1.26 | 34.8, 7 | 7.9 (3.9 + 0.2 + 3.7), 1 | 11.57% | 34.94% |
| geolift_m10 | 8.52 / 8.16 | 0.27, 1.33, 1.67, 0.84 | 34.1, 8 | 12.5 (3.3 + 0.3 + 8.8), 3 | 6.06% | 17.04% |
| walmart_m6 | 15.74 / 15.74 | 1.77, 3.67, 3.83, 4.14, 3.78 | 13.9, 2 | 15.1 (8.4 + 0.4 + 6.4), 1 | 0.00% | 31.48% |
| walmart_m8 | 11.70 / 9.09 | 0.05, 0.40, 0.46, 0.34, 0.50 | 183.6, 22 | 51.2 (14.6 + 0.4 + 36.2), 7 | 2.11% | 23.40% |

SYNDES per-unit:

| instance | noise, % of cost (S0 / S*) | closest z at S* | exact: s, nodes | stop: s (probe + noise + search), nodes | above exact | r |
| --- | --- | --- | --- | --- | ---: | ---: |
| geolift_k10 | 1.00 / 1.30 | 0.15, 0.16, 0.23, 0.15 | 9.9, 1,925 | 7.9 (0.5 + 3.1 + 4.3), 725 | 0.51% | 2.00% |
| noise_n20_k10_s0 | 2.72 / 2.72 | 0.07, 0.19 | 37.1, 31,083 | 8.9 (0.5 + 0.5 + 7.8), 5,251 | 0.00% | 5.44% |
| noise_n20_k10_s1 | 2.75 / 2.75 | 0.04, 0.30 | 16.2, 13,761 | 4.3 (0.5 + 0.4 + 3.4), 2,521 | 0.91% | 5.50% |
| noise_n20_k10_s2 | 2.64 / 2.64 | 0.13, 0.23 | 27.9, 24,663 | 4.9 (0.5 + 0.4 + 4.0), 3,501 | 0.53% | 5.28% |
| noise_n40_k10_s0 | 3.86 / 3.86 | 0.02, 0.04, 0.15, 0.11 | 0.7, 99 | 3.5 (0.6 + 2.9 + 0.0), 1 | 0.06% | 7.71% |
| noise_n40_k10_s1 | 3.78 / 3.78 | 0.05, 0.13, 0.13, 0.15 | 0.9, 163 | 4.3 (0.6 + 3.6 + 0.0), 1 | 0.44% | 7.56% |
| noise_n40_k10_s2 | 3.67 / 4.16 | 0.03, 0.06, 0.06, 0.10 | 5.7, 1,025 | 4.4 (0.7 + 3.7 + 0.0), 3 | 0.15% | 7.35% |

## What each backend's time goes to

A stop that ends at the first node means the root bound already lies within r
of the incumbent: everything the exact search does after the root goes to
separating designs inside two noises, which are near-ties. A stop that still
branches means the root bound lies further below than two noises, so the bound
is weak at the data's resolution.

- SYNDES two-way. Near-ties. On GeoLift, the common-shock panels and factor
  K10, the stop ends at the root, and the exact search's 285 to 1,814 nodes
  (11.7 to 42.7 s) all go to near-ties; on factor K10 the exact search does not
  certify within its limit, and the stop certifies the same design at the root.
  On factor K6 and K8 the bound is weaker than two noises (0.44 to 0.47%), and
  the stop branches 77 and 1,066 nodes; K8's exact search does not certify,
  and the stop does in 8.6 s.
- SYNDES per-unit. Both. The closest neighbours of the optimum sit at z of
  0.02 to 0.30, so the window cannot tell the optimum from them, and on the
  20-unit panels and GeoLift the stop still needs 725 to 5,251 nodes: its node
  bound lies more than two noises below. The stop cuts the nodes by 2.7 to 7.0
  times there. On the 40-unit panels the stop ends within 3 nodes, but the exact
  search was already under 6 s, and two of the three were slower with the stop.
- MAREX. Near-ties on GeoLift and Walmart M8: the closest neighbours sit at z
  of 0.27 to 1.67 on GeoLift and 0.05 to 0.50 on Walmart M8. On GeoLift the
  stop ends after 1 to 3 lifts against 7 to 8; on Walmart M8 it lifts 7 bounds
  against 22 (183.6 s to 51.2 s), so there the bound is also weaker than two
  noises. On Walmart M6 the optimum is resolved (z of 1.77 and up), but its
  noise, 15.7% of the cost, is as large as the step to its nearest neighbour
  (12.7%); the exact search lifts two bounds and the stop one. MAREX's noise is
  8 to 17% of its cost, so its r is 17 to 35%, and the GeoLift designs the stop
  returns are 6 to 12% dearer (Walmart M8's 2.1%). Its probe costs 3.3 to
  14.6 s, since the search has no design before it has priced or lifted.

The noise estimated at the probe's design is within 30% of the noise at the
optimum on every instance (S0 / S* from 0.77 to 1.29, as shares of each
design's cost), so the first design a search holds is a sound place to estimate
it.

## What follows

- SYNDES two-way: build the stop, opt-in, the noise estimated at the
  restarts' design before the first node.
- SYNDES per-unit: build the stop, opt-in, the noise estimated at the design
  the search holds after one modelled second, the probe's, which is where the
  times above were measured; it was the optimum on five of the seven panels.
  Its weak bound is a separate lead: the stop leaves 725 to 5,251 nodes.
- MAREX: the rule holds, and the time it saves is large (34.1 to 183.6 s down
  to 7.9 to 51.2 s), but at 8 to 17% noise it accepts designs 6 to 12% dearer
  on GeoLift. Opt-in, with the noise estimated at the search's first incumbent,
  not by a separate probe.
- The rule, in `agents/`: a design search may stop at two noises of its
  design cost, estimated as above, when the caller opts in; measure first,
  per backend, whether the time goes to near-ties.

## Run conditions

Run on 2026-12-06 from branch `claude/design-noise-measure` (main at
`67bcab6d`), Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, a 4-core Intel Xeon
at 2.30 GHz. `measure.py` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` to 1 and warms each backend on a small
panel before the first timing. The three backends ran as three processes at
once, one thread each, on the four cores.

## Running it

```bash
R=benchmarks/studies/design_noise/results
python -u -m benchmarks.studies.design_noise.measure $R/two_way.jsonl two_way \
    geolift_k6 geolift_k8 geolift_k10 noise_k8 noise_k10 factor_k6 factor_k8 factor_k10
python -u -m benchmarks.studies.design_noise.measure $R/marex.jsonl marex \
    geolift_m8 geolift_m10 walmart_m6 walmart_m8
python -u -m benchmarks.studies.design_noise.measure $R/per_unit.jsonl per_unit \
    geolift_k10 noise_n20_k10_s0 noise_n20_k10_s1 noise_n20_k10_s2 \
    noise_n40_k10_s0 noise_n40_k10_s1 noise_n40_k10_s2
python -m pytest benchmarks/studies/design_noise/test_measure.py -q
python tools/mutation/run_mutants.py --target design-noise-measure
```

One JSON line per instance, written as it finishes, in `results/`.
