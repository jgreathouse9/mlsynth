# Why Clarabel is faster than the regularized dual at 40 markets

## Incident

GeoLift, 40 markets, 90 days, four treated, the persp+N bound at the root
(`I = O = []`, every market free). Clarabel through `branch.node_bound`
certifies 545,900, 0.9849 of the optimum 554,320, in 4.0 s. The
Krislock-Malick-Roupin dual in `biqcrunch.py` (L-BFGS-B, rho from 10 down to
1e-4, 5,000 iterations a stage) certifies 542,403, 0.9785, in 45.7 s. Ratio
11.4 in time, 0.64 points of the optimum in the bound.

## Conditions

One process at a time, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` and `RAYON_NUM_THREADS` all 1, four cores, nothing else
running (the 30-city sequence was stopped for the measurements). Python 3.10,
NumPy and SciPy from the session's environment, cvxpy with Clarabel. The dual
works in units of `2^20`, a power of two near the greedy design's objective
(1.42e6). Scripts: `rca_biqcrunch/m1.py` (decomposition, Clarabel's
multipliers), `m2.py <variant>` (trajectories), `m3.py` (memory and scaling).
`m1.py` writes Clarabel's multipliers in the dual's layout to
`/tmp/rca_biqcrunch_theta_clarabel.npy`, which `m2.py` and `m3.py` read.

## The chain

```
reported (bound, seconds)  <-  final multipliers  <-  stages x iterations x evaluations
                           <-  cost per evaluation  <-  the dual function and its certificate
```

## Link 1: the function and the certificate

| candidate | test | result |
| --- | --- | --- |
| The dual certifies a weaker relaxation than Clarabel solves | put Clarabel's multipliers (captured from `branch._certificate`) into the dual's layout, `a = b^2 / c`, and certify | 0.9849, Clarabel's own value: cleared |
| The regularization caps the bound at 0.979 | regularized value at Clarabel's multipliers, rho 1e-1 / 1e-2 / 1e-3 / 1e-4 | 1.0277 / 0.9906 / 0.9855 / 0.9850 of the optimum, so at rho 1e-4 the maximum is at least 0.985: cleared |
| L-BFGS-B cannot hold a good point | start at Clarabel's multipliers, rho 1e-4 (state handoff) | converges in 2,849 iterations, 4.2 s, holding 0.9845: cleared |

The function and its maximum are as good as Clarabel's. What the cold start
lacks is the path to that point.

## Link 2: the decomposition

| | steps | cost per step | total |
| --- | ---: | ---: | ---: |
| Clarabel | 36 interior-point iterations | 112 ms | 4.04 s (3.53 s inside Clarabel, 0.14 s build and certificate) |
| dual, rho 10 to 1e-4, 5,000 a stage | 34,260 evaluations | 1.33 ms | 45.7 s |

952 times the steps at 1/84 the cost per step: 952 / 84 = 11.3, the observed
11.4. One evaluation is 0.90 ms in `value_grad` (two 41 x 41 `eigh`, 0.27 ms;
the two sides' slack matrices, 0.16 ms; the indicator projection, 0.06 ms;
the rest NumPy overhead), and 0.43 ms in L-BFGS-B and SciPy around it.
Clarabel's problem has 3,402 variables, 85 equalities and 3,360 inequalities.

## Link 3: why 952 times the steps

Trajectories, first time the float certificate reached each fraction of the
optimum (`results/rca_biqcrunch_m2.log`):

| variant | 0.90 | 0.95 | 0.97 | 0.975 | final |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0: rho 10 to 1e-4, 5,000 a stage | 24.3 s | 31.7 s | 32.3 s | 39.0 s | 0.9787, 46.6 s |
| V4: rho 0.1 to 1e-4, 2,000 a stage | 3.0 s | 5.9 s | 7.0 s | 8.9 s | 0.9765, 11.6 s |
| V1: cold at rho 1e-3 | 4.3 s | 6.9 s | | | 0.9697, 20.4 s (stopped at 15,000 evaluations) |
| V2: cold at rho 1e-4 | 17.6 s | | | | 0.9342, 21.5 s (stopped at 15,000 evaluations) |
| V3: Clarabel's multipliers at rho 1e-4 | 0 s | 0 s | 0 s | 0 s | 0.9845, 4.2 s |

| candidate | result |
| --- | --- |
| The schedule wastes evaluations | cause. The stages at rho 10 and 1 end at -40 and -3.2 times the optimum and give the next stage nothing; within each later stage the bound moves in its first few hundred evaluations and stalls for the rest of the 5,000. V4 reaches 0.9765 in 11.6 s against V0's 0.9787 in 46.6 s: a factor of 4.0 |
| Small rho is ill-conditioned (the curvature of `-(1/2 rho) |S_-|^2` grows as `1/rho`) | cause. A cold start at 1e-4 reaches 0.90 at 17.6 s and stops at 0.934; at 1e-3 it reaches 0.95 at 6.9 s. The continuation is needed, and each small-rho stage is slow |
| L-BFGS-B's memory is too short | refuted. `maxcor` 50 against 20 on V4: 0.9773 against 0.9765, 16.6 s against 11.5 s (`rca_biqcrunch_m3.log`) |
| The variables are badly scaled | refuted for diagonal scaling. Scaling each variable by the magnitude of Clarabel's own multiplier (an oracle no real run has) breaks the line search: ABNORMAL, bounds near -2 |
| The bounds on `H >= 0` slow the projected steps | not tested separately. 53 to 69% of the `H` multipliers sit at their bound at the end of every stage |
| Thread contention | cleared: one thread per process, one process at a time, Clarabel measured under the same conditions |

## Causes

1. The default schedule, a factor of 4.0: rho started at 10, two stages
   finished below zero, and every stage ran 5,000 iterations though the bound
   moved in its first few hundred.
2. A first-order method on a dual that needs small rho, a factor of 2.9: on V4,
   8,624 evaluations against Clarabel's 36 iterations is 240 times the steps at
   1/84 the cost, 240 / 84 = 2.9. This is the rate of a quasi-Newton method on
   a function whose curvature grows as `1/rho`, against an interior-point
   method's Newton steps. It is the method, not a fault in this code.

Product: 4.0 x 2.9 = 11.6, against the observed 11.4.

## Confirmation

Cause 1: without it (V4) the ratio is 2.9, not 11.4, so the failure as
measured would not have occurred at its size; with only the schedule
corrected, the remaining 2.9 recurs, which is cause 2. Cause 2: no schedule in
m2 or m3 beat 11.5 s to 0.976, and the state handoff shows the function itself
is not the limit.

## Blast radius

`benchmarks/studies/marex_bnb/biqcrunch.py` only. The library's branch and
bound uses Clarabel and is untouched. The schedule in `solve` is now rho 0.1 to
1e-4 with 2,000 iterations a stage. Neither cause is a fault in code that a
mutant could reintroduce: cause 1 was a choice of defaults, now measured and
documented in `solve`'s docstring, and cause 2 is the method's rate.

## What this says about 120 markets

At 40 markets the cost per step favours the dual 84 to 1 and the step count
favours Clarabel 240 to 1. The cost per Clarabel iteration grows about as
`k^5` to `k^6`, the dual's `eigh` as `k^3`, and its NumPy overhead hardly at
all. So the comparison at 120 markets turns on how the dual's step count grows
with `k`, which the 30-city sequence (40, 60, 80, 120 stores) measures.
