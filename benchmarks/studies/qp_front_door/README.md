# A front door for convex regression: Prop 99

A spike for issue #1065: one entry point, one record and one log in front of
separate solvers, tried on the simplest case the library has. Fit California's
cigarette sales, 1970 to 1988 (19 years), with weights on 38 donor states that
are nonnegative and sum to one. No estimator calls this code.

```bash
python -m benchmarks.studies.qp_front_door.run      # writes results/ (not tracked)
python -m pytest benchmarks/studies/qp_front_door -q
```

## What the solver contains

Six steps. Only step 3 differs between solvers.

| Step | What it does | Prop 99 |
| --- | --- | --- |
| 1. Check | Refuses missing values, mismatched shapes, unknown settings | passes |
| 2. Describe | Size, rank, range of the numbers | 19 by 38, rank 19 |
| 3. Solve | A closed form if there is one, else the solver for this problem | active set |
| 4. Repair | Sets rounding-size weights to zero and rescales; records how much | 0 and 1.1e-16 |
| 5. Certify | Bounds the distance to the best answer from the data and weights alone | gap 2.7e-12 |
| 6. Report | Status, uniqueness, prices, cost | below |

## The certificate

With `f(w) = ||A - Bw||^2` and gradient `g`, a convex function lies above its
tangent, so for any allowed weights `y`

    f(y) >= f(w) + g'(y - w) >= f(w) - (g'w - min_j g_j).

The bracket is the gap. It needs no trust in the solver, and it holds at any
allowed weights, so a run that is stopped early still says how far off it can be.

## The record on Prop 99

```
problem    least squares on the simplex: 19 rows, 38 columns, rank 19, entries 55 to 296.2
method     active_set (exact, and dense at this size)
status     certified; weights unique
objective  52.12958343
bound      52.12958343   gap 2.74e-12, 5.3e-14 of the objective, rounding 1.0e-08
quality    lowest weight 0.0e+00, sum off by 0.0e+00, condition 103, smallest price 34.9
repairs    clipped 0.0e+00, rescaled 1.1e-16
work       33 iterations (fewest possible 32), ...
weights    Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015
```

- There are more states than years, so ordinary regression has no single answer
  here. The simplex weights are unique all the same.
- A price is the rate at which the squared error rises as weight is forced onto a
  state left out. The cheapest is New Mexico at 34.87, then Nebraska at 64.98.
- The run starts with all 38 states in use and ends with 6, dropping one a step,
  so 32 steps is the least any such run can take. The 33rd confirms the optimum.

## The log

Off by default. `verbose=True` prints each iteration as it happens;
`trajectory=True` keeps them on the record. The columns belong to the method. The
active set's say which state left or came back:

```
iteration,action,column,step,free,rank,objective,gap
1,drop,30,0.1689,37,19,3377.9,25561
2,drop,15,0.0280,36,19,3191.3,24661
...
32,drop,18,0.1343,6,6,150.2,3737
33,stop,-1,1.0,6,5,52.1296,2.8e-12
```

Accelerated projected gradient fills the same record and has other columns (step,
momentum, distance moved). At its cap of 2,000 iterations it reports `cap_reached`
with a gap of 0.114. Its error is 52.12978 against 52.12958, and its weights look
the same to two decimals. The record is what tells the two runs apart.

## What it cost

Medians of 300 runs, one thread, on this container: the library's
`solve_simplex_qp` 1.39 ms, this prototype 2.38 ms, of which the record is about
0.12 ms. The prototype's active set is a plain textbook version and is slower
than the library's, which is the one to put behind the door. Weights from the two
agree to 1.9e-15.

## A defect found on the way

On small whole-number panels with an exact fit, the solve left weights near 1e-17
on states that should have none. They counted as states in use: of 1,500 random
problems, two optima were refused, and in the 500 checked by linear programs two
unique answers were called not unique. Weights at or below 1e-13 are now set to
zero before the certificate runs, and the repair is recorded.

## Limits

- `uniqueness` reads `unknown` when several states at zero weight could enter
  only together. A linear program would settle it.
- Only the plain simplex problem is covered: no intercept, ridge, caps or
  linear term.
- The rounding term is a worst-case bound. On Prop 99 it is larger than the gap.
