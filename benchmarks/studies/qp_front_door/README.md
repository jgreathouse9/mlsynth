# A front door for convex regression: Prop 99

A spike for issue #1065: one entry point, one record and one log in front of
separate solvers, tried on the simplest case the library has. Fit California's
cigarette sales, 1970 to 1988 (19 years), with weights on 38 donor states that
are nonnegative and sum to one. No estimator calls this code.

Every number is computed by compiled (numba) code: the active set is the library's
`fastqp`, and `kernels.py` holds the certificate, the uniqueness check and the
projected gradient. Python checks the arguments and packs the record.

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
| 4. Repair | Sets rounding-size weights to zero and rescales; records how much | 0 and 2.2e-16 |
| 5. Certify | Bounds the distance to the best answer from the data and weights alone | gap 5.5e-11 |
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
bound      52.12958343   gap 5.53e-11, 1.1e-12 of the objective, rounding 1.0e-08
quality    lowest weight 0.0e+00, sum off by 2.2e-16, condition 103, smallest price 34.9
repairs    clipped 0.0e+00, rescaled 2.2e-16
work       32 iterations (fewest possible 32), ...
weights    Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015
```

- There are more states than years, so ordinary regression has no single answer
  here. The simplex weights are unique all the same.
- A price is the rate at which the squared error rises as weight is forced onto a
  state left out. The cheapest is New Mexico at 34.87, then Nebraska at 64.98.
- The run starts with all 38 states in use and ends with 6, dropping one a step,
  so 32 steps is the least any such run can take, and it took 32.

## The log

Off by default. `verbose=True` prints each iteration as it happens;
`trajectory=True` keeps them on the record. The columns belong to the method. The
active set's say which states came in, left or reached a cap, how much weight moved,
and where the fit stands:

```
event  pivot  dropped  free  moved  objective  gap
start  0      -        38    0      4890.7     32410
pivot  1      30       37    0.209  3377.9     25561
pivot  2      15       36    0.031  3191.2     24661
...
pivot  32     18       6     0.046  150.2      3737
stop   32     -        6     0.191  52.1296    6.1e-11
```

Accelerated projected gradient fills the same record and has other columns (step,
momentum, distance moved). At its cap of 2,000 iterations it reports `cap_reached`
with a gap of 0.114. Its error is 52.12978 against 52.12958, and its weights look
the same to two decimals. The record is what tells the two runs apart.

## What it cost

Medians of 300 calls, one thread, on this container:

| Prop 99 | ms |
| --- | --- |
| library, Python (`active_set`) | 1.37 |
| library, compiled (`fastqp`) | 0.50 |
| front door | 0.62 |
| front door, keeping the trajectory | 1.18 |

The record itself is about 0.07 ms. `fastqp` takes contiguous arrays only and hands
others to the Python solver; arrays straight from a pandas pivot are not contiguous.
The front door copies its data, so its calls stay compiled.

## A defect found on the way

On small whole-number panels with an exact fit, the first prototype's solve left weights near 1e-17
on states that should have none. They counted as states in use: of 1,500 random
problems, two optima were refused, and in the 500 checked by linear programs two
unique answers were called not unique. Weights at or below 1e-13 are now set to
zero before the certificate runs, and the repair is recorded.

## Limits

- `fastqp` hands a problem to the Python solver when its scale is within 1e-12 of a
  power-of-two rounding boundary, so that the two agree to the bit.
- `uniqueness` reads `unknown` when several states at zero weight could enter
  only together. A linear program would settle it.
- Only the plain simplex problem is covered: no intercept, ridge, caps or
  linear term.
- The rounding term is a worst-case bound. On Prop 99 it is larger than the gap.
