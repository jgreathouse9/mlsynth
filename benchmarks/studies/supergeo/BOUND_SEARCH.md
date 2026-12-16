# Bound search: the brief

The task: a lower bound on PANGEO's exact design cost that is stronger than the
root LP's, at a cost a node of the proof's tree can pay. The harness that scores
a candidate is `bound_search.py`. This file is what a search session reads
first.

## The problem

An arm has `n` markets, each a path over `T` pretest periods, centred over time
(`inst.A`). A design covers the markets exactly by groups of 2 to `2Q` markets,
at least `k` groups. A group costs the level-removed squared gap of its best
split into two halves of at most `Q`: with half means `a` and `b`, the
residual sum of squares of `a - b` about its own mean. A design costs the sum of
its groups' costs. The root LP is the set-partitioning LP over every group, with
the row `sum x >= k`. Its rigorous Lagrangian bound `L` is `inst.root_bound`.

The proof's tree grows 12 to 14 times for each point of gap left between `L`
and the optimum (PANGEO_ROADMAP.md, phase 3b), so a point of gap closed is
worth an order of magnitude of nodes. A constant-factor speed-up is worth
about 0.27 points.

## The interface

```python
def bound(inst) -> float:
    ...
```

`inst` is an `Instance`: the paths `A`; every group's `members`, `cost`,
`cost_lo`, `cost_up` (rigorous bounds on its exact cost) and chosen split
`side_a`; the root LP's duals `pi`, `sigma`, its bound `root_bound`, its LP value
`lp_value`, and every group's rigorous reduced cost `reduced_costs`. The fields
`opt_lo` and `opt_up` bracket the optimum. A candidate must not read them; the
harness uses them to score.

```bash
python -m benchmarks.studies.supergeo.bound_search score path/to/candidate.py
```

The command prints JSON with three parts:

- Validity on 200 small panels with brute-forced optima (`invalid`, `suspect`,
  `errors`; `valid` is True only with no invalid instance and no error).
- Per bench arm, the share of the root gap closed, `(bound - L) / (opt - L)`.
- The seconds each arm took.

The bench is thirteen arms with proved optima, gaps from 5.8% to 31.6%. Their
records are in `bound_search_bench.parquet`.

## The bar

- Valid on every small panel. One invalid instance refutes the candidate.
- At least 2 points of gap closed on the seasonal arms. That is the reopening
  condition of phase 3c: a bound that closes a material share of the gap at a
  cost a node can pay.
- A per-instance certificate the solver can check in exact arithmetic, and a
  proof, before anything enters the library. The gate can only refute, never
  prove.

## What is already measured (start here, do not rediscover)

All of it is in PANGEO_ROADMAP.md, phase 3b, "The relaxation, measured".

- Semidefinite relaxations cannot help. A group's cost is a quadratic form, but
  every column-LP point maps to a point of any SDP built from positive
  semidefiniteness and constraints each group satisfies, at the same cost. The
  Peng-Wei form with nesting and triangle cuts sits 60 to 73% below the optimum,
  against 15 to 32% for the column LP. The generalized BQP inequalities of
  Barkel and Sotirov are implied by the column LP.
- Rank-1 Chvatal-Gomory and subset-row cuts close 2 to 9% of the gap at Q = 2,
  exact rank-1 separation 9%, tailing off. On a 20-market Q = 4 arm, subset-row
  cuts closed a quarter of the gap. Root clique cuts close 14% but nearly double
  the proof's nodes.
- An LP over pairs of disjoint groups closes 0.0% at 36 to 50 markets and 0.8%
  at 20 markets, Q = 4.
- The search over halves has the column LP's bound at the root. Requiring the
  halves to be a matching adds only odd-set inequalities.
- The iterative cutoff is a proof strategy, not a stronger bound.

Why the gap is large, measured. Under the clustering cost (within-group
scatter) the same column LP leaves 2 to 4%. Under PANGEO's cost it leaves 15 to
32%. A group split into halves `a` and `b` of `p` and `q` markets costs
`(p + q) / (pq)` times its between-halves scatter, `W(G) - W(a) - W(b) =
(pq / (p + q)) ||m_a - m_b||^2`, with `W` the within-cluster sum of squares and
`m` a half's mean path (checked to 1e-13 on every shape from 1|1 to 4|4). The
factor is 1 only for 2|2 splits: 2 for pairs, 3/2 for 1|2, 2/3 for 3|3, 1/2
for 4|4. So a design costs `W(groups) - W(halves)` only when every group is
split 2|2; in general it is that difference with each group's term weighted by
its shape. A group of four is cheap when its two pairs have
nearly equal sums, however far apart its markets are. Each market lies in a
median of 75 to 146 groups within the gap, and the root LP is fractional
everywhere, in one piece over the arm. That is the structure of vector number
partitioning, where no strong relaxation is known (Kojic 2010; Mertens'
complete Karmarkar-Karp has no vector form).

## What the sources rule out (round 2 reading, `BOUND_SEARCH_SOURCES.md`)

- Burer's completely positive reformulation (Math. Program. 120 (2009),
  Theorem 2.6, p. 484) is exact for PANGEO, but its doubly nonnegative
  relaxation in the market-assignment lift holds the column LP's point at the
  same cost (derived by hand for one group shape, not yet checked numerically;
  mixed shapes open). In the group lift it is at least RLT-2. The gap lies
  between the completely positive and doubly nonnegative cones.
- Lagrangian decomposition over time blocks or directions gives nothing between
  the column LP and the optimum: equal feasible sets give the optimum with
  full design subproblems, LP subproblems give the column LP (Guignard and Kim,
  Math. Program. 39 (1987), Corollaries 3.4 and 3.10, pp. 219 and 221).
- The Ky Fan bound, OPT >= (2/Q) times the k smallest centred Gram
  eigenvalues, is valid and dominated by the measured Peng-Wei SDP.
  Discrepancy lower bounds are about hereditary discrepancy, not an instance's.
  Random projections give bounds with high probability only.
- Logic-based Benders with halves as master and Edmonds matching as
  subproblem gives valid cuts, but its relaxed master is the column LP plus
  odd-set rows (Hooker 2024, p. 14).
- Usable tools: Piccialli, Sudoso and Wiegele (arXiv 2104.11542v3, Theorem
  4.3, p. 15) turn an approximately solved SDP into a bound checkable in exact
  arithmetic; Anstreicher's eigenvector disjunctive cuts (2022, Proposition
  2.1, p. 3) cut a point out of the DNN at one SDP per cut.

## Directions not yet measured

- Bounds that use the geometry of the shape-weighted `W(G) - W(a) - W(b)`
  directly: a difference of two clustering costs, each with a tight relaxation
  alone.
- Lagrangian decompositions that dualize a different row set, such as time
  blocks of the paths or the halves' coupling, not the cover rows.
- Bounds from the number-partitioning structure: discrepancy and
  balancing-vector results, or a vector analogue of the Karmarkar-Karp bound.
- Problem-specific valid inequalities that the cancelling groups violate, and
  that are not rank-1 roundings of the cover rows.
