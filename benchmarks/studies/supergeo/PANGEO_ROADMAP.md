# Roadmap: carrying the supergeo study into PANGEO

What this supergeo study found, what Trimmed Match Design (Chen, Longfils and Remy,
arXiv 2105.07060) adds, and the sequence of changes to `mlsynth.PANGEO` that
follows. Each phase is its own branch and scope, per `CLAUDE.md`: tests first,
a `hypothesis` property per invariant, a mutant per defect it could reintroduce,
and a measurement that decides whether it ships. Benchmark cases are a separate
workstream (phase 7).

## Where PANGEO stands

- Objective: per supergeo pair (halves A and B of at most Q markets each), the
  DiD residual sum of squares of the mean trajectories,
  `min over splits sum_t [(Ybar_A - Ybar_B)_t - delta]^2`, plus an optional
  covariate SMD^2 term. A per-group cost, so a set-partitioning master.
- Default solver (phase 4a, `claude/pangeo-default-exact`): the exact path for
  every arm, returning a proved optimum or a certified gap within the node
  budgets `search_node_limit`, `popmusic_node_limit` and `certify_node_limit`
  (5M, 1M and 0.5M by default). `fast` is deprecated and changes nothing. An
  arm with more admissible groups than `columns.MAX_COLUMNS` (past 148 markets
  at Q = 2, 50 at Q = 3, 33 at Q = 4) starts from automatic strata (phase 4b)
  and is searched from there over the groups the root bound keeps, scored as
  they are enumerated (`streamed.py`, `certify_past_column_limit`, default
  True): a design never worse than the strata's, with a certified gap.
- Power: closed-form MDE from the pairs' held-out residual variance with an
  AR(1) inflation. Each pair enters with the weight the effects give it, its
  treated half's total `weight_col` value or its treated count
  (`claude/pangeo-power-weights`; before it, power weighted by count under
  `weight_col` too). The residual is the one the design minimises, but the
  design sums pair costs unweighted while the program variance weights each by
  its squared treated share, so the two agree only for equal treated weights.
  A blank window (`frac_E`) holds out the tail of the pre-period.

## What the study and the paper establish

From this study (base problem, groups of 2 to 4; numbers in `README.md`):

1. HiGHS's "Optimal" is optimal to about 1e-6; it was wrong on 17 of 25 windows
   of one panel. Its default relative gap of 1e-4 stops at a warm start that
   close. Its presolve returned "Solve error" on a feasible master (fixture
   `presolve_failure_master.json`). Fixed artificial prices fail after a cost
   rescale.
2. Column generation with exact pricing replaces enumeration; reduced-cost fixing
   leaves 422 to 3,284 of 251,125 groups at 50 markets.
3. The staged exact-cover search over the survivors, with the elimination redone
   at each better incumbent, proves 50-market optima in 8.0 s and 20.3 s and
   reaches 80 markets (566 s); branch and bound needed 260 s at 50.
4. The pretest optimum overfits: its imbalance sits far below the noise level.

From Trimmed Match Design:

5. Pair on one pretest window and evaluate on another (cross validation);
   evaluating on the pairing window under-estimates RMSE.
6. Power by simulation: random within-pair assignment, the estimator's RMSE on
   the evaluation window, minimum detectable effect RMSE (q_{1-alpha} + q_beta).
7. Rerandomization with balance checks; optional geo exclusion (optimal subset
   pairing with pseudo geos); Trimmed Match as the outlier-robust estimator.

## Solver options (decided 2026-11-22)

The author's decisions on PANGEO's solver options, which phases 2 to 4 build
against:

1. Shape. PANGEO takes TBR's shape: `search: "exact" | "heuristic"`, with
   `exact_gap` and `exact_time_limit`. Behind `"exact"` the library chooses the
   method, closed form first (CLAUDE.md invariant 8): the sorted pairing, then
   the blossom matcher, then the certified staged search. The solver
   diagnostics' `path` records which ran. A search stopped by the time limit
   returns its incumbent and the proven gap. The heuristic is the search's
   starting incumbent; with a stated gap there is no case for returning it as
   the answer, and phase 4 measures whether `"heuristic"` keeps a reason to
   exist at all.
2. `fast` and `mip_backend` are deprecated when the shape lands: accepted for
   one release with a warning that maps them onto it, then removed.
   `mip_backend="cvxpy"` maps to nothing. A cross-check route for tests and
   benchmarks stays as a private helper, not an option.
3. No HiGHS. The goal is a PANGEO with no `highspy` (and no cvxpy) dependency.
   The study already has the parts: `lpsx.py` (a warm-started dual simplex in
   numba) for the column-generation master, whose bound stays valid whatever
   LP solver produced the duals because the certificate re-checks it in exact
   arithmetic, and the exact-cover search (`exactnb`, `verify_nb`) for the
   final proof, which `certify_staged` already uses in place of the MIP. The
   gate for `lpsx`: the same bound as HiGHS on the study's master problems at
   comparable time, the presolve-failure fixture included.
4. Pairs under `fast=True` stay on the clustering heuristic for now
   (jgreathouse9/mlsynth#1115 moved only the exact path); they move with the
   shape in item 1.

### Item 3's status: the library's own solvers (added 2026-12-24)

Every linear and integer program on PANGEO's default exact path now runs on
solvers in `mlsynth/utils/solvers/`, compiled with numba, each with a `verbose`
log of one line per iteration or node (CLAUDE.md invariant 10).

| Program | Solved by | Merged in |
|---|---|---|
| Cover LPs, primal and dual simplex on one basis kept between solves | `cover_simplex.CoverLP` | jgreathouse9/mlsynth#1377 |
| Root LP of the column generation, stored and streamed | one `CoverLP` kept through the rounds | jgreathouse9/mlsynth#1379 |
| Odd-set cut program | one LP kept through the cut phase | jgreathouse9/mlsynth#1382 |
| Count split's tail LP and the clique rounds' LP | `CoverLP` | jgreathouse9/mlsynth#1383 |
| Cover program by branch and bound | `cover_bnb.solve_cover` | jgreathouse9/mlsynth#1384 |
| The partition program, `mip.solve_partition` | `solve_cover`, as `mip_backend="auto"` and `"mlsynth"` | jgreathouse9/mlsynth#1406 |

`solve_cover` gained the deletion of slack side rows and dual passes over the
live columns (jgreathouse9/mlsynth#1386), exact separation of parity rows for
covers by pairs (jgreathouse9/mlsynth#1404), cut rounds that run until no set
is violated with the search over few columns first
(jgreathouse9/mlsynth#1405), and the repair of a cut's multiplier of the wrong
sign in place of refusing the program (jgreathouse9/mlsynth#1407).

`mip_backend="highspy"` and `"cvxpy"` remain as reference backends, named by
the caller; the default path calls neither. Whether to remove the two options
is open.

numba is a core dependency since jgreathouse9/mlsynth#1408, and the forms that
ran without it are removed: the scipy masters of the root LPs, the scipy
branches of the tail LP and the clique rows, and the numpy dispatch of the
volume tree's masks and of GEOX's time warping. The reference forms the tests
compare the compiled kernels with stay behind explicit switches or names.

## Phases

### Phase 0: measure PANGEO as it is (no code change)

On the 50-state panel, GeoLift, and simulated panels at 20 to 80 markets, Q = 2:
time and status of `fast=False`; the `fast=True` design's cost; and the proven
gap of the fast design, from a study-side port of the certificate to PANGEO's
score. Decides what phases 2 to 4 can gain: if the fast design sits within
noise of the optimum on real panels, phase 4 is a certificate, not a better
design.

### Phase 0b: the supergeo objective in PANGEO, solved the base way

PANGEO's objectives (`ss_res`, `r2`, `weighted`) all score the level-removed gap
between the halves' mean trajectories; none is the objective of Chen, Doudchenko,
Jiang, Stein and Ying (2023), which this study optimises. A comparison of the
study's methods with PANGEO is fair only on one objective, so PANGEO first gets
the paper's, solved by the route a practitioner would build from the paper:
enumerate every group, then an exact-cover MIP through cvxpy with HiGHS. Phases
1 to 4 are then measured against that base, and the difference is what the
research buys (time, scale, proven optimality), with the objective held fixed.

- Objective: `objective="supergeo_total"`, score(G) = min over non-empty proper
  A of (sum_{i in A} z_i - sum_{i in G minus A} z_i)^2, z_i market i's total over
  the estimation window (`frac_E`, the same window for every arm). Sums, not
  means (the paper's variance under a fixed budget is a sum over supergeos of
  the squared difference of the halves' totals); no level shift delta (the
  level is what the objective balances); no trajectory.
- Group size: the cap is on the group (2 to 4 markets, any split, one against
  three included), not on each half (PANGEO's Q). A test pins that a group of
  four may split one against three under this objective.
- Solver: `fast=False` enumerates the groups and solves the exact-cover MIP with
  cvxpy and HiGHS (`pangeo_helpers/mip.py`), PANGEO's options as they are, with a
  stated time limit. The base runs as shipped: its default relative gap (about
  1e-4), the presolve failure on a feasible master (`presolve_failure_master.json`)
  and HiGHS's optimality to about 1e-6 are recorded on the comparison, not
  fixed here (phase 1 fixes them).
- `fast=True` with this objective raises: PANGEO's fast path removes levels and
  clusters similar trajectories, which suits its own objective, and the study
  found similarity clustering fails for this one (good groups join large and
  small markets). The heuristic for this objective comes with phase 3.
- Defaults unchanged: a test pins `objective="ss_res"` and its designs on the
  existing fixtures.
- The comparison (study side, one session, same machine and threads): the 50-
  state panel, GeoLift and simulated panels at 20 to 180 markets; for each arm
  the time, the status, the design's cost, the proven gap (the base reports
  HiGHS's; the study's certificate reports its exact one), the exact cost of
  the base's design (re-costed in exact arithmetic), and where the base stops
  (enumeration memory or the time limit: about 8.5 million groups at 120
  markets and 43 million at 180). Then both designs and PANGEO's own on held-out
  windows: the variance of the effect estimate (phase 5) and the RMSE with
  injected effects, each design analysed by both estimators.
- Tests first: the new score against brute force on small panels (property),
  the MIP's design against brute force over partitions, failure tests for
  `fast=True` and for bad group sizes, mutants for the score (sums, no delta,
  the group cap).

Two steps, simplest first:

- 0b-1, pairs. Groups of exactly two (PANGEO's Q = 1), the objective above,
  solved by the cvxpy and HiGHS MIP. Pairs are not a partitioning problem: with
  the paper's scalar objective the optimal pairing pairs neighbours in sorted
  order (for sorted a <= b <= c <= d the crossing pairing costs at least
  (b - a)^2 + (d - c)^2 since each difference only grows, and the nested one
  (d - a)^2 + (c - b)^2 >= (b - a)^2 + (d - c)^2; an exchange argument extends
  it to n), with an O(n) dynamic program choosing the market left out when n is
  odd; with any per-pair cost (trajectories, PANGEO's DiD score) it is a minimum
  weight perfect matching, polynomial (Edmonds' blossom algorithm). The MIP's
  design must equal the sorted pairing: an exact oracle for the new objective and
  the cvxpy and HiGHS path. Trimmed Match Design is a pairs design, so this step
  is also cross-validated against google/trimmed_match's pairing on its example
  data (phase 7), the one external reference the comparison has.
- 0b-2, groups of 2 to 4, any split: the case that contains number
  partitioning, and the base against which phases 1 to 4 are measured.
  Status: the objective runs at every Q under PANGEO's split rule (each half
  at most Q markets), on the exact path, tested against the exhaustive optimum
  over partitions in exact rational arithmetic (branch
  `claude/pangeo-totals-groups`). At Q = 2 that admits the paper's u = 4
  groups and splits a group of four two against two; the paper's any-split
  rule, which also allows one against three, comes next on its own branch.
  On six simulated 20-market panels (random walk and AR(1), seeds 0 to 2) SCIP
  10 solved the paper's covering MIP at u = 4 in 1.0 to 5.0 s, and every
  optimal design was five groups of four split two against two, the design
  PANGEO's rule finds; a one-off measurement, not yet a benchmark case.

The comparison then has three arms: pairs (polynomial), groups of 2 to 4 by the
MIP, groups of 2 to 4 by the study's certificate; it shows what supergeos buy
over pairs before it shows what the research buys over the MIP.

Own branch, library code; lands before phase 1.

### Phase 0c: the general solver on the closed-form case

With pairs (groups of exactly two) the paper's objective has a closed form: the
markets paired as neighbours in sorted order of their totals are optimal (an
exchange argument: for sorted a <= b <= c <= d the crossing pairing costs at least
(b - a)^2 + (d - c)^2, since each difference only grows, and the nested one
(d - a)^2 + (c - b)^2 >= (b - a)^2 + (d - c)^2). With any other per-pair cost
(trajectories, PANGEO's DiD score) pairs are a minimum weight perfect matching,
polynomial. Pairs are therefore the instance on which the general machinery's
overhead can be measured against a known answer and its known cost, before the
roadmap continues.

Measured on google/trimmed_match's 174 example geos (totals over 2020-01-01 to
2020-12-01), pairs only, one session, all at the exact optimum:

| route | time |
| --- | --- |
| sorting (Trimmed Match's create_geo_pairs) | 0.04 s |
| PANGEO, supergeo_total, cvxpy and HiGHS MIP over 15,051 candidate pairs | 0.76 to 1.24 s (MIP 0.48 to 0.80 s) |
| the study's certificate, lo = hi = 2, defaults | 5.89 to 7.33 s, of which the heuristic 5.4 to 5.7 s |
| the same, heuristic off | 0.37 to 0.41 s (root 0.21 s; proof 8,742 nodes) |

The default heuristic runs a fixed N/2 steps (87) although the sorted start is
already optimal; the proof itself is cheap because the start is optimal, and the
root bound is 0.32 of the optimum. Three steps, each general, each measured on
the known-answer families below and on groups of 2 to 4 so the hard case does
not slow:

1. Stop the heuristic when it stops paying: after k steps without improvement,
   or once the bound proves the gap asked for, counted in steps so the design
   stays a function of the inputs and the seed. On pairs it stops at once; on
   the 180-market panel the fixed budget was a third of the run, and on the 174
   geos with groups of 2 to 4 it took 7.4 s.
2. Tighten the bound with odd-set (blossom) inequalities. With pairs the master
   is the perfect matching LP, and Edmonds' blossom inequalities make it exact;
   Chandrasekaran, Vegh and Vempala ("The cutting plane method is polynomial for
   perfect matchings", Math. Oper. Res. 41 (2016) 23-48,
   doi:10.1287/moor.2015.0714) show the cutting plane loop converges in
   polynomial time when (a) violated blossoms are read off the odd cycles in the
   support of the half-integral LP solutions (no Padberg-Rao separation needed
   while solutions stay half-integral) and (b) only the cuts with positive duals
   are kept, a laminar family. Blossom inequalities have Chvatal rank 1, so the
   study's rank-1 Chvatal-Gomory cuts on 3 to 5 rows (rank1.py) are small
   blossoms already, and the parity cut for odd N is the blossom on the whole set;
   odd-cycle separation extends them to odd sets of any size, and pricing
   subtracts the duals of the cuts a group crosses. Target: the pairs bound equal
   to the optimum at the root, so the certificate ends without a search. Open
   question: how far such cuts lift the bound with groups of 2 to 4, where a
   triple covers an odd set and the argument weakens.

   Which cuts the pricing can carry. The master's columns are generated, so a
   cut is robust or non-robust in the sense of Uchoa, Pessoa and Moreno
   ("Optimizing with Column Generation: Advanced Branch-Cut-and-Price
   Algorithms", Part I, Cadernos do LOGIS 2024(3), section 4.3): a cut stated on
   the markets (the rows) gives a new group a coefficient that depends only on
   how many of the cut's markets it covers, and the scan prices it cheaply; a cut
   stated on the groups (the columns) needs the pricing to decide a new group's
   coefficient from the groups already in the cut. Borndörfer ("Aspects of Set
   Packing, Partitioning, and Covering", dissertation, TU Berlin, 1998, section
   3.3) separates clique, odd-cycle and aggregated odd-cycle inequalities on the
   fractional intersection graph for set partitioning; those are facets of the
   set packing polytope whatever the group sizes, and they are stated on columns,
   so in this master they are non-robust in the costly way. The rank-1 cut with
   multiplier 1/2 on an odd set S of markets is the bridge: a group's
   coefficient is floor(|group ∩ S| / 2), which for pairs is Edmonds' blossom
   inequality on S, and for groups of 2 to 4 its generalisation, priced from a
   count. Step 2 is therefore the study's rank-1 cuts (3 to 5 markets) extended
   to odd sets of any size, separated from the odd cycles of the LP solution as
   in Chandrasekaran-Vegh-Vempala, with limited memory to keep pricing cheap
   (Pecin, Pessoa, Poggi and Uchoa, "Improved branch-cut-and-price for capacitated
   vehicle routing", Math. Program. Comput. 9 (2017) 61-100). Borndörfer's
   preprocessing (section 3.2) lists the reductions beside it: reduced cost
   fixing (3.2.11), which the exact elimination already performs, and dominated
   columns and probing, which it does not. Rasmussen ("Optimisation-Based
   Solution Methods for Set Partitioning Models", dissertation, DTU, 2011,
   section 2.5) gives the conditions under which the set partitioning LP is
   integral (balanced and perfect matrices); the pairs master meets none of
   them, which is why its root bound is 0.32 of the optimum without odd-set cuts.

   Measured (study README, "Odd-set cuts"), and not built. Pairs: four cuts in
   one round lift the 174 geos' bound from 0.32 of the optimum to the optimum.
   Groups of 2 to 4: every odd-set cut closes the whole gap on 11 and 12 markets
   and at least 0.71 of it on 13, so the family is strong; at 30 markets exact
   separation by integer program closed 0.13 of the gap in 15 rounds and 253 s,
   gaining about 0.4% a round by the end, on one instance. The cost is the
   separation (a parity problem over groups of 3 and 4) and a pricing kernel for
   cuts on sets of any size. The open question is answered for these sizes: the
   cuts do not pay for groups of 2 to 4, and pairs need no bound.
3. Profile what remains: the root LP's warm start and the initial pool. The
   bound at every column generation iteration, z_RM + (N / lo) c* (Uchoa, Pessoa
   and Moreno, Theorem 2.8, pp. 29-30; it is the bound `_exact_bound` already
   computes at convergence), says when further pricing rounds stop moving the
   bound, the test for stopping the root early. Farley's bound (their p. 181)
   needs equal column costs and does not apply.

Known-answer families for every claim: pairs against sorting at 20 to 1,000
markets; pairs with trajectory costs against an exact minimum weight perfect
matching, from Blossom VI (Arkhipov and Kolmogorov, "Blossom VI: A practical
minimum weight perfect matching algorithm", arXiv:2604.20351, 2026; C++ at
github.com/Paul566/blossom-vi, nearly linear in practice on every family they
tested, faster than Blossom V where Blossom V is superlinear; built in a pinned
environment like the Trimmed Match reference) or networkx's Edmonds
implementation at a few hundred markets; groups of 2 to 4 with planted optima.

PANGEO side: with Q = 1 every objective is a minimum weight perfect matching, so
an exact matching (sorting for supergeo_total; Blossom VI or Edmonds for the
trajectory objectives) can replace the enumeration and the MIP. With an odd
number of markets no perfect matching exists: one market is dropped or put in a
triple, as Trimmed Match drops its largest geo; the choice is stated and tested.

Which market to drop has an exact answer. Kaibel and Walter ("A note on matchings
constructed during Edmonds' weighted perfect matching algorithm",
arXiv:1703.09505, 2017; earlier Lawler, "Combinatorial Optimization: Networks
and Matroids", Holt, Rinehart and Winston, 1976, chapter 6, problem 8.2, p. 247,
with the bipartite case proved in chapter 5, section 8, p. 205) prove that every
matching Edmonds' weighted perfect matching algorithm builds is of minimum weight among the
matchings of its cardinality, under mild restrictions on the algorithm's
choices. Run on an odd number of markets, the algorithm ends at a maximum
matching that is of minimum weight among maximum matchings: the optimal market
to leave out, with no auxiliary graph of doubled size. For supergeo_total the
same answer is a scan of the sorted order: with market i left out, the rest pair
as neighbours, so the cost is a prefix sum below i plus a suffix sum above it,
and only even positions i qualify. Trimmed Match's drop of the largest geo is
one point of that scan, compared against its minimum.

The same result covers pair exclusion. Trimmed Match's designs drop pairs in a
nested sequence, the worst pair each time; the matchings of Edmonds' algorithm
give, for each number of pairs k, the k pairs of least total cost. Those are not
nested in general (an augmenting path changes pairs already formed), so the two
answer different questions: the nested sequence keeps one pairing and trims it,
the cardinality-optimal one re-pairs at each k. The comparison on the 174 geos
reports both costs at every k.

### Phase 1: harden the exact-cover MIP (`pangeo_helpers/mip.py`)

- Relative and absolute MIP gap 0 (or a stated tolerance, reported).
- One retry with presolve off on any status other than optimal (study:
  `sg.run_lp`).
- Report the solver's status and its proven gap on the result
  (`MethodDetailsResults`), never only the design.
- Tests: the presolve fixture, the default-gap instance (20 markets, outlier),
  infeasible covers reported. Mutants for each.

Small, shared, no change to the answer when HiGHS behaves. Lands first.

### Phase 2: column generation and reduced-cost fixing for the exact path

- A numba pricing kernel for PANGEO's score (DiD residual of mean trajectories,
  best split with halves of at most Q), scanning groups of 2..2Q against the
  duals instead of materialising every candidate.
- Root column generation, the Lagrangian bound, and elimination: only the
  groups that can be in a design no dearer than the incumbent reach the MIP.
- Covariate term and weights carry over unchanged (they are part of a group's
  cost).
- Acceptance: the same optimum as full enumeration on every test panel
  (property against brute force at small N), and the MIP's column count and
  time measured against enumeration at Q = 2 and Q = 3.

### Phase 3: the staged exact search and a certificate

- Port `verify_nb` (one and several words) and `certify_staged` to PANGEO's
  score: capped stages on floating-point scores for incumbents, a final stage
  that proves, the elimination redone at each better incumbent, automatic caps
  and heuristic time.
- Exactness: the score involves means (division by half sizes) and a level
  shift; the certificate needs either exact rationals for the final stage's
  costs or a floating-point evaluation with a proven error bound folded into the
  search margin. Decide by measurement (the study's lesson: exact Fractions on
  947,976 groups cost 103 s; floats with a margin are the scalable path).
- Exposed as `search="exact"`; result carries `proved`, the bound, and the gap.
- Acceptance: optima matching phase 2's MIP and brute force; time on the phase 0
  panels.

### Phase 3b: the proof past 100 markets (added 2026-11-27)

Where it stands. The proof after the first MIP is the volume-bound exact-cover
tree (`pangeo_helpers/vtree.py`, #1183): a Lagrangian bound at every node from
the volume algorithm (Barahona and Anbil 2000, 2002), reduced-cost fixing at
every node, rounding bounded. Exact lazy pricing (#1184) keeps every iterate and
halves its time. Proofs from the optimum take seconds or less up to 50 markets
(8.5 s at 40 markets and Q = 3). At 120 markets and Q = 2 the proof does not
finish: from the start design, 3 million nodes in reduced-cost order reached a
design 8.86% above the root bound, inside the first of 4,911 first-level
branches, and an exact proof extrapolates to about 10^8 nodes.

What limits it, measured. The number of nodes, set by the relaxation: the root
LP over every group sits 8 to 26% below the optimum on arms with known optima,
and at 120 markets the bound closes about 0.7 points a level, so nodes are
pruned only near depth 11 to 12. Per node, the volume steps are 80 to 90% of the
time. Ruled out: more volume steps at shallow nodes (fewer nodes, never less
time: 21.6 to 52.3 s against 18.2 s at 40 markets and Q = 3), the COIN-OR Vol
step rules, the yellow-step and fix-to-one rules of Barahona and Ladanyi (2006),
small re-cover moves on the incumbent, and a semidefinite bound: a group's cost
is a quadratic form over its markets, but every point of the column LP maps to a
point of any SDP built from positive semidefiniteness and constraints each group
satisfies, with the same cost, so no such SDP beats the column LP (measured: 2
to 46% of the LP bound at 24 to 50 markets). The generalized BQP inequalities of
Barkel and Sotirov (arXiv 2605.02456, eqs. 7 to 8, p. 8) are implied by the
column LP for the same reason. Threads over the first-level branches are
deferred until these options are exhausted, so that a result does not depend on
the number of cores.

The work, in order, each measured by nodes and time to a fixed incumbent:

1. Tolerance. A stated relative gap: the search proves its design within it and
   reports the gap proved; exact stays the default. On arms with known optima,
   1% cut the proof 1.5x and 2% cut it 2x at 40 markets and Q = 3, every design
   inside its gap. At 120 markets, the 1% and 2% runs measure whether a proof
   finishes. An iterative cutoff (prove that no design lies below the root bound
   times 1.01^i, raising i; Lichau, Dupas and Francois, Ann. Oper. Res. 366
   (2026), p. 1196) is the same idea run upward.
2. Cuts on the column LP, in the node bound. Rank-1 Chvatal-Gomory cuts on the
   cover rows: for units C and weights rho, sum over groups of
   floor(sum of rho_i over the group's units in C) times x_G is at most
   floor(sum of rho_i) (Lichau et al., eq. 6, p. 1196). Three units with
   rho = 1/2 is the subset-row cut: the groups holding two or more of the three
   sum to at most 1. With all cuts in, rank-1 cuts closed 57 to 84% of the root
   gap left by column generation in Oliveira, Pessoa and Roboredo (4OR 23
   (2025), Table 2, p. 238). The capacity form, the groups meeting a unit set S
   sum to at least ceil(|S| / 2Q), is a rank-1 rounding of the cover rows too.
   Root clique cuts raised the 40-market root bound but nearly doubled the proof
   nodes, so the cuts go in at the root only, withdrawn in the tree (as Olariu
   and Frasinaru, Carpathian J. Math. 41 (2025), p. 471, do), and with a cap on
   the new cuts per group (Barkel and Sotirov, p. 17), and are judged by nodes
   saved, not by the root bound.

   Measured at the root, 2026-11-27. On the 50-market Q = 2 arm the root LP
   has no group at 1: 51 fractional groups at arbitrary values, one connected
   piece over all 50 markets, 2 to 7 fractional groups per market, and the
   cardinality row binding at 13, the optimum's group count (11 groups of four,
   2 of three). Subset-row cuts to saturation (24 cuts) close 2% of the gap
   (8.37% to 8.21%) and save 8% of the proof's nodes. Exact rank-1 separation
   (a MIP over the cover and cardinality rows' multipliers) finds a violated cut
   in each of 15 rounds, but each cut is dense (every kept group) and the 15
   close 9% (to 7.61%), tailing to 0.01 points a round. Rank-1 cuts are not the
   lever at Q = 2; on a 20-market Q = 4 arm subset-row cuts closed a quarter of
   the gap and saved 25% of the nodes, so they are kept for larger groups. At
   Q = 2, branching (item 3) and finding (item 4) come before further cut work.
3. Branching. Ryan-Foster branching on the pair of units with the largest
   fractional mass in the volume algorithm's averaged primal x-bar, same group
   or not (the pair rule of Olariu and Frasinaru, Prop. 4.2, pp. 469-470),
   against the present rule (the uncovered unit with the fewest open groups).
   Then strong branching, a few volume steps per candidate child scored by the
   product rule, with the number of candidates set by an estimate of tree size
   (You, Yang, Wang and Yin, SSRN 4630549, sections 3 and 5). Branching rules are
   compared with a fixed incumbent and cuts at the root only.
4. Finding. POPMUSIC over the whole incumbent: each pass splits its groups into
   disjoint clusters by the centroid of their markets' pretest paths, re-solves
   each cluster exactly with the tree, warm-started, and grows the cluster size
   until one cluster is the arm (Bijiga, Warwicker and Rebennack, Networks 2026,
   Algorithm 1, p. 12; after Ribeiro, Hansen, Taillard and Voss 2002). Re-covers
   of 48 markets reached the optimum at 50 markets where moves of 2 to 6 groups
   found nothing.

Measured, 2026-11-27: items 1, 3 and 4, and the relaxation. Every run is
single-threaded and alone on the machine, on the seasonal simulated arms
(`make_seasonal_sales_panel`, seed 0, 42 pretest periods), with the optimum as a
fixed incumbent unless stated. Node and time ratios are against the library's
tree on the same arm.

Finding (item 4). POPMUSIC as written above (clusters grown by 8 markets from
16, at most 3 passes per size, each cluster re-covered by the tree under 2
million nodes, seed 0) reached the 50-market Q = 2 optimum, 5.405856, from the
start design 5.875812 in 7.3 s, through clusters of 48 and 56 markets. At 120
markets and Q = 2, from the start design 10.032762, clusters of 16 to 72 markets
improved nothing: the start design is optimal inside every cluster those passes
formed. Clusters
of 80 reached 9.938, 88 reached 9.284, 96 to 104 reached 9.068 and 112 reached
9.041550 after 1,519 s, 8.85% above the root bound 8.306326 and below the best
design any earlier method found (9.042264). At this size finding is solved; the
proof is not.

Branching (item 3). Ryan-Foster branching on the pair with the largest
fractional mass in x-bar, or the mass nearest 1/2, with and without a cap on
pair levels and a minimum count of open groups, finds and proves every optimum,
but its best variant per arm against the unit rule is: 0.51x the nodes and
1.99x the time at 20 markets and Q = 4, 1.34x and 1.24x at 36 and Q = 3, 1.15x
and 1.13x at 40 and Q = 2, 0.99x and 1.01x at 40 and Q = 3, 1.26x and 1.20x at
50 and Q = 2. The unit rule is multi-node branching on one cover row, which Cho
and Linderoth find holds its own on dense set partitioning (30 wins of 55 on
dense small pure-partitioning instances, ICS 2015, Table 1, p. 129), and groups
of 2Q of n markets are dense. Choosing the unit by the gap mass of its open
groups, in place of their count, is never better.

Strong branching (item 3) has nothing to save here: a child that survives
fixing stops its volume steps once its bound passes the incumbent. Its zero-step
form does save nodes, as a stronger fixing rule. Taking group j removes every
open group that meets it, so at the parent's multipliers the child's bound is
L + max(rc_j, 0) plus the negative reduced costs of the open groups clashing
with j (each reduced cost taken at its upper bound, so the rounding stays on the
safe side). Dropping the children that bound rules out gave 0.75x the nodes and
0.77x the time at 40 markets and Q = 3, 0.82x and 0.88x at 60 and Q = 2, 0.80x
to 0.94x the nodes at the other arms (time 0.95x to 1.3x, on runs under half a
second), and at 120 markets
8% more time a node (169.9 against 156.7 us). It is a constant factor against a
tree that grows 12 to 14 times for each percent of gap, and is not built. A
build must copy the clashing groups' ids before the fixing loop, which compacts
the open list in place: a scratch version that read them from the list after
compaction proved a design that is not the optimum at 40 markets and Q = 2.
Column dominance (reduction 4 of Garfinkel and Nemhauser, as Cacao et al. state
it, p. 7: drop a group that costs at least some partition of its markets into
other groups, valid here since the cardinality row is sum x >= k) removes
nothing at Q = 2 (no group at 50 or 120 markets is dominated by a two-way split);
at 40 markets and Q = 3 it covers 6.2% of the pool but none of the groups
elimination keeps.

Tolerance and iterative cutoff (item 1). Rounds at the cutoff root bound times
1.01^i, each proving no design lies below its cutoff, cost 1.9x to 3.4x the
plain proof in total on the arms with known optima (40 markets Q = 3: 18 rounds,
22.9 s against 8.5 s), as expected, since the last round is the plain proof. The
gain is a proved lower bound that rises during the run. At 120 markets and
Q = 2 (12 million nodes a round at most):

| cutoff over the root bound | nodes | seconds |
|---|---|---|
| +1.00% | 503 | 0.06 |
| +2.01% | 7,065 | 1.3 |
| +3.03% | 87,963 | 19.9 |
| +4.06% | 1,229,329 | 258 |
| +5.10% | stopped at 12,000,000, 2 of 412 first-level branches done | 2,071 |

So after 40 minutes every design costs at least 8.643596, and against 9.041550
the gap is certified at 4.6%. A time-limited plain search certifies only the root
bound, since depth-first search keeps its shallowest open node there. At about
13 times the nodes per percent, a 3% certificate (the bound at 8.778) is hours
away and a 1% certificate (8.952) is out of reach.

The relaxation, measured. Three relaxations past the column LP:

- An LP over pairs of disjoint groups (plus at most one single group, which
  every design splits into) closes 0.0% of the gap at 36, 40 and 50 markets and
  0.8% at 20 markets and Q = 4: the root solution already decomposes into
  disjoint pairs.
- A group's cost is its between-halves scatter, so a design costs
  W(groups) - W(halves), W the within-cluster sum of squares (checked on every
  quadruple to 1e-13). With the Peng-Wei matrices of both partitions, psd,
  nonnegative, rows summing to 1, nested (Z_h - Z_g psd, Z_h <= 2 Z_g), and
  triangle cuts on both, the SDP sits 60 to 73% below the optimum at 24 to 40
  markets, against 15 to 32% for the column LP, and violates almost no cut.
- Rank-1 and subset-row cuts close 2 to 9% (above), root clique cuts 14%.

The cause is the cost. On the same panels and group shapes the clustering cost
of the MSSC literature (within-group scatter) leaves a column LP gap of 2.6%,
1.9% and 4.1% at 24, 32 and 40 markets, against 31.7%, 16.7% and 14.8% under
PANGEO's cost. Under PANGEO's cost a market lies in a median 75 to 146 groups
within the integrality gap (3 to 4 under the clustering cost), the root LP is
fractional everywhere in one piece over the arm (15 to 18 separate pieces under
the clustering cost), and its groups' markets lie as far apart as random markets
(0.88 to 0.95 of the mean distance, 0.24 to 0.33 under the clustering cost).
Every PANGEO group of four costs less than its best cover by two pairs (median
ratio 0.137). A group of four is cheap when two pairs have nearly equal sums,
however far apart its markets, so each market belongs to many nearly cancelling
groups, and the LP spreads its weight over them where a design must find
disjoint ones. That is the structure of vector number partitioning, where no
strong relaxation is known: the ILP relaxation is "natural, but not tight"
(Kojic, Comput. Math. Appl. 60 (2010), p. 2306), exact anticlustering stops near
30 to 70 items (Papenberg and Klau, Psychol. Methods 26 (2021), preprint
Table 1, p. 21), and complete Karmarkar-Karp prunes with a scalar bound that has
no vector form (Mertens, arXiv cs/9903011). The MSSC column LP is tight in
practice (du Merle et al., SIAM J. Sci. Comput. 21 (2000), p. 1498; Aloise,
Hansen and Liberti, Math. Program. 131 (2012), Tables 2 to 13, pp. 211 to 216)
because its cheap groups are local, and the Peng-Wei SDP weakens as clusters
multiply (Piccialli, Sudoso and Wiegele, SOS-SDP, arXiv 2104.11542v3, p. 29).

What follows. Past about 60 markets at Q = 2 the deliverable is the best design
with a certified gap: POPMUSIC for the design, the iterative cutoff for the
bound. A search over halves (once the halves are fixed, pairing them into groups
is a minimum-weight perfect matching, Edmonds) is the one exact idea left, and
it changes the algorithm, not the bound.

The search over halves, measured 2026-12-05 (`rlt_ipm/halves.py`). At the root
it has the column LP's bound: a group's cost is its cheapest split, so the LP
over splits has the group LP's value, and requiring the halves to be a matching
of markets adds only odd-set inequalities, rank-1 cuts of the kind measured
above. So it was measured as an algorithm: a proof tree from the optimum that
branches on halves, bounded by HiGHS at every node, whose leaves (every
market's half fixed) are solved by Edmonds' matching
(`matching.min_weight_matching`). The baseline is the group tree of
`lp_tree.py` with no cuts, on the same LP code. Seasonal arm, seed 0, Q = 2;
nodes to prove the optimum:

| Markets | Group tree | Halves, a child per half of one market | Halves, one half fixed or forbidden |
| --- | --- | --- | --- |
| 24 | 404 | 396 | 425 |
| 40 | 2,307 | 2,892 | 3,483 |

No node reached a leaf. Every node closed on its LP bound, or on an integral LP
solution (the optimum's, once per tree), before its halves were all fixed: the
deepest fixed 9 of the optimum's 12 halves at 24 markets and 13 of its 20 at
40. The matching, the one part of the idea the column LP lacks, never ran.
Fixing a half removes fewer columns than fixing a group, so the halves trees
run deeper (14 levels against 9 at 40 markets) and place more nodes. Like the
other trees, the halves search is bounded by the column LP's gap, and it is
closed here.

Built and measured after the certified gap, 2026-11-27. Items 1 and 4 are in
the library: the iterative cutoff as the certified gap of a capped proof
(#1188) and POPMUSIC before it (#1190).

POPMUSIC in the library. Inside `solve_exact` POPMUSIC starts from the capped
proof's design, not from the start design. On the 120-market Q = 2 arm with
every default it lowered the design from 9.440014 to 9.208466 with its whole
12 million node budget (17 passes, 47 subproblems, 6 of them improving), and
the certified gap fell from 8.44% to 6.13% against the dual bound 8.643596
(4,717 s single-threaded). The 9.041550 above came from the prototype, which
had no total node budget. With the library's settings from the start design
10.032762 the budget runs out inside the pass at 104 markets, at 9.123795
(17 passes, 7 improving subproblems); with no total budget the library's passes
end by themselves after 20,552,996 nodes and 2,353 s at 8.992652, below
9.041550 and the best design known for this arm (2026-12-05, single-threaded,
seed 0, 2 million nodes a tree). Clusters of 16 to 72 markets improve nothing,
so every productive tree is one of 80 markets or more, and from 88 on each
stops at its cap with an improvement. A 1 million node cap a tree reaches every
size within 12 million nodes and ends at 9.283308.

Every group a seed (2026-12-05, `claude/pangeo-popmusic-seeds`). The partition
above forms about n / dim clusters a pass, one at 72 markets of 120, while the
seasonal arm's 30 groups can seed up to 30 distinct ones. The cluster metric is
not the lever: the start design and the 8.992652 design differ in one connected
block of 112 markets, so no metric captures the move in a cluster below 120.
Directly from the start design, every group seeding a 72-market cluster found 8
of 25 distinct clusters that improve (the best by 0.29), where the partition
tried one. The library now seeds a cluster from every group of the design, the
groups a cover brings in seed in the same pass, and a cluster searched before at
the same floor with no cover taken is skipped (its tree has the same subproblem,
the same incumbent bound and a node limit no larger, so it finds no cover).
Single-threaded, every default, timings with four single-threaded runs sharing
four cores:

| Arm | Partition | Every group a seed |
| --- | --- | --- |
| Seasonal 120, Q = 2: start design after POPMUSIC (12M nodes) | 9.123795 | 8.991419 |
| Seasonal 120: certified gap at the end (dual bound 8.643596) | 5.26%, 4,639 s | 3.87%, 4,874 s |
| Retail 120 (Masini and Medeiros), Q = 2: POPMUSIC nodes, seconds | 132,537, 491 s | 145,515, 655 s |
| Seven 75-airport Q = 2 arms: POPMUSIC nodes, seconds | 480,801, 301 s | 713,500, 516 s |
| Seven 75-airport Q = 2 arms: whole solves | 1,202 s | 1,407 s |

The retail arm ends at the same design either way (1,028,211.85) and every
airport arm at its optimum, so there the seeds cost time and buy nothing: 33% on
the retail arm's POPMUSIC and 17% on the airport solves. The seasonal design is
below the partition's uncapped 8.992652 within the default budget. Without the
skip the retail arm placed 204,981 nodes, the repeats being trees of 88 to 112
markets at 25 to 35 s each; with it, 208 repeated clusters are skipped.

Negative result: returning every group of an improved cluster to the seeds, the
ones the cover kept as well as the ones it brought in, reached 8.928026 on the
seasonal arm, the best design known for it, and the retail arm's design in
131,963 nodes (634 s). On the 75-airport freight arm it placed 551,818 nodes in
1,252 s, against 245,658 in 118 s, and the seven airport solves took 2,550 s.
The two rules run the same trees until the first cover that keeps a group of its
cluster; after that they draw different seeds.

Two more relaxations, on the 40-market Q = 2 seasonal arm (optimum 4.889056,
column LP 4.165353, 14.80% below):

- Overlapping blocks. Blocks of r markets, each priced exactly over the
  patterns its markets can take, give a relaxation that is exact on every
  block (r-neighbourhood-exact in the sense of Eisenbrand, Fiorini, Rohwedder
  and Wei, arXiv 2607.09222, section 3.1, p. 7, and Lemma 4, p. 8). A
  subgradient method on the multipliers closed 11.1% of the gap with blocks of
  3 markets (49 blocks, bound 4.245502 after 873 s) and 11.5% with blocks of 4
  (20 blocks, 4.248411 after 4,174 s), 13.1% below the optimum either way:
  about 0.3 points of gap for each market added to a block. Column generation
  over the same blocks stalled on degenerate duals.
- RLT level 1 in Sherali and Lee's numbering (products of two groups,
  their SPP_1, eqs. (12)-(14), p. 158; labelled RLT-2 in this roadmap for the
  degree of its products) (Sherali and Adams, in Du and Pardalos (eds.), Handbook of
  Combinatorial Optimization, vol. 1, Kluwer 1998, pp. 479-532). For set
  partitioning the first two levels already capture published valid
  inequalities (p. 493), and a product of two groups that share a market is
  zero (p. 506), after Sherali and Lee (Discrete Appl. Math. 68 (1996)). The
  build keeps a variable for each pair of disjoint groups whose reduced costs
  fit in the gap and multiplies each cover row by each kept group: 199,142
  pairs and 50,621 equality rows. Its LP bound is 4.623153, 5.44% below the
  optimum, closing 63.3% of the gap, in 8,392 s with HiGHS's interior point
  method (the simplex stalled). On the 20-market Q = 4 arm it closes all of the
  31.60% gap in 0.4 s. It is the only relaxation measured here that closes most
  of the gap, but one root LP at 40 markets takes 2.3 hours and the pair count
  grows with the square of the pool, so as a node bound past 100 markets it is
  out of reach. It is the target a cheaper bound would have to approximate.
  Taken up in "Measured: solving the pair relaxation" below: its cuts in the
  group variables reach a third of the gap in a minute at 40 markets, and no
  use of them shortens the proof.

Grouped panels prove. When the markets fall into latent groups that share
their time paths or loadings, the column LP is close and the proof finishes,
at 120 markets too (Q = 2, every default, single-threaded):

| panel | markets | column LP below the optimum | result |
|---|---|---|---|
| exact-group factor model (4 groups, 4 factors, T0 = 60) | 40 | 1.66% | proved; RLT-2 closes all of it in 8 s |
| the same | 50 | 1.37% | proved; RLT-2 closes all of it in 1,004 s |
| grouped fixed effects (a time path per group plus noise), 3 groups of 18 / 18 / 24, T = 25, noise sd 0.5 / 1.0 | 60 | 4.31% / 4.58% | proved in 9 s / 27 s |
| the `classo` package's sample data (github.com/zhan-gao/classo), 18 / 18 / 24 markets of its three groups, T = 25 | 60 | 3.67% | proved |
| Liao, Shi and Zheng, "A Relaxation Approach to Synthetic Control" (arXiv 2508.01793v3), section 5.1, exact groups, J = 120, K = 4, r = 4 | 120 | 1.76% | proved in 10,306 s |
| the same, section 5.2, approximate groups | 120 | 1.93% | proved in 8,248 s |

Against 8 to 26% on the seasonal arms, this is the cause above seen from the
other side: when the groups are latent clusters, the cheap groups of four are
local, as under the clustering cost, and cancellation across distant markets
has little room. The general-loading design of the same section 5.3 (every
market's loading drawn on its own) was stopped by a machine restart and is not
measured.

### Phase 3c: the exact path's speed, and when it stops (added 2026-12-15)

The request behind #1340 to #1346: the exact path as fast as it can be made end
to end, with designs that cannot be optimal pruned as early as possible, so
that the proof does less work. The rule for every change: no bench arm slower
than main, on a warm numba cache and for the first solve on an empty one, with
the same proved optimum.

Landed: the root LP's pricing compiled, the same rounds bit for bit (#1340);
the volume step's passes fused, with step rules for a node's fifty steps
(#1341); a gap target at or below the root bound proves at once (#1342); the
scorer skips the splits a rigorous Gram bound rules out (#1343); POPMUSIC
searches each cluster over the groups a cheaper design can hold (#1344); the
cover search keeps each unit's count of open groups (#1345); the proof drops a
group once the root's multipliers put every design through it at the target,
the path budget (#1346); the scorer takes 256 groups a call, and each
streamed pass after the first rules a group out before scoring it once the
duals put its cost past what the pass reads (#1348); the volume step reads
one packed layout at every group width (#1360, item 6).

Where the time goes on main at 42631fe9f, on the twelve arms these pull
requests were measured on: `solve_exact` with its default budgets, one thread
for every library, the numba cache warm, the faster of two runs, with other
jobs on two of the machine's four cores. Every arm ends at its proved optimum.
Shares are of the solve's time; the rest is mostly the first MIP (below).

| arm | Q | solve (s) | scoring | root LP | start | POPMUSIC | proof | rest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal 40, random walk | 2 | 0.32 | 17% | 12% | 28% | 13% | 28% | 1% |
| GeoLift window 4 | 2 | 0.99 | 2% | 4% | 18% | 66% | 8% | 1% |
| GeoLift window 6 | 2 | 1.71 | 1% | 2% | 13% | 1% | 18% | 65% |
| GeoLift window 5 | 2 | 3.45 | 1% | 1% | 6% | 13% | 79% | 0% |
| GeoLift window 15 | 2 | 3.97 | 1% | 1% | 5% | 4% | 89% | 0% |
| seasonal 60, AR(1) | 2 | 3.36 | 9% | 3% | 4% | 56% | 27% | 0% |
| seasonal 60, random walk | 2 | 7.09 | 4% | 2% | 3% | 58% | 33% | 0% |
| seasonal 32, random walk | 3 | 1.19 | 64% | 18% | 11% | 0% | 6% | 1% |
| seasonal 36, random walk | 3 | 2.30 | 69% | 19% | 7% | 1% | 3% | 1% |
| GeoLift window 4 | 3 | 1.23 | 65% | 21% | 4% | 2% | 7% | 2% |
| seasonal 40, random walk | 3 | 6.82 | 44% | 13% | 7% | 1% | 34% | 1% |
| seasonal 40, AR(1) | 3 | 4.35 | 71% | 12% | 8% | 0% | 7% | 1% |

Why the request has no end of its own. The proof's tree is as large as the
column LP's gap makes it: it grows 12 to 14 times for each percentage point of
gap (phase 3b), and no relaxation measured in phase 3b closes the gap at a cost
a node can pay. Per-node speed and pruning rules such as the path budget are
constant factors on that tree. A proof twice as fast reaches about 0.27 points
more gap (log 2 / log 13), against gaps of 8 to 26% on the seasonal arms, so it
proves the panels that prove sooner and leaves the set of panels that prove
nearly where it was. Each constant factor can be chased further, so "as fast as
it can be made" has no point that can be shown to be the end. The phase ends on
the flag below instead.

The open items, in order:

1. Exchange dominance in the proof's tree (branch
   `claude/pangeo-exchange-dominance`, built). Among the pairs of disjoint
   groups whose reduced costs fit the path budget, a pair is kept off every
   path once another split of its union is certified cheaper. Against the same
   tree without the flags, the proof took 0.41 and 0.40 of the time on GeoLift
   windows 5 and 15 and 0.91 on window 4 (paired medians of 7 runs); on the
   seasonal and Q = 3 arms fewer than a fifth of the pairs the gate draws are
   dominated, the tree makes no flags, and the time is unchanged within noise.
   Open before the merge: the end-to-end comparison with main on the twelve
   arms, and the first search on an empty cache, which took 23 to 27 s against
   main's 8 to 9 s, since numba compiled the flag kernels into the tree; with
   the gate called through numba's object mode, 11 to 13 s. The 2 to 4 s left
   are the gate's call site in the tree and its two helpers.
2. Scoring at Q = 3, 44 to 71% of the solve on the five Q = 3 arms: score only
   the groups the root bound can keep. The batch scorer (#1348) took the
   scoring stage to 0.57 to 0.63 of its time on these arms and their solves
   to 0.72 to 0.84; the stored pool still scores every group. Two proposals
   were closed by their measurements:
   - Caps for the streamed seed pass (branch `claude/pangeo-seed-caps`). A
     split costs at most its widest pair across the halves, so once every
     pair is read, a group whose pairs are all under a floor cannot raise the
     largest cost, and it is out once its splits are past the heap's bar. The
     pass took 1.10 s against 2.05 s on 40 seasonal markets at Q = 3 and
     5.93 s against 9.56 s on 52 (medians of three processes), with the same
     groups and largest cost. On 52 markets, the first size past the column
     limit, a solve with the caps and one without did the same work (13 LP
     rounds, 712,760 survivors, a proof of 453,405 nodes, the same optimum)
     in 216 s and 246 s. Their first round, the seed pass and the first LP,
     took 6.6 s against 12.2 s, and the other 24 s of the difference fell in
     stages the caps do not change, so the caps save 4 to 6 s, about 2% of
     the solve. From an empty numba cache the first stored pool took 3.82 s
     against 3.43 s and the first streamed pass 10.79 s against 8.87 s
     (medians of six): the caps add three compiled functions to the pass and
     a third cap to the batch scorer that every pass compiles.
   - Enumerating only the groups whose dual sum lets them in. Every cost is at
     least 0, so a group enters a pricing round only if sigma plus its
     markets' duals exceeds the negated heap bar, and with the markets sorted
     by dual a depth-first enumeration could cut whole subtrees. At the root
     LP's duals on 40 markets, the final bar leaves 204 to 4,848 of the 4.6
     million groups in the first three rounds, but 96 to 99% in rounds 7 to
     11, where the heap does not fill and the bar stays at the tolerance:
     the rounds that read every group's estimates would still enumerate
     nearly all of them.
3. POPMUSIC, 56 to 66% of the solve on the two seasonal 60-market arms and
   GeoLift window 4: its subproblems' budgets, measured first by where its
   nodes go. Measured: the budgets are closed, and the proof now starts from
   a search's design with POPMUSIC kept for a proof stopped by its limit
   ("Item 3, POPMUSIC: the proof starts from a search's design").
4. The first MIP. On GeoLift window 6 the quick search ends without a design,
   HiGHS solves the partitioning MIP over the kept groups for a start (`mip.py`,
   `_run_highs`: 58% of the solve's stack samples, about 1.1 of 1.7 s), and the
   volume tree then proves the optimum from that design in 0.3 s. A start from
   the tree itself serves this phase and the decision to drop HiGHS (Solver
   options, item 3).

5. The group-count split (round 3 of the bound search, branch
   `claude/pangeo-count-split`, built). Every design has k or at least k + 1
   groups; a design of exactly k groups holds groups of n - 2Q(k - 1) to
   n - 2(k - 1) markets only, so that side's tree drops the rest, and the
   other side is bounded by L + sigma at the root's duals and then by its own
   LP with an elastic count row. A gate reads the root LP and splits where it
   can pay. Measured against main at 7adbc6bfe, single-threaded, alone on the
   machine, three interleaved warm repeats, the same design on every arm:
   GeoLift window 4 took 0.93 s against 3.10 s (proof 440,373 nodes to 305)
   and window 15 0.61 s against 1.27 s (64,569 to 149); windows 5 and 6 placed
   22 and 15 proof nodes against 387 and 252, where the proof is under 1% of
   the solve. The proof stage was never slower but on window 6, where the
   tail's LP (6 ms) replaced a proof of 252 nodes that took under 5 ms. The
   proof is the largest stage on three of the fourteen arms: those two
   windows, and seasonal 40 AR(1) at Q = 3 (47%), where the root LP puts no
   weight outside the k side's sizes and the gate leaves the proof unsplit,
   so the 10% clause holds on two of the three. On the other arms the split's
   medians were 0.964 to 1.037 of main's, inside the spread of an A/A run
   (main against a copy of main: 0.976 to 1.077 by median over three
   repeats), and the stage logs put each difference in a stage that runs
   before the split. The 52-market Q = 3 arm took 184.7 s against 184.1 s
   (two runs each); its final proof is unsplit (no_gain) and its 46 strata
   proofs placed 25,696 nodes against 25,994. Negative results: at 90
   markets and Q = 2 the k side's range is 2 to 4 and holds every group, so
   the split cannot change the proof there. Forcing the split on four arms
   where the gate says no_gain cut 0, 271, 391 and 842 proof nodes (seasonal
   40 AR(1) at Q = 3, 60 random walk, 40 random walk, 36 random walk at
   Q = 3) and added an LP of 7 to 56 ms on the last three; on the first, the
   arm where the proof takes the largest share, the proof placed 107,603
   nodes either way. The k + 1 side's plain LP had no point on three
   arms with every market covered (GeoLift window 6, a stratum of the
   52-market arm, a 20-market test panel) and its tree then ran at the root's
   duals; with the count row elastic, the LP closes all three.
6. The packed layout of the volume step (#1360, merged; from the 120-market
   round's agent F). At Q = 2 a node's first
   pricing copies each open group's cost to one array and its four markets,
   as places among the markets left, to one 64-bit word; every later pass of
   the node and its bound reads those two entries. In both layouts the pass
   over the groups writes its reduced costs by select and adds the negative
   ones after it, the support keeps its rows, and the bound adds its negative
   terms by select. The steps and bounds are the same bit for bit (the tests
   compare both layouts with the plain step on benign, ill-conditioned and
   generated nodes). Measured single-threaded, alone on the machine but for
   one counting job: the whole design on the 120-market seasonal arm took
   204.6 s against 402.7 s and on the 90-market one 162.7 s against 329.2 s,
   with every stage's nodes and work the same; at 120 markets the proof, both
   POPMUSIC calls and the certify rounds each took 0.49 to 0.50 of main's
   time. At Q = 3 the proof from the optimum took 0.92 to 0.98 of main's time
   on the five Q = 3 bench arms (medians of seven interleaved runs), and the
   52-market arm's final proof (712,760 groups, 453,405 nodes) 0.965 (four
   runs, every pair faster). One run of the whole 52-market design read
   197.0 s against 187.7 s, its proof 46.1 s against 39.7 s; the proof timed
   alone on the captured inputs did not repeat it. On an empty numba cache
   the first search compiles in main's time, 8.52 s against 8.57 s at Q = 2
   and 9.16 s against 9.20 s at Q = 3 (medians of fifteen paired runs, the
   paired differences' medians inside 95% intervals of about 0.5 s and 1 s
   either side). Two changes brought it there: the layout became a pair of
   tokens, one typed None, so numba prunes the other layout's code before
   typing (a runtime flag compiled both layouts into every tree, 2.6 s more
   at Q = 2); and constants handed to compiled helpers became int64, since
   an integer literal compiles its own specialization (one search compiled
   `_gam` five times, on main as well). The Phase 3c bench, twelve arms end
   to end (three processes an arm, five rounds each, the builds alternating),
   ran at 0.555 to 0.991 of main's time on the seven Q = 2 arms and 0.951 to
   1.020 on the five Q = 3 arms, the one above 1 with equal medians (0.959 s
   against 0.960 s). A process that solved Q = 2 and another Q, as
   automatic Q does, compiled both layouts' trees: on an empty cache a
   24-market Q = 2 solve followed by a 12-market Q = 3 one took 32.4 to
   34.0 s against main's 26.1 to 26.9 s (three paired runs). One packed
   layout for every group width closed it: the places past the fourth go four
   to a word in a second array, a slot past a group's width holds place m
   (multiplier +0, so it subtracts exactly), and one compiled tree serves
   every Q. The read-back of the support's members (`_take`) is inlined in
   numba's IR (`inline="always"`); as a plain compiled call LLVM did not
   inline it, and Q = 2 ran 1.30 to 1.51 times as long as the four-member
   layout. With it, the bench's twelve arms ran at 0.59 to 0.97 of
   main's time on the Q = 2 arms and 0.90 to 0.995 on the Q = 3 arms, the
   whole 120-market design in 241.5 s against 456.2 s and a 90-market one in
   214.7 s against 393.4 s, and the 52-market arm's final proof in 32.3 to
   39.9 s against 44.0 to 52.1 s. At Q = 2 the proofs from the optimum run
   at 1.01 to 1.20 of the four-member layout's time (three sets), the price
   of one tree for every Q. On an empty cache the first search over a
   16-market pool compiles in main's time (10.10 s against 10.16 s at Q = 2, 10.09 s against 9.69 s at
   Q = 3, the paired differences inside their 95% intervals), and the
   Q = 2 then Q = 3 process compiles the tree once. A whole first solve
   compiles more. `_volume` took 2.7 to 3.1 s against main's 2.0 to 2.1 s,
   most of the difference in numba's lowering (1.0 to 1.2 s against 0.55 to
   0.58 s), and the first solve on an empty cache of the twelve bench arms
   took a median 0.9 s longer (48 paired runs, the builds' order alternated,
   95% bootstrap interval 0.6 to 1.6 s; 10 of the 12 arms slower, the
   seasonal 60-market random-walk arm 1.7 s faster). The bar's cold condition
   fails; the author merged it with that cost. Places read as unsigned
   indices, which numba lowers without the negative-index check, cut
   `_volume`'s compile to 2.46 s and its lowering to 0.68 s (two runs; the
   same values index the same entries), not yet timed warm: the open lead for
   the cold cost.

The bar, for these items and for any later proposal: a change ships when a
measured prototype saves at least 10% of the solve's time on each arm where its
stage takes the largest share, and leaves no arm slower, warm or cold. On
identical work the proof's paired medians differed by up to 7% on these arms
(seasonal 60, AR(1), 5 runs), so a smaller gain cannot be told from noise
without many more runs, and does not repay its code, tests and mutants. An item
whose prototype misses the bar is closed, with its measurement recorded here as
a negative result.

The flag. Phase 3c is done when:

1. Each item above is merged or closed by its measurement.
2. Each of the twelve arms solves at least as fast as on main at 42631fe9f,
   single-threaded, with the same optimum, on a warm cache and for the first
   solve on an empty one.
3. The table above is measured again on the final main, alone on the machine,
   and recorded here.

After the flag the phase reopens for two things only: a bound, a relaxation
that closes a material share of the column LP's gap at a cost a node can pay,
since that changes which panels prove where a constant factor does not; and a
panel shape the twelve arms do not hold whose solve is dominated by a stage they
never show. Past about 60 markets at Q = 2 the deliverable stays the design with
a certified gap (phase 3b).

#### The flag, measured on final main (added 2026-12-24)

Final main is 3e2a404f4, after the band walks (#1414); the baseline is main at
42631fe9f. Both run `solve_exact` with its default budgets, one thread for
every library, each process pinned to one core. Every run of every arm, warm
or cold, on either commit, ends at the same design and cost with status
`optimal`.

| arm | Q | 42631fe9f (s) | 3e2a404f4 (s) | ratio, median | ratio, slowest round | first solve, 42631fe9f (s) | first solve, 3e2a404f4 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal 40, random walk | 2 | 0.40 | 0.28 | 0.69 | 0.88 | 21.8, 27.4, 27.7 | 48.3, 49.4, 40.9 |
| GeoLift window 4 | 2 | 1.31 | 0.86 | 0.67 | 0.75 | 23.2, 22.1, 22.2 | 44.4, 38.4, 35.6 |
| GeoLift window 6 | 2 | 2.77 | 0.79 | 0.29 | 0.46 | 31.3, 28.1, 30.4 | 40.6, 46.4, 47.5 |
| GeoLift window 5 | 2 | 5.32 | 0.85 | 0.16 | 0.23 | 25.8, 30.1, 24.3 | 47.9, 42.7, 38.1 |
| GeoLift window 15 | 2 | 6.37 | 0.65 | 0.10 | 0.14 | 28.5, 29.9, 26.0 | 44.5, 53.7, 41.4 |
| seasonal 60, AR(1) | 2 | 5.29 | 3.74 | 0.57 | 0.75 | 27.0, 33.9, 28.7 | 47.5, 49.6, 40.8 |
| seasonal 60, random walk | 2 | 10.59 | 6.35 | 0.56 | 0.83 | 28.4, 42.2, 32.2 | 40.3, 52.4, 44.6 |
| seasonal 32, random walk | 3 | 1.70 | 1.23 | 0.67 | 0.80 | 26.3, 29.4, 23.6 | 48.1, 49.9, 42.6 |
| seasonal 36, random walk | 3 | 2.99 | 2.24 | 0.66 | 0.91 | 36.1, 24.8, 32.9 | 52.2, 55.3, 38.1 |
| GeoLift window 4 | 3 | 1.80 | 1.13 | 0.63 | 0.80 | 31.1, 27.0, 33.2 | 48.7, 51.2, 38.6 |
| seasonal 40, random walk | 3 | 9.60 | 6.30 | 0.65 | 0.76 | 35.2, 34.8, 30.5 | 51.0, 47.8, 41.1 |
| seasonal 40, AR(1) | 3 | 7.03 | 5.13 | 0.68 | 0.86 | 28.1, 31.2, 27.8 | 55.7, 52.2, 39.7 |

The warm columns: the two commits in one process, each its own copy of the
package with its compiled code loaded by two small solves before the clock,
the calls alternating, six rounds a process and three processes an arm. The
seconds are the median over processes of a process's median round, and the
ratio is final main's time over the baseline's in the same round, over the 18
rounds. The first-solve columns: the first solve of a process on an empty
numba cache, a new cache directory a run, three runs a commit with the order
alternating. For both, three arms ran at once on three of the machine's four
cores, and the host's speed moved by up to 1.5 times between rounds, so the
seconds compare within a row and a round only.

Warm, final main is faster in all 18 rounds of every arm: at 0.10 to 0.69 of
the baseline's time by the median, and at 0.91 in the slowest round of the
twelve arms. What these arms run that the baseline did not: the batch scorer
(#1348), the count split (#1355), the packed layout (#1360), the odd-set cuts
at the root (#1373), and the library's LP engine in place of HiGHS for the
root LP, the cut program, the tail LP and the partition program (#1377 to
#1384, #1406).

Cold, final main's first solve is slower in all 36 pairs, by a median of
16.0 s (95% bootstrap interval of the median 13.4 to 19.8 s). Numba's compile
events put the cost in the LP engine. On three arms run alone on a core
(seasonal 40 random walk and GeoLift window 6 at Q = 2, seasonal 32 random
walk at Q = 3) the first solve took 41.5, 35.1 and 39.6 s against 27.2, 20.1
and 24.4 s, of which 40.5, 33.8 and 38.1 s against 26.2, 17.7 and 22.6 s
compiling. `cover_simplex` accounts for 13.8, 11.7 and 11.7 s of the 14.3,
14.9 and 15.2 s differences, over 24 or 25 compiled functions: `_dual` takes
4.8 to 6.2 s and `_primal` 2.6 to 3.1 s. The odd-set passes add 1.2 and 1.6 s
on the two Q = 2 arms and the tree 0.7 to 1.6 s. At the baseline these LPs
went to HiGHS through scipy, which compiles nothing. The cost falls once an
installation: numba keeps the compiled code on disk, and a later process
loads it, as the warm columns do.

Where the time goes on final main, the table at the head of this phase
measured again: one process a run with the stages timed from outside, alone
on the machine, the faster of two runs. A stage is charged its own time less
the stages called inside it. "Cuts" is the odd-set cut program
(`oddset.cut_root`). The first MIP ran on no arm.

| arm | Q | solve (s) | scoring | root LP | cuts | start | POPMUSIC | proof | rest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal 40, random walk | 2 | 0.28 | 15% | 5% | 7% | 39% | 13% | 21% | 0% |
| GeoLift window 4 | 2 | 0.81 | 2% | 1% | 3% | 27% | 66% | 1% | 0% |
| GeoLift window 6 | 2 | 0.65 | 3% | 1% | 3% | 78% | 12% | 3% | 0% |
| GeoLift window 5 | 2 | 1.12 | 2% | 1% | 3% | 36% | 56% | 2% | 0% |
| GeoLift window 15 | 2 | 0.51 | 4% | 2% | 4% | 59% | 28% | 3% | 0% |
| seasonal 60, AR(1) | 2 | 2.35 | 10% | 2% | 1% | 7% | 54% | 26% | 0% |
| seasonal 60, random walk | 2 | 4.92 | 5% | 1% | 0% | 5% | 63% | 27% | 0% |
| seasonal 32, random walk | 3 | 0.91 | 61% | 14% | 0% | 17% | 1% | 7% | 1% |
| seasonal 36, random walk | 3 | 1.65 | 68% | 15% | 0% | 11% | 1% | 3% | 1% |
| GeoLift window 4 | 3 | 0.85 | 68% | 16% | 0% | 6% | 3% | 7% | 1% |
| seasonal 40, random walk | 3 | 6.70 | 50% | 9% | 0% | 14% | 1% | 25% | 1% |
| seasonal 40, AR(1) | 3 | 3.28 | 65% | 12% | 0% | 12% | 1% | 9% | 1% |

The largest stage is the start design on three arms (seasonal 40 at Q = 2 and
GeoLift windows 6 and 15: 39%, 78% and 59%), POPMUSIC on four (GeoLift windows
4 and 5 and the two seasonal 60-market arms, 54 to 66%) and scoring on the
five Q = 3 arms (50 to 68%). The proof is the largest on none: 1 to 3% on the
four GeoLift windows at Q = 2, where the count split runs both sides, 21 to
27% on the three seasonal Q = 2 arms and 3 to 25% at Q = 3.

The flag's three conditions:

1. Items 4, 5 and 6 are merged or gone: the first MIP runs on none of the
   arms, and the count split and the packed layout are in (#1355, #1360).
   Item 2's batch scorer is merged and its two other proposals are closed; no
   proposal for it is open, and scoring is still the largest stage at Q = 3.
   Item 1, exchange dominance, is closed by the stage table. It speeds the
   proof alone, its flags fired on GeoLift windows 4, 5 and 15, and the proof
   is now 1 to 3% of those solves, so it can save at most 3% of a solve where
   the bar asks for 10%; on the other arms the tree made no flags. Its branch
   was not run again on final main. Item 3, POPMUSIC's budgets, is open and
   unmeasured, and POPMUSIC is the largest stage on four arms.
2. Warm, the condition holds on all twelve arms. Cold, it fails on all
   twelve, by the LP engine's first compile.
3. Recorded above.

The flag is not up. Two things remain: item 3, starting from where POPMUSIC's
nodes go on its four arms; and the engine's first compile, where `_dual` and
`_primal` are 7.5 to 9.3 s of the 14.3 to 15.2 s.

#### The flag's cold condition: the first compile is accepted (added 2026-12-25)

The author's decision on the cold half of condition 2: the first solve's added
compile on an empty numba cache is accepted, unless it can be brought under a
second. Measured on main at 3e2a404f4 (numba 0.68.1, llvmlite 0.50.0, Python
3.13), one thread, each process pinned to one core with the machine's other
three cores busy, so the seconds run above those of the entry above, taken
alone on a core. Each dispatcher's `compile` call is timed less the calls it
starts: a compile on a cache miss, a load from the on-disk cache on a hit.

| arm | cache | first solve (s) | later solves (s) | functions compiled | compiling or loading (s) | of which `cover_simplex` (s) |
| --- | --- | --- | --- | --- | --- | --- |
| GeoLift window 6, Q = 2 | empty | 49.5 | 0.72 | 156 | 48.6 | 17.4 |
| GeoLift window 6, Q = 2 | left by that run, three new processes | 1.48, 1.65, 1.64 | 1.04, 1.03, 1.03 | 0 | 0.49, 0.59, 0.56 | 0.04, 0.07, 0.06 |
| seasonal 32, random walk, Q = 3 | empty | 53.0 | 1.41 | 151 | 51.8 | 18.4 |
| seasonal 32, random walk, Q = 3 | left by that run, three new processes | 1.95, 1.87, 2.01 | 1.38, 1.35, 1.44 | 0 | 0.54, 0.54, 0.54 | 0.06, 0.05, 0.05 |
| GeoLift window 6, Q = 2, `NUMBA_OPT=0` | empty | 53.4 | 14.2 | 156 | 38.7 | 13.1 |

- Under a second is not reachable on an empty cache. `cover_simplex` compiles
  24 or 25 functions, `_dual` in 7.4 s and `_primal` in 4.0 s of the 17.4 s.
  With `NUMBA_OPT=0`, which sets LLVM's optimisation level to 0, the same
  functions still take 13.1 s (`_dual` 5.7 s, `_primal` 3.1 s): three quarters
  of the engine's compile is outside LLVM's optimisation passes, in numba's
  typing and lowering and in code generation, which no optimisation setting
  removes. A second is a fifteenth of the cost.
- A process that finds the cache populated compiles nothing. It loads
  `cover_simplex` in 0.04 to 0.07 s and all of PANGEO's compiled code in 0.49
  to 0.59 s, 0.37 to 0.43 s of that the scorer's kernels in `columns`. Its
  first solve runs 0.44 to 0.62 s over its later ones.
- Loaded code runs as fast as code compiled in the process. Across separate
  processes on the busy machine the later solves of GeoLift window 6 read 0.62
  to 1.01 s compiled and 0.69 to 1.04 s loaded, five and seven processes, so
  the two were paired in one process: the same
  source imported from the cached path and from a symlink to it, which misses
  the cache and compiles, the calls alternating over 12 rounds, three
  processes. Loaded over compiled by the paired median: 1.000, 1.000 and 1.058,
  the fastest rounds 0.636 against 0.641 s and 0.621 against 0.623 s in the
  second and third. The cached path imported twice read 1.005, 0.977 and 0.995,
  and identical work has read up to 7% apart on these arms.

So the compile is paid once an installation, and again when what the cache is
keyed on changes: the source file's time and size, numba's version, Python's
version and the processor (`numba/core/caching.py`). Every other process pays
the engine 0.04 to 0.07 s. Code compiled before installation would take wheels
built per platform, and the library ships one wheel of Python source.

The decision was put as a first compile of about 14 s, the whole difference of
the entry above, 14.3 to 15.2 s on a core alone: `cover_simplex` 11.7 to
13.8 s of it, the odd-set passes 1.2 to 1.6 s on the Q = 2 arms and the tree
0.7 to 1.6 s. Condition 2 now reads: each
of the twelve arms at least as fast as main at 42631fe9f warm, and on an empty
cache apart from that compile. Warm it holds on all twelve. On the three arms
whose first solve was broken down, what is left of the first solve after
compiling takes 1.0, 1.3 and 1.5 s against 1.0, 2.4 and 1.8 s at the baseline;
the other nine arms' first solves were not broken down.

The flag is not up. One thing remains: item 3, POPMUSIC.

#### Item 3, POPMUSIC: the proof starts from a search's design (added 2026-12-25, branch `claude/pangeo-proof-first`)

Main at 3e2a404f4, `solve_exact` with its default budgets, one thread for every
library, each process pinned to one core, Q = 2 unless a row says otherwise.
Work is counted in group visits (`search_work`), which a machine's speed does
not move; seconds were taken with other lanes on the machine and compare within
a row. Every arm below ends at the same design, cost and status under every
order and variant compared, unless said.

Where POPMUSIC's nodes go. POPMUSIC walks clusters of 16, 24, 32, ... markets
(`popmusic.improve`), each cluster an exact search for a cheaper cover of its
own markets. Its nodes fall in the largest one or two sizes the walk reaches.
The seven Q = 2 arms, medians of five rounds:

| arm | POPMUSIC (s) | solve (s) | clusters, improved | POPMUSIC's nodes | of them in the largest size (markets) | start / optimum | after POPMUSIC / optimum | proof's nodes after POPMUSIC | proof's nodes from the start design |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GeoLift window 4 | 0.540 | 0.814 | 11, 1 | 154,290 | 153,408 (24) | 1.058 | 1.000 | 28 | 534 |
| GeoLift window 5 | 0.368 | 0.660 | 18, 4 | 58,202 | 56,783 (24) | 1.066 | 1.016 | 307 | 924 |
| GeoLift window 6 | 0.067 | 0.624 | 16, 1 | 10,887 | 8,541 (24) | 1.037 | 1.021 | 357 | 603 |
| GeoLift window 15 | 0.141 | 0.490 | 19, 4 | 17,191 | 16,585 (24) | 1.059 | 1.000 | 295 | 1,168 |
| seasonal 40, random walk | 0.031 | 0.264 | 20, 2 | 1,993 | 1,878 (32) | 1.127 | 1.021 | 4,707 | 7,729 |
| seasonal 60, AR(1) | 1.179 | 2.234 | 60, 6 | 59,581 | 43,499 (56) | 1.133 | 1.008 | 29,598 | 76,254 |
| seasonal 60, random walk | 2.725 | 4.532 | 65, 9 | 139,190 | 82,810 (56) | 1.152 | 1.007 | 62,356 | 134,491 |

On the five Q = 3 arms POPMUSIC takes 0.005 to 0.043 s, improves no cluster,
and the proof's nodes are the same with it and without. At Q = 2 POPMUSIC
roughly halves the proof's nodes and costs more than the proof saves: in
visits, POPMUSIC and the proof from its design against the proof from the start
search's design, 8.74e7 against 4.79e5 (GeoLift 4), 5.78e7 against 1.19e6
(GeoLift 5), 9.32e6 against 1.08e6 (GeoLift 6), 2.08e7 against 1.32e6 (GeoLift
15), 2.49e8 against 1.93e8 and 5.92e8 against 3.92e8 (seasonal 60, AR(1) and
random walk). Seasonal 40 is the exception among the seven, 1.05e7 against
1.25e7.

The same comparison on 68 arms proved inside the proof's limits under both
orders, POPMUSIC first against `popmusic_node_limit = 0` (the proof from the
start search's design), one run an arm:

| panels | arms | markets | visits, POPMUSIC first | visits, proof from the start design | ratio | arms with fewer visits | seconds, POPMUSIC first | seconds, proof from the start design |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal (`make_seasonal_sales_panel`, T = 60, 42 pretest periods, random walk and AR(1) factors, seeds 0 to 3) | 38 | 32 to 80 | 3.52e10 | 2.23e10 | 0.63 | 33 | 299.3 | 208.3 |
| GeoLift windows 3, 4, 5, 6, 7, 8, 10, 12, 15, 20 | 10 | 32 | 1.76e8 | 4.59e6 | 0.03 | 10 | 3.3 | 1.8 |
| mixed sizes: 14 seasonal panels at lognormal levels (sigma 0.5, 1.0, 1.5), Walmart at 32 and 45 stores, retail municipalities at 40, 60, 75 and 90 | 20 | 32 to 90 | 3.57e9 | 2.11e9 | 0.59 | 20 | 34.3 | 23.6 |

Five seasonal arms take more visits from the start design: 40 markets, random
walk, seeds 0 and 2 (1.19 and 1.26 times; 0.27 against 0.28 s and 0.28 against
0.30 s, faster in seconds on both); 48 markets, AR(1), seed 0 (1.03 times; 0.32
against 0.35 s); 66 markets, AR(1), seed 0 (1.04 times; 10.5 against 8.9 s);
and 70 markets, AR(1), seed 0 (1.41 times; 25.1 against 13.1 s). A sixth is
slower in seconds on fewer visits: 70 markets, AR(1), seed 2 (0.96 of the
visits; 8.1 against 7.6 s). Two of the other 30 arms differ by 0.01 s or less
in the slower direction (GeoLift window 20 and a mixed panel of 50 markets).

A 39th seasonal arm, 90 markets on the random walk, is proved by the proof from
the start design in 172 s (1.99e10 of the proof's 2e10 visits), where POPMUSIC
first stops at its work limit, leaves the proof to stop at its own and ends in
the iterative cutoff after 492 s. Two arms stop the proof at its limit under
both orders and end optimal under both. There the new order runs POPMUSIC once,
on the capped proof's design; main runs it before the proof and again on the
capped proof's design, where it improved no cluster on either arm:

| arm | order | POPMUSIC (s) | proof (s) | iterative cutoff (s) | solve (s) | visits |
| --- | --- | --- | --- | --- | --- | --- |
| seasonal 90, AR(1) | POPMUSIC first | 58.9 | 142.0 | 137.3 | 339.9 | 4.40e10 |
| seasonal 90, AR(1) | proof first | 30.2 | 150.0 | 123.4 | 305.3 | 4.01e10 |
| seasonal 100, random walk | POPMUSIC first | 64.2 | 122.3 | 273.6 | 462.8 | 6.44e10 |
| seasonal 100, random walk | proof first | 39.9 | 123.6 | 273.8 | 440.3 | 6.09e10 |

Both orders return the same design at status `optimal` on each, in six cutoff
rounds on the 90-market arm and seven on the 100-market one. Main's POPMUSIC
column is its two runs together, before the proof and on the capped proof's
design.

Why the proof gains so little from POPMUSIC. Over the 69 arms the start
search's design costs 1.000 to 1.358 times the optimum, median 1.069 (seasonal:
median 1.133; GeoLift: at most 1.066; mixed sizes: median 1.001, at most
1.081). POPMUSIC reached the optimum on 49 of them (22 of 39 seasonal, 8 of 10
GeoLift, 19 of 20 mixed). On the 22 seasonal ones, the proof from the optimum
takes 0.021 to 1.000 of the visits of the proof from the start design, median
0.43, and POPMUSIC itself takes 0.044 to 5.6 times the visits of the proof from
the start design, median 1.1: an incumbent at the optimum saves the proof a
little over half its work at the median, and finding it by POPMUSIC costs more
than the whole proof.

The change. `columns._exact` runs POPMUSIC before the proof only when no search
of the solve holds a design: the proof's start is then the seed partition, or a
design handed in with nothing of the solve's own to bound it. A design the
start search or the window search holds, or a handed-in design that costs no
more than theirs, starts the proof as it is. POPMUSIC still runs on the design
of a proof stopped by its limit, before the iterative cutoff. Where the proof
ends, the solve is the `popmusic_node_limit = 0` solve visit for visit (478,757
on GeoLift window 4 and 12,533,659 on seasonal 40, random walk).

The twelve benchmark arms, the branch (main at 3e2a404f4 with this change)
against main. Visits from one run of each. Seconds from both in one process,
each its own copy of the package with its compiled code loaded before the
clock, the calls alternating, six rounds a process and two processes an arm
with main loaded first; the six arms that read within 4% of main were run for
two more processes with the branch loaded first. The seconds are each copy's
fastest round and the ratio is the median over every paired round:

| arm | Q | visits, main | visits, branch | ratio | main (s) | branch (s) | branch / main, median of paired rounds | rounds the branch is at least as fast |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal 40, random walk | 2 | 10,506,601 | 12,533,659 | 1.19 | 0.260 | 0.265 | 1.012 | 10 of 24 |
| GeoLift window 4 | 2 | 87,345,457 | 478,757 | 0.005 | 0.773 | 0.261 | 0.325 | 12 of 12 |
| GeoLift window 6 | 2 | 9,317,862 | 1,078,411 | 0.12 | 0.626 | 0.559 | 0.882 | 12 of 12 |
| GeoLift window 5 | 2 | 57,787,027 | 1,186,254 | 0.02 | 0.652 | 0.291 | 0.433 | 12 of 12 |
| GeoLift window 15 | 2 | 20,804,161 | 1,320,309 | 0.06 | 0.447 | 0.311 | 0.691 | 12 of 12 |
| seasonal 60, AR(1) | 2 | 249,364,450 | 192,808,732 | 0.77 | 2.216 | 1.936 | 0.902 | 11 of 12 |
| seasonal 60, random walk | 2 | 592,146,786 | 391,730,400 | 0.66 | 4.534 | 3.231 | 0.723 | 12 of 12 |
| seasonal 32, random walk | 3 | 10,400,918 | 10,268,996 | 0.99 | 0.868 | 0.867 | 0.996 | 14 of 24 |
| seasonal 36, random walk | 3 | 10,742,050 | 8,945,188 | 0.83 | 1.637 | 1.624 | 0.989 | 14 of 24 |
| GeoLift window 4 | 3 | 11,566,305 | 10,073,204 | 0.87 | 0.833 | 0.812 | 0.976 | 20 of 24 |
| seasonal 40, random walk | 3 | 294,769,897 | 291,512,603 | 0.99 | 4.899 | 4.952 | 1.018 | 10 of 24 |
| seasonal 40, AR(1) | 3 | 46,450,432 | 45,910,204 | 0.99 | 3.363 | 3.421 | 1.012 | 10 of 24 |

Every round of every arm ends at the same design and cost with status
`optimal`, and the branch's visits equal main's with `popmusic_node_limit = 0`
on all twelve. The four arms where POPMUSIC was the largest stage save 67 and
57% of the solve (GeoLift windows 4 and 5), 28% (seasonal 60, random walk) and
9.8% (seasonal 60, AR(1): 0.902 in this pairing, 0.837 in the pairing of main
against main with POPMUSIC switched off); GeoLift windows 6 and 15 save 12 and
31%. The bar asks for 10% on each of the four, and the AR(1) arm sits at it:
above in one pairing and a fifth of a point below in the other.

Three arms read 1 to 2% slower, by the median and by the fastest round. Two
long solves held the machine's other cores, and a copy's rounds of the same
solve ran from 4.9 to 8.4 s on seasonal 40 at Q = 3. Two copies of the branch's
own code under the same protocol (12 rounds an arm) read 0.998, 0.995 and 1.010
by the median on seasonal 36, seasonal 40 random walk and seasonal 40 AR(1) at
Q = 3, with single rounds from 0.84 to 1.31, and seasonal 36 at Q = 3 read
1.031 with main loaded first and 0.969 with the branch first: a 2% reading is
inside what identical code shows here. On the two Q = 3 arms the branch runs
the same proof (64,336 and 12,600 nodes) and omits POPMUSIC's visits, so it
does less work on both; in one copy of main with POPMUSIC switched off they
read 0.995 and 0.989. On seasonal 40 at Q = 2 the cost is real: the proof from
the start design takes 19% more visits than POPMUSIC and the proof from its
design, and main's stage times put the trade at 34 ms more in the proof for 31
ms less in POPMUSIC, about 3 ms on a 0.28 s solve. The bar's "no arm slower"
does not allow that 1%, and a difference that size is under the 7% the bar
itself gives as its noise.

Closed by measurement. The item proposed budgets for POPMUSIC's subproblems.
Each row below was measured on main with a prototype and is not built.

- A cap on the cluster size. POPMUSIC ended at clusters of d markets, for every
  d the walk reaches, total visits of POPMUSIC and the proof:

| arm | no POPMUSIC | d = 16 | 24 | 32 | 40 | 48 | 56 | 64 | 72 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GeoLift window 4 | 4.79e5 | 9.52e5 | 8.73e7 | | | | | | |
| GeoLift window 5 | 1.19e6 | 1.57e6 | 5.78e7 | | | | | | |
| GeoLift window 6 | 1.08e6 | 1.78e6 | 9.32e6 | | | | | | |
| GeoLift window 15 | 1.32e6 | 1.82e6 | 2.08e7 | | | | | | |
| seasonal 40, random walk | 1.25e7 | 1.25e7 | 1.27e7 | 1.05e7 | | | | | |
| seasonal 60, AR(1) | 1.93e8 | 1.93e8 | 1.93e8 | 1.93e8 | 1.95e8 | 1.87e8 | 2.49e8 | | |
| seasonal 60, random walk | 3.92e8 | 3.92e8 | 3.92e8 | 3.93e8 | 3.80e8 | 4.28e8 | 5.92e8 | | |
| seasonal 70, random walk | 1.38e9 | 1.38e9 | 1.35e9 | 1.35e9 | 1.20e9 | 1.26e9 | 1.36e9 | 2.60e9 | |
| seasonal 70, AR(1) | 2.33e9 | 2.33e9 | 2.33e9 | 2.33e9 | 2.34e9 | 2.49e9 | 2.81e9 | 1.66e9 | |
| seasonal 80, random walk | 2.35e9 | 2.35e9 | 2.35e9 | 2.35e9 | 2.35e9 | 2.68e9 | 2.69e9 | 1.20e9 | 3.24e9 |
| seasonal 80, AR(1) | 3.67e9 | 3.67e9 | 3.67e9 | 3.67e9 | 1.73e9 | 1.76e9 | 2.45e9 | 3.25e9 | 4.31e9 |

  The last filled column of a row is main's full walk. The cheapest cap is none
  on the four GeoLift windows and 32, 48, 40, 40, 64, 64 and 40 markets on the
  seasonal arms in the table's order. A cap of 40 halves the 80-market AR(1)
  arm and changes nothing on the 80-market random walk, which a cap of 64
  halves. On seasonal 70, AR(1), seed 0, the arm the new order slows most,
  every cap short of the full walk costs as much as no POPMUSIC or more. No cap
  or budget read from the arm's size separates the arms where POPMUSIC pays.
- Each cluster's tree bounded by the cluster's own LP multipliers and the path
  budget they give, in place of the bare tree. POPMUSIC's visits fell to 0.60
  (GeoLift 15: 1.23e7 against 2.04e7), 0.65 (GeoLift 5: 3.74e7 against 5.72e7),
  0.91 (seasonal 60, AR(1): 1.53e8 against 1.68e8) and 0.98 (seasonal 60,
  random walk: 3.95e8 against 4.03e8) of main's: on each arm still more than
  the whole proof from the start design.
- Each cluster solved as an arm is: its own root LP, odd-set cuts, count split
  and path budget. POPMUSIC's visits fell from 8.73e7 to 2.76e5 (GeoLift 4),
  5.72e7 to 5.19e5 (GeoLift 5), 8.55e6 to 1.16e5 (GeoLift 6), 2.04e7 to 4.10e5
  (GeoLift 15), 2.62e6 to 1.62e6 (seasonal 40), 1.68e8 to 1.30e8 and 4.03e8 to
  2.07e8 (seasonal 60, AR(1) and random walk), 1.27e9 to 1.59e8 (seasonal 70,
  AR(1)) and 1.55e9 to 1.41e9 (seasonal 70, random walk), and rose from 2.38e9
  to 2.44e9 on seasonal 80, random walk. Setting up a cluster's LP takes 4 to
  35 ms, 0.05 to 4.6 s an arm, and the solve is slower than the proof from the
  start design on nine of the ten arms: 0.33 against 0.27 s (GeoLift 4), 0.39
  against 0.30 s (GeoLift 5), 0.70 against 0.58 s (GeoLift 6), 0.44 against
  0.36 s (GeoLift 15), 0.45 against 0.36 s (seasonal 40), 3.4 against 2.2 s and
  8.0 against 5.6 s (seasonal 60), 29.7 against 16.5 s (seasonal 70, random
  walk), 37.6 against 27.4 s (seasonal 80, random walk). On seasonal 70, AR(1),
  seed 0 it is the fastest of the three, 9.0 s against 15.3 s for main and 23.7
  s for the proof from the start design.
- A cluster's bare tree first, and the armed search of the item above where the
  bare tree has not ended within a limit, at two settings of the limit. Total
  visits at the two settings against the proof from the start design: 1.03e6
  and 2.68e6 against 4.79e5 (GeoLift 4), 3.51e6 and 8.09e6 against 1.19e6
  (GeoLift 5), 2.97e6 and 7.50e6 against 1.32e6 (GeoLift 15), 1.66e6 and 2.97e6
  against 1.08e6 (GeoLift 6), 2.48e8 and 2.59e8 against 1.93e8 (seasonal 60,
  AR(1)), 4.49e8 and 4.85e8 against 3.92e8 (seasonal 60, random walk), 2.80e9
  and 2.49e9 against 1.38e9 (seasonal 70, random walk). Seasonal 40 takes
  1.05e7 and 1.09e7 against 1.25e7. Seasonal 70, AR(1), seed 0 takes 7.18e8 at
  the first setting and 2.61e9 at the second, against 2.34e9: the one arm it
  helps turns on the setting.
- The proof first under a small limit, then POPMUSIC and the proof again where
  the first leg did not end. A first leg of 16 million visits ends the proof on
  GeoLift window 4 (4.79e5 visits in all, the proof from the start design) and
  on seasonal 40 takes 1.72e7 visits against 1.05e7 for main: the second proof
  repeats the first leg's work.
- POPMUSIC on a capped proof's design given the budget of the run the new order
  skips as well as its own (both of POPMUSIC's limits doubled), so that a
  capped arm spends on POPMUSIC what main spends. On the two capped arms both
  orders prove it takes more visits than either order: 4.48e10 against 4.01e10
  (proof first) and 4.40e10 (main) at 90 markets, AR(1), and 6.59e10 against
  6.09e10 and 6.44e10 at 100 markets, random walk. The cutoff rounds take the
  visits they take with the proof first (1.562e10 and 3.585e10), so the second
  budget buys those two arms nothing. At 120 markets (below) it returns
  certified gaps of 2.09, 4.70, 5.57 and 5.10% against the proof first's 2.30,
  4.74, 5.57 and 5.10% and main's 2.09, 5.30, 5.45 and 4.40%, for main's
  visits. Under this phase's bar it is closed: it saves time on no arm and adds
  POPMUSIC's 5e9 visits to every capped one.
- A gate on the count split's plan. Over the 64 arms above run with the plan
  recorded, the proof from the start design takes fewer visits on 15 of the 16
  arms planned `both`, 20 of 22 `no_gain`, 23 of 24 `no_effect` and both
  `k_side`: no plan marks the arms where POPMUSIC pays.

Not measured. The order was changed to POPMUSIC first in #1229 because on
75-airport Q = 2 panels the start design of that date sat 18 to 92% above the
optimum and the proof stopped at its limit; those panels are not in the
repository and were not run again. On the 69 arms above the start design of
today's start search sits at most 36% above the optimum. The Q = 3 arms beyond
the five benchmark arms were not run: POPMUSIC is 1% of the solve on those
five.

At 120 markets neither order ends with a proof. The proof stops at its limit,
POPMUSIC runs on its design, and the cutoff rounds run until their budget
leaves too little for another, after the same visits under every order
(1.298e11, 1.929e11, 1.455e11 and 2.000e11 on the four panels below). Four
seasonal panels at Q = 2, main at 3e2a404f4, status `certified_gap` on every
run; the third order is the doubled budget of the list above:

| arm | order | the proof starts from | the capped proof's design | clusters POPMUSIC improved after the proof | design returned | lower bound | gap | visits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random walk, seed 0 | POPMUSIC first (main) | 9.3262 | 9.0292 | 0 | 8.9166 | 8.7300 | 2.09% | 1.598e+11 |
| random walk, seed 0 | proof first | 10.0328 | 9.1175 | 2 | 8.9358 | 8.7300 | 2.30% | 1.548e+11 |
| random walk, seed 0 | proof first, POPMUSIC's limits doubled | 10.0328 | 9.1175 | 3 | 8.9166 | 8.7300 | 2.09% | 1.598e+11 |
| AR(1), seed 0 | POPMUSIC first (main) | 8.1250 | 7.6374 | 0 | 7.6176 | 7.2139 | 5.30% | 2.216e+11 |
| AR(1), seed 0 | proof first | 8.3580 | 7.6627 | 1 | 7.5728 | 7.2139 | 4.74% | 2.176e+11 |
| AR(1), seed 0 | proof first, POPMUSIC's limits doubled | 8.3580 | 7.6627 | 2 | 7.5696 | 7.2139 | 4.70% | 2.224e+11 |
| random walk, seed 1 | POPMUSIC first (main) | 5.0278 | 4.7618 | 2 | 4.7334 | 4.4753 | 5.45% | 1.755e+11 |
| random walk, seed 1 | proof first | 5.1022 | 4.7977 | 0 | 4.7395 | 4.4753 | 5.57% | 1.705e+11 |
| random walk, seed 1 | proof first, POPMUSIC's limits doubled | 5.1022 | 4.7977 | 0 | 4.7395 | 4.4753 | 5.57% | 1.755e+11 |
| AR(1), seed 1 | POPMUSIC first (main) | 5.9224 | 5.8159 | 0 | 5.7851 | 5.5304 | 4.40% | 2.300e+11 |
| AR(1), seed 1 | proof first | 6.3142 | 5.8276 | 0 | 5.8276 | 5.5304 | 5.10% | 2.250e+11 |
| AR(1), seed 1 | proof first, POPMUSIC's limits doubled | 6.3142 | 5.8276 | 0 | 5.8276 | 5.5304 | 5.10% | 2.299e+11 |

- Every order certifies the same lower bound on a panel: the bound does not
  turn on the design the proof starts from.
- With the proof first the capped proof's design is 0.98, 0.33, 0.75 and 0.20%
  costlier than main's: the proof starts higher and stops at the same limit.
- The design returned is 0.21, 0.13 and 0.73% costlier than main's on three
  panels and 0.59% cheaper on one, in 0.969, 0.982, 0.972 and 0.978 of main's
  visits: the difference is POPMUSIC's run before the proof, to within 4e8
  visits.
- The doubled budget spends main's visits (1.000, 1.004, 1.000 and 1.000 of
  them). It returns main's design on the first panel and a design 0.63% cheaper
  than main's on the second, and on the two seed-1 panels POPMUSIC improves no
  cluster with either budget, so it returns the proof-first design.
- Which stage of the cutoff rounds found each returned design was not recorded,
  and no mechanism is claimed for the panel where the costlier incumbent ended
  at the cheaper design.

Where the proof cannot finish, then, the order moves the returned design by
under 1% of its cost, in either direction, and leaves the bound where it was.
What an arm of this size gets from POPMUSIC's budget after a capped proof is a
question for the tightness work at 120 markets, with these twelve runs as its
starting measurement.

The stage table on the branch's code (main's at 3e2a404f4 plus this change),
measured as the table of the flag's entry: one process a run with the stages
timed from outside, alone on the machine, the faster of two runs.

| arm | Q | solve (s) | scoring | root LP | cuts | start | POPMUSIC | proof | rest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal 40, random walk | 2 | 0.28 | 15% | 5% | 7% | 39% | 0% | 34% | 0% |
| GeoLift window 4 | 2 | 0.27 | 7% | 3% | 8% | 79% | 0% | 3% | 0% |
| GeoLift window 6 | 2 | 0.57 | 3% | 1% | 4% | 89% | 0% | 3% | 0% |
| GeoLift window 5 | 2 | 0.30 | 7% | 2% | 6% | 79% | 0% | 5% | 0% |
| GeoLift window 15 | 2 | 0.33 | 6% | 2% | 7% | 79% | 0% | 5% | 0% |
| seasonal 60, AR(1) | 2 | 1.89 | 12% | 3% | 1% | 8% | 0% | 75% | 0% |
| seasonal 60, random walk | 2 | 3.33 | 7% | 2% | 0% | 7% | 0% | 84% | 0% |
| seasonal 32, random walk | 3 | 0.91 | 64% | 13% | 0% | 16% | 0% | 6% | 1% |
| seasonal 36, random walk | 3 | 1.61 | 69% | 16% | 0% | 11% | 0% | 3% | 1% |
| GeoLift window 4 | 3 | 0.83 | 69% | 17% | 0% | 6% | 0% | 7% | 1% |
| seasonal 40, random walk | 3 | 4.87 | 45% | 9% | 0% | 11% | 0% | 34% | 1% |
| seasonal 40, AR(1) | 3 | 3.28 | 66% | 13% | 0% | 12% | 0% | 9% | 1% |

POPMUSIC runs on none of the twelve. The largest stage is the start design on
five arms (seasonal 40 at Q = 2 and the four GeoLift windows, 39 to 89%), the
proof on the two seasonal 60-market arms (75 and 84%) and scoring on the five Q
= 3 arms (45 to 69%). Against that entry's table the solve goes from 0.81 to
0.27 s (GeoLift window 4), 1.12 to 0.30 s (window 5), 0.51 to 0.33 s (window
15), 0.65 to 0.57 s (window 6), 2.35 to 1.89 s and 4.92 to 3.33 s (seasonal 60,
AR(1) and random walk). Five arms read 0.28, 0.91, 1.65, 0.85 and 3.28 s on
main and 0.28, 0.91, 1.61, 0.83 and 3.28 s here. The twelfth, seasonal 40 on
the random walk at Q = 3, reads 6.70 s in that entry and 4.87 s here, and the
change does not account for it: scoring, which the change does not touch, took
3.3 s in that entry's runs and 2.2 s in these. Main timed again beside these
runs reads 5.12 and 5.38 s on that arm (scoring 2.25 and 2.51 s), and the
paired rounds above read 4.90 s on main and 4.95 s on the branch.

The flag. With the branch merged, condition 1 holds for every item: item 3's
budgets are closed by the measurements above and the order of its stages is
built. Condition 2 holds warm, the branch at or under final main on every arm
of the table and final main at 0.10 to 0.69 of the baseline, and cold as the
entry above amends it. The first solve on an empty cache was not timed on the
branch: the change adds no compiled function, and on these twelve arms
POPMUSIC's are no longer compiled. Condition 3 is the table above. The flag
goes up with the merge.

#### Two regimes: what to make cheaper and what to make tighter (added 2026-12-19)

A solve's time is its fixed costs, the root LP and the start design, plus the
proof's tree, whose cost is its node count times the cost of a node. The node
count grows 12 to 14 times for each percentage point of gap between the root
bound L and the cutoff (phase 3b); the fixed costs do not depend on the gap.
Which term decides a panel's time differs from panel to panel, and so does what
to work on.

Measured on nine simulated 60-market panels at Q = 3, past the column limit, so
on the streamed path: `make_seasonal_sales_panel(units_per_arm=60, arms=("A",),
T=60, seed=s, factor=f)` with f the random walk or AR(1) and its first 42 weeks,
and the planted-strata panels of `strata_planted.panel(60, s, 0.25, 1.0)`, seeds
0 to 2. Main at 77f24c15e with the default budgets (the proof's work limit 20e9
visits, the certificate's 200e9), one thread for every library, the numba cache
warm. Main's start is the LP-affinity automatic strata. The side-means start, a
prototype not yet on a branch, takes each set of 1 to Q markets as a point (its
mean path, in principal coordinates), forms the candidate groups as the unions
of each set with its exact nearest disjoint sets of each size, builds a design
from them by a greedy or capped search and improves it by POPMUSIC. The two
starts share one root LP per panel. Totals include the root LP; the last two
columns are the side-means start's.

| panel | root LP (s) | main's start: total (s), outcome | side-means start: total (s), outcome | root LP share | best design / L |
| --- | --- | --- | --- | --- | --- |
| AR(1), seed 0 | 104.6 | 184.5, proved | 176.6, proved | 59% | 1.147 |
| random walk, seed 0 | 101.8 | 515.5, gap 0.96% | 250.6, proved | 41% | 1.126 |
| random walk, seed 2 | 113.7 | 294.3, proved | 297.6, proved | 38% | 1.153 |
| AR(1), seed 1 | 86.0 | 245.8, proved | 253.2, proved | 34% | 1.210 |
| planted, seed 0 | 99.4 | 317.4, gap 2.36% | 314.8, gap 2.36% | 32% | 1.098 |
| planted, seed 1 | 105.7 | 376.0, gap 3.70% | 328.3, gap 1.75% | 32% | 1.091 |
| AR(1), seed 2 | 99.1 | 508.0, gap 7.68% | 360.8, gap 5.22% | 27% | 1.201 |
| planted, seed 2 | 105.2 | 454.8, gap 3.07% | 416.9, gap 2.88% | 25% | 1.112 |
| random walk, seed 1 | 80.4 | 467.4, gap 5.71% | 374.9, gap 5.71% | 21% | 1.195 |

Where the proof finishes (the first four rows), the bound already proves, and
the time is the cost of computing. The root LP takes 34 to 59% of the solve and
the stage after the start, mostly the proof, 32 to 57%; everything in the tree
acts as a constant factor, a tighter bound included. These panels need
cheapness, and the fixed costs are the largest single item.

Where the proof stops at its budget (the other five), the budget counts work,
not seconds. A cheaper node reaches the same certified gap sooner and leaves the
gap where it was. Only fewer nodes per point of gap change the answer: a tighter
bound at the root or inside the tree, or a better design closing the gap from
above. A node twice as cheap buys a budget twice as large, about 0.27 points of
gap (above). These panels need tightness.

The regime is not known before the proof. Best design over L runs 1.126 to 1.210
on the panels that prove and 1.091 to 1.201 on those that stop (for those, the
best design found, not the optimum). The planted panels stop with the smallest
gaps, their best designs 9.1 to 11.2% above L, while AR(1) seed 1 proves with
its optimum 21.0% above L: a planted panel holds many designs of nearly equal
cost, so the tree has more partial designs to rule out for each point of gap,
and its lever is a tighter bound inside the tree, not at the root. The start
also moves a panel between regimes: random walk seed 0 stops at a 0.96% gap from
main's start and proves from the side-means start.

The fixed costs fall on every panel: the root LP takes 21 to 32% of the solve
even where the proof stops. On AR(1) seed 1 and random walk seeds 1 and 2 it
ran 8 to 13 rounds of column generation, each a pass over all 56,048,997 groups.
Started from the side-means candidate groups, scored once, with the column
generation run over them in memory before the streamed rounds, the same bound
comes out in 24.3 to 24.8 s against 77.4 to 111.9 s on those three panels
(prototype, not on a branch).

That warm root lands on another of the root LP's tied optimal duals, and the
dual decides the survivors, the start's greedy pass and the proof's path. From
the side-means start, AR(1) seed 1 stopped at a 3.90% gap under the warm root's
dual where main's dual proved with 18.72e9 of its 20e9 visits, and on random
walk seed 2 the greedy pass found no design under it (the start ended at 2.117
against 1.153). When 2Q divides n, the count row is implied by the cover rows,
since sum_g x_g >= sum_g |g| x_g / 2Q = n / 2Q = k, so the optimal duals are
free along (-(k/n) t 1, t), which keeps sum(pi) + k sigma. A group of m markets
changes reduced cost by t (m / 2Q - 1) <= 0 for t > 0, so the end of that line,
Z = (pi + (k/n) sigma 1, 0), is where every group's reduced cost is largest: Z
prunes every group a dual on the line prunes, by a formula and no solver. When
2Q does not divide n, k = ceil(n / 2Q) > n / 2Q makes the count row a rounding
cut that raises the bound, and Z does not apply. Measured from the side-means
start, each dual with its own survivors (visits are deterministic; the seconds
ran with one or two jobs on the machine's four cores):

| panel | main's dual | Z |
| --- | --- | --- |
| AR(1), seed 1 | proved, 151.7 s, 18.72e9 visits, 174,543 survivors | proved, 138.2 s, 17.58e9 visits, 172,985 survivors |
| random walk, seed 2 | proved, 167.6 s, 18.94e9 visits, 305,609 survivors | proved, 154.3 s, 18.26e9 visits, 304,914 survivors |
| random walk, seed 1 | stopped, best design 0.66693, gap 5.71% | stopped, best design 0.65797, gap 4.42% |

Both random walk seed 1 arms end at the same lower bound, 0.62887; Z's gap is
narrower through its design. On AR(1) seed 1 and a 30-market check the tied
duals differ only along the count-row line (the rest of the difference at most
6e-9), so Z is the same from any of them. On random walk seed 2 they also differ
along a second direction, sigma equal and pi up to 0.0078 apart, so Z there
depends on the dual it starts from, and three tied duals together prune more
than Z (302,945 survivors). Every choice of dual stays within 1.5% of the
survivors: the dual is a small lever, and Z is its closed form. The interior
point of the restricted master (HiGHS IPM, crossover off) is not canonical: its
face depends on the master's columns, and from main's columns and from the warm
root's its survivors differ by 549 to 1,681 groups.

Tightness so far, all at Q = 2: the first Chvatal closure closed 26.3% of the
root gap at 24 markets and 20.1% at 40 in 40 minutes of separation, one to ten
minutes a cut (jgreathouse9/mlsynth#1294); subset-row and clique cuts to
saturation at 120 markets raised L by 0.28%, and subset-row cuts dualized in the
node bound placed 20 to 30% fewer visits at 37% more time a visit, slower
overall at the +3% and +4% cutoffs (the 120-market round). Q = 3 is unmeasured,
and its root LP differs: on random walk seeds 1 and 2 the interior optimum
spreads the count row's k = 10 over 59 and 60 groups, a mean weight near 1/6,
while the odd-set and subset-row families are built from multipliers of 1/2.

The order, agreed on 2026-12-19, each item under the bar above:

1. Fixed costs first, since they fall on every panel in either regime: the warm
   root with Z duals (paired against main on the nine panels, with a first solve
   on an empty numba cache), and the streamed cost cache of invariant 12 (each
   group's cost stored on the first pass and read by the later ones, within a
   memory limit).
2. Tightness where the stopping regime needs it: the first closure at Q = 3 on
   24- and 30-market panels decides whether root cuts can repay a separator, and
   the planted panels need a bound inside the tree that tells near-equal designs
   apart.
3. The cost of a node last: a constant factor where the proof finishes, and the
   same gap sooner where it stops.

The set join (item 1's fixed costs, on `claude/pangeo-geometric-pricing`,
2026-12-20). Under `ss_res` with plain means, a split's cost is the squared
distance between its halves' mean rows, so at duals (pi, sigma) a group has
rigorous reduced cost at most theta exactly when one of its splits has
||m_A - m_B||^2 <= theta + sigma + pi(A) + pi(B). Every streamed pass of the
root LP, the cutoff and the survivors asks for the groups below such a line, so
each is a range join over the sets of 1 to Q markets under a power distance:
36,050 sets at 60 markets against 56,048,997 groups. `set_join.py` keeps one k-d
tree per set size (the side-means start's, built once), walks pairs of nodes and
skips a pair whose boxes lie beyond the line (Gray and Moore 2001), holds each
group once however many of its splits reach the line, and scores it with the
pass's own kernel, so the root LP, its bound, the cutoff's counts and the
survivors are the pass's bit for bit. Its line carries a margin that bounds
every rounding from the panel to the comparison (invariant 9), checked against
exact rational arithmetic on panels with a shared factor of 1e8, a level of 1e9,
markets parallel to 1e-7 and mixed sizes; the heuristic margin of the first
prototype (1e-9 relative) lost every group at its own threshold on three of
those panels. The seed pass's largest cost is the largest pair's: a group of
m >= 3 markets costs at most 3/4 of its largest pair (the mean over a shape's
splits is m / (2pq) of the mean pairwise cost, Cochran Theorem 2.2), checked
against the margin before it is used. Past 2^24 groups (under 1.4 GB) the join
stops at the first group over, and the pass runs.

The first build compared its limit to the splits the walk emitted, not the
groups, forgot a join that did not answer, and walked the trees a second time
when its buffers filled. Where a cutoff's groups pass through many of their
splits, a collection that fit the limit was walked three times and then handed
to the pass, and the build ran slower than the prototype it came from; the
survivors also counted again what the cutoff had counted, which main does too
(fixed on `claude/pangeo-survivors-count-once`). On random walk seed 1 with
noise 0.6, whose cutoff keeps 5,112,692 groups, the one walk takes 13.1 s
against the two walks' 21.3 s.

One join for the cutoff (added 2026-12-22, branch
`claude/pangeo-cutoff-one-join`). Where more groups survive the start design
than the column cap, the stage joined to its limit, gave up, and made three
passes over every group: a count at the start design's threshold, a count at the
1,024 cutoffs, and the survivors. On an 89-market random walk panel (seed 0,
each market scaled by exp(1.25 z) over the median, T = 60, Q = 3, 625,173,736
groups) that took 8.5 s, 233 s, 210 s and 187 s. The stage now draws 820,231
groups at random, takes from their reduced costs the threshold at which about
20.5 million groups lie, and joins once there with a limit of 21 million. The
collection counts every cutoff below that threshold exactly and holds the
survivors, so the cutoff (37.76233204) and the 19,956,290 survivors are the
passes' bit for bit, in 32 s against 638 s, each alone on its core with the
other cores in use. The draws are the number that puts four standard deviations
of the sampled count inside half the room between the cap and the limit, so they
shrink with the share of the groups the cap is; a first sixteenth of them
settles a start design whose groups fit. A sample that misses costs one pass
over the groups, which gives the same answer. The join's peak memory here was
3.9 GB for the process. The whole fit took 3,373 s before the change, 1,693 s of
it in the certify rounds and 598 s in the start search over the survivors.

Measured on the nine panels above and two first solves on an empty numba cache,
the full fit with one thread for every library, each arm alone on its core,
main against the branch, the same designs, bounds, gaps and node counts on every
panel:

| panel | main | set join |
| --- | --- | --- |
| random walk, seed 0 | 248.9 s | 109.5 s |
| random walk, seed 1 | 379.8 s | 236.9 s |
| random walk, seed 2 | 289.6 s | 144.4 s |
| AR(1), seed 0 | 160.2 s | 21.8 s |
| AR(1), seed 1 | 233.7 s | 112.5 s |
| AR(1), seed 2 | 371.5 s | 230.3 s |
| planted, seed 0 | 299.8 s | 169.5 s |
| planted, seed 1 | 384.4 s | 252.0 s |
| planted, seed 2 | 351.2 s | 221.9 s |
| AR(1), seed 0, empty cache | 181.5 s | 40.6 s |

The root LP alone at 70 markets, Q = 3: 3.6 s against 289.6 s (random walk,
seed 0) and 2.6 s against 255.6 s (AR(1), seed 0), the same duals, bound, LP
value, rounds, pool and primal.

Where it does not apply yet: period weights, covariates, unit weights other
than one, borders and spend gap run the pass. Under period weights and unit
weights the cost is still a distance between weighted means, so the identity
holds with weighted coordinates; borders and spend gap give a group that cannot
split the blocked cost, which a join over pairs does not see. The proof's tree
is untouched, so the panels that stop at their budget gain only the fixed costs.

The streamed quick search off (the tree's fixed cost, on
`claude/pangeo-streamed-start-alone`, 2026-12-20). The streamed path ran a
quick search of 1.5 million nodes past its start search before the proof.
jgreathouse9/mlsynth#1350 turned it off and was closed: at 160 and 211 markets
(Q = 2, seasonal seed 0) the search's design (13.08 and 16.85) was below the
automatic strata's start (14.50 and 20.31). The side-means start removes that
case: there it costs 12.02 and 14.74, and the search's design 12.07 and 17.11.
With the set join and the side-means start in, the search found no design below
the proof's start on any of the nine panels, so the proof started from the same
design and placed the same nodes. Without the search each panel gave the same
design, bound and gap with 1.5 million fewer nodes (the full fit, one thread for
every library, the two versions one after the other on one core):

| panel | search on | off |
| --- | --- | --- |
| random walk, seed 0 | 99.5 s | 68.9 s |
| random walk, seed 1 | 268.8 s | 223.1 s |
| random walk, seed 2 | 114.5 s | 113.1 s |
| AR(1), seed 0 | 19.9 s | 18.0 s |
| AR(1), seed 1 | 99.0 s | 98.1 s |
| AR(1), seed 2 | 217.8 s | 184.3 s |
| planted, seed 0 | 161.4 s | 157.4 s |
| planted, seed 1 | 243.0 s | 215.1 s |
| planted, seed 2 | 248.8 and 221.8 s | 235.2 and 200.5 s |
| AR(1), seed 0, empty cache | 46.8 and 43.2 s | 43.1 and 40.5 s |

Planted seed 2 ran the two versions side by side on two cores and then swapped
them; each cell gives the first core, then the second, and each version is
compared on the same core (the two cores differ by about 27 s on this panel).
On the empty cache the two rows are two runs.

A start the lowered cutoff cuts keeps the search's old budget
(`cover.STREAMED_CUT_START_LIMIT`), since the proof can then start only from
the start search's design, and that search can end with none.

The proof's round schedule on one thread (`search_threads=1`: rounds of 32
tasks of 5,000 nodes in place of the serial tree), measured on the same panels
with the search off, is not shipped. It was slower on six of the nine panels, by
3% to 60% (planted seed 0: 251.8 s against 157.4 s), and on AR(1) seed 1 it did
not finish the proof the serial tree finishes, ending at a certified gap of
3.65% after 151.3 s against 98.1 s; it was 4% to 6% faster on the three random
walk panels. Its visiting order found better designs on two of the panels that
stop at their budget: random walk seed 1 (0.6496 against 0.6669, gap 3.19%
against 5.71%) and planted seed 1 (168.67 against 172.89, gap 1.29% against
3.70%). Where the proof stops, the order the tree visits its children decides
the design, which makes the order a lead for the stopping regime (item 2 of the
order above), not a default. The lead was followed and closed: at an equal cutoff
the serial tree finds the same designs sooner ("Around the certify rounds").

#### Odd-set cuts at the root (added 2026-12-20, branch `claude/pangeo-cut-root`)

Item 2 of phase 0c, built for the stored exact path. For an odd set S of geos,
the groups meeting S in an odd number of geos carry weight at least 1 in every
design, by parity. `oddset.cut_root` separates these sets from the root's
solution as the odd vectors of the null space, over GF(2), of the support's
incidence rows, each violated by 1. The rows are integers of one bit a geo,
so a row operation is one exclusive or. It adds them as rows, re-solves, and
prices the groups the new multipliers take below zero. It forms once, when the
first stage asks, over the groups whose root reduced cost leaves them below
that stage's incumbent. A group is kept only when both pairs of reduced costs
admit it; the proof and the certificate budget by the cut pair; the count
split's second side bases on the cut bound. The start search reranks its
window by the cut reduced costs when the first window holds no design.
`odd_set_cuts=False` gives main's path: on twelve arms the design, the cost
and every diagnostic but the times and the odd-set fields were the same.

Measured on one thread for every library (Python 3.13, numpy 2.5.3, scipy
1.18.1, numba 0.68.1, highspy 1.16.1), each version alone on its core:

| arm | main | branch | notes |
| --- | --- | --- | --- |
| OSD 28 geos, totals, the ten slowest of 40 fits | 913.3 s | 5.8 s | all ten proved; main had certified gaps of 0.09, 0.88, 1.00 and 1.00 on four, and two of those designs were 0.03% and 0.41% dearer |
| OSD, the other 30 fits, cuts on against off in one process | 6.56 s | 5.16 s | same designs; slower on 21 of 30 by the phase's cost |
| GeoLift window 6, Q=2, trajectories | 1.809 s | 0.716 s | the start finds a design without the first MIP |
| GeoLift windows 4, 5 and 15, Q=2 | 0.835, 0.718, 0.532 s | 0.781, 0.628, 0.442 s | same design, nodes within 0.1% |
| seasonal 40 and 60 geos, Q=2 | 0.332, 2.363 s | 0.264, 2.719 s | same design; the 60-geo minima are 1.900 and 1.850 s |
| 90 geos, Q=2, four arms | 196.6, 76.4, 209.0, 196.0 s | 193.5, 58.2, 192.6, 227.6 s | no odd set; designs, bounds, gaps and nodes the same |
| GeoLift window 4, empty numba cache, three runs | 28.6, 22.7, 23.7 s | 27.5, 22.7, 24.1 s | |

Trajectory times are medians of ten. Where the 90-geo arms differ, the work
was the same and the phase ended in under 1 ms, so the difference is the
machine's; a rerun would settle the AR(1) arm's 16%.

On the trajectory panels at Q=2 the cuts closed 3% to 37% of the gap between
the root bound and the optimum, at a phase of 4 to 18 ms. At Q=3, on every
trajectory arm, and at 90 geos and Q=2, the root's solution admits no odd set,
and the phase ends after one elimination in 0.1 to 0.3 ms.

Against the ship bar it failed only by the phase's own cost on easy fits.
Where cuts form at Q=2 on a fit of 30 to 50 ms, the phase added 1.5 to 8 ms:
about 2 ms visible to cProfile as Python (odd-set elimination 0.4 ms over five
calls, the cut words and the bound 0.3 ms, HiGHS start-up 0.17 ms), and the
rest the HiGHS solves themselves. An earlier draft of this record put those in
a thread of highspy's; `Highs.run` runs on the calling thread (only
`Highs.solve` starts one), and a timer around each call puts the cold first
solve at 0.4 to 1.6 ms, followed by re-solves of 1 to 45 iterations. Three
courses were open:

1. Ship as is: the gains on hard fits are orders of magnitude, and the cost is
   milliseconds.
2. Gate the phase on work: ask for cuts once the search has visited as many
   nodes as the pool has groups. That keeps most easy Q=3 fits on main's path
   (search work 0.1 to 1.4 pool passes); the easy Q=2 fits still pay, since
   they visit 1.5 to 16 passes (582 on one). A gate on time would make the path
   depend on the machine.
3. Shave the phase.

The third was taken; the branch's second and third commits are the shave.
Every part of it returns the same rows, values and bound, so the path is the
one before it.

- The pricing pass after each round of cuts skips a group the cut multipliers
  cannot bring in. A group's reduced cost is r = r0 - sum over the cuts it
  meets oddly of mu_c, with r0 its cost less sigma and its members'
  multipliers. Every mu_c is positive, so r >= r0 - M with M the sum of all
  K of them. The pass forms r0 in one loop over the members and skips the
  group when r0 - M exceeds the entry threshold by g(|r0| + M + |threshold|),
  g = 5 gamma_{K+5}; M is formed once per pass by `math.fsum`, so it is within
  2u of the exact sum, and the margin covers that, the rounding of r0, and the
  test's own (Rump 2010, Theorem 2.1). A skipped group therefore could not have
  entered. Only a kept group has its parity formed, in a second loop over its
  members, and the multipliers of its odd cuts subtracted.
- The pricing pass reads the skip flags eight at a time, as one 64-bit word,
  and passes a word of eight skipped groups in one test. Where the scope leaves
  a few hundred of half a million groups to price, the scan over the flags was
  the pass's whole cost: 0.19 ms a call before the prefilter, and 1.0 ms once
  the prefilter's count of groups priced was carried through the same loop.
  The first commit of the shave read 0.6 to 0.8 ms a call slower than the
  branch before it on seven easy Q=3 fits for that reason. The words take the
  scan to 0.05 ms.
- The parity words' set bits are walked by their lowest set bit, found by
  LLVM's count of trailing zeros (`cttz`, through a numba intrinsic), in the
  pricing pass and the bound's reduced-cost pass alike, in increasing order of
  cut as before.
- The persistent HiGHS master forms each column's group words once: at the
  first round of cuts for the columns already in, and as a column enters after
  that, so a round of cuts forms only its own rows. Forming them as each column
  entered, before any cut needed them, made the column additions 0.07 to
  0.09 ms slower on easy Q=2 fits.
- The prefilter's slack 5 gamma_{K+5}, formed in exact rationals (4 µs), is
  formed once for each count of cuts K.
- The cut words are formed with one OR-reduction per word of 64 cuts.
- The skip flags' words are a view the cut root forms once and passes to the
  pricing pass. Formed inside the compiled pass, numba's `ndarray.view` cost
  0.13 s more to compile from an empty cache (0.19 to 0.21 s against 0.06 to
  0.08 s for the same loop over a slice).

Tried and dropped, each measured in one process against the same code:

- Warm starts for the master. HiGHS's crossover from the root's optimum costs
  0.3 to 1.1 ms, about the cold solve it replaces (the phase went 40.4 to
  43.0 ms on four fits). A dual-feasible basis built from the root's
  multipliers cut the first solve's iterations from 40-100 to 17-32 and left
  its time at 0.44 to 1.66 ms: on a master of 20 to 30 rows HiGHS's cost is
  per solve, not per iteration.
- Primal simplex after columns enter. It changes the path (nodes 610 to 457 on
  one fit, 1501 to 1521 on another) and gains nothing beyond the shave.
- Compiled separation and cut words. Sixteen times faster per call (about
  34 µs to 2 µs, no mismatch on 4000 random cases), but a first call from
  numba's disk cache costs 2 to 4 ms per function per process, and 3.5 s from
  an empty cache, against 0.3 ms saved per fit.
- One loop over the members that always forms the parity: the pricing on the
  slowest easy fit (seed 20, Q=3, with covariates) went 188 to 147 ms, against
  171 to 92 ms with the prefilter's two loops.
- Other walks over the set bits. A shift loop was slower than the plain loop
  over every cut in the bound pass. A de Bruijn table for the lowest set bit
  was slower than `cttz` at every count of cuts measured: on captured calls,
  0.56 against 0.50 ms at K = 4, 0.67 against 0.61 ms at K = 6, and 18.3
  against 16.4 ms at K = 10 over 499k rows. The plain loop is branch-free and
  stays 0.1 ms faster than `cttz` on the captured call at K = 4 (0.40 ms). The
  bound's time per fit is still lower after the shave on every easy fit timed,
  and choosing the walk by K would be a threshold, so the walk is `cttz` at
  every K.

Measured on one core, one thread for every library, the shave's code
against the branch before it, both loaded in one process and alternated fit
by fit (medians over the repeats). On the 30 easy OSD fits (9 repeats, two
runs) the cut phase went 280.3 to 189.1 ms and 277.6 to 188.8 ms in all, and
100.1 to 98.3 ms and 101.1 to 93.4 ms without the slowest of them (seed 20,
Q=3, with covariates, 176-180 to 91-95 ms). On the ten hard fits (3 repeats) it went
1360 to 944 ms, and the fits 6.21 to 5.27 s. Designs, bounds, rounds, cuts,
filters and multipliers were the same on all 40. One easy fit (seed 22, Q=2,
with covariates) read 0.06 to 0.09 ms slower in both runs; timed part by part
over 31 repeats, every part the shave changed was equal or faster there, and
the 0.05 ms lay in HiGHS's solves of the same model. The column additions and
the prefilter's slack, two of the items above, were found this way: before
them, the column additions read 0.04 to 0.09 ms slower on easy Q=2 fits, and
the slack cost 4 µs a pass.

A first cold Q=3 fit read 0.4 s slower after the shave in one run. One
generation-2 garbage collection (0.44 s, timed with `gc.callbacks`) fell in
its window; no numba function compiles at Q=3 in either build, and with a warm
cache both take about 0.2 s.

From an empty numba cache, each build alone, the pricing pass compiled in
0.77, 1.09 and 0.77 s against 0.63, 0.75 and 0.73 s before the shave, and
the first Q=2 fit, compiles included, took 19.0, 17.4 and 17.6 s against
18.6, 17.7 and 17.2 s. The compile is paid once per install; with the disk
cache warm the first Q=2 fit takes 0.34 to 0.49 s in both builds.

What remains of the phase on easy fits is the HiGHS solves. On those fits the
root's linear program, solved cold by scipy's `linprog` in each round of the
root's column generation, costs more than the phase (5 to 28 ms at Q=2, 120 to
160 ms at Q=3); the warm root of "Two regimes" above is its own item.

HiGHS's task scheduler. HiGHS keeps one task scheduler a process, sized by the
threads option of the first run in it, and refuses a run whose option names
another count: `Highs::run` returns `kError` before any work and leaves no model
status (HiGHS 1.7.2 and 1.16.1). The cut master asks for one thread. In one CI
worker a test that solved the partition MIP at HiGHS's default ran first, every
run of the master was refused, and five odd-set tests read `lp_failed`; one such
MIP before the odd-set tests in one process fails 24 of them. A caller's own
HiGHS model does the same, and the solve then goes on without its cuts (on the
ten hard fits, 4.5 s against 820 s). Refused, the master now takes the scheduler
as it is (threads 0) and runs again, once. Where it ran first, its scheduler of
one thread stayed for the process: the 22-market partition MIP took 1.88 to
2.14 s on it against 1.63 to 1.73 s at HiGHS's default of four threads (three
processes each; a 24-market MIP was even at 3.60 against 3.61 s, and an
18-market Q=3 MIP faster at one thread, 10.9 against 12.1 s), and a later model
asking for more threads was refused. The master now resets a scheduler its own
first run sized when the cut root is done, 7.6 µs. Leaving the threads option at
HiGHS's default instead was slower: on the 30 easy fits, at a scheduler of one
thread, the cut phase took 194 to 210 ms at 0 against 189 to 193 ms at 1, three
processes each.

Open: the tree bounds paths by both pairs of reduced costs only through the
filter, not with both budgets at once; and Q=3 needs a cut family that
separates there, since odd-set cuts find nothing on the root's solution of a
large Q=3 trajectory arm.

#### Clique cuts at Q=3, and relax-and-cut in the volume tree (added 2026-12-21; measured, not built)

Clique cuts separate at Q=3, on the root's solution of every arm tried. Draw a
graph with one node for each group and an edge wherever two groups share a
market.
A design picks groups that share no market, so it meets a clique of that graph
(a family of pairwise overlapping groups) in at most one group: the sum of x_G
over the clique is at most 1 (Cavalcante, de Souza and Lucena, Comput. Oper.
Res. 35 (2008) 1963-1981, Sect. 3, p. 1966, read in the journal version). A
clique whose groups share one market is that market's cover row, so a violated
clique has no common market. A clique of three groups is an odd-set cut on
three markets; cliques of four or more groups are new. Separation here grows
a clique from each group of the solution's support, adding the heaviest group
adjacent to every group chosen, and keeps one of weight above 1. The paper's
heuristic is a greedy one of the same kind on the support of its Lagrangian
solution, ordered by degree (p. 1966); the order here is by weight, since the
support is fractional. A root clique is then extended to a maximal clique over
the kept groups, in increasing reduced cost. Every root cut was checked against
the proved optimal design; a node's cut is a clique by construction, each pair
of its groups checked to share a market.

The prototype scripts are scratch, not on a branch. Every run used main at
c41a41128, one thread for every library (Python 3.13.18, numpy 2.5.3, scipy
1.18.1, numba 0.68.1, highspy 1.16.1), each run on its own core of four
beside one other job. The stored arms are
`make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=s,
factor=f)`, first 42 weeks, written f:s:n below. The 60-market panels are the
random walk, seed 1, and the planted strata, seed 1, of "Two regimes" above,
with their groups kept at the best design known (cost 0.649566, root bound
0.558087, 120,085 groups; and 168.667261, 155.289932, 347,580 groups).

Root closure, as the share of the gap between the root bound and the optimum
that the cuts' LP closes, against two other families. The odd-set column
separates over the support with its smallest values dropped one at a time until
an odd set appears, which finds odd sets at Q=3 where the shipped separation
over the whole support finds none; the last column is the mod-p closure for
every prime p up to 97:

| arm | cliques | cliques and odd-set cuts | odd-set cuts (threshold rule) | mod-p cuts, every prime to 97 |
| --- | --- | --- | --- | --- |
| rw:0:24, Q=3 | 0.334 (1.6 s) | 0.451 (5.5 s) | 0.429 | 0.507 (33 s) |
| ar1:1:30, Q=3 | 0.293 (2.8 s) | 0.356 (8.8 s) | 0.336 | 0.337 (80 s) |
| rw:1:30, Q=3 | 0.232 (4.8 s) | 0.301 (16.6 s) | 0.343 | 0.336 (101 s) |
| rw:0:24, Q=2 | 0.111 (0.04 s) | 0.273 (0.2 s) | 0.279 | 0.372 (31 s) |

Both separators are heuristics, and on rw:1:30 the two together stopped below
the odd-set cuts alone. On the 60-market panels the cliques were the cheaper
family by two orders of magnitude: at the root, 0.064 of the gap in 2 s on the
random walk (odd-set cuts 0.071 in 484 to 500 s) and 0.082 in 8 s on the
planted panel (0.072 in 607 s). At depth 1 they closed a mean 0.120 of each
child's gap against 0.069 for odd-set cuts (the 20 children of least reduced
cost, random walk) and 0.187 against 0.076 (7 matched children, planted). Along
a dive that fixes the child with the largest x, the cliques' share of the
node's gap grew with depth: 0.067, 0.099, 0.267 and 0.566 at depths 1 to 4 on
the random walk, and 0.142, 0.169, 0.422 and 0.978 on the planted panel. At
depth 5 both nodes were pruned with the cliques where the LP alone did not
prune them (0.64965 against 0.649566, the LP alone 0.64488; 170.64 against
168.667, the LP alone 168.579).

In an LP-bounded tree, proving from the optimum with each node's LP solved by
HiGHS and children pruned at the parent by their reduced costs, the cliques
cut the nodes by constant factors:

| arm | no cuts | root cliques as rows | cliques from every node, kept | main's volume tree |
| --- | --- | --- | --- | --- |
| rw:0:24 | 558 | 362 | 201 | 513 |
| rw:0:32 | 3,057 | 2,310 | 1,603 | 3,235 |
| rw:0:36 | 1,554 | 1,386 | 916 | 1,789 |
| ar1:0:40 | 9,154 (104.5 s) | 7,841 (140.9 s) | 5,014 (470.1 s) | 12,600 (0.224 s) |

An LP node cost 5 to 85 ms (at 40 markets, 10 ms without cuts and 85 ms with
the cliques from every node); a node of main's tree costs about 15 to 18 µs.
The cliques therefore had to enter the volume tree's own bound, the
relax-and-cut scheme. With a multiplier lambda_C >= 0 on each
clique, the node's Lagrangian becomes

    L(pi, sigma, lambda) = sum_{i in U} pi_i + sigma kk - sum_C lambda_C
                           + sum_G min(cbar_G, 0),
    cbar_G = c_G - sigma - sum_{i in G} pi_i + sum_{C containing G} lambda_C,

a lower bound on every design below the node. The volume step moves lambda
along sum_{G in C} xbar_G - 1, projected at zero; a clique with fewer than two
open groups at a node is dropped there; reduced-cost fixing and the path budget
hold with cbar as written. The prototype is a numba copy of `vtree._tree`'s
rules on the generic layout, every open group priced at every step, which
gives the same iterates as main's pricing skip. Without cliques it proves the
four stored arms from the optimum in main's node counts exactly (513, 3,235,
1,789 and 12,600), at 1.3 to 2 times main's time per node.

Stage 1 dualized the root's clique pool (69 to 123 lifted cliques of 56 to
1,236 groups, closing 0.177 to 0.334 of the root gap) at every node, with the
multipliers re-optimized per node from the parent's:

| arm | no cuts, 50 steps | root cliques, 50 steps | no cuts, 200 steps | root cliques, 200 steps |
| --- | --- | --- | --- | --- |
| rw:0:24 | 513 | 730 | 420 | 381 |
| rw:0:32 | 3,235 | 9,686 | 2,217 | 2,636 |
| rw:0:36 | 1,789 | 3,384 | 1,332 | 1,344 |
| ar1:0:40 | 12,600 | 20,962 | 8,055 | 7,718 |

At 50 steps a node, main's setting, the tree grew 1.4 to 3 times. On the 47
depth-1 nodes both arms bounded on rw:0:24, the cliques started each node's
bound a median 0.0216 higher, and after 50 steps the two bounds were level
(median difference 0.00005): the volume without cliques climbs fast from its
lower start, and the one with cliques barely moves from its higher one.
Converged, at 1,000 steps, the cliques added a median 0.0019, and the tree
took 361 nodes, the LP tree's 362 with root cliques. Five other rules for
lambda were tried on rw:0:24, and every one was worse than 513: lambda held at
the root's values (1,181 nodes), lambda allowed only to rise (1,190), cliques
not lifted (928), lambda set at every step by its closed-form best response
for the step's pi (900; for a clique alone, lambda_C = max(0, -m2), with m2 the
second least cbar_G over its open groups without lambda_C), and the cliques
left out of the volume's averaging weight (682).

Stage 2 separated cliques at the nodes, the non-delayed relax-and-cut that
Cavalcante, de Souza and Lucena use (Sect. 2.2, p. 1965): cuts separated from
the relaxation's solutions as they arise and dualized at once, not after the
dual is solved. After a node's 50 steps miss the target, a greedy clique is
grown from each group of the support of the volume's averaged primal xbar (the
64 heaviest at 60 markets); one of weight above 1 + 10^-3 with no common market
is pushed, at most 10 a round, and a further volume phase runs with the new
multipliers at zero. Children inherit the cliques and backtracking pops them.
The node counts fell and the times rose:

| arm | no cuts | 1 round | 2 rounds | 2 rounds, 100-step phases | no cuts, 200 steps |
| --- | --- | --- | --- | --- | --- |
| rw:0:24 | 513, 0.006 s | 394, 0.009 s | 338, 0.014 s | | 420, 0.010 s |
| rw:0:32 | 3,235, 0.089 s | 2,775, 0.128 s | 2,402, 0.165 s | 2,178, 0.214 s | 2,217, 0.166 s |
| rw:0:36 | 1,789, 0.048 s | 1,425, 0.066 s | 1,327, 0.086 s | 1,162, 0.106 s | 1,332, 0.080 s |
| ar1:0:40 | 12,600, 0.456 s | 9,511, 0.586 s | 8,258, 0.962 s | 7,224, 1.108 s | 8,055, 0.780 s |

At 60 markets the workload was a certify round: prove that no design costs less
than L + f (z_up - L), with that cutoff as the incumbent. One round of
separation against none, at 50 steps a node:

| panel, f | no cuts | 1 round |
| --- | --- | --- |
| random walk, 0.4 | 2,168 nodes, 0.20 s | 1,227, 0.25 s |
| random walk, 0.5 | 7,147, 0.65 s | 4,257, 0.74 s |
| random walk, 0.6 | 22,997, 2.45 s | 13,981, 2.75 s |
| random walk, 0.7 | 72,645, 8.55 s | 45,112, 10.25 s |
| random walk, 0.8 | 221,831, 29.05 s | 143,096, 32.49 s |
| planted, 0.5 | 4,899, 0.59 s | 3,042, 0.78 s |
| planted, 0.6 | 15,339, 2.08 s | 9,424, 2.40 s |

The cliques removed a nearly fixed 35 to 43% of the nodes at every cutoff, and
the node count grew 3.0 to 3.5 times for each tenth of the gap in both arms: the
cuts shift the bound and leave its growth with the cutoff as it was. Against
more volume steps without cuts, at the same cutoffs:

| panel, f | arm | nodes | time |
| --- | --- | --- | --- |
| random walk, 0.7 | no cuts, 50 steps | 72,645 | 8.55 s |
| | no cuts, 100 steps | 44,496 | 9.51 s |
| | no cuts, 200 steps | 36,727 | 12.53 s |
| | 1 round, separating to depth 3 | 50,172 | 8.82 s |
| | 1 round | 45,112 | 10.25 s |
| | 2 rounds | 37,797 | 12.43 s |
| | 2 rounds, 100-step phases | 32,511 | 14.65 s |
| planted, 0.6 | no cuts, 50 steps | 15,339 | 2.08 s |
| | no cuts, 100 steps | 9,140 | 1.94 s |
| | 1 round | 9,424 | 2.40 s |

Separation lies on the curve of nodes against time that more steps trace: one
round takes about the nodes of 100 steps, two rounds those of 200, in as much
time or more. The volume pays for the cliques' bound in steps at the rate it
pays for converging pi, so the cuts move the tree along that curve and not
below it; the fastest arms were those without cuts, at 50 or 100 steps a node.
The SCIP 9.0 report records the same of relax-and-cut in a full tree
(Bolusani et al., arXiv:2402.17702v2, 26 February 2024, Sect. 3.4.1): the
relax-and-cut separation of Fischetti and Salvagnin (Math. Program. Comput. 3
(2011) 79-102) "was proven to improve the dual bound at a given single node"
but "turned out to be ineffective in the context of the entire branch-and-cut
tree"; SCIP's version, with its multipliers stabilized, speeds up instances
that need 1,000 s or more, slows easier ones, and is off by default.

Closed as a negative result for the exact path: clique cuts, at the root or at
the nodes, do not make the proof faster on these arms. Open: the LP dives'
shares grow with depth (0.07 at depth 1 to 0.57 and 0.98 at depth 4), and the
volume tree did not turn that growth into a growing node reduction at these
cutoffs. A bound that changes the tree has to cost less per unit of tightness
than the volume's steps, or close a share of the gap that grows with depth.

### Note for phases 2 and 3: the trajectory cost through a Gram matrix

A group's trajectory cost, the squared distance between its halves' mean paths
after the best level shift, depends on the data only through inner products of
the markets' demeaned paths. With the N x N Gram matrix of those paths computed
once, a group's cost is a quadratic form in a weight vector over its 2 to 4
markets and the matching block of the matrix: every group scores without
touching the T periods (the profiled, batched evaluation of the slope-free TBR
and FDID work). Profiling out a slope as well as the level balances trends and
keeps the same form. The scalar window of the base problem then has a
counterpart: project the paths on the Gram matrix's leading eigenvectors, run
the window in that space, and fold the discarded eigenvalues into the safety
margin so the elimination stays exact. Totals cannot see trend, seasonality or
volatility (two markets with equal pretest totals can differ in all three), so
this is the path from the base problem's machinery to PANGEO's objective.

### Note for the trajectory objective: what the QUBO literature offers

With sums over markets and the level profiled out (M = I - 11'/T on a market's
path y_i), a split's trajectory cost is ||M sum_i s_i y_i||^2 = s' G s, s in
{-1, +1}^n the halves and G_ij = y_i' M y_j the Gram matrix of the note above: an
Ising problem with couplings G and no field, that is a QUBO. The base problem's
objective is the rank-one case G = z z' (number partitioning; Lucas, "Ising
formulations of many NP problems", Front. Phys. 2 (2014) 5); with trajectories G
has rank at most T - 1 (vector number partitioning, or vector balancing).

- Complexity. The rank-one QUBO is NP-hard (Cela and Punnen, "Complexity and
  polynomially solvable special cases of QUBO", ch. 3 of Punnen (ed.), The
  Quadratic Unconstrained Binary Optimization Problem, Springer 2022,
  doi:10.1007/978-3-031-04520-2, Theorem 3.10, after Cela, Klinz and Meyer, J.
  Comb. Optim. 12 (2006) 187-215, and Hammer, Hansen, Pardalos and Rader,
  Optimization 51 (2002) 511-537). The polynomial fixed-rank case is the
  maximisation of a positive semidefinite form, by enumerating a zonotope's
  vertices (Allemand, Fukuda, Liebling and Steiner, Math. Program. 91 (2001)
  49-52; Ferrez, Fukuda and Liebling, Eur. J. Oper. Res. 166 (2005) 35-50; ch. 3,
  section 3.3.2): the max-cut direction, not ours, which minimises one. What
  does carry over is the pseudo-polynomial algorithm for rational Q of fixed rank
  (ch. 3, section 3.5.1, after Cela, Klinz and Meyer 2006), the counterpart of
  the number-partitioning dynamic program; its table grows with the data's range
  to the power of the rank, so at most a few leading eigen-directions.
- Pricing. Column generation's pricing becomes a QUBO restricted to groups of 2
  to 4 with the duals as a linear term; with G precomputed a group scores in
  about 16 lookups. The scalar window's sort has no counterpart in R^T; the
  projection on G's leading eigenvectors with a proven margin (note above) is
  the route.
- Bounds. The semidefinite relaxation of min s' G s may sit near zero: G's rank
  is at most T - 1, far below the number of markets, which leaves the
  relaxation room, the same failure as the LP bound on number partitioning (0.27
  of the optimum on GeoLift). Measure before relying on it. The warm-startable
  bounds of Chalkis, Kleinert and Sofranac ("QUBO dual bounds via SDP plane
  projection method", arXiv:2312.15026), built on the quadratic convex
  reformulation for branch and bound, are the candidate to measure; Rehfeldt,
  Koch and Shinano ("Faster exact solution of sparse MaxCut and QUBO problems",
  Math. Program. Comput. 15 (2023) 445-470) is the exact branch-and-cut state of
  the art, whose reductions and separation assume sparsity that a Gram matrix
  does not have.
- Fixing. Autarkies and persistencies (Boros, ch. 5 of Punnen 2022) fix
  variables in every optimum from the roof dual: the QUBO counterpart of the
  reduced-cost elimination, to measure on the trajectory objective.
- Incumbents. QUBO heuristics supply incumbents to the exact certificate, never
  the proof: metaheuristics (Wang and Hao, ch. 9 of Punnen 2022: tabu search,
  path relinking), mean-field annealing (Veszeli and Vattay, PLoS ONE 17 (2022)
  e0273709), and recent hybrid solvers (VeloxQ, Pawlowski et al.,
  arXiv:2501.19221; QIS3, TuringQ, arXiv:2506.04596). Software: ch. 11 of
  Punnen 2022.
- Constraints. The whole design as one QUBO needs penalty terms for group
  membership, group size (2 to 4) and a budget, which distort the landscape and
  need tuning; Samanta, Wang, Hodges and Ferenczi ("An effective QUBO formulation
  for knapsack problems", IEEE QAI 2025, doi:10.1109/QAI63978.2025.00039) encode
  an inequality with two slack variables, the form a budget or size cap would
  take. The study keeps the constraints in the set-partitioning master instead.
- Random instances. The random QUBO (Natarajan, ch. 7 of Punnen 2022) and
  Mertens' random-cost picture of partitioning (phase 3) bear on how the
  proof's tree grows with T; check what the multidimensional partitioning
  literature says before claiming where the phase transition moves.
- Design, not optimisation: the Gram-Schmidt walk design (Harshaw, Savje,
  Spielman and Zhang, "Balancing covariates in randomized experiments with the
  Gram-Schmidt walk design", J. Amer. Statist. Assoc.) randomises while
  balancing vector covariates such as pretest paths, with a design-based
  variance bound; a comparison arm for phase 5.

### Phase 4: the exact design by default, strata past the column limit

#### 4a: the exact path as the default (built, `claude/pangeo-default-exact`)

The clustering heuristic `fast=True` selected was measured against the exact
path on simulated seasonal arms (`make_seasonal_sales_panel`, T = 60, design
window the first 42 periods, single-threaded):

| Q | Markets | Heuristic cost / optimum | Root bound alone certifies the heuristic to |
| --- | --- | --- | --- |
| 2 | 20 to 80 | 6.39 to 26.76 | 88.7 to 96.6% |
| 3 | 20 to 40 | 8.45 to 17.53 | 90.1 to 95.4% |
| 2 | 120 | 11.3 against the best design found (102.08 against 9.04) | 91.9% |

and at 1.66 to 2.13 times the optimum on arms with grouped factor structure (60
and 120 markets). With the small budgets the exact path proves the optimum at
40 markets Q = 3 in 60 s and at 80 markets Q = 2 in 228 s, and returns a
certified 9.21% gap at 120 markets Q = 2 in 936 s; 20M / 3M / 2M reach 7.73% in
1,691 s and the earlier 200M / 12M / 12M reach 6.13% in 4,717 s. The default
is the exact path with the small budgets, `fast` is deprecated, and the
heuristic runs only past `MAX_COLUMNS`. The automatic Q sweep stops below the
first Q the largest arm cannot score, so it never compares exact designs with
heuristic ones.

Negative result: POPMUSIC's cluster re-solves on threads (`claude/pangeo-popmusic-threads`,
kept unmerged) ran in 1,492 s against 1,495 s single-threaded at 120 markets,
with identical designs. Each wave's time sits in one tree (102.76 s against
0.017 s for the next), so a wave cannot be shared out.

#### 4b: strata past the column limit (next)

Past `MAX_COLUMNS` the arm is cut into strata and each stratum is designed
exactly, then cheap union moves between strata are kept only when they lower
both the fit-window and the held-out cost. Measured at Q = 2 on simulated
panels from a grouped factor model (4 communities, r = 4 community factors
whose loadings spread around each community's centre with sd 0.25 x 1.5, and a
masking dial m: 2 extra AR(1) factors whose loadings are drawn independently of
community with sd m x 1.5; design window 52 periods, held out the next 52,
after a burn-in of 200). Ratios are in-sample / held-out cost against the exact
whole-arm design, means over seeds 0 to 4 unless stated:

- Clusters as strata fail under masking. Rank-4 k-means on the level-removed
  paths went from 1.38 / 1.20 with no masking to 2.12 / 1.86 at mask 2.0, where
  it misassigned 50% of markets; the true communities as strata went from
  1.25 / 1.11 to 1.44 / 1.32. This is the tandem-analysis failure: a
  dimension-reduction step chosen without the cluster structure can keep the
  masking directions and lose the contributing ones (Yamamoto and Terada, CSDA
  79 (2014), section 2, p. 136).
- Re-optimising across strata repairs it. Starting from the cheaper of capped
  k-means and fGRC, passes that re-solve each pair of strata exactly as one
  arm reached 1.09 to 1.15 in sample and 1.03 to 1.10 held out at 64 markets
  (strata of 16), below the true communities as strata in sample at every
  masking level and held out at three of four (1.10 against 1.09 at m = 0.5).
- Scale (one panel each, seed 0, m = 1.0; 4 communities at 120 markets, 6 at
  240; default budgets). At 120 markets (3 strata of 40), the strata start at 1.203 / 1.094
  against a whole-arm design certified within 2.98%, and three passes reach
  1.033 / 1.017 in 456 s, against 2,177 s for the whole-arm design. At 240
  markets (6 strata of 40, past the column limit, so no whole-arm design) four
  passes lower the in-sample cost 12.9% from the strata start and the held-out
  cost 0.8%.
- Held-out gating. On the Trimmed Match example data (174 geos, 52 weeks; 4
  windows of 16 design and 8 held-out weeks; costs against the exact pairs
  design, medians over windows), the heuristic held out at 0.883, strata at
  0.391, ungated moves at 0.388 with 0.127 in sample (the gap is overfitting),
  and moves gated on the held-out window at 0.289 (Q = 2 throughout; 6
  strata). Gated moves were never worse held out than the strata in any
  window; the slowest union took 11.7 s.
- Strata sizes. Balanced k-means fixes the cluster sizes by assigning markets
  to pre-allocated slots with the Hungarian algorithm (Malinen and Franti,
  S+SSPR 2014, LNCS 8621, p. 35; `scipy.optimize.linear_sum_assignment`,
  checked against brute force with the sizes held fixed). Strata of 30 to 40
  markets keep each exact solve to seconds or minutes.

The specification (agreed 2026-11-28). Strata come from two sources, and they
are different objects.

Imposed strata. The user names one column, or several ordered from broad to
fine (regions, states within them). No supergeo crosses the finest level. The
arm's problem separates over the cells, so the cells' proved optima add up to
the proved optimum of the constrained design, provided `min_pairs` does not
bind across cells (it cannot when it is at most the sum over cells of the
fewest pairs each can hold). Every cell holds whole pairs, so every cell is in
both treatment and control. A finer label under two broader ones is refused.

Automatic strata. A device for a cell, or a whole arm, that the exact path
cannot design: past `MAX_COLUMNS`, or past a target size the user sets. They
are a starting design, repaired by the re-solves measured above, and are not
reported as market segments.

One criterion for both and for the hierarchy. The rows are the ones the cost
uses: each market's path on the estimation window with its level removed,
covariate columns stacked in with the objective's weights (the stacked rows
reproduce the group costs to a relative 2.5e-15, "Later" below). Under the
default cost a pair of markets costs the squared distance between their rows.
The squared distances over the pairs of a stratum of n markets sum to n W, W
its within-stratum sum of squares, so a perfect matching drawn at random costs
n W / (n - 1) on average and the stratum's optimal design costs no more: the
k-means objective on these rows is an upper bound on the stratified design's
cost, with a factor of 1.034 at n = 30. `strata_bound.py` enumerates every
matching at n = 8 and 10: the mean equals n W / (n - 1), and the optimum is
0.37 and 0.47 of it. The bound fixes the distance, not the strata.

Three operations on the user's tree, all by that criterion. A cell of workable
size is a stratum. A cell too large is split by balanced k-means inside the
cell (Malinen and Franti's slot assignment, above; even sizes at Q = 1, where
an odd stratum leaves a market out). A cell too small to design is merged with
the sibling under the same parent that raises W least (Ward's increase), going
up a level when a whole parent is too small, and the result names the merged
cells. Vichi, Cavicchia and Groenen build a hierarchy around a partition given
in advance the same way, Ward's method upward and bisecting k-means downward
under the k-means criterion (J. Classif. 39 (2022), p. 555, and Algorithm 2, p.
566); Peterson, Ghosh and Maitra run k-means first and merge its groups
hierarchically (Stat 7(1) (2018), section 2.2). Their merge distance, built to
recover clusters of general shape, is not taken: a chain-shaped stratum has a
large W.

What the strata must satisfy for PANGEO. They are built on the estimation
window alone, so the blank window's residuals stay out of sample. They are
deterministic (a fixed seed, several restarts, the lowest objective kept:
Holder, Lines and Bagnall recommend restarts and one distance through
initialisation, assignment, averaging and stopping, arXiv 2410.14269v1, section
4), since an analysis run rebuilds the design. Every stratum has at least two
markets and fits the exact path. And they are a function of pre-period data
alone, which leaves the pair coins and the randomisation inference as they are.

What is not claimed. Recovery of true blocks needs separation and enough
periods. Marti, Andler, Nielsen and Donnat give the separability conditions
and a rate of sqrt(log N / T), and in their simulation of 265 series Ward's
method had converged after 250 observations (they recommend it with Spearman
correlations on a window of 250) while single and average linkage had not
after 500 (IJCAI 2016, sections 3.2, 4 and 5). Design
windows of 40 to 100 weeks with 100 to 200 markets are below that, and the
balanced sizes are PANGEO's constraint, not the data's. The result therefore
reports the objective, the bound and a stability figure (the agreement of the
strata fitted on the two halves of the estimation window), and the strata are
judged by held-out design cost, as Mattera, Scepi and Kaur judge clusterings by
out-of-sample portfolio results (Soft Comput. 29 (2025), abstract; their
k-means prototype, eq. (12), p. 4224, is the equal-weight average of its
cluster, here a supergeo).

The twin test. Zhang, Panagiotelis and Li keep a hierarchy's structure and
permute its series at random, 100 times, and find that most such twins do not
do significantly worse than the clustered hierarchy in forecast reconciliation,
with predefined clusters in simulation too (arXiv 2404.06064v2, sections 4 and
5, pp. 16 to 23). Their setting is not design, so the finding does not carry
over; the test does. Random strata of the same sizes, inside the same imposed
cells, designed and repaired the same way, are the placebo: the clustering step
stays only if it beats its twins on held-out cost, or reaches the same cost in
less time. The same comparison tells a user what an imposed split costs.

The twin test, measured (`strata_twins.py`: the grouped factor panels above, 64
markets, 4 strata of 16, Q = 2, seeds 0 to 4, three twins a panel). Costs are
over the exact whole-arm design's, in sample / held out. Seconds cover a
start's solves and its passes of re-solves; the four masking levels ran at
once, one single-threaded process each on four cores.

| masking | start | before the re-solves | after | seconds: mean (median; most) |
|---|---|---|---|---|
| 0.0 | clustered | 1.25 / 1.10 | 1.06 / 1.03 | 6.1 (2.5; 17) |
| 0.0 | twins | 2.03 / 1.53 | 1.07 / 1.06 | 423 (169; 1,739) |
| 0.0 | true communities | 1.25 / 1.11 | 1.05 / 1.02 | 5.1 (3.0; 9) |
| 0.5 | clustered | 1.28 / 1.14 | 1.08 / 1.04 | 3.6 (2.7; 8) |
| 0.5 | twins | 2.11 / 1.70 | 1.10 / 1.05 | 223 (25; 1,122) |
| 0.5 | true communities | 1.28 / 1.10 | 1.09 / 1.00 | 2.9 (2.1; 7) |
| 1.0 | clustered | 1.35 / 1.18 | 1.10 / 1.03 | 2.5 (1.7; 6) |
| 1.0 | twins | 2.28 / 1.86 | 1.10 / 1.04 | 45 (28; 219) |
| 1.0 | true communities | 1.33 / 1.14 | 1.09 / 1.04 | 3.7 (3.0; 7) |
| 2.0 | clustered | 1.69 / 1.47 | 1.16 / 1.13 | 7.7 (7.7; 12) |
| 2.0 | twins | 2.69 / 2.37 | 1.19 / 1.15 | 16 (13; 62) |
| 2.0 | true communities | 1.44 / 1.32 | 1.14 / 1.06 | 2.8 (3.2; 4) |

- After the re-solves the twins end within 1 to 3 points of the clustered start
  in sample and 1 to 2 held out. The clustered start is the lower on average at
  every masking level, by less than the spread across seeds: a twin was worse
  held out in 33 of 60 cases and worse in sample in 43.
- The difference is time. Over the 20 panels the clustered start took 5.0 s on
  average and a twin 177 s (medians 2.9 and 21.5; a twin was the slower in 49
  of 60 cases, and the slowest took 1,739 s). Re-solving the union of two
  random strata is the expensive problem when the communities are clear; at
  masking 2.0 it is 7.7 s against 16.
- The clustered start and the true communities are alike before and after
  (1.39 / 1.22 to 1.10 / 1.06 against 1.33 / 1.17 to 1.09 / 1.03 over the four
  levels).
- Decision: the clustering step stays, for the time it saves. The design the
  re-solves reach owes little to how the strata were drawn, which is the
  reading behind reporting automatic strata as a device.
- For imposed strata no re-solve crosses a stratum, so the column before the
  re-solves is the price of the constraint: 1.25 to 1.44 in sample (1.10 to
  1.32 held out) when the strata are the true communities, and 2.03 to 2.69
  (1.53 to 2.37) when they are arbitrary.

Ruled out as the distance: autocorrelation-based discrepancies (Caiado and
Crato, Int. J. Data Sci. Anal. 22:166 (2026), section 3, p. 5), which compare
each series' own dependence structure, so two independent markets with the
same autocorrelations are at distance zero and pair badly; and correlation
distance, which ignores amplitude where the cost does not (our reading of the
cost, not a claim of those papers).

The build, in order: (1) imposed strata, one column or nested columns, the
exact path within each cell; (2) automatic strata inside the cells that need
them, with the gated re-solves, replacing `fast_partition`; (3) the whole-arm
certificate at 211 markets (avenue 1 after 4c). Acceptance: on the 4b panels,
mean held-out cost within 10% of the whole-arm design where one exists (the
criterion was held-out cost within 10% on every panel until 2026-11-29; see
"Closing the twin test's gap" for why it changed); no fallback warning past
`MAX_COLUMNS`; and the twin test's result reported, the clustering step kept
only if it passes. Steps (1) and (2) are built (#1200, #1203, #1204); step (3)
is built on `claude/pangeo-streamed-survivors` ("Step 3, built" below).

Closing the twin test's gap (`strata_gap.py`: the twin test's 64-market panels,
Q = 2, strata of 16, five seeds at masking 0.0 and 2.0, every variant on the
library's own `balanced_kmeans`, `resolve_pairs`, `resolve_neighbourhoods` and
`solve_exact` at main bb647d9b, single-threaded, one run at a time). With the
pair passes alone the split design missed the per-panel criterion at masking
2.0. Mean cost over the exact whole-arm design's, in sample / held out, the
worst held-out panel in brackets:

| Variant | Masking 0.0 | Masking 2.0 | Seconds at 2.0 |
| --- | --- | --- | --- |
| Pair passes, strata of 16 | 1.051 / 1.048 (1.119) | 1.160 / 1.071 (1.166) | 9 |
| Up to 30 passes | identical | identical | 28 |
| Best of five k-means seeds | 1.041 / 1.026 (1.053) | 1.110 / 1.073 (1.115) | 48 |
| Strata of 22 | 1.034 / 1.044 (1.148) | 1.062 / 1.056 (1.156) | 27 |
| Strata of 32 | 1.000 / 1.000 (1.000) | 1.000 / 1.000 (1.000) | 46 |
| Neighbourhoods, strata of 16 (built) | 1.046 / 1.038 (1.119) | 1.113 / 1.049 (1.095) | 12 |
| Neighbourhoods, strata of 22 | 1.030 / 1.041 (1.106) | 1.060 / 1.057 (1.156) | 29 |

- More passes change nothing: the passes had converged.
- Two strata of 32 are trivially exact, since their union is the whole arm;
  past 148 markets at Q = 2, where the library splits, no union of two strata
  is the whole arm.
- The neighbourhood re-solves (each group with the groups whose centroids lie
  nearest it, up to 32 markets, designed exactly and kept when cheaper: the
  move POPMUSIC makes inside an arm the exact path scores, here scored one
  neighbourhood at a time) are the one lever that lowers the in-sample cost
  without a larger stratum. With strata of 22 the library holds a
  neighbourhood to 32 markets; a prototype that let it reach 44 measured
  1.037 / 1.055 at masking 2.0, in 103 s.
- Held-out cost on one panel moves by about 5 to 15% for reasons the method
  does not decide: designs 1 to 2% above the optimum in sample came in below it
  on the held-out window (1.016 in sample, 0.972 held out), and others above
  it (1.075 in sample, 1.150 held out). No variant meets the per-panel
  criterion at both masking levels; every variant meets the mean.

Where the library splits (`strata_large.py`: the same panel model with 160 and
212 markets, masking 2.0, seed 0, design window 52, held out 52, Q = 2, every
default). No exact whole-arm design exists at these sizes, so the comparison is
the design before and after the neighbourhoods.

| Markets | Strata | Total | Neighbourhoods | Their change in sample / held out |
| --- | --- | --- | --- | --- |
| 160, strata up to 74 | | over 7,000 s, not finished | | |
| 160, strata of 16 | 10 of 16 | 97 s | 20 s, 9 moves | -2.9% / -4.0% |
| 212, strata of 16 | 14 of 15 or 16 | 193 s | 85 s, 17 moves | -5.3% / -2.6% |

With strata at the union limit (74 markets at Q = 2), the run at #1204's
commit 861ff59c did not finish in 7,000 s: every re-solve of two strata held
up to 148 markets, at the limit of the exact path, each with a whole arm's node
budgets. Before #1204 the same arm fell back to the clustering heuristic in
under a second. Strata of 16 (`pipeline.STRATUM`) are therefore the default,
`max_stratum_size` the way to ask for others.

Within cities or across them (`strata_cities.py`: three cities of ten stores,
each city its own linear factor model (seasonal with one factor, weather-driven
with two, trend and quarterly promotions with three), two store types a city
whose loadings, weather sensitivities and promotion lifts differ, a national
factor, city events, store-level annual and monthly cycles, AR(1) noise; 104
weeks, design window 73, held out 31; Q = 2, five seeds, at main bb647d9b).
Cost over the exact whole-arm design's, in sample / held out:

| Seed | City strata | City strata split at 5 | Split across cities, seeding the search | The split alone |
| --- | --- | --- | --- | --- |
| 0 | 1.037 / 0.975 | 1.037 / 0.975 | 0.958 / 0.853 | 0.958 / 0.853 |
| 1 | 1.045 / 0.980 | 1.045 / 0.980 | 1.000 / 1.000 | 1.014 / 1.105 |
| 2 | 1.007 / 0.899 | 1.007 / 0.899 | 1.000 / 1.000 | 1.000 / 1.000 |
| 3 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 4 | 1.081 / 0.600 | 1.081 / 0.600 | 1.000 / 1.000 | 1.035 / 0.570 |

- The whole-arm search stopped at certified gaps of 14.78%, 13.79% and 16.80%
  on seeds 0 to 2 and proved its optimum on seeds 3 and 4, in 30 to 97 s.
- Splitting each city in two costs nothing: re-solving the two halves together
  gives back the city's own optimum.
- The split, seeding the search, is never worse than the search alone or the
  split alone; on seed 0 it returned the split's design and its certified gap
  fell from 14.78% to 11.00%. The split alone took 3 to 32 s.
- Keeping pairs within cities cost 0 to 8% in sample and was 0 to 40% cheaper
  on the held-out window: pairs that cross cities fit the design window partly
  by chance on this model. `compare_unstratified=True` reports this price from
  one fit.

Strata on a planted design (`strata_planted.py`, logs in
`strata_planted_results/`; tables by `strata_planted_summary.py`). The studies
above compare costs. These two ask whether the clustering keeps a known good
design's groups together (A), and what each design does to the effect estimate
(C). 64 markets in 16 planted groups of four, Q = 2, strata of 16 (forced: the
library designs 64 markets whole), r = 4 AR(1) factors, design window 52
periods, held out 52, ten seeds a cell, single-threaded, at main 2eb31544. A
group's markets load c + s d and c - s d on one side and c + s d' and c - s d'
on the other, so both sides average c'F_t in every period and the planted
design costs zero without noise. The dial s spreads a group's markets around
its centre; SIM is their mean squared distance over the mean over all pairs (0:
partners are neighbours; 1: as far apart as random markets). Noise sd sigma
per market and period. clu0 / rnd0 are balanced k-means / random strata of the
same sizes, each designed exactly; clu / rnd the same after the library's
re-solves (pairs of strata, then neighbourhoods; clu asserted equal to
`_design_on_automatic_strata`). C draws 400 fair coins per design (one per
group), adds delta to the treated side in each of 13 post periods, and scores
the library's design-based contrast (`effects._randomization_inference`:
within-group difference in differences, matched-pair standard error, sign-flip
p-value).

A at sigma 0.5: KEPT, the share of planted groups inside one stratum; cost over
the exact whole-arm design's, in sample / held out.

| s | SIM | KEPT clustered | KEPT random | clu0 | rnd0 | clu | rnd | planted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.05 | 0.97 | 0.01 | 1.15 / 0.97 | 3.16 / 2.40 | 1.01 / 0.99 | 1.02 / 1.00 | 1.64 / 0.96 |
| 0.25 | 0.13 | 0.76 | 0.01 | 1.31 / 1.05 | 2.29 / 1.80 | 1.05 / 0.98 | 1.09 / 0.98 | 1.21 / 0.78 |
| 0.5 | 0.31 | 0.44 | 0.01 | 1.53 / 1.31 | 2.42 / 2.16 | 1.12 / 1.07 | 1.12 / 1.10 | 1.12 / 0.81 |
| 1 | 0.69 | 0.14 | 0.01 | 2.12 / 2.26 | 3.01 / 2.87 | 1.22 / 1.27 | 1.20 / 1.25 | 1.02 / 0.85 |
| 2 | 1.06 | 0.01 | 0.01 | 4.03 / 4.82 | 5.90 / 6.81 | 1.75 / 2.21 | 1.84 / 2.27 | 1.00 / 1.00 |

C at sigma 0.5, the sign-flip contrast: RMSE over the planted design's, and
power at delta = 0.2 (the planted design's RMSE is 0.08 to 0.09).

| s | exact | clu0 | rnd0 | clu | rnd |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.97, 1.00 | 1.08, 1.00 | 2.00, 0.65 | 1.02, 0.99 | 1.01, 1.00 |
| 0.25 | 1.38, 0.93 | 1.37, 0.89 | 2.06, 0.65 | 1.45, 0.89 | 1.31, 0.93 |
| 0.5 | 1.22, 0.96 | 1.72, 0.77 | 2.43, 0.54 | 1.25, 0.96 | 1.44, 0.90 |
| 1 | 1.24, 0.98 | 2.15, 0.65 | 2.53, 0.54 | 1.45, 0.88 | 1.64, 0.83 |
| 2 | 0.97, 1.00 | 2.91, 0.42 | 4.00, 0.24 | 2.02, 0.69 | 2.06, 0.68 |

- The clustering keeps a design's groups together in proportion to how alike
  their markets are: 97% of planted groups when partners are neighbours, 1% (the
  random rate, (15/63)(14/62)(13/61)) when they lie as far apart as random
  markets. At sigma 2.0, where noise dominates the distances (SIM 0.47 at
  s = 0), 81% falling to 1%.
- Before the re-solves the clustered strata beat random ones in every cell, on
  cost (1.15 to 4.03 against 2.29 to 5.90 at sigma 0.5) and on the estimate
  (RMSE 1.08 to 2.91 against 2.00 to 4.00 of the planted design's).
- After the re-solves clustered and random strata end level: in-sample costs
  within 0 to 0.09 of each other, RMSE within 0.01 to 0.19 (the clustered
  strata lower in 5 of the 10 cells), power within 0.06. This repeats the twin test with the estimate as the measure:
  what the clustering buys is the start, not the end. It is not faster here
  except at s = 0 and sigma 0.5 (5.6 s against 136 s).
- When a good design's groups join dissimilar markets (s = 1 to 2, SIM 0.7 to
  1.1), the strata path misses it: 1.22 to 1.75 the exact design's cost in
  sample, 1.27 to 2.21 held out, RMSE 1.45 to 2.02 the planted design's against
  0.97 to 1.24 for the exact design, and power 0.69 to 0.88 at delta = 0.2
  against 0.98 to 1.00.
  Neither strata nor neighbourhoods built on distance can join markets that
  are far apart. The roadmap's own panels sit at this end: their good groups'
  markets lie 0.88 to 0.95 of the mean distance apart (phase 4c, "The cause is
  the cost"). A search over every group (4c, avenue 1) has no such limit.
- At sigma 2.0 every design is within 3 to 10% of the exact design's cost after
  the re-solves, and RMSE 1.07 to 1.33 of the planted design's; the noise hides
  the structure the dial sets.
- The exact design overfits the design window: the planted design costs 1.00
  to 1.80 times as much in sample and 0.78 to 1.00 as much held out, and the exact
  design's RMSE is up to 1.38 times the planted design's. The lowest in-sample
  cost is not the best estimate.
- The sign-flip test holds its level for every design (size 0.05 to 0.06,
  coverage 0.94 to 0.96), as randomisation inference does by construction. The
  program Augmented DiD intervals do not: size 0.07 to 0.16 and coverage 0.84
  to 0.93, the planted design included (0.08 to 0.09). That is an estimator finding,
  independent of the strata; its RCA is phase 5f, item 4.

Anticlustered strata on the planted design (negative). The clustered strata put
similar markets together, and the planted design's good groups join dissimilar
ones, so the opposite criterion was tried: anticlustering, which maximises the
within-stratum sum of squares on the cost's rows so that every stratum spreads
over the arm (`strata_anti.py`, an exchange method from seeded random starts;
the anticlustering problem of Papenberg and Klau, cited at phase 4c). Same
harness and grid as "Strata on a planted design" (`strata_planted.py`, arms
anti0 and anti), at main 649d5f01. A container restart stopped the grid after
64 of its 100 panels (logs in `strata_anti_results/`): sigma 0.5 at s = 0
(7 seeds), 1 and 2 (19 panels between them); sigma 2.0 at every s but 0.5 (9
seeds at s = 0.5 and 2). The panels missing fall where every arm already
agreed. Cost over the exact design's in sample, and the sign-flip contrast's
RMSE over the planted design's, after the re-solves:

| sigma | s | Strata alone: clustered / random / anti | After re-solves: clustered / random / anti | RMSE: clustered / random / anti |
| --- | --- | --- | --- | --- |
| 0.5 | 0 | 1.15 / 3.09 / 3.25 | 1.01 / 1.03 / 1.01 | 1.02 / 0.95 / 0.98 |
| 0.5 | 1 | 2.12 / 3.01 / 3.19 | 1.22 / 1.20 / 1.23 | 1.45 / 1.64 / 1.54 |
| 0.5 | 2 | 4.06 / 6.09 / 6.75 | 1.75 / 1.86 / 1.81 | 2.03 / 2.14 / 1.97 |
| 2.0 | 2 | 1.42 / 1.68 / 1.71 | 1.10 / 1.09 / 1.08 | 1.35 / 1.32 / 1.25 |

- As a start, anticlustered strata are the dearest at every spread, a little
  above random ones: they keep 0 to 3% of planted groups inside one stratum,
  the random rate.
- After the re-solves the three end level, as clustered and random did before.
  The anticlustered RMSE is a little lower than the clustered at s = 2 and a
  little higher at s = 1, inside the spread across seeds.
- Why: spreading each stratum over the arm does not put a market with its own
  complementary partners. A group of four lands inside one stratum of 16 about
  as often as by chance. Strata that keep the cheap groups whole have to be
  built from the cost itself, from which markets form cheap groups: the root
  LP's groups and the groups its bound keeps (next).

LP-guided strata on the planted design. Strata built from the cost: the root
LP's primal over its near-zero reduced costs gives each pair of markets an
affinity A_ij, the LP weight of the groups holding both, and strata of the given
sizes keep the most affinity inside them, by Kernighan-Lin passes over pairs of
strata from the clustered strata (`strata_lp.py`; Kernighan and Lin's bisection
heuristic applied pairwise). Single swaps alone stalled at 75% of the planted
groups kept on one panel at s = 2, because a group split two and two between
strata gains nothing from any one swap. Same harness and grid as above
(`strata_planted.py`, arms lp0 and lp), at aee31bf1, all 100 panels (logs in
`strata_lp_results/`; sigma 0.5 at s = 0.25 and 0.5 ran in four pieces,
`run_0.5_a1` to `a4`, after the first process was stopped for speed). Kept is
the share of planted groups inside one stratum; cost over the exact design's in
sample; RMSE of the sign-flip contrast over the planted design's; power at
delta 0.1. Clustered / random / anti / LP:

| sigma | s | Kept: clu / LP | Strata alone | After re-solves | RMSE | Power: clu / LP |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 0.97 / 0.35 | 1.15 / 3.16 / 3.26 / 1.31 | 1.01 / 1.02 / 1.01 / 1.00 | 1.02 / 1.01 / 0.98 / 0.96 | 0.63 / 0.68 |
| 0.5 | 0.25 | 0.76 / 0.19 | 1.31 / 2.29 / 2.57 / 1.78 | 1.05 / 1.09 / 1.09 / 1.07 | 1.45 / 1.31 / 1.36 / 1.37 | 0.41 / 0.44 |
| 0.5 | 0.5 | 0.44 / 0.20 | 1.53 / 2.42 / 2.38 / 1.97 | 1.12 / 1.12 / 1.13 / 1.10 | 1.25 / 1.44 / 1.48 / 1.32 | 0.49 / 0.44 |
| 0.5 | 1 | 0.14 / 0.32 | 2.12 / 3.01 / 3.19 / 2.08 | 1.22 / 1.20 / 1.23 / 1.13 | 1.45 / 1.64 / 1.54 / 1.37 | 0.39 / 0.41 |
| 0.5 | 2 | 0.01 / 1.00 | 4.03 / 5.90 / 6.69 / 1.00 | 1.75 / 1.84 / 1.76 / 1.00 | 2.02 / 2.06 / 1.90 / 0.97 | 0.24 / 0.67 |
| 2.0 | 0 | 0.81 / 0.06 | 1.22 / 1.44 / 1.51 / 1.16 | 1.04 / 1.03 / 1.04 / 1.03 | 1.10 / 1.07 / 1.11 / 1.24 | 0.10 / 0.07 |
| 2.0 | 0.25 | 0.68 / 0.04 | 1.25 / 1.44 / 1.51 / 1.15 | 1.05 / 1.06 / 1.05 / 1.02 | 1.11 / 1.23 / 1.10 / 1.18 | 0.09 / 0.08 |
| 2.0 | 0.5 | 0.46 / 0.01 | 1.29 / 1.45 / 1.50 / 1.14 | 1.06 / 1.05 / 1.06 / 1.03 | 1.22 / 1.19 / 1.28 / 1.15 | 0.07 / 0.08 |
| 2.0 | 1 | 0.11 / 0.01 | 1.34 / 1.51 / 1.55 / 1.19 | 1.07 / 1.06 / 1.06 / 1.02 | 1.26 / 1.24 / 1.12 / 1.24 | 0.07 / 0.07 |
| 2.0 | 2 | 0.01 / 0.03 | 1.42 / 1.66 / 1.71 / 1.40 | 1.10 / 1.09 / 1.08 / 1.05 | 1.31 / 1.33 / 1.25 / 1.17 | 0.08 / 0.09 |

- Where the planted groups are the cheap design (sigma 0.5, s = 2: the exact
  design finds all of them), the LP strata keep every one, and the strata's
  design is the exact design before any re-solve: cost 1.00 against 1.75 to
  1.84 after the re-solves for the other three, RMSE 0.97 against 1.90 to 2.06,
  power 0.67 against 0.24.
- At sigma 0.5, s = 1 the LP strata give the lowest cost after the re-solves
  (1.13 against 1.20 to 1.23) and the lowest RMSE (1.37 against 1.45 to 1.64).
- After the re-solves the LP strata are the cheapest arm or within 0.02 of it in
  every cell. Alone, they are the cheapest start at sigma 2.0 and at sigma 0.5
  for s of 1 or more; at sigma 0.5 for s of 0.5 or less the clustered strata
  start lower (1.15 against 1.31 at s = 0), and the re-solves close the
  difference.
- Kept is not the measure where the planted groups are not the cheap design.
  For s below 1 at sigma 0.5, and at every s at sigma 2.0, the exact design
  holds 0 to 51% of the planted groups, so strata that keep them (the clustered
  ones at s = 0) keep groups the optimum does not use. The LP strata keep the
  groups the LP uses instead.
- One cell runs against the LP strata: sigma 2.0, s = 0, RMSE 1.24 against
  1.07 to 1.11 with the same cost (1.03 against 1.03 to 1.04). The paired
  difference from the clustered strata over the 10 seeds is 0.14 with standard
  error 0.07, two standard errors; per seed the LP ratio runs 0.99 to 1.72 and
  the clustered 0.81 to 1.71. At equal in-sample cost the designs differ only in
  which of many near-equal groupings each picks, which the in-sample cost
  cannot rank (the overfitting finding above).
- Time: the LP and Kernighan-Lin passes cost 2 to 47 s a panel at 64 markets,
  in line with the other arms' strata and re-solves.

So the LP strata help where the cost has structure the strata could break
(about 2x the precision at low noise and large spread) and match the other
arms elsewhere, with one cell at two standard errors against them. Before they
are built past the column limit, three checks: the partition step against an
exact partition of the affinity at 64 markets (whether Kernighan-Lin leaves
affinity behind); strata of unequal sizes, so a group of four is not split by a
size bound; and Träff's direct k-way moves (Träff, Oper. Res. Lett. 34 (2006) 621-629, p. 626) only if the exact check finds a gap.

The exact check, first part (scratch, 64 markets, strata of 16). The kept
affinity is at most the LP's total affinity, sum over groups of x_g times the
group's pairs. Where the root LP is integral (16 groups) Kernighan-Lin from the
clustered start reaches that total, so it is optimal; on 24 panels across the
grid this held on every integral one. Where the LP is fractional (about 64
groups) it keeps 65 to 77% of the total, and 20 random restarts add 0.3 to 3.4
points. An exact partition (HiGHS on the linearised model, market 0 fixed to
stratum 0, 600 s limit) on four fractional panels:

| sigma | s | seed | Kernighan-Lin | Exact, best found | Exact, bound | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 2 | 0.875 | 0.917 | 0.917 | optimal, 71 s |
| 0.5 | 0.5 | 0 | 0.649 | 0.655 | 0.921 | time limit |
| 2.0 | 0 | 0 | 0.697 | 0.715 | 0.896 | time limit |
| 2.0 | 2 | 2 | 0.686 | 0.657 | 0.926 | time limit |

Kernighan-Lin leaves 1 to 4 points of the total behind where an answer is
known (4.2 on the solved panel; the restarts reach 0.906 there). The rest of
the shortfall is open: the exact bound stays near 0.9 after 600 s, so the
model cannot say whether strata of 16 can hold it. Whether the 1 to 4 points
move the design is the next measure, cheaper than any partition method:
the restarts' strata through the same re-solves on the cells where the LP is
fractional.

Measured (scratch, 80 panels: sigma 0.5 at s = 0, 0.25, 0.5, 1 and sigma 2.0
at s = 0, 0.5, 1, 2, seeds 0 to 9). The shipped strata (Kernighan-Lin from the
clustered start) against the best of those and 20 random-start runs, both
through `strata_planted.strata_designs`. On 7 panels the restarts found nothing
better; on the other 73 they kept 0.7 to 2.5 points more of the total
affinity. Design cost over the exact design's after the re-solves, shipped /
restarts:

| sigma | s | Panels | Kept | After re-solves | Restarts better / worse |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 6 | 0.871 / 0.896 | 1.005 / 1.003 | 1 / 1 |
| 0.5 | 0.25 | 10 | 0.699 / 0.722 | 1.073 / 1.065 | 5 / 5 |
| 0.5 | 0.5 | 10 | 0.680 / 0.694 | 1.098 / 1.082 | 7 / 3 |
| 0.5 | 1 | 9 | 0.675 / 0.694 | 1.139 / 1.186 | 2 / 7 |
| 2.0 | 0 | 10 | 0.711 / 0.732 | 1.025 / 1.018 | 5 / 5 |
| 2.0 | 0.5 | 10 | 0.720 / 0.737 | 1.027 / 1.026 | 7 / 3 |
| 2.0 | 1 | 8 | 0.721 / 0.728 | 1.021 / 1.034 | 1 / 7 |
| 2.0 | 2 | 10 | 0.689 / 0.706 | 1.054 / 1.054 | 5 / 5 |

Over the 73 panels the restarts change the final cost by +0.003 (standard
error 0.005), better on 33 and worse on 36, by up to 0.22 on one panel. More
affinity kept does not give a cheaper design: past what Kernighan-Lin keeps,
the affinity is spread over overlapping fractional groups the design cannot
all use, and the re-solves decide the rest. The partition step is settled;
Träff's direct k-way moves and a better partition search are not taken up.
Next: strata of unequal sizes, then the LP strata past the column limit.

Unequal strata sizes (negative). `kl_partition` and `lp_strata` take bounds
[lo, hi]: passes of single moves alternate with the swap passes, so a stratum
can grow or shrink instead of splitting a group to fill its size. At 64 markets
under a cap of 16, four strata are full, so slack needs a fifth: the arms are
the shipped four of 16 (eq4), five equal strata of 12 or 13 (eq5, which
separates the fifth stratum from the slack), and five with sizes free in
[8, 16] (sl5). Scratch, 90 panels (the 80 above plus sigma 0.5 at s = 2),
through `strata_planted.strata_designs`. Cost over the exact design's after
the re-solves:

| sigma | s | Kept: eq4 / eq5 / sl5 | Strata alone | After re-solves | sl5 better / worse than eq4 |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 0.872 / 0.839 / 0.866 | 1.35 / 3.07 / 1.64 | 1.004 / 1.007 / 1.042 | 1 / 4 |
| 0.5 | 0.25 | 0.699 / 0.671 / 0.687 | 1.78 / 2.76 / 2.34 | 1.073 / 1.054 / 1.056 | 6 / 3 |
| 0.5 | 0.5 | 0.680 / 0.645 / 0.661 | 1.97 / 3.58 / 2.56 | 1.098 / 1.118 / 1.106 | 6 / 4 |
| 0.5 | 1 | 0.708 / 0.672 / 0.690 | 2.08 / 4.84 / 2.97 | 1.125 / 1.226 / 1.229 | 2 / 7 |
| 0.5 | 2 | 1.000 / 0.938 / 1.000 | 1.00 / 9.40 / 1.00 | 1.000 / 1.681 / 1.000 | 0 / 0 |
| 2.0 | 0 | 0.711 / 0.679 / 0.702 | 1.16 / 1.97 / 1.45 | 1.025 / 1.043 / 1.029 | 5 / 4 |
| 2.0 | 0.5 | 0.720 / 0.682 / 0.703 | 1.15 / 2.09 / 1.56 | 1.027 / 1.038 / 1.053 | 5 / 5 |
| 2.0 | 1 | 0.720 / 0.678 / 0.688 | 1.19 / 2.20 / 1.65 | 1.022 / 1.053 / 1.062 | 0 / 10 |
| 2.0 | 2 | 0.689 / 0.652 / 0.678 | 1.40 / 2.60 / 1.90 | 1.054 / 1.060 / 1.138 | 2 / 8 |

- Over the 90 panels the free sizes raise the final cost by 0.032 (standard
  error 0.009), better on 27 and worse on 45. Five equal strata raise it by
  0.095 (0.024), by 0.68 at sigma 0.5, s = 2, where the size 13 splits planted
  groups of four.
- The slack recovers the affinity a fifth stratum loses (0.866 against 0.839
  at s = 0) and the planted groups at s = 2, but not the cost: strata of 8 to
  12 hold fewer candidate groups for the exact solve and for the re-solves
  than strata of 16, and that loss is larger than what the slack keeps.
- Kept and design cost move apart again, as with the restarts above: the
  affinity is not the quantity the design pays for past the first strata.

So the strata stay as they are: the fewest that fit the cap, equal in size.
The bounds stay in the study code (the tests pin them), not in the library.
The partition side of the LP strata is settled; next is building them past the
column limit.

Subspace strata (negative). A split's gap is the sum of c_i y_i over the
level-removed paths, with c_i = 1/|A| on one side and -1/|B| on the other, so
the c_i sum to zero and a group is cheap when its markets are nearly affinely
dependent: a pair near one point, a 1-v-2 triple near a line with the single
market at the midpoint of the other two, a group of four near a plane. Such
markets can lie far apart (phase 4c: 0.88 to 0.95 of the mean distance), where
k-means strata split them. Strata near low-dimensional affine subspaces might
keep them whole. The check: balanced affine K-subspaces of rank 1, 2 and 3
(`strata_subspace.ksub`: the subspace clustering objective of Hillebrand et
al., arXiv 2608.14215v1, section 2, without its connectivity graph, by their
Lloyd-style alternation, with the library's assignment over size slots for the
strata sizes; 20 seeded starts and the k-means strata, the lowest residual
kept), on `strata.cost_rows(Y, "ss_res")` with the sizes of
`strata.split_sizes(n, 16)`, against the library's balanced k-means strata
(rank 0) and the exact expectation for random strata of the same sizes. Kept is
the share of a design's groups inside one stratum. The designs: the exact
design (`columns.solve_exact`, Q = 2, every default; all 47 proved optimal),
and on the planted panels also the planted design. The panels: seasonal
(`make_seasonal_sales_panel`, one arm of 24, 32, 40 or 48 markets, 42 design
periods, seeds 0 to 4); retail (random subsets of 32, 40 or 48 of the 126
control municipalities of the Masini and Medeiros panel, the last 52 weeks
before treatment, seeds 0 to 4); planted (`strata_planted.panel` at 64
markets, sigma 0.5, seeds 0 to 2). Scratch runs at 0416bc1a (the
`separate_halves` branch, merged as #1237), logs in
`strata_subspace_results/`; three panels rerun at aaef04d8 with the committed
module give the same lines. Kept (groups kept), and the panels where rank 1 / 2 / 3 keeps
more / fewer than k-means:

| Panels | Design | Panels, groups | Spread | Random | k-means | Rank 1 | Rank 2 | Rank 3 | More / fewer than k-means |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal | exact | 20, 180 | 0.94 | 0.055 | 0.139 (25) | 0.100 (18) | 0.122 (22) | 0.089 (16) | 7/7, 8/10, 2/8 |
| retail | exact | 15, 151 | 0.82 | 0.052 | 0.318 (48) | 0.185 (28) | 0.126 (19) | 0.046 (7) | 1/12, 1/13, 0/14 |
| planted s = 0 | exact | 3, 48 | 0.80 | 0.011 | 0.146 (7) | 0.167 (8) | 0.083 (4) | 0.146 (7) | 1/1, 1/2, 0/0 |
| planted s = 0 | planted | 3, 48 | 0.24 | 0.011 | 0.958 (46) | 0.958 (46) | 0.958 (46) | 0.958 (46) | 1/1, 1/1, 0/0 |
| planted s = 0.5 | exact | 3, 48 | 0.85 | 0.011 | 0.188 (9) | 0.167 (8) | 0.146 (7) | 0.021 (1) | 1/2, 0/2, 0/2 |
| planted s = 0.5 | planted | 3, 48 | 0.58 | 0.011 | 0.438 (21) | 0.333 (16) | 0.292 (14) | 0.042 (2) | 0/2, 0/3, 0/3 |
| planted s = 1 | exact | 3, 48 | 0.90 | 0.011 | 0.042 (2) | 0.062 (3) | 0.042 (2) | 0.042 (2) | 1/0, 1/1, 1/1 |
| planted s = 1 | planted | 3, 48 | 0.84 | 0.011 | 0.062 (3) | 0.104 (5) | 0.000 (0) | 0.021 (1) | 1/0, 0/2, 1/2 |
| planted s = 2 | exact = planted | 3, 48 | 1.03 | 0.011 | 0.000 (0) | 0.021 (1) | 0.042 (2) | 0.021 (1) | 1/0, 2/0, 1/0 |

Spread is the mean distance between a group's markets over the mean over all
pairs, on the level-removed paths (phase 4c).

- Over the 47 exact designs (523 groups), k-means keeps 0.174, ranks 1, 2 and
  3 keep 0.126, 0.107 and 0.065, and random strata 0.038. Every rank keeps
  more than chance and less than k-means, and the higher ranks keep the least.
- On the retail subsets k-means keeps more than every rank on 12 to 14 of the
  15 panels. On the seasonal panels rank 1 keeps more on 7 panels and fewer on
  7, and fewer in total (18 groups against 25).
- On the planted panels at s of 1 or more, where k-means keeps 0 to 3 of 48
  groups, the ranks keep 0 to 5 of 48. At s = 2 the exact design is the
  planted one, and no strata here keep it.
- The strata take at most 0.2 s a panel, so their time is not the obstacle.

Why: a group's flatness is a relation among its own 2 to 4 markets. A stratum
of 12 to 16 markets holds 3 to 8 groups, each near its own point, line or
plane, and together they span more directions than a subspace of rank 1 to 3
through the stratum can follow. What the fitted subspace follows is the
directions the stratum's markets share, so a market's distance to it says how
the market loads on those, not which markets complete its group. Strata that
keep cheap groups whole have to be built from the cost, as the LP-guided strata
are: on the planted panels at sigma 0.5 they keep 0.32 of the planted groups at
s = 1 and all of them at s = 2 (the table above), against at most 0.104 and
0.042 for a rank here. The idea is closed.

LP affinity inside the exact range (queued, not started). The LP-guided strata
(`strata_lp.py`) group markets by the root LP's affinity A_ij, the LP weight of
the groups holding both i and j, where every earlier step grouped them by the
distance between their paths. Two steps of the exact path still use path
distance, and one more test could use the affinity:

1. POPMUSIC's clusters (`popmusic.clusters`) and the strata path's neighbourhood
   re-solves (`strata.resolve_neighbourhoods`) gather a design's groups by the
   distance between their centroids. The planted-design studies show the cheap
   regroupings join markets far apart, and at 120 markets POPMUSIC improved
   nothing from its start (phase 3, POPMUSIC). The test: clusters of the groups
   whose markets share the most affinity, against the centroid clusters, at the
   same node budget on the 120-market arms; measured by the final design and its
   certified gap.
2. An exact split. Every design that costs at most z uses only groups with
   reduced cost at most z - L, so when those groups, read as links between their
   markets, fall into several connected pieces, the arm is several independent
   arms and each is solved alone with its proof. The root LP is fractional in
   one piece (phase 4c), so the expectation is one piece; the check takes
   minutes, and a near-split would point at branching on the few groups that
   join the pieces.
   Measured (2026-12-09; `exact_split.py`, `exact_split_results/`), not
   built. With z the proved optimum (the best case: no incumbent is lower),
   the groups whose reduced cost is at most z - L, and again at z 1.01 and
   z 1.05, read as links between their markets:
   - At Q = 2 every arm is one piece: the twin test's community panels (64
     markets, spread 0.25, masking 0 and 2, four panels), the planted-design
     panels (s = 0, 1 and 2 at sigma 0.5, four panels, root gap 0 on three),
     and panels whose four communities share no factor at all (48 markets,
     three seeds). Of the surviving groups, 59 to 100% hold markets of two
     communities.
   - At Q = 1 the disjoint-factor panels (64 markets, three seeds) do split at
     z: into 4, 8 and 9 pieces, no surviving pair crossing a community. Pairs
     already have an exact matcher (phase 0c), so the split buys nothing there.
   - Why Q = 2 glues communities: a group's cost is the squared distance
     between its halves' means. Take two pairs, each within one community,
     with level-removed differences d1 and d2; together they cost
     |d1|^2 + |d2|^2. Put one market of each pair on each side of one group
     and its cost is |d1 + d2|^2 / 4, about a quarter of that when d1 and d2
     are uncorrelated. A group of 2 against 2 that crosses communities is
     cheaper than the two pairs it replaces, so the cheapest groups cross, and
     the reduced costs keep them. The split cannot appear under this cost at
     Q of 2 or more, whatever the panel's structure; strata that follow
     communities are a device for time, not a decomposition of the optimum.
3. Ryan-Foster branching (#117) branches on whether two markets share a group;
   the LP's mass on that event is A_ij, so the affinity is already the quantity
   that branching rule reads.

Affinity strata with free sizes. Measured (2026-12-10;
`strata_affinity.py`, `strata_affinity_results/`), not built. The question:
can the strata find groups of markets from the root LP's affinity A_ij, with
their number and sizes left free, so that strata follow structure where it
exists and nothing is imposed where it does not? Four builders at Q = 2 on
64-market panels, caps 16 and 24: balanced k-means on the paths (the current
start), k-means followed by Kernighan-Lin moves on A (the current strata),
average linkage on A merged under the cap (Charikar et al. 2019), and the
average-linkage leaf order cut into segments by a dynamic programme (Aydin et
al. 2016). Five panel kinds, four seeds each: planted designs, the twin
test's communities, communities with disjoint factors, four communities of
unequal sizes, and a null panel with no communities. Each stratum is solved
exactly, then the design is re-solved over pairs and neighbourhoods.
- The affinity builders keep 0.66 to 0.78 of A inside strata and 0.28 to 0.48
  of the optimum's groups whole, against 0.30 to 0.49 and 0.06 to 0.20 for
  k-means. k-means with Kernighan-Lin moves scores the same as the two
  affinity builders on both measures.
- After the re-solves the geometric mean of the final cost over z is 1.064
  (average linkage), 1.062 (line cut), 1.056 (k-means with moves) and 1.069
  (k-means), over 40 runs each; 37 to 40 of the 40 runs of each builder end
  above z. The re-solves take 64 to 94 s after the affinity builders and the
  moves, against 15 s after k-means.
- The null panel keeps as much affinity inside strata (0.69 to 0.76) as the
  panels with communities, so the kept share does not detect structure. The
  lifetime rule of Fred and Jain (2005), the count of clusters whose merge
  height interval is longest, picks 19 to 63 strata of 64 markets, on null and
  structured panels alike.
- Why: when the root gap is positive (1.6 to 7.2% here) the LP's support is
  about n fractional groups joined in one piece, and on the probed panels the
  optimum's groups carry 2.2 to 5.3 of their 16 units of LP weight. The affinity is a weak,
  diffuse signal of groups of 2 to 4 markets, and the cheapest groups cross
  communities (item 2 above), so free-sized strata from A recover neither the
  optimum's groups nor the panel's communities better than k-means with moves.
The idea is closed: the current strata stay.

Near-optimal groups split by the strata. Measured (2026-12-10;
`survivor_cut.py`, `survivor_cut_results/`), not built. A stratification can
use a group only when all its markets share a stratum, and every design of cost
at most z(1 + g) uses only groups whose reduced cost is at most z(1 + g) - L.
If the share of those groups a partition splits decided its final cost, the
strata should be built to split few of them. The same 160 runs (each builder's
strata rebuilt identically, z as recorded):
- At g = 0 a median of 5,295 groups survive, almost all of two markets against
  two. The builders split 0.90 (k-means) to 0.96 (average linkage) of them; 1.0
  is every survivor, and a random partition into strata of the same sizes
  splits 0.97 to 0.99 on three panels checked. At 1% and 5% the shares rise by
  at most 0.02.
- Pooled over the 160 runs, the split share ranks with the final cost over z
  (Spearman +0.46 at g = 0) because harder panels raise both. Among the four
  builders on one panel and cap, the mean rank correlation is -0.02 at g = 0
  and -0.05 at 1%: which builder splits fewer near-optimal groups says nothing
  about which ends lower. Its correlation with the re-solve time is -0.29.
- Why: the near-optimal groups are thousands of overlapping groups of four
  spread over all 64 markets, and a partition into 3 or 4 strata keeps only a
  few percent of them whatever it optimises. The re-solves over pairs and
  neighbourhoods, which put markets of different strata back together, decide
  the final cost.
The strata are not the step to improve for a design closer to z. The next
candidate is the re-solve stage: neighbourhoods built from the near-optimal
groups the strata split, against the current centroid neighbourhoods, at the
same solve budget.

Neighbourhoods gathered by near-optimal groups. Measured (2026-12-10;
`resolve_survivor.py`, `resolve_survivor_results/`), not built. The library's
re-solve gathers, for each group of the design, the groups whose centroids lie
nearest. The alternative grows each neighbourhood by the groups that share the
most near-optimal groups with the markets already taken, each weighted by
(U - L - rc) / (U - L), where U is the incumbent's cost: it needs the incumbent
and the root LP, not z. Both start from the same design (k-means with moves at
caps 16 and 24, and k-means at cap 16, each stratum solved exactly and passed
over pairs of strata), at the same market limit and sweep cap; 60 runs on the
20 panels above.
- Geometric mean of the final cost over z: 1.0600 against 1.0654 for the
  centroid neighbourhoods, from 1.0782 at the start. The paired log ratio is
  -0.0051 with standard error 0.0035, about 1.5 standard errors: the new
  neighbourhoods end lower on 22 runs and higher on 13, and tie on 25.
- They win on the planted, twin and unequal panels (9 of 12 planted runs
  lower, none higher) and lose on the disjoint and null ones (1 of 12
  disjoint runs lower, 7 higher). On the planted panels the centroid
  neighbourhoods often improve nothing from the start: one sweep of 16
  solves finds no move.
- Cost: 29 exact solves and 6.5 s per run against 24 and 5.7 s.
- The better of the two on each run gives 1.0555. The two searches stop at
  different local optima, so the next test runs them in sequence, not one in
  place of the other.

The two re-solves in sequence. Measured (2026-12-10; `resolve_sequence.py`,
`resolve_sequence_results/`), not built. Same 60 runs, same start, four arms:
centroid alone (c), survivor alone (s), centroid then survivor (cs), survivor
then centroid (sc). The second step of a sequence takes its survivors at the
slack its own start leaves, U - L with U the first step's cost.
- Geometric mean of the final cost over z: c 1.0654, s 1.0600, cs 1.0563,
  sc 1.0534, against 1.0555 for the better of c and s on each run, picked
  after the fact. sc ends lower than s on 17 runs and never higher (paired
  log ratio -0.0063, standard error 0.0025); lower than c on 23 and higher
  on 4 (-0.0114, 0.0028). cs and sc differ by +0.0028 (0.0014), cs lower on
  10 and higher on 15.
- sc is the lowest on every panel kind but the disjoint one (1.0200 against
  cs 1.0182) and reaches z on 3 runs, against 1 for s and cs and none for c.
  The gap to z that is left is 5.3% on average, from 7.8% at the start.
- Cost: 50 exact solves and 8.4 s per run against 29 and 4.9 s for s alone,
  about the sum of the two.
- The sequence gains about 0.6 points of the remaining gap over the survivor
  re-solve alone, at twice the solves. The re-solves stop well short of z on
  every kind, so the gap is in what the neighbourhoods reach, not which
  neighbourhood is gathered first.

Not on this list: partition-based bounds (overlapping blocks plateau near 11%,
#121) and multilevel coarsening, which fixes strongly paired markets
heuristically where the exact search does not need it. Taken up after the
LP-guided strata are built past the column limit, unless they show a large gain
first.

#### Step 3, built: the certified search past the column limit

`streamed.py` (`claude/pangeo-streamed-survivors`): the root LP by column
generation with streamed pricing, the Lagrangian bound L in one more pass,
elimination at the automatic strata's cost U into a pool of the survivors
(each with its row of the complete pool), and the exact path's quick search,
proof, POPMUSIC and certify rounds on them. The arm's bound is
max(L, min(B, U)) for the survivors' bound B; when more than `MAX_COLUMNS`
groups survive U, U is lowered in one pass to the largest of 1,024 steps
between L and U that fits. PANGEO runs it by default past `MAX_COLUMNS`
(`certify_past_column_limit=False` returns the strata's design alone). Measured
end to end through `PANGEO(...).fit()`, every default, one thread
(`make_seasonal_sales_panel`, seed 0, T = 60, frac_E 0.7, Q = 2):

| Markets | Groups | Strata design | Cutoff U | Survivors | Design | Bound | Certified gap | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 160 | 26,977,000 | 15.226 | 15.226 | 4,163,897 | 11.862 | 10.157 | 14.4% | 31 min |
| 211 | 81,825,800 | 20.752 | 20.316 | 19,986,544 | 14.894 | 12.345 | 17.1% | 97 min |

(160 from the scratch prototype of the same chain, `p4s3/proto.py`; 211 from the
library.) At 211 the time splits into the strata (about 2.5 min), the root LP
(21 rounds, 28 min), the survivor pass (2.5 min), the quick search (42 min, at
its cap), the proof (13 min, at its cap), POPMUSIC (3 min, no change) and one
certify round (4 min, at its cap). The design is 22% (160) and 28% (211)
cheaper than the strata's. The gap is the bound's: the certify round raised
nothing at 211, so the gap is the design over L, and closing it is the bound
work of item #117, not this path. Acceptance met: a certified gap and no
fallback at 211 markets.

#### 4c: streamed scoring, the exact path past the column limit (measured; built as step 3 above)

`MAX_COLUMNS` is a memory limit, not a time limit: the exact path scores every
group once and keeps all of them (members, cost, both bounds, split; about 64
bytes a group at Q = 2, plus the root LP's and the search's working copies).
Scoring itself is cheap, so groups can be scored as they are enumerated and
kept only when they can matter. Measured single-threaded and alone on the
machine, with PANGEO's own compiled `_score_group` in a streaming loop
(scratch `q34/stream_score.py`, `q34/stream_cg.py`; seasonal panels from
`make_seasonal_sales_panel`, seed 0, T = 60, design window the first 42
periods; the stacked panel is the weather panel of the Tucker POC below):

- One streamed pass equals `score_columns`: at 60 markets the same 523,625
  groups, the same sum of costs and the same minimum, bit for bit.
- Pass time. At 120 markets, 8,502,550 groups in 6.3 s (1.34 million a
  second), against 6.5 s for `score_columns`, which stores them all; at 212
  markets, 83,391,631 groups in 60.8 s. On the stacked three-series panel (156
  columns per market), 11.1 s at 120 markets and 106.6 s at 212. A reduced-cost
  test inside the loop adds 1 to 2 s per pass.
- The root LP streamed. Column generation as `root_lp` runs it, but each round's
  pricing is one streamed pass that keeps only the most negative reduced costs;
  the Lagrangian bound with the final duals is one more pass, with the rounding
  bounds of `lagrangian_bound`, and elimination at an incumbent z one more.

| Markets | Rounds (streamed / stored) | LP value and bound L | Survivors at z (streamed / stored) | Time (streamed / stored) |
| --- | --- | --- | --- | --- |
| 40 | 6 / 6 | 4.165353, equal | 1,403 / 1,403 of 102,050 at the optimum 4.889056 | 0.7 s / 0.2 s |
| 120 | 13 / 14 | 8.306326, equal | 210,300 / 210,217 of 8,502,550 at 9.426645 | 94 + 6 s / 7 + 11 s |

  The survivor counts at 120 differ because the LP has more than one optimal
  dual; both sets are valid. Of the 94 s, 81 s are the passes and 0.7 s the
  LPs, and the first seven rounds only climb from the seeds' LP value (10,157)
  to 31.8.

What it opens, and what it does not:

- Elimination is rigorous, so the best design over the survivors is the best
  design overall. At 120 markets 2.5% of the groups survive; if 211 markets is
  similar, about 2 million, within the column limit, and 211 markets becomes
  the problem the exact path already solves below 148: root bound, elimination,
  the search, POPMUSIC and the certified gap.
- It does not narrow the root LP's gap, which is what has stopped proofs past
  about 80 markets at Q = 2 (8.31 against the best known 9.04 at 120 markets,
  8%; the cuts and branching rules of phase 3b closed at most 14% of it, RLT
  63% at 8,392 s). On seasonal panels the deliverable at 211 markets is a
  certified gap, not a proof. Panels whose markets fall into latent groups had
  root gaps of 1.4 to 4.6% and proofs at 120 markets (phase 3b), so real DMA
  panels may do better; only a measurement on one says.
- The MDE grows with about the square root of the design's cost, so a
  certified 5% gap bounds the MDE within about 2.5% of the optimum's.

Avenues, in order:

1. Certified designs at 211 markets: streamed root LP, elimination at a good
   z (4b's strata with their exact re-solves supply it, and a better z leaves
   fewer survivors), then the existing search on the survivors. Unmeasured
   engineering: parts of the search locate a group by its position in the full
   enumeration (`column_index`), so it cannot yet run on a pool of survivors
   alone; the first step is to find every such place. Acceptance: at 211
   markets, a design with a certified gap and no fallback warning.
2. Size bands or regional constraints (the "Later" item below): groups only
   among similar-sized or nearby markets. They shrink the problem and may
   narrow the root gap, since cheap groups can no longer cancel across distant
   markets, which is what decides whether a proof is reachable.
3. Stronger relaxations. Measured below: subset-row cuts close 3 to 11% of
   the gap and run out; RLT-2 was already built on the groups that fit in the
   gap (phase 3b: 63.3% at 40 markets in 8,392 s), so restricting it to the
   survivors is not a new saving. What remains is a cheaper approximation of
   RLT-2. Measured since (the section on solving the pair relaxation): its
   cuts in the group variables, from one LP over the support's pairs. Not
   built: the root gain does not carry into the proof, and at 120 markets a
   hundred cuts close 7.3% of the gap.
4. Speed. The passes are 86% of the time and score groups independently, so
   they split across threads; seeding the LP with a good design's groups should
   remove the climbing rounds; and the projected pricing filter (the Tucker item
   below) skips exact scoring for groups that cannot enter a round. Estimated
   at 15 to 25 minutes for the root LP at 211 markets as it stands, from 61 s a
   pass and the round counts above.

#### Measured after 4c: column generation, guessed gaps, subset-row cuts

All on the seasonal panels of 4c (seed 0, T = 60, design window the first 42
periods, Q = 2), single-threaded, priced over the stored pool so that a round
counts one streamed pass (scratch `q34/cg_variants.py`, `q34/guess_gap.py`,
`q34/sr_cuts.py`).

Column-generation variants. Every variant ends at the same LP value as
`root_lp`.

| Variant | Rounds at 40 markets | Rounds at 120 markets |
| --- | --- | --- |
| `root_lp`'s rule: the 5n most negative groups | 6 | 14 |
| the cover rows relaxed to >= 1, over-covered rows restored to = 1 when nothing prices out | 9 (2 restores) | 11 (2 restores) |
| the batch plus a set of disjoint negative groups | 6 | 12 |
| seeded also with `fast_partition`'s design | 7 | 12 |
| disjoint negative groups only | 19 | 32 |
| the relaxed rows with disjoint groups only | 20 | 28 |

The relaxed rows and the disjoint columns are Sato and Izunaga's accelerations
(Comput. Oper. Res. 106 (2019): the relaxation, after Sato and Fukumura, section
3.2, p. 239; one column per vertex-disjoint pricing round, section 3.3,
p. 240). The relaxed rows save 3 of 14 rounds at 120 markets, a fifth of the
streamed time; disjoint columns alone add at most n/2 columns a round and are
slower. Threads on the passes buy more than either.

Guessed gaps. Elimination at an incumbent is the reduced problem of Baldacci,
Christofides and Mingozzi (Math. Program. 115 (2008), section 4.1, p. 360):
keep the columns whose reduced cost is smaller than the gap between a valid
upper bound and the dual bound, and solve the rest exactly. Wang et al.
(Transp. Sci. 57(6) (2023), section 4.3, p. 1591) guess the upper bound instead,
zbar = (1 + alpha) L, and raise it until the reduced problem returns a design
at or below it, which is then optimal: no incumbent is needed. With HiGHS
(`scipy.optimize.milp`, gaps 0, 900 s per solve) on the reduced exact cover and
alpha in steps of 3%:

| Markets | Root gap to the optimum | First optimal design | Proof | `solve_exact` |
| --- | --- | --- | --- | --- |
| 40 | 17.4% | alpha 9%, 516 of 102,050 groups | alpha 18%, 1,473 groups, 66 s of MIPs in all | 7 s |
| 60 | 10.2% | alpha 6%, 1,766 of 523,625 groups | alpha 12%, 5,505 groups, 915 s of MIPs in all | 42 s |
| 80 | 6.9% | none in 900 s at alpha 3% (1,608 of 1,666,900 groups; best 6.340322, 1.3% above the optimum) | none | 288 s |

Every proof matched `solve_exact`. Two findings: reduced pools of 0.1 to 0.5%
of the groups hold designs within 1.5% of the optimum, a source of z at 211
markets with no incumbent needed; and HiGHS is far slower on the reduced exact
cover than PANGEO's own search, so the reduced pool goes to the search, not to
a general MIP solver. When a step returns a design z* above zbar, the next step
should set alpha = z* / L - 1 directly (the reduced problem at that gap is
complete for z*); the stepping above solved four needless MIPs at 40 markets.

Subset-row cuts. For a triple S of markets, the groups holding at least two of
S sum to at most 1 in every exact cover. Separated exactly over all triples at
the LP point (left-hand side w_ab + w_ac + w_bc - 2 t_abc from the point's pair
and triple weights), up to 100 a round, with the cuts' duals in full pricing:

| Markets | Cuts until none is violated | Gap closed | Survivors at the best design known |
| --- | --- | --- | --- |
| 40 | 41 | 10.8% | 1,403 to 1,336 |
| 60 | 28 | 6.3% | 4,250 to 3,995 |
| 80 | 23 | 2.8% | 8,003 to 7,790 |
| 120 | 30 | 3.0% | 107,747 to 103,573 (z = 9.041550) |

Negative, and shrinking with the arm, as the clique and odd-set cuts were. The
objective is linear in the group variables, so any bound gain comes from the
polytope: the LP's fractional optimum sits at a vertex of the cover polytope
that no exact cover reaches, and a cut helps only if it separates that vertex.
Triples are one weak family of such cuts. RLT-2 closes 63.3% at 40 markets
with valid inequalities of the same polytope (projected from pair space), so
stronger cover-space inequalities exist; the open question is a family that is
cheap to separate. The next section separates the projected inequalities
themselves, one LP a cut.

The incumbent decides the pool. At 120 markets, elimination at the best design
known (9.041550) keeps 107,747 groups; at the default budgets' design
(9.426645), 210,300. A better z halves the survivors.

Elimination and every bound computed after it. Let z be the cost of a feasible
design (its rigorous upper bound), L a rigorous Lagrangian bound at duals
(pi, sigma), and S the groups whose rigorous reduced cost is at most z - L.
Every design D and every group H in it satisfy cost(D) >= L + rc_H (phase 2),
so a design holding a group outside S costs more than z, which is at least the
optimum; an optimal design uses S alone. The optimum over S is the optimum, and
any rigorous lower bound for the problem restricted to S (an LP, cuts, RLT, a
search's certificate) is a rigorous lower bound for the whole arm. Conditions:
the reduced costs and L rigorous (as `lagrangian_bound` forms them), z a real
design's cost, and the restricted bound rigorous itself. Phase 3b's RLT-2 build
already used this, keeping only the pairs of groups that fit in the gap.

### Measured: solving the pair relaxation, and the restricted interior point's stall

The pair-product relaxation (RLT-2 above; Sherali and Lee's first level) closes
63.3% of the column LP's gap at 40 markets, but its LP took 8,392 s. These
measurements ask how to solve it faster, and what that means for its scale.
Scripts and the exact commands are in `rlt_ipm/` (its README); the panel is
`make_seasonal_sales_panel` seed 0, Q = 2, single-threaded.

Solvers on the full LP at 40 markets (1,403 groups, 199,142 pairs, 52,025 rows,
2,030,826 nonzeros):

| solver | result |
| --- | --- |
| HiGHS interior point (ipx, scipy) | 4.623153 in 8,392 s |
| PDLP (highspy 1.16, optimality tolerance 1e-4), alone | optimal in 681 s; bound from its duals 4.622873, 99.9% of the relaxation's gain |
| Clarabel (augmented system, AMD ordering) | 26 iterations in 3,815 s (147 s each), stopped at the time limit; bound from its duals 4.621811 |
| HiGHS `solver=hipo` | ran simplex (135,437 iterations, no interior point iterations), stopped at 5,084 s: the option did not select an interior point |
| subgradient, volume and monotone dual-ascent steps on a block Lagrangian | none moved the bound off the column LP's: at the first point every block's solution is arbitrary, and the zero-cost cycles among the master's support groups absorb the ascent's cost moves |
| disaggregated bundle on the same block Lagrangian, LP master (`rlt_bundle_box.py`, `rlt_bundle_l1.py`) | none moved the bound off the column LP's in 63 to 176 iterations (up to 1,742 s): with Liu's (2019) l-infinity box, D fell from 0.05 to 1e-7 in 60 null steps; with an l1 proximal term (w0 = 0.1 and 0.02), no serious step with a nonzero move; the master LP took 897 s and 1,694 s of the two l1 runs against 57 s and 68 s for the blocks |
| the pair-gap elementary inequalities (the projection of the relaxation that needs no pair variables; Sherali and Lee, Propositions 2 and 4) | 13.2% of the gap, the same as Balas's elementary inequalities without the gap test: the relaxation's strength is in the pair variables, not in a cheap family of group-space cuts |

PDLP returns no duals when it stops at a time limit, so a bound from it exists
only when it finishes. The normal matrix A Theta A' of the 40-market LP has
12.2 million nonzeros, 0.45% of its 52,025^2 entries; the obstacle to a direct
factorisation is fill, which Clarabel's 147 s per iteration measures.

The bundle runs used one cut per block per pass on 1,078 feasible blocks and
199,142 multipliers, at 40 markets, Q = 2. Two failure modes showed. A box
trust region in that many dimensions puts every pair no cut involves at a
corner, so each trial point moves all coordinates by D and the box can only
shrink. With an l1 penalty such pairs stay at the centre, but at mu = 0 each
block's optimum is a large face, a block whose costs the step did not change
returns the same vertex, and only the 11 to 200 blocks the step touched add a
cut, so the model learns slowly while the master grows. The literature points
the same way. Frangioni and Gallo (1999) beat LP solvers with a bundle on a
Lagrangian of an LP when the dual is far smaller than the LP: the largest
dual in their tables has 4,672 multipliers, on an LP of 2.4e5 variables (Table
XII, p. 384), and their code "does not appear to be a good choice for problems
with a small number of commodities, unless the instances are very large" (p.
391). Here the
dual has one multiplier per pair variable, so it is as large as the LP it
replaces, and Frangioni (2020, p. 99) names the cost that follows: when the
subproblems are "easy but 'many', the cost of the disaggregate MP can become by
far the computational bottleneck". Frangioni and
Gorgone's (2014) remedy, an "easy" component held exactly in the master, would
with every block held exactly make the master the stabilised pair LP itself.
Of the methods measured, PDLP on the full LP is the one that reaches this bound
at 40 markets.

The size that limits the relaxation is the pair count, not the solver: 199,142
pairs at 40 markets, and, scaling the survivor counts, of order 2 million at 60,
6 million at 80 and 10^9 at 120. A support-restricted interior point with pair
pricing (Zanetti and Gondzio, sections 3.2 to 3.4) stores only the support and
prices the rest, so it would remove that limit if the support stays small. A
prototype (`sparse_ipm2.py`) reached the LP value at 20 markets in 24 iterations
(bound 5.0738116454, the optimum) and stalled at 24 markets.

The stall, as a five-why ladder. Incident: 24 markets, 8,867 rows, reference
4.344031 (HiGHS simplex, 626 s). From iteration 53, mu fell to 1e-21 while the
primal residual stayed at 5e-5 and the support froze at 12,783 of 16,832 pairs;
200 iterations, no convergence. The run reproduces exactly.

| link | candidate | result | evidence |
| --- | --- | --- | --- |
| support | the leave rule drops pairs needed for feasibility | cleared as the first cause | the second version removed none and stalled the same way |
| restricted problem | the frozen support is infeasible | eliminated | HiGHS on the support at iteration 53: optimal at 4.344030813 |
| Newton solve | the primal direction is wrong | the failing link | the relative residual of A_J dv = rp grows from 1e-10 to 1e-4 (iteration 29), 0.5 (53) and 1 to 30 (54 on); the dual side holds at 1e-16 |
| shift | C1: the diagonal shift is 1e-10 times the largest diagonal entry, so it grows with theta_max | cause | at iteration 40 it gives 1.3e-3, against 1.2e-9 (no shift, LDL'), 2.9e-8 (shift relative to each entry) and 1.4e-10 (regularised augmented system with refinement) |
| centring | C2: mu falls about 30x per iteration while the primal residual does not, so theta spans 30 orders of magnitude | cause | at iteration 58 no solve variant recovers the direction (every one at 1 or above) |
| support | C3: up to m = 8,867 pairs removed in one iteration | cause | the removed values, each under 1e-6, sum to a residual of 1e-3 |
| support | C4: pairs removed late are priced back in, at v = s = sqrt(mu), next to the boundary | cause on the facially reduced LP | every step collapse there (to 0.000 to 0.05) follows a re-entry while removals continue |
| data | 648 of 8,867 rows of A_J dependent (b consistent) | condition, not a cause | 20 markets has 389 dependent rows of 3,140 and converges |
| data | no strictly feasible point | condition, not a cause | see below; the stall survives on the reduced, strictly feasible face |

The ablation at 24 markets, each arm one change from its neighbour:

| arm | shift | centring guard | removal | result |
| --- | --- | --- | --- | --- |
| baseline | max diagonal | off | cap m | stalls |
| A1 | per entry | off | cap m | stalls (8,867 removed at iteration 63, then mu collapses) |
| A2 | max diagonal | on | none triggered | stalls (solve residual 1 from iteration 54) |
| A3 | per entry | on | cap m | stalls (residual jumps 4.9e-5 to 1.3e-3 after a mass removal) |
| A4 | per entry | on | off | optimal, 80 iterations, 4.3440307658 |
| A5 | per entry | on | cap m/50 | optimal, 80 iterations, 4.3440307658 |
| A6 | per entry | off | off | stalls (mu 3e-23, theta 1e-31 to 5e21) |

The guard holds the centring target at or above mu_0 |rp| / (10 |rp_0|), so
complementarity falls no faster than the primal residual; MOSEK's homogeneous
algorithm has this property by construction when the step uses eta = 1 -
gamma (Andersen and Andersen 2000, eqs. (8.10) and (8.11), p. 205), and MOSEK
requires full row rank, checked in preprocessing (p. 211 and section 8).

The relaxation has no strictly feasible point. The gap filter keeps only pairs
that fit in the gap, which cuts the polytope down to the neighbourhood of the
optimal designs. At 20 markets 3,504 of 3,552 columns (98.6%) are zero in every
feasible solution; at 24 markets 4,559 of 17,671, each certified by an exposing
vector y with A'y >= 0, b'y = 0 (dual-side facial reduction, Im and Wolkowicz),
after which the face is strictly feasible (t* = 0.25 at 20 markets, 1.8e-4 at
24) and has 5,351 independent rows. The singleton-row and forcing-constraint
rules of presolve (Andersen and Andersen 1995) find 24 of the 168 dead groups at
20 markets; the rest needs the exposing-vector LP, which at 24 markets took 158
s by interior point (dual simplex stalled in phase 1 on it). A primal-side
reduction with tolerances removed feasible columns at 24 markets (its LP's
optimum came out at 4.5918, above 4.344031); only the certified one is used.
On the face, the reduced problem's duals bound the full LP only after the
exposing vectors are added back (20 markets: -76 without them, 5.0738116453
with them).

On the face, the dual norm falls from 3e4 to 4 to 10, but the original settings
still stall (mu 1e-21, primal residual 5e-5): the missing strict feasibility is
a condition, and C1 and C2 are independent causes. The fixed settings with
removals capped at m/50 also stall there (C4). With the shift fix, the guard and
no removal before convergence, the face solves in 59 iterations (bound
4.3440265019 through the certificate, 1.0e-6 below the reference), against 80
for A4 on the unreduced LP, with 5,351 rows to factor instead of 8,867.

Open when the RCA ended, in the order they mattered for a build (the
subsections below take them up): whether this configuration holds on
other arms and seeds; the solve accuracy at convergence (the primal residual of
the solve reaches 1e-4 by iteration 48 on the face); a homogeneous-model step in
place of the guard; the entry threshold (pairs priced between -1e-3 and 0 wait
until the restricted problem converges); the starting point; row and column
scaling; and the support size as pairs grow with the rows fixed, which no run
so far tests (24 markets has 1.9 pairs per row). The cost of finding the face
is part of the scaling question: the exposing-vector LP is as large as the
relaxation.

#### After the RCA: other arms and seeds

The configuration that solved the 24-market LP (the per-entry shift, the guard,
no removal before convergence) on eight arms, with the certified face as a
second arm of each test (`rlt_ipm/run_general.sh`). The Mediterranean arm is the
26 never-treated units with `mediterranean == 1` of the hotel panel
(`data/RawData/hotelex.csv` of github.com/jgreathouse9/GSUmetricspolicy at
commit 2702b63), periods 188 to 239, outcome `indexed_price`: group LP bound
2838.850304, optimum 2992.016428, a 5.12% gap.

| arm | relaxation closes | face (columns / rows) | on the face | unreduced LP |
|---|---|---|---|---|
| 20 markets, seed 0 | 100% | 32 / 45 | optimal, 143 iterations | optimal, 38 |
| 24, seed 0 | 86.8% | 13,112 / 5,351 | optimal, 59 | optimal, 80 |
| 24, seed 1 | 100% | 32 / 31 | optimal, 25 | optimal, 35 |
| 24, seed 2 | 100% | 32 / 31 | fails: the restricted start is infeasible | optimal, 50 |
| 30, seed 0 | 100% | 9,472 / 5,034, after two reductions | optimal, 111; bound not recovered | optimal, 74 |
| 30, seed 1 | 100% | 8,991 / 4,880 | optimal, 45 | optimal, 77 |
| 30, seed 2 | 100% | 310 / 294 | optimal, 51 | optimal, 71 |
| Mediterranean, 26 | 100% | 153 / 145 | optimal, 27 | optimal, 49 |

The three fixes on the unreduced LP hold on every arm. Facial reduction adds two
failure modes of its own. On a face of 32 columns the starting support (half the
rows' count of pairs) leaves the restricted LP infeasible, a fifth cause of
failure beside C1 to C4. And at 30 markets, seed 0, the first exposing-vector LP
ended unconverged; its certificate is inexact, the bound mapped back through it
came out at -83, and the crossover that would repair it stalled in phase 1. The
reduction is an optional presolve, not part of the method.

#### After the RCA: the support as pairs grow

Criterion 3 for a build was that the support stays a small multiple of the rows
as the pairs grow. At 24 markets, seed 0, `GROUP_GAP_FACTOR` and
`PAIR_GAP_FACTOR` keep the groups and pairs fitting in a multiple of the gap
(valid, weaker relaxations with more pairs per row); the interior point runs
with the fixes and no removal, so its peak support is every pair priced in
(`rlt_ipm/run_scaling.sh`).

| groups | rows | pairs | peak support | positive pairs at HiGHS's vertex |
|---|---|---|---|---|
| 419 | 8,867 | 16,832 | 13,449 | 3,072 |
| 419 | 8,867 | 33,331 | 21,618 | 3,553 |
| 419 | 8,867 | 39,830 | 23,101 | 3,600 |
| 548 | 11,595 | 28,463 | 21,251 | 3,371 |
| 668 | 14,127 | 43,635 | 30,009 | 3,551 |
| 792 | 16,746 | 62,199 | 39,722 at iteration 92, then out of memory | 3,608 |

The solution stays the same size (3,072 to 3,608 positive pairs) while the
support grows with the pool: pricing after every interior-point step fills the
support with pairs that end at zero. Changing the support only between solves
(`rlt_ipm/pair_cg.py`: the restricted LP solved to a tolerance that follows the
gap, then every pair priced) reaches the optimum at 24 markets in 18 rounds and
485 s with a peak of 12,621 pairs, 1.42 a row, when no pair leaves; with pairs
leaving after two rounds at zero it takes 40 rounds and 898 s, the peak is
12,871 and 15,105 pairs enter at some round. A pair at zero is a constraint of
the dual, and removing it lets the duals move to where it prices out again. The
support any pricing method must hold is 1.4 to 2.6 pairs a row, set by the rows.
Criterion 3 is not met: pricing saves the pairs beyond that multiple and leaves
an LP of the rows' size, 52,025 rows at 40 markets.

#### After the RCA: rows added lazily

Pricing leaves an LP of the rows' size, so the rows were made lazy too
(`rlt_ipm/rlt_rowgen.py`). Summing group H's block over the units not in H
gives one valid row, sum_G |G| w_GH = (n - |H|) x_H, since every G in a pair
with H is disjoint from it. The restricted LP keeps the cover, cardinality and
per-group cardinality rows, the full block of each group in a set S and this
surrogate row for every other group, and the pairs in a working set, with
artificials at cost 100 on every row (HiGHS dual simplex). When x_H = 0 the
surrogate forces every w_GH to zero, so a solution with x_H = 0 outside S
satisfies every block and is optimal for the full LP once no pair prices out.
Each round prices every pair, adds the 2,000 most negative, and gives the full
block to every group outside S whose block rows are violated by more than 1e-7.
S starts at the root LP's support. The approach rests on few groups being
positive at the relaxation's solution.

| | 20 markets | 24 markets | 40 markets |
|---|---|---|---|
| groups with full blocks | 144 of 182 | 414 of 419 | 694 of 1,403 at round 8, 130 to 180 added a round |
| rows of the restricted LP | 2,564 of 3,322 | 8,772 of 9,286 | 27,183 of 53,428, rising |
| pairs in the working set | 3,178 of 3,187 | 15,214 of 16,832 | 14,000 |
| value | 5.0738116454 (the optimum), round 17 | 4.3440307723 at round 10 | not reached; artificials at 32 |
| time | 12 s | 2,285 s to the value, 300 to 840 s a solve | 1,970 s in round 7's solve |

At 24 markets 176 of the 419 groups are positive at the relaxation's solution,
and the intermediate solutions spread over 130 to 180 groups outside S each
round, so S grows to every group and the rows come back, solved slower than the
full LP by HiGHS simplex (626 s) or the pair generation above (485 s). The
groups positive in the cut loop below (at most 144 at 120 markets) are those of
the group LP's points, not of this relaxation's solution. Pricing a pair reads
a few row duals, so the pairs can be streamed without being listed; the rows
cannot.

#### The bound by cuts in the group variables

For a fixed x the rows in w are a feasibility system, so the relaxation projects
onto the group variables as cuts sum_H alpha_H x_H <= 0, one for each Farkas
certificate of that system (Benders decomposition with the pair variables as
the subproblem; Bonami and Minoux optimise over the rank-1 lift-and-project
closure the same way, section 2.5, pp. 294 to 295). A pair touching a group at
zero is zero, so the cut-generating LP holds only the pairs among the groups
positive at x (at most 144 groups and 9,119 pairs at 120 markets), and the
multipliers of every other group follow in closed form
(`rlt_ipm/benders_pairs.py`, whose docstring has the derivation). No pair
variable and no pair row is in the LP solved for the bound, and no pair is
listed, so the loop runs where the relaxation cannot be built. The
normalisation bounds the multipliers' absolute sum by 1 (Fischetti, Salvagnin
and Zanette 2010, section 2, with every weight 1, since every row of the
subproblem moves with x).

At 20 markets the loop ends at the relaxation's value, 5.0738116454, after 270
cuts, every cut satisfied by the pair LP's own solution. At the larger arms it
tails off (share of the gap between the group LP bound and the optimum):

| cuts | 24 markets (relaxation: 86.8%) | 40 markets (relaxation: 63.3%) |
|---|---|---|
| 25 | 17.5% | 18.0% |
| 50 | 23.8% | 23.0% |
| 100 | 31.5% | 28.4% |
| 200 | 38.2% | 33.2% |
| 300 | 42.2% | |
| 500 | 47.9% | |
| 685 | 51.2% (836 s) | |

A box on each multiplier in place of the sum gives the same curve (39.2% at 200
cuts, 24 markets). Separating a point between the master's and the optimal
design (in-out, weight 0.5) saves 37 of 279 cuts at 20 markets and nothing at 40
(32.9% at 200 cuts). Solving the cut-generating LP by interior point without
crossover, with the pair inequality restored exactly afterwards, gives the same
curve in a fifth of the time (40 markets, 200 cuts: 55 s against 492 s), since
dual simplex spends up to 8 s a round on that LP. Each doubling of the cuts adds
6 to 7 points: about a third of the gap in a minute, and the relaxation's own
value out of reach.

#### What the bound does for the proof

The measurement the build was waiting on: does a higher root bound shorten the
proof? Four uses of the cuts, on the proofs from the optimum at 24 and 40
markets (`rlt_ipm/cut_tree.py`, `rlt_ipm/lp_tree.py`; every search also run from
just above the optimum, where it returns the optimum, so no cut or elimination
loses it).

1. Cuts as shifted costs. With multipliers lam >= 0 from the master, a design
   costs at least its cost under c + lam' alpha, so both searches can bound with
   the shifted costs and price leaves at the true ones, the multipliers fixed
   at the root's values.
2. Elimination alone. The groups whose reduced cost under the shifted costs
   passes the gap are dropped, and the searches run as shipped on the rest.
3. Elimination at the pair LP's own duals, the relaxation solved in full.
4. Cuts as rows of every node's LP, in a tree bounded by HiGHS, so the
   multipliers are re-optimised at each node and a node's bound is never below
   the plain LP's.

| 40 markets | root gap closed | groups kept | gated search, nodes | volume tree, nodes |
|---|---|---|---|---|
| as shipped | 0% | 1,403 | 2,721,209 | 5,126 |
| 25 cuts, shifted costs | 18.0% | 1,230 | 6,679,258 | 68,160 |
| 100 cuts, shifted costs | 28.4% | 1,157 | 12,394,619 | 321,775 |
| 125 cuts, shifted costs | 30.0% | 1,139 | 12,688,221 | 366,452 |
| 125 cuts, elimination alone | 30.0% | 1,139 | 2,081,534 | 5,198 |

| 24 markets | root gap closed | groups kept | gated search, nodes | volume tree, nodes |
|---|---|---|---|---|
| as shipped | 0% | 419 | 10,677 | 612 |
| 300 cuts, shifted costs | 42.2% | 358 | 36,345 | 12,934 |
| 300 cuts, elimination alone | 42.2% | 358 | 8,568 | 594 |
| pair LP's duals, elimination alone | 86.8% | 409 | 10,268 | 598 |

| LP-bounded tree, cuts as rows | 24 markets, nodes | 40 markets, nodes |
|---|---|---|
| no cut | 404 | 2,307 |
| 25 cuts | 332 | 2,307 |
| 100 cuts | 352 | 2,198 |
| 200 cuts | | 2,153 |
| 300 cuts | 367 | |

Shifted costs make both trees larger, by 4.7 times (gated) and 71 times (volume)
at 40 markets, as the root clique cuts did: a multiplier fixed at the root
charges every design for a cut that is slack below most nodes, and the slack is
not credited. Elimination alone removes a fifth of the groups and leaves the
volume tree where it was. The pair LP's own duals, an interior-point solution,
eliminate 10 of 419 groups: each group has its own block of rows, whose duals
absorb its reduced cost. With the cuts as rows of every node's LP the tree
loses 7% of its nodes at 40 markets for a third of the root gap closed.

The root gain does not reach the nodes at these sizes. Both proofs are decided
below the first levels, where the LP over the groups left is already near the
optimum and the root's cuts are slack. A relaxation shortens such a proof only
if it is solved again at the nodes, and the pair relaxation costs half a minute
at 24 markets and 11 minutes at 40, against 23 microseconds a node for the
volume bound at 40 markets (5,126 nodes in 0.12 s).

What is left is the root bound itself, which is the certified gap where no
proof finishes. The relaxation's value is at least the bound of one level of
branching on any unit i, each child's LP taken over the groups that pair with
the chosen one: c'x = sum_{H ni i} (c_H x_H + sum_G c_G w_GH), the vector
w_.H / x_H is feasible for H's child LP, and the x_H over H ni i sum to 1. At
120 markets, against the best design known (9.041550, entered as the bound
9.0415505; 107,747 groups kept, no pair listed), the loop gives:

| cuts | bound | share of the gap closed | seconds |
|---|---|---|---|
| 0 | 8.306326 | 0% | 2.5 |
| 25 | 8.339364 | 4.5% | 52 |
| 50 | 8.347894 | 5.7% | 200 |
| 75 | 8.355389 | 6.7% | 339 |
| 100 | 8.360251 | 7.3% | 584 |

The cut-generating LP holds 167 groups and 12,213 pairs at the hundredth cut.
The capped proof's dual bound on this arm, 8.643596 (phase 3b), closes 45.9% of
the same gap, six times the loop's hundred cuts, and the loop's curve is flatter
here than at 40 markets (23.0% at 50 cuts there).

Decision: the pair relaxation is not built into PANGEO. Where the proof
finishes, the bound costs more than the proof and does not shorten it; where it
does not finish, the tree's own certificate is far ahead of the cuts. The items
left open by the RCA (a homogeneous-model step, the entry threshold, the
starting point, scaling, a cheaper way to the face) are closed with it. Not
measured: the relaxation's exact value at 120 markets (the loop's 7.3% is a
lower bound on its share), and cut rows inside a tree at 120 markets, where the
node bound closes 0.7 points a level and root cuts may stay active deeper than
at 40. The hundred cuts raise the root bound by 0.60% of the design's cost
(8.306326 to 8.360251 against 9.041550), less than one level of branching
there, so the most they could save is under one level of a tree whose nodes
close near depth 11 to 12.

#### Prices on pairs of decisions, by blocks (added 2026-12-23; measured, not built)

Cifuentes, Dey and Xu (IPCO 2025, LNCS 15620, pp. 184-198) close the gap of a
Lagrangian dual by giving each block its own copy of the shared binaries and
pricing the agreement of products of copies as well as of single copies
(section 2.2, Theorem 1, p. 189). With prices on products of two, their gap
after 1,200 s fell from 6.0% to 4.4% on one set of coupled stable-set problems
and from 3.5% to 1.2% on another (Tables 1 and 2, p. 195). The question was
whether this gives the pair relaxation's bound (86.8% of the root gap at 24
markets, 63.3% at 40) at a lower cost. It does not.

Two ways to cut the cover into blocks apply here.

- One block a group: the block Lagrangian of `rlt_lag.py`, with a price on every
  pair's two copies. Its maximum is the pair relaxation, and the solvers tried
  on it above (subgradient, volume, monotone ascent, two bundles) did not move
  its bound off the column LP's.
- One block a pair of markets (i, j): the group covering i and the group
  covering j, one group or a compatible pair. With a pair's price shared by
  every block that holds it, agreement reads sum_{G ni j} w_GH = x_H for every
  market j outside H, which are the relaxation's own cover rows, so the bound is
  at most the relaxation's. With prices on single groups only, a block that
  cannot be satisfied gives a clique inequality (derivation in
  `rlt_ipm/market_pair_blocks.py`), so the bound is at most the clique bound.

Theorem 5 (p. 193) reaches a zero gap over several blocks through a tree
decomposition, and example (17) (p. 192) shows that the plain construction can
leave a gap when the blocks' links form a cycle, as they do between pairs of
markets.

Prices on single groups only, solved by separation (seasonal panel seed 0,
Q = 2, the four runs side by side, single-threaded; seconds include the solve
of the design):

| markets | root gap | gap closed | rows | seconds | pair relaxation |
|---|---|---|---|---|---|
| 24 | 46.47% | 12.06% | 66 | 1.4 | 86.8% |
| 40 | 17.37% | 13.49% | 50 | 3.8 | 63.3% |

Counting as conflicts the disjoint pairs that do not fit in the root gap
changes neither number. The root clique cuts closed 14%, and their rows did
not shorten the proof.

The time to beat for the relaxation is PDLP's 681 s at 40 markets, not HiGHS's
8,392 s, and at 120 markets it has of order 10^9 pairs, one price each. A root
bound at that value would not shorten the proofs measured either: at 24 markets
the relaxation's duals took the volume tree from 612 nodes to 598.

#### Around the certify rounds (added 2026-12-23, measured at 120 markets)

The arms are simulated seasonal sales panels of 120 markets at Q = 2 (42 design
periods), whose proofs stop at their limits. The certify rounds then search
below cutoffs that rise from the root bound L by factors of 1.01. One change
came out of this work, the closing search
(jgreathouse9/mlsynth#1400, `cover.CERTIFY_CLOSING`): a tenth of the limits is
kept for one search below the best design's own cost once the rounds end
unproved. Its first version ended the rounds of seed 1 before the round that
finds its best design, and took that arm from 0.29% to 3.45%;
jgreathouse9/mlsynth#1401 repairs it. The rest is recorded so that it is not
tried again without new evidence.

A stop that adapts to the arm. The idea was to end the rounds early on an arm
they cannot finish. The designs of seeds 1 and 2 enter the rounds 11.46 and
11.28 steps above L, and the limits afford 6 to 7. A rule of that kind stops
both arms, and on seed 1 the rounds it would skip took the gap from 6.91% to
0.29%. Not built.

A last round at full size. On seed 2 the last round is fitted to the work left,
at 6.152 steps, and proves 5.955422. Run at 7 steps with the same work left, it
stopped after 773 s with no design, and the bound stayed at 5.946393: a gap of
5.07% against 4.92%. The fitted round stays.

The visiting order. The one-thread round schedule was the lead for the stopping
regime in the search-budget measurements above. With both orders given the same
cutoff (the best design's cost) and 6e10 group visits, they ended with the same
designs:
4.702301 on seed 1, after about 250 s for the rounds and 135 s for the serial
tree; 6.197438 on seed 2, after about 90 s and 70 s; none on seed 3. The gain
once credited to the order came from the wider cutoff, and the closing search
takes that gain with the serial tree. The lead is closed.

Repeated restarts. After the full solve, one search of 2e10 visits below the
final design improved seeds 2, 4, 5 and 6 by 1.1% to 1.6% and seeds 1 and 3 by
nothing. A second search, from the improved design, found nothing on any arm
where it ran, so one is kept.

Cyclic exchange. The multi-exchange neighbourhood of Ahuja, Orlin and Sharma
(2000), after the cyclic transfers of Thompson and Psaraftis (1993), was
prototyped at Q = 2: every group's cost in a table, an improvement graph with a
dummy market for a free place, negative subset-disjoint cycles up to length 6 by
label correction, and random kicks at a local optimum. A brute-force check
found no improving cycle of two or three markets left at a local optimum. From
the polished designs of seeds 1 and 2 (5.003255 and 4.793544; 6.896216 and
6.263686) it found no improving cycle, and 30 s of kicks (1,250 to 1,480 an arm)
found nothing. From random designs it ended after 45 s at 9.60 and 15.37, where
the quick search reaches 5.27 and 6.92. At 24 and 40 markets it ended after 20 s
at 7.672 and 9.151, against optima of 5.548 and 5.324. Not built.

A dominating node bound. Boschetti, Mingozzi and Ricciardelli (2008) share each
group's reduced cost equally, or by weights, among its members and raise each
market's multiplier by the least share offered to it. Their Theorem 2 (p. 738)
puts that bound at or above the Lagrangian bound at the same multipliers, which
is the tree's node bound. Both have the same maximum (Corollary 2, p. 739), so
the root bound cannot rise, but a node takes few volume steps and stops short of
it. A prototype with equal weights was run on one saved arm (a random-walk panel
of 120 markets, Q = 2) at `vtree.ITERATIONS` = 50 volume steps a node, proving a
fixed cutoff, with the two passes' multipliers used for the bound and the fixing
and not handed to the children:

| cutoff above L | nodes, tree as it is | nodes, two passes | group visits, tree as it is | group visits, two passes |
|---|---|---|---|---|
| 1.5% | 3,131 | 2,601 | 2.17e7 | 2.09e7 |
| 2% | 10,589 | 9,263 | 8.43e7 | 8.47e7 |
| 3% | 110,831 | 94,906 | 1.025e9 | 1.012e9 |

At 3% that is 14% fewer nodes and 1% fewer visits, since the prototype reads
every open group three more times at each node it tries. Handing the raised
multipliers to the children made the tree larger (134,114 nodes at 3%). On four
panels of 30 to 60 markets the nodes fell by less than 3%. Not built: more
volume steps a node do more, as the next item measures.

Volume steps a node. On the same saved arm, with no passes, the three settings
side by side on one thread each:

| cutoff above L | visits, 50 steps (main) | 100 steps | 200 steps | seconds, 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| 2% | 8.43e7 | 3.85e7 | 2.77e7 | 0.9 | 0.5 | 0.6 |
| 3% | 1.025e9 | 4.48e8 | 3.53e8 | 8.5 | 3.2 | 2.8 |
| 4% | 1.175e10 | 5.33e9 | 4.68e9 | 101.7 | 49.1 | 43.1 |

`vtree.ITERATIONS` was set on proofs from the optimum at up to 60 markets, where
50 did the least work. In full solves under the shipped limits, 200 steps in
every certify search, the closing one included, against 50:

| seed | bound, 50 | bound, 200 | design, 50 | design, 200 | gap, 50 | gap, 200 |
|---|---|---|---|---|---|---|
| 2 | 5.9495 | 5.9771 | 6.1974 | 6.1974 | 4.00% | 3.56% |
| 4 | 6.2240 | 6.2620 | 6.6159 | 6.5965 | 5.92% | 5.07% |
| 5 | 8.0556 | 8.0808 | 8.3830 | 8.4216 | 3.91% | 4.05% |
| 6 | 5.8211 | 5.8211 | 5.8961 | 5.9080 | 1.27% | 1.47% |

The bound rises by 0.3% to 0.6% on three arms and stays on the fourth, whose
last round stopped unproved. The closing search finds a worse design on two arms:
at the same visits it reaches fewer nodes. The seconds of these solves are not
compared, since the two versions ran at different times on a machine whose speed
had changed.

With 200 steps in the rounds and 50 in the closing search, on the two seeds left:

| seed | bound, 50 | bound, 200 and 50 | design, 50 | design, 200 and 50 | gap, 50 | gap, 200 and 50 |
|---|---|---|---|---|---|---|
| 1 | 4.5400 | 4.5510 | 4.5533 | 4.7023 | 0.29% | 3.22% |
| 3 | 5.5213 | 5.5292 | 5.8400 | 5.8400 | 5.46% | 5.32% |

Seed 1 at 50 steps is the solve with the repair of the kept share's round
(jgreathouse9/mlsynth#1401). There the last round, stopped unproved, finds the
design at 4.5533; at 200 steps the rounds prove more, end before such a round,
and the closing search does not find it. In this form the bound is higher on five
of six arms and one arm loses its design, so it did not ship.

The form that shipped adds a capped search for that design. When the next whole
step of the cutoff is predicted not to finish within what is left, it is not run
as a round. A tree at 50 steps (the scout) searches below that step's cutoff in
its place, for at most the share kept for the closing search
(`cover.CERTIFY_CLOSING`), and the closing search follows from the better of the
two designs. The finished code under the default limits, against 50 steps with
the repair of jgreathouse9/mlsynth#1401:

| seed | bound, before | bound, after | design, before | design, after | gap, before | gap, after | certify visits, before | after |
|---|---|---|---|---|---|---|---|---|
| 1 | 4.5400 | 4.5510 | 4.5533 | 4.5619 | 0.29% | 0.24% | 2.00e11 | 1.95e11 |
| 2 | 5.9495 | 5.9771 | 6.1974 | 6.1974 | 4.00% | 3.56% | 1.81e11 | 1.91e11 |
| 3 | 5.5213 | 5.5292 | 5.8400 | 5.8400 | 5.46% | 5.32% | 1.76e11 | 1.57e11 |
| 4 | 6.2240 | 6.2620 | 6.6159 | 6.6159 | 5.92% | 5.35% | 1.81e11 | 1.92e11 |
| 5 | 8.0556 | 8.0808 | 8.3830 | 8.3830 | 3.91% | 3.61% | 1.79e11 | 1.91e11 |
| 6 | 5.8211 | 5.8211 | 5.8961 | 5.8961 | 1.27% | 1.27% | 1.63e11 | 1.32e11 |

Seeds 3 and 6 were timed beside the version before, one core each: 1,490 s
against 1,532 s, and 1,310 s against 1,396 s. On seed 1 the design costs 0.19%
more than before and the bound is 0.24% higher; the round that found the cheaper
design no longer runs. A prototype of the same rule on two arms outside the six
took the gap from 3.87% to 3.52% (seed 7) and from 2.80% to 2.48% (seed 8), with
the same designs, at 1.93e11 visits against 2.00e11 and 1.85e11 against 1.72e11.

#### Two bounds that use the cost (added 2026-12-24; measured, not built)

The column LP is the Dantzig-Wolfe relaxation over exact group costs, so no
lower bound on single groups can raise it. A bound that looks at the costs of
two groups together can. Two such bounds were derived and measured on one
panel: the simulated seasonal sales panel with a random-walk factor, seed 0,
24 markets, 42 design periods, single-threaded, on main at 1cdd5566f with the
dual-sign repair of jgreathouse9/mlsynth#1407. Neither raises the bound.

Regrouping conflicts. Two disjoint groups g and h cannot both be in an optimal
design when their markets admit another split into two groups of lower total
cost: replacing g and h by those two keeps every other group, the group count
and the size limits, and lowers the cost. Every optimal design therefore
satisfies x_g + x_h <= 1 for such a pair. With the pairs that overlap, these
form a conflict graph on the LP's support, and each of its cliques C gives
sum_{g in C} x_g <= 1. The loop solved the LP over the groups inside the gap,
tested the disjoint pairs of its support, added the violated cliques and
repeated. A regrouping counted when it was cheaper by more than 1e-9 of the
largest group cost.

| Q | disjoint pairs tested | regrouping conflicts | gap closed with them | without them |
|---|---|---|---|---|
| 2 | 1,064 | 12 | 12.1% | 12.1% |
| 3 | 955 | 9 | 27.0% (round 8) | 27.2% |

The regrouping test adds nothing to the cliques of overlapping groups.

Prices on separated pairs of markets. Give every pair of markets {i, j} a price
s_ij of either sign and every group H the surrogate cost
c'_H = c_H + (1/2) sum_{i in H, j not in H} s_ij. If
s(G : H) = sum_{i in G, j in H} s_ij <= 0 for every two disjoint groups whose
reduced costs fit in the gap together, then every design D cheaper than z has
sum_{H in D} c'_H <= cost(D), and the column LP under c' is a lower bound on
every such design. The best prices solve one LP. It is the dual of the pair
relaxation with its multipliers mu_{jH} restricted to
(1/2) sum_{i in H} s_ij, so it has n(n-1)/2 prices where the relaxation has one
for every market and group. At Q = 2 it closes 0.0% of the gap: all 276 prices
are zero at the LP's optimum, where the pair relaxation closes 86.8%. The
restriction makes a group's multipliers additive over its markets, and with
that the relaxation's gain is gone.

#### Proofs past the storage cap (added 2026-12-24; measured, jgreathouse9/mlsynth#1393)

The exact proof holds every group that a design cheaper than z could use, the
groups with reduced cost at most T = z - L. Where more than `MAX_COLUMNS` of
them exist, the fit keeps the cheapest that fit and reports the gap to that
cutoff. Two simulated arms stop there: 89-market random walk panels, the one
the cutoff stage's single join was measured on (jgreathouse9/mlsynth#1392) and
its seed 1 (each market scaled by exp(1.25 z) over the median, T = 60 periods,
Q = 3, k = 15, 625,173,736 groups), each run single-threaded on main's code at
d2a38d5a8.

| seed | L | z | storage cutoff | groups with rc <= z - L | gap reported |
|---|---|---|---|---|---|
| 0 | 35.728682 | 39.175482 | 37.762 | 34,408,937 | 3.6% |
| 1 | 20.055486 | 21.098754 | 20.953 | 24,767,818 | 0.69% |

A quick discard test. Issue 1393's third step proposed discarding a left-out
group H without storing it when some market outside H has no group that misses
H within the allowance (test T1), or when the sum over blocks of those minima
exceeds it (test T2). The test made no wrong discard on 15 configurations of
small arms checked against brute force. At 89 markets it discards too little.

| seed | groups left out | T1 discards | T2 discards | survive |
|---|---|---|---|---|
| 0 | 14,456,100 | 122,237 | 0 | 14,333,863 (99.15%) |
| 1 | 4,780,026 | 50,053 | 0 | 4,729,973 (98.95%) |

Nearly every market keeps a group of near-zero reduced cost that misses H.

A banded proof. Every design cheaper than z has a largest reduced cost r_1
among its groups, and r_1 lies in exactly one of a set of ranges that cover
[0, T]. Case 0 holds the designs with r_1 <= w_0: its pool is the groups with
reduced cost at most w_0, the proof the fit already makes over its kept
groups. A case (a, b] with a >= T/2 holds the designs with a < r_1 <= b. Such
a design has exactly one group in the band, since two would cost more than T,
and its other groups have reduced cost at most T - a. Its pool is those two
sets, and one more unit that only the band's groups hold, with multiplier a on
it, makes every design of the case hold one band group and gives the case a
root gap of T - a in place of T. The volume tree searches each case
unchanged. The cases' pools are smaller than the single pool and their union
covers every design cheaper than z.

On five small arms, 60 configurations of band edges gave the same answer as
the single proof, at 0.6 to 1.3 times its work; with seven bands the largest
pool was about 26% of the single pool. On the two 89-market arms, with edges
chosen so that each pool holds at most 20,000,000 groups:

| seed | case | pool | root gap | nodes | tree seconds | result |
|---|---|---|---|---|---|---|
| 1 | (0.8975, 1.0433] | 5,418,323 | 0.1458 of 1.0433 | 10 | 4 | no design below z |
| 0 | (2.0333, 2.6681] | 20,000,000 | 1.4135 of 3.4468 | 243 | 227 | no design below z |
| 0 | (2.6681, 3.4468] | 14,360,594 | 0.7787 of 3.4468 | 288 | 113 | no design below z |

With the fit's own proof below its cutoff as case 0, both arms are proved
optimal at the 20 million setting. Peak memory was 7.25 GB on seed 0, of which
the prototype's copy of all 34.4 million groups is about 1 GB, and 2.72 GB on
seed 1.

Collecting the groups. At z - L on seed 1 the set join gives up past its limit
of 2^24 after 10.8 s, and the two passes that replace it take 276.6 s (count)
and 251.4 s (collect) over all 625 million groups. With the join's limit raised
to 40 million the same groups come back in 46.2 s (seed 1, peak 4.51 GB) and
72.1 s (seed 0, 6.08 GB). A build collects one band at a time with a lower edge
on the join, since the low part of every case is already held.

Built (2026-12-24, `pangeo_helpers/bands.py`, branch
`claude/pangeo-banded-proof`). The streamed solve runs the cases after its own
stages when the cap lowered the cutoff and the search of the surviving groups
ended (`solve_streamed(band_proof=True)`, the default; the solve report's
`band_proof`, `band_cases` and `band_groups` carry the outcome). Four points
differ from the prototype.

- One walk, seeded. The set join collects the groups with reduced cost in
  (w_0, T] once, given the places of the groups already held
  (`set_join.collect(seen=...)`): with one bit a place those bits are set
  before the walk, so a held group is met as a repeat and is neither stored
  nor scored again. The walk is capped at the column cap.
- Edges from the data. Each case's upper edge is the largest stored reduced
  cost for which the case fits the cap (`bands.next_edge`), so the number of
  cases is the least the cap allows and no edge is a tuning constant.
- The target when T > 2 w_0. A band (a, b] needs 2a >= T for a design to hold
  one band group only. When the design in hand costs more than L + 2 w_0 the
  cases prove the bound L + 2 w_0 instead, and a design a case finds below
  that value becomes the target (`bands.first_target`).
- Limits. The stage is the certificate past the cap and spends what the
  certify rounds left of `certify_node_limit` and `certify_work_limit`, so the
  solve's total stays inside limits it already had. The proof search's work
  limit (20e9 group visits by default) would have ended seed 0's first case,
  which needs 21.5e9; the certificate's is 200e9.

The library's stage on the two arms, from the saved root and the fit's
incumbent, single-threaded:

| seed | groups collected | walk | case | pool | nodes | tree seconds | stage | peak |
|---|---|---|---|---|---|---|---|---|
| 1 | 4,780,026 | 21 s | (0.8975, 1.0433] | 5,418,323 | 10 | 3 | 24 s | 3.91 GB |
| 0 | 14,456,100 | 45 s | (2.0333, 2.6681] | 20,000,000 | 243 | 243 | | |
| 0 | | | (2.6681, 3.4468] | 14,360,594 | 288 | 103 | 391 s | 8.79 GB |

No design below z in any case: both arms are proved optimal, with the same
pools and node counts as the prototype. The peak on seed 0 is 1.5 GB above the
prototype's, since the stage holds the survivors, the collected groups and one
case's pool together.

The whole fit on seed 1 (`PANGEO(...).fit()` at the defaults, one thread,
commit 009b77722, whose stage this arm takes through the same cases under
either choice of limits): status `optimal`, gap 1.9e-13, 746 s, peak 6.45 GB.
The certify rounds proved the survivors (19,990,070 groups) in 4 rounds and
312,196 nodes; the stage then took 26 s: the walk 23 s for 4,777,748 groups,
one case of 5,415,382 groups, 10 nodes, 2.7 s. The fit on main at d2a38d5a8
(the first table of this section) ended at `certified_gap`, 0.69%, in 853 s;
that run was on another day and an earlier main, so the two times are not a
paired comparison.

The whole fit on seed 0 at the same settings: status `optimal`, gap 2.6e-13,
3253 s, peak 8.92 GB. The stage took 391 s of it: one walk of 43 s for
14,452,647 groups, then cases of 20,000,000 and 14,346,150 groups, 242 and
284 nodes, 222 s and 119 s. The fit on main at d2a38d5a8 ended at
`certified_gap`, 3.6%, in 2397 s, on another day as well.

Walks past what one join holds (added 2026-12-24). The first version collected
every group between the cutoff's threshold and the target's in one walk held
to the cap, and reported `not_collected` when more groups lay there. The stage
now walks as far as the join's limit allows, searches the cases of that walk's
groups, and starts the next walk from its threshold, seeded with the places of
every group at or below the reach (`bands.prove`, `bands.thresholds`).

- One limit. `streamed.join_limit(cap)` is the cutoff's own room rule (5% more
  than the cap, at least 2^17 more) and bounds every walk. Only a case's pool
  is bounded by the cap.
- One sample. The cutoff's draws (`streamed.Draws`, kept on the scorer by
  `streamed.draws_for`) aim the walks: the target's threshold when the groups
  not held fit the limit (nothing drawn) or the first share puts their count
  within the limit at four deviations; else the sampled reduced cost at the
  middle of the room; then half the draws above the reach each time the join
  stops a walk. A first version drew the same sample again for the stage, 5.3 s
  at a cap of 5 million; the stage now reads the cutoff's (invariant 12).
- Exact whatever the sample says. A walk returns every group at or below its
  threshold or nothing, so the draws decide only how far a walk goes.

The stage alone on the two saved arms, from the cutoff each cap gives
(`streamed.cutoff_for`) and the fit's incumbent, one thread. "Gap" is the
bound's distance below the incumbent, before the stage (the cutoff's) and
after it.

| seed | cap | gap before | main (f99a6d8e3) | walks | groups collected | cases | nodes | stage | gap after | peak |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 20,000,000 | 0.69% | proved, 18.5 and 24.7 s | 1 (15.8 and 23.2 s) | 4,777,911 | 1 | 10 | 18.4 and 26.8 s | 0, optimal | 3.85 GB |
| 1 | 5,000,000 | 3.09% | `not_collected` | 3 (15.2, 13.7, 7.8 s) | 11,287,952 | 13 | 65 | 67 s | 1.24% | 2.78 GB |
| 0 | 10,000,000 | 6.00% | `not_collected` | 2 (24.4, 13.9 s) | 11,686,800 | 10 | 569 | 369 s | 3.20% | 4.91 GB |

The first row is the path one walk covers: the same walk, case, nodes and
group visits as main, run in turn with it twice, each pair in the order run.
The machine's speed moved between the pairs by more than the two differ within
one. Main's peak there is 3.83 GB; the 0.02 GB more is the cutoff's draws
(13.9 MB), kept for the stage.

Memory. Timing that row against main found two costs, both removed. The stage
held the join's bit array (78 MB at 89 markets) to its end, through every
case's tree, where main gave it back before its case: it now goes back after
each walk, and a later walk is lent a new one. And the draws the scorer kept
were the arrays the sampler sorted into, allocated while its scratch (the
drawn rows and their scores) was live, so the freed scratch stayed resident
beneath them: 46.6 MB for 13.9 MB of draws at a cap of 20 million, 186.6 MB
for 55.8 MB at 5 million, and nothing on main, which frees the sample. The
scorer now keeps copies made after the sampler returns, and the resident
growth is the draws' size (13.9 MB and 54.7 MB). Before the two the row's peak
was 3.92 GB.

At both lower caps 2 w_0 < T, so the target is L + 2 w_0 (`bands.first_target`)
and the proof ends there: the bound's distance from L doubles and the design is
not proved optimal. With T = 2 w_0 the first case's base is the whole pool, so
its band has room for the cap less the pool only (11,268 groups of 5,000,000 on
seed 1), and the bands widen by about a factor of two a case: 10 of seed 1's 13
cases are in its first walk.

Walking in pieces has a cost. A walk at a threshold compares every set pair
within it, those of the groups held included (they are met as held and not
scored), so seed 1's third walk takes 7.8 s for 969,196 groups where its first
takes 15.2 s for 5,155,659. A join that delivers groups in ascending reduced
cost would not repeat those comparisons. Not built.

Remainders. (1) Where the design's allowance is more than twice the cutoff's
threshold the stage proves L + 2 w_0 and no more: a band below half the
allowance can hold two groups of one design, and the cases as built take one.
At caps well under the groups below the incumbent this is what binds (the two
lower rows above). (2) An arm whose lowest admissible case, the groups with
reduced cost at most T - a for the first band, exceeds the cap by itself
reports `no_room`. (3) The stage is a keyword of `solve_streamed` and has no
`PANGEOConfig` field. (4) Every draw is kept. The stage's walks stop at the
target's threshold, so a draw above the threshold of the design the cutoff was
made for is not read again; those at or below it are about 4% of the draws on
these arms.

#### The last certify round, sized to the budgets (added 2026-12-25; built, jgreathouse9/mlsynth#1419)

Where the gap sits at 120 markets. Four simulated seasonal sales panels of 120
markets at Q = 2 (42 design periods; random-walk and AR(1) factors, seeds 0 and
1), on main at 686ebb52b with the default limits, one thread:

| panel | bound | design | gap | certify visits |
|---|---|---|---|---|
| random walk, seed 0 | 8.730032 | 8.935767 | 2.30% | 1.298e11 |
| random walk, seed 1 | 4.475341 | 4.739515 | 5.57% | 1.455e11 |
| AR(1), seed 0 | 7.213941 | 7.572776 | 4.74% | 1.929e11 |
| AR(1), seed 1 | 5.530414 | 5.827584 | 5.10% | 2.000e11 |

The first panel's optimum is known: 8.734493, proved by the prototype of
jgreathouse9/mlsynth#1360 and again below. Its bound is 0.05% under the optimum
and its design 2.30% above it: the gap that arm reports is the design's. Phase
3b's sentences on this arm (the proof "does not finish", a 1% certificate at
8.952 "is out of reach") describe the state before the optimum was known; 8.952
is above it.

Three times the budget. The same four solves with the certify rounds' work limit
at 6e11 group visits and every other limit at its default:

| panel | bound | design | gap | certify visits | seconds |
|---|---|---|---|---|---|
| random walk, seed 0 | 8.734493 | 8.734493 | proved | 2.489e11 | 2,398 |
| random walk, seed 1 | 4.501713 | 4.739515 | 5.02% | 5.78e11 | 5,741 |
| AR(1), seed 0 | 7.244211 | 7.572776 | 4.34% | 4.0e11 | 4,005 |
| AR(1), seed 1 | 5.583180 | 5.721556 | 2.42% | 6.0e11 | 5,988 |

Three times the visits raise the bound by 0.59%, 0.42% and 0.95% on the three
arms left unproved. A tree that grows 9 to 15 times a step turns three times
the work into 0.4 to 0.5 of a step (ln 3 / ln 15 and ln 3 / ln 9); the last arm
gains more because its eighth step, 4.5e11 visits, was out of the default
limits' reach by itself. Two arms gain on the design side: the first is proved
in a round that finds its optimum, and the last gets a better design from the
closing search.

The step that ends the rounds. On the first panel at the default limits, four
whole steps use 5.9e9 of the rounds' 1.8e11 visits. The fifth is predicted at
8.3e10 and fits. It proves 8.730032 with 8.38e10 visits, the optimum lies 0.05
of a step above its cutoff, and what is left (9.0e10) holds neither the sixth
step, predicted at 1.3e12, nor any cutoff fitted above the fifth, since 0.8 of
what is left is under the fifth's own use. The rounds end there. The scout and
the closing search then stop at their limits (2e10 each), and the solve returns
2.30% from its bound with 7e10 of its 2e11 visits unspent. All of this is in
the prediction before the fifth step runs: the two rounds before it give its
use, and the use of any round above it.

The rule. Before a whole step that is predicted to fit, the rounds ask whether
it would be the last round the budgets hold. With N the step's predicted use
of a budget, g the growth of that use over one step, R what is left of the
budget and phi the share a fitted round aims at (`cover.CERTIFY_FIT`, 0.8), the
step is replaced when N < phi R for every budget (the step is within the share)
and, for one budget, both N (1 + g^d) > R' (the step and the round after it are
together past what the two may use, where d is one step, or the distance to
the best design's cost when that is nearer, and R' counts the share kept for
the closing search when the round after is the one at the best design's cost)
and phi (R - N) <= N (no cutoff fitted to the share after the step lies above
it). The round that replaces it searches below the cutoff predicted to use
phi R, the same cutoff a fitted round would take. It lies above the step by at
most ln(1 + phi) / ln g of a step (0.22 at g = 15, 0.85 at g = 2), and when it
reaches the best design's cost the round is the one at that cost, with the kept
share and the caller's gap. `columns._last_exponent` is the function; a sized
round is counted in `certify_fitted`. The second condition keeps main's order
wherever main's order is predicted to complete, so the rule acts only where the
rounds were predicted to end.

At 120 markets, default limits, the built code:

| panel | bound, main | bound, sized | design, main | design, sized | gap, main | gap, sized | certify visits, main | sized |
|---|---|---|---|---|---|---|---|---|
| random walk, seed 0 | 8.730032 | 8.734493 | 8.935767 | 8.734493 | 2.30% | proved | 1.298e11 | 1.146e11 |
| random walk, seed 1 | 4.475341 | 4.483938 | 4.739515 | 4.739515 | 5.57% | 5.39% | 1.455e11 | 1.958e11 |

On the first panel the fifth round is sized to 5.192 steps (cutoff 8.746684,
predicted at 1.39e11 visits). It meets the optimum at node 2,386,944 of
6,567,474 and proves it with 1.086e11 visits; the solve ends optimal, with no
scout and no closing search. On the second the sixth round is sized to 6.193
steps (predicted at 1.35e11 visits, used 1.44e11) and proves 4.483938 where the
whole sixth step proved 4.475341. The scout and the closing search then run as
on main and end with main's design, so the gap falls by 0.18 points and the
certify visits rise to 1.958e11 of the 2e11 allowed. On the two AR(1) panels
the rule does not act: after the seventh step the eighth does not fit, which is
the case main's fitted round already covers (checked by running the function
on the rounds logged for those two panels: it returns no cutoff before any
whole step).

On 60- to 80-market panels. For each panel a reference run gives the rounds'
visits W to a proof from the root bound alone (the proof stage and POPMUSIC cut
to nothing), and both versions are then run at eleven work limits from 0.25 W
to 3 W. Over 187 cells (17 panels: six of 60 markets, six of 70, five of 80)
the two schedules are the same in 152.
In the other 35 the rule sized one round each, and every one finished within
its limits, using 0.38 to 1.10 of the predicted visits (median 0.79; a round is
stopped past 1.25). Proofs: 93 on main and 98 with the rule, none lost. In the
16 cells unproved under both, the bound is higher in 15, by 0.10 to 0.70 of a
step, and lower in one, by 0.008 of a step, where main's step used less than
predicted and left room for a fitted round above it. The mean gap over all
cells is 5.41% on main and 5.32% with the rule, and the visits summed over all
cells differ by 0.1%.

What the rule costs.

1. An arm that proves in its last whole step. When the optimum lies under the
   step the rule replaces, either round proves the arm, and the sized one
   searches under a looser cutoff until it meets the optimum. In the 14 cells
   of the grid where both versions prove with different rounds, the rule used
   0.0% to 30.3% more visits in 13 and 44.9% fewer in one, where the optimum
   lay above the step and the sized round reached it; the mean is +7.7%. At the
   default limits this needs a proving step predicted at 0.44 or more of what
   the rounds have left (8e10 visits), and no arm on record has one: the twelve
   benchmark arms prove in the proof stage, before the rounds.
2. The bound against the budget. On a tree of constant growth a larger budget
   could not lower the bound under main's rule. Now a budget that holds a round
   after the step runs the step, and a smaller budget whose round was sized can
   end higher. On trees of constant growth 2, 3, 6 and 15 the largest drops
   found were 0.8475, 0.5344, 0.3275 and 0.2169 of a step, against the bound
   ln 1.8 / ln g = 0.848, 0.535, 0.328 and 0.217; the bound never fell under
   that of the fixed schedule of whole steps the same budget affords.
3. A stopped step's design. No share is kept back when the stopped proof
   already searched below the best design's cost (POPMUSIC found nothing
   under it). Main then follows its last finished step with the next whole
   step, tried with all that is left, and a stopped step can hand back a
   design. The sized round finishes in that step's place, the rounds end, and
   about 0.2 of what was left goes unspent. The grid runs are of this kind,
   and one of its cells lost a design this way (70 markets, random walk,
   seed 1, at 0.7 W: a gap of 16.27% against 0.71%). With a share kept back,
   the scout and the closing search follow the sized round as they follow any
   other.
4. Visits main left unspent. Where the sized round does not prove the arm it
   uses visits the whole step would have left: 5.0e10 more on the second
   120-market panel, for a bound 0.19% higher. Over the grid the two versions'
   visits differ by 0.1% in sum.

The find side. A round that holds the optimum pays for the distance between
its cutoff and the optimum. On the 60-market panels, a cutoff one step above the
optimum cost 1.16 to 1.72 times the proof with the cutoff at the optimum (mean
1.36), a quarter of a step 1.03 to 1.15 times, and two steps 1.45 to 2.40 times;
the optimum was met between 16% and 86% of the way through the round. On the
first 120-market panel the sized round's cutoff is 0.14 of a step above the
optimum and it used 1.086e11 visits, meeting the optimum at node 2,386,944 of
6,567,474; the round of the 6e11 run, 0.49 of a step above, used 1.591e11. So
a cutoff above the optimum by less than a step costs a small multiple, where a
cutoff under it by any margin costs the proof.

Measured, not built: a round with all that is left. Where no round is predicted
to finish (the whole step does not fit and no cutoff fits the share), a
prototype ran one more round in place of the scout, at the rounds' step count,
with all that is left of the rounds' limits, below the cutoff whose predicted
use is e times the last round's. A stopped round keeps its design. Over 187
cells of the grid the mean gap was 5.41% under main's rule, 5.32% with the
sized round and 3.79% with this round added, with the same proofs as the sized
round alone. It changes what the scout does, and the scout was set on the
120-market panels, so it waits for the find-side measurement there. The entry
after this one builds it for the runs with nothing kept back, which have no
scout.

The inventory behind this entry. Every bound and proof idea in the pull
requests and issues of this repository was listed with its measurement: 16
built and on main, 54 measured and closed, 9 prototyped or measured and open,
8 proposed and never run (the open ones are on jgreathouse9/mlsynth#1294 and
jgreathouse9/mlsynth#1322). Two readings from it bear on what to try next. The
tree at 120 markets grows g = 9 to 15 times for each percent of cutoff, so a
node bound stronger by x percent of L shrinks the tree by g^x and pays only
when a node under it costs less than g^x nodes under the volume bound; the
pair relaxation, the one relaxation that closes most of the root gap, is past
that price at this size. And on the one 120-market arm whose optimum is known
the bound is 0.05% under it at the default limits, so the work with a return
there is on meeting the optimum sooner: the cutoff a round searches under, and
the design the rounds start from.

#### A round with all that is left (added 2026-12-25; built, jgreathouse9/mlsynth#1420)

The case. The certify rounds restart the tree, so a round costs at least the
round below it. Once less is left of a budget than the last round used, no
round can finish, and the rounds ended there. With a share kept back, the scout
and the closing search then look for a design with that share. With nothing
kept back (the stopped proof had already searched below the best design's
cost, so no closing search is owed) the rounds ended with the rest of both
limits unspent: 20% of the work limit on average in the grid cells below, and
up to 46%.

The round. In that second case one more round, the tail, now runs with all that
is left, at the rounds' step count. It cannot be expected to finish, so its
cutoff is chosen for the design it may meet. Write b for the last round's use
of the short budget, R < b for what is left, g for the growth of a step, and x
for the cutoff's distance above the last one, in steps. A round at x is
predicted to use b g^x when it finds no design, so the tail is stopped after
the share R / (b g^x) of that, which depends on x through x ln g alone: the
distance is counted in units of 1 / ln g of a step. The tail's is 2 of them
(`cover.CERTIFY_TAIL`, the reach): the exponent e_1 + 2 (e_1 - e_0) / ln(b / a)
for rounds at e_0 and e_1 that used a and b, the cutoff at which the fitted
exponential predicts e^2 times the last round's use
(`columns._tail_exponent`). That is 0.91 of a step at g = 9, 0.80 at g = 12
and 0.74 at g = 15. The round counts in `certify_rounds` and not in
`certify_fitted`; stopped, it keeps a design it found, leaves the bound, and
the result names the short budget. It does not run when its cutoff reaches the
best design's gap target. A tail that finishes is handled as any round, though
a tree that holds the optimum places at least the nodes of the round under it,
more than is left: none of the tails below finished, at any reach.

The reach. It is measured, and the first build had it at 1, from a model.
Suppose (i) the optimum is equally likely at every distance above the last
cutoff and (ii) a round that holds the optimum returns a design only by meeting
the optimum, at a uniformly drawn share of its predicted use. The round then
holds the optimum with chance proportional to x and meets it within R with
chance R / (b g^x); the product is proportional to x g^(-x), largest at
x = 1 / ln g. No source is cited for this: it is the construction above. The
grid of the entry above with an eighteenth panel (six panels each of 60, 70
and 80 markets, eleven work limits each, the proof stage and POPMUSIC cut to
nothing, 198 cells) has 59 cells where the tail runs, and each was run at five
reaches:

| reach | 1 | 1.5 | 2 | 2.5 | 3 |
|---|---|---|---|---|---|
| cutoff in steps above the last (median) | 0.73 to 1.66 (1.12) | 1.10 to 2.50 (1.68) | 1.46 to 3.33 (2.25) | 1.83 to 4.16 (2.81) | 2.20 to 4.99 (3.37) |
| cutoff above the optimum, of 59 | 42 | 53 | 59 | 59 | 59 |
| design returned | 22 | 28 | 35 | 30 | 19 |
| of those, the optimum | 18 | 21 | 22 | 12 | 5 |
| panels with a design, of 12 | 6 | 7 | 9 | 8 | 6 |
| mean gap over the 59 | 8.54% | 7.13% | 6.00% | 7.85% | 10.59% |

Main's mean gap over the 59 is 14.14%. Every tail at every reach was stopped.
Up to a reach of 2 the design returned was the same in each of the 26 cells
where two reaches returned one; reaches of 2.5 and 3 returned a dearer design
than the reach of 2 in 2 of 25 and 3 of 14 cells where both returned one.
Against the reach of 1, the reach of 2 returned a design in 16 cells where 1
did not and missed one in 3 where 1 did (on 9 panels and 2).

Supposition (ii) is what fails. By the optimum's distance above the last
cutoff, in units of 1 / ln g:

| optimum above the last cutoff | cells | reach 1 | 1.5 | 2 | 2.5 | 3 |
|---|---|---|---|---|---|---|
| 0.00 to 0.34 | 19 | 11 | 11 | 12 | 11 | 9 |
| 0.35 to 0.79 | 19 | 10 | 10 | 12 | 11 | 6 |
| 0.80 to 1.86 | 21 | 1 | 7 | 11 | 8 | 4 |

Where the optimum is near, the count does not fall as the cutoff rises to 2.5
units, where the model has it falling by e for each unit; where it is far, the
cutoff at a reach of 1 is below the optimum in 17 of the 21 cells. The reach
of 2 loses nothing in the first two rows and returns the most in the third.
Past 2.5 the count falls in every row. By the growth the tail read (1.8 to 3.9
a step on these cells), the thirds of the cells returned 2, 2, 4, 6, 5 designs
at the five reaches (growth 1.82 to 2.33), 12, 14, 14, 13, 9 (2.34 to 2.54)
and 8, 12, 17, 11, 5 (2.55 to 3.92): the reach that returns the most is 2.5 in
the lowest third and 2 in the highest, and 2 is within two designs of the most
in each. A whole step above the last cutoff, at any growth, returned a design
in 22 cells, the count of the reach of 1.

The find side (the fourth item of the plan this entry closes): when, inside a
round whose cutoff is above the optimum, a design appears. A round was run
from the solve's own state below a cutoff set 0.1% to 2% above a proved
optimum (a step is 1%), and the node at which each design was met recorded,
to the batch of 1,024 nodes. On five 60-market panels (a sixth gave too few
finished rounds), as multiples of the nodes of the round at the optimum's own
cutoff, which finds nothing:

| panel | growth a step below the optimum | round at +1 step | at +2 steps | first design at +0.1 step | at +1 step | at +2 steps | optimum at +2 steps |
|---|---|---|---|---|---|---|---|
| AR(1), seed 0 | 1.84 | 1.41 | 1.76 | 0.69 | 0.54 | 0.46 | 1.46 |
| AR(1), seed 1 | 1.70 | 1.49 | 2.03 | 0.89 | 0.89 | 1.33 | 1.78 to 2.03 |
| AR(1), seed 2 | 1.90 | 1.27 | 1.82 | 0.40 | 0.62 | 1.19 | 1.23 |
| random walk, seed 0 | 2.50 | 1.19 | 1.51 | 0.16 | 0.36 | 0.55 | 0.65 |
| random walk, seed 1 | 2.23 | 1.18 | 1.54 | 0.32 | 0.48 | 0.64 | 0.80 |

The round at the optimum's cutoff has 13,307, 2,304, 23,292, 31,403 and 6,385
nodes on the five, so the batch is coarse on the second (0.44 of that round)
and the fifth (0.16). At 0.1 of a step the first design is the optimum on all
five; at one step it is a dearer design on two (AR(1), seeds 0 and 1), and
at two steps on all five. A round one step above the optimum cost
1.18 to 1.49 times the round at the optimum and two steps above 1.51 to 2.03
times, where a step below the optimum multiplied the cost by 1.7 to 2.5: once
a round holds the optimum, its cost rises slowly with its cutoff. From 0.1 of
a step to two steps above, the node of the first design changed by 0.81, 1.24,
1.78, 1.90 and 1.44 times a step, less than the tree's growth on every panel.
As a share of the tree predicted at the cutoff with no design, the first
design therefore came sooner at two steps than at 0.1 of a step on each: 65%
to 14% at the most (AR(1), seed 0), 37% to 33% at the least (AR(1), seed 2).
That is the mechanism of the tables above: a higher cutoff admits more
designs, and the first is met after a smaller share of the tree.

At 120 markets (random walk, seed 0, optimum 8.734493; a step multiplies the
cost by 9 to 15 at this size) the same measurement reads differently. The round at the optimum's
cutoff took 5,829,490 nodes and 9.68e10 visits. A quarter of a step above, the
round took 1.28 times the visits and met the optimum, its first design, at
node 3,298,304, 0.57 of that count. One step above, the round was stopped at
its cap of 4e11 visits (4.1 times) after 24,875,811 nodes; it met its first
design, 0.88% above the optimum, at node 22,329,344 (3.83 of that count) and
the optimum at node 23,931,904 (4.11). From a quarter of a step to a whole
step the first design moved back by 6.8, what a growth of 13 gives over three
quarters of a step: on this panel the first design is met in proportion to the
tree, which is supposition (ii). The reach of 2 is therefore measured at
growths of 1.8 to 3.9 a step and carried over to 120 markets, where one panel
does not show the mechanism that favours it and no tail was run. At the default limits the tail does not run on the 120-market
panels (below).

Why only with nothing kept back. The prototype of the entry above also ran the
round in the scout's place, at a reach of 1. In the 31 grid cells with a kept
share it replaced the scout in 28, bettered the gap in 2 and worsened it in 1
(60 markets, random walk, seed 1, at a work limit of 66,410,218: 0.25% under
the scout and closing search, 4.4% with the round). The scout stays. The
comparison was not repeated at a reach of 2.

Measured, built code at a reach of 2, on the 198 cells, against main at
3de5bdfa6:

| | cells | tail ran | design returned | gap better | gap worse | bound changed |
|---|---|---|---|---|---|---|
| nothing kept back | 167 | 59 | 35 | 35 | 0 | 0 |
| share kept back | 31 | 0 | 0 | 0 | 0 | 0 |

The 59 runs of the built code match the records of the reach of 2 above in
status, design, bound, rounds and nodes; in 4 of them the tail's cutoff
differs in the last place (the measurement doubled the first build's distance,
the built code multiplies before it divides), and in one of the 4 the visits
differ by 88 in 57 million. Main proves 102 of the 198 cells and leaves 65 of
the 167 unproved; the tail runs in 59 of those. All 59 tails were stopped. In the 35 cells where one
returned a design, on 9 of the 18 panels, the gap went from 14.7% on average
(6.4% to 20.1%) to 0.96% (0.01% to 2.70%); in the other 24 it returned none
and the gap stood. Over the 59 the mean gap is 14.14% on main and 6.00% with
the tail; over all 198 cells, 5.51% and 3.08%. By size the tail ran in 8, 20
and 31 cells at 60, 70 and 80 markets and returned a design in 1, 12 and 22.

What it costs. The tail spends what the rounds left: where it ran, the certify
stage used 1.27 times main's visits on average (1.11 to 1.86 times), and in 24
of the 59 cells that work bought nothing. It never lowers a bound and never
loses a design, since a stopped round changes neither.

Where it does not run. At the default limits the four 120-market panels of the
entry above keep a share back (the stopped proof or POPMUSIC had improved the
start design on each), so the scout and the closing search run there and the
tail does not; the AR(1) panels, rerun on the merged code, end at main's
figures (7.213941 under 7.572776 and 5.530414 under 5.827584), and the second
random-walk panel, rerun on this branch's first build, ends at main's
(4.483938 under 4.739515, 195,770,703,273 certify visits). The grid's cells have nothing kept
back because their proof stage and POPMUSIC were cut to nothing, which leaves
the start design unimproved; a default run is in that case when both stages
run and neither improves the design.

POPMUSIC's budget (decided 2026-12-25: unchanged). The last item of the plan
this entry closes was a time trade. On main at 686ebb52b, ten times POPMUSIC's
limits lowered the design on the four 120-market panels by 0.45%, 0%, 2.59%
and 0.05% (gaps of 2.30%, 5.57%, 4.74% and 5.10% to 1.86%, 5.57%, 2.21% and
5.05%), with 370 s more on the panel where it paid most. The author's call is
to leave the limits where they are. The first of those panels has since been
proved by the sized round.


### Phase 5: power analysis

The variance of the design's iROAS estimate has a closed form, and the window it
is evaluated on decides whether the number means anything.

- Closed form. Under a common iROAS, a fixed budget B and the ratio estimator,
  the randomization over the coin flips gives Var(theta_hat) = sum_k D_k^2 / B^2,
  D_k the difference between supergeo k's halves in the test window's response
  without treatment (Chen, Doudchenko, Jiang, Stein and Ying, "Supergeo design",
  arXiv:2301.12044, eq. 3). The minimum detectable iROAS is
  (z_{1-alpha} + z_{power}) sqrt(sum_k D_k^2) / B, about 2.49 sqrt(sum D_k^2) / B
  for a one-sided 5% test with 80% power; the budget for a target iROAS theta* is
  2.49 sqrt(sum D_k^2) / theta*.
- Held-out windows. The D_k of the test window are unknown at design time, and on
  the design's own window they are the design loss, which understates them: on
  the simulated 180-market panel (study README) sqrt(sum D_k^2) was 0.63 in sample
  and 583 at the median held-out 4-week window, a minimum detectable iROAS of
  0.001 against 0.99 (1.54 at the 95th percentile). Design on one window and
  evaluate on others (Chen, Longfils and Remy, arXiv:2105.07060, Algorithm 1).
  Report the median and a high percentile over the evaluation windows.
- Rolling re-design. The faithful backtest re-runs the design at each historical
  date and evaluates it on the next window, at the lag the real test has; one
  design evaluated on distant windows mixes in the decay of its balance. The
  design is reproducible (step-budgeted heuristic, seed), so each backtest design
  is too.
- Test length. On that panel the minimum detectable iROAS fell only from 1.03 at
  1 week to 0.84 at 26 weeks: the halves' differences drift (trends, seasons,
  persistent factors) and grow almost as fast as the budget. The power analysis
  reports the curve against length, and the estimators below are compared on it.
- Estimators by simulation. For the Trimmed Match estimator (phase 6), a
  pretest-adjusted estimator (difference in differences, or the TBR regression),
  and heterogeneous iROAS, there is no closed form: inject a known effect into
  each evaluation window, draw assignments, run the estimator, take the RMSE
  (TMD Algorithm 1).
- Few pairs (measured 2026-12-07; `power_flip.py`, logs in `power_flip_results/`;
  alpha 0.05, power 0.80). The power analysis stated every MDE at the normal
  multiplier, z_{0.975} + z_{0.80} = 2.8016 standard errors. The test PANGEO
  reports is the sign-flip test (`effects._randomization_inference`), and at few
  pairs it needs more. The earlier check on the 180-market design (permutation
  95th percentile of sum_k A_k D_k, 1.647 standard errors against the normal
  1.645, at 47 supergeos) measured the null's critical value, which matches the
  normal when the noise is Gaussian; the loss is under the alternative, where the
  test's critical value is conditional on the observed contrasts and discrete.
  - Closed forms. With all 2^K coin patterns enumerated (K <= 14) the observed
    assignment and its mirror image always tie, so the p-value is at least
    2 / 2^K. With alpha 2^K < 2 the test never rejects (K <= 5 at alpha 0.05).
    With 2 <= alpha 2^K < 4 it rejects exactly when every pair's contrast has one
    sign (K = 6), and on independent Gaussian contrasts its power at tau is
    prod_k Phi(tau / sd_k) + prod_k Phi(-tau / sd_k).
  - A. Equal weights, Gaussian contrasts (`gaussian.log`). The multiplier the
    test needs is 4.391 at K = 6 (1.57 times the normal), 3.513 at 7 (1.25),
    3.367 at 8 (1.20), 3.173 at 10 (1.13), 3.045 at 14 (1.09), 2.956 at 20
    (1.06), 2.900 at 30, 2.867 at 47 and 2.821 at 87 (1.01).
    t_{K-1, 0.975} + t_{K-1, 0.80} is below it by 4.6% at K = 7 and 3.2% at 8,
    and within 1.5% from 10.
  - B. Unequal weights (`weights.log`; lognormal weights with log-spreads 0.75
    and 1.5, K = 8 to 40). The test's multiplier depends on how each pair's noise
    scales with its weight. With the same noise in every pair it falls below the
    normal, to 0.85 to 0.87 times it at spread 1.5. With noise variance inversely
    proportional to the weight it tracks t at the effective pair count
    n_eff = 1 / sum_k w_k^2 (5.32 against t_{n_eff - 1}'s 5.58 at K = 8 and
    spread 1.5; 3.17 against 3.18 at K = 40). Neither t_{K-1} nor the normal
    covers both, and neither case is measured on a real design.
  - C. Held-out windows of google/trimmed_match's example design (`held_out.log`,
    `held_out_model.log`): 87 pairs of single geos (Q = 1), 16 held-out weeks, 13
    windows of 4 weeks, 40 random subsets of K pairs at equal weights, every coin
    pattern or 1,024 drawn. The Gaussian model gives each subset's pairs
    independent Gaussian contrasts at their held-out root mean square, under the
    same test. Medians [quartiles] over the subsets:

    | K | test / normal | test / Gaussian model | test / t_{K-1} | power at the normal MDE |
    | --- | --- | --- | --- | --- |
    | 6 | 1.685 [1.549, 1.864] | 0.994 [0.913, 1.106] | 1.352 [1.244, 1.497] | 0.510 [0.462, 0.579] |
    | 7 | 1.222 [1.176, 1.262] | 1.029 [0.986, 1.067] | 1.021 [0.982, 1.054] | 0.660 [0.615, 0.731] |
    | 8 | 1.207 [1.160, 1.236] | 1.036 [0.997, 1.081] | 1.037 [0.996, 1.062] | 0.684 [0.657, 0.724] |
    | 10 | 1.133 [1.098, 1.165] | 1.023 [1.000, 1.129] | 1.009 [0.978, 1.038] | 0.732 [0.705, 0.763] |
    | 12 | 1.090 [1.061, 1.113] | 1.028 [1.001, 1.142] | 0.992 [0.966, 1.014] | 0.754 [0.724, 0.768] |
    | 14 | 1.070 [1.045, 1.098] | 1.015 [0.993, 1.160] | 0.989 [0.966, 1.015] | 0.767 [0.720, 0.774] |
    | 20 | 1.038 [1.005, 1.063] | 1.104 [0.999, 1.198] | 0.984 [0.954, 1.008] | 0.775 [0.749, 0.799] |
    | 30 | 1.022 [0.947, 1.057] | 1.123 [1.016, 1.239] | 0.988 [0.915, 1.022] | 0.784 [0.708, 0.817] |
    | 45 | 1.007 [0.953, 1.022] | 1.235 [1.132, 1.293] | 0.985 [0.932, 0.999] | 0.792 [0.774, 0.814] |
    | 87, every pair | 0.959 | 1.200 | 0.948 | 0.844 |

  - Where the Gaussian model misses. One pair of the 87 carries 88.6% of the
    held-out variance (the next two 7.5% and 3.2%). A subset is dominated when
    one pair carries most of its variance (k_eff = (sum a)^2 / sum a^2 < 1.5,
    a_k = w_k^2 times pair k's mean square): 7 to 16 of the 40 subsets for
    K = 6 to 14, 20 at 20, 24 at 30 and 33 at 45. On the subsets that are not
    dominated the model's multiplier is within 3% of the test's at the median at
    every K (0.990 to 1.029). On the dominated ones it is optimistic by 14% to 25%
    (1.136 at K = 7 to 1.247 at 45). The dominant pair drifts: every one of its
    13 windows has the same sign, only 8% of them lie within half its root mean
    square of zero (38% for a Gaussian), and its weekly residuals have lag-1
    autocorrelation 0.82 (the next two pairs 0.97 and 0.96; the other pairs'
    median -0.06). A drifting pair's contrast sits away from zero on every
    window, which the Gaussian model does not produce. t_{K-1} is within 5% of
    the test at the median on both kinds of subset from K = 7 to 30, except the
    dominated subsets at K = 8 (1.155).
  - Decision: the MDE becomes that of the reported test, in three forms by
    alpha 2^K (branch `claude/pangeo-few-pairs-mde`): infinite where the test
    cannot reject, the same-sign closed form over the pairs' standard deviations
    at K = 6 (alpha 0.05), and t_{K-1, 1-alpha/2} + t_{K-1, power} otherwise.
    Trimmed Match kept the normal multiplier; its interval has its own critical
    values (t with n - 2m - 1 degrees of freedom under the paper's rule, the
    normal under the reference's), measured in the next item.
- Few pairs, from time (measured and built 2026-12-23; `time_based.py`, records in
  `time_based_results/`; alpha 0.05, power 0.80). The sign-flip MDE is infinite at
  five pairs or fewer, so each power point also carries a time-based MDE
  (`MDEPoint.time_based`) and the effects the matching test (`effects.time_based`):
  the noise is each pair's root mean square plain-DiD error over held-out runs as
  long as the experiment, on floor(n_B / X) Welch-Satterthwaite degrees of freedom
  a pair.
  - Simulated, 1 to 10 pairs, two or more runs held out: false positives 0.015 to
    0.064 and power 0.76 to 0.83 under AR(1) up to 0.9, unequal noise or weights,
    shared shocks and drift. It fails where its assumption does: 0.06 to 0.19 with
    the experiment 1.5 times noisier than the past, 0.29 to 0.99 with a 3 sd shock
    to one half of one pair.
  - Panels with no treatment, PANGEO's own pairs: weekly store sales 0.034 to 0.058;
    GeoLift daily 0.125, 0.138, 0.221 at 3, 5, 10 pairs, from two markets that
    collapse for part of the dates (0.017, 0.028, 0.045 without them).
  - Leave-two-out (Lei and Sudijono) does not transfer: a pair's contrast has no
    donor pool to refit, so the tournament between coin patterns holds the
    information of the sign-flip test, and at K = 3, 4, 5 it rejected 0.25, 0.12
    and 0.063 of nulls at a nominal 0.05 (scratch simulation, Gaussian contrasts).
  - Not built: correcting for a shock to one half. On a treated market it cannot
    be told from the effect.
- Trimmed Match's test (measured 2026-12-08; `power_trimmed.py`, logs in
  `power_trimmed_results/`; alpha 0.05, power 0.80). The power analysis states
  Trimmed Match's MDE as the normal multiplier times the simulated RMSE of its
  estimate: TMD's theta_0 = RMSE (q_{1-alpha} + q_beta) (Chen et al. 2021,
  section 4.2, there for a one-sided test), at the two-sided level. After the
  experiment the analysis reports Trimmed Match's interval at level 1 - alpha,
  and the effect counts as detected when zero lies outside it. Trimmed Match is
  equivariant: an effect tau on every pair moves the estimate, the trim and both
  ends of the interval by tau. One interval per draw therefore gives that test's
  power at every effect, as for the sign-flip test. Each multiplier below is the
  least effect reaching power 0.80, over the estimate's RMSE with no effect.
  - A. Gaussian contrasts at equal spend (`gaussian.log`; 40,000 draws per row).
    Under the paper's rule, with the trim chosen from the data and fixed at 0:

    | K | median trim | test / normal | size | power at the normal MDE | test / normal, trim 0 | size, trim 0 |
    | --- | --- | --- | --- | --- | --- | --- |
    | 3 | 0 | 2.029 | 0.0502 | 0.346 | 2.029 | 0.0502 |
    | 4 | 0 | 1.748 | 0.0898 | 0.478 | 1.530 | 0.0490 |
    | 5 | 0 | 1.284 | 0.0862 | 0.618 | 1.343 | 0.0489 |
    | 6 | 0 | 1.192 | 0.0795 | 0.670 | 1.262 | 0.0491 |
    | 7 | 0 | 1.142 | 0.0751 | 0.700 | 1.203 | 0.0492 |
    | 8 | 1 | 1.065 | 0.0997 | 0.756 | 1.167 | 0.0502 |
    | 10 | 1 | 1.051 | 0.0841 | 0.763 | 1.131 | 0.0488 |
    | 12 | 1 | 0.999 | 0.0963 | 0.801 | 1.099 | 0.0501 |
    | 14 | 1 | 1.005 | 0.0837 | 0.796 | 1.085 | 0.0498 |
    | 20 | 1 | 0.981 | 0.0860 | 0.813 | 1.062 | 0.0488 |
    | 30 | 2 | 0.975 | 0.0770 | 0.819 | 1.039 | 0.0485 |
    | 45 | 2 | 0.967 | 0.0731 | 0.824 | 1.025 | 0.0492 |
    | 87 | 3 | 0.969 | 0.0659 | 0.823 | 1.009 | 0.0511 |

    - With the trim fixed at 0 the paper's rule is the t test on the pairs'
      responses. Its size is 0.049 to 0.051 at every K, and its multiplier is
      the noncentral t's (the tests check it within 2% at K = 3, 6 and 12).
    - Choosing the trim from the data raises the size to 0.066 to 0.100 from
      K = 4. Against the trim-0 test the multiplier moves both ways: up at K = 4
      (1.748 against 1.530), where a trim of one pair per side leaves t with one
      degree of freedom, and down from K = 5, where the excess rejections lower
      it.
    - t_{K-2m-1, 1-alpha/2} + t_{K-2m-1, power} at the median trim misses in both
      directions: the test needs 1.06 times it at K = 3 and 1.18 times at 4, and
      0.86 to 0.97 times from K = 5.
    - Under the reference's rule the normal critical value adds to the trim's
      excess. At trim 0 its size is 0.185 at K = 3, 0.142 at 4, 0.106 at 6, 0.079
      at 10, 0.065 at 20 and 0.055 at 87. With the trim chosen by its standard
      error it is 0.364 at K = 4, 0.196 at 8, 0.111 at 20 and 0.066 at 87. Its
      multiplier is 0.79 to 0.97 times the normal from K = 4 (1.03 at K = 3),
      and its power at the normal MDE 0.82 to 0.90 (0.79 at K = 3).
  - B. Held-out windows of the example design of table C above, on the same
    subsets (`held_out.log`; the same seeds draw the same subsets, which the
    tests check), each subset's pairs at equal weights. Medians [quartiles] over
    the subsets:

    | K | paper: test / normal | paper: size | paper: power at the normal MDE | reference: test / normal | reference: size |
    | --- | --- | --- | --- | --- | --- |
    | 6 | 1.231 [1.179, 1.271] | 0.043 [0.036, 0.062] | 0.668 [0.629, 0.695] | 0.919 | 0.145 |
    | 7 | 1.168 [1.122, 1.231] | 0.052 [0.037, 0.064] | 0.692 [0.631, 0.724] | 0.941 | 0.126 |
    | 8 | 1.126 [1.097, 1.141] | 0.068 [0.054, 0.084] | 0.725 [0.699, 0.741] | 0.876 | 0.167 |
    | 10 | 1.085 [1.050, 1.110] | 0.063 [0.049, 0.074] | 0.749 [0.728, 0.772] | 0.922 | 0.126 |
    | 12 | 1.031 [1.009, 1.059] | 0.069 [0.058, 0.077] | 0.777 [0.761, 0.796] | 0.887 | 0.129 |
    | 14 | 1.039 [1.011, 1.063] | 0.066 [0.057, 0.073] | 0.775 [0.762, 0.795] | 0.927 | 0.112 |
    | 20 | 0.986 [0.973, 1.002] | 0.071 [0.064, 0.075] | 0.809 [0.799, 0.818] | 0.906 | 0.104 |
    | 30 | 0.981 [0.969, 0.993] | 0.067 [0.060, 0.071] | 0.813 [0.805, 0.821] | 0.928 | 0.086 |
    | 45 | 0.981 [0.970, 0.989] | 0.065 [0.063, 0.068] | 0.813 [0.807, 0.820] | 0.944 | 0.080 |
    | 87, every pair | 0.964 | 0.064 | 0.826 | 0.946 | 0.071 |

    The windows agree with the Gaussian rows. Under the paper's rule the test
    needs 1.23 times the normal multiplier at K = 6, 1.13 at 8 and 1.03 at 12,
    and 0.96 to 0.99 times from K = 20, where it rejects 6.4 to 7.1% of the time
    with no effect. Under the reference's rule it rejects 7.1 to 16.7% of the
    time with no effect, and needs 0.88 to 0.95 times the normal multiplier.
  - Decision: Trimmed Match's MDE becomes that of the interval the analysis
    reports, read from the simulated intervals through the identity above, and
    the interval's rejection rate with no effect is reported beside it (branch
    `claude/pangeo-trimmed-test-mde`). Neither closed form fits: the normal
    multiplier understates the paper's test by up to 2.03 times at few pairs,
    and t at the median trim misses in both directions. The rejection rate shows
    what the MDE cannot: under the reference's rule the MDE falls below the
    normal multiplier's because the test rejects too often. A test calibrated on
    the simulated null, with its critical value a quantile of the simulated
    estimates with no effect (Chen et al. 2021, section 4.2, the remark after
    the MDE formula), holds its level by construction, but it is not the test
    the analysis reports; it stays open.
- Budget. The fixed-budget assumption holds when the change is proportional to
  each treated geo's spend with the ratio set from the realized assignment
  (Chen et al. 2023, Assumption 4); a full go-dark cuts the treated geos' whole
  spend, which varies with the assignment. On the simulated panel a full go-dark
  cut 1,835 +- 59 (half of all spend) against a cap of 1,468, in every assignment;
  the proportional cut met the cap exactly with a ratio of 0.80. Re-choosing the
  splits to balance spend narrowed the cut's spread and raised the iROAS error
  12%, so spend balance is a constraint for small designs, not an objective
  (phase 5e).
- Also from Trimmed Match Design: the maximum supergeo size (Q) and the number of
  pairs chosen by the cross-validated RMSE, rerandomization with recorded balance
  checks (TMD section 4.3), and optional geo exclusion as singleton columns with a
  bound on their number. Excluding geos changes the estimand to the included
  geos' spend-weighted iROAS and can bias it when their iROAS differs (Chen et al.
  2023, err_3); the result says which estimand it reports.
  - Q by the cross-validated RMSE is not built, because the automatic Q sweep
    already chooses it that way: each Q is designed on the estimation window
    only, and `q_selection="mde_min"` takes the Q of smallest MDE, whose noise
    is the variance of each pair's residual on the held-out window
    (`power._build_curve`, `sigma2` from `holdout_resid`). The MDE is a fixed
    multiple of that held-out standard error, so the smallest MDE is the
    smallest held-out error. The number of pairs is chosen the same way by
    `exclude_pairs="cv"`.
  - Rerandomization, measured before building (`rerand_signflip.py`, log in
    `rerand_signflip_results/rerand.log`; K = 6, 8, 10, 12, equal and size
    weights, a constant and a size-linked effect of 2.5 standard errors,
    alpha = 0.1, 200 panels a cell, every kept coin outcome or a sample of
    256). Each pair's post-period imbalance correlates rho with its pre-period
    one, and the balance check keeps the share of the 2^K coin outcomes with
    the smallest pre-period imbalance |sum w s g|. Three findings:
    1. The gain is rho's. Keeping 5% of outcomes cuts the estimate's RMSE by
       2 to 10% at rho = 0, 14 to 21% at rho = 0.5, and by half (0.44 to 0.51
       of the full RMSE) at rho = 0.9.
    2. PANGEO's test over every flip wastes it. Its coverage rises from 0.90
       to as much as 0.998 and its power from 0.79 to at most 0.88 (K = 12,
       rho = 0.9), because the flips it compares against include the badly
       balanced outcomes the check threw away.
    3. The test over the kept outcomes only (flips s * s_obs with s kept) is
       exact under a constant effect and turns the gain into power: 0.79 to
       0.998 at K = 12, rho = 0.9, 5% kept. Its smallest p-value is
       2 / (kept outcomes), so it cannot reject at all when fewer than
       2 / alpha outcomes are kept: at K = 6 with 20% or less kept and at
       K = 8 with 5% kept its power is 0. Under the size-linked effect with
       size weights the full test already covers the weighted average at
       only 0.87 to 0.89 (the under-coverage phase 5f item 2 records), and
       the kept-set test falls further, to 0.85 to 0.87 with 5% kept at
       K = 10 and 12.
    The recommendation: rerandomization is worth building only with its own
    test (the kept-set flips), a floor of at least 2 / alpha kept outcomes,
    and the kept share and the test's floor reported on the result. Whether it
    pays on a real design turns on rho, the correlation of a pair's imbalance
    between the pre-period and the held-out window, measured next.
  - Rerandomization on real panels, measured 2026-12-09 and not built
    (`rerand_rho.py`, logs and `summary.txt` in `rerand_rho_results/`). 100
    studies on each of three public panels (GeoLift's 40 markets, TD = 60,
    TP = 14; Walmart's 45 stores, TD = 52, TP = 13; Trimmed Match's 174
    example geos, daily, TD = 84, TP = 28): 32 markets and a window drawn per
    study, PANGEO's exact design at Q = 1 (16 pairs) and Q = 2 (a median of 8
    groups), and each group's test-window DiD h_k read against a pre-period
    imbalance g_k the design could check: the level gap over the design
    window (Trimmed Match Design's check), or a placebo DiD on the design
    window's last TP periods. The kept outcomes are the 5% or 20% with the
    smallest |sum w s g|, and the RMSE of sum w s h over them is compared
    with that over every outcome, by enumeration.
    1. rho is low. Per pair (g_k / x_k against h_k / x_k, x_k the group's
       design-window total), its median is -0.03 to 0.37 under the level
       check and 0.21 to 0.54 under the placebo check.
    2. The RMSE gain is small and changes sign. Keeping 5%, the
       root-mean-square ratio over studies is 0.875 to 1.066 across the 24
       cells (panel, Q, weights, check); the best are 0.875 (GeoLift,
       Q = 2, size weights, level check) and 0.890 (Walmart, Q = 1, size
       weights, placebo check). The same check on another panel gives
       1.04 (the level check on Trimmed Match at Q = 2) or 1.066 (the
       placebo check on GeoLift at Q = 1). The simulation's 14 to 21% at
       rho = 0.5 is not reached: there every pair shares one rho, and here
       a few large groups carry most of sum w s g, so the coins a check
       keeps offset them with small groups whose h does not follow. The
       coin-level rho, sum w^2 g h / sqrt(sum w^2 g^2 sum w^2 h^2), reaches
       0.74 in the best cell and predicts no better.
    3. The cost stands. The kept-set test is needed for the gain to show
       as power, and it cannot reject with fewer than 2 / alpha kept
       outcomes.
    Not built: a gain of at most 13%, in a check that has to be chosen per
    panel and can cost 7%, does not pay for a second test and its floor.
- Pair exclusion is valid under four conditions, and the library option checks
  or reports each:
  1. Design time only. Pairs are dropped before assignment, on pre-period data;
     dropping pairs after seeing post-period outcomes is a specification search
     and voids the inference.
  2. The estimand is restated. The effect reported is the included markets'
     spend-weighted iROAS, named on the result with the markets left out.
  3. The count is chosen out of sample, with the design it applies to. The
     number of pairs dropped is chosen by the cross-validated RMSE on held-out
     windows above, not by the in-sample cost, which falls with every pair
     dropped, and the design used is the one cross-validated: pairs formed
     again on more data are cross-validated again. Measured 2026-12-08 on Trimmed
     Match Design's example geos (`exclusion_cv.py`, README "Choosing the
     count"): the count chosen in sample drops 66 to 77 of 77 pairs and does
     worse on the test window than dropping none in 5 or 6 of 12 splits; the
     cross-validated count carried to pairs formed on all the data has a median
     test ratio of 0.68 to the full pairing, against 0.29 (re-paired) and 0.22
     (nested) on the pairs it was chosen for, Trimmed Match Design's default;
     the best count in hindsight ranges from 1 to 77 across the splits.
  4. The count is bounded and refused when it leaves no design: a stated cap on
     the share of pairs dropped, and an error when the exclusion drops every
     pair, more pairs than the markets form, or leaves fewer than `min_pairs`
     (the study's `exclusion.design_excluding` raises in each case).
  The study (README, "Pair exclusion") compares the two ways of choosing which
  pairs to keep, nested trimming and the cardinality-optimal pairs, and how to
  choose the count (condition 3). Built as the opt-in `exclude_pairs` (a
  count or "cv", with `exclusion_method` and `max_excluded_share`), which
  checks or reports all four conditions (`claude/pangeo-pair-exclusion`).
- Acceptance: the closed form against simulation on the same windows; a placebo
  study on held-out windows showing whether the cross-validated choices beat the
  in-sample ones in RMSE.
- Built (the closed form, in the estimator's units): `power_budget` states
  every MDE of the power analysis as a minimum detectable iROAS
  (`MDEPoint.mde_iroas`), and `results.power.budget_for_iroas` gives the budget
  for a target iROAS. The reported ratio's denominator is sum w dS; a budget B
  spent over X periods on the treated geos in proportion to their weight
  (equally without `weight_col`) makes it B g / X, g a constant of the frozen
  design (`spend_per_budget`), each arm charged its share of the one budget.
  The minimum detectable iROAS is the numerator's MDE over it. The numerator is
  plain DiD whatever the ATT's model, so its MDE comes from each pair's held-out
  plain-DiD residual (`SupergeoPair.ratio_resid`) and their own pooled serial
  correlation (`PangeoPower.ratio_serial_correlation`), reported as
  `MDEPoint.ratio_se` and `MDEPoint.ratio_mde_absolute`. The first build took
  the ATT's MDE (augmented DiD with a trend by default); phase 7's
  `pangeo_power.py` found single windows off by up to a factor of 2.5 between
  the two models, and the fix took the ratio's own noise (2026-12-07). The tests
  check the denominator against the effects' own spend contrasts, and the
  ratio's noise against the four (augment, trend) settings. The closed form
  against simulation is phase 7's `pangeo_power.py`.
- Built (estimators by simulation, Trimmed Match): `power_simulations` (0, off,
  by default) gives every point Trimmed Match's error by simulation over the
  coins on the held-out residuals (`MDEPoint.trimmed`), every pattern when
  2^K is at most the draws and seeded draws otherwise, each run of X
  consecutive held-out periods one window. Trimmed Match is equivariant in
  both contrasts, so one fit per window and pattern gives its error at every
  return and budget; `mde_iroas` and `budget_for_iroas(..., estimator=
  "trimmed")` follow. Equal spend contrasts fit in one batch (0.6 s for 200
  draws at all eleven horizons, 87 pairs); unequal ones (`weight_col`, or
  supergeos of different sizes) fit one at a time, 0.05 to 0.15 s each at 87
  pairs, since a fit visits every stretch between the K(K-1)/2 crossings of
  the residuals. On google/trimmed_match's public panel three pairs carry 99%
  of the ratio's mean square error and Trimmed Match's simulated error is 4%
  to 8% of the ratio's; under the reference's rule (largest trim 0.10) the
  simulation predicts 0.131 at 4 weeks against the 0.128 that phase 7's
  `pangeo_power.py` realizes on the test window
  (`claude/pangeo-trimmed-power-sim`).
- Measured (heterogeneous iROAS, 2026-12-08; `hetero_iroas.py`, log in
  `hetero_iroas_results/study.log`). Chen, Doudchenko, Jiang, Stein and Ying
  (2023, section 2.2) split the ratio's error into a match term and
  err_3 = r sum_{treated} (theta_g - theta) S_g, which averages to zero over the
  coins only when every geo is in the design; section 4 adds theta_g r S_g to
  each treated geo's response (a half-synthetic heavy-up, r = B / treated
  spend) and reports Trimmed Match biased on pairs and on supergeos, the
  empirical ratio biased on pairs and not on supergeos. The study repeats that
  on google/trimmed_match's public panel: 174 geos, the six 4-week windows of
  phase 7's `pangeo_vs_tmd` (cuts 28 to 48), budget 300000, 2000 seeded coin
  draws per window, outcomes in levels and as differences in differences, and
  three designs: the 87 sorted pairs, those pairs less the 19 with the largest
  pre-period cost (TMD's exclusion, 136 geos), and the certified Q=2 supergeos.
  The effect models are theta_g = 1 + c Z_g / mean Z, with Z the geo's mean
  weekly pre-period response and c in {0, 0.07, 0.2}, and
  theta_g = 1 + U(-0.25, 0.25). The target is the spend-weighted mean of
  theta_g over all 174 geos. Trimmed Match runs at level 0.95 and largest trim
  0.25, under both trim rules. Pooled over the six windows, in levels (in
  differences in differences every bias moves by at most 0.014 and the
  ratio's RMSE is 1.1 to 1.9):

  | model | design | ratio bias | ratio RMSE | TM bias | TM RMSE | TM coverage |
  | --- | --- | --- | --- | --- | --- | --- |
  | homogeneous | pairs | -0.005 | 2.36 | -0.001 | 0.137 | 0.939 |
  | homogeneous | pairs less 19 | 0.005 | 1.17 | 0.001 | 0.088 | 0.931 |
  | homogeneous | supergeos | 0.020 | 8.48 | 0.002 | 0.163 | 0.952 |
  | size, c = 0.07 | pairs | -0.005 | 2.36 | -0.038 | 0.139 | 0.932 |
  | size, c = 0.07 | pairs less 19 | -0.048 | 1.18 | -0.060 | 0.107 | 0.869 |
  | size, c = 0.07 | supergeos | 0.020 | 8.48 | -0.029 | 0.167 | 0.948 |
  | size, c = 0.2 | pairs | -0.005 | 2.36 | -0.105 | 0.174 | 0.863 |
  | size, c = 0.2 | pairs less 19 | -0.146 | 1.21 | -0.173 | 0.195 | 0.470 |
  | size, c = 0.2 | supergeos | 0.020 | 8.48 | -0.089 | 0.191 | 0.917 |
  | uniform 0.25 | pairs | -0.005 | 2.36 | -0.004 | 0.142 | 0.938 |
  | uniform 0.25 | pairs less 19 | 0.000 | 1.17 | -0.008 | 0.094 | 0.929 |
  | uniform 0.25 | supergeos | 0.020 | 8.48 | -0.002 | 0.166 | 0.957 |

  TM is the paper's trim rule; the reference's rule is within 0.004 in bias
  and 0.01 in coverage on every row. Three findings. First, the bias is in the
  trimming and the exclusion, not in pairing: with every geo in, the ratio is
  unbiased on pairs as on supergeos (the test over all 2^K coins pins this),
  and dropping 19 pairs gives the ratio the bias of the geos kept (-0.146 at
  c = 0.2, also pinned by a test). Second, Trimmed Match is biased toward the
  return of the geos it keeps whenever the return grows with size, because the
  pairs it trims are the large, poorly matched ones: -0.105 on pairs and -0.089
  on supergeos at c = 0.2, so supergeos reduce the trimming bias by about 15%
  and do not remove it, and its interval covers 86% and 92% of the time. With
  the exclusion on top, coverage is 47%. Under effects unrelated to size
  (uniform) neither estimator is biased. Third, the trade is lopsided in favour
  of Trimmed Match on this panel: its RMSE at c = 0.2 (0.17 to 0.19) is a
  sixth or less of the ratio's (1.1 to 8.5; the supergeos' level gap from
  `pangeo_vs_tmd` puts theirs at 8.5 in levels), bias included. The paper's biases (0.43 to 0.51 for
  Trimmed Match) are larger than these; its panel and response scale differ,
  and the direction and the ordering of designs agree. What the user does
  with it: report the trimmed share and the trimmed pairs' size next to the
  estimate (phase 6 does), and when the return may grow with geo size, read
  the ratio on supergeos with every geo in as the unbiased check
  (`claude/pangeo-heterogeneous-iroas`).

### Phase 5b: designs on a prognostic index (Bai 2022)

Bai, "Optimality of Matched-Pair Designs in Randomized Controlled Trials",
American Economic Review 112(12) (2022) 3911-3940.

- The result. Among stratified randomizations that treat each unit with
  probability one half, the MSE of the difference in means (conditional on the
  covariates) is minimised by ordering the units by the index
  g(x) = E[Y(1) + Y(0) | X = x] and pairing neighbours (Theorem 1, p. 3920), at
  any sample size and with heterogeneous effects. The ex post bias variance is
  (1/4n^2) sum over pairs of (g_a - g_b)^2 (p. 3919), minimised by sorting (the
  Hardy-Littlewood-Polya rearrangement inequality, Lemma B.1 of his online
  appendix); any stratification is a mixture of matched-pair designs (Lemma 2,
  p. 3918), so larger strata never do better. With one covariate on which g is
  monotone, sorting on that covariate is optimal (Theorem 2, p. 3921).
- What it says about the pairs path. `supergeo_total`'s pair cost, the squared
  difference of estimation-window totals, is that variance with the pre-period
  total in place of g: the closed form of jgreathouse9/mlsynth#1115 is Bai's
  "MP base" design, and Theorems 1 and 2 are its citation (added to `pairs.py`
  and the docs page on the odd-case branch).
- A prognostic objective. The index is unknown, and with homogeneous effects its
  order is the order of E[Y(0) | X] (his eq. 9, p. 3922), which auxiliary data can
  estimate. In a geo panel the history is that data: fit a held-out late window
  of the pre-period on earlier windows and covariates, cross-validated (Trimmed
  Match Design's evaluation-window rule), and pair on the fitted index. One
  scalar per market again, so the design is a sort (CLAUDE.md invariant 8).
  Acceptance: the held-out MDE (phase 5) against `supergeo_total` and the
  covariate-penalty designs, on the phase 0 panels and on simulated panels where
  the index is planted.

  Measured 2026-12-08, not built (`prognostic.py`, logs in
  `prognostic_results/`, the study README's section "Pairs on a prognostic
  index"; 69 tests in `test_prognostic.py`, 38 mutants in `targets.toml`, all
  killed). The outcome is a market's difference-in-differences change over a
  held-out test window, and the designs are scored by the closed form of phase 5
  with that change in place of the response. Two fitted indexes: a least-squares
  fit of the change on a market's level, recent change and covariates over
  earlier windows, with a fixed effect per window, and the first singular vector
  of the earlier windows' changes. Neither beats the totals. On Trimmed Match's
  example year (174 geos, 15 splits) both lose at nearly every split, median MDE
  ratios 3.77 and 4.33; on GeoLift, the 50-state panel and 30 cells of simulated
  panels (5,400 splits) their medians lie between 0.96 and 1.16. The fitted
  slopes change sign from window to window (on the example year the slope of the
  change on the level is negative at 6 of 15 splits; in the simulations the
  season's share of the change changes sign over the year), and the totals'
  pairs do not depend on that sign. The planted index reaches 0.53 to 0.70 where
  growth is dispersed and the noise low, and no fitted index reaches it; the
  trajectory matching gets part of it (0.88 at 80 markets), and on the example
  year it is below the totals at 11 of 15 splits (median 0.68). On the simulated
  panels PANGEO's covariate penalty moves no median by more than 0.01. Open:
  choosing between the totals and the trajectory matching on a past held-out
  window, and matching on several loadings at once.
- Inference (measured 2026-12-07; not built). The source is Bai, Romano and
  Shaikh, `bai2019matched` in SOURCES.md, cited by the numbering of the cemmap
  working paper read, which differs from the published version's. The
  matched-pairs t-test (eq. (14)) is conservative unless the conditional
  effect E[Y(1) - Y(0) | X] is constant (Theorem 3.2 and eq. (17), pp. 6-7;
  Remark 3.3). Their adjusted variance, nu_hat^2 = tau_hat^2 - (lambda_hat^2 +
  Delta_hat^2) / 2, with lambda_hat^2 built from products of consecutive
  pairs' contrasts (eqs. (20)-(22), p. 8), gives a t-test (Theorem 3.3, p. 8)
  and a randomization test that swaps treatment within pairs with |T_adj| as
  its statistic (Theorem 3.5, pp. 10-11), each with limiting rejection
  probability alpha. With the unstudentized statistic, the one PANGEO has
  inverted since phase 5f, the randomization test behaves like the
  matched-pairs t-test (Remark 3.11, p. 11). The theorems need consecutive
  pairs close in the covariate (Assumption 2.4, pp. 3-4), which sorting a
  scalar and pairing neighbours provides (Theorem 4.1, pp. 11-12). PANGEO's
  closed-form Q = 1 pairs reach `effects.py` in that order; its blossom pairs
  do not.

  Two identities (ours; tested in exact arithmetic in `test_inference_brs.py`).
  With an even number of pairs, nu_hat^2 = (1/2)(1/n) sum_j (d_j -
  Delta_hat)^2 + (1/(2n)) sum_j (d_{2j-1} - d_{2j})^2, the mean of the
  matched-pairs variance and the pairs-of-pairs one, so it is never negative
  and does not move when every contrast shifts by a constant; with an odd
  number it does. In phase 5f's design-based terms (d_k = tau_k + s_k h_k, K
  pairs at equal weights), its expectation over the coins is mean(h^2)(1 -
  1/(2K)) + (1/2) var(tau) + (1/(2K)) sum over pairs of pairs (tau_a -
  tau_b)^2, against K times the estimate's variance, mean(h^2), and the
  unstudentized test's mean(h^2) + var(tau). When the effects change smoothly
  along the pair order the last term is small and nu_hat^2 carries half of
  var(tau); when consecutive pairs' effects are unrelated the last term is
  about (1/2) var(tau) and nu_hat^2 carries all of it.

  Measured (`inference_brs.py`, logs in `inference_brs_results/`; 21 tests in
  `test_inference_brs.py`, and five hand mutants of the statistics, the
  critical value and the rejection rule, each killed):

  1. Table 1 (`table1.log`; n = 100 pairs, gamma = 1, sigma_1 = 1, 10,000
     draws, 1,000 swaps, seed 20261207 + model). Tables 1 and 3 (p. 16) give
     Models 1-6 the same settings, so they are two runs of one design and
     show the paper's own run-to-run spread. Eleven of the twelve rows fall
     within that spread
     widened by two Monte Carlo standard errors. Model 5 under the alternative
     does not: every column is below both runs, by 1.3 to 1.8 points for the
     t-test, the adjusted t-test and the adjusted randomization test (t-test
     8.22 against 9.65 and 9.98; adjusted randomization test 7.27 against 8.60
     and 8.89) and by 0.7 to 1.0 for the naive test and the matched-pairs
     t-test, whose rates are near 2%. The stated model's normal approximation,
     with nu^2 from eq. (19) equal to 2 + 800/45 for Model 5, gives 8.69 for
     the t-test and the adjusted t-test; ours (8.22, 8.23) is 1.6 to 1.7
     standard errors below it, the paper's (9.65 and 9.98; 9.61 and 9.93) 3.3
     to 4.6 above. The null row agrees, but every test here decides the same
     when the outcomes are rescaled, so the null row cannot detect an outcome
     scale other than the stated one. The cause was not found.
  2. Small samples (`small.log`; 10, 20 and 40 pairs, Models 1-6, 10,000
     draws a cell, seed 20261208 + 100 n + model). The adjusted randomization
     test's size is at most 5.4% in every cell; in Models 4-6 it is 2.1 to
     3.8% at 10 and 20 pairs and 3.9 to 4.3% at 40. Its power is the
     unstudentized test's where the conditional effect is constant (Models 1
     and 2, within 0.3 points) and above it where the effect varies with X
     (40 pairs: Model 4, 7.10% against 2.15%; Model 6, 7.28% against 1.19%).
     The adjusted t-test with a normal critical value over-rejects at these
     sizes (9.2 to 9.8% at 10 pairs in Models 1-3, 5.8 to 6.3% at 40).
     Studentizing by the pairs-of-pairs variance alone (the equal-weight
     `inference_se.se2_pairs` of phase 5f) is not valid in their setting:
     under the null it rejects 11 to 14% at 10 pairs in Models 5 and 6 and 46
     to 50% at 40, rising with n, because it leaves out (1/2) var(m_1 - m_0),
     the part of the variance that comes from drawing the covariates.
  3. Design-based (`design.log`; K = 10, 20, 40 pairs at equal weights, 20
     panels a cell, 2,000 coin draws a panel, every swap at K = 10 and the
     identity and 999 drawn above, seed 20261209 + K). Coverage is the
     inverted interval's, of the mean effect over the pairs, at nominal 0.95,
     the median over panels; width is the median ratio of an inverted
     interval's width to the inverted unstudentized one's (20 draws a panel).
     Four effect patterns: constant (tau = 1, h ~ N(0, 4)); shuffled (tau = 1
     + N(0, 1) in random order, h as before); sorted (the same effects
     increasing along the pairs); lift (sizes x ~ lognormal(0, 1) increasing
     along the pairs, tau = x, h ~ x N(0, 1): effect and imbalance in
     proportion to size, as levels in a geo panel are).

     | pattern | K | unstudentized | adjusted | pairs of pairs | width, adjusted | width, pairs of pairs |
     | --- | --- | --- | --- | --- | --- | --- |
     | constant | 10 | 0.951 | 0.951 | 0.951 | 0.997 | 1.046 |
     | constant | 20 | 0.949 | 0.949 | 0.950 | 1.001 | 1.034 |
     | constant | 40 | 0.950 | 0.950 | 0.951 | 1.003 | 1.023 |
     | shuffled | 10 | 0.969 | 0.969 | 0.965 | 1.009 | 1.062 |
     | shuffled | 20 | 0.971 | 0.971 | 0.969 | 1.015 | 1.055 |
     | shuffled | 40 | 0.965 | 0.966 | 0.965 | 1.000 | 1.013 |
     | sorted | 10 | 0.972 | 0.968 | 0.963 | 0.984 | 1.032 |
     | sorted | 20 | 0.972 | 0.965 | 0.956 | 0.969 | 0.958 |
     | sorted | 40 | 0.968 | 0.960 | 0.950 | 0.959 | 0.931 |
     | lift | 10 | 0.942 | 0.941 | 0.933 | 0.966 | 0.990 |
     | lift | 20 | 0.967 | 0.961 | 0.956 | 0.954 | 0.936 |
     | lift | 40 | 0.970 | 0.966 | 0.962 | 0.951 | 0.902 |

     The adjusted interval is narrower only when the effect changes smoothly
     along the pair order, by 3 to 5% at K = 20 and 40, and stays
     conservative there (0.960 to 0.966). With a constant effect, or effects
     unrelated to the pair order, the widths agree within 1.5%. At K = 10 in
     lift both under-cover (medians 0.942 and 0.941, lower quartiles over
     panels 0.915 and 0.891). The pairs-of-pairs studentizer narrows the
     interval further where the effect is smooth and K is 20 or 40 (to 0.902
     in lift at K = 40), widens it by 1 to 6% with a constant or shuffled
     effect, and is not valid for a superpopulation estimand (item 2). The t(K - 1) interval on nu_hat covers 0.943 to 0.966; with a
     normal quantile it under-covers at K = 10 (0.910 to 0.943).

  Not built. The gain is at most 5% of the interval's width, only in designs
  with Q = 1, equal weights and pairs in index order, and only when the effect
  varies smoothly in that order. PANGEO's unstudentized statistic inverts in
  closed form (`effects._inverted_interval`); a studentized one needs a search
  over theta. The adjusted statistic's larger gains (item 2) are for a
  superpopulation estimand, which PANGEO does not report. It returns as a
  candidate with this phase's design half, whose pairs, sorted on a
  prognostic index, are in the order it needs.
- Checked 2026-12-08 against the published paper and its online appendix
  (`bai2022optimality` in SOURCES.md). The statements from it in this section
  (Theorems 1 and 2, Lemmas 2 and B.1, eq. 9, Table 2, Assumption 1) and in
  phase 5d, and its citations in `pairs.py`'s module docstring (Theorems 1 and
  2, Lemma B.1) and on the docs page (the odd-case paragraph, "Bai 2022,
  Theorems 1 and 2", and the reference) hold as cited. One citation was
  corrected: `exclusion.py` cited Theorem 1 for the exchange of four sorted
  markets, which is the step of Lemma B.1's proof (appendix, p. 6).
- Several covariates. In Bai's simulations on ten AEJ: Applied RCTs (Table 2,
  p. 3933: averages over the papers and models of the MSE's ratio to no stratification
  and of the adjusted t-test's size): pairs on the baseline outcome alone gave MSE
  0.762 and a test of size 4.8% at 5%; Mahalanobis pairs on all covariates gave
  MSE 0.549 but a size of 2.3%, the pairs too far apart for the asymptotics; sets
  of four on the same distance (pair, then pair the pairs by midpoints) restored
  the size to 5.1% at MSE 0.695. Regression adjustment after the fact did not
  recover what matching gained (p. 3934). If the covariate path stays, it
  matches in sets of four for inference.
- Limits. Bai's units are i.i.d. and treated as units, not clusters (his
  simulations exclude the RCTs that assign clusters, p. 3929), the estimator is
  the difference in means, and the sample is even. A supergeo (Q >= 2) assigns
  several geos together, outside his Assumption 1, so nothing here says whether
  supergeos help; PANGEO's analysis is a DiD; geo panels are small and uneven in
  size. The results transfer most directly to Q = 1.

### Phase 5c: choosing the covariates by permutation (Anand and Talbot 2015)

Anand and Talbot, "Automatic Selection of Partitioning Variables for Small
Multiple Displays", IEEE Transactions on Visualization and Computer Graphics,
the manuscript accepted 1 Aug. 2015 (`anand2015partitioning` in SOURCES.md).

- The method. A candidate partitioning variable is scored by a statistic
  computed on each partition it induces, against the same statistic on random
  partitions of the same sizes (a randomized permutation test; Good,
  "Permutation Tests", Springer 2000). Each partition gets a z-score against its
  permutation null, with Chebyshev's inequality as the conservative bound when
  the observed value lies outside the simulated range, and the variable scores
  the largest |z|. Their criteria map onto the design problem: informative (the
  partitions differ from random ones), well supported (small partitions widen the
  null, so chance patterns score low) and parsimonious (more partitions widen it
  too).
- Use in PANGEO. Bai's index is unknown and his simulations show that covariates
  added without regard to their predictive power cost inference; the study found
  the pretest optimum overfits. A covariate (or a region variable for phase 6b
  and the study's groups within regions) enters the index, the blocking or the
  regions only if partitioning the markets by it separates the held-out
  pre-period outcome, or its residual on the outcome-only index, beyond what
  random partitions of the same sizes do. The statistic is the between-partition
  variance of that outcome; continuous covariates are binned as the paper does
  (equal-count bins), with the binning held fixed across permutations.
- Their stated limits (section 5, pp. 7-8), each with an answer here: the
  method does not correct for correlation between the patterns already in the
  input display and the partitioning variables, so it can choose a display that
  shows a pattern already visible in the original plot, and it does not
  downweight highly correlated variables; here the test reads the held-out
  paths' residuals on the outcome's own history, and selection is sequential,
  each candidate scored on the residual after those already chosen. The
  Chebyshev bound is conservative, so with enough permutations the empirical
  p-value is reported instead; the maximum over partitions favours one strong
  partition, which suits a variable that isolates one group of markets but is
  compared against the mean |z| in the measurement.
- Acceptance: on simulated panels with planted predictive and irrelevant
  covariates, the selection keeps the planted ones and drops the rest at the
  stated rate; on the phase 0 panels, the held-out MDE of designs on the selected
  covariates against designs on the outcome alone and on all covariates.

Measured (`covsel.py`, log in `covsel_results/run.log`: one JSON row per panel,
then the summary; 85 tests in `test_covsel.py`, every line covered, and 26
mutants in `tools/mutation/targets.toml`, each killed). 48 markets; windows of
40 periods (estimation), 20 (held out) and 20 (evaluation); the planted
partition's four levels of 12 markets carry a shock of size `shock` that starts
after the estimation window; a factor on each market's loading, of size
`visible`, runs through all three windows; noise 1.0; k = 5 neighbours; alpha
0.05; 999 permutations; 200 panels a scenario, the 1,200 in 2 min 26 s on one
core. Rates are shares of the 200 panels (a standard error of 1.5 points at
5%), for the largest-z summary unless stated.

1. Errors. No irrelevant candidate (the random partition, the binned noise, and
   the planted partition and its proxy where the shock is 0) is chosen in more
   than 4.0% of panels, on either path and under any summary. The share of
   panels in which any of them is chosen is 1.0 to 5.5% for the largest z, and
   reaches 7.0% (mean z) and 8.0% (B) on the held-out paths at shock 0.3,
   visible 0.3, where two partitions are chosen first: Bonferroni bounds each
   step's chance at alpha, not the sequence's.
2. Power, and the residuals. At shock 0.3 the planted partition is chosen in
   90.0% (held-out paths) and 94.5% (residuals) of panels at visible 0.3, and in
   56.0% and 80.0% at visible 1.0; at shock 0.1, in 45.5% and 43.0%, then 9.0%
   and 23.5%. The mean z and B choose it more often, since every level carries
   a shock (residuals, shock 0.3, visible 1.0: 87.5% and 88.5%). The held-out
   paths choose the visible factor's bins in every panel; the residuals choose
   them in 34.0 to 49.5%, so the five-neighbour mean removes most of a visible
   factor, not all of it.
3. Sequential selection. The proxy, the planted partition with a quarter of the
   markets relabelled, passes the first step's test on the residuals in 80.0% of
   panels at shock 0.3, visible 0.3, and is chosen in 3.5%: once the planted
   partition is crossed out, what the two shared is gone.
4. The designs. Each design's mean held-out cost on the evaluation window over
   the outcome-only design's (the square of the ratio of their standard errors);
   u is the held-out paths' selection, r the residuals':

   | shock | visible | selected u | selected r | checked u | checked r | oracle | all |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | 0.0 | 0.3 | 0.797 | 0.942 | 0.839 | 0.932 | 1.835 | 1.094 |
   | 0.1 | 0.3 | 0.823 | 0.945 | 0.851 | 0.930 | 1.212 | 1.006 |
   | 0.3 | 0.3 | 0.573 | 0.523 | 0.578 | 0.537 | 0.505 | 0.951 |
   | 0.0 | 1.0 | 1.047 | 1.029 | 0.982 | 0.991 | 4.277 | 1.604 |
   | 0.1 | 1.0 | 1.105 | 1.358 | 1.021 | 1.169 | 3.580 | 1.471 |
   | 0.3 | 1.0 | 1.087 | 1.516 | 1.030 | 1.057 | 1.910 | 1.198 |

   Where the visible factor is weak (0.3) blocking on a selection lowers the
   cost by 5 to 48%, and at shock 0.3 the residuals' selection comes within 4%
   of the oracle. Where it is strong (1.0) blocking on any selection raises the
   cost, by up to 52%, and blocking on the planted partition itself costs 1.9 to
   4.3 times the outcome-only design: four blocks of 12 markets leave too few
   close matches on the visible factor, whose loadings are unrelated to the
   levels. The oracle's cost is the same at every shock (5.238 at visible 1.0,
   0.812 at 0.3), since blocks on the planted levels remove the shock entirely;
   the excess is the matches lost. Crossing every candidate costs more than the
   outcome alone in five of the six scenarios.
5. The check keeps the residuals' blocks in 28.0 to 90.5% of panels. It recovers
   most of the loss where blocking hurts (residuals at shock 0.3, visible 1.0:
   1.516 to 1.057; at shock 0.1: 1.358 to 1.169) and gives back part of the
   gain where blocking helps (held-out paths at shock 0, visible 0.3: 0.797 to
   0.839). Panel by panel its decision carries little information: blocks it
   kept beat the outcome-only design on the evaluation window in 46.0 to 85.7%
   of panels, blocks it dropped would have in 38.5 to 78.0%, and at shock 0,
   visible 0.3 on the held-out paths the dropped ones would have won more often
   than the kept ones (78.0% against 69.2%). Its gain on average comes from the
   large losses, which one 20-period window still sees.
6. Acceptance. The first half holds: the irrelevant candidates are dropped at
   the stated rate (item 1) and the planted partition is kept where its shock
   is large (item 2). The second half is not met: no candidate partitions are
   attached to the phase 0 panels here (no covariates, no region labels), so
   there is nothing to select on them yet; census regions and divisions for the
   50-state panel would be the first candidates.

Not built into PANGEO. The test answers whether a partition carries an outcome
the trajectories cannot show; whether hard blocks on it pay depends also on how
strong the trajectory structure the blocks cut across is, which the test does
not see and the check sees only noisily. Open: a soft block (a finite penalty
on pairs that join two levels, set on the held-out window) in place of the hard
one, and a check over several held-out windows in place of one.

### Phase 5d: blocked designs under a grouped factor model

The model, for market i in cluster c(i), with a primary KPI and secondary ones
of the same form:

    Y_it(0) = alpha_i + lambda_c(i)' F_t + beta_c(i)' W_c(i),t + eps_it,

F_t latent common factors, W_c,t observed cluster-level series such as weather
(heat, rain), and loadings and sensitivities shared within a cluster: the
grouped linear factor structure of Liao, Shi and Zheng that LEXSCM's and
SYNDES's examples already simulate.

- What a pair's difference carries. Two markets in one cluster share lambda,
  beta and W, so F and W cancel in their difference and only alpha_a - alpha_b
  and noise remain: the test window's factors and weather, unknown at design
  time, cannot enter the comparison. Two markets in different clusters carry
  (lambda_c - lambda_c')' F_t and the weather terms, a variance of
  (lambda_c - lambda_c')' Sigma_F (lambda_c - lambda_c') plus its weather
  analogue: a distance in several dimensions.
- The design. Block on the clusters; within a cluster the remaining imbalance is
  the scalar alpha_i, so Bai's result (phase 5b) applies block by block: sort
  each cluster on its level or prognostic index and pair neighbours, one closed
  form per cluster (CLAUDE.md invariant 8). A cluster with an odd count leaves
  one market; the leftovers are paired across clusters at the loading-distance
  cost, a matching in several dimensions solved by the blossom matcher, or left
  out (the odd case of the pairs path). The global minimum-weight matching on the
  full cost does both at once, since pairs within a cluster cost almost nothing;
  the closed form applies exactly when every cluster is even. The supergeo
  study's groups within regions (`certify_staged`'s region constraint) is the
  same blocking for Q >= 2.
- Weather, twice. At design time the cluster-level series define or sharpen the
  clusters (weather is regional), and a market's estimated sensitivity beta can
  enter its index. At analysis time the test window's weather is observed and
  not affected by treatment, so it enters the DiD/ADID as a control and absorbs
  a shock the design could not see; this differs from the regression adjustment
  of baseline covariates that Bai (Section V.A, p. 3934) finds does not recover
  what matching gains.
- Several KPIs. The blocking does not depend on the KPI: shared factors and
  weather cancel within a cluster for every KPI at once. The within-cluster index
  does: the primary KPI's index, or matched sets of four on the baselines of all
  KPIs (Bai, Section V.C, pp. 3935-3936, where pairs on the primary outcome's
  baseline left the secondary outcome's MSE near that of no stratification).
- The clusters are checked, not assumed. Clusters from geography (census
  divisions, weather zones) and clusters estimated from co-movement (grouped
  fixed effects, Bonhomme and Manresa, Econometrica 83(3), 2015; a grouped
  factor model, Ando and Bai) both earn their blocks through phase 5c's
  permutation test: the partition separates the held-out outcome beyond random
  partitions of the same sizes. Estimated clusters are fitted to the pre-period
  and the test is what keeps them from overfitting it.
- Inference. Bai's optimality assumes independent units; under the factor model
  units in a cluster are dependent through F and W. Pairing within clusters
  removes that dependence from the pair differences, but with few clusters the
  randomization test permutes within blocks and the variance is checked by
  simulation.
- Acceptance: on panels simulated from the model with planted clusters, weather
  and loadings, the blocked design's held-out MDE (phase 5) against the
  unblocked sorted design, the trajectory objective and the matcher on the full
  cost; the permutation test recovers the planted partition and rejects a random
  one; the analysis with weather as a control against the analysis without it.

Measured (`blockfactor.py`, log in `blockfactor_results/run.log`: one JSON row
per panel, then the summary; 93 tests in `test_blockfactor.py` and 21 in
`test_weather210.py`, every line of both modules covered, and 42 and 11 mutants
in `tools/mutation/targets.toml`, each killed). The panels are semi-synthetic:
the weather is observed and the rest is drawn. The weather is Lai and Dzombak's
compiled daily records for 210 U.S. cities (SOURCES.md, `lai2019cities`;
KiltHub version 6, doi:10.1184/R1/7890488.v6, CC0; `weather210.py` downloads
the 212 files and checks each against the MD5 in `weather210_manifest.json`):
daily mean temperature ((max + min) / 2) and precipitation, 2000-2023, each city's
mean removed and one pooled scale per variable, so each city keeps its seasonal
cycle and its daily movement. The 210 cities are grouped by place into 9
regions (k-means on latitude and longitude times the cosine of latitude; 16 to
35 cities a region). A panel is 80 consecutive days from a start day drawn from
the calendar; its 48 markets are five clusters of 11, 11, 9, 9 and 8, each
cluster the cities of one region drawn without replacement from those with
every day of the window observed, each market's weather its own city's. So two
markets of one cluster share a climate, not their weather: within a cluster the
weather leaves beta_c' (W_a - W_b), the gap between two cities of one region.
Two random-walk factors; sensitivities 1 + 0.5 N(0, 1) per cluster and
variable; levels with standard deviation 10; noise 1.0; phase 5c's windows
(estimation 40, held out 20, evaluation 20; the designs pair on the first 60);
k = 5 neighbours; alpha 0.05; 999 permutations; k-means with 10 starts and the
number of clusters given; 200 panels a scenario, the 1,400 in about 95 s on one
core of a shared machine. A scenario is named by the strength of the factors,
the strength of the weather, and the spread of a market's loadings around its
cluster's. Every design pairs all 48 markets; the trajectory design is the
matcher on the full cost (the squared distance between level-removed paths,
which carries the loading and weather differences); the blocked design is the
same matcher among the pairings with the fewest pairs that join two clusters,
two here, since four clusters are odd. Costs are each design's mean held-out
cost over the trajectory design's without the weather control, a ratio of means
and the square of the ratio of MDEs.

1. The test. A random partition of the planted sizes is rejected in 3.0 to 7.0%
   of panels on both paths (a standard error of 1.5 points at 5%). The planted
   clusters are rejected on the held-out paths in 95.5 to 100% of panels. On the
   neighbour residuals the rate falls as the clusters grow stronger: 74.5% and
   68.5% at factors 0.1 (spread 0 and 0.5), 56.0% and 55.0% at 0.3, 24.5% and
   45.0% at 1.0, and 66.5% where the weather dominates (factors 0.1, weather
   1.0).
2. The designs:

   | factors | weather | spread | sorted | blocked sorted | blocked | checked | tested | estimated | trajectory, control | blocked, control |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | 0.1 | 0.1 | 0.0 | 2.615 | 0.557 | 0.569 | 0.604 | 0.680 | 1.137 | 1.213 | 0.955 |
   | 0.1 | 0.1 | 0.5 | 2.627 | 0.974 | 0.792 | 0.819 | 0.852 | 1.070 | 1.147 | 1.022 |
   | 0.3 | 0.3 | 0.0 | 10.910 | 0.919 | 0.931 | 0.932 | 0.964 | 1.303 | 1.014 | 1.003 |
   | 0.3 | 0.3 | 0.5 | 10.030 | 3.093 | 1.073 | 1.037 | 1.044 | 1.253 | 1.015 | 1.081 |
   | 1.0 | 1.0 | 0.0 | 14.766 | 1.087 | 1.085 | 1.021 | 1.022 | 1.158 | 0.761 | 0.830 |
   | 1.0 | 1.0 | 0.5 | 17.297 | 5.900 | 1.398 | 1.091 | 1.201 | 1.314 | 0.833 | 1.135 |
   | 0.1 | 1.0 | 0.0 | 2.631 | 0.887 | 0.754 | 0.797 | 0.815 | 1.118 | 0.809 | 0.684 |

   Blocking on the planted clusters pays where the trajectories do not show
   them. At factors 0.1 it lowers the cost by 43% (spread 0) and 21% (spread
   0.5), an MDE 25% and 11% smaller, and the blocked design costs less than
   the trajectory design in 87.5% and 67.5% of panels; there the trajectory
   design joins two clusters in 13.3 and 14.9 of its 24 pairs. Where the
   weather dominates it lowers the cost by 25%. At factors 0.3 the gain is 7%
   at spread 0 and the blocked design costs 7% more at spread 0.5. At 1.0 the
   blocked design costs 8.5% and 40% more, and less than the trajectory
   design in 19.5% and 17.5% of panels. No single panel makes these
   excesses: without the panel of largest excess the ratios are 1.066 and
   1.384, and the medians of the per-panel ratios are 1.000 and 1.241. With
   each market's weather its own city's, a cluster's pairs carry the weather
   gap between two cities of one region, and the trajectory matcher, which
   sees that gap in the fit window, can find a pair across two clusters whose
   paths are closer.
3. The closed form within clusters. Sorting each cluster on its fit-window level
   (phase 5b's sorted pairs, block by block) matches the matcher where a
   cluster's markets share their loadings (spread 0: 0.557 against 0.569, 0.919
   against 0.931, 1.087 against 1.085) and fails where they do not (spread 0.5:
   0.974, 3.093 and 5.900): the level is the only imbalance left within a
   cluster only when the loadings are shared exactly. Sorting on the level
   alone, blind to the clusters, costs 2.6 to 17.3 times the trajectory design.
4. Estimated clusters. Blocking on the k-means clusters costs more than not
   blocking in every scenario (1.070 to 1.314). The held-out paths' test
   rejects the estimated clusters in 54.5 to 100% of panels; the residuals'
   test in 3.0 to 26.5%.
5. The gates. The held-out check keeps the planted clusters in 89.0% and 79.5%
   of panels at factors 0.1, 73.5% and 62.5% at 0.3, 30.5% and 24.0% at 1.0,
   and 79.0% where the weather dominates; the residuals' test as in item 1.
   Both keep most of the gain where blocking pays (0.604 and 0.680 against
   0.569 at factors 0.1, spread 0) and give back most of the loss where it does
   not (1.021 and 1.022 against 1.085 at factors 1.0, spread 0; 1.091 and
   1.201 against 1.398 at spread 0.5).
6. Weather as an analysis control. Each pair's gap is fitted over the fit
   window on both its markets' observed weather (four series) and a constant.
   The control lowers the trajectory design's cost to 0.761 and 0.833 at
   weather 1.0 and to 0.809 where the weather dominates, leaves it at 1.014 and
   1.015 at 0.3, and raises it to 1.213 and 1.147 at 0.1. The control
   extrapolates: the evaluation window's 20 days follow the fit window's 60,
   and the temperature moves with the season between them, by a median
   of 1.15 of its fit-window standard deviations (4,000 random pairs and
   windows of the observed weather, half within a region). With no weather
   effect, the fitted coefficients' error times that move adds to d_p's
   variance a median 0.64 and a mean 2.1 times what the noise gives it without
   the control, against about 0.02 for four series with no move between the
   windows. On the planted AR(1) weather of the first run, stationary and one
   series per cluster, the control lowered the weather-dominated scenario to
   0.239; on observed weather it lowers it to 0.809, and the blocked design
   without the control (0.754) does as well.
7. Acceptance. Met: the blocked design's held-out cost against the unblocked
   sorted design, the trajectory design and the closed form within clusters
   (items 2 and 3); the permutation test recovers the planted partition on the
   held-out paths and rejects a random one at its stated rate (item 1); the
   analysis with the weather control against the analysis without it (item 6).

Not built into PANGEO. On observed weather, blocking on a grouped factor pays
where the trajectories do not show the groups (factors 0.1) and costs 8.5 to
40% where they do, since two cities of one region do not share their weather.
Gating the blocking on phase 5c's check or test keeps most of the gain and gives
back most of the loss (item 5), the same rule as on the planted weather. The
weather control, the larger lever on the planted AR(1) series, helps only where
the weather is strong and costs up to 21% where it is weak, because its
coefficients are extrapolated across a seasonal move. Open: the control with
the season removed from the weather first (a climatology from the 2000-2023
days, not the window), or with fewer series (temperature only), before it
becomes an analysis option.

### Phase 5e: spend balance as a design constraint

The paper's variance, Var(theta_hat) = sum_k D_k^2 / B^2 (eq. 3), needs the
spend difference between the arms to be a constant B whatever the coin flips
(Assumption 2). A proportional heavy-up meets it by construction: the ratio r is
set after the draw so the treated geos' extra spend is B (Assumption 4). A go-dark
does not. It cuts each treated geo's whole spend, so the cut is the spend of
whichever half each coin treats.

- What a random B does. Write S_k+ and S_k- for the spend of pair k's halves over
  the test window, g_k = S_k+ - S_k- for their gap, and B0 = sum_k (S_k+ + S_k-) / 2
  for the mean cut. A go-dark cuts B(A) = B0 + sum_k A_k g_k / 2. Then:
  1. The cut ranges over [sum_k min(S_k+, S_k-), sum_k max(S_k+, S_k-)] and has
     variance sum_k g_k^2 / 4 over the coin flips.
  2. The error of the ratio estimator is sum_k A_k D_k / B(A). Its numerator and
     denominator share the coins, so to first order it has mean
     -sum_k D_k g_k / (2 B0^2). The bias is zero when the spend gaps are unrelated
     to the response gaps, and in ad data the two move together (the geo that
     spends more sells more).
  3. A business cap on the cut can be broken. On the simulated 180-market panel
     (phase 5, Budget) a full go-dark cut 1,835 +- 59 against a cap of 1,468, in
     every assignment.
  Under a heavy-up B is fixed, but r = B / (treated spend) still varies with the
  draw, and the heterogeneous-iROAS error err_3 = r sum_{treated} (theta_g - theta)
  S_g (Chen et al. 2023, eq. 5) scales with it. Spend balance narrows r's spread
  too.
- The constraints. Each is linear in the columns of the exact-cover program, so
  it adds rows or removes columns, and the objective stays sum_k D_k^2:
  1. A cap on every assignment's cut: sum_k max(S_k+, S_k-) x_k <= cap, one
     knapsack row. Since max(a, b) = (a + b) / 2 + |a - b| / 2 and the halves
     cover every market, the row is sum_k |g_k| x_k <= 2 cap - S, with S the
     total spend. A floor (the cut must reach a stated size for power) is the
     row sum_k min(S_k+, S_k-) x_k >= floor, the same gap row against S - 2 floor.
  2. A bound on the cut's spread: sum_k g_k^2 x_k <= 4 v, a row on the variance.
  3. A gap per pair: |g_k| <= tau (S_k+ + S_k-), applied by dropping the columns
     that break it, with no row. For pairs (Q = 1) these are forbidden pairs of
     markets.
  The measured case for a constraint over an objective: re-choosing the splits
  to balance spend narrowed the cut's spread and raised the iROAS error 12%
  (phase 5, Budget). The design keeps the response objective and imposes spend
  balance only as far as the cap, floor or gap requires.
- Solvers, closed form first (CLAUDE.md invariant 8). A design that is optimal
  without the constraints and meets them is optimal with them, so every path
  first solves the unconstrained problem (the sorted pairing, the matcher, the
  staged search) and checks the constraints on its answer. Only a design that
  breaks one goes further:
  - Pairs with a gap per pair only: the matcher with the forbidden pairs at a
    cost above any saving; a forbidden pair in its answer means no admissible
    pairing exists, which raises.
  - Pairs with a cap, floor or spread row: a matching with one budget row, which
    is NP-hard (Berger, Bonifaci, Grandoni and Schafer, "Budgeted matching and
    budgeted matroid intersection via the gasoline puzzle", Math. Program. 128
    (2011) 355-372, who give a PTAS). For each multiplier lambda, the cost
    D_k^2 + lambda |g_k| is a plain matching, so the matcher gives the
    Lagrangian bound and a feasible design at the multiplier where the row is
    met; the gap between the two is reported, and an exact answer comes from
    branching on pairs under that bound, or from the exact-cover program with
    the row.
  - Supergeos (Q >= 2): the row in the exact-cover program, and in the staged
    search (phase 3) as a bound on the cheapest completion's gap sum.
- Interface. A spend column in the panel; `spend_change` ("heavy_up",
  "go_dark", "partial_go_dark", the last cutting each treated geo by one fraction
  chosen after the draw so the cut is a fixed B, which restores Assumption 2);
  `budget_cap`, `budget_floor`, `max_cut_sd` and `max_pair_spend_gap`, each
  optional. The result reports the cut's range and standard deviation over the
  assignments, the first-order bias term on the design window, which constraints
  bind, and the proven gap when the Lagrangian path does not close.
- Failures. A cap below S / 2 admits no go-dark design: sum_k max(S_k+, S_k-)
  >= S / 2 for every design, and the mean cut is S / 2. A floor above S / 2
  admits none for the same reason, since sum_k min(S_k+, S_k-) <= S / 2. A gap
  bound that leaves a market with no admissible partner admits none either. Each
  raises MlsynthConfigError naming the bound and the value it would need.
- Acceptance:
  - brute force over every design of up to 12 markets with each constraint,
    against every solver path, and the unconstrained answer returned unchanged
    when it meets the constraints;
  - the Lagrangian bound never above the brute-force optimum;
  - on the simulated 180-market panel, the share of assignments over the cap
    (100% unconstrained) falls to 0, with the held-out MDE (phase 5) of the
    constrained design against the unconstrained one and against spend in the
    objective;
  - the bias term measured by simulation on panels where spend and response are
    correlated, against its first-order value, under go-dark and partial
    go-dark.
- Built, step 1a (`spend_col`; `results.spend_balance`,
  `pangeo_helpers/spend.py`): the report. Each designed market's spend is summed
  over the pre-period rows, the panel's record of what a go-dark would cut, and
  the program and each arm report the cut's total, its value under the coins
  drawn, its range and standard deviation over the coins, and the largest
  pair's gap |g_k| / (S_k+ + S_k-), each also as a share of the designed spend.
  `spend_col` no longer needs `post_col`. A negative spend in the design window
  is refused, naming the market and the period. The design still does not read
  spend: the constraints follow, `max_pair_spend_gap` first (columns dropped,
  no row), then the cap, floor and spread rows.
- Built, step 1b (`max_pair_spend_gap`; `columns._split_gap_ok`,
  `PangeoNoDesignError`): every pair's halves keep
  |S_k+ - S_k-| <= tau (S_k+ + S_k-), so whatever the coins the treated share
  stays within (1 -+ tau) / 2. The gap acts on splits, as `separate_halves`
  does: the compiled scorer admits a group's split only where its halves meet
  it, by a floating-point rule with slack c = 4 gamma_{m+2} that never refuses
  a split within tau and admits none past tau + 2c, and a group with no
  admitted split costs `blocked_cost`, so the pool stays complete and every
  exact path solves the constrained problem with no new row. Pairs under
  `supergeo_total` keep the sorted pairing when it meets the gap and go to the
  matcher otherwise. A design proved optimal at zero gap that still breaks the
  gap raises `PangeoNoDesignError`, and the automatic choice of Q skips such a
  Q. Next: the cap, floor and spread rows.
- Built, step 2 (`budget_cap`, `budget_floor`, `max_cut_sd`;
  `pangeo_helpers/budget.py`, `results.budget_limits`): the cap, floor and
  spread rows, each applied to every arm's own go-dark cut. The unconstrained
  design is solved first and kept when it already meets the limits; otherwise
  the arm is re-solved by the exact-cover MIP with three rows over
  (group, split) columns: sum max(S+, S-) x <= cap, sum min(S+, S-) x >= floor,
  sum g^2 x <= 4 sd^2. A group's splits are enumerated and Pareto-pruned on
  (score, |g|), which is exact because max, min and g^2 are monotone in |g| at
  a fixed group total; an odd arm at Q = 1 gets one zero-cost singleton column
  per market and a row allowing at most one. A cap below half the arm's spend,
  or a floor above half, is refused at configuration (with the leave-one-out
  bound for an odd arm); inside the automatic choice of Q an infeasible Q
  raises `PangeoNoDesignError` and is skipped. Each arm reports its cut's
  most, least and sd, the binding limits and the cost against the
  unconstrained design. Strata and `exclude_pairs` are refused with the
  limits. On the docs' 12-market panel a cap at 0.55 of the spend moves the
  most the cut can reach from 0.61 to 0.50 at 1.506x the unconstrained cost.
  Next: the Lagrangian matcher for pairs, then the certified-search bounds.
- Measured, step 2 follow-up (2026-12-09): the Lagrangian matcher for pairs
  is not built. On simulated arms (log-normal sizes and spends, T = 30, a
  cap at 0.55 or 0.60 of the spend, HiGHS, one run each) the program with
  rows solved pairs in 0.5 to 3.4 s at 40 to 120 markets, 3.7 to 11.2 s at
  200 and 12.0 s at 300, with building the columns under 1 s; the
  relaxation would bound the program, not replace it, since a knapsack row
  on a matching leaves a duality gap in general. Built instead: pairs are
  decided in closed form before the program (`budget.pairs_bounds`).
  Sorted neighbours minimise sum |g| and sum g^2 at once, so on an even arm
  some pairing meets the limits exactly when the sorted pairing does, and on
  an odd arm each limit is decided against its best over the market left
  out. A 120-market cap no pairing meets took the program 24 s to refuse
  and now takes no measurable time. At Q = 2 the program is the cost: 2.6 s
  at 16 markets, 13 s at 24, 597 s at 40, and 444 s to refuse an
  unreachable cap at 32 (78,483 to 191,641 columns). The certified-search
  bounds are next, at Q >= 2.
- Measured, the Q = 2 bound under a cap (2026-12-09): not built. The bound
  the certified search would need is max over lambda >= 0 of min over exact
  covers of (c + lambda a) x - lambda cap, with a the larger half's spend of
  each group, found by bisection on its subgradient; each inner min is a
  HiGHS MIP over every column, the model built once and its costs changed
  per lambda (same arms as above, cap at 0.55 of the spend, one thread).

  | markets | optimum | LP with the cap row | Lagrangian bound | time |
  | --- | --- | --- | --- | --- |
  | 24 | 0.26531 | 0.24724 (gap 6.8%) | 0.26503 (gap 0.1%) | 177 s |
  | 40 | 0.39047 | 0.32126 (gap 17.7%) | 0.36239 (gap 7.2%) | 3,699 s, stopped at 17 steps |

  At 40 markets the bound closes 60% of the LP's gap and each step costs a
  full MIP (3 minutes), so the bound costs several times the solve it would
  prune. Budget limits at Q >= 2 stay on the program, and past about 30
  markets they are slow; that is documented, not built around.
- Measured, acceptance (2026-12-09; `spend_bias.py`, tables in
  `spend_bias_results/results_bias.md` and `results_cap.md`): the go-dark bias
  and the cap. Neither `spend_change` nor a bias report is built.
  1. The bias. Simulated panels: log-normal market sizes, a common factor
     with market loadings, a 52-week design window and an 8-week test window;
     each market's spend is 0.1 times its size, or times its test-window
     response ("tracks sales"), times log-normal noise of sd 0.1 or 0.5.
     Sorted pairs on design-window totals; 100 panels per row at 20, 60 and
     180 markets, 200,000 coin draws each. The median |bias| / sd of the
     error ran 0.013 to 0.099 and the largest 0.08 to 0.59, the large values
     at 20 markets. The first-order mean was within 3 Monte Carlo standard
     errors on 59 to 85% of panels at 20 markets and 90 to 99% at 60 and
     180; at 20 markets the exact mean over all 2^10 assignments differed
     from it by a median relative 0.052.
  2. A bound. By Cauchy-Schwarz, |sum_k D_k g_k| / (2 B0^2) <=
     (sqrt(sum_k D_k^2) / B0) (sqrt(sum_k g_k^2) / (2 B0)): the first-order
     bias over the error's first-order sd is at most the cut's coefficient of
     variation, its sd over its mean. The bound held on every panel. Step 1a's
     report already gives the cut's sd and total, so it bounds the bias with
     no new field.
  3. Partial go-dark. A fixed cut B at most the least cut,
     sum_k min(S_k+, S_k-), removes the first-order bias, but the error's sd
     grows to sqrt(sum_k D_k^2) / B. Its RMSE over the full go-dark's was
     1.09 to 1.15 at spend noise 0.1 and 1.38 to 1.41 at 0.5, on every row:
     the sd it adds is larger than the bias it removes.
  4. The cap, on the simulated 180-market panel (spend noise 0.5): the
     unconstrained design's cut ranges over 0.3736 S to 0.6264 S, sd
     0.0275 S, and the least most any pairing reaches is 0.5315 S. The
     acceptance item's cap of 1,468 is 0.40 S, below S / 2, so no go-dark
     design meets it (Failures above) and it is refused; the item is
     restated over caps between 0.5315 S and 0.6264 S. Share of 200,000
     assignments over the cap, unconstrained then capped, and the capped
     design's held-out cost against the unconstrained one (the MDE scales
     by its square root):

     | cap / S | over, unconstrained | over, capped | held-out cost | MDE | seconds |
     |---|---|---|---|---|---|
     | 0.6027 | 0.000 | 0.000 | 1.001 | x1.001 | 8.1 |
     | 0.5790 | 0.000 | 0.000 | 1.006 | x1.003 | 10.2 |
     | 0.5552 | 0.019 | 0.000 | 1.046 | x1.023 | 5.4 |
     | 0.5315 | 0.134 | timed out at 900 s | | | |

     The seconds include about 4 s to start the child process each cap is
     solved in. At the least reachable cap the MIP did not finish in 900 s,
     nor in two hours in an earlier in-process run: the row leaves almost
     no slack there. On the 60-market panel the same cap solved in 4.8 s at
     a held-out cost of 2.434 (MDE x1.560). Spend in the objective was not
     re-run; phase 5 (Budget) measured it at a 12% higher iROAS error.

### Phase 5f: inference for the design's estimate (added 2026-12-02)

What PANGEO reports after the experiment, and what holds. Sources are in
`SOURCES.md` under "Sources of the inference phase"; measurements are ours and
say so.

The design, for inference. K groups. Group k's contrast d_k is the treated
half's mean minus the control half's, post minus pre (`effects._pair_did_contrasts`).
One fair coin per group decides which half is treated, after the design is
fixed from pre-period data alone. Write d_k = tau_k + s_k h_k: tau_k the group's
effect, h_k the half-difference of the two halves' untreated contrasts, s_k the
coin's sign. The estimate is att = sum_k w_k d_k with normalised weights w_k:
the treated half's count, or its total of `weight_col`.

What PANGEO computes now (`effects._randomization_inference`, `effects._adid`):

1. A sign-flip test of the sharp null of no effect in any market, on |sum_k
   w_k d_k|, exact for K <= 14 and Monte Carlo above.
2. A matched-pair standard error, sqrt(K / (K - 1) sum_k w_k^2 (d_k - att)^2),
   with a t(K - 1) interval.
3. Augmented DiD intervals, whose variance comes from the pre-period residuals
   of the aggregated treated series regressed on the aggregated control series,
   a time-series variance.

What holds, by source:

- The sign-flip test is exact. Flipping each group's coin reproduces the
  assignment, so under the sharp null the test has its nominal size for any
  statistic and any number of groups (Athey and Imbens, section 4.1; Zhu, Yang
  and Wang, Theorem 2.3; Ritzwoller, Romano and Shaikh, Theorem 2.1 and
  section 5.1). The design is fixed before the coins, so choosing it by
  optimisation on pre-period data does not touch this. It assumes no spillover
  between markets (Ritzwoller et al., Remark 5.1). For the weak null of zero
  average effect, an unstudentized statistic gives a conservative test and a
  studentized one an asymptotically exact test, in their superpopulation,
  many-pair setting (section 5.2); in the design-based setting these tests are
  generally asymptotically conservative, not exact (Remark 5.4). Inverting the
  test on Y - theta D gives confidence sets (Remark 5.3), and with a clustered
  t-statistic those sets are intervals (Remark 9.1).
- The matched-pair standard error is conservative at equal weights. Athey and
  Imbens (section 6.2, eq. (var1)) show it for equal pair weights. Nothing in
  the sources covers it with unequal weights, and the algebra shows it fails
  there. Its expectation over the coins is

      K / (K - 1) [sum_k w_k^2 (tau_k - tau_w)^2 + sum_k w_k^2 h_k^2 (1 - 2 w_k)
                   + (sum_k w_k^2)(sum_j w_j^2 h_j^2)],

  against a true variance sum_k w_k^2 h_k^2. With weights 0.7 / 0.1 / 0.1 /
  0.1, tau = 0 and h = 1 that is 0.131 against 0.52. Interval validity needs
  the variance estimate upward-biased (Bai, Huang, Romano, Shaikh and
  Tabord-Meehan, Theorem 3.1), so this one is a defect in shipped code.
- The augmented DiD intervals do not measure the experiment's randomness. Their
  variance treats time periods as the source of uncertainty and never
  considers which half each coin treated. Standard errors should be clustered
  at the level of assignment (Abadie, Athey, Imbens and Wooldridge, p. 32), and
  in their simulations with partially clustered assignment, robust standard
  errors covered 0.208 to 0.467 (Table 3, p. 28). Time-series intervals for geo
  experiments are "too short throughout" under baseline growth (Kerman, Wang and
  Vaver, p. 21, time-based regression); a t-test showed over 10 times its
  nominal false-positive rate on A/A runs (Ye, Sinn, Li and Jiao, p. 12); a
  cluster-robust t-test rejected a true null 8.2% of the time at 2 weeks on
  switchback designs (Ferrari-Ortiz et al., Table 1). The planted-design study
  above measured PANGEO's augmented DiD intervals at size 0.07 to 0.16. That
  the cause is the missing assignment variance is a hypothesis until the RCA in
  item 4 below measures it.
- Conservative variances for few, unequal groups. Mukerjee, Dasgupta and Rubin
  (Theorem 2, p. 873) give the general recipe for a conservative design-based
  variance, and show that for cluster assignment "no such Q can be found" (p.
  875) and with unequal sizes a suitable matrix "can be impossible to find"
  (p. 874). Bai, Huang et al. (Theorem 3.2(a)) give an estimator, pairing the
  strata, whose bias is exactly a non-negative term, under strata of a fixed
  size with equal weights; Bai, Liu, Shaikh and Tabord-Meehan (Theorem 3.2,
  p. 15) give its consistent large-sample counterpart. Neither covers weights
  that differ across groups or depend on the coin.

Measured (`inference_se.py`, log in `inference_se_results/coverage.log`, run
on this branch; the study needs no library code). Weights fixed before the coins, drawn Gamma(shape) and normalised
(equal, 5, 1, 0.5: smaller is more unequal); effects 1 + het N(0, 1); half
imbalances N(0, 4); 20 panels a cell, 20,000 coin draws a panel, nominal 0.95,
t(K - 1). Three variance estimators: the matched-pair one above; leave-one-out,
each d_k centred on the weighted mean of the other groups, whose expectation is
the variance plus non-negative terms for any weights (our derivation, tested by
exact enumeration in `test_inference_se.py`); and pairs of groups in order of
weight, sum over pairs (w_a d_a - w_b d_b)^2, the weighted form of Bai, Huang
et al.'s estimator (also ours). Median coverage over panels, with the median
effective number of groups 1 / sum w^2:

| K | weights | paired | leave-one-out | pairs | effective groups |
| --- | --- | --- | --- | --- | --- |
| 10 | equal | 0.949 | 0.959 | 0.930 | 10.0 |
| 10 | 1.0 | 0.921 | 0.957 | 0.901 | 5.9 |
| 10 | 0.5 | 0.889 | 0.986 | 0.941 | 3.5 |
| 20 | 0.5 | 0.888 | 0.914 | 0.860 | 7.9 |
| 40 | 0.5 | 0.925 | 0.939 | 0.935 | 15.7 |
| 60 | 0.5 | 0.926 | 0.942 | 0.920 | 22.2 |

(het 0. With het 1 the medians move by -0.02 to +0.03, mostly up, from the
effect spread the estimators cannot separate from noise; every row is in the
log.) The panel-to-panel spread is wide where the
effective number of groups is small: at K = 10, weights 0.5, the paired
estimator's quartiles are 0.751 to 0.983. Three findings:

- The current standard error is right at equal weights (0.949 to 0.951 at
  every K) and under-covers wherever weights are unequal, by up to 0.06 in the
  median and far more on some panels.
- Leave-one-out is the best variance of the three, but it still falls to 0.914
  at an effective 7.9 groups. An estimate whose expectation is the variance or
  more does not give a valid t interval when a few groups carry the estimate,
  because the estimate is then far from normal and the variance estimate swings
  with it.
- Pairs of groups ordered by weight help in some cells and hurt in others
  (0.860 at K = 20, weights 0.5), so ordering by weight alone does not pair
  similar groups.

So no variance-based t interval is the answer for PANGEO's few, unequal
groups. The sign-flip test is.

The plan, in order (each its own branch, test-first, with mutants):

1. Weights fixed before the coins. Every source with a variance result assumes
   them; today the weight is the treated half's, so it depends on the coin.
   Use the group's total, or the mean of its two halves', known at design time.
2. The studentized sign-flip test as PANGEO's main inference, and intervals by
   inverting it: shift each treated half by theta, re-run the test over a grid
   of theta, keep the thetas not rejected (Ritzwoller et al., Remarks 5.3 and
   9.1). Exact for the sharp null at any weights and any K; for the average
   effect, approximately right with the studentized statistic. Candidates for
   the studentizer: the leave-one-out standard error, and a per-group
   pre-period residual scale. Size and coverage measured as below.
   Measured (`inference_signflip.py`, log in `inference_signflip_results/
   coverage.log`; the design and grid of `inference_se.py`, K = 10, 20, 40,
   equal and Gamma(1.0) and Gamma(0.5) weights, 20 panels a cell, 2,000 coin
   draws a panel, every flip at K = 10, the identity and 999 drawn flips
   above). The interval's coverage is the share of draws whose test does not
   reject the weighted average effect. With a constant effect the inverted
   interval covers 0.947 to 0.952 in every cell, at every weight spread, for
   all three statistics (the unstudentized mean, and the mean over the
   matched-pair or the leave-one-out standard error recomputed at every flip).
   With varying effects it covers 0.960 to 0.970, conservative, again the same
   for all three. On the same draws the t intervals fall to 0.853 (matched
   pair) and 0.929 (leave-one-out) with unequal weights. The inverted interval
   is 0.95 to 1.07 times the width of the leave-one-out t interval. So the
   studentizer makes no measured difference here: the conservativeness under
   varying effects that studentizing removes asymptotically (Ritzwoller et
   al., section 5.2) did not shrink at K = 40. The build inverts PANGEO's
   existing statistic, |sum w d|, and studentizing is not taken up; it stays a
   candidate if a design with more groups or another effect pattern shows a
   gap.
   Measured again (2026-12-09, `inference_signflip_small.py`, logs in
   `inference_signflip_small_results/`; K = 6 to 12, every coin outcome and
   every flip, market sizes lognormal(0, sx) with sx = 0.5 and 1.0, weights
   equal or the treated half's size, effects and imbalances both scaling with
   size). The "conservative with varying effects" result above does not hold
   in general. At K = 12, size weights, sx = 1.0 and a lift common to every
   market (so a level effect proportional to size), the inverted interval
   covers the weighted average with median 0.922, 59% of panels below 0.93,
   minimum 0.500; the studentized statistics fail with it. A constant level
   effect is exact in every cell. The `/rca` (`rca_signflip_small.py`,
   `rca.log`, sections A to F) finds two conditions that fail only together:
   one or two pairs carry the estimate's variance (contributing pairs,
   (sum (w h)^2)^2 / sum (w h)^4, below about 2), and the dominant pair's
   effect departs from the weighted average by 0.25 to 1 times its own
   imbalance. The flipped statistic's variance is 1 + rho times the
   estimate's on average over the coins, which is the conservative argument,
   but it falls below the estimate's variance on individual coin outcomes, and
   98.9% of rejections fall on those. The 5f design above missed it because
   its effect spread was unrelated to the imbalance, so the dominant pair had
   a small |m / h|. The lift interval (`effects.LiftInference`) is exact under
   a constant lift and fails the same way under lifts that grow with size
   (K = 12, size weights, sx = 1.0: median 0.908, 59% below 0.93). A count of
   contributing pairs from the observed contrasts does not flag the failure
   (coverage 0.937 to 0.947 in every bin). The interval is exact for a
   constant effect and can under-cover the weighted average when few pairs
   carry the variance.
   A design-time count (`inference_signflip_warning.py`, log in
   `inference_signflip_warning_results/warning.log`; K = 6, 8, 10, both size
   spreads, both weightings, every effect pattern, 200 panels a cell, 12,000
   panels). The count of contributing pairs is taken before the coins, from
   the weights and each pair's imbalance scale estimated on 4 or 12 placebo
   windows of the pre-period. It tracks the risk: under varying effects the
   share of panels covering below 0.93 is 0.40 with a count under 1.5, 0.26
   at 1.5 to 2, 0.11 at 3 to 4 and 0.02 at 6 or more; with a constant effect
   it is 0 in every bin. The estimate loses almost nothing to the true count
   (correlation 0.93 with 12 windows, 0.82 with 4; the bin shares agree
   within 0.02 at 12 windows and 0.04 at 4). As a yes-or-no warning it is weak: a cutoff of 2 flags a third of
   the designs and catches 59% of the under-covering ones, with precision
   0.34; a cutoff of 3 catches 83% while flagging 59%. The count separates
   designs by risk, and the second condition, how far the dominant pair's
   effect departs from the average, is what no design-time quantity sees. The
   recommendation is to report the count as a number beside its risk table,
   not as a pass/fail warning, and to raise it at design time (pairs whose
   halves are closer in size); neither is built.
3. The leave-one-out standard error in place of the matched-pair one, reported
   beside the effective number of groups, with a warning when that number is
   small (the threshold set by the measurement above).
4. An `/rca` of the augmented DiD intervals' size of 0.07 to 0.16: replace the
   time-series variance with one over the coins and see whether coverage
   returns to nominal.
   Measured (`adid_rca.py`, logs in `adid_rca_results/`, summary in
   `adid_rca_results/summary.log`; 32 markets, sigma 2.0 at s = 1 and sigma
   0.5 at s = 0.25, 400 panels a cell, 3 coin draws a panel and design, no
   effect). Three designs on each panel: the planted groups, the exact design
   on the design window the regression is then fitted on (exactD, PANGEO's
   case), and the exact design on 39 held-out periods (exactH). A
   20,000-period oracle of the population projection splits each estimate
   exactly into the post-period mean of the true error and the coefficient
   error. Size of the shipped test, then lag-0 residual variance with a
   t(TD - 3) critical value, then the sign-flip test on the ADID estimate
   (refitted under every coin outcome):

   | sigma, s | design | shipped | lag 0, t | flip | E[att^2] / E[se^2] | true error variance, pre / post | lag-1 autocorrelation |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | 2.0, 1 | planted | 0.078 | 0.062 | 0.043 | 1.17 | 0.413 / 0.420 | 0.04 |
   | 2.0, 1 | exactH | 0.091 | 0.101 | 0.053 | 1.33 | 0.492 / 0.503 | 0.11 |
   | 2.0, 1 | exactD | 0.128 | 0.117 | 0.056 | 1.59 | 0.338 / 0.491 | 0.10 |
   | 0.5, 0.25 | planted | 0.074 | 0.055 | 0.040 | 1.10 | 0.031 / 0.031 | 0.00 |
   | 0.5, 0.25 | exactH | 0.092 | 0.081 | 0.049 | 1.26 | 0.036 / 0.036 | 0.06 |
   | 0.5, 0.25 | exactD | 0.111 | 0.082 | 0.051 | 1.41 | 0.028 / 0.035 | 0.04 |

   Three causes, their factors multiplying to the variance shortfall (sigma
   2.0: 1.17 x 1.14 x 1.19 = 1.59):
   - Small-sample calibration (the planted rows): the normal critical value
     where the paper prescribes t(T1 - 2) for short series (Li and Van den
     Bulte, p. 7; SOURCES.md), and the HAC's bias on regression residuals of a
     white error, whose lag-1 autocorrelation leans negative. Lag 0 with t
     brings the planted design to 0.055 to 0.062.
   - Serial correlation left by imperfect loading matches (exactH against
     planted): the optimised groups' halves do not share their loadings, so a
     factor term stays in the error (lag-1 autocorrelation 0.06 to 0.11),
     which a year of residuals cannot estimate. A longer HAC lag is worse: with
     an intercept the residuals sum to zero, so their full-bandwidth long-run
     variance is zero (lag 8 gave size 0.14 on the planted design).
   - Selection on the fitting window (exactD against exactH): the design
     minimises the halves' differences on the same periods the regression
     fits, so the true error is 20 to 31% smaller there than after.
   The paper's sandwich form of Sigma1 (Appendix A.1) was tried and made size
   worse (0.087 to 0.102 on the planted design), and is not the cause. The
   hypothesis above is only partly right: on the planted design the
   time-series variance is nearly right once calibrated; the excess on designed
   panels comes from selection and serial correlation the pre-period cannot
   show. The coins carry that information, and the sign-flip test on the ADID
   estimate holds 0.040 to 0.056 on every design. Built: PANGEO's ADID p-value
   and interval now come from that test (the interval in closed form), with
   the time-series SE kept as `se`.
5. Ratio outcomes (incremental return on ad spend): invert the test on the
   outcome minus theta times spend. None of the sources covers ratios; the
   inverted set can be unbounded, and the report has to say so when it is.
   Built (`spend_col`; `effects.ratio`, `ratio_summary()`): the ratio
   sum w dY / sum w dS of the within-pair contrasts and the ratios the
   sign-flip test on dY - theta dS does not reject, from the roots of one
   quadratic per sign pattern. The set reaches infinity when more than alpha
   of the patterns move spend at least as much as the observed assignment
   (`bounded`), and can have a hole when a pattern moves spend more
   (`is_interval`).
6. Validation, for every step: A/A runs on many panels, reporting each study's
   false-positive rate (median and quartiles across studies), not only the
   pooled size. This protocol is Meridian GeoX's (section 5.2); the claim that
   their method meets it is not used, because it was not found in the text.
   Measured (`aa_study.py`, logs and `summary.log` in `aa_study_results/`).
   Three sources, 100 studies each: simulated panels (`strata_planted.panel`,
   s = 1, sigma 2.0), the GeoLift example market data (40 markets, 90 days;
   the data of `benchmarks/cases/geox_augsynth_geolift.py`) and Walmart's
   weekly store sales (45 stores, 143 weeks; the data of
   `benchmarks/cases/lexscm_walmart.py`). A study is 32 markets and a window
   (drawn at random from a data panel), PANGEO's exact design on the design
   window, then 100 coin draws with no effect; its rate is the share of draws
   each test rejects at 5%. Every design had 8 pairs. Median false-positive
   rate across studies [quartiles], then the mean:

   | source | sign-flip | leave-one-out t | matched-pair t | ADID flip | ADID time-series |
   | --- | --- | --- | --- | --- | --- |
   | simulated | 0.045 [0.030, 0.060] 0.047 | 0.035 [0.020, 0.050] 0.037 | 0.050 [0.030, 0.060] 0.048 | 0.040 [0.028, 0.050] 0.041 | 0.115 [0.040, 0.190] 0.129 |
   | GeoLift | 0.050 [0.030, 0.060] 0.047 | 0.020 [0.000, 0.040] 0.024 | 0.040 [0.000, 0.050] 0.032 | 0.040 [0.030, 0.060] 0.045 | 0.230 [0.110, 0.413] 0.313 |
   | Walmart | 0.040 [0.030, 0.060] 0.045 | 0.030 [0.010, 0.050] 0.030 | 0.040 [0.020, 0.070] 0.040 | 0.045 [0.030, 0.060] 0.047 | 0.355 [0.217, 0.480] 0.363 |

   - The two sign-flip tests PANGEO reports hold their level study by study on
     every source, real data included: means 0.041 to 0.047, the exact test's
     ceiling at 8 pairs being 12 / 256 = 0.047. The quartiles' spread is the
     binomial noise of 100 draws a study (standard deviation about 0.02).
   - The time-series interval PANGEO reported before item 4 fails worst on the
     real panels: a quarter of the Walmart studies reject a true null more
     than 48% of the time, and the GeoLift median is 0.23. Item 4's fix is
     confirmed off the simulations it was found on.
   - The leave-one-out and matched-pair t intervals hold here, conservatively
     for leave-one-out. These designs weigh their pairs nearly equally (groups
     of 2 to 4 markets), where item 3 found both close to nominal; the
     unequal-weight failure of the matched-pair interval is not exercised.

Design time of the A/A studies (RCA). Timing the item-6 studies for a larger
run found a heavy tail on GeoLift, and the question was why (`design_time_rca.py`,
logs in `design_time_rca_results/`; every run single-threaded, numba compiled
before the first timing, one process on an idle machine).

- The incident (`times.jsonl`, studies 0 to 39 of each source). Design solve
  (`columns.solve_exact`, 32 markets, Q = 2) in seconds, median / mean / 90th
  percentile / maximum: GeoLift 0.12 / 12.7 / 14.9 / 254; Walmart 0.21 / 0.23 /
  0.37 / 0.53; simulated 0.28 / 0.30 / 0.46 / 1.4. Five GeoLift studies (28, 15,
  5, 4, 6: 254, 107, 81, 30 and 13 s) hold 485 of its 508 s. Enumerating every
  coin outcome of a design and ranking the ADID estimates (the exact A/A
  computation) takes about 2 ms on every source, so the design is the whole cost.
- Rung 1, seconds against search nodes (`diag.jsonl`). The time is the exact
  search's node count, at 7 to 14 microseconds a node on the slow studies: 6,000 to 44,000 nodes on
  the fast studies, 1.7 to 18.7 million on the slow ones. Scoring (0.03 s) and the
  root LP (0.05 s) cost the same on every study and are cleared. Study 28 does
  not finish its proof: it spends the 12-million-node certify budget and returns
  a design with a certified gap of 1.9%.
- Rung 2, nodes against the root bound. The slow studies' root LP sits 5.8 to
  12.0% below the design they reach, with 5,900 to 11,100 groups the bound cannot
  exclude; the fast ones 0.6 to 2.2%, with 97 to 573. Study 1 is the exception:
  a gap of 2.2% and 455 groups left, but 1.7 million nodes, so the gap is not the
  whole of it.
- Rung 3, what weakens the bound. Eliminated: a few very large markets (the fast
  and slow studies hold the same largest markets, the largest 3.1 to 3.9 times
  the median in all ten); the window's start (the same start among fast and slow
  studies); market scale (each market divided by its mean makes study 28 faster
  and studies 2 and 3 slower, `knobs.jsonl`). Necessary: the shared day-of-week
  cycle. With each market's day-of-week profile removed, every one of the ten
  studies solves in 0.11 to 0.40 s with a root gap of 0.1 to 2.5% (study 28:
  8.7 million nodes and an unfinished proof to 5,431 nodes and 0.12 s).
- Rung 4, why a weekly cycle does it (`toy.jsonl`). A panel built to a known
  structure, each market its own amplitude times shared weekly shapes plus noise,
  five seeds a cell. With one shared shape that dominates the variance (86% or
  more), one seed of five takes 9 to 11 million nodes and hits the cap, the same
  seed at every noise level; with a weak shape (31%) none does. With three shared
  shapes no seed passes 280,000 nodes, even at a root gap of 17%. So a dominant
  one-dimensional weekly pattern produces the tail, and a large root gap without
  it does not. The reading: the design becomes a choice of groups whose halves
  balance one amplitude, a partitioning problem whose relaxation is weak, and
  whether 32 given amplitudes balance cleanly is the luck of the draw.
- What the window's structure shows (`shape.jsonl`, studies 0 to 9). GeoLift:
  the first singular component holds 0.90 of the centred variance and the
  day-of-week profiles 0.90, the same cycle. Walmart: the first component holds
  0.88, but the day-of-week profiles only 0.07, since its weeks carry no
  within-week cycle; its dominant pattern spans 52 distinct periods, not 7.
  Simulated: 0.33 and 0.11. Which of these differences keeps Walmart's 40
  studies under 0.6 s is not established: a pattern that repeats every 7
  periods versus one spread over 52 is the leading candidate and was not dialled
  in the toy. The spacing of the markets' amplitudes against their residual was
  measured and does not separate the sources (GeoLift 0.064, Walmart 0.131,
  simulated 0.049, the last never slow).

Causes: (1) the source, a daily panel about 90% one shared weekly cycle, without
which none of the ten studies is slow; (2) the draw, which 32 markets a study
holds: given that structure, about one study in eight cannot balance the cycle's
amplitudes cleanly and the proof runs long. Neither is a defect: every slow
design was proved optimal or returned with a certified gap inside its budget.
Any PANGEO user designing on daily data with a strong weekly cycle can see the
same minutes-long solves.

Options, not taken up here: for the A/A study, a node budget on the design
solve, since a design fixed before the coins keeps the tests exact whether or
not it is optimal (each study then records whether its design was proved); for
PANGEO, a design on each market's series with its day-of-week profile removed,
or on weekly totals, which changes the design's objective and is a modelling
choice.

Not taken up: the variance corrections of Abadie et al. (CCV and TSCB, section
4) need many treated and control units inside each cluster, and a PANGEO group
gives one contrast; the stratified design Athey and Imbens recommend in place of
pairing (at least two treated and two control units a stratum) would replace
the one coin per group that PANGEO's design rests on; switchback designs
(Ferrari-Ortiz et al.) assume no carryover, which ad effects violate. Read and
off-topic: Tiwari and Basu (network interference), Lin et al. (differentially
private survey proportions).

#### The drawn test, and what a second reading left unbuilt (added 2026-12-25; built, jgreathouse9/mlsynth#1427)

Read: Ritzwoller, Romano and Shaikh's Remark 2.1, and de Chaisemartin and
Ramirez-Cuellar (2024) with its online appendix (`SOURCES.md`,
`ritzwoller2024randomization (addition, drawn patterns)` and
`dechaisemartin2024clustering`).

Built, two things.

- Past 14 pairs the pair-level test drew 20,000 patterns and left the observed
  assignment out, so an estimate no draw reached had a p-value of exactly zero
  (40 pairs, every contrast +1). A test on drawn patterns keeps its level with
  the observed assignment as one of them (Remark 2.1). Without it the count
  over B draws is uniform on 0 to B under the null, absent ties, and the test
  at level alpha rejects with probability (floor(alpha B) + 1) / (B + 1),
  above alpha by at most 1 / (B + 1). `_randomization_inference` now takes its
  patterns from `_patterns_with_identity`, as the program-level, stratum, lift
  and ratio tests did. The power step follows: past 14 pairs the regime is
  `"undetectable"` at a level below 1/20,000.
- The docs tell a reader who re-analyses the experiment by regression with
  group fixed effects to cluster at the group. With the same number of rows in
  every half, the estimator clustered at the half is half of the one clustered
  at the group (Lemma 1(ii), p. 199), and a nominal 5% test on it rejects a
  true hypothesis 16.5% of the time as the groups grow, with the same effect
  in every group (p. 200; Online Appendix, Theorem B.1). The group-clustered
  estimator times P/(P-1) is `se_pair` squared at equal weights (Online
  Appendix, equation (A4)).

Measured and not built. Each simulation has true effect zero and contrasts
d_k = sd_k z_k, with sd_k = exp(N(0, 0.5^2)), weights w_k proportional to
exp(N(0, s^2)) and fixed before the noise. The scripts are not in the
repository; the configurations are complete here.

- A t interval with fewer degrees of freedom. The reported interval is
  att +- t_{K-1} sqrt(V_loo), with V_loo = d'Ad a quadratic form in the
  contrasts. The variant reads the quantile at tr(A)^2 / tr(A^2) degrees of
  freedom. K = 4, 6, 8, 12, 20, 40; 40 weight vectors of 500 draws each a
  cell; numpy `default_rng(7)`. At a nominal 0.95 with normal z and s = 1 the
  reported interval covered 0.937 to 0.948 and the variant 0.978 to 0.994, at
  1.31 to 2.59 times the width; with z a fair coin's sign, 0.877 to 0.927 and
  0.966 to 0.977, at 1.37 to 2.62 times the width. At s = 0.5 and normal z the
  reported interval covered 0.955 to 0.968.
- A t test on the pairs' own terms, x_k = K w_k (d_k - theta), inverted for
  theta. Same cells: it covered 0.960 to 0.986 at s = 1 with normal z, and the
  set it inverts to was bounded in 38% of weight vectors at the fewest pairs
  and in all of them at the most.
- The interval PANGEO already reports from inverting the sign-flip test,
  beside both. K = 5, 6, 8, 10, 12; s = 0 and 1; 30 weight vectors of 50 draws
  a cell; normal z; `default_rng(11)`. At a nominal 0.95 it covered 0.943 to
  0.965 from 6 pairs (it is the whole line at 5), and from 8 pairs its median
  half-width was 5.2 to 8.5% below the reported t interval's.
- The size of the time-based interval (`_adid`'s prediction variance) with
  the covariate adjustment on and off. The synthetic panels of the covariate
  item under "Later", shared-variance share 0.5, 40 markets in 20 pairs, 4
  post-periods, 13 to 104 pre-periods, noise AR(1) coefficient 0 and 0.5,
  3,000 draws a cell. Rejections of a true null at a nominal 10%: 11.5 to
  27.1% with no adjustment, 12.4 to 27.8% with the mean as a regressor and
  12.0 to 28.2% for the local form, falling with the pre-period's length in
  every arm. The adjustment does not change that interval's size.

So no interval was added: the inverted interval holds its level from 6 pairs
and is shorter than the reported t interval from 8, and the variant buys its
coverage with 1.3 to 2.6 times the width.

### Phase 5g: stopping the design search at the data's resolution (added 2026-12-03)

The design-time RCA above found the slow A/A solves spend their nodes proving
an optimum the data cannot tell apart from its neighbours. This phase stops the
search there, and lists the search leads found on the way.

Measured, on the five slow GeoLift studies (scratch runs, single-threaded; the
gap was emulated by passing the search a pruning bound of best / (1 + eps), so
the incumbent passed in was shrunk but each design found inside a search was
not; the built gap, item 1, re-times them):

- Near-duplicate markets: none on GeoLift, Walmart or the simulated panels. The
  slowness is the weak root bound (rung 2 above), not near-ties among markets,
  and a presolve that drops a market has nothing to drop. What a tolerance drops
  is candidate combinations (designs within the tolerance of the best found),
  never markets.
- The resolution of the design cost. The level of the optimal cost moves 10 to
  13% across resamples of the design window's weeks. The difference between two
  designs, paired on the same weeks, has a standard error near 2.5% of the cost;
  the closest tenth of the optimum's neighbours are 4.5 to 6.5% dearer, at z of
  1.8 to 2.5. Two paired standard errors, about 5%, is the smallest difference
  the window resolves.
- Tolerance against time. A tolerance of 1% or less changes the nodes by at most
  8%. Seconds (design cost above the exact optimum's):

  | study | exact | 2% | 5% | 10% |
  | --- | --- | --- | --- | --- |
  | 6 | 13.6 | 10.2 (+1.4%) | 9.0 (+1.4%) | 10.7 (+9.5%) |
  | 4 | 33.0 | 17.9 (0) | 5.9 (0) | 1.2 (+5.8%) |
  | 5 | 83.5 | 95.4 (0) | 18.9 (0) | 4.8 (+6.6%) |
  | 15 | 114 | 126 (0) | 35.8 (0) | 5.9 (+5.9%) |
  | 28 | 298 (certified gap) | 275 (0) | 91.8 (0, proved within 5%) | 35.1 (+6.0%) |
  | total | 542 | 525 | 161 | 58 |

  At 5% the five take 3.4 times less time and four of the five designs are the
  exact optimum. At 10% the designs are 6 to 9.5% dearer.

Items:

1. The exact search honours `mip_rel_gap` / `mip_abs_gap`: built (#1223).
   Every search stage prunes against the incumbent's target z - max(r |z|, a)
   and keeps only the groups below it; the dual bound stays rigorous (the least
   of the last target and the lowest leaf bound) and gap 0 is the exact search.
   A search with no group under its target reports the target as its bound;
   before the fix it reported the incumbent, which lay above the optimum on
   study 6 at 10% (30,072,723 against 29,657,487). The five studies re-timed
   with the built gap (seconds, design cost above the gap-0 design's):

   | study | gap 0 | 2% | 5% | 10% |
   | --- | --- | --- | --- | --- |
   | 6 | 11.7 | 8.0 (+1.4%) | 6.2 (+1.4%) | 5.6 (+1.4%) |
   | 4 | 26.4 | 14.5 (0) | 3.9 (+4.7%) | 0.9 (+5.8%) |
   | 5 | 70.2 | 51.0 (+1.5%) | 14.3 (+0.7%) | 1.2 (+6.6%) |
   | 15 | 90.8 | 42.9 (+0.1%) | 16.2 (+5.2%) | 1.4 (+5.9%) |
   | 28 | 214 (certified gap 1.87%) | 176 (-0.5%, proved) | 38.5 (+1.7%) | 48.4 (+8.1%) |
   | total | 414 | 293 | 79 | 58 |

   Every design lies within its gap, and the gap-0 node counts match the runs
   before the build. The built gap moves the target at each new incumbent, so
   it is faster than the emulation at 5% (79 s against 161 s) and its designs
   are further from the optimum. At 10% study 28 is slower and dearer than at
   5%: an early incumbent far above the optimum is searched from first.
2. The noise estimate and an opt-in stop at it: built (#1245),
   `noise_stop_block` (`solve_exact(noise_block=L)`). The design's neighbours
   are its two-market swaps. Each group keeps its whole-window split, and each
   block of L consecutive periods is left out in turn: the gap is refit on the
   periods left from centred data, in two passes (invariant 9; never from block
   totals of the full-window residuals), and scaled to the window. The
   jackknife standard error of each neighbour's B recomputed differences gives
   the noise, the median over the closest tenth by |D|. The noise is estimated
   on the proof's start after POPMUSIC, the proof and the certify rounds close
   an absolute gap of two noises, and `mip_reports` carry `noise_se` and
   `noise_gap`. The five studies, blocks of seven (eight blocks), one thread,
   gap 0 against the stop (seconds, nodes, design cost above the gap-0
   design's):

   | study | gap 0 | stop | noise (% of cost) |
   | --- | --- | --- | --- |
   | 6 | 3.4, 256,073 | 2.4, 200,280 (0) | 2.91 |
   | 4 | 4.0, 560,207 | 3.7, 546,434 (0) | 1.90 |
   | 5 | 12.8, 915,808 | 2.4, 300,537 (+1.60%) | 1.88 |
   | 15 | 11.0, 735,749 | 1.6, 227,937 (0) | 2.26 |
   | 28 | 226.7, 18,575,190 (node cap, certified 1.38%) | 29.4, 2,592,137 (+1.55%, proved) | 2.33 |
   | total | 258 | 39 | |

   Every stopped design is within its two noises of the optimum. Study 4 gains
   little: its gap-0 proof takes 4 s and the stop removes 2.5% of its nodes.
3. The same rule in SYNDES and MAREX, after measuring which problem each has
   (a weak bound, as here, or near-ties), and the rule written into the agents
   docs. Measured (2026-12-06, branch `claude/design-noise-measure`,
   `benchmarks/studies/design_noise/`): the noise of each backend's design cost
   at its slow instances, estimated as `noise.py` estimates PANGEO's (one-swap
   neighbours, the closest tenth, blocks of seven days on GeoLift and one
   period elsewhere), and the stop emulated by relaxing each search's prune to
   (1 - r) times the incumbent, r = 2 noises over the cost of the first design
   the search holds. One thread a backend. Exact, stop (probe, noise and
   search) and the stopped design's cost over the optimum, on the instances
   the stop makes faster:

   | backend | faster with the stop | noise (% of cost) | exact | stop | above the optimum |
   | --- | --- | --- | --- | --- | --- |
   | SYNDES two-way | 6 of 8 | 0.16 to 1.9 | 11.7 to 42.7 s | 3.2 to 8.6 s | 0 to 0.32% |
   | SYNDES per-unit | 5 of 7 | 1.0 to 4.2 | 5.7 to 37.1 s | 4.3 to 8.9 s | 0 to 0.91% |
   | MAREX | 3 of 4 | 8 to 17 | 34.1 to 183.6 s | 7.9 to 51.2 s | 2.1 to 11.6% |

   - SYNDES two-way: near-ties. On 6 of 8 panels the stop ends at the root, so
     every node the exact search opens goes to designs inside two noises. On
     two factor panels the bound is weaker than two noises and the stop
     branches (77 and 1,066 nodes).
   - SYNDES per-unit: a weak bound and near-ties. The optimum's closest
     neighbours sit at z of 0.02 to 0.30, and the stop still needs 725 to
     5,251 nodes on the slow panels, 2.7 to 7.0 times fewer than exact.
   - MAREX: near-ties on GeoLift and Walmart M8 (z of 0.05 to 1.67). Its noise
     is 8 to 17% of the cost, so the stop accepts GeoLift designs 6 to 12%
     dearer. Walmart M6's optimum is resolved (z of 1.77 and up), and the stop
     changes nothing there but the time, which the probe for a first design
     makes longer (13.9 s to 15.1 s).
   - On solves under 5 s the noise estimate (1.5 to 5.7 s at 40 units) costs
     more than the search saves, so the stop stays opt-in, as in PANGEO.
   - The noise at the probe's design (the design a search holds when its
     probe ends) is within 30% of the noise at the optimum on every instance.

   Built: the stop, opt-in, in SYNDES's two-way search (the noise at the
   restarts' design; #1252), its per-unit search (at the design it holds
   after one modelled second; #1254) and MAREX's (at its first incumbent;
   #1255), and the rule as section 13 of `agents/agents_combinatorial.md`,
   "Stop at the data's resolution, when the caller asks" (#1256).
4. The A/A run at 1,000 studies, with the stop of item 2 or a node budget on
   the design solve (a design fixed before the coins keeps the test exact
   whether or not it is optimal). Done (2026-12-06), with the stop
   (branch `claude/pangeo-aa-noise-stop`; `aa_study.py <source> 0 1000 100 stop`,
   logs and `summary.log` in `aa_study_results/noise_stop/`). Each study's
   record carries its design solve (cost, search status, nodes, dual bound,
   gap, noise and seconds). Blocks: seven days on GeoLift, one week on Walmart
   and the simulated panels. One process per source, single-threaded.

   Median false-positive rate across 1,000 studies [quartiles], then the mean
   (100 coin draws a study):

   | source | sign-flip | leave-one-out t | matched-pair t | ADID flip | ADID time-series |
   | --- | --- | --- | --- | --- | --- |
   | simulated | 0.050 [0.030, 0.060] 0.047 | 0.040 [0.020, 0.053] 0.039 | 0.050 [0.030, 0.070] 0.050 | 0.040 [0.030, 0.060] 0.046 | 0.110 [0.040, 0.190] 0.128 |
   | GeoLift | 0.050 [0.030, 0.060] 0.047 | 0.020 [0.000, 0.040] 0.025 | 0.030 [0.000, 0.050] 0.033 | 0.040 [0.030, 0.060] 0.047 | 0.255 [0.130, 0.510] 0.328 |
   | Walmart | 0.050 [0.030, 0.060] 0.048 | 0.030 [0.010, 0.050] 0.031 | 0.040 [0.020, 0.060] 0.040 | 0.040 [0.030, 0.060] 0.046 | 0.360 [0.210, 0.482] 0.362 |

   - The conclusions of phase 5f item 6 hold at ten times the studies. The two
     sign-flip tests hold their level on every source (means 0.046 to 0.048;
     the exact test's ceiling is 12 / 256 = 0.047 at 8 pairs, and the means'
     Monte Carlo error is about 0.0007). The time-series interval fails worst
     on the real panels: GeoLift's median is 0.255 and a quarter of its
     studies reject a true null more than half the time.
   - The stop changes few designs and no conclusion. On studies 0 to 99, run
     exact before with the same coin seeds, some test's rate differs in 10% of
     the GeoLift studies and 3% of the others (a changed design), and each
     test's mean over those studies moves by at most 0.0025.
   - Design time (median / 99th percentile / maximum / total, seconds):
     GeoLift 0.15 / 11.3 / 51.2 / 808; Walmart 0.21 / 0.65 / 1.12 / 250;
     simulated 0.25 / 0.67 / 2.10 / 288. On studies 0 to 39, the RCA's
     incident set, the stop takes GeoLift from 508 s to 37 s (43.4 million
     nodes to 4.1 million; slowest study 254 s to 18.8 s); Walmart (9.4 s to
     9.9 s) and the simulated panels (12.1 s to 11.8 s) do not change, since
     their proofs were already short.
   - The noise gap, as a share of the design's cost: GeoLift 4.6% [4.1, 5.1],
     Walmart 7.9% [6.9, 8.9], simulated 9.5% [9.2, 9.9]. Every design but
     three is proved within it; in those three (GeoLift 346 and 389, simulated
     497) the start design's search spent its 200,002-node cap and the MIP
     proved the exact optimum, in 1.5 to 2.1 s.
   - GeoLift keeps a tail under the stop: 30 of its 1,000 studies take over
     5 s, and the ten slowest (12 to 51 s, 1.0 to 4.0 million nodes, each
     proved within its gap of 3.3 to 5.2%) hold 30% of its time.
   - Per study, outside the design, the 100 draws take 0.22 s (2.2 ms a draw,
     1.6 ms of it the ADID sign-flip test refitting 257 patterns). For a fixed
     design the 256 coin outcomes share one reference set, so every outcome's
     ADID p-value is its estimate's rank among the 256 estimates; computed
     that way, all 256 outcomes take 1.5 ms, and each study's rate would be
     exact instead of a 100-draw estimate. Not built.
5. Merging partial designs that cover the same markets: built (branch
   `claude/pangeo-covered-set-table`). Two partial designs over the same
   covered markets have the same completions, so only the cheaper needs
   searching; before the build the cover search and the volume tree gave the
   partial designs {A,B}{C,D} and {A,C}{B,D} a subtree each. The idea is the
   state of the polyomino-fence dynamic program of Langlois-Remillard, Muessig,
   Podhaisky, Roldan, Rote et al., "Optimal Polyomino Fences" (arXiv:2611.16883v1,
   TeX source read, section 3.3: the state records which pieces are used, not
   their order, because the objective so far is a sum the order does not
   change). It holds here because a design's cost is a sum over its groups. The
   state also carries the number of groups placed, since the completions the
   cardinality row allows depend on it.

   Measured first, on the volume tree's own source with counters added: the
   share of the nodes a call places whose covered set and depth the call had
   already reached at no greater path cost was 25%, 48%, 24% and 70% in the
   proof on studies 4, 5, 15 and 28, and 83%, 33%, 14% and 75% in POPMUSIC's
   trees. The first-design search repeats 77 to 90% of its nodes, but it is the
   cover search, which the build leaves as it is.

   The build: `vtree._tree` keeps, for each covered set and depth it places,
   the least upper bound on the cost of a path that reached it, and cuts a node
   whose lower bound on its groups' cost reaches that entry, before the node is
   bounded. Both bounds are rounded outward as a design's are, so no cut rests
   on rounding. Validity needs depth-first order (the earlier node's subtree is
   closed before the later node is placed, and the later node is not in it)
   and a target that only falls. The table is open-addressed, at most
   `TABLE_ENTRIES` (2^19) sets, from `TABLE_START` slots doubled while more than
   half are held; `search(table_entries=0)` switches it off. A set placed once
   the table is full is not kept, which loses cuts and nothing else.
   `solve_exact` on the five studies, gap 0, one thread, from a git-archive
   snapshot, table off and on:

   | study | seconds off | seconds on | nodes off | nodes on |
   | --- | --- | --- | --- | --- |
   | 6 | 4.01 | 3.15 | 256,073 | 242,136 |
   | 4 | 3.65 | 2.20 | 560,207 | 401,676 |
   | 5 | 12.2 | 9.15 | 915,808 | 747,095 |
   | 15 | 11.3 | 9.44 | 735,749 | 659,585 |
   | 28 (node cap) | 224 | 196 | 18,575,190 | 18,121,679 |

   Every study returned the same design and the same dual bound with the table
   on. The four proved studies take 23.9 s against 31.1 s; study 28 stops at
   the node cap either way, with the same certified bound, 13% sooner.

   With the noise stop of item 2 (`noise_block=7`; study 6 timed again after a
   warm-up that compiles the noise path, which its first run had paid for):

   | study | seconds off | seconds on | nodes off | nodes on |
   | --- | --- | --- | --- | --- |
   | 6 | 2.47 | 2.39 | 200,280 | 200,280 |
   | 4 | 3.72 | 2.19 | 546,434 | 388,715 |
   | 5 | 2.51 | 2.51 | 300,537 | 290,386 |
   | 15 | 1.60 | 1.62 | 227,937 | 227,091 |
   | 28 | 30.1 | 19.4 | 2,592,137 | 1,877,288 |

   The same design, bound and noise on every study, in 28.1 s against 40.4 s.
   Most of the saving is on study 28, the one proof the stop leaves long; the
   other four take 8.7 s against 10.3 s.
6. A stronger lower bound, the lever the RCA points at (rung 2): open. The same
   paper was checked for one. Its pruning against a target (section 4.1.3, best
   known area plus 0.999) is the iterative cutoff PANGEO already runs
   (`columns._certify`) and item 1; its footnote to section 4.2.3, removing a
   choice for good when fixing it alone misses the target, is the reduced-cost
   fixing PANGEO already does; its Minkowski-average bound (section 4.2.2) rests
   on the eight symmetries of the grid and has no counterpart in the design
   cost.

   Measured since: the dual ascent of Adams, Guignard, Hahn and Hightower
   (EJOR 180 (2007), Steps 2a, 3b and 3c, p. 990) on the pair relaxation's
   blocks (`rlt_ipm/rlt_hg.py`). Each pass moves the master's reduced costs
   onto its groups' blocks, pools each pair's two copies before a block is
   solved (the block takes 70% of the pool when its partner's block has not
   been solved in the pass and all of it when it has), and moves every LP value
   into a constant, so every cost stays nonnegative and the bound never falls.
   At 20 markets, Q = 4, the bound rises from the column LP's 0.401501 to
   0.433224 in three passes (0.422757 of it from dropping the groups whose
   block is infeasible), 17.1% of the gap the relaxation closes in full, and
   stops; shares of 0.5, 0.9 and 1.0 stop between 16.9% and 17.1%. At 40
   markets, Q = 2, it stays at the column LP's 4.165353 for six passes. The
   stall is structural: at the column LP's point the groups in its support
   have reduced cost 0, the pairs among them cost 0 on both sides, and for each
   such group the other support groups cover the markets it leaves at no cost,
   so its block's value is 0. Raising that value needs a pair cost below 0 on
   one side, which a method that keeps costs nonnegative never takes. The
   signed methods are in the table of the pair relaxation section, and that
   section's decision stands: the root bound does not shorten the proofs
   measured, which are decided below the first levels.

   The bound at the nodes, measured (`rlt_ipm/node_lp.py`,
   `rlt_ipm/node_lp_vtree.py`): not the lever either. The LP over the groups
   left closes most of the gap within one or two levels (24 markets, Q = 4:
   22% at the root, 0.75% at depth 1), so the question was whether solving it
   at the nodes would shorten the proofs. It would not, because the volume
   tree already gets most of it. Its node bound is not the root's duals: each
   node takes up to 50 volume steps from its parent's multipliers, and drops
   groups by reduced cost (`vtree.py`).

   The measurement runs a proof tree outside the library on seasonal arms of
   16 and 20 markets, Q = 2 and 3, seeds 0 to 9, 42 estimation periods, one
   thread. It finds the optimum by its own depth-first search, then counts
   the nodes a proof from that optimum places under each bound. The tree
   branches on the lowest uncovered market; the volume tree branches on the
   market with the fewest groups left, so node counts across the two are
   close comparisons, not exact ones. Totals over the ten seeds:

   | arm | root duals | LP at every node (s) | LP at depth 1, inherited (LPs) | volume, no fixing | volume tree |
   | --- | --- | --- | --- | --- | --- |
   | 16, Q = 2 | 1,993 | 496 (0.5) | 901 (168) | 393 | 236 |
   | 16, Q = 3 | 2,350 | 757 (0.7) | 758 (661) | 779 | 565 |
   | 20, Q = 2 | 9,131 | 1,489 (1.5) | 4,428 (270) | 702 | 422 |
   | 20, Q = 3 | 28,261 | 6,663 (6.4) | 9,363 (1,983) | 7,669 | 2,860 |

   The LPs are HiGHS's dual simplex through scipy, solved from scratch; the
   volume tree took 42 ms for its 2,860 nodes at 20 markets, Q = 3. At 12
   markets (Q = 2 and 3, seeds 0 to 4) every bound reached a design of cost z
   when pruning only above it, which checks their validity.

   - Exact node LPs at every node are no stronger in practice than the
     volume tree without fixing, and with fixing the volume tree places half
     their nodes or fewer. An exact LP can at most reach that strength, so a
     warm-started dual simplex in the tree cannot buy a better bound per
     second. The remaining slack is the step count, and `vtree.ITERATIONS`
     records that trade: 165, 97 and 70 thousand nodes at 20, 50 and 150
     steps on the 40-market, Q = 3 arm, in 15.7, 17.5 and 21.6 s. More steps
     approach the LP and cost more than they save.
   - Solving the LP once at depth 1 and inheriting its duals matches the LP
     at every node when trees are shallow (Q = 3), and keeps three times its
     nodes at 20 markets, Q = 2. Solving at depth 2 only is the worst arm: it
     solves at nearly every depth-2 node and each saves a small subtree.
   - DeLuxing (Yang, Operations Research 73 (2025), Lemma 1, p. 1191): with
     slack s at a node, a completion holds at most j - 1 groups whose root
     reduced cost exceeds s/j. Its restricted LP, over the groups with
     reduced cost at most s/2 (Proposition 1, p. 1191), had no solution at
     551 of the 568 nodes it was tried at 12 markets, since root gaps of 18%
     to 54% force a group above s/2 into every completion. The LP with the
     lemma's rows for j = 2, 3, 4 added placed 0% to 8% fewer nodes than the
     plain LP (6,468 against 6,663 at 20 markets, Q = 3).

   The LP over the groups left at a node is the ceiling of any re-optimising
   of these duals, and the volume tree is near it. A stronger bound needs a
   stronger relaxation at the nodes (cuts, or the pair relaxation), and the
   attempts so far are above: clique cuts lengthened the 40-market, Q = 2
   proof, the overlapping-block bound stops near 11%, and the dual ascent on
   the pair relaxation stalls at the column LP. Item 6 stays open with no
   lead.

### Phase 6: Trimmed Match as an analysis estimator

Built as PANGEO's analysis option, not a separate estimator: `trimmed_match=True`
beside `spend_col` reports the trimmed ratio estimator of Chen and Au ("Robust
causal inference for incremental return on ad spend with randomized paired geo
experiments", Annals of Applied Statistics 16(1), 2022), with its confidence
interval, at every level PANGEO reports the ratio at (the program and each arm),
in `results.effects.trimmed`. A level's pairs enter with their weighted
DiD contrasts, `Y_k = w_k d_k` and `X_k = w_k d^S_k`, so with no trimming the
estimate is the ratio's. One class was chosen because the analysis needs the
design's pairs and coins, which PANGEO already reproduces from `assignment_seed`;
a standalone class would have taken them from the user as a pair column. The
core (`pangeo_helpers/trimmed_match.py`) takes the per-pair differences alone, so
phase 7 calls it on google/trimmed_match's data directly. Follow-up: PANGEO
accepting a stored design result, so the analysis does not re-solve the design.

- Reference implementation: google/trimmed_match (Apache 2.0, "for research
  purposes only"), a C++ core with a Python wrapper built by bazel, tested with
  Python 3.7. Its estimator is `trimmed_match.estimator.TrimmedMatch`, taking the
  per-pair `delta_response` and `delta_spend` (treatment minus control), with
  `Report(confidence=...)` returning the estimate and the interval. At commit
  0be855234ee3a589eaddc8b945e2a0d924ad8791 (2023-06-01) the package also holds:
  - design: `design/trimmed_match_design.py`, `TrimmedMatchGeoXDesign`, with
    `create_geo_pairs(use_cross_validation=True)` and
    `report_candidate_designs(budget_list, iroas_list, use_cross_validation,
    num_simulations, max_trim_rate, estimator)`, which returns the RMSE of the
    iROAS estimate for each budget, hypothesized iROAS and number of pairs, with
    the experiment's response, spend and share of total cost;
  - power: `design/matched_pairs_rmse.py`, `MatchedPairsRMSE(geox_type,
    geo_pairs_eval_data, budget, hypothesized_iroas, base_seed)` and its
    `report(num_simulations, max_trim_rate)`, with `GeoXType.GO_DARK` among the
    experiment types;
  - assignment: `design/geo_assignment.py`, `generate_balanced_random_assignment`
    (rerandomization with balance checks), `binomial_sign_test`,
    `trimmed_match_aa_test`, and `representativeness_test`, whose proxy for a
    representative assignment is a minimum response and a minimum number of geos
    in each group and a maximum share of either group's response in its largest
    geo;
  - post-analysis: `post_analysis/trimmed_match_post_analysis.py`
    (`prepare_data_for_post_analysis`, `calculate_experiment_results`);
  - data: `example_datasets/example_data_for_design.csv` (174 geos, daily
    response and cost over 364 days of 2020),
    `example_data_for_post_analysis.csv` (114 geos in 57 assigned pairs),
    `example_geo_pairs.csv` (172 geos: 67 treatment, 67 control, 38 filtered,
    the design's geo exclusion), and `simulation_script.py` (seeded simulated
    design and post-analysis datasets);
  - its own tests (`estimator_test.py`, `design/tests/`, `post_analysis/tests/`).
- Trimming and supergeos: Chen et al. (2023, section 4) show trimming poorly
  matched pairs can bias the estimate under heterogeneous iROAS, and that the
  supergeo design does not introduce that bias; the estimator reports how many
  pairs it trimmed. Phase 5 measured the bias on the public panel: -0.105 on
  pairs and -0.089 on supergeos when the return grows with size (c = 0.2),
  none when it does not (`hetero_iroas.py`).

### Phase 6b: an aggregate effect from regional designs

With `region=` the design keeps every supergeo inside one region (study README).
The analysis then owes one national number and one number per region, from the
same supergeos.

- Every supergeo is still a randomized unit. A coin picks which half of supergeo
  k is treated, so with X_k and Y_k the treated-minus-control spend and response,
  e_k(theta) = Y_k - theta X_k is symmetric about 0 at the true iROAS under no
  interference beyond spend and a common iROAS (Chen and Au, "Robust causal
  inference for incremental return on ad spend with randomized paired geo
  experiments", Ann. Appl. Stat. 16 (2022) 1-20, doi:10.1214/21-AOAS1493,
  Assumptions 0 and 1, Proposition 2). The region constraint limits which
  supergeos form and leaves the coin alone: the design is a stratified paired
  design.
- The estimand adds up. The iROAS is total incremental response over total
  incremental spend (Chen and Au, eq. 1.2), and the empirical estimator
  (eq. 3.3) splits exactly: theta_hat = sum_r Y_r / sum_r X_r = sum_r w_r
  theta_hat_r, with Y_r and X_r region r's sums, theta_hat_r = Y_r / X_r and
  w_r = X_r / sum_s X_s. The national iROAS is the spend-weighted average of the
  regional ones.
- The design objective is the aggregate's variance. Var(theta_hat) =
  sum_k D_k^2 / B^2 (phase 5) splits by region into sum_r cost_r / B^2, so the
  regional certificates minimize the national estimate's variance under the
  constraint, and (cost with regions - cost without) / B^2 is the variance the
  constraint costs. Report it with every regional design.
- Three estimators, by what is assumed:
  - one iROAS everywhere: pool every region's supergeos into one Trimmed Match
    fit (Chen and Au, eq. 5.4) with its interval (eqs. 5.6 and 5.7);
  - an iROAS per region (theta_g = theta_r): Trimmed Match within each region,
    combined with the weights w_r; a pooled fit would trim regions unevenly and
    shift their weights, the trimming bias of Chen et al. (2023, section 4);
  - which of the two: the signed-rank test on the residuals e_k(theta_hat) that
    Chen and Au use to check Assumption 1 (section 8), run within each region at
    the pooled estimate.
- The combined interval cannot come from inverting one theta. Var = sum_r w_r^2
  Var(theta_hat_r) holds when the spend differences are fixed (go-dark, or spend
  prespecified per geo: the cases of Chen and Au's Assumption 0); otherwise a
  bootstrap stratified by region.
- Lift in percent fits the same frame. If treatment multiplies the response by
  phi = 1 + lift, then e_k(phi) = R_T,k - phi R_C,k = phi (Z_1 - Z_2) A_k is
  symmetric about 0, so Trimmed Match applies with the control half's response
  in the place of spend; the empirical lift is sum_r R_T,r / sum_r R_C,r - 1,
  the regional lifts weighted by their control-side response.
- Build: a study function taking a regional design and post-period responses
  (and spend, when there is any) and returning the regional and pooled
  estimates (empirical and Trimmed Match, iROAS or lift), the spend-weighted
  aggregate and its interval, the per-region symmetry check and the variance
  the constraint costs. Test-first, against simulations with planted regional
  effects, equal and unequal across regions. Own branch, after phase 6.

Built inside PANGEO, as phase 6 was. A design given `strata` (the `region=` above)
and a fit given `spend_col` report `results.effects.strata`
(`pangeo_helpers/strata_effects.py`): the ratio on each stratum's pairs, each
stratum's spend share s_r (the shares add the strata's ratios up to the
program's ratio exactly), and with `trimmed_match` Trimmed Match on each
stratum's pairs, the signed-rank test of each stratum's residuals at the pooled
(program) estimate, and the national return sum_r s_r theta_r with its interval.
The pooled fit is the program level phase 6 already reports, and the variance
the constraint costs is `compare_unstratified` (`results.strata_price`). A
stratum Trimmed Match refuses (fewer than two pairs, no spend change, a trim
rate its pairs do not allow) raises `PangeoStrataWarning`, is recorded in
`unfit`, and leaves the national return unreported.

Lift in percent, built after. Under the difference-in-differences contrast the
treated half's counterfactual is c_k = mean YC_post + mean YT_pre - mean YC_pre,
and d_k = mean YT_post - c_k. If treatment multiplies the treated half's
post-period outcome by phi = 1 + lift, then d_k - (phi - 1) c_k = phi d0_k,
which the coin negates; c_k takes the place the bullet above gives the control
half's raw response, so that the lift uses the same contrasts as the ATT and
the ratio. Every fit with post-period data reports the lift per level
(`results.effects.lift`: sum w d / sum w c with the sign-flip set), with
`trimmed_match` Trimmed Match on (w d, w c) per level (`trimmed_lift`), and on
a stratified design the lift per stratum weighted by its counterfactual
response, with the national lift and its interval (`strata_lift`). Lift needs
no spend, so `trimmed_match` no longer requires `spend_col`, only `post_col`.

The national interval combines the strata's own intervals: se_r = (hi_r - lo_r) /
(2 c_r), se = sqrt(sum_r s_r^2 se_r^2), Student t with the Welch-Satterthwaite
degrees of freedom over df_r = n_r - 2 m_r - 1. It was chosen by simulation.
- Data: three regions of K pairs (K = 6 or 12). Pair k has spend difference
  X_k ~ U(1, 9) + N(0, 0.3^2), a noise scale a_k ~ U(0.5, 2), a draw e_k
  (N(0, 1) or t with 3 df) and a fair coin c_k, with
  Y_k = theta_r X_k + 3 c_k a_k e_k. The returns are (2, 2, 2) or (1, 2, 4).
  Optionally one pair gets Y_k += 80 c_k. The truth is
  sum theta_r X_r / sum X_r given X. Nominal level 0.90, the paper's interval
  per region, trim chosen from the data up to 0.25.
- Candidates built on the regions' own intervals: 2,000 repetitions per
  scenario, seed 1000 plus the scenario's index.

  | Pairs per region | Welch-Satterthwaite | Smallest df | Box of the bounds | Trim fixed at 0.25 |
  | --- | --- | --- | --- | --- |
  | 6 | 0.93-0.96 (width 0.71-1.05) | 0.97-0.99 (0.87-1.27) | 0.99-1.00 (1.34-1.91) | 0.96-0.98 (0.93-1.25) |
  | 12 | 0.87-0.90 (0.40-0.52) | 0.92-0.94 (0.45-0.58) | 0.99 (0.73-0.93) | 0.93-0.95 (0.49-0.60) |

  The box is the spend-weighted sum of the bounds. At 6 pairs, 8-9% of the
  repetitions had a region whose interval reached infinity. The national
  interval is then the whole line, and the coverage above is over the other
  repetitions.
- The regions' own intervals, 600 repetitions: 0.86-0.90 with the trim rate
  chosen from the data, and 0.90-0.92 with it fixed at 0.25. Welch-Satterthwaite
  passes the regions' coverage through. Its shortfall at 12 pairs is that of the
  data-driven trim choice, which every level's interval shares.
- Set aside, 300 repetitions with 100 bootstrap draws:
  - a normal interval on google/trimmed_match's standard errors (0.73-0.82,
    0.78-0.86 with a t quantile);
  - a bootstrap of pairs within regions, percentile interval. It covered
    0.88-0.95, but with the outlier it was 2.6-2.7 wide against 0.6-0.7. A
    resampled outlier is drawn more often than the trim removes it, in regions
    of 6 pairs.
  - The pooled fit covered 0.86-0.89 at one common return, and was about twice
    as wide when the returns differed.
- Sources, read on 2026-12-06 (SOURCES.md: wang2024hajek, chen2022trimmed and
  the phase 6b readings). No paper read gives an interval for a spend-weighted
  sum of trimmed estimates across strata, so the interval is mlsynth's
  construction, and each piece's footing is:
  - the variance summed over strata with squared shares: independent coins per
    stratum, shares held fixed (conditional on the delivered spend, which Chen
    and Au do not hold fixed: Table 1, p. 6). Wang and Hansen (arXiv
    2406.10473v4, section 4.2, eq. (12), Theorem 2) aggregate a stratified ratio
    estimator's variance the same way;
  - se_r read off the inverted interval: no source. Wang and Hansen (section
    4.3) find that a Wald interval with its variance at the estimate
    under-covers with few clusters and invert a test with the variance under
    the null, which is what Chen and Au's interval does per stratum;
  - the Welch-Satterthwaite degrees of freedom: no source read; given by
    formula, not cited.
  - The two candidates the readings offer were already measured above: a
    common return by inverting one stratified test (Mehrotra, Lu and Li 2010,
    section 5, pp. 128-129, for the case without interaction; the pooled fit
    here), and a
    bootstrap (Athey et al. 2023 use the m-out-of-n bootstrap at n = 20,000;
    regions here have 6 to 12 pairs).

### Phase 7: benchmarks and docs (separate workstream)

- Done (2026-12-06): `benchmarks/cases/pangeo_trimmed_match_estimator.py`,
  cross-validation of `fit_trimmed_match(..., rule="reference")` against
  google/trimmed_match's `TrimmedMatch(...).Report(...)` at commit
  0be855234ee3a589eaddc8b945e2a0d924ad8791, run live through
  `benchmarks/reference/trimmed_match/run.sh estimate.py`, which prints each
  case's per-pair differences and the reference's report as JSON; the case skips
  when the environment is absent. The environment is the one the pairs case
  already builds (`install.sh`): Python 3.11 with numpy 1.26.4, pandas 1.5.3 and
  scipy 1.11.4, the C++ core compiled with the system compiler and two stand-in
  headers in place of Bazel, and the package's own 156 tests passing. Ten cases:
  the README example; `example_data_for_post_analysis.csv` through the
  post-analysis colab's steps and windows (test period, test and cooldown, a
  fixed trim rate of 0.10 at confidence 0.90, and a maximum trim rate of 0.40,
  past the core's cap of 0.30); and `simulation_script.py` at seeds 0 to 4, A/A
  tests with near-zero spend differences. On all ten the trim rate, the trimmed
  pairs and the trim-rate grid are the same, and estimates and intervals agree to
  4e-11 relative (the README example, whose tied spends the reference perturbs by
  2^-40) and to 1e-15 elsewhere. Perturbing each of the reference rule's
  constants (slack, cap, fallback multiplier, extreme width) fails the case. Page:
  `docs/replications/pangeo_trimmed_match_estimator.rst`.
- Done (2026-12-07): `benchmarks/cases/pangeo_power.py`, a design calibration
  (Path C) on `example_data_for_design.csv` summed to 52 weeks, PANGEO pairs (87)
  designed before each cut-off and a four-week test window, budget 300000. Checked:
  the algebra through the library (eight coin seeds, heavy-up and go-dark, theta
  = 2: the spend contrast equals B g / X to 3e-16, the iROAS error equals
  sum w d / C to 9e-15 of the spread), and the predicted spread against the exact
  spread over the coins on fifteen rolling windows (cut-offs 20 to 48), pooled
  ratio 1.226 (1.296 before the first follow-up below), checked in [2/3, 3/2];
  without the serial-correlation correction it would be 2.32.
  Recorded, no tolerance (`reference_table()`, live through
  `benchmarks/reference/trimmed_match/run.sh power.py`): the reference's
  `report_candidate_designs` / `MatchedPairsRMSE` on PANGEO's pairs and the
  package's example pairs, go-dark and heavy-up, budgets 300000 and 125000, 200
  simulations, trimmed (0.10) and untrimmed. Eq. (3) on levels matches the
  untrimmed RMSE to 1.5%; trimming accounts for the gap between the packages (on
  PANGEO's pairs 0.135 trimmed against 2.209 untrimmed, three pairs carrying
  99.5% of sum D^2), and Trimmed Match on PANGEO's DiD contrasts gives 0.128.
  Two follow-ups for the library, each its own branch: the minimum detectable
  iROAS borrowed the ATT's noise model while the ratio's contrast is plain DiD
  (pooled 1.30 against 1.23 here, single windows up to 2.5x apart), done on
  `claude/pangeo-iroas-ratio-noise` (phase 5's Built note); and Trimmed Match
  power has no closed form, done by simulation on
  `claude/pangeo-trimmed-power-sim` (phase 5's Built note). Page:
  `docs/replications/pangeo_power.rst`.
- Done (2026-12-07): `benchmarks/cases/pangeo_vs_tmd.py`, cross-validation on
  `example_data_for_design.csv` (174 geos), every design scored by the
  reference's own `report_candidate_designs` / `MatchedPairsRMSE`, run live
  through `benchmarks/reference/trimmed_match/run.sh holdout.py` (HOLD_BACK,
  budget 300000, iROAS 0, 200 simulations, maximum trim 0.10), on six four-week
  windows held out from both packages (cut-offs at weeks 28 to 48; the last is
  the colab's evaluation window). Designs: the colab's cross-validated choice
  (41 to 84 of 87 pairs) and its full pairing; PANGEO's pairs at the defaults,
  live; PANGEO's supergeos (`max_supergeo_size=2`) from the certified search at
  the defaults over 37,767,976 groups, pinned with their certificates in
  `benchmarks/reference/pangeo_vs_tmd/certified_designs.json` and checked
  without the search (cover, cost rescored to 1.1e-15, bounds, gap identity; 51
  to 66 minutes a window, certified gaps 13.4% to 25.4%). A two-geo half is summed into
  one unit. Two measures: levels (the reference's) and difference-in-differences
  (each unit's response less its pre-window mean). Pooled RMSE, levels / DiD:
  colab's choice 0.118 / 0.114, PANGEO pairs 0.149 / 0.151, full pairing
  0.324 / 0.311, supergeos 2.886 / 0.501. PANGEO's pairs win on the colab's own
  cost-adjusted criterion (0.874 and 0.915 of its choice). The supergeos cost
  0.093 to 0.122 of the pairs in-sample and lose held out: under levels their halves'
  pre-test level gap, which `ss_res` does not see, is most of the contrast
  (correlation at least 0.88); under DiD the untrimmed spreads are close (1.05
  times the pairs') and the loss is trimming, which can drop 8 of 87 pairs but
  4 of 44 groups (the 8 largest pair contrasts carry at least 99.5% of
  sum D^2, the 4 largest supergeo contrasts as little as 83%). The first draft
  used stratified Q = 2 designs (`certify_past_column_limit=False`) as a
  proxy: pooled 2.417 / 0.666, the same mechanisms. Page:
  `docs/replications/pangeo_vs_tmd.rst`.
- The datasets are Apache 2.0 and are read from the pinned clone at run time,
  with the commit recorded in the provenance.
- Done (2026-12-07): `benchmarks/cases/pangeo_certificate.py`, cross-validation
  of the exact search's proofs and certified gaps on GeoLift's pre-test panel
  (`basedata/geolift_market_data.csv`, 40 cities, a 63-day estimation window),
  the first n cities alphabetically, against two references written in the case
  that share no code with PANGEO, each scoring every group itself (two passes
  over centred rows): enumeration by dynamic programming over subsets (12
  cities, Q = 2 and 3) and the exact-cover program through `scipy.optimize.milp`
  (HiGHS) at a relative gap of 0, costs scaled by a power of two (Q = 1 on 40
  cities and on 39 with one left out, Q = 2 on 30, and Q = 2 on 40 pinned at
  37,694,640.45238095 after 109 s and 117 s, re-derived by `--slow`). At the
  defaults every arm is proved, every optimum agrees to 4.4e-16 relative, every
  design is the reference's (both leave Salt Lake City out of 39), and each
  pair's reported cost and returned halves cost the group's best split to
  6.7e-16. Two early stops (`search_node_limit=1`, `certify_node_limit=1`,
  `popmusic_node_limit=0`) return gaps that hold: on 30 cities the optimum,
  certified within 0.43%; on 40 a design 5.5% above the optimum, certified within
  6.22%, its bound 1.05% below the optimum. PANGEO proves the 40-city Q = 2 arm
  in 1.2 s (201,993 nodes) against HiGHS's 117 s, and the case runs in about
  20 s. Found on the way: the description of `search_node_limit` says it caps the
  start design's search, which keeps its own cap (`cover.START_NODE_LIMIT`,
  200,000 nodes; the 40-city early stop places 200,004); the fix to the
  description is its own branch. Page: `docs/replications/pangeo_certificate.rst`.
- `docs/replications/` pages for each, and the PANGEO docs page's Verification
  pointer, solver section and power-analysis section.
- The supergeo paper's results (Chen et al. 2023, Tables 1 to 3) inject synthetic
  effects into two private advertising datasets of the 210 US DMAs, so neither
  path A nor path B applies; the Trimmed Match case is cross-validation.

### Phase 8: designs that survive losing markets (measured 2026-12-06; closed as a note)

A design is fixed before the test, and markets can be lost during it: a data
outage, contamination from a national campaign, a market withdrawn by its owner.
A two-stage model of this chooses a design now, repairs it once the lost markets
are known by a stated rule, and chooses the first-stage design against the worst
repaired outcome over a set of scenarios, here every single market and every
pair. Two repair rules fit geo designs: keep only part of the design, so every
group holding a lost market is dropped; or re-form the affected groups, moving
at most k markets.

The objective decides whether the problem exists. Under supergeo_total a
dropped group removes its term from the sum, so losing markets lowers the cost
and the robust problem is trivial. It binds only under an objective that
charges for lost markets, such as the variance of the estimator (phase 5),
which the measurement uses.

Source. The model's terms come from Büsing's dissertation on recoverable
robustness (TU Berlin). An earlier version of this entry gave its chapters and
sections for each rule and for a recoverable robust knapsack's cover
inequalities. The dissertation could not be read: no open copy was found, and
the book edition is out of print. Those locations are not cited, and the
failed check is in SOURCES.md (`busing_recoverable`).

Measured (`lost_markets.py`; results in `lost_markets_results/`, run from a
`git archive` of the committed module, one thread per library):
- Studies: aa_study's first 20 GeoLift and 20 Walmart studies, 32 markets each
  at a seeded window (TD = 60, TP = 14 and TD = 52, TP = 13).
- Designs: PANGEO's exact design on the design window at Q = 2, all 40 proved,
  each of 8 groups of 2 against 2.
- Scenarios: every single market (32) and every pair (496) lost.
- Measure: the program MDE of the repaired design over the whole design's, by
  power.py's closed form. Weights are market counts. sigma^2 is held out (the TP
  periods after the design window) or in sample. rho is pooled once on the whole
  design and held fixed.

Three repairs:
- drop: every group holding a lost market is dropped;
- kept: the lost markets leave their groups, and a group with an empty half is
  dropped;
- chosen: per affected group, drop it or keep the rest, whichever combination
  has the least in-sample MDE. The choice reads only the design window, so it
  can be made once the markets are lost.

In the table, "worst" is a study's worst scenario and "median" its median
scenario. Each cell is the median across the 20 studies, with quartiles and
the maximum.

| repair | lost | GeoLift worst | GeoLift median | Walmart worst | Walmart median |
| --- | --- | --- | --- | --- | --- |
| drop | one | 1.132 [1.123, 1.145] max 1.177 | 1.086 | 1.166 [1.148, 1.179] max 1.197 | 1.082 |
| drop | two | 1.285 [1.263, 1.322] max 1.374 | 1.150 | 1.357 [1.316, 1.403] max 1.456 | 1.154 |
| kept | one | 1.807 [1.682, 2.067] max 2.731 | 1.047 | 1.277 [1.210, 1.459] max 1.902 | 1.036 |
| kept | two | 1.995 [1.896, 2.264] max 2.900 | 1.112 | 1.416 [1.348, 1.624] max 2.556 | 1.081 |
| chosen | one | 1.145 [1.124, 1.203] max 1.319 | 1.038 | 1.174 [1.154, 1.188] max 1.397 | 1.056 |
| chosen | two | 1.323 [1.294, 1.383] max 1.572 | 1.090 | 1.363 [1.330, 1.412] max 1.602 | 1.110 |

Base MDE:
- GeoLift: 3.49% [3.00, 4.23] held out, 2.50% in sample.
- Walmart: 2.66% [1.95, 4.00] held out, 1.69% in sample.

In sample, the worst drop is 1.111 (one market) and 1.229 (two) on GeoLift, and
1.130 and 1.280 on Walmart.

1. Under drop, a lost market costs its whole group: 4 of the 32 markets. The
   worst single loss raises the MDE by 13 to 17% (at most 20%). The worst pair
   always sits in two groups, 8 markets, and raises it by 28 to 36% (at most
   46%).
2. The floor. Take a design of K groups with equal weights and equal levels.
   Its variance is a sum over the groups, so the squared ratio averaged over
   which group is dropped is K / (K - 1), and over which two groups are
   dropped it is K / (K - 2). The worst scenario is at least the average, so
   it is at least sqrt(8/7) = 1.069 for one group and sqrt(8/6) = 1.155 for
   two. The groups here have equal weights, and their levels differ, so the
   floor is a reference, not a bound.
3. What a robust design can buy. A first-stage design chosen against the worst
   loss can at most bring the worst scenario down to the floor:
   - one market, from 1.13 to 1.17 down to 1.07, 6 to 10 points of MDE;
   - two markets, from 1.28 to 1.36 down to 1.15, 13 to 20 points.

   It would pay for this in the base design's balance. The median scenario
   already sits near the floor (1.08 to 1.09 against 1.069 for one market,
   1.15 against 1.155 for two), so the gain is in the worst scenario only.
4. Keeping the rest of a group is better in the typical scenario (medians
   1.047 and 1.036 for one market) and far worse in the worst one (GeoLift
   1.81, at most 2.73). A 2-against-2 group that loses a market becomes a
   1-against-2 group whose halves were never matched as such.
5. The per-group choice keeps the typical scenario near keeping the rest
   (1.038 and 1.056 for one market, against 1.047 and 1.036). Its worst is
   close to drop's (1.145 against 1.132, and 1.174 against 1.166). Its held-out
   worst can exceed drop's (GeoLift at most 1.32 against 1.18), because a kept
   rest that is balanced in sample is not always balanced after the design
   window.

Decision: closed as a note. A robust first stage can recover at most the
excess over the floor, in the worst scenario alone, and the measured excess
does not justify a design phase. The repair rule matters more than the design:
dropping the group bounds the worst case, and the per-group choice improves the
typical one. Repair at analysis time is outside this phase. What PANGEO's
analysis does with a design whose market has left the panel was not examined
here.

Limits:
- 32 markets at Q = 2, two public panels and their seeded windows;
- the closed-form MDE with rho held fixed, not a simulated test;
- the scenario sets stop at pairs.

Trimmed Match is a different mechanism: its estimator trims the pairs with
extreme effects after the test, and its design's pair exclusion chooses how many
pairs to keep. Neither repairs a design after a market is lost.

### Phase 9: the supergeo paper's future work (added 2026-12-20)

Chen, Doudchenko, Jiang, Stein and Ying list three extensions in their section 5,
"Future work" (arXiv:2301.12044v1, 28 January 2023, pp. 18-19). Each is recorded
here with what PANGEO has today and what it would take. Status on 2026-12-27:
item 1 is built for groups of three; item 2's distance term is built and its
aggregation rule is open; item 3's threshold on flows is built and its soft
term is measured, not built. Items 1 and 3 were first measured on 2026-12-21
(below each), and the derivations below are this roadmap's, not the paper's.

1. A smaller treated share. In their words: "Running experiments on half of the
   entire population is expensive. If the treatment fraction could be reduced,
   the cost savings would often surpass the potential loss in statistical power.
   This can be achieved, for example, by constructing supergeo triplets,
   quadruplets, etc. and assigning only one supergeo in each group to treatment."
   (pp. 18-19)

   Before the build every PANGEO group had two halves and one fair coin, so every market is
   treated with probability 1/2. `budget_cap` and `budget_floor` bound the spend
   the treated halves cut, and a cap below half an arm's spend raises;
   `max_pair_spend_gap` keeps a group's halves near equal in spend. Nothing lowers
   the treated share below a half.

   The extension: a group of r parts, one of them treated, chosen uniformly. With
   a_1, ..., a_r the parts' centred mean paths and a-bar their mean, choosing part
   j gives the treated-minus-control difference
   a_j - (1/(r-1)) sum_{i != j} a_i = (r/(r-1)) (a_j - a-bar). Its mean over the r
   choices is zero, and its second moment is
   r/(r-1)^2 sum_j ||a_j - a-bar||^2, which for r = 2 is ||a_1 - a_2||^2, the pair
   cost PANGEO uses now. The design variance stays a sum over groups, so the
   exact-cover program, its Lagrangian bound, the odd-set cuts and the certificate
   carry over. What changes:
   - scoring: a group of m markets has S(m, r) partitions into r parts (Stirling
     numbers of the second kind) in place of 2^(m-1) - 1 splits, and groups grow
     to r times the part cap;
   - inference: the randomization test permutes the treated part within each
     group, r^K assignments in place of 2^K, and the sign-flip test of phase 5f
     needs its r-part form;
   - power and the estimate: the treated side of a group is 1/r of it, so the MDE
     and the program ATT's weights change; the open question on weights for
     halves of unequal size (under "Later" below) applies to every group;
   - the claim that the saving outweighs the power lost is the authors'. A
     measurement would set the MDE at r = 2, 3 and 4 against the spend the go-dark
     cuts, on phase 5's Monte Carlo.

   Measured (2026-12-21), not built. Panels:
   `make_seasonal_sales_panel(units_per_arm=60, arms=("A",), T=60, seed=s,
   factor=f)` for f in "rw" and "ar1" and s = 0 to 19, the design on the 42
   pretest weeks and two statistics on weeks 42 to 59: the post mean, and the
   post mean minus the pretest mean. Every r-set of the 60 markets is a column
   (1,770 at r = 2, 34,220 at r = 3, 487,635 at r = 4), costed as above from
   paths centred within the set. The root LP is HiGHS's (scipy `linprog`), its
   rigorous bound `columns.lagrangian_bound`, and the cover `vtree.search` from
   a greedy start. All 120 solves were proved optimal on one thread: at r = 3
   the LP took 0.14 s (median) and the tree at most 1.1 s, at r = 4 the LP took
   3.3 s and the tree at most 14.8 s. Each design's variance is exact over its
   r^K assignments: (1/K^2) sum_k r/(r-1)^2 sum_{j in k} (s_j - s-bar_k)^2 for
   the statistic s.

   With noise alone (independent, variance sigma^2), a random partition into
   r-sets has expected variance r^2 sigma^2 / ((r - 1) n): +12.5% at r = 3 and
   +33% at r = 4 against pairs. The optimal designs lose more, because three or
   four markets match less closely than two. Medians over the 20 panels of each
   family, of a design's variance over the pair design's on the same panel:

   | statistic | r | random walk | AR(1) | noise alone |
   | --- | --- | --- | --- | --- |
   | post mean | 3 | 1.45 | 1.17 | 1.125 |
   | post minus pre | 3 | 1.36 | 1.20 | 1.125 |
   | post mean | 4 | 2.12 | 1.62 | 1.333 |
   | post minus pre | 4 | 1.84 | 1.48 | 1.333 |

   Pairs had the lower post-mean variance on 19 of 20 random-walk panels and 14
   of 20 AR(1) panels at r = 3, and on all 40 at r = 4.

   At an equal treated count, the comparison is with a pair design that drops a
   third of the markets: the 20 disjoint pairs of least total cost among the 60
   (a packing, scipy's `milp` at zero gap) against the triplet cover, both
   treating 20 markets. Scaled by the squared mean level of the markets each
   covers, the triplets' post-mean variance was 2.34 times the packing's on the
   random-walk panels (lower on none of 20) and 1.38 times on the AR(1) panels
   (lower on 3). The dropped markets are not the large ones: their mean level is
   1.03 times the kept markets' (median; range 0.80 to 1.30). They are the
   markets whose paths match no other. The packing estimates the effect on the
   40 markets it keeps, the trade `exclude_pairs` already makes.

   So triplets serve one case: the effect is wanted on every market of the arm
   and at most a third may be treated. There they cost 17% to 45% more variance
   than pairs on the same markets (r = 3, post mean, the two panel families),
   for a third less treated spend.

   Built for r = 3 (2026-12-27, `supergeos_per_group=3`). The measurements above
   hold one market in each part, and on them the item was closed as measured on
   2026-12-25. It was reopened for parts of up to two markets, where a treated
   supergeo of two can be compared with four other markets. `triplets.py` holds
   the search, `one_of_three.py` the lottery, `triplet_design.py` the designs of
   the arms; `effects.py` and `power.py` hold the test and the detectable effect.
   Parts of three or more, groups of four, and the options written for pairs
   (strata, covariates, borders, budgets, excluded pairs) are not built.

   Measured with the library (`one_of_three.py`, `one_of_three_results/`): 60
   markets, 42 design weeks, 18 test weeks, seeds 0 to 9 of each factor, a floor
   of one group for every five markets at Q = 2, the standard error of the
   average effect exact over the lottery. Medians, in percent of the mean level:

   | groups | Q | treated spend | random walk | AR(1) | proved |
   | --- | --- | --- | --- | --- | --- |
   | pairs | 1 | 0.50 | 1.56 | 0.98 | 20 of 20 |
   | pairs | 2 | 0.50 | 0.94 | 0.85 | 20 of 20 |
   | three | 1 | 0.33 | 2.09 | 1.18 | 20 of 20 |
   | three | 2 | 0.33 | 1.04 | 1.07 | 6 of 20 |

   Panel by panel at Q = 2 the ratio of three to two has median 1.10 (random
   walk) and 1.23 (AR(1)), and three had the lower error on 3 of the 20 panels.
   Against pairs of single markets three at Q = 2 has median 0.67 and 1.07, and
   the lower error on 13 of 20. The gaps of the 14 designs that were not proved
   optimal are 2.1% to 12.2% of the cost. The last row was run again on
   2026-12-28 with neighbourhoods of up to 48 markets: 17 designs kept their
   error and three lowered it by 6, 10 and 15%.

   The search. At Q = 1 every arm of 30 to 120 markets was proved in at most 2.7
   s. At Q = 2 with that floor, 52 weeks and one core, six arms of each size
   (2026-12-28, one process alone on the machine): every arm of 30, 36, 42 and 48
   markets is proved, in at most 0.2, 0.4, 2.7 and 9.8 s; three of six arms of 60
   are proved in 9 to 15 s and the others end with gaps of 4.5 to 17.3%; arms of
   90 end in 25 to 36 s with gaps of 19 to 28%, and arms of 120 in 26 to 49 s
   with gaps of 26 to 38%.

   The gap, split (2026-12-28). On 21 arms of 36 to 54 markets whose optimum is
   proved, the root's bound is 9 to 20% below the optimum with no trend by size.
   The neighbourhood stage's design was the optimum at 36 markets, 0 to 7% above
   it at 42, 2 to 12% at 48 and 7 to 17% at 54: it started to miss where the arm
   outgrew the largest neighbourhood, 36 markets. On finished designs of 60, 90
   and 120 markets every neighbourhood of 24 or 36 markets was at its optimum, so
   600 idle draws in place of 150, other starts and neighbourhoods of 42 found
   nothing, and neighbourhoods of 48 did. The stage now designs 24, 36 and 48 at
   once and ends a pass when every group has led a draw in vain. On 54 panels of
   60 to 120 markets its designs are 3.7% cheaper on average (standard error 0.6;
   cheaper on 42, dearer on 7, at worst 10.9%) in the same time. Passes of 36, 48
   and 60 gave 9.5% on 18 panels for 2.8 times the stage's time and are not built.
   What is left is mostly the bound, which the final search raises by 2 to 8%
   before its work limit.

2. More matching variables. In their words: "The current MIP formulation can be
   extended to include additional matching variables such as: socio-demographic
   characteristics, distance between geos, etc. Geo aggregation will need to be
   adjusted accordingly." (p. 19)

   Built: `covariates`, with `covariate_weights` and `standardize_covariates`,
   adds to each group's cost the weighted squared standardized difference of its
   halves' covariate means, and phase 5c chooses covariates by permutation. Open:
   - aggregation: a half's covariate is the mean of its markets' values for every
     covariate. Counts (population, households) aggregate by sum and rates
     (median income, share over 65) by a population-weighted mean, so the rule
     would be set per covariate;
   - distance between geos belongs to a pair of markets, not to one market, so it
     does not enter as a covariate. A term on the distance between a group's
     halves, or within each half, is a sum over groups and carries over as the
     border rule does; a cap on it restricts which splits are admitted.

   Built (2026-12-25, jgreathouse9/mlsynth#1432): the distance between a
   group's halves, as a term of its cost. The second bullet above is wrong in
   one case: with a point per market, the squared distance between the halves'
   mean points is a covariate penalty. `coordinates` names a latitude and a
   longitude column (degrees), each market becomes the unit vector
   u = (cos lat cos lon, cos lat sin lon, sin lat), and a group with halves A
   and B pays

       distance_weight * ||ubar_A - ubar_B||^2 / s_d^2

   beside its trajectory cost, with ubar a half's (weighted) mean point and s_d
   the root mean square distance of the panel's markets from their centroid.
   That is the covariate term on three columns with one scale and one weight,
   so the scorer, the exact path and its certificate are unchanged; with a
   positive weight the scorer's skip and cap rules and the totals closed form
   are off, as with any covariate, and at weight 0 nothing is appended. The
   default is 0: the coordinates then only add `centroid_distance_km` to each
   pair and `mean_centroid_distance_km` to the metadata.

   Why the square. Let a shock be linear across the map in a period,
   eta_t(u) = a_t + g_t'u, with the gradient g_t of mean zero and covariance
   sigma_g^2 I. The gap of a group then carries g_t'(ubar_A - ubar_B), of
   variance sigma_g^2 ||ubar_A - ubar_B||^2, and over T_E estimation periods
   the cost rises by T_E sigma_g^2 ||ubar_A - ubar_B||^2 in expectation. The
   weight that prices the shock is therefore T_E sigma_g^2 s_d^2. The
   trajectory cost already holds the shock's in-window part, so the term adds
   what the window does not show: a shock that starts or grows after it.

   Measured on known truth before the default was set
   (`distance_term.py`, `distance_term_results/`). Markets: the continental
   DMAs of `basedata/markets/dma_metadata.csv`, a random subset a draw.
   Outcome: y_it = 100 + N(0, 5^2)_i + lam_i f_t + gamma_t W_it + e_it, with f
   an AR(1) factor (0.8), lam_i ~ N(1, 0.5^2), e standard normal, and W_it the
   market's observed weekly temperature anomaly (week-of-year mean removed,
   pooled sd 1) from `dma_weather_weekly.parquet`, a real spatial field.
   gamma_t is gamma_pre in the design window and gamma_post in the 8 test
   weeks. The figure is the root mean square, over draws, of the design's A/A
   error (mean over groups of the change in the halves' gap from the window to
   the test) over the plain design's; the weight is k times the plain design's
   mean pair cost.

   | world (window weeks, gamma_pre, gamma_post) | pairs, 40 markets, 300 draws: k = 0.03, 0.1, 0.3, 1, 3 | groups of two, 24 markets, 150 draws |
   | --- | --- | --- |
   | no regional shock (52, 0, 0) | 0.999 1.012 1.032 1.108 1.203 | 0.973 1.006 1.002 0.990 1.003 |
   | the same shock before and after (52, 1, 1) | 0.991 0.990 1.008 1.038 1.099 | 0.994 0.986 0.957 0.944 0.926 |
   | a shock that starts with the test (52, 0, 1) | 0.982 0.963 0.941 0.964 1.022 | 0.939 0.933 0.924 0.917 0.892 |
   | a short window (12, 1, 1) | 0.993 0.972 0.965 0.957 0.954 | 1.011 1.012 1.027 0.996 0.980 |
   | a shock that doubles (52, 1, 2) | 0.974 0.958 0.953 0.949 0.974 | 0.996 0.974 0.946 0.908 0.892 |

   Mean distance between halves, pairs, third world: 1,590 km plain, then
   1,350, 1,016, 746, 537 and 426 km. For pairs, a weight of 0.1 to 0.3 mean
   pair costs costs 1 to 3% where there is no regional shock and gains 3 to 6%
   where the shock is new, stronger or the window short; past one pair cost
   the loss with no shock reaches 11 to 20%. For groups of two the same
   weights gain 7 to 8% where the shock is new and 3 to 5% where it doubles,
   and show no gain in the short window (1.012 and 1.027, standard errors
   0.012 and 0.022). So the term is off by default and the docs give that
   starting weight, read from a first fit as
   `total_gap_variance / len(pairs)`.

   The first and the square-root power of the distance were tried in the
   same harness (the energy distance of the halves under
   Gamma_ij = (d_ij / s_d)^alpha, entered as covariates by classical scaling).
   At their best weights the pairs' third world gave 0.939 (alpha = 1) and
   0.949 (alpha = 0.5) against 0.941 for the square. For groups of two in the
   same world they gave 0.874 and 0.864 (alpha = 1, k = 1 and 3) and 0.913 and
   0.860 (alpha = 0.5) against the square's 0.917 and 0.892, with standard
   errors of 0.025, so within two standard errors. The square, which needs
   three columns and no eigendecomposition, was kept. The observed field
   supports a power near one at short range: the variance of the difference of
   two markets' temperature anomalies grows with a log-log slope of 0.93 to
   1.03 below 1,500 km, and rainfall's with 0.4, flat past 1,000 km
   (`python distance_term.py variogram`, `distance_term_results/variogram.txt`).
   A lower power on groups is the open measurement if the term is revisited.

   Open: the aggregation rule of the first bullet, and a weight stated as a
   multiple of the plain design's mean pair cost, which needs two fits.

3. Proximity and travel. In their words: "The current design does not explicitly
   account for proximity of the regions, or travel patterns introducing
   additional interference/contamination. These considerations can be taken
   into account when constructing supergeos." (p. 19)

   Built: `adjacency` (border lengths) with `separate_halves` keeps two markets
   that share a border out of opposite halves of one group, and every arm
   reports `border_share`, the share of its border between a treated and a
   control market. Open:
   - borders between groups: `separate_halves` rules only within a group. A
     treated market can border a control market of another group, since the
     groups' coins are independent;
   - travel: commuting or shopping flows between markets, a weighted matrix in
     place of border lengths.

   Both fit the exact path. Let b_uv be the border (or the flow) between markets
   u and v, and give each group an independent fair coin. Two markets are always
   on opposite sides when they lie in opposite halves of one group, never when
   they share a half, and with probability 1/2 when they lie in different groups.
   The expected treated-control border of a design is then

       (1/2) B + (1/2) sum_k (B_k^opp - B_k^same),

   with B the arm's total border, and B_k^opp and B_k^same the border between and
   within the halves of group k. The first term does not depend on the design, so
   the expected contamination is a sum over groups and enters the cost as a
   weighted term, as covariates do; `separate_halves` is the hard form of its
   B_k^opp part. A flow matrix in place of border lengths gives the same form.
   Phase 5f's randomization test assumes no spillover between markets
   (Ritzwoller et al., Remark 5.1); a design that lowers the expected border
   makes a violation smaller and does not remove the assumption.

   Measured (2026-12-21), not built. Commuting flows: the Census Bureau's
   county-to-county flows from the 2011-2015 ACS five-year file, table 1,
   https://www2.census.gov/programs-surveys/demo/tables/metro-micro/2015/commuting-flows-2015/table1.xlsx
   (135,760 county pairs, 143.5 million workers), mapped to DMAs by a list of
   the counties in each 2016 Nielsen DMA, GitHub gist
   soodoku/f0f92abcf48218993d28db61a7377e5f, revision 828b8e9b. The list was
   corrected where it misspells Albemarle County, VA and Northampton County, NC,
   uses the names Dade County, FL, Suffolk County, VA and Jeff Davis County, MS
   for Miami-Dade, the city of Suffolk and Jefferson Davis, drops a comma
   (JACKSON, MS), writes a colon for a semicolon (OMAHA, NE), lists the South
   Dakota counties of SIOUX FALLS under Nebraska, and omits Warren County, MS
   (JACKSON, MS) and Northampton County, VA (NORFOLK). Two counties it gives two
   DMAs are split evenly. After that, 0.11% of workers live or work in a county
   the list lacks, nearly all in Alaska, and 4.65% of the nation's workers work
   in another DMA. Neither file is committed.

   Region: the 120 Census South and Midwest DMAs with the most TV homes, with
   202 borders among them in `basedata/markets/dma_adjacency.csv` and 81.9
   million resident workers, 4.02% of whom work in another of the 120. Weekly
   sales are simulated on each DMA's observed weather (one GHCN-Daily station a
   DMA; T the week's mean daily maximum in F, R its rainy days):

       log y_it = a_i + b_i max(0, T_it - 60) / 10 + g R_it
                  + l1_i F1_t + l2_i F2_t + D_div(i),t + e_it,

   with a_i = log 50 + 0.25 z_i + 0.012 (C_i - 75), C_i the DMA's 2000-2011
   mean daily maximum, b_i = 0.45 exp(0.15 u_i), g = -0.03, l1_i ~ N(1, 0.2^2),
   l2_i ~ N(0, 0.5^2), F1 and F2 national random walks with steps of sd 0.01, D
   a random walk per census division with steps of sd 0.008, and e AR(1) with
   rho 0.4 and innovations of sd 0.06 (median H / H_i)^(1/2) clipped to [0.03,
   0.15], H the DMA's TV homes; one world, numpy `default_rng(1000)`, weeks from
   2012. Each summer from 2013 to 2024 the design window is the 52 weeks before
   the first Sunday of June and the test the 13 weeks from it. The A/A error is
   sqrt(sum_g w_g^2 d_g^2) over the mean test sales, with w_g a group's share of
   the markets and d_g its halves' mean gap over the test minus that over the
   same 13 weeks a year earlier. Designs: Q = 2, `columns.solve_exact` with the
   estimator's default budgets, on all 120 markets and within each census
   division (5 cells). Means over the 12 summers, as shares of the borders and
   of the commuters among the 120:

   | design | across halves | within halves | expected T-C, borders | expected T-C, commuters |
   | --- | --- | --- | --- | --- |
   | all 120 | 0.127 | 0.006 | 0.560 | 0.563 |
   | within divisions | 0.144 | 0.016 | 0.564 | 0.571 |
   | complete randomisation | | | 0.504 | 0.504 |

   Matching on trajectories pairs neighbours, which share weather and regional
   demand: about one border in eight lies between a group's halves, against one
   in a hundred or fewer within a half. Three other partitions (balanced k-means
   on climate normals, on weather co-movement and on the window's paths) gave
   0.550 to 0.572 for the borders and 0.556 to 0.580 for the commuters. In
   workers, 2.26% of the region's workers commute between a treated and a
   control DMA under the design on all 120, against 2.03% under complete
   randomisation.

   `separate_halves` (borders where the adjacency entry is positive), against the
   same design without it:

   | design | summers | window cost | A/A error | expected T-C, borders | expected T-C, commuters |
   | --- | --- | --- | --- | --- | --- |
   | within divisions | 12 | +30% (median; +20% to +50%) | x1.067 (geometric mean; lower in 6) | 0.495 | 0.510 |
   | all 120 | 2015, 2018, 2021, 2024 | +23% (median; +9% to +31%) | x1.04 (lower in 3) | 0.498 | 0.507 |

   On all 120 markets the separated solves were smaller: all four proved
   optimal in 38 to 184 s, against 191 to 286 s with three of four stopped at a
   certified gap (one thread; other jobs shared the machine). The A/A errors
   moved within their noise. Here, where neighbours match best, keeping them
   apart raises the in-window cost by 23% and 30% (medians) and takes the
   commuting exposure from 0.563 to 0.507 of its scale, about 0.2% of the
   region's workers. The soft term derived above would trade between the two.
   `border_share` accepts a commuting matrix as its weights today (symmetric,
   F + F'). `separate_halves` reads any positive entry as a border, so a flow
   matrix would keep almost every pair apart; a threshold on flows would come
   before that use.

   Built (2026-12-25, jgreathouse9/mlsynth#1430): the threshold on flows.
   `separate_threshold` on `PANGEOConfig` (0 by default) makes
   `separate_halves` keep apart the markets whose adjacency entry is above it,
   so a commuting matrix can be the adjacency: `border.kept_apart(W, threshold)`
   is the rule, and the metadata records `separate_threshold` and the number of
   `separated_pairs`. At the default every positive entry separates, as before.

   The soft term, measured on known truth (2026-12-25;
   `contamination_term.py`, `contamination_term_results/`), not built. The sum
   above has a non-negative form per group,

       h_k = (1/4) sum_{u in k} deg(u) + (1/2) (B_k^opp - B_k^same) >= (1/2) B_k^opp,

   deg(u) a market's total border, and sum_k h_k is the expected
   treated-control border. For pairs B_k^same is zero and the degrees sum to
   a constant, so the term is half the pair's own border: a design under it
   lies between the plain design and `separate_halves`, and at a large weight
   is the hard rule's. For larger groups the term also rewards neighbours in
   one half, which the hard rule cannot.

   Markets: a connected set grown along the borders of
   `basedata/markets/dma_adjacency.csv` from a random DMA. Outcome as in the
   distance study above (item 2), with gamma = 1 in the window and the test
   ("regional shock") or 0 ("none"), a window of 52 weeks and a test of 8.
   Treated markets gain tau, three times the plain design's A/A standard
   deviation, and a control market gains rho tau times the treated share of
   its bordering markets. Designs are exact (every group and split listed,
   the library's own branch and bound on the cover). The weight is k times
   the plain design's mean group cost per unit of border between halves. The
   figure is the root mean square error of the estimate against tau over the
   groups' coins (4,000 a design), over the plain design's; exposure is the
   mean treated share of a control market's bordering markets.

   | design | window cost | exposure | rho = 0 | 0.1 | 0.2 | 0.4 | 0.8 |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | pairs, 40 markets, regional shock, 200 draws: plain | 1 | 0.546 | 1 | 1 | 1 | 1 | 1 |
   | hard rule | 1.044 | 0.500 | 1.030 | 1.027 | 1.019 | 0.996 | 0.958 |
   | k = 0.03 | 1.000 | 0.540 | 0.995 | 0.995 | 0.994 | 0.993 | 0.991 |
   | k = 0.3 | 1.024 | 0.508 | 1.023 | 1.021 | 1.015 | 0.997 | 0.966 |
   | k = 1 and 3 | 1.044 | 0.500 | 1.031 | 1.028 | 1.020 | 0.996 | 0.958 |
   | groups of two, 40 markets, regional shock, 60 draws: plain | 1 | 0.547 | 1 | 1 | 1 | 1 | 1 |
   | hard rule | 1.058 | 0.495 | 1.029 | 1.025 | 1.017 | 0.992 | 0.951 |
   | k = 0.1 | 1.025 | 0.500 | 1.016 | 1.014 | 1.007 | 0.988 | 0.955 |
   | k = 0.3 | 1.164 | 0.437 | 1.078 | 1.072 | 1.055 | 1.004 | 0.916 |
   | k = 1 | 1.688 | 0.327 | 1.252 | 1.239 | 1.204 | 1.097 | 0.897 |
   | k = 3 | 1.961 | 0.299 | 1.293 | 1.279 | 1.241 | 1.122 | 0.899 |
   | groups of two, 40 markets, none, 60 draws: plain | 1 | 0.516 | 1 | 1 | 1 | 1 | 1 |
   | hard rule | 1.026 | 0.489 | 0.988 | 0.986 | 0.983 | 0.975 | 0.961 |
   | k = 0.3 | 1.191 | 0.387 | 1.022 | 1.015 | 0.998 | 0.950 | 0.863 |
   | k = 1 | 1.504 | 0.308 | 1.152 | 1.142 | 1.114 | 1.027 | 0.860 |

   Standard errors of the ratios are 0.01 for pairs and 0.02 to 0.05 for
   groups. Groups of two on 20 markets (200 draws) gave the same picture: at
   k = 1, 1.207 with no spillover and 0.840 at rho = 0.8 under the regional
   shock.

   For pairs the term adds nothing to the hard rule. For groups it takes the
   exposure from 0.55 to 0.30, which no rule on borders between halves does,
   at 50 to 96% more window cost and 14 to 29% more error with no spillover.
   It is ahead of the plain design only when rho tau reaches about 1.2 to 1.6
   A/A standard deviations: a control market fully surrounded by treated ones
   receiving 40% of an effect three standard deviations large is the
   break-even, and 80% of it gains 10 to 15%. Among the 120 DMAs above, 4% of
   workers work in another DMA, well under that. The weight that prices the
   bias is proportional to (rho tau)^2, the spillover rate and the effect,
   neither of which the pre-period shows, so the term would be a setting
   with no rule to set it. The build is a pairwise term in the scorer (the
   term is ||sum_A phi_u - sum_B phi_u||^2 for an embedding phi of the border
   graph, a difference of sums where the covariate term is one of means). Not
   built; the hard rule and its threshold stay the tools, for markets small
   enough that spillover is that strong.

Order: the three items are independent of each other and of phases 3c to 8.
Item 1 was the largest (it changes the scorer, the test and the power analysis
together, and needs phase 5f's inference first) and is closed. Items 2 and 3
added a term and a rule to a group's cost, which the exact path accepts as it
accepts covariates. What stays open is item 2's aggregation rule.

### Later: weighting, covariates and size (planned near the end of the roadmap)

Recorded from discussion, not designed or measured.

- The MDE-weighted objective, as an option. The program variance is
  sum_p w_p^2 sigma_p^2 [f(X, rho) + f(T0, rho)], with w_p the treated weight
  share, while the design sums pair costs unweighted. Weighting each group's
  cost by its squared treated weight makes the search minimise the in-sample
  MDE at every horizon at once, and the objective stays a sum over groups, so
  the exact path and its certificate carry over. Open question: a pair whose
  halves differ in size or population has a treated weight that depends on its
  coin, so the weight in the objective needs its expectation over the coin,
  and the total treated weight is random too. The default stays unweighted.
  Measured on 2026-12-25 with the weight of both halves, which no coin moves
  (the entry on steps 2 to 4 below): not built.
- The pair count searched in the automatic choice (2026-12-25; built,
  jgreathouse9/mlsynth#1423, step 1 of jgreathouse9/mlsynth#1394).
  `q_pair_search` on `PANGEOConfig`, off by default. With the group size chosen
  automatically, each size Q is also designed at rising floors on its pair
  count, every design is a row of `metadata["q_sweep"]`, and `q_selection`
  chooses among the rows by the rule it had. Two closed forms bound the floors.
  With one arm, the first floor of a size past pairs is the least pair count at
  which the sign-flip test can reject (6 at 5%). The last is
  min(n_min // 2, (n_max + 1 - Q) // 2), past which the cap Q cannot bind.
  Measured on 584 panels in twelve cells (five simulated families at 16 and
  at 24 markets, and store sales in logs and in levels at 16; the panels, the
  futures and the definition of a design's true MDE are in the pull request). The figure is the root mean square of the
  chosen design's true MDE over the plain sweep's under the same rule: under
  `mde_min` 0.685 to 1.055, below one in nine cells and above it in three
  (mostly noise at both sizes, twins at 16); under `pareto_1se` 0.743 to
  1.004, below one in nine and within 0.4% of one in three. Time against the
  plain sweep to Q = 6, one thread: 0.69 at 16 markets, 1.13 at 20 and 1.17 at
  24, so the option is off by default. The issue's steps 2 to 4 are the next
  entry: the squared-weight cost above at 40 markets and with unequal market
  weights (at 16 and 24 markets it moved the cost by 0.970 to 1.012 under the
  same search, mixed in sign); the reported MDE once the held-out window has
  chosen the design, which is then the least of several scores; and a rule
  that keeps the plain sweep's design where the search's gain is within noise.
- Steps 2 to 4 of jgreathouse9/mlsynth#1394, measured at 40 markets
  (2026-12-25; `mde_weights.py`, `mde_weights_results/`). Nothing is built
  from them.

  Panels: 40 markets, halves of at most two, 36 design weeks, a held-out
  window of 16 and an experiment of 4. Five simulated structures and store
  sales (`basedata/walmart_weekly_sales.csv`, 100 times the log), 40 panels
  each, under three market weightings: equal; log-normal weights (sd of the
  log 0.8) independent of the noise; and the same weights with a market's
  noise sd falling as weight^(-1/2) ("tied to size"; on the store panel the
  weight is the store's mean sales). Today's cost and the squared-weight
  cost (a group's cost times the square of its share of the market weight)
  are each solved exactly at rising floors on the number of groups: 15,464
  solves, all proved optimal. The path equals a dynamic program over market
  sets on 14-market panels under both costs, and at 40 markets each path's
  design costs no more under its own cost than the other path's design at
  the same floor (15,464 comparisons, no violation). A design's true MDE is
  the effect at which the sign-flip test (5%) rejects in 80% of futures no
  design saw: 400 simulated experiments, or every later four-week window of
  the store panel. Figures are geometric means over the 240 panels of a
  weighting, with the standard error of the mean log ratio.

  Step 2, the squared-weight cost. True MDE of its design over today's,
  each chosen from its own path by the held-out score:

  | weights | squared over today's | lowest and highest structure | both paths, one choice | best count known |
  | --- | --- | --- | --- | --- |
  | equal | 0.982 (0.007) | 0.948 unequal noise, 0.993 store sales | 0.986 (0.005) | 0.987 (0.004) |
  | independent of the noise | 0.974 (0.008) | 0.952 mostly noise, 1.007 small groups help | 0.975 (0.005) | 0.987 (0.005) |
  | tied to size | 1.027 (0.006) | 0.977 unequal noise, 1.153 store sales | 1.001 (0.004) | 1.024 (0.005) |

  "Both paths" lets the held-out score choose among the rows of the two
  paths together. At the same number of groups the squared-weight design
  has the lower true standard error under every weighting (0.972, 0.928 and
  0.921 of today's) and the lower in-sample one (0.975, 0.885, 0.862). Less
  of that reaches the MDE (0.979, 0.958, 0.981), because the design
  concentrates the weight: the largest group carries 1.35, 2.91 and 2.97
  times the mean share against 1.30, 2.77 and 2.39, and the test's MDE in
  standard errors rises with it (3.03, 2.93 and 3.17 against 3.01, 2.84 and
  2.98). The library's multiplier for six pairs or more is
  t_{K-1}(1 - alpha/2) + t_{K-1}(power), a function of the count alone, so
  the held-out score does not see the concentration. Under weights tied to
  size the squared-weight path's best design then sits at more groups (14.3
  against 12.6) and 2.4% above today's best, and on the store panel 15%
  above.

  Not built. At a given number of groups the cost lowers the standard error
  by 3% to 8%, and the MDE the test delivers moves by -2.6% to +2.7% with the
  sign set by how the weights relate to the noise. Choosing among both paths never loses more
  than 3% on a structure (1.029 on the store panel under weights tied to
  size) and gains 1% to 2.5% under the other two weightings, at twice the
  solves: the squared-weight path took 1,014 s against 1,074 s for 240
  panels under equal weights and 3,073 to 3,167 s against 1,121 to 1,376 s
  under unequal ones (one thread a solve, timed beside other jobs, so the
  ratio is the figure). Open with it: a multiplier that
  reads the concentration of the groups' weighted variances, without which
  the score that chooses cannot rank a concentrated design.

  Step 3, the score after it has chosen. The held-out window was split in
  halves of 8 weeks, each half chose a row of today's path (11 rows a
  panel), and the chosen row was scored on both halves.

  | weights | chosen row, its half over the other | a row fixed in advance | true MDE, choice on 8 weeks over 16 | chosen score over true MDE, 16 weeks | pairs-only score over true MDE |
  | --- | --- | --- | --- | --- | --- |
  | equal | 0.924 (0.004) | 1.000 | 1.008 (0.003) | 1.229 (0.011) | 1.312 (0.011) |
  | independent of the noise | 0.893 (0.006) | 1.000 | 1.017 (0.004) | 1.259 (0.015) | 1.366 (0.012) |
  | tied to size | 0.911 (0.005) | 1.000 | 1.007 (0.003) | 1.250 (0.008) | 1.322 (0.009) |

  The least of 11 scores on 8 weeks reads 8% to 11% below the same row's
  score on weeks that did not choose it. On the simulated panels the score
  stays above the truth all the same, since it prices one week's noise and
  the experiment averages four. On the store panel a row fixed in advance
  is scored near the truth (0.970, 1.044 and 1.069 for pairs only) and the
  chosen row below it under two weightings: 0.945 (0.035) equal, 0.906
  (0.051) independent, 1.075 (0.019) tied to size. No third window is taken
  from the design weeks: choosing on half the window already costs 0.7% to
  1.7% in true MDE. The docs state the sizes. Open: a reported MDE for the
  chosen row that is corrected for the choice.

  Step 4, a rule that keeps the plain sweep's design within noise. At one
  size the plain sweep has two rows, the pairs-only design and the cheapest
  design of halves of two, and takes the lower score. True MDE over the
  pairs-only design's, rows of today's path, by the rule that reads the
  held-out scores:

  | rule | equal | independent of the noise | tied to size |
  | --- | --- | --- | --- |
  | the plain sweep's choice | 0.917 (0.010) | 0.921 (0.010) | 0.828 (0.012) |
  | least score on the path (`mde_min` with the search) | 0.893 (0.012) | 0.889 (0.012) | 0.793 (0.012) |
  | the plain sweep's choice unless the least score is one standard error below it | 0.901 (0.011) | 0.907 (0.011) | 0.814 (0.013) |
  | pairs unless the least score is one standard error below theirs | 0.909 (0.011) | 0.905 (0.011) | 0.812 (0.013) |
  | most groups within one standard error of the least (`pareto_1se` on these rows) | 0.933 (0.009) | 0.921 (0.010) | 0.861 (0.011) |
  | best row known | 0.835 (0.011) | 0.834 (0.011) | 0.755 (0.012) |

  Over the structures the search under `mde_min` is 2.7% to 4.3% ahead of
  the plain sweep's choice. It is behind on two of the eighteen cells, both
  under equal weights and both structures where larger groups cannot help:
  mostly noise 1.027 (0.005) against 1.010 (0.004) and twins 1.018 (0.007)
  against 1.004 (0.004). Keeping the plain sweep's choice within one
  standard error removes both (1.010 and 1.005) and gives back a third to
  three fifths of the gain; it moves off the plain choice on 0% to 40% of a
  cell's panels. Keeping pairs does as well over the structures and also
  removes the plain sweep's own 1% loss to pairs on the mostly-noise panels
  (1.000 and 1.002 against 1.010 and 1.011). `pareto_1se` on the searched
  rows is behind the plain sweep's `mde_min` choice under two weightings.
  No rule is added: the loss removed is under 2% on two cells, and either
  rule costs more than that over the rest. The rule that keeps pairs is the
  candidate if a cautious choice is wanted with the search; it has not been
  run on step 1's cells of 16 and 24 markets.

  The rows under weights tied to size and independent of the noise are from
  the script the module was made from; the module reproduces two of those
  panels' rows to 4e-16 and ran the equal-weights rows itself.
- The ATT's weighting, documented (2026-12-09). PANGEO's program ATT applies
  each pair's weight to both the treated and the control means, the equal
  weighting of treated and control trends per sub-experiment that Wing,
  Freedman and Hollingsworth derive for stacked DiD (NBER WP 32054, section
  5.3, pp. 17-18). The weight is set in `effects.py` from both halves of the
  pair, so without `weight_col` it is their sample-share weight (Table 1,
  p. 13: treated plus control counts), not the trimmed aggregate ATT (eq. (2),
  p. 12), which weights by treated counts alone. The two agree when every
  pair's halves hold equal numbers of markets, which Q = 1 pairs always do.
  The earlier note here had the default as the trimmed aggregate; that was
  wrong. Documented on `docs/pangeo.rst` after the program-effect weight.
- Trimmed-aggregate (treated-count) weights as an option, low priority. Only
  differs from the default when supergeo halves differ in size; the weight
  would then depend on the coin, so it needs the same treatment as the open
  question on weighted designs above.
- Covariates taken off the effect step (2026-12-25; built,
  jgreathouse9/mlsynth#1424 and jgreathouse9/mlsynth#1425, for
  jgreathouse9/mlsynth#1334). The analysis-time counterpart of the design-time
  paths in the next item. `adjust_covariates` on `PANGEOConfig` names
  time-varying columns the treatment cannot move, such as weather. Their
  slopes b are fitted on pre-period rows with market and period effects, and
  every effect is computed on y_it - [(x_it - xbar_t) - m_i]' b, with xbar_t
  the all-market mean of the covariates in period t and m_i market i's
  pre-period mean of x_it - xbar_t. With `adjust_mean_regressor` (on by
  default) xbar_t joins the augmented DiD's regression. The first pull request
  moved SDID's two-step helper to `mlsynth/utils/covariate_adjustment.py` and
  fixed two defects in it: a covariate the market and period effects absorb
  was given a slope (3.0e11 on one seed), and the within transform stopped on
  an absolute tolerance, so its result moved with the covariate's units.

  Which route recovers a planted effect was measured before the build, with
  PANGEO's own effect step. The routes, the panels and the tables are in the
  comment on jgreathouse9/mlsynth#1334 dated 2026-12-25; the scripts are not
  in the repository. Routes: the slopes' whole product x'b taken off ("plain");
  the plain route with xbar_t as a regressor ("with the mean"); and the local
  form above with no regressor ("local"). RMSE of the estimate as a ratio to
  no adjustment:

  | panels | plain | with the mean | local |
  | --- | --- | --- | --- |
  | synthetic, 12 cells of 2,000 draws, geometric mean | 0.84 | 0.79 | 0.81 |
  | synthetic, worst cell | 1.19 | 1.03 | 0.98 |
  | real weather, 60 designs of 120 markets, market-specific slopes | 1.26 | 0.91 | 0.84 |
  | real weather, one slope for every market | 1.79 | 0.85 | 0.81 |

  The synthetic panels are y_it = a_i + b_i f_t + beta_i z_it + u_it on 40
  markets with 26 or 52 pre-periods and 4 post-periods, over the share of the
  covariate's variance every market shares (0, 0.5, 0.95) and the spread of
  the slopes beta_i (0, 0.5). The real-weather panels are 120 South and
  Midwest DMAs with their weekly weather, sales simulated as a log response
  to it, 12 test summers and five exact designs a summer, and the covariate
  is the feature the sales were generated with, in levels. The plain route was
  worse than no adjustment in 10 of the 12 summers: taking x'b off whole
  removes the weather every market shares from both aggregates, and the
  augmented DiD's control coefficient then has less shared movement to fit
  on. The other two leave or return that part. The build is the local form,
  with the regressor on by default; with it on the estimate is the
  with-the-mean route's, since the two outcomes' aggregates differ by a
  constant and by xbar_t'b, which the regressor spans. Every route rejected a
  true null 9.6 to 10.4% of the time at 10% on the real-weather panels.
  Not built: slopes fitted on the log of the outcome, which gave 0.74 on the
  real-weather panels with the mean as a regressor; and the comparison as a
  benchmark case.
- Time-varying covariate paths, measured (2026-12-10; `covariate_paths.py`,
  `covariate_paths_results/`), not built. Each market's sales, temperature
  and rainfall paths are centred per market, scaled to sales' pooled sd,
  weighted (sales 1, each weather series w) and stacked into the rows the
  exact design scores. The scorer then gives the sum over series of w_v times
  each series' squared gap, so the exact path and its certificate carry over
  unchanged. Simulated panels: climate communities of 7 markets sharing
  seasonal and weather-shock loadings in all three series, plus market-level
  demand and masking factors in sales; design on 52 weeks, held out the next
  52; 20 seeds.
  - Blended weights, 28 markets in 4 communities, against the sales-only
    design (geometric means): w = 0.25 costs 1.248 in-sample sales and 1.188
    held-out sales, and brings held-out temperature and rainfall gaps to
    0.467 and 0.529; w = 1 costs 1.651 and 1.462 for 0.368 and 0.371. Held-out
    sales are lower on 3 and 1 of 20 seeds. On these panels sales already
    carry the weather signal, so the weather paths buy weather balance and
    not sales fit.
  - Sales budget (an epsilon-constraint): the least weather cost among designs
    whose sales cost is at most (1 + eps) z, z the sales-only optimum. 14
    markets in 2 communities, Q = 2, every group and split enumerated (4,186
    columns), exact-cover MIP after reduced-cost fixing against the sales
    optimum. In-sample sales / in-sample weather / held-out sales / held-out
    temperature / held-out rainfall: eps 1%: 1.000 / 0.948 / 1.007 / 0.951 /
    0.944; 2%: 1.003 / 0.902 / 1.035 / 0.920 / 0.852; 5%: 1.018 / 0.830 /
    1.049 / 0.848 / 0.756; 10%: 1.053 / 0.732 / 1.066 / 0.780 / 0.684. The
    blend at w = 0.25 sits at 1.155 / 0.581 / 1.151 / 0.661 / 0.603. The
    budget bounds the in-sample sales cost exactly; held-out sales rise with
    it.
  - Minimax regret: the design minimising max(sales / z_K, combined / z_C) - 1,
    z_C the optimum of the blended cost at w. At w = 0.25 the regret is 0.069
    on average, against 0.195 for the sales-only design and 0.167 for the
    blend's own design under the other scenario, at 1.060 / 0.702 / 1.064 /
    0.772 / 0.710; at w = 1, 0.167 against 0.647 and 0.468, at 1.134 / 0.605 /
    1.150 / 0.692 / 0.620. It lands on the budget curve near eps 6% (w = 0.25)
    and 13% (w = 1), the point where neither scenario gives up more than the
    other.
  - Pricing. Each arm's extra rows leave the pricing problem a blended cost:
    with the cover's market duals, the budget row's dual mu prices a column at
    weather + mu sales, and the two regret rows' duals at a fixed combination
    of sales and weather. So column generation runs on the existing scorer at
    the duals' weight, and the rows enter only the final MIP. At 28 markets the
    budget MIP over all 71,631 columns ran past 9 minutes on one seed. At 14,
    reduced-cost fixing keeps about half the columns for the budget arms and
    all of them for minimax (its LP bound is near 0), and each arm solves in
    2 to 4 s on average, 14 s at most.
  - Dominated splits dropped (2026-12-10; `pareto_columns`, results
    `p*.jsonl`). Within one group, a split that another split of the same
    group beats on one cost and ties or beats on the other is never chosen by
    any arm, since every objective and every constraint rises with both costs.
    Dropping those splits takes the 14-market table from 4,186 columns to
    2,390 on average and leaves every arm's optimum unchanged on all 20 seeds.
    The MIPs barely move: mean seconds per arm go from 2.0 to 4.0 to 1.6 to
    4.0, a 0 to 20% saving, with the same maxima within noise. Fixing then
    keeps about 1,600 columns for the budget arms (from about 2,150) and all
    2,390 for minimax. The MIP's time is not in the column count; it is in
    the side rows.
  - Minimax as a descent over capped problems (2026-12-10;
    `minimax_descent`, results `d*.jsonl`), negative. With t the regret of the
    best cover so far, the least combined cost under the sales cap
    (1 + t) z_kpi either falls below (1 + t) z_comb, giving a cover of smaller
    regret, or proves the cover optimal. Each step is a budget-type MIP whose
    fixing is strong (about 900 columns kept per step at w = 0.25 and 1,300 at
    w = 1, against all 2,390 for the one-MIP minimax), and the descent reaches
    the same regret on all 40 runs. It takes 1.8 and 3.4 steps on average (at
    most 4 and 9), and it is slower: 5.6 s against 1.6 s mean at w = 0.25, 23 s
    against 2.8 s at w = 1, 141 s at most. Each capped MIP is harder for HiGHS
    than the one MIP with the regret rows, so a tighter bound does not buy
    time either. A margin of 1e-9 on the cap is inside HiGHS's feasibility
    tolerance and returned the cover the step was meant to exclude; the margin
    is 1e-6, and a step that does not lower the regret raises.
  - The budget arm's Lagrangian bound (2026-12-10; `lagrangian_budget`,
    `lagrangian_budget_rows`, results `l*.jsonl` and `r0.jsonl`). Moving the
    sales row into the objective leaves g(mu) = min over covers of
    weather + mu (sales - cap), a pure exact cover at a blended cost, maximised
    over mu by intersecting the lines of the best covers over and under the
    cap (5.5 subproblems on average). Over 20 seeds at 14 markets:

    | eps | LP gap to optimum | Lagrangian gap | sales design above optimum | Lagrangian incumbent above optimum (optimal on) |
    |---|---|---|---|---|
    | 0.01 | 66.4% (max 86%) | 5.4% (max 37%) | 6.6% | 0.02% (19/20) |
    | 0.02 | 65.5% | 6.1% | 13.8% | 0.32% (17/20) |
    | 0.05 | 63.3% | 9.4% | 26.6% | 3.4% (15/20) |
    | 0.10 | 60.3% | 10.0% | 45.8% | 3.6% (11/20) |

    The LP relaxation of the exact cover is where the MIP is weak: it sits
    60 to 66% below the optimum, and the same covers solved over integers at
    the dual's weight close all but 5 to 10% of that. Fixing with the
    Lagrangian incumbent still uses the LP's reduced costs, so it keeps about
    1,300 to 1,500 columns instead of 1,600 and the MIP's time barely moves
    (3.0 s against 3.1 s mean at eps = 0.1 and 0.05).

    The subproblems are the library's own problem. HiGHS takes 2 to 7 s for
    one 14-market exact cover at a single cost; the library's exact search
    (`columns.solve_exact`, Q = 2) takes 15 to 25 ms for the same optimum (to
    2e-16 on six seeds). With each block centred per market, the stacked rows
    [sqrt(mu) S, W] cost weather + mu sales, so the Lagrangian runs on the
    library's search. It returns the same bound (to 8e-15) and incumbent (to
    2e-16) on all 80 runs, in 77 ms on average (112 ms at most) against 21.9 s
    (four runs in parallel; 17 to 30 s alone).

    So a bespoke solver for the side-constrained cover has its pieces: the
    library's search as the subproblem, the Lagrangian bound at the root, its
    incumbent as the start, and branching to close the 5 to 10% duality gap.
  - The same bound at 28 markets (2026-12-10; `--lagrange28`, results
    `g*.jsonl`; 20 seeds, 4 communities of 7, Q = 2). Each g(mu) uses the
    design's own cost when the search proved it optimal and the search's
    `dual_bound` otherwise, so the bound holds when a search stops at its
    node limit; solves are cached by mu across the four caps of a panel. A
    first run compared the dual bound with the cost recomputed from the
    design and read every proved solve as unproved: on a proved design the
    two differ by about 1e-11 relative. The bounds of the two runs agree to
    9e-13.
    - 13 of 20 panels have every subproblem proved; on the other 7 at least
      one search stopped at its node limit. A panel's four caps take 9.6 s
      at the median (77 s at most) when every subproblem is proved, and 239
      to 2,064 s on the other seven.
    - Gap of the best cover found to the bound, mean (median, max) over all
      20, then the mean over the 13 proved panels: eps 1%, 11.4% (4.8%,
      65%), 6.7%; 2%, 13.6% (9.0%, 67%), 8.4%; 5%, 18.3% (12.3%, 73%),
      16.0%; 10%, 11.1% (8.0%, 50%), 11.5%. Under 5% on 11, 8, 3 and 6 of
      20 panels.
    - On the proved panels the gap is the duality gap of the side row, up
      to 51%, so the bespoke solver needs branching to close it; the seven
      slow panels also need the 28-market subproblem proved faster.
  - Ryan-Foster branch and bound on the side-constrained cover
    (`cover_branch.py`, results `cover_branch_results/`, 2026-12-11). Each
    node runs a cutting plane on g(mu) (`kelley`) with the library's exact search
    as the subproblem; a child inherits its parent's groups, the covers it
    knew (lines above the child's dual function), and fixing against the
    incumbent. Seeds 6 and 13 at 28 markets, caps 1, 2, 5 and 10%, one
    thread per run: every case proved, with HiGHS's optimum (to 2e-13).
    - The warm arm was slower than the plain screened arm on seed 13 at 1%
      and 2% (460 s against 178 s, 406 s against 234 s). An ablation (inherited lines and the
      incumbent cut switched apart, four arms run side by side, the same
      tree in each) put the extra time on the cut: 4,845 s with both, 4,271
      s with the lines alone, 7,992 s with the cut alone, 7,706 s with
      neither. The lines cut the solve count (135 against 233 at seed 6,
      5%); the cut never changed a solve count.
    - The cut's cost was in the library's start design. About 850 to 900
      groups survive the screen, fewer than the 1,120-group window the start
      search scans, so the window holds groups the node has blocked. The
      cut's few removed groups tipped the first design found onto a blocked
      group, and POPMUSIC then spent about 2 million nodes repairing it:
      43% and 48% of all library nodes on seed 13 at 1% and 2%, against 1
      to 6% without the cut. A crossover of the five costliest solves gave
      the same optimum and the same proof (131,689 nodes) both ways.
    - Fix: each solve starts from the least-cost cover the node holds at
      its multiplier (`kelley(..., starts=True)`). Two arms rerun side by
      side: 2,794 s with both lines and cut, 2,776 s with the lines alone,
      same trees and optima. Repair fell to 0 to 1% of library nodes, and
      crossing solves on seed 13 at 1% took 246 thousand nodes each against
      587 thousand. The ablation ran four arms at once and the rerun two,
      so on seed 6, where node counts barely moved (107 to 95 million at
      5%), part of the time saved is contention; node counts are the
      measure. The cut stays in the default.
    - Against HiGHS (1.12.0, default threads, earlier run): seed 6 131,
      186, 751 and 1,008 s against 853, 379, 377 and 231 s; seed 13 126,
      103, 176 and 313 s against 90, 109, 123 and 212 s. The rest is seed
      6's solve volume, 0.8 to 1.2 million library nodes per solve at 5 and
      10%, a separate question.
    - Every solve, envelope step and node goes to a gitignored
      `traces/<arm>/trace_<n>_<seed>.jsonl`, with a parquet copy (list
      columns as JSON text) and the library's own log beside it.
  - One tree that carries the cap (`capped_tree.py`, 2026-12-12).
    The library's volume tree over every split of the kept groups, on
    W + mu K at the root's multiplier with the target U + mu cap, a sales
    cut, and designs kept only within the cap; POPMUSIC with that tree as
    the finder (four tries of 50,000 nodes a cluster); then the proof on a
    thread of its own beside a deep finder pass (one try of 2,000,000 nodes
    a cluster), each stopping the other's search where it stands. The
    README's section of the same name has the stages, the measurement behind
    each, and what was measured and not built.
    - At 40 markets (one seed of the Recast panels, scenarios A1, A2, A4,
      caps 1, 2, 5 and 10%) every cell proves the optimum HiGHS and
      `cover_branch` report where they have one, 5 to 32 s a cell, where
      `cover_branch` took 58 to 333 s or ran past 900 s and HiGHS 255 to
      322 s. Seconds are wall time, and two threads work while the pass and
      the proof overlap.
    - The search is sensitive to rounding: a change of 2e-15 relative in the
      costs moved one 40-market cell from 105 proof nodes to 3.5 million.
      The tries are the remedy; a single run of a hard cell is weak evidence
      for or against a change, and the machine's own timing of identical
      work varied by 10 to 20% between runs.
    - Negative: cover inequalities on the sales row (none violated at the
      root), a root from one LP (removed), a start from strata (no such
      design within a cap of 1 to 5%), root changes that alter the LP duals
      (held), four tries of 500,000 nodes in place of the deep search, and
      the deep pass run before the proof.
    - Open: the cells that stay unproved are limited by the bound. The tree
      holds the multiplier fixed, so the gap the cap opens is closed by
      enumeration alone. Candidates not yet measured: several dual vectors
      with each node using the strongest, a gap tolerance, and a cap on the
      finder's unproductive tail.
  - The budget arm's solvers on one grid (`recast_grid.py`, 2026-12-12):
    Recast panels, scenarios A1, A2 and A4, at 40, 60 and 75 markets and
    caps of 1, 2, 5 and 10%, one seed, 900 s a solve. The README's section
    "The budget arm's solvers on Recast panels" has the tables and the
    conditions.
    - The capped tree proves 12 of 12 cells at 40 markets (5 to 31 s), 11
      of 12 at 60 (42 to 399 s) and 4 of 12 at 75 (274 to 644 s); the rest
      end with gaps of 0.65% to 3.06%. Every solved cell has one optimum
      across the solvers.
    - HiGHS's presolve is most of its solve on these models: 219 to 241 s
      of 255 to 322 s at 40 markets, and past 13 GB of memory on one panel.
      With presolve off it solves the twelve 40-market cells in 48 to 360 s
      within 4.2 GB, ten of them at its root node. At 60 markets with
      presolve off it passed 13 GB after 504 s on the one cell tried, at
      its root node with no design.
  - Not shown on these panels: a covariate path that improves held-out sales.
    That needs weather information the sales path does not carry. Before a
    build, the budget's eps (or w) is chosen on the held-out window with
    eps = 0 among the candidates.
- Size tiers, measured (2026-12-09; `size_tiers.py`), not built. Markets sorted
  by the standard deviation of their demeaned design-window path and cut into
  S tiers of near-equal count, each tier designed alone (Q = 2), against the
  unstratified exact design. Eleven panels of 75 markets: seven size-mixed
  public count panels (kept local; half the markets large, half small, scale
  ranges 778 to 39,992 times) and four simulated ones (`grouped`, three latent
  random-walk paths, market scales exp(N(0, s)) with s = 1 and 2, seeds 0 and
  1; `size_tiers_results/grouped.jsonl`). Design on the first 48 periods,
  held-out cost on the last 12, same groups and splits.
  - The unstratified design was proved on all eleven, in 8 to 385 s (median
    85 s), so at 75 markets tiers buy no tractability. On 4 December the same
    count panels' unstratified search ran past 900 s on four of the six run
    then; the code has changed since (POPMUSIC on the start design, #1229 and
    #1234, among other changes).
  - Cost over the unstratified design, geometric mean [range] over the eleven:
    S = 2, in-sample 1.029 [1.002, 1.094], held-out 1.043 [1.003, 1.127],
    lower held-out on 0 of 11; S = 3, 1.105 and 1.036 [0.839, 1.281], lower on
    5; S = 4, 1.237 and 1.060 [0.824, 1.344], lower on 4. The held-out window
    is 12 periods, so the scatter at S = 3 and 4 is mostly noise; S = 2, the
    tightest, is never better.
  - Tiers do not balance the halves' sizes: the mean over groups of
    |sum of A's levels - sum of B's levels| / (sum of both) rises by 0.035 to
    0.040 on average. The exact design already pairs on scale, since a large
    market's path cannot be matched by a small one's.
  - A user who wants tiers can pass a tier column as `strata` today. Past
    `MAX_COLUMNS` (81.8 million groups at 211 markets and Q = 2) the automatic strata of phase 4b
    already split the arm, and their re-solves repair the boundaries, which
    fixed tiers cannot. Size bands (a largest-to-smallest ratio bound per
    group) are not measured; the unstratified optima's largest within-group
    scale ratio was 9.8 to 40.3 on the count panels.
- Several KPIs or covariate paths at once. Markets x weeks x variables is a
  three-way array, and a CP or Tucker factorization gives each market one set
  of loadings across all the variables, an embedding for 4b's strata when
  there is more than one series per market (phase 5d's several KPIs). Only an
  embedding: 4b's measurements say the strata must be repaired by the exact
  re-solves and judged on held-out cost, whatever the embedding. The partial
  Tucker decomposition of Sergin et al. (INFORMS J. Data Sci. 4(1), 2025,
  section 3.3, eq. (1), p. 39) compresses only the time and variable modes and
  keeps each market's core slice; with orthonormal factors, distances between
  core slices are projected distances. First measurements (scratch
  `q34/tucker_poc.py`; sales, temperature and rainfall loading on seasonal
  demand factors, each centred per market and scaled to sales, weather weighted
  0.25, stacked into one row per market):
  - The stacked rows are PANGEO's own objective: scoring them reproduces the
    group costs to a relative 2.5e-15.
  - Every split's cost on the embedding is a lower bound on its exact cost.
    At 24 markets it is loose: a median 0.71 of the exact cost with an
    8-dimensional Tucker core, 0.91 with 8-dimensional PCA of the stacked rows
    (Eckart-Young makes PCA the tighter at equal dimension). With the exact
    root duals, 1,113 (Tucker) and 445 (PCA) of 12,926 groups survive
    elimination against 30 with exact costs, so the bound does not replace
    exact scoring for elimination.
  - Its use is as a pricing filter in 4c: a group whose projected reduced cost
    is nonnegative at the round's duals cannot enter the round, so only the
    rest need exact scoring. PCA rejected 96.6% of groups at 24 markets with
    the exact duals. At 60 markets on the same panel (the best design 26 to
    34% above the root bound, so 13 to 29% of the groups survive exact
    elimination), PCA leaves 79,337 to 222,517 survivors at 8 dimensions and
    147,470 to 177,933 at 24, the Tucker core 191,578 to 331,575 at 8 and
    160,024 to 212,647 at 24: tighter with the dimension, PCA tighter than the core at
    each, and short of exact scoring throughout. The strata comparison (sales-only PCA, the Tucker core,
    the market-mode factor rows LRRHTD clusters on (Zhang et al., IEEE Signal Process. Lett. 25(3), 2018, Algorithm 1, step 16), the true communities, each repaired by
    the exact re-solves) ran on 64 markets, strata of 16, masking 1.0, seeds 0
    to 7 (the runs for seeds 8 to 19 and for masking 2.0 were stopped). In-sample
    / held-out / held-out sales cost against the exact design, mean of 8 seeds,
    start then after the re-solves: sales-only PCA 1.50/1.38/1.33 to
    1.07/1.04/1.03; the Tucker core 1.29/1.20/1.20 to 1.07/1.04/1.04; the
    market-mode rows 1.20/1.07/1.08 to 1.05/1.03/1.02; the true communities
    1.20/1.07/1.08 to 1.06/1.02/1.01. The market-mode rows start where the true
    communities start on every seed (the weather series recover the
    communities), the Tucker core on 4 of 8, and the re-solves bring all four
    within 3 points of each other, so the embedding decides the start, not the
    design the strata reach.

## Order and dependencies

Phase 0, then 0b (the paper's objective, solved by enumeration and the cvxpy and HiGHS MIP, the base every later phase is measured against), then 0c (the general solver against the closed form on pairs: heuristic stopping, odd-set cuts, the matching oracles), then 1 (independent, small), then 2 and 3 in sequence, then 4 (4a, then 4b, then 4c, whose z comes from 4b). Phase 3b follows 3, its items in their listed order, with threads after all of them. Phase 3c follows the items of 3b that are built; its items go in their listed order, each through its bar, and it closes on its flag. Phase 5's
closed form and backtest can start after phase 1 and run beside 2 to 4; its
Trimmed Match simulations follow phase 6, and phase 6b follows phase 6. The Trimmed Match benchmark (phase 7)
lands with phase 6. Phases 5b, 5c and 5d follow phase 5's held-out MDE, which
is their measurement, and 5d uses 5c's test on its clusters. Phase 5e follows phase 5's
closed form and backtest, needs a spend column, and adds its row to the exact paths of phases 2 and 3 as they land. Both halves of 5b are measured and not built, and Bai (2022) is read and its
citations checked. Phase 5f's items go in their listed order; item 4 (the RCA)
can run beside 1 to 3, and phase 6's interval is compared against item 2's. Phase 5g's items 1 and 2 go in order, item 3 after 2, item 4 after 2 or with a node budget any time; items 5 and 6 are independent of the rest. The rest of phase 7 after each phase lands. Phase 8 is measured and closed as a note. Phase 9's three items are independent; item 1 needs phase 5f's inference first.

## Risks

- Q > 2 grows the groups to 2Q markets: pricing enumerates more groups per scan
  (at 50 markets, 15.9 million groups of 6) and each score enumerates more
  splits; phase 2 measures where that stops being affordable.
- The certificate past 62 markets costs minutes (study: 102 s at 64, 566 s at 80);
  at a few hundred markets a proof is out of reach (study: 85,547 survivors at
  210), and the deliverable there is a design with a proven gap.
- The objective overfits whatever the solver: phase 5 is what turns an optimal
  design into a better experiment.
- The column LP is 8 to 26% below the optimum on the arms measured, and the
  cuts, branching rules and relaxations measured in phase 3b close at most 14%
  of that gap: PANGEO's cost rewards cancellation, as vector number partitioning
  does. An exact proof stays out of reach past about 100 markets at Q = 2, and
  the deliverable there is a design with a certified gap (phase 3b: POPMUSIC
  and the iterative cutoff; 6.1% with every default at 120 markets, 4.6%
  against the best design known). Panels whose markets fall into latent groups
  are the exception: their column LP sits 1.4 to 4.6% below the optimum and
  the proof finishes at 120 markets.
