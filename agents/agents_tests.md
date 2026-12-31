# agents_tests.md

# Testing Philosophy for `mlsynth`

The `mlsynth` testing framework is designed to validate:

* econometric correctness
* numerical stability
* optimization feasibility
* API contracts
* orchestration behavior
* exception semantics

Tests should validate *behavior and invariants*, not implementation details.

The guiding principle is:

> `mlsynth` tests validate econometric behavior and public API guarantees, not internal implementation details.

---

# Vocabulary and Framework

The terminology below follows Jorgensen, *Software Testing: A Craftsman's
Approach*, 4th ed. (CRC Press, 2013), which is compatible with the ISTQB
glossary. Using it precisely is what lets the rest of this document make claims
that can be checked instead of asserted.

## Error, fault, failure, incident (§1.1)

* **Error** — a mistake a person makes. Errors propagate: a specification error
  is amplified in design and again in code.
* **Fault** — the representation of an error in some artifact. Source code,
  a docstring, and a config validator can each carry one. `defect` and `bug`
  are synonyms.
* **Failure** — what happens when the code corresponding to a fault executes.
* **Incident** — the symptom that alerts someone to a failure.

A fault of **commission** puts something incorrect into the artifact. A fault of
**omission** leaves out something that should be there. Omission is the harder
of the two, and the reason is definitional: a failure requires code to execute,
so the failure concept attaches to faults of commission. Absent code cannot
execute, so no amount of running the program reveals it.

## Specified, programmed, tested (§1.3)

Three sets of behaviors, and every testing claim in this repo is a claim about
their overlap:

| Set | In `mlsynth` |
| --- | --- |
| `S` — specified | the estimator as defined by its source paper, plus this repo's own contracts (result families, exception translation, config validation) |
| `P` — programmed | what `mlsynth` actually computes |
| `T` — tested | what the suite exercises |

The regions name the problems. `S \ P` is a fault of omission: the paper
specifies behavior the library does not implement. `P \ S` is a fault of
commission: the library does something the paper never asked for. `S ∩ P \ T`
is untested correct behavior. Testing is the determination of how much of
`S ∩ P` is in `T`, and correctness is meaningful only relative to a chosen `S`
— which for this library means relative to a named paper or reference
implementation, never in the abstract.

## Specification-based and code-based (§1.4, Figure 1.7)

Two ways to identify test cases, with different reach:

* **Specification-based** (black box) derives cases from `S` alone. It
  establishes confidence. It cannot find behavior in `P \ S`, because nothing
  in the specification points at it.
* **Code-based** (white box) derives cases from `P`. It seeks faults and
  supports coverage measurement. It cannot find behavior in `S \ P`, because
  there is no code to look at.

Neither is sufficient alone, and the deficiency of each is exactly the other's
territory. Specification-based methods additionally suffer gaps and
redundancies, both of which become visible once their cases are run under a
code-based coverage metric. That pairing — generate from the specification,
measure against the code — is the whole argument for using more than one
instrument, and the section on instruments below is an application of it.

## Consequence: what each instrument can and cannot reach

This frame settles by definition what was earlier observed by accident.

Mutation runs derive from `P` and produce mutants of `P`, so every mutant they
construct is a fault of commission. A fault of omission has no code to mutate.
The `pcr_weights` guard is the worked case: three mutants on the offending line
were all killed, giving that line a perfect mutation score while the defect
stood, because the missing cutoff was in `S \ P` and mutation never leaves `P`.

Property tests derive from `S` — an invariant is a statement of specified
behavior — and generate inputs, so they expand `T` inside `S`. That is the
region a fault of omission lives in, which is why they reach what mutation
cannot. They in turn cannot judge whether an assertion is strong enough, since
that is a question about sensitivity within `P`.

---

# The Oracle Problem

Jorgensen puts the hard part of a test case in its expected output (§1.2): for
software computing something nobody knows the answer to, the academic response
is to postulate an **oracle** that knows all answers, and the industrial
response is **reference testing**, running the system in the presence of expert
users who judge whether the outputs are acceptable.

This is the central problem of testing `mlsynth`, and naming it explains the
shape of the whole repository. For most estimators there is no oracle. Given a
panel, nobody knows the true counterfactual — that is the entire reason the
estimator exists. So a Layer 4 test on real data has no expected output to
assert, and no amount of test-design technique manufactures one.

`mlsynth` answers this the industrial way, and `benchmarks/` is that answer.
The replication contract is reference testing with the source paper and the
authors' implementation as the expert:

* **Path A** — the paper's empirical result on the authors' data. The expert is
  the published number.
* **Path B** — the paper's Monte Carlo. The DGP supplies a known truth, so this
  is the one route where a real oracle exists, and the estimand is computable in
  closed form.
* **Cross-validation** — an authoritative reference implementation, run live and
  compared cell by cell. The expert is the other program.

Three consequences follow, and they are binding.

1. A benchmark case is not documentation or a nice-to-have. It is the source of
   expected outputs for an entire estimator, so an estimator without one has a
   testable `S` only for its invariants, never for its values.
2. Where a real oracle exists, prefer it. Path B and constructed fixtures with
   analytic answers (a factor model with known loadings, a survival design whose
   estimand is `exp(-rate * t)`) admit exact assertions that reference testing
   cannot.
3. Where no oracle exists at any price, say so and stop. A design whose
   behaviour depends on a quantity the paper never reports is not reproducible
   in principle, and the honest output is a recorded finding, not a widened
   tolerance.

Metamorphic relations are the third way out, and they need no oracle at all:
they assert how an output must *respond* to a transformation of the input,
which is checkable without knowing any correct answer. See the instrument
section below.

---

# Test-Driven Development (test-first is the default)

**Write the tests before the code.** Whenever you add a new feature, helper,
function, estimator branch, config option, or inference mode, its tests come
*first*: write them, run them, and watch them fail for the right reason (red),
then implement until they pass (green). Tests are part of the unit of work, not
a follow-up chore — this is what keeps the contract pinned before the
implementation can drift, and turns every case into a permanent regression
guard.

Every new unit of behavior ships with **at least** these levels:

- **Smoke** — it runs end-to-end on a minimal valid input and returns the
  expected type / a finite result. Proves the happy path is wired.
- **Unit** — its core invariants hold: feasibility, normalization
  (`weights.sum() == 1`), dimensional correctness, the specific contract the
  function promises. Assert *invariants*, not brittle floats (see below).
- **Edge** — boundary and degenerate inputs: empty donor pool, single donor,
  no pre-periods, treatment at the first period, near-singular / collinear
  matrices, target outside the donor hull, `J > T0`. Econometric code fails at
  the edges; cover them deliberately.
- **Failure** — invalid inputs raise the correct *translated* exception
  (`MlsynthConfigError` / `MlsynthDataError` / `MlsynthEstimationError`), and a
  test asserts the failure is **reported** (right type, informative message),
  never silently swallowed or leaked as a raw solver / NumPy / CVXPY error.

Two instruments sit beside the four levels, and a change is not done without
them either:

- **Property** — every invariant the unit promises is asserted over the input
  domain with `hypothesis`, not only at the fixture. Scale, location,
  permutation, duplication, feasibility, normalization, monotonicity,
  equivariance: if the docstring claims it, a property asserts it. Asserting an
  invariant at one fixture tests an example; the claim is about the domain.
- **Mutant** — each defect the change could plausibly reintroduce is entered in
  `tools/mutation/targets.toml` with a `models` line naming it, and is killed.
  A survivor is a question with two answers and both must be recorded: the
  assertion is too weak, or the mutant is equivalent.

A change is not "done" until it is red→green across the four levels, the
invariants hold generatively, every mutant for it is killed, **and** the new
code is fully covered. Genuinely unreachable / defensive branches are excluded
with `# pragma: no cover` plus a one-line reason — never with an untested gap.
Measure with the per-estimator coverage command in `CLAUDE.md`.

The order of those four is the order of what they rule out, and each is blind
where the next one looks. Coverage says the line ran. An example says one input
gives one answer. A property says the invariant holds across the domain. Only a
mutant says the assertion would notice the code being wrong. A suite can be
green at full coverage and assert nothing, and the only instrument that reports
it is the one people skip.

The layered architecture below says *where* each level lives; this section says
the levels are *non-optional* and come *first*.

## What the four levels are, in the classical vocabulary

The levels are not an invention; each is a named specification-based method
(Jorgensen §§5–6), and naming them shows what the set does and does not cover.

| Level | Classical method | Assumption |
| --- | --- | --- |
| Smoke | weak normal equivalence class testing — one representative valid input | single fault |
| Unit | invariant and special-value testing over the valid domain | single fault |
| Edge | boundary value analysis — `min`, `min+`, `nom`, `max-`, `max` on each input | single fault |
| Failure | robustness testing — inputs outside the valid domain, plus exception handling | single fault |

Every one of them varies one thing at a time. That is the **single-fault
assumption**: failures arise from one variable being extreme, so holding the
others nominal is enough. It is what makes the levels affordable — `4n + 1`
cases for `n` inputs instead of `5^n`.

The assumption is not always warranted here, and where it fails the levels have
a blind spot the coverage number will not show. `mlsynth`'s inputs are
**physical** quantities (donor count, pre-period length, panel dimensions) and
they are **dependent** — `N` versus `T0` governs overfitting, `J > T0` changes
which solver branch is feasible, a short pre-period interacts with a
rank-deficient donor matrix. Under the classical selection guidance (§10.5,
Table 10.13) dependent variables indicate decision-table testing, and a
warranted multiple-fault assumption indicates worst-case testing — the cross
product of boundaries, not one boundary at a time.

Two standing gaps follow, and both are open:

* **No worst-case testing anywhere.** Combinations such as "single donor *and*
  no pre-periods *and* collinear" are untested at every estimator. Where an
  estimator's failure modes interact, add the cross product deliberately for the
  two or three inputs that interact, not for all of them.
* **Config validators are a decision table nobody has written down.** Each
  `*Config` enforces a set of conditions with dependencies between them, which
  is exactly the shape a decision table represents. Writing the table first
  makes the impossible rules explicit and shows which rule combinations no test
  reaches.

---

# Cross-Implementation Differential TDD (matching a reference)

Most of `mlsynth` is validated against a **reference implementation** — the
paper's R package, a reference repo, an authoritative competitor (the
replication contract in `CLAUDE.md` and `agents_benchmarking.md`: Path A / Path
B / cross-validation). When a port *disagrees* with its reference — a number is
off, a band is too wide, a weight vector drifts — the temptation is to stare at
the Python and guess. Don't. **Use TDD across the two implementations**: treat
the reference as a chain of testable units and assert mlsynth against it at
every joint, the same way you'd red→green a single function — except the
"expected" value is dumped from the other implementation.

This is what turns "the output is wrong somewhere" into "the disagreement is
`Calculate.PValue`, and it's `1 - mean(<)` vs `mean(>=)` at the discrete
threshold." It works because a faithful port has a faithful *seam structure*:
the two implementations compute the same intermediates in the same order, so
they can be compared intermediate-by-intermediate, not just end-to-end.

## The recipe

0. **Pre-flight: confirm the reference implements the *same version* of the
   spec.** Before mapping a single seam, check that the reference targets the
   paper (and the *edition* of the paper) you target. A method can evolve between
   a working paper and its published version, and two faithful implementations of
   "the same" estimator can then optimize genuinely different objectives. If you
   skip this, the seam will "disagree" and you will be tempted to *break* a
   correct port to match a reference that is solving a different problem. Verify
   first; only a same-spec reference earns a bit-for-bit comparison.
1. **Decompose both sides into matching units.** Find the function boundaries
   that correspond across the implementations (`Spline.Trend` ↔
   `_build_detrend_matrix`, `MASS::ginv` ↔ `_ridge_ginv`, `CV.lambda` ↔
   `_cv_lambda`, `HAC.Meat` ↔ `_hac_meat`, `Calculate.PValue` ↔
   `_conformal_pvalue`). The seams are where you'll compare.
2. **Dump the seam, not just the endpoint.** Have the reference write its
   intermediates out (`write.csv` of the moment matrix, the weight vector at one
   grid point, the per-step p-values) and load them in Python. The breakthroughs
   come from pinning the *intermediate*, not the final answer — the final answer
   only tells you *that* it's wrong, a dumped seam tells you *where*.
3. **Share the input.** Feed both sides the *identical* input at the seam you're
   testing — same matrix, same grid, same λ. Differential testing only assigns
   blame if the input is held fixed; otherwise a mismatch could be either side's
   fault. (Feeding mlsynth the reference's exact grid is what proved a residual
   gap was the *grid*, not the refit — the p-values matched to 1e-17 on the
   shared grid.)
4. **Bisect the disagreement.** Confirm agreement upstream, unit by unit; the
   fault lies downstream of the last seam that still agrees. Walk inward until it
   collapses onto one boundary. "Everything up to the HAC matches, so it's the
   HAC or below" is the move that makes a six-cause bug tractable.
5. **Reason about each disagreement — it is usually meaningful.** A seam
   mismatch is a finding, not noise: a different solver root, a truncation
   tolerance, a floating-point reassociation. Name *why* before you "fix" it, so
   the fix is faithful and not a fudge that happens to match on this dataset.
6. **Pin the resolved boundary.** Distill each differential probe into a
   permanent unit test that pins the *reference form* (e.g. the p-value is
   `1 - mean(|r| < s)`, including the boundary case), and add a **durable
   benchmark** (`benchmarks/cases/<name>.py`) that re-runs the reference live and
   cross-checks the end-to-end output. The scratch probes are scaffolding; the
   unit test + benchmark are the standing guard.

## Lessons (learned the hard way)

- **Audit your own harness first.** The comparison scaffold can be the bug. A
  driver that did `T <- length(y)` silently shadowed R's built-in `T` (=`TRUE`),
  corrupting `bs(intercept=T)` and inventing a phantom disagreement. If the
  reference suddenly disagrees with *itself* across two runs, suspect the
  harness, not the library.
- **Algebraically equal ≠ bit-for-bit.** `1 - mean(x < s)` and `mean(x >= s)`
  differ by one ULP at a discrete threshold; the inversion's `>= valid_p` test
  then includes/excludes a boundary point and the interval width jumps ~13%.
  Match the reference's *exact* expression, not a tidier equivalent.
- **Estimators have method-dependent roots.** statsmodels' default state-space
  AR(1) ML and R's `arima` (CSS-ML) converge to *different* coefficients on a
  near-unit-root series; `innovations_mle` reproduces R's. When a plug-in
  (bandwidth, tolerance, penalty) is fed by a sub-estimate, the sub-estimate's
  *method* is part of the contract.
- **Near-singular truncation is λ-dependent.** A pseudo-inverse cut on a raw
  rank test deviates from `MASS::ginv`'s cut on the *penalised* eigenvalue once a
  ridge floor lifts the borderline direction — match the tolerance the reference
  actually applies.
- **Mind the achievable discrete level.** A short pre-period caps the conformal
  level (the finest is `2/(T0+1)`); the reference errors or coarsens there, and
  the comparison must use the same achievable α, not a nominal 0.05.
- **Isolate the disagreement to a *scalar*, then find the line that computes
  it.** When end-to-end numbers are close-but-off, do not sweep hyper-parameters
  hoping to land the match — that is guessing, and it can "fix" the wrong thing.
  Instead collapse the gap onto one constant (force a candidate value and watch
  the whole answer snap into place: if forcing `sdx = 0.07030654` makes every
  downstream number match to <1%, the *entire* discrepancy is that one scalar),
  then go read the reference's source for where that scalar is born. The PPSCM
  covariate `sdx` was a raw pooled-outcome sd in mlsynth vs
  `sd(X[[1]][is.finite(trt)])` in augsynth (multi_synth_qp.R:98) — the sd over
  the treated rows of the *first cohort's residual* block. No amount of formula
  guessing found it; reading the one line did, in seconds, once the scalar was
  isolated.
- **Dump the reference's intermediate, do not re-derive it.** You have R and
  Python side by side — use R to emit the exact object the reference feeds into
  the next step, load it in Python, and diff element-by-element. `trace(pkg:::fn,
  exit = quote({ ... }), print = FALSE)` injects a dumper at function exit with
  every local in scope; `saveRDS(list(X = as.matrix(X), trt = trt, sdx = sdx),
  path)` round-trips a clean object (prefer RDS over CSV — a `dgeMatrix`/`Matrix`
  or a *list* of matrices silently mangles through `write.csv`, and
  `as.matrix(a_list)` yields a 30×1 array-of-lists that looks like data but
  isn't). Diffing augsynth's scaled covariate matrix against ours showed the
  ratio was a *constant* (`aug / ours ≡ 0.07031`), which proved our z-scoring
  was already bit-exact and localised the whole gap to that one multiplier.
- **`X` may be reassigned before the line you care about.** The value a variable
  holds at function *exit* (what a naive trace dumps) is not necessarily its
  value at the interior line that computed your quantity — `multisynth_qp`
  rebinds `X` from a per-cohort list to donor sub-blocks between entry and exit.
  Read the source to confirm *which* binding feeds the scalar; when in doubt,
  trace the tracer's own value against the reference's reported number (the
  reported `sdx` matched `sd(X[[1]][...])`, not `sd(X)`).
- **When the reference has an *option*, run the reference under *both* settings
  before you conclude anything.** A close-but-off band is ambiguous: our impl
  might have a bug, or it might be faithfully implementing a *different* option
  than the one the reference run used. Generate the reference under each setting
  of the suspect flag and see which our output matches. mlsynth's SCPI band was
  ~15% off the `scpi` tutorial — but running `scpi` under both
  `cointegrated_data=False` and `True` showed we matched `False` to
  Monte-Carlo error and the tutorial had used `True`. That reframed the task
  from "debug a discrepancy" to "implement a missing option", and told us
  exactly which component moved (out-of-sample `e`, the levels-vs-differences
  seam) — no bug hunt required.
- **Read the reference's source to find the seam — it need not be R.** The
  differencing that `cointegrated_data=True` applies is not in the paper; it is
  in `scpi_pkg`'s `funs.py` (`u_des_prep` / `e_des_prep`): difference the donor
  design `B -> ΔB`, drop the first (now-NaN) pre-period via `complete_cases`,
  and bridge the predictand with `ΔP[0] = P[0] - B[T0-1]`. Porting *that*
  expression — not a plausible equivalent — reproduced both bands. A pip
  package is as readable as an R kernel; open it.

## Worked example — the SPSC conformal bands

`mlsynth`'s SPSC conformal intervals ran ~13% too wide and were flat for a
time-varying ATT, vs `qkrcks0218/SPSC`. Walking the seams pinned **six** stacked
causes — none visible from `conformal.py` alone, because mlsynth agreed with
*itself* perfectly:

| Reference unit            | mlsynth unit                       | Verdict                                            |
| ------------------------- | ---------------------------------- | -------------------------------------------------- |
| `Spline.Trend`            | `_build_detrend_matrix`            | match (1e-16)                                      |
| `MASS::ginv`              | `_ridge_ginv`                      | fixed — cut on `s² + 10^λ`, not a raw rank test    |
| `CV.lambda`               | `_cv_lambda`                       | match (same λ)                                     |
| `arima` AR(1) → bandwidth | `_ar1_params`                      | fixed — `innovations_mle` matches R's root         |
| `HAC.Meat` → `Scale`      | `_scaled_detrend_basis`            | refit must run on the *rescaled* basis             |
| `Calculate.PValue`        | `_conformal_pvalue`                | fixed — `1 - mean(<)`, the ULP that set band width |
| narrow-grid refinement    | `interval_for`                     | per-period SE grid + `10*unit` edge extension      |

The end state is pinned by unit tests (the p-value form incl. the boundary ULP)
and the `spsc_prop99` durable benchmark, which now cross-checks the conformal
LB/UB against live R — so the six-cause bug can never silently come back.

## Worked example — CTSC vs `pgsc` (the pre-flight catch)

`mlsynth`'s `CTSC` is Powell's generalized synthetic control; Philip Barrett's
`pgsc` R package is "the" reference implementation. Mapping the very first seam —
the objective — showed an immediate "disagreement": `pgsc` optimizes a *single
shared* coefficient `b` across all units, while `CTSC` fits *per-unit* slopes
`b_i` and averages them (`α^AE = Σ π_i α_i`). The tempting conclusion was a
`CTSC` bug. It was the opposite. **The reference implements a different edition
of the paper.** Powell's 2017 working paper (which `pgsc` and its vignette cite)
used a shared `α₀`; the published 2022 JBES version's baseline is the per-unit
`α_i` with an average-effect summary — exactly what `CTSC` implements (its
docstring cites Powell 2022). The shared-`b` form survives only as the published
paper's §3.3.3 "homogeneous effects" *simplification*. Had we "fixed" `CTSC` to
match `pgsc` bit-for-bit, we'd have regressed it *away* from the paper it
correctly follows.

Once the version skew was understood, the comparison was reframed as
corroboration on the vignette's homogeneous DGP (true `b = (1,2)`), where both
estimators are consistent for the same truth:

| Estimator | `CTSC` (published, per-unit AE) | `pgsc` (2017, shared `b`) | truth  |
| --------- | ------------------------------- | ------------------------- | ------ |
| one-step  | `[0.886, 1.782]`                | `[0.874, 1.897]`          | `(1,2)`|
| two-step  | `[0.997, 1.992]`                | `[0.987, 1.993]` (aggte)  | `(1,2)`|

The two-step estimates agree to ~1%, both recovering the truth, with the residual
gap explained by per-unit-average vs jointly-shared — not a bug in either. The
lesson: the pre-flight version check (recipe step 0) is not optional; here it was
the entire finding.

## Worked example — PPSCM auxiliary covariates vs `augsynth` (trace the seam)

`PPSCM`'s new covariate mode (augsynth::multisynth Sec 5.2) fit *directionally*
right but landed ~15% off the live reference (`nu` 0.2415 vs 0.2244, ATT −0.011
vs −0.019). The seam walk, and the order that made it tractable:

1. **Prove the untouched path is bit-exact first.** With no covariates, PPSCM
   already matched augsynth to the digit (`nu` 0.2733, both L2s identical). That
   localised the entire bug to the *new* covariate term — the outcome machinery
   was not suspect.
2. **Dump the reference intermediate, diff element-wise.** Traced
   `multisynth_qp` to `saveRDS` the scaled covariate matrix `Z_scale`. `aug /
   ours` was a *constant* `0.07031` across all 47×2 entries → our control
   z-scoring was already bit-identical; the whole gap was one scalar multiplier.
3. **Confirm the scalar is the *entire* gap.** Monkeypatched our scaler to force
   `sdx = 0.07030654`; every downstream number snapped to the reference (<1%).
   Now it was a one-line hunt, not a model debug.
4. **Read the source for where the scalar is born.** `sdx <-
   sd(X[[1]][is.finite(trt)])` (multi_synth_qp.R:98) — sd over the treated rows
   of the *first cohort's residual* block, not the raw pooled outcome sd we used.
   Replicating that on mlsynth's `res[first_cohort]` reproduced `0.07030654`
   bit-for-bit.

Pinned by `test_ppscm_covariates.py` (differential vs a captured live run) and
the `ppscm_paglayan_covs` durable benchmark. The lesson compounds the recipe:
isolate to a scalar → dump-and-diff to prove where it is → read the exact source
line → replicate that expression, not a plausible equivalent.

## Worked example — SCPI cointegration vs `scpi_pkg` (which spec are we?)

mlsynth's `VanillaSC(inference="scpi")` reproduced the `scpi` prediction bands on
one panel but sat ~15% wide on the Mendez German-reunification tutorial. The
temptation is to debug our sampler. The disciplined path was shorter:

1. **Split point from interval first.** The simplex weights matched `scpi` to
   4 dp (Austria 0.2911, USA 0.2728, …). So the synthetic control was identical;
   only the *bands* differed. That localised the gap to the uncertainty model,
   not the fit.
2. **Run the reference under both settings of the suspect option.** The tutorial
   set `cointegrated_data=True`. Regenerating `scpi`'s band under *both* `True`
   and `False` showed mlsynth matched `False` to Monte-Carlo error (mean width
   diff 0.10) and was far from `True` (0.87). Verdict: not a bug — a missing
   option. mlsynth only implemented the levels model.
3. **Split the band into its components to see what moves.** Comparing the
   in-sample (`w`) and out-of-sample (`e`) pieces separately showed cointegration
   shifts the in-sample term a little (~0.1) and the out-of-sample term a lot in
   the far-post years — the levels-vs-differences extrapolation.
4. **Read the reference's source for the exact transform.** `scpi_pkg`'s
   `funs.py` (`u_des_prep`/`e_des_prep`): difference the donor design `B -> ΔB`,
   drop the first (NaN) pre-period via `complete_cases`, predictand bridge
   `ΔP[0] = P[0] - B[T0-1]`. Ported verbatim; a standalone prototype hit the
   `scpi` `True` band (mean diff 0.04) before touching the library.

Pinned by `test_scpi_cointegration.py` (matches both specs; the levels default is
a byte-identical regression guard) and the `scpi_germany_pi` durable benchmark.
Lesson: a close-but-off *interval* against a configurable reference is usually a
spec question ("which option are we?"), not a numerics bug — answer it by running
the reference under each option before you open a debugger.

---

# Core Testing Philosophy

The architecture of `mlsynth` is intentionally layered:

| Layer               | Responsibility         |
| ------------------- | ---------------------- |
| Helpers / utilities | Numerical computation  |
| Estimators          | Pipeline orchestration |
| Results objects     | Stable API contracts   |
| Plotters            | Visualization          |

Tests should respect these boundaries.

---

# Layered Testing Architecture

## Layer 1 — Numerical / Utility Helper Tests

These tests validate low-level numerical and optimization behavior.

### Scope

Examples include:

* optimization helpers
* SCM solvers
* penalty functions
* inference kernels
* branch-and-bound routines
* matrix transforms
* conformal inference methods

### Primary Goals

Validate:

* convex feasibility
* numerical finiteness
* dimensional correctness
* optimization convergence
* stability near boundaries
* singularity handling
* degeneracies

### Preferred Assertions

Good:

```python
assert np.isfinite(value)
assert prob.status == cp.OPTIMAL
assert np.allclose(...)
```

Preferred:

```python
assert np.isclose(weights.sum(), 1)
```

Avoid brittle floating-point equality:

```python
assert weights[3] == 0.42184721
```

Optimization solutions may differ across:

* solvers
* platforms
* tolerances
* implementations

Tests should validate invariants instead.

---

## Layer 2 — Data Utility Tests

These tests validate panel-data integrity and identification assumptions.

### Scope

Examples include:

* `balance`
* `dataprep`
* `logictreat`
* proxy preparation utilities
* cohort construction
* donor pool generation

### Primary Goals

Validate:

* strongly balanced panels
* treatment timing logic
* sustained treatment assumptions
* donor availability
* proper reshaping
* identification validity
* malformed input detection

### Important Principle

Data utility tests enforce econometric assumptions *before estimation begins*.

Examples include:

* no donor units
* no pre-treatment periods
* unsustained treatment
* duplicate observations
* invalid treatment matrices

---

## Layer 3 — Estimator Integration Tests

Estimators in `mlsynth` are orchestration layers.

They coordinate:

* data preparation
* optimization
* inference
* plotting
* result assembly

They should NOT contain heavy numerical logic.

### Scope

Examples include:

* `SCDI.fit()`
* `LEXSCM.fit()`
* `SDID.fit()`
* `PROXIMAL.fit()`

### Primary Goals

Validate:

* successful end-to-end execution
* helper coordination
* branching behavior
* config parsing
* result assembly
* exception translation

Estimator tests should validate:

```python
results = estimator.fit()

assert results is not None
assert results.summary is not None
```

Estimator tests should NOT:

* duplicate helper algebra tests
* re-test optimization primitives
* verify internal matrix calculations

Those belong in helper tests.

---

## Layer 4 — Public API Contract Tests

These tests validate the external user-facing API.

### Scope

Examples include:

* package imports
* estimator constructors
* results object structure
* plotting interfaces
* serialization behavior
* reproducibility

### Examples

```python
from mlsynth import SCDI
```

Validate:

* imports work
* public interfaces remain stable
* outputs expose expected fields
* metadata dimensions align

### Result-contract conformance (`test_result_contract.py`)

The two-family result contract (see `agents_results.md`) is machine-checked by
a shared, parametrized harness. Every migrated estimator is added to the
`OBSERVATIONAL` (or design) list; the harness asserts it returns an
`EffectResult`/`DesignResult`, populates the standardized sub-models, and that
the flat accessors resolve. Lessons from wiring up the first batch:

* **The `fitted` fixture is module-scoped and cascades.** A single estimator
  whose `fit()` *errors* during collection fails **every** conformance test,
  not just its own param. Before adding an estimator to the list, run its fit
  in isolation and confirm the config is accepted — a missing required field
  (e.g. a spatial matrix) surfaces as a wall of unrelated red.
* **Estimators needing non-standard inputs can't join the single-`df` loop.**
  The harness feeds one canonical long panel. Estimators that require a
  two-level panel (MLSC), a spatial weight matrix (SpSyDiD), or at least one
  predictor (SparseSC) cannot be parametrized into it — pin a **dedicated
  in-file** `test_two_family_result_contract` in the estimator's own test file
  instead, asserting the same surface against a fixture that supplies the
  special input.
* **Pass cheap, deterministic config via the param's `extra` dict** so the
  conformance fit stays fast and reproducible: a fixed penalty
  (`{"lambda_": 0.5}`), few EM iterations (`{"d": 2, "n_em_iter": 2}`), or
  explicit lags (`{"outcome_lag_periods": [1, 2]}`).

### Frozen-result tests: `ValidationError`, and the accessor trap

Migrated result objects are frozen **pydantic** models, so mutation raises
`pydantic.ValidationError` — update any test that expected
`dataclasses.FrozenInstanceError`. **Trap:** the flat fields (`att`,
`counterfactual`, `gap`, `pre_rmse`) are now inherited **read-only properties**
with no setter, so assigning to them raises `AttributeError`, *not*
`ValidationError`. To assert immutability of the model itself, mutate a real
**field** (e.g. `res.aite = ...`), not an accessor.

---

# Root-Cause Analysis: the five whys as a test ladder

Every failure in this library gets diagnosed the same way, and the diagnosis is
written down as tests. This section is the procedure.

The vocabulary is already in place. An *incident* is the symptom that alerts
someone; a *failure* is the execution that produced it; a *fault* is the thing in
the artifact; an *error* is the mistake a person made. Root-cause analysis is the
walk from incident back to error, and the rule here is that each step of that
walk leaves a test behind. A fix with no ladder under it is a fix to a symptom.

## Why a ladder and not a fix

The reason to formalise this is that the top of the ladder lies. The quantity a
reader checks first -- the headline estimate -- is usually the quantity least
sensitive to the defect, because estimators are built to be stable in exactly
that number. A fault can move every donor weight and leave the ATT alone. So
"the number looks right" is not evidence, and a suite that asserts only the
number is not a suite. The worked example below is that situation exactly.

## The ladder

Each rung is a question, and each question has an instrument that answers it.
The rungs are ordered from symptom to cause, so a failure at rung *k* means rungs
below *k* have not been ruled out yet.

| Rung | The why | What it asks | Instrument |
| --- | --- | --- | --- |
| 0 | Why did the analyst notice? | Which reported quantity looks wrong? | smoke / Layer 4 contract |
| 1 | Why is that quantity wrong? | Which *other* outputs moved with it? | example tests on the result object |
| 2 | Why did those outputs move? | Which term, step or branch produced them? | Layer 1 unit tests on the component |
| 3 | Why was that step allowed to do it? | Which invariant does the behaviour violate? | `hypothesis` property tests |
| 4 | Why did the input reach it? | Which contract was never enforced? | edge and failure tests, config validators |
| 5 | Why did nobody notice? | Would the suite have caught this? | mutation, semantic or `cosmic-ray` |

Rungs 3 and 5 are not decoration, and they are the two that get skipped.

Rung 3 asks which invariant the behaviour violates, and the answer belongs in a
`hypothesis` property. Reaching it with one fixture finds the symptom at one
input; the cause is a statement about the domain, and a diagnosis that cannot be
stated as a property has not reached rung 3. A fixture that fails to reproduce a
defect is evidence that the fixture does not reach the fault, not that the code
is sound.

Rung 5 asks whether the corrective action worked. A fix whose mutant survives
has not been verified; it has been asserted. Add the mutant to
`tools/mutation/targets.toml` with a `models` line naming the defect it stands
for, and confirm it is killed. Where the diagnosis found several causes, each
gets its own mutant: one mutant for a ladder with three causes leaves two of
them unpinned.

Rungs branch. One why can have several answers, and each answer is its own
descent -- the malformed objective below has two independent faults that both
reach rung 3. Follow every branch; a ladder with one rung per level is usually a
ladder that stopped at the first plausible story. The next section makes that
branching systematic instead of opportunistic.

## Properties over the whole domain

A property draws its input from the domain of the function, and the domain is
every argument, not only the data. The supergeo certificate's properties drew
panel sizes, distributions and gaps, and held `lo` and `hi` at their defaults;
the heuristic it calls ignored both, and every property passed. Five rules:

1. **Every argument is drawn.** Each parameter takes values across its whole
   range in some property: the defaults, the boundaries, values that equal each
   other where the code compares them (`lo == hi`), and both settings of every
   switch (the heuristic on and off, one thread and several, a gap of zero and
   above zero).
2. **Invalid values are part of the domain, with their own outcome.** -1, 0,
   values on the wrong side of a bound (`hi < lo`), the wrong type and NaN are
   drawn too, and the property asserts the translated `Mlsynth*Error`, never a
   returned value. A property has two outcomes: on a valid input the invariant
   holds against an oracle; on an invalid input the call raises.
3. **Sequences, not only single calls.** Where a function keeps state (a cache,
   a compiled kernel's buffers, a random generator, a module-level setting), a
   stateful property runs calls in random order with random arguments in one
   process and asserts each result equals the same call in isolation
   (`hypothesis.stateful`).
4. **The result checks its own invariants.** Where a result carries a claim that
   can be checked cheaply (a design's groups lie within the size limits; a
   proven lower bound is no larger than the design's cost; weights sum to one),
   the code checks it before returning and raises if it fails. Tests miss
   inputs; a check inside the result does not.
5. **Every forwarding site has a mutant.** "The argument is not passed on" is
   the cheapest defect to make and to model: a call that drops a keyword and
   falls back to the callee's default. Each place a parameter is forwarded to
   another function gets a mutant that drops it, and a property that kills it.

## Breadth: the dependency chain

The rungs above are the depth axis. Used alone they find one cause and stop,
which is the failure mode the anti-pattern list names and the one hardest to
notice, because a single cause always reads as a complete explanation.

The breadth axis is the fix. Before descending, write down what the reported
number is a function of, in order, each stage depending only on the ones to its
right:

```
reported number  <-  aggregation  <-  effect series  <-  counterfactual
                 <-  weights  <-  objective + constraints  <-  code / data
```

The chain is what makes breadth finite. Each link has a small, listable set of
ways to be wrong, so at each depth the question stops being "what went wrong"
and becomes "which of these five things went wrong", which is answerable by
test. The standing enumeration for the estimation link is in
`.claude/commands/rca.md`; it runs intercept, simplex constraint, non-negativity
versus strict positivity, objective form, solver status, cheapest first.

Three rules govern the descent.

1. **Clear a link before leaving it.** Record the result for every candidate,
   including the ones that pass. A cleared link is a finding: it is what
   licenses ruling out the whole stage and moving down.
2. **Clearing requires power.** A design where two candidates coincide
   numerically cannot separate them. A single post period makes a total and an
   average the same number, so a units check passes there for a reason that has
   nothing to do with the code being right. Ask what the check would have to see
   in order to fail before believing it passed.
3. **Count the causes, and check the count against the magnitude.** Independent
   faults on different links contribute multiplicatively. Decompose the observed
   error into one factor per link and confirm the factors reproduce it. A ladder
   that reports one cause for a number wrong by a large factor, and cannot say
   where the rest of the factor went, is unfinished.
4. **Position bounds blast radius.** A fault reaches only what is downstream of
   where it occurs, so locating a corruption in the chain settles what it can
   have damaged before any of it is measured. Everything to its left is untouched
   by construction. This retires whole branches of the ladder at no cost, and it
   is the cheapest step in the procedure: it is a question about line order, not
   about the estimator.

The number of causes is itself a measured quantity, not something read off the
source. Two suspicious things on one line may be one fault with two symptoms;
the way to find out is to correct each independently and see what moves.

## Confirming you have reached the bottom

Two questions, both of which must answer *no*:

* Would the failure still have occurred if this cause were absent?
* Will the failure recur if this cause is corrected and nothing else changes?

If either answers *yes*, the cause is a contributing factor and the ladder
continues. In practice the bottom rung is almost always a fault of omission --
an invariant nobody wrote down -- which is why rung 3 and rung 5 are where the
real causes live. Faults of commission are found by running the code; absent
assertions are not, and no amount of running finds them.

## The ways this goes wrong

The failure modes of the procedure itself, in the order they are usually hit:

* **Stopping at the incident.** Writing the fix from the reported number alone.
  The number is the thing least likely to move.
* **Taking the docstring's word for it.** A comment saying what the code does is
  hearsay from someone who was not present at the failure. Read the executed
  path -- the objective actually built, the solver actually called.
* **Skipping the obvious candidates.** Constraints, signs and solver status take
  a minute each to check. Skipping them turns the rest of the diagnosis from an
  elimination into a guess, because nothing licenses ruling the stage out.
* **Descending past a link that was never cleared.** Moving to the objective
  before establishing that the constraints are the ones the method specifies
  leaves an untested stage above the one being blamed.
* **Clearing a link on a design with no power.** A check that could not have
  failed under this specification has not passed.
* **Reporting one cause without accounting for the magnitude.** If the number is
  wrong by a factor of sixty and the cause found explains five, the ladder is
  unfinished.
* **Diagnosing only what surfaced.** A defect found on one estimator usually
  lives in a shared helper; check who else calls it before scoping the fix.
* **Declaring victory without data.** The corrective action needs evidence, and
  for a test suite the evidence is a killed mutant, not a passing run.

## Worked example: a malformed synthetic control on Basque

The subject is an SCM variant that minimises `||X_t - X_d w||_1 + lam ||w||_2^3`
over the simplex, run outcome-only on Abadie & Gardeazabal's Basque panel
(treated Basque Country, 16 donors, pre-period 1955-1969).

Rung 0 passes. The correct outcome-only SCM gives an ATT of -0.8946 over 1970
onward; the malformed one gives -0.8915, a difference of 0.3 percent. Every
headline claim in the paper survives. On this evidence the estimator ships.

Rung 1 fails. The correct fit puts weight on three donors -- Madrid 0.483,
Baleares 0.311, Rioja 0.206 -- and the malformed one on five, moving 0.18 onto
Cataluna and 0.07 onto Navarra while cutting Rioja to 0.081. For a method whose
output *is* the weights, that is the entire result.

Rung 2 finds two faults, not one:

* The penalty `||w||_2^3` is minimised on the simplex at the uniform vector, so
  it rewards spreading weight out. Sweeping `lam` confirms the direction: the
  effective support `1 / sum(w^2)` runs 3.29, 3.65, 5.47, 15.98, 16.00 as `lam`
  goes 1e-2, 1, 1e2, 1e4, 1e6. At the top the synthetic control is the simple
  average of all 16 donors. It is an anti-sparsity term wearing a regulariser's
  name.
* The fit loss is `norm1`, not `sum_squares`. That is a different estimand, and
  it separates from the correct one on a pre-period carrying a single outlier.

Rung 3 is where the ladder pays. Both faults violate an invariant nobody wrote
down: the fit loss is homogeneous of degree one in the outcome while the penalty
is homogeneous of degree zero, since `w` lies on the simplex whatever the units.
Their ratio therefore scales as `1/c` when the outcome is multiplied by `c`, and
the estimator is not equivariant to a change of units. Measured on the same
panel, the number of selected donors goes 16, 9, 8, 5, 5, 4, 4 as the outcome is
scaled by 1e-3, 1e-2, 0.1, 1, 10, 1e3, 1e5. GDP in millions and GDP in thousands
give different synthetic controls. The same asymmetry makes the answer depend on
the length of the pre-period, because the `norm1` sum grows with `T_pre` and the
penalty does not: effective support runs 3.15, 3.43, 3.65 at `T_pre` of 5, 10,
15.

Rung 4: `lam` is an absolute constant with nothing normalising it against the
scale of the fit loss, and the docstring's instruction to "use a conic-capable
solver" is a comment, not an argument -- `problem.solve()` takes whatever the
default is. Neither is checked anywhere.

Rung 5, the root: the suite asserted the ATT, and the ATT is the one quantity
this fault does not move. The invariant that separates the correct estimator from
this one -- scale equivariance -- was never asserted, so no execution of the code
could reveal it. Both confirmation questions answer *no*: with an equivariance
property in place the fault fails at authoring time, and with equivariance
asserted for every estimator whose output is interpreted, the class of fault
stops recurring.

The corrective action is therefore not "fix the penalty". It is: assert scale
equivariance as a property test wherever weights are interpreted, and add a
mutant that reintroduces a scale-dependent regulariser to confirm the assertion
notices.

Rung 5 repays the effort twice over, and the second time is the instructive one.
A mutant that puts an unnormalised ridge on the simplex Gram dies to the
equivariance property, which is the result the ladder predicts. A mutant that
normalises the same ridge by the Gram trace survives it -- and has to, because
both sides of a scale comparison carry the normalised term, so the comparison is
satisfied while the fit is wrong. That is the argument in "Two of them are
complements", arrived at from the other direction: a property test cannot reach a
fault that respects the property. Only an absolute pin can, which on Basque means
the replication cases that fix the weights themselves.

Magnitude decides which rung sees a fault, so measure it instead of assuming.
Sweeping the normalised ridge on that panel moves the effective support 2.68,
2.68, 3.78, 5.20, 10.36, 15.74 at relative sizes of 0, `1e-6`, `1e-4`, `1e-2`,
`1e-1`, `1`. At `1e-6` nothing observable changes and the mutant is equivalent --
record it as such and retire it. A floor set at half the donor pool bites only on
the last two. Everything between changes which units the fit rests on while
clearing every property in the file. Knowing which rung a class of fault is
visible from is the point of building the ladder instead of guessing at a fix.

## Worked example: a hand-rolled synthetic control on Proposition 99

Basque shows the depth axis on a fault that hides. This one shows the breadth
axis on a fault that does not hide at all, and is still misdiagnosed by a ladder
that only descends.

The subject is a short outcome-only SCM: weights on the simplex, no covariates,
run on the Proposition 99 panel (`basedata/P99data.csv`, California treated, 38
donor states, 1970-2000, intervention 1989).

Rung 0 fails for once. The reported treatment effect is `-1176.00` against a
literature band of roughly `-14` to `-22` packs. The ratio is `60.28`, and that
number is the instrument for the rest of the ladder.

The chain: reported number <- aggregation <- weights <- objective <- code.

**Aggregation.** One candidate: the reported scalar is not the estimand its name
claims. It fails. The field is called `average_treatment_effect` and is assigned
`np.sum(post_effects)` over 12 post periods. Correcting only this gives `-98.00`.
Factor: `12.0000`.

**Estimation.** Five candidates, cheapest first, four of them cleared:

| # | Candidate | Result |
| --- | --- | --- |
| 1 | intercept fitted where the formulation forbids one | cleared -- the program holds 38 donor weights and no constant |
| 2 | simplex constraint missing or misstated | cleared -- `cp.sum(weights) == 1`, and `sum(w) = 1.0` at the solution |
| 3 | non-negativity strengthened to strict positivity | cleared -- `weights >= 0`, and `w = 0` is attained for 37 donors |
| 4 | objective is not the one the method specifies | FAILS |
| 5 | solver returned without converging | cleared -- `problem.status` is `optimal` |

Candidates 1, 2, 3 and 5 are the ones people skip because they are obvious. They
are also the ones that take a minute each, and skipping them is what makes the
remaining diagnosis a guess instead of an elimination. Clearing them is what
licenses the claim that the objective is the only estimation-stage fault.

**The objective, and how many faults it carries.** The line is
`cp.Minimize(cp.sum(residuals))`. Reading it suggests two independent defects --
the criterion is signed, and it is linear in `w`, so on a simplex the optimum is
a vertex. Correcting each independently settles it:

| objective | ATT | pre-RMSE | donors carrying weight |
| --- | --- | --- | --- |
| `cp.sum(r)` as written | `-98.00` | `133.52` | 1 (New Hampshire 1.00) |
| `cp.sum(cp.abs(r))` | `-19.81` | `1.76` | 6 |
| `cp.sum_squares(r)` | `-19.51` | `1.66` | 6 (Utah .39, Montana .23, Nevada .20) |

Taking absolute values recovers essentially the whole answer, so the vertex
collapse is a symptom of signedness and not a second fault. One cause, two
symptoms. The remaining `L1` versus `L2` gap is `0.30` packs and is an estimand
choice, not a defect. The reading was wrong about the count and the test was
right, which is the third rule above in action.

What signedness does is invert the criterion relative to fit. On this panel the
sum of residuals scores its own optimum at `-2496.80`, where the pre-period RMSE
is `133.52`, and scores the least-squares weights at `-1.95`, where the RMSE is
`1.66`. It strictly prefers the fit that is eighty times worse, because negative
residuals are rewarded without bound inside the simplex. The solution is a fixed
selection rule -- take the donor with the largest pre-period mean, here New
Hampshire at 247.62 packs against California's 116.21 -- that never consults the
shape of the treated series. Factor: `98.00 / 19.51 = 5.0231`.

**The count checks out.** `12.0000 x 5.0231 = 60.28`, which is the ratio rung 0
measured. Two causes, on two links, accounting for the whole discrepancy with
nothing left over. Either one alone leaves a wrong number that still looks like
an answer: fix the aggregation and the estimate is `-98.00`; fix the objective
and it is `-234.16`. Both are the kind of number a reader argues with instead of
rejecting.

**Rung 5.** Neither fault is reachable from the ATT alone, and neither needs a
clever instrument. A units assertion -- the reported scalar equals
`post_effects.mean()` -- kills the first. A pre-period fit assertion -- RMSE
within a small multiple of the donor pool's own dispersion -- kills the second,
and would also have caught the collapse to one donor. Both are absent, so both
faults are faults of omission, and the mutants that reintroduce them
(`sum_squares` to `sum`, `mean` to `sum`) survive any suite that checks only that
the ATT is finite and negative.

## Worked example: a corruption with no blast radius

Prop 99 shows two faults compounding. This one shows the opposite -- a fault
that looks alarming, damages nothing, and is accompanied by a hypothesis about
the cause that is wrong on every count.

The subject is an outcome-only SCM on simulated data (20 donors, 100 periods,
intervention at 70, true effect 5.0, noise 0.5), reported by its author as: the
ATT is biased, the fit is off, and the weights are the problem. It prints

```
ATT    : 4.7760          (true per-period effect 5.0)
RMSE   : 7.0606          (noise_std 0.5)
Weights: [1. 1. 1. 1.3665 1. 1.1297 ...]   min 1.0, sum 21.0
```

The weights are visibly wrong -- non-negative weights on a simplex cannot have a
minimum of 1 and sum to 21 -- so the stated hypothesis has something going for
it. Position settles it anyway, and settles it first:

```python
fitted = y_donors @ weights.value          # line N
...
return {"weights": weights.value + 1, ...} # line N+3
```

The corruption is downstream of every quantity computed from the weights.
`fitted`, and therefore the ATT and the residuals, are computed from
`weights.value` before the `+1` exists. Nothing to the left of the return can
have moved. That is one reading of line order, and it eliminates the entire
weights branch before a single seed is run. Had the same `+1` been applied one
line earlier the ATT would be `5.989` instead of `4.7760`, which is the measure
of how much position matters.

The estimation link then clears on all five candidates: no intercept,
`cp.sum(weights) == 1` with the solution summing to 1.0000, `weights >= 0` with
17 of 20 donors at exactly zero, `cp.sum_squares` as the objective, and a solver
status of `optimal`. The solver weights are donor 12 at 0.5038, donor 3 at
0.3665, donor 5 at 0.1297 -- a well-behaved sparse solution.

So both stated symptoms dissolve. Over 400 seeds the estimator's bias is
`-0.0087` with a Monte Carlo standard error of `0.0074` and an ATT standard
deviation of `0.1490`; the reported 4.7760 is 1.45 standard deviations below the
mean, an ordinary draw. The true pre-period RMSE is `0.8439` against a
cross-seed mean of `0.7234`.

One cause survives, and it is neither of the two the author named:
`np.sqrt(np.sum(pre_residuals ** 2))` is a residual 2-norm, not a root mean
square. The missing division by `T0` inflates 0.8439 to 7.0606, a factor of
8.3666, which is `sqrt(70)` to four decimals. Against a noise floor of 0.5 that
is the difference between a fit nobody questions and a fit that looks broken --
and it is the whole reason the weights came under suspicion.

Two lessons, and the second is the one that generalises. The reporter's
hypothesis about which link is at fault is evidence about where they looked, not
about where the fault is; the ladder owes it the same treatment as any other
candidate, which here means clearing the estimation link on its merits and
finding it clean. And a value being wrong is not the same as a value doing
damage. The `+1` is a real fault and belongs in the fix, because a returned
weight vector that violates the constraints the solver was given is a defect
whatever it touches -- an assertion that `results["weights"].sum() == 1` kills
it, and would have killed it wherever on the return path it appeared. It is
simply not the reason any number is wrong.


## Worked example: five wrong fixes before the right diagnosis

The three examples above each reach a cause. This one is about the walk, because
the walk took five wrong turns and every one of them was a measurement that came
back the opposite of what the hypothesis predicted. A ladder earns its keep by making wrong turns cheap and legible, not by going
straight down.

The subject is `SparseSC` on Vives-i-Bastida's Proposition 99 specification. The
method fits predictor weights `v`, the donor weights solve a simplex QP under
the metric `diag(v)`, and `lambda` is selected on a held-out block. The paper
reports an ATT of `-18.5` on its 7-predictor specification and `-18.2` on its
40-predictor one, and the near-equality is the paper's own claim: the estimate
survives widening the predictor set.

**Rung 0 half-passes, which is the worst case.** The k=7 fit gives `-18.852`
against `-18.5`, close enough to read as correct. The k=40 fit gives `-29.035`
against `-18.2`. One specification agrees and the neighbouring one is off by
more than half the effect, so the estimator cannot be dismissed or trusted.

**Position clears five links in one measurement.** The chain is

```
ATT  <-  aggregation  <-  gap  <-  counterfactual  <-  donor weights w
     <-  inner QP + v  <-  outer solve  <-  lambda selection  <-  data
```

Feeding the author's own stored `v` vectors through this pipeline returns
`-18.538` at k=7 and `-18.206` at k=40, reproducing both published figures. That
single run clears ingestion, the inner QP, the counterfactual, the gap and the
aggregation: given the right `v` everything downstream is right. Whatever is
wrong is at or above the outer solve. Two hypotheses died here that had already
cost measurements, and both were readable, not measurable:

* *The augmented predictors carry missing values that corrupt selection.* Wrong.
  Reading `setup._per_unit_pre_means` shows the per-unit pre-treatment mean
  collapse handles NaN exactly as Synth's special predictors do. Retracted.
* *The outer objective is evaluated on the wrong block.* Wrong, and a one-line
  check on the config would have said so: `outer_loss_window` already defaulted
  to `"training"`, matching the driver. The module docstring said `"validation"`
  was "(default, paper)", so this was a fault -- in the docstring, which is the
  anti-pattern about taking a comment's word for it, arriving by the back door.

**Rung 2 localises it and the number is large.** At k=40 L-BFGS-B, Nelder-Mead
and basinhopping from the driver's start all return a training loss of exactly
`77.4199`, where the author's `v` sits at `1.4495` -- a factor of 53. Three
method families agreeing on one value is not a coincidence, it is a description
of the landscape.

**Rung 3: why that point is stationary.** On a face of the simplex where
`|A|` donors are active, `w*(v)` has `|A| - 1` degrees of freedom, so the
envelope gradient carries no information about the donors that are out, and at
`|A| = 1` it is identically zero. Such points are cheap to reach and the cold
start reaches one: the k=40 solve sits on two donors.

Now the wrong turns, in order.

**Wrong turn 1: search over supports.** If the optimum is a corner, drop the
continuous `v` and do forward stepwise selection over predictor subsets. Built
with three scoring rules. Falsified by inspecting the author's own answer: his
k=40 `v` is *dense* -- no entry below `1e-6` of the maximum, the top three
carrying 58% of the L1 mass, a dynamic range of 1244. Indicator supports reach a
training loss of 20 to 32 against `1.4495`, and no truncation of his own vector
does better. The premise came from the k=7 vector, which does collapse onto one
predictor by roughly `1e5`. Generalising the k=7 geometry to k=40 was the error,
and reading the k=40 vector before building the search would have caught it.

**Wrong turn 2: penalise the dispersion of `log v`.** The paper's `lambda ||v||_1`
is not scale-invariant while `w*(cv) = w*(v)` is, so the penalty only bites
through whichever predictor was pinned at 1 -- a real defect, and the proposed
replacement was a scale-invariant dispersion penalty. Falsified by shrinking a
solution along `v(t) = exp(t log v)`: the held-out MSE stays near 30 for `t` in
`[0.8, 1.0]` and *rises* to 95 at the dispersion the author's vector has. His
solution differs in direction, not magnitude, so a penalty that only controls
magnitude cannot steer to it. The scale-invariance criticism stands; the fix
built on it does not.

**Wrong turn 3: smooth the inner QP and anneal.** Ridge continuation on
`H + eps I` keeps every donor interior so the gradient stops being blind. The
first implementation changed nothing, and the reason is the invariance again:
L-BFGS-B simply inflated `v` until `H(v)` swamped `eps I`. Pinning the scale is
what makes the ridge bite -- and then *which* scale is pinned decides the
outcome. Normalising the arithmetic mean holds `trace(H(v))` at the ridge's own
scale for the whole path, so the smoothing never releases: 25 of 30 starts froze
at the uniform-`w` solution, median training loss equal to the maximum.
Centring `log v` lets `trace(H)` grow as structure develops and reaches
`0.7128`. Same idea, two normalisations, a factor of 260 between them.

**Wrong turn 4: restarts will make the fast gradient safe.** The envelope
gradient is 70x cheaper in inner-QP calls. The docs kept the finite-difference
default on the grounds that the clean gradient "settles on a much worse critical
point that even multi-start restarts do not escape" -- written before random
restarts existed, so it was re-measured. It got worse with more restarts, not
better: at 12 restarts the fit keeps 10 of 33 predictors at pre-RMSE 4.655; at
24 it drives `lambda*` to **zero**, keeps 27 of 33, and puts the largest donor
weight on Illinois, outside the ADH pool. The documented conclusion was right
for a reason the document did not give.

**Wrong turn 5: screen the draws instead of descending from all of them.** A
descent costs hundreds of inner QPs and evaluating the objective at a draw costs
one, so draw wide and descend narrow. The single-`lambda` measurement was
emphatic: Spearman `+0.65` between the objective at the start and at the end,
and descending from the 4 best-starting draws of 120 reached the same optimum as
descending from all 120, where a random 4 reached 58.9 against 9.7. End to end in
the sweep it lost: `-20.475` at pool-40-keep-6 and `-19.208` at pool-120-keep-8,
against `-18.751` descending all 12. The isolated measurement had no power over
the sweep, because the champion mechanism carries solutions across `lambda` and
a draw's standing at one grid point does not survive that. Rule 2 of the descent
-- clearing requires power -- applies to a lever being adopted exactly as it
applies to a candidate being cleared.

**The bottom: two causes, and the second is about the method, not the port.**

1. *Nothing asserted that the critical point reached was any good.* The sweep
   offered L-BFGS-B four starts that all lie in one region. Corrective action:
   `outer_restarts`, log-normal draws around the cold init, with the per-solve
   ordering asserted and the sweep-level ordering explicitly not asserted,
   because it is false -- a better solve at `lambda_i` becomes the champion for
   `lambda_{i+1}` and can move it into a different basin.

2. *The minimiser of the stated program is not the good answer.* Measured three
   ways. Differential evolution reaches a training loss of `0.6588`, below the
   author's `1.4495`, and returns `-19.536` against his `-18.206`. The
   multi-start prototype at `lambda = 0` reaches `0.7128` with held-out MSE 29.3
   where his vector gives 18.03. And inside the library, the analytic gradient
   with 24 restarts solves the outer problem well enough to drive `lambda*` to 0
   and destroy the predictor selection entirely. The author's published figure
   comes from an `fmincon` run that stopped early; the under-solve is why the
   number is good.

The second cause is not fixable by this library and is not a defect in it. It is
a property of the specification: the penalty, not the optimiser, is what makes
the method work, and finite differences' gradient noise had been acting as an
unacknowledged second regulariser. What the port owes its users is the first
cause fixed, the second documented, and a default that does not sit at an
unexamined edge.

**Rung 5 is where this example earns its place.** The suite asserted the ATT.
The Prop 99 benchmark's tolerance on that ATT had been widened to `+/- 1.75` to
admit both basins, with an inline comment calling the split "a genuine open
problem, left to future work". So the suite had not merely failed to catch the
defect -- it had been taught to accept it, and the note explaining why is the
artifact that made the defect look settled. A widened tolerance with a
paragraph attached is the most durable way to lose a bug, because it reads as
diligence.

Both confirmation questions answer *no* for cause 1: with several starts the
failure does not occur, and with the per-solve ordering asserted it does not
recur silently. For cause 2 the honest answer is that it is not corrected, only
bounded and written down, which is why `outer_restarts` defaults to 4 and not to
the largest number the budget allows.

## Worked example: eight causes behind a certified wrong subset

The examples above end at one cause or two. The next two end at eight and at
seven, and in neither does any single correction remove more than part of the
symptom. Both were found by the blast-radius step of an earlier ladder. The HCW
level defect (issue 1447, pull request 1448) was a failure of one invariant, the
answer does not depend on how the data are stored, and asserting that invariant
on the neighbouring code failed in four more places. The whole ladders are in
the bodies of pull requests 1454 and 1452.

The subject of the first is the HCW method of PDA, `best_subset_select` and
`fit_hcw` in `mlsynth/utils/pda_helpers/hcw/estimation.py`: a branch and bound
over donor subsets, each subset a least-squares fit with a constant, ranked by
AICc. The oracle is one sentence. A least-squares fit with a constant has the
same residuals in any unit, so the ranking of subsets is the same whether a
series is recorded in single units or in billions.

Rung 0 fails, and the failure carries a certificate. On 60 simulated panels (10
donors, 18 pre-periods, three common factors, four donors carrying the signal)
the search matches the brute-force optimum on 60 of 60 as stored. A power of two
is an exact change of unit, and under one:

| change | wrong of 60 |
| --- | --- |
| every series times `2**-24`, `2**-10`, `2**10` or `2**100` | 0 |
| every series times `2**-25` | 16 |
| every series times `2**-26`, and every smaller unit tried, to `2**-600` | 60 |
| every series times `2**400` | raises `LinAlgError` on 60 |
| one donor times `2**-24` | 14 |
| one donor times `2**24` | 40 |
| each donor in its own unit between `2**-20` and `2**20` | 25 |

Every wrong subset came back with `certified = True` and an optimality gap of
zero, and the counterfactual moved by up to 2.8 standard deviations of the
treated series. The certificate is computed from the incumbent and the bounds,
and those are computed from the same cross-products as the subset, so it sits
downstream of the fault and repeats it. A result's claim about itself is
evidence only when it is computed from something the fault does not reach.

The chain:

```
effect, interval, held-out error  <-  gap  <-  refit on the selected donors
        <-  selected subset  <-  incumbent, and pruning against it
        <-  residual at a node;  subtree bound;  visiting order
        <-  cross-products of the centred series  <-  the stored series
certified, optimality gap  <-  incumbent and the smallest bound never reached
```

The ladder's list ends at twelve candidates. Four of them are absolute floors,
and switching those off on main, alone and together, with the 60 panels rerun
each time, gives the first five rows of the table below. The last row brings
the columns to a common size instead. Cells are wrong subsets of 60.

| variant, on main | all `2**-26` | all `2**-40` | all `2**-600` | one donor `2**24` | mixed units |
| --- | --- | --- | --- | --- | --- |
| main | 60 | 60 | 60 | 40 | 26 |
| pivot floor off | 18 | 60 | 60 | 40 | 26 |
| bound floor off | 60 | 60 | 60 | 40 | 26 |
| pivot and bound floors off | 0 | 0 | 60 | 40 | 26 |
| all four floors off | 0 | 0 | 60 | 40 | 26 |
| columns scaled to a common size | 0 | 0 | 0 | 0 | 0 |

(The mixed-unit draw of this script gives 26 where the incident's gives 25.)

The table has three readings that a single descent does not reach.

The obvious cause explains part of the symptom. The first things a reader sees
in the code are absolute floors: `1e-14` on a pivot, `1e-14` on the order key,
and 1 on an eigenvalue. With every floor off, a common unit is right down to
`2**-40`. A common unit of `2**-600` is still wrong on 60 of 60, `2**400` still
raises, one donor in a large unit is still wrong on 40 to 59, and mixed units on
26. A ladder that stopped at the floors would have shipped a fix that passes
every test written at a common small unit.

A masked cause reads as inert. Switching off the bound's floor alone changes no
cell, because the pivot floor has already removed the donors. Switched off with
the pivot floor, `2**-26` goes from 18 to 0 and
`2**-40` from 60 to 0. Switching candidates off one at a time is the cheapest
design, and it has no power against a cause that another one masks. Candidates
are switched off alone and then in sets.

The cause at the level of the arithmetic is the last row. Every tolerance in the
search compares a quantity with the largest eigenvalue or the largest column of
a block, and the block's columns were in whatever units the data came in. With
the columns brought to a common size before the cross-products are formed, every
cell is 0, floors kept or not.

Eight causes, each measured:

1. The pivot floor: a donor whose remaining sum of squares is at most `1e-14` is
   taken as collinear and never fitted.
2. The bound's floor: the rank tolerance of the subtree bound is relative to the
   larger of the largest eigenvalue and 1.
3. The order floor: a donor's own gain is set to zero below `1e-14`, so the
   visiting order depends on the unit.
4. Rank tolerances relative to the largest eigenvalue of a block whose columns
   are in different units.
5. Cross-products of the stored values overflow and underflow.
6. The refit: `lstsq` on the stored columns cuts singular values relative to the
   largest column. Given the right subset, with one selected donor times
   `2**48` the counterfactual moves on 60 of 60 panels.
7. A donor that moves only in its last place is a regressor or a constant
   according to its level. Every donor constant at 0.1 returns a coefficient of
   39.1, fitted to the rounding of the centring.
8. The criterion returns minus infinity for a residual at or below zero, and the
   sign of a rounding residue decides whether a subset that fits exactly is at
   or below zero.

Causes 1 to 5 and 8 act on the subset, 6 on the coefficients given the subset,
and 7 on both. Of the other four candidates, three were cleared, each with its
reason. The certificate's absolute `1e-9` compares a difference of two criteria,
and a unit adds the same amount to both. The relative pivot rule compares a
donor's remaining sum of squares with its own. The warm start reads units only
through cause 4. The fourth, the scorer's floor of 1, is inert, for the reason
given at rung 5.

Cause 8 was on no list when the fix was first written. An existing test of the
held-out error on an exact fit failed on the first version of the fix, and the
failure was a report about main: on panels where three donors reproduce the
treated series exactly, main keeps all three on 33 of 40 as stored and on 451 of
680 across decimal units. The first version had changed which panels the
rounding residue decided, and the test's panel was now one of them. A test that
fails on the fix gets its own incident report before it is read as a
regression.

The first version of the fix was wrong where its own incident table could not
show it. It divided each centred series by the power of two above its length,
which is exact, and every incident cell went to 0. A factor of 100 then changed
the node count on 24 of 60 panels, and the subset a search stopped at 8 nodes
returns on 17, against 2 and 0 on main: the factor moves each column to a
different place between 1/2 and 1, and the order key ties differently. Dividing
by the length itself gives 3 and 0. The incident was built on powers of two
because they are exact changes of unit, and that choice hid the defect of a fix
that was exact only for powers of two. The power-of-two version is kept as a
mutant.

The ablation, the finished fix with one part removed, separates causes from
guards.

| variant, on the fix | all `2**-26` | all `2**-600` | one donor `2**24` | mixed units | refit moved at `2**48`, of 60 | exact fit kept, of 680 | times 100: node counts differ | last-place donor selected, of 60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the fix | 0 | 0 | 0 | 0 | 0 | 680 | 3 | 0 |
| three floors back | 0 | 0 | 0 | 0 | 0 | 680 | 3 | 0 |
| series in stored units | 0 | 60 | 38 | 26 | 60 | 680 | 3 | 0 |
| lengths formed before the range scaling | 0 | 60 | 0 | 0 | 0 | 680 | 3 | 0 |
| power-of-two lengths | 0 | 0 | 0 | 0 | 0 | 680 | 24 | 0 |
| no constant rule | 0 | 0 | 0 | 0 | 0 | 680 | 3 | 8 |
| refit on stored columns | 0 | 0 | 0 | 0 | 60 | 680 | 3 | 0 |
| no computed-zero rule | 0 | 0 | 0 | 0 | 0 | 508 | 3 | 0 |

With the working series in, restoring the three floors changes no cell. Each of
causes 5, 6, 7 and 8, restored alone, brings back its own symptom and no other.
Restoring the stored units brings back 4, 5 and 6 together, since the working
series is the one correction the three share. The two confirmation questions are
answered by two different tables: whether the failure would have occurred with
the cause absent, by switching the rule off on main; whether it recurs when the
rule alone is restored, by the ablation. The floors answer the first as causes
and the second as guards, and each table alone misleads. The first says the
floors are the defect. The second says they do nothing.

Rung 5 took two runs. The catalogue holds 31 mutants for this ladder: at least
one per cause, the first version of the fix, and each way the working series,
the constant rule and the return to the data's units could be built wrong. The
first run killed 27. One survivor is equivalent and is recorded with its reason:
the scorer's block always holds the constant, whose entry is the number of
periods, so a floor of 1 on its largest eigenvalue never binds. The other three
had each changed something no test read. Two of them put the rounding residue
back into the tree's own reads of a residual. The warm start scores the exact
subset through the scorer before the tree starts, so the tree's reads were
never exercised. Run with the warm start off, the fix keeps the exact subset on
680 of 680 runs and the two mutants on 386 and 358. Those counts were measured
before the test was written, and they are what shows the two survivors were
defects the suite could not see and not equivalent mutants.

The blast radius went sideways into a second backend. The SCIP formulation
receives the same cross-products. On main it is wrong on 2 of 6 panels at a unit
of `2**-10`, both reported certified, and in 8 of 10 unit cells it does not
return within 120 seconds. On the fix it is right on 6 of 6 in all 11 cells, in
about 2.4 seconds each.

The corrective action is at the level of cause 4, not at the floors. The search
and the refit run on working series, each centred and divided by its length, so
the cross-product matrix holds correlations and every tolerance compares columns
of one size (with `n` columns of equal length the condition number is within a
factor `sqrt(n)` of the least any column scaling reaches, and that of their
cross-product matrix within a factor `n`: van der Sluis, Numer. Math. 14 (1969)
14-23, Theorems 3.5(b) and 4.1, p. 19). A residual within `64 eps` of the
centred total is an exact fit, a donor constant to stored precision is reported
as one, and a value that is not finite raises. The property that pins it draws
units from `10**-12` to `10**12`.

What generalises: count causes by measurement, and expect the first count to be
wrong in both directions. Here one listed candidate was inert, one cause was
masked, and one was on no list. Switch candidates off alone and then in sets.
Ablate the finished fix to say which corrections are causes and which are
guards. And distrust an incident table built only from inputs that are
convenient for the oracle: exact changes of unit made the oracle exact and made
the first fix look complete.

## Worked example: seven causes, three in a dependency, and a fix that passed every test

The second case has the same invariant and a different shape. Three of its
causes are inside scikit-learn. The first fix passed 87 tests and killed 17
mutants while being wrong for every unit that is not a power of two. And the two
things wrong with that fix were found by instruments outside the ladder's own
tests: a benchmark whose values moved, and a timing.

The subject is `rf_select` and `rf_ate_inference`, the random-forest variant of
PDA. Forests from scikit-learn rank the controls, a prefix of the ranking is
selected by held-out error, the selected controls are refitted by least squares
with a constant, and the standard error comes from a moving-average fit to the
gap. The oracle: a regression tree splits on the order of a control's values and
predicts a leaf's mean, and the refit has a constant, so in exact arithmetic
nothing the variant reports, measured from the outcome's level, depends on the
level or the unit a series is stored in.

Rung 0 starts with the instrument. A forest is random, so before any level is
added the same call is made twice: it returns the same selection and a bit-equal
counterfactual on 12 of 12 simulated panels (8 controls, 20 pre-periods, every
value a multiple of `2**-10`, so that adding a level stores exactly up to 1e12).
A difference is then the storage and not the seed. Then:

| change | selection differs, of 12 |
| --- | --- |
| level 1e3 | 0 |
| level 1e6 | 8 |
| level 1e8, 1e10 | 12 |
| level 1e12 | raises on 12: no control with pre-treatment variation |
| every series times `2**-10`, `2**10` or `2**40` | 0 |
| every series times `2**-20` | 6 |
| every series times `2**-24` or `2**-30` | 11 |
| every series times `2**-40` | raises on 12, the same error |
| every series times `2**130` | raises on 12: scikit-learn's own `ValueError`, untranslated |

The controls refused at 1e12 as having no variation have a standard deviation
of about 1.

The chain:

```
reported effect, standard error  <-  gap  <-  OLS refit on the selected controls
        <-  selected prefix (held-out error of one forest per prefix, strict <)
        <-  importance ranking  <-  tuned forest (grid search, strict <)
        <-  the pool after constant controls are dropped  <-  the stored series
standard error  <-  long-run variance  <-  moving-average fit to the gap
```

Ten candidates. Each was measured alone by moving one input and holding the
others at level zero and unit one: the controls' level with the outcome as
given, the outcome's level with the controls as given, the controls' unit, the
outcome's unit. Moving one input at a time is what separates causes that produce
the same symptom.

Three causes are in the dependency, read in its source at version 1.10.0:

1. The forest stores the controls in single precision. At a level of 1e6 a
   control keeps 10.9 distinct values over 12 training rows, and at 1e8, 1.2.
2. The split criterion is the one-pass variance, the mean of squares minus the
   squared mean, which cancels at the size of the level (Higham, Accuracy and
   Stability of Numerical Algorithms, 2nd ed., 2002, section 1.9, pp. 11-12).
   With the outcome at a level of 1e8 a tree has 2.8 nodes, against 14.6 at
   level zero.
3. Two stopping tests are absolute: a node is a leaf when its variance is at
   most `2.2e-16`, and two values of a control within `1e-7` are one value. In
   a unit of `2**-30` a tree has one node.

Three are in this library:

4. The constant-control filter compared a control's standard deviation with
   `1e-10` times the larger of the outcome's size and 1.
5. The refit is `lstsq` on the stored `[1, X]`, which reports rank 4 of 4 at a
   level of 1e6 and rank 3 at 1e8.
6. The moving-average fit behind the standard error stops on absolute rules,
   and its test for a constant series carries an absolute `1e-8`. The standard
   error divided by the unit moves by a median of 14% at a unit of `2**-10`.

Strict-inequality ties in the tuning grid and the prefix search were measured as
not a cause alone: they turn a rounding-size change in a prediction into a
different selection, and with identical inputs they resolve identically. The
split into blocks was cleared by reading, and thread order by fitting and
predicting one forest 300 times and getting one vector.

Reading the executed path means reading through the library boundary. Three of
the causes are lines in a dependency's source. The fix does not change the
dependency. It changes what the dependency is given.

The first fix measured each series from its first value and divided it by the
power of two above its largest difference. For a stored level and a
power-of-two unit the forests then receive the same numbers bit for bit. It
passed 87 tests and killed 17 mutants, and no test could see what was wrong with
it: every test panel sat on the `2**-10` grid chosen at rung 0 so that levels
store exactly, and on that grid sums are exact on main too. The design choice
that gave the oracle its exactness removed the rounding the remaining cause
lives on. Rule 2 of the descent, clearing requires power, applies to the tests
of a fix as it applies to a candidate being cleared.

The benchmark found it. `rfpda_watches` runs the variant on a public panel of 87
controls and 35 pre-treatment periods. It passed on the first fix with its seed
averages moved: the mean effect went from -0.0271 to -0.0172, inside a tolerance
of 0.015 around the reference's -0.0235. A benchmark that passes with moved
values is a measurement to explain. The first explanation was that the fix
redraws tied splits once, on the stored panel, and that nothing could be done
about it. Measured, main redraws them under every change of unit. On that panel,
times 100, times 0.01, times 7, plus 100 and plus 1e6 each change main's
selection on 5 of 5 seeds and move the counterfactual by more than 40 standard
deviations. That is a second incident, with its own report, on public data, at
ordinary units.

The seventh cause is splits that cut the rows the same way. Two controls that
order the training rows identically give a split the same score in exact
arithmetic. A tree adds the outcome on each side of a candidate split in the
order of the control it is splitting on, so the two sums differ in the last
digit, and a strict comparison keeps whichever rounds higher. It needs no large
level and no extreme unit, only a pool wider than the pre-treatment window and
values that use all their digits. The dial that confirmed it was the number of
binary places kept in the working outcome. At 22 places and at 46, no selection
changes under any of six changes on five seeds. At 51, every selection changes
under five of the six. A sum of up to 35 values with 46 binary places fits in
the 53 bits of a double, and with 51 it does not, so the threshold sits where
the arithmetic puts it. Dividing by the exact largest difference with no
rounding was tried as the whole remedy and moves the selection as often as
before: the working values then agree across units to a last digit, and a last
digit is all a tie needs.

The remedy is a grid. The working series are differences from the first value,
divided by the largest difference and rounded to `2**-22`, the coarsest step
that does three things. Every multiple of it is a single-precision number
(cause 1). Two different values are further apart than the `1e-7` threshold
(cause 3). And sums are exact in double precision, so tied splits score the same
and the tree keeps the first it tries (the seventh cause).

The same mistake was made a second time, in the standard error, and a timing
found it. The first remedy divided the error series by a power of two, and every
test of it used power-of-two units. One inference call then ran 31% longer than
main's. The trace: on one of eight fits the optimizer took 99 likelihood
evaluations where main took 54, on two series that were the same numbers a
factor of two apart. In a unit that is not a power of two the fitted series
differ by a factor between a half and two, and the fit's absolute stopping rules
answer that factor. The 23 tests for such units were committed failing before
the remedy changed. A timing that moves on unchanged logic is evidence about the
values, and it is traced like any other symptom.

The ablation, on 4 panels: the final code with one piece removed. Each cell is
the number of panels whose selection differs from the same variant's on the
stored panel, and `r` marks panels that raised. The last two columns are panels
of 60 controls on 20 periods.

| variant | level 1e8 | level 1e12 | unit `2**-30` | unit `2**130` | outcome `2**40` | controls `2**-30` | wide, times 0.001 | wide, plus 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| final code | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| forests on the stored series | 4 | 3 | 4 | 4 r | 0 | 4 | 4 | 4 |
| controls keep their stored level | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| outcome keeps its stored level | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| controls keep their stored units | 0 | 0 | 4 r | 4 r | 0 | 4 r | 0 | 0 |
| outcome keeps its stored units | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| constant rule relative to the outcome | 0 | 4 r | 0 | 0 | 4 r | 0 | 0 | 0 |
| working outcome left off the grid | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |

Each cause of the selection comes back alone and brings only its own symptom.
Twelve more variants change no selection on these panels. They are guards here,
and each is killed by a test of its own invariant, the refit against least
squares in exact rational arithmetic among them.

A fix for dependence on storage changes the answer on stored data wherever
storage was deciding. On the 8-control panels the final code selects what main
selects on 12 of 12. On the watch panel it selects differently on 10 of 10
seeds, because main's selection there was the one a last digit picked. The
benchmark passes with no expected value edited: the mean effect is -0.0211
against the reference's -0.0235, where main gives -0.0271. The one check pinned
to main's own earlier output passes with 0.0012 of its 0.015 tolerance to spare.
The pinned value was not re-fitted to the new output, and re-pinning it belongs
to a benchmark change of its own.

Rung 5: 25 mutants in two targets, all killed. Two of them are the wrong fixes
themselves, the working series divided by a power of two and the error series
divided by a power of two. A fix that passed every test and was wrong goes into
the catalogue, so that the suite that once passed it is shown to fail it.

What the two cases share. The invariant was cheap to state and true in exact
arithmetic, and it failed in eight places on one path and seven on another, so
the unit of work was the list of candidates and not the first explanation. No
cause was established by reading alone: each was a dial turned with the others
held still. Both first fixes cleared their incident tables and were wrong, and
the instruments that said so were outside the ladder's own tests: an older test,
a decimal factor, a benchmark's moved value, a timing. And in both, the last
step, removing each correction from the finished fix, is what turned a list of
changes into a statement of which were causes.

# Four Instruments, Four Questions

Testing `mlsynth` uses four instruments, and they are not interchangeable. Each
answers a different question, and whether one can catch a given defect follows
from which question it asks.

| Instrument | Question it answers | Varies | Holds fixed |
| --- | --- | --- | --- |
| `coverage` | Did the suite execute this line? | — | — |
| `pytest` example tests | Does *this* input give the expected output? | — | inputs and code |
| `hypothesis` property tests | Does the invariant hold across the *input domain*? | inputs | code |
| mutation runs | Are the *assertions* strong enough to notice? | code | inputs |

Status: `pytest`, `pytest-cov`, `pytest-xdist`, `coverage` and `hypothesis` are
wired up and run in CI. Mutation runs are wired up as the semantic catalogue in
`tools/mutation`, on a weekly out-of-band workflow. `cosmic-ray` installs again
as of setuptools 84.0.0 and is not yet wired in (see below).

## Two of them are complements, not substitutes

This is the Figure 1.7 argument applied, and it is settled above by definition,
not by anecdote: property tests generate inside `S`, mutation runs operate inside
`P`, and each is blind exactly where the other looks. `pcr_weights` is the
worked case in that section.

The composition rule follows:

> Hypothesis supplies the inputs; mutation runs audit whether the properties you
> asserted are strong enough to notice the code being wrong.

A mutant surviving a property-backed suite says something specific: no property
separates correct behaviour from this corruption. That is a specification gap,
not a missing fixture.

## Reading a mutation score (§21.1)

The definitions are precise, and the third one is why the score is a diagnostic
and not a target:

* A **mutant** `P'` is `P` with one small source change.
* Given a suite `T` where every test passes on `P`, `P'` is **killed** if at
  least one test fails on `P'`, and is a **live mutant** otherwise.
* A live mutant means one of two things: `P'` is logically equivalent to `P`, or
  `T` is too weak to separate them. Deciding which is **formally undecidable**.
* The **mutation score** is `x / y`, killed over total, and its denominator
  therefore contains an unknown number of equivalent mutants.

So a score below 1 is not a defect count and 1 is not a goal — an equivalent
mutant can never be killed by any suite. Read survivors individually and record
the accepted ones with a reason, the way `# pragma: no cover` records
unreachable branches.

## The two mutation instruments

Mutation runs come in two forms here, and the split follows from the frame
above and not from tooling convenience.

A **syntactic sweep** (`cosmic-ray`) applies general operators over the syntax
tree — replace a binary operator, flip a comparison, delete a statement —
exhaustively and without imagination. It asks whether any assertion in a module
is weak.

A **semantic catalogue** (`tools/mutation/targets.toml`) applies a short list
of specific defects a reviewer thought plausible, each at the one site where it
would be meaningful. It asks whether *this* defect would be noticed.

Neither subsumes the other. Operators perturb the program syntactically, so
every mutant they build is a fault of commission at a local site. Several of
the catalogued mutants model something else: "report only the first clash" is a
statement insertion at one place, "exclude only this cohort's treated units" is
a name swap that would be noise applied anywhere else. A syntactic sweep cannot
generate those without drowning the meaningful site. Equally, the catalogue is
only as good as the defects someone imagined, which is exactly what a sweep
does not depend on.

The practical rule: generic operator swaps do not go in the catalogue. They
duplicate the sweep partially and worse.

`cosmic-ray` was blocked for a time by its `yattag` dependency, which ships a
legacy `setup.py`. The dependency has not changed — yattag 1.16.1 is the latest
release and still opens with `from distutils.core import setup` — but the
toolchain has, and under setuptools 84.0.0 on Python 3.11 the wheel builds and
`cosmic-ray` 8.7.0 installs and runs. The blocker was environment-side and not
upstream, so a stricter setuptools could reinstate it; check before relying on it.

Only the catalogue runs today, and that is now a wiring task and not a blocked
one. `module-path`, `test-command` and `timeout` in `targets.toml` are
cosmic-ray's own configuration keys, and `emit_cosmic_ray_config.py` renders a
valid session config from them.

A harness that scores mutants has failure modes of its own, and all four of
these were hit while building this one: a mutant that never applied must not be
reported as a survivor; the unmutated suite must be checked first, or every
mutant "fails" a suite that was already red; cached bytecode must be purged,
because a mutant the same length as the code it replaces matches the `.pyc`
the baseline just wrote; and the module must be restored byte for byte, since a
text-mode round trip rewrites the line endings of a CRLF file. `tools/mutation/README.md`
records each with its test.

## Reading a coverage number (§10.3)

Coverage is a ratio of a specification-based method against a code-based metric,
and it comes with two companions the badge does not show. For a method `M`
generating `m` cases, a code-based metric `S` identifying `s` elements, of which
the cases traverse `n`:

* **coverage** `C(M, S) = n / s` — below 1 means gaps
* **redundancy** `R(M, S) = m / s`
* **net redundancy** `NR(M, S) = m / n` — the useful one: cases per element
  actually reached

A high line-coverage number with high net redundancy is a suite testing the same
few paths repeatedly. `pcr_weights` sat at full line coverage the whole time it
carried the defect, because coverage counts execution, not input variety.

## Which instrument for which test

Choose by what the test claims.

* A **number** — a paper's reported value, a reference implementation's cell, a
  pinned regression — is a `pytest` example. Generated inputs carry no known
  truth, so the replication contract stays example-based.
* A **property** — symmetry, positive semi-definiteness, feasibility,
  normalization, monotonicity, equivariance, or a differential equality between
  two implementations — is a `hypothesis` test. Asserting it at one fixture
  tests an example; asserting it over the domain tests the claim.
* A **named edge case** stays a `pytest` example even when a property test
  covers the same ground. Named edges are documentation, and `@example` pins
  one inside a property test when both are wanted.

Layer 1 helpers are the first target for property tests: pure functions, no
solver, no DGP, microseconds per call. Layer 4 `fit()` contracts are the last —
there is no known truth to assert a generated panel against.

## Metamorphic properties, for statistical code

Exact properties are scarce in econometric kernels. Metamorphic relations — how
an output must respond to a transformation of the input — are abundant, and are
where property testing earns its keep here:

* scale: `Y -> cY` scales the ATT by `c` and leaves the weights unchanged
* location: adding a constant to every outcome leaves the weights unchanged
* permutation: relabelling donors permutes the weight vector identically
* duplication: duplicating a donor leaves the fitted counterfactual unchanged
* monotonicity: pre-period fit is non-decreasing in a regularisation penalty
* differential: two implementations of one program agree to solver tolerance

## Standing constraints (decide once, not per test)

* **Determinism.** Fixed seeds are already required above; property tests
  inherit it. Any run feeding a mutation score must set `derandomize=True`,
  because a flakily-killed mutant corrupts the score.
* **Runtime multiplies.** A mutation run executes the suite once per mutant and
  a property test runs many examples per call, so composing them naively costs
  a multiple of the suite per mutant. Mutation targets the fast deterministic
  layers only, never `fit()`.
* **Solver noise.** `cvxpy` / SCS results move at tolerance. Property tolerances
  come from measured solver spread, not a guessed constant.
* **Equivalent mutants are real.** A surviving mutant is a question, not a
  defect. Do not chase a perfect score. Record accepted survivors and the reason
  they are accepted, the way `# pragma: no cover` records unreachable branches.

---

# The Unix Rules, Applied to Tests

The doctrine — which of Raymond's seventeen rules `mlsynth` adopts, adapts, or
refuses, and why — is in `agents_unix.md`. This section is the testing half, and
it is here because this file is where testing practice is decided.

Five of the rules say something about tests that the sections above do not
already say. The other twelve either govern production code or are already
argued here under another name: Diversity is the four-instrument section,
Generation is `hypothesis` and `parametrize`, Economy is the minimal-fixture
rule, and Extensibility is the result-contract conformance test.

## Separation: a hard-to-test function is a design report

Raymond gives the testing consequence of the Rule of Separation directly (§1.6):
separating policy from mechanism "make[s] it much easier to write good tests for
the mechanism (policy, because it ages so quickly, often does not justify the
investment)."

Read that backwards and it becomes a diagnostic. When a function resists testing,
the usual cause is not a missing fixture — it is policy fused into the mechanism,
and the fix belongs in the source, not in the test.

The plotting layer is the worked case, and `agents_utils.md`'s standing rule
already states the fix: a plotter builds and returns a `Figure`; displaying and
saving are the caller's. The difference this makes to a test is total.

```python
# fused: the only assertion available is "it did not raise"
def test_plot_runs():
    plot_bvss(results)          # calls plt.show(), returns None

# separated: the mechanism's output is in hand
def test_plot_draws_observed_and_counterfactual():
    fig = plot_bvss(results)
    ax, = fig.axes
    drawn = {line.get_label(): line.get_ydata() for line in ax.get_lines()}
    assert "Observed" in drawn and "Counterfactual" in drawn
    npt.assert_allclose(drawn["Counterfactual"], results.time_series.counterfactual)
    assert ax.get_xlabel() and ax.get_ylabel()
```

The first test passes on a figure that plots the counterfactual twice, labels
neither axis, and draws the treatment line in the wrong period. It is the
coverage number in miniature: the line executed, and nothing was checked.

The same reading applies past plotting. A helper that can only be tested through
`fit()` has a seam missing; a helper that reads a config field it does not need
has taken on policy. Both are reported by the difficulty of writing the test.

## Silence: a test that prints is a test that is not asserting

The Rule of Silence (§1.6) applies to the suite twice over.

Diagnostic output in a test is an assertion someone declined to write. If the
value matters enough to print, it matters enough to assert on, and if the reader
needs it to interpret a failure it belongs in the assertion message, where
`pytest` will show it only when it is relevant:

```python
assert abs(att - expected) < tol, f"ATT {att:.4f} vs paper {expected:.4f} (tol {tol})"
```

A passing suite should also be quiet. Prints from library code (`agents_unix.md`
counts them) surface once in a script and once per call across the 426 test
modules here, which is how real output gets lost. A warning a test provokes on
purpose is asserted on with `pytest.warns`, not allowed to scroll past.

## Postel, inverted: generous fixtures, strict assertions

`agents_unix.md` records that `mlsynth` refuses the first half of Postel's
Prescription in production code — a liberal validator turns a malformed panel
into an invalid estimate. Tests invert it, and each half does work in its own
direction.

Be generous in what the fixtures generate. Henry Spencer's note in §1.6 is the
argument: "input generated by other programs is notorious for stress-testing
software... accepting empty lists/strings/etc., even in places where a human
would seldom or never supply an empty string, avoids having to special-case such
situations when generating the input mechanically." That is the case for the edge
level and for `hypothesis` in one sentence — the generator supplies the single
donor, the collinear block, the zero-length post window that no human fixture
author would have thought to write down.

Be strict in what the assertions accept. A tolerance widened until the test
passes is a live mutant with the paperwork pre-filed: the mutation section above
defines a survivor as a corruption no assertion separates from correct behaviour,
and a loosened bound manufactures them. Tolerances come from measured solver
spread, and a tolerance that has to grow is a finding to record, not a constant
to edit.

## Representation: fold the case list into data

Pike's rule 5, by way of §1.6 — data is more tractable than logic. A table of
cases can be read, diffed, and extended; six near-identical test functions can
only be compared by eye.

```python
@pytest.mark.parametrize("n_donors,n_pre,expect", [
    (1,  10, "single donor: weight is exactly 1.0"),
    (0,  10, MlsynthDataError),
    (5,   0, MlsynthDataError),
    (5,   1, "one pre-period: fit is exact and meaningless"),
])
```

The existing parametrization rule below says to do this; the Unix framing says
why it is more than a convenience. The same move at the next level up is the
benchmark case that returns a record instead of printing a table — the record is
data, so it can be compared against a stored one, aggregated across cases, and
re-reported by a different runner.

## Transparency: the failure names the invariant

§1.6 asks that a program "be able to both demonstrate its own correctness and
communicate to future developers the original developer's mental model of the
problem it solves." A test suite is the artifact where that is literally
achievable, and it is achieved through names.

- Name a test for the invariant, not the function: `test_weights_sum_to_one`,
  not `test_pcr_weights_2`.
- One behavior per test. When a failure message cannot say which claim broke
  without the reader opening the file, the test is asserting several things.
- The five-why ladder above is the same rule applied after a failure: each rung
  is a test that names one link in the causal chain, so the ladder reads as the
  explanation.

Compactness (§4.2) sets the ceiling: a reader who has to hold more than a handful
of facts to know what a test claims will not check whether the claim is right.

---

# Preferred Testing Patterns

## Prefer Parametrization

Use `pytest.mark.parametrize` extensively.

Examples:

* constraint families
* optimization variants
* inference modes
* penalty types
* solver settings

This mirrors the configuration-driven architecture of `mlsynth`.

---

## Prefer Minimal Synthetic Fixtures

Use:

* tiny balanced panels
* deterministic seeds
* interpretable toy examples

Benefits:

* fast CI
* reproducibility
* readable failures
* easier debugging

Preferred examples:

* 3–5 units
* 5–10 periods
* small synthetic matrices

---

## Prefer Deterministic Tests

Always use fixed random seeds where stochasticity is involved.

Example:

```python
np.random.seed(0)
```

Tests should produce reproducible results across environments.

---

## Prefer Invariant-Based Assertions

Validate:

* feasibility
* dimensional consistency
* normalization
* monotonicity
* finiteness

Avoid:

* exact floating-point equality
* implementation-specific internal states

---

## Prefer Numerical Robustness Tests

Econometric software frequently fails at edge cases.

Tests should explicitly cover:

* near-singular matrices
* simplex boundaries
* empty donor pools
* treatment at first period
* no pre-periods
* degenerate optimization problems
* collinearity

---

# Exception Philosophy

`mlsynth` uses structured exception translation.

Public-facing APIs should expose stable exception types.

## Exception Layers

| Layer                | Exception Type             |
| -------------------- | -------------------------- |
| Config parsing       | `MlsynthConfigError`       |
| Data utilities       | `MlsynthDataError`         |
| Estimation pipelines | `MlsynthEstimationError`   |
| Plotting             | `MlsynthPlottingError`     |
| Internal helpers     | native/internal exceptions |

## Important Principle

Public estimators should never leak:

* raw solver errors
* NumPy internals
* CVXPY internals
* plotting backend errors

Estimator tests should therefore validate translated exceptions:

```python
with pytest.raises(MlsynthEstimationError):
    estimator.fit()
```

and not low-level internal exceptions.

---

# Results Object Contracts

Results objects define stable API contracts.

Tests should validate:

* required fields exist
* metadata is internally coherent
* dimensions align
* labels match matrix structure
* time indices are consistent

Examples:

```python
assert results.time.n_pre > 0
assert len(results.units.treated_labels) == config.m
```

Result object integrity is more important than exact numerical replication.

---

# Plotting Tests

Plotting tests should validate execution behavior, not visual appearance.

Validate:

* plotting executes without crashing
* correct object types are returned
* plotting exceptions are translated properly

Avoid:

* pixel-perfect snapshot testing
* backend-specific rendering checks

Preferred:

```python
estimator.fit(display_graph=True)
```

with assertion that no exception is raised.

---

# Econometric Testing Philosophy

`mlsynth` is not a generic machine learning library.

Tests should encode:

* causal identification assumptions
* panel structure assumptions
* donor feasibility requirements
* treatment timing logic
* synthetic control geometry constraints

This is a core design principle of the library.

---

# Summary Principle

The central testing philosophy of `mlsynth` is:

> Validate econometric behavior, optimization feasibility, numerical stability, and public API contracts — not implementation details.

Stated in the vocabulary of the framework section: determine how much of
`S ∩ P` lies in `T`, using specification-based methods to generate cases and
code-based metrics to measure the gaps and redundancies they leave — and, for
the estimators, remember that `S` is a named paper and the expected outputs come
from reference testing against it, since no oracle exists.

---

# Reference

Jorgensen, P. C. (2013). *Software Testing: A Craftsman's Approach*, 4th ed.
CRC Press. Section numbers cited above refer to this edition: §1.1 the
error/fault/failure progression and the omission–commission distinction, §1.2
the oracle problem and reference testing, §1.3 the specified/programmed/tested
sets, §1.4 and Figure 1.7 specification-based versus code-based reach, §§5–6
boundary value and equivalence class methods with the single- and multiple-fault
assumptions, §10.3 the coverage and redundancy metrics, §10.5 and Table 10.13
method selection from variable attributes, §21.1 the formalization of program
mutation.
