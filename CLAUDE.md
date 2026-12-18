# CLAUDE.md

Operational guidance for AI agents (Claude Code) working in **mlsynth**. This
complements the design philosophy in `agents/*.md` — read those for *why*; read
this for *what to run and what invariants to preserve*.

## What mlsynth is

A strongly-typed Python library of synthetic-control / DiD estimators for causal
inference on panel data. ~45 estimators, each: a Pydantic **config**, a thin
**estimator class** with `.fit()`, a `utils/<name>_helpers/` package doing the
work, and a standardized **results object**. Most carry a **replication** that
matches the source paper or a reference implementation.

## Common commands

```bash
pip install -e .                      # editable install
pytest mlsynth/tests/                 # full test suite
pytest mlsynth/tests/test_fdid.py -q  # one file
python -m pytest mlsynth/tests/test_<x>.py -q -p no:cacheprovider   # avoid cache noise

# coverage of one estimator (pure-Python tracer avoids the numpy C-tracer clash)
coverage run --timid -m pytest mlsynth/tests/test_<x>.py && coverage report

python tools/gen_llms_txt.py          # regenerate the agent-facing llms.txt index
python benchmarks/run_benchmarks.py --all     # durable paper/reference validation
```

## Architecture invariants (do not break these)

1. **Every estimator has a dedicated Pydantic config** inheriting
   `BaseEstimatorConfig` (or `BaseMAREXConfig`), with `extra="forbid"`,
   `Field(...)` descriptions, and validators that fail early with
   `MlsynthConfigError` / `MlsynthDataError`. No free-form kwargs. The shared
   bases live in `config_models.py`; per-estimator configs are being relocated
   next to their helpers (`utils/<name>_helpers/config.py`) and re-exported
   from `config_models.py` for backward compatibility.
2. **Data ingestion goes through `mlsynth.utils.datautils.dataprep`** (or a
   `<name>_helpers/setup.py` that wraps it). Do not hand-pivot pandas in an
   estimator — `dataprep` returns the canonical `Ywide` / `y` / `donor_matrix`
   / `pre_periods` / `post_periods` contract.
3. **Results use the two-family contract** (see `agents/agents_results.md`):
   every `fit()` returns an `EffectResult` (observational; alias of
   `BaseEstimatorResults`) or a `DesignResult` (experimental design, whose
   `report` is an `EffectResult`) — both subclass `MlsynthResult`. Result
   containers are **Pydantic models** (frozen where practical) that populate
   the standardized sub-models (`EffectsResults`, `FitDiagnosticsResults`,
   `TimeSeriesResults`,
   `WeightsResults`, `InferenceResults`, `MethodDetailsResults`) and keep
   estimator-specific outputs as typed fields. No ad-hoc dicts as the public
   return. Conformance is pinned in `tests/test_result_contract.py`.
4. **One estimator = one package**: `estimators/<name>.py` (thin) +
   `utils/<name>_helpers/{setup,pipeline,structures,plotter,...}.py`. Dispatcher
   estimators (e.g. `SPILLSYNTH`) add a method subpackage, not a new top-level
   estimator.
5. **Export** the class in `mlsynth/__init__.py` (import + `__all__`).
6. **Match the nearest existing estimator** before inventing a pattern.
   Canonical references: `MAREXConfig`, `LEXSCMConfig`, `RESCMConfig`, the
   `BaseEstimatorResults` hierarchy, and `mcnnm`/`vanillasc` for layout.
7. **Computation and presentation are separate.** Estimators and helpers compute
   and return; displaying, saving, formatting and printing are the caller's.
   A `plot_*` helper returns its `Figure` and does not call `plt.show()`; library
   code does not `print`. A diagnostic the caller might act on becomes a typed
   field on the result (usually `MethodDetailsResults`) or a `warnings.warn` —
   never stdout, and never discarded. The one exception is a solver's log, and
   only when the caller asks for it (invariant 10).
8. **Closed forms first.** When a problem, or a case of it, has a closed-form
   solution, solve that case in closed form, not with an iterative or
   combinatorial solver, in every solver: optimisation, matching, partitioning,
   sampling, inference. Cite the result that gives it (the theorem, identity or
   exchange argument) in the docstring, and state the conditions under which it
   holds. Route only the cases outside those conditions to the general solver,
   and test the two against each other on the cases they share. A worked
   example: pairs under a squared difference of scalar totals are optimal as
   neighbours in sorted order (an exchange argument), so they are sorted; with
   an odd count, the market left out is found by one scan of that order. The
   same pairs under a trajectory or covariate cost have no closed form and go to
   a matcher.
9. **Stable before fast.** A reformulation that lowers a computation's cost is
   used only when all three hold: it computes the same quantity, it does not
   amplify rounding error, and the time it saves is on the measured critical
   path. An identity in exact arithmetic is not enough. Forming a residual norm
   through the cross-product matrix, c'A'Ac (the method of normal equations),
   squares the problem's conditioning (Golub and Van Loan, Matrix Computations,
   4th ed., sections 5.3.2 and 5.3.7; Bjorck, Numerical Methods for Least
   Squares Problems, section 2.2.1), and the one-pass formula
   sum(y^2) - sum(y)^2 / T cancels at the size of the data's level (Chan, Golub
   and LeVeque, Amer. Statist. 37 (1983) 241-247). Compute residuals directly
   from centred data (two passes) or through an orthogonal factorization, carry
   vector sums instead of expanding a square into cross terms, and bound the
   rounding of any result a decision rests on (Rump, Acta Numerica 19 (2010),
   Theorem 2.1). A faster form ships with two things: a test against exact
   rational arithmetic on deliberately ill-conditioned inputs (large shared
   components, large levels, small differences), not only on benign data; and
   the timing that shows the time it saves is on the critical path. A worked
   example: PANGEO's exact path scored each split as c'Gc from the Gram matrix
   of the centred paths, O(m^2) per split instead of O(mT). On panels whose
   markets share a large common factor and run nearly parallel, it gave costs
   with relative errors near 0.4, some negative, and designs above the exact
   optimum on 14 of 16 panels, while scoring was 1% of the solve's time. The
   residual formed directly from centred data, with rigorous bounds, replaced it
   (branch `claude/pangeo-columns-least-squares`).
10. **Solvers are silent by default and loggable on request.** Every solver
   written here (an interior point or first-order LP method, column
   generation, a dual ascent, a branch and bound, a local search) takes a
   `verbose` option, off by default, and exposed through the estimator's
   config when the solver runs inside one. Off, it produces no output of any
   kind. On, it reports while it runs, not after: one line per iteration or
   node batch, flushed as it is written, carrying whatever the method's
   progress turns on (iteration, objective, bound and gap, primal and dual
   residuals, step lengths, the size of the active set or support, columns or
   cuts added and removed, elapsed time). The lines go through the `logging`
   module, from a module-level `logging.getLogger(__name__)` (INFO for the
   iteration lines, DEBUG for anything finer), never through `print`; with
   `verbose` on and no handler configured by the caller, the solver attaches a
   stderr handler to its own logger, so the log appears without logging set
   up. The tests assert both sides: nothing is emitted by default, and the
   per-iteration lines appear with `verbose` on. Prototype and study scripts
   for a new solver follow the same rule in their own form: progress written
   per iteration to an unbuffered log file that can be read while the run is
   going, not piped through a filter that holds it until the end.
11. **At least as fast as the reference.** Where a reference implementation
   of a method exists (the package a benchmark cross-validates against, or
   the authors' code), ours runs at least as fast on the same inputs, at
   every size a user runs, timed single-threaded with thread counts set for
   every library. Before building, read and profile the reference's
   algorithm: its asymptotic order, what it computes once and reuses, what it
   skips. Inner loops are compiled with numba; closed forms (invariant 8) and
   batched forms over many fits go on top of the compiled code where they
   apply. Speed does not buy instability: invariant 9 holds, so a faster
   recurrence ships with its rounding bounded, and the result it decides is
   checked against the stable form. A worked example: google/trimmed_match
   sorts the n(n-1)/2 crossings of the residuals once and sweeps them with
   O(1) updates per crossing, O(n^2 log n) in all, and builds the interval
   only at the chosen trim rate; our numpy port re-sorted the residuals in
   every piece and built 22 intervals, and at 200 pairs ran 3.4 s against
   the reference's 9.5 ms. The benchmark that cross-validates a method also
   pins the timing against the reference, so a regression fails a check.
12. **Compute once, scan once.** A quantity that does not change between two
   uses is computed once and carried to the second use, and a pass over a
   large set (every group, split, node, permutation or path) runs once for
   each change in what it reads. Before writing a loop or a pass, list what it
   reads and what changes between its calls: whatever does not change is
   computed outside the loop, or on the first pass and stored. Two passes that
   read the same data under the same inputs are one pass: fuse them, or have
   the first return what the second needs (a count, a maximum, an index set).
   A value the caller already holds is passed in, not recomputed by the
   callee. Storage has a budget: a cache states its size as a function of the
   problem's dimensions, and above a stated limit (a module constant or a
   config field) the code recomputes, with both sides tested. Where nothing
   can be stored (3.9 billion groups at 62 markets and Q = 4, 31 GB of costs),
   the rule is fewer passes. A stored value is the value its recomputation
   would give, bit for bit. Replacing a computation by a different formula
   that is equal in exact arithmetic is a reformulation, which invariant 9
   governs, and invariant 9 outranks this one: the second pass stability needs
   (centring before a sum of squares) stays. The tests pin it: an expensive
   pass carries a counter, and a test asserts how many passes a solve makes,
   so a repeated scan fails a check instead of only costing time. A worked
   example: on a 62-market, 99-week panel at Q = 3 (68,543,077 groups),
   PANGEO's streamed root LP scored every group in its seed pass, again in
   each of its 17 rounds, and again in its bound pass, though a group's cost
   does not depend on the duals that change between rounds; the rounds after
   the first and the bound pass took 135 s of the root LP's 170.6 s, and
   storing the costs once takes 548 MB. After it, `cutoff_for` counted the
   groups under the cutoff and `survivors` counted the same threshold again
   before collecting them: a full pass over every group to recompute a number
   its caller held.

## Design doctrine (the Unix rules)

`agents/agents_unix.md` settles which of the Unix design rules bind here, which
are re-implemented in a typed medium, and which are refused — with the citations,
the measured backlog, and the checks. Read it before arguing that a structure is
or is not idiomatic. Three results from it are already invariants above:
invariant 3 is the Rule of Composition (the result contract is this library's
universal interface, and `mlsynth/spec.py` is its text boundary), invariant 4 is
the Rule of Modularity, and invariant 7 is the Rule of Separation plus the Rule
of Silence.

One rule is refused on purpose: Postel's "be liberal in what you accept". A
lenient validator turns a malformed panel into a number that looks like an
estimate, so `extra="forbid"` and fail-early validation stand.

Sweeping the two code rules (documentation-level checks, not gates — the
baseline counts and the AST versions are in `agents/agents_unix.md`):

```bash
grep -rn "^\s*print(" mlsynth/ --include=*.py | grep -v /tests/   # Rule of Silence
grep -rn "plt.show()" mlsynth/ --include=*.py | grep -v /tests/    # Rule of Separation
```

## Testing & TDD (test-first is mandatory)

Write tests **before** the code. Any new feature, helper, function, estimator
branch, or config option lands test-first — write the tests, watch them fail for
the right reason, then implement to green. Each new unit of behavior ships with,
at minimum: a **smoke** test (end-to-end on minimal input, right type / finite
output), **unit** tests of its invariants (assert invariants, not brittle
floats), **edge-case** tests (empty / degenerate inputs: no donors, single
donor, no pre-periods, near-singular / collinear, treatment at `t=0`), and
**failure** tests (invalid input raises the correct translated `Mlsynth*Error`
and a test asserts the failure is *reported*, not swallowed). Two instruments
sit beside those four and are equally non-optional: a **`hypothesis` property**
for every invariant the unit promises, asserted over the input domain and not
only at the fixture (the domain is every argument, invalid values included, and
calls in sequence where state persists: "Properties over the whole domain" in
`agents/agents_tests.md`), and a **mutant** in `tools/mutation/targets.toml` for each
defect the change could reintroduce, carrying a `models` line that names it and
confirmed killed.

A change is not done until it is red→green across the four levels, the
invariants hold generatively, every mutant for it is killed, and the new code is
fully covered — defensive / unreachable branches get `# pragma: no cover` with a
stated reason, never an untested gap. Each instrument is blind where the next
one looks: coverage says the line ran, an example says one input gives one
answer, a property says the invariant holds across the domain, and only a mutant
says the assertion would notice the code being wrong. A suite can be green at
full coverage and assert nothing.

```bash
python tools/mutation/run_mutants.py --target <name>   # expect every mutant killed
```

This binds hardest under `/rca`, where the subject is by definition a defect
that escaped the suite once already: the ladder's rung 3 is a property and its
rung 5 is a mutant, one per cause found. The layered architecture, patterns,
exception contract, and the instrument-selection contract — which of
`coverage` / `pytest` / `hypothesis` / `cosmic-ray` answers which question, and
why two of them are complements — live in `agents/agents_tests.md`, along with
the Unix rules applied to tests (a hard-to-test function is a design report;
generous fixtures and strict assertions; the failure names the invariant).

## The replication contract

Every estimator is validated by one of (see `docs/replications.rst`):
- **Path A** — the paper's empirical result on the authors' data;
- **Path B** — the paper's Monte Carlo / simulation table;
- **Cross-validation** — match an authoritative reference implementation.

Make validation **durable**: add a `benchmarks/cases/<name>.py` (and an R script
under `benchmarks/R/` if it needs a reference), not a throwaway script. Each
replication gets a **dedicated docs page** under `docs/replications/<name>.rst`,
linked from the estimator page's short "Verification" pointer (see
`docs/replications/fdid.rst` for the template).

The **definitions of done** for benchmarking — by input scenario (paper only /
code excerpt / full repo) and path (A / B) — live in
`agents/agents_benchmarking.md`. Benchmark authoring is a **separate workstream**
from estimator/result-contract work: don't bundle new benchmark cases into a
migration or refactor PR.

## Docs conventions

- One `docs/<name>.rst` per estimator: When-to-use → Notation → Assumptions
  (numbered, each with a Remark) → Inference/diagnostics → runnable Example →
  Verification pointer → Core API autodoc. Follow `agents/agents_docs.md`
  — the binding math-notation canon (symbols derived from the `qdocs`
  blog; Shi–Huang for expository structure).
- No bold in prose. Never use RST bold (`**...**`) on doc pages or in README
  prose — the author does not write in bold. Bold is reserved for mathematics
  (`\mathbf{}` in math). For emphasis use wording, not weight; for terms-of-art
  use ``literal`` or *italic* sparingly. (Table content and section headings are
  fine; the rule is about emphasis in prose.)
- No self-referential framing. Never tell the reader that something is worth
  stating, worth knowing, worth noting, deserves mention, needs to be precise
  about, or is being recorded/flagged/emphasized. If it did not merit inclusion
  it would not be on the page, so the announcement is pure filler and reads as
  padding. Delete the frame and assert the thing: "The other two diverge, and by
  amounts worth stating." becomes "The other two diverge."; "One detail is worth
  recording: X." becomes "X."; "It is worth being precise about the norm here."
  becomes the precise statement of the norm. The same goes for "importantly",
  "note that", "crucially", and "interestingly" — cut them. This applies to docs
  pages, module and function docstrings, benchmark-case prose, and commit
  messages alike.
  - The frame hides in more than the obvious openers. Also cut "worth" plus a
    gerund in any form ("worth keeping", "worth recording", "worth having",
    "worth flagging", "worth restating", "worth repeating", "worth surfacing",
    "worth remembering", "worth getting right"), "deserves emphasis", "deserves
    a caution", "bears repeating", and "is easy to get wrong / overlook / miss".
    A section titled "A note on X" is the same move as a heading: name the thing
    ("A note on tightness" is "Tightness"; "Two findings worth keeping" is "Two
    findings"). Ordinary senses of the word stay — "no covariates worth
    balancing on", "post weeks are worth far fewer than pre weeks".
- No "rather", ever. The word is banned in docs prose, docstrings, benchmark
  prose and commit messages. It is an absolute rule so it can be checked with a
  grep, not argued about case by case. Rewrite:
  - `X rather than Y` -> `X, not Y` when Y is a noun phrase ("a face, not a
    point"; "in seconds, not minutes"), or `X instead of Y` when Y is a gerund.
  - `Rather than X, Y` -> `Instead of X, Y`.
  - `would rather X` -> `would prefer to X`.
  - The only exemption is quoted material: the SYNDES authors wrote "rather
    strong assumptions", and changing words inside quotation marks misquotes
    the source.
  This subsumes the conduct-foil problem it replaced. Constructions like
  "documented rather than tuned away", "reported as such rather than papered
  over", "surfaces this as a diagnostic rather than hiding it" and "enforced at
  ingestion rather than assumed" all named an alternative nobody would have
  chosen, so they praised the choice instead of stating the fact. With the word
  gone, the positive form is forced: "documented"; "the estimator checks this at
  ingestion and raises when it fails".
- No "quietly" or "loudly". Whether a check raises or returns silently is an
  implementation concern; these pages are about econometrics. "the fit fails
  loudly instead of dropping a criterion" is "the fit raises instead of dropping
  a criterion"; "a choice that quietly changes the answer" is "a choice that
  changes the answer".
- No "load-bearing". Say what the sentence claims: "the relaxation the result
  rests on", "three details decide the answer", "the step that decides the
  answer".
- Sweeping for all of the above:

  ```
  \brather\b|\bquietly\b|\bloudly\b|load.bearing
  \bworth\b|\bdeserves?\b|^A note on
  \b(crucially|importantly|interestingly)\b|\bnote that\b
  ```

  The first line should return only quoted material. The other two need
  reading: ordinary senses of "worth" stay, and "Zheng (2025) note that ..."
  reports what an author wrote. When rewriting at scale, substitute in place so
  only the affected lines change -- reflowing whole paragraphs produces a diff
  nobody can review -- and re-check that bullet continuations kept their
  hanging indent, which a naive line-join silently destroys.
- Write for a non-expert reader: assume the reader wants to learn what the
  method is and does, not that they already know synthetic control. Define
  jargon on first use.
- Link every estimator page to its verification: the benchmark case
  (`benchmarks/cases/<name>.py`, link the source on GitHub) and/or its
  replication page, so readers can see it is validated and inspect the outputs.
  Keep the benchmarks index page current as cases are added.
- Cite books, papers and theorems by `agents/agents_citations.md`: checked
  against the source's own pages, at the theorem / equation / page that holds
  the claim, with the version read and the result's conditions; a result a
  source cites is checked at its origin; failed checks are recorded. Study
  branches keep a `SOURCES.md` per study.
- Keep the decision tree (`docs/choose.rst`) current as estimators are added or
  change regime — it is the primary "which estimator do I use" navigation.
- Section underlines must be ≥ the title length (RST requirement).

## Git

- Develop on the assigned feature branch; commit with clear messages.
- Commit author/committer email: `noreply@anthropic.com`.
- Don't create a PR unless asked.

### Never `git add -A` while a tool holds the working tree

`tools/mutation/run_mutants.py` edits source files **in place**: it writes a
mutant, runs the tests, restores the file, and moves to the next one. A
formatter, a codemod or a `--fix` linter does the same. While any of those is
running, the tree is not yours.

`git status` is a snapshot, not a lock. A clean status one second and
`git add -A` the next can stage whatever the other process wrote in between,
and this has already happened twice. Commit `4c836c51` on
`claude/focused-cray-8d0vkh` shipped the mutant
`the-draws-are-made-and-thrown-away` into `sweep_lambda`'s forward pass,

```
-        res, f_true = _solve(lam, starts + _restarts(idx, 0))
+        res, f_true = _solve(lam, starts)
```

which left `outer_restarts` accepted, recorded on the result and documented,
while the draws were built and discarded. A planted defect, pushed, reading as
a feature. It survived until the next `git diff` because nothing fails when a
mutant is merely *present* -- that is the whole design of a mutant.

Commit `591beb0b` on `claude/simplex-swaps-direct` did it again, through
`git reset --soft` followed by `git add -A` while the runner held the tree. It
shipped `warp-tail-not-carried-forward` into DTWSC's `_counterfactual`,

```
-    block = _carry_forward(warped)[:, used]
+    block = warped[:, used]
```

so the docstring described a carried-forward warp tail and the code read the
raw one. The second time is the argument for the rule: the first incident was
diagnosed, written up, and the same window caught the next commit anyway, which
is what a habit does that a memory of an incident does not.

So:

- Stage named paths (`git add path/to/file`), not `-A` or `.`, whenever a
  background job could be writing to the repository.
- Before committing, check the diff of what you are about to stage, not just
  `git status`. `git diff --cached` after staging costs one command.
- Prefer waiting for a mutation run to finish over committing beside it. If the
  commit cannot wait, stage the exact files the change touches and confirm the
  staged diff contains only intended lines.
- A commit whose message says a verification run is still in progress is a
  commit made inside exactly the window this rule is about.

The repository now enforces this rather than asking for it. `.githooks/pre-commit`
refuses to commit while a process whose argv names `run_mutants.py` or
`cosmic-ray` is alive, and names the two incidents in its message. Enable it once
per clone:

```bash
git config core.hooksPath .githooks
```

It matches on argv, not on `pgrep -f`, because the looser form also matches the
shell that launched the runner and refuses on a clean tree -- a guard that
refuses everything is worse than none, since the override becomes reflex.
`MLSYNTH_ALLOW_COMMIT_DURING_MUTATION=1` is that override, for the case where
the staged paths are known to be untouched. The discrimination is pinned in
`tools/tests/test_pre_commit_mutation_guard.py`.

### One estimator, one branch, one scope

Every new estimator gets its **own branch** and its **own scope**. Do not add a
new estimator on a branch that is already carrying other work, and do not carry
unrelated work onto an estimator's branch. Concretely:

- Branch per estimator, named for it (e.g. `claude/compsc`), cut fresh from
  `main` — not stacked on another feature branch.
- The branch contains only that estimator: config, estimator class,
  `utils/<name>_helpers/`, its tests, its docs page, the `__init__.py` export,
  and the `docs/choose.rst` entry. Nothing else.
- Adjacent work goes on its own branch: benchmark cases (see the replication
  contract above), refactors of shared helpers, doc-wide edits, and changes to
  this file. If an estimator genuinely needs a shared helper changed, land that
  change first on its own branch and rebase.
- A paper review or replication spike is its own scope too — it produces a
  recommendation, not estimator code.

### Merging PRs (standing authorization, with guardrails)

Claude Code may merge a pull request **without re-asking** only when **all** of
these hold:

1. **Trigger** — the user explicitly says to merge it (e.g. "merge it",
   "go ahead and merge"), **or** has given standing authorization for
   `claude/*` PRs (see below). Absent either, ask first.
2. **Preconditions** — required CI is **green**, there are **no unresolved
   review threads**, and the PR has **no merge conflicts** with its base.
3. **Scope** — the PR originates from a `claude/*` branch produced in this
   session, targeting `main`. Anything else: ask first.
4. **Method** — **squash-merge**, and **delete the source branch** after a
   successful merge.

**Hard stops (never, even if asked):** do not force-merge or override a failing
required check; do not merge if the diff has drifted from what was discussed;
do not merge into anything other than the agreed base. When in doubt, ask.

#### Standing authorization for `claude/*` PRs

The author has granted blanket approval: Claude Code may open **and merge** a
pull request from a `claude/*` branch into `main` without asking each time, as
long as conditions 2–4 above all hold — CI green, no unresolved review threads,
no conflicts, squash-merge, delete the branch. This is a default, not an
obligation: still ask when the change is larger or more contentious than the
work that was discussed, when it touches the result contract or another shared
invariant, or when you are not confident the diff is what the author expected.
The hard stops above are unaffected.

## AI workflow (slash commands)

Reusable, codified workflows live in `.claude/commands/`:
- `/paper-review <pdf|url>` — assess a candidate paper for mlsynth (new method?
  implementable? replication path? build cost? recommendation).
- `/replicate <paper>` — the demonstrate-first replication loop (dataprep →
  port → validate vs reference → decide build).
- `/new-estimator <name>` — scaffold a new estimator to the contract above.
- `/ai-review` — cross-model review of the working diff before a PR.
- `/rca <failure>` — diagnose a failure to its root cause, leaving the five-why
  ladder behind as tests (`agents/agents_tests.md`).

### Root-cause analyses belong in the PR body

When a change comes out of an `/rca`, the whole ladder goes in the pull request
description, not only in the commit message. Every rung, with its measurement and
whether it passed, including the hypotheses that were eliminated and any mutant
that survived a first run.

The reason is that the ladder's most valuable output is usually a negative
result — a construction that cannot work, an invariant that does not hold, an
explanation that measured out wrong — and a negative result nobody can find gets
rediscovered the expensive way. A commit message is read once, by whoever
reviews that commit. The PR is what a person finds a year later when they reach
for the same approach, and it is where the reasoning has to be waiting for them.

Include the wrong turns explicitly. "The obvious explanation was X, measured at
Y, and X is not the cause" is worth as much as the cause itself, because it is
the branch the next person would otherwise take.

Optional plan-gate: `.claude/hooks/check-plan-review.sh` (wire via
`.claude/settings.json`) blocks plan approval until a plan review exists.
