# Changelog

All notable changes to **mlsynth** are recorded here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); per the result-migration
Definition of Done (`agents/agents_results.md`, gate F), every estimator
migrated onto the two-family result contract gets an entry describing what it
now returns and the back-compat guarantee.

## [Unreleased]

### Added
- `launched_design` on `PANGEOConfig` and `design_table` on `PangeoResults`:
  the design an experiment ran, as a table with one row a market. An analysis
  run (`post_col`) given the table, or the design run's results, reads the
  effects off the launched groups and their treated halves;
  `results.design_source` is then `"launched"`. Before, an analysis run always
  made the design again from its pre-period rows. When weeks had arrived
  between the design and the launch, that was often another design: on 24
  simulated panels of 48 markets launched four weeks after the design, a median
  of 18 markets changed sides and the median estimate was 0.25 of the true
  effect, against 1.02 off the launched design
  (`benchmarks/studies/supergeo/launched.py`). An analysis run without
  `launched_design` still makes the design again, and now warns
  (`PangeoRemadeDesignWarning`).
- `held_out_parallelism` on PANGEO's results: for every arm, how parallel the
  groups are on the weeks the design did not read (`r2_held_out`), beside the
  weeks it read (`r2_read`) and beside groups drawn at random (`r2_random`),
  and the share of the random groups' gap that is left (`gap_left`). A pair's
  own `parallelism_r2` is measured on the weeks it was picked to match on. In
  `benchmarks/studies/supergeo/held_out_parallelism.py` the gap left on weeks
  after the design was close to the held-out number and two to three times the
  one on the weeks read. Nothing else in the results changes.
- `effects.sensitivity` on a PANGEO analysis: for the program and every arm,
  the estimate beside the largest gap the two sides opened over a held-out run
  as long as the experiment, when nothing was treated (`largest_gap`,
  `times_largest_gap`), and `bounds(times)`, the range the effect lies in if the
  drift during the experiment was at most that many times the largest one seen.
  It follows the reasoning of Rambachan and Roth (2023) and is a description,
  not a test; the documentation gives how large it is when there is no effect.
  `effects.sensitivity_summary()` tabulates it. Nothing else in the results
  changes.
- `objective="trajectory"` on `PANGEOConfig`, the new name of the default
  objective, `"ss_res"`: the squared gap between the two halves' paths, less
  the gap's own mean, summed over periods and pairs. The name says what is
  matched, as `"supergeo_total"` does for the halves' totals. `"ss_res"` is
  still accepted and gives the same design. The config stores it as
  `"trajectory"`, and `results.metadata["objective"]` reports `"trajectory"`
  for both, where it used to report `"ss_res"`.
- `coordinates` and `distance_weight` on `PANGEOConfig`. `coordinates` names
  each market's latitude and longitude columns (degrees); every pair then
  reports `centroid_distance_km`, the straight-line distance between its
  halves' centres, and `results.metadata` carries `distance_scale_km` and
  `mean_centroid_distance_km`. A positive `distance_weight` adds to each
  pair's cost that weight times the squared distance between the centres, in
  units of the root mean square distance of the panel's markets from their
  own centre: the variance a shock linear across the map adds to the gap
  between the halves, up to a constant. The term is the covariate penalty on
  the three coordinates of each market's point on the unit sphere
  (`pangeo_helpers.distance`), so every solver takes it unchanged. At the
  default weight of 0 the distances are reported and no design changes. In a
  simulation on real market positions and real weekly temperature anomalies,
  a weight of 0.1 to 0.3 times the plain design's mean pair cost lowered the
  design's error by 3% to 6% where a regional shock was new or stronger in
  the test or the pretest period was short, and cost up to 3% where there was
  none (`docs/pangeo.rst`, "Distance between the halves").
- `separate_threshold` on `PANGEOConfig`: the `adjacency` entry above which
  `separate_halves` keeps two markets out of opposite halves of one pair. At
  the default, 0, the rule is the one the setting had, every positive entry,
  which reads a table of border lengths. A table of commuting or shopping
  flows has a positive entry for almost every two markets, and a threshold in
  its units names the flows that count; an entry equal to the threshold is
  not kept apart. `metadata["separate_threshold"]` records it and
  `metadata["separated_pairs"]` the number of market pairs kept apart. A
  threshold without `separate_halves` raises.
- `adjust_covariates` on `PANGEOConfig`: time-varying columns the treatment
  cannot move (realized weather). With `post_col`, their slopes are fitted on
  the pre-period rows with market and period effects
  (`covariate_adjustment.twfe_covariate_beta`), and each market's outcome
  loses the slopes times its covariates' distance from the all-market mean of
  the period, measured from the market's pre-period level, before any effect
  is estimated. `adjust_mean_regressor` (default on) adds each covariate's
  all-market mean to the augmented DiD as a regressor; with it on, the
  augmented DiD equals the same regression on the outcome less the whole
  `x'beta`. `results.effects.covariate_adjustment` carries the slopes, the
  regressors kept and dropped, the share of post-period values outside the
  pre-period range and what the adjustment took off each estimate. The design
  does not read the covariates, and without the option every number is
  unchanged.
- `q_pair_search` on `PANGEOConfig`: with the group size chosen automatically
  (`max_supergeo_size=None`), each size is also designed at rising floors on
  its pair count, and `q_selection` chooses among all of those designs instead
  of among each size's cheapest one. Every design is a row of
  `metadata["q_sweep"]`, with its floor under `"min_pairs"`, and
  `metadata["q_pair_floor"]` is the floor of the design returned, so
  `max_supergeo_size=q_selected` with `min_pairs=q_pair_floor` reproduces it.
  Off by default, and with it off every design and number is unchanged; the
  sweep's rows gain the `"min_pairs"` key and the metadata `"q_pair_search"`
  and `"q_pair_floor"`. Refused with a size given, with `strata` and with
  `max_stratum_size`. `columns.solve_exact` and `run_pangeo` take `pools`, a
  dict that keeps an arm's scored groups for later calls on the same arm.
- PANGEO reports a time-based MDE beside the sign-flip one
  (`MDEPoint.time_based`, and `*_time_based_mde_*` columns in
  `power.summary()`), and the matching test after the experiment
  (`effects.time_based`, `effects.time_based_summary()`). Both take their noise
  from held-out runs as long as the experiment, so they are finite at any number
  of pairs, where the sign-flip MDE is infinite at five or fewer (alpha 0.05).
  They assume the experiment's periods are no noisier than the held-out ones.
  Every existing number is unchanged.
- `dtw` on `GEOXConfig`: the weight, in [0, 1], on dynamic time warping
  distance when ranking each market's neighbours, GeoLift's `dtw`. The
  ranking is a port of MarketMatching's `best_matches` (Sakoe-Chiba band of
  one period, absolute local cost, the `symmetric2` step pattern, distance
  scaled by the anchor's total), each market's neighbours ordered by
  `dtw * rank(distance) + (1 - dtw) * rank(-correlation)`, ties kept in name
  order. The distance kernel is compiled with numba, with a numpy fallback
  that gives the same distances.
- `g_prior_scale` on `CMBSTSConfig`: the scale `c` of the coefficient prior
  `beta ~ MN(0, c (X'X)^-1, Sigma_eps)`. `None` resolves to `100 * T0`, the slab
  of `bsts` behind Brodersen et al. (2015); `1.0` is the `CausalMBSTS` prior. It
  needs a regression block and must be positive. `CMBSTSPosterior.coefficients`
  reports each regressor's posterior-mean coefficient per series (a draw that
  excludes it counting as zero), in the order of `inclusion_probs`.
- `population_tolerance` on `TBRConfig` (searched mode): a treatment group of
  size k is admissible only when its anchor distance, the RMS gap between the
  treated aggregate's path and the population's (the sum of every geo), each
  scaled to its own mean over the scoring window, is at most the factor times
  `d_min(k)`, the closest a group of that size the other rules admit comes.
  `d_min` is enumerated up to two million candidate groups per size and found
  by a one-swap descent above that, which can only loosen the bound. The greedy
  keeps every recorded size within the bound and continues from the size's
  closest group when it cannot reach an admitted one, so every size still
  returns a design; the local search and the calibrated placebo draws respect
  it too. Each `TBRMMDesign` gains `population_distance`, reported with the
  tolerance on or off, and `TBRResults.population_tolerance` is a frozen
  `TBRPopulationTolerance` with `d_min`, the threshold, the method and the
  closest group per size. Recommended at 1.5 with `objective="relative"`: in
  simulated panels where the lift varied with trend sensitivity it cut the
  bias against the population lift from -1.03 to -0.18 points and raised
  coverage from 55% to 82%. Treatment-eligible geos and the population need
  positive means. The default `None` leaves every existing output unchanged,
  pinned by golden values on the GeoLift panel.
- `objective="relative"` on `TBRConfig`: the searched mode ranks designs by
  relative MDE, the required impact as a share of the treated group's expected
  outcome over the test. The key is the single number `level / required_impact`,
  `level` the treated aggregate's mean over the scoring window, with no gates
  and no correlation term; each design's `detail` reports `required_impact`,
  `level`, `relative_mde`, `corr` and `r2`. Control matching for a fixed
  treatment group is unchanged in kind; the comparison across treatment groups
  and across sizes is by relative MDE. Every treatment-eligible geo needs a
  positive mean on the scoring window, and the fit names those that do not.
  It works with `search="local"`, whose batched screen and confirmation now
  take the objective, and with `inference="calibrated"`. The default
  `objective="reference"` and `objective="paper"` are unchanged, pinned by
  golden values on the GeoLift panel.
- `inference="calibrated"` on `TBRConfig` (#1043): TBR's cumulative effect keeps
  its point estimate and takes a calibrated interval, a Dirichlet-process
  predictive (Florens and Rolin 2024, eq. 5.13) that mixes the posterior with
  the regression's standardised errors on honest blank windows, the last
  `blank_periods` pre-periods (default three test lengths), pooled over the
  real design and `n_placebos` placebo designs and trended to the experiment's
  distance from the design period. In searched mode the design search runs on
  the pre-period minus those periods. `report.cumulative` carries the
  calibrated band; `TBRResults.calibration` (also `report.calibration`) is a
  frozen `TBRCalibration` with both bands, the trend, the factor `k` per
  horizon and whether the split was honest. Each design gains
  `calibrated_required_impact`, k at `n_test` times the reference's required
  impact, and the power table a column for it; the ranking does not change.
  The default `inference="posterior"` is unchanged.
- MAREX's exact backend reports how its search reached the design (#774):
  `res.search`, and `res.clusters[label].search` per cluster, an
  `ExactSearchDiagnostics` that is `None` with `backend="mip"`. It counts each
  candidate's fate (cleared by its closed-form bound, by the weakly-targeted
  coupling bound, by its treated-side fit, left without a control, stopped by
  the fit cutoff, or fitted), and the six add to the candidate count. It also
  holds a log-binned histogram of how far the discarded bounds cleared the
  incumbent, the bounds that fell back to zero, the coupled fits' steps and
  largest stopping gap, and the seconds by phase. A bound that falls back to
  zero, or a certificate that leaves treated sets unresolved, warns with
  `MAREXSearchWarning`. The summary has a fixed size, about 850 bytes, and
  merges across clusters; filling it adds about 0.3 percent to a search's
  function calls.
- `outer_restarts` and `outer_restart_seed` on `SparseSCConfig`: extra starting
  points for the outer V-solve at each lambda, drawn log-normally around the
  MATLAB initialiser, with `outer_restarts` defaulting to 4.

  The outer V-objective is not convex, and its stationary points are cheap to
  reach for a reason unrelated to fit. On a face of the donor simplex where only
  a few donors are active, `w*(v)` has that many degrees of freedom minus one,
  so the gradient says nothing about the donors that are out; where one donor is
  active it is identically zero. A single start settles at whichever such point
  it is nearest. On Vives-i-Bastida's own 40-predictor California specification
  that is a two-donor point with a training loss of 77.42, against the 1.45 his
  stored V attains, and an ATT of -29.0 where the paper reports -18.2. The
  heuristic starts `1` and `0.1 * 1`, the warm start from the neighbouring
  lambda, Nelder-Mead and basinhopping all return the same 77.42; four random
  draws reach -18.6. Feeding the author's stored V through the same pipeline
  reproduces -18.206, which is what localises the fault to the outer solve and
  not to the data, the inner QP or the lambda selection.

  On the Prop 99 benchmark the ATT moves from a value that varied across BLAS
  kernels to -18.06 against the paper's -18.2. The sweep runs roughly
  `1 + outer_restarts` times as long.

  `outer_restarts=0` does *not* reproduce the previous behaviour exactly. The
  restart feature rides on the fix that ranks candidate starts on the objective
  recomputed at the returned point instead of on scipy's `res.fun`, and that
  ranking runs at every restart count, zero included. Measured across 25 factor
  panels with `outer_restarts=0`: 23 give a bit-identical V, 2 do not. On seed 7
  the selected lambda moves from 1 to 0.398, on seed 19 from 1 to 0. Both are
  cases where `res.fun` had ranked a worse point first.

  Raising `outer_restarts` does not lower the outer objective at every grid
  point, and no test claims it does. A better solution at one lambda becomes the
  champion and the warm start for the next, so a strictly better solve upstream
  can move a later one into a different basin -- measured at 1.75632 against
  1.75548 on a four-point grid. The per-solve ordering does hold and is asserted.

- `SparseSC` now populates `method_details.parameters_used`, which was never
  filled: the outer loss window, the restart count and seed, `robust_selection`,
  `warm_start` and the selected lambda. Which critical point a non-convex solve
  reached is a property of the run a caller may need to act on.

### Changed
- PANGEO's documentation no longer says that the effect estimate is valid only
  under parallel trends. The coins make the estimate right on average and the
  sign-flip test valid however the markets move; parallel trends decides how
  far off one toss is likely to be, and the time-based test does rest on it
  ("Identifying assumptions", with the numbers in
  `benchmarks/studies/supergeo/parallel_trends.py`). No code changes.
- PANGEO returns a design made on the whole pre-period, and its augmented DiD
  has no time trend by default. An experiment designed by an earlier version
  must be analysed with `refit_design=False, att_trend=True`. The analysis run
  (`post_col`) rebuilds the design from the pre-period rows, so under the new
  defaults it would form other pairs than the ones that were treated, and
  nothing in the data can reveal it. The two settings together restore every
  number of the earlier version.
  - `refit_design` (new, default `True`). The design was made on the first 70%
    of the pre-period (`frac_E`) and judged on the rest, and that design was
    the one returned. It is still made and judged so, and it still settles the
    group size, the pair floor, the count left out under `exclude_pairs="cv"`,
    `results.power` and the price of the strata. A second solve with those
    choices, on every pre-period week, now makes the design returned. The first
    is kept on `results.validation` (`ValidationDesign`), and the time-based
    test takes its standard error from it, since the design returned has read
    the weeks that noise is measured over. For the same reason the returned
    pairs' `holdout_resid` and `ratio_resid` are empty and
    `metadata["n_holdout"]` is 0; both are on `results.validation`. The
    sign-flip test and its interval
    come from the coins and are exact for either design. With nothing to judge
    (a fixed size, `compute_power=False`, no `"cv"` count, no price of the
    strata, no post period) one solve on every week is made. With `verbose` on,
    a line opens each solve.
  - `compute_pangeo_power` and `simulate_trimmed_power` warn
    (`PangeoInSampleNoiseWarning`) when a design's pairs carry no residuals
    from held-out weeks, since the minimum detectable effect is then too small.
    Pass `results.held_out_designs` to them, not `results.arm_designs`.
  - `att_trend` defaults to `False`. The estimator of Li and Van den Bulte
    (2022), eq. (2.4), regresses the treated average on a constant and the
    control average; the linear trend was PANGEO's addition. It stays as an
    option for pairs that drift apart steadily. The default also moves
    `results.power`, and through it the group size chosen with
    `max_supergeo_size=None`.
- PANGEO's parallelism R^2 divides by the average movement of a pair's two
  halves. The reported `parallelism_r2` (and `mean_parallelism_r2`) divided by
  the treated half's movement, so the same design reported a different number
  under another `assignment_seed`; `objective="r2"` divided by the movement of
  the half holding the market listed first, so its design could change with the
  order of the markets, and the number it optimised was not the number
  reported. Both are now one symmetric quantity: with pairs of single markets,
  `objective="r2"` returns the pairing with the highest mean reported R^2. For
  groups of three supergeos the R^2 is 1 less the group's `gap_variance` over
  the average movement of its three supergeos. Reported R^2 values move, and
  designs made with `objective="r2"` can change; the default objective's
  designs, the effects, the intervals, the p-values and the power calculation
  do not read it and stay as they were.
  The analysis run rebuilds the design from the pre-period, so a test that was
  designed with `objective="r2"` by an earlier version has to be analysed with
  that version.
- `numba` is a core dependency (`numba>=0.60`), installed with the package. The
  `fast` extra is gone, and `all` no longer lists numba. The library's solvers
  and kernels (the cover simplex and branch and bound, PANGEO's searches and
  scoring, FDID's selection kernel, the TBR exact kernels, GEOX's time warping)
  import it directly, so `import mlsynth` raises `ModuleNotFoundError` on an
  environment without it. The numba-less paths are removed: PANGEO's root, tail
  and clique LPs always run on the library's simplex, its exact search always
  runs (`search` is never `"unavailable"`), and `mip_backend="auto"` is always
  the library's branch and bound. The numpy forms the compiled code is checked
  against stay as test references, selected by explicit switches
  (`dual_simplex.solve_boxed_lp(engine="numpy")`, `fastqp.KERNEL`,
  `treatment.FLOOR_KERNEL`, `slopefree.PENTAGON_KERNEL` and `PRICE_KERNEL`,
  `oddset.MASTER`). No result changes on an install that already had numba.
- GEOX's augsynth engine defaults to plain SCM: `augment=None`, GeoLift's
  default `model = "none"` (augsynth's `progfunc = "none"`). It was
  ridge-augmented SCM, which is GeoLift's `model = "Ridge"` and stays
  available as `augment="ridge"`. On GeoLift's walkthrough configuration at
  `dtw = 1`, the plain fit matches `GeoLiftMarketSelection` in all 110 cells
  (scaled L2 to 4.2e-8, detected lift to 3.8e-8); the ridge fit matched in
  none (0.0411, 0.0208). A design that set `augment` explicitly is unchanged.
- GEOX's augsynth engine at `fixed_effects=False` fits raw levels with no
  intercept, as augsynth does at `fixedeff = FALSE`, on both the plain and
  the ridge path. The plain path was demeaned whatever the flag said, so
  `fixed_effects=False` returned the fixed-effects fit: on the walkthrough's
  Chicago design its weights were off augsynth's by up to 0.152 and its ATT
  was -64.54 against augsynth's -90.26; it now matches the weights to 8.4e-6
  and the ATT to 1e-3. The conformal refit already demeaned under the flag
  alone, so the p-values were right before and are unchanged.
- Augmented synthetic control fits faster, with the same output to the bit on
  GeoLift's walkthrough. `GEOX(engine="augsynth")` on the walkthrough
  configuration (single-threaded, best of three) goes from 6.71 s to 1.45 s
  with ridge and block inference, 7.70 s to 1.49 s with ridge and iid, and
  22.8 s to 3.2 s with `augment=None`; every column of the design table is
  unchanged. GeoLift-Legacy 2.7.5's `GeoLiftMarketSelection` (commit
  `5ec1b6c`, augsynth 0.2.0, R 4.3.3, reference BLAS) takes 16.67 s with block
  and 21.89 s with iid inference on the same configuration at its default
  `model = "none"`, so `augment=None` went from slower than the reference
  (22.80 s, 23.65 s) to 5.3 and 6.9 times faster. Three changes, each measured
  by switching it off alone:
  - `ridge_augment.simplex_qp`, the base solve of every fit and of each
    cross-validation fold, runs the compiled active set
    (`mlsynth.utils.solvers.fastqp`, moved there from the TBR helpers), which
    now returns the library's verdict with the weights, the same to the bit.
    Off: 3.39 s and 3.94 s on the two ridge arms.
  - The ridge penalty's leave-one-period-out cross-validation scores every fold
    and penalty from one SVD of the matching matrix through the PRESS identity
    (Golub and Van Loan, Matrix Computations, 4th ed., section 6.1.4), with the
    denominator formed as a sum of non-negative terms; the base weights are
    still refitted per fold. A block holdout, a zero penalty, or a panel over
    4,096 periods keeps the per-fold form. Off: 3.49 s and 3.57 s.
  - The iid conformal reference draws its permutations once per (length,
    draw count, seed) and gathers each call's residuals through them. Off:
    2.46 s on the ridge iid arm; block references draw nothing.
- CMBSTS's default coefficient prior is `c = 100 * T0` (see `g_prior_scale`),
  not the `CausalMBSTS` package's `c = 1`, under which the regression is a
  priori worth one observation-noise term and a single control cannot carry a
  shock the level can follow. On the supermarket study the store effects at
  the one-month horizon move from `48.1`, `85.9`, `12.6` (package prior) to
  `58.3`, `92.1`, `13.3`; all are significant and no competitor effect is.
- SPILLSYNTH's outcome-only per-unit synthetic control (`build_unit_sc`, behind
  `method='iscm'`, `'iterative'` and `'grossi'` without covariates) is solved
  exactly by the active set behind `simplex_qp`, in place of the FISTA primitive
  `simplex_lstsq`. On German reunification FISTA ran to its 2000-iteration cap
  on 31 of the 34 leave-one-out fits and stopped short of the optimum on 32, so
  this is a speedup and an accuracy fix at once: a fit takes under 1 ms against
  about 37 ms, and an outcome-only `iscm` or `iterative` fit on that panel runs
  10 to 17 times faster end to end (5 times on an 80-unit panel).

  The estimates move to the optimum. On German reunification the inclusive ATT
  goes from -1367.76 to -1351.86 and the naive SCM ATT from -1305.95 to
  -1297.48; with `iscm_intercept=True` the inclusive ATT goes from -1278.79 to
  -1275.53, which is Melnychuk's algorithm solved to the simplex to 1e-7 USD
  where it was 3.3 USD away. The iterative ATT goes from -1390.03 to -1381.47,
  and grossi's direct effect from -1605.11 to -1614.69. Covariate mode is
  unchanged.
- SYNDES two-way exact backend: the mirror rule (#838). A design and its
  complement fit the pre-period equally well, so when no restriction names a
  side, `K=None` searches the sizes up to `N / 2` and returns the design with
  fewer treated units, and `K = N / 2` searches only the designs that treat
  unit 0 (`MIRROR_UNIT`). A search that returned the complement before now
  returns its mirror, with fewer treated units or, at `N / 2`, the one that
  treats unit 0; the objective value does not change.
  `raw_results["mirrored"]` records whether the rule applied. Above the
  candidate limit this halves the search at `N / 2`.
- The general convex solvers moved out of `mlsynth.utils.bilevel` into a new
  `mlsynth.utils.solvers` package: `active_set`, `minnorm`, `simplex`, `nnls`,
  `accelerate` and `ridge_augment`. `bilevel.ridge_inference` moved to
  `mlsynth.utils.conformal.ridge_inference`, joining `inversion` and `refit`,
  and `bilevel.jackknife_plus` to `mlsynth.utils.jackknife_plus`. `penalized`
  stays in `bilevel`, which is where it belongs.

  None of the six moved solvers reaches for the V machinery, while 56 modules
  import `active_set`, 28 `minnorm`, 24 `simplex` and 22 `ridge_augment`. The
  typed layer in `mlsynth.utils.weights`, this library's general interface for
  weight solving, imported from one estimator family's package.

  `mlsynth.utils.bilevel` no longer re-exports the moved symbols, so
  `from mlsynth.utils.bilevel import solve_simplex_qp` and the other moved
  names raise `ImportError`. Import them from `mlsynth.utils.solvers`.
  `mlsynth.utils.fscm_helpers.bilevel` is a different package and is unchanged.

### Fixed
- PANGEO's percents on an outcome whose level is negative (a net margin, a
  change on the year before). The design-based percent MDE was
  `mde / baseline * 100` with the baseline's sign kept, so it was negative
  there, and the automatic group size, which takes the smallest percent, took
  the design with the largest MDE: on a 20-market panel moved to a level near
  -1990, at `power_alpha=0.10`, the scores of sizes 1 and 2 were -0.039 and
  -0.040 and size 2 was chosen. Under `q_selection="pareto_1se"` the fit
  raised `max() iterable argument is empty`, the score's standard error being
  a negative share of a negative score. The percent is now of the size of
  the level, `mde / |baseline| * 100`, the form the time-based MDE had.
  `att_pct` and its interval take the same form: on a negative level the
  percent had the sign opposite to `att` and the interval's ends were in the
  wrong order. Nothing changes on an outcome whose level is positive.
- PANGEO's pair-level sign-flip test (`effects.randomization`) counts the
  observed assignment among its patterns past 14 pairs, where the patterns
  are drawn. It drew 20,000 patterns without it, so an estimate no drawn
  pattern reached had a p-value of exactly zero (40 pairs with every contrast
  of one sign), which rejects at every level; a test on drawn patterns keeps
  its level with the observed assignment among them (Ritzwoller, Romano and
  Shaikh, arXiv 2406.09521v2, Remark 2.1). The p-value is now at least
  1/20,000 there and changes by at most that; up to 14 pairs, where every
  pattern is enumerated, nothing changes. The program-level test already
  counted it. `PowerCurve.power_model` is `"undetectable"` past 14 pairs when
  `power_alpha` is below 1/20,000, where that test cannot reject; it read
  `"t"`. The pair-count search (`q_pair_search`) at such a level finds no
  count of pairs the test can reject at and returns the sweep without the
  search.
- SDID's two-step covariate adjustment (`covariates_method='two_step'`) raises
  when a covariate has no slope to fit, and names it. A covariate that is
  constant, or varies only by unit, only by period, or as a sum of the two, is
  explained entirely by the unit and time effects; the fit returned a slope of
  any size on it (3.0e11, 6.9e11, -8.6e10 and -2.3e11 on four seeds of a
  12-unit, 20-period panel) and adjusted the outcome with it. The same holds
  for a covariate the effects and the covariates listed before it explain
  together. The rule is on the covariate regressed on those: `1 - R^2` at or
  below the rounding unit, 2.2e-16. A fit whose rows leave fewer
  degrees of freedom than covariates once the effects are fitted raises with
  the count, and a row with no unit or no time label raises a data error.
- The same adjustment removes the unit and time effects by one solve, not by
  alternating sweeps of means: closed form on a balanced panel, one Cholesky
  factorization of the period system otherwise. The sweeps stopped on an
  absolute change of 1e-12, so they ran all 200 passes on a covariate measured
  in units of 1e5 (4.8 ms where the solve takes 0.05 ms, at 50 units by 40
  periods) and stopped early on one measured in units of 1e-6, leaving up to
  2.6e-8 of an absorbed covariate behind. Slopes on covariates that have one
  move by rounding only.
- The helper lives in `mlsynth.utils.covariate_adjustment`, shared;
  `mlsynth.utils.sdid_helpers.covariates` re-exports its names.
- GEOX augsynth: the conformal test refits the fitted estimator. augsynth
  refits under the null with the fitted model's `progfunc` and penalty; the
  engine's three conformal calls (the power sweep, the readout p-value and
  its interval) refitted ridge whatever was fitted, and under `augment=None`
  re-selected a penalty on the window holding the injected effect, which
  absorbed it (48 of 110 block p-values matched GeoLift). `conformal_refit`
  derives the refit from the fit: plain refits plain, ridge refits ridge at
  the fitted penalty. All 110 now match, and the walkthrough runs in 2.4 s,
  not 77 s.
- GEOX's rank is formed before the budget gate, as GeoLift's is: it ranks
  every design, then keeps those within budget and re-ranks them with ties at
  the minimum. Gating first moved the mean of dense ranks when rows left the
  field (2 of 24 shortlist ranks off at `dtw = 0` block, 6 of 24 at iid).
- CMBSTS: the control regression did not reach the counterfactual (#1074).
  The sampler drew the state path from the outcome alone, as the paper's
  Algorithm 1 and `CausalMBSTS` do, so the random-walk level absorbed whatever it
  could follow and the coefficients were fit to the residual. A common shock
  carried by the controls was scored as an effect: on the issue's panel (true
  ATT 0) the ATT was `+256.8` with a 90% interval of `[+191.0, +317.2]`, the same
  as with no controls. Each iteration now draws the coefficients with the states
  integrated out (a Kalman pass over the outcome and the design together) and
  the states given the coefficients, a partially collapsed Gibbs sampler for the
  model the paper states; the same panel gives `+6.3` `[-14.7, +29.2]`. The
  in-sample fit (`counterfactual_full` before the intervention) now includes the
  regression. Without a regression block the sampler is unchanged.
- TBR under `population_tolerance`: calibrated inference received a fraction
  of the placebo designs it asked for, and the local search abandoned most of
  its restarts. Above 20,000 candidate groups the placebos were 4,800 uniform
  draws kept when the rules admitted them, and each restart had 50 tries; the
  tolerance admits few groups (a median of 1 in 1,494 groups of four on
  simulated 80-market panels at 1.5), so on 200 such panels the calibration
  pooled a median of 3 placebos of the 24 requested and none in 35 of them,
  and its 80% band covered zero under no effect 63% to 77% of the time with
  three or fewer. `PopulationTolerance` now lists the groups within it from
  its closed-form distance, confirming each with `admits`, up to two million
  candidates per size, and samples them in vectorised batches above that (at
  most ten million draws); the placebos and the restarts take their treatment
  groups from it, filtered by the business rules. Each consumer receives
  `min(requested, admissible)` groups up to that limit, and
  `calibration.n_admissible` is exact whenever the list was needed. Without
  `population_tolerance` every output is unchanged, pinned by the GeoLift
  goldens.
- SPILLSYNTH accepted an infinite outcome. The missing-cell check uses `isna`,
  which passes `inf`, and every method then returned an ATT of nan or -inf, or
  an IndexError from inside the solver. `prepare_spillsynth_inputs` now raises
  `MlsynthDataError` naming the units, and `build_unit_sc` refuses an empty
  donor pool and non-finite outcomes for its target and donors: the active set
  returns weights for a design carrying a NaN, where FISTA crashed on one.
- `mlsynth.utils.sparse_sc_helpers.optimization.default_v20` returned all-NaN
  for a single-donor panel. With one donor `ddof=1` leaves the predictor
  standard deviation undefined, and the guard folded only `sd == 0`, so the NaN
  passed into the start point. Non-finite standard deviations now fold to 1
  alongside zero.
- The `optimization` module docstring labelled `outer_loss_window="validation"`
  as the paper default when `SparseSCConfig` selects `"training"`.

- `fgrc_n_random` and `fgrc_nstart` on `CLUSTERSCConfig`: the two restart counts
  for fGRC clustering (`cluster_method="fgrc"`), both defaulting to 40, which is
  what the port already used. They were not reachable from the config, so a user
  whose cluster assignment moved between runs had no way to spend more restarts
  on it.

  Yamamoto and Hwang (2017, Section 5) report that the number of local optima of
  the fGRC objective varies with the data condition and recommend implementing
  the method with many random initial starts. `fgrc_n_random` restarts the
  loading matrix; `fgrc_nstart` restarts the k-means step within each of those;
  the lowest-loss solution is retained. The defaults are more generous than the
  authors' own R package, whose `N.random` defaults to 1.

  The restarts minimise over starting points, so raising them cannot raise the
  retained loss, and a test asserts that ordering instead of a fixed number.
  Passing the defaults explicitly reproduces not passing them, on both the ATT
  and the cluster labels.
- `mlsynth.utils.clustersc_helpers.rpca.selection`: the number-of-clusters stage
  of Yamamoto and Hwang (2017) Algorithm 1, which neither this port nor the
  authors' own R package previously implemented -- as a diagnostic. It is
  deliberately not a configuration option: `fgrc_k` stays whatever you set, and
  nothing in `CLUSTERSCConfig` reaches the rule.

  The rule is a self-consistency check. For a candidate K the method is fitted,
  the Gap statistic (Tibshirani, Walther and Hastie 2001) is computed on the
  resulting component scores over a wider grid of k, and K is accepted when
  `argmax_k Gap(k | L_C, L_D, K) = K`. Two measurements say why the number it
  produces is not something to act on unread.

  The acceptance is not independent of the fit it checks. The Gap is read on the
  subspace fGRC chose under the assumption of K clusters, against references
  drawn inside that same fixed subspace. On white noise at N=30 with c2=1 the
  fitted subspace puts its Gap maximum at K in 10 to 11 replications out of 12,
  against 0 to 2 for a random projection of the same basis, which is chance. On
  structureless 18-unit panels with c2=1, every replication accepted a
  candidate.

  A maximum at an end of the evaluation grid is a property of the grid. On the
  17-unit Basque panel it moves with the grid -- 1, 6, 8, 10, 12, 16 for grids
  1..4 through 1..16 -- and the K that follows moves the donor pool from 15
  units to 9 and the ATT from -0.365 to -1.212.

  `FGRCSelection` reports both: `boundary` names the candidates whose curve
  peaked at an end of the grid, they are excluded from acceptance and from the
  relaxation, and `selected_k` is `None` when that leaves nothing. `one_se`
  carries Tibshirani's one-standard-error reading, which is the conservative
  instrument: across 18 structureless panels it answered k=1 on all 54 candidate
  curves, and on the paper's planted design it answers 3. The evaluation grid
  must now extend past the largest candidate, and a panel too small for such a
  grid is refused instead of silently truncated -- on five units the old
  truncation reported two candidates as accepted on pure noise.

  Validation is against the planted design of the paper's Section 5 and against
  the null of that same design with the separation removed. Only this stage of
  Algorithm 1 is implemented; the smoothing lambda by GCV and the penalties by
  pseudo-F are taken from the caller.
### Fixed
- FDID's reported standardised ATT carried a stray factor of
  `sqrt(post_periods)`. Li (2023) Proposition 2.1 gives the statistic as
  `sqrt(T2) * ATT / sqrt(Omega_1 + Omega_2)`, and this module's standard error
  is `sqrt(Omega_1 + Omega_2) / sqrt(T2)`, so the statistic is `att / se` and
  the scaling was applied twice. On Li's own Hong Kong panel `SATT` read 22.65
  where her MATLAB prints 5.49, a factor of `sqrt(17)`.

  Only that field moved. The confidence interval and the p-value are built from
  `att / se` directly and already matched Li's released values, so a result
  carried a test statistic and a p-value that disagreed about the same fit: on a
  panel near the significance boundary, `P-Value` 0.216 beside a `SATT` of 3.911,
  whose two-sided tail is 0.000092. Anything read off `Effects.SATT` on a
  borderline effect could have been the opposite conclusion from the p-value
  beside it.

  The suite had the correct statistic in three places and compared none of them
  to the reported one: the p-value, the confidence interval, and
  `benchmarks/cases/fdid_normality_mc.py`, which rebuilds `r.att / r.att_se` by
  hand and never reads `r.satt`. The regression tests assert the identity from
  four directions, one of which -- that the p-value is the two-sided tail of the
  statistic printed beside it -- needs no reference at all.
- The GEOX engine property suite skips an engine whose optional dependency is
  absent instead of failing it. Registering `engine="mvbbsc"` put an engine that
  needs numpyro into a registry that `tests/test_geox_engine_properties.py`
  parametrizes over unconditionally, so in any environment installing
  `requirements.txt` alone the eight mvbbsc cases raised
  `MlsynthEstimationError: MVBBSC requires NumPyro` instead of reporting the
  engine absent.

  The pull request gate did not see it. `build.yml` runs `pip install numpyro`
  explicitly, so both PRs were green; `coverage-badge.yml` and `mutation.yml` do
  not, and the daily badge went red on main with exactly those eight failures.

  `Engine` now carries `requires`, the optional imports an engine cannot fit
  without, and the suite reads it from the registry instead of naming engines,
  so a later engine inherits the behaviour. An engine module still imports its
  dependency inside `fit_once` and never at module scope, which is what lets the
  registry be resolved without it.

  `mutation.yml` installs numpyro too, and that one was the worse exposure: the
  bayes tests `importorskip`, so a target whose tests all skip exits 0 and the
  harness reads the mutant as having survived. That reports confidence nobody
  measured, which is the one outcome `tools/mutation/run_mutants.py` is written
  to refuse.

### Fixed
- `test_scale_invariance_of_weights` no longer asserts against a constant the
  sampler's own spread can exceed. MVBBSC standardizes internally, so rescaling
  every series leaves the posterior weights alone -- exactly, in arithmetic. The
  sampler is where that stops being exact: `(1000*y - mean(1000*y))/std(1000*y)`
  is not bitwise `(y - mean(y))/std(y)`, the two standardized panels differ by
  about 1e-14 in float64, and NUTS carries that into the draws. In single
  precision, NumPyro's default, the difference rounds away and the check comes
  back at 0.0; MTGP and BPSCS call `numpyro.enable_x64()` at import and it is
  process-wide, so which of the two happens depends on what else the process
  imported.

  At the 80-draw chains the check used, the measured numbers say the 0.05
  constant was never a bound. Across eight panels under x64 a rescale moved the
  posterior-mean weights by a median of 0.0211 and at most 0.0374, and refitting
  the same panel at another seed moved them by a median of 0.0213 and at most
  0.0384 -- the same distribution, which is the invariance holding. A constant
  1.4x above that floor passes on luck, and on one CI build it drew 0.0587 and
  failed.

  The check now bounds the movement by the sampler's own re-run spread, measured
  in the same process on the same panel, with 0.05 kept as a floor since two
  seeds can land close by chance. That comparison is build-independent where a
  constant is not. The chains are also lengthened to 400 draws, which halves
  both quantities (0.0072 median movement against 0.0102 median spread) and
  costs no measurable time, since compilation dominates. A mutant that drops the
  scale divisor is killed, so the looser bound still catches the defect the
  check exists for.
- MVBBSC no longer depends on the order its donors arrive in. Donor column order
  carries no information about the effect -- the pool is a set -- but NUTS walks
  a parameter vector, so permuting the simplex coordinates changes the
  trajectory and two runs at one seed disagree by however far it diverges. On
  the German reunification panel, permuting the 16 donors moved the
  posterior-mean weights by 7.2e-3 and the mean post-1990 ATT by 6.03, which is
  0.29% of the estimate: an answer that changed because somebody sorted a
  dataframe. `run_mvbbsc` now sorts the donor columns lexicographically on the
  pre-period before sampling and maps the draws back, so every permutation of
  one donor set presents the sampler with one input and the weights still come
  back against the columns the caller passed. The relation is exact, so the
  tests carry no tolerance. `mvbbsc_germany` still passes on its existing pins
  (mean_att -2078 against -2080 +/- 500, pre_rmse 61.8 against 62.2 +/- 20).

  The tests are parametrized over `target_accept`, and that is not incidental.
  It defaults to 0.8 and moves the ATT on this panel by 5.92, the same size as
  the 6.03 the donor order moved it, so a check at one setting is a check where
  two effects of equal magnitude can cancel. The pre-fix natural order at 0.9
  and the post-fix canonical order at 0.8 agree to 0.1 by coincidence, which is
  enough to make a working fix look inert. Two mutants in
  `tools/mutation/targets.toml` pin both halves: dropping the canonicalisation,
  and returning the weights in the sampler's internal order so every weight is
  attributed to the wrong donor while the ATT stays correct.

### Added
- `engine="mvbbsc"` on GEOX: the Bayesian synthetic control of Martinez and
  Vives-i-Bastida (2024) in the slot augsynth occupies, needing the `[bayes]`
  optional dependency. Nomination, backtest windows, effect injection, the power
  sweep, the MDE rule and the composite rank are untouched, so the engine
  supplies the fit and the null and nothing else. Two things differ from calling
  `mlsynth.MVBBSC` on the same panel, and both follow from what a scoring loop
  asks. The ATT interval carries the pre-period AR(1): a
  design's readout averages a post window, so under an iid shock its variance
  falls as sigma^2/h while under positive autocorrelation it falls more slowly.
  On Meta's GeoLift panel, every one of its 40 locations taken in turn as an
  untreated placebo, a nominal 90% interval on the iid shock covers 65% and this
  one covers 87.5%, against augsynth's conformal 89.7% at 1.7x the width. Donor
  order is handled in `run_mvbbsc` (see Fixed), so the engine inherits that
  invariance instead of re-imposing it, and it is exact. Scale and location
  equivariance are not exact and hold at the engine's declared `fit_tolerance`
  (see Changed).
- `Engine.fit_tolerance`: the relative precision at which an engine reproduces
  itself on one panel, declared on the engine and read by the metamorphic
  property suite. `sdid` and `augsynth` solve deterministic programs and keep
  the 1e-6 default; `mvbbsc` samples and declares 5e-2.

  The number exists because the suite's fixed 1e-6 was asserting a rounding
  accident. Rescaling or shifting a panel is exactly equivariant in arithmetic
  and the model's standardization is not bit-exact in floating point: the
  standardized arrays reaching the sampler differ in the last ulps, 1.3e-14 on
  a rescale and 6.7e-15 on a shift. NumPyro samples in single precision by
  default, where that difference rounds away and the relations held to 0.0
  exactly. MTGP and BPSCS call `numpyro.enable_x64()` at import and it is
  process-wide, so in a full-suite run the difference survives and NUTS carries
  it into the draws -- 4.3e-03 on a rescale, 2.1e-03 on a shift. The engine was
  green on its own file and red in the suite, and which it was depended on what
  had been imported first.

  5e-2 is measured. Over six generated panels a rescale moved the posterior
  weights by at most 5.7e-3 and a shift by 1.1e-2, while refitting the same
  panel at another seed moved them by 1.2e-2 -- the transformation costs no more
  than running the sampler again, which is the claim the relation is making, and
  5e-2 is twice the worst of those. `test_a_transformation_moves_the_fit_no_more_than_refitting_does`
  asserts that sharp form directly, and
  `test_the_metamorphic_relations_hold_in_double_precision` re-runs the relations
  in a subprocess with x64 on, since a single process cannot test both modes.
  The donor-order relation is unaffected and stays at 1e-6.

  The global-state leak itself is untouched here: whether a NumPyro estimator
  runs in single or double precision still depends on whether MTGP or BPSCS was
  imported earlier in the process, and on one panel at one seed that moves
  MVBBSC's posterior-mean weights by 6.4e-3. That is a shared-helper fix and
  belongs on its own branch.
- `inference="bayes"` in the GEOX vocabulary: the posterior predictive of the
  Bayesian engine. Available on `mvbbsc` alone, and also the only null that
  engine admits, since substituting a placebo or conformal procedure would
  report a quantity the estimator did not produce -- the argument by which
  `sdid` already refuses conformal. The readout is a credible interval and a
  posterior tail probability, carrying `max_rhat` and `n_divergent` so a design
  scored on an unconverged chain is visible as such. The other engines' defaults
  are unchanged: placebo for `sdid`, conformal for `augsynth`.
- `benchmarks/cases/geox_mvbbsc_equivalence.py`: certification by equivalence.
  The engine and the estimator agree identically on West Germany -- the
  posterior-mean counterfactual, the ATT and the donor weights all to 0.0
  maximum absolute difference, pinned without a tolerance because the two are
  one sampler call on one standardized panel and anything else would mean the
  wrapper introduced a transformation. Both sides are compared at float64:
  NumPyro samples in x32, so measuring the engine's upcast draws against the raw
  output reads as a 1.8e-08 disagreement that is precision and not computation,
  and the counterfactual hides it because a matrix product promotes implicitly
  where a mean over draws does not. Reversing the donor columns changes nothing
  the engine reports. The agreed ATT sits inside the band `mvbbsc_germany`
  already pins and beside bsynth's -2075, so the equivalence is anchored to the
  external reference and not only to itself.
- `conformal_horizon` on `PPSCMConfig`: a conformal band on each treated unit's
  CUMULATIVE effect, reported on `PPSCMUnitFit` as `cumulative_effect`,
  `cumulative_lower`, `cumulative_upper` and `cumulative_windows`. PPSCM reported the
  cumulative effect as a point estimate with no interval calibrated for it; its
  per-unit bands carry only the CFPT out-of-sample term, and the in-sample bound
  mlsynth ships assumes unconstrained weights where PPSCM's live on a simplex.
  Calibration slides an origin across the pre-period and treats every unit as adopting
  there: the partially-pooled fit produces all of them in one solve, so a pass costs
  one solve per origin rather than one per unit per origin, and each unit's summed
  out-of-sample error is one conformity score for it. The half-width is the shared
  `conformal.cumulative_conformal_interval`, so the order statistic keeps a single
  definition across estimators. The band is additional rather than a mode
  (`inference_method` still selects the bootstrap or jackknife behind the ATT) and is
  off unless the field is set. Too few non-overlapping windows for the requested level
  gives an infinite band rather than one that does not cover.

### Added
- `inference="conformal_cumulative"` on `VanillaSC`: a prediction interval for the
  cumulative (total) treatment effect over `conformal_horizon` post-periods,
  defaulting to the whole post-period. mlsynth already reported the cumulative
  effect as a point estimate, and the one existing "total" band rescaled a
  per-period interval by the horizon; this calibrates a band for the sum itself.
  The half-width is the split-conformal order statistic of *summed* out-of-sample
  errors, collected by refitting at sliding non-overlapping origins across the
  pre-period, so neither in-sample optimism nor an assumption about how
  period-to-period errors accumulate enters. The figure lands in
  `res.inference.details` (`cumulative_effect`, `cumulative_lower`,
  `cumulative_upper`, `conformal_q`, `n_calibration_windows`);
  `ci_lower`/`ci_upper` carry the per-period equivalent only when the horizon
  spans the whole post-period, since a shorter window is not the ATT. Too few
  non-overlapping windows for the requested level warns and returns an infinite
  band rather than one that does not cover.
- `mlsynth/utils/conformal/`, collecting the conformal machinery into one package
  (following `utils/bilevel/`): `quantile.split_conformal_quantile` (moved from
  `utils/inferutils.py`, which re-exports it, so existing imports are unaffected),
  `scores.rolling_origin_block_sums`, `cumulative.cumulative_conformal_interval`
  and `cumulative_conformal_from_refit`, and `structure.CumulativeConformalBand`.
  The pure combiner takes precomputed scores, so an estimator whose refit produces
  several treated units at once can build its own scores in a single pass and
  reuse the same calibration.

### Changed
- A row whose unit or time key is missing is refused, at three points:
  `BaseEstimatorConfig`, `datautils.balance`, and `datautils._fast_pivot`.
  `balance` counted with `nunique` and `groupby`, both of which skip missing
  values, so a panel whose blanks were symmetric across units satisfied every
  check it made; `_wide_pivot` then pivoted the same frame and pandas kept the
  blank as a level. The two disagreed about what a key is, and the consequence
  moved the estimand: on a 3-unit, 4-period panel treated from period 3, rows
  with a blank time key produced a fifth period sorted to the front and took
  `pre_periods` from 2 to 3, with nothing raised. A blank unit key produced a
  donor column named `nan`. `BaseMAREXConfig` has rejected these all along but
  is referenced 14 times against `BaseEstimatorConfig`'s 150, and 38 modules
  reach ingestion with neither a config nor `balance` in the call path, so the
  refusal lives at all three. Scoped to the keys: a blank outcome still
  constructs and still ingests, which is where this stays narrower than the
  MAREX contract. Breaking for panels that previously passed with blank keys —
  those results were computed against a shifted pre/post window.

### Changed
- `datautils.balance` answers from the panel's key codes instead of two hash
  passes over the frame. Every estimator validates with `balance` and then reads
  with `dataprep`, and between them the `(unit, time)` key structure was
  established three times by three different methods: `duplicated` on the pair,
  `groupby(unit)[time].nunique()`, and the `factorize` + `bincount` inside
  `_fast_pivot` — which runs twice, once for the outcome and once for the
  treatment. The third already answers the first two, and `balance` was 35 to 47
  percent of ingestion cost, more than the pivot it precedes. Same three checks,
  same order, same messages: the verdict is pinned differentially against a
  verbatim copy of the previous implementation over a fixture corpus and over
  generated panels damaged in composable ways. Two details decide correctness —
  a missing key factorizes to `-1` and is left out of the levels, so `len(levels)`
  equals the `nunique()` it replaces and a blank-keyed row is excluded exactly as
  `groupby` excluded it, and the cell index shifts the codes so `-1` cannot
  collide with a real pair; and the duplicate check counts cells only where the
  grid is within twice the row count, the bound `_fast_pivot` already applies,
  because an unbalanced panel is precisely where the grid is not — 4000 singleton
  units would otherwise ask for 128 MB to report an error. Measured: 3.9x on
  `balance` at 840 rows, 2.8x at 500k, 25–29 percent of total ingestion, and a
  full SDID fit 1.05–1.22x faster with its ATT unchanged at `0.0e+00`.
  One verdict deliberately changes, and it removes a version-dependence:
  `groupby`'s `observed` default flipped from `False` to `True` in pandas
  3.0, so a unit column typed as a Categorical carrying a level no row uses
  was rejected as unbalanced below 3.0 and accepted from 3.0 -- different
  answers for the same frame across the supported range. `factorize` reports
  only levels that occur, so the answer is now the same everywhere, and it is
  the right one: a category no row uses is an annotation on the dtype, not a
  unit of the panel.

### Added
- `utils/bilevel/minnorm.py::ridged_gram_reduction_is_safe`: the Gram-reduction
  guard for a design the caller is about to augment with `sqrt(ridge) * I`,
  answered without building or factorising that matrix wherever the ridge
  settles it. The augmented Gram is `X'X + ridge I`, so `lambda_min >= ridge`
  and `lambda_max <= ||X||_F^2 + ridge`, giving
  `sv_min / sv_max >= sqrt(ridge / (||X||_F^2 + ridge))` from one Frobenius
  norm. The bound is one-sided in the safe direction -- clearing it proves the
  answer is `True`, failing to clear it proves nothing and the spectrum runs --
  so decisions are identical to asking `gram_reduction_is_safe` about the
  augmented matrix, by construction rather than by tuning.

### Changed
- SDID's placebo loop asks the Gram-reduction guard through
  `ridged_gram_reduction_is_safe`. A default `vce="placebo"` fit posed 1000
  simplex programs and asked the guard about every one, each answer a full
  singular spectrum, and on a 101x120 panel all 1000 came back `True` decided by
  a ratio four to seven orders of magnitude clear of the 1e-8 tolerance. Nothing
  said a guard must cost less than the solve it protects, so it had grown past
  it: 4.25 s of a 16.6 s three-fit profile, against the batched solver's own
  4.33 s. The unit-weight program carries a ridge and is now certified without a
  factorisation; 1000 SVDs become 500 and the fit goes 4.28 s to 3.64 s with the
  ATT and its standard error unchanged at `0.0e+00`. The time-weight program
  carries no ridge, so the bound is vacuous there and it still pays -- asserted
  in `test_sdid_placebo_guard_cost.py::TestReachOfTheFix` so the limit of the
  fix is visible rather than assumed.

### Changed
- The FISTA warm start that seeds the exact simplex active set is computed in
  `utils/bilevel/active_set.py::solve_simplex_qp` instead of in
  `ridge_augment.simplex_qp`. Being accelerated was a property of one entry
  point, and of the thirteen call sites in the library twelve never supplied a
  warm start: MEDSC, SCD, COMPSC, StackedSC, mlSC, the proximal over-identified
  weights, the two `minnorm` fallbacks and SDID's two simplex programs all
  started from the uniform point. From there the active set sheds one donor per
  pivot, so its work tracked the donor pool and not the support it ends on --
  0.62 to 0.87 pivots per donor from J = 20 to J = 320, against a support that
  grows 7 to 43. Seeded, the same problems take 0 or 1 pivot. That is why SDID
  took 117 inner least-squares solves on a 101x120 panel where `VanillaSC`, which
  entered through the accelerated door, took 31. Speed only: the exact active set
  still determines the weights, and on SDID the two paths agree to 0.0e+00. Pass
  `accelerate=False` for the cold path.
- `fista_warm_start` stops once the seed's support has held for
  `SUPPORT_PATIENCE` iterations (100, sampled every `SUPPORT_CHECK_EVERY`),
  read at the `SUPPORT_TOL` the active set itself pins variables at. Its
  `tol=1e-7` rule tests how far the iterate moved, which is the wrong question
  for a seed whose job is to name the support: on the two SDID programs of a
  101x120 panel the support was final by iteration ~150 and the loop ran to 400.
  The stop now fires at 261 and 231 and takes those two programs from 50.0 ms to
  36.7 ms. The counter arms only after the first coordinate is pinned, since
  FISTA starts at the uniform point where the support is the whole pool and has
  not moved because it has not started. Sizing: one saved iteration is worth
  ~44 us and one pivot the seed fails to save costs about 27 of them, so the
  default is set where the stop fires only on a support that has durably
  settled -- across 27 designs it costs zero pivots against the full run. Pass
  `support_patience=None` for the old behaviour.

### Changed
- `VanillaSC`'s per-fold refit closure is defined once and shared by
  `inference="ttest"` and `inference="conformal_cumulative"`, and takes period
  indices rather than sliced arrays so a covariate-aware refit can subset its
  covariates by the same periods.

### Removed
- `mode="two_way_global_annealed"` and its five `utils/syndes_helpers/relaxed_*.py`
  modules (932 lines), the `relaxed_max_iter` / `relaxed_decay` fields, the
  `RelaxedSolverResults` container, `permutation_test_relaxed_global` and
  `plot_relaxed_design`. The annealed relaxation existed to dodge the two-way
  MIP's cost on problems SCIP could not finish; the treated-set search finishes
  those directly and exactly, so the slower approximate path has no remaining
  use. Breaking: configurations naming that mode now raise `MlsynthConfigError`.
- `utils/syndes_helpers/accelerate.py` and the `accelerate`, `accel_min_tuples`,
  `accel_safety_margin` and `certify_sdp_n_max` fields. The warm start and SDP
  objective cut only ever applied to the two-way branch-and-bound, which is no
  longer the default route, and the certificate that consumed the same lift now
  uses the closed-form Rayleigh bound. `_sdp_moment_bound_two_way` goes with
  them. `utils/miqp_accel.py` stays: `solve_synthetic_design` still routes to it
  when a caller supplies `warm_start_D` or `objective_lower_bound`, though
  nothing in the library reaches it by default any more.
- Donor-side restrictions under `mode="two_way_global"`: `donor_exclusion`,
  `donor_region_col` and `exclude_bordering_donors` now raise for that mode, and
  `donor_constraints` refuses `global_2way` directly. A donor rule reads
  `w[j] - q[j] <= 1 - D[i]`, which ties the control weights to which units are
  treated, so a design stops being scoreable from its treated set alone -- the
  one restriction the search cannot express. `one_way_global` and `per_unit`
  keep them unchanged. Every other restriction (forced, forbidden, cluster and
  adjacency conflicts, stratum quotas, size eligibility, costs with a budget) is
  a predicate on the treated set and is applied during the search.

- The GeoLift market-selection estimators (`GEOLIFT`, `MULTICELLGEOLIFT`) and
  their `utils/geolift_helpers/` package are removed from the public library.
  The two size/attribute eligibility primitives that SYNDES borrowed
  (`eligible_by_size`, `unit_attribute_map`) now live in
  `mlsynth.utils.syndes_helpers.eligibility`; SYNDES, LEXSCM, and MAREX are
  unaffected. `compare_methods` / the design-comparison utility drop the
  `"GEOLIFT"` method and the `from_geolift` adapter (SYNDES / LEXSCM / MAREX
  remain). The remaining design estimators cover market selection under a
  budget.


### Added
- `PDAConfig.lasso_criterion` and `PDAConfig.lasso_mbic_const`: the L1 variant
  can now select its penalty by Shi & Huang's modified BIC,
  `log(sigma^2) + H log(log N) log(T1)/T1 k`, minimised over `fsPDA`'s grid
  `seq(0.01, 1, by = 0.01)`. `lasso_criterion="mbic"` reproduces their
  `lasso.BIC`, which means the fit conventions move with the criterion: no
  intercept and `glmnet`'s column scaling, since the penalty is chosen by
  scoring that fit. `fit_lasso` gains a `standardize` flag for it, and the
  prediction-interval bootstrap refits under the same conventions at the same
  fixed penalty. Checked against `glmnet` 4.1.8: the scaled path agrees to
  5e-09, and on a 20-donor panel both implementations return a penalty of 0.32,
  the same single donor, and a coefficient of 0.51838043. The default is
  unchanged: `lasso_criterion="cv"` is the 5-fold cross-validated rule the
  estimator has always used, and the point estimate it returns is bit-identical
  to before.
- `utils/syndes_helpers/enumeration.py`: the exact two-way backend now builds
  candidate treated sets inside the structural restrictions instead of generating
  every `C(N, K)` subset and testing each one. Forced units, forbidden units
  (including size-ineligible ones) and stratum quotas decide which candidates
  exist, and `design_restrictions` keys each unit to one stratum, so the
  admissible designs are a product of per-group choices that `SearchSpace.size`
  counts exactly without walking. `candidate_limit` is compared against that
  count, so an instance whose unrestricted `C(N, K)` is past the limit is now
  solved exactly whenever the restrictions leave few enough designs -- where
  before it raised `MlsynthConfigError`. Conflict pairs, `costs` with a `budget`
  and the pool's no-good sets do not decompose over a stratum, so they remain
  tests on finished candidates and do not lower the count; an instance carrying
  only those is still refused past the limit. With no restrictions the walk
  reproduces `combinations(range(N), K)` term for term, including order, so no
  existing result moves.

- `mlsynth.save_spec` / `mlsynth.load_spec`: serialize an analysis specification
  to a portable JSON or YAML file and load it back into a ready-to-fit estimator.
  Because a configuration is plain, validated data, everything but the
  `DataFrame` (and any runtime arrays such as adjacency or spatial matrices) can
  be written to a text record, version-controlled, and reloaded -- separating the
  durable record of *what* analysis was run from the data it ran on. The
  DataFrame and matrix payloads are dropped on save and re-attached at load time
  (`load_spec(path, df=..., adjacency=...)`). Adds `PyYAML` as a dependency.
  Covered by `tests/test_spec.py`, including a parametrized check that `load_spec`
  resolves and behaves gracefully for every estimator the package ships.

- `SYNDESConfig.backend` selects how `mode="two_way_global"` is solved (see
  Changed for the default it now takes). `"exact"` searches
  treated sets directly: naming the set removes the `q = w * D` coupling, so the
  outer problem is a choice of treated set and the inner problem is convex. The
  search scores every candidate with the closed form in
  `utils/syndes_helpers/gram`, settles the candidates whose sign conditions are
  slack, prunes the rest against the incumbent, and reaches the projected-
  gradient solver in `utils/syndes_helpers/partition` only for the survivors --
  nought or one design out of thousands on the panels used to develop it. A
  candidate costs one row of a matrix product instead of a branch-and-bound
  node, and `T` leaves the per-candidate cost once the Gram matrix is formed.
  Above a candidate count the search falls back to a swap search reported
  against the Rayleigh bound, and says so instead of claiming a certificate.

  Comparing the two backends needs one caveat: `gap_limit` defaults to `0.05`,
  so the MIP path may return a design 5 percent above the optimum, and does on
  some panels. The two agree on the treated set once the MIP is asked to prove
  optimality (`gap_limit=0.0`); otherwise the exact backend's design is the one
  that is at least as good.

  `backend="exact"` is rejected for `one_way_global` and `per_unit`, where the
  reformulation does not apply. Every other restriction is a predicate on
  the treated set and is applied during the search. `select_by_holdout` takes a
  `pool_fn` so holdout and IC selection reach the new backend. Covered by
  `tests/test_syndes_exact.py`, `tests/test_syndes_partition.py`,
  `tests/test_syndes_backend.py`, `tests/test_syndes_exact_properties.py`, and
  nine semantic mutants in `tools/mutation/targets.toml`.


### Fixed
- `pda_helpers/inference.hac_lrv` divided the lag-`l` autocovariance by its own
  product count `n - l`; every standard HAC estimator, R's
  `acf(type = "covariance")` among them, divides by `n`. The lagged terms were
  inflated by `n / (n - l)`, which cost the autocovariance sequence its positive
  semi-definiteness and broke the claim that `fs` and `hcw`'s `lrvar_lag` branch
  reproduces Shi & Huang's released `fsPDA` package. On their dense simulation at
  `T2 = 50, h = 1` the forward-selection t-statistic was wrong in its third
  decimal; under the correct convention it agrees with their `FS()` to 2e-11.
  The error grows with the truncation lag. Effects, weights and selected donor
  sets are untouched -- only standard errors, t-statistics, p-values and
  confidence intervals move, and only where a fixed lag is in play: `fs` and
  `hcw` at their default `lrvar_lag=None` use the prewhitened Newey-West path and
  are unaffected. The `l2` HAC t-statistic moves by about 1% (Hong Kong
  7.799 -> 7.825, PPI 4.482 -> 4.547), inside the tolerances those benchmark
  cases already carry.

- `utils/miqp_accel.solve_warm_cut` wrote each warm-start bit to the wrong SCIP
  variable on problems above roughly eleven units. cvxpy returns the boolean
  columns as a `set`, and the accelerator iterated it directly, so `warm_bits[j]`
  was paired with whichever column the hash table happened to yield, not with
  entry `j` of the boolean variable. The two orders agree for short index
  runs, which is why small problems behaved correctly and larger ones did not:
  SCIP was started from a design the caller never named. At N=200, K=6 under a
  60 s limit the start left the solver worse off than no start at all
  (objective 0.2151 against 0.2070); it now returns the started design, 0.1812.
  The positions are read in the variable's own order, which for one contiguous
  boolean block is ascending column. No shipped estimator was affected: nothing
  in the library passes `warm_start_D` or `objective_lower_bound` since the
  SYNDES accelerator was removed, so this was a latent defect on a reachable but
  unused path.
- `AccelInfo.warm_applied` is set from what `addSol` returned instead of from
  having called it, and its documentation no longer says the start was
  "accepted". A stored partial start is one SCIP will try to complete over the
  continuous variables, not one it has already adopted.

### Changed
- The fixed-penalty LASSO fit in `pda_helpers/lasso/estimation.py` runs to
  `tol = 1e-12` instead of scikit-learn's default `1e-4`, which is what the
  modified-BIC path needs to reach `glmnet`'s coefficients. The only existing
  caller is the LASSO prediction-interval bootstrap; on Hong Kong its
  counterfactual moves by 6e-06. The `LassoCV` point estimate is unaffected,
  which leaves that bootstrap refitting the cross-validated fit's problem more
  exactly than `LassoCV` solved it -- a gap of the same 6e-06, pinned in
  `test_pda_lasso_mbic.py` and left alone, since closing it would move every
  cross-validated LASSO result in the library.
- `SYNDESConfig.backend` defaults to `"exact"`, so `mode="two_way_global"` is
  solved by searching treated sets instead of by branch-and-bound. `"mip"`
  remains selectable and `one_way_global` / `per_unit` are untouched -- the
  default resolves to `"mip"` for them, since one-way pins the treated weights
  and per-unit carries an `(N, N)` weight matrix, so neither reduces to a search
  over treated sets. Asking for `backend="exact"` there is an error.

  This changes what a two-way fit returns on some panels, and in one direction:
  `gap_limit` defaults to `0.05`, so the MIP could stop at a design 5 percent
  above the optimum, and on the panels in `tests/test_syndes_backend.py` it does.
  The search has no early exit below its candidate limit, so where the two differ
  the new default is the better design. Set `backend="mip"` to reproduce a prior
  result exactly.
- Version bumped to 2.0.0 for the removed public API.
- The SYNDES two-way optimality certificate (`certify=True` with
  `mode="two_way_global"`) now reports a closed-form bound on the Gram matrix
  instead of the SDP / moment lift, and `result.certificate.method` reads
  `"rayleigh"` in place of `"sdp_moment"`. Naming the treated set removes the
  `q = w * D` coupling, leaving a convex program in `G = Y'Y / T`; the two weight
  normalisations are then a pair of linear equalities, and dropping the sign
  conditions gives `lb(S) = 4 alpha / (sigma' R sigma)` with
  `R = alpha H - p p'`, `H = (G + lam I)^-1`, `p = H1`, `alpha = 1'H1`. Since
  `R1 = 0`, Rayleigh's inequality bounds every size-`K` design at once. On the
  panels used to develop it the bound reached 88.8 / 90.6 / 92.0 percent of the
  true optimum at `K = 3 / 5 / 7`, against the lift's 83.2 / 84.9 / 86.2, in
  about 0.1 ms against 0.1--0.23 s. Two consequences for callers: the two-way
  certificate no longer consults `certify_sdp_n_max`, since there is no size at
  which it needs to fall back to the loose continuous bound, and it no longer
  goes absent because a conic solve hit its iteration cap. It does report
  `lower_bound=None` when `G + lam I` is near-singular, which happens as `lam`
  approaches zero on a panel with fewer pre-periods than units; the note names
  the cause. New `mlsynth.utils.syndes_helpers.gram`, covered by
  `tests/test_syndes_gram.py` and `tests/test_syndes_gram_properties.py`.
- SDID solves its placebo draws' weights as one family. Placebo inference
  (Arkhangelsky et al. 2021, Algorithm 4) refits both weight programs once per
  draw and `B` defaults to 500, which is where an SDID fit spends its time: 84
  percent of `sdid_prop99`'s wall clock was inside the simplex solver. The draws
  differ only in which donors are in the design, what the target is, and how
  large the ridge is, and none of that needs its own factorisation -- centring is
  per column so it survives subsetting, and the ridge augmentation carries no
  target rows so with the weights summing to one it enters the Gram as
  `+ ridge I`. `estimate_placebo_variance` now draws every assignment first,
  solves the family through the new
  `mlsynth.utils.sdid_helpers.weights.solve_intercept_simplex_many`, then
  replays; the draws are built in the order the old loop used them, so the RNG
  stream is untouched and the same controls are cast as pseudo-treated. On
  Prop 99 at `B = 500` a fit runs in 0.75s against 1.77s, with the ATT unchanged
  bit for bit and the placebo standard error moving in its eleventh significant
  figure. `sdid_prop99`, `sdid_ddd_hpv` and `seq_sdid_mc` all pass. Available to
  SDID because its weight designs are overdetermined, so
  `gram_reduction_is_safe` passes and the batched and one-at-a-time solvers
  return the same weights and not merely the same fit; it is checked per problem
  regardless. Pinned by `tests/test_sdid_weights_batch.py`.

- mlSC scores its penalty grid in one pass under `lambda_est="cross-validation"`.
  Folding a penalty into the design as a `sqrt(lambda sigma_y^2) R` augmentation
  adds rows carrying no target, so with the weights summing to one the augmented
  Gram is affine in the penalty, `G(p) = (X - Y 1')'(X - Y 1') + p R'R`, verified
  against the assembled design to 1e-9 across the grid. The two matrices are
  formed once, each grid point is a broadcast off them, and the batched active
  set certifies the whole grid together: on the Bottmer et al. panel (108
  training periods, 90 disaggregate controls, 56 grid points) 0.27s against
  4.49s, the same penalty selected, and `mlsc_bottmer`'s agreement with the
  author's `mlSC_estimator` unchanged at `path_a_cv_lambda_rel = 0`.

  The reduction is guarded. Forming the Gram squares the design's condition
  number, which is free only where the design has full column rank -- and this
  grid runs the penalty to zero, where the augmentation is a `1e-8` uniqueness
  ridge. On a rank-deficient training design that ridge is the only thing
  separating the columns and squaring puts it below what float64 resolves: on a
  9-period, 12-disaggregate panel the Gram form then finished 225 percent above
  the optimum at `lambda = 1e-8` and selected a different penalty. The new
  `mlsynth.utils.bilevel.minnorm.gram_reduction_is_safe` decides this from the
  design before anything is solved, and a rank-deficient one keeps the
  one-penalty-at-a-time solve. It states both failure modes the reduction has --
  the other being a design whose minimiser is a face and not a point, where
  both solvers are optimal but land in different places. Pinned by
  `tests/test_mlsc_crossval_batch.py`.

- VanillaSC solves its in-space placebo as one leave-one-out family when there
  are no covariates. The refits fit each column of the donor matrix from the
  others, so the family falls out of a single `Y0' Y0` -- deleting a donor
  deletes a row and a column of it, and each target is itself a column -- and
  `mlsynth.utils.bilevel.minnorm.solve_simplex_loo_exact` assembles them with no
  product with the data per refit. The default no-covariate call is where this
  lands: a Proposition 99 fit is 0.007s with inference off and 0.205s with it on,
  94 percent of that in the solver.

      38 donors x 19 pre     0.209s -> 0.025s     8.5x
      48 donors x 89 pre     0.394s -> 0.038s    10.2x
      119 donors x 30 pre    5.617s -> 0.137s    41.0x

  The p-value is a rank statistic over these fits, so each member is verified
  with `simplex_optimum_is_unique` and any whose minimiser is a face is
  re-solved with the single-problem active set the loop used -- a different
  exact solver has an equal claim there, and the published ranks came from that
  one. p-value, rank, RMSPE ratio and ATT are identical on every panel tried.
  Refits that are not a plain simplex fit keep the loop (covariates, ridge
  augmentation, the penalized backend), which `tests/test_vanillasc_placebo_batch.py`
  asserts by disabling the family solver and requiring the answer not to move.

- STACKEDSC solves each cohort's weight programs as one shared-design family.
  Every treated unit in a donor pool faces the same design and differs only in
  its own pre-treatment target, so with `c_j = A' b_j` and `s_j = b_j' b_j` the
  `j`-th Gram is `A'A - c_j 1' - 1 c_j' + s_j 1 1'`: one Gram and one cross
  product carry the group, and
  `mlsynth.utils.bilevel.minnorm.solve_simplex_shared_design` runs it in
  lockstep. A donor predicate that binds gives one batch per distinct pool, down
  to a batch of one per unit. On a Wiltshire cohort of 89 units against 39
  donors the outcome-only design goes 396ms -> 43ms, 9.3x. The covariate design
  does not batch (see below) and is unchanged.

- STACKEDSC's placebo layer solves each pool as a leave-one-out family. Casting
  every donor as treated in turn and refitting against the rest is one matrix's
  columns fitted against one another, which `solve_simplex_loo_exact` assembles
  from a single `M' M`. Under `donors-only` that matrix is the cohort's design
  and the family is shared by the cohort; under `permutation` -- the default,
  following the reference implementation -- the treated unit's column is
  appended, a donor to every placebo and a target to none. On the Walmart panel
  that is 22,074 programs in 21s where the loop takes 101s, 4.8x, with the
  RMSPE-ranked p-values bit-identical and every other reported statistic
  unchanged to 1e-11.

- `mlsynth.utils.bilevel.minnorm.simplex_point_is_optimal` certifies a simplex
  weight vector against the design it claims to solve, from the KKT conditions
  on `B'(Bw - A)`. The batched solvers now require it as well as uniqueness
  before standing in for the one-at-a-time solve. Uniqueness alone was not
  enough, and the gap is not academic: the Gram reduction squares the condition
  number, so a design merely awkward at `cond(B) ~ 1e7` -- covariates measured
  in different units -- gives a Gram at the edge of float64, and the batched
  active set then converges on that Gram to a point that does not solve the
  program it came from. On the covariate specification of the Wiltshire panel
  that is 62 of 76 members of a cohort, with a KKT residual of 7e-3 where the
  design-form solver leaves 6e-10; nothing computed from the Gram reveals it.
  Those members now fall back and the reported effects are unchanged to 1e-9.

- `solve_simplex_loo_exact` and `solve_simplex_shared_design` take a `fallback`
  solver, since which one-at-a-time solve a batch stands in for is part of the
  contract. STACKEDSC calls the primal active set directly; VanillaSC's engine
  calls it through a wrapper that escalates to CVXPY when the active set reports
  failure on itself, and on a design pathological enough to trip that hatch the
  two disagree. Each call site now names its own.

- `mlsynth.utils.bilevel.minnorm.simplex_optimum_is_unique` settles, after
  solving, whether a simplex least-squares minimiser is the only one -- the
  question that decides whether the batched and one-at-a-time solvers can stand
  in for each other. `gram_reduction_is_safe` answers it from the design's shape
  and is sound but far from tight: rank deficiency is only a precondition for a
  face, since the objective is flat along a direction only where that direction
  is also feasible at the solution, which needs a support large relative to the
  design's rank. Synthetic-control solutions are sparse, so the ordinary
  geometry -- more donors than pre-treatment periods -- usually has a unique
  minimiser after all. On the Proposition 99 placebo family all 38 solves do, at
  37 donors against 19 pre-periods, and the shape test admits none of them; on
  STACKEDSC's Walmart data 85.5 percent of 2264 real solves do, against the
  blanket "not available" an earlier synthetic probe suggested. The predicate
  checks the design restricted to the weakly-active set, costs nothing
  measurable next to the solve, and is asserted against what the two solvers
  actually return in `tests/test_simplex_uniqueness.py`.

- VanillaSC's `mscmt` backend (the default when covariates are supplied) solves
  its inner donor-weight program exactly, and for a whole outer-search
  generation at once. Because the weights sum to one the design matrix drops out
  of the inner objective: `X1 - X0 w = R w` for `R = X1 1' - X0`, so the
  V-weighted predictor loss is the quadratic form `w' G(V) w` with
  `G(V) = sum_p v_p r_p r_p'`, and the donor weights are the minimum-norm point
  in the convex hull of the donors' predictor discrepancies (Wolfe 1976), which
  an active set over the donors solves exactly and finitely. `G` is linear in
  `V`, so the `P` rank-one pieces are formed once, a differential-evolution
  generation of Grams is one matrix product against them, and the active set
  certifies the generation in a handful of batched linear solves -- the data
  never enters the search loop. This replaces a per-candidate Lawson-Hanson NNLS
  whose sum-to-one constraint was a big-M penalty row, so the equality is now
  exact and the inner solution exactly scale-free in `V`, as the outer objective
  assumes. On the Abadie-Gardeazabal Basque specification the bilevel fit runs
  in 1.0s against 1.7s and the default call (in-space placebo, 17 refits) in
  22s against 26s, with the MSCMT reference weights unchanged
  (`benchmarks/cases/mscmt_basque.py`). The new solver is
  `mlsynth.utils.bilevel.minnorm` (`simplex_gram`, `solve_simplex_minnorm`,
  `solve_simplex_minnorm_batch`), covered by `tests/test_simplex_minnorm.py` and
  `tests/test_simplex_minnorm_perf.py`. `solve_mscmt` gains an `inner_max_iter`
  cap and reports `metadata["inner_unconverged"]`, warning once when an inner
  solve scored a candidate without certifying. MEDSC and `determine_v`, which
  share the `_inner_weights` primitive, inherit the exact solve; their pinned
  replications are unchanged.

  Each generation is solved cold. Seeding each candidate's active set from the
  previous generation's weights cuts the inner work by about a third, and it was
  measured and rejected: where the inner optimum is a face and not a point, the
  member returned would then depend on the search's history, and members of that
  face tie on predictor fit while differing on outcome fit, so the outer
  objective would stop being a function of `V`. On the Lamba et al. tiger
  reserves that showed as a seed spread of 5e-2 ha on a 2825 ha effect, against
  2e-6 ha cold (`tests/test_lamba_tigers.py`, which is the guard).

- The `mscmt` outer search stops on a tolerance calibrated to the estimate, and
  that tolerance is reachable: `VanillaSCConfig` gains `mscmt_tol`, and its
  default (and `solve_mscmt`'s) moves from `1e-10` to `1e-6`. scipy ends
  differential evolution when the population's spread in pre-fit MSPE falls
  below `atol + tol * |mean|`, and with `atol = 0` that is purely relative. At
  `1e-10`, on the Abadie-Gardeazabal Basque specification whose mean energy is a
  pre-fit MSPE of 0.0043, the rule asked 195 candidate predictor weightings to
  agree to 4.3e-13 -- thirteen significant figures. Tracing the search shows the
  donor weights reach 1e-5 of their final position by generation 93 and move by
  1e-8 over the 120 generations after that; many panels never reach the
  threshold at all and simply exhaust `maxiter`. The new default stops around
  generation 100, leaving the weights and the ATT within 5e-6 of where the old
  one left them -- three orders finer than the four decimals the MSCMT
  replication compares to. On Basque the default call runs in 12.7s against
  22.5s (and 26.5s before both changes), the bilevel fit in 0.57s against 1.04s.
  Agreement with the captured MSCMT R run is unchanged, marginally closer on
  three of its four pinned quantities. MASC and MEDSC share `solve_mscmt` and
  inherit the default; their replications are unchanged. Pinned by
  `tests/test_mscmt_search_budget.py`.

## [1.0.0] - 2026-06-20

First stable release, published to PyPI (``pip install mlsynth``).

### Packaging
- Distribution publishes to PyPI via OIDC Trusted Publishing
  (`.github/workflows/release.yml`) on each GitHub Release -- no stored API
  token. `python -m build` + `twine check` gate the artifacts first.
- License metadata modernised to the SPDX form (`license = "MIT"` +
  `license-files = ["LICENSE.md"]`), dropping the deprecated
  `License :: OSI Approved :: MIT License` classifier; build backend bumped to
  `setuptools>=77`.
- The supported Python range (3.10-3.13) is now exercised in CI: the full suite
  runs on 3.10, 3.12 and 3.13 (`pyversions` matrix) plus 3.11 (`build`), so the
  `requires-python` floor and the Python classifiers are test-backed, not
  asserted. Development status promoted to Production/Stable.
- MSCMT no longer depends on scipy's `nnls` being a working release: the inner
  non-negative least squares selects scipy's compiled solver where it is the
  fixed, fast version (>= 1.15) and an in-house pure-NumPy Lawson-Hanson solver
  otherwise (e.g. the regressed `nnls` in scipy 1.13). Same optimum either way.

### Added
- **PDA gains the original HCW best-subset method (`method="hcw"`).**
  Hsiao-Ching-Wan (2012): the treated unit's counterfactual is unrestricted OLS
  on the AICc/AIC/BIC best subset of controls. The combinatorial search is exact
  and fast -- a Furnival-Wilson sweep-operator branch-and-bound, a
  Bertsimas-King-Mazumder discrete first-order warm start, and a node budget that
  returns the incumbent with a certified optimality gap instead of refusing large
  pools -- with an optional SCIP mixed-integer backend (`hcw_backend="scip"`,
  behind the new `scip` extra) for exact certification past the branch-and-bound's
  reach. Jiang et al. (2025) prediction intervals carry over. 100% covered;
  reproduces HCW Table XVI value-for-value, cross-validated against the `pampe`
  R package.
- **MAREX geographic design restrictions.** MAREX gains the SYNDES/GEOLIFT
  restriction vocabulary, on top of what it already had natively (region
  clustering, `m_min`/`m_max` stratum quotas, cost/budget, same-region donors):
  `to_be_treated` / `not_to_be_treated`, `adjacency` + `spillover_threshold`
  (no two treated markets border each other), `size_col` + `min/max_size`, and
  `exclude_bordering_donors` (drop a treated market's neighbours from its
  within-cluster control pool). Enforced as constraints on the MIP's `z`/`v`,
  reusing the shared estimator-agnostic `DesignRestrictions` / `build_restrictions`
  (new `marex_helpers/restrictions.apply_restrictions_marex` for the applier).
  MIQP-only (rejected with `relaxed=True`); infeasible combinations raise a
  translated `MlsynthEstimationError`. Docs gallery on real DMA geography.

### Changed
- **MAREX routes unit/time identity through `IndexSet` + `geoex_dataprep`.**
  `prepare_marex_panel` now ingests via the canonical `geoex_dataprep` (which
  enforces a strongly balanced panel) and carries `unit_index` / `time_index`
  IndexSets as the single source of truth, threaded through the optimizer and
  orchestrator instead of being re-derived from the frame. Unit order is
  preserved, so numerics are unchanged; the only behavioural change is that an
  unbalanced panel now raises a translated `MlsynthDataError`.

### Fixed
- **SYNDES no longer leaks an `IndexError` when restrictions make the candidate
  pool empty.** Over-constrained `top_K > 1` designs (in-sample, holdout, or ic
  selection) whose every MIP solve is infeasible now raise a translated
  `MlsynthEstimationError` naming the restrictions, instead of a bare "list
  index out of range". Surfaced while building the docs gallery.

### Added
- **GEOLIFT docs gallery** consolidating every geographic design constraint
  (cardinality, force in/out, spillover non-interference via `cluster_col` /
  `adjacency` with the matching donor spillover exclusion, coverage
  `min`/`max_per_stratum`, size bands, budget planning, and the full shortlist)
  into one unified showcase on the bundled real US DMA contiguity map + Census
  divisions, with a grouped linear factor sales model -- mirroring the SYNDES
  gallery so the two design estimators document the same surface in parallel.
- **SYNDES docs gallery** showcasing every design-customisation knob
  (cardinality, force in/out, no-two-treated conflict, stratum quotas, size
  bands, region-matched and non-bordering donor pools, per-unit multi-region
  designs, and the restriction-aware `top_K` menu) as runnable MWEs on the
  bundled real US DMA geography + Census regions, with a region-grouped linear
  factor sales model.
- **SYNDES donor-side restrictions (region-matched / non-bordering donors).**
  Beyond constraining *who is treated*, SYNDES can now constrain *who may serve
  as a treated unit's donor*. The primitive is a donor-exclusion relation
  `B[i,j]` ("if `i` is treated, `j` may not be its donor"), enforced by coupling
  the assignment `D` to the mode's control weights, so it works in every mode
  (one-way global `c[j] ≤ 1−D[i]`, two-way global `w[j]−q[j] ≤ 1−D[i]`, per-unit
  `w[i,j] = 0`). Filled by `donor_region_col` (a donor must share the treated
  unit's region), `exclude_bordering_donors` (drop a treated unit's spillover
  neighbours from its donor pool — the Vives-i-Bastida exclusion restriction,
  reusing the conflict graph), or an explicit `donor_exclusion` matrix (escape
  hatch), combined by union. In the global modes a region rule forces the treated
  set into one region; `per_unit` supports a multi-region design (each treated
  unit draws its own same-region donors). Validated on the bundled DMA borders +
  CDC Census regions. Helpers `build_restrictions` / `donor_constraints` in
  `utils/syndes_helpers/restrictions.py`.
- **SYNDES design restrictions (geography / clustering / size / forcing).**
  SYNDES now accepts the same restriction vocabulary as GEOLIFT and LEXSCM,
  enforced exactly as linear constraints on the MIP assignment vector `D`:
  `to_be_treated` (`D_i = 1`) / `not_to_be_treated` (`D_i = 0`, stays a donor);
  `cluster_col` and/or `adjacency` + `spillover_threshold` → no two interfering
  units both treated (`D_i + D_j ≤ 1`, via the shared conflict-graph helper
  LEXSCM uses); `stratum_col` + `min_per_stratum` / `max_per_stratum` → coverage
  quotas; `size_col` + `min_size` / `max_size` → a treated-unit size band.
  Restrictions compose with `costs`/`budget` and flow through every selection
  rule (in-sample, holdout, ic). Not supported with the annealed mode or an
  `arm` column. Over-constrained designs return translated errors, never a
  leaked solver status: config-detectable cases (unknown/overlapping forced
  units, forcing more than `K`, too few treatable units) raise
  `MlsynthConfigError`, and a solve-time infeasibility (e.g. asking for more
  mutually non-adjacent treated markets than the conflict graph allows) raises
  `MlsynthEstimationError` with a message naming the restrictions as the cause.
  Validated against the bundled real DMA contiguity matrix
  (`basedata/markets/`), restricting to Florida + Georgia. New helper module
  `utils/syndes_helpers/restrictions.py` (`build_restrictions`,
  `apply_restrictions`, `DesignRestrictions`).
- **SYNDES information-criterion (IC) design selection.** A new `selection`
  config field unifies the design-selection rule into `{"in_sample", "holdout",
  "ic"}` (default `None` infers `"holdout"` when `holdout_frac` is set, else
  `"in_sample"`, so existing configs are unchanged). `selection="ic"` ranks the
  `top_K` pool (solved on the whole pre-period — no data split) by an
  information criterion `IC = SSR_pre + 2·sigma^2·df`, with `df = active control
  donors − 1` (Pouliot-Xie-Liu's `df = |A| − 1` for the unpenalised SCM) and a
  Mallows-Cp noise estimate, penalising designs that buy fit by activating more
  donors. Preferable to holdout when the pre-period is short. Each `results.pool`
  entry gains `ic` and `df`; requires `top_K >= 2` and a MIP mode. New helper
  module `utils/syndes_helpers/infocriterion.py` (`design_df`, `select_by_ic`).
  In `compare_methods`, pass `syndes_options={"selection": "ic"}` to use it
  (overrides the default holdout).
- **SYNDES holdout (train/validate) design selection.** A new optional
  `holdout_frac` config field switches SYNDES from in-sample MIP selection to
  out-of-sample selection: the `top_K` candidate pool is learned on the leading
  `1 - holdout_frac` of the pre-period and the winning design is the one whose
  *held-out* contrast error on the trailing `holdout_frac` is smallest (e.g.
  `0.3` for a 70/30 split) — a guard against overfitting transient pre-period
  co-movement. The returned `results.pool` is ranked by OOS error and each entry
  carries an `oos_rmse`. Requires `top_K >= 2` and a MIP mode; power and
  inference are unchanged. `holdout_frac=None` (default) preserves the
  Doudchenko et al. (2021) in-sample behaviour exactly. `compare_methods` now
  defaults to holdout selection for SYNDES (`syndes_holdout_frac=0.3`), exposes
  an `oos_rmse` column, and ranks the SYNDES rows by it; pass
  `syndes_holdout_frac=None` to revert. New helper module
  `utils/syndes_helpers/holdout.py` (`split_pre`, `oos_contrast_rmse`,
  `select_by_holdout`).

### Changed
- **SpSyDiD migrated onto the two-family result contract** (final estimator of
  the 9-estimator migration). `SpSyDiD.fit()` now returns `SpSyDiDResults` as a
  frozen pydantic `EffectResult`. SpSyDiD is a **spillover decomposition**, so
  the standardized surface describes the **direct** effect: `att` (= the WLS
  `tau`), `counterfactual`, `gap`, `pre_rmse` resolve via the inherited
  accessors against the directly-treated group's observed mean vs the
  pure-control SDID synthetic (the same reconstruction the plotter draws). The
  **indirect** (`aite`) and **total** (`ate`) effects — which have no single
  counterfactual path — are kept as typed fields and mirrored into
  `effects.additional_effects`. The pure-control SDID unit weights live in the
  standardized `weights` slot (time weights in `summary_stats`); `inference` is
  `None`. **Breaking surface change:** the flat `att` field is now an inherited
  accessor (the `tau` / `tau_s` aliases still resolve), and the standalone
  `weights` field is replaced by the standardized slot. `inputs` / `aite` /
  `ate` / `unit_weights` / `time_weights` / `zeta` / `metadata` remain typed
  fields. Plotting routes through `result.plot()`. Conformance is pinned in
  `test_spsydid.py::test_two_family_result_contract` (SpSyDiD needs a spatial
  matrix, so it can't join the single-df loop in `test_result_contract.py`).
  `docs/spsydid.rst` notation rewritten to the `agents_docs.md` canon
  (calligraphic sets, bold spatial matrix `\mathbf{W}`, hatted estimates,
  `\coloneqq`, the `T_0` time split).
- **TASC migrated onto the two-family result contract.** `TASC.fit()` now
  returns `TASCResults` as a frozen pydantic `EffectResult` with the
  standardized sub-models built from the observed target vs the smoother-based
  counterfactual; `att` / `counterfactual` / `gap` / `pre_rmse` resolve via the
  inherited accessors. TASC is a state-space / EM estimator with **no donor
  weights**, so the `weights` slot records the method, not per-donor
  weights. **Breaking surface change:** the raw inference object (counterfactual
  + per-period posterior bands: `.counterfactual` / `.ci_lower` / `.ci_upper` /
  `.posterior_variance` / `.alpha`) moved from `res.inference` to
  `res.inference_detail`; the `inference` slot now holds the standardized
  `InferenceResults` (with the raw object in `.details`). The flat `att` /
  `pre_rmse` fields are now inherited accessors; `design` / `inference_detail`
  remain typed fields. Mutating the frozen result raises pydantic
  `ValidationError`. TASC plots via `result.plot()` and is pinned in
  `tests/test_result_contract.py`.
- **SparseSC migrated onto the two-family result contract.** `SparseSC.fit()`
  now returns `SparseSCResults` as a frozen pydantic `EffectResult` with the
  standardized sub-models built from the treated series via
  `build_effect_submodels`; `att` / `counterfactual` / `gap` / `att_ci` /
  `pre_rmse` / `donor_weights` resolve via the inherited accessors, and the
  donor weights live in the `weights` slot (predictor weights in
  `summary_stats`). **Breaking surface change:** the raw placebo/conformal
  inference object moved from `res.inference` to `res.inference_detail` (still
  `.method` / `.p_value` / `.placebo_atts` / `.pointwise_*` / ...); the
  `inference` slot now holds the standardized `InferenceResults` built from it
  (so `res.att_ci` resolves), and is `None` when `method="none"`. The flat
  `att` / `pre_rmse` / `donor_weights` fields are now inherited accessors;
  `design` / `predictor_weights` / `inference_detail` remain typed fields.
  Mutating the frozen result raises pydantic `ValidationError`. SparseSC plots
  via `result.plot()` and is pinned in `tests/test_result_contract.py`.
- **MLSC migrated onto the two-family result contract.** `MLSC.fit()` now
  returns `MLSCResults` as a frozen pydantic `EffectResult` with the
  standardized sub-models built from the aggregate treated series
  (`observed = counterfactual + gap`, `T0` the adoption reference); `att` /
  `counterfactual` / `gap` / `pre_rmse` / `donor_weights` resolve via the
  inherited accessors, and the disaggregate donor weights live in the `weights`
  slot (`aggregate_donor_weights` in `summary_stats`). mlSC has no statistical
  inference, so the `inference` slot is `None`. **Breaking surface change:** the
  old `res.inference` field (which carried the fitted *paths*, not statistical
  inference — it clashed with the contract's `inference` slot) is renamed to
  `res.paths` (still `.counterfactual` / `.gap`; the same series are exposed
  flat as `res.counterfactual` / `res.gap`). The flat `att` / `pre_rmse` /
  `donor_weights` fields are now inherited accessors. `design` and
  `aggregate_donor_weights` remain typed fields. Plotting routes through
  `result.plot()` (the `PlotConfig` is built from MLSCConfig's legacy color
  fields, since `MLSCConfig` is a plain `BaseModel`). Conformance is pinned in
  `test_mlsc.py::test_two_family_result_contract` (MLSC's two-level panel can't
  join the single-df loop in `test_result_contract.py`).
- **MCNNM migrated onto the two-family result contract.** `MCNNM.fit()` now
  returns `MCNNMResults` as a frozen pydantic `EffectResult` with the
  standardized sub-models built from the cross-treated-unit observed / imputed
  paths (T0 the common adoption reference); `att` / `counterfactual` / `gap` /
  `att_ci` / `pre_rmse` resolve via the inherited accessors, and the *implied*
  (non-unique) donor weights stay in the `weights` slot. **Breaking surface
  change (matrix-completion convention):** `res.counterfactual` is now the
  **1-D treated counterfactual path** (was the full `(N, T)` fitted matrix);
  the matrix moved to `res.counterfactual_matrix`, and the per-cell `effects`
  matrix to `res.effects_matrix` (the `effects` slot now holds
  `EffectsResults`). The raw jackknife object moved from `res.inference` to
  `res.inference_jackknife`; the `inference` slot now holds the standardized
  `InferenceResults` (so `res.att_ci` resolves). The staggered-adoption extras
  (`cohort_att`, `event_study`) and the factor diagnostics (`L`, `gamma`,
  `delta`, `unit_factors`, `time_factors`, `singular_values`, `rank`) remain
  typed fields. Mutating the frozen result raises pydantic `ValidationError`.
  MCNNM plots via `result.plot()` and is pinned in
  `tests/test_result_contract.py`.
- **MSQRT migrated onto the two-family result contract.** `MSQRT.fit()` now
  returns `MSQRTResults` as a frozen pydantic `EffectResult` with the
  standardized sub-models built from the cross-treated-unit observed / synthetic
  paths; `att` / `counterfactual` / `gap` / `att_ci` / `pre_rmse` resolve via
  the inherited accessors, and the per-treated-unit PCR donor weights stay in
  the `weights` slot. **Breaking surface changes:** `res.counterfactual` /
  `res.gap` are now the **1-D treated paths**; the full `(T, m)` synthetic / gap
  matrices moved to `res.counterfactual_matrix` / `res.gap_matrix`. The raw
  SCPI prediction-interval object moved from `res.inference` to
  `res.inference_intervals`; the `inference` slot now holds the standardized
  `InferenceResults` (so `res.att_ci` resolves). Mutating the frozen result
  raises pydantic `ValidationError`. MSQRT plots via `result.plot()` and is
  pinned in `tests/test_result_contract.py`.
- **SNN migrated onto the two-family result contract.** `SNN.fit()` now
  returns `SNNResults` as a frozen pydantic `EffectResult` with the
  standardized sub-models built from the cross-treated-unit observed / imputed
  paths; `att` / `counterfactual` / `gap` / `att_ci` / `pre_rmse` resolve via
  the inherited accessors, and the PCR donor weights stay in the `weights`
  slot. **Breaking surface change (matrix-completion convention):**
  `res.counterfactual` is now the **1-D treated counterfactual path** (was the
  full `(N, T)` imputed matrix); the matrix moved to
  `res.counterfactual_matrix`, and the per-cell `effects` matrix to
  `res.effects_matrix` (the `effects` slot now holds `EffectsResults`). The raw
  jackknife object moved from `res.inference` to `res.inference_jackknife`; the
  `inference` slot now holds the standardized `InferenceResults` (so
  `res.att_ci` resolves). Mutating the frozen result raises pydantic
  `ValidationError`. SNN plots via `result.plot()` and is pinned in
  `tests/test_result_contract.py`.
- **RMSI migrated onto the two-family result contract.** `RMSI.fit()` now
  returns `RMSIResults` as a frozen pydantic `EffectResult` with the
  standardized sub-models populated from the treated aggregate paths
  (`treated_mean` / `synthetic_mean`); `att` / `counterfactual` / `gap` /
  `pre_rmse` resolve via the inherited accessors. **Breaking surface change
  (matrix-completion convention):** `res.counterfactual` is now the **1-D
  treated counterfactual path** (was the full `(N, T)` imputed matrix); the
  matrix moved to `res.counterfactual_matrix`, and the per-cell `effects`
  matrix moved to `res.effects_matrix` (the `effects` slot now holds the
  standardized `EffectsResults`). RMSI is a matrix-completion method with no
  donor weights, so `weights` records the method/rank. Mutating the frozen
  result raises pydantic `ValidationError`. RMSI plots via `result.plot()` and
  is pinned in `tests/test_result_contract.py`.
- **SPOTSYNTH migrated onto the two-family result contract.** `SPOTSYNTH.fit()`
  now returns `SpotSynthResults` as a frozen pydantic `EffectResult`: it
  populates the standardized sub-models (`effects`, `time_series`, `weights`,
  `inference`, `fit_diagnostics`, `method_details`) and exposes the flat
  accessors (`att`, `att_ci`, `counterfactual`, `gap`, `donor_weights`,
  `pre_rmse`). All previously public attributes still resolve, and `att_ci` now
  reads from `inference`. **One rename:** the result's former `inference` field
  (the `"bayes"`/`"frequentist"` label) is now `inference_method`, because
  `inference` is the standardized `InferenceResults` slot; the config field
  `SPOTSYNTHConfig.inference` is unchanged. Mutating the frozen result now raises
  pydantic `ValidationError` (not `dataclasses.FrozenInstanceError`). SPOTSYNTH
  plots via the standardized `result.plot()` and is pinned in
  `tests/test_result_contract.py`.

### Added
- **Standardized plotting foundation.** A nested `PlotConfig` on
  `BaseEstimatorConfig` (`plot=...`) centralizes plot cosmetics — observed/
  counterfactual color, linewidth, linestyle; intervention reference line;
  axis-label and title overrides; a user-suppliable `theme` — with sensible
  defaults and full back-compat (legacy `treated_color`/`counterfactual_color`/
  `display_graphs`/`save` fold in via `config.resolved_plot()`). The shared
  `utils.plotting.Plotter` gains `gap` and `event_study` archetypes alongside
  `observed_vs_counterfactual`, all config-driven and rendered in the house
  style. `EffectResult.plot(kind=...)` is the single entry point, driven by the
  standardized `time_series` sub-model (+ `intervention_time`) and the
  `PlotConfig` captured at fit time. FDID is migrated as the reference;
  the event-study archetype is validated on SDID output.
- **FDID validation (Path A + B), officially complete.** New
  `benchmarks/cases/fdid_hongkong.py` reproduces Li (2024)'s public Hong Kong
  GDP companion replication cell by cell (FDID ATT 0.0254 / 53.84% / pre-R² 0.843
  / 9 of 24 controls; DID 0.0317 / 77.62% / 0.505), guarded in CI by
  `tests/test_fdid_replication.py`; the Table 5 simulation (`fdid_table5.py`)
  remains the Path B check. Replication page updated to document both.
- **Vectorized metric primitives.** `utils/effectutils.py` (treatment effects)
  and `utils/fitutils.py` (goodness-of-fit / loss) split the former
  `effects.calculate` blob into bite-sized pure functions; `effects.calculate`
  and the new `results_helpers.build_effect_submodels` compose them so every
  estimator computes ATT/%ATT/gap/RMSE/R² from one consistent source.
- **Two-family result contract.** A common `MlsynthResult` base with two faces:
  `EffectResult` (alias of `BaseEstimatorResults`, the observational report)
  and `DesignResult` (the research design, whose `report` is an
  `EffectResult`). Exposed via the new `mlsynth/results.py`. Flat convenience
  accessors (`att`, `att_ci`, `counterfactual`, `gap`, `donor_weights`,
  `pre_rmse`) on `BaseEstimatorResults`.
- `mlsynth/tests/test_result_contract.py` pinning the contract on the
  reference estimators.
- `agents/agents_results.md`: the result-object contract and per-estimator
  migration Definition of Done.

### Changed
- `WeightsResults` is now the single weights container library-wide, exposing
  `donor_weights` / `time_weights` / `unit_weights` (was `donor_weights`
  only). Purely additive.
- **VanillaSC, FDID, TSSC** migrated onto the contract:
  - `FDID.fit()` and `TSSC.fit()` now return frozen Pydantic `EffectResult`
    subclasses (were frozen dataclasses). All previously public attributes and
    methods are preserved; the standardized sub-models (`effects`,
    `time_series`, `weights`, `inference`, `fit_diagnostics`,
    `method_details`) are now populated, so `res.effects.att`,
    `res.weights.donor_weights`, etc. read uniformly across the three.
  - `VanillaSC.fit()` is unchanged in shape (already returned
    `BaseEstimatorResults`); it gains the flat accessors via the base.
- Per-estimator configs relocated next to their helpers:
  `VanillaSCConfig`, `FDIDConfig`, `TSSCConfig` now live in
  `mlsynth/utils/<name>_helpers/config.py`. Re-exported from
  `mlsynth.config_models` via a lazy `__getattr__`, so existing imports
  (`from mlsynth.config_models import FDIDConfig`) keep working unchanged.

### Backward compatibility
- No public estimator API removed. Config imports from
  `mlsynth.config_models` still resolve to the same classes. The only
  intentional surface change: assigning to a frozen FDID/TSSC result now
  raises pydantic's `ValidationError` instead of the dataclass
  `FrozenInstanceError`.
