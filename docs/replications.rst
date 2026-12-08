.. _replications:

Replications
============

Every estimator in mlsynth is implemented from a specific published
source paper, and most of them carry an explicit replication section
in their documentation -- either reproducing an empirical result on
the original authors' dataset ("Path A"), reproducing a Monte Carlo
from the paper's simulation section ("Path B"), or matching the
output of an authoritative reference implementation
("cross-validation").

This page catalogues those replications. Every estimator is verified
along one of these paths except ISCM, which carries a one-draw
illustration only (its paper relies on a non-public panel and provides
no Monte Carlo to reproduce).

The runnable cases that pin these numbers -- and guard against
regressions -- live in the durable benchmark suite; see
:doc:`benchmarks` for the catalogue and how to run them.

* The :ref:`replications-canonical` section covers the workhorse
  SC variants you would reach for first.
* The :ref:`replications-decomp` section covers
  decomposition-first methods that match on a cycle or spectral
  component, not raw outcomes.
* The :ref:`replications-generalised` section covers estimators
  that generalise the classical setup along one axis -- a different
  estimand, treatment type, or unit scale.
* The :ref:`replications-hull` section covers estimators that
  relax the convex-hull assumption.
* The :ref:`replications-highdim` section covers high-dimensional
  donor pools.
* The :ref:`replications-time` section covers state-space and
  factor-model methods.
* The :ref:`replications-staggered`, :ref:`replications-missing`,
  and :ref:`replications-endogeneity` sections cover the
  remaining observational families.
* The :ref:`replications-design` section covers experimental
  design.

Each entry below links to the full replication code in the source
documentation page and calls out the headline number that
demonstrates the match. Replications are progressively being broken out
into dedicated pages (one per source paper) collected in the toctree
below; the catalogue entries link to a dedicated page where one exists.

.. toctree::
   :hidden:
   :caption: Dedicated replication pages

   replications/cpda
   replications/sl


   replications/geox
   replications/gpits
   replications/geox_sdid_equivalence
   replications/geox_augsynth_recast
   replications/drsc
   replications/fsc
   replications/atel
   replications/fdid
   replications/twsf
   replications/wine_tennessee
   replications/cast
   replications/rrsc
   replications/src
   replications/bscm
   replications/bfsc
   replications/dmlfm
   replications/mvbbsc
   replications/mtgp
   replications/bpscs
   replications/tssc
   replications/cwz_conformal
   replications/cwz_ttest
   replications/vanillasc
   replications/vanillasc_olympics
   replications/vanillasc_exact
   replications/lamba_tigers
   replications/vanillasc_staggered
   replications/synth_jhai_prop99
   replications/ferman_manyperiods
   replications/ibex
   replications/secession
   replications/ferman
   replications/ferman_pinto_mc
   replications/ascm_kansas
   replications/ascm_jackknife_plus
   replications/ascm_ridge_cv
   replications/ascm_mixtape
   replications/song_ml_ascm
   replications/bilgel_turkey_lockdown
   replications/pensynth
   replications/sparse_sc
   replications/nsc
   replications/sdid
   replications/sdid_euets
   replications/brabander_brexit
   replications/mcnnm
   replications/lpca
   replications/spsydid
   replications/seq_sdid
   replications/clustersc
   replications/lexscm
   replications/scmo
   replications/propsc
   replications/compsc
   replications/scta
   replications/sbc
   replications/rescm
   replications/linf
   replications/orthsc
   replications/beast
   replications/dpsc
   replications/scd
   replications/drosc
   replications/rolldid
   replications/ppscm
   replications/pangeo_trimmed_match
   replications/pangeo_trimmed_match_estimator
   replications/pangeo_power
   replications/pangeo_certificate
   replications/pangeo_vs_tmd
   replications/stackedsc
   replications/cscm
   replications/snn
   replications/syndes
   replications/spcd
   replications/spotsynth
   replications/spsc
   replications/scul
   replications/esc
   replications/cmbsts
   replications/marex
   replications/bnb_work
   replications/dsc
   replications/dsc_mc
   replications/dsc_disco_xval
   replications/disco_tenure
   replications/dtwsc
   replications/microsynth
   replications/microsynth_baltimore
   replications/cfm
   replications/gsynth
   replications/gsynth_av_laws
   replications/cscipca
   replications/medsc
   replications/fspda_table1
   replications/rfpda_watches
   replications/kp_scm_forecast

.. _replications-canonical:

Canonical workhorses
--------------------

* :doc:`tssc` -- Li & Shankar (2024) Two-Step Synthetic Control.
  Path A: ATT (+1131.97) and pre-RMSE (434.43) on the
  Brooklyn-showroom panel reproduced to three decimals; Step 1's
  recommendation matches the paper's MSC(b). Path B: Figure 2
  MSE-ratio grid -- all 16 cells of the
  :math:`(T_1, T_2)` sweep fall below :math:`1.0`, range
  :math:`[0.039, 0.889]`, matching the paper's geometry.
  → dedicated page: :doc:`replications/tssc`; durable cases
  ``tssc_brooklyn`` (Path A) and ``tssc_figure2`` (Path B).
* :doc:`vanillasc` -- Standard SC (ADH 2010/2015; Abadie-Gardeazabal 2003).
  Path A: the three canonical studies on their original datasets --
  Prop 99 (Utah/Nevada/Montana/Colorado/Connecticut, ATT :math:`\approx -19`
  packs), German reunification (Austria-dominant donor pool), Basque
  (Cataluna :math:`\approx 0.8` + Madrid :math:`\approx 0.2`, ATT
  :math:`\approx -0.68`); plus the Lei-Sudijono (2025) leave-two-out Table-1
  p-value relations. The Prop 99 fit reproduces ADH 2010 Table 2 with the full
  predictor spec (Utah 0.335, Nevada 0.236, Montana 0.202, Colorado 0.160,
  Connecticut 0.068, each within 0.005 of the paper; durable:
  ``vanillasc_prop99``).
  → dedicated page: :doc:`replications/vanillasc`.
* :doc:`vanillasc` (debiased t-test) -- Chernozhukov, Wuthrich & Zhu.
  Path A on the authors' carbon tax panel (ATT -0.273903, 90% CI
  [-0.406425, -0.141380], cross-validated against their scinference), Path B
  on their Table 3 simulation design run live from the JPE replication
  package, and Table 1's efficiency formula -- the rule behind
  ``ttest_K="auto"`` -- matched to 1e-9.
  -> dedicated page: :doc:`replications/cwz_ttest`; durable cases
  ``cwz_ttest``, ``cwz_ttest_mc``, ``cwz_rae``, ``cwz_mc``.
* :doc:`vanillasc` (conformal inference) -- Chernozhukov, Wuthrich &
  Zhu (2021, JASA). Cross-validation against the authors' own R
  (``scinference`` v1.0.0, cross-checked against the JASA supplement's
  functions) on the panel their Section 5 uses: Rhode Island's 2003
  decriminalization of indoor prostitution. The moving-block p-value
  (0.040000), all six pointwise 90% intervals on the paper's own grid, and
  the three placebo specification tests reproduce exactly.
  -> dedicated page: :doc:`replications/cwz_conformal`; durable case
  ``cwz_conformal``.
* :doc:`vanillasc` (staggered adoption) -- Cattaneo, Feng, Palomba &
  Titiunik (2025) multiple-treated-unit prediction intervals. Cross-validation
  vs the ``scpi`` package on the Germany reunification panel: the event-time
  (TSUA) bands reproduce ``scpi``'s ``CI_all_gaussian`` to solver tolerance
  (~0.05 percent), and the page records a :math:`1/\iota^{2}` scaling in
  ``scpi``'s published in-sample band (durable: ``scpi_staggered``,
  ``scpi_staggered_pi``).
  → dedicated page: :doc:`replications/vanillasc_staggered`.
* :doc:`vanillasc` (exact backend) -- Abadie & Shang (2026), "Synthetic
  Control: An Exact Geometric Formulation." Path A, checked against the
  authors' own ``run_all.py`` at commit 791a3865: on Proposition 99 and West
  Germany, in the diagonal and positive definite classes and the leakage-free
  sample, the donor weights agree to :math:`10^{-9}` or better, the losses to
  :math:`10^{-12}`, the mean gaps (-19.0 and -19.8 packs, -1391 and -1582
  USD), Table 3's face counts exactly, and the predictor weights of Tables 2,
  4 and 6 to the authors' solver tolerance (durable: ``vanillasc_exact``).
  → dedicated page: :doc:`replications/vanillasc_exact`.
* :doc:`vanillasc` (as a forecasting method) -- Klößner & Pfeifer (2018).
  Path A: the donor pool is built from the series' own lags and there is no
  treatment, so the outcome-only fit becomes an AR whose coefficients are
  confined to the simplex. Table 2's ``All`` rows on FRED ``GDPC1`` reproduce to
  0.02--0.07 (:math:`\mathrm{SCM}^{1}_{\mathrm{All}}(36)`: RMSPE
  :math:`3.612` against the paper's :math:`3.646`), the residual being a FRED
  vintage difference, and the public estimator matches the engine path to
  :math:`5\times 10^{-12}` (durable: ``kp_scm_forecast``).
  → dedicated page: :doc:`replications/kp_scm_forecast`.
* :doc:`replications/ascm_kansas` -- Ben-Michael, Feller & Rothstein (2021) Augmented SCM
  (the ridge-augmentation layer on VanillaSC). Cross-validation vs
  ``augsynth``\ : the canonical Kansas tax-cut ladder reproduced
  value-for-value -- classic SCM (ATT :math:`-0.029`), ridge ASCM
  (:math:`-0.040`), covariate ASCM (:math:`-0.061`) and residualized
  (:math:`-0.055`), pre-fit :math:`L_2` falling :math:`0.083 \to 0.054`; the
  ridge conformal :math:`p`-value (:math:`0.071`) also matches. Path B: the
  Section-7 thesis -- near-nominal coverage (:math:`\approx 0.90`–:math:`0.96`)
  and bias reduction across four Kansas-calibrated DGPs. Status: done.
  → dedicated page: :doc:`replications/ascm_kansas`; durable cases
  ``ascm_kansas`` and ``augsynth_calibrated``.
* :doc:`replications/ascm_mixtape` -- ridge ASCM on the two Mixtape applications
  (Cunningham): Proposition 99 and Texas prisons. Cross-validation vs a live
  ``augsynth`` run through the public estimator -- ATT, pre-fit :math:`L_2` and
  scaled imbalance, the jackknife+ interval and all 88 donor weights, worst
  relative gap :math:`6.3\times 10^{-7}` on the ATT. The pair is chosen for
  contrast: the augmentation halves the pre-fit error on Proposition 99
  (:math:`\lambda = 430`) and switches itself off on Texas
  (:math:`\lambda = 1.7\times 10^{10}`, pre-fit moved 0.2%), where only 8
  pre-periods leave the cross-validation unable to justify it. Status: done.
  → dedicated page: :doc:`replications/ascm_mixtape`; durable case
  ``ascm_mixtape``.
* :doc:`replications/ascm_jackknife_plus` -- augsynth's ``inf_type="jackknife+"`` for ridge
  ASCM, the leave-one-pre-period-out interval, cross-validated against a live
  augsynth run on the Kansas panel at the per-drop seam as well as end to end
  → dedicated page: :doc:`replications/ascm_jackknife_plus`; durable case
  ``ascm_jackknife_plus``.
* :doc:`replications/ascm_ridge_cv` -- the ridge penalty's leave-one-pre-period-out
  cross-validation and 1-SE rule, cross-validated against augsynth on two panels
  chosen so that one of them cannot detect the defects the other does
  → dedicated page: :doc:`replications/ascm_ridge_cv`.
* :doc:`replications/song_ml_ascm` -- Song et al. (2023) clean winter heating in China, the
  ridge-ASCM half of their two-stage ML-ASCM. Path A against the authors'
  published ``main_result.csv`` *and* cross-validation against a live augsynth
  0.2.0 run on the same cells, carried separately because they answer different
  questions. mlsynth matches the pinned package; the published artifact does
  not, on a tail present in every heating year and on all 128 cells of 2016.
  The pre-treatment imbalance agrees everywhere, which places the drift in the
  ridge penalty, not the fit. Status: done; the drift is quantified.
  → dedicated page: :doc:`replications/song_ml_ascm`; durable case
  ``song_ml_ascm``.
* :doc:`ppscm` -- Bilgel (2022, Econometrics Journal), Covid-19 lockdowns and
  social distancing in Turkey. Path A on the author's deposited replication
  package: all six mobility ATTs of Table 3, column 1, from ``multisynth`` at
  ``nu = 0.5``. PPSCM reproduces every one to within half the paper's last
  printed digit -- the largest distance is 0.0023, on estimates spanning -53.10
  to +12.02 -- with wild-bootstrap standard errors agreeing to 0.8-3.2 percent.
  Status: done.
  → dedicated page: :doc:`replications/bilgel_turkey_lockdown`; durable case
  ``bilgel_turkey_lockdown``.
* :doc:`masc` -- Kellogg, Mogstad, Pouliot & Torgovitsky (2020)
  matching + synthetic control. Path A: the KMPT Section-5
  Basque Country / ETA-terrorism study on ``basque_jasa.csv``,
  reproduced value for value when run as the authors did
  (MSCMT/``synth`` SC + covariate matching): the CV selects pure SC
  (:math:`\hat\varphi = 0`, as in KMPT), Cataluna + Madrid carry all
  the weight (1.00 vs 0.85 + 0.15), pre-RMSE :math:`\$89` vs
  :math:`\$94`, and ATT :math:`-\$585` vs the paper's
  :math:`-\$580`. The ``sc_backend`` and ``match_on`` toggles expose
  both optimiser/matching choices (durable: ``masc_basque``).
* :doc:`fdid` -- Li (2024) Forward Difference-in-Differences.
  Path A: the author's public Hong Kong GDP companion replication
  reproduced cell by cell (FDID ATT :math:`0.0254`, :math:`53.84\%`,
  pre-:math:`R^2 = 0.843`, 9 of 24 controls). Path B: Table 5 PMSE grid
  across DGP1-DGP4 at four :math:`(T_1, T_2)` configurations; cell
  :math:`(48, 24)` yields :math:`\mathrm{PMSE} = 0.084` against the paper's
  :math:`0.082`.
  → dedicated page: :doc:`replications/fdid`.

.. _replications-decomp:

Decomposition-first synthetic control
-------------------------------------

* :doc:`hsc` -- Harmonic Synthetic Control. Path A: the 1997
  Hong Kong handover -- 2003 effect :math:`-\$1{,}902` against
  the paper's :math:`-\$1{,}900`; Korea weight 0.18 and Germany
  weight 0.14 match the paper (with ``ridge="sdid"`` + a refined
  rho grid; durable: ``hsc_hongkong``). Path B: Liu-Xu regime-adaptation
  grid with ARIMA(1,1,0) trends -- HSC tracks the oracle-best fixed
  method in both regimes (rho adapts; durable: ``hsc_mc``).
* :doc:`sbc` -- Synthetic Business Cycle. Path A and cross-validation:
  the authors' own ``Germany.R`` is run live, step by step -- the
  Hamilton detrending and trend forecast match to :math:`10^{-8}`, and
  mlsynth attains the verified global optimum of the cycle-matching
  program (Greece weight 0.44, Netherlands 0.37,
  :math:`\widehat{\mathrm{ATT}} \approx -952`) where the reference's
  ``Synth`` ipop solver lands 2.6% short (durable: ``sbc_germany``;
  per-step golden tests: ``test_sbc_reference.py``). Path B: Shi-Xi-Xie
  Models 1-3 nonstationary DGP, post-MSE ratio < 1 in every model and
  highest (SC competitive) under cointegration (durable: ``sbc_mc``).
  → dedicated page: :doc:`replications/sbc`.

.. _replications-generalised:

Generalising the estimand, treatment, or unit
---------------------------------------------

* :doc:`scmo` -- multi-outcome SC, both variants.
  Path A: Tian-Lee-Panchenko (2026) German reunification (nine
  pre-1989 indicators) -- all 36 cells of their Table 2 balance, the two
  synthetic controls and the two data columns (synthetic 1989 GDP per
  capita :math:`19029.8`; CPI :math:`3.1`; trade :math:`59.1`; tax
  :math:`34.1`), pre-RMSE :math:`= 110` (durable: ``scmo_germany``).
  Path B (concatenated): TLP Table 1 == Sun et al. ``Simulation1.R``
  -- all 36 cells (fit, bias, SD for four estimators), bias falling and
  pre-fit rising with the outcome count :math:`K` across
  :math:`T_0 \in \{1, 5, 10\}`, and the ridge-augmented SC cutting the
  ten-outcome bias further (durable: ``scmo_concatenated_mc``).
  Path A (COVID): Tian-Lee-Panchenko Online Appendix B.3, Sweden's
  light-touch NPIs, cross-validated against a captured run of their own
  ``COVID_analysis.R`` -- all 76 cells of their Table B.3 donor weights, the
  446 per-period permutation p-values across twelve outcomes, the aggregate
  index and its p-values (Figures B.5 and B.7, which the paper prints only
  inside the plots), and four robustness variants, together with the effect
  magnitudes the text reports (COVID-19 cases :math:`-70\%`, deaths
  :math:`-68\%`, absence from work :math:`+76\%`, hours :math:`-12\%`,
  retail :math:`-5` to :math:`-13\%`) (durable: ``scmo_covid_sweden``).
  Path B (demeaned): TLP Online Appendix Table B.1 -- all 144 cells over
  :math:`d \in \{1, 0.5, 0\}` and :math:`T_0 \in \{5, 10, 20\}`, with
  demeaning improving the fit, the permutation test's size distorting as the
  treated unit moves inside the donors' hull, and demeaning and more
  outcomes pulling it back (durable: ``scmo_demeaned_mc``).
  Path B (averaged): Sun-Ben-Michael-Feller (2025) Appendix-D regime
  contrast -- averaging beats the separate SC under a common factor and
  hurts under purely idiosyncratic factors (durable: ``scmo_averaged_mc``).
  → dedicated page: :doc:`replications/scmo`.

* :doc:`compsc` -- compositional SC in the Aitchison geometry
  (Boussim 2026). Path A: Pennsylvania's Alternative Energy Portfolio
  Standard, reproduced from public EIA generation data -- all nine Table 1
  donor weights to three decimals (Illinois :math:`0.233`, Wyoming
  :math:`0.208`, Iowa :math:`0.168`), Aitchison pre-RMSPE :math:`0.187`,
  every cell of Table 2 across all eleven reported years, and the section 6.4
  placebo (ratio :math:`9.18`, 36 retained, :math:`p = 4/36 = 0.111`)
  (durable: ``compsc_pennsylvania``). The case also pins the geometry
  correction mlsynth ships as its default: the paper's additive log-ratio map
  is not the Aitchison isometry, and switching to the centered log-ratio moves
  the weights by :math:`0.85` in :math:`L_1` and the 2022 gas effect from
  :math:`+60.4` to :math:`+51.1` points.
  → dedicated page: :doc:`replications/compsc`.

* :doc:`scta` -- temporal aggregation for SC, cross-validated against
  ``augsynth`` on the Texas SB8 study (Sun-Ben-Michael-Feller 2024). The
  construction is exact (fed augsynth's weights, the combined :math:`\nu = 0.5`
  ATT reproduces to the digit, :math:`18917.86`); run end to end, mlsynth
  reaches the true optimum of the ill-conditioned simplex, so the estimates
  match augsynth to solver tolerance (plain :math:`\approx 19800` vs
  :math:`18918`; ridge :math:`\approx 12500` vs :math:`12982`, annualised).
  → dedicated page: :doc:`replications/scta`.
* :doc:`rescm` -- SCM-relaxation (Liao, Shi & Zheng 2026).
  Path A: Brexit / UK real GDP -- the L2 relaxation's cumulative
  GDP loss is :math:`\approx 4.0\%` (paper 3.85%, treatment 2016Q3),
  dense weights on the major EU economies that classic SC drops
  (durable: ``rescm_brexit``). Cross-validation: mlsynth's L2
  relaxation matches the authors' ``scmrelax`` package cell by cell at a
  matched :math:`\tau` (donor-weight :math:`L_1` distance
  :math:`\approx 0.0014`; durable: ``rescm_relax_ref``).
  Path B: the Section-5 latent-group Monte Carlo -- with
  :math:`J \gg T_0`, the L2 relaxation's out-of-sample error against the
  oracle counterfactual is :math:`\approx 0.43` of classic SC's (median;
  paper's Table 1 :math:`\approx 0.15`--:math:`0.53`), beating SC in
  :math:`\approx 73\%` of reps (durable: ``rescm_relax_mc``).
  → dedicated page: :doc:`replications/rescm`.
* :doc:`rescm` -- L-infinity-norm SC (Wang, Xing & Ye 2025;
  ``LINF`` / ``L1LINF``). Cross-validation: mlsynth's L-infinity
  engine matches the authors' ``LinfinitySC`` code cell by cell in the
  unique :math:`T_0>J` regime (donor-weight :math:`L_1` distance
  :math:`\approx 0.0019`; durable: ``linf_crossval_ref``). Path A:
  Proposition 99 -- dense weighting across all 38 donors vs classic SC's
  6 (durable: ``linf_prop99``). Path B: the Section 5 two-factor
  Monte Carlo -- L-infinity beats sparse SC in the dense DGPs, ``L1LINF``
  in the sparse one (durable: ``linf_sim``).
  → dedicated page: :doc:`replications/linf`.
* :doc:`ctsc` -- Continuous-Treatment SC. Path B: Section 5 /
  Table 1 Monte Carlo across Models 1-4 with factor structure and
  true average effect :math:`= 0`; CTSC bias :math:`\approx 0.00`
  against the paper's :math:`0.005`-:math:`0.011` range, vs.
  fixed-effects bias :math:`\approx 0.80` (durable: ``ctsc_powell_mc``).
* :doc:`shc` -- Chen, Yang & Yang (2024) Synthetic Historical
  Control. Path B: the Section-3.1 effect-free simulation --
  with :math:`\delta_t = 0`, SHC recovers the latent confounder
  :math:`\ell_t` to :math:`\approx 10^{-3}` matching error pre and
  post (``MSE_pre`` / ``MSE_post`` near zero, rising only mildly with
  the horizon, as the bias bound predicts; durable:
  ``shc_recovery_mc``).
* :doc:`gpits` -- Cho (2026) Gaussian-process interrupted time series.
  Path A: the *Heller* decision on D.C. handgun background checks --
  cumulative four-month effect 15.1323 per 100k with a 95 percent
  interval of [12.9687, 17.2960], against the paper's 15.1 [13.0, 17.3],
  exact at the reported precision. Cross-validated cell-for-cell against
  the author's R package ``gpss`` to :math:`\approx 10^{-11}` relative on
  every quantity (durable: ``gpits``).
* :doc:`dtwsc` -- Dynamic SC (speed warping). Cross-validation:
  Cao & Chadefaux's R package ``conflictlab/dsc`` on the Basque panel --
  pre-RMSE 0.0705 exact, ATT within 0.23 percent
  (:doc:`replications/dtwsc`).
* :doc:`dsc` -- Distributional SC. Path A: the ``DiSCo`` vignette's Dube (2019)
  minimum-wage application, Alaska treated in 2003 -- pre-period 2-Wasserstein
  fit 0.038 and the vignette's stated failure to reject at both post years
  (:doc:`replications/dsc`). Path B: the Zhang, Zhang & Zhang (2026) asymptotics
  Monte Carlo, whose Algorithm 1 the estimator implements -- both theorems'
  geometry reproduces across sixteen points, and the risk ratio matches the
  published figure to 0.0017 at every cell with :math:`M \ge 200`
  (:doc:`replications/dsc_mc`). Cross-validation: against the authors' ``DiSCos``
  R package on the Dube panel, in both feasible sets -- mlsynth sits 0.0079
  (simplex) and 0.0103 (sum-to-one) from the mean of 40 reference seeds, inside
  the reference's own across-seed spread of 0.0160 and 0.0300, which settles
  issue #304 (:doc:`replications/dsc_disco_xval`).
* :doc:`si` -- Synthetic Interventions. Path A: California
  Proposition 99 multi-arm counterfactual reproduces the paper's
  reported control/tax-only/full-program values 75.8 / 57.5 / 59.1.
  Path B: Gavish-Donoho :math:`k = 5` for control and
  :math:`k = 1` for the tax / program arms, matching the paper.
* :doc:`microsynth` -- User-Level SC. Path B: Section 5
  contamination-recovery study, 200 reps with true lift
  :math:`+0.05`; MicroSynth bias :math:`+0.0028` vs. ITT bias
  :math:`-0.0181` and naive TOT bias :math:`+0.0291`.

.. _replications-hull:

Convex-hull relaxation
----------------------

* :doc:`iscm` -- Imperfect Synthetic Controls. Example:
  one-factor panel with planted effect 3.0 recovered as
  :math:`\widehat{\mathrm{ATT}} \approx 3.0` and a small outside-
  hull fit metric, illustrating the all-units-as-synthetic-
  controls construction. *Full Monte Carlo replication queued.*
* :doc:`nsc` -- Nonlinear SC. Cross-validation: matched to
  Tian's (2023) own R implementation on the Proposition 99 panel
  (Table 2) -- per-donor NSC weights track the author's to
  correlation 1.000 (max :math:`|\Delta| = 0.0005`, the author's own
  3-decimal rounding), recovering the same signed donor pool, with an
  average effect :math:`-20.59` and an effect path
  (:math:`-9.51/-24.50/-28.70` in 1990/1995/2000) reproducing the
  paper's :math:`-9.5/-24.5/-28.7`. Path B: the
  nonlinear-outcome Monte Carlo (Section 4, Table 1) -- on the
  :math:`r = 2` panel NSC's 95% CI covers near nominal
  (:math:`0.93/0.97` at :math:`J = 25/50`, paper
  :math:`0.935/0.950`) and the error shrinks as the donor pool
  grows. → dedicated page: :doc:`replications/nsc`; durable cases
  ``nsc_prop99``, ``nsc_mc``.

.. _replications-highdim:

High-dimensional donor pools
----------------------------

* :doc:`bvss` -- Xu & Zhou (2025) Bayesian SC with soft simplex.
  Path A: China anti-corruption study on luxury-watch imports
  (87 commodity-category donors) -- ATT = -0.020 (95% credible
  interval :math:`[-0.033, -0.003]`) matches the paper's
  :math:`-0.021\ ([-0.032, -0.008])`.
* :doc:`clustersc` -- Cluster-then-pool SC. Path A (PCR-SC):
  California Proposition 99 -- rank-1 PCR
  :math:`\widehat{\mathrm{ATT}}` in the :math:`[-19, -24]` range
  matching the classical ADH baseline. Path A (RPCA-SC): West
  German reunification -- Norway weight 0.485, France 0.354,
  pre-RMSE :math:`\approx 89` matching Bayani's reference figures
  (durable: ``clustersc_rpca_germany``).
  Path B: Amjad-Shah-Shen periodicity DGP plus a two-factor
  DGP for missing-data robustness. Path B (subgroups,
  cross-validated): Rho et al. (2025) ClusterSC -- in the
  high-dimensional-subgroup regime (pooled rank :math:`>T_0`)
  ClusterSC beats whole-pool RSC at every noise level (MSE down
  :math:`60.8\% / 43.2\% / 24.3\%` at :math:`\sigma = 0.10/0.25/0.40`),
  and the authors' own code reproduces its :math:`\approx 50\%`
  headline on its own DGP. Path B (RSC, Amjad-Shah-Shen 2018):
  the PCR-SC training error approximates its generalization error
  (gen/train :math:`\approx 1.0\text{-}1.15`) across noise, the RSC
  Table-1 finding. Cross-validation (Shen et al. CIs): mlsynth's
  variance code matches deshen24/panel-data-regressions to machine
  precision, and the doubly-robust CI attains :math:`\approx 95\%`
  coverage for all three estimands where a single-source CI drops to
  :math:`63\%`.
  → dedicated page: :doc:`replications/clustersc`.
* :doc:`mlsc` -- Bottmer (2024) multi-level SC.
  Cross-validation against the author's ``mlSC_estimator``
  (``multi-level-sc-estimator``, pinned commit ``0fb2639``) on the
  README hierarchical-factor DGP. Path A (one draw):
  :math:`\widehat{\mathrm{ATT}} = +0.011930` vs the reference
  :math:`+0.011928`, :math:`\lambda = 1.970185` to machine precision.
  Path B (200 independent draws): both unbiased for the true zero
  ATT and in near-machine agreement, :math:`\max |\Delta| = 5.76
  \times 10^{-4}`. The case clones the reference at run time and skips
  gracefully when it is unavailable (durable: ``mlsc_bottmer``).
* :doc:`pda` -- Shi & Huang (2023) panel data approach.
  Path A: Hong Kong economic integration (HCW 24-economy
  panel, quarterly GDP growth) -- all three methods recover a
  positive, highly significant CEPA effect, with the
  L2-relaxation estimate (2.48%, :math:`t \approx 7.7`)
  reproducing Shi & Wang's Appendix-E.1 headline of
  :math:`+2.65\%` (:math:`t = 8.35`); LASSO and forward
  selection bracket it at 3.3% and 3.9% (durable:
  ``pda_hongkong``). Path B: Table 1 in full, all 108 cells
  (durable: ``fspda_table1``, and see
  :doc:`replications/fspda_table1`) -- the median donor count is
  the published integer in eleven of the twelve rows and one donor
  low in the twelfth, RMSPE lands within 0.005 for forward
  selection, and all 84 rejection deviations are within 0.033.
  The same design at mlsynth's *defaults* -- cross-validated
  penalty, Li & Bell variance -- is ``pda_table1``, which is where
  the cost of those defaults is measured. The panel-level check is
  a cross-validation case: ``fspda_dense_mc`` drives ``PDA`` on
  panels from their ``FS.simulation.dense.R`` and compares against
  their ``FS()`` and ``lasso.BIC()`` -- forward selection matches
  to :math:`10^{-13}` on all eight panels, and the modified-BIC
  LASSO matches their selected donors, penalty and t-statistic on
  all eight once ``glmnet`` is run to convergence. Path B (LASSO): Li & Bell (2017) Table 2
  on a dense three-factor DGP with :math:`N=31 > T_1=25` -- the LASSO
  control-unit selection stays parsimonious (~7 of 30) and its
  out-of-sample PMSE scales with the idiosyncratic noise
  (:math:`\approx 1.5 / 0.97 / 0.18` at :math:`\sigma^2 = 1 / 0.5 /
  0.1`, vs the paper's :math:`1.77 / 0.96 / 0.22`; durable:
  ``pda_lasso_sim``). Path B (l2): Shi & Wang (2024) Table 2 on a
  dense strong-factor DGP (:math:`N=100`) -- the L2-relaxation test's
  size shrinks toward nominal as :math:`T_1` grows (:math:`0.20` at
  :math:`T_1=50` → :math:`0.10` at :math:`200`, vs the paper's
  :math:`0.142 \to 0.072`) and its power matches (:math:`0.567` vs
  :math:`0.570` at :math:`T_1=50`; durable: ``pda_l2_sim``).
  Path A (fsPDA): the China luxury-watch
  study (anti-corruption campaign, Jan-2013) on
  ``china_watches_long.csv`` -- forward selection picks 3 controls,
  in-sample :math:`R^2 = 0.777` and monthly ATE
  :math:`-3.09\%`, matching Shi & Huang's Section 5 cell-for-cell;
  with the prewhitened Newey-West variance from their application
  script the effect is significant (:math:`t = -2.51` vs the paper's
  :math:`-2.457`; durable: ``pda_luxurywatch``). Path A (l2): the
  Shi & Wang (2024) China PPI / real-estate-regulation study on
  ``china_ppi_long.csv`` -- with the authors' standardisation the
  L2-relaxation recovers a large significant negative monthly PPI
  effect, :math:`-5.95\%` (:math:`t = -4.48`), against their
  :math:`-6.40\%` (:math:`t = -3.61`); the gap is mlsynth's
  time-respecting sequential CV vs the paper's future-leaking 5-block
  K-fold (durable: ``pda_ppi``). Path A (multi-treat): the Shi &
  Wang (2024) Brexit study on ``brexit_long.parquet`` -- 52 UK firms
  treated as a cross-section against 300 controls; on the first
  post-referendum day the L2-relaxation per-period ATE on UK returns
  is :math:`-4.50\%` (:math:`t = -7.5`), reproducing the paper's
  :math:`-4.31\%` (:math:`t = -7.39`). All 52 per-firm fits run
  through one shared OSQP factorisation (durable: ``pda_brexit``).
* :doc:`fscm` -- Cerulli (2024) forward-selected SC. Path A:
  Proposition 99 --
  :math:`\widehat{\mathrm{ATT}} = -20.15`,
  pre-:math:`R^2 = 0.970`, CV RMSPE :math:`= 1.605` vs. the
  full-pool baseline 2.916 (durable: ``fscm_prop99``).
* :doc:`sparse_sc` -- Sparse SC. Path A: California
  Proposition 99 with an over-rich augmented predictor set, with
  conformal inference -- the L1 penalty prunes to 6 of 33 predictors
  and the effect lands at :math:`-17.9` packs (95% CI
  :math:`[-21.3, -15.4]`) on the ADH donor pool (durable:
  ``sparse_sc_prop99``). See the
  :doc:`dedicated page <replications/sparse_sc>`.
* :doc:`beast` -- Bléhaut, D'Haultfœuille, L'Hour & Tsybakov (2021)
  immunized doubly-robust SC (covariate balancing under sparsity).
  Cross-validation: on California Proposition 99 with the paper's
  informative covariate regime, mlsynth's Calibration-Lasso /
  immunizing-regression / immunized-ATT port reproduces a live run of
  the authors' R to five decimals on the balancing coefficients and to
  :math:`\sim 0.02` packs on the immunized ATT path (mean :math:`-22.44`,
  :math:`-31.51` by 2000), with a valid balancing (:math:`\sum W = 1`)
  and sparse selection (durable: ``beast_prop99``). See the
  :doc:`dedicated page <replications/beast>`.
* :doc:`dpsc` -- Rho, Cummings & Misra (2023) differentially private
  synthetic control. Cross-validation: on California Proposition 99, under
  a shared Mersenne-Twister seed, mlsynth reproduces the authors' own
  ``PrivateSC`` private coefficients and private counterfactual
  value-for-value for both mechanisms -- output perturbation and objective
  perturbation (the latter solved in closed form against their cvxpy) -- to
  :math:`\sim 10^{-11}` (durable: ``dpsc_prop99``). See the
  :doc:`dedicated page <replications/dpsc>`.
* :doc:`scd` -- Rincon & Song (2026) synthetic control with differencing for
  grouped microdata / repeated cross-sections. Cross-validation: on the Arizona
  LAWA CPS extract, mlsynth reproduces a from-scratch base-R reference (donor
  weights, effect path, ATT, corrected repeated-cross-section standard error,
  weight-variance trace, and confidence-set decisions) value-for-value for all
  three differencing schemes, to :math:`\sim 10^{-9}` (durable: ``scd_cps``).
  See the :doc:`dedicated page <replications/scd>`.
* :doc:`drosc` -- Koo & Guo (2026) distributionally robust synthetic control.
  Cross-validation: on the Basque Country / ETA-terrorism study, mlsynth
  reproduces the authors' R ``DRoSC`` (``limSolve::lsei``) worst-case estimand
  :math:`\widehat{\tau}(\lambda)` across the robustness-radius sweep and the
  :math:`\lambda = 0` donor weights, value-for-value to :math:`\sim 10^{-7}`
  (durable: ``drosc_basque``). See the
  :doc:`dedicated page <replications/drosc>`.
* :doc:`msqrt` -- Shen, Song & Abadie (2025) multivariate
  square-root-Lasso SC for high-dimensional disaggregated data.
  Path B: the Section-6 simulation (true ATT = 0) -- the
  estimator is unbiased (mean bias within Monte-Carlo noise of
  zero) and the imputed-counterfactual RMSE stays near the
  :math:`\sigma = 0.5` noise floor and roughly flat in the number of
  treated units :math:`m`, the property that makes the
  many-treated regime work (durable: ``msqrt_sim``; run at a reduced
  :math:`n = 80` regime -- the paper's exact :math:`n = 400` RMSE level
  is :math:`\approx 0.72`).

.. _replications-time:

Time-aware and factor models
----------------------------

* :doc:`fma` -- Li & Sonnier (2023) factor model approach.
  Cross-validation: the standard error matches the authors' own Web
  Appendix I MATLAB on HCW's Hong Kong GDP panel to six significant
  figures, 0.004605949 (pinned in ``test_fma.py``). That pin exists
  because the estimator previously reported 0.006201897 on the same
  panel, and coverage alone had no power to see it.
  Path B: coverage study under DGP1 (stationary) and DGP2
  (non-stationary), 1000 reps at :math:`T_1 = 30`, :math:`T_2 = 20`,
  :math:`N_{co} = 30`. The 95% interval covers 0.925 / 0.920 / 0.928
  across the equal / treated-smaller / treated-larger regimes, and
  0.904 under DGP2 -- flat across the variance regimes, which is the
  paper's claim and the regime where Xu's interval fails. The level
  sits below nominal because the normal approximation is not yet
  accurate at this pre-period length; Wang, Racine & Wang (2025)
  measure 0.921-0.925 for the same cells. Their studentized bootstrap
  is what recovers the nominal level (durable: ``fma_coverage_mc``).
  Path B for the ``percentile_t`` inference option: Wang, Racine &
  Wang (2025) Tables 1-2 -- at the paper's own configuration (2,000
  simulations, 1,000 bootstrap draws) all 18 cells reproduce within
  0.017, with the studentized interval at 0.939-0.956 where the
  normal interval covers 0.79-0.81 (durable:
  ``fma_percentile_t_mc``).
* :doc:`tasc` -- Rho et al. (2026) time-aware SC. Path A:
  Proposition 99 -- pre-RMSE 0.767, ATT -16.793, gap of -24
  packs by 2000 against the paper's Figure 10 gap of -25 to -30.
  Path B: the Section-5.2 :math:`(q, r)` state-space ablation
  (Figures 3-4) -- TASC has the smaller median counterfactual RMSE
  than vanilla SC in all four regimes (ratio 0.84-0.93),
  strongest under high observation noise, the paper's headline
  (durable: ``tasc_mc``).

.. _replications-staggered:

Staggered adoption
------------------

* :doc:`sdid` -- Arkhangelsky et al. (2021) synthetic
  difference-in-differences. Path A: California Proposition
  99 -- :math:`\widehat{\mathrm{ATT}} = -15.605` matches the
  paper's :math:`-15.6` (and the ``synthdid`` R-package's
  :math:`-15.604`) to three significant figures; placebo SE
  :math:`7.58` against the paper's :math:`8.4`.
  Cross-validation: matched to the authors' own ``synthdid`` R
  (live run) on the same matrix to :math:`|\Delta| = 1.6\times 10^{-3}`.
  → dedicated page: :doc:`replications/sdid`.
* :doc:`sdid` (also :doc:`tssc`, :doc:`masc`, :doc:`vanillasc`)
  -- de Brabander, Juodis & Miyazato Szini (2025) on the Brexit
  referendum. Path A: all fourteen cells of their Table 1 (seven
  estimators, two dates) and all twenty-one of their Table 7
  in-sample placebo reproduce to the precision the paper prints --
  worst deviation :math:`0.028` percentage points and
  :math:`5.2\times 10^{-4}` respectively. The placebo ranking
  survives too: SDID under the paper's case (i) panel convention is
  the most accurate of the seven, cases (ii) and (iii) the least.
  Path B: their Section 5 Monte Carlo -- 48 panels drawn by the
  authors' own DGP in R, reproduced per replication to
  :math:`5\times 10^{-3}`, and the finding that demeaning cuts the
  factor-driven bias about fivefold (paper 5.0, mlsynth 4.7).
  → dedicated page: :doc:`replications/brabander_brexit`.
* :doc:`spsydid` -- Spatial Synthetic-DiD. Path B
  (cross-validation): the authors' State-Level Monte Carlo
  (serenini/spatial_SDID) run per-rep against their own algorithm --
  per-rep ATT correlation 0.996, mean ATT bias :math:`\approx 0.02`
  for both implementations (the paper's headline unbiasedness).
  → dedicated page: :doc:`replications/spsydid`.
* :doc:`spotsynth` -- O'Riordan & Gilligan-Lee (2025) spillover
  detection for donor selection. Path B: the Figure 2 bias study
  on the Appendix B DGP -- a synthetic control on all donors is biased
  (:math:`\approx +1.6`), one on valid donors is unbiased, and the S1 /
  S2 screens recover most of the gap, degrading with noise. Path A
  (semi-synthetic): the Figure 6 demonstrations -- a planted
  noisy-proxy donor that biases California tobacco (:math:`-1.4` vs the
  canonical :math:`-20.5`) and German reunification toward zero is
  flagged and excluded, restoring the effect; both run through
  ``SPOTSYNTH.fit()``.
* :doc:`ppscm` -- Ben-Michael, Feller & Rothstein (2022)
  partially pooled SC. Cross-validation: matched end-to-end
  to the ``augsynth`` R-package vignette (:math:`\nu = 0.2607`,
  average ATT :math:`= -0.011`) to four decimals.
* :doc:`ssc` -- Cao, Lu & Wu (2026) staggered synthetic control.
  Path A (cross-validation): the Guanajuato police-reform
  application (Section 4; :math:`N = 33`, 10 staggered adopters),
  cross-validated against the authors' committed reference output
  (``jcao0/staggered_synthetic_control``, pinned commit ``74e77d4``)
  -- event-time ATT estimates match for all seven outcomes, to
  :math:`\approx 10^{-4}` for the homicide (:math:`T_0 = 174`) and
  theft rates and :math:`\approx 10^{-3}` for the annual cartel
  outcomes, and the smallest SSC Gram eigenvalue per outcome matches
  the reference ``Table1_eigenvalue.csv`` to :math:`\approx 10^{-4}`
  (durable: ``ssc_guanajuato``). Path B: the paper's staggered
  AR(1)-factor DGP (Section 3) -- the event-time ATT path
  :math:`\tau = 1 + e` is recovered, using all units (including
  not-yet-treated) as donors.
* :doc:`spillsynth` -- spillover-aware SC, a four-method dispatcher,
  each method benchmarked.
  Cao-Dowd (``method='cd'``), Path A cross-validation: Proposition
  99 with spillover on the 51-unit panel (50 states + DC, 1970-2000),
  cross-validated against the authors' committed MATLAB output
  (``jcao0/synthetic-control-spillover``, pinned commit ``60bbebe``)
  -- the California spillover-adjusted ATT path reproduces
  ``spillover.csv`` to :math:`\approx 10^{-4}`; the spillover-adjusted
  ATT (avg :math:`-9.44`) is attenuated relative to vanilla SCM
  (:math:`-10.81`) and near zero in the first four post years
  (:math:`-0.85`) where spillover to Nevada/Oregon/DC inflates the
  classical estimate (durable: ``spillsynth_prop99``).
  Inclusive SCM (``method='iscm'``, Di Stefano & Mellace 2024), Path
  A: German reunification keeping Austria in the donor pool, the
  outcome-only inclusive fit (the no-covariates regime Melnychuk's
  reference also reports; distinct from the *Iterative* SCM and from the
  with-covariates Table-2 spec) -- Austria carries :math:`\approx 0.32` of
  synthetic West Germany and West Germany :math:`\approx 0.31` of synthetic
  Austria (:math:`\det\Omega \approx 0.90`), and the inclusive ATT is more
  negative than the naive gap (durable: ``spillsynth_iscm_germany``).
  Grossi et al. (``method='grossi'``, 2025), Path A: the
  direct/spillover decomposition on German reunification -- a direct
  effect (:math:`\approx -1615`) more negative than the naive gap, with
  Austria removed from the donor pool but assigned a negative spillover
  (durable: ``spillsynth_grossi_germany``).
  SAR Bayesian (``method='sar'``, Sakaguchi & Tagawa 2026), Path B
  (cross-validation): mlsynth runs the authors' own spatial-AR
  simulation DGP (rook lattice, ``sigma2=1``) and reproduces their
  published Section-5.2 cells (``N=16, T0=20``) -- the proposed method is
  unbiased at every :math:`\rho` (paper :math:`|\text{bias}|\le 0.003`)
  with ~95% coverage, while ordinary SCM's bias grows with the spillover
  (mlsynth :math:`+0.10/+0.57` vs the paper's :math:`+0.092/+0.504` at
  :math:`\rho=0.3/0.8`); the proposed estimator de-biases SCM and nests
  it at :math:`\rho=0` (durable: ``spillsynth_sar_mc``).
* :doc:`seq_sdid` -- Arkhangelsky & Samkov (2025) Sequential
  Synthetic DiD. Path B: the Section-5.2.2 calibrated-panel
  Monte Carlo (Table 1) reconstructed from the paper's description
  (the authors' CPS log-wage panel is not public) -- under an
  interactive-fixed-effects violation of parallel trends, standard
  DiD's 95% CI coverage collapses (:math:`\approx 0.45`, paper
  :math:`\approx 0.70`) while Sequential SDiD stays near nominal
  (:math:`0.945`) with roughly five-times-smaller bias and lower
  RMSE -- the paper's "DiD severely biased, Sequential SDiD reliable"
  headline (durable: ``seq_sdid_mc``). A noiseless rank-one IFE
  corollary pins exact machine-precision recovery for every
  donor-balanced cohort.
  → dedicated page: :doc:`replications/seq_sdid`.

.. _replications-missing:

Missing data
------------

* :doc:`mcnnm` -- Athey, Bayati, Doudchenko, Imbens & Khosravi
  (2021) matrix-completion SC. Path A: Proposition 99 --
  :math:`\widehat{\mathrm{ATT}} \approx -20` packs per capita,
  consistent with classical SC, FSCM and SNN estimates on the
  same panel. Cross-validation: matched to the authors' own
  ``MCPanel`` R (``mcnnm_cv``) ATT (-19.83 vs -19.98, :math:`0.15`
  packs; estimand-level, given each side's own CV penalty).
  → dedicated page: :doc:`replications/mcnnm`.
* :doc:`snn` -- Synthetic Nearest Neighbours.
  Cross-validation: Proposition 99 --
  :math:`\widehat{\mathrm{ATT}} \approx -19` packs/capita,
  matching the Abadie-Diamond-Hainmueller (2010) reference
  baseline.
* :doc:`rmsi` -- Agarwal, Choi & Yuan (2026) robust matrix
  estimation with side information. Path A: Proposition 99
  with the Abadie covariates as side information --
  :math:`\widehat{\mathrm{ATT}} \approx -21` packs/capita
  (widening to :math:`\approx -32` by 2000), matching the ADH
  baseline. Path B: the paper's four-component MNAR Monte
  Carlo (Section 5.1) -- RMSI's missing-block AMSE is lower than
  the no-side-information baseline, the paper's central finding.

.. _replications-endogeneity:

Identification under endogeneity
--------------------------------

* :doc:`siv` -- Gulek & Vives (2024) synthetic IV. Path A:
  Autor-Dorn-Hanson China-shock 2SLS (Table 3) reproduced
  exactly on the public replication archive -- coefficients
  :math:`-0.888 / -0.718 / -0.746` against
  :math:`-0.89 / -0.72 / -0.75`. Path B: Section 6 Syrian-
  calibrated Monte Carlo across :math:`r \in \{0.5, 0.7, 0.9\}`
  at 200 reps; TSLS-TWFE bias 0.111 / 0.228 / 0.387 matches the
  paper's 0.111 / 0.218 / 0.360 essentially exactly, with
  SIV's debiasing far below 2SLS at every level (durable:
  ``siv_syria_mc``).
* :doc:`dscar` -- Zheng & Chen (2024) dynamic SC for
  auto-regressive processes. Path A: Beijing heavy-pollution
  alerts on station-level PM2.5 -- the *orange* alert reproduces
  the paper value for value (ATT :math:`-33.78` vs :math:`-33.8`, a
  24.3% reduction; counterfactual 139.1 vs 139.0, treated mean 105.3
  vs 105.3), while the *red* alert recovers a large negative effect
  (:math:`-55.7`, ~22% reduction) whose magnitude differs from the
  paper's :math:`-70.4` (the released code omits a per-unit de-meaning
  step), pinned as a qualitative + regression guard (durable:
  ``dscar_beijing``).
* :doc:`proximal` -- Proximal SC. Path A (cross-validation):
  Panic of 1907 on the Trust panel, cross-validated against the
  authors' Python reference (``freshtaste/proximal``, pinned commit
  ``a67d81e``) and the papers' Table 3 -- PI :math:`-1.148` vs.
  reference :math:`-1.138`; PIS :math:`-1.148` vs. :math:`-1.134`;
  PIPost :math:`-1.220` (matching the reference to ``1e-8``); the
  no-proxy SPSC (:math:`-0.892`), doubly-robust DR (:math:`-1.194`)
  and PIPW (:math:`-0.854`) are pinned alongside (durable:
  ``proximal_panic1907``).
  Path B (PI/PIS/PIPost): the authors' ``freshtaste/proximal``
  surrogates DGP (Sec. 4.1, trending :math:`\log t` factor,
  :math:`\mathrm{True.ATT}=1`) -- the proximal trio recovers the
  truth with near-nominal coverage and PIS attains the lowest MSE,
  while classical SC is biased by the trend (durable:
  ``proximal_surrogates_mc``). Path B (SPSC): the authors' own
  interactive-fixed-effects Monte Carlo (the ``qkrcks0218/SPSC``
  README DGP, :math:`\mathrm{True.ATT}=3`) -- over 60 draws SPSC
  recovers the truth essentially without bias under either
  detrending choice, and the detrended SPSC-DT covers near the
  nominal 95% while the un-detrended SPSC-NoDT under-covers under
  the trend (durable: ``spsc_ifem_mc``). Path B (DR/PIPW): the
  authors' ``DR_Proximal_SC/simulation/normal`` design
  (:math:`\mathrm{True.ATE}=2`) -- DR and PIPW recover the truth with
  near-nominal Wald coverage, and DR is robust to an outcome-bridge
  misspecification that collapses the outcome-only PI
  (:math:`\approx 4.2` vs. DR :math:`\approx 2.0`; durable:
  ``dr_proximal_mc``).
  Path A (cross-validation against live R): the authors' own
  empirical analyses use an *over-identified* doubly-robust GMM --
  the outcome bridge :math:`h(W)` is instrumented by the full pool of
  negative-control proxies while the treatment bridge
  :math:`q(Z)=\exp(Z\beta)` uses only a small selected subset, so
  :math:`\#\text{instruments}\neq\#\text{donors}`. ``PROXIMAL`` exposes
  this as ``methods=["DR-OID"]`` (separate ``outcome_instruments`` /
  ``treatment_instruments`` unit lists). It is cross-validated on the
  Brazil 2010 pneumococcal-vaccine study (pneumonia ``J12_18`` against
  donor causes, the Bruhn et al. PNAS negative-control design) against
  the authors' ``analysis.Rmd`` run live at commit ``3bcb5ec``: the
  outcome bridge matches R to the digit (:math:`-3645.80`) and the
  single-instrument DR to :math:`<0.05\%` (:math:`-2753.5` vs.
  :math:`-2752.4`), every cell converging to a single basin
  (durable: ``dr_proximal_brazil``).
  A methodological note recorded by this case: the same paper's Kansas
  tax-cut analysis runs the *identical* GMM but is **ill-conditioned**
  -- there :math:`q=\exp(Z\beta)` separates on the clean pre/post split
  into a flat valley with no stable optimum, and the *published* table
  merely records where R's ``optim(BFGS)`` happened to stop (tightening
  R's tolerance moves DR[Iowa] from :math:`-0.077` to :math:`-0.107`).
  Brazil's negative controls share seasonality/reporting confounders,
  so its :math:`q`-block is well-conditioned; mlsynth's decoupled solver
  (exact closed-form outcome bridge, trust-region treatment bridge with
  a multistart basin diagnostic and an optional ``dr_oid_ridge``)
  reaches the genuine optimum that R only approaches. The Kansas
  configuration is retained as a unit-test fixture that documents the
  ill-conditioning, not a cross-validation target.

.. _replications-design:

Experimental design
-------------------

* :doc:`syndes` -- Doudchenko et al. (2021) synthetic design.
  Path B: Section 5 ablation across the three design types
  (``per_unit`` / ``two_way_global`` / ``one_way_global``) at 40
  reps under AR(1) factors; ``per_unit`` design RMSE = 0.098
  against a random-DiM baseline of 0.982, power = 0.50 at
  MDE = 0.157.
* :doc:`marex` -- Abadie & Zhao (2024) market-exclusion design.
  Path A: Walmart 45-store weekly-sales placebo design --
  pre-fit RMSE 2.2%, placebo ATT :math:`-1.0%`, p-value 0.937
  against the paper's 0.933. Path B: Lin-factor DGP recovers
  the treatment effect across the MAE-vs-effect-scale sweep;
  and the paper's own Section 5 / Table 2 simulation --- MAE
  3.02 / 1.33 / 0.75 at :math:`m = 1 / 3 /` unconstrained
  against the paper's 2.93 / 1.26 / 0.83, with the
  unconstrained design selecting 6.83 units against 6.76, on panels
  captured from the authors' own DGP under their driver's seeding
  --- which reproduces Table 2's effect path to 0.004 (durable:
  ``marex_section5_mc``). On all 1000 of the authors' panels,
  regenerated from their seeds by a port of R's generator that
  matches the capture to 5e-11, the base design is unbiased: mean
  signed error -0.018 / +0.008 / +0.014 with standard errors 0.064 /
  0.024 / 0.015, and each design's exact bias
  :math:`5(\mathbf{w} - \mathbf{v})^\top \mathbf{s}` recovered by
  the blank-period gap with slope 0.97-1.05 (durable:
  ``marex_section5_bias``). Cross-validation: on twelve of those
  panels the authors' cardinality-constrained R routine and MAREX
  select the same treated units every time and agree on the weights
  to 7.0e-05 (durable: ``marex_scdesign_sim``). Table 3: MAREX
  computes the SC column on those panels and beats the strongest
  published randomized alternative at every cardinality, by a
  factor of two to four (durable: ``marex_table3``).
* :doc:`pangeo` -- Parallel-Trends Supergeo Design. Path B:
  seasonal-sales panel with up-trend, down-trend, and cyclical
  trajectories; PANGEO RMSE :math:`\approx 0.2` against scalar-
  matching RMSE :math:`\approx 6` at :math:`\tau = 4` (a
  :math:`30\times` improvement); pre-period parallelism
  :math:`R^2 \in [0.90, 0.98]` (durable: ``pangeo_supergeo_mc``).
  Cross-validation: with ``objective="supergeo_total"`` and pairs,
  the same 87 pairs as google/trimmed_match's own pairing, run live
  on its example data (durable: ``pangeo_trimmed_match_pairs``;
  :doc:`dedicated page <replications/pangeo_trimmed_match>`).
  Cross-validation: the Trimmed Match estimate, interval and trimmed
  pairs (``rule="reference"``) against google/trimmed_match's estimator,
  run live on its README example, its post-analysis data and five
  simulated A/A datasets: the same trim rate and trimmed pairs on all
  ten cases, estimates and intervals to 4e-11 relative (durable:
  ``pangeo_trimmed_match_estimator``; :doc:`dedicated page
  <replications/pangeo_trimmed_match_estimator>`).
  Design calibration: the minimum detectable return on spend against
  the exact spread over the coins on google/trimmed_match's design
  data. The closed form's algebra holds to 9e-15, and the prediction
  is within a factor of 1.23 of the realized spread, pooled over
  fifteen windows; google/trimmed_match's own power analysis is
  recorded beside it (durable: ``pangeo_power``; :doc:`dedicated page
  <replications/pangeo_power>`).
  Cross-validation: the exact design and its certificate on GeoLift's
  pre-test panel against enumeration by dynamic programming (12
  cities) and the exact-cover program solved by HiGHS (up to 40
  cities): the same optima to 4.4e-16 relative and the same designs,
  and on two searches stopped early, every certified bound at or below
  the optimum and every gap holding (durable: ``pangeo_certificate``;
  :doc:`dedicated page <replications/pangeo_certificate>`).
  Cross-validation: PANGEO's pairs and its certified supergeo designs
  against google/trimmed_match's cross-validated pairs, every design
  scored by the reference's own simulated RMSE, run live, on six
  four-week windows held out from both at a budget of 300000. Pooled,
  the reference's choice has the least RMSE (0.118 against 0.149 for
  PANGEO's pairs), PANGEO's pairs the least cost-adjusted RMSE (0.149
  against 0.170), and the supergeos are QQ times the pairs' RMSE
  (durable: ``pangeo_vs_tmd``; :doc:`dedicated page
  <replications/pangeo_vs_tmd>`).
* :doc:`spcd` -- Synthetic Principal Component Design.
  Path B: Lu-Li-Ying-Blanchet linear-factor model with
  :math:`\tau = 1`, :math:`\sigma = 1` -- SPCD mean
  :math:`\widehat{\mathrm{ATT}} \approx 1.0`, RMSE
  :math:`\approx 0.4` against the random-design baseline RMSE
  :math:`\approx 3.9` (a :math:`10\times` improvement).
* :doc:`lexscm` -- Lexicographic synthetic experimental design
  (Abadie-Zhao 2026; Vives-i-Bastida 2022). Path A: the Walmart
  45-store placebo design -- pre-fit RMSE :math:`\approx 2.7\%` of
  mean sales, placebo effect :math:`\approx 0.9\%`, permutation
  p :math:`\approx 0.63` (CI covers zero), the paper's "no spurious
  effect" result. Path B: the Abadie-Zhao Section-5 linear-factor
  design simulation (exact params: :math:`J=15`, :math:`T_E=20`) -- the
  design recovers the planted effect with MAE/scale :math:`\approx 0.24`
  for the single-treated-unit design falling to :math:`\approx 0.16` at
  :math:`m=2` (Table-2 monotonicity).
  → dedicated page: :doc:`replications/lexscm`.
* :doc:`geox` -- geo experiment design by simulated power
  (GeoLift's market-selection loop; Arkhangelsky et al. 2021 or
  Ben-Michael et al. 2021 scoring it). Cross-validation: under
  ``engine="augsynth"`` the design reproduces the market selection
  GeoLift publishes on its walkthrough panel, fourteen quantities
  value for value. Differential: with the region forced, the readout
  equals ``SDID(...).fit()`` on Proposition 99 exactly -- ATT and all
  38 donor weights -- over six treated units and seven design-knob
  settings, so the harness does not perturb the estimator it wraps and
  the authors' ``synthdid`` agreement is inherited at 1.6e-3.
  Calibration: an imposed-truth Monte Carlo measures size at the null
  (0.135 against a nominal 0.10) and out-of-sample power at the
  reported MDE (0.770 against a claimed 0.80).
  Cross-validation of the engine's inference: against
  `getrecast/geolift-simulation-study`, whose GeoLift arm is the same
  augmented SC with block conformal, bias agrees on all four stress
  scenarios within :math:`|z| \le 1.1` and the false-positive rate
  within 0.021 -- including the outlier scenario's +3.2 point
  convex-hull signature.
  → dedicated pages: :doc:`replications/geox`,
  :doc:`replications/geox_sdid_equivalence`,
  :doc:`replications/geox_augsynth_recast`.

Coverage summary
----------------

.. coverage-table-start

.. list-table:: Verification coverage by family
   :header-rows: 1
   :widths: 26 10 10 54

   * - Family
     - Verified
     - In family
     - Status
   * - Canonical workhorses
     - 4
     - 4
     - Complete (FDID, MASC, TSSC, VanillaSC)
   * - Decomposition-first
     - 2
     - 2
     - Complete (HSC, SBC)
   * - Generalised estimand / treatment / unit
     - 12
     - 12
     - Complete (CSCM, CTSC, DRSC, DSC, DTWSC, FSC, MEDSC, MOSC,
       MicroSynth, SCMO, SCTA, SI)
   * - Convex-hull relaxation
     - 3
     - 4
     - EASC, NSC, SRC verified;
       ISCM -- one-draw illustration only: the paper relies on a
       non-public panel and provides no Monte Carlo to reproduce
   * - High-dimensional donors
     - 14
     - 14
     - Complete (BEAST, BVSS, CLUSTERSC, CPDA, DROSC, FSCM, MLSC,
       MSQRT, PDA, RESCM, SCD, SCUL, SL, SparseSC)
   * - Time-aware / factor models
     - 6
     - 6
     - Complete (ATEL, CFM, CSCIPCA, FMA, LPCA, TASC)
   * - Bayesian
     - 7
     - 7
     - Complete (BFSC, BPSCS, BSCM, CMBSTS, DMLFM, MTGP, MVBBSC)
   * - Staggered adoption
     - 10
     - 10
     - Complete (CAST, GSYNTH, PPSCM, ROLLDID, SDID, SPILLSYNTH, SSC,
       STACKEDSC, SequentialSDID, SpSyDiD)
   * - Spillover-aware (donor screening)
     - 2
     - 2
     - Complete (RRSC, SPOTSYNTH)
   * - Missing data
     - 3
     - 3
     - Complete (MCNNM, RMSI, SNN)
   * - Identification under endogeneity
     - 3
     - 3
     - Complete (DSCAR, PROXIMAL, SIV)
   * - Compositional outcomes
     - 2
     - 2
     - Complete (COMPSC, PROPSC)
   * - No control units
     - 2
     - 2
     - Complete (GPITS, SHC)
   * - Honest inference on the ATT
     - 2
     - 2
     - Complete (ESC, ORTHSC)
   * - Randomized assignment
     - 2
     - 2
     - Complete (MUSC, TBR)
   * - Prospective forecasting
     - 1
     - 1
     - Complete (TWSF)
   * - Privacy-constrained release
     - 1
     - 1
     - Complete (DPSC)
   * - Experimental design
     - 6
     - 6
     - Complete (GEOX, LEXSCM, MAREX, PANGEO, SPCD, SYNDES)
   * - Total
     - 82
     - 83
     - 82 of 83 estimators carry a replication.

.. coverage-table-end

Every estimator but ISCM carries a strong or solid replication
against its source paper or against an authoritative reference
implementation. ISCM remains a one-draw illustration -- its paper
relies on a non-public panel and provides no Monte Carlo to
reproduce.

Contributing a replication
--------------------------

If you have used an mlsynth estimator and replicated a paper's
number in the course of your work, please open an issue or pull
request on `GitHub
<https://github.com/jgreathouse9/mlsynth/issues>`_. The two
requirements are:

1. The replication target is a published number -- a row of a
   table, a point on a figure, or a key statistic in the prose.
2. The replication is runnable from a copy of the documentation
   snippet plus the source dataset (CSV, R-package data, or a
   simulator we ship).

A reference Path A entry is :doc:`tssc`'s Brooklyn-showroom
section; a reference Path B entry is :doc:`tasc`'s Section 5
grid; a reference cross-validation entry is :doc:`ppscm`'s
``augsynth``-vignette comparison.
