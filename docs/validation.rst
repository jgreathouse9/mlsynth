.. _validation:

Validation dashboard
====================

Every estimator in mlsynth is checked against the original authors' code
on real data. This page is generated from the pinned reference bundles the
test suite asserts against, so the numbers here cannot drift from what CI
enforces. Each row links to the reference implementation, the dataset (with
checksum), and the mlsynth case that runs the check.

Coverage: **90 cross-validation checks** against original
implementations across **46 estimators** -- 36 reproduce the reference to display precision, 29 to
within two percent. A further 10 are captured on the next daily run (see `Pending capture`_). Per-estimator paper replications (Path A / Path B) are catalogued in :doc:`replications`.

Legend: **exact** (agreement to display precision), **tight** (worst
relative deviation :math:`\le 2\%`), **close** (:math:`\le 10\%`), and
**documented** (looser, with a stated reason on the estimator's replication
page -- typically an intrinsically extrapolated or weakly-identified quantity).

Summary
-------

.. list-table::
   :header-rows: 1
   :widths: 26 14 44 16

   * - Estimator
     - Checks
     - Agreement
     - Worst max \|Δ\|
   * - :ref:`? <val-->`
     - 2
     - 1 tight · 1 documented
     - 9e+03
   * - :ref:`BEAST <val-beast>`
     - 1
     - 1 tight
     - 0.15
   * - :ref:`BFSC <val-bfsc>`
     - 1
     - 1 close
     - 1
   * - :ref:`BVSS <val-bvss>`
     - 1
     - 1 tight
     - 0.00041
   * - :ref:`CLUSTERSC <val-clustersc>`
     - 5
     - 4 exact · 1 tight
     - 0.036
   * - :ref:`COMPSC <val-compsc>`
     - 2
     - 1 exact · 1 tight
     - 0.047
   * - :ref:`CSCM <val-cscm>`
     - 1
     - 1 tight
     - 0.014
   * - :ref:`DPSC <val-dpsc>`
     - 1
     - 1 exact
     - 0
   * - :ref:`DROSC <val-drosc>`
     - 1
     - 1 exact
     - 0
   * - :ref:`DSC <val-dsc>`
     - 1
     - 1 tight
     - 0.01
   * - :ref:`FDID <val-fdid>`
     - 1
     - 1 exact
     - 0.00032
   * - :ref:`GEOX <val-geox>`
     - 1
     - 1 close
     - 0.71
   * - :ref:`GEOX engine <val-geox-engine>`
     - 1
     - 1 exact
     - 0
   * - :ref:`LINF <val-linf>`
     - 2
     - 1 tight · 1 close
     - 0.39
   * - :ref:`MAREX <val-marex>`
     - 1
     - 1 tight
     - 0.016
   * - :ref:`MASC <val-masc>`
     - 1
     - 1 exact
     - 4.6e-05
   * - :ref:`MCNNM <val-mcnnm>`
     - 1
     - 1 tight
     - 0.81
   * - :ref:`MLSC <val-mlsc>`
     - 1
     - 1 exact
     - 1e-06
   * - :ref:`MTGP <val-mtgp>`
     - 1
     - 1 close
     - 0.03
   * - :ref:`MVBBSC <val-mvbbsc>`
     - 1
     - 1 tight
     - 20
   * - :ref:`MicroSynth <val-microsynth>`
     - 2
     - 1 tight · 1 documented
     - 1e+02
   * - :ref:`NSC <val-nsc>`
     - 1
     - 1 close
     - 1.9
   * - :ref:`ORTHSC <val-orthsc>`
     - 2
     - 1 exact · 1 close
     - 0.037
   * - :ref:`PANGEO <val-pangeo>`
     - 1
     - 1 close
     - 2.1e+06
   * - :ref:`PDA <val-pda>`
     - 5
     - 4 exact · 1 close
     - 0.056
   * - :ref:`PPSCM <val-ppscm>`
     - 2
     - 1 tight · 1 documented
     - 3
   * - :ref:`PROPSC <val-propsc>`
     - 1
     - 1 exact
     - 0
   * - :ref:`PROXIMAL <val-proximal>`
     - 3
     - 1 exact · 2 tight
     - 41
   * - :ref:`RESCM <val-rescm>`
     - 2
     - 2 tight
     - 0.0013
   * - :ref:`ROLLDID <val-rolldid>`
     - 1
     - 1 exact
     - 0
   * - :ref:`RRSC <val-rrsc>`
     - 1
     - 1 exact
     - 0
   * - :ref:`SBC <val-sbc>`
     - 2
     - 1 close · 1 documented
     - 1e+06
   * - :ref:`SCD <val-scd>`
     - 1
     - 1 exact
     - 0
   * - :ref:`SCMO <val-scmo>`
     - 2
     - 1 exact · 1 tight
     - 0.011
   * - :ref:`SCUL <val-scul>`
     - 1
     - 1 tight
     - 0.14
   * - :ref:`SDID <val-sdid>`
     - 1
     - 1 tight
     - 0.0016
   * - :ref:`SI <val-si>`
     - 1
     - 1 exact
     - 0
   * - :ref:`SNN <val-snn>`
     - 1
     - 1 exact
     - 0
   * - :ref:`SPILLSYNTH <val-spillsynth>`
     - 4
     - 1 exact · 1 close · 2 documented
     - 3.7e+02
   * - :ref:`SPSC <val-spsc>`
     - 2
     - 2 exact
     - 0.0007
   * - :ref:`SSC <val-ssc>`
     - 1
     - 1 tight
     - 0.001
   * - :ref:`SpSyDiD <val-spsydid>`
     - 2
     - 1 exact · 1 close
     - 0.094
   * - :ref:`TASC <val-tasc>`
     - 1
     - 1 documented
     - 25
   * - :ref:`TSSC <val-tssc>`
     - 1
     - 1 tight
     - 0.0004
   * - :ref:`VanillaSC <val-vanillasc>`
     - 21
     - 7 exact · 7 tight · 6 close · 1 documented
     - 4.1
   * - :ref:`mlsynth.utils.inferutils.rae <val-mlsynth-utils-inferutils-rae>`
     - 1
     - 1 exact
     - 0

.. _val--:

?
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - 
     - —
     - 14
     - 0.028
     - tight
     - `brabander_brexit_table1 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/brabander_brexit_table1.py>`__
   * - R package tidysynth 0.2.0 (live run); the authors' published numbers come from tidysynth <= 0.1.0 and are recorded in docs/replications/lamba_tigers.rst rather than pinned
     - ``tiger_reserves.csv`` (a529e3de9e6f…)
     - 9
     - 9e+03
     - documented — see notes
     - `lamba_tigers <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/lamba_tigers.py>`__

.. _val-beast:

BEAST
-----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - jeremylhour/alternative-synthetic-control-sparsity R (CalibrationLasso/OrthogonalityReg/ImmunizedATT)
     - ``augmented_cali_long.csv`` (974ae6ad6ab7…)
     - 13
     - 0.15
     - tight
     - `beast_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/beast_prop99.py>`__

.. _val-bfsc:

BFSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - author appendix Stan (via Rscript + rstan)
     - —
     - 3
     - 1
     - close
     - `bfsc_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/bfsc_prop99.py>`__

.. _val-bvss:

BVSS
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - authors' two-coordinate Gibbs (example2_fspda_2.R primitives), live run, captured
     - ``china_watches_long.csv`` (1ce8146af9a9…)
     - 6
     - 0.00041
     - tight
     - `bvss_watches <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/bvss_watches.py>`__

.. _val-clustersc:

CLUSTERSC
---------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - SucreRouge/synth_control learn(method='bayesian') (live run, captured), num_sv=3
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 8
     - 0
     - exact — matches to display precision
     - `bayesian_rsc_ref <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/bayesian_rsc_ref.py>`__
   * - Bayani RPCA-SC -- the author's own code, vendored verbatim (vendor/bayani_rpca_synth: FPCA.R + RPCA_2.py)
     - —
     - 9
     - 0
     - exact — matches to display precision
     - `clustersc_rpca_germany <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/clustersc_rpca_germany.py>`__
   * - jehangiramjad/tslib RobustSyntheticControl (live run, captured), modelType='svd', kSingularValuesToKeep=3
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 8
     - 0.036
     - tight
     - `pcr_rsc_ref <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pcr_rsc_ref.py>`__
   * - deshen24/panel-data-regressions var.var_est (homoskedastic + jackknife)
     - —
     - 6
     - 0
     - exact — matches to display precision
     - `rsc_shen_coverage <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/rsc_shen_coverage.py>`__
   * - scpi_pkg scest(w_constr={'name':'ridge'}) + df_EST
     - ``scpi_germany.csv`` (10b150fbcc2c…)
     - 3
     - 0
     - exact — matches to display precision
     - `scpi_ridge_germany <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/scpi_ridge_germany.py>`__

.. _val-compsc:

COMPSC
------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Boussim (2026) published tables (no replication package released)
     - —
     - 34
     - 0.047
     - tight
     - `compsc_pennsylvania <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/compsc_pennsylvania.py>`__
   * - Boussim (2026) csc_replication.R (quadprog::solve.QP on the stacked ALR log-odds), run live on basedata/pa_aeps_generation.csv
     - ``pa_aeps_generation.csv`` (7d7c0aebf62e…)
     - 23
     - 0
     - exact — matches to display precision
     - `compsc_pennsylvania_r <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/compsc_pennsylvania_r.py>`__

.. _val-cscm:

CSCM
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Bonander CSCM_helper_functions.R (OSF osf.io/uvt5p, live run, captured)
     - —
     - 4
     - 0.014
     - tight
     - `cscm_viszero <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/cscm_viszero.py>`__

.. _val-dpsc:

DPSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - srho1/dpsc PrivateSC (differentially private SC)
     - —
     - 4
     - 0
     - exact — matches to display precision
     - `dpsc_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/dpsc_prop99.py>`__

.. _val-drosc:

DROSC
-----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - authors' helpers.R sc() + DRoSC() (limSolve::lsei, live via Rscript)
     - —
     - 10
     - 0
     - exact — matches to display precision
     - `drosc_basque <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/drosc_basque.py>`__

.. _val-dsc:

DSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Davidvandijcke/DiSCos DiSCo(), mean of 40 seeds at M = 10,000 (the package's runif quadrature makes a single run a Monte Carlo draw)
     - ``dube_minwage.parquet`` (b93b3cbff573…)
     - 66
     - 0.01
     - tight
     - `dsc_disco_xval <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/dsc_disco_xval.py>`__

.. _val-fdid:

FDID
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Kathleen T. Li's Fun_FDID.R (MKSC replication, live run, captured)
     - ``GDP.csv`` (487c7007cad0…)
     - 7
     - 0.00032
     - exact — matches to display precision
     - `fdid_hongkong <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/fdid_hongkong.py>`__

.. _val-geox:

GEOX
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - mlsynth SDID (the engine GEOX wraps)
     - —
     - 3
     - 0.71
     - close
     - `geox_sdid_equivalence <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/geox_sdid_equivalence.py>`__

.. _val-geox-engine:

GEOX engine
-----------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - mlsynth.utils.mvbbsc_helpers.model.run_mvbbsc (the estimator the engine wraps)
     - —
     - 4
     - 0
     - exact — matches to display precision
     - `geox_mvbbsc_equivalence <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/geox_mvbbsc_equivalence.py>`__

.. _val-linf:

LINF
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - LinfinitySC our(method='inf'|'l1-inf') (Wang, Xing & Ye 2025), https://github.com/BioAlgs/LinfinitySC
     - —
     - 40
     - 0.00041
     - tight
     - `linf_crossval_ref <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/linf_crossval_ref.py>`__
   * - LinfinitySC our(method='inf') (Wang, Xing & Ye 2025), https://github.com/BioAlgs/LinfinitySC, lambda via param_selector(method='inf', n_folds=10)
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 43
     - 0.39
     - close
     - `linf_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/linf_prop99.py>`__

.. _val-marex:

MAREX
-----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - jinglongzhao2/SCDesign (cardinality-K design, open quadprog, live run)
     - ``walmart_weekly_sales_covariates.csv`` (906fb3cd9e2f…)
     - 7
     - 0.016
     - tight
     - `marex_walmart <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/marex_walmart.py>`__

.. _val-masc:

MASC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - maxkllgg/masc masc(..., nogurobi=TRUE) (LowRankQP), live run, captured
     - ``basque_jasa.csv`` (b3f957771c8e…)
     - 8
     - 4.6e-05
     - exact — matches to display precision
     - `masc_crossval <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/masc_crossval.py>`__

.. _val-mcnnm:

MCNNM
-----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - `susanathey/MCPanel R (mcnnm_cv, defaults) <https://github.com/susanathey/MCPanel>`__
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 13
     - 0.81
     - tight
     - `mcnnm_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/mcnnm_prop99.py>`__

.. _val-mlsc:

MLSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - leabottmer/multi-level-sc-estimator (mlSC_estimator, cvxpy+SCS)
     - —
     - 4
     - 1e-06
     - exact — matches to display precision
     - `mlsc_bottmer <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/mlsc_bottmer.py>`__

.. _val-mtgp:

MTGP
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - replication-package Stan (via Rscript + rstan)
     - —
     - 3
     - 0.03
     - close
     - `mtgp_california <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/mtgp_california.py>`__

.. _val-mvbbsc:

MVBBSC
------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - `R package bsynth (bayesianSynth, predictor_match=FALSE, live run) <https://github.com/ignacio82/bsynth>`__
     - ``german_reunification.csv`` (f431666efbf3…)
     - 4
     - 20
     - tight
     - `mvbbsc_germany <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/mvbbsc_germany.py>`__

.. _val-microsynth:

MicroSynth
----------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - R microsynth (config A: match.out=trajectory)
     - —
     - 56
     - 1e+02
     - documented — see notes
     - `microsynth_baltimore <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/microsynth_baltimore.py>`__
   * - R package microsynth (via Rscript)
     - —
     - 6
     - 0.097
     - tight
     - `microsynth_seattle <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/microsynth_seattle.py>`__

.. _val-nsc:

NSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Tian (2023) NSC.R (vendored, live run, captured), a*=0.3, b*=0.7
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 23
     - 1.9
     - close
     - `nsc_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/nsc_prop99.py>`__

.. _val-orthsc:

ORTHSC
------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Fry GMM-SCE.R GMMSC() (R, live run, captured)
     - ``carbontax_fullsample_data.dta.txt`` (0df075d00fcc…)
     - 15
     - 0.037
     - close
     - `gmmsce_carbontax <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/gmmsce_carbontax.py>`__
   * - Fry OrthogonalizedSyntheticControl (R, live run, captured)
     - ``carbontax_fullsample_data.dta.txt`` (0df075d00fcc…)
     - 5
     - 0
     - exact — matches to display precision
     - `orthsc_carbontax <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/orthsc_carbontax.py>`__

.. _val-pangeo:

PANGEO
------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - dynamic programming over subsets (12 cities); scipy.optimize.milp (HiGHS) at mip_rel_gap=0 on every group scored by the case
     - —
     - 8
     - 2.1e+06
     - close
     - `pangeo_certificate <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_certificate.py>`__

.. _val-pda:

PDA
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Authors' Fun/L2relax.R (ishwang1/L2relax-PDA), per UK firm, reproduced via cvxpy/ECOS, live run captured
     - ``brexit_long.parquet`` (1e5997075c1e…)
     - 4
     - 1e-06
     - exact — matches to display precision
     - `pda_brexit <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pda_brexit.py>`__
   * - R package pampe (pampe(), live run, captured)
     - ``HongKong.csv`` (ad5b35ff563a…)
     - 6
     - 3.6e-05
     - exact — matches to display precision
     - `pda_hcw_hongkong <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pda_hcw_hongkong.py>`__
   * - Authors' Fun/L2relax.R (ishwang1/L2relax-PDA) reproduced via cvxpy/ECOS, live run captured
     - ``HongKong.csv`` (ad5b35ff563a…)
     - 24
     - 0
     - exact — matches to display precision
     - `pda_hongkong <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pda_hongkong.py>`__
   * - Shi & Huang fsPDA application script (zhentaoshi/fsPDA, live run, captured)
     - ``china_watches_long.csv`` (1ce8146af9a9…)
     - 4
     - 0.056
     - close
     - `pda_luxurywatch <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pda_luxurywatch.py>`__
   * - Authors' Fun/L2relax.R (ishwang1/L2relax-PDA) reproduced via cvxpy/ECOS, live run captured
     - ``china_ppi_long.csv`` (cc4cda27e17b…)
     - 64
     - 1e-06
     - exact — matches to display precision
     - `pda_ppi <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pda_ppi.py>`__

.. _val-ppscm:

PPSCM
-----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - R augsynth::multisynth (live run, captured)
     - ``Teachingaugsynth.scv`` (59573a2dd46f…)
     - 49
     - 0.0022
     - tight
     - `ppscm_paglayan <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ppscm_paglayan.py>`__
   * - Ronczewski (2026) replication package, Results/csv/
     - —
     - 14
     - 3
     - documented — see notes
     - `ronczewski_cannabis <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ronczewski_cannabis.py>`__

.. _val-propsc:

PROPSC
------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - R package propsdid (via Rscript)
     - —
     - 6
     - 0
     - exact — matches to display precision
     - `propsc_spain <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/propsc_spain.py>`__

.. _val-proximal:

PROXIMAL
--------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - R gmm (authors' analysis.Rmd, commit 3bcb5ec, reltol=1e-13)
     - —
     - 4
     - 41
     - tight
     - `dr_proximal_brazil <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/dr_proximal_brazil.py>`__
   * - KenLi93/proximal_sc_manuscript NC_nocov + NC_nocov_gmm (over-identified, Newey-West q=10), live run, captured
     - ``scpi_germany.csv`` (10b150fbcc2c…)
     - 11
     - 1e-06
     - exact — matches to display precision
     - `proximal_germany_oid <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/proximal_germany_oid.py>`__
   * - authors' proximal code (freshtaste/proximal, cloned)
     - —
     - 3
     - 0.014
     - tight
     - `proximal_panic1907 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/proximal_panic1907.py>`__

.. _val-rescm:

RESCM
-----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - scmrelax L2RelaxationCV (Liao-Shi-Zheng; github.com/metricshilab/scmrelax = github.com/YapengZheng/Relaxed_SC; MOSEK->CLARABEL; live run, captured)
     - ``balanced_gdp.csv`` (26fee37d55d9…)
     - 6
     - 0.0013
     - tight
     - `rescm_balanced_gdp <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/rescm_balanced_gdp.py>`__
   * - scmrelax L2RelaxationCV (Liao-Shi-Zheng; github.com/metricshilab/scmrelax = github.com/YapengZheng/Relaxed_SC; MOSEK->CLARABEL; live run, captured)
     - —
     - 10
     - 0.00036
     - tight
     - `rescm_relax_ref <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/rescm_relax_ref.py>`__

.. _val-rolldid:

ROLLDID
-------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - lwdid.lwdid (Lee & Wooldridge DiD, live run, captured): prop99 common-timing (d, post, vce=None); castle staggered (gvar, control_group='never_treated', aggregate='overall', vce=None/hc3)
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 9
     - 0
     - exact — matches to display precision
     - `rolldid_lw <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/rolldid_lw.py>`__

.. _val-rrsc:

RRSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - reference R implementation of both RRSC regimes (fa.em + Huber-IRLS; stats::factanal + robustbase::ltsReg + Donoho-Johnstone selection), run LIVE via Rscript
     - —
     - 8
     - 0
     - exact — matches to display precision
     - `rrsc_reference <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/rrsc_reference.py>`__

.. _val-sbc:

SBC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - authors' Germany.R (lsq detrend + trend_predict + Synth::synth ipop), live run, captured
     - ``german_reunification.csv`` (f431666efbf3…)
     - 15
     - 3.3e+04
     - documented — see notes
     - `sbc_germany <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/sbc_germany.py>`__
   * - authors' SBC_HK.R (lsq detrend + trend_predict + Synth::synth ipop), live run, captured
     - ``hong_kong_handover.csv`` (4f3fea9b93ba…)
     - 11
     - 1e+06
     - close
     - `sbc_hongkong <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/sbc_hongkong.py>`__

Notes (sbc_germany): The deviation is the reference solver's, and it is in one place: the cyclical weight solve. The detrending and trend-forecast rows agree to 1.7e-14 of each series' scale (R's lm QR against numpy's lstsq). On the weight solve the program is strictly convex with a unique optimum, mlsynth attains it -- certified to 1.4e-6 by the convexity of the objective, and a cyclical sum of squares 2.6% lower than the authors' Synth::synth ipop reaches at any tolerance -- so the ATT and weight rows differ because the reference does not converge to the optimum. See docs/replications/sbc.rst.

Notes (sbc_hongkong): Same shape as the German panel. The detrending rows agree to 2.6e-14 of each series' scale; the ATT, objective and weight rows differ because the authors' Synth::synth ipop converges to a point about 6% worse in cyclical SSE on the identical strictly-convex program, where mlsynth attains the optimum (certified to 9.8e-8). See docs/replications/sbc.rst.

.. _val-scd:

SCD
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - base-R SCD (point estimator + corrected RC variance + in_C projection QP), reproduced on public CPS microdata
     - ``cps_lawa_arizona.parquet`` (87a228da0307…)
     - 5
     - 0
     - exact — matches to display precision
     - `scd_cps <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/scd_cps.py>`__

.. _val-scmo:

SCMO
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Tian-Lee-Panchenko COVID_analysis.R (fn_W solve.QP, live run, captured)
     - ``covid_panel.csv`` (505cae38fc0c…)
     - 18
     - 0
     - exact — matches to display precision
     - `scmo_covid_sweden <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/scmo_covid_sweden.py>`__
   * - Tian-Lee-Panchenko Germany.R (fn_W solve.QP, live run, captured)
     - ``repgermany.csv`` (61a624e307e6…)
     - 6
     - 0.011
     - tight
     - `scmo_germany <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/scmo_germany.py>`__

.. _val-scul:

SCUL
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - authors' SCUL() (R, via Rscript + glmnet)
     - —
     - 3
     - 0.14
     - tight
     - `scul_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/scul_prop99.py>`__

.. _val-sdid:

SDID
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - `synth-inference/synthdid R (synthdid_estimate) <https://github.com/synth-inference/synthdid>`__
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 1
     - 0.0016
     - tight
     - `sdid_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/sdid_prop99.py>`__

.. _val-si:

SI
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - authors' SI code (INFORMS opre.2025.1590.cd), vendored benchmarks/reference/synth_iv_OR25
     - —
     - 20
     - 0
     - exact — matches to display precision
     - `si_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/si_prop99.py>`__

.. _val-snn:

SNN
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - deshen24/syntheticNN (live run, captured), SyntheticNearestNeighbors(n_neighbors=1)
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 14
     - 0
     - exact — matches to display precision
     - `snn_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/snn_prop99.py>`__

.. _val-spillsynth:

SPILLSYNTH
----------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - Melnychuk-Andrii/Spillover-SCM inclusive SCM (scm_weights / runInclusiveSCM). The first four rows solve the same program to the simplex; the rows marked 'reference as shipped' are the authors' ipop output, whose weights sum to 0.9666 and 1.1933
     - —
     - 10
     - 3.7e+02
     - documented — see notes
     - `spillsynth_iscm_xval <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spillsynth_iscm_xval.py>`__
   * - jcao0/synthetic-control-spillover MATLAB spillover.csv (CA row)
     - —
     - 13
     - 5.7e-05
     - exact — matches to display precision
     - `spillsynth_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spillsynth_prop99.py>`__
   * - Mendez tutorial Rcpp sc_spillover (cmg777)
     - ``california_panel.csv`` (9d6a73e21f1a…)
     - 4
     - 3.4
     - documented — see notes
     - `spillsynth_prop99_sar <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spillsynth_prop99_sar.py>`__
   * - Sakaguchi-Tagawa RcppArmadillo sc_spillover (method=sar, live run on the nonproprietary panel, captured)
     - ``sudan_panel.csv`` (722471a42b6c…)
     - 5
     - 0.41
     - close
     - `spillsynth_sudan <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spillsynth_sudan.py>`__

.. _val-spsc:

SPSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - `qkrcks0218/SPSC R (single-proxy synthetic control) <https://github.com/qkrcks0218/SPSC>`__
     - —
     - 4
     - 0
     - exact — matches to display precision
     - `spsc_panic <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spsc_panic.py>`__
   * - `qkrcks0218/SPSC R (single-proxy synthetic control) <https://github.com/qkrcks0218/SPSC>`__
     - —
     - 31
     - 0.0007
     - exact — matches to display precision
     - `spsc_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spsc_prop99.py>`__

.. _val-ssc:

SSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - jcao0/staggered_synthetic_control (committed results_ssc.csv / Table1_eigenvalue.csv)
     - —
     - 364
     - 0.001
     - tight
     - `ssc_guanajuato <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ssc_guanajuato.py>`__

.. _val-spsydid:

SpSyDiD
-------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - authors' functions_ssdid fit_unit_weights / fit_time_weights under the canonical SDID convention (1/T_post post weights, 1/N_sp affected weights)
     - —
     - 2
     - 0
     - exact — matches to display precision
     - `spsydid_lawa_diff <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spsydid_lawa_diff.py>`__
   * - authors' SDID weight functions (serenini/spatial_SDID functions_ssdid) + the notebook's spatial WLS, via benchmarks.reference.spsydid_ref
     - —
     - 20
     - 0.094
     - close
     - `spsydid_state_mc <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/spsydid_state_mc.py>`__

.. _val-tasc:

TASC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - srho1/tasc TimeAwareSC (live run, captured; em_pre, naive init, set_seed(1))
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 15
     - 25
     - documented — see notes
     - `tasc_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/tasc_prop99.py>`__

.. _val-tssc:

TSSC
----

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - authors' _aux.R :: synth_control_est_demean (quadprog QP, live via Rscript)
     - ``basque_data.csv`` (54dfc49971c9…)
     - 6
     - 0.0004
     - tight
     - `ferman_demeaned_basque <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ferman_demeaned_basque.py>`__

Notes (ferman_demeaned_basque): MSCa (TSSC's simplex+intercept variant) IS Ferman-Pinto's demeaned SC. Treatment 1975 is the identified regime (20 pre-periods > 16 donors); at 1970 (C>n) the demeaned-SC weights are non-unique and the two implementations legitimately diverge -- see docs.

.. _val-vanillasc:

VanillaSC
---------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - R package augsynth (live run, Kansas study)
     - ``kansas_ascm.csv`` (b026c651760c…)
     - 8
     - 0.0091
     - tight
     - `ascm_kansas <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ascm_kansas.py>`__
   * - augsynth 0.2.0 (R, commit 7a90ea48)
     - ``smoking_data.csv`` (a13dd4d5d6e4…)
     - 10
     - 0.0085
     - exact — matches to display precision
     - `ascm_mixtape <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ascm_mixtape.py>`__
   * - R package scinference (conformal, live run, captured), cross-checked against the JASA supplement's own functions
     - ``logfemrate.txt`` (fcdf30c41522…)
     - 17
     - 0.0002
     - tight
     - `cwz_conformal <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/cwz_conformal.py>`__
   * - R package scinference (conformal) driven by the authors' own simulation design
     - —
     - 14
     - 0.02
     - tight
     - `cwz_conformal_mc <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/cwz_conformal_mc.py>`__
   * - `R package scinference (sc.cf t-test, live run, captured) <https://github.com/kwuthrich/scinference>`__
     - ``carbontax_data.dta`` (815787c1e448…)
     - 3
     - 0
     - exact — matches to display precision
     - `cwz_ttest <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/cwz_ttest.py>`__
   * - R package scinference (ttest) driven by the authors' own calibrated simulation design
     - ``carbontax_data.dta`` (815787c1e448…)
     - 21
     - 0.073
     - close
     - `cwz_ttest_mc <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/cwz_ttest_mc.py>`__
   * - Ferman (2021) JASA Table 1 (SC columns 1-4, OLS se col 5-8)
     - —
     - 12
     - 0.24
     - close
     - `ferman_manyperiods <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ferman_manyperiods.py>`__
   * - authors' _aux.R synth_control_est + synth_control_est_demean (quadprog QPs, live via Rscript)
     - —
     - 12
     - 0.0003
     - tight
     - `ferman_pinto_mc <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ferman_pinto_mc.py>`__
   * - mharoruiz/ibex R replication (01_functions/sc.R: limSolve::lsei simplex SC; scinference)
     - ``ibex_day_ahead_price.csv`` (18c69704e7ee…)
     - 6
     - 0
     - exact — matches to display precision
     - `ibex_dap <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ibex_dap.py>`__
   * - Malo et al. scm.corner (SCM-Debug, live run, captured)
     - ``basque_mscmt.csv`` (3aca35dc9b55…)
     - 3
     - 0.00048
     - tight
     - `malo_basque <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/malo_basque.py>`__
   * - Malo et al. scm.corner (SCM-Debug, live run, captured)
     - ``augmented_cali_long.csv`` (974ae6ad6ab7…)
     - 6
     - 0.0048
     - tight
     - `malo_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/malo_prop99.py>`__
   * - R package MSCMT (live run, captured)
     - ``basque_mscmt.csv`` (3aca35dc9b55…)
     - 4
     - 4e-05
     - exact — matches to display precision
     - `mscmt_basque <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/mscmt_basque.py>`__
   * - authors' wsoll1 (R, via Rscript + LowRankQP)
     - —
     - 3
     - 0.00098
     - exact — matches to display precision
     - `pensynth_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pensynth_prop99.py>`__
   * - scpi_pkg scdata(cointegrated_data=True)+scpi CI_all_gaussian
     - ``scpi_germany.csv`` (10b150fbcc2c…)
     - 13
     - 0.11
     - close
     - `scpi_germany_pi <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/scpi_germany_pi.py>`__
   * - `Python package scpi_pkg <https://pypi.org/project/scpi-pkg/>`__
     - —
     - 15
     - 4.3e-05
     - exact — matches to display precision
     - `scpi_staggered <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/scpi_staggered.py>`__
   * - authors' replication: SyntheticControlMethods (Synth, pen='auto' + covariates)
     - ``secession_autonomy.csv`` (b3509727778e…)
     - 4
     - 4.1
     - documented — see notes
     - `secession_scm <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/secession_scm.py>`__
   * - R Synth (j-hai/Synth, synth + synth_inference)
     - —
     - 9
     - 0.26
     - close
     - `synth_jhai_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/synth_jhai_prop99.py>`__
   * - `R package Synth::synth <https://CRAN.R-project.org/package=Synth>`__
     - ``california_panel.csv`` (9d6a73e21f1a…)
     - 8
     - 0.02
     - tight
     - `synth_prop99 <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/synth_prop99.py>`__
   * - Andersson (2019) AEJ:EP 11(4), Section III reported values
     - ``carbontax_data.dta`` (815787c1e448…)
     - 4
     - 0.028
     - close
     - `vanillasc_carbontax <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/vanillasc_carbontax.py>`__
   * - lychemon/synth-AS-replication run_all.py (live run, captured)
     - ``abadie_shang_smoking.csv`` (d1b537fc9b69…)
     - 115
     - 2.3e-05
     - exact — matches to display precision
     - `vanillasc_exact <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/vanillasc_exact.py>`__
   * - Synth (uniform custom.v) + tidysynth (ADH spec)
     - —
     - 7
     - 3.6
     - close
     - `vanillasc_xval_references <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/vanillasc_xval_references.py>`__

.. _val-mlsynth-utils-inferutils-rae:

mlsynth.utils.inferutils.rae
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 28 8 12 14 16

   * - Reference
     - Dataset
     - #
     - max \|Δ\|
     - Verdict
     - Case
   * - the authors' RAE.R (JPE replication package), live run
     - —
     - 12
     - 0
     - exact — matches to display precision
     - `cwz_rae <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/cwz_rae.py>`__

Pending capture
---------------

These cross-validation cases are wired up but their reference had
not been captured when this page was last generated; the daily
action records them once its toolchain provisions.

.. list-table::
   :header-rows: 1
   :widths: 30 50

   * - Case
     - Reference
   * - `brazil_vaccine_scm_vs_proximal <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/brazil_vaccine_scm_vs_proximal.py>`__
     - —
   * - `geox_augsynth_geolift_timing <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/geox_augsynth_geolift_timing.py>`__
     - —
   * - `lto_refined_placebo <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/lto_refined_placebo.py>`__
     - independent reproduction of tsudijon/LeaveTwoOutSCI LTO pair loop (outcome-only SC via LowRankQP), all three empirical applications
   * - `marex_exact_bruteforce <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/marex_exact_bruteforce.py>`__
     - benchmarks/reference/marex_exact_bruteforce/reference.R: independent enumeration of every treated set, each fixed-set program solved by quadprog::solve.QP
   * - `marex_scdesign_sim <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/marex_scdesign_sim.py>`__
     - jinglongzhao2/SCDesign (live run: Section 5 generation block + Synthetic_Experiment_Cardinality_Constraint on the open quadprog backend)
   * - `pangeo_trimmed_match_estimator <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_trimmed_match_estimator.py>`__
     - —
   * - `pangeo_trimmed_match_pairs <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_trimmed_match_pairs.py>`__
     - —
   * - `pangeo_vs_tmd <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_vs_tmd.py>`__
     - —
   * - `ppscm_cs_real_panels <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/ppscm_cs_real_panels.py>`__
     - —
   * - `sl_tennessee <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/sl_tennessee.py>`__
     - R, glmnet 4.1-8; experts and weighting transcribed from the authors' libraries/library.R (generate_experts, Exp_algorithm), with the two corrections of issue #651 marked in the script

