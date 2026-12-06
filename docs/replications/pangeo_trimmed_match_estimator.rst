.. _replication-pangeo-trimmed-match-estimator:

PANGEO Trimmed Match — the estimator against google/trimmed_match
==================================================================

:Estimator: :doc:`../pangeo` -- :class:`mlsynth.PANGEO` (``trimmed_match=True``), through
   :func:`mlsynth.utils.pangeo_helpers.trimmed_match.fit_trimmed_match`
:Source: Chen, A. & Au, T. C. (2022). "Robust causal inference for
   incremental return on ad spend with randomized paired geo experiments."
   *Annals of Applied Statistics* 16(1), 1-20. Reference code:
   `google/trimmed_match <https://github.com/google/trimmed_match>`_ at commit
   ``0be855234ee3a589eaddc8b945e2a0d924ad8791``.
:Replication type: cross-validation against the package's own estimator, run
   live and unmodified in its own environment, its C++ core compiled and its own
   test suite passing there.
:Status: verified -- the same trim rate, trimmed pairs and trim-rate grid on all
   ten cases; estimates and intervals to 4e-11 relative.
:Benchmark: ``benchmarks/cases/pangeo_trimmed_match_estimator.py``
   (`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_trimmed_match_estimator.py>`__).

Why this case exists
--------------------

A paired geo experiment randomises treatment within each pair of geos. For pair
:math:`i` the analysis takes the treatment-minus-control difference in response,
:math:`Y_i`, and in ad spend, :math:`X_i`, over the test period. The incremental
return on ad spend (iROAS) :math:`\theta` is the extra response per unit of extra
spend. Trimmed Match estimates it from the residuals
:math:`\varepsilon_i(\theta) = Y_i - \theta X_i`: it trims the :math:`m` pairs
with the smallest residuals and the :math:`m` with the largest, and solves for the
:math:`\theta` at which the mean of the rest is zero. Trimming protects the
estimate from a pair whose geos diverged for reasons unrelated to the ads. The
trim rate :math:`\lambda = m / n` is chosen from the data, and the confidence
interval inverts a studentized trimmed mean.

PANGEO reports this estimator beside its ratio estimator when
``trimmed_match=True``. The core takes the per-pair differences alone, and
``rule="reference"`` applies the reference implementation's rules where they
differ from the paper's: its grid of trim rates (capped at 0.30), its choice of
the smallest rate whose standard error is within a factor
:math:`1 + 0.25 / \sqrt{n}` of the least, its normal quantile for the interval, and its
fallback when an interval is unbounded or extremely wide. Under that rule the two
implementations must give the same answer, and this case checks that they do on
the package's own data.

Cases
-----

Each case gives both implementations the same per-pair differences, formed by
the reference's own code (``benchmarks/reference/trimmed_match/estimate.py``).

- ``readme``: the README's example, five pairs, confidence 0.80. The README
  prints ``iroas=1.60, ci=(1.52, 1.66)``.
- ``post_test``, ``post_cooldown``: ``example_data_for_post_analysis.csv``
  (57 pairs) through the post-analysis colab's own steps
  (``check_input_data``, the colab's windows, ``prepare_data_for_post_analysis``,
  ``calculate_experiment_results``) at its defaults: confidence 0.80, maximum
  trim rate 0.25, the trim rate chosen from the data. The test period is
  2020-11-04 to 2020-12-01 and the cooldown runs to 2020-12-16.
- ``post_test_trim10``: the test period at a fixed trim rate of 0.10 and
  confidence 0.90.
- ``post_test_max40``: the test period with the maximum trim rate at 0.40,
  past the C++ core's own cap of 0.30.
- ``sim_0`` to ``sim_4``: ``simulation_script.py`` at seeds 0 to 4 (100 geos,
  2020-01-01 to 2020-06-30), its post-analysis dataset with the last 28 days as
  the test period, at the colab's defaults. The script injects no effect, so
  these are A/A tests whose spend differences are near zero; the estimates
  range from -242 to 162, the inputs on which the choice of trim rate and the
  interval are least stable.

Results
-------

The estimate and interval are the reference's; mlsynth's agree to the relative
error in the last column (the larger of the estimate's error over
:math:`\max(|\hat\theta|, \mathrm{se})` and an interval end's error over the
interval's width).

=================  =====  ===  ======  =========  =======================  ========
Case               Pairs  m    Rate    Estimate   Interval                 Rel. err
=================  =====  ===  ======  =========  =======================  ========
readme             5      1    0.2000  1.6        (1.51945, 1.65742)       3.7e-11
post_test          57     12   0.2105  0.180412   (0.0527325, 0.312420)    1.0e-15
post_cooldown      57     1    0.0175  0.0831174  (-0.115301, 0.265946)    1.5e-16
post_test_trim10   57     6    0.1000  0.176273   (-0.0210647, 0.344353)   3.0e-16
post_test_max40    57     17   0.2982  0.167916   (0.0311421, 0.272595)    4.6e-16
sim_0              50     11   0.2200  7.87621    (-15.2775, 31.0299)      0
sim_1              50     12   0.2400  39.6519    (-6.42014, 85.7240)      0
sim_2              50     2    0.0400  -242.352   (-2742.38, 2257.67)      0
sim_3              50     6    0.1200  162.148    (-39.0568, 363.352)      0
sim_4              50     0    0.0000  116.404    (-309.572, 171.579)      7.7e-16
=================  =====  ===  ======  =========  =======================  ========

On every case the chosen trim rate, the set of trimmed pairs and every rate on
the grid the choice is made from are the same, and each grid rate's estimate and
standard error agree to 3e-11 relative. The README example's spends contain a
tie (two pairs with a spend difference of 5), which the reference breaks by
adding :math:`2^{-40}` times a fixed pattern to the data; mlsynth resolves ties
exactly, so the two differ by that perturbation's effect, 4e-11. At a maximum
trim rate of 0.40 the reference chooses 17/57, the last rate under its cap of
0.30, and so does mlsynth.

The case was checked for power by perturbing ``rule="reference"``'s constants
one at a time: a standard-error slack of 0, a cap of 0.25 or 0.35, a fallback
multiplier of 2 and an extreme-width threshold of :math:`10^{12}` each fail it.

The reference environment
-------------------------

The environment is the one :doc:`pangeo_trimmed_match` builds:
``install.sh`` clones the package at the pinned commit, makes a Python 3.11
virtual environment with versions of the package's era (numpy 1.26.4, pandas
1.5.3, scipy 1.11.4), compiles the C++ core with the system C++ compiler and two
stand-in headers in place of its Bazel build, and runs the package's own test
suite there (156 tests pass). The estimator here is the compiled core, called
through the package's Python wrapper ``TrimmedMatch(...).Report(...)``.

Reproducing
-----------

.. code-block:: bash

   bash benchmarks/reference/trimmed_match/install.sh python3.11
   python benchmarks/run_benchmarks.py --case pangeo_trimmed_match_estimator

Without the environment the case skips.
