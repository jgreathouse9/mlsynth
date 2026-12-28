.. _replication-pangeo-power:

PANGEO power — the minimum detectable return on spend
=====================================================

:Estimator: :doc:`../pangeo` -- :class:`mlsynth.PANGEO` (``compute_power=True``
   with ``power_budget``), the power analysis of "Power and the minimum
   detectable effect"
:Source: Chen, A., Doudchenko, N., Jiang, S., Stein, C. & Ying, B. (2023).
   "Supergeo Design: Generalized Matching for Geographic Experiments."
   arXiv:2301.12044v1, section 2, eq. (3), p. 8. Data and the reference power
   analysis: `google/trimmed_match <https://github.com/google/trimmed_match>`_
   at commit ``0be855234ee3a589eaddc8b945e2a0d924ad8791``.
:Replication type: design calibration on public data (Path C): the closed form
   against the exact spread over the design's own coin flips, with
   google/trimmed_match's power analysis recorded beside it on the same pairs.
:Status: verified -- the closed form's algebra to 9e-15; the predicted spread
   within a factor of 1.23 of the realized one, pooled over fifteen windows.
:Benchmark: ``benchmarks/cases/pangeo_power.py``
   (`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_power.py>`__).

Why this case exists
--------------------

An advertiser running a geo experiment wants to know, before the test, how
small a return on its spend the test could detect. The incremental return on
ad spend (iROAS) :math:`\theta` is the extra outcome per unit of extra spend.
PANGEO designs pairs of geos, flips a fair coin per pair to choose which half
is treated, and reports the return as a ratio: the pairs' weighted
difference-in-differences contrast of the outcome over their weighted contrast
of spend, :math:`\widehat\theta = A / C`. With ``power_budget`` it states each
minimum detectable effect (MDE) as a minimum detectable iROAS,
``MDEPoint.mde_iroas``.

The supergeo paper gives the closed form behind that number. If every geo
returns :math:`\theta`, a budget :math:`B` spent over :math:`X` periods makes
the spend contrast :math:`C = B g / X`, a constant of the frozen design
(:math:`g` is ``spend_per_budget``), and the estimate's error is

.. math::

   \widehat\theta - \theta = \frac{\sum_k w_k d_k}{C},

with :math:`d_k` pair :math:`k`'s outcome contrast without treatment and
:math:`w_k` its weight. The coins only flip the signs of the :math:`d_k`, so
over the randomization the error's spread is

.. math::

   \frac{\sqrt{\sum_k w_k^2 d_k^2}}{C},

the paper's :math:`\operatorname{Var}(\widehat\theta) = \sum_k D_k^2 / B^2`
(eq. (3), under a common return and a fixed budget, its Assumptions 1 to 3) in
PANGEO's units. Before the test the :math:`d_k` are unknown, so the power
analysis predicts the spread from each pair's held-out residuals of plain
difference-in-differences, the ratio's own contrast, corrected for serial
correlation, and the minimum detectable iROAS is that predicted
spread times the multiplier of the sign-flip test PANGEO reports
(``MDEPoint.ratio_multiplier``). At the default level and with more than six
pairs that multiplier is :math:`t_{K-1,1-\alpha/2} + t_{K-1,1-\beta}`, quantiles
of the t distribution with :math:`K-1` degrees of freedom for :math:`K` pairs:
2.83 with this case's 87 pairs at the default power of 0.80. This case checks
the identity and how close the prediction lands to the spread the test then
has.

Data and design
---------------

The data are google/trimmed_match's ``example_data_for_design.csv`` (Apache
2.0): 174 geos over the 364 days of 2020, read from the pinned clone and summed
to 52 weeks. PANGEO designs pairs (``max_supergeo_size=1``, 87 pairs, equal
weights) on the weeks before a cut-off; the four weeks after it are the test
window. The cut-off at week 48 makes the test window 2020-12-02 to 2020-12-29,
the evaluation window of the package's design colab, and the budget is the
colab's 300000.

The algebra
-----------

On the colab's window, for coin seeds 0 to 7, the case gives the treated geos
the budget evenly and moves their outcome by :math:`\theta = 2` times the
change: seeds 0 to 3 are a heavy-up (spend rising from 0), seeds 4 to 7 a
go-dark (spend falling to 0 from the same level everywhere). PANGEO is fitted
with ``post_col`` and ``spend_col`` on that panel, and the case asserts that
the design did not move with the post rows. Two identities are then checked
through the library, against :math:`d_k` computed by the case from the
untreated panel:

=================================================================  ==========  =========
Identity                                                           Worst seed  Tolerance
=================================================================  ==========  =========
reported spend contrast against :math:`B g / X`, relative          2.6e-16     1e-9
iROAS error against :math:`\sum_k w_k d_k / C`, over the spread    8.5e-15     1e-9
=================================================================  ==========  =========

The first says the budget reaches the ratio's denominator as the power
analysis assumes; the second, that the reported return's error is the pairs'
untreated contrasts over that denominator, which is what eq. (3) takes the
variance of.

The calibration
---------------

For cut-offs at weeks 20, 22, ..., 48, PANGEO is refitted on the weeks before
each, and its predicted spread (``mde_iroas`` over ``ratio_multiplier``) is set
against the exact spread over the coins on the next four weeks,
:math:`\sqrt{\sum_k w_k^2 d_k^2} / C`. The budget is 300000 throughout, so both
spreads are in iROAS units.

======  =========  =======  =====
Cut     Predicted  Exact    Ratio
======  =========  =======  =====
20      0.969      0.968    1.00
22      0.860      1.202    1.40
24      0.990      1.426    1.44
26      1.114      1.601    1.44
28      1.690      1.769    1.05
30      1.884      1.927    1.02
32      1.883      1.659    0.88
34      1.478      1.012    0.68
36      1.568      1.438    0.92
38      0.367      1.674    4.56
40      0.452      2.309    5.11
42      1.051      2.145    2.04
44      1.471      2.041    1.39
46      1.743      1.975    1.13
48      2.036      1.877    0.92
======  =========  =======  =====

The ratio is exact over predicted. Pooled over the fifteen windows (root mean
square of each) it is 1.226, and the median is 1.133. The prediction
understates the realized spread by about a fifth on this panel, and the case
checks that the pooled ratio lies in :math:`[2/3, 3/2]`.

Single windows scatter from 0.68 to 5.1. A window's spread rests on a few
pairs: on the colab's window three of the 87 pairs carry 99.4% of
:math:`\sum_k d_k^2`, and one carries 67%. When one such pair's gap opens in a
test window after a quiet estimation window, no prediction from that
estimation window can see it.

The band has power to fail. Without the serial-correlation correction (the
predicted variance computed as if the periods were independent) the pooled
ratio is 2.32, outside it. Reading the budget as a per-period amount instead
of a total over the :math:`X = 4` periods would move every ratio by a factor
of 4.

The prediction is the same whatever ``att_augment`` and ``att_trend`` set for
the ATT, because the ratio's contrast is plain difference-in-differences under
every setting. The first version of this case found the power analysis taking
the ATT model's noise instead (augmented difference-in-differences with a
trend, the default when it was written): pooled 1.296 against the 1.226 above, with the two
models' predictions for a single window apart by up to a factor of 2.5. The
largest gaps are at cut-offs 38 and 40, where the ATT model predicted 0.902
and 0.924 against 0.367 and 0.452 above, and the realized spreads are 1.674
and 2.309. On those two windows the ATT model's prediction lands nearer the
realized spread. The ratio's own noise is the right one because it is the
noise of the contrast in the ratio's numerator, and pooled over the fifteen
windows it lands nearer. The power analysis now takes each pair's plain residual
(``SupergeoPair.ratio_resid``) and their own serial correlation
(``PangeoPower.ratio_serial_correlation``).

Beside google/trimmed_match's power analysis
--------------------------------------------

google/trimmed_match plans a test with ``report_candidate_designs``, which runs
``MatchedPairsRMSE``: per simulation a fair coin per pair (seed :math:`i`,
``uniform(-1, 1) > 0``), the treated geos' spend changed in proportion to their
evaluation-window spend so that the expected total change is the budget, and
the Trimmed Match estimate on the evaluation window's levels. Its minimum
detectable iROAS is the RMSE over the simulations times
``CalculateMinDetectableIroas(0.10, 0.80)``'s multiplier,
:math:`z_{0.90} + z_{0.80} = 2.123`. The case runs it live and unmodified in its
own environment (``benchmarks/reference/trimmed_match/power.py``), go-dark and
heavy-up, at the colab's two budgets, a hypothesized iROAS of 0 and 200
simulations, on PANGEO's 87 pairs from the week-48 cut-off and on the package's
own example pairs (67, those not marked ``Filtered``).

These numbers are recorded, not checked: the two power analyses describe
different estimators, so no tolerance applies. Spreads are compared, not
minimum detectable values, which removes the two multipliers. PANGEO's
columns are its spreads at that budget, and "TM on DiD" is Trimmed Match
applied to PANGEO's difference-in-differences contrasts over the reference's
200 coins, at the reference's maximum trim rate of 0.10 and equal spend per
pair. Go-dark and heavy-up agree to 1% in every row, so one is shown
(go-dark).

=========  ======  =====  =========  ===========  ========  =======  =========  ======
Pairing    Budget  Pairs  Reference  Reference    Eq. (3),  PANGEO   PANGEO     TM on
                          trimmed    untrimmed    levels    exact    predicted  DiD
=========  ======  =====  =========  ===========  ========  =======  =========  ======
PANGEO     300000  87     0.135      2.209        2.193     1.877    2.036      0.128
PANGEO     125000  87     0.325      5.301        5.263     4.505    4.886      0.307
example    300000  67     0.092      0.422        0.416
example    125000  67     0.221      1.013        0.998
=========  ======  =====  =========  ===========  ========  =======  =========  ======

Three things account for the table.

1. The closed form is right for the estimator it describes. Eq. (3) on the
   evaluation window's levels, :math:`\sqrt{\sum_k D_k^2} / B` with
   :math:`D_k` the level difference between pair :math:`k`'s geos, matches
   the reference's untrimmed RMSE to 1.5% on both pairings, the Monte Carlo
   error of 200 draws. With no trimming the reference's estimate is the total
   response contrast over the total spend change, which is the budget, so its
   spread is eq. (3).
2. PANGEO's contrast removes part of each pair's gap. Its exact spread, 1.877,
   is 0.86 of eq. (3) on levels, 2.193: the difference-in-differences
   contrast subtracts each pair's gap before the test, and what is left is
   the change in that gap. The predicted 2.036 sits between them.
3. Trimming is the gap between the two packages' numbers, a factor of 16. On
   PANGEO's pairs the reference's trimmed RMSE is 0.135 against an untrimmed
   2.209: three pairs carry 99.5% of :math:`\sum_k D_k^2`, and Trimmed Match
   removes them from the estimate. Applied to PANGEO's own contrasts, Trimmed
   Match gives 0.128, within 6% of the reference's 0.135 on levels. On the
   package's example pairs, which exclude geos marked ``Filtered``, the
   factor is 4.6 (0.092 against 0.422).

PANGEO's minimum detectable iROAS is the planning number for its ratio
estimator. On a panel whose pair contrasts are heavy-tailed, as this one is,
the Trimmed Match analysis (``trimmed_match=True``) can detect returns an order
of magnitude smaller than that number says, and its power has no closed form:
the trim depends on the draw. Planning for it needs simulation over the coins,
which is what the reference does, and what ``power_simulations`` runs inside
PANGEO (:doc:`../pangeo`, Trimmed Match power by simulation).

Reproducing
-----------

.. code-block:: bash

   python benchmarks/run_benchmarks.py --case pangeo_power

The pass/fail part needs only the pinned clone of google/trimmed_match, which
the case fetches with git (it skips without git or network). The recorded
table needs the reference environment:

.. code-block:: bash

   bash benchmarks/reference/trimmed_match/install.sh python3.11
   python benchmarks/cases/pangeo_power.py

The second command prints every row as JSON, including the reference's
standard deviation, bias, trim rate and experiment spend, the rows at the
maximum trim rate of 0.10 and with no trimming, and the provenance of the
reference run (commit, Python 3.11.18, numpy 1.26.4, pandas 1.5.3). Without
the environment it skips.
