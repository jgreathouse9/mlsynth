.. _replication-pangeo-vs-tmd:

PANGEO against Trimmed Match Design — held-out error at one budget
==================================================================

:Estimator: :doc:`../pangeo` -- :class:`mlsynth.PANGEO`, pairs
   (``max_supergeo_size=1``) and supergeos of one or two geos a half
   (``max_supergeo_size=2``, by the certified search)
:Source: Chen, A., Longfils, M. & Remy, N. "Trimmed Match Design for
   randomized paired geo experiments."
   `arXiv:2105.07060 <https://arxiv.org/abs/2105.07060>`_. Chen, A. & Au,
   T. C. (2022). "Robust causal inference for incremental return on ad spend
   with randomized paired geo experiments." *Annals of Applied Statistics*
   16(1), 1-20. Chen, A., Doudchenko, N., Jiang, S., Stein, C. & Ying, B.
   (2023). "Supergeo Design: Generalized Matching for Geographic
   Experiments." arXiv:2301.12044v1, section 2, eq. (3), p. 8. Data and
   reference code: `google/trimmed_match
   <https://github.com/google/trimmed_match>`_ at commit
   ``0be855234ee3a589eaddc8b945e2a0d924ad8791``.
:Replication type: cross-validation on public data: the reference's own
   design and its own measure of a design, run live and unmodified in its own
   environment, with PANGEO's designs scored by that measure on windows held
   out from both packages.
:Status: measured -- pooled over six held-out windows, Trimmed Match Design's
   cross-validated pairs have the least RMSE (0.118), PANGEO's pairs the
   least cost-adjusted RMSE (0.149), and PANGEO's supergeos are 19.4 times its
   pairs' RMSE (3.31 times under difference-in-differences).
:Benchmark: ``benchmarks/cases/pangeo_vs_tmd.py``
   (`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_vs_tmd.py>`__).

Why this case exists
--------------------

A geo experiment tests advertising region by region. The geos are split into
pairs, a fair coin picks which geo of each pair has its spend changed, and the
incremental return on ad spend (iROAS), the extra response per unit of extra
spend, is estimated from the pairs' differences. The design, which geos are
paired, is fixed before the test, and its error is paid after it.

Google's Trimmed Match Design (TMD; Chen, Longfils and Remy) designs such a
test with ``TrimmedMatchGeoXDesign``. It sorts the geos by a weighted share of
their pretest response and spend and pairs neighbours, then scores the full
pairing and the pairing less its 1, 2, ... most distant pairs by simulating the
test on the four weeks before it. Its design colab keeps the candidate of least
cost-adjusted RMSE (defined below). PANGEO pairs geos, or groups of up to
``max_supergeo_size`` geos a side (supergeos), so that the two sides' paths are
as alike as possible over its estimation window.

This case asks which design has the smaller error on the test that follows the
design data, measured the reference's way, at the same budget.

The reference's measure
-----------------------

TMD scores a design with ``report_candidate_designs``, which runs
``MatchedPairsRMSE``. In simulation :math:`i` of 200, a fair coin per pair,
drawn from seed :math:`i`, picks the treated unit. The test is a hold-back
(``HOLD_BACK``): the control unit's spend change is zero, and the treated
unit's is its spend on the window times :math:`2B` over the design's total
spend on the window, so that the expected total change is the budget
:math:`B`. The hypothesized iROAS is 0, so the responses stay as they are, and
Trimmed Match (Chen and Au 2022) estimates the iROAS from the pairs. It trims up
to a tenth of the pairs from each end of the pairs' residuals
(``max_trim_rate=0.10``), choosing how many from the data. The root mean square
of the 200 estimates around 0 is the design's error, in iROAS units.

The colab's cost-adjusted RMSE divides the RMSE by the candidate's share of the
total spend on the window. A design that keeps every geo has a share of 1, and
its cost-adjusted RMSE is its RMSE.

Data and windows
----------------

The data are google/trimmed_match's ``example_data_for_design.csv`` (Apache
2.0): 174 geos, daily response and cost over the 364 days of 2020, read from the
pinned clone. There are six test windows, each the 28 days from a cut-off at
week 28, 32, 36, 40, 44 or 48, so starting 2020-07-15, 2020-08-12, 2020-09-09,
2020-10-07, 2020-11-04 and 2020-12-02. The last is the colab's evaluation
window. Every design is made from the days before its window only, so the
window is held out from both packages. The budget is the colab's 300000.

Four designs are scored on each window.

1. TMD, chosen. ``TrimmedMatchGeoXDesign`` as the design colab runs it with
   cross validation: the design window from the first day to the day before the
   test window, the evaluation window the 28 days before the test window, the
   pairs formed on the days before that, and every candidate scored on the
   evaluation window at the budget, an iROAS of 0 and 200 simulations. The
   colab's choice, the candidate of least cost-adjusted RMSE, keeps 41 to 84 of
   the 87 pairs and 31% to 97% of the spend.
2. TMD, full. The same run's full pairing, 87 pairs.
3. PANGEO pairs. :class:`mlsynth.PANGEO` on the weekly sums of the weeks before
   the cut-off, with ``max_supergeo_size=1`` and ``refit_design=False``, which
   returns the design made on the estimation window: 87 pairs. The estimation
   window is the first 70% of those weeks, and its objective
   (``trajectory``, the default) scores a pair by the sum of squares of the
   difference between the two geos' paths over that window, each geo's mean
   removed first.
4. PANGEO supergeos. The same with ``max_supergeo_size=2``: 44 groups
   whose halves hold one or two geos each, covering every geo once, scored by
   the same objective on the halves' average paths. They come from PANGEO's
   certified search (see "The certified supergeo designs" below).

A half of two geos is summed by day into one unit, so that the reference
randomizes it whole and the budget is spread over the same total spend as for
the pairs.

Two measures
------------

Levels. The reference's measure as it stands: Trimmed Match on the window's
responses.

Difference-in-differences. The same simulation and estimate, with each unit's
response on the window less its mean daily response over the days before the
window, plus one constant for every unit so that no response is negative (the
reference sets a simulated response below zero to zero; the constant cancels in
every pair's contrast). A pair's response contrast over the window is then its
difference-in-differences contrast, the change in the pair's gap from before the
window, which is the contrast PANGEO's own estimate is built from. Trimmed Match
runs on it unchanged.

Results
-------

Held-out RMSE of the iROAS estimate, by window, under levels. The TMD chosen
column gives the pairs kept in parentheses; the full pairing and both PANGEO
designs keep every geo, so their cost-adjusted RMSE is their RMSE. Pooled is
the root mean square over the six windows.

==========  ===========  =============  ======  ======  ==========
Window      TMD chosen   TMD chosen,    TMD     PANGEO  PANGEO
                         cost-adjusted  full    pairs   supergeos
==========  ===========  =============  ======  ======  ==========
2020-07-15  0.112 (80)   0.131          0.150   0.152   2.076
2020-08-12  0.073 (41)   0.237          0.693   0.142   1.990
2020-09-09  0.109 (68)   0.166          0.207   0.143   3.709
2020-10-07  0.137 (84)   0.141          0.150   0.134   3.829
2020-11-04  0.155 (82)   0.179          0.170   0.178   3.596
2020-12-02  0.106 (74)   0.145          0.182   0.140   0.600
Pooled      0.118        0.170          0.324   0.149   2.886
==========  ===========  =============  ======  ======  ==========

Under difference-in-differences:

==========  ===========  =============  ======  ======  ==========
Window      TMD chosen   TMD chosen,    TMD     PANGEO  PANGEO
                         cost-adjusted  full    pairs   supergeos
==========  ===========  =============  ======  ======  ==========
2020-07-15  0.121        0.142          0.205   0.178   0.371
2020-08-12  0.070        0.225          0.658   0.153   0.299
2020-09-09  0.114        0.174          0.181   0.150   0.625
2020-10-07  0.127        0.131          0.146   0.129   0.416
2020-11-04  0.138        0.160          0.146   0.144   0.494
2020-12-02  0.103        0.141          0.177   0.148   0.686
Pooled      0.114        0.165          0.311   0.151   0.501
==========  ===========  =============  ======  ======  ==========

The simulation's standard error of an RMSE is 0.003 to 0.010 for the pairings,
except TMD's full pairing on the windows from 2020-08-12 (0.040 under levels
and 0.036 under difference-in-differences) and 2020-09-09 (0.016 and 0.014),
and 0.020 to 0.316 for the supergeos.

What accounts for the table
---------------------------

1. Cross validation. TMD's full pairing has a larger RMSE than the colab's
   choice in every window, and on the window from 2020-08-12 nine times larger
   (0.693 against 0.073); the choice there drops 46 of the 87 pairs. Without
   trimming, a pairing's spread is close to eq. (3) of the supergeo paper,
   :math:`\sqrt{\sum_k D_k^2} / B`, with :math:`D_k` pair :math:`k`'s response
   contrast on the window (:doc:`pangeo_power` finds the reference's untrimmed
   RMSE within 1.5% of it). A few pairs carry most of :math:`\sum_k D_k^2`, and
   a candidate that drops them, or a trim that removes them, takes their share
   out.
2. PANGEO's pairs. They have a smaller RMSE than TMD's full pairing in four
   windows of six under levels and pooled (0.149 against 0.324). Against the
   colab's choice they lose on RMSE (0.149 against 0.118) and, keeping every
   geo, win on the criterion the colab selects by, the cost-adjusted RMSE
   (0.149 against 0.170 pooled; 0.151 against 0.165 under
   difference-in-differences).
3. PANGEO's supergeos lose to its pairs under both measures, pooled 2.886
   against 0.149 under levels and 0.501 against 0.151 under
   difference-in-differences, though on PANGEO's own objective over the
   estimation window they cost 0.093 to 0.122 of the pairs'. Three measurements,
   computed by the case from the windows' contrasts without the reference,
   account for it.

   a. Levels. ``trajectory`` removes each geo's mean, so it does not see a
      difference in level between a group's halves, and a half summed from two
      geos can sit well above or below the other. On the test window that gap
      is most of the contrast: across the supergeo groups the levels contrast
      correlates 0.88 to 1.00 with the halves' gap before the window, and the
      untrimmed spread is 3.59 times the pairs', pooled.
   b. Difference-in-differences takes that gap out, and the untrimmed spreads
      come close: the supergeos' is 1.05 times the pairs', pooled.
   c. What remains is trimming. Trimmed Match trims at most a tenth of the
      units from each end, 8 of 87 pairs and 4 of 44 supergeo groups. The
      8 largest pair contrasts carry 99.5% or more of the pairs'
      :math:`\sum_k D_k^2` in every window, and the 4 largest supergeo
      contrasts 83% to 97%. Under difference-in-differences, trimming divides
      the pairs' untrimmed spread by 9.6 to 17.9 and the supergeos' by 2.2 to
      5.9.

   On this panel, then, the supergeo design's closer fit before the test does
   not reach the test window: untrimmed, its difference-in-differences
   contrasts spread as widely as the pairs', and trimmed, it has half as many
   units to trim.

The certified supergeo designs
------------------------------

With 174 geos and halves of up to two geos there are 37,767,976 candidate
groups. For that many, PANGEO's default (``certify_past_column_limit=True``)
solves the linear relaxation of the exact-cover problem over all of them in
streamed batches, keeps the groups whose reduced cost leaves room for a design
below the starting design's cost, and runs the proof search, POPMUSIC and the
iterative-cutoff certificate on those. Each stage stops at a node limit, so
the search is deterministic. The pinned designs were found with a quick search
of 1.5 million nodes before the proof as well, since switched off by default;
on every window its design cost 1.30 to 1.56 times the starting design's, so
the proof started from the starting design either way and the designs are
those of the solve without it. On these windows
it ended with a certified gap: each design is within 13.4% to 25.4% of the least
possible cost, the gap between its cost and the lower bound the certificate
proves. A window took 51 to 66 minutes on one core.

The designs, their costs, bounds and gaps are pinned in
``benchmarks/reference/pangeo_vs_tmd/certified_designs.json``, and the case
checks them without PANGEO's search: each design covers the 174 geos once with
halves of one or two geos; its cost, scored again from the weekly data with
each geo's mean removed in two passes, agrees with the pinned cost to 1.1e-15
relative; its lower bound lies at or below its cost and at or below the cost of
PANGEO's pairs (a pairing is one of the designs the bound covers); the pinned
gap is the cost less the bound, over the cost; and its estimation window is the
live fit's.

Reproducing
-----------

.. code-block:: bash

   bash benchmarks/reference/trimmed_match/install.sh python3.11
   python benchmarks/run_benchmarks.py --case pangeo_vs_tmd

The case needs the reference environment, which it runs through
``benchmarks/reference/trimmed_match/run.sh holdout.py`` (about ten minutes);
without the environment it skips. PANGEO's pairs are designed live, and the
supergeo designs are read from the pinned file. To design those again (about
an hour a window on one core):

.. code-block:: bash

   python benchmarks/cases/pangeo_vs_tmd.py --designs 48

Run alone, ``python benchmarks/cases/pangeo_vs_tmd.py`` prints every row as
JSON: per window, design and measure the held-out RMSE, its simulation standard
error, the trim rate and the cost-adjusted RMSE, the diagnostics of item 3, and
the pinned designs' certificates, with the reference run's provenance (commit,
Python 3.11.18, numpy 1.26.4, pandas 1.5.3).
