Parallel-Trends Supergeo Design (PANGEO)
=========================================

.. currentmodule:: mlsynth

When to Use This Estimator
--------------------------

PANGEO is a tool for designing a geo experiment — deciding, *before*
you run it, which geographic markets to treat and which to hold out, so
that the after-the-fact comparison is as clean as possible. Use it when:

- you can assign treatment at the geo level (turn an ad campaign,
  price, or feature on in some markets and not others);
- you have a panel of pre-period history (weekly/monthly sales,
  conversions, GMV…) for every candidate geo;
- the number of geos is modest (tens, not thousands), as is typical
  with DMAs/regions; and
- you want the eventual treatment-effect estimate to be precise —
  i.e. you want treated and control markets that already move together.

A worked geo-experiment. A brand wants to measure the incremental
sales from a new TV/CTV campaign. Ads are bought at the DMA level, so the
experimental units are ~50–210 large, heterogeneous markets — not
exchangeable shoppers. The plan: run the campaign in a *treatment* set of
DMAs, withhold it in a *control* set, and read the post-launch sales gap
as the lift. The whole experiment lives or dies on the split: if the
treated DMAs were already trending differently from the controls, the
post-launch gap mixes the campaign effect with that pre-existing
divergence. PANGEO reads the DMAs' pre-period sales panel and chooses the
treatment/control split (bundling DMAs into balanced *supergeos*) so the
two sides' sales trajectories run parallel beforehand — turning the
post-period gap into a clean read on the campaign.

PANGEO is two stages:

#. Design (pre-period data only). Each arm's geos are grouped into
   composite *supergeos* and formed into balanced pairs --- with no geo
   trimmed --- so that pre-period parallelism is maximised. The partition
   is found by an exact set-partitioning search that returns a proved
   optimum, or, when its node budget runs out, the best design found with a
   certified gap to the optimum. An arm too large for the search to score
   whole (more candidate groups than it holds) is split into automatic
   strata, each designed by the search and repaired by exact re-solves, and
   that design then starts a search over every group that could belong to a
   cheaper one, with a certified gap. A power analysis reports the minimum detectable effect (MDE)
   implied by the chosen supergeo size :math:`Q`.

#. Evaluation (after the experiment). The *same* design is scored
   against the realised outcomes with the Augmented
   Difference-in-Differences estimator of Li & Van den Bulte (2022),
   giving the ATT, percent ATT, and CIs at the arm and program levels.

The two stages share one quantity: both the design objective and the
standard error of the realised effect are governed by the variance of the
supergeo *gap* residual. Pairs that run more nearly parallel give a smaller
MDE and a narrower interval, so looking for parallel pairs is looking for
precision.

This is a principled deviation from Google's Supergeo Design. Chen et
al. (2023) match supergeos on a scalar summary —
the summed baseline response, or a few covariate totals — which collapses
the time dimension. PANGEO matches on the full pre-period trajectory.
That difference is not cosmetic: the downstream analysis is a
difference-in-differences, which *differences trajectories over time*, so
two markets with identical totals but different seasonal shapes are not
interchangeable for it even though scalar matching scores them as a
perfect match. In trending, seasonal data — which is essentially all
geo-marketing data — matching on shape, not on a single number, is
what makes the post-period comparison precise. (The simulation at the end
of this page quantifies the gap: when geos share a baseline mean but
differ in shape, PANGEO recovers the effect ~30× more precisely than a
scalar match.)

When *not* to use it. If the assignment is already fixed (an
observational study, or a campaign that already ran in specific markets),
there is no design to choose — use an estimation-stage method
(:doc:`tssc`, :doc:`sbc`, :doc:`fdid`). Large geo pools (hundreds of
markets) are handled by the default clustering partition (see *Forming the
supergeos* below); only the exact opt-out program is scale-limited. And if
the outcome is plausibly stationary with no trend or seasonality, scalar
matching is already adequate and simpler.

What is a supergeo?
^^^^^^^^^^^^^^^^^^^

Geo experiments differ from ordinary A/B tests in one decisive way: the
experimental units are a *small* number of *large, heterogeneous* aggregates
--- markets, regions, DMAs ---, not many exchangeable individuals.
Randomising treatment across a handful of dissimilar markets routinely
produces treatment and control groups with very different baseline
characteristics, and the resulting post-randomisation bias does not average
away over the single assignment a practitioner actually runs (Abadie & Zhao
2026). Classic matched-pair designs help, but with heterogeneous geos there
may be *no* good one-to-one match for a given market.

A supergeo resolves this by relaxing the unit of matching. Instead of
insisting that single geos match, geos are pooled into composite aggregates:
a supergeo is simply a bundle of geos treated as one unit, with outcome equal
to their (population-weighted) mean. Composite units can be made comparable
even when their constituents are not --- a small, noisy market combined with
a complementary one can, in aggregate, track another composite closely. The
design then pairs *supergeos*, randomises treatment within each pair, and ---
unlike trimming-based approaches --- assigns every geo to some supergeo,
so the experiment spans the entire market with nothing discarded (Chen,
Doudchenko, Jiang, Stein & Ying 2023).

PANGEO keeps this structure but changes *what* the supergeos are matched on.
Supergeo Design matches on a scalar summary (the summed response, or a few
covariate totals, Chen et al. 2023, section 1, p. 4), which collapses the time dimension; PANGEO matches on
the full pre-treatment trajectory, choosing pairs whose aggregate paths
run as parallel as possible. The reason is that the downstream
difference-in-differences analysis differences trajectories: two markets with
identical totals but different seasonal shapes are not interchangeable for
it, even though scalar matching treats them as equivalent.

Setup and notation
------------------

Let :math:`y_{it}` denote the outcome of geo
:math:`i \in \mathcal{N} \coloneqq \{1,\dots,N\}` in period
:math:`t \in \mathcal{T} \coloneqq \{1,\dots,T\}`. The first :math:`T_0`
periods are the pre-treatment (design) window
:math:`\mathcal{T}_1 \coloneqq \{t \in \mathcal{T} : t \le T_0\}` and the
remaining :math:`|\mathcal{T}_2| = T - T_0` periods are the experimental window
:math:`\mathcal{T}_2 \coloneqq \{t \in \mathcal{T} : t > T_0\}`.
A single categorical column assigns each geo to an arm; arms occupy
disjoint geo pools :math:`\mathcal{N}_a` and are designed independently, so
the exposition below fixes one arm and drops the arm subscript.

Throughout we maintain the linear factor model used by both the synthetic-
control and DiD literatures (Abadie, Diamond & Hainmueller 2010; Li &
Van den Bulte 2022) for the no-treatment potential outcome,

.. math::
   :label: factor

   y_{it}^{N} = \delta_t + \boldsymbol{\theta}_t^{\top} \mathbf{z}_i
                + \boldsymbol{\lambda}_t^{\top}\boldsymbol{\mu}_i
                + \varepsilon_{it},

where :math:`\delta_t` is a common time effect, :math:`\mathbf{z}_i` are
observed covariates with time-varying loadings :math:`\boldsymbol{\theta}_t`,
:math:`\boldsymbol{\mu}_i` are unobserved factor loadings with factors
:math:`\boldsymbol{\lambda}_t`, and :math:`\varepsilon_{it}` is mean-zero
idiosyncratic noise.

A supergeo is a set :math:`\mathcal{S}` of same-arm geos with aggregate
trajectory

.. math::

   \bar y_{\mathcal{S},t}
   \coloneqq \frac{\sum_{i\in \mathcal{S}}\omega_i\,y_{it}}{\sum_{i\in \mathcal{S}}\omega_i},

where :math:`\omega_i>0` are aggregation weights (the ``weight_col``
population, or :math:`\omega_i\equiv 1`). A pair
:math:`p=(\mathcal{A}_p,\mathcal{B}_p)` consists of two disjoint supergeos with
:math:`|\mathcal{A}_p|,|\mathcal{B}_p|\le Q`; :math:`\mathcal{A}_p` is the
treatment half and :math:`\mathcal{B}_p` the control half. Its gap is

.. math::
   :label: gap

   g_{p,t} \coloneqq \bar y_{\mathcal{A}_p,t} - \bar y_{\mathcal{B}_p,t}.

Under :eq:`factor` the common time effect cancels and

.. math::
   :label: gapdecomp

   g_{p,t}
       = \boldsymbol{\lambda}_t^{\top}\big(\bar{\boldsymbol{\mu}}_{\mathcal{A}_p}-\bar{\boldsymbol{\mu}}_{\mathcal{B}_p}\big)
       + \boldsymbol{\theta}_t^{\top}\big(\bar{\mathbf{z}}_{\mathcal{A}_p}-\bar{\mathbf{z}}_{\mathcal{B}_p}\big)
       + \big(\bar\varepsilon_{\mathcal{A}_p,t}-\bar\varepsilon_{\mathcal{B}_p,t}\big),

with :math:`\bar{\boldsymbol{\mu}}_{\mathcal{S}}, \bar{\mathbf{z}}_{\mathcal{S}}`
the weighted means over :math:`\mathcal{S}`. The
pair exhibits parallel trends precisely when the loadings are balanced,
:math:`\bar{\boldsymbol{\mu}}_{\mathcal{A}_p}=\bar{\boldsymbol{\mu}}_{\mathcal{B}_p}`
(and :math:`\bar{\mathbf{z}}_{\mathcal{A}_p}=\bar{\mathbf{z}}_{\mathcal{B}_p}`);
the gap is then constant in expectation and a difference-in-differences
comparison within the pair is unbiased.

Identifying assumptions
-----------------------

PANGEO can make a good experiment *likely*, but it cannot manufacture one
that the data do not support. Three assumptions underpin it, and each
points at a way the method can fail or stall.

1. Parallel trends, for precision. Without the treatment, the two halves of a
   pair would have gone on moving together through the experiment.

   In a study where nobody chose the treated places by chance, this is what
   makes a difference-in-differences estimate an estimate of the effect. The
   treated places may have been picked because they were growing, and then the
   gap that opens after the launch is partly growth. PANGEO's treated halves are
   picked by a coin (in a group of three, the treated supergeo is drawn from the
   three). Two results rest on the coin alone and hold however the markets move:

   - The pairs' contrast (``results.effects.randomization``) is right on average
     over the coins, for the average of the effects on a pair's two halves. A gap
     that would have opened between them anyway is as likely to be added to the
     effect as taken from it.
   - The sign-flip test rejects a true hypothesis of no effect no more often than
     its level says, and its interval covers an effect that is the same in every
     pair as often as it says (*Inference*, under Stage 2). A pair whose halves
     drift apart does so whichever half was treated, so the coin patterns the
     test compares the estimate with contain the drift too.

   An experiment has one toss, though, and *right on average* is about all the
   tosses that might have been. How far off the one toss is likely to be is what
   parallel trends decides. If the halves of a pair drift apart during the test,
   the estimate carries that drift. So the design looks for halves that ran
   together, and what it buys is a smaller error and a narrower interval.

   The numbers read from held-out weeks need more than the coin: the minimum
   detectable effect and the time-based test take the drift of the held-out weeks
   as the drift to expect during the experiment (*Time-based MDE with few pairs*,
   below).

   *Remark.* What each failure costs, on simulated panels in which nothing was
   treated, so that every estimate is error
   (``benchmarks/studies/supergeo/parallel_trends.py``; 48 markets, halves of up
   to two, 52 weeks and an 8-week test, 24 panels, 24 tosses of the coins on
   each). In the last row sales fall by a fifth in a quarter of the markets,
   picked at random, on the day the test starts:

   .. list-table::
      :header-rows: 1
      :widths: 36 16 16 16 16

      * - Without the treatment
        - Average error
        - Typical error
        - Sign-flip test rejects
        - Time-based test rejects
      * - No market has a trend of its own
        - -0.01
        - 0.19
        - 6.1%
        - 0.5%
      * - ... with four times the noise
        - 0.01
        - 0.46
        - 5.0%
        - 0.7%
      * - Every market has a trend of its own
        - 0.00
        - 0.66
        - 4.2%
        - 0.9%
      * - A shock at the launch
        - -0.09
        - 2.54
        - 4.9%
        - 80%

   Errors are in percent of average sales, the typical one is the root mean
   square, and both tests are at a nominal 5%. In every row the errors average out
   to zero within simulation error, and the sign-flip test rejects about as often
   as its level. The shock makes the typical error 13 times that of the first row,
   and the time-based test takes it for an effect in four tests of five.

   *Remark.* Three numbers say how parallel the pairs are likely to stay. A pair's
   ``parallelism_r2`` is not one of them: it is measured on the weeks the pair was
   picked to match on, and is high for that reason. Before the launch, read
   ``results.held_out_parallelism`` (*Parallel on weeks the design did not read*)
   and the minimum detectable effect. After the experiment,
   ``results.effects.sensitivity`` puts the estimate beside the largest gap that
   opened when nothing was treated (*The estimate beside the largest drift seen*).

   *Remark.* A test for parallel trends before the launch, made after the toss, is
   not needed for the results above, and passing it does not make them any truer.
   In observational studies such tests often have low power, and going on only
   when one passes distorts the estimate further (Roth et al., 2023, pp. 30-31).
   How the two sides looked before the launch can still say something about the
   size of the error. In the study above, the quarter of a panel's tosses whose
   sides had run least parallel erred 1.6, 1.0, 1.9 and 1.1 times as much, in the
   order of the table, as the quarter whose sides had run most parallel. But a
   toss refused for how it looks changes the experiment: the sign-flip test counts
   every pattern of the coins, and some of those would have been refused too.
   Whoever means to refuse a toss has to fix the rule before the first one and
   compare the estimate only with tosses that pass it (Morgan and Rubin, 2012,
   section 2.1, p. 4). PANGEO tosses once and has no such rule.

2. A linear factor structure for the no-treatment outcomes
   (Eq. :eq:`factor`). The gap decomposition that makes "match on trajectory"
   equivalent to "balance the factor loadings" relies on this model. It is
   the standard synthetic-control / interactive-fixed-effects assumption.

   *Remark.* The model is mild for sales-like panels, but a wildly
   non-factor outcome (e.g. one driven by an idiosyncratic, unit-specific
   regime change) is not balanceable by any partition — no split of the geos
   can render :eq:`gapdecomp` constant in expectation.

3. A modest, designable geo pool. Each arm needs enough geos to form
   at least one supergeo pair, and the geos must be heterogeneous-but-
   matchable.

   *Remark.* A pool that cannot form a balanced pair (e.g. two wildly
   different markets) has no good design to find. Scale itself is not a
   barrier --- the default clustering partition handles large pools (see
   *Forming the supergeos* below) --- only the exact opt-out program is
   scale-limited.

When PANGEO Fails or Stalls
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The concrete failure / stall modes:

- The halves of some pairs drift apart after the launch: a shock hits the
  treated markets, a competitor reacts only there, or the movement together
  before the launch was luck. The estimate carries the drift, and no design can
  prevent it. The sign-flip interval widens to allow for it; the time-based test
  does not, and rejects too often.
- No matchable structure. If the geos are so heterogeneous that *no*
  partition achieves high parallelism, PANGEO still returns the best
  feasible design, but the parallelism :math:`R^2` stays low and the MDE
  blows up — a signal that a geo experiment here is underpowered and the
  read will be noisy regardless of split.
- The exact search cannot finish. Set partitioning is NP-hard, so on a large
  arm the search can stop at its limits and return its best design with a
  certified gap; raising ``search_node_limit``, ``popmusic_node_limit`` and
  ``certify_node_limit``, and the work limits beside them, narrows it. On
  simulated seasonal panels (``make_seasonal_sales_panel``) at :math:`Q=2` with
  every option at its default, six at each size, the optimum was proved on all
  six at each size from 20 to 100 geos and on one of six at 120, where the
  other five ended with certified gaps of 2.9% to 6.7%. Past 148 geos at :math:`Q=2` (50
  at :math:`Q=3`, 33 at :math:`Q=4`) the search cannot hold every candidate
  group: the arm starts from a first design found without scoring every group
  (the side-means start, or automatic strata) and the search runs over the
  groups a cheaper design could use, with a certified gap where it does not
  finish.
  A smaller :math:`Q` keeps a larger arm on the full exact search.
- Too few geos / arms. A pool that cannot form a balanced pair (e.g.
  two wildly different markets) has no good design to find.

In short: the coins make the estimate right on average and the sign-flip test
valid, and parallel halves make the one estimate you get a close one. A
``gap_left`` near 1 or a large MDE says that the halves are not parallel enough
for the effect you hope to find.

Stage 1 --- the supergeo design
-------------------------------

The parallelism objective
^^^^^^^^^^^^^^^^^^^^^^^^^^

The pre-treatment window is split into an estimation window
:math:`\mathcal E` (the first :math:`\lfloor \kappa T_0\rfloor` periods,
:math:`\kappa=` ``frac_E``, default :math:`0.7`) and a held-out blank
window :math:`\mathcal B=\{1,\dots,T_0\}\setminus\mathcal E`. The design is
made twice: first on :math:`\mathcal E`, to be judged on :math:`\mathcal B`,
and then, with the choices that judgement settles, on the whole pre-period;
the second is the design returned (*The design returned*, below). A pair is
scored by the variance of its *level-removed* gap over the window
:math:`\mathcal E` the design reads,

.. math::
   :label: score

   c(p) \coloneqq \sum_{t\in\mathcal E}\big(g_{p,t}-\bar g_p\big)^2,
   \qquad
   \bar g_p \coloneqq \frac{1}{|\mathcal E|}\sum_{t\in\mathcal E} g_{p,t},

which is exactly the pre-period residual sum of squares of a
difference-in-differences fit (cf.
:func:`mlsynth.utils.selector_helpers._did_from_mean`). Taking expectations
under :eq:`gapdecomp` with balanced covariates,

.. math::

   \mathbb E\,c(p)
     = \big(\bar{\boldsymbol{\mu}}_{A_p}-\bar{\boldsymbol{\mu}}_{B_p}\big)^{\top}
       \Big[\textstyle\sum_{t\in\mathcal E}(\boldsymbol{\lambda}_t-\bar{\boldsymbol{\lambda}})
            (\boldsymbol{\lambda}_t-\bar{\boldsymbol{\lambda}})^{\top}\Big]
       \big(\bar{\boldsymbol{\mu}}_{A_p}-\bar{\boldsymbol{\mu}}_{B_p}\big)
     \;+\; \mathbb E\!\sum_{t\in\mathcal E}
       \big(\bar\varepsilon_{A_p,t}-\bar\varepsilon_{B_p,t}-\overline{\cdot}\big)^2 .

The first term is a positive-definite quadratic form in the loading
imbalance, so minimising :eq:`score` drives
:math:`\bar{\boldsymbol{\mu}}_{A_p}\to\bar{\boldsymbol{\mu}}_{B_p}` --- it balances the *unobserved*
factor loadings, which is what parallel-trends DiD requires. The
time-constant component of the loading difference is absorbed by the level
shift :math:`\bar g_p` and never penalised: two supergeos may differ
arbitrarily in level yet match perfectly in *shape*. Scalar sum-matching,
by contrast, collapses the time dimension and is blind to shape.

Forming the supergeos
^^^^^^^^^^^^^^^^^^^^^^

Given the per-pair cost :eq:`score`, the design must partition each arm's geos
into supergeo pairs of minimum total non-parallelism. Each arm is designed
independently (arms hold disjoint geos), and the design is an exact cover:
every geo is assigned to exactly one supergeo pair, with nothing trimmed.

Every arm is designed by the exact set-partitioning search below. It returns
a proved optimum, or, when its node budgets run out, the best design it found
together with a certified gap: a lower bound on the optimum that the returned
design is within the stated percentage of. The budgets are
``search_node_limit``, ``popmusic_node_limit`` and ``certify_node_limit``
(5,000,000, 1,000,000 and 1,000,000,000 nodes by default), each beside a work
limit in group visits (``search_work_limit``, ``popmusic_work_limit`` and
``certify_work_limit``), and a stage ends at whichever comes first. On simulated
seasonal panels the optimum was proved at 40 geos with :math:`Q=3` in 29 s and
at 80 geos with :math:`Q=2` in 80 s. At 120 geos with :math:`Q=2` two panels
took 1,557 s and 1,422 s, one core each, and returned designs within a
certified 0.29% and 4.92% of the optimum. With ``certify_node_limit=500000``
the same two took 240 s and 246 s and certified 6.91% and 6.89%, so a lower
limit is the way to a sooner answer with a wider gap.
A node budget does not bound a stage's time, because a node costs about as
much as the candidate groups still open at it. On the Trimmed Match example
data (174 geos, weekly, :math:`Q=2`) the proof ran at 16,500 nodes a second
on the weeks before week 48 and at 2 to 10 on the weeks before week 32, so
the same 5,000,000 nodes took 5 minutes on one window and would have taken
days on the other. Each stage therefore also stops at a work limit counted
in group visits, whichever limit comes first: ``search_work_limit``,
``popmusic_work_limit`` and ``certify_work_limit`` (2e10, 5e9 and 2e11 by
default, None for none). A stage stopped by its work limit goes on as one
stopped by its node limit, and the count is deterministic, not seconds. The
window to week 48 stays inside all three limits; each stage's visits are
reported on the solve report (``search_work``).
``search_threads`` runs the proof and the certify rounds on several threads.
The tree is searched as a queue of tasks, each a partial design and the
groups left to try below it. A round runs the first 32 tasks at once, every
one from the best design known when the round began and for at most 5,000
nodes, and then merges their results in queue order. Nothing in a round
depends on which thread ran which task, so the design, its bound and every
count are the same on 1 thread as on 8, and only the time changes. On
simulated seasonal panels with :math:`Q=2` and four cores, the proof from
POPMUSIC's design took 28.7 s on the serial tree at 80 geos and 13.6, 7.6
and 5.0 s on 1, 2 and 4 threads; at 90 geos it took 116.6 s on the serial
tree and 105.1, 56.0 and 32.3 s. The default, None, is the serial tree. The
rounds visit the tree in another order, so their node counts differ from the
serial tree's, and where two designs tie they can return the other.
``verbose=True`` logs the search as it runs: a line as each stage ends (the
scoring, the root LP, the quick and window searches, POPMUSIC, the proof, the
certify rounds, each MIP) and, every two seconds while a search runs, its
nodes, its rate, its incumbent and its depth. Each certify round also logs a
line when it starts (its cutoff, how the cutoff was chosen, its limits, and the
nodes and group visits the two rounds before predict for it) and a line when it
ends (whether it finished, its nodes, group visits and seconds, the groups its
cutoff kept, and the design it found); the scout and the closing search
described below log the same two lines. The root LP also logs a line
for each round of its column generation and a line for each iteration of its
simplex (the iteration, the objective or the dual bound, the step, the
entering and leaving variables and the pivot). The odd-set cut program logs
its simplex iterations in the same form, under the name ``cut LP``, and the
count split's program for designs of more groups under the name ``tail LP``.
With the window search on, the linear program of its clique rounds logs its
iterations under the name ``clique LP``, and each round a line with the
program's value, the cliques the round found and the count so far.

The search scores every admissible pair before it starts, so an arm with more
admissible pairs than it can hold (``columns.MAX_COLUMNS``, 20 million: past
148 geos at :math:`Q=2`, 50 at :math:`Q=3` and 33 at :math:`Q=4`) cannot be
designed this way. By default it is searched without storing every pair,
from a first design that needs no strata under ``objective="trajectory"`` and
``"weighted"`` (the side-means start; both are described below). An arm with
more geos than ``max_stratum_size`` is designed on automatic strata, and so
are an arm past the limit under ``certify_past_column_limit=False`` and the
first design of an arm past it where the side-means start does not apply or
finds none. The arm's geos are split into
the fewest strata of near-equal size, at most 16 geos each (``max_stratum_size``
sets another size), and never so large that the union of two cannot be
designed by the search, by balanced k-means on
the rows the cost uses (each geo's estimation-window path with its level
removed): Lloyd's steps, with the assignment of geos to size slots solved as an
assignment problem (Malinen and Franti, S+SSPR 2014, section 2), from 20 starts
drawn from a fixed seed, keeping the lowest within-stratum sum of squares. Each
stratum is designed by the search. Passes then take every pair of strata,
design their union exactly, and keep the union's design when it costs less in
sample, splitting its supergeo pairs back into two strata of near-equal size;
the passes stop when one gains less than 0.1%, or after six. Sweeps of
neighbourhood re-solves follow. Each takes every supergeo pair in turn,
gathers the pairs whose centroids lie nearest it, up to 32 geos (and never
more than two strata), designs them exactly, and keeps the new design when it
costs less. A neighbourhood can join geos the strata placed apart, as POPMUSIC
does within an arm the search can score; the sweeps stop after one that
changes nothing, or after ten. The design
carries no certified gap, and ``results.automatic_strata`` reports, for the arm
(or the imposed stratum), the strata's sizes, their within-stratum sum of
squares, the agreement of the strata fitted on the two halves of the
estimation window, the passes, the unions kept, and the cost before and after
the re-solves. On 64-geo panels with four grouped communities, strata of 16 and
:math:`Q=2`, the repaired design cost 1.06 to 1.16 times the exact whole-arm
design in sample and 1.03 to 1.13 times on the held-out window; random strata of
the same sizes, repaired the same way, ended within 1 to 3 points of it, at
about 35 times the time (benchmarks/studies/supergeo/PANGEO_ROADMAP.md, phase
4b). A smaller :math:`Q` keeps a larger arm on the exact search.

When the search past the column limit (below) starts from strata, they follow
the root LP instead of the paths alone. The root LP is the relaxation of the design in
which each candidate group may be taken fractionally, and its optimum puts
weight on the groups a cheap design is made of. Two geos that share LP weight,
the affinity :math:`A_{ij} = \sum_{g \ni i, j} x_g`, belong in one stratum, and
a cheap group often joins geos whose paths differ, so the k-means strata split
it. Starting from the k-means strata, passes of Kernighan and Lin's exchange
heuristic move geos between each pair of strata, in the same sizes, to keep the
most affinity inside them; a pass can swap a pair at a loss on the way to a
larger gain, which moves a group split two and two between strata. The root LP
is the one the search below solves anyway, so the strata cost no extra LP.
``results.automatic_strata`` then reports ``method="lp_affinity"`` and the
share of the affinity kept inside the strata (``affinity_kept``), and no
half-window stability, which would need a root LP for each half. On 64-geo
panels with planted cheap groups of dissimilar geos, these strata gave the
exact design before any re-solve where k-means strata kept almost none of the
planted groups, and across the other panels their design after the re-solves
was the cheapest or within 0.02 of the cheapest of k-means, random and
anticlustered strata (benchmarks/studies/supergeo/PANGEO_ROADMAP.md, phase 4b).

Past the column limit the first design, the side-means start's or the
automatic strata's, is a start and not the answer
(``certify_past_column_limit=True``, the default). The root LP is solved by
column generation with every pricing round one pass over the groups,
enumerated and never stored. A pricing round keeps the groups of least
reduced cost, so before it scores a group it takes, from the duals, the cost
at or above which the group's reduced cost cannot be kept, and the
split-skipping bound of the scoring step (below) rules the group out as soon
as no split can cost less. The passes that sum the bound and keep the
surviving groups do the same with the reduced costs they read. Each threshold
charges the rounding of the reduced cost it stands for, so a pass reads the
groups it would read scoring all of them. On 40 geos at :math:`Q=3` the first
pricing round scored 2,319 splits for its 4.6 million groups, and the 11
rounds took 6.1 s, against 34.9 s scoring every group. The root LP's
Lagrangian bound :math:`L` and
reduced costs :math:`\bar c_g` decide which groups can matter: a design with
at least :math:`k` pairs costs at least :math:`L + \bar c_g` for each of its
groups :math:`g` with :math:`\bar c_g > 0`, so every design that costs at most
:math:`U`, the first design's cost, uses only groups with
:math:`\bar c_g \le U - L`. One more pass keeps those groups, and the search,
POPMUSIC and the certify rounds run on them as on an arm within the limit. A
lower bound :math:`B` they prove holds for every design that costs at most
:math:`U`, and every other design costs more than :math:`U`, so the arm's
bound is :math:`\max(L, \min(B, U))`. When more groups survive than the
limit holds, :math:`U` is lowered until they fit and the bound reads the lower
:math:`U` where the search cannot reach. When a search of the groups that
survive the lowered :math:`U` ends having found no design among them, every
design has a group above it and costs more than :math:`U`, which is then the
bound. The design returned is never worse
than the first one.

The lowered :math:`U` is not where the bound has to stop. Once a search of the
surviving groups has ended, the designs it has not seen are those with a group
above :math:`U - L`, and they are searched in cases that each fit the limit
(``pangeo_helpers/bands.py``). Let :math:`z` be the cost a design must beat and
:math:`T = z - L`. The positive reduced costs of a design below :math:`z` sum to
less than :math:`T`. When the largest of them lies in a band :math:`(a, b]`
with :math:`2a \ge T`, the others sum to less than :math:`T - a \le a`, so the
design has exactly one group in the band and its other groups are surviving
groups with :math:`\bar c_g \le T - a`. A band is therefore one search over
the groups at or below :math:`T - a` and the band's own, in which a design takes
exactly one of the band's, and the bound it starts from is :math:`L + a`
instead of :math:`L`. The bands run end to end from :math:`U - L` up to
:math:`T`, each as wide as the limit allows. The groups in them are collected
by further walks of the join, each skipping every group already held: one walk
where the groups up to :math:`T` fit the room the cutoff's own walk has (a
twentieth more than the limit), and otherwise a walk as far as that room
allows, its bands searched before the next walk starts where it ended. The
sample that aimed the cutoff's walk aims these walks. The condition
:math:`2a \ge T` holds for every band when :math:`z \le L + 2(U - L)`. When
the design in hand costs more than that, the cases prove that no design costs
less than :math:`L + 2(U - L)`, twice the distance from :math:`L` that the
lowered cutoff proves by itself, and a design found below that value becomes
the one to beat. The stage runs only when the limit lowered the cutoff and the
search of the surviving groups ended, and it spends what the certify rounds
left of ``certify_node_limit`` and ``certify_work_limit``. The solve
report's ``band_proof`` names its outcome: ``"proved"``
when the cases reached their target, ``"node_limit"`` when the limits ended
them first, ``"no_room"`` when the surviving groups a case needs fill the
limit, ``"not_collected"`` when the join could not collect the groups past
some reduced cost (it does not apply to the arm, or no walk it tried fit its
room), and ``"off"`` when the stage did not run; ``band_cases``,
``band_groups`` and ``band_walks`` count the cases searched, the groups
collected and the walks that collected them.

On two simulated 89-geo arms at :math:`Q=3` (625 million groups each) the
limit of 20 million lowered the cutoff and the bound stopped there, 0.69% and
3.6% below the design in hand. Run on the survivors of each, the stage collected
the 4.8 million and 14.5 million groups between the cutoff and the design's
cost in 21 s and 45 s, searched them in one case (10 nodes, 3 s) and in two
(531 nodes, 346 s), and found no design below the one in hand: both designs
are proved optimal, the stage taking 24 s and 391 s on one thread, and the
process holding the survivors, the collected groups and a case's pool peaked
at 3.9 GB and 8.8 GB.

With the limit set to 5 million on the first of those arms the cutoff proves a
bound 3.1% below the design, and 19.8 million groups lie between it and the
design's cost, more than a walk holds. The design's cost is then more than
:math:`L + 2(U - L)`, so that value is the target: the stage collected the
11.3 million groups up to it in three walks, searched them in 13 cases and 65
nodes, and raised the bound to 1.2% below the design in 67 s with a peak of
2.8 GB. On the second arm at a limit of 10 million, two walks and 10 cases (569
nodes, about six minutes) raised the bound from 6.0% to 3.2% below the design.

The search takes longer than the strata alone, and its design is cheaper. Both
were timed when the search was first built, before the side-means start and the
set join, so the times are those of that version. On a 160-geo :math:`Q=2`
seasonal arm the automatic design cost 15.23 and took about 2.5 minutes on one
thread. The search from it took about 31 and found a design costing 11.86 with
a certified gap of 14.4%. On a 211-geo arm (81.8 million groups) the automatic
design cost 20.75, and the search found one costing 14.89 with a certified gap
of 17.1%, in 97 minutes. ``certify_past_column_limit=False`` returns the
automatic design alone, with no certificate, and ``verbose=True`` logs each
column-generation round, each stage of the search as it ends and, every two
seconds while a search runs, its nodes, its rate, its incumbent and its depth.

Under ``objective="trajectory"`` and ``"weighted"``, with ``separate_halves`` off
and no ``max_pair_spend_gap``, the search past the column limit starts from a
design found without strata, the side-means start. Write :math:`x_i` for geo :math:`i`'s row of the
cost (its estimation-window path with its level removed, each period carrying
its recency weight under ``"weighted"``, and the covariate terms when there are
covariates) and :math:`\bar x_S` for the unit-weighted mean
of the rows of a set :math:`S` of geos. Under these objectives a group split
into halves :math:`A` and :math:`B` costs
:math:`\lVert \bar x_A - \bar x_B \rVert^2`, the squared distance between the
halves' mean rows, so a cheap group is two sets of at most :math:`Q` geos whose
mean rows lie close together, and such sets can be found directly. Every set of
one to :math:`Q` geos gets its mean row, written in principal coordinates (the
centred mean rows rotated onto their principal axes, which keeps every distance
and drops only the directions with no spread). A k-d tree, a search tree over
boxes in those coordinates, finds each set's ten nearest sets of each size that
share no geo with it, exactly, and the unions of each set with its neighbours
are the candidate groups, each scored by the arm's own scorer with the bounds
the search uses. From the root LP's reduced costs over these groups, the
search's start step picks a first design. When it finds none, a search over
every candidate group, capped at 200,000 nodes, finds one, and POPMUSIC lowers
it with the arm's POPMUSIC budgets. That design's cost is :math:`U` above, and
the design returned is never worse than it. The strata are formed only when
neither step finds a design.

A start from the strata has not been through the start step, so the search
over the groups that survive :math:`U` begins with it. The side-means start is
the start step's design already. While every group of it survives :math:`U`,
the search goes from it to the proof and the start step is not run a second
time; when the lowered :math:`U` cuts a group of it, the start step runs over
the surviving groups as it does for a start from the strata.

The start step searches a window of the groups of least reduced cost, 40 for
each geo, and a design's cost is the root LP's value plus the reduced costs of
its groups, so a design found in that window lies near the bound. When the
window is proved to hold no design it grows 4-fold at a time until one does.
On arms whose geos differ much in level the window can grow to hundreds of
thousands of groups, and the design a capped search meets first in so wide a
window can sit far above the optimum. A design from a widened window is
therefore lowered by POPMUSIC's passes over clusters of at most half the arm,
with the arm's POPMUSIC budgets. On a simulated arm of 60 geos at :math:`Q=3`
whose levels spread over a lognormal factor (the largest 17.6 times the
median), four windows held no design and the fifth gave one 33.0% above the
root bound, where the optimum is 4.22% above it. The passes took it to 4.62%
above the bound in 1.5 s, and the search then proved the optimum in 174 s
where it had taken 595 s. Passes over larger clusters are left to the search:
past half the arm one cluster's problem is most of the arm's. Of those 174 s,
107 were the start step run a second time, over the 4.5 million groups that
survive the start's cost. It returned a design 0.21% below the start, which
saved the proof about 15 s. With the start step run once the fit takes 77 to
87 s and proves the same optimum.

Under ``objective="trajectory"`` with no covariates, no ``unit_weights`` other
than one, ``separate_halves`` off and no ``max_pair_spend_gap``, the same sets
answer the root LP's passes. At duals :math:`\pi` and :math:`\sigma`, a group
split into :math:`A` and :math:`B` has reduced cost at most :math:`\theta`
exactly when

.. math::

   \lVert \bar x_A - \bar x_B \rVert^2 \;\le\; \theta + \sigma + \pi(A) + \pi(B)

for one of its splits, with :math:`\pi(S)` the sum of the duals of the geos in
:math:`S`. So the groups a pass keeps are the pairs of disjoint sets within a
distance that grows with each set's duals. The sets number far fewer than the
groups (36,050 sets of one to three of 60 geos, against 56.0 million groups),
and a walk over pairs of nodes of the k-d trees discards every pair between two
nodes whose boxes lie too far apart, so it reads the groups near the line and
no others. A group met through several of its splits is held once. Each group
it finds is scored by the arm's own scorer, and kept or
summed by the pass's rule, so the root LP, its bound, the counts and the
survivors are the passes' to the last bit. The join's distance carries a
margin that bounds every rounding between the panel and the comparison, so no
group the pass keeps is lost. The largest cost of any group, which sets the
LP's cost scale, is its largest pair's: averaged over the splits of one shape
:math:`(p, q)`, a group of :math:`m \ge 3` geos costs :math:`m / (2pq)` of the
mean cost of its pairs, at most 3/4 of the largest. Where these conditions fail,
or a join would hold more than 16.8 million groups, the pass runs, and
``verbose=True`` names which priced each round. On 70 geos at :math:`Q=3` the
root LP took 3.6 s with the join against 290 s with the passes.

The cutoff, its count and the groups that survive it come from one join. A
random sample of the groups, scored at the LP's prices, estimates where the
count passes the column limit, and the join collects every group up to a
threshold a little past it. The count at each candidate cutoff is then exact,
since the collection holds every group below them, and the survivors are the
part of the collection at or below the cutoff chosen. The sample decides only
where the join stops: when it misses, one pass over the groups finds the same
cutoff. The join may here hold up to 5% more groups than the column limit. On
an 89-geo arm at :math:`Q=3` (625 million groups, of which 64.1 million survive
the start design and 20.0 million the lowered cutoff) the step took 32 s
against 638 s for three passes.

A join learns that it would hold too many groups by holding that many, so a
threshold loose enough to pass most groups costs a walk before the pass
starts. With ``verbose=True`` each join that collects the groups below a
threshold (for the bound, a count, the cutoff or the survivors) logs one line
per pair of trees as its walk of that pair
ends: the pairs of nodes visited and those cut by their boxes, the pairs of
sets compared and those within the line, the groups new and met before, and
what kept the groups met: one bit for each group of the arm where that array
is no larger than a hash set of the join's limit (arms of up to 108 geos at
:math:`Q=3`), or the hash set and the slots it read past the first. A last
line gives the groups kept,
or says that the walk stopped at its limit and the pass answers. The counts
are kept only with ``verbose=True``: they cost one to two percent of a short
walk's time. Where a count
already taken shows the groups past the limit, no walk starts, and the log says which count settled it. A
pricing round's join logs no lines of its own; the round's line names which
priced it.

``results.start_designs`` reports, for the arm (or the imposed stratum), the
sets and their coordinates, the candidate groups, the nodes searched, which
step found the design (``found_by``), how often the start step's window grew
(``widened``), POPMUSIC's starting cost and nodes where it ran, the design's
cost and the seconds taken; an arm that started from it
has no ``automatic_strata`` report. A ``max_stratum_size`` asks for the strata
and keeps them.

An arm the search can design whole may be split as well, with
``max_stratum_size``. Its automatic design then starts the exact search, which
returns it or a cheaper design, with the search's proof or certified gap, so
splitting an arm that fits never costs more in sample than the search alone
(``seed_exact_search=True``, the default). ``seed_exact_search=False`` returns
the automatic design alone, with no certificate, for speed. Past the column
limit ``certify_past_column_limit`` decides, whichever is set.

*Remark.* A design's cost never biases the effect estimate: the coin flip
within each pair, not the grouping, makes the treated and control halves
comparable in expectation. A worse design costs power only.

Strata
^^^^^^

A stratum is a set of geos the design must keep together: a region, a state, a
sales territory. With ``strata`` naming a column, no supergeo pair holds geos
of two strata, so every stratum contributes whole pairs and has geos in both
treatment and control. Several columns ordered from broad to fine
(``["region", "state"]``) cut each arm at the finest one; the columns must
nest, each finer label under one broader label.

Each stratum of each arm is designed as the arm would be. Write
:math:`\mathcal N_1,\dots,\mathcal N_S` for the strata of an arm. The cost
:eq:`score` is summed over pairs and the strata share no geo, so a design whose
pairs stay inside the strata is one design of each stratum, and

.. math::

   \min_{\text{designs inside the strata}} \;\sum_{p} c(p)
   \;=\; \sum_{s=1}^{S}\; \min_{\text{designs of } \mathcal N_s} \;\sum_{p} c(p).

When every stratum's search proves its optimum
(``results.stratum_reports``), the arm's design is the optimum among the
designs that respect the strata. Its cost is at least the unstratified
optimum's, since the same problem is solved with fewer admissible pairs; the
difference is what the constraint costs in pre-period fit.

Three conditions are checked before any design is computed. A stratum of an
arm needs at least two geos, unless small strata are merged (below). A stratum
label must not change within a geo.
And ``min_pairs``, which counts an arm's pairs (the minimum-pairs row of
:eq:`mip`), must not exceed the pairs the strata are sure to hold between them:
:math:`\lfloor n_s/2\rfloor` per stratum of :math:`n_s` geos for pairs
(:math:`Q=1`) and :math:`\lceil n_s/2Q\rceil` otherwise. A larger value would
tie the strata's designs together, and the fit raises instead. With
:math:`Q=1` each stratum holding an odd number of geos leaves one geo out of
the design, so strata of even size keep every geo in it.

A stratum of one geo cannot hold a pair, and by default the fit raises and
names it. With ``small_strata="merge"`` it is merged into another stratum
instead. Each geo :math:`i` gets the row the cost uses on the estimation window,

.. math::

   \mathbf x_i = \Big(\sqrt{w_t}\,(y_{it}-\bar y_i)\Big)_{t\in\mathcal E},

with the covariates appended, each centred, divided by its scale and multiplied
by the square root of its weight (:math:`w_t=1` except under
``objective="weighted"``; under ``objective="supergeo_total"`` the path is
replaced by the geo's total). A pair of geos :math:`i,j` then costs
:math:`\lVert\mathbf x_i-\mathbf x_j\rVert^2`. Write :math:`W(\mathcal N)` for
the sum of squared distances of a stratum's rows from their mean. Merging
strata :math:`a` and :math:`b` raises it by

.. math::

   W(\mathcal N_a\cup\mathcal N_b) - W(\mathcal N_a) - W(\mathcal N_b)
   \;=\; \frac{n_a n_b}{n_a+n_b}\,\lVert\bar{\mathbf x}_a-\bar{\mathbf x}_b\rVert^2,

Ward's increase. The geo joins the stratum under the same parent (the same
region, with ``["region", "state"]``) whose :math:`W` it raises least. Only
when it is the one stratum under its parent does it join a stratum under the
next broader level. :math:`W` bounds the stratum's design cost: the squared
distances over the pairs of :math:`n` geos sum to :math:`nW`, so a random
pairing of an even number of geos into pairs of single geos costs
:math:`nW/(n-1)` on average (under every objective but ``r2``), and the
optimal design costs no more. The merged stratum is then designed like any
other, so the design equals the one obtained by naming the merged strata
directly. Its label is the tuple of the strata it took in, and
``results.merged_strata`` lists every merge. The merge reads only the
estimation window, so the blank window's residuals stay out of sample, and
the design returned is made inside the same merged strata.

Automatic selection of :math:`Q` ranges over the values the smallest stratum
supports, after any merge. Each pair reports its stratum (``pair.stratum``) and
each arm its strata's sizes (``arm_design.stratum_sizes``).

The choice between a design inside the strata and one across all the geos is
the experimenter's, and ``compare_unstratified=True`` prices it in one fit:
each arm is also designed across all its geos, at the same :math:`Q` and with
every other setting the same, and ``results.strata_price`` reports both
designs' cost on the estimation window and on the held-out window, their pair
counts, their mean program minimum detectable effects when power is computed,
and the gap the unstratified design's search certified. Both are designs made
on the estimation window, so that the held-out window is out of sample for
each. The design returned is the stratified one. When both searches prove their optima, the
unstratified design never costs more in sample, since it solves the same
problem with more admissible pairs; a search stopped at a certified gap can
return more. On the held-out window either design can be the lower, and the
held-out comparison is the one that speaks to the experiment.

*Remark.* Strata are a constraint the experimenter imposes, for instance so
that every region is represented in both treatment and control, or because
geos of different regions differ in ways the outcome paths do not show. They
are not needed for validity: the coin within each pair makes the halves
comparable in expectation with or without them.

The exact set-partitioning search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The exact solver enumerates every admissible pair and selects the optimal
exact cover by mixed-integer programming. Let :math:`\mathcal F` be the family
of admissible pairs: every subset
of the arm's geos of size :math:`2,\dots,2Q` that can be split into two
halves each of size :math:`\le Q`, each subset scored at its best such split
by :eq:`score`. Let :math:`\mathbf{M}\in\{0,1\}^{N\times|\mathcal F|}` be the geo-by-
pair incidence matrix (:math:`M_{iG}=1` iff geo :math:`i\in G`) and
:math:`c_G` the score of pair :math:`G`. The design solves the
set-partitioning program

.. math::
   :label: mip

   \min_{\mathbf{x}\in\{0,1\}^{|\mathcal F|}} \sum_{G\in\mathcal F} c_G\,x_G
   \quad\text{s.t.}\quad
   \mathbf{M}\mathbf{x} = \mathbf 1 \ \ (\text{exact cover}),\qquad
   \mathbf 1^{\top} \mathbf{x} \ge \kappa_{\min}\ \ (\text{minimum pairs}),

solved with the library's own branch and bound
(``mlsynth.utils.solvers.cover_bnb``), a compiled simplex with odd-set cuts at
the root, whose dual bound holds against rounding. ``mip_backend="highspy"``
and ``"cvxpy"`` solve the same program with a reference solver. The solver
diagnostics record which one ran.
On 82 programs PANGEO produced (pairs up to 9,730 candidates and groups of up
to four geos), both reached the same optimum, and the library's solver took
9.5 s in all against 626 s for HiGHS. Every backend solves to the optimum: the
relative and absolute MIP gaps are 0 unless ``mip_rel_gap`` or ``mip_abs_gap``
states others. HiGHS's own default relative gap, :math:`10^{-4}`, stops at any design
within 0.01% of its dual bound and reports it optimal; on 20 markets with one
outlying market it returned a design costing 281,977,490 against the optimum
281,971,264. With the reference solvers, two more steps keep the answer the
solver's best. The costs are
multiplied by a power of two that puts the largest in
:math:`[2^{29}, 2^{30})`, since HiGHS's tolerances are absolute: the same
instance with its costs multiplied by :math:`10^{-12}` gave a design 368
dearer in the original units, with both gaps at 0. And a solve that does not
end optimal is repeated once with presolve off, since HiGHS's presolve has
returned "Solve error" on a feasible model the simplex solved without it.
The exact-cover
constraint :math:`\mathbf{M}\mathbf{x}=\mathbf 1` assigns every geo to exactly one chosen
pair (no geo is trimmed). Because each :math:`c_G` is *precomputed* offline,
the objective is linear in :math:`\mathbf{x}` --- the program is a mixed-integer
*linear* program regardless of the (possibly nonlinear) per-pair cost,
which is what keeps it tractable. Within each chosen pair the two halves are
the score-minimising split, and a fair coin, drawn independently in each pair
after the pairs are chosen, decides which half is treated, as in the
supergeo design of Chen et al. (2023, section 2, p. 7). The coins come from ``assignment_seed`` (default 0): the pairs do
not depend on it, and the same seed on the same pre-period panel labels the
pairs the same way. A panel with more weeks is another panel, so the analysis
of an experiment reads the design that was launched and does not make it again
(*The launched design*, below). Each pair's coin is on
``SupergeoPair.first_half_treated`` (whether the half holding the pair's first
unit is treated) and the seed on ``results.assignment_seed``. These coins are
the randomization the permutation test below inverts.

Which pairs reach the MIP
^^^^^^^^^^^^^^^^^^^^^^^^^

The family :math:`\mathcal F` grows like :math:`N^{2Q}`: 20 geos at
:math:`Q=3` give 60,439 pairs. Handed all of them, HiGHS took 175 s on the
seasonal panel below, of which its LP relaxation took 0.2 s. The exact path
therefore reaches the optimum of :eq:`mip` in three steps
(``mlsynth.utils.pangeo_helpers.columns``).

#. Scoring. Every pair is scored at its best split in compiled code. A split's
   cost is the residual sum of squares of fitting a level to the gap between
   its halves' mean paths, a least squares problem, and it is computed the way
   such problems are solved: each geo's level is removed first (the two-pass
   algorithm; Chan, Golub and LeVeque, 1983; Bjorck, 2015, section 2.1), the
   gap is formed directly from the centred paths, its level is removed again,
   and its squares are summed. The covariate term is the difference of the
   halves' arm-centred covariate means, formed the same way. Removing the levels
   first is exact, since the fitted level absorbs any constant added to a geo's
   path. The cost is not formed from the cross-product matrix of the paths
   :math:`\mathbf{A}^{\top}\mathbf{A}` as a quadratic form: that is the method of
   normal equations, whose error grows with the square of the problem's
   conditioning (Golub and Van Loan, 2013, section 5.3.7; Bjorck, 1996,
   section 2.2.1). Geos that share a large common factor and run nearly
   parallel are exactly the case it fails on. On panels of such geos in
   clusters of two (factor :math:`10^6`, levels :math:`10^7`, noise
   :math:`10^{-2}`), that form gave the costs that decide the design relative
   errors near 0.4, some of them negative, and a design above the exact
   optimum on 14 of 16 panels, by up to 154%. Each split also carries a lower
   and an upper bound on its exact cost, the cost in exact arithmetic on the
   panel's values, from the rounding error bounds of Rump (2010, Theorem 2.1).

   Most splits are never scored. A group of :math:`m` geos has up to
   :math:`\binom{2Q-1}{Q-1}` splits (10 at :math:`Q=3`, 35 at :math:`Q=4`),
   and it needs only its cheapest split and the least of its splits' lower
   bounds. For the in-sample objective without covariates, the scorer
   bounds each split's exact cost from below through the Gram matrix of the
   paths, shifted by the geos' mean path so that a factor every geo shares
   drops out. It scores the splits from the least estimate up, and stops at
   the first split whose bound shows it costs more than the cheapest scored
   and cannot lower the least lower bound. The Gram form is the method of
   normal equations above, so it decides only which splits are scored, never
   a cost: the bound charges its rounding error in full (Rump, 2010,
   Theorem 2.1), and on a panel where that error swamps the costs nothing is
   skipped. The pool is the one scoring every split gives, bit for bit. A
   group with three splits or fewer is scored whole, the cheaper way at that
   size, so at :math:`Q=2` every split is scored. On five :math:`Q=3` arms
   of 32 to 40 geos, one split a group was scored, of about ten admitted,
   and scoring took 0.31 to 0.34 of its former time; on seven :math:`Q=2`
   arms it took 0.62 to 0.66, from the stored pool's own compiled loop and
   its cheaper calls. The scorer then took 256 groups a call, binding the
   arrays it reads once a batch instead of once a group: scoring took 0.57 to
   0.63 of that time on the five :math:`Q=3` arms and 0.65 to 0.69 on the two
   60-geo :math:`Q=2` arms.
#. Bound. The LP relaxation of :eq:`mip` is solved by column generation: it
   starts from a few pairs and adds the pairs of negative reduced cost
   :math:`\bar c_G = c_G - \sum_{i\in G}\pi_i - \sigma` until none is left,
   with :math:`\pi_i` the dual of geo :math:`i`'s cover row and
   :math:`\sigma\ge 0` that of the row
   :math:`\mathbf 1^{\top}\mathbf{x}\ge k`. Here
   :math:`k=\max(\kappa_{\min},\lceil N/2Q\rceil)`, the fewest pairs a design
   can have, since no pair holds more than :math:`2Q` geos (a Chvatal-Gomory
   cut). One LP serves every round, on the library's own simplex
   (``mlsynth.utils.solvers.cover_simplex``): a round's pairs are added to the
   LP as it stands, its point stays feasible with the new pairs at zero, and
   the primal iteration continues from the basis the round before ended at.
   Numba compiles the simplex the first time it runs, 12 to 14 s on one core
   for the first design on an empty numba cache, and keeps the compiled code
   on disk; a later process loads it in under a tenth of a second.
   An LP has more than one optimal set of duals when it is degenerate, and
   another solver stops at another of them; the bound below holds at each.
   For every design :math:`\mathbf{x}` and every pair :math:`H` in it,

   .. math::

      \sum_G c_G x_G \;\ge\; L + \bar c_H,\qquad
      L = \sum_i \pi_i + \sigma k + \sum_{G} \min(\bar c_G, 0),

   whatever the duals (Geoffrion, 1974; Lubbecke and Desrosiers, 2005). The
   bound holds for any duals only if it is evaluated without rounding against
   it (Jansson, 2004; Neumaier and Shcherbina, 2004), so the reduced costs are
   formed from the costs' lower bounds less their own rounding, and :math:`L`
   is summed with its rounding subtracted and rounded down.
#. Elimination. A pair with :math:`\bar c_G > z - L` is in no design cheaper
   than :math:`z`, so the MIP needs only the pairs with
   :math:`\bar c_G \le z - L` (reduced-cost fixing; Nemhauser and Wolsey, 1988,
   section II.1.4). The first MIP takes the pairs of least reduced cost and a
   fixed design's pairs. When the best design so far costs :math:`z` and a pair
   left out has :math:`\bar c_G \le z - L`, the next MIP takes the pairs up to
   the smaller of :math:`z - L` and the reduced cost of a set four times larger,
   so a first design far above the optimum does not admit almost every pair at
   once (at 24 geos it admitted 189,950 of 190,026, and the MIP took 795 s). The
   search ends when every pair left out has :math:`\bar c_G > z - L`, or the MIP
   has every pair. With :math:`z` the sum of the design's upper bounds and the
   margin compared exactly, every design whose exact cost is at most the
   returned design's is in the last MIP; that MIP's optimum is on the computed
   costs, to the solver's tolerances.
#. Search before the MIP. Before any MIP, a depth-first search over exact
   covers (Knuth, 2000) looks for the design and its proof together
   (``mlsynth.utils.pangeo_helpers.cover``). It branches on the geo with the
   fewest pairs that still fit it, tries those pairs cheapest first, and drops
   a partial design whose bound reaches the best design's upper bound. The
   bound is the chosen pairs' lower bounds, plus the duals :math:`\pi_i` of the
   geos still uncovered, plus the number of pairs still to place times
   :math:`\sigma + \min_G \bar c_G`, taken at the fewest or the most pairs
   that can still be placed, whichever is smaller: the Lagrangian bound of what
   remains, at the root duals. Every comparison subtracts its own rounding
   error. It searches only the pairs the elimination keeps for the upper bound
   :math:`z` of a first design, found by a short search over the pairs of least
   reduced cost. By default that short search is the only one before the
   proof, which starts from its design as it is: on 59 arms of 24 to
   64 geos a longer search over every pair kept (1.5 million pairs placed)
   and the window search below proved the same optima in 802 s, against
   333 s for the short search alone, both measured with POPMUSIC (below)
   improving the design before the proof. POPMUSIC now waits for a proof
   stopped by its cap: on 38 simulated seasonal arms of 32 to 80 geos at
   :math:`Q=2` the proof from the short search's design took 208 s in all,
   against 299 s for POPMUSIC and the proof from its design, at the same
   optima. The short search is capped,
   so it can end with no design on an arm that has one (two of 40 simulated
   seasonal panels of 80 geos at :math:`Q=2`, none of 120 panels of 24 to 60).
   The proof then starts from consecutive pairs of geos, a design of every
   arm, after POPMUSIC has improved it: on a 120-geo panel this returned a
   design within a certified 5.17% in 283 s. The search runs with
   ``mip_backend="auto"``; naming ``"mlsynth"``, ``"highspy"`` or ``"cvxpy"``
   asks for that MIP and skips it.
#. Window (off by default). With the window's budget set
   (``cover.WINDOW_NODE_LIMIT``, 0 by default) and the longer search's cap
   (``cover.SEARCH_QUICK_LIMIT``, 0 by default) stopping it, the window the first
   MIP would solve (the pairs of least reduced cost and a seed design) is
   searched by the same exact-cover search, from the quick search's design: it
   finds the window's best design or proves the window holds nothing better,
   in a fraction of the MIP's time. The window search runs the same search for
   as many nodes as the pairs it would otherwise re-solve LPs over, and at
   most 1.5 million. If that does not prove, it branches once on the geo with
   the fewest pairs and gives each branch an LP of its own: the root LP with the branch's pair fixed at 1 and
   every pair meeting it at 0. Only bounds change, so each branch's LP starts
   from the root LP's optimal basis, which stays dual feasible (Koberstein,
   2005, chapter 1), and from its inverse, is solved by the library's dual
   simplex, and stops as soon as its bound reaches :math:`z`; its duals then
   guide that branch's search. Both stages add
   clique inequalities: sets of pairs that pairwise share a geo, so a design
   holds at most one of them. These are separated from the LP solution by the
   root-vertex scheme of Marzi, Rossi and Smriglio (2019), at most one clique
   per vertex, since listing every maximal clique is prohibitive (Atamturk,
   Nemhauser and Savelsbergh, 2000): a graph on :math:`m` vertices can have
   :math:`3^{m/3}` of them (Moon and Moser, 1965, Theorem 1). A clique with no
   chosen pair and no pair that still fits adds its dual to the bound. The
   rounds that separate them keep one LP on the library's simplex: a round's
   cliques are rows added to it, and the dual iteration goes on from the
   basis the last round ended at.
#. The proof. The better design's upper bound :math:`z` is the incumbent of the
   proof, run before any MIP over the pairs that bound keeps
   (``mlsynth.utils.pangeo_helpers.vtree``). It enumerates exact covers as the
   search above does, but bounds every partial design by its own problem: the
   Lagrangian bound of the pairs left, the geos left and the cardinality row,
   at multipliers the volume algorithm improves from the parent's (Barahona and
   Anbil, 2000), at most 50 steps a node and stopping as soon as the bound
   reaches :math:`z`. The step grows by 1.3 after a step that raises the bound
   and halves after two in a row that do not, where Barahona and Anbil (2002)
   grow it by 1.1 and cut it by 0.66 after twenty: their rules serve
   thousands of steps toward the LP optimum, and a node here has fifty. From
   the optimum, on seven :math:`Q=2` arms and five :math:`Q=3` arms, these
   rules placed 0.62 to 0.83 of the nodes with 0.56 to 0.89 of the work, and
   with the step's passes fused the proof ran 1.30 to 2.05 times as fast.
   Each partial design's groups are then read from a packed copy made once
   per node: the group's cost in one array and its markets as 16-bit places
   among the markets left, four to a 64-bit word. The steps are the same, bit
   for bit, in about half the time at :math:`Q=2`: the whole design on a
   120-market seasonal panel took 242 s against 456 s, and on a 90-market one
   215 s against 393 s. At :math:`Q=3` the proof from the optimum takes 0.66
   to 0.89 of the time it took before. One packed tree serves every
   :math:`Q`, so a run that designs :math:`Q=2` and a larger :math:`Q` in one
   process, as the automatic choice of :math:`Q` does, compiles it once.
   The packed tree takes longer to compile: on an empty numba cache the
   first design of a small arm takes about 1 s longer than before (a median
   of 0.9 s over twelve test arms of 20 to 60 markets), once, since numba
   keeps the compiled code on disk. The root duals go stale with depth: on a 24-geo
   :math:`Q=4` arm they leave the bound 22% under the optimum one level down,
   where the partial design's own LP is 0.75% under it. At every node a pair
   whose reduced cost would lift the bound past :math:`z` is dropped for the
   rest of that branch (Nemhauser and Wolsey, 1988). Each volume step prices
   only the pairs whose reduced cost can turn negative given how far the
   multipliers have moved since the last pass over all of them, with both
   evaluations' rounding allowed for, so every step is the one that pricing
   every pair would take, bit for bit, at about half the time (8.5 s against
   15.9 s on a 40-geo :math:`Q=3` arm). The bound is computed in
   floating point with its rounding subtracted, and tested against exact
   rational arithmetic. A proof that ends within its cap (5 million nodes, and
   at most the search's node limit) proves the design optimal; one the cap
   stops leaves the MIPs to run as they would without it. From the optimum,
   on one thread, it proved a 40-geo :math:`Q=3` arm in 17.5 s, where the
   search above with the root duals took 573 s.
#. Partial designs over the same geos. A design's cost is a sum over its
   groups, so two partial designs that cover the same geos with the same
   number of groups have the same completions: {A, B}{C, D} and {A, C}{B, D}
   need one subtree between them, not two. The proof keeps, for each set of
   covered geos and number of groups it reaches, the least upper bound on the
   cost of a partial design that reached it, and does not search a partial
   design whose lower bound reaches that entry; the earlier one's subtree has
   already been searched against a target no lower than the current one. The
   state is the one Langlois-Remillard et al. (2026, section 3.3) use to prove
   polyomino fences optimal, which records the pieces placed and not their
   order for the same reason. The number of groups is part of the key because
   the cardinality row's completions depend on it. On the GeoLift A/A panels
   of the next item it placed 5 to 28% fewer nodes on the four panels proved
   with no gap, which took 23.9 s against 31.1 s, with the same designs and
   bounds.
#. The number of groups (``count_split``, on by default). Every design has at
   least :math:`k = \lceil N/2Q \rceil` groups, so it has exactly :math:`k`
   or at least :math:`k+1`, and the proof can search the two kinds apart
   (the disjunction Vanderbeck, 2000, eq. 14, branches on). A design of
   exactly :math:`k` groups can use only groups of :math:`N - 2Q(k-1)` to
   :math:`N - 2(k-1)` geos: at 32 geos and :math:`Q=2` every group of such a
   design has four geos, so that side's search drops every pair and triple,
   and its bound, taken over fewer groups, is never lower. Designs of more
   groups are bounded first at the root's multipliers, by :math:`L + \sigma`
   for the cardinality row's multiplier :math:`\sigma`, and then by their
   own linear program. That program's cardinality row carries a slack priced
   at :math:`2^6` times the incumbent's cost, so it has a solution even when
   no fractional cover reaches :math:`k+1` groups, and its multipliers then
   bound every such design above the incumbent's cost (the certificate of
   infeasibility of Neumaier and Shcherbina, 2004, section 4, in the form of
   a bound). The program is solved on the library's own simplex, the slack a
   column of no geo: on 39 arms of 24 to 32 geos where both kinds are
   searched it took 72.2 ms in all against 257.7 ms for the ``scipy`` call
   it replaced, with bounds equal to 1.4e-10 of their size. A gate reads the
   root's linear program and splits only where it can pay: not when every
   surviving group fits a design of :math:`k` groups (at 90 geos and
   :math:`Q=2` sizes 2 to 4 all do, and the split cannot change the proof),
   not when the root's solution already lies among those groups, and with
   the :math:`k` side alone when the root's multipliers rule out every design
   of more groups. On the four 32-geo GeoLift windows at :math:`Q=2` the
   split's proof placed 305, 22, 15 and 149 nodes where the unsplit proof
   placed 440,373, 387, 252 and 64,569, and on one thread the solve took
   0.93 s against 3.10 s on window 4 and 0.61 s against 1.27 s on window 15,
   with the same designs. On seasonal panels of 20 to 60 geos the gate left
   the proof unsplit, searched the :math:`k` side alone or split with small
   effect, and each solve's time stayed within the spread of repeated runs
   of the same code. ``count_split=False`` restores the unsplit proof; the
   solve report's ``count_split`` names the gate's decision.
#. Odd-set cuts (``odd_set_cuts``, on by default). Every geo lies in exactly
   one group of a design, so for a set :math:`S` of an odd number of geos the
   groups' intersections with :math:`S` sum to :math:`|S|`, and at least one
   group meets :math:`S` in an odd number of geos. Every design satisfies

   .. math::

      \sum_{G \,:\, |G \cap S| \text{ odd}} x_G \ge 1,

   and the root's linear program need not. With three geos A, B and C and the
   pairs {A,B}, {B,C} and {A,C} each at one half, the program covers every geo
   once, while each pair meets {A,B,C} in two geos, so the cut of that set
   reads 0 on the left. For pairs these are the odd-set constraints of
   Edmonds' (1965) description of the matching polytope. The stored path
   separates them from the root's solution over the integers modulo 2: a set
   that every group of the solution's support meets in an even number of geos
   is a vector of the null space of the support's incidence rows, and one with
   an odd number of geos is violated by 1, the most a cut can be. The rows are
   reduced to echelon form as integers of one bit a geo, so a row operation is
   one exclusive or. The sets are added as rows and the program re-solved, for
   up to 20 rounds, and then the groups whose reduced cost the new multipliers
   take below zero enter it; the two steps alternate until neither finds
   anything, at most 20 times. The bound is the Lagrangian bound at the new
   multipliers, by the same weak duality as the root's, with its rounding
   bounded the same way. A cut's multiplier is never negative, so the cuts
   can lower a group's reduced cost by at most the sum of their multipliers.
   The pricing of each round first forms a group's reduced cost without the
   cut rows; a group for which that, less the sum, still clears the entry
   threshold by more than the rounding of the terms involved (Rump, 2010,
   Theorem 2.1) is skipped, and only the groups kept have their parities
   formed and the cut multipliers subtracted. A skipped group could not have
   entered, so the rounds return what they would without the test.
   The cut program is formed once, when the first stage
   asks for it (the start search, POPMUSIC, the proof or the certificate),
   over the groups whose root reduced cost leaves them below that stage's
   incumbent, so its bound holds for every design below that incumbent. A
   group is then kept only when both the root's reduced costs and the cut
   program's admit it; the proof and the certificate bound each path by the
   cut program's reduced costs and bound; and the number-of-groups split
   bases its second side on the cut program's bound and cardinality
   multiplier. When the start search's first window holds no design, the
   window is searched again ranked by the cut program's reduced costs.
   Measured on one thread for every library, each version alone on one core:
   on the ten slowest of 40 fits to draws 15 to 24 of the 28-geo synthetic
   generator of the OSD package (https://github.com/shawcharles/osd), with
   total outcomes, at :math:`Q=2` and 3, with and without covariates, the ten
   solves took 4.5 s against 820 s in one process, every one proved optimal where
   four had stopped at certified gaps of 9% to 100%, and two of those four
   returned designs 0.03% and 0.41% cheaper. On the other 30 fits the
   designs were the same and the solves took 5.85 s against 7.33 s with the
   cuts off, in one process; where cuts form at :math:`Q=2` the phase itself
   costs 1.3 to 9.5 ms of a solve of 20 to 390 ms, 19% to 48% of it in
   the solves of the cut program. That program is solved as the root's is,
   on the library's own simplex, as one LP kept through the phase: a cut is
   a row added to the LP as it stands, after which the dual iteration
   continues from the basis the last solve ended at, and the groups priced
   in are columns added to it, after which the primal iteration does. On
   the 30 fits the phase took 0.83 of its time under one HiGHS model
   started from its last basis the same way, and the program's solves 0.60,
   with the same optimum on every fit. On the six
   trajectory panels at :math:`Q=2` (the four 32-geo GeoLift windows and
   seasonal panels of 40 and 60 geos) the cuts closed 3% to 37% of the gap
   between the root bound and the optimum, at a phase of 4 to 18 ms; the
   solve took 0.72 s against 1.81 s on window 6, where the start search now
   finds a design without the first MIP, and on the other five the design
   was the same, the proof placed within 0.2% of main's nodes, and the times
   lay within the spread of repeated runs. At 90 geos and :math:`Q=2`, and at
   :math:`Q=3` on the seasonal and GeoLift trajectory panels, the root's
   solution admits no odd set, and the phase ends after one elimination,
   before any program is solved, in 0.1 to 0.3 ms. ``odd_set_cuts=False``
   restores the root's program alone; the solve report's ``odd_set_status``,
   ``odd_set_cuts`` and ``odd_set_bound`` give what the phase did.
#. A stated gap. ``mip_rel_gap`` and ``mip_abs_gap`` bind these searches as
   they bind the MIP. With an incumbent of upper bound :math:`z`, every search
   prunes, eliminates and fixes against the target
   :math:`T(z) = z - \max(r|z|, a)` instead of :math:`z`, for the relative gap
   :math:`r` and the absolute gap :math:`a`. A design found below its
   incumbent becomes the incumbent and moves the target. A search that ends
   has proved that no design costs less than the target of its last
   incumbent, so it reports the lower of that target and its lowest leaf
   bound as the dual bound, and the design is within the gap of the optimum.
   When the target lies under the root bound, no pair fits under it and the
   first design is returned at once, with the target as its bound. The
   certify rounds below the target search exactly and only the last round
   takes the gap. POPMUSIC searches exactly. With both gaps 0 (the default)
   the path is the exact search, node for node. On the five slowest panels
   of the GeoLift A/A study (designs drawn where no treatment is applied; 32
   markets, :math:`Q=2`, 60 periods, one thread) the five solves took 414 s
   with no gap, 293 s at a 2% relative gap, 79 s at 5% and 58 s at 10%.
   Every design lay within its gap, and the slowest panel,
   which reached the node cap without a gap and returned a design certified
   within 1.87%, proved a design 0.50% cheaper at 2%.
#. A stop at the data's resolution (``noise_stop_block``, off by default).
   A design's cost is a sum over the estimation window's periods, so the
   difference between two designs' costs has a standard error from the
   window's own variation, and two designs closer than that are designs the
   window cannot tell apart. With ``noise_stop_block`` set to a block length
   :math:`L` (7 for daily data with a weekly cycle, 1 for weekly data), the
   search measures this for the design the proof starts from (POPMUSIC's
   design, where POPMUSIC ran before the proof). Its neighbours are the
   designs one two-market swap away:
   a market of one group traded for a market of another, each group keeping
   its size. Each group keeps the split into halves it has on the whole
   window, and the window's first :math:`B = \lfloor T/L \rfloor` blocks of
   :math:`L` consecutive periods are left out one at a time; every group's
   gap is refit on the periods left and scaled to the whole window. Each
   neighbour's cost difference is so recomputed :math:`B` times, and its
   standard error is the spread of the :math:`B` recomputations about their
   mean, scaled by :math:`(B-1)/B` (the jackknife; for a mean it is the
   sample standard error). The design's noise is the median of these
   standard errors over the tenth of its neighbours with the smallest cost
   differences, the ones the search has to rule out. The proof and the
   certify rounds then close an absolute gap of two noises (a larger
   ``mip_abs_gap`` is kept), so the design returned is within two noises of
   the optimum, and ``mip_reports`` carry ``noise_se`` and ``noise_gap``.
   On the five GeoLift studies above, with blocks of seven days (eight
   blocks of the 60 periods), the noise was 1.9 to 2.9% of the design's cost.
   The five solves took 39 s with the stop against 258 s without it. Three
   designs were the gap-0 design and two were 1.6% dearer, each within its
   two noises. The slowest study, which reached the node cap without the
   stop and returned a design certified within 1.38%, was proved within its
   two noises in 29 s against 227 s.

The LP bound is weak on this problem: on the seasonal panels below it lies 14
to 33% under the optimum. At 20 geos and :math:`Q=3`, without the cut on
:math:`\mathbf 1^{\top}\mathbf{x}` the gap is 42.8%, and subset-row cuts
(Jepsen, Petersen, Spoorendonk and Pisinger, 2008) moved it only to 39.6%. When
:math:`2Q` does not divide :math:`N`, the LP covers the arm with a fractional
:math:`N/2Q` of the cheap largest pairs, and the cut halves the gap, to 22.0%;
the 130 clique inequalities of the second search close 26.9% of what is left,
to 16.1%. Even so, the last
MIP holds at most one pair in twelve, and at 28 geos one in 137. One arm of the
seasonal panel (``make_seasonal_sales_panel``, 60 periods, a 42-period
estimation window), with the optimum the same in every row both paths ran:

.. list-table::
   :header-rows: 1

   * - :math:`Q`
     - geos
     - pairs
     - every pair to the MIP
     - pairs in the last MIP
     - this path
   * - 2
     - 16
     - 2,500
     - 0.87 s
     - 208
     - 0.12 s
   * - 2
     - 18
     - 4,029
     - 2.4 s
     - 209
     - 0.75 s
   * - 2
     - 20
     - 6,175
     - 2.9 s
     - 210
     - 0.60 s
   * - 3
     - 14
     - 6,461
     - 4.7 s
     - 207
     - 0.08 s
   * - 3
     - 16
     - 14,876
     - 13.8 s
     - 208
     - 0.16 s
   * - 3
     - 18
     - 31,161
     - 40.4 s
     - 209
     - 0.25 s
   * - 3
     - 20
     - 60,439
     - 179.5 s
     - 643
     - 5.7 s
   * - 2
     - 30
     - 31,900
     - not run
     - 396
     - 6.7 s
   * - 3
     - 24
     - 190,026
     - not run
     - 1,100
     - 22.6 s
   * - 3
     - 28
     - 499,149
     - not run
     - 3,654
     - 56.5 s

The full path's time is enumeration in Python plus the MIP over every pair;
HiGHS's time on it varies between runs (13 s and 40 s at 16 geos). Scoring every pair
from the centred data takes 0.9 s of the 56.5 s at 28 geos; the MIPs take 55 s.

The search before the MIP replaces those MIPs where it finishes. On the same
panel (one arm, 42 estimation periods, single-threaded), the whole solve,
scoring and LP included, with the same optimum from both:

.. list-table::
   :header-rows: 1

   * - :math:`Q`
     - geos
     - search first
     - MIPs only
   * - 3
     - 24
     - 0.6 s, proved
     - 21.1 s
   * - 3
     - 28
     - 4.5 s, proved
     - 46.8 s
   * - 3
     - 32
     - 15.0 s, proved
     - 75.8 s
   * - 2
     - 30
     - 0.1 s, proved
     - 5.6 s
   * - 2
     - 40
     - 15.4 s, proved after the first MIP
     - 18.7 s
   * - 2
     - 50
     - 38.0 s, capped
     - 27.0 s

Its bound does not tighten as it goes deeper, where HiGHS re-solves the LP and
adds cuts at every node, so it loses where many designs lie between the bound
and the optimum. At :math:`Q=2` and 50 geos the root bound is 8.4% under the
optimum, and the proof needed 10 million nodes even when started from the
optimum (32.8 s). With 200 million nodes for the proof, that arm proves in
34.0 s against 42.1 s for the MIP loop, and a 40-geo :math:`Q=3` arm in
873 s, where the MIP loop's fifth MIP passed 1,800 s. A capped search does not
pass its design to the MIPs: on the 50-geo arm that made HiGHS take 58 to 64 s
over the same pairs, against 26 to 29 s without it.

Past about 60 geos at :math:`Q=2` a proof does not finish: the LP bound sits
8 to 26% below the optimum, and each percent of that gap the proof closes
costs about 13 times the nodes of the one before. A proof stopped by its cap is
therefore followed by the iterative cutoff (Lichau, Dupas and Francois, 2026):
each round searches for a design below a cutoff :math:`L(1.01)^e`, and a round
that finds none proves that every design costs at least that much. The first
two rounds take :math:`e = 1` and :math:`e = 2`. Each round starts its search
again, and a round stopped by its budget proves nothing, so from the third
round on the cost of a step is predicted from the two rounds before it, as the
exponential through their group visits (or their node counts). The round goes to
the last whole step predicted to cost at most 16 times the round before it, or
to the best design's cost when that is nearer. When the rounds each cost 16
times the one before, those below the last cost 7% of it in all; at 1% steps
whose cost doubles they would cost as much as it. The step is taken when it is
predicted to fit what is left of the budgets. Otherwise the round
searches below the cutoff predicted to use 0.8 of what is left, or takes the
next 1% step when that fits and is higher, or when no cutoff fits that share;
and when less is left than the last round used, no round is sized, since a round
that starts its search again cannot finish on less than the one below it used.
A step that fits can also be the last round the budgets hold. When it would
leave too little for the round after it (the next step, or the round at the
best design's cost when that is nearer) and for any cutoff fitted above it, the
rest of the budgets would go to no round, and the same prediction says so
before the step is run. The round then searches below the cutoff predicted to
use 0.8 of what is left. That cutoff lies above the step, by at most
:math:`\ln 1.8 / \ln g` of a step when a step costs :math:`g` times the one
before (0.22 of a step at :math:`g = 15`), and when it reaches the best
design's cost the round is the one at that cost. On a simulated 120-geo arm at
:math:`Q=2` with the default limits, four whole steps left 174 billion of the
rounds' 180 billion group visits and the fifth was predicted at 83 billion: it
fits, and nothing fits after it. Run as a whole step it proved every design at
least 8.7300, and the arm was returned 2.30% above that bound; the optimum,
8.7345, lay 0.05 of a step higher. Sized to the budgets, the fifth round
searches below 8.7467, finds the optimum and proves it, with 115 billion
group visits in the rounds where the whole steps and the searches after them
used 130 billion. The sized round has a cost of its own: an arm whose
optimum lies under the whole step is proved by either round, and the sized
one searches under a looser cutoff until it meets the optimum: up to 30% more
group visits, 8% on average, on 60- to 80-geo arms whose limits were cut near
their need. An arm the sized round does not prove spends group visits the whole
step would have left: on a second 120-geo panel, 196 billion against 146
billion, for a bound 0.19% higher and a gap of 5.39% against 5.57%.
When :math:`L` is zero or
negative, every cutoff :math:`L(1.01)^e` lies at or below :math:`L` and proves
nothing the LP bound does not, so one round searches below the best design with
the whole budget. :math:`L \le 0` is the exact bound when the optimum is zero
(duplicate geos), and its sign is rounding noise when the optimum is too small
for the LP to resolve next to the other groups' costs. If a round reaches the best
design, the design is optimal; if the rounds end first (at ``certify_node_limit``,
1,000,000,000 nodes by default and 12 million in ``columns.solve_exact``, or at
``certify_work_limit``, 200 billion group visits by default), the best design is returned with the gap the rounds certified, and a
``PangeoCertifiedGapWarning`` says so and names the limit. On a 120-geo
:math:`Q=2` arm with 500,000 nodes, three whole steps proved every design at
least 3.03% above :math:`L` within 83,000 nodes; the fourth step was predicted
at 1.06 million with 417,000 left, and the round fitted in its place proved
3.61% with 339,000 nodes (333,000 predicted). The
prediction is exact where each step costs a fixed multiple of the one before.
Elsewhere it can miss, so a larger budget is not guaranteed a higher bound: it
may try a higher cutoff and be stopped where a smaller budget finished a lower
one. The round sized to the budgets adds a bounded case of the same kind: a
budget that holds a round after a step runs the step, and can end up to
:math:`\ln 1.8 / \ln g` of a step under a smaller budget whose round was sized.
The per-arm diagnostics report the rounds as ``certify_rounds`` and
``certify_nodes``, and the rounds below a fitted cutoff as ``certify_fitted``.
``certify_node_limit=0`` leaves a capped proof to the MIP loop instead.

The rounds run on nine tenths of their two limits. Their cutoffs start from the
LP bound, so when the limits end them the costs between the last cutoff and the
best design have not been searched from that design. The remaining tenth pays for
one closing search there: the same tree, below the best design's own cost, over
the groups that cost admits. It can only improve the design, and when it finishes
it proves the best one. On six simulated 120-geo arms at :math:`Q=2` it improved
four of the designs, by 1.1% to 1.6%. A round that itself reaches the best
design's cost takes the whole of what is left, and no closing search follows it;
none follows either when the proof before the rounds had already searched below
that cost and stopped. The diagnostics report it as ``certify_closing``: ``off``,
``none`` (nothing better met), ``better`` or ``proved``.

A 1% step that is not predicted to finish is not run as a round. A search for a
design below its cutoff, the scout, takes its place, stopped after a tenth of the
limits at most. That cutoff is the lowest one not yet proved, so few groups
are admitted, and a design found there is within 1% of the bound. It is reported
as ``certify_scout``, with the same four values. The rounds and the two searches
differ in the bound each node gets: a round is run to finish and takes 200 steps
of the volume method a node, which leaves fewer nodes to visit, while the scout and the
closing search take 50 and reach more nodes on the same work.

When nothing is kept back for those two searches (the proof before the rounds
had already searched below the best design's cost), the rounds have both limits
whole, and they can end with part of them unspent: less is left than the last
round used, so no further round can finish. One more round, the tail, then
runs with all that is left. It looks for a design. A higher cutoff holds the
optimum more often, and the round then covers less of its tree before the
limits stop it: with a step costing :math:`g` times the one before, a round
:math:`x` steps above the last cutoff is stopped after a share of its tree that
falls as :math:`g^{-x}`. The tail searches :math:`2 / \ln g` of a step above
the last cutoff, where the two rounds before predict :math:`e^2` times the last
round's use: 0.8 of a step at :math:`g = 12`. The limits are expected to stop
it, since a round that holds the optimum costs at least the round below it,
and stopped it proves nothing; a design it finds is kept, and lies within that
distance of the bound. It is counted in ``certify_rounds``.

The distance is measured, not derived. On 18 simulated arms of 60 to 80 geos at
:math:`Q=2`, each run at 11 work limits with the rounds started from a design
the stages before them had not improved (198 runs), the tail ran in 59, and at
1, 1.5, 2, 2.5 and 3 over :math:`\ln g` it found a design in 22, 28, 35, 30 and
19 of them. In the third of the runs whose optimum was nearest the last cutoff
the count did not depend on the distance up to 2.5 (11, 11, 12 and 11 of 19);
in the third whose optimum was farthest, the cutoff at 1 was below it in 17 of
the 21 (1, 7, 11 and 8 designs). A step multiplied the cost by 1.8 to 3.9 on these arms; at the growth of
120 geos, 9 to 15 a step, the distance is carried over from them and not
measured. At :math:`2 / \ln g` the limits stopped the tail in all 59 runs, and
in 35, on 9 of the arms, it had found a design by then: the gap went from
14.7% on average to 0.96% (0.01% to 2.7%). In the other 24 it found none and
the gap stood. The bound was the same in every run. The runs where it ran
spent 1.27 times the group visits in the rounds (1.11 to 1.86 times): the part
of the limit the rounds had left, 20% of it on average. With a share kept back
the scout and the closing search look for the design, and the tail does not
run: put in the scout's place on 17 of the arms, at :math:`1 / \ln g`, it
bettered the gap in 2 runs of 28 and worsened it in 1. On the two 120-geo
panels above, at the default limits, a share is kept back and the tail does
not run.

A certified gap has two parts: how far the design sits above the optimum, and how
far the bound sits below it. Before the rounds, POPMUSIC (partial optimisation
under special intensification conditions; Bijiga, Warwicker and Rebennack, 2026)
lowers the first part. Each pass forms clusters of the design's groups: every group
seeds one, made of the seed and the groups nearest it by the average path of their
geos, up to a size. Each cluster is solved again exactly: every way of covering the
cluster's geos with groups is searched by the same tree, and a cover is kept only when
its rigorous upper bound is below the cluster's, so the design never gets worse. The
groups a cover brings in seed clusters of their own, and a cluster searched before
with no cover found is not searched again. The clusters grow after each pass, while
they stay smaller than the arm.
``popmusic_node_limit`` (12 million nodes by default) caps the work, counted in
nodes so the result is the same on every machine; 0 skips it. It runs on the
design of a proof stopped by its cap. It runs before the proof only when no
search holds a design, so that the proof would start from consecutive pairs of
geos, and then again after a capped proof that holds a different design.

A design the short search holds starts the proof as it is. The search's design
stood at most 36% above the optimum on 68 arms at :math:`Q=2` (median 7%):
38 simulated seasonal arms of 32 to 80 geos, ten GeoLift windows, and 20 panels
of markets of mixed sizes (Walmart stores, retail municipalities, and seasonal
paths at lognormal levels). The proof from it visited fewer groups than POPMUSIC
and the proof from POPMUSIC's design on 63 of them, at the same optimum on every
one: 0.63 of the visits on the seasonal arms, 0.59 on the mixed sizes, and 0.03
on the GeoLift windows. On the 22 seasonal arms where POPMUSIC ended on the
optimum, the proof from the optimum still took 43% (the median) of the visits
of the proof from the search's design, and POPMUSIC took 1.1 times those visits.
At 90 seasonal geos the proof from the search's design ended in 172 s, where
POPMUSIC first spent its whole budget, the proof from its design stopped at its
cap, and the solve ended in 492 s. At 120 geos neither order ends with a proof.
On four seasonal panels both certified the same lower bound, the proof first in
2 to 3% fewer visits, and the design returned was within 1% of the other
order's cost: costlier on three panels (certified gaps of 2.30, 5.57 and 5.10%
against 2.09, 5.45 and 4.40%) and cheaper on one (4.74% against 5.30%). Five
seasonal arms took more visits with the
proof first, 1.03 to 1.41 times as many, and the slowest of them took 25.1 s
against 13.1 s (70 geos).

An earlier version ran POPMUSIC before every proof. Its start designs came out
of capped searches; on 75-airport :math:`Q=2` arms of very different sizes the
best of them was 18 to 92% above the optimum, and POPMUSIC took each of seven to
the optimum. Run before the proof on a 120-geo :math:`Q=2` arm it took the start
design from 10.033 to 8.991 with its whole budget, and the arm was returned
within a certified gap of 3.9% after 81 minutes on one thread. Where it ends
depends on where it starts: the best design known for that arm is 8.928.
The per-arm diagnostics report it as ``popmusic_start`` (the
bound it started from), ``popmusic_passes``, ``popmusic_subproblems``,
``popmusic_improved`` and ``popmusic_nodes``.
A run before the proof is reported as ``start_popmusic_start``,
``start_popmusic_upper``, ``start_popmusic_passes``,
``start_popmusic_subproblems``, ``start_popmusic_improved`` and
``start_popmusic_nodes``; those keys are absent when the proof started from a
search's design.

``results.mip_reports`` records the pairs scored (``columns_scored``), the
pairs in the last MIP or the search (``columns_solved``), the bound :math:`L`
(``lagrangian_bound``), and what the search did (``search``: ``"proved"``,
``"node_limit"``, ``"certified"`` or ``"off"``)
with the pairs it placed (``search_nodes``). When it proved the design,
``backend`` is ``"search"``, ``dual_bound`` a lower bound on the optimum and
``proven_gap`` the certified gap. When the certify rounds ended first, ``search``
is ``"certified"``, ``status`` is ``"certified_gap"``, and ``dual_bound`` and
``proven_gap`` hold the bound the rounds proved and the gap from the design to
it. The per-arm diagnostics add the LP's rounds and value,
the MIPs solved, and the seconds spent scoring, on the LP and in the MIPs. An
arm with more than 20 million admissible pairs is designed by the clustering
heuristic instead, with a warning (see Forming the supergeos).

Per-pair objectives
^^^^^^^^^^^^^^^^^^^^

The ``objective`` argument selects the per-pair cost :math:`c_G`; every
choice leaves :eq:`mip` a linear program. Writing :math:`g_t` for the gap
of a candidate split and :math:`\bar g` for its estimation-window mean,

* ``"trajectory"`` (default) --- the sum of squares
  :math:`\sum_t (g_t-\bar g)^2` of the gap between the halves' paths, once
  its mean is removed. It is in the outcome's squared units, so pairs that
  move more weigh more and the design prioritises making large markets
  parallel. ``"ss_res"`` (for the residual sum of squares) is its earlier
  name: it is still accepted, and is stored and reported as
  ``"trajectory"``. The next two objectives are variants of this one.
* ``"r2"`` --- the scale-free criterion

  .. math::

     1-R^2 = \frac{\sum_t(g_t-\bar g)^2}{\tfrac12\big(M_A+M_B\big)},
     \qquad M_A = \sum_t(\bar Y_{A,t}-\overline{\bar Y_A})^2,

  the pair's score over the average movement of its two halves, where a
  half's movement :math:`M` is the sum of squares of its mean path about
  its own mean. Every pair counts equally, whatever its size. The average
  is over both halves because a coin decides which one is treated:
  dividing by one half's movement alone, as Forward DiD's :math:`R^2`
  divides by its one treated unit's, would give the same pair two values.
  :math:`R^2` is 1 when the halves run parallel, :math:`-1` when one half
  moves and the other stays flat, and never below :math:`-3`, the value for
  two halves that mirror each other. With pairs of single geos
  (:math:`Q=1`), an even number of geos and no covariate or distance term,
  the design this objective returns has the highest mean reported
  ``parallelism_r2`` of every pairing.
* ``"weighted"`` --- a recency-weighted residual SS
  :math:`\sum_t w_t (g_t-\bar g_w)^2`, the level removed at the weighted mean
  :math:`\bar g_w`, with weights :math:`w_t=\rho_{\mathrm{dec}}^{\,T_0-1-t}`
  (``recency_decay``), up-weighting the recent pre-period closest to the
  experiment.
* ``"supergeo_total"`` --- the objective of the Supergeo paper (Chen,
  Doudchenko, Jiang, Stein and Ying 2023), the squared difference between
  the halves' totals over the estimation window :math:`\mathcal E`,
  :math:`\big(\sum_{i\in A}\sum_{t\in\mathcal E} Y_{it} - \sum_{i\in B}\sum_{t\in\mathcal E} Y_{it}\big)^2`.
  Sums over markets, no level shift and no trajectory: the level is what
  it balances, and two markets with equal totals score as a perfect match
  whatever their shapes. It is the baseline the three objectives above
  are compared against. With pairs (``max_supergeo_size=1``) the optimal
  design pairs the markets in sorted order of their totals, neighbour with
  neighbour, and PANGEO designs it that way (see Pairs, below). Groups
  (:math:`Q\ge 2`) have no such order: deciding whether markets can be
  split into triples whose halves have equal totals is already NP-hard
  (Chen et al. 2023, section 3.1, Theorem 5, p. 13). PANGEO designs them on
  its exact path, the root LP, the search and its proof, as under the other
  objectives, with each half at most :math:`Q` markets. The paper caps the
  group instead, at :math:`u` markets split any way (section 3, p. 12, with
  :math:`u=4` in its section 4). At :math:`Q=2` the two admit the same
  groups, and differ on a group of four: PANGEO splits it two against two,
  and the paper also allows one against three. The noise stop
  (``noise_stop_block``) is refused under this objective, since it estimates
  the cost's noise from blocks of periods, and a squared difference of
  totals is not a sum over periods.

The per-pair ``gap_variance`` and ``parallelism_r2`` reported on the result
are always the unweighted quantities of :eq:`score` and of the ``"r2"``
criterion above, so designs from different objectives are comparable on a
common yardstick. Neither depends on the coin: the same design reports the
same numbers under every ``assignment_seed``. In a design of groups of
three supergeos (``supergeos_per_group=3``), ``parallelism_r2`` is 1 less
the group's ``gap_variance`` over the average movement of its three
supergeos. Both are measured on the weeks the design read;
``results.held_out_parallelism`` has the weeks it did not (see *Parallel on weeks
the design did not read*, below).

Pairs: a closed form and a matching
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With :math:`Q=1` every supergeo is one geo, so a design of an arm is a
perfect matching of its geos, and :eq:`mip` is the minimum-weight perfect
matching problem (Edmonds 1965). With ``mip_backend="auto"``, PANGEO solves
it directly, in one of two ways.

* Under ``"supergeo_total"`` with no covariates, the cost of a pair is the
  squared difference of two scalars, the geos' totals over :math:`\mathcal E`.
  For totals :math:`a\le b\le c\le d`, the neighbour pairing costs
  :math:`(b-a)^2+(d-c)^2`, no more than either the crossing pairing
  :math:`(c-a)^2+(d-b)^2` or the nested one :math:`(d-a)^2+(c-b)^2`. A design
  with two crossing or nested pairs can therefore be uncrossed at no extra
  cost, and the optimum pairs the geos in sorted order of their totals,
  neighbour with neighbour. The design is a sort, with no program to solve.
  It is also the most precise randomized design when the totals order the
  geos' expected outcomes: among stratified randomizations that treat each
  unit with probability one half, the difference in means has the least MSE
  under pairs of neighbours in that order (Bai 2022, Theorems 1 and 2).
* Under any other objective, or with covariates, the cost of a pair depends
  on whole trajectories and there is no closed form. The design is solved by
  Edmonds' blossom algorithm, which returns with the pairing the dual
  solution that proves it optimal. PANGEO checks that proof in exact
  arithmetic before it returns, and records it in the solver diagnostics
  (``proved_optimal``, ``certificate_violation``, ``certificate_tolerance``).

An explicit ``mip_backend`` (``"mlsynth"``, ``"highspy"`` or ``"cvxpy"``)
solves :eq:`mip` instead. The solver diagnostics' ``path`` records which route ran:
``closed_form_sorted_pairs``, ``blossom_matching`` or ``exact_mip``. On the
174 geos of google/trimmed_match's example, the sorted design takes 40 to
57 ms against 0.71 to 0.93 s for the MIP, at the same objective value.

An arm with an odd number of geos has no perfect matching, so one geo is
left out: the one whose removal lets the rest pair at the least cost. Under
``"supergeo_total"`` without covariates it sits at an even position of the
sorted totals (leaving out an odd position is never better than leaving out
the one before it), so one scan of the sorted order finds it. Under every
other cost, the matcher adds a dummy geo joined to every geo at cost 0, and
the geo paired with the dummy is the one left out (Kaibel and Walter 2017).
The geo left out is recorded on ``ArmDesign.excluded_units`` and
``results.excluded_units``, named in a warning, and kept out of
``results.assignment``; it takes no part in the experiment or its analysis.
An explicit MIP backend has no such step, and an odd arm raises there.

Excluding pairs
^^^^^^^^^^^^^^^

``exclude_pairs`` (off by default) drops pairs of each arm at design time,
before assignment and on pre-period data only. It takes a count or
``"cv"``, and is built for :math:`Q=1` with ``mip_backend="auto"``, without
strata, ``separate_halves`` or ``max_pair_spend_gap``; the configuration
refuses the other combinations.

* ``exclusion_method="nested"`` (the default) drops the costliest pairs of
  the full optimal pairing, the rule Trimmed Match Design uses.
  ``"optimal"`` takes the least-cost matching with the given number of pairs,
  which can re-pair the markets kept. Under ``"supergeo_total"`` without
  covariates that matching is again neighbours in sorted order (the
  exchange argument above applies to any set of pairs), and a dynamic
  program over the sorted totals :math:`s_1\le\dots\le s_n` chooses which
  neighbours,
  :math:`f(i,j)=\min\{f(i-1,j),\ f(i-2,j-1)+(s_i-s_{i-1})^2\}`. Under every
  other cost the matcher gets :math:`n-2k` dummy markets, joined to every
  market at cost 0 and to each other at a cost above any saving, so the
  markets matched to dummies are the ones excluded.
* ``exclude_pairs="cv"`` chooses the count on the held-out window
  (``frac_E``): the designs are formed on :math:`\mathcal E` and each is
  scored by Trimmed Match Design's cost-adjusted RMSE,
  :math:`\sqrt{\sum_k D_k^2}` over the kept markets' held-out spend, where
  :math:`D_k` is pair :math:`k`'s difference of its halves' held-out totals.
  The count with the least score is used, the fewest among ties. It needs
  ``spend_col``. The in-sample cost falls with every pair dropped, so it
  cannot choose the count. ``ArmDesign.exclusion_criterion`` holds the score
  of every count from none to the cap, and is filled for a fixed count too
  when spend is given. The design returned leaves out that many pairs of its
  own, formed on the whole pre-period.
* The count is capped at ``max_excluded_share`` of the arm's pairs (0.25 by
  default, rounded down) and at the number that leaves ``min_pairs``; a fixed
  count past the cap raises.

Excluding pairs changes the estimand. ``ArmDesign.estimand`` names it, the
return (or effect) of the included markets; the excluded markets are in
``ArmDesign.excluded_units`` and ``results.excluded_units``, and a warning
states the count. The excluded pairs are the large, poorly matched ones, so
the estimate differs from the full arm's whenever the return varies with
market size: on the supergeo study's public panel, with a return that rose
with size, dropping 19 of 87 pairs gave the ratio a bias of -0.15, where the
ratio with every market in is unbiased.

Supergeo size :math:`Q` and automatic selection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Setting ``max_supergeo_size`` :math:`=Q=1` recovers the classic
matched-pairs design; :math:`Q>1` permits composite supergeos when no single
geo matches another well, without trimming. :math:`Q` is a granularity knob
with an interior optimum: too small and no parallel matches exist
(singleton geos are too noisy); too large and the arm yields few, coarse
pairs. The program-level MDE is *not* monotone in :math:`Q` and is *not*
tracked by the parallelism :math:`R^2` (which is scale-free and rises with
:math:`Q`); only the absolute residual variance that drives power matters.

Consequently, if ``max_supergeo_size`` is left unset, PANGEO selects
:math:`Q` automatically: it solves :eq:`mip` for every feasible
:math:`Q\in\{1,\dots,\min(\lceil N/2\rceil, 6)\}`, with :math:`N` the
smallest arm's size, and chooses the :math:`Q` whose design has the smallest
mean program MDE. A :math:`Q` that leaves the program too few pairs for the reported test to
reject (five or fewer at :math:`\alpha = 0.05`; see the power section) has an
infinite MDE, and is chosen only when every :math:`Q` does. The sweep stops below the first :math:`Q` at which the largest arm has
more admissible pairs than the exact search can score (``columns.MAX_COLUMNS``),
so every :math:`Q` it compares is designed by the exact search; an arm of
60 geos is swept over :math:`Q\le 2`. The full sweep --- each :math:`Q`'s
program-pair count, mean program MDE, and the :math:`2/2^{P}`
randomisation-inference p-value floor for :math:`P` pairs --- is recorded in
``results.metadata["q_sweep"]`` and the choice in
``results.metadata["q_selected"]``, so the decision is auditable and may be
overridden with an explicit :math:`Q`.

The MDE the sweep compares is each design's before its coins are drawn. The
reported power (below) reads pair :math:`p`'s noise :math:`\widehat\sigma_p^2`
from the residual of the half the coin treats, fitted on the other half, and
its baseline from that half's level. Under the augmented DiD the residual of
half :math:`A` fitted on half :math:`B` is not the residual of :math:`B` on
:math:`A`, so the reported MDE is a function of the coins, and a choice made by
it returned a different design under another ``assignment_seed``: across ten
seeds the :math:`Q` chosen changed on 23 of 60 simulated and store-sales panels
of 24 geos. The sweep's score is the same formula at each pair's noise averaged
over its fair coin,

.. math::

   \bar\sigma_p^2 \coloneqq \tfrac12\big(\widehat\sigma_{p,A}^2
       + \widehat\sigma_{p,B}^2\big),

with :math:`\widehat\sigma_{p,A}^2` the held-out noise with half :math:`A`
treated and :math:`\widehat\sigma_{p,B}^2` with half :math:`B`, the serial
correlation :math:`\rho` pooled over both orientations of every pair, and the
baseline the mean of each pair's two halves' levels. Given the coins the
program's variance is linear in the :math:`\widehat\sigma_p^2`, the coins are
independent, and the weights :math:`w_p` are fixed before them, so
:math:`\sum_p w_p^2\,\bar\sigma_p^2\,[f(X,\rho)+f(T_0,\rho)]` is that
variance's mean over the coins. The choice of :math:`Q` is then a function of
the pre-period panel alone, and the design is fixed before its coins, which is
the condition under which the sign-flip test below has its size. A design's
reported MDE is at the coins drawn and can differ from its sweep row; under
plain DiD (``att_augment=False``) the two orientations have one noise and the
absolute MDEs agree.

The default selection rule (``q_selection="mde_min"``) minimises the mean
program MDE. That rule sees only one axis --- power --- and can pick a
:math:`Q` whose MDE edge is within the sampling noise of a design with more
pairs. The alternative ``q_selection="pareto_1se"`` treats the choice as the
two-objective problem it is: minimise the MDE *and* maximise the pair count
:math:`P` (more pairs give a finer randomisation reference and a lower
:math:`2/2^{P}` p-value floor). It keeps only the Pareto-efficient
:math:`Q` on (MDE :math:`\downarrow`, :math:`P` :math:`\uparrow`), then a
one-standard-error tie-break returns the *largest* :math:`P` whose MDE is
within one SE of the frontier's best --- spending pairs on power only when the
gain exceeds its own noise. The SE is the deterministic small-sample estimate
:math:`\mathrm{MDE}/\sqrt{2(B-1)}` on the :math:`B`-period blank window, and an
optional ``q_min_pairs`` sets a hard inference floor. Setting
``compute_q_sweep=True`` records the full sweep even when :math:`Q` is fixed,
so a chosen :math:`Q` can be audited against the alternatives.

Searching the pair count. The sweep designs each :math:`Q` once, at the floor
asked for (``min_pairs``), and that design is the cheapest of its size. The
cheapest design of a large :math:`Q` tends to hold few, large groups, while
the multiplier in the MDE falls as pairs are added: on a simulated panel of
16 geos the cheapest designs at :math:`Q = 2, \dots, 6` held 4, 3, 2, 2 and
2 pairs, each with an infinite MDE at :math:`\alpha = 0.05`, so the sweep
could only return the pairs. The designs between the sizes' cheapest ones
are never scored. With ``q_pair_search=True`` each :math:`Q` is also designed
at rising floors on the pair count: the next floor is one more than the
fewest pairs an arm of the last design held, so each design is the cheapest
with more pairs than the one before. Every design is a row of ``q_sweep``
(its floor under ``"min_pairs"``), ``q_selection`` chooses among the rows by
the rule above, and ``metadata["q_pair_floor"]`` is the floor of the design
returned: a fit at ``max_supergeo_size=q_selected`` and
``min_pairs=q_pair_floor`` reproduces it. With one arm, no design of a size
beats that size's rows on both counts: for any design, the row at the floor
equal to its pair count has at least as many pairs and no higher cost. The
score is read on the held-out window and is not a function of those two
numbers, so the search covers that frontier and not every design.

Two counting arguments bound the floors. The reported test cannot reject
below the first pair count :math:`P` with
:math:`\lfloor \alpha 2^{P} \rfloor \ge 2` (six pairs at
:math:`\alpha = 0.05`; see the power section), so with one arm each
:math:`Q \ge 2` starts at that count: a design with fewer pairs has an
infinite MDE, and the cheapest design with at least that many is the optimum
at that floor. And a design of :math:`n` geos in at least :math:`f` groups
has no half above :math:`n - 2f + 1` geos, since its other :math:`f - 1`
groups hold two geos or more each and its own group one more than the half;
past :math:`f = \lfloor (n + 1 - Q)/2 \rfloor` the cap :math:`Q` cannot
bind, the designs are those of a smaller :math:`Q`, and a :math:`Q` whose
first floor is past that one adds no row. Each :math:`Q`'s groups are scored
once for all its floors. Where the arms together cannot hold a detectable
count, every design's MDE is infinite and the sweep is the one without the
search. The search is off by default, and it is refused with :math:`Q` given,
with ``strata`` and with ``max_stratum_size``, where a floor is met stratum
by stratum.

The search was compared with the plain sweep on 584 panels in twelve cells:
five simulated families at 16 geos and at 24 (the 24-geo sweeps stopped at
:math:`Q = 4`), and draws of 16 stores from
``basedata/walmart_weekly_sales.csv`` in logs and in levels. A design's true
MDE is taken as the multiplier at its pair count times the root mean square,
over periods no design saw and with nothing treated, of the augmented-DiD
estimate it returns, and a cell's figure is the root mean square over its
panels of the search's choice divided by the plain sweep's under the same
rule. Under ``mde_min`` the search returned a different design on 28% to
100% of a cell's panels and the ratio ran from 0.69 to 1.06. It was below
one in nine cells and above one in three, on panels that are mostly noise
(1.02 at 16 geos, 1.06 at 24) and on near-twin geos at 16 (1.03): the cells
where the best design in the whole sweep gains least on the plain choice,
2% to 6%. Under ``pareto_1se`` the ratio ran from 0.74 to 1.004, below one
in nine cells and within half a percent of one in the other three. Measured
by the plain-DiD estimate in place of the augmented one, the two ranges are
0.69 to 1.06 and 0.74 to 1.02.

The row chosen is the least of more scores, and the least of several noisy
scores sits below its own design's MDE more often than one score does. Under
``mde_min`` the chosen design's score over its true MDE, in root mean
square, was 1.26 to 1.48 for the plain sweep and 1.18 to 1.29 with the
search at 16 geos, and 1.00 to 1.26 against 0.94 to 1.13 at 24: the score
stayed above the truth in eleven cells and fell 6% below it in one. Timed on
one thread against the plain sweep swept to :math:`Q = 6`, the search took
0.69 times as long at 16 geos (0.28 s a panel against the plain sweep's
0.40 s; a :math:`Q` whose first floor is past its last is not scored at
all), 1.13 times at 20 (8.4 s against 7.4 s) and 1.17 times at 24 (101 s
against 86 s). With the 24-geo sweep stopped at :math:`Q = 4` it took 2.1 to
2.7 times as long (3.3 to 4.8 s a panel against 1.5 to 2.1 s).

At 40 geos the rows of one size were measured against their true MDE
(``benchmarks/studies/supergeo/mde_weights.py``): halves of at most two geos,
every design of the path solved exactly, the five simulated families and draws
of 40 stores, 240 panels under each of three geo weightings (equal,
independent of the noise, and larger geos less noisy), and the true MDE read
from the sign-flip test on experiments no design saw. Under ``mde_min`` the
chosen row had 0.79 to 0.89 of the pairs-only design's true MDE, against 0.83
to 0.92 for the plain sweep's choice between its two rows of that size. It
lost to pairs only on the two families where larger groups cannot help, panels
that are mostly noise and near-twin geos, by 1% to 3%, and only when the
weights were equal or independent of the noise; the plain sweep's choice lost
1% on the first of them. ``pareto_1se`` on the same rows had 0.86 to 0.93 and
lost on no family (1.003 at most). The window split in halves gives the size
of the optimism above: the row one half chose scored 8% to 11% lower on that
half than on the other, where a row fixed in advance scored the same on both.
On the simulated panels the chosen row's score was still 1.23 to 1.26 times
its true MDE, since the score prices one period's noise and the experiment
averaged four. On the store panel a fixed row's score was within 7% of the
truth and the chosen row's was 5% and 9% below it under two of the three
weightings (standard errors 3.5 and 5.1 points). A cost that weights each
group by the square of its share of the geo weight, the variance the estimate
has, was solved on the same panels: its designs had 0.98 and 0.97 of the true
MDE under the first two weightings and 1.03 under the third (1.15 on the store
panel), and it is not offered.

Solver diagnostics. Every design records how the partition solver ran in
``results.metadata["solver_diagnostics"]`` (per arm). An arm on automatic
strata reports the strata's final sizes and the unions too large to re-solve;
an arm on the exact search reports the number of candidate
supergeo pairs :math:`|\mathcal F|`, the MIP objective, optimality gap and
dual bound, node/iteration counts, and the solve time. The same path puts one
typed record per arm on ``results.mip_reports``
(:class:`~mlsynth.utils.pangeo_helpers.structures.MipSolveReport`): the
status, whether the solve was repeated with presolve off, the gaps asked for
and whether the solver could be given them (through ``cvxpy``, GLPK_MI and CBC
cannot), and the proven gap and dual bound. When no exact cover exists the
raised error names the structural obstruction (units that appear in no
admissible pair, or an odd-arm/even-pair parity clash) and whether the solve
was repeated, not a generic failure.

The design returned
^^^^^^^^^^^^^^^^^^^

The held-out window :math:`\mathcal B` settles three things: the size
:math:`Q`, the number of pairs left out under ``exclude_pairs="cv"``, and the
noise behind the power analysis and the time-based test. Each needs weeks that
the design being judged never read, which is why the first design is made on
the first 70% of the pre-period alone. The design an experiment runs on has no
such need. Weeks kept from it are weeks of evidence on which geos move
together, left unused.

So :meth:`mlsynth.PANGEO.fit` makes the design twice. The first is made on
:math:`\mathcal E` and judged on :math:`\mathcal B`. The second is made on all
:math:`T_0` pre-period weeks, at the size, the least number of pairs and the
number of pairs left out that the first settled. The second is returned: its
pairs are in ``results.arm_designs`` and its coins in ``results.assignment``.
This is the order in which any model is chosen on held-out data and then
fitted on all of it. What carries over is the size, not the groups: 44 geos can
be paired in about :math:`6\times10^{26}` ways, many of them close to the best,
and more weeks can move the choice among them. Both designs are fixed before
the coins are tossed, so the sign-flip test keeps its size.

The first design stays on the result as ``results.validation``
(:class:`~mlsynth.utils.pangeo_helpers.structures.ValidationDesign`): its pairs
per arm, its size, its two windows and its solver reports. The power analysis,
the price of the strata and the time-based noise describe that design, not the
one returned. With ``power_budget`` this includes the treated geos the money is
spread over. ``results.held_out_designs`` gives those pairs whichever way the
fit was run.

The returned design held no week out, so its ``metadata["n_holdout"]`` is 0 and
its pairs carry no held-out residuals. A power analysis computed from
``results.arm_designs`` by hand has only weeks the design was matched on to
measure the noise over, and its minimum detectable effect comes out too small:
0.24 to 0.39 of the reported one on twelve simulated panels of 52 geos and 60
weeks (:math:`Q=2`, a four-week test). ``compute_pangeo_power`` and
``simulate_trimmed_power`` warn then (``PangeoInSampleNoiseWarning``). The
design to give them is ``results.held_out_designs``.

One solve serves when there is nothing to judge: a fixed
``max_supergeo_size``, ``compute_power=False``, no ``"cv"`` count, no price of
the strata and no post periods. The design is then made once, on every
pre-period week, and is the same design with the same coins as the fit that
judges one first. One solve serves too when the pre-period is too short to hold
two weeks out.

The gain, in the study described under *The optional time trend* below: root
mean square error with the design made on every week over that with the design
made on the first 70%.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Panels
     - No trend (the default)
     - With ``att_trend``
   * - Shared factors, independent from week to week
     - 1.02 (0.95 to 1.10)
     - 0.99 (0.92 to 1.05)
   * - ... and a yearly season
     - 1.05 (0.97 to 1.14)
     - 0.99 (0.92 to 1.07)
   * - Shared factors that wander
     - 0.87 (0.73 to 1.02)
     - 1.01 (0.92 to 1.11)
   * - ... and seasons, and a straight-line trend of each geo's own
     - 0.59 (0.52 to 0.66)
     - 0.89 (0.80 to 0.99)
   * - Walmart stores
     - 0.84 (0.76 to 0.92)
     - 1.01 (0.93 to 1.11)

In parentheses, a 95% interval over 400 panels. The stores' panels share stores
and weeks, so their intervals are too narrow. More weeks pay where the
evidence on which geos move together keeps accumulating: with wandering factors
and trends, and on the stores. Where the weeks are independent draws around
fixed loadings, the first 70% had settled the pairs already. With the trend
fitted the gain is smaller, since the line removes after the fact part of what
the better pairs would have avoided.

The reported MDE is the first design's. In the same study the standard error
behind it was between 0.93 and 1.52 times the error the returned design's
estimate then had: 7% too small on the stores, 8% too large on the first row
and on the third, 35% on the fourth and 52% on the second, where the season
fills the residuals.

``refit_design=False`` returns the first design, as PANGEO did before this
option. An experiment designed by an earlier version of mlsynth is analysed by
passing its design as ``launched_design`` (*The launched design*, below): a
table of its markets, their pairs and which half was treated is enough. Made
again under the present defaults it would hold other pairs than the ones that
were treated.

Parallel on weeks the design did not read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A pair's ``parallelism_r2`` is high by selection. PANGEO looks at a very large
number of possible groups and keeps those whose halves ran together over the
weeks it read, and some of them ran together there by luck. What matters for the
experiment is whether they go on doing so, and the held-out weeks are where that
can be seen before the launch. ``results.held_out_parallelism`` reports it for
every arm:

.. code-block:: python

   p = res.held_out_parallelism["A"]
   print(p.weeks)        # the held-out weeks, the last 30% of the pre-period
   print(p.r2_read)      # the groups' R^2 on weeks the design read
   print(p.r2_held_out)  # the same groups on the held-out weeks
   print(p.r2_random)    # groups drawn at random, on the held-out weeks
   print(p.gap_left)     # 0: parallel; 1: no better than random groups

Each :math:`R^2` pools the arm's groups: with :math:`v_p` the squared movement of
group :math:`p`'s gap about its own mean, as in :eq:`score`, and :math:`u_p` the
average movement of its halves, both over one window of weeks,

.. math::

   R^2 = 1 - \frac{\sum_p v_p}{\sum_p u_p} .

A gap that drifts moves further over a longer window, so the windows have one
length. ``r2_read`` sums :math:`v_p` and :math:`u_p` over every run of weeks among
those read that is as long as the held-out window.

The random groups have the same sizes, with their markets drawn from the arm. They
are the yardstick because a window's :math:`R^2` depends on the weeks in it. In
December every store's sales rise and fall together, and any two groups of stores
look parallel next to so much movement. ``gap_left`` takes that out: it is the
groups' :math:`\sum_p v_p` over what random groups have on average on the same
weeks.

In simulation and on the Walmart stores, the weeks after the design looked like
the held-out weeks and not like the weeks read
(``benchmarks/studies/supergeo/held_out_parallelism.py``; halves of up to two
markets, nothing treated; medians over the designs):

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - ``gap_left``
     - Weeks read
     - Held-out weeks
     - Weeks after
   * - Simulated sales, 40 designs
     - 0.01
     - 0.04
     - 0.03
   * - ... with four times the noise, 40 designs
     - 0.06
     - 0.13
     - 0.10
   * - Walmart stores, 8 designs
     - 0.07
     - 0.19
     - 0.18

The gap left on the weeks after was two to three times what the weeks read
suggested. In the same order the :math:`R^2` was 0.98, 0.96 and 0.97 on the first
row, 0.91, 0.82 and 0.84 on the second, and 0.96, 0.89 and 0.87 on the third. A
single design is a rough guide: on the stores the held-out ``gap_left`` ran from
0.07 to 0.38 and the later one from 0.08 to 0.49.

Reading it:

- A ``gap_left`` near 1 says the matching found nothing that lasts: random
  groups would have done as well. More history, a covariate or another outcome may
  help; a longer search will not.
- The numbers describe a design made the same way on the first 70% of the weeks,
  ``results.held_out_designs``. The design returned read every week and has none
  left to be judged on. ``results.held_out_parallelism`` is empty when no week was
  held out.
- They are about movement within the held-out window. A gap that settled at
  another level after the weeks read does not lower them. That step is in the
  time-based minimum detectable effect (``MDEPoint.time_based``, below), which
  compares each held-out run with every week before it.
- Do not use them to accept or reject a toss of the coins, or to choose between
  designs. They are for deciding whether to run the experiment at all, and how
  much a minimum detectable effect to ask of it.

Groups of three: treating a third of the supergeos
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A pair treats one of its two halves, so about half the markets are treated.
That is the expensive part of a test that switches ads off or buys more of
them. Chen et al. (2023, section 5, pp. 18--19) name the way to treat fewer:
"constructing supergeo triplets, quadruplets, etc. and assigning only one
supergeo in each group to treatment". ``supergeos_per_group=3`` builds the
first of these. Each group holds three supergeos, one of them is treated, drawn
with equal chance, and the other two are its controls. Every market keeps a
place in the design, and about a third are treated.

The objective is the pairs' objective with one more supergeo in each group.
Stack the pre-period outcomes in :math:`\mathbf{Y}\in\mathbb{R}^{T_0\times N}`,
one column a market, and let
:math:`\mathbf{P}=\mathbf{I}-T_0^{-1}\mathbf{1}\mathbf{1}^{\top}` remove each
column's mean. Group :math:`g` is cut into :math:`\ell` supergeos
:math:`\mathcal{A}_{g1},\dots,\mathcal{A}_{g\ell}`, and
:math:`\boldsymbol{\omega}_{gj}\in\mathbb{R}^{N}` holds the shares of supergeo
:math:`j`'s markets, which sum to one, and zeros elsewhere. With
:math:`\bar{\boldsymbol{\omega}}_g` the mean of the group's :math:`\ell` share
vectors, treating supergeo :math:`j` sets it against the mean of the others,

.. math::

   \boldsymbol{\omega}_{gj}-\frac{1}{\ell-1}\sum_{i\ne j}\boldsymbol{\omega}_{gi}
   =\frac{\ell}{\ell-1}\big(\boldsymbol{\omega}_{gj}-\bar{\boldsymbol{\omega}}_g\big).

Averaged over which supergeo is drawn, the squared pre-period gap is the
group's cost, and the design minimises the sum over groups. Collect the columns
:math:`\frac{\sqrt{\ell}}{\ell-1}(\boldsymbol{\omega}_{gj}-\bar{\boldsymbol{\omega}}_g)`
of every group and supergeo in :math:`\boldsymbol{\Omega}_D`. Then

.. math::
   :label: groupsofthree

   D^{\star}\in\operatorname*{arg\,min}_{D}\;
   \big\lVert\mathbf{P}\mathbf{Y}\boldsymbol{\Omega}_D\big\rVert_F^2
   \quad\text{subject to}\quad
   |\mathcal{A}_{gj}|\le Q,\qquad |D|\ge\kappa,

where :math:`D` ranges over the partitions of the arm's markets into groups of
:math:`\ell` supergeos, :math:`Q` is ``max_supergeo_size`` and :math:`\kappa` is
``min_pairs``, the fewest groups. At :math:`\ell=2` a group's cost is
:math:`\lVert\mathbf{P}\mathbf{Y}(\boldsymbol{\omega}_{g1}-\boldsymbol{\omega}_{g2})\rVert^2`,
the pair cost :eq:`score`. At :math:`\ell=3` it is a quarter of the sum of the
three squared distances between the supergeos' paths. With
``objective="weighted"`` the periods carry the recency weights.

Two settings need a choice:

- ``max_supergeo_size`` is 1 or 2. At 1 every group is three single markets, so
  each arm needs a number of markets divisible by three. At 2 any arm of three
  markets or more has a design.
- ``min_pairs`` needs a value when ``max_supergeo_size=2``. Averaging more
  markets usually lowers a group's cost, so without a floor the cheapest design
  merges the markets into a few large groups, and a test on one or two groups
  can never reject at 5%. Three groups can, and five or six make the detectable
  effect much smaller.

The search. At :math:`Q=2` and 120 markets there are 7,260 supergeos and tens of
billions of groups, so no list of them is made. A group's reduced cost is a sum
over the three edges between its supergeos, and the two lightest edges of a
group below a threshold are light themselves, so the cheap groups are found by
walking short lists of edges. The root linear program, the bound and the branch
and bound then work as they do for pairs, and ``results.mip_reports`` holds the
status and the certified gap. An arm of up to 48 markets goes straight to that
search. A larger one first gets a design improved by exact re-solves of groups
drawn at random, 24, then 36, then 48 markets at once.

On simulated sales panels of 52 weeks (random-walk and AR(1) factors, one core)
every arm of 30 to 120 markets was proved optimal at :math:`Q=1` in under 3
seconds. At :math:`Q=2` with a floor of one group for every five markets, six
arms of each size gave:

.. list-table::
   :header-rows: 1

   * - Markets
     - Proved optimal
     - Certified gap of the others
     - Seconds
   * - 30
     - 6 of 6
     -
     - 0.1 to 0.2
   * - 42
     - 6 of 6
     -
     - 0.5 to 2.7
   * - 48
     - 6 of 6
     -
     - 0.9 to 9.8
   * - 60
     - 3 of 6
     - 4.5 to 17 percent
     - 9 to 23
   * - 90
     - none
     - 19 to 28 percent
     - 25 to 36
   * - 120
     - none
     - 26 to 38 percent
     - 26 to 49

The gap bounds how far the design can be from the best one; it is not an
estimate of that distance. On 21 arms of 36 to 54 markets whose optimum is
known, the bound that the search starts from is 9 to 20 percent below it.

The effect and its test. A group's control path is the mean of its two untreated
supergeos' paths, each counted once whatever its number of markets, and the
estimates are those of Stage 2 on the treated and control paths. The randomness
is the draw, one supergeo in three for each group, so the tests recompute the
estimate under the assignments that draw could have made: all :math:`3^K` up to
nine groups, and past that the observed assignment and 19,999 drawn ones
(Ritzwoller, Romano and Shaikh, Theorem 2.1 and Remark 2.1). Under the
hypothesis that every group has effect :math:`\theta` each assignment is equally
likely, so the interval, the effects the test does not reject, misses the truth
at most a share :math:`\alpha` of the time in any sample. The incremental return
on ad spend and the percent lift are tested the same way.

No assignment is the mirror image of another, as it is with a coin, so the least
p-value is :math:`1/3^K` and three groups can reject at 5%, where pairs need six.
The minimum detectable effect is the estimate's standard error times
:math:`t_{2K-2,1-\alpha/2}+t_{2K-2,1-\beta}`, because each group gives two
contrasts. This is an approximation, measured against the test itself
(``benchmarks/studies/supergeo/power_one_of_three.py``): at 5% and 80% power,
with equal weights, the test needs between 0.99 and 1.08 times that effect from
3 to 20 groups, and between 0.88 and 1.10 times with uneven weights.

What the smaller share costs. With one market in each supergeo and nothing but
independent noise, the standard error is
:math:`\ell/(2\sqrt{\ell-1})` times the pairs': 1.06 at three. Real designs lose
more, because three supergeos match less closely than two. On twenty simulated
panels of 60 markets (``benchmarks/studies/supergeo/one_of_three.py``), designed
on 42 weeks and read on the next 18, groups of three with supergeos of at most
two markets had 1.10 times (random-walk factor) and 1.23 times (AR(1) factor)
the standard error of pairs of the same size at the median, for a third less
treated spend. Against pairs of single markets the same groups had 0.67 and 1.07
times the standard error: larger supergeos can pay for the smaller treated
share.

The draw treats one supergeo in three whatever its spend, so the share of spend
a test moves is a third on average and varies with the draw;
``results.spend_balance`` gives its range. ``trimmed_match``, ``strata``,
covariates, borders, distance, budget limits, excluded pairs, Time-Based
Regression and the automatic choice of :math:`Q` are built for pairs, and the
configuration refuses them by name with ``supergeos_per_group=3``.

.. code-block:: python

   import numpy as np
   from mlsynth import PANGEO
   from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel

   df = make_seasonal_sales_panel(units_per_arm=36, arms=("A",), T=60, seed=4)
   weeks = np.sort(df["time"].unique())
   df["post"] = df["time"].isin(weeks[52:]).astype(int)
   df["spend"] = 0.05 * df["sales"]

   for count in (2, 3):
       cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit",
              "time": "time", "post_col": "post", "spend_col": "spend",
              "max_supergeo_size": 2, "min_pairs": 6,
              "supergeos_per_group": count, "power_post_periods": [8],
              "display_graphs": False}
       res = PANGEO(cfg).fit()
       arm, point = res.arm_designs["A"], res.power.program.points[0]
       print(f"{count} supergeos a group: {len(arm.pairs)} groups, "
             f"{len(res.selected_units)} of 36 markets treated")
       print(f"  spend moved {res.spend_balance.program.share:.2f}, "
             f"detectable effect {point.mde_pct:.2f}%")
       est = res.effects.program
       print(f"  effect {est.att:.2f}, 95% interval "
             f"({est.ci_lower:.2f}, {est.ci_upper:.2f})")

   g = arm.pairs[0]
   print("first group: treated", g.treatment, "controls", g.controls)

.. code-block:: text

   2 supergeos a group: 9 groups, 18 of 36 markets treated
     spend moved 0.52, detectable effect 2.85%
     effect -0.15, 95% interval (-0.40, 0.11)
   3 supergeos a group: 6 groups, 12 of 36 markets treated
     spend moved 0.33, detectable effect 5.50%
     effect 0.09, 95% interval (-0.16, 0.33)
   first group: treated ['A18', 'A7'] controls [['A19', 'A33'], ['A34', 'A4']]

No effect is planted, and both intervals hold zero. On this panel the groups of
three move a third of the spend in place of a half, and the smallest effect they
detect is 1.9 times the pairs'.

Balancing baseline covariates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Parallelism is level-blind: by :eq:`score` the level shift
:math:`\bar g_p` absorbs any time-constant gap, so a baseline characteristic
(population, income) that merely shifts a market's level is differenced out
and never enters the trajectory score. This is correct for parallel-trends
DiD but says nothing about balance on such characteristics --- the role of
the covariate matching in the supergeo design, where the covariates of
aggregated geos are added up and matched (Chen et al. 2023, section 1,
p. 4). PANGEO restores it with a standardised
mean-difference penalty appended to :eq:`score`,

.. math::
   :label: covpen

   c(p) \;\longmapsto\; c(p)
     \;+\; \sum_{m} \omega^{\mathrm{cov}}_m
       \Big(\frac{\bar c_{A_p,m}-\bar c_{B_p,m}}{s_m}\Big)^2,

the weighted squared standardised mean difference (SMD) between the halves'
covariate means, where :math:`s_m` is the cross-geo standard deviation
(``standardize_covariates``, default ``True``) and :math:`\omega^{\mathrm{cov}}_m`
a per-covariate weight (``covariate_weights``, default :math:`1`). Because
:eq:`covpen` is precomputed it preserves linearity in :eq:`mip`. Larger
weights buy tighter covariate balance at the cost of some parallelism; the
achieved per-pair SMDs are reported in ``SupergeoPair.covariate_smd``. Pass
``covariates=[...]`` (baseline columns, each reduced to its per-geo mean) to
enable; with no covariates the design is unchanged. This is also the
Abadie & Zhao (2026, Thm. 1) prescription --- moving structure from the
unobserved :math:`\boldsymbol{\mu}_i` into the observed :math:`\mathbf{z}_i` lowers the
estimator's bias --- and the Stage-2 device for restoring inferential
validity (below).

.. code-block:: python

   df = make_seasonal_sales_panel(units_per_arm=6, arms=("A", "B", "C"),
                                  T=104, seed=0, covariates=True)

   res = PANGEO({
       "df": df, "outcome": "sales", "arm": "arm",
       "unitid": "unit", "time": "time", "max_supergeo_size": 3,
       "covariates": ["population", "income"],
       "covariate_weights": {"population": 5.0, "income": 5.0},
   }).fit()

   for arm, design in res.arm_designs.items():
       for p in design.pairs:
           print(p.treatment, p.control, p.parallelism_r2, p.covariate_smd)

Distance between the halves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A shock that varies over the map (a week of bad weather, a regional price
change) moves markets that are near each other together. A pair whose halves
sit in different regions carries the difference between the regions into its
gap, and the pretest period may not show it: the shock can arrive during the
test. The supergeo design lists "distance between geos" among the matching
variables its program can take (Chen et al. 2023, section 5, p. 19). Given
each market's position, PANGEO reports the distance between the halves of
every pair and, when asked, charges for it.

``coordinates=[latitude column, longitude column]`` names two columns in
degrees, each constant within a market. Write :math:`\mathbf u_i` for the
point of the unit sphere at latitude :math:`\phi_i` and longitude
:math:`\lambda_i`,

.. math::

   \mathbf u_i = (\cos\phi_i\cos\lambda_i,\; \cos\phi_i\sin\lambda_i,\;
     \sin\phi_i),

and :math:`\bar{\mathbf u}_{A_p}` for the mean of the points of half
:math:`A_p`, weighted as the half's outcome is. A positive
``distance_weight`` :math:`\omega^{\mathrm{d}}` appends to :eq:`score`

.. math::
   :label: distpen

   c(p) \;\longmapsto\; c(p) \;+\; \omega^{\mathrm{d}}\,
     \frac{\lVert \bar{\mathbf u}_{A_p}-\bar{\mathbf u}_{B_p}\rVert^2}
          {s_{\mathrm{d}}^2},
   \qquad
   s_{\mathrm{d}}^2 = \frac1N\sum_i \lVert \mathbf u_i-\bar{\mathbf u}\rVert^2,

the squared straight-line distance between the halves' centres, in units of
:math:`s_{\mathrm{d}}`, the root mean square distance of the panel's markets
from their own centre. Between two markets the straight line is the chord
:math:`2\sin(\theta/2)` of the great-circle angle :math:`\theta`: 0.4% short
of the arc at 2,000 km and 1.6% short at 4,000 km.

The term is a variance. Suppose each period's outcomes carry a shock that is
linear across the region, :math:`\eta_t(\mathbf u) = a_t + \mathbf g_t^\top
\mathbf u`, with a random gradient :math:`\mathbf g_t` of mean zero and
covariance :math:`\sigma_g^2\mathbf I`. A weighted mean of a linear function
is the function at the weighted centre, so the shock moves the gap between
the halves by :math:`\mathbf g_t^\top(\bar{\mathbf u}_{A_p}-\bar{\mathbf
u}_{B_p})`, with variance :math:`\sigma_g^2\lVert\bar{\mathbf u}_{A_p}-
\bar{\mathbf u}_{B_p}\rVert^2`; the level :math:`a_t` cancels. Summed over the
:math:`|\mathcal E|` periods of :eq:`score`, that is :eq:`distpen` with
:math:`\omega^{\mathrm{d}} = |\mathcal E|\,\sigma_g^2 s_{\mathrm{d}}^2`. A
linear shock is the leading term of any shock that is smooth at the scale of
the distances between halves. A shock whose correlation dies out within that
distance adds a variance that stops growing, and the square then charges far
halves more than they cost.

:eq:`distpen` is :eq:`covpen` on the three coordinates of :math:`\mathbf u`
with one scale :math:`s_{\mathrm{d}}` and one weight, so
``distance_weight`` is on the scale of ``covariate_weights``, every solver
that takes covariates takes the term unchanged, and a design with it is
scored as a design with covariates is (pairs under
``objective="supergeo_total"`` then go to the matcher, not the sorted closed
form). The coordinates are not covariates of the result:
``SupergeoPair.covariate_smd`` lists the user's covariates only. A distance
that is not between points (driving time, a table of costs between markets)
is not a squared difference of means and does not enter this way.

At ``distance_weight=0``, the default, the design is unchanged and the
distances are reported: ``SupergeoPair.centroid_distance_km`` for each pair
(the chord between the halves' centres times the Earth's mean radius,
6,371.0088 km), and ``distance_scale_km`` and ``mean_centroid_distance_km``
in ``results.metadata``. ``distance_weight`` is read only with
``coordinates``.

The term pulls a pair's halves together. ``separate_halves`` (below) keeps
bordering markets out of opposite halves, because near markets also share
customers and a treated market's spend reaches its neighbour. The two hold
together: the border rule decides which splits are admitted and the term
prices the ones that are.

The weight is a prior on shocks the pretest period does not show, and no
value is best on every panel. In a simulation with a known answer, 40
markets were drawn from the 206 media markets of the contiguous United States at
their real positions, with outcomes :math:`y_{it} = 100 + \alpha_i +
\lambda_i f_t + \gamma_t W_{it} + \varepsilon_{it}`: a common factor
:math:`f_t` (AR(1), coefficient 0.8) with loadings :math:`\lambda_i \sim
N(1, 0.5^2)` drawn without regard to position, unit noise, and
:math:`W_{it}` the market's real weekly temperature anomaly (scaled to unit
variance) from a random week of 2000 to 2026, entering with coefficient
:math:`\gamma_t` (1 where the shock is present, 0 where it is absent).
Nothing is treated. Each design is scored by the root mean square, over
panels and coin flips, of its statistic: the mean over pairs of the
treated-minus-control gap's change from the pretest period to the 8 weeks
after it, whose expectation is 0. The weight is :math:`k` times the mean cost
of a pair in the design without the term, and the table gives the root mean
square relative to that design (300 panels a row, standard errors at most
0.017; below 1 is better):

.. list-table::
   :header-rows: 1
   :widths: 46 10 10 10 10 10

   * - Regional shock
     - k = 0.03
     - 0.1
     - 0.3
     - 1
     - 3
   * - none (52 pretest weeks)
     - 1.00
     - 1.01
     - 1.03
     - 1.11
     - 1.20
   * - the same before and during the test
     - 0.99
     - 0.99
     - 1.01
     - 1.04
     - 1.10
   * - only during the test
     - 0.98
     - 0.96
     - 0.94
     - 0.96
     - 1.02
   * - the same, 12 pretest weeks
     - 0.99
     - 0.97
     - 0.97
     - 0.96
     - 0.95
   * - twice as strong during the test
     - 0.97
     - 0.96
     - 0.95
     - 0.95
     - 0.97

With no regional shock the term costs precision (1% at :math:`k = 0.1`, 11%
at :math:`k = 1`): it gives up trajectory fit for nothing. Where the pretest
period already shows the shock, the trajectory cost has matched on it; the
term adds nothing at a light weight and costs at a heavy one. Where the
shock is new or stronger in the test, or the pretest period is short, it
lowers the error by 3% to 6% at :math:`k` between 0.1 and 1. With halves of
up to two markets (24 markets, 150 panels, standard errors near 0.03) the
same rows read 1.00, 0.96, 0.92, 1.03 and 0.95 at :math:`k = 0.3`, and 1.00,
0.93, 0.89, 0.98 and 0.89 at :math:`k = 3`. At :math:`k` between 0.1 and 0.3
the largest loss in these runs was 3%, for pairs with no regional shock.
Charging the distance to the first power or its square root in place of the
square gave the same best error over these weights, to within the standard
errors.

.. code-block:: python

   import numpy as np
   from mlsynth import PANGEO
   from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel

   df = make_seasonal_sales_panel(units_per_arm=16, arms=("A",), T=60, seed=0)
   rng = np.random.default_rng(0)
   place = {u: (rng.uniform(30, 47), rng.uniform(-120, -75))
            for u in sorted(df["unit"].unique())}
   df["lat"] = df["unit"].map(lambda u: place[u][0])
   df["lon"] = df["unit"].map(lambda u: place[u][1])

   base = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit",
           "time": "time", "max_supergeo_size": 1,
           "coordinates": ["lat", "lon"], "compute_power": False,
           "display_graphs": False}

   plain = PANGEO(base).fit()          # distances reported, design unchanged
   design = plain.arm_designs["A"]
   per_pair = design.total_gap_variance / len(design.pairs)

   for k in (0.0, 0.3, 1.0, 3.0):
       res = PANGEO({**base, "distance_weight": k * per_pair}).fit()
       pairs = res.arm_designs["A"].pairs
       print(f"k={k:<4} trajectory cost {sum(p.gap_variance for p in pairs):8.1f}   "
             f"mean distance between halves "
             f"{res.metadata['mean_centroid_distance_km']:6.0f} km")

.. code-block:: text

   k=0.0  trajectory cost    368.2   mean distance between halves   1730 km
   k=0.3  trajectory cost    381.0   mean distance between halves   1577 km
   k=1.0  trajectory cost    713.2   mean distance between halves    956 km
   k=3.0  trajectory cost    925.0   mean distance between halves    688 km

Power and the minimum detectable effect
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because power and the design objective are governed by the same supergeo
gap residual, :meth:`mlsynth.PANGEO.fit` returns a power analysis
(``results.power``). It reads the pairs of the design made on
:math:`\mathcal E` and judged on :math:`\mathcal B`
(``results.validation``), since the design returned has read every
pre-period week and has none left to be judged on (*The design returned*,
above). For pair :math:`p` the per-period noise is estimated
honestly on the held-out blank window :math:`\mathcal B` (out of sample
with respect to the optimisation) as the residual of the *same counterfactual
model used at evaluation* (:eq:`adid`) --- fit on the estimation window
:math:`\mathcal E`, evaluated on :math:`\mathcal B`:

.. math::

   \widehat\sigma_p^2
     \coloneqq \frac{1}{|\mathcal B|-1}\sum_{t\in\mathcal B} \widehat e_{p,t}^2 .

Using the evaluation model here (the augmented-DiD residual by default,
or the plain level-removed gap when ``att_augment=False``), not a
fixed recipe keeps the projected MDE and the realised standard error
(:eq:`adidvar`) coherent. The :math:`X`-period effect for the pair then has
variance :math:`\widehat\sigma_p^2\,[f(X,\rho)+f(T_0,\rho)]`, where

.. math::

   f(n,\rho) = \frac{1}{n}\Big(1 + 2\sum_{k=1}^{n-1}(1-\tfrac{k}{n})\rho^{k}\Big)

is the variance-inflation factor of the mean of :math:`n` AR(1)-correlated
periods and :math:`\rho` is the pooled lag-1 autocorrelation of the blank
residuals. Serial correlation is decisive: weekly sales are highly
autocorrelated, so :math:`X` post weeks are worth far fewer than :math:`X`
independent observations and adding post periods yields sharply diminishing
returns --- the trap a naive i.i.d. power calculation falls into.

The program-level effect is the weighted average of the pair effects, each
pair weighted by the total weight of all its geos, both halves:
:math:`w_p = (\sum_{i\in G_p}\omega_i)/\sum_{q}\sum_{i\in G_q}\omega_i`, with
:math:`G_p` the geos of pair :math:`p` and :math:`\omega_i = 1` without
``weight_col``. The weight is fixed before the pair's coin decides which half is
treated, so it does not move with the assignment.

The same :math:`w_p` multiplies the pair's treated mean and its control mean,
so within each pair the treated and control trends carry equal weight. That is
the condition Wing, Freedman and Hollingsworth (2024, section 5.3,
pp. 17-18) derive for a stacked difference-in-differences to recover a target
average of sub-experiment effects, with each pair here playing the part of
their sub-experiment; the unweighted stacked regression they study fails it.
Their argument assumes common trends and no anticipation within each
sub-experiment, and weights that do not change across event time, which holds
here because :math:`w_p` is fixed before the coin. Without ``weight_col``,
:math:`w_p` is the pair's share of all markets in the program, treated and
control together, which is their sample-share weighting (Table 1, p. 13). It
equals their trimmed aggregate ATT, which weights each sub-experiment by its
share of the treated units alone (section 4, eq. (2), p. 12), when every pair
has as many treated as control markets: always for pairs of single markets,
and for supergeo pairs whose two halves hold the same number of markets. When
the halves of a pair differ in size, the two weightings differ, and the
default reports the sample-share one. With ``weight_col``, :math:`w_p` is the
total weight of both halves.

Treating pairs as independent across the program,

.. math::

   \widehat{\operatorname{Var}}(\widehat\tau_{\mathrm{prog}})
     = \sum_p w_p^2\,\widehat\sigma_p^2\,\big[f(X,\rho)+f(T_0,\rho)\big],
   \qquad
   \mathrm{MDE}(X) = m_K\,
       \sqrt{\widehat{\operatorname{Var}}(\widehat\tau_{\mathrm{prog}})}.

The multiplier :math:`m_K` is the number of standard errors at which the test
PANGEO reports after the experiment, the sign-flip test of no effect (under
Inference), rejects with probability :math:`1-\beta`. It depends on the
level's pair count :math:`K` and is named in ``PowerCurve.power_model``. The
test sets the observed weighted contrast against its value under every flip of
the pairs' coins, :math:`2^K` patterns in all. The observed assignment and its
mirror image, every coin flipped, always tie with it, so its p-value is at
least :math:`2/2^K`, and:

- with :math:`\alpha 2^K < 2` the test cannot reject, and the MDE is infinite
  (``"undetectable"``: five pairs or fewer at :math:`\alpha = 0.05`; the
  time-based MDE below is finite there);
- with :math:`2 \le \alpha 2^K < 4` it rejects exactly when every pair's
  contrast has the same sign (``"same_sign"``: six pairs at
  :math:`\alpha = 0.05`). With pair :math:`p`'s contrast Gaussian with
  standard deviation
  :math:`\mathrm{sd}_p = \widehat\sigma_p\sqrt{f(X,\rho)+f(T_0,\rho)}`,
  its power at an effect :math:`\tau` is

  .. math::

     \prod_p \Phi(\tau/\mathrm{sd}_p) + \prod_p \Phi(-\tau/\mathrm{sd}_p),

  and the MDE is the effect at which this reaches :math:`1-\beta`;
- otherwise :math:`m_K = t_{K-1,1-\alpha/2} + t_{K-1,1-\beta}`, quantiles of
  the t distribution with :math:`K-1` degrees of freedom (``"t"``).

Past 14 pairs the test's patterns are the observed assignment and 19,999
drawn ones (under Inference), so its p-value is at least 1/20,000: at a level
:math:`\alpha` below that the test cannot reject and the MDE is infinite
(``"undetectable"``), and at any other level the t form applies.

The first two are exact for Gaussian contrasts. The third is an
approximation, measured against the test itself
(``benchmarks/studies/supergeo/power_flip.py``): on Gaussian contrasts with
equal weights it is within 5% of the test's multiplier from 7 pairs and within
1.5% from 10, and on held-out windows of google/trimmed_match's public design
panel within 4% at the median from 7 to 45 pairs. The normal multiplier
:math:`z_{1-\alpha/2}+z_{1-\beta}`, 2.80 at the defaults, overstates the power
at few pairs: on those windows the test's median power at the normal MDE was
0.51 with 6 pairs, 0.66 with 7, 0.73 with 10, 0.77 with 14 and 0.78 with 20,
against the 0.80 targeted. With unequal pair weights the test's multiplier also depends on how
each pair's noise scales with its weight, which :math:`t_{K-1}` does not see:
on Gaussian contrasts it fell below the normal multiplier when every pair had
the same noise, and rose to about the t quantiles at the effective pair count
:math:`1/\sum_p w_p^2` when each pair's noise variance was inversely
proportional to its weight. ``MDEPoint.multiplier`` holds :math:`m_K` and
``MDEPoint.pair_sd`` the :math:`\mathrm{sd}_p`, and ``power_for_effect``
inverts the same form.

The program level is the headline: small arms are individually
under-powered (an arm of five pairs or fewer cannot reject at
:math:`\alpha = 0.05`, as above), whereas pooling across arms gives the program an
effective sample size equal to the total pair count and routinely detects
effects several points smaller than any one arm. Per-arm curves are stored
in ``results.power.arms``. The MDE is reported in outcome units and as a
percent of the size of the treated baseline,
:math:`100\,\mathrm{MDE}/|\text{baseline}|`, which is positive on an outcome
whose level is negative (a net margin, a change on the year before) and is
the score the automatic size ranks designs by, by default at :math:`1-\beta=0.80` power
for horizons :math:`X=2,\dots,12`; ``power_target``, ``power_alpha`` and
``power_post_periods`` configure this and ``compute_power=False`` skips it.

With ``power_budget``, each MDE is also stated as a minimum detectable
incremental return on ad spend (iROAS), ``MDEPoint.mde_iroas``. The budget
:math:`B` is the planned total change in spend over the post periods across
every treated geo of the program; for a go-dark test it is the size of the
cut. The reported return divides the pairs' weighted outcome contrast by their
weighted spend contrast (Return on ad spend, under Inference). The budget is
taken to be spent on the treated geos in proportion to their weight
(``weight_col``, or equally without it), so over :math:`X` periods the
denominator is a constant of the frozen design,

.. math::

   C = \frac{B\,g}{X},
   \qquad
   g = \frac{\sum_p w_p \big(\sum_{i\in T_p}\omega_i^2 \big/ \sum_{i\in T_p}\omega_i\big)}
            {\sum_{i\in T}\omega_i},

with :math:`T_p` pair :math:`p`'s treated geos and :math:`T` every treated geo
of the program, so each arm is charged its share of the one budget;
:math:`g` is ``spend_per_budget`` on each curve. If every geo returns
:math:`\theta` per unit of extra spend, every pair's outcome contrast moves by
:math:`\theta` times its spend contrast, so the estimate's error is the
outcome contrast's noise over :math:`C`.

That contrast is plain difference-in-differences, the post-period mean of the
pair's gap less the mean over all its pre periods, whatever ``att_augment`` and
``att_trend`` set for the ATT. Its noise therefore comes from that model's own
held-out residual, not the ATT's: the gap less its mean over :math:`\mathcal E`,
evaluated on :math:`\mathcal B`,

.. math::

   \widetilde e_{p,t} = \mathrm{gap}_{p,t} - \frac{1}{|\mathcal E|}
       \sum_{s\in\mathcal E}\mathrm{gap}_{p,s},
   \qquad t\in\mathcal B,

stored as ``SupergeoPair.ratio_resid``, with :math:`\widetilde\sigma_p^2` its
mean square as above and :math:`\widetilde\rho` the pooled lag-1
autocorrelation of these residuals (``results.power.ratio_serial_correlation``).
The numerator's MDE and the minimum detectable return are then

.. math::

   \widetilde{\mathrm{MDE}}(X) = \widetilde m_K
       \sqrt{\sum_p w_p^2\,\widetilde\sigma_p^2\,
             \big[f(X,\widetilde\rho)+f(T_0,\widetilde\rho)\big]},
   \qquad
   \mathrm{MDE}_{\mathrm{iROAS}}(X) = \frac{\widetilde{\mathrm{MDE}}(X)}{C}
     = \frac{X\,\widetilde{\mathrm{MDE}}(X)}{B\,g},

with :math:`\widetilde{\mathrm{MDE}}(X)` in ``MDEPoint.ratio_mde_absolute``
and the standard error under the root in ``MDEPoint.ratio_se``. At zero the
ratio's test is the sign-flip test of the outcome contrasts, so
:math:`\widetilde m_K` (``MDEPoint.ratio_multiplier``) takes the level's form
above. It equals :math:`m_K` in the t form. In the same-sign form a common return
moves pair :math:`p`'s outcome contrast by its spend contrast, proportional to
:math:`s_p=\sum_{i\in T_p}\omega_i^2\big/\sum_{i\in T_p}\omega_i`, so the
numerator :math:`N` reaches pair :math:`p` as :math:`N s_p/\sum_q w_q s_q`, and
the closed form takes the ratio's standard deviation
:math:`\widetilde{\mathrm{sd}}_p` times :math:`\sum_q w_q s_q / s_p` in place of
:math:`\mathrm{sd}_p`. With
``att_augment=False`` and ``att_trend=False`` the two residuals are the same
and :math:`\widetilde{\mathrm{MDE}}(X) = \mathrm{MDE}(X)`. On
google/trimmed_match's public example panel the augmented model with a trend
moves single windows' predicted spread by up to a factor of 2.5 from the plain
model's (:doc:`replications/pangeo_power`).

This is the supergeo paper's closed form,
:math:`\operatorname{Var}(\widehat\theta)=\sum_k D_k^2/B^2` with
:math:`D_k` the difference between pair :math:`k`'s halves without treatment
(Chen, Doudchenko, Jiang, Stein and Ying 2023, section 2, eq. (3), p. 8, under
a common return and a fixed budget, their Assumptions 1 to 3), in this
estimator's units, with the :math:`D_k` estimated from the held-out residuals
of plain difference-in-differences. ``results.power.budget_for_iroas(theta, X)``
inverts it: the budget at which :math:`\theta` is the minimum detectable
return. It needs no ``power_budget``.

Contributing pairs. Each point of the power analysis also reports how many
pairs carry the variance of the level's estimate, counted before the coins
from the pair weights :math:`w_p` and the held-out standard deviations
:math:`\mathrm{sd}_p` above (``MDEPoint.contributing_pairs``, and the
``program_contributing_pairs`` column of ``summary()``):

.. math::

   K_{\mathrm{c}} \;=\; \frac{\bigl(\sum_p w_p^2\,\mathrm{sd}_p^2\bigr)^2}
                             {\sum_p w_p^4\,\mathrm{sd}_p^4},

the number of equal contributions with the same concentration as the pairs'
shares of :math:`\operatorname{Var}(\widehat\theta)`. It equals the number of
pairs when each contributes the same share and falls toward 1 as one pair's
weight times noise dwarfs the rest. It differs from the effective number of
pairs, :math:`1/\sum_p w_p^2`, which counts weights and ignores the noise. The
interval from inverting the sign-flip test is exact for an effect that is the
same in every pair, at any count. When effects differ across pairs and the
interval is read as one for their weighted average, it can under-cover, and it
does so mostly at small counts (see "Inference" below). In simulation with 6 to
10 pairs, market sizes lognormal, weights equal or by size, and effects of
several shapes (``benchmarks/studies/supergeo/inference_signflip_warning.py``),
the share of designs whose interval covered the weighted average less than
0.93 of the time at a nominal 0.95 was:

=========================  ===========================
:math:`K_{\mathrm{c}}`     designs covering below 0.93
=========================  ===========================
under 1.5                  0.40
1.5 to 2                   0.26
2 to 2.5                   0.22
2.5 to 3                   0.17
3 to 4                     0.11
4 to 6                     0.06
6 or more                  0.02
=========================  ===========================

With a constant effect the share was 0 in every row. The count separates
designs by risk but does not decide one: whether a given design under-covers
also turns on how far its dominant pairs' effects depart from the average,
which no pre-period quantity shows. A count under 2 flagged a third of the
designs and caught 59% of those that under-covered. The count rises when the
pairs' halves are closer in size, or when no single pair has both a large
weight and a noisy contrast.

.. code-block:: python

   res = PANGEO({
       "df": df, "outcome": "sales", "arm": "arm",
       "unitid": "unit", "time": "time", "max_supergeo_size": 3,
       "power_budget": 50_000.0,
   }).fit()

   pw = res.power
   print(f"serial correlation rho = {pw.serial_correlation:.2f}")
   print(pw.summary())                       # MDE % and iROAS by horizon: program + arms
   print(pw.program.points[0].contributing_pairs)  # pairs carrying the variance
   print(pw.program.mde_pct_by_horizon()[8]) # detectable % lift after 8 weeks
   print(pw.power_for_effect(effect_pct=5.0, post_periods=8))  # invert: power
   print(pw.budget_for_iroas(2.0, post_periods=8))  # budget to detect an iROAS of 2

Time-based MDE with few pairs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The MDE above is infinite with five pairs or fewer at :math:`\alpha=0.05`,
because the sign-flip test takes its evidence from the pairs' coins and five
coins cannot make a result rare enough. Each point of the power analysis also
carries a second MDE that takes its evidence from time,
``MDEPoint.time_based``, and is finite at any number of pairs.

The held-out window :math:`\mathcal B` holds many short stretches in which
nothing was treated. Take every run of :math:`X` consecutive held-out periods,
as long as the planned experiment, and treat it as an experiment with no
effect. For pair :math:`p` and the run starting at period :math:`s`, with
:math:`g_{p,t}` the gap between the pair's halves,

.. math::

   e_{p,s} = \frac{1}{X}\sum_{t=s}^{s+X-1} g_{p,t}
             - \frac{1}{s-1}\sum_{t=1}^{s-1} g_{p,t}

is how far the pair's plain difference-in-differences contrast lands from
zero. Its mean square over the runs is the pair's noise at that horizon, and

.. math::

   v_p = w_p^2\,\overline{e_{p,s}^2},
   \qquad
   \mathrm{se} = \sqrt{\textstyle\sum_p v_p},
   \qquad
   \nu = \Big\lfloor \frac{|\mathcal B|}{X} \Big\rfloor
         \frac{\big(\sum_p v_p\big)^2}{\sum_p v_p^2},
   \qquad
   \mathrm{MDE}_{\mathrm{time}}(X)
     = \big(t_{\nu,1-\alpha/2}+t_{\nu,1-\beta}\big)\,\mathrm{se}.

The runs are as long as the experiment, so correlation between neighbouring
weeks is already in :math:`e_{p,s}` and no autocorrelation is estimated. The
degrees of freedom :math:`\nu` count runs that do not overlap, summed over the
pairs that carry the variance (the Welch-Satterthwaite approximation).

After the experiment, ``results.effects.time_based`` compares the pairs'
weighted contrast, the same one ``results.effects.randomization`` reports, with
the same standard error on the same degrees of freedom, and gives a p-value and
an interval per level. The contrast is that of the pairs in the experiment, and
the standard error that of the pairs in ``results.validation``, whose design
never read the held-out weeks. The pairs in the experiment were chosen to move
together over those weeks too, so their own gaps there understate how far they
will drift. On simulated panels with wandering factors, a test that took its
noise from them rejected a true hypothesis of no effect 16.3% of the time at a
nominal 5%, against 7.5% for the test as built (``refit.py``, below).

*Assumption (time-based results only).* Without the treatment, the gaps during
the experiment would have moved about as much as they did over the held-out
periods, and the pairs' gaps move independently given the coins.

*Remark.* A shock that reaches both halves of a pair equally cancels. The
assumption fails when a shock reaches one half and not the other and is larger
than any in the held-out periods. The time-based test then rejects too often,
as any method that forecasts from the pre-period does. The sign-flip test keeps
its level, since the shock was as likely to fall on either half, though it loses
power, and the estimate is off by the shock in both. PANGEO does not correct for
it: on a treated market the shock cannot be told from the effect.

Measured false-positive rates at a nominal 5%, and power at the reported MDE
against a nominal 80%
(``benchmarks/studies/supergeo/time_based.py``; simulated gaps, 1 to 10 pairs,
52 or 104 pre-periods, experiments of 4 or 8 periods):

==============================================  ===============  =============
Simulated gaps                                  false positives  power
==============================================  ===============  =============
independent or correlated weeks (AR up to 0.9)  0.02 to 0.06     0.78 to 0.82
unequal noise or weights, shared shocks         0.02 to 0.05     0.79 to 0.83
slow drift                                      0.03 to 0.06     0.76 to 0.80
experiment 1.5 times noisier than the past      0.06 to 0.19     0.71 to 0.74
a 3 sd shock to one half of one pair            0.29 to 0.99     0.53 to 0.71
==============================================  ===============  =============

On two public panels with no treatment, PANGEO's own pairs of single markets
gave, at 3, 5 and 10 pairs, false-positive rates of 0.04, 0.04 and 0.03 on
weekly store sales with 52 weeks of history, and 0.04, 0.04 and 0.06 with 104.
On GeoLift's daily panel they were 0.13, 0.14 and 0.22. Two of its markets fall
to a small fraction of their usual level for part of the experiment dates, the
shock the assumption rules out; without those two markets the rates were 0.02,
0.03 and 0.05. The markets were left out after the failure was seen, so the
last figures locate the cause and are not a remedy. The rates are averages over
start dates: on the store panel single start dates reached 0.27.

Reading it:

- With enough pairs for the sign-flip test (six at :math:`\alpha=0.05`), that
  test is the primary one, since it does not need the assumption. Choose the
  primary test before the experiment; reporting whichever is significant
  raises the false-positive rate of both.
- The held-out window should hold at least two runs that do not overlap. With
  one, the MDE is large and the test rejects less often than its level: at 52
  pre-periods and a 12-period experiment, the MDE at three pairs was 5.0 standard
  deviations of the estimate, against 3.1 for a 4-period one. ``frac_E`` sets the
  window's length. Shorter than the experiment, it gives no number (``nan``).
- A finite MDE is not a small one. On the store panel the median at three pairs
  was a lift of about 13%.
- The automatic choice of :math:`Q` and ``exclude_pairs="cv"`` read the
  held-out window to choose among designs, so the noise measured there is the
  chosen design's and can be flattered. A fixed ``max_supergeo_size`` without
  ``"cv"`` keeps the window unread by the design that is judged on it.

.. code-block:: python

   pt = res.power.program.points[2]          # one horizon
   print(pt.mde_pct)                         # from the coins: inf at 5 pairs
   print(pt.time_based.mde_pct)              # from the held-out weeks
   print(pt.time_based.independent_windows)  # runs that do not overlap
   # after the experiment, on a fit with post_col:
   print(res.effects.time_based_summary())

Trimmed Match power by simulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The closed form above is the error of the ratio. Trimmed Match (under
Inference) estimates the same return after setting aside the pairs whose
residuals are most extreme, and an estimate that chooses which pairs to set
aside has no closed-form variance. With ``power_simulations`` set to a number
of coin patterns, 200 say, each point on every curve also carries Trimmed
Match's error measured by simulation on the same held-out residuals,
``MDEPoint.trimmed``. The default, 0, runs no simulation. The simulation needs
``compute_power``; it reads only the design and its held-out window, so it
needs neither ``spend_col`` nor ``trimmed_match``, and ``trim_rate``,
``max_trim_rate`` and ``trim_rule`` set the trim of the fits it runs.

At horizon :math:`X`, each run :math:`j` of :math:`X` consecutive periods of
:math:`\mathcal B` is one window, and the mean of pair :math:`p`'s residual
:math:`\widetilde e_{p,t}` over it, :math:`d_{p,j}`, is the pair's contrast
with no effect. The pair's coin :math:`A_p=\pm 1` decides which half is
treated, and so the sign of that contrast. A budget spent as above gives pair
:math:`p` the spend contrast :math:`B\,s_p/(X\,\Omega_T)`, with
:math:`s_p=\sum_{i\in T_p}\omega_i^2\big/\sum_{i\in T_p}\omega_i` and
:math:`\Omega_T=\sum_{i\in T}\omega_i`, so that
:math:`g=\sum_p w_p s_p/\Omega_T`. Trimmed Match is equivariant in both
contrasts: adding :math:`\theta` times each pair's spend contrast to its
outcome contrast adds :math:`\theta` to the estimate, and multiplying every
spend contrast by :math:`c` divides the estimate by :math:`c`. Whatever the
return and the budget, its error on window :math:`j` is therefore

.. math::

   \widehat\theta_{\mathrm{TM}}-\theta
     = \frac{X}{B\,g}\;
       \mathrm{TM}\Big(\{w_pA_pd_{p,j}\}_p,\ \Big\{\frac{w_ps_p}{\sum_q w_qs_q}\Big\}_p\Big),

with :math:`\mathrm{TM}(y,x)` the Trimmed Match estimate from outcome
contrasts :math:`y` and spend contrasts :math:`x`. The simulation fits it to
every window under every coin pattern when the level's :math:`K` pairs have
no more than ``power_simulations`` of them (:math:`2^K`), so the result is
exact over the coins, and otherwise under that many patterns of independent
fair coins from a fixed seed, the same patterns on every window and horizon.
Without trimming the fit is the ratio, whose error on window :math:`j` is
:math:`\sum_p w_pA_pd_{p,j}` with mean square :math:`\sum_p w_p^2d_{p,j}^2`
over the coins.

``MDEPoint.trimmed`` holds Trimmed Match's root mean square error over every
window and draw (``rmse``, on the scale of ``ratio_se``: the return's error
times :math:`B\,g/X`), the median and the largest of the windows' root mean
square errors, and the ratio's root mean square error over the same windows
(``ratio_rmse``), so the two estimators are compared on the same periods and
coins.

The minimum detectable return is that of the test the analysis runs after the
experiment: an effect counts as detected when Trimmed Match's interval at
level :math:`1-\alpha` (Chen and Au, eq. (5.7)) excludes zero. The
equivariance above moves the interval with the estimate. A common effect
:math:`\tau` on the scale of ``rmse`` moves both ends of a fit's interval
:math:`[\ell,u]` by :math:`\tau`, so a window and draw detect :math:`\tau` when
:math:`\ell>-\tau` or :math:`u<-\tau`, and the fits with no effect give the
test's verdict at every effect. ``mde_absolute`` is the infimum of the effects
:math:`\tau\ge 0` that at least ``power_target`` of the windows and draws
detect, and with a budget ``mde_iroas`` is
:math:`\mathrm{mde\_absolute}\,X/(B\,g)`. ``null_rejection_rate`` is the share
of windows and draws whose interval excludes zero with no effect, the test's
size on the held-out periods. ``budget_for_iroas(theta, X,
estimator="trimmed")`` inverts the minimum detectable return, and
``summary()`` adds the simulated columns.

No closed form gives this test's minimum detectable effect at few pairs
(``benchmarks/studies/supergeo/PANGEO_ROADMAP.md``, phase 5, "Trimmed Match's
test"). On Gaussian contrasts at equal spend it is 2.03 times the normal
multiplier's, :math:`(z_{1-\alpha/2}+z_{1-\beta})\,\mathrm{rmse}`, at 3 pairs
and 1.19 times at 6, and the t quantiles at the chosen trim miss in both
directions. A trim chosen from the data raises the test's size from the
nominal 5% to between 6.6% and 10% from 4 pairs, and under the reference's
rule the normal critical value raises it further. With few pairs of unequal
spend the interval can be the whole line, which detects no effect; where too
many draws give one, ``mde_absolute`` is infinite, and so are ``mde_iroas``
and the budget.

Under the reference's rule the interval's ends are clipped to
:math:`\pm 10^{10}`, and an interval wider than :math:`10^6` standard errors,
an unbounded one among them, is replaced by the estimate plus or minus three
times the critical value times the standard error (google/trimmed_match). The
constants are in the units of the fit. The analysis fits in units of the
return, where an interval that reaches the clip is replaced whenever the
estimate plus :math:`10^6` standard errors stays inside :math:`\pm 10^{10}`.
The simulation's fits are in the units of the response, where a standard
error of :math:`2\times 10^4` keeps an unbounded interval as
:math:`\pm 10^{10}`, so they divide the responses by a power of two that puts
every estimate and standard error below one, and multiply the results back.
The interval is then the analysis's, whatever the units of the response. On
two pairs with responses of order :math:`10^5`, fitting in the response's units
put the minimum detectable return at 582,873 against the analysis's 36.8.
Under the paper's rule, which has no such constant, the division changes
nothing. The replacement is not nested in the intervals of other levels, so
under the reference's rule a stricter level can need a smaller effect: on
three pairs whose 99% intervals were all replaced by the estimate plus or
minus 7.7 standard errors, the 80% intervals were kept and reached up to 10.4
standard errors from the estimate, and the minimum detectable effect was 49.4
at 99% against 65.7 at 80%.

On google/trimmed_match's public design panel, set up as in
:doc:`replications/pangeo_power` (87 pairs of single geos, weekly sums before
week 48, a budget of 300,000), three pairs carry 99% of the ratio's mean
square error, pooled over each horizon's held-out windows. Trimmed Match sets
them aside. Its simulated error is 4% to 8% of the ratio's on the same windows
and coins at horizons of 2 to 12 weeks, and at 4 weeks its minimum detectable
return is 0.295 against the ratio's 5.77. At those horizons the test's
minimum detectable effect is 2.61 to 2.75 times the root mean square error,
against the normal multiplier's 2.80, and its interval excludes zero in 5.0%
to 6.7% of the windows and draws with no effect. Under the reference's rule with a
largest trim rate of 0.10, the simulation puts the root mean square error of
the return at 4 weeks at 0.131; on the four weeks after the design period,
Trimmed Match over the reference's 200 coins realizes 0.128.

Each fit keeps its estimate and its interval at level :math:`1-\alpha`. The
estimate, and so ``rmse``, does not depend on that level: the paper's rule
chooses the trim by the width of the 50% interval and the reference's by the
least standard error. Where every pair has
the same spend contrast (without ``weight_col``, pairs with the same number
of markets), the pairs' residuals keep their order whatever the return, and
the draws of every window are fitted together in one batch: on the panel
above, 200 draws at all eleven horizons took 0.6 seconds. Otherwise, with
``weight_col`` or with supergeos of different sizes, the order changes each
time two pairs' residuals cross as the return moves, and a fit finds its
root and its intervals on every stretch between crossings, up to
:math:`K(K-1)/2+1` of them, for every trim it considers. Each window and draw
is then a fit of its own, and a level costs windows times draws fits per
horizon. With each geo of the panel above weighted by its mean response, a
fit took 0.15 to 0.17 seconds at the 95% level, about 1.8 times the same fit
at the 50% level: the wider interval reaches more of the stretches, and fewer
of them can be passed over unexamined. A design with one arm simulates its
program once.

.. code-block:: python

   res = PANGEO({
       "df": df, "outcome": "sales", "arm": "arm",
       "unitid": "unit", "time": "time", "max_supergeo_size": 3,
       "power_budget": 50_000.0, "power_simulations": 200,
   }).fit()

   pw = res.power
   print(pw.summary())   # adds the simulated columns
   pt = next(p for p in pw.program.points if p.post_periods == 8)
   print(pt.trimmed.rmse / pt.trimmed.ratio_rmse)   # Trimmed Match's error over the ratio's
   print(pt.trimmed.mde_iroas, pt.trimmed.null_rejection_rate)   # its test's MDE and size
   print(pw.budget_for_iroas(2.0, post_periods=8, estimator="trimmed"))

Border share
^^^^^^^^^^^^

Markets that share a border share customers, commuters and media. A campaign
in a treated market can reach the control market next to it (spillover) or
draw its customers across the line (substitution), and either one moves the
comparison. PANGEO pairs markets whose sales move together, and neighbouring
markets often do, so the two halves of a pair are often neighbours, and the
border between two halves always has treatment on one side and control on the
other.

Given ``adjacency``, the border lengths between markets, each arm reports how
much of its border separates a treated market from a control market. Write
:math:`\ell_{ij} \ge 0` for the length of the border between geos :math:`i`
and :math:`j` of the arm's design (zero for none) and :math:`d_i \in \{0,1\}`
for the treatment dummy. Each pair's coin decides which half is treated and
the coins of different pairs are independent, so over the coins a border
separates treatment from control with probability

.. math::
   :label: borderscore

   s_{ij} \coloneqq \Pr(d_i \ne d_j) =
   \begin{cases}
     1 & i \text{ and } j \text{ in opposite halves of one pair},\\
     0 & i \text{ and } j \text{ in the same half},\\
     1/2 & i \text{ and } j \text{ in different pairs}.
   \end{cases}

The expected border share is the length-weighted mean of those probabilities,

.. math::
   :label: bordershare

   \eta \coloneqq \frac{\sum_{i<j} \ell_{ij}\, s_{ij}}{\sum_{i<j} \ell_{ij}},

and the realized share puts :math:`\mathbf{1}\{d_i \ne d_j\}`, under the
coins drawn, in place of :math:`s_{ij}`. One fair coin per market would give
every border probability 1/2, and so :math:`\eta = 1/2` on any map. A share
above 1/2 means the pairing puts more of the border between treatment and
control than market-level randomization would.

``results.border_share[arm]`` is a
:class:`~mlsynth.utils.pangeo_helpers.structures.BorderShareReport` with
``expected`` (:math:`\eta`), ``realized``, and the three parts of the border:
``across_halves`` (separated whatever the coins), ``within_halves`` (never
separated) and ``between_pairs`` (separated with probability 1/2), so that
``expected = across_halves + between_pairs / 2``. Borders to markets outside
the arm's design (an odd arm's excluded market, another arm's markets, markets
in the matrix but not in the panel) are outside the measure. Without
``separate_halves`` (below) the design does not change and the share is a
diagnostic. A share well above 1/2, on an outcome
where spillover is plausible, says the comparison leans on borders the pairing
created, and ``across_halves`` is the part no coin can move.

``adjacency`` is a square ``pandas.DataFrame`` indexed and columned by the
panel's unit identifiers: symmetric, non-negative and finite, zero for no
border, the diagonal not read. Entries of 1 for every border count borders
instead of weighting them by length. The matrix may name markets the panel
does not have; every panel market needs a row (all zeros for a market with no
border), and a missing one is refused before the design runs, by name, which
is also how a mismatch of identifiers shows. A table that lists each bordering
pair in both directions with the length of their shared boundary pivots to it
with ``long.pivot_table(index="unit", columns="neighbor", values="length",
fill_value=0.0)``.

.. code-block:: python

   import pandas as pd
   from mlsynth import PANGEO
   from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel

   df = make_seasonal_sales_panel(units_per_arm=12, arms=("A",), T=104, seed=0)
   units = sorted(df["unit"].unique())
   # The 12 markets on a 3 x 4 grid, every border of length 1.
   at = {u: divmod(k, 4) for k, u in enumerate(units)}
   adjacency = pd.DataFrame(
       [[float(abs(at[a][0] - at[b][0]) + abs(at[a][1] - at[b][1]) == 1)
         for b in units] for a in units],
       index=units, columns=units)

   res = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit",
                 "time": "time", "max_supergeo_size": 2,
                 "adjacency": adjacency, "display_graphs": False}).fit()
   share = res.border_share["A"]
   print(f"expected {share.expected:.2f}, realized {share.realized:.2f}, "
         f"between the halves of a pair {share.across_halves:.2f}")

Keeping the halves of a pair apart
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``separate_halves=True`` (it needs ``adjacency``) keeps two markets that share
a border out of opposite halves of one pair. Write :math:`A_g` and
:math:`B_g` for the two halves of group :math:`g`; the design then satisfies

.. math::

   \ell_{ij} = 0 \quad \text{for every } i \in A_g,\ j \in B_g
   \text{ and every group } g,

so no border scores 1 in :eq:`borderscore`: a border inside one pair lies
inside one half, and ``across_halves`` is 0. The expected share is then
:math:`\eta = \texttt{between\_pairs}/2 \le 1/2`, with equality only when no
border lies inside a half. Bordering markets can still sit in different
pairs, where each pair's coin separates them half the time; the setting
removes the borders that the pairing itself puts between treatment and
control.

``separate_threshold`` sets which entries of ``adjacency`` count. The rule
above is its default, 0: every positive entry is a border. With a threshold
:math:`\tau \ge 0` the design satisfies

.. math::

   \ell_{ij} \le \tau \quad \text{for every } i \in A_g,\ j \in B_g
   \text{ and every group } g,

so two markets are kept apart when their entry is above :math:`\tau`, and an
entry equal to it is not. The use is a table of commuting or shopping flows
in place of border lengths: for each two markets, the workers who live in one
and work in the other, summed over both directions so that the table is
symmetric. Such a table has a positive entry for almost every two markets,
and at 0 no design keeps them all apart. The threshold, in the table's
units, names the flows large enough to carry a campaign across.
``border_share`` reads every entry whatever the threshold, so with
:math:`\tau > 0` ``across_halves`` is the share of the flow, each entry at
most :math:`\tau`, left between the halves of a pair.
``results.metadata["separate_threshold"]`` records the threshold and
``results.metadata["separated_pairs"]`` the number of market pairs it keeps
apart; a count of 0 means the threshold is at or above every entry between
the panel's markets, and the design is the one without the setting.

The design is the cheapest one under the constraint. Each group is split only
where no border crosses between its halves, and its cost is the cheapest such
split's. A group whose every split crosses a border (two neighbours as a pair,
or three markets in a chain) is given a cost above anything a design of
groups that split can reach: the least power of two above :math:`2(\lfloor
n/2 \rfloor + 1)` times the dearest such group, where :math:`n` is the arm's
size and a design holds at most :math:`\lfloor n/2 \rfloor` groups
(``mlsynth.utils.pangeo_helpers.columns.blocked_cost``). Every exact path
(the matcher for pairs, the search and its proof, the automatic strata, the
search past the column limit) then solves the constrained problem, and the
design holds a crossing group only when no design avoids one. Pairs under the
paper's objective (``objective="supergeo_total"``) are otherwise sorted by
their totals in closed form; that ordering argument does not hold once some
pairs are forbidden, so with the setting the pairs go to the blossom matcher.
The constraint can only raise the design's in-sample cost, since it chooses
among fewer splits.

When the design still puts two bordering markets in opposite halves, the fit
raises and names them. A proved optimum at zero gap means no design avoids
it, and raises ``PangeoNoDesignError``, an ``MlsynthDataError``: a market that
borders every other market of its arm fits in no group, since the other half
would hold a neighbour. Larger halves can help elsewhere: at
``max_supergeo_size=1`` two neighbours can never form a pair, while at 2 or
more they can share a half. With ``max_supergeo_size=None`` the automatic
choice of :math:`Q` skips a :math:`Q` with no design that keeps the halves
apart, and raises when every :math:`Q` is one. A design
that is not proved optimal (the automatic strata alone, or a search with
``mip_rel_gap`` or ``mip_abs_gap`` above 0) raises
``MlsynthEstimationError``: the search did not find a design that keeps the
halves apart. ``results.metadata["separate_halves"]`` records the setting.
On the grid above:

.. code-block:: python

   for separate in (False, True):
       res = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit",
                     "time": "time", "max_supergeo_size": 2,
                     "adjacency": adjacency, "separate_halves": separate,
                     "display_graphs": False}).fit()
       share = res.border_share["A"]
       print(f"separate_halves={separate}: expected {share.expected:.2f}, "
             f"between the halves of a pair {share.across_halves:.2f}, "
             f"inside a half {share.within_halves:.2f}")

.. code-block:: text

   separate_halves=False: expected 0.65, between the halves of a pair 0.29, inside a half 0.00
   separate_halves=True: expected 0.41, between the halves of a pair 0.00, inside a half 0.18

Spend balance
^^^^^^^^^^^^^

An advertising test changes spend: a heavy-up adds spend in the treated
markets, and a go-dark turns their spend off. The supergeo paper's variance,
:math:`\operatorname{Var}(\widehat\theta) = B^{-2} \sum_k (Z_{k+} -
Z_{k-})^2` (Chen et al., arXiv:2301.12044v1, section 2, eq. (3)), divides by a
budget :math:`B` that the assignment does not move: the treated markets'
spend less the control markets' is the same :math:`B` under every
assignment (section 2, Assumption 2, "Fixed budget"). A heavy-up whose total
is set in advance meets it. A go-dark does not: the spend it removes is the
treated markets' whole spend, the spend of whichever half each pair's coin
treats. A heavy-up that raises every treated market's spend by one
proportion :math:`r` (Assumption 4, "Proportional spend") keeps :math:`B`
fixed by setting :math:`r` after the draw, at :math:`B` over the treated
markets' spend, so :math:`r` moves with the coins instead (section 2.2).

Given ``spend_col``, the design reads each designed market's spend summed
over the pre-period rows, the panel's record of the spend a go-dark would
cut. Write :math:`S_{k+}` and :math:`S_{k-}` for the spend of pair
:math:`k`'s two halves (a supergeo's spend is its markets' summed) and
:math:`A_k \in \{-1, +1\}` for its coin, :math:`+1` when it treats the
:math:`+` half. The treated halves' spend is

.. math::
   :label: treatedspend

   B(A) = B_0 + \frac{1}{2} \sum_k A_k g_k, \qquad
   B_0 = \frac{1}{2} \sum_k (S_{k+} + S_{k-}), \qquad g_k = S_{k+} - S_{k-}.

The coins are independent and fair, so over them :math:`B(A)` has mean
:math:`B_0`, half the designed markets' spend; it ranges over
:math:`[\sum_k \min(S_{k+}, S_{k-}),\ \sum_k \max(S_{k+}, S_{k-})]`, since
each pair's term reaches either end on its own coin; and its standard
deviation is :math:`\frac{1}{2} (\sum_k g_k^2)^{1/2}`. A pair whose halves
spend alike moves the cut little whatever its coin; a pair with a heavy
spender in one half moves it by half the gap.

``results.spend_balance`` holds a ``program`` report and one per arm in
``arms``, each a
:class:`~mlsynth.utils.pangeo_helpers.structures.SpendBalanceReport`:
``total`` (:math:`2 B_0`), ``treated`` (:math:`B(A)` under the coins drawn),
``least`` and ``most`` (the range), ``sd``, ``largest_gap`` (the largest
:math:`|g_k| / (S_{k+} + S_{k-})`), ``n_pairs``, ``periods``, and four of
them as shares of ``total`` (``share``, ``share_least``, ``share_most``,
``share_sd``). The shares do not depend on the window's length; the amounts
are over its ``periods`` periods. The arms' coins are independent, so the
program's range and variance are the arms' added. A market in no pair (an
odd arm's excluded market) is outside the measure.

Without ``max_pair_spend_gap`` (below) the design does not read spend, so the
report describes the design chosen on the outcome alone. Spend is an amount
paid: a negative value in the design
window is refused, naming the market and the period, and a missing or
non-finite one is refused as the outcome's is. Without ``post_col`` the whole
panel is the design window and ``spend_col`` gives the report alone; with
it, the post rows also give the incremental return on ad spend (*Inference*
below).

.. code-block:: python

   import numpy as np
   from mlsynth import PANGEO
   from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel

   df = make_seasonal_sales_panel(units_per_arm=12, arms=("A",), T=104, seed=0)
   rng = np.random.default_rng(1)
   level = {u: rng.uniform(1.0, 50.0) for u in df["unit"].unique()}
   df["spend"] = df["unit"].map(level) * rng.uniform(0.8, 1.2, size=len(df))

   res = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit",
                 "time": "time", "max_supergeo_size": 2, "spend_col": "spend",
                 "display_graphs": False}).fit()
   sb = res.spend_balance.program
   print(f"treated {sb.share:.2f} of the designed spend, {sb.share_least:.2f} "
         f"to {sb.share_most:.2f} over the coins, standard deviation "
         f"{sb.share_sd:.2f}; largest pair gap {sb.largest_gap:.2f}")

.. code-block:: text

   treated 0.39 of the designed spend, 0.39 to 0.61 over the coins, standard deviation 0.08; largest pair gap 0.49

The design holds three pairs, so there are eight assignments, and these
coins drew the one with the least spend: a go-dark would cut 39% of the
designed markets' spend, against 50% on average over the coins and 61% at
most.

Balancing each pair's spend
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``max_pair_spend_gap`` (a share :math:`\tau \in [0, 1)`; it needs
``spend_col``) keeps the two halves of every pair close in spend:

.. math::
   :label: spendgap

   |S_{k+} - S_{k-}| \le \tau\, (S_{k+} + S_{k-}) \qquad \text{for every pair } k.

Whatever its coin, each pair's treated half then holds between
:math:`(1 - \tau)/2` and :math:`(1 + \tau)/2` of the pair's spend, and so
does the design's treated share, since by :eq:`treatedspend`
:math:`|B(A) - B_0| \le \frac{1}{2} \sum_k |g_k| \le \tau B_0`. At
:math:`\tau = 0` every pair's halves spend alike. In the report,
``largest_gap`` is then at most :math:`\tau`, and ``share_least`` and
``share_most`` lie in :math:`[(1 - \tau)/2, (1 + \tau)/2]`, up to the
rounding slack below.

The constraint acts on each group's splits, as ``separate_halves`` does. A
group is split only where its halves meet :eq:`spendgap`, at the cheapest
such split, and a group with no such split costs more than any design of
groups that split (*Keeping the halves of a pair apart* above); with both
settings a split must meet both. Every exact path then solves the
constrained problem. Pairs under ``objective="supergeo_total"`` keep the
sorted pairing when all of its pairs meet the gap, since the cheapest design
of all is then the cheapest within it, and go to the blossom matcher
otherwise; ``results.metadata["solver"]`` says which. The constraint can
only raise the design's in-sample cost, since it chooses among fewer splits.

Each half's spend is a floating-point sum, so the test reads a computed
ratio. A group of :math:`m` markets admits a split when
:math:`\operatorname{fl}(|S_A - S_B| / (S_A + S_B)) \le
\operatorname{fl}(\tau + c)`, with each half summed in ascending order of the
panel's rows, :math:`c = 4\gamma_{m+2}`, :math:`\gamma_n = nu/(1 - nu)` and
:math:`u = 2^{-53}`; a split where neither half spends meets any gap. The
test never refuses a split whose gap in exact arithmetic is at most
:math:`\tau`, and admits none whose gap passes :math:`\tau + 2c`, which for
groups of up to six markets (``max_supergeo_size=3``) is at most
:math:`\tau + 7.1 \times 10^{-15}`. The proof is in the docstring of
``mlsynth.utils.pangeo_helpers.columns._split_gap_ok``, and a property test
checks the rule against exact rational arithmetic. The bound needs the
designed markets' spend to total at most :math:`2^{1020}` (about
:math:`1.1 \times 10^{307}`); a larger total is refused, and rescaling the
spend leaves every ratio as it is.

When no design meets the gap, the fit raises ``PangeoNoDesignError``, an
``MlsynthDataError``, naming a group the optimum splits past it and its
halves' spend. A design that is not proved optimal at zero gap raises
``MlsynthEstimationError`` instead, as with ``separate_halves``: the search
did not find a design within the gap. Larger halves can meet a gap that
pairs of markets cannot. Of markets that spend 1, 2, ..., 8, every design of
pairs holds a pair at least a third apart (market 1's nearest is market 2),
while halves of two markets can balance (:math:`\{1, 4\}` and
:math:`\{2, 3\}` spend 5 each). With ``max_supergeo_size=None`` the
automatic choice of :math:`Q` skips a :math:`Q` with no design within the
gap, and raises the gap's error when every :math:`Q` is one.
``results.metadata["max_pair_spend_gap"]`` records the setting. On the panel
above:

.. code-block:: python

   for tau in (None, 0.1):
       res = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit",
                     "time": "time", "max_supergeo_size": 2, "spend_col": "spend",
                     "max_pair_spend_gap": tau, "display_graphs": False}).fit()
       sb = res.spend_balance.program
       print(f"max_pair_spend_gap={tau}: {sb.share_least:.2f} to "
             f"{sb.share_most:.2f} over the coins, largest pair gap "
             f"{sb.largest_gap:.2f}")

.. code-block:: text

   max_pair_spend_gap=None: 0.39 to 0.61 over the coins, largest pair gap 0.49
   max_pair_spend_gap=0.1: 0.50 to 0.50 over the coins, largest pair gap 0.01

With the gap, no pair's halves differ in spend by more than 1% of the pair's
spend, and a go-dark cuts about half the designed spend whichever way the
coins fall.

Limits on the go-dark cut
^^^^^^^^^^^^^^^^^^^^^^^^^

A business usually states its limit on the cut itself, not on each pair:
the go-dark may remove at most so much spend, or must remove at least so
much for the test to have power. ``budget_cap``, ``budget_floor`` and
``max_cut_sd`` (each optional; they need ``spend_col``) hold each arm's cut
:eq:`treatedspend` within such limits over every assignment, in the units of
``spend_col`` summed over the design window:

.. math::
   :label: budgetrows

   \sum_k \max(S_{k+}, S_{k-}) \le \text{cap}, \qquad
   \sum_k \min(S_{k+}, S_{k-}) \ge \text{floor}, \qquad
   \tfrac{1}{2} \Big(\sum_k g_k^2\Big)^{1/2} \le \text{max\_cut\_sd}.

Each arm is held to its own limits: the arms' coins are independent, and
each arm is designed as its own problem. Each limit is one linear row over
the columns of the exact-cover program, one column per group and split, so
the design keeps its objective and meets the limits only as far as they
require. A design that is cheapest without the limits and meets them is
cheapest with them, since the rows only remove designs. So each arm is
designed without the limits first, its cut is checked, and the design is
kept when it meets them. Only an arm whose design breaks a limit is
re-designed through the program with the rows, which the branch and bound
solves to a gap of zero.

The rows read a split's halves, so the program holds more than each group's
cheapest split: a dearer split of the same group can have halves that spend
closer together. Within a group the halves' total is fixed, so the cut's
largest and smallest terms and its variance all move with the gap
:math:`|g_k|` alone, and a split that costs at least as much as another of
its group and has at least its gap is never needed. The program keeps every
split no other split of its group beats on both. With ``separate_halves`` or
``max_pair_spend_gap`` each split must meet those too. An arm of pairs with
an odd count leaves one market out, chosen with the pairs.

Every design cuts at least half its markets' spend in some assignment and at
most half in some other, since :math:`\max(a, b) \ge (a + b)/2 \ge \min(a,
b)`. A cap below half an arm's spend, or a floor above it, therefore admits
no design, and the fit raises ``MlsynthConfigError`` naming the value the
limit needs; for an odd arm of pairs the bound is half the spend less the
largest market's (the cap) or the smallest's (the floor). Limits that no
design meets for another reason raise ``PangeoNoDesignError``, and the
automatic choice of :math:`Q` skips a :math:`Q` with no such design.

``results.budget_limits`` holds one
:class:`~mlsynth.utils.pangeo_helpers.structures.BudgetLimitsReport` per
arm: the limits, the cut's ``most``, ``least`` and ``sd``, ``binding`` (the
limits the design without them broke, empty when it met them), and the
design cost with and without the limits, whose ratio is the limits' price in
the design's objective. The limits act on each arm as one problem, so they
are not built with strata, ``exclude_pairs``, or an arm designed on automatic
strata (past ``MAX_COLUMNS`` or ``max_stratum_size``). The program with the
rows enumerates every split of every group, so it suits arms of tens of
markets at small :math:`Q`; a Lagrangian matcher for pairs and bounds inside
the certified search are planned (``PANGEO_ROADMAP.md``, phase 5e). On the
panel above, a cap of 55% of the designed spend:

.. code-block:: python

   total = res.spend_balance.program.total
   for share in (None, 0.55):
       cap = None if share is None else share * total
       res = PANGEO({"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit",
                     "time": "time", "max_supergeo_size": 2, "spend_col": "spend",
                     "budget_cap": cap, "display_graphs": False}).fit()
       sb = res.spend_balance.program
       print(f"cap {share}: most {sb.share_most:.2f}, sd {sb.share_sd:.3f}")
       if cap is not None:
           rep = res.budget_limits["A"]
           print(f"binding {rep.binding}, cost {rep.cost / rep.cost_unconstrained:.3f}x")

.. code-block:: text

   cap None: most 0.61, sd 0.076
   cap 0.55: most 0.50, sd 0.002
   binding ('budget_cap',), cost 1.506x

The design without the cap would cut up to 61% of the spend. With it, every
assignment cuts 50%, and the design's in-sample cost is 1.5 times the
unconstrained optimum's: on this panel the cap is met only by halves that
spend nearly alike.

Stage 2 --- evaluation by Augmented DiD
---------------------------------------

The launched design
^^^^^^^^^^^^^^^^^^^

The effect is the difference between the markets that were treated and the
markets that were not, so the analysis has to know which were. The design run
reports it, one row a market, on ``results.design_table``: the market, its arm,
its group, which of the group's supergeos holds it, and whether that supergeo
was treated. Save the table when the experiment is launched and give it back
when it is analysed.

.. code-block:: python

   import pandas as pd
   from mlsynth import PANGEO

   options = {"outcome": "sales", "arm": "arm", "unitid": "unit",
              "time": "time", "max_supergeo_size": 2}
   design = PANGEO({"df": history, **options}).fit()
   design.design_table.to_csv("launched.csv", index=False)

   # after the experiment
   res = PANGEO({"df": panel, "post_col": "post",
                 "launched_design": pd.read_csv("launched.csv"),
                 **options}).fit()
   print(res.effects.summary())

``launched_design`` also takes the design run's results themselves. The names
of the groups and the order of the rows carry no meaning, and ``part`` may be
left out of a table of pairs, so a design kept in a spreadsheet can be given as
it is. A table that is not a design is refused, and so is one that does not fit
the panel, with the market, the group or the arm named.

Without ``launched_design`` the fit makes a design again from the pre-period
rows and warns with ``PangeoRemadeDesignWarning``. The search gives the same
design on the same rows every time, and those are the design run's rows only if
nothing has changed since. The weeks between the design and the launch are
pre-period rows too. Two things then change which markets count as treated.
First, many designs cost nearly the same, so a few more weeks make another one
the cheapest, and its new groups are tossed afresh. Second, the coins are dealt
to the groups in the order of their first markets, so a group that did not
change can be dealt another coin when a group before it has.

``benchmarks/studies/supergeo/launched.py``
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/studies/supergeo/launched.py>`__)
designs 24 simulated panels of 48 markets on 48 weeks, launches each design some
weeks later and plants an effect of 10% of the average market's sales. The last
two columns are the median estimate over the true effect.

======================  ===============  =================  ==============  ================
weeks before launch     groups found     markets that       design made     launched design
                        again, of 288    changed sides,     again           read
                                         median of 48
======================  ===============  =================  ==============  ================
0                       288              0                  1.01            1.01
1                       224              0                  1.00            1.01
2                       144              13                 0.44            1.01
4                       48               18                 0.25            1.02
======================  ===============  =================  ==============  ================

With one week between, most designs come out the same and the others do not: the
worst estimate was 0.19 of the effect. With four, the launched groups cost a
median of 4.6% more on the 52 weeks than the cheapest groups there, and 2 of
the 48 found again had the other half treated.

The effects, the parallelism and the balance on the result are the launched
design's, measured on every pre-period week of the panel. One design is still
solved for, on the first weeks of the pre-period, because the power analysis
and the time-based test need the noise of weeks a design did not read, and
which weeks the launched design read is not on the table. It is made under the
same options, with the launched design's size when ``max_supergeo_size`` is not
given, and is on ``results.validation``. ``results.design_source`` is
``"launched"`` for a design read back and ``"solved"`` otherwise.

The estimator
^^^^^^^^^^^^^

Once the experiment has run, pass a ``post_col`` (a :math:`0/1` indicator of
post-treatment periods, as in LEXSCM) and the design it ran,
``launched_design`` (*The launched design*, below).
``results.effects`` carries the realised ATT at the arm and program
levels using the Augmented Difference-in-Differences estimator of Li &
Van den Bulte (2022). Both the pre and the post rows are read through
:func:`mlsynth.utils.datautils.geoex_dataprep`, which refuses a duplicate or
absent unit-period and a missing or non-finite outcome among the design's
units with ``MlsynthDataError``; a geo that appears only in the post rows is
ignored.

Fix a level (an arm, or the program) and write :math:`y^{T}_t` for its
treated supergeo aggregate and :math:`y^{C}_t` for its control supergeo
aggregate, both weighted across the level's pairs by :math:`w_p` above. The
counterfactual is the pre-period least-squares projection

.. math::
   :label: adid

   y^{T}_t = \delta_1 + \delta_2\,y^{C}_t + e_t,
   \qquad t = 1,\dots,T_0 .

This is their equation (2.4), p. 3. It *augments* plain DiD in one way: the
control scale :math:`\delta_2` is estimated, not fixed at :math:`1`
(``att_augment``, default ``True``). With regressor
:math:`\mathbf{x}_t=(1,\,y^{C}_t)^{\top}` and OLS estimate :math:`\widehat{\boldsymbol{\delta}}`, the per-period effect and the ATT are

.. math::

   \widehat u_t \coloneqq y^{T}_t - \mathbf{x}_t^{\top}\widehat{\boldsymbol{\delta}},
   \qquad
   \widehat\tau \coloneqq \frac{1}{T_{\mathrm{post}}}
       \sum_{t=T_0+1}^{T} \widehat u_t .

The percent ATT is taken relative to the post-period counterfactual
(cf. :func:`mlsynth.utils.resultutils.effects.calculate`), not the
pre-treatment baseline:

.. math::

   \widehat\tau_{\%} \coloneqq 100\times\frac{\widehat\tau}{\bar y^{0}_{\mathrm{post}}},
   \qquad
   \bar y^{0}_{\mathrm{post}}
     \coloneqq \frac{1}{T_{\mathrm{post}}}\sum_{t=T_0+1}^{T} \mathbf{x}_t^{\top}\widehat{\boldsymbol{\delta}}
     = \frac{1}{T_{\mathrm{post}}}\sum_{t=T_0+1}^{T}\big(y^{T}_t-\widehat u_t\big).

The optional time trend
^^^^^^^^^^^^^^^^^^^^^^^

``att_trend=True`` adds a straight line in time to :eq:`adid`,

.. math::

   y^{T}_t = \delta_1 + \delta_2\,y^{C}_t + \gamma\,t + e_t .

The line is PANGEO's own addition and was its default until this version. Li &
Van den Bulte's estimator has none, and their argument is that it needs none:
the trends the two supergeos share, straight or curved, already move
:math:`y^{C}_t`, so regressing on it removes them. What a line can remove
besides is a steady drift of one supergeo away from the other. What it costs is
precision, since the line is fitted before the experiment and extended past it.
With independent errors of variance :math:`\sigma^2`, plain DiD's estimate has
variance :math:`\sigma^2(1/T_0+1/T_{\mathrm{post}})`, and fitting a line adds

.. math::

   \sigma^2\,\frac{3\,(T_0+T_{\mathrm{post}})^2}{T_0\,(T_0^2-1)} ,

the square of the distance between the middles of the two windows over the sum
of squares of the pre-period weeks about theirs. With a year of weekly history
and an eight-week test the standard error grows by 24%; with four years, by 6%.

Which side wins is a property of the data, and the study
``benchmarks/studies/supergeo/refit.py`` shows both
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/studies/supergeo/refit.py>`__).
Nothing is treated in it, so an estimate's distance from zero is its error. The
panels are simulated, 24 geos over 52 weeks, and one thing is added at a time;
the last row draws 24 of 44 stores from ``basedata/walmart_weekly_sales.csv``,
with 104 weeks of log sales. The test lasts eight weeks, supergeos hold at most
two geos, and each error is over that of the defaults (no trend, a design made
on every week), so a number below 1 beats them. The last column is PANGEO as it
was: the trend, and the design made on the first 70% of the weeks.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Panels
     - ``att_trend=True``
     - Smaller MDE's choice
     - The earlier defaults
   * - Shared factors, independent from week to week
     - 1.22 (1.15 to 1.28)
     - 1.02 (1.00 to 1.05)
     - 1.23
   * - ... and a yearly season
     - 1.90 (1.79 to 2.02)
     - 1.07 (1.03 to 1.12)
     - 1.91
   * - Shared factors that wander
     - 0.90 (0.83 to 0.99)
     - 0.92 (0.85 to 0.99)
     - 0.89
   * - ... and seasons, and a straight-line trend of each geo's own
     - 0.83 (0.78 to 0.89)
     - 0.95 (0.92 to 0.98)
     - 0.94
   * - Walmart stores
     - 0.86 (0.82 to 0.90)
     - 0.88 (0.85 to 0.91)
     - 0.85

Fitting the line raises the error by 22% where nothing drifts, and nearly
doubles it where the pre-period holds a season, part of which the line mistakes
for drift. It lowers the error by 10% to 17% where supergeos drift apart, the
stores among them, and there the earlier defaults had the smaller error too: on
the stores the present ones raise it by 18%. So the choice should be made on
the panel at hand, before the experiment: fit the design under both settings
and keep the one with the smaller MDE in ``results.power``. Its noise is the held-out
residual of the same regression, so the smaller MDE is the setting that
predicted this panel's held-out weeks better. That rule is the table's third
column. It came within 7% of the better setting in four rows and within 14% in
the other. The choice reads no post period, so the sign-flip test stays exact
under it.

Inference
^^^^^^^^^

Li & Van den Bulte (2022, Prop. 3.1--3.3) show
:math:`\sqrt{T_{\mathrm{post}}}\,(\widehat\tau-\tau)\xrightarrow{d}
N(0,\Sigma_1+\Sigma_2)`, where :math:`\Sigma_1` is the variance from
estimating :math:`\boldsymbol{\delta}` and :math:`\Sigma_2` from averaging the
post-period errors. Their Web Appendix C.13 gives the
prediction-variance estimator

.. math::
   :label: adidvar

   \widehat{\operatorname{Var}}(\widehat\tau)
     = \widehat\omega^2\Big[\,
         \bar{\mathbf{x}}_{\mathrm{post}}^{\top}
         \Big(\textstyle\sum_{t=1}^{T_0} \mathbf{x}_t \mathbf{x}_t^{\top}\Big)^{-1}
         \bar{\mathbf{x}}_{\mathrm{post}}
         \;+\; \frac{1}{T_{\mathrm{post}}}\Big],

with :math:`\bar{\mathbf{x}}_{\mathrm{post}}=T_{\mathrm{post}}^{-1}\sum_{t>T_0}\mathbf{x}_t`.
The first bracketed term is :math:`\Sigma_1` (it inflates automatically when
the post-period control drifts outside its pre-period range, pricing the
extrapolation uncertainty) and the second is :math:`\Sigma_2`. The residual
variance :math:`\widehat\omega^2` is estimated over the long pre-period as a
Newey--West/Bartlett long-run variance with truncation lag
:math:`\lfloor T_0^{1/4}\rfloor` (Li & Van den Bulte's
:math:`O(T^{1/4})` rule); lag :math:`0` is the i.i.d. case
:math:`\widehat\omega^2=\widehat e^{\top}\widehat e/(T_0-k)` for :math:`k` regressors.
PANGEO reports its square root as ``se``, but neither the interval nor the
p-value uses it. On simulated designed panels
(``benchmarks/studies/supergeo/adid_rca.py``; PANGEO_ROADMAP.md, phase 5f,
item 4) the normal interval built on it rejected
a true null of no effect 7 to 16% of the time at a nominal 5%, for three
reasons. The critical value was normal where the authors recommend
:math:`t_{T_0-2}` for short series (p. 7). The design is chosen on the same
pre-period the regression is fitted on, so the pre-period residuals were 19 to
31% smaller than the post-period errors they stand in for. And the groups'
treated and control halves do not share their loadings exactly, which leaves
serial correlation in the error that a year of pre-period residuals cannot
estimate.
The last two are not repaired by a better variance formula: the pre-period
does not carry the information.

The coins do. The design is fixed before them, so the p-value and the interval
come from a sign-flip test whose statistic is the augmented DiD estimate
itself: under each sign pattern :math:`s` (pair :math:`k` keeps its assignment
when :math:`s_k=+1` and swaps its halves when :math:`s_k=-1`) the regression is
refitted and the ATT recomputed, and the p-value of no effect is the share of
patterns whose estimate is at least as far from zero as the observed one. Under
the hypothesis that every pair's effect is :math:`\theta`, every coin outcome is
equally likely, so the test has its nominal size for any design fixed before the
coins (Ritzwoller, Romano and Shaikh, Theorem 2.1, for any statistic). The
patterns are all :math:`2^P` up to 14 pairs, else the observed assignment and
19,999 drawn ones. On the simulated designs the test rejected a true null 3.7
to 5.6% of the time at 5%, against 7.5 to 12.7% for the normal interval on the
same draws.

The interval is the set of effects :math:`\theta` the test does not reject. The
pre-period fit does not depend on :math:`\theta`, so the estimate under pattern
:math:`s` is linear in it, :math:`a_s+b_s\theta` with
:math:`b_s=-u_s+(1-u_s)\widehat\delta_{2,s}`, where :math:`u_s` is the weight
share of pairs kept and :math:`\widehat\delta_{2,s}` that fit's control
coefficient (1 for plain DiD). Pattern :math:`s` counts when
:math:`(a_s+b_s\theta)^2\ge(\widehat\tau-\theta)^2`, a quadratic inequality,
and the accepted set comes from sorting the roots, without a grid. Every pattern
counts at :math:`\theta=\widehat\tau`, so the estimate is always inside. When
some :math:`|b_s|>1` that pattern counts on two rays and the accepted set can
have a hole; ``ci_is_interval`` says so, and the bounds are then its outermost
points.

Design-based inference. Because treatment is randomised *within* each supergeo pair, PANGEO also
reports an assumption-light *design-based* companion at
``results.effects.randomization`` (per arm and for the program). Let
:math:`d_k` be the antisymmetric within-pair difference-in-differences
contrast --- treated-minus-control, level-removed --- which negates exactly
when a pair's assignment is flipped. Under the sharp null of no effect the
only randomness is the assignment, so the null distribution of the
weighted-mean statistic is generated by the :math:`2^{P}` sign flips
:math:`\{\sum_k w_k s_k d_k : s\in\{\pm1\}^{P}\}`; the two-sided permutation
p-value is the share with :math:`|\text{stat}|\ge|\text{observed}|`.
Up to 14 pairs every pattern is enumerated. Past that the patterns are the
observed assignment and 19,999 drawn from a fixed seed: a test on drawn
patterns keeps its level when the observed assignment is one of them
(Ritzwoller, Romano and Shaikh, Remark 2.1), and without it a p-value of zero
is possible, which rejects at every level. Beside it PANGEO reports a
leave-one-out standard error,
``se_loo``, which centres each contrast on the weighted mean of the other
pairs,

.. math::

   \widehat{V} = \sum_k w_k^2 \bigl(d_k - m_k\bigr)^2,
   \qquad m_k = \frac{\sum_{j\ne k} w_j d_j}{\sum_{j\ne k} w_j},

and the :math:`t_{P-1}` interval ``ci_lower``, ``ci_upper`` is
:math:`\widehat\tau \pm t_{P-1}\sqrt{\widehat V}`. Averaged over the coins,
:math:`\widehat V` is at least the variance of :math:`\widehat\tau` for any
weights fixed before the coins. The matched-pair standard error
``se_pair``, :math:`\sqrt{\sum_k w_k^2 (d_k-\widehat\tau)^2\,P/(P-1)}`, which
reduces to :math:`\mathrm{sd}(d_k)/\sqrt{P}` under equal weights, falls
below the variance on average when the weights are unequal, so it is reported
but no longer sets the interval. Both depend on how many pairs carry the
estimate, measured by the effective number of pairs ``n_effective``,
:math:`1/\sum_k w_k^2`: :math:`P` at equal weights and fewer as the weights
spread. In simulation the leave-one-out interval covered 0.914 to 0.939 (median
over designs, nominal 0.95) with 8 to 16 effective pairs and 0.942 or more
from 21 up (``benchmarks/studies/supergeo/inference_se.py``), so below 20
effective pairs the fit raises a ``PangeoFewPairsWarning`` that points to the
inverted interval below. The permutation p-value
cannot fall below :math:`2/2^{P}` (1/20,000 with drawn patterns), so a
design with few pairs honestly reports
weak design-based evidence even when the model-based SE is tight --- the same
:math:`P`-versus-power tension the ``q_sweep`` p-value floor surfaces at the
planning stage.

Re-analysis by regression. The same experiment can be analysed by regressing
each half's change, its post-period mean less its pre-period mean, on a
treatment indicator, with or without a fixed effect for each group. With one
row per half both regressions return the unweighted mean of the contrasts
:math:`d_k`, PANGEO's estimate at equal weights, and the level at which their
standard errors are clustered decides whether they agree with the numbers
above. de Chaisemartin and Ramirez-Cuellar (2024) study these two regressions
in an experiment where a fair coin treats one of the two units of each pair;
here the pair is a group and the unit is one of its halves. Their Lemma 1
(p. 199) holds when every unit has the same number of rows (their Assumption
2: one row per half here, or the same number of market or market-period rows
in every half), and gives two identities:

- the variance estimator clustered at the group, times :math:`P/(P-1)`, is
  ``se_pair`` squared at equal weights (their Online Appendix, equation
  (A4), p. 3). Averaged over the coins it equals the variance of the estimate
  plus :math:`\sum_p(\tau_p-\bar\tau)^2/\big(P(P-1)\big)`, with
  :math:`\tau_p` group :math:`p`'s effect and :math:`\bar\tau` their mean:
  the variance itself when every group has the same effect, and more than it
  otherwise;
- with group fixed effects, the estimator clustered at the half is half of
  the one clustered at the group, so its t-statistic is :math:`\sqrt2` times
  as large. With the same effect in every group, a test at a nominal 5% then
  rejects a true hypothesis 16.5% of the time as the number of groups grows
  (p. 200; their Online Appendix, Theorem B.1, point 2, p. 7). In their
  simulations on the data of an 81-pair experiment the rate was 17.1 to
  18.4% at 81, 40, 30 and 20 pairs, against 5.0 to 5.7% for the
  group-clustered tests (Table 1, panel A, p. 207).

A regression of a PANGEO experiment on treatment and group fixed effects is
therefore clustered at the group, never at the half or, where each half is
one market, at the market. The authors find the group-clustered estimator
biased downward with fewer than 20 pairs and point to randomization tests
there (pp. 206--207): PANGEO warns below 20 effective pairs, and the test
it reports is a randomization test.

Inverting the same test gives an interval,
``ci_lower_inverted`` and ``ci_upper_inverted``: the effects :math:`\theta` for
which the test of "every pair's effect is :math:`\theta`" is not rejected. The
test shifts each contrast to :math:`d_k-\theta` and compares
:math:`|\sum_k w_k (d_k-\theta)|` with its sign-flipped values. Writing
:math:`A_s=\sum_k w_k s_k d_k` and :math:`B_s=\sum_k w_k s_k`, a sign pattern
:math:`s` counts toward the p-value when

.. math::

   (B_s^2-1)\,\theta^2 - 2\,(A_s B_s-\widehat\tau)\,\theta + A_s^2-\widehat\tau^2 \;\ge\; 0,

a quadratic inequality in :math:`\theta`. Since :math:`|B_s|\le 1`, each
pattern counts on an interval between the two roots, and every such interval
holds the estimate :math:`\widehat\tau`, where the left side equals
:math:`(A_s-\widehat\tau B_s)^2\ge 0`. The accepted set is therefore one
interval, and its ends are order statistics of the roots, found exactly without
a grid. When the effect is the same in
every pair, the interval covers it at its nominal level for any weights and
any number of pairs, because each shifted contrast is then symmetric about
zero. On simulated designs with 10 to 40 pairs and weights from equal to very
unequal, it covered 0.947 to 0.952 at a nominal 0.95 with a constant effect,
while the matched-pair :math:`t` interval fell to 0.853 when the weights were
unequal (``benchmarks/studies/supergeo/inference_signflip.py``;
PANGEO_ROADMAP.md, phase 5f).

When effects differ across pairs the interval is read as one for their
weighted average :math:`\theta=\sum_k w_k\tau_k`, and there it can
under-cover. Write :math:`h_k` for pair :math:`k`'s imbalance, the difference
its two halves would show with no treatment, so that :math:`d_k=\tau_k\pm h_k`.
Two conditions together produce the failure: one or two pairs carry most of
the estimate's variance, because their weight times imbalance
:math:`w_k|h_k|` dwarfs the rest, and such a pair's own effect differs from
:math:`\theta` by a fraction of its imbalance, about a quarter to once its
size. Averaged over the coins the flipped statistics spread wider than the
estimate, but on the coin outcomes where they spread narrower the test rejects
:math:`\theta`. The usual way to meet both conditions is effects that grow
with market size when the weights and imbalances grow with it too. With 8 to
12 pairs, weights equal to the treated half's size, sizes lognormal with
log-scale spread 1 and the same percentage lift in every market, coverage of
the weighted average had median 0.875 to 0.922 and fell to 0.5 on some
designs; with a constant effect it was exact in every cell
(``benchmarks/studies/supergeo/inference_signflip_small.py``, with the root
cause in ``rca_signflip_small.py``). Studentizing the statistic does not
change this, since its standard error shrinks on the same coin outcomes. When
the lift is the same percentage in every market, the lift interval below is
exact; when the lift itself grows with size, it fails in the same way. A count
of dominant pairs computed from the observed contrasts does not flag the
problem, because one draw of the coins does not reveal which pairs carry the
variance. The interval contains zero exactly when the permutation p-value
exceeds :math:`\alpha`, and with five pairs or fewer at 5% it is the whole
line, the interval form of the p-value floor above.

Return on ad spend. With ``spend_col`` naming each market's spend per period,
PANGEO also reports the incremental return on ad spend at each level,
``results.effects.ratio`` (``ratio_summary()`` for the table). Pair :math:`k`'s
spend contrast :math:`d^{S}_k` is built the way its outcome contrast
:math:`d_k` is, and the ratio is
:math:`\widehat\theta=\sum_k w_k d_k \big/ \sum_k w_k d^{S}_k`. Under the
hypothesis that every pair's incremental outcome is :math:`\theta` times its
incremental spend, the adjusted contrasts :math:`d_k-\theta d^{S}_k` carry no
effect, so the sign-flip test on them is exact, and the confidence set is the
ratios it does not reject, found from the roots of one quadratic inequality per
sign pattern. Every pattern counts at :math:`\widehat\theta`, so the estimate is
always inside. The set reaches infinity when more than :math:`\alpha` of the
sign patterns move spend at least as much as the observed assignment: a test
whose spend contrast is weak against its own flips cannot bound the ratio, and
``bounded`` says so. A pattern that moves spend more than the observed
assignment counts on two rays, so the set can also have a hole
(``is_interval``). The p-value at a ratio of zero is the test of no effect on
the outcome. None of the inference sources covers ratios
(PANGEO_ROADMAP.md, phase 5f, item 5); the test needs only fair coins and
weights fixed before them.

Trimmed Match. With ``trimmed_match=True`` beside ``spend_col``, each level also
gets the Trimmed Match estimate of Chen and Au (2022),
``results.effects.trimmed`` (``trimmed_summary()`` for the table). Pair
:math:`k` enters with the response contrast :math:`Y_k=w_k d_k` and the spend
contrast :math:`X_k=w_k d^{S}_k`, and for a candidate return :math:`\theta` its
residual is :math:`Y_k-\theta X_k`. A pair's coin flips both of its contrasts
and leaves its weight alone, so at the true return the residuals are symmetric
about zero (the paper's Proposition 2). Trimmed Match drops the :math:`m` pairs
with the largest residuals and the :math:`m` with the smallest, and takes the
:math:`\theta` at which the mean of the rest is zero; when several do, it takes
the one whose residuals are closest to symmetric. With :math:`m=0` the estimate
is the ratio above, so one pair whose response jumped for reasons of its own
moves the ratio and is trimmed here. The interval holds every :math:`\theta`
at which the studentized trimmed mean stays below a Student :math:`t` threshold,
at level :math:`1-` ``power_alpha``. The trim rate :math:`m/K` is chosen per
level as the one whose 50% interval is narrowest, up to ``max_trim_rate``
(default 0.25), or fixed by ``trim_rate``; ``trim_rule="reference"`` applies the
rules of google/trimmed_match instead (a normal threshold, its standard error,
its choice of rate and its 0.30 cap). Each fit lists the pairs it trimmed, as
positions in the level's pair order (for the program, every arm's pairs in arm
order), every rate it considered with that rate's estimate and interval, and a
Wilcoxon signed-rank p-value for the symmetry of the residuals (the paper's
section 8). When the return differs across pairs, trimming changes the
quantity estimated toward the return of the pairs kept, so ``trimmed_per_side``
is reported with the estimate (PANGEO_ROADMAP.md, phase 6).

Lift. Every fit with post-period data also reports the lift at each level,
``results.effects.lift`` (``lift_summary()`` gives it in percent): how far the
treated markets' outcome rose above what it would have been without treatment,
as a share of the latter. Pair :math:`k`'s treated half has the counterfactual
:math:`c_k=\bar y^{C}_{k,\mathrm{post}}+\bar y^{T}_{k,\mathrm{pre}}-\bar y^{C}_{k,\mathrm{pre}}`,
its own pre-period level moved by the control half's change. This is the
difference-in-differences prediction behind :math:`d_k`, so
:math:`d_k=\bar y^{T}_{k,\mathrm{post}}-c_k`, and the lift is
:math:`\widehat\lambda=\sum_k w_k d_k \big/ \sum_k w_k c_k`; 0.05 is a lift
of 5%. If treatment multiplies the treated half's post-period outcome by
:math:`1+\lambda`, then :math:`d_k-\lambda c_k=(1+\lambda)\,d^{0}_k`, where
:math:`d^{0}_k` is the contrast the pair would have shown untreated, which the
coin negates. The lift therefore takes every step of the return on spend with
:math:`c_k` in the place of :math:`d^{S}_k`: the confidence set is the lifts
the sign-flip test does not reject, the test is exact under fair coins, and
the p-value at zero is the test of no effect. With
``trimmed_match=True`` Trimmed Match also fits the lift at every level, each
pair entering as :math:`(w_k d_k,\, w_k c_k)` (``results.effects.trimmed_lift``,
``trimmed_lift_summary()``); the lift needs no spend, so without ``spend_col``
it is the only Trimmed Match fit. The lift is ``nan`` when
:math:`\sum_k w_k c_k` is zero, and reads as a percent only against a positive
counterfactual. It differs from the ATT's ``att_pct``, the augmented
difference-in-differences effect as a percent of the size of that model's counterfactual,
which a model fitted on the pre-period predicts. No source read gives the lift's test; the argument is the one above
(PANGEO_ROADMAP.md, phase 6b).

Regions. A design given ``strata`` keeps every pair inside one stratum, and the
coins are independent across pairs, so each stratum's pairs are an experiment
of their own. With ``spend_col``, ``results.effects.strata`` reports the ratio
on each stratum's pairs and each stratum's share of the program's weighted
incremental spend,
:math:`s_r=\sum_{k\in r} w_k d^{S}_k \big/ \sum_k w_k d^{S}_k`; the shares add
the strata's ratios up to the program's ratio exactly. With
``trimmed_match=True`` it also reports Trimmed Match on each stratum's pairs and
the national return :math:`\widehat\theta=\sum_r s_r\widehat\theta_r`, each
stratum's trimmed estimate weighted by the spend the stratum received. Its
interval combines the strata's own. Stratum :math:`r`'s interval, half its width
over its threshold, gives a standard error :math:`\widehat{\mathrm{se}}_r`; the
national standard error is
:math:`\sqrt{\sum_r v_r}` with :math:`v_r=s_r^2\widehat{\mathrm{se}}_r^2`; and
the threshold is Student :math:`t` with the Welch-Satterthwaite degrees of
freedom :math:`(\sum_r v_r)^2 \big/ \sum_r v_r^2/\nu_r`, where
:math:`\nu_r=K_r-2m_r-1` for a stratum of :math:`K_r` pairs trimmed by
:math:`m_r` at each end. This interval is mlsynth's construction. None of the
twelve papers read for it gives an interval for a spend-weighted sum of trimmed
estimates across strata (PANGEO_ROADMAP.md, phase 6b, lists them), and its
pieces stand on different footing. The variance adds over strata because the
strata's coins are independent, and it holds the shares :math:`s_r` fixed, so
the interval is conditional on the spend the design delivered. That is this
estimator's choice: Chen and Au's spend difference,
:math:`X_i=(S_{i1}-S_{i2})A_i`, moves with the coin :math:`A_i` (Table 1,
p. 6), and the simulation below defines its truth given the spend. Wang and
Hansen (arXiv 2406.10473v4, section 4.2, eq. (12)) aggregate a stratified ratio
estimator's variance the same way, as the strata's variances with squared
weights, and show the sum conservative as the number of strata grows (Theorem
2), or with a fixed number of growing strata (section 4.4). Reading
:math:`\widehat{\mathrm{se}}_r` off the inverted interval has no source. It
follows the finding of Wang and Hansen (section 4.3) that a Wald interval with
its variance taken at the estimate under-covers when clusters are few, where
inverting a test with the variance taken under the null does better; Chen and
Au's interval is such an inversion. The degrees of freedom are the
Welch-Satterthwaite approximation for a weighted sum of independent variance
estimates, given above by their formula; its original papers were not read, and
are not cited. In simulation (three regions, nominal 90%) this interval
covered the national return at about the rate the regions' own intervals
covered theirs: 0.93 to 0.96 with 6 pairs a region and 0.87 to 0.90 with 12,
where the regions' intervals, with the trim rate chosen from the data, covered
0.86 to 0.90. With the trim rate fixed at 0.25 the regions covered 0.90 to 0.92
and the national interval 0.93 to 0.98. A bootstrap of pairs within regions
also covered, but one outlying pair made it about four times as wide (2.6
against 0.6), since a resampled outlier is drawn more often than the trim
removes it. A stratum's
interval that reaches infinity leaves the national one the whole line. Each
stratum also gets a Wilcoxon signed-rank p-value for the symmetry of its
residuals at the pooled (program) Trimmed Match estimate, small where the
stratum's return differs from the pooled one. A stratum Trimmed Match refuses
(fewer than two pairs, no change in spend) is named in a
``PangeoStrataWarning`` and in ``unfit``, and the national return is then not
reported. ``summary()`` gives a row per stratum (PANGEO_ROADMAP.md, phase 6b).

Lift by region. A design given ``strata`` reports the lift on each stratum's
pairs as well, with or without spend, in ``results.effects.strata_lift``. The
strata are weighted by their share of the counterfactual response,
:math:`s_r=\sum_{k\in r} w_k c_k \big/ \sum_k w_k c_k`, which adds the
strata's lifts up to the program's exactly. With ``trimmed_match=True`` each
stratum also gets Trimmed Match on its lift, the signed-rank test of its
residuals at the pooled lift, and the national lift
:math:`\sum_r s_r\widehat\lambda_r` with the interval built as for the
national return, conditional on the strata's counterfactual responses.
``summary()`` gives every lift in percent.

The estimate beside the largest drift seen
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A reader who doubts parallel trends will ask how badly they would have to fail
for the result to go away. The held-out weeks give a scale for the answer. Take
every run of held-out weeks as long as the experiment. Nothing was treated in any
of them, so whatever gap opened between the treated and the control markets over
such a run is drift. Write :math:`E_s=\sum_p w_p e_{p,s}` for the
difference-in-differences contrast on the run starting at period :math:`s`, with
:math:`e_{p,s}` as in the time-based test above and the weights :math:`w_p`
summing to one. ``results.effects.sensitivity`` compares the estimate with the
largest of them:

.. code-block:: python

   s = results.effects.sensitivity["program"]   # or an arm's label
   print(s.largest_gap)         # max over the runs of |E_s|, on the outcome's scale
   print(s.times_largest_gap)   # the estimate over it
   print(s.bounds())            # the effect if drift was at most the largest seen
   print(s.bounds(2))           # ... or at most twice it
   print(results.effects.sensitivity_summary())

An estimate of 4 beside a largest gap of 1.6 is 2.5 times it. No effect is then
inside ``bounds(m)`` only if :math:`m` is at least 2.5: the markets would have had
to drift apart during the experiment by two and a half times as much as they ever
did over the held-out weeks.

The idea is Rambachan and Roth's (2023, section 2.4.1, p. 2563). They let the
violation of parallel trends after the treatment be at most a multiple of the
largest one before it, and advise reporting the multiple at which the conclusion
changes (section 6.1.3, p. 2583). Their multiple is on the change from one period
to the next and this one is on the average gap over a run as long as the
experiment, so the two are not on one scale.

This is a description and not a test. The largest of a few runs is partly luck,
and an estimate can exceed it with no effect at all. How often, over tests in which
nothing was treated (``benchmarks/studies/supergeo/sensitivity.py``; 52 weeks, an
8-week test, 12 pairs of halves of up to two markets, 1,000 deals of the coins on
each panel):

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - ``times_largest_gap`` with no effect
     - above 1
     - above 2
     - above 3
     - 95th percentile
   * - Simulated sales, 40 panels
     - 27%
     - 10%
     - 5%
     - 3.1
   * - ... with four times the noise, 40 panels
     - 27%
     - 8%
     - 3%
     - 2.6
   * - Walmart stores, 10 panels
     - 25%
     - 8%
     - 3%
     - 2.7

An effect as large as the reported minimum detectable effect gave a median of 3.3,
2.3 and 2.3 on the three rows, and one twice as large 6.6, 4.6 and 4.7.

Reading it:

- Take the decision on the sign-flip test. Its level comes from the coins, and it
  holds however far the markets drift. The multiple answers the other question,
  how large the drift would have to be.
- A multiple near 1 or 2 is what luck gives. One of 5 or more says that nothing
  like the estimate happened over the held-out weeks.
- The scale is only as wide as the history behind it. A shock of a kind the
  held-out weeks did not contain is outside it, whatever the multiple.
- The runs overlap; ``independent_windows`` counts those that do not. With one or
  two the largest gap is a rough number. It is ``nan`` when the experiment is
  longer than the held-out window.
- The runs are those of ``results.held_out_designs``, whose groups were made
  without the held-out weeks, under that design's own coins.

Covariates the treatment cannot move
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A test that runs through a heat wave reads the heat as part of the effect
whenever the treated and control halves had different weather.
``adjust_covariates`` names time-varying columns the treatment cannot move
(realized temperature, rainfall, a local holiday) and takes their effect off
the outcome before any effect is estimated. It needs ``post_col``. The design
does not read these columns: the supergeos are built on the outcome as given.
The baseline covariates of *Balancing baseline covariates* above are a
different input, one value per market, read by the design.

Write :math:`\mathbf{x}_{it}\in\mathbb{R}^{q}` for market :math:`i`'s
covariates in period :math:`t`. The slopes come from a regression on the
pre-period rows of the design's markets, with market and period effects,

.. math::
   :label: covslopes

   y_{it} = \alpha_i + \phi_t + \mathbf{x}_{it}^{\top}\boldsymbol{\beta}
            + \varepsilon_{it},
   \qquad t = 1,\dots,T_0,

fitted by :func:`mlsynth.utils.covariate_adjustment.twfe_covariate_beta`, the
first step of the two-step adjustment of Kranz (2022) that SDID's
``covariates`` option uses. No post-period row enters the fit, so
:math:`\widehat{\boldsymbol{\beta}}` depends neither on the effect nor on
which half of a pair was treated. A covariate with no slope of its own (constant
within every market, the same in every market each period, or a combination of
the others) raises ``MlsynthEstimationError`` naming it.

Let :math:`\bar{\mathbf{x}}_t` be the unweighted mean of the covariates over
the design's markets in period :math:`t`, and :math:`\mathbf{m}_i` market
:math:`i`'s pre-period mean of :math:`\mathbf{x}_{it}-\bar{\mathbf{x}}_t`. The
adjusted outcome is

.. math::
   :label: covadjusted

   \tilde y_{it} = y_{it}
     - \big[(\mathbf{x}_{it}-\bar{\mathbf{x}}_t) - \mathbf{m}_i\big]^{\top}
       \widehat{\boldsymbol{\beta}} .

What is taken off is the part of the covariates' effect that differs between
markets within a period, measured from each market's own pre-period level.
The bracket averages to zero over a market's pre-period, so each market keeps
its pre-period mean, and to zero over the markets of each period, so the
unweighted all-market path is unchanged. Every
number in ``results.effects`` is then computed on :math:`\tilde y`: the
augmented DiD, the randomization and time-based tests, lift, the response
ratio, Trimmed Match and the per-stratum outputs. Spend is not adjusted.

The part every market shares, :math:`\bar{\mathbf{x}}_t^{\top}\boldsymbol{\beta}`,
stays in both aggregates of :eq:`adid`. With ``adjust_mean_regressor=True``
(the default) the all-market means join that regression,

.. math::
   :label: adidcov

   \tilde y^{T}_t = \delta_1 + \delta_2\,\tilde y^{C}_t + \gamma\,t
       + \bar{\mathbf{x}}_t^{\top}\boldsymbol{\theta} + e_t,
   \qquad t = 1,\dots,T_0,

so one control coefficient :math:`\delta_2` is not asked to scale the common
factor and the shared weather by the same number. Li & Van den Bulte (2022,
Web Appendix C.6, eq. C.14) put the treated unit's own covariates in the
augmented DiD regression; here the difference between the halves'
covariates is already off the outcome by :eq:`covadjusted`, and the regressor
is the mean over every market, which the coins do not change. With the
regressor on and none dropped, :eq:`adidcov` gives the same estimate, test and interval as the
same regression run on the whole two-step outcome
:math:`y_{it}-\mathbf{x}_{it}^{\top}\widehat{\boldsymbol{\beta}}`, because the
two outcomes' aggregates differ by a constant and a multiple of
:math:`\bar{\mathbf{x}}_t^{\top}\widehat{\boldsymbol{\beta}}`, both in the
regressors' span. With it off they differ: the whole subtraction removes the
shared weather from both aggregates, and :eq:`covadjusted` leaves it for
:math:`\delta_2` to match.

Each regressor costs one pre-period degree of freedom. A mean that the
constant, the regressors before it and, with ``att_trend``, the trend reproduce
over the pre-period (a covariate supplied as its distance from the all-market mean; a mean that is
a straight line beside ``att_trend``) is left out and named in
``dropped_regressors``, and the fit raises ``MlsynthEstimationError`` when the
pre-period has fewer periods than the regression has coefficients. The outputs
that difference the halves of each pair (the randomization test, lift, the
response ratio, Trimmed Match, the time-based test) have no regressors: they
are the same with the switch on or off, and equal the same outputs computed on
:math:`y_{it}-\mathbf{x}_{it}^{\top}\widehat{\boldsymbol{\beta}}`.

The tests keep their size. :math:`\widehat{\boldsymbol{\beta}}`,
:math:`\bar{\mathbf{x}}_t` and :math:`\mathbf{m}_i` are functions of the
pre-period outcomes and of covariates the treatment does not move, so under
the hypothesis of no effect :math:`\tilde y` is the same whichever half of
each pair the coin treats, and the sign-flip tests of *Inference* apply to it
as they do to :math:`y` (Ritzwoller, Romano and Shaikh, Theorem 2.1). This
fails for a covariate the treatment moves (price, store traffic, searches for
the brand): adjusting for it removes the part of the effect that runs through
it, and the estimate is biased toward zero by that part.

The covariates are numeric columns. A response that is not a straight line in
the raw reading is supplied as the feature that makes it one, cooling degree
days above a base temperature for instance, built as a column before the fit.

.. code-block:: python

   res = PANGEO({
       "df": df, "outcome": "sales", "unitid": "market", "time": "week",
       "post_col": "post", "adjust_covariates": ["cdd", "rain"],
   }).fit()

   adj = res.effects.covariate_adjustment
   adj.beta                 # slope per covariate, in outcome units per unit of it
   adj.mean_regressors      # all-market means that joined the regression
   adj.dropped_regressors   # means the other regressors already reproduce
   adj.post_outside_range   # share of post market-periods outside the pre range
   adj.mean_adjustment      # per level: unadjusted contrast minus adjusted

``post_outside_range`` is, per covariate, the share of post-period
market-periods whose value lies outside the covariate's pre-period range,
where the slope is an extrapolation. ``mean_adjustment`` is, for the program
and for each arm, the weighted within-pair difference in differences on
:math:`y` minus the same on :math:`\tilde y`: what the adjustment took off the
estimate, in outcome units.

Why this estimator suits the supergeo gap
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Li & Van den Bulte's regularity conditions (Assumptions C2--C3) explicitly
admit trend and unit-root (integrated) common factors :math:`\boldsymbol{\lambda}_t`
--- the regimes under which naive i.i.d. standard errors collapse. The
mechanism is the augmentation: regressing the treated aggregate on a
*scaled* control is a cointegrating regression, and a single
:math:`\delta_2` cancels a shared integrated factor in :eq:`gapdecomp`. A
drift of one supergeo's own is not shared, and only ``att_trend`` takes out its
straight-line part. The validity condition
reduces to a single requirement --- that the regression residual
:math:`e_t` be (weakly dependent) stationary. The design's parallelism is retained throughout; it minimises
the residual variance, which by :eq:`adidvar` directly tightens the standard
error --- and, because the power analysis reads the *same* held-out residual,
the planning MDE as well.

Plain DiD as an option. Setting ``att_augment=False`` recovers Li & Van den
Bulte's ordinary difference-in-differences ---
:math:`y^{T}_t - y^{C}_t = \delta_1 + e_t`, with the control coefficient fixed
at one --- and the power analysis
follows suit, so the two stages stay coherent. A head-to-head Monte-Carlo
comparison (R\ :sup:`2` design + plain DiD versus augmented DiD with a time
trend, the defaults at the time)
found augmented DiD both more precise (lower realised MDE) and
better-covering across the stationary, trend-plus-seasonal and
integrated-factor regimes, because plain DiD has no mechanism to absorb a
control-scale mismatch and leaves that structure in its residual.
The augmented estimator is therefore the default; plain DiD remains available
for settings where its textbook simplicity is preferred.

The result object
^^^^^^^^^^^^^^^^^

``fit()`` returns a :class:`~mlsynth.config_models.DesignResult` --- the
experimental-design half of mlsynth's two-family result contract --- because
PANGEO chooses an assignment *before* any intervention. The chosen treated
markets are on ``results.selected_units``, the full map on
``results.assignment`` and the design as a table on ``results.design_table``; the supergeo pairs, achieved parallelism, power/MDE and
solver diagnostics are on ``results.arm_designs``, ``results.power`` and
``results.metadata``. A design with ``strata`` reports each stratum's solve on
``results.stratum_reports`` and each pair's stratum on the pair. When the panel carries a ``post_col``, the design
*resolves* to an effect report: ``results.report`` is a standard
:class:`~mlsynth.config_models.EffectResult` exposing the program ATT through
the same flat surface as any estimation-stage method
(``.att``, ``.counterfactual``, ``.gap``, ``.att_ci``), while the richer
per-pair, per-arm and design-based numbers remain on ``results.effects``.
With ``adjust_covariates``, ``results.effects.covariate_adjustment`` carries
the slopes and what the adjustment did (*Covariates the treatment cannot
move* above).
With ``adjacency``, ``results.border_share`` carries each arm's border share
(*Border share* above). With ``spend_col``, ``results.spend_balance`` carries
how the treated halves' spend varies with the coins (*Spend balance* above).

The series behind the plot
^^^^^^^^^^^^^^^^^^^^^^^^^^

``results.series`` holds the series a design is read on
(:class:`~mlsynth.utils.pangeo_helpers.structures.PangeoSeries`), at two
levels: the program, which pools every arm's pairs, and each arm. A level
(:class:`~mlsynth.utils.pangeo_helpers.structures.LevelSeries`) has three
series, one value a period. ``treated`` averages the pairs' treated halves and
``control`` their control halves, each pair counted by its share
``pair_weights``: the pair's total ``weight_col`` value over both halves, or
its number of markets without ``weight_col``. ``counterfactual`` is the
augmented-DiD prediction of ``treated`` from ``control``, fitted on the
pre-period under ``att_augment`` and ``att_trend``. ``gap`` is ``treated`` less
``counterfactual``.

A design-only fit has the series over the :math:`T_0` pre-period weeks. There
the counterfactual is an in-sample fit and the gap is its residual: how far
the arm's halves were from parallel before the experiment. A fit with a
``post_col`` has them over the pre-period and then the post-period, where the
gap is the per-period effect, and they are the series ``results.effects`` is
computed on (of the adjusted outcome under ``adjust_covariates``). A fit with
post rows that reads the same design through ``launched_design`` returns, over
the pre-period, the numbers the design-only fit returned.
``results.series.n_pre`` is the number of pre-period weeks and
``results.series.time_labels`` labels every period.

.. code-block:: python

   series = res.series
   arm = series.arms["A"]
   arm.treated            # the treated aggregate, one value a period
   arm.counterfactual     # its augmented-DiD prediction
   arm.control            # the control aggregate
   arm.pair_weights       # each pair's share, in the order of res.arm_designs["A"].pairs
   series.program.gap     # treated less counterfactual, every arm pooled

   table = series.to_frame()
   # one row a level and period, with the columns
   # level, time, period, post, treated, control, counterfactual, gap

:func:`~mlsynth.utils.pangeo_helpers.plotter.plot_pangeo` draws each arm's
``treated`` and ``counterfactual`` and returns its figure; ``show=False``
returns it without opening a window.

Validity envelope (smoke tests)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Monte-Carlo study over the bundled simulator, run with ``att_trend=True`` and
``refit_design=False``, shows that the validity of the prediction-variance
interval hinges on residual stationarity, not on the interval recipe. The
simulator can
place the unobserved factor on an i.i.d., AR(1) or random-walk process
(``factor``) and toggle the seasonal amplitude (``season_amp``) and per-geo
trend (``trend_sd``):

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Gap structure
     - Program coverage (nominal 0.95)
     - Type-I (nominal 0.05)
   * - stationary i.i.d. factor (paper DGP)
     - 0.93
     - 0.07
   * - + linear trend + seasonality
     - 0.87
     - 0.13
   * - + integrated factor (random walk)
     - 0.60
     - 0.40

The point estimate is unbiased in every regime. On a stationary gap ---
matching Li & Van den Bulte's factor-model design --- the prediction-
variance interval is at its nominal rate; the augmentation and trend
regressor recover most of the coverage lost to a deterministic trend and
seasonality; and the adversarial random-walk-plus-seasonality gap, where two
integrated factors and amplitude-heterogeneous seasonality exceed what a
single :math:`\delta_2` can cointegrate, marks the honest assumption
boundary. The interval PANGEO reports (``AttEstimate.ci_lower``,
``ci_upper``) comes from the coins and has its size in every row: the sign-flip
test rejected 4.5% to 5.8% of the time in the five rows of the study in *The
optional time trend*. In practice the fitted :math:`\widehat\delta_2` (reported as
``AttEstimate.scale``) and the residual diagnose whether the assumption
holds; if a single scale cannot flatten the gap, add covariate or seasonal
regressors before trusting the interval.

Because the power analysis now uses the evaluation model's held-out
residual, the planning MDE is calibrated to the realised standard error:
on the stationary gap the projected MDE is within roughly 11% of the realised
value (ratio :math:`\approx 1.11` with 14 markets per arm, 9 program pairs,
both sides at the same multiplier), and on integrated gaps it is
conservative (over-states the MDE), the safe direction. These experiments
live in ``mlsynth/tests/test_pangeo.py`` (``TestADIDInference``).

.. code-block:: python

   df = make_seasonal_sales_panel(units_per_arm=6, arms=("A", "B", "C"),
                                  T=104, seed=0, n_post=8)
   res = PANGEO({
       "df": df, "outcome": "sales", "arm": "arm",
       "unitid": "unit", "time": "time", "post_col": "post_col",
       "max_supergeo_size": 3,
       "att_augment": True, "att_trend": False,  # Augmented DiD (defaults)
   }).fit()

   print(res.effects.summary())           # program + per-arm ATT, SE, CI, p
   pe = res.effects.program
   print(f"program ATT = {pe.att_pct:.1f}% "
         f"[{pe.ci_lower_pct:.1f}, {pe.ci_upper_pct:.1f}], "
         f"p={pe.p_value:.3f}, scale delta_2={pe.scale:.2f}")

Verification
------------

Six benchmark cases pin PANGEO. ``pangeo_supergeo_mc``
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_supergeo_mc.py>`__)
reproduces the trajectory-matching simulation below. ``pangeo_trimmed_match_pairs``
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_trimmed_match_pairs.py>`__)
cross-validates the pairs design under ``objective="supergeo_total"`` against
google/trimmed_match's own pairing, run live in its own environment on the
package's example data: the same 87 pairs. See
:doc:`replications/pangeo_trimmed_match`. ``pangeo_trimmed_match_estimator``
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_trimmed_match_estimator.py>`__)
cross-validates the Trimmed Match analysis under ``trim_rule="reference"``
against google/trimmed_match's estimator on ten cases from its README, its
post-analysis example data and its simulation script: the same trim rate and
trimmed pairs on every case, estimates and intervals to 4e-11 relative. See
:doc:`replications/pangeo_trimmed_match_estimator`. ``pangeo_power``
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_power.py>`__)
checks the minimum detectable return on spend on the package's design data:
the closed form's algebra through the library to 9e-15, and the predicted
spread against the exact spread over the coins on fifteen windows, within a
factor of 1.23 pooled. google/trimmed_match's own power analysis is recorded
beside it. See :doc:`replications/pangeo_power`. ``pangeo_certificate``
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_certificate.py>`__)
checks the exact search's proofs and certified gaps on GeoLift's pre-test
panel against two solvers that share no code with it, enumeration by dynamic
programming and the exact-cover program solved by HiGHS: the same optima to
4.4e-16 relative and the same designs, and on two searches stopped early,
bounds at or below the optimum and gaps that hold. See
:doc:`replications/pangeo_certificate`. ``pangeo_vs_tmd``
(`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_vs_tmd.py>`__)
scores PANGEO's pairs and its certified supergeo designs against
google/trimmed_match's cross-validated pairs on six windows held out from both,
by the reference's own simulated RMSE at the same budget: the reference's choice
has the least RMSE, PANGEO's pairs the least cost-adjusted RMSE, and the
supergeos lose to PANGEO's pairs. See :doc:`replications/pangeo_vs_tmd`.

Core API
--------

.. automodule:: mlsynth.estimators.pangeo
   :members:
   :undoc-members:
   :show-inheritance:

Configuration
-------------

.. autoclass:: mlsynth.config_models.PANGEOConfig
   :members:
   :undoc-members:

Helper Modules
--------------

.. automodule:: mlsynth.utils.pangeo_helpers.parallelism
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.mip
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.setup
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.pipeline
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.launched
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.launched_design
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.power
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.held_out_parallelism
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.sensitivity
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.time_based
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.series
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.effects
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.triplets
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.one_of_three
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.triplet_design
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.simulation
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.structures
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.border
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.spend
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.pangeo_helpers.noise
   :members:
   :undoc-members:

Example
-------

A seasonal, multi-arm sales panel (the bundled simulator), designed into
parallel supergeo pairs. With ``display_graphs=True`` PANGEO plots, per arm,
the observed treated supergeo aggregate against the augmented-DiD
counterfactual prediction (:func:`mlsynth.utils.pangeo_helpers.effects.adid_counterfactual`):
the in-sample pre-period fit when designing, and -- once ``post_col`` data
are supplied -- the counterfactual extended past the treatment date, so the
post-window gap is the estimated effect. The plotted arrays are on
``res.series`` in both cases (*The series behind the plot* above).

.. code-block:: python

   from mlsynth import PANGEO
   from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel

   # 3 arms (non-overlapping geos), 6 geos each, 156 weeks of history.
   df = make_seasonal_sales_panel(units_per_arm=6, arms=("A", "B", "C"),
                                  T=156, seed=0)

   res = PANGEO({
       "df": df,
       "outcome": "sales",
       "arm": "arm",                # single categorical arm column
       "unitid": "unit",
       "time": "time",
       "max_supergeo_size": 3,      # Q
   }).fit()

   for arm, design in res.arm_designs.items():
       print(f"Arm {arm}: {len(design.pairs)} pair(s), "
             f"parallel-trends R^2 = {design.mean_parallelism_r2:.3f}")
       for p in design.pairs:
           print(f"   T={p.treatment}  C={p.control}  R^2={p.parallelism_r2:.3f}")

   # res.assignment maps every geo -> 'treatment' / 'control'.

   # The plotted lines, as arrays: each arm's treated aggregate and its
   # counterfactual over the pre-period, and the same in one table.
   treated = res.series.arms["A"].treated
   counterfactual = res.series.arms["A"].counterfactual
   table = res.series.to_frame()

On the simulated data this returns designs with parallel-trends :math:`R^2`
around 0.90--0.98 --- roughly 10--35x more parallel than a random
treatment/control split of the same geos.

Simulation: Trajectory Matching vs. a Scalar Supergeo
-----------------------------------------------------

The supergeo design of Chen et al. (2023) matches (super)geos on a
scalar summary of baseline response (its variance term is
:math:`\sum_k (Z_{G_{k,+}} - Z_{G_{k,-}})^2`, a sum over scalar baseline
differences). PANGEO carries this into the panel setting: it matches
on the full pre-treatment *trajectory* (level-removed parallelism), so it
can separate geos that look identical on a scalar yet move differently
over time. The self-contained Monte Carlo below makes the gap concrete —
adapting the paper's RMSE comparison (supergeo vs. matched pairs) to a
panel where every geo has the same pre-period mean but a distinct
trajectory shape, a setting in which scalar matching is by construction
blind. Six geos keep the MIP instantaneous.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from mlsynth import PANGEO

   def make_panel(rng, T_pre=20, S=6, level=100.0, noise=0.6):
       """Six geos = three parallel pairs (up-trend, down-trend, cycle);
       each shape is demeaned over the pre-period so all pre-means match."""
       T = T_pre + S
       t = np.arange(T)
       up = (t - t.mean()) / t.std()
       cyc = np.sin(2 * np.pi * t / 5.0)
       shapes = [5 * up, 5 * up, -5 * up, -5 * up, 5 * cyc, 5 * cyc]
       cols = []
       for s in shapes:
           s = s - s[:T_pre].mean()              # equal pre-means => scalar-blind
           cols.append(level + s + rng.normal(0, noise, T))
       return np.column_stack(cols), T_pre

   def did(Y, T_pre, treated, control, tau):
       Yo = Y.copy()
       Yo[T_pre:, treated] += tau                # inject the true effect
       t_eff = Yo[T_pre:, treated].mean() - Yo[:T_pre, treated].mean()
       c_eff = Yo[T_pre:, control].mean() - Yo[:T_pre, control].mean()
       return t_eff - c_eff

   def pangeo_design(Y, T_pre):
       df = pd.DataFrame(
           {"geo": f"g{g}", "t": int(t), "y": Y[t, g], "arm": "A"}
           for g in range(6) for t in range(T_pre)
       )
       a = PANGEO({"df": df, "outcome": "y", "unitid": "geo", "time": "t",
                   "arm": "arm", "max_supergeo_size": 1,
                   "compute_power": False, "display_graphs": False}).fit().assignment
       T = [int(g[1:]) for g, v in a.items() if v == "treatment"]
       C = [int(g[1:]) for g, v in a.items() if v == "control"]
       return T, C

   def scalar_match(Y, T_pre, rng):              # Google-style: pair on scalar mean
       order = np.argsort(Y[:T_pre].mean(0))
       T, C = [], []
       for k in range(0, 6, 2):
           a, b = order[k], order[k + 1]
           if rng.random() < 0.5:
               T.append(a); C.append(b)
           else:
               T.append(b); C.append(a)
       return T, C

   tau, R = 4.0, 60
   rng = np.random.default_rng(1)
   errs = {"PANGEO (trajectory)": [], "scalar matched-pairs": []}
   for _ in range(R):
       Y, T_pre = make_panel(rng)
       Tp, Cp = pangeo_design(Y, T_pre)
       errs["PANGEO (trajectory)"].append(did(Y, T_pre, Tp, Cp, tau) - tau)
       Ts, Cs = scalar_match(Y, T_pre, rng)
       errs["scalar matched-pairs"].append(did(Y, T_pre, Ts, Cs, tau) - tau)

   for name, e in errs.items():
       e = np.array(e)
       print(f"{name:22s} RMSE = {np.sqrt((e ** 2).mean()):.2f}")

Because all geos share a pre-period mean, the scalar match pairs them
essentially at random, and the difference-in-differences estimate
inherits the up/down/cycle shape mismatch (RMSE ≈ 6 against a true effect
of 4). PANGEO reads the trajectory shape, recovers the three parallel
pairs, and estimates the effect about 30× more precisely (RMSE ≈ 0.2).
That is the supergeo idea carried into the panel world: match on *how the
series move*, not on a single number.

References
----------

Chen, A., & Au, T. C. (2022). "Robust Causal Inference for Incremental
Return on Ad Spend with Randomized Paired Geo Experiments." *Annals of
Applied Statistics* 16(1):1-20.

Chen, A., Doudchenko, N., Jiang, S., Stein, C., & Ying, B. (2023).
"Supergeo Design: Generalized Matching for Geographic Experiments."
arXiv:2301.12044v1.

Bai, Y. (2022). "Optimality of Matched-Pair Designs in Randomized
Controlled Trials." *American Economic Review* 112(12):3911-3940.

Kaibel, V., & Walter, M. (2017). "A Note on Matchings Constructed during
Edmonds' Weighted Perfect Matching Algorithm." arXiv:1703.09505.

Edmonds, J. (1965). "Paths, Trees, and Flowers." *Canadian Journal of
Mathematics* 17:449-467.

Edmonds, J. (1965). "Maximum Matching and a Polyhedron with 0,1-Vertices."
*Journal of Research of the National Bureau of Standards* 69B:125-130.

Rambachan, A., & Roth, J. (2023). "A More Credible Approach to Parallel
Trends." *The Review of Economic Studies* 90(5):2555-2591.

Wing, C., Freedman, S. M., & Hollingsworth, A. (2024). "Stacked
Difference-in-Differences." NBER Working Paper 32054.

Li, K. T. (2023). "Frontiers: A Simple Forward Difference-in-Differences
Method." *Marketing Science* 43(2):267-279.

Kranz, S. (2022). "Synthetic Difference-in-Differences with Time-Varying
Covariates." Working paper; implemented in the `xsynthdid
<https://github.com/skranz/xsynthdid>`_ R package.

Li, K. T., & Van den Bulte, C. (2022). "Augmented Difference-in-Differences."
*Marketing Science* 42(4):746-767.

Morgan, K. L., & Rubin, D. B. (2012). "Rerandomization to Improve Covariate
Balance in Experiments." *The Annals of Statistics* 40(2):1263-1282. Read as
arXiv:1207.5625v1, whose pages are cited.

Roth, J., Sant'Anna, P. H. C., Bilinski, A., & Poe, J. (2023). "What's Trending
in Difference-in-Differences? A Synthesis of the Recent Econometrics
Literature." *Journal of Econometrics* 235(2):2218-2244. Read as
arXiv:2201.01194v3, whose pages are cited.

Ritzwoller, D. M., Romano, J. P., & Shaikh, A. M. (2025). "Randomization
Inference: Theory and Applications." arXiv:2406.09521v2.

de Chaisemartin, C., & Ramirez-Cuellar, J. (2024). "At What Level Should One
Cluster Standard Errors in Paired and Small-Strata Experiments?" *American
Economic Journal: Applied Economics* 16(1):193-212.

Geoffrion, A. M. (1974). "Lagrangean Relaxation for Integer Programming."
*Mathematical Programming Study* 2:82-114.

Lubbecke, M. E., & Desrosiers, J. (2005). "Selected Topics in Column
Generation." *Operations Research* 53(6):1007-1023.

Nemhauser, G. L., & Wolsey, L. A. (1988). *Integer and Combinatorial
Optimization.* Wiley.

Barahona, F., & Anbil, R. (2000). "The Volume Algorithm: Producing Primal
Solutions with a Subgradient Method." *Mathematical Programming* 87:385-399.

Barahona, F., & Anbil, R. (2002). "On Some Difficult Linear Programs Coming
from Set Partitioning." *Discrete Applied Mathematics* 118:3-11.

Knuth, D. E. (2000). "Dancing Links." In J. Davies, B. Roscoe and J. Woodcock
(eds.), *Millennial Perspectives in Computer Science*, Palgrave, 187-214.

Koberstein, A. (2005). "The Dual Simplex Method, Techniques for a Fast and
Stable Implementation." PhD thesis, Universitat Paderborn.

Marzi, F., Rossi, F., & Smriglio, S. (2019). "Computational Study of
Separation Algorithms for Clique Inequalities." *Soft Computing*
23:3013-3027.

Atamturk, A., Nemhauser, G. L., & Savelsbergh, M. W. P. (2000). "Conflict
Graphs in Solving Integer Programming Problems." *European Journal of
Operational Research* 121:40-55.

Moon, J. W., & Moser, L. (1965). "On Cliques in Graphs." *Israel Journal of
Mathematics* 3:23-28.

Langlois-Remillard, A., Muessig, M. N., Podhaisky, H., Roldan, E., Rote, G.,
Bromme, M., Norden, M., Prietzel, M., Yu, D., & Lyader, M. (2026). "Optimal
Polyomino Fences." arXiv:2611.16883v1 (dynamic programming with unrestricted
order, section 3.3).

Chan, T. F., Golub, G. H., & LeVeque, R. J. (1983). "Algorithms for Computing
the Sample Variance: Analysis and Recommendations." *The American Statistician*
37(3):241-247.

Bjorck, A. (1996). *Numerical Methods for Least Squares Problems.* SIAM.

Bjorck, A. (2015). *Numerical Methods in Matrix Computations.* Springer.

Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations*, 4th ed. Johns
Hopkins University Press.

Rump, S. M. (2010). "Verification Methods: Rigorous Results Using
Floating-Point Arithmetic." *Acta Numerica* 19:287-449.

Jansson, C. (2004). "Rigorous Lower and Upper Bounds in Linear Programming."
*SIAM Journal on Optimization* 14(3):914-935.

Neumaier, A., & Shcherbina, O. (2004). "Safe Bounds in Linear and Mixed-Integer
Linear Programming." *Mathematical Programming* 99:283-296.

Vanderbeck, F. (2000). "On Dantzig-Wolfe Decomposition in Integer Programming
and Ways to Perform Branching in a Branch-and-Price Algorithm." *Operations
Research* 48(1):111-128 (eq. 14, p. 117).

Chvatal, V. (1973). "Edmonds Polytopes and a Hierarchy of Combinatorial
Problems." *Discrete Mathematics* 4(4):305-337.

Lichau, S., Dupas, R., & Francois, J. (2026). "A Branch-Cut-and-Price
Algorithm for the Park-and-Loop Routing Problem." *Annals of Operations
Research* 366:1189-1209 (the iterative cutoff, p. 1196).

Bijiga, L. K., Warwicker, J. A., & Rebennack, S. (2026). "Branch-and-Cut
POPMUSIC for the Electric Vehicle Routing Problem With Time Windows."
*Networks*, doi:10.1002/net.70072 (Algorithm 1, p. 12).

Jepsen, M., Petersen, B., Spoorendonk, S., & Pisinger, D. (2008).
"Subset-Row Inequalities Applied to the Vehicle-Routing Problem with Time
Windows." *Operations Research* 56(2):497-511.

Abadie, A., & Zhao, J. (2026). "Synthetic Controls for Experimental Design."
*Working paper.*

Abadie, A., Diamond, A., & Hainmueller, J. (2010). "Synthetic Control
Methods for Comparative Case Studies." *Journal of the American
Statistical Association* 105(490):493-505.
