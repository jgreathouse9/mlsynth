.. _replication-pangeo-certificate:

PANGEO certificate — the exact design against independent solvers
==================================================================

:Estimator: :doc:`../pangeo` -- :class:`mlsynth.PANGEO`, the exact
   set-partitioning search of "Forming the supergeos" and "The exact
   set-partitioning search"
:Source: Chen, A., Doudchenko, N., Jiang, S., Stein, C. & Ying, B. (2023).
   "Supergeo Design: Generalized Matching for Geographic Experiments."
   arXiv:2301.12044v1, section 2, eq. (3), p. 8: the design objective, a sum
   over the supergeo pairs that partition the markets. The cost of each pair
   is PANGEO's parallelism objective.
:Replication type: cross-validation against two solvers written for this case
   that share no code with PANGEO: enumeration by dynamic programming, and the
   exact-cover program solved by HiGHS.
:Status: verified -- the same optimum to 4.4e-16 relative and the same design
   on every arm a reference solves; every certified bound at or below the
   optimum, and every certified gap holding.
:Benchmark: ``benchmarks/cases/pangeo_certificate.py``
   (`source <https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/pangeo_certificate.py>`__).

Why this case exists
--------------------

PANGEO's design stage solves an optimisation problem. It divides an arm's
markets into supergeo pairs: groups of 2 to :math:`2Q` markets
(:math:`Q` is ``max_supergeo_size``), each split into two halves of at most
:math:`Q` markets, one of which a coin later assigns to treatment. A group
costs

.. math::

   c(G) = \sum_{t \in \mathcal E} \big(g_t - \bar g\big)^2,

with :math:`g_t` the gap between its halves' average outcomes in period
:math:`t` of the estimation window :math:`\mathcal E` and :math:`\bar g` that
gap's mean over the window, at the split of the group that makes it least. A
small cost means the halves moved in parallel before the experiment. The
design is the division of the arm into groups of least total cost
(:doc:`../pangeo`, "The exact set-partitioning search").

The divisions are too many to list: 40 markets split into pairs alone in
:math:`39 \cdot 37 \cdots 3 \cdot 1 \approx 3.2 \times 10^{23}` ways, and larger
groups add more. PANGEO's search does not visit them. It proves that none
costs less than the design it returns, with lower bounds that rule out whole
families of divisions at once. When its node budgets run out before the proof
ends, it returns the best design it found and a certified gap: a lower bound
on the optimum (``MipSolveReport.dual_bound``) and the design's distance above
that bound (``proven_gap``).

The proof and the bound are claims about every division of the arm. An error
in either leaves no mark on the design, which is still a division of the arm
at a plausible cost. This case checks both claims against solvers that share
no code with PANGEO.

Data
----

The panel is GeoLift's example pre-test data (``GeoLift_PreTest``, bundled as
``basedata/geolift_market_data.csv``): 40 US cities over the 90 days from
2021-01-01, outcome ``Y``. PANGEO runs at its defaults but for
``refit_design=False``, which returns the design made on the estimation window,
the first 70% of the days (``frac_E = 0.7``): the 63 days from 2021-01-01 to
2021-03-04, the window the reference solves on. An arm of :math:`n` markets is the first :math:`n`
cities in alphabetical order.

The references
--------------

Both references score every group themselves, from the panel: each city's
path is centred on its own mean over the window, the gap between the halves'
average centred paths has its mean removed, and the squares are summed, at
every split of the group into halves of at most :math:`Q` cities, keeping the
least.

1. Enumeration, with no solver, on the first 12 cities. The cheapest division
   of a set of cities takes the group holding its first city plus the
   cheapest division of the rest, so the optimum follows from the cheapest
   divisions of the :math:`2^{12} = 4{,}096` subsets of the 12 cities, built
   up from the smallest (dynamic programming). There are 781 groups at
   :math:`Q = 2` and 2,497 at :math:`Q = 3`.
2. The exact-cover program: a binary variable per group, an equality per city
   saying it lies in exactly one chosen group, and the least total cost,
   solved by HiGHS through ``scipy.optimize.milp`` at a relative gap of 0.
   HiGHS's tolerances are absolute, so the costs are first multiplied by a
   power of two that puts the largest in :math:`[2^{29}, 2^{30})`; the product
   is exact in floating point. The program is solved for pairs
   (:math:`Q = 1`) on all 40 cities (780 pairs) and on the first 39, where an
   odd count leaves one city out (a slack variable per city, exactly one
   taken), and for :math:`Q = 2` on the first 30 cities (31,900 groups) and on
   all 40 (102,050 groups). The last took 109 s and, solved again, 117 s, too
   long for every run, so its optimum, 37,694,640.45238095, is pinned in the
   case and re-derived on request (see Reproducing).

What is checked
---------------

At its default search limits PANGEO must prove every arm optimal: its search reports
``search == "proved"`` with status ``"optimal"`` for groups, and its blossom
matching reports ``proved_optimal`` for pairs. Its design must cost what the
reference's optimum costs, to 1e-9 relative, and must be the reference's
design, group by group, including the city left out of 39. Each group's
reported cost must equal the reference's score of that group, and the halves
PANGEO returns, scored by the case, must cost the same, so they are a best
split.

==============  ======  =====  =======  ===============  ==========  =============
Reference       Cities  Q      Groups   Optimum          Relative    PANGEO's
                                                         difference  proof
==============  ======  =====  =======  ===============  ==========  =============
Enumeration     12      2      781      9,556,695.214    2.2e-16     496 nodes
Enumeration     12      3      2,497    3,574,391.034    4.4e-16     184 nodes
HiGHS           40      1      780      344,033,120.825  2.2e-16     matching
HiGHS           39      1      741      283,876,467.873  0           matching
HiGHS           30      2      31,900   29,955,638.421   1.1e-16     5,917 nodes
HiGHS, pinned   40      2      102,050  37,694,640.452   0           201,993 nodes
==============  ======  =====  =======  ===============  ==========  =============

The relative difference is between PANGEO's design and the reference's
optimum. Every design a reference returns is PANGEO's, and on 39 cities both
leave out Salt Lake City. Each group's reported cost and the cost of its
returned halves agree with the reference's score to 6.7e-16. A node is a group
the search places while it builds a division.

The certificate
---------------

Two more runs stop the search early: the proof and the certify rounds may
place one node each, and POPMUSIC none (``search_node_limit=1``,
``certify_node_limit=1``, ``popmusic_node_limit=0``). The search for the
design the proof starts from keeps its own cap of 200,000 nodes
(``cover.START_NODE_LIMIT``). The proof cannot finish, and PANGEO returns its
best design with status ``"certified_gap"``, its bound and its gap. The case checks that the bound lies at or below the reference's
optimum, that the design lies at or above it, that the design's distance above
the optimum is within the certified gap, and that the gap is the distance from
the design to the bound, :math:`(\text{design} - \text{bound}) / \text{design}`,
to 1e-12 (3.9e-14 measured).

======  ==============  ==============  ==============  ===========  ===========
Cities  Bound           Optimum         Design          Certified    Actual
                                                        gap          gap
======  ==============  ==============  ==============  ===========  ===========
30      29,827,219.521  29,955,638.421  29,955,638.421  0.43%        0
40      37,300,133.388  37,694,640.452  39,776,020.087  6.22%        5.23%
======  ==============  ==============  ==============  ===========  ===========

Both gaps are distances from the design, divided by the design's cost: the
certified gap to the bound and the actual gap to the optimum. On 30 cities the
early stop holds the optimum and can certify it within 0.43%. On 40 it returns
a design 5.5% above the optimum, and its bound is 1.05% below the optimum. At
the default limits, the bounds of the proofs lie 2.6e-14 to 3.9e-14 below the
optimum.

The checks have power. Had a default run returned the early-stopped 40-city
design, the cost check would have failed it by seven orders of magnitude, and
the design check compares groups. The 40-city bound lies 1.05% below the
optimum, so a bound computed 1.1% too high would lie above it and fail. The
next-best split of every group in the default designs costs at least 54% more
than the best, so a group returned at a wrong split would fail the halves
check by as much.

Time
----

Recorded, not checked. On one 4-core machine with nothing else running (scipy
1.18.1, numba 0.68.1), PANGEO designs and proves the 40-city :math:`Q = 2` arm
in 1.2 s and the 30-city arm in 0.11 s; its search runs on one thread. HiGHS
takes 117 s and 14 s on the same groups, which the case scores in 0.5 s and
0.1 s. The whole case runs in about 20 s, most of it HiGHS on 30 cities.

Reproducing
-----------

.. code-block:: bash

   python benchmarks/run_benchmarks.py --case pangeo_certificate

From the repository's root, the following prints every arm's
numbers as JSON and solves the pinned 40-city arm again, in about two minutes:

.. code-block:: bash

   python -m benchmarks.cases.pangeo_certificate --slow
