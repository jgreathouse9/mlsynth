"""An exact-cover tree that bounds every node afresh, by the volume algorithm.

The design is an exact cover of an arm's units by groups (:mod:`.columns`), the cheapest with at least ``k`` groups.
The tree enumerates covers depth first, branching on the uncovered unit with the fewest groups that still fit (Knuth's
Algorithm X), as :mod:`.cover` does, and trying those groups in order of their reduced cost at the node's multipliers
(child order, below). Where :mod:`.cover` bounds every node
with the root's duals, which go stale with depth (on a 24-geo Q = 4 seasonal arm the root-dual bound stays 22% below
the optimum at depth 1, where the node's own LP is 0.75% below it), this tree bounds each node by its own problem:
the groups left (those disjoint from the groups chosen and not fixed out), the units left, and the cardinality row
:math:`\\sum_G x_G \\ge k - d` at depth :math:`d`.

Node bound. For multipliers :math:`\\pi` on the units left and :math:`\\sigma \\ge 0` on the cardinality row, the
Lagrangian bound of the node's set-partitioning problem with :math:`x \\in [0, 1]` is

.. math::

   L(\\pi, \\sigma) = \\sum_{i \\in U} \\pi_i + \\sigma (k - d)^+ + \\sum_G \\min(\\bar c_G, 0), \\qquad
   \\bar c_G = c_G - \\sigma - \\sum_{i \\in G} \\pi_i,

a lower bound on every completion for any such multipliers (Conforti, Cornuejols and Zambelli, "Integer
Programming", Springer GTM 271, 2014, Proposition 8.1, p. 322, with Remark 8.6, p. 324, for the cover rows,
which are equalities). The multipliers come from the volume algorithm (Barahona and
Anbil, "The volume algorithm: producing primal solutions with a subgradient method", Math. Programming 87 (2000)
385-399, p. 391), started from the parent's multipliers (the root LP's at the root): a direction from the averaged
primal :math:`v = 1 - A\\bar x`, a move only when it raises the bound, and the average updated as
:math:`\\bar x \\leftarrow \\alpha x + (1 - \\alpha) \\bar x`. The step is their equation (7) (p. 388),
:math:`\\lambda (T - \\bar z) / \\lVert v \\rVert^2` with :math:`T` an upper bound on the optimum, here the node's
pruning threshold, the incumbent less the chosen groups' cost; the cardinality row's multiplier is held at zero or
above, as their p. 388 does for an inequality row; and the steps stop as soon as the bound reaches :math:`T`. The
remaining rules are the same authors' in "On some difficult linear programs coming from set partitioning", Discrete
Applied Mathematics 118 (2002) 3-11, p. 8, with two of their values changed (Step rules, below): :math:`\\lambda`
starting at 0.1, raised by 1.3 (to at most 2) after a green step, where they raise it by 1.1, and halved after 2 red
steps in a row, where they cut it by 0.66 after 20 (in both, unless below 0.0005); :math:`\\alpha` the minimiser
of the unit rows' residual over :math:`[u/10, u]`, :math:`u` starting at 0.1 and halved every 100 steps in which
:math:`\\bar z` rose less than 1%; and, with no incumbent, a target raised to :math:`1.05 \\bar z` each time
:math:`\\bar z` passes :math:`0.95 T`. At most ``iterations`` steps are taken per node. Measured on seasonal arms,
most nodes are pruned at their parent's multipliers before any step.

Pricing. A volume step prices every open group at a trial point :math:`(\\pi, s)`, and pricing is nearly all of a
proof's time. A group enters the step only when its reduced cost there is negative, and most never are. After a pass
over every open group at :math:`(\\pi^f, s^f)`, a group's reduced cost moves by at most
:math:`|G| \\max_i |\\pi_i - \\pi^f_i| + |s - s^f|`, since each of its at most :math:`|G|` multipliers and the
cardinality row's enter it once. Each computed reduced cost is within :math:`\\gamma_{|G|+2}` times its terms'
magnitudes of the exact one (Higham 2002, Lemma 3.1, as for the bound). So a group whose computed reduced cost at
the pass is at least :math:`\\delta`, where :math:`\\delta` exceeds the movement plus both evaluations' rounding
terms, has a computed reduced cost of at least zero at the trial point: it adds nothing to :math:`z` and nothing
to the residual, exactly as if it had been priced. Between passes only the groups below :math:`\\delta` are priced,
in the same order, so every sum is formed from the same terms in the same order and the iterates are those of
pricing every group, bit for bit. A pass is made when the movement reaches :math:`\\delta`, which is then set to
``PRICING_KAPPA`` times the last step's move. Proving from the optimum on seasonal arms, single-threaded, pricing
every group at every step against this pricing, with the same nodes and the same design: 15.9 s against 8.5 s on a
40-geo Q = 3 arm, 0.37 against 0.13 s at 36 geos and Q = 3, 0.53 against 0.28 s at 32 geos and Q = 3, 0.62 against
0.43 s at 50 geos and Q = 2; and 35.8 s against 20.7 s for the same 300 thousand nodes from the start design on a
120-geo Q = 2 arm. Pricing had been 88% and 90% of the 40- and 120-geo trees' time.

Passes. Outside pricing, a step passes over the units left and over the members of the groups its minimiser takes.
The units left are listed once a node, in increasing order, and every unit loop runs over that list; the members are
padded with a dummy unit whose multiplier is held at zero, so no loop tests a member for padding; the residual of
the updated average is formed in the loop that updates the average; and the step length's two sums and the inner
product that decides a green step are formed in one loop. Each sum keeps its terms and their order, or gains terms
that are exactly zero, so the iterates are the same, bit for bit (:func:`_volume`). Proving from the optimum,
single-threaded, on seven Q = 2 arms (four 32-market windows of 60 periods from the GeoLift A/A study, studies 4, 5,
6 and 15 of ``benchmarks/studies/supergeo/aa_study.py``; seasonal panels of 40 markets with a random-walk factor and
of 60 with AR(1) and random-walk factors, 42 periods), the tree placed the same nodes in 0.82 to 0.88 of the time,
in medians of nine runs each.

Step rules. Every choice of multipliers gives a rigorous bound, so the step rules decide only how high a node's
bound gets in the steps it is given, and through that how many nodes are placed before the tree ends. Barahona and
Anbil's values serve runs of thousands of steps toward the LP's optimum; a node here takes at most ``ITERATIONS``
steps and stops when its bound reaches its threshold. Raising :math:`\\lambda` by 1.3 after a green step and halving
it after 2 red steps (``STEP_RAISE``, ``STEP_CUT``, ``RED_RUN``), proving from the optimum on the seven arms above,
single-threaded: 0.70 to 0.80 of the nodes and 0.56 to 0.70 of the work (group visits) of their values, the same
optimum on every arm, and less work on every one of 24 small arms (16 to 28 units, Q = 2). At Q = 3, on five arms
(seasonal panels of 32 and 36 markets on a random walk, 40 on a random walk and on an AR(1), and GeoLift study 4),
they placed 0.62 to 0.83 of the nodes with 0.66 to 0.89 of the work, the same optimum on each. The setting was chosen
on time. Timed in one interleaved run against four others (a first step of 0.05 with the same raise, cut and run;
a first step of 0.05 with a cut of 0.7 after every red step, at caps of 50, 65 and 80), it had the lowest geometric
mean of the time and the lowest worst arm. The last of those did less work by the count (0.619 of the papers' values
in geometric mean, against 0.632) and took more time.

The fused step and these rules together, against the step and rules before them, proving from the optimum,
single-threaded, in interleaved processes, nine runs each: 1.46 to 2.05 times as fast on the seven Q = 2 arms and
1.30 to 1.66 times on the five Q = 3 arms, every run of the new tree faster than every run of the old on each arm.
End to end (:func:`.columns.solve_exact`, five runs each, alternating), the same design, proved optimal, on all
twelve arms, in 0.57 to 1.01 of the time in medians; the arm at 1.01 (seasonal, 36 markets, Q = 3) spends 0.1 s
of its 9 s in the proof, which the new tree cut to 0.08 s, and the rest in code these changes leave as it was.

Reduced-cost fixing at every node. A group with :math:`\\bar c_G > 0` enters a completion only by raising its cost
to at least :math:`L + \\bar c_G`, so where that reaches the incumbent the group is dropped for the node's subtree
(Nemhauser and Wolsey, "Integer and Combinatorial Optimization", Wiley, 1988, section II.1.4): the root's elimination
of :mod:`.columns`, repeated at every node with the node's multipliers.

Path budget. The root's multipliers bound every design through a path at once. At multipliers :math:`\\pi` on the
units and :math:`\\sigma \\ge 0`, a design :math:`x` with at least :math:`k` groups costs
:math:`\\sum_i \\pi_i + \\sigma |x| + \\sum_{G \\in x} \\bar c_G`, which is at least

.. math::

   L + \\sum_{G \\in x} \\max(\\bar c_G, 0), \\qquad L = \\sum_i \\pi_i + \\sigma k + \\sum_G \\min(\\bar c_G, 0),

since each group of :math:`x` adds its reduced cost, each group outside it adds nothing to the sum of the negative
ones, and :math:`|x| \\ge k` (the bound of :mod:`.columns`, stated there for one group of :math:`x`; Conforti,
Cornuejols and Zambelli 2014, Proposition 8.1, p. 322). So every design through a path :math:`P` costs at least
:math:`L` plus the positive reduced costs of its groups, and a group :math:`j` is dropped below :math:`P` when that
sum with :math:`\\max(\\bar c_j, 0)` reaches the target: reduced-cost fixing at the root's multipliers (Conforti et
al. 2014, section 9.2, p. 372), with the path's positive reduced costs added to the bound. Given the root's reduced
costs and bound (``budget`` of :func:`search`), the tree carries the sum down the path, one addition a child; it
builds each child's list from the groups the sum leaves, one comparison of a group's reduced cost with a threshold
formed once a list; and it skips a group placed where the sum alone reaches the target, which an incumbent that
fell after the parent's list was built can bring about. A node's own fixing drops a group only after the node's
volume steps have priced it; the budget drops it from the list before they run. A placement the budget skips stays
in the covered-set table, since every completion below it reaches the target, as below a node its bound prunes.
Measured on the proof's tree of eleven bench arms from POPMUSIC's design, single-threaded, five rounds an arm with
and without the budget alternated in one process: every arm proved the same optimum, with 0.1% to 4.9% fewer nodes
and 15% to 71% less work, in 0.80 to 0.94 times its time at Q = 2 and 0.39 to 0.61 times at Q = 3 (11.5 s against
14.9 s over the eleven).

Child order. A node tries its groups in ascending order of :math:`c_G - \\sum_{i \\in G} \\pi_i` at the multipliers
its volume steps end at (:math:`\\sigma` enters every group alike and is left out), ties in the order the groups are
handed in. From an incumbent no design beats, a node's groups and multipliers follow from its parent's alone, so
without the covered-set table (below) the tree places the same nodes in any order; with it, the order also decides
which of two paths to the same units is cut. The order decides how soon a tree that can improve its incumbent does.
Measured end to end with every default, single-threaded, against the order of cost, on seven 75-airport Q = 2 arms
and two 48-market Masini Q = 2 arms: every arm returned the same proved optimum, in 877 s against 914 s in all.
Single arms moved either way, from 0.61 to 1.26 times their time, because POPMUSIC seeds its next cluster by position
in the design, where a cover's groups sit in the order its tree reached them, so the order sends POPMUSIC down another
path. With that path held fixed (covers taken in row order), one airport arm's 149 POPMUSIC trees placed 1.45 against
1.87 million nodes, and its slowest tree placed 53 thousand nodes against 344 thousand, its last improvement at node
46,825 against 342,798.

Covered-set table. A node's completions are the covers of the units it leaves by the groups it may still use, with
enough groups for the cardinality row, and a design's cost is a sum over its groups. So two nodes that cover the same
units in the same number of groups have the same completions, except for groups that fixing or the path budget
dropped along one path and not the other, and each drops a group from a path only when every completion of that path
through it reaches the target. A node whose lower bound on its groups' cost reaches the upper bound on the cost of an
earlier node with the same units and depth therefore needs no search: each of its completions costs at least the
same completion of the earlier node, which the tree has already searched or pruned against a target no lower than
the current one (depth first, the earlier node's subtree is closed before the later node is placed, and the later
node is not inside it, since every node there covers more units). The tree keeps, for each set of covered units and
depth it places, the least upper bound on the cost of a path that reached it, and cuts a node the entry rules out
when it is placed, before it is bounded; designs are not kept. This is the state of the polyomino-fence dynamic
program of Langlois-Remillard, Muessig, Podhaisky, Roldan, Rote et al., "Optimal Polyomino Fences"
(arXiv:2611.16883v1, section 3.3), which records the pieces used and not their order because the objective so far
is a sum. The depth is in the key because the cardinality row's completions depend on it, and both bounds are
rounded outward as a design's are (Rigour, below). The table is open-addressed: at most ``TABLE_ENTRIES`` sets, from
``TABLE_START`` slots doubled while more than half are held, probed linearly from a multiply and xor-shift hash of
the set's words and the depth. A set placed once the table is full is not kept, which loses cuts and nothing else.
Measured end to end (:func:`.columns.solve_exact`, one thread, five 32-market Q = 2 GeoLift A/A studies): with no
gap, the four proved took 23.9 s against 31.1 s and 2.05 million nodes against 2.47 million, and the fifth stopped
at its node cap with the same bound 13% sooner; with the noise stop, 28.1 s against 40.4 s. Every design and bound
was unchanged.

Exchange dominance. Two disjoint groups :math:`G` and :math:`H` of a design can be exchanged for another split of
their union into two groups of the pool, :math:`G'` and :math:`H'`: the design stays an exact cover of the same units
by as many groups. When the upper bound of :math:`c(G') + c(H')` is below the lower bound of :math:`c(G) + c(H)`, the
exchanged design costs strictly less, so no optimal design holds :math:`G` and :math:`H` together; the pair is
flagged (:mod:`.exchange`, which finds the flags among the pairs the path budget leaves). The tree places no path
that holds a flagged pair: a child's list leaves out the partners of the group just placed, and each list is drawn
from its parent's, so no list holds a partner of a group above it.

The flags keep every answer the tree gives. Take a design :math:`D` that costs less than the target the tree ends
with, which is the lowest target it has had, and that the tree did not reach. :math:`D` has one path in the tree,
through its groups that hold the units the nodes branch on, and the path ends at a node for one of these reasons. A
bound, fixing or the path budget drops only designs at or past the target of the moment, so none of them ends it.
The covered-set table ends it only below a node that covers the same units as an earlier node, at no lower cost;
the design :math:`D''` that completes the earlier node as :math:`D` completes the later one costs no more than
:math:`D`, and its path ended before :math:`D`'s did, inside the earlier node's subtree, which closed before the
later node was placed. A flagged pair ends it only when :math:`D` holds one, and the exchanged design :math:`D'`
costs strictly less. Ordered by cost and then by the moment its path ended, each step goes down, and there are
finitely many designs, so the steps end at a design the tree reached. It costs no more than :math:`D`, so less than
the target, which is at most the incumbent, the least design the tree reached: a contradiction, and no such
:math:`D` exists. Nothing in the argument depends on the cut at which the flags were found or on the moment they
were made, so flags made at any cut, at any point of the search, keep every answer; and so does dropping from the
lists already on the tree's stack, at that point, the groups that form a flagged pair with a group above them.

The flags cost time in proportion to the pairs they examine, from 0.3 to 12 million on the bench arms, and save it
only where many pairs are dominated and the tree runs long enough to use them. The tree decides while it runs. Once
its work reaches ``EXCHANGE_PROBE`` group visits per group, it draws ``EXCHANGE_SAMPLES`` pairs evenly over the pairs
within the cut and counts those in budget and those dominated (:func:`.exchange.estimate`), and goes on only when a
dominated pair was drawn, the dominated share of the in-budget pairs is at least ``EXCHANGE_SHARE``, and the
in-budget pairs estimated are at most ``EXCHANGE_PAIRS_MAX``. The flags are then made in levels, level :math:`l` over
the pairs whose positive reduced costs sum below the fraction ``EXCHANGE_LEVELS[l]`` of the cut: pairs near the cut
are many and seldom on one path, since they leave the rest of the path little of the budget. A level is made from
scratch, at the target of the moment, once the tree's work reaches ``EXCHANGE_RENT`` group visits per in-budget pair
it is estimated to hold; when several are due at once, the highest of them is made, and a level that the next would
replace before the work doubles is folded into the next (:func:`_xskip`), so a level kept is in use until the work at
least doubles. So a tree that ends sooner pays nothing for a level, and one that runs on has done at least
``EXCHANGE_RENT`` group visits per pair before it pays: at :math:`c` group visits' time per pair, a level adds at
most :math:`c` / ``EXCHANGE_RENT`` to the time spent so far. When a level is made, the lists on the tree's stack lose
the partners of the groups above them, and a path that holds a flagged pair is left (:func:`_xretro`); the lists
built after are built with the flags. On threads, the rounds take the same steps between rounds, and each task
replays its path from the root with the flags of the moment, so its lists are built with them. The estimate, the
levels and the stack's filter run outside the tree's compiled code, in a C function the tree calls with the inputs
registered for its run (:func:`_gate_entry`): a search whose gate never fires loads none of their kernels, and the
call compiles nothing in any process, where a block in numba's object mode is compiled in each. On three
GeoLift windows at Q = 2 whose proofs make the flags, the proof took 0.91, 0.41 and 0.40 of the time of the same tree
without them (paired medians of 7 runs); the seasonal and Q = 3 arms of the bench draw an estimate that does not
pass, and make none.

Rigour. Groups are bounded on the lower bounds of their exact costs and designs kept on their upper bounds
(:class:`.columns.ColumnPool`). Each reduced cost is a sum of at most ``2Q + 2`` terms, so its computed value lies
within :math:`\\gamma_{2Q+2}` times the sum of the terms' magnitudes of the exact one; the bound subtracts that per
group and :math:`\\gamma_m` of the absolute sum for the outer sum of :math:`m` terms (Higham, "Accuracy and
Stability of Numerical Algorithms", 2nd ed., SIAM, 2002, Lemma 3.1; Rump, Acta Numerica 19 (2010) 287-449, Theorem
2.1), with :math:`\\gamma_k` inflated past its own rounding as :mod:`.cover` does. A node is pruned, and a group fixed
out, only when that lower end reaches the incumbent. ``test_pangeo_vtree.py`` checks the bound against exact
rational arithmetic on inputs with levels to :math:`10^{15}` and differences to :math:`10^{-9}` of them. The path
budget's sum is bounded below as a design's is (:func:`_budget_low`), and its threshold for a group's reduced cost
above (:func:`_budget_cut`), so a group is dropped only when the exact sum reaches the target;
``test_pangeo_vtree_budget.py`` checks both the same way. A flag
rests on the same bounds: a pair is flagged only when the upper bound of the other split's summed upper costs is below
the lower bound of the pair's summed lower costs (:mod:`.exchange`). A tree that ends under its node cap has seen
every design over the groups searched that could beat the incumbent, except designs below a node the table cut and
designs that hold a flagged pair, each of which costs at least a design it has seen or pruned (Exchange dominance,
above); so the least of its upper bound and the lowest design lower bound it reached is a rigorous lower bound on the
optimum over those groups.

Measured from the optimum (one arm, 42 estimation periods, single-threaded), against the gated cover search: 24 s
against 573 s on a 40-geo Q = 3 arm (41 thousand nodes against 48 million), 0.98 s against 12.6 s at 50 geos and
Q = 2, 0.50 s against 2.9 s at 36 geos and Q = 3. On the 40-geo arm, without the fixing the tree placed 1.2 million
nodes in 105 s. Units are held in 64-bit words, any number of them.
"""
from __future__ import annotations

import ctypes
import itertools
from typing import Optional

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from . import cover
from .cover import gap_target as _gap_target
from .cover import CoverSearch, P_DEPTH, P_INCUMBENT, P_NODES, P_ROOT_DONE, P_ROOT_TOTAL, P_TOTAL

try:  # numba is the optional ``fast`` extra, as for :mod:`.cover`
    import numba.experimental.function_type  # noqa: F401 - the data model of a function value (_gate_fn)
    from numba import njit
    from numba.core import cgutils
    from numba.core import types as _nbtypes
    from numba.core.typing import signature as _nbsig
    from numba.extending import intrinsic
    _NUMBA = True
except ImportError:  # pragma: no cover - the suite runs with numba installed
    _NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

#: Compiled code is cached on disk only under this module name (see :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.vtree"
_CACHE = __name__ == CANONICAL_NAME

#: Volume steps per node at most. Under Barahona and Anbil's step rules, proving from the optimum on seasonal arms,
#: single-threaded: 15.7, 17.5 and 21.6 s at 20, 50 and 150 steps on a 40-geo Q = 3 arm (165, 97 and 70 thousand
#: nodes), 0.83, 0.71 and 0.82 s on a 50-geo Q = 2 arm, 0.18, 0.25 and 0.33 s on a 36-geo Q = 3 arm; the step rules
#: of COIN-OR Vol (the step factor doubled after a green step, raised by 1.1 after two yellow ones, cut by 0.67 after
#: ten red ones; alpha from 0.01, halved every 80 steps; a moving target) placed 2 to 20 times the nodes on the same
#: arms at every step count (40-geo Q = 3: 37 to 124 s). Under the rules below, on the seven arms of the module
#: docstring from the optimum, the work at 30, 40, 50, 65, 80 and 100 steps was 0.685, 0.645, 0.632, 0.647, 0.665
#: and 0.702 of Barahona and Anbil's rules at 50 steps in geometric mean, and 1.109, 0.826, 0.700, 0.696, 0.761 and
#: 0.845 on the worst arm. The GeoLift arms did least work at 30 steps and the 60-market seasonal arms at 80 and 100:
#: fewer steps leave more nodes unpruned, and more steps spend more on each node.
ITERATIONS = 50

#: The step factor of a node's first volume step: lambda in the step lambda (T - z) / ||v||^2 (Barahona and Anbil
#: 2000, eq. (7), p. 388), at most 2. The three constants after it are the rules that move it: multiplied by
#: ``STEP_RAISE`` (to at most 2) after a green step, a step that raised the bound with the new residual at an acute
#: angle to the old, and by ``STEP_CUT`` after ``RED_RUN`` red steps in a row, steps that did not raise it, while it
#: is at least 0.0005. Barahona and Anbil (Discrete Applied Mathematics 118 (2002) 3-11, p. 8) use 0.1, 1.1, 0.66
#: and 20; 1.3, 0.5 and 2 did less work on every arm measured (module docstring, Step rules). Any rules give a
#: rigorous bound; they decide how high it gets in the steps a node is given.
STEP_START = 0.1
STEP_RAISE = 1.3
STEP_CUT = 0.5
RED_RUN = 2

#: Pricing makes a pass over every open group when the multipliers have moved, since the last such pass, by as much as
#: ``PRICING_KAPPA`` times the last step's move; between passes it prices only the groups that can be negative.
#: Proving from the optimum on seasonal arms, single-threaded, at 0 (every group at every step), 2, 4, 8 and 16:
#: 16.8, 9.0, 7.6, 8.2 and 9.2 s on a 40-geo Q = 3 arm; 0.55, 0.26, 0.24, 0.26 and 0.33 s at 32 geos and Q = 3;
#: 0.63, 0.47, 0.46, 0.47 and 0.51 s at 50 geos and Q = 2; 31.9, 21.3, 21.3, 21.6 and 21.3 s for 300 thousand
#: nodes from the start design at 120 geos and Q = 2. Any value gives the same iterates, bit for bit.
PRICING_KAPPA = 4.0

#: The kernel writes the progress array (:func:`.cover.new_progress`) every this many nodes.
PROGRESS_EVERY = 1024

#: The covered-set table holds at most this many sets in one tree; 0 switches it off. Its slots, twice as many
#: rounded up to a power of two, each hold the set's words, a depth and a bound: 24 MB at 64 units or fewer, 32 MB
#: to 128.
TABLE_ENTRIES = 2 ** 19

#: The table starts with this many slots (rounded up to a power of two) and doubles while more than half are held.
TABLE_START = 1024

_TABLE_MAX = 2 ** 40

#: The work cap when there is none: the largest count the kernel holds.
_WORK_NONE = np.iinfo(np.int64).max

#: No path and no candidate set: the whole tree (:func:`_tree`).
_NONE = np.zeros(0, dtype=np.int64)
_NO_RC = np.zeros(0)

#: The round schedule (:func:`_rounds`, ``threads`` of :func:`search`) runs at most this many tasks a round, each for
#: at most ROUND_CAP nodes of its own. Both are fixed, whatever the thread count, so the result is the same on any
#: number of threads. Measured on seasonal Q = 2 arms from a design 2.9% to 3.5% above the optimum, 4 threads on 4
#: cores, against the serial tree: at 16 tasks of 2,000 nodes 2.61 times as fast at 80 markets and 2.64 at 90; at 32
#: of 5,000, 6.76 and 3.47; at 64 of 5,000, 3.90 at 90. From the optimum, at 16 of 2,000, 2.33 at 80 markets. A wider
#: round keeps more threads busy (3.0 to 3.5 of 4) and, from a design above the optimum, reaches the optimum's
#: subtree sooner, so it can place fewer nodes than the serial tree (0.45 of them at 80 markets, 0.88 at 90).
ROUND_TASKS = 32
ROUND_CAP = 5000

#: Exchange dominance (module docstring): once a search with a path budget has done ``EXCHANGE_PROBE`` group visits
#: per group, the tree draws this many pairs evenly over the pairs of the top level (``EXCHANGE_LEVELS``) whose
#: reduced costs fit the budget (:func:`_xdraw`); 0 searches without the flags. On eleven bench arms, 1,024 draws
#: estimated the share of dominated pairs within 0.03 of the share over every pair.
EXCHANGE_SAMPLES = 1024

#: The flags are made only when at least this share of the drawn pairs that fit the budget is dominated. Over the
#: in-budget pairs of the eleven bench arms' proofs from POPMUSIC's design, the share was 0.45 to 0.54 on four
#: 32-market GeoLift windows at Q = 2, 0.20 on one at Q = 3, and 0.016 to 0.047 on seven seasonal panels, where the
#: flags cost more time than they saved.
EXCHANGE_SHARE = 0.2

#: The flags are made in levels: level k over the pairs whose positive reduced costs sum below this fraction of the
#: cut (:func:`_xcut`), each level from scratch, in increasing order. Pairs near the cut are many and seldom on a
#: path, since they leave the rest of a path no room in the budget (module docstring, Exchange dominance).
EXCHANGE_LEVELS = (0.5, 0.75)

#: The tree searches without a level of the flags until its work reaches this many group visits per in-budget pair
#: the level is estimated to hold, and makes the level then if it is still running. A tree that ends sooner pays
#: nothing for it, and one that runs on has spent more than its cost before it starts to pay back. 0 makes every level
#: as soon as the estimate passes. On three GeoLift windows at Q = 2 whose proofs make the flags, the proof's time
#: against the same tree without them, paired medians of 7 runs with a probe of 1,000: 0.91, 0.41 and 0.40 at a rent
#: of 10; 0.91, 0.42 and 0.39 at 15; 0.94, 0.41 and 0.43 at 20. The seasonal and Q = 3 arms of the bench draw an
#: estimate that does not pass, and make none.
EXCHANGE_RENT = 10.0

#: The tree draws its estimate once its work reaches this many group visits per group of the search, so a tree that
#: ends sooner pays nothing for it. 0 draws it before the first placement.
EXCHANGE_PROBE = 1000.0

#: The flags are not made when the in-budget pairs estimated exceed this many: they hold each flagged pair twice, in
#: 32-bit entries, beside the pairs of one lowest unit while they are found, so this bounds their memory. The
#: eleven bench arms held 0.29 to 11.5 million in-budget pairs.
EXCHANGE_PAIRS_MAX = 2.0 ** 24

#: No flagged pairs (:func:`_tree`).
_NO_X = np.zeros(0, dtype=np.int32)

#: The exchange gate of each serial tree that is running (:class:`_Gate`), by the token the tree holds
#: (:func:`_gate_entry`). :func:`search` sets an entry for the tree's run and removes it when the tree returns, so the
#: arrays cross into the tree's compiled code once, as its arguments, and the gate's call carries a token, a cut and
#: the address of the tree's gate array.
_GATES: dict = {}
_GATE_TOKENS = itertools.count()

#: The serial tree's gate array (``xa`` of :func:`_tree`), the int64 entries it shares with :func:`_gate_entry`: the
#: gate's state, the work of its next step and the next level; the tree's work, nodes and depth; the stack entries a
#: level's filter read (:func:`_xretro`); the sizes of a level's partner pointers and partners, and the addresses of
#: the tree's arrays for them; the size of the tree's per-depth arrays and the addresses of its groups placed, open
#: lists' offsets and sizes, candidate lists' offsets, positions and sizes, and marks; and the address and size of
#: its open-group stack and of its candidate stack, which the tree grows, so it writes them at each step.
(XA_STATE, XA_NEXT, XA_LEVEL, XA_WORK, XA_NODES, XA_DEPTH, XA_SEEN, XA_NPTR, XA_NIDX, XA_PTR, XA_IDX, XA_STACK,
 XA_CHOSEN, XA_OFF, XA_NOPEN, XA_COFF, XA_CPOS, XA_NCAND, XA_MARK, XA_BUF, XA_NBUF, XA_CBUF, XA_NCBUF) = range(23)
XA_SIZE = 23

#: The tree's exchange state (``xio`` of :func:`_tree`), one float per entry: the draws, the share, the rent per pair,
#: the work at which to draw and the most pairs (inputs); the work at which the estimate was drawn, the share and the
#: in-budget pairs of the top level it estimated, the work and the nodes at which the last level of flags was made,
#: the pairs it flagged and the levels made (outputs). The levels' fractions follow (inputs), then the work at which
#: each is to be made (outputs). The works and nodes are -1, and the share and pairs NaN, until set.
(X_DRAWS, X_SHARE, X_RENT, X_PROBE, X_PAIRS_MAX, X_EST_AT, X_EST_SHARE, X_EST_PAIRS, X_BUY_AT, X_BUY_NODES,
 X_FLAGGED, X_LEVELS) = range(12)
XIO_SIZE = 12



def check_work_limit(name: str, value) -> Optional[int]:
    """``value`` as a work limit in group visits: None (no limit) or a non-negative int. Anything else raises
    :class:`~mlsynth.exceptions.MlsynthConfigError` naming ``name``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise MlsynthConfigError(f"{name} must be a non-negative integer or None; got {value!r}.")
    return int(value)


def check_threads(name: str, value) -> Optional[int]:
    """``value`` as a thread count for the round schedule (:func:`_rounds`): None (the serial tree) or a positive
    int. Anything else raises :class:`~mlsynth.exceptions.MlsynthConfigError` naming ``name``."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise MlsynthConfigError(f"{name} must be a positive integer, or None for the serial tree; got {value!r}.")
    return int(value)


def _exchange_settings():
    """(``EXCHANGE_SAMPLES``, ``EXCHANGE_SHARE``, ``EXCHANGE_RENT``, ``EXCHANGE_PROBE``, ``EXCHANGE_PAIRS_MAX``,
    ``EXCHANGE_LEVELS``) as a search takes them. Draws that are not a whole number from 0, a share outside [0, 1], a
    rent, a probe or a most pairs that is not a finite number from 0, and levels that are not a nonempty tuple of
    increasing numbers in (0, 1] raise :class:`~mlsynth.exceptions.MlsynthConfigError` naming the constant."""
    samples, share, levels = EXCHANGE_SAMPLES, EXCHANGE_SHARE, EXCHANGE_LEVELS

    def real(x):
        return not isinstance(x, (bool, np.bool_)) and isinstance(x, (int, float, np.integer, np.floating))

    if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)) or samples < 0:
        raise MlsynthConfigError(f"vtree.EXCHANGE_SAMPLES must be a non-negative integer; got {samples!r}.")
    if not (real(share) and 0.0 <= share <= 1.0):
        raise MlsynthConfigError(f"vtree.EXCHANGE_SHARE must be in [0, 1]; got {share!r}.")
    for name in ("EXCHANGE_RENT", "EXCHANGE_PROBE", "EXCHANGE_PAIRS_MAX"):
        x = globals()[name]
        if not (real(x) and np.isfinite(x) and x >= 0.0):
            raise MlsynthConfigError(f"vtree.{name} must be finite and non-negative; got {x!r}.")
    if (not isinstance(levels, tuple) or not levels or not all(real(a) and 0.0 < a <= 1.0 for a in levels)
            or any(b <= a for a, b in zip(levels, levels[1:]))):
        raise MlsynthConfigError(f"vtree.EXCHANGE_LEVELS must be a nonempty tuple of increasing numbers in (0, 1]; "
                                 f"got {levels!r}.")
    return (int(samples), float(share), float(EXCHANGE_RENT), float(EXCHANGE_PROBE), float(EXCHANGE_PAIRS_MAX),
            tuple(float(a) for a in levels))


def _exchange_cut(best: float, rel: float, ab: float, base: float) -> float:
    """The flags' cut (:func:`_xcut`) at the gap target of the incumbent ``best`` and the path budget's ``base``."""
    return float(_xcut(float(_gap_target(float(best), float(rel), float(ab))), float(base)))


def _exchange_io(settings, groups: int) -> np.ndarray:
    """The tree's exchange state (``xio`` of :func:`_tree`) for a search with a path budget over ``groups`` groups
    under ``settings`` (:func:`_exchange_settings`): the inputs set, the outputs cleared."""
    samples, share, rent, probe, pairs_max, levels = settings
    xio = np.full(XIO_SIZE + 2 * len(levels), -1.0)
    xio[X_DRAWS], xio[X_SHARE], xio[X_RENT] = float(samples), share, rent
    xio[X_PROBE], xio[X_PAIRS_MAX] = probe * float(groups), pairs_max
    xio[X_EST_SHARE] = xio[X_EST_PAIRS] = np.nan
    xio[X_FLAGGED] = xio[X_LEVELS] = 0.0
    xio[XIO_SIZE:XIO_SIZE + len(levels)] = levels
    return xio


def _gate_step(mem, gm, rcp, clo, cup, n: int, cut: float, xio, xrb, xs: int, xlv: int, work: int, nodes: int, xptr,
               xidx):
    """One step of the exchange gate (module docstring, Exchange dominance) at the work ``work`` and the cut ``cut``
    (:func:`_xcut`), the same for the serial tree (:func:`_gate_entry`) and the round schedule (:func:`_rounds`): in
    state ``xs`` 0 the estimate (:func:`_xplan`), and then, in state 1 with the work at the next level's due
    (``xrb[xlv]``), the highest level due (:func:`_xmake`). Each kernel finds the groups' lowest units from ``mem``
    itself (:func:`_xlowest`), so a search whose gate never fires never computes them, and a gate whose estimate
    does not pass loads one compiled kernel from the cache, not two.

    Returns (the state: 1 waits for a level, 3 goes no further; the work of its next step; the next level; partner
    pointers; partners), the last two ``xptr`` and ``xidx`` when no level is made."""
    xs, xlv, xnext = int(xs), int(xlv), _WORK_NONE
    if xs == 0:
        xs = 3
        if _xplan(mem, gm, rcp, clo, cup, int(n), float(cut), xio, int(work), xrb):
            xs = 1
    if xs == 1:
        xnext = int(xrb[xlv])
        if work >= xnext:
            xlv, xptr, xidx = _xmake(mem, gm, rcp, clo, cup, int(n), float(cut), xio, xrb, xlv, int(work),
                                     int(nodes))
            xs, xnext = (1, int(xrb[xlv])) if xlv < xrb.size else (3, _WORK_NONE)
    return xs, int(xnext), int(xlv), xptr, xidx


class _Gate:
    """A serial tree's exchange gate while the tree runs (``_GATES``, :func:`_gate_entry`): the members, masks,
    positive reduced costs, lower and upper costs and units of the tree's groups, its exchange state ``xio`` and its
    levels' dues ``xrb``; the partner lists of a level made at the last step, held until the tree has made room for
    them (``pending``); and what a step raised (``error``), which :func:`search` raises once the tree has stopped."""

    __slots__ = ("mem", "gm", "rcp", "clo", "cup", "n", "xio", "xrb", "pending", "error")

    def __init__(self, mem, gm, rcp, clo, cup, n: int, xio):
        self.mem, self.gm, self.rcp, self.clo, self.cup, self.n, self.xio = mem, gm, rcp, clo, cup, int(n), xio
        self.xrb = np.empty((xio.size - XIO_SIZE) // 2, dtype=np.int64)
        self.pending = self.error = None


def _at(addr, size, ctype):
    """``size`` entries of ``ctype`` from the address ``addr``, as an array over that memory: the tree's, which it
    keeps while it waits on the gate."""
    return np.ctypeslib.as_array((ctype * int(size)).from_address(int(addr)))


def _gate_run(gate: _Gate, mode: int, cut: float, addr: int) -> int:
    """The work of :func:`_gate_entry` on the gate ``gate`` and the tree's gate array at ``addr``."""
    xa = _at(addr, XA_SIZE, ctypes.c_int64)
    if mode == 1:                              # the lists of the level made at the last step, into the tree's arrays
        ptr, idx = gate.pending
        gate.pending = None
        _at(xa[XA_PTR], ptr.size, ctypes.c_int64)[:] = ptr
        if idx.size:
            _at(xa[XA_IDX], idx.size, ctypes.c_int32)[:] = idx
        return 0
    lv = int(xa[XA_LEVEL])
    xs, xnext, xlv, ptr, idx = _gate_step(gate.mem, gate.gm, gate.rcp, gate.clo, gate.cup, gate.n, cut, gate.xio,
                                          gate.xrb, int(xa[XA_STATE]), lv, int(xa[XA_WORK]), int(xa[XA_NODES]), _NONE,
                                          _NO_X)
    xa[XA_STATE], xa[XA_NEXT] = xs, xnext
    if xlv == lv:
        return 0
    i64, D1 = ctypes.c_int64, int(xa[XA_STACK])
    d, seen = _xretro(int(xa[XA_DEPTH]), _at(xa[XA_CHOSEN], D1, i64), _at(xa[XA_BUF], xa[XA_NBUF], i64),
                      _at(xa[XA_OFF], D1, i64), _at(xa[XA_NOPEN], D1, i64), _at(xa[XA_CBUF], xa[XA_NCBUF], i64),
                      _at(xa[XA_COFF], D1, i64), _at(xa[XA_CPOS], D1, i64), _at(xa[XA_NCAND], D1, i64), ptr, idx,
                      _at(xa[XA_MARK], gate.gm.shape[0], ctypes.c_uint8))
    xa[XA_LEVEL], xa[XA_DEPTH], xa[XA_SEEN], xa[XA_NPTR], xa[XA_NIDX] = xlv, d, seen, ptr.size, idx.size
    gate.pending = (ptr, idx)
    return 1


def _gate_entry(token: int, mode: int, cut: float, addr: int) -> int:
    """The exchange gate of a serial tree that is running (:func:`_tree`), which the tree's compiled code calls as a
    C function (``_GATE_ADDR``, :func:`_gate_fn`) with its token, a mode, its cut (:func:`_xcut`) and the address of
    its gate array (``XA_*``), and waits on. Mode 0 takes a step of the gate (:func:`_gate_step`) on the gate
    registered under ``token`` (``_GATES``), at the state, level, work and nodes in the array, and writes the state,
    the work of its next step and the level back. When the step makes a level, it brings the tree's stack under the
    level's flags (:func:`_xretro`, on the tree's arrays at the addresses the array holds), writes the depth to go on
    from, the entries read and the sizes of the level's partner pointers and partners, holds the two lists, and
    returns 1: the tree then allocates arrays of those sizes and calls with mode 1, which copies the lists into
    them. Otherwise it returns 0.

    Returns -1 when nothing is registered under ``token``, and when a step raises, an interrupt included: the error
    is kept on the gate, the tree stops, and :func:`search` raises it. An exception that left this function would
    be printed by ctypes and lost.

    The gate runs outside the tree's compiled code because numba compiles a jitted callee into its caller: the
    gate's kernels compiled into the tree took the first search on a fresh cache from 8 to 9 s to 23 to 27 s.
    Outside, they compile on their own, with their own cache entries, only once a gate fires, and a search whose
    gate never fires loads none of them. The call costs microseconds, once for the estimate and at most twice per
    level. It is a C function, not a block in numba's object mode: numba does not cache lifted code, an object-mode
    block included (``LiftedCode.can_cache`` is False in ``numba/core/dispatcher.py``, numba 0.68.1), so such a
    block is compiled in every process the first time it runs, on a warm cache as on a cold one: 0.106 s at the
    first gate of each process, measured. The tree's call through the function's address compiles nothing, and is
    cached with the tree."""
    gate = _GATES.get(token)
    if gate is None:
        return -1
    try:
        return _gate_run(gate, mode, cut, addr)
    except BaseException as exc:  # an interrupt included: the tree stops, and search raises it
        gate.error = exc
        return -1


#: :func:`_gate_entry` as a C function of (token, mode, cut, address of the gate array) returning a code, and the
#: address of that function, which the serial tree is handed (``gaddr`` of :func:`_tree`).
_GATE_C = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int64)
_GATE_ENTRY = _GATE_C(_gate_entry)
_GATE_ADDR = ctypes.cast(_GATE_ENTRY, ctypes.c_void_p).value

if _NUMBA:
    _GATE_TYPE = _nbtypes.FunctionType(_nbsig(_nbtypes.int64, _nbtypes.int64, _nbtypes.int64, _nbtypes.float64,
                                              _nbtypes.int64))

    @intrinsic
    def _gate_fn(typingctx, addr):  # pragma: no cover - runs when the tree compiles
        """The gate's entry (:func:`_gate_entry`) as a function the compiled tree calls, from the address ``addr`` of
        its C function: a function value with that C address, as numba holds one for a ``cfunc``, so the call is an
        indirect call through the address."""
        def codegen(context, builder, sig, args):
            fn = cgutils.create_struct_proxy(_GATE_TYPE)(context, builder)
            fn.c_addr = builder.inttoptr(args[0], context.get_value_type(_nbtypes.voidptr))
            return fn._getvalue()
        return _nbsig(_GATE_TYPE, addr), codegen
else:  # pragma: no cover - the suite runs with numba installed
    def _gate_fn(addr):
        return _gate_entry


def _exchange_off():
    """The exchange arguments of a tree without the gate or flags (:func:`_tree`): a state with no draws, no partner
    lists, no gate token, and the gate's address."""
    xio = np.full(XIO_SIZE, -1.0)
    xio[X_DRAWS] = xio[X_FLAGGED] = xio[X_LEVELS] = 0.0
    xio[X_EST_SHARE] = xio[X_EST_PAIRS] = np.nan
    return xio, _NONE, _NO_X, -1, _GATE_ADDR


def _step_rules():
    """(``STEP_START``, ``STEP_RAISE``, ``STEP_CUT``, ``RED_RUN``) as the tree takes them, read when a search starts.
    A first factor outside (0, 2], a raise below 1 or not finite, a cut outside (0, 1) or a run that is not a
    positive integer raises :class:`~mlsynth.exceptions.MlsynthConfigError` naming the constant: the steps would not
    move, would move away from the bound, or would not respond to it."""
    start, rise, cut, run = STEP_START, STEP_RAISE, STEP_CUT, RED_RUN

    def real(x):
        return not isinstance(x, (bool, np.bool_)) and isinstance(x, (int, float, np.integer, np.floating))

    if not (real(start) and 0.0 < start <= 2.0):
        raise MlsynthConfigError(f"vtree.STEP_START must be in (0, 2]; got {start!r}.")
    if not (real(rise) and np.isfinite(rise) and rise >= 1.0):
        raise MlsynthConfigError(f"vtree.STEP_RAISE must be finite and at least 1; got {rise!r}.")
    if not (real(cut) and 0.0 < cut < 1.0):
        raise MlsynthConfigError(f"vtree.STEP_CUT must be in (0, 1); got {cut!r}.")
    if isinstance(run, (bool, np.bool_)) or not isinstance(run, (int, np.integer)) or run < 1:
        raise MlsynthConfigError(f"vtree.RED_RUN must be a positive integer; got {run!r}.")
    return float(start), float(rise), float(cut), int(run)


_U = 2.0 ** -53
_ETA = 2.0 ** -1074


@njit(cache=_CACHE)
def _gam(m):  # pragma: no cover - compiled; checked through _bound_low
    """gamma_m = m u / (1 - m u), inflated past its own rounding (:func:`.cover._gamma`)."""
    return m * _U / (1.0 - m * _U) * (1.0 + 4.0 * _U)


def _words(n: int) -> int:
    """The 64-bit words that hold n units' bits."""
    return max(1, -(-int(n) // 64))


def _mask_of(units, words: int) -> np.ndarray:
    """The bit mask of ``units`` in ``words`` 64-bit words."""
    out = np.zeros(words, dtype=np.uint64)
    for u in np.asarray(units, dtype=np.int64):
        out[u >> 6] |= np.uint64(1) << np.uint64(u & 63)
    return out


@njit(cache=_CACHE)
def _group_masks_kernel(members, words):  # pragma: no cover - compiled; checked through _group_masks
    """``((C, words) bit masks, bad)`` in one pass over ``members``: a negative entry is padding, and ``bad`` is the
    first unit at or past ``64 * words`` (which is not written), -1 when there is none."""
    C, M = members.shape
    out = np.zeros((C, words), dtype=np.uint64)
    limit = 64 * words
    bad = -1
    for i in range(C):
        for j in range(M):
            u = members[i, j]
            if u >= limit:
                if bad < 0:
                    bad = u
            elif u >= 0:
                out[i, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
    return out, bad


def _refuse_unit(unit: int, words: int):
    raise MlsynthDataError(f"unit {int(unit)} has no bit in {int(words)} words of 64: units must be below "
                           f"{64 * int(words)}.")


def _check_words(words) -> int:
    if isinstance(words, (bool, np.bool_)) or not isinstance(words, (int, np.integer)) or words < 1:
        raise MlsynthDataError(f"words must be a positive integer; got {words!r}.")
    return int(words)


def _group_masks_numpy(members: np.ndarray, words: int) -> np.ndarray:
    """:func:`_group_masks` with numpy's unbuffered ``bitwise_or.at``, the form used without numba."""
    words = _check_words(words)
    members = np.asarray(members)
    if members.size and members.max() >= 64 * words:
        _refuse_unit(members[members >= 64 * words].flat[0], words)
    out = np.zeros((members.shape[0], words), dtype=np.uint64)
    for w in range(members.shape[1]):
        col = members[:, w]
        ok = np.flatnonzero(col >= 0)
        u = col[ok].astype(np.int64)
        np.bitwise_or.at(out, (ok, u >> 6), np.left_shift(np.uint64(1), (u & 63).astype(np.uint64)))
    return out


def _group_masks(members: np.ndarray, words: int) -> np.ndarray:
    """``(C, words)`` bit masks of the groups' units (rows of ``members``, padded with -1): bit ``u & 63`` of word
    ``u >> 6`` is set for each unit u of a row.

    With numba the masks come from one compiled pass (:func:`_group_masks_kernel`); without it, from
    :func:`_group_masks_numpy`, because the loop run as Python is about 40 times slower than ``bitwise_or.at``
    (0.14 s against 3.5 ms on 50,000 groups). The two give the same masks, word for word. Every
    :func:`search` builds its groups' masks, so POPMUSIC builds them once per subproblem; single-threaded, the
    compiled pass takes 0.10 ms against 2.29 ms on 13,000 groups of 60 units, 0.42 against 6.49 ms on 69,000 of 75
    and 4.27 against 61.9 ms on 500,000 of 120. A unit at or past ``64 * words``, or ``words`` below 1, raises
    :class:`~mlsynth.exceptions.MlsynthDataError`."""
    if not _NUMBA:
        return _group_masks_numpy(members, words)
    words = _check_words(words)
    out, bad = _group_masks_kernel(np.ascontiguousarray(members, dtype=np.int64), words)
    if bad >= 0:
        _refuse_unit(bad, words)
    return out


@njit(cache=_CACHE)
def _has(m, u):  # pragma: no cover - compiled
    return (m[u >> 6] >> np.uint64(u & 63)) & np.uint64(1) != np.uint64(0)


@njit(cache=_CACHE)
def _padded(mem, n):  # pragma: no cover - compiled; tested directly
    """``mem`` with each padding entry (-1) replaced by ``n``, the dummy unit the volume step pads its groups with:
    its multiplier is held at zero, so a group's reduced cost subtracts zero for it, and residuals write its entry,
    which nothing reads."""
    C, W = mem.shape
    out = np.empty((C, W), dtype=np.int64)
    for j in range(C):
        for w in range(W):
            u = mem[j, w]
            out[j, w] = u if u >= 0 else n
    return out


@njit(cache=_CACHE)
def _units_left(uncm, n, ul):  # pragma: no cover - compiled; tested directly
    """Writes the units of the mask ``uncm`` below n to ``ul`` in increasing order; returns how many there are."""
    m = 0
    for u in range(n):
        if _has(uncm, u):
            ul[m] = u
            m += 1
    return m


@njit(cache=_CACHE)
def _price(memp, clo, opn, o0, no, pi, s, ul, m, kk, xt):  # pragma: no cover - compiled; tested directly
    """z(pi, s) over the open groups ``opn[o0:o0+no]`` and the box minimiser xt (1 where the reduced cost is
    negative), the members padded with the dummy unit (:func:`_padded`) and ``ul[:m]`` the units left."""
    z = s * kk
    for q in range(m):
        z += pi[ul[q]]
    W = memp.shape[1]
    for i in range(no):
        j = opn[o0 + i]
        rc = clo[j] - s
        for w in range(W):
            rc -= pi[memp[j, w]]
        if rc < 0.0:
            z += rc
            xt[i] = 1.0
        else:
            xt[i] = 0.0
    return z


@njit(cache=_CACHE)
def _resid(memp, opn, o0, sup, ns, x, ul, m, kk, r):  # pragma: no cover - compiled; tested directly
    """r = 1 - A x on the units left, x zero outside the positions ``sup[:ns]``, which are in increasing order;
    returns kk - sum(x). The other units' entries are left as they are."""
    for q in range(m):
        r[ul[q]] = 1.0
    tot = 0.0
    W = memp.shape[1]
    for q in range(ns):
        i = sup[q]
        xi = x[i]
        if xi != 0.0:
            tot += xi
            j = opn[o0 + i]
            for w in range(W):
                r[memp[j, w]] -= xi
    return kk - tot


@njit(cache=_CACHE)
def _merge_new(sup, ns, newp, nn):  # pragma: no cover - compiled; tested directly
    """Merges the increasing positions ``newp[:nn]``, none of them in ``sup[:ns]``, into the increasing support
    ``sup[:ns]``; returns its new length."""
    a1, b1, k1 = ns - 1, nn - 1, ns + nn - 1
    while b1 >= 0:
        if a1 >= 0 and sup[a1] > newp[b1]:
            sup[k1] = sup[a1]
            a1 -= 1
        else:
            sup[k1] = newp[b1]
            b1 -= 1
        k1 -= 1
    return ns + nn


@njit(cache=_CACHE)
def _price_full(memp, clo, opn, o0, no, pi, s, ul, m, kk, xt, r, act, actj, delta, pf, ins, newp):  # pragma: no cover
    """:func:`_price` and :func:`_resid` of its minimiser in one pass over every open group: returns
    ``(z, kk - sum xt, count, cmax, pimax, new)``, with ``r = 1 - A xt`` on the units left, in ``act[:count]`` in
    order the positions of the groups whose reduced cost is below ``delta`` and in ``actj[:count]`` their rows, the
    point priced at copied into ``pf`` on the units left, and the largest cost and multiplier magnitudes, which the
    rounding margin of :func:`_may_skip` reads. The positions the minimiser takes that ``ins`` does not mark are
    marked and listed in ``newp[:new]``, in increasing order."""
    z = s * kk
    pimax = 0.0
    for q in range(m):
        u = ul[q]
        pf[u] = pi[u]
        pimax = max(pimax, abs(pi[u]))
        z += pi[u]
        r[u] = 1.0
    W = memp.shape[1]
    tot = 0.0
    na = 0
    nn = 0
    cmax = 0.0
    for i in range(no):
        j = opn[o0 + i]
        cmax = max(cmax, abs(clo[j]))
        rc = clo[j] - s
        for w in range(W):
            rc -= pi[memp[j, w]]
        if rc < delta:
            act[na] = i
            actj[na] = j
            na += 1
        if rc < 0.0:
            z += rc
            xt[i] = 1.0
            tot += 1.0
            for w in range(W):
                r[memp[j, w]] -= 1.0
            if ins[i] == 0:
                newp[nn] = i
                nn += 1
                ins[i] = 1
        else:
            xt[i] = 0.0
    return z, kk - tot, na, cmax, pimax, nn


@njit(cache=_CACHE)
def _price_act(memp, clo, na, pi, s, ul, m, kk, xt, r, act, actj, ins, newp):  # pragma: no cover - compiled
    """:func:`_price_full` over the groups at positions ``act[:na]`` (rows ``actj[:na]``) only, the others' entries
    of ``xt`` left as they are: ``(z, kk - sum xt, new)``, ``r``, and the new positions in ``newp[:new]``."""
    z = s * kk
    for q in range(m):
        u = ul[q]
        z += pi[u]
        r[u] = 1.0
    W = memp.shape[1]
    tot = 0.0
    nn = 0
    for q in range(na):
        i = act[q]
        j = actj[q]
        rc = clo[j] - s
        for w in range(W):
            rc -= pi[memp[j, w]]
        if rc < 0.0:
            z += rc
            xt[i] = 1.0
            tot += 1.0
            for w in range(W):
                r[memp[j, w]] -= 1.0
            if ins[i] == 0:
                newp[nn] = i
                nn += 1
                ins[i] = 1
        else:
            xt[i] = 0.0
    return z, kk - tot, nn


@njit(cache=_CACHE)
def _may_skip(W, mf, ms, delta, cmax, pfmax, sf, ptmax, st):  # pragma: no cover - compiled; tested directly
    """Whether a group of at most ``W`` units whose computed reduced cost at (pf, sf) is at least ``delta`` has a
    computed reduced cost of at least zero at (pt, st), given ``mf = max |pt - pf|``, ``ms = |st - sf|``, the
    largest cost magnitude ``cmax`` and the largest multiplier magnitudes ``pfmax`` and ``ptmax``. Each reduced cost
    is a sum of at most W + 2 terms, so its computed value is within gamma_{W+2} of its terms' magnitudes of the
    exact one; the exact one moves by at most ``W mf + ms``."""
    g = _gam(W + 2)
    err = g * (cmax + sf + W * pfmax) + g * (cmax + st + W * ptmax)
    return W * mf + ms + err + _ETA < delta


@njit(cache=_CACHE)
def _volume(memp, clo, opn, o0, no, ul, m, n, kk, pi0, s0, target, T,  # pragma: no cover - compiled
            pib, xt, xbar, v, vn, r0, r1, pit, act, actj, pf, kappa, sup, ins, newp, lam0, green, red, nred):
    """The volume algorithm over the open groups from (pi0, s0), at most T steps; the best multipliers go to pib.
    Returns (sigma, steps, groups priced). Stops once the bound reaches ``target``; an infinite target is replaced
    by the paper's moving one. Pricing skips the groups that cannot be negative (module docstring); with ``kappa``
    0 it prices every group at every step, and the iterates are the same for every ``kappa``. The step factor
    starts at ``lam0``, is multiplied by ``green`` (to at most 2) after a green step and by ``red`` after ``nred``
    red steps in a row while it is at least 0.0005 (:data:`STEP_START` and the constants after it).

    The members are padded with the dummy unit n (:func:`_padded`) and ``ul[:m]`` lists the units left in increasing
    order; the unit arrays have n + 1 entries, the dummy's last, and its multiplier is held at zero. The residual of
    the averaged primal and its update read only the support: the positions where ``xbar`` or ``xt`` has been
    nonzero during the call, kept in increasing order in ``sup``, marked in ``ins`` (all zero on entry and on
    return) and extended from the positions pricing takes for the first time (``newp``). Outside it both are exactly
    zero. The residual of the updated average is formed while the average is updated, into ``vn``, which the next
    step reads as ``v``; on return neither array holds a specified value.

    Every pass forms the same terms in the same order as the step with each pass written out over every open group
    and every unit, or adds terms that are exactly zero (the dummy's multiplier, a covered unit's), so the iterates
    are that step's, bit for bit: subtracting +0 leaves every number as it is, and adding +0 does too except that
    -0 + 0 is +0, which only the inner product a green step tests can meet, and it is only compared with zero. On the
    174-geo Trimmed Match data the support is 0.05% of the open groups at the depth the proof works at."""
    W = memp.shape[1]
    for u in range(n + 1):
        pib[u] = 0.0
    for q in range(m):
        pib[ul[q]] = pi0[ul[q]]
    sb = s0 if kk > 0 else 0.0
    zb = _price(memp, clo, opn, o0, no, pib, sb, ul, m, kk, xt)
    priced = no
    fixed_target = np.isfinite(target)
    if fixed_target and zb >= target:
        return sb, 0, priced
    tg = target if fixed_target else zb + 0.05 * abs(zb) + 1e-12
    ns = 0
    for i in range(no):
        xbar[i] = xt[i]
        if xt[i] != 0.0:
            sup[ns] = i
            ns += 1
            ins[i] = 1
    for u in range(n + 1):
        pf[u] = pib[u]
        r0[u] = pib[u]             # the previous trial point, for the step's move
        pit[u] = 0.0
        r1[u] = 0.0
        v[u] = 0.0
        vn[u] = 0.0
    lam, uu, reds = lam0, 0.1, 0
    z_check = zb
    steps = 0
    delta = 0.0                    # no pass yet: the first trial point gets one
    sf, pfmax, cmax = 0.0, 0.0, 0.0
    na = 0
    sprev = sb
    vs = _resid(memp, opn, o0, sup, ns, xbar, ul, m, kk, v)
    for t in range(1, T + 1):
        steps = t
        if kk <= 0 or (sb <= 0.0 and vs < 0.0):
            vs = 0.0
        norm = vs * vs
        for q in range(m):
            u = ul[q]
            norm += v[u] * v[u]
            vn[u] = 1.0            # the next residual starts from the unit rows' right-hand side
        if norm <= 0.0:
            break
        st = lam * (tg - zb) / norm
        mv, mf, ptmax = 0.0, 0.0, 0.0
        for q in range(m):
            u = ul[q]
            p = pib[u] + st * v[u]
            pit[u] = p
            mv = max(mv, abs(p - r0[u]))
            mf = max(mf, abs(p - pf[u]))
            ptmax = max(ptmax, abs(p))
            r0[u] = p
        sgt = max(sb + st * vs, 0.0) if kk > 0 else 0.0
        move = W * mv + abs(sgt - sprev)
        sprev = sgt
        if _may_skip(W, mf, abs(sgt - sf), delta, cmax, pfmax, sf, ptmax, sgt):
            zt, vt, nn = _price_act(memp, clo, na, pit, sgt, ul, m, kk, xt, r1, act, actj, ins, newp)
            priced += na
        else:
            delta = kappa * move
            zt, vt, na, cmax, pfmax, nn = _price_full(memp, clo, opn, o0, no, pit, sgt, ul, m, kk, xt, r1, act,
                                                      actj, delta, pf, ins, newp)
            priced += no
            sf = sgt
        ns = _merge_new(sup, ns, newp, nn)
        num, den, d = 0.0, 0.0, 0.0
        for q in range(m):
            u = ul[q]
            dd = r1[u] - v[u]
            num -= v[u] * dd
            den += dd * dd
            d += v[u] * r1[u]
        a = num / den if den > 0.0 else uu
        a = min(max(a, uu / 10.0), uu)
        tot = 0.0
        for q in range(ns):
            i = sup[q]
            xi = a * xt[i] + (1.0 - a) * xbar[i]
            xbar[i] = xi
            if xi != 0.0:
                tot += xi
                j = opn[o0 + i]
                for w in range(W):
                    vn[memp[j, w]] -= xi
        if zt > zb:
            if d >= 0.0:
                lam = min(lam * green, 2.0)
            for q in range(m):
                u = ul[q]
                pib[u] = pit[u]
            sb, zb, reds = sgt, zt, 0
            if not fixed_target and zb > 0.95 * tg:
                tg = zb + 0.05 * abs(zb) + 1e-12
        else:
            reds += 1
            if reds >= nred and lam >= 0.0005:
                lam *= red
                reds = 0
        if t % 100 == 0:
            if zb < z_check + 0.01 * abs(z_check):
                uu = max(uu / 2.0, 1e-5)
            z_check = zb
        if fixed_target and zb >= target:
            break
        v, vn = vn, v
        vs = kk - tot
    for q in range(ns):
        ins[sup[q]] = 0
    return sb, steps, priced


@njit(cache=_CACHE)
def _bound_low(mem, clo, opn, no, pi, s, uncm, n, kk, rcl):  # pragma: no cover - compiled; tested directly
    """A lower bound on L(pi, s) over the groups ``opn[:no]`` in exact arithmetic, and in ``rcl`` the lower end of
    each group's reduced cost."""
    return _bound_at(mem, clo, opn, 0, no, pi, s, uncm, n, kk, rcl)


@njit(cache=_CACHE)
def _bound_at(mem, clo, opn, o0, no, pi, s, uncm, n, kk, rcl):  # pragma: no cover - compiled
    W = mem.shape[1]
    gw = _gam(W + 6)
    s1, a1 = 0.0, 0.0
    for u in range(n):
        if _has(uncm, u):
            s1 += pi[u]
            a1 += abs(pi[u])
    s2, a2 = 0.0, 0.0
    for i in range(no):
        j = opn[o0 + i]
        rc = clo[j] - s
        ab = abs(clo[j]) + s
        for w in range(W):
            u = mem[j, w]
            if u >= 0:
                rc -= pi[u]
                ab += abs(pi[u])
        lo = rc - (gw * ab + _ETA)
        rcl[i] = lo
        if lo < 0.0:
            s2 += lo
            a2 -= lo
    sk = s * kk
    L = s1 + sk + s2
    slack = _gam(n + no + 6) * (a1 + abs(sk) + a2) + _gam(4) * abs(L) + _ETA
    return L - slack


@njit(cache=_CACHE)
def _low(x, ax, m):  # pragma: no cover - compiled
    """A lower bound on a sum of m terms computed as x, with ax the sum of their magnitudes."""
    return x - (_gam(m + 2) * ax + _gam(2) * abs(x) + _ETA)


@njit(cache=_CACHE)
def _up(x, ax, m):  # pragma: no cover - compiled; tested directly
    """An upper bound on a sum of m terms computed as x, with ax the sum of their magnitudes."""
    return x + (_gam(m + 2) * ax + _gam(2) * abs(x) + _ETA)


@njit(cache=_CACHE)
def _budget_low(base, r, m):  # pragma: no cover - compiled; tested directly
    """A lower bound on ``base`` plus the exact sum of the m non-negative terms that summed left to right to r."""
    return _low(base + r, abs(base) + r, m + 1)


@njit(cache=_CACHE)
def _budget_cut(tgt, base, r, m):  # pragma: no cover - compiled; tested directly
    """A double at or above tgt - base - s, with s the exact sum of the m non-negative terms that summed left to right
    to r: a further term at or above it brings ``base``, the m terms and itself to ``tgt`` or past it, exactly."""
    s = _low(r, r, m)
    return _up(tgt - base - s, abs(tgt) + abs(base) + abs(s), 3)


@njit(cache=_CACHE)
def _hash(key, dd):  # pragma: no cover - compiled; checked through _slot
    """A 64-bit hash of a covered set's words and a depth: a multiply and xor-shift mix after each word."""
    h = np.uint64(dd) * np.uint64(0x9E3779B97F4A7C15)
    for w in range(key.size):
        h ^= key[w]
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
    return h


@njit(cache=_CACHE)
def _probe(tkey, tdep, key, dd, i):  # pragma: no cover - compiled; tested directly
    """The first slot from slot i on, wrapping around the table, that holds the set ``key`` at depth ``dd`` or is
    free (depth 0). The table always has a free slot, so the probe ends."""
    mask = tdep.size - 1
    while True:
        if tdep[i] == 0:
            return i
        if tdep[i] == dd:
            same = True
            for w in range(key.size):
                if tkey[i, w] != key[w]:
                    same = False
                    break
            if same:
                return i
        i = (i + 1) & mask


@njit(cache=_CACHE)
def _slot(tkey, tdep, key, dd):  # pragma: no cover - compiled; tested directly
    """The slot of the set ``key`` at depth ``dd``: where the table holds it, or the free slot it goes to."""
    return _probe(tkey, tdep, key, dd, np.int64(_hash(key, dd) & np.uint64(tdep.size - 1)))


@njit(cache=_CACHE)
def _grow(tkey, tdep, tval):  # pragma: no cover - compiled; tested directly
    """The table on twice as many slots, every set it holds at its slot there with its bound."""
    size = 2 * tdep.size
    W = tkey.shape[1]
    nk = np.zeros((size, W), dtype=np.uint64)
    nd = np.zeros(size, dtype=np.int64)
    nv = np.zeros(size)
    for i in range(tdep.size):
        if tdep[i] != 0:
            s = _slot(nk, nd, tkey[i], tdep[i])
            for w in range(W):
                nk[s, w] = tkey[i, w]
            nd[s] = tdep[i]
            nv[s] = tval[i]
    return nk, nd, nv


# Exchange dominance (module docstring). The kernels are here, not in :mod:`.exchange`, which wraps them, because
# the tree calls them while it runs: numba keys a function's cached code on the file that defines it, so a kernel the
# tree called from another file could be served stale after that file changed, and the tree with it.

_XM = np.uint64(0x9E3779B97F4A7C15)
_XSEED = np.uint64(0x632BE59BD9B4E019)

#: Pairs of one bucket of the flags (:func:`_xflag`): the bucket's rows and its table, twice as many slots as rows,
#: each slot a key's words and a bound, stay in cache.
_XBUCKET = 4096


@njit(cache=_CACHE)
def _xwork(x):  # pragma: no cover - compiled; tested directly
    """The work count at or above ``x``: 0 from x at or below 0, at most the largest count the kernel holds."""
    if not x < 9.0e18:
        return np.int64(_WORK_NONE)
    if x <= 0.0:
        return np.int64(0)
    return np.int64(np.ceil(x))


@njit(cache=_CACHE)
def _xcut(tgt, base):  # pragma: no cover - compiled; checked through _exchange_cut
    """A double at or above ``tgt - base``: two groups whose positive reduced costs sum to it or more put every
    design through them at ``tgt`` or past it (module docstring, Path budget), so the flags need no pair beyond it.
    +inf when ``tgt`` is +inf or ``base`` -inf, -inf when ``tgt`` is -inf."""
    if tgt == np.inf or base == -np.inf:
        return np.inf
    if tgt == -np.inf:
        return -np.inf
    return (tgt - base) + 4.0 * _U * (abs(tgt) + abs(base)) + _ETA


@njit(cache=_CACHE)
def _xlowest(mem):  # pragma: no cover - compiled; checked through exchange.lowest_units
    """Each group's lowest unit, from members padded with -1 (-1 for a group with no unit)."""
    C, W = mem.shape
    out = np.empty(C, dtype=np.int64)
    for j in range(C):
        lo = -1
        for w in range(W):
            u = mem[j, w]
            if u >= 0 and (lo < 0 or u < lo):
                lo = u
        out[j] = lo
    return out


@njit(cache=_CACHE)
def _xorder(r):  # pragma: no cover - compiled; tested directly
    """The stable ascending order of ``r`` (no NaN), signed zeros equal: numpy's ``argsort(kind="stable")``. A
    least-significant-digit radix sort of the doubles' bits, 8 bits a pass: adding +0.0 makes -0.0 +0.0, flipping a
    negative's bits and setting a positive's sign bit makes the unsigned order the numeric one, the eight passes'
    counts are taken in one read, and a pass whose digit every key shares is skipped, since it would only copy the
    order. Each pass moves the keys with the order, so it reads them in sequence. On the bench arms' reduced costs it
    took 0.2 to 0.5 of the time of numba's merge sort, which takes K log K steps."""
    K = r.size
    top = np.uint64(1) << np.uint64(63)
    bits = (r + 0.0).view(np.uint64)
    key = np.empty(K, np.uint64)
    cnt = np.zeros((8, 257), np.int64)
    for i in range(K):
        b = bits[i]
        k = ~b if b & top else b | top
        key[i] = k
        for d in range(8):
            cnt[d, np.int64((k >> np.uint64(8 * d)) & np.uint64(255)) + 1] += 1
    idx = np.arange(K)
    k2 = np.empty(K, np.uint64)
    i2 = np.empty(K, np.int64)
    for d in range(8):
        if K == 0 or cnt[d, 1:].max() == K:
            continue
        for v in range(256):
            cnt[d, v + 1] += cnt[d, v]
        sh = np.uint64(8 * d)
        for i in range(K):
            v = np.int64((key[i] >> sh) & np.uint64(255))
            q = cnt[d, v]
            cnt[d, v] += 1
            k2[q] = key[i]
            i2[q] = idx[i]
        key, k2 = k2, key
        idx, i2 = i2, idx
    return idx


@njit(cache=_CACHE)
def _xhash1(k):  # pragma: no cover - compiled; checked through exchange.partners
    """A hash of a one-word mask."""
    h = _XSEED ^ k
    h = (h ^ (h >> np.uint64(31))) * _XM
    return h ^ (h >> np.uint64(29))


@njit(cache=_CACHE)
def _xhashw(rec, p, W):  # pragma: no cover - compiled; checked through exchange.partners
    """A hash of the first W words of row p of ``rec``."""
    h = _XSEED
    for w in range(W):
        h ^= rec[p, w]
        h = (h ^ (h >> np.uint64(31))) * _XM
    return h ^ (h >> np.uint64(29))


@njit(cache=_CACHE)
def _xbyu(rcp, lowu, n):  # pragma: no cover - compiled; checked through exchange.partners
    """The groups by lowest unit, each unit's in ascending reduced cost: ``(start, groups)``, unit u's
    ``groups[start[u]:start[u + 1]]``."""
    K = rcp.size
    order = _xorder(rcp)
    cntu = np.zeros(n + 1, np.int64)
    for i in range(K):
        cntu[lowu[i] + 1] += 1
    for u in range(n):
        cntu[u + 1] += cntu[u]
    byu = np.empty(K, np.int64)
    fill = cntu[:-1].copy()
    for t in range(K):
        i = order[t]
        byu[fill[lowu[i]]] = i
        fill[lowu[i]] += 1
    return cntu, byu


@njit(cache=_CACHE)
def _xreach(Br, nb, lim):  # pragma: no cover - compiled; checked through exchange.partners
    """The first e of the ascending ``Br[:nb]`` whose entries are all below ``lim`` (all of them when ``lim`` is
    NaN, as a scan that stops at the first entry at or above it)."""
    lo, hi = 0, nb
    while lo < hi:
        mid = (lo + hi) >> 1
        if not Br[mid] >= lim:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=_CACHE)
def _xflag(gm, rcp, clo, cup, lowu, n, cut):  # pragma: no cover - compiled; checked through exchange.partners
    """The in-budget pairs, their unions and the flagged pairs (:mod:`.exchange`, Flags): ``(pairs, unions,
    flagged, first groups, second groups)``, from :func:`_xflag1` for masks of one word and :func:`_xflagw` for
    more, with buckets of ``_XBUCKET`` pairs."""
    if gm.shape[1] == 1:
        return _xflag1(gm, rcp, clo, cup, lowu, n, cut, _XBUCKET)
    return _xflagw(gm, rcp, clo, cup, lowu, n, cut, _XBUCKET)


@njit(cache=_CACHE)
def _xflag1(gm, rcp, clo, cup, lowu, n, cut, bucket):  # pragma: no cover - compiled; checked through _xflag
    """:func:`_xflag` for masks of one word, with buckets of ``bucket`` pairs (:mod:`.exchange`, Flags). The groups
    are taken one lowest unit at a time, from the highest down, each paired with the groups whose lowest unit is
    above, held in ascending order of reduced cost as one array per field (masks, groups, reduced and upper and
    lower costs), so the scan reads them in sequence and ends at the cut found by bisection. Each pair is written as
    one row of four words, union, groups, upper and lower bound of the summed costs, whether it is disjoint or not,
    and kept by moving past it only when it is, so the scan does not branch on the test. A unit's rows are moved to
    buckets by the top bits of their union's hash, each bucket's unions found in a table of twice its rows, emptied
    by zeroing (a union is never zero), and the flagged pairs written the same way, kept when beaten."""
    K = gm.shape[0]
    cntu, byu = _xbyu(rcp, lowu, n)
    Bi = np.empty(K, np.uint64)
    Br = np.empty(K)
    Bg = np.empty(K, np.uint64)
    Bu = np.empty(K)
    Bl = np.empty(K)
    Ti = np.empty(K, np.uint64)
    Tr = np.empty(K)
    Tg = np.empty(K, np.uint64)
    Tu = np.empty(K)
    Tl = np.empty(K)
    nb = 0
    cap = 1024
    rec = np.empty((cap, 4), np.uint64)        # a unit's pairs: union, i | j << 32, upper, lower (as doubles)
    srec = np.empty((cap, 4), np.uint64)       # the same, by bucket
    tk = np.zeros(2, np.uint64)
    tv = np.empty(2)
    slot = np.empty(2, np.int64)
    di = np.empty(1024, np.int32)
    dj = np.empty(1024, np.int32)
    nd = 0
    pairs = 0
    unions = 0
    m32 = np.uint64(0xFFFFFFFF)
    for u in range(n - 1, -1, -1):
        a0, a1 = cntu[u], cntu[u + 1]
        if a1 > a0 and nb > 0:
            npair = 0
            for ai in range(a0, a1):
                i = byu[ai]
                e = _xreach(Br, nb, cut - rcp[i])
                if npair + e > cap:
                    cap = max(2 * cap, npair + e)
                    x = np.empty((cap, 4), np.uint64)
                    x[:npair] = rec[:npair]
                    rec = x
                    srec = np.empty((cap, 4), np.uint64)
                recf = rec.view(np.float64)
                gi = gm[i, 0]
                ci = cup[i]
                li = clo[i]
                aci = abs(ci)
                ali = abs(li)
                iu = np.uint64(i)
                for bt in range(e):
                    g = Bg[bt]
                    cj = Bu[bt]
                    lj = Bl[bt]
                    rec[npair, 0] = gi | g
                    rec[npair, 1] = iu | (Bi[bt] << np.uint64(32))
                    recf[npair, 2] = _up(ci + cj, aci + abs(cj), 2)
                    recf[npair, 3] = _low(li + lj, ali + abs(lj), 2)
                    npair += np.int64((gi & g) == np.uint64(0))
            pairs += npair
            if npair > 0:
                bits = 0
                while (npair >> bits) > bucket:
                    bits += 1
                nbk = 1 << bits
                start = np.zeros(nbk + 1, np.int64)
                if bits > 0:                   # buckets by the top bits of the union's hash
                    sh = np.uint64(64 - bits)
                    for p in range(npair):
                        start[np.int64(_xhash1(rec[p, 0]) >> sh) + 1] += 1
                    for b in range(nbk):
                        start[b + 1] += start[b]
                    pos = start[:-1].copy()
                    for p in range(npair):
                        bk = np.int64(_xhash1(rec[p, 0]) >> sh)
                        q = pos[bk]
                        pos[bk] += 1
                        for c in range(4):
                            srec[q, c] = rec[p, c]
                    R = srec
                else:
                    start[1] = npair
                    R = rec
                Rf = R.view(np.float64)
                if nd + npair > di.size:
                    dn = max(2 * di.size, nd + npair)
                    y1 = np.empty(dn, np.int32)
                    y1[:nd] = di[:nd]
                    di = y1
                    y2 = np.empty(dn, np.int32)
                    y2[:nd] = dj[:nd]
                    dj = y2
                for b in range(nbk):
                    s0, s1 = start[b], start[b + 1]
                    cnt = s1 - s0
                    if cnt == 0:
                        continue
                    need = 2
                    while need < 2 * cnt:
                        need *= 2
                    if need > tk.size:
                        tk = np.zeros(need, np.uint64)
                        tv = np.empty(need)
                    else:
                        tk[:need] = 0
                    if slot.size < cnt:
                        slot = np.empty(2 * cnt, np.int64)
                    msk = np.uint64(need - 1)
                    for p in range(s0, s1):   # each union's least upper bound over its pairs
                        kk = R[p, 0]
                        s = np.int64(_xhash1(kk) & msk)
                        while tk[s] != np.uint64(0) and tk[s] != kk:
                            s = np.int64((np.uint64(s) + np.uint64(1)) & msk)
                        up = Rf[p, 2]
                        if tk[s] == np.uint64(0):
                            tk[s] = kk
                            tv[s] = up
                            unions += 1
                        elif up < tv[s]:
                            tv[s] = up
                        slot[p - s0] = s
                    for p in range(s0, s1):   # a pair whose lower bound is above it is beaten
                        ij = R[p, 1]
                        di[nd] = np.int32(ij & m32)
                        dj[nd] = np.int32(ij >> np.uint64(32))
                        nd += np.int64(tv[slot[p - s0]] < Rf[p, 3])
        if a1 > a0:                            # this unit's groups join B, merged in ascending reduced cost
            x0 = 0
            y = a0
            t = 0
            while x0 < nb or y < a1:
                if y >= a1 or (x0 < nb and Br[x0] <= rcp[byu[y]]):
                    Ti[t] = Bi[x0]
                    Tr[t] = Br[x0]
                    Tg[t] = Bg[x0]
                    Tu[t] = Bu[x0]
                    Tl[t] = Bl[x0]
                    x0 += 1
                else:
                    g2 = byu[y]
                    Ti[t] = np.uint64(g2)
                    Tr[t] = rcp[g2]
                    Tg[t] = gm[g2, 0]
                    Tu[t] = cup[g2]
                    Tl[t] = clo[g2]
                    y += 1
                t += 1
            nb = t
            Bi, Ti = Ti, Bi
            Br, Tr = Tr, Br
            Bg, Tg = Tg, Bg
            Bu, Tu = Tu, Bu
            Bl, Tl = Tl, Bl
    return pairs, unions, nd, di[:nd].copy(), dj[:nd].copy()


@njit(cache=_CACHE)
def _xflagw(gm, rcp, clo, cup, lowu, n, cut, bucket):  # pragma: no cover - compiled; checked through _xflag
    """:func:`_xflag1` for masks of any width W: the masks held as rows of W words, a pair's row the W words of its
    union then its groups, upper and lower bound, and a table slot empty when all its words are zero."""
    K, W = gm.shape
    RW = W + 3
    cntu, byu = _xbyu(rcp, lowu, n)
    Bi = np.empty(K, np.uint64)
    Br = np.empty(K)
    Bg = np.empty((K, W), np.uint64)
    Bu = np.empty(K)
    Bl = np.empty(K)
    Ti = np.empty(K, np.uint64)
    Tr = np.empty(K)
    Tg = np.empty((K, W), np.uint64)
    Tu = np.empty(K)
    Tl = np.empty(K)
    nb = 0
    cap = 1024
    rec = np.empty((cap, RW), np.uint64)
    srec = np.empty((cap, RW), np.uint64)
    tk = np.zeros((2, W), np.uint64)
    tv = np.empty(2)
    slot = np.empty(2, np.int64)
    di = np.empty(1024, np.int32)
    dj = np.empty(1024, np.int32)
    nd = 0
    pairs = 0
    unions = 0
    m32 = np.uint64(0xFFFFFFFF)
    for u in range(n - 1, -1, -1):
        a0, a1 = cntu[u], cntu[u + 1]
        if a1 > a0 and nb > 0:
            npair = 0
            for ai in range(a0, a1):
                i = byu[ai]
                e = _xreach(Br, nb, cut - rcp[i])
                if npair + e > cap:
                    cap = max(2 * cap, npair + e)
                    x = np.empty((cap, RW), np.uint64)
                    x[:npair] = rec[:npair]
                    rec = x
                    srec = np.empty((cap, RW), np.uint64)
                recf = rec.view(np.float64)
                ci = cup[i]
                li = clo[i]
                aci = abs(ci)
                ali = abs(li)
                iu = np.uint64(i)
                for bt in range(e):
                    cj = Bu[bt]
                    lj = Bl[bt]
                    clash = np.uint64(0)
                    for w in range(W):
                        g = Bg[bt, w]
                        rec[npair, w] = gm[i, w] | g
                        clash |= gm[i, w] & g
                    rec[npair, W] = iu | (Bi[bt] << np.uint64(32))
                    recf[npair, W + 1] = _up(ci + cj, aci + abs(cj), 2)
                    recf[npair, W + 2] = _low(li + lj, ali + abs(lj), 2)
                    npair += np.int64(clash == np.uint64(0))
            pairs += npair
            if npair > 0:
                bits = 0
                while (npair >> bits) > bucket:
                    bits += 1
                nbk = 1 << bits
                start = np.zeros(nbk + 1, np.int64)
                if bits > 0:
                    sh = np.uint64(64 - bits)
                    for p in range(npair):
                        start[np.int64(_xhashw(rec, p, W) >> sh) + 1] += 1
                    for b in range(nbk):
                        start[b + 1] += start[b]
                    pos = start[:-1].copy()
                    for p in range(npair):
                        bk = np.int64(_xhashw(rec, p, W) >> sh)
                        q = pos[bk]
                        pos[bk] += 1
                        for c in range(RW):
                            srec[q, c] = rec[p, c]
                    R = srec
                else:
                    start[1] = npair
                    R = rec
                Rf = R.view(np.float64)
                if nd + npair > di.size:
                    dn = max(2 * di.size, nd + npair)
                    y1 = np.empty(dn, np.int32)
                    y1[:nd] = di[:nd]
                    di = y1
                    y2 = np.empty(dn, np.int32)
                    y2[:nd] = dj[:nd]
                    dj = y2
                for b in range(nbk):
                    s0, s1 = start[b], start[b + 1]
                    cnt = s1 - s0
                    if cnt == 0:
                        continue
                    need = 2
                    while need < 2 * cnt:
                        need *= 2
                    if need > tv.size:
                        tk = np.zeros((need, W), np.uint64)
                        tv = np.empty(need)
                    else:
                        tk[:need] = 0
                    if slot.size < cnt:
                        slot = np.empty(2 * cnt, np.int64)
                    msk = np.uint64(need - 1)
                    for p in range(s0, s1):
                        s = np.int64(_xhashw(R, p, W) & msk)
                        while True:
                            empty = True
                            same = True
                            for w in range(W):
                                if tk[s, w] != np.uint64(0):
                                    empty = False
                                if tk[s, w] != R[p, w]:
                                    same = False
                            if empty or same:
                                break
                            s = np.int64((np.uint64(s) + np.uint64(1)) & msk)
                        up = Rf[p, W + 1]
                        if empty:
                            for w in range(W):
                                tk[s, w] = R[p, w]
                            tv[s] = up
                            unions += 1
                        elif up < tv[s]:
                            tv[s] = up
                        slot[p - s0] = s
                    for p in range(s0, s1):
                        ij = R[p, W]
                        di[nd] = np.int32(ij & m32)
                        dj[nd] = np.int32(ij >> np.uint64(32))
                        nd += np.int64(tv[slot[p - s0]] < Rf[p, W + 2])
        if a1 > a0:
            x0 = 0
            y = a0
            t = 0
            while x0 < nb or y < a1:
                if y >= a1 or (x0 < nb and Br[x0] <= rcp[byu[y]]):
                    Ti[t] = Bi[x0]
                    Tr[t] = Br[x0]
                    for w in range(W):
                        Tg[t, w] = Bg[x0, w]
                    Tu[t] = Bu[x0]
                    Tl[t] = Bl[x0]
                    x0 += 1
                else:
                    g2 = byu[y]
                    Ti[t] = np.uint64(g2)
                    Tr[t] = rcp[g2]
                    for w in range(W):
                        Tg[t, w] = gm[g2, w]
                    Tu[t] = cup[g2]
                    Tl[t] = clo[g2]
                    y += 1
                t += 1
            nb = t
            Bi, Ti = Ti, Bi
            Br, Tr = Tr, Br
            Bg, Tg = Tg, Bg
            Bu, Tu = Tu, Bu
            Bl, Tl = Tl, Bl
    return pairs, unions, nd, di[:nd].copy(), dj[:nd].copy()


@njit(cache=_CACHE)
def _xlists(K, di, dj):  # pragma: no cover - compiled; checked through exchange.partners
    """Each group's partners from the flagged pairs, each pair in both lists, in the order the pairs were flagged:
    ``(ptr, idx)``, group i's partners ``idx[ptr[i]:ptr[i + 1]]``. The tree marks a placed group's partners, so a
    list needs no order; sorting each was a quarter of the flags' time on the GeoLift arms."""
    ptr = np.zeros(K + 1, np.int64)
    for t in range(di.size):
        ptr[di[t] + 1] += 1
        ptr[dj[t] + 1] += 1
    for i in range(K):
        ptr[i + 1] += ptr[i]
    idx = np.empty(ptr[K], np.int32)
    fill = ptr[:-1].copy()
    for t in range(di.size):
        a, b2 = di[t], dj[t]
        idx[fill[a]] = b2
        fill[a] += 1
        idx[fill[b2]] = a
        fill[b2] += 1
    return ptr, idx


@njit(cache=_CACHE)
def _xmask_hash(m):  # pragma: no cover - compiled; checked through exchange.estimate
    """A hash of a mask's words."""
    h = _XSEED
    for w in range(m.size):
        h ^= m[w]
        h = (h ^ (h >> np.uint64(31))) * _XM
    return h ^ (h >> np.uint64(29))


@njit(cache=_CACHE)
def _xmask_table(gm):  # pragma: no cover - compiled; checked through exchange.estimate
    """An open-addressing table of the groups by mask: ``(slots, shift)``, each slot a group or -1."""
    K = gm.shape[0]
    size = 2
    bits = 1
    while size < 2 * K:
        size *= 2
        bits += 1
    tab = np.full(size, -1, np.int64)
    msk = np.uint64(size - 1)
    sh = np.uint64(64 - bits)
    for i in range(K):
        s = _xmask_hash(gm[i]) >> sh
        while tab[s] >= 0:
            s = (s + np.uint64(1)) & msk
        tab[s] = i
    return tab, sh


@njit(cache=_CACHE)
def _xfind(tab, sh, gm, want):  # pragma: no cover - compiled; checked through exchange.estimate
    """The group whose mask is ``want``, or -1."""
    W = want.size
    msk = np.uint64(tab.size - 1)
    s = _xmask_hash(want) >> sh
    while tab[s] >= 0:
        g = tab[s]
        same = True
        for w in range(W):
            if gm[g, w] != want[w]:
                same = False
                break
        if same:
            return g
        s = (s + np.uint64(1)) & msk
    return -1


@njit(cache=_CACHE)
def _xwithin(r, cut):  # pragma: no cover - compiled; tested directly
    """The pairs p < q of the ascending values ``r`` with ``r[q] < cut - r[p]``."""
    K = r.size
    q = K - 1
    tot = 0
    for p in range(K):
        while q > p and r[q] >= cut - r[p]:
            q -= 1
        if q <= p:
            break
        tot += q - p
    return tot


@njit(cache=_CACHE)
def _xdraw(gm, rcp, clo, cup, lowu, n, cut, S):  # pragma: no cover - compiled; checked through exchange.estimate
    """``(pairs within the cut, drawn, in budget, dominated, reduced costs ascending)`` over S pairs drawn evenly
    (:mod:`.exchange`, Estimate)."""
    K, W = gm.shape
    order = _xorder(rcp)
    if K < 2 or S <= 0:
        return np.int64(0), np.int64(0), np.int64(0), np.int64(0), rcp[order]
    r = rcp[order]
    pre = np.zeros(K + 1, np.int64)            # pre[p]: the pairs (p', q) with p' < p, p' < q, r[q] < cut - r[p']
    q = K - 1
    for p in range(K):
        while q > p and r[q] >= cut - r[p]:
            q -= 1
        pre[p + 1] = pre[p] + (q - p if q > p else 0)
    N = pre[K]
    S = min(S, N)
    if S == 0:
        return N, np.int64(0), np.int64(0), np.int64(0), r
    ustart = np.zeros(n + 1, np.int64)
    for i in range(K):
        ustart[lowu[i] + 1] += 1
    for u in range(n):
        ustart[u + 1] += ustart[u]
    byu = np.empty(K, np.int64)
    fill = ustart[:-1].copy()
    for i in range(K):
        byu[fill[lowu[i]]] = i
        fill[lowu[i]] += 1
    tab, sh = _xmask_table(gm)
    U = np.empty(W, np.uint64)
    rest = np.empty(W, np.uint64)
    took = 0
    dom = 0
    for s in range(S):
        t = np.int64((s + 0.5) * N / S)
        lo_, hi_ = 0, K                        # the p with pre[p] <= t < pre[p + 1]
        while hi_ - lo_ > 1:
            mid = (lo_ + hi_) // 2
            if pre[mid] <= t:
                lo_ = mid
            else:
                hi_ = mid
        p = lo_
        i, j = order[p], order[p + 1 + (t - pre[p])]
        clash = False
        for w in range(W):
            if gm[i, w] & gm[j, w] != np.uint64(0):
                clash = True
            U[w] = gm[i, w] | gm[j, w]
        if clash:
            continue
        own, other = (i, j) if lowu[i] < lowu[j] else (j, i)
        if not rcp[other] < cut - rcp[own]:   # in budget as the flags take it, from the lower lowest unit
            continue
        took += 1
        u0 = lowu[own]
        lo = _low(clo[i] + clo[j], abs(clo[i]) + abs(clo[j]), 2)
        for t2 in range(ustart[u0], ustart[u0 + 1]):
            g = byu[t2]
            if g == own:
                continue
            inside = True
            whole = True
            for w in range(W):
                if gm[g, w] & ~U[w] != np.uint64(0):
                    inside = False
                    break
                rest[w] = U[w] & ~gm[g, w]
                if rest[w] != np.uint64(0):
                    whole = False
            if not inside or whole:
                continue
            h = _xfind(tab, sh, gm, rest)
            if h < 0:
                continue
            if rcp[h] < cut - rcp[g] and _up(cup[g] + cup[h], abs(cup[g]) + abs(cup[h]), 2) < lo:
                dom += 1
                break
    return N, np.int64(S), np.int64(took), np.int64(dom), r


@njit(cache=_CACHE)
def _xplan(mem, gm, rcp, clo, cup, n, cut, xio, work, xrb):  # pragma: no cover - compiled; checked through search
    """The gate's estimate at the cut ``cut`` (:func:`_xcut`) and the work ``work``, over the groups' lowest units
    (:func:`_xlowest` of the members ``mem``): draws ``xio[X_DRAWS]`` pairs over the top level, records the work, the
    share and the top level's in-budget pairs in ``xio``, and returns whether the flags are to be made: a dominated
    pair drawn, the share at ``X_SHARE`` or above and the pairs at most ``X_PAIRS_MAX``. If so, ``xrb[k]`` (and its
    entry in ``xio``) is the work at which level k is due: ``X_RENT`` times its in-budget pairs, the pairs within its
    fraction of the cut times the share of drawn pairs in budget, and no earlier than ``work``."""
    L = xrb.size
    N, drawn, took, dom, r = _xdraw(gm, rcp, clo, cup, _xlowest(mem), n, xio[XIO_SIZE + L - 1] * cut,
                                    np.int64(xio[X_DRAWS]))
    xio[X_EST_AT] = work
    if took == 0:
        return False
    share = dom / took
    npairs = np.float64(N) * took / drawn
    xio[X_EST_SHARE] = share
    xio[X_EST_PAIRS] = npairs
    if dom == 0 or share < xio[X_SHARE] or npairs > xio[X_PAIRS_MAX]:
        return False
    for lv in range(L):
        nl = np.float64(_xwithin(r, xio[XIO_SIZE + lv] * cut)) * took / drawn
        xrb[lv] = max(work, _xwork(xio[X_RENT] * nl))
    _xskip(xrb)
    for lv in range(L):
        xio[XIO_SIZE + L + lv] = xrb[lv]
    return True


@njit(cache=_CACHE)
def _xskip(xrb):  # pragma: no cover - compiled; tested directly
    """The levels' dues ``xrb`` (non-decreasing, :func:`_xplan`) with each level that the next would replace before
    the work doubles folded into it: from the top down, a level whose next kept level is due below twice its own due
    takes that due, so the two are made together, as the higher (:func:`_xmake`). A level kept is in use until the
    work at least doubles; a level skipped would have served less, and would have cost its pairs' flags on top of
    the next level's. Compared as a difference, so a due at the largest count does not overflow."""
    for lv in range(xrb.size - 2, -1, -1):
        if xrb[lv + 1] - xrb[lv] < xrb[lv]:
            xrb[lv] = xrb[lv + 1]


@njit(cache=_CACHE)
def _xmake(mem, gm, rcp, clo, cup, n, cut, xio, xrb, lv, work, nodes):  # pragma: no cover - compiled
    """The flags of the highest level due at the work ``work`` from level ``lv`` on (``xrb``, :func:`_xplan`), over
    the pairs within its fraction of the cut ``cut`` and the groups' lowest units (:func:`_xlowest` of the members
    ``mem``): ``(the next level, partner pointers, partners)`` (:func:`_xlists`). Records the work, the nodes, the
    pairs flagged and the levels made in ``xio``."""
    L = xrb.size
    while lv + 1 < L and xrb[lv + 1] <= work:
        lv += 1
    _, _, nflag, di, dj = _xflag(gm, rcp, clo, cup, _xlowest(mem), n, xio[XIO_SIZE + lv] * cut)
    ptr, idx = _xlists(gm.shape[0], di, dj)
    xio[X_BUY_AT] = work
    xio[X_BUY_NODES] = nodes
    xio[X_FLAGGED] = nflag
    xio[X_LEVELS] = lv + 1
    return lv + 1, ptr, idx


@njit(cache=_CACHE)
def _xretro(d, chosen, buf, off, nopen, cbuf, coff, cpos, ncand, xptr, xidx, xmk):  # pragma: no cover - compiled
    """The tree's stack brought under flags made part way (:func:`_tree`): from depth 1 to ``d``, the open groups and
    the candidates left at each depth lose the partners of the groups placed above it (``chosen``), so each list
    holds what a list built with the flags would hold; and a path that holds a flagged pair ends the stack: the depth
    whose candidate completed the pair is the one the tree goes on from, the deeper ones dropped. Every design
    either drop removes holds a flagged pair (exchange dominance, module docstring). The lists are filtered in place,
    keeping their order; ``xmk`` is all zero on entry and on return.

    Returns (the depth to go on from, the list entries read)."""
    seen = 0
    top = d
    e = 1
    while e <= d:
        g = chosen[e - 1]
        if xmk[g] != 0:                        # g forms a flagged pair with a group above it: the path ends at g
            top = e - 1
            break
        for t in range(xptr[g], xptr[g + 1]):
            xmk[xidx[t]] = 1
        m = 0
        for i in range(nopen[e]):
            j = buf[off[e] + i]
            buf[off[e] + m] = j
            m += np.int64(xmk[j] == 0)
        seen += nopen[e]
        nopen[e] = m
        m = cpos[e]
        for i in range(cpos[e], ncand[e]):
            j = cbuf[coff[e] + i]
            cbuf[coff[e] + m] = j
            m += np.int64(xmk[j] == 0)
        seen += ncand[e] - cpos[e]
        ncand[e] = m
        e += 1
    for f in range(e - 1):                     # the marks set: the partners of the groups above the last depth read
        g = chosen[f]
        for t in range(xptr[g], xptr[g + 1]):
            xmk[xidx[t]] = 0
    return top, seen


@njit(cache=_CACHE, nogil=True)
def _tree(mem, gm, clo, cup, n, k, pi0, s0, best0, T,  # pragma: no cover - compiled; checked through search
          fix, node_limit, prog, every, kappa, rel, ab, tcap, tstart, work_limit, path, allow, lam0, green, red, nred,
          budget, rcp, Lr, xio, xptr, xidx, gate, gaddr):
    """Depth-first search with a volume bound at every node, pruned at the incumbent's gap target
    (:func:`.cover.gap_target` with ``rel`` and ``ab``), and a covered-set table of at most ``tcap`` sets from
    ``tstart`` slots, stopping before it places a node once ``node_limit`` nodes are placed or its work has reached
    ``work_limit`` group visits (the groups each bounded node's volume step prices and its bound pass reads, and the
    open groups scanned to build each child's list).

    ``path`` and ``allow`` make the tree a task of the round schedule (:func:`_rounds`); both empty, it is the whole
    tree. At depth d below ``len(path)`` the only group tried is ``path[d]``, when the node still holds it open, so
    the path's nodes are bounded, and their groups fixed out, as the whole tree bounds them. At the path's end the
    groups tried are those of ``allow`` still open (every candidate when ``allow`` is empty). The groups of
    ``allow`` were the candidates left at that node when the task was cut, so each holds the unit the node branched
    on then, and every cover below the node that the task stands for uses one of them. They are taken from the open
    groups, not from the candidates of the unit the node branches on now: under a lower incumbent the node fixes
    out more groups and the unit in the fewest of them can be another one, and filtering by that unit loses covers.
    The forced steps are replayed whatever the limit: ``node_limit`` counts the nodes placed at and below the
    path's end, and both limits are checked only there. ``lam0``, ``green``, ``red`` and ``nred`` are the volume
    step's rules for its step factor (:func:`_volume`, :func:`_step_rules`).

    With ``budget``, ``rcp`` holds each group's reduced cost at the root's multipliers, its positive part, and ``Lr``
    the base: every design through a path costs at least ``Lr`` plus the sum of ``rcp`` over the path's groups (the
    path budget of the module docstring). A group placed where that sum reaches the target is skipped before its
    child list is scanned, and a child list keeps only the groups that do not bring it there. Without it, ``rcp``
    and ``Lr`` are not read.

    With the budget, ``xptr`` and ``xidx`` are flagged pairs (exchange dominance, module docstring): group a's
    partners ``xidx[xptr[a]:xptr[a + 1]]``. A child list leaves out the partners of the group just placed, so no
    path holds a flagged pair. Both empty, there are none to start with, and the tree may make them itself: with
    ``xio`` holding draws (``X_DRAWS``), the first time the tree is about to place a node with its work at
    ``X_PROBE`` or past it, it draws its estimate at the target of the moment (:func:`_xplan`). When a dominated
    pair is drawn, the share reaches ``X_SHARE`` and the pairs estimated are at most ``X_PAIRS_MAX``, each level of
    the flags (the fractions of the cut that follow the first ``XIO_SIZE`` entries of ``xio``) is due at ``X_RENT``
    times the in-budget pairs estimated within its fraction, a level that the next would replace before the work
    doubles folded into it (:func:`_xskip`); and the first time the tree is about to place a node with its work at a
    level's due or past it, it makes the highest level due, at the target of that moment (:func:`_xmake`). The lists
    on its stack then lose the partners of the groups above them, and a path that holds a flagged pair is left
    (:func:`_xretro`, whose reads count as work); every child list it builds from then on leaves out partners. Both
    steps run outside the compiled tree, in the C function at the address ``gaddr`` (:func:`_gate_entry`), on the
    gate registered under the token ``gate`` and the tree's gate array (``XA_*``), which points it at the tree's
    stack; a ``gate`` of -1 has none, and the tree then makes no flags. The tree writes what it did into the outputs
    of ``xio`` (``X_EST_AT`` on). The table and everything else the tree holds carry on through both steps.

    Returns (status, best, design positions, nodes, lowest leaf lower bound, work, replayed, fdep, fpath, foff,
    fcand): ``nodes`` the nodes placed at and below the path's end and ``replayed`` those placed along it; and, when
    the tree stops at a limit, its frontier, the subtrees it has not searched, deepest first (the order the tree
    would have taken them in): entry q is the path ``fpath[q, :fdep[q]]`` and the candidates
    ``fcand[foff[q]:foff[q + 1]]`` left at its end. The frontier is empty when the tree ends. The status is 1 when
    a limit stopped the tree, 2 when its gate failed (:func:`_gate_entry` returned -1; the tree stops there), and 0
    otherwise."""
    C, W = mem.shape
    Wd = gm.shape[1]
    D = n // 2 + 2
    base = prog[P_TOTAL]
    nbase = prog[P_NODES]
    cap = max(4 * C, 1024)
    buf = np.empty(cap, dtype=np.int64)       # the open groups of every depth, depth d's from off[d]
    cbuf = np.empty(cap, dtype=np.int64)      # the branching candidates of every depth, depth d's from coff[d]
    off = np.zeros(D + 1, dtype=np.int64)
    coff = np.zeros(D + 1, dtype=np.int64)
    nopen = np.zeros(D + 1, dtype=np.int64)
    ncand = np.zeros(D + 1, dtype=np.int64)
    cpos = np.zeros(D + 1, dtype=np.int64)
    pis = np.zeros((D + 1, n))
    sig = np.zeros(D + 1)
    unc = np.zeros((D + 1, Wd), dtype=np.uint64)
    flo = np.zeros(D + 1)
    fab = np.zeros(D + 1)
    fup = np.zeros(D + 1)                     # the chosen groups' upper costs, summed as flo sums the lower
    fua = np.zeros(D + 1)
    chosen = np.empty(D + 1, dtype=np.int64)
    design = np.empty(D + 1, dtype=np.int64)
    dsize = 0
    memp = _padded(mem, n)                    # the members padded with the dummy unit n, for the volume step
    xt = np.empty(C)
    xbar = np.empty(C)
    rcl = np.empty(C)
    keyb = np.empty(C)
    v = np.empty(n + 1)                       # the volume step's unit arrays (_volume), the dummy unit's entry last
    vn = np.empty(n + 1)
    r0 = np.empty(n + 1)
    r1 = np.empty(n + 1)
    pit = np.empty(n + 1)
    pib = np.empty(n + 1)
    pf = np.empty(n + 1)
    pin = np.empty(n)
    ul = np.empty(n, dtype=np.int64)          # a node's units left, in increasing order
    cnt = np.zeros(n, dtype=np.int64)
    act = np.empty(C, dtype=np.int64)
    actj = np.empty(C, dtype=np.int64)
    sup = np.empty(C, dtype=np.int64)         # the volume step's support (_volume), its marks and its new entries
    ins = np.zeros(C, dtype=np.int8)
    newp = np.empty(C, dtype=np.int64)
    best = best0
    tgt = _gap_target(best, rel, ab)
    lowest = np.inf
    plen = path.size
    allowed = np.zeros(C, dtype=np.int8)
    for i in range(allow.size):
        allowed[allow[i]] = 1
    replayed = 0
    nodes = 0
    work = 0
    status = 0
    tmax = 2                                   # the table's most slots: at least twice the sets it holds
    while tmax < 2 * tcap:
        tmax *= 2
    ts = 2
    while ts < tstart and ts < tmax:
        ts *= 2
    tkey = np.zeros((ts, Wd), dtype=np.uint64)
    tdep = np.zeros(ts, dtype=np.int64)        # a slot's depth, 0 when free
    tval = np.zeros(ts)
    tn = 0
    kid = np.empty(Wd, dtype=np.uint64)
    rs = np.zeros(D + 1)                       # the path budget: rs[d] sums rcp over the groups above depth d
    xs = 3                                     # the exchange gate: 0 waits for the estimate, 1 for a level of the
    xnext = _WORK_NONE                         # flags, 3 goes no further; xnext the work of its next step
    xlv = 0                                    # the next level
    if budget and gate >= 0 and xio[X_DRAWS] > 0.0 and xptr.size == 0 and xio.size > XIO_SIZE:
        xs = 0
        xnext = _xwork(xio[X_PROBE])
    xmk = np.zeros(C if xptr.size > 0 or xs == 0 else 0, dtype=np.uint8)   # the partners of the group placed
    xa = np.zeros(XA_SIZE if xs == 0 else 0, dtype=np.int64)   # the gate array (XA_*), shared with _gate_entry:
    if xs == 0:                                                 # the stack's arrays that never move, set here
        xa[XA_STACK] = D + 1
        xa[XA_CHOSEN] = chosen.ctypes.data
        xa[XA_OFF] = off.ctypes.data
        xa[XA_NOPEN] = nopen.ctypes.data
        xa[XA_COFF] = coff.ctypes.data
        xa[XA_CPOS] = cpos.ctypes.data
        xa[XA_NCAND] = ncand.ctypes.data
        xa[XA_MARK] = xmk.ctypes.data
    for j in range(C):
        buf[j] = j
    nopen[0] = C
    for u in range(n):
        unc[0, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
    d = 0
    enter = True
    while True:
        if not enter:
            while d >= 0 and cpos[d] >= ncand[d]:
                d -= 1
            if d < 0:
                break
            if d >= plen and (nodes >= node_limit or work >= work_limit):
                status = 1
                break
            if work >= xnext:                  # the exchange gate (:func:`_gate_entry`): the estimate, then the flags
                xa[XA_STATE] = xs
                xa[XA_LEVEL] = xlv
                xa[XA_WORK] = work
                xa[XA_NODES] = nodes
                xa[XA_DEPTH] = d
                xa[XA_BUF] = buf.ctypes.data   # the two stacks the tree grows, where they are now
                xa[XA_NBUF] = buf.size
                xa[XA_CBUF] = cbuf.ctypes.data
                xa[XA_NCBUF] = cbuf.size
                gfn = _gate_fn(gaddr)
                r = gfn(gate, 0, _xcut(tgt, Lr), np.int64(xa.ctypes.data))
                if r == 1:                     # a level made and the stack filtered: room for its lists, copied in
                    xptr = np.zeros(xa[XA_NPTR], dtype=np.int64)
                    xidx = np.zeros(xa[XA_NIDX], dtype=np.int32)
                    xa[XA_PTR] = xptr.ctypes.data
                    xa[XA_IDX] = xidx.ctypes.data
                    r = gfn(gate, 1, 0.0, np.int64(xa.ctypes.data))
                if r < 0:                      # the gate failed: the tree stops, and search raises its error
                    status = 2
                    break
                xs = xa[XA_STATE]
                xnext = xa[XA_NEXT]
                if xa[XA_LEVEL] != xlv:        # backed up past the depths the filter emptied
                    xlv = xa[XA_LEVEL]
                    d = xa[XA_DEPTH]
                    work += xa[XA_SEEN]
                    continue
            a = cbuf[coff[d] + cpos[d]]
            cpos[d] += 1
            if d >= plen:
                nodes += 1
            else:
                replayed += 1
            if nodes % every == 0:
                prog[P_NODES] = nbase + nodes
                prog[P_TOTAL] = base + nodes
                prog[P_INCUMBENT] = best
                prog[P_DEPTH] = d
                prog[P_ROOT_DONE] = cpos[0]
                prog[P_ROOT_TOTAL] = ncand[0]
            chosen[d] = a
            left = False
            for w in range(Wd):
                if unc[d, w] & ~gm[a, w] != np.uint64(0):
                    left = True
            if not left:                       # a design
                if d + 1 >= k:
                    us, ua, ls, la = 0.0, 0.0, 0.0, 0.0
                    for e in range(d + 1):
                        us += cup[chosen[e]]
                        ua += abs(cup[chosen[e]])
                        ls += clo[chosen[e]]
                        la += abs(clo[chosen[e]])
                    lw = _low(ls, la, d + 1)
                    if lw < lowest:
                        lowest = lw
                    up = _up(us, ua, d + 1)
                    if up < best:
                        best = up
                        tgt = _gap_target(best, rel, ab)
                        dsize = d + 1
                        for e in range(d + 1):
                            design[e] = chosen[e]
                continue
            us = fup[d] + cup[a]
            ua = fua[d] + abs(cup[a])
            if tcap > 0:                       # the covered-set table: the same units in d + 1 groups, no dearer
                for w in range(Wd):
                    kid[w] = unc[d, w] & ~gm[a, w]
                dk = d + 1
                i = _slot(tkey, tdep, kid, dk)
                if tdep[i] != 0:
                    if tval[i] <= _low(flo[d] + clo[a], fab[d] + abs(clo[a]), dk):
                        continue
                    upk = _up(us, ua, dk)
                    if upk < tval[i]:
                        tval[i] = upk
                elif tn < tcap:
                    for w in range(Wd):
                        tkey[i, w] = kid[w]
                    tdep[i] = dk
                    tval[i] = _up(us, ua, dk)
                    tn += 1
                    if 2 * tn > tdep.size and tdep.size < tmax:
                        tkey, tdep, tval = _grow(tkey, tdep, tval)
            rnew = 0.0
            if budget:                         # the path budget: every design through the path and a reaches tgt
                rnew = rs[d] + rcp[a]
                if _budget_low(Lr, rnew, d + 1) >= tgt:
                    continue
            need = off[d] + nopen[d] + nopen[d]
            if need > buf.size:                # grow the open-group stack for the child's list
                nb = np.empty(2 * need, dtype=np.int64)
                nb[:buf.size] = buf
                buf = nb
            o1 = off[d] + nopen[d]
            work += nopen[d]
            m = 0
            if budget:                         # the groups that fit and that the path's budget leaves
                thr = _budget_cut(tgt, Lr, rnew, d + 1)
                if Wd == 1:                    # kept by moving past it, as below, both tests without a branch
                    ga = gm[a, 0]
                    for i in range(nopen[d]):
                        j = buf[off[d] + i]
                        buf[o1 + m] = j
                        m += np.int64((gm[j, 0] & ga) == np.uint64(0)) & np.int64(rcp[j] < thr)
                else:
                    for i in range(nopen[d]):
                        j = buf[off[d] + i]
                        if rcp[j] < thr:
                            clash = False
                            for w in range(Wd):
                                if gm[j, w] & gm[a, w] != np.uint64(0):
                                    clash = True
                                    break
                            if not clash:
                                buf[o1 + m] = j
                                m += 1
                if xptr.size > 0 and xptr[a + 1] > xptr[a]:   # and that form no flagged pair with a: a second
                    for t in range(xptr[a], xptr[a + 1]):     # pass over the list keeps the groups a's partners
                        xmk[xidx[t]] = 1                      # do not mark
                    kept = 0
                    for i in range(m):
                        j = buf[o1 + i]
                        buf[o1 + kept] = j
                        kept += np.int64(xmk[j] == 0)
                    m = kept
                    for t in range(xptr[a], xptr[a + 1]):
                        xmk[xidx[t]] = 0
            elif Wd == 1:                      # one word: each group is written and kept by moving past it
                ga = gm[a, 0]
                for i in range(nopen[d]):
                    j = buf[off[d] + i]
                    buf[o1 + m] = j
                    m += 1 if (gm[j, 0] & ga) == np.uint64(0) else 0
            else:
                for i in range(nopen[d]):
                    j = buf[off[d] + i]
                    clash = False
                    for w in range(Wd):
                        if gm[j, w] & gm[a, w] != np.uint64(0):
                            clash = True
                            break
                    if not clash:
                        buf[o1 + m] = j
                        m += 1
            if m == 0:
                continue
            off[d + 1] = o1
            nopen[d + 1] = m
            for w in range(Wd):
                unc[d + 1, w] = unc[d, w] & ~gm[a, w]
            flo[d + 1] = flo[d] + clo[a]
            fab[d + 1] = fab[d] + abs(clo[a])
            fup[d + 1] = us
            fua[d + 1] = ua
            rs[d + 1] = rnew
            d += 1
        enter = False
        # bound the node at depth d
        kk = k - d if k > d else 0
        if d == 0:
            for u in range(n):
                pin[u] = pi0[u]
            s_in = s0
        else:
            for u in range(n):
                pin[u] = pis[d - 1, u]
            s_in = sig[d - 1]
        f_lo = _low(flo[d], fab[d], d)
        target = tgt - f_lo
        mu = _units_left(unc[d], n, ul)
        s_out, _, priced = _volume(memp, clo, buf, off[d], nopen[d], ul, mu, n, kk, pin, s_in, target, T,
                                   pib, xt, xbar, v, vn, r0, r1, pit, act, actj, pf, kappa, sup, ins, newp,
                                   lam0, green, red, nred)
        L = _bound_at(mem, clo, buf, off[d], nopen[d], pib, s_out, unc[d], n, kk, rcl)
        work += priced + nopen[d]
        tot = L + f_lo
        tot = tot - (_gam(2) * abs(tot) + _ETA)
        ncand[d] = 0
        cpos[d] = 0
        if tot >= tgt:
            if d == 0:
                break
            d -= 1
            continue
        for u in range(n):
            pis[d, u] = pib[u]
        sig[d] = s_out
        if fix:                                # drop the groups whose reduced cost rules them out below this node
            m = 0
            for i in range(nopen[d]):
                lo = rcl[i]
                if lo > 0.0:
                    tj = L + lo + f_lo
                    tj = tj - (_gam(3) * (abs(L) + lo + abs(f_lo)) + _ETA)
                    if tj >= tgt:
                        continue
                buf[off[d] + m] = buf[off[d] + i]
                m += 1
            nopen[d] = m
        for u in range(n):
            cnt[u] = 0
        for i in range(nopen[d]):
            j = buf[off[d] + i]
            for w in range(W):
                u = mem[j, w]
                if u >= 0:
                    cnt[u] += 1
        g0, cmin = -1, C + 1
        for u in range(n):
            if _has(unc[d], u) and cnt[u] < cmin:
                cmin, g0 = cnt[u], u
        if cmin == 0:                          # a unit nothing fits
            if d == 0:
                break
            d -= 1
            continue
        coff[d] = coff[d - 1] + ncand[d - 1] if d > 0 else 0   # above the parent's candidates, still in use
        need = coff[d] + nopen[d]
        if need > cbuf.size:                   # grow the candidate stack
            nc = np.empty(2 * need, dtype=np.int64)
            nc[:cbuf.size] = cbuf
            cbuf = nc
        m = 0
        for i in range(nopen[d]):
            j = buf[off[d] + i]
            if d < plen:                       # a forced step: the path's group, when the node holds it open
                take = j == path[d]
            elif d == plen and allow.size > 0: # the path's end: the candidates left to the task, still open
                take = allowed[j] == 1
            else:
                take = _has(gm[j], g0)
            if take:
                rcj = clo[j]                   # its reduced cost at the node's multipliers (sigma is common to all)
                for w in range(W):
                    uu = mem[j, w]
                    if uu >= 0:
                        rcj -= pib[uu]
                keyb[m] = rcj
                cbuf[coff[d] + m] = j
                m += 1
        order = np.argsort(keyb[:m], kind="mergesort")
        tmp = cbuf[coff[d]:coff[d] + m].copy()
        for i in range(m):
            cbuf[coff[d] + i] = tmp[order[i]]
        ncand[d] = m
    fn = 0                                     # the frontier: each depth from the stop up to the path's end that
    ftot = 0                                   # has candidates left
    if status == 1:
        for dd in range(d, plen - 1, -1):
            if cpos[dd] < ncand[dd]:
                fn += 1
                ftot += ncand[dd] - cpos[dd]
    fdep = np.empty(fn, dtype=np.int64)
    fpath = np.empty((fn, D + 1), dtype=np.int64)
    foff = np.zeros(fn + 1, dtype=np.int64)
    fcand = np.empty(ftot, dtype=np.int64)
    if status == 1:
        q = 0
        for dd in range(d, plen - 1, -1):
            if cpos[dd] < ncand[dd]:
                fdep[q] = dd
                for e in range(dd):
                    fpath[q, e] = chosen[e]
                c0 = foff[q]
                for i in range(cpos[dd], ncand[dd]):
                    fcand[c0] = cbuf[coff[dd] + i]
                    c0 += 1
                foff[q + 1] = c0
                q += 1
    return status, best, design[:dsize].copy(), nodes, lowest, work, replayed, fdep, fpath, foff, fcand


def _rounds(threads: int, mem, gm, clo, cup, n, k, pi0, s0, best0, T, fix, node_limit, prog, kappa, rel, ab, tcap,
            tstart, work_limit, rules, budget=False, rcp=None, Lr=0.0, gate=None):
    """The tree of :func:`_tree` searched as a queue of tasks in rounds, on ``threads`` threads: ``(status, best,
    design positions, nodes, lowest leaf lower bound, work)`` as :func:`_tree` returns them, and the flagged pairs
    the rounds searched with (0 for none).

    A task is a path of groups and the candidates left at its end; the first is the whole tree. The open tasks are
    kept in the order the serial tree would take them. Each round runs the first ``ROUND_TASKS`` of them (fewer when
    less of the node limit is left than that), every one from the bound the round began with, for at most
    ``ROUND_CAP`` nodes of its own and an equal share of what is left of both limits. When the round ends the
    results are merged in task order: the lowest bound and its design are kept (the earlier task's on a tie), and a
    task stopped by its cap is replaced, in place, by its frontier (:func:`_tree`). The search ends when no task is
    left, and stops when a limit is reached.

    Nothing a round runs depends on which thread ran what or when: the tasks, their bound and their limits are
    fixed before the round starts, each task is a deterministic function of them, and the merge is in task order.
    So the status, the design, the bounds, the nodes and the work are the same for every ``threads``; the threads
    only run a round's tasks at once (the compiled tree releases the GIL). ``nodes`` counts the nodes the tasks
    placed at and below their paths' ends, at most ``node_limit``; the nodes replayed along the paths are in
    ``work`` alone. Every task has a progress array and a covered-set table of its own; ``prog`` is written after
    each round (nodes, total and incumbent). ``budget``, ``rcp`` and ``Lr`` are the path budget's, as :func:`_tree`
    reads them, the same for every task. ``gate`` is the exchange gate's settings (:func:`_exchange_settings`), or
    None for none: the rounds take its steps as the serial tree does (:func:`_gate_step`), between rounds, on the
    merged work and the incumbent of the moment. Before the first round that starts with the work at the probe or
    past it, the estimate is drawn (:func:`_xplan`); if it passes, each level of flags is made (:func:`_xmake`) before
    the first round that starts with the work at that level's rent or past it, and every task from then on searches
    with them. Both steps are taken between rounds, so the rounds at which they are taken are the same on any number
    of threads."""
    from concurrent.futures import ThreadPoolExecutor

    tasks_max, cap_max = int(ROUND_TASKS), int(ROUND_CAP)
    for name, value in (("ROUND_TASKS", tasks_max), ("ROUND_CAP", cap_max)):
        if value < 1:
            raise MlsynthConfigError(f"vtree.{name} must be at least 1; got {value}.")
    base = float(prog[P_TOTAL])
    tasks = [(_NONE, _NONE)]
    best, design, lowest = float(best0), _NONE, np.inf
    nodes = work = 0
    status = 0

    rcp = _NO_RC if rcp is None else rcp
    xp, xi, xn = _NONE, _NO_X, 0
    xs, xnext = 3, _WORK_NONE                  # the exchange gate's state, as the serial tree keeps it
    if gate is not None and budget and gate[0] > 0:
        xio = _exchange_io(gate, clo.size)
        xL = (xio.size - XIO_SIZE) // 2
        xrb, xlv = np.empty(xL, dtype=np.int64), 0
        xs, xnext = 0, int(_xwork(xio[X_PROBE]))

    def run(task, bound, cap, wcap, xp, xi):
        return _tree(mem, gm, clo, cup, n, k, pi0, s0, bound, T, fix, cap, cover.new_progress(), 1 << 62, kappa,
                     rel, ab, tcap, tstart, wcap, task[0], task[1], *rules, budget, rcp, Lr,
                     _exchange_off()[0], xp, xi, -1, _GATE_ADDR)

    with ThreadPoolExecutor(max_workers=int(threads)) as pool:
        while tasks:
            left = int(node_limit) - nodes
            if left <= 0 or work >= work_limit:
                status = 1
                break
            if work >= xnext:                  # the exchange gate, as the serial tree takes it (:func:`_gate_step`)
                xs, xnext, xlv, xp, xi = _gate_step(mem, gm, rcp, clo, cup, n, _exchange_cut(best, rel, ab, Lr), xio,
                                                    xrb, xs, xlv, work, nodes, xp, xi)
                xn = int(xio[X_FLAGGED])
            wleft = work_limit - work
            count = min(tasks_max, len(tasks), left, wleft)
            cap = min(cap_max, left // count)
            wcap = wleft if work_limit == _WORK_NONE else wleft // count
            batch, tasks = tasks[:count], tasks[count:]
            outs = list(pool.map(lambda task, b=best, p=xp, q=xi: run(task, b, cap, wcap, p, q), batch))
            new = []
            for st, up, pos, nd, low, wk, _, fdep, fpath, foff, fcand in outs:
                nodes += int(nd)
                work += int(wk)
                if low < lowest:
                    lowest = float(low)
                if up < best:
                    best, design = float(up), pos
                if st == 1:
                    for q in range(fdep.size):
                        new.append((fpath[q, :fdep[q]].copy(), fcand[foff[q]:foff[q + 1]].copy()))
            tasks = new + tasks
            prog[P_NODES] = nodes
            prog[P_TOTAL] = base + nodes
            prog[P_INCUMBENT] = best
    return status, best, design, nodes, lowest, work, xn


def _check_budget(budget, rows: int):
    """``budget`` checked: None, or a pair (tuple) of one lower bound per pool row, none NaN or +inf, and a base, a
    real number that is not NaN or +inf. Returns None or the pair as a float array and a float."""
    if budget is None:
        return None
    if not isinstance(budget, tuple) or len(budget) != 2:
        raise MlsynthConfigError(f"budget must be None or a pair (reduced costs, base); got {budget!r:.80}.")
    rc, base = budget
    try:
        rc = np.asarray(rc, dtype=float)
    except (TypeError, ValueError):
        raise MlsynthConfigError(f"budget's reduced costs must be real numbers; got {rc!r:.80}.") from None
    if rc.ndim != 1 or rc.size != rows:
        raise MlsynthConfigError(f"budget's reduced costs must hold one value per pool row ({rows}); got shape "
                                 f"{rc.shape}.")
    if np.isnan(rc).any() or np.isposinf(rc).any():
        raise MlsynthConfigError("budget's reduced costs must be lower bounds, none NaN or +inf.")
    if isinstance(base, (bool, np.bool_)) or not isinstance(base, (int, float, np.integer, np.floating)):
        raise MlsynthConfigError(f"budget's base must be a real number; got {base!r:.80}.")
    base = float(base)
    if np.isnan(base) or base == np.inf:
        raise MlsynthConfigError(f"budget's base must be a lower bound, not NaN or +inf; got {base}.")
    return rc, base


def search(pool, root, keep, k: int, best_up: float, node_limit: int, *, iterations: Optional[int] = None,
           fix: bool = True, progress: Optional[np.ndarray] = None, kappa: Optional[float] = None,
           rel_gap: float = 0.0, abs_gap: float = 0.0, table_entries: Optional[int] = None,
           work_limit: Optional[int] = None, threads: Optional[int] = None, budget=None) -> CoverSearch:
    """Search the exact covers of the arm by the pool rows ``keep`` for one with at least ``k`` groups whose upper
    bound is below ``best_up``, bounding every node by the volume algorithm from ``root``'s duals (``pi``,
    ``sigma``), at most ``iterations`` steps a node (``ITERATIONS`` when None), dropping groups by reduced cost at
    every node unless ``fix`` is False, and placing at most ``node_limit`` groups. Returns a
    :class:`.cover.CoverSearch` with ``stage="volume"``. ``progress`` (:func:`.cover.new_progress`) receives the
    tree's counts while it runs and when it ends; the result does not depend on it. ``kappa`` (``PRICING_KAPPA``
    when None) sets how far the multipliers move between passes over every open group; it changes the time taken
    and nothing else, and 0 prices every group at every step. ``rel_gap`` and ``abs_gap`` prune against the
    incumbent's gap target as :func:`.cover.search` does, and ``lower`` is then the least of the last incumbent's
    target and the lowest leaf bound. ``table_entries`` (``TABLE_ENTRIES`` when None, 0 for none) is the most sets
    the covered-set table holds; it changes the nodes placed and no bound's rigour.

    ``work_limit`` (None for none) caps the tree's work in group visits, which ``work`` on the result reports: the
    groups each bounded node's volume step prices and its bound pass reads, and the open groups scanned to build
    each child's list. A node costs about as much as the groups open at it, which on one panel's windows ran from
    20 to 600 thousand (60 microseconds to 110 milliseconds a node on the 174-geo Trimmed Match data), so a node cap
    alone does not bound the time and this does. The tree stops before it places a node once either cap is reached,
    so a tree stopped by its work is the tree stopped by a node cap at the nodes it placed; the status is then
    ``"node_limit"`` as well. The count is the same on any machine.

    ``threads`` (None for the serial tree) searches the tree in rounds of tasks on that many threads
    (:func:`_rounds`). The result is the same for every thread count, 1 included, and differs from the serial
    tree's in the order the nodes are placed: a search that ends returns a design of the same cost, and a search
    stopped by a limit can hold another design. A work limit then caps the rounds' work between rounds, so the
    work reported can pass it by one round's.

    ``budget`` (None for none) is a pair ``(reduced_costs, base)``: one number per pool row and a number, such that
    every exact cover the search may return (by the rows ``keep``, with at least ``k`` groups) has a lower cost
    (the sum of its groups' ``cost_lo``) of at least ``base`` plus the sum of its groups' reduced costs that are
    positive. A :class:`.columns.RootLP`'s ``reduced_costs`` and ``bound`` are one: the Lagrangian bound at the
    root's multipliers, with each group of the cover adding its reduced cost and each group outside it nothing
    (path budget, module docstring). The tree then drops a group below a path when the path's positive reduced costs
    and the group's bring ``base`` to the target, and skips a placement when the path's alone do. It changes the
    nodes placed and the work, and no answer the tree may give: the pair is trusted to hold, and a pair that does
    not can cut a design below the target. NaN or +inf in either part is refused, since neither is a lower
    bound."""
    if int(node_limit) < 0:
        raise MlsynthConfigError(f"node_limit must be non-negative; got {node_limit}.")
    steps = ITERATIONS if iterations is None else int(iterations)
    if steps < 0:
        raise MlsynthConfigError(f"iterations must be non-negative; got {iterations}.")
    kap = float(PRICING_KAPPA if kappa is None else kappa)
    if not (np.isfinite(kap) and kap >= 0.0):
        raise MlsynthConfigError(f"kappa must be finite and non-negative; got {kappa}.")
    cover._check_progress(progress)
    cover.check_gap(rel_gap, abs_gap)
    if table_entries is not None and (isinstance(table_entries, bool)
                                      or not isinstance(table_entries, (int, np.integer))):
        raise MlsynthConfigError(f"table_entries must be an integer; got {table_entries!r}.")
    tcap = int(TABLE_ENTRIES if table_entries is None else table_entries)
    if not 0 <= tcap <= _TABLE_MAX:
        raise MlsynthConfigError(f"table_entries must be from 0 to 2**40; got {tcap}.")
    lim = check_work_limit("work_limit", work_limit)
    wlim = _WORK_NONE if lim is None else min(lim, _WORK_NONE)
    threads = check_threads("threads", threads)
    bud = _check_budget(budget, len(pool))
    rules = _step_rules()
    xset = _exchange_settings()
    prog = cover.new_progress() if progress is None else progress
    base = float(prog[cover.P_TOTAL])
    prog[cover.P_SEARCHES] += 1.0
    prog[cover.P_DONE] = 0.0
    prog[cover.P_NODES] = 0.0
    prog[cover.P_INCUMBENT] = float(best_up)
    prog[cover.P_LOWEST] = np.inf
    prog[cover.P_DEPTH] = prog[cover.P_ROOT_DONE] = prog[cover.P_ROOT_TOTAL] = 0.0
    keep = np.asarray(keep, dtype=np.int64)
    if keep.size == 0:
        res = CoverSearch("proved", keep, float(best_up),        # no group fits under the target
                          float(cover.gap_target(float(best_up), float(rel_gap), float(abs_gap))), 0, stage="volume")
    else:
        n = int(pool.unit_indices.size)
        mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
        gm = _group_masks(mem, _words(n))
        clo = np.ascontiguousarray(pool.cost_lo[keep], dtype=float)
        cup = np.ascontiguousarray(pool.cost_up[keep], dtype=float)
        head = (mem, gm, clo, cup, n, int(k), np.ascontiguousarray(root.pi, dtype=float),
                float(max(root.sigma, 0.0)))
        args = head + (float(best_up), steps, bool(fix), int(node_limit), prog)
        every = max(int(PROGRESS_EVERY), 1)
        tail = (kap, float(rel_gap), float(abs_gap), tcap, int(TABLE_START), wlim)
        if bud is None:
            path_budget, xargs = (False, _NO_RC, 0.0), _exchange_off()
        else:
            path_budget = (True, np.ascontiguousarray(np.maximum(bud[0][keep], 0.0)), bud[1])
            xargs = (_exchange_io(xset, keep.size), _NONE, _NO_X, next(_GATE_TOKENS), _GATE_ADDR)
        if threads is not None:
            gate = xset if bud is not None else None
            st, upper, pos, nodes, lowest, work, xn = _rounds(threads, *args, *tail, rules, *path_budget, gate=gate)
        else:
            gate = None
            if bud is not None:                # the gate's inputs, for the tree's run (:func:`_gate_entry`)
                gate = _GATES[xargs[3]] = _Gate(mem, gm, path_budget[1], clo, cup, n, xargs[0])
            try:
                st, upper, pos, nodes, lowest, work = _tree(*args, every, *tail, _NONE, _NONE, *rules, *path_budget,
                                                            *xargs)[:6]
            finally:
                _GATES.pop(xargs[3], None)
            if st == 2:                        # the gate stopped the tree: what it raised is raised here
                if gate is not None and gate.error is not None:
                    raise gate.error
                raise MlsynthEstimationError("the tree's exchange gate has nothing registered under its token.")
            xn = int(xargs[0][X_FLAGGED])
        res = CoverSearch("node_limit" if st else "proved", keep[pos], float(upper),
                          float(min(cover.gap_target(float(upper), float(rel_gap), float(abs_gap)), lowest)),
                          int(nodes), stage="volume", work=int(work), exchange=int(xn))
    prog[cover.P_NODES] = float(res.nodes)
    prog[cover.P_TOTAL] = base + float(res.nodes)
    prog[cover.P_INCUMBENT] = res.upper
    prog[cover.P_LOWEST] = res.lower
    prog[cover.P_DONE] = 1.0
    return res
