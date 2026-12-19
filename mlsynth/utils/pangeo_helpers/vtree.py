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

Packed layout. A step reads each open group's cost and members at every pass. With at most 65,535 units
(:func:`_packs`), a node's first pricing copies each open group's lower cost to one array and its members, each as
its unit's place among the units left (16 bits; the dummy and any covered unit take place m, the count of units
left, whose multiplier is +0), four places to a 64-bit word: the first four to one array, the places past the
fourth to a second array of ``(W - 1) // 4`` words a group, W the groups' width. A slot past a group's last member
holds place m, so every group is read as a full row of W places, and a member it lacks subtracts +0, which leaves
the sum as it was. Every later pass of the node, the bound included (:func:`_bound_packed`), reads a group from
those entries, in position order, with the multipliers and residuals indexed by place. In either layout the pass
over the groups writes each reduced cost by select and adds the negative ones after it (:func:`_price_full`). The
terms and their order are those of the step before, so the iterates and the bound are the same, bit for bit
(:func:`_volume`). At Q = 2 the four places fill the first word, and each pass runs its four-member loop
(``nx == 0``). The layout is chosen before the tree is compiled (:func:`_layout`): every width takes the packed
passes alone, so one compiled tree serves every Q, and only a panel of more than 65,535 units compiles the general
passes. On the twelve Phase 3c bench arms end to end (:func:`.columns.solve_exact`, warm, three processes an arm and
five rounds each, the two builds alternating in each process), the design ran at 0.59 to 0.97 of the step before's time
on the seven Q = 2 arms and 0.90 to 0.995 on the five Q = 3 arms (paired medians), with the same design on every arm.
The whole design (through the estimator) took 241.5 s against 456.2 s on the 120-market seasonal arm (Q = 2,
k = 30) and 214.7 s against 393.4 s on a 90-market one, with every stage's nodes and work the same. Proving from the
optimum, the packed reads took 0.66 to 0.89 of the general layout's time on the five Q = 3 arms, and the 52-market
arm's final proof (Q = 3, 453,405 nodes) 32.3 to 39.9 s against 44.0 to 52.1 s (three interleaved runs). A layout
of four members alone ran Q = 2 proofs in 0.83 to 0.99 of this one's time and compiled a second tree for any other
width. On an empty numba cache the first search over a 16-market pool compiled in 10.10 s against 10.16 s for the
step before at Q = 2 and 10.09 s against 9.69 s at Q = 3 (medians of eight paired runs; the medians of the paired
differences, +0.26 s and +0.27 s, lie inside 95% bootstrap intervals of -1.28 to +1.20 s and -0.18 to +1.66 s); in a
process that designs Q = 2 and then a larger Q, as automatic Q does, the second search compiles nothing. A whole
first solve compiles more: :func:`_volume` took 2.7 to 3.1 s against 2.0 to 2.1 s, most of the difference in numba's
lowering (1.0 to 1.2 s against 0.55 to 0.58 s), and on the twelve bench arms the first solve on an empty cache took a
median 0.9 s longer (48 paired runs, 95% bootstrap interval 0.6 to 1.6 s; 10 of the 12 arms slower). The cache keeps
the compiled tree on disk, so a process pays this once after an install.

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

Prune counts. Each rule above is a test on a node or a group, so the tree counts what each rule cut, exactly, at
each depth, and returns the counts with its result (``counts``, a row a depth and a column each of
:data:`COUNT_NAMES`). A node is counted once, at its depth (a group placed at depth d makes a node at depth d + 1),
under the first test that settles it, in the order the tree makes them: its group covers the units left
(``designs``, or ``short_covers`` with fewer than k groups); the covered-set table rules it out (``table``); the path
budget does (``budget``); no group is left for its list (``empty``); its bound reaches the target at the multipliers
it starts from, its parent's, before any volume step (``at_parent``), or after them (``after_steps``); a unit left
is in no open group after fixing (``stranded``); or it branches (``branched``). So the first :data:`OUTCOMES`
counts add up to the nodes placed plus the root. The groups are counted in group visits: the open groups scanned
for a node's list (``listed``) and those of them the path budget drops (``ruled_out``, tested before the clash with
the placed group, as the loop over more than two mask words tests them), the groups open when a node is bounded
(``open``) and those its fixing drops (``fixed``). Rules overlap, so a count says which rule settled a node first,
not what the tree would place without that rule; a rule's own effect is the change in the nodes and the work when
it alone is turned off (``table_entries=0``, ``budget=None``, ``fix=False``). A task of the round schedule
(:func:`_rounds`) replays its path, nodes an earlier task placed and bounded, and counts only the nodes below the
path, and the node at its end when it chooses that node's candidates itself, so the counts are each node's once
and the same for every thread count. The counters are integer additions at each node, and one at each group
scanned under the path budget, beside the tests they count; nothing the tree returns depends on them.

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
``test_pangeo_vtree_budget.py`` checks both the same way. A tree that
ends under its node cap has seen every design over the groups searched that could beat the incumbent, except designs
below a node the table cut, each of which costs at least a design it has seen or pruned; so the least of its upper
bound and the lowest design lower bound it reached is a rigorous lower bound on the optimum over those groups.

Measured from the optimum (one arm, 42 estimation periods, single-threaded), against the gated cover search: 24 s
against 573 s on a 40-geo Q = 3 arm (41 thousand nodes against 48 million), 0.98 s against 12.6 s at 50 geos and
Q = 2, 0.50 s against 2.9 s at 36 geos and Q = 3. On the 40-geo arm, without the fixing the tree placed 1.2 million
nodes in 105 s. Units are held in 64-bit words, any number of them.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import cover
from .cover import gap_target as _gap_target
from .cover import CoverSearch, P_DEPTH, P_INCUMBENT, P_NODES, P_ROOT_DONE, P_ROOT_TOTAL, P_TOTAL

try:  # numba is the optional ``fast`` extra, as for :mod:`.cover`
    from numba import njit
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

#: The prune counts' columns (Prune counts, module docstring), in order: what became of each node the tree placed,
#: under the first rule that settled it, then the groups its lists and bounds dealt with.
COUNT_NAMES = ("designs", "short_covers", "table", "budget", "empty", "at_parent", "after_steps", "stranded",
               "branched", "listed", "ruled_out", "open", "fixed")
#: The first OUTCOMES columns are the nodes' outcomes: each node is counted in exactly one of them.
OUTCOMES = 9
_DESIGN, _SHORT, _TABLE, _BUDGET, _EMPTY, _PARENT, _STEPS, _STRANDED, _BRANCHED = range(OUTCOMES)
_LISTED, _RULED_OUT, _OPEN, _FIXED = range(OUTCOMES, len(COUNT_NAMES))
_COLUMNS = len(COUNT_NAMES)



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
    """gamma_m = m u / (1 - m u), inflated past its own rounding (:func:`.cover._gamma`).

    Callers pass a constant ``m`` as ``np.int64``, and start the counters they hand to compiled helpers at
    ``np.int64(0)``: an integer literal reaches a compiled function typed as that literal, and numba compiles a
    specialization for it beside the one for ``int64``, so one search compiled ``_gam`` five times and five other
    helpers twice.
    """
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
def _price_first(memp, clo, opn, o0, no, pi, s, ul, m, kk, xt, negv):  # pragma: no cover - compiled
    """z(pi, s) over the open groups ``opn[o0:o0+no]``, the box minimiser in ``xt`` (1 where the reduced cost is
    negative), and the largest |clo| of those groups (the cmax of every full pass of the call). The pass over the
    groups has no branch on the data: it writes each reduced cost to ``negv[ng]`` and counts it there only when it
    is negative; the second pass adds those to z in position order, after the units' multipliers, the terms and
    order of the pass that adds each negative reduced cost as it meets it."""
    z = s * kk
    for q in range(m):
        z += pi[ul[q]]
    W = memp.shape[1]
    cmax = 0.0
    ng = 0
    for i in range(no):
        j = opn[o0 + i]
        c = clo[j]
        cmax = max(cmax, abs(c))
        rc = c - s
        for w in range(W):
            rc -= pi[memp[j, w]]
        neg = rc < 0.0
        negv[ng] = rc
        ng += np.int64(neg)
        xt[i] = 1.0 if neg else 0.0
    for q in range(ng):
        z += negv[q]
    return z, cmax


@njit(cache=_CACHE)
def _price_full(memp, clo, opn, o0, no, pi, s, z0, kk, xt, r, act, actj, delta, ins, newp, negp,
                 negv):  # pragma: no cover - compiled
    """A full pricing pass at (pi, s): returns z, kk - sum xt, the length of the active list (the positions in
    ``act`` and rows in ``actj`` of the groups whose reduced cost is below ``delta``) and the number of positions
    the minimiser takes for the first time (in ``newp``, marked in ``ins``). z starts from ``z0``, the units' part
    the trial loop formed (s kk, then each unit's multiplier in order), and ``r`` comes in at 1 on the units left;
    each group the minimiser takes subtracts 1 at its members. Both passes over the groups write by select, the
    second over the negative reduced costs only, in position order."""
    W = memp.shape[1]
    na = np.int64(0)
    ng = 0
    for i in range(no):
        j = opn[o0 + i]
        rc = clo[j] - s
        for w in range(W):
            rc -= pi[memp[j, w]]
        act[na] = i
        actj[na] = j
        na += np.int64(rc < delta)
        neg = rc < 0.0
        negp[ng] = i
        negv[ng] = rc
        ng += np.int64(neg)
        xt[i] = 1.0 if neg else 0.0
    z = z0
    tot = 0.0
    nn = 0
    for q in range(ng):
        i = negp[q]
        z += negv[q]
        tot += 1.0
        j = opn[o0 + i]
        for w in range(W):
            r[memp[j, w]] -= 1.0
        if ins[i] == 0:
            newp[nn] = i
            nn += 1
            ins[i] = 1
    return z, kk - tot, na, nn


@njit(cache=_CACHE)
def _price_act(memp, clo, na, pi, s, z0, kk, xt, r, act, actj, ins, newp, negp,
                negv):  # pragma: no cover - compiled
    """A pricing pass over the active list ``act[:na]`` (rows in ``actj``), as :func:`_price_full` prices every
    open group; returns z, kk - sum xt and the number of positions taken for the first time."""
    W = memp.shape[1]
    ng = 0
    for q in range(na):
        i = act[q]
        j = actj[q]
        rc = clo[j] - s
        for w in range(W):
            rc -= pi[memp[j, w]]
        neg = rc < 0.0
        negp[ng] = q
        negv[ng] = rc
        ng += np.int64(neg)
        xt[i] = 1.0 if neg else 0.0
    z = z0
    tot = 0.0
    nn = 0
    for t in range(ng):
        q = negp[t]
        i = act[q]
        j = actj[q]
        z += negv[t]
        tot += 1.0
        for w in range(W):
            r[memp[j, w]] -= 1.0
        if ins[i] == 0:
            newp[nn] = i
            nn += 1
            ins[i] = 1
    return z, kk - tot, nn


#: The most units the packed layout of the volume step holds (:func:`_packs`). A member is packed as its unit's
#: place among the units left, at most m <= n (m is the place of every covered unit, of the dummy and of each slot
#: past the groups' width), in 16 bits.
PACKED_MAX_UNITS = 0xFFFF
_M16 = np.uint64(0xFFFF)


def _packs(W, n) -> bool:
    """Whether the volume step runs in the packed layout (:func:`_volume`) for groups of width ``W`` over ``n``
    units: at most :data:`PACKED_MAX_UNITS` units, so that every place fits 16 bits and four places one 64-bit word.
    Every width packs, the first four places to one word and the rest four to a word, so the width does not decide
    the layout and one compiled tree serves every Q (:func:`_layout`)."""
    return bool(n <= PACKED_MAX_UNITS)


def _layout(W, n):
    """The layout tokens ``(pak, gen)`` that :func:`_tree` and :func:`_volume` take: ``(1, None)`` for the packed
    layout (:func:`_packs`), ``(None, 1)`` for the general one.

    The token of the layout not taken is None. Numba compiles a function once for each tuple of argument types, and
    before typing it removes a branch whose test is ``x is not None`` on an argument typed None (its dead-branch
    pruning, ``numba.core.analysis.dead_branch_prune``, as of numba 0.68). Each layout's code sits under
    ``if pak is not None`` or ``if gen is not None``, so a tree of at most 65,535 units is compiled with the packed
    passes alone and a larger one with the general passes alone. A runtime flag would compile both into every tree,
    and the first search on an empty cache would pay for both. Every width takes the same layout and the same
    argument types, so trees of every width share one compiled tree: a process that designs Q = 2 and a larger Q,
    as automatic Q does, compiles the tree once."""
    return (1, None) if _packs(W, n) else (None, 1)


@njit(cache=_CACHE)
def _price_full_packed(cc, cm, cx, no, pi, s, z0, kk, xt, r, act, delta, ins, newp, negp, negv):  # pragma: no cover
    """:func:`_price_full` in the packed layout (:func:`_volume`): a group is its lower cost ``cc[i]``, its first
    four places in the word ``cm[i]`` and any further places four to a word in ``cx[i]``, and ``pi`` and ``r`` are
    indexed by place; the active list holds positions only. The members are subtracted in the order of the general
    pass; a slot past the group's width holds place m, whose multiplier is +0."""
    nx = cx.shape[1]
    na = np.int64(0)
    ng = 0
    if nx == 0:
        for i in range(no):
            pk = cm[i]
            rc = (cc[i] - s - pi[np.int64(pk & _M16)] - pi[np.int64((pk >> np.uint64(16)) & _M16)]
                  - pi[np.int64((pk >> np.uint64(32)) & _M16)] - pi[np.int64(pk >> np.uint64(48))])
            act[na] = i
            na += np.int64(rc < delta)
            neg = rc < 0.0
            negp[ng] = i
            negv[ng] = rc
            ng += np.int64(neg)
            xt[i] = 1.0 if neg else 0.0
    else:
        for i in range(no):
            pk = cm[i]
            rc = (cc[i] - s - pi[np.int64(pk & _M16)] - pi[np.int64((pk >> np.uint64(16)) & _M16)]
                  - pi[np.int64((pk >> np.uint64(32)) & _M16)] - pi[np.int64(pk >> np.uint64(48))])
            for k in range(nx):
                pk = cx[i, k]
                rc = (rc - pi[np.int64(pk & _M16)] - pi[np.int64((pk >> np.uint64(16)) & _M16)]
                      - pi[np.int64((pk >> np.uint64(32)) & _M16)] - pi[np.int64(pk >> np.uint64(48))])
            act[na] = i
            na += np.int64(rc < delta)
            neg = rc < 0.0
            negp[ng] = i
            negv[ng] = rc
            ng += np.int64(neg)
            xt[i] = 1.0 if neg else 0.0
    z = z0
    tot = 0.0
    nn = 0
    for q in range(ng):
        i = negp[q]
        z += negv[q]
        tot += 1.0
        _take(cm, cx, i, nx, r, 1.0)
        if ins[i] == 0:
            newp[nn] = i
            nn += 1
            ins[i] = 1
    return z, kk - tot, na, nn


@njit(cache=_CACHE)
def _price_act_packed(cc, cm, cx, na, pi, s, z0, kk, xt, r, act, ins, newp, negp, negv):  # pragma: no cover
    """:func:`_price_act` in the packed layout, over the positions ``act[:na]``."""
    nx = cx.shape[1]
    ng = 0
    if nx == 0:
        for q in range(na):
            i = act[q]
            pk = cm[i]
            rc = (cc[i] - s - pi[np.int64(pk & _M16)] - pi[np.int64((pk >> np.uint64(16)) & _M16)]
                  - pi[np.int64((pk >> np.uint64(32)) & _M16)] - pi[np.int64(pk >> np.uint64(48))])
            neg = rc < 0.0
            negp[ng] = i
            negv[ng] = rc
            ng += np.int64(neg)
            xt[i] = 1.0 if neg else 0.0
    else:
        for q in range(na):
            i = act[q]
            pk = cm[i]
            rc = (cc[i] - s - pi[np.int64(pk & _M16)] - pi[np.int64((pk >> np.uint64(16)) & _M16)]
                  - pi[np.int64((pk >> np.uint64(32)) & _M16)] - pi[np.int64(pk >> np.uint64(48))])
            for k in range(nx):
                pk = cx[i, k]
                rc = (rc - pi[np.int64(pk & _M16)] - pi[np.int64((pk >> np.uint64(16)) & _M16)]
                      - pi[np.int64((pk >> np.uint64(32)) & _M16)] - pi[np.int64(pk >> np.uint64(48))])
            neg = rc < 0.0
            negp[ng] = i
            negv[ng] = rc
            ng += np.int64(neg)
            xt[i] = 1.0 if neg else 0.0
    z = z0
    tot = 0.0
    nn = 0
    for t in range(ng):
        i = negp[t]
        z += negv[t]
        tot += 1.0
        _take(cm, cx, i, nx, r, 1.0)
        if ins[i] == 0:
            newp[nn] = i
            nn += 1
            ins[i] = 1
    return z, kk - tot, nn


@njit(cache=_CACHE, inline="always")
def _take(cm, cx, i, nx, r, x):  # pragma: no cover - compiled
    """Subtracts ``x`` from ``r`` at each of group ``i``'s places, in slot order, a pad slot's at place m (which
    nothing reads). Inlined into each caller in numba's IR (``inline="always"``): as a call, which LLVM did not
    inline, it made the Q = 2 step 1.30 to 1.51 times as slow on six arms; inlined, the step runs at the speed of
    the subtractions written out."""
    pk = cm[i]
    r[np.int64(pk & _M16)] -= x
    r[np.int64((pk >> np.uint64(16)) & _M16)] -= x
    r[np.int64((pk >> np.uint64(32)) & _M16)] -= x
    r[np.int64(pk >> np.uint64(48))] -= x
    for k in range(nx):
        pk = cx[i, k]
        r[np.int64(pk & _M16)] -= x
        r[np.int64((pk >> np.uint64(16)) & _M16)] -= x
        r[np.int64((pk >> np.uint64(32)) & _M16)] -= x
        r[np.int64(pk >> np.uint64(48))] -= x


@njit(cache=_CACHE)
def _price_first_packed(memp, clo, opn, o0, no, pic, s, m, kk, xt, negv, cc, cm, cx, pos):  # pragma: no cover
    """:func:`_price_first` in the packed layout, which it builds: writes each open group's lower cost to ``cc``,
    its members' places (``pos``, m for a covered unit and for the dummy) 16 bits each, the first four to ``cm`` and
    the rest four to a word to ``cx`` (a slot past the width holds m), and prices at the multipliers by place
    (``pic``, +0 at place m)."""
    W = memp.shape[1]
    nx = cx.shape[1]
    z = s * kk
    for q in range(m):
        z += pic[q]
    cmax = 0.0
    ng = 0
    if W == 4:
        for i in range(no):
            j = opn[o0 + i]
            c = clo[j]
            cc[i] = c
            a0 = pos[memp[j, 0]]
            a1 = pos[memp[j, 1]]
            a2 = pos[memp[j, 2]]
            a3 = pos[memp[j, 3]]
            cm[i] = (np.uint64(a0) | (np.uint64(a1) << np.uint64(16)) | (np.uint64(a2) << np.uint64(32))
                     | (np.uint64(a3) << np.uint64(48)))
            cmax = max(cmax, abs(c))
            rc = c - s - pic[a0] - pic[a1] - pic[a2] - pic[a3]
            neg = rc < 0.0
            negv[ng] = rc
            ng += np.int64(neg)
            xt[i] = 1.0 if neg else 0.0
    else:
        for i in range(no):
            j = opn[o0 + i]
            c = clo[j]
            cc[i] = c
            rc = c - s
            for k in range(nx + 1):
                pk = np.uint64(0)
                for t in range(4):
                    w = 4 * k + t
                    a = pos[memp[j, w]] if w < W else m
                    pk |= np.uint64(a) << np.uint64(16 * t)
                    rc -= pic[a]
                if k == 0:
                    cm[i] = pk
                else:
                    cx[i, k - 1] = pk
            cmax = max(cmax, abs(c))
            neg = rc < 0.0
            negv[ng] = rc
            ng += np.int64(neg)
            xt[i] = 1.0 if neg else 0.0
    for q in range(ng):
        z += negv[q]
    return z, cmax


@njit(cache=_CACHE)
def _resid_packed(cm, cx, sup, ns, x, m, kk, r):  # pragma: no cover - compiled
    """:func:`_resid` in the packed layout: r[q] = 1 - (A x) at the q-th unit left; returns kk - sum(x). Covered
    members, the dummy and pad slots write place m, which nothing reads."""
    nx = cx.shape[1]
    for q in range(m):
        r[q] = 1.0
    tot = 0.0
    for q in range(ns):
        i = sup[q]
        xi = x[i]
        if xi != 0.0:
            tot += xi
            _take(cm, cx, i, nx, r, xi)
    return kk - tot


@njit(cache=_CACHE)
def _bound_packed(cc, cm, cx, no, pic, s, m, n, kk, rcl, W):  # pragma: no cover - compiled
    """:func:`_bound_fast` in the packed layout, at the multipliers by place (``pic``): the same bound and
    ``rcl``, bit for bit, since place m's multiplier is +0 as a covered unit's, the dummy's and a pad slot's are.
    ``W`` is the groups' width, whose rounding constant the general bound uses."""
    nx = cx.shape[1]
    gw = _gam(W + 6)
    s1, a1 = 0.0, 0.0
    for q in range(m):
        s1 += pic[q]
        a1 += abs(pic[q])
    s2, a2 = 0.0, 0.0
    for i in range(no):
        pk = cm[i]
        c = cc[i]
        rc = c - s
        ab = abs(c) + s
        p0 = pic[np.int64(pk & _M16)]
        p1 = pic[np.int64((pk >> np.uint64(16)) & _M16)]
        p2 = pic[np.int64((pk >> np.uint64(32)) & _M16)]
        p3 = pic[np.int64(pk >> np.uint64(48))]
        rc = rc - p0 - p1 - p2 - p3
        ab = ab + abs(p0) + abs(p1) + abs(p2) + abs(p3)
        for k in range(nx):
            pk = cx[i, k]
            p0 = pic[np.int64(pk & _M16)]
            p1 = pic[np.int64((pk >> np.uint64(16)) & _M16)]
            p2 = pic[np.int64((pk >> np.uint64(32)) & _M16)]
            p3 = pic[np.int64(pk >> np.uint64(48))]
            rc = rc - p0 - p1 - p2 - p3
            ab = ab + abs(p0) + abs(p1) + abs(p2) + abs(p3)
        lo = rc - (gw * ab + _ETA)
        rcl[i] = lo
        neg = lo < 0.0
        s2 = s2 + lo if neg else s2
        a2 = a2 - lo if neg else a2
    sk = s * kk
    L = s1 + sk + s2
    slack = _gam(n + no + 6) * (a1 + abs(sk) + a2) + _gam(np.int64(4)) * abs(L) + _ETA
    return L - slack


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
def _merge_new(sup, supj, ns, newp, nn, opn, o0):  # pragma: no cover - compiled
    """Merges the positions ``newp[:nn]`` into the support ``sup[:ns]`` (both increasing, disjoint) in place,
    from the end, and keeps each position's row in ``supj``; returns the new length."""
    a1, b1, k1 = ns - 1, nn - 1, ns + nn - 1
    while b1 >= 0:
        if a1 >= 0 and sup[a1] > newp[b1]:
            sup[k1] = sup[a1]
            supj[k1] = supj[a1]
            a1 -= 1
        else:
            sup[k1] = newp[b1]
            supj[k1] = opn[o0 + newp[b1]]
            b1 -= 1
        k1 -= 1
    return ns + nn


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
            pib, xt, xbar, v, vn, r0, r1, pit, act, actj, pf, kappa, sup, supj, ins, newp, negp, negv, cc, cm, cx,
            pic, pos, pak, gen, lam0, green, red, nred):
    """The volume algorithm over the open groups from (pi0, s0), at most T steps; the best multipliers go to pib.
    Returns (sigma, steps, groups priced). Stops once the bound reaches ``target``; an infinite target is replaced
    by the paper's moving one. Pricing skips the groups that cannot be negative (module docstring); with ``kappa``
    0 it prices every group at every step, and the iterates are the same for every ``kappa``. The step factor
    starts at ``lam0``, is multiplied by ``green`` (to at most 2) after a green step and by ``red`` after ``nred``
    red steps in a row while it is at least 0.0005 (:data:`STEP_START` and the constants after it).

    The open groups hold units left only, as in the tree, where a group with a covered unit is never open below the
    node that covered it. The members are padded with the dummy unit n (:func:`_padded`) and ``ul[:m]`` lists the
    units left in increasing order; the unit arrays have n + 1 entries, the dummy's last, and its multiplier is held
    at zero. The residual of the averaged primal and its update read only the support: the positions where ``xbar``
    or ``xt`` has been nonzero during the call, kept in increasing order in ``sup`` with their rows in ``supj``,
    marked in ``ins`` (all zero on entry and on return) and extended from the positions pricing takes for the first
    time (``newp``).
    Outside it both are exactly zero. The residual of the updated average is formed while the average is updated,
    into ``vn``, which the next step reads as ``v``; on return neither array holds a specified value. Pricing
    writes a pass's negative reduced costs to ``negv`` (and their positions to ``negp``) and adds them to z after
    the pass, in position order, so the pass itself has no branch on the data.

    With ``pak`` an integer and ``gen`` None (:func:`_layout`: at most 65,535 units) the call works in the packed
    layout. The first pricing copies each open group's lower cost to ``cc`` and its members to 64-bit words, each
    member as its unit's place in ``ul[:m]`` (``pos``), 16 bits a place: the first four places to ``cm[i]`` and any
    further places four to a word to the row ``cx[i]``, which has one word for each four places past the fourth
    (none at four members or fewer). Every later pass reads a group from those entries. The unit arrays ``pic``
    (the multipliers), ``pit``, ``pf``, ``r0``, ``r1``, ``v`` and ``vn`` are indexed by that place; place m stands
    for every covered unit, the dummy and each slot past the groups' width, its multiplier is +0 as theirs is, and
    no loop reads its residual. The multipliers go back to ``pib`` by unit on return; ``pit``, ``pf`` and ``r1`` hold
    their values by place. With ``pak`` None and ``gen`` an integer the unit arrays are indexed by unit. Each
    layout's code is under a test of its own token, so the call is compiled with one layout's passes alone.

    Every pass forms the same terms in the same order as the step with each pass written out over every open group
    and every unit, or adds terms that are exactly zero (the dummy's multiplier, a covered unit's, a slot's past the
    groups' width), so the iterates
    are that step's, bit for bit, in either layout: subtracting +0 leaves every number as it is, and adding +0 does
    too except that -0 + 0 is +0, which only the inner product a green step tests can meet, and it is only compared
    with zero. A select adds the terms a branch did; the residual's updates by 1.0 are integers, exact in any
    order; a maximum of absolute values is exact in any order; and the packed layout changes only where a value is
    read from. On the 174-geo Trimmed Match data the support is 0.05% of the open groups at the depth the proof
    works at."""
    W = memp.shape[1]
    for u in range(n + 1):
        pib[u] = 0.0
    for q in range(m):
        pib[ul[q]] = pi0[ul[q]]
    sb = s0 if kk > 0 else 0.0
    if pak is not None:
        for u in range(n + 1):
            pos[u] = m
            pic[u] = 0.0
        for q in range(m):
            pos[ul[q]] = q
            pic[q] = pib[ul[q]]
        zb, cmax0 = _price_first_packed(memp, clo, opn, o0, no, pic, sb, m, kk, xt, negv, cc, cm, cx, pos)
    if gen is not None:
        zb, cmax0 = _price_first(memp, clo, opn, o0, no, pib, sb, ul, m, kk, xt, negv)
    priced = no
    fixed_target = np.isfinite(target)
    if fixed_target and zb >= target:
        return sb, 0, priced
    tg = target if fixed_target else zb + 0.05 * abs(zb) + 1e-12
    ns = np.int64(0)
    for i in range(no):
        xbar[i] = xt[i]
        if xt[i] != 0.0:
            sup[ns] = i
            supj[ns] = opn[o0 + i]
            ns += 1
            ins[i] = 1
    pw = pib
    if pak is not None:
        pw = pic
    for u in range(n + 1):
        pf[u] = pw[u]
        r0[u] = pw[u]             # the previous trial point, for the step's move
        pit[u] = 0.0
        r1[u] = 0.0
        v[u] = 0.0
        vn[u] = 0.0
    lam, uu, reds = lam0, 0.1, 0
    z_check = zb
    steps = 0
    delta = 0.0                    # no pass yet: the first trial point gets one
    sf, pfmax, cmax = 0.0, 0.0, 0.0
    na = np.int64(0)
    sprev = sb
    if pak is not None:
        vs = _resid_packed(cm, cx, sup, ns, xbar, m, kk, v)
    if gen is not None:
        vs = _resid(memp, opn, o0, sup, ns, xbar, ul, m, kk, v)
    for t in range(1, T + 1):
        steps = t
        if kk <= 0 or (sb <= 0.0 and vs < 0.0):
            vs = 0.0
        norm = vs * vs
        if pak is not None:
            for q in range(m):
                norm += v[q] * v[q]
                vn[q] = 1.0        # the next residual starts from the unit rows' right-hand side
        if gen is not None:
            for q in range(m):
                u = ul[q]
                norm += v[u] * v[u]
                vn[u] = 1.0
        if norm <= 0.0:
            break
        st = lam * (tg - zb) / norm
        mv, mf, ptmax = 0.0, 0.0, 0.0
        sgt = max(sb + st * vs, 0.0) if kk > 0 else 0.0
        z0 = sgt * kk              # the units' part of z at the trial point, in the order pricing forms it
        if pak is not None:
            for q in range(m):
                p = pic[q] + st * v[q]
                pit[q] = p
                mv = max(mv, abs(p - r0[q]))
                mf = max(mf, abs(p - pf[q]))
                ptmax = max(ptmax, abs(p))
                r0[q] = p
                z0 += p
                r1[q] = 1.0
        if gen is not None:
            for q in range(m):
                u = ul[q]
                p = pib[u] + st * v[u]
                pit[u] = p
                mv = max(mv, abs(p - r0[u]))
                mf = max(mf, abs(p - pf[u]))
                ptmax = max(ptmax, abs(p))
                r0[u] = p
                z0 += p
                r1[u] = 1.0
        move = W * mv + abs(sgt - sprev)
        sprev = sgt
        if _may_skip(W, mf, abs(sgt - sf), delta, cmax, pfmax, sf, ptmax, sgt):
            if pak is not None:
                zt, vt, nn = _price_act_packed(cc, cm, cx, na, pit, sgt, z0, kk, xt, r1, act, ins, newp, negp, negv)
            if gen is not None:
                zt, vt, nn = _price_act(memp, clo, na, pit, sgt, z0, kk, xt, r1, act, actj, ins, newp, negp,
                                        negv)
            priced += na
        else:
            delta = kappa * move
            if pak is not None:
                for q in range(m):
                    pf[q] = pit[q]
                zt, vt, na, nn = _price_full_packed(cc, cm, cx, no, pit, sgt, z0, kk, xt, r1, act, delta, ins, newp,
                                                    negp, negv)
            if gen is not None:
                for q in range(m):
                    pf[ul[q]] = pit[ul[q]]
                zt, vt, na, nn = _price_full(memp, clo, opn, o0, no, pit, sgt, z0, kk, xt, r1, act, actj, delta,
                                             ins, newp, negp, negv)
            cmax, pfmax = cmax0, ptmax
            priced += no
            sf = sgt
        ns = _merge_new(sup, supj, ns, newp, nn, opn, o0)
        num, den, d = 0.0, 0.0, 0.0
        if pak is not None:
            for q in range(m):
                dd = r1[q] - v[q]
                num -= v[q] * dd
                den += dd * dd
                d += v[q] * r1[q]
        if gen is not None:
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
                if pak is not None:
                    _take(cm, cx, i, cx.shape[1], vn, xi)
                if gen is not None:
                    j = supj[q]
                    for w in range(W):
                        vn[memp[j, w]] -= xi
        if zt > zb:
            if d >= 0.0:
                lam = min(lam * green, 2.0)
            if pak is not None:
                for q in range(m):
                    pic[q] = pit[q]
            if gen is not None:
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
    if pak is not None:
        for q in range(m):
            pib[ul[q]] = pic[q]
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
    slack = _gam(n + no + 6) * (a1 + abs(sk) + a2) + _gam(np.int64(4)) * abs(L) + _ETA
    return L - slack


@njit(cache=_CACHE)
def _bound_fast(memp, clo, opn, o0, no, pi, s, ul, m, n, kk, rcl):  # pragma: no cover - compiled
    """:func:`_bound_at` over the padded members (the dummy unit's multiplier is +0, so it subtracts and adds
    nothing) and the units left ``ul[:m]`` (the units :func:`_bound_at`'s mask test passes, in the same order),
    the negative lower ends added by select: the same bound and ``rcl``, bit for bit."""
    W = memp.shape[1]
    gw = _gam(W + 6)
    s1, a1 = 0.0, 0.0
    for q in range(m):
        u = ul[q]
        s1 += pi[u]
        a1 += abs(pi[u])
    s2, a2 = 0.0, 0.0
    for i in range(no):
        j = opn[o0 + i]
        c = clo[j]
        rc = c - s
        ab = abs(c) + s
        for w in range(W):
            u = memp[j, w]
            rc -= pi[u]
            ab += abs(pi[u])
        lo = rc - (gw * ab + _ETA)
        rcl[i] = lo
        neg = lo < 0.0
        s2 = s2 + lo if neg else s2
        a2 = a2 - lo if neg else a2
    sk = s * kk
    L = s1 + sk + s2
    slack = _gam(n + no + 6) * (a1 + abs(sk) + a2) + _gam(np.int64(4)) * abs(L) + _ETA
    return L - slack


@njit(cache=_CACHE)
def _low(x, ax, m):  # pragma: no cover - compiled
    """A lower bound on a sum of m terms computed as x, with ax the sum of their magnitudes."""
    return x - (_gam(m + 2) * ax + _gam(np.int64(2)) * abs(x) + _ETA)


@njit(cache=_CACHE)
def _up(x, ax, m):  # pragma: no cover - compiled; tested directly
    """An upper bound on a sum of m terms computed as x, with ax the sum of their magnitudes."""
    return x + (_gam(m + 2) * ax + _gam(np.int64(2)) * abs(x) + _ETA)


@njit(cache=_CACHE)
def _budget_low(base, r, m):  # pragma: no cover - compiled; tested directly
    """A lower bound on ``base`` plus the exact sum of the m non-negative terms that summed left to right to r."""
    return _low(base + r, abs(base) + r, m + 1)


@njit(cache=_CACHE)
def _budget_cut(tgt, base, r, m):  # pragma: no cover - compiled; tested directly
    """A double at or above tgt - base - s, with s the exact sum of the m non-negative terms that summed left to right
    to r: a further term at or above it brings ``base``, the m terms and itself to ``tgt`` or past it, exactly."""
    s = _low(r, r, m)
    return _up(tgt - base - s, abs(tgt) + abs(base) + abs(s), np.int64(3))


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


@njit(cache=_CACHE, nogil=True)
def _tree(mem, gm, clo, cup, n, k, pi0, s0, best0, T,  # pragma: no cover - compiled; checked through search
          fix, node_limit, prog, every, kappa, rel, ab, tcap, tstart, work_limit, path, allow, lam0, green, red, nred,
          budget, rcp, Lr, pak, gen):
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

    ``pak`` and ``gen`` are the layout tokens of :func:`_layout`, one of them None, handed to the volume step and
    read by the bound pass; the tree is compiled with one layout's passes alone.

    Returns (status, best, design positions, nodes, lowest leaf lower bound, work, replayed, fdep, fpath, foff,
    fcand, counts): ``nodes`` the nodes placed at and below the path's end and ``replayed`` those placed along it;
    when the tree stops at a limit, its frontier, the subtrees it has not searched, deepest first (the order the tree
    would have taken them in): entry q is the path ``fpath[q, :fdep[q]]`` and the candidates
    ``fcand[foff[q]:foff[q + 1]]`` left at its end, the frontier empty when the tree ends; and the prune counts
    (module docstring), a row a depth and a column each of :data:`COUNT_NAMES`. They count the nodes placed at and
    below the path's end and the nodes bounded below it, and the node at its end when ``allow`` is empty: the nodes
    along the path, and the node at its end when ``allow`` holds its candidates, replay nodes an earlier task
    counted."""
    C, W = mem.shape
    Wd = gm.shape[1]
    D = n // 2 + 2
    base = prog[P_TOTAL]
    pr = np.zeros((D + 1, _COLUMNS), dtype=np.int64)   # the prune counts (module docstring), a row a depth
    own_end = allow.size == 0                 # the node at the path's end chooses its own candidates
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
    supj = np.empty(C, dtype=np.int64)        # the support's rows (S)
    sup = np.empty(C, dtype=np.int64)         # the volume step's support (_volume), its marks and its new entries
    ins = np.zeros(C, dtype=np.int8)
    newp = np.empty(C, dtype=np.int64)
    negp = np.empty(C, dtype=np.int64)
    negv = np.empty(C)
    cc = np.empty(C)
    cm = np.empty(C, dtype=np.uint64)
    cx = np.empty((C, max(memp.shape[1] - 1, 0) // 4), dtype=np.uint64)  # places past the fourth, four a word
    pic = np.empty(n + 1)
    pos = np.empty(n + 1, dtype=np.int64)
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
            a = cbuf[coff[d] + cpos[d]]
            cpos[d] += 1
            if d >= plen:
                nodes += 1
            else:
                replayed += 1
            inc = np.int64(d >= plen)          # a forced step replays an earlier task's placement: not counted
            if nodes % every == 0:
                prog[P_NODES] = nodes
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
                    pr[d + 1, _DESIGN] += inc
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
                else:
                    pr[d + 1, _SHORT] += inc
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
                        pr[dk, _TABLE] += inc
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
                    pr[d + 1, _BUDGET] += inc
                    continue
            need = off[d] + nopen[d] + nopen[d]
            if need > buf.size:                # grow the open-group stack for the child's list
                nb = np.empty(2 * need, dtype=np.int64)
                nb[:buf.size] = buf
                buf = nb
            o1 = off[d] + nopen[d]
            work += nopen[d]
            pr[d + 1, _LISTED] += inc * nopen[d]
            m = 0
            if budget:                         # the groups that fit and that the path's budget leaves
                thr = _budget_cut(tgt, Lr, rnew, d + 1)
                nk = 0                         # the groups the budget leaves, whether they fit or not
                if Wd == 1:                    # kept by moving past it, as below, both tests without a branch
                    ga = gm[a, 0]
                    for i in range(nopen[d]):
                        j = buf[off[d] + i]
                        buf[o1 + m] = j
                        kb = np.int64(rcp[j] < thr)
                        m += np.int64((gm[j, 0] & ga) == np.uint64(0)) & kb
                        nk += kb
                elif Wd == 2:                  # two words: the same, both tests without a branch
                    ga0 = gm[a, 0]
                    ga1 = gm[a, 1]
                    for i in range(nopen[d]):
                        j = buf[off[d] + i]
                        buf[o1 + m] = j
                        kb = np.int64(rcp[j] < thr)
                        m += np.int64(((gm[j, 0] & ga0) | (gm[j, 1] & ga1)) == np.uint64(0)) & kb
                        nk += kb
                else:
                    for i in range(nopen[d]):
                        j = buf[off[d] + i]
                        if rcp[j] < thr:
                            nk += 1
                            clash = False
                            for w in range(Wd):
                                if gm[j, w] & gm[a, w] != np.uint64(0):
                                    clash = True
                                    break
                            if not clash:
                                buf[o1 + m] = j
                                m += 1
                pr[d + 1, _RULED_OUT] += inc * (nopen[d] - nk)
            elif Wd == 1:                      # one word: each group is written and kept by moving past it
                ga = gm[a, 0]
                for i in range(nopen[d]):
                    j = buf[off[d] + i]
                    buf[o1 + m] = j
                    m += 1 if (gm[j, 0] & ga) == np.uint64(0) else 0
            elif Wd == 2:
                ga0 = gm[a, 0]
                ga1 = gm[a, 1]
                for i in range(nopen[d]):
                    j = buf[off[d] + i]
                    buf[o1 + m] = j
                    m += np.int64(((gm[j, 0] & ga0) | (gm[j, 1] & ga1)) == np.uint64(0))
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
                pr[d + 1, _EMPTY] += inc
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
        # bound the node at depth d, counted unless it replays a node an earlier task bounded
        incb = np.int64(d > plen or (d == plen and own_end))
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
        s_out, steps, priced = _volume(memp, clo, buf, off[d], nopen[d], ul, mu, n, kk, pin, s_in, target, T,
                                   pib, xt, xbar, v, vn, r0, r1, pit, act, actj, pf, kappa, sup, supj, ins, newp,
                                   negp, negv, cc, cm, cx, pic, pos, pak, gen, lam0, green, red, nred)
        if pak is not None:
            L = _bound_packed(cc, cm, cx, nopen[d], pic, s_out, mu, n, kk, rcl, memp.shape[1])
        if gen is not None:
            L = _bound_fast(memp, clo, buf, off[d], nopen[d], pib, s_out, ul, mu, n, kk, rcl)
        work += priced + nopen[d]
        pr[d, _OPEN] += incb * nopen[d]
        tot = L + f_lo
        tot = tot - (_gam(np.int64(2)) * abs(tot) + _ETA)
        ncand[d] = 0
        cpos[d] = 0
        if tot >= tgt:
            if steps == 0:                     # pruned at the multipliers it started from, its parent's
                pr[d, _PARENT] += incb
            else:
                pr[d, _STEPS] += incb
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
                    tj = tj - (_gam(np.int64(3)) * (abs(L) + lo + abs(f_lo)) + _ETA)
                    if tj >= tgt:
                        continue
                buf[off[d] + m] = buf[off[d] + i]
                m += 1
            pr[d, _FIXED] += incb * (nopen[d] - m)
            nopen[d] = m
        for u in range(n):
            cnt[u] = 0
        for i in range(nopen[d]):
            j = buf[off[d] + i]
            for w in range(W):
                u = mem[j, w]
                if u >= 0:
                    cnt[u] += 1
        g0, cmin = np.int64(-1), C + 1
        for u in range(n):
            if _has(unc[d], u) and cnt[u] < cmin:
                cmin, g0 = cnt[u], u
        if cmin == 0:                          # a unit nothing fits
            pr[d, _STRANDED] += incb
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
        pr[d, _BRANCHED] += incb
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
    return status, best, design[:dsize].copy(), nodes, lowest, work, replayed, fdep, fpath, foff, fcand, pr


def _rounds(threads: int, mem, gm, clo, cup, n, k, pi0, s0, best0, T, fix, node_limit, prog, kappa, rel, ab, tcap,
            tstart, work_limit, rules, budget=False, rcp=None, Lr=0.0):
    """The tree of :func:`_tree` searched as a queue of tasks in rounds, on ``threads`` threads: ``(status, best,
    design positions, nodes, lowest leaf lower bound, work, counts)`` as :func:`_tree` returns them, the counts
    summed over the tasks.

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
    ``work`` alone, and in no count, so each node is counted once over the rounds, as in the serial tree. Every
    task has a progress array and a covered-set table of its own; ``prog`` is written after each round (nodes,
    total and incumbent). ``budget``, ``rcp`` and ``Lr`` are the path budget's, as :func:`_tree`
    reads them, the same for every task."""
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
    counts = np.zeros((n // 2 + 3, _COLUMNS), dtype=np.int64)

    rcp = _NO_RC if rcp is None else rcp
    lay = _layout(mem.shape[1], n)

    def run(task, bound, cap, wcap):
        return _tree(mem, gm, clo, cup, n, k, pi0, s0, bound, T, fix, cap, cover.new_progress(), 1 << 62, kappa,
                     rel, ab, tcap, tstart, wcap, task[0], task[1], *rules, budget, rcp, Lr, *lay)

    with ThreadPoolExecutor(max_workers=int(threads)) as pool:
        while tasks:
            left = int(node_limit) - nodes
            if left <= 0 or work >= work_limit:
                status = 1
                break
            wleft = work_limit - work
            count = min(tasks_max, len(tasks), left, wleft)
            cap = min(cap_max, left // count)
            wcap = wleft if work_limit == _WORK_NONE else wleft // count
            batch, tasks = tasks[:count], tasks[count:]
            outs = list(pool.map(lambda task, b=best: run(task, b, cap, wcap), batch))
            new = []
            for st, up, pos, nd, low, wk, _, fdep, fpath, foff, fcand, pr in outs:
                nodes += int(nd)
                work += int(wk)
                counts += pr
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
    return status, best, design, nodes, lowest, work, counts


class Tally(NamedTuple):
    """A stage's prune counts: the trees it ran, the groups handed to them in all (each tree's ``keep``), and their
    counts summed (:data:`COUNT_NAMES`, a row a depth, the root's first)."""

    trees: int
    groups: int
    counts: np.ndarray


def tally(res: CoverSearch, groups: int) -> Optional[Tally]:
    """One search's counts as a stage's tally, the search handed ``groups`` groups; None when no tree ran."""
    counts = getattr(res, "counts", None)
    return None if counts is None else Tally(1, int(groups), counts)


def add_tally(a: Optional[Tally], b: Optional[Tally]) -> Optional[Tally]:
    """The tally of two stages' trees: trees and groups added, counts added depth by depth (a pool of more units
    has more depths); either None for none."""
    if b is None:
        return a
    if a is None:
        return b
    rows = max(a.counts.shape[0], b.counts.shape[0])
    counts = np.zeros((rows, _COLUMNS), dtype=np.int64)
    counts[:a.counts.shape[0]] += a.counts
    counts[:b.counts.shape[0]] += b.counts
    return Tally(a.trees + b.trees, a.groups + b.groups, counts)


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
    :class:`.cover.CoverSearch` with ``stage="volume"`` and the tree's prune counts in ``counts`` (module docstring;
    None when ``keep`` is empty and no tree runs). ``progress`` (:func:`.cover.new_progress`) receives the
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
        args = (mem, _group_masks(mem, _words(n)), np.ascontiguousarray(pool.cost_lo[keep], dtype=float),
                np.ascontiguousarray(pool.cost_up[keep], dtype=float), n, int(k),
                np.ascontiguousarray(root.pi, dtype=float), float(max(root.sigma, 0.0)), float(best_up), steps,
                bool(fix), int(node_limit), prog)
        tail = (kap, float(rel_gap), float(abs_gap), tcap, int(TABLE_START), wlim)
        if bud is None:
            path_budget = (False, _NO_RC, 0.0)
        else:
            path_budget = (True, np.ascontiguousarray(np.maximum(bud[0][keep], 0.0)), bud[1])
        if threads is None:
            out = _tree(*args, max(int(PROGRESS_EVERY), 1), *tail, _NONE, _NONE, *rules, *path_budget,
                        *_layout(mem.shape[1], n))
            (st, upper, pos, nodes, lowest, work), counts = out[:6], out[11]
        else:
            st, upper, pos, nodes, lowest, work, counts = _rounds(threads, *args, *tail, rules, *path_budget)
        res = CoverSearch("node_limit" if st else "proved", keep[pos], float(upper),
                          float(min(cover.gap_target(float(upper), float(rel_gap), float(abs_gap)), lowest)),
                          int(nodes), stage="volume", work=int(work), counts=counts)
    prog[cover.P_NODES] = float(res.nodes)
    prog[cover.P_TOTAL] = base + float(res.nodes)
    prog[cover.P_INCUMBENT] = res.upper
    prog[cover.P_LOWEST] = res.lower
    prog[cover.P_DONE] = 1.0
    return res
