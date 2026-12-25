"""An exact-cover search that proves PANGEO's exact design without a MIP.

The design is an exact cover of an arm's units by groups (:mod:`.columns`), the cheapest cover with at least ``k``
groups. The search enumerates covers depth first, in the order of Knuth's Algorithm X ("Dancing links", in
*Millennial Perspectives in Computer Science*, Palgrave, 2000, 187-214): at each node it branches on the uncovered
unit with the fewest groups that still fit, and tries those groups in order of cost.

Each unit's count of the groups that still fit is kept as the search goes, as Knuth keeps the size S of each column
of his links (arXiv:cs/0011047v1, pp. 5-6: covering a column takes each row it removes off the sizes of that row's
other columns, and uncovering puts them back in the reverse order). Placing a group closes every open group that
meets it and takes each closed group off its units' counts; stepping back reopens them, the last closed first. A
node then reads the unit it branches on from the counts, where it tested the groups of each uncovered unit against
the covered units, and a candidate is checked by one flag. The rule is the same (the fewest groups, the first unit on
a tie), so the search visits the same nodes in the same order and returns the same design. On twelve arms (seasonal
panels of 32 to 60 markets and four 32-market windows of the GeoLift panel, at Q = 2 and 3, one thread) the start
search found the same designs in the same node counts in 0.10 to 0.23 of its former time, 3.0 s against 18.5 s in
all.

Pruning uses the root duals. For duals :math:`\\pi` on the cover rows and :math:`\\sigma \\ge 0` on the cardinality
row, every group's cost is :math:`c_G = \\bar c_G + \\sum_{i \\in G} \\pi_i + \\sigma`, so a partial design with
chosen groups :math:`P` and uncovered units :math:`U`, completed by :math:`r` more groups, costs at least

.. math::

   \\sum_{G \\in P} c_G + \\sum_{i \\in U} \\pi_i + r\\,(\\sigma + \\min_G \\bar c_G),

and :math:`r` lies between :math:`\\max(\\lceil |U| / 2Q \\rceil, k - |P|)` and :math:`\\lfloor |U| / 2 \\rfloor`,
so the bound takes the smaller of the two ends. That is the Lagrangian bound of the remaining set-partitioning
problem at the root duals (Conforti, Cornuejols and Zambelli, "Integer Programming", Springer GTM 271, 2014,
Proposition 8.1, p. 322, with Remark 8.6, p. 324, for the cover rows, which are equalities). A partial design
whose bound reaches the best design's upper bound is pruned.

Rigour. Groups are pruned on the lower bounds of their exact costs and designs are kept on their upper bounds
(:class:`.columns.ColumnPool`), and each bound is compared with its own floating-point error subtracted: a sum of
at most 2n + 8 terms carries at most :math:`\\gamma_{2n+8}` relative error (Higham, "Accuracy and Stability of
Numerical Algorithms", 2nd ed., SIAM, 2002, Lemma 3.1; Rump, Acta Numerica 19 (2010) 287-449, Theorem 2.1). A search
that ends under its node cap has seen every design over the groups searched whose bound is below the best upper
bound, so the least of that bound and the lowest leaf's lower bound is a rigorous lower bound on the optimum over
those groups. The groups left out have reduced cost above :math:`z - L` for the start design's upper bound
:math:`z` (reduced-cost fixing, :mod:`.columns`), so they are in no cheaper design.

Start. A first search over the ``START_PER_UNIT`` n groups of least reduced cost, capped at ``START_NODE_LIMIT``
nodes, gives a design whose upper bound sets the reduced-cost margin for the proof search. A window that holds no
design (its search finished and found none) is widened ``START_GROWTH``-fold and searched again, up to the whole
pool: at Q = 4 the first window can cover
every unit and hold no exact cover (a 24-geo seasonal arm's 960 groups, proved empty in 614 nodes), and a proof
search with no incumbent keeps every group (1.27 million there, 666 s).

Set-up. Before its first node a search lists each unit's groups by cost and indexes its cliques. The lists come from
one stable sort of the groups' costs and one counting pass over their units (:func:`_lists`), where they took a sort
of every (unit, group) pair; the clique arrays are built from the cliques' members and not from every group searched
(:func:`_clique_arrays`). A search given no node to place, which is what the exact path asks for between the start
search and the proof by default, is answered from the units' counts, with no list and no kernel
(:func:`_first_node`). The results are the same in every field. On the groups of one simulated 40-market arm at Q = 3,
one thread, best of three on one core, the seconds before and after were, over 409,600 groups, 1.15 and 0.014 for a
search of no node and 1.11 and 0.17 for a search of one; over all 4,598,438 groups, 11.8 and 0.031, and 13.2 and 2.3.

Measured on simulated seasonal panels (one arm, 42 estimation periods, single-threaded), the search proved the optimum
in 1.6 s against 21.3 s for the MIP loop at 24 markets and Q = 3, 2.9 s against 47.7 s at 28 and 10.9 s against
76.6 s at 32; at Q = 2, 0.10 s against 5.4 s at 30 markets. At Q = 2 with 50 markets the proof needed 10 million
nodes even from the optimum, and lost to the MIP loop (32.8 s against 24.4 s): the root bound was 8.4% below the
optimum and the search's bound does not tighten with depth, where HiGHS re-solves the LP and adds cuts at every node.
The quick search's cap, ``SEARCH_QUICK_LIMIT``, bounds what such a panel costs before the first MIP: at 1.5
million nodes, 8.2 s at 40 markets and 8.6 s at 50, against MIP loops of 18.7 s and 27.0 s, while Q = 3 at 32
markets still proves under it (1.38 million nodes). The proof that follows, from the better of the quick
search's design and the first window's, gets ``SEARCH_NODE_LIMIT``, 200 million nodes: it proved
that 50-market arm in 34.7 s against 42.1 s for the MIP loop, and a 40-geo Q = 3 arm in 1,082 s, where the MIP
loop's fifth MIP passed 1,800 s. A search stopped by the cap does not hand its design to the MIP loop:
on the 50-market arm, adding it to the first MIP's groups made HiGHS take 58 to 64 s over the same groups, against
26 to 29 s without it, and at 40 markets it changed nothing.

Defaults. The exact path runs the start search alone before the proof: the quick search past the start and the first
window's search are off (``SEARCH_QUICK_LIMIT`` and ``WINDOW_NODE_LIMIT`` are 0). The measurement below was made with
POPMUSIC improving the design the proof starts from (:mod:`.popmusic`); the proof now starts from the start search's
design as it is, measured on these defaults (:func:`.columns.solve_exact`). Measured with the exact path's log on
59 arms, one thread
each: seasonal panels of 24 to 50 markets at Q = 2, 24 to 40 at Q = 3 and 24 at Q = 4, planted designs at 64
markets, and arms of 32 to 48 markets of the Masini and Medeiros retail panel. Every arm was proved at the same
optimum four ways; the start alone took 333 s in all, against 802 s with the quick search at 1.5 million nodes and
the window at 20 million, 672 s without the window, and 443 s with caps of 200,000 and 1 million. On the five
50-market Q = 2 seasonal arms the window was added for it took 2.1 to 6.2 s, against 2.8 to 16.3 s. Two arms took
longer (1.2 to 3.4 s and 1.6 to 3.7 s): there the quick search proved the arm, and POPMUSIC then ran on a design
already optimal. One arm whose start held no design went to the MIP loop, in 5.4 s against 73 s. On seven
75-airport Q = 2 arms the start alone took 767 s against 1,381 s.

The streamed solver (:func:`.streamed.solve_streamed`) runs its start search alone before the proof as well
(``STREAMED_QUICK_LIMIT`` is 0). It runs the proof before POPMUSIC, and a quick search of 1.5 million nodes past the
start search was kept for it; measured on six seasonal arms at Q = 3 (52 markets with seeds 0, 1 and 2 and with an
AR(1) factor, 56 and 60 markets with seed 0; one core, every library on one thread), that search never found a design
below the better of the start search's and the start design the solver is given, so the proof started from the same
design with the search on and off and everything after it ran the same. The search took 4.2 to 359 s, the most where
the start search found no design: it then searched every survivor (0.7 to 2.5 million groups) with no cost to stay
under. Without it the solves took 2.4% to 52% less time: 32%, 52% and 32% at 52, 56 and 60 markets with seed 0, where
it was the longest stage. A full solve at 52 markets without it placed the same 453,405 proof nodes in 155.9 s,
against 205.5 s with it. On the six windows of the Trimmed Match replication (174 geos at Q = 2, 1.7 to 7.2 million
of 37.8 million groups surviving) the search's design cost 1.30 to 1.56 times the start design's, so it started no
proof there either; it took 5.5 to 107 s a window, against 4.4 to 14.3 s for the start search alone.

Measured again once the solver started from the side-means design (:mod:`.side_means`) and found its survivors by the
set join (:mod:`.set_join`), on nine arms of 60 markets at Q = 3 (the seasonal panel with a random-walk and an AR(1)
factor, and the planted panel, seeds 0 to 2; one core, every library on one thread, both versions of an arm in the
same window), the search again found no design below the proof's start. Without it every arm gave the same design,
bound and gap with 1.5 million fewer nodes, in 1% to 31% less time; at seed 0 with the AR(1) factor, on an empty numba
cache, 6% to 8% less. At 160 and 211 markets at Q = 2 (seasonal, seed 0), where the search's design (13.08 and 16.85)
had been below the automatic strata's start (14.50 and 20.31), the side-means start costs 12.02 and 14.74 and the
search's design, after 1.7 million nodes over 1.4 and 5.8 million survivors, 12.07 and 17.11.

The streamed solver was handed the side-means start with nothing saying where it came from, and ran the start search a
second time, over the survivors of that start's cutoff. The survivors hold groups the start's candidate groups lack,
so the second search can return another design. Measured on nine arms at Q = 3 whose markets' levels are spread by a
lognormal factor (52 and 60 markets of the seasonal panel, the largest market 6.2 to 24.3 times the median; one core,
every library on one thread, the two versions of an arm run alternately in both orders), it returned the start's own
design on five arms, the start's design from before its POPMUSIC passes on one, and a design below the start on three,
by 0.015%, 0.21% and 1.76%. From the start itself the proof placed the same nodes on the six, and on the three 2,207
against 191, 8,860 against 3,155 and 7,570 against 3,484: 0.2, 15.0 and 0.8 s more of proof, against 6.4, 103.7 and
2.7 s for the searches that would have saved them. Eight of the arms took 519 s in all without the second search, over
four runs each, against 592 s with it. The ninth, whose start came from a widened window and whose 4.5 million
survivors the second search covered up to its node cap, took 77 and 87 s against 169 and 175 s, at a peak of 1.8 GB
against 2.9 GB. Every arm was proved at the same optimum both ways. On twelve arms with no spread in levels (52 and 60
markets, the start 14.5% to 31.3% above the bound) the second search took 0.9 to 2.3 s and returned the start's own
cost on six and no design on six. Two cheaper forms of it were measured and neither is used. One window of the 40 n
survivors of least reduced cost, searched for a design below the start, found none on any of the 21 arms. The windows
grown as the start search grows them, each searched under the start's cost, took 17.7 s on the eight arms where the
second search took 15.9 s, and on the ninth 23 s for no design. So a start the start search has been run for
(``start_searched`` of :func:`.streamed.solve_streamed`) and that the cutoff keeps goes to the proof, and the start
search runs over the survivors only for a start of another origin or one the cutoff cut.

A start design can be cut: when more groups survive its cost than the column limit holds, the cutoff falls below it
(:func:`.streamed.cutoff_for`) and can drop a group of it. The proof can then start only from the start search's
design, and when that search finds none the arm would end at the given start with no proof, so a cut start keeps the
quick search's old budget (``STREAMED_CUT_START_LIMIT``). On 64 small arms whose start the lowered cutoff cut (10 to 14
markets at Q = 2 and 3, the seed partition as the start), the start search alone gave the designs that budget gave,
with bounds equal to 3e-14 relative. With the start search made to end without a design, as it did on the seed-0 arms
above and on five of the six Trimmed Match windows, it returned the given start (152 to 436) on 43 of them, where the
budget found designs within 7.2% of the optimum, 37 at it; on the other 21 the survivors held no design.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
from numba import njit

from ...exceptions import MlsynthConfigError

#: Compiled code is cached on disk only under this module name (see :mod:`.columns`).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.cover"
_CACHE = __name__ == CANONICAL_NAME

#: The proof after the quick search stops after this many nodes and the MIP loop takes over. A 40-geo Q = 3 seasonal
#: arm's proof placed 66.7 million (1,082 s, one thread); at 1.5 million it went to the MIP loop, whose fifth MIP
#: passed 1,800 s.
SEARCH_NODE_LIMIT = 200_000_000
#: The plain stage of that proof (columns._search_gated) places at most this many nodes before the re-optimised
#: search takes over. Its budget is the children's column count, which grows with the arm: 16.6 million nodes
#: (273 s) on the 40-geo Q = 3 arm, proving nothing, where every arm whose plain stage proved did so within this.
PLAIN_STAGE_LIMIT = 1_500_000
#: The proof (columns._search_from) is the volume-bound tree (.vtree), which places at most this many nodes, and at
#: most the search node limit, before the MIP loop takes over. Its nodes cost more than the plain search's and prune
#: far more: proving a 40-geo Q = 3 seasonal arm from the optimum took 97 thousand (17.5 s, one thread), where the
#: gated search took 48 million (573 s).
VOLUME_NODE_LIMIT = 5_000_000
#: A proof stopped by its cap is followed by the iterative cutoff (columns._certify), which places at most this many
#: nodes over its rounds and returns the best design with the bound it proved when they run out (``certify_node_limit``
#: on the exact path; 0 leaves the capped proof to the MIP loop). At 120 geos and Q = 2 a node costs about 160 us, so
#: this is about 30 minutes; there the rounds proved +4.06% over the root bound within 1.3 million nodes.
CERTIFY_NODE_LIMIT = 12_000_000
#: The iterative cutoff's whole step: step i searches below the root bound times (1 + CERTIFY_STEP)^i. At 120 geos
#: and Q = 2 each 1% step cost 12 to 14 times the nodes of the one before (503, 7,065, 87,963, 1.2 million).
CERTIFY_STEP = 0.01
#: When the two rounds before it predict that the next whole step does not fit what is left of the budget, the round
#: searches below the cutoff predicted to use this share of it (columns._fit_exponent), so it finishes when its cost
#: is up to 1.25 times the prediction. A fitted round that is stopped proves what the whole step would have proved
#: when stopped, nothing, so the share trades the height of the cutoff against the chance of finishing; and a
#: fitted round gives up a proof only when the optimum lies between its cutoff and the highest the budget could
#: finish, ln(1 / CERTIFY_FIT) / ln(ratio) whole steps apart, which a larger share narrows. On seasonal
#: Q = 2 arms of 40 to 120 geos the log of the cost ratio of consecutive whole steps moved by at most 0.16 from one
#: step to the next once a step placed 300 nodes (a factor of 1.17), and at a share of 0.5 four fitted rounds cost
#: between 0.92 and 1.02 times their prediction. The same share sizes the round run in place of a whole step that
#: fits when no round is predicted to follow the step (columns._last_exponent): with a share phi and a cost that
#: grows g times a step, that round is above the step by at most ln(1 + phi) / ln(g) of a step.
CERTIFY_FIT = 0.8
#: Each round restarts the tree, so from the third on a round takes as many whole steps as its predicted cost allows
#: within this many times the last round's (columns._stretched). With every round at least this many times as dear as
#: the one before, the rounds below the last cost at most 1 / (CERTIFY_GROWTH - 1) of it in all (the geometric
#: series), 7% at 16. At 89 markets and Q = 3, where a whole step cost 1.3 to 2 times the one before, whole steps
#: spent three quarters of the rounds' time below the last. 1 takes one whole step a round.
CERTIFY_GROWTH = 16.0
#: The share of the certify rounds' node and work limits kept for one search below the best design's own cutoff, run
#: when the rounds end with the design unproved (columns._certify). The rounds search near the root bound, so between
#: their last cutoff and the design nothing is searched from the design found last, and a better design there was
#: missed. On seasonal arms of 120 markets, Q = 2, 42 design periods (seeds 1 to 6, one core each), a search of 2e10
#: visits below the design returned found a better one on seeds 2, 4, 5 and 6, by 1.1% to 1.6%, each within 100 s
#: of its start, and none on seeds 1 and 3; 2e10 is this share of the default work limit. The limits hold rounds and
#: search together: with the share kept, the certified gaps went from 4.92% to 4.00% (seed 2), 7.19% to 5.92% (4),
#: 5.17% to 3.91% (5) and 2.87% to 1.27% (6). 0 runs the rounds alone, with the whole limits, and no scout.
CERTIFY_CLOSING = 0.1
#: The reach of the round run with all that is left when no certify round can finish (columns._tail_exponent): its
#: cutoff is this many times 1 / ln g of a step above the last round's, g the growth a step of the budget that is
#: short, which is where that budget's predicted use is e to this power times its last. Measured, not derived: on 18
#: simulated arms of 60, 70 and 80 markets at Q = 2, 11 work limits each, the round ran in 59 runs and returned a
#: design in 22, 28, 35, 30 and 19 of them at 1, 1.5, 2, 2.5 and 3.
CERTIFY_TAIL = 2.0
#: Volume steps a node in the certify rounds (columns._certify); the scout and the closing search, which look for a
#: design, take vtree.ITERATIONS (50). A round is run to finish, and on one 120-market arm at Q = 2 proving 4% above L
#: took 1.18e10 group visits at 50 steps, 5.3e9 at 100 and 4.7e9 at 200. In the searches for a design the order is
#: the other way: at the same visits, 200 steps reach fewer nodes and found a worse design on two of four arms.
CERTIFY_ITERATIONS = 200
#: After a proof stopped by its cap, and before a proof no search of the solve holds a design for, POPMUSIC
#: (popmusic.improve) re-covers clusters of the design's groups exactly, placing at most this many nodes each time
#: (``popmusic_node_limit`` on the exact path; 0 skips it). A design a search holds starts the proof as it is
#: (columns.solve_exact gives the measurement). At 120 geos and Q = 2, run before the proof, it took the start design
#: from 10.033 to 8.991 with the whole budget, and the arm was returned within a certified gap of 3.87%.
POPMUSIC_NODE_LIMIT = 12_000_000
#: The search over the first window (columns._search_window) places at most this many nodes, and at most the search
#: node limit; 0, the default, skips it (Defaults, in the module docstring). The window of a 50-geo Q = 2 seasonal
#: arm took 1.0 million.
WINDOW_NODE_LIMIT = 0
#: The exact path's quick search places at most this many nodes past the start design (and at most the limit
#: above); 0, the default, runs the start alone (Defaults, in the module docstring).
SEARCH_QUICK_LIMIT = 0
#: The streamed solver's quick search over the survivors (streamed.solve_streamed) places at most this many nodes past
#: the start search (and at most the search node limit); 0, the default, runs the start search alone (Defaults, in the
#: module docstring). 1,500,000 restores the streamed path as it ran before.
STREAMED_QUICK_LIMIT = 0

#: The streamed solver's quick search when the cutoff, lowered to fit its column limit, cuts a group of the start design
#: it is given: at most this many nodes past the start search (and at most the search node limit), the budget every
#: arm had before ``STREAMED_QUICK_LIMIT`` went to 0. When the start search finds no design, the quick search's design
#: is then the only one the proof can start from (Defaults, in the module docstring).
STREAMED_CUT_START_LIMIT = 1_500_000
#: The start searches the START_PER_UNIT * n groups of least reduced cost, for at most START_NODE_LIMIT nodes, and
#: widens the window START_GROWTH-fold while it holds no design.
START_PER_UNIT = 40
START_NODE_LIMIT = 200_000
START_GROWTH = 4

_U = 2.0 ** -53
#: The underflow unit, the smallest positive subnormal: a product's absolute error below the normal range (Rump 2010,
#: eq. 2.3; see :mod:`.columns`).
_ETA = 2.0 ** -1074


#: The progress array (:func:`new_progress`) a caller may pass to :func:`search` to watch it run: its slots, by
#: index. The search writes the per-search slots every ``PROGRESS_EVERY`` nodes, from compiled code that releases
#: the GIL, so another thread can read them while it runs; it writes them all when it ends. Nothing is printed, and
#: the result does not depend on the array.
P_SEARCHES = 0      # searches started on this array
P_NODES = 1         # groups placed by the current (or last) search
P_TOTAL = 2         # groups placed by every search on this array
P_INCUMBENT = 3     # the current search's incumbent upper bound (inf before a design)
P_DEPTH = 4         # the depth of the node last written
P_ROOT_DONE = 5     # the root's branches started
P_ROOT_TOTAL = 6    # the root's branches
P_LOWEST = 7        # the lowest leaf lower bound seen (when the search ends, its ``lower``)
P_DONE = 8          # 1 once the current search has ended, 0 while it runs
PROGRESS_SLOTS = 9
PROGRESS_EVERY = 4096


def new_progress() -> np.ndarray:
    """A progress array for :func:`search`: counts at 0, no incumbent and no leaf yet."""
    prog = np.zeros(PROGRESS_SLOTS, dtype=np.float64)
    prog[P_INCUMBENT] = np.inf
    prog[P_LOWEST] = np.inf
    return prog


def _check_progress(progress) -> None:
    """Refuse anything but a writable, contiguous, one-dimensional float64 array of PROGRESS_SLOTS doubles."""
    if progress is None:
        return
    if not (isinstance(progress, np.ndarray) and progress.dtype == np.float64 and progress.ndim == 1
            and progress.size == PROGRESS_SLOTS and progress.flags.c_contiguous and progress.flags.writeable):
        raise MlsynthConfigError(
            "progress must be a writable, contiguous one-dimensional float64 array of "
            f"{PROGRESS_SLOTS} doubles (cover.new_progress()); got {type(progress).__name__}"
            + (f" of dtype {progress.dtype}, shape {progress.shape}" if isinstance(progress, np.ndarray) else ""))


def check_gap(rel_gap, abs_gap) -> None:
    """Refuse a gap the searches cannot honour: the relative gap a real number in [0, 1), the absolute gap a
    finite non-negative real."""
    for name, v in (("rel_gap", rel_gap), ("abs_gap", abs_gap)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(v)) or float(v) < 0.0:
            raise MlsynthConfigError(f"{name} must be a finite non-negative number; got {v!r}.")
    if float(rel_gap) >= 1.0:
        raise MlsynthConfigError(f"rel_gap must be below 1; got {rel_gap!r}.")


@njit(cache=_CACHE)
def gap_target(z, rel, ab):  # pragma: no cover - compiled; checked directly and through search
    """The target a search prunes against for an incumbent of upper bound z, a relative gap ``rel`` and an absolute
    gap ``ab``: z - max(rel |z|, ab), and z itself with no gap or when z is not finite. It never rises as z falls,
    so the target of the last incumbent is at most every target a node was pruned against."""
    if not (rel > 0.0 or ab > 0.0) or not np.isfinite(z):
        return z
    g = rel * abs(z)
    if ab > g:
        g = ab
    return z - g


def _gamma(k: int) -> float:
    """gamma_k = k u / (1 - k u), inflated past its own rounding."""
    return k * _U / (1.0 - k * _U) * (1.0 + 4.0 * _U)


@dataclass(frozen=True)
class CoverSearch:
    """The outcome of one search.

    Attributes
    ----------
    status : str
        ``"proved"`` when the search ended under its caps, ``"node_limit"`` when its node cap (or, for the volume
        tree, its work cap) stopped it.
    rows : np.ndarray
        Pool rows of the best design found below the incumbent bound passed in; empty when none was.
    upper : float
        A rigorous upper bound on that design's exact cost, or the incumbent bound when no design was found.
    lower : float
        When proved, a rigorous lower bound on every design over the groups searched: the least of ``upper`` and
        the lowest leaf's lower bound. Not a bound when the cap stopped the search.
    nodes : int
        Groups placed.
    stage : str or None
        For the second proof search (:func:`.columns._search_gated`), the stage that ended it: ``"plain"`` when
        the plain search proved within its budget, ``"reoptimised"`` when the re-optimised search ran. None for
        any other search.
    work : int
        For the volume tree (:func:`.vtree.search`), its work in group visits: the groups each bounded node's volume
        step priced and its bound pass read, and the open groups scanned to build each child's list. 0 for any
        other search.
    widened : int
        For the start design (:func:`start_design`), the times its window grew before the search this result came
        from: 0 where the first count of groups gave it, under either ranking. 0 for any other search.
    """

    status: str
    rows: np.ndarray
    upper: float
    lower: float
    nodes: int
    stage: Optional[str] = None
    work: int = 0
    widened: int = 0


@njit(cache=_CACHE, inline="always")
def _take(rows, col, gptr, gcols, gone, cnt, stack, top):  # pragma: no cover - compiled; tested directly
    """Places group ``col``: every open group that shares a unit with it (``col`` among them) is marked ``gone`` and
    pushed on ``stack`` from ``top``, and the count of each of its units drops by one, so ``cnt[u]`` stays the number
    of open groups that hold u (the groups ``gcols[gptr[u]:gptr[u + 1]]``). Returns the new top. These are the
    column sizes S of Knuth's Algorithm X, kept in arrays ("Dancing links", arXiv:cs/0011047v1, pp. 5-6)."""
    for t in range(rows.shape[1]):
        p = rows[col, t]
        if p < 0:
            break
        for q in range(gptr[p], gptr[p + 1]):
            h = gcols[q]
            if gone[h]:
                continue
            gone[h] = True
            stack[top] = h
            top += 1
            for s in range(rows.shape[1]):
                v = rows[h, s]
                if v < 0:
                    break
                cnt[v] -= 1
    return top


@njit(cache=_CACHE, inline="always")
def _restore(rows, gone, cnt, stack, top, to):  # pragma: no cover - compiled; tested directly
    """Undoes :func:`_take` down to ``to``: the groups pushed after it, the last first, are open again and each of
    their units' counts rises by one. Returns ``to``."""
    while top > to:
        top -= 1
        h = stack[top]
        gone[h] = False
        for s in range(rows.shape[1]):
            v = rows[h, s]
            if v < 0:
                break
            cnt[v] += 1
    return top


@njit(cache=_CACHE)
def _threshold(best_up, muS):  # pragma: no cover - compiled; checked through search
    """An upper bound on best_up + muS in exact arithmetic (best_up itself when muS is 0)."""
    if muS == 0.0:
        return best_up
    t = best_up + muS
    return t + 2.0 * _U * abs(t)


@njit(cache=_CACHE)
def _report(prog, nodes, base, best_up, depth, root_done, root_total):  # pragma: no cover - compiled
    prog[P_NODES] = nodes
    prog[P_TOTAL] = base + nodes
    prog[P_INCUMBENT] = best_up
    prog[P_DEPTH] = depth
    prog[P_ROOT_DONE] = root_done
    prog[P_ROOT_TOTAL] = root_total


@njit(cache=_CACHE, nogil=True)
def _cover(n, W, rows, size, lo, up, tlo, pisum, gptr, gcols, S0, absA0, sm, k, Q, best_up, g2,
           node_limit, unc, P0, R0, T0, kptr, kmem, mu, gkptr, gk, muS, gK, shifted,
           prog, rel, ab):  # pragma: no cover - compiled
    """Depth-first search over exact covers. Returns (status, nodes, best_up, lowest, best_path).

    ``lo`` are the (shifted) cost lower bounds the node bound sums, ``tlo`` the true ones the leaves' lower bounds
    sum, ``up`` the upper bounds the incumbent sums. Without a shift (``shifted`` False) ``lo`` is ``tlo`` and
    ``P0`` is ``T0``, so the running sum at a leaf is the true-cost sum, the same numbers added in the same order,
    and the leaf reads it; summing the path again at every leaf cost 22% of the search's time on a 32-geo arm. Cliques ``kptr``/``kmem`` (local rows) with duals ``mu`` are
    credited at a node with no chosen member (``gkptr``/``gk`` list each row's cliques) and no member that fits;
    nodes are pruned at the incumbent's gap target (:func:`gap_target` with ``rel`` and ``ab``) plus ``muS``. ``prog`` receives the counts every PROGRESS_EVERY nodes
    (:func:`new_progress`).

    ``gone`` marks the groups that no longer fit (they meet a placed group or a unit covered before the search) and
    ``cnt`` holds each unit's count of the open groups, kept by :func:`_take` at each placement and :func:`_restore`
    on the way back; ``soff[d]`` is the stack's top when depth d was entered, so the next sibling at d first reopens
    what the last one closed. The unit branched on is the first of the fewest open groups, as when the counts were
    taken by testing each group, so the nodes and their order are those of that search."""
    maxd = n // 2 + 1
    base = prog[P_TOTAL]
    Ud = np.zeros((maxd + 1, W), np.uint64)
    Pd = np.zeros(maxd + 1)
    Rd = np.zeros(maxd + 1)
    nK = kptr.size - 1
    hit = np.zeros(max(nK, 1), np.int64)     # chosen members of each clique on the current path
    last = np.full(maxd + 1, -1, np.int64)   # the row whose cliques are counted at each depth
    Sd = np.zeros(maxd + 1)
    Nd = np.zeros(maxd + 1, np.int64)
    Gd = np.zeros(maxd + 1, np.int64)
    Kd = np.zeros(maxd + 1, np.int64)
    path = np.zeros(maxd + 1, np.int64)
    best_path = np.full(maxd + 1, -1, np.int64)
    C = rows.shape[0]
    gone = np.zeros(C, np.bool_)             # groups that no longer fit: they meet a placed group or a covered unit
    cnt = np.zeros(n, np.int64)              # each unit's open groups, the counts the search branches on
    stack = np.empty(max(C, 1), np.int64)    # the groups each placement closed, the deepest last
    soff = np.zeros(maxd + 2, np.int64)      # the stack's top when each depth was entered
    top = 0
    for j in range(C):
        for t in range(rows.shape[1]):
            p = rows[j, t]
            if p < 0:
                break
            if not unc[p]:
                gone[j] = True
                break
        if not gone[j]:
            for t in range(rows.shape[1]):
                p = rows[j, t]
                if p < 0:
                    break
                cnt[p] += 1
    n0 = 0
    for i in range(n):
        if unc[i]:
            Ud[0, i >> 6] |= np.uint64(1) << np.uint64(i & 63)
            n0 += 1
    Sd[0] = S0
    Nd[0] = n0
    Pd[0] = P0
    Rd[0] = R0
    thr = _threshold(gap_target(best_up, rel, ab), muS)
    lowest = np.inf
    nodes = 0
    status = 0
    bc = 1 << 60
    g0 = -1
    for i in range(n):                       # the root branches on the uncovered unit with the fewest groups
        if not unc[i]:
            continue
        c = gptr[i + 1] - gptr[i]
        if c < bc:
            bc = c
            g0 = i
    if bc == 0:
        return 0, 0, best_up, lowest, best_path
    Gd[0] = g0
    Kd[0] = gptr[g0]
    root_total = gptr[g0 + 1] - gptr[g0]
    depth = 0
    while depth >= 0:
        top = _restore(rows, gone, cnt, stack, top, soff[depth])   # the groups the previous sibling closed
        if nK > 0 and last[depth] >= 0:      # the previous sibling's cliques are no longer chosen
            c0 = last[depth]
            for q in range(gkptr[c0], gkptr[c0 + 1]):
                hit[gk[q]] -= 1
            last[depth] = -1
        g = Gd[depth]
        if Kd[depth] >= gptr[g + 1]:
            depth -= 1
            continue
        col = gcols[Kd[depth]]
        Kd[depth] += 1
        if gone[col]:                        # it meets a group on the path
            continue
        nodes += 1
        if nodes > node_limit:
            status = 1
            break
        if nodes % PROGRESS_EVERY == 0:
            _report(prog, nodes, base, best_up, depth, Kd[0] - gptr[g0], root_total)
        if nK > 0:
            for q in range(gkptr[col], gkptr[col + 1]):
                hit[gk[q]] += 1
            last[depth] = col
        c1 = depth + 1
        P1 = Pd[depth] + lo[col]
        R1 = Rd[depth] + up[col]
        S1 = Sd[depth] - pisum[col]
        u1 = Nd[depth] - size[col]
        path[depth] = col
        if u1 == 0:                          # a design
            if c1 < k:
                continue
            if shifted:
                T1 = T0                      # the true cost bounds, summed at leaves only
                for t in range(c1):
                    T1 += tlo[path[t]]
            else:
                T1 = P1                      # the same sum: lo is tlo and P0 is T0
            leaf = T1 - g2 * (T1 + absA0)
            if leaf < lowest:
                lowest = leaf
            r_up = R1 + g2 * R1
            if r_up < best_up:
                best_up = r_up
                thr = _threshold(gap_target(best_up, rel, ab), muS)
                for t in range(c1):
                    best_path[t] = path[t]
                for t in range(c1, maxd + 1):
                    best_path[t] = -1
            continue
        r_lo = (u1 + 2 * Q - 1) // (2 * Q)   # groups still to place: at least ceil(u / 2Q) and k - c1
        if k - c1 > r_lo:
            r_lo = k - c1
        r_hi = u1 // 2
        if r_lo > r_hi:
            continue
        rt = r_lo * sm if r_lo * sm < r_hi * sm else r_hi * sm
        lb = P1 + S1 + rt
        margin = g2 * (P1 + absA0 + r_hi * abs(sm)) + _ETA             # rt's product may underflow
        if lb - margin >= thr:
            continue
        for w in range(W):
            Ud[depth + 1, w] = Ud[depth, w]
        for t in range(rows.shape[1]):
            p = rows[col, t]
            if p < 0:
                break
            Ud[depth + 1, p >> 6] &= ~(np.uint64(1) << np.uint64(p & 63))
        top = _take(rows, col, gptr, gcols, gone, cnt, stack, top)
        if nK > 0:                           # credit each clique with slack 1 in every completion
            cr = 0.0
            for K in range(nK):
                if hit[K] > 0 or mu[K] <= 0.0:
                    continue
                alive = False
                for q in range(kptr[K], kptr[K + 1]):
                    if not gone[kmem[q]]:
                        alive = True
                        break
                if not alive:
                    cr += mu[K]
            if cr > 0.0 and lb + cr - margin - gK * (abs(lb) + cr) >= thr:
                continue
        bc = 1 << 60                         # branch on the uncovered unit with the fewest groups that fit
        gb = -1
        for w in range(W):
            x = Ud[depth + 1, w]
            while x != np.uint64(0):
                b = 0
                y = x
                while (y & np.uint64(1)) == np.uint64(0):
                    y >>= np.uint64(1)
                    b += 1
                x &= x - np.uint64(1)
                i = w * 64 + b
                c = cnt[i]
                if c < bc:
                    bc = c
                    gb = i
                    if c == 0:
                        break
            if bc == 0:
                break
        if bc == 0:                          # a unit nothing fits ends the branch
            continue
        depth += 1
        soff[depth] = top
        Pd[depth] = P1
        Rd[depth] = R1
        Sd[depth] = S1
        Nd[depth] = u1
        Gd[depth] = gb
        Kd[depth] = gptr[gb]
    return status, nodes, best_up, lowest, best_path


@njit(cache=_CACHE, nogil=True)
def _lists(rows, by_cost, n):  # pragma: no cover - compiled
    """Each unit's groups, in the order ``by_cost`` lists the groups: ``gptr`` (the n + 1 offsets of the units'
    lists) and ``gcols`` (the lists, rows of ``rows``, one unit after another).

    One counting pass by unit. The first loop counts each unit's groups, the running sum of the counts is each
    unit's first slot, and the second loop takes the groups in the order given and writes each into the next free
    slot of each of its units. A unit's groups therefore keep the order they are read in. Read in the stable order
    of their costs (``numpy.argsort(cost, kind="stable")``), they come out cheapest first with groups of equal cost
    in row order, which is the order one lexicographic sort of every (unit, cost) pair gives, and the order the
    search branched in when it built its lists that way."""
    C, W = rows.shape
    gptr = np.zeros(n + 1, np.int64)
    for j in range(C):
        for t in range(W):
            p = rows[j, t]
            if p >= 0:
                gptr[p + 1] += 1
    for i in range(n):
        gptr[i + 1] += gptr[i]
    fill = gptr[:n].copy()
    gcols = np.empty(gptr[n], np.int64)
    for q in range(C):
        j = by_cost[q]
        for t in range(W):
            p = rows[j, t]
            if p >= 0:
                gcols[fill[p]] = j
                fill[p] += 1
    return gptr, gcols


@njit(cache=_CACHE, nogil=True)
def _first_node(members, keep, unc):  # pragma: no cover - compiled
    """Whether a search over the pool rows ``keep`` places a first node: 1 when it does, 0 when it ends at its root.
    ``members`` are the pool's groups and ``unc`` marks the units not covered before the search.

    This is the kernel's first step (:func:`_cover`) read off the units' counts. The kernel branches first on the
    uncovered unit that the fewest kept groups hold, the first such unit on a tie, counting every kept group that
    holds it. With a count of 0 it ends at once. Otherwise it reads that unit's groups, passes over each one that
    meets a covered unit, and places the first that meets none; when every one of them meets a covered unit it ends
    with no node. Which of the unit's groups is read first does not enter, so no list is built."""
    n = unc.size
    W = members.shape[1]
    cnt = np.zeros(n, np.int64)
    for q in range(keep.size):
        j = keep[q]
        for t in range(W):
            p = members[j, t]
            if p >= 0:
                cnt[p] += 1
    bc = 1 << 60
    g0 = -1
    for i in range(n):
        if unc[i] and cnt[i] < bc:
            bc = cnt[i]
            g0 = i
    if g0 < 0 or bc == 0:
        return 0
    for q in range(keep.size):
        j = keep[q]
        holds = False
        for t in range(W):
            if members[j, t] == g0:
                holds = True
                break
        if not holds:
            continue
        fits = True
        for t in range(W):
            p = members[j, t]
            if p < 0:
                break
            if not unc[p]:
                fits = False
                break
        if fits:
            return 1
    return 0


def _clique_arrays(keep, fixed, cliques, mu):
    """The cliques the kernel credits, in its index: those with no fixed member (a fixed member hits its cliques
    in every completion), each over its members in ``keep`` as positions in ``keep``, with its dual, and each kept
    row's list of those cliques. A clique with no kept member is credited at every node: its slack is 1 in every
    design over ``keep``.

    The work is in the cliques, not the kept rows: each member is found in ``keep`` by binary search (in ``keep``
    itself when it ascends, as a window's rows do, and in one sorted copy otherwise, where a row kept twice is
    placed at its last position), and the rows' lists come from one stable sort of the members placed. With no
    clique to credit, which is every search at the root's duals, the arrays are the empty ones and ``keep`` is not
    read. The arrays are those of the loop this replaced, which built a dictionary of every kept row's position and
    one list a row."""
    C = int(keep.size)
    fx = set(int(j) for j in fixed)
    credited = [(np.asarray(K, dtype=np.int64).ravel(), float(m)) for K, m in zip(cliques, mu)
                if not (fx & set(int(j) for j in K))]
    gkptr = np.zeros(C + 1, dtype=np.int64)
    if not credited:
        return np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0, float), gkptr, np.zeros(0, np.int64)
    order, rows = None, keep
    if C > 1 and not bool(np.all(keep[1:] > keep[:-1])):
        order = np.argsort(keep, kind="stable")
        rows = keep[order]
    placed = []
    for K, _ in credited:
        at = np.searchsorted(rows, K, side="right") - 1
        ok = at >= 0
        ok[ok] = rows[at[ok]] == K[ok]
        placed.append(at[ok] if order is None else order[at[ok]])
    kmem = np.concatenate(placed).astype(np.int64)
    counts = np.array([t.size for t in placed], dtype=np.int64)
    kptr = np.zeros(len(placed) + 1, dtype=np.int64)
    kptr[1:] = np.cumsum(counts)
    gkptr[1:] = np.cumsum(np.bincount(kmem, minlength=C))
    gk = np.repeat(np.arange(len(placed), dtype=np.int64), counts)[np.argsort(kmem, kind="stable")]
    return kptr, kmem, np.array([m for _, m in credited], dtype=float), gkptr, gk


def search(pool, root, keep, k: int, Q: int, best_up: float, node_limit: int, fixed=(),
           progress: Optional[np.ndarray] = None, rel_gap: float = 0.0, abs_gap: float = 0.0) -> CoverSearch:
    """Search the exact covers of the arm by the pool rows ``keep`` for one whose upper bound is below ``best_up``,
    with at least ``k`` groups, placing at most ``node_limit`` groups. ``root`` holds the duals: ``pi``, ``sigma``
    and rigorous lower bounds on every pool row's ``reduced_costs`` (:func:`.columns.root_lp`'s, or a residual
    LP's). ``fixed`` are pool rows already chosen: their units start covered, their cost bounds start the sums,
    they count toward ``k``, and they are part of the design returned. The rows in ``keep`` are disjoint from
    them.

    Duals from an LP with clique rows (:func:`.columns._residual_lp`) also carry ``cliques``, their duals ``mu``
    and lower bounds ``cost_lo`` on the shifted costs. The node bound then sums the shifted costs, a node is pruned
    when the bound reaches ``best_up`` plus the sum of ``mu``, and every clique with no chosen member and no member
    that still fits adds its dual, since its slack is 1 in every completion. Leaves' lower bounds and the incumbent
    use the true cost bounds.

    ``rel_gap`` and ``abs_gap`` (:func:`check_gap`) prune a node when its bound reaches the incumbent's target
    :func:`gap_target` in place of the incumbent: a design below the target is still found, and a proved search's
    ``lower`` is the least of the last incumbent's target and the lowest leaf bound, so the design returned (or the
    incumbent passed in) is within the gap of every design over ``keep``. With both 0, the default, the target is the
    incumbent and the search is exact.

    ``progress`` (:func:`new_progress`) receives the search's counts while it runs and when it ends, and adds its
    nodes to the array's total; the result does not depend on it."""
    _check_progress(progress)
    check_gap(rel_gap, abs_gap)
    prog = new_progress() if progress is None else progress
    base = float(prog[P_TOTAL])
    prog[P_SEARCHES] += 1.0
    prog[P_DONE] = 0.0
    prog[P_NODES] = 0.0
    prog[P_INCUMBENT] = float(best_up)
    prog[P_LOWEST] = np.inf
    prog[P_DEPTH] = prog[P_ROOT_DONE] = prog[P_ROOT_TOTAL] = 0.0
    res = _search(pool, root, keep, k, Q, best_up, node_limit, fixed, prog, float(rel_gap), float(abs_gap))
    prog[P_NODES] = float(res.nodes)
    prog[P_TOTAL] = base + float(res.nodes)
    prog[P_INCUMBENT] = res.upper
    prog[P_LOWEST] = res.lower
    prog[P_DONE] = 1.0
    return res


def _search(pool, root, keep, k, Q, best_up, node_limit, fixed, prog, rel=0.0, ab=0.0) -> CoverSearch:
    """:func:`search`'s work, with ``prog`` the array the kernel writes."""
    keep = np.asarray(keep, dtype=np.int64)
    fixed = np.asarray(fixed, dtype=np.int64)
    n = int(pool.unit_indices.size)
    cliques = tuple(getattr(root, "cliques", ()))
    mu_all = np.asarray(getattr(root, "mu", np.zeros(0)), dtype=float)
    shifted = getattr(root, "cost_lo", None)
    has_shift = shifted is not None
    shifted = pool.cost_lo if shifted is None else shifted     # an array, or a row lookup (columns._Rows)
    unc = np.ones(n, dtype=np.bool_)
    for j in fixed:
        unc[pool.members[j][pool.members[j] >= 0]] = False
    P0 = float(np.asarray(shifted[fixed], dtype=float).sum()) if fixed.size else 0.0
    R0 = float(pool.cost_up[fixed].sum()) if fixed.size else 0.0
    T0 = float(pool.cost_lo[fixed].sum()) if fixed.size else 0.0
    k_rem = max(int(k) - int(fixed.size), 0)
    g2 = 2.0 * _gamma(2 * n + 8) + 4.0 * _U
    if not unc.any():                        # the fixed groups are the design
        upper = R0 + g2 * R0
        if k_rem > 0 or upper >= best_up:
            return CoverSearch("proved", np.zeros(0, np.int64), float(best_up), float(best_up), 0)
        return CoverSearch("proved", fixed, float(upper), float(min(upper, T0 - g2 * T0)), 0)
    if keep.size == 0:                       # no group fits under the target, so no design lies below it
        return CoverSearch("proved", keep, float(best_up), float(gap_target(float(best_up), rel, ab)), 0)
    if int(node_limit) < 1:                  # no node to place: the kernel's first step, from the units' counts
        placed = int(_first_node(np.asarray(pool.members), keep, unc))
        return CoverSearch("node_limit" if placed else "proved", np.zeros(0, np.int64), float(best_up),
                           float(gap_target(float(best_up), rel, ab)), placed)
    rows = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    lo = np.ascontiguousarray(shifted[keep], dtype=float)
    tlo = np.ascontiguousarray(pool.cost_lo[keep], dtype=float)
    up = np.ascontiguousarray(pool.cost_up[keep], dtype=float)
    rc = np.asarray(root.reduced_costs[keep], dtype=float)           # index first: a branch's is a row lookup
    size = (rows >= 0).sum(axis=1).astype(np.int64)
    pad = np.append(np.asarray(root.pi, dtype=float), 0.0)
    pisum = pad[rows].sum(axis=1)
    gptr, gcols = _lists(rows, np.argsort(lo, kind="stable"), n)    # each unit's groups, cheapest first
    sm = float(root.sigma) + float(rc.min())
    pi_unc = np.asarray(root.pi, dtype=float)[unc]
    S0 = math.fsum(float(x) for x in pi_unc)
    absA0 = float(np.abs(pi_unc).sum()) * (1.0 + _gamma(n))
    kptr, kmem, mu, gkptr, gk = _clique_arrays(keep, fixed, cliques, mu_all)
    muS = math.fsum(float(m) for m in mu_all)
    muS = muS * (1.0 + 2.0 * _U) if muS > 0 else 0.0
    gK = _gamma(int(mu.size) + 4)
    W = -(-n // 64)
    status, nodes, upper, lowest, path = _cover(
        n, W, rows, size, lo, up, tlo, pisum, gptr, gcols, S0, absA0, sm, k_rem, int(Q), float(best_up), g2,
        int(node_limit), unc, P0, R0, T0, kptr, kmem, mu, gkptr, gk, float(muS), gK, has_shift, prog, rel, ab)
    found = keep[path[path >= 0]]
    if found.size and fixed.size:
        found = np.concatenate([fixed, found])
    return CoverSearch("node_limit" if status else "proved", found, float(upper),
                       float(min(gap_target(float(upper), rel, ab), lowest)), int(nodes))


def start_design(pool, root, k: int, Q: int, progress: Optional[np.ndarray] = None,
                 rerank: Optional[Callable[[], Optional[np.ndarray]]] = None) -> CoverSearch:
    """A first design: a search capped at ``START_NODE_LIMIT`` nodes over the ``START_PER_UNIT`` n groups of least
    reduced cost, repeated over ``START_GROWTH`` times as many groups while a window is proved to hold no design, up
    to the whole pool. A window whose search stopped at its cap without a design is not widened: a wider window
    under the same cap is no likelier to finish. Each search reports to ``progress`` as :func:`search` does; the
    result's nodes are all the searches', and its ``widened`` counts the growths of the window.

    What a window promises. With pi and sigma the root LP's duals, a design D with at least k groups costs the LP's
    value plus the reduced costs of its groups plus (|D| - k) sigma: sum the identity
    c_g = rc_g + pi(g) + sigma over an exact cover. A window holds the groups whose reduced cost is at most its
    largest, so the first window bounds how far above the LP its designs lie, and each growth raises that largest
    reduced cost. A design from a widened window, the first one a capped depth-first search meets there, can sit far
    above the arm's optimum; ``widened`` lets the caller tell (:func:`.side_means.start` lowers such a design with
    POPMUSIC's passes over small clusters).

    ``rerank`` (None by default) is asked once, when the first window holds no design (proved empty, or stopped at
    its cap), for another ranking of the groups (the odd-set cuts' filter, :mod:`.oddset`). Given one, the window of
    the same count is searched again ranked by it, and widened from there as above; given None, the search goes on
    as without it. Where the first window holds a design the result is the one without ``rerank``, which is never
    asked. Every search reads ``root``'s duals; the ranking chooses only the window."""
    rc = np.asarray(root.reduced_costs, dtype=float)
    count = min(rc.size, START_PER_UNIT * int(pool.unit_indices.size))
    nodes = widened = 0
    asked = rerank is None
    while True:
        small = np.flatnonzero(rc <= np.partition(rc, count - 1)[count - 1])
        res = search(pool, root, small, k, Q, np.inf, START_NODE_LIMIT, progress=progress)
        nodes += res.nodes
        if res.rows.size or (res.status == "proved" and count >= rc.size):
            return replace(res, nodes=nodes, widened=widened)
        if not asked:
            asked = True
            other = rerank()
            if other is not None:
                rc = np.asarray(other, dtype=float)
                continue
        if res.status != "proved" or count >= rc.size:
            return replace(res, nodes=nodes, widened=widened)
        count = min(rc.size, count * START_GROWTH)
        widened += 1
