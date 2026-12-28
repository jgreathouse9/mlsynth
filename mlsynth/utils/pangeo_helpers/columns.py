"""PANGEO's exact design without handing every candidate group to the MIP.

The exact program (:mod:`.mip`) chooses an exact cover of an arm's units by groups of 2 to 2Q units, each group
costing its best split (:func:`.parallelism.best_split`). There are :math:`\\sum_{m=2}^{2Q}\\binom{n}{m}` groups. This
module scores all of them in compiled code, bounds the optimum from below by the root linear program, and gives the
MIP only the groups that bound cannot rule out. Every design whose exact cost is at most the returned design's is
in the last MIP; that MIP's optimum is HiGHS's, on the computed costs, to its tolerances.

Scoring. A split of a group into halves A and B has gap :math:`g = \\bar Y_A - \\bar Y_B = \\sum_i c_i y_i`, with
:math:`c_i = u_i / U_A` on A and :math:`-u_i / U_B` on B (:math:`u` the unit weights, :math:`U` their sums over a half).
Its cost is the residual sum of squares of fitting a level to that gap,
:math:`\\min_\\delta \\|g - \\delta\\mathbf 1\\|^2` (weighted: :math:`\\min_\\delta \\sum_t w_t (g_t - \\delta)^2`), a
least squares problem, and it is computed the way least squares problems are solved. Each unit's level is removed
first (the two-pass algorithm: Bjorck, "Numerical Methods in Matrix Computations", Springer, 2015, eqs. 2.1.28 to
2.1.31; Chan, Golub and LeVeque, "Algorithms for computing the sample variance", Amer. Statist. 37 (1983) 241-247),
the split's gap is formed directly from the centred paths, its level is removed again, and its squares are summed.
The cost is never formed as :math:`c^\\top A^\\top A c` from the cross-product matrix: that is the method of normal
equations, whose error grows with the square of the conditioning (Golub and Van Loan, "Matrix Computations", 4th
ed., sections 5.3.2 and 5.3.7; Bjorck, "Numerical Methods for Least Squares Problems", SIAM, 1996, section 2.2.1).
On panels whose units share a large common factor and run nearly parallel in clusters, it gave the costs that decide
the design relative errors near 0.4, some negative, and a design above the exact optimum on 14 of 16 panels.
Removing the levels is exact for the cost: a constant added to a
unit's path moves the gap by a constant, which the fitted level absorbs, and a constant added to a covariate for every
unit leaves each difference of half means unchanged, since the weights c sum to zero. The covariate term is the
weighted squared difference of the halves' arm-centred covariate means, formed directly; the R^2 cost divides by the
average of the halves' level-removed sums of squares ("The R^2 cost" below); the supergeo_total cost is the square of
a difference of totals (Chen, Doudchenko, Jiang, Stein and Ying, arXiv:2301.12044, eq. 3).

Every split's exact cost (in exact arithmetic on the panel's doubles) is also bounded from below and above. The gap's
error is at most :math:`k_1(m) \\sum_p |c_p| \\|A_p\\|_2`, from the error of a dot product, of the weights and of the
centring (Rump, "Verification methods: rigorous results using floating-point arithmetic", Acta Numerica 19 (2010)
287-449, Theorem 2.1); the level fit is an orthogonal projection, which does not lengthen that error; and the sum of
squares and the mean carry their own :math:`\\gamma_{T+6}` and :math:`\\gamma_{2T+4}` terms. That theorem's product
bounds hold provided no underflow occurs; below the normal range a product, quotient or square carries an absolute
error of at most :math:`\\eta / 2`, :math:`\\eta = 2^{-1074}`, and no relative one (Rump 2010, eq. 2.3 on p. 302,
:math:`a \\circ b = \\mathrm{fl}(a \\circ b)(1 + \\varepsilon) + \\delta`, :math:`\\varepsilon\\delta = 0`). Three
squares that form a cost bound carry that error with no relative term to cover it: the residual sum of squares
(its :math:`T` squares, :math:`2T\\eta` in all, the rest covering the two quotients; the final square and scaling add
:math:`\\eta` of their own; the weighted form rounds :math:`w_t d_t` before the second :math:`d_t` multiplies it, an
error of at most :math:`|d_t|\\eta / 2` that the gap's error term :math:`e_r \\ge k_1 |d_t| \\sqrt{w_{\\max}} / 2`
covers whenever it is not below :math:`\\eta`), the square of the
difference of totals, and each covariate's :math:`\\omega_j v_j^2`, whose error the weight multiplies. Each adds
:math:`\\eta` to an upper bound or subtracts it from a lower one. That is exact when the result is subnormal, since
addition then does not round (eq. 2.4), and rounds away when it is normal, where :math:`\\delta = 0`, so at normal
scales the bounds are the same doubles as without it. The other operations need no term. Sums are exact below the
normal range (eq. 2.4), so the error a :math:`\\gamma_k` term bounds is zero when its argument is subnormal; when the
argument :math:`X` is normal, each :math:`\\gamma_k` is taken at least one step past the one the error needs, a
margin of at least :math:`uX \\ge \\eta / 2`. Two
places keep a term all the same: the Lagrangian bound's summation error is two products whose margin falls below
:math:`\\eta` when the sum is under :math:`2\\lambda` (:math:`\\lambda = 2^{-1022}`, the smallest normal number), and
the search's pruning test subtracts :math:`r\\sigma`, a product that is a term of the bound itself, not of its error
(:mod:`.cover`). Measured on panels scaled by :math:`2^s` from :math:`s = -505` to
:math:`-570`, all four objectives, the bounds of 6,343 groups failed to bracket the exact cost without the three
terms and of none with them (jgreathouse9/mlsynth#1170). A group's
lower bound is the least over its splits, its upper bound that of
the split chosen. Groups come out in the enumeration's order, by size and then lexicographically, and splits are tried
in :func:`.parallelism.best_split`'s order with the first minimum kept; splits that tie in exact arithmetic are
separated by rounding.

The R^2 cost. With :math:`a` and :math:`b` the halves' mean paths less their levels, the cost under ``r2`` is
:math:`1 - R^2 = s / D`, :math:`s = \\|a - b\\|^2` and :math:`D = (\\|a\\|^2 + \\|b\\|^2) / 2`, the average movement of
the halves. Swapping the halves changes neither, so a group's cost does not depend on which of its markets is listed
first. Expanding both squares gives :math:`\\|a - b\\|^2 + \\|a + b\\|^2 = 2\\|a\\|^2 + 2\\|b\\|^2`, so with
:math:`q = \\|a + b\\|^2`

.. math::

   D = \\frac{s + q}{4}, \\qquad \\frac{s}{D} = \\frac{4 s}{s + q} \\in [0, 4].

:func:`_traj_both` forms q as it does s, from the weights' absolute values in place of the weights and in the same pass
over the group's paths, and D is a sum of two nonnegative numbers, so nothing cancels in it. The ratio is increasing in s and
decreasing in q, so bounds :math:`s_l \\le s \\le s_u` and :math:`q_l \\le q \\le q_u` give
:math:`4 s_l / (s_l + q_u) \\le s / D \\le 4 s_u / (s_u + q_l)`. Each side is one sum, one quotient, an exact
multiplication by 4 and the product by :math:`1 \\mp 4u`, which covers those three roundings, with :math:`\\eta` for a
quotient or product below the normal range. Where D is at most 1e-12 the cost is s itself, as in
:func:`.parallelism.split_cost`; where D's bounds lie on both sides of 1e-12 the bounds cover both cases.

Skipping splits. A group of m markets has up to :math:`\\binom{2Q-1}{Q-1}` splits, and scoring one costs O(mT). The
group needs only its cheapest split and the least of its splits' lower bounds. For the objective ss_res without
covariates, the scorer bounds each admitted split's exact cost from below from the Gram matrix of the paths, at most
m(m + 1) / 2 products a split, scores the splits in increasing order of the bound's estimate, and stops at the first
split the rule below rules out. The pool is the one scoring every split gives, bit for bit. The rule runs on the groups
with at least :data:`SKIP_MIN_SPLITS` splits; the rule's scorer scores a group with three or fewer whole, the cheaper
way at that size, and where no group has more (every group at Q = 2) the Gram data are not built and the kernels
compile without the rule (:func:`_rule_reaches`, :func:`_skip_data`).

The bound. Let v be any path (the scorer takes the markets' mean path) and :math:`\\tilde A_p = \\mathrm{fl}(A_p -
v)`. A split's exact weights :math:`c^*` sum to zero, so :math:`\\sum_p c^*_p A_p = \\sum_p c^*_p (A_p - v)`: a path
every market shares, such as the common factor of the panels above, comes out without changing the cost. The exact
cost is :math:`E^* = \\|P \\sum_p c^*_p (\\tilde A_p + d_p)\\|^2`, P the centring projector, where :math:`d_p` gathers
the rounding of :math:`A_p - v` and of :math:`A_p = \\mathrm{fl}(Y_p - \\mu_p)`. Both are differences, so
:math:`\\|d_p\\| \\le u'(\\|\\tilde A_p\\| + \\|A_p\\|)`, :math:`u' = u / (1 - u)` (Rump 2010, eqs. 2.3 and 2.4 on
p. 302; a difference does not underflow). With :math:`x = \\sum_p c^*_p \\tilde A_p`, :math:`\\sum_p |c^*_p| = 2` and
:math:`\\|P\\| \\le 1`, the triangle inequality gives :math:`\\sqrt{E^*} \\ge \\|Px\\| - e_1`, :math:`e_1 = 2u'(\\nu +
\\tilde\\nu + \\rho)`, with :math:`\\nu` and :math:`\\tilde\\nu` the group's largest bounds on :math:`\\|A_p\\|` and
:math:`\\|\\tilde A_p\\|`, and :math:`\\rho = 2\\sqrt{T\\eta}` the part of :math:`\\|A_p\\|` that the squares behind
:math:`\\nu` can lose to underflow (the bound on :math:`\\|\\tilde A_p\\|` adds :math:`T\\eta` to its sum of squares
instead). Next, :math:`\\|Px\\|^2 = \\|x\\|^2 - (\\mathbf 1^\\top x)^2 / T \\ge c^{*\\top} G c^* - (2\\tilde\\sigma)^2
/ T`, with :math:`G = \\tilde A \\tilde A^\\top` and :math:`\\tilde\\sigma` the group's largest bound on
:math:`|\\mathbf 1^\\top \\tilde A_p|`. The estimate :math:`\\hat q` of :math:`c^{*\\top} G c^*` sums the entries of
the group's block of the computed Gram matrix :math:`\\hat G` on and above the diagonal, P = m(m + 1) / 2 of them,
each times its weight in the form (:func:`_estimates`): with unit weights, :math:`c_p c_q`, doubled off the diagonal,
from a table built once per group size, one product an entry; otherwise each half's block and the cross block of the
entries weighted by :math:`u_p u_q` are summed, and the three sums scaled by the reciprocals of the halves' weights.
Each entry of :math:`\\hat G` is a dot product of length T, within
:math:`\\gamma_T \\|\\tilde A_p\\| \\|\\tilde A_q\\| + T\\eta` of G's (Rump 2010, Theorem 2.1, eq. 2.6 on p. 303, with
eq. 2.3 for the products that underflow). Every term of :math:`\\hat q` passes through at most :math:`J = m^2 + 2m +
8` roundings (P + 3 with the table: the two reciprocals, their product, the term's product and P - 1 additions; P +
2m + 5 without), each a factor :math:`(1 + \\delta)^{\\pm 1}`, and k such factors multiply to :math:`1 + \\theta` with
:math:`|\\theta| \\le \\gamma_k`: one factor is within :math:`u / (1 - u) = \\gamma_1` of 1, and
:math:`|(1 + \\theta_j)(1 + \\theta_k) - 1| \\le \\gamma_j + \\gamma_k + \\gamma_j \\gamma_k \\le \\gamma_{j+k}`, by
expanding both sides over the common denominator. The terms' weights :math:`|c^*_p c^*_q|` sum to 4. So
:math:`|\\hat q - c^{*\\top} G c^*| \\le \\kappa_m (2\\tilde\\nu)^2 + \\eta_m`, :math:`\\kappa_m = \\gamma_J (1 +
\\gamma_T) + \\gamma_T`, where :math:`\\eta_m = 8(T + 1 + w + m^2)\\eta`, :math:`w = 1 / \\min_p u_p^2`, bounds what
underflow adds (:math:`T\\eta` per Gram entry; :math:`\\eta / 2` per weighted entry, scaled by at most w; and
:math:`\\eta / 2` per final product, of which the table makes one an entry) with room for the rounding of R itself.
Hence

.. math::

   E^* \\;\\ge\\; \\big(\\sqrt{\\hat q - R} - e_1\\big)^2 \\quad\\text{when } \\sqrt{\\hat q - R} \\ge e_1,\\qquad
   R = \\kappa_m (2\\tilde\\nu)^2 + (2\\tilde\\sigma)^2 / T + \\eta_m,

with :math:`e_1` and R evaluated upward. The estimate is the method of normal equations, and it decides only which
splits are scored, never a cost: R charges it that method's error in full, which grows with the squared norms of
the shifted paths and not with the cost, so on a panel where R swamps the costs nothing is ruled out and every
split is scored. Removing v first is what keeps R small on panels whose markets share a large factor.

The rule. Let :math:`s_b` be the computed cost of the cheapest split scored so far and :math:`l_b` the least lower
bound scored. :func:`_traj` gives a split of computed cost s the bounds :math:`\\mathrm{LO}(s, e_r, e_\\mu)` and
:math:`\\mathrm{UP}(s, e_r)` (:func:`_lo_at`, :func:`_up_at`). UP is nondecreasing in s and in :math:`e_r`, and LO
nondecreasing in s and nonincreasing in :math:`e_r` and :math:`e_\\mu`: each is a chain of sums, differences,
products and quotients of nonnegative numbers and square roots, and rounding is monotone. (If :math:`x \\le y` and
:math:`\\mathrm{fl}(x) > \\mathrm{fl}(y)`, each being a nearest double (Rump 2010, eq. 2.2 on p. 302) forces
:math:`\\mathrm{fl}(y) < x \\le y < \\mathrm{fl}(x)`, and adding :math:`\\mathrm{fl}(x) - x \\le x - \\mathrm{fl}(y)`
to :math:`y - \\mathrm{fl}(y) \\le \\mathrm{fl}(x) - y` gives :math:`y \\le x`, so x = y and the two roundings
agree. IEEE 754 rounds a square root by the same rule.) Every split's :math:`e_r` and :math:`e_\\mu` are at most the
group's, :math:`e_r^{\\max}` and :math:`e_\\mu^{\\max}`: the same operations at :math:`2\\nu(1 + \\gamma_{2m+8}) +
4m\\eta`, which bounds every split's computed :math:`\\sum_p |c_p| \\mathrm{Nu}_p`. Take :math:`\\sigma \\ge s_b`
with :math:`\\mathrm{LO}(\\sigma, e_r^{\\max}, e_\\mu^{\\max}) \\ge l_b`, and :math:`t = \\mathrm{UP}(\\sigma,
e_r^{\\max})`. A split with :math:`\\hat q > (\\sqrt t + e_1)^2 + R` (evaluated upward) has :math:`E^* > t`. Its own
upper bound is at least :math:`E^*`, so :math:`\\mathrm{UP}(s, e_r) > t \\ge \\mathrm{UP}(\\sigma, e_r)` and
:math:`s > \\sigma \\ge s_b`: it is not the cheapest, nor tied with it. Its lower bound is :math:`\\mathrm{LO}(s,
e_r, e_\\mu) \\ge \\mathrm{LO}(\\sigma, e_r^{\\max}, e_\\mu^{\\max}) \\ge l_b`, so it does not lower the least. The
splits are scored in increasing :math:`\\hat q` (ties in the enumeration's order), a tie in cost keeps the split
first in the enumeration's order as before, and scoring stops at the first split the rule rules out: every split
after it has an estimate at least as large, and :math:`s_b` and :math:`l_b` no longer change. The rule is off, and
every split scored, for the other objectives, with covariates, for pairs (one split each), and when a value is not
finite, a path's norm or time sum exceeds :math:`2^{200}`, or a unit weight lies outside :math:`[2^{-100},
2^{100}]`: no step of the bound can then overflow, and the halves' weights and their reciprocals stay normal.

Pruning groups. A streamed pass reads a group only where it could change the pass: a pricing pass keeps the groups
whose price, the cost times the scale less the duals of the group's markets and of the row :math:`\\sum_G x_G \\ge k`,
is below both the heap's bar and -tol; the bound sums the negative rigorous reduced costs, the counts count those at or
below the last edge, and the collection keeps those at or below the cutoff. Each test is a cap on one number the
scorer returns, the cost for a price and the lower bound for a reduced cost, taken from the group's duals with every
rounding of the pass's own arithmetic charged (:func:`_price_cap`, :func:`_rc_cap`). A group whose cap is at most 0
is out before any split is scored, since no cost or lower bound is negative; where the rule runs, a group is out as
soon as the rule's threshold at the cap leaves no split that can come under it, often before its first split. The
pass's result is the one without the caps, bit for bit (:data:`PRUNE_GROUPS`).

Bound. Let :math:`\\pi` be duals for the cover rows and :math:`\\sigma \\ge 0` one for the row
:math:`\\sum_G x_G \\ge k`. For every design :math:`x`, :math:`c^\\top x = \\pi^\\top \\mathbf 1 + \\sigma k +
\\sum_G \\bar c_G x_G + \\sigma(\\mathbf 1^\\top x - k)` with reduced costs :math:`\\bar c_G = c_G - \\sum_{i \\in G}
\\pi_i - \\sigma`, so

.. math::

   c^\\top x \\;\\ge\\; L + \\max(\\bar c_H, 0) \\quad\\text{for every group } H \\text{ in } x,\\qquad
   L = \\pi^\\top \\mathbf 1 + \\sigma k + \\sum_G \\min(\\bar c_G, 0),

for any duals: the Lagrangian bound of the set-partitioning program with :math:`x \\in [0, 1]` (Conforti,
Cornuejols and Zambelli, "Integer Programming", Springer GTM 271, 2014, Proposition 8.1, p. 322, with Remark 8.6,
p. 324, for the cover rows, which are equalities and take multipliers of either sign; Lubbecke and Desrosiers,
"Selected topics in column generation", Oper. Res. 53 (2005) 1007-1023, section 2.1). A group with
:math:`\\bar c_H > z - L` is in no design cheaper than :math:`z`, which is reduced-cost fixing (Conforti et al.,
section 9.2, p. 372; the argument is their Exercise 9.18, p. 385). The duals come from the root LP, solved by
column generation over the scored groups. The LP's duals need not be accurate, since the bound holds for any duals,
provided it is evaluated rigorously (Jansson, "Rigorous lower and upper bounds in linear programming", SIAM J. Optim.
14 (2004) 914-935; Neumaier and Shcherbina, "Safe bounds in linear and mixed-integer linear programming", Math.
Program. 99 (2004) 283-296): the reduced costs are formed from the costs' lower bounds less their own rounding, and
L is summed with its rounding subtracted and rounded down. The search compares the margin z - L exactly, with z the
sum of the design's upper bounds. The row :math:`\\sum_G x_G \\ge k` holds with
:math:`k = \\max(\\kappa_{\\min}, \\lceil n / 2Q \\rceil)`: summing the cover rows with multiplier :math:`1/2Q` gives
:math:`\\sum_G (|G| / 2Q) x_G = n / 2Q`, and rounding up both sides is a Chvatal-Gomory cut (Chvatal, "Edmonds
polytopes and a hierarchy of combinatorial problems", Discrete Math. 4 (1973) 305-337). When 2Q does not divide n
the LP without it covers the arm with :math:`n / 2Q` of the cheap largest groups; on 20 units at Q = 3 the cut
raised the bound from 0.796 to 1.086 against the optimum 1.393, and the MIP proof ran 2.4 times faster with the row
in it.

Search. Before any MIP, the exact-cover search of :mod:`.cover` enumerates designs depth first, pruned by the same
Lagrangian bound, and a search that ends under its node cap proves its design optimal with a certified gap; no MIP
runs. A search stopped by the cap is followed by the search of the first MIP's window and the proof from the
better design (:func:`solve_exact`). When no search holds a design by its cap, the proof starts from the seed partition
(:func:`seed_partition`, consecutive pairs), improved by POPMUSIC: :func:`feasible` holds, so the arm has at least
2k markets and its n // 2 consecutive pairs (the last three markets one group when n is odd) are at least k groups
that cover it, each a group of the complete pool. Three seasonal arms at Q = 2 whose start search held no design (two
of 80 markets, one of 120) started 900 to 1,500 times above the root bound, and POPMUSIC under the default budgets
brought them to 13.3%, 8.2% and 14.3% above it; from the side-means design (:func:`.side_means.start`), 47% to 81%
above it, it reached 11.7%, 8.6% and 15.1%. A design a search holds starts the proof as it is, and POPMUSIC waits
for a proof stopped by its cap (:func:`solve_exact` gives the measurement). A proof stopped by its cap is followed by
the iterative cutoff
(:func:`_certify`), which proves the design or, when its node budget runs out, returns it with the gap it certified;
only with that budget at 0 does a capped proof leave the work to the MIP loop below, which runs as it would without
the search.
The first MIP takes the groups of least reduced cost (``FIRST_PER_UNIT`` per unit, at least ``FIRST_MIN``)
and the groups of a fixed design (:func:`seed_partition`), so it has a design. The best design's cost :math:`z` is the
optimum when every group left out has :math:`\\bar c > z - L`. Otherwise the next MIP takes the groups up to the
smaller of :math:`z - L` and the reduced cost of the ``GROWTH``-times-larger set, so a first design far above the
optimum does not admit almost every group at once: 24 geos at Q = 3 handed 189,950 of 190,026 groups to the second
MIP, 795 s, when the margin went straight to :math:`z - L`. The search ends when the margin reaches :math:`z - L` or
the MIP has every group.
"""
from __future__ import annotations

import functools
import itertools
import logging
import math
import threading
import time
import warnings
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import comb
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit
import scipy.sparse as sp
from scipy.optimize import linprog

from ...exceptions import MlsynthConfigError, MlsynthEstimationError
from ..solvers.cover_simplex import CoverLP
from ..solvers.dual_simplex import solve_boxed_lp
from . import cover, mip, noise, popmusic, vtree
from .structures import PangeoCertifiedGapWarning

#: Compiled code is cached on disk only under this module name: a cache written under one
#: import name fails to load under another (see tbr_helpers.design.exact.fastfloor).
CANONICAL_NAME = "mlsynth.utils.pangeo_helpers.columns"
_CACHE = __name__ == CANONICAL_NAME

#: The most groups scored for one arm: 20 million groups of six take about 1 GB.
MAX_COLUMNS = 20_000_000
#: The first MIP's groups: this many per unit, and at least FIRST_MIN.
FIRST_PER_UNIT = 10
FIRST_MIN = 200
#: A MIP that does not prove its design optimal is followed by one over at most GROWTH times as many groups.
GROWTH = 4
#: Column generation starts from the seed design and the cheapest SEED_PER_UNIT * n groups, and adds at most
#: BATCH_PER_UNIT * n groups a round.
SEED_PER_UNIT = 3
BATCH_PER_UNIT = 5
#: The proof search after the first MIP separates clique cuts over its groups for at most CLIQUE_ROUNDS LPs
#: (0 turns them off), adding the CLIQUE_PER_ROUND most violated a round.
CLIQUE_ROUNDS = 10
CLIQUE_PER_ROUND = 60
#: A clique counts as violated when the LP point exceeds its right-hand side 1 by more than this.
_VIOLATION = 1e-6
#: Reduced costs within this share of the largest cost count as zero.
_RTOL = 1e-9
#: An LP weight at or below this is the solver's zero; the root keeps only the groups above it (RootLP.primal_x).
PRIMAL_TOL = 1e-12
_EPS = 1e-12
_U = 2.0 ** -53                      # the unit roundoff of IEEE double precision
#: The underflow unit of IEEE double precision, the smallest positive subnormal (Rump 2010, eq. 2.3).
_ETA = 2.0 ** -1074
_OBJECTIVES = {"ss_res": 0, "r2": 1, "weighted": 2, "supergeo_total": 3}
#: The scorer skips the splits the Gram bound rules out (module docstring, "Skipping splits"); False scores every
#: split. The pool is the same, bit for bit, either way.
SKIP_SPLITS = True
#: The kernels hand the scorer this many groups a call (:func:`_score_batch`); a size below 1 is 1. Every size gives
#: the same results, bit for bit.
SCORE_BATCH = 256
#: The streamed passes rule a group out once its cost or lower bound reaches the cap past which the pass would not
#: read it (module docstring, "Pruning groups"); False reads every group. The results are the same, bit for bit.
PRUNE_GROUPS = True
#: The pricing cap is taken only for a scale in [1 / _SCALE_LIMIT, _SCALE_LIMIT] (:func:`_price_cap`).
_SCALE_LIMIT = 2.0 ** 1000
#: The Gram bound is used only when every path's norm and time sum is at most this and every unit weight lies in
#: [1 / _WEIGHT_LIMIT, _WEIGHT_LIMIT]: no product, square or quotient of the bound can then overflow, and the unit
#: weights' sums and reciprocals stay normal.
_NORM_LIMIT = 2.0 ** 200
_WEIGHT_LIMIT = 2.0 ** 100
#: 2 sqrt(eta) = 2**-536: rho = sqrt(T) * this bounds the part of a path's norm that its squares lose to underflow.
_TWO_ROOT_ETA = 2.0 ** -536
#: The rule runs on the groups with at least this many splits (module docstring, "Skipping splits"). A group with three
#: splits (three markets, or four at Q = 2) is scored whole: there the threshold costs about what the two splits it
#: saves would (on 40 seasonal markets at Q = 2, 0.0525 s against 0.0509 s; at Q = 3 on 32, groups of three markets
#: 0.0029 s against 0.0026 s, and groups of four, with seven splits, 0.029 s against 0.049 s).
SKIP_MIN_SPLITS = 4


@dataclass(frozen=True)
class ColumnPool:
    """Every group of an arm with its best split.

    Attributes
    ----------
    unit_indices : np.ndarray
        The arm's units (rows of the panel).
    members : np.ndarray
        ``(N, min(2Q, n))`` positions into ``unit_indices``, ascending, padded with -1.
    cost : np.ndarray
        Length-N best-split costs.
    side_a : np.ndarray
        Length-N bit masks over a row's positions: bit p set when position p is in half A.
    complete : bool
        True when every group's cost is finite; a group with a non-finite cost is dropped, as the enumeration drops
        it, and the pool then no longer holds every group at :func:`column_index`.
    cost_lo, cost_up : np.ndarray
        Rigorous bounds on each group's exact cost (the cost in exact arithmetic on the panel's doubles): the least
        lower bound over its splits, and the upper bound of the split chosen.
    full_rows : np.ndarray, optional
        For a pool of some of the arm's groups (:func:`.streamed.survivors`), each group's row of the complete pool
        (:func:`column_index`), ascending; None for a pool of every group, whose rows are those.
    """

    unit_indices: np.ndarray
    members: np.ndarray
    cost: np.ndarray
    side_a: np.ndarray
    complete: bool
    cost_lo: np.ndarray
    cost_up: np.ndarray
    full_rows: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(self.cost.size)

    def candidates(self, rows: Optional[Sequence[int]] = None) -> List[dict]:
        """The groups as :func:`.parallelism.enumerate_candidate_pairs` returns them, all of them or ``rows``."""
        rows = range(len(self)) if rows is None else rows
        out = []
        for j in rows:
            pos = self.members[j][self.members[j] >= 0]
            mask = int(self.side_a[j])
            in_a = np.array([(mask >> p) & 1 for p in range(pos.size)], dtype=bool)
            units = self.unit_indices[pos]
            out.append({"members": units, "score": float(self.cost[j]),
                        "side_a": units[in_a].astype(int), "side_b": units[~in_a].astype(int)})
        return out


@dataclass(frozen=True)
class RootLP:
    """The root LP over every group, solved by column generation.

    Attributes
    ----------
    pi : np.ndarray
        Duals of the cover rows.
    sigma : float
        Dual of the row ``sum(x) >= k``, at least 0.
    reduced_costs : np.ndarray
        Rigorous lower bounds on every group's exact reduced cost at those duals.
    bound : float
        The Lagrangian bound at those duals, a rigorous lower bound on every design's exact cost.
    lp_value : float
        The LP optimum over the groups generated.
    rounds : int
        LPs solved.
    pool_size : int
        Groups in the last LP.
    primal_members, primal_x : np.ndarray or None
        The last LP's optimum: the members of the groups it gives positive weight (one row each, padded with -1, in
        the arm's positions) and their weights. Column generation stops when no group has negative reduced cost, so
        this is an optimum of the LP over every group. The LP-guided strata read it (:func:`.strata.affinity`).
        The odd-set cuts separate from it (:mod:`.oddset`).
    master_columns : np.ndarray or None
        The pool rows of the last LP's columns. The cut LP starts from those in its scope (:func:`.oddset.cut_root`).
    cost_scale, price_tol : float or None
        The power of two the LP's costs were scaled by (:func:`.mip._cost_scale`) and the pricing tolerance in the
        scaled costs, so the cut LP prices at the same scale without another pass over the pool.
    """

    pi: np.ndarray
    sigma: float
    reduced_costs: np.ndarray
    bound: float
    lp_value: float
    rounds: int
    pool_size: int
    primal_members: Optional[np.ndarray] = None
    primal_x: Optional[np.ndarray] = None
    master_columns: Optional[np.ndarray] = None
    cost_scale: Optional[float] = None
    price_tol: Optional[float] = None


def count_columns(n: int, max_size: int) -> int:
    """The number of groups of 2 to min(2Q, n) units out of n."""
    return sum(comb(n, m) for m in range(2, min(2 * max_size, n) + 1))


def column_index(group: Sequence[int], n: int) -> int:
    """The row of a group (ascending positions) in a complete pool of n units: the groups of fewer units first, then
    the lexicographic rank among groups of its size (the combinatorial number system; Knuth, "The Art of Computer
    Programming", vol. 4A, section 7.2.1.3)."""
    m = len(group)
    index = sum(comb(n, k) for k in range(2, m))
    prev = -1
    for i, g in enumerate(group):
        for j in range(prev + 1, g):
            index += comb(n - 1 - j, m - 1 - i)
        prev = g
    return index


def feasible(n: int, max_size: int, min_pairs: int) -> bool:
    """Whether an exact cover with at least ``min_pairs`` groups exists: n >= 2, n even when Q = 1 (every group is a
    pair), and min_pairs <= n // 2, the most groups a design can have."""
    return n >= 2 and not (max_size == 1 and n % 2) and min_pairs <= n // 2


def seed_partition(n: int) -> List[Tuple[int, ...]]:
    """A design with n // 2 groups when one exists: consecutive pairs, the last three units a triple when n is odd."""
    pairs = [(i, i + 1) for i in range(0, n - 3 if n % 2 else n, 2)]
    return pairs + ([(n - 3, n - 2, n - 1)] if n % 2 else [])


def min_groups(n: int, max_size: int, min_pairs: int) -> int:
    """The fewest groups a design can have: ``min_pairs``, and ceil(n / 2Q) since no group exceeds 2Q units."""
    return max(int(min_pairs), -(-n // (2 * max_size)))


def _up(F: Fraction) -> float:
    """The least double at or above the rational F."""
    f = float(F)
    return f if Fraction(f) >= F else math.nextafter(f, math.inf)


def _cutoff(z_up: Fraction, gap=(0.0, 0.0)) -> Fraction:
    """The cutoff below which a search must still look, for an incumbent of rigorous upper bound ``z_up``: z_up with
    no gap, else the gap target (:func:`.cover.gap_target`) of its double upper bound, the double the searches
    prune against."""
    if not (gap[0] > 0.0 or gap[1] > 0.0):
        return Fraction(z_up)
    return Fraction(float(cover.gap_target(_up(Fraction(z_up)), float(gap[0]), float(gap[1]))))


def _down(F: Fraction) -> float:
    """The greatest double at or below the rational F."""
    f = float(F)
    return f if Fraction(f) <= F else math.nextafter(f, -math.inf)


def _gamma(k: int) -> float:
    """gamma_k = k u / (1 - k u), rounded up (Rump 2010, Theorem 2.1; Higham, Accuracy and Stability, Lemma 3.1)."""
    U = Fraction(_U)
    return _up(k * U / (1 - k * U))


def _gap_slack(m: int) -> float:
    """The slack c of the spend-gap rule for a group of ``m`` markets, 4 gamma_{m+2} (:func:`_split_gap_ok`)."""
    return 4.0 * _gamma(m + 2)


def _k1(m: int) -> float:
    """The factor bounding a split's residual error by sum_p |c_p| ||A_p||: gamma_m for the dot products, gamma_{m+1}
    for the weights c = u / U, u / (1 - u) for the centred data, inflated by gamma_{2m+4} for evaluating the bound."""
    U = Fraction(_U)
    g = lambda k: k * U / (1 - k * U)
    return _up((g(m) + (g(m + 1) + U / (1 - U)) / (1 - g(m + 1))) * (1 + g(2 * m + 4)))


#: u / (1 - u), rounded up: the relative error of a computed difference against the exact one (Rump 2010, eq. 2.4).
_U1 = _up(Fraction(_U) / (1 - Fraction(_U)))


@njit(cache=_CACHE)
def _up_at(s, e_r, e_s, g_s):
    """The upper bound :func:`_traj` gives a split of computed cost ``s`` and gap error ``e_r`` (``e_s`` its underflow
    term, ``g_s`` its gamma_{T+6}). Nondecreasing in ``s`` and in ``e_r`` (module docstring, "Skipping splits")."""
    q_up = np.sqrt((s + e_s) / (1.0 - g_s))
    return ((q_up + e_r) * (q_up + e_r) + _ETA) * (1.0 + 8.0 * _U) + _ETA


@njit(cache=_CACHE)
def _lo_at(s, e_r, e_mu, e_s, g_s):
    """The lower bound :func:`_traj` gives a split of computed cost ``s``, gap error ``e_r`` and mean error ``e_mu``.
    Nondecreasing in ``s``, nonincreasing in ``e_r`` and in ``e_mu`` (module docstring, "Skipping splits")."""
    q2 = s / (1.0 + g_s) - e_mu - e_s
    q_lo = np.sqrt(q2) if q2 > 0.0 else 0.0
    lo = q_lo - e_r
    lo = ((lo * lo - _ETA) * (1.0 - 8.0 * _U) - _ETA) if lo > 0.0 else 0.0
    return max(lo, 0.0)


@njit(cache=_CACHE, inline="always")
def _traj(pos, m, c, A, Nu, w, use_w, W, sw, k1, g_s, g_mu, r):
    """The level-removed residual sum of squares of the gap r = sum_p c_p A_p, computed from the centred data, and
    rigorous lower and upper bounds on its exact value. See the module docstring.

    Inlined into its callers by numba (``inline="always"``): a call that is not inlined passes each array by its
    reference count, about 12 ns an array, and this kernel runs once a split. The operations, and so the results, are
    the same either way."""
    T = A.shape[1]
    for t in range(T):
        r[t] = 0.0
    abs_cn = 0.0
    for p in range(m):
        cp = c[p]
        row = A[pos[p]]
        for t in range(T):
            r[t] += cp * row[t]
        abs_cn += abs(cp) * Nu[pos[p]]
    S = 0.0
    if use_w:
        for t in range(T):
            S += w[t] * r[t]
        mu = S / W
    else:
        for t in range(T):
            S += r[t]
        mu = S / T
    s = 0.0
    for t in range(T):
        d = r[t] - mu
        if use_w:
            s += w[t] * d * d
        else:
            s += d * d
    e_r = k1 * abs_cn * sw
    rbar = abs_cn * (1.0 + 2.0 * k1)
    e_mu = g_mu * g_mu * rbar * rbar * sw * sw
    # the T squares of s may underflow, each by eta / 2; the rest of e_s covers the quotients below (module docstring)
    e_s = (T * _ETA) * 2.0
    return s, _lo_at(s, e_r, e_mu, e_s, g_s), _up_at(s, e_r, e_s, g_s)


@njit(cache=_CACHE, inline="always")
def _traj_both(pos, m, c, A, Nu, k1, g_s, g_mu, r, z):
    """:func:`_traj` without period weights, for the gap r = sum_p c_p A_p and for the sum of the halves' paths
    z = sum_p |c_p| A_p, from one pass over the group's paths: each one's residual sum of squares, lower bound and
    upper bound. The two share their weights' absolute values, so they share the bounds' error terms.

    One pass, because each of its rows is read once for both. Two calls of :func:`_traj` in its place made the
    objective ``r2`` 1.7 to 2 times as slow to score."""
    T = A.shape[1]
    for t in range(T):
        r[t] = 0.0
        z[t] = 0.0
    abs_cn = 0.0
    for p in range(m):
        cp = c[p]
        ap = abs(cp)
        row = A[pos[p]]
        for t in range(T):
            r[t] += cp * row[t]
            z[t] += ap * row[t]
        abs_cn += ap * Nu[pos[p]]
    S = 0.0
    Z = 0.0
    for t in range(T):
        S += r[t]
        Z += z[t]
    mu = S / T
    nu = Z / T
    s = 0.0
    q = 0.0
    for t in range(T):
        d = r[t] - mu
        e = z[t] - nu
        s += d * d
        q += e * e
    e_r = k1 * abs_cn
    rbar = abs_cn * (1.0 + 2.0 * k1)
    e_mu = g_mu * g_mu * rbar * rbar
    e_s = (T * _ETA) * 2.0
    return (s, _lo_at(s, e_r, e_mu, e_s, g_s), _up_at(s, e_r, e_s, g_s),
            q, _lo_at(q, e_r, e_mu, e_s, g_s), _up_at(q, e_r, e_s, g_s))


@njit(cache=_CACHE, inline="always")
def _covterm(pos, m, c, Cc, sc, om, k1, g_c):
    """The weighted squared standardized difference of the halves' covariate means, computed as a combination of
    the arm-centred covariates, and rigorous bounds on its exact value.

    Inlined into the batch scorer (``inline="always"``), its one caller: compiled as its own function it took 0.12
    to 0.19 s of the first stored pool's compile from an empty numba cache, with covariates or without."""
    M = Cc.shape[1]
    s = 0.0
    lo = 0.0
    up = 0.0
    for j in range(M):
        d = 0.0
        a = 0.0
        for p in range(m):
            v = Cc[pos[p], j]
            d += c[p] * v
            a += abs(c[p]) * abs(v)
        e = k1 * a
        v = d / sc[j]
        s += om[j] * v * v
        ad = abs(d)
        if ad > e:
            vl = (ad - e) / sc[j] - _ETA
            if vl > 0.0:
                lo += om[j] * (vl * vl - _ETA) - _ETA
        vu = (ad + e) / sc[j] + _ETA
        up += om[j] * (vu * vu + _ETA) + _ETA
    return s, lo * (1.0 - g_c), up * (1.0 + g_c)


@njit(cache=_CACHE, inline="always")
def _split_gap_ok(spend, g, m, mask, tau, c):
    """Whether the split of the group ``g[:m]`` (indices into ``spend``) whose positions set in ``mask`` are half A
    keeps its halves' spend within ``tau``: |S_A - S_B| <= tau (S_A + S_B). Each half's spend is summed in the
    order of ``g``, and the test is fl(|S_A - S_B| / (S_A + S_B)) <= fl(tau + c), true when neither half spends.

    For nonnegative finite spends whose sums stay below 2**1022 and a slack c = 4 gamma_{m+2}
    (:func:`_gap_slack`), the test never refuses a split whose exact gap is at most tau < 1, and it admits none
    whose exact gap passes tau + 2c. Each half's sum is within gamma_m of its exact value (sums of nonnegative
    terms; additions whose result is subnormal are exact), and the subtraction, addition, division and the
    threshold's addition each round once: the computed ratio is at most (1 + u)^2 (tau + gamma_m) /
    ((1 - u)(1 - gamma_m)) for an exact gap at most tau, below (tau + c)(1 - u), and the exact gap of an admitted
    split is at most (tau + c)(1 + u)^2 (1 + gamma_m) / (1 - u)^2 + gamma_m <= tau + 2c. A quotient in the
    subnormal range is below every threshold, so its absolute rounding does not change the answer.

    Inlined into the batch scorer (``inline="always"``), and called from Python by :func:`split_meets_gap`:
    compiled as its own function it took 0.14 to 0.20 s of the first stored pool's compile from an empty numba
    cache, with a spend gap or without."""
    SA = 0.0
    SB = 0.0
    for p in range(m):
        if (mask >> p) & 1:
            SA += spend[g[p]]
        else:
            SB += spend[g[p]]
    T = SA + SB
    if T == 0.0:
        return True
    return abs(SA - SB) / T <= tau + c


@njit(cache=_CACHE)
def _gram(A, v, g_nt, g_sg):
    """The Gram matrix of the shifted paths fl(A - v), each entry a dot product in time order; bounds on the shifted
    paths' norms (``g_nt`` = gamma_{T+4}) and on the absolute values of their sums over time (``g_sg`` =
    gamma_{2T+4}); and the largest computed squared norm of a path of ``A`` (module docstring, "Skipping splits")."""
    n, T = A.shape
    At = np.empty((n, T))
    for p in range(n):
        for t in range(T):
            At[p, t] = A[p, t] - v[t]
    G = np.empty((n, n))
    for p in range(n):
        for q in range(p, n):
            x = 0.0
            for t in range(T):
                x += At[p, t] * At[q, t]
            G[p, q] = x
            G[q, p] = x
    Nt = np.empty(n)
    sg = np.empty(n)
    na = 0.0
    for p in range(n):
        s1 = 0.0
        s2 = 0.0
        a2 = 0.0
        for t in range(T):
            s1 += At[p, t]
            s2 += abs(At[p, t])
            a2 += A[p, t] * A[p, t]
        Nt[p] = np.sqrt(G[p, p] + T * _ETA) * (1.0 + g_nt)
        sg[p] = (abs(s1) + g_sg * s2) * (1.0 + 8.0 * _U) + 2.0 * _ETA
        if not a2 <= na:                     # a NaN is kept, and turns the bound off
            na = a2
    return G, Nt, sg, na


def _gram_data(A, u, width, active, shift=None):
    """The Gram matrix and the constants of the split-skipping rule (module docstring, "Skipping splits") for an
    arm's centred paths ``A`` and unit weights ``u``, groups of at most ``width`` markets.

    Keys: ``G``, the computed Gram matrix of the shifted paths fl(A - shift); ``Nt`` and ``sg``, bounds on their norms
    and on the absolute values of their sums over time; ``kapt``, ``amt`` and ``eta``, indexed by group size m, the
    factor kappa_m = gamma_J (1 + gamma_T) + gamma_T with J = m^2 + 2m + 8, the factor 1 + gamma_{2m+8}, and the
    underflow term eta_m, each rounded up; ``shift``, by default the markets' mean path; ``unit``, whether every unit
    weight is 1, so that the estimates take the unit-weight table (:func:`_estimates`); ``skip``, True. With
    ``active`` False, fewer than three markets, no group of three, a value that is not finite, a norm or time sum
    past :data:`_NORM_LIMIT` or a unit weight outside [1 / _WEIGHT_LIMIT, _WEIGHT_LIMIT], the arrays are placeholders
    and ``skip`` is False: every split is scored."""
    A = np.asarray(A, dtype=float)
    n, T = A.shape
    u = np.asarray(u, dtype=float)
    unit = bool(np.all(u == 1.0))
    off = dict(G=np.zeros((1, 1)), Nt=np.zeros(1), sg=np.zeros(1), kapt=np.zeros(width + 1),
               amt=np.ones(width + 1), eta=np.zeros(width + 1), shift=np.zeros(T), unit=unit, skip=False)
    if not active or width < 3 or n < 3 or T < 1:
        return off
    v = A.mean(axis=0) if shift is None else np.asarray(shift, dtype=float)
    if not (np.isfinite(A).all() and np.isfinite(v).all() and np.isfinite(u).all()):
        return off
    if not (u.min() >= 1.0 / _WEIGHT_LIMIT and u.max() <= _WEIGHT_LIMIT):
        return off
    G, Nt, sg, na = _gram(np.ascontiguousarray(A), np.ascontiguousarray(v), _gamma(T + 4), _gamma(2 * T + 4))
    if not (Nt.max() <= _NORM_LIMIT and sg.max() <= _NORM_LIMIT and math.sqrt(na) <= _NORM_LIMIT):
        return off
    U = Fraction(_U)
    gam = lambda k: k * U / (1 - k * U)
    w2 = 1 / Fraction(float(u.min())) ** 2       # (|A| / U_A)^2 <= 1 / min(u)^2 bounds the weights' reciprocals
    kapt = np.array([_up(gam(m * m + 2 * m + 8) * (1 + gam(T)) + gam(T)) for m in range(width + 1)])
    amt = np.array([_up(1 + gam(2 * m + 8)) for m in range(width + 1)])
    eta = np.array([_up((8 * T + 8 + 8 * w2 + 8 * m * m) * Fraction(_ETA)) for m in range(width + 1)])
    return dict(G=G, Nt=Nt, sg=sg, kapt=kapt, amt=amt, eta=eta, shift=v, unit=unit, skip=True)


def _gram_args(gd: dict) -> tuple:
    """The compiled scorers' trailing arguments from :func:`_gram_data`."""
    return gd["G"], gd["Nt"], gd["sg"], gd["kapt"], gd["amt"], gd["eta"], gd["unit"], gd["skip"]


def _split_masks(m: int, Q: int) -> list:
    """The masks of the splits of a group of ``m`` markets into halves of at most ``Q``, in the order
    :func:`_score_batch` tries them: half A holds position 0, the splits by the size of half A, then by its other
    positions in lexicographic order."""
    out = []
    for size_a in range(1, min(Q, m - 1) + 1):
        if m - size_a > Q:
            continue
        for sel in itertools.combinations(range(1, m), size_a - 1):    # half A is position 0 and these of 1..m-1
            out.append(1 | sum(1 << j for j in sel))
    return out


@functools.lru_cache(maxsize=None)
def _split_tables(width: int, Q: int) -> tuple:
    """``(Km, MK, WT, TA, TB, TX)`` for groups of 2 to ``width`` markets: ``Km[m]`` splits each, their masks
    ``MK[m, :Km[m]]`` in :func:`_score_batch`'s order (:func:`_split_masks`), and for entry e = (p, q), p <= q, of the
    group's block of the Gram matrix (row-major), ``WT[m, e, k]`` = c_p c_q, doubled off the diagonal, the weight of
    the entry in split k's form with unit weights (c_p = 1 / |A| on half A and -1 / |B| on half B, each rounded once,
    and their product once), and ``TA``, ``TB``, ``TX`` the entry's count in the sums of the blocks of half A, half B
    and both halves (1 or 2 in a half's block, 1 in the cross block, 0 elsewhere).

    Built by numpy, elementwise, so each weight rounds as its scalar expression does, once a process for each
    ``(width, Q)``, and read-only: the scorer reads them in every call."""
    P = max(width * (width + 1) // 2, 1)
    masks = {m: _split_masks(m, Q) for m in range(2, width + 1)}
    kmax = max([1] + [len(v) for v in masks.values()])
    Km = np.zeros(width + 1, np.int64)
    MK = np.zeros((width + 1, kmax), np.int64)
    WT = np.zeros((width + 1, P, kmax))
    TA = np.zeros((width + 1, P, kmax))
    TB = np.zeros((width + 1, P, kmax))
    TX = np.zeros((width + 1, P, kmax))
    for m, mk in masks.items():
        K = len(mk)
        Km[m] = K
        if not K:
            continue
        MK[m, :K] = mk
        bits = (np.array(mk, np.int64)[:, None] >> np.arange(m)) & 1     # (K, m), 1 on half A
        size_a = bits.sum(axis=1)
        ia = 1.0 / size_a
        ib = 1.0 / (m - size_a)
        c = np.where(bits == 1, ia[:, None], -ib[:, None])
        p, q = np.triu_indices(m)                                        # e = (p, q), p <= q, row-major
        twice = np.where(p == q, 1.0, 2.0)
        E = p.size
        WT[m, :E, :K] = ((c[:, p] * c[:, q]) * twice).T
        ap, aq = bits[:, p] == 1, bits[:, q] == 1
        TA[m, :E, :K] = np.where(ap & aq, twice, 0.0).T
        TB[m, :E, :K] = np.where(~ap & ~aq, twice, 0.0).T
        TX[m, :E, :K] = np.where(ap != aq, 1.0, 0.0).T
    out = (Km, MK, WT, TA, TB, TX)
    for a in out:
        a.flags.writeable = False
    return out


@njit(cache=_CACHE)
def _estimates(rb, ms, nb, want, G, u, unit, Km, MK, WT, TA, TB, TX, v, QV, qa, qb, qx):
    """The Gram estimate q of each split of each group ``rb[b, :ms[b]]`` of a batch with ``want[b]``, b < ``nb``, in
    the tables' order, into ``QV[b, :Km[ms[b]]]`` (module docstring, "The bound"): the split's form c' G c over the
    group's block of ``G``, from its entries on and above the diagonal, ``v``. With unit weights (``unit``), q =
    sum_e WT[m, e, k] v_e. Otherwise the entries carry u_p u_q, each half's block and the cross block are summed by
    ``TA``, ``TB`` and ``TX`` (scratch ``qa``, ``qb``, ``qx``), and q = s_AA / U_A^2 + s_BB / U_B^2 - 2 s_AB /
    (U_A U_B) with each half's weight summed in position order. The splits are a vector across the inner loops.

    One call a batch (:func:`_score_batch`): a compiled call binds each array it is given, inlined or not, and this
    one is given fifteen."""
    for b in range(nb):
        if not want[b]:
            continue
        m = ms[b]
        K = Km[m]
        e = 0
        if unit:
            for p in range(m):
                gp = rb[b, p]
                for q in range(p, m):
                    v[e] = G[gp, rb[b, q]]
                    e += 1
            for k in range(K):
                QV[b, k] = 0.0
            for i in range(e):
                ve = v[i]
                for k in range(K):
                    QV[b, k] += WT[m, i, k] * ve
            continue
        for p in range(m):
            gp = rb[b, p]
            up = u[gp]
            for q in range(p, m):
                v[e] = (up * u[rb[b, q]]) * G[gp, rb[b, q]]
                e += 1
        for k in range(K):
            qa[k] = 0.0
            qb[k] = 0.0
            qx[k] = 0.0
        for i in range(e):
            ve = v[i]
            for k in range(K):
                qa[k] += TA[m, i, k] * ve
                qb[k] += TB[m, i, k] * ve
                qx[k] += TX[m, i, k] * ve
        for k in range(K):
            mask = MK[m, k]
            UA = 0.0
            UB = 0.0
            for p in range(m):
                if (mask >> p) & 1:
                    UA += u[rb[b, p]]
                else:
                    UB += u[rb[b, p]]
            iA = 1.0 / UA
            iB = 1.0 / UB
            QV[b, k] = qa[k] * (iA * iA) + qb[k] * (iB * iB) - qx[k] * (2.0 * (iA * iB))


@njit(cache=_CACHE)
def _group_terms(nu, nt, sm, m, amt_m, kapt_m, eta_m, k1, g_mu, sw, T):
    """The group's terms of the split-skipping rule (module docstring, "Skipping splits") from its markets' largest
    ``Nu``, ``Nt`` and ``sg``: e_r and e_mu at 2 max(Nu) (1 + gamma_{2m+8}) + 4 m eta, a bound on every split's
    computed sum_p |c_p| Nu_p, by the operations :func:`_traj` uses, so each is at least every split's own; e_1; and
    R. Scalars only, so the batch scorer's call binds no array (:func:`_score_batch`)."""
    abs_max = 2.0 * nu * amt_m + 4.0 * m * _ETA
    e_r = k1 * abs_max * sw
    rbar = abs_max * (1.0 + 2.0 * k1)
    e_mu = g_mu * g_mu * rbar * rbar * sw * sw
    rho = np.sqrt(float(T)) * _TWO_ROOT_ETA
    e1 = ((nu + nt) + rho) * (2.0 * _U1) * (1.0 + 8.0 * _U) + _ETA
    R = (kapt_m * ((2.0 * nt) * (2.0 * nt)) + ((2.0 * sm) * (2.0 * sm)) / T + eta_m) * (1.0 + 8.0 * _U) \
        + 4.0 * _ETA
    return e_r, e_mu, e1, R


@njit(cache=_CACHE)
def _group_bounds(g, m, Nu, Nt, sg, kapt, amt, eta, k1, g_mu, sw, T):
    """:func:`_group_terms` of the group ``g[:m]``: its markets' largest ``Nu``, ``Nt`` and ``sg``, taken as
    :func:`_score_batch` takes them."""
    nu = 0.0
    nt = 0.0
    sm = 0.0
    for p in range(m):
        nu = max(nu, Nu[g[p]])
        nt = max(nt, Nt[g[p]])
        sm = max(sm, sg[g[p]])
    return _group_terms(nu, nt, sm, m, amt[m], kapt[m], eta[m], k1, g_mu, sw, T)


@njit(cache=_CACHE)
def _skip_threshold(s_cur, lo_cur, e_r, e_mu, e1, R, T, g_s):
    """``(t3, sigma)``: a split whose Gram estimate exceeds t3 costs more than ``s_cur``, the cheapest split scored,
    and has a lower bound of at least ``lo_cur``, the least scored (module docstring, "Skipping splits"). sigma is at
    least ``s_cur`` and the group's lower bound at sigma at least ``lo_cur``; t3 is at least (sqrt(t) + e_1)^2 + R,
    t the group's upper bound at sigma. Infinite, and nothing is skipped, while ``s_cur`` is not finite."""
    if not s_cur < np.inf:
        return np.inf, s_cur
    e_s = (T * _ETA) * 2.0
    sig = s_cur
    if lo_cur > 0.0 and _lo_at(sig, e_r, e_mu, e_s, g_s) < lo_cur:
        # _lo_at inverted, then stepped up an ulp at a time until it holds
        a = np.sqrt(((lo_cur + _ETA) / (1.0 - 8.0 * _U) + _ETA) * (1.0 + 4.0 * _U)) + e_r
        sig = max(sig, (a * a + e_mu + e_s) * (1.0 + g_s))
        while _lo_at(sig, e_r, e_mu, e_s, g_s) < lo_cur:
            sig = sig * (1.0 + 2.0 * _U) + _ETA
    t = _up_at(sig, e_r, e_s, g_s)
    b = np.sqrt(t) * (1.0 + 4.0 * _U) + e1
    return (b * b + R) * (1.0 + 8.0 * _U) + 4.0 * _ETA, sig


def _rule_reaches(width: int, Q: int) -> bool:
    """Whether some group of 3 to ``width`` markets has at least :data:`SKIP_MIN_SPLITS` splits into halves of at most
    ``Q`` markets, C(m - 1, a - 1) of them with half A of size a, so that the rule can run (:func:`_skip_data`).
    Without one, the Gram data are not built: at Q = 2 every group has at most three splits."""
    return any(sum(math.comb(m - 1, a - 1) for a in range(1, min(Q, m - 1) + 1) if m - a <= Q) >= SKIP_MIN_SPLITS
               for m in range(3, width + 1))


@njit(cache=_CACHE)
def _price_cap(S, C, tv, scale, g):
    """The cost at or above which a group of m markets cannot enter a pricing pass's heap: its computed price, the
    kernel's fl(...fl(fl(fl(s scale) - sigma) - pi_1)... - pi_m), is then at least ``tv``, the heap's bar or -tol,
    whichever is lower. ``S`` and ``C`` are the kernel's sums sigma + pi_1 + ... + pi_m and |sigma| + |pi_1| + ... +
    |pi_m|, in that order, and ``g`` = gamma_{m+2} (:func:`_gamma`). -1 when no group can enter (``tv`` minus
    infinity, or a numerator at most 0); infinity, which rules nothing out, when a value is not finite or ``scale``
    lies outside [2^-1000, 2^1000]. For costs s >= 0, which every scorer returns without covariates.

    Derivation. A product of k factors 1 + delta, |delta| <= u, is 1 + theta with |theta| <= gamma_k (Higham,
    "Accuracy and Stability of Numerical Algorithms", 2nd ed., Lemma 3.1), and an addition rounds by such a factor at
    every scale, being exact below the normal range (Rump 2010, eq. 2.4), while a product may lose eta / 2 there
    (eq. 2.3). The price sums the m + 2 terms x = fl(s scale), -sigma, -pi_j, each through at most m + 1 roundings,
    so it is at least x - S* - gamma_{m+1} (x + C*), with S* and C* the exact sums and x >= s scale (1 - u) -
    eta / 2. The kernel's sums, of m + 1 terms, give S* <= S + gamma_m C* and C* <= C / (1 - gamma_m). With g at
    least u and every gamma_k used, the price is at least s scale (1 - 2g) - S - 3gC - eta / 2, so it is at least
    ``tv`` when s scale (1 - 2g) >= N = tv + S + 3gC + eta / 2. The numerator num = tv + S + 8g (C + |tv|) +
    4 eta, rounded at each step, is at least N: its roundings cost at most 3.1u (C + |tv|) + eta / 2, since |S| <=
    (1 + 3g) C, and 4u <= g. The denominator fl(scale fl(1 - 8g)) is normal and at most scale (1 - 2g). A normal
    quotient q is at least num / den / (1 + u), since a double rounded to nearest is within half its ulp, u |q|, of
    the exact value; q + 4uq, rounded, is then at least num / den. A subnormal quotient is within eta / 2, and the
    sums of subnormals are exact, so adding eta restores it. So a cost at or above the cap prices at or above
    ``tv``. A bar the heap has lowered since the cap was taken leaves the cap at least as high, ruling out no group
    the current bar would keep."""
    if tv == -np.inf:
        return -1.0
    if not (scale >= 1.0 / _SCALE_LIMIT and scale <= _SCALE_LIMIT):
        return np.inf
    G = 8.0 * g
    num = ((tv + S) + G * (C + abs(tv))) + 4.0 * _ETA
    if not num < np.inf:                     # NaN, or a sum past the largest double
        return np.inf
    if num <= 0.0:
        return -1.0
    q = num / (scale * (1.0 - G))
    return (q + 4.0 * _U * q) + _ETA


@njit(cache=_CACHE)
def _rc_cap(S, C, th, g, gw):
    """The lower bound at or above which a group of m markets has a rigorous reduced cost above ``th``, the
    threshold a pass reads it at or below (0 for the bound, which reads the negative ones; the last edge for the
    counts; the cutoff for the collection): the kernel's rc = fl(...fl(fl(lo - sigma) - pi_1)... - pi_m), less
    fl(2 gw fl(mag + |rc|)) with mag the kernel's |lo| + sigma + |pi_1| + ... + |pi_m|. ``S``, ``C`` and ``g`` are
    :func:`_price_cap`'s and ``gw`` the kernel's gamma for the reduced cost's own slack. -1 when every group is
    above it (``th`` minus infinity, or a numerator at most 0); infinity when a value is not finite. For lower bounds
    lo >= 0, which every scorer returns without covariates.

    Derivation, by :func:`_price_cap`'s steps. The sum is at least lo - S* - gamma_{m+1} (lo + C*), mag and its
    magnitude are at most (lo + C*)(1 + gamma_{m+1}), so the slack is at most 4 gw (1 + 2g)(lo + C*) + eta / 2, and
    the last subtraction rounds once more. The reduced cost is then at least lo (1 - k) - S* - k C* - eta, k =
    gamma_{m+1} + u (1 + g) + 4 gw (1 + 2g) + 5u gw <= 2g + 5 gw, which exceeds ``th`` when lo (1 - k) >= th + S +
    (4g + 6gw) C + 2 eta. The numerator, with 8g + 16 gw in the place of 8g, is at least that, and the denominator
    fl(1 - (8g + 16 gw)) at most 1 - k; the quotient is rounded up as in :func:`_price_cap`."""
    if th == -np.inf:
        return -1.0
    G = 8.0 * g + 16.0 * gw
    num = ((th + S) + G * (C + abs(th))) + 4.0 * _ETA
    if not num < np.inf:
        return np.inf
    if num <= 0.0:
        return -1.0
    q = num / (1.0 - G)
    return (q + 4.0 * _U * q) + _ETA


def _batch_scratch(B, width, T, sk):
    """The buffers of :func:`_score_batch` for batches of ``B`` groups of up to ``width`` markets over ``T`` periods:
    ``(batch, scratch, rule's scratch)``. The batch is (rb, ms, caps, res, mks), the caps infinite; the scratch is
    (c, z, r, sel, gs, stats) and the rule's (c, r, v, QV, qa, qb, qx, done, want, gs, stats), or ``None``
    where ``sk`` is None, where the scorer reads none of it. ``stats`` counts the splits admitted and scored in the
    groups the rule scores, and the groups the caps rule out.

    numpy arrays, made before a kernel runs and handed to it (:func:`_score_all`, :func:`_run_kernel`), so that no
    compiled function allocates them: each array type a compiled function allocates compiles one more numpy
    implementation from an empty numba cache. One builder for both kernels gives the batch scorer the same argument
    types from either, so a process that runs both paths compiles it once for each value of ``sk``; the positions
    are int32, a pool's members' type. On 16 markets at Q = 2 the first stored pool's compile took 3.07 s, against
    3.48 s with these buffers and the pool's arrays allocated in the kernels and main's 3.42 s (medians of eight
    processes each, every one from an empty numba cache, the three versions alternated on one core)."""
    rb = np.empty((B, width), np.int32)
    ms = np.zeros(B, np.int64)
    caps = np.full((B, 2), np.inf)
    res = np.empty((B, 3))
    mks = np.zeros(B, np.int64)
    c = np.empty(width)
    r = np.empty(T)
    gs = np.empty(width, np.int64)
    stats = np.zeros(3, np.int64)
    scr = (c, np.empty(T), r, np.empty(width, np.int64), gs, stats)
    if sk is None:
        return (rb, ms, caps, res, mks), scr, None
    kmax = sk[1][1].shape[1]
    P = sk[1][2].shape[1]
    sscr = (c, r, np.empty(P), np.empty((B, kmax)), np.empty(kmax), np.empty(kmax), np.empty(kmax),
            np.zeros(kmax, np.bool_), np.zeros(B, np.bool_), gs, stats)
    return (rb, ms, caps, res, mks), scr, sscr


@njit(cache=_CACHE)
def _score_batch(bat, nb, Q, obj, A, Nu, w, use_w, W, sw, cov, u, tot, tot_err, k1t, g_s, g_mu, gam, apart, sep,
                 spend, tau, blocked, sk, scr, sscr):
    """Score the groups ``rb[b, :ms[b]]``, b < ``nb``, into ``res[b]`` (the cheapest admitted split's cost, the
    least lower bound over the splits, the chosen split's upper bound) and ``mks[b]`` (its mask; 0 for a group with no
    admitted split, which costs ``blocked``; -1 for a group the caps rule out, whose ``res`` is infinite). ``bat`` is
    (rb, ms, caps, res, mks) and the scratch :func:`_batch_scratch`'s; ``cov`` is (Cc, sc, om, has_cov, g_c).

    The one scorer of both kernels (:func:`_score_stored`, :func:`_score_pass`), called once a batch. A compiled call
    binds each array it is given with an atomic reference count, inlined or not, and the scorer reads about thirty:
    called once a group, the binding took about 300 ns of each group's 650 ns in a pricing pass over the 4,598,438
    groups of 40 seasonal markets at Q = 3. A batch binds them once. Where ``sk`` is ``None`` (:func:`_skip_data`),
    every admitted split is scored, in :func:`_split_masks`'s order, by :func:`_traj`, or by :func:`_traj_both` for
    the objective r2 (module docstring, "The R^2 cost"). Otherwise the split-skipping rule's scorer runs (module
    docstring, "Skipping splits"), for the objective ss_res without covariates: the batch's estimates first
    (:func:`_estimates`), then each group's terms (:func:`_group_terms`) and its splits in increasing estimate, each
    split's cost by :func:`_traj`'s operations written in the loop (without period weights, which ss_res does not
    take), and the first split the rule rules out ends the group. A group of fewer than :data:`SKIP_MIN_SPLITS`
    splits is scored whole, in the tables' order, without estimates and without counting in ``stats``. Both scorers
    give the same results, bit for bit, as does every batch size: the least cost wins, a tie to the split first in
    the tables' order, and the least lower bound is the least of all, so the order in which splits are scored does
    not change them.

    The caps. ``caps[b]`` is (cap_s, cap_lo): a group whose cost is at least cap_s, or whose lower bound at least
    cap_lo, is one the pass would not read (:func:`_price_cap`, :func:`_rc_cap`); an infinite cap rules nothing out.
    Every cost and lower bound the scorers return is at least 0 (the passes cap only without covariates and with
    ``blocked`` at least 0), so a cap at most 0 rules the group out before any split. Otherwise the rule's scorer
    takes t3c, the threshold :func:`_skip_threshold` gives cap_s with a lower bound of 0, or a cost of 0 with
    cap_lo, and rules the group out once every split left has an estimate above t3c and the splits scored cost at
    least cap_s or have lower bounds of at least cap_lo: by the rule's argument every split left then costs more than
    cap_s and has a lower bound of at least cap_lo. Once the splits scored reach under both caps the group can no
    longer be ruled out, and it is scored as without them. ``stats`` gains the splits admitted and scored in the
    groups the rule scores (a group ruled out counts the splits scored before it was), and the groups ruled out."""
    rb, ms, caps, res, mks = bat
    T = A.shape[1]
    if sk is not None:
        G, Nt, sg, kapt, amt, eta, unit = sk[0]
        Km, MK, WT, TA, TB, TX = sk[1]
        c, r, v, QV, qa, qb, qx, done, want, gs, stats = sscr
        for b in range(nb):
            want[b] = not (caps[b, 0] <= 0.0 or caps[b, 1] <= 0.0) and Km[ms[b]] >= SKIP_MIN_SPLITS
        _estimates(rb, ms, nb, want, G, u, unit, Km, MK, WT, TA, TB, TX, v, QV, qa, qb, qx)
        for b in range(nb):
            m = ms[b]
            for j in range(m):
                gs[j] = rb[b, j]
            cap_s = caps[b, 0]
            cap_lo = caps[b, 1]
            if cap_s <= 0.0 or cap_lo <= 0.0:    # every cost and lower bound is at least 0
                res[b, 0] = np.inf
                res[b, 1] = np.inf
                res[b, 2] = np.inf
                mks[b] = -1
                stats[2] += 1
                continue
            K = Km[m]
            whole = K < SKIP_MIN_SPLITS          # too few splits for the rule: every admitted split scored
            admitted = 0
            for k in range(K):
                mask = MK[m, k]
                ok = True
                if sep:                          # no border between a market of half A and one of half B
                    for p in range(m):
                        if (mask >> p) & 1:
                            for q in range(m):
                                if not (mask >> q) & 1 and apart[gs[p], gs[q]]:
                                    ok = False
                if ok and tau >= 0.0:            # the halves' spend within tau of the group's
                    ok = _split_gap_ok(spend, gs, m, mask, tau, 4.0 * gam[m + 2])
                done[k] = not ok                 # a refused split is never scored
                if ok:
                    admitted += 1
            if admitted == 0:                    # every split puts bordering markets apart or breaks the gap
                res[b, 0] = blocked
                res[b, 1] = blocked
                res[b, 2] = blocked
                mks[b] = 0
                continue
            k1 = k1t[m]
            e_r = e_mu = e1 = R = 0.0
            t3c = np.inf
            if not whole:
                nu = 0.0
                nt = 0.0
                sm = 0.0
                for p in range(m):
                    nu = max(nu, Nu[gs[p]])
                    nt = max(nt, Nt[gs[p]])
                    sm = max(sm, sg[gs[p]])
                e_r, e_mu, e1, R = _group_terms(nu, nt, sm, m, amt[m], kapt[m], eta[m], k1, g_mu, sw, T)
                if cap_s < np.inf:
                    t3c = _skip_threshold(cap_s, 0.0, e_r, e_mu, e1, R, T, g_s)[0]
                if cap_lo < np.inf:
                    t3c = min(t3c, _skip_threshold(0.0, cap_lo, e_r, e_mu, e1, R, T, g_s)[0])
            capped = t3c < np.inf
            best = np.inf
            best_lo = np.inf
            best_up = np.inf
            best_mask = 0
            best_k = -1
            t3 = np.inf
            scored = 0
            out = False
            while True:
                kk = -1                          # the unscored split of least estimate, the first in order on a tie
                qmin = np.inf
                if whole:
                    for i in range(K):
                        if not done[i]:
                            kk = i
                            break
                else:
                    for i in range(K):
                        if not done[i] and (kk < 0 or QV[b, i] < qmin):
                            kk = i
                            qmin = QV[b, i]
                if capped and (kk < 0 or qmin > min(t3, t3c)):
                    if best >= cap_s or best_lo >= cap_lo:
                        out = True               # every split left is past the caps, and so is every one scored
                        break
                    capped = False               # the group is under both caps: it can no longer be ruled out
                if kk < 0 or qmin > t3:          # every split left is ruled out
                    break
                done[kk] = True
                scored += 1
                mask = MK[m, kk]
                UA = 0.0
                UB = 0.0
                for p in range(m):
                    if (mask >> p) & 1:
                        UA += u[gs[p]]
                    else:
                        UB += u[gs[p]]
                for p in range(m):
                    if (mask >> p) & 1:
                        c[p] = u[gs[p]] / UA
                    else:
                        c[p] = -u[gs[p]] / UB
                for t in range(T):               # _traj's operations, in its order
                    r[t] = 0.0
                abs_cn = 0.0
                for p in range(m):
                    cp = c[p]
                    ip = gs[p]
                    for t in range(T):
                        r[t] += cp * A[ip, t]
                    abs_cn += abs(cp) * Nu[ip]
                S = 0.0                          # ss_res: no period weights (_skip_data)
                for t in range(T):
                    S += r[t]
                mu = S / T
                s = 0.0
                for t in range(T):
                    d = r[t] - mu
                    s += d * d
                te_r = k1 * abs_cn * sw
                rbar = abs_cn * (1.0 + 2.0 * k1)
                te_mu = g_mu * g_mu * rbar * rbar * sw * sw
                e_s = (T * _ETA) * 2.0
                lo = _lo_at(s, te_r, te_mu, e_s, g_s)
                up = _up_at(s, te_r, e_s, g_s)
                moved = False
                if lo < best_lo:
                    best_lo = lo
                    moved = True
                if s < best or (s == best and best_k >= 0 and kk < best_k):   # a tie keeps the split first in order
                    best = s
                    best_up = up
                    best_mask = mask
                    best_k = kk
                    moved = True
                if moved and not whole:
                    t3 = _skip_threshold(best, best_lo, e_r, e_mu, e1, R, T, g_s)[0]
            if not whole:
                stats[0] += admitted
                stats[1] += scored
            if out:
                res[b, 0] = np.inf
                res[b, 1] = np.inf
                res[b, 2] = np.inf
                mks[b] = -1
                stats[2] += 1
            else:
                res[b, 0] = best
                res[b, 1] = best_lo
                res[b, 2] = best_up
                mks[b] = best_mask
    else:
        Cc, sc, om, has_cov, g_c = cov
        c, z, r, sel, gs, stats = scr
        for b in range(nb):
            m = ms[b]
            for j in range(m):
                gs[j] = rb[b, j]
            if caps[b, 0] <= 0.0 or caps[b, 1] <= 0.0:   # every cost and lower bound is at least 0
                res[b, 0] = np.inf
                res[b, 1] = np.inf
                res[b, 2] = np.inf
                mks[b] = -1
                stats[2] += 1
                continue
            best = np.inf
            best_lo = np.inf
            best_up = np.inf
            best_mask = 0
            seen = False                         # a split admitted (every split without sep and without a gap)
            for size_a in range(1, min(Q, m - 1) + 1):
                if m - size_a > Q:
                    continue
                k = size_a - 1                   # half A is position 0 and k of positions 1..m-1, lexicographic
                for j in range(k):
                    sel[j] = j + 1
                while True:
                    mask = 1
                    for j in range(k):
                        mask |= 1 << sel[j]
                    ok = True
                    if sep:                      # no border between a market of half A and one of half B
                        for p in range(m):
                            if (mask >> p) & 1:
                                for q in range(m):
                                    if not (mask >> q) & 1 and apart[gs[p], gs[q]]:
                                        ok = False
                    if ok and tau >= 0.0:        # the halves' spend within tau of the group's
                        ok = _split_gap_ok(spend, gs, m, mask, tau, 4.0 * gam[m + 2])
                    if not ok:
                        j = k - 1
                        while j >= 0 and sel[j] == m - k + j:
                            j -= 1
                        if j < 0:
                            break
                        sel[j] += 1
                        for i in range(j + 1, k):
                            sel[i] = sel[i - 1] + 1
                        continue
                    seen = True
                    UA = 0.0
                    UB = 0.0
                    for p in range(m):
                        if (mask >> p) & 1:
                            UA += u[gs[p]]
                        else:
                            UB += u[gs[p]]
                    for p in range(m):
                        if (mask >> p) & 1:
                            c[p] = u[gs[p]] / UA
                        else:
                            c[p] = -u[gs[p]] / UB
                    if obj == 3:
                        d = 0.0
                        a = 0.0
                        e = 0.0
                        for p in range(m):
                            if (mask >> p) & 1:
                                d += tot[gs[p]]
                            else:
                                d -= tot[gs[p]]
                            a += abs(tot[gs[p]])
                            e += tot_err[gs[p]]
                        e = (e + gam[m + 1] * a) * (1.0 + 4.0 * _U)
                        s = d * d
                        ad = abs(d)
                        lo = max(((ad - e) * (ad - e) - _ETA) * (1.0 - 4.0 * _U) - _ETA, 0.0) if ad > e else 0.0
                        up = ((ad + e) * (ad + e) + _ETA) * (1.0 + 4.0 * _U) + _ETA
                    else:
                        if obj != 1:
                            s, lo, up = _traj(gs, m, c, A, Nu, w, use_w, W, sw, k1t[m], g_s, g_mu, r)
                        else:                          # = 1 - R^2 (module docstring, "The R^2 cost")
                            s, lo, up, q, q_lo, q_up = _traj_both(gs, m, c, A, Nu, k1t[m], g_s, g_mu, r, z)
                            if 0.25 * (s + q) > 1e-12:
                                s = 4.0 * (s / (s + q))
                            if 0.25 * (up + q_up) * (1.0 + 4.0 * _U) > 1e-12:        # else the exact D is at most 1e-12
                                r_lo = max(4.0 * (lo / (lo + q_up)) * (1.0 - 4.0 * _U) - _ETA, 0.0)
                                if 0.25 * (lo + q_lo) * (1.0 - 4.0 * _U) > 1e-12:    # the exact D is above it
                                    lo, up = r_lo, 4.0 * (up / (up + q_lo)) * (1.0 + 4.0 * _U) + _ETA
                                else:                                              # on either side
                                    lo, up = min(r_lo, lo), max(4.0, up)
                    if has_cov:
                        cs, clo, cup = _covterm(gs, m, c, Cc, sc, om, k1t[m], g_c)
                        s += cs
                        lo = (lo + clo) * (1.0 - 2.0 * _U)
                        up = (up + cup) * (1.0 + 2.0 * _U)
                    if lo < best_lo:
                        best_lo = lo
                    if s < best:
                        best = s
                        best_up = up
                        best_mask = mask
                    j = k - 1
                    while j >= 0 and sel[j] == m - k + j:
                        j -= 1
                    if j < 0:
                        break
                    sel[j] += 1
                    for i in range(j + 1, k):
                        sel[i] = sel[i - 1] + 1
            if not seen:                         # every split puts bordering markets apart or breaks the gap
                res[b, 0] = blocked
                res[b, 1] = blocked
                res[b, 2] = blocked
                mks[b] = 0
            else:
                res[b, 0] = best
                res[b, 1] = best_lo
                res[b, 2] = best_up
                mks[b] = best_mask


#: The modes of :func:`_score_pass` past the streamed passes 0 to 4 (:meth:`.streamed.Scorer.run`): the groups at or
#: below a rigorous reduced cost (:func:`.streamed.survivors`), and the groups of given rows
#: (:meth:`.streamed.Scorer.score`).
_MODE_COLLECT, _MODE_ROWS = 5, 6
#: The kernel's arguments that a mode does not read, typed as the modes that read them pass them, so that every mode
#: calls one specialization.
_NO_SCORE_ROWS = np.empty((0, 1), np.int64)
_NO_VALUES = np.zeros(1)


@njit(cache=_CACHE)
def _heap_add(hv, hx, hm, nh, keep, v, x, g, m):
    """Hold the ``keep`` least (value, index) pairs seen in a max-heap ordered by value and then by index, each with its
    group ``g[:m]`` (padded with -1): the pair goes in while the heap has room, else in the place of the greatest, which
    the caller has checked it is below (a later index loses a tie). Returns the heap's size. The pairs kept are the
    ``keep`` first of a stable sort by value of every pair offered, and the heap is scalar loops, which compile in a
    fraction of a sort's time. Compiled on its own, not inlined, and called from one place in :func:`_score_pass`:
    only a group that enters pays the call.

    The index ``x`` is the place in the enumeration, greater than every index held, so the new pair is greater than a
    held pair of equal value: against the new pair only the values are compared, and the index decides only between
    two held pairs."""
    if nh < keep:                            # room: sift up from the end, past every parent not above it
        i = nh
        nh += 1
        while i > 0:
            p = (i - 1) // 2
            if hv[p] > v:
                break
            hv[i] = hv[p]
            hx[i] = hx[p]
            for j in range(hm.shape[1]):
                hm[i, j] = hm[p, j]
            i = p
    else:                                    # full: the greatest out, sift down from the root
        i = 0
        while True:
            c = 2 * i + 1
            if c >= nh:
                break
            if c + 1 < nh and (hv[c + 1] > hv[c] or (hv[c + 1] == hv[c] and hx[c + 1] > hx[c])):
                c += 1
            if hv[c] <= v:                   # the greater child not above the new pair: an equal one is earlier
                break
            hv[i] = hv[c]
            hx[i] = hx[c]
            for j in range(hm.shape[1]):
                hm[i, j] = hm[c, j]
            i = c
    hv[i] = v
    hx[i] = x
    for j in range(hm.shape[1]):
        hm[i, j] = g[j] if j < m else -1
    return nh


@njit(cache=_CACHE, inline="always")
def _first_at_least(edges, v):
    """The first index of the ascending ``edges`` whose edge is at least ``v``, as ``np.searchsorted(edges, v)`` finds
    it, a NaN sorting after every number; a binary search in scalar loops."""
    lo = 0
    hi = edges.size
    if v != v:                               # NaN: past every number, at the first NaN edge
        while lo < hi and edges[lo] == edges[lo]:
            lo += 1
        return lo
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=_CACHE)
def _score_stored(n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c, gam,
                  apart, sep, spend, tau, blocked, sk, bat, scr, sscr, members, cost, cost_lo, cost_up, side_a, g):
    """Every group of 2 to min(2Q, n) markets, one a row of ``members``, in :func:`column_index` order, scored into
    the arrays of the pool :func:`_score_all` lays out: ``members`` (-1 beforehand), ``cost``, ``cost_lo``,
    ``cost_up`` and ``side_a``. ``g`` holds the enumeration's next group, and the batch buffers are
    :func:`_batch_scratch`'s, ``bat[0]`` a row for each group of a batch; ``scr[5]`` gains the splits admitted and the
    splits scored in the groups the rule scores (the pool has no caps, so it rules none out).

    The stored pool's own loop: the groups enumerated a size at a time, a batch of them handed to :func:`_score_batch`
    a call, with the rule's data where it can run and ``sk`` ``None`` where it cannot (:func:`_skip_data`). numba
    prunes the branch on ``sk is not None`` before typing, so each specialization compiles one scorer. The streamed
    paths run :func:`_score_pass`, which calls the same batch scorer, so the two read the same scores; a design runs
    one path or the other, so it compiles one of the two kernels. Its own loop, not a mode of
    :func:`_score_pass`: the stored pool compiles no pass, collection or rescoring code, and no allocation
    (:func:`_batch_scratch`)."""
    hi = 2 * Q if 2 * Q < n else n
    rb, ms, caps, res, mks = bat
    B = rb.shape[0]
    cov = (Cc, sc, om, has_cov, g_c)
    m = 2
    more = hi >= 2
    if more:
        g[0] = 0
        g[1] = 1
    row = 0
    while more:
        nb = 0
        while nb < B and more:
            ms[nb] = m
            for j in range(m):
                rb[nb, j] = g[j]
            nb += 1
            j = m - 1                        # the next group of this size, else the first of the next size
            while j >= 0 and g[j] == n - m + j:
                j -= 1
            if j < 0:
                m += 1
                more = m <= hi
                if more:
                    for i in range(m):
                        g[i] = i
            else:
                g[j] += 1
                for i in range(j + 1, m):
                    g[i] = g[i - 1] + 1
        _score_batch(bat, nb, Q, obj, A, Nu, w, use_w, W, sw, cov, u, tot, tot_err, k1t, g_s, g_mu, gam, apart, sep,
                     spend, tau, blocked, sk, scr, sscr)
        for b in range(nb):
            for j in range(ms[b]):
                members[row, j] = rb[b, j]
            cost[row] = res[b, 0]
            cost_lo[row] = res[b, 1]
            cost_up[row] = res[b, 2]
            side_a[row] = mks[b]
            row += 1


@njit(cache=_CACHE)
def _score_pass(mode, rows, n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu,
                g_c, gam, apart, sep, spend, tau, blocked, sk, pi, sigma, scale, keep, tol, edges, gwidth, thr, size,
                bat, scr, sscr, prune):
    """Every group of 2 to min(2Q, n) markets in :func:`column_index` order, or in ``_MODE_ROWS`` each of ``rows``
    (ascending positions padded with -1), scored by :func:`_score_batch` a batch a call (the buffers
    :func:`_batch_scratch` makes, ``bat[0]`` a row for each group of a batch) and read by ``mode``: the streamed
    paths' kernel (:mod:`.streamed`), as :func:`_score_stored` is the stored pool's. numba prunes the branch on
    ``sk is not None`` before typing, so each specialization compiles one scorer.

    mode 0: the ``keep`` cheapest groups, and the largest cost. mode 1: the ``keep`` most negative reduced costs of
    the costs times ``scale`` below -tol. Both keep the first ``keep`` of a stable sort (:func:`_heap_add`), unsorted,
    with their positions in the enumeration to sort them by. mode 2: the sum of the negative rigorous reduced costs
    (the formula of :func:`_rc_lower`, term for term) and of their magnitudes. mode 3: for each of the ascending
    ``edges``, the number of groups whose rigorous reduced cost is at most it. mode 4: the largest upper bound of a
    group with a split chosen (as :func:`score_columns` reads it for :func:`blocked_cost`), in the place of the
    largest cost. ``_MODE_COLLECT``: every group whose rigorous reduced cost is at most ``thr``, up to ``size``,
    stored with its row of the complete pool and its reduced cost. ``_MODE_ROWS``: the groups of ``rows``, their
    scores stored.

    With ``prune``, modes 1, 2, 3 and the collection give each group its cap as the batch is filled, from the duals:
    the cost at or above which it cannot enter the heap (:func:`_price_cap`, at the heap's bar then), or the lower
    bound at or above which its rigorous reduced cost is above what the mode reads (:func:`_rc_cap`: 0, the last
    edge, ``thr``), and the batch scorer rules out a group that reaches its cap without scoring the rest of its
    splits. A group ruled out is one the mode would not read, so the result is the same, bit for bit; only the work
    counts fall. Not with covariates, where a lower bound can sit an underflow unit below 0, nor with ``blocked``
    below 0, the placeholder of :meth:`.streamed.Scorer`'s first pass.

    Returns (values, members, largest cost, negative sum, magnitude sum, counts, groups, stored members, cost,
    cost_lo, cost_up, side_a, rows of the complete pool, reduced costs, count stored, splits, positions): splits the
    splits admitted and the splits scored in the groups the rule scores and the groups the caps rule out, positions
    the values' places in the enumeration; a field the mode does not fill is empty, or 0."""
    hi = min(2 * Q, n)
    width = max(hi, rows.shape[1], 1)
    rb, ms, caps, res, mks = bat
    B = rb.shape[0]
    stats = scr[5]
    cov = (Cc, sc, om, has_cov, g_c)
    g = np.empty(width, np.int64)            # the group the mode reads
    ge = np.empty(width, np.int64)           # the enumeration's next group
    stored = size if mode == _MODE_COLLECT else 0
    if mode == _MODE_ROWS:
        stored = rows.shape[0]
    members = np.full((stored if mode == _MODE_COLLECT else 0, width), -1, np.int32)
    cost = np.empty(stored)
    cost_lo = np.empty(stored)
    cost_up = np.empty(stored)
    side_a = np.zeros(stored, np.int32)
    full = np.empty(stored if mode == _MODE_COLLECT else 0, np.int64)
    rcs = np.empty(stored if mode == _MODE_COLLECT else 0)
    hcap = max(keep, 1) if mode <= 1 else 1
    hv = np.empty(hcap)
    hx = np.empty(hcap, np.int64)
    hm = np.full((hcap, width), -1, np.int64)
    nh = 0
    bthr = np.inf                            # what a group must beat to enter the heap: its greatest, once full
    cmax = 0.0
    s2 = 0.0
    sabs = 0.0
    counts = np.zeros(edges.size, np.int64)
    out = 0
    total = 0
    capped = prune and not has_cov and blocked >= 0.0 and (mode == 1 or mode == 2 or mode == 3
                                                           or mode == _MODE_COLLECT)
    th = 0.0                                 # the largest rigorous reduced cost the mode reads
    if mode == 3:
        th = edges[edges.size - 1] if edges.size else -np.inf
    elif mode == _MODE_COLLECT:
        th = thr
    me = 2
    nxt = 0
    if mode == _MODE_ROWS:
        more = rows.shape[0] > 0
    else:
        more = hi >= 2
        if more:
            ge[0] = 0
            ge[1] = 1
    while more:
        nb = 0
        while nb < B and more:               # the batch: the next groups, and each one's cap
            if mode == _MODE_ROWS:
                m = 0
                while m < rows.shape[1] and rows[nxt, m] >= 0:
                    rb[nb, m] = rows[nxt, m]
                    m += 1
                nxt += 1
                more = nxt < rows.shape[0]
            else:
                m = me
                for j in range(m):
                    rb[nb, j] = ge[j]
                j = me - 1                   # the next group of this size, else the first of the next size
                while j >= 0 and ge[j] == n - me + j:
                    j -= 1
                if j < 0:
                    me += 1
                    more = me <= hi
                    if more:
                        for i in range(me):
                            ge[i] = i
                else:
                    ge[j] += 1
                    for i in range(j + 1, me):
                        ge[i] = ge[i - 1] + 1
            ms[nb] = m
            if capped:
                S = sigma
                C = abs(sigma)
                for j in range(m):
                    pj = pi[rb[nb, j]]
                    S += pj
                    C += abs(pj)
                if mode == 1:
                    caps[nb, 0] = _price_cap(S, C, min(bthr, -tol) if keep > 0 else -np.inf, scale, gam[m + 2])
                else:
                    caps[nb, 1] = _rc_cap(S, C, th, gam[m + 2], gwidth)
            nb += 1
        _score_batch(bat, nb, Q, obj, A, Nu, w, use_w, W, sw, cov, u, tot, tot_err, k1t, g_s, g_mu, gam, apart, sep,
                     spend, tau, blocked, sk, scr, sscr)
        for b in range(nb):
            mk = mks[b]
            if mk < 0:                       # ruled out by its cap: the mode would not read it
                total += 1
                continue
            m = ms[b]
            for j in range(m):
                g[j] = rb[b, j]
            s = res[b, 0]
            lo = res[b, 1]
            up = res[b, 2]
            if mode == _MODE_ROWS:
                cost[total] = s
                cost_lo[total] = lo
                cost_up[total] = up
                side_a[total] = mk
            elif mode == 4:
                if mk != 0 and up > cmax:
                    cmax = up
            elif mode <= 1:                  # one heap: the costs, or the prices below -tol
                v = s
                if mode == 0:
                    if s > cmax:
                        cmax = s
                else:
                    v = s * scale - sigma
                    for j in range(m):
                        v -= pi[g[j]]
                if v < bthr and keep > 0 and (mode == 0 or v < -tol):
                    nh = _heap_add(hv, hx, hm, nh, keep, v, total, g, m)
                    if nh == keep:
                        bthr = hv[0]
            else:                            # the rigorous reduced cost: modes 2 and 3, and the collection
                rc = lo - sigma
                mag = abs(lo) + sigma
                for j in range(m):
                    rc -= pi[g[j]]
                    mag += abs(pi[g[j]])
                rc = rc - 2.0 * gwidth * (mag + abs(rc))
                if mode == _MODE_COLLECT:
                    if rc <= thr and out < size:
                        for j in range(m):
                            members[out, j] = g[j]
                        cost[out] = s
                        cost_lo[out] = lo
                        cost_up[out] = up
                        side_a[out] = mk
                        full[out] = total
                        rcs[out] = rc
                        out += 1
                elif mode == 2:
                    if rc < 0.0:
                        s2 += rc
                        sabs += -rc
                else:
                    p = _first_at_least(edges, rc)
                    if p < edges.size:
                        counts[p] += 1
            total += 1
    if mode == 3:
        for p in range(1, edges.size):
            counts[p] += counts[p - 1]
    return (hv[:nh], hm[:nh], cmax, s2, sabs, counts, total, members, cost, cost_lo, cost_up, side_a, full, rcs, out,
            stats, hx[:nh])


def _skip_data(gram: tuple, width: int, Q: int, obj: int, has_cov: bool):
    """The split-skipping data :func:`_score_stored` and :func:`_score_pass` take, from :func:`_gram_args`'s eight
    values: ``None`` where the rule does not run (the Gram data off, an objective other than ss_res, or covariates:
    the bound is the ss_res cost's, without covariates), so that the kernels compile without the rule; else the Gram
    data and the split tables (:func:`_split_tables`) for groups of up to ``width`` markets."""
    G, Nt, sg, kapt, amt, eta, unit, skip = gram
    if not (skip and obj == 0 and not has_cov):
        return None
    return (G, Nt, sg, kapt, amt, eta, bool(unit)), _split_tables(width, Q)


def _run_kernel(mode, rows, n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu,
                g_c, gam, apart, sep, spend, tau, blocked, G, Nt, sg, kapt, amt, eta, unit, skip, *, pi=_NO_VALUES,
                sigma=0.0, scale=1.0, keep=1, tol=0.0, edges=_NO_VALUES, gwidth=0.0, thr=0.0, size=0):
    """:func:`_score_pass` from the scorer's arguments and :func:`_gram_args`'s eight values, each argument of the
    type every caller passes it as, so that every streamed path calls one specialization for each value of ``sk``,
    with batches of :data:`SCORE_BATCH` groups (of every row at most in ``_MODE_ROWS``; :func:`_batch_scratch`) and
    the pruning :data:`PRUNE_GROUPS` as they are at the call."""
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    width = max(min(2 * Q, n), rows.shape[1], 1)
    sk = _skip_data((G, Nt, sg, kapt, amt, eta, unit, skip), width, Q, obj, has_cov)
    B = max(int(SCORE_BATCH), 1)
    if mode == _MODE_ROWS:
        B = max(min(int(SCORE_BATCH), rows.shape[0]), 1)
    bat, scr, sscr = _batch_scratch(B, width, A.shape[1], sk)
    return _score_pass(mode, rows, n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s,
                       g_mu, g_c, gam, apart, sep, spend, tau, blocked, sk, np.ascontiguousarray(pi, dtype=float),
                       float(sigma), float(scale), int(keep), float(tol), np.ascontiguousarray(edges, dtype=float),
                       float(gwidth), float(thr), int(size), bat, scr, sscr, bool(PRUNE_GROUPS))


def _score_all(n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c, gam,
               apart, sep, spend, tau, blocked, N, *gram):
    """Every group of 2 to min(2Q, n) markets, ``N`` of them, as :func:`score_columns` lays a pool out: (members,
    cost, cost_lo, cost_up, side_a, splits), splits the splits admitted and the splits scored in the groups the rule
    scores, and the groups ruled out (none: the pool has no caps). The arrays and batches of :data:`SCORE_BATCH`
    groups (:func:`_batch_scratch`) are made here and filled by :func:`_score_stored`, with the rule's data
    (:func:`_skip_data`). ``gram`` is :func:`_gram_args`'s."""
    N = int(N)
    width = max(min(2 * Q, n), 1)
    sk = _skip_data(gram, width, Q, obj, has_cov)
    bat, scr, sscr = _batch_scratch(max(min(int(SCORE_BATCH), N), 1), width, A.shape[1], sk)
    members = np.full((N, width), -1, np.int32)
    cost = np.empty(N)
    cost_lo = np.empty(N)
    cost_up = np.empty(N)
    side_a = np.zeros(N, np.int32)
    _score_stored(n, Q, obj, A, Nu, w, use_w, W, sw, Cc, sc, om, has_cov, u, tot, tot_err, k1t, g_s, g_mu, g_c, gam,
                  apart, sep, spend, tau, blocked, sk, bat, scr, sscr, members, cost, cost_lo, cost_up, side_a,
                  np.empty(width, np.int64))
    return members, cost, cost_lo, cost_up, side_a, scr[5]


def _prepare(Y, objective, weights, cov, cov_scales, cov_weights, width):
    """The arm's centred paths and the constants of the error bounds (module docstring)."""
    n, T = Y.shape
    use_w = objective == "weighted"
    w = np.ones(T)
    W = float(T)
    if use_w:
        w = np.ascontiguousarray(weights, dtype=float)
        if w.shape != (T,) or not np.isfinite(w).all() or (w < 0).any() or float(w.sum()) <= _EPS:
            raise ValueError("objective='weighted' needs T finite, nonnegative weights summing to more than 1e-12.")
        W = float(w.sum())
        mu = (Y @ w) / W
    else:
        mu = Y.mean(axis=1)
    A = np.ascontiguousarray(Y - mu[:, None])        # the levels removed first: the two-pass algorithm
    Nu = np.sqrt(np.einsum("ij,ij->i", A, A)) * (1.0 + _gamma(T + 3))
    sw = math.sqrt(float(w.max())) * (1.0 + 4.0 * _U) if use_w and T else 1.0
    tot = Y.sum(axis=1)
    tot_err = _gamma(max(T, 1)) * np.abs(Y).sum(axis=1) * (1.0 + _gamma(T + 1))
    if cov is None:
        Cc, sc, om, has_cov = np.zeros((n, 1)), np.ones(1), np.zeros(1), False
    else:
        C = np.asarray(cov, dtype=float)
        Cc = np.ascontiguousarray(C - C.mean(axis=0))   # a shift common to every unit leaves the difference exact
        sc = np.asarray(cov_scales, dtype=float)
        om = np.ones(C.shape[1]) if cov_weights is None else np.asarray(cov_weights, dtype=float)
        has_cov = True
    k1t = np.array([_k1(m) for m in range(width + 1)])
    gam = np.array([_gamma(k) for k in range(width + 3)])
    return dict(A=A, Nu=Nu, w=w, use_w=use_w, W=W, sw=sw, Cc=Cc, sc=sc, om=om, has_cov=has_cov, tot=tot,
                tot_err=tot_err, k1t=k1t, g_s=_gamma(T + 6), g_mu=_gamma(2 * T + 4), g_c=_gamma(Cc.shape[1] + 8),
                gam=gam)


#: What the compiled scorer returns for a group with no split that keeps bordering markets apart, before
#: :func:`blocked_cost` is known: no cost is negative.
_UNSPLIT = -1.0


def blocked_cost(n: int, largest: float) -> float:
    """The cost of a group with no split that keeps bordering markets out of opposite halves, in an arm of ``n``
    markets whose other groups' rigorous upper bounds are at most ``largest``: the least power of two above
    ``2 (n // 2 + 1) largest``, so between twice and four times ``(n // 2 + 1) largest``. A design has at most
    ``n // 2`` groups, so every design of groups that split costs less than any design holding a blocked group, and
    the exact optimum holds one only when no design avoids it. 1 when no group splits (``largest`` 0); infinite past
    the largest double.

    The power is taken above the exact product. A floating-point product can round up onto a power of two (``6 *
    (1/3)`` is ``2 - 2**-53`` and rounds to ``2.0``); that power is already above the exact product, so it is the
    answer, not the next one."""
    k = 2 * (n // 2 + 1)
    x = k * float(largest)
    if not x > 0.0:
        return 1.0
    if not math.isfinite(x):
        return math.inf
    m, e = math.frexp(x)
    if m == 0.5 and k * Fraction(largest) < Fraction(x):
        e -= 1
    return math.ldexp(1.0, e) if e <= 1023 else math.inf


def _split_shape(members: np.ndarray, side_a: np.ndarray, Q: int) -> np.ndarray:
    """``side_a`` with a blocked group's mask 0 replaced by its first split's: the first ``max(1, m - Q)`` positions
    in half A, so it reads as a split of 1 to Q markets a side."""
    out = np.asarray(side_a, dtype=np.int32).copy()
    zero = np.flatnonzero(out == 0)
    if zero.size:
        m = (members[zero] >= 0).sum(axis=1)
        out[zero] = (1 << np.maximum(1, m - Q)) - 1
    return out


def _borders_by_position(borders, idx: np.ndarray, n_rows: int):
    """``(apart, sep)`` for the compiled scorer: the arm's rows of ``borders`` (a boolean matrix over the panel's
    rows), or a 1 by 1 placeholder and False without it."""
    if borders is None:
        return np.zeros((1, 1), dtype=np.bool_), False
    B = np.asarray(borders, dtype=bool)
    if B.shape != (n_rows, n_rows):
        raise ValueError(f"borders must be {n_rows} by {n_rows}, one row and column per panel row; got {B.shape}.")
    return np.ascontiguousarray(B[np.ix_(idx, idx)]), True


#: The most an arm's spends may sum to under ``spend_gap``: every half's sum then stays below 2**1021 and every
#: group's below 2**1022, where the rule's error bound holds (:func:`_split_gap_ok`).
SPEND_LIMIT = 2.0 ** 1020


def _spend_gap_by_position(spend_gap, idx: np.ndarray, n_rows: int):
    """``(spend, tau)`` for the compiled scorer: ``spend_gap``'s spends (one per panel row) at the arm's rows, and its
    tau; a placeholder and -1 (off) without it. The arm's rows must ascend, so each half is summed in ascending row
    order, as :func:`split_meets_gap` sums a design's halves."""
    if spend_gap is None:
        return np.zeros(1), -1.0
    spend, tau = spend_gap
    S = np.asarray(spend, dtype=float)
    if S.shape != (n_rows,):
        raise ValueError(f"spend_gap needs one spend per panel row, {n_rows}; got shape {S.shape}.")
    if not np.isfinite(S).all():
        raise ValueError("spend_gap's spends must be finite.")
    if (S < 0.0).any():
        raise ValueError("spend_gap's spends must be nonnegative.")
    if not math.fsum(S) <= SPEND_LIMIT:
        raise ValueError("spend_gap's spends must sum to at most 2**1020; rescale them (the rule reads ratios).")
    tau = float(tau)
    if not 0.0 <= tau < 1.0:
        raise ValueError(f"spend_gap's tau must be in [0, 1); got {tau!r}.")
    if np.any(np.diff(idx) <= 0):
        raise ValueError("With spend_gap the arm's rows must be ascending.")
    return np.ascontiguousarray(S[idx]), tau


def split_meets_gap(spend: np.ndarray, side_a, side_b, tau: float) -> bool:
    """Whether a split's halves (panel rows; ``spend`` one per panel row) keep their spend within ``tau`` by the
    scorer's rule (:func:`_split_gap_ok`), each half summed in ascending row order as the scorer sums an arm."""
    a = {int(u) for u in side_a}
    g = np.array(sorted(a | {int(u) for u in side_b}), dtype=np.int64)
    mask = sum(1 << p for p, u in enumerate(g) if int(u) in a)
    return bool(_split_gap_ok(np.asarray(spend, dtype=float), g, int(g.size), mask, float(tau),
                              _gap_slack(int(g.size))))


def score_columns(
    unit_indices, Ypre: np.ndarray, max_size: int, objective: str = "ss_res",
    weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None, borders: Optional[np.ndarray] = None,
    spend_gap: Optional[Tuple[np.ndarray, float]] = None,
) -> ColumnPool:
    """Every group of 2 to 2Q of ``unit_indices`` with its best split, its cost, and rigorous lower and upper bounds
    on the exact cost, as :func:`.parallelism.enumerate_candidate_pairs` scores them. The arguments are that
    function's; ``Ypre``, ``cov`` and ``unit_weights`` are indexed by panel row.

    ``borders`` (a boolean matrix over the panel's rows, True where two markets share a border) keeps bordering
    markets out of opposite halves: each group's split is the cheapest of those with no border between its halves,
    and its lower bound the least over those splits. A group with no such split costs :func:`blocked_cost`, exactly
    (its bounds equal it), and reads as its first split; the pool stays complete.

    ``spend_gap`` ``(spend, tau)`` (``spend`` one nonnegative spend per panel row, summing to at most
    :data:`SPEND_LIMIT`; ``tau`` in [0, 1)) admits only splits whose halves' spend are within ``tau`` of the group's,
    |S_A - S_B| <= tau (S_A + S_B), by :func:`_split_gap_ok`: never refusing one that meets it exactly, admitting
    none past tau + 2c. With ``borders`` too, a split must meet both, and a group with none costs
    :func:`blocked_cost` as above. The arm's rows must then ascend."""
    if objective not in _OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {sorted(_OBJECTIVES)}.")
    if objective == "weighted" and weights is None:
        raise ValueError("objective='weighted' requires weights.")
    idx = np.asarray(unit_indices, dtype=int)
    n = idx.size
    N = count_columns(n, max_size)
    if N > MAX_COLUMNS:
        raise MlsynthEstimationError(
            f"PANGEO: {n} units at max_supergeo_size={max_size} make {N:,} candidate groups, more than the "
            f"{MAX_COLUMNS:,} the exact design scores; use a smaller max_supergeo_size (the estimator falls back to its "
            f"clustering heuristic past this size).")
    Y = np.asarray(Ypre, dtype=float)[idx]
    width = max(min(2 * int(max_size), n), 1)
    k = _prepare(Y, objective, weights, None if cov is None else np.asarray(cov, float)[idx], cov_scales,
                 cov_weights, width)
    u = np.ones(n) if unit_weights is None else np.asarray(unit_weights, dtype=float)[idx]
    apart, sep = _borders_by_position(borders, idx, np.asarray(Ypre).shape[0])
    spend, tau = _spend_gap_by_position(spend_gap, idx, np.asarray(Ypre).shape[0])
    gd = _gram_data(k["A"], u, width, SKIP_SPLITS and objective == "ss_res" and cov is None
                    and _rule_reaches(width, int(max_size)))
    members, cost, cost_lo, cost_up, side_a, _ = _score_all(
        n, int(max_size), _OBJECTIVES[objective], k["A"], k["Nu"], k["w"], k["use_w"], k["W"], k["sw"], k["Cc"],
        k["sc"], k["om"], k["has_cov"], u, k["tot"], k["tot_err"], k["k1t"], k["g_s"], k["g_mu"], k["g_c"],
        k["gam"], apart, sep, spend, tau, _UNSPLIT, N, *_gram_args(gd))
    if sep or tau >= 0.0:
        blocked = cost == _UNSPLIT
        split = side_a != 0                          # a split chosen: not blocked, and not every split overflowing
        M = blocked_cost(n, float(cost_up[split].max()) if split.any() else 0.0)
        cost[blocked] = cost_lo[blocked] = cost_up[blocked] = M
        side_a = _split_shape(members, side_a, int(max_size))
    finite = np.isfinite(cost)
    if not finite.all():
        members, cost, side_a = members[finite], cost[finite], side_a[finite]
        cost_lo, cost_up = cost_lo[finite], cost_up[finite]
    return ColumnPool(idx, members, cost, side_a, bool(finite.all()), cost_lo, cost_up)


def _price_numpy(members: np.ndarray, cost: np.ndarray, pi: np.ndarray, sigma: float, in_pool: np.ndarray,
                 ntol: float, keep: int) -> Tuple[np.ndarray, np.ndarray]:
    """The ``keep`` groups outside the master (``in_pool`` False) of least reduced cost below ``ntol`` at the duals
    ``pi`` and ``sigma``, ties broken by row, in that order, and those reduced costs: the cost less sigma, less each
    member's dual in the order of the members. One numpy pass a member column, then a stable sort of every entering
    group. :func:`_price_pass` is the compiled form, the one :func:`_price` runs; the tests hold the two equal bit
    for bit."""
    pad = np.append(np.asarray(pi, dtype=float), 0.0)     # position -1 (padding) reads the 0
    rc = cost - sigma
    for j in range(members.shape[1]):
        rc = rc - pad[members[:, j]]
    out = np.where(in_pool, np.inf, rc)
    entering = np.flatnonzero(out < ntol)
    best = entering[np.argsort(out[entering], kind="stable")[:keep]]
    return best, out[best]


@njit(cache=_CACHE)
def _price_pass(members, cost, pi, sigma, in_pool, ntol, keep, buf_i, buf_v):  # pragma: no cover - compiled
    """:func:`_price_numpy` in one pass over the pool, holding at most ``buf_v.size`` (twice ``keep``, ``keep`` at
    least 1) candidates. When the buffer fills, a stable sort keeps its ``keep`` least, and a later group enters it only
    below the largest of those, ``thr``. The rows arrive in increasing order, so every tie in the buffer stands in
    order of row, and a group at ``thr`` or above ranks behind ``keep`` groups already seen: the buffer always holds
    the first ``keep`` of the stable sort of every entering group so far, and its final stable sort returns them in
    that order. The numpy form's stable sort of every entering group took 0.88
    of the root LP's 4.3 seconds on a 40-market Q = 3 arm, with 2.7 and 3.0 million groups entering in its first two
    rounds for a batch of 200; the buffer's sorts take a millisecond.

    A padded member (-1) is skipped where the numpy form subtracts the 0 appended to the duals; ``r - 0.0`` is ``r``
    for every double, ``-0.0`` and NaN included, so the two agree bit for bit. numba does not contract a multiply and
    an add into a fused multiply-add unless asked (``fastmath``), so the same operations in the same order round the
    same way."""
    cap = buf_v.size
    nb = 0
    thr = np.inf
    for j in range(cost.size):
        if in_pool[j]:
            continue
        r = cost[j] - sigma
        for w in range(members.shape[1]):
            u = members[j, w]
            if u >= 0:
                r = r - pi[u]
        if r < ntol and r < thr:
            buf_i[nb] = j
            buf_v[nb] = r
            nb += 1
            if nb == cap:
                o = np.argsort(buf_v[:nb], kind="mergesort")[:keep]
                buf_i[:keep] = buf_i[o]
                buf_v[:keep] = buf_v[o]
                nb = keep
                thr = buf_v[keep - 1]
    o = np.argsort(buf_v[:nb], kind="mergesort")[:keep]
    return buf_i[o], buf_v[o]


#: The compiled pricing pass. With None, :func:`_price` runs :func:`_price_numpy`, the form the tests hold it to.
_price_kernel = _price_pass


def _price(members: np.ndarray, cost: np.ndarray, pi: np.ndarray, sigma: float, in_pool: np.ndarray, ntol: float,
           keep: int) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`_price_numpy`'s rows and reduced costs, compiled (:func:`_price_pass`). Column
    generation prices every group once a round, and on a 40-market Q = 3 arm (4.6 million groups, eleven rounds) the
    numpy pass took 2.8 and its sort 0.88 of the root LP's 4.3 seconds, HiGHS 0.10; compiled, pricing takes 0.55 and
    the root LP 0.84, one thread."""
    if _price_kernel is None:
        return _price_numpy(members, cost, pi, sigma, in_pool, ntol, keep)
    if keep < 1:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    return _price_kernel(members, cost, np.asarray(pi, dtype=float), float(sigma), in_pool, float(ntol), int(keep),
                         np.empty(2 * keep, dtype=np.int64), np.empty(2 * keep))


@dataclass(frozen=True, init=False)
class _Rows:
    """Values on some rows of the pool, read as an array over the whole pool that is -inf off those rows: indexing
    with an array of rows or a mask returns what that array would, and ``numpy.asarray`` builds it. A branch's
    search reads only its own groups, and an array over the 4.6 million groups of a 40-geo Q = 3 arm cost 25 ms
    per branch to fill."""

    rows: np.ndarray
    values: np.ndarray
    size: int

    def __init__(self, rows, values, size):
        rows = np.asarray(rows, dtype=np.int64)
        order = np.argsort(rows, kind="stable")
        object.__setattr__(self, "rows", rows[order])
        object.__setattr__(self, "values", np.asarray(values, dtype=float)[order])
        object.__setattr__(self, "size", int(size))

    @property
    def shape(self):
        return (self.size,)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        idx = idx.astype(np.int64)
        out = np.full(idx.shape, -np.inf)
        if self.rows.size:
            pos = np.minimum(np.searchsorted(self.rows, idx), self.rows.size - 1)
            hit = self.rows[pos] == idx
            out[hit] = self.values[pos[hit]]
        return out

    def __array__(self, dtype=None, copy=None):
        full = np.full(self.size, -np.inf)
        full[self.rows] = self.values
        return full if dtype is None else full.astype(dtype)


def _rc_lower_numpy(pool: ColumnPool, pi: np.ndarray, sigma: float, cost_lo: Optional[np.ndarray] = None,
                    rows: Optional[np.ndarray] = None) -> np.ndarray:
    """:func:`_rc_lower` in numpy, one pass a member column: the form the tests hold :func:`_rc_pass` to, bit for
    bit."""
    pad = np.append(np.asarray(pi, dtype=float), 0.0)     # position -1 (padding) reads the 0
    apad = np.abs(pad)
    lo = pool.cost_lo if cost_lo is None else cost_lo
    members = pool.members
    if rows is not None:
        lo, members = lo[rows], members[rows]
    rc = lo - sigma
    mag = np.abs(lo) + sigma
    for j in range(members.shape[1]):
        rc = rc - pad[members[:, j]]
        mag = mag + apad[members[:, j]]
    rc = rc - 2.0 * _gamma(pool.members.shape[1] + 3) * (mag + np.abs(rc))
    if rows is None:
        return rc
    return _Rows(rows, rc, len(pool))


@njit(cache=_CACHE)
def _rc_pass(members, lo, pi, sigma, c2, rows, every, out):  # pragma: no cover - compiled
    """:func:`_rc_lower_numpy` in one pass: ``out[i]`` for row i (``every``) or row ``rows[i]``. The sum and the
    magnitude of its terms are carried in the numpy form's order, and a padded member is skipped where the numpy form
    adds 0: ``r - 0.0`` is ``r`` for every double, and ``mg + 0.0`` is ``mg`` unless ``mg`` is ``-0.0``, which it
    never is: in rounding to nearest a sum is ``-0.0`` only when both its terms are, and ``abs(lo)`` and every term
    added after it are magnitudes."""
    for i in range(out.size):
        j = i if every else rows[i]
        r = lo[j] - sigma
        mg = abs(lo[j]) + sigma
        for w in range(members.shape[1]):
            u = members[j, w]
            if u >= 0:
                r = r - pi[u]
                mg = mg + abs(pi[u])
        out[i] = r - c2 * (mg + abs(r))


#: The compiled rigorous reduced-cost pass. With None, :func:`_rc_lower` runs :func:`_rc_lower_numpy`, the form the
#: tests hold it to.
_rc_lower_kernel = _rc_pass
_NO_ROWS = np.zeros(0, dtype=np.int64)


def _rc_lower(pool: ColumnPool, pi: np.ndarray, sigma: float, cost_lo: Optional[np.ndarray] = None,
              rows: Optional[np.ndarray] = None) -> np.ndarray:
    """Rigorous lower bounds on every group's exact reduced cost: cost_lo (the pool's, or lower bounds on shifted
    costs) minus its duals and sigma, less the rounding of that sum of width + 1 terms (Rump 2010, Theorem 2.1).
    With ``rows``, only those groups are computed, to the same doubles, and returned as a :class:`_Rows`, -inf on
    every other row, a lower bound on any reduced cost: a branch's search reads only the groups its LP keeps.
    Compiled (:func:`_rc_pass`): on a 40-market Q = 3 arm (4.6 million groups) the
    Lagrangian bound's pass took 0.46 s in numpy (:func:`_rc_lower_numpy`, four arrays the size of the pool a member
    column) and takes 0.09 s compiled."""
    if _rc_lower_kernel is None:
        return _rc_lower_numpy(pool, pi, sigma, cost_lo, rows)
    lo = np.asarray(pool.cost_lo if cost_lo is None else cost_lo, dtype=float)
    pi = np.asarray(pi, dtype=float)
    c2 = 2.0 * _gamma(pool.members.shape[1] + 3)
    if rows is None:
        out = np.empty(pool.members.shape[0])
        _rc_lower_kernel(pool.members, lo, pi, float(sigma), c2, _NO_ROWS, True, out)
        return out
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty(rows.size)
    _rc_lower_kernel(pool.members, lo, pi, float(sigma), c2, rows, False, out)
    return _Rows(rows, out, len(pool))


def lagrangian_bound(pool: ColumnPool, pi: np.ndarray, sigma: float, k: int) -> Tuple[float, np.ndarray]:
    """The Lagrangian bound of the module docstring at duals ``pi`` and ``sigma`` (clipped at 0) for the row
    ``sum(x) >= k``, and every group's reduced cost, both as rigorous lower bounds: the reduced costs from the costs'
    lower bounds less their rounding, the duals summed by ``math.fsum`` (correctly rounded), the negative reduced
    costs summed with the error bound of Rump (2010), Theorem 2.1, and the total formed in rationals and rounded
    down. A lower bound on every design's exact cost, for any duals."""
    sigma = max(float(sigma), 0.0)
    rc = _rc_lower(pool, pi, sigma)
    neg = np.minimum(rc, 0.0)
    s2 = float(neg.sum())
    e2 = (_gamma(max(neg.size, 1)) * float(np.abs(neg).sum()) + _ETA) * (1.0 + _gamma(max(neg.size, 1))) + _ETA
    s1 = math.fsum(float(x) for x in pi)
    L = Fraction(s1) - abs(Fraction(s1)) * Fraction(_U) + Fraction(sigma) * k + Fraction(s2) - Fraction(e2)
    return _down(L), rc


def _linprog(c: np.ndarray, **kw):
    """``scipy.optimize.linprog`` with HiGHS; when it does not return an optimum, run it once more with presolve off,
    as :func:`.mip._run_highs` does for the MIP. HiGHS's presolve returned "Solve error" (status 4) on a feasible
    98-column, 28-market root master in every repeat and at any thread count, and the simplex solved it with presolve
    off (fixture root_master_solve_error.json)."""
    res = linprog(c, **kw)
    if res.status == 0:
        return res
    return linprog(c, options={"presolve": False}, **kw)


def _support(members: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The groups an LP optimum gives positive weight, and their weights."""
    keep = x > PRIMAL_TOL
    return np.asarray(members[keep]), np.asarray(x[keep], dtype=float)


def root_lp(pool: ColumnPool, k: int, *, verbose: bool = False) -> RootLP:
    """The LP over every group with the row ``sum(x) >= k``, by column generation from the seed design and the
    cheapest groups, adding the groups of most negative reduced cost each round until none is negative. The pool must
    be complete and admit a design (:func:`feasible`). Costs are scaled by the power of two of
    :func:`.mip._cost_scale`, since the solver's tolerances are absolute.

    One LP serves every round (:class:`~mlsynth.utils.solvers.cover_simplex.CoverLP`, CLAUDE.md invariant 12). The
    first solve starts from the slack basis by the dual iteration. A round's entering groups are added to the LP as
    it stands: the point it holds stays feasible with the new columns at zero, so the primal iteration continues from
    the basis the last round ended at, and no matrix is rebuilt. The reference solved each round's master from nothing
    (``scipy.optimize.linprog``, HiGHS). On nine stored arms of 20 to 60 markets (6 thousand to 4.6 million groups),
    timed in one process on one thread, the LP takes 0.07 to 0.14 of the reference's time (on the largest, 7.4 ms
    over nine rounds against 90.9 ms over eleven), and the column generation with its pricing passes, which are the
    same code, 0.13 to 0.88. Another solver ends at another optimal vertex, so the multipliers and the number of rounds
    are not HiGHS's; the bound does not rest on them, since :func:`lagrangian_bound` evaluates it at whatever
    multipliers it is given.

    ``verbose`` (False by default, when nothing is emitted) logs at INFO one line an iteration of the LP, through the
    engine's logger while it runs, and one line a round through this module's (CLAUDE.md invariant 10). A
    ``verbose`` that is not a bool raises :class:`~mlsynth.exceptions.MlsynthConfigError`, and an LP that does not
    reach an optimum raises :class:`~mlsynth.exceptions.MlsynthEstimationError` naming its status."""
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be True or False; got {verbose!r}.")
    if verbose:
        _ensure_handler()
    n = pool.unit_indices.size
    scale = mip._cost_scale(pool.cost)
    cost = pool.cost * scale
    tol = _RTOL * max(1.0, float(np.abs(cost).max()))
    in_pool = np.zeros(len(pool), dtype=bool)
    in_pool[[column_index(g, n) for g in seed_partition(n)]] = True
    first = min(len(pool), SEED_PER_UNIT * n)
    in_pool[np.argpartition(cost, first - 1)[:first]] = True
    lp = CoverLP(n, float(k), pool.members.shape[1], verbose=bool(verbose), name="root LP")
    order = entering = np.flatnonzero(in_pool)          # the LP's columns in the order they entered it
    rounds = 0
    while True:
        lp.add_columns(pool.members[entering], cost[entering])
        res = lp.solve()
        if res.status != "optimal":
            raise MlsynthEstimationError(f"PANGEO: the root LP did not solve ({res.status}).")
        pi, sigma, value, x = res.pi, res.sigma, res.objective, res.x
        rounds += 1
        entering, _ = _price(pool.members, cost, pi, max(sigma, 0.0), in_pool, -tol, BATCH_PER_UNIT * n)
        if verbose:
            logger.info("root LP: round %d, %d groups, value %.10g, %d entering", rounds, int(in_pool.sum()),
                        value / scale, entering.size)
        if entering.size == 0:
            break
        entering = np.sort(entering)
        in_pool[entering] = True
        order = np.concatenate([order, entering])
    by_row = np.argsort(order, kind="stable")           # the LP's point, listed by pool row
    cols, x = order[by_row], x[by_row]
    pi, sigma = pi / scale, sigma / scale
    bound, rc = lagrangian_bound(pool, pi, sigma, k)
    pm, px = _support(pool.members[cols], x)
    return RootLP(pi, max(sigma, 0.0), rc, bound, value / scale, rounds, int(cols.size), pm, px, cols, scale, tol)


def _search(pool: ColumnPool, root: RootLP, k: int, Q: int, node_limit: int, progress=None,
            gap=(0.0, 0.0), cuts=None) -> dict:
    """The start design, then the proof search over the groups its upper bound z cannot exclude (reduced cost at
    most z - L, or T - L for the gap target T of ``gap``, the relative and absolute gaps the search may stop at).
    Returns the status, the best design's rows, the lower bound when proved, the nodes, the groups searched and the
    seconds. Both searches report to ``progress`` (:func:`.cover.new_progress`).

    With ``cuts`` (an :class:`.oddset.LazyCuts`), a first start window that holds no design is searched again ranked
    by the odd-set cuts' filter over every group (:func:`.cover.start_design`, ``rerank``): the cuts are formed only
    then, and where the first window holds a design the start is the one without them."""
    t = time.perf_counter()

    def rerank():
        made = cuts.at()
        if made is None:
            return None
        cuts.start = "reranked"
        return made.filter
    start = cover.start_design(pool, root, k, Q, progress=progress, rerank=None if cuts is None else rerank)
    if start.rows.size:
        z_up = sum((Fraction(float(pool.cost_up[j])) for j in start.rows), Fraction(0))
        best = _up(z_up)
        keep = np.flatnonzero(root.reduced_costs <= _up(_cutoff(z_up, gap) - Fraction(root.bound)))
    else:
        best, keep = np.inf, np.arange(len(pool))
    res = cover.search(pool, root, keep, k, Q, best, node_limit, progress=progress, rel_gap=gap[0], abs_gap=gap[1])
    rows = res.rows if res.rows.size else start.rows
    return dict(search=res.status, rows=rows, lower=res.lower, nodes=start.nodes + res.nodes, kept=keep.size,
                seconds=time.perf_counter() - t)


def _incidence(members: np.ndarray, n: int) -> np.ndarray:
    """The groups-by-units incidence of ``members`` (rows padded with -1), as booleans."""
    inc = np.zeros((members.shape[0], n), dtype=bool)
    for t in range(members.shape[1]):
        ok = members[:, t] >= 0
        inc[np.flatnonzero(ok), members[ok, t]] = True
    return inc


def _clique_rows(x: np.ndarray, members: np.ndarray, cap: int = CLIQUE_PER_ROUND) -> List[Tuple[int, ...]]:
    """Cliques of the conflict graph on the support of the LP point ``x`` that it violates: groups pairwise sharing a
    unit, at least three of them, no unit common to all (a cover row already holds those), with ``sum x > 1``.

    Finding a violated clique is a maximum-weight clique problem, strongly NP-hard, and a graph on m vertices can
    have 3^(m/3) maximal cliques (Moon and Moser, Israel J. Math. 3 (1965) 23-28, Theorem 1), so the support's cliques are not
    listed (Atamturk, Nemhauser and Savelsbergh, "Conflict graphs in solving integer programming problems", EJOR 121
    (2000) 40-55, p. 50). The separation is the root-vertex scheme of Hoffman and Padberg as Marzi, Rossi and Smriglio
    state it ("Computational study of separation algorithms for clique inequalities", Soft Comput. 23 (2019)
    3013-3027, section 2, Algorithms 1 and 2): the roots in order of nondecreasing degree; a root whose weight plus
    its remaining neighbours' weights cannot pass 1 is skipped (Algorithm 1, step 5); otherwise its clique is grown
    greedily, the heaviest remaining neighbour first (Algorithm 2 with f = x, ties to the lower index); then the root
    leaves the graph. Each root costs at most its degree times the clique's size, so a round is polynomial in the
    support; the cliques it returns are valid cuts whether or not they are the most violated. Returns at most ``cap``
    of them, distinct, most violated first, as row indices of ``members``."""
    supp = np.flatnonzero(x > _EPS)
    sets = [frozenset(int(u) for u in members[j][members[j] >= 0]) for j in supp]
    w = [float(x[j]) for j in supp]
    m = supp.size
    adj = [set() for _ in range(m)]
    for a in range(m):
        for b in range(a + 1, m):
            if sets[a] & sets[b]:
                adj[a].add(b)
                adj[b].add(a)
    alive = set(range(m))
    out = []
    for i in sorted(range(m), key=lambda a: (len(adj[a]), a)):
        near = adj[i] & alive
        if w[i] + math.fsum(w[j] for j in near) - 1.0 > _VIOLATION:
            R, cand = [i], set(near)
            while cand:
                j = min(cand, key=lambda v: (-w[v], v))
                R.append(j)
                cand &= adj[j]
            v = math.fsum(w[a] for a in R) - 1.0
            key = tuple(sorted(int(supp[a]) for a in R))
            if len(R) >= 3 and v > _VIOLATION and not frozenset.intersection(*(sets[a] for a in R)):
                out.append((-v, key))        # distinct: every clique holds its root, which then leaves the graph
        alive.discard(i)
    out.sort()
    return [K for _, K in out[:cap]]


def _lift(K: Sequence[int], members: np.ndarray, order: np.ndarray, inc: Optional[np.ndarray] = None) -> np.ndarray:
    """The clique ``K`` (row indices of ``members``) grown greedily over ``order``: a group joins only when it meets
    every member so far, those added before it included. A group that meets only the members of ``K`` can miss
    another added group, and two such groups can be in one design. Returns the members, ``K`` first."""
    if inc is None:
        inc = _incidence(members, int(members.max()) + 1)
    out = [int(j) for j in K]
    ok = np.ones(inc.shape[0], dtype=bool)
    for j in out:
        ok &= inc[:, inc[j]].any(axis=1)
    ok[out] = False
    for j in order:
        j = int(j)
        if ok[j]:
            out.append(j)
            ok &= inc[:, inc[j]].any(axis=1)
            ok[j] = False
    return np.asarray(out, dtype=np.int64)


def _lp(pool: ColumnPool, cols: np.ndarray, units: np.ndarray, kk: int, cliques):
    """The LP over the groups ``cols`` covering ``units`` once each, with ``sum(x) >= kk`` when kk > 0 and a row
    ``sum x <= 1`` for each clique's members among ``cols`` (cliques with fewer than two are left out). Costs are
    scaled by the power of two of :func:`.mip._cost_scale`, as :func:`root_lp` does. Returns the result (None when
    it has no solution), the cliques kept as pool rows, and the scale."""
    n = int(pool.unit_indices.size)
    rows = pool.members[cols]
    r, c = np.nonzero(rows >= 0)
    relabel = -np.ones(n, dtype=np.int64)
    relabel[units] = np.arange(units.size)
    A = sp.csr_matrix((np.ones(r.size), (relabel[rows[r, c]], r)), shape=(units.size, cols.size))
    ub = [-np.ones(cols.size)] if kk > 0 else []
    rhs = [-float(kk)] if kk > 0 else []
    kept = []
    for K in cliques:
        row = np.isin(cols, K)
        if row.sum() >= 2:
            ub.append(row.astype(float))
            rhs.append(1.0)
            kept.append(cols[row])
    scale = mip._cost_scale(pool.cost[cols])
    kw = dict(A_ub=sp.csr_matrix(np.array(ub)), b_ub=rhs) if ub else {}
    res = _linprog(pool.cost[cols] * scale, A_eq=A, b_eq=np.ones(units.size), bounds=(0, 1), method="highs", **kw)
    return (res if res.status == 0 else None), kept, scale


def _shifted(pool: ColumnPool, cliques, mu: np.ndarray, rows: Optional[np.ndarray] = None) -> np.ndarray:
    """Rigorous lower bounds on every group's shifted cost, cost_lo plus the duals of the cliques it is in: the
    float sum of at most m + 1 terms (m the most cliques a group is in) less twice its rounding (Higham 2002,
    Lemma 3.1).

    With ``rows``, only those groups are computed, to the same doubles (m still counts every group's cliques), and
    returned as a :class:`_Rows`, -inf on every other row, a lower bound on any shifted cost. A branch's search
    reads only its groups and its fixed group, and the whole pool cost each branch 89 ms at the 4.6 million groups
    of a 40-geo Q = 3 arm."""
    pairs = list(zip(cliques, mu))
    shift = np.zeros(len(pool))
    for K, m in pairs:
        shift[K] += float(m)
    members = np.concatenate([np.asarray(K, dtype=np.int64) for K, _ in pairs]) if pairs else np.zeros(0, np.int64)
    most = int(np.unique(members, return_counts=True)[1].max()) if members.size else 0
    gam = 2.0 * _gamma(most + 2)
    if rows is None:
        return (pool.cost_lo + shift) - gam * (np.abs(pool.cost_lo) + shift)
    rows = np.asarray(rows, dtype=np.int64)
    c, d = pool.cost_lo[rows], shift[rows]
    return _Rows(rows, (c + d) - gam * (np.abs(c) + d), len(pool))


@dataclass(frozen=True)
class _Duals:
    """A residual LP's duals, in the form cover.search reads: ``pi`` over every unit (0 on covered ones), ``sigma``,
    rigorous lower bounds on every pool row's reduced cost, and the LP's cliques (pool rows) with their duals
    ``mu >= 0`` and rigorous lower bounds on every row's shifted cost (None without cliques). A branch's bounds are
    :class:`_Rows` over its own groups, -inf elsewhere."""

    pi: np.ndarray
    sigma: float
    reduced_costs: np.ndarray
    cliques: tuple = ()
    mu: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cost_lo: Optional[np.ndarray] = None


def _residual_lp(pool: ColumnPool, cols: np.ndarray, units: np.ndarray, kk: int, cliques=()):
    """The LP of :func:`_lp` and its Lagrangian bound. With cliques ``K`` and their duals ``mu >= 0``, every design
    ``x`` over ``cols`` costs

    .. math::

       c^\\top x = \\sum_G \\tilde c_G x_G - \\sum_K \\mu_K + \\sum_K \\mu_K s_K, \\qquad
       \\tilde c_G = c_G + \\sum_{K \\ni G} \\mu_K,

    with slack :math:`s_K = 1 - \\sum_{G \\in K} x_G \\ge 0`, so the bound of the module docstring on the shifted
    costs, less :math:`\\sum \\mu`, bounds the cost (Conforti et al. 2014, Proposition 8.1, p. 322; the cuts are those
    of Marzi, Rossi and Smriglio 2019). It is evaluated as :func:`lagrangian_bound` does, the shifted costs and
    reduced costs from the costs' lower bounds less their rounding, and the duals' sum exact. Returns
    ``(duals, L, value)``: the :class:`_Duals`, the bound as a rational, and the LP's value; None when the LP
    has no solution."""
    cols = np.asarray(cols, dtype=np.int64)
    units = np.asarray(units, dtype=np.int64)
    if cols.size == 0:
        return None
    res, kept, scale = _lp(pool, cols, units, kk, cliques)
    if res is None:
        return None
    n = int(pool.unit_indices.size)
    pi = np.zeros(n)
    pi[units] = np.asarray(res.eqlin.marginals, dtype=float) / scale
    marg = -np.asarray(res.ineqlin.marginals, dtype=float) / scale if (kk > 0 or kept) else np.zeros(0)
    sigma = max(float(marg[0]), 0.0) if kk > 0 else 0.0
    mu = np.maximum(marg[1 if kk > 0 else 0:], 0.0)
    duals, L = _bound_from(pool, cols, units, kk, kept, pi, sigma, mu)
    return duals, L, float(res.fun) / scale


def _bound_from(pool: ColumnPool, cols: np.ndarray, units: np.ndarray, kk: int, kept, pi: np.ndarray,
                sigma: float, mu: np.ndarray, restrict: bool = False, shift_rows: Optional[np.ndarray] = None):
    """The :class:`_Duals` and rigorous Lagrangian bound of :func:`_residual_lp` for multipliers ``pi`` (on
    ``units``), ``sigma >= 0`` (on ``sum(x) >= kk``) and ``mu >= 0`` (one per clique in ``kept``) over the groups
    ``cols``. Any multipliers of those signs give a valid bound (Conforti et al. 2014, Proposition 8.1, p. 322, and
    Remark 8.6, p. 324); optimal ones give the LP's value.
    With ``restrict`` the reduced costs are computed over ``cols`` only (:func:`_rc_lower`), and with ``shift_rows``
    the shifted costs over those rows only (:func:`_shifted`), which must hold ``cols``. Returns ``(duals, L)``,
    L a rational."""
    lo = _shifted(pool, kept, mu, rows=shift_rows) if kept else None
    rc = _rc_lower(pool, pi, sigma, lo, rows=cols if restrict else None)
    neg = np.minimum(rc[cols], 0.0)
    s2 = float(neg.sum())
    g = _gamma(max(neg.size, 1))
    e2 = (g * float(np.abs(neg).sum()) + _ETA) * (1.0 + g) + _ETA     # as lagrangian_bound: two products
    s1 = math.fsum(float(x) for x in pi[units])
    L = Fraction(s1) - abs(Fraction(s1)) * Fraction(_U) + Fraction(sigma) * kk + Fraction(s2) - Fraction(e2) \
        - sum((Fraction(float(m)) for m in mu), Fraction(0))
    return _Duals(pi, sigma, rc, tuple(kept), mu if len(kept) else np.zeros(0), lo), L


def _separate_cliques(pool: ColumnPool, keep: np.ndarray, k: int, rounds: Optional[int] = None, *,
                      verbose: bool = False) -> tuple:
    """Clique cuts for the LP over the groups ``keep`` (:func:`_lp` with ``sum(x) >= k``): each round solves the LP
    with the cuts so far, takes the violated cliques of its support (:func:`_clique_rows`) and lifts each over the
    kept groups in order of LP value, then cost (:func:`_lift`). At most ``rounds`` LPs (``CLIQUE_ROUNDS`` when
    None); it stops when a round adds no new clique, or when its LP has no optimum. Returns the cliques as arrays
    of pool rows; empty when the groups cannot cover the arm.

    The rounds keep one LP on the library's simplex (:class:`~mlsynth.utils.solvers.cover_simplex.CoverLP`, named
    ``clique LP``): the kept groups enter once, each round's cliques are added as rows ``sum of the clique <= 1``,
    and the next round goes on by the dual iteration from the basis the last one stopped at, which the new rows
    leave dual feasible. Rebuilding the LP and solving it from nothing every round, as the ``scipy`` call did,
    cost 3 to 10 times the LP time over 20 calls on ten arms of 24 and 32 markets at Q = 2 and 3 (0.10 to 0.31
    of it remained, 2.62 s against 12.76 s in all), with gains in the LP's value from the cliques of 0.89 to
    1.13 of those rounds'. The engine stops at its own optimal vertex, so the
    cliques are not the ones HiGHS's vertex gave; each is a clique of the kept groups either way.

    ``verbose`` (False by default, when nothing is emitted) logs one line an iteration of the LP through the
    engine's logger and one line a round through this module's, at INFO. A ``verbose`` that is not a bool raises
    :class:`~mlsynth.exceptions.MlsynthConfigError`."""
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be True or False; got {verbose!r}.")
    rounds = CLIQUE_ROUNDS if rounds is None else int(rounds)
    keep = np.asarray(keep, dtype=np.int64)
    n = int(pool.unit_indices.size)
    if rounds <= 0 or keep.size == 0:
        return ()
    mem = pool.members[keep]
    inc = _incidence(mem, n)
    if not inc.any(axis=0).all():
        return ()
    cliques, seen = [], set()
    scale = mip._cost_scale(pool.cost[keep])
    lp = CoverLP(n, float(k), int(mem.shape[1]), verbose=bool(verbose), name="clique LP")
    lp.add_columns(mem, pool.cost[keep] * scale)
    for r in range(rounds):
        got = lp.solve()
        if got.status != "optimal":
            break
        x, value = got.x, got.objective
        order = np.lexsort((pool.cost_lo[keep], -x))
        new = []
        for K in _clique_rows(x, mem):
            lifted = np.sort(_lift(K, mem, order, inc))
            key = tuple(lifted.tolist())
            if key not in seen:
                seen.add(key)
                new.append(lifted)
        if verbose:
            logger.info("clique LP: round %d over %s groups: value %.12g, %d new cliques, %d in all",
                        r + 1, f"{keep.size:,}", value / scale, len(new), len(cliques) + len(new))
        if not new:
            break
        coef = np.zeros((len(new), keep.size))
        for i, K in enumerate(new):
            coef[i, K] = 1.0
        lp.add_rows(coef, np.full(len(new), -np.inf), np.ones(len(new)))
        cliques += new
    return tuple(keep[K] for K in cliques)


def _parent_lp(pool: ColumnPool, keep: np.ndarray, k: int, cliques):
    """The LP over the groups ``keep`` in the boxed form of :func:`solve_boxed_lp`: a row per unit (= 1), the
    cardinality row ``k <= sum(x) <= max(|keep|, k)`` (its upper bound never binds, since every x is at most 1), and a
    row ``0 <= sum x <= 1`` for each clique with at least two members among ``keep``. Returns ``(A, rl, ru,
    cliques)``, the cliques those rows hold, as pool rows."""
    n = int(pool.unit_indices.size)
    mem = pool.members[keep]
    r, c = np.nonzero(mem >= 0)
    blocks = [sp.csr_matrix((np.ones(r.size), (mem[r, c], r)), shape=(n, keep.size)),
              sp.csr_matrix(np.ones((1, keep.size)))]
    rl, ru, kept = [np.ones(n), [float(k)]], [np.ones(n), [float(max(keep.size, k))]], []
    for K in cliques:
        row = np.isin(keep, K)
        if row.sum() >= 2:
            blocks.append(sp.csr_matrix(row[None, :].astype(float)))
            rl.append([0.0])
            ru.append([1.0])
            kept.append(keep[row])
    return sp.vstack(blocks, format="csc"), np.concatenate(rl), np.concatenate(ru), kept


def _branches(pool: ColumnPool, root: RootLP, keep: np.ndarray, k: int, cliques=(), best_up: float = np.inf):
    """Every branch of :func:`_iter_branches`, as a list."""
    return list(_iter_branches(pool, root, keep, k, cliques, best_up))


def _iter_branches(pool: ColumnPool, root: RootLP, keep: np.ndarray, k: int, cliques=(),
                   best_up: float = np.inf):
    """The first level of the search, each branch with its residual LP. The search branches on the unit with the
    fewest kept groups (ties to the first unit); a branch fixes one of them, and the cover problem left over (the
    other units, the kept groups disjoint from it, at least k - 1 groups) is an LP relaxation of its own, with the
    ``cliques`` restricted to the groups left (a clique holding the fixed group has none left).

    That LP is the parent LP (:func:`_parent_lp`) with bounds changed: the fixed group at 1 and every group meeting
    it at 0. A child changes bounds only, so its basis matrix is the parent's and the parent's optimal basis stays
    dual feasible (Koberstein, "The Dual Simplex Method", PhD thesis, Paderborn, 2005, chapter 1, p. 2): the parent is
    solved once by :func:`solve_boxed_lp`, and each child starts from its
    optimal basis and inverse, with no factorization. A child stops as soon as its bound reaches ``best_up``
    (Pan, Linear Programming Computation, 2nd ed., Springer, 2023, Lemma 8.3.4, p. 216: the dual objective does not
    decrease), so a branch the incumbent prunes costs no more LP
    work than that. The duals at the point it stops, restricted to the units and cliques left, give the Lagrangian
    bound of :func:`_residual_lp` (:func:`_bound_from`): valid at any iterate, the residual LP's value at the
    child's optimum. Costs are scaled by the power of two of :func:`.mip._cost_scale`, as :func:`root_lp` does.

    Yields ``(row, bound, rows_left, duals)`` per branch, the bound covering the fixed group's cost lower bound, in
    the order of that cost; a branch with no feasible residual has bound infinity and no duals. Each branch's LP
    is solved when the branch is drawn, so a caller that stops early solves no more, and holds only the branches
    it keeps: a branch's duals carry two arrays over the whole pool, 74 MB at the 4.6 million groups of a 40-geo
    Q = 3 arm, and that arm's 1,519 branches held at once passed 14 GB."""
    keep = np.asarray(keep, dtype=np.int64)
    if keep.size == 0:
        return
    n = int(pool.unit_indices.size)
    inc = _incidence(pool.members[keep], n)
    g0 = int(np.argmin(inc.sum(axis=0)))
    order = np.flatnonzero(inc[:, g0])[np.argsort(pool.cost_lo[keep[inc[:, g0]]], kind="stable")]
    if order.size == 0:
        return
    A, rl, ru, kept = _parent_lp(pool, keep, k, cliques)
    scale = mip._cost_scale(pool.cost[keep])
    c = pool.cost[keep] * scale
    parent = solve_boxed_lp(c, A, rl, ru, np.zeros(keep.size), np.ones(keep.size))
    cutoff = float(best_up) * scale if np.isfinite(best_up) else None
    kk = max(int(k) - 1, 0)
    in_left = np.zeros(len(pool), dtype=bool)          # a child's groups, as a mask over the pool
    for a in order:
        # The generator's frame keeps its locals between draws, and the branches below that yield before an LP
        # (a group covering the arm, no group left, an infeasible child) would leave the previous branch's duals
        # and LP result bound here while the caller searches the new branch: up to 74 MB and 37 MB at the 4.6
        # million groups of a 40-geo Q = 3 arm. They are dropped as each draw starts.
        duals = res = None
        j = int(keep[a])
        G = inc[a]
        left_mask = ~inc[:, G].any(axis=1)
        left = keep[left_mask]
        units = np.flatnonzero(~G)
        lo_j = Fraction(float(pool.cost_lo[j]))
        if units.size == 0:
            yield (j, _down(lo_j) if kk == 0 else np.inf, left, None)
            continue
        if left.size == 0 or parent.status == "infeasible":
            yield (j, np.inf, left, None)
            continue
        lo = np.zeros(keep.size)
        up = left_mask.astype(float)
        lo[a] = up[a] = 1.0
        res = solve_boxed_lp(c, A, rl, ru, lo, up, basis=parent.basis, cutoff=cutoff)
        if res.status == "infeasible":
            yield (j, np.inf, left, None)
            continue
        y = res.y / scale
        pi = np.zeros(n)
        pi[units] = y[units]
        sigma = max(float(y[n]), 0.0) if kk > 0 else 0.0
        use, mu = [], []
        in_left[left] = True
        for K, m in zip(kept, np.maximum(-y[n + 1:], 0.0)):
            K_left = K[in_left[K]]
            if K_left.size >= 2:
                use.append(K_left)
                mu.append(float(m))
        in_left[left] = False
        duals, L = _bound_from(pool, left, units, kk, use, pi, sigma, np.asarray(mu, dtype=float), restrict=True,
                               shift_rows=np.append(left, j))     # the search reads the fixed group's too
        yield (j, _down(L + lo_j), left, duals)


def _reopt_budget(pool: ColumnPool, keep: np.ndarray, cap: Optional[int] = None) -> int:
    """The plain stage's node budget in :func:`_search_gated`: the children's columns, summed over the first level
    of :func:`_branches` (each child's LP has one column per group it keeps), so the plain search gets about as many
    nodes as re-optimisation would solve LP columns. 0 when no group is kept.

    With ``cap`` the count stops once it reaches the cap and returns ``min(count, cap)``: in full it costs the
    branches times the kept groups, and over a nearly whole pool (2.39 million groups at 36 geos and Q = 3, with
    the tens of thousands of branches that brings) that ran past half an hour, for a budget the gate then cut to
    its node limit."""
    keep = np.asarray(keep, dtype=np.int64)
    if keep.size == 0:
        return 0
    inc = _incidence(pool.members[keep], int(pool.unit_indices.size))
    g0 = int(np.argmin(inc.sum(axis=0)))
    total = 0
    for a in np.flatnonzero(inc[:, g0]):
        total += int((~inc[:, inc[a]].any(axis=1)).sum())
        if cap is not None and total >= cap:
            return int(cap)
    return total


def _branch_bounds(pool: ColumnPool, root: RootLP, keep: np.ndarray, k: int, Q: int):
    """Each first-level branch's fixed row and rigorous lower bound on every design holding it (:func:`_branches`)."""
    return [(j, b) for j, b, _, _ in _branches(pool, root, keep, k)]


def _search_reopt(pool: ColumnPool, root: RootLP, keep, k: int, Q: int, best_up: float,
                  node_limit: int, progress=None, gap=(0.0, 0.0), *, verbose: bool = False) -> "cover.CoverSearch":
    """The proof search with duals re-optimised one level down: a branch whose residual bound reaches the
    incumbent is pruned, and each other branch is searched with its residual LP's duals (:func:`_branches`), the
    incumbent and the node budget carried from branch to branch. Measured from the optimum at Q = 2, it placed
    0.88 million nodes against 2.89 million at 40 geos and 6.15 million against 10.35 million at 50; a second level
    halved the nodes again but cost 1,900 LPs and lost. Returns a :class:`.cover.CoverSearch`: when proved, its
    lower bound holds for every design over ``keep``. Each branch's search reports to ``progress``, whose total
    also counts each branch's fixed group, as the node count does. With a ``gap`` (relative, absolute), branches
    and nodes are pruned against the incumbent's gap target (:func:`.cover.gap_target`), and the lower bound is the
    least of the last incumbent's target and the branches' bounds. ``verbose`` goes to the clique rounds
    (:func:`_separate_cliques`)."""
    keep = np.asarray(keep, dtype=np.int64)
    if keep.size == 0:                       # no group fits under the target, so no design lies below it
        return cover.CoverSearch("proved", keep, float(best_up),
                                 float(cover.gap_target(float(best_up), float(gap[0]), float(gap[1]))), 0)
    n = int(pool.unit_indices.size)
    held = np.zeros(n, dtype=bool)
    mem = pool.members[keep]
    held[mem[mem >= 0]] = True
    if not held.all():                                # a unit no kept group covers: no design over keep
        return cover.CoverSearch("proved", np.zeros(0, np.int64), float(best_up), float(best_up), 0)
    best, rows_best, lowest, nodes, status = float(best_up), np.zeros(0, np.int64), np.inf, 0, "proved"
    cliques = _separate_cliques(pool, keep, k, verbose=verbose)
    rel, ab = float(gap[0]), float(gap[1])
    for j, bound, left, duals in _iter_branches(pool, root, keep, k, cliques, best_up=cover.gap_target(best, rel, ab)):
        if bound >= cover.gap_target(best, rel, ab):
            continue
        if nodes + 1 > node_limit:                    # the fixed group is a node of its own
            status = "node_limit"
            break
        res = cover.search(pool, duals, left, k, Q, best, node_limit - nodes - 1, fixed=(j,), progress=progress,
                           rel_gap=rel, abs_gap=ab)
        nodes += res.nodes + 1
        if progress is not None:
            progress[cover.P_TOTAL] += 1.0
        if res.rows.size and res.upper < best:
            best, rows_best = res.upper, res.rows
        lowest = min(lowest, res.lower)
        if res.status == "node_limit":
            status = "node_limit"
            break
    return cover.CoverSearch(status, rows_best, best, float(min(cover.gap_target(best, rel, ab), lowest)), int(nodes))


def _search_gated(pool: ColumnPool, root: RootLP, keep, k: int, Q: int, best_up: float,
                  node_limit: int, progress=None, gap=(0.0, 0.0), *, verbose: bool = False) -> "cover.CoverSearch":
    """The second proof search: the plain search (:func:`.cover.search` with the root's duals) for at most
    :func:`_reopt_budget` nodes and at most ``cover.PLAIN_STAGE_LIMIT``, then, if that does not prove, the re-optimised search (:func:`_search_reopt`) with
    the rest of the node limit and the better incumbent. Re-optimisation solves one LP per branch, so it pays when
    the plain search is long and the branches few; when the incumbent is far above the optimum the branches are
    many and the plain search proves first. Measured on one thread on a 20-market arm at Q = 3 with the incumbent
    at, 20% above and twice the optimum, the plain stage proved in 0.01, 0.05 and 0.52 s, where re-optimisation
    alone took 0.74, 4.3 and 77 s; on three 40-market arms at Q = 2, started from the first MIP's design, the gated
    search proved in 2.8, 3.4 and 1.6 s, where the plain search alone took 2.9, 3.8 and 2.1 s. The children's
    columns grow with the arm: 16.6 million on a 40-geo Q = 3 arm, where the plain stage spent 273 s and
    proved nothing, so the plain stage stops at ``cover.PLAIN_STAGE_LIMIT``. Returns a
    :class:`.cover.CoverSearch` whose ``stage`` says which stage ended it. Both stages report to ``progress`` and
    prune against the ``gap`` target. ``verbose`` goes to the re-optimised search."""
    keep = np.asarray(keep, dtype=np.int64)
    budget = min(_reopt_budget(pool, keep, cap=int(node_limit)), int(node_limit), int(cover.PLAIN_STAGE_LIMIT))
    best, rows, nodes = float(best_up), np.zeros(0, np.int64), 0
    if budget > 0:
        first = cover.search(pool, root, keep, k, Q, best, budget, progress=progress, rel_gap=gap[0], abs_gap=gap[1])
        if first.status == "proved" or budget >= node_limit:
            return replace(first, stage="plain")
        nodes = first.nodes
        if first.rows.size and first.upper < best:
            best, rows = first.upper, first.rows
    rest = _search_reopt(pool, root, keep, k, Q, best, max(int(node_limit) - nodes, 0), progress=progress, gap=gap,
                         verbose=verbose)
    if rest.rows.size:
        rows = rest.rows
    return cover.CoverSearch(rest.status, rows, rest.upper, rest.lower, nodes + rest.nodes, stage="reoptimised")


def _incumbent(pool: ColumnPool, designs) -> Tuple[Optional[Fraction], Optional[np.ndarray]]:
    """The design of least rigorous upper bound among ``designs`` (arrays of pool rows), its bound the sum of its
    groups' cost_up in rationals: ``(upper, rows)``. Empty designs are skipped and a tie keeps the earlier;
    ``(None, None)`` when every design is empty."""
    best_z, best_rows = None, None
    for rows in designs:
        if len(rows) == 0:
            continue
        z = sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))
        if best_z is None or z < best_z:
            best_z, best_rows = z, rows
    return best_z, best_rows


def _start_rows(start: Sequence[dict], idx: np.ndarray, max_size: int, k: int) -> np.ndarray:
    """The pool rows of a start design, or raise: every group of 2 to ``2 * max_size`` markets of the arm ``idx``,
    every market in exactly one group, at least ``k`` groups."""
    pos = {int(u): p for p, u in enumerate(idx)}
    n = idx.size
    rows, seen = [], []
    for g in start:
        members = [int(u) for u in np.asarray(g["members"]).ravel()]
        unknown = sorted(set(members) - set(pos))
        if unknown:
            raise MlsynthConfigError(f"The start design names market(s) {unknown} that are not in the arm.")
        if not 2 <= len(members) <= 2 * max_size:
            raise MlsynthConfigError(
                f"A start group of {len(members)} markets is not a pair of halves of at most {max_size} each.")
        seen += members
        rows.append(column_index(tuple(sorted(pos[u] for u in members)), n))
    if sorted(seen) != sorted(pos):
        raise MlsynthConfigError("The start design does not cover every market of the arm exactly once.")
    if len(rows) < k:
        raise MlsynthConfigError(f"The start design has {len(rows)} pairs, fewer than the {k} min_pairs asks for.")
    return np.asarray(rows, dtype=np.int64)


def _search_window(pool: ColumnPool, root: RootLP, keep, k: int, Q: int, best_up: float, node_limit: int,
                   progress=None, gap=(0.0, 0.0), *, verbose: bool = False) -> "cover.CoverSearch":
    """The best design over the first window, the groups ``keep`` that the first MIP would hold (the groups of least
    reduced cost and the seed partition), by the gated search (:func:`_search_gated`), cheaper than ``best_up``: its
    rows when it finds one, none when it proves the window holds nothing cheaper. Measured against HiGHS on the same
    window, single-threaded, it found the same designs: 3.4 s against 11.6 s on a 50-geo Q = 2 seasonal arm, 0.43 s
    against 5.8 s at 40 geos, and under 0.01 s against 4.1 and 7.1 s on 36- and 40-geo Q = 3 arms, where it proved
    from the quick search's design that the window held nothing cheaper. ``verbose`` goes to the gated search."""
    return _search_gated(pool, root, keep, k, Q, best_up, node_limit, progress=progress, gap=gap, verbose=verbose)


def _ran_out(cert: dict, node_limit: int, work_limit: Optional[int]) -> str:
    """Which of the certificate's limits ended its rounds, and how, for its warning. When the rounds ended because
    no further one was predicted to fit what was left of a limit (``cert["unfit"]``, :func:`_certify`), that limit is
    named; else a round was stopped, by the work limit when the rounds reached it and by the node limit
    otherwise."""
    names = {"nodes": f"certify_node_limit ({int(node_limit):,} nodes)",
             "work": None if work_limit is None else f"certify_work_limit ({int(work_limit):,} group visits)"}
    if cert["unfit"] is not None:
        return f"{names[cert['unfit']]} left too little for a further round"
    which = "work" if work_limit is not None and cert["work"] >= work_limit else "nodes"
    return f"{names[which]} ran out"


#: The gate's decisions for the group-count split (:func:`_count_plan`), and ``"off"`` when it was not asked for.
COUNT_SPLIT_DECISIONS = ("off", "no_effect", "no_gain", "k_side", "both")


def _count_sizes(n: int, Q: int, k: int) -> Tuple[int, int]:
    """The sizes a group of a design of exactly ``k`` groups can have, as ``(lo, hi)``: from
    :math:`\\max(2, n - 2Q(k - 1))` to :math:`\\min(2Q, n - 2(k - 1))` markets.

    A design of k groups covers the n markets, so with one group of m markets the other k - 1 cover n - m, each with
    2 to 2Q of them: :math:`2(k - 1) \\le n - m \\le 2Q(k - 1)`. Every m in the range occurs (the other k - 1 sizes
    are then any of 2 to 2Q with the right sum, which exists since the sum lies between the least and the most they
    can hold), so the range is exact; ``test_pangeo_count_split.py`` checks it against every composition of n into
    k parts up to 26 markets. At 90 markets and Q = 2, k = 23 and the range is 2 to 4: a design of 23 groups is 22
    groups of four and a pair, or 21 and two triples, and every group is admissible. At 32 markets it is 4 to 4:
    every group of a design of 8 groups is a group of four."""
    return max(2, n - 2 * Q * (k - 1)), min(2 * Q, n - 2 * (k - 1))


def _count_plan(pool: ColumnPool, root: RootLP, keep: np.ndarray, k: int, Q: int, cut: Fraction, pair=None):
    """The gate of the group-count split: ``(decision, keep_k, base)``, where ``keep_k`` are the survivors ``keep``
    a design of exactly ``k`` groups can use (:func:`_count_sizes`) and ``base`` is the root's bound on a design of
    at least k + 1 groups, :math:`L + \\sigma` rounded down (None when not needed). Every quantity is the root LP's;
    the gate solves nothing. With ``pair`` (a :class:`.oddset.CutRoot`), L and sigma are the pair's: the bound on
    k + 1 or more groups is a bound and the count dual of one LP, since the argument below adds sigma to the very
    bound it was formed with; the primal the gate reads stays the root LP's.

    - ``"no_effect"``: every survivor fits a design of k groups, so the k side is the proof's own tree and the
      split could only add the other side. When the range runs from 2 to 2Q, every size a group can have, the gate
      decides this from the range alone, without reading a survivor: at 90 markets and Q = 2, k = 23 and the range
      is 2 to 4. The proof runs unsplit.
    - ``"k_side"``: no design of at least k + 1 groups lies below the cutoff ``cut``, because k + 1 groups need
      more markets than the arm has (each holds at least two, so k + 1 > n // 2), or because
      :math:`L + \\sigma > U` (below). The k side's tree alone is the
      proof. This costs nothing the proof did not: it is the proof's tree over fewer groups.
    - ``"no_gain"``: the k + 1 side is open at the root's duals, and the root LP's optimum lies in the k side (no
      weight on a group outside it), so the k side starts from the root's own bound and the k + 1 side would need
      an LP or a tree of its own. The proof runs unsplit.
    - ``"both"``: the k + 1 side is open and the root LP puts weight on groups outside the k side, so the k side's
      relaxation is above the root's. Both sides run (:func:`_split_search`), the k + 1 side bounded by its own LP.

    The k + 1 side's bound at the root's duals: a design x of g >= k + 1 groups costs
    :math:`\\sum_i \\pi_i + \\sigma g + \\sum_{G \\in x} \\bar c_G \\ge L + \\sigma (g - k) \\ge L + \\sigma`, by the
    path budget's argument (:mod:`.vtree`) with :math:`\\sigma \\ge 0`: a lower bound at any multipliers of the
    right signs (Neumaier and Shcherbina, Math. Program. A 99 (2004) 283-296, section 3, eqs. (2)-(5), pp. 286-287,
    with the bounds :math:`0 \\le x \\le 1` the variable bounds there). With the root's :math:`\\pi` held, no other
    :math:`\\sigma' \\ge 0` does better once the root LP gives k + 1 or more groups a reduced cost of zero, as an
    optimum's support at the cardinality row's bind does: the bound in :math:`\\sigma'` is concave with slope
    :math:`k + 1 - |\\{G : \\bar c_G < \\sigma' - \\sigma\\}|`, positive below :math:`\\sigma` and at most zero
    above it.

    The gate decides cost, not correctness: every decision searches every design below the cutoff."""
    n = int(pool.unit_indices.size)
    keep = np.asarray(keep, dtype=np.int64)
    lo, hi = _count_sizes(n, Q, k)
    if lo <= 2 and hi >= 2 * Q:                         # every size a group can have: no survivor to read
        return "no_effect", keep, None
    size = (pool.members[keep] >= 0).sum(axis=1)
    inside = (size >= lo) & (size <= hi)
    if inside.all():
        return "no_effect", keep, None
    keep_k = keep[inside]
    duals = root if pair is None else pair
    base = _down(Fraction(duals.bound) + Fraction(float(max(duals.sigma, 0.0))))
    if k + 1 > n // 2 or Fraction(base) > cut:
        return "k_side", keep_k, base
    mass = 0.0
    if root.primal_members is not None and root.primal_x is not None:
        ps = (np.asarray(root.primal_members) >= 0).sum(axis=1)
        mass = float(np.asarray(root.primal_x)[(ps < lo) | (ps > hi)].sum())
    if not mass > PRIMAL_TOL:
        return "no_gain", keep, base
    return "both", keep_k, base


#: The elastic count row's price in :func:`_tail_lp` is the cutoff times two to this power (:func:`_slack_price`).
SLACK_PRICE_EXP = 6
#: The cutoffs :func:`_slack_price` scales: past this one the price would leave the doubles.
_PRICE_TOP = Fraction(2) ** (1023 - SLACK_PRICE_EXP)


def _slack_price(cut) -> float:
    """The price M of :func:`_tail_lp`'s slack: :math:`2^6 |U|` for the cutoff U, and 1 when U is zero, below the
    doubles or so large that the product would leave them. The bound holds at any price; the price decides only
    whether the bound reaches the cutoff when no fractional cover has k + 1 groups (:func:`_tail_lp`)."""
    a = abs(Fraction(cut))
    if not 0 < a < _PRICE_TOP:
        return 1.0
    m = math.ldexp(float(a), SLACK_PRICE_EXP)
    return m if m > 0.0 else 1.0                        # a cutoff below the doubles rounds to zero


def _tail_lp(pool: ColumnPool, cols: np.ndarray, k: int, cut, *, verbose: bool = False):
    r"""The k + 1 side's LP over the groups ``cols`` with an elastic count row, and its rigorous Lagrangian bound
    over ``cols`` (:func:`_bound_from`, restricted to them), valid for every design of at least k + 1 groups by
    ``cols``. Returns ``(bound, reduced_costs)``, the bound a rational and the reduced costs a :class:`_Rows` over
    ``cols``; None when the LP has no optimum, as when no fractional exact cover by ``cols`` exists (a market in
    none of them, among other cases): then no design of any count uses only ``cols``.

    The LP: min :math:`c^\top x + M s` with every market covered once, :math:`\sum x + s \ge k + 1`,
    :math:`0 \le x \le 1` and :math:`0 \le s \le k + 1`, M from :func:`_slack_price`. With a slack, the LP has
    a point whenever the groups cover every market, so its duals exist where the plain LP (s fixed at 0) has none.
    The bound is taken at the duals :math:`(\pi, \sigma)` of the cover and count rows over the groups alone; any
    multipliers with :math:`\sigma \ge 0` give a lower bound on every design that satisfies the rows (Neumaier and
    Shcherbina, Math. Program. A 99 (2004) 283-296, section 3, eqs. (2)-(5), pp. 286-287, with the bounds
    :math:`0 \le x \le 1` the variable bounds there). At the optimum, :math:`\sigma \le M` by the slack's reduced
    cost, and the bound is the elastic LP's value, :math:`c^\top x^* + M s^*`.

    Where a fractional cover of k + 1 groups exists and its count row's dual is below M, :math:`s^* = 0` and the
    bound is the plain LP's (checked against it in ``test_pangeo_count_split.py``). Where none exists,
    :math:`s^* > 0` and the multipliers are a certificate of infeasibility in the sense of Neumaier and Shcherbina,
    section 4, eqs. (12)-(14), pp. 289-290, scaled by M: with costs at least zero the bound is at least
    :math:`M s^*`, past the cutoff U once :math:`s^* > 2^{-6}`. The plain LP had no point on three arms measured,
    each with every market covered: the test file's NOLP panel (20 markets, Q = 2, 154 groups of four and 4 of
    three), the 32-market GeoLift window 6 at Q = 2 (521 and 7) and a 24-market stratum of the 52-market seasonal
    arm at Q = 3 (537 of six, 43 of five, 4 of four). There the plain LP failed twice (:func:`_linprog` retries
    with presolve off) and the side went to its tree at the root's duals (113 nodes on the GeoLift window, 70 more
    than the unsplit proof on the stratum); the elastic LP closes all three in one solve each, with :math:`s^*` =
    0.625, 0.25 and 0.16 and bounds 41, 17 and 11.5 times their cutoffs.

    The LP runs on the library's simplex (:class:`~mlsynth.utils.solvers.cover_simplex.CoverLP`, named
    ``tail LP``): the groups, then the slack as a column of no market, in the count row alone, with bound k + 1,
    solved once from the slack basis by the dual iteration. It returns its own optimal vertex; the bound is the
    LP's value at any of them, since :math:`\sigma \le M` at each. On the 39 arms of an 84-arm set whose proof
    reaches this LP (24 to 32 markets, Q = 2 and 3, 42 to 142 dual iterations each), single-threaded, it took
    72.2 ms in all against 257.7 ms for the ``scipy`` call on the same programs (0.28), faster on every one, the
    bounds equal to 1.4e-10 of their size; the whole solves returned the same designs at the same costs in 14.35 s
    against 14.55 s (0.987). The engine's LP at the root holds other columns, so the tail starts from nothing: a
    start from the root's basis is not built, the tail being about 1 ms of a solve of 18 ms or more.

    ``verbose`` (False by default, when nothing is emitted) logs one line an iteration of the LP through the
    engine's logger, at INFO. A ``verbose`` that is not a bool raises
    :class:`~mlsynth.exceptions.MlsynthConfigError`."""
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be True or False; got {verbose!r}.")
    n = int(pool.unit_indices.size)
    units = np.arange(n)
    cols = np.asarray(cols, dtype=np.int64)
    rows = pool.members[cols]
    cost = np.append(pool.cost[cols], _slack_price(cut))
    scale = mip._cost_scale(cost)
    lp = CoverLP(n, k + 1.0, int(rows.shape[1]), verbose=bool(verbose), name="tail LP")
    lp.add_columns(rows, cost[:-1] * scale)
    lp.add_columns(np.full((1, rows.shape[1]), -1, dtype=np.int64), cost[-1:] * scale, upper=[k + 1.0])
    got = lp.solve()
    if got.status != "optimal":
        return None
    pi, sigma = got.pi / scale, float(got.sigma) / scale
    duals, L = _bound_from(pool, cols, units, k + 1, [], pi, sigma, np.zeros(0), restrict=True)
    return L, duals.reduced_costs


def _split_search(pool: ColumnPool, root: RootLP, k: int, limit: int, z_up: Fraction, rows: Sequence[int], plan,
                  progress, gap, work_limit: Optional[int], threads: Optional[int], pair=None, *,
                  keep: np.ndarray, verbose: bool = False) -> dict:
    """The proof over the two sides of the group-count split, ``plan`` from :func:`_count_plan` (``"k_side"`` or
    ``"both"``): the k side's tree, then, for ``"both"``, the k + 1 side's, with what the k side left of ``limit``
    nodes and ``work_limit`` group visits and from the incumbent the k side ends with.

    Why the split is exact. Every design has at least k groups, so its count is k or at least k + 1, and the two
    sides partition the designs, for any integer k. Vanderbeck (Oper. Res. 48 (2000) 111-128, section 2, p. 117,
    eq. (14)) branches on this disjunction, :math:`\\sum_{q \\in \\hat Q} \\lambda_q \\le \\lfloor \\alpha \\rfloor` or
    :math:`\\ge \\lceil \\alpha \\rceil`, for a subset :math:`\\hat Q` of the columns whose LP weight :math:`\\alpha`
    is fractional. Here :math:`\\hat Q` is every group and the disjunction is taken at
    :math:`\\lfloor \\alpha \\rfloor = k` whatever the root LP's count, which is fractional only on ``"both"``. The k
    side searches the survivors of the sizes a design of k groups can hold (:func:`_count_sizes`) with the root's
    bound and budget, valid for every design of at least k groups (:func:`.vtree.search`, ``budget``), so it sees
    every design of exactly k groups below the cutoff (and may return one of more groups, which is a design all the
    same). The k + 1 side searches the survivors at the root's bound for designs of at least k + 1 groups,
    :math:`L + \\sigma` (:func:`_count_plan`), with at least k + 1 groups, first bounded by its own LP
    (:func:`_tail_lp`): every design of at least k + 1 groups below the cutoff uses only those survivors, so the
    LP's Lagrangian bound holds for each of them, and a bound past the cutoff closes the side; otherwise the tree
    runs over the survivors the LP's reduced costs leave, with the LP's bound and reduced costs as its budget. The
    LP's count row is elastic, so the LP has a point wherever a fractional exact cover by the survivors exists, and
    where no such cover has k + 1 groups its bound passes the cutoff. When it has no point, the tree runs at the
    root's duals.

    Why the k side is stronger. Its problem is the proof's with the groups no design of k groups can hold removed,
    so every node's Lagrangian bound is taken over fewer columns: at the same multipliers, a minimum over a subset
    of the columns, never lower. Where the root LP's optimum puts weight on such a group, the k side's LP value is
    above the root's. The analogous statement in Vanderbeck's generic scheme (Math. Program. 130 (2011) 249-294,
    Observation 9, p. 280) is that a branching constraint enforced in the subproblem gives a Lagrangian dual bound
    at least that of the same constraint dualized in the master; here the constraint, a group's size, is enforced
    by removing the groups that break it. Measured single-threaded on the four 32-market GeoLift windows at Q = 2,
    where the k side holds groups of four only, the split's proof placed 305, 22, 15 and 149 nodes where the
    unsplit proof placed 440,373, 387, 252 and 64,569 (windows 4, 5, 6 and 15).

    Returns the dict of :func:`_search_from` with ``count_split`` (the decision), ``count_split_k_nodes``,
    ``count_split_tail`` (how the k + 1 side closed: ``"none"`` with no such design below the cutoff at the root's
    duals, :math:`L + \\sigma` past the cutoff the k side ends with, ``"lp"`` by its LP's bound, ``"searched"`` by
    its tree, ``"lp_failed"`` by its tree at the root's duals when its LP returned no optimum, which it does when no
    fractional exact cover by its survivors exists, ``"not_run"`` when the k side stopped at a limit),
    ``count_split_tail_nodes``,
    ``count_split_tail_bound`` (the LP's bound, rounded down, or None) and ``count_split_lp_seconds``.

    ``pair`` (a :class:`.oddset.CutRoot`, None for the root) gives both sides' path budget and the k + 1 side's
    root bound; ``keep`` (the proof's survivors) bounds the k + 1 side's survivors, which are a subset of them: the
    k side's incumbent only lowers the cutoff, and the base is at least the bound. ``verbose`` goes to the
    k + 1 side's LP (:func:`_tail_lp`)."""
    t = time.perf_counter()
    decision, keep_k, base = plan
    duals = root if pair is None else pair
    rc = duals.reduced_costs
    res = vtree.search(pool, root, keep_k, k, _up(z_up), limit, progress=progress, rel_gap=gap[0], abs_gap=gap[1],
                       work_limit=work_limit, threads=threads, budget=(rc, duals.bound))
    best_up, best = Fraction(z_up), np.asarray(rows, dtype=np.int64)
    if res.rows.size:
        best = np.asarray(res.rows, dtype=np.int64)
        best_up = sum((Fraction(float(pool.cost_up[j])) for j in best), Fraction(0))
    nodes, work, status, lower = int(res.nodes), int(res.work), res.status, float(res.lower)
    out = dict(count_split=decision, count_split_k_nodes=nodes, count_split_tail="none", count_split_tail_nodes=0,
               count_split_tail_bound=None, count_split_lp_seconds=0.0)
    if status != "proved":
        out["count_split_tail"] = "not_run"
    elif decision == "both":
        cut = _cutoff(best_up, gap)                 # the k side's incumbent can have lowered it under L + sigma
        keep_t = keep[np.asarray(rc[keep]) <= _up(cut - Fraction(base))]
        tail_rc, tail_base = rc, base
        if Fraction(base) <= cut:
            tl = time.perf_counter()
            lp = _tail_lp(pool, keep_t, k, cut, verbose=verbose)
            out["count_split_lp_seconds"] = time.perf_counter() - tl
            if lp is None:
                out["count_split_tail"] = "lp_failed"
            else:
                bound, tail_rc = lp
                out["count_split_tail_bound"] = _down(bound)
                if bound > cut:
                    out["count_split_tail"] = "lp"
                    keep_t = keep_t[:0]
                else:
                    tail_base = _down(bound)
                    keep_t = keep_t[np.asarray(tail_rc[keep_t]) <= _up(cut - bound)]
                    out["count_split_tail"] = "searched"
                    tail_rc = np.asarray(tail_rc)
            if keep_t.size:
                wl = None if work_limit is None else max(int(work_limit) - work, 0)
                tres = vtree.search(pool, root, keep_t, k + 1, _up(best_up), max(int(limit) - nodes, 0),
                                    progress=progress, rel_gap=gap[0], abs_gap=gap[1], work_limit=wl,
                                    threads=threads, budget=(tail_rc, tail_base))
                out["count_split_tail_nodes"] = int(tres.nodes)
                nodes += int(tres.nodes)
                work += int(tres.work)
                lower = min(lower, float(tres.lower))
                status = tres.status
                if tres.rows.size:
                    best = np.asarray(tres.rows, dtype=np.int64)
    out.update(search=status, rows=best, lower=lower, nodes=nodes, work=work, kept=int(keep_k.size),
               stage=res.stage, seconds=time.perf_counter() - t)
    return out


def _search_from(pool: ColumnPool, root: RootLP, k: int, Q: int, node_limit: int, z_up: Fraction,
                 rows: Sequence[int], progress=None, gap=(0.0, 0.0), work_limit: Optional[int] = None,
                 threads: Optional[int] = None, count_split: bool = False, cut=None,
                 verbose: bool = False) -> dict:
    """The proof over the groups a design's upper bound z_up cannot exclude, with that design as the incumbent: the
    volume-bound tree (:func:`.vtree.search`, at most ``node_limit`` and ``cover.VOLUME_NODE_LIMIT`` nodes), which
    bounds every node by its own problem where the gated search (:func:`_search_gated`) bounds every node by the
    root's duals, and at most ``work_limit`` group visits (None for no limit; :func:`.vtree.search` counts them and
    the result reports them as ``work``). The design is returned as the best when the tree finds none cheaper. The
    tree reports to ``progress``. ``threads`` runs it as deterministic rounds on that many threads (None, the serial
    tree; :func:`.vtree.search`). Measured from the optimum on seasonal arms, single-threaded, against the gated search: 17.5 s
    against 573 s at 40 geos and Q = 3, 0.71 s against 12.6 s at 50 geos and Q = 2, 0.25 s against 2.9 s at 36 geos
    and Q = 3.

    ``count_split`` (False by default here) splits the proof at its root by the group count, exactly k groups
    against at least k + 1, where the gate (:func:`_count_plan`) finds that the split can pay, and runs the two
    sides (:func:`_split_search`); elsewhere the proof runs unsplit. The result then also reports the gate's
    decision as ``count_split`` (``"off"`` when not asked for) and, after a split, the counts of
    :func:`_split_search`.

    ``cut`` (a :class:`.oddset.CutRoot` whose scope holds every design below ``z_up``; None for the root alone)
    keeps the groups both the root's pair and the cut pair admit (its ``filter`` at the root's bound), budgets the
    tree's paths with the cut pair, which is a bound and the reduced costs of one LP, and bases the count split's
    k + 1 side on the cut LP's bound and sigma. The tree's volume start reads the root's duals.

    ``verbose`` goes to the count split's LP (:func:`_split_search`), which logs its iterations."""
    t = time.perf_counter()
    work_limit = vtree.check_work_limit("work_limit", work_limit)
    cutoff = _cutoff(z_up, gap)
    pair = root if cut is None else cut
    keep = np.flatnonzero((root.reduced_costs if cut is None else cut.filter) <= _up(cutoff - Fraction(root.bound)))
    limit = min(int(node_limit), int(cover.VOLUME_NODE_LIMIT))
    plan = _count_plan(pool, root, keep, k, Q, cutoff, pair=cut) if count_split else ("off", keep, None)
    if plan[0] in ("k_side", "both"):
        return _split_search(pool, root, k, limit, z_up, rows, plan, progress, gap, work_limit, threads, pair=cut,
                             keep=keep, verbose=verbose)
    res = vtree.search(pool, root, keep, k, _up(z_up), limit,
                       progress=progress, rel_gap=gap[0], abs_gap=gap[1], work_limit=work_limit, threads=threads,
                       budget=(pair.reduced_costs, pair.bound))
    found = res.rows if res.rows.size else np.asarray(rows, dtype=np.int64)
    return dict(search=res.status, rows=found, lower=res.lower, nodes=res.nodes, work=int(res.work), kept=keep.size,
                stage=res.stage, seconds=time.perf_counter() - t, count_split=plan[0])


def _fit_exponent(hist: Sequence[Tuple[float, Tuple[int, int]]], lefts: Tuple[int, Optional[int]],
                  target: float) -> Tuple[Optional[float], Optional[str]]:
    """The exponent e of the next certify round's cutoff :math:`L (1 + s)^e`, sized from the two rounds before it.

    ``hist`` holds the finished rounds in order, each ``(e, (nodes, group visits))``; ``lefts`` what is left of the
    node budget and of the work budget (None for no work limit); ``target`` the exponent of the round the schedule
    would run next (a whole step, or the incumbent's cutoff when that is nearer). A round stopped by its budget
    certifies nothing (:func:`_certify`), so the round is sized to finish. For each budget with a limit whose use
    grew over the last two rounds, from :math:`a` at :math:`e_0` to :math:`b` at :math:`e_1`, the use at e is
    predicted by the exponential through the two, :math:`b\\,(b/a)^{(e - e_1)/(e_1 - e_0)}` (a prediction past
    the range of a double counts as past every budget).

    - With fewer than two finished rounds, or when every such budget is predicted to fit ``target`` (use at most
      what is left), the result is ``(target, None)``.
    - When less is left of a budget than its last count b, no round can finish (a round restarts the tree, so it
      costs at least the round below it, whatever it finds), and the result is ``(None, budget)``.
    - Otherwise each budget predicted not to fit gives the exponent at which it is predicted to use the share
      :math:`\\phi` (``cover.CERTIFY_FIT``) of what is left of it,
      :math:`e_1 + (e_1 - e_0) \\ln(\\phi\\,\\mathrm{left}/b) / \\ln(b/a)`, and the result is the lowest of them
      with the budget that gave it (``"nodes"`` or ``"work"``). It lies strictly between :math:`e_1` and ``target``.
    - Unless a budget's share is at most its last count, so that it has no such exponent above :math:`e_1`: the
      result is then ``(target, None)``, the whole step tried with what is left.

    The prediction is of a round that finds no design. A round whose cutoff is above the optimum finds it and
    ends once every design below it is excluded, which costs about what a round at the optimum's own cutoff
    would: less than predicted, and within the budget whenever the optimum is below the budget's critical cutoff.
    A fitted round finishes the same way when the optimum is below its cutoff, so the fitted round gives up a
    proof only when the optimum lies between its cutoff and the critical one, :math:`\\ln(1/\\phi)/\\ln(b/a)`
    whole steps apart; and where no cutoff fits the share, the whole step is the only round that can find it. On
    the 40-geo seasonal arm with 20,000 nodes the seventeenth step was predicted at 7,394 nodes with 5,870 left,
    found the optimum and proved it with 5,196.

    The prediction is exact where the use grows by a fixed ratio a step, and a whole step is then taken exactly
    when it fits. Elsewhere it can miss either way: a round predicted to fit can be stopped, and a whole step
    predicted not to fit might have fitted. The cutoff sought is the critical cost of a budget in Helmert,
    Lattimore, Lelis, Orseau and Sturtevant (Iterative Budgeted Exponential Search, IJCAI 2019; arXiv:1907.13062v1,
    Section 3, p. 3): the least limit a depth-first search does not finish within the budget. They find it by an
    exponential then a binary search over searches stopped at the budget (their Algorithm 2, p. 5), which assumes
    no law of growth and costs several stopped searches; the fit here reads it off two finished rounds and costs
    none."""
    if len(hist) < 2:
        return target, None
    (e0, used0), (e1, used1) = hist[-2:]
    span = e1 - e0
    fit, binding, whole = None, None, False
    for name, a, b, left in zip(("nodes", "work"), used0, used1, lefts):
        if left is None or not b > a > 0:
            continue
        try:
            need = b * (b / a) ** ((target - e1) / span)
        except OverflowError:                        # a steep ratio over a short span: past every budget
            need = math.inf
        if need <= left:
            continue
        if left < b:
            return None, name
        room = cover.CERTIFY_FIT * left
        if room <= b:
            whole = True
            continue
        e = e1 + span * math.log(room / b) / math.log(b / a)
        if fit is None or e < fit:
            fit, binding = e, name
    return (target, None) if whole or fit is None else (fit, binding)


def _short_of(hist: Sequence[Tuple[float, Tuple[int, int]]], lefts: Tuple[int, Optional[int]],
              e: float) -> Optional[str]:
    """The first budget of ``lefts`` (``"nodes"`` or ``"work"``) that a round at the exponent ``e`` is predicted to
    pass, by :func:`_fit_exponent`'s exponential through the last two rounds; None when it is predicted to fit both,
    or when fewer than two rounds or no growth leave nothing to predict from."""
    if len(hist) < 2:
        return None
    (e0, used0), (e1, used1) = hist[-2:]
    for name, a, b, left in zip(("nodes", "work"), used0, used1, lefts):
        if left is not None and b > a > 0 and math.log(b) + math.log(b / a) * (e - e1) / (e1 - e0) > math.log(left):
            return name
    return None


def _stretched(hist: Sequence[Tuple[float, Tuple[int, int]]], lefts: Tuple[int, Optional[int]], i: int) -> int:
    """The whole step of the next certify round: the last one predicted to cost at most ``cover.CERTIFY_GROWTH``
    times the round before it, and never less than ``i``, the first whole step above the last cutoff.

    ``hist`` and ``lefts`` are :func:`_fit_exponent`'s. A round restarts the tree, so a schedule of rounds pays for
    every round below the last. When each costs at least :math:`g` times the one before, those below cost at most
    :math:`\\sum_{j \\ge 1} g^{-j} = 1 / (g - 1)` of the last in all (the geometric series), where whole steps whose
    cost grows by a ratio :math:`r < g` pay :math:`1 / (r - 1)`. The cost is the round's group visits, which track its
    time, or its nodes where no visits grew; from :math:`a` at :math:`e_0` to :math:`b` at :math:`e_1` it is
    predicted by the exponential through the two, so the last step within the growth is
    :math:`\\lfloor e_1 + (e_1 - e_0) \\ln g / \\ln(b / a) \\rfloor`. Helmert, Lattimore, Lelis, Orseau and
    Sturtevant (IJCAI 2019; arXiv:1907.13062v1, Section 3, p. 3) bound the same overhead by budgets growing
    geometrically; here the budget's cutoff is read off two finished rounds.

    The result is ``i`` with fewer than two rounds, when no count grew, and when the share ``cover.CERTIFY_FIT`` of
    what is left of a budget is at most what the last round used of it: no round dearer than the last is then sized
    to finish, and :func:`_fit_exponent` decides whether the next whole step runs."""
    g = cover.CERTIFY_GROWTH
    if isinstance(g, bool) or not isinstance(g, (int, float)) or not 1.0 <= g < math.inf:
        raise MlsynthConfigError(f"cover.CERTIFY_GROWTH must be finite and at least 1; got {g!r}.")
    if len(hist) < 2:
        return i
    (e0, used0), (e1, used1) = hist[-2:]
    if any(left is not None and cover.CERTIFY_FIT * left <= b for left, b in zip(lefts, used1)):
        return i
    for a, b in zip(used0[::-1], used1[::-1]):
        if b > a > 0:
            return max(i, math.floor(e1 + (e1 - e0) * math.log(g) / math.log(b / a) + 1e-9))
    return i


def _last_exponent(hist: Sequence[Tuple[float, Tuple[int, int]]], lefts: Tuple[int, Optional[int]], target: float,
                   full: Optional[Tuple[int, Optional[int]]] = None, after: float = 1.0) -> Optional[float]:
    """The exponent of the round run in place of the whole step ``target`` when no round is predicted to follow that
    step, or None when the step runs.

    ``hist`` and ``lefts`` are :func:`_fit_exponent`'s (the finished rounds, and what the rounds may use of the node
    and work budgets). ``after`` is how far above ``target``, in steps, the next round's cutoff would be: one whole
    step, or the distance to the incumbent's cutoff when that is nearer. ``full`` is what the step and that round
    may use together: ``lefts`` (the default), or all that is left when the round is the incumbent's, which takes
    the share kept for the closing search too.

    A round restarts the tree. A whole step that finishes with too little left for any round above it therefore
    ends the rounds at its cutoff and leaves the rest of the budget to no round, where one round with the same
    budget reaches a higher cutoff. For a budget whose use grew over the last two rounds, from :math:`a` at
    :math:`e_0` to :math:`b` at :math:`e_1`, write :math:`r = \\ln(b/a)/(e_1 - e_0)` for its growth a step,
    :math:`N = b\\,e^{r(\\mathrm{target} - e_1)}` for the step's predicted use and :math:`\\phi` for the share
    ``cover.CERTIFY_FIT``. The round is sized when all three hold:

    - every such budget has :math:`N < \\phi\\,\\mathrm{left}`: the step is within the share, so a cutoff above
      it fits the share;
    - and one of them has both :math:`N (1 + e^{r\\,\\mathrm{after}}) > \\mathrm{full}`, so the step and the
      round after it are together past what the two may use, and
    - :math:`\\phi\\,(\\mathrm{left} - N) \\le N`, so the share of what the step would leave holds no cutoff
      above it (:func:`_fit_exponent` fits none there).

    The result is the lowest, over those budgets, of the exponent predicted to use the share,
    :math:`e_1 + \\ln(\\phi\\,\\mathrm{left}/b)/r`. The third condition is :math:`N \\ge
    \\phi\\,\\mathrm{left}/(1 + \\phi)`, so the result is above ``target`` by at most
    :math:`\\ln(1 + \\phi)/r` steps (0.22 of a step at a growth of 15 a step and a share of 0.8); an exponent
    within 1e-9 of ``target`` is the step itself, and gives None.

    What it buys and costs, on the prediction: a design between the step's cutoff and the sized one is found and
    proved, where the step would have ended the rounds under it, and the bound proved is higher by the same
    distance where none is. No proof is lost: a round that proves a design above the sized cutoff costs at least
    what the tree with no design costs at that cutoff, :math:`\\phi\\,\\mathrm{left} \\ge` what the step
    would leave. A design at or under the step's cutoff is proved by either, and the sized round then costs more,
    since it searches under a looser cutoff until it finds the design. And the bound is no longer monotone in the
    budget: one that holds a round after the step runs the step, and can end up to :math:`\\ln(1 + \\phi)/r`
    of a step under a smaller one that sized its round.

    Measured: on the 120-market seasonal arm (random walk, seed 0, Q = 2, default limits) the whole steps finish
    the fifth at 8.730 with 9.0e10 visits left, 0.05 of a step under the optimum, and the scout and the closing
    search find nothing; the fifth round sized to the budget searches below 8.7467, finds the optimum 8.734493
    and proves it, with 1.146e11 visits against 1.298e11. On 60 and 70 market arms with the work limit set from a
    quarter to three times each arm's own need, no proof was lost and three were gained in 104 runs, and where
    both rules proved with different rounds the sized one cost 0 to 30% more visits.

    The share is checked here: a ``cover.CERTIFY_FIT`` that is not a number above 0 and below 1 raises
    :class:`~mlsynth.exceptions.MlsynthConfigError`."""
    phi = cover.CERTIFY_FIT
    if not isinstance(phi, (int, float)) or not 0.0 < phi < 1.0:
        raise MlsynthConfigError(f"cover.CERTIFY_FIT must be above 0 and below 1; got {phi!r}.")
    if len(hist) < 2:
        return None
    (e0, used0), (e1, used1) = hist[-2:]
    fit, ends = None, False
    for a, b, left, whole in zip(used0, used1, lefts, lefts if full is None else full):
        if left is None or not 0 < a < b:            # no limit, or no growth to predict from
            continue
        room = phi * left
        if room <= b:
            return None                              # no cutoff above the last round's fits the share
        rate = math.log(b / a) / (e1 - e0)
        e = e1 + math.log(room / b) / rate
        fit = e if fit is None else min(fit, e)
        need = math.log(b) + rate * (target - e1)    # the log of the step's predicted use
        z = rate * max(after, 0.0)
        if (need + z + math.log1p(math.exp(-z)) > math.log(whole)
                and need + math.log1p(phi) >= math.log(room)):
            ends = True
    return fit if ends and fit > target + 1e-9 else None


def _tail_exponent(hist: Sequence[Tuple[float, Tuple[int, int]]],
                   lefts: Tuple[int, Optional[int]]) -> Optional[float]:
    """The exponent of the one round run with all that is left when no round can finish, or None when one can.

    ``hist`` and ``lefts`` are :func:`_fit_exponent`'s (the finished rounds, and what is left of the node and work
    budgets). A round restarts the tree, so it costs at least the round below it: once less is left of a budget
    than the last round used of it, no round finishes, and :func:`_fit_exponent` ends the rounds with that budget
    unspent. What is left still pays for a search that looks for a design, and the result is the cutoff it takes.
    It is read from the first budget (the nodes, then the visits) that has a limit, grew over the last two rounds,
    from :math:`a` at :math:`e_0` to :math:`b` at :math:`e_1`, and has less than :math:`b` left:

    .. math:: e_1 + \\tau\\,\\frac{e_1 - e_0}{\\ln(b / a)},

    with :math:`\\tau` the reach, ``cover.CERTIFY_TAIL``: the exponent at which that budget's predicted use is
    :math:`e^\\tau` times its last, :math:`\\tau / \\ln g` of a step above the last round at a growth of :math:`g`
    a step. That budget is the one :func:`_fit_exponent` names when it ends the rounds. The result is None with
    fewer than two rounds, and when no budget is short in this way. A reach that is not a finite number above 0
    raises :class:`~mlsynth.exceptions.MlsynthConfigError`.

    The distance is counted in units of :math:`1 / \\ln g` of a step because what is left is counted against the
    tree. Write :math:`R < b` for what is left and :math:`x` for the round's distance above the last cutoff, in
    steps, so that :math:`b\\,g^x` is the use predicted there when no design is found: the round is stopped after
    the share :math:`R / (b\\,g^x)` of that, which depends on :math:`x` through :math:`x \\ln g` alone.

    The reach is measured, not derived. A model gives 1: suppose (i) the optimum is equally likely at every
    distance above the last cutoff, over the few steps in question, and (ii) a round whose cutoff is above the
    optimum returns a design only by meeting the optimum, after a share of its predicted use that is uniform on
    (0, 1). The round then holds the optimum with chance proportional to :math:`x` and meets it within :math:`R`
    with chance :math:`R / (b\\,g^x)`, a product proportional to :math:`x\\,g^{-x}`, largest at
    :math:`x = 1 / \\ln g`. On 18 simulated arms of 60, 70 and 80 markets at Q = 2, each at 11 work limits, with
    the stages before the rounds cut to nothing so that nothing is kept back, the round ran in 59 runs and
    returned a design in 22, 28, 35, 30 and 19 of them at reaches of 1, 1.5, 2, 2.5 and 3; the limits stopped it
    in every run at every reach. Up to a reach of 2 the design was the same in each of the 26 runs where two
    reaches returned one; the reaches of 2.5 and 3 returned a dearer design than the reach of 2 in 2 of 25 and 3
    of 14 runs where both returned one. Supposition (ii) is what fails. Among the rounds whose cutoff was above
    the optimum (42, 53 and 59 of the 59 at reaches of 1, 1.5 and 2) the share that returned a design did not
    fall as the cutoff rose (22 of 42, 28 of 53, 35 of 59): a higher cutoff admits designs other than the
    optimum, which 13 of the 35 returned at a reach of 2 were. Past 2 the share falls (30 and 19 of 59 at 2.5
    and 3). A step multiplied the use by 1.8 to 3.9 on these arms; at a larger growth (9 to 15 a step at 120
    markets) the reach is carried over from them, not measured.

    A design the round returns is under its cutoff, so it lies within :math:`\\tau / \\ln g` of a step of the
    cutoff last proved (0.8% above it at :math:`g = 12`, a reach of 2 and a step of 1%; on the arms above the gap
    certified with a design from the round was 0.01% to 2.7%).
    The round is not expected to finish, whatever it finds: a tree that holds the optimum excludes every design
    below the optimum, so it places at least the nodes of the round under it, and that is more than is left. The
    tree's counts are not exactly monotone in the cutoff, so :func:`_certify` treats a tail that does finish as
    any other round."""
    reach = cover.CERTIFY_TAIL
    if isinstance(reach, bool) or not isinstance(reach, (int, float)) or not 0.0 < reach < math.inf:
        raise MlsynthConfigError(f"cover.CERTIFY_TAIL must be finite and above 0; got {reach!r}.")
    if len(hist) < 2:
        return None
    (e0, used0), (e1, used1) = hist[-2:]
    for a, b, left in zip(used0, used1, lefts):
        if left is not None and b > a > 0 and left < b:
            return e1 + reach * (e1 - e0) / math.log(b / a)
    return None


def _predicted(hist: Sequence[Tuple[float, Tuple[int, int]]], e: float) -> str:
    """The nodes and visits a round at the exponent ``e`` is predicted to use, as the end of a log line: each count
    that grew over the last two rounds, by :func:`_fit_exponent`'s exponential through them (capped at
    :math:`e^{700}`, inside a double's range). Empty with fewer than two rounds, and when neither count grew."""
    if len(hist) < 2:
        return ""
    (e0, used0), (e1, used1) = hist[-2:]
    parts = ["%.4g %s" % (math.exp(min(math.log(b) + math.log(b / a) * (e - e1) / (e1 - e0), 700.0)), name)
             for name, a, b in zip(("nodes", "visits"), used0, used1) if 0 < a < b]
    return ", predicted " + " and ".join(parts) if parts else ""


def _certify(pool: ColumnPool, root: RootLP, k: int, Q: int, z_up: Fraction, rows: Sequence[int], node_limit: int,
             progress=None, gap=(0.0, 0.0), work_limit: Optional[int] = None,
             threads: Optional[int] = None, cut=None, searched: Optional[Fraction] = None, log=None) -> dict:
    """The iterative cutoff after a proof stopped by its cap: each round runs the volume-bound tree
    (:func:`.vtree.search`) below a cutoff :math:`U = L (1 + s)^e` (L the root bound, s ``cover.CERTIFY_STEP``),
    capped at the incumbent's upper bound ``z_up``, over the groups U cannot exclude (:math:`\\bar c \\le U - L`),
    each round with what the earlier ones left of ``node_limit`` nodes and of ``work_limit`` group visits (None for
    no work limit; :func:`.vtree.search`) (Lichau, Dupas and Francois, Ann. Oper. Res. 366 (2026), p. 1196, raise a
    cutoff the same way).

    The first two rounds are the whole steps e = 1 and e = 2. From the third on, the next round takes the last whole
    step predicted to cost at most ``cover.CERTIFY_GROWTH`` times the round before it (:func:`_stretched`), or the
    incumbent's cutoff when that is nearer, when the two rounds before it predict that it fits what is left of both
    budgets; otherwise the round searches below the fitted cutoff between the last one proved and that step
    (:func:`_fit_exponent`), or, when the fitted cutoff lies below the first whole step above the last one proved,
    takes that step if it fits; and, when no cutoff fits the share of what is left, tries that step all the same.
    The whole steps go on from the cutoff proved, and when less is left of a budget than the last round used, no
    round is sized: a round restarts the tree, so none can finish.

    One more round then runs with all that is left of both limits, the tail, when nothing is kept back (below). It
    is there for a design: it searches below the cutoff :math:`\\tau / \\ln g` of a step above the last round's at
    a growth of :math:`g` a step, where the two rounds before predict :math:`e^\\tau` times the last round's use,
    with :math:`\\tau` the reach ``cover.CERTIFY_TAIL`` (:func:`_tail_exponent`, which gives the measurement the
    reach is chosen by). It is counted with the rounds and not with the fitted ones, and ``unfit`` names the
    budget. Stopped, as it is expected to be, it keeps any design it found and leaves the bound; a tail that
    finishes is a round like the others. It does not run when its cutoff reaches the incumbent's target, and with
    a share kept back the scout and the closing search look for the design in its place: the rounds then end with
    what is left of their budget unspent. Measured at a reach of 1 on 17 arms of 60, 70 and 80 markets at 11 work
    limits each (187 runs): with a share kept back, a tail in place of the scout bettered the gap in 2 runs of 28
    and worsened it in 1, so the scout stays.

    A whole step that fits is not run when no round is predicted to follow it (:func:`_last_exponent`): neither the
    next whole step or the incumbent's round, which the step would leave too little for, nor a fitted cutoff above
    it. The step would end the rounds at its cutoff with the rest of the budgets unspent, so the round searches
    below the cutoff predicted to use the share ``cover.CERTIFY_FIT`` of them, above the step by at most
    :math:`\\ln(1 + \\phi) / \\ln g` of a step at a growth of :math:`g` a step, and is the incumbent's round when
    that cutoff reaches the incumbent. It is counted with the fitted rounds.

    The rounds take ``cover.CERTIFY_ITERATIONS`` volume steps a node, since they are run to finish: more steps a
    node cost visits at each and leave fewer nodes unpruned, and near the root bound the second counts for more.

    With a share kept back (below), the whole step a budget is predicted not to hold (:func:`_short_of`) is not run
    as a round. One search takes its place, the scout: the tree below that step's cutoff, at the tree's own step
    count (``vtree.ITERATIONS``), for at most as much of each limit as is kept back. It is there for a design and is
    not expected to finish. Its cutoff is the lowest not yet proved, so it admits fewer groups than the closing
    search, and any design it finds is within one step of the bound. When it finishes it proves what the round would
    have.

    With a root bound L at or below zero the last round runs alone, with the whole budget (the closed form,
    CLAUDE.md invariant 8). For L <= 0 and s > 0 every cutoff :math:`L (1 + s)^e`, e >= 0, is at or below L, and a
    round proves at most its cutoff, so no round below the incumbent's target can prove a bound L does not; with
    L < 0 the cutoffs fall away from the target, a round under every design places no nodes, and the node budget
    could not end the rounds (issue 1357). A rigorous L at or below zero is the exact bound when the optimum is
    zero (duplicate markets), and its sign is rounding noise when the optimum lies below what the root LP resolves
    next to the other groups' costs.

    A round that ends with no design proves every design costs at least the lesser of U and the tree's lowest leaf
    lower bound: a pruned node's bound is at least the double at or above U, and a leaf it reached and kept no
    design from has its own lower bound. The next round starts from it. A round that ends with a design proves
    that design optimal, since it searched every design below U (the round capped at ``z_up`` is the plain proof),
    and ends the rounds; so does a round stopped by the budget, which keeps any design it found and leaves the
    bound of the last finished round. Each round costs more than the one before (at 120 geos and Q = 2 a 1% step
    took 12 to 14 times the nodes), so the bound proved rises fast while far below the optimum and stalls near it,
    and a whole step started with too little left would spend it all and prove nothing.

    The rounds below the incumbent's target run on all but the share ``cover.CERTIFY_CLOSING`` of each limit
    (rounded down), the scout included. When they end with the incumbent unproved, the share kept back pays for
    the closing search: one tree below the incumbent's own cutoff, over the groups that cutoff admits. It returns
    any better design it meets, and proves the best one when it finishes, as the last round does, since it is that
    round with a smaller budget; stopped, it proves nothing, and the bound stays the rounds'. The round capped at the incumbent takes the
    whole of what is left, the kept share included, and no closing search follows it. Nothing is kept back, and none
    runs, when ``searched``, a cutoff an earlier search was stopped below, is at or under ``z_up``: the tree visits
    its children in a fixed order, so the closing search would repeat that one (CLAUDE.md invariant 12).

    With a ``gap`` (relative, absolute), the last round is the one whose cutoff reaches the incumbent's gap target
    T (:func:`_cutoff`): it searches below T with the gap (:func:`.vtree.search`), so a design within the gap
    ends the rounds; the rounds below it search exactly.

    When T is at or below the root bound L, the incumbent is proved with no round, whatever is left of the budgets
    (the closed form, CLAUDE.md invariant 8). L is a rigorous lower bound on every design's exact cost
    (:class:`RootLP`, ``bound``; weak duality of the Lagrangian relaxation), so no design lies below T <= L and
    the incumbent is within the gap of L. A round there searches below T, where nothing is, and returns T, under
    L; at T <= 0 the exponent log(T / L) it is predicted at is undefined. A proof that starts under such a target
    ends at its root, so the rounds meet one only after a proof stopped by its cap, when the design it found, or
    POPMUSIC's improvement of it, brings the target under L, under a gap the noise stop (:mod:`.noise`) widened.

    Returns ``search`` (``"proved"`` or ``"node_limit"``), the best design's ``rows``, ``lower`` (a rigorous lower
    bound on every design, rounded down; the root bound when no round finished), ``cutoff`` (the highest cutoff a
    finished round proved, or the root bound), ``rounds``, ``fitted`` (the rounds run below a fitted cutoff),
    ``unfit`` (``"nodes"`` or ``"work"`` when the rounds ended because no further one was predicted to fit what was
    left of that budget, a stopped tail included, else None), ``scout`` (``"off"`` when none ran, else ``"none"``,
    ``"better"`` or ``"proved"``, which it is when the scout finished, whether or not that proves the design),
    ``closing`` (the closing search: ``"off"`` when none ran, else ``"none"``, ``"better"`` or ``"proved"``),
    ``nodes`` and ``work`` (the group visits), the scout's and the closing search's included, ``kept`` (the last
    search's groups), ``stage="certify"`` and ``seconds``.

    ``log`` (None for silence, CLAUDE.md invariant 10) is a callable in ``logger.info``'s form. Given one, every
    search writes a line when it starts (the round, the scout or the closing search; its cutoff and how it was
    chosen: a whole step, a cutoff fitted or sized to the budgets, all that is left, the incumbent's; its limits;
    and the nodes and visits the two rounds before predict, :func:`_predicted`) and a line when it ends (status,
    nodes, visits, seconds, the groups its cutoff kept and the design it found).

    With ``cut`` (a :class:`.oddset.CutRoot` whose scope holds every design below ``z_up``), L is the cut bound: the
    rounds' cutoffs, the closed form T <= L and the bound a round starts from are the cut LP's, each round keeps the
    groups both pairs admit at its cutoff (the cut root's ``filter`` at the root's bound) and budgets its paths with
    the cut pair, and the volume start reads the root's duals."""
    t = time.perf_counter()
    work_limit = vtree.check_work_limit("work_limit", work_limit)
    wleft = None if work_limit is None else work_limit
    pair = root if cut is None else cut
    filt = root.reduced_costs if cut is None else cut.filter
    L = Fraction(pair.bound)
    L_root = Fraction(root.bound)
    step = 1 + Fraction(cover.CERTIFY_STEP)
    share = cover.CERTIFY_CLOSING
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 <= share < 1.0:
        raise MlsynthConfigError(f"cover.CERTIFY_CLOSING must be at least 0 and below 1; got {share!r}.")
    steps = cover.CERTIFY_ITERATIONS
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise MlsynthConfigError(f"cover.CERTIFY_ITERATIONS must be a positive integer; got {steps!r}.")
    aside = int(share * int(node_limit))
    waside = None if work_limit is None else int(share * work_limit)
    if aside < 1 or (waside is not None and waside < 1) or (searched is not None and Fraction(z_up) >= searched):
        aside, waside = 0, None if work_limit is None else 0      # no closing search: nothing is kept back
    best_rows = np.asarray(rows, dtype=np.int64)
    best_up = Fraction(z_up)
    lower = cutoff = L
    left, nodes, work, rounds, kept, i = int(node_limit), 0, 0, 0, 0, 1
    hist: List[Tuple[float, Tuple[int, int]]] = []
    fitted, unfit, last, scout, closing = 0, None, False, "off", "off"
    status = "node_limit"

    def tree(below: Fraction, U: Fraction, rg, nodes_left: int, visits_left: Optional[int], steps=None):
        nonlocal kept
        keep = np.flatnonzero(filt <= _up(below - L_root))
        kept = int(keep.size)
        return vtree.search(pool, root, keep, k, _up(U), nodes_left, progress=progress, rel_gap=rg[0], abs_gap=rg[1],
                            work_limit=visits_left, threads=threads, budget=(pair.reduced_costs, pair.bound),
                            iterations=steps)

    def design(res) -> Tuple[np.ndarray, Fraction]:
        """The best design after a search: the one it found, with its exact upper bound, or the one it began with."""
        if not res.rows.size:
            return best_rows, best_up
        got = np.asarray(res.rows, dtype=np.int64)
        return got, sum((Fraction(float(pool.cost_up[j])) for j in got), Fraction(0))

    say = (lambda *a: None) if log is None else log

    def begun(name: str, below: Fraction, how: str, nodes_left: int, visits_left: Optional[int], ahead: str) -> float:
        """Log the line a search starts with (invariant 10: while it runs, not after) and return the clock."""
        say("certify %s: below %.10g (%s), at most %s nodes and %s visits%s", name, float(below), how,
            f"{nodes_left:,}", "any number of" if visits_left is None else f"{visits_left:,}", ahead)
        return time.perf_counter()

    def ended(name: str, res, since: float) -> None:
        """Log the line a search ends with: its status, counts, seconds, kept groups and the design it found."""
        say("certify %s: %s, %s nodes, %s visits, %.2f s, %d groups, design %s", name, res.status,
            f"{int(res.nodes):,}", f"{int(res.work):,}", time.perf_counter() - since, kept,
            "%.10g" % float(design(res)[1]) if res.rows.size else "none")

    T = _cutoff(best_up, gap)               # a round that changes the incumbent ends the rounds: T holds for each
    if T <= L:
        status = "proved"                   # the closed form: the root bound closes the gap, and no round runs
    while status == "node_limit" and left > aside and (wleft is None or wleft > waside):
        e = target = float(i)
        tail = None
        lefts = (left - aside, None if wleft is None else wleft - waside)     # what the rounds below T may use
        if L <= 0:
            U = T                           # the closed form: with L <= 0 the last round runs alone
        else:
            for j in (_stretched(hist, lefts, i), i):
                U, target = L * step ** j, float(j)
                if U >= T:
                    target = math.log(float(T / L)) / math.log(float(step))
                    e, binding = _fit_exponent(hist, (left, wleft), target)    # the last round takes the kept share too
                    if e == target:
                        break
                e, binding = _fit_exponent(hist, lefts, target)
                if e is None or e >= i or j == i:
                    break                   # else the next whole step, when it fits, is above the fitted cutoff
            if U < T and e == target:
                top = math.log(float(T / L)) / math.log(float(step))
                both = (left, wleft) if top - target <= 1.0 else lefts      # the incumbent's round takes the kept share
                ahead = _last_exponent(hist, lefts, target, both, min(1.0, top - target))
                if ahead is not None and L * Fraction(float(step) ** ahead) >= T:
                    U, e, target = T, top, top      # it reaches the incumbent: the last round, which is predicted to fit
                elif ahead is not None:
                    e, target = ahead, math.inf     # sized to the budgets: formed and counted below as a fitted cutoff
            if aside and U < T and e in (None, target):
                short = _short_of(hist, lefts, target)
                if short is not None:       # the whole step will not finish: a design is looked for below it instead
                    unfit = short
                    since = begun("scout", U, "whole step %d is predicted past the %s left" % (round(target), short),
                                  min(lefts[0], aside), None if waside is None else min(lefts[1], waside),
                                  _predicted(hist, target))
                    res = tree(U, U, (0.0, 0.0), min(lefts[0], aside),
                               None if waside is None else min(lefts[1], waside))
                    ended("scout", res, since)
                    nodes += int(res.nodes)
                    work += int(res.work)
                    scout = "better" if res.rows.size else "none"
                    best_rows, best_up = design(res)
                    if res.status == "proved":
                        scout = "proved"
                        lower = cutoff = min(U, Fraction(float(res.lower)))
                        if res.rows.size:
                            status = "proved"
                            lower = min(Fraction(float(res.lower)), best_up)
                    break
            if e is None:
                unfit = binding
                tail = None if aside else _tail_exponent(hist, lefts)
                if tail is None or L * Fraction(float(step) ** tail) >= T:
                    break                   # a share is kept back for the design, or the tail would be the last round
                e = target = tail           # no round can finish: one more looks for a design with all that is left
                U = L * Fraction(float(step) ** tail)
            if e < target and i <= round(e) and abs(e - round(e)) < 1e-9:
                e = target = float(round(e))    # a fitted cutoff on a whole step is that step, formed exactly
                U = L * step ** round(e)
            if e < target:
                U = L * Fraction(float(step) ** e)
                fitted += 1
        last = U >= T
        if last:
            U = best_up
        how = ("the incumbent's cutoff" if last else "all that is left, step %.3f" % e if tail is not None
               else "whole step %d" % round(e) if e == target
               else "%s to the budgets, step %.3f" % ("sized" if target == math.inf else "fitted", e))
        room = (left, wleft) if last else lefts
        since = begun("round %d" % (rounds + 1), min(U, T), how, *room, _predicted(hist, e))
        res = tree(min(U, T), U, gap if last else (0.0, 0.0), *room,
                   steps=None if L <= 0 else steps)
        ended("round %d" % (rounds + 1), res, since)
        rounds += 1
        nodes += int(res.nodes)
        left -= int(res.nodes)
        work += int(res.work)
        if wleft is not None:
            wleft -= int(res.work)
        best_rows, best_up = design(res)
        if res.status != "proved":
            break
        unfit = None                        # a tail that finished is a round like the others
        if res.rows.size or last:
            status = "proved"
            lower = min(Fraction(float(res.lower)), best_up)
            cutoff = U
            break
        lower = cutoff = min(U, Fraction(float(res.lower)))
        hist.append((e, (int(res.nodes), int(res.work))))
        i = math.floor(e) + 1               # the first whole step above the cutoff just proved
    T = _cutoff(best_up, gap)
    if status == "node_limit" and aside and not last and T > L:
        since = begun("closing search", T, "the incumbent's cutoff", aside, waside, "")
        res = tree(T, best_up, gap, aside, waside)
        ended("closing search", res, since)
        nodes += int(res.nodes)
        work += int(res.work)
        best_rows, best_up = design(res)
        closing = "better" if res.rows.size else "none"
        if res.status == "proved":
            status = closing = "proved"
            lower = cutoff = min(Fraction(float(res.lower)), best_up)
    return dict(search=status, rows=best_rows, lower=_down(lower), cutoff=_down(cutoff), rounds=rounds,
                fitted=fitted, unfit=unfit, scout=scout, closing=closing, nodes=nodes, work=work,
                kept=kept, stage="certify", seconds=time.perf_counter() - t)


logger = logging.getLogger(__name__)
#: With ``verbose`` on, the seconds between two lines of a running search's counters (:class:`_Watch`).
LOG_INTERVAL = 2.0
#: The name of the thread that logs them.
LOG_THREAD = "pangeo-exact-log"


def _ensure_handler() -> None:
    """With ``verbose`` on and no handler anywhere on the logger's path, a stderr handler on this module's logger, so
    the log appears without logging set up (CLAUDE.md invariant 10)."""
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # pragma: no cover - pytest's caplog installs a handler
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)


def _g(x) -> str:
    """A bound for the log: ten significant digits, or ``none`` when there is none (None or infinite)."""
    return "none" if x is None or not math.isfinite(float(x)) else f"{float(x):.10g}"


def _design(pool: "ColumnPool", rows) -> str:
    """A design for the log: its cost, or ``no design``."""
    rows = np.asarray(rows, dtype=np.int64)
    return f"design {math.fsum(float(pool.cost[j]) for j in rows):.10g}" if rows.size else "no design"


class _Watch:
    """The log of :func:`solve_exact` while a compiled search runs. The searches write their counters into a
    progress array (:func:`.cover.new_progress`) and release the GIL, so a thread reads them as they change: every
    ``interval`` seconds, one line naming the stage (:meth:`begin`) with the current search's nodes, every search's
    total, the nodes per second since the last line, the incumbent's upper bound, the lowest leaf bound, the depth
    and the root branches started. In a stage that runs POPMUSIC's subproblem trees (``subproblems``), those
    counters are the current subproblem tree's, its incumbent far below the design's, and the line says so. Nothing
    is logged while the total stands still."""

    def __init__(self, progress: np.ndarray, interval: float):
        self.progress = progress
        self.interval = float(interval)
        self.stage = "start"
        self.subproblems = False
        self._total = float(progress[cover.P_TOTAL])
        self._t0 = self._t = time.perf_counter()
        self._halt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def begin(self, stage: str, subproblems: bool = False) -> None:
        """Name the stage the next lines belong to, and whether its counters are a subproblem tree's."""
        self.stage = stage
        self.subproblems = bool(subproblems)

    def poll(self) -> bool:
        """One line of the counters when the total moved since the last; True when it logged."""
        p = self.progress.copy()
        total = float(p[cover.P_TOTAL])
        if total == self._total:
            return False
        now = time.perf_counter()
        rate = (total - self._total) / max(now - self._t, 1e-9)
        sub = "subproblem " if self.subproblems else ""
        inc = (f"no {sub}design yet" if not math.isfinite(p[cover.P_INCUMBENT])
               else f"{sub}incumbent {p[cover.P_INCUMBENT]:.10g}")
        logger.info("%s: %s%s nodes, %s in all, %s nodes/s, %s, lowest leaf %s, depth %d, root branches %d/%d, %.1f s",
                    self.stage, sub, f"{int(p[cover.P_NODES]):,}", f"{int(total):,}", f"{rate:,.0f}", inc,
                    _g(p[cover.P_LOWEST]), int(p[cover.P_DEPTH]), int(p[cover.P_ROOT_DONE]),
                    int(p[cover.P_ROOT_TOTAL]), now - self._t0)
        self._total, self._t = total, now
        return True

    def _run(self) -> None:
        while not self._halt.wait(self.interval):
            self.poll()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=LOG_THREAD, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        self._thread.join()


def _pool_key(unit_indices) -> tuple:
    """The key :func:`solve_exact` keeps an arm's scored groups under in ``pools``: its units, in the order given."""
    return tuple(np.asarray(unit_indices, dtype=int).ravel().tolist())


def _check_pools(pools, unit_indices, max_size) -> None:
    """Refuse a ``pools`` that is not a dict, and an entry for these units that :func:`solve_exact` cannot have
    scored at this ``max_size``: a value that is not a :class:`ColumnPool`, a pool over other units, or one whose
    groups are not of up to ``min(2 max_size, n)`` units."""
    if not isinstance(pools, dict):
        raise MlsynthConfigError(f"pools must be a dict or None; got {pools!r}.")
    pool = pools.get(_pool_key(unit_indices))
    if pool is None:
        return
    if not isinstance(pool, ColumnPool):
        raise MlsynthConfigError(f"pools holds {pool!r} for these units, not the ColumnPool score_columns returns; "
                                 f"pass a dict that only solve_exact has written to.")
    units = np.asarray(unit_indices, dtype=int)
    if not np.array_equal(np.asarray(pool.unit_indices), units):
        raise MlsynthConfigError(
            f"pools holds, for these {units.size} units, groups scored over {np.asarray(pool.unit_indices).size} "
            f"other units; pass a dict that only solve_exact has written to.")
    width = max(min(2 * int(max_size), int(units.size)), 1)
    if pool.members.shape[1] != width:
        raise MlsynthConfigError(
            f"pools holds groups of up to {pool.members.shape[1]} units, and max_size={max_size} over {units.size} "
            f"units asks for groups of up to {width}; pass one dict for each max_size.")


def solve_exact(
    unit_indices, Ypre: np.ndarray, max_size: int, *, objective: str = "ss_res",
    weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
    unit_weights: Optional[np.ndarray] = None, min_pairs: int = 1, backend: str = "auto",
    mip_rel_gap: float = 0.0, mip_abs_gap: float = 0.0, solve: Optional[Callable] = None,
    search_node_limit: Optional[int] = None, progress: Optional[np.ndarray] = None,
    certify_node_limit: Optional[int] = None, popmusic_node_limit: Optional[int] = None,
    start: Optional[Sequence[dict]] = None, borders: Optional[np.ndarray] = None, verbose: bool = False,
    noise_block: Optional[int] = None, spend_gap: Optional[Tuple[np.ndarray, float]] = None,
    search_work_limit: Optional[int] = None, certify_work_limit: Optional[int] = None,
    popmusic_work_limit: Optional[int] = None, search_threads: Optional[int] = None, count_split: bool = True,
    odd_set_cuts: bool = True, pools: Optional[dict] = None,
):
    """The exact-cover design of one arm: every group scored (:func:`score_columns`), the root bound
    (:func:`root_lp`), and the MIP (``solve``, :func:`.mip.solve_partition` by default) over the groups the bound
    cannot exclude, as in the module docstring. Returns ``(chosen, diagnostics)`` as ``solve_partition`` does, its
    diagnostics with ``n_candidate_pairs`` and ``columns_scored`` (every group), ``columns_solved`` (the groups in the
    last MIP), ``lagrangian_bound``, ``lp_value``, ``lp_rounds``, ``mip_solves``, ``score_seconds`` and
    ``lp_seconds``; ``solve_seconds`` is the MIPs' total. An arm with no design, or with a group of non-finite cost,
    goes to one MIP over every group, which reports it as it reports the full enumeration.

    Before any MIP, the exact-cover search (:mod:`.cover`) looks for the design and a proof that it is optimal, the
    proof placing at most ``search_node_limit`` groups (``cover.SEARCH_NODE_LIMIT`` when None; 0 skips the search)
    and the start design's search at most ``cover.START_NODE_LIMIT``. It runs only
    with ``backend="auto"``: a backend named explicitly is a request for that MIP, and gets it. A proof returns
    the design with no MIP: ``backend`` is ``"search"``, ``mip_solves`` 0, ``dual_bound`` a rigorous lower bound on
    the optimum, ``objective_upper`` one above the design's exact cost and ``mip_gap`` the gap between them relative
    to the design's cost, as the MIP path reports it (absolute when that cost is 0).
    By default the search is the start design's (:func:`.cover.start_design`), then the proof
    (:func:`_search_from`) from that design (or ``start``, when lower) as it is (below): the quick search past the
    start and
    the first window's search are off (``cover.SEARCH_QUICK_LIMIT`` and ``cover.WINDOW_NODE_LIMIT`` are 0; the
    measurement is :mod:`.cover`'s, Defaults). With those caps set, a quick search stopped by its cap is followed by
    the search of the first window (:func:`_search_window`: the groups the first MIP would hold, searched from the
    quick search's design), and the proof runs from the best of the three designs. When none holds a design, the
    proof runs from the seed partition (:func:`seed_partition`), improved the same way. A proof stopped by the cap
    leaves the MIP loop to run as without it, and is not run again.
    ``window_search`` reports the window search's status (``"off"`` with no window budget), and ``search_start``
    where a proved design's proof began: ``"staged"`` (the quick search), ``"first_window"``, ``"quick_design"``
    (the start's search, and the quick search's when it has a budget) or ``"seed_design"``. ``search`` reports which
    happened
    (``"proved"``, ``"node_limit"``, ``"certified"`` or ``"off"``) and
    ``search_nodes`` the groups the search placed.

    A proof stopped by its cap is followed by the iterative cutoff (:func:`_certify`), placing at most
    ``certify_node_limit`` groups (``cover.CERTIFY_NODE_LIMIT`` when None). When its rounds prove the design, it is
    returned as above. When they end first (a round was stopped by a limit, or no further round was predicted to
    fit what a limit left), the best design is returned with no MIP: ``search`` is ``"certified"``, ``status``
    ``"certified_gap"``, ``dual_bound`` the highest bound the rounds proved and ``mip_gap`` the gap from the
    design's upper bound to it, and a :class:`.structures.PangeoCertifiedGapWarning` names the arm's gap, the limit
    and which of the two ended the rounds. ``certify_rounds`` and ``certify_nodes`` report the rounds, and
    ``certify_fitted`` how many of them searched below a cutoff fitted to a budget. ``certify_scout`` reports the search
    for a design below the first cutoff out of the rounds' reach, and ``certify_closing`` the
    closing search below the best design that follows rounds ended with it unproved: ``"off"`` (none ran), ``"none"``
    (no better design met), ``"better"`` or ``"proved"``. ``certify_node_limit=0`` leaves a capped proof to the MIP
    loop.

    The proof, POPMUSIC and the certificate each also stop at a work limit, whichever of their two limits comes
    first: ``search_work_limit``, ``popmusic_work_limit`` and ``certify_work_limit``, in group visits (the groups the
    volume tree's steps read, :func:`.vtree.search`; None, the default, for no work limit). A node's cost follows
    the groups still open at it, so the node limits alone do not bound a stage's time: on the Trimmed Match example
    data (174 geos, Q = 2) one window's proof ran at 8 nodes a second and another's at 1,100. A stage stopped by its
    work limit returns as one stopped by its node limit, and a limit of 0 places no node (unlike a node limit of 0,
    it does not skip the stage). ``proof_work``, ``start_popmusic_work``, ``popmusic_work`` and ``certify_work``
    report each stage's group visits when it ran, and ``search_work`` their total.

    ``search_threads`` (None, the default, for the serial tree) runs the proof and every certify round as
    deterministic rounds on that many threads (:func:`.vtree.search`). The round schedule is fixed whatever the
    count, so a solve returns the same design, bound and counts on 1 thread as on 8; it visits the tree in another
    order than the serial tree, so its node counts differ from the default's, and its design can where two tie.
    POPMUSIC's subproblem trees are small and stay serial.

    Before the rounds, POPMUSIC (:func:`.popmusic.improve`) lowers the capped proof's design, placing at most
    ``popmusic_node_limit`` groups (``cover.POPMUSIC_NODE_LIMIT`` when None; 0 skips it), its clusters by the arm's
    pretest paths centred on their means; the rounds then start from its design, which is the one returned when they
    run out. ``popmusic_start`` (the upper bound it started from), ``popmusic_passes``, ``popmusic_subproblems``,
    ``popmusic_improved`` and ``popmusic_nodes`` report it, and its nodes count in ``search_nodes``.

    POPMUSIC runs before the proof only when no search of the solve holds a design. The proof's start is then the
    seed partition, 900 to 1,500 times above the root bound on the arms measured (module docstring), or ``start``
    with no design of the solve's own to bound it: POPMUSIC improves it with the same budget and paths, and the proof
    starts from its design and upper bound. ``start_popmusic_start``, ``start_popmusic_upper``,
    ``start_popmusic_passes``, ``start_popmusic_subproblems``, ``start_popmusic_improved`` and
    ``start_popmusic_nodes`` report that run, and its nodes count in ``search_nodes``. When a capped proof keeps the
    design POPMUSIC returned, POPMUSIC does not run again after it: it is deterministic and would return that design.

    A design a search holds (the start search's, the quick search's or the window's; ``start`` when it costs no more
    than theirs) starts the proof as it is, and no ``start_popmusic_*`` is reported. The measurement, on main at
    3e2a404f4, Q = 2, one thread, work in group visits (the same count on every machine), every arm ending at the
    same design under both orders, each proved optimal. On 38 simulated seasonal arms of 32 to 80 markets (random
    walk and AR(1) paths, seeds 0 to 3) the proof from the start search's design took 2.23e10 visits against 3.52e10
    for POPMUSIC and the proof from its design (0.63 of them; fewer on 33 arms; 208 s against 299 s). On ten GeoLift
    windows (32 markets) it took 4.6e6 against 1.76e8, fewer on every window. On 20 panels of markets of mixed sizes
    (seasonal paths times lognormal levels, Walmart stores, retail municipalities; 32 to 90 markets) it took 2.11e9
    against 3.57e9, fewer on every panel. At 90 seasonal markets (random walk) the proof from the start search's
    design ended inside its work limit, in 172 s; POPMUSIC first spent its whole work limit, the proof from its
    design stopped at its own, and the certificate finished in 492 s. Where the proof stops at its limit under both
    orders and the certificate still proves the optimum, the solve was shorter with the proof first: 4.01e10 visits
    against 4.40e10 at 90 markets (AR(1); 305 s against 340 s) and 6.09e10 against 6.44e10 at 100 (random walk; 440 s
    against 463 s). The five seasonal arms with more visits took 1.03 to 1.41 times as many; in seconds
    three were slower, at 66 markets (AR(1), seed 0: 10.5 s against 8.9 s) and at 70 (AR(1), seed 2: 8.1 s against
    7.6 s; seed 0: 25.1 s against 13.1 s).

    At 120 seasonal markets neither order ends with a proof (four panels: random walk and AR(1), seeds 0 and 1). Both
    certify the same lower bound on each panel, and the proof first takes 2 to 3% fewer visits, those of POPMUSIC's
    run before the proof. Its proof starts higher and stops at the same limit on a design 0.2 to 1.0% costlier, and
    the design returned was costlier on three panels (certified gaps of 2.30, 5.57 and 5.10% against 2.09, 5.45 and
    4.40%) and cheaper on one (4.74% against 5.30%): where the proof cannot finish, the order moves the returned
    design by under 1% of its cost, in either direction, and leaves the bound where it was.

    The reason is in the two costs. The start search's design stood at most 36% above the optimum on those 69 arms
    (median 7%), so the proof from it searches the tree every order has to search, a little larger. On the 22
    seasonal arms where POPMUSIC ended on the optimum, the proof from the optimum still took 43% (the median) of the
    visits of the proof from the start search's design, and POPMUSIC took 1.1 times those visits (the median; up to
    5.6 times): each of its clusters is a tree of its own, searched with the arm's duals restricted to the cluster.
    Three ways of spending less on it were measured and closed (``PANGEO_ROADMAP.md``, phase 3c, item 3): the
    cluster's own LP duals in its tree, the proof's whole machinery in each cluster, and a proof resumed after a
    first stage from the start design. POPMUSIC on a capped proof's design given the limits of both of main's runs
    was measured too and not built: at 120 markets it spent main's visits and returned gaps of 2.09, 4.70, 5.57 and
    5.10% on the four panels, and on the 90- and 100-market arms above it took 4.48e10 and 6.59e10 visits, more than
    either order, for the same design. POPMUSIC before every proof dates from start designs 18 to 92% above the
    optimum on 75-airport arms at Q = 2 (PR 1229), before :func:`.cover.start_design`; those panels are not in the
    repository and were not measured again.

    ``start`` is a design to start from (groups as ``candidates`` returns them, covering every market of the arm once,
    each of at most ``2 * max_size`` markets, at least the pairs ``min_pairs`` asks for): it joins the quick search's
    and the first window's designs as a candidate incumbent, and the proof runs from the best of them, the start on
    a tie (``search_start`` is ``"start_design"`` when that is the start). ``start_upper`` reports its rigorous upper bound.
    A MIP backend named explicitly, or a search switched off, does not use it.

    ``borders`` (:func:`score_columns`) keeps bordering markets out of opposite halves of one group, and
    ``spend_gap`` (:func:`score_columns`) keeps each group's halves' spend within its tau. A group with no such split
    costs :func:`blocked_cost`, so the design holds one only when no design avoids it (with a gap asked for, or a
    proof stopped by its cap, only when the search found none that does).

    ``mip_rel_gap`` and ``mip_abs_gap`` bind the search as they bind the MIP: every search stage prunes against
    the incumbent's gap target :math:`z - \\max(r |z|, a)` (:func:`.cover.gap_target`) and keeps only the groups whose
    reduced cost is below it, so a proof ends once no design below the target remains, with ``dual_bound`` the
    least of the target and the lowest leaf bound, or the root bound when that is higher (a target under the
    root bound proves nothing the root had not), and ``mip_gap`` at most the gap asked for. Both 0, the default,
    is the exact search. POPMUSIC is a local improvement and searches exactly.

    ``noise_block`` (None by default, the stop off) stops the proof and the certificate at the design cost's
    resolution (:mod:`.noise`): the noise of the design the proof starts from (POPMUSIC's, where POPMUSIC ran before
    the proof) is estimated by leaving out blocks of ``noise_block`` periods, and the absolute gap of both is raised to
    :data:`.noise.NOISE_SES` noises (a larger ``mip_abs_gap`` is kept). ``noise_se``, ``noise_gap`` (that absolute
    gap: the design returned is within it of the optimum), ``noise_block``, ``noise_blocks`` and ``noise_neighbours``
    report it; with no neighbours (one group) or no estimate, ``noise_se`` is NaN and the gap is the one asked for.
    A design proved before the proof began (by the quick search) has its noise estimated for the
    report. With no search (a MIP backend named explicitly, or ``search_node_limit=0``) there is no noise. A block
    that leaves fewer than two blocks of the window raises :class:`~mlsynth.exceptions.MlsynthDataError` before
    anything is scored, and ``objective="supergeo_total"``, a squared difference of totals,
    :class:`~mlsynth.exceptions.MlsynthConfigError`.

    ``count_split`` (True by default) splits the proof at its root by the group count, exactly k groups against at
    least k + 1, where the root LP shows the split can pay (:func:`_count_plan`, :func:`_split_search`); elsewhere
    the proof runs unsplit. ``count_split`` in the diagnostics reports the gate's decision (``"off"`` when the
    option is off or no proof ran), and after a split ``count_split_tail``, ``count_split_k_nodes``,
    ``count_split_tail_nodes``, ``count_split_tail_bound`` and ``count_split_lp_seconds`` its counts. A value that
    is not a bool raises :class:`~mlsynth.exceptions.MlsynthConfigError`.

    ``odd_set_cuts`` (True by default) tightens the root bound the search stages read with odd-set cuts
    (:mod:`.oddset`), formed once, at the first stage that asks with an incumbent (POPMUSIC on the proof's start,
    or the proof), over the groups that incumbent cannot exclude, or over every group when the first start window
    holds no design and the start is searched again by their filter (:func:`.cover.start_design`). POPMUSIC, the
    proof and the certificate then keep only the groups both the root and the cut LP admit, and the proof and the
    certificate budget their paths with the cut LP's bound; the MIP window and the quick search read the root LP
    alone. The diagnostics report ``odd_set_status`` (``"off"`` with the option off, else one of
    :data:`.oddset.STATUSES`), ``odd_set_cuts``, ``odd_set_bound``, ``odd_set_scope``, ``odd_set_seconds`` and
    ``odd_set_start``; ``lagrangian_bound`` stays the root LP's. A value that is not a bool raises
    :class:`~mlsynth.exceptions.MlsynthConfigError`.

    ``pools`` (None by default, when the groups are scored at every call) is a dict this function keeps the arm's
    scored groups in, under its units (:func:`_pool_key`): a call that finds no entry scores the groups and stores
    them, and a call that finds one solves on it and reports a ``score_seconds`` of 0. A caller that solves one arm
    at several ``min_pairs`` passes the same dict to each solve, and the groups are scored once (CLAUDE.md invariant
    12): the floor enters the root LP and the search, never a group's cost, and no solve writes to a stored pool.
    The dict is for one panel, one ``max_size`` and one set of scoring arguments, which a pool does not record; the
    caller passes a new dict when any of them changes. A value that is not a dict, and an entry that is not a
    :class:`ColumnPool` over these units at this group width, raise
    :class:`~mlsynth.exceptions.MlsynthConfigError`.

    ``progress`` (:func:`.cover.new_progress`) receives every search's counts while it runs; its total ends equal to
    ``search_nodes``. A caller that wants to watch reads the array from another thread.

    ``verbose`` (False by default, when nothing is emitted) logs the solve through this module's logger, at INFO,
    to stderr when no handler is configured (CLAUDE.md invariant 10): a line as each stage ends (the scoring, the
    root LP, the quick and window searches, POPMUSIC, the proof, the certificate, each MIP) and one for the result,
    and while a search runs, a line of its counters every ``LOG_INTERVAL`` seconds (:class:`_Watch`), read from
    ``progress`` or from an array of its own. The root LP, the odd-set cut program, the count split's LP and the
    clique rounds' LP log one line an iteration of their simplex through its own logger
    (:mod:`mlsynth.utils.solvers.cover_simplex`), each line beginning with the LP's name (``root LP``, ``cut LP``,
    ``tail LP``, ``clique LP``). The log changes nothing the solve returns."""
    if search_node_limit is None:
        search_node_limit = cover.SEARCH_NODE_LIMIT
    if isinstance(search_node_limit, bool) or not isinstance(search_node_limit, (int, np.integer)) \
            or search_node_limit < 0:
        raise MlsynthConfigError(
            f"search_node_limit must be a non-negative integer (0 skips the search); got {search_node_limit!r}.")
    if certify_node_limit is None:
        certify_node_limit = cover.CERTIFY_NODE_LIMIT
    if isinstance(certify_node_limit, bool) or not isinstance(certify_node_limit, (int, np.integer)) \
            or certify_node_limit < 0:
        raise MlsynthConfigError(
            f"certify_node_limit must be a non-negative integer (0 leaves a capped proof to the MIP loop); "
            f"got {certify_node_limit!r}.")
    if popmusic_node_limit is None:
        popmusic_node_limit = cover.POPMUSIC_NODE_LIMIT
    if isinstance(popmusic_node_limit, bool) or not isinstance(popmusic_node_limit, (int, np.integer)) \
            or popmusic_node_limit < 0:
        raise MlsynthConfigError(
            f"popmusic_node_limit must be a non-negative integer (0 skips POPMUSIC); got {popmusic_node_limit!r}.")
    works = tuple(vtree.check_work_limit(name, value) for name, value in (
        ("search_work_limit", search_work_limit), ("certify_work_limit", certify_work_limit),
        ("popmusic_work_limit", popmusic_work_limit)))
    threads = vtree.check_threads("search_threads", search_threads)
    cover._check_progress(progress)
    if noise_block is not None:
        noise_block = noise.check_block(noise_block, np.asarray(Ypre).shape[1], objective)
    if not isinstance(verbose, (bool, np.bool_)):
        raise MlsynthConfigError(f"verbose must be True or False; got {verbose!r}.")
    if not isinstance(count_split, (bool, np.bool_)):
        raise MlsynthConfigError(f"count_split must be True or False; got {count_split!r}.")
    if not isinstance(odd_set_cuts, (bool, np.bool_)):
        raise MlsynthConfigError(f"odd_set_cuts must be True or False; got {odd_set_cuts!r}.")
    if pools is not None:
        _check_pools(pools, unit_indices, max_size)
    args = (unit_indices, Ypre, max_size, objective, weights, cov, cov_scales, cov_weights, unit_weights, min_pairs,
            backend, mip_rel_gap, mip_abs_gap, solve, search_node_limit, certify_node_limit, popmusic_node_limit,
            start, borders, noise_block, spend_gap, works, threads, bool(count_split), bool(odd_set_cuts), pools)
    if not verbose:
        return _exact(*args, progress, None)
    t = time.perf_counter()
    _ensure_handler()
    prog = cover.new_progress() if progress is None else progress
    watch = _Watch(prog, LOG_INTERVAL)
    watch.start()
    try:
        chosen, d = _exact(*args, prog, watch)
    finally:
        watch.stop()
    logger.info("result: design %s, lower bound %s, gap %s, %s, search %s, %s nodes, %d MIPs, %.2f s",
                _g(d.get("objective_value")), _g(d.get("dual_bound")), _g(d.get("mip_gap")), d.get("status"),
                d.get("search"), f"{int(d.get('search_nodes', 0)):,}", int(d.get("mip_solves", 0)),
                time.perf_counter() - t)
    return chosen, d


def _exact(unit_indices, Ypre, max_size, objective, weights, cov, cov_scales, cov_weights, unit_weights, min_pairs,
           backend, mip_rel_gap, mip_abs_gap, solve, search_node_limit, certify_node_limit, popmusic_node_limit,
           start, borders, noise_block, spend_gap, works, threads, count_split, odd_set_cuts, pools, progress,
           watch: Optional[_Watch]):
    """:func:`solve_exact` on its checked arguments, its budgets resolved (``works`` the proof's, the certificate's
    and POPMUSIC's work limits, ``threads`` the proof's and the certificate's thread count); ``pools`` the dict the
    scored groups are kept in, or None to score them here and keep nothing; ``watch`` (a :class:`_Watch`, None when
    silent) names each stage for the counters' lines and logs each stage's result."""
    from . import oddset
    say = logger.info if watch is not None else (lambda *a: None)
    begin = watch.begin if watch is not None else (lambda stage, subproblems=False: None)
    solve = mip.solve_partition if solve is None else solve
    kw = dict(return_diagnostics=True, backend=backend, mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap)
    t0 = time.perf_counter()
    key = _pool_key(unit_indices)
    pool = None if pools is None else pools.get(key)
    given = pool is not None
    if not given:
        pool = score_columns(unit_indices, Ypre, max_size, objective=objective, weights=weights, cov=cov,
                             cov_scales=cov_scales, cov_weights=cov_weights, unit_weights=unit_weights,
                             borders=borders, spend_gap=spend_gap)
        if pools is not None:
            pools[key] = pool
    idx = pool.unit_indices
    n = idx.size
    extra = dict(n_candidate_pairs=len(pool), columns_scored=len(pool),
                 score_seconds=0.0 if given else time.perf_counter() - t0)
    say("%s %s groups of up to %d markets over %d markets, %.2f s", "kept" if given else "scored", f"{len(pool):,}",
        2 * max_size, n, extra["score_seconds"])
    if not (pool.complete and feasible(n, max_size, min_pairs)):
        chosen, d = solve(pool.candidates(), idx, min_pairs=min_pairs, **kw)
        # Not covered: a non-finite group holds a unit with a NaN path, which no design covers, so the
        # MIP above raises; a panel whose groups overflow only in part would reach here.
        d.update(extra, columns_solved=len(pool), lagrangian_bound=None,  # pragma: no cover
                 lp_value=None, lp_rounds=0, mip_solves=1, lp_seconds=0.0,
                 odd_set_status="off" if not odd_set_cuts else "not_run", odd_set_cuts=None, odd_set_bound=None)
        return chosen, d  # pragma: no cover
    k = min_groups(n, max_size, min_pairs)
    start_rows = np.zeros(0, dtype=np.int64)
    if start is not None:
        start_rows = _start_rows(start, idx, max_size, k)
    t1 = time.perf_counter()
    root = root_lp(pool, k, verbose=watch is not None)
    lp_seconds = time.perf_counter() - t1
    L, rc = root.bound, root.reduced_costs               # rigorous lower bounds
    say("root LP: bound %.10g, LP value %.10g, %d rounds, %.2f s", L, root.lp_value, root.rounds, lp_seconds)
    # the odd-set cuts, formed at the first stage that asks (oddset.LazyCuts); the MIP window reads the root alone
    cuts = (oddset.LazyCuts(pool, k, root, log=say if watch is not None else None, verbose=watch is not None)
            if odd_set_cuts else None)

    def cut_at(z_up, rows):
        """The cut root at the incumbent z_up with rows ``rows``, or None (no cuts, or an ask above its scope)."""
        return None if cuts is None else cuts.at(z_up, rows)

    def cut_view(z_up, rows) -> RootLP:
        """The root POPMUSIC reads: the root LP with the cut root's filter as its reduced costs, a filter at the
        root's bound (POPMUSIC keeps a group at rc <= z - L and budgets no path), or the root LP alone."""
        made = cut_at(z_up, rows)
        return root if made is None else replace(root, reduced_costs=made.filter)

    def cut_report() -> dict:
        """The cuts' diagnostics (oddset.LazyCuts.report), or their absence with the option off."""
        if cuts is None:
            return dict(odd_set_status="off", odd_set_cuts=None, odd_set_bound=None, odd_set_scope=None,
                        odd_set_seconds=0.0, odd_set_start="plain")
        return cuts.report()
    seed = np.array([column_index(g, n) for g in seed_partition(n)])
    count = min(len(pool), max(FIRST_MIN, FIRST_PER_UNIT * n))        # the first window: the first MIP's groups
    delta = float(np.partition(rc, count - 1)[count - 1])
    pos = {int(u): p for p, u in enumerate(idx)}
    info = dict(search="off", search_nodes=0, search_start=None, search_work=0, count_split="off")
    search_work, certify_work, popmusic_work = works

    def count_work(key: str, work: int):
        """Adds a tree stage's group visits to ``info[key]`` and to the total, ``search_work``."""
        info[key] = info.get(key, 0) + int(work)
        info["search_work"] += int(work)

    def split_report(found: dict):
        """The group-count split's decision and counts on the diagnostics, and its log line when it split."""
        info.update({key: v for key, v in found.items() if key.startswith("count_split")})
        decision = found.get("count_split", "off")      # a proof that names no decision ran unsplit
        if decision in ("k_side", "both"):
            say("count split: %s, the k side %s nodes, the k + 1 side %s (%s nodes, LP %.3f s)",
                decision, f"{found['count_split_k_nodes']:,}", found["count_split_tail"],
                f"{found['count_split_tail_nodes']:,}", found["count_split_lp_seconds"])
        elif decision != "off":
            say("count split: %s, the proof unsplit", decision)
    if start_rows.size:
        info["start_upper"] = _up(sum((Fraction(float(pool.cost_up[j])) for j in start_rows), Fraction(0)))
        say("start design: upper bound %.10g", info["start_upper"])
    quick_rows = np.zeros(0, dtype=np.int64)          # the quick search's best design, when it found one
    gap = (mip_rel_gap, mip_abs_gap)                  # the searches' gap, checked before the first search

    def proved(found: dict, solves: int, mip_secs: float):
        """The design a finished search proved, reported as the MIP path reports one (its gap relative to the
        design's cost, absolute when that cost is 0)."""
        rows = found["rows"]
        if noise_block is not None and "noise_se" not in info:
            stop(np.asarray(rows, dtype=np.int64))    # proved before the proof began: the noise is reported
        chosen = pool.candidates(rows)
        upper = _up(sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0)))
        lower = min(max(found["lower"], L), upper)    # a gap search's own bound is its target; the root's is rigorous too
        z = math.fsum(float(pool.cost[j]) for j in rows)
        d = dict(path="exact_search", backend="search", solver_name="exact-cover search", status="optimal",
                 presolve_retry=False, mip_rel_gap_requested=float(mip_rel_gap),
                 mip_abs_gap_requested=float(mip_abs_gap), gap_enforced=True,
                 mip_gap=(upper - lower) / abs(z) if z != 0 else upper - lower, dual_bound=float(lower),
                 node_count=float(info["search_nodes"]), solve_seconds=mip_secs + found["seconds"])
        d.update({**extra, **info, **cut_report()}, columns_solved=int(found["kept"]), lagrangian_bound=float(L),
                 lp_value=root.lp_value, lp_rounds=root.rounds, mip_solves=solves, lp_seconds=lp_seconds,
                 objective_value=z, objective_upper=upper, n_selected_pairs=len(chosen))
        return chosen, d

    polished = {}                                    # the design POPMUSIC returned on the proof's start

    def improve_start(z_from: Fraction, rows_from: np.ndarray):
        """POPMUSIC on the proof's start, run when no search of the solve holds a design (``polish``): the design
        and upper bound the proof starts from, reported as ``start_popmusic_*``, its nodes counted in
        ``search_nodes``. A zero budget returns the start."""
        if popmusic_node_limit <= 0:
            return z_from, rows_from
        paths = np.asarray(Ypre, dtype=float)[idx]
        begin("POPMUSIC on the proof's start", subproblems=True)
        pm = popmusic.improve(pool, cut_view(z_from, rows_from), k, max_size, rows_from,
                              paths - paths.mean(axis=1, keepdims=True), int(popmusic_node_limit), progress=progress,
                              work_limit=popmusic_work)
        count_work("start_popmusic_work", pm["work"])
        say("POPMUSIC on the proof's start: %.10g -> %.10g, %d passes, %d subproblems, %s nodes",
            float(pm["start_upper"]), float(pm["upper"]), pm["passes"], pm["subproblems"], f"{pm['nodes']:,}")
        info["search_nodes"] += pm["nodes"]
        info.update(start_popmusic_start=float(pm["start_upper"]), start_popmusic_upper=float(pm["upper"]),
                    start_popmusic_passes=pm["passes"], start_popmusic_subproblems=pm["subproblems"],
                    start_popmusic_improved=pm["improved"], start_popmusic_nodes=pm["nodes"])
        rows = np.asarray(pm["rows"], dtype=np.int64)
        polished["rows"] = sorted(rows.tolist())
        return pm["upper"], rows

    def polish(z_from: Fraction, rows_from: np.ndarray, searched: bool):
        """The proof's start, and the gap the proof and the certificate close from it (``stop``). ``searched``
        says a search of this solve holds a design, so the start costs no more than that design: the proof starts
        from it as it is, and POPMUSIC waits for a proof stopped by its cap (``finish``). With no such design the
        start is the seed partition or a design handed in, and POPMUSIC improves it first (``improve_start``);
        :func:`solve_exact` gives the measurements behind the order."""
        nonlocal gap
        if not searched:
            z_from, rows_from = improve_start(z_from, rows_from)
        gap = stop(rows_from)
        return z_from, rows_from

    def stop(rows: np.ndarray):
        """The gap the proof and the certificate close: the one asked for, or with ``noise_block``, its absolute
        part raised to NOISE_SES noises of the design at ``rows`` (:mod:`.noise`), reported as ``noise_*``."""
        if noise_block is None:
            return gap
        nz = noise.design_noise(pool, rows, Ypre, noise_block, objective=objective, weights=weights,
                                unit_weights=unit_weights)
        ab = max(float(mip_abs_gap), noise.NOISE_SES * nz.se) if np.isfinite(nz.se) else float(mip_abs_gap)
        info.update(noise_se=nz.se, noise_gap=ab, noise_block=nz.block, noise_blocks=nz.blocks,
                    noise_neighbours=nz.neighbours)
        say("noise: %.6g over the closest %d of %d neighbours, %d blocks of %d periods; absolute gap %.6g",
            nz.se, nz.closest, nz.neighbours, nz.blocks, nz.block, ab)
        return (mip_rel_gap, ab)

    def finish(found: dict, solves: int, mip_secs: float, start: str, z_from: Fraction):
        """After a proof stopped by its cap: POPMUSIC on its design, then the iterative cutoff from POPMUSIC's,
        which proves the design (reported as :func:`proved` reports one) or runs out and returns it with the gap it
        certified, warning. ``z_from`` is the cutoff the stopped proof searched below. POPMUSIC is deterministic, so
        it is skipped when the proof kept the design POPMUSIC returned on its start: it would return that design
        again."""
        z_c, rows_c = _incumbent(pool, [np.asarray(found["rows"], dtype=np.int64)])
        if popmusic_node_limit > 0 and sorted(np.asarray(rows_c).tolist()) != polished.get("rows"):
            paths = np.asarray(Ypre, dtype=float)[idx]
            begin("POPMUSIC on the capped proof's design", subproblems=True)
            pm = popmusic.improve(pool, cut_view(z_c, rows_c), k, max_size, rows_c,
                                  paths - paths.mean(axis=1, keepdims=True), int(popmusic_node_limit),
                                  progress=progress, work_limit=popmusic_work)
            count_work("popmusic_work", pm["work"])
            say("POPMUSIC on the capped proof's design: %.10g -> %.10g, %d passes, %d subproblems, %s nodes",
                float(pm["start_upper"]), float(pm["upper"]), pm["passes"], pm["subproblems"], f"{pm['nodes']:,}")
            info["search_nodes"] += pm["nodes"]
            info.update(popmusic_start=float(pm["start_upper"]), popmusic_passes=pm["passes"],
                        popmusic_subproblems=pm["subproblems"], popmusic_improved=pm["improved"],
                        popmusic_nodes=pm["nodes"])
            z_c, rows_c = pm["upper"], np.asarray(pm["rows"], dtype=np.int64)
        begin("certificate")
        cert = _certify(pool, root, k, max_size, z_c, rows_c, int(certify_node_limit), progress=progress, gap=gap,
                        log=say if watch is not None else None,
                        work_limit=certify_work, threads=threads, cut=cut_at(z_c, rows_c), searched=z_from)
        count_work("certify_work", cert["work"])
        say("certificate: %s, %d rounds, %s nodes, lower bound %.10g, scout %s, closing search %s, %.2f s",
            cert["search"], cert["rounds"], f"{cert['nodes']:,}", float(cert["lower"]), cert["scout"], cert["closing"],
            cert["seconds"])
        info["search_nodes"] += cert["nodes"]
        info.update(certify_rounds=cert["rounds"], certify_nodes=cert["nodes"], certify_fitted=cert["fitted"],
                    certify_scout=cert["scout"], certify_closing=cert["closing"])
        if cert["search"] == "proved":
            info.update(search="proved", search_start=start)
            return proved(cert, solves, mip_secs)
        info["search"] = "certified"
        chosen, d = proved(cert, solves, mip_secs)
        d.update(status="certified_gap")
        limit = _ran_out(cert, certify_node_limit, certify_work)
        warnings.warn(
            f"PANGEO: the exact design of an arm of {n} markets is returned within a certified gap of "
            f"{d['mip_gap']:.2%} of its cost (dual bound {d['dual_bound']:.6g}): {limit} before the proof "
            f"finished.",
            PangeoCertifiedGapWarning, stacklevel=3)
        return chosen, d
    if backend != "auto":
        pass                                          # a MIP backend asked for by name
    elif search_node_limit > 0:
        cover.check_gap(mip_rel_gap, mip_abs_gap)
        quick = min(int(cover.SEARCH_QUICK_LIMIT), int(search_node_limit))
        begin("quick search")
        found = _search(pool, root, k, max_size, quick, progress=progress, gap=gap, cuts=cuts)
        say("quick search: %s, %s nodes over %s groups, %s, %.2f s", found["search"], f"{found['nodes']:,}",
            f"{found['kept']:,}", _design(pool, found["rows"]), found["seconds"])
        info.update(search=found["search"], search_nodes=found["nodes"])
        quick_rows = np.asarray(found["rows"], dtype=np.int64)
        if found["search"] == "proved":
            info["search_start"] = "staged"
            return proved(found, 0, 0.0)
        # the first window, searched from the quick search's design instead of solved by a MIP, and the proof from
        # the better of the two designs: at Q = 2 the window can hold the optimum where the quick design is 8.7%
        # above it (a 50-geo arm), and at Q = 3 the quick design can be the optimum where the window's best is 920.
        # Off by default (cover.WINDOW_NODE_LIMIT 0): the proof from the start search's design finds what the window
        # did there
        window_rows = np.zeros(0, dtype=np.int64)
        info["window_search"] = "off"
        if min(int(cover.WINDOW_NODE_LIMIT), int(search_node_limit)) > 0:
            window = np.union1d(np.flatnonzero(rc <= delta), seed)
            z_q, _ = _incumbent(pool, [quick_rows])
            begin("window search")
            found_w = _search_window(pool, root, window, k, max_size, _up(z_q) if z_q is not None else np.inf,
                                     min(int(cover.WINDOW_NODE_LIMIT), int(search_node_limit)), progress=progress,
                                     gap=gap, verbose=watch is not None)
            say("window search over %s groups: %s, %s nodes, %s", f"{window.size:,}", found_w.status,
                f"{found_w.nodes:,}", _design(pool, found_w.rows))
            info.update(search_nodes=info["search_nodes"] + found_w.nodes, window_search=found_w.status)
            window_rows = np.asarray(found_w.rows, dtype=np.int64)
        z_from, rows_from = _incumbent(pool, [start_rows, window_rows, quick_rows])   # a tie keeps the start
        if rows_from is None:
            # every search so far was capped and holds no design: the seed partition is one, and POPMUSIC lowers it.
            # A MIP is not asked for a start: it has no limit, and 80 minutes did not return one at 120 markets
            z_from, rows_from = _incumbent(pool, [seed])
        start = ("first_window" if rows_from is window_rows else "quick_design" if rows_from is quick_rows
                 else "seed_design" if rows_from is seed else "start_design")
        z_from, rows_from = polish(z_from, rows_from, searched=bool(quick_rows.size or window_rows.size))
        begin("proof")
        found = _search_from(pool, root, k, max_size, int(search_node_limit), z_from, rows_from,
                             progress=progress, gap=gap, work_limit=search_work, threads=threads,
                             count_split=count_split, cut=cut_at(z_from, rows_from),
                             verbose=watch is not None)
        count_work("proof_work", found["work"])
        say("proof from the %s design (%.10g): %s, %s nodes over %s groups, %.2f s", start, float(z_from),
            found["search"], f"{found['nodes']:,}", f"{found['kept']:,}", found["seconds"])
        split_report(found)
        info["search_nodes"] += found["nodes"]
        info["second_search"] = found["stage"]
        if found["search"] == "proved":
            info.update(search="proved", search_start=start)
            return proved(found, 0, 0.0)
        if certify_node_limit > 0:
            return finish(found, 0, 0.0, start, z_from)

    def upper(chosen) -> Fraction:
        """A rigorous upper bound on a design's exact cost: the sum of its groups' cost_up, in rationals."""
        rows = [column_index(tuple(sorted(pos[int(u)] for u in c["members"])), n) for c in chosen]
        return sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))

    best = last = None
    solves, mip_seconds = 0, 0.0
    while True:
        keep = np.union1d(np.flatnonzero(rc <= delta), seed)
        begin("MIP")
        chosen, d = solve(pool.candidates(keep), idx, min_pairs=k, **kw)
        solves += 1
        mip_seconds += float(d["solve_seconds"])
        say("MIP %d over %s groups: %.10g (%s), %.2f s", solves, f"{keep.size:,}", d["objective_value"],
            d.get("status"), float(d["solve_seconds"]))
        last = d
        if best is None or d["objective_value"] < best[1]["objective_value"]:
            best = (chosen, d, upper(chosen))
        margin = best[2] - Fraction(L)                 # exact: every group left out has rc_lo > delta
        if margin <= Fraction(delta) or keep.size >= len(pool):
            break
        # at most GROWTH times the groups, and never past z - L: a first design far above the optimum would
        # otherwise admit almost every group at once
        count = min(len(pool), count * GROWTH)
        delta = min(_up(margin), float(np.partition(rc, count - 1)[count - 1]))
    chosen, d, z_up = best
    z = d["objective_value"]
    d = dict(d)
    if d is not last and last.get("dual_bound") is not None:
        # the last MIP held every design cheaper than this one, so its bound bounds the optimum
        d["dual_bound"] = last["dual_bound"]
        d["mip_gap"] = (abs(z - last["dual_bound"]) / abs(z)) if z != 0 else last.get("mip_gap")
    d.update({**extra, **info, **cut_report()}, columns_solved=int(keep.size), lagrangian_bound=float(L),
             lp_value=root.lp_value,
             lp_rounds=root.rounds, mip_solves=solves, solve_seconds=mip_seconds, lp_seconds=lp_seconds,
             objective_value=float(z), objective_upper=_up(z_up), n_selected_pairs=len(chosen))
    return chosen, d
