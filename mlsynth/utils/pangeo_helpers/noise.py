"""The resolution of a PANGEO design's cost, and the gap the exact search stops at (roadmap phase 5g, item 2).

A design's cost is a sum over the estimation window's periods, so it moves with the window: two designs whose costs
differ by less than the window's own variation in that difference are designs the window cannot tell apart. The
search spends most of its nodes proving an optimum against such designs (the roadmap's design-time RCA). This module
measures that variation, the design's noise (:func:`design_noise`), and :func:`.columns.solve_exact` (``noise_block``)
raises the proof's absolute gap to :data:`NOISE_SES` noises.

The quantity. The window is one sample of the periods a design will be judged on, and the exact design is the
optimum of that sample: the setting of sample average approximation, in which the optimum of a sample estimates the
optimum of the population it is drawn from. Three results frame the quantity the noise estimates. Each holds under
conditions a panel's periods do not meet, so each is given with them.

- Mak, Morton and Wood, "Monte Carlo bounding techniques for determining solution quality in stochastic programs",
  Operations Research Letters 24 (1999) 47-56, Theorem 1 (p. 49): for an iid sample of n draws the sample's optimum
  is biased low, :math:`E z^*_n \\le z^*`; the problem "could, for example, contain integer decision variables", and
  "the conclusion of the theorem holds for any unbiased estimator" (p. 49), so it holds for a window whose cost is
  unbiased for every design's expected cost, as a stationary series' is. Their Theorem 2 (p. 50) has the bias shrink
  as n grows.
- Kleywegt, Shapiro and Homem-de-Mello, "The sample average approximation method for stochastic discrete
  optimization", SIAM J. Optim. 12 (2002) 479-502, Proposition 2.2, inequality (2.16) (p. 484): for a finite feasible
  set S, an iid sample of N realizations (p. 483) and a moment generating function finite near 0 (Assumption (A),
  p. 484), the probability that the sample's :math:`\\delta`-optimal solutions include one that is not
  :math:`\\epsilon`-optimal is at most :math:`|S \\setminus S^\\epsilon| e^{-N \\gamma(\\delta, \\epsilon)}`. By
  (2.19)-(2.21) (p. 484) the exponent is about :math:`(\\epsilon - \\delta)^2 / (2 \\sigma^2_{\\max})`, where
  :math:`\\sigma^2_{\\max}` is the largest variance of :math:`G(u(x), W) - G(x, W)`, the difference between a
  solution x that is not :math:`\\epsilon`-optimal and a solution u(x) at least :math:`\\epsilon^*` better ((2.12)-
  (2.13), p. 483): whether a sample ranks two solutions turns on the variance of their difference, and "Due to a
  positive correlation between G(x, W) and G(u(x), W), the variance of G(x, W) - G(u(x), W) tends to be smaller than
  the variance of G(x, W)" (p. 484). The sample size the bound implies, (2.23) (p. 485), they describe this way: "It
  appears that the bound (2.23) may be too conservative for practical estimates" (p. 485).
- Bayraksan and Morton, "Assessing solution quality in stochastic programs", Math. Program. Ser. B 108 (2006)
  495-514, doi:10.1007/s10107-006-0720-x, the single replication procedure (p. 499): a candidate's optimality gap is
  estimated by :math:`G_n`, the mean over one sample of the candidate's cost less the sample optimum's, with the
  one-sided interval :math:`[0, G_n + t_{n-1, \\alpha} s_n / \\sqrt n]`, their (5) (p. 499), :math:`s_n` the sample
  standard deviation of those differences. Their Theorem 1 (p. 501) gives it asymptotic coverage of at least
  :math:`1 - \\alpha` under (A1)-(A3) (p. 496: the cost continuous on the feasible set with probability one, the
  expectation of its squared supremum finite, the feasible set nonempty and compact) and iid draws. When the sample
  optimum is the candidate, :math:`G_n` and :math:`s_n` are both 0 and the interval has width 0: "For small sample
  sizes, this can happen even though the candidate solution x̂ is far from optimal" (p. 502). In their Example 1
  (p. 503) the coverage at n = 50 is about 0.760, "below the desired level of 0.90".

A panel's periods are not independent draws: sales carry trends, seasons and serial dependence. Homem-de-Mello, "On
Rates of Convergence for Stochastic Optimization Problems Under Non-I.I.D. Sampling" (the preprint dated April 14,
2006; its SIAM J. Optim. publication was not read), extends the rates of Kleywegt et al. to samples that are not iid,
but there the samples are designs the analyst draws, Latin hypercube and randomized quasi-Monte Carlo, with a finite
feasible set and his A3(i) for Theorems 2.1 and 2.2 and a unique optimum for Theorem 2.3 (p. 10), not the serial
dependence of a time series. So the four papers define the quantity the stop uses, the standard error of the cost
difference between the design and a design that competes with it, estimated on the window itself, and give the stop
no coverage level. The sources were checked on pdftotext extractions of the journal PDFs (of the preprint for
Homem-de-Mello).

Far designs. The difference is measured against designs that compete with the design, never against the design
itself: by Bayraksan and Morton's p. 502, a design compared with itself has a difference of 0 and an interval of no
width. The competitors a proof stopped at a gap has to leave unresolved are the designs within that gap of the
optimum, and they are not the design's two-market swaps: on a seasonal arm of 120 markets (Q = 2, 30 groups), six
designs within 2.84% to 7.56% of the design differed from it in 21 to 27 of their 30 groups, where a swap shares 28.
A swap's difference is a sum over the two groups it changes, a far design's over dozens, and the standard errors of
the two are not proportional: the median standard error over a design's closest tenth of swaps, the estimate this
module made before, was 1.60, 1.29, 2.54 and 1.36 times the median over its far designs on seasonal arms of 40, 60
(random walk), 60 (AR(1)) and 120 markets (42 periods, blocks of 1), and 0.60, 0.58, 0.39 and 0.43 times it on
GeoLift A/A studies 6, 5, 15 and 28 of 32 markets (the first 60 daily periods, blocks of 7), each measured end to end
by its own stop and taken as a share of its design's cost (docs/pangeo.rst, the noise stop). The swap estimate's
error has no fixed sign, so the stop measures the competitors themselves.

They are found by restarts (:func:`restarts`). Restart r kicks the design by :data:`NOISE_KICKS` [r] random
two-market swaps (:func:`kick`), each group keeping its size, and improves the kicked design by POPMUSIC
(:func:`.popmusic.improve`, seeded r) on a quarter of POPMUSIC's node and work budgets, so the four restarts spend at
most one POPMUSIC budget. The kicks grow because no one size leaves the design reliably: on GeoLift study 4, eight
restarts of 2 swaps all returned the design, 4 swaps left it once, 8 twice and 32 once; on study 6, 2 swaps gave 3
distinct designs and 32 gave 6. With the kicks 2, 4, 8 and 16 the restarts gave 2 far designs on the 40-market arm
(0.8 s), 1 on each 60-market arm (32.1 s on the random walk, 21.6 s on AR(1)), 4 on the 120-market arm (66.3 s,
the whole budget), 2 on each of GeoLift studies 6, 5, 15 and 28 (0.3 to 10.9 s) and none on study 4. A quarter of
the budget is more than the restarts need at 60 markets: a thirty-second still ended within the band, with standard
errors close to those of the full budget, and a hundred-and-twenty-eighth did not. The four restarts are
independent, so with ``threads`` they run at once; on 60-market restarts 2 threads ran them 1.85 times as fast and 3
threads 2.77 times, with the same designs.

The band. A far design is a design the restarts returned, other than the design, each counted once, whose cost is
no further above the design's cost z than the root bound L (:func:`.columns.root_lp`, a rigorous lower bound on
the optimum) is below it: :math:`c(x) - z \\le \\max(z - L, 0)` (:func:`far_designs`). The optimum lies in
:math:`[L, z]`, so a design within the band is no further from the design than the optimum may be, and a design
cheaper than the design is always in it. When a restart returns a design cheaper than the design, the exact search
starts its proof from it (:func:`.columns.solve_exact`): on GeoLift study 5 a restart returned the optimum, 1.58% below
the design POPMUSIC had returned on the proof's start, which the swap estimate's stop returned as its design.

Standard error. Each group keeps the split it has on the whole window. The window's first :math:`B \\cdot L` periods
are cut into :math:`B = \\lfloor T / L \\rfloor` blocks of :math:`L` consecutive periods (``block``), the trailing
:math:`T - BL` periods kept in every fit. Leaving out block :math:`b`, each group's gap is refit on the periods left,
its level removed there, and its residual sum of squares scaled to the whole window, by :math:`T / (T - L)` (by the
weights' total over the periods left, for ``weighted``; an ``r2`` cost is a ratio of two such sums and is not
scaled). That gives :math:`B` recomputations :math:`d_b` of the difference :math:`D = c(x) - z`, and the jackknife
standard error

.. math::

   \\mathrm{se}(D) = \\Big(\\frac{B - 1}{B} \\sum_b (d_b - \\bar d)^2\\Big)^{1/2},

each block left out in turn, the spread of the recomputations scaled by :math:`(B - 1) / B` (for a mean it is the
sample's :math:`s / \\sqrt B`, :func:`jackknife_se`). Blocks of consecutive periods keep a block's serial dependence
inside it. A covariate term does not vary with the periods, so it shifts every :math:`d_b` by the same amount and the
refit leaves it out. A group the two designs share adds the same refit to both, so :math:`d_b` is summed over the
groups they do not share: the shared ones cancel exactly instead of to rounding.

The design's noise is the median of those standard errors over its far designs. The median keeps one far design
holding a poor group from setting the gap: on the GeoLift studies the far designs' standard errors spread over a
factor of about 2, and the costlier designs often had the larger ones. With no far design (a design of one group, the
restarts all returning the design, or POPMUSIC switched off) there is no noise and the search keeps the gap asked
for; on arms of at most :data:`.popmusic.ALPHA` markets POPMUSIC makes no pass, and the kicked designs themselves are
the far designs when they are within the band.

Every refit is computed from the centred data in two passes (CLAUDE.md invariant 9): the markets' paths with their
levels removed, the gap formed from them, and its level removed again over the periods left before the squares are
summed. The refit is never formed from block totals of the full-window residuals, :math:`(S - s_2) - s_1^2 / (T -
L)`, which subtracts a block's share of the sum of squares from the whole. Each :math:`d_b` is a correctly rounded
sum (:func:`math.fsum`) of the refits of the groups the designs do not share. The band is decided on the pool's
costs, each design's sum correctly rounded: a design within rounding of the band's edge may fall on either side,
which changes the designs the median is over and no bound the search proves. The design the search returns is within
the gap it closed of the optimum whatever the noise is, because the proof's bounds are rigorous.

The stop (:func:`.columns.solve_exact`, ``noise_block``) raises the search's absolute gap to :data:`NOISE_SES` noises,
about the two-sided 5% point of the normal distribution (1.96) in units of the standard error.

The order. The noise can only shorten the proof, by widening the gap it closes, and the restarts that measure it cost
up to a whole POPMUSIC budget however cheap the proof is. Run before every proof, they made the stop dearer than the
exact solve wherever the proof was cheap. On twenty markets of a random walk (24 periods, blocks of 4) the exact
solve visits 93,101 groups, 69,181 in POPMUSIC on the proof's start and 23,920 in the proof; the stop visited
12,186,386 for the same design, 12,117,205 of them in the restarts, each a POPMUSIC from the design kicked to 2.18 to
4.66 times its cost. The restarts' visits were 0.37 to 175 times POPMUSIC's on the proof's start on the bench arms,
and 21 to 460 times (median 155) on 72 scanned panels. The cheaper designs the stop returned on some arms came from
the same restarts, found after their POPMUSIC had entered the band, each by less than one noise: 0.80%, 1.58% and
1.74% of the design's cost, against noises of 6.72%, 3.18% and 10.10%.

So the stop runs the proof first, on a budget: the probe, the proof from POPMUSIC's design at the gap asked for, on
:data:`NOISE_PROBE` times the group visits POPMUSIC took on that design, and on no more than one restart's share of
``popmusic_work_limit`` or than ``search_work_limit`` (:func:`.columns.solve_exact`). A probe that proves the design
ends the run, and the run is the exact solve visit for visit: the probe is the exact proof held to a budget, and a
tree checks its budget only before it places a node (:func:`.vtree.search`), so a proof that ends within the budget,
or whose last node crosses it, is the same tree. The noise is then not measured (``noise_se`` NaN). The exact proof
visited no more groups than POPMUSIC on 64 of the 72 scanned panels (0.008 to 4.24 times POPMUSIC's visits, median
0.42), so the probe proves there; at 2, 4 and 8 times POPMUSIC's visits it would on 68, 71 and 72.

A probe that runs out changes nothing the run without it measures: the restarts kick the design POPMUSIC returned,
not the probe's, so the far designs and the noise are those of the run without the probe, and the proof starts from
the cheaper of the restarts' design and the probe's (a tie keeps the restarts'), at the noise's gap. Such a run cost
the run without the probe plus the probe's visits at most on every panel measured; that a proof from a design no
worse, at the same gap, visits no more groups is what the tree's pruning against its incumbent gives, and nothing
here proves it for every tree. Where the probe runs out the stop can still cost more than the exact solve: on the 8
scanned panels whose proof outran POPMUSIC's visits, the restarts-first stop visited 15 to 44 million groups against
the exact solve's 0.17 to 1.40 million. A share of 0 runs the restarts before any proof, as the stop did before the
probe. With no POPMUSIC visit on the start (POPMUSIC switched off, or an arm of at most :data:`.popmusic.ALPHA`
markets) there is no probe.

Two other orders were measured and not taken. Ending each restart once its POPMUSIC entered the band cut the
restarts' visits by 2 to 90% on six arms, but lost the cheaper designs the restarts found after that and moved the
noise by -17% to +63%. Holding the restarts to the probe's
visits lost GeoLift study 6's saving: held, they found no far design and the proof ran exact, and the stop visited
89.5 million groups against 36.4 million with the restarts in full (the exact solve: 87.2 million).
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError
from . import columns, cover, popmusic, vtree

#: The stop: the search's absolute gap is raised to this many noises, the smallest difference the window resolves.
NOISE_SES = 2
#: The random two-market swaps each restart kicks the design by, one restart a kick (module docstring, Far designs).
NOISE_KICKS = (2, 4, 8, 16)
#: The restarts, one a kick; they share one POPMUSIC budget.
NOISE_RESTARTS = len(NOISE_KICKS)
#: The probe's group visits, as a multiple of those POPMUSIC took on the proof's start (module docstring, The order);
#: 0 runs the restarts before any proof.
NOISE_PROBE = 1

_OBJECTIVES = ("ss_res", "r2", "weighted")
#: The R^2 denominator below which a cost is the residual alone, as :func:`.parallelism.split_cost` scores it.
_EPS = 1e-12


@dataclass(frozen=True)
class DesignNoise:
    """A design's noise (:func:`design_noise`).

    Attributes
    ----------
    se : float
        The median, over the far designs, of the jackknife standard error of the cost difference between a far
        design and the design; NaN with no far design, or when a block leaves a refit with no weight.
    block : int
        Periods per block left out.
    blocks : int
        Blocks, ``T // block``.
    designs : int
        Far designs the median is over.
    ses : tuple of float
        Each far design's standard error, in the order the far designs were first given.
    """

    se: float
    block: int
    blocks: int
    designs: int
    ses: Tuple[float, ...]


@dataclass(frozen=True, eq=False)
class Restarts:
    """The restarts from a design (:func:`restarts`).

    Attributes
    ----------
    designs : tuple of numpy.ndarray
        Each restart's design, sorted int64 rows of the pool, in restart order.
    kicks : tuple of int
        Each restart's swaps, :data:`NOISE_KICKS` (empty with no budget).
    nodes : int
        Groups POPMUSIC's trees placed, every restart's.
    work : int
        Group visits of those trees (:func:`.vtree.search`).
    seconds : float
        Wall time of the restarts.
    """

    designs: Tuple[np.ndarray, ...]
    kicks: Tuple[int, ...]
    nodes: int
    work: int
    seconds: float


def check_probe(share) -> int:
    """``share`` (:data:`NOISE_PROBE`) as a non-negative int, or raise
    :class:`~mlsynth.exceptions.MlsynthConfigError` naming it."""
    if isinstance(share, (bool, np.bool_)) or not isinstance(share, (int, np.integer)) or share < 0:
        raise MlsynthConfigError(f"NOISE_PROBE must be a non-negative integer; got {share!r}.")
    return int(share)


def check_block(block, T: int, objective: str = "ss_res") -> int:
    """``block`` as an int, refused unless it is a positive integer leaving at least two blocks of ``T`` periods
    under an objective with a time path."""
    if isinstance(block, (bool, np.bool_)) or not isinstance(block, (int, np.integer)) or block < 1:
        raise MlsynthConfigError(f"noise_block must be a positive integer (periods per block); got {block!r}.")
    if objective not in _OBJECTIVES:
        raise MlsynthConfigError(
            f"noise_block needs a cost summed over periods; objective={objective!r} is a squared difference of "
            f"totals, which the refit cannot leave a block out of (objective must be one of {list(_OBJECTIVES)}).")
    if T // int(block) < 2:
        raise MlsynthDataError(
            f"noise_block={int(block)} leaves fewer than two blocks in a window of {T} periods; the jackknife needs "
            f"at least two blocks.")
    return int(block)


def _gaps(pool: columns.ColumnPool, rows, A: np.ndarray, u: np.ndarray):
    """Each group's gap on its split, formed from the centred paths ``A`` (one row per pool position), and half A's
    mean path, both ``(len(rows), T)``."""
    rows = np.asarray(rows, dtype=np.int64)
    G = np.zeros((rows.size, A.shape[1]))
    H = np.zeros((rows.size, A.shape[1]))
    for i, r in enumerate(rows):
        pos = pool.members[r][pool.members[r] >= 0]
        mask = int(pool.side_a[r])
        ina = np.array([(mask >> p) & 1 for p in range(pos.size)], dtype=bool)
        uu = u[pos]
        ca = uu[ina] / uu[ina].sum()
        H[i] = ca @ A[pos[ina]]
        G[i] = H[i] - (uu[~ina] / uu[~ina].sum()) @ A[pos[~ina]]
    return G, H


def _ssr(X: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
    """Each row's residual sum of squares about its level (weighted, with ``w``, whose total is positive), in two
    passes."""
    if w is None:
        R = X - X.mean(axis=1, keepdims=True)
        return np.einsum("ij,ij->i", R, R)
    R = X - (X @ w / float(w.sum()))[:, None]
    return np.einsum("ij,ij,j->i", R, R, w)


def refit_costs(pool: columns.ColumnPool, rows: Sequence[int], Ypre: np.ndarray, block: int, *,
                objective: str = "ss_res", weights: Optional[np.ndarray] = None,
                unit_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """``(len(rows), T // block)``: each group's cost on its whole-window split, refit on the periods outside each
    block and scaled to the whole window, without the covariate term (module docstring). ``Ypre`` and
    ``unit_weights`` are indexed by panel row, as :func:`.columns.score_columns` takes them."""
    Y = np.asarray(Ypre, dtype=float)[pool.unit_indices]
    T = Y.shape[1]
    block = check_block(block, T, objective)
    w = np.asarray(weights, dtype=float) if objective == "weighted" else None
    if w is None:
        A = Y - Y.mean(axis=1, keepdims=True)
    else:
        A = Y - (Y @ w / float(w.sum()))[:, None]
    u = np.ones(Y.shape[0]) if unit_weights is None else np.asarray(unit_weights, dtype=float)[pool.unit_indices]
    G, H = _gaps(pool, rows, A, u)
    B = T // block
    out = np.empty((G.shape[0], B))
    for b in range(B):
        keep = np.ones(T, dtype=bool)
        keep[b * block:(b + 1) * block] = False
        if objective == "r2":                      # a ratio, as split_cost scores it on the periods left
            s, st = _ssr(G[:, keep], None), _ssr(H[:, keep], None)
            out[:, b] = np.where(st > _EPS, s / np.where(st > _EPS, st, 1.0), s)
        elif w is None:
            out[:, b] = _ssr(G[:, keep], None) * (T / keep.sum())
        else:
            wk = w[keep]
            Wk = float(wk.sum())
            out[:, b] = _ssr(G[:, keep], wk) * (float(w.sum()) / Wk) if Wk > 0.0 else np.nan
    return out


def _members(row: int, n: int):
    """The group at ``row`` of a complete pool of ``n`` markets: the inverse of :func:`.columns.column_index`."""
    m = 2
    while row >= math.comb(n, m):
        row -= math.comb(n, m)
        m += 1
    out, x = [], 0
    for k in range(m, 0, -1):
        while math.comb(n - x - 1, k - 1) <= row:
            row -= math.comb(n - x - 1, k - 1)
            x += 1
        out.append(x)
        x += 1
    return out


def jackknife_se(d: np.ndarray):
    """The jackknife standard error of a statistic from its ``B`` leave-one-out recomputations, the last axis of
    ``d``: one per row of a two-dimensional ``d``."""
    d = np.asarray(d, dtype=float)
    B = d.shape[-1]
    return np.sqrt((B - 1) / B * ((d - d.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1))


def _check_pool(pool: columns.ColumnPool, who: str) -> None:
    if not pool.complete:
        raise ValueError(f"{who} needs a complete pool, every group at its column_index row.")


def _check_bound(bound) -> float:
    """``bound`` as a finite float, refused otherwise: the band of :func:`far_designs` is measured from it."""
    try:
        b = float(bound)
    except (TypeError, ValueError):
        raise ValueError(f"the root bound must be a finite number; got {bound!r}.") from None
    if not math.isfinite(b):
        raise ValueError(f"the root bound must be a finite number; got {bound!r}.")
    return b


def _cost(pool: columns.ColumnPool, rows) -> float:
    """A design's cost: the correctly rounded sum of its groups' costs."""
    return math.fsum(float(pool.cost[int(r)]) for r in rows)


def kick(rows: Sequence[int], n: int, swaps: int, rng: np.random.Generator) -> np.ndarray:
    """The design at ``rows`` of a complete pool of ``n`` markets after ``swaps`` random two-market swaps, as sorted
    int64 rows. Each swap draws two of the design's groups and one market of each from ``rng`` and trades the two
    markets, so every group keeps its size and the design stays an exact cover of as many groups. A design of one
    group has no swap to make and is returned as it is, as is any design with ``swaps`` 0."""
    if isinstance(swaps, (bool, np.bool_)) or not isinstance(swaps, (int, np.integer)) or swaps < 0:
        raise ValueError(f"swaps must be a non-negative integer; got {swaps!r}.")
    groups = [_members(int(r), n) for r in rows]
    if len(groups) >= 2:
        for _ in range(int(swaps)):
            i, j = (int(x) for x in rng.choice(len(groups), size=2, replace=False))
            a, b = int(rng.integers(len(groups[i]))), int(rng.integers(len(groups[j])))
            groups[i][a], groups[j][b] = groups[j][b], groups[i][a]
    return np.array(sorted(columns.column_index(sorted(g), n) for g in groups), dtype=np.int64)


def restarts(pool: columns.ColumnPool, root, k: int, Q: int, rows: Sequence[int], paths: np.ndarray, *,
             node_limit: int, work_limit: Optional[int], threads: Optional[int] = None,
             progress: Optional[np.ndarray] = None, report: Optional[Callable] = None) -> Restarts:
    """The restarts from the design at ``rows`` of the complete ``pool`` (module docstring, Far designs): restart r
    kicks the design by ``NOISE_KICKS[r]`` swaps drawn from ``numpy.random.default_rng(r)`` (:func:`kick`) and runs
    :func:`.popmusic.improve` from the kicked design with seed r, ``root``, ``k``, ``Q`` and ``paths`` as POPMUSIC
    takes them, on ``max(1, node_limit // NOISE_RESTARTS)`` nodes and ``max(1, work_limit // NOISE_RESTARTS)`` group
    visits (no work limit with None), so the restarts together spend at most one POPMUSIC budget. A ``node_limit``
    of 0 runs none, as it skips POPMUSIC.

    ``threads`` (None, or a positive int) runs the restarts on that many threads at once; each restart's draws and
    seed are its own, so the designs and counts are the serial ones. Run serially, every tree writes its counts to
    ``progress`` (:func:`.cover.new_progress`) as it runs; on threads, which would write to it at once, the trees
    run without it and the restarts' nodes are added to its total when they end, so the total counts them either way.
    ``report(r, kick, design, nodes, work, seconds)``, when given, is called as each restart finishes, from the
    calling thread."""
    _check_pool(pool, "restarts")
    if isinstance(node_limit, (bool, np.bool_)) or not isinstance(node_limit, (int, np.integer)) or node_limit < 0:
        raise MlsynthConfigError(f"the restarts' node_limit must be a non-negative integer; got {node_limit!r}.")
    work_limit = vtree.check_work_limit("the restarts' work_limit", work_limit)
    threads = vtree.check_threads("the restarts' threads", threads)
    if node_limit == 0:
        return Restarts((), (), 0, 0, 0.0)
    t0 = time.perf_counter()
    R = NOISE_RESTARTS
    per = max(1, int(node_limit) // R)
    per_work = None if work_limit is None else max(1, work_limit // R)
    n = int(pool.unit_indices.size)
    parallel = threads is not None and threads > 1

    def one(r: int) -> dict:
        start = kick(rows, n, NOISE_KICKS[r], np.random.default_rng(r))
        return popmusic.improve(pool, root, k, Q, start, paths, per, seed=r, work_limit=per_work,
                                progress=None if parallel else progress)

    out: List[Optional[dict]] = [None] * R

    def done(r: int, pm: dict) -> None:
        out[r] = pm
        if report is not None:
            report(r, NOISE_KICKS[r], np.sort(np.asarray(pm["rows"], dtype=np.int64)), int(pm["nodes"]),
                   int(pm["work"]), float(pm["seconds"]))
    if parallel:
        with ThreadPoolExecutor(max_workers=min(threads, R)) as ex:
            futures = {ex.submit(one, r): r for r in range(R)}
            for f in as_completed(futures):
                done(futures[f], f.result())
    else:
        for r in range(R):
            done(r, one(r))
    nodes = sum(int(pm["nodes"]) for pm in out)
    if parallel and progress is not None:
        progress[cover.P_TOTAL] += nodes
    return Restarts(tuple(np.sort(np.asarray(pm["rows"], dtype=np.int64)) for pm in out), NOISE_KICKS, nodes,
                    sum(int(pm["work"]) for pm in out), time.perf_counter() - t0)


def far_designs(pool: columns.ColumnPool, rows: Sequence[int], designs, bound) -> List[np.ndarray]:
    """The far designs of the design at ``rows`` of the complete ``pool`` among ``designs`` (module docstring, The
    band): each design of the list that is not the design, once, in the order first given, whose cost is at most
    ``max(z - bound, 0)`` above the design's cost z, ``bound`` a rigorous lower bound on the optimum. Each is
    returned as sorted int64 rows."""
    _check_pool(pool, "far_designs")
    bound = _check_bound(bound)
    own = tuple(sorted(int(r) for r in rows))
    z = _cost(pool, own)
    width = max(z - bound, 0.0)
    seen, out = {own}, []
    for x in designs:
        key = tuple(sorted(int(r) for r in x))
        if key in seen:
            continue
        seen.add(key)
        if _cost(pool, key) - z <= width:
            out.append(np.asarray(key, dtype=np.int64))
    return out


def design_noise(pool: columns.ColumnPool, rows: Sequence[int], designs, Ypre: np.ndarray, block: int, *,
                 bound: float, objective: str = "ss_res", weights: Optional[np.ndarray] = None,
                 unit_weights: Optional[np.ndarray] = None) -> DesignNoise:
    """The noise of the design at ``rows`` of a complete ``pool`` (module docstring): the median, over its far
    designs among ``designs`` (:func:`far_designs`, against the rigorous lower bound ``bound``), of the jackknife
    standard error of the difference between a far design's cost and the design's, each block of ``block`` periods
    left out in turn and the groups the two do not share refit (:func:`refit_costs`). ``Ypre``, ``weights`` and
    ``unit_weights`` are those the pool was scored with."""
    Y = np.asarray(Ypre)
    T = Y.shape[1]
    block = check_block(block, T, objective)
    _check_pool(pool, "design_noise")
    far = far_designs(pool, rows, designs, bound)
    B = T // block
    if not far:
        return DesignNoise(math.nan, block, B, 0, ())
    own = {int(r) for r in rows}
    sides = [(sorted(set(x.tolist()) - own), sorted(own - set(x.tolist()))) for x in far]
    used = sorted({g for plus, minus in sides for g in plus + minus})
    at = {g: i for i, g in enumerate(used)}
    R = refit_costs(pool, np.asarray(used, dtype=np.int64), Y, block, objective=objective, weights=weights,
                    unit_weights=unit_weights)
    ses = []
    for plus, minus in sides:
        d = np.array([math.fsum([float(R[at[g], b]) for g in plus] + [-float(R[at[g], b]) for g in minus])
                      for b in range(B)])
        ses.append(float(jackknife_se(d)))
    se = float(np.median(ses)) if all(math.isfinite(s) for s in ses) else math.nan
    return DesignNoise(se, block, B, len(far), tuple(ses))
