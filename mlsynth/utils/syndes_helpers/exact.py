"""The exact two-way SYNDES backend: search treated sets, not branch-and-bound.

:mod:`mlsynth.utils.syndes_helpers.gram` shows that naming the treated set
removes every binary from the two-way global MIP, leaving a convex program in
``G = Y'Y / T``, and gives a closed form for a relaxation of it,

    lb(S) = 4 alpha / (sigma' R sigma),

which lower-bounds ``f(S)`` always and equals it whenever the dropped sign
conditions turn out to be slack. :mod:`mlsynth.utils.syndes_helpers.partition`
solves ``f(S)`` for a batch of treated sets when they do bind.

This module is the outer search those two make cheap. One matrix product scores
every candidate design; the rows the closed form settles are solved outright and
supply an incumbent; every design whose bound clears that incumbent is discarded
soundly; only the survivors reach the iterative solver. On the panels used to
develop it, that leaves nought or one design out of thousands.

What the search buys over branch-and-bound is a change in the price of a
candidate, not in the complexity class. Choosing ``S`` is still hard -- ranking
designs by the bound is a cardinality-constrained max-cut. But a candidate costs
one row of a matrix product instead of a node with an LP relaxation, and the
panel length drops out entirely after the Gram step, so a long panel costs no
more per design than a short one. Above ``candidate_limit`` admissible designs,
enumeration stops being affordable and the sets are searched by the certified
branch and bound of :mod:`~.branch`, which returns the same optimum.

Restrictions on the assignment are predicates on the treated set, and they split
in two. Forced units, forbidden units and stratum quotas are structural: they
decide which candidates exist, so
:mod:`mlsynth.utils.syndes_helpers.enumeration` builds candidates inside them and
counts the result exactly. That count is what ``candidate_limit`` is measured
against, so an instance with most of its units forbidden is enumerated on the
designs it has instead of the designs it would have had. Conflict pairs, a cost
budget and the pool's no-good sets do not decompose over a group, so they stay
tests on a finished candidate and cannot lower the count.

``donor_exclusion`` is refused outright: it ties the control weights to which
units are treated, so the closed form's matrix would differ per candidate and the
batch product would not hold.

Treatment and control trade places without changing the objective: ``u -> -u``
maps the designs that treat ``S`` onto those that treat its complement, so
``f(S) = f(S^c)`` (#838). When every restriction admits a set exactly when it
admits the complement (:meth:`SubsetFilter.is_mirrored`), the search keeps one of
each pair. With ``K=None`` it searches the sizes ``1 .. N // 2`` and returns the
design with fewer treated units; at ``K = N / 2`` it searches the designs that
treat :data:`MIRROR_UNIT`, half of them; and the pool there excludes a design's
complement with the design. A restriction that names a side turns this off.

Where ``G + lam I`` is singular to working precision (``lam = 0`` on a panel with
fewer periods than units, or a unit that is an exact combination of others), the
closed form needs an inverse that does not exist, and so do the branch and
bound's node bounds.
Projected gradient needs only a positive semidefinite matrix, so the search then
prices every admissible set, up to :data:`PRICE_ALL_LIMIT`. Two facts keep that
affordable and certified. ``f(S) >= 0``, so a set priced at zero, to the rounding
of its terms, is optimal and ends the search; with fewer periods than units such
a set is the common case. Otherwise every set carries a Frank-Wolfe gap, so
``value - gap`` bounds it below; the sets whose bound is still under the
incumbent are priced again exactly, by an active-set fit (:func:`_price_exactly`),
and so is the design, which is certified when it is within ``1e-8`` of the
smallest bound left.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations
from math import comb
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import warnings

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthEstimationError
from ..search_skeleton import check_work_limit
from ..fast_scm_helpers.structure import IndexSet
from .enumeration import SearchSpace
from .noise import DesignNoise, NoiseStop
from .gram import (
    BoundEngine,
    TwoWayProblem,
    maxcut_candidates,
    signs_from_subsets,
)
from ..solvers.active_set import solve_simplex_qp
from .optimization import SYNDESSolveWarning
from .partition import solve_partition_batch, split_indices
from .structures import SYNDESDesign

#: Above this many candidate designs, enumeration stops being affordable and the
#: sets are searched by the branch and bound of :mod:`~.branch`.
CANDIDATE_LIMIT = 20_000_000

#: Seconds of work, in the branch and bound's cost model, that it may do at one
#: size above the candidate limit before it stops and reports its gap. The model
#: counts sets priced, bounds, lift evaluations and certificates, never a clock;
#: calibrated on one thread (#845), a modelled second took 0.89 to 1.07 seconds
#: of the clock on six searches at 30 to 40 units. The searches the docs report
#: at forty units with ten treated do about 60 modelled seconds; the default is
#: twice that.
WORK_LIMIT = 120.0

#: Designs generated and scored per chunk while streaming. It changes no result.
#: Scoring builds an ``(N, CHUNK)`` sign matrix; at 200,000 sets and 40 units that
#: is 64 MB, past the cache, and a set cost 2.0 µs against 0.8 µs at 20,000.
CHUNK = 20_000

#: A design is certified when its value is within this fraction of the lower
#: bound, or within the rounding of zero.
CERTIFY_RTOL = 1e-8

#: Admissible sets the search prices without finding one at zero before it stops,
#: where ``G + lam I`` is singular and no bound can be formed. A first-pass fit
#: there ran to its iteration cap at 5 to 10 ms a set at 20 to 40 units, so this
#: is about 20 s at 40.
PRICE_ALL_LIMIT = 2_000

#: Sets priced per batch on that path. A zero in a batch ends the search.
SINGULAR_CHUNK = 256

#: The unit every design at ``K = N / 2`` treats when the restrictions are
#: mirrored: of a design and its complement, which have that size and the same
#: value, exactly one treats it. The enumeration lists the sets that treat unit 0
#: first, so below the candidate limit it returned these designs already.
MIRROR_UNIT = 0

#: Projected-gradient iterations for the first pass over every set. The sets
#: whose lower bound is still under the incumbent after it are priced exactly
#: (:func:`_price_exactly`): 40,000 more iterations had closed one panel's gap to
#: 4e-13 and left another's at 1e-4 of the value, since the gap closes at a rate
#: set by the conditioning of ``M``.
FIRST_PASS_ITERATIONS = 4_000


class _NoFeasibleDesign(MlsynthEstimationError):
    """No treated set satisfies the restrictions at this size.

    The one failure that means a search is exhausted: ``K=None`` skips the size,
    and the pool stops. Every other failure reaches the caller.
    """


def _ill_conditioned(engine: BoundEngine, why: str) -> MlsynthEstimationError:
    return MlsynthEstimationError(
        "the two-way Gram matrix is too ill-conditioned for a bound "
        f"(cond(M) = {engine.condition:.3e}): the problem on contrasts is singular "
        f"to working precision, so the search prices sets one by one, and {why}. "
        "This happens when lam approaches zero on a panel with fewer pre-periods "
        "than units, or with a unit that is an exact combination of others. "
        "Raise lam or add pre-treatment periods.")


def _no_feasible_design() -> "_NoFeasibleDesign":
    return _NoFeasibleDesign(
        "SYNDES found no feasible design: the active restrictions "
        "(forced/forbidden units, spillover/adjacency conflict, stratum "
        "quotas, cost budget) are jointly unsatisfiable for the requested K. "
        "Relax the restrictions or reduce K.")


def _zero_floor(problem: TwoWayProblem) -> float:
    """The rounding of a computed ``u'Mu`` for a design.

    ``|u|'|M||u| <= |u|_1^2 max|M| = 4 max|M|`` for a contrast of two simplex
    weight vectors, so a computed value is known to about ``eps`` times that; a
    value below 64 times it is zero to the rounding of its terms. It scales with
    ``M``, so the same design stops the search whatever the units of ``Y``.
    """
    return 256.0 * float(np.finfo(float).eps) * float(np.abs(problem.M).max())


# ----------------------------------------------------------------------
# candidate generation
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class SubsetFilter:
    """Predicates on the treated set, applied while candidates are generated.

    Every restriction the two-way design supports is a statement about which
    units are treated, so each is a test on a candidate, not a constraint handed
    to a solver.
    """

    forced_in: frozenset = frozenset()
    forbidden: frozenset = frozenset()
    conflict_pairs: Tuple[Tuple[int, int], ...] = ()
    strata: Tuple[Tuple[Tuple[int, ...], Optional[int], Optional[int]], ...] = ()
    costs: Optional[np.ndarray] = None
    budget: Optional[float] = None
    forbidden_sets: Tuple[frozenset, ...] = ()

    @classmethod
    def build(
        cls,
        restrictions: Optional[Any] = None,
        costs: Optional[np.ndarray] = None,
        budget: Optional[float] = None,
        forbidden_sets: Optional[Sequence[np.ndarray]] = None,
        N: Optional[int] = None,
    ) -> "SubsetFilter":
        """Assemble the predicate set, validating cost inputs.

        Raises
        ------
        MlsynthConfigError
            If ``costs`` and ``budget`` are not supplied together, if ``costs``
            has the wrong length or a negative entry, if ``budget`` is not
            positive, or if ``restrictions`` carries a donor exclusion.
        """
        if restrictions is not None and getattr(restrictions, "donor_exclusion", None):
            raise MlsynthConfigError(
                "donor exclusions are not supported by the exact two-way backend: "
                "they tie the control weights to which units are treated, so the "
                "design cannot be scored as a function of the treated set alone. "
                "Drop the donor rules, or use mode='one_way_global' / 'per_unit'."
            )
        if (costs is None) != (budget is None):
            raise MlsynthConfigError(
                "costs and budget must be supplied together (or both None).")

        cost_vec = None
        if costs is not None:
            cost_vec = np.asarray(costs, dtype=float).reshape(-1)
            if N is not None and cost_vec.shape[0] != N:
                raise MlsynthConfigError(
                    f"costs must have length N={N}; got {cost_vec.shape[0]}.")
            if np.any(cost_vec < 0):
                raise MlsynthConfigError("costs must be non-negative.")
            if float(budget) <= 0:
                raise MlsynthConfigError("budget must be strictly positive.")

        return cls(
            forced_in=frozenset(int(i) for i in getattr(restrictions, "forced_in", ())),
            forbidden=frozenset(int(i) for i in getattr(restrictions, "forbidden", ())),
            conflict_pairs=tuple(
                (int(i), int(j)) for i, j in getattr(restrictions, "conflict_pairs", ())),
            strata=tuple(
                (tuple(int(m) for m in members), lo, hi)
                for members, lo, hi in getattr(restrictions, "strata", ())),
            costs=cost_vec,
            budget=None if budget is None else float(budget),
            forbidden_sets=tuple(
                frozenset(int(i) for i in np.asarray(fs).reshape(-1))
                for fs in (forbidden_sets or []) if np.asarray(fs).size),
        )

    @property
    def is_empty(self) -> bool:
        return not (self.forced_in or self.forbidden or self.conflict_pairs
                    or self.strata or self.costs is not None or self.forbidden_sets)

    def is_mirrored(self, N: int) -> bool:
        """Whether the filter admits a treated set exactly when it admits the
        complement in ``range(N)``, so a design and its mirror stand or fall
        together (#838).

        Forced and forbidden units, conflict pairs and a budget each name a side.
        A quota ``(lo, hi)`` on a stratum ``M`` holds for the complement as
        ``(|M| - hi, |M| - lo)``, so it is mirrored when the two agree, and the
        excluded sets are mirrored when each one's complement is excluded too.
        The test is sufficient, not necessary: a budget every set meets reads as
        a side named.
        """
        if self.forced_in or self.forbidden or self.conflict_pairs or self.costs is not None:
            return False
        for members, lower, upper in self.strata:
            size = len(set(members))
            lo = 0 if lower is None else min(max(int(lower), 0), size)
            hi = size if upper is None else min(max(int(upper), 0), size)
            if lo + hi != size:
                return False
        everyone = frozenset(range(N))
        return all(everyone - fs in self.forbidden_sets for fs in self.forbidden_sets)

    def mirrored_at(self, N: int, K: int, mirrored: bool) -> "SubsetFilter":
        """The filter a size-``K`` search applies: at ``K = N / 2``, when the
        filter is mirrored, the designs that treat :data:`MIRROR_UNIT`, one of
        each design and its complement; otherwise the filter itself."""
        if mirrored and 2 * K == N:
            return replace(self, forced_in=frozenset({MIRROR_UNIT}))
        return self

    def accepts(self, subset: Tuple[int, ...]) -> bool:
        """Whether a candidate treated set satisfies every predicate."""
        chosen = frozenset(subset)
        if not self.forced_in <= chosen:
            return False
        if chosen & self.forbidden:
            return False
        for i, j in self.conflict_pairs:
            if i in chosen and j in chosen:
                return False
        for members, lower, upper in self.strata:
            inside = len(chosen.intersection(members))
            if lower is not None and inside < lower:
                return False
            if upper is not None and inside > upper:
                return False
        if self.costs is not None:
            if float(self.costs[list(subset)].sum()) > self.budget + 1e-9:
                return False
        if chosen in self.forbidden_sets:
            return False
        return True

    def accepts_rows(self, rows: np.ndarray) -> np.ndarray:
        """:meth:`accepts` on every row of a ``(B, K)`` block, as a mask."""
        rows = np.asarray(rows, dtype=np.int64)
        B = rows.shape[0]
        named = [rows.max(initial=-1)]
        named += [max(self.forced_in, default=-1), max(self.forbidden, default=-1)]
        named += [max(p) for p in self.conflict_pairs]
        named += [max(m, default=-1) for m, _, _ in self.strata]
        named += [max(fs, default=-1) for fs in self.forbidden_sets]
        member = np.zeros((B, int(max(named)) + 1), dtype=bool)
        np.put_along_axis(member, rows, True, axis=1)
        ok = np.ones(B, dtype=bool)
        for u in self.forced_in:
            ok &= member[:, u]
        for u in self.forbidden:
            ok &= ~member[:, u]
        for i, j in self.conflict_pairs:
            ok &= ~(member[:, i] & member[:, j])
        for members, lower, upper in self.strata:
            inside = member[:, list(members)].sum(axis=1)
            if lower is not None:
                ok &= inside >= lower
            if upper is not None:
                ok &= inside <= upper
        if self.costs is not None:
            ok &= self.costs[rows].sum(axis=1) <= self.budget + 1e-9
        for fs in self.forbidden_sets:
            if len(fs) == rows.shape[1]:
                ok &= ~member[:, sorted(fs)].all(axis=1)
        return ok


def with_complements(sets: np.ndarray, N: int) -> np.ndarray:
    """The rows of ``sets``, sorted, followed by their complements in
    ``range(N)``. At ``K = N / 2`` a seed's complement is a design of the same
    size and value, and the one a mirrored search admits when the seed does not
    treat :data:`MIRROR_UNIT`. A row that repeats a unit or names one outside
    ``range(N)`` has no complement of its size and is left to the caller's
    checks."""
    sets = np.sort(np.atleast_2d(np.asarray(sets, dtype=np.int64)), axis=1)
    k = sets.shape[1]
    if 2 * k != N:
        return sets
    whole = ((sets >= 0) & (sets < N)).all(axis=1)
    whole[whole] = (np.diff(sets[whole], axis=1) > 0).all(axis=1)
    member = np.ones((int(whole.sum()), N), dtype=bool)
    np.put_along_axis(member, sets[whole], False, axis=1)
    rest = np.nonzero(member)[1].reshape(-1, k)
    return np.concatenate([sets, rest])


def _search_space(N: int, K: int, filt: SubsetFilter) -> SearchSpace:
    """The structural half of ``filt``, resolved into a space to walk.

    Forced units, forbidden units and stratum quotas shape which candidates
    exist, so they are handed to the generator. What remains is applied to
    finished candidates.
    """
    return SearchSpace.build(N, K, forced=filt.forced_in,
                             forbidden=filt.forbidden, strata=filt.strata)


#: Rows of the largest cached combination table: ``C(m, k)`` index sets of
#: ``range(m)``, stored as int16.
TABLE_ROWS = 20_000


@lru_cache(maxsize=256)
def _combination_table(m: int, k: int) -> np.ndarray:
    if k == 0:
        return np.zeros((1, 0), dtype=np.int16)
    return np.array(list(combinations(range(m), k)), dtype=np.int16)


def _combination_blocks(m: int, k: int, offset: int = 0, prefix: Tuple[int, ...] = ()):
    """``combinations(range(m), k)``, shifted by ``offset`` and led by ``prefix``,
    as ``(B, len(prefix) + k)`` arrays in lexicographic order.

    A table of at most ``TABLE_ROWS`` rows is read from the cache; a larger one is
    split on its first element, which keeps the order: every set starting with
    ``a`` precedes every set starting with ``a + 1``.
    """
    if comb(m, k) <= TABLE_ROWS:
        table = _combination_table(m, k).astype(np.int64) + offset
        if prefix:
            lead = np.broadcast_to(np.array(prefix, dtype=np.int64), (len(table), len(prefix)))
            table = np.hstack([lead, table])
        yield table
        return
    for a in range(m - k + 1):
        yield from _combination_blocks(m - a - 1, k - 1, offset + a + 1, prefix + (offset + a,))


def _rechunk(blocks, chunk: int):
    """Regroup a stream of row blocks into blocks of exactly ``chunk`` rows, the
    last one shorter."""
    held: List[np.ndarray] = []
    count = 0
    for block in blocks:
        if not len(block):
            continue
        held.append(block)
        count += len(block)
        while count >= chunk:
            joined = np.concatenate(held)
            yield joined[:chunk]
            held = [joined[chunk:]] if len(joined) > chunk else []
            count = len(joined) - chunk
    if count:
        yield np.concatenate(held)


def _stream_from_space(space: SearchSpace, filt: SubsetFilter, chunk: int):
    """Yield ``(B, K)`` arrays of admissible treated sets, ``B <= chunk``.

    The walk already honours the structural restrictions, so ``filt`` is consulted
    here for the ones that do not decompose over a group: conflict pairs, the cost
    budget, and the pool's no-good sets. Blocks fill to ``chunk`` from whatever
    survives, so a long rejected run delays a yield instead of shrinking one.

    With one group, the walk is ``combinations(members, k_free)`` with the forced
    units merged in, and it is built here as arrays (:func:`_combination_blocks`)
    and filtered a block at a time (:meth:`SubsetFilter.accepts_rows`), in the
    walk's order, which is what breaks ties. A tuple and a filter call per set had
    cost two to four microseconds a set, more than scoring it. Several groups
    (stratum quotas) take the walk itself.
    """
    if not space.size:
        return
    if len(space.groups) == 1:
        members = np.asarray(space.groups[0].members, dtype=np.int64)
        forced = np.asarray(space.forced, dtype=np.int64)

        def rows():
            for idx in _combination_blocks(len(members), space.k_free):
                block = members[idx]
                if forced.size:
                    lead = np.broadcast_to(forced, (len(block), forced.size))
                    block = np.sort(np.hstack([lead, block]), axis=1)
                yield block if filt.is_empty else block[filt.accepts_rows(block)]

        yield from _rechunk(rows(), chunk)
        return
    block: List[Tuple[int, ...]] = []
    for subset in space.iter_subsets():
        if not filt.accepts(subset):
            continue
        block.append(subset)
        if len(block) == chunk:
            yield np.array(block, dtype=np.int64)
            block = []
    if block:
        yield np.array(block, dtype=np.int64)


def _stream_subsets(N: int, K: int, filt: SubsetFilter, chunk: int):
    """Yield ``(B, K)`` arrays of admissible treated sets, ``B <= chunk``."""
    yield from _stream_from_space(_search_space(N, K, filt), filt, chunk)


# ----------------------------------------------------------------------
# the search
# ----------------------------------------------------------------------


@dataclass
class SearchOutcome:
    """One design plus how the search arrived at it."""

    treated: np.ndarray
    value: float
    treated_weights: np.ndarray
    control_weights: np.ndarray
    duality_gap: float
    lower_bound: Optional[float]
    certified: bool
    n_designs: int = 0
    n_closed_form: int = 0
    n_solved: int = 0
    search: str = "enumeration"
    n_nodes: int = 0
    n_lifts: int = 0


def _price_exactly(problem: TwoWayProblem, sets: np.ndarray):
    """Each set's value by an active-set solve, with its Frank-Wolfe gap and
    weights.

    ``a - b`` for ``a`` on the simplex over ``S`` and ``b`` over the controls is
    the convex hull of the contrasts ``e_i - e_j``, ``i`` in ``S``, ``j`` not:
    the product ``a_i b_j`` is a point of the larger simplex with those
    marginals. So ``f(S)`` is one simplex least-squares fit over those columns
    of ``F``, with ``F'F = M``, and ``solve_simplex_qp`` solves it exactly: its
    active set, not an iteration count, decides when it stops. Projected
    gradient prices the same set to the same value but certifies it at the rate
    its gap closes, which on an ill-conditioned singular panel left a gap of
    1e-4 of the value after 40,000 iterations.

    Raises
    ------
    MlsynthEstimationError
        If a fit does not converge.
    """
    sets = np.atleast_2d(np.asarray(sets, dtype=np.int64))
    N = problem.N
    lam, Q = np.linalg.eigh(problem.M)
    F = (Q * np.sqrt(np.clip(lam, 0.0, None))).T
    value = np.empty(len(sets))
    gap = np.empty(len(sets))
    a_all = np.zeros((len(sets), N))
    b_all = np.zeros((len(sets), N))
    for k, S in enumerate(sets):
        C = np.setdiff1d(np.arange(N), S)
        D = F[:, S][:, :, None] - F[:, C][:, None, :]
        B = D.reshape(N, -1)
        # solve_simplex_qp's tolerances are partly absolute, so it is handed
        # unit-scale columns: raw, it did not converge on a 2-period panel at
        # 1e4 times its units. The value and gap are read on the original
        # columns.
        unit = float(np.abs(B).max())
        if unit == 0.0:
            # M = 0 on contrasts: every weighting scores zero.
            w, info = np.full(B.shape[1], 1.0 / B.shape[1]), {"converged": True}
        else:
            w, info = solve_simplex_qp(B / unit, np.zeros(N), return_info=True)
        if not info["converged"]:
            raise MlsynthEstimationError(
                f"SYNDES two-way exact backend: the active-set fit of treated set "
                f"{tuple(int(i) for i in S)} did not converge, so its value "
                "certifies nothing.")
        r = B @ w
        grad = 2.0 * (B.T @ r)
        value[k] = float(r @ r)
        gap[k] = max(0.0, float(grad @ w - grad.min()))
        W = w.reshape(len(S), len(C))
        a_all[k, S] = W.sum(axis=1)
        b_all[k, C] = W.sum(axis=0)
    return value, gap, a_all, b_all


def _settle(problem: TwoWayProblem, engine: BoundEngine, treated: np.ndarray):
    """Best available value and weights for one treated set.

    Prefers the closed form when its minimiser respects the sign conditions --
    there it is the optimum at machine precision -- and otherwise prices the set
    by the active-set fit (:func:`_price_exactly`).
    """
    treated = np.sort(np.asarray(treated, dtype=np.int64))
    split_indices(problem.N, treated[None, :])       # a repeated or unknown unit raises

    if engine.reliable:
        closed = engine.bound(signs_from_subsets(problem.N, treated[None, :]))
        if bool(closed.exact[0]):
            u = closed.contrast[0]
            return (float(closed.lower[0]), np.maximum(u, 0.0),
                    np.maximum(-u, 0.0), 0.0)

    # Without a closed form the set is priced by the active-set fit: projected
    # gradient's 20,000 iterations left a design's gap over the 1e-8 the
    # certificate allows on an ill-conditioned panel.
    value, gap, a, b = _price_exactly(problem, treated[None, :])
    return float(value[0]), a[0], b[0], float(gap[0])


def _resolve_open(problem: TwoWayProblem, candidates: np.ndarray,
                  bounds: np.ndarray, best_value: float, best_set):
    """The best of the incumbent and the sets whose closed form broke a sign
    condition and is under it, and how many of those were solved.

    Projected gradient screens the candidates; the ones it leaves open (bound
    under the best it found) are priced exactly, so the choice between close
    candidates never rests on an iteration count.
    """
    alive = bounds < best_value
    candidates = candidates[alive]
    n_solved = int(candidates.shape[0])
    if n_solved:
        t_idx, c_idx = split_indices(problem.N, candidates)
        solved = solve_partition_batch(problem, t_idx, c_idx,
                                       max_iter=4000, tol=1e-14)
        value = solved.value.copy()
        lower = value - solved.gap
        top = float(min(value.min(), best_value))
        open_ = np.flatnonzero(lower < top)
        if open_.size:
            value[open_] = _price_exactly(problem, candidates[open_])[0]
        j = int(np.argmin(value))
        if float(value[j]) < best_value:
            best_value, best_set = float(value[j]), candidates[j]
    return best_value, best_set, n_solved


def _checked_seeds(incumbent_sets: Optional[np.ndarray], N: int,
                   K: Optional[int]) -> Optional[np.ndarray]:
    """The caller's seeds as a ``(B, k)`` array, refused unless every row is a
    design: distinct units in ``range(N)``, ``k`` of them with ``1 <= k <= N - 1``,
    and ``k = K`` when ``K`` is fixed (#850). An empty array is no seeds."""
    if incumbent_sets is None:
        return None
    sets = np.atleast_2d(np.asarray(incumbent_sets, dtype=np.int64))
    if sets.shape[0] == 0:
        return None
    k = sets.shape[1]
    if K is not None and k != K:
        raise MlsynthConfigError(
            f"incumbent_sets must hold designs of K={K} treated units; got rows of {k}.")
    if not 1 <= k <= N - 1:
        raise MlsynthConfigError(
            f"incumbent_sets rows must hold 1..{N - 1} treated units; got {k}.")
    split_indices(N, sets)                    # a repeated or unknown unit raises
    return sets


def _search(
    problem: TwoWayProblem,
    K: int,
    filt: SubsetFilter,
    *,
    candidate_limit: int,
    incumbent_sets: Optional[np.ndarray],
    seed: int,
    work_limit: float = WORK_LIMIT,
    cutoff: Optional[float] = None,
    noise: Optional[Callable[[Optional[np.ndarray]], float]] = None,
) -> SearchOutcome:
    """Enumerate and prune, or branch and bound when there are too many sets.
    ``cutoff`` and ``noise`` reach the branch and bound only
    (:func:`_search_by_branching`)."""
    engine = BoundEngine.from_problem(problem)
    N = problem.N
    space = _search_space(N, K, filt)

    if not engine.reliable:
        if space.size > candidate_limit:
            raise _ill_conditioned(
                engine, f"{space.size} admissible designs are past the candidate "
                f"limit of {candidate_limit}, where the branch and bound needs the bound")
        return _search_singular(problem, engine, K, filt, space)

    if space.size > candidate_limit:
        return _search_by_branching(problem, engine, K, filt, seed=seed,
                                    n_designs=space.size,
                                    incumbent_sets=incumbent_sets,
                                    work_limit=work_limit, cutoff=cutoff, noise=noise)

    best_value, best_set = np.inf, None
    # a seed of another size bounds this one but is not one of its designs
    if incumbent_sets is not None and incumbent_sets.shape[1] == K:
        for seed_set in incumbent_sets:
            if filt.accepts(tuple(int(i) for i in np.sort(seed_set))):
                value, _, _, _ = _settle(problem, engine, seed_set)
                if value < best_value:
                    best_value, best_set = value, np.sort(seed_set)

    kept: List[np.ndarray] = []
    kept_bounds: List[np.ndarray] = []
    n_designs = 0
    n_closed_form = 0

    for block in _stream_from_space(space, filt, CHUNK):
        n_designs += block.shape[0]
        scored = engine.bound(signs_from_subsets(N, block))
        if scored.exact.any():
            n_closed_form += int(scored.exact.sum())
            local = int(np.argmin(np.where(scored.exact, scored.lower, np.inf)))
            if scored.lower[local] < best_value:
                best_value, best_set = float(scored.lower[local]), block[local]
        alive = np.flatnonzero((~scored.exact) & (scored.lower < best_value))
        if alive.size:
            kept.append(block[alive])
            kept_bounds.append(scored.lower[alive])

    if n_designs == 0:
        raise _no_feasible_design()

    n_solved = 0
    if kept:
        best_value, best_set, n_solved = _resolve_open(
            problem, np.concatenate(kept), np.concatenate(kept_bounds),
            best_value, best_set)

    value, a, b, gap = _settle(problem, engine, best_set)
    scale = max(abs(value), 1e-300)
    return SearchOutcome(
        treated=np.sort(np.asarray(best_set, dtype=np.int64)),
        value=value, treated_weights=a, control_weights=b,
        duality_gap=gap, lower_bound=engine.global_lower_bound(K),
        certified=bool(gap / scale <= 1e-8),
        n_designs=n_designs, n_closed_form=n_closed_form, n_solved=n_solved,
    )


def _search_singular(problem: TwoWayProblem, engine: BoundEngine, K: int,
                     filt: SubsetFilter, space: SearchSpace) -> SearchOutcome:
    """Price every admissible set where no bound can be formed.

    A set priced at zero, to the rounding of its terms, ends the search: no
    design does better. Otherwise, after the first pass, the sets whose lower
    bound ``value - gap`` is still under the incumbent are priced again
    exactly, as is the design. A search that leaves a gap open returns the best design it
    found, with ``certified=False``, the smallest bound left, and a
    :class:`~.optimization.SYNDESSolveWarning`.
    """
    N = problem.N
    floor = _zero_floor(problem)
    if floor == 0.0:
        # M = 0: lam is zero and every unit equals its period's mean, so every
        # contrast scores zero and the first admissible design is optimal. There
        # is no gradient step to take (the step is 1 / (2 lam_max(M))).
        first = next(_stream_from_space(space, filt, 1), None)
        if first is None:
            raise _no_feasible_design()
        treated = np.sort(first[0])
        a = np.zeros(N); a[treated] = 1.0 / treated.size
        b = np.full(N, 1.0 / (N - treated.size)); b[treated] = 0.0
        return SearchOutcome(treated=treated, value=0.0, treated_weights=a,
                             control_weights=b, duality_gap=0.0, lower_bound=0.0,
                             certified=True, n_designs=1, n_closed_form=0,
                             n_solved=0, search="price_all")
    blocks: List[np.ndarray] = []
    values: List[np.ndarray] = []
    gaps: List[np.ndarray] = []
    n_designs = 0
    stopped = False
    for block in _stream_from_space(space, filt, SINGULAR_CHUNK):
        if n_designs >= PRICE_ALL_LIMIT:
            raise _ill_conditioned(
                engine, f"it priced {n_designs} of {space.size} admissible designs, "
                f"its limit of {PRICE_ALL_LIMIT}, without finding one at zero")
        n_designs += block.shape[0]
        t_idx, c_idx = split_indices(N, block)
        solved = solve_partition_batch(problem, t_idx, c_idx,
                                       max_iter=FIRST_PASS_ITERATIONS, tol=1e-14)
        blocks.append(block)
        values.append(solved.value)
        gaps.append(solved.gap)
        if float(solved.value.min()) <= floor:
            stopped = True
            break

    if n_designs == 0:
        raise _no_feasible_design()

    sets = np.concatenate(blocks)
    value = np.concatenate(values)
    gap = np.concatenate(gaps)
    n_solved = n_designs

    def allowance(v: float) -> float:
        return max(CERTIFY_RTOL * v, floor)

    best = int(np.argmin(value))
    if not stopped:
        open_ = np.flatnonzero(value - gap < value[best] - allowance(value[best]))
        if open_.size:
            value[open_], gap[open_], _, _ = _price_exactly(problem, sets[open_])
            n_solved += int(open_.size)
            best = int(np.argmin(value))

    # f(S) >= 0 for every design, so where a zero stopped the search the sets
    # left unpriced are bounded by zero, and the bound is zero.
    lower = 0.0 if stopped else max(0.0, float(np.min(value - gap)))
    design_value, a, b, design_gap = _settle(problem, engine, sets[best])
    certified = design_value - lower <= allowance(design_value)
    if not certified:
        warnings.warn(
            f"SYNDES two-way exact backend: G + lam I is singular, and after "
            f"pricing {n_designs} designs a gap of "
            f"{(design_value - lower) / design_value:.3g} to the lower bound is "
            "still open; the design is the best priced, not a proven optimum.",
            SYNDESSolveWarning, stacklevel=4)
    return SearchOutcome(
        treated=np.sort(np.asarray(sets[best], dtype=np.int64)),
        value=design_value, treated_weights=a, control_weights=b,
        duality_gap=design_gap, lower_bound=lower, certified=bool(certified),
        n_designs=n_designs, n_closed_form=0, n_solved=n_solved, search="price_all",
    )


def _search_by_branching(
    problem: TwoWayProblem,
    engine: BoundEngine,
    K: int,
    filt: SubsetFilter,
    *,
    seed: int,
    n_designs: int,
    incumbent_sets: Optional[np.ndarray],
    work_limit: float,
    cutoff: Optional[float] = None,
    noise: Optional[Callable[[Optional[np.ndarray]], float]] = None,
) -> SearchOutcome:
    """The certified branch and bound of :mod:`~.branch`, for instances too
    large to enumerate. A search stopped at its work limit warns. Given a
    ``cutoff`` no design of this size beats, the outcome has no design and an
    infinite value. ``noise`` relaxes its prune (:func:`~.branch.branch_and_bound`)."""
    from .branch import branch_and_bound

    out = branch_and_bound(problem, engine, K, filt, incumbent_sets=incumbent_sets,
                           seed=seed, work_limit=work_limit, cutoff=cutoff, noise=noise)
    if not out.certified:
        reached = out.value if out.treated is not None else float(cutoff)
        warnings.warn(
            f"SYNDES two-way exact backend: the branch and bound at K={K} reached "
            f"its work limit ({work_limit:g} s) with nodes still open; the design is "
            f"the best found, within "
            f"{(reached - out.lower) / max(reached, 1e-300):.3g} of the optimum, "
            "not a proven optimum. Raise work_limit.",
            SYNDESSolveWarning, stacklevel=5)
    if out.treated is None:
        return SearchOutcome(
            treated=np.zeros(0, dtype=np.int64), value=np.inf,
            treated_weights=np.zeros(problem.N), control_weights=np.zeros(problem.N),
            duality_gap=0.0, lower_bound=out.lower, certified=out.certified,
            n_designs=n_designs, n_closed_form=out.priced, n_solved=out.solved,
            search="branch_and_bound", n_nodes=out.nodes, n_lifts=out.lifts)
    return SearchOutcome(
        treated=out.treated, value=out.value, treated_weights=out.treated_weights,
        control_weights=out.control_weights, duality_gap=out.duality_gap,
        lower_bound=out.lower, certified=out.certified, n_designs=n_designs,
        n_closed_form=out.priced, n_solved=out.solved, search="branch_and_bound",
        n_nodes=out.nodes, n_lifts=out.lifts,
    )


# ----------------------------------------------------------------------
# public entry points
# ----------------------------------------------------------------------


def solve_synthetic_design_exact(
    Y: np.ndarray,
    K: Optional[int],
    *,
    lam: Optional[float] = None,
    unit_index: Optional[IndexSet] = None,
    costs: Optional[np.ndarray] = None,
    budget: Optional[float] = None,
    restrictions: Optional[Any] = None,
    forbidden_sets: Optional[Sequence[np.ndarray]] = None,
    incumbent_sets: Optional[np.ndarray] = None,
    candidate_limit: int = CANDIDATE_LIMIT,
    seed: int = 0,
    work_limit: float = WORK_LIMIT,
    noise_block: Optional[int] = None,
) -> SYNDESDesign:
    """Solve the two-way global design by searching treated sets.

    Returns the same :class:`SYNDESDesign` as
    :func:`mlsynth.utils.syndes_helpers.optimization.solve_synthetic_design` with
    ``mode="global_2way"``, so the two backends are interchangeable downstream.

    Parameters
    ----------
    Y : np.ndarray
        Pre-treatment outcome matrix of shape ``(T, N)``.
    K : int or None
        Number of treated units. ``None`` searches every size, which the paper
        allows for the global modes: ``1`` to ``N - 1``, or ``1`` to ``N // 2``
        when the restrictions are mirrored (:meth:`SubsetFilter.is_mirrored`),
        since a design and its complement score the same; the design returned
        is then the one with fewer treated units. At ``K = N / 2`` under
        mirrored restrictions the design treats :data:`MIRROR_UNIT`.
    lam : float, optional
        Penalty on the weights; estimated from ``Y`` when ``None``, matching the
        MIP path so both minimise the same objective.
    unit_index : IndexSet, optional
        Label mapping, used to populate the design's label fields.
    costs, budget : optional
        Per-unit treatment cost and a cap on their total over the treated set.
    restrictions : DesignRestrictions, optional
        Assignment restrictions. Donor exclusions are refused.
    forbidden_sets : sequence of arrays, optional
        Treated sets to exclude, which is how the pool asks for the next-best
        distinct design.
    incumbent_sets : np.ndarray, optional
        Treated sets to seed the incumbent with, so more designs prune on their
        bound alone, one per row: ``K`` distinct units, or with ``K=None`` any
        size from 1 to ``N - 1``, each a seed at its own size. A poor seed costs
        time and nothing else.
    candidate_limit : int, optional
        Above this many candidate designs the search stops enumerating and
        branches and bounds (:mod:`~.branch`).
    seed : int, optional
        Seed for the swap-search restarts that seed the branch and bound's
        incumbent.
    work_limit : float, optional
        Seconds of work at one size, in the branch and bound's cost model (sets
        priced, bounds, lift evaluations, certificates; never a clock), before
        it stops and returns its best design with its bound and, unless the
        bound reaches the design, a :class:`~.optimization.SYNDESSolveWarning`.
    noise_block : int, optional
        Stops the branch and bound at the design cost's resolution, when set: the
        periods per block of ``Y`` left out in turn to estimate it
        (:mod:`~.noise`). The noise is estimated once, at the first design the
        solve holds (the swap search's incumbent with ``K=None``, else the
        branch and bound's best seed), and every size searched by branch and
        bound then discards a node once its bound is within two noises of the
        incumbent, so the design is within ``1 / (1 - noise_gap)`` of the
        optimum and ``certified`` says the bound reaches that far. A size small
        enough to enumerate stays exact. ``raw_results`` carry ``noise_se``,
        ``noise_gap``, ``noise_block``, ``noise_blocks`` and
        ``noise_neighbours``, None when no search used the stop. None (the
        default) leaves every search exact.

    Raises
    ------
    MlsynthConfigError
        For an out-of-range ``K``, malformed cost inputs, donor exclusions, a
        ``work_limit`` that is not a positive finite number, a seed that is not
        a design of the size searched (a repeated unit, a unit outside the panel,
        or a row of another size than ``K``), or a ``noise_block`` that is not a
        positive integer.
    MlsynthDataError
        When ``noise_block`` leaves fewer than two blocks of ``Y``'s periods.
    MlsynthEstimationError
        When no admissible design exists under the restrictions, or when the
        problem on contrasts is singular to working precision and either past
        ``candidate_limit`` or past :data:`PRICE_ALL_LIMIT` sets priced without
        one at zero.
    """
    check_work_limit(work_limit)
    problem = TwoWayProblem.from_panel(Y, lam=lam)
    N = problem.N
    filt = SubsetFilter.build(restrictions, costs, budget, forbidden_sets, N=N)
    # a design and its complement score the same, so under mirrored
    # restrictions one of each pair is searched (#838)
    mirrored = filt.is_mirrored(N)

    if K is None:
        top = N // 2 if mirrored else N - 1
        filters = {k: filt.mirrored_at(N, k, mirrored) for k in range(1, top + 1)}
        # the cheapest sizes first, so the sizes searched by branch and bound
        # start from the best design found at the others
        sizes = sorted(filters, key=lambda k: (_search_space(N, k, filters[k]).size, k))
    else:
        if not 1 <= int(K) <= N - 1:
            raise MlsynthConfigError(
                f"K must lie in 1..{N - 1} for a two-way design; got {K}.")
        sizes = [int(K)]
        filters = {int(K): filt.mirrored_at(N, int(K), mirrored)}
    incumbent_sets = _checked_seeds(incumbent_sets, N, K)
    # built before any search, so a block the window cannot hold is refused first
    stop = None if noise_block is None else NoiseStop(
        Y, problem.lam, noise_block,
        accepts=lambda S: filters[len(S)].accepts(tuple(int(i) for i in S)))

    best: Optional[SearchOutcome] = None
    if K is None:
        best = _swap_incumbent(problem, {k: filters[k] for k in sizes},
                               candidate_limit, seed)
        if stop is not None and best is not None:
            stop(best.treated)          # every size then stops at the same gap
    seeded = best
    failures: List[str] = []
    lowers: List[Optional[float]] = []
    certified = True
    by_size: Dict[int, SearchOutcome] = {}
    for size in sizes:
        try:
            outcome = _search(problem, size, filters[size],
                              candidate_limit=candidate_limit,
                              incumbent_sets=incumbent_sets, seed=seed,
                              work_limit=float(work_limit),
                              cutoff=None if best is None else best.value,
                              noise=stop)
        except _NoFeasibleDesign as exc:
            failures.append(str(exc))
            continue
        lowers.append(outcome.lower_bound)
        certified = certified and outcome.certified
        by_size[size] = outcome
        if best is None or outcome.value < best.value:
            best = outcome

    if best is None:
        raise _NoFeasibleDesign(
            failures[0] if failures else
            "SYNDES found no feasible design under the active restrictions.")

    if best is seeded:
        # no size's search beat the swap search's design; its own size's search
        # proved nothing there is better, and reports the work it took
        own = by_size[len(best.treated)]
        best = replace(best, n_designs=own.n_designs, n_closed_form=own.n_closed_form,
                       n_solved=own.n_solved, n_nodes=own.n_nodes, n_lifts=own.n_lifts)

    # With K free the optimum may sit at any size, so the bound is the
    # smallest over the sizes searched, not the best size's, and the design is
    # certified only when every size's search was.
    if K is None:
        best = replace(best, certified=certified,
                       lower_bound=None if any(b is None for b in lowers)
                       else float(min(lowers)))
    return _to_design(problem, Y, best, unit_index, mirrored=mirrored,
                      noise=None if stop is None else stop.noise)


def _swap_incumbent(problem: TwoWayProblem, filters: Dict[int, SubsetFilter],
                    candidate_limit: int, seed: int) -> Optional[SearchOutcome]:
    """The best admissible local optimum of the swap search over the sizes past
    the candidate limit, as the incumbent every size starts from.

    With ``K=None`` a design of one size bounds every other, so a size whose
    node bounds clear it is done at its root. On GeoLift's forty markets the
    swap search over every size took 0.4 s, and every branch and bound but the
    one at the optimum's size stopped at its root.
    """
    engine = BoundEngine.from_problem(problem)
    if not engine.reliable:
        return None
    from .branch import RESTARTS

    best: Optional[SearchOutcome] = None
    for size, filt in filters.items():
        if _search_space(problem.N, size, filt).size <= candidate_limit:
            continue
        for S in with_complements(maxcut_candidates(engine, size, n_restarts=RESTARTS,
                                                    seed=seed), problem.N):
            if not filt.accepts(tuple(int(i) for i in S)):
                continue
            value, a, b, gap = _settle(problem, engine, S)
            if best is None or value < best.value:
                best = SearchOutcome(
                    treated=S.astype(np.int64), value=value, treated_weights=a,
                    control_weights=b, duality_gap=gap, lower_bound=None,
                    certified=False, search="branch_and_bound")
    return best


def solve_synthetic_design_exact_pool(
    Y: np.ndarray,
    K: int,
    top_K: int = 1,
    **kwargs: Any,
) -> List[SYNDESDesign]:
    """The ``top_K`` best distinct designs, ranked by objective.

    Re-searches with each chosen treated set added to ``forbidden_sets``, so the
    next call returns the next-best distinct design. Under mirrored restrictions
    the set's complement, which scores the same, is added with it, which keeps
    the excluded sets mirrored. Stops early, returning fewer than ``top_K``, once
    the admissible region is exhausted. Any other failure, an ill-conditioned
    instance among them, raises.

    Raises
    ------
    MlsynthConfigError
        If ``top_K`` is not a positive integer.
    """
    if not isinstance(top_K, (int, np.integer)) or top_K < 1:
        raise MlsynthConfigError(f"top_K must be a positive integer; got {top_K!r}.")

    excluded = list(kwargs.pop("forbidden_sets", None) or [])
    designs: List[SYNDESDesign] = []
    for _ in range(int(top_K)):
        try:
            design = solve_synthetic_design_exact(
                Y, K, forbidden_sets=excluded, **kwargs)
        except _NoFeasibleDesign:
            break
        designs.append(design)
        chosen = np.asarray(design.selected_unit_indices, dtype=np.int64)
        excluded.append(chosen)
        if design.raw_results["mirrored"]:
            excluded.append(np.setdiff1d(np.arange(len(design.assignment)), chosen))
    return designs


def _to_design(
    problem: TwoWayProblem,
    Y: np.ndarray,
    outcome: SearchOutcome,
    unit_index: Optional[IndexSet],
    mirrored: bool = False,
    noise: Optional[DesignNoise] = None,
) -> SYNDESDesign:
    """Package a search outcome in the shared design container, with the
    noise its search stopped at, when one did.

    Mirrors ``optimization._extract_weights``' two-way convention so the two
    backends are interchangeable downstream: ``q`` is the treated block, ``w - q``
    the control block, and the contrast is their difference.
    """
    N = problem.N
    assignment = np.zeros(N, dtype=int)
    assignment[outcome.treated] = 1

    if unit_index is not None:
        selected_labels = unit_index.get_labels(outcome.treated)
        all_labels = unit_index.labels
    else:
        selected_labels = outcome.treated
        all_labels = np.arange(N)

    a, b = outcome.treated_weights, outcome.control_weights
    contrast_weights = a - b
    contrast_series = np.asarray(Y, dtype=float) @ contrast_weights
    pre_fit_rmse = float(np.sqrt(np.mean(contrast_series ** 2)))
    return SYNDESDesign(
        mode="global_2way",
        objective_value=outcome.value,
        lambda_value=problem.lam,
        assignment=assignment,
        selected_unit_indices=outcome.treated,
        selected_unit_labels=np.asarray(selected_labels),
        assignment_by_unit={
            label: int(val) for label, val in zip(all_labels, assignment)},
        w=a + b,
        q=a,
        z=None,
        treated_weights=a,
        control_weights=b,
        contrast_weights=contrast_weights,
        contrast_series=contrast_series,
        pre_fit_rmse=pre_fit_rmse,
        raw_results={
            "status": "optimal" if outcome.certified else "feasible",
            "solver": "exact",
            "search": outcome.search,
            "n_nodes": outcome.n_nodes,
            "n_lifts": outcome.n_lifts,
            "n_designs": outcome.n_designs,
            "n_closed_form": outcome.n_closed_form,
            "n_solved": outcome.n_solved,
            "duality_gap": outcome.duality_gap,
            "lower_bound": outcome.lower_bound,
            "certified": outcome.certified,
            "mirrored": mirrored,
            "noise_se": None if noise is None else noise.se,
            "noise_gap": None if noise is None else noise.rtol,
            "noise_block": None if noise is None else noise.block,
            "noise_blocks": None if noise is None else noise.blocks,
            "noise_neighbours": None if noise is None else noise.neighbours,
        },
    )
