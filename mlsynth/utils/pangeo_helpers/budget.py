"""Go-dark budget limits on one arm's design: ``budget_cap``, ``budget_floor`` and ``max_cut_sd``.

A go-dark test cuts each treated market's whole spend, so the cut is the spend of whichever half each pair's coin
treats (:mod:`.spend`). With pair k's halves spending ``S_k+`` and ``S_k-`` over the design window, the cut ranges over
``[sum_k min(S_k+, S_k-), sum_k max(S_k+, S_k-)]`` across the assignments and has standard deviation
``sqrt(sum_k g_k^2) / 2``, ``g_k = S_k+ - S_k-``. Each limit holds over every assignment, and each is one linear row
over the columns (one group with one split each) of the exact-cover program (roadmap, phase 5e):

    budget_cap    sum_k max(S_k+, S_k-) x_k <= cap
    budget_floor  sum_k min(S_k+, S_k-) x_k >= floor
    max_cut_sd    sum_k g_k^2 x_k <= 4 max_cut_sd^2

Closed form first (CLAUDE.md invariant 8): a design that is optimal without the rows and meets them is optimal with
them, since adding rows only removes designs. The pipeline solves each arm without them, checks the design it gets
(:func:`broken_limits`), and keeps it when it meets them. Only a design that breaks a limit is re-solved here, through
the exact-cover program with the rows (:func:`design_within_limits`).

The rows read a split's halves, not only its group, so a group's cheapest split is not enough: a dearer split of the
same group can have halves that spend closer together. Within a group the halves' total ``T`` is fixed, so
``max = (T + |g|) / 2``, ``min = (T - |g|) / 2`` and ``g^2`` all move with ``|g|`` alone, and a split that costs at
least as much as another split of its group and has at least its ``|g|`` can be replaced by it in any design without
breaking a row or raising the cost. :func:`split_columns` keeps every split no other split of its group beats on both
(the Pareto front on cost and ``|g|``), which leaves the optimum unchanged.

Limits are amounts of ``spend_col`` summed over the design window, the units of :class:`.SpendBalanceReport`, and
they apply to each arm's own cut: arms are designed as independent problems. An arm of pairs (``Q = 1``) with an odd
number of markets leaves one out, as the matcher does; here the program holds one column per market with no cost and
at most one of them chosen, so the market left out is chosen with the pairs.

Pairs are decided in closed form before the program runs (invariant 8). A pair's halves are single markets, so its
``|g|`` is the distance between two spends, and neighbours in sorted order of spend minimise both ``sum_k |g_k|`` and
``sum_k g_k^2`` over the pairings: for ``a <= b <= c <= d``, ``(b - a) + (d - c)`` is at most ``(c - a) + (d - b)`` and
``(d - a) + (c - b)``, each by ``2 (c - b)``, and the same exchange holds for the squares (the argument of
:mod:`.pairs`). With every market paired the total is fixed, so the sorted pairing has the least most, the greatest least
and the least sd at once, and some pairing meets the limits exactly when it does. With one market left out the market
that is best differs between the limits, so each limit's best over the n choices (:func:`pairs_bounds`) decides only
that limit. A limit the closed form shows no pairing meets is refused without the program.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthEstimationError
from . import mip as _mip
from .parallelism import score_split
from .structures import PangeoNoDesignError

#: The limits' names, in the order a report lists them.
LIMITS = ("budget_cap", "budget_floor", "max_cut_sd")


@dataclass(frozen=True)
class BudgetLimits:
    """One arm's limits on its go-dark cut, each ``None`` when not set: ``cap`` on the most it cuts over the
    assignments, ``floor`` on the least, ``max_sd`` on its standard deviation. Each set limit is finite and
    nonnegative, and a floor above the cap is refused (``ValueError``)."""

    cap: Optional[float] = None
    floor: Optional[float] = None
    max_sd: Optional[float] = None

    def __post_init__(self):
        for name, v in zip(LIMITS, (self.cap, self.floor, self.max_sd)):
            if v is not None and not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be finite and nonnegative, not {v!r}.")
        if self.cap is not None and self.floor is not None and self.floor > self.cap:
            raise ValueError(f"budget_floor={self.floor} is above budget_cap={self.cap}.")

    @property
    def active(self) -> bool:
        """Whether any limit is set."""
        return any(v is not None for v in (self.cap, self.floor, self.max_sd))

    def named(self, only: Optional[Sequence[str]] = None) -> str:
        """The limits set, as ``name=value`` joined by commas; with ``only``, just those of the names in it."""
        return ", ".join(f"{n}={v!r}" for n, v in zip(LIMITS, (self.cap, self.floor, self.max_sd))
                         if v is not None and (only is None or n in only))


def _halves(spend, group) -> Tuple[float, float]:
    return (math.fsum(float(spend[int(u)]) for u in group["side_a"]),
            math.fsum(float(spend[int(u)]) for u in group["side_b"]))


def design_cut(chosen: Sequence[dict], spend) -> Tuple[float, float, float]:
    """``(most, least, sd)`` of the go-dark cut of the design ``chosen`` (groups with ``side_a`` and ``side_b``, rows
    of ``spend``): ``sum_k max(S_k+, S_k-)``, ``sum_k min(S_k+, S_k-)`` and ``sqrt(sum_k g_k^2) / 2``, as
    :func:`.spend.spend_balance` reports them."""
    hs = [_halves(spend, g) for g in chosen]
    return (math.fsum(max(h) for h in hs), math.fsum(min(h) for h in hs),
            math.hypot(*(a - b for a, b in hs)) / 2.0)


def broken_limits(chosen: Sequence[dict], spend, limits: BudgetLimits, rtol: float = 0.0) -> Tuple[str, ...]:
    """The names of the limits the design ``chosen`` breaks, in :data:`LIMITS` order. ``rtol`` allows each limit
    to be passed by that share of the design's spend (0: none)."""
    most, least, sd = design_cut(chosen, spend)
    return _broken(most, least, sd, limits, rtol * (most + least))


def _broken(most: float, least: float, sd: float, limits: BudgetLimits, tol: float) -> Tuple[str, ...]:
    """The limits a cut of ``(most, least, sd)`` breaks by more than ``tol``, in :data:`LIMITS` order."""
    out = []
    if limits.cap is not None and most > limits.cap + tol:
        out.append("budget_cap")
    if limits.floor is not None and least < limits.floor - tol:
        out.append("budget_floor")
    if limits.max_sd is not None and sd > limits.max_sd + tol:
        out.append("max_cut_sd")
    return tuple(out)


def check_reachable(spend, limits: BudgetLimits, *, leave_one_out: bool, where: str) -> None:
    """Raise ``MlsynthConfigError`` when no design of the markets spending ``spend`` can meet the cap or the floor,
    naming the limit and the value it would need.

    Every design's most is at least half its markets' spend and its least at most half, since
    ``max(a, b) >= (a + b) / 2 >= min(a, b)``. When every market is designed, a cap below ``S / 2`` or a floor above it
    admits no design. With ``leave_one_out`` (pairs on an odd arm) one market is in no pair, and the bounds are half
    the spend less the largest market's (the cap) or less the smallest's (the floor)."""
    s = [float(v) for v in spend]
    if not s:
        return
    total = math.fsum(s)
    lo = (total - max(s)) / 2.0 if leave_one_out else total / 2.0
    hi = (total - min(s)) / 2.0 if leave_one_out else total / 2.0
    if limits.cap is not None and limits.cap < lo:
        raise MlsynthConfigError(
            f"budget_cap={limits.cap!r} admits no design of {where}: every design cuts at least half its markets' "
            f"spend in some assignment, so budget_cap must be at least {lo:.10g}.")
    if limits.floor is not None and limits.floor > hi:
        raise MlsynthConfigError(
            f"budget_floor={limits.floor!r} admits no design of {where}: every design cuts at most half its markets' "
            f"spend in some assignment, so budget_floor must be at most {hi:.10g}.")


def _sorted_pairs_cut(s: Sequence[float]) -> Tuple[float, float, float]:
    """``(most, least, sd)`` of pairing the ascending spends ``s`` as neighbours, computed as :func:`design_cut`."""
    return (math.fsum(s[1::2]), math.fsum(s[0::2]),
            math.hypot(*(s[i + 1] - s[i] for i in range(0, len(s) - 1, 2))) / 2.0)


def pairs_bounds(spend) -> Tuple[float, float, float]:
    """The least most, the greatest least and the least sd of the go-dark cut over every pairing of the markets
    spending ``spend``, each in closed form (module docstring): the sorted pairing when the count is even, and with an
    odd count each one's best over which market is left out (one O(n) pairing per choice). No pair: zeros."""
    s = sorted(float(v) for v in spend)
    if len(s) % 2 == 0:
        return _sorted_pairs_cut(s) if s else (0.0, 0.0, 0.0)
    cuts = [_sorted_pairs_cut(s[:k] + s[k + 1:]) for k in range(len(s))]
    return min(c[0] for c in cuts), max(c[1] for c in cuts), min(c[2] for c in cuts)


def _pairs_unreachable(spend, limits: BudgetLimits, rtol: float = 1e-9) -> Tuple[str, ...]:
    """The limits no pairing of ``spend`` meets, decided in closed form; each is passed by ``rtol`` of the spend
    before it counts, so a limit met only to rounding goes to the program. Even count: the sorted pairing meets every
    limit some pairing meets, so the check is joint. Odd count: each limit against its own best."""
    s = sorted(float(v) for v in spend)
    if len(s) % 2 == 0:
        most, least, sd = _sorted_pairs_cut(s) if s else (0.0, 0.0, 0.0)
    else:
        most, least, sd = pairs_bounds(s)
    return _broken(most, least, sd, limits, rtol * math.fsum(s))


def _splits(group: Sequence[int], max_size: int):
    """Every split of ``group`` into halves of 1 to ``max_size`` markets, its first market in half A."""
    first, rest = group[0], list(group[1:])
    for k in range(0, len(rest) + 1):
        if not 1 <= k + 1 <= max_size or not 1 <= len(rest) - k <= max_size:
            continue
        for combo in combinations(rest, k):
            chosen = set(combo)
            yield [first, *combo], [u for u in rest if u not in chosen]


def _admitted(A, B, borders, spend_gap) -> bool:
    if borders is not None and any(borders[a, b] for a in A for b in B):
        return False
    if spend_gap is not None:
        from .columns import split_meets_gap

        return split_meets_gap(spend_gap[0], A, B, spend_gap[1])
    return True


def split_columns(unit_indices, Ypre: np.ndarray, max_size: int, spend, *, objective: str = "ss_res",
                  weights: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None,
                  cov_scales: Optional[np.ndarray] = None, cov_weights: Optional[np.ndarray] = None,
                  unit_weights: Optional[np.ndarray] = None, borders: Optional[np.ndarray] = None,
                  spend_gap: Optional[Tuple[np.ndarray, float]] = None) -> List[dict]:
    """The columns of the program with budget rows: every group of 2 to ``2 max_size`` of ``unit_indices`` with each
    of its splits no other split of the group beats on both cost and ``|g|`` (module docstring). A split must keep
    bordering markets apart (``borders``) and its halves within ``spend_gap``, as the scorer requires
    (:func:`.columns.score_columns`). Each column is ``{"members", "score", "side_a", "side_b"}``, scored by
    :func:`.parallelism.score_split` on rows of ``Ypre``, ``cov`` and ``unit_weights``; ``spend`` is one per row."""
    idx = [int(u) for u in np.asarray(unit_indices, dtype=int)]
    cols = []
    for size in range(2, min(2 * int(max_size), len(idx)) + 1):
        for group in combinations(idx, size):
            options = []
            for A, B in _splits(group, int(max_size)):
                if not _admitted(A, B, borders, spend_gap):
                    continue
                s = score_split(Ypre, A, B, objective=objective, weights=weights, cov=cov, cov_scales=cov_scales,
                                cov_weights=cov_weights, unit_weights=unit_weights)
                gap = abs(math.fsum(float(spend[u]) for u in A) - math.fsum(float(spend[u]) for u in B))
                options.append((s, gap, A, B))
            options.sort(key=lambda o: (o[0], o[1]))
            least_gap = math.inf
            for s, gap, A, B in options:                  # the Pareto front: each kept split has a smaller gap
                if gap < least_gap:
                    least_gap = gap
                    cols.append({"members": np.array(sorted(group), dtype=int), "score": float(s),
                                 "side_a": np.array(A, dtype=int), "side_b": np.array(B, dtype=int)})
    return cols


def design_within_limits(unit_indices, Ypre: np.ndarray, max_size: int, spend, limits: BudgetLimits, *,
                         min_pairs: int = 1, backend: str = "auto", mip_rel_gap: float = 0.0,
                         mip_abs_gap: float = 0.0, where: str = "the arm", **score_kw) -> Tuple[List[dict], dict]:
    """The cheapest design of ``unit_indices`` whose go-dark cut meets ``limits``: the exact-cover program over
    :func:`split_columns` with one row per limit, solved by :func:`.mip.solve_partition`. Pairs (``max_size`` 1) on
    an odd count leave out the market whose absence gives the cheapest design that meets them.

    Returns ``(chosen, diagnostics)`` as ``solve_partition`` does, with ``path`` ``"budget_mip"``, ``n_columns`` and
    ``excluded_units``. Raises :class:`.structures.PangeoNoDesignError` naming the limits when no design meets them.
    ``score_kw`` are :func:`split_columns`'s scoring arguments."""
    idx = np.asarray(unit_indices, dtype=int)
    leave = int(max_size) == 1 and idx.size % 2 == 1

    def no_design(named):
        return PangeoNoDesignError(
            f"PANGEO: no design of {where} at max_supergeo_size={max_size} meets {named}"
            + (f" with min_pairs={min_pairs}" if min_pairs > 1 else "")
            + ": no assignment of its markets to pairs keeps the go-dark cut within them. Loosen the limits, or "
              "allow larger halves (max_supergeo_size).")

    if int(max_size) == 1:
        unreachable = _pairs_unreachable([spend[int(u)] for u in idx], limits)
        if unreachable:
            raise no_design(limits.named(only=unreachable))
    cols = split_columns(idx, Ypre, max_size, spend, **score_kw)
    n_groups = len(cols)
    if leave:
        cols += [{"members": np.array([u]), "score": 0.0, "side_a": np.array([u]), "side_b": np.array([], int)}
                 for u in idx.tolist()]
    hs = [_halves(spend, c) for c in cols]
    group = np.array([1.0] * n_groups + [0.0] * (len(cols) - n_groups))
    rows = []
    if limits.cap is not None:
        rows.append((np.array([max(h) for h in hs]) * group, limits.cap))
    if limits.floor is not None:
        rows.append((-np.array([min(h) for h in hs]) * group, -limits.floor))
    if limits.max_sd is not None:
        rows.append((np.array([(a - b) ** 2 for a, b in hs]) * group, 4.0 * limits.max_sd ** 2))
    if leave:
        rows.append((1.0 - group, 1.0))                   # at most one market left out
    if min_pairs > 1:
        rows.append((-group, -float(min_pairs)))          # the groups, not the market left out
    try:
        chosen, diag = _mip.solve_partition(cols, idx, 1, True, backend, mip_rel_gap, mip_abs_gap, rows=rows)
    except _mip.MipInfeasibleError:
        raise no_design(limits.named()) from None
    out = [c for c in chosen if len(c["side_b"])]
    excluded = [int(c["members"][0]) for c in chosen if not len(c["side_b"])]
    broken = broken_limits(out, spend, limits, rtol=1e-8)
    if broken:  # pragma: no cover - the rows are scaled and solved to a feasibility tolerance of 1e-9
        raise MlsynthEstimationError(
            f"PANGEO: the program with the budget rows returned a design of {where} that breaks {broken}.")
    diag = dict(diag, path="budget_mip", n_columns=len(cols), excluded_units=excluded, n_selected_pairs=len(out),
                objective_value=math.fsum(float(c["score"]) for c in out))
    return out, diag

