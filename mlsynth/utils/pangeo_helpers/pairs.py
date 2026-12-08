"""PANGEO's pairs (``max_supergeo_size=1``) on the exact path: a closed form where one exists, the blossom
matcher elsewhere.

With Q = 1 every supergeo is one unit, so a design of an arm is a perfect matching of its units, and the
exact-cover MIP of :mod:`.mip` is the minimum-weight perfect matching problem on the complete graph of the arm's
units (Edmonds, "Maximum matching and a polyhedron with 0,1-vertices", J. Res. NBS 69B (1965) 125-130). Two cases
follow, closed form first (CLAUDE.md invariant 8):

* The supergeo paper's objective (Chen, Doudchenko, Jiang, Stein and Ying, "Supergeo design: generalized matching
  for geographic experiments", arXiv:2301.12044, eq. 3), the squared difference of the two units' totals over the
  estimation window, with no covariate penalty. The cost of a pair is a convex function of the difference of two
  scalars, and the pairing of neighbours in sorted order of the totals is optimal: if a <= b <= c <= d, then
  (b - a)^2 + (d - c)^2 <= (c - a)^2 + (d - b)^2 and <= (d - a)^2 + (c - b)^2, so any pairing with two crossing or
  nested pairs is no cheaper after uncrossing them, and a pairing with neither is the sorted one. This is
  :func:`sorted_pairing`, O(n log n). It is also the MSE-optimal randomized design when the total orders the
  units' expected outcomes: among stratified randomizations that treat each unit with probability one half, the
  difference in means is most precise under pairs of neighbours in the order of E[Y(1) + Y(0) | X] (Bai,
  "Optimality of Matched-Pair Designs in Randomized Controlled Trials", American Economic Review 112(12) (2022)
  3911-3940, Theorems 1 and 2; the rearrangement inequality is his Lemma B.1).
* Every other Q = 1 cost: the trajectory objectives (``ss_res``, ``r2``, ``weighted``) and any objective with a
  covariate penalty. The cost of a pair is not a function of one scalar per unit, there is no closed form, and the
  matching is solved by Edmonds' blossom algorithm (:func:`.matching.min_weight_matching`), which returns the dual
  certificate that proves the pairing optimal.

An arm with an odd number of units has no perfect matching, so one market is left out: the one whose removal
lets the rest pair at the least cost. Under the closed form's condition it sits at an even position of the sorted
totals, found by one scan (:func:`sorted_pairing_drop_one`); under every other cost the matcher's dummy market,
joined to every market at cost 0, picks it (Kaibel and Walter, arXiv:1703.09505, 2017).

Pair exclusion (``drop_pairs``; PANGEO_ROADMAP.md, phase 5) leaves out k of the n // 2 pairs at design time, by one
of two rules:

* ``"nested"``, Trimmed Match Design's (Chen, Longfils and Remy, "Trimmed Match Design for Randomized Paired Geo
  Experiments", arXiv:2105.07060, 2021, section 3): the full optimal pairing above, less its k costliest pairs;
* ``"optimal"``: the least-cost matching of n // 2 - k pairs, re-paired. Under the closed form's condition some
  optimal k-matching pairs only neighbours in sorted order (the exchange argument above: a pair spanning a market
  either swaps it in when it is unpaired, or re-pairs the four markets as neighbours at no more cost, and each
  exchange shortens the pairs' total span in rank), so a dynamic program over the sorted order,
  f(i, j) = min(f(i - 1, j), f(i - 2, j - 1) + (s_i - s_{i-1})^2), gives every count at once in O(n^2)
  (:func:`_sorted_k_pairs`). Under every other cost the matcher runs on the n markets and n - 2(n // 2 - k)
  dummy markets, each joined to every market at cost 0 and to every other dummy at a cost above any saving, so
  a perfect matching with no dummy-dummy pair is a matching of n // 2 - k real pairs, and the least-cost one is
  the matcher's (the construction behind the cardinality-optimality of Edmonds' intermediate matchings: Kaibel
  and Walter, above).

The two rules differ in general: an augmenting path changes pairs already formed, so the best k pairs need not lie
in the full pairing. The count is chosen on held-out data by :func:`holdout_criterion` and :func:`choose_drop`
(Trimmed Match Design's cost-adjusted RMSE of the ratio estimator, in closed form), capped by
:func:`exclusion_cap`.
"""
from __future__ import annotations

import math
import time
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError, MlsynthEstimationError
from .matching import check_certificate, min_weight_matching


def sorted_pairing(z: Sequence[float]) -> List[Tuple[int, int]]:
    """The optimal pairing of positions ``0..len(z)-1`` under the cost ``(z_a - z_b)^2``: neighbours in sorted
    order of ``z``, equal values ordered by position (the exchange argument in the module docstring).

    Returns the pairs as ``(i, j)`` with ``i < j``, in sorted order of ``z``. Raises ValueError for an odd count,
    which has no perfect pairing.
    """
    z = np.asarray(z, dtype=float)
    if len(z) % 2:
        raise ValueError(f"a perfect pairing needs an even count, not {len(z)}")
    order = np.lexsort((np.arange(len(z)), z))
    return [tuple(sorted((int(order[k]), int(order[k + 1])))) for k in range(0, len(z), 2)]


def sorted_pairing_drop_one(z: Sequence[float]) -> Tuple[List[Tuple[int, int]], int]:
    """The optimal pairing of all but one of the odd number of positions ``0..len(z)-1`` under the cost
    ``(z_a - z_b)^2``, as ``(pairs, dropped)``: the position left out and the neighbour pairing of the rest.

    Whatever position is left out, the rest pair best as neighbours in sorted order (:func:`sorted_pairing`), so
    the optimum is the least over the n candidates of that pairing's cost. Only even positions k of the sorted
    order need checking: leaving out k odd pairs k + 1 with k - 1, leaving out k - 1 pairs it with k, everything
    else is the same, and k is nearer to k + 1. With A_t the cost of the pair (2t, 2t + 1) and B_t of
    (2t + 1, 2t + 2), leaving out 2j costs sum_{t<j} A_t + sum_{t>=j} B_t: a prefix sum and a suffix sum, each a
    sum of non-negative terms, so one O(n) scan after the sort. Ties go to the lowest sorted position (the lowest
    total, then the lowest position). Raises ValueError for an even count.
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    if n % 2 == 0:
        raise ValueError(f"leaving one position out needs an odd count, not {n}")
    order = np.lexsort((np.arange(n), z))
    s = z[order]
    m = n // 2
    A = (s[1:2 * m:2] - s[0:2 * m:2]) ** 2               # (2t, 2t + 1), t < m
    B = (s[2:2 * m + 1:2] - s[1:2 * m:2]) ** 2           # (2t + 1, 2t + 2), t < m
    prefix = np.concatenate(([0.0], np.cumsum(A)))
    suffix = np.concatenate((np.cumsum(B[::-1])[::-1], [0.0]))
    j = int(np.argmin(prefix + suffix))
    pairs = [tuple(sorted((int(order[2 * t]), int(order[2 * t + 1])))) for t in range(j)]
    pairs += [tuple(sorted((int(order[2 * t + 1]), int(order[2 * t + 2])))) for t in range(j, m)]
    return pairs, int(order[2 * j])


EXCLUSION_METHODS = ("nested", "optimal")

#: Held-out spend at or below this makes a design's criterion infinite (Trimmed Match Design's _SPEND_TOLERANCE).
SPEND_TOLERANCE = 1e-10


def _sorted_k_pairs(z: np.ndarray, kept: Sequence[int]) -> List[List[Tuple[int, int]]]:
    """The least-cost ``k`` disjoint pairs of positions ``0..len(z)-1`` under ``(z_a - z_b)^2``, for each ``k`` in
    ``kept``, from one dynamic program over the sorted order (the module docstring). Each pair is two neighbours in
    that order, equal values ordered by position; a strict improvement is needed to pair, so ties keep the earlier
    markets unpaired."""
    n = len(z)
    m = n // 2
    order = np.lexsort((np.arange(n), z))
    s = z[order]
    f = np.full((n + 1, m + 1), np.inf)
    f[:, 0] = 0.0
    paired = np.zeros((n + 1, m + 1), dtype=bool)
    for i in range(2, n + 1):
        d = s[i - 1] - s[i - 2]
        take = f[i - 2, :m] + d * d
        paired[i, 1:] = take < f[i - 1, 1:]
        f[i, 1:] = np.where(paired[i, 1:], take, f[i - 1, 1:])
    out = []
    for k in kept:
        i, j, got = n, int(k), []
        while j > 0:
            if paired[i, j]:
                got.append(tuple(sorted((int(order[i - 2]), int(order[i - 1])))))
                i, j = i - 2, j - 1
            else:
                i -= 1
        out.append(got[::-1])
    return out


def _check_drop(n: int, drop_pairs: int, min_pairs: int, method: str) -> int:
    """The number of pairs kept after dropping ``drop_pairs`` of an arm's n // 2, or MlsynthConfigError."""
    if isinstance(drop_pairs, (bool, np.bool_)) or not isinstance(drop_pairs, (int, np.integer)) or drop_pairs < 0:
        raise MlsynthConfigError(f"PANGEO: drop_pairs must be a non-negative integer, not {drop_pairs!r}.")
    if method not in EXCLUSION_METHODS:
        raise MlsynthConfigError(f"PANGEO: the exclusion method must be one of {EXCLUSION_METHODS}, not {method!r}.")
    available = n // 2
    if drop_pairs and drop_pairs >= available:
        raise MlsynthConfigError(
            f"PANGEO: excluding {drop_pairs} pairs of an arm of {n} units, which forms {available}, excludes every "
            "pair: no design remains.")
    kept = available - int(drop_pairs)
    if kept < min_pairs:
        raise MlsynthConfigError(
            f"PANGEO: excluding {drop_pairs} of {available} pairs leaves {kept}, fewer than min_pairs={min_pairs}.")
    return kept


def exclusion_cap(n_units: int, min_pairs: int, share: float) -> int:
    """The most pairs an arm of ``n_units`` may exclude: the share ``share`` of its n // 2 pairs, rounded down in
    exact arithmetic on the share's double, and no more than leaves ``min_pairs``; never below zero."""
    available = int(n_units) // 2
    by_share = math.floor(Fraction(float(share)) * available)
    return int(max(0, min(by_share, available - int(min_pairs))))


def holdout_criterion(chosen: Sequence[dict], y: np.ndarray, s: np.ndarray) -> float:
    """A design's cost-adjusted RMSE of the ratio estimator on a held-out window, up to a constant of the window:
    sqrt(sum_k D_k^2) over the spend of the design's markets, D_k pair k's difference of its halves' totals ``y``
    (one per market, over the window) and ``s`` each market's spend over it. At a fixed budget B the ratio's RMSE
    is sqrt(sum_k D_k^2) / B (Chen, Doudchenko, Jiang, Stein and Ying, arXiv:2301.12044v1, eq. 3), and Trimmed
    Match Design divides it by the share of the window's spend in the experiment (its ``create_output_table``).
    Infinite when that spend is at most ``SPEND_TOLERANCE``, a design Trimmed Match Design skips."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    D = np.array([math.fsum(y[np.asarray(c["side_a"], dtype=int)]) - math.fsum(y[np.asarray(c["side_b"], dtype=int)])
                  for c in chosen], dtype=float)
    spend = math.fsum(float(s[int(u)]) for c in chosen for u in c["members"])
    if not spend > SPEND_TOLERANCE:
        return float("inf")
    return float(np.linalg.norm(D) / spend)


def choose_drop(curve: Sequence[float]) -> int:
    """The count of least criterion in a curve indexed by the number of pairs dropped, the fewest among ties
    (Trimmed Match Design's ``idxmin`` over its designs, in order from none dropped). Raises MlsynthDataError when
    no value is finite: no design spends on the held-out window."""
    c = np.asarray(curve, dtype=float)
    if not np.isfinite(c).any():
        raise MlsynthDataError(
            "PANGEO: no count of excluded pairs can be chosen: no design spends more than "
            f"{SPEND_TOLERANCE:g} on the held-out window, so the cost-adjusted RMSE is undefined for every count.")
    return int(np.argmin(c))


def _check_arm(n: int, min_pairs: int) -> None:
    """An arm of n units gives n // 2 pairs (an empty arm none, an odd arm leaves one out)."""
    if n // 2 < min_pairs:
        raise MlsynthEstimationError(
            f"PANGEO: an arm of {n} units gives {n // 2} pairs, fewer than min_pairs={min_pairs}.")


def solve_pairs(candidates: Optional[List[dict]], unit_indices: np.ndarray, *,
                totals: Optional[np.ndarray] = None, min_pairs: int = 1, drop_pairs: int = 0,
                method: str = "nested"):
    """The optimal design of pairs of one arm, as ``(chosen, diagnostics)``.

    ``chosen`` is a list of ``{"members", "score", "side_a", "side_b"}`` dicts, the contract of
    :func:`.mip.solve_partition`. With ``totals`` (one per unit of ``unit_indices``, the units' totals over the
    estimation window) the pairs are :func:`sorted_pairing`'s and each score is the squared difference of the
    totals; ``candidates`` is not read. Without ``totals``, ``candidates`` must hold every pair of the arm's units
    with its score, and the pairs are the blossom matcher's, with its certificate on the diagnostics.

    An odd arm leaves one unit out, by the closed form's scan or by the matcher's dummy; the diagnostics'
    ``excluded_units`` lists it (empty for an even arm).

    ``drop_pairs`` excludes that many of the n // 2 pairs by ``method``, ``"nested"`` or ``"optimal"`` (the module
    docstring); ``excluded_units`` then lists every unit in no kept pair, and the diagnostics carry
    ``drop_pairs`` and ``exclusion_method``. With ``drop_pairs=0`` the design is the one without exclusion.

    Raises MlsynthEstimationError for an arm too small for ``min_pairs`` (an empty one included) and a
    candidate list missing a pair's score, and MlsynthConfigError for a ``drop_pairs`` that is not a
    non-negative integer, excludes every pair or leaves fewer than ``min_pairs``, and for an unknown method.
    """
    return pair_family(candidates, unit_indices, totals=totals, min_pairs=min_pairs, drops=(drop_pairs,),
                       method=method)[0]


def pair_family(candidates: Optional[List[dict]], unit_indices: np.ndarray, *,
                totals: Optional[np.ndarray] = None, min_pairs: int = 1, max_drop: Optional[int] = None,
                drops: Optional[Sequence[int]] = None, method: str = "nested"):
    """:func:`solve_pairs` at each count of pairs dropped, ``0..max_drop`` (or the counts ``drops``), as a list of
    ``(chosen, diagnostics)``, from one sort, dynamic program or full matching where the rule allows."""
    unit_indices = np.asarray(unit_indices)
    n = len(unit_indices)
    _check_arm(n, min_pairs)
    if drops is None:
        drops = range(int(max_drop) + 1)
    drops = list(drops)
    kept = [_check_drop(n, d, min_pairs, method) for d in drops]
    t0 = time.perf_counter()
    family = []
    if totals is not None:
        totals = np.asarray(totals, dtype=float)
        base = None
        if any(d == 0 or method == "nested" for d in drops):
            base = _closed_pairs(totals, unit_indices)
        dp = iter(_sorted_k_pairs(totals, [k for d, k in zip(drops, kept) if d and method == "optimal"]))
        for d, k in zip(drops, kept):
            if d == 0:
                pairs = base[0]
            elif method == "nested":
                pairs = _trim(base[0], totals, k)
            else:
                pairs = next(dp)
            family.append(_closed_design(pairs, totals, unit_indices, d, method))
    else:
        W, by_pair = _pair_costs(candidates, unit_indices)
        full = None
        for d, k in zip(drops, kept):
            if d == 0 or method == "nested":
                if full is None:
                    full = min_weight_matching(W)
                result, M = full, W
            else:
                M = _with_dummies(W, n - 2 * k)
                result = min_weight_matching(M)
            pairs = [(a, b) for a, b in result["pairs"] if b < n]
            if d and method == "nested":
                pairs = [pairs[r] for r in np.argsort([W[a, b] for a, b in pairs], kind="stable")[:k]]
            family.append(_matched_design(pairs, result, M, W, by_pair, unit_indices, candidates, d, method))
    seconds = float(time.perf_counter() - t0)
    for _, diag in family:
        diag["solve_seconds"] = seconds
    return family


def _closed_pairs(totals, unit_indices):
    """The full closed-form pairing: sorted neighbours, or the odd arm's scan, as ``(pairs, dropped)``."""
    if len(totals) % 2:
        return sorted_pairing_drop_one(totals)
    return sorted_pairing(totals), None


def _trim(pairs, totals, k):
    """The ``k`` cheapest of ``pairs`` under the squared difference of totals, ties in the order given."""
    cost = [(float(totals[a]) - float(totals[b])) ** 2 for a, b in pairs]
    return [pairs[r] for r in np.argsort(cost, kind="stable")[:k]]


def _excluded(pairs, unit_indices):
    used = {v for p in pairs for v in p}
    return [int(unit_indices[i]) for i in range(len(unit_indices)) if i not in used]


def _closed_design(pairs, totals, unit_indices, drop, method):
    chosen = []
    for a, b in pairs:
        d = float(totals[a]) - float(totals[b])
        chosen.append({"members": np.array([unit_indices[a], unit_indices[b]]), "score": d * d,
                       "side_a": np.array([unit_indices[a]], dtype=int),
                       "side_b": np.array([unit_indices[b]], dtype=int)})
    extra = {"path": "closed_form_sorted_pairs", "n_candidate_pairs": 0,
             "solver_name": "sorted pairing (closed form)"}
    return chosen, _diagnostics(extra, chosen, _excluded(pairs, unit_indices), drop, method)


def _pair_costs(candidates, unit_indices):
    n = len(unit_indices)
    pos = {int(u): k for k, u in enumerate(unit_indices)}
    W = np.full((n, n), np.inf)
    np.fill_diagonal(W, 0.0)
    by_pair = {}
    for c in candidates:
        i, j = (pos[int(u)] for u in c["members"])
        W[i, j] = W[j, i] = float(c["score"])
        by_pair[(min(i, j), max(i, j))] = c
    if not np.isfinite(W).all():
        missing = int((~np.isfinite(W)).sum() // 2)
        raise MlsynthEstimationError(
            f"PANGEO: the pairs path needs every pair's score; {missing} of the arm's pairs have none.")
    return W, by_pair


def _with_dummies(W, d):
    """W bordered by ``d`` dummy markets: 0 to every market, and to each other a cost above any saving (a
    dummy-dummy pair beside a real pair (a, b) re-pairs as two dummy-real pairs, saving big + W[a, b], a saving
    for any big above -min W)."""
    n = len(W)
    off = W[~np.eye(n, dtype=bool)]
    big = float(np.abs(off).max()) + 1.0 if off.size else 1.0
    M = np.zeros((n + d, n + d))
    M[:n, :n] = W
    M[n:, n:] = big
    np.fill_diagonal(M, 0.0)
    return M


def _matched_design(pairs, result, M, W, by_pair, unit_indices, candidates, drop, method):
    chosen = [by_pair[(min(a, b), max(a, b))] for a, b in pairs]
    extra = {"path": "blossom_matching", "n_candidate_pairs": len(candidates),
             "solver_name": "Edmonds blossom matching",
             "certificate_violation": float(check_certificate(M, result)),
             "certificate_tolerance": float(result["tolerance"]),
             "n_blossoms": len(result["blossoms"])}
    return chosen, _diagnostics(extra, chosen, _excluded(pairs, unit_indices), drop, method)


def _diagnostics(extra, chosen, excluded, drop, method):
    return {**extra, "excluded_units": excluded,
            "objective_value": float(sum(c["score"] for c in chosen)), "status": "optimal",
            "proved_optimal": True, "solve_seconds": 0.0, "n_selected_pairs": len(chosen), "backend": None,
            "drop_pairs": int(drop), "exclusion_method": method}

