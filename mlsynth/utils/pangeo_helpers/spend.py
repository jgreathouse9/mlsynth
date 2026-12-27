"""Spend balance: how the treated halves' spend over the design window varies with the coins.

The supergeo paper's variance, ``Var(theta_hat) = sum_k (Z_k+ - Z_k-)^2 / B^2`` (Chen, Doudchenko, Jiang, Stein and
Ying, "Supergeo design: generalized matching for geographic experiments", arXiv:2301.12044v1, section 2, eq. (3)),
rests on its fixed-budget assumption: the spend of the treated geos less that of the control geos is the same
constant ``B`` whatever the coins (section 2, "Fixed budget", Assumption 2). A heavy-up whose extra spend is set after
the draw meets it by construction. A go-dark does not: it cuts each treated market's whole spend, so the cut is the
spend of whichever half each coin treats.

With pair k's halves spending ``S_k+`` and ``S_k-`` and ``A_k = +-1`` its coin, the treated spend is

    B(A) = B0 + sum_k A_k g_k / 2,    B0 = sum_k (S_k+ + S_k-) / 2,    g_k = S_k+ - S_k-.

The coins are independent and fair, so over them ``B(A)`` has mean ``B0``, half the designed markets' spend; ranges
over ``[sum_k min(S_k+, S_k-), sum_k max(S_k+, S_k-)]``, each pair's term reaching either end alone; and has
variance ``sum_k g_k^2 / 4``. Each market's spend is summed over the pre-period rows, the panel's record of what a
go-dark would cut. The sums are correctly rounded (:func:`math.fsum`), and each gap is formed from its two halves'
sums, never as a difference of totals. The standard deviation is :func:`math.hypot` of the gaps, which scales them
so that no square leaves the float range (squared, a gap past 1.3e154 is inf and one below 1.5e-154 is 0). Every
other sum is of nonnegative spends within the total, so a total within the largest float keeps them all finite,
and a total past it is refused.

A group of three supergeos treats one of them, each with probability 1/3 (:mod:`.one_of_three`). With supergeo j of
group k spending ``S_kj``, the treated spend has mean ``sum_kj S_kj / 3``, a third of the designed markets' spend,
ranges over ``[sum_k min_j S_kj, sum_k max_j S_kj]``, and has variance ``sum_k sum_{i<j} (S_ki - S_kj)^2 / 9``, the
variance of one draw from three written in its differences.
"""

from __future__ import annotations

import itertools
import math
import sys
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import MlsynthDataError
from .setup import PangeoInputs, build_post_matrix
from .structures import PangeoResults, SpendBalance, SpendBalanceReport


def market_spend(frame: pd.DataFrame, inputs: PangeoInputs, spend_col: str, unitid: str, time: str) -> np.ndarray:
    """Each designed market's spend summed over the rows of ``frame`` (the design window), in
    ``inputs.unit_names`` order.

    The rows are read as the outcome is (:func:`.setup.build_post_matrix`): a missing column, a duplicate or absent
    unit-period, and a missing or non-finite spend raise ``MlsynthDataError``. So does a negative spend, naming the
    market and the period (spend is an amount paid), and spend that sums past the largest float over the window.
    """
    if spend_col not in frame.columns:
        raise MlsynthDataError(f"spend_col {spend_col!r} is not a column of the panel.")
    S, labels = build_post_matrix(frame, inputs, spend_col, unitid, time)
    bad = np.argwhere(S < 0.0)
    if bad.size:
        i, t = bad[0]
        raise MlsynthDataError(
            f"spend_col {spend_col!r} is negative for market {inputs.unit_names[i]!r} in period {labels[t]!r} "
            f"({S[i, t]}); spend is an amount paid and cannot be negative.")
    try:
        _total(S.ravel(), f"spend_col {spend_col!r} over the design window")
    except ValueError as exc:
        raise MlsynthDataError(str(exc)) from None
    return np.array([math.fsum(row) for row in S], dtype=float)


def _total(values, what: str) -> float:
    """``math.fsum(values)``, refused with ``ValueError`` when the sum of these nonnegative finite values is past the
    largest float: every other sum the report forms is of some of them, so a total within it keeps them finite."""
    try:
        return math.fsum(values)
    except OverflowError:
        raise ValueError(f"{what} sums past the largest float ({sys.float_info.max:.4g}); rescale the spend, "
                         "whose balance is read in shares of the total.") from None


def _check_halves(halves: Sequence[Tuple[float, ...]], periods: int) -> None:
    if int(periods) < 1:
        raise ValueError(f"periods must be at least 1, not {periods!r}.")
    if len({len(h) for h in halves}) > 1:
        raise ValueError("every group must have the same number of supergeos.")
    for k, sides in enumerate(halves):
        for v in sides:
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"pair {k}'s halves must spend a finite, non-negative amount; got {tuple(sides)!r}.")
    _total((v for h in halves for v in h), "The halves' spend")


def spend_balance(halves: Sequence[Tuple[float, ...]], periods: int) -> SpendBalanceReport:
    """The :class:`.SpendBalanceReport` of pairs whose halves spend ``halves``: one ``(treated, control)`` per pair,
    the treated half first as the coins drew it, each summed over ``periods`` design-window periods. Groups of three
    give three spends each, the treated supergeo's first.

    Raises ``ValueError`` for a negative or non-finite spend, for halves whose spend sums past the largest float, and
    for ``periods`` below 1.
    """
    _check_halves(halves, periods)
    lo = [min(h) for h in halves]
    hi = [max(h) for h in halves]
    gaps = [a - b for h in halves for a, b in itertools.combinations(h, 2)]     # one a pair, three a group of three
    sides = len(halves[0]) if halves else 2                                     # the sd: hypot / 2 or / 3
    return SpendBalanceReport(
        total=math.fsum(v for h in halves for v in h),
        treated=math.fsum(h[0] for h in halves),
        least=math.fsum(lo),
        most=math.fsum(hi),
        sd=math.hypot(*gaps) / float(sides),
        largest_gap=max((abs(b - a) / sum(h) if sum(h) > 0.0 else 0.0 for a, b, h in zip(lo, hi, halves)),
                        default=0.0),
        n_pairs=len(halves),
        periods=int(periods),
    )


def combine(arms: Mapping[Any, SpendBalanceReport], periods: int) -> SpendBalanceReport:
    """The program's report from its arms': the arms' coins are independent, so their treated spends, ranges and
    variances add. Raises ``ValueError`` when the arms' spend sums past the largest float."""
    reports = list(arms.values())
    return SpendBalanceReport(
        total=_total((r.total for r in reports), "The arms' spend"),
        treated=math.fsum(r.treated for r in reports),
        least=math.fsum(r.least for r in reports),
        most=math.fsum(r.most for r in reports),
        sd=math.hypot(*(r.sd for r in reports)),
        largest_gap=max((r.largest_gap for r in reports), default=0.0),
        n_pairs=sum(r.n_pairs for r in reports),
        periods=int(periods),
    )


def compute_spend_balance(results: PangeoResults, labels: Sequence[Any], spend: np.ndarray,
                          periods: int) -> SpendBalance:
    """The program's and every arm's spend balance, from the pairs as drawn and ``spend``, each market's spend over
    the design window in ``labels`` order (:func:`market_spend`)."""
    by_market = dict(zip(labels, map(float, spend)))
    arms = {}
    for arm, design in results.arm_designs.items():
        halves = [tuple(math.fsum(by_market[u] for u in side) for side in (p.treatment, *(p.controls or [p.control])))
                  for p in design.pairs]
        arms[arm] = spend_balance(halves, periods)
    return SpendBalance(program=combine(arms, periods), arms=arms)
