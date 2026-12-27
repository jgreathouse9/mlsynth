"""The lottery that treats one supergeo in three, and what every statistic becomes under each of its outcomes.

A group of three holds three supergeos and the draw treats one of them, each with probability 1/3, independently
across groups (:mod:`.triplets`). With K groups there are ``3^K`` assignments, all equally likely, so a test that
recomputes its statistic under each of them keeps its level at any K for any design fixed before the draw
(Ritzwoller, Romano and Shaikh, "Randomization Inference: Theory and Applications", arXiv 2406.09521v2, Theorem 2.1;
with drawn assignments, the one that was run among them, Remark 2.1). Nothing here needs the mirror symmetry a pair's
coin has: negating a group's contrast is not one of its outcomes.

Write ``x_kj`` for a quantity of supergeo j of group k, the treated one first (``j = 0``), and ``wn_k`` for the groups'
weights, which are fixed before the draw and sum to one. The contrast when supergeo j is the treated one is

    e_kj = x_kj - (the mean of the other two) = (3 x_kj - sum_i x_ki) / 2,

and under the assignment J the level's statistic is ``A_J = sum_k wn_k e_{k, J_k}`` (:func:`sums`). Suppose treatment
adds theta to the treated supergeo. Taking theta off supergeo 0 of every group and applying J changes the statistic to
``A_J - theta B_J``, where ``B_J = sum_k wn_k b(J_k)`` with ``b(0) = 1`` and ``b(1) = b(2) = -1/2`` (:func:`kept`). A
pair's coin gives the same two sums with ``b = +1, -1``, so the closed forms that invert the pairs' tests
(``effects._interval_from``, ``effects._accepted_set``) invert these.
"""

from __future__ import annotations

import itertools
from typing import Optional, Tuple

import numpy as np

from ...exceptions import MlsynthDataError

EXACT_GROUPS = 9
"""Groups up to which all ``3^K`` assignments are listed: ``3^9 = 19,683``, the last power of three within the number
of assignments drawn past it (``effects.DRAWN_SIGN_PATTERNS``)."""


def assignments(k: int, *, rng: Optional[np.random.Generator], draws: int = 20000) -> Tuple[np.ndarray, bool]:
    """Which supergeo of each of ``k`` groups is treated, one row an assignment: ``(J, exact)``.

    Entry 0 is the supergeo that was treated, so the first row, all zeros, is the assignment that was run. Up to
    ``EXACT_GROUPS`` groups the rows are every assignment and ``exact`` is True; past it they are the one that was run
    and ``draws - 1`` drawn from ``rng``."""
    if k < 1:
        raise MlsynthDataError("the lottery needs at least one group of three.")
    if k <= EXACT_GROUPS:
        return np.array(list(itertools.product(range(3), repeat=k)), dtype=np.int8), True
    J = rng.integers(0, 3, size=(draws, k), dtype=np.int8)
    J[0] = 0
    return J, False


def contrasts(x: np.ndarray) -> np.ndarray:
    """Each supergeo's value less the mean of its group's other two, for ``x`` of shape ``(K, 3)``. Formed from the two
    differences, so a level the three share drops out before anything is rounded to its size."""
    x = np.asarray(x, dtype=float)
    a, b, c = x[:, 0], x[:, 1], x[:, 2]
    return np.stack([(a - b) + (a - c), (b - a) + (b - c), (c - a) + (c - b)], axis=1) / 2.0


def sums(x: np.ndarray, wn: np.ndarray, J: np.ndarray) -> np.ndarray:
    """``A_J``: the weighted contrast of ``x`` under every assignment in ``J``."""
    return (np.asarray(wn, dtype=float) * contrasts(x)[np.arange(J.shape[1]), J]).sum(axis=1)


def treated_share(wn: np.ndarray, J: np.ndarray) -> np.ndarray:
    """The weight of the groups whose treated supergeo is the one that was treated, under every assignment."""
    return (J == 0) @ np.asarray(wn, dtype=float)


def kept(wn: np.ndarray, J: np.ndarray) -> np.ndarray:
    """``B_J``: what a unit effect on the supergeos that were treated adds to the statistic under every assignment."""
    return np.where(J == 0, 1.0, -0.5) @ np.asarray(wn, dtype=float)
