"""Border share: how much of an arm's shared border separates a treated market from a control market.

A treated market beside a control market is where a campaign can reach the control side (spillover) or draw its
customers across (substitution), so the border length between the two arms bounds how much of the comparison either
can touch. ``adjacency`` gives the border length between two markets: a square ``DataFrame`` indexed and columned by
market, symmetric, non-negative and finite, the diagonal not read. It is the same shape the conflict matrix of SYNDES,
LEXSCM and TBR takes (:func:`mlsynth.utils.fast_scm_helpers.conflict.build_conflict_matrix`), with lengths in place of
a threshold.

Every border between two of an arm's designed markets falls in one of three parts. Between the two halves of one
pair it separates treatment from control whatever the pair's coin; inside one half it never does; between two pairs
it does with probability 1/2, since the pairs' coins are independent fair coins. The expected share is the
length-weighted mean of those three scores, and the realized share reads the coins drawn.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from ...exceptions import MlsynthConfigError, MlsynthDataError
from .structures import BorderShareReport, PangeoResults


def check_adjacency(adjacency: pd.DataFrame) -> None:
    """Refuse an ``adjacency`` matrix that cannot be a table of border lengths.

    Raises ``ValueError`` (the config validator's convention) when a market is named twice on either axis, the rows
    and columns name different markets, an entry is not a number, an entry is negative or not finite, or the matrix
    is not symmetric. The message names the offending market or pair. The diagonal is checked like any entry but never
    read as a border.
    """
    for axis, labels in (("rows", adjacency.index), ("columns", adjacency.columns)):
        twice = labels[labels.duplicated()]
        if len(twice):
            raise ValueError(f"adjacency names market {twice[0]!r} more than once in its {axis}.")
    if set(adjacency.index) != set(adjacency.columns):
        odd = sorted(map(repr, set(adjacency.index) ^ set(adjacency.columns)))
        raise ValueError(f"adjacency must be indexed and columned by the same markets; only one axis has "
                         f"{', '.join(odd[:5])}.")
    try:
        M = adjacency.loc[:, list(adjacency.index)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"adjacency entries must be numbers (border lengths): {exc}") from exc
    labels = list(adjacency.index)
    bad = np.argwhere(~np.isfinite(M))
    if bad.size:
        i, j = bad[0]
        raise ValueError(f"adjacency entries must be finite; ({labels[i]!r}, {labels[j]!r}) is {M[i, j]}.")
    bad = np.argwhere(M < 0)
    if bad.size:
        i, j = bad[0]
        raise ValueError(f"adjacency entries are border lengths and cannot be negative; ({labels[i]!r}, "
                         f"{labels[j]!r}) is {M[i, j]}.")
    bad = np.argwhere(M != M.T)
    if bad.size:
        i, j = bad[0]
        raise ValueError(f"adjacency must be symmetric (a border has one length): ({labels[i]!r}, {labels[j]!r}) "
                         f"is {M[i, j]} but ({labels[j]!r}, {labels[i]!r}) is {M[j, i]}.")


def border_weights(labels: Sequence[Any], adjacency: pd.DataFrame) -> np.ndarray:
    """The border lengths between the panel's markets, in ``labels`` order (the diagonal as given, never read).

    ``adjacency`` has passed :func:`check_adjacency`; it may name markets the panel does not have (a national map for
    a state's panel), and those are dropped. A panel market it does not name raises ``MlsynthDataError`` naming the
    market, which is also how a mismatch of identifiers (``"Miami Dade"`` against ``"Miami-Dade"``, or integers
    against strings) shows.
    """
    named = set(adjacency.index)
    missing = [u for u in labels if u not in named]
    if missing:
        raise MlsynthDataError(
            f"adjacency has no row for {len(missing)} of the panel's markets: "
            f"{', '.join(map(repr, missing[:5]))}{' ...' if len(missing) > 5 else ''}. Give every market a row and a "
            f"column (all zeros for a market with no border), keyed by the panel's unit identifiers.")
    return adjacency.loc[list(labels), list(labels)].to_numpy(dtype=float)


def kept_apart(W: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """The markets ``separate_halves`` keeps out of opposite halves of one pair: ``W > threshold``, entry by entry.

    ``W`` is :func:`border_weights`'s matrix. At ``threshold`` 0 the rule is "a positive entry", which reads a table
    of border lengths: zero means no border. A table of commuting or shopping flows has a positive entry for almost
    every two markets, so 0 would keep almost every two markets apart and leave no design; a threshold in the
    table's own units names the flows that count. The comparison is strict, so an entry equal to the threshold is
    not kept apart and 0 gives the rule the setting had before the threshold existed. The result is symmetric where
    ``W`` is, and a higher threshold keeps no new pair apart.

    Raises
    ------
    MlsynthConfigError
        If ``threshold`` is not finite and non-negative.
    """
    t = float(threshold)
    if not (np.isfinite(t) and t >= 0.0):
        raise MlsynthConfigError(f"separate_threshold must be finite and non-negative; got {threshold!r}.")
    return np.asarray(W, dtype=float) > t


def border_share(groups: Sequence[Tuple[np.ndarray, np.ndarray]], W: np.ndarray) -> BorderShareReport:
    """The share of the border between the designed markets that separates treatment from control.

    Parameters
    ----------
    groups : sequence of (treated, control)
        One entry per pair: the integer indices into ``W`` of its treated half and of its control half.
    W : np.ndarray
        Symmetric ``(n, n)`` matrix of non-negative border lengths. Its diagonal is not read, nor any row of a market
        in no pair.

    Returns
    -------
    BorderShareReport
        Over the coins, a border between the halves of one pair scores 1, one inside a half 0, and one between two
        pairs 1/2; ``expected`` is the length-weighted mean score. ``realized`` is the length share of the borders
        with a treated market on one side and a control market on the other, as ``groups`` labels them.
    """
    n = W.shape[0]
    pair = np.full(n, -1)
    treated = np.zeros(n, dtype=bool)
    for g, (t, c) in enumerate(groups):
        pair[np.asarray(t, dtype=int)] = g
        pair[np.asarray(c, dtype=int)] = g
        treated[np.asarray(t, dtype=int)] = True
    inside = np.flatnonzero(pair >= 0)
    L = np.triu(W[np.ix_(inside, inside)], 1)                     # each border once, the diagonal left out
    p, tr = pair[inside], treated[inside]
    same_pair = p[:, None] == p[None, :]
    apart = tr[:, None] != tr[None, :]                            # a treated market beside a control market
    total = float(L.sum())
    n_borders = int(np.count_nonzero(L > 0))
    if total == 0.0:
        nan = float("nan")
        return BorderShareReport(expected=nan, realized=nan, across_halves=nan, within_halves=nan,
                                 between_pairs=nan, total_border=0.0, n_borders=0)
    across = float(L[same_pair & apart].sum()) / total
    within = float(L[same_pair & ~apart].sum()) / total
    between = float(L[~same_pair].sum()) / total
    return BorderShareReport(
        expected=across + between / 2.0,
        realized=float(L[apart].sum()) / total,
        across_halves=across,
        within_halves=within,
        between_pairs=between,
        total_border=total,
        n_borders=n_borders,
    )


def compute_border_share(results: PangeoResults, labels: Sequence[Any],
                         adjacency: pd.DataFrame) -> Dict[Any, BorderShareReport]:
    """Every arm's :class:`BorderShareReport`, from its pairs as drawn and ``adjacency`` over the panel's ``labels``."""
    W = border_weights(labels, adjacency)
    at = {u: i for i, u in enumerate(labels)}
    out: Dict[Any, BorderShareReport] = {}
    for arm, design in results.arm_designs.items():
        groups = [(np.array([at[u] for u in pair.treatment], dtype=int),
                   np.array([at[u] for u in pair.control], dtype=int)) for pair in design.pairs]
        out[arm] = border_share(groups, W)
    return out
