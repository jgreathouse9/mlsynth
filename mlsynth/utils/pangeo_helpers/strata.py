"""Strata built from the design's own cost: the rows a pair's cost is a squared distance between, and the merge of a
stratum too small to hold a pair into the stratum it costs least to join.

The rows. A pair of markets a, b on the estimation window costs, under ``ss_res``, the sum over periods of the squared
difference of their level-removed paths; under ``weighted`` the same sum with the recency weights; under
``supergeo_total`` the squared difference of their totals; and each covariate adds the squared difference of the
markets' values over the covariate's scale, times its weight (columns.py, ``_traj``, ``_covterm``). So the pair costs
the squared Euclidean distance between the two markets' rows

    x_i = (sqrt(w_t) (y_it - ybar_i))_t , (sqrt(omega_j) (c_ij - cbar_j) / s_j)_j

(the first block replaced by the total sum_t y_it under ``supergeo_total``). Under ``r2`` the cost is a ratio and
the rows are those of ``ss_res``, a criterion for grouping markets, not the cost.

The merge. A stratum's within-stratum sum of squares W on these rows bounds its optimal design's cost: the squared
distances over the pairs of n markets sum to n W, so a perfect matching drawn at random costs n W / (n - 1) on
average (benchmarks/studies/supergeo/PANGEO_ROADMAP.md, phase 4b, and ``strata_bound.py``). Joining strata a and b
raises W by n_a n_b / (n_a + n_b) |m_a - m_b|^2, m the centroids (Ward's increase; the identity follows from
splitting each market's deviation from the joint centroid at its own stratum's centroid). The roadmap's phase 4b
gives the sources for building a hierarchy upward by this criterion around a partition given in advance. A stratum
of fewer markets than a pair needs joins the stratum under the same parent whose W it raises least, or, when it is
the only stratum under its parent, the least costly stratum under the nearest ancestor that holds another.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError

_OBJECTIVES = ("ss_res", "r2", "weighted", "supergeo_total")


def cost_rows(
    Y: np.ndarray,
    objective: str,
    *,
    weights: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    cov_scales: Optional[np.ndarray] = None,
    cov_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Each market's row, so that a pair's cost under ``objective`` is the squared distance between their rows.

    ``Y`` is the estimation window, one row per market; ``weights`` the per-period weights of ``weighted``;
    ``cov``, ``cov_scales`` and ``cov_weights`` the covariates as the cost uses them. The levels are removed from
    the data first (the two-pass algorithm; CLAUDE.md invariant 9)."""
    if objective not in _OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {sorted(_OBJECTIVES)}.")
    Y = np.asarray(Y, dtype=float)
    if objective == "supergeo_total":
        blocks = [Y.sum(axis=1, keepdims=True)]
    elif objective == "weighted":
        w = np.asarray(weights, dtype=float)
        mu = (Y @ w) / w.sum()
        blocks = [(Y - mu[:, None]) * np.sqrt(w)[None, :]]
    else:
        blocks = [Y - Y.mean(axis=1, keepdims=True)]
    if cov is not None:
        C = np.asarray(cov, dtype=float)
        om = np.ones(C.shape[1]) if cov_weights is None else np.asarray(cov_weights, dtype=float)
        blocks.append((C - C.mean(axis=0)) * (np.sqrt(om) / np.asarray(cov_scales, dtype=float))[None, :])
    return np.hstack(blocks)


def ward_increase(X: np.ndarray, a: Sequence[int], b: Sequence[int]) -> float:
    """The rise in the within-stratum sum of squares when strata ``a`` and ``b`` (rows of ``X``) are joined."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    d = X[a].mean(axis=0) - X[b].mean(axis=0)
    return float(a.size * b.size / (a.size + b.size) * np.dot(d, d))


def _path(label: Any, depth: int) -> tuple:
    return tuple(label) if depth > 1 else (label,)


def _shared(p: tuple, q: tuple) -> int:
    k = 0
    while k < min(len(p), len(q)) and p[k] == q[k]:
        k += 1
    return k


def merge_small_cells(
    cells: Dict[Any, np.ndarray],
    X: np.ndarray,
    depth: int,
    min_units: int = 2,
) -> Tuple[Dict[Any, np.ndarray], Dict[Any, List[Any]]]:
    """Merge every cell of fewer than ``min_units`` markets into the cell it raises W least, nearest relatives first.

    ``cells`` maps each stratum label of one arm to its rows of ``X``; ``depth`` is the number of strata columns (a
    label is the tuple of its columns' values when there are several). Each pass takes the first cell in the strata's
    order that cannot hold a pair, finds the cells that share the longest stretch of its path from the broadest
    column down, and joins it to the one among them with the least Ward increase (the first in order among equals).
    A merged cell's path is the stretch its members share, its label the tuple of the labels it took in, in the
    strata's order, and it stands where the first of them stood. Returns the cells and
    ``{merged label: [labels]}``."""
    order = {label: i for i, label in enumerate(cells)}
    groups = [[label] for label in cells]
    rows = [np.sort(np.asarray(cells[label], dtype=int)) for label in cells]
    paths = [_path(label, depth) for label in cells]
    while True:
        small = [i for i in range(len(groups)) if rows[i].size < min_units]
        if not small:
            break
        if len(groups) == 1:
            raise MlsynthConfigError(
                f"Stratum {groups[0]!r} has {rows[0].size} market(s) and no other stratum in its arm to merge with.")
        i = small[0]
        reach = {j: _shared(paths[i], paths[j]) for j in range(len(groups)) if j != i}
        top = max(reach.values())
        j = min((k for k, s in reach.items() if s == top), key=lambda k: (ward_increase(X, rows[k], rows[i]), k))
        keep, drop = min(i, j), max(i, j)
        groups[keep] = sorted(groups[keep] + groups[drop], key=order.__getitem__)
        rows[keep] = np.sort(np.concatenate([rows[keep], rows[drop]]))
        paths[keep] = paths[keep][:top]
        del groups[drop], rows[drop], paths[drop]
    out, merged = {}, {}
    for labs, r in zip(groups, rows):
        if len(labs) == 1:
            out[labs[0]] = np.asarray(cells[labs[0]], dtype=int)
        else:
            out[tuple(labs)] = r
            merged[tuple(labs)] = list(labs)
    return out, merged
