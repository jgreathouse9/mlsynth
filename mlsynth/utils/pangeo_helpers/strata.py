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


# --------------------------------------------------------------------------- automatic strata

def split_sizes(n: int, cap: int) -> List[int]:
    """The sizes of the fewest strata of at most ``cap`` markets that cover ``n``, as equal as they can be, largest
    first."""
    if n < 2 or cap < 2:
        raise ValueError(f"A cell of {n} markets cannot be split into strata of at most {cap}: each needs a pair.")
    k = -(-n // cap)
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


def within(X: np.ndarray, labels: Sequence[int]) -> float:
    """The within-stratum sum of squares of the rows ``X`` under ``labels``."""
    labels = np.asarray(labels)
    return float(sum(((X[labels == j] - X[labels == j].mean(axis=0)) ** 2).sum() for j in np.unique(labels)))


def _assign(X: np.ndarray, C: np.ndarray, sizes: Sequence[int]) -> np.ndarray:
    """Every row to a centre, centre j taking exactly ``sizes[j]`` rows, at the least total squared distance: an
    assignment problem over size slots, the assignment step of balanced k-means (Malinen and Franti, S+SSPR 2014,
    LNCS 8621, section 2, p. 35)."""
    from scipy.optimize import linear_sum_assignment

    D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    cols = linear_sum_assignment(D[:, owner])[1]
    return owner[cols]


def balanced_kmeans(X: np.ndarray, sizes: Sequence[int], *, seed: int = 0, restarts: int = 20,
                    max_iter: int = 200) -> Tuple[np.ndarray, float]:
    """Strata of the given ``sizes`` with a low within-stratum sum of squares W: ``(labels, W)``, label j held by
    ``sizes[j]`` rows.

    Lloyd's steps with the assignment to size slots (:func:`_assign`) and the centroids as the means, from ``restarts``
    starts of distinct rows drawn from one generator seeded by ``seed``; the lowest W is kept (the first among equals),
    so the result depends on the data and the seed alone. Each step lowers W or leaves it, and a start stops when the
    labels repeat or after ``max_iter`` steps."""
    X = np.asarray(X, dtype=float)
    sizes = [int(s) for s in sizes]
    if sum(sizes) != X.shape[0] or min(sizes) < 1:
        raise ValueError(f"The sizes {sizes} do not add up to the {X.shape[0]} rows.")
    k = len(sizes)
    if k == 1:
        lab = np.zeros(X.shape[0], dtype=int)
        return lab, within(X, lab)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        C = X[rng.choice(X.shape[0], k, replace=False)]
        lab = None
        for _ in range(max_iter):
            new = _assign(X, C, sizes)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            C = np.stack([X[lab == j].mean(axis=0) for j in range(k)])
        W = within(X, lab)
        if best is None or W < best[1]:
            best = (lab.copy(), W)
    return best


def rand_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    """The share of pairs of markets on which two partitions agree, both placing the pair together or both apart."""
    a, b = np.asarray(a), np.asarray(b)
    n = a.size
    if n < 2:
        return 1.0
    same_a = a[:, None] == a[None, :]
    same_b = b[:, None] == b[None, :]
    iu = np.triu_indices(n, 1)
    return float(np.mean(same_a[iu] == same_b[iu]))


def split_back(groups: Sequence[dict], A: Sequence[int], B: Sequence[int], slack: int = 2):
    """The groups of a union's design back into two strata near the old ones' sizes: ``(groups_a, groups_b)``.

    A group goes to the stratum that held most of its markets (the smaller on a tie); then the smallest groups move
    from the larger side while the sizes differ by more than ``slack`` and a move narrows the difference."""
    sa, sb = set(int(u) for u in A), set(int(u) for u in B)
    ga, gb = [], []
    for g in groups:
        ia = sum(int(u) in sa for u in g["members"])
        ib = len(g["members"]) - ia
        (ga if (ia > ib or (ia == ib and len(sa) <= len(sb))) else gb).append(g)

    def size(gs):
        return sum(len(g["members"]) for g in gs)

    while abs(size(ga) - size(gb)) > slack:
        big, small = (ga, gb) if size(ga) > size(gb) else (gb, ga)
        mv = min(big, key=lambda g: len(g["members"]))
        if abs((size(big) - len(mv["members"])) - (size(small) + len(mv["members"]))) >= size(big) - size(small):
            break
        del big[next(i for i, g in enumerate(big) if g is mv)]   # by identity: a group holds arrays
        small.append(mv)
    return ga, gb


def _total(designs) -> float:
    import math
    return math.fsum(float(g["score"]) for d in designs for g in d)


def resolve_pairs(blocks, designs, solve, fits, *, passes: int = 6, slack: int = 2, tol: float = 1e-3,
                  min_groups: int = 0):
    """Passes of exact re-solves over pairs of strata: ``(blocks, designs, record)``.

    Each pass takes every pair of strata in order. When their union ``fits`` (a test on its size), ``solve`` designs
    it, and the union's design replaces the two when it costs less and the arm keeps at least ``min_groups`` groups;
    its groups are then split back into two strata (:func:`split_back`). Passes stop when one lowers the total by less
    than ``tol`` of it, or after ``passes``. The record holds ``cost_start``, ``cost``, ``passes``, ``moves`` (unions
    kept) and ``skipped`` (unions too large to solve)."""
    blocks = [list(b) for b in blocks]
    designs = [list(d) for d in designs]
    start = _total(designs)
    total, moves, skipped, done = start, 0, 0, 0
    for p in range(1, passes + 1):
        before = total
        for i, j in [(i, j) for i in range(len(blocks)) for j in range(i + 1, len(blocks))]:
            if not fits(len(blocks[i]) + len(blocks[j])):
                skipped += 1
                continue
            old = _total([designs[i], designs[j]])
            union = solve(blocks[i] + blocks[j])
            groups = sum(len(d) for d in designs) - len(designs[i]) - len(designs[j]) + len(union)
            if _total([union]) < old - 1e-12 * max(1.0, abs(old)) and groups >= min_groups:
                ga, gb = split_back(union, blocks[i], blocks[j], slack)
                blocks[i] = [int(u) for g in ga for u in g["members"]]
                blocks[j] = [int(u) for g in gb for u in g["members"]]
                designs[i], designs[j] = ga, gb
                moves += 1
        total, done = _total(designs), p
        if before - total < tol * abs(before):
            break
    keep = [k for k in range(len(blocks)) if blocks[k]]
    return ([blocks[k] for k in keep], [designs[k] for k in keep],
            {"cost_start": start, "cost": total, "passes": done, "moves": moves, "skipped": skipped})


def resolve_neighbourhoods(groups, X, solve, limit: int, *, min_groups: int = 0, max_sweeps: int = 10):
    """Exact re-solves of neighbourhoods across the strata: ``(groups, record)``.

    A sweep takes every group in turn and gathers the groups whose centroids on the rows ``X`` lie nearest its own
    (itself first, ties in the groups' order) while their markets number at most ``limit``; ``solve`` designs those
    markets exactly, and the neighbourhood's new design replaces its groups when it costs less and the design keeps
    at least ``min_groups`` groups. The replacement's groups go to the end of the list. Unlike the passes over pairs
    of strata (:func:`resolve_pairs`), a neighbourhood can join markets the strata placed apart, as POPMUSIC
    re-optimises the subproblems of a solution (``popmusic.py``). Sweeps stop after one that replaces nothing, or
    after ``max_sweeps``. The record holds ``cost_start``, ``cost``, ``sweeps`` and ``moves``."""
    groups = list(groups)
    X = np.asarray(X, dtype=float)
    start = _total([groups])
    sweeps = moves = 0
    while sweeps < max_sweeps:
        sweeps += 1
        moved = False
        i = 0
        while i < len(groups):
            C = np.stack([X[np.asarray(g["members"], dtype=int)].mean(axis=0) for g in groups])
            order = np.argsort(((C - C[i]) ** 2).sum(axis=1), kind="stable")
            take, size = [], 0
            for j in order:
                k = len(groups[j]["members"])
                if size + k > limit:
                    break
                take.append(int(j))
                size += k
            if len(take) > 1:
                units = [int(u) for j in take for u in groups[j]["members"]]
                old = _total([[groups[j] for j in take]])
                new = solve(units)
                kept = len(groups) - len(take) + len(new)
                if _total([new]) < old - 1e-12 * max(1.0, abs(old)) and kept >= min_groups:
                    drop = set(take)
                    groups = [g for j, g in enumerate(groups) if j not in drop] + list(new)
                    moves += 1
                    moved = True
            i += 1
        if not moved:
            break
    return groups, {"cost_start": start, "cost": _total([groups]), "sweeps": sweeps, "moves": moves}


# ---------------------------------------------------------------- LP-guided strata

def affinity(members: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    """The LP affinity of ``n`` markets: A_ij, the weight ``x`` of the groups (rows of ``members``, positions padded
    with -1) holding both i and j, zero on the diagonal. It spreads each group's LP weight over every pair of its
    markets (the clique expansion of the LP's hypergraph), so A sums over pairs to sum_g x_g m_g (m_g - 1) / 2."""
    members = np.asarray(members)
    x = np.asarray(x, dtype=float)
    if members.ndim != 2 or members.shape[0] != x.size:
        raise ValueError(f"The affinity needs one weight per group: {members.shape[0] if members.ndim == 2 else '?'} "
                         f"groups and {x.size} weights.")
    if np.any(x < 0):
        raise ValueError("The affinity needs non-negative LP weights.")
    if members.size and (members.max() >= n or members[members >= 0].min(initial=0) < 0):
        raise ValueError(f"The groups must hold markets 0 to {n - 1}.")
    A = np.zeros((n, n))
    for w, row in zip(x, members):
        m = row[row >= 0]
        A[np.ix_(m, m)] += w
    np.fill_diagonal(A, 0.0)
    return A


def kept(A: np.ndarray, labels: Sequence[int]) -> float:
    """The affinity kept inside the strata ``labels``: the sum over pairs in one stratum of A_ij."""
    lab = np.asarray(labels)
    return float(A[lab[:, None] == lab[None, :]].sum()) / 2.0


def swap_gain(A: np.ndarray, labels: np.ndarray, i: int, j: int) -> float:
    """The change in kept affinity from swapping markets i and j of different strata: with A_i(c) the affinity
    between i and the markets of stratum c (A_ii = 0), (A_i(b) - A_ij) - A_i(a) + (A_j(a) - A_ij) - A_j(b) for i in
    a and j in b."""
    a, b = labels[i], labels[j]
    in_a, in_b = labels == a, labels == b
    return float((A[i, in_b].sum() - A[i, j]) - A[i, in_a].sum() + (A[j, in_a].sum() - A[i, j]) - A[j, in_b].sum())


def _kl_pass(A: np.ndarray, lab: np.ndarray, a: int, b: int, tol: float) -> float:
    """One Kernighan-Lin pass between strata a and b: swap the best unlocked pair in turn, losses allowed, and keep
    the prefix of swaps with the largest total gain when it is positive. Returns that gain (0 when no prefix is
    kept), which is the change in kept affinity: the gains D are updated after each swap, so each step's gain is
    exact."""
    P = [int(v) for v in np.flatnonzero(lab == a)]
    R = [int(v) for v in np.flatnonzero(lab == b)]
    in_a, in_b = lab == a, lab == b
    D = {v: float(A[v, in_b].sum() - A[v, in_a].sum()) for v in P}
    D.update({v: float(A[v, in_a].sum() - A[v, in_b].sum()) for v in R})
    freeP, freeR = set(P), set(R)
    swaps, total, best_total, best_len = [], 0.0, 0.0, 0
    while freeP and freeR:
        g_best, pr = -np.inf, None
        for p in sorted(freeP):
            for r in sorted(freeR):
                g = D[p] + D[r] - 2.0 * A[p, r]
                if g > g_best:
                    g_best, pr = g, (p, r)
        p, r = pr
        freeP.discard(p)
        freeR.discard(r)
        for v in freeP:
            D[v] += 2.0 * A[v, p] - 2.0 * A[v, r]
        for v in freeR:
            D[v] += 2.0 * A[v, r] - 2.0 * A[v, p]
        swaps.append(pr)
        total += g_best
        if total > best_total + tol:
            best_total, best_len = total, len(swaps)
    for p, r in swaps[:best_len]:
        lab[p], lab[r] = b, a
    return best_total


def kl_partition(A: np.ndarray, start: Sequence[int], sizes: Sequence[int]) -> np.ndarray:
    """Strata keeping the most affinity ``A``, from the labels ``start`` (stratum j holding ``sizes[j]`` markets), by
    Kernighan-Lin passes over every pair of strata until none gains: the exchange passes of Kernighan and Lin's graph
    bisection heuristic, applied to each pair of strata in turn. A pass can take swaps that
    lose affinity on the way to a larger gain, so it moves a group split two and two between strata, which no single
    swap does. Each stratum keeps its size, the result keeps at least the start's affinity, and no single swap gains
    at the end."""
    lab = np.asarray(start).copy()
    k = len(sizes)
    held = (lab.size == sum(int(s) for s in sizes) and lab.size > 0 and int(lab.max()) < k
            and np.array_equal(np.bincount(lab, minlength=k), np.asarray(sizes, dtype=int)))
    if not held:
        raise ValueError(f"The start must hold the sizes {list(sizes)}.")
    tol = 1e-12 * (1.0 + float(np.abs(A).sum()))
    while True:
        moved = False
        for a in range(k):
            for b in range(a + 1, k):
                moved |= _kl_pass(A, lab, a, b, tol) > 0.0
        if not moved:
            return lab
